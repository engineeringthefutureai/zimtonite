#!/usr/bin/env python3
"""Embed exported shards on local OpenAI-compatible servers (e.g. vLLM on B60s).

Works side by side with the Colab driver on the same export directory:
shards are claimed through ``claims/`` (see claims.py), and finished shards
are written in exactly the Colab vector format (``vecs_NNNN.f16.zst``), so
``zimtonite index ... --external-embed`` ingests them all the same.

    local_embed.py EXPORT_DIR --url http://127.0.0.1:8001/v1 --url http://127.0.0.1:8002/v1 \\
        --shards 80-118 --order desc

Each --url gets its own shard at a time. Before any shard, every server must
pass the parity gate against the export's reference vectors (same model,
prompt format and dims as the online endpoint). Stdlib only; uses numpy and
zstandard when installed, else the ``zstd`` CLI. Ctrl-C releases claims.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claims  # noqa: E402
import worker  # noqa: E402  (shard codecs, truncation, splitting)

MANIFEST = "spool_manifest.json"
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[local {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ContextTooLong(Exception):
    pass


class Server:
    def __init__(self, url: str, model: str | None, timeout: float, api_key: str | None = None):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        try:
            self.model = model or self._first_model()
        except urllib.error.HTTPError as err:
            if err.code == 401:
                raise SystemExit(f"{self.url}: 401 Unauthorized; set the server's key in "
                                 "$VLLM_API_KEY (or the variable named by --api-key-env)") from err
            raise

    def _request(self, path: str, body: dict | None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)

    def _first_model(self) -> str:
        models = self._request("/models", None).get("data") or []
        if not models:
            raise SystemExit(f"{self.url}: no models served")
        return models[0]["id"]

    def embed(self, prompts: list[str]) -> tuple[list[list[float]], int]:
        """Returns (full vectors in input order, prompt tokens). Raises ContextTooLong."""
        for attempt in range(6):
            try:
                out = self._request("/embeddings", {"model": self.model, "input": prompts})
                rows = sorted(out["data"], key=lambda r: r["index"])
                return [r["embedding"] for r in rows], int((out.get("usage") or {}).get("prompt_tokens", 0))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "replace")[:500]
                if err.code == 400 and ("length" in detail or "token" in detail):
                    raise ContextTooLong(detail) from err
                if attempt == 5 or err.code < 500:
                    raise RuntimeError(f"{self.url}: HTTP {err.code}: {detail}") from err
            except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
                if attempt == 5:
                    raise RuntimeError(f"{self.url}: {err}") from err
            time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")


def embed_one_long(server: Server, prompt: str, dims: int, doc_prefix: str) -> tuple[list[float], int]:
    """Embeds an over-long prompt as the mean of normalized windows (as the Colab worker does)."""
    prefix = doc_prefix if doc_prefix and prompt.startswith(doc_prefix) else ""
    body = prompt[len(prefix):]
    for parts in (2, 3, 4, 6, 8, 12, 16):
        windows = [prefix + w for w in worker.split_body(body, parts)]
        try:
            vecs, tokens = server.embed(windows)
        except ContextTooLong:
            continue
        pieces = [worker.truncate_normalize(v, dims) for v in vecs]
        return worker.truncate_normalize([sum(c) / len(pieces) for c in zip(*pieces)], dims), tokens
    raise RuntimeError(f"{server.url}: prompt still too long after splitting into 16 windows")


def embed_batch(server: Server, prompts: list[str], dims: int, doc_prefix: str):
    try:
        vecs, tokens = server.embed(prompts)
        return [worker.truncate_normalize(v, dims) for v in vecs], tokens, 0
    except ContextTooLong:
        if len(prompts) > 1:
            mid = len(prompts) // 2
            a = embed_batch(server, prompts[:mid], dims, doc_prefix)
            b = embed_batch(server, prompts[mid:], dims, doc_prefix)
            return a[0] + b[0], a[1] + b[1], a[2] + b[2]
        vec, tokens = embed_one_long(server, prompts[0], dims, doc_prefix)
        return [vec], tokens, 1


def parity_gate(server: Server, manifest: dict, minimum: float) -> float:
    samples = manifest.get("reference_samples") or []
    if not samples:
        raise SystemExit("export has no reference samples; refusing to embed without a parity gate")
    dims = int(manifest["dimensions"])
    got, _, _ = embed_batch(server, [s["prompt"] for s in samples], dims, manifest.get("doc_prefix", ""))
    cos = [worker.cosine(g, worker.truncate_normalize(s["vector"], dims)) for g, s in zip(got, samples)]
    worst = min(cos)
    log(f"{server.url} ({server.model}): parity min cos {worst:.5f}, mean {sum(cos) / len(cos):.5f}")
    if worst < minimum:
        raise SystemExit(f"{server.url}: parity {worst:.4f} < {minimum}; wrong model, prompt or dtype")
    return worst


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.chunks = 0
        self.tokens = 0
        self.started = time.time()
        self.shards_done = 0
        self.chars = 0
        self.left_chars = 0  # prompt chars still to embed in shards in progress
        self.last = (time.time(), 0, 0, 0)

    def window(self) -> tuple[float, float, float]:
        """Chunks/s, tokens/s and chars/s since the previous call."""
        with self.lock:
            now, chunks, tokens, chars = time.time(), self.chunks, self.tokens, self.chars
            t0, c0, k0, h0 = self.last
            self.last = (now, chunks, tokens, chars)
        secs = max(now - t0, 1e-6)
        return (chunks - c0) / secs, (tokens - k0) / secs, (chars - h0) / secs

    def add(self, chunks: int, tokens: int) -> None:
        with self.lock:
            self.chunks += chunks
            self.tokens += tokens


def process_shard(server: Server, export_dir: Path, shard: dict, manifest: dict, args,
                  progress: Progress, owner: str, stop: threading.Event) -> bool:
    idx = int(shard["index"])
    dims = int(manifest["dimensions"])
    doc_prefix = manifest.get("doc_prefix", "")
    ids, prompts = worker.read_chunk_shard(str(export_dir / shard["chunks_file"]))
    if len(ids) != int(shard["chunks_count"]):
        raise RuntimeError(f"shard {idx}: {len(ids)} chunks, manifest says {shard['chunks_count']}")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
    vectors: list = [None] * len(prompts)
    with progress.lock:
        progress.left_chars += sum(len(p) for p in prompts)
    started = time.time()
    splits = 0
    last_refresh = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(embed_batch, server, [prompts[i] for i in b], dims, doc_prefix): b
                   for b in batches}
        for fut in cf.as_completed(futures):
            if stop.is_set():
                for f in futures:
                    f.cancel()
                with progress.lock:
                    progress.left_chars -= sum(len(p) for p, v in zip(prompts, vectors) if v is None)
                return False
            vecs, tokens, n_split = fut.result()
            for i, v in zip(futures[fut], vecs):
                vectors[i] = v
            splits += n_split
            progress.add(len(vecs), tokens)
            done_chars = sum(len(prompts[i]) for i in futures[fut])
            with progress.lock:
                progress.chars += done_chars
                progress.left_chars -= done_chars
            if time.time() - last_refresh > 60:
                claims.refresh(export_dir, idx)
                last_refresh = time.time()
    payload = worker.zstd_compress(worker.encode_vector_shard(ids, vectors, dims))
    final = export_dir / shard["vectors_file"]
    tmp = export_dir / f"{shard['vectors_file']}.local.tmp"
    tmp.write_bytes(payload)
    os.replace(tmp, final)
    secs = time.time() - started
    log(f"shard {idx} done on {server.url}: {len(ids):,} vectors in {secs / 60:.1f} min "
        f"({len(ids) / secs:.0f} chunks/s, {splits} split)")
    return True


ACTIVE: dict[int, str] = {}  # shard -> claim owner, released by main() on Ctrl-C


def server_loop(server: Server, export_dir: Path, manifest: dict, candidates: list[int], args,
                progress: Progress, stop: threading.Event, budget: list[int], lock: threading.Lock):
    shards = {int(s["index"]): s for s in manifest["shards"]}
    owner = claims.owner_id(f"local-{server.url.rsplit(':', 1)[-1].split('/')[0]}")
    while not stop.is_set():
        with lock:
            if budget[0] == 0:
                return
            idx = next((i for i in candidates
                        if not (export_dir / shards[i]["vectors_file"]).exists()
                        and claims.claim(export_dir, i, owner)), None)
            if idx is None:
                return
            candidates.remove(idx)
            budget[0] -= 1
            ACTIVE[idx] = owner
        log(f"{server.url}: claimed shard {idx}")
        try:
            if process_shard(server, export_dir, shards[idx], manifest, args, progress, owner, stop):
                with progress.lock:
                    progress.shards_done += 1
        except Exception as err:  # keep the other servers going
            log(f"{server.url}: shard {idx} failed: {err}")
            stop.set() if args.stop_on_error else None
        finally:
            claims.release(export_dir, idx, owner)
            with lock:
                ACTIVE.pop(idx, None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export_dir")
    ap.add_argument("--url", action="append", required=True,
                    help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8001/v1 (repeat per GPU)")
    ap.add_argument("--model", help="served model name (default: the server's first model)")
    ap.add_argument("--shards", help="shard indexes to consider, e.g. 80-118 (default: all)")
    ap.add_argument("--order", choices=("asc", "desc"), default="desc",
                    help="take shards from the top (desc, default: stays clear of Colab) or bottom")
    ap.add_argument("--max-shards", type=int, default=-1, help="stop after this many shards")
    ap.add_argument("--batch", type=int, default=64, help="prompts per request")
    ap.add_argument("--concurrency", type=int, default=4, help="parallel requests per server")
    ap.add_argument("--parity-min", type=float, default=0.99)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY",
                    help="environment variable holding the servers' API key (default VLLM_API_KEY, "
                         "then OPENAI_API_KEY); the key itself is never printed")
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    export_dir = Path(args.export_dir)
    manifest = json.loads((export_dir / MANIFEST).read_text(encoding="utf-8"))
    sys.path.insert(0, str(HERE))
    import zt_colab  # noqa: E402  (shard spec parser)

    all_idx = {int(s["index"]) for s in manifest["shards"]}
    picked = zt_colab.parse_shard_spec(args.shards, all_idx) or all_idx
    candidates = sorted(picked, reverse=args.order == "desc")
    done = sum(1 for s in manifest["shards"] if (export_dir / s["vectors_file"]).exists())
    log(f"{manifest['book_slug']}: {done}/{len(all_idx)} shards done; {len(candidates)} candidates, "
        f"dims={manifest['dimensions']}")

    api_key = os.environ.get(args.api_key_env) or os.environ.get("OPENAI_API_KEY")
    servers = [Server(u, args.model, args.timeout, api_key) for u in args.url]
    for s in servers:
        parity_gate(s, manifest, args.parity_min)

    stop = threading.Event()
    progress = Progress()
    budget = [args.max_shards]
    lock = threading.Lock()
    threads = [threading.Thread(target=server_loop, daemon=True,
                                args=(s, export_dir, manifest, candidates, args, progress, stop, budget, lock))
               for s in servers]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            cps, tps, hps = progress.window()
            eta = f"~{progress.left_chars / hps / 60:.0f} min" if hps > 0 else "?"
            log(f"{progress.shards_done} shards | {progress.chunks:,} chunks | "
                f"now {cps:.0f} chunks/s, {tps:,.0f} tok/s | current shards done in {eta}")
    except KeyboardInterrupt:
        log("interrupted; releasing claims ...")
        stop.set()
        # Workers may sit in a slow request; release their claims here so
        # nobody has to wait for them to go stale.
        with lock:
            for idx, owner in list(ACTIVE.items()):
                claims.release(export_dir, idx, owner)
            ACTIVE.clear()
        log("claims released")
    log(f"finished: {progress.shards_done} shards embedded locally")
    return 0


if __name__ == "__main__":
    sys.exit(main())
