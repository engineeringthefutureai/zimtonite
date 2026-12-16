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
import signal
import struct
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


class Unusable(Exception):
    """A server problem that waiting will not fix."""


class Server:
    def __init__(self, url: str, model: str | None, timeout: float, api_key: str | None = None,
                 outage_secs: float = 1800):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.outage_secs = outage_secs
        self._down_since: float | None = None
        self._down_lock = threading.Lock()
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.fixed_model = model
        self.model = model or ""
        self.checked = False  # passed the parity gate since it last came up
        # Re-verification after an outage: until it passes, no result is returned.
        self.verified = threading.Event()
        self.verify_lock = threading.Lock()
        self.verifier: int | None = None  # thread running the parity check
        self.parity_check = None  # set by main(): runs the parity gate on this server
        self.bad: str | None = None

    def _request(self, path: str, body: dict | None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)

    def probe(self) -> str | None:
        """None if the server answers /models (and sets the model), else why not.

        Raises Unusable for problems waiting will not fix (bad key)."""
        try:
            models = self._request("/models", None).get("data") or []
        except urllib.error.HTTPError as err:
            if err.code == 401:
                raise Unusable(f"{self.url}: 401 Unauthorized; set the key in "
                               "$VLLM_API_KEY or --api-key-file") from err
            return f"HTTP {err.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as err:
            return str(err)
        if not models:
            return "no models served yet"
        self.model = self.fixed_model or models[0]["id"]
        return None

    def wait_until_up(self, give_up) -> bool:
        """Polls until the server answers; False if ``give_up()`` turns true first."""
        logged = False
        while not give_up():
            why = self.probe()
            if why is None:
                if logged:
                    log(f"{self.url}: up again")
                return True
            if not logged:
                log(f"{self.url}: not available ({why}); waiting for it")
                logged = True
            time.sleep(30)
        return False

    def _outage(self, err) -> None:
        """Waits out a server outage (crash, restart) for up to ``outage_secs``."""
        now = time.time()
        with self._down_lock:
            if self._down_since is None:
                self._down_since = now
                self.verified.clear()  # whatever comes back must pass parity again
                log(f"{self.url}: unreachable ({err}); waiting up to {self.outage_secs / 60:.0f} min")
            down_for = now - self._down_since
        if down_for > self.outage_secs:
            raise RuntimeError(f"{self.url}: down for {down_for / 60:.0f} min: {err}")
        time.sleep(min(30.0, 2.0 + down_for / 10))

    def _recovered(self) -> None:
        with self._down_lock:
            if self._down_since is not None:
                log(f"{self.url}: back after {(time.time() - self._down_since) / 60:.1f} min")
                self._down_since = None

    def _verify(self) -> None:
        """Runs the parity gate once after an outage; other threads wait for it."""
        with self.verify_lock:
            if self.bad:
                raise Unusable(self.bad)
            if self.verified.is_set():
                return
            self.verifier = threading.get_ident()
            try:
                self.parity_check()
            except Unusable as err:
                self.bad = str(err)
                raise
            finally:
                self.verifier = None
            self.verified.set()

    def embed(self, prompts: list[str]) -> tuple[list[list[float]], int]:
        """Returns (full vectors in input order, prompt tokens). Raises ContextTooLong."""
        while True:
            try:
                out = self._request("/embeddings", {"model": self.model, "input": prompts})
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "replace")[:500]
                if err.code == 400 and ("length" in detail or "token" in detail):
                    self._recovered()
                    raise ContextTooLong(detail) from err
                if err.code < 500:
                    raise RuntimeError(f"{self.url}: HTTP {err.code}: {detail}") from err
                self._outage(f"HTTP {err.code}")
                continue
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
                self._outage(err)
                continue
            self._recovered()
            if self.parity_check and not self.verified.is_set() and self.verifier != threading.get_ident():
                self._verify()
            rows = sorted(out["data"], key=lambda r: r["index"])
            return [r["embedding"] for r in rows], int((out.get("usage") or {}).get("prompt_tokens", 0))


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
        raise Unusable(f"{server.url}: parity {worst:.4f} < {minimum}; wrong model, prompt or dtype")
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


PARTIAL_DIR = "partial"
PARTIAL_MAGIC = b"ZTPART01"


class Checkpoint:
    """Append-only record of finished vectors for one shard: ``partial/NNNN.part``.

    Header: magic, dims (u32), shard index (u32), chunk count (u64). Records:
    position in the shard (u32) + f16[dims]. Every finished batch is appended
    and flushed, so a crash or restart loses at most the batches in flight; a
    torn last record is dropped on resume. Deleted once the shard is written.
    """

    def __init__(self, export_dir: Path, idx: int, dims: int, count: int):
        self.path = Path(export_dir) / PARTIAL_DIR / f"{idx:04d}.part"
        self.dims, self.idx, self.count = dims, idx, count
        self.header = PARTIAL_MAGIC + struct.pack("<IIQ", dims, idx, count)
        self.rec = struct.Struct("<I" + "e" * dims)
        self.lock = threading.Lock()

    def load(self) -> dict[int, bytes]:
        """Positions already embedded -> packed f16 vector."""
        done: dict[int, bytes] = {}
        try:
            data = self.path.read_bytes()
        except OSError:
            data = b""
        good = len(self.header)
        if data[:good] == self.header:
            vec = self.dims * 2
            while good + self.rec.size <= len(data):
                pos = struct.unpack_from("<I", data, good)[0]
                if pos < self.count:
                    done[pos] = data[good + 4:good + 4 + vec]
                good += self.rec.size
        else:
            done, good = {}, 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "r+b" if good else "wb") as fh:
            fh.truncate(good)  # drop a torn tail record (or an unusable file)
            if not good:
                fh.write(self.header)
        self.fh = open(self.path, "ab")
        return done

    def append(self, positions: list[int], packed: list[bytes]) -> None:
        body = b"".join(struct.pack("<I", p) + v for p, v in zip(positions, packed))
        with self.lock:
            self.fh.write(body)
            self.fh.flush()

    def close(self, remove: bool) -> None:
        self.fh.close()
        if remove:
            try:
                self.path.unlink()
            except OSError:
                pass


def pack_f16(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}e", *vec)


CHARS_PER_TOKEN = 4  # rough; only sizes requests


def budget_batches(order: list[int], prompts: list[str], max_prompts: int, max_tokens: int) -> list[list[int]]:
    """Splits ``order`` into requests of at most ``max_prompts`` prompts and about
    ``max_tokens`` tokens, so long chunks travel in small requests. Long requests
    make long GPU steps, which the Arc (xe) driver resets as hung."""
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for i in order:
        t = len(prompts[i]) // CHARS_PER_TOKEN + 1
        if cur and (len(cur) >= max_prompts or cur_tokens + t > max_tokens):
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += t
    if cur:
        batches.append(cur)
    return batches


def process_shard(server: Server, export_dir: Path, shard: dict, manifest: dict, args,
                  progress: Progress, owner: str, stop: threading.Event) -> bool:
    idx = int(shard["index"])
    dims = int(manifest["dimensions"])
    doc_prefix = manifest.get("doc_prefix", "")
    ids, prompts = worker.read_chunk_shard(str(export_dir / shard["chunks_file"]))
    if len(ids) != int(shard["chunks_count"]):
        raise RuntimeError(f"shard {idx}: {len(ids)} chunks, manifest says {shard['chunks_count']}")
    ckpt = Checkpoint(export_dir, idx, dims, len(ids))
    packed: list = [None] * len(prompts)  # f16 bytes per chunk: ~100 MB per shard
    for pos, vec in ckpt.load().items():
        packed[pos] = vec
    resumed = sum(1 for v in packed if v is not None)
    if resumed:
        log(f"shard {idx}: resuming, {resumed:,}/{len(ids):,} chunks already embedded")
    todo = sorted((i for i in range(len(prompts)) if packed[i] is None), key=lambda i: len(prompts[i]))
    batches = budget_batches(todo, prompts, args.batch, args.request_tokens)
    with progress.lock:
        progress.left_chars += sum(len(prompts[i]) for i in todo)
    started = time.time()
    splits = 0
    finished = False
    try:
        pool = cf.ThreadPoolExecutor(max_workers=args.concurrency)
        queue = iter(batches)
        in_flight: dict[cf.Future, list[int]] = {}

        def submit_next() -> None:
            b = next(queue, None)
            if b is not None:
                in_flight[pool.submit(embed_batch, server, [prompts[i] for i in b], dims, doc_prefix)] = b

        # Only a few batches in flight: finished results are dropped as soon as
        # they are packed, so memory stays flat (~100 MB of f16 per shard).
        for _ in range(args.concurrency * 2):
            submit_next()
        try:
            while in_flight:
                done, _ = cf.wait(in_flight, return_when=cf.FIRST_COMPLETED)
                for fut in done:
                    if stop.is_set():
                        return False
                    batch = in_flight.pop(fut)
                    vecs, tokens, n_split = fut.result()
                    rows = [pack_f16(v) for v in vecs]
                    del vecs
                    ckpt.append(batch, rows)
                    for i, row in zip(batch, rows):
                        packed[i] = row
                    splits += n_split
                    progress.add(len(rows), tokens)
                    done_chars = sum(len(prompts[i]) for i in batch)
                    with progress.lock:
                        progress.chars += done_chars
                        progress.left_chars -= done_chars
                    submit_next()
        finally:
            # Don't wait for requests in flight (they may be riding out an
            # outage): their results are simply not recorded.
            pool.shutdown(wait=False, cancel_futures=True)
            with progress.lock:
                progress.left_chars -= sum(len(prompts[i]) for i in todo if packed[i] is None)
        header = worker.VECTOR_MAGIC + struct.pack("<IIQ", dims, worker.DTYPE_F16, len(ids))
        body = b"".join(struct.pack("<Q", cid) + row for cid, row in zip(ids, packed))
        payload = worker.zstd_compress(header + body)
        final = export_dir / shard["vectors_file"]
        tmp = export_dir / f"{shard['vectors_file']}.local.tmp"
        tmp.write_bytes(payload)
        os.replace(tmp, final)
        finished = True
    finally:
        ckpt.close(remove=finished)
    secs = time.time() - started
    log(f"shard {idx} done on {server.url}: {len(ids) - resumed:,} vectors in {secs / 60:.1f} min "
        f"({(len(ids) - resumed) / secs:.0f} chunks/s, {splits} split"
        + (f", {resumed:,} resumed)" if resumed else ")"))
    return True


ACTIVE: dict[int, str] = {}  # shard -> claim owner, released by main() on Ctrl-C


def server_loop(server: Server, export_dir: Path, manifest: dict, candidates: list[int], args,
                progress: Progress, stop: threading.Event, budget: list[int], lock: threading.Lock):
    shards = {int(s["index"]): s for s in manifest["shards"]}
    owner = claims.owner_id(f"local-{server.url.rsplit(':', 1)[-1].split('/')[0]}")

    def nothing_left() -> bool:
        if stop.is_set():
            return True
        with lock:
            return budget[0] == 0 or not any(
                not (export_dir / shards[i]["vectors_file"]).exists() for i in candidates)

    healthy = server.model != "" and server.checked
    while not stop.is_set():
        if not healthy:
            # At startup and after an outage: wait for the server, then re-check
            # parity (a restarted server may serve something else).
            try:
                if not server.wait_until_up(nothing_left):
                    return
                server.verified.clear()
                server._verify()
            except Unusable as err:
                log(f"{err}; this server is left out")
                return
            except RuntimeError as err:  # went down again during the gate
                log(f"{server.url}: parity check failed ({err}); retrying")
                continue
            healthy = True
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
            log(f"{server.url}: shard {idx} interrupted: {err}; its checkpoint is kept")
            with lock:
                candidates.append(idx)  # back in the pool: any server resumes it
                candidates.sort(reverse=args.order == "desc")
                if budget[0] >= 0:
                    budget[0] += 1
            healthy = False
            if args.stop_on_error:
                stop.set()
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
    ap.add_argument("--request-tokens", type=int, default=16384,
                    help="approximate token budget per request (long chunks go in smaller requests)")
    ap.add_argument("--parity-min", type=float, default=0.99)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY",
                    help="environment variable holding the servers' API key (default VLLM_API_KEY, "
                         "then OPENAI_API_KEY); the key itself is never printed")
    ap.add_argument("--api-key-file", default="~/.config/zimtonite/vllm-api-key",
                    help="file holding the key, used when the variable is unset")
    ap.add_argument("--outage-mins", type=float, default=10,
                    help="how long to wait for a server that went away before failing its shard")
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    # Stop cleanly (claims released, checkpoints kept) on Ctrl-C and on a plain
    # `kill`, also when started in the background, where shells ignore SIGINT.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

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
    key_file = Path(os.path.expanduser(args.api_key_file))
    if not api_key and key_file.is_file():
        api_key = key_file.read_text(encoding="utf-8").strip()
    servers = [Server(u, args.model, args.timeout, api_key, args.outage_mins * 60) for u in args.url]
    for s in servers:  # servers that are up are checked now; the rest when they come up
        try:
            s.parity_check = (lambda srv=s: parity_gate(srv, manifest, args.parity_min))
            if s.probe() is None:
                parity_gate(s, manifest, args.parity_min)
                s.checked = True
                s.verified.set()
        except Unusable as err:
            raise SystemExit(str(err)) from err
        except RuntimeError:
            pass

    stop = threading.Event()
    progress = Progress()
    budget = [args.max_shards]
    lock = threading.Lock()
    threads = [threading.Thread(target=server_loop, daemon=True,
                                args=(s, export_dir, manifest, candidates, args, progress, stop, budget, lock))
               for s in servers]
    for t in threads:
        t.start()
    def keep_claims_fresh():
        while not stop.is_set():
            with lock:
                held = list(ACTIVE)
            for idx in held:
                claims.refresh(export_dir, idx)
            stop.wait(60)

    threading.Thread(target=keep_claims_fresh, daemon=True).start()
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
    if stop.is_set():
        # Request threads may still be riding out an outage; don't let the
        # interpreter's exit hook wait for them (claims are already released).
        sys.stdout.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
