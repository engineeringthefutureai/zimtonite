#!/usr/bin/env python3
"""Zimtonite external embedding worker (runs on the Colab GPU VM).

Started detached by ``zt_colab.py``. It works entirely through files under
``--root`` (default ``/content/zt``):

    manifest.json            spool_manifest.json exported by zimtonite
    todo.json                {"shards": [indices to embed, in order]}
    in/chunks_NNNN.jsonl.zst prompt shard uploaded by the driver
    in/chunks_NNNN.ready     SHA-256 of the shard, written after the upload
    out/vecs_NNNN.f16.zst    vector shard (ZMTCV001, f16) written atomically
    out/vecs_NNNN.json       sidecar: sha256, count, tokens, seconds
    status.json              progress/heartbeat polled by the driver
    STOP                     driver request: exit after the current shard
    hf_token                 optional Hugging Face token (read once, deleted)

Vectors mirror zimtonite's HTTP path: Matryoshka truncation to the manifest
dimensions followed by L2 normalization; prompts more than 10% over the model
context are split into windows, embedded, mean-pooled and renormalized.

``--fake`` produces deterministic hash vectors without torch (local tests).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback

VECTOR_MAGIC = b"ZMTCV001"
DTYPE_F16 = 1
CONTEXT_TRUNCATE_SLACK = 1.10

try:  # Colab: pip-installed. Local tests: fall back to the zstd CLI.
    import zstandard as _zstd  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    _zstd = None

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - fake mode without numpy
    np = None


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------


def zstd_decompress(data: bytes) -> bytes:
    if _zstd is not None:
        return _zstd.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
    return subprocess.run(
        ["zstd", "-q", "-d", "-c"], input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def zstd_compress(data: bytes) -> bytes:
    if _zstd is not None:
        return _zstd.ZstdCompressor(level=3, threads=-1).compress(data)
    return subprocess.run(
        ["zstd", "-q", "-3", "-c"], input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def read_chunk_shard(path: str) -> tuple[list[int], list[str]]:
    with open(path, "rb") as fh:
        raw = zstd_decompress(fh.read())
    ids: list[int] = []
    prompts: list[str] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ids.append(int(rec["id"]))
        prompts.append(rec["p"])
    return ids, prompts


def encode_vector_shard(ids: list[int], vectors, dims: int) -> bytes:
    """Serializes ``(id, f16[dims])`` records with the ZMTCV001 header."""
    header = VECTOR_MAGIC + struct.pack("<IIQ", dims, DTYPE_F16, len(ids))
    if np is not None:
        rec = np.empty(len(ids), dtype=[("id", "<u8"), ("v", "<f2", (dims,))])
        rec["id"] = np.asarray(ids, dtype=np.uint64)
        rec["v"] = np.asarray(vectors, dtype=np.float32).astype("<f2")
        return header + rec.tobytes()
    body = bytearray()
    fmt = "<Q" + "e" * dims
    for chunk_id, vec in zip(ids, vectors):
        body += struct.pack(fmt, chunk_id, *vec)
    return header + bytes(body)


def decode_vector_shard(data: bytes) -> tuple[int, list[int], list[list[float]]]:
    """Inverse of :func:`encode_vector_shard` (used by tests)."""
    magic, (dims, dtype, count) = data[:8], struct.unpack("<IIQ", data[8:24])
    if magic != VECTOR_MAGIC or dtype != DTYPE_F16:
        raise ValueError("not a ZMTCV001 f16 shard")
    fmt = "<Q" + "e" * dims
    size = struct.calcsize(fmt)
    ids, vecs = [], []
    for i in range(count):
        rec = struct.unpack_from(fmt, data, 24 + i * size)
        ids.append(rec[0])
        vecs.append(list(rec[1:]))
    return dims, ids, vecs


def truncate_normalize(vec, dims: int) -> list[float]:
    head = [float(x) for x in vec[:dims]]
    norm = math.sqrt(sum(x * x for x in head))
    if norm == 0.0 or not math.isfinite(norm):
        return [0.0] * len(head)
    return [x / norm for x in head]


def split_body(body: str, parts: int) -> list[str]:
    """Splits text into ~equal non-overlapping windows at whitespace."""
    parts = max(2, min(16, parts))
    if len(body) < parts * 2:
        return [body]
    cuts = [0]
    slack = max(16, len(body) // (parts * 4))
    for i in range(1, parts):
        ideal = len(body) * i // parts
        lo, hi = max(cuts[-1] + 1, ideal - slack), min(len(body) - 1, ideal + slack)
        ws = body.rfind(" ", lo, hi)
        cut = ws + 1 if ws > cuts[-1] else ideal
        if cuts[-1] < cut < len(body):
            cuts.append(cut)
    cuts.append(len(body))
    return [body[a:b].strip() for a, b in zip(cuts, cuts[1:]) if body[a:b].strip()]


# --------------------------------------------------------------------------
# Embedding backends
# --------------------------------------------------------------------------


class FakeBackend:
    """Deterministic unit vectors from SHA-256 of the prompt (no torch)."""

    name = "fake"
    device = "fake"
    max_len = 1_000_000

    def __init__(self, full_dims: int):
        self.full_dims = full_dims

    def token_lengths(self, prompts: list[str]) -> list[int]:
        return [max(1, len(p) // 4) for p in prompts]

    def embed(self, prompts: list[str], lengths: list[int] | None = None):
        out = []
        for p in prompts:
            seed = hashlib.sha256(p.encode("utf-8")).digest()
            vals = []
            counter = 0
            while len(vals) < self.full_dims:
                block = hashlib.sha256(seed + counter.to_bytes(4, "little")).digest()
                vals.extend((b - 127.5) / 127.5 for b in block)
                counter += 1
            out.append(vals[: self.full_dims])
        return out


class SentenceTransformersBackend:
    """BF16 sentence-transformers backend (EmbeddingGemma does not support fp16)."""

    def __init__(self, model_id: str, batch_size: int, max_seq_len: int | None,
                 batch_tokens: int = 0):
        import torch  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(
            model_id, device=device, model_kwargs={"torch_dtype": torch.bfloat16}
        )
        if max_seq_len:
            self.model.max_seq_length = max_seq_len
        self.max_len = int(self.model.max_seq_length)
        self.batch_size = batch_size
        self.torch = torch
        if not batch_tokens and device == "cuda":
            # ~4k padded tokens per GiB of VRAM keeps attention activations of
            # this 300M-class encoder well inside memory (L4 22 GiB -> ~90k).
            gib = torch.cuda.get_device_properties(0).total_memory / 2**30
            batch_tokens = int(gib * 4096)
        self.batch_tokens = batch_tokens or 32768
        self.oom_retries = 0
        self.name = f"sentence-transformers:{model_id}"
        self.device = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"

    def token_lengths(self, prompts: list[str]) -> list[int]:
        enc = self.model.tokenizer(prompts, add_special_tokens=True, truncation=False)
        return [len(ids) for ids in enc["input_ids"]]

    def _encode(self, prompts: list[str]):
        # prompt="" disables any default prompt from the model config: the
        # exported prompts already carry zimtonite's doc_prefix.
        return self.model.encode(
            prompts,
            batch_size=len(prompts),
            prompt="",
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        ).astype("float32")

    def _encode_safe(self, prompts: list[str]):
        """Encodes one batch, halving it on CUDA OOM."""
        try:
            return self._encode(prompts)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(prompts) == 1:
                raise
            self.oom_retries += 1
            mid = len(prompts) // 2
            return np.concatenate([self._encode_safe(prompts[:mid]), self._encode_safe(prompts[mid:])])

    def embed(self, prompts: list[str], lengths: list[int] | None = None):
        if not prompts:
            return np.zeros((0, 0), dtype="float32")
        if lengths is None:
            lengths = self.token_lengths(prompts)
        # Batches are bounded by padded tokens (count x longest prompt, capped
        # at the model context) as well as by --batch-size.
        out, batch, longest = [], [], 0
        for prompt, n in zip(prompts, lengths):
            n = min(max(n, 1), self.max_len)
            if batch and (len(batch) >= self.batch_size
                          or (len(batch) + 1) * max(longest, n) > self.batch_tokens):
                out.append(self._encode_safe(batch))
                batch, longest = [], 0
            batch.append(prompt)
            longest = max(longest, n)
        if batch:
            out.append(self._encode_safe(batch))
        return np.concatenate(out)


def embed_prompts(backend, prompts: list[str], dims: int, doc_prefix: str):
    """Embeds prompts, truncates to ``dims`` and L2-normalizes.

    Returns ``(vectors, token_count, split_count)``.
    """
    lengths = backend.token_lengths(prompts)
    limit = backend.max_len
    normal_idx = [i for i, n in enumerate(lengths) if n <= limit * CONTEXT_TRUNCATE_SLACK]
    split_idx = [i for i, n in enumerate(lengths) if n > limit * CONTEXT_TRUNCATE_SLACK]
    vectors: list = [None] * len(prompts)

    if normal_idx:
        raw = backend.embed([prompts[i] for i in normal_idx], [lengths[i] for i in normal_idx])
        if np is not None and not isinstance(raw, list):
            head = raw[:, :dims].astype(np.float64)
            norms = np.linalg.norm(head, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            head = (head / norms).astype(np.float32)
            for row, i in enumerate(normal_idx):
                vectors[i] = head[row]
        else:
            for row, i in enumerate(normal_idx):
                vectors[i] = truncate_normalize(raw[row], dims)

    for i in split_idx:
        prompt = prompts[i]
        prefix = doc_prefix if doc_prefix and prompt.startswith(doc_prefix) else ""
        body = prompt[len(prefix):]
        parts = math.ceil(lengths[i] / (limit * 0.9))
        windows = [prefix + w for w in split_body(body, parts)]
        pieces = [truncate_normalize(v, dims) for v in backend.embed(windows)]
        pooled = [sum(col) / len(pieces) for col in zip(*pieces)]
        vectors[i] = truncate_normalize(pooled, dims)

    if np is not None:
        vectors = np.asarray([np.asarray(v, dtype=np.float32) for v in vectors])
    return vectors, sum(lengths), len(split_idx)


def library_versions() -> dict:
    """Versions of the embedding stack, reported in status.json for diagnostics."""
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "sentence-transformers", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def cosine(a, b) -> float:
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------


class Status:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.data = {"state": "starting", "pid": os.getpid(), "shards_done": []}
        self.flush()

    def update(self, **kwargs) -> None:
        with self.lock:
            self.data.update(kwargs)
        self.flush()

    def flush(self) -> None:
        with self.lock:
            self.data["updated_at"] = time.time()
            write_json_atomic(self.path, self.data)


def heartbeat(status: Status, stop: threading.Event) -> None:
    while not stop.wait(20):
        status.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/content/zt")
    ap.add_argument("--model", help="Hugging Face model id (sentence-transformers)")
    ap.add_argument("--batch-size", type=int, default=256, help="max prompts per batch")
    ap.add_argument("--batch-tokens", type=int, default=0,
                    help="max padded tokens per batch (0 = ~4096 per GiB of VRAM)")
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--parity-min", type=float, default=0.99)
    ap.add_argument("--allow-no-parity", action="store_true")
    ap.add_argument("--idle-exit-mins", type=float, default=15.0)
    ap.add_argument("--progress-chunks", type=int, default=8192,
                    help="chunks per encode call between status updates")
    ap.add_argument("--pip", nargs="*", default=[],
                    help="packages to pip install -U before loading the model")
    ap.add_argument("--fake", action="store_true", help="hash vectors, no torch (tests)")
    ap.add_argument("--fake-full-dims", type=int, default=768)
    args = ap.parse_args(argv)

    root = args.root
    in_dir, out_dir = os.path.join(root, "in"), os.path.join(root, "out")
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    status = Status(os.path.join(root, "status.json"))
    stop_beat = threading.Event()
    threading.Thread(target=heartbeat, args=(status, stop_beat), daemon=True).start()

    try:
        with open(os.path.join(root, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        with open(os.path.join(root, "todo.json"), encoding="utf-8") as fh:
            todo = [int(i) for i in json.load(fh)["shards"]]
        dims = int(manifest["dimensions"])
        doc_prefix = manifest.get("doc_prefix", "")
        shards = {int(s["index"]): s for s in manifest["shards"]}

        if args.pip:
            status.update(state="installing", pip=args.pip)
            started_install = time.time()
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-U", *args.pip],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            print(proc.stdout[-4000:], flush=True)
            if proc.returncode != 0:
                raise RuntimeError(f"pip install failed ({proc.returncode}): {proc.stdout[-1500:]}")
            status.update(install_secs=time.time() - started_install)

        token_file = os.path.join(root, "hf_token")
        if os.path.exists(token_file):
            with open(token_file, encoding="utf-8") as fh:
                os.environ["HF_TOKEN"] = fh.read().strip()
            os.remove(token_file)

        status.update(state="loading_model", versions=library_versions())
        if args.fake:
            backend = FakeBackend(args.fake_full_dims)
        else:
            if not args.model:
                raise SystemExit("--model is required unless --fake is set")
            backend = SentenceTransformersBackend(
                args.model, args.batch_size, args.max_seq_len, args.batch_tokens
            )
        status.update(state="parity", backend=backend.name, device=backend.device,
                      max_len=backend.max_len, batch_tokens=getattr(backend, "batch_tokens", None), versions=library_versions())

        samples = manifest.get("reference_samples") or []
        if args.fake:
            status.update(parity={"n": 0, "skipped": "fake backend"})
        elif samples:
            vecs, _, _ = embed_prompts(backend, [s["prompt"] for s in samples], dims, doc_prefix)
            sims = [cosine(v, s["vector"]) for v, s in zip(vecs, samples)]
            parity = {"n": len(sims), "min_cos": min(sims), "mean_cos": sum(sims) / len(sims)}
            status.update(parity=parity)
            if parity["min_cos"] < args.parity_min:
                raise RuntimeError(
                    f"parity gate failed: min cosine {parity['min_cos']:.4f} < "
                    f"{args.parity_min} (wrong model/checkpoint/prefix/dimensions?)"
                )
        elif not args.allow_no_parity:
            raise RuntimeError(
                "manifest has no reference samples; pass --allow-no-parity to embed anyway"
            )
        else:
            status.update(parity={"n": 0, "skipped": True})

        total_tokens = 0
        total_secs = 0.0
        done: list[int] = []
        outputs: dict[str, dict] = {}
        for idx in todo:
            shard = shards[idx]
            chunks_path = os.path.join(in_dir, shard["chunks_file"])
            ready_path = os.path.join(in_dir, f"chunks_{idx:04d}.ready")
            waited_since = time.time()
            skip_path = os.path.join(in_dir, f"chunks_{idx:04d}.skip")
            status.update(state="waiting_input", current_shard=idx)
            skipped = False
            while not os.path.exists(ready_path):
                if os.path.exists(skip_path):
                    # Another embedder claimed this shard; the driver will not upload it.
                    skipped = True
                    break
                if os.path.exists(os.path.join(root, "STOP")):
                    status.update(state="stopped", current_shard=None)
                    return 0
                if time.time() - waited_since > args.idle_exit_mins * 60:
                    status.update(state="idle_exit", current_shard=None)
                    return 0
                time.sleep(2)

            if skipped:
                continue
            with open(ready_path, encoding="utf-8") as fh:
                expected_sha = fh.read().strip()
            actual_sha = sha256_file(chunks_path)
            if actual_sha != expected_sha:
                raise RuntimeError(f"shard {idx}: upload checksum mismatch")

            status.update(state="embedding", current_shard=idx)
            started = time.time()
            ids, prompts = read_chunk_shard(chunks_path)
            if len(ids) != int(shard["chunks_count"]):
                raise RuntimeError(f"shard {idx}: {len(ids)} chunks, manifest says {shard['chunks_count']}")
            # Sort the whole shard by length once (minimal padding), then embed in
            # slices so status.json shows live progress inside long shards.
            order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
            ids = [ids[i] for i in order]
            prompts = [prompts[i] for i in order]
            parts, tokens, splits = [], 0, 0
            step = max(1, args.progress_chunks)
            for start in range(0, len(prompts), step):
                part, part_tokens, part_splits = embed_prompts(
                    backend, prompts[start:start + step], dims, doc_prefix
                )
                parts.append(part)
                tokens += part_tokens
                splits += part_splits
                elapsed = time.time() - started
                status.update(
                    shard_chunks_done=min(start + step, len(prompts)),
                    shard_chunks_total=len(prompts),
                    shard_tokens_done=tokens,
                    live_tok_per_s=(total_tokens + tokens) / (total_secs + elapsed) if elapsed else 0.0,
                )
            if np is not None:
                vectors = np.concatenate(parts) if parts else np.zeros((0, dims), dtype=np.float32)
            else:
                vectors = [v for part in parts for v in part]
            payload = zstd_compress(encode_vector_shard(ids, vectors, dims))
            secs = time.time() - started

            out_path = os.path.join(out_dir, shard["vectors_file"])
            with open(out_path + ".tmp", "wb") as fh:
                fh.write(payload)
            os.replace(out_path + ".tmp", out_path)
            sidecar = {
                    "index": idx,
                    "file": shard["vectors_file"],
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                    "count": len(ids),
                    "tokens": tokens,
                    "split_prompts": splits,
                    "seconds": secs,
            }
            write_json_atomic(os.path.join(out_dir, f"vecs_{idx:04d}.json"), sidecar)
            outputs[str(idx)] = sidecar
            status.update(outputs=dict(outputs))
            os.remove(chunks_path)
            os.remove(ready_path)

            total_tokens += tokens
            total_secs += secs
            done.append(idx)
            status.update(
                shards_done=done,
                tokens_done=total_tokens,
                tok_per_s=total_tokens / total_secs if total_secs else 0.0,
                last_shard_tok_per_s=tokens / secs if secs else 0.0,
                current_shard=None,
            )
            if os.path.exists(os.path.join(root, "STOP")):
                status.update(state="stopped")
                return 0

        status.update(state="done")
        return 0
    except BaseException as err:  # noqa: BLE001 - report every failure to the driver
        status.update(state="error", error=f"{type(err).__name__}: {err}", trace=traceback.format_exc()[-4000:])
        return 1
    finally:
        stop_beat.set()
        shutil.rmtree(os.path.join(root, "__pycache__"), ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
