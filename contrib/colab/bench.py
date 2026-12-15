#!/usr/bin/env python3
"""Throughput benchmark for the Colab embedding worker (runs on the VM).

Embeds a fixed, length-sorted sample of real prompts from one exported chunk
shard under several configurations (attention implementation, batch size,
torch.compile) and writes ``bench.json`` after every configuration, so a
partial run still reports. Launched detached by ``bench_colab.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker  # noqa: E402  (uploaded next to this file)


def write(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/zt")
    ap.add_argument("--model", default="google/embeddinggemma-2")
    ap.add_argument("--chunks", required=True, help="chunks_NNNN.jsonl.zst under --root")
    ap.add_argument("--sample", type=int, default=4000)
    ap.add_argument("--pip", nargs="*", default=["sentence-transformers>=6.1", "zstandard"])
    args = ap.parse_args()
    out_path = os.path.join(args.root, "bench.json")
    report: dict = {"state": "installing", "results": []}
    write(out_path, report)
    try:
        if args.pip:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *args.pip], check=True)
        import torch  # type: ignore

        report.update(state="loading", versions=worker.library_versions(),
                      gpu=torch.cuda.get_device_name(0), cpus=os.cpu_count())
        write(out_path, report)

        _, prompts = worker.read_chunk_shard(os.path.join(args.root, args.chunks))
        random.Random(7).shuffle(prompts)
        prompts = prompts[: args.sample]

        # The production backend (token-budget batching, OOM halving).
        backend = worker.SentenceTransformersBackend(args.model, 256, None, 0)
        auto_budget = backend.batch_tokens
        report["default_attn"] = getattr(
            backend.model[0].auto_model.config, "_attn_implementation", None)
        t0 = time.time()
        lengths = backend.token_lengths(prompts)
        report["tokenize_only_tok_per_s"] = round(sum(lengths) / (time.time() - t0))
        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        prompts = [prompts[i] for i in order]
        lengths = [lengths[i] for i in order]
        total_tokens = sum(min(n, backend.max_len) for n in lengths)
        report.update(sample=len(prompts), sample_tokens=total_tokens, auto_budget=auto_budget,
                      mean_len=round(total_tokens / len(prompts), 1), max_len=max(lengths),
                      model_max_len=backend.max_len)
        write(out_path, report)

        def run(label: str, batch_size: int, budget: int) -> None:
            report["state"] = f"running {label}"
            write(out_path, report)
            backend.batch_size, backend.batch_tokens, backend.oom_retries = batch_size, budget, 0
            try:
                backend.embed(prompts[:64], lengths[:64])  # warmup
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                backend.embed(prompts, lengths)
                torch.cuda.synchronize()
                secs = time.time() - t
                report["results"].append({
                    "config": label, "batch_size": batch_size, "batch_tokens": budget,
                    "seconds": round(secs, 2), "tok_per_s": round(total_tokens / secs),
                    "chunks_per_s": round(len(prompts) / secs, 1),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    "oom_retries": backend.oom_retries,
                })
            except Exception as err:
                torch.cuda.empty_cache()
                report["results"].append({"config": label, "error": repr(err)[:400]})
            write(out_path, report)

        run("production bs=256", 256, auto_budget)
        run("bs=1024", 1024, auto_budget)
        run("bs=1024 2x budget", 1024, auto_budget * 2)
        run("bs=4096 4x budget", 4096, auto_budget * 4)
        ok = [r for r in report["results"] if "tok_per_s" in r]
        best = max(ok, key=lambda r: r["tok_per_s"]) if ok else None
        if best:
            try:
                backend.model[0].auto_model = torch.compile(
                    backend.model[0].auto_model, dynamic=True)
                run(f"compile + {best['config']}", best["batch_size"], best["batch_tokens"])
            except Exception as err:  # compile support varies by torch/transformers
                report["results"].append({"config": "compile", "error": repr(err)[:400]})
        report["state"] = "done"
    except Exception as err:
        report.update(state="error", error=repr(err)[:1000], trace=traceback.format_exc()[-3000:])
    write(out_path, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
