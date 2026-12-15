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
        from sentence_transformers import SentenceTransformer  # type: ignore

        report.update(state="loading", versions=worker.library_versions(),
                      gpu=torch.cuda.get_device_name(0), cpus=os.cpu_count())
        write(out_path, report)

        _, prompts = worker.read_chunk_shard(os.path.join(args.root, args.chunks))
        random.Random(7).shuffle(prompts)
        prompts = prompts[: args.sample]

        def load(attn: str):
            m = SentenceTransformer(args.model, device="cuda", model_kwargs={
                "torch_dtype": torch.bfloat16, "attn_implementation": attn})
            return m

        model = load("sdpa")
        tok = model.tokenizer
        t0 = time.time()
        lengths = [len(x) for x in tok(prompts, add_special_tokens=True, truncation=False)["input_ids"]]
        report["tokenize_only_tok_per_s"] = sum(lengths) / (time.time() - t0)
        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        prompts = [prompts[i] for i in order]
        total_tokens = sum(min(n, model.max_seq_length) for n in lengths)
        report.update(sample=len(prompts), sample_tokens=total_tokens,
                      mean_len=total_tokens / len(prompts), max_len=max(lengths))
        write(out_path, report)

        def run(model, label: str, batch_size: int) -> None:
            report["state"] = f"running {label}"
            write(out_path, report)
            model.encode(prompts[:batch_size], batch_size=batch_size, prompt="",
                         convert_to_numpy=True, show_progress_bar=False)  # warmup
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            model.encode(prompts, batch_size=batch_size, prompt="", convert_to_numpy=True,
                         show_progress_bar=False)
            torch.cuda.synchronize()
            secs = time.time() - t
            report["results"].append({
                "config": label, "batch_size": batch_size, "seconds": round(secs, 2),
                "tok_per_s": round(total_tokens / secs),
                "chunks_per_s": round(len(prompts) / secs, 1),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            })
            write(out_path, report)

        for bs in (64, 256, 1024):
            run(model, f"sdpa bs={bs}", bs)
        del model
        torch.cuda.empty_cache()
        eager = load("eager")
        run(eager, "eager bs=256", 256)
        del eager
        torch.cuda.empty_cache()
        try:
            compiled = load("sdpa")
            compiled[0].auto_model = torch.compile(compiled[0].auto_model, dynamic=True)
            run(compiled, "sdpa+compile bs=256", 256)
        except Exception as err:  # compile support varies by torch/transformers
            report["results"].append({"config": "sdpa+compile bs=256", "error": repr(err)[:500]})
        report["state"] = "done"
    except Exception as err:
        report.update(state="error", error=repr(err)[:1000], trace=traceback.format_exc()[-3000:])
    write(out_path, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
