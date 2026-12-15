#!/usr/bin/env python3
"""Runs bench.py on a fresh Colab GPU and prints the throughput table.

Usage: bench_colab.py EXPORT_DIR --gpu L4 [--shard 0] [--sample 4000]

Uploads worker.py, bench.py and one exported chunk shard, runs the benchmark
inside a kernel execution (so Colab keeps the session alive), polls
``bench.json`` over the Contents API and always stops the VM at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import shlex
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zt_colab as zc  # noqa: E402

LAUNCH_BENCH = """
import time
args = json.loads(BENCH_ARGS_JSON)
logf = open(ROOT + '/bench.log', 'ab')
p = subprocess.Popen([sys.executable, ROOT + '/bench.py', '--root', ROOT, *args],
                     stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     env=dict(os.environ, PYTHONUNBUFFERED='1'))
while p.poll() is None:
    time.sleep(30)
    print('bench alive', time.strftime('%H:%M:%S'), flush=True)
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export_dir")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--sample", type=int, default=4000)
    ap.add_argument("--model", default="google/embeddinggemma-2")
    ap.add_argument("--colab", default=os.environ.get("ZT_COLAB_CLI", "colab"))
    ap.add_argument("--timeout-mins", type=float, default=40)
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    export_dir = Path(args.export_dir)
    manifest = json.loads((export_dir / zc.MANIFEST).read_text())
    shard = next(s for s in manifest["shards"] if int(s["index"]) == args.shard)
    cfg = Path.home() / ".config" / "colab-cli" / "zt-bench.json"
    exe = shlex.split(args.colab) + ["--config", str(cfg)]
    session = f"zt-bench-{secrets.token_hex(3)}"
    colab = zc.Colab(exe, session)
    out_local = Path(f"/tmp/zt-bench-{session}.json")
    holder = None
    try:
        zc.log(f"allocating {args.gpu} ({session}) ...")
        alloc_deadline = time.time() + 30 * 60
        while True:
            res = colab.new(args.gpu)
            if res.returncode == 0:
                break
            msg = (res.stderr or res.stdout).strip()
            if not zc.is_retryable_alloc_error(msg) or time.time() > alloc_deadline:
                raise SystemExit(f"allocation failed: {msg[-300:]}")
            zc.log(f"{args.gpu} not available yet; retrying in 60s")
            time.sleep(60)
        zc.log(f"{args.gpu} allocated")
        zc.retry(lambda: colab.exec_py(zc.MKDIRS, timeout=180), "prepare VM directories")
        colab.upload(HERE / "worker.py", f"{zc.REMOTE_ROOT}/worker.py")
        colab.upload(HERE / "bench.py", f"{zc.REMOTE_ROOT}/bench.py")
        colab.upload(export_dir / shard["chunks_file"], f"{zc.REMOTE_ROOT}/{shard['chunks_file']}")
        bench_args = ["--model", args.model, "--chunks", shard["chunks_file"],
                      "--sample", str(args.sample)]
        code = f"BENCH_ARGS_JSON = {json.dumps(json.dumps(bench_args))}\n" + LAUNCH_BENCH
        kernel_log = Path(f"/tmp/zt-bench-{session}.kernel.log")
        holder = colab.exec_background(code, kernel_log)
        launches = 1
        zc.log("benchmark running ...")
        deadline = time.time() + args.timeout_mins * 60
        last = None
        report: dict = {}
        while time.time() < deadline:
            time.sleep(20)
            try:
                colab.download(f"{zc.REMOTE_ROOT}/bench.json", out_local)
                report = json.loads(out_local.read_text())
            except (zc.ColabError, OSError, ValueError):
                # The launch exec can lose its connection before the kernel runs
                # it (seen on L4): relaunch while the benchmark has not started.
                if holder.poll() is not None and launches < 4:
                    launches += 1
                    zc.log(f"launch exec exited ({holder.returncode}); relaunching ({launches}/4)")
                    holder = colab.exec_background(code, kernel_log)
                continue
            n = len(report.get("results", []))
            if (report.get("state"), n) != last:
                last = (report.get("state"), n)
                zc.log(f"state={report.get('state')} results={n}")
            if report.get("state") in ("done", "error"):
                break
        print(json.dumps(report, indent=1))
        return 0
    finally:
        if holder is not None and holder.poll() is None:
            holder.terminate()
        zc.log(f"stopping {session} ...")
        colab.stop()


if __name__ == "__main__":
    sys.exit(main())
