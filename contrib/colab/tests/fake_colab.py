#!/usr/bin/env python3
"""Minimal stand-in for the official ``colab`` CLI, for local driver tests.

Each session is a directory under ``$FAKE_COLAB_HOME/sessions/<name>/content``
that plays the VM's ``/content``. ``exec`` runs the given file with the local
Python and ``ZT_CONTENT_ROOT`` pointing at that directory. ``stop`` kills the
worker recorded in ``zt/status.json`` and deletes the session.

Env knobs: ``FAKE_COLAB_FAIL_NEW=N`` fails the first N ``new`` calls with a
pool-exhausted error; ``FAKE_COLAB_LOSE_LAUNCH=N`` drops the first N worker
launch executions with "Connection was lost." before they run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

HOME = Path(os.environ.get("FAKE_COLAB_HOME", "/tmp/fake-colab"))


def session_dir(name: str) -> Path:
    return HOME / "sessions" / name / "content"


def remote(name: str, path: str) -> Path:
    if not path.startswith("/content"):
        raise SystemExit(f"fake colab only maps /content paths, got {path}")
    return session_dir(name) / path[len("/content"):].lstrip("/")


def require(name: str) -> None:
    if not session_dir(name).exists():
        print(f"session '{name}' not found", file=sys.stderr)
        raise SystemExit(1)


def bump(counter: str) -> int:
    path = HOME / counter
    n = int(path.read_text()) if path.exists() else 0
    path.write_text(str(n + 1))
    return n + 1


def main() -> int:
    HOME.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("new", "stop", "install", "upload", "download", "rm", "exec", "usage", "sessions"):
        p = sub.add_parser(name)
        p.add_argument("-s", "--session")
        p.add_argument("--gpu")
        p.add_argument("-f", "--file")
        p.add_argument("--timeout")
        p.add_argument("rest", nargs="*")
    args = ap.parse_args()

    with open(HOME / "calls.log", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(sys.argv[1:]) + "\n")

    if args.cmd == "new":
        if bump("new_calls") <= int(os.environ.get("FAKE_COLAB_FAIL_NEW", "0")):
            print("[colab] Backend returned HTTP 503 while allocating G4. If this is a newly "
                  "entitled or first-time Colab account, open https://colab.research.google.com/ "
                  "once in a browser to accept the Colab Terms of Service. Otherwise, capacity for "
                  "this runtime may be temporarily unavailable; wait and retry.", file=sys.stderr)
            return 1
        session_dir(args.session).mkdir(parents=True, exist_ok=True)
        print(f"created session {args.session} ({args.gpu})")
    elif args.cmd == "stop":
        root = session_dir(args.session)
        status = root / "zt" / "status.json"
        if status.exists():
            try:
                os.kill(int(json.loads(status.read_text())["pid"]), signal.SIGKILL)
            except (OSError, ValueError, KeyError):
                pass
        shutil.rmtree(root.parent, ignore_errors=True)
        print(f"stopped {args.session}")
    elif args.cmd == "install":
        require(args.session)
    elif args.cmd == "upload":
        require(args.session)
        local, dest = args.rest
        target = remote(args.session, dest)
        if not target.parent.exists():
            print(f"404: directory {target.parent} does not exist", file=sys.stderr)
            return 1
        shutil.copyfile(local, target)
    elif args.cmd == "download":
        require(args.session)
        src, local = args.rest
        shutil.copyfile(remote(args.session, src), local)
    elif args.cmd == "rm":
        require(args.session)
        remote(args.session, args.rest[0]).unlink(missing_ok=True)
    elif args.cmd == "exec":
        require(args.session)
        env = dict(os.environ, ZT_CONTENT_ROOT=str(session_dir(args.session)))
        with open(args.file, encoding="utf-8") as fh:
            is_launch = "WORKER_ARGS_JSON" in fh.read()
        if is_launch and bump("launches") <= int(os.environ.get("FAKE_COLAB_LOSE_LAUNCH", "0")):
            print("RuntimeError: Connection was lost.", file=sys.stderr)
            return 1
        return subprocess.run([sys.executable, args.file], env=env).returncode
    elif args.cmd == "usage":
        used = len(list((HOME / "sessions").glob("*"))) if (HOME / "sessions").exists() else 0
        print("Current balance: 187.5 compute units")
        print("Usage rate: 10.05/hr")
        print(f"Active assignments: {used}")
    elif args.cmd == "sessions":
        for p in sorted((HOME / "sessions").glob("*")):
            print(p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
