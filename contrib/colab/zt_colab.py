#!/usr/bin/env python3
"""Run zimtonite external embedding on a Google Colab GPU with one command.

Drives the official ``colab`` CLI (``uv tool install google-colab-cli``):
provisions a GPU runtime, uploads prompt shards exported by
``zimtonite index BOOK --external-embed``, runs ``worker.py`` detached on the
VM, downloads and verifies vector shards, and always stops the runtime.
No SSH, tunnels, notebooks or Google Drive are involved.

Rerunning the same command resumes: verified vector shards are skipped.

    zt_colab.py run spool/<job_id>.colab --gpu G4 --max-units 120
    zt_colab.py run --book wikipedia_en_all_maxi_2026-08      # finds the export
    zt_colab.py status spool/<job_id>.colab                     # local progress
    zt_colab.py cleanup spool/<job_id>.colab                    # stop a leftover VM

Standard library only (Python 3.9+).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims  # noqa: E402  (shared with local_embed.py)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker.py"
MANIFEST = "spool_manifest.json"
STATE = "colab_state.json"
REMOTE_ROOT = "/content/zt"
JSON_TAG = "ZTJSON:"
EXIT_INCOMPLETE = 3

# Remote paths are rooted at $ZT_CONTENT_ROOT (default /content) inside code
# executed on the VM, so the fake CLI used in tests can remap them.
REMOTE_PRELUDE = (
    "import os, json, sys, subprocess\n"
    "ROOT = os.environ.get('ZT_CONTENT_ROOT', '/content') + '/zt'\n"
)


def log(msg: str) -> None:
    print(f"[zt-colab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ColabError(RuntimeError):
    pass


class Colab:
    """Thin wrapper around the ``colab`` CLI for one named session."""

    def __init__(self, exe: list[str], session: str, verbose: bool = False):
        self.exe = exe
        self.session = session
        self.verbose = verbose

    def run(self, args: list[str], timeout: float = 900, check: bool = True) -> subprocess.CompletedProcess:
        cmd = self.exe + args
        if self.verbose:
            log("$ " + " ".join(shlex.quote(c) for c in cmd))
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as err:
            partial = (err.stderr or b"")
            partial = partial.decode("utf-8", "replace") if isinstance(partial, bytes) else partial
            hint = f"; last output: {partial.strip()[-400:]}" if partial and partial.strip() else ""
            raise ColabError(f"`colab {args[0]}` timed out after {timeout:.0f}s{hint}") from err
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-1500:]
            raise ColabError(f"`colab {' '.join(args[:1])}` failed ({proc.returncode}): {detail}")
        return proc

    def s(self) -> list[str]:
        return ["-s", self.session]

    def new(self, gpu: str) -> subprocess.CompletedProcess:
        return self.run(["new", *self.s(), "--gpu", gpu], timeout=600, check=False)

    def stop(self) -> None:
        self.run(["stop", *self.s()], timeout=180, check=False)

    def install(self, packages: list[str]) -> None:
        self.run(["install", *self.s(), *packages], timeout=1800)

    def upload(self, local: Path, remote: str) -> None:
        self.run(["upload", *self.s(), str(local), remote], timeout=3600)

    def download(self, remote: str, local: Path) -> None:
        self.run(["download", *self.s(), remote, str(local)], timeout=3600)

    def rm(self, remote: str) -> None:
        self.run(["rm", *self.s(), remote], timeout=300, check=False)

    def exec_py(self, code: str, timeout: float = 300) -> dict:
        """Runs Python on the VM kernel and returns its tagged JSON output."""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(REMOTE_PRELUDE + code)
            path = fh.name
        try:
            proc = self.run(["exec", *self.s(), "-f", path, "--timeout", "120"], timeout=timeout)
        finally:
            os.unlink(path)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(JSON_TAG):
                return json.loads(line[len(JSON_TAG):])
        raise ColabError(f"no result from remote exec: {proc.stdout[-500:]} {proc.stderr[-500:]}")

    def exec_background(self, code: str, log_path: Path) -> subprocess.Popen:
        """Starts a long-running kernel execution and returns the local CLI process.

        Colab keeps a session alive only while its kernel is active, so the
        worker runs inside a kernel execution instead of fully detached.
        ``--timeout 0`` disables the CLI's idle-output limit.
        """
        fd, path = tempfile.mkstemp(suffix=".py")
        with os.fdopen(fd, "w") as fh:
            fh.write(REMOTE_PRELUDE + code)
        cmd = self.exe + ["exec", *self.s(), "-f", path, "--timeout", "0"]
        if self.verbose:
            log("$ " + " ".join(shlex.quote(c) for c in cmd))
        out = open(log_path, "ab")
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        out.close()
        proc.script_path = path  # type: ignore[attr-defined]
        return proc

    def usage(self) -> tuple[float | None, float | None]:
        """Returns (balance, rate); (None, None) when the CLI fails or hangs.

        A failed balance check must never end a run: callers treat None as
        "unknown" and try again on the next poll.
        """
        try:
            proc = self.run(["usage"], timeout=120, check=False)
        except ColabError as err:
            log(f"compute-unit check failed ({err}); will retry")
            return None, None
        text = proc.stdout + proc.stderr
        bal = re.search(r"balance:\s*([0-9.]+)", text, re.I)
        rate = re.search(r"rate:\s*([0-9.]+)", text, re.I)
        return (float(bal.group(1)) if bal else None, float(rate.group(1)) if rate else None)


# Remote snippets ------------------------------------------------------------

MKDIRS = """
for d in (ROOT, ROOT + '/in', ROOT + '/out'):
    os.makedirs(d, exist_ok=True)
for name in ('STOP', 'status.json'):
    try:
        os.remove(os.path.join(ROOT, name))
    except FileNotFoundError:
        pass
print('ZTJSON:' + json.dumps({'ok': True, 'free_gb': __import__('shutil').disk_usage(ROOT).free / 1e9}))
"""

LAUNCH = """
import time
args = json.loads(WORKER_ARGS_JSON)
pidfile = ROOT + '/worker.pid'
def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
p = None
try:
    pid = int(open(pidfile).read())  # a relaunch adopts the worker it already started
    if not alive(pid):
        pid = None
except (OSError, ValueError):
    pid = None
if pid is None:
    logf = open(ROOT + '/worker.log', 'ab')
    p = subprocess.Popen([sys.executable, ROOT + '/worker.py', '--root', ROOT, *args],
                         stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED='1'))
    pid = p.pid
    with open(pidfile, 'w') as fh:
        fh.write(str(pid))
print('ZTJSON:' + json.dumps({'pid': pid}), flush=True)
# Keep this execution (and so the kernel) busy while the worker runs: Colab
# reclaims sessions whose kernel stays idle.
while (p.poll() is None) if p else alive(pid):
    time.sleep(60)
    print('worker alive', time.strftime('%H:%M:%S'), flush=True)
print('ZTJSON:' + json.dumps({'exit': p.returncode if p else None}), flush=True)
"""

# Re-attaches a busy execution to an already running worker (after the local
# `colab exec` client of LAUNCH exited, e.g. on a dropped connection).
# Compute units per hour measured on Colab Pro (2026-12); G4 is a third-party estimate.
GPU_UNITS_PER_HOUR = {"T4": 1.32, "L4": 2.73, "A100": 9.59, "G4": 10.0, "H100": 15.0}

LAUNCH_ATTEMPTS = 3

ACTIVE_STATES = {"starting", "installing", "loading_model", "parity", "waiting_input", "embedding"}

HOLD = """
import time
pid = WORKER_PID
def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
while alive(pid):
    time.sleep(60)
    print('worker alive', time.strftime('%H:%M:%S'), flush=True)
"""

# Polling goes through the Contents API (`colab download` of status.json, which
# the worker rewrites at least every 20 s) instead of the kernel, so a busy or
# wedged kernel cannot stall monitoring. The kernel is only used to create
# directories and to launch the worker.


# Local helpers -------------------------------------------------------------


class Liveness:
    """Tracks the worker heartbeat (``status.json`` ``updated_at``) in local time."""

    def __init__(self, stale_secs: float, grace_secs: float):
        self.stale_secs = stale_secs
        self.started = time.time()
        self.grace_secs = grace_secs
        self.last_beat: float | None = None
        self.last_change = time.time()

    def observe(self, status: dict | None, now: float | None = None) -> None:
        now = time.time() if now is None else now
        beat = (status or {}).get("updated_at")
        if beat is not None and beat != self.last_beat:
            self.last_beat = beat
            self.last_change = now

    def dead(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if self.last_beat is None:
            return now - self.started > self.grace_secs
        return now - self.last_change > self.stale_secs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(export_dir: Path) -> dict:
    path = export_dir / MANIFEST
    if not path.exists():
        raise SystemExit(f"{path} not found: run `zimtonite index BOOK --external-embed` first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def done_shards(export_dir: Path, manifest: dict) -> set[int]:
    return {
        int(s["index"])
        for s in manifest["shards"]
        if (export_dir / s["vectors_file"]).exists()
    }


def find_export_dir(spool_dir: Path, book: str) -> Path:
    matches = []
    for path in glob.glob(str(spool_dir / "*.colab" / MANIFEST)):
        try:
            with open(path, encoding="utf-8") as fh:
                if json.load(fh).get("book_slug") == book:
                    matches.append(Path(path).parent)
        except (OSError, ValueError):
            continue
    if not matches:
        raise SystemExit(f"no external-embed export for '{book}' under {spool_dir}")
    return max(matches, key=lambda p: (p / MANIFEST).stat().st_mtime)


# Per-lane state file: parallel drivers on one export (``--lane``) must not
# see, and stop, each other's sessions.
_LANE: str | None = None


def state_name() -> str:
    return f"colab_state.{_LANE}.json" if _LANE else STATE


def lane_file(name: str) -> str:
    """Per-lane name for a driver-local file in the export directory."""
    if not _LANE:
        return name
    stem, dot, ext = name.partition(".") if not name.startswith(".") else (name, "", "")
    return f"{stem}.{_LANE}{dot}{ext}" if dot else f"{name}.{_LANE}"


def read_state(export_dir: Path) -> dict:
    try:
        with open(export_dir / state_name(), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def write_state(export_dir: Path, state: dict) -> None:
    tmp = export_dir / f"{state_name()}.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, export_dir / state_name())


def retry(fn, what: str, attempts: int = 3, delay: float = 10.0):
    """Retries an idempotent remote operation on ColabError with linear backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except ColabError as err:
            if attempt == attempts:
                raise
            log(f"{what} failed ({err}); retry {attempt}/{attempts - 1} in {delay * attempt:.0f}s")
            time.sleep(delay * attempt)
    return None


def read_remote_status(colab: "Colab", export_dir: Path, quiet: bool = False) -> dict | None:
    """Downloads the worker's status.json via the Contents API (not the kernel)."""
    local = export_dir / lane_file("remote_status.json")
    try:
        if quiet:
            colab.download(f"{REMOTE_ROOT}/status.json", local)
        else:
            retry(lambda: colab.download(f"{REMOTE_ROOT}/status.json", local),
                  "read worker status", delay=5.0)
        with open(local, encoding="utf-8") as fh:
            return json.load(fh)
    except (ColabError, OSError, ValueError) as err:
        if not quiet:
            log(f"worker status unavailable: {err}")
        return None


def fetch_worker_log(colab: "Colab", export_dir: Path) -> None:
    """Saves worker.log from the VM next to the export and prints its tail."""
    local = export_dir / lane_file("worker.log")
    try:
        colab.download(f"{REMOTE_ROOT}/worker.log", local)
    except ColabError as err:
        log(f"could not fetch worker.log: {err}")
        return
    tail = local.read_text(encoding="utf-8", errors="replace")[-3000:]
    log(f"worker.log saved to {local}; tail:\n{tail}")


def hf_token_file(explicit: str | None) -> tuple[Path | None, bool]:
    """Returns ``(path, is_temporary)`` of a Hugging Face token file, if any."""
    if explicit:
        return Path(explicit), False
    if os.environ.get("HF_TOKEN"):
        fd, name = tempfile.mkstemp(prefix="zt-hf-")
        with os.fdopen(fd, "w") as fh:
            fh.write(os.environ["HF_TOKEN"])
        return Path(name), True
    default = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    return (default, False) if default.exists() else (None, False)


def fmt_hours(secs: float) -> str:
    return f"{secs / 3600:.1f} h" if secs >= 3600 else f"{secs / 60:.0f} min"


def progress_line(st: dict, shards: dict, done: set, spent: float, provisioned: float) -> str:
    """One-line live progress: current shard, throughput, budget, ETA."""
    state = st.get("state", "?")
    cur = st.get("current_shard")
    tps = st.get("live_tok_per_s") or st.get("tok_per_s") or 0.0
    parts = [f"[{len(done)}/{len(shards)} shards]", f"worker {state}"]
    remaining = sum(s["tokens_estimated"] for i, s in shards.items() if i not in done)
    if state == "embedding" and cur is not None and st.get("shard_chunks_total"):
        parts.append(f"shard {cur}: {st.get('shard_chunks_done', 0):,}/{st['shard_chunks_total']:,} chunks")
        remaining = max(0, remaining - int(st.get("shard_tokens_done", 0)))
    if tps:
        parts.append(f"{tps:,.0f} tok/s")
    parts.append(f"~{spent:.1f} units")
    parts.append(f"up {fmt_hours(time.time() - provisioned)}")
    if tps and remaining:
        parts.append(f"ETA ~{fmt_hours(remaining / tps)}")
    return " | ".join(parts)


def is_retryable_alloc_error(detail: str) -> bool:
    """True when ``colab new`` failed for lack of capacity (retry), not entitlement.

    The CLI's capacity message also mentions accepting the Colab terms, so
    transient HTTP statuses take precedence over keyword matches.
    """
    if re.search(r"\bHTTP (502|503|504|429)\b|\b(502|503|504|429)\b|capacity|unavailable|timed? ?out", detail, re.I):
        return True
    return not re.search(r"\b(400|401|403)\b|entitle|not allowed|quota", detail, re.I)


class _Terminate(Exception):
    pass


def _raise_terminate(signum, frame):  # noqa: ARG001
    raise _Terminate()


# Commands ------------------------------------------------------------------


def resolve_export_dir(args) -> Path:
    if args.export_dir:
        return Path(args.export_dir)
    if not args.book:
        raise SystemExit("give EXPORT_DIR or --book")
    spool = Path(args.spool_dir) if args.spool_dir else Path(os.environ.get("ZIMTONITE_DATA_DIR", ".")) / "spool"
    return find_export_dir(spool, args.book)


def cmd_status(args) -> int:
    export_dir = resolve_export_dir(args)
    manifest = load_manifest(export_dir)
    done = done_shards(export_dir, manifest)
    total = len(manifest["shards"])
    tok_left = sum(s["tokens_estimated"] for s in manifest["shards"] if int(s["index"]) not in done)
    print(json.dumps({
        "export_dir": str(export_dir),
        "book": manifest["book_slug"],
        "model": manifest["model_id"],
        "dimensions": manifest["dimensions"],
        "shards_done": len(done),
        "shards_total": total,
        "tokens_remaining_estimated": tok_left,
        "parity_samples": len(manifest.get("reference_samples") or []),
        "session": read_state(export_dir).get("session"),
    }, indent=2))
    return 0 if len(done) == total else EXIT_INCOMPLETE


def cmd_cleanup(args) -> int:
    export_dir = resolve_export_dir(args)
    state = read_state(export_dir)
    session = state.get("session")
    if not session:
        log("no recorded session")
        return 0
    Colab(shlex.split(args.colab), session, args.verbose).stop()
    state["session"] = None
    write_state(export_dir, state)
    log(f"stopped session {session}")
    return 0


def parse_shard_spec(spec: str | None, available: set[int]) -> set[int] | None:
    """Parses ``--shards`` ("0", "0-39", "40-79,100") into indexes; None selects all."""
    if not spec:
        return None
    picked: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            first, last = int(lo), int(hi) if sep else int(lo)
        except ValueError:
            raise SystemExit(f"--shards: bad range '{part}' (use e.g. 0-39,45)") from None
        if first > last:
            raise SystemExit(f"--shards: empty range '{part}'")
        picked.update(range(first, last + 1))
    unknown = sorted(picked - available)
    if unknown:
        raise SystemExit(f"--shards: no such shards {unknown[:5]} (export has {len(available)})")
    return picked


def cmd_run(args) -> int:
    export_dir = resolve_export_dir(args)
    manifest = load_manifest(export_dir)
    shards = {int(s["index"]): s for s in manifest["shards"]}
    done = done_shards(export_dir, manifest)
    selected = parse_shard_spec(args.shards, set(shards))
    claim_owner = claims.owner_id(f"colab-{_LANE or 'main'}")
    todo = [i for i in sorted(shards) if i not in done and (selected is None or i in selected)
            and not claims.claimed_by_other(export_dir, i, claim_owner)]
    book = manifest["book_slug"]
    if not todo and selected is not None:
        log(f"selected shards already embedded; {len(done)}/{len(shards)} done overall")
        return 0 if len(done) == len(shards) else EXIT_INCOMPLETE
    if not todo:
        log(f"all {len(shards)} shards already embedded for '{book}'")
        print(f"next: rerun `zimtonite index {book} --external-embed` (same options) to ingest and activate")
        return 0

    hf_model = args.hf_model or (manifest["model_id"] if "/" in manifest["model_id"] else None)
    if not hf_model and not args.fake:
        raise SystemExit(
            f"provider model '{manifest['model_id']}' is not a Hugging Face id; pass --hf-model"
        )
    if not manifest.get("reference_samples") and not args.allow_no_parity and not args.fake:
        raise SystemExit(
            "export has no parity reference samples (the online endpoint was unreachable during "
            "export); pass --allow-no-parity to embed without the safety gate"
        )

    exe = shlex.split(args.colab)
    tokens_left = sum(shards[i]["tokens_estimated"] for i in todo)
    log(f"book={book} model={manifest['model_id']} dims={manifest['dimensions']} "
        f"shards {len(done)}/{len(shards)} done, ~{tokens_left:,} tokens left")

    probe = Colab(exe, "probe", args.verbose)
    balance0, rate = probe.usage()
    if balance0 is not None:
        est_hours = tokens_left / max(args.assume_tps, 1) / 3600
        est_units = est_hours * (rate or args.assume_rate)
        log(f"compute units: balance {balance0:.1f}; estimate ~{fmt_hours(est_hours * 3600)} "
            f"≈ {est_units:.0f} units at {args.assume_tps:,} tok/s (cap --max-units {args.max_units})")
        if balance0 < args.min_balance:
            raise SystemExit(f"compute unit balance {balance0:.1f} is below --min-balance {args.min_balance}")

    state = read_state(export_dir)
    if state.get("session"):
        log(f"stopping leftover session {state['session']} from a previous run")
        Colab(exe, state["session"], args.verbose).stop()

    session = args.session or f"zt-{secrets.token_hex(3)}"
    colab = Colab(exe, session, args.verbose)
    state.update(session=session, started_at=time.time(), gpu=args.gpu)
    write_state(export_dir, state)

    old_handlers = {sig: signal.signal(sig, _raise_terminate) for sig in (signal.SIGTERM, signal.SIGHUP)}
    started = time.time()
    token_tmp: Path | None = None
    token_is_temp = False
    worker_launched = False
    holders: list[subprocess.Popen] = []
    claimed_now: set[int] = set()
    try:
        # 1. Provision (wait for the shared GPU pool if needed).
        deadline = time.time() + args.wait_gpu_mins * 60
        while True:
            proc = colab.new(args.gpu)
            if proc.returncode == 0:
                break
            detail = (proc.stderr or proc.stdout).strip()[-600:]
            if not is_retryable_alloc_error(detail):
                raise ColabError(f"cannot allocate {args.gpu}: {detail}")
            if time.time() > deadline:
                raise ColabError(f"no {args.gpu} available after {args.wait_gpu_mins} min: {detail}")
            log(f"{args.gpu} not available yet; retrying in {args.retry_secs}s ({detail.splitlines()[-1] if detail else 'no detail'})")
            time.sleep(args.retry_secs)
        provisioned = time.time()
        log(f"session {session} up with {args.gpu} in {provisioned - started:.0f}s")

        # 2. Setup.
        info = retry(lambda: colab.exec_py(MKDIRS, timeout=args.exec_timeout), "prepare VM directories")
        log(f"VM free disk: {info.get('free_gb', 0):.0f} GB")
        # Packages are installed by the detached worker itself: upgrading them
        # under the live kernel left later `colab exec` calls hanging.
        colab.upload(WORKER, f"{REMOTE_ROOT}/worker.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmpd = Path(tmp)
            (tmpd / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (tmpd / "todo.json").write_text(json.dumps({"shards": todo}), encoding="utf-8")
            colab.upload(tmpd / "manifest.json", f"{REMOTE_ROOT}/manifest.json")
            colab.upload(tmpd / "todo.json", f"{REMOTE_ROOT}/todo.json")
        if not args.fake:
            token_tmp, token_is_temp = hf_token_file(args.hf_token_file)
            if token_tmp:
                colab.upload(token_tmp, f"{REMOTE_ROOT}/hf_token")
                log("uploaded Hugging Face token (worker deletes it after reading)")

        worker_args = ["--batch-size", str(args.batch_size), "--parity-min", str(args.parity_min),
                       "--idle-exit-mins", str(args.idle_exit_mins)]
        if args.fake:
            worker_args.append("--fake")
        else:
            worker_args += ["--model", hf_model]
        if args.max_seq_len:
            worker_args += ["--max-seq-len", str(args.max_seq_len)]
        if args.batch_tokens:
            worker_args += ["--batch-tokens", str(args.batch_tokens)]
        if args.allow_no_parity:
            worker_args.append("--allow-no-parity")
        if not args.skip_install and args.pip:
            worker_args += ["--pip", *args.pip]
        worker_launched = True
        kernel_log = export_dir / lane_file("kernel.log")
        launch_code = f"WORKER_ARGS_JSON = {json.dumps(json.dumps(worker_args))}\n" + LAUNCH
        pid = None
        for attempt in range(1, LAUNCH_ATTEMPTS + 1):
            # Relaunching is safe: LAUNCH adopts a worker that already started.
            holder = colab.exec_background(launch_code, kernel_log)
            holders.append(holder)
            deadline = time.time() + max(args.exec_timeout, 120.0)
            why = None
            while pid is None and time.time() < deadline:
                time.sleep(2)
                st0 = read_remote_status(colab, export_dir, quiet=True)
                if st0 and st0.get("pid"):
                    pid = int(st0["pid"])
                elif holder.poll() is not None:
                    why = f"launch exec exited ({holder.returncode})"
                    break
            if pid is not None:
                break
            why = why or f"no worker status within {args.exec_timeout:.0f}s"
            if holder.poll() is None:
                holder.terminate()
            if attempt == LAUNCH_ATTEMPTS:
                raise ColabError(f"worker did not start after {attempt} launches ({why}); see {kernel_log}")
            log(f"worker launch {attempt}/{LAUNCH_ATTEMPTS}: {why}; launching again")
        log(f"worker started (pid {pid}); pipelining {len(todo)} shards, {args.ahead} ahead")
        floor_hit = False
        last_state = "starting"
        liveness = Liveness(args.stale_secs, grace_secs=max(args.stale_secs, 300.0))

        # 3. Pipeline: upload ahead, poll, download, verify.
        uploaded: list[int] = []
        pending = list(todo)
        fetched: set[int] = set()
        skipped: set[int] = set()
        stop_requested = False
        last_usage = time.time()
        spent = 0.0
        balance_known = balance0 is not None
        last_print = 0.0
        while True:
            in_flight = [i for i in uploaded if i not in fetched]
            while pending and len(in_flight) < args.ahead and not stop_requested:
                idx = pending.pop(0)
                if ((export_dir / shards[idx]["vectors_file"]).exists()
                        or not claims.claim(export_dir, idx, claim_owner)):
                    # Done or claimed by another embedder since this run started.
                    with tempfile.NamedTemporaryFile("w", suffix=".skip", delete=False) as fh:
                        pass
                    try:
                        retry(lambda: colab.upload(Path(fh.name), f"{REMOTE_ROOT}/in/chunks_{idx:04d}.skip"),
                              f"skip shard {idx}")
                    finally:
                        os.unlink(fh.name)
                    skipped.add(idx)
                    log(f"skipping shard {idx}: done or claimed by {claims.read_owner(export_dir, idx)}")
                    continue
                claimed_now.add(idx)
                src = export_dir / shards[idx]["chunks_file"]
                t0 = time.time()
                retry(lambda: colab.upload(src, f"{REMOTE_ROOT}/in/{shards[idx]['chunks_file']}"),
                      f"upload shard {idx}")
                with tempfile.NamedTemporaryFile("w", suffix=".ready", delete=False) as fh:
                    fh.write(sha256_file(src))
                try:
                    colab.upload(Path(fh.name), f"{REMOTE_ROOT}/in/chunks_{idx:04d}.ready")
                finally:
                    os.unlink(fh.name)
                mb = src.stat().st_size / 1e6
                log(f"uploaded shard {idx} ({mb:.0f} MB in {time.time() - t0:.0f}s)")
                uploaded.append(idx)
                in_flight.append(idx)

            if (holders[-1].poll() is not None and not stop_requested and len(holders) < 50
                    and last_state in ACTIVE_STATES):
                log(f"kernel hold exec exited ({holders[-1].returncode}); re-attaching to pid {pid}")
                holders.append(colab.exec_background(f"WORKER_PID = {int(pid)}\n" + HOLD, kernel_log))
            st = read_remote_status(colab, export_dir)
            liveness.observe(st)
            st = st or {"state": "starting"}
            last_state = st.get("state")
            for key, side in sorted((st.get("outputs") or {}).items(), key=lambda kv: int(kv[0])):
                idx = int(key)
                if idx in fetched:
                    continue
                shard = shards[idx]
                final = export_dir / shard["vectors_file"]
                part = export_dir / f"{shard['vectors_file']}.part"
                t0 = time.time()
                retry(lambda: colab.download(f"{REMOTE_ROOT}/out/{shard['vectors_file']}", part),
                      f"download shard {idx}")
                got = sha256_file(part)
                if got != side["sha256"] or int(side["count"]) != int(shard["chunks_count"]):
                    part.unlink(missing_ok=True)
                    raise ColabError(f"shard {idx}: download verification failed (sha/count mismatch)")
                os.replace(part, final)
                colab.rm(f"{REMOTE_ROOT}/out/{shard['vectors_file']}")
                colab.rm(f"{REMOTE_ROOT}/out/vecs_{idx:04d}.json")
                fetched.add(idx)
                claims.release(export_dir, idx, claim_owner)
                done.add(idx)
                tps = side["tokens"] / side["seconds"] if side.get("seconds") else 0
                log(f"shard {idx} done: {side['count']:,} vectors, {tps:,.0f} tok/s, "
                    f"downloaded in {time.time() - t0:.0f}s [{len(done)}/{len(shards)}]")

            state_name = st.get("state")
            if st.get("versions") and not state.get("versions"):
                state["versions"] = st["versions"]
                log(f"worker libraries: {st['versions']}")
            if st.get("parity") and not state.get("parity"):
                state["parity"] = st["parity"]
                write_state(export_dir, state)
                log(f"parity gate: {st['parity']}")
            if state_name == "error":
                raise ColabError(f"worker failed: {st.get('error')}")
            if liveness.dead() and state_name not in ("done", "stopped", "idle_exit"):
                raise ColabError(
                    f"worker heartbeat stale for {args.stale_secs:.0f}s (state={state_name})"
                )
            # Outputs are written before the worker changes state, so this probe
            # already fetched everything a finished worker produced.
            for i in uploaded:
                if i not in fetched:
                    claims.refresh(export_dir, i)
            if (all(i in fetched or i in skipped for i in todo)
                    or state_name in ("done", "stopped", "idle_exit")):
                break

            now = time.time()
            if now - last_usage >= args.usage_secs:
                bal, rate_now = colab.usage()
                rate = rate_now or rate
                if balance_known and bal is not None:
                    spent = balance0 - bal
                    # Other lanes spend from the same balance: honour the floor live.
                    if bal < args.min_balance and not stop_requested:
                        log(f"balance {bal:.1f} fell below --min-balance {args.min_balance}; "
                            "finishing current shard")
                        floor_hit = True
                last_usage = now
            if _LANE:
                # Parallel lanes share one balance: cap this lane by its own
                # session time at its GPU's rate (--min-balance guards the total).
                lane_rate = GPU_UNITS_PER_HOUR.get(args.gpu.upper(), args.assume_rate)
                spent = (now - provisioned) / 3600 * lane_rate
            elif not balance_known or spent <= 0:
                spent = (now - provisioned) / 3600 * (rate or args.assume_rate)
            if (spent >= args.max_units or floor_hit) and not stop_requested:
                if not floor_hit:
                    log(f"compute-unit cap reached ({spent:.1f} >= {args.max_units}); "
                        "finishing current shard")
                with tempfile.NamedTemporaryFile("w", suffix=".stop", delete=False) as fh:
                    pass
                try:
                    colab.upload(Path(fh.name), f"{REMOTE_ROOT}/STOP")
                finally:
                    os.unlink(fh.name)
                stop_requested = True
            if spent >= args.max_units * 1.15:
                log("hard budget cap exceeded; stopping now")
                break
            if now - last_print >= args.progress_secs:
                log(progress_line(st, shards, done, spent, provisioned))
                last_print = now
            time.sleep(args.poll)
    except (KeyboardInterrupt, _Terminate):
        log("interrupted")
    except ColabError as err:
        log(f"error: {err}")
        if worker_launched:
            fetch_worker_log(colab, export_dir)
    finally:
        for i in claimed_now:
            claims.release(export_dir, i, claim_owner)
        for h in holders:
            if h.poll() is None:
                h.terminate()
                try:
                    h.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    h.kill()
            try:
                os.unlink(h.script_path)  # type: ignore[attr-defined]
            except OSError:
                pass
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        if token_tmp and token_is_temp:
            token_tmp.unlink(missing_ok=True)
        if args.keep:
            log(f"--keep: leaving session {session} running (stop with `colab stop -s {session}`)")
        else:
            log(f"stopping session {session} ...")
            colab.stop()
            state["session"] = None
        state["last_run_secs"] = time.time() - started
        write_state(export_dir, state)

    done = done_shards(export_dir, manifest)
    log(f"{len(done)}/{len(shards)} shards embedded; runtime {fmt_hours(time.time() - started)}")
    if selected is not None and selected <= done and len(done) < len(shards):
        print(f"selected shards done; {len(shards) - len(done)} shards remain for other runs")
        return 0
    if len(done) == len(shards):
        print(f"next: rerun `zimtonite index {book} --external-embed` (same options) to ingest and activate")
        return 0
    print(f"incomplete: rerun `{Path(sys.argv[0]).name} run {export_dir}` to continue")
    return EXIT_INCOMPLETE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("export_dir", nargs="?", help="spool/<job_id>.colab export directory")
        p.add_argument("--book", help="find the export for this book slug instead")
        p.add_argument("--spool-dir", help="zimtonite spool dir (default $ZIMTONITE_DATA_DIR/spool)")
        p.add_argument("--colab", default=os.environ.get("ZT_COLAB_CLI", "colab"),
                       help="colab CLI command (default: colab)")
        p.add_argument("-v", "--verbose", action="store_true")
        p.add_argument("--lane", help="name for one of several parallel drivers on the same "
                                      "export (separate session state)")

    run = sub.add_parser("run", help="embed missing shards on a Colab GPU")
    common(run)
    run.add_argument("--gpu", default="G4", help="T4, L4, G4, A100, H100 (default G4)")
    run.add_argument("--shards", help="only embed these shard indexes, e.g. 0 or 0-39,45 "
                                      "(split work across sessions or machines)")
    run.add_argument("--max-units", type=float, default=60.0, help="compute-unit budget for this run")
    run.add_argument("--min-balance", type=float, default=5.0)
    run.add_argument("--hf-model", help="Hugging Face model id (default: manifest model_id)")
    run.add_argument("--hf-token-file", help="file holding a Hugging Face token for gated models")
    run.add_argument("--batch-size", type=int, default=256)
    run.add_argument("--batch-tokens", type=int, default=0,
                     help="max padded tokens per GPU batch (0 = derived from VRAM)")
    run.add_argument("--max-seq-len", type=int)
    run.add_argument("--parity-min", type=float, default=0.99)
    run.add_argument("--allow-no-parity", action="store_true")
    run.add_argument("--ahead", type=int, default=3, help="shards uploaded ahead of the GPU")
    run.add_argument("--poll", type=float, default=15.0, help="seconds between status polls")
    run.add_argument("--usage-secs", type=float, default=300.0)
    run.add_argument("--wait-gpu-mins", type=float, default=30.0)
    run.add_argument("--retry-secs", type=float, default=120.0)
    run.add_argument("--idle-exit-mins", type=float, default=15.0)
    run.add_argument("--exec-timeout", type=float, default=180.0,
                     help="seconds before a `colab exec` call is considered hung")
    run.add_argument("--stale-secs", type=float, default=180.0,
                     help="declare the worker dead after this long without a heartbeat")
    run.add_argument("--progress-secs", type=float, default=30.0, help="seconds between progress lines")
    run.add_argument("--assume-tps", type=int, default=80_000, help="tokens/s for estimates")
    run.add_argument("--assume-rate", type=float, default=10.0, help="units/hour when unknown")
    run.add_argument("--pip", nargs="+", default=["sentence-transformers>=6.1", "zstandard"],
                     help="packages the worker pip-installs on the VM before loading the model "
                          "(Colab preinstalls an older sentence-transformers; embeddinggemma-2 "
                          "needs >= 6.1)")
    run.add_argument("--skip-install", action="store_true")
    run.add_argument("--session", help="session name (default zt-<random>)")
    run.add_argument("--keep", action="store_true", help="do not stop the VM at the end")
    run.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    run.set_defaults(func=cmd_run)

    st = sub.add_parser("status", help="show local progress of an export")
    common(st)
    st.set_defaults(func=cmd_status)

    cl = sub.add_parser("cleanup", help="stop the session recorded for an export")
    common(cl)
    cl.set_defaults(func=cmd_cleanup)

    args = ap.parse_args(argv)
    global _LANE
    _LANE = args.lane
    if _LANE and not re.fullmatch(r"[A-Za-z0-9_-]+", _LANE):
        raise SystemExit("--lane: use letters, digits, '-' or '_'")
    if _LANE:
        # Parallel CLI processes must not share session state (see `colab skill`).
        cfg = Path.home() / ".config" / "colab-cli" / f"zt-lane-{_LANE}.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        args.colab = f"{args.colab} --config {shlex.quote(str(cfg))}"
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
