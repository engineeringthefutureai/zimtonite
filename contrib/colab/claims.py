"""Shard claims shared by every embedder of one export (Colab lanes, local GPUs).

A claim is ``claims/NNNN.claim`` in the export directory, created atomically
(O_EXCL) and kept fresh by touching it while the shard is being embedded. A
claim whose mtime is older than ``STALE_SECS`` belongs to a dead embedder and
may be taken over, one contender at a time (``NNNN.takeover`` lock). Finished
shards are recognised by their vector file, so a claim only guards work in
progress.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

CLAIM_DIR = "claims"
STALE_SECS = 15 * 60
# A takeover lock is held for a few file operations; one older than this was
# left by an embedder that died mid-takeover.
TAKEOVER_LOCK_STALE_SECS = 60


def _path(export_dir: Path, idx: int) -> Path:
    return Path(export_dir) / CLAIM_DIR / f"{idx:04d}.claim"


def owner_id(kind: str) -> str:
    return f"{kind}@{socket.gethostname()}:{os.getpid()}"


def read_owner(export_dir: Path, idx: int) -> str | None:
    try:
        return json.loads(_path(export_dir, idx).read_text(encoding="utf-8")).get("owner")
    except (OSError, ValueError):
        return None


def is_fresh(export_dir: Path, idx: int) -> bool:
    try:
        return time.time() - _path(export_dir, idx).stat().st_mtime < STALE_SECS
    except OSError:
        return False


def claimed_by_other(export_dir: Path, idx: int, owner: str) -> bool:
    return is_fresh(export_dir, idx) and read_owner(export_dir, idx) != owner


def claim(export_dir: Path, idx: int, owner: str) -> bool:
    """Claims shard ``idx`` for ``owner``; False if someone else holds a fresh claim."""
    path = _path(export_dir, idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_owner(export_dir, idx) == owner:
            refresh(export_dir, idx)
            return True
        if is_fresh(export_dir, idx):
            return False
        return _take_over_stale(export_dir, idx, owner)
    return _create(path, owner)


def _create(path: Path, owner: str) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"owner": owner, "since": time.time()}, fh)
    return True


def _take_over_stale(export_dir: Path, idx: int, owner: str) -> bool:
    """Replaces a stale claim, letting only one contender do so.

    Check-then-unlink is not atomic: a slower contender that saw the claim as
    stale could unlink the fresh claim another contender just created, and
    both would embed the shard. Takeovers are therefore serialised by an
    O_EXCL lock file, and staleness is re-checked while holding it.
    """
    path = _path(export_dir, idx)
    lock = path.with_suffix(".takeover")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        try:
            if time.time() - lock.stat().st_mtime > TAKEOVER_LOCK_STALE_SECS:
                lock.unlink()  # abandoned by a dead contender; retry next round
        except OSError:
            pass
        return False
    os.close(fd)
    try:
        if path.exists():
            if read_owner(export_dir, idx) == owner:
                return True
            if is_fresh(export_dir, idx):
                return False  # another contender took it over first
            try:
                path.unlink()  # still stale: its embedder is gone
            except FileNotFoundError:
                pass
        return _create(path, owner)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def refresh(export_dir: Path, idx: int) -> None:
    try:
        os.utime(_path(export_dir, idx))
    except OSError:
        pass


def release(export_dir: Path, idx: int, owner: str) -> None:
    if read_owner(export_dir, idx) == owner:
        try:
            _path(export_dir, idx).unlink()
        except OSError:
            pass
