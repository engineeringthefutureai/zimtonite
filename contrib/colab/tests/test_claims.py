"""Shard claim takeover semantics (claims.py)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import claims  # noqa: E402


class ClaimTakeoverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.export = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make_stale(self, idx: int) -> None:
        old = time.time() - claims.STALE_SECS - 10
        os.utime(claims._path(self.export, idx), (old, old))

    def test_stale_claim_is_taken_over_once(self):
        self.assertTrue(claims.claim(self.export, 3, "dead@x:1"))
        self.make_stale(3)
        self.assertTrue(claims.claim(self.export, 3, "a@x:2"))
        self.assertEqual(claims.read_owner(self.export, 3), "a@x:2")
        self.assertFalse(claims.claim(self.export, 3, "b@x:3"))
        self.assertFalse(claims._path(self.export, 3).with_suffix(".takeover").exists())

    def test_slow_contender_does_not_delete_fresh_takeover(self):
        # Both contenders saw the stale claim; "a" finished its takeover first.
        self.assertTrue(claims.claim(self.export, 4, "dead@x:1"))
        self.make_stale(4)
        self.assertTrue(claims.claim(self.export, 4, "a@x:2"))
        # "b" now proceeds with its (outdated) stale verdict.
        self.assertFalse(claims._take_over_stale(self.export, 4, "b@x:3"))
        self.assertEqual(claims.read_owner(self.export, 4), "a@x:2")

    def test_takeover_in_progress_blocks_other_contenders(self):
        self.assertTrue(claims.claim(self.export, 5, "dead@x:1"))
        self.make_stale(5)
        lock = claims._path(self.export, 5).with_suffix(".takeover")
        lock.touch()
        self.assertFalse(claims.claim(self.export, 5, "b@x:3"))
        self.assertTrue(lock.exists(), "a live takeover lock is left alone")

        # A lock abandoned by a dead contender is cleared, then takeover succeeds.
        old = time.time() - claims.TAKEOVER_LOCK_STALE_SECS - 10
        os.utime(lock, (old, old))
        self.assertFalse(claims.claim(self.export, 5, "b@x:3"))
        self.assertFalse(lock.exists())
        self.assertTrue(claims.claim(self.export, 5, "b@x:3"))
        self.assertEqual(claims.read_owner(self.export, 5), "b@x:3")


if __name__ == "__main__":
    unittest.main()
