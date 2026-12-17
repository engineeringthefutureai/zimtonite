"""Local tests for the Colab driver and worker (no network, no GPU).

Run: python3 -m unittest discover -s contrib/colab/tests -v
Needs either the ``zstandard`` module or the ``zstd`` command.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import worker  # noqa: E402
import zt_colab  # noqa: E402

DIMS = 8


def make_export(root: Path, shards: int = 3, per_shard: int = 5, samples: bool = False) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "job_id": "00000000-0000-0000-0000-000000000001",
        "book_slug": "test_book",
        "zim_uuid": "zim",
        "chunker_version": 3,
        "adapter": "openai_compatible",
        "model_id": "google/embeddinggemma-300m",
        "dimensions": DIMS,
        "normalization": "l2",
        "query_prefix": "task: search result | query: ",
        "doc_prefix": "title: none | text: ",
        "vector_format": "f16",
        "total_chunks": shards * per_shard,
        "total_tokens_estimated": 0,
        "shard_chunks": per_shard,
        "shards": [],
        "reference_samples": [],
    }
    chunk_id = 2**64 - 1  # exercise full u64 range
    for idx in range(shards):
        lines = []
        for _ in range(per_shard):
            lines.append(json.dumps({"id": chunk_id, "n": 12, "p": f"title: none | text: Doc {chunk_id}\n\nbody"}))
            chunk_id -= 7
        name = f"chunks_{idx:04d}.jsonl.zst"
        (root / name).write_bytes(worker.zstd_compress(("\n".join(lines) + "\n").encode()))
        manifest["shards"].append({
            "index": idx, "first_chunk": idx * per_shard, "chunks_file": name,
            "chunks_count": per_shard, "tokens_estimated": 12 * per_shard,
            "vectors_file": f"vecs_{idx:04d}.f16.zst",
        })
    if samples:
        manifest["reference_samples"] = [{"chunk_id": 1, "prompt": "title: none | text: x", "vector": [1.0] + [0.0] * (DIMS - 1)}]
    (root / zt_colab.MANIFEST).write_text(json.dumps(manifest))
    return manifest


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.export = self.base / "spool" / "job.colab"
        self.home = self.base / "fake-home"
        os.environ["FAKE_COLAB_HOME"] = str(self.home)
        os.environ.pop("FAKE_COLAB_FAIL_NEW", None)
        self.colab = f"{sys.executable} {HERE / 'fake_colab.py'}"

    def tearDown(self):
        self.tmp.cleanup()

    def run_driver(self, *extra: str) -> int:
        args = ["run", str(self.export), "--colab", self.colab, "--fake", "--skip-install",
                "--allow-no-parity", "--poll", "0.2", "--retry-secs", "0.1", "--ahead", "2", *extra]
        with redirect_stdout(io.StringIO()) as out:
            code = zt_colab.main(args)
        self.output = out.getvalue()
        return code

    def calls(self) -> list[list[str]]:
        path = self.home / "calls.log"
        return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []

    def assert_vectors_match_chunks(self, manifest: dict) -> None:
        for shard in manifest["shards"]:
            ids, _ = worker.read_chunk_shard(str(self.export / shard["chunks_file"]))
            data = worker.zstd_decompress((self.export / shard["vectors_file"]).read_bytes())
            dims, vec_ids, vecs = worker.decode_vector_shard(data)
            self.assertEqual(dims, DIMS)
            self.assertEqual(sorted(vec_ids), sorted(ids))
            for v in vecs:
                self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0, delta=1e-2)

    def test_full_run_retries_gpu_embeds_all_and_stops_vm(self):
        os.environ["FAKE_COLAB_FAIL_NEW"] = "1"
        manifest = make_export(self.export)
        self.assertEqual(self.run_driver("--progress-secs", "0"), 0, self.output)
        self.assertIn("zimtonite index test_book --external-embed", self.output)
        self.assertRegex(self.output, r"\[\d/3 shards\] \| worker ")
        self.assert_vectors_match_chunks(manifest)
        names = [c[0] for c in self.calls()]
        self.assertEqual(names.count("new"), 2, "retried after pool exhaustion")
        execs = [c for c in self.calls() if c[0] == "exec"]
        self.assertIn(["--timeout", "0"], [c[-2:] for c in execs],
                      "worker runs inside a kernel execution without an idle limit")
        self.assertEqual(names[-1], "stop")
        self.assertFalse(any((self.home / "sessions").iterdir()), "VM stopped")
        state = json.loads((self.export / zt_colab.STATE).read_text())
        self.assertIsNone(state["session"])
        self.assertFalse(list(self.export.glob("*.part")))

    def test_rerun_only_embeds_missing_shards(self):
        manifest = make_export(self.export)
        self.assertEqual(self.run_driver(), 0, self.output)
        (self.export / "vecs_0001.f16.zst").unlink()
        (self.home / "calls.log").unlink()
        self.assertEqual(self.run_driver(), 0, self.output)
        uploads = [c for c in self.calls() if c[0] == "upload" and "chunks_" in c[-1] and c[-1].endswith(".zst")]
        self.assertEqual([Path(c[-1]).name for c in uploads], ["chunks_0001.jsonl.zst"])
        self.assert_vectors_match_chunks(manifest)

    def test_shards_option_embeds_only_the_selection(self):
        make_export(self.export)
        self.assertEqual(self.run_driver("--shards", "1"), 0, self.output)
        self.assertIn("2 shards remain", self.output)
        self.assertEqual(sorted(p.name for p in self.export.glob("vecs_*.f16.zst")),
                         ["vecs_0001.f16.zst"])
        self.assertEqual(self.run_driver("--shards", "0,2"), 0, self.output)
        self.assertIn("zimtonite index test_book --external-embed", self.output)

    def test_lanes_keep_separate_state_and_do_not_stop_each_other(self):
        make_export(self.export)
        # Lane "a" has a live session recorded; lane "b" must leave it alone.
        (self.export / "colab_state.a.json").write_text(json.dumps({"session": "zt-lane-a"}))
        self.assertEqual(self.run_driver("--lane", "b", "--shards", "0-1"), 0, self.output)
        self.assertNotIn(["stop", "-s", "zt-lane-a"], [c[:3] for c in self.calls()])
        self.assertTrue((self.export / "colab_state.b.json").exists())
        self.assertEqual(json.loads((self.export / "colab_state.a.json").read_text())["session"],
                         "zt-lane-a")
        self.assertEqual(self.run_driver("--lane", "c", "--shards", "2"), 0, self.output)
        self.assertIn("zimtonite index test_book --external-embed", self.output)
        zt_colab._LANE = None

    def test_shards_claimed_by_others_are_left_alone(self):
        import claims
        make_export(self.export)
        self.assertTrue(claims.claim(self.export, 1, "local@b60:1"))
        self.assertEqual(self.run_driver(), zt_colab.EXIT_INCOMPLETE, self.output)
        self.assertEqual(sorted(p.name for p in self.export.glob("vecs_*.f16.zst")),
                         ["vecs_0000.f16.zst", "vecs_0002.f16.zst"])
        self.assertEqual(claims.read_owner(self.export, 1), "local@b60:1", "foreign claim kept")
        self.assertFalse((self.export / "claims" / "0000.claim").exists(), "own claims released")

    def test_lost_launch_connection_is_retried(self):
        make_export(self.export)
        os.environ["FAKE_COLAB_LOSE_LAUNCH"] = "1"
        try:
            code = self.run_driver()
        finally:
            del os.environ["FAKE_COLAB_LOSE_LAUNCH"]
        self.assertEqual(code, 0, self.output)
        self.assertIn("worker launch 1/3: launch exec exited (1); launching again", self.output)
        self.assertEqual(len(list(self.export.glob("vecs_*.f16.zst"))), 3)

    def test_nothing_to_do_does_not_provision(self):
        make_export(self.export, shards=1)
        self.assertEqual(self.run_driver(), 0)
        (self.home / "calls.log").unlink()
        self.assertEqual(self.run_driver(), 0)
        self.assertNotIn("new", [c[0] for c in self.calls()])

    def test_budget_cap_stops_early_and_reports_incomplete(self):
        make_export(self.export, shards=4)
        code = self.run_driver("--max-units", "0.0000001", "--ahead", "1")
        self.assertEqual(code, zt_colab.EXIT_INCOMPLETE, self.output)
        self.assertEqual(self.calls()[-1][0], "stop")
        done = zt_colab.done_shards(self.export, json.loads((self.export / zt_colab.MANIFEST).read_text()))
        self.assertLess(len(done), 4)

    def test_worker_error_is_reported_with_log_and_vm_stopped(self):
        manifest = make_export(self.export, shards=1)
        manifest["shards"][0]["chunks_count"] = 99  # worker rejects the shard
        (self.export / zt_colab.MANIFEST).write_text(json.dumps(manifest))
        self.assertEqual(self.run_driver(), zt_colab.EXIT_INCOMPLETE, self.output)
        self.assertIn("worker failed", self.output)
        self.assertIn("manifest says 99", self.output)
        self.assertTrue((self.export / "worker.log").exists())
        self.assertEqual(self.calls()[-1][0], "stop")
        self.assertNotIn("exec", [c[0] for c in self.calls()[-6:]], "polling avoids the kernel")

    def test_missing_parity_samples_refused_without_flag(self):
        make_export(self.export)
        with self.assertRaises(SystemExit):
            zt_colab.main(["run", str(self.export), "--colab", self.colab])

    def test_find_export_by_book(self):
        make_export(self.export)
        found = zt_colab.find_export_dir(self.base / "spool", "test_book")
        self.assertEqual(found, self.export)


class ProgressLineTest(unittest.TestCase):
    def test_progress_line_shows_shard_progress_rate_and_eta(self):
        shards = {0: {"tokens_estimated": 1000}, 1: {"tokens_estimated": 1000}}
        st = {"state": "embedding", "current_shard": 1, "shard_chunks_done": 8192,
              "shard_chunks_total": 20000, "shard_tokens_done": 500, "live_tok_per_s": 100.0}
        line = zt_colab.progress_line(st, shards, {0}, 1.25, __import__("time").time() - 120)
        self.assertIn("[1/2 shards]", line)
        self.assertIn("shard 1: 8,192/20,000 chunks", line)
        self.assertIn("100 tok/s", line)
        self.assertIn("~1.2 units", line)
        self.assertIn("ETA ~0 min", line)


class TokenBudgetBatchingTest(unittest.TestCase):
    def test_batches_respect_token_budget_and_halve_on_oom(self):
        if worker.np is None:
            self.skipTest("numpy not installed")

        class FakeOOM(Exception):
            pass

        class FakeTorch:
            class cuda:
                OutOfMemoryError = FakeOOM

                @staticmethod
                def empty_cache():
                    pass

        backend = worker.SentenceTransformersBackend.__new__(worker.SentenceTransformersBackend)
        backend.torch, backend.batch_size, backend.batch_tokens = FakeTorch, 256, 1000
        backend.max_len, backend.oom_retries = 2048, 0
        seen = []

        def encode(batch):
            seen.append(len(batch))
            if len(batch) > 4:
                raise FakeOOM()
            return worker.np.ones((len(batch), 8), dtype="float32")

        backend._encode = encode
        out = backend.embed(["p"] * 30, [100] * 20 + [400] * 10)
        self.assertEqual(out.shape, (30, 8))
        self.assertTrue(all(n <= 10 for n in seen), seen)  # 10 x 100 tokens
        self.assertGreater(backend.oom_retries, 0)


class ShardSpecTest(unittest.TestCase):
    def test_parse_ranges_and_reject_unknown(self):
        avail = set(range(10))
        self.assertIsNone(zt_colab.parse_shard_spec(None, avail))
        self.assertEqual(zt_colab.parse_shard_spec("0", avail), {0})
        self.assertEqual(zt_colab.parse_shard_spec("2-4, 7", avail), {2, 3, 4, 7})
        with self.assertRaises(SystemExit):
            zt_colab.parse_shard_spec("8-12", avail)
        with self.assertRaises(SystemExit):
            zt_colab.parse_shard_spec("x", avail)


class LivenessTest(unittest.TestCase):
    def test_stale_heartbeat_and_startup_grace(self):
        live = zt_colab.Liveness(stale_secs=60, grace_secs=300)
        t0 = live.started
        self.assertFalse(live.dead(t0 + 200), "no status yet, within grace")
        self.assertTrue(live.dead(t0 + 301), "never started")
        live.observe({"updated_at": 1.0}, now=t0 + 10)
        self.assertFalse(live.dead(t0 + 60))
        live.observe({"updated_at": 1.0}, now=t0 + 65)  # unchanged beat
        self.assertTrue(live.dead(t0 + 71))
        live.observe({"updated_at": 2.0}, now=t0 + 72)
        self.assertFalse(live.dead(t0 + 100))


class AllocErrorTest(unittest.TestCase):
    def test_capacity_errors_retry_and_entitlement_errors_fail(self):
        real_503 = ("[colab] Backend returned HTTP 503 while allocating G4. If this is a newly "
                    "entitled or first-time Colab account, open https://colab.research.google.com/ "
                    "once in a browser to accept the Colab Terms of Service.")
        self.assertTrue(zt_colab.is_retryable_alloc_error(real_503))
        self.assertTrue(zt_colab.is_retryable_alloc_error("ReadTimeout"))
        self.assertFalse(zt_colab.is_retryable_alloc_error("HTTP 400: G4 not available on this plan"))
        self.assertFalse(zt_colab.is_retryable_alloc_error("no entitlement for accelerator"))


class WorkerTest(unittest.TestCase):
    def test_worker_reports_in_shard_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_export(root / "export", shards=1, per_shard=5)
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "todo.json").write_text(json.dumps({"shards": [0]}))
            (root / "in").mkdir()
            src = root / "export" / "chunks_0000.jsonl.zst"
            (root / "in" / src.name).write_bytes(src.read_bytes())
            (root / "in" / "chunks_0000.ready").write_text(worker.sha256_file(str(src)))
            code = worker.main(["--root", str(root), "--fake", "--progress-chunks", "2"])
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(code, 0, status)
            self.assertEqual(status["state"], "done")
            self.assertEqual(status["shard_chunks_done"], 5)
            self.assertEqual(status["shard_chunks_total"], 5)
            data = worker.zstd_decompress((root / "out" / "vecs_0000.f16.zst").read_bytes())
            _, ids, _ = worker.decode_vector_shard(data)
            self.assertEqual(sorted(ids), sorted(worker.read_chunk_shard(str(src))[0]))

    def test_split_body_windows_cover_text(self):
        body = " ".join(f"w{i}" for i in range(400))
        parts = worker.split_body(body, 4)
        self.assertEqual(len(parts), 4)
        self.assertEqual(" ".join(parts).split(), body.split())

    def test_overlong_prompts_are_split_and_pooled(self):
        backend = worker.FakeBackend(32)
        backend.max_len = 10  # fake lengths are len(prompt) // 4
        prompts = ["title: none | text: short", "title: none | text: " + "word " * 100]
        vecs, tokens, splits = worker.embed_prompts(backend, prompts, DIMS, "title: none | text: ")
        self.assertEqual(splits, 1)
        self.assertEqual(len(vecs), 2)
        for v in vecs:
            self.assertAlmostEqual(math.sqrt(sum(float(x) ** 2 for x in v)), 1.0, places=5)

    def test_parity_gate_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_export(root / "export", shards=1, samples=True)
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "todo.json").write_text(json.dumps({"shards": [0]}))
            original = worker.SentenceTransformersBackend
            worker.SentenceTransformersBackend = lambda *a, **k: worker.FakeBackend(32)
            try:
                code = worker.main(["--root", str(root), "--model", "x/y"])
            finally:
                worker.SentenceTransformersBackend = original
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(code, 1)
            self.assertEqual(status["state"], "error")
            self.assertIn("parity gate failed", status["error"])


class UsageCheckTest(unittest.TestCase):
    def test_hung_usage_check_is_not_fatal(self):
        colab = zt_colab.Colab(["colab"], "s")

        def hang(*_args, **_kwargs):
            raise zt_colab.ColabError("`colab usage` timed out after 120s")

        colab.run = hang
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(colab.usage(), (None, None))
        self.assertIn("compute-unit check failed", out.getvalue())


if __name__ == "__main__":
    unittest.main()
