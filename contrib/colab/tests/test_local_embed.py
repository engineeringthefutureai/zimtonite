"""local_embed.py against a fake OpenAI-compatible embeddings server."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import claims  # noqa: E402
import worker  # noqa: E402
from test_colab_driver import DIMS, make_export  # noqa: E402

FULL = 16
MAX_CHARS = 60  # prompts longer than this get the vLLM-style context error


class FakeServer(BaseHTTPRequestHandler):
    backend = worker.FakeBackend(FULL)

    def log_message(self, *args):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    key = None
    fail_next = 0  # answer this many embedding requests with 503 (outage)
    delay = 0.0  # seconds per embedding request
    skew = False  # serve different vectors (a restarted server with another model)

    def _authorized(self):
        if self.key and self.headers.get("Authorization") != f"Bearer {self.key}":
            self._send(401, {"error": {"message": "Unauthorized"}})
            return False
        return True

    def do_GET(self):
        if not self._authorized():
            return
        self._send(200, {"data": [{"id": "fake-gemma"}]})

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if not self._authorized():
            return
        if FakeServer.delay:
            time.sleep(FakeServer.delay)
        if FakeServer.fail_next > 0:
            FakeServer.fail_next -= 1
            return self._send(503, {"error": {"message": "restarting"}})
        req = json.loads(body)
        if any(len(p) > MAX_CHARS for p in req["input"]):
            return self._send(400, {"error": {"message": "This model's maximum context length is 2048 tokens"}})
        vecs = self.backend.embed([("other model " + p) if FakeServer.skew else p for p in req["input"]])
        self._send(200, {"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)],
                         "usage": {"prompt_tokens": sum(len(p) // 4 for p in req["input"])}})


class BudgetBatchesTest(unittest.TestCase):
    def test_long_prompts_get_small_requests(self):
        import local_embed
        prompts = ["x" * 40] * 6 + ["y" * 4000] * 4  # ~11 and ~1001 tokens
        batches = local_embed.budget_batches(list(range(10)), prompts, max_prompts=4, max_tokens=2100)
        self.assertEqual(batches, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        self.assertEqual(sorted(i for b in batches for i in b), list(range(10)))
        # A single prompt above the budget still gets its own request.
        self.assertEqual(local_embed.budget_batches([0], ["z" * 100000], 4, 100), [[0]])


class LocalEmbedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.export = Path(self.tmp.name) / "export"
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def make(self, reference_ok=True):
        manifest = make_export(self.export, shards=4, per_shard=5)
        prompt = "title: none | text: parity"
        vec = FakeServer.backend.embed([prompt])[0] if reference_ok else [1.0] + [0.0] * (FULL - 1)
        manifest["reference_samples"] = [{"chunk_id": 1, "prompt": prompt, "vector": vec}]
        # One over-long prompt in shard 3 forces the split path.
        lines = [json.dumps({"id": 900 + i, "n": 5, "p": f"title: none | text: chunk {i} " + "word " * (30 if i == 0 else 1)})
                 for i in range(5)]
        (self.export / "chunks_0003.jsonl.zst").write_bytes(worker.zstd_compress(("\n".join(lines) + "\n").encode()))
        (self.export / "spool_manifest.json").write_text(json.dumps(manifest))
        return manifest

    def run_tool(self, *extra, env=None):
        return subprocess.run([sys.executable, str(HERE.parent / "local_embed.py"), str(self.export),
                               "--url", self.url, "--batch", "2", *extra],
                              capture_output=True, text=True, timeout=120, env=env)

    def test_embeds_unclaimed_shards_in_colab_format(self):
        self.make()
        self.assertTrue(claims.claim(self.export, 2, "colab-a@vm:1"))
        res = self.run_tool("--shards", "1-3")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        made = sorted(p.name for p in self.export.glob("vecs_*.f16.zst"))
        self.assertEqual(made, ["vecs_0001.f16.zst", "vecs_0003.f16.zst"], res.stdout)
        dims, ids, vecs = worker.decode_vector_shard(worker.zstd_decompress(
            (self.export / "vecs_0003.f16.zst").read_bytes()))
        want_ids, prompts = worker.read_chunk_shard(str(self.export / "chunks_0003.jsonl.zst"))
        self.assertEqual((dims, ids), (DIMS, want_ids))
        expect = worker.truncate_normalize(FakeServer.backend.embed([prompts[1]])[0], DIMS)
        self.assertGreater(worker.cosine(vecs[1], expect), 0.999)
        self.assertAlmostEqual(sum(x * x for x in vecs[0]), 1.0, places=2)  # split + mean, normalized
        self.assertIn("1 split", res.stdout)
        self.assertEqual(claims.read_owner(self.export, 2), "colab-a@vm:1")
        self.assertFalse((self.export / "claims" / "0001.claim").exists())

    def test_api_key_from_environment(self):
        import os
        self.make()
        FakeServer.key = "s3cret-test-key"
        try:
            res = self.run_tool("--shards", "1", env={**os.environ, "VLLM_API_KEY": ""})
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("401 Unauthorized", res.stdout + res.stderr)
            res = self.run_tool("--shards", "1", env={**os.environ, "VLLM_API_KEY": "s3cret-test-key"})
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertNotIn("s3cret-test-key", res.stdout + res.stderr)
            self.assertTrue((self.export / "vecs_0001.f16.zst").exists())
        finally:
            FakeServer.key = None

    def test_resumes_from_checkpoint(self):
        import struct
        import local_embed
        self.make()
        # A checkpoint for shard 1 with chunk 2 done (with a marker vector) and a torn tail.
        ck = local_embed.Checkpoint(self.export, 1, DIMS, 5)
        ck.load()
        marker = [1.0] + [0.0] * (DIMS - 1)
        ck.append([2], [local_embed.pack_f16(marker)])
        ck.close(remove=False)
        with open(ck.path, "ab") as fh:
            fh.write(struct.pack("<I", 3) + b"\x00\x01")  # torn record: dropped on resume
        res = self.run_tool("--shards", "1")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("resuming, 1/5 chunks already embedded", res.stdout)
        _, ids, vecs = worker.decode_vector_shard(worker.zstd_decompress(
            (self.export / "vecs_0001.f16.zst").read_bytes()))
        self.assertEqual(vecs[2], marker, "resumed vector kept, not recomputed")
        _, prompts = worker.read_chunk_shard(str(self.export / "chunks_0001.jsonl.zst"))
        expect = worker.truncate_normalize(FakeServer.backend.embed([prompts[3]])[0], DIMS)
        self.assertGreater(worker.cosine(vecs[3], expect), 0.999, "torn record recomputed")
        self.assertFalse(ck.path.exists(), "checkpoint removed once the shard is written")

    def test_waits_out_a_server_outage(self):
        self.make()
        FakeServer.fail_next = 0
        res = None
        try:
            FakeServer.fail_next = 4  # a burst of 503s, as while vLLM restarts
            res = self.run_tool("--shards", "0", "--batch", "5")
        finally:
            FakeServer.fail_next = 0
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("unreachable", res.stdout)
        self.assertIn("back after", res.stdout)
        self.assertTrue((self.export / "vecs_0000.f16.zst").exists())

    def test_one_server_down_the_other_does_all(self):
        self.make()
        dead = "http://127.0.0.1:9/v1"  # nothing listens on the discard port
        res = self.run_tool("--shards", "0-2", "--url", dead)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("127.0.0.1:9/v1: not available", res.stdout)
        self.assertEqual(sorted(p.name for p in self.export.glob("vecs_*.f16.zst")),
                         ["vecs_0000.f16.zst", "vecs_0001.f16.zst", "vecs_0002.f16.zst"])

    def test_kill_releases_claims_and_keeps_checkpoint(self):
        import signal
        import time
        self.make()
        FakeServer.delay = 0.5
        try:
            proc = subprocess.Popen([sys.executable, str(HERE.parent / "local_embed.py"), str(self.export),
                                     "--url", self.url, "--batch", "1", "--concurrency", "1", "--shards", "0"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            part = self.export / "partial" / "0000.part"
            deadline = time.time() + 30
            while time.time() < deadline and not (part.exists() and part.stat().st_size > 30):
                time.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=30)
        finally:
            FakeServer.delay = 0.0
        self.assertIn("claims released", out)
        self.assertFalse((self.export / "claims" / "0000.claim").exists(), out)
        self.assertTrue(part.exists(), "checkpoint kept for the next run")
        self.assertFalse((self.export / "vecs_0000.f16.zst").exists())

    def test_kill_during_outage_exits_promptly(self):
        import signal
        self.make()
        FakeServer.delay = 0.3
        try:
            proc = subprocess.Popen([sys.executable, str(HERE.parent / "local_embed.py"), str(self.export),
                                     "--url", self.url, "--batch", "1", "--concurrency", "2", "--shards", "0"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            part = self.export / "partial" / "0000.part"
            deadline = time.time() + 30
            while time.time() < deadline and not (part.exists() and part.stat().st_size > 30):
                time.sleep(0.2)
            FakeServer.fail_next = 10**6  # the server "crashes": requests ride out the outage
            time.sleep(2)
            t0 = time.time()
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=20)
            self.assertLess(time.time() - t0, 10, out)
        finally:
            FakeServer.delay = 0.0
            FakeServer.fail_next = 0
        self.assertIn("claims released", out)
        self.assertFalse((self.export / "claims" / "0000.claim").exists(), out)

    def test_server_back_with_other_model_is_caught(self):
        self.make()
        FakeServer.delay = 0.3
        try:
            proc = subprocess.Popen([sys.executable, str(HERE.parent / "local_embed.py"), str(self.export),
                                     "--url", self.url, "--batch", "1", "--concurrency", "2", "--shards", "0"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            part = self.export / "partial" / "0000.part"
            deadline = time.time() + 30
            while time.time() < deadline and not (part.exists() and part.stat().st_size > 30):
                time.sleep(0.2)
            kept = part.stat().st_size
            FakeServer.skew = True
            FakeServer.fail_next = 3  # a short outage: the restart
            out, _ = proc.communicate(timeout=60)
        finally:
            FakeServer.delay = 0.0
            FakeServer.skew = False
            FakeServer.fail_next = 0
        self.assertIn("left out", out)
        self.assertFalse((self.export / "vecs_0000.f16.zst").exists(), out)
        self.assertEqual(part.stat().st_size, kept, "no result from the changed server was recorded")

    def test_parity_mismatch_refuses(self):
        self.make(reference_ok=False)
        res = self.run_tool()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("parity", res.stdout + res.stderr)
        self.assertEqual(list(self.export.glob("vecs_*")), [])


if __name__ == "__main__":
    unittest.main()
