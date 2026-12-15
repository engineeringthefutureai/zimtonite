# Offline Colab Semantic Indexing

Design for offloading Stage 3 (embedding) of large ZIM archives, such as full
English Wikipedia, to a transient Google Colab GPU runtime. The operator runs
one command; no notebook, browser session, SSH, or HTTP tunnel is involved.

Status: implemented (`zimtonite index --external-embed`, `contrib/colab/`) and
tested end to end locally against the real 100-article ZIM using a fake
`colab` CLI and hash embeddings. Phase 0 throughput and parity measurements on
real Colab hardware are still pending; replace numbers marked *estimate* with
measured values. Operator guide: [contrib/colab/README.md](../contrib/colab/README.md).

---

## 1. Motivation & Viability

Local Stage 3 on homelab GPUs runs at roughly 31k tokens/s. Full English
Wikipedia is about 2.7–4.5B embedding tokens (2–3B after optional filters), so a
local build takes 24–40 h — and every new Wikipedia ZIM (new `zim_uuid`) or
`chunker_version` bump forces a full re-embed.

Google AI Pro (~$20/month) includes ~200 Colab compute units (CU). The G4
runtime (RTX PRO 6000 Blackwell Server Edition, 96 GB) is measured by third
parties at ~10 CU/h, i.e. ~20 G4 hours per month. Not reserved: G4 comes from
a shared pool and may be unavailable for minutes or hours.

What matters for Zimtonite:

- **VRAM is irrelevant.** A ~300M-parameter embedding model needs 1–2 GB.
  The useful property is BF16 tensor throughput per compute unit, where G4
  should beat L4 and A100 runtimes (verify in Phase 0).
- **Throughput (estimate):** small encoders are usually CPU/tokenizer/launch
  bound before they are FLOP bound, so plan for **60–150k tokens/s**, not the
  theoretical 300k+. That is **5–12 h ≈ 50–120 CU** for full Wikipedia —
  inside one Pro month, typically across 2–3 sessions.
- **No tunnels, no ZIM upload.** Only the formatted chunk text (~4–6 GB zstd)
  goes up and ~3–5 GB of f16 vectors come back.

Non-goals: serving queries from Colab (query embeddings stay on the always-on
local endpoint), running Colab as a `batch_url` behind a tunnel, LLM serving.

---

## 2. End-to-End Flow

```mermaid
flowchart LR
    subgraph Local["Local machine (has the .zim)"]
        IDX1["zimtonite index BOOK --external-embed<br/>Stage 1-2 + export shards, pause"]
        DRV["contrib/colab/zt_colab.py run DIR<br/>(drives the colab CLI)"]
        IDX2["zimtonite index BOOK --external-embed<br/>ingest vectors, Stage 4-5"]
        IDX1 --> DRV --> IDX2
    end
    subgraph Colab["Colab G4 runtime (transient)"]
        W["worker.py<br/>BF16 sentence-transformers"]
    end
    DRV -- "colab upload chunks_NNNN + .ready" --> W
    W -- "colab download vecs_NNNN" --> DRV
```

One command wraps all three steps:

```bash
contrib/colab/embed-book.sh wikipedia_en_all_maxi_2026-08 --max-units 120
```

### One-time operator setup

```bash
uv tool install google-colab-cli      # official CLI, Linux/macOS
# open https://colab.research.google.com once and accept the Colab terms
colab sessions                        # sign in (copy/paste code; token cached in keyring)
huggingface-cli login                 # only if the model is gated (EmbeddingGemma is)
```

---

## 3. Phase 1 — Export (`zimtonite index --external-embed`)

`--external-embed` is a flag on the normal durable job; it does not add a
separate pipeline. In **Full** mode, Stage 1 (scan) and Stage 2 (Tantivy +
chunk spool) run unchanged, and keyword search goes live at the end of Stage 2
as usual. In **Semantic** mode, Stage 2 runs with the same checkpoints but
writes only the chunk spool (no Tantivy), for a keyword index that is built
or imported elsewhere from the same ZIM and `chunker_version`.

Stage 3 is then replaced by the *external embed* path:

1. **Export (once per job).** If `spool/<job_id>.colab/spool_manifest.json` is
   missing, stream the existing chunk spool into shards:
   - `chunks_NNNN.jsonl.zst` — one JSON object per line:
     `{"id": <chunk_id u64>, "n": <estimated tokens>, "p": "<prompt>"}`.
   - `p` is the exact string the HTTP path would send:
     `doc_prefix + format_chunk_for_embedding(record)`. The Colab worker is
     therefore format-agnostic and never re-implements title/prefix rules.
   - Default shard size: `--external-shard-chunks 200000` (~60 MB in,
     ~100 MB of vectors out; ~120 MB in at ~500 tokens/chunk). Small shards keep `colab upload`/`download`
     reliable and lose little work when a runtime is reclaimed.
   - **Reference samples for parity:** 32 prompts spread across the spool are
     embedded through the provider's **online** `base_url` (the endpoint that
     will embed queries in production) and stored as f32 vectors. If the
     endpoint is unreachable the export still succeeds without samples, and
     the worker refuses to run unless `--allow-no-parity` is passed.
   - The manifest is written last (atomic rename), so its presence marks a
     complete export.
2. **Ingest available vector shards** (in shard order, see Phase 3).
3. If shards are missing, **pause** the job with
   `awaiting external vectors: K/M shards ingested (export dir: …)`.
   Keyword search keeps working while paused.

The flag is persisted in the job checkpoint (`external_embed: true`), so a later
resume (CLI or admin UI) does not silently fall back to HTTP embedding. When
no resumable job exists and the active index already matches the ZIM,
chunker, and provider, `--external-embed` refuses to start a new build
unless `--reindex` is passed, so an accidental rerun cannot cost GPU hours.

Only the `openai-compatible` adapter is accepted: the Gemini model cannot run
on Colab.

### `spool_manifest.json`

```json
{
  "format_version": 1,
  "job_id": "…",
  "book_slug": "wikipedia_en_all_maxi_2026-08",
  "zim_uuid": "…",
  "chunker_version": 3,
  "adapter": "openai-compatible",
  "model_id": "google/embeddinggemma-2",
  "dimensions": 256,
  "normalization": "l2",
  "query_prefix": "task: search result | query: ",
  "doc_prefix": "title: none | text: ",
  "vector_format": "f16",
  "total_chunks": 12500000,
  "total_tokens_estimated": 2400000000,
  "shard_chunks": 200000,
  "shards": [
    { "index": 0, "chunks_file": "chunks_0000.jsonl.zst", "chunks_count": 200000,
      "tokens_estimated": 38000000, "vectors_file": "vecs_0000.f16.zst" }
  ],
  "reference_samples": [
    { "chunk_id": 123, "prompt": "title: none | text: …", "vector": [0.01, …] }
  ]
}
```

No secrets ever appear in the manifest.

---

## 4. Phase 2 — Colab Run (`contrib/colab/zt_colab.py`)

A stdlib-only Python driver that runs on the operator's machine and drives the
official `colab` CLI. It uses only `colab new/install/upload/exec/download/rm/
stop/usage` — the "Colab way" — with no SSH and no tunnels.

```bash
python3 contrib/colab/zt_colab.py run spool/<job_id>.colab \
  --gpu G4 --max-units 120 --hf-model google/embeddinggemma-300m
```

### Driver loop

1. **Pre-flight:** check `colab` is installed and authenticated, read
   `colab usage` (balance, rate). Stop any session a previous run left behind
   (recorded in `colab_state.json`). Compute the remaining shard list from
   locally verified `vecs_NNNN.f16.zst` files.
2. **Provision:** `colab new -s zt-<id> --gpu G4`, retrying while the pool is
   empty for up to `--wait-gpu-mins`. A `finally` block and SIGINT/SIGTERM
   handlers always run `colab stop -s zt-<id>`.
3. **Setup:** `colab install sentence-transformers zstandard`, upload
   `worker.py`, the manifest, a `todo.json` shard list and (if present) the
   local Hugging Face token as a file the worker reads once and deletes.
4. **Launch detached:** a short `colab exec` starts `worker.py` as a detached
   subprocess on the VM, so no long-lived websocket is needed (the CLI idle
   timeout defaults to 30 s and the runtime proxy token expires after 1 h).
5. **Pipeline:** keep `--ahead` (default 3) input shards uploaded ahead of the
   GPU. Each upload is followed by a `chunks_NNNN.ready` marker holding the
   file's SHA-256; the worker verifies it before use. Every `--poll` seconds a
   tiny `colab exec` reads the worker's `status.json` (this also counts as
   kernel activity). Finished `vecs_NNNN.f16.zst` files are downloaded,
   checked against the worker-reported SHA-256 and record count, renamed
   atomically into the export dir, and removed from the VM.
6. **Stop conditions:** all shards done; worker error (e.g. parity failure);
   compute-unit budget `--max-units` reached (the worker is asked to finish
   its current shard first); or Ctrl-C. In every case the VM is stopped.
7. **Resume:** simply rerun the same command. Verified shards are skipped, so
   the 24 h session cap, a reclaimed runtime, a dropped laptop connection or
   "no G4 available" only cost the in-flight shard.

Safety nets when the driver dies without running its `finally` block: the
worker exits after `--idle-exit-mins` (default 15) without new input, which
lets Colab reclaim the idle VM; the next driver run stops the recorded
session; `zt_colab.py cleanup` stops it manually.

### Worker (`contrib/colab/worker.py`)

- Loads the model once in BF16 with `sentence-transformers`
  (`model_kwargs={"torch_dtype": torch.bfloat16}`); EmbeddingGemma does not
  support fp16 activations.
- **Parity gate (critical):** embeds the manifest's `reference_samples`,
  applies Matryoshka truncation + L2 normalization, and aborts unless every
  cosine similarity is `>= --parity-min` (default 0.99). This catches wrong
  checkpoints, pooling, prefixes, or dimensions before hours are spent, and
  also checks BF16 Colab weights against the quantized GGUF/llama.cpp model
  that embeds queries locally.
- Per shard: verify SHA-256, decode, compute real token lengths with the
  model tokenizer, sort by length (sentence-transformers also sorts within
  each `encode` call) and encode with `--batch-size`.
- **Context overflow:** mirrors `embed_batch_resilient` in
  `src/index/runner.rs`. Prompts within 10% over `max_seq_length` are
  truncated; longer ones have their prefix removed, the body split into
  equal non-overlapping windows, each window re-prefixed and embedded, then
  mean-pooled and L2-normalized.
- **Matryoshka:** slice to `dimensions`, renormalize (same as
  `truncate_and_l2_normalize` in `src/embed/math.rs`), write f16.
- Writes `vecs_NNNN.f16.zst` and a `vecs_NNNN.json` sidecar (SHA-256, count,
  tokens, seconds) atomically; updates `status.json` with throughput.
- `--fake` mode produces deterministic hash vectors without torch, used by
  the local end-to-end test with a fake `colab` CLI.

### Vector shard format (`vecs_NNNN.f16.zst`)

zstd-compressed, little-endian:

| Field | Type |
| --- | --- |
| magic | `ZMTCV001` (8 bytes) |
| dims | `u32` |
| dtype | `u32` (`1` = f16, `2` = f32) |
| count | `u64` |
| records | `count × (chunk_id: u64, vector: dims × dtype)` |

Records may be in any order; ingest re-orders them by chunk id.

---

## 5. Phase 3 — Ingest & Activate (`zimtonite index --external-embed`, again)

Re-running the same command resumes the paused job:

1. Validate `spool_manifest.json` against the job: `job_id`, `zim_uuid`,
   `chunker_version`, `model_id`, `dimensions`, `doc_prefix` and
   `query_prefix` must equal the current provider and binary. Any mismatch
   is a hard error (**one model per index**).
2. For each shard in order, starting at the one holding
   `checkpoint.chunks_embedded`:
   - decode the vector shard; require matching `dims`, a record count equal
     to the chunk shard's count, **exactly the same chunk-id set** as the
     chunk shard, finite values and unit norm (±1e-2);
   - append vectors to the existing `.vecs` spool in chunk order and
     checkpoint `chunks_embedded` after each shard (durable and resumable).
3. When every shard is ingested, continue with the **existing** Stage 4
   (parallel usearch HNSW build) and Stage 5 (verify, write manifest,
   activate, delete spool). Stage 5 also deletes `spool/<job_id>.colab/`,
   which holds article text, preserving the pointer-only invariant.

In Full mode, Stage 2 built Tantivy in the same job, so every vector
`chunk_id` resolves through `TantivyBookIndex::lookup_pointers` by
construction. A Semantic-mode result only resolves against a keyword index of
the same ZIM UUID and `chunker_version` (chunk ids are derived from both):
move it with `zimtonite export --parts semantic` / `zimtonite import` to the
instance holding that keyword index, or import that index here.

---

## 6. Phase 0 — Validation on Real Colab Hardware (pending)

Run once before the full Wikipedia build (about 1–2 G4 hours):

```bash
zimtonite index wikipedia_en_100_full_2026-11 --external-embed --reindex
python3 contrib/colab/zt_colab.py run spool/<job_id>.colab --gpu G4 --max-units 20
```

Record and write back into this document:

| Question | Why |
| --- | --- |
| Tokens/s and CU/h on G4 (and L4 for comparison) | Real cost of full Wikipedia; go/no-go at ≥ 60k tok/s |
| Parity min cosine vs local serving endpoint | Must be ≥ 0.99 |
| Does a detached worker survive > 1 h with only polling execs? | Long shards depend on it |
| Upload/download speed and reliability for 60–150 MB files | Pipelining depth, shard size |
| VM disk space, outbound HF download | Sanity |
| Behaviour when G4 is unavailable | Retry policy |
| `zimtonite eval` recall vs. a locally embedded index | Same chunk ids; recall within noise |

---

## 7. Risks & Invariants

1. **Online vs batch model parity:** guarded by the reference-sample gate.
   Queries are still embedded by the local online endpoint.
2. **Prefix & Matryoshka consistency:** the prompt is built by Rust and the
   manifest is validated on ingest.
3. **Pointer-only:** the export directory lives under `spool/` and is deleted
   in Stage 5. Copies on the Colab VM are removed by the driver as each shard
   completes and disappear when the VM is stopped.
4. **Secrets:** the manifest and logs never contain API keys. The optional
   Hugging Face token is uploaded to the user's own VM as a file and deleted
   by the worker once it has been read.
5. **Colab terms:** the workflow uses only the official CLI. No SSH,
   remote desktop or tunnels.
6. **Compute-unit burn:** budget cap, always-stop `finally` block, worker
   idle exit, leftover-session cleanup.

### Deferred

- Stage-3-only semantic filters (`--skip-tables`, `--skip-infoboxes`,
  `--skip-lists`, `--min-embed-tokens`). They change dense recall, must be
  recorded in the index manifest, and need an eval run before adoption.
- A vLLM backend in `worker.py` if Phase 0 shows sentence-transformers is
  tokenizer-bound.
- Mixing engines inside one job (some shards on Colab, the rest over HTTP).
