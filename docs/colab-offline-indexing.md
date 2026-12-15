# Offline Colab Semantic Indexing Architecture

Design outline for offloading Stage 3 (embedding generation) of large ZIM archives (such as full English Wikipedia) to transient high-VRAM GPU runtimes (for example, Google Colab RTX PRO 6000 Blackwell Server Edition) using offline sharded spool transfer — with **no HTTP tunnels**, **no 110 GB ZIM upload**, and full compatibility with Zimtonite's pointer-only index invariants.

---

## 1. Overview & Motivation

Even with Stage 3 pipelining and local multi-GPU vLLM (`~150–200 chunks/s`, `~31k tokens/s`), full unfiltered English Wikipedia requires **~24–40 hours** on typical homelab GPUs. Google Colab Pro / Pro+ provides periodic access (e.g., ~20 hours/month) to **RTX PRO 6000 Blackwell** GPUs (96 GB GDDR7 VRAM, BF16 Tensor Cores), where a 300M-parameter model like `embeddinggemma` can sustain **150,000–350,000 tokens/s** — completing all of English Wikipedia in **~2–5 hours**.

An **offline 3-phase shard workflow** avoids the pitfalls of exposing local/cloud HTTP tunnels:
- **Zero ZIM upload:** Only extracted, text-only chunks (~4–6 GB zstd-compressed) leave the local machine — never the 110 GB image/video-heavy `.zim`.
- **Zero tunnel / WAN RTT bottlenecks:** No ngrok/Cloudflare tunnel management, no bearer tokens exposed over public URLs, and 95–100% GPU saturation from local Colab NVMe storage.
- **Global length sorting per shard:** Eliminates Transformer batch padding waste completely inside each 500k–1M-chunk shard.
- **Natural disconnect tolerance:** Notebook execution checkpoints at shard boundaries directly to durable cloud storage (Drive/GCS), losing at most a few minutes if a Colab runtime recycles.
- **Keyword index stays local & independent:** Tantivy BM25 (`--mode keyword`) can run locally in parallel on fast CPUs and merge cleanly via portable `zim_uuid`-derived `chunk_id`s.

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Local["Local Fast CPU Machine (110 GB .zim)"]
        ZIM[("wikipedia_en.zim")]
        KW["zimtonite index --mode keyword"]
        PREP["Phase 1: zimtonite spool-export"]
        BUILD["Phase 3: zimtonite build-vectors"]
        EXP["zimtonite export (.tar.zst)"]
        ZIM --> KW
        ZIM --> PREP
        KW --> TANTIVY["tantivy/ (BM25 active)"]
        BUILD --> VEC["vectors.usearch + manifest.json"]
        TANTIVY --> EXP
        VEC --> EXP
    end

    subgraph Cloud["Google Colab Runtime (RTX PRO 6000 Blackwell)"]
        STORE[("Drive / GCS Staging")]
        NB["Phase 2: Colab Embed Notebook (BF16 + global length sort)"]
        STORE -->|"chunks_XXXX.zst"| NB
        NB -->|"vecs_XXXX.zst + sha256"| STORE
    end

    PREP -->|"Upload ~4-6 GB + spool_manifest.json"| STORE
    STORE -->|"Download ~3-5 GB (f16/i8) or ~15-20 GB (f32)"| BUILD
    EXP --> K8S["Kubernetes Zimtonite Pod (zimtonite import)"]
```

---

## 3. Phase 1 — Local Data Preparation (`zimtonite spool-export`)

Run on the machine holding the `.zim` archive. Stage 1 & deterministic chunking execute across `--threads` CPU workers without touching any embedding server.

### Proposed CLI Shape
```bash
zimtonite spool-export wikipedia_en_all_maxi_2026-08 \
  --provider default-openai \
  --batch-model google/embeddinggemma-2 \
  --output /data/colab-export/wiki_en \
  --shard-chunks 500000 \
  --threads 16 \
  [--skip-tables] [--skip-infoboxes] [--skip-lists] [--min-embed-tokens 40]
```

### Responsibilities
1. **Deterministic portable extraction (`CURRENT_CHUNKER_VERSION = 3`):**
   - Calls `chunk_article_for_zim` so every `chunk_id` is salted deterministically from `zim_uuid`, matching any local `--mode keyword` Tantivy index byte-for-byte.
   - Inherits Chunker v3 boundaries (`800`-token target, `250` min section, deterministic splitting of oversized lists/paragraphs > `880` tokens).
2. **Pre-formatted input strings:**
   - Pre-applies `format_chunk_for_embedding` (`"{title} - {section}\n\n{text}"` or `"{title}\n\n{text}"`) and the provider's configured `doc_prefix` (e.g., `"title: none | text: "`) into the exported chunk text.
   - *Design invariant:* The Colab script becomes completely model-format-agnostic — it embeds the exact `prompt` string stored in each shard without re-implementing Zimtonite title/prefix rules.
3. **Optional Stage-3-only semantic filters (keeps BM25 intact):**
   - `--skip-tables`: drops `ChunkKind::Table` rows from vector shards (already better handled by BM25).
   - `--skip-infoboxes`: drops `ChunkKind::Infobox` key/value pairs (covered by BM25 + `Lead`).
   - `--skip-lists`: drops `List of ...` / `Index of ...` / `Timeline of ...` / `Outline of ...` entries.
   - `--min-embed-tokens <N>`: skips noisy micro-fragments from dense indexing.
   - These flags cut Stage 3 work and final `vectors.usearch` footprint by **~30–40%** without affecting `CURRENT_CHUNKER_VERSION` or BM25 recall.
4. **Reference parity samples:**
   - Optionally embeds 5 diverse sample prompts via `--batch-url` (or online endpoint) and stores `(chunk_id, reference_f32_vector)` inside `spool_manifest.json` so Phase 2 can self-verify numerical parity before embedding millions of chunks.
5. **Sharded compressed output:**
   - Writes `chunks_0000.jsonl.zst` (or compact binary `ZMTCOL01`), ~500k chunks per shard (~120–180 MB compressed each, ~40–50 shards total → ~4–6 GB total), recording per-shard chunk counts and SHA-256 digests in `spool_manifest.json`.

---

## 4. Phase 2 — Remote Colab Execution (Notebook Design)

A standalone Python notebook (Jupyter / Colab) reads `spool_manifest.json` and `shards/` from Google Drive (or GCS / private HF repo).

### Execution Loop per Run
1. **Stage to local NVMe:** Copy `spool_manifest.json` and the next unfinished `chunks_XXXX` shard from Drive onto `/content/work/` so Drive FUSE latency never stalls I/O.
2. **Pre-flight Parity Check (critical safety gate):**
   - Load model weights in BF16 (e.g. `vllm.LLM(..., task="embed", dtype="bfloat16")` or `transformers` / `sentence-transformers` with FlashAttention-2).
   - If `reference_samples` are present in `spool_manifest.json`, embed them, truncate to `dimensions` (`256`), L2-normalize, and verify **cosine similarity `>= 0.995`** against the local online server's reference vectors. Abort immediately on mismatch (prevents wasting hours on wrong pooling, prefix, weight variant, or Matryoshka truncation).
3. **Global Length Sorting & Token-Budgeted Batching:**
   - Read all ~500k records from the current shard into memory (~150–250 MB RAM).
   - Sort records ascending by character/token length.
   - Batch greedily by token budget (e.g., `max_batch_tokens = 32_768` or `65_536` within 96 GB VRAM), achieving near-zero Transformer padding overhead.
4. **Context-Limit Recovery Parity:**
   - Mirror Zimtonite's [`src/index/runner.rs`](../src/index/runner.rs) rule cleanly in Python: if any prompt exceeds `max_model_len` by `<= 10%`, truncate safely; if `> 10%`, split into non-overlapping sub-windows, embed each, and mean-pool + L2-normalize before final Matryoshka truncation.
5. **Matryoshka Truncation & L2 Renormalization:**
   - Explicitly slice full model output (e.g., `768` dims) down to `manifest.dimensions` (`256`) and re-normalize (`v / norm(v)`), matching `truncate_and_l2_normalize` in [`src/embed/math.rs`](../src/embed/math.rs).
6. **Atomic Idempotent Shard Checkpointing:**
   - Restore original `chunk_id` order (or store `(chunk_id, vector)` pairs — order is irrelevant once ingested by `chunk_id`).
   - Write `/content/work/vecs_XXXX.<fmt>.zst.tmp` + SHA-256 sidecar, atomically move to Drive `vecs_XXXX.<fmt>.zst` upon shard completion, and update progress.
   - On notebook restart after Colab timeout or quota reset, skip every shard whose `vecs_XXXX.<fmt>.zst` already passes SHA-256 / header verification on Drive.

---

## 5. Phase 3 — Local Vector Ingestion & Activation (`zimtonite build-vectors`)

Download `vecs_*.zst` back to the local machine (no ZIM interaction needed during ingestion if manifest checks pass).

### Proposed CLI Shape
```bash
zimtonite build-vectors wikipedia_en_all_maxi_2026-08 \
  --input /data/colab-export/wiki_en \
  --threads 16
```

### Responsibilities
1. **Strict Manifest & Parity Guard:**
   - Verify `spool_manifest.json` matches the target book's `zim_uuid`, `CURRENT_CHUNKER_VERSION`, active online provider's `adapter`, `model_id`, `dimensions`, `query_prefix`, and `doc_prefix`.
   - Refuse ingestion on mismatch (preserving the **one-model-per-index** invariant) unless the operator explicitly accepts and switches the book's `provider_id`.
   - Verify SHA-256 checksums and total chunk count across all shards.
2. **Parallel HNSW Construction:**
   - Stream vector shards directly into [`VectorBookIndex`](../src/index/vector_store.rs) using `reserve_capacity_and_threads(total_vectors, worker_threads)` and parallel `add_reserved(chunk_id, &vec)` across `worker_threads` (eliminating the need to write a 20 GB uncompressed intermediate `.vecs` spool).
   - Quantize to `i8` (or configured `VectorQuantization`) during HNSW insertion.
3. **Verification & Atomic Activation:**
   - Save staged `vectors.usearch`, write staged `manifest.json`, verify `VectorBookIndex::view(...)` mmap open + probe query, and promote atomically to `indexes/<book>/`.
   - If `indexes/<book>/tantivy/` already exists (e.g. from parallel `--mode keyword`), transition `books.index_status` to `IndexStatus::Semantic` (otherwise `IndexStatus::None` until keyword finishes, matching Stage 5 logic in [`src/index/runner.rs`](../src/index/runner.rs#L2045-L2082)).
4. **Bundle Export to Kubernetes:**
   - Once complete, clean up the temporary export directory and bundle via `zimtonite export wikipedia_en_all_maxi_2026-08 --output .../wiki.tar.zst --parts all`, then `zimtonite import` into Kubernetes.

---

## 6. Transfer Formats & Data Sizes

### `spool_manifest.json`
```json
{
  "format_version": 1,
  "book_slug": "wikipedia_en_all_maxi_2026-08",
  "zim_uuid": "a1b2c3d4-...",
  "chunker_version": 3,
  "model_id": "google/embeddinggemma-2",
  "dimensions": 256,
  "normalization": "l2",
  "query_prefix": "task: search result | query: ",
  "doc_prefix": "title: none | text: ",
  "vector_format": "f16",
  "filters": {
    "skip_tables": true,
    "skip_infoboxes": true,
    "skip_lists": true,
    "min_embed_tokens": 40
  },
  "total_chunks": 12500000,
  "shards": [
    {
      "index": 0,
      "chunks_file": "chunks_0000.bin.zst",
      "chunks_count": 500000,
      "chunks_sha256": "...",
      "vectors_file": "vecs_0000.f16.zst",
      "vectors_sha256": null
    }
  ],
  "reference_samples": [
    { "chunk_id": 12345, "prompt": "...", "vector_f32": [0.012, -0.045, "..."] }
  ]
}
```

### Compact Chunk & Vector Formats

| Artifact | Recommended Wire Format | Est. Full-Wikipedia Size | Rationale |
| :--- | :--- | :---: | :--- |
| **Chunk shard (`chunks_XXXX`)** | `zstd`-compressed JSONL (`{"id": u64, "t": u16, "p": str}`) **or** framed binary (`chunk_id: u64`, `tokens: u16`, `len: u32`, `utf8_prompt`) | **~3.5 – 6.0 GB** | JSONL+zstd is trivial to read in Python (`zstandard` + `orjson`); framed binary is even faster |
| **Vector shard (`vecs_XXXX` — `f16`)** | Header (`ZMTV1601` + `dims: u32`) + packed `[u64 chunk_id, f16[dims]]` compressed with `zstd` | **~4.5 – 6.5 GB** | Half the size of `f32` (`~15–20 GB`) with negligible precision loss prior to `i8` `usearch` quantization |
| **Vector shard (`vecs_XXXX` — `f32`)** | Existing `ZMTVEC01` ([`src/index/spool.rs`](../src/index/spool.rs#L260)) wrapped in `zstd` | **~10 – 14 GB** (compressed) | Exact bit-level compatibility with existing `VectorSpoolReader` |

*(Wait on transfer size: for ~12.5M filtered `256-d` vectors, `f16 + zstd` keeps **upload + download under ~11 GB total**.)*

---

## 7. Architectural Invariants & Risks

1. **Online vs. Batch Model Parity (Critical):**
   - Query-time searches in Kubernetes use the configured `online` embedding endpoint (e.g., `ollama` GGUF Q8_0/Q4_0 or local `llama.cpp` / `vLLM`), whereas Colab runs Hugging Face / vLLM BF16 weights.
   - **Rule:** If Colab runs `google/embeddinggemma-300m` BF16 while Kubernetes serves a heavily quantized GGUF or slightly different checkpoint, verify cosine similarity between their outputs (`>= 0.98–0.99`) before committing a full build — `reference_samples` catches this automatically in Phase 2's pre-flight check.
2. **Prefix & Matryoshka Consistency:**
   - Pre-applying `doc_prefix` in `spool-export` avoids prefix drift on the document side, and Phase 3 validates `query_prefix` + `dimensions` against the serving provider manifest.
3. **Pointer-Only & Security Hygiene:**
   - Temporary exported shards contain article text (`prompt`), so treat the export folder and Colab Drive directory as ephemeral build artifacts (`spool/`) and delete them once `build-vectors` activates `vectors.usearch`.
   - Never embed API keys or DB credentials inside `spool_manifest.json` or the notebook.

---

## 8. Future Implementation Checklist

1. **Stage-3 semantic filters** (`--skip-tables`, `--skip-infoboxes`, `--skip-lists`, `--min-embed-tokens`) usable cleanly in both `zimtonite index` and `zimtonite spool-export`.
2. **`zimtonite spool-export` subcommand** emitting `spool_manifest.json`, sharded `chunks_XXXX` files, and optional live `reference_samples`.
3. **Reference Colab notebook** (`contrib/colab_embed.ipynb` or script) with Drive sync, pre-flight cosine parity gate, `vllm`/`transformers` BF16 batching, global length sort, context-overflow guard, `f16`+`zstd` output, and atomic shard resume.
4. **`zimtonite build-vectors` subcommand** verifying `spool_manifest.json` + shard checksums, ingesting `vecs_XXXX` via parallel `VectorBookIndex`, and activating staged `vectors.usearch` + `manifest.json`.
