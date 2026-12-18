# Zimtonite — an offline knowledge server for ZIM archives

Dec 13, 2026 · @Kiryl Dubarenka

## Overview

Zimtonite is an open-source alternative to Kiwix for serving ZIM archives, with hybrid (semantic + keyword) search built in. One Rust binary reads ZIM files, serves their articles, runs indexing as monitored background jobs, and exposes search through one web UI, a JSON API and an MCP server.

**Goals**

- Read and serve ZIM content (articles, images, media) without Kiwix.
- Section-level hybrid search over any ZIM, with English Wikipedia as the reference workload.
- One web UI for both reading and administration: library management, indexing jobs, and live progress for builds that run for hours.
- An index that stores pointers into the ZIM, never copies of its text.
- Embeddings from an external server only: a local OpenAI-compatible server or a cloud API such as Gemini Embedding 2.
- One self-contained binary with embedded storage: no Python, no database server, no inference inside the process.

**Non-goals**

- Running embedding models inside Zimtonite.
- Full feature parity with Kiwix's desktop and mobile apps.
- Generating answers. Search returns passages, never answers.
- Image, audio or video search.
- Client integrations (OpenWebUI and other MCP clients). That is later, separate work.

## Scope and constraints

Kiwix serves ZIMs well, but its full-text search is keyword-based (Xapian): it finds exact titles and misses paraphrased questions. Zimtonite covers reading plus search, so one service replaces kiwix-serve for most self-hosters.

- **Input.** ZIM files from the [Kiwix library](https://library.kiwix.org/): Wikipedia, Wiktionary, Stack Exchange and others. Semantic indexing in v1 targets Wikipedia-style HTML. Any ZIM can still be read and keyword-searched.
- **Corpus size (approximate).** English Wikipedia has about 7M articles and 5–6B tokens of body text, which is about 12–20M chunks. Single-topic and top-articles ZIMs index in minutes to hours.
- **Hardware.** Zimtonite runs on CPU. The embedding server does the heavy lifting: a GPU box running a local model, or a cloud API. Serving needs an SSD and RAM that grows with the index. The target is 16 GB for the full English Wikipedia index, to be checked in M2.
- **Reference models.** [EmbeddingGemma 2](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2), served locally: open weights, 8,192-token context, 768-d output that can be truncated to 512, 256 or 128. [Gemini Embedding 2](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/embedding-2) in the cloud: 3,072-d by default with 1,536 or 768 available, 8,192-token input, [$0.20 per 1M input tokens](https://www.getmaxim.ai/bifrost/llm-cost-calculator/model/gemini-embedding-2) as of Dec 2026.
- **Language and libraries.** Rust only. ZIM reading uses a pure-Rust reader. Embedded libraries: Tantivy (keyword index), usearch (vector index) and SQLite (library, jobs, settings).

## Architecture

[embedded content: architecture · one binary, one external embedding server]

Everything but embedding runs inside one binary: three front ends on a content server, a search core and a job runner, over embedded storage. The job runner sends chunks to the external embedding server, and the search core sends queries to it. If that server is down, reading and keyword search keep working.

## Reading

Zimtonite serves ZIM entries over HTTP itself, the way kiwix-serve does, so no other server is needed to read articles.

- **Routes.** `/content/{book}/{path}` returns an entry's bytes with the ZIM's MIME type. The pattern mirrors kiwix-serve so existing links keep working. ZIM redirects become HTTP redirects. `/content/{book}/` opens the main page, and there is a random-article link.
- **Rendering.** Pages use the ZIM's own HTML and CSS. Zimtonite injects a thin header with a search box and a link back to the library.
- **Media.** HTTP range requests for audio and video ZIMs. Long cache headers, since ZIM content never changes for a given book id.
- **Performance.** ZIM files are memory-mapped, and an LRU cache holds recently decompressed clusters.

## Library and content management

The library is a folder of ZIM files plus a SQLite catalog, managed entirely from the admin UI.

- **Adding books.** Drop a file into the folder (a watcher picks it up), upload it through the UI, or download it from the Kiwix online catalog (OPDS). Downloads are resumable and show up as jobs with progress.
- **Per book.** Title, language, size, snapshot date and article count, read from ZIM metadata. Index status: none, keyword, semantic or stale. Actions: index, reindex, pause, delete.
- **Updates.** When the catalog has a newer snapshot, the UI offers it. The new book downloads and indexes alongside the old one, then replaces it atomically when it is ready.
- **Deleting.** Removes the ZIM, its index and its job history, after showing how much disk space comes back.

## Indexing jobs and progress monitoring

Indexing runs as a durable background job per book, with named stages, checkpoints and live progress. A full English Wikipedia build takes hours or days, so the job must survive restarts and show exactly where it stands.

| Stage | What it does | Progress counted in | Resumes from |
| --- | --- | --- | --- |
| 1. Scan | Reads the entry list; estimates chunks, tokens, temporary disk and cloud cost | Entries | The start (fast) |
| 2. Keyword index | Extracts and chunks articles, adds them to Tantivy, writes chunk text to a temporary spool | Articles | Last committed batch |
| 3. Embed | Sends spooled chunks to the embedding server in batches | Chunks | Last checkpointed batch |
| 4. Vector index | Builds the usearch HNSW index from the vectors | Vectors | The start of the stage |
| 5. Verify and activate | Runs sample queries, checks the manifest, switches the book over atomically, deletes the spool | Steps | The start of the stage |

- **Usable early & decoupled modes.** Keyword search for a book goes live when stage 2 finishes. Jobs can also be launched independently in `full`, `keyword`, or `semantic` modes (`--mode` or Admin Library selector) and run concurrently for the same book (e.g., building Tantivy on a fast CPU host in parallel with direct ZIM-to-embedding semantic indexing on GPU nodes).
- **Live progress & resilient monitoring.** For each stage: done and total (with 1-decimal percentage), articles/chunks processed, tokens processed and estimated, elapsed time, throughput EMA rate, human-readable ETA, spend and live OpenRouter cost equivalent, and counts of errors and retries. Updates stream over Server-Sent Events (`X-Accel-Buffering: no`, lag-tolerant relay) with automatic `/api/jobs/{id}` polling fallback and active-job Prometheus gauges on `/metrics`.
- **Parallel Stage 2 extraction.** Stage 2 chunk extraction runs across multiple worker threads (`--threads` / `ZIMTONITE_INDEX_THREADS`) on `spawn_blocking` and commits larger Tantivy batches (`2,500` articles, `128 MiB` writer heap).
- **Durable.** Job state and checkpoints live in SQLite. After a restart the job resumes. Jobs can be paused, resumed and cancelled.
- **Backpressure & multi-endpoint batch pool.** Concurrent dispatch across all healthy batch endpoints configured for the provider, adaptive batch sizing, and immediate failover if a node goes offline. When all batch endpoints are unavailable (e.g., on-demand GPU hosts powered down for hours or days), the job waits while staying responsive to pause/cancel and periodically probes down endpoints (`ZIMTONITE_EMBED_BATCH_PROBE_SECS` / `--batch-probe-secs`, default 60s) until one recovers.
- **Budget guard & transparent OpenRouter equivalent.** Cloud jobs confirm estimated cost upfront with an optional hard cap, and local or keyword jobs report tokens processed alongside a live `/api/v1/embeddings/models` OpenRouter cost equivalent (with offline fallback) and the explicit formula.
- **Queue and logs.** Heavy jobs are gated by overlapping mode on a book (`keyword` and `semantic` can run simultaneously on the same book). Each job has a log you can view and download.
- **Headless.** `zimtonite index <book>` runs the same job from the command line against the same state, so a build started there also shows in the UI. Transient `--batch-url` (repeatable or comma-separated), `--batch-probe-secs`, `--mode`, and `--threads` flags configure batch URLs, probing cadence, stage scope, and CPU parallelism.

## Chunking and the pointer-only index

The unit of retrieval is a section, packed to 300–500 tokens at paragraph boundaries. The index stores only where each chunk lives in the ZIM, and chunk text is re-extracted when a result is shown. See [docs/content-preprocessing.md](content-preprocessing.md) for the full namespace, DOM-cleaning, and infobox/table rules.

1. Walk the ZIM's article entries. Skip `Category:`, talk, and MediaWiki utility/maintenance pages (`Template:`, `Help:`, `Wikipedia:`, `Special:`, `File:`, etc.) and `C/index`/`_assets_/` before cluster decompression while keeping `Portal:` pages and colon-containing article titles. Record redirects as title aliases and skip disambiguation pages.
2. Parse the HTML once and drop footers, navigation landmarks (`<nav>`, `<footer>`, `<aside>`, `<header>`), sidebars, cladograms, galleries, authority-control blocks, coordinate duplicates, references, citation markers, navboxes, hatnotes, and edit links.
3. Split on h2/h3/h4. Text before the first heading becomes the "Introduction" section.
4. Merge sections under 100 tokens into the next sibling. Split sections over 500 tokens at paragraph boundaries, overlapping by one paragraph.
5. Turn each infobox into its own chunk of `key: value` lines. That is where the dates, figures and office holders live.
6. Flatten tables of 20 rows or fewer. Skip larger tables in v1.
7. Drop References, Notes, External links, Further reading, See also, Bibliography and Sources.

| Field | Type | Purpose |
| --- | --- | --- |
| `chunk_id` | u64 | Key shared by Tantivy and usearch |
| `book_id` | u32 | Which ZIM in the library |
| `entry_idx` | u32 | Entry index inside the ZIM |
| `section_ord` | u16 | Which section of the article |
| `para_start`, `para_end` | u16 | Paragraph range inside that section |
| `kind` | enum | lead, section, infobox, table |
| `tokens` | u16 | Length in model tokens |
| `text_hash` | u64 | Detects unchanged chunks when a new snapshot arrives |

- **Re-extraction.** Showing a result decompresses the entry (usually already cached), re-parses that section and takes the paragraph range. Titles, breadcrumbs and anchors come from the ZIM in the same step.
- **Determinism.** The same chunker version (`CURRENT_CHUNKER_VERSION = 3`) produces the same paragraphs and `zim_uuid`-derived portable `chunk_id`s regardless of destination SQLite `books.id`. Each index records its chunker version, and a version change forces a reindex.
- **Tantivy holds no text.** Chunk text is indexed for BM25 but not stored. Only the pointer fields are stored.

## Embedding providers

Zimtonite never runs a model. It calls an external embedding server over HTTP, for both indexing and queries, through one of two adapters.

| Adapter | Talks to | Typical use |
| --- | --- | --- |
| openai-compatible | Any server exposing `/v1/embeddings`: llama.cpp, vLLM, TEI, Ollama, or a hosted API | Local GPU running EmbeddingGemma 2 |
| gemini | The Gemini API (Gemini Embedding 2) | Testing without a GPU; small ZIMs |

- **One model per index.** Each index records adapter, model id, dimensions, normalization and how queries and documents are formatted. A query that would use a different model is refused, and switching models means reindexing.
- **Online vs. batch endpoints.** Online semantic and hybrid search always calls the provider's primary `base_url` (e.g., an always-on cluster service). Each provider also accepts an optional list of `batch_urls` (configured in the Admin UI or seeded via `ZIMTONITE_EMBED_BATCH_URLS`); when empty, Stage 3 batch indexing reuses `base_url`, and when populated, batches are distributed round-robin across all healthy batch endpoints.
- **Setup from the UI.** Add a provider, then use **Test** to probe the primary online URL and every configured batch URL, check reachability, read dimensions, and time a sample batch. Offline batch nodes are tolerated during indexing and automatically retried when they come back online.
- **Dimensions.** EmbeddingGemma 2 embeds at 768 and the index stores 256-d int8 (M0 decides). Gemini Embedding 2 is requested at 768, not its default 3,072.
- **Cost.** At $0.20 per 1M tokens, the full English Wikipedia (5–6B tokens) costs roughly $1,000–1,200 on Gemini. The scan stage shows the estimate before anything is spent.
- **Privacy.** Cloud providers receive chunk text. The UI says so when a cloud provider is picked for a book.

## Search

Each query runs dense, BM25 and title legs and merges them with reciprocal rank fusion. If the embedding server can't be reached, search falls back to keyword only and says so. The p95 latency target without the embedding call is under 300 ms, to be confirmed in M3.

1. Embed the query through the book's provider.
2. Dense leg: usearch nearest neighbors, top 100.
3. Keyword leg: Tantivy BM25, top 100.
4. Title leg: an exact or redirect title match adds that article's lead and infobox chunks.
5. Fuse with reciprocal rank fusion, k = 60. No reranker in v1.
6. Keep at most 2 chunks per article in the top k.
7. Re-extract the top k (default 8) and return title, breadcrumb, snippet, each leg's rank, and a `/content/` link with the section anchor.

Search can cover one book or the whole library. Across books, fusion uses ranks, so books built with different models can still be merged.

```latex
\mathrm{RRF}(d) = \sum_{i \in \text{legs}} \frac{1}{k + \mathrm{rank}_i(d)}
```

## Web UI

One web UI serves both readers and the admin. It is rendered on the server (axum, maud, htmx) with live updates over Server-Sent Events, and its assets are embedded in the binary, so there is no JavaScript build step.

| Area | Who | What it shows |
| --- | --- | --- |
| Home | Readers | Library grid; search across all books or one |
| Article | Readers | The ZIM page with the injected search header |
| Search | Readers | Results with breadcrumb and snippet; hybrid, semantic or keyword mode |
| Debug | Admin | Each leg's rank and score, re-extracted chunk text, keyword and hybrid side by side |
| Library | Admin | Books and their index status; add, download, upload, update, delete |
| Jobs | Admin | Queue; each job's stage, progress bar, rate, ETA, spend and errors; log; pause, resume, cancel |
| Providers | Admin | Embedding servers and API keys, with the Test button |
| System | Admin | Disk use per book, memory, embedding-server health, version |

- **Auth.** The admin password is set on first run. The reader side can be public or require login.
- **Notifications.** Job completion and failure show in the UI. An optional webhook covers people who aren't watching.

## MCP server

The MCP server exposes three tools over Streamable HTTP at `/mcp`, built on the Rust SDK (rmcp) and the same search core as the UI. Keeping it to three tools keeps the per-turn prompt cost low.

| Tool | Inputs | Returns |
| --- | --- | --- |
| search | query, k (default 8, max 20), book (optional), mode | List of id, title, section, snippet (up to 300 characters), url |
| read | id, `max_tokens` (default 1,200), neighbors (0–2) | The chunk's text plus adjacent chunks from the same section, re-extracted from the ZIM |
| sources | none | The books with their languages and snapshot dates |

- **Not found is a result.** When the best fused score falls below a threshold, `search` returns an empty list instead of weak matches. M0 calibrates the threshold for each provider.
- **Snapshot date.** The tool descriptions state each book's snapshot date, so the model knows the text may be out of date.
- **Auth.** API tokens created in the admin UI. A stdio mode is available for desktop MCP clients.
- **Untrusted text.** ZIM content is third-party text. The docs advise clients to treat tool output as untrusted, since it can carry prompt injection.

## Packaging, storage and operations

Zimtonite ships as one static binary, also published as a Docker image. Startup config is minimal; everything else is set in the UI and stored in SQLite.

- **Command line.** `zimtonite serve` runs everything. `zimtonite index <book>` runs a job headless (`--mode full|keyword|semantic`, `--threads`). `zimtonite export <book> -o <bundle.tar.zst>` and `zimtonite import <bundle.tar.zst>` package and restore verified portable index bundles across machines. `zimtonite eval` runs the benchmark.
- **Startup config.** Bind address, data directory, optional admin password hash, `ZIMTONITE_INDEX_THREADS`, and optional embedding seeding (`ZIMTONITE_EMBED_BASE_URL`, `ZIMTONITE_EMBED_BATCH_URLS`, `ZIMTONITE_EMBED_BATCH_PROBE_SECS`, `ZIMTONITE_EMBED_MODEL`, `ZIMTONITE_EMBED_DIMENSIONS`) as flags, environment variables or a small TOML file.
- **Portable bundles.** `.tar.zst` bundles package `bundle.json` (with `zim_uuid` & `chunker_version`), `tantivy/`, and/or `vectors.usearch` + `manifest.json`, support streaming download/upload in the Admin Library UI, and merge split `keyword` + `semantic` imports without clobbering the other half.
- **Data directory.** `zims/`, `indexes/<book>/` (Tantivy, usearch, manifest), `spool/` (temporary, during builds) and `zimtonite.db` (SQLite).
- **Storage.** Keep indexes on SSD. Nearest-neighbor search makes random reads, and HDDs miss the latency target.
- **Metrics.** A Prometheus `/metrics` endpoint covering request latencies, active job progress (`zimtonite_job_items_done`, `zimtonite_job_chunks_processed`, `zimtonite_job_tokens_processed`), and embedding-server errors.
- **Backups.** Indexes can be rebuilt from the ZIMs. Back up `zimtonite.db` alone.

| Item (English Wikipedia, about 18M chunks) | Approximate size | When |
| --- | --- | --- |
| Tantivy BM25 index, no stored text | ~8–10 GB, to measure | Always |
| 256-d int8 vectors + HNSW graph | ~7 GB | Always |
| Temporary chunk spool | ~10 GB | During a build only |
| SQLite catalog and jobs | Under 100 MB | Always |

## Evaluation plan

Search is judged at the section level on a fixed set of 220 questions, with Kiwix's own Xapian search as the baseline to beat.

- **Question set.** 200 long-tail factual questions, each tagged with its gold article and section. Half use the article's own words, half are paraphrased with no title words. Another 20 questions Wikipedia cannot answer tune the not-found threshold. It ships in the repo as a reusable benchmark.
- **Metrics.** Recall@5, recall@20 and MRR@10 at the section level, plus p50 and p95 latency, and re-extraction time per result.
- **Matrix.** Retrieval mode (Kiwix Xapian, BM25, dense, hybrid) × chunk size (250, 500 tokens) × dimensions (256, 768) × provider (EmbeddingGemma 2 local, Gemini Embedding 2 cloud).
- **Gate after M0.** On the paraphrased half, hybrid must beat Kiwix Xapian on recall@5. On the keyword half, it must be no worse.
- **Out of scope.** How accurately an LLM answers end to end belongs to the client-integration work, which reuses this question set.

## Milestones

[embedded content: milestones · 4 phases, 1 gate]

M0 runs on a small top-articles ZIM, so the reader, chunker, dimensions and provider can be checked in hours and the cloud runs stay cheap. M1 alone already replaces kiwix-serve for reading. The full English Wikipedia index is built in M2, only after the gate passes.

**Future: tip-of-the-tongue search.** Find a work, person or thing from a fuzzy outline in which some details are recalled wrongly, such as "a boy in the northern land with an icicle in his heart" for *The Snow Queen*: in the tale it is a mirror splinter, and the boy is carried north. Niche targets matter most, since an LLM may answer popular ones from memory. Candidate approaches:

- a cross-encoder reranker served over HTTP;
- combining passage scores per article, so a whole plot can match;
- article titles in document embeddings at the next re-embed;
- query reformulation by the calling LLM over MCP. Zimtonite itself stays retrieval only.

To measure them, use a question set of niche articles with deliberately wrong details, scored like the main evaluation.

## Open questions and risks

- **ZIM reader maturity.** The pure-Rust [zim crate](https://crates.io/crates/zim) (v0.5.0) has to handle current Wikipedia ZIMs: zstd clusters and files of tens of GB. If it falls short, write a small in-house reader (the format is simple) or use libzim bindings. Verify in M0.
- **Chunker determinism.** Pointers only work if re-extraction reproduces the indexed paragraphs exactly. A golden test re-extracts a sample of chunks and compares `text_hash` on every release.
- **Kiwix app compatibility.** Serving an OPDS catalog would let Kiwix desktop and mobile apps browse a Zimtonite library. Useful, but not v1.
- **Injected header or frame.** Injecting the header into ZIM HTML can clash with some ZIMs' CSS. A frame avoids that, at the cost of deep links. Decide in M1.
- **Prebuilt indexes.** Without text, indexes are pointers and vectors, which makes them easier to publish. Whether Wikipedia-derived vectors carry CC BY-SA obligations still needs checking.
- **Project license.** Apache-2.0 or MIT.
- **Infobox parsing.** Infobox templates vary a lot. Some may need fallbacks per template.
- **Non-English and other ZIMs.** Reading works for any ZIM. Semantic chunking is tested on English Wikipedia only in v1.
- **Serving memory.** The target is 16 GB for full English Wikipedia. The HNSW graph, the cluster cache and the page cache may need more. Measure in M2.
