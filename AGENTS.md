# AGENTS.md

Engineering guide and architectural invariants for AI coding agents and contributors working in `zimtonite`.

## Project Overview & Source of Truth

Zimtonite is a single-binary Rust server for serving ZIM archives with section-level hybrid (semantic + keyword) search, a unified reader/admin Web UI, a JSON API, and an MCP server.

- **Primary architecture spec:** [docs/initial-design.md](docs/initial-design.md)
- **Content preprocessing spec:** [docs/content-preprocessing.md](docs/content-preprocessing.md)
- **UI design system & mockups:** [docs/mockups/README.md](docs/mockups/README.md) and [docs/mockups/design-system.md](docs/mockups/design-system.md)
- **Repository overview:** [README.md](README.md)
- **License:** [LICENSE](LICENSE) (MIT)

Currently the repository is in the pre-implementation design phase. Respect the milestone order (`M0` -> `M1` -> `M2` -> `M3`). When implementing the Web UI, follow the design tokens and screen mockups in `docs/mockups/` and translate the prototype CDN assets into self-contained embedded CSS, fonts, and icons (offline-first, no external CDN requests, and no Node/JS build pipeline).

## Core Architectural Invariants

Do not violate these design constraints without an explicit spec update:

1. **Single static Rust binary:**
   - Everything runs in one Rust process with embedded assets and embedded storage (`Tantivy`, `usearch`, `SQLite`).
   - Do not introduce Python runtimes, external database servers, or a Node/JavaScript build pipeline.

2. **External embeddings only:**
   - Zimtonite never loads or executes embedding models in-process.
   - All embeddings come over HTTP via `openai-compatible` (`/v1/embeddings`) or `gemini`.
   - Reading ZIM articles and keyword (BM25 + title) search must continue working when the embedding server is down or unconfigured.

3. **Pointer-only index:**
   - Never store article or chunk text in Tantivy, usearch, or SQLite.
   - Tantivy indexes chunk text for BM25 without storing it; only structural pointers (`chunk_id`, `book_id`, `entry_idx`, `section_ord`, `para_start`, `para_end`, `kind`, `tokens`, `text_hash`) are persisted.
   - The temporary `spool/` used between Stage 2 (Keyword index) and Stage 3 (Embed) must be deleted in Stage 5 (Verify and activate).
   - Search snippets, debug previews, and MCP `read` results are always re-extracted from the ZIM file.

4. **Chunker determinism:**
   - Given the same `chunker_version`, re-parsing a ZIM entry must reproduce the exact same sections, paragraph boundaries, and `text_hash`.
   - Any change to HTML stripping, section splitting, infobox/table flattening, or paragraph segmentation requires bumping `chunker_version` (forcing reindex of affected indexes) and updating golden re-extraction tests.

5. **One model per index:**
   - Every index manifest must record its adapter, model ID, dimensions, normalization, and query/document prompt formatting.
   - Refuse queries whose provider/model configuration does not match the index manifest; changing models requires reindexing.
   - Cross-book search merges per-book result lists using rank-based RRF (`k = 60`), not raw vector scores.

6. **Retrieval only, no answer generation:**
   - Search, the JSON API, and MCP return passages, snippets, and metadata — never LLM-synthesized answers.
   - When the best match falls below the calibrated not-found threshold, return an empty result list rather than weak matches.

7. **Security & untrusted ZIM content:**
   - Treat ZIM HTML, CSS, scripts, and extracted text as untrusted third-party input.
   - Isolate `/content/{book}/{path}` from privileged Admin UI routes and cookies (CSP, sandboxing/origin separation, CSRF protection) so ZIM content cannot trigger admin actions or leak API keys.
   - Document and preserve prompt-injection warnings for MCP outputs.
   - Never log, commit, or expose embedding provider API keys, admin password hashes, or MCP auth tokens.

## Technology Stack

- **Language:** Rust (pure-Rust ZIM reader; verify `zim` crate compatibility with zstd clusters and multi-GB Wikipedia ZIMs in M0 before committing to it).
- **Web & Streaming:** `axum`, `maud` (server-side HTML), `htmx`, Server-Sent Events (SSE).
- **Search & Storage:** `tantivy` (BM25), `usearch` (HNSW vectors, e.g. 256-d int8), `SQLite` (library catalog, durable job state/checkpoints, settings, auth tokens).
- **MCP & Observability:** `rmcp` (`/mcp` Streamable HTTP and stdio), Prometheus (`/metrics`).

## Data Directory, Routes & CLI

Runtime data directory layout:

- `zims/` — ZIM archive files
- `indexes/<book>/` — Tantivy index, usearch HNSW index, and index manifest
- `spool/` — temporary chunk text during active indexing builds
- `zimtonite.db` — SQLite database (the only file needed for backups)

Planned CLI subcommands:

- `zimtonite serve` — start HTTP server (Web UI, content server, JSON API, MCP, `/metrics`)
- `zimtonite index <book>` — run durable indexing job headless against shared SQLite state
- `zimtonite eval` — run the 220-question section-level search benchmark

Key HTTP routes:

- `/content/{book}/{path}` — `kiwix-serve`-compatible article/media serving (with HTTP range requests and cache headers)
- `/mcp` — MCP Streamable HTTP endpoint (`search`, `read`, `sources`)
- `/metrics` — Prometheus metrics

## Development & Testing Guidelines

Once the Rust workspace is initialized:

- Run `cargo fmt --check`, `cargo clippy --all-targets`, and `cargo test` before committing code changes.
- Avoid `.unwrap()` and `.expect()` on runtime paths (ZIM parsing, HTTP requests, file I/O, SQLite, or embedding API responses); propagate structured errors and keep background jobs resumable.
- Protect durability: indexing Stage 2 (keyword) and Stage 3 (embed) must checkpoint to SQLite so interrupted multi-hour builds resume cleanly.
- Maintain golden chunk-determinism tests (re-extracting chunks from sample ZIM fixtures and verifying `text_hash`) and the 220-question evaluation suite.

## Git & Commit Conventions

- Use **Conventional Commits**: `<type>(<scope>): <short summary>` (subject line `<= 50` chars, imperative mood, lowercase summary, no trailing period).
- Wrap commit body lines at 72 characters explaining **what** changed and **why**.
- Never commit ZIM archives, generated indexes, `spool/`, `zimtonite.db`, `.env` files, or API keys.
