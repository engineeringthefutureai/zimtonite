# Zimtonite

An open-source offline knowledge server for [ZIM](https://openzim.org/) archives with built-in hybrid (semantic + keyword) search.

> **Status:** Initial design / pre-implementation. See [docs/initial-design.md](docs/initial-design.md) for the full design document.

Zimtonite is designed as a single self-contained Rust binary that replaces `kiwix-serve` for self-hosters while adding section-level hybrid search, durable background indexing, a unified reader/admin web UI, a JSON API, and an MCP server.

## Key Features

- **Single static Rust binary:** Embedded storage with `Tantivy` (BM25 keyword index), `usearch` (HNSW vector index), and `SQLite` (library catalog, jobs, settings). No Python runtime, external database server, or JavaScript build step.
- **Built-in ZIM content server:** Serves articles, images, and media directly over `kiwix-serve`-compatible `/content/{book}/{path}` routes with HTTP range requests, memory-mapped ZIM files, and an LRU cluster cache.
- **Section-level hybrid search:** Fuses dense vector similarity (`usearch`), BM25 (`Tantivy`), and exact/redirect title matches using reciprocal rank fusion (`k = 60`). Reading and keyword search continue working automatically if the embedding server is unavailable.
- **Pointer-only index:** Stores structural pointers into the ZIM (`chunk_id`, `book_id`, `entry_idx`, `section_ord`, `para_start`, `para_end`, `kind`, `tokens`, `text_hash`) rather than duplicating article text; snippets and passages are re-extracted on demand from the ZIM.
- **External embeddings only:** Calls external HTTP embedding servers via `openai-compatible` (`/v1/embeddings` — e.g., local EmbeddingGemma 2 on llama.cpp, vLLM, TEI, or Ollama) or `gemini` (Gemini Embedding 2), with cost estimation and budget guards.
- **Unified Web UI:** Server-rendered (`axum`, `maud`, `htmx`, Server-Sent Events) covering reader views (library grid, article view with search header, search results) and admin tools (library management, resumable OPDS downloads, durable multi-stage indexing jobs with live progress, search debug view, provider testing, system metrics).
- **MCP server:** Exposes three tools (`search`, `read`, `sources`) over Streamable HTTP (`/mcp`) and stdio via `rmcp`, keeping per-turn prompt overhead minimal.
- **Operations & CLI:** Designed around `zimtonite serve`, `zimtonite index <book>`, and `zimtonite eval`, plus a Prometheus `/metrics` endpoint.

## Architecture

Everything except embedding inference runs inside a single binary, communicating with an external embedding server over HTTP for indexing and query vectors.

```mermaid
flowchart LR
    Clients["Browser / JSON API / MCP Clients"] --> Frontends["Web UI (axum + maud + htmx) · JSON API · MCP (/mcp)"]
    Frontends --> Content["ZIM Content Server (/content/{book}/{path})"]
    Frontends --> Search["Search Core (Dense + BM25 + Title + RRF)"]
    Admin["Admin Actions / CLI"] --> Jobs["Durable Job Runner (5 Stages + SSE)"]
    Content --> Storage["Embedded Storage (ZIM files · Tantivy · usearch · SQLite)"]
    Search --> Storage
    Jobs --> Storage
    Search -- "Query embeddings (HTTP)" --> Embed["External Embedding Server (OpenAI-compatible / Gemini)"]
    Jobs -- "Batch chunk embeddings (HTTP)" --> Embed
```

## Documentation

- [docs/initial-design.md](docs/initial-design.md) — Architecture, chunking, indexing pipeline, search design, UI areas, MCP tools, evaluation plan, and open questions.
- [docs/content-preprocessing.md](docs/content-preprocessing.md) — Page/namespace filtering, main-article DOM extraction, stripped chrome rules, and pointer-only determinism.
- [docs/mockups/README.md](docs/mockups/README.md) — UI design system ([design-system.md](docs/mockups/design-system.md)) and static HTML mockups for reader and admin screens.
- [AGENTS.md](AGENTS.md) — Architectural invariants, conventions, and engineering guidelines for contributors and coding agents.

## Roadmap

- **M0:** Prototype ZIM reader, HTML chunker, external embedding adapters, and validate the 220-question section-level evaluation gate on a small top-articles ZIM.
- **M1:** Full ZIM reading server (`/content/{book}/{path}`), library management, and admin UI replacing `kiwix-serve` for reading.
- **M2:** Full English Wikipedia indexing run, incremental/durable job verification, and 16 GB serving RAM validation.
- **M3:** Search latency verification (`p95 < 300 ms` excluding embedding call), MCP server hardening, and release polish.

## License

Licensed under the [MIT License](LICENSE).
