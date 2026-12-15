# Zimtonite

An open-source offline knowledge server for [ZIM](https://openzim.org/) archives with built-in hybrid (semantic + keyword) search.

> **Status:** Early implementation (`dev` branch) — working single binary with ZIM v6.3 reader, hybrid search, offline Web UI, MCP server, and Docker packaging. See [docs/initial-design.md](docs/initial-design.md) for the design spec.

Zimtonite is a self-contained binary that replaces `kiwix-serve` for self-hosters while adding section-level hybrid search, durable background indexing, a unified reader/admin web UI, a JSON API, and an MCP server.

## Screenshots

| Library Home | Hybrid Search |
| --- | --- |
| ![Reader home showing library card and recently read articles](docs/screenshots/home.png) | ![Hybrid search results with highlighted snippets and top-match infobox](docs/screenshots/search.png) |

| Article Reader | Admin Library |
| --- | --- |
| ![Antarctica ZIM article with injected search header and infobox](docs/screenshots/article.png) | ![Admin library table showing book status, script CSP policy, and actions](docs/screenshots/admin-library.png) |

## Key Features

- **Single static Rust binary:** Embedded storage with `Tantivy` (BM25 keyword index), `usearch` (HNSW vector index), and `SQLite` (library catalog, jobs, settings). No Python runtime, external database server, or JavaScript build step.
- **Built-in ZIM content server:** Serves articles, images, and media directly over `kiwix-serve`-compatible `/content/{book}/{path}` routes with HTTP range requests, memory-mapped ZIM files, and an LRU cluster cache.
- **Section-level hybrid search:** Fuses dense vector similarity (`usearch`), BM25 (`Tantivy`), and exact/redirect title matches using reciprocal rank fusion (`k = 60`). Reading and keyword search continue working automatically if the embedding server is unavailable.
- **Pointer-only portable index:** Stores structural pointers into the ZIM (`chunk_id`, `book_id`, `entry_idx`, `section_ord`, `para_start`, `para_end`, `kind`, `tokens`, `text_hash`) rather than duplicating article text; `chunk_id`s derive deterministically from `zim_uuid` (`chunker_version = 2`), so keyword and semantic indexes can be built independently or in parallel (`--mode keyword|semantic`), exported as `.tar.zst` bundles (`zimtonite export` / `import` or Admin UI streaming export/import), and transferred between machines.
- **External embeddings & transparent cost:** Calls external HTTP embedding servers via `openai-compatible` (`/v1/embeddings` — e.g., local EmbeddingGemma 2 on llama.cpp, vLLM, TEI, or Ollama) or `gemini` (Gemini Embedding 2), with cost estimation, budget guards, and live OpenRouter `/api/v1/embeddings/models` pricing comparisons (with offline fallback) + token formulas. Supports separating an always-on query endpoint (`base_url`) from one or more optional batch indexing endpoints (`batch_urls` / `ZIMTONITE_EMBED_BATCH_URLS` / `--batch-url`) with concurrent distribution, automatic failover, and periodic health probing (`ZIMTONITE_EMBED_BATCH_PROBE_SECS`, default 60s) when batch hosts are offline for hours or days.
- **Unified Web UI & Monitoring:** Server-rendered (`axum`, `maud`, `htmx`, resilient SSE with `X-Accel-Buffering: no` and `/api/jobs/{id}` polling fallback) covering reader views and admin tools (library management, bundle export/import, parallel multi-threaded keyword indexing via `--threads`/`ZIMTONITE_INDEX_THREADS`, resumable OPDS downloads, live per-job progress, provider testing, and Prometheus per-job `/metrics`).
- **MCP server:** Exposes three tools (`search`, `read`, `sources`) over Streamable HTTP (`/mcp`) and stdio via `rmcp`, keeping per-turn prompt overhead minimal.
- **Operations & CLI:** Built around `zimtonite serve`, `zimtonite index <book> [--mode full|keyword|semantic] [--threads N]`, `zimtonite export <book> -o <file.tar.zst>`, `zimtonite import <file.tar.zst>`, and `zimtonite eval`, plus `/metrics` and `/api/jobs/{id}`.
- **Offline GPU embedding on Google Colab:** `zimtonite index <book> --external-embed` exports prompt shards and pauses; [`contrib/colab/embed-book.sh`](contrib/colab/README.md) runs them on a Colab GPU through the official `colab` CLI (no notebook, SSH, or tunnel), with a cosine parity gate against your online endpoint, a compute-unit budget, and resumable shards, then ingests and activates the vectors.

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
    Search -- "Query embeddings (HTTP)" --> EmbedOnline["Online Query Endpoint (base_url)"]
    Jobs -- "Batch chunk embeddings (HTTP, resilient pool)" --> EmbedBatch["Batch Endpoints (batch_urls, defaults to base_url)"]
```

## Documentation

- [docs/initial-design.md](docs/initial-design.md) — Architecture, chunking, indexing pipeline, search design, UI areas, MCP tools, evaluation plan, and open questions.
- [docs/content-preprocessing.md](docs/content-preprocessing.md) — Page/namespace filtering, main-article DOM extraction, stripped chrome rules, and pointer-only determinism.
- [docs/colab-offline-indexing.md](docs/colab-offline-indexing.md) — Offloading Stage 3 embedding to Google Colab GPUs ([operator guide](contrib/colab/README.md)).
- [docs/mockups/README.md](docs/mockups/README.md) — UI design system ([design-system.md](docs/mockups/design-system.md)) and static HTML mockups for reader and admin screens.
- [AGENTS.md](AGENTS.md) — Architectural invariants, conventions, and engineering guidelines for contributors and coding agents.

## Roadmap

- **M0:** Prototype ZIM reader, HTML chunker, external embedding adapters, and validate the 220-question section-level evaluation gate on a small top-articles ZIM.
- **M1:** Full ZIM reading server (`/content/{book}/{path}`), library management, and admin UI replacing `kiwix-serve` for reading.
- **M2:** Full English Wikipedia indexing run, incremental/durable job verification, and 16 GB serving RAM validation.
- **M3:** Search latency verification (`p95 < 300 ms` excluding embedding call), MCP server hardening, and release polish.

## Docker

Build and push an image from the multi-stage [Dockerfile](Dockerfile) (uses `.dockerignore` to exclude `zims/`, `target/`, and `.env`):

```bash
# Local build
docker build -t zimtonite:latest .

# Build and push to a container registry (single arch or multi-arch)
docker build -t ghcr.io/<org>/zimtonite:latest .
docker push ghcr.io/<org>/zimtonite:latest

# Optional multi-arch build & push
docker buildx build --platform linux/amd64,linux/arm64 \
  -t ghcr.io/<org>/zimtonite:latest --push .
```

Run the server against a persistent `/data` volume (containing `zims/`, `indexes/`, and `zimtonite.db`):

```bash
docker run -d --name zimtonite \
  -p 8080:8080 \
  -v /path/to/data:/data \
  -e ZIMTONITE_EMBED_BASE_URL=http://host.docker.internal:11434/v1 \
  -e ZIMTONITE_EMBED_BATCH_URLS=http://gpu-node-1:11434/v1,http://gpu-node-2:11434/v1 \
  -e ZIMTONITE_EMBED_BATCH_PROBE_SECS=60 \
  -e ZIMTONITE_EMBED_MODEL=embeddinggemma-2:latest \
  -e ZIMTONITE_EMBED_DIMENSIONS=256 \
  -e ZIMTONITE_ADMIN_PASSWORD=change-me \
  ghcr.io/<org>/zimtonite:latest
```

Run headless indexing or evaluation with the same image:

```bash
# Build keyword index on a fast CPU box (parallel threads), export .tar.zst, and import elsewhere
docker run --rm -v /path/to/data:/data ghcr.io/<org>/zimtonite:latest \
  index <book> --mode keyword --threads 8
docker run --rm -v /path/to/data:/data ghcr.io/<org>/zimtonite:latest \
  export <book> -o /data/<book>-keyword.tar.zst --parts keyword
docker run --rm -v /path/to/target-data:/data ghcr.io/<org>/zimtonite:latest \
  import /data/<book>-keyword.tar.zst

# Run semantic embedding directly from ZIM in parallel or separately on GPU endpoints
docker run --rm -v /path/to/data:/data ghcr.io/<org>/zimtonite:latest \
  index <book> --mode semantic --provider default-openai \
  --batch-url http://gpu-node-1:11434/v1 --batch-url http://gpu-node-2:11434/v1 \
  --batch-probe-secs 60

docker run --rm -v /path/to/data:/data ghcr.io/<org>/zimtonite:latest \
  eval --questions /usr/local/share/zimtonite/eval/benchmark_en_100.json --mode hybrid
```

## License

Licensed under the [MIT License](LICENSE).
