# Zimtonite UI Mockups & Design System

Static HTML mockups and visual design specification for the Zimtonite reader and admin Web UI.

## Design System

See [design-system.md](design-system.md) for full tokens, spacing rules, and editorial guidelines:

- **Visual direction:** Wikipedia-inspired editorial layout — content before chrome, hairlines (`1px` rules) instead of heavy boxes, generous whitespace, and calm numeric telemetry.
- **Themes:** Equal first-class light (`#FFFFFF` / `#F8F9FA`) and dark (`#0F1215` / `#161A1F`) palettes pairing Wikipedia link blue (`#3366CC` / `#7FA8F5`) with Zimtonite brand teal (`#0E7C7B` / `#3BB8B5`).
- **Typography:** `Source Serif 4` (headlines/titles), `Inter` (UI and `17px/28px` reading prose), and `JetBrains Mono` (`tabular-nums` for logs, chunk counts, throughput, and ETAs), paired with thin-line Material Symbols Outlined icons.
- **Grid & Layout:** `8px` spacing grid (`32px` desktop / `16px` mobile page gutters), `56px` top bar, `68–72ch` centered reading measure with sticky `220px` TOC, and `240px` admin sidebar (`1200px` max content width).

## Reader Screens

| Screen | File | Description |
| --- | --- | --- |
| Home | [reader/home.html](reader/home.html) | Library grid with global/single-book search and quick entry links |
| Search results | [reader/search-results.html](reader/search-results.html) | Section-level hybrid search results with breadcrumbs, snippets, and mode toggle |
| Article (desktop) | [reader/article.html](reader/article.html) | Desktop ZIM article view with injected search top bar, sticky left TOC, and floating infobox |
| Article (mobile) | [reader/article-mobile.html](reader/article-mobile.html) | Mobile responsive article layout with condensed top bar and inline infobox |

## Admin Screens

| Screen | File | Description |
| --- | --- | --- |
| Library | [admin/library.html](admin/library.html) | Book catalog showing metadata, index status, snapshot updates, and book actions |
| Add book | [admin/add-book.html](admin/add-book.html) | Add book workflow covering watched folder, upload, and Kiwix OPDS catalog download |
| Jobs queue | [admin/jobs.html](admin/jobs.html) | Background indexing queue with live stage progress, throughput, ETA, and log links |
| Job detail (light) | [admin/job-detail.html](admin/job-detail.html) | Active 5-stage indexing job telemetry, batch rates, spend, and log stream |
| Job detail (dark) | [admin/job-detail-dark.html](admin/job-detail-dark.html) | Dark-mode variant of the active 5-stage indexing job detail view |
| Job paused | [admin/job-paused.html](admin/job-paused.html) | Paused/degraded indexing job state showing error context and resume/cancel controls |
| Providers | [admin/providers.html](admin/providers.html) | External embedding provider configuration (`openai-compatible`, `gemini`) and Test check |

## Notes & Gaps

- **Unmocked areas from [docs/initial-design.md](../initial-design.md):**
  - **Search Debug** (admin): side-by-side keyword vs. hybrid leg ranks/scores and re-extracted chunk text.
  - **System** (admin): per-book disk usage, memory breakdown, embedding-server health, and version info.
  - **Settings / Auth**: first-run admin password setup, reader/admin login, notification webhooks, and MCP API token management.
  These screens should be implemented following [design-system.md](design-system.md).
- **Missing component sticker sheets:** [design-system.md](design-system.md) references `@components/badge.html`, `@components/button.html`, `@components/card.html`, `@components/table.html`, and `@components/tabs.html`, which were not included in the mockup export; refer directly to the full-page screens above for component styling patterns.
- **Offline production assets:** These static mockups load Tailwind Play CDN, Google Fonts, and Material Symbols from external CDNs for standalone browser preview only. Production Zimtonite must bundle self-hosted CSS, fonts, and icons directly inside the Rust binary (`axum` + `maud` + `htmx` + SSE) with zero runtime external network requests and no Node/JS build pipeline.
