# ZIM Page Filtering & Content Preprocessing

This document specifies how Zimtonite filters ZIM archive entries and extracts deterministic, pointer-backed passages in [`src/chunker/html.rs`](../src/chunker/html.rs), [`src/chunker/mod.rs`](../src/chunker/mod.rs), and [`src/app.rs`](../src/app.rs).

## 1. Entry & Namespace Filtering

Before decompressing any ZIM cluster, `ZimChunkSource::entry_meta` and `is_non_article_namespace(url, title)` filter content-namespace entries (`C/` and `A/`):

- **Skipped namespaces and utility pages (`is_non_article_namespace` returns `true`):**
  - Category and maintenance namespaces (case-insensitive, after stripping leading `/` and `C/` or `A/`): `category:`, `special:`, `wikipedia:`, `project:`, `help:`, `template:`, `file:`, `image:`, `media:`, `mediawiki:`, `module:`, `draft:`, `timedtext:`, `topic:`, `user:`, `gadget:`, `gadget_definition:`, `gadget definition:`.
  - All discussion namespaces: `talk:` and any `*_talk:` or `* talk:` prefix (e.g. `Category_talk:`, `Portal_talk:`).
  - Non-article asset and landing wrappers: exact `index` (`Main Page` masonry directory) and `_assets_/` or `_res_/` paths (and any path starting with `_`).
- **Kept pages (`is_non_article_namespace` returns `false`):**
  - All mainspace encyclopedia articles (`text/html`), including `List of ...` pages and slash titles (e.g. `HIV/AIDS`).
  - `Portal:` pages (e.g. `Portal:History`, `Portal:Science`).
  - Mainspace articles whose titles contain colons (e.g. `Star Wars: Episode IV`, `2001: A Space Odyssey`, `The Beatles: The studio years`).
- **Title fallback & redirects:**
  - When a ZIM directory entry has an empty `title`, Zimtonite derives the title from `url.replace('_', ' ')`.
  - ZIM binary redirects in `C/`/`A/` are recorded as title aliases in `collect_title_aliases` without cluster decompression.
  - HTML `<meta http-equiv="refresh">` redirect stubs and Wikipedia disambiguation pages (`(disambiguation)` in title, `#disambigbox` / `.dmbox` / `.disambiguation` / `#disambig`, or `"may refer to:"` lead text) yield zero chunks.
  - `ZimArchive::random_article_url` applies the same `is_non_article_namespace` and meta-refresh checks so `/random/{book}` never lands on utility or stub pages.
- **Reported article count:** Pre-index discovery counts filtered `C/`/`A/` HTML candidates (`ZimArchive::count_article_entries`, excluding `Category:` and utility pages), and Stage 2 indexing updates `books.article_count` to the exact count of content articles that yielded chunks (excluding redirect stubs and disambiguation pages).

## 2. Main-Article DOM Extraction & Stripped Chrome

`parse_and_merge_sections` parses each article's HTML **once** using pre-compiled CSS selectors (`OnceLock`) and selects the narrowest content root in preference order:

1. `div.mw-parser-output`
2. `#mw-content-text`
3. `main#content`
4. `main`
5. `article`
6. `body`

During DOM traversal, `should_skip_element` and `is_layout_or_nav_table` strip non-content chrome while keeping body prose, `table.infobox` (including `table.biota`), `.quotebox` callouts, and `<= 20`-row data tables intact:

- **HTML5 chrome & embedded markup tags:** `script`, `style`, `noscript`, `template`, `svg`, `figure`, `footer`, `nav`, `header`, `aside`, `menu`, `form`, `button`, `dialog`, and MathML auxiliary tags `mphantom`, `annotation`, `annotation-xml` (preventing `<mphantom>` placeholder characters from corrupting chemical/math formulas).
- **ARIA & visibility attributes:** `hidden`, inline `style` containing `display:none` (whitespace/case-insensitive), `aria-hidden="true"`, and `role` in `navigation | banner | contentinfo | complementary | search | menu | menubar | toolbar | dialog | figure`.
- **MediaWiki / Kiwix chrome IDs & classes:**
  - Footers & page chrome: `footer`, `mw-footer`, `mw-footer-container`, `minerva-footer`, `printfooter`, `footer-info`, `footer-places`, `zim-footer`, `mw-body-header`, `vector-page-titlebar`, `mw-navigation`, `mw-panel`, `mw-head`, `mw-page-base`, `mw-head-base`, `jump-to-nav`, `mw-jump-link`, `vector-header`, `vector-main-menu`, `vector-page-toolbar`, `vector-toc`, `toc`, `siteSub`, `contentSub`.
  - Categories & hidden metadata: `catlinks`, `mw-normal-catlinks`, `mw-hidden-catlinks`, `mw-category-generated`, `shortdescription`, `metadata`, `mw-empty-elt`, `noprint`, `nomobile`, `Z3988`, `switcher-label`, `cs1-hidden-error`, `mw-ext-cite-error`, `navigation-not-searchable`.
  - Navigation boxes, sidebars & portal bars: `navbox`, `navbox-inner`, `navbox-subgroup`, `navbox-styles`, `navbox-columns-table`, `vertical-navbox`, `cisb-table`, `sidebar`, `sidebar-collapse`, `sidebar-nomobile`, `subinfobox`, `clade`, `authority-control`, `mw-authority-control`, `portalbox`, `portal-bar`, `sisterproject`, `sistersitebox`, `side-box`, `ambox`, `tmbox`, `ombox`, `cmbox`, `fmbox`, `mbox-small`, `hatnote`.
  - Citations, pronunciation, coordinates & media galleries: `reference`, `mw-ref`, `mw-references-wrap`, `references`, `reflist`, `refbegin`, `refcolumns`, `mw-cite-backlink`, `mw-editsection`, `mw-editsection-like`, `thumb`, `gallery`, `ext-phonos`, `ext-phonos-attribution`, `geo-nondefault`, `geo-multi-punct`, `geo-inline-hidden`, `coordinates`, `mw-indicators`, `mw-kartographer-maplink`, `taxobox-edit-taxonomy`, `infobox-hiddenrow`.
- **Unicode normalization:** `normalize_whitespace` strips `\u{feff}` (BOM) and `\u{200b}` (zero-width space) and collapses whitespace.

## 3. Sectioning, Token Packing, Infoboxes & Tables

- **Headings & lead:** Text before the first heading forms `ChunkKind::Lead` (`"Introduction"`). Headings `<h2>` through `<h6>` open `ChunkKind::Section` blocks with full hierarchical breadcrumbs and HTML fragment anchors.
- **Short-section merge & window splitting:** Body sections under `MIN_SECTION_TOKENS` (`250`) merge forward into the next `ChunkKind::Section` sibling without crossing `Lead`, `Infobox`, or `Table` boundaries. Single paragraphs, lists, infobox lines, or table rows exceeding `MAX_SINGLE_BLOCK_TOLERANCE_TOKENS` (`880`, +10% tolerance above `MAX_CHUNK_TOKENS = 800`) split deterministically along line, sentence, word, and character boundaries before packing chunks with 1-paragraph overlap across multi-paragraph windows.
- **Dropped trailing boilerplate sections:** Heading titles matching `references`, `notes`, `explanatory notes`, `citations`, `works cited`, `general and cited sources`, `footnotes`, `external links`, `further reading`, `see also`, `bibliography`, or `sources` are skipped.
- **Infoboxes (`ChunkKind::Infobox`):** `table.infobox` / `table.infobox_v3` blocks flatten into `key: value` lines (titled from `caption.infobox-title` or `.infobox-above`), retaining `.infobox-header`, `.infobox-subheader`, `.infobox-full-data`, and two-`<td>` taxonomy rows in `table.biota` infoboxes.
- **Data tables (`ChunkKind::Table`):** Non-layout tables with `<= MAX_TABLE_ROWS` (`20`) direct rows flatten into pipe-delimited rows; larger tables are skipped.

## 4. Determinism & Pointer-Only Caching

- Every extracted chunk is identified by a [`ChunkPointer`](../src/types.rs) (`chunk_id`, `book_id`, `entry_idx`, `section_ord`, `para_start`, `para_end`, `kind`, `tokens`, `text_hash`) computed deterministically under `CURRENT_CHUNKER_VERSION`.
- Any change to DOM filtering, section splitting, or flattening rules requires bumping `CURRENT_CHUNKER_VERSION` and verifying golden re-extraction determinism tests.
- **Pointer-only persistence:** Tantivy, `usearch`, and SQLite never persist chunk or article text (`spool/` is deleted in Stage 5). At query time, `ZimChunkReextractor` may keep a small volatile in-memory LRU cache (`128` entries keyed by `(book_uuid, entry_idx)`) of parsed `ParsedSection` structures and always verifies `text_hash` on re-extraction.

## 5. Read-Time Simplified-Markdown Sanitizer for MCP

To keep ZIM retrieval lean and readable for LLMs without modifying indexed chunks or bumping `CURRENT_CHUNKER_VERSION`, [`src/chunker/markdown.rs`](../src/chunker/markdown.rs) layers a read-time simplified-Markdown sanitizer directly onto the shared DOM predicates from [`src/chunker/html.rs`](../src/chunker/html.rs):

- **Shared noise stripping:** Reuses `find_content_root`, `should_skip_element`, `is_infobox_table`, `is_layout_or_nav_table`, `is_dropped_section_title`, and `extract_infobox_section` so navigation bars, footers, TOCs, hatnotes, citation markers, hidden elements, and trailing boilerplate sections remain omitted.
- **Lossy simplified Markdown:**
  - **Links & styling churn:** Drops inline `<a>` target URLs (retaining visible link text) and inline `<b>`/`<i>` markup.
  - **Code & math:** `<pre>` blocks preserve newlines and indentation inside fenced code blocks (extracting language hints from `.mw-highlight-lang-*`, `.language-*`, or `.lang-*` classes and scaling backtick fences when nested backticks appear); inline `<code>`/`<kbd>`/`<samp>` use backtick spans; `<math>` elements prefer TeX `<annotation encoding="...tex...">` (`$...$` inline or `$$...$$` for `display="block"`), falling back to MathML text otherwise.
  - **Structure & tables:** Nested `<ul>`/`<ol>` preserve indentation up to 4 levels; `<blockquote>` prefixes lines with `> `; `<dl>` formats as `- **Term**: definition`; `table.infobox` formats as `**Header**` and `- **Key**: Value`; data tables render as GFM pipe tables (`| col | ... |` with escaped `\|`) up to `MAX_MARKDOWN_TABLE_ROWS` (`100`) rows in full-article reads.
- **Token-aware truncation:** `truncate_markdown_to_tokens` preserves newlines and automatically closes open code fences if truncated mid-block.
- **MCP surface:**
  - `read` accepts `format: "markdown" | "plain"` (default `"markdown"`). Chunk-aligned Markdown (`sanitize_sections_for_chunks`) preserves exact `section_ord` and `para_start..para_end` bounds against existing `ChunkPointer` coordinates.
  - `read_article` sanitizes a full ZIM HTML article (`# Title`, `##`/`###` headings, table of contents `sections`, or an optional single `section` plus nested subsections) without merging short sections or restricting data tables to 20 rows.
