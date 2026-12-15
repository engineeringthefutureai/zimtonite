//! Read-time simplified-Markdown sanitizer for MCP article and passage retrieval.
//!
//! Reuses the deterministic DOM noise-stripping rules from [`crate::chunker::html`] so
//! ZIM navigation chrome, footers, sidebars, and citation clutter stay omitted without
//! modifying indexing chunks or bumping `CURRENT_CHUNKER_VERSION`.

use std::fmt::Write as _;
use std::sync::OnceLock;

use scraper::{ElementRef, Html, Node, Selector};

use crate::chunker::html::{
    cached_selector, clean_cell_text, clean_element_text, contains_ascii_case, estimate_tokens,
    extract_heading_anchor, extract_infobox_section, extract_meta_refresh_target_doc,
    find_content_root, is_disambiguation_page, is_dropped_section_title, is_infobox_table,
    is_layout_or_nav_table, nearest_ancestor_table, normalize_whitespace, should_skip_element,
    split_oversized_block, MAX_CHUNK_TOKENS, MAX_SINGLE_BLOCK_TOLERANCE_TOKENS, MAX_TABLE_ROWS,
    MIN_SECTION_TOKENS,
};
use crate::types::ChunkKind;

/// Maximum data-table rows rendered in read-time article/section Markdown before truncation.
pub const MAX_MARKDOWN_TABLE_ROWS: usize = 100;

const MAX_LIST_DEPTH: usize = 4;

/// A sanitized section rendered for read-time MCP retrieval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedSection {
    /// Section classification (`Lead`, `Section`, `Infobox`, or `Table`).
    pub kind: ChunkKind,
    /// Heading level (`2..=6` for section headings, `0` for `Lead` / standalone `Infobox` / `Table`).
    pub level: u8,
    /// Section title (`"Introduction"` for lead).
    pub title: String,
    /// Optional HTML fragment anchor without leading `#`.
    pub anchor: Option<String>,
    /// Heading breadcrumbs starting with the article title.
    pub breadcrumbs: Vec<String>,
    /// Simplified-Markdown blocks in document order.
    pub blocks: Vec<String>,
}

impl SanitizedSection {
    /// Joins the section's blocks using the appropriate separator (`"\n"` for infoboxes, `"\n\n"` otherwise).
    pub fn render_blocks(&self) -> String {
        let sep = match self.kind {
            ChunkKind::Infobox => "\n",
            ChunkKind::Lead | ChunkKind::Section | ChunkKind::Table => "\n\n",
        };
        self.blocks.join(sep)
    }

    /// Renders this section as simplified Markdown, optionally prefixed by its heading.
    pub fn render_markdown(&self, include_heading: bool) -> String {
        let body = self.render_blocks();
        if !include_heading || self.kind == ChunkKind::Lead || self.title.trim().is_empty() {
            return body;
        }
        let hashes = match self.level {
            0 => "###",
            lvl => match lvl.clamp(2, 6) {
                2 => "##",
                3 => "###",
                4 => "####",
                5 => "#####",
                _ => "######",
            },
        };
        if body.is_empty() {
            format!("{hashes} {}", self.title)
        } else {
            format!("{hashes} {}\n\n{body}", self.title)
        }
    }
}

/// A full ZIM HTML article sanitized into simplified-Markdown sections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedArticle {
    /// Resolved article title.
    pub title: String,
    /// Non-empty sanitized sections in reading order.
    pub sections: Vec<SanitizedSection>,
}

impl SanitizedArticle {
    /// Lists titles of all non-empty sections in reading order.
    pub fn section_titles(&self) -> Vec<String> {
        self.sections.iter().map(|s| s.title.clone()).collect()
    }

    /// Renders the entire sanitized article as simplified Markdown.
    pub fn render_markdown(&self) -> String {
        let mut parts = Vec::with_capacity(self.sections.len() + 1);
        let title = self.title.trim();
        if !title.is_empty() {
            parts.push(format!("# {title}"));
        }
        for sec in &self.sections {
            let rendered = sec.render_markdown(true);
            if !rendered.is_empty() {
                parts.push(rendered);
            }
        }
        parts.join("\n\n")
    }

    /// Finds a section matching `section_query` (by exact title/anchor, space/underscore match,
    /// or substring) and renders it along with any nested child subsections.
    pub fn render_section(&self, section_query: &str) -> Option<(&SanitizedSection, String)> {
        let query = section_query.trim();
        if query.is_empty() || self.sections.is_empty() {
            return None;
        }

        let norm_query = normalize_section_lookup(query);
        let idx = self
            .sections
            .iter()
            .position(|s| {
                s.title.eq_ignore_ascii_case(query)
                    || s.anchor
                        .as_deref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(query))
            })
            .or_else(|| {
                self.sections.iter().position(|s| {
                    normalize_section_lookup(&s.title) == norm_query
                        || s.anchor
                            .as_deref()
                            .is_some_and(|a| normalize_section_lookup(a) == norm_query)
                })
            })
            .or_else(|| {
                self.sections.iter().position(|s| {
                    normalize_section_lookup(&s.title).contains(&norm_query)
                        || s.anchor
                            .as_deref()
                            .is_some_and(|a| normalize_section_lookup(a).contains(&norm_query))
                })
            })?;

        let matched = &self.sections[idx];
        let mut parts = vec![matched.render_markdown(true)];

        if matched.level >= 2 {
            for child in &self.sections[idx + 1..] {
                if child.kind == ChunkKind::Lead
                    || (child.level >= 2 && child.level <= matched.level)
                {
                    break;
                }
                let child_md = child.render_markdown(true);
                if !child_md.is_empty() {
                    parts.push(child_md);
                }
            }
        }

        Some((matched, parts.join("\n\n")))
    }
}

fn normalize_section_lookup(raw: &str) -> String {
    raw.trim()
        .trim_start_matches('#')
        .replace('_', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Markdown view aligned 1:1 with `parse_and_merge_sections` chunk section & paragraph coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkMarkdownSection {
    /// Section kind matching the indexed `ChunkPointer`.
    pub kind: ChunkKind,
    /// Section title matching the indexed section.
    pub section_title: String,
    /// Markdown-formatted paragraphs in exact 1:1 correspondence with `ParsedSection.paragraphs`.
    pub md_paragraphs: Vec<String>,
}

/// Parses `html` into simplified-Markdown sections aligned 1:1 with `parse_and_merge_sections`.
///
/// Short-section merging is evaluated on the paired plain paragraphs so `section_ord` and
/// `para_start..para_end` bounds stay identical to the indexed pointers.
pub fn sanitize_sections_for_chunks(title: &str, html: &str) -> Vec<ChunkMarkdownSection> {
    if title.to_ascii_lowercase().contains("(disambiguation)") {
        return Vec::new();
    }
    if is_disambiguation_page(title, html) {
        return Vec::new();
    }

    let doc = Html::parse_document(html);
    if contains_ascii_case(html, b"http-equiv") && extract_meta_refresh_target_doc(&doc).is_some() {
        return Vec::new();
    }

    let root = find_content_root(&doc);
    let mut walker = AlignedChunkWalker {
        article_title: title.trim().to_string(),
        dropped_at_level: None,
        sections: Vec::new(),
        current_narrative: Some(PairedSection {
            kind: ChunkKind::Lead,
            section_title: "Introduction".to_string(),
            plain_paragraphs: Vec::new(),
            md_paragraphs: Vec::new(),
        }),
    };

    if let Some(root_el) = root {
        walker.walk_children(root_el);
    }
    walker.finish()
}

/// Sanitizes an article's HTML into clean, lossy simplified Markdown for MCP `read_article`.
pub fn sanitize_article_markdown(title: &str, html: &str) -> SanitizedArticle {
    let article_title = title.trim().to_string();
    let doc = Html::parse_document(html);
    if contains_ascii_case(html, b"http-equiv") && extract_meta_refresh_target_doc(&doc).is_some() {
        return SanitizedArticle {
            title: article_title,
            sections: Vec::new(),
        };
    }

    let root = find_content_root(&doc);
    let mut walker = ArticleMarkdownWalker {
        article_title: article_title.clone(),
        heading_stack: Vec::new(),
        dropped_at_level: None,
        sections: Vec::new(),
        current_narrative: Some(SanitizedSection {
            kind: ChunkKind::Lead,
            level: 0,
            title: "Introduction".to_string(),
            anchor: None,
            breadcrumbs: if article_title.is_empty() {
                Vec::new()
            } else {
                vec![article_title.clone()]
            },
            blocks: Vec::new(),
        }),
    };

    if let Some(root_el) = root {
        walker.walk_children(root_el);
    }

    SanitizedArticle {
        title: article_title,
        sections: walker.finish(),
    }
}

/// Truncates Markdown cleanly to `max_tokens` without collapsing newlines or leaving code fences unclosed.
pub fn truncate_markdown_to_tokens(text: &str, max_tokens: usize) -> (String, usize, bool) {
    let total_tokens = usize::from(estimate_tokens(text));
    if max_tokens == 0 {
        return (String::new(), 0, !text.is_empty());
    }
    if total_tokens <= max_tokens {
        return (text.to_string(), total_tokens, false);
    }

    let mut out = String::new();
    let mut open_fence: Option<usize> = None;

    for raw_line in text.split('\n') {
        let candidate_len = if out.is_empty() {
            raw_line.len()
        } else {
            out.len() + 1 + raw_line.len()
        };
        let mut candidate = String::with_capacity(candidate_len + 8);
        if !out.is_empty() {
            candidate.push_str(&out);
            candidate.push('\n');
        }
        candidate.push_str(raw_line);

        let next_fence = update_fence_state(open_fence, raw_line);
        let fence_overhead = next_fence.map_or(0, |ticks| ticks + 1);
        let check_tokens =
            usize::from(estimate_tokens(&candidate)) + if fence_overhead > 0 { 2 } else { 0 };

        if check_tokens > max_tokens {
            if out.is_empty() {
                out = truncate_single_line_words(raw_line, max_tokens.saturating_sub(2).max(1));
                open_fence = update_fence_state(open_fence, &out);
            }
            break;
        }

        out = candidate;
        open_fence = next_fence;
    }

    while out.ends_with('\n') {
        out.pop();
    }

    if let Some(ticks) = open_fence {
        if !out.is_empty() {
            out.push('\n');
        }
        for _ in 0..ticks {
            out.push('`');
        }
    }

    let tok = usize::from(estimate_tokens(&out));
    (out, tok, true)
}

fn update_fence_state(current: Option<usize>, line: &str) -> Option<usize> {
    let trimmed = line.trim_start();
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return current;
    }
    match current {
        None => Some(ticks),
        Some(open_ticks) if ticks >= open_ticks && trimmed[ticks..].trim().is_empty() => None,
        Some(open_ticks) => Some(open_ticks),
    }
}

fn truncate_single_line_words(line: &str, max_tokens: usize) -> String {
    let mut out = String::new();
    for word in line.split_whitespace() {
        let mut candidate = String::with_capacity(out.len() + 1 + word.len());
        if !out.is_empty() {
            candidate.push_str(&out);
            candidate.push(' ');
        }
        candidate.push_str(word);
        if usize::from(estimate_tokens(&candidate)) > max_tokens {
            break;
        }
        out = candidate;
    }
    if out.is_empty() {
        let max_chars = max_tokens.saturating_mul(3).max(1);
        out = line.chars().take(max_chars).collect();
    }
    out
}

// ---------------------------------------------------------------------------
// Aligned chunk walker (mirrors parse_and_merge_sections 1:1)
// ---------------------------------------------------------------------------

struct PairedSection {
    kind: ChunkKind,
    section_title: String,
    plain_paragraphs: Vec<String>,
    md_paragraphs: Vec<String>,
}

struct AlignedChunkWalker {
    article_title: String,
    dropped_at_level: Option<u8>,
    sections: Vec<PairedSection>,
    current_narrative: Option<PairedSection>,
}

impl AlignedChunkWalker {
    fn flush_current_narrative(&mut self) {
        if let Some(sec) = self.current_narrative.take() {
            if !sec.plain_paragraphs.is_empty() {
                self.sections.push(sec);
            }
        }
    }

    fn walk_children(&mut self, parent: ElementRef<'_>) {
        for child in parent.children() {
            if let Some(el) = ElementRef::wrap(child) {
                self.visit_element(el);
            }
        }
    }

    fn visit_element(&mut self, el: ElementRef<'_>) {
        if should_skip_element(el) {
            return;
        }

        let tag = el.value().name();
        match tag {
            "h2" | "h3" | "h4" | "h5" | "h6" => {
                let level = heading_level(tag);
                self.handle_heading(el, level);
            }
            "table" => {
                self.handle_table(el);
            }
            "p" => {
                if self.dropped_at_level.is_none() {
                    let plain = clean_element_text(el);
                    let md = render_inline_markdown(el, false);
                    self.push_pair(plain, md);
                }
            }
            "blockquote" => {
                if self.dropped_at_level.is_none() {
                    let plain = clean_element_text(el);
                    let md = render_blockquote_markdown(el);
                    self.push_pair(plain, md);
                }
            }
            "pre" => {
                if self.dropped_at_level.is_none() {
                    let plain = clean_element_text(el);
                    let md = render_code_block_markdown(el);
                    self.push_pair(plain, md);
                }
            }
            "ul" | "ol" => {
                if self.dropped_at_level.is_none() {
                    let plain = extract_plain_list_text(el);
                    let md = render_list_markdown(el, 0);
                    self.push_pair(plain, md);
                }
            }
            "dl" => {
                if self.dropped_at_level.is_none() {
                    let plain = extract_plain_dl_text(el);
                    let md = render_dl_markdown(el);
                    self.push_pair(plain, md);
                }
            }
            _ => self.walk_children(el),
        }
    }

    fn push_pair(&mut self, plain: String, md: String) {
        let plain_parts =
            split_oversized_block(&plain, MAX_CHUNK_TOKENS, MAX_SINGLE_BLOCK_TOLERANCE_TOKENS);
        if plain_parts.is_empty() {
            return;
        }
        let Some(sec) = self.current_narrative.as_mut() else {
            return;
        };
        if plain_parts.len() == 1 {
            let formatted = if md.is_empty() {
                plain_parts[0].clone()
            } else {
                md
            };
            sec.plain_paragraphs.extend(plain_parts);
            sec.md_paragraphs.push(formatted);
            return;
        }
        let md_parts =
            split_oversized_block(&md, MAX_CHUNK_TOKENS, MAX_SINGLE_BLOCK_TOLERANCE_TOKENS);
        if md_parts.len() == plain_parts.len() {
            sec.plain_paragraphs.extend(plain_parts);
            sec.md_paragraphs.extend(md_parts);
        } else {
            sec.md_paragraphs.extend(plain_parts.iter().cloned());
            sec.plain_paragraphs.extend(plain_parts);
        }
    }

    fn handle_heading(&mut self, el: ElementRef<'_>, level: u8) {
        let heading_text = clean_element_text(el);
        if heading_text.is_empty() {
            return;
        }

        if let Some(dropped_lvl) = self.dropped_at_level {
            if level > dropped_lvl {
                return;
            }
            self.dropped_at_level = None;
        }

        self.flush_current_narrative();

        if is_dropped_section_title(&heading_text) {
            self.dropped_at_level = Some(level);
            return;
        }

        self.current_narrative = Some(PairedSection {
            kind: ChunkKind::Section,
            section_title: heading_text,
            plain_paragraphs: Vec::new(),
            md_paragraphs: Vec::new(),
        });
    }

    fn handle_table(&mut self, el: ElementRef<'_>) {
        if self.dropped_at_level.is_some() {
            return;
        }

        if is_infobox_table(el) {
            if let Some(infobox) = extract_infobox_section(&self.article_title, el) {
                let md_lines = infobox
                    .paragraphs
                    .iter()
                    .map(|line| format_infobox_line_markdown(line))
                    .collect();
                self.sections.push(PairedSection {
                    kind: ChunkKind::Infobox,
                    section_title: infobox.section_title,
                    plain_paragraphs: infobox.paragraphs,
                    md_paragraphs: md_lines,
                });
            }
            return;
        }

        if is_layout_or_nav_table(el) {
            return;
        }

        let section_title = self
            .current_narrative
            .as_ref()
            .map(|s| s.section_title.clone())
            .unwrap_or_else(|| "Table".to_string());

        if let Some((plain_rows, md_rows)) = extract_chunk_table_rows(el) {
            self.sections.push(PairedSection {
                kind: ChunkKind::Table,
                section_title: format!("{section_title} (Table)"),
                plain_paragraphs: plain_rows,
                md_paragraphs: md_rows,
            });
        }
    }

    fn finish(mut self) -> Vec<ChunkMarkdownSection> {
        self.flush_current_narrative();
        merge_paired_short_sections(self.sections)
    }
}

fn merge_paired_short_sections(sections: Vec<PairedSection>) -> Vec<ChunkMarkdownSection> {
    let mut out: Vec<PairedSection> = Vec::with_capacity(sections.len());
    let mut pending_plain: Vec<String> = Vec::new();
    let mut pending_md: Vec<String> = Vec::new();

    for mut sec in sections {
        if sec.kind == ChunkKind::Section {
            if !pending_plain.is_empty() {
                let mut combined_plain = std::mem::take(&mut pending_plain);
                combined_plain.extend(sec.plain_paragraphs);
                sec.plain_paragraphs = combined_plain;

                let mut combined_md = std::mem::take(&mut pending_md);
                combined_md.extend(sec.md_paragraphs);
                sec.md_paragraphs = combined_md;
            }
            let combined_text = sec.plain_paragraphs.join("\n\n");
            if usize::from(estimate_tokens(&combined_text)) < MIN_SECTION_TOKENS {
                pending_plain = sec.plain_paragraphs;
                pending_md = sec.md_paragraphs;
            } else {
                out.push(sec);
            }
        } else {
            out.push(sec);
        }
    }

    if !pending_plain.is_empty() {
        if let Some(last_sec) = out.iter_mut().rev().find(|s| s.kind == ChunkKind::Section) {
            last_sec.plain_paragraphs.extend(pending_plain);
            last_sec.md_paragraphs.extend(pending_md);
        } else {
            out.push(PairedSection {
                kind: ChunkKind::Section,
                section_title: "Details".to_string(),
                plain_paragraphs: pending_plain,
                md_paragraphs: pending_md,
            });
        }
    }

    out.into_iter()
        .map(|s| ChunkMarkdownSection {
            kind: s.kind,
            section_title: s.section_title,
            md_paragraphs: s.md_paragraphs,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Full-article Markdown walker (preserves headings and larger tables)
// ---------------------------------------------------------------------------

struct ArticleMarkdownWalker {
    article_title: String,
    heading_stack: Vec<(u8, String)>,
    dropped_at_level: Option<u8>,
    sections: Vec<SanitizedSection>,
    current_narrative: Option<SanitizedSection>,
}

impl ArticleMarkdownWalker {
    fn flush_current_narrative(&mut self) {
        if let Some(sec) = self.current_narrative.take() {
            if !sec.blocks.is_empty() {
                self.sections.push(sec);
            }
        }
    }

    fn current_breadcrumbs(&self) -> Vec<String> {
        let mut crumbs = Vec::with_capacity(1 + self.heading_stack.len());
        if !self.article_title.is_empty() {
            crumbs.push(self.article_title.clone());
        }
        for (_, h) in &self.heading_stack {
            crumbs.push(h.clone());
        }
        crumbs
    }

    fn walk_children(&mut self, parent: ElementRef<'_>) {
        for child in parent.children() {
            if let Some(el) = ElementRef::wrap(child) {
                self.visit_element(el);
            }
        }
    }

    fn visit_element(&mut self, el: ElementRef<'_>) {
        if should_skip_element(el) {
            return;
        }

        let tag = el.value().name();
        match tag {
            "h2" | "h3" | "h4" | "h5" | "h6" => {
                let level = heading_level(tag);
                self.handle_heading(el, level);
            }
            "table" => {
                self.handle_table(el);
            }
            "p" => {
                if self.dropped_at_level.is_none() {
                    self.push_block(render_inline_markdown(el, false));
                }
            }
            "blockquote" => {
                if self.dropped_at_level.is_none() {
                    self.push_block(render_blockquote_markdown(el));
                }
            }
            "pre" => {
                if self.dropped_at_level.is_none() {
                    self.push_block(render_code_block_markdown(el));
                }
            }
            "ul" | "ol" => {
                if self.dropped_at_level.is_none() {
                    self.push_block(render_list_markdown(el, 0));
                }
            }
            "dl" => {
                if self.dropped_at_level.is_none() {
                    self.push_block(render_dl_markdown(el));
                }
            }
            _ => self.walk_children(el),
        }
    }

    fn push_block(&mut self, block: String) {
        if block.is_empty() {
            return;
        }
        if let Some(sec) = self.current_narrative.as_mut() {
            sec.blocks.push(block);
        }
    }

    fn handle_heading(&mut self, el: ElementRef<'_>, level: u8) {
        let heading_text = clean_element_text(el);
        if heading_text.is_empty() {
            return;
        }

        if let Some(dropped_lvl) = self.dropped_at_level {
            if level > dropped_lvl {
                return;
            }
            self.dropped_at_level = None;
        }

        self.flush_current_narrative();

        while let Some((top_lvl, _)) = self.heading_stack.last() {
            if *top_lvl >= level {
                self.heading_stack.pop();
            } else {
                break;
            }
        }

        if is_dropped_section_title(&heading_text) {
            self.dropped_at_level = Some(level);
            return;
        }

        self.heading_stack.push((level, heading_text.clone()));
        let anchor = extract_heading_anchor(el, &heading_text);
        let breadcrumbs = self.current_breadcrumbs();

        self.current_narrative = Some(SanitizedSection {
            kind: ChunkKind::Section,
            level,
            title: heading_text,
            anchor,
            breadcrumbs,
            blocks: Vec::new(),
        });
    }

    fn handle_table(&mut self, el: ElementRef<'_>) {
        if self.dropped_at_level.is_some() {
            return;
        }

        if is_infobox_table(el) {
            if let Some(infobox) = extract_infobox_section(&self.article_title, el) {
                let blocks = infobox
                    .paragraphs
                    .iter()
                    .map(|line| format_infobox_line_markdown(line))
                    .collect();
                self.sections.push(SanitizedSection {
                    kind: ChunkKind::Infobox,
                    level: 0,
                    title: infobox.section_title,
                    anchor: infobox.anchor,
                    breadcrumbs: infobox.breadcrumbs,
                    blocks,
                });
            }
            return;
        }

        if is_layout_or_nav_table(el) {
            return;
        }

        let Some(table_md) = render_article_table_markdown(el, MAX_MARKDOWN_TABLE_ROWS) else {
            return;
        };

        if let Some(sec) = self.current_narrative.as_mut() {
            sec.blocks.push(table_md);
            return;
        }

        let anchor = el
            .value()
            .attr("id")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self.sections.push(SanitizedSection {
            kind: ChunkKind::Table,
            level: 0,
            title: "Table".to_string(),
            anchor,
            breadcrumbs: self.current_breadcrumbs(),
            blocks: vec![table_md],
        });
    }

    fn finish(mut self) -> Vec<SanitizedSection> {
        self.flush_current_narrative();
        self.sections
    }
}

fn heading_level(tag: &str) -> u8 {
    match tag {
        "h2" => 2,
        "h3" => 3,
        "h4" => 4,
        "h5" => 5,
        _ => 6,
    }
}

// ---------------------------------------------------------------------------
// Plain-parity helpers (matching html.rs exactly for chunk boundary alignment)
// ---------------------------------------------------------------------------

fn extract_plain_list_text(el: ElementRef<'_>) -> String {
    let mut items = Vec::new();
    for child in el.children() {
        if let Some(li) = ElementRef::wrap(child) {
            if li.value().name() == "li" && !should_skip_element(li) {
                let item = clean_element_text(li);
                if !item.is_empty() {
                    items.push(format!("- {item}"));
                }
            }
        }
    }
    items.join("\n")
}

fn extract_plain_dl_text(el: ElementRef<'_>) -> String {
    let mut parts = Vec::new();
    for child in el.children() {
        if let Some(item) = ElementRef::wrap(child) {
            if matches!(item.value().name(), "dt" | "dd") && !should_skip_element(item) {
                let txt = clean_element_text(item);
                if !txt.is_empty() {
                    parts.push(txt);
                }
            }
        }
    }
    parts.join("\n")
}

// ---------------------------------------------------------------------------
// Simplified-Markdown element renderers
// ---------------------------------------------------------------------------

fn format_infobox_line_markdown(line: &str) -> String {
    let trimmed = line.trim();
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let header = inner.trim();
        if !header.is_empty() {
            return format!("**{header}**");
        }
    }
    if let Some((key, val)) = trimmed.split_once(": ") {
        let k = key.trim();
        let v = val.trim();
        if !k.is_empty() && !v.is_empty() {
            return format!("- **{k}**: {v}");
        }
    }
    format!("- {trimmed}")
}

fn extract_code_language(pre: ElementRef<'_>) -> Option<String> {
    if let Some(lang) = find_lang_in_classes(pre) {
        return Some(lang);
    }
    for child in pre.children() {
        if let Some(el) = ElementRef::wrap(child) {
            if el.value().name() == "code" {
                if let Some(lang) = find_lang_in_classes(el) {
                    return Some(lang);
                }
            }
        }
    }
    if let Some(parent) = pre.parent().and_then(ElementRef::wrap) {
        if let Some(lang) = find_lang_in_classes(parent) {
            return Some(lang);
        }
    }
    None
}

fn find_lang_in_classes(el: ElementRef<'_>) -> Option<String> {
    for cls in el.value().classes() {
        let candidate = cls
            .strip_prefix("mw-highlight-lang-")
            .or_else(|| cls.strip_prefix("language-"))
            .or_else(|| cls.strip_prefix("lang-"));
        if let Some(raw) = candidate {
            let trimmed = raw.trim();
            if !trimmed.is_empty()
                && trimmed
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'#' | b'_'))
            {
                return Some(trimmed.to_ascii_lowercase());
            }
        }
    }
    None
}

fn collect_pre_raw(el: ElementRef<'_>, out: &mut String) {
    if should_skip_element(el) {
        return;
    }
    if el.value().name() == "br" {
        out.push('\n');
        return;
    }
    for child in el.children() {
        match child.value() {
            Node::Text(t) => out.push_str(t.as_ref()),
            Node::Element(_) => {
                if let Some(child_el) = ElementRef::wrap(child) {
                    collect_pre_raw(child_el, out);
                }
            }
            _ => {}
        }
    }
}

fn max_backtick_run(text: &str) -> usize {
    let mut best = 0usize;
    let mut cur = 0usize;
    for b in text.bytes() {
        if b == b'`' {
            cur += 1;
            best = best.max(cur);
        } else {
            cur = 0;
        }
    }
    best
}

fn render_code_block_markdown(pre: ElementRef<'_>) -> String {
    let mut raw = String::new();
    collect_pre_raw(pre, &mut raw);
    let cleaned = raw
        .replace("\r\n", "\n")
        .replace(['\r', '\u{feff}', '\u{200b}'], "");
    let mut lines: Vec<&str> = cleaned.split('\n').map(str::trim_end).collect();
    while lines.first().is_some_and(|l| l.is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    if lines.is_empty() {
        return String::new();
    }

    let body = lines.join("\n");
    let fence_len = (max_backtick_run(&body) + 1).max(3);
    let fence: String = "`".repeat(fence_len);
    let lang = extract_code_language(pre).unwrap_or_default();
    format!("{fence}{lang}\n{body}\n{fence}")
}

fn strip_displaystyle_wrapper(tex: &str) -> &str {
    let trimmed = tex.trim();
    if let Some(rest) = trimmed
        .strip_prefix("{\\displaystyle")
        .and_then(|s| s.strip_suffix('}'))
    {
        if rest.is_empty() || rest.starts_with(char::is_whitespace) {
            return rest.trim();
        }
    }
    trimmed
}

fn extract_math_markdown(el: ElementRef<'_>) -> String {
    static ANN_SEL: OnceLock<Selector> = OnceLock::new();
    let is_block = el
        .value()
        .attr("display")
        .is_some_and(|d| d.eq_ignore_ascii_case("block"));

    if let Some(sel) = cached_selector(&ANN_SEL, "annotation") {
        for ann in el.select(sel) {
            let is_tex = ann
                .value()
                .attr("encoding")
                .is_some_and(|enc| contains_ascii_case(enc, b"tex"));
            if !is_tex {
                continue;
            }
            let raw: String = ann.text().collect();
            let collapsed = normalize_whitespace(&raw);
            let stripped = strip_displaystyle_wrapper(&collapsed);
            if !stripped.is_empty() {
                return if is_block {
                    format!("$${stripped}$$")
                } else {
                    format!("${stripped}$")
                };
            }
        }
    }

    clean_element_text(el)
}

fn wrap_inline_code(raw: &str) -> String {
    let cleaned = normalize_whitespace(raw);
    if cleaned.is_empty() {
        return String::new();
    }
    let fence_len = max_backtick_run(&cleaned) + 1;
    let fence = "`".repeat(fence_len);
    let needs_pad = cleaned.starts_with('`') || cleaned.ends_with('`');
    if needs_pad {
        format!("{fence} {cleaned} {fence}")
    } else {
        format!("{fence}{cleaned}{fence}")
    }
}

struct InlineMarkdownBuilder {
    out: String,
    pending_space: bool,
    br_newline: bool,
    collect_nested_lists: bool,
    nested_lists: Vec<String>,
}

impl InlineMarkdownBuilder {
    fn new(br_newline: bool, collect_nested_lists: bool) -> Self {
        Self {
            out: String::new(),
            pending_space: false,
            br_newline,
            collect_nested_lists,
            nested_lists: Vec::new(),
        }
    }

    fn push_text(&mut self, raw: &str) {
        let cleaned = raw.replace(['\u{feff}', '\u{200b}'], "");
        if cleaned.is_empty() {
            return;
        }
        let mut iter = cleaned.split_whitespace();
        let Some(first) = iter.next() else {
            if !self.out.is_empty() && !self.out.ends_with('\n') {
                self.pending_space = true;
            }
            return;
        };

        let starts_ws = cleaned.chars().next().is_some_and(char::is_whitespace);
        let ends_ws = cleaned.chars().next_back().is_some_and(char::is_whitespace);

        if (self.pending_space || starts_ws) && !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push(' ');
        }
        self.out.push_str(first);
        for word in iter {
            self.out.push(' ');
            self.out.push_str(word);
        }
        self.pending_space = ends_ws;
    }

    fn push_verbatim(&mut self, token: &str) {
        if token.is_empty() {
            return;
        }
        if self.pending_space && !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push(' ');
        }
        self.out.push_str(token);
        self.pending_space = false;
    }

    fn visit(&mut self, el: ElementRef<'_>, list_depth: usize) {
        if should_skip_element(el) {
            return;
        }

        let tag = el.value().name();
        if self.collect_nested_lists && matches!(tag, "ul" | "ol") {
            let rendered = render_list_markdown(el, list_depth);
            if !rendered.is_empty() {
                self.nested_lists.push(rendered);
            }
            return;
        }

        if tag == "math" {
            let math = extract_math_markdown(el);
            self.push_verbatim(&math);
            return;
        }

        if matches!(tag, "code" | "kbd" | "samp") {
            let raw = clean_element_text(el);
            let span = wrap_inline_code(&raw);
            self.push_verbatim(&span);
            return;
        }

        if tag == "br" {
            if self.br_newline {
                if !self.out.is_empty() && !self.out.ends_with('\n') {
                    self.out.push('\n');
                }
                self.pending_space = false;
            } else if !self.out.is_empty() && !self.out.ends_with('\n') {
                self.pending_space = true;
            }
            return;
        }

        let needs_sep = matches!(tag, "div" | "p" | "li" | "tr" | "dt" | "dd" | "td" | "th");
        if needs_sep && !self.out.is_empty() && !self.out.ends_with('\n') {
            self.pending_space = true;
        }

        for child in el.children() {
            match child.value() {
                Node::Text(t) => self.push_text(t.as_ref()),
                Node::Element(_) => {
                    if let Some(child_el) = ElementRef::wrap(child) {
                        self.visit(child_el, list_depth);
                    }
                }
                _ => {}
            }
        }

        if needs_sep && !self.out.is_empty() && !self.out.ends_with('\n') {
            self.pending_space = true;
        }
    }

    fn finish(self) -> (String, Vec<String>) {
        let trimmed = self
            .out
            .lines()
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string();
        (trimmed, self.nested_lists)
    }
}

fn render_inline_markdown(el: ElementRef<'_>, br_newline: bool) -> String {
    let mut builder = InlineMarkdownBuilder::new(br_newline, false);
    builder.visit(el, 0);
    builder.finish().0
}

fn render_list_markdown(el: ElementRef<'_>, depth: usize) -> String {
    let effective_depth = depth.min(MAX_LIST_DEPTH);
    let indent = "  ".repeat(effective_depth);
    let ordered = el.value().name() == "ol";
    let mut lines = Vec::new();
    let mut ord_idx = 1usize;

    for child in el.children() {
        let Some(li) = ElementRef::wrap(child) else {
            continue;
        };
        if li.value().name() != "li" || should_skip_element(li) {
            continue;
        }

        let mut builder = InlineMarkdownBuilder::new(false, true);
        for li_child in li.children() {
            match li_child.value() {
                Node::Text(t) => builder.push_text(t.as_ref()),
                Node::Element(_) => {
                    if let Some(child_el) = ElementRef::wrap(li_child) {
                        builder.visit(child_el, depth + 1);
                    }
                }
                _ => {}
            }
        }
        let (item_text, nested) = builder.finish();

        if !item_text.is_empty() {
            if ordered {
                lines.push(format!("{indent}{ord_idx}. {item_text}"));
                ord_idx += 1;
            } else {
                lines.push(format!("{indent}- {item_text}"));
            }
        } else if ordered && !nested.is_empty() {
            ord_idx += 1;
        }

        for sub in nested {
            lines.push(sub);
        }
    }

    lines.join("\n")
}

fn render_dl_markdown(el: ElementRef<'_>) -> String {
    let mut lines = Vec::new();
    let mut pending_term: Option<String> = None;

    for child in el.children() {
        let Some(item) = ElementRef::wrap(child) else {
            continue;
        };
        if should_skip_element(item) {
            continue;
        }
        match item.value().name() {
            "dt" => {
                if let Some(prev_term) = pending_term.take() {
                    lines.push(format!("- **{prev_term}**"));
                }
                let term = render_inline_markdown(item, false);
                if !term.is_empty() {
                    pending_term = Some(term);
                }
            }
            "dd" => {
                let def = render_inline_markdown(item, false);
                if def.is_empty() {
                    continue;
                }
                if let Some(term) = pending_term.take() {
                    lines.push(format!("- **{term}**: {def}"));
                } else {
                    lines.push(format!("- {def}"));
                }
            }
            _ => {}
        }
    }
    if let Some(last_term) = pending_term {
        lines.push(format!("- **{last_term}**"));
    }

    lines.join("\n")
}

fn render_blockquote_markdown(el: ElementRef<'_>) -> String {
    let mut inner_blocks = Vec::new();
    let mut inline_fallback = InlineMarkdownBuilder::new(true, false);

    let flush_fallback = |fb: &mut InlineMarkdownBuilder, out: &mut Vec<String>| {
        let taken = std::mem::replace(fb, InlineMarkdownBuilder::new(true, false));
        let (text, _) = taken.finish();
        if !text.is_empty() {
            out.push(text);
        }
    };

    for child in el.children() {
        match child.value() {
            Node::Text(t) => inline_fallback.push_text(t.as_ref()),
            Node::Element(_) => {
                let Some(child_el) = ElementRef::wrap(child) else {
                    continue;
                };
                if should_skip_element(child_el) {
                    continue;
                }
                match child_el.value().name() {
                    "p" => {
                        flush_fallback(&mut inline_fallback, &mut inner_blocks);
                        let p = render_inline_markdown(child_el, true);
                        if !p.is_empty() {
                            inner_blocks.push(p);
                        }
                    }
                    "ul" | "ol" => {
                        flush_fallback(&mut inline_fallback, &mut inner_blocks);
                        let list = render_list_markdown(child_el, 0);
                        if !list.is_empty() {
                            inner_blocks.push(list);
                        }
                    }
                    "pre" => {
                        flush_fallback(&mut inline_fallback, &mut inner_blocks);
                        let code = render_code_block_markdown(child_el);
                        if !code.is_empty() {
                            inner_blocks.push(code);
                        }
                    }
                    "dl" => {
                        flush_fallback(&mut inline_fallback, &mut inner_blocks);
                        let dl = render_dl_markdown(child_el);
                        if !dl.is_empty() {
                            inner_blocks.push(dl);
                        }
                    }
                    _ => inline_fallback.visit(child_el, 0),
                }
            }
            _ => {}
        }
    }
    flush_fallback(&mut inline_fallback, &mut inner_blocks);

    if inner_blocks.is_empty() {
        return String::new();
    }

    let joined = inner_blocks.join("\n\n");
    joined
        .lines()
        .map(|line| {
            let trimmed = line.trim_end();
            if trimmed.is_empty() {
                ">".to_string()
            } else {
                format!("> {trimmed}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn escape_pipe_cell(text: &str) -> String {
    text.replace('|', "\\|")
}

fn format_gfm_row(cells: &[String], col_count: usize) -> String {
    let mut out = String::from("|");
    for idx in 0..col_count {
        let cell = cells.get(idx).map(String::as_str).unwrap_or("");
        let _ = write!(out, " {} |", escape_pipe_cell(cell));
    }
    out
}

fn format_gfm_separator(col_count: usize) -> String {
    let mut out = String::from("|");
    for _ in 0..col_count {
        out.push_str(" --- |");
    }
    out
}

struct CollectedTable {
    caption: Option<String>,
    rows: Vec<Vec<String>>,
    col_count: usize,
    truncated_rows: usize,
}

fn collect_table_cells(table: ElementRef<'_>, max_rows: usize) -> Option<CollectedTable> {
    static TR_SEL: OnceLock<Selector> = OnceLock::new();
    static CAP_SEL: OnceLock<Selector> = OnceLock::new();

    let tr_sel = cached_selector(&TR_SEL, "tr")?;
    let direct_rows: Vec<ElementRef<'_>> = table
        .select(tr_sel)
        .filter(|tr| nearest_ancestor_table(*tr).map(|t| t.id()) == Some(table.id()))
        .collect();

    if direct_rows.is_empty() {
        return None;
    }

    let total_rows = direct_rows.len();
    let truncated_rows = total_rows.saturating_sub(max_rows);

    let caption = cached_selector(&CAP_SEL, "caption")
        .and_then(|sel| table.select(sel).next())
        .map(clean_cell_text)
        .filter(|c| !c.is_empty());

    let mut rows = Vec::new();
    let mut col_count = 0usize;
    for tr in direct_rows.into_iter().take(max_rows) {
        let cells: Vec<String> = tr
            .children()
            .filter_map(ElementRef::wrap)
            .filter(|c| matches!(c.value().name(), "th" | "td"))
            .map(clean_cell_text)
            .filter(|s| !s.is_empty())
            .collect();
        if !cells.is_empty() {
            col_count = col_count.max(cells.len());
            rows.push(cells);
        }
    }

    if caption.is_none() && rows.is_empty() {
        return None;
    }

    Some(CollectedTable {
        caption,
        rows,
        col_count: col_count.max(1),
        truncated_rows,
    })
}

fn extract_chunk_table_rows(table: ElementRef<'_>) -> Option<(Vec<String>, Vec<String>)> {
    static TR_SEL: OnceLock<Selector> = OnceLock::new();
    static CAP_SEL: OnceLock<Selector> = OnceLock::new();

    let tr_sel = cached_selector(&TR_SEL, "tr")?;
    let direct_rows: Vec<ElementRef<'_>> = table
        .select(tr_sel)
        .filter(|tr| nearest_ancestor_table(*tr).map(|t| t.id()) == Some(table.id()))
        .collect();

    if direct_rows.is_empty() || direct_rows.len() > MAX_TABLE_ROWS {
        return None;
    }

    enum MdTableEntry {
        Row(Vec<String>),
        SplitText(String),
    }

    let mut plain_lines = Vec::new();
    let mut md_entries: Vec<MdTableEntry> = Vec::new();

    if let Some(cap_sel) = cached_selector(&CAP_SEL, "caption") {
        if let Some(cap) = table.select(cap_sel).next() {
            let cap_text = clean_cell_text(cap);
            if !cap_text.is_empty() {
                for piece in split_oversized_block(
                    &cap_text,
                    MAX_CHUNK_TOKENS,
                    MAX_SINGLE_BLOCK_TOLERANCE_TOKENS,
                ) {
                    plain_lines.push(piece.clone());
                    md_entries.push(MdTableEntry::SplitText(format!("*{piece}*")));
                }
            }
        }
    }

    let mut col_count = 0usize;
    for tr in direct_rows {
        let cells: Vec<String> = tr
            .children()
            .filter_map(ElementRef::wrap)
            .filter(|c| matches!(c.value().name(), "th" | "td"))
            .map(clean_cell_text)
            .filter(|s| !s.is_empty())
            .collect();
        if !cells.is_empty() {
            let joined = cells.join(" | ");
            let parts =
                split_oversized_block(&joined, MAX_CHUNK_TOKENS, MAX_SINGLE_BLOCK_TOLERANCE_TOKENS);
            if parts.len() <= 1 {
                plain_lines.extend(parts);
                col_count = col_count.max(cells.len());
                md_entries.push(MdTableEntry::Row(cells));
            } else {
                for part in parts {
                    plain_lines.push(part.clone());
                    md_entries.push(MdTableEntry::SplitText(part));
                }
            }
        }
    }

    if plain_lines.is_empty() {
        return None;
    }

    let cols = col_count.max(1);
    let mut md_lines = Vec::with_capacity(plain_lines.len());
    let mut header_emitted = false;
    for entry in md_entries {
        match entry {
            MdTableEntry::SplitText(s) => md_lines.push(s),
            MdTableEntry::Row(row) => {
                let row_str = format_gfm_row(&row, cols);
                if !header_emitted {
                    header_emitted = true;
                    md_lines.push(format!("{row_str}\n{}", format_gfm_separator(cols)));
                } else {
                    md_lines.push(row_str);
                }
            }
        }
    }

    Some((plain_lines, md_lines))
}

fn render_article_table_markdown(table: ElementRef<'_>, max_rows: usize) -> Option<String> {
    let collected = collect_table_cells(table, max_rows)?;
    let mut lines = Vec::new();
    if let Some(cap) = collected.caption {
        lines.push(format!("*{cap}*"));
    }
    if !collected.rows.is_empty() {
        let cols = collected.col_count;
        for (idx, row) in collected.rows.iter().enumerate() {
            lines.push(format_gfm_row(row, cols));
            if idx == 0 {
                lines.push(format_gfm_separator(cols));
            }
        }
    }
    if collected.truncated_rows > 0 {
        lines.push(format!(
            "*(truncated: {} more rows omitted)*",
            collected.truncated_rows
        ));
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::html::parse_and_merge_sections;

    #[test]
    fn strips_navigation_chrome_links_and_boilerplate_sections() {
        let html = r#"
        <html><body>
        <div class="mw-parser-output">
          <div id="toc">Contents</div>
          <div class="hatnote">For other uses see X.</div>
          <p>The <a href="/wiki/Airship">airship</a> flies<sup class="reference">[1]</sup> cleanly.</p>
          <p style="display:none">Secret hidden text</p>
          <div class="navbox"><table><tr><td>Navbox junk</td></tr></table></div>
          <h2 id="Design">Design<span class="mw-editsection">[edit]</span></h2>
          <p>Rigid frames use <b>aluminum</b> alloys.</p>
          <h2>References</h2>
          <p>Citation list item 1.</p>
          <h2>See also</h2>
          <p>Related article.</p>
        </div>
        <footer id="mw-footer">Footer junk</footer>
        </body></html>
        "#;

        let article = sanitize_article_markdown("Airship", html);
        let md = article.render_markdown();
        assert!(md.starts_with("# Airship"));
        assert!(md.contains("The airship flies cleanly."));
        assert!(md.contains("## Design\n\nRigid frames use aluminum alloys."));
        assert!(!md.contains("/wiki/Airship"));
        assert!(!md.contains("[1]"));
        assert!(!md.contains("[edit]"));
        assert!(!md.contains("Navbox junk"));
        assert!(!md.contains("Footer junk"));
        assert!(!md.contains("Secret hidden text"));
        assert!(!md.contains("Citation list item"));
        assert!(!md.contains("Related article"));
    }

    #[test]
    fn renders_fenced_code_blocks_with_language_indent_and_nested_backticks() {
        let html = r#"
        <div class="mw-parser-output">
          <p>Example code:</p>
          <div class="mw-highlight mw-highlight-lang-rust">
            <pre>fn main() {
    let md = "```";
    println!("{md}");
}</pre>
          </div>
          <p>Or inline <code>let x = `1`;</code> here.</p>
        </div>
        "#;

        let article = sanitize_article_markdown("Rust", html);
        let md = article.render_markdown();
        assert!(md.contains(
            "````rust\nfn main() {\n    let md = \"```\";\n    println!(\"{md}\");\n}\n````"
        ));
        assert!(md.contains("Or inline ``let x = `1`;`` here."));
    }

    #[test]
    fn extracts_tex_math_with_fallback_when_annotation_missing() {
        let html = r#"
        <div class="mw-parser-output">
          <p>Mass-energy equivalence is
            <math><semantics><mrow><mi>E</mi></mrow><annotation encoding="application/x-tex">{\displaystyle E = mc^2}</annotation></semantics></math>.
          </p>
          <p>Block form:</p>
          <p><math display="block"><semantics><mrow><mi>F</mi></mrow><annotation encoding="application/x-tex">F = ma</annotation></semantics></math></p>
          <p>No annotation: <math><mi>a</mi><mo>+</mo><mi>b</mi></math>.</p>
        </div>
        "#;

        let article = sanitize_article_markdown("Physics", html);
        let md = article.render_markdown();
        assert!(md.contains("Mass-energy equivalence is $E = mc^2$."));
        assert!(md.contains("$$F = ma$$"));
        assert!(md.contains("No annotation: a+b."));
    }

    #[test]
    fn renders_nested_lists_blockquotes_dl_infobox_and_large_tables() {
        let mut rows_html = String::from("<tr><th>Index</th><th>Value | Flag</th></tr>");
        for i in 1..=105 {
            rows_html.push_str(&format!("<tr><td>{i}</td><td>row {i} | ok</td></tr>"));
        }

        let html = format!(
            r#"
        <div class="mw-parser-output">
          <table class="infobox">
            <caption class="infobox-title">Linux</caption>
            <tr><th class="infobox-header">Details</th></tr>
            <tr><th>Developer</th><td>Linus Torvalds</td></tr>
          </table>
          <p>Lead paragraph.</p>
          <h2>Overview</h2>
          <ul>
            <li>Kernel
              <ol>
                <li>Scheduler</li>
                <li>Memory</li>
              </ol>
            </li>
            <li>Userspace</li>
          </ul>
          <blockquote>
            <p>Talk is cheap.</p>
            <p>Show me the code.</p>
          </blockquote>
          <dl>
            <dt>POSIX</dt>
            <dd>Portable OS Interface</dd>
          </dl>
          <table><caption>Benchmarks</caption>{rows_html}</table>
        </div>
        "#
        );

        let article = sanitize_article_markdown("Linux", &html);
        let md = article.render_markdown();
        assert!(md.contains("### Infobox: Linux"));
        assert!(md.contains("**Details**\n- **Developer**: Linus Torvalds"));
        assert!(md.contains("- Kernel\n  1. Scheduler\n  2. Memory\n- Userspace"));
        assert!(md.contains("> Talk is cheap.\n>\n> Show me the code."));
        assert!(md.contains("- **POSIX**: Portable OS Interface"));
        assert!(md.contains("| Index | Value \\| Flag |\n| --- | --- |"));
        assert!(md.contains("*(truncated: 6 more rows omitted)*"));
    }

    #[test]
    fn render_section_matches_title_or_anchor_and_includes_nested_subsections() {
        let html = r#"
        <div class="mw-parser-output">
          <p>Lead text.</p>
          <h2 id="History_sec">History</h2>
          <p>Early era.</p>
          <h3>Modern Era</h3>
          <p>Recent developments.</p>
          <h2>Reception</h2>
          <p>Critics praised it.</p>
        </div>
        "#;

        let article = sanitize_article_markdown("Topic", html);
        assert_eq!(
            article.section_titles(),
            vec!["Introduction", "History", "Modern Era", "Reception"]
        );

        let (matched, sec_md) = article
            .render_section("History_sec")
            .expect("matched by anchor");
        assert_eq!(matched.title, "History");
        assert!(sec_md.contains("## History\n\nEarly era."));
        assert!(sec_md.contains("### Modern Era\n\nRecent developments."));
        assert!(!sec_md.contains("Reception"));
    }

    #[test]
    fn chunk_aligned_sanitizer_matches_plain_sections_and_paragraph_counts() {
        let html = r#"
        <div class="mw-parser-output">
          <table class="infobox">
            <caption class="infobox-title">Airship</caption>
            <tr><th>Type</th><td>Aircraft</td></tr>
          </table>
          <p>An airship is a lighter-than-air aircraft.</p>
          <h2>Short</h2>
          <p>Tiny note.</p>
          <h2>Code and Lists</h2>
          <p>Consider this snippet:</p>
          <pre class="language-python">def lift():
    return 42</pre>
          <ul>
            <li>Hydrogen</li>
            <li>Helium</li>
          </ul>
          <table>
            <tr><th>Model</th><th>Year</th></tr>
            <tr><td>LZ 1</td><td>1900</td></tr>
          </table>
          <p>Trailing observation after table.</p>
        </div>
        "#;

        let plain = parse_and_merge_sections("Airship", html);
        let md = sanitize_sections_for_chunks("Airship", html);
        assert_eq!(plain.len(), md.len());
        for (p, m) in plain.iter().zip(md.iter()) {
            assert_eq!(p.kind, m.kind);
            assert_eq!(p.section_title, m.section_title);
            assert_eq!(p.paragraphs.len(), m.md_paragraphs.len());
        }

        // Verify code formatting survived in the aligned Markdown view.
        assert!(md
            .iter()
            .flat_map(|s| s.md_paragraphs.iter())
            .any(|p| p.contains("```python\ndef lift():\n    return 42\n```")));

        // Verify 1:1 alignment when a single <ul> exceeds MAX_SINGLE_BLOCK_TOLERANCE_TOKENS (~2000 tokens).
        let mut big_list = String::from("<div class=\"mw-parser-output\"><ul>");
        for i in 0..140 {
            big_list.push_str(&format!(
                "<li>Bullet item {i} containing detailed historical notes and references for parity checks.</li>"
            ));
        }
        big_list.push_str("</ul></div>");
        let plain_big = parse_and_merge_sections("BigList", &big_list);
        let md_big = sanitize_sections_for_chunks("BigList", &big_list);
        assert_eq!(plain_big.len(), md_big.len());
        for (p, m) in plain_big.iter().zip(md_big.iter()) {
            assert_eq!(p.paragraphs.len(), m.md_paragraphs.len());
        }
    }

    #[test]
    fn markdown_truncation_preserves_newlines_and_closes_open_code_fences() {
        let text = "Intro line.\n\n```rust\nfn alpha() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    let d = 4;\n    let e = 5;\n}\n```\n\nClosing line.";
        let (cut, tokens, truncated) = truncate_markdown_to_tokens(text, 20);
        assert!(truncated);
        assert!(tokens <= 20);
        assert!(cut.contains('\n'));
        assert!(cut.ends_with("\n```"));

        let (full, full_tokens, not_cut) = truncate_markdown_to_tokens(text, 500);
        assert!(!not_cut);
        assert_eq!(full, text);
        assert!(full_tokens > 20);
    }
}
