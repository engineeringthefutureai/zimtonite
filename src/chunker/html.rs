//! HTML DOM parsing, noise stripping, section splitting, and table/infobox flattening.

use std::sync::OnceLock;

use scraper::{ElementRef, Html, Node, Selector};

use crate::types::ChunkKind;

/// Maximum tokens per narrative chunk before splitting at paragraph boundaries.
pub const MAX_CHUNK_TOKENS: usize = 800;

/// Tolerance limit (+10%) for a single oversized paragraph, list, or row before splitting.
pub const MAX_SINGLE_BLOCK_TOLERANCE_TOKENS: usize = MAX_CHUNK_TOKENS + MAX_CHUNK_TOKENS / 10;

/// Minimum tokens for a body section before merging forward into the next sibling section.
pub const MIN_SECTION_TOKENS: usize = 250;

/// Returns `true` for MediaWiki/ZIM utility, maintenance, and category namespaces
/// (while preserving `Portal:` pages and regular article titles containing colons).
pub fn is_non_article_namespace(url: &str, title: &str) -> bool {
    is_non_article_prefix(url) || is_non_article_prefix(title)
}

fn is_non_article_prefix(raw: &str) -> bool {
    let trimmed = raw.trim().trim_start_matches('/');
    let stripped = trimmed
        .strip_prefix("C/")
        .or_else(|| trimmed.strip_prefix("A/"))
        .or_else(|| trimmed.strip_prefix("c/"))
        .or_else(|| trimmed.strip_prefix("a/"))
        .unwrap_or(trimmed);
    if stripped.eq_ignore_ascii_case("index")
        || stripped.starts_with("_assets_/")
        || stripped.starts_with("_res_/")
    {
        return true;
    }
    let Some((prefix, _)) = stripped.split_once(':') else {
        return false;
    };
    let lower = prefix.trim().to_ascii_lowercase();
    if lower == "portal" {
        return false;
    }
    if lower == "talk" || lower.ends_with("_talk") || lower.ends_with(" talk") {
        return true;
    }
    matches!(
        lower.as_str(),
        "category"
            | "special"
            | "wikipedia"
            | "project"
            | "help"
            | "template"
            | "file"
            | "image"
            | "media"
            | "mediawiki"
            | "module"
            | "draft"
            | "timedtext"
            | "topic"
            | "user"
            | "gadget"
            | "gadget_definition"
            | "gadget definition"
    )
}

/// Maximum number of rows for a data table to be flattened into a `ChunkKind::Table` chunk.
pub const MAX_TABLE_ROWS: usize = 20;

/// Heading titles (lowercased) for trailing/boilerplate sections dropped during chunking.
const DROPPED_SECTION_TITLES: &[&str] = &[
    "references",
    "notes",
    "explanatory notes",
    "citations",
    "works cited",
    "general and cited sources",
    "footnotes",
    "external links",
    "further reading",
    "see also",
    "bibliography",
    "sources",
];

/// Intermediate deterministic section structure prior to window splitting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSection {
    pub kind: ChunkKind,
    pub section_title: String,
    pub anchor: Option<String>,
    pub breadcrumbs: Vec<String>,
    pub paragraphs: Vec<String>,
}

impl ParsedSection {
    pub fn separator(&self) -> &'static str {
        match self.kind {
            ChunkKind::Infobox | ChunkKind::Table => "\n",
            ChunkKind::Lead | ChunkKind::Section => "\n\n",
        }
    }
}

/// Deterministically estimates token count for normalized chunk text.
pub fn estimate_tokens(text: &str) -> u16 {
    let chars = text.chars().count();
    if chars == 0 {
        return 0;
    }
    let words = text.split_whitespace().count();
    let word_est = (words.saturating_mul(4)).div_ceil(3);
    let char_est = chars.div_ceil(4);
    word_est.max(char_est).min(usize::from(u16::MAX)) as u16
}

pub(crate) fn cached_selector<'a>(
    slot: &'a OnceLock<Selector>,
    pattern: &str,
) -> Option<&'a Selector> {
    if let Some(sel) = slot.get() {
        return Some(sel);
    }
    let parsed = Selector::parse(pattern).ok()?;
    let _ = slot.set(parsed);
    slot.get()
}

pub(crate) fn contains_ascii_case(haystack: &str, needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

/// Returns `true` if the HTML is a redirect stub using `<meta http-equiv="refresh">`.
pub fn is_redirect_stub(html: &str) -> bool {
    extract_meta_refresh_target(html).is_some()
}

/// Extracts the target URL from a `<meta http-equiv="refresh" content="0;URL='...'">` tag.
pub fn extract_meta_refresh_target(html: &str) -> Option<String> {
    if !contains_ascii_case(html, b"http-equiv") {
        return None;
    }
    let doc = Html::parse_document(html);
    extract_meta_refresh_target_doc(&doc)
}

pub(crate) fn extract_meta_refresh_target_doc(doc: &Html) -> Option<String> {
    static META_SEL: OnceLock<Selector> = OnceLock::new();
    let sel = cached_selector(&META_SEL, "meta[http-equiv]")?;
    for el in doc.select(sel) {
        let Some(equiv) = el.value().attr("http-equiv") else {
            continue;
        };
        if !equiv.eq_ignore_ascii_case("refresh") {
            continue;
        }
        let Some(content) = el.value().attr("content") else {
            continue;
        };
        let lower = content.to_ascii_lowercase();
        if let Some(pos) = lower.find("url=") {
            let raw = content[pos + 4..].trim();
            let unquoted = raw.trim_matches(|c| c == '\'' || c == '"').trim();
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
        return Some(String::new());
    }
    None
}

/// Returns `true` if the article represents a Wikipedia/MediaWiki disambiguation page.
pub fn is_disambiguation_page(title: &str, html: &str) -> bool {
    if title.to_ascii_lowercase().contains("(disambiguation)") {
        return true;
    }
    let doc = Html::parse_document(html);
    is_disambiguation_doc(&doc)
}

fn is_disambiguation_doc(doc: &Html) -> bool {
    static DISAMBIG_SEL: OnceLock<Selector> = OnceLock::new();
    static P_SEL: OnceLock<Selector> = OnceLock::new();

    if let Some(sel) = cached_selector(
        &DISAMBIG_SEL,
        "#disambigbox, .dmbox, .disambiguation, #disambig",
    ) {
        if doc.select(sel).next().is_some() {
            return true;
        }
    }

    if let Some(sel) = cached_selector(&P_SEL, "p") {
        for p in doc.select(sel).take(3) {
            let text = clean_element_text(p).to_ascii_lowercase();
            if text.contains("may refer to:")
                || text.contains("may also refer to:")
                || text.contains("can refer to:")
            {
                return true;
            }
        }
    }

    false
}

/// Parses article HTML into merged, non-empty sections in deterministic order.
pub fn parse_and_merge_sections(title: &str, html: &str) -> Vec<ParsedSection> {
    if title.to_ascii_lowercase().contains("(disambiguation)") {
        return Vec::new();
    }

    let doc = Html::parse_document(html);
    if contains_ascii_case(html, b"http-equiv") && extract_meta_refresh_target_doc(&doc).is_some() {
        return Vec::new();
    }
    if is_disambiguation_doc(&doc) {
        return Vec::new();
    }

    let root = find_content_root(&doc);

    let mut walker = DomSectionWalker {
        article_title: title.trim().to_string(),
        heading_stack: Vec::new(),
        dropped_at_level: None,
        sections: Vec::new(),
        current_narrative: Some(ParsedSection {
            kind: ChunkKind::Lead,
            section_title: "Introduction".to_string(),
            anchor: None,
            breadcrumbs: vec![title.trim().to_string()],
            paragraphs: Vec::new(),
        }),
    };

    if let Some(root_el) = root {
        walker.walk_children(root_el);
    }
    walker.finish()
}

pub(crate) fn find_content_root(doc: &Html) -> Option<ElementRef<'_>> {
    static ROOT_SELS: OnceLock<Vec<Selector>> = OnceLock::new();
    let sels = ROOT_SELS.get_or_init(|| {
        [
            "div.mw-parser-output",
            "#mw-content-text",
            "main#content",
            "main",
            "article",
            "body",
        ]
        .into_iter()
        .filter_map(|s| Selector::parse(s).ok())
        .collect()
    });
    for sel in sels {
        if let Some(el) = doc.select(sel).next() {
            return Some(el);
        }
    }
    Some(doc.root_element())
}

struct DomSectionWalker {
    article_title: String,
    heading_stack: Vec<(u8, String)>,
    dropped_at_level: Option<u8>,
    sections: Vec<ParsedSection>,
    current_narrative: Option<ParsedSection>,
}

impl DomSectionWalker {
    fn flush_current_narrative(&mut self) {
        if let Some(sec) = self.current_narrative.take() {
            if !sec.paragraphs.is_empty() {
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
                let level = match tag {
                    "h2" => 2,
                    "h3" => 3,
                    "h4" => 4,
                    "h5" => 5,
                    _ => 6,
                };
                self.handle_heading(el, level);
            }
            "table" => {
                self.handle_table(el);
            }
            "p" | "blockquote" | "pre" => {
                if self.dropped_at_level.is_none() {
                    let text = clean_element_text(el);
                    self.push_narrative_paragraph(text);
                }
            }
            "ul" | "ol" => {
                if self.dropped_at_level.is_none() {
                    let text = extract_list_text(el);
                    self.push_narrative_paragraph(text);
                }
            }
            "dl" => {
                if self.dropped_at_level.is_none() {
                    let text = extract_dl_text(el);
                    self.push_narrative_paragraph(text);
                }
            }
            _ => {
                self.walk_children(el);
            }
        }
    }

    fn push_narrative_paragraph(&mut self, text: String) {
        let pieces =
            split_oversized_block(&text, MAX_CHUNK_TOKENS, MAX_SINGLE_BLOCK_TOLERANCE_TOKENS);
        if let Some(sec) = self.current_narrative.as_mut() {
            sec.paragraphs.extend(pieces);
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

        self.current_narrative = Some(ParsedSection {
            kind: ChunkKind::Section,
            section_title: heading_text,
            anchor,
            breadcrumbs,
            paragraphs: Vec::new(),
        });
    }

    fn handle_table(&mut self, el: ElementRef<'_>) {
        if self.dropped_at_level.is_some() {
            return;
        }

        if is_infobox_table(el) {
            if let Some(infobox) = extract_infobox_section(&self.article_title, el) {
                self.sections.push(infobox);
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
        let current_anchor = self
            .current_narrative
            .as_ref()
            .and_then(|s| s.anchor.clone());
        let breadcrumbs = self.current_breadcrumbs();

        if let Some(table_sec) =
            extract_data_table_section(el, &section_title, current_anchor, breadcrumbs)
        {
            self.sections.push(table_sec);
        }
    }

    fn finish(mut self) -> Vec<ParsedSection> {
        self.flush_current_narrative();
        merge_short_sections(self.sections)
    }
}

/// Merges `ChunkKind::Section` sections under `MIN_SECTION_TOKENS` forward into the next
/// `ChunkKind::Section` sibling, preserving `Lead`, `Infobox`, and `Table` boundaries.
fn merge_short_sections(sections: Vec<ParsedSection>) -> Vec<ParsedSection> {
    let mut out: Vec<ParsedSection> = Vec::with_capacity(sections.len());
    let mut pending_paras: Vec<String> = Vec::new();

    for mut sec in sections {
        if sec.kind == ChunkKind::Section {
            if !pending_paras.is_empty() {
                let mut combined = std::mem::take(&mut pending_paras);
                combined.extend(sec.paragraphs);
                sec.paragraphs = combined;
            }
            let combined_text = sec.paragraphs.join(sec.separator());
            if usize::from(estimate_tokens(&combined_text)) < MIN_SECTION_TOKENS {
                pending_paras = sec.paragraphs;
            } else {
                out.push(sec);
            }
        } else {
            out.push(sec);
        }
    }

    if !pending_paras.is_empty() {
        // No subsequent Section sibling existed; keep as a Section on its own or attach to last Section.
        if let Some(last_sec) = out.iter_mut().rev().find(|s| s.kind == ChunkKind::Section) {
            last_sec.paragraphs.extend(pending_paras);
        } else {
            out.push(ParsedSection {
                kind: ChunkKind::Section,
                section_title: "Details".to_string(),
                anchor: None,
                breadcrumbs: vec!["Details".to_string()],
                paragraphs: pending_paras,
            });
        }
    }

    out
}

pub(crate) fn is_dropped_section_title(title: &str) -> bool {
    let lower = title.trim().to_ascii_lowercase();
    DROPPED_SECTION_TITLES.iter().any(|&d| lower == d)
}

pub(crate) fn extract_heading_anchor(el: ElementRef<'_>, heading_text: &str) -> Option<String> {
    static ANCHOR_SEL: OnceLock<Selector> = OnceLock::new();
    if let Some(id) = el.value().attr("id") {
        let trimmed = id.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    if let Some(sel) = cached_selector(&ANCHOR_SEL, ".mw-headline[id], span[id]") {
        for span in el.select(sel) {
            if let Some(id) = span.value().attr("id") {
                let trimmed = id.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }

    let slug = heading_text.trim().replace(' ', "_");
    (!slug.is_empty()).then_some(slug)
}

fn has_class(el: ElementRef<'_>, target: &str) -> bool {
    el.value().classes().any(|c| c.eq_ignore_ascii_case(target))
}

fn has_any_class(el: ElementRef<'_>, targets: &[&str]) -> bool {
    el.value()
        .classes()
        .any(|c| targets.iter().any(|t| c.eq_ignore_ascii_case(t)))
}

fn is_hidden_inline(el: ElementRef<'_>) -> bool {
    if el.value().attr("hidden").is_some() {
        return true;
    }
    if let Some(style) = el.value().attr("style") {
        if contains_ascii_case(style, b"display") {
            let mut target = b"display:none".iter().copied();
            let mut cur = target.next();
            for b in style.bytes().filter(|b| !b.is_ascii_whitespace()) {
                match cur {
                    Some(expected) if b.to_ascii_lowercase() == expected => {
                        cur = target.next();
                        if cur.is_none() {
                            return true;
                        }
                    }
                    _ => {
                        target = b"display:none".iter().copied();
                        let first = target.next();
                        if first.is_some_and(|e| b.to_ascii_lowercase() == e) {
                            cur = target.next();
                        } else {
                            target = b"display:none".iter().copied();
                            cur = target.next();
                        }
                    }
                }
            }
        }
    }
    false
}

pub(crate) fn should_skip_element(el: ElementRef<'_>) -> bool {
    let tag = el.value().name();
    if matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "template"
            | "svg"
            | "figure"
            | "footer"
            | "nav"
            | "header"
            | "aside"
            | "menu"
            | "form"
            | "button"
            | "dialog"
            | "mphantom"
            | "annotation"
            | "annotation-xml"
    ) {
        return true;
    }

    if is_hidden_inline(el) {
        return true;
    }

    if el
        .value()
        .attr("aria-hidden")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        return true;
    }

    if matches!(
        el.value().attr("role"),
        Some(
            "navigation"
                | "banner"
                | "contentinfo"
                | "complementary"
                | "search"
                | "menu"
                | "menubar"
                | "toolbar"
                | "dialog"
                | "figure"
        )
    ) {
        return true;
    }

    if matches!(
        el.value().attr("id"),
        Some(
            "toc"
                | "catlinks"
                | "siteSub"
                | "contentSub"
                | "footer"
                | "mw-footer"
                | "mw-footer-container"
                | "minerva-footer"
                | "printfooter"
                | "footer-info"
                | "footer-places"
                | "mw-navigation"
                | "mw-panel"
                | "mw-head"
                | "mw-page-base"
                | "mw-head-base"
                | "jump-to-nav"
                | "mw-jump-link"
                | "mw-indicators"
                | "coordinates"
                | "mw-authority-control"
                | "mw-normal-catlinks"
                | "mw-hidden-catlinks"
                | "mw-category-generated"
        )
    ) {
        return true;
    }

    if has_any_class(
        el,
        &[
            "reference",
            "mw-ref",
            "mw-references-wrap",
            "references",
            "reflist",
            "refbegin",
            "refcolumns",
            "mw-cite-backlink",
            "navbox",
            "navbox-inner",
            "navbox-subgroup",
            "navbox-styles",
            "vertical-navbox",
            "hatnote",
            "mw-editsection",
            "mw-editsection-like",
            "ambox",
            "tmbox",
            "ombox",
            "cmbox",
            "fmbox",
            "mbox-small",
            "sisterproject",
            "sistersitebox",
            "side-box",
            "sidebar",
            "sidebar-collapse",
            "sidebar-nomobile",
            "subinfobox",
            "clade",
            "gallery",
            "noprint",
            "nomobile",
            "mw-empty-elt",
            "toc",
            "shortdescription",
            "metadata",
            "catlinks",
            "thumb",
            "footer",
            "mw-footer",
            "mw-footer-container",
            "minerva-footer",
            "printfooter",
            "footer-info",
            "footer-places",
            "mw-navigation",
            "mw-panel",
            "mw-head",
            "mw-page-base",
            "mw-head-base",
            "jump-to-nav",
            "mw-jump-link",
            "mw-indicators",
            "coordinates",
            "mw-authority-control",
            "authority-control",
            "portalbox",
            "portal-bar",
            "mw-normal-catlinks",
            "mw-hidden-catlinks",
            "mw-category-generated",
            "vector-header",
            "vector-main-menu",
            "vector-page-toolbar",
            "vector-toc",
            "vector-page-titlebar",
            "mw-body-header",
            "zim-footer",
            "ext-phonos",
            "ext-phonos-attribution",
            "geo-nondefault",
            "geo-multi-punct",
            "geo-inline-hidden",
            "navigation-not-searchable",
            "cs1-hidden-error",
            "mw-ext-cite-error",
            "Z3988",
            "taxobox-edit-taxonomy",
            "switcher-label",
            "mw-kartographer-maplink",
            "infobox-hiddenrow",
        ],
    ) {
        return true;
    }

    false
}

pub(crate) fn is_infobox_table(el: ElementRef<'_>) -> bool {
    has_any_class(el, &["infobox", "infobox_v3"])
        && !has_any_class(
            el,
            &[
                "navbox",
                "navbox-inner",
                "navbox-subgroup",
                "sidebar",
                "subinfobox",
            ],
        )
}

pub(crate) fn is_layout_or_nav_table(el: ElementRef<'_>) -> bool {
    if matches!(
        el.value().attr("role"),
        Some("presentation" | "navigation" | "figure")
    ) {
        return true;
    }
    has_any_class(
        el,
        &[
            "navbox",
            "navbox-inner",
            "navbox-subgroup",
            "navbox-columns-table",
            "vertical-navbox",
            "cisb-table",
            "sidebar",
            "sidebar-collapse",
            "sidebar-nomobile",
            "subinfobox",
            "clade",
            "authority-control",
            "portalbox",
            "portal-bar",
            "sistersitebox",
            "side-box",
            "metadata",
            "toc",
            "ambox",
            "tmbox",
            "ombox",
            "cmbox",
            "fmbox",
            "col-begin",
        ],
    )
}

/// Deterministically splits any single block (list, paragraph, infobox line, or table row)
/// whose estimated tokens exceed `tolerance_tokens` into pieces targeting `<= max_tokens`.
pub(crate) fn split_oversized_block(
    text: &str,
    max_tokens: usize,
    tolerance_tokens: usize,
) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let cap_tokens = max_tokens.max(16);
    if usize::from(estimate_tokens(trimmed)) <= tolerance_tokens.max(cap_tokens) {
        return vec![trimmed.to_string()];
    }

    if trimmed.contains('\n') {
        let mut out = Vec::new();
        let mut cur = String::new();
        for raw_line in trimmed.split('\n') {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if usize::from(estimate_tokens(line)) > cap_tokens {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.extend(split_single_line_sentences(line, cap_tokens));
                continue;
            }
            let cand = if cur.is_empty() {
                line.to_string()
            } else {
                format!("{cur}\n{line}")
            };
            if usize::from(estimate_tokens(&cand)) <= cap_tokens {
                cur = cand;
            } else {
                out.push(std::mem::take(&mut cur));
                cur = line.to_string();
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        if !out.is_empty() {
            return out;
        }
    }

    split_single_line_sentences(trimmed, cap_tokens)
}

fn split_single_line_sentences(line: &str, max_tokens: usize) -> Vec<String> {
    if usize::from(estimate_tokens(line)) <= max_tokens {
        return vec![line.to_string()];
    }

    let mut sentences = Vec::new();
    let mut start = 0usize;
    let mut chars = line.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if matches!(ch, '.' | '?' | '!') {
            if let Some(&(next_idx, next_ch)) = chars.peek() {
                if next_ch.is_whitespace() {
                    let end = next_idx;
                    let part = line[start..end].trim();
                    if !part.is_empty() {
                        sentences.push(part);
                    }
                    start = end;
                } else {
                    let _ = idx;
                }
            }
        }
    }
    let tail = line[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail);
    }

    let mut out = Vec::new();
    let mut cur = String::new();
    for sent in sentences {
        if usize::from(estimate_tokens(sent)) > max_tokens {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.extend(split_sentence_words(sent, max_tokens));
            continue;
        }
        let cand = if cur.is_empty() {
            sent.to_string()
        } else {
            format!("{cur} {sent}")
        };
        if usize::from(estimate_tokens(&cand)) <= max_tokens {
            cur = cand;
        } else {
            out.push(std::mem::take(&mut cur));
            cur = sent.to_string();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn split_sentence_words(sentence: &str, max_tokens: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for word in sentence.split_whitespace() {
        if usize::from(estimate_tokens(word)) > max_tokens {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.extend(split_long_token(word, max_tokens));
            continue;
        }
        let cand = if cur.is_empty() {
            word.to_string()
        } else {
            format!("{cur} {word}")
        };
        if usize::from(estimate_tokens(&cand)) <= max_tokens {
            cur = cand;
        } else {
            out.push(std::mem::take(&mut cur));
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn split_long_token(word: &str, max_tokens: usize) -> Vec<String> {
    let max_chars = (max_tokens.saturating_mul(3)).max(16);
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut count = 0usize;
    for (idx, ch) in word.char_indices() {
        if count >= max_chars {
            out.push(word[start..idx].to_string());
            start = idx;
            count = 0;
        }
        let _ = ch;
        count += 1;
    }
    if start < word.len() {
        out.push(word[start..].to_string());
    }
    out
}

fn push_split_block(lines: &mut Vec<String>, raw: &str) {
    lines.extend(split_oversized_block(
        raw,
        MAX_CHUNK_TOKENS,
        MAX_SINGLE_BLOCK_TOLERANCE_TOKENS,
    ));
}

pub(crate) fn extract_infobox_section(
    article_title: &str,
    table: ElementRef<'_>,
) -> Option<ParsedSection> {
    static CAP_SEL: OnceLock<Selector> = OnceLock::new();
    static TR_SEL: OnceLock<Selector> = OnceLock::new();

    let mut lines = Vec::new();
    let mut infobox_title = String::new();
    let is_biota = has_class(table, "biota");

    if let Some(cap_sel) = cached_selector(&CAP_SEL, "caption.infobox-title") {
        if let Some(cap) = table.select(cap_sel).next() {
            let text = clean_cell_text(cap);
            if !text.is_empty() {
                infobox_title = text;
            }
        }
    }

    let tr_sel = cached_selector(&TR_SEL, "tr")?;
    for tr in table.select(tr_sel) {
        if should_skip_element(tr) {
            continue;
        }
        if let Some(parent_tbl) = nearest_ancestor_table(tr) {
            if parent_tbl.id() != table.id() && !has_class(parent_tbl, "infobox-subbox") {
                continue;
            }
        }
        let cells: Vec<ElementRef<'_>> = tr
            .children()
            .filter_map(ElementRef::wrap)
            .filter(|c| matches!(c.value().name(), "th" | "td") && !should_skip_element(*c))
            .collect();

        if cells.is_empty() {
            continue;
        }

        if cells.len() == 1 {
            let cell = cells[0];
            if has_any_class(cell, &["infobox-image", "infobox-caption"]) {
                continue;
            }
            let text = clean_cell_text(cell);
            if text.is_empty() {
                continue;
            }
            if infobox_title.is_empty() && has_class(cell, "infobox-above") {
                infobox_title = text;
            } else if has_class(cell, "infobox-header") {
                push_split_block(&mut lines, &format!("[{text}]"));
            } else if has_any_class(cell, &["infobox-subheader", "infobox-full-data"]) {
                push_split_block(&mut lines, &text);
            }
            continue;
        }

        if cells.len() >= 2 {
            let first_is_th = cells[0].value().name() == "th";
            let raw_key = clean_cell_text(cells[0]);
            if !first_is_th && !is_biota && !raw_key.ends_with(':') {
                continue;
            }
            let key = raw_key.trim_end_matches(':').trim();
            let value = cells[1..]
                .iter()
                .map(|c| clean_cell_text(*c))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("; ");
            if !key.is_empty() && !value.is_empty() {
                push_split_block(&mut lines, &format!("{key}: {value}"));
            }
        }
    }

    if lines.is_empty() {
        return None;
    }

    let section_title = if infobox_title.is_empty() {
        "Infobox".to_string()
    } else {
        format!("Infobox: {infobox_title}")
    };
    let anchor = table
        .value()
        .attr("id")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut breadcrumbs = Vec::new();
    if !article_title.trim().is_empty() {
        breadcrumbs.push(article_title.trim().to_string());
    }
    breadcrumbs.push(section_title.clone());

    Some(ParsedSection {
        kind: ChunkKind::Infobox,
        section_title,
        anchor,
        breadcrumbs,
        paragraphs: lines,
    })
}

fn extract_data_table_section(
    table: ElementRef<'_>,
    parent_section_title: &str,
    parent_anchor: Option<String>,
    breadcrumbs: Vec<String>,
) -> Option<ParsedSection> {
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

    let mut lines = Vec::new();
    if let Some(cap_sel) = cached_selector(&CAP_SEL, "caption") {
        if let Some(cap) = table.select(cap_sel).next() {
            let cap_text = clean_cell_text(cap);
            if !cap_text.is_empty() {
                push_split_block(&mut lines, &cap_text);
            }
        }
    }

    for tr in direct_rows {
        let cells: Vec<String> = tr
            .children()
            .filter_map(ElementRef::wrap)
            .filter(|c| matches!(c.value().name(), "th" | "td"))
            .map(clean_cell_text)
            .filter(|s| !s.is_empty())
            .collect();
        if !cells.is_empty() {
            push_split_block(&mut lines, &cells.join(" | "));
        }
    }

    if lines.is_empty() {
        return None;
    }

    let anchor = table
        .value()
        .attr("id")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or(parent_anchor);

    let section_title = format!("{parent_section_title} (Table)");
    Some(ParsedSection {
        kind: ChunkKind::Table,
        section_title,
        anchor,
        breadcrumbs,
        paragraphs: lines,
    })
}

pub(crate) fn nearest_ancestor_table(el: ElementRef<'_>) -> Option<ElementRef<'_>> {
    let mut cur = el.parent();
    while let Some(node) = cur {
        if let Some(parent_el) = ElementRef::wrap(node) {
            if parent_el.value().name() == "table" {
                return Some(parent_el);
            }
        }
        cur = node.parent();
    }
    None
}

fn extract_list_text(el: ElementRef<'_>) -> String {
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

fn extract_dl_text(el: ElementRef<'_>) -> String {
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

pub(crate) fn clean_element_text(el: ElementRef<'_>) -> String {
    let mut buf = String::new();
    collect_text_recursive(el, &mut buf, " ");
    normalize_whitespace(&buf)
}

pub(crate) fn clean_cell_text(el: ElementRef<'_>) -> String {
    let mut buf = String::new();
    collect_text_recursive(el, &mut buf, ", ");
    normalize_whitespace(&buf)
}

fn collect_text_recursive(el: ElementRef<'_>, out: &mut String, br_sep: &str) {
    if should_skip_element(el) {
        return;
    }
    let tag = el.value().name();
    if tag == "br" {
        if !out.ends_with(br_sep) && !out.is_empty() {
            out.push_str(br_sep);
        }
        return;
    }
    let needs_sep = matches!(tag, "div" | "p" | "li" | "tr" | "dt" | "dd");
    if needs_sep && !out.is_empty() && !out.ends_with(char::is_whitespace) {
        out.push(' ');
    }
    for child in el.children() {
        match child.value() {
            Node::Text(t) => {
                out.push_str(t.as_ref());
            }
            Node::Element(_) => {
                if let Some(child_el) = ElementRef::wrap(child) {
                    collect_text_recursive(child_el, out, br_sep);
                }
            }
            _ => {}
        }
    }
    if needs_sep && !out.is_empty() && !out.ends_with(char::is_whitespace) {
        out.push(' ');
    }
}

pub(crate) fn normalize_whitespace(raw: &str) -> String {
    let cleaned = raw.replace(['\u{feff}', '\u{200b}'], "");
    let mut out = String::with_capacity(cleaned.len());
    for word in cleaned.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    // Clean dangling commas produced by empty <br>-separated segments in infobox cells.
    out.replace(" , ", ", ")
        .trim()
        .trim_end_matches(',')
        .trim()
        .to_string()
}
