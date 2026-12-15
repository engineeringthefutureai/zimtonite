//! Deterministic HTML section chunker and pointer re-extraction.

pub mod html;
pub mod markdown;

use std::collections::{BTreeSet, HashMap};

use xxhash_rust::xxh64::xxh64;

use crate::error::{Result, ZimtoniteError};
use crate::types::{ChunkKind, ChunkPointer, ExtractedChunk};
use crate::zim::{DirEntryLocation, ZimArchive};

pub use html::{
    estimate_tokens, extract_meta_refresh_target, is_disambiguation_page, is_non_article_namespace,
    is_redirect_stub, MAX_CHUNK_TOKENS, MAX_SINGLE_BLOCK_TOLERANCE_TOKENS, MAX_TABLE_ROWS,
    MIN_SECTION_TOKENS,
};
pub use markdown::{
    sanitize_article_markdown, sanitize_sections_for_chunks, truncate_markdown_to_tokens,
    ChunkMarkdownSection, SanitizedArticle, SanitizedSection, MAX_MARKDOWN_TABLE_ROWS,
};

/// Computes the deterministic 64-bit XXH64 hash of normalized chunk text.
///
/// Used both during Stage 2 indexing and golden re-extraction verification.
pub fn hash_chunk_text(text: &str) -> u64 {
    xxh64(text.as_bytes(), 0)
}

/// Derives a deterministic, machine-independent 32-bit salt from `zim_uuid`
/// so exported chunk IDs stay identical across SQLite instances.
pub fn book_salt_from_zim_uuid(zim_uuid: &str) -> u32 {
    let h = xxh64(zim_uuid.as_bytes(), 0);
    let folded = (h ^ (h >> 32)) as u32;
    if folded == 0 {
        1
    } else {
        folded
    }
}

/// Derives a stable 64-bit `chunk_id` from a chunk's structural coordinates.
pub fn derive_chunk_id(
    book_id: u32,
    entry_idx: u32,
    section_ord: u16,
    para_start: u16,
    para_end: u16,
    kind: ChunkKind,
) -> u64 {
    let kind_byte: u8 = match kind {
        ChunkKind::Lead => 0,
        ChunkKind::Section => 1,
        ChunkKind::Infobox => 2,
        ChunkKind::Table => 3,
    };
    let mut buf = [0u8; 15];
    buf[0..4].copy_from_slice(&book_id.to_le_bytes());
    buf[4..8].copy_from_slice(&entry_idx.to_le_bytes());
    buf[8..10].copy_from_slice(&section_ord.to_le_bytes());
    buf[10..12].copy_from_slice(&para_start.to_le_bytes());
    buf[12..14].copy_from_slice(&para_end.to_le_bytes());
    buf[14] = kind_byte;
    xxh64(&buf, 0)
}

/// Walks ZIM directory entries (without decompressing clusters) to map each
/// resolved target `entry_idx` to its sorted, deduplicated redirect title aliases.
pub fn collect_title_aliases(archive: &ZimArchive) -> Result<HashMap<u32, Vec<String>>> {
    let total = archive.entry_count();
    let mut target_sets: HashMap<u32, BTreeSet<String>> = HashMap::new();

    for idx in 0..total {
        let Some(dir) = archive.get_dir_entry(idx)? else {
            continue;
        };
        if dir.namespace != b'C' && dir.namespace != b'A' {
            continue;
        }
        if !dir.is_redirect() {
            continue;
        }

        let alias = if !dir.title.trim().is_empty() {
            dir.title.trim().to_string()
        } else {
            dir.url.replace('_', " ")
        };
        if alias.is_empty() {
            continue;
        }

        if let Some(target_idx) = resolve_redirect_idx(archive, idx)? {
            target_sets.entry(target_idx).or_default().insert(alias);
        }
    }

    Ok(target_sets
        .into_iter()
        .map(|(k, set)| (k, set.into_iter().collect()))
        .collect())
}

fn resolve_redirect_idx(archive: &ZimArchive, start_idx: u32) -> Result<Option<u32>> {
    let mut current = start_idx;
    for _ in 0..16 {
        let Some(dir) = archive.get_dir_entry(current)? else {
            return Ok(None);
        };
        match dir.location {
            DirEntryLocation::Redirect { target_idx } => current = target_idx,
            DirEntryLocation::Blob { .. } => return Ok(Some(current)),
            DirEntryLocation::Empty => return Ok(None),
        }
    }
    Ok(None)
}

/// Deterministically parses article HTML using a portable salt derived from `zim_uuid`.
pub fn chunk_article_for_zim(
    zim_uuid: &str,
    entry_idx: u32,
    title: &str,
    html: &str,
) -> Result<Vec<ExtractedChunk>> {
    chunk_article(book_salt_from_zim_uuid(zim_uuid), entry_idx, title, html)
}

/// Deterministically parses article HTML into section/lead/infobox/table chunks.
pub fn chunk_article(
    book_id: u32,
    entry_idx: u32,
    title: &str,
    html: &str,
) -> Result<Vec<ExtractedChunk>> {
    if is_non_article_namespace("", title) {
        return Ok(Vec::new());
    }
    let sections = html::parse_and_merge_sections(title, html);
    let mut chunks = Vec::new();
    let article_title = title.trim().to_string();

    for (ord_idx, section) in sections.into_iter().enumerate() {
        let section_ord = u16::try_from(ord_idx).map_err(|_| {
            ZimtoniteError::Chunker(format!("section count exceeds u16::MAX in '{title}'"))
        })?;
        let sep = section.separator();
        let para_count = section.paragraphs.len();
        let mut start = 0usize;

        while start < para_count {
            let mut end = start + 1;
            let mut running_chars = section.paragraphs[start].chars().count();
            let mut running_words = section.paragraphs[start].split_whitespace().count();
            let sep_len = sep.len();

            while end < para_count {
                let next_chars = section.paragraphs[end].chars().count();
                let next_words = section.paragraphs[end].split_whitespace().count();
                let cand_chars = running_chars + sep_len + next_chars;
                let cand_words = running_words + next_words;
                let cand_tokens = (cand_words.saturating_mul(4))
                    .div_ceil(3)
                    .max(cand_chars.div_ceil(4))
                    .min(usize::from(u16::MAX));
                if cand_tokens <= MAX_CHUNK_TOKENS {
                    running_chars = cand_chars;
                    running_words = cand_words;
                    end += 1;
                } else {
                    break;
                }
            }

            let text = section.paragraphs[start..end].join(sep);
            let tokens = estimate_tokens(&text);
            let text_hash = hash_chunk_text(&text);

            let para_start = u16::try_from(start).map_err(|_| {
                ZimtoniteError::Chunker(format!("paragraph index exceeds u16::MAX in '{title}'"))
            })?;
            let para_end = u16::try_from(end).map_err(|_| {
                ZimtoniteError::Chunker(format!("paragraph index exceeds u16::MAX in '{title}'"))
            })?;

            let chunk_id = derive_chunk_id(
                book_id,
                entry_idx,
                section_ord,
                para_start,
                para_end,
                section.kind,
            );

            chunks.push(ExtractedChunk {
                pointer: ChunkPointer {
                    chunk_id,
                    book_id,
                    entry_idx,
                    section_ord,
                    para_start,
                    para_end,
                    kind: section.kind,
                    tokens,
                    text_hash,
                },
                title: article_title.clone(),
                section_title: section.section_title.clone(),
                anchor: section.anchor.clone(),
                breadcrumbs: section.breadcrumbs.clone(),
                text,
            });

            if end >= para_count {
                break;
            }
            // Overlap by one paragraph when a chunk spans at least two paragraphs.
            start = if end - start > 1 { end - 1 } else { end };
        }
    }

    Ok(chunks)
}

/// Re-extracts a single chunk from article HTML using a stored [`ChunkPointer`]
/// and verifies its `text_hash`.
pub fn reextract_chunk(pointer: &ChunkPointer, title: &str, html: &str) -> Result<ExtractedChunk> {
    let sections = html::parse_and_merge_sections(title, html);
    reextract_from_sections(pointer, title, &sections)
}

/// Re-extracts a single chunk from already-parsed deterministic sections and
/// verifies its `text_hash`.
pub fn reextract_from_sections(
    pointer: &ChunkPointer,
    title: &str,
    sections: &[html::ParsedSection],
) -> Result<ExtractedChunk> {
    let section = sections
        .get(usize::from(pointer.section_ord))
        .ok_or_else(|| {
            ZimtoniteError::Chunker(format!(
                "section_ord {} out of range (parsed {} sections) for '{}'",
                pointer.section_ord,
                sections.len(),
                title
            ))
        })?;

    if section.kind != pointer.kind {
        return Err(ZimtoniteError::Chunker(format!(
            "chunk kind mismatch at section_ord {}: expected {}, got {}",
            pointer.section_ord, pointer.kind, section.kind
        )));
    }

    let p_start = usize::from(pointer.para_start);
    let p_end = usize::from(pointer.para_end);
    if p_start >= p_end || p_end > section.paragraphs.len() {
        return Err(ZimtoniteError::Chunker(format!(
            "paragraph range [{p_start}..{p_end}) out of bounds (section has {} paragraphs) for '{title}'",
            section.paragraphs.len()
        )));
    }

    let text = section.paragraphs[p_start..p_end].join(section.separator());
    let actual_hash = hash_chunk_text(&text);
    if actual_hash != pointer.text_hash {
        return Err(ZimtoniteError::Chunker(format!(
            "text_hash mismatch for '{title}' section_ord {} [{p_start}..{p_end}): expected {:#018x}, got {actual_hash:#018x}",
            pointer.section_ord, pointer.text_hash
        )));
    }

    Ok(ExtractedChunk {
        pointer: *pointer,
        title: title.trim().to_string(),
        section_title: section.section_title.clone(),
        anchor: section.anchor.clone(),
        breadcrumbs: section.breadcrumbs.clone(),
        text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn long_paragraph(seed: &str, words: usize) -> String {
        (0..words)
            .map(|i| format!("{seed}_{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn test_chunker_strips_noise_drops_boilerplate_and_splits_with_overlap() {
        let p1 = long_paragraph("lead", 60);
        let s1_p = long_paragraph("short", 20); // < 100 tokens, merges forward
        let s2_p1 = long_paragraph("alpha", 140);
        let s2_p2 = long_paragraph("beta", 140);
        let s2_p3 = long_paragraph("gamma", 140);

        let html = format!(
            r##"<!DOCTYPE html>
            <html><body><div class="mw-parser-output">
              <div role="note" class="hatnote">For other uses, see Foo (disambiguation).</div>
              <table class="infobox"><tbody>
                <tr><th colspan="2" class="infobox-above">Test Subject</th></tr>
                <tr><th scope="row">Founded</th><td>1999<sup class="reference"><a href="#cite_note-1">[1]</a></sup></td></tr>
                <tr><th scope="row">Location</th><td>Seattle<span style="display:none">hidden</span></td></tr>
              </tbody></table>
              <p>{p1}<sup class="mw-ref reference">[2]</sup></p>
              <h2 id="Brief_note"><span class="mw-editsection">[edit]</span>Brief note</h2>
              <p>{s1_p}</p>
              <h2 id="Main_history">Main history</h2>
              <p>{s2_p1}</p>
              <p>{s2_p2}</p>
              <p>{s2_p3}</p>
              <h3 id="Small_data">Small data</h3>
              <table class="wikitable">
                <tr><th>Year</th><th>Count</th></tr>
                <tr><td>2020</td><td>10</td></tr>
                <tr><td>2021</td><td>20</td></tr>
              </table>
              <h2 id="References">References</h2>
              <p>Should be dropped completely.</p>
              <h2 id="External_links">External links</h2>
              <ul><li>Should also be dropped.</li></ul>
            </div></body></html>"##
        );

        let chunks = chunk_article(1, 42, "Test Subject", &html).unwrap();
        assert!(!chunks.is_empty());

        // Verify infobox extraction.
        let infobox = chunks
            .iter()
            .find(|c| c.pointer.kind == ChunkKind::Infobox)
            .expect("missing infobox chunk");
        assert!(infobox.text.contains("Founded: 1999"));
        assert!(infobox.text.contains("Location: Seattle"));
        assert!(!infobox.text.contains("hidden"));
        assert!(!infobox.text.contains("[1]"));

        // Verify Lead chunk ("Introduction") strips hatnote and citation markers.
        let lead = chunks
            .iter()
            .find(|c| c.pointer.kind == ChunkKind::Lead)
            .expect("missing lead chunk");
        assert_eq!(lead.section_title, "Introduction");
        assert!(!lead.text.contains("For other uses"));
        assert!(!lead.text.contains("[2]"));

        // Verify boilerplate sections were dropped.
        for c in &chunks {
            assert_ne!(c.section_title, "References");
            assert_ne!(c.section_title, "External links");
            assert!(!c.text.contains("Should be dropped"));
            assert!(!c.text.contains("Should also be dropped"));
        }

        // Verify short section merged into "Main history" and split with 1-paragraph overlap.
        let main_chunks: Vec<&ExtractedChunk> = chunks
            .iter()
            .filter(|c| c.pointer.kind == ChunkKind::Section && c.section_title == "Main history")
            .collect();
        assert!(
            main_chunks.len() >= 2,
            "expected Main history to split into >= 2 chunks, got {}",
            main_chunks.len()
        );
        assert!(main_chunks[0].text.contains("short_0"));
        assert_eq!(main_chunks[0].anchor.as_deref(), Some("Main_history"));
        assert_eq!(
            main_chunks[0].breadcrumbs,
            vec!["Test Subject", "Main history"]
        );
        // Check 1-paragraph overlap between adjacent split windows.
        assert_eq!(
            main_chunks[1].pointer.para_start + 1,
            main_chunks[0].pointer.para_end
        );

        // Verify small table (<= 20 rows) was flattened.
        let table = chunks
            .iter()
            .find(|c| c.pointer.kind == ChunkKind::Table)
            .expect("missing table chunk");
        assert!(table.text.contains("Year | Count"));
        assert!(table.text.contains("2020 | 10"));

        // Verify every single chunk re-extracts identically and verifies text_hash.
        for chunk in &chunks {
            let re = reextract_chunk(&chunk.pointer, "Test Subject", &html).unwrap();
            assert_eq!(re.text, chunk.text);
            assert_eq!(re.pointer.text_hash, chunk.pointer.text_hash);
            assert_eq!(re.section_title, chunk.section_title);
            assert_eq!(re.breadcrumbs, chunk.breadcrumbs);
        }

        // Verify hash mismatch detection.
        let mut tampered = chunks[0].pointer;
        tampered.text_hash ^= 0xffff;
        assert!(reextract_chunk(&tampered, "Test Subject", &html).is_err());
    }

    #[test]
    fn test_skips_large_tables_disambiguation_and_redirect_stubs() {
        let mut rows = String::new();
        for i in 0..25 {
            rows.push_str(&format!("<tr><td>Row {i}</td><td>Val {i}</td></tr>"));
        }
        let html = format!(
            "<div class=\"mw-parser-output\"><p>Intro text.</p><table class=\"wikitable\">{rows}</table></div>"
        );
        let chunks = chunk_article(1, 1, "Big Table", &html).unwrap();
        assert!(!chunks.iter().any(|c| c.pointer.kind == ChunkKind::Table));

        let disambig_html = r#"<div class="mw-parser-output"><p><b>Mercury</b> may refer to:</p><ul><li>Mercury (planet)</li></ul></div>"#;
        assert!(chunk_article(1, 2, "Mercury", disambig_html)
            .unwrap()
            .is_empty());
        assert!(
            chunk_article(1, 3, "Mercury (disambiguation)", "<p>Anything</p>")
                .unwrap()
                .is_empty()
        );

        let redirect_html = r#"<html><head><meta http-equiv="refresh" content="0;URL='./Elvis_Presley'"></head></html>"#;
        assert!(is_redirect_stub(redirect_html));
        assert_eq!(
            extract_meta_refresh_target(redirect_html).as_deref(),
            Some("./Elvis_Presley")
        );
        assert!(chunk_article(1, 4, "Elvis", redirect_html)
            .unwrap()
            .is_empty());
    }

    fn locate_real_test_zim() -> Option<PathBuf> {
        if let Ok(env_path) = std::env::var("ZIMTONITE_TEST_ZIM") {
            let p = PathBuf::from(env_path);
            if p.exists() {
                return Some(p);
            }
        }
        let local = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("zims/wikipedia_en_100_full_2026-11.zim");
        if local.exists() {
            return Some(local);
        }
        let shared = PathBuf::from(
            "/home/kiryl/agy-workspace/zimtonite/zims/wikipedia_en_100_full_2026-11.zim",
        );
        if shared.exists() {
            return Some(shared);
        }
        None
    }

    #[test]
    fn test_golden_determinism_on_real_wikipedia_zim() {
        let Some(zim_path) = locate_real_test_zim() else {
            eprintln!("skipping golden chunker test: test ZIM not found");
            return;
        };

        let archive = ZimArchive::open(&zim_path).unwrap();

        // Collect redirect aliases across all 52,402 entries without cluster decompression.
        let aliases = collect_title_aliases(&archive).unwrap();
        let elvis = archive.get_entry_by_url("Elvis_Presley").unwrap().unwrap();
        let elvis_aliases = aliases
            .get(&elvis.entry_idx)
            .expect("Elvis_Presley should have redirect aliases");
        assert!(
            elvis_aliases
                .iter()
                .any(|a| a.contains("Hands Off") || a == "Elvis"),
            "unexpected Elvis aliases: {elvis_aliases:?}"
        );

        // Golden determinism across multiple real articles.
        for url in [
            "Elvis_Presley",
            "Michael_Jackson",
            "Animal",
            "List_of_presidents_of_the_United_States",
        ] {
            let entry = archive.get_entry_by_url(url).unwrap().unwrap();
            let html = std::str::from_utf8(&entry.data).unwrap();

            let pass1 = chunk_article(1, entry.entry_idx, &entry.title, html).unwrap();
            let pass2 = chunk_article(1, entry.entry_idx, &entry.title, html).unwrap();
            assert!(!pass1.is_empty(), "expected chunks for {url}");
            assert_eq!(pass1, pass2, "non-deterministic chunking on {url}");

            for (idx, chunk) in pass1.iter().enumerate() {
                assert!(
                    !chunk.text.contains("/* start https://"),
                    "TemplateStyles CSS leaked into chunk in {url}"
                );
                let check_reextract = url == "Animal"
                    || chunk.pointer.kind != ChunkKind::Section
                    || idx < 4
                    || idx + 2 >= pass1.len()
                    || idx % 20 == 0;
                if check_reextract {
                    let reextracted = reextract_chunk(&chunk.pointer, &entry.title, html).unwrap();
                    assert_eq!(reextracted, *chunk);
                }
            }
        }

        // Verify redirect stub in real ZIM is skipped cleanly.
        let stub = archive
            .get_entry_by_url("Leftwinger_(disambiguation)")
            .unwrap()
            .unwrap();
        let stub_html = std::str::from_utf8(&stub.data).unwrap();
        let stub_chunks = chunk_article(1, stub.entry_idx, &stub.title, stub_html).unwrap();
        assert!(stub_chunks.is_empty());
    }

    #[test]
    fn test_skips_category_and_utility_namespaces_but_keeps_portals_and_colon_titles() {
        for (url, title) in [
            ("C/Category:100_(number)", "Category:100 (number)"),
            ("A/category:Physics", ""),
            ("/Special:Search", "Special:Search"),
            ("C/index", "Main Page"),
            ("C/_assets_/mathml_doc", ""),
            ("Wikipedia:About", "Wikipedia:About"),
            ("Project:Sandbox", "Project:Sandbox"),
            ("Help:Contents", "Help:Contents"),
            ("Template:Infobox", "Template:Infobox"),
            ("File:Example.png", "File:Example.png"),
            ("Image:Photo.jpg", "Image:Photo.jpg"),
            ("Media:Clip.ogg", "Media:Clip.ogg"),
            ("MediaWiki:Common.css", "MediaWiki:Common.css"),
            ("Module:Citation", "Module:Citation"),
            ("Draft:Article", "Draft:Article"),
            ("TimedText:Sample.srt", "TimedText:Sample.srt"),
            ("Topic:123", "Topic:123"),
            ("User:Example", "User:Example"),
            ("Talk:Airship", "Talk:Airship"),
            ("Gadget:NavPopups", "Gadget:NavPopups"),
            ("Gadget_definition:NavPopups", "Gadget definition:NavPopups"),
            ("Category_talk:Biology", "Category talk:Biology"),
            ("Portal_talk:History", "Portal talk:History"),
        ] {
            assert!(
                is_non_article_namespace(url, title),
                "expected skip for url={url:?} title={title:?}"
            );
        }

        for (url, title) in [
            ("C/Portal:History", "Portal:History"),
            ("Portal:Science", "Portal:Science"),
            ("Star_Wars:_Episode_IV", "Star Wars: Episode IV"),
            ("2001:_A_Space_Odyssey", "2001: A Space Odyssey"),
            ("ISO_8601:2004", "ISO 8601:2004"),
            ("Airship", "Airship"),
        ] {
            assert!(
                !is_non_article_namespace(url, title),
                "expected keep for url={url:?} title={title:?}"
            );
        }

        let html = "<html><body><p>Some substantial body paragraph explaining a broad topic in detail with plenty of words.</p></body></html>";
        assert!(chunk_article(1, 10, "Category:100 (number)", html)
            .unwrap()
            .is_empty());
        assert!(!chunk_article(1, 11, "Portal:Science", html)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_excludes_footers_nav_chrome_galleries_and_keeps_biota_infobox_and_h5() {
        let lead_p = long_paragraph("leadbody", 55);
        let h5_p = long_paragraph("subtopic", 110);
        let html = format!(
            r##"<!DOCTYPE html>
            <html><body>
              <header class="mw-body-header vector-page-titlebar"><h1>Biota Sample</h1></header>
              <nav role="navigation"><a href="/home">Site Nav</a></nav>
              <aside role="complementary">Sidebar promo</aside>
              <div class="mw-parser-output">
                <table class="infobox biota">
                  <caption class="infobox-title">Gray Wolf</caption>
                  <tbody>
                    <tr><td class="infobox-subheader">Subheader: Canis lupus</td></tr>
                    <tr><td>Kingdom:</td><td>Animalia</td></tr>
                    <tr><td>Phylum:</td><td>Chordata</td></tr>
                    <tr><td colspan="2" class="infobox-full-data">Native to Eurasia and North America</td></tr>
                  </tbody>
                </table>
                <table class="sidebar" role="navigation"><tr><td>Sidebar chrome link</td></tr></table>
                <table class="clade"><tr><td>Cladogram noise</td></tr></table>
                <p>{lead_p}<span class="ext-phonos">ⓘ</span><span class="geo-nondefault">1.23; 4.56</span></p>
                <ul class="gallery mw-gallery-packed"><li>Gallery caption noise</li></ul>
                <div class="sistersitebox">Wikimedia Commons has media</div>
                <div class="portal-bar" role="navigation">Portal bar noise</div>
                <div class="authority-control" role="navigation">VIAF 12345</div>
                <h5>Detailed morphology</h5>
                <p>{h5_p}</p>
                <table class="wikitable"><tr><th>Trait</th><th>Value</th></tr><tr><td>Coat</td><td>Gray</td></tr></table>
                <h2 id="Explanatory_notes">Explanatory notes</h2>
                <p>Dropped explanatory note text.</p>
                <div class="printfooter">Retrieved from offline archive</div>
              </div>
              <footer class="zim-footer" role="contentinfo">CC BY-SA 4.0 footer text</footer>
            </body></html>"##
        );

        let chunks = chunk_article(1, 77, "Biota Sample", &html).unwrap();
        let combined: String = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        assert!(combined.contains("Kingdom: Animalia"));
        assert!(combined.contains("Phylum: Chordata"));
        assert!(combined.contains("Subheader: Canis lupus"));
        assert!(combined.contains("Native to Eurasia and North America"));
        assert!(combined.contains("subtopic_0"));
        assert!(combined.contains("Coat | Gray"));
        assert!(chunks
            .iter()
            .any(|c| c.section_title == "Detailed morphology"));
        assert!(chunks
            .iter()
            .any(|c| c.section_title == "Infobox: Gray Wolf"));

        for noise in [
            "Site Nav",
            "Sidebar promo",
            "Sidebar chrome link",
            "Cladogram noise",
            "Gallery caption noise",
            "Wikimedia Commons has media",
            "Portal bar noise",
            "VIAF 12345",
            "Dropped explanatory note text",
            "Retrieved from offline archive",
            "CC BY-SA 4.0 footer text",
            "ⓘ",
            "1.23; 4.56",
        ] {
            assert!(
                !combined.contains(noise),
                "noise leaked into chunks: {noise}"
            );
        }
    }

    #[test]
    fn chunk_article_for_zim_is_portable_across_instances() {
        let html =
            "<html><body><p>Alpha paragraph for deterministic portable hashing.</p></body></html>";
        let a1 = chunk_article_for_zim("zim-uuid-alpha", 42, "Alpha", html).unwrap();
        let a2 = chunk_article_for_zim("zim-uuid-alpha", 42, "Alpha", html).unwrap();
        let b1 = chunk_article_for_zim("zim-uuid-beta", 42, "Alpha", html).unwrap();

        assert_eq!(a1.len(), 1);
        assert_eq!(a1[0].pointer.chunk_id, a2[0].pointer.chunk_id);
        assert_ne!(a1[0].pointer.chunk_id, b1[0].pointer.chunk_id);
    }

    #[test]
    fn test_splits_oversized_lists_paragraphs_and_unbroken_tokens() {
        // 1. Within 10% tolerance (820 tokens vs 800/880), a single paragraph remains 1 chunk.
        let tol_p = vec!["ab"; 615].join(" ");
        let tol_chunks = chunk_article(1, 200, "Tolerance", &format!("<p>{tol_p}</p>")).unwrap();
        assert_eq!(tol_chunks.len(), 1);
        assert!(usize::from(tol_chunks[0].pointer.tokens) > MAX_CHUNK_TOKENS);
        assert!(usize::from(tol_chunks[0].pointer.tokens) <= MAX_SINGLE_BLOCK_TOLERANCE_TOKENS);

        // 2. Oversized <ul> list splits cleanly into <= 880-token chunks and re-extracts.
        let mut items = String::new();
        for i in 0..240 {
            items.push_str(&format!(
                "<li>Entry number {i} describing a detailed historical event with enough text to add bulk.</li>"
            ));
        }
        let list_html = format!("<html><body><ul>{items}</ul></body></html>");
        let list_chunks = chunk_article(1, 201, "Big List", &list_html).unwrap();
        assert!(list_chunks.len() >= 4, "got {} chunks", list_chunks.len());
        for c in &list_chunks {
            assert!(
                usize::from(c.pointer.tokens) <= MAX_SINGLE_BLOCK_TOLERANCE_TOKENS,
                "list chunk exceeded tolerance: {}",
                c.pointer.tokens
            );
            let re = reextract_chunk(&c.pointer, "Big List", &list_html).unwrap();
            assert_eq!(re, *c);
        }

        // 3. Oversized prose paragraph and unbroken 6000-char token split deterministically.
        let big_p = long_paragraph("proseword", 1500);
        let giant_token = "X".repeat(6000);
        let p_html = format!("<html><body><p>{big_p}</p><p>{giant_token}</p></body></html>");
        let p_chunks = chunk_article(1, 202, "Huge Prose", &p_html).unwrap();
        assert!(p_chunks.len() >= 4, "got {} chunks", p_chunks.len());
        for c in &p_chunks {
            assert!(
                usize::from(c.pointer.tokens) <= MAX_SINGLE_BLOCK_TOLERANCE_TOKENS,
                "prose chunk exceeded tolerance: {}",
                c.pointer.tokens
            );
            let re = reextract_chunk(&c.pointer, "Huge Prose", &p_html).unwrap();
            assert_eq!(re, *c);
        }
    }
}
