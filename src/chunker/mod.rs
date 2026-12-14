//! Deterministic HTML section chunker and pointer re-extraction.

use xxhash_rust::xxh64::xxh64;

use crate::error::{Result, ZimtoniteError};
use crate::types::{ChunkPointer, ExtractedChunk};

/// Computes the deterministic 64-bit XXH64 hash of normalized chunk text.
///
/// Used both during Stage 2 indexing and golden re-extraction verification.
pub fn hash_chunk_text(text: &str) -> u64 {
    xxh64(text.as_bytes(), 0)
}

/// Deterministically parses article HTML into section/lead/infobox/table chunks.
pub fn chunk_article(
    book_id: u32,
    entry_idx: u32,
    title: &str,
    html: &str,
) -> Result<Vec<ExtractedChunk>> {
    let _ = (book_id, entry_idx, title, html);
    Err(ZimtoniteError::Chunker(
        "chunk_article not yet implemented".to_string(),
    ))
}

/// Re-extracts a single chunk from article HTML using a stored [`ChunkPointer`]
/// and verifies its `text_hash`.
pub fn reextract_chunk(pointer: &ChunkPointer, title: &str, html: &str) -> Result<ExtractedChunk> {
    let _ = (pointer, title, html);
    Err(ZimtoniteError::Chunker(
        "reextract_chunk not yet implemented".to_string(),
    ))
}
