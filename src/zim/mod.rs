//! ZIM archive reader, memory-mapped file access, and LRU cluster cache.

use std::path::Path;

use bytes::Bytes;

use crate::error::{Result, ZimtoniteError};

/// Archive-level metadata parsed from ZIM `M/` namespace entries and header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZimMetadata {
    /// Archive UUID string.
    pub uuid: String,
    /// Human-readable ZIM title.
    pub title: String,
    /// ISO language code(s).
    pub language: String,
    /// Archive description.
    pub description: String,
    /// Snapshot date string (`YYYY-MM-DD` or `YYYY-MM`).
    pub snapshot_date: String,
    /// Total number of content/article entries.
    pub article_count: u64,
    /// Optional main page URL path inside the archive.
    pub main_page_url: Option<String>,
}

/// Resolved ZIM directory entry and optional payload bytes.
#[derive(Debug, Clone)]
pub struct ZimEntry {
    /// 0-based entry index inside the ZIM directory.
    pub entry_idx: u32,
    /// Entry URL/path within the ZIM archive.
    pub url: String,
    /// Entry title.
    pub title: String,
    /// Resolved MIME type (e.g., `text/html`, `image/png`).
    pub mime_type: String,
    /// ZIM namespace byte (e.g., `b'C'`, `b'A'`, `b'M'`).
    pub namespace: u8,
    /// Redirect target entry index if this entry is a ZIM redirect.
    pub redirect_target: Option<u32>,
    /// Decompressed entry payload bytes (empty for redirects).
    pub data: Bytes,
}

/// Handle to an opened memory-mapped ZIM archive.
#[derive(Debug)]
pub struct ZimArchive {
    _private: (),
}

impl ZimArchive {
    /// Opens a `.zim` archive from disk with memory mapping and an LRU cluster cache.
    pub fn open(path: &Path) -> Result<Self> {
        let _ = path;
        Err(ZimtoniteError::Zim(
            "ZimArchive::open not yet implemented".to_string(),
        ))
    }

    /// Returns parsed archive-level metadata.
    pub fn metadata(&self) -> Result<&ZimMetadata> {
        Err(ZimtoniteError::Zim(
            "ZimArchive::metadata not yet implemented".to_string(),
        ))
    }

    /// Looks up an entry by ZIM URL path (for `/content/{book}/{path}`).
    pub fn get_entry_by_url(&self, path: &str) -> Result<Option<ZimEntry>> {
        let _ = path;
        Err(ZimtoniteError::Zim(
            "ZimArchive::get_entry_by_url not yet implemented".to_string(),
        ))
    }

    /// Reads an entry by its 0-based directory index (for chunk re-extraction).
    pub fn get_entry_by_idx(&self, entry_idx: u32) -> Result<Option<ZimEntry>> {
        let _ = entry_idx;
        Err(ZimtoniteError::Zim(
            "ZimArchive::get_entry_by_idx not yet implemented".to_string(),
        ))
    }
}
