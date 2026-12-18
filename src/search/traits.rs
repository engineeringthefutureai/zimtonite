//! Narrow catalog and re-extraction traits for hybrid search.

use std::sync::Arc;

use async_trait::async_trait;

use crate::embed::EmbeddingClient;
use crate::error::Result;
use crate::index::{TantivyBookIndex, VectorBookIndex};
use crate::types::{BookRecord, ChunkPointer, IndexManifest};

/// Re-extracted passage metadata and text returned on demand for top-k hits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReextractedPassage {
    /// Article title.
    pub title: String,
    /// Section heading title.
    pub section: String,
    /// Heading hierarchy breadcrumbs.
    pub breadcrumb: Vec<String>,
    /// Concise snippet shown in UI/API/MCP responses.
    pub snippet: String,
    /// Relative `/content/{book}/{path}#anchor` link.
    pub url: String,
    /// Full re-extracted chunk text (used by admin debug inspection).
    pub raw_text: String,
}

/// Callback interface that re-extracts chunk text and metadata from a ZIM archive on demand.
#[async_trait]
pub trait ChunkReextractor: Send + Sync {
    /// Re-extracts the passage identified by `pointer` from `book`'s ZIM archive.
    async fn reextract(
        &self,
        book: &BookRecord,
        pointer: &ChunkPointer,
    ) -> Result<ReextractedPassage>;

    /// Returns the namespaced ZIM path (e.g. `C/Portal:Science/Selected_article`) of
    /// `entry_idx` without decompressing content, or `None` when unknown.
    async fn entry_path(&self, _book: &BookRecord, _entry_idx: u32) -> Result<Option<String>> {
        Ok(None)
    }
}

/// Live per-book search resources held by the search engine.
pub struct SearchBookHandle {
    /// Catalog book metadata.
    pub book: BookRecord,
    /// Read-only Tantivy BM25 + exact title index.
    pub tantivy: Arc<TantivyBookIndex>,
    /// Optional memory-mapped usearch HNSW vector index (present when semantic is live).
    pub vectors: Option<Arc<VectorBookIndex>>,
    /// Optional index manifest bound to `vectors`.
    pub manifest: Option<IndexManifest>,
    /// Optional embedding client matching `manifest`.
    pub embedder: Option<Arc<dyn EmbeddingClient>>,
}

/// Catalog provider resolving searchable books and their open index handles.
#[async_trait]
pub trait SearchCatalog: Send + Sync {
    /// Returns active searchable books (filtered to `book_slug` when `Some`).
    async fn resolve_books(&self, book_slug: Option<&str>) -> Result<Vec<SearchBookHandle>>;
}
