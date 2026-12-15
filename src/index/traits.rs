//! Narrow storage and archive traits separating the indexing pipeline
//! from concrete ZIM, SQLite, and embedding client implementations.

use std::sync::Arc;

use async_trait::async_trait;
use uuid::Uuid;

use crate::embed::EmbeddingClient;
use crate::error::Result;
use crate::types::{BookRecord, ExtractedChunk, IndexStatus, JobMode, JobRecord, ProviderConfig};

/// Lightweight metadata for a single ZIM directory entry observed during Stage 1 scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceArticleMeta {
    /// 0-based entry index inside the ZIM directory.
    pub entry_idx: u32,
    /// Article or redirect title.
    pub title: String,
    /// True if this entry is an HTML article eligible for chunking.
    pub is_html_article: bool,
    /// Target entry index if this entry is a ZIM redirect.
    pub redirect_target: Option<u32>,
    /// Uncompressed/estimated HTML payload byte length.
    pub byte_len: usize,
}

/// Source archive interface consumed by Stage 1 (`Scan`) and Stage 2 (`KeywordIndex`).
pub trait ChunkSource: Send + Sync {
    /// Archive UUID string stored in `IndexManifest::zim_uuid`.
    fn zim_uuid(&self) -> &str;

    /// Total number of directory entries in the ZIM archive.
    fn entry_count(&self) -> u32;

    /// Returns lightweight scan metadata for `entry_idx` without full HTML chunking.
    fn entry_meta(&self, entry_idx: u32) -> Result<Option<SourceArticleMeta>>;

    /// Extracts deterministic chunks for an HTML article entry.
    fn extract_chunks(&self, book_id: u32, entry_idx: u32) -> Result<Vec<ExtractedChunk>>;
}

/// Catalog store interface for resolving books and publishing index readiness transitions.
pub trait BookStore: Send + Sync {
    /// Looks up a book by slug or filename.
    fn get_book(&self, slug_or_filename: &str) -> Result<Option<BookRecord>>;

    /// Updates a book's active search readiness status (`None` -> `Keyword` -> `Semantic`).
    fn update_book_index_state(
        &self,
        book_id: u32,
        status: IndexStatus,
        chunker_version: Option<u32>,
        provider_id: Option<&str>,
    ) -> Result<()>;

    /// Updates a book's reported content article count once indexed.
    fn update_book_article_count(&self, book_id: u32, article_count: u64) -> Result<()> {
        let _ = (book_id, article_count);
        Ok(())
    }
}

/// Durable job checkpoint and log persistence interface backed by SQLite.
pub trait JobStore: Send + Sync {
    /// Persists a newly created job record.
    fn create_job(&self, job: &JobRecord) -> Result<()>;

    /// Loads a job record by UUID.
    fn get_job(&self, job_id: Uuid) -> Result<Option<JobRecord>>;

    /// Finds the most recent interrupted/paused/queued/running job for `book_id` and `mode`, if any.
    fn find_resumable_job(&self, book_id: u32, mode: JobMode) -> Result<Option<JobRecord>>;

    /// Updates job stage, status, progress counters, spend, error counts, and checkpoint JSON.
    fn update_job(&self, job: &JobRecord) -> Result<()>;

    /// Appends a structured log line for `job_id`.
    fn append_job_log(&self, job_id: Uuid, level: &str, message: &str) -> Result<()>;
}

/// Lookup interface for configured embedding providers.
pub trait ProviderStore: Send + Sync {
    /// Fetches a provider configuration by ID.
    fn get_provider(&self, id: &str) -> Result<Option<ProviderConfig>>;
}

/// Async factory creating an [`EmbeddingClient`] from a [`ProviderConfig`].
#[async_trait]
pub trait EmbedderFactory: Send + Sync {
    /// Instantiates an HTTP embedding client for `config`.
    async fn create_client(&self, config: &ProviderConfig) -> Result<Arc<dyn EmbeddingClient>>;
}
