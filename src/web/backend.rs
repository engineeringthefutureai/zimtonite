//! Backend service trait contracts for the Web UI, `/content/` server, API, and Admin.
//!
//! Defining these traits against [`crate::types`] and [`crate::zim::ZimEntry`] decouples
//! HTTP routing, Maud rendering, and security middleware from concrete storage/search
//! implementations wired in Wave 3.

use async_trait::async_trait;
use bytes::Bytes;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use uuid::Uuid;

use crate::embed::{CostBreakdown, ProviderTestResult};
use crate::error::{Result, ZimtoniteError};
use crate::index::{BundleParts, ImportBundleReport, JobCheckpoint};
use crate::mcp::{McpArticleResult, McpBackend, McpReadFormat, McpReadResult};
use crate::types::{
    BookRecord, ExtractedChunk, JobMode, JobProgressEvent, JobRecord, ProviderConfig, SearchHit,
    SearchMode, SearchQuery, SearchResponse,
};
use crate::zim::ZimEntry;

/// Resolved ZIM entry returned by [`ContentBackend::get_entry`].
#[derive(Debug, Clone)]
pub struct ContentEntry {
    /// Entry metadata and decompressed bytes.
    pub entry: ZimEntry,
    /// Target URL path within the book when `entry.redirect_target` is `Some`.
    pub redirect_url: Option<String>,
}

/// Summary link for the reader home "Recently read" strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentArticle {
    /// Article title.
    pub title: String,
    /// Book slug.
    pub book_slug: String,
    /// Book display title.
    pub book_title: String,
    /// Relative `/content/{book}/{path}` URL.
    pub url: String,
}

/// Optional infobox summary shown in the search results right rail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArticleInfobox {
    /// Subject title.
    pub title: String,
    /// Short lead summary.
    pub summary: Option<String>,
    /// Relative `/content/{book}/{path}` link to the full article.
    pub url: String,
    /// Fact key-value pairs extracted from the article infobox.
    pub rows: Vec<(String, String)>,
}

/// Metadata for an MCP bearer API token stored in SQLite (plaintext secret is never persisted).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTokenRecord {
    /// Token record UUID/ID.
    pub id: String,
    /// Human-readable label (e.g. "Claude Desktop").
    pub name: String,
    /// Safe display prefix (e.g. `zt_a1b2...`).
    pub prefix: String,
    /// Creation timestamp.
    pub created_at: DateTime<Utc>,
    /// Most recent usage timestamp, if any.
    pub last_used_at: Option<DateTime<Utc>>,
}

/// Summary returned after deleting a book and its indexes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteBookReport {
    /// Deleted book slug.
    pub slug: String,
    /// Total bytes reclaimed across ZIM, index files, and spool.
    pub bytes_reclaimed: u64,
}

/// Summary returned after rescanning `zims_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RescanReport {
    /// Newly discovered books added to the catalog.
    pub added: Vec<String>,
    /// Existing books updated or marked stale.
    pub updated: Vec<String>,
}

/// Entry from the Kiwix OPDS online catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpdsEntry {
    /// Catalog title.
    pub title: String,
    /// Language code or name.
    pub language: String,
    /// Snapshot date (`YYYY-MM`).
    pub snapshot_date: String,
    /// Archive size in bytes.
    pub size_bytes: u64,
    /// Download URL for the `.zim` file.
    pub download_url: String,
}

/// Side-by-side keyword vs hybrid search comparison for `/admin/debug`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugSearchComparison {
    /// Keyword-only retrieval response.
    pub keyword: SearchResponse,
    /// Hybrid retrieval response.
    pub hybrid: SearchResponse,
    /// Re-extracted chunk previews keyed by `chunk_id`.
    pub chunks: Vec<ExtractedChunk>,
}

/// Per-book disk consumption breakdown for `/admin/system`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookDiskUsage {
    /// Book URL slug.
    pub slug: String,
    /// Book title.
    pub title: String,
    /// ZIM file size in bytes.
    pub zim_bytes: u64,
    /// Tantivy + usearch index size in bytes.
    pub index_bytes: u64,
    /// Temporary spool bytes, if an indexing build is active.
    pub spool_bytes: u64,
}

/// Provider health entry for `/admin/system`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderHealthSummary {
    /// Provider ID.
    pub id: String,
    /// Provider display name.
    pub name: String,
    /// Model ID.
    pub model: String,
    /// Whether the provider was reachable on last check.
    pub healthy: bool,
    /// Last measured round-trip latency in milliseconds, if checked.
    pub latency_ms: Option<u64>,
    /// Optional status note.
    pub message: Option<String>,
}

/// System health and resource usage snapshot for `/admin/system`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    /// Crate version string.
    pub version: String,
    /// Process resident set size in bytes, if measurable.
    pub memory_rss_bytes: Option<u64>,
    /// Per-book disk breakdown.
    pub disk_usage: Vec<BookDiskUsage>,
    /// Embedding provider health checks.
    pub providers: Vec<ProviderHealthSummary>,
}

/// Backend operations needed to serve `/content/{book}/{path}` and `/random/{book}`.
#[async_trait]
pub trait ContentBackend: Send + Sync {
    /// Looks up a single book by URL slug.
    async fn get_book(&self, slug: &str) -> Result<Option<BookRecord>>;

    /// Returns the ZIM archive's main page URL path, if configured.
    async fn main_page_url(&self, slug: &str) -> Result<Option<String>>;

    /// Picks a random article URL path inside the given book.
    async fn random_article_url(&self, slug: &str) -> Result<Option<String>>;

    /// Looks up an entry by path inside the book's ZIM archive.
    async fn get_entry(&self, slug: &str, path: &str) -> Result<Option<ContentEntry>>;
}

/// Backend operations needed for Reader Home (`/`) and Search (`/search`).
#[async_trait]
pub trait LibraryBackend: Send + Sync {
    /// Lists all books in the library catalog.
    async fn list_books(&self) -> Result<Vec<BookRecord>>;

    /// Looks up a single book by URL slug.
    async fn get_book(&self, slug: &str) -> Result<Option<BookRecord>>;

    /// Executes a hybrid, semantic, or keyword search across one or all books.
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse>;

    /// Returns recently read articles, if tracked.
    async fn recent_articles(&self, _limit: usize) -> Result<Vec<RecentArticle>> {
        Ok(Vec::new())
    }

    /// Returns an optional infobox card for the top search match.
    async fn top_infobox(&self, _hit: &SearchHit) -> Result<Option<ArticleInfobox>> {
        Ok(None)
    }
}

/// Result of probing a single dedicated batch embedding endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchEndpointProbe {
    /// Endpoint base URL that was tested.
    pub url: String,
    /// Whether the probe succeeded.
    pub ok: bool,
    /// Probe round-trip latency in milliseconds when available.
    pub latency_ms: Option<u64>,
    /// Reported embedding dimensions when available.
    pub dimensions: Option<u32>,
    /// Error message when `ok` is `false`.
    pub error: Option<String>,
}

/// Combined connectivity report for a provider's online and batch endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderTestReport {
    /// Primary `base_url` used for online semantic and hybrid search.
    pub online_url: String,
    /// Connectivity test result for the primary online URL.
    pub online: std::result::Result<ProviderTestResult, String>,
    /// Probe results for any configured `batch_urls`.
    pub batch_endpoints: Vec<BatchEndpointProbe>,
}

/// Enriched job telemetry snapshot returned by `/api/jobs/{id}` and SSE fallbacks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobTelemetrySnapshot {
    /// Underlying durable job record.
    #[serde(flatten)]
    pub job: JobRecord,
    /// HTML articles processed so far.
    pub articles_processed: u64,
    /// Total HTML articles discovered during Scan.
    pub total_html_articles: u64,
    /// Non-empty content articles indexed so far.
    pub indexed_articles: u64,
    /// Total chunks processed/spooled/embedded so far.
    pub chunks_processed: u64,
    /// Estimated total tokens from Stage 1 Scan.
    pub tokens_estimated: u64,
    /// Elapsed wall-clock seconds since job creation.
    pub elapsed_secs: u64,
    /// Completion percentage in the active stage (`0.0..=100.0`).
    pub percent: f64,
    /// Unit suffix for throughput rate display.
    pub rate_unit: String,
    /// Transparent token and OpenRouter equivalent cost breakdown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostBreakdown>,
}

impl JobTelemetrySnapshot {
    /// Builds a [`JobTelemetrySnapshot`] by decoding structured counters from `job.checkpoint`.
    pub fn from_job(job: JobRecord) -> Self {
        let ckpt: JobCheckpoint = job
            .checkpoint
            .as_deref()
            .and_then(|raw| serde_json::from_str(raw).ok())
            .unwrap_or_default();

        let chunks_processed = match job.stage {
            crate::types::JobStage::KeywordIndex => ckpt.chunks_spooled,
            crate::types::JobStage::Embed => ckpt.chunks_embedded,
            crate::types::JobStage::VectorIndex | crate::types::JobStage::VerifyActivate => {
                ckpt.chunks_embedded.max(ckpt.chunks_spooled)
            }
            crate::types::JobStage::Scan => 0,
        };
        let end_ts = job.completed_at.unwrap_or_else(Utc::now);
        let elapsed_secs =
            u64::try_from((end_ts - job.created_at).num_seconds().max(0)).unwrap_or(0);
        let percent = if job.items_total == 0 {
            0.0
        } else {
            ((job.items_done as f64 / job.items_total as f64) * 100.0).clamp(0.0, 100.0)
        };
        let rate_unit = match job.stage {
            crate::types::JobStage::Scan => "entries/s",
            crate::types::JobStage::KeywordIndex => "articles/s",
            crate::types::JobStage::Embed if job.mode == JobMode::SemanticOnly => "chunks/s",
            crate::types::JobStage::Embed => "chunks/s",
            crate::types::JobStage::VectorIndex => "vectors/s",
            crate::types::JobStage::VerifyActivate => "steps/s",
        }
        .to_string();

        Self {
            articles_processed: ckpt.articles_processed,
            total_html_articles: ckpt.total_html_articles,
            indexed_articles: ckpt.indexed_articles,
            chunks_processed,
            tokens_estimated: ckpt.tokens_estimated,
            elapsed_secs,
            percent,
            rate_unit,
            cost: None,
            job,
        }
    }
}

/// Backend operations needed for Admin UI, auth persistence, jobs SSE, and `/api/*`.
#[async_trait]
pub trait AdminBackend: Send + Sync {
    // --- Auth & Settings ---

    /// Reads the stored admin Argon2 password hash from SQLite, if configured.
    async fn get_admin_password_hash(&self) -> Result<Option<String>>;

    /// Persists the admin Argon2 password hash in SQLite.
    async fn set_admin_password_hash(&self, hash: &str) -> Result<()>;

    /// Returns whether reader routes require admin authentication.
    async fn reader_require_auth(&self) -> Result<bool>;

    /// Updates the `reader_require_auth` setting.
    async fn set_reader_require_auth(&self, required: bool) -> Result<()>;

    /// Returns the configured job notification webhook URL, if any.
    async fn webhook_url(&self) -> Result<Option<String>>;

    /// Updates or clears the notification webhook URL.
    async fn set_webhook_url(&self, url: Option<&str>) -> Result<()>;

    // --- MCP API Tokens ---

    /// Lists non-secret metadata for created MCP API tokens.
    async fn list_mcp_tokens(&self) -> Result<Vec<McpTokenRecord>>;

    /// Stores a newly created hashed MCP token record.
    async fn create_mcp_token(
        &self,
        name: &str,
        token_hash: &str,
        prefix: &str,
    ) -> Result<McpTokenRecord>;

    /// Revokes an MCP token by ID. Returns `true` if a token was removed.
    async fn revoke_mcp_token(&self, id: &str) -> Result<bool>;

    /// Verifies a hashed MCP bearer token.
    async fn verify_mcp_token_hash(&self, token_hash: &str) -> Result<bool>;

    // --- Library & Books ---

    /// Sets `allow_scripts` on a book and returns the updated record.
    async fn set_allow_scripts(&self, slug: &str, allow: bool) -> Result<BookRecord>;

    /// Queues or starts an indexing (or reindexing) job for a book.
    async fn start_index_job(
        &self,
        slug: &str,
        provider_id: Option<&str>,
        reindex: bool,
    ) -> Result<JobRecord>;

    /// Queues or starts an indexing job with an explicit [`JobMode`].
    async fn start_index_job_with_mode(
        &self,
        slug: &str,
        provider_id: Option<&str>,
        mode: JobMode,
        reindex: bool,
    ) -> Result<JobRecord> {
        let _ = mode;
        self.start_index_job(slug, provider_id, reindex).await
    }

    /// Deletes a book, its indexes, and its job history, returning reclaimed bytes.
    async fn delete_book(&self, slug: &str) -> Result<DeleteBookReport>;

    /// Estimates disk space that would be reclaimed by deleting `slug`.
    async fn estimate_book_reclaim_bytes(&self, slug: &str) -> Result<u64>;

    /// Rescans `zims_dir` for new or updated `.zim` files.
    async fn rescan_zims(&self) -> Result<RescanReport>;

    /// Streams a portable `.tar.zst` index bundle for `slug` over an mpsc byte channel.
    async fn export_index_bundle_stream(
        &self,
        _slug: &str,
        _parts: BundleParts,
    ) -> Result<tokio::sync::mpsc::Receiver<std::result::Result<Bytes, std::io::Error>>> {
        Err(ZimtoniteError::Validation(
            "bundle export is not supported by this backend".to_string(),
        ))
    }

    /// Validates and imports a `.tar.zst` index bundle file for `slug`.
    async fn import_index_bundle_path(
        &self,
        _slug: &str,
        _bundle_path: &std::path::Path,
    ) -> Result<ImportBundleReport> {
        Err(ZimtoniteError::Validation(
            "bundle import is not supported by this backend".to_string(),
        ))
    }

    /// Validates an uploaded `.zim` already streamed to `upload_path`, moves it into
    /// `zims_dir` as `filename`, and registers it in the catalog.
    ///
    /// `upload_path` should live inside `zims_dir` so the move is a cheap rename.
    /// The file is consumed on success; on error the caller still owns it.
    async fn save_uploaded_zim(
        &self,
        filename: &str,
        upload_path: &std::path::Path,
    ) -> Result<BookRecord>;

    /// Queues an OPDS / URL download job for a `.zim` archive.
    async fn queue_opds_download(&self, url: &str, title: Option<&str>) -> Result<JobRecord>;

    /// Searches or lists entries from the Kiwix OPDS catalog.
    async fn opds_catalog(
        &self,
        _query: Option<&str>,
        _language: Option<&str>,
    ) -> Result<Vec<OpdsEntry>> {
        Ok(Vec::new())
    }

    // --- Jobs & SSE ---

    /// Lists all indexing/download jobs ordered newest first.
    async fn list_jobs(&self) -> Result<Vec<JobRecord>>;

    /// Looks up a job by UUID.
    async fn get_job(&self, id: Uuid) -> Result<Option<JobRecord>>;

    /// Pauses a running job.
    async fn pause_job(&self, id: Uuid) -> Result<JobRecord>;

    /// Resumes a paused job.
    async fn resume_job(&self, id: Uuid) -> Result<JobRecord>;

    /// Cancels a queued, running, or paused job.
    async fn cancel_job(&self, id: Uuid) -> Result<JobRecord>;

    /// Returns the plain-text job log for viewing or downloading.
    async fn get_job_log(&self, id: Uuid) -> Result<String>;

    /// Subscribes to live [`JobProgressEvent`] updates for SSE streaming.
    fn subscribe_job_events(&self, id: Uuid) -> broadcast::Receiver<JobProgressEvent>;

    /// Builds a token & OpenRouter equivalent cost breakdown for `job`.
    async fn job_cost_breakdown(&self, _job: &JobRecord) -> Option<CostBreakdown> {
        None
    }

    // --- Providers ---

    /// Lists configured embedding providers (callers must never display `api_key`).
    async fn list_providers(&self) -> Result<Vec<ProviderConfig>>;

    /// Creates or updates an embedding provider configuration.
    async fn save_provider(&self, provider: ProviderConfig) -> Result<ProviderConfig>;

    /// Deletes a provider by ID.
    async fn delete_provider(&self, id: &str) -> Result<bool>;

    /// Tests connectivity, model availability, dimensions, and latency for a provider.
    async fn test_provider(&self, provider: &ProviderConfig) -> Result<ProviderTestResult>;

    /// Tests connectivity for the primary online URL and any configured batch URLs.
    async fn test_provider_detailed(&self, provider: &ProviderConfig) -> ProviderTestReport {
        let online = self
            .test_provider(provider)
            .await
            .map_err(|err| err.to_string());
        ProviderTestReport {
            online_url: provider.base_url.clone(),
            online,
            batch_endpoints: Vec::new(),
        }
    }

    // --- Debug & System ---

    /// Runs keyword and hybrid search side-by-side and re-extracts top chunks.
    async fn debug_search(
        &self,
        query: &str,
        book: Option<&str>,
        k: usize,
    ) -> Result<DebugSearchComparison>;

    /// Returns disk, memory, provider health, and version telemetry.
    async fn system_info(&self) -> Result<SystemInfo>;
}

/// Composite supertrait for Wave 3 concrete backends implementing all web traits.
pub trait AppBackend: ContentBackend + LibraryBackend + AdminBackend + Send + Sync {}

impl<T> AppBackend for T where T: ContentBackend + LibraryBackend + AdminBackend + Send + Sync {}

/// Default placeholder backend used when no concrete storage/search services are wired yet.
#[derive(Debug)]
pub struct StubBackend {
    tx: broadcast::Sender<JobProgressEvent>,
}

impl Default for StubBackend {
    fn default() -> Self {
        let (tx, _) = broadcast::channel(16);
        Self { tx }
    }
}

#[async_trait]
impl ContentBackend for StubBackend {
    async fn get_book(&self, _slug: &str) -> Result<Option<BookRecord>> {
        Ok(None)
    }

    async fn main_page_url(&self, _slug: &str) -> Result<Option<String>> {
        Ok(None)
    }

    async fn random_article_url(&self, _slug: &str) -> Result<Option<String>> {
        Ok(None)
    }

    async fn get_entry(&self, _slug: &str, _path: &str) -> Result<Option<ContentEntry>> {
        Ok(None)
    }
}

#[async_trait]
impl LibraryBackend for StubBackend {
    async fn list_books(&self) -> Result<Vec<BookRecord>> {
        Ok(Vec::new())
    }

    async fn get_book(&self, _slug: &str) -> Result<Option<BookRecord>> {
        Ok(None)
    }

    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        Ok(SearchResponse {
            hits: Vec::new(),
            mode_used: query.mode,
            fallback_reason: (query.mode != SearchMode::Keyword)
                .then(|| "search backend not initialized".to_string()),
            elapsed_ms: 0,
        })
    }
}

#[async_trait]
impl AdminBackend for StubBackend {
    async fn get_admin_password_hash(&self) -> Result<Option<String>> {
        Ok(None)
    }

    async fn set_admin_password_hash(&self, _hash: &str) -> Result<()> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn reader_require_auth(&self) -> Result<bool> {
        Ok(false)
    }

    async fn set_reader_require_auth(&self, _required: bool) -> Result<()> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn webhook_url(&self) -> Result<Option<String>> {
        Ok(None)
    }

    async fn set_webhook_url(&self, _url: Option<&str>) -> Result<()> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn list_mcp_tokens(&self) -> Result<Vec<McpTokenRecord>> {
        Ok(Vec::new())
    }

    async fn create_mcp_token(
        &self,
        _name: &str,
        _token_hash: &str,
        _prefix: &str,
    ) -> Result<McpTokenRecord> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn revoke_mcp_token(&self, _id: &str) -> Result<bool> {
        Ok(false)
    }

    async fn verify_mcp_token_hash(&self, _token_hash: &str) -> Result<bool> {
        Ok(false)
    }

    async fn set_allow_scripts(&self, slug: &str, _allow: bool) -> Result<BookRecord> {
        Err(ZimtoniteError::NotFound(format!("book '{slug}'")))
    }

    async fn start_index_job(
        &self,
        slug: &str,
        _provider_id: Option<&str>,
        _reindex: bool,
    ) -> Result<JobRecord> {
        Err(ZimtoniteError::NotFound(format!("book '{slug}'")))
    }

    async fn delete_book(&self, slug: &str) -> Result<DeleteBookReport> {
        Err(ZimtoniteError::NotFound(format!("book '{slug}'")))
    }

    async fn estimate_book_reclaim_bytes(&self, slug: &str) -> Result<u64> {
        Err(ZimtoniteError::NotFound(format!("book '{slug}'")))
    }

    async fn rescan_zims(&self) -> Result<RescanReport> {
        Ok(RescanReport {
            added: Vec::new(),
            updated: Vec::new(),
        })
    }

    async fn save_uploaded_zim(
        &self,
        _filename: &str,
        _upload_path: &std::path::Path,
    ) -> Result<BookRecord> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn queue_opds_download(&self, _url: &str, _title: Option<&str>) -> Result<JobRecord> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn list_jobs(&self) -> Result<Vec<JobRecord>> {
        Ok(Vec::new())
    }

    async fn get_job(&self, _id: Uuid) -> Result<Option<JobRecord>> {
        Ok(None)
    }

    async fn pause_job(&self, id: Uuid) -> Result<JobRecord> {
        Err(ZimtoniteError::NotFound(format!("job '{id}'")))
    }

    async fn resume_job(&self, id: Uuid) -> Result<JobRecord> {
        Err(ZimtoniteError::NotFound(format!("job '{id}'")))
    }

    async fn cancel_job(&self, id: Uuid) -> Result<JobRecord> {
        Err(ZimtoniteError::NotFound(format!("job '{id}'")))
    }

    async fn get_job_log(&self, _id: Uuid) -> Result<String> {
        Ok(String::new())
    }

    fn subscribe_job_events(&self, _id: Uuid) -> broadcast::Receiver<JobProgressEvent> {
        self.tx.subscribe()
    }

    async fn list_providers(&self) -> Result<Vec<ProviderConfig>> {
        Ok(Vec::new())
    }

    async fn save_provider(&self, _provider: ProviderConfig) -> Result<ProviderConfig> {
        Err(ZimtoniteError::Internal(
            "storage backend not wired".to_string(),
        ))
    }

    async fn delete_provider(&self, _id: &str) -> Result<bool> {
        Ok(false)
    }

    async fn test_provider(&self, _provider: &ProviderConfig) -> Result<ProviderTestResult> {
        Err(ZimtoniteError::EmbeddingUnavailable(
            "provider client not wired".to_string(),
        ))
    }

    async fn debug_search(
        &self,
        _query: &str,
        _book: Option<&str>,
        _k: usize,
    ) -> Result<DebugSearchComparison> {
        Ok(DebugSearchComparison {
            keyword: SearchResponse {
                hits: Vec::new(),
                mode_used: SearchMode::Keyword,
                fallback_reason: None,
                elapsed_ms: 0,
            },
            hybrid: SearchResponse {
                hits: Vec::new(),
                mode_used: SearchMode::Keyword,
                fallback_reason: Some("search backend not initialized".to_string()),
                elapsed_ms: 0,
            },
            chunks: Vec::new(),
        })
    }

    async fn system_info(&self) -> Result<SystemInfo> {
        Ok(SystemInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
            memory_rss_bytes: read_proc_rss_bytes(),
            disk_usage: Vec::new(),
            providers: Vec::new(),
        })
    }
}

#[async_trait]
impl McpBackend for StubBackend {
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        LibraryBackend::search(self, query).await
    }

    async fn read_chunk(
        &self,
        _book_slug: Option<&str>,
        _chunk_id: u64,
        _max_tokens: usize,
        _neighbors: u8,
        _format: McpReadFormat,
    ) -> Result<Option<McpReadResult>> {
        Ok(None)
    }

    async fn read_article(
        &self,
        _book_slug: &str,
        _path: &str,
        _section: Option<&str>,
        _max_tokens: usize,
    ) -> Result<Option<McpArticleResult>> {
        Ok(None)
    }

    async fn list_sources(&self) -> Result<Vec<BookRecord>> {
        LibraryBackend::list_books(self).await
    }

    async fn verify_token_hash(&self, token_hash: &str) -> Result<bool> {
        AdminBackend::verify_mcp_token_hash(self, token_hash).await
    }
}

/// Reads current process RSS memory in bytes from `/proc/self/status` on Linux.
pub fn read_proc_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}
