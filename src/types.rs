//! Shared domain types and contracts across all Zimtonite subsystems.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Result, ZimtoniteError};

/// Current deterministic chunker version.
///
/// Any change to HTML stripping, section splitting, infobox/table flattening,
/// or paragraph segmentation must increment this constant so stale indexes
/// are detected and rebuilt.
///
/// Version 2 derives portable `chunk_id` salts from the ZIM UUID instead of
/// instance-local SQLite `books.id`.
/// Version 3 splits oversized single paragraphs, lists, infobox lines, and table
/// rows exceeding `MAX_SINGLE_BLOCK_TOLERANCE_TOKENS`.
pub const CURRENT_CHUNKER_VERSION: u32 = 3;

/// Default Reciprocal Rank Fusion smoothing constant (`k = 60`).
pub const RRF_K: f32 = 60.0;

/// Structural kind of an extracted ZIM chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkKind {
    /// Article lead / introduction before the first section heading.
    Lead,
    /// Body section under an `h2`, `h3`, or `h4` heading.
    Section,
    /// Flattened `key: value` representation of an article infobox.
    Infobox,
    /// Flattened small table (20 rows or fewer in v1).
    Table,
}

impl ChunkKind {
    /// Canonical lowercase string representation used in SQLite and Tantivy.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lead => "lead",
            Self::Section => "section",
            Self::Infobox => "infobox",
            Self::Table => "table",
        }
    }
}

impl fmt::Display for ChunkKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ChunkKind {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lead" => Ok(Self::Lead),
            "section" => Ok(Self::Section),
            "infobox" => Ok(Self::Infobox),
            "table" => Ok(Self::Table),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown chunk kind: {other}"
            ))),
        }
    }
}

/// Pointer-only metadata stored in Tantivy and keyed in usearch.
///
/// No article or chunk text is ever persisted in Tantivy, usearch, or SQLite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkPointer {
    /// Unique 64-bit chunk key shared between Tantivy and usearch.
    pub chunk_id: u64,
    /// Library catalog book identifier.
    pub book_id: u32,
    /// Entry index inside the ZIM archive.
    pub entry_idx: u32,
    /// Zero-based section ordinal within the article.
    pub section_ord: u16,
    /// Inclusive starting paragraph index within the section.
    pub para_start: u16,
    /// Exclusive ending paragraph index within the section.
    pub para_end: u16,
    /// Structural chunk category.
    pub kind: ChunkKind,
    /// Estimated or measured token count of the chunk.
    pub tokens: u16,
    /// Deterministic XXH64 hash of the normalized chunk text.
    pub text_hash: u64,
}

/// Extracted chunk including transient text and display metadata.
///
/// Used ONLY during indexing Stage 2 temporary spooling and query-time
/// re-extraction from the ZIM archive. Never persisted in Tantivy, usearch,
/// or SQLite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedChunk {
    /// Structural pointer identifying this chunk inside the ZIM archive.
    pub pointer: ChunkPointer,
    /// Article title.
    pub title: String,
    /// Section heading title (e.g. `"Introduction"` for lead chunks).
    pub section_title: String,
    /// HTML fragment anchor ID for deep-linking into the article.
    pub anchor: Option<String>,
    /// Heading hierarchy breadcrumbs from article title to section.
    pub breadcrumbs: Vec<String>,
    /// Normalized plain-text payload used for BM25 indexing, embedding, or snippet display.
    pub text: String,
}

/// Indexing state of a ZIM book in the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexStatus {
    /// Book has not been indexed yet.
    None,
    /// Stage 2 completed; keyword (BM25 + title) search is live.
    Keyword,
    /// Stage 5 completed; full hybrid (dense + BM25 + title) search is live.
    Semantic,
    /// Chunker version, ZIM UUID, or provider mismatch requires reindexing.
    Stale,
}

impl IndexStatus {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Keyword => "keyword",
            Self::Semantic => "semantic",
            Self::Stale => "stale",
        }
    }
}

impl fmt::Display for IndexStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for IndexStatus {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "keyword" => Ok(Self::Keyword),
            "semantic" => Ok(Self::Semantic),
            "stale" => Ok(Self::Stale),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown index status: {other}"
            ))),
        }
    }
}

/// Catalog metadata for a ZIM archive stored in SQLite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookRecord {
    /// Internal catalog integer ID (used as `book_id` in [`ChunkPointer`]).
    pub id: u32,
    /// URL-safe unique slug (e.g., `"wikipedia_en_top"`).
    pub slug: String,
    /// Filename relative to `zims_dir`.
    pub filename: String,
    /// Human-readable title from ZIM metadata.
    pub title: String,
    /// ISO language code(s) from ZIM metadata.
    pub language: String,
    /// Description from ZIM metadata.
    pub description: String,
    /// Snapshot date string (YYYY-MM-DD or YYYY-MM) from ZIM metadata.
    pub snapshot_date: String,
    /// Total article entries in the ZIM archive.
    pub article_count: u64,
    /// ZIM file size in bytes on disk.
    pub size_bytes: u64,
    /// ZIM archive UUID string.
    pub uuid: String,
    /// Current search readiness status.
    pub index_status: IndexStatus,
    /// Whether embedded ZIM `<script>` execution is permitted (default `false`).
    pub allow_scripts: bool,
    /// Chunker version used to build the active index, if indexed.
    pub chunker_version: Option<u32>,
    /// Embedding provider ID bound to the active semantic index, if any.
    pub provider_id: Option<String>,
    /// Catalog creation timestamp.
    pub created_at: DateTime<Utc>,
    /// Last catalog update timestamp.
    pub updated_at: DateTime<Utc>,
}

/// External HTTP embedding adapter kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderAdapter {
    /// Any server exposing OpenAI-compatible `/v1/embeddings` (llama.cpp, vLLM, TEI, Ollama, etc.).
    OpenAiCompatible,
    /// Google Gemini Embedding API (e.g. `gemini-embedding-2-preview` / `gemini-embedding-001`).
    Gemini,
}

impl ProviderAdapter {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "openai_compatible",
            Self::Gemini => "gemini",
        }
    }
}

impl fmt::Display for ProviderAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProviderAdapter {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai_compatible" | "openai-compatible" | "openai" => Ok(Self::OpenAiCompatible),
            "gemini" => Ok(Self::Gemini),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown provider adapter: {other}"
            ))),
        }
    }
}

/// Configured external embedding provider.
///
/// Custom `Debug` implementation redacts `api_key` so credentials never appear in logs.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderConfig {
    /// Unique provider identifier (slug/UUID).
    pub id: String,
    /// Display name shown in the Admin UI.
    pub name: String,
    /// Wire protocol adapter.
    pub adapter: ProviderAdapter,
    /// Base URL for the online search embedding API.
    pub base_url: String,
    /// Optional separate base URLs for Stage 3 batch indexing jobs.
    ///
    /// When empty, batch indexing reuses `base_url`. When populated, indexing distributes
    /// batches concurrently across all reachable endpoints and waits/probes if unavailable.
    #[serde(default)]
    pub batch_urls: Vec<String>,
    /// Model identifier sent to the embedding server.
    pub model: String,
    /// Output vector dimensionality stored in usearch (e.g., 256 or 768).
    pub dimensions: u32,
    /// Optional API key / bearer token (redacted in logs and UI responses).
    pub api_key: Option<String>,
    /// True if this provider sends chunk text to a remote cloud API.
    pub is_cloud: bool,
    /// Optional prompt prefix prepended to search queries.
    pub query_prefix: Option<String>,
    /// Optional prompt prefix prepended to indexed document chunks.
    pub doc_prefix: Option<String>,
    /// Estimated USD cost per 1,000,000 input tokens (for cloud budget guards).
    pub cost_per_million_tokens: Option<f64>,
}

impl ProviderConfig {
    /// Returns trimmed, non-empty, deduplicated dedicated batch URLs preserving order.
    pub fn normalized_batch_urls(&self) -> Vec<String> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for raw in &self.batch_urls {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                out.push(trimmed.to_string());
            }
        }
        out
    }

    /// Returns true if one or more dedicated batch embedding URLs are configured.
    pub fn has_dedicated_batch_urls(&self) -> bool {
        !self.normalized_batch_urls().is_empty()
    }

    /// Returns the batch embedding endpoints for Stage 3 indexing: dedicated `batch_urls`
    /// if configured, otherwise falling back to `[base_url]`.
    pub fn effective_batch_urls(&self) -> Vec<String> {
        let dedicated = self.normalized_batch_urls();
        if !dedicated.is_empty() {
            return dedicated;
        }
        let primary = self.base_url.trim();
        if primary.is_empty() {
            Vec::new()
        } else {
            vec![primary.to_string()]
        }
    }

    /// Clones this configuration pointing at a specific endpoint `base_url`.
    pub fn with_base_url(&self, base_url: impl Into<String>) -> Self {
        let mut cloned = self.clone();
        cloned.base_url = base_url.into();
        cloned
    }
}

impl fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderConfig")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("adapter", &self.adapter)
            .field("base_url", &self.base_url)
            .field("batch_urls", &self.batch_urls)
            .field("model", &self.model)
            .field("dimensions", &self.dimensions)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("is_cloud", &self.is_cloud)
            .field("query_prefix", &self.query_prefix)
            .field("doc_prefix", &self.doc_prefix)
            .field("cost_per_million_tokens", &self.cost_per_million_tokens)
            .finish()
    }
}

/// Scalar quantization format used in the usearch HNSW vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorQuantization {
    /// 32-bit IEEE float.
    F32,
    /// 16-bit half precision float.
    F16,
    /// 8-bit signed integer quantization.
    I8,
}

impl VectorQuantization {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::I8 => "i8",
        }
    }
}

impl fmt::Display for VectorQuantization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VectorQuantization {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "i8" | "int8" => Ok(Self::I8),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown vector quantization: {other}"
            ))),
        }
    }
}

/// Vector normalization applied prior to indexing and query lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationKind {
    /// Unit L2 normalization.
    L2,
    /// No normalization applied.
    None,
}

impl fmt::Display for NormalizationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::L2 => f.write_str("l2"),
            Self::None => f.write_str("none"),
        }
    }
}

/// Manifest persisted alongside `indexes/<book>/` enforcing one model per index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexManifest {
    /// Book catalog ID.
    pub book_id: u32,
    /// Book URL slug.
    pub book_slug: String,
    /// ZIM archive UUID verified against the active `.zim` file.
    pub zim_uuid: String,
    /// Deterministic chunker version used to produce the indexed chunks.
    pub chunker_version: u32,
    /// Embedding adapter bound to this index.
    pub adapter: ProviderAdapter,
    /// Exact embedding model ID bound to this index.
    pub model_id: String,
    /// Vector dimensions stored in usearch.
    pub dimensions: u32,
    /// Scalar quantization stored in usearch.
    pub quantization: VectorQuantization,
    /// Vector normalization strategy.
    pub normalization: NormalizationKind,
    /// Prompt format/prefix applied to query embeddings.
    pub query_prompt_format: String,
    /// Prompt format/prefix applied to document chunk embeddings.
    pub doc_prompt_format: String,
    /// Total chunks indexed in Tantivy/usearch.
    pub chunk_count: u64,
    /// Calibrated RRF/score threshold below which `search` returns empty results.
    pub not_found_threshold: f32,
    /// Timestamp when this manifest was activated.
    pub created_at: DateTime<Utc>,
}

/// Pipeline execution mode for an indexing job.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobMode {
    /// End-to-end 5-stage indexing (Scan -> Keyword -> Embed -> Vector -> Activate).
    #[default]
    Full,
    /// Build and activate only the Tantivy BM25 + title keyword index (skips embedding spool).
    KeywordOnly,
    /// Embed ZIM articles directly and build/activate the usearch HNSW vector index + manifest.
    SemanticOnly,
}

impl JobMode {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::KeywordOnly => "keyword",
            Self::SemanticOnly => "semantic",
        }
    }

    /// Returns `true` if two job modes write conflicting staging/output targets on the same book.
    pub const fn overlaps(self, other: Self) -> bool {
        matches!((self, other), (Self::Full, _) | (_, Self::Full))
            || matches!(
                (self, other),
                (Self::KeywordOnly, Self::KeywordOnly) | (Self::SemanticOnly, Self::SemanticOnly)
            )
    }
}

impl fmt::Display for JobMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobMode {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" | "all" => Ok(Self::Full),
            "keyword" | "keyword_only" | "bm25" => Ok(Self::KeywordOnly),
            "semantic" | "semantic_only" | "embed" | "vector" => Ok(Self::SemanticOnly),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown job mode: {other}"
            ))),
        }
    }
}

/// Five durable stages of an indexing job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStage {
    /// Stage 1: Scan ZIM entries and estimate chunks, tokens, disk, and cost.
    Scan,
    /// Stage 2: Extract chunks, build Tantivy BM25 index, write temporary spool.
    KeywordIndex,
    /// Stage 3: Send spooled chunks in batches to the external embedding server.
    Embed,
    /// Stage 4: Build the usearch HNSW vector index from computed embeddings.
    VectorIndex,
    /// Stage 5: Verify sample queries and manifest, activate atomically, delete spool.
    VerifyActivate,
}

impl JobStage {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scan => "scan",
            Self::KeywordIndex => "keyword_index",
            Self::Embed => "embed",
            Self::VectorIndex => "vector_index",
            Self::VerifyActivate => "verify_activate",
        }
    }

    /// 1-based stage index (`1..=5`) for UI steppers and progress reporting.
    pub const fn stage_number(self) -> u8 {
        match self {
            Self::Scan => 1,
            Self::KeywordIndex => 2,
            Self::Embed => 3,
            Self::VectorIndex => 4,
            Self::VerifyActivate => 5,
        }
    }
}

impl fmt::Display for JobStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobStage {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scan" => Ok(Self::Scan),
            "keyword_index" => Ok(Self::KeywordIndex),
            "embed" => Ok(Self::Embed),
            "vector_index" => Ok(Self::VectorIndex),
            "verify_activate" => Ok(Self::VerifyActivate),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown job stage: {other}"
            ))),
        }
    }
}

/// Lifecycle state of an indexing job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    /// Waiting in the job queue.
    Queued,
    /// Actively executing.
    Running,
    /// Paused by user or automatically paused due to embedding backpressure/errors.
    Paused,
    /// Finished successfully.
    Completed,
    /// Terminated with an unrecoverable error.
    Failed,
    /// Cancelled by an administrator.
    Cancelled,
}

impl JobStatus {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl fmt::Display for JobStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobStatus {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "paused" => Ok(Self::Paused),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown job status: {other}"
            ))),
        }
    }
}

/// Durable indexing job record persisted in SQLite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    /// Unique job UUID.
    pub id: Uuid,
    /// Target book catalog ID.
    pub book_id: u32,
    /// Target book slug.
    pub book_slug: String,
    /// Execution scope (`full`, `keyword`, or `semantic`).
    #[serde(default)]
    pub mode: JobMode,
    /// Provider ID used for embedding, if semantic indexing is requested.
    pub provider_id: Option<String>,
    /// Current pipeline stage.
    pub stage: JobStage,
    /// Current lifecycle status.
    pub status: JobStatus,
    /// Completed units in the current stage.
    pub items_done: u64,
    /// Total estimated/known units in the current stage.
    pub items_total: u64,
    /// Total tokens processed so far.
    pub tokens_processed: u64,
    /// Estimated total USD spend (computed during Scan).
    pub estimated_cost_usd: f64,
    /// Cumulative USD spend incurred so far.
    pub spend_usd: f64,
    /// Count of errors encountered.
    pub error_count: u64,
    /// Count of retries performed.
    pub retry_count: u64,
    /// Most recent error message, if any.
    pub last_error: Option<String>,
    /// JSON-serialized resume checkpoint for interrupted builds.
    pub checkpoint: Option<String>,
    /// Job creation timestamp.
    pub created_at: DateTime<Utc>,
    /// Last checkpoint/update timestamp.
    pub updated_at: DateTime<Utc>,
    /// Completion timestamp, if finished.
    pub completed_at: Option<DateTime<Utc>>,
}

/// Live progress event broadcast over SSE to the Admin UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobProgressEvent {
    /// Target job UUID.
    pub job_id: Uuid,
    /// Target book catalog ID.
    pub book_id: u32,
    /// Target book slug.
    pub book_slug: String,
    /// Execution scope (`full`, `keyword`, or `semantic`).
    #[serde(default)]
    pub mode: JobMode,
    /// Active pipeline stage.
    pub stage: JobStage,
    /// Current job status.
    pub status: JobStatus,
    /// Completed items in the active stage.
    pub items_done: u64,
    /// Total items in the active stage.
    pub items_total: u64,
    /// Moving-average throughput in items/sec.
    pub rate_per_sec: f64,
    /// Estimated remaining seconds for the active stage.
    pub eta_seconds: Option<u64>,
    /// Total tokens embedded or indexed so far.
    pub tokens_processed: u64,
    /// Spend accrued so far in USD.
    pub spend_usd: f64,
    /// Cumulative error count.
    pub error_count: u64,
    /// Cumulative retry count.
    pub retry_count: u64,
    /// HTML articles processed so far.
    #[serde(default)]
    pub articles_processed: u64,
    /// Total HTML articles discovered in Stage 1.
    #[serde(default)]
    pub total_html_articles: u64,
    /// Non-empty content articles indexed so far.
    #[serde(default)]
    pub indexed_articles: u64,
    /// Total chunks spooled or embedded so far.
    #[serde(default)]
    pub chunks_processed: u64,
    /// Total estimated tokens from Stage 1 scan.
    #[serde(default)]
    pub tokens_estimated: u64,
    /// Job wall-clock seconds elapsed since creation.
    #[serde(default)]
    pub elapsed_secs: u64,
    /// Unit suffix for `rate_per_sec` (e.g. `"articles/s"`).
    #[serde(default)]
    pub rate_unit: String,
    /// Optional human-readable status or warning message.
    pub message: Option<String>,
    /// Event timestamp.
    pub timestamp: DateTime<Utc>,
}

/// Retrieval mode requested or actually executed for a query.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    /// Fuse dense vector, BM25 keyword, and title legs via RRF (`k = 60`).
    #[default]
    Hybrid,
    /// Dense vector retrieval only (plus optional title boost if configured).
    Semantic,
    /// BM25 keyword + title retrieval only (works when embedding server is offline).
    Keyword,
}

impl SearchMode {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Semantic => "semantic",
            Self::Keyword => "keyword",
        }
    }
}

impl fmt::Display for SearchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SearchMode {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "semantic" => Ok(Self::Semantic),
            "keyword" => Ok(Self::Keyword),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown search mode: {other}"
            ))),
        }
    }
}

/// Input parameters for executing a search across one book or the whole library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchQuery {
    /// User or MCP query text.
    pub query: String,
    /// Optional book slug filter (`None` searches across all indexed books).
    pub book: Option<String>,
    /// Requested retrieval mode.
    #[serde(default)]
    pub mode: SearchMode,
    /// Maximum number of chunks to return (typically default 8, max 20 for MCP).
    #[serde(default = "default_search_k")]
    pub k: usize,
}

const fn default_search_k() -> usize {
    8
}

/// Single retrieved passage re-extracted from a ZIM archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Shared Tantivy/usearch chunk identifier.
    pub chunk_id: u64,
    /// Catalog book ID.
    pub book_id: u32,
    /// Catalog book slug.
    pub book_slug: String,
    /// Article title.
    pub title: String,
    /// Section heading title.
    pub section: String,
    /// Heading hierarchy breadcrumbs.
    pub breadcrumb: Vec<String>,
    /// Re-extracted passage snippet (never stored in the index).
    pub snippet: String,
    /// Relative `/content/{book}/{path}#anchor` link.
    pub url: String,
    /// Fused Reciprocal Rank Fusion score.
    pub rrf_score: f32,
    /// 1-based rank from the dense vector leg, if present.
    pub dense_rank: Option<usize>,
    /// 1-based rank from the Tantivy BM25 leg, if present.
    pub bm25_rank: Option<usize>,
    /// Whether the exact/redirect title leg matched this article.
    pub title_matched: bool,
    /// Raw cosine/similarity score from usearch, if present.
    pub dense_score: Option<f32>,
}

/// Response returned by the search core, JSON API, Web UI, and MCP adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    /// Ranked list of hits (empty when best score is below `not_found_threshold`).
    pub hits: Vec<SearchHit>,
    /// Actual mode executed (may differ from requested mode on embedding fallback).
    pub mode_used: SearchMode,
    /// Explanation if search degraded (e.g., `"embedding server unreachable"`).
    pub fallback_reason: Option<String>,
    /// End-to-end query latency in milliseconds.
    pub elapsed_ms: u64,
}

/// Single benchmark question in the 220-question section-level evaluation suite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalQuestion {
    /// Question identifier.
    pub id: String,
    /// Question text.
    pub question: String,
    /// True if phrased without article title/body keywords.
    pub is_paraphrased: bool,
    /// True if this is one of the 20 unanswerable questions for threshold tuning.
    pub is_unanswerable: bool,
    /// Expected article title (for answerable questions).
    pub gold_title: Option<String>,
    /// Expected section heading (for answerable questions).
    pub gold_section: Option<String>,
    /// Optional target book slug.
    pub book_slug: Option<String>,
}

/// Aggregated benchmark metrics produced by `zimtonite eval`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Retrieval mode evaluated.
    pub mode: SearchMode,
    /// Total questions evaluated.
    pub total_questions: usize,
    /// Number of answerable questions in the suite.
    pub answerable_questions: usize,
    /// Number of unanswerable questions in the suite.
    pub unanswerable_questions: usize,
    /// Section-level Recall@5 across answerable questions.
    pub recall_at_5: f64,
    /// Section-level Recall@20 across answerable questions.
    pub recall_at_20: f64,
    /// Section-level MRR@10 across answerable questions.
    pub mrr_at_10: f64,
    /// Recall@5 on the paraphrased question subset.
    pub paraphrased_recall_at_5: f64,
    /// Recall@5 on the keyword question subset.
    pub keyword_recall_at_5: f64,
    /// Fraction of unanswerable questions that erroneously returned non-empty hits.
    pub false_positive_rate: f64,
    /// Median query latency in milliseconds.
    pub p50_latency_ms: f64,
    /// 95th percentile query latency in milliseconds.
    pub p95_latency_ms: f64,
    /// Mean ZIM re-extraction time per result in milliseconds.
    pub avg_reextract_ms: f64,
}
