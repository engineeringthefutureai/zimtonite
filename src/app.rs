//! Concrete runtime wiring connecting SQLite, ZIM archives, chunker,
//! embedding providers, indexing jobs, hybrid search, Web UI, MCP, and eval.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use chrono::Utc;
use lru::LruCache;
use tokio::sync::{broadcast, Mutex, RwLock};
use uuid::Uuid;

use crate::chunker::{
    book_salt_from_zim_uuid, chunk_article, chunk_article_for_zim, estimate_tokens,
    extract_meta_refresh_target,
    html::{parse_and_merge_sections, ParsedSection},
    is_non_article_namespace, reextract_from_sections, sanitize_article_markdown,
    sanitize_sections_for_chunks, truncate_markdown_to_tokens,
};
use crate::config::Config;
use crate::db::{Database, McpTokenRecord as DbMcpTokenRecord, NewBook};
use crate::embed::{
    build_cost_breakdown, create_embed_client, validate_gemini_api_key, CostBreakdown,
    EmbeddingClient, OpenRouterPricingCache, ProviderTestResult, DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_DIMENSIONS, GEMINI_COST_PER_MILLION_TOKENS_USD,
};
use crate::error::{Result, ZimtoniteError};
use crate::eval::EvalBackend;
use crate::index::manifest::{
    book_index_dir, book_staging_dir, read_manifest, verify_manifest, MANIFEST_FILENAME,
    TANTIVY_SUBDIR, VECTORS_FILENAME,
};
use crate::index::spool::{chunk_spool_path, vector_spool_path};
use crate::index::{
    export_book_bundle, import_book_bundle, peek_bundle_metadata, scan_zims_dir, BookStore,
    BundleMetadata, BundleParts, ChunkSource, EmbedderFactory, ImportBundleReport, JobCheckpoint,
    JobControl, JobRunner, JobRunnerOptions, JobStore, ProviderStore, SourceArticleMeta,
    TantivyBookIndex, VectorBookIndex, ZimDirWatcher, ZimWatchEvent,
};
use crate::mcp::{
    McpArticleResult, McpBackend, McpReadFormat, McpReadResult, MAX_ARTICLE_MAX_TOKENS,
};
use crate::search::{
    ChunkReextractor, HybridSearchEngine, ReextractedPassage, SearchBookHandle, SearchCatalog,
    SearchEngineConfig, SearchService,
};
use crate::types::{
    BookRecord, ChunkKind, ChunkPointer, ExtractedChunk, IndexManifest, IndexStatus, JobMode,
    JobProgressEvent, JobRecord, JobStage, JobStatus, ProviderAdapter, ProviderConfig, SearchHit,
    SearchMode, SearchQuery, SearchResponse, CURRENT_CHUNKER_VERSION,
};
use crate::web::backend::{
    read_proc_rss_bytes, AdminBackend, ArticleInfobox, BatchEndpointProbe, BookDiskUsage,
    ContentBackend, ContentEntry, DebugSearchComparison, DeleteBookReport, LibraryBackend,
    McpTokenRecord, ProviderHealthSummary, ProviderTestReport, RecentArticle, RescanReport,
    SystemInfo,
};
use crate::zim::ZimArchive;

const MAX_RECENT_ARTICLES: usize = 12;
const MAX_SNIPPET_CHARS: usize = 320;
const MAX_REDIRECT_HOPS: usize = 16;
const PROVIDER_HEALTH_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone)]
struct CachedArchive {
    uuid: String,
    archive: Arc<ZimArchive>,
}

struct CachedIndexHandle {
    updated_at: chrono::DateTime<Utc>,
    index_status: IndexStatus,
    provider_id: Option<String>,
    tantivy: Arc<TantivyBookIndex>,
    vectors: Option<Arc<VectorBookIndex>>,
    manifest: Option<crate::types::IndexManifest>,
}

type ArchiveCacheMap = Arc<RwLock<HashMap<String, CachedArchive>>>;
type IndexCacheMap = Arc<RwLock<HashMap<String, CachedIndexHandle>>>;

/// Thread-safe ZIM archive cache keyed by book slug.
#[derive(Clone)]
pub struct ArchiveCache {
    config: Config,
    cache: ArchiveCacheMap,
}

impl ArchiveCache {
    fn new(config: Config) -> Self {
        Self {
            config,
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    async fn get_or_open(&self, book: &BookRecord) -> Result<Arc<ZimArchive>> {
        {
            let guard = self.cache.read().await;
            if let Some(entry) = guard.get(&book.slug) {
                if entry.uuid == book.uuid {
                    return Ok(Arc::clone(&entry.archive));
                }
            }
        }

        let path = self.config.zims_dir.join(&book.filename);
        let path_clone = path.clone();
        let archive = tokio::task::spawn_blocking(move || ZimArchive::open(&path_clone))
            .await
            .map_err(|err| {
                ZimtoniteError::Internal(format!("archive open task failed: {err}"))
            })??;
        let archive = Arc::new(archive);

        let mut guard = self.cache.write().await;
        guard.insert(
            book.slug.clone(),
            CachedArchive {
                uuid: book.uuid.clone(),
                archive: Arc::clone(&archive),
            },
        );
        Ok(archive)
    }

    async fn evict(&self, slug: &str) {
        self.cache.write().await.remove(slug);
    }
}

/// [`ChunkSource`] implementation backed by an opened [`ZimArchive`].
pub struct ZimChunkSource {
    archive: Arc<ZimArchive>,
}

impl ZimChunkSource {
    /// Wraps an opened [`ZimArchive`] as a [`ChunkSource`].
    pub fn new(archive: Arc<ZimArchive>) -> Self {
        Self { archive }
    }
}

impl ChunkSource for ZimChunkSource {
    fn zim_uuid(&self) -> &str {
        &self.archive.header().uuid
    }

    fn entry_count(&self) -> u32 {
        self.archive.entry_count()
    }

    fn entry_meta(&self, entry_idx: u32) -> Result<Option<SourceArticleMeta>> {
        let Some(dir) = self.archive.get_dir_entry(entry_idx)? else {
            return Ok(None);
        };
        let is_content_ns = dir.namespace == b'C' || dir.namespace == b'A';
        let non_article = is_non_article_namespace(&dir.url, &dir.title);
        let redirect_target = if is_content_ns && !non_article {
            resolve_redirect_target_idx(&self.archive, &dir)?
        } else {
            None
        };
        let mime_base = dir.mime_type.split(';').next().unwrap_or("").trim();
        let is_html_article = is_content_ns
            && !non_article
            && redirect_target.is_none()
            && !dir.is_redirect()
            && mime_base.eq_ignore_ascii_case("text/html")
            && !dir.url.starts_with('_');

        let title = if !dir.title.trim().is_empty() {
            dir.title
        } else {
            dir.url.replace('_', " ")
        };

        Ok(Some(SourceArticleMeta {
            entry_idx,
            title,
            is_html_article,
            redirect_target,
            byte_len: if is_html_article { 2048 } else { 0 },
        }))
    }

    fn extract_chunks(&self, _book_id: u32, entry_idx: u32) -> Result<Vec<ExtractedChunk>> {
        let Some(entry) = self.archive.get_entry_by_idx(entry_idx)? else {
            return Ok(Vec::new());
        };
        let is_content_ns = entry.namespace == b'C' || entry.namespace == b'A';
        let mime_base = entry.mime_type.split(';').next().unwrap_or("").trim();
        if !is_content_ns
            || entry.is_redirect()
            || !mime_base.eq_ignore_ascii_case("text/html")
            || entry.url.starts_with('_')
            || is_non_article_namespace(&entry.url, &entry.title)
        {
            return Ok(Vec::new());
        }

        let title = if !entry.title.trim().is_empty() {
            entry.title.clone()
        } else {
            entry.url.replace('_', " ")
        };
        let html = String::from_utf8_lossy(&entry.data);
        chunk_article_for_zim(self.zim_uuid(), entry_idx, &title, &html)
    }
}

fn resolve_redirect_target_idx(
    archive: &ZimArchive,
    dir: &crate::zim::ZimDirEntry,
) -> Result<Option<u32>> {
    let Some(mut current) = dir.redirect_target() else {
        return Ok(None);
    };
    for _ in 0..MAX_REDIRECT_HOPS {
        let Some(next) = archive.get_dir_entry(current)? else {
            return Ok(None);
        };
        match next.redirect_target() {
            Some(target) => current = target,
            None => return Ok(Some(current)),
        }
    }
    Ok(None)
}

/// [`BookStore`] adapter backed by [`Database`].
#[derive(Clone)]
pub struct DbBookStore {
    db: Database,
}

impl DbBookStore {
    /// Creates a new [`DbBookStore`].
    pub fn new(db: Database) -> Self {
        Self { db }
    }
}

impl BookStore for DbBookStore {
    fn get_book(&self, slug_or_filename: &str) -> Result<Option<BookRecord>> {
        resolve_book_sync(&self.db, slug_or_filename)
    }

    fn update_book_index_state(
        &self,
        book_id: u32,
        status: IndexStatus,
        chunker_version: Option<u32>,
        provider_id: Option<&str>,
    ) -> Result<()> {
        self.db
            .update_book_index_state(book_id, status, chunker_version, provider_id)
    }

    fn update_book_article_count(&self, book_id: u32, article_count: u64) -> Result<()> {
        self.db.update_book_article_count(book_id, article_count)
    }
}

/// [`JobStore`] adapter backed by [`Database`].
#[derive(Clone)]
pub struct DbJobStore {
    db: Database,
}

impl DbJobStore {
    /// Creates a new [`DbJobStore`].
    pub fn new(db: Database) -> Self {
        Self { db }
    }
}

impl JobStore for DbJobStore {
    fn create_job(&self, job: &JobRecord) -> Result<()> {
        self.db.create_job(job)
    }

    fn get_job(&self, job_id: Uuid) -> Result<Option<JobRecord>> {
        self.db.get_job(job_id)
    }

    fn find_resumable_job(&self, book_id: u32, mode: JobMode) -> Result<Option<JobRecord>> {
        let jobs = self.db.list_jobs(Some(book_id), None)?;
        Ok(jobs.into_iter().find(|j| {
            j.mode == mode
                && matches!(
                    j.status,
                    JobStatus::Queued | JobStatus::Running | JobStatus::Paused
                )
        }))
    }

    fn update_job(&self, job: &JobRecord) -> Result<()> {
        self.db.update_job(job)
    }

    fn append_job_log(&self, job_id: Uuid, level: &str, message: &str) -> Result<()> {
        let stage = self.db.get_job(job_id)?.map(|j| j.stage);
        self.db.append_job_log(job_id, level, stage, message)?;
        Ok(())
    }
}

/// [`ProviderStore`] adapter backed by [`Database`].
#[derive(Clone)]
pub struct DbProviderStore {
    db: Database,
}

impl DbProviderStore {
    /// Creates a new [`DbProviderStore`].
    pub fn new(db: Database) -> Self {
        Self { db }
    }
}

impl ProviderStore for DbProviderStore {
    fn get_provider(&self, id: &str) -> Result<Option<ProviderConfig>> {
        self.db.get_provider(id)
    }
}

/// Transient Stage 3 batch embedding overrides applied without mutating SQLite.
///
/// Custom `Debug` implementation redacts `api_key` so credentials never appear in logs.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct BatchProviderOverrides {
    /// Transient Stage 3 batch endpoint URLs.
    pub batch_urls: Vec<String>,
    /// Transient bearer API key override for Stage 3 batch endpoints.
    pub api_key: Option<String>,
    /// Transient served model identifier override for Stage 3 batch endpoints.
    pub model: Option<String>,
}

impl BatchProviderOverrides {
    /// Returns `true` when no non-empty overrides are configured.
    pub fn is_empty(&self) -> bool {
        self.batch_urls.is_empty()
            && self
                .api_key
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
            && self
                .model
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
    }
}

impl std::fmt::Debug for BatchProviderOverrides {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchProviderOverrides")
            .field("batch_urls", &self.batch_urls)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .finish()
    }
}

/// [`ProviderStore`] wrapper that transiently overrides batch settings without modifying SQLite.
struct BatchOverrideProviderStore {
    inner: Arc<dyn ProviderStore>,
    overrides: BatchProviderOverrides,
}

impl ProviderStore for BatchOverrideProviderStore {
    fn get_provider(&self, id: &str) -> Result<Option<ProviderConfig>> {
        let Some(mut provider) = self.inner.get_provider(id)? else {
            return Ok(None);
        };
        if !self.overrides.batch_urls.is_empty() {
            provider.batch_urls = self.overrides.batch_urls.clone();
        }
        if let Some(key) = self
            .overrides
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            provider.api_key = Some(key.to_string());
        }
        if let Some(model) = self
            .overrides
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            provider.model = model.to_string();
        }
        Ok(Some(provider))
    }
}

/// [`EmbedderFactory`] creating HTTP clients via [`create_embed_client`].
#[derive(Debug, Default, Clone, Copy)]
pub struct HttpEmbedderFactory;

#[async_trait]
impl EmbedderFactory for HttpEmbedderFactory {
    async fn create_client(&self, config: &ProviderConfig) -> Result<Arc<dyn EmbeddingClient>> {
        create_embed_client(config)
    }
}

const REEXTRACT_SECTION_CACHE_CAP: NonZeroUsize = NonZeroUsize::new(128).unwrap();

#[derive(Clone)]
struct CachedParsedArticle {
    title: String,
    full_url: String,
    sections: Arc<Vec<ParsedSection>>,
}

/// [`ChunkReextractor`] adapter re-extracting passages from cached ZIM archives
/// with a volatile in-memory LRU cache of parsed article sections.
#[derive(Clone)]
pub struct ZimChunkReextractor {
    archives: ArchiveCache,
    section_cache: Arc<std::sync::Mutex<LruCache<(String, u32), CachedParsedArticle>>>,
}

impl ZimChunkReextractor {
    /// Creates a new [`ZimChunkReextractor`].
    pub fn new(archives: ArchiveCache) -> Self {
        Self {
            archives,
            section_cache: Arc::new(std::sync::Mutex::new(LruCache::new(
                REEXTRACT_SECTION_CACHE_CAP,
            ))),
        }
    }

    fn get_cached(&self, key: &(String, u32)) -> Option<CachedParsedArticle> {
        self.section_cache
            .lock()
            .ok()
            .and_then(|mut cache| cache.get(key).cloned())
    }

    fn put_cached(&self, key: (String, u32), value: CachedParsedArticle) {
        if let Ok(mut cache) = self.section_cache.lock() {
            cache.put(key, value);
        }
    }
}

#[async_trait]
impl ChunkReextractor for ZimChunkReextractor {
    async fn entry_path(&self, book: &BookRecord, entry_idx: u32) -> Result<Option<String>> {
        let archive = self.archives.get_or_open(book).await?;
        Ok(archive
            .get_dir_entry(entry_idx)?
            .map(|dir| format!("{}/{}", char::from(dir.namespace), dir.url)))
    }

    async fn reextract(
        &self,
        book: &BookRecord,
        pointer: &ChunkPointer,
    ) -> Result<ReextractedPassage> {
        let book_slug = book.slug.clone();
        let ptr = *pointer;
        let cache_key = (book.uuid.clone(), ptr.entry_idx);

        if let Some(cached) = self.get_cached(&cache_key) {
            return build_reextracted_passage(
                &book_slug,
                &cached.full_url,
                &ptr,
                &cached.title,
                &cached.sections,
            );
        }

        let archive = self.archives.get_or_open(book).await?;
        let reextractor = self.clone();

        tokio::task::spawn_blocking(move || {
            let entry = archive.get_entry_by_idx(ptr.entry_idx)?.ok_or_else(|| {
                ZimtoniteError::NotFound(format!(
                    "ZIM entry {} not found in '{}'",
                    ptr.entry_idx, book_slug
                ))
            })?;
            let title = if !entry.title.trim().is_empty() {
                entry.title.clone()
            } else {
                entry.url.replace('_', " ")
            };
            let full_url = entry.full_url();
            let html = String::from_utf8_lossy(&entry.data);
            let sections = Arc::new(parse_and_merge_sections(&title, &html));
            reextractor.put_cached(
                cache_key,
                CachedParsedArticle {
                    title: title.clone(),
                    full_url: full_url.clone(),
                    sections: Arc::clone(&sections),
                },
            );
            build_reextracted_passage(&book_slug, &full_url, &ptr, &title, &sections)
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("reextract task failed: {err}")))?
    }
}

fn build_reextracted_passage(
    book_slug: &str,
    full_url: &str,
    pointer: &ChunkPointer,
    title: &str,
    sections: &[ParsedSection],
) -> Result<ReextractedPassage> {
    let extracted = reextract_from_sections(pointer, title, sections)?;
    let url = build_content_url(book_slug, full_url, extracted.anchor.as_deref());
    let snippet = truncate_snippet(&extracted.text, MAX_SNIPPET_CHARS);
    Ok(ReextractedPassage {
        title: extracted.title,
        section: extracted.section_title,
        breadcrumb: extracted.breadcrumbs,
        snippet,
        url,
        raw_text: extracted.text,
    })
}

/// [`SearchCatalog`] adapter resolving searchable books and cached index handles.
#[derive(Clone)]
pub struct RuntimeSearchCatalog {
    config: Config,
    db: Database,
    index_cache: IndexCacheMap,
}

impl RuntimeSearchCatalog {
    fn new(config: Config, db: Database, index_cache: IndexCacheMap) -> Self {
        Self {
            config,
            db,
            index_cache,
        }
    }

    async fn resolve_book_handle(&self, book: &BookRecord) -> Result<Option<SearchBookHandle>> {
        let active_dir = book_index_dir(&self.config.indexes_dir, &book.slug);
        let tantivy_dir = active_dir.join(TANTIVY_SUBDIR);
        if !tantivy_dir.exists() {
            return Ok(None);
        }

        let cached = {
            let guard = self.index_cache.read().await;
            guard.get(&book.slug).and_then(|entry| {
                if entry.updated_at == book.updated_at
                    && entry.index_status == book.index_status
                    && entry.provider_id == book.provider_id
                {
                    Some((
                        Arc::clone(&entry.tantivy),
                        entry.vectors.clone(),
                        entry.manifest.clone(),
                    ))
                } else {
                    None
                }
            })
        };

        let (tantivy, vectors, manifest) = match cached {
            Some(hit) => hit,
            None => {
                let tantivy = Arc::new(TantivyBookIndex::open_readonly(&tantivy_dir)?);
                let vec_path = active_dir.join(VECTORS_FILENAME);
                let (vectors, manifest) = if book.index_status == IndexStatus::Semantic
                    && vec_path.exists()
                {
                    match read_manifest(&active_dir) {
                        Ok(manifest) => {
                            let vectors =
                                Arc::new(VectorBookIndex::view(&vec_path, manifest.normalization)?);
                            (Some(vectors), Some(manifest))
                        }
                        Err(_) => (None, None),
                    }
                } else {
                    (None, None)
                };

                let mut guard = self.index_cache.write().await;
                guard.insert(
                    book.slug.clone(),
                    CachedIndexHandle {
                        updated_at: book.updated_at,
                        index_status: book.index_status,
                        provider_id: book.provider_id.clone(),
                        tantivy: Arc::clone(&tantivy),
                        vectors: vectors.clone(),
                        manifest: manifest.clone(),
                    },
                );
                (tantivy, vectors, manifest)
            }
        };

        // Belt and braces for the status filter: never serve an index built
        // from a different ZIM snapshot than the one on disk now.
        if manifest.as_ref().is_some_and(|m| m.zim_uuid != book.uuid) {
            return Ok(None);
        }

        let embedder = match (&vectors, &manifest) {
            (Some(_), Some(manifest)) => {
                let providers = self.db.list_providers()?;
                match select_query_provider(book.provider_id.as_deref(), &providers, manifest) {
                    Some(cfg) => Some(create_embed_client(cfg)?),
                    None => None,
                }
            }
            _ => None,
        };

        Ok(Some(SearchBookHandle {
            book: book.clone(),
            tantivy,
            vectors,
            manifest,
            embedder,
        }))
    }
}

/// Only books whose index matches the current ZIM are searchable. `Stale` means
/// the ZIM was replaced (new UUID) after indexing, so the stored pointers
/// (`entry_idx`, `section_ord`) would be re-extracted from the wrong archive.
fn is_searchable_status(status: IndexStatus) -> bool {
    matches!(status, IndexStatus::Keyword | IndexStatus::Semantic)
}

#[async_trait]
impl SearchCatalog for RuntimeSearchCatalog {
    async fn resolve_books(&self, book_slug: Option<&str>) -> Result<Vec<SearchBookHandle>> {
        let books = match book_slug {
            Some(slug) => match resolve_book_sync(&self.db, slug)? {
                Some(book) if is_searchable_status(book.index_status) => vec![book],
                _ => return Ok(Vec::new()),
            },
            None => self
                .db
                .list_books()?
                .into_iter()
                .filter(|b| is_searchable_status(b.index_status))
                .collect(),
        };

        let mut handles = Vec::with_capacity(books.len());
        for book in &books {
            if let Some(handle) = self.resolve_book_handle(book).await? {
                handles.push(handle);
            }
        }
        Ok(handles)
    }
}

/// Concrete application runtime implementing Web UI, `/content/`, `/api/`,
/// `/mcp`, `/metrics` support, durable indexing jobs, and evaluation hooks.
pub struct AppRuntime {
    config: Config,
    db: Database,
    archives: ArchiveCache,
    index_cache: IndexCacheMap,
    catalog: Arc<RuntimeSearchCatalog>,
    reextractor: Arc<ZimChunkReextractor>,
    search_engine: Arc<HybridSearchEngine>,
    job_controls: Arc<Mutex<HashMap<Uuid, JobControl>>>,
    /// Slugs with an OPDS download task in flight in this process.
    active_downloads: Arc<Mutex<HashSet<String>>>,
    job_events_tx: broadcast::Sender<JobProgressEvent>,
    openrouter_pricing: Arc<OpenRouterPricingCache>,
    recent_articles: Arc<Mutex<Vec<RecentArticle>>>,
    watcher: Mutex<Option<ZimDirWatcher>>,
}

impl AppRuntime {
    /// Initializes storage, scans `zims_dir` into SQLite, and auto-seeds
    /// configured embedding providers on first boot.
    pub fn open(config: Config) -> Result<Arc<Self>> {
        config.ensure_dirs()?;
        let db = Database::open(&config.db_path)?;
        let archives = ArchiveCache::new(config.clone());
        let index_cache: IndexCacheMap = Arc::new(RwLock::new(HashMap::new()));
        let catalog = Arc::new(RuntimeSearchCatalog::new(
            config.clone(),
            db.clone(),
            Arc::clone(&index_cache),
        ));
        let reextractor = Arc::new(ZimChunkReextractor::new(archives.clone()));
        let search_engine = Arc::new(HybridSearchEngine::new(
            Arc::clone(&catalog) as Arc<dyn SearchCatalog>,
            Arc::clone(&reextractor) as Arc<dyn ChunkReextractor>,
            SearchEngineConfig::default(),
        ));
        let (job_events_tx, _) = broadcast::channel(512);

        let runtime = Arc::new(Self {
            config,
            db,
            archives,
            index_cache,
            catalog,
            reextractor,
            search_engine,
            job_controls: Arc::new(Mutex::new(HashMap::new())),
            active_downloads: Arc::new(Mutex::new(HashSet::new())),
            job_events_tx,
            openrouter_pricing: Arc::new(OpenRouterPricingCache::new()),
            recent_articles: Arc::new(Mutex::new(Vec::new())),
            watcher: Mutex::new(None),
        });

        runtime.rescan_zims_sync()?;
        runtime.seed_providers_from_env()?;
        Ok(runtime)
    }

    /// Returns the resolved startup configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Returns a reference to the embedded SQLite database handle.
    pub fn database(&self) -> &Database {
        &self.db
    }

    /// Returns the hybrid search engine.
    pub fn search_engine(&self) -> &Arc<HybridSearchEngine> {
        &self.search_engine
    }

    /// Starts the `zims/` filesystem watcher and resumes any interrupted active jobs.
    pub async fn start_background_services(self: &Arc<Self>) -> Result<()> {
        let (watcher, mut rx) = ZimDirWatcher::start(&self.config.zims_dir)?;
        *self.watcher.lock().await = Some(watcher);

        let app_for_watch = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    ZimWatchEvent::Added(path) | ZimWatchEvent::Modified(path) => {
                        tracing::info!(path = %path.display(), "detected ZIM change; rescanning");
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        if let Err(err) = app_for_watch.rescan_zims().await {
                            tracing::warn!(error = %err, "failed to rescan zims directory");
                        }
                    }
                    ZimWatchEvent::Removed(path) => {
                        tracing::info!(path = %path.display(), "ZIM file removed from zims_dir");
                    }
                }
            }
        });

        // Resume any jobs left in `running` or `queued` state from a prior process.
        let active_jobs = self.db.list_active_jobs()?;
        for job in active_jobs {
            if matches!(job.status, JobStatus::Running | JobStatus::Queued) {
                if let Some(book) = self.db.get_book_by_id(job.book_id)? {
                    if let Err(err) = self.spawn_index_runner(book, job, false).await {
                        tracing::warn!(error = %err, "failed to resume interrupted indexing job");
                    }
                }
            }
        }

        Ok(())
    }

    /// Runs a foreground/headless indexing job for `book_query` (`slug` or filename).
    pub async fn run_index_headless(
        &self,
        book_query: &str,
        provider_override: Option<&str>,
        options: JobRunnerOptions,
    ) -> Result<JobRecord> {
        self.run_index_headless_with_batch_urls(book_query, provider_override, &[], options)
            .await
    }

    /// Runs a foreground/headless indexing job with optional transient `--batch-url` overrides.
    pub async fn run_index_headless_with_batch_urls(
        &self,
        book_query: &str,
        provider_override: Option<&str>,
        batch_url_overrides: &[String],
        options: JobRunnerOptions,
    ) -> Result<JobRecord> {
        let overrides = BatchProviderOverrides {
            batch_urls: batch_url_overrides.to_vec(),
            ..Default::default()
        };
        self.run_index_headless_with_overrides(book_query, provider_override, &overrides, options)
            .await
    }

    /// Runs a foreground/headless indexing job with optional transient Stage 3 batch overrides.
    pub async fn run_index_headless_with_overrides(
        &self,
        book_query: &str,
        provider_override: Option<&str>,
        batch_overrides: &BatchProviderOverrides,
        options: JobRunnerOptions,
    ) -> Result<JobRecord> {
        self.rescan_zims_sync()?;
        let book = resolve_book_sync(&self.db, book_query)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{book_query}'")))?;

        let effective_provider = match provider_override {
            Some(p) => Some(p.to_string()),
            None => book.provider_id.clone(),
        };

        let archive = self.archives.get_or_open(&book).await?;
        let source: Arc<dyn ChunkSource> = Arc::new(ZimChunkSource::new(archive));
        let runner = self.build_runner_with_overrides(options, batch_overrides);
        self.relay_runner_events(&runner);
        let (control, token) = JobControl::new();
        let signal_handle = spawn_cli_pause_signal_handler(control);
        let run_res = runner
            .run(&book.slug, effective_provider.as_deref(), source, token)
            .await;
        signal_handle.abort();
        let record = run_res?;

        self.index_cache.write().await.remove(&book.slug);
        Ok(record)
    }

    /// Subscribes to live indexing progress events across all jobs.
    pub fn subscribe_all_job_events(&self) -> broadcast::Receiver<JobProgressEvent> {
        self.job_events_tx.subscribe()
    }

    /// Exports a book's active index artifacts into a `.tar.zst` bundle file.
    pub async fn export_index_bundle_to_path(
        &self,
        book_query: &str,
        output: &Path,
        parts: BundleParts,
    ) -> Result<BundleMetadata> {
        self.rescan_zims_sync()?;
        let book = resolve_book_sync(&self.db, book_query)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{book_query}'")))?;
        let indexes_dir = self.config.indexes_dir.clone();
        let output_path = output.to_path_buf();

        tokio::task::spawn_blocking(move || -> Result<BundleMetadata> {
            if let Some(parent) = output_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let tmp = output_path.with_extension(format!("tmp.{}", Uuid::new_v4()));
            let res = (|| -> Result<BundleMetadata> {
                let file = std::fs::File::create(&tmp)?;
                export_book_bundle(&indexes_dir, &book, file, parts)
            })();
            match res {
                Ok(meta) => {
                    std::fs::rename(&tmp, &output_path)?;
                    Ok(meta)
                }
                Err(err) => {
                    let _ = std::fs::remove_file(&tmp);
                    Err(err)
                }
            }
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("bundle export task panicked: {err}")))?
    }

    /// Imports a `.tar.zst` index bundle file into `indexes/` and updates SQLite state.
    pub async fn import_index_bundle_from_path(
        &self,
        bundle_path: &Path,
        book_override: Option<&str>,
    ) -> Result<ImportBundleReport> {
        self.rescan_zims_sync()?;
        let book = match book_override {
            Some(q) => resolve_book_sync(&self.db, q)?
                .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{q}'")))?,
            None => {
                let path_clone = bundle_path.to_path_buf();
                let meta = tokio::task::spawn_blocking(move || peek_bundle_metadata(&path_clone))
                    .await
                    .map_err(|err| {
                        ZimtoniteError::Internal(format!("bundle peek task panicked: {err}"))
                    })??;
                let books = self.db.list_books()?;
                books
                    .into_iter()
                    .find(|b| b.uuid == meta.zim_uuid)
                    .ok_or_else(|| {
                        ZimtoniteError::NotFound(format!(
                            "no local ZIM with UUID {} for bundle '{}'",
                            meta.zim_uuid, meta.book_slug
                        ))
                    })?
            }
        };

        let indexes_dir = self.config.indexes_dir.clone();
        let spool_dir = self.config.spool_dir.clone();
        let bundle_owned = bundle_path.to_path_buf();
        let target_book = book.clone();

        let report = tokio::task::spawn_blocking(move || -> Result<ImportBundleReport> {
            let file = std::fs::File::open(&bundle_owned)?;
            import_book_bundle(&indexes_dir, &spool_dir, &target_book, file)
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("bundle import task panicked: {err}")))??;

        let matched_provider = if let Some(ref manifest) = report.manifest {
            let matching = self
                .db
                .list_providers()?
                .into_iter()
                .find(|p| provider_matches_manifest(p, manifest))
                .map(|p| p.id);
            if matching.is_none() {
                tracing::warn!(
                    book = %book.slug,
                    model = %manifest.model_id,
                    dimensions = manifest.dimensions,
                    "no embedding provider matches the imported index; semantic search falls \
                     back to keyword search until a provider with this model and these \
                     dimensions is added"
                );
            }
            matching.or_else(|| book.provider_id.clone())
        } else {
            book.provider_id.clone()
        };

        self.db.update_book_index_state(
            book.id,
            report.resulting_status,
            Some(CURRENT_CHUNKER_VERSION),
            matched_provider.as_deref(),
        )?;
        if let Some(count) = report.article_count {
            if count > 0 {
                let _ = self.db.update_book_article_count(book.id, count);
            }
        }
        self.index_cache.write().await.remove(&book.slug);
        Ok(report)
    }

    /// Scans `zims_dir` synchronously and upserts discovered archives into SQLite.
    pub fn rescan_zims_sync(&self) -> Result<RescanReport> {
        let paths = scan_zims_dir(&self.config.zims_dir)?;
        let existing_before: HashMap<String, BookRecord> = self
            .db
            .list_books()?
            .into_iter()
            .map(|b| (b.slug.clone(), b))
            .collect();

        let mut added = Vec::new();
        let mut updated = Vec::new();

        for path in paths {
            let Some(filename) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let slug = pick_slug(filename, &self.db.list_books()?);
            if slug.is_empty() {
                continue;
            }

            let archive = match ZimArchive::open(&path) {
                Ok(a) => a,
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "skipping unreadable ZIM file");
                    continue;
                }
            };
            let meta = archive.metadata()?;
            let size_bytes = std::fs::metadata(&path)?.len();
            let prev = existing_before.get(&slug);
            let filtered_article_count = if let Some(old) = prev.filter(|old| {
                old.uuid == meta.uuid && old.size_bytes == size_bytes && old.article_count > 0
            }) {
                old.article_count
            } else if archive.entry_count() > 0 {
                tracing::info!(
                    slug = %slug,
                    entries = archive.entry_count(),
                    "counting readable articles in ZIM directory"
                );
                archive.count_article_entries()?
            } else {
                meta.article_count
            };

            let allow_scripts = prev.map(|b| b.allow_scripts).unwrap_or(false);

            let new_book = NewBook {
                slug: slug.clone(),
                filename: filename.to_string(),
                title: meta.title.clone(),
                language: meta.language.clone(),
                description: meta.description.clone(),
                snapshot_date: meta.snapshot_date.clone(),
                article_count: filtered_article_count,
                size_bytes,
                uuid: meta.uuid.clone(),
                allow_scripts,
            };

            let record = self.db.upsert_book(&new_book)?;
            if record.index_status == IndexStatus::None {
                let active_dir = book_index_dir(&self.config.indexes_dir, &record.slug);
                let tantivy_dir = active_dir.join(TANTIVY_SUBDIR);
                if tantivy_dir.exists() && TantivyBookIndex::open_readonly(&tantivy_dir).is_ok() {
                    let valid_semantic = if active_dir.join(VECTORS_FILENAME).exists()
                        && active_dir.join(MANIFEST_FILENAME).exists()
                    {
                        read_manifest(&active_dir)
                            .ok()
                            .filter(|m| verify_manifest(m, &record.uuid, None).is_ok())
                            .map(|m| {
                                self.db
                                    .list_providers()
                                    .ok()
                                    .and_then(|ps| {
                                        ps.into_iter()
                                            .find(|p| {
                                                p.adapter == m.adapter
                                                    && p.model == m.model_id
                                                    && p.dimensions == m.dimensions
                                            })
                                            .map(|p| p.id)
                                    })
                                    .or_else(|| record.provider_id.clone())
                            })
                    } else {
                        None
                    };

                    if let Some(pid) = valid_semantic {
                        let _ = self.db.update_book_index_state(
                            record.id,
                            IndexStatus::Semantic,
                            Some(CURRENT_CHUNKER_VERSION),
                            pid.as_deref(),
                        );
                    } else {
                        let _ = self.db.update_book_index_state(
                            record.id,
                            IndexStatus::Keyword,
                            Some(CURRENT_CHUNKER_VERSION),
                            None,
                        );
                    }
                }
            }
            match prev {
                None => added.push(record.slug),
                Some(old)
                    if old.uuid != record.uuid
                        || old.size_bytes != record.size_bytes
                        || old.filename != record.filename =>
                {
                    updated.push(record.slug);
                }
                Some(_) => {}
            }
        }

        Ok(RescanReport { added, updated })
    }

    fn seed_providers_from_env(&self) -> Result<()> {
        if !self.db.list_providers()?.is_empty() {
            return Ok(());
        }

        let base_url = env_non_empty("ZIMTONITE_EMBED_BASE_URL");
        let batch_urls = env_non_empty("ZIMTONITE_EMBED_BATCH_URLS")
            .map(|raw| parse_url_list(&raw))
            .unwrap_or_default();
        let model = env_non_empty("ZIMTONITE_EMBED_MODEL");
        let dimensions = env_non_empty("ZIMTONITE_EMBED_DIMENSIONS")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&d| d > 0)
            .unwrap_or(256);
        let api_key = env_non_empty("ZIMTONITE_EMBED_API_KEY");
        let query_prefix = env_non_empty("ZIMTONITE_EMBED_QUERY_PREFIX");
        let doc_prefix = env_non_empty("ZIMTONITE_EMBED_DOC_PREFIX");
        let gemini_key = env_non_empty("GEMINI_API_KEY");

        self.seed_providers_from_values(
            base_url,
            batch_urls,
            model,
            dimensions,
            api_key,
            query_prefix,
            doc_prefix,
            gemini_key,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn seed_providers_from_values(
        &self,
        openai_base_url: Option<String>,
        openai_batch_urls: Vec<String>,
        openai_model: Option<String>,
        openai_dimensions: u32,
        openai_api_key: Option<String>,
        openai_query_prefix: Option<String>,
        openai_doc_prefix: Option<String>,
        gemini_api_key: Option<String>,
    ) -> Result<()> {
        if !self.db.list_providers()?.is_empty() {
            return Ok(());
        }

        if let (Some(base_url), Some(model)) = (openai_base_url, openai_model) {
            let is_gemma = model.to_ascii_lowercase().contains("embeddinggemma");
            let query_prefix = openai_query_prefix
                .or_else(|| is_gemma.then(|| "task: search result | query: ".to_string()));
            let doc_prefix =
                openai_doc_prefix.or_else(|| is_gemma.then(|| "title: none | text: ".to_string()));

            let provider = ProviderConfig {
                id: "default-openai".to_string(),
                name: format!("Local OpenAI-compatible ({model})"),
                adapter: ProviderAdapter::OpenAiCompatible,
                base_url,
                batch_urls: openai_batch_urls,
                model,
                dimensions: openai_dimensions.max(1),
                api_key: openai_api_key,
                is_cloud: false,
                query_prefix,
                doc_prefix,
                cost_per_million_tokens: None,
            };
            self.db.upsert_provider(&provider)?;
            tracing::info!(id = %provider.id, model = %provider.model, "seeded default openai-compatible provider");
        }

        if let Some(raw_key) = gemini_api_key {
            if let Ok(valid_key) = validate_gemini_api_key(Some(&raw_key)) {
                let gemini = ProviderConfig {
                    id: "gemini-embedding-2".to_string(),
                    name: "Gemini Embedding 2".to_string(),
                    adapter: ProviderAdapter::Gemini,
                    base_url: DEFAULT_GEMINI_BASE_URL.to_string(),
                    batch_urls: Vec::new(),
                    model: "gemini-embedding-2-preview".to_string(),
                    dimensions: DEFAULT_GEMINI_DIMENSIONS,
                    api_key: Some(valid_key),
                    is_cloud: true,
                    query_prefix: None,
                    doc_prefix: None,
                    cost_per_million_tokens: Some(GEMINI_COST_PER_MILLION_TOKENS_USD),
                };
                self.db.upsert_provider(&gemini)?;
                tracing::info!(id = %gemini.id, model = %gemini.model, "seeded gemini embedding provider");
            }
        }

        Ok(())
    }

    fn build_runner(&self, options: JobRunnerOptions) -> JobRunner {
        self.build_runner_with_overrides(options, &BatchProviderOverrides::default())
    }

    fn build_runner_with_overrides(
        &self,
        options: JobRunnerOptions,
        batch_overrides: &BatchProviderOverrides,
    ) -> JobRunner {
        let base_store: Arc<dyn ProviderStore> = Arc::new(DbProviderStore::new(self.db.clone()));
        let provider_store = if batch_overrides.is_empty() {
            base_store
        } else {
            Arc::new(BatchOverrideProviderStore {
                inner: base_store,
                overrides: batch_overrides.clone(),
            })
        };

        JobRunner::new(
            self.config.clone(),
            Arc::new(DbBookStore::new(self.db.clone())),
            Arc::new(DbJobStore::new(self.db.clone())),
            provider_store,
            Arc::new(HttpEmbedderFactory),
            options,
        )
    }

    fn relay_runner_events(&self, runner: &JobRunner) {
        let mut rx = runner.subscribe();
        let tx = self.job_events_tx.clone();
        tokio::spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        let _ = tx.send(ev);
                    }
                    Err(broadcast::error::RecvError::Lagged(dropped)) => {
                        tracing::warn!(
                            dropped,
                            "job progress relay lagged behind runner; continuing"
                        );
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });
    }

    async fn spawn_index_runner(
        &self,
        book: BookRecord,
        job: JobRecord,
        confirm_cost: bool,
    ) -> Result<()> {
        let archive = self.archives.get_or_open(&book).await?;
        let source: Arc<dyn ChunkSource> = Arc::new(ZimChunkSource::new(archive));
        let (control, token) = JobControl::new();
        self.job_controls.lock().await.insert(job.id, control);

        let mut options = JobRunnerOptions {
            mode: job.mode,
            confirm_cost,
            reindex: false,
            ..Default::default()
        };
        if let Some(threads) = env_index_threads() {
            options.worker_threads = threads;
        }
        if let Some(probe_interval) = env_batch_probe_interval() {
            options.batch_probe_interval = probe_interval;
        }
        let runner = self.build_runner(options);
        self.relay_runner_events(&runner);

        let controls = Arc::clone(&self.job_controls);
        let index_cache = Arc::clone(&self.index_cache);
        let db = self.db.clone();
        let slug = book.slug.clone();
        let provider_id = job.provider_id.clone();
        let job_id = job.id;

        tokio::spawn(async move {
            let res = runner
                .run(&slug, provider_id.as_deref(), source, token)
                .await;
            controls.lock().await.remove(&job_id);
            index_cache.write().await.remove(&slug);

            match res {
                Ok(finished) => {
                    if matches!(finished.status, JobStatus::Completed | JobStatus::Failed) {
                        send_job_webhook_if_configured(&db, &finished).await;
                    }
                }
                Err(err) => {
                    tracing::error!(job_id = %job_id, error = %err, "background indexing job failed");
                    if let Ok(Some(failed)) = db.get_job(job_id) {
                        send_job_webhook_if_configured(&db, &failed).await;
                    }
                }
            }
        });

        Ok(())
    }
}

/// UUID prefix of the placeholder catalog row created while a ZIM downloads.
const PENDING_DOWNLOAD_UUID_PREFIX: &str = "pending-download-";

/// Rejects an OPDS download that would overwrite a library book or race
/// another download of the same file.
fn check_download_target(
    slug: &str,
    existing: Option<&BookRecord>,
    file_exists: bool,
    already_downloading: bool,
) -> Result<()> {
    if already_downloading {
        return Err(ZimtoniteError::Conflict(format!(
            "'{slug}' is already being downloaded"
        )));
    }
    match existing {
        Some(book) if !book.uuid.starts_with(PENDING_DOWNLOAD_UUID_PREFIX) => {
            Err(ZimtoniteError::Conflict(format!(
                "a book '{slug}' is already in the library; delete it before downloading it again"
            )))
        }
        Some(_) => Ok(()),
        None if file_exists => Err(ZimtoniteError::Conflict(format!(
            "a ZIM file for '{slug}' already exists in the zims directory; rescan the library instead"
        ))),
        None => Ok(()),
    }
}

/// How long `delete_book` waits for cancelled indexing jobs to exit.
const DELETE_JOB_STOP_TIMEOUT: Duration = Duration::from_secs(30);

/// Waits until none of `job_ids` has a registered control, which the spawned
/// runner task removes once `run` returns. Returns `false` on timeout.
async fn wait_for_jobs_to_stop(
    controls: &Mutex<HashMap<Uuid, JobControl>>,
    job_ids: &[Uuid],
    timeout: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        {
            let guard = controls.lock().await;
            if job_ids.iter().all(|id| !guard.contains_key(id)) {
                return true;
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[async_trait]
impl ContentBackend for AppRuntime {
    async fn get_book(&self, slug: &str) -> Result<Option<BookRecord>> {
        self.db.get_book_by_slug(slug)
    }

    async fn main_page_url(&self, slug: &str) -> Result<Option<String>> {
        let Some(book) = self.db.get_book_by_slug(slug)? else {
            return Ok(None);
        };
        let archive = self.archives.get_or_open(&book).await?;
        Ok(archive.metadata()?.main_page_url.clone())
    }

    async fn random_article_url(&self, slug: &str) -> Result<Option<String>> {
        let Some(book) = self.db.get_book_by_slug(slug)? else {
            return Ok(None);
        };
        let archive = self.archives.get_or_open(&book).await?;
        tokio::task::spawn_blocking(move || archive.random_article_url())
            .await
            .map_err(|err| ZimtoniteError::Internal(format!("random article task failed: {err}")))?
    }

    async fn get_entry(&self, slug: &str, path: &str) -> Result<Option<ContentEntry>> {
        let Some(book) = self.db.get_book_by_slug(slug)? else {
            return Ok(None);
        };
        let archive = self.archives.get_or_open(&book).await?;
        let path_owned = path.to_string();

        let resolved = tokio::task::spawn_blocking(move || -> Result<Option<ContentEntry>> {
            let Some(entry) = archive.get_entry_by_url(&path_owned)? else {
                return Ok(None);
            };
            let redirect_url = if let Some(target_idx) = entry.redirect_target {
                resolve_redirect_url(&archive, target_idx)?
            } else {
                None
            };
            Ok(Some(ContentEntry {
                entry,
                redirect_url,
            }))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("get_entry task failed: {err}")))??;

        if let Some(ref content) = resolved {
            let mime_base = content
                .entry
                .mime_type
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let is_content_ns = content.entry.namespace == b'C' || content.entry.namespace == b'A';
            if content.redirect_url.is_none()
                && is_content_ns
                && mime_base.eq_ignore_ascii_case("text/html")
                && !content.entry.url.starts_with('_')
            {
                let title = if !content.entry.title.trim().is_empty() {
                    content.entry.title.clone()
                } else {
                    content.entry.url.replace('_', " ")
                };
                let url = build_content_url(&book.slug, &content.entry.full_url(), None);
                let item = RecentArticle {
                    title,
                    book_slug: book.slug.clone(),
                    book_title: book.title.clone(),
                    url,
                };
                let mut recent = self.recent_articles.lock().await;
                recent.retain(|r| r.url != item.url);
                recent.insert(0, item);
                recent.truncate(MAX_RECENT_ARTICLES);
            }
        }

        Ok(resolved)
    }
}

#[async_trait]
impl LibraryBackend for AppRuntime {
    async fn list_books(&self) -> Result<Vec<BookRecord>> {
        self.db.list_books()
    }

    async fn get_book(&self, slug: &str) -> Result<Option<BookRecord>> {
        self.db.get_book_by_slug(slug)
    }

    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        self.search_engine.search(query).await
    }

    async fn recent_articles(&self, limit: usize) -> Result<Vec<RecentArticle>> {
        let guard = self.recent_articles.lock().await;
        Ok(guard.iter().take(limit).cloned().collect())
    }

    async fn top_infobox(&self, hit: &SearchHit) -> Result<Option<ArticleInfobox>> {
        let Some(book) = self.db.get_book_by_slug(&hit.book_slug)? else {
            return Ok(None);
        };
        let prefix = format!("/content/{}/", urlencoding::encode(&book.slug));
        let clean_url = hit.url.split('#').next().unwrap_or(&hit.url).to_string();
        let Some(rel_path) = clean_url.strip_prefix(&prefix) else {
            return Ok(None);
        };
        let rel_path = rel_path.to_string();
        let hit_title = hit.title.clone();
        let archive = self.archives.get_or_open(&book).await?;

        tokio::task::spawn_blocking(move || -> Result<Option<ArticleInfobox>> {
            let Some(entry) = archive.get_entry_by_url(&rel_path)? else {
                return Ok(None);
            };
            let html = String::from_utf8_lossy(&entry.data);
            let sections = parse_and_merge_sections(&hit_title, &html);
            let Some(infobox) = sections.iter().find(|s| s.kind == ChunkKind::Infobox) else {
                return Ok(None);
            };
            let mut rows = Vec::new();
            for line in infobox.paragraphs.iter().flat_map(|p| p.lines()) {
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    let v = v.trim();
                    if !k.is_empty() && !v.is_empty() {
                        rows.push((k.to_string(), v.to_string()));
                    }
                }
                if rows.len() >= 10 {
                    break;
                }
            }
            if rows.is_empty() {
                return Ok(None);
            }
            let summary = sections
                .iter()
                .find(|s| s.kind == ChunkKind::Lead)
                .and_then(|s| s.paragraphs.first())
                .map(|p| truncate_snippet(p, 200));

            Ok(Some(ArticleInfobox {
                title: hit_title,
                summary,
                url: clean_url,
                rows,
            }))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("top_infobox task failed: {err}")))?
    }
}

#[async_trait]
impl AdminBackend for AppRuntime {
    async fn get_admin_password_hash(&self) -> Result<Option<String>> {
        self.db.get_admin_password_hash()
    }

    async fn set_admin_password_hash(&self, hash: &str) -> Result<()> {
        self.db.set_admin_password_hash(hash)
    }

    async fn reader_require_auth(&self) -> Result<bool> {
        self.db.is_reader_auth_required()
    }

    async fn set_reader_require_auth(&self, required: bool) -> Result<()> {
        self.db.set_reader_auth_required(required)
    }

    async fn webhook_url(&self) -> Result<Option<String>> {
        self.db.get_webhook_url()
    }

    async fn set_webhook_url(&self, url: Option<&str>) -> Result<()> {
        self.db.set_webhook_url(url)
    }

    async fn list_mcp_tokens(&self) -> Result<Vec<McpTokenRecord>> {
        let records = self.db.list_mcp_tokens()?;
        Ok(records
            .into_iter()
            .map(|r| McpTokenRecord {
                id: r.id.to_string(),
                name: r.name,
                prefix: r.token_prefix,
                created_at: r.created_at,
                last_used_at: r.last_used_at,
            })
            .collect())
    }

    async fn create_mcp_token(
        &self,
        name: &str,
        token_hash: &str,
        prefix: &str,
    ) -> Result<McpTokenRecord> {
        if name.trim().is_empty() {
            return Err(ZimtoniteError::Validation(
                "MCP token name must not be empty".to_string(),
            ));
        }
        let rec = DbMcpTokenRecord {
            id: Uuid::new_v4(),
            name: name.trim().to_string(),
            token_hash: token_hash.to_string(),
            token_prefix: prefix.to_string(),
            created_at: Utc::now(),
            last_used_at: None,
        };
        self.db.create_mcp_token(&rec)?;
        Ok(McpTokenRecord {
            id: rec.id.to_string(),
            name: rec.name,
            prefix: rec.token_prefix,
            created_at: rec.created_at,
            last_used_at: rec.last_used_at,
        })
    }

    async fn revoke_mcp_token(&self, id: &str) -> Result<bool> {
        let uuid = Uuid::parse_str(id).map_err(|err| {
            ZimtoniteError::Validation(format!("invalid MCP token ID '{id}': {err}"))
        })?;
        self.db.revoke_mcp_token(uuid)
    }

    async fn verify_mcp_token_hash(&self, token_hash: &str) -> Result<bool> {
        let Some(rec) = self.db.find_mcp_token_by_hash(token_hash)? else {
            return Ok(false);
        };
        let _ = self.db.touch_mcp_token_last_used(rec.id, Utc::now());
        Ok(true)
    }

    async fn set_allow_scripts(&self, slug: &str, allow: bool) -> Result<BookRecord> {
        let book = self
            .db
            .get_book_by_slug(slug)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{slug}'")))?;
        self.db.set_book_allow_scripts(book.id, allow)?;
        self.db
            .get_book_by_id(book.id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{slug}'")))
    }

    async fn start_index_job(
        &self,
        slug: &str,
        provider_id: Option<&str>,
        reindex: bool,
    ) -> Result<JobRecord> {
        self.start_index_job_with_mode(slug, provider_id, JobMode::Full, reindex)
            .await
    }

    async fn start_index_job_with_mode(
        &self,
        slug: &str,
        provider_id: Option<&str>,
        mode: JobMode,
        reindex: bool,
    ) -> Result<JobRecord> {
        let book = self
            .db
            .get_book_by_slug(slug)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{slug}'")))?;

        let requested_provider = match mode {
            JobMode::KeywordOnly => None,
            JobMode::Full | JobMode::SemanticOnly => provider_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        };

        if mode == JobMode::SemanticOnly && requested_provider.is_none() {
            return Err(ZimtoniteError::Validation(
                "semantic indexing requires an embedding provider".to_string(),
            ));
        }

        if let Some(ref pid) = requested_provider {
            if self.db.get_provider(pid)?.is_none() {
                return Err(ZimtoniteError::NotFound(format!(
                    "embedding provider '{pid}'"
                )));
            }
        }

        let controls = self.job_controls.lock().await;
        let existing_jobs = self.db.list_jobs(Some(book.id), None)?;
        for j in &existing_jobs {
            if controls.contains_key(&j.id)
                && j.mode.overlaps(mode)
                && matches!(j.status, JobStatus::Running | JobStatus::Queued)
            {
                return Err(ZimtoniteError::Conflict(format!(
                    "{} indexing job {} is already active for '{}'",
                    j.mode, j.id, book.slug
                )));
            }
        }
        drop(controls);

        if reindex {
            for j in &existing_jobs {
                if j.mode.overlaps(mode)
                    && matches!(
                        j.status,
                        JobStatus::Queued | JobStatus::Running | JobStatus::Paused
                    )
                {
                    let _ = self.db.update_job_status(
                        j.id,
                        JobStatus::Cancelled,
                        Some("superseded by reindex"),
                    );
                }
            }
        }

        let job = if !reindex {
            if let Some(mut resumable) = existing_jobs.into_iter().find(|j| {
                j.mode == mode
                    && matches!(
                        j.status,
                        JobStatus::Queued | JobStatus::Running | JobStatus::Paused
                    )
            }) {
                resumable.status = JobStatus::Queued;
                if requested_provider.is_some() {
                    resumable.provider_id = requested_provider.clone();
                }
                resumable.updated_at = Utc::now();
                self.db.update_job(&resumable)?;
                resumable
            } else {
                create_initial_job(&self.db, &book, mode, requested_provider.as_deref())?
            }
        } else {
            create_initial_job(&self.db, &book, mode, requested_provider.as_deref())?
        };

        self.spawn_index_runner(book, job.clone(), false).await?;
        Ok(job)
    }

    async fn delete_book(&self, slug: &str) -> Result<DeleteBookReport> {
        let book = self
            .db
            .get_book_by_slug(slug)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{slug}'")))?;

        let jobs = self.db.list_jobs(Some(book.id), None)?;
        let mut running = Vec::new();
        {
            let controls = self.job_controls.lock().await;
            for j in &jobs {
                if let Some(ctrl) = controls.get(&j.id) {
                    ctrl.cancel();
                    running.push(j.id);
                }
            }
        }
        // The runner only notices the cancel at its next control check, and until
        // it returns it may still write spool/staging files or promote an index.
        // Deleting files underneath it would leave orphans, so wait for it.
        if !wait_for_jobs_to_stop(&self.job_controls, &running, DELETE_JOB_STOP_TIMEOUT).await {
            return Err(ZimtoniteError::Conflict(format!(
                "indexing job for '{slug}' is still stopping; try deleting again shortly"
            )));
        }

        let bytes_reclaimed = self.estimate_book_reclaim_bytes(slug).await?;
        self.archives.evict(&book.slug).await;
        self.index_cache.write().await.remove(&book.slug);

        let zim_path = self.config.zims_dir.join(&book.filename);
        if zim_path.exists() {
            std::fs::remove_file(&zim_path)?;
        }
        let active_dir = book_index_dir(&self.config.indexes_dir, &book.slug);
        if active_dir.exists() {
            std::fs::remove_dir_all(&active_dir)?;
        }
        let staging_dir = book_staging_dir(&self.config.indexes_dir, &book.slug);
        if staging_dir.exists() {
            std::fs::remove_dir_all(&staging_dir)?;
        }
        for j in &jobs {
            let _ = crate::index::delete_spool(&self.config.spool_dir, j.id);
        }

        self.db.delete_book(book.id)?;
        Ok(DeleteBookReport {
            slug: book.slug,
            bytes_reclaimed,
        })
    }

    async fn estimate_book_reclaim_bytes(&self, slug: &str) -> Result<u64> {
        let book = self
            .db
            .get_book_by_slug(slug)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{slug}'")))?;

        let zim_bytes = file_size_or_zero(&self.config.zims_dir.join(&book.filename));
        let index_bytes = dir_size_bytes(&book_index_dir(&self.config.indexes_dir, &book.slug))
            + dir_size_bytes(&book_staging_dir(&self.config.indexes_dir, &book.slug));
        let jobs = self.db.list_jobs(Some(book.id), None)?;
        let spool_bytes = job_spool_bytes(&self.config.spool_dir, &jobs);
        Ok(zim_bytes + index_bytes + spool_bytes)
    }

    async fn rescan_zims(&self) -> Result<RescanReport> {
        let report = self.rescan_zims_sync()?;
        for slug in &report.updated {
            self.archives.evict(slug).await;
            self.index_cache.write().await.remove(slug);
        }
        Ok(report)
    }

    async fn export_index_bundle_stream(
        &self,
        slug: &str,
        parts: BundleParts,
    ) -> Result<tokio::sync::mpsc::Receiver<std::result::Result<Bytes, std::io::Error>>> {
        let book = self
            .db
            .get_book_by_slug(slug)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{slug}'")))?;
        let active_dir = book_index_dir(&self.config.indexes_dir, &book.slug);
        let has_tantivy = matches!(parts, BundleParts::All | BundleParts::Keyword)
            && active_dir.join(TANTIVY_SUBDIR).exists();
        let has_vectors = matches!(parts, BundleParts::All | BundleParts::Semantic)
            && active_dir.join(VECTORS_FILENAME).exists()
            && active_dir.join(MANIFEST_FILENAME).exists();
        if !has_tantivy && !has_vectors {
            return Err(ZimtoniteError::NotFound(format!(
                "no {} index artifacts available for '{}'",
                parts, book.slug
            )));
        }

        let indexes_dir = self.config.indexes_dir.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::task::spawn_blocking(move || {
            let mut writer = ChannelWriter::new(tx.clone());
            if let Err(err) = export_book_bundle(&indexes_dir, &book, &mut writer, parts) {
                let _ = tx.blocking_send(Err(std::io::Error::other(err.to_string())));
                return;
            }
            use std::io::Write;
            let _ = writer.flush();
        });
        Ok(rx)
    }

    async fn import_index_bundle_path(
        &self,
        slug: &str,
        bundle_path: &Path,
    ) -> Result<ImportBundleReport> {
        self.import_index_bundle_from_path(bundle_path, Some(slug))
            .await
    }

    async fn save_uploaded_zim(
        &self,
        filename: &str,
        upload_path: &std::path::Path,
    ) -> Result<BookRecord> {
        let clean_name = sanitize_zim_filename(filename)?;
        self.config.ensure_dirs()?;

        let target = self.config.zims_dir.join(&clean_name);
        let upload = upload_path.to_path_buf();
        let target_clone = target.clone();
        let meta = tokio::task::spawn_blocking(move || -> Result<_> {
            let archive = ZimArchive::open(&upload)?;
            let meta = archive.metadata()?.clone();
            let filtered_count = if archive.entry_count() > 0 {
                archive.count_article_entries()?
            } else {
                meta.article_count
            };
            drop(archive);
            if std::fs::rename(&upload, &target_clone).is_err() {
                // Upload buffer on another filesystem: copy, then drop the original.
                std::fs::copy(&upload, &target_clone)?;
                let _ = std::fs::remove_file(&upload);
            }
            let size = std::fs::metadata(&target_clone)?.len();
            Ok((meta, filtered_count, size))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("upload task failed: {err}")))??;

        let (zim_meta, filtered_count, size_bytes) = meta;
        let slug = pick_slug(&clean_name, &self.db.list_books()?);
        let existing_allow = self
            .db
            .get_book_by_slug(&slug)?
            .map(|b| b.allow_scripts)
            .unwrap_or(false);

        let book = self.db.upsert_book(&NewBook {
            slug: slug.clone(),
            filename: clean_name,
            title: zim_meta.title,
            language: zim_meta.language,
            description: zim_meta.description,
            snapshot_date: zim_meta.snapshot_date,
            article_count: filtered_count,
            size_bytes,
            uuid: zim_meta.uuid,
            allow_scripts: existing_allow,
        })?;
        self.archives.evict(&slug).await;
        self.index_cache.write().await.remove(&slug);
        Ok(book)
    }

    async fn queue_opds_download(&self, url: &str, title: Option<&str>) -> Result<JobRecord> {
        let trimmed = url.trim();
        if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
            return Err(ZimtoniteError::Validation(
                "download URL must start with http:// or https://".to_string(),
            ));
        }

        let raw_filename = trimmed
            .split('?')
            .next()
            .and_then(|u| u.rsplit('/').next())
            .filter(|s| !s.is_empty())
            .unwrap_or("download.zim");
        let filename = sanitize_zim_filename(raw_filename)?;
        let slug = pick_slug(&filename, &self.db.list_books()?);
        let display_title = title
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&slug)
            .to_string();

        // Never clobber a book that is already in the library: upsert_book would
        // reset its catalog row at once, and the download would then replace the
        // ZIM its index points to. Only a placeholder row from an earlier failed
        // download may be reused.
        let mut active = self.active_downloads.lock().await;
        let existing = self.db.get_book_by_slug(&slug)?;
        check_download_target(
            &slug,
            existing.as_ref(),
            self.config.zims_dir.join(&filename).exists(),
            active.contains(&slug),
        )?;
        active.insert(slug.clone());
        drop(active);

        let book = match self.db.upsert_book(&NewBook {
            slug: slug.clone(),
            filename: filename.clone(),
            title: display_title,
            language: String::new(),
            description: format!("Downloading from {trimmed}"),
            snapshot_date: String::new(),
            article_count: 0,
            size_bytes: 0,
            uuid: format!("{PENDING_DOWNLOAD_UUID_PREFIX}{}", Uuid::new_v4()),
            allow_scripts: false,
        }) {
            Ok(book) => book,
            Err(err) => {
                self.active_downloads.lock().await.remove(&slug);
                return Err(err);
            }
        };

        let now = Utc::now();
        let job = JobRecord {
            id: Uuid::new_v4(),
            book_id: book.id,
            book_slug: book.slug.clone(),
            mode: JobMode::Full,
            provider_id: None,
            stage: JobStage::Scan,
            status: JobStatus::Running,
            items_done: 0,
            items_total: 0,
            tokens_processed: 0,
            estimated_cost_usd: 0.0,
            spend_usd: 0.0,
            error_count: 0,
            retry_count: 0,
            last_error: None,
            checkpoint: None,
            created_at: now,
            updated_at: now,
            completed_at: None,
        };
        self.db.create_job(&job)?;
        self.db.append_job_log(
            job.id,
            "info",
            Some(JobStage::Scan),
            &format!("queued ZIM download from {trimmed}"),
        )?;

        let db = self.db.clone();
        let zims_dir = self.config.zims_dir.clone();
        let events_tx = self.job_events_tx.clone();
        let url_owned = trimmed.to_string();
        let mut bg_job = job.clone();
        let active_downloads = Arc::clone(&self.active_downloads);
        let download_slug = slug.clone();

        tokio::spawn(async move {
            let outcome = download_zim_to_dir(
                &url_owned,
                &zims_dir,
                &filename,
                &db,
                &mut bg_job,
                &events_tx,
            )
            .await;
            if let Err(err) = outcome {
                bg_job.status = JobStatus::Failed;
                bg_job.error_count += 1;
                bg_job.last_error = Some(err.to_string());
                bg_job.completed_at = Some(Utc::now());
                bg_job.updated_at = Utc::now();
                let _ = db.update_job(&bg_job);
                let _ = db.append_job_log(
                    bg_job.id,
                    "error",
                    Some(JobStage::Scan),
                    &format!("download failed: {err}"),
                );
            }
            active_downloads.lock().await.remove(&download_slug);
        });

        Ok(job)
    }

    async fn list_jobs(&self) -> Result<Vec<JobRecord>> {
        self.db.list_jobs(None, None)
    }

    async fn get_job(&self, id: Uuid) -> Result<Option<JobRecord>> {
        self.db.get_job(id)
    }

    async fn pause_job(&self, id: Uuid) -> Result<JobRecord> {
        let job = self
            .db
            .get_job(id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("job '{id}'")))?;

        if let Some(ctrl) = self.job_controls.lock().await.get(&id) {
            ctrl.pause();
        }
        if matches!(job.status, JobStatus::Queued | JobStatus::Running) {
            self.db
                .update_job_status(id, JobStatus::Paused, Some("paused by user"))?;
        }
        self.db
            .get_job(id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("job '{id}'")))
    }

    async fn resume_job(&self, id: Uuid) -> Result<JobRecord> {
        let mut job = self
            .db
            .get_job(id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("job '{id}'")))?;

        if !matches!(job.status, JobStatus::Paused | JobStatus::Queued) {
            return Err(ZimtoniteError::Conflict(format!(
                "job '{id}' cannot be resumed from status '{}'",
                job.status
            )));
        }

        if let Some(ctrl) = self.job_controls.lock().await.get(&id) {
            ctrl.resume();
            return Ok(job);
        }

        let book = self
            .db
            .get_book_by_id(job.book_id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book id {}", job.book_id)))?;

        job.status = JobStatus::Queued;
        job.last_error = None;
        job.updated_at = Utc::now();
        self.db.update_job(&job)?;
        self.spawn_index_runner(book, job.clone(), true).await?;
        Ok(job)
    }

    async fn cancel_job(&self, id: Uuid) -> Result<JobRecord> {
        let job = self
            .db
            .get_job(id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("job '{id}'")))?;

        let had_active_control = {
            let controls = self.job_controls.lock().await;
            if let Some(ctrl) = controls.get(&id) {
                ctrl.cancel();
                true
            } else {
                false
            }
        };

        if !had_active_control {
            let staging = book_staging_dir(&self.config.indexes_dir, &job.book_slug);
            if staging.exists() {
                let _ = std::fs::remove_dir_all(&staging);
            }
            let _ = crate::index::delete_spool(&self.config.spool_dir, id);
        }

        if !matches!(
            job.status,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
        ) {
            self.db
                .update_job_status(id, JobStatus::Cancelled, Some("cancelled by user"))?;
        }

        self.db
            .get_job(id)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("job '{id}'")))
    }

    async fn get_job_log(&self, id: Uuid) -> Result<String> {
        let entries = self.db.list_job_logs(id, None)?;
        let mut out = String::new();
        for entry in entries {
            let stage = entry
                .stage
                .map(|s| s.as_str().to_string())
                .unwrap_or_else(|| "-".to_string());
            out.push_str(&format!(
                "[{}] [{}] ({}) {}\n",
                entry.created_at.to_rfc3339(),
                entry.level,
                stage,
                entry.message
            ));
        }
        Ok(out)
    }

    fn subscribe_job_events(&self, _id: Uuid) -> broadcast::Receiver<JobProgressEvent> {
        self.job_events_tx.subscribe()
    }

    async fn job_cost_breakdown(&self, job: &JobRecord) -> Option<CostBreakdown> {
        let provider = job
            .provider_id
            .as_deref()
            .and_then(|pid| self.db.get_provider(pid).ok().flatten());
        let ckpt: crate::index::JobCheckpoint = job
            .checkpoint
            .as_deref()
            .and_then(|raw| serde_json::from_str(raw).ok())
            .unwrap_or_default();
        let model_hint = provider
            .as_ref()
            .map(|p| p.model.as_str())
            .unwrap_or("text-embedding-3-small");
        let quote = self.openrouter_pricing.quote_for_model(model_hint).await;
        let tokens_processed = job.tokens_processed.max(ckpt.tokens_processed_stage2);
        Some(build_cost_breakdown(
            tokens_processed,
            ckpt.tokens_estimated,
            job.spend_usd,
            job.estimated_cost_usd,
            provider.as_ref(),
            &quote,
        ))
    }

    async fn list_providers(&self) -> Result<Vec<ProviderConfig>> {
        self.db.list_providers()
    }

    async fn save_provider(&self, provider: ProviderConfig) -> Result<ProviderConfig> {
        if provider.name.trim().is_empty() {
            return Err(ZimtoniteError::Validation(
                "provider name must not be empty".to_string(),
            ));
        }
        if provider.base_url.trim().is_empty() {
            return Err(ZimtoniteError::Validation(
                "provider base_url must not be empty".to_string(),
            ));
        }
        if provider.model.trim().is_empty() {
            return Err(ZimtoniteError::Validation(
                "provider model must not be empty".to_string(),
            ));
        }
        if provider.dimensions == 0 {
            return Err(ZimtoniteError::Validation(
                "provider dimensions must be greater than zero".to_string(),
            ));
        }
        self.db.upsert_provider(&provider)?;
        Ok(provider)
    }

    async fn delete_provider(&self, id: &str) -> Result<bool> {
        self.db.delete_provider(id)
    }

    async fn test_provider(&self, provider: &ProviderConfig) -> Result<ProviderTestResult> {
        let client = create_embed_client(provider)?;
        client.test_connection().await
    }

    async fn test_provider_detailed(&self, provider: &ProviderConfig) -> ProviderTestReport {
        let online_fut = async {
            let client = create_embed_client(provider).map_err(|err| err.to_string())?;
            client
                .test_connection()
                .await
                .map_err(|err| err.to_string())
        };

        let batch_urls = provider.normalized_batch_urls();
        let batch_futs = batch_urls.into_iter().map(|url| {
            let endpoint_cfg = provider.with_base_url(&url);
            async move {
                match create_embed_client(&endpoint_cfg) {
                    Ok(client) => match client.test_connection().await {
                        Ok(res) => BatchEndpointProbe {
                            url,
                            ok: true,
                            latency_ms: Some(res.latency_ms),
                            dimensions: Some(res.dimensions),
                            error: None,
                        },
                        Err(err) => BatchEndpointProbe {
                            url,
                            ok: false,
                            latency_ms: None,
                            dimensions: None,
                            error: Some(err.to_string()),
                        },
                    },
                    Err(err) => BatchEndpointProbe {
                        url,
                        ok: false,
                        latency_ms: None,
                        dimensions: None,
                        error: Some(err.to_string()),
                    },
                }
            }
        });

        let (online, batch_endpoints) =
            tokio::join!(online_fut, futures::future::join_all(batch_futs));

        ProviderTestReport {
            online_url: provider.base_url.clone(),
            online,
            batch_endpoints,
        }
    }

    async fn debug_search(
        &self,
        query: &str,
        book: Option<&str>,
        k: usize,
    ) -> Result<DebugSearchComparison> {
        let k = k.clamp(1, 20);
        let kw_req = SearchQuery {
            query: query.to_string(),
            book: book.map(str::to_string),
            mode: SearchMode::Keyword,
            k,
        };
        let hy_req = SearchQuery {
            query: query.to_string(),
            book: book.map(str::to_string),
            mode: SearchMode::Hybrid,
            k,
        };

        let kw_dbg = self.search_engine.search_debug(&kw_req).await?;
        let hy_dbg = self.search_engine.search_debug(&hy_req).await?;

        let source_hits = if !hy_dbg.hits.is_empty() {
            &hy_dbg.hits
        } else {
            &kw_dbg.hits
        };

        let chunks = source_hits
            .iter()
            .map(|d| {
                let anchor = d.hit.url.split_once('#').map(|(_, frag)| {
                    urlencoding::decode(frag)
                        .map(|c| c.into_owned())
                        .unwrap_or_else(|_| frag.to_string())
                });
                ExtractedChunk {
                    pointer: d.pointer,
                    title: d.hit.title.clone(),
                    section_title: d.hit.section.clone(),
                    anchor,
                    breadcrumbs: d.hit.breadcrumb.clone(),
                    text: d.raw_text.clone(),
                }
            })
            .collect();

        Ok(DebugSearchComparison {
            keyword: SearchResponse {
                hits: kw_dbg.hits.into_iter().map(|d| d.hit).collect(),
                mode_used: kw_dbg.mode_used,
                fallback_reason: kw_dbg.fallback_reason,
                elapsed_ms: kw_dbg.elapsed_ms,
            },
            hybrid: SearchResponse {
                hits: hy_dbg.hits.into_iter().map(|d| d.hit).collect(),
                mode_used: hy_dbg.mode_used,
                fallback_reason: hy_dbg.fallback_reason,
                elapsed_ms: hy_dbg.elapsed_ms,
            },
            chunks,
        })
    }

    async fn system_info(&self) -> Result<SystemInfo> {
        let books = self.db.list_books()?;
        let jobs = self.db.list_jobs(None, None)?;
        let mut disk_usage = Vec::with_capacity(books.len());
        for book in &books {
            let zim_path = self.config.zims_dir.join(&book.filename);
            let zim_bytes = file_size_or_zero(&zim_path).max(book.size_bytes);
            let index_bytes = dir_size_bytes(&book_index_dir(&self.config.indexes_dir, &book.slug))
                + dir_size_bytes(&book_staging_dir(&self.config.indexes_dir, &book.slug));
            let book_jobs: Vec<JobRecord> = jobs
                .iter()
                .filter(|j| j.book_id == book.id)
                .cloned()
                .collect();
            let spool_bytes = job_spool_bytes(&self.config.spool_dir, &book_jobs);
            disk_usage.push(BookDiskUsage {
                slug: book.slug.clone(),
                title: book.title.clone(),
                zim_bytes,
                index_bytes,
                spool_bytes,
            });
        }

        let providers_cfg = self.db.list_providers()?;
        let mut providers = Vec::with_capacity(providers_cfg.len());
        for p in providers_cfg {
            let client = match create_embed_client(&p) {
                Ok(c) => c,
                Err(err) => {
                    providers.push(ProviderHealthSummary {
                        id: p.id,
                        name: p.name,
                        model: p.model,
                        healthy: false,
                        latency_ms: None,
                        message: Some(err.to_string()),
                    });
                    continue;
                }
            };
            match tokio::time::timeout(PROVIDER_HEALTH_TIMEOUT, client.test_connection()).await {
                Ok(Ok(res)) => providers.push(ProviderHealthSummary {
                    id: p.id,
                    name: p.name,
                    model: res.model,
                    healthy: res.reachable,
                    latency_ms: Some(res.latency_ms),
                    message: None,
                }),
                Ok(Err(err)) => providers.push(ProviderHealthSummary {
                    id: p.id,
                    name: p.name,
                    model: p.model,
                    healthy: false,
                    latency_ms: None,
                    message: Some(err.to_string()),
                }),
                Err(_) => providers.push(ProviderHealthSummary {
                    id: p.id,
                    name: p.name,
                    model: p.model,
                    healthy: false,
                    latency_ms: None,
                    message: Some("health check timed out".to_string()),
                }),
            }
        }

        Ok(SystemInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
            memory_rss_bytes: read_proc_rss_bytes(),
            disk_usage,
            providers,
        })
    }
}

#[async_trait]
impl McpBackend for AppRuntime {
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        self.search_engine.search(query).await
    }

    async fn read_chunk(
        &self,
        book_slug: Option<&str>,
        chunk_id: u64,
        max_tokens: usize,
        neighbors: u8,
        format: McpReadFormat,
    ) -> Result<Option<McpReadResult>> {
        let candidates = match book_slug {
            Some(slug) => match resolve_book_sync(&self.db, slug)? {
                Some(book) if book.index_status != IndexStatus::None => vec![book],
                _ => return Ok(None),
            },
            None => self
                .db
                .list_books()?
                .into_iter()
                .filter(|b| b.index_status != IndexStatus::None)
                .collect(),
        };

        for book in candidates {
            let Some(handle) = self.catalog.resolve_book_handle(&book).await? else {
                continue;
            };
            let pointers = handle.tantivy.lookup_pointers(&[chunk_id])?;
            let Some(pointer) = pointers.get(&chunk_id).copied() else {
                continue;
            };

            let archive = self.archives.get_or_open(&book).await?;
            let book_clone = book.clone();
            let result = tokio::task::spawn_blocking(move || -> Result<Option<McpReadResult>> {
                let Some(entry) = archive.get_entry_by_idx(pointer.entry_idx)? else {
                    return Ok(None);
                };
                let title = if !entry.title.trim().is_empty() {
                    entry.title.clone()
                } else {
                    entry.url.replace('_', " ")
                };
                let html = String::from_utf8_lossy(&entry.data);
                let mut chunks =
                    chunk_article_for_zim(&book_clone.uuid, pointer.entry_idx, &title, &html)?;
                let mut pos_opt = chunks.iter().position(|c| c.pointer.chunk_id == chunk_id);
                if pos_opt.is_none() && pointer.book_id != book_salt_from_zim_uuid(&book_clone.uuid)
                {
                    // Legacy v1 compatibility where `chunk_id` was salted by `pointer.book_id`.
                    let legacy = chunk_article(pointer.book_id, pointer.entry_idx, &title, &html)?;
                    if let Some(p) = legacy.iter().position(|c| c.pointer.chunk_id == chunk_id) {
                        chunks = legacy;
                        pos_opt = Some(p);
                    }
                }
                let Some(pos) = pos_opt else {
                    return Ok(None);
                };

                let target = &chunks[pos];
                let effective_budget = max_tokens.max(1);
                let effective_neighbors = neighbors.min(2) as usize;
                let (text, tokens, truncated) = match format {
                    McpReadFormat::Markdown => assemble_markdown_read_window(
                        &title,
                        &html,
                        &chunks,
                        pos,
                        effective_neighbors,
                        effective_budget,
                    ),
                    McpReadFormat::Plain => {
                        assemble_read_window(&chunks, pos, effective_neighbors, effective_budget)
                    }
                };
                let url = build_content_url(
                    &book_clone.slug,
                    &entry.full_url(),
                    target.anchor.as_deref(),
                );

                Ok(Some(McpReadResult {
                    id: format!("{}:{}", book_clone.slug, chunk_id),
                    book_slug: book_clone.slug,
                    snapshot_date: book_clone.snapshot_date,
                    title: target.title.clone(),
                    section: target.section_title.clone(),
                    breadcrumb: target.breadcrumbs.clone(),
                    url,
                    format,
                    text,
                    tokens,
                    truncated,
                }))
            })
            .await
            .map_err(|err| ZimtoniteError::Internal(format!("read_chunk task failed: {err}")))??;

            if result.is_some() {
                return Ok(result);
            }
        }

        Ok(None)
    }

    async fn read_article(
        &self,
        book_slug: &str,
        path: &str,
        section: Option<&str>,
        max_tokens: usize,
    ) -> Result<Option<McpArticleResult>> {
        let Some(book) = resolve_book_sync(&self.db, book_slug)? else {
            return Ok(None);
        };
        let archive = self.archives.get_or_open(&book).await?;
        let book_clone = book.clone();
        let path_owned = path.to_string();
        let section_owned = section.map(str::to_string);
        let budget = max_tokens.clamp(1, MAX_ARTICLE_MAX_TOKENS);

        tokio::task::spawn_blocking(move || -> Result<Option<McpArticleResult>> {
            let Some(entry) =
                resolve_article_entry_for_mcp(&archive, &book_clone.slug, &path_owned)?
            else {
                return Ok(None);
            };
            let mime_base = entry.mime_type.split(';').next().unwrap_or("").trim();
            if !mime_base.eq_ignore_ascii_case("text/html") {
                return Ok(None);
            }

            let title = if !entry.title.trim().is_empty() {
                entry.title.clone()
            } else {
                entry.url.replace('_', " ")
            };
            let html = String::from_utf8_lossy(&entry.data);
            let article = sanitize_article_markdown(&title, &html);
            let sections = article.section_titles();

            let (matched_section, anchor, rendered) = if let Some(query) = section_owned
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let Some((matched, md)) = article.render_section(query) else {
                    return Err(ZimtoniteError::Validation(format!(
                        "section '{query}' not found in '{title}'; available sections: {}",
                        sections.join(", ")
                    )));
                };
                (Some(matched.title.clone()), matched.anchor.clone(), md)
            } else {
                (None, None, article.render_markdown())
            };

            let (text, tokens, truncated) = truncate_markdown_to_tokens(&rendered, budget);
            let url = build_content_url(&book_clone.slug, &entry.full_url(), anchor.as_deref());

            Ok(Some(McpArticleResult {
                book_slug: book_clone.slug,
                snapshot_date: book_clone.snapshot_date,
                title,
                url,
                section: matched_section,
                sections,
                text,
                tokens,
                truncated,
            }))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("read_article task failed: {err}")))?
    }

    async fn list_sources(&self) -> Result<Vec<BookRecord>> {
        self.db.list_books()
    }

    async fn verify_token_hash(&self, token_hash: &str) -> Result<bool> {
        AdminBackend::verify_mcp_token_hash(self, token_hash).await
    }
}

#[async_trait]
impl SearchService for AppRuntime {
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        self.search_engine.search(query).await
    }
}

#[async_trait]
impl EvalBackend for AppRuntime {
    async fn measure_reextract_ms(&self, hit: &SearchHit) -> Result<f64> {
        let Some(book) = self.db.get_book_by_slug(&hit.book_slug)? else {
            return Ok(0.0);
        };
        let Some(handle) = self.catalog.resolve_book_handle(&book).await? else {
            return Ok(0.0);
        };
        let pointers = handle.tantivy.lookup_pointers(&[hit.chunk_id])?;
        let Some(pointer) = pointers.get(&hit.chunk_id).copied() else {
            return Ok(0.0);
        };

        let started = Instant::now();
        let _ = self.reextractor.reextract(&book, &pointer).await?;
        Ok(started.elapsed().as_secs_f64() * 1000.0)
    }
}

fn select_read_window_indices(
    chunks: &[ExtractedChunk],
    target_pos: usize,
    neighbors: usize,
    max_tokens: usize,
) -> (Vec<usize>, bool, bool) {
    let target = &chunks[target_pos];
    let target_section = target.pointer.section_ord;
    let mut selected_indices = vec![target_pos];
    let mut current_tokens = usize::from(estimate_tokens(&target.text));

    if current_tokens > max_tokens {
        return (selected_indices, true, true);
    }

    let mut truncated = false;
    for dist in 1..=neighbors {
        if let Some(prev_idx) = target_pos.checked_sub(dist) {
            if chunks[prev_idx].pointer.section_ord == target_section {
                let candidate_tokens = usize::from(estimate_tokens(&chunks[prev_idx].text));
                if current_tokens + candidate_tokens <= max_tokens {
                    selected_indices.push(prev_idx);
                    current_tokens += candidate_tokens;
                } else {
                    truncated = true;
                }
            }
        }
        let next_idx = target_pos + dist;
        if next_idx < chunks.len() && chunks[next_idx].pointer.section_ord == target_section {
            let candidate_tokens = usize::from(estimate_tokens(&chunks[next_idx].text));
            if current_tokens + candidate_tokens <= max_tokens {
                selected_indices.push(next_idx);
                current_tokens += candidate_tokens;
            } else {
                truncated = true;
            }
        }
    }

    selected_indices.sort_unstable();
    (selected_indices, false, truncated)
}

fn assemble_read_window(
    chunks: &[ExtractedChunk],
    target_pos: usize,
    neighbors: usize,
    max_tokens: usize,
) -> (String, usize, bool) {
    let (selected_indices, single_overflow, truncated) =
        select_read_window_indices(chunks, target_pos, neighbors, max_tokens);
    if single_overflow {
        let (truncated_text, tok) = truncate_to_tokens(&chunks[target_pos].text, max_tokens);
        return (truncated_text, tok, true);
    }

    let combined = selected_indices
        .into_iter()
        .map(|i| chunks[i].text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let tokens = usize::from(estimate_tokens(&combined));
    if tokens > max_tokens {
        let (truncated_text, tok) = truncate_to_tokens(&combined, max_tokens);
        return (truncated_text, tok, true);
    }
    (combined, tokens, truncated)
}

fn assemble_markdown_read_window(
    title: &str,
    html: &str,
    chunks: &[ExtractedChunk],
    target_pos: usize,
    neighbors: usize,
    max_tokens: usize,
) -> (String, usize, bool) {
    let target = &chunks[target_pos];
    let (selected_indices, _, neighbor_truncated) =
        select_read_window_indices(chunks, target_pos, neighbors, max_tokens);

    let min_para_start = selected_indices
        .iter()
        .map(|&i| usize::from(chunks[i].pointer.para_start))
        .min()
        .unwrap_or(usize::from(target.pointer.para_start));
    let max_para_end = selected_indices
        .iter()
        .map(|&i| usize::from(chunks[i].pointer.para_end))
        .max()
        .unwrap_or(usize::from(target.pointer.para_end));

    let md_sections = sanitize_sections_for_chunks(title, html);
    if let Some(md_sec) = md_sections.get(usize::from(target.pointer.section_ord)) {
        if md_sec.kind == target.pointer.kind
            && min_para_start < max_para_end
            && max_para_end <= md_sec.md_paragraphs.len()
        {
            let sep = match md_sec.kind {
                ChunkKind::Infobox | ChunkKind::Table => "\n",
                ChunkKind::Lead | ChunkKind::Section => "\n\n",
            };
            let joined = md_sec.md_paragraphs[min_para_start..max_para_end].join(sep);
            let (text, tokens, md_truncated) = truncate_markdown_to_tokens(&joined, max_tokens);
            return (text, tokens, neighbor_truncated || md_truncated);
        }
    }

    assemble_read_window(chunks, target_pos, neighbors, max_tokens)
}

fn lookup_zim_entry_by_path(
    archive: &ZimArchive,
    book_slug: &str,
    raw_path: &str,
) -> Result<Option<crate::zim::ZimEntry>> {
    let no_frag = raw_path.split('#').next().unwrap_or(raw_path);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag).trim();
    let trimmed = no_query.trim_start_matches('/');
    let stripped = if let Some(rest) = trimmed.strip_prefix("content/") {
        let prefix = format!("{book_slug}/");
        rest.strip_prefix(&prefix).unwrap_or(rest)
    } else {
        trimmed
    };
    let clean = stripped.trim_start_matches('/');
    if clean.is_empty() {
        return Ok(None);
    }

    if let Some(entry) = archive.get_entry_by_url(clean)? {
        return Ok(Some(entry));
    }
    let underscored = clean.replace(' ', "_");
    if underscored != clean {
        if let Some(entry) = archive.get_entry_by_url(&underscored)? {
            return Ok(Some(entry));
        }
    }
    if clean.contains('%') {
        if let Ok(decoded) = urlencoding::decode(clean) {
            let dec_underscored = decoded.replace(' ', "_");
            if dec_underscored != clean && dec_underscored != underscored {
                if let Some(entry) = archive.get_entry_by_url(&dec_underscored)? {
                    return Ok(Some(entry));
                }
            }
        }
    }
    Ok(None)
}

fn resolve_article_entry_for_mcp(
    archive: &ZimArchive,
    book_slug: &str,
    raw_path: &str,
) -> Result<Option<crate::zim::ZimEntry>> {
    let Some(mut entry) = lookup_zim_entry_by_path(archive, book_slug, raw_path)? else {
        return Ok(None);
    };

    for _ in 0..4 {
        if entry.is_redirect() {
            let Some(target) = archive.resolve_redirect(entry.entry_idx)? else {
                return Ok(None);
            };
            entry = target;
            continue;
        }
        let mime_base = entry.mime_type.split(';').next().unwrap_or("").trim();
        if !mime_base.eq_ignore_ascii_case("text/html") {
            break;
        }
        let html = String::from_utf8_lossy(&entry.data);
        let Some(target_url) = extract_meta_refresh_target(&html) else {
            break;
        };
        if target_url.is_empty() {
            break;
        }
        let normalized_target = normalize_meta_refresh_path(&entry, &target_url);
        let Some(next) = lookup_zim_entry_by_path(archive, book_slug, &normalized_target)? else {
            break;
        };
        if next.entry_idx == entry.entry_idx {
            break;
        }
        entry = next;
    }

    Ok(Some(entry))
}

fn normalize_meta_refresh_path(base: &crate::zim::ZimEntry, target: &str) -> String {
    let trimmed = target.trim().trim_start_matches('/');
    let mut parts: Vec<&str> = Vec::new();
    let ns_prefix = format!("{}/", base.namespace as char);

    let seed = if let Some(idx) = base.url.rfind('/') {
        &base.url[..idx]
    } else {
        ""
    };
    let has_explicit_ns = trimmed.as_bytes().get(1) == Some(&b'/');
    if !has_explicit_ns && !seed.is_empty() {
        for seg in seed.split('/') {
            if !seg.is_empty() {
                parts.push(seg);
            }
        }
    }

    for seg in trimmed.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }

    let joined = parts.join("/");
    if joined.as_bytes().get(1) == Some(&b'/') {
        joined
    } else {
        format!("{ns_prefix}{joined}")
    }
}

fn truncate_to_tokens(text: &str, max_tokens: usize) -> (String, usize) {
    let mut out = String::new();
    for word in text.split_whitespace() {
        let candidate_len = if out.is_empty() {
            word.len()
        } else {
            out.len() + 1 + word.len()
        };
        let mut candidate = String::with_capacity(candidate_len);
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
        out = text.chars().take(max_chars).collect();
    }
    let tok = usize::from(estimate_tokens(&out));
    (out, tok)
}

fn resolve_book_sync(db: &Database, slug_or_filename: &str) -> Result<Option<BookRecord>> {
    if let Some(book) = db.get_book_by_slug(slug_or_filename)? {
        return Ok(Some(book));
    }
    let trimmed = slug_or_filename.trim();
    let books = db.list_books()?;
    Ok(books.into_iter().find(|b| {
        b.filename == trimmed
            || b.filename.strip_suffix(".zim") == Some(trimmed)
            || b.slug == trimmed
    }))
}

fn create_initial_job(
    db: &Database,
    book: &BookRecord,
    mode: JobMode,
    provider_id: Option<&str>,
) -> Result<JobRecord> {
    let now = Utc::now();
    let ckpt = JobCheckpoint {
        mode,
        stage: Some(JobStage::Scan),
        current_batch_size: 32,
        ..Default::default()
    };
    let job = JobRecord {
        id: Uuid::new_v4(),
        book_id: book.id,
        book_slug: book.slug.clone(),
        mode,
        provider_id: provider_id.map(str::to_string),
        stage: JobStage::Scan,
        status: JobStatus::Queued,
        items_done: 0,
        items_total: 0,
        tokens_processed: 0,
        estimated_cost_usd: 0.0,
        spend_usd: 0.0,
        error_count: 0,
        retry_count: 0,
        last_error: None,
        checkpoint: Some(serde_json::to_string(&ckpt)?),
        created_at: now,
        updated_at: now,
        completed_at: None,
    };
    db.create_job(&job)?;
    db.append_job_log(
        job.id,
        "info",
        Some(JobStage::Scan),
        &format!("queued indexing job for '{}'", book.slug),
    )?;
    Ok(job)
}

fn resolve_redirect_url(archive: &ZimArchive, first_target_idx: u32) -> Result<Option<String>> {
    let mut current = first_target_idx;
    for _ in 0..MAX_REDIRECT_HOPS {
        let Some(dir) = archive.get_dir_entry(current)? else {
            return Ok(None);
        };
        match dir.redirect_target() {
            Some(next) => current = next,
            None => return Ok(Some(dir.full_url())),
        }
    }
    Ok(None)
}

fn build_content_url(book_slug: &str, full_url: &str, anchor: Option<&str>) -> String {
    let encoded_book = urlencoding::encode(book_slug);
    let encoded_path = full_url
        .trim_start_matches('/')
        .split('/')
        .map(|seg| urlencoding::encode(seg).into_owned())
        .collect::<Vec<_>>()
        .join("/");
    let mut out = format!("/content/{encoded_book}/{encoded_path}");
    if let Some(frag) = anchor {
        if !frag.is_empty() {
            out.push('#');
            out.push_str(&urlencoding::encode(frag));
        }
    }
    out
}

fn truncate_snippet(text: &str, max_chars: usize) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.chars().count() <= max_chars {
        return normalized;
    }
    let mut cut: String = normalized
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    if let Some(last_space) = cut.rfind(' ') {
        if last_space > max_chars / 2 {
            cut.truncate(last_space);
        }
    }
    cut.push('…');
    cut
}

/// Returns the slug for `filename`, unique across `books`.
///
/// A file already in the catalog keeps its slug, so existing URLs and index
/// directories stay stable. A new file whose derived slug is taken by a
/// different file (e.g. `wiki.v2.zim` vs `wiki-v2.zim`) gets `-2`, `-3`, ...
fn pick_slug(filename: &str, books: &[BookRecord]) -> String {
    if let Some(book) = books.iter().find(|b| b.filename == filename) {
        return book.slug.clone();
    }
    let base = slug_from_filename(filename);
    if base.is_empty() || !books.iter().any(|b| b.slug == base) {
        return base;
    }
    (2_u32..)
        .map(|n| format!("{base}-{n}"))
        .find(|candidate| !books.iter().any(|b| &b.slug == candidate))
        .unwrap_or(base)
}

fn slug_from_filename(filename: &str) -> String {
    let stem = match filename.len().checked_sub(4) {
        Some(cut)
            if filename.is_char_boundary(cut) && filename[cut..].eq_ignore_ascii_case(".zim") =>
        {
            &filename[..cut]
        }
        _ => filename,
    };
    let mut out = String::with_capacity(stem.len());
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

fn sanitize_zim_filename(raw: &str) -> Result<String> {
    let basename = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| ZimtoniteError::Validation("invalid ZIM filename".to_string()))?;
    let mut cleaned = String::with_capacity(basename.len() + 4);
    for ch in basename.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            cleaned.push(ch);
        } else {
            cleaned.push('_');
        }
    }
    let cleaned = cleaned.trim_matches('.').to_string();
    if cleaned.is_empty() {
        return Err(ZimtoniteError::Validation(
            "ZIM filename must not be empty".to_string(),
        ));
    }
    if cleaned.to_ascii_lowercase().ends_with(".zim") {
        Ok(cleaned)
    } else {
        Ok(format!("{cleaned}.zim"))
    }
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Parses a comma-, semicolon-, or newline-delimited list of URLs, deduplicating in order.
pub fn parse_url_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for part in raw.split([',', ';', '\n', '\r']) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn env_batch_probe_interval() -> Option<Duration> {
    env_non_empty("ZIMTONITE_EMBED_BATCH_PROBE_SECS")
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map(Duration::from_secs)
}

fn env_index_threads() -> Option<usize> {
    env_non_empty("ZIMTONITE_INDEX_THREADS")
        .and_then(|s| s.parse::<usize>().ok())
        .map(|n| n.clamp(1, 32))
}

fn spawn_cli_pause_signal_handler(control: JobControl) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut sigterm) => {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = sigterm.recv() => {}
                    }
                }
                Err(_) => {
                    let _ = tokio::signal::ctrl_c().await;
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        eprintln!("\nreceived shutdown signal; pausing job and flushing checkpoint...");
        control.pause();
    })
}

struct ChannelWriter {
    tx: tokio::sync::mpsc::Sender<std::result::Result<Bytes, std::io::Error>>,
    buf: Vec<u8>,
}

impl ChannelWriter {
    fn new(tx: tokio::sync::mpsc::Sender<std::result::Result<Bytes, std::io::Error>>) -> Self {
        Self {
            tx,
            buf: Vec::with_capacity(64 * 1024),
        }
    }
}

impl std::io::Write for ChannelWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(data);
        if self.buf.len() >= 64 * 1024 {
            self.flush()?;
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let chunk = Bytes::from(std::mem::replace(
            &mut self.buf,
            Vec::with_capacity(64 * 1024),
        ));
        self.tx
            .blocking_send(Ok(chunk))
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "client disconnected"))
    }
}

fn file_size_or_zero(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    if !dir.exists() {
        return 0;
    }
    let mut total = 0_u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total += dir_size_bytes(&p);
        } else if let Ok(meta) = entry.metadata() {
            total += meta.len();
        }
    }
    total
}

fn job_spool_bytes(spool_dir: &Path, jobs: &[JobRecord]) -> u64 {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut total = 0_u64;
    for job in jobs {
        for candidate in [
            chunk_spool_path(spool_dir, job.id),
            vector_spool_path(spool_dir, job.id),
            crate::index::aliases_spool_path(spool_dir, job.id),
        ] {
            if seen.insert(candidate.clone()) {
                total += file_size_or_zero(&candidate);
            }
        }
    }
    total
}

async fn download_zim_to_dir(
    url: &str,
    zims_dir: &Path,
    filename: &str,
    db: &Database,
    job: &mut JobRecord,
    events_tx: &broadcast::Sender<JobProgressEvent>,
) -> Result<()> {
    use futures::StreamExt;
    use tokio::io::AsyncWriteExt;

    let part_path = zims_dir.join(format!("{filename}.part"));
    let final_path = zims_dir.join(filename);
    let existing_len = file_size_or_zero(&part_path);

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .build()?;
    let mut req = client.get(url);
    if existing_len > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
    }

    let resp = req.send().await?;
    let status = resp.status();
    if !status.is_success() {
        return Err(ZimtoniteError::Http(resp.error_for_status().unwrap_err()));
    }

    let append_mode = status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0;
    let total_bytes = resp
        .content_length()
        .map(|len| if append_mode { existing_len + len } else { len })
        .unwrap_or(0);

    let mut file = if append_mode {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&part_path)
            .await?
    } else {
        tokio::fs::File::create(&part_path).await?
    };

    let mut downloaded = if append_mode { existing_len } else { 0 };
    job.items_total = total_bytes;
    job.items_done = downloaded;
    db.update_job(job)?;

    let mut stream = resp.bytes_stream();
    let mut last_report = Instant::now();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;
        if last_report.elapsed() >= Duration::from_millis(500) {
            job.items_done = downloaded;
            job.updated_at = Utc::now();
            let _ = db.update_job(job);
            let _ = events_tx.send(JobProgressEvent {
                job_id: job.id,
                book_id: job.book_id,
                book_slug: job.book_slug.clone(),
                mode: job.mode,
                stage: job.stage,
                status: job.status,
                items_done: downloaded,
                items_total: total_bytes,
                rate_per_sec: 0.0,
                eta_seconds: None,
                tokens_processed: 0,
                spend_usd: 0.0,
                error_count: job.error_count,
                retry_count: job.retry_count,
                articles_processed: 0,
                total_html_articles: 0,
                indexed_articles: 0,
                chunks_processed: 0,
                tokens_estimated: 0,
                elapsed_secs: 0,
                rate_unit: "bytes/s".to_string(),
                message: Some("downloading ZIM archive".to_string()),
                timestamp: Utc::now(),
            });
            last_report = Instant::now();
        }
    }
    file.flush().await?;
    drop(file);

    let part_clone = part_path.clone();
    let final_clone = final_path.clone();
    let (meta, size_bytes) = tokio::task::spawn_blocking(move || -> Result<_> {
        let archive = ZimArchive::open(&part_clone)?;
        let meta = archive.metadata()?.clone();
        drop(archive);
        std::fs::rename(&part_clone, &final_clone)?;
        let size = std::fs::metadata(&final_clone)?.len();
        Ok((meta, size))
    })
    .await
    .map_err(|err| ZimtoniteError::Internal(format!("verify downloaded ZIM failed: {err}")))??;

    let slug = pick_slug(filename, &db.list_books()?);
    db.upsert_book(&NewBook {
        slug,
        filename: filename.to_string(),
        title: meta.title,
        language: meta.language,
        description: meta.description,
        snapshot_date: meta.snapshot_date,
        article_count: meta.article_count,
        size_bytes,
        uuid: meta.uuid,
        allow_scripts: false,
    })?;

    job.items_done = downloaded;
    job.items_total = downloaded;
    job.status = JobStatus::Completed;
    job.completed_at = Some(Utc::now());
    job.updated_at = Utc::now();
    db.update_job(job)?;
    db.append_job_log(
        job.id,
        "info",
        Some(JobStage::Scan),
        &format!("download complete ({size_bytes} bytes)"),
    )?;
    Ok(())
}

async fn send_job_webhook_if_configured(db: &Database, job: &JobRecord) {
    let Ok(Some(url)) = db.get_webhook_url() else {
        return;
    };
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
    else {
        return;
    };
    let payload = serde_json::json!({
        "job_id": job.id,
        "book_slug": job.book_slug,
        "stage": job.stage.as_str(),
        "status": job.status.as_str(),
        "tokens_processed": job.tokens_processed,
        "spend_usd": job.spend_usd,
        "last_error": job.last_error,
        "timestamp": Utc::now().to_rfc3339(),
    });
    if let Err(err) = client.post(&url).json(&payload).send().await {
        tracing::warn!(error = %err, "failed to deliver job webhook notification");
    }
}

/// Whether `provider` embeds with the adapter, model and dimensions an index was built with.
fn provider_matches_manifest(provider: &ProviderConfig, manifest: &IndexManifest) -> bool {
    provider.adapter == manifest.adapter
        && provider.model == manifest.model_id
        && provider.dimensions == manifest.dimensions
}

/// Picks the provider that embeds queries for a semantic index.
///
/// The provider recorded on the book wins, even if it no longer matches the
/// manifest: the search engine then refuses the query loudly. Without one
/// (no provider matched when the index was built or imported), any provider
/// matching the manifest is used, so adding or fixing a provider later is
/// enough and no re-import is needed.
fn select_query_provider<'a>(
    book_provider_id: Option<&str>,
    providers: &'a [ProviderConfig],
    manifest: &IndexManifest,
) -> Option<&'a ProviderConfig> {
    if let Some(recorded) = book_provider_id.and_then(|id| providers.iter().find(|p| p.id == id)) {
        return Some(recorded);
    }
    providers
        .iter()
        .find(|p| provider_matches_manifest(p, manifest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NormalizationKind, VectorQuantization};
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn provider(id: &str, model: &str, dims: u32) -> ProviderConfig {
        ProviderConfig {
            id: id.to_string(),
            name: id.to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://localhost:11434/v1".to_string(),
            batch_urls: Vec::new(),
            model: model.to_string(),
            dimensions: dims,
            api_key: None,
            is_cloud: false,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: None,
        }
    }

    fn manifest_for(model: &str, dims: u32) -> IndexManifest {
        IndexManifest {
            book_id: 1,
            book_slug: "book".to_string(),
            zim_uuid: "uuid".to_string(),
            chunker_version: CURRENT_CHUNKER_VERSION,
            adapter: ProviderAdapter::OpenAiCompatible,
            model_id: model.to_string(),
            dimensions: dims,
            quantization: VectorQuantization::I8,
            normalization: NormalizationKind::L2,
            query_prompt_format: String::new(),
            doc_prompt_format: String::new(),
            chunk_count: 1,
            not_found_threshold: 0.71,
            created_at: chrono::Utc::now(),
        }
    }

    #[test]
    fn query_provider_falls_back_to_one_matching_the_manifest() {
        let manifest = manifest_for("embeddinggemma-2:latest", 256);
        let providers = vec![
            provider("other", "embeddinggemma-2", 256),
            provider("match", "embeddinggemma-2:latest", 256),
        ];

        // No provider recorded on the book (none matched at import time).
        let picked = select_query_provider(None, &providers, &manifest).expect("match");
        assert_eq!(picked.id, "match");

        // A recorded provider wins, even when it no longer matches.
        let picked = select_query_provider(Some("other"), &providers, &manifest).expect("other");
        assert_eq!(picked.id, "other");

        // A recorded provider that was deleted falls back to a match.
        let picked = select_query_provider(Some("gone"), &providers, &manifest).expect("match");
        assert_eq!(picked.id, "match");

        // Nothing matches the model or the dimensions.
        let only_other = vec![
            provider("other", "embeddinggemma-2", 256),
            provider("wide", "embeddinggemma-2:latest", 768),
        ];
        assert!(select_query_provider(None, &only_other, &manifest).is_none());
    }

    #[tokio::test]
    async fn wait_for_jobs_to_stop_waits_for_runner_exit() {
        let controls: Arc<Mutex<HashMap<Uuid, JobControl>>> = Arc::default();
        let id = Uuid::new_v4();
        let (control, _token) = JobControl::new();
        controls.lock().await.insert(id, control);

        // Still registered: times out.
        assert!(!wait_for_jobs_to_stop(&controls, &[id], Duration::from_millis(150)).await);

        // Runner exits shortly after: wait succeeds.
        let c2 = Arc::clone(&controls);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            c2.lock().await.remove(&id);
        });
        assert!(wait_for_jobs_to_stop(&controls, &[id], Duration::from_secs(5)).await);
        assert!(wait_for_jobs_to_stop(&controls, &[], Duration::ZERO).await);
    }

    #[test]
    fn pick_slug_keeps_distinct_files_distinct() {
        let now = Utc::now();
        let book = |slug: &str, filename: &str| BookRecord {
            id: 0,
            slug: slug.to_string(),
            filename: filename.to_string(),
            title: String::new(),
            language: String::new(),
            description: String::new(),
            snapshot_date: String::new(),
            article_count: 0,
            size_bytes: 0,
            uuid: String::new(),
            index_status: IndexStatus::None,
            allow_scripts: false,
            chunker_version: None,
            provider_id: None,
            created_at: now,
            updated_at: now,
        };

        assert_eq!(slug_from_filename("Wiki.Zim"), "Wiki");
        assert_eq!(pick_slug("wiki.v2.zim", &[]), "wiki-v2");

        let books = vec![book("wiki-v2", "wiki.v2.zim")];
        // Same file keeps its slug; a colliding new file gets a suffix.
        assert_eq!(pick_slug("wiki.v2.zim", &books), "wiki-v2");
        assert_eq!(pick_slug("wiki-v2.zim", &books), "wiki-v2-2");

        let books = vec![
            book("wiki-v2", "wiki.v2.zim"),
            book("wiki-v2-2", "wiki-v2.zim"),
        ];
        assert_eq!(pick_slug("wiki v2.zim", &books), "wiki-v2-3");
        assert_eq!(pick_slug("wiki-v2.zim", &books), "wiki-v2-2");
    }

    #[test]
    fn download_refuses_to_overwrite_library_books() {
        let now = Utc::now();
        let mut book = BookRecord {
            id: 1,
            slug: "wiki".to_string(),
            filename: "wiki.zim".to_string(),
            title: "Wiki".to_string(),
            language: String::new(),
            description: String::new(),
            snapshot_date: String::new(),
            article_count: 10,
            size_bytes: 1,
            uuid: "real-uuid".to_string(),
            index_status: IndexStatus::Keyword,
            allow_scripts: false,
            chunker_version: None,
            provider_id: None,
            created_at: now,
            updated_at: now,
        };
        assert!(check_download_target("wiki", Some(&book), true, false).is_err());
        assert!(check_download_target("wiki", None, true, false).is_err());
        assert!(check_download_target("wiki", None, false, true).is_err());
        assert!(check_download_target("wiki", None, false, false).is_ok());

        // Retrying an earlier failed download reuses its placeholder row.
        book.uuid = format!("{PENDING_DOWNLOAD_UUID_PREFIX}x");
        assert!(check_download_target("wiki", Some(&book), false, false).is_ok());
        assert!(check_download_target("wiki", Some(&book), false, true).is_err());
    }

    #[test]
    fn stale_and_unindexed_books_are_not_searchable() {
        assert!(is_searchable_status(IndexStatus::Keyword));
        assert!(is_searchable_status(IndexStatus::Semantic));
        assert!(!is_searchable_status(IndexStatus::Stale));
        assert!(!is_searchable_status(IndexStatus::None));
    }

    fn real_wikipedia_zim_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("zims")
            .join("wikipedia_en_100_full_2026-11.zim")
    }

    #[test]
    fn seeds_providers_from_values_and_ignores_placeholder_gemini_key() {
        let dir = TempDir::new().expect("tempdir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let app = AppRuntime::open(cfg).expect("open app");

        // Ensure clean provider table regardless of host env.
        for p in app.db.list_providers().expect("list") {
            app.db.delete_provider(&p.id).expect("clear");
        }

        app.seed_providers_from_values(
            Some("http://127.0.0.1:11434/v1".to_string()),
            Vec::new(),
            Some("embeddinggemma-2:latest".to_string()),
            256,
            None,
            None,
            None,
            Some("your-gemini-api-key-here".to_string()),
        )
        .expect("seed");

        let providers = app.db.list_providers().expect("list seeded");
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].adapter, ProviderAdapter::OpenAiCompatible);
        assert_eq!(providers[0].dimensions, 256);
        assert!(providers[0].batch_urls.is_empty());
        assert_eq!(
            providers[0].query_prefix.as_deref(),
            Some("task: search result | query: ")
        );
    }

    #[test]
    fn seeds_batch_urls_and_overrides_without_mutating_db() {
        let urls =
            parse_url_list(" http://gpu1:11434/v1 , http://gpu2:11434/v1;\nhttp://gpu1:11434/v1\n");
        assert_eq!(
            urls,
            vec![
                "http://gpu1:11434/v1".to_string(),
                "http://gpu2:11434/v1".to_string(),
            ]
        );

        let dir = TempDir::new().expect("tempdir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let app = AppRuntime::open(cfg).expect("open app");
        for p in app.db.list_providers().expect("list") {
            app.db.delete_provider(&p.id).expect("clear");
        }

        app.seed_providers_from_values(
            Some("http://online:11434/v1".to_string()),
            urls.clone(),
            Some("embeddinggemma-2:latest".to_string()),
            256,
            None,
            None,
            None,
            None,
        )
        .expect("seed");

        let db_store = DbProviderStore::new(app.db.clone());
        let saved = db_store
            .get_provider("default-openai")
            .expect("get")
            .expect("provider");
        assert_eq!(saved.base_url, "http://online:11434/v1");
        assert_eq!(saved.batch_urls, urls);

        let overrides = BatchProviderOverrides {
            batch_urls: vec!["http://transient:11434/v1".to_string()],
            api_key: Some("secret-transient-key".to_string()),
            model: Some("google/embeddinggemma-2".to_string()),
        };
        let dbg_overrides = format!("{overrides:?}");
        assert!(!dbg_overrides.contains("secret-transient-key"));
        assert!(dbg_overrides.contains("[REDACTED]"));

        let override_store = BatchOverrideProviderStore {
            inner: Arc::new(db_store.clone()),
            overrides,
        };
        let overridden = override_store
            .get_provider("default-openai")
            .expect("get")
            .expect("provider");
        assert_eq!(overridden.base_url, "http://online:11434/v1");
        assert_eq!(
            overridden.batch_urls,
            vec!["http://transient:11434/v1".to_string()]
        );
        assert_eq!(overridden.api_key.as_deref(), Some("secret-transient-key"));
        assert_eq!(overridden.model, "google/embeddinggemma-2");

        // SQLite row was not mutated by the transient override.
        let reloaded = db_store
            .get_provider("default-openai")
            .expect("get")
            .expect("provider");
        assert_eq!(reloaded.batch_urls, urls);
        assert_eq!(reloaded.api_key, None);
        assert_eq!(reloaded.model, "embeddinggemma-2:latest");
    }

    #[tokio::test]
    async fn test_provider_detailed_probes_online_and_batch_urls() {
        use axum::{
            routing::{get, post},
            Json, Router,
        };
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let ok_addr = listener.local_addr().expect("addr");
        let app_mock = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(serde_json::json!({ "data": [{ "id": "embeddinggemma" }] })) }),
            )
            .route(
                "/v1/embeddings",
                post(|| async {
                    Json(serde_json::json!({
                        "data": [{ "embedding": vec![0.1_f32; 256], "index": 0 }],
                        "usage": { "total_tokens": 2 }
                    }))
                }),
            );
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app_mock).await;
        });

        // Reserve and immediately close a port so it refuses connections reliably.
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind closed");
        let down_addr = closed_listener.local_addr().expect("down addr");
        drop(closed_listener);

        let dir = TempDir::new().expect("tempdir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let runtime = AppRuntime::open(cfg).expect("open app");

        let provider = ProviderConfig {
            id: "test".to_string(),
            name: "Test".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: format!("http://{ok_addr}/v1"),
            batch_urls: vec![
                format!("http://{ok_addr}/v1"),
                format!("http://{down_addr}/v1"),
            ],
            model: "embeddinggemma".to_string(),
            dimensions: 256,
            api_key: None,
            is_cloud: false,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: None,
        };

        let report = runtime.test_provider_detailed(&provider).await;
        assert!(report.online.is_ok(), "online probe should succeed");
        assert_eq!(report.batch_endpoints.len(), 2);
        assert!(report.batch_endpoints[0].ok);
        assert!(!report.batch_endpoints[1].ok);
        assert!(report.batch_endpoints[1].error.is_some());

        server.abort();
    }

    fn write_synthetic_test_zim(path: &Path) {
        struct Entry<'a> {
            ns: u8,
            url: &'a str,
            title: &'a str,
            mime_idx: u16,
            data: &'a [u8],
            redirect_to: Option<u32>,
        }

        let airship_html = br#"<!DOCTYPE html><html><body><div class="mw-parser-output">
            <table class="infobox"><tbody>
              <tr><th colspan="2">Airship</th></tr>
              <tr><th scope="row">Category</th><td>Lighter-than-air aircraft</td></tr>
            </tbody></table>
            <p>An airship or dirigible balloon is a type of aerostat or lighter-than-air aircraft that can navigate through the air under its own power. Aerostats gain their lift from a lifting gas that is less dense than the surrounding air.</p>
            <h2 id="History">History</h2>
            <p>Early airships pioneered controlled flight across Europe in the late nineteenth century using hydrogen-filled envelopes and lightweight internal combustion engines for propulsion and steering.</p>
        </div></body></html>"#;

        let dirigible_html = br#"<!DOCTYPE html><html><body><div class="mw-parser-output">
            <p>Rigid airships maintain their aerodynamic shape with an internal metal framework surrounding multiple gas cells, allowing larger payloads and long-range oceanic crossings.</p>
        </div></body></html>"#;

        let entries = [
            Entry {
                ns: b'C',
                url: "Airship",
                title: "Airship",
                mime_idx: 0,
                data: airship_html,
                redirect_to: None,
            },
            Entry {
                ns: b'C',
                url: "Dirigible",
                title: "Dirigible",
                mime_idx: 0,
                data: dirigible_html,
                redirect_to: None,
            },
            Entry {
                ns: b'C',
                url: "Zeppelin",
                title: "Zeppelin",
                mime_idx: 0,
                data: b"",
                redirect_to: Some(0),
            },
            Entry {
                ns: b'M',
                url: "Date",
                title: "Date",
                mime_idx: 1,
                data: b"2026-11",
                redirect_to: None,
            },
            Entry {
                ns: b'M',
                url: "Language",
                title: "Language",
                mime_idx: 1,
                data: b"eng",
                redirect_to: None,
            },
            Entry {
                ns: b'M',
                url: "Title",
                title: "Title",
                mime_idx: 1,
                data: b"Mini Encyclopedia",
                redirect_to: None,
            },
        ];

        let mut out = vec![0u8; 80];
        let mime_list_pos = 80u64;
        for m in ["text/html", "text/plain"] {
            out.extend_from_slice(m.as_bytes());
            out.push(0);
        }
        out.push(0);

        let url_ptr_pos = out.len() as u64;
        let entry_count = entries.len() as u32;
        out.resize(out.len() + entries.len() * 8, 0);

        let title_ptr_pos = out.len() as u64;
        for i in 0..entry_count {
            out.extend_from_slice(&i.to_le_bytes());
        }

        let mut blobs: Vec<&[u8]> = Vec::new();
        let mut dir_offsets = Vec::with_capacity(entries.len());
        for entry in &entries {
            dir_offsets.push(out.len() as u64);
            if let Some(target) = entry.redirect_to {
                out.extend_from_slice(&0xffffu16.to_le_bytes());
                out.push(0);
                out.push(entry.ns);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&target.to_le_bytes());
            } else {
                let blob_idx = blobs.len() as u32;
                blobs.push(entry.data);
                out.extend_from_slice(&entry.mime_idx.to_le_bytes());
                out.push(0);
                out.push(entry.ns);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&blob_idx.to_le_bytes());
            }
            out.extend_from_slice(entry.url.as_bytes());
            out.push(0);
            out.extend_from_slice(entry.title.as_bytes());
            out.push(0);
        }

        for (i, off) in dir_offsets.iter().enumerate() {
            let p = url_ptr_pos as usize + i * 8;
            out[p..p + 8].copy_from_slice(&off.to_le_bytes());
        }

        let mut cluster_raw = Vec::new();
        let mut cur_off = (blobs.len() + 1) * 4;
        for b in &blobs {
            cluster_raw.extend_from_slice(&(cur_off as u32).to_le_bytes());
            cur_off += b.len();
        }
        cluster_raw.extend_from_slice(&(cur_off as u32).to_le_bytes());
        for b in &blobs {
            cluster_raw.extend_from_slice(b);
        }

        let cluster_ptr_pos = out.len() as u64;
        let cluster_pos = cluster_ptr_pos + 8;
        out.extend_from_slice(&cluster_pos.to_le_bytes());
        out.push(1); // uncompressed cluster
        out.extend_from_slice(&cluster_raw);

        let checksum_pos = out.len() as u64;
        out.extend_from_slice(&[0u8; 16]);

        out[0..4].copy_from_slice(&0x044d_495au32.to_le_bytes());
        out[4..6].copy_from_slice(&6u16.to_le_bytes());
        out[6..8].copy_from_slice(&3u16.to_le_bytes());
        out[8..24].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        out[24..28].copy_from_slice(&entry_count.to_le_bytes());
        out[28..32].copy_from_slice(&1u32.to_le_bytes());
        out[32..40].copy_from_slice(&url_ptr_pos.to_le_bytes());
        out[40..48].copy_from_slice(&title_ptr_pos.to_le_bytes());
        out[48..56].copy_from_slice(&cluster_ptr_pos.to_le_bytes());
        out[56..64].copy_from_slice(&mime_list_pos.to_le_bytes());
        out[64..68].copy_from_slice(&0u32.to_le_bytes());
        out[68..72].copy_from_slice(&u32::MAX.to_le_bytes());
        out[72..80].copy_from_slice(&checksum_pos.to_le_bytes());

        std::fs::write(path, out).expect("write synthetic zim");
    }

    #[tokio::test]
    async fn runtime_indexes_searches_reads_and_evals_synthetic_zim() {
        let dir = TempDir::new().expect("tempdir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        cfg.ensure_dirs().expect("dirs");
        let dest_zim = cfg.zims_dir.join("mini.zim");
        write_synthetic_test_zim(&dest_zim);

        let app = AppRuntime::open(cfg).expect("open app");
        let books = app.list_books().await.expect("list books");
        assert_eq!(books.len(), 1);
        let slug = books[0].slug.clone();
        assert_eq!(slug, "mini");
        assert_eq!(books[0].title, "Mini Encyclopedia");
        assert_eq!(books[0].snapshot_date, "2026-11");

        let main_url = ContentBackend::main_page_url(app.as_ref(), &slug)
            .await
            .expect("main_page_url");
        assert_eq!(main_url.as_deref(), Some("C/Airship"));
        let rand_url = ContentBackend::random_article_url(app.as_ref(), &slug)
            .await
            .expect("random_article_url")
            .expect("some random url");
        let entry = ContentBackend::get_entry(app.as_ref(), &slug, &rand_url)
            .await
            .expect("get_entry")
            .expect("entry exists");
        assert!(!entry.entry.data.is_empty());

        let job = app
            .run_index_headless(&slug, None, JobRunnerOptions::default())
            .await
            .expect("headless index");
        assert_eq!(job.status, JobStatus::Completed);

        let updated_book = LibraryBackend::get_book(app.as_ref(), &slug)
            .await
            .expect("get book")
            .expect("exists");
        assert_eq!(updated_book.index_status, IndexStatus::Keyword);

        let search_resp = LibraryBackend::search(
            app.as_ref(),
            &SearchQuery {
                query: "Airship".to_string(),
                book: Some(slug.clone()),
                mode: SearchMode::Keyword,
                k: 5,
            },
        )
        .await
        .expect("search");
        assert!(!search_resp.hits.is_empty());

        let first = &search_resp.hits[0];
        let infobox = LibraryBackend::top_infobox(app.as_ref(), first)
            .await
            .expect("top_infobox")
            .expect("infobox present");
        assert_eq!(infobox.title, "Airship");
        let reextract_ms = app.measure_reextract_ms(first).await.expect("measure");
        assert!(reextract_ms >= 0.0);

        let read = McpBackend::read_chunk(
            app.as_ref(),
            Some(&slug),
            first.chunk_id,
            1200,
            1,
            McpReadFormat::Markdown,
        )
        .await
        .expect("read_chunk markdown")
        .expect("chunk found");
        assert!(!read.text.is_empty());
        assert_eq!(read.format, McpReadFormat::Markdown);
        assert!(read.url.starts_with("/content/mini/"));

        let read_plain = McpBackend::read_chunk(
            app.as_ref(),
            Some(&slug),
            first.chunk_id,
            1200,
            1,
            McpReadFormat::Plain,
        )
        .await
        .expect("read_chunk plain")
        .expect("chunk found");
        assert!(!read_plain.text.is_empty());
        assert_eq!(read_plain.format, McpReadFormat::Plain);

        let full_article = McpBackend::read_article(app.as_ref(), &slug, &read.url, None, 3000)
            .await
            .expect("read_article full")
            .expect("article found");
        assert_eq!(full_article.title, "Airship");
        assert!(full_article.text.starts_with("# Airship"));
        assert!(!full_article.sections.is_empty());

        let sec_name = full_article
            .sections
            .iter()
            .find(|s| *s != "Introduction" && !s.starts_with("Infobox"))
            .cloned()
            .unwrap_or_else(|| "Introduction".to_string());
        let sec_article =
            McpBackend::read_article(app.as_ref(), &slug, &read.url, Some(&sec_name), 3000)
                .await
                .expect("read_article section")
                .expect("section found");
        assert_eq!(sec_article.section.as_deref(), Some(sec_name.as_str()));

        let missing_sec = McpBackend::read_article(
            app.as_ref(),
            &slug,
            &read.url,
            Some("NonexistentSectionXYZ"),
            3000,
        )
        .await;
        assert!(missing_sec.is_err());

        let dbg = app
            .debug_search("Airship", Some(&slug), 3)
            .await
            .expect("debug_search");
        assert!(!dbg.keyword.hits.is_empty());
        assert!(!dbg.chunks.is_empty());

        let sys = app.system_info().await.expect("system_info");
        assert_eq!(sys.disk_usage.len(), 1);
        assert!(sys.disk_usage[0].index_bytes > 0);
        assert_eq!(sys.disk_usage[0].spool_bytes, 0);
    }

    #[tokio::test]
    #[ignore = "full ZIM run; verified live"]
    async fn runtime_indexes_searches_reads_and_evals_real_zim_if_present() {
        let src_zim = real_wikipedia_zim_path();
        if !src_zim.exists() {
            eprintln!(
                "skipping runtime real ZIM test: {} missing",
                src_zim.display()
            );
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        cfg.ensure_dirs().expect("dirs");
        let dest_zim = cfg.zims_dir.join("wiki100.zim");
        std::fs::copy(&src_zim, &dest_zim).expect("copy zim");

        let app = AppRuntime::open(cfg).expect("open app");
        let books = app.list_books().await.expect("list books");
        assert_eq!(books.len(), 1);
        let slug = books[0].slug.clone();
        assert_eq!(slug, "wiki100");

        // ContentBackend: main page + random article + entry
        let main_url = ContentBackend::main_page_url(app.as_ref(), &slug)
            .await
            .expect("main_page_url");
        assert!(main_url.is_some());
        let rand_url = ContentBackend::random_article_url(app.as_ref(), &slug)
            .await
            .expect("random_article_url")
            .expect("some random url");
        let entry = ContentBackend::get_entry(app.as_ref(), &slug, &rand_url)
            .await
            .expect("get_entry")
            .expect("entry exists");
        assert!(!entry.entry.data.is_empty());

        // Keyword-only headless indexing
        let job = app
            .run_index_headless(&slug, None, JobRunnerOptions::default())
            .await
            .expect("headless index");
        assert_eq!(job.status, JobStatus::Completed);

        let updated_book = LibraryBackend::get_book(app.as_ref(), &slug)
            .await
            .expect("get book")
            .expect("exists");
        assert_eq!(updated_book.index_status, IndexStatus::Keyword);

        // Search + EvalBackend::measure_reextract_ms + McpBackend::read_chunk + debug_search
        let search_resp = LibraryBackend::search(
            app.as_ref(),
            &SearchQuery {
                query: "Airship".to_string(),
                book: Some(slug.clone()),
                mode: SearchMode::Keyword,
                k: 5,
            },
        )
        .await
        .expect("search");
        assert!(!search_resp.hits.is_empty());

        let first = &search_resp.hits[0];
        let reextract_ms = app.measure_reextract_ms(first).await.expect("measure");
        assert!(reextract_ms >= 0.0);

        let read = McpBackend::read_chunk(
            app.as_ref(),
            Some(&slug),
            first.chunk_id,
            1200,
            1,
            McpReadFormat::Markdown,
        )
        .await
        .expect("read_chunk")
        .expect("chunk found");
        assert!(!read.text.is_empty());
        assert!(read.url.starts_with("/content/wiki100/"));

        let dbg = app
            .debug_search("Airship", Some(&slug), 3)
            .await
            .expect("debug_search");
        assert!(!dbg.keyword.hits.is_empty());
        assert!(!dbg.chunks.is_empty());

        let sys = app.system_info().await.expect("system_info");
        assert_eq!(sys.disk_usage.len(), 1);
        assert!(sys.disk_usage[0].index_bytes > 0);
        assert_eq!(sys.disk_usage[0].spool_bytes, 0);
    }
}
