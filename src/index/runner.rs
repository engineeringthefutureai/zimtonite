//! Durable 5-stage indexing job runner with checkpoints, adaptive batching,
//! cost guards, moving-average rate/ETA, pause/resume/cancel, and SSE events.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, watch};
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::config::Config;
use crate::embed::EmbeddingClient;
use crate::error::{Result, ZimtoniteError};
use crate::index::batch_pool::BatchEndpointPool;
use crate::index::manifest::{
    book_index_dir, book_staging_dir, promote_staging_item, verify_manifest, write_manifest_atomic,
    TANTIVY_SUBDIR, VECTORS_FILENAME,
};
use crate::index::spool::{
    chunk_spool_path, delete_spool, read_aliases_spool, vector_spool_path, write_aliases_spool,
    SpoolChunkRecord, SpoolReader, SpoolWriter, VectorSpoolReader, VectorSpoolWriter,
};
use crate::index::tantivy_store::{TantivyBookIndex, DEFAULT_TANTIVY_HEAP_BYTES};
use crate::index::traits::{BookStore, ChunkSource, EmbedderFactory, JobStore, ProviderStore};
use crate::index::vector_store::VectorBookIndex;
use crate::types::{
    BookRecord, IndexManifest, IndexStatus, JobProgressEvent, JobRecord, JobStage, JobStatus,
    NormalizationKind, ProviderConfig, VectorQuantization, CURRENT_CHUNKER_VERSION,
};

/// Control signal delivered to an active indexing job via watch channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobControlSignal {
    /// Continue executing normally.
    Run,
    /// Checkpoint cleanly and pause execution.
    Pause,
    /// Abort execution and mark the job cancelled.
    Cancel,
}

/// Lightweight cancellation and pause token backed by a `tokio::sync::watch` channel.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    rx: watch::Receiver<JobControlSignal>,
}

/// Controller paired with [`CancellationToken`] for pausing, resuming, or cancelling a job.
#[derive(Debug, Clone)]
pub struct JobControl {
    tx: watch::Sender<JobControlSignal>,
}

impl JobControl {
    /// Creates a new running `(JobControl, CancellationToken)` pair.
    pub fn new() -> (Self, CancellationToken) {
        let (tx, rx) = watch::channel(JobControlSignal::Run);
        (Self { tx }, CancellationToken { rx })
    }

    /// Requests the job to checkpoint and pause.
    pub fn pause(&self) {
        let _ = self.tx.send(JobControlSignal::Pause);
    }

    /// Resumes a paused control signal back to `Run`.
    pub fn resume(&self) {
        let _ = self.tx.send(JobControlSignal::Run);
    }

    /// Requests immediate cancellation of the job.
    pub fn cancel(&self) {
        let _ = self.tx.send(JobControlSignal::Cancel);
    }

    /// Returns a [`CancellationToken`] observing this controller.
    pub fn token(&self) -> CancellationToken {
        CancellationToken {
            rx: self.tx.subscribe(),
        }
    }
}

impl Default for JobControl {
    fn default() -> Self {
        Self::new().0
    }
}

impl CancellationToken {
    /// Returns the current control signal.
    pub fn signal(&self) -> JobControlSignal {
        *self.rx.borrow()
    }

    /// Returns `true` if cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.signal() == JobControlSignal::Cancel
    }

    /// Returns `true` if pause was requested.
    pub fn is_paused(&self) -> bool {
        self.signal() == JobControlSignal::Pause
    }
}

/// Tunable configuration for [`JobRunner`].
#[derive(Debug, Clone)]
pub struct JobRunnerOptions {
    /// Number of articles between Tantivy commits and SQLite checkpoints in Stage 2.
    pub keyword_batch_articles: usize,
    /// Initial embedding batch size in Stage 3.
    pub initial_embed_batch_size: usize,
    /// Minimum batch size when backing off after provider errors.
    pub min_embed_batch_size: usize,
    /// Maximum batch size when scaling up during healthy throughput.
    pub max_embed_batch_size: usize,
    /// Maximum retry attempts per failed embedding batch before counting a failure.
    pub max_retries_per_batch: usize,
    /// Consecutive batch failures that trigger an automatic pause.
    pub max_consecutive_errors: usize,
    /// Base backoff duration in milliseconds before retrying failed embedding calls.
    pub base_backoff_ms: u64,
    /// Quantization format for usearch HNSW vector storage.
    pub quantization: VectorQuantization,
    /// Normalization strategy for vector storage.
    pub normalization: NormalizationKind,
    /// Default calibrated not-found threshold recorded in `IndexManifest`.
    pub not_found_threshold: f32,
    /// Whether cloud embedding cost has been confirmed by the operator.
    pub confirm_cost: bool,
    /// Optional hard USD spend cap that pauses Stage 3 if reached.
    pub max_cost_usd: Option<f64>,
    /// Force a fresh job instead of resuming a previous interrupted job.
    pub reindex: bool,
    /// Interval between health probes when batch embedding endpoints are down.
    pub batch_probe_interval: Duration,
    /// Optional cap on all-endpoints-down probe cycles before auto-pausing.
    ///
    /// `None` (default) waits and probes periodically indefinitely so jobs
    /// survive on-demand batch workers being offline for hours or days.
    pub max_unavailable_probe_rounds: Option<usize>,
}

impl Default for JobRunnerOptions {
    fn default() -> Self {
        Self {
            keyword_batch_articles: 500,
            initial_embed_batch_size: 32,
            min_embed_batch_size: 1,
            max_embed_batch_size: 128,
            max_retries_per_batch: 3,
            max_consecutive_errors: 5,
            base_backoff_ms: 250,
            quantization: VectorQuantization::I8,
            normalization: NormalizationKind::L2,
            not_found_threshold: 0.71,
            confirm_cost: false,
            max_cost_usd: None,
            reindex: false,
            batch_probe_interval: Duration::from_secs(60),
            max_unavailable_probe_rounds: None,
        }
    }
}

/// JSON checkpoint persisted inside [`JobRecord::checkpoint`] for crash/restart recovery.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobCheckpoint {
    /// Active stage when checkpoint was written.
    pub stage: Option<JobStage>,
    /// Stage 2: next ZIM entry index to process.
    pub next_entry_idx: u32,
    /// Stage 2: HTML articles processed so far.
    pub articles_processed: u64,
    /// Stage 2: articles that yielded at least one non-empty content chunk (excludes stubs).
    #[serde(default)]
    pub indexed_articles: u64,
    /// Stage 2: total HTML articles discovered in Stage 1.
    pub total_html_articles: u64,
    /// Stage 2: total chunks written to Tantivy and temporary spool.
    pub chunks_spooled: u64,
    /// Stage 2: total tokens estimated across spooled chunks.
    pub tokens_estimated: u64,
    /// Stage 3: number of spooled chunks already embedded into `.vecs`.
    pub chunks_embedded: u64,
    /// Stage 3: current adaptive batch size.
    pub current_batch_size: usize,
    /// Whether cloud cost estimation was confirmed.
    pub cost_confirmed: bool,
    /// Whether Stage 2 already published keyword search live.
    pub keyword_activated: bool,
}

/// Exponential moving average throughput and ETA calculator.
#[derive(Debug, Clone)]
pub struct RateTracker {
    ema_rate: f64,
    alpha: f64,
    initialized: bool,
}

impl RateTracker {
    /// Creates a new moving-average tracker with smoothing factor `alpha` (e.g. `0.3`).
    pub fn new(alpha: f64) -> Self {
        Self {
            ema_rate: 0.0,
            alpha: alpha.clamp(0.05, 1.0),
            initialized: false,
        }
    }

    /// Records `items` completed over `elapsed` and returns the updated items/sec EMA.
    pub fn record(&mut self, items: u64, elapsed: Duration) -> f64 {
        let secs = elapsed.as_secs_f64().max(1e-6);
        let sample = items as f64 / secs;
        if !self.initialized {
            self.ema_rate = sample;
            self.initialized = true;
        } else {
            self.ema_rate = self.alpha * sample + (1.0 - self.alpha) * self.ema_rate;
        }
        self.ema_rate
    }

    /// Returns the current moving-average throughput in items/sec.
    pub fn rate(&self) -> f64 {
        self.ema_rate
    }

    /// Estimates remaining seconds for `total - done` items at the current rate.
    pub fn eta_seconds(&self, done: u64, total: u64) -> Option<u64> {
        if !self.initialized || self.ema_rate <= 1e-6 || total <= done {
            return None;
        }
        let remaining = (total - done) as f64;
        Some((remaining / self.ema_rate).ceil() as u64)
    }
}

/// Orchestrates the durable 5-stage indexing pipeline for a book.
pub struct JobRunner {
    config: Config,
    books: Arc<dyn BookStore>,
    jobs: Arc<dyn JobStore>,
    providers: Arc<dyn ProviderStore>,
    embedders: Arc<dyn EmbedderFactory>,
    progress_tx: broadcast::Sender<JobProgressEvent>,
    options: JobRunnerOptions,
}

impl JobRunner {
    /// Creates a new [`JobRunner`] with an internal SSE broadcast channel.
    pub fn new(
        config: Config,
        books: Arc<dyn BookStore>,
        jobs: Arc<dyn JobStore>,
        providers: Arc<dyn ProviderStore>,
        embedders: Arc<dyn EmbedderFactory>,
        options: JobRunnerOptions,
    ) -> Self {
        let (progress_tx, _) = broadcast::channel(256);
        Self {
            config,
            books,
            jobs,
            providers,
            embedders,
            progress_tx,
            options,
        }
    }

    /// Subscribes to live [`JobProgressEvent`] updates for SSE streaming.
    pub fn subscribe(&self) -> broadcast::Receiver<JobProgressEvent> {
        self.progress_tx.subscribe()
    }

    /// Returns a clone of the broadcast sender for external SSE relays.
    pub fn progress_sender(&self) -> broadcast::Sender<JobProgressEvent> {
        self.progress_tx.clone()
    }

    /// Executes or resumes the 5-stage indexing pipeline for `book_query`.
    pub async fn run(
        &self,
        book_query: &str,
        provider_override: Option<&str>,
        source: Arc<dyn ChunkSource>,
        token: CancellationToken,
    ) -> Result<JobRecord> {
        self.config.ensure_dirs()?;

        let book = self
            .books
            .get_book(book_query)?
            .ok_or_else(|| ZimtoniteError::NotFound(format!("book '{book_query}' not found")))?;

        let requested_provider_id = provider_override
            .map(str::to_string)
            .or_else(|| book.provider_id.clone());

        let provider = match requested_provider_id.as_deref() {
            Some(pid) => {
                let p = self.providers.get_provider(pid)?.ok_or_else(|| {
                    ZimtoniteError::NotFound(format!("embedding provider '{pid}' not found"))
                })?;
                Some(p)
            }
            None => None,
        };

        let (mut job, mut ckpt) =
            self.load_or_create_job(&book, requested_provider_id.as_deref())?;
        if self.options.confirm_cost {
            ckpt.cost_confirmed = true;
        }

        job.status = JobStatus::Running;
        job.last_error = None;
        self.save_checkpoint(&mut job, &ckpt, None)?;

        let result = self
            .run_stages(
                &book,
                provider.as_ref(),
                source,
                &mut job,
                &mut ckpt,
                &token,
            )
            .await;

        if let Err(ref err) = result {
            job.status = JobStatus::Failed;
            job.error_count += 1;
            job.last_error = Some(err.to_string());
            let _ = self.save_checkpoint(&mut job, &ckpt, Some(err.to_string()));
            let _ = self
                .jobs
                .append_job_log(job.id, "error", &format!("job failed: {err}"));
        }

        result
    }

    fn load_or_create_job(
        &self,
        book: &BookRecord,
        provider_id: Option<&str>,
    ) -> Result<(JobRecord, JobCheckpoint)> {
        if !self.options.reindex {
            if let Some(existing) = self.jobs.find_resumable_job(book.id)? {
                let mut ckpt: JobCheckpoint = match existing.checkpoint.as_deref() {
                    Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw)?,
                    _ => JobCheckpoint::default(),
                };
                if ckpt.current_batch_size == 0 {
                    ckpt.current_batch_size = self.options.initial_embed_batch_size;
                }
                let _ = self.jobs.append_job_log(
                    existing.id,
                    "info",
                    &format!("resuming job from stage {}", existing.stage),
                );
                return Ok((existing, ckpt));
            }
        }

        let now = Utc::now();
        let ckpt = JobCheckpoint {
            stage: Some(JobStage::Scan),
            current_batch_size: self.options.initial_embed_batch_size,
            cost_confirmed: self.options.confirm_cost,
            ..Default::default()
        };
        let job = JobRecord {
            id: Uuid::new_v4(),
            book_id: book.id,
            book_slug: book.slug.clone(),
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
        self.jobs.create_job(&job)?;
        self.jobs.append_job_log(
            job.id,
            "info",
            &format!("created indexing job for '{}'", book.slug),
        )?;
        Ok((job, ckpt))
    }

    async fn run_stages(
        &self,
        book: &BookRecord,
        provider: Option<&ProviderConfig>,
        source: Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<JobRecord> {
        loop {
            if let Some(stopped) = self.check_control(job, ckpt, token)? {
                return Ok(stopped);
            }

            match job.stage {
                JobStage::Scan => {
                    if let Some(stopped) = self.stage_scan(provider, &source, job, ckpt, token)? {
                        return Ok(stopped);
                    }
                }
                JobStage::KeywordIndex => {
                    if let Some(stopped) = self.stage_keyword_index(
                        book,
                        provider.is_some(),
                        &source,
                        job,
                        ckpt,
                        token,
                    )? {
                        return Ok(stopped);
                    }
                }
                JobStage::Embed => {
                    let prov = provider.ok_or_else(|| {
                        ZimtoniteError::Index("stage Embed requires a provider".to_string())
                    })?;
                    if let Some(stopped) = self.stage_embed(prov, job, ckpt, token).await? {
                        return Ok(stopped);
                    }
                }
                JobStage::VectorIndex => {
                    let prov = provider.ok_or_else(|| {
                        ZimtoniteError::Index("stage VectorIndex requires a provider".to_string())
                    })?;
                    if let Some(stopped) = self.stage_vector_index(book, prov, job, ckpt, token)? {
                        return Ok(stopped);
                    }
                }
                JobStage::VerifyActivate => {
                    self.stage_verify_activate(book, provider, &source, job, ckpt)?;
                    return Ok(job.clone());
                }
            }
        }
    }

    fn stage_scan(
        &self,
        provider: Option<&ProviderConfig>,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let entry_count = source.entry_count();
        job.stage = JobStage::Scan;
        job.items_done = 0;
        job.items_total = u64::from(entry_count);
        ckpt.stage = Some(JobStage::Scan);
        self.save_checkpoint(job, ckpt, Some("scanning ZIM entries".into()))?;

        let mut aliases: HashMap<u32, Vec<String>> = HashMap::new();
        let mut html_articles = 0_u64;
        let mut total_html_bytes = 0_u64;
        let started = Instant::now();
        let mut tracker = RateTracker::new(0.3);

        for idx in 0..entry_count {
            if idx % 1000 == 0 {
                if let Some(stopped) = self.check_control(job, ckpt, token)? {
                    return Ok(Some(stopped));
                }
            }
            if let Some(meta) = source.entry_meta(idx)? {
                if let Some(target_idx) = meta.redirect_target {
                    if !meta.title.trim().is_empty() {
                        aliases.entry(target_idx).or_default().push(meta.title);
                    }
                } else if meta.is_html_article {
                    html_articles += 1;
                    total_html_bytes += meta.byte_len as u64;
                }
            }
        }

        let rate = tracker.record(u64::from(entry_count), started.elapsed());
        let estimated_tokens = (total_html_bytes / 4).max(html_articles * 50);
        let estimated_cost = match provider {
            Some(p) if p.is_cloud => {
                (estimated_tokens as f64 / 1_000_000.0) * p.cost_per_million_tokens.unwrap_or(0.0)
            }
            _ => 0.0,
        };

        write_aliases_spool(&self.config.spool_dir, job.id, &aliases)?;

        ckpt.total_html_articles = html_articles;
        ckpt.tokens_estimated = estimated_tokens;
        job.items_done = u64::from(entry_count);
        job.estimated_cost_usd = estimated_cost;
        self.emit_progress(job, rate, None, Some("scan completed".into()));

        if let Some(p) = provider {
            if p.is_cloud && !ckpt.cost_confirmed {
                let reason = format!(
                    "cloud embedding cost estimate ${estimated_cost:.4} (~{estimated_tokens} tokens) requires confirmation"
                );
                job.status = JobStatus::Paused;
                job.last_error = Some(reason.clone());
                self.save_checkpoint(job, ckpt, Some(reason.clone()))?;
                self.jobs.append_job_log(job.id, "warn", &reason)?;
                return Ok(Some(job.clone()));
            }
        }

        job.stage = JobStage::KeywordIndex;
        job.items_done = 0;
        job.items_total = u64::from(entry_count);
        ckpt.stage = Some(JobStage::KeywordIndex);
        self.save_checkpoint(job, ckpt, Some("starting keyword indexing".into()))?;
        Ok(None)
    }

    fn stage_keyword_index(
        &self,
        book: &BookRecord,
        has_provider: bool,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let entry_count = source.entry_count();
        let staging_dir = book_staging_dir(&self.config.indexes_dir, &book.slug);
        let staging_tantivy = staging_dir.join(TANTIVY_SUBDIR);

        if ckpt.next_entry_idx == 0 && staging_tantivy.exists() {
            std::fs::remove_dir_all(&staging_tantivy)?;
        }

        let tantivy = TantivyBookIndex::create_or_open(&staging_tantivy)?;
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES)?;

        let spool_path = chunk_spool_path(&self.config.spool_dir, job.id);
        let mut spool = SpoolWriter::open_for_resume(&spool_path, ckpt.chunks_spooled)?;
        let aliases = read_aliases_spool(&self.config.spool_dir, job.id)?;

        job.stage = JobStage::KeywordIndex;
        job.items_total = u64::from(entry_count);
        job.items_done = u64::from(ckpt.next_entry_idx);
        ckpt.stage = Some(JobStage::KeywordIndex);

        let batch_limit = self.options.keyword_batch_articles.max(1);
        let mut batch_articles = 0_usize;
        let mut batch_start = Instant::now();
        let mut tracker = RateTracker::new(0.3);

        let start_idx = ckpt.next_entry_idx;
        for entry_idx in start_idx..entry_count {
            if let Some(stopped) = self.check_control(job, ckpt, token)? {
                writer.commit()?;
                spool.flush()?;
                return Ok(Some(stopped));
            }

            if let Some(meta) = source.entry_meta(entry_idx)? {
                if meta.is_html_article && meta.redirect_target.is_none() {
                    let chunks = source.extract_chunks(book.id, entry_idx)?;
                    let entry_aliases = aliases.get(&entry_idx).map(Vec::as_slice).unwrap_or(&[]);
                    if !chunks.is_empty() {
                        ckpt.indexed_articles += 1;
                    }
                    for chunk in &chunks {
                        writer.add_chunk(chunk, entry_aliases)?;
                        spool.append(&SpoolChunkRecord::from(chunk))?;
                        ckpt.chunks_spooled += 1;
                    }
                    ckpt.articles_processed += 1;
                    batch_articles += 1;
                }
            }

            ckpt.next_entry_idx = entry_idx + 1;

            if batch_articles >= batch_limit {
                writer.commit()?;
                spool.flush()?;
                let rate = tracker.record(batch_articles as u64, batch_start.elapsed());
                batch_articles = 0;
                batch_start = Instant::now();

                job.items_done = u64::from(ckpt.next_entry_idx);
                let eta = tracker.eta_seconds(job.items_done, job.items_total);
                self.save_checkpoint_with_rate(job, ckpt, rate, eta, None)?;
            }
        }

        writer.commit()?;
        spool.flush()?;
        drop(writer);
        drop(tantivy);

        // Activate keyword search immediately before Stage 3 embeddings begin.
        let active_dir = book_index_dir(&self.config.indexes_dir, &book.slug);
        promote_staging_item(&staging_dir, &active_dir, TANTIVY_SUBDIR)?;
        ckpt.keyword_activated = true;
        self.books.update_book_index_state(
            book.id,
            IndexStatus::Keyword,
            Some(CURRENT_CHUNKER_VERSION),
            None,
        )?;
        self.books
            .update_book_article_count(book.id, ckpt.indexed_articles)?;
        self.jobs.append_job_log(
            job.id,
            "info",
            &format!(
                "stage 2 complete: {} content articles, {} chunks spooled; keyword search live",
                ckpt.indexed_articles, ckpt.chunks_spooled
            ),
        )?;

        if has_provider {
            job.stage = JobStage::Embed;
            job.items_done = 0;
            job.items_total = ckpt.chunks_spooled;
            ckpt.stage = Some(JobStage::Embed);
            self.save_checkpoint(job, ckpt, Some("keyword search activated".into()))?;
        } else {
            job.stage = JobStage::VerifyActivate;
            job.items_done = 0;
            job.items_total = 2;
            ckpt.stage = Some(JobStage::VerifyActivate);
            self.save_checkpoint(job, ckpt, Some("keyword indexing complete".into()))?;
        }
        Ok(None)
    }

    async fn stage_embed(
        &self,
        provider: &ProviderConfig,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let chunk_path = chunk_spool_path(&self.config.spool_dir, job.id);
        let vec_path = vector_spool_path(&self.config.spool_dir, job.id);

        let mut reader = SpoolReader::open(&chunk_path)?;
        let skipped = reader.skip(ckpt.chunks_embedded)?;
        if skipped != ckpt.chunks_embedded {
            return Err(ZimtoniteError::Index(format!(
                "spool truncated: checkpoint expected {} chunks, found {skipped}",
                ckpt.chunks_embedded
            )));
        }

        let mut vec_writer = VectorSpoolWriter::create_or_resume(
            &vec_path,
            provider.dimensions,
            ckpt.chunks_embedded,
        )?;

        let batch_urls = provider.effective_batch_urls();
        let mut endpoint_clients = Vec::with_capacity(batch_urls.len());
        for url in &batch_urls {
            let ep_cfg = provider.with_base_url(url.clone());
            let client = self.embedders.create_client(&ep_cfg).await?;
            endpoint_clients.push((url.clone(), client));
        }
        let mut pool = BatchEndpointPool::new(endpoint_clients, self.options.batch_probe_interval)?;

        job.stage = JobStage::Embed;
        job.items_total = ckpt.chunks_spooled;
        job.items_done = ckpt.chunks_embedded;
        ckpt.stage = Some(JobStage::Embed);
        let init_msg = if pool.endpoint_count() > 1 {
            format!(
                "embedding spooled chunks across {} endpoints",
                pool.endpoint_count()
            )
        } else {
            format!("embedding spooled chunks via {}", batch_urls[0])
        };
        self.jobs.append_job_log(job.id, "info", &init_msg)?;
        self.save_checkpoint(job, ckpt, Some(init_msg))?;

        let mut batch_size = ckpt.current_batch_size.clamp(
            self.options.min_embed_batch_size.max(1),
            self.options.max_embed_batch_size.max(1),
        );
        let mut consecutive_errors = 0_usize;
        let mut unavailable_rounds = 0_usize;
        let mut tracker = RateTracker::new(0.3);

        struct PendingBatch {
            seq: u64,
            records: Vec<SpoolChunkRecord>,
            texts: Vec<String>,
            tokens: u64,
        }
        struct CompletedBatch {
            records: Vec<SpoolChunkRecord>,
            vectors: Vec<Vec<f32>>,
            tokens: u64,
            elapsed: Duration,
        }
        struct InFlightResult {
            ep_idx: usize,
            ep_url: String,
            batch: PendingBatch,
            outcome: Result<Vec<Vec<f32>>>,
            retries_used: u64,
            elapsed: Duration,
        }

        let mut spool_eof = false;
        let mut next_seq_to_enqueue = 0_u64;
        let mut next_seq_to_commit = 0_u64;
        let mut pending: VecDeque<PendingBatch> = VecDeque::new();
        let mut completed: BTreeMap<u64, CompletedBatch> = BTreeMap::new();
        let mut in_flight: JoinSet<InFlightResult> = JoinSet::new();

        loop {
            if let Some(stopped) = self.check_control(job, ckpt, token)? {
                in_flight.abort_all();
                vec_writer.flush()?;
                return Ok(Some(stopped));
            }

            if let Some(cap) = self.options.max_cost_usd {
                if job.spend_usd >= cap {
                    in_flight.abort_all();
                    vec_writer.flush()?;
                    let reason = format!(
                        "paused: spend ${:.4} reached budget cap ${:.4}",
                        job.spend_usd, cap
                    );
                    job.status = JobStatus::Paused;
                    job.last_error = Some(reason.clone());
                    self.save_checkpoint(job, ckpt, Some(reason.clone()))?;
                    self.jobs.append_job_log(job.id, "warn", &reason)?;
                    return Ok(Some(job.clone()));
                }
            }

            // Probe any down endpoints whose backoff deadline has elapsed.
            for (_idx, url, probe_res) in pool.probe_due_endpoints().await {
                if let Ok(res) = probe_res {
                    if res.reachable {
                        let msg = format!("batch embedding endpoint online: {url}");
                        let _ = self.jobs.append_job_log(job.id, "info", &msg);
                        self.emit_progress(job, tracker.rate(), None, Some(msg));
                    }
                }
            }

            // Fill pending queue enough to saturate healthy endpoints without reading
            // far ahead into RAM.
            let target_buffer = pool.healthy_count().max(1);
            while !spool_eof && pending.len() < target_buffer {
                let batch = reader.read_batch(batch_size)?;
                if batch.is_empty() {
                    spool_eof = true;
                    break;
                }
                let texts: Vec<String> = batch.iter().map(format_chunk_for_embedding).collect();
                let tokens: u64 = batch
                    .iter()
                    .map(|r| u64::from(r.pointer.tokens.max(1)))
                    .sum();
                pending.push_back(PendingBatch {
                    seq: next_seq_to_enqueue,
                    records: batch,
                    texts,
                    tokens,
                });
                next_seq_to_enqueue += 1;
            }

            if pending.is_empty() && in_flight.is_empty() && completed.is_empty() {
                break;
            }

            // Dispatch pending batches concurrently across all healthy idle endpoints.
            while let Some(batch) = pending.front() {
                let _ = batch;
                let Some((ep_idx, ep_url, client)) = pool.acquire_idle_healthy() else {
                    break;
                };
                let batch = pending.pop_front().expect("checked front");
                let max_retries = self.options.max_retries_per_batch;
                let base_backoff_ms = self.options.base_backoff_ms;

                in_flight.spawn(async move {
                    let started = Instant::now();
                    let (outcome, retries_used) = embed_batch_with_transient_retries(
                        &client,
                        &batch.texts,
                        max_retries,
                        base_backoff_ms,
                    )
                    .await;
                    InFlightResult {
                        ep_idx,
                        ep_url,
                        batch,
                        outcome,
                        retries_used,
                        elapsed: started.elapsed(),
                    }
                });
            }

            // If nothing is in flight and all endpoints are currently down, wait until
            // the next probe deadline while staying responsive to Pause / Cancel.
            if in_flight.is_empty() && !pending.is_empty() && pool.healthy_count() == 0 {
                unavailable_rounds += 1;
                if self
                    .options
                    .max_unavailable_probe_rounds
                    .is_some_and(|max| unavailable_rounds >= max)
                {
                    let reason = format!(
                        "auto-paused after {} probe cycles with all batch endpoints unavailable: {}",
                        unavailable_rounds,
                        job.last_error.as_deref().unwrap_or("unreachable")
                    );
                    job.status = JobStatus::Paused;
                    job.last_error = Some(reason.clone());
                    self.save_checkpoint(job, ckpt, Some(reason.clone()))?;
                    self.jobs.append_job_log(job.id, "warn", &reason)?;
                    return Ok(Some(job.clone()));
                }

                let wait_secs = self.options.batch_probe_interval.as_secs().max(1);
                let msg = format!(
                    "all {} batch embedding endpoint(s) unavailable; waiting and probing every {}s",
                    pool.endpoint_count(),
                    wait_secs
                );
                if unavailable_rounds == 1 || unavailable_rounds % 10 == 0 {
                    let _ = self.jobs.append_job_log(job.id, "warn", &msg);
                }
                self.save_checkpoint_with_rate(job, ckpt, 0.0, None, Some(msg))?;

                let deadline = pool.earliest_probe_deadline().unwrap_or_else(|| {
                    tokio::time::Instant::now() + self.options.batch_probe_interval
                });
                loop {
                    if let Some(stopped) = self.check_control(job, ckpt, token)? {
                        vec_writer.flush()?;
                        return Ok(Some(stopped));
                    }
                    let now = tokio::time::Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let slice = (deadline - now).min(Duration::from_millis(100));
                    tokio::time::sleep(slice).await;
                }
                continue;
            }

            // Wait for the next completed or failed in-flight batch.
            let Some(joined) = in_flight.join_next().await else {
                continue;
            };
            let res = joined
                .map_err(|err| ZimtoniteError::Internal(format!("embed task panicked: {err}")))?;
            job.retry_count += res.retries_used;

            match res.outcome {
                Ok(vectors) => {
                    if vectors.len() != res.batch.records.len() {
                        pool.release_only(res.ep_idx);
                        return Err(ZimtoniteError::Embedding(format!(
                            "embedding batch size mismatch from {}: sent {}, received {}",
                            res.ep_url,
                            res.batch.records.len(),
                            vectors.len()
                        )));
                    }
                    for vec in &vectors {
                        if vec.len() != provider.dimensions as usize {
                            pool.release_only(res.ep_idx);
                            return Err(ZimtoniteError::ManifestMismatch(format!(
                                "provider {} returned {}-d vector, expected {}-d",
                                res.ep_url,
                                vec.len(),
                                provider.dimensions
                            )));
                        }
                    }

                    pool.release_success(res.ep_idx);
                    consecutive_errors = 0;
                    unavailable_rounds = 0;

                    completed.insert(
                        res.batch.seq,
                        CompletedBatch {
                            records: res.batch.records,
                            vectors,
                            tokens: res.batch.tokens,
                            elapsed: res.elapsed,
                        },
                    );

                    // Flush contiguous completed batches in strict sequence order so
                    // VectorSpoolWriter and SQLite checkpoints remain crash-safe.
                    let mut flushed_any = false;
                    let mut last_rate = tracker.rate();
                    while let Some(done_batch) = completed.remove(&next_seq_to_commit) {
                        for (rec, vec) in done_batch.records.iter().zip(done_batch.vectors.iter()) {
                            vec_writer.append(rec.pointer.chunk_id, vec)?;
                        }
                        ckpt.chunks_embedded += done_batch.records.len() as u64;
                        job.items_done = ckpt.chunks_embedded;
                        job.tokens_processed += done_batch.tokens;
                        if provider.is_cloud {
                            let delta_cost = (done_batch.tokens as f64 / 1_000_000.0)
                                * provider.cost_per_million_tokens.unwrap_or(0.0);
                            job.spend_usd += delta_cost;
                        }
                        last_rate =
                            tracker.record(done_batch.records.len() as u64, done_batch.elapsed);
                        next_seq_to_commit += 1;
                        flushed_any = true;
                    }

                    if flushed_any {
                        vec_writer.flush()?;
                        if batch_size < self.options.max_embed_batch_size {
                            batch_size = (batch_size * 2).min(self.options.max_embed_batch_size);
                        }
                        ckpt.current_batch_size = batch_size;
                        let eta = tracker.eta_seconds(job.items_done, job.items_total);
                        self.save_checkpoint_with_rate(job, ckpt, last_rate, eta, None)?;
                    }
                }
                Err(err) if err.is_embedding_unavailable() => {
                    job.error_count += 1;
                    job.retry_count += 1;
                    job.last_error = Some(err.to_string());
                    pool.mark_down(res.ep_idx, err.to_string());
                    let _ = self.jobs.append_job_log(
                        job.id,
                        "warn",
                        &format!(
                            "batch endpoint {} unavailable (re-queueing batch {}): {err}",
                            res.ep_url, res.batch.seq
                        ),
                    );
                    pending.push_front(res.batch);
                    batch_size = (batch_size / 2).max(self.options.min_embed_batch_size.max(1));
                    ckpt.current_batch_size = batch_size;
                }
                Err(err) => {
                    pool.release_only(res.ep_idx);
                    if matches!(err, ZimtoniteError::ManifestMismatch(_)) {
                        in_flight.abort_all();
                        return Err(err);
                    }
                    consecutive_errors += 1;
                    job.error_count += 1;
                    job.last_error = Some(err.to_string());
                    let _ = self.jobs.append_job_log(
                        job.id,
                        "warn",
                        &format!(
                            "embedding error from {} (consecutive={consecutive_errors}): {err}",
                            res.ep_url
                        ),
                    );
                    pending.push_front(res.batch);
                    batch_size = (batch_size / 2).max(self.options.min_embed_batch_size.max(1));
                    ckpt.current_batch_size = batch_size;

                    if consecutive_errors >= self.options.max_consecutive_errors {
                        in_flight.abort_all();
                        vec_writer.flush()?;
                        let reason = format!(
                            "auto-paused after {consecutive_errors} consecutive embedding errors: {err}"
                        );
                        job.status = JobStatus::Paused;
                        job.last_error = Some(reason.clone());
                        self.save_checkpoint(job, ckpt, Some(reason.clone()))?;
                        self.jobs.append_job_log(job.id, "warn", &reason)?;
                        return Ok(Some(job.clone()));
                    }
                }
            }
        }

        let ep_summary: Vec<String> = pool
            .summary()
            .into_iter()
            .map(|(url, count, _)| format!("{url}={count} batches"))
            .collect();
        let _ = self.jobs.append_job_log(
            job.id,
            "info",
            &format!("stage 3 embed distribution: {}", ep_summary.join(", ")),
        );

        vec_writer.flush()?;
        job.stage = JobStage::VectorIndex;
        job.items_done = 0;
        job.items_total = ckpt.chunks_embedded;
        ckpt.stage = Some(JobStage::VectorIndex);
        self.save_checkpoint(job, ckpt, Some("building vector index".into()))?;
        Ok(None)
    }

    fn stage_vector_index(
        &self,
        book: &BookRecord,
        provider: &ProviderConfig,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let vec_path = vector_spool_path(&self.config.spool_dir, job.id);
        let mut reader = VectorSpoolReader::open(&vec_path)?;
        let total = reader.record_count();

        job.stage = JobStage::VectorIndex;
        job.items_done = 0;
        job.items_total = total;
        ckpt.stage = Some(JobStage::VectorIndex);
        self.save_checkpoint(job, ckpt, Some("building usearch HNSW index".into()))?;

        let index = VectorBookIndex::new(
            provider.dimensions as usize,
            self.options.quantization,
            self.options.normalization,
        )?;
        index.reserve(total as usize)?;

        let mut added = 0_u64;
        let mut batch_count = 0_u64;
        let mut batch_start = Instant::now();
        let mut tracker = RateTracker::new(0.3);

        while let Some((chunk_id, vector)) = reader.read_next()? {
            if added % 500 == 0 {
                if let Some(stopped) = self.check_control(job, ckpt, token)? {
                    return Ok(Some(stopped));
                }
            }

            index.add(chunk_id, &vector)?;
            added += 1;
            batch_count += 1;

            if batch_count >= 500 {
                let rate = tracker.record(batch_count, batch_start.elapsed());
                batch_count = 0;
                batch_start = Instant::now();
                job.items_done = added;
                let eta = tracker.eta_seconds(added, total);
                self.save_checkpoint_with_rate(job, ckpt, rate, eta, None)?;
            }
        }

        let staging_dir = book_staging_dir(&self.config.indexes_dir, &book.slug);
        index.save(&staging_dir.join(VECTORS_FILENAME))?;

        job.items_done = added;
        job.stage = JobStage::VerifyActivate;
        job.items_done = 0;
        job.items_total = 3;
        ckpt.stage = Some(JobStage::VerifyActivate);
        self.save_checkpoint(job, ckpt, Some("verifying index and manifest".into()))?;
        Ok(None)
    }

    fn stage_verify_activate(
        &self,
        book: &BookRecord,
        provider: Option<&ProviderConfig>,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
    ) -> Result<()> {
        let active_dir = book_index_dir(&self.config.indexes_dir, &book.slug);
        let staging_dir = book_staging_dir(&self.config.indexes_dir, &book.slug);

        // Step 1: Verify Tantivy opens cleanly and reports document count.
        let tantivy = TantivyBookIndex::open_readonly(&active_dir.join(TANTIVY_SUBDIR))?;
        let doc_count = tantivy.doc_count()?;
        let _sample_bm25 = tantivy.search_bm25("the", 1)?;
        job.items_done = 1;

        if let Some(prov) = provider {
            // Step 2: Verify usearch opens via mmap view and manifest passes validation.
            let staged_vectors = staging_dir.join(VECTORS_FILENAME);
            let vec_index = VectorBookIndex::view(&staged_vectors, self.options.normalization)?;
            let probe = vec![0.0_f32; prov.dimensions as usize];
            let _ = vec_index.search(&probe, 1)?;
            drop(vec_index);

            let manifest = IndexManifest {
                book_id: book.id,
                book_slug: book.slug.clone(),
                zim_uuid: source.zim_uuid().to_string(),
                chunker_version: CURRENT_CHUNKER_VERSION,
                adapter: prov.adapter,
                model_id: prov.model.clone(),
                dimensions: prov.dimensions,
                quantization: self.options.quantization,
                normalization: self.options.normalization,
                query_prompt_format: prov.query_prefix.clone().unwrap_or_default(),
                doc_prompt_format: prov.doc_prefix.clone().unwrap_or_default(),
                chunk_count: doc_count,
                not_found_threshold: self.options.not_found_threshold,
                created_at: Utc::now(),
            };
            verify_manifest(&manifest, source.zim_uuid(), Some(prov))?;
            write_manifest_atomic(&staging_dir, &manifest)?;

            promote_staging_item(&staging_dir, &active_dir, VECTORS_FILENAME)?;
            promote_staging_item(&staging_dir, &active_dir, crate::index::MANIFEST_FILENAME)?;
            self.books.update_book_index_state(
                book.id,
                IndexStatus::Semantic,
                Some(CURRENT_CHUNKER_VERSION),
                Some(&prov.id),
            )?;
        }
        job.items_done = 2;

        // Step 3: Remove staging directory and temporary spool files unconditionally.
        if staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
        }
        delete_spool(&self.config.spool_dir, job.id)?;

        job.items_done = job.items_total.max(3);
        job.status = JobStatus::Completed;
        job.completed_at = Some(Utc::now());
        self.save_checkpoint(job, ckpt, Some("index activated and spool cleaned".into()))?;
        self.jobs.append_job_log(
            job.id,
            "info",
            &format!("job completed for '{}' ({doc_count} chunks)", book.slug),
        )?;
        Ok(())
    }

    fn check_control(
        &self,
        job: &mut JobRecord,
        ckpt: &JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        match token.signal() {
            JobControlSignal::Run => Ok(None),
            JobControlSignal::Pause => {
                job.status = JobStatus::Paused;
                let msg = "paused by user".to_string();
                job.last_error = Some(msg.clone());
                self.save_checkpoint(job, ckpt, Some(msg.clone()))?;
                self.jobs.append_job_log(job.id, "info", &msg)?;
                Ok(Some(job.clone()))
            }
            JobControlSignal::Cancel => {
                job.status = JobStatus::Cancelled;
                job.completed_at = Some(Utc::now());
                let msg = "cancelled by user".to_string();
                job.last_error = Some(msg.clone());
                let staging_dir = book_staging_dir(&self.config.indexes_dir, &job.book_slug);
                if staging_dir.exists() {
                    let _ = std::fs::remove_dir_all(&staging_dir);
                }
                let _ = delete_spool(&self.config.spool_dir, job.id);
                self.save_checkpoint(job, ckpt, Some(msg.clone()))?;
                self.jobs.append_job_log(job.id, "info", &msg)?;
                Ok(Some(job.clone()))
            }
        }
    }

    fn save_checkpoint(
        &self,
        job: &mut JobRecord,
        ckpt: &JobCheckpoint,
        message: Option<String>,
    ) -> Result<()> {
        self.save_checkpoint_with_rate(job, ckpt, 0.0, None, message)
    }

    fn save_checkpoint_with_rate(
        &self,
        job: &mut JobRecord,
        ckpt: &JobCheckpoint,
        rate_per_sec: f64,
        eta_seconds: Option<u64>,
        message: Option<String>,
    ) -> Result<()> {
        job.checkpoint = Some(serde_json::to_string(ckpt)?);
        job.updated_at = Utc::now();
        self.jobs.update_job(job)?;
        self.emit_progress(job, rate_per_sec, eta_seconds, message);
        Ok(())
    }

    fn emit_progress(
        &self,
        job: &JobRecord,
        rate_per_sec: f64,
        eta_seconds: Option<u64>,
        message: Option<String>,
    ) {
        let event = JobProgressEvent {
            job_id: job.id,
            book_id: job.book_id,
            book_slug: job.book_slug.clone(),
            stage: job.stage,
            status: job.status,
            items_done: job.items_done,
            items_total: job.items_total,
            rate_per_sec,
            eta_seconds,
            tokens_processed: job.tokens_processed,
            spend_usd: job.spend_usd,
            error_count: job.error_count,
            retry_count: job.retry_count,
            message,
            timestamp: Utc::now(),
        };
        let _ = self.progress_tx.send(event);
    }
}

fn format_chunk_for_embedding(rec: &SpoolChunkRecord) -> String {
    if rec.section_title.is_empty() {
        format!("{}\n\n{}", rec.title, rec.text)
    } else {
        format!("{} - {}\n\n{}", rec.title, rec.section_title, rec.text)
    }
}

async fn embed_batch_with_transient_retries(
    client: &Arc<dyn EmbeddingClient>,
    texts: &[String],
    max_retries_per_batch: usize,
    base_backoff_ms: u64,
) -> (Result<Vec<Vec<f32>>>, u64) {
    let mut attempt = 0_usize;
    let mut retries_used = 0_u64;
    loop {
        match client.embed_documents(texts).await {
            Ok(vectors) => return (Ok(vectors), retries_used),
            Err(err) => {
                // Fail over immediately on availability errors so the pool can route
                // the batch to another healthy endpoint or wait on a probe schedule.
                if err.is_embedding_unavailable() {
                    return (Err(err), retries_used);
                }
                if err.is_transient() && attempt < max_retries_per_batch {
                    attempt += 1;
                    retries_used += 1;
                    let shift = (attempt - 1).min(6) as u32;
                    let delay_ms = base_backoff_ms.saturating_mul(1_u64 << shift);
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    continue;
                }
                return (Err(err), retries_used);
            }
        }
    }
}

/// Ensures `Path` helper stays used cleanly without warnings.
pub fn active_index_exists(indexes_dir: &Path, slug: &str) -> bool {
    book_index_dir(indexes_dir, slug)
        .join(TANTIVY_SUBDIR)
        .exists()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::ProviderTestResult;
    use crate::index::manifest::read_manifest;
    use crate::index::spool::aliases_spool_path;
    use crate::index::traits::SourceArticleMeta;
    use crate::types::{ChunkKind, ChunkPointer, ExtractedChunk, ProviderAdapter};
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tempfile::TempDir;

    struct MemStores {
        books: Mutex<HashMap<u32, BookRecord>>,
        jobs: Mutex<HashMap<Uuid, JobRecord>>,
        logs: Mutex<Vec<(Uuid, String, String)>>,
        providers: Mutex<HashMap<String, ProviderConfig>>,
    }

    impl MemStores {
        fn new(book: BookRecord, provider: Option<ProviderConfig>) -> Arc<Self> {
            let mut books = HashMap::new();
            books.insert(book.id, book);
            let mut providers = HashMap::new();
            if let Some(p) = provider {
                providers.insert(p.id.clone(), p);
            }
            Arc::new(Self {
                books: Mutex::new(books),
                jobs: Mutex::new(HashMap::new()),
                logs: Mutex::new(Vec::new()),
                providers: Mutex::new(providers),
            })
        }

        fn get_book_by_id(&self, id: u32) -> BookRecord {
            self.books
                .lock()
                .expect("lock")
                .get(&id)
                .cloned()
                .expect("book")
        }
    }

    impl BookStore for MemStores {
        fn get_book(&self, slug_or_filename: &str) -> Result<Option<BookRecord>> {
            let guard = self.books.lock().expect("lock");
            Ok(guard
                .values()
                .find(|b| b.slug == slug_or_filename || b.filename == slug_or_filename)
                .cloned())
        }

        fn update_book_index_state(
            &self,
            book_id: u32,
            status: IndexStatus,
            chunker_version: Option<u32>,
            provider_id: Option<&str>,
        ) -> Result<()> {
            let mut guard = self.books.lock().expect("lock");
            if let Some(b) = guard.get_mut(&book_id) {
                b.index_status = status;
                b.chunker_version = chunker_version;
                b.provider_id = provider_id.map(str::to_string);
            }
            Ok(())
        }

        fn update_book_article_count(&self, book_id: u32, article_count: u64) -> Result<()> {
            let mut guard = self.books.lock().expect("lock");
            if let Some(b) = guard.get_mut(&book_id) {
                b.article_count = article_count;
            }
            Ok(())
        }
    }

    impl JobStore for MemStores {
        fn create_job(&self, job: &JobRecord) -> Result<()> {
            self.jobs.lock().expect("lock").insert(job.id, job.clone());
            Ok(())
        }

        fn get_job(&self, job_id: Uuid) -> Result<Option<JobRecord>> {
            Ok(self.jobs.lock().expect("lock").get(&job_id).cloned())
        }

        fn find_resumable_job(&self, book_id: u32) -> Result<Option<JobRecord>> {
            let guard = self.jobs.lock().expect("lock");
            let mut candidates: Vec<_> = guard
                .values()
                .filter(|j| {
                    j.book_id == book_id
                        && matches!(
                            j.status,
                            JobStatus::Queued | JobStatus::Running | JobStatus::Paused
                        )
                })
                .cloned()
                .collect();
            candidates.sort_by_key(|j| j.updated_at);
            Ok(candidates.pop())
        }

        fn update_job(&self, job: &JobRecord) -> Result<()> {
            self.jobs.lock().expect("lock").insert(job.id, job.clone());
            Ok(())
        }

        fn append_job_log(&self, job_id: Uuid, level: &str, message: &str) -> Result<()> {
            self.logs
                .lock()
                .expect("lock")
                .push((job_id, level.to_string(), message.to_string()));
            Ok(())
        }
    }

    impl ProviderStore for MemStores {
        fn get_provider(&self, id: &str) -> Result<Option<ProviderConfig>> {
            Ok(self.providers.lock().expect("lock").get(id).cloned())
        }
    }

    struct MemSource {
        uuid: String,
        articles: Vec<(String, String)>,
    }

    impl ChunkSource for MemSource {
        fn zim_uuid(&self) -> &str {
            &self.uuid
        }

        fn entry_count(&self) -> u32 {
            self.articles.len() as u32
        }

        fn entry_meta(&self, entry_idx: u32) -> Result<Option<SourceArticleMeta>> {
            Ok(self
                .articles
                .get(entry_idx as usize)
                .map(|(title, body)| SourceArticleMeta {
                    entry_idx,
                    title: title.clone(),
                    is_html_article: true,
                    redirect_target: None,
                    byte_len: body.len(),
                }))
        }

        fn extract_chunks(&self, book_id: u32, entry_idx: u32) -> Result<Vec<ExtractedChunk>> {
            let (title, body) = &self.articles[entry_idx as usize];
            Ok(vec![ExtractedChunk {
                pointer: ChunkPointer {
                    chunk_id: u64::from(entry_idx) + 1,
                    book_id,
                    entry_idx,
                    section_ord: 0,
                    para_start: 0,
                    para_end: 1,
                    kind: ChunkKind::Lead,
                    tokens: 500,
                    text_hash: 1000 + u64::from(entry_idx),
                },
                title: title.clone(),
                section_title: "Introduction".to_string(),
                anchor: None,
                breadcrumbs: vec![title.clone()],
                text: body.clone(),
            }])
        }
    }

    struct MockEmbedder {
        cfg: ProviderConfig,
        fail_always: AtomicBool,
        fail_once_at_call: Option<usize>,
        calls: AtomicUsize,
        pause_after_calls: Option<(usize, JobControl)>,
    }

    #[async_trait]
    impl EmbeddingClient for MockEmbedder {
        fn config(&self) -> &ProviderConfig {
            &self.cfg
        }

        async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some((limit, ref ctrl)) = self.pause_after_calls {
                if call + 1 >= limit {
                    ctrl.pause();
                }
            }
            if self.fail_always.load(Ordering::SeqCst)
                || self.fail_once_at_call.is_some_and(|target| target == call)
            {
                return Err(ZimtoniteError::EmbeddingUnavailable(
                    "simulated provider outage".to_string(),
                ));
            }
            let dims = self.cfg.dimensions as usize;
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let mut v = vec![0.0_f32; dims];
                    v[(call + i) % dims] = 1.0;
                    v
                })
                .collect())
        }

        async fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
            let mut v = vec![0.0_f32; self.cfg.dimensions as usize];
            v[0] = 1.0;
            Ok(v)
        }

        async fn test_connection(&self) -> Result<ProviderTestResult> {
            Ok(ProviderTestResult {
                reachable: true,
                model: self.cfg.model.clone(),
                dimensions: self.cfg.dimensions,
                latency_ms: 1,
            })
        }
    }

    struct MockFactory(Arc<dyn EmbeddingClient>);

    #[async_trait]
    impl EmbedderFactory for MockFactory {
        async fn create_client(
            &self,
            _config: &ProviderConfig,
        ) -> Result<Arc<dyn EmbeddingClient>> {
            Ok(Arc::clone(&self.0))
        }
    }

    fn test_book() -> BookRecord {
        let now = Utc::now();
        BookRecord {
            id: 1,
            slug: "test_wiki".to_string(),
            filename: "test_wiki.zim".to_string(),
            title: "Test Wiki".to_string(),
            language: "en".to_string(),
            description: "Test".to_string(),
            snapshot_date: "2026-11".to_string(),
            article_count: 6,
            size_bytes: 1024,
            uuid: "zim-uuid-1".to_string(),
            index_status: IndexStatus::None,
            allow_scripts: false,
            chunker_version: None,
            provider_id: None,
            created_at: now,
            updated_at: now,
        }
    }

    fn test_provider(is_cloud: bool) -> ProviderConfig {
        ProviderConfig {
            id: "prov-1".to_string(),
            name: "Test Provider".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://localhost:11434/v1".to_string(),
            batch_urls: Vec::new(),
            model: "embeddinggemma-2".to_string(),
            dimensions: 16,
            api_key: None,
            is_cloud,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: if is_cloud { Some(100.0) } else { None },
        }
    }

    fn test_source(n: usize) -> Arc<MemSource> {
        let articles = (0..n)
            .map(|i| {
                (
                    format!("Article {i}"),
                    format!("Body content for article {i}."),
                )
            })
            .collect();
        Arc::new(MemSource {
            uuid: "zim-uuid-1".to_string(),
            articles,
        })
    }

    #[tokio::test]
    async fn full_pipeline_activates_keyword_early_then_semantic_and_deletes_spool() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let embedder = Arc::new(MockEmbedder {
            cfg: prov,
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });

        let opts = JobRunnerOptions {
            keyword_batch_articles: 2,
            initial_embed_batch_size: 2,
            base_backoff_ms: 1,
            ..Default::default()
        };
        let runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder)),
            opts,
        );
        let mut rx = runner.subscribe();
        let (_ctrl, token) = JobControl::new();

        let job = runner
            .run("test_wiki", Some("prov-1"), test_source(5), token)
            .await
            .expect("run job");

        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(job.stage, JobStage::VerifyActivate);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);

        // Verify spool was deleted in Stage 5.
        assert!(!chunk_spool_path(&cfg.spool_dir, job.id).exists());
        assert!(!vector_spool_path(&cfg.spool_dir, job.id).exists());
        assert!(!aliases_spool_path(&cfg.spool_dir, job.id).exists());

        // Verify active manifest & files exist.
        let active = book_index_dir(&cfg.indexes_dir, "test_wiki");
        let manifest = read_manifest(&active).expect("read manifest");
        assert_eq!(manifest.chunk_count, 5);
        assert!(active.join(VECTORS_FILENAME).exists());

        // Verify SSE broadcast captured events.
        let mut saw_completed = false;
        while let Ok(ev) = rx.try_recv() {
            if ev.status == JobStatus::Completed {
                saw_completed = true;
            }
        }
        assert!(saw_completed);
    }

    #[tokio::test]
    async fn pause_and_checkpoint_resume_completes_cleanly() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let (ctrl, token) = JobControl::new();

        let embedder = Arc::new(MockEmbedder {
            cfg: prov.clone(),
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: Some((1, ctrl.clone())),
        });

        let opts = JobRunnerOptions {
            keyword_batch_articles: 2,
            initial_embed_batch_size: 2,
            max_embed_batch_size: 2,
            base_backoff_ms: 1,
            ..Default::default()
        };

        let runner1 = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder)),
            opts.clone(),
        );
        let source = test_source(6);
        let paused_job = runner1
            .run("test_wiki", Some("prov-1"), source.clone(), token)
            .await
            .expect("run until pause");
        assert_eq!(paused_job.status, JobStatus::Paused);
        assert_eq!(paused_job.stage, JobStage::Embed);
        // Keyword search should already be live after Stage 2!
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Keyword);

        // Resume with a healthy embedder and fresh control signal.
        let embedder2 = Arc::new(MockEmbedder {
            cfg: prov,
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });
        let runner2 = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder2)),
            opts,
        );
        let (_ctrl2, token2) = JobControl::new();
        let resumed = runner2
            .run("test_wiki", Some("prov-1"), source, token2)
            .await
            .expect("resume job");

        assert_eq!(resumed.id, paused_job.id);
        assert_eq!(resumed.status, JobStatus::Completed);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
    }

    #[tokio::test]
    async fn cloud_cost_confirmation_and_budget_guard_pause_job() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(true);
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let embedder = Arc::new(MockEmbedder {
            cfg: prov,
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });

        // 1. Without confirm_cost, cloud job pauses right after Scan.
        let runner_unconfirmed = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder.clone())),
            JobRunnerOptions {
                confirm_cost: false,
                base_backoff_ms: 1,
                ..Default::default()
            },
        );
        let (_c1, t1) = JobControl::new();
        let source = test_source(4);
        let needs_confirm = runner_unconfirmed
            .run("test_wiki", Some("prov-1"), source.clone(), t1)
            .await
            .expect("scan pauses");
        assert_eq!(needs_confirm.status, JobStatus::Paused);
        assert!(needs_confirm
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("requires confirmation"));

        // 2. With confirm_cost = true and tight max_cost_usd, Stage 3 pauses at budget cap.
        let runner_capped = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder)),
            JobRunnerOptions {
                confirm_cost: true,
                max_cost_usd: Some(0.05),
                initial_embed_batch_size: 1,
                max_embed_batch_size: 1,
                base_backoff_ms: 1,
                ..Default::default()
            },
        );
        let (_c2, t2) = JobControl::new();
        let capped_job = runner_capped
            .run("test_wiki", Some("prov-1"), source, t2)
            .await
            .expect("budget cap pauses");
        assert_eq!(capped_job.status, JobStatus::Paused);
        assert!(capped_job
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("budget cap"));
    }

    #[tokio::test]
    async fn auto_pauses_on_repeated_provider_errors_and_supports_cancel() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let embedder = Arc::new(MockEmbedder {
            cfg: prov,
            fail_always: AtomicBool::new(true),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });

        let runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder)),
            JobRunnerOptions {
                initial_embed_batch_size: 2,
                max_retries_per_batch: 2,
                max_consecutive_errors: 3,
                base_backoff_ms: 1,
                batch_probe_interval: Duration::from_millis(5),
                max_unavailable_probe_rounds: Some(2),
                ..Default::default()
            },
        );
        let (_c1, t1) = JobControl::new();
        let source = test_source(3);
        let paused = runner
            .run("test_wiki", Some("prov-1"), source.clone(), t1)
            .await
            .expect("auto pause");
        assert_eq!(paused.status, JobStatus::Paused);
        assert!(paused
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("auto-paused"));
        assert!(paused.retry_count >= 2);

        // Now cancel cleanly and verify spool deletion.
        let (c2, t2) = JobControl::new();
        c2.cancel();
        let cancelled = runner
            .run("test_wiki", Some("prov-1"), source, t2)
            .await
            .expect("cancel");
        assert_eq!(cancelled.status, JobStatus::Cancelled);
        assert!(!chunk_spool_path(&cfg.spool_dir, cancelled.id).exists());
    }

    struct RoutedEmbedder {
        cfg: ProviderConfig,
        calls: AtomicUsize,
        fail_until_probe: AtomicUsize,
        probe_count: AtomicUsize,
    }

    #[async_trait]
    impl EmbeddingClient for RoutedEmbedder {
        fn config(&self) -> &ProviderConfig {
            &self.cfg
        }

        async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let gate = self.fail_until_probe.load(Ordering::SeqCst);
            if gate > 0 && self.probe_count.load(Ordering::SeqCst) < gate {
                return Err(ZimtoniteError::EmbeddingUnavailable(format!(
                    "{} offline",
                    self.cfg.base_url
                )));
            }
            let dims = self.cfg.dimensions as usize;
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let mut v = vec![0.0_f32; dims];
                    v[(call + i) % dims] = 1.0;
                    v
                })
                .collect())
        }

        async fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
            let mut v = vec![0.0_f32; self.cfg.dimensions as usize];
            v[0] = 1.0;
            Ok(v)
        }

        async fn test_connection(&self) -> Result<ProviderTestResult> {
            let p = self.probe_count.fetch_add(1, Ordering::SeqCst) + 1;
            let gate = self.fail_until_probe.load(Ordering::SeqCst);
            if gate > 0 && p < gate {
                return Err(ZimtoniteError::EmbeddingUnavailable(format!(
                    "{} still offline (probe {p})",
                    self.cfg.base_url
                )));
            }
            Ok(ProviderTestResult {
                reachable: true,
                model: self.cfg.model.clone(),
                dimensions: self.cfg.dimensions,
                latency_ms: 1,
            })
        }
    }

    struct MultiUrlFactory {
        clients: Mutex<HashMap<String, Arc<RoutedEmbedder>>>,
    }

    #[async_trait]
    impl EmbedderFactory for MultiUrlFactory {
        async fn create_client(&self, config: &ProviderConfig) -> Result<Arc<dyn EmbeddingClient>> {
            let client = self
                .clients
                .lock()
                .expect("lock")
                .get(&config.base_url)
                .cloned()
                .ok_or_else(|| {
                    ZimtoniteError::Config(format!("unexpected endpoint {}", config.base_url))
                })?;
            Ok(client)
        }
    }

    #[tokio::test]
    async fn distributes_batches_across_multiple_healthy_endpoints() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let mut prov = test_provider(false);
        let url_a = "http://batch-a.lan:11435/v1".to_string();
        let url_b = "http://batch-b.lan:11435/v1".to_string();
        prov.batch_urls = vec![url_a.clone(), url_b.clone()];

        let ep_a = Arc::new(RoutedEmbedder {
            cfg: prov.with_base_url(url_a.clone()),
            calls: AtomicUsize::new(0),
            fail_until_probe: AtomicUsize::new(0),
            probe_count: AtomicUsize::new(0),
        });
        let ep_b = Arc::new(RoutedEmbedder {
            cfg: prov.with_base_url(url_b.clone()),
            calls: AtomicUsize::new(0),
            fail_until_probe: AtomicUsize::new(0),
            probe_count: AtomicUsize::new(0),
        });
        let mut map = HashMap::new();
        map.insert(url_a, ep_a.clone());
        map.insert(url_b, ep_b.clone());

        let stores = MemStores::new(test_book(), Some(prov));
        let runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MultiUrlFactory {
                clients: Mutex::new(map),
            }),
            JobRunnerOptions {
                initial_embed_batch_size: 1,
                max_embed_batch_size: 1,
                base_backoff_ms: 1,
                ..Default::default()
            },
        );
        let (_ctrl, token) = JobControl::new();
        let job = runner
            .run("test_wiki", Some("prov-1"), test_source(6), token)
            .await
            .expect("multi-endpoint job completes");
        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
        assert!(ep_a.calls.load(Ordering::SeqCst) >= 2);
        assert!(ep_b.calls.load(Ordering::SeqCst) >= 2);

        let vec_idx = VectorBookIndex::load(
            &book_index_dir(&cfg.indexes_dir, "test_wiki").join(VECTORS_FILENAME),
            NormalizationKind::L2,
        )
        .expect("load vectors");
        assert_eq!(vec_idx.len(), 6);
    }

    #[tokio::test]
    async fn fails_over_when_one_batch_endpoint_is_down() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let mut prov = test_provider(false);
        let url_a = "http://batch-a.lan:11435/v1".to_string();
        let url_b = "http://batch-b.lan:11435/v1".to_string();
        prov.batch_urls = vec![url_a.clone(), url_b.clone()];

        let ep_a = Arc::new(RoutedEmbedder {
            cfg: prov.with_base_url(url_a.clone()),
            calls: AtomicUsize::new(0),
            fail_until_probe: AtomicUsize::new(100),
            probe_count: AtomicUsize::new(0),
        });
        let ep_b = Arc::new(RoutedEmbedder {
            cfg: prov.with_base_url(url_b.clone()),
            calls: AtomicUsize::new(0),
            fail_until_probe: AtomicUsize::new(0),
            probe_count: AtomicUsize::new(0),
        });
        let mut map = HashMap::new();
        map.insert(url_a, ep_a.clone());
        map.insert(url_b, ep_b.clone());

        let stores = MemStores::new(test_book(), Some(prov));
        let runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MultiUrlFactory {
                clients: Mutex::new(map),
            }),
            JobRunnerOptions {
                initial_embed_batch_size: 2,
                max_embed_batch_size: 2,
                base_backoff_ms: 1,
                batch_probe_interval: Duration::from_secs(60),
                ..Default::default()
            },
        );
        let (_ctrl, token) = JobControl::new();
        let job = runner
            .run("test_wiki", Some("prov-1"), test_source(6), token)
            .await
            .expect("failover job completes");
        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(ep_a.calls.load(Ordering::SeqCst), 1);
        assert!(ep_b.calls.load(Ordering::SeqCst) >= 3);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
    }

    #[tokio::test]
    async fn waits_and_recovers_when_all_batch_endpoints_are_temporarily_down() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let mut prov = test_provider(false);
        let url_a = "http://on-demand-gpu.lan:11435/v1".to_string();
        prov.batch_urls = vec![url_a.clone()];

        // Fails initial embed + first probe, then comes online on probe #2.
        let ep_a = Arc::new(RoutedEmbedder {
            cfg: prov.with_base_url(url_a.clone()),
            calls: AtomicUsize::new(0),
            fail_until_probe: AtomicUsize::new(2),
            probe_count: AtomicUsize::new(0),
        });
        let mut map = HashMap::new();
        map.insert(url_a, ep_a.clone());

        let stores = MemStores::new(test_book(), Some(prov));
        let runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MultiUrlFactory {
                clients: Mutex::new(map),
            }),
            JobRunnerOptions {
                initial_embed_batch_size: 2,
                max_embed_batch_size: 2,
                base_backoff_ms: 1,
                batch_probe_interval: Duration::from_millis(15),
                max_unavailable_probe_rounds: None,
                ..Default::default()
            },
        );
        let (_ctrl, token) = JobControl::new();
        let job = runner
            .run("test_wiki", Some("prov-1"), test_source(4), token)
            .await
            .expect("recovers when endpoint comes online");
        assert_eq!(job.status, JobStatus::Completed);
        assert!(ep_a.probe_count.load(Ordering::SeqCst) >= 2);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
    }

    #[tokio::test]
    async fn cancels_cleanly_while_waiting_for_down_batch_endpoints() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let mut prov = test_provider(false);
        let url_a = "http://sleeping-gpu.lan:11435/v1".to_string();
        prov.batch_urls = vec![url_a.clone()];

        let ep_a = Arc::new(RoutedEmbedder {
            cfg: prov.with_base_url(url_a.clone()),
            calls: AtomicUsize::new(0),
            fail_until_probe: AtomicUsize::new(999),
            probe_count: AtomicUsize::new(0),
        });
        let mut map = HashMap::new();
        map.insert(url_a, ep_a);

        let stores = MemStores::new(test_book(), Some(prov));
        let runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MultiUrlFactory {
                clients: Mutex::new(map),
            }),
            JobRunnerOptions {
                initial_embed_batch_size: 2,
                max_embed_batch_size: 2,
                base_backoff_ms: 1,
                batch_probe_interval: Duration::from_secs(30),
                max_unavailable_probe_rounds: None,
                ..Default::default()
            },
        );
        let (ctrl, token) = JobControl::new();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            ctrl.cancel();
        });

        let job = runner
            .run("test_wiki", Some("prov-1"), test_source(4), token)
            .await
            .expect("cancels cleanly during wait");
        assert_eq!(job.status, JobStatus::Cancelled);
        assert!(!chunk_spool_path(&cfg.spool_dir, job.id).exists());
    }
}
