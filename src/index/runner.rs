//! Durable 5-stage indexing job runner with checkpoints, adaptive batching,
//! cost guards, moving-average rate/ETA, pause/resume/cancel, and SSE events.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, mpsc, watch};
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::config::Config;
use crate::embed::{truncate_and_l2_normalize, EmbeddingClient};
use crate::error::{Result, ZimtoniteError};
use crate::index::batch_pool::BatchEndpointPool;
use crate::index::external::{
    ensure_external_provider_supported, export_chunk_shards, external_embed_dir,
    format_chunk_for_embedding, order_shard_vectors, read_chunk_shard_ids, read_external_manifest,
    read_vector_shard, verify_external_manifest, write_external_manifest, ExportHeader,
    ExternalManifest, ReferenceSample, DEFAULT_EXTERNAL_SHARD_CHUNKS,
};
use crate::index::manifest::{
    book_index_dir, book_staging_dir_for_mode, promote_staging_item, read_manifest,
    verify_manifest, write_manifest_atomic, MANIFEST_FILENAME, TANTIVY_SUBDIR, VECTORS_FILENAME,
};
use crate::index::spool::{
    chunk_spool_path, delete_spool, read_aliases_spool, vector_spool_path, write_aliases_spool,
    SpoolChunkRecord, SpoolReader, SpoolWriter, VectorSpoolReader, VectorSpoolWriter,
};
use crate::index::tantivy_store::{TantivyBookIndex, DEFAULT_TANTIVY_HEAP_BYTES};
use crate::index::traits::{BookStore, ChunkSource, EmbedderFactory, JobStore, ProviderStore};
use crate::index::vector_store::VectorBookIndex;
use crate::types::{
    BookRecord, ExtractedChunk, IndexManifest, IndexStatus, JobMode, JobProgressEvent, JobRecord,
    JobStage, JobStatus, NormalizationKind, ProviderConfig, VectorQuantization,
    CURRENT_CHUNKER_VERSION,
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

    /// Resolves as soon as the job control signal transitions away from `Run`.
    pub async fn wait_for_stop(&self) {
        let mut rx = self.rx.clone();
        let _ = rx.wait_for(|&sig| sig != JobControlSignal::Run).await;
    }
}

fn default_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(2)
}

/// Tunable configuration for [`JobRunner`].
#[derive(Debug, Clone)]
pub struct JobRunnerOptions {
    /// Pipeline execution mode (`Full`, `KeywordOnly`, or `SemanticOnly`).
    pub mode: JobMode,
    /// Number of worker threads for parallel ZIM article chunk extraction.
    pub worker_threads: usize,
    /// Number of articles between Tantivy commits and SQLite checkpoints in Stage 2.
    pub keyword_batch_articles: usize,
    /// Initial embedding batch size in Stage 3.
    pub initial_embed_batch_size: usize,
    /// Minimum batch size when backing off after provider errors.
    pub min_embed_batch_size: usize,
    /// Maximum batch size when scaling up during healthy throughput.
    pub max_embed_batch_size: usize,
    /// Maximum estimated tokens per embedding request in Stage 3.
    pub max_embed_batch_tokens: usize,
    /// Maximum concurrent in-flight embedding requests per healthy endpoint in Stage 3.
    pub embed_concurrency_per_endpoint: usize,
    /// Flush `VectorSpoolWriter` and write SQLite checkpoint at least every N Stage 3 chunks.
    pub embed_checkpoint_interval_chunks: u64,
    /// Flush `VectorSpoolWriter` and write SQLite checkpoint at least every `Duration` in Stage 3.
    pub embed_checkpoint_interval: Duration,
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
    /// Replace HTTP Stage 3 with offline external embedding (e.g. Google Colab).
    ///
    /// Requires [`JobMode::Full`]. Once set on a job it is persisted in the
    /// checkpoint, so later resumes keep using the external path.
    pub external_embed: bool,
    /// Chunks per exported shard for `external_embed`.
    pub external_shard_chunks: usize,
}

impl Default for JobRunnerOptions {
    fn default() -> Self {
        Self {
            mode: JobMode::Full,
            worker_threads: default_worker_threads(),
            keyword_batch_articles: 2_500,
            initial_embed_batch_size: 64,
            min_embed_batch_size: 1,
            max_embed_batch_size: 256,
            max_embed_batch_tokens: 16_384,
            embed_concurrency_per_endpoint: 2,
            embed_checkpoint_interval_chunks: 2_048,
            embed_checkpoint_interval: Duration::from_secs(10),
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
            external_embed: false,
            external_shard_chunks: DEFAULT_EXTERNAL_SHARD_CHUNKS,
        }
    }
}

/// JSON checkpoint persisted inside [`JobRecord::checkpoint`] for crash/restart recovery.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct JobCheckpoint {
    /// Execution mode of this job.
    #[serde(default)]
    pub mode: JobMode,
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
    /// Stage 2: total chunks tokens seen during keyword extraction.
    #[serde(default)]
    pub tokens_processed_stage2: u64,
    /// Stage 1: total tokens estimated across HTML articles.
    pub tokens_estimated: u64,
    /// Stage 3: number of spooled or streamed chunks already embedded into `.vecs`.
    pub chunks_embedded: u64,
    /// Stage 3 (`SemanticOnly` streaming): next ZIM entry index to embed.
    #[serde(default)]
    pub embed_next_entry_idx: u32,
    /// Stage 3 (`SemanticOnly` streaming): chunks already flushed inside `embed_next_entry_idx`.
    #[serde(default)]
    pub embed_entry_chunk_skip: u64,
    /// Stage 3: current adaptive batch size.
    pub current_batch_size: usize,
    /// Whether cloud cost estimation was confirmed.
    pub cost_confirmed: bool,
    /// Whether Stage 2 already published keyword search live.
    pub keyword_activated: bool,
    /// Stage 3 runs through offline external embedding shards instead of HTTP.
    #[serde(default)]
    pub external_embed: bool,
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

        let requested_provider_id = match self.options.mode {
            JobMode::KeywordOnly => None,
            JobMode::Full | JobMode::SemanticOnly => provider_override
                .map(str::to_string)
                .or_else(|| book.provider_id.clone()),
        };

        let provider = match requested_provider_id.as_deref() {
            Some(pid) => {
                let p = self.providers.get_provider(pid)?.ok_or_else(|| {
                    ZimtoniteError::NotFound(format!("embedding provider '{pid}' not found"))
                })?;
                Some(p)
            }
            None => {
                if self.options.mode == JobMode::SemanticOnly {
                    return Err(ZimtoniteError::Validation(
                        "semantic indexing mode requires an embedding provider".to_string(),
                    ));
                }
                None
            }
        };

        if self.options.external_embed {
            if self.options.mode == JobMode::KeywordOnly {
                return Err(ZimtoniteError::Validation(
                    "--external-embed requires --mode full or --mode semantic".to_string(),
                ));
            }
            let prov = provider.as_ref().ok_or_else(|| {
                ZimtoniteError::Validation(
                    "--external-embed requires an embedding provider; pass --provider <id> or \
                     assign one to the book"
                        .to_string(),
                )
            })?;
            ensure_external_provider_supported(prov)?;

            // An external run costs GPU hours: refuse to silently rebuild an
            // index that already matches this ZIM, chunker, and provider.
            if !self.options.reindex
                && self
                    .jobs
                    .find_resumable_job(book.id, self.options.mode)?
                    .is_none()
            {
                let active = book_index_dir(&self.config.indexes_dir, &book.slug);
                let up_to_date = active.join(VECTORS_FILENAME).exists()
                    && (self.options.mode == JobMode::SemanticOnly
                        || active.join(TANTIVY_SUBDIR).exists())
                    && read_manifest(&active)
                        .map(|m| verify_manifest(&m, source.zim_uuid(), Some(prov)).is_ok())
                        .unwrap_or(false);
                if up_to_date {
                    return Err(ZimtoniteError::Validation(format!(
                        "'{}' already has an up-to-date semantic index for provider '{}'; pass \
                         --reindex to rebuild it",
                        book.slug, prov.id
                    )));
                }
            }
        }

        let (mut job, mut ckpt) =
            self.load_or_create_job(&book, requested_provider_id.as_deref())?;
        if self.options.confirm_cost {
            ckpt.cost_confirmed = true;
        }
        if self.options.external_embed && !ckpt.external_embed {
            if job.mode == JobMode::SemanticOnly && job.stage != JobStage::Scan {
                return Err(ZimtoniteError::Validation(format!(
                    "semantic job {} already started without --external-embed; rerun without \
                     it or start over with --reindex",
                    job.id
                )));
            }
            if ckpt.chunks_embedded > 0 && job.stage == JobStage::Embed {
                return Err(ZimtoniteError::Validation(format!(
                    "job {} already embedded {} chunks over HTTP; rerun without --external-embed \
                     or start over with --reindex",
                    job.id, ckpt.chunks_embedded
                )));
            }
            ckpt.external_embed = true;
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
        let mode = self.options.mode;
        if !self.options.reindex {
            if let Some(existing) = self.jobs.find_resumable_job(book.id, mode)? {
                let mut ckpt: JobCheckpoint = match existing.checkpoint.as_deref() {
                    Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw)?,
                    _ => JobCheckpoint::default(),
                };
                ckpt.mode = existing.mode;
                if ckpt.current_batch_size == 0 {
                    ckpt.current_batch_size = self.options.initial_embed_batch_size;
                }
                let _ = self.jobs.append_job_log(
                    existing.id,
                    "info",
                    &format!(
                        "resuming {} job from stage {}",
                        existing.mode, existing.stage
                    ),
                );
                return Ok((existing, ckpt));
            }
        }

        let now = Utc::now();
        let ckpt = JobCheckpoint {
            mode,
            stage: Some(JobStage::Scan),
            current_batch_size: self.options.initial_embed_batch_size,
            cost_confirmed: self.options.confirm_cost,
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
        self.jobs.create_job(&job)?;
        self.jobs.append_job_log(
            job.id,
            "info",
            &format!("created {} indexing job for '{}'", mode, book.slug),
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
                    if let Some(stopped) =
                        self.stage_scan(provider, &source, job, ckpt, token).await?
                    {
                        return Ok(stopped);
                    }
                }
                JobStage::KeywordIndex => {
                    if let Some(stopped) = self
                        .stage_keyword_index(book, provider.is_some(), &source, job, ckpt, token)
                        .await?
                    {
                        return Ok(stopped);
                    }
                }
                JobStage::Embed => {
                    let prov = provider.ok_or_else(|| {
                        ZimtoniteError::Index("stage Embed requires a provider".to_string())
                    })?;
                    let stopped = if ckpt.external_embed {
                        self.stage_embed_external(book, prov, &source, job, ckpt, token)
                            .await?
                    } else {
                        self.stage_embed(prov, &source, job, ckpt, token).await?
                    };
                    if let Some(stopped) = stopped {
                        return Ok(stopped);
                    }
                }
                JobStage::VectorIndex => {
                    let prov = provider.ok_or_else(|| {
                        ZimtoniteError::Index("stage VectorIndex requires a provider".to_string())
                    })?;
                    if let Some(stopped) = self
                        .stage_vector_index(book, prov, job, ckpt, token)
                        .await?
                    {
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

    async fn stage_scan(
        &self,
        provider: Option<&ProviderConfig>,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let config = self.config.clone();
        let jobs = Arc::clone(&self.jobs);
        let progress_tx = self.progress_tx.clone();
        let source = Arc::clone(source);
        let token = token.clone();
        let provider_cloned = provider.cloned();
        let mut job_owned = job.clone();
        let mut ckpt_owned = ckpt.clone();

        let (out_job, out_ckpt, stopped) = tokio::task::spawn_blocking(move || -> Result<_> {
            let entry_count = source.entry_count();
            job_owned.stage = JobStage::Scan;
            job_owned.items_done = 0;
            job_owned.items_total = u64::from(entry_count);
            ckpt_owned.stage = Some(JobStage::Scan);
            save_checkpoint_with(
                &jobs,
                &progress_tx,
                &mut job_owned,
                &ckpt_owned,
                0.0,
                None,
                Some("scanning ZIM entries".into()),
            )?;

            let collect_aliases = job_owned.mode != JobMode::SemanticOnly;
            let mut aliases: HashMap<u32, Vec<String>> = HashMap::new();
            let mut html_articles = 0_u64;
            let mut total_html_bytes = 0_u64;
            let started = Instant::now();
            let mut tracker = RateTracker::new(0.3);
            let mut last_tick = Instant::now();
            let mut last_log = Instant::now();

            for idx in 0..entry_count {
                if idx % 2000 == 0 {
                    if let Some(stopped) = check_control_with(
                        &jobs,
                        &progress_tx,
                        &config,
                        &mut job_owned,
                        &ckpt_owned,
                        &token,
                    )? {
                        return Ok((job_owned, ckpt_owned, Some(stopped)));
                    }
                    if idx > 0 && last_tick.elapsed() >= Duration::from_millis(500) {
                        job_owned.items_done = u64::from(idx);
                        let rate = tracker.record(u64::from(idx), started.elapsed());
                        let eta = tracker.eta_seconds(job_owned.items_done, job_owned.items_total);
                        emit_progress_with(
                            &progress_tx,
                            &job_owned,
                            Some(&ckpt_owned),
                            rate,
                            eta,
                            None,
                        );
                        log_stage_progress_if_due(&mut last_log, &job_owned, &ckpt_owned, rate, eta);
                        last_tick = Instant::now();
                    }
                }
                if let Some(meta) = source.entry_meta(idx)? {
                    if collect_aliases {
                        if let Some(target_idx) = meta.redirect_target {
                            if !meta.title.trim().is_empty() {
                                aliases.entry(target_idx).or_default().push(meta.title);
                            }
                            continue;
                        }
                    }
                    if meta.redirect_target.is_none() && meta.is_html_article {
                        html_articles += 1;
                        total_html_bytes += meta.byte_len as u64;
                    }
                }
            }

            let rate = tracker.record(u64::from(entry_count), started.elapsed());
            let estimated_tokens = (total_html_bytes / 4).max(html_articles * 50);
            let estimated_cost = match provider_cloned.as_ref() {
                Some(p) if p.is_cloud && job_owned.mode != JobMode::KeywordOnly => {
                    (estimated_tokens as f64 / 1_000_000.0)
                        * p.cost_per_million_tokens.unwrap_or(0.0)
                }
                _ => 0.0,
            };

            if collect_aliases {
                write_aliases_spool(&config.spool_dir, job_owned.id, &aliases)?;
            }

            ckpt_owned.total_html_articles = html_articles;
            ckpt_owned.tokens_estimated = estimated_tokens;
            job_owned.items_done = u64::from(entry_count);
            job_owned.estimated_cost_usd = estimated_cost;
            emit_progress_with(
                &progress_tx,
                &job_owned,
                Some(&ckpt_owned),
                rate,
                None,
                Some("scan completed".into()),
            );

            if let Some(p) = provider_cloned.as_ref() {
                if p.is_cloud && job_owned.mode != JobMode::KeywordOnly && !ckpt_owned.cost_confirmed
                {
                    let reason = format!(
                        "cloud embedding cost estimate ${estimated_cost:.4} (~{estimated_tokens} tokens) requires confirmation"
                    );
                    job_owned.status = JobStatus::Paused;
                    job_owned.last_error = Some(reason.clone());
                    save_checkpoint_with(
                        &jobs,
                        &progress_tx,
                        &mut job_owned,
                        &ckpt_owned,
                        0.0,
                        None,
                        Some(reason.clone()),
                    )?;
                    jobs.append_job_log(job_owned.id, "warn", &reason)?;
                    return Ok((job_owned.clone(), ckpt_owned, Some(job_owned)));
                }
            }

            // An external semantic job still runs Stage 2, but only to write the
            // chunk spool that the shard export reads (no Tantivy index).
            let spool_stage = job_owned.mode != JobMode::SemanticOnly || ckpt_owned.external_embed;
            match job_owned.mode {
                _ if spool_stage => {
                    job_owned.stage = JobStage::KeywordIndex;
                    job_owned.items_done = 0;
                    job_owned.items_total = u64::from(entry_count);
                    ckpt_owned.stage = Some(JobStage::KeywordIndex);
                    save_checkpoint_with(
                        &jobs,
                        &progress_tx,
                        &mut job_owned,
                        &ckpt_owned,
                        0.0,
                        None,
                        Some("starting keyword indexing".into()),
                    )?;
                }
                _ => {
                    job_owned.stage = JobStage::Embed;
                    job_owned.items_done = 0;
                    job_owned.items_total = u64::from(entry_count);
                    ckpt_owned.stage = Some(JobStage::Embed);
                    save_checkpoint_with(
                        &jobs,
                        &progress_tx,
                        &mut job_owned,
                        &ckpt_owned,
                        0.0,
                        None,
                        Some("starting semantic indexing directly from ZIM".into()),
                    )?;
                }
            }
            Ok((job_owned, ckpt_owned, None))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("scan task panicked: {err}")))??;

        *job = out_job;
        *ckpt = out_ckpt;
        Ok(stopped)
    }

    async fn stage_keyword_index(
        &self,
        book: &BookRecord,
        has_provider: bool,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let config = self.config.clone();
        let books = Arc::clone(&self.books);
        let jobs = Arc::clone(&self.jobs);
        let progress_tx = self.progress_tx.clone();
        let options = self.options.clone();
        let source = Arc::clone(source);
        let book_owned = book.clone();
        let token = token.clone();
        let mut job_owned = job.clone();
        let mut ckpt_owned = ckpt.clone();

        let (out_job, out_ckpt, stopped) = tokio::task::spawn_blocking(move || -> Result<_> {
            let entry_count = source.entry_count();
            let staging_dir =
                book_staging_dir_for_mode(&config.indexes_dir, &book_owned.slug, job_owned.mode);
            let staging_tantivy = staging_dir.join(TANTIVY_SUBDIR);

            if ckpt_owned.next_entry_idx == 0 && staging_tantivy.exists() {
                std::fs::remove_dir_all(&staging_tantivy)?;
            }

            // SemanticOnly reaches Stage 2 only for --external-embed: it writes
            // the chunk spool for the shard export and no keyword index.
            let spool_only = job_owned.mode == JobMode::SemanticOnly;
            let mut writer = if spool_only {
                None
            } else {
                let tantivy = TantivyBookIndex::create_or_open(&staging_tantivy)?;
                Some(tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES)?)
            };

            let write_spool = job_owned.mode == JobMode::Full || spool_only;
            let spool_path = chunk_spool_path(&config.spool_dir, job_owned.id);
            let mut spool = if write_spool {
                Some(SpoolWriter::open_for_resume(
                    &spool_path,
                    ckpt_owned.chunks_spooled,
                )?)
            } else {
                None
            };
            let aliases = read_aliases_spool(&config.spool_dir, job_owned.id)?;

            job_owned.stage = JobStage::KeywordIndex;
            job_owned.items_total = u64::from(entry_count);
            job_owned.items_done = u64::from(ckpt_owned.next_entry_idx);
            ckpt_owned.stage = Some(JobStage::KeywordIndex);

            let batch_limit = options.keyword_batch_articles.max(1);
            let worker_threads = options.worker_threads.max(1);
            let sub_batch_limit = (worker_threads * 16).clamp(32, 256);
            let mut batch_articles = 0_usize;
            let mut batch_start = Instant::now();
            let mut last_progress = Instant::now();
            let mut last_log = Instant::now();
            let mut tracker = RateTracker::new(0.3);

            let mut cursor = ckpt_owned.next_entry_idx;
            while cursor < entry_count {
                if let Some(stopped) = check_control_with(
                    &jobs,
                    &progress_tx,
                    &config,
                    &mut job_owned,
                    &ckpt_owned,
                    &token,
                )? {
                    if let Some(w) = writer.as_mut() {
                        w.commit()?;
                    }
                    if let Some(ref mut sp) = spool {
                        sp.flush()?;
                    }
                    return Ok((job_owned, ckpt_owned, Some(stopped)));
                }

                let mut pending_entries = Vec::with_capacity(sub_batch_limit);
                let mut entries_since_tick = 0_u32;
                while cursor < entry_count && pending_entries.len() < sub_batch_limit {
                    let entry_idx = cursor;
                    cursor += 1;
                    entries_since_tick += 1;
                    if let Some(meta) = source.entry_meta(entry_idx)? {
                        if meta.is_html_article && meta.redirect_target.is_none() {
                            pending_entries.push(entry_idx);
                        }
                    }
                    if entries_since_tick >= 20_000
                        || (entries_since_tick >= 2_000
                            && last_progress.elapsed() >= Duration::from_secs(2))
                    {
                        entries_since_tick = 0;
                        job_owned.items_done = u64::from(cursor);
                        let eta = if ckpt_owned.total_html_articles > ckpt_owned.articles_processed
                        {
                            tracker.eta_seconds(
                                ckpt_owned.articles_processed,
                                ckpt_owned.total_html_articles,
                            )
                        } else {
                            tracker.eta_seconds(job_owned.items_done, job_owned.items_total)
                        };
                        emit_progress_with(
                            &progress_tx,
                            &job_owned,
                            Some(&ckpt_owned),
                            tracker.rate(),
                            eta,
                            None,
                        );
                        log_stage_progress_if_due(
                            &mut last_log,
                            &job_owned,
                            &ckpt_owned,
                            tracker.rate(),
                            eta,
                        );
                        last_progress = Instant::now();
                        if let Some(stopped) = check_control_with(
                            &jobs,
                            &progress_tx,
                            &config,
                            &mut job_owned,
                            &ckpt_owned,
                            &token,
                        )? {
                            if let Some(w) = writer.as_mut() {
                                w.commit()?;
                            }
                            if let Some(ref mut sp) = spool {
                                sp.flush()?;
                            }
                            return Ok((job_owned, ckpt_owned, Some(stopped)));
                        }
                    }
                }

                if !pending_entries.is_empty() {
                    let extracted = extract_chunk_batch_parallel(
                        source.as_ref(),
                        book_owned.id,
                        &pending_entries,
                        worker_threads,
                    )?;
                    for (&entry_idx, chunks) in pending_entries.iter().zip(extracted.iter()) {
                        let entry_aliases =
                            aliases.get(&entry_idx).map(Vec::as_slice).unwrap_or(&[]);
                        if !chunks.is_empty() {
                            ckpt_owned.indexed_articles += 1;
                        }
                        for chunk in chunks {
                            if let Some(w) = writer.as_mut() {
                                w.add_chunk(chunk, entry_aliases)?;
                            }
                            if let Some(ref mut sp) = spool {
                                sp.append(&SpoolChunkRecord::from(chunk))?;
                            }
                            let tok = u64::from(chunk.pointer.tokens.max(1));
                            ckpt_owned.chunks_spooled += 1;
                            ckpt_owned.tokens_processed_stage2 += tok;
                            if job_owned.mode == JobMode::KeywordOnly {
                                job_owned.tokens_processed = ckpt_owned.tokens_processed_stage2;
                            }
                        }
                        ckpt_owned.articles_processed += 1;
                        batch_articles += 1;
                    }
                }

                ckpt_owned.next_entry_idx = cursor;

                if batch_articles >= batch_limit {
                    if let Some(w) = writer.as_mut() {
                        w.commit()?;
                    }
                    if let Some(ref mut sp) = spool {
                        sp.flush()?;
                    }
                    let rate = tracker.record(batch_articles as u64, batch_start.elapsed());
                    batch_articles = 0;
                    batch_start = Instant::now();

                    job_owned.items_done = u64::from(ckpt_owned.next_entry_idx);
                    let eta = if ckpt_owned.total_html_articles > ckpt_owned.articles_processed {
                        tracker.eta_seconds(
                            ckpt_owned.articles_processed,
                            ckpt_owned.total_html_articles,
                        )
                    } else {
                        tracker.eta_seconds(job_owned.items_done, job_owned.items_total)
                    };
                    save_checkpoint_with(
                        &jobs,
                        &progress_tx,
                        &mut job_owned,
                        &ckpt_owned,
                        rate,
                        eta,
                        None,
                    )?;
                    log_stage_progress_if_due(&mut last_log, &job_owned, &ckpt_owned, rate, eta);
                    last_progress = Instant::now();
                }
            }

            if let Some(w) = writer.as_mut() {
                w.commit()?;
            }
            if let Some(ref mut sp) = spool {
                sp.flush()?;
            }
            drop(writer);

            if spool_only {
                job_owned.stage = JobStage::Embed;
                job_owned.items_done = 0;
                job_owned.items_total = ckpt_owned.chunks_spooled;
                ckpt_owned.stage = Some(JobStage::Embed);
                let msg = format!(
                    "stage 2 complete: {} content articles, {} chunks spooled for external \
                     embedding",
                    ckpt_owned.indexed_articles, ckpt_owned.chunks_spooled
                );
                jobs.append_job_log(job_owned.id, "info", &msg)?;
                save_checkpoint_with(
                    &jobs,
                    &progress_tx,
                    &mut job_owned,
                    &ckpt_owned,
                    0.0,
                    None,
                    Some(msg),
                )?;
                return Ok((job_owned, ckpt_owned, None));
            }

            // Activate keyword search immediately upon completion.
            let active_dir = book_index_dir(&config.indexes_dir, &book_owned.slug);
            promote_staging_item(&staging_dir, &active_dir, TANTIVY_SUBDIR)?;
            ckpt_owned.keyword_activated = true;

            let vectors_ready = active_dir.join(VECTORS_FILENAME).exists()
                && read_manifest(&active_dir)
                    .map(|m| verify_manifest(&m, source.zim_uuid(), None).is_ok())
                    .unwrap_or(false);

            let current_provider_id = books
                .get_book(&book_owned.slug)?
                .and_then(|b| b.provider_id)
                .or_else(|| book_owned.provider_id.clone());

            let next_status = if vectors_ready && job_owned.mode == JobMode::KeywordOnly {
                IndexStatus::Semantic
            } else {
                IndexStatus::Keyword
            };
            books.update_book_index_state(
                book_owned.id,
                next_status,
                Some(CURRENT_CHUNKER_VERSION),
                if next_status == IndexStatus::Semantic {
                    current_provider_id.as_deref()
                } else {
                    None
                },
            )?;
            books.update_book_article_count(book_owned.id, ckpt_owned.indexed_articles)?;
            jobs.append_job_log(
                job_owned.id,
                "info",
                &format!(
                    "stage 2 complete: {} content articles, {} chunks indexed; keyword search live",
                    ckpt_owned.indexed_articles, ckpt_owned.chunks_spooled
                ),
            )?;

            if job_owned.mode == JobMode::Full && has_provider {
                job_owned.stage = JobStage::Embed;
                job_owned.items_done = 0;
                job_owned.items_total = ckpt_owned.chunks_spooled;
                ckpt_owned.stage = Some(JobStage::Embed);
                save_checkpoint_with(
                    &jobs,
                    &progress_tx,
                    &mut job_owned,
                    &ckpt_owned,
                    0.0,
                    None,
                    Some("keyword search activated".into()),
                )?;
            } else {
                job_owned.stage = JobStage::VerifyActivate;
                job_owned.items_done = 0;
                job_owned.items_total = 2;
                ckpt_owned.stage = Some(JobStage::VerifyActivate);
                save_checkpoint_with(
                    &jobs,
                    &progress_tx,
                    &mut job_owned,
                    &ckpt_owned,
                    0.0,
                    None,
                    Some("keyword indexing complete".into()),
                )?;
            }
            Ok((job_owned, ckpt_owned, None))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("keyword index task panicked: {err}")))??;

        *job = out_job;
        *ckpt = out_ckpt;
        Ok(stopped)
    }

    async fn stage_embed(
        &self,
        provider: &ProviderConfig,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let vec_path = vector_spool_path(&self.config.spool_dir, job.id);
        let direct_mode = job.mode == JobMode::SemanticOnly;
        let mut reader = if direct_mode {
            None
        } else {
            let chunk_path = chunk_spool_path(&self.config.spool_dir, job.id);
            let mut r = SpoolReader::open(&chunk_path)?;
            let skipped = r.skip(ckpt.chunks_embedded)?;
            if skipped != ckpt.chunks_embedded {
                return Err(ZimtoniteError::Index(format!(
                    "spool truncated: checkpoint expected {} chunks, found {skipped}",
                    ckpt.chunks_embedded
                )));
            }
            Some(r)
        };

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
        let effective_concurrency =
            if self.options.max_embed_batch_size <= 8 || self.options.max_cost_usd.is_some() {
                1
            } else {
                self.options.embed_concurrency_per_endpoint
            };
        let mut pool = BatchEndpointPool::with_concurrency(
            endpoint_clients,
            self.options.batch_probe_interval,
            effective_concurrency,
        )?;

        let total_entries = source.entry_count();
        job.stage = JobStage::Embed;
        if direct_mode {
            job.items_total = u64::from(total_entries);
            job.items_done = u64::from(ckpt.embed_next_entry_idx);
        } else {
            job.items_total = ckpt.chunks_spooled;
            job.items_done = ckpt.chunks_embedded;
        }
        ckpt.stage = Some(JobStage::Embed);
        let init_msg = if pool.endpoint_count() > 1 {
            format!(
                "embedding chunks across {} endpoints (concurrency={})",
                pool.endpoint_count(),
                effective_concurrency
            )
        } else {
            format!(
                "embedding chunks via {} (concurrency={})",
                batch_urls[0], effective_concurrency
            )
        };
        self.jobs.append_job_log(job.id, "info", &init_msg)?;
        self.save_checkpoint(job, ckpt, Some(init_msg))?;

        let mut batch_size = ckpt.current_batch_size.clamp(
            self.options.min_embed_batch_size.max(1),
            self.options.max_embed_batch_size.max(1),
        );
        let max_batch_tokens = self.options.max_embed_batch_tokens.max(512);
        let mut consecutive_errors = 0_usize;
        let mut unavailable_rounds = 0_usize;
        let mut chunk_tracker = RateTracker::new(0.3);
        let mut entry_tracker = RateTracker::new(0.3);
        let mut last_chunk_tick = Instant::now();
        let mut last_entry_tick = Instant::now();
        let mut pending_rate_chunks = 0_u64;
        let mut pending_rate_entries = 0_u64;
        let mut last_ckpt_at = Instant::now();
        let mut chunks_since_ckpt = 0_u64;
        let mut last_log = Instant::now();

        struct QueuedChunk {
            record: SpoolChunkRecord,
            next_entry_idx: u32,
            next_chunk_skip: u64,
        }
        struct DirectExtractionBlock {
            chunks: Vec<QueuedChunk>,
            articles_scanned: u64,
            indexed_articles: u64,
            block_end_entry_idx: u32,
        }
        struct PendingBatch {
            wave_seq: u64,
            records: Vec<SpoolChunkRecord>,
            texts: Vec<String>,
            tokens: u64,
        }
        struct CompletedSubBatch {
            records: Vec<SpoolChunkRecord>,
            vectors: Vec<Vec<f32>>,
            tokens: u64,
        }
        struct WaveState {
            remaining_batches: usize,
            completed_batches: Vec<CompletedSubBatch>,
            articles_scanned: u64,
            indexed_articles: u64,
            next_entry_idx: u32,
            next_chunk_skip: u64,
            force_checkpoint: bool,
        }
        struct InFlightResult {
            ep_idx: usize,
            ep_url: String,
            batch: PendingBatch,
            outcome: Result<Vec<Vec<f32>>>,
            retries_used: u64,
        }

        // Background ZIM extraction producer for direct SemanticOnly mode so ZIM cluster
        // decompression and HTML parsing overlap 100% with embedding HTTP requests.
        let (mut direct_rx, producer_handle) = if direct_mode {
            let (tx, rx) = mpsc::channel::<Result<DirectExtractionBlock>>(4);
            let src_clone = Arc::clone(source);
            let book_id = job.book_id;
            let start_entry = ckpt.embed_next_entry_idx;
            let initial_skip_count = ckpt.embed_entry_chunk_skip;
            let worker_threads = self.options.worker_threads.max(1);
            let small_step_mode = batch_size <= 8 || self.options.max_cost_usd.is_some();
            let scan_limit = if small_step_mode { 16 } else { 256 };

            let handle = tokio::spawn(async move {
                let mut cursor = start_entry;
                let mut skip_first = initial_skip_count;
                while cursor < total_entries {
                    let src_inner = Arc::clone(&src_clone);
                    let cur_snapshot = cursor;
                    let cur_skip = skip_first;
                    skip_first = 0;
                    let block_res = tokio::task::spawn_blocking(
                        move || -> Result<(u32, DirectExtractionBlock)> {
                            let mut c = cur_snapshot;
                            let mut candidate_entries = Vec::with_capacity(scan_limit);
                            while c < total_entries && candidate_entries.len() < scan_limit {
                                let idx = c;
                                c += 1;
                                if let Some(meta) = src_inner.entry_meta(idx)? {
                                    if meta.is_html_article && meta.redirect_target.is_none() {
                                        candidate_entries.push(idx);
                                    }
                                }
                            }
                            let extracted = extract_chunk_batch_parallel(
                                src_inner.as_ref(),
                                book_id,
                                &candidate_entries,
                                worker_threads,
                            )?;
                            let mut out = Vec::new();
                            let articles_scanned = candidate_entries.len() as u64;
                            let mut indexed_articles = 0_u64;
                            for (art_i, (&entry_idx, chunks)) in
                                candidate_entries.iter().zip(extracted.iter()).enumerate()
                            {
                                let total_in_art = chunks.len();
                                if total_in_art > 0 {
                                    indexed_articles += 1;
                                }
                                let skip_n = if art_i == 0 && entry_idx == cur_snapshot {
                                    cur_skip as usize
                                } else {
                                    0
                                };
                                for (k, chunk) in chunks.iter().enumerate().skip(skip_n) {
                                    let (next_entry_idx, next_chunk_skip) = if k + 1 < total_in_art
                                    {
                                        (entry_idx, (k + 1) as u64)
                                    } else {
                                        (entry_idx + 1, 0)
                                    };
                                    out.push(QueuedChunk {
                                        record: SpoolChunkRecord::from(chunk),
                                        next_entry_idx,
                                        next_chunk_skip,
                                    });
                                }
                            }
                            Ok((
                                c,
                                DirectExtractionBlock {
                                    chunks: out,
                                    articles_scanned,
                                    indexed_articles,
                                    block_end_entry_idx: c,
                                },
                            ))
                        },
                    )
                    .await;

                    match block_res {
                        Ok(Ok((next_cursor, block))) => {
                            cursor = next_cursor;
                            if tx.send(Ok(block)).await.is_err() {
                                break;
                            }
                        }
                        Ok(Err(err)) => {
                            let _ = tx.send(Err(err)).await;
                            break;
                        }
                        Err(join_err) => {
                            let _ = tx
                                .send(Err(ZimtoniteError::Internal(format!(
                                    "semantic stream task panicked: {join_err}"
                                ))))
                                .await;
                            break;
                        }
                    }
                }
            });
            (Some(rx), Some(handle))
        } else {
            (None, None)
        };

        let mut stream_buf: VecDeque<QueuedChunk> = VecDeque::new();
        let mut pending_articles_scanned = 0_u64;
        let mut pending_indexed_articles = 0_u64;
        let mut latest_stream_entry_idx = ckpt.embed_next_entry_idx;
        let mut spool_eof = false;
        let mut next_wave_to_enqueue = 0_u64;
        let mut next_wave_to_commit = 0_u64;
        let mut pending: VecDeque<PendingBatch> = VecDeque::new();
        let mut active_waves: BTreeMap<u64, WaveState> = BTreeMap::new();
        let mut in_flight: JoinSet<InFlightResult> = JoinSet::new();

        macro_rules! abort_stage3 {
            () => {
                in_flight.abort_all();
                if let Some(handle) = producer_handle.as_ref() {
                    handle.abort();
                }
                vec_writer.flush()?;
            };
        }

        loop {
            // check_control saves a checkpoint on Pause/Cancel, so buffered vectors
            // must reach disk first or the checkpoint would claim vectors the
            // spool does not hold.
            if token.signal() != JobControlSignal::Run {
                abort_stage3!();
                if let Some(stopped) = self.check_control(job, ckpt, token)? {
                    return Ok(Some(stopped));
                }
            }

            if let Some(cap) = self.options.max_cost_usd {
                if job.spend_usd >= cap {
                    abort_stage3!();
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
                match probe_res {
                    Ok(res) if res.reachable => {
                        let msg = format!("batch embedding endpoint online: {url}");
                        let _ = self.jobs.append_job_log(job.id, "info", &msg);
                        self.emit_progress(job, Some(ckpt), chunk_tracker.rate(), None, Some(msg));
                    }
                    Ok(_) => {
                        job.last_error = Some(format!("{url}: probe reported unreachable"));
                    }
                    Err(err) => {
                        job.last_error = Some(format!("{url}: {err}"));
                    }
                }
            }

            // Fill pending queue enough to saturate all endpoints and concurrency slots.
            let target_buffer = pool.total_healthy_capacity().max(1).saturating_mul(2);
            while !spool_eof && pending.len() < target_buffer {
                let small_step_mode = batch_size <= 8 || self.options.max_cost_usd.is_some();
                let force_ckpt = small_step_mode;
                let wave_target_chunks = if small_step_mode {
                    batch_size
                } else {
                    batch_size
                        .saturating_mul(pool.total_healthy_capacity().max(2))
                        .clamp(batch_size, 1_024)
                };

                if let Some(ref mut sp_reader) = reader {
                    let wave_records = sp_reader.read_batch(wave_target_chunks)?;
                    if wave_records.is_empty() {
                        spool_eof = true;
                        break;
                    }
                    let sub_batches =
                        slice_wave_into_batches(wave_records, batch_size, max_batch_tokens);
                    let wave_seq = next_wave_to_enqueue;
                    next_wave_to_enqueue += 1;
                    active_waves.insert(
                        wave_seq,
                        WaveState {
                            remaining_batches: sub_batches.len(),
                            completed_batches: Vec::with_capacity(sub_batches.len()),
                            articles_scanned: 0,
                            indexed_articles: 0,
                            next_entry_idx: 0,
                            next_chunk_skip: 0,
                            force_checkpoint: force_ckpt,
                        },
                    );
                    for rec_batch in sub_batches {
                        let texts: Vec<String> =
                            rec_batch.iter().map(format_chunk_for_embedding).collect();
                        let tokens: u64 = rec_batch
                            .iter()
                            .map(|r| u64::from(r.pointer.tokens.max(1)))
                            .sum();
                        pending.push_back(PendingBatch {
                            wave_seq,
                            records: rec_batch,
                            texts,
                            tokens,
                        });
                    }
                } else if let Some(ref mut rx) = direct_rx {
                    let mut rx_closed = false;
                    while stream_buf.len() < wave_target_chunks {
                        match rx.try_recv() {
                            Ok(Ok(block)) => {
                                pending_articles_scanned += block.articles_scanned;
                                pending_indexed_articles += block.indexed_articles;
                                latest_stream_entry_idx = block.block_end_entry_idx;
                                for q in block.chunks {
                                    stream_buf.push_back(q);
                                }
                            }
                            Ok(Err(err)) => {
                                abort_stage3!();
                                return Err(err);
                            }
                            Err(mpsc::error::TryRecvError::Empty) => {
                                if !stream_buf.is_empty()
                                    || !in_flight.is_empty()
                                    || !pending.is_empty()
                                {
                                    break;
                                }
                                let next_block = tokio::select! {
                                    biased;
                                    _ = token.wait_for_stop() => {
                                        abort_stage3!();
                                        if let Some(stopped) = self.check_control(job, ckpt, token)? {
                                            return Ok(Some(stopped));
                                        }
                                        break;
                                    }
                                    msg = rx.recv() => msg,
                                };
                                match next_block {
                                    Some(Ok(block)) => {
                                        pending_articles_scanned += block.articles_scanned;
                                        pending_indexed_articles += block.indexed_articles;
                                        latest_stream_entry_idx = block.block_end_entry_idx;
                                        for q in block.chunks {
                                            stream_buf.push_back(q);
                                        }
                                    }
                                    Some(Err(err)) => {
                                        abort_stage3!();
                                        return Err(err);
                                    }
                                    None => {
                                        rx_closed = true;
                                        break;
                                    }
                                }
                            }
                            Err(mpsc::error::TryRecvError::Disconnected) => {
                                rx_closed = true;
                                break;
                            }
                        }
                    }

                    if stream_buf.is_empty() {
                        if rx_closed {
                            spool_eof = true;
                            ckpt.articles_processed += pending_articles_scanned;
                            ckpt.indexed_articles += pending_indexed_articles;
                            pending_articles_scanned = 0;
                            pending_indexed_articles = 0;
                            if latest_stream_entry_idx > ckpt.embed_next_entry_idx {
                                ckpt.embed_next_entry_idx = latest_stream_entry_idx;
                                job.items_done = u64::from(ckpt.embed_next_entry_idx);
                            }
                            break;
                        }
                        // Background producer is currently working while in-flight batches are running.
                        break;
                    }

                    let take_n = stream_buf.len().min(wave_target_chunks);
                    let mut wave_records = Vec::with_capacity(take_n);
                    let mut last_next_entry = latest_stream_entry_idx;
                    let mut last_next_skip = 0_u64;
                    for _ in 0..take_n {
                        if let Some(q) = stream_buf.pop_front() {
                            last_next_entry = q.next_entry_idx;
                            last_next_skip = q.next_chunk_skip;
                            wave_records.push(q.record);
                        }
                    }
                    let wave_articles = pending_articles_scanned;
                    let wave_indexed = pending_indexed_articles;
                    pending_articles_scanned = 0;
                    pending_indexed_articles = 0;

                    let sub_batches =
                        slice_wave_into_batches(wave_records, batch_size, max_batch_tokens);
                    let wave_seq = next_wave_to_enqueue;
                    next_wave_to_enqueue += 1;
                    active_waves.insert(
                        wave_seq,
                        WaveState {
                            remaining_batches: sub_batches.len(),
                            completed_batches: Vec::with_capacity(sub_batches.len()),
                            articles_scanned: wave_articles,
                            indexed_articles: wave_indexed,
                            next_entry_idx: last_next_entry,
                            next_chunk_skip: last_next_skip,
                            force_checkpoint: force_ckpt,
                        },
                    );
                    for rec_batch in sub_batches {
                        let texts: Vec<String> =
                            rec_batch.iter().map(format_chunk_for_embedding).collect();
                        let tokens: u64 = rec_batch
                            .iter()
                            .map(|r| u64::from(r.pointer.tokens.max(1)))
                            .sum();
                        pending.push_back(PendingBatch {
                            wave_seq,
                            records: rec_batch,
                            texts,
                            tokens,
                        });
                    }
                }
            }

            if pending.is_empty() && in_flight.is_empty() && active_waves.is_empty() && spool_eof {
                break;
            }

            // Dispatch pending batches concurrently across all healthy endpoint concurrency slots.
            while !pending.is_empty() {
                let Some((ep_idx, ep_url, client)) = pool.acquire_idle_healthy() else {
                    break;
                };
                let batch = pending.pop_front().expect("checked non-empty");
                let max_retries = self.options.max_retries_per_batch;
                let base_backoff_ms = self.options.base_backoff_ms;

                in_flight.spawn(async move {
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
                    abort_stage3!();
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
                let detail = job.last_error.as_deref().unwrap_or("unreachable");
                let msg = format!(
                    "all {} batch embedding endpoint(s) unavailable; waiting and probing every {}s (last error: {detail})",
                    pool.endpoint_count(),
                    wait_secs
                );
                if unavailable_rounds == 1 || unavailable_rounds % 10 == 0 {
                    let _ = self.jobs.append_job_log(job.id, "warn", &msg);
                }
                vec_writer.flush()?;
                self.save_checkpoint_with_rate(job, ckpt, 0.0, None, Some(msg))?;

                let deadline = pool.earliest_probe_deadline().unwrap_or_else(|| {
                    tokio::time::Instant::now() + self.options.batch_probe_interval
                });
                loop {
                    if token.signal() != JobControlSignal::Run {
                        abort_stage3!();
                        if let Some(stopped) = self.check_control(job, ckpt, token)? {
                            return Ok(Some(stopped));
                        }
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

            // If nothing is in flight yet (producer still working on the very first block),
            // wait for producer output or an immediate Pause/Cancel control signal.
            if in_flight.is_empty() {
                if let Some(ref mut rx) = direct_rx {
                    let next_block = tokio::select! {
                        biased;
                        _ = token.wait_for_stop() => {
                            abort_stage3!();
                            if let Some(stopped) = self.check_control(job, ckpt, token)? {
                                return Ok(Some(stopped));
                            }
                            continue;
                        }
                        msg = rx.recv() => msg,
                    };
                    match next_block {
                        Some(Ok(block)) => {
                            pending_articles_scanned += block.articles_scanned;
                            pending_indexed_articles += block.indexed_articles;
                            latest_stream_entry_idx = block.block_end_entry_idx;
                            for q in block.chunks {
                                stream_buf.push_back(q);
                            }
                        }
                        Some(Err(err)) => {
                            abort_stage3!();
                            return Err(err);
                        }
                        None => {
                            spool_eof = true;
                        }
                    }
                }
                continue;
            }

            // Wait for the next completed/failed in-flight batch or an immediate Pause/Cancel signal.
            let joined = tokio::select! {
                biased;
                _ = token.wait_for_stop() => {
                    abort_stage3!();
                    if let Some(stopped) = self.check_control(job, ckpt, token)? {
                        return Ok(Some(stopped));
                    }
                    continue;
                }
                next = in_flight.join_next() => {
                    let Some(joined) = next else {
                        continue;
                    };
                    joined
                }
            };
            let res = joined
                .map_err(|err| ZimtoniteError::Internal(format!("embed task panicked: {err}")))?;
            job.retry_count += res.retries_used;

            match res.outcome {
                Ok(vectors) => {
                    if vectors.len() != res.batch.records.len() {
                        pool.release_only(res.ep_idx);
                        abort_stage3!();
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
                            abort_stage3!();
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

                    pending_rate_chunks += res.batch.records.len() as u64;
                    let now = Instant::now();
                    let wall_chunk_dt = now.saturating_duration_since(last_chunk_tick);
                    if wall_chunk_dt >= Duration::from_secs(1)
                        || (chunk_tracker.rate() == 0.0
                            && wall_chunk_dt >= Duration::from_millis(50))
                    {
                        chunk_tracker.record(pending_rate_chunks, wall_chunk_dt);
                        pending_rate_chunks = 0;
                        last_chunk_tick = now;
                    }

                    if let Some(wave) = active_waves.get_mut(&res.batch.wave_seq) {
                        wave.remaining_batches = wave.remaining_batches.saturating_sub(1);
                        wave.completed_batches.push(CompletedSubBatch {
                            records: res.batch.records,
                            vectors,
                            tokens: res.batch.tokens,
                        });
                    }

                    // Commit contiguous completed waves in strict wave order so
                    // VectorSpoolWriter and SQLite checkpoints remain crash-safe.
                    let mut committed_any_wave = false;
                    let mut force_ckpt_now = false;
                    while active_waves
                        .get(&next_wave_to_commit)
                        .is_some_and(|w| w.remaining_batches == 0)
                    {
                        let wave = active_waves
                            .remove(&next_wave_to_commit)
                            .expect("checked remaining_batches == 0");
                        let prev_entry_idx = ckpt.embed_next_entry_idx;
                        let mut wave_chunks = 0_u64;
                        for sub in wave.completed_batches {
                            for (rec, vec) in sub.records.iter().zip(sub.vectors.iter()) {
                                vec_writer.append(rec.pointer.chunk_id, vec)?;
                            }
                            wave_chunks += sub.records.len() as u64;
                            job.tokens_processed += sub.tokens;
                            if provider.is_cloud {
                                let delta_cost = (sub.tokens as f64 / 1_000_000.0)
                                    * provider.cost_per_million_tokens.unwrap_or(0.0);
                                job.spend_usd += delta_cost;
                            }
                        }
                        ckpt.chunks_embedded += wave_chunks;
                        ckpt.articles_processed += wave.articles_scanned;
                        ckpt.indexed_articles += wave.indexed_articles;
                        chunks_since_ckpt += wave_chunks;
                        if direct_mode {
                            ckpt.embed_next_entry_idx = wave.next_entry_idx;
                            ckpt.embed_entry_chunk_skip = wave.next_chunk_skip;
                            job.items_done = u64::from(ckpt.embed_next_entry_idx);
                            let entries_delta =
                                u64::from(wave.next_entry_idx.saturating_sub(prev_entry_idx));
                            pending_rate_entries += entries_delta;
                            if pending_rate_entries > 0 {
                                let entry_dt = now.saturating_duration_since(last_entry_tick);
                                if entry_dt >= Duration::from_secs(1)
                                    || (entry_tracker.rate() == 0.0
                                        && entry_dt >= Duration::from_millis(50))
                                {
                                    entry_tracker.record(pending_rate_entries, entry_dt);
                                    pending_rate_entries = 0;
                                    last_entry_tick = now;
                                }
                            }
                        } else {
                            job.items_done = ckpt.chunks_embedded;
                        }
                        force_ckpt_now |= wave.force_checkpoint;
                        next_wave_to_commit += 1;
                        committed_any_wave = true;
                    }

                    if committed_any_wave {
                        if batch_size < self.options.max_embed_batch_size {
                            batch_size = (batch_size * 2).min(self.options.max_embed_batch_size);
                        }
                        ckpt.current_batch_size = batch_size;

                        let rate = chunk_tracker.rate();
                        let eta = if direct_mode {
                            entry_tracker.eta_seconds(job.items_done, job.items_total)
                        } else {
                            chunk_tracker.eta_seconds(job.items_done, job.items_total)
                        };

                        if force_ckpt_now
                            || chunks_since_ckpt >= self.options.embed_checkpoint_interval_chunks
                            || last_ckpt_at.elapsed() >= self.options.embed_checkpoint_interval
                        {
                            vec_writer.flush()?;
                            self.save_checkpoint_with_rate(job, ckpt, rate, eta, None)?;
                            chunks_since_ckpt = 0;
                            last_ckpt_at = Instant::now();
                        } else {
                            self.emit_progress(job, Some(ckpt), rate, eta, None);
                        }
                        log_stage_progress_if_due(&mut last_log, job, ckpt, rate, eta);
                    }
                }
                Err(err) if err.is_embedding_unavailable() => {
                    job.error_count += 1;
                    job.retry_count += 1;
                    job.last_error = Some(format!("{}: {err}", res.ep_url));
                    pool.mark_down(res.ep_idx, err.to_string());
                    let msg = format!(
                        "batch endpoint {} unavailable (re-queueing wave {} batch): {err}",
                        res.ep_url, res.batch.wave_seq
                    );
                    let _ = self.jobs.append_job_log(job.id, "warn", &msg);
                    self.emit_progress(
                        job,
                        Some(ckpt),
                        chunk_tracker.rate(),
                        None,
                        Some(format!("endpoint {} unavailable: {err}", res.ep_url)),
                    );
                    pending.push_front(res.batch);
                    batch_size = (batch_size / 2).max(self.options.min_embed_batch_size.max(1));
                    ckpt.current_batch_size = batch_size;
                }
                Err(err) => {
                    pool.release_only(res.ep_idx);
                    if matches!(err, ZimtoniteError::ManifestMismatch(_)) {
                        abort_stage3!();
                        return Err(err);
                    }
                    consecutive_errors += 1;
                    job.error_count += 1;
                    job.last_error = Some(format!("{}: {err}", res.ep_url));
                    let msg = format!(
                        "embedding error from {} (consecutive={consecutive_errors}): {err}",
                        res.ep_url
                    );
                    let _ = self.jobs.append_job_log(job.id, "warn", &msg);
                    self.emit_progress(
                        job,
                        Some(ckpt),
                        chunk_tracker.rate(),
                        None,
                        Some(format!(
                            "embedding error from {} ({consecutive_errors}/{}): {err}",
                            res.ep_url, self.options.max_consecutive_errors
                        )),
                    );
                    pending.push_front(res.batch);
                    batch_size = (batch_size / 2).max(self.options.min_embed_batch_size.max(1));
                    ckpt.current_batch_size = batch_size;

                    if consecutive_errors >= self.options.max_consecutive_errors {
                        abort_stage3!();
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

        if let Some(handle) = producer_handle {
            handle.abort();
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

        if direct_mode {
            ckpt.embed_next_entry_idx = total_entries;
            ckpt.embed_entry_chunk_skip = 0;
        }
        vec_writer.flush()?;
        job.stage = JobStage::VectorIndex;
        job.items_done = 0;
        job.items_total = ckpt.chunks_embedded;
        ckpt.stage = Some(JobStage::VectorIndex);
        self.save_checkpoint(job, ckpt, Some("building vector index".into()))?;
        Ok(None)
    }

    /// Stage 3 (external): export prompt shards once, ingest any returned vector
    /// shards in order, then either continue to Stage 4 or pause awaiting more.
    async fn stage_embed_external(
        &self,
        book: &BookRecord,
        provider: &ProviderConfig,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        ensure_external_provider_supported(provider)?;
        let export_dir = external_embed_dir(&self.config.spool_dir, job.id);
        job.stage = JobStage::Embed;
        job.items_total = ckpt.chunks_spooled;
        job.items_done = ckpt.chunks_embedded;
        ckpt.stage = Some(JobStage::Embed);

        let manifest = match read_external_manifest(&export_dir)? {
            Some(existing) => existing,
            None => {
                self.export_external_shards(book, provider, source, job, ckpt, &export_dir)
                    .await?
            }
        };
        verify_external_manifest(
            &manifest,
            job.id,
            source.zim_uuid(),
            CURRENT_CHUNKER_VERSION,
            provider,
            ckpt.chunks_spooled,
        )?;

        let config = self.config.clone();
        let jobs = Arc::clone(&self.jobs);
        let progress_tx = self.progress_tx.clone();
        let token = token.clone();
        let dims = provider.dimensions;
        let mut job_owned = job.clone();
        let mut ckpt_owned = ckpt.clone();
        let dir = export_dir.clone();
        let (out_job, out_ckpt, outcome) = tokio::task::spawn_blocking(move || -> Result<_> {
            let outcome = ingest_external_vectors(
                &jobs,
                &progress_tx,
                &config,
                &dir,
                &manifest,
                dims,
                &mut job_owned,
                &mut ckpt_owned,
                &token,
            )?;
            Ok((job_owned, ckpt_owned, outcome))
        })
        .await
        .map_err(|err| {
            ZimtoniteError::Internal(format!("external ingest task panicked: {err}"))
        })??;
        *job = out_job;
        *ckpt = out_ckpt;

        match outcome {
            ExternalIngestOutcome::Stopped(stopped) => Ok(Some(stopped)),
            ExternalIngestOutcome::Waiting {
                ingested_shards,
                total_shards,
            } => {
                let reason = format!(
                    "awaiting external vectors: {ingested_shards}/{total_shards} shards ingested; \
                     run `contrib/colab/zt_colab.py run {}` then rerun this command",
                    export_dir.display()
                );
                job.status = JobStatus::Paused;
                job.last_error = Some(reason.clone());
                self.save_checkpoint(job, ckpt, Some(reason.clone()))?;
                self.jobs.append_job_log(job.id, "info", &reason)?;
                Ok(Some(job.clone()))
            }
            ExternalIngestOutcome::Complete => {
                job.last_error = None;
                job.stage = JobStage::VectorIndex;
                job.items_done = 0;
                job.items_total = ckpt.chunks_embedded;
                ckpt.stage = Some(JobStage::VectorIndex);
                self.jobs.append_job_log(
                    job.id,
                    "info",
                    &format!(
                        "external vectors ingested for {} chunks",
                        ckpt.chunks_embedded
                    ),
                )?;
                self.save_checkpoint(job, ckpt, Some("building vector index".into()))?;
                Ok(None)
            }
        }
    }

    async fn export_external_shards(
        &self,
        book: &BookRecord,
        provider: &ProviderConfig,
        source: &Arc<dyn ChunkSource>,
        job: &mut JobRecord,
        ckpt: &JobCheckpoint,
        export_dir: &Path,
    ) -> Result<ExternalManifest> {
        let msg = format!(
            "exporting {} chunks for external embedding to {}",
            ckpt.chunks_spooled,
            export_dir.display()
        );
        self.jobs.append_job_log(job.id, "info", &msg)?;
        self.save_checkpoint(job, ckpt, Some(msg))?;

        let spool_path = chunk_spool_path(&self.config.spool_dir, job.id);
        let out_dir = export_dir.to_path_buf();
        let job_id = job.id;
        let slug = book.slug.clone();
        let zim_uuid = source.zim_uuid().to_string();
        let prov = provider.clone();
        let total = ckpt.chunks_spooled;
        let shard_chunks = self.options.external_shard_chunks;
        let (mut manifest, samples) = tokio::task::spawn_blocking(move || {
            let header = ExportHeader {
                job_id,
                book_slug: &slug,
                zim_uuid: &zim_uuid,
                chunker_version: CURRENT_CHUNKER_VERSION,
                provider: &prov,
            };
            export_chunk_shards(&spool_path, &out_dir, &header, total, shard_chunks)
        })
        .await
        .map_err(|err| {
            ZimtoniteError::Internal(format!("external export task panicked: {err}"))
        })??;

        // Reference vectors come from the *online* endpoint that embeds queries in
        // production, so the remote parity gate compares against what search uses.
        if !samples.is_empty() {
            let bodies: Vec<String> = samples.iter().map(|s| s.body.clone()).collect();
            let embedded = match self.embedders.create_client(provider).await {
                Ok(client) => client.embed_documents(&bodies).await,
                Err(err) => Err(err),
            };
            match embedded {
                Ok(vectors) if vectors.len() == samples.len() => {
                    manifest.reference_samples = samples
                        .into_iter()
                        .zip(vectors)
                        .map(|(s, vector)| ReferenceSample {
                            chunk_id: s.chunk_id,
                            prompt: s.prompt,
                            vector,
                        })
                        .collect();
                }
                Ok(vectors) => {
                    let warn = format!(
                        "reference sample embedding returned {} vectors for {} prompts; \
                         exporting without parity samples",
                        vectors.len(),
                        samples.len()
                    );
                    self.jobs.append_job_log(job.id, "warn", &warn)?;
                }
                Err(err) => {
                    let warn = format!(
                        "could not embed parity reference samples via {} ({err}); exporting \
                         without them (the Colab worker will require --allow-no-parity)",
                        provider.base_url
                    );
                    self.jobs.append_job_log(job.id, "warn", &warn)?;
                }
            }
        }

        write_external_manifest(export_dir, &manifest)?;
        let done = format!(
            "exported {} shards ({} chunks, ~{} tokens, {} parity samples) to {}",
            manifest.shards.len(),
            manifest.total_chunks,
            manifest.total_tokens_estimated,
            manifest.reference_samples.len(),
            export_dir.display()
        );
        self.jobs.append_job_log(job.id, "info", &done)?;
        self.save_checkpoint(job, ckpt, Some(done))?;
        Ok(manifest)
    }

    async fn stage_vector_index(
        &self,
        book: &BookRecord,
        provider: &ProviderConfig,
        job: &mut JobRecord,
        ckpt: &mut JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        let config = self.config.clone();
        let jobs = Arc::clone(&self.jobs);
        let progress_tx = self.progress_tx.clone();
        let quantization = self.options.quantization;
        let normalization = self.options.normalization;
        let worker_threads = self.options.worker_threads.max(1);
        let slug = book.slug.clone();
        let dims = provider.dimensions as usize;
        let token = token.clone();
        let mut job_owned = job.clone();
        let mut ckpt_owned = ckpt.clone();

        let (out_job, out_ckpt, stopped) = tokio::task::spawn_blocking(move || -> Result<_> {
            let vec_path = vector_spool_path(&config.spool_dir, job_owned.id);
            let mut reader = VectorSpoolReader::open(&vec_path)?;
            let total = reader.record_count();

            job_owned.stage = JobStage::VectorIndex;
            job_owned.items_done = 0;
            job_owned.items_total = total;
            ckpt_owned.stage = Some(JobStage::VectorIndex);
            save_checkpoint_with(
                &jobs,
                &progress_tx,
                &mut job_owned,
                &ckpt_owned,
                0.0,
                None,
                Some("building usearch HNSW index".into()),
            )?;

            let index = VectorBookIndex::new(dims, quantization, normalization)?;
            index.reserve_capacity_and_threads(total as usize, worker_threads)?;

            let mut added = 0_u64;
            let mut vectors_since_ckpt = 0_u64;
            let mut last_ckpt_at = Instant::now();
            let mut tracker = RateTracker::new(0.3);
            let mut last_log = Instant::now();

            const HNSW_BATCH: usize = 4_096;
            loop {
                if let Some(stopped) = check_control_with(
                    &jobs,
                    &progress_tx,
                    &config,
                    &mut job_owned,
                    &ckpt_owned,
                    &token,
                )? {
                    return Ok((job_owned, ckpt_owned, Some(stopped)));
                }

                let mut batch: Vec<(u64, Vec<f32>)> = Vec::with_capacity(HNSW_BATCH);
                while batch.len() < HNSW_BATCH {
                    match reader.read_next()? {
                        Some(pair) => batch.push(pair),
                        None => break,
                    }
                }
                if batch.is_empty() {
                    break;
                }

                let batch_started = Instant::now();
                let batch_len = batch.len();
                let threads = worker_threads.min(batch_len).max(1);
                if threads <= 1 {
                    for (chunk_id, vector) in &batch {
                        index.add_reserved(*chunk_id, vector)?;
                    }
                } else {
                    let per_worker = batch_len.div_ceil(threads);
                    std::thread::scope(|scope| -> Result<()> {
                        let mut handles = Vec::with_capacity(threads);
                        for slice in batch.chunks(per_worker) {
                            let idx_ref = &index;
                            handles.push(scope.spawn(move || -> Result<()> {
                                for (chunk_id, vector) in slice {
                                    idx_ref.add_reserved(*chunk_id, vector)?;
                                }
                                Ok(())
                            }));
                        }
                        for handle in handles {
                            handle.join().map_err(|_| {
                                ZimtoniteError::Internal(
                                    "vector index worker thread panicked".to_string(),
                                )
                            })??;
                        }
                        Ok(())
                    })?;
                }

                let count_u64 = batch_len as u64;
                added += count_u64;
                vectors_since_ckpt += count_u64;
                let rate = tracker.record(count_u64, batch_started.elapsed());
                job_owned.items_done = added;
                let eta = tracker.eta_seconds(added, total);

                if vectors_since_ckpt >= 10_000 || last_ckpt_at.elapsed() >= Duration::from_secs(5)
                {
                    save_checkpoint_with(
                        &jobs,
                        &progress_tx,
                        &mut job_owned,
                        &ckpt_owned,
                        rate,
                        eta,
                        None,
                    )?;
                    vectors_since_ckpt = 0;
                    last_ckpt_at = Instant::now();
                } else {
                    emit_progress_with(
                        &progress_tx,
                        &job_owned,
                        Some(&ckpt_owned),
                        rate,
                        eta,
                        None,
                    );
                }
                log_stage_progress_if_due(&mut last_log, &job_owned, &ckpt_owned, rate, eta);
            }

            let staging_dir = book_staging_dir_for_mode(&config.indexes_dir, &slug, job_owned.mode);
            index.save(&staging_dir.join(VECTORS_FILENAME))?;

            job_owned.stage = JobStage::VerifyActivate;
            job_owned.items_done = 0;
            job_owned.items_total = 3;
            ckpt_owned.stage = Some(JobStage::VerifyActivate);
            save_checkpoint_with(
                &jobs,
                &progress_tx,
                &mut job_owned,
                &ckpt_owned,
                0.0,
                None,
                Some("verifying index and manifest".into()),
            )?;
            Ok((job_owned, ckpt_owned, None))
        })
        .await
        .map_err(|err| ZimtoniteError::Internal(format!("vector index task panicked: {err}")))??;

        *job = out_job;
        *ckpt = out_ckpt;
        Ok(stopped)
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
        let staging_dir = book_staging_dir_for_mode(&self.config.indexes_dir, &book.slug, job.mode);

        let mut verified_chunks = ckpt.chunks_spooled.max(ckpt.chunks_embedded);

        // Step 1: Verify Tantivy when this job includes keyword indexing (or when active Tantivy exists).
        let active_tantivy = active_dir.join(TANTIVY_SUBDIR);
        if job.mode != JobMode::SemanticOnly || active_tantivy.exists() {
            let tantivy = TantivyBookIndex::open_readonly(&active_tantivy)?;
            let doc_count = tantivy.doc_count()?;
            let _sample_bm25 = tantivy.search_bm25("the", 1)?;
            verified_chunks = doc_count;
        }
        job.items_done = 1;

        if job.mode != JobMode::KeywordOnly {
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
                    chunk_count: verified_chunks,
                    not_found_threshold: self.options.not_found_threshold,
                    created_at: Utc::now(),
                };
                verify_manifest(&manifest, source.zim_uuid(), Some(prov))?;
                write_manifest_atomic(&staging_dir, &manifest)?;

                promote_staging_item(&staging_dir, &active_dir, VECTORS_FILENAME)?;
                promote_staging_item(&staging_dir, &active_dir, MANIFEST_FILENAME)?;

                if active_tantivy.exists() {
                    self.books.update_book_index_state(
                        book.id,
                        IndexStatus::Semantic,
                        Some(CURRENT_CHUNKER_VERSION),
                        Some(&prov.id),
                    )?;
                } else {
                    // Keyword index has not completed yet; keep current status until tantivy arrives.
                    let existing_status = self
                        .books
                        .get_book(&book.slug)?
                        .map(|b| b.index_status)
                        .unwrap_or(IndexStatus::None);
                    self.books.update_book_index_state(
                        book.id,
                        existing_status,
                        Some(CURRENT_CHUNKER_VERSION),
                        Some(&prov.id),
                    )?;
                }
            }
        } else if active_dir.join(VECTORS_FILENAME).exists()
            && active_dir.join(MANIFEST_FILENAME).exists()
        {
            if let Ok(manifest) = read_manifest(&active_dir) {
                if verify_manifest(&manifest, source.zim_uuid(), None).is_ok() {
                    let existing_provider =
                        self.books.get_book(&book.slug)?.and_then(|b| b.provider_id);
                    self.books.update_book_index_state(
                        book.id,
                        IndexStatus::Semantic,
                        Some(CURRENT_CHUNKER_VERSION),
                        existing_provider.as_deref(),
                    )?;
                }
            }
        }
        job.items_done = 2;

        // Step 3: Remove mode-specific staging directory and this job's spool files.
        if staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
        }
        delete_spool(&self.config.spool_dir, job.id)?;

        job.items_done = job.items_total.max(3);
        job.status = JobStatus::Completed;
        job.completed_at = Some(Utc::now());
        let done_msg = match job.mode {
            JobMode::SemanticOnly if !active_tantivy.exists() => {
                "vector index activated; awaiting keyword index"
            }
            JobMode::KeywordOnly => "keyword index verified and active",
            _ => "index activated and spool cleaned",
        };
        self.save_checkpoint(job, ckpt, Some(done_msg.into()))?;
        self.jobs.append_job_log(
            job.id,
            "info",
            &format!(
                "{} job completed for '{}' ({verified_chunks} chunks)",
                job.mode, book.slug
            ),
        )?;
        Ok(())
    }

    fn check_control(
        &self,
        job: &mut JobRecord,
        ckpt: &JobCheckpoint,
        token: &CancellationToken,
    ) -> Result<Option<JobRecord>> {
        check_control_with(
            &self.jobs,
            &self.progress_tx,
            &self.config,
            job,
            ckpt,
            token,
        )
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
        save_checkpoint_with(
            &self.jobs,
            &self.progress_tx,
            job,
            ckpt,
            rate_per_sec,
            eta_seconds,
            message,
        )
    }

    fn emit_progress(
        &self,
        job: &JobRecord,
        ckpt: Option<&JobCheckpoint>,
        rate_per_sec: f64,
        eta_seconds: Option<u64>,
        message: Option<String>,
    ) {
        emit_progress_with(
            &self.progress_tx,
            job,
            ckpt,
            rate_per_sec,
            eta_seconds,
            message,
        );
    }
}

/// Result of one external vector ingest pass.
enum ExternalIngestOutcome {
    /// Every shard is ingested into the `.vecs` spool.
    Complete,
    /// The next shard's vectors have not arrived yet.
    Waiting {
        ingested_shards: usize,
        total_shards: usize,
    },
    /// Pause or cancel was requested.
    Stopped(JobRecord),
}

/// Appends available external vector shards to the `.vecs` spool in shard order,
/// checkpointing `chunks_embedded` after each shard.
#[allow(clippy::too_many_arguments)]
fn ingest_external_vectors(
    jobs: &Arc<dyn JobStore>,
    progress_tx: &broadcast::Sender<JobProgressEvent>,
    config: &Config,
    export_dir: &Path,
    manifest: &ExternalManifest,
    dims: u32,
    job: &mut JobRecord,
    ckpt: &mut JobCheckpoint,
    token: &CancellationToken,
) -> Result<ExternalIngestOutcome> {
    let vec_path = vector_spool_path(&config.spool_dir, job.id);
    let mut writer = VectorSpoolWriter::create_or_resume(&vec_path, dims, ckpt.chunks_embedded)?;
    let total_shards = manifest.shards.len();

    for (pos, shard) in manifest.shards.iter().enumerate() {
        let shard_end = shard.first_chunk + shard.chunks_count;
        if shard_end <= ckpt.chunks_embedded {
            continue;
        }
        if let Some(stopped) = check_control_with(jobs, progress_tx, config, job, ckpt, token)? {
            return Ok(ExternalIngestOutcome::Stopped(stopped));
        }
        let vectors_path = export_dir.join(&shard.vectors_file);
        if !vectors_path.exists() {
            return Ok(ExternalIngestOutcome::Waiting {
                ingested_shards: pos,
                total_shards,
            });
        }

        let label = format!("external shard {}", shard.vectors_file);
        let ids = read_chunk_shard_ids(&export_dir.join(&shard.chunks_file))?;
        if ids.len() as u64 != shard.chunks_count {
            return Err(ZimtoniteError::Index(format!(
                "{label}: chunk shard has {} ids, manifest says {}",
                ids.len(),
                shard.chunks_count
            )));
        }
        let vectors = read_vector_shard(&vectors_path, dims)
            .map_err(|err| ZimtoniteError::Index(format!("{label}: {err}")))?;
        let ordered = order_shard_vectors(&ids, vectors, &label)?;
        let skip = usize::try_from(ckpt.chunks_embedded.saturating_sub(shard.first_chunk))
            .unwrap_or(usize::MAX);
        for (chunk_id, vector) in ordered.iter().skip(skip) {
            writer.append(*chunk_id, vector)?;
        }
        writer.flush()?;

        ckpt.chunks_embedded = shard_end;
        job.items_done = shard_end;
        job.tokens_processed += shard.tokens_estimated;
        save_checkpoint_with(
            jobs,
            progress_tx,
            job,
            ckpt,
            0.0,
            None,
            Some(format!(
                "ingested external vector shard {}/{total_shards}",
                pos + 1
            )),
        )?;
    }
    Ok(ExternalIngestOutcome::Complete)
}

fn check_control_with(
    jobs: &Arc<dyn JobStore>,
    progress_tx: &broadcast::Sender<JobProgressEvent>,
    config: &Config,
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
            save_checkpoint_with(jobs, progress_tx, job, ckpt, 0.0, None, Some(msg.clone()))?;
            jobs.append_job_log(job.id, "info", &msg)?;
            Ok(Some(job.clone()))
        }
        JobControlSignal::Cancel => {
            job.status = JobStatus::Cancelled;
            job.completed_at = Some(Utc::now());
            let msg = "cancelled by user".to_string();
            job.last_error = Some(msg.clone());
            let staging_dir =
                book_staging_dir_for_mode(&config.indexes_dir, &job.book_slug, job.mode);
            if staging_dir.exists() {
                let _ = std::fs::remove_dir_all(&staging_dir);
            }
            let _ = delete_spool(&config.spool_dir, job.id);
            save_checkpoint_with(jobs, progress_tx, job, ckpt, 0.0, None, Some(msg.clone()))?;
            jobs.append_job_log(job.id, "info", &msg)?;
            Ok(Some(job.clone()))
        }
    }
}

fn save_checkpoint_with(
    jobs: &Arc<dyn JobStore>,
    progress_tx: &broadcast::Sender<JobProgressEvent>,
    job: &mut JobRecord,
    ckpt: &JobCheckpoint,
    rate_per_sec: f64,
    eta_seconds: Option<u64>,
    message: Option<String>,
) -> Result<()> {
    job.checkpoint = Some(serde_json::to_string(ckpt)?);
    job.updated_at = Utc::now();
    jobs.update_job(job)?;
    emit_progress_with(
        progress_tx,
        job,
        Some(ckpt),
        rate_per_sec,
        eta_seconds,
        message,
    );
    Ok(())
}

fn emit_progress_with(
    progress_tx: &broadcast::Sender<JobProgressEvent>,
    job: &JobRecord,
    ckpt: Option<&JobCheckpoint>,
    rate_per_sec: f64,
    eta_seconds: Option<u64>,
    message: Option<String>,
) {
    let elapsed_secs =
        u64::try_from((Utc::now() - job.created_at).num_seconds().max(0)).unwrap_or(0);
    let rate_unit = match job.stage {
        JobStage::Scan => "entries/s",
        JobStage::KeywordIndex => "articles/s",
        JobStage::Embed | JobStage::VectorIndex => "chunks/s",
        JobStage::VerifyActivate => "steps/s",
    }
    .to_string();
    let chunks_processed = ckpt
        .map(|c| match job.stage {
            JobStage::KeywordIndex => c.chunks_spooled,
            JobStage::Embed => c.chunks_embedded,
            JobStage::VectorIndex | JobStage::VerifyActivate => {
                c.chunks_embedded.max(c.chunks_spooled)
            }
            JobStage::Scan => 0,
        })
        .unwrap_or(0);
    let event = JobProgressEvent {
        job_id: job.id,
        book_id: job.book_id,
        book_slug: job.book_slug.clone(),
        mode: job.mode,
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
        articles_processed: ckpt.map(|c| c.articles_processed).unwrap_or(0),
        total_html_articles: ckpt.map(|c| c.total_html_articles).unwrap_or(0),
        indexed_articles: ckpt.map(|c| c.indexed_articles).unwrap_or(0),
        chunks_processed,
        tokens_estimated: ckpt.map(|c| c.tokens_estimated).unwrap_or(0),
        elapsed_secs,
        rate_unit,
        message,
        timestamp: Utc::now(),
    };
    let _ = progress_tx.send(event);
}

fn log_stage_progress_if_due(
    last_log: &mut Instant,
    job: &JobRecord,
    ckpt: &JobCheckpoint,
    rate: f64,
    eta: Option<u64>,
) {
    if last_log.elapsed() < Duration::from_secs(30) {
        return;
    }
    *last_log = Instant::now();
    let pct = if job.items_total == 0 {
        0.0
    } else {
        (job.items_done as f64 / job.items_total as f64) * 100.0
    };
    let chunks = ckpt.chunks_embedded.max(ckpt.chunks_spooled);
    tracing::info!(
        job_id = %job.id,
        book = %job.book_slug,
        mode = %job.mode,
        stage = %job.stage,
        pct = format!("{pct:.1}%"),
        items_done = job.items_done,
        items_total = job.items_total,
        articles = ckpt.articles_processed,
        chunks,
        tokens = job.tokens_processed,
        rate = format!("{rate:.1}"),
        eta_secs = ?eta,
        "indexing progress"
    );
}

fn extract_chunk_batch_parallel(
    source: &dyn ChunkSource,
    book_id: u32,
    entries: &[u32],
    worker_threads: usize,
) -> Result<Vec<Vec<ExtractedChunk>>> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    if worker_threads <= 1 || entries.len() < 4 {
        let mut out = Vec::with_capacity(entries.len());
        for &entry_idx in entries {
            out.push(source.extract_chunks(book_id, entry_idx)?);
        }
        return Ok(out);
    }

    let next_slot = AtomicUsize::new(0);
    let worker_count = worker_threads.min(entries.len());
    let slots: Vec<Mutex<Option<Result<Vec<ExtractedChunk>>>>> =
        (0..entries.len()).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| loop {
                let slot = next_slot.fetch_add(1, Ordering::Relaxed);
                if slot >= entries.len() {
                    break;
                }
                let res = source.extract_chunks(book_id, entries[slot]);
                if let Ok(mut guard) = slots[slot].lock() {
                    *guard = Some(res);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(entries.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .map_err(|_| ZimtoniteError::Internal("chunk worker mutex poisoned".to_string()))?
            .ok_or_else(|| ZimtoniteError::Internal("missing chunk worker result".to_string()))?;
        out.push(res?);
    }
    Ok(out)
}

fn slice_wave_into_batches(
    mut records: Vec<SpoolChunkRecord>,
    max_batch_size: usize,
    max_batch_tokens: usize,
) -> Vec<Vec<SpoolChunkRecord>> {
    let cap_items = max_batch_size.max(1);
    let cap_tokens = max_batch_tokens.max(1);
    if records.is_empty() {
        return Vec::new();
    }

    if records.len() > cap_items {
        records.sort_by_key(|r| r.pointer.tokens);
    }

    let mut out = Vec::new();
    let mut current = Vec::with_capacity(cap_items.min(records.len()));
    let mut cur_tokens = 0_usize;

    for rec in records {
        let tok = usize::from(rec.pointer.tokens.max(1));
        if !current.is_empty() && (current.len() >= cap_items || cur_tokens + tok > cap_tokens) {
            out.push(std::mem::take(&mut current));
            cur_tokens = 0;
        }
        current.push(rec);
        cur_tokens += tok;
    }

    if !current.is_empty() {
        out.push(current);
    }
    out
}

async fn embed_batch_with_transient_retries(
    client: &Arc<dyn EmbeddingClient>,
    texts: &[String],
    max_retries_per_batch: usize,
    base_backoff_ms: u64,
) -> (Result<Vec<Vec<f32>>>, u64) {
    embed_batch_resilient(client, texts, max_retries_per_batch, base_backoff_ms, 0).await
}

fn embed_batch_resilient<'a>(
    client: &'a Arc<dyn EmbeddingClient>,
    texts: &'a [String],
    max_retries_per_batch: usize,
    base_backoff_ms: u64,
    depth: usize,
) -> BoxFuture<'a, (Result<Vec<Vec<f32>>>, u64)> {
    Box::pin(async move {
        if texts.is_empty() {
            return (Ok(Vec::new()), 0);
        }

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
                    if err.is_context_length_error() && depth < 6 {
                        if texts.len() > 1 {
                            let mid = texts.len() / 2;
                            let (left_res, left_retries) = embed_batch_resilient(
                                client,
                                &texts[..mid],
                                max_retries_per_batch,
                                base_backoff_ms,
                                depth + 1,
                            )
                            .await;
                            retries_used += left_retries;
                            let mut combined = match left_res {
                                Ok(v) => v,
                                Err(e) => return (Err(e), retries_used),
                            };
                            let (right_res, right_retries) = embed_batch_resilient(
                                client,
                                &texts[mid..],
                                max_retries_per_batch,
                                base_backoff_ms,
                                depth + 1,
                            )
                            .await;
                            retries_used += right_retries;
                            match right_res {
                                Ok(v) => {
                                    combined.extend(v);
                                    return (Ok(combined), retries_used);
                                }
                                Err(e) => return (Err(e), retries_used),
                            }
                        }

                        // Single oversized item: truncate if <= 10% over limit, else split and mean-pool.
                        let text = &texts[0];
                        if text.len() <= 1 {
                            return (Err(err), retries_used);
                        }
                        let bounds = err.context_length_bounds();
                        let within_ten_pct = matches!(
                            bounds,
                            Some((limit, actual)) if limit > 0 && actual <= limit + limit / 10
                        );

                        if within_ten_pct {
                            if let Some((limit, actual)) = bounds {
                                let target_bytes =
                                    (text.len().saturating_mul(limit).saturating_mul(85)
                                        / (actual.max(1).saturating_mul(100)))
                                    .max(32)
                                    .min(text.len().saturating_sub(1));
                                let truncated = truncate_text_for_embed_retry(text, target_bytes);
                                tracing::warn!(
                                    limit_tokens = limit,
                                    actual_tokens = actual,
                                    orig_bytes = text.len(),
                                    new_bytes = truncated.len(),
                                    "embedding chunk within 10% of context limit; truncating and retrying"
                                );
                                let one = [truncated];
                                let (res, r) = embed_batch_resilient(
                                    client,
                                    &one,
                                    max_retries_per_batch,
                                    base_backoff_ms,
                                    depth + 1,
                                )
                                .await;
                                retries_used += r;
                                return (res, retries_used);
                            }
                        }

                        let parts = match bounds {
                            Some((limit, actual)) if limit > 0 => (actual.saturating_mul(100))
                                .div_ceil((limit.saturating_mul(75)).max(1))
                                .clamp(2, 16),
                            _ => 2,
                        };
                        let segments = split_text_for_embed_retry(text, parts);
                        if segments.len() >= 2 {
                            tracing::warn!(
                                parts = segments.len(),
                                orig_bytes = text.len(),
                                "embedding chunk exceeded context limit by >10%; splitting and pooling vectors"
                            );
                            let (seg_res, r) = embed_batch_resilient(
                                client,
                                &segments,
                                max_retries_per_batch,
                                base_backoff_ms,
                                depth + 1,
                            )
                            .await;
                            retries_used += r;
                            return match seg_res {
                                Ok(vecs) => {
                                    let pooled = pool_and_normalize_vectors(&vecs);
                                    (pooled.map(|v| vec![v]), retries_used)
                                }
                                Err(e) => (Err(e), retries_used),
                            };
                        }

                        // Last-resort 20% truncation when the single item cannot split further.
                        let target_bytes = ((text.len().saturating_mul(4)) / 5)
                            .max(32)
                            .min(text.len().saturating_sub(1));
                        let truncated = truncate_text_for_embed_retry(text, target_bytes);
                        let one = [truncated];
                        let (res, r) = embed_batch_resilient(
                            client,
                            &one,
                            max_retries_per_batch,
                            base_backoff_ms,
                            depth + 1,
                        )
                        .await;
                        retries_used += r;
                        return (res, retries_used);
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
    })
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn truncate_text_for_embed_retry(text: &str, target_bytes: usize) -> String {
    let mut end = floor_char_boundary(text, target_bytes.min(text.len().saturating_sub(1)));
    if end == 0 {
        end = text.chars().next().map_or(0, char::len_utf8);
    }
    let min_ws = end.saturating_sub((end / 7).max(16));
    if let Some(rel_ws) = text[min_ws..end].rfind(char::is_whitespace) {
        let candidate = min_ws + rel_ws;
        if candidate > 0 {
            end = candidate;
        }
    }
    let trimmed = text[..end].trim();
    if trimmed.is_empty() {
        text[..end].to_string()
    } else {
        trimmed.to_string()
    }
}

fn split_text_for_embed_retry(text: &str, parts: usize) -> Vec<String> {
    let target_parts = parts.clamp(2, 16);
    if text.len() < target_parts * 2 {
        return Vec::new();
    }

    let mut cut_points = Vec::with_capacity(target_parts + 1);
    cut_points.push(0usize);
    let slack = (text.len() / (target_parts * 4)).max(16);

    for i in 1..target_parts {
        let prev = *cut_points.last().unwrap_or(&0);
        let ideal = floor_char_boundary(text, (text.len() * i) / target_parts);
        let mut chosen = ideal;

        let lo = floor_char_boundary(text, ideal.saturating_sub(slack)).max(prev + 1);
        let hi = floor_char_boundary(text, ideal.saturating_add(slack))
            .min(text.len().saturating_sub(1));
        if lo < hi {
            if let Some(rel) = text[lo..hi].rfind(char::is_whitespace) {
                let ws_idx = lo + rel + text[lo + rel..].chars().next().map_or(1, char::len_utf8);
                if ws_idx > prev && ws_idx < text.len() {
                    chosen = ws_idx;
                }
            }
        }

        if chosen > prev && chosen < text.len() {
            cut_points.push(chosen);
        }
    }
    cut_points.push(text.len());

    let mut out = Vec::new();
    for win in cut_points.windows(2) {
        let seg = text[win[0]..win[1]].trim();
        if !seg.is_empty() && seg.len() < text.len() {
            out.push(seg.to_string());
        }
    }
    out
}

fn pool_and_normalize_vectors(vectors: &[Vec<f32>]) -> Result<Vec<f32>> {
    let first = vectors.first().ok_or_else(|| {
        ZimtoniteError::Embedding("cannot pool empty vector segment list".to_string())
    })?;
    let dims = first.len();
    if dims == 0 {
        return Err(ZimtoniteError::Embedding(
            "cannot pool 0-dimensional vectors".to_string(),
        ));
    }
    let mut sum = vec![0.0_f32; dims];
    for v in vectors {
        if v.len() != dims {
            return Err(ZimtoniteError::Embedding(format!(
                "segment vector dimension mismatch while pooling: expected {dims}, got {}",
                v.len()
            )));
        }
        for (acc, &val) in sum.iter_mut().zip(v.iter()) {
            *acc += val;
        }
    }
    let count = vectors.len() as f32;
    for acc in &mut sum {
        *acc /= count;
    }
    Ok(truncate_and_l2_normalize(&sum, dims))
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

        fn find_resumable_job(&self, book_id: u32, mode: JobMode) -> Result<Option<JobRecord>> {
            let guard = self.jobs.lock().expect("lock");
            let mut candidates: Vec<_> = guard
                .values()
                .filter(|j| {
                    j.book_id == book_id
                        && j.mode == mode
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

    fn external_runner(
        cfg: &Config,
        stores: &Arc<MemStores>,
        embedder: &Arc<MockEmbedder>,
        external_embed: bool,
    ) -> JobRunner {
        external_runner_mode(cfg, stores, embedder, external_embed, JobMode::Full)
    }

    fn external_runner_mode(
        cfg: &Config,
        stores: &Arc<MemStores>,
        embedder: &Arc<MockEmbedder>,
        external_embed: bool,
        mode: JobMode,
    ) -> JobRunner {
        let opts = JobRunnerOptions {
            mode,
            keyword_batch_articles: 2,
            external_embed,
            external_shard_chunks: 2,
            ..Default::default()
        };
        JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder.clone())),
            opts,
        )
    }

    fn write_fake_colab_vectors(dir: &Path, shard: &crate::index::ExternalShard, dims: u32) {
        use crate::index::external::{read_chunk_shard_ids, write_vector_shard, VectorShardDtype};
        let ids = read_chunk_shard_ids(&dir.join(&shard.chunks_file)).expect("ids");
        // Reverse order: ingest must re-order by the chunk shard.
        let records: Vec<(u64, Vec<f32>)> = ids
            .iter()
            .rev()
            .map(|&id| {
                let mut v = vec![0.0_f32; dims as usize];
                v[(id as usize) % dims as usize] = 1.0;
                (id, v)
            })
            .collect();
        write_vector_shard(
            &dir.join(&shard.vectors_file),
            dims,
            VectorShardDtype::F16,
            &records,
        )
        .expect("write vecs");
    }

    #[tokio::test]
    async fn external_embed_exports_pauses_ingests_and_activates() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let mut prov = test_provider(false);
        prov.doc_prefix = Some("title: none | text: ".to_string());
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let embedder = Arc::new(MockEmbedder {
            cfg: prov.clone(),
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });

        // Run 1: Stage 1-2, export, pause awaiting vectors. Only the parity
        // reference batch may hit the HTTP embedder.
        let job = external_runner(&cfg, &stores, &embedder, true)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect("run 1");
        assert_eq!(job.status, JobStatus::Paused);
        assert_eq!(job.stage, JobStage::Embed);
        assert!(job
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("0/3 shards"));
        assert_eq!(embedder.calls.load(Ordering::SeqCst), 1);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Keyword);

        let export = external_embed_dir(&cfg.spool_dir, job.id);
        let manifest = read_external_manifest(&export)
            .expect("read")
            .expect("manifest");
        assert_eq!(manifest.shards.len(), 3);
        assert_eq!(manifest.reference_samples.len(), 5);
        assert!(manifest.reference_samples[0]
            .prompt
            .starts_with("title: none | text: Article 0 - Introduction"));

        // Run 2 (flag omitted: external mode is sticky): one shard ingested.
        write_fake_colab_vectors(&export, &manifest.shards[0], prov.dimensions);
        let job = external_runner(&cfg, &stores, &embedder, false)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect("run 2");
        assert_eq!(job.status, JobStatus::Paused);
        assert!(job
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("1/3 shards"));
        assert_eq!(job.items_done, 2);
        assert_eq!(
            embedder.calls.load(Ordering::SeqCst),
            1,
            "no HTTP embedding"
        );

        // Run 3: the rest arrive; Stage 4-5 activate and clean the export dir.
        for shard in &manifest.shards[1..] {
            write_fake_colab_vectors(&export, shard, prov.dimensions);
        }
        let job = external_runner(&cfg, &stores, &embedder, true)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect("run 3");
        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
        let active = book_index_dir(&cfg.indexes_dir, "test_wiki");
        assert_eq!(read_manifest(&active).expect("manifest").chunk_count, 5);
        let index = VectorBookIndex::view(&active.join(VECTORS_FILENAME), NormalizationKind::L2)
            .expect("view");
        let mut probe = vec![0.0_f32; prov.dimensions as usize];
        probe[3] = 1.0;
        let hits = index.search(&probe, 1).expect("search");
        assert_eq!(hits[0].chunk_id, 3, "chunk 3 was embedded as one-hot dim 3");
        assert!(!export.exists(), "export dir with article text is deleted");
        assert!(!chunk_spool_path(&cfg.spool_dir, job.id).exists());

        // Run 4: nothing to do; an accidental rerun must not start a new export.
        let err = external_runner(&cfg, &stores, &embedder, true)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect_err("already indexed");
        assert!(err.to_string().contains("up-to-date"), "{err}");
    }

    #[tokio::test]
    async fn external_embed_semantic_mode_skips_keyword_index() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let embedder = Arc::new(MockEmbedder {
            cfg: prov.clone(),
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });
        let runner =
            |ext| external_runner_mode(&cfg, &stores, &embedder, ext, JobMode::SemanticOnly);

        let job = runner(true)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect("export run");
        assert_eq!(job.status, JobStatus::Paused);
        assert_eq!(job.mode, JobMode::SemanticOnly);
        let active = book_index_dir(&cfg.indexes_dir, "test_wiki");
        let staging = book_staging_dir_for_mode(&cfg.indexes_dir, "test_wiki", job.mode);
        assert!(
            !active.join(TANTIVY_SUBDIR).exists(),
            "no keyword index built"
        );
        assert!(
            !staging.join(TANTIVY_SUBDIR).exists(),
            "no keyword index staged"
        );
        assert_ne!(stores.get_book_by_id(1).index_status, IndexStatus::Keyword);

        let export = external_embed_dir(&cfg.spool_dir, job.id);
        let manifest = read_external_manifest(&export)
            .expect("read")
            .expect("manifest");
        assert_eq!(manifest.total_chunks, 5);
        for shard in &manifest.shards {
            write_fake_colab_vectors(&export, shard, prov.dimensions);
        }

        let job = runner(false)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect("ingest run");
        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(read_manifest(&active).expect("manifest").chunk_count, 5);
        assert!(active.join(VECTORS_FILENAME).exists());
        assert!(!active.join(TANTIVY_SUBDIR).exists());
        assert!(!export.exists());

        let err = runner(true)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(5),
                JobControl::new().1,
            )
            .await
            .expect_err("already indexed");
        assert!(err.to_string().contains("up-to-date"), "{err}");
    }

    #[tokio::test]
    async fn external_embed_rejects_keyword_mode() {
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
        let err = external_runner_mode(&cfg, &stores, &embedder, true, JobMode::KeywordOnly)
            .run(
                "test_wiki",
                Some("prov-1"),
                test_source(2),
                JobControl::new().1,
            )
            .await
            .expect_err("keyword mode rejected");
        assert!(
            err.to_string().contains("--mode full or --mode semantic"),
            "{err}"
        );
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

    #[tokio::test]
    async fn runs_keyword_only_and_semantic_only_in_parallel_and_activates_semantic() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let embedder = Arc::new(MockEmbedder {
            cfg: prov.clone(),
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });
        let stores = MemStores::new(test_book(), Some(prov));
        let source = test_source(8);

        let kw_runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder.clone())),
            JobRunnerOptions {
                mode: JobMode::KeywordOnly,
                worker_threads: 4,
                keyword_batch_articles: 3,
                ..Default::default()
            },
        );
        let sem_runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder.clone())),
            JobRunnerOptions {
                mode: JobMode::SemanticOnly,
                worker_threads: 2,
                initial_embed_batch_size: 3,
                max_embed_batch_size: 3,
                ..Default::default()
            },
        );

        let (_c1, t1) = JobControl::new();
        let (_c2, t2) = JobControl::new();
        let (kw_res, sem_res) = tokio::join!(
            kw_runner.run("test_wiki", None, source.clone(), t1),
            sem_runner.run("test_wiki", Some("prov-1"), source, t2),
        );
        let kw_job = kw_res.expect("keyword job completes");
        let sem_job = sem_res.expect("semantic job completes");

        assert_eq!(kw_job.status, JobStatus::Completed);
        assert_eq!(kw_job.mode, JobMode::KeywordOnly);
        assert_eq!(sem_job.status, JobStatus::Completed);
        assert_eq!(sem_job.mode, JobMode::SemanticOnly);
        assert!(sem_job.tokens_processed > 0);
        let sem_ckpt: JobCheckpoint =
            serde_json::from_str(sem_job.checkpoint.as_deref().expect("checkpoint"))
                .expect("valid checkpoint");
        assert!(sem_ckpt.articles_processed > 0);
        assert!(sem_ckpt.indexed_articles > 0);
        assert!(!chunk_spool_path(&cfg.spool_dir, kw_job.id).exists());
        assert!(!vector_spool_path(&cfg.spool_dir, sem_job.id).exists());

        let active = book_index_dir(&cfg.indexes_dir, "test_wiki");
        assert!(active.join(TANTIVY_SUBDIR).exists());
        assert!(active.join(VECTORS_FILENAME).exists());
        assert!(active.join(MANIFEST_FILENAME).exists());
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
    }

    #[tokio::test]
    async fn semantic_only_can_finish_before_keyword_only() {
        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let embedder = Arc::new(MockEmbedder {
            cfg: prov.clone(),
            fail_always: AtomicBool::new(false),
            fail_once_at_call: None,
            calls: AtomicUsize::new(0),
            pause_after_calls: None,
        });
        let stores = MemStores::new(test_book(), Some(prov));
        let source = test_source(5);

        let sem_runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder.clone())),
            JobRunnerOptions {
                mode: JobMode::SemanticOnly,
                ..Default::default()
            },
        );
        let (_c1, t1) = JobControl::new();
        let sem_job = sem_runner
            .run("test_wiki", Some("prov-1"), source.clone(), t1)
            .await
            .expect("semantic job");
        assert_eq!(sem_job.status, JobStatus::Completed);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::None);

        let kw_runner = JobRunner::new(
            cfg.clone(),
            stores.clone(),
            stores.clone(),
            stores.clone(),
            Arc::new(MockFactory(embedder)),
            JobRunnerOptions {
                mode: JobMode::KeywordOnly,
                ..Default::default()
            },
        );
        let (_c2, t2) = JobControl::new();
        let kw_job = kw_runner
            .run("test_wiki", None, source, t2)
            .await
            .expect("keyword job");
        assert_eq!(kw_job.status, JobStatus::Completed);
        assert_eq!(stores.get_book_by_id(1).index_status, IndexStatus::Semantic);
        assert_eq!(
            stores.get_book_by_id(1).provider_id.as_deref(),
            Some("prov-1")
        );
    }

    #[test]
    fn slice_wave_sorts_by_length_and_respects_token_and_count_budgets() {
        let make_rec = |id: u64, tokens: u16| SpoolChunkRecord {
            pointer: crate::types::ChunkPointer {
                chunk_id: id,
                book_id: 1,
                entry_idx: id as u32,
                section_ord: 0,
                para_start: 0,
                para_end: 1,
                kind: crate::types::ChunkKind::Lead,
                tokens,
                text_hash: id,
            },
            title: "T".to_string(),
            section_title: "S".to_string(),
            text: "x".to_string(),
        };

        let records = vec![
            make_rec(1, 450),
            make_rec(2, 40),
            make_rec(3, 500),
            make_rec(4, 30),
            make_rec(5, 350),
        ];

        let batches = slice_wave_into_batches(records, 2, 500);
        assert_eq!(batches.len(), 4);
        assert_eq!(
            batches[0]
                .iter()
                .map(|r| r.pointer.tokens)
                .collect::<Vec<_>>(),
            vec![30, 40]
        );
        assert_eq!(
            batches[1]
                .iter()
                .map(|r| r.pointer.tokens)
                .collect::<Vec<_>>(),
            vec![350]
        );
        assert_eq!(
            batches[2]
                .iter()
                .map(|r| r.pointer.tokens)
                .collect::<Vec<_>>(),
            vec![450]
        );
        assert_eq!(
            batches[3]
                .iter()
                .map(|r| r.pointer.tokens)
                .collect::<Vec<_>>(),
            vec![500]
        );
    }

    #[tokio::test]
    async fn cancellation_token_wait_for_stop_interrupts_slow_in_flight_stage_embed() {
        struct SlowEmbedder(ProviderConfig);

        #[async_trait]
        impl EmbeddingClient for SlowEmbedder {
            fn config(&self) -> &ProviderConfig {
                &self.0
            }

            async fn embed_documents(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok(Vec::new())
            }

            async fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
                Ok(vec![1.0; 4])
            }

            async fn test_connection(&self) -> Result<ProviderTestResult> {
                Ok(ProviderTestResult {
                    reachable: true,
                    model: "slow".to_string(),
                    dimensions: 4,
                    latency_ms: 1,
                })
            }
        }

        struct SlowFactory(Arc<SlowEmbedder>);

        #[async_trait]
        impl EmbedderFactory for SlowFactory {
            async fn create_client(
                &self,
                _config: &ProviderConfig,
            ) -> Result<Arc<dyn EmbeddingClient>> {
                Ok(self.0.clone())
            }
        }

        let dir = TempDir::new().expect("temp dir");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let prov = test_provider(false);
        let stores = MemStores::new(test_book(), Some(prov.clone()));
        let embedder = Arc::new(SlowEmbedder(prov));
        let runner = JobRunner::new(
            cfg,
            stores.clone(),
            stores.clone(),
            stores,
            Arc::new(SlowFactory(embedder)),
            JobRunnerOptions {
                mode: JobMode::SemanticOnly,
                ..Default::default()
            },
        );
        let (control, token) = JobControl::new();
        let pause_ctrl = control.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            pause_ctrl.pause();
        });

        let started = Instant::now();
        let res = runner
            .run("test_wiki", Some("prov-1"), test_source(4), token)
            .await
            .expect("clean pause");
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(res.status, JobStatus::Paused);
    }

    #[test]
    fn parses_vllm_context_length_bounds() {
        let msg = r#"embedding provider 'Local OpenAI-compatible (google/embeddinggemma-2)' returned HTTP 400 Bad Request: {"error":{"message":"This model's maximum context length is 8192 tokens. However, your prompt contains at least 8193 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt."}}"#;
        let err = ZimtoniteError::Embedding(msg.to_string());
        assert!(err.is_context_length_error());
        assert_eq!(err.context_length_bounds(), Some((8192, 8193)));

        let auth_err =
            ZimtoniteError::Embedding("returned HTTP 401 Unauthorized: invalid key".to_string());
        assert!(!auth_err.is_context_length_error());
        assert_eq!(auth_err.context_length_bounds(), None);
    }

    #[tokio::test]
    async fn embed_batch_recovers_from_context_length_via_truncate_and_split_pool() {
        struct ContextLimitEmbedder {
            cfg: ProviderConfig,
            max_chars: usize,
        }

        #[async_trait]
        impl EmbeddingClient for ContextLimitEmbedder {
            fn config(&self) -> &ProviderConfig {
                &self.cfg
            }

            async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
                for t in texts {
                    if t.len() > self.max_chars {
                        let actual = (t.len() * 100) / self.max_chars * 8192 / 100;
                        return Err(ZimtoniteError::Embedding(format!(
                            "This model's maximum context length is {} tokens. However, your prompt contains at least {} input tokens, which exceeds this limit.",
                            8192,
                            actual.max(8193)
                        )));
                    }
                }
                Ok(texts
                    .iter()
                    .enumerate()
                    .map(|(i, _)| truncate_and_l2_normalize(&[1.0, (i + 1) as f32, 0.0, 0.0], 4))
                    .collect())
            }

            async fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }

            async fn test_connection(&self) -> Result<ProviderTestResult> {
                Ok(ProviderTestResult {
                    reachable: true,
                    model: "ctx".to_string(),
                    dimensions: 4,
                    latency_ms: 1,
                })
            }
        }

        let client: Arc<dyn EmbeddingClient> = Arc::new(ContextLimitEmbedder {
            cfg: test_provider(false),
            max_chars: 200,
        });

        // 1. Mixed batch with one normal item and one ~5% over-limit item (bisects + truncates).
        let normal = "short normal text".to_string();
        let slightly_over = vec!["ab"; 70].join(" "); // 209 chars (~4.5% over 200-char limit)
        let (vecs, _) =
            embed_batch_with_transient_retries(&client, &[normal, slightly_over], 2, 1).await;
        let vecs = vecs.expect("mixed batch recovers");
        assert_eq!(vecs.len(), 2);

        // 2. Single item >250% over limit splits into sub-windows and returns an L2-normalized pooled vector.
        let way_over = vec!["word"; 120].join(" "); // 599 chars (~3x limit)
        let (pooled_res, _) = embed_batch_with_transient_retries(&client, &[way_over], 2, 1).await;
        let pooled_vecs = pooled_res.expect("huge single item recovers via split + pool");
        assert_eq!(pooled_vecs.len(), 1);
        let norm: f32 = pooled_vecs[0].iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "expected L2 norm 1.0, got {norm}"
        );
    }
}
