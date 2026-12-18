//! Durable 5-stage indexing pipeline (Tantivy BM25, spool, embedding, usearch HNSW, manifest).

pub mod batch_pool;
pub mod bundle;
pub mod external;
pub mod manifest;
pub mod runner;
pub mod spool;
pub mod tantivy_store;
pub mod traits;
pub mod vector_store;
pub mod watcher;

pub use batch_pool::{BatchEndpoint, BatchEndpointPool};
pub use bundle::{
    export_book_bundle, import_book_bundle, peek_bundle_metadata, BundleMetadata, BundleParts,
    ImportBundleReport, BUNDLE_FORMAT_VERSION, BUNDLE_METADATA_FILENAME,
};
pub use external::{
    external_embed_dir, ExternalManifest, ExternalShard, ReferenceSample,
    DEFAULT_EXTERNAL_SHARD_CHUNKS, EXTERNAL_MANIFEST_FILENAME,
};
pub use manifest::{
    activate_staging_dir, book_index_dir, book_staging_dir, book_staging_dir_for_mode,
    manifest_path, promote_staging_item, read_manifest, verify_manifest,
    verify_provider_matches_manifest, write_manifest_atomic, MANIFEST_FILENAME, TANTIVY_SUBDIR,
    VECTORS_FILENAME,
};
pub use runner::{
    active_index_exists, CancellationToken, JobCheckpoint, JobControl, JobControlSignal, JobRunner,
    JobRunnerOptions, RateTracker,
};
pub use spool::{
    aliases_spool_path, chunk_spool_path, delete_spool, read_aliases_spool, vector_spool_path,
    write_aliases_spool, SpoolChunkRecord, SpoolReader, SpoolWriter, VectorSpoolReader,
    VectorSpoolWriter,
};
pub use tantivy_store::{
    normalize_title_key, Bm25Hit, TantivyBookIndex, TantivyBookWriter, TantivyFields,
    DEFAULT_TANTIVY_HEAP_BYTES,
};
pub use traits::{
    BookStore, ChunkSource, EmbedderFactory, JobStore, ProviderStore, SourceArticleMeta,
};
pub use vector_store::{normalize_l2, VectorBookIndex, VectorHit};
pub use watcher::{scan_zims_dir, ZimDirWatcher, ZimWatchEvent};

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use tokio::sync::broadcast;

use crate::app::{AppRuntime, BatchProviderOverrides};
use crate::config::{Config, ExportArgs, ImportArgs, IndexArgs};
use crate::error::{Result, ZimtoniteError};
use crate::types::{JobMode, JobProgressEvent, JobRecord, JobStage, JobStatus};

/// Formats an integer with ASCII comma thousands separators for CLI output.
pub fn format_cli_count(value: u64) -> String {
    let raw = value.to_string();
    let len = raw.len();
    let mut out = String::with_capacity(len + len / 3);
    for (idx, ch) in raw.chars().enumerate() {
        if idx > 0 && (len - idx) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Formats seconds as a compact CLI duration (`Xh Ym`, `Ym Zs`, or `Zs`).
pub fn format_cli_duration(seconds: u64) -> String {
    if seconds >= 3600 {
        format!("{}h {}m", seconds / 3600, (seconds % 3600) / 60)
    } else if seconds >= 60 {
        format!("{}m {}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

/// CLI label for a stage. A Semantic-mode job only reaches Stage 2 to write
/// the chunk spool for `--external-embed`, so it is not shown as keyword work.
fn cli_stage_label(mode: JobMode, stage: JobStage) -> &'static str {
    match (mode, stage) {
        (JobMode::SemanticOnly, JobStage::KeywordIndex) => "spool",
        _ => stage.as_str(),
    }
}

/// Formats a single [`JobProgressEvent`] into a concise human-readable `stderr` line.
pub fn format_cli_progress_line(ev: &JobProgressEvent) -> String {
    let mut line = String::with_capacity(160);
    // Stage 2 rate and ETA are per HTML article, so its progress is shown in
    // articles too; raw ZIM entries (redirects, media) follow as context.
    let by_articles = ev.stage == JobStage::KeywordIndex && ev.total_html_articles > 0;
    let (done, total, unit) = if by_articles {
        (ev.articles_processed, ev.total_html_articles, " articles")
    } else {
        (ev.items_done, ev.items_total, "")
    };
    let _ = write!(
        line,
        "[stage {}/5 {}] {} {}",
        ev.stage.stage_number(),
        cli_stage_label(ev.mode, ev.stage),
        ev.book_slug,
        format_cli_count(done)
    );
    if total > 0 {
        let pct = (done.min(total) as f64 / total as f64) * 100.0;
        let _ = write!(line, "/{}{unit} ({pct:.1}%)", format_cli_count(total));
    }
    if by_articles && ev.items_total > 0 {
        let _ = write!(
            line,
            " | entries={}/{}",
            format_cli_count(ev.items_done),
            format_cli_count(ev.items_total)
        );
    }
    if ev.rate_per_sec > 0.0 {
        let unit = if ev.rate_unit.trim().is_empty() {
            "items/s"
        } else {
            ev.rate_unit.trim()
        };
        let _ = write!(line, " | {:.1} {unit}", ev.rate_per_sec);
    }
    if ev.chunks_processed > 0 {
        let _ = write!(line, " | chunks={}", format_cli_count(ev.chunks_processed));
    }
    if ev.tokens_processed > 0 {
        let _ = write!(line, " | tokens={}", format_cli_count(ev.tokens_processed));
    }
    if ev.spend_usd > 0.0 {
        let _ = write!(line, " | spend=${:.4}", ev.spend_usd);
    }
    if ev.error_count > 0 {
        let _ = write!(line, " | errors={}", format_cli_count(ev.error_count));
    }
    if ev.elapsed_secs > 0 {
        let _ = write!(line, " | elapsed={}", format_cli_duration(ev.elapsed_secs));
    }
    if let Some(eta) = ev.eta_seconds {
        let _ = write!(line, " | eta={}", format_cli_duration(eta));
    }
    if ev.status != JobStatus::Running {
        let _ = write!(line, " | status={}", ev.status.as_str());
    }
    if let Some(msg) = ev
        .message
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    {
        let _ = write!(line, " | {msg}");
    }
    line
}

fn spawn_cli_progress_reporter(
    mut rx: broadcast::Receiver<JobProgressEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut last_printed: Option<Instant> = None;
        let mut last_state: Option<(JobStage, JobStatus)> = None;
        let min_interval = Duration::from_secs(2);

        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let transition = last_state != Some((ev.stage, ev.status));
                    let has_msg = ev.message.as_deref().is_some_and(|m| !m.trim().is_empty());
                    let due = last_printed.is_none_or(|t| t.elapsed() >= min_interval);
                    if transition || has_msg || due {
                        eprintln!("{}", format_cli_progress_line(&ev));
                        last_printed = Some(Instant::now());
                        last_state = Some((ev.stage, ev.status));
                    }
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    eprintln!("[progress] skipped {skipped} intermediate events");
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    })
}

/// Executes (or resumes) the durable 5-stage indexing pipeline for a book.
/// Returns the batch endpoint API key from `--batch-api-key` or the file named by
/// `--batch-api-key-file` (trimmed). An unreadable or empty key file is an error.
fn resolve_batch_api_key(args: &IndexArgs) -> Result<Option<String>> {
    if let Some(key) = &args.batch_api_key {
        return Ok(Some(key.clone()));
    }
    let Some(path) = &args.batch_api_key_file else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path).map_err(|err| {
        ZimtoniteError::Config(format!(
            "cannot read batch API key file '{}': {err}",
            path.display()
        ))
    })?;
    let key = raw.trim();
    if key.is_empty() {
        return Err(ZimtoniteError::Config(format!(
            "batch API key file '{}' is empty",
            path.display()
        )));
    }
    Ok(Some(key.to_string()))
}

pub async fn run_index_job(config: &Config, args: &IndexArgs) -> Result<JobRecord> {
    eprintln!(
        "opening library and scanning ZIM archives in {} ...",
        config.zims_dir.display()
    );
    let runtime = AppRuntime::open(config.clone())?;
    let mut options = JobRunnerOptions {
        mode: args.mode,
        confirm_cost: args.confirm_cost,
        max_cost_usd: args.max_cost_usd,
        reindex: args.reindex,
        external_embed: args.external_embed,
        ..Default::default()
    };
    if let Some(shard_chunks) = args.external_shard_chunks {
        options.external_shard_chunks = shard_chunks.clamp(1_000, 2_000_000);
    }
    if let Some(threads) = args.threads {
        options.worker_threads = threads.clamp(1, 32);
    }
    if let Some(secs) = args.batch_probe_secs {
        options.batch_probe_interval = Duration::from_secs(secs.max(1));
    }
    if let Some(conc) = args.concurrency {
        options.embed_concurrency_per_endpoint = conc.clamp(1, 16);
    }
    if let Some(max_bs) = args.max_batch_size {
        let clamped = max_bs.clamp(1, 1024);
        options.max_embed_batch_size = clamped;
        options.initial_embed_batch_size = options.initial_embed_batch_size.min(clamped);
    }
    if let Some(max_tok) = args.max_batch_tokens {
        options.max_embed_batch_tokens = max_tok.clamp(512, 131_072);
    }

    eprintln!(
        "starting {} indexing for '{}' (threads={}, concurrency={}, provider={}) ...",
        args.mode.as_str(),
        args.book,
        options.worker_threads,
        options.embed_concurrency_per_endpoint,
        args.provider.as_deref().unwrap_or("default")
    );

    let overrides = BatchProviderOverrides {
        batch_urls: args.batch_urls.clone(),
        api_key: resolve_batch_api_key(args)?,
        model: args.batch_model.clone(),
    };

    let reporter = spawn_cli_progress_reporter(runtime.subscribe_all_job_events());
    let result = runtime
        .run_index_headless_with_overrides(
            &args.book,
            args.provider.as_deref(),
            &overrides,
            options,
        )
        .await;
    reporter.abort();

    let record = result?;
    eprintln!(
        "[done] book={} job={} mode={} status={} stage={} items={}/{} tokens={} spend=${:.4}",
        record.book_slug,
        record.id,
        record.mode.as_str(),
        record.status.as_str(),
        record.stage.as_str(),
        format_cli_count(record.items_done),
        format_cli_count(record.items_total),
        format_cli_count(record.tokens_processed),
        record.spend_usd,
    );
    if record.status == JobStatus::Paused {
        if let Some(reason) = record.last_error.as_deref() {
            eprintln!("[paused] {reason}");
        }
    }
    Ok(record)
}

/// Exports a book's active index artifacts into a portable `.tar.zst` bundle file.
pub async fn run_export_bundle(config: &Config, args: &ExportArgs) -> Result<BundleMetadata> {
    let runtime = AppRuntime::open(config.clone())?;
    runtime
        .export_index_bundle_to_path(&args.book, &args.output, args.parts)
        .await
}

/// Imports a portable `.tar.zst` index bundle into the active data directory.
pub async fn run_import_bundle(config: &Config, args: &ImportArgs) -> Result<ImportBundleReport> {
    let runtime = AppRuntime::open(config.clone())?;
    runtime
        .import_index_bundle_from_path(&args.bundle, args.book.as_deref())
        .await
}

#[cfg(test)]
mod tests {
    use chrono::Utc;
    use uuid::Uuid;

    use clap::Parser;

    use super::{
        format_cli_count, format_cli_duration, format_cli_progress_line, resolve_batch_api_key,
    };
    use crate::config::{Cli, Command, IndexArgs};
    use crate::types::{JobMode, JobProgressEvent, JobStage, JobStatus};

    fn index_args(extra: &[&str]) -> IndexArgs {
        let mut argv = vec!["zimtonite", "index", "wiki_en"];
        argv.extend_from_slice(extra);
        match Cli::try_parse_from(argv).expect("index cli parses").command {
            Command::Index(args) => args,
            other => panic!("expected index subcommand, got {other:?}"),
        }
    }

    #[test]
    fn batch_api_key_is_read_from_a_file() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let key_file = dir.path().join("key");
        std::fs::write(&key_file, "  file-secret\n").expect("write key");
        let path = key_file.to_str().expect("utf8 path");

        let args = index_args(&["--batch-api-key-file", path]);
        assert_eq!(
            resolve_batch_api_key(&args).expect("key").as_deref(),
            Some("file-secret")
        );

        let args = index_args(&["--batch-api-key", "inline"]);
        assert_eq!(
            resolve_batch_api_key(&args).expect("key").as_deref(),
            Some("inline")
        );
        assert!(resolve_batch_api_key(&index_args(&[]))
            .expect("no key")
            .is_none());

        std::fs::write(&key_file, " \n").expect("write empty key");
        let err = resolve_batch_api_key(&index_args(&["--batch-api-key-file", path]))
            .expect_err("empty key file");
        assert!(err.to_string().contains("is empty"));

        let missing = dir.path().join("missing");
        let missing = missing.to_str().expect("utf8 path");
        assert!(resolve_batch_api_key(&index_args(&["--batch-api-key-file", missing])).is_err());

        assert!(Cli::try_parse_from([
            "zimtonite",
            "index",
            "wiki_en",
            "--batch-api-key",
            "inline",
            "--batch-api-key-file",
            path,
        ])
        .is_err());
    }

    #[test]
    fn cli_progress_formatter_renders_stage_rate_eta_and_status() {
        let ev = JobProgressEvent {
            job_id: Uuid::nil(),
            book_id: 1,
            book_slug: "wikipedia_en_all".to_string(),
            mode: JobMode::KeywordOnly,
            stage: JobStage::KeywordIndex,
            status: JobStatus::Running,
            items_done: 173_240,
            items_total: 10_000_000,
            rate_per_sec: 1245.5,
            eta_seconds: Some(7890),
            tokens_processed: 42_000_000,
            spend_usd: 0.0,
            error_count: 0,
            retry_count: 0,
            articles_processed: 173_240,
            total_html_articles: 10_000_000,
            indexed_articles: 165_000,
            chunks_processed: 512_000,
            tokens_estimated: 120_000_000,
            elapsed_secs: 139,
            rate_unit: "articles/s".to_string(),
            message: None,
            timestamp: Utc::now(),
        };

        let line = format_cli_progress_line(&ev);
        assert_eq!(
            line,
            "[stage 2/5 keyword_index] wikipedia_en_all 173,240/10,000,000 articles (1.7%) | entries=173,240/10,000,000 | 1245.5 articles/s | chunks=512,000 | tokens=42,000,000 | elapsed=2m 19s | eta=2h 11m"
        );
        assert_eq!(format_cli_count(0), "0");
        assert_eq!(format_cli_duration(45), "45s");

        let paused = JobProgressEvent {
            stage: JobStage::Embed,
            status: JobStatus::Paused,
            spend_usd: 1.25,
            error_count: 2,
            eta_seconds: None,
            message: Some("waiting for batch worker".to_string()),
            ..ev
        };
        let paused_line = format_cli_progress_line(&paused);
        assert!(paused_line.contains("[stage 3/5 embed]"));
        assert!(paused_line.contains("spend=$1.2500"));
        assert!(paused_line.contains("errors=2"));
        assert!(paused_line.contains("status=paused"));
        assert!(paused_line.contains("waiting for batch worker"));

        let spool = JobProgressEvent {
            mode: JobMode::SemanticOnly,
            stage: JobStage::KeywordIndex,
            status: JobStatus::Running,
            message: None,
            ..paused
        };
        let spool = JobProgressEvent {
            items_done: 17_000_000,
            items_total: 30_000_000,
            articles_processed: 5_000_000,
            total_html_articles: 7_000_000,
            ..spool
        };
        let spool_line = format_cli_progress_line(&spool);
        assert!(
            spool_line.starts_with(
                "[stage 2/5 spool] wikipedia_en_all 5,000,000/7,000,000 articles (71.4%) | \
                 entries=17,000,000/30,000,000"
            ),
            "{spool_line}"
        );
    }
}
