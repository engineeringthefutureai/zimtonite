//! Durable 5-stage indexing pipeline (Tantivy BM25, spool, embedding, usearch HNSW, manifest).

pub mod batch_pool;
pub mod bundle;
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

use crate::app::AppRuntime;
use crate::config::{Config, ExportArgs, ImportArgs, IndexArgs};
use crate::error::Result;
use crate::types::JobRecord;

/// Executes (or resumes) the durable 5-stage indexing pipeline for a book.
pub async fn run_index_job(config: &Config, args: &IndexArgs) -> Result<JobRecord> {
    let runtime = AppRuntime::open(config.clone())?;
    let mut options = JobRunnerOptions {
        mode: args.mode,
        confirm_cost: args.confirm_cost,
        max_cost_usd: args.max_cost_usd,
        reindex: args.reindex,
        ..Default::default()
    };
    if let Some(threads) = args.threads {
        options.worker_threads = threads.clamp(1, 32);
    }
    if let Some(secs) = args.batch_probe_secs {
        options.batch_probe_interval = std::time::Duration::from_secs(secs.max(1));
    }
    runtime
        .run_index_headless_with_batch_urls(
            &args.book,
            args.provider.as_deref(),
            &args.batch_urls,
            options,
        )
        .await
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
