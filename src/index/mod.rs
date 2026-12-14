//! Durable 5-stage indexing pipeline (Tantivy BM25, spool, embedding, usearch HNSW, manifest).

pub mod manifest;
pub mod runner;
pub mod spool;
pub mod tantivy_store;
pub mod traits;
pub mod vector_store;
pub mod watcher;

pub use manifest::{
    activate_staging_dir, book_index_dir, book_staging_dir, manifest_path, promote_staging_item,
    read_manifest, verify_manifest, verify_provider_matches_manifest, write_manifest_atomic,
    MANIFEST_FILENAME, TANTIVY_SUBDIR, VECTORS_FILENAME,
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

use crate::config::{Config, IndexArgs};
use crate::error::{Result, ZimtoniteError};
use crate::types::JobRecord;

/// Executes (or resumes) the durable 5-stage indexing pipeline for a book.
pub async fn run_index_job(config: &Config, args: &IndexArgs) -> Result<JobRecord> {
    let _ = (config, args);
    Err(ZimtoniteError::Index(
        "run_index_job requires Wave 3 ZimArchive/Database trait wiring".to_string(),
    ))
}
