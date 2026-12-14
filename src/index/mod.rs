//! Durable 5-stage indexing pipeline (Tantivy BM25, spool, embedding, usearch HNSW, manifest).

use crate::config::{Config, IndexArgs};
use crate::error::{Result, ZimtoniteError};
use crate::types::JobRecord;

/// Executes (or resumes) the durable 5-stage indexing pipeline for a book.
pub async fn run_index_job(config: &Config, args: &IndexArgs) -> Result<JobRecord> {
    let _ = (config, args);
    Err(ZimtoniteError::Index(
        "run_index_job not yet implemented".to_string(),
    ))
}
