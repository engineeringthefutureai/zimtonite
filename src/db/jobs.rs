//! Durable indexing job state, stage checkpoints, and job logs backed by SQLite.

use std::str::FromStr;

use chrono::Utc;
use rusqlite::{params, OptionalExtension, Row};
use uuid::Uuid;

use crate::db::models::{JobCheckpoint, JobLogEntry};
use crate::db::{from_sql_u32, from_sql_u64, parse_ts, to_sql_i64, Database};
use crate::error::{Result, ZimtoniteError};
use crate::types::{JobMode, JobRecord, JobStage, JobStatus};

const JOB_SELECT_COLS: &str = "id, book_id, book_slug, provider_id, stage, status, \
    items_done, items_total, tokens_processed, estimated_cost_usd, spend_usd, \
    error_count, retry_count, last_error, checkpoint, created_at, updated_at, completed_at, mode";

const CHECKPOINT_SELECT_COLS: &str = "job_id, stage, done, total, processed_articles, \
    processed_chunks, tokens_sent, spend_usd, errors, retries, status, error_message, \
    payload, updated_at";

impl Database {
    /// Persists a new indexing job record.
    pub fn create_job(&self, job: &JobRecord) -> Result<()> {
        let items_done = to_sql_i64(job.items_done)?;
        let items_total = to_sql_i64(job.items_total)?;
        let tokens_processed = to_sql_i64(job.tokens_processed)?;
        let error_count = to_sql_i64(job.error_count)?;
        let retry_count = to_sql_i64(job.retry_count)?;
        let created_at = job.created_at.to_rfc3339();
        let updated_at = job.updated_at.to_rfc3339();
        let completed_at = job.completed_at.map(|ts| ts.to_rfc3339());

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO jobs (
                    id, book_id, book_slug, provider_id, stage, status,
                    items_done, items_total, tokens_processed, estimated_cost_usd, spend_usd,
                    error_count, retry_count, last_error, checkpoint,
                    created_at, updated_at, completed_at, mode
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
                params![
                    job.id.to_string(),
                    i64::from(job.book_id),
                    job.book_slug,
                    job.provider_id,
                    job.stage.as_str(),
                    job.status.as_str(),
                    items_done,
                    items_total,
                    tokens_processed,
                    job.estimated_cost_usd,
                    job.spend_usd,
                    error_count,
                    retry_count,
                    job.last_error,
                    job.checkpoint,
                    created_at,
                    updated_at,
                    completed_at,
                    job.mode.as_str(),
                ],
            )?;
            Ok(())
        })
    }

    /// Fetches an indexing job by UUID.
    pub fn get_job(&self, id: Uuid) -> Result<Option<JobRecord>> {
        let sql = format!("SELECT {JOB_SELECT_COLS} FROM jobs WHERE id = ?1");
        self.with_conn(|conn| {
            conn.query_row(&sql, params![id.to_string()], row_to_job)
                .optional()?
                .transpose()
        })
    }

    /// Lists indexing jobs ordered newest-first, optionally filtered by `book_id` and `limit`.
    pub fn list_jobs(&self, book_id: Option<u32>, limit: Option<usize>) -> Result<Vec<JobRecord>> {
        let limit_val = limit.map(|n| i64::try_from(n).unwrap_or(i64::MAX));
        self.with_conn(|conn| {
            let mut jobs = Vec::new();
            match (book_id, limit_val) {
                (Some(bid), Some(lim)) => {
                    let sql = format!(
                        "SELECT {JOB_SELECT_COLS} FROM jobs WHERE book_id = ?1 \
                         ORDER BY created_at DESC LIMIT ?2"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let rows = stmt.query_map(params![i64::from(bid), lim], row_to_job)?;
                    for row in rows {
                        jobs.push(row??);
                    }
                }
                (Some(bid), None) => {
                    let sql = format!(
                        "SELECT {JOB_SELECT_COLS} FROM jobs WHERE book_id = ?1 \
                         ORDER BY created_at DESC"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let rows = stmt.query_map(params![i64::from(bid)], row_to_job)?;
                    for row in rows {
                        jobs.push(row??);
                    }
                }
                (None, Some(lim)) => {
                    let sql = format!(
                        "SELECT {JOB_SELECT_COLS} FROM jobs ORDER BY created_at DESC LIMIT ?1"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let rows = stmt.query_map(params![lim], row_to_job)?;
                    for row in rows {
                        jobs.push(row??);
                    }
                }
                (None, None) => {
                    let sql =
                        format!("SELECT {JOB_SELECT_COLS} FROM jobs ORDER BY created_at DESC");
                    let mut stmt = conn.prepare(&sql)?;
                    let rows = stmt.query_map([], row_to_job)?;
                    for row in rows {
                        jobs.push(row??);
                    }
                }
            }
            Ok(jobs)
        })
    }

    /// Lists jobs in `queued`, `running`, or `paused` status ordered oldest-first.
    pub fn list_active_jobs(&self) -> Result<Vec<JobRecord>> {
        let sql = format!(
            "SELECT {JOB_SELECT_COLS} FROM jobs \
             WHERE status IN ('queued', 'running', 'paused') \
             ORDER BY created_at ASC"
        );
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([], row_to_job)?;
            let mut jobs = Vec::new();
            for row in rows {
                jobs.push(row??);
            }
            Ok(jobs)
        })
    }

    /// Updates mutable progress and status fields of an existing job.
    pub fn update_job(&self, job: &JobRecord) -> Result<()> {
        let items_done = to_sql_i64(job.items_done)?;
        let items_total = to_sql_i64(job.items_total)?;
        let tokens_processed = to_sql_i64(job.tokens_processed)?;
        let error_count = to_sql_i64(job.error_count)?;
        let retry_count = to_sql_i64(job.retry_count)?;
        let updated_at = job.updated_at.to_rfc3339();
        let completed_at = job.completed_at.map(|ts| ts.to_rfc3339());

        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE jobs SET
                    provider_id = ?1,
                    stage = ?2,
                    status = ?3,
                    items_done = ?4,
                    items_total = ?5,
                    tokens_processed = ?6,
                    estimated_cost_usd = ?7,
                    spend_usd = ?8,
                    error_count = ?9,
                    retry_count = ?10,
                    last_error = ?11,
                    checkpoint = ?12,
                    updated_at = ?13,
                    completed_at = ?14,
                    mode = ?15
                WHERE id = ?16",
                params![
                    job.provider_id,
                    job.stage.as_str(),
                    job.status.as_str(),
                    items_done,
                    items_total,
                    tokens_processed,
                    job.estimated_cost_usd,
                    job.spend_usd,
                    error_count,
                    retry_count,
                    job.last_error,
                    job.checkpoint,
                    updated_at,
                    completed_at,
                    job.mode.as_str(),
                    job.id.to_string(),
                ],
            )
            .map_err(Into::into)
        })?;

        if updated == 0 {
            return Err(ZimtoniteError::NotFound(format!("job {}", job.id)));
        }
        Ok(())
    }

    /// Updates only a job's lifecycle status, optional `last_error`, and `completed_at`.
    pub fn update_job_status(
        &self,
        id: Uuid,
        status: JobStatus,
        last_error: Option<&str>,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let completed_at = matches!(
            status,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
        )
        .then(|| now.clone());

        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE jobs
                 SET status = ?1, last_error = ?2, updated_at = ?3, completed_at = ?4
                 WHERE id = ?5",
                params![
                    status.as_str(),
                    last_error,
                    now,
                    completed_at,
                    id.to_string()
                ],
            )
            .map_err(Into::into)
        })?;

        if updated == 0 {
            return Err(ZimtoniteError::NotFound(format!("job {id}")));
        }
        Ok(())
    }

    /// Deletes a job and cascades to its checkpoints and logs.
    pub fn delete_job(&self, id: Uuid) -> Result<bool> {
        let deleted = self.with_conn(|conn| {
            conn.execute("DELETE FROM jobs WHERE id = ?1", params![id.to_string()])
                .map_err(Into::into)
        })?;
        Ok(deleted > 0)
    }

    /// Inserts or updates a per-stage durable checkpoint for a job.
    pub fn upsert_job_checkpoint(&self, cp: &JobCheckpoint) -> Result<()> {
        let done = to_sql_i64(cp.done)?;
        let total = to_sql_i64(cp.total)?;
        let processed_articles = to_sql_i64(cp.processed_articles)?;
        let processed_chunks = to_sql_i64(cp.processed_chunks)?;
        let tokens_sent = to_sql_i64(cp.tokens_sent)?;
        let errors = to_sql_i64(cp.errors)?;
        let retries = to_sql_i64(cp.retries)?;
        let updated_at = cp.updated_at.to_rfc3339();

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO job_checkpoints (
                    job_id, stage, done, total, processed_articles, processed_chunks,
                    tokens_sent, spend_usd, errors, retries, status, error_message,
                    payload, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                ON CONFLICT(job_id, stage) DO UPDATE SET
                    done = excluded.done,
                    total = excluded.total,
                    processed_articles = excluded.processed_articles,
                    processed_chunks = excluded.processed_chunks,
                    tokens_sent = excluded.tokens_sent,
                    spend_usd = excluded.spend_usd,
                    errors = excluded.errors,
                    retries = excluded.retries,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    payload = excluded.payload,
                    updated_at = excluded.updated_at",
                params![
                    cp.job_id.to_string(),
                    cp.stage.as_str(),
                    done,
                    total,
                    processed_articles,
                    processed_chunks,
                    tokens_sent,
                    cp.spend_usd,
                    errors,
                    retries,
                    cp.status.as_str(),
                    cp.error_message,
                    cp.payload,
                    updated_at,
                ],
            )?;
            Ok(())
        })
    }

    /// Fetches the checkpoint for a specific `(job_id, stage)` pair.
    pub fn get_job_checkpoint(
        &self,
        job_id: Uuid,
        stage: JobStage,
    ) -> Result<Option<JobCheckpoint>> {
        let sql = format!(
            "SELECT {CHECKPOINT_SELECT_COLS} FROM job_checkpoints WHERE job_id = ?1 AND stage = ?2"
        );
        self.with_conn(|conn| {
            conn.query_row(
                &sql,
                params![job_id.to_string(), stage.as_str()],
                row_to_checkpoint,
            )
            .optional()?
            .transpose()
        })
    }

    /// Lists all checkpoints recorded for a job, ordered by `updated_at`.
    pub fn list_job_checkpoints(&self, job_id: Uuid) -> Result<Vec<JobCheckpoint>> {
        let sql = format!(
            "SELECT {CHECKPOINT_SELECT_COLS} FROM job_checkpoints \
             WHERE job_id = ?1 ORDER BY updated_at ASC"
        );
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params![job_id.to_string()], row_to_checkpoint)?;
            let mut checkpoints = Vec::new();
            for row in rows {
                checkpoints.push(row??);
            }
            Ok(checkpoints)
        })
    }

    /// Appends a structured log line for a job and returns its row ID.
    pub fn append_job_log(
        &self,
        job_id: Uuid,
        level: &str,
        stage: Option<JobStage>,
        message: &str,
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO job_logs (job_id, level, stage, message, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    job_id.to_string(),
                    level,
                    stage.map(|s| s.as_str().to_string()),
                    message,
                    now,
                ],
            )?;
            Ok(conn.last_insert_rowid())
        })
    }

    /// Lists log entries for a job in chronological order (`id ASC`), with an optional limit
    /// returning the latest `limit` lines in chronological order.
    pub fn list_job_logs(&self, job_id: Uuid, limit: Option<usize>) -> Result<Vec<JobLogEntry>> {
        self.with_conn(|conn| {
            let mut entries = Vec::new();
            if let Some(lim) = limit {
                let lim_i64 = i64::try_from(lim).unwrap_or(i64::MAX);
                let mut stmt = conn.prepare(
                    "SELECT id, job_id, level, stage, message, created_at FROM (
                        SELECT id, job_id, level, stage, message, created_at
                        FROM job_logs
                        WHERE job_id = ?1
                        ORDER BY id DESC
                        LIMIT ?2
                    ) ORDER BY id ASC",
                )?;
                let rows = stmt.query_map(params![job_id.to_string(), lim_i64], row_to_job_log)?;
                for row in rows {
                    entries.push(row??);
                }
            } else {
                let mut stmt = conn.prepare(
                    "SELECT id, job_id, level, stage, message, created_at
                     FROM job_logs
                     WHERE job_id = ?1
                     ORDER BY id ASC",
                )?;
                let rows = stmt.query_map(params![job_id.to_string()], row_to_job_log)?;
                for row in rows {
                    entries.push(row??);
                }
            }
            Ok(entries)
        })
    }
}

fn row_to_job(row: &Row<'_>) -> rusqlite::Result<Result<JobRecord>> {
    let id_raw: String = row.get(0)?;
    let book_id_raw: i64 = row.get(1)?;
    let book_slug: String = row.get(2)?;
    let provider_id: Option<String> = row.get(3)?;
    let stage_raw: String = row.get(4)?;
    let status_raw: String = row.get(5)?;
    let items_done_raw: i64 = row.get(6)?;
    let items_total_raw: i64 = row.get(7)?;
    let tokens_processed_raw: i64 = row.get(8)?;
    let estimated_cost_usd: f64 = row.get(9)?;
    let spend_usd: f64 = row.get(10)?;
    let error_count_raw: i64 = row.get(11)?;
    let retry_count_raw: i64 = row.get(12)?;
    let last_error: Option<String> = row.get(13)?;
    let checkpoint: Option<String> = row.get(14)?;
    let created_at_raw: String = row.get(15)?;
    let updated_at_raw: String = row.get(16)?;
    let completed_at_raw: Option<String> = row.get(17)?;
    let mode_raw: String = row.get(18)?;

    Ok((|| {
        let id = Uuid::parse_str(&id_raw).map_err(|err| {
            ZimtoniteError::Validation(format!("invalid job uuid {id_raw}: {err}"))
        })?;
        let completed_at = completed_at_raw.as_deref().map(parse_ts).transpose()?;

        Ok(JobRecord {
            id,
            book_id: from_sql_u32(book_id_raw)?,
            book_slug,
            mode: JobMode::from_str(&mode_raw)?,
            provider_id,
            stage: JobStage::from_str(&stage_raw)?,
            status: JobStatus::from_str(&status_raw)?,
            items_done: from_sql_u64(items_done_raw)?,
            items_total: from_sql_u64(items_total_raw)?,
            tokens_processed: from_sql_u64(tokens_processed_raw)?,
            estimated_cost_usd,
            spend_usd,
            error_count: from_sql_u64(error_count_raw)?,
            retry_count: from_sql_u64(retry_count_raw)?,
            last_error,
            checkpoint,
            created_at: parse_ts(&created_at_raw)?,
            updated_at: parse_ts(&updated_at_raw)?,
            completed_at,
        })
    })())
}

fn row_to_checkpoint(row: &Row<'_>) -> rusqlite::Result<Result<JobCheckpoint>> {
    let job_id_raw: String = row.get(0)?;
    let stage_raw: String = row.get(1)?;
    let done_raw: i64 = row.get(2)?;
    let total_raw: i64 = row.get(3)?;
    let processed_articles_raw: i64 = row.get(4)?;
    let processed_chunks_raw: i64 = row.get(5)?;
    let tokens_sent_raw: i64 = row.get(6)?;
    let spend_usd: f64 = row.get(7)?;
    let errors_raw: i64 = row.get(8)?;
    let retries_raw: i64 = row.get(9)?;
    let status_raw: String = row.get(10)?;
    let error_message: Option<String> = row.get(11)?;
    let payload: Option<String> = row.get(12)?;
    let updated_at_raw: String = row.get(13)?;

    Ok((|| {
        let job_id = Uuid::parse_str(&job_id_raw).map_err(|err| {
            ZimtoniteError::Validation(format!("invalid checkpoint job uuid {job_id_raw}: {err}"))
        })?;
        Ok(JobCheckpoint {
            job_id,
            stage: JobStage::from_str(&stage_raw)?,
            done: from_sql_u64(done_raw)?,
            total: from_sql_u64(total_raw)?,
            processed_articles: from_sql_u64(processed_articles_raw)?,
            processed_chunks: from_sql_u64(processed_chunks_raw)?,
            tokens_sent: from_sql_u64(tokens_sent_raw)?,
            spend_usd,
            errors: from_sql_u64(errors_raw)?,
            retries: from_sql_u64(retries_raw)?,
            status: JobStatus::from_str(&status_raw)?,
            error_message,
            payload,
            updated_at: parse_ts(&updated_at_raw)?,
        })
    })())
}

fn row_to_job_log(row: &Row<'_>) -> rusqlite::Result<Result<JobLogEntry>> {
    let id: i64 = row.get(0)?;
    let job_id_raw: String = row.get(1)?;
    let level: String = row.get(2)?;
    let stage_raw: Option<String> = row.get(3)?;
    let message: String = row.get(4)?;
    let created_at_raw: String = row.get(5)?;

    Ok((|| {
        let job_id = Uuid::parse_str(&job_id_raw).map_err(|err| {
            ZimtoniteError::Validation(format!("invalid job_log job uuid {job_id_raw}: {err}"))
        })?;
        let stage = stage_raw.as_deref().map(JobStage::from_str).transpose()?;
        Ok(JobLogEntry {
            id,
            job_id,
            level,
            stage,
            message,
            created_at: parse_ts(&created_at_raw)?,
        })
    })())
}
