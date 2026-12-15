//! SQLite catalog, durable job state/checkpoints, provider configs, settings, and auth tokens.

mod auth;
mod books;
mod jobs;
mod migrations;
pub mod models;
mod providers;

use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use rusqlite::Connection;

use crate::error::{Result, ZimtoniteError};

pub use models::{
    JobCheckpoint, JobLogEntry, McpTokenRecord, NewBook, SessionRecord,
    SETTING_ADMIN_PASSWORD_HASH, SETTING_READER_REQUIRE_AUTH, SETTING_WEBHOOK_URL,
};

/// Thread-safe embedded SQLite persistence handle for Zimtonite state.
#[derive(Debug, Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
}

impl Database {
    /// Opens (or initializes and migrates) the SQLite database at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut conn = Connection::open(path)?;
        configure_connection(&mut conn, true)?;
        migrations::run_migrations(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Opens an ephemeral in-memory SQLite database with schema migrations applied.
    pub fn open_in_memory() -> Result<Self> {
        let mut conn = Connection::open_in_memory()?;
        configure_connection(&mut conn, false)?;
        migrations::run_migrations(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Executes a closure with exclusive access to the underlying SQLite connection.
    pub(crate) fn with_conn<T>(&self, f: impl FnOnce(&mut Connection) -> Result<T>) -> Result<T> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|err| ZimtoniteError::Internal(format!("sqlite mutex poisoned: {err}")))?;
        f(&mut guard)
    }
}

fn configure_connection(conn: &mut Connection, enable_wal: bool) -> Result<()> {
    conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;")?;
    if enable_wal {
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
    }
    Ok(())
}

pub(crate) fn to_sql_i64(value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| {
        ZimtoniteError::Validation(format!(
            "integer {value} exceeds SQLite signed 64-bit range"
        ))
    })
}

pub(crate) fn from_sql_u64(value: i64) -> Result<u64> {
    u64::try_from(value).map_err(|_| {
        ZimtoniteError::Validation(format!("negative integer {value} cannot convert to u64"))
    })
}

pub(crate) fn from_sql_u32(value: i64) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| ZimtoniteError::Validation(format!("integer {value} out of range for u32")))
}

pub(crate) fn parse_ts(raw: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|err| {
            ZimtoniteError::Validation(format!("invalid RFC3339 timestamp {raw}: {err}"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use tempfile::TempDir;
    use uuid::Uuid;

    use crate::types::{
        IndexStatus, JobRecord, JobStage, JobStatus, ProviderAdapter, ProviderConfig,
    };

    fn sample_book(slug: &str, uuid: &str) -> NewBook {
        NewBook {
            slug: slug.to_string(),
            filename: format!("{slug}.zim"),
            title: format!("Title for {slug}"),
            language: "en".to_string(),
            description: "Sample ZIM archive".to_string(),
            snapshot_date: "2026-12".to_string(),
            article_count: 1_234,
            size_bytes: 98_765_432,
            uuid: uuid.to_string(),
            allow_scripts: false,
        }
    }

    fn sample_provider(id: &str) -> ProviderConfig {
        ProviderConfig {
            id: id.to_string(),
            name: "Local Ollama".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://aries-ai.lan:11435/v1".to_string(),
            batch_urls: Vec::new(),
            model: "embeddinggemma-2:latest".to_string(),
            dimensions: 256,
            api_key: None,
            is_cloud: false,
            query_prefix: Some("task: search result | query: ".to_string()),
            doc_prefix: Some("title: none | text: ".to_string()),
            cost_per_million_tokens: None,
        }
    }

    #[test]
    fn opens_with_wal_foreign_keys_and_persists_across_reopen() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("nested/zimtonite.db");

        {
            let db = Database::open(&db_path).expect("open db");
            db.with_conn(|conn| {
                let journal_mode: String =
                    conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
                let foreign_keys: i64 = conn.query_row("PRAGMA foreign_keys", [], |r| r.get(0))?;
                let busy_timeout: i64 = conn.query_row("PRAGMA busy_timeout", [], |r| r.get(0))?;
                assert_eq!(journal_mode.to_ascii_lowercase(), "wal");
                assert_eq!(foreign_keys, 1);
                assert_eq!(busy_timeout, 5000);
                Ok(())
            })
            .expect("pragmas checked");

            let created = db
                .insert_book(&sample_book("wiki_en", "uuid-1"))
                .expect("insert book");
            assert_eq!(created.index_status, IndexStatus::None);
            assert!(!created.allow_scripts);
        }

        let reopened = Database::open(&db_path).expect("reopen db");
        let found = reopened
            .get_book_by_slug("wiki_en")
            .expect("query book")
            .expect("book exists");
        assert_eq!(found.filename, "wiki_en.zim");
        assert_eq!(found.article_count, 1_234);
    }

    #[test]
    fn book_crud_upsert_and_stale_detection() {
        let dir = TempDir::new().expect("tempdir");
        let db = Database::open(&dir.path().join("zimtonite.db")).expect("open");

        let b1 = db
            .upsert_book(&sample_book("wiki_top", "uuid-a"))
            .expect("upsert 1");
        db.set_book_allow_scripts(b1.id, true)
            .expect("allow scripts");
        db.update_book_index_state(b1.id, IndexStatus::Semantic, Some(1), Some("local-gemma"))
            .expect("set semantic");
        db.update_book_article_count(b1.id, 100)
            .expect("update real article count");

        // Same UUID preserves Semantic status, allow_scripts, and Stage 2 article_count.
        let updated_same_uuid = db
            .upsert_book(&sample_book("wiki_top", "uuid-a"))
            .expect("upsert same uuid");
        assert_eq!(updated_same_uuid.id, b1.id);
        assert_eq!(updated_same_uuid.index_status, IndexStatus::Semantic);
        assert!(updated_same_uuid.allow_scripts);
        assert_eq!(updated_same_uuid.chunker_version, Some(1));
        assert_eq!(updated_same_uuid.article_count, 100);

        // New UUID marks previously indexed book Stale and resets article_count.
        let updated_new_uuid = db
            .upsert_book(&sample_book("wiki_top", "uuid-b"))
            .expect("upsert new uuid");
        assert_eq!(updated_new_uuid.index_status, IndexStatus::Stale);
        assert_eq!(updated_new_uuid.article_count, 1_234);

        let all = db.list_books().expect("list books");
        assert_eq!(all.len(), 1);
        assert!(db.delete_book(b1.id).expect("delete book"));
        assert!(db.get_book_by_id(b1.id).expect("get deleted").is_none());
    }

    #[test]
    fn provider_crud_and_secret_redaction() {
        let dir = TempDir::new().expect("tempdir");
        let db = Database::open(&dir.path().join("zimtonite.db")).expect("open");

        let mut p = sample_provider("local-gemma");
        db.upsert_provider(&p).expect("insert provider");

        p.dimensions = 768;
        p.api_key = Some("secret-token-value".to_string());
        p.batch_urls = vec![
            " http://gpu1.lan:11435/v1 ".to_string(),
            "http://gpu2.lan:11435/v1".to_string(),
            "http://gpu1.lan:11435/v1".to_string(),
        ];
        db.upsert_provider(&p).expect("update provider");

        let fetched = db
            .get_provider("local-gemma")
            .expect("get provider")
            .expect("exists");
        assert_eq!(fetched.dimensions, 768);
        assert_eq!(fetched.api_key.as_deref(), Some("secret-token-value"));
        assert_eq!(
            fetched.batch_urls,
            vec![
                "http://gpu1.lan:11435/v1".to_string(),
                "http://gpu2.lan:11435/v1".to_string(),
            ]
        );
        assert_eq!(
            fetched.effective_batch_urls(),
            vec![
                "http://gpu1.lan:11435/v1".to_string(),
                "http://gpu2.lan:11435/v1".to_string(),
            ]
        );
        assert!(!format!("{fetched:?}").contains("secret-token-value"));

        let mut fallback = sample_provider("fallback-only");
        fallback.batch_urls.clear();
        assert_eq!(
            fallback.effective_batch_urls(),
            vec!["http://aries-ai.lan:11435/v1".to_string()]
        );

        assert_eq!(db.list_providers().expect("list").len(), 1);
        assert!(db.delete_provider("local-gemma").expect("delete"));
        assert!(!db.delete_provider("local-gemma").expect("delete missing"));
    }

    #[test]
    fn jobs_checkpoints_logs_and_cascade_delete() {
        let dir = TempDir::new().expect("tempdir");
        let db = Database::open(&dir.path().join("zimtonite.db")).expect("open");

        let book = db
            .insert_book(&sample_book("science_en", "uuid-sci"))
            .expect("insert book");

        let now = Utc::now();
        let job_id = Uuid::new_v4();
        let mut job = JobRecord {
            id: job_id,
            book_id: book.id,
            book_slug: book.slug.clone(),
            mode: crate::types::JobMode::Full,
            provider_id: Some("local-gemma".to_string()),
            stage: JobStage::Scan,
            status: JobStatus::Running,
            items_done: 10,
            items_total: 100,
            tokens_processed: 5_000,
            estimated_cost_usd: 0.01,
            spend_usd: 0.0,
            error_count: 0,
            retry_count: 0,
            last_error: None,
            checkpoint: Some("{\"cursor\":10}".to_string()),
            created_at: now,
            updated_at: now,
            completed_at: None,
        };
        db.create_job(&job).expect("create job");

        job.stage = JobStage::Embed;
        job.items_done = 50;
        job.spend_usd = 0.005;
        db.update_job(&job).expect("update job");

        let loaded = db.get_job(job_id).expect("get job").expect("job exists");
        assert_eq!(loaded.stage, JobStage::Embed);
        assert_eq!(loaded.items_done, 50);
        assert_eq!(db.list_active_jobs().expect("active").len(), 1);

        let cp = JobCheckpoint {
            job_id,
            stage: JobStage::Embed,
            done: 50,
            total: 100,
            processed_articles: 25,
            processed_chunks: 50,
            tokens_sent: 12_500,
            spend_usd: 0.005,
            errors: 1,
            retries: 2,
            status: JobStatus::Running,
            error_message: Some("transient timeout".to_string()),
            payload: Some("{\"batch\":5}".to_string()),
            updated_at: Utc::now(),
        };
        db.upsert_job_checkpoint(&cp).expect("upsert checkpoint");
        let loaded_cp = db
            .get_job_checkpoint(job_id, JobStage::Embed)
            .expect("get cp")
            .expect("cp exists");
        assert_eq!(loaded_cp.processed_chunks, 50);
        assert_eq!(loaded_cp.retries, 2);
        assert_eq!(db.list_job_checkpoints(job_id).expect("list cps").len(), 1);

        db.append_job_log(job_id, "info", Some(JobStage::Scan), "scan complete")
            .expect("log 1");
        db.append_job_log(job_id, "warn", Some(JobStage::Embed), "retrying batch")
            .expect("log 2");
        let logs = db.list_job_logs(job_id, Some(1)).expect("latest log");
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].message, "retrying batch");

        db.update_job_status(job_id, JobStatus::Completed, None)
            .expect("complete job");
        let finished = db.get_job(job_id).expect("get finished").expect("exists");
        assert_eq!(finished.status, JobStatus::Completed);
        assert!(finished.completed_at.is_some());
        assert!(db.list_active_jobs().expect("no active").is_empty());

        // Deleting book cascades to jobs, checkpoints, and logs.
        assert!(db.delete_book(book.id).expect("delete book"));
        assert!(db.get_job(job_id).expect("job gone").is_none());
        assert!(db
            .list_job_checkpoints(job_id)
            .expect("cps gone")
            .is_empty());
        assert!(db
            .list_job_logs(job_id, None)
            .expect("logs gone")
            .is_empty());
    }

    #[test]
    fn settings_sessions_and_mcp_tokens() {
        let dir = TempDir::new().expect("tempdir");
        let db = Database::open(&dir.path().join("zimtonite.db")).expect("open");

        assert!(db.get_admin_password_hash().expect("get hash").is_none());
        db.set_admin_password_hash("$argon2id$v=19$m=19456,t=2,p=1$salt$hash")
            .expect("set hash");
        assert!(db.get_admin_password_hash().expect("get hash").is_some());

        assert!(!db.is_reader_auth_required().expect("default false"));
        db.set_reader_auth_required(true)
            .expect("enable reader auth");
        assert!(db.is_reader_auth_required().expect("enabled"));

        db.set_webhook_url(Some("https://hooks.example.test/zim"))
            .expect("set webhook");
        assert_eq!(
            db.get_webhook_url().expect("get webhook").as_deref(),
            Some("https://hooks.example.test/zim")
        );
        db.set_webhook_url(None).expect("clear webhook");
        assert!(db.get_webhook_url().expect("cleared").is_none());

        let now = Utc::now();
        db.create_session("hash_valid", now + Duration::hours(1))
            .expect("valid session");
        db.create_session("hash_expired", now - Duration::minutes(5))
            .expect("expired session");

        assert!(db
            .get_valid_session("hash_valid", now)
            .expect("lookup valid")
            .is_some());
        assert!(db
            .get_valid_session("hash_expired", now)
            .expect("lookup expired")
            .is_none());
        assert_eq!(db.purge_expired_sessions(now).expect("purge"), 1);
        assert!(db.delete_session("hash_valid").expect("delete session"));

        let token = McpTokenRecord {
            id: Uuid::new_v4(),
            name: "desktop-client".to_string(),
            token_hash: "sha256_deadbeef".to_string(),
            token_prefix: "zt_abcd".to_string(),
            created_at: now,
            last_used_at: None,
        };
        db.create_mcp_token(&token).expect("create mcp token");
        assert!(!format!("{token:?}").contains("sha256_deadbeef"));

        let found = db
            .find_mcp_token_by_hash("sha256_deadbeef")
            .expect("find token")
            .expect("token exists");
        assert_eq!(found.name, "desktop-client");

        db.touch_mcp_token_last_used(token.id, now + Duration::seconds(10))
            .expect("touch");
        let listed = db.list_mcp_tokens().expect("list tokens");
        assert_eq!(listed.len(), 1);
        assert!(listed[0].last_used_at.is_some());

        assert!(db.revoke_mcp_token(token.id).expect("revoke"));
        assert!(db.list_mcp_tokens().expect("empty").is_empty());
    }
}
