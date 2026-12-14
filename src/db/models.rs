//! Domain models and setting keys persisted in SQLite.

use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::types::{JobStage, JobStatus};

/// Setting key storing the Argon2 PHC admin password hash.
pub const SETTING_ADMIN_PASSWORD_HASH: &str = "admin_password_hash";

/// Setting key controlling whether reader routes require authentication (`"true"` / `"false"`).
pub const SETTING_READER_REQUIRE_AUTH: &str = "reader_require_auth";

/// Setting key storing an optional webhook URL for job notifications.
pub const SETTING_WEBHOOK_URL: &str = "webhook_url";

/// Metadata required to register or update a ZIM book in the SQLite catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewBook {
    /// URL-safe unique book slug.
    pub slug: String,
    /// Filename relative to `zims_dir`.
    pub filename: String,
    /// Human-readable title extracted from ZIM metadata.
    pub title: String,
    /// ISO language code(s) extracted from ZIM metadata.
    pub language: String,
    /// Description extracted from ZIM metadata.
    pub description: String,
    /// Snapshot date (`YYYY-MM-DD` or `YYYY-MM`).
    pub snapshot_date: String,
    /// Total article entries in the ZIM archive.
    pub article_count: u64,
    /// File size in bytes on disk.
    pub size_bytes: u64,
    /// ZIM archive UUID string.
    pub uuid: String,
    /// Whether embedded ZIM `<script>` tags are allowed when serving HTML.
    pub allow_scripts: bool,
}

/// Durable per-stage checkpoint record for an indexing job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobCheckpoint {
    /// Owning job UUID.
    pub job_id: Uuid,
    /// Pipeline stage this checkpoint belongs to.
    pub stage: JobStage,
    /// Completed items in this stage.
    pub done: u64,
    /// Total known or estimated items in this stage.
    pub total: u64,
    /// Number of articles processed so far.
    pub processed_articles: u64,
    /// Number of chunks processed so far.
    pub processed_chunks: u64,
    /// Total tokens sent to the embedding server so far.
    pub tokens_sent: u64,
    /// Cumulative USD spend accrued so far.
    pub spend_usd: f64,
    /// Cumulative error count recorded for this stage.
    pub errors: u64,
    /// Cumulative retry count recorded for this stage.
    pub retries: u64,
    /// Stage execution status.
    pub status: JobStatus,
    /// Most recent error message for this stage, if any.
    pub error_message: Option<String>,
    /// Optional serialized cursor state for resuming mid-stage.
    pub payload: Option<String>,
    /// Last checkpoint update timestamp.
    pub updated_at: DateTime<Utc>,
}

/// Single log line persisted for an indexing job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobLogEntry {
    /// Auto-incrementing log row ID.
    pub id: i64,
    /// Owning job UUID.
    pub job_id: Uuid,
    /// Log level (`"info"`, `"warn"`, `"error"`).
    pub level: String,
    /// Optional pipeline stage associated with this entry.
    pub stage: Option<JobStage>,
    /// Human-readable log message (must never contain secrets or ZIM body text).
    pub message: String,
    /// Timestamp when the entry was recorded.
    pub created_at: DateTime<Utc>,
}

/// Active web session stored in SQLite (`token_hash` only, never plaintext token).
#[derive(Clone, PartialEq, Eq)]
pub struct SessionRecord {
    /// Cryptographic hash of the session cookie token.
    pub token_hash: String,
    /// Creation timestamp.
    pub created_at: DateTime<Utc>,
    /// Expiration timestamp.
    pub expires_at: DateTime<Utc>,
}

impl fmt::Debug for SessionRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionRecord")
            .field("token_hash", &"[REDACTED]")
            .field("created_at", &self.created_at)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// MCP API bearer token metadata stored in SQLite (`token_hash` only).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTokenRecord {
    /// Unique token record UUID.
    pub id: Uuid,
    /// Human-readable label for the token (e.g., `"claude-desktop"`).
    pub name: String,
    /// Cryptographic hash of the bearer token.
    pub token_hash: String,
    /// Short non-secret prefix shown in the Admin UI for identification.
    pub token_prefix: String,
    /// Token creation timestamp.
    pub created_at: DateTime<Utc>,
    /// Timestamp of the most recent authenticated `/mcp` request, if any.
    pub last_used_at: Option<DateTime<Utc>>,
}

impl fmt::Debug for McpTokenRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpTokenRecord")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("token_hash", &"[REDACTED]")
            .field("token_prefix", &self.token_prefix)
            .field("created_at", &self.created_at)
            .field("last_used_at", &self.last_used_at)
            .finish()
    }
}
