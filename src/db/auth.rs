//! Runtime settings, admin/reader auth, web sessions, and MCP token storage.

use chrono::{DateTime, Utc};
use rusqlite::{params, OptionalExtension, Row};
use uuid::Uuid;

use crate::db::models::{
    McpTokenRecord, SessionRecord, SETTING_ADMIN_PASSWORD_HASH, SETTING_READER_REQUIRE_AUTH,
    SETTING_WEBHOOK_URL,
};
use crate::db::{parse_ts, Database};
use crate::error::{Result, ZimtoniteError};

impl Database {
    /// Reads a setting value by key.
    pub fn get_setting(&self, key: &str) -> Result<Option<String>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT value FROM settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .map_err(Into::into)
        })
    }

    /// Inserts or updates a setting key/value pair.
    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                params![key, value, now],
            )?;
            Ok(())
        })
    }

    /// Deletes a setting by key, returning `true` if a row existed.
    pub fn delete_setting(&self, key: &str) -> Result<bool> {
        let deleted = self.with_conn(|conn| {
            conn.execute("DELETE FROM settings WHERE key = ?1", params![key])
                .map_err(Into::into)
        })?;
        Ok(deleted > 0)
    }

    /// Returns the stored Argon2 PHC admin password hash, if configured in SQLite.
    pub fn get_admin_password_hash(&self) -> Result<Option<String>> {
        self.get_setting(SETTING_ADMIN_PASSWORD_HASH)
    }

    /// Persists the Argon2 PHC admin password hash.
    pub fn set_admin_password_hash(&self, password_hash: &str) -> Result<()> {
        self.set_setting(SETTING_ADMIN_PASSWORD_HASH, password_hash)
    }

    /// Returns `true` if reader routes are configured to require authentication.
    pub fn is_reader_auth_required(&self) -> Result<bool> {
        match self.get_setting(SETTING_READER_REQUIRE_AUTH)? {
            Some(val) => Ok(matches!(
                val.trim().to_ascii_lowercase().as_str(),
                "true" | "1" | "yes"
            )),
            None => Ok(false),
        }
    }

    /// Sets whether reader routes require authentication.
    pub fn set_reader_auth_required(&self, required: bool) -> Result<()> {
        self.set_setting(
            SETTING_READER_REQUIRE_AUTH,
            if required { "true" } else { "false" },
        )
    }

    /// Returns the configured job notification webhook URL, if set and non-empty.
    pub fn get_webhook_url(&self) -> Result<Option<String>> {
        Ok(self
            .get_setting(SETTING_WEBHOOK_URL)?
            .filter(|v| !v.trim().is_empty()))
    }

    /// Sets or clears the job notification webhook URL.
    pub fn set_webhook_url(&self, url: Option<&str>) -> Result<()> {
        match url.map(str::trim).filter(|s| !s.is_empty()) {
            Some(value) => self.set_setting(SETTING_WEBHOOK_URL, value),
            None => {
                self.delete_setting(SETTING_WEBHOOK_URL)?;
                Ok(())
            }
        }
    }

    /// Stores a new web session keyed by `token_hash`.
    pub fn create_session(&self, token_hash: &str, expires_at: DateTime<Utc>) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let expires = expires_at.to_rfc3339();
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO sessions (token_hash, created_at, expires_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(token_hash) DO UPDATE SET
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at",
                params![token_hash, now, expires],
            )?;
            Ok(())
        })
    }

    /// Looks up a session by `token_hash` and returns it only if `expires_at > now`.
    pub fn get_valid_session(
        &self,
        token_hash: &str,
        now: DateTime<Utc>,
    ) -> Result<Option<SessionRecord>> {
        let record = self.with_conn(|conn| {
            conn.query_row(
                "SELECT token_hash, created_at, expires_at FROM sessions WHERE token_hash = ?1",
                params![token_hash],
                row_to_session,
            )
            .optional()?
            .transpose()
        })?;

        Ok(record.filter(|session| session.expires_at > now))
    }

    /// Revokes a single session by `token_hash`.
    pub fn delete_session(&self, token_hash: &str) -> Result<bool> {
        let deleted = self.with_conn(|conn| {
            conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?1",
                params![token_hash],
            )
            .map_err(Into::into)
        })?;
        Ok(deleted > 0)
    }

    /// Removes all sessions whose `expires_at <= now`.
    pub fn purge_expired_sessions(&self, now: DateTime<Utc>) -> Result<usize> {
        let now_str = now.to_rfc3339();
        self.with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT token_hash, expires_at FROM sessions")?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            let mut expired = Vec::new();
            for row in rows {
                let (hash, exp_raw) = row?;
                if parse_ts(&exp_raw).map(|exp| exp <= now).unwrap_or(true) {
                    expired.push(hash);
                }
            }
            drop(stmt);

            let mut removed = 0_usize;
            for hash in expired {
                removed +=
                    conn.execute("DELETE FROM sessions WHERE token_hash = ?1", params![hash])?;
            }
            let _ = now_str;
            Ok(removed)
        })
    }

    /// Creates a new MCP API token record (storing only `token_hash` and `token_prefix`).
    pub fn create_mcp_token(&self, token: &McpTokenRecord) -> Result<()> {
        let created_at = token.created_at.to_rfc3339();
        let last_used_at = token.last_used_at.map(|ts| ts.to_rfc3339());
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO mcp_tokens (
                    id, name, token_hash, token_prefix, created_at, last_used_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    token.id.to_string(),
                    token.name,
                    token.token_hash,
                    token.token_prefix,
                    created_at,
                    last_used_at,
                ],
            )?;
            Ok(())
        })
    }

    /// Lists all MCP tokens ordered newest-first.
    pub fn list_mcp_tokens(&self) -> Result<Vec<McpTokenRecord>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, name, token_hash, token_prefix, created_at, last_used_at
                 FROM mcp_tokens
                 ORDER BY created_at DESC",
            )?;
            let rows = stmt.query_map([], row_to_mcp_token)?;
            let mut tokens = Vec::new();
            for row in rows {
                tokens.push(row??);
            }
            Ok(tokens)
        })
    }

    /// Looks up an MCP token record by its hashed bearer token.
    pub fn find_mcp_token_by_hash(&self, token_hash: &str) -> Result<Option<McpTokenRecord>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, name, token_hash, token_prefix, created_at, last_used_at
                 FROM mcp_tokens
                 WHERE token_hash = ?1",
                params![token_hash],
                row_to_mcp_token,
            )
            .optional()?
            .transpose()
        })
    }

    /// Updates `last_used_at` on an MCP token when used for authentication.
    pub fn touch_mcp_token_last_used(&self, id: Uuid, used_at: DateTime<Utc>) -> Result<()> {
        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE mcp_tokens SET last_used_at = ?1 WHERE id = ?2",
                params![used_at.to_rfc3339(), id.to_string()],
            )
            .map_err(Into::into)
        })?;

        if updated == 0 {
            return Err(ZimtoniteError::NotFound(format!("mcp_token {id}")));
        }
        Ok(())
    }

    /// Revokes (deletes) an MCP token by ID.
    pub fn revoke_mcp_token(&self, id: Uuid) -> Result<bool> {
        let deleted = self.with_conn(|conn| {
            conn.execute(
                "DELETE FROM mcp_tokens WHERE id = ?1",
                params![id.to_string()],
            )
            .map_err(Into::into)
        })?;
        Ok(deleted > 0)
    }
}

fn row_to_session(row: &Row<'_>) -> rusqlite::Result<Result<SessionRecord>> {
    let token_hash: String = row.get(0)?;
    let created_at_raw: String = row.get(1)?;
    let expires_at_raw: String = row.get(2)?;

    Ok((|| {
        Ok(SessionRecord {
            token_hash,
            created_at: parse_ts(&created_at_raw)?,
            expires_at: parse_ts(&expires_at_raw)?,
        })
    })())
}

fn row_to_mcp_token(row: &Row<'_>) -> rusqlite::Result<Result<McpTokenRecord>> {
    let id_raw: String = row.get(0)?;
    let name: String = row.get(1)?;
    let token_hash: String = row.get(2)?;
    let token_prefix: String = row.get(3)?;
    let created_at_raw: String = row.get(4)?;
    let last_used_raw: Option<String> = row.get(5)?;

    Ok((|| {
        let id = Uuid::parse_str(&id_raw).map_err(|err| {
            ZimtoniteError::Validation(format!("invalid mcp_token uuid {id_raw}: {err}"))
        })?;
        let last_used_at = last_used_raw.as_deref().map(parse_ts).transpose()?;
        Ok(McpTokenRecord {
            id,
            name,
            token_hash,
            token_prefix,
            created_at: parse_ts(&created_at_raw)?,
            last_used_at,
        })
    })())
}
