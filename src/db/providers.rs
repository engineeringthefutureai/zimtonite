//! External embedding provider configuration CRUD backed by SQLite.

use std::str::FromStr;

use chrono::Utc;
use rusqlite::{params, OptionalExtension, Row};

use crate::db::{from_sql_u32, Database};
use crate::error::Result;
use crate::types::{ProviderAdapter, ProviderConfig};

const PROVIDER_SELECT_COLS: &str = "id, name, adapter, base_url, model, dimensions, api_key, \
    is_cloud, query_prefix, doc_prefix, cost_per_million_tokens";

impl Database {
    /// Inserts or updates an embedding provider configuration.
    pub fn upsert_provider(&self, provider: &ProviderConfig) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO providers (
                    id, name, adapter, base_url, model, dimensions, api_key,
                    is_cloud, query_prefix, doc_prefix, cost_per_million_tokens,
                    created_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?12)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    adapter = excluded.adapter,
                    base_url = excluded.base_url,
                    model = excluded.model,
                    dimensions = excluded.dimensions,
                    api_key = excluded.api_key,
                    is_cloud = excluded.is_cloud,
                    query_prefix = excluded.query_prefix,
                    doc_prefix = excluded.doc_prefix,
                    cost_per_million_tokens = excluded.cost_per_million_tokens,
                    updated_at = excluded.updated_at",
                params![
                    provider.id,
                    provider.name,
                    provider.adapter.as_str(),
                    provider.base_url,
                    provider.model,
                    i64::from(provider.dimensions),
                    provider.api_key,
                    i64::from(provider.is_cloud),
                    provider.query_prefix,
                    provider.doc_prefix,
                    provider.cost_per_million_tokens,
                    now,
                ],
            )?;
            Ok(())
        })
    }

    /// Fetches a provider configuration by ID.
    pub fn get_provider(&self, id: &str) -> Result<Option<ProviderConfig>> {
        let sql = format!("SELECT {PROVIDER_SELECT_COLS} FROM providers WHERE id = ?1");
        self.with_conn(|conn| {
            conn.query_row(&sql, params![id], row_to_provider)
                .optional()?
                .transpose()
        })
    }

    /// Lists all configured embedding providers ordered by name and ID.
    pub fn list_providers(&self) -> Result<Vec<ProviderConfig>> {
        let sql = format!("SELECT {PROVIDER_SELECT_COLS} FROM providers ORDER BY name ASC, id ASC");
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([], row_to_provider)?;
            let mut providers = Vec::new();
            for row in rows {
                providers.push(row??);
            }
            Ok(providers)
        })
    }

    /// Deletes a provider configuration by ID, returning `true` if a row was removed.
    pub fn delete_provider(&self, id: &str) -> Result<bool> {
        let deleted = self.with_conn(|conn| {
            conn.execute("DELETE FROM providers WHERE id = ?1", params![id])
                .map_err(Into::into)
        })?;
        Ok(deleted > 0)
    }
}

fn row_to_provider(row: &Row<'_>) -> rusqlite::Result<Result<ProviderConfig>> {
    let id: String = row.get(0)?;
    let name: String = row.get(1)?;
    let adapter_raw: String = row.get(2)?;
    let base_url: String = row.get(3)?;
    let model: String = row.get(4)?;
    let dimensions_raw: i64 = row.get(5)?;
    let api_key: Option<String> = row.get(6)?;
    let is_cloud_raw: i64 = row.get(7)?;
    let query_prefix: Option<String> = row.get(8)?;
    let doc_prefix: Option<String> = row.get(9)?;
    let cost_per_million_tokens: Option<f64> = row.get(10)?;

    Ok((|| {
        Ok(ProviderConfig {
            id,
            name,
            adapter: ProviderAdapter::from_str(&adapter_raw)?,
            base_url,
            model,
            dimensions: from_sql_u32(dimensions_raw)?,
            api_key,
            is_cloud: is_cloud_raw != 0,
            query_prefix,
            doc_prefix,
            cost_per_million_tokens,
        })
    })())
}
