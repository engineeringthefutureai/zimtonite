//! Book catalog CRUD operations backed by SQLite.

use std::str::FromStr;

use chrono::Utc;
use rusqlite::{params, OptionalExtension, Row};

use crate::db::models::NewBook;
use crate::db::{from_sql_u32, from_sql_u64, parse_ts, to_sql_i64, Database};
use crate::error::{Result, ZimtoniteError};
use crate::types::{BookRecord, IndexStatus};

const BOOK_SELECT_COLS: &str = "id, slug, filename, title, language, description, snapshot_date, \
    article_count, size_bytes, uuid, index_status, allow_scripts, chunker_version, provider_id, \
    created_at, updated_at";

impl Database {
    /// Inserts a new book into the catalog and returns the persisted [`BookRecord`].
    pub fn insert_book(&self, book: &NewBook) -> Result<BookRecord> {
        let now = Utc::now().to_rfc3339();
        let article_count = to_sql_i64(book.article_count)?;
        let size_bytes = to_sql_i64(book.size_bytes)?;
        let allow_scripts = i64::from(book.allow_scripts);

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO books (
                    slug, filename, title, language, description, snapshot_date,
                    article_count, size_bytes, uuid, index_status, allow_scripts,
                    chunker_version, provider_id, created_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, NULL, ?12, ?12)",
                params![
                    book.slug,
                    book.filename,
                    book.title,
                    book.language,
                    book.description,
                    book.snapshot_date,
                    article_count,
                    size_bytes,
                    book.uuid,
                    IndexStatus::None.as_str(),
                    allow_scripts,
                    now,
                ],
            )?;
            let id = conn.last_insert_rowid();
            let sql = format!("SELECT {BOOK_SELECT_COLS} FROM books WHERE id = ?1");
            conn.query_row(&sql, params![id], row_to_book)?
        })
    }

    /// Inserts or updates a book keyed by `slug`.
    ///
    /// If an existing book's ZIM `uuid` changed and it had an active index, its
    /// `index_status` transitions to [`IndexStatus::Stale`].
    pub fn upsert_book(&self, book: &NewBook) -> Result<BookRecord> {
        let now = Utc::now().to_rfc3339();
        let article_count = to_sql_i64(book.article_count)?;
        let size_bytes = to_sql_i64(book.size_bytes)?;

        self.with_conn(|conn| {
            let existing: Option<(i64, String, String, i64)> = conn
                .query_row(
                    "SELECT id, uuid, index_status, article_count FROM books WHERE slug = ?1",
                    params![book.slug],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .optional()?;

            if let Some((id, existing_uuid, existing_status, existing_article_count)) = existing {
                let same_indexed_snapshot =
                    existing_uuid == book.uuid && existing_status != IndexStatus::None.as_str();
                let next_status = if existing_uuid != book.uuid
                    && existing_status != IndexStatus::None.as_str()
                {
                    IndexStatus::Stale.as_str().to_string()
                } else {
                    existing_status
                };
                let effective_article_count = if same_indexed_snapshot {
                    existing_article_count
                } else {
                    article_count
                };

                conn.execute(
                    "UPDATE books SET
                        filename = ?1,
                        title = ?2,
                        language = ?3,
                        description = ?4,
                        snapshot_date = ?5,
                        article_count = ?6,
                        size_bytes = ?7,
                        uuid = ?8,
                        index_status = ?9,
                        updated_at = ?10
                    WHERE id = ?11",
                    params![
                        book.filename,
                        book.title,
                        book.language,
                        book.description,
                        book.snapshot_date,
                        effective_article_count,
                        size_bytes,
                        book.uuid,
                        next_status,
                        now,
                        id,
                    ],
                )?;

                let sql = format!("SELECT {BOOK_SELECT_COLS} FROM books WHERE id = ?1");
                conn.query_row(&sql, params![id], row_to_book)?
            } else {
                conn.execute(
                    "INSERT INTO books (
                        slug, filename, title, language, description, snapshot_date,
                        article_count, size_bytes, uuid, index_status, allow_scripts,
                        chunker_version, provider_id, created_at, updated_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, NULL, ?12, ?12)",
                    params![
                        book.slug,
                        book.filename,
                        book.title,
                        book.language,
                        book.description,
                        book.snapshot_date,
                        article_count,
                        size_bytes,
                        book.uuid,
                        IndexStatus::None.as_str(),
                        i64::from(book.allow_scripts),
                        now,
                    ],
                )?;
                let id = conn.last_insert_rowid();
                let sql = format!("SELECT {BOOK_SELECT_COLS} FROM books WHERE id = ?1");
                conn.query_row(&sql, params![id], row_to_book)?
            }
        })
    }

    /// Fetches a book by its numeric catalog ID.
    pub fn get_book_by_id(&self, id: u32) -> Result<Option<BookRecord>> {
        let sql = format!("SELECT {BOOK_SELECT_COLS} FROM books WHERE id = ?1");
        self.with_conn(|conn| {
            conn.query_row(&sql, params![i64::from(id)], row_to_book)
                .optional()?
                .transpose()
        })
    }

    /// Fetches a book by its unique URL slug.
    pub fn get_book_by_slug(&self, slug: &str) -> Result<Option<BookRecord>> {
        let sql = format!("SELECT {BOOK_SELECT_COLS} FROM books WHERE slug = ?1");
        self.with_conn(|conn| {
            conn.query_row(&sql, params![slug], row_to_book)
                .optional()?
                .transpose()
        })
    }

    /// Lists all books ordered by title and slug.
    pub fn list_books(&self) -> Result<Vec<BookRecord>> {
        let sql = format!("SELECT {BOOK_SELECT_COLS} FROM books ORDER BY title ASC, slug ASC");
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([], row_to_book)?;
            let mut books = Vec::new();
            for row in rows {
                books.push(row??);
            }
            Ok(books)
        })
    }

    /// Updates a book's indexing status, chunker version, and bound provider ID.
    pub fn update_book_index_state(
        &self,
        book_id: u32,
        status: IndexStatus,
        chunker_version: Option<u32>,
        provider_id: Option<&str>,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let chunker_ver = chunker_version.map(i64::from);
        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE books
                 SET index_status = ?1, chunker_version = ?2, provider_id = ?3, updated_at = ?4
                 WHERE id = ?5",
                params![
                    status.as_str(),
                    chunker_ver,
                    provider_id,
                    now,
                    i64::from(book_id)
                ],
            )
            .map_err(Into::into)
        })?;

        if updated == 0 {
            return Err(ZimtoniteError::NotFound(format!("book id {book_id}")));
        }
        Ok(())
    }

    /// Updates a book's reported content article count (e.g. after Stage 2 indexing).
    pub fn update_book_article_count(&self, book_id: u32, article_count: u64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let count_i64 = to_sql_i64(article_count)?;
        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE books SET article_count = ?1, updated_at = ?2 WHERE id = ?3",
                params![count_i64, now, i64::from(book_id)],
            )
            .map_err(Into::into)
        })?;

        if updated == 0 {
            return Err(ZimtoniteError::NotFound(format!("book id {book_id}")));
        }
        Ok(())
    }

    /// Enables or disables `<script>` execution for a book served under `/content/{book}/`.
    pub fn set_book_allow_scripts(&self, book_id: u32, allow_scripts: bool) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE books SET allow_scripts = ?1, updated_at = ?2 WHERE id = ?3",
                params![i64::from(allow_scripts), now, i64::from(book_id)],
            )
            .map_err(Into::into)
        })?;

        if updated == 0 {
            return Err(ZimtoniteError::NotFound(format!("book id {book_id}")));
        }
        Ok(())
    }

    /// Deletes a book and cascades to its jobs, checkpoints, and logs.
    pub fn delete_book(&self, book_id: u32) -> Result<bool> {
        let deleted = self.with_conn(|conn| {
            conn.execute(
                "DELETE FROM books WHERE id = ?1",
                params![i64::from(book_id)],
            )
            .map_err(Into::into)
        })?;
        Ok(deleted > 0)
    }
}

fn row_to_book(row: &Row<'_>) -> rusqlite::Result<Result<BookRecord>> {
    let id_raw: i64 = row.get(0)?;
    let slug: String = row.get(1)?;
    let filename: String = row.get(2)?;
    let title: String = row.get(3)?;
    let language: String = row.get(4)?;
    let description: String = row.get(5)?;
    let snapshot_date: String = row.get(6)?;
    let article_count_raw: i64 = row.get(7)?;
    let size_bytes_raw: i64 = row.get(8)?;
    let uuid: String = row.get(9)?;
    let index_status_raw: String = row.get(10)?;
    let allow_scripts_raw: i64 = row.get(11)?;
    let chunker_version_raw: Option<i64> = row.get(12)?;
    let provider_id: Option<String> = row.get(13)?;
    let created_at_raw: String = row.get(14)?;
    let updated_at_raw: String = row.get(15)?;

    Ok((|| {
        let chunker_version = chunker_version_raw.map(from_sql_u32).transpose()?;
        Ok(BookRecord {
            id: from_sql_u32(id_raw)?,
            slug,
            filename,
            title,
            language,
            description,
            snapshot_date,
            article_count: from_sql_u64(article_count_raw)?,
            size_bytes: from_sql_u64(size_bytes_raw)?,
            uuid,
            index_status: IndexStatus::from_str(&index_status_raw)?,
            allow_scripts: allow_scripts_raw != 0,
            chunker_version,
            provider_id,
            created_at: parse_ts(&created_at_raw)?,
            updated_at: parse_ts(&updated_at_raw)?,
        })
    })())
}
