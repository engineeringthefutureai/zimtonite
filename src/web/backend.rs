//! Backend service trait contracts for the Web UI, `/content/` server, API, and Admin.
//!
//! Defining these traits against [`crate::types`] and [`crate::zim::ZimEntry`] decouples
//! HTTP routing, Maud rendering, and security middleware from concrete storage/search
//! implementations wired in Wave 3.

use async_trait::async_trait;

use crate::error::Result;
use crate::types::BookRecord;
use crate::zim::ZimEntry;

/// Resolved ZIM entry returned by [`ContentBackend::get_entry`].
#[derive(Debug, Clone)]
pub struct ContentEntry {
    /// Entry metadata and decompressed bytes.
    pub entry: ZimEntry,
    /// Target URL path within the book when `entry.redirect_target` is `Some`.
    pub redirect_url: Option<String>,
}

/// Backend operations needed to serve `/content/{book}/{path}` and `/random/{book}`.
#[async_trait]
pub trait ContentBackend: Send + Sync {
    /// Looks up a single book by URL slug.
    async fn get_book(&self, slug: &str) -> Result<Option<BookRecord>>;

    /// Returns the ZIM archive's main page URL path, if configured.
    async fn main_page_url(&self, slug: &str) -> Result<Option<String>>;

    /// Picks a random article URL path inside the given book.
    async fn random_article_url(&self, slug: &str) -> Result<Option<String>>;

    /// Looks up an entry by path inside the book's ZIM archive.
    async fn get_entry(&self, slug: &str, path: &str) -> Result<Option<ContentEntry>>;
}

/// Default placeholder backend used when no concrete storage/search services are wired yet.
#[derive(Debug, Default)]
pub struct StubBackend;

#[async_trait]
impl ContentBackend for StubBackend {
    async fn get_book(&self, _slug: &str) -> Result<Option<BookRecord>> {
        Ok(None)
    }

    async fn main_page_url(&self, _slug: &str) -> Result<Option<String>> {
        Ok(None)
    }

    async fn random_article_url(&self, _slug: &str) -> Result<Option<String>> {
        Ok(None)
    }

    async fn get_entry(&self, _slug: &str, _path: &str) -> Result<Option<ContentEntry>> {
        Ok(None)
    }
}
