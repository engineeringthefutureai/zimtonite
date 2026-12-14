//! Backend service trait contracts for the Web UI, `/content/` server, API, and Admin.
//!
//! Defining these traits against [`crate::types`] and [`crate::zim::ZimEntry`] decouples
//! HTTP routing, Maud rendering, and security middleware from concrete storage/search
//! implementations wired in Wave 3.

use async_trait::async_trait;

use crate::error::Result;
use crate::types::{BookRecord, SearchHit, SearchMode, SearchQuery, SearchResponse};
use crate::zim::ZimEntry;

/// Resolved ZIM entry returned by [`ContentBackend::get_entry`].
#[derive(Debug, Clone)]
pub struct ContentEntry {
    /// Entry metadata and decompressed bytes.
    pub entry: ZimEntry,
    /// Target URL path within the book when `entry.redirect_target` is `Some`.
    pub redirect_url: Option<String>,
}

/// Summary link for the reader home "Recently read" strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentArticle {
    /// Article title.
    pub title: String,
    /// Book slug.
    pub book_slug: String,
    /// Book display title.
    pub book_title: String,
    /// Relative `/content/{book}/{path}` URL.
    pub url: String,
}

/// Optional infobox summary shown in the search results right rail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArticleInfobox {
    /// Subject title.
    pub title: String,
    /// Short lead summary.
    pub summary: Option<String>,
    /// Relative `/content/{book}/{path}` link to the full article.
    pub url: String,
    /// Fact key-value pairs extracted from the article infobox.
    pub rows: Vec<(String, String)>,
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

/// Backend operations needed for Reader Home (`/`) and Search (`/search`).
#[async_trait]
pub trait LibraryBackend: Send + Sync {
    /// Lists all books in the library catalog.
    async fn list_books(&self) -> Result<Vec<BookRecord>>;

    /// Looks up a single book by URL slug.
    async fn get_book(&self, slug: &str) -> Result<Option<BookRecord>>;

    /// Executes a hybrid, semantic, or keyword search across one or all books.
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse>;

    /// Returns recently read articles, if tracked.
    async fn recent_articles(&self, _limit: usize) -> Result<Vec<RecentArticle>> {
        Ok(Vec::new())
    }

    /// Returns an optional infobox card for the top search match.
    async fn top_infobox(&self, _hit: &SearchHit) -> Result<Option<ArticleInfobox>> {
        Ok(None)
    }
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

#[async_trait]
impl LibraryBackend for StubBackend {
    async fn list_books(&self) -> Result<Vec<BookRecord>> {
        Ok(Vec::new())
    }

    async fn get_book(&self, _slug: &str) -> Result<Option<BookRecord>> {
        Ok(None)
    }

    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        Ok(SearchResponse {
            hits: Vec::new(),
            mode_used: query.mode,
            fallback_reason: (query.mode != SearchMode::Keyword)
                .then(|| "search backend not initialized".to_string()),
            elapsed_ms: 0,
        })
    }
}
