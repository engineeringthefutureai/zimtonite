//! Hybrid section-level search core (dense + BM25 + title RRF fusion and ZIM re-extraction).

pub mod engine;
pub mod traits;

pub use engine::{
    normalize_bm25, rrf_score, HybridSearchEngine, SearchDebugHit, SearchDebugResponse,
    SearchEngineConfig,
};
pub use traits::{ChunkReextractor, ReextractedPassage, SearchBookHandle, SearchCatalog};

use async_trait::async_trait;

use crate::error::Result;
use crate::types::{SearchQuery, SearchResponse};

/// Retrieval-only search engine shared across the Web UI, JSON API, MCP server, and eval.
#[async_trait]
pub trait SearchService: Send + Sync {
    /// Executes a hybrid, semantic, or keyword search and returns re-extracted hits.
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse>;
}
