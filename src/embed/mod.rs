//! External HTTP embedding provider adapters (`openai-compatible` and `gemini`).

use async_trait::async_trait;

use crate::error::Result;
use crate::types::ProviderConfig;

/// Result of testing connectivity and dimensionality of an embedding provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderTestResult {
    /// Whether the provider endpoint responded successfully.
    pub reachable: bool,
    /// Model identifier reported or verified by the server.
    pub model: String,
    /// Output embedding vector dimensionality returned by the server.
    pub dimensions: u32,
    /// Sample batch round-trip latency in milliseconds.
    pub latency_ms: u64,
}

/// Async client abstraction over external HTTP embedding servers.
///
/// Zimtonite never executes embedding models in-process.
#[async_trait]
pub trait EmbeddingClient: Send + Sync {
    /// Returns the provider configuration backing this client.
    fn config(&self) -> &ProviderConfig;

    /// Embeds a batch of document chunk texts (applying `doc_prefix` when configured).
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Embeds a single search query (applying `query_prefix` when configured).
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>>;

    /// Verifies server reachability, dimensions, and sample batch timing.
    async fn test_connection(&self) -> Result<ProviderTestResult>;
}
