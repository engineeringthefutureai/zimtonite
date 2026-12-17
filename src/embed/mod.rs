//! External HTTP embedding provider adapters (`openai-compatible` and `gemini`).

mod gemini;
mod math;
mod openai;
pub mod openrouter;

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;
use crate::types::{ProviderAdapter, ProviderConfig};

pub use gemini::{
    estimate_embedding_cost_usd, estimate_gemini_cost_usd, validate_gemini_api_key, GeminiClient,
    DEFAULT_GEMINI_BASE_URL, DEFAULT_GEMINI_DIMENSIONS, GEMINI_COST_PER_MILLION_TOKENS_USD,
    GEMINI_PLACEHOLDER_API_KEY,
};
pub use math::{quantize_i8, truncate_and_l2_normalize};
pub use openai::OpenAiCompatibleClient;
pub use openrouter::{
    build_cost_breakdown, CostBreakdown, OpenRouterPriceQuote, OpenRouterPricingCache,
};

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

/// Instantiates the concrete [`EmbeddingClient`] matching `cfg.adapter`.
pub fn create_embed_client(cfg: &ProviderConfig) -> Result<Arc<dyn EmbeddingClient>> {
    match cfg.adapter {
        ProviderAdapter::OpenAiCompatible => {
            Ok(Arc::new(OpenAiCompatibleClient::new(cfg.clone())?))
        }
        ProviderAdapter::Gemini => Ok(Arc::new(GeminiClient::new(cfg.clone())?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_norm(v: &[f32]) -> f32 {
        v.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    #[test]
    fn truncate_and_l2_normalize_renormalizes_after_slicing() {
        let raw = vec![3.0_f32, 4.0, 12.0, 0.0];
        // Truncating to 2 dims leaves [3.0, 4.0], whose L2 norm is 5.0 -> [0.6, 0.8].
        let truncated = truncate_and_l2_normalize(&raw, 2);
        assert_eq!(truncated.len(), 2);
        assert!((truncated[0] - 0.6).abs() < 1e-6);
        assert!((truncated[1] - 0.8).abs() < 1e-6);
        assert!((l2_norm(&truncated) - 1.0).abs() < 1e-6);

        // Zero vector remains zeros without NaN.
        let zeros = truncate_and_l2_normalize(&[0.0, 0.0, 0.0], 2);
        assert_eq!(zeros, vec![0.0, 0.0]);
        assert!(truncate_and_l2_normalize(&raw, 0).is_empty());
    }

    #[test]
    fn quantize_i8_maps_unit_range_symmetrically() {
        let vec = vec![-1.5_f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let quantized = quantize_i8(&vec);
        assert_eq!(quantized, vec![-127, -127, -64, 0, 64, 127, 127]);
    }

    #[test]
    fn create_embed_client_builds_openai_compatible() {
        let cfg = ProviderConfig {
            id: "local".to_string(),
            name: "Local Ollama".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://localhost:11434/v1".to_string(),
            batch_urls: Vec::new(),
            model: "embeddinggemma-2:latest".to_string(),
            dimensions: 256,
            api_key: None,
            is_cloud: false,
            query_prefix: Some("task: search result | query: ".to_string()),
            doc_prefix: Some("title: none | text: ".to_string()),
            cost_per_million_tokens: None,
        };
        let client = create_embed_client(&cfg).expect("builds openai client");
        assert_eq!(client.config().model, "embeddinggemma-2:latest");
    }

    #[tokio::test]
    async fn live_ollama_embeddinggemma_768_and_256_dims_if_reachable() {
        // Opt-in: point ZIMTONITE_TEST_OLLAMA_URL at an Ollama /v1 endpoint
        // serving embeddinggemma-2, e.g. http://localhost:11434/v1.
        let Ok(base_url) = std::env::var("ZIMTONITE_TEST_OLLAMA_URL") else {
            eprintln!("skipping live Ollama test: ZIMTONITE_TEST_OLLAMA_URL not set");
            return;
        };
        let base_url = base_url.trim_end_matches('/');
        let probe_client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(2))
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .expect("probe client");

        let reachable = matches!(
            probe_client.get(format!("{base_url}/models")).send().await,
            Ok(resp) if resp.status().is_success()
        );
        if !reachable {
            eprintln!("skipping live Ollama test: {base_url} unreachable");
            return;
        }

        for dims in [768_u32, 256_u32] {
            let cfg = ProviderConfig {
                id: format!("ollama-{dims}"),
                name: format!("Ollama {dims}d"),
                adapter: ProviderAdapter::OpenAiCompatible,
                base_url: base_url.to_string(),
                batch_urls: Vec::new(),
                model: "embeddinggemma-2:latest".to_string(),
                dimensions: dims,
                api_key: None,
                is_cloud: false,
                query_prefix: Some("task: search result | query: ".to_string()),
                doc_prefix: Some("title: none | text: ".to_string()),
                cost_per_million_tokens: None,
            };

            let client = create_embed_client(&cfg).expect("create client");
            let test_res = match client.test_connection().await {
                Ok(res) => res,
                Err(err) if err.is_embedding_unavailable() => {
                    eprintln!("skipping live Ollama test ({dims}d): {err}");
                    return;
                }
                Err(err) => panic!("test_connection failed unexpectedly: {err}"),
            };
            assert!(test_res.reachable);
            assert_eq!(test_res.dimensions, dims);

            let docs = vec![
                "Photosynthesis converts sunlight into chemical energy.".to_string(),
                "The Eiffel Tower is located in Paris.".to_string(),
            ];
            let doc_vecs = client.embed_documents(&docs).await.expect("embed docs");
            assert_eq!(doc_vecs.len(), 2);
            for v in &doc_vecs {
                assert_eq!(v.len(), dims as usize);
                assert!((l2_norm(v) - 1.0).abs() < 1e-4);
                assert_eq!(quantize_i8(v).len(), dims as usize);
            }

            let q_vec = client
                .embed_query("How do plants make energy from light?")
                .await
                .expect("embed query");
            assert_eq!(q_vec.len(), dims as usize);
            assert!((l2_norm(&q_vec) - 1.0).abs() < 1e-4);
        }
    }
}
