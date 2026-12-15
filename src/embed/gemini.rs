//! Google Gemini Embedding HTTP adapter (`:embedContent` and `:batchEmbedContents`).

use std::time::Instant;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::embed::math::{
    apply_prefix, build_http_client, map_http_status_error, map_reqwest_error,
    truncate_and_l2_normalize,
};
use crate::embed::{EmbeddingClient, ProviderTestResult};
use crate::error::{Result, ZimtoniteError};
use crate::types::ProviderConfig;

/// Default Gemini API v1beta base URL.
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Default Gemini Embedding 2 output dimensionality requested by Zimtonite.
pub const DEFAULT_GEMINI_DIMENSIONS: u32 = 768;

/// Published Gemini Embedding 2 input token price in USD per 1,000,000 tokens.
pub const GEMINI_COST_PER_MILLION_TOKENS_USD: f64 = 0.20;

/// Placeholder value treated as an unconfigured API key.
pub const GEMINI_PLACEHOLDER_API_KEY: &str = "your-gemini-api-key-here";

/// Maximum requests accepted in a single Gemini `:batchEmbedContents` call.
const GEMINI_MAX_BATCH_SIZE: usize = 100;

/// Estimates Gemini Embedding 2 spend in USD at `$0.20 / 1M` input tokens.
pub fn estimate_gemini_cost_usd(total_tokens: u64) -> f64 {
    estimate_embedding_cost_usd(total_tokens, Some(GEMINI_COST_PER_MILLION_TOKENS_USD))
}

/// Estimates embedding spend in USD for a token count and optional per-million rate.
pub fn estimate_embedding_cost_usd(total_tokens: u64, cost_per_million_tokens: Option<f64>) -> f64 {
    let rate = cost_per_million_tokens.unwrap_or(0.0).max(0.0);
    (total_tokens as f64 / 1_000_000.0) * rate
}

/// Validates that a Gemini API key is present and not a placeholder value.
pub fn validate_gemini_api_key(raw: Option<&str>) -> Result<String> {
    let key = raw.map(str::trim).unwrap_or("");
    if key.is_empty() || key == GEMINI_PLACEHOLDER_API_KEY {
        return Err(ZimtoniteError::Config(
            "Gemini API key is not configured".to_string(),
        ));
    }
    Ok(key.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum GeminiTaskType {
    RetrievalQuery,
    RetrievalDocument,
}

#[derive(Debug, Serialize)]
struct GeminiPart<'a> {
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct GeminiContent<'a> {
    parts: Vec<GeminiPart<'a>>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbedRequest<'a> {
    model: &'a str,
    content: GeminiContent<'a>,
    task_type: GeminiTaskType,
    output_dimensionality: u32,
}

#[derive(Debug, Serialize)]
struct GeminiBatchEmbedRequest<'a> {
    requests: Vec<GeminiEmbedRequest<'a>>,
}

#[derive(Debug, Deserialize)]
struct GeminiEmbeddingValues {
    values: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct GeminiEmbedResponse {
    embedding: GeminiEmbeddingValues,
}

#[derive(Debug, Deserialize)]
struct GeminiBatchEmbedResponse {
    embeddings: Vec<GeminiEmbeddingValues>,
}

/// Client for the Google Gemini Embedding API (`embedContent` and `batchEmbedContents`).
#[derive(Clone)]
pub struct GeminiClient {
    config: ProviderConfig,
    client: reqwest::Client,
    base_url: String,
    model_id: String,
    model_resource: String,
    output_dimensionality: u32,
    api_key: String,
}

impl std::fmt::Debug for GeminiClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiClient")
            .field("config", &self.config)
            .field("base_url", &self.base_url)
            .field("model_id", &self.model_id)
            .field("output_dimensionality", &self.output_dimensionality)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl GeminiClient {
    /// Creates a new Gemini embedding client, rejecting empty or placeholder API keys.
    pub fn new(config: ProviderConfig) -> Result<Self> {
        let api_key = validate_gemini_api_key(config.api_key.as_deref())?;
        let raw_model = config.model.trim();
        if raw_model.is_empty() {
            return Err(ZimtoniteError::Config(
                "gemini provider model must not be empty".to_string(),
            ));
        }

        let model_id = raw_model
            .strip_prefix("models/")
            .unwrap_or(raw_model)
            .to_string();
        let model_resource = format!("models/{model_id}");
        let base_url = normalize_gemini_base_url(&config.base_url);
        let output_dimensionality = if config.dimensions == 0 {
            DEFAULT_GEMINI_DIMENSIONS
        } else {
            config.dimensions
        };
        let client = build_http_client()?;

        Ok(Self {
            config,
            client,
            base_url,
            model_id,
            model_resource,
            output_dimensionality,
            api_key,
        })
    }

    fn build_single_payload<'a>(
        &'a self,
        text: &'a str,
        task_type: GeminiTaskType,
    ) -> GeminiEmbedRequest<'a> {
        GeminiEmbedRequest {
            model: &self.model_resource,
            content: GeminiContent {
                parts: vec![GeminiPart { text }],
            },
            task_type,
            output_dimensionality: self.output_dimensionality,
        }
    }

    fn normalize_output(&self, values: Vec<f32>) -> Result<Vec<f32>> {
        let target_dims = self.output_dimensionality as usize;
        if values.len() < target_dims {
            return Err(ZimtoniteError::Embedding(format!(
                "embedding dimension mismatch from '{}': expected at least {}, got {}",
                self.config.name,
                target_dims,
                values.len()
            )));
        }
        Ok(truncate_and_l2_normalize(&values, target_dims))
    }

    async fn embed_batch_chunk(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let url = format!(
            "{}/{}:batchEmbedContents",
            self.base_url, self.model_resource
        );
        let requests = inputs
            .iter()
            .map(|text| self.build_single_payload(text, GeminiTaskType::RetrievalDocument))
            .collect();
        let payload = GeminiBatchEmbedRequest { requests };

        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&payload)
            .send()
            .await
            .map_err(|err| map_reqwest_error(&self.config.name, err))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(map_http_status_error(&self.config.name, status, &body));
        }

        let parsed: GeminiBatchEmbedResponse = resp.json().await.map_err(|err| {
            ZimtoniteError::Embedding(format!(
                "invalid JSON response from '{}': {err}",
                self.config.name
            ))
        })?;

        if parsed.embeddings.len() != inputs.len() {
            return Err(ZimtoniteError::Embedding(format!(
                "embedding count mismatch from '{}': expected {}, got {}",
                self.config.name,
                inputs.len(),
                parsed.embeddings.len()
            )));
        }

        parsed
            .embeddings
            .into_iter()
            .map(|emb| self.normalize_output(emb.values))
            .collect()
    }
}

fn normalize_gemini_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        DEFAULT_GEMINI_BASE_URL.to_string()
    } else if trimmed == "https://generativelanguage.googleapis.com" {
        format!("{trimmed}/v1beta")
    } else {
        trimmed.to_string()
    }
}

#[async_trait]
impl EmbeddingClient for GeminiClient {
    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let prefixed: Vec<String> = texts
            .iter()
            .map(|t| apply_prefix(self.config.doc_prefix.as_deref(), t))
            .collect();

        let mut all = Vec::with_capacity(prefixed.len());
        for chunk in prefixed.chunks(GEMINI_MAX_BATCH_SIZE) {
            all.extend(self.embed_batch_chunk(chunk).await?);
        }
        Ok(all)
    }

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        let prefixed = apply_prefix(self.config.query_prefix.as_deref(), query);
        let url = format!("{}/{}:embedContent", self.base_url, self.model_resource);
        let payload = self.build_single_payload(&prefixed, GeminiTaskType::RetrievalQuery);

        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&payload)
            .send()
            .await
            .map_err(|err| map_reqwest_error(&self.config.name, err))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(map_http_status_error(&self.config.name, status, &body));
        }

        let parsed: GeminiEmbedResponse = resp.json().await.map_err(|err| {
            ZimtoniteError::Embedding(format!(
                "invalid JSON response from '{}': {err}",
                self.config.name
            ))
        })?;

        self.normalize_output(parsed.embedding.values)
    }

    async fn test_connection(&self) -> Result<ProviderTestResult> {
        let start = Instant::now();
        let sample = self.embed_query("zimtonite connectivity test").await?;
        let latency_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let dimensions = u32::try_from(sample.len()).map_err(|_| {
            ZimtoniteError::Embedding("embedding dimensionality exceeds u32".to_string())
        })?;

        Ok(ProviderTestResult {
            reachable: true,
            model: self.model_id.clone(),
            dimensions,
            latency_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::create_embed_client;
    use crate::types::ProviderAdapter;
    use axum::{extract::State, http::HeaderMap, routing::post, Json, Router};
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};

    fn gemini_cfg(base_url: String, api_key: Option<String>) -> ProviderConfig {
        ProviderConfig {
            id: "gemini".to_string(),
            name: "Gemini Embedding 2".to_string(),
            adapter: ProviderAdapter::Gemini,
            base_url,
            batch_urls: Vec::new(),
            model: "gemini-embedding-2-preview".to_string(),
            dimensions: 768,
            api_key,
            is_cloud: true,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: Some(GEMINI_COST_PER_MILLION_TOKENS_USD),
        }
    }

    #[test]
    fn rejects_missing_or_placeholder_api_keys() {
        for bad in [
            None,
            Some(""),
            Some("   "),
            Some(GEMINI_PLACEHOLDER_API_KEY),
        ] {
            let cfg = gemini_cfg(
                DEFAULT_GEMINI_BASE_URL.to_string(),
                bad.map(ToString::to_string),
            );
            let err = GeminiClient::new(cfg).expect_err("must reject unconfigured key");
            assert!(matches!(err, ZimtoniteError::Config(_)));
        }
    }

    #[test]
    fn serializes_single_and_batch_payloads_with_task_types() {
        let cfg = gemini_cfg(
            DEFAULT_GEMINI_BASE_URL.to_string(),
            Some("test-key-not-real".to_string()),
        );
        let client = GeminiClient::new(cfg).expect("client");

        let single = serde_json::to_value(
            client.build_single_payload("what is photosynthesis", GeminiTaskType::RetrievalQuery),
        )
        .expect("serialize single");
        assert_eq!(single["model"], "models/gemini-embedding-2-preview");
        assert_eq!(single["taskType"], "RETRIEVAL_QUERY");
        assert_eq!(single["outputDimensionality"], 768);
        assert_eq!(
            single["content"]["parts"][0]["text"],
            "what is photosynthesis"
        );

        let batch = serde_json::to_value(GeminiBatchEmbedRequest {
            requests: vec![
                client.build_single_payload("doc one", GeminiTaskType::RetrievalDocument),
                client.build_single_payload("doc two", GeminiTaskType::RetrievalDocument),
            ],
        })
        .expect("serialize batch");
        assert_eq!(batch["requests"].as_array().expect("arr").len(), 2);
        assert_eq!(batch["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT");
        assert_eq!(batch["requests"][1]["outputDimensionality"], 768);
    }

    #[test]
    fn estimates_gemini_cost_at_twenty_cents_per_million_tokens() {
        assert!((estimate_gemini_cost_usd(1_000_000) - 0.20).abs() < 1e-12);
        assert!((estimate_gemini_cost_usd(5_000_000_000) - 1_000.0).abs() < 1e-6);
        assert!((estimate_embedding_cost_usd(500_000, None) - 0.0).abs() < 1e-12);
    }

    #[derive(Default)]
    struct MockGeminiState {
        last_api_key_header: Mutex<Option<String>>,
        last_payload: Mutex<Option<Value>>,
    }

    async fn mock_embed_content(
        State(state): State<Arc<MockGeminiState>>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        let key = headers
            .get("x-goog-api-key")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        *state.last_api_key_header.lock().expect("lock") = key;
        *state.last_payload.lock().expect("lock") = Some(body);

        Json(json!({
            "embedding": { "values": [3.0, 4.0] }
        }))
    }

    async fn mock_batch_embed(
        State(state): State<Arc<MockGeminiState>>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        let key = headers
            .get("x-goog-api-key")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        *state.last_api_key_header.lock().expect("lock") = key;
        *state.last_payload.lock().expect("lock") = Some(body.clone());

        let count = body["requests"].as_array().map(Vec::len).unwrap_or(0);
        let embeddings: Vec<Value> = (0..count)
            .map(|_| json!({ "values": [0.0, 5.0] }))
            .collect();
        Json(json!({ "embeddings": embeddings }))
    }

    #[tokio::test]
    async fn gemini_client_sends_api_key_header_and_normalizes_outputs() {
        let state = Arc::new(MockGeminiState::default());
        let app = Router::new()
            .route(
                "/v1beta/models/gemini-embedding-2-preview:embedContent",
                post(mock_embed_content),
            )
            .route(
                "/v1beta/models/gemini-embedding-2-preview:batchEmbedContents",
                post(mock_batch_embed),
            )
            .with_state(Arc::clone(&state));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });

        let mut cfg = gemini_cfg(
            format!("http://{addr}/v1beta"),
            Some("mock-gemini-key".to_string()),
        );
        cfg.dimensions = 2;

        let client = create_embed_client(&cfg).expect("create gemini client");
        let q = client.embed_query("test query").await.expect("embed_query");
        assert!((q[0] - 0.6).abs() < 1e-5);
        assert!((q[1] - 0.8).abs() < 1e-5);
        assert_eq!(
            state.last_api_key_header.lock().expect("lock").as_deref(),
            Some("mock-gemini-key")
        );

        let docs = client
            .embed_documents(&["doc a".to_string(), "doc b".to_string()])
            .await
            .expect("embed_documents");
        assert_eq!(docs.len(), 2);
        for d in docs {
            assert!((d[0] - 0.0).abs() < 1e-5);
            assert!((d[1] - 1.0).abs() < 1e-5);
        }
        let payload = state
            .last_payload
            .lock()
            .expect("lock")
            .clone()
            .expect("body");
        assert_eq!(payload["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT");
    }

    #[tokio::test]
    async fn live_gemini_smoke_test_if_configured() {
        let _ = dotenvy::dotenv();
        let api_key = match std::env::var("GEMINI_API_KEY") {
            Ok(val) if validate_gemini_api_key(Some(&val)).is_ok() => val,
            _ => {
                eprintln!("skipping live Gemini test: GEMINI_API_KEY not configured");
                return;
            }
        };

        let model = std::env::var("GEMINI_EMBED_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gemini-embedding-2-preview".to_string());

        let mut cfg = gemini_cfg(DEFAULT_GEMINI_BASE_URL.to_string(), Some(api_key));
        cfg.model = model;
        cfg.dimensions = DEFAULT_GEMINI_DIMENSIONS;

        let client = create_embed_client(&cfg).expect("create gemini client");
        let test_res = match client.test_connection().await {
            Ok(res) => res,
            Err(err) if err.is_embedding_unavailable() => {
                eprintln!("skipping live Gemini test: endpoint unavailable");
                return;
            }
            Err(err) => panic!("live Gemini test_connection failed: {err}"),
        };
        assert!(test_res.reachable);
        assert_eq!(test_res.dimensions, DEFAULT_GEMINI_DIMENSIONS);

        let docs = vec!["Alpha beta.".to_string(), "Gamma delta.".to_string()];
        let vecs = client.embed_documents(&docs).await.expect("embed 2 docs");
        assert_eq!(vecs.len(), 2);
        for v in vecs {
            assert_eq!(v.len(), DEFAULT_GEMINI_DIMENSIONS as usize);
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4);
        }
    }
}
