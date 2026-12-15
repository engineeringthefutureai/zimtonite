//! OpenAI-compatible HTTP embedding adapter (`/v1/embeddings` and `/v1/models`).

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

/// Client for OpenAI-compatible embedding servers (Ollama, llama.cpp, vLLM, TEI, OpenAI).
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleClient {
    config: ProviderConfig,
    client: reqwest::Client,
    base_url: String,
}

#[derive(Debug, Serialize)]
struct OpenAiEmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingData>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingData {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsResponse {
    #[serde(default)]
    data: Vec<OpenAiModelInfo>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelInfo {
    id: String,
}

impl OpenAiCompatibleClient {
    /// Creates a new OpenAI-compatible embedding client from `config`.
    pub fn new(config: ProviderConfig) -> Result<Self> {
        let base_url = config.base_url.trim().trim_end_matches('/').to_string();
        if base_url.is_empty() {
            return Err(ZimtoniteError::Config(
                "openai-compatible provider base_url must not be empty".to_string(),
            ));
        }
        if config.model.trim().is_empty() {
            return Err(ZimtoniteError::Config(
                "openai-compatible provider model must not be empty".to_string(),
            ));
        }

        let client = build_http_client()?;
        Ok(Self {
            config,
            client,
            base_url,
        })
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.config.api_key.as_deref().map(str::trim) {
            Some(key) if !key.is_empty() => req.bearer_auth(key),
            _ => req,
        }
    }

    async fn embed_batch(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let url = format!("{}/embeddings", self.base_url);
        let requested_dims = (self.config.dimensions > 0).then_some(self.config.dimensions);
        let payload = OpenAiEmbeddingRequest {
            model: &self.config.model,
            input: inputs,
            dimensions: requested_dims,
        };

        let req = self.apply_auth(self.client.post(&url).json(&payload));
        let resp = req
            .send()
            .await
            .map_err(|err| map_reqwest_error(&self.config.name, err))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(map_http_status_error(&self.config.name, status, &body));
        }

        let mut parsed: OpenAiEmbeddingResponse = resp.json().await.map_err(|err| {
            ZimtoniteError::Embedding(format!(
                "invalid JSON response from '{}': {err}",
                self.config.name
            ))
        })?;

        if parsed.data.len() != inputs.len() {
            return Err(ZimtoniteError::Embedding(format!(
                "embedding count mismatch from '{}': expected {}, got {}",
                self.config.name,
                inputs.len(),
                parsed.data.len()
            )));
        }

        parsed.data.sort_by_key(|item| item.index);

        let target_dims = self.config.dimensions as usize;
        let mut out = Vec::with_capacity(parsed.data.len());
        for item in parsed.data {
            if target_dims > 0 {
                if item.embedding.len() < target_dims {
                    return Err(ZimtoniteError::Embedding(format!(
                        "embedding dimension mismatch from '{}': expected at least {}, got {}",
                        self.config.name,
                        target_dims,
                        item.embedding.len()
                    )));
                }
                out.push(truncate_and_l2_normalize(&item.embedding, target_dims));
            } else {
                let len = item.embedding.len();
                out.push(truncate_and_l2_normalize(&item.embedding, len));
            }
        }

        Ok(out)
    }

    async fn check_models(&self) -> Result<Option<String>> {
        let url = format!("{}/models", self.base_url);
        let req = self.apply_auth(self.client.get(&url));
        let resp = req
            .send()
            .await
            .map_err(|err| map_reqwest_error(&self.config.name, err))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(map_http_status_error(&self.config.name, status, &body));
        }

        let body = resp.text().await.unwrap_or_default();
        if let Ok(parsed) = serde_json::from_str::<OpenAiModelsResponse>(&body) {
            if let Some(found) = parsed.data.into_iter().find(|m| m.id == self.config.model) {
                return Ok(Some(found.id));
            }
        }
        Ok(None)
    }
}

#[async_trait]
impl EmbeddingClient for OpenAiCompatibleClient {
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
        self.embed_batch(&prefixed).await
    }

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        let prefixed = apply_prefix(self.config.query_prefix.as_deref(), query);
        let mut results = self.embed_batch(&[prefixed]).await?;
        results.pop().ok_or_else(|| {
            ZimtoniteError::Embedding(format!(
                "provider '{}' returned empty embedding list",
                self.config.name
            ))
        })
    }

    async fn test_connection(&self) -> Result<ProviderTestResult> {
        let start = Instant::now();
        let listed_model = self.check_models().await?;
        let sample = self.embed_query("zimtonite connectivity test").await?;
        let latency_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let dimensions = u32::try_from(sample.len()).map_err(|_| {
            ZimtoniteError::Embedding("embedding dimensionality exceeds u32".to_string())
        })?;

        Ok(ProviderTestResult {
            reachable: true,
            model: listed_model.unwrap_or_else(|| self.config.model.clone()),
            dimensions,
            latency_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ProviderAdapter;
    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::{get, post},
        Json, Router,
    };
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct MockState {
        last_auth: Mutex<Option<String>>,
        last_body: Mutex<Option<Value>>,
    }

    async fn mock_models(State(state): State<Arc<MockState>>, headers: HeaderMap) -> Json<Value> {
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        *state.last_auth.lock().expect("lock") = auth;
        Json(json!({
            "data": [{ "id": "embeddinggemma-2:latest" }]
        }))
    }

    async fn mock_embeddings(
        State(state): State<Arc<MockState>>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        *state.last_auth.lock().expect("lock") = auth;
        *state.last_body.lock().expect("lock") = Some(body.clone());

        let inputs = body["input"].as_array().map(Vec::len).unwrap_or(0);
        // Intentionally return reversed indices and 4 dims (even if 2 dims requested)
        // to test sorting and Matryoshka truncation + L2 renormalization.
        let mut data = Vec::new();
        for idx in (0..inputs).rev() {
            let base = (idx + 1) as f32;
            data.push(json!({
                "index": idx,
                "embedding": [3.0 * base, 4.0 * base, 12.0 * base, 0.0]
            }));
        }
        Json(json!({ "data": data }))
    }

    async fn mock_503() -> (StatusCode, &'static str) {
        (StatusCode::SERVICE_UNAVAILABLE, "overloaded")
    }

    #[tokio::test]
    async fn openai_client_applies_prefixes_auth_sorting_and_truncation() {
        let state = Arc::new(MockState::default());
        let app = Router::new()
            .route("/v1/models", get(mock_models))
            .route("/v1/embeddings", post(mock_embeddings))
            .with_state(Arc::clone(&state));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });

        let cfg = ProviderConfig {
            id: "mock-openai".to_string(),
            name: "Mock OpenAI".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: format!("http://{addr}/v1/"),
            batch_urls: Vec::new(),
            model: "embeddinggemma-2:latest".to_string(),
            dimensions: 2,
            api_key: Some("test-bearer-secret".to_string()),
            is_cloud: false,
            query_prefix: Some("q: ".to_string()),
            doc_prefix: Some("d: ".to_string()),
            cost_per_million_tokens: None,
        };

        let client = OpenAiCompatibleClient::new(cfg).expect("client");
        let test_res = client.test_connection().await.expect("test_connection");
        assert!(test_res.reachable);
        assert_eq!(test_res.model, "embeddinggemma-2:latest");
        assert_eq!(test_res.dimensions, 2);

        let docs = vec!["alpha".to_string(), "beta".to_string()];
        let vecs = client
            .embed_documents(&docs)
            .await
            .expect("embed_documents");
        assert_eq!(vecs.len(), 2);
        // [3*b, 4*b] normalized -> [0.6, 0.8] for both items
        for vec in &vecs {
            assert_eq!(vec.len(), 2);
            assert!((vec[0] - 0.6).abs() < 1e-5);
            assert!((vec[1] - 0.8).abs() < 1e-5);
        }

        let auth_seen = state.last_auth.lock().expect("lock").clone();
        assert_eq!(auth_seen.as_deref(), Some("Bearer test-bearer-secret"));

        let body_seen = state.last_body.lock().expect("lock").clone().expect("body");
        assert_eq!(body_seen["dimensions"], 2);
        assert_eq!(body_seen["input"][0], "d: alpha");
        assert_eq!(body_seen["input"][1], "d: beta");

        let q = client.embed_query("hello").await.expect("embed_query");
        assert_eq!(q.len(), 2);
        let q_body = state.last_body.lock().expect("lock").clone().expect("body");
        assert_eq!(q_body["input"][0], "q: hello");
    }

    #[tokio::test]
    async fn openai_client_maps_503_to_embedding_unavailable() {
        let app = Router::new().route("/v1/embeddings", post(mock_503));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });

        let cfg = ProviderConfig {
            id: "mock-503".to_string(),
            name: "Mock 503".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: format!("http://{addr}/v1"),
            batch_urls: Vec::new(),
            model: "test-model".to_string(),
            dimensions: 768,
            api_key: None,
            is_cloud: false,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: None,
        };
        let client = OpenAiCompatibleClient::new(cfg).expect("client");
        let err = client.embed_query("hi").await.expect_err("should fail");
        assert!(err.is_embedding_unavailable());
    }
}
