//! OpenRouter embedding pricing client with in-memory TTL cache and offline fallback.
//!
//! Fetches `/api/v1/embeddings/models` to estimate equivalent OpenRouter API cost
//! for local embedding models (and cross-check cloud rates) while keeping every
//! calculation transparent via an explicit token formula.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::types::ProviderConfig;

/// Default OpenRouter embeddings catalog endpoint.
pub const DEFAULT_OPENROUTER_EMBEDDINGS_URL: &str =
    "https://openrouter.ai/api/v1/embeddings/models";
/// Fallback USD per 1M input tokens when OpenRouter cannot be reached (`text-embedding-3-small`).
pub const FALLBACK_OPENROUTER_MODEL: &str = "openai/text-embedding-3-small";
pub const FALLBACK_OPENROUTER_USD_PER_MILLION: f64 = 0.02;

const CACHE_TTL: Duration = Duration::from_secs(6 * 3600);
const HTTP_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
struct OpenRouterModelPrice {
    id: String,
    usd_per_million_tokens: f64,
}

/// Price quote resolved for a reference OpenRouter embedding model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenRouterPriceQuote {
    /// OpenRouter model slug used for comparison.
    pub model_id: String,
    /// USD per 1,000,000 input tokens.
    pub usd_per_million_tokens: f64,
    /// `true` when sourced from live OpenRouter API data; `false` when using offline fallback.
    pub live: bool,
}

/// Transparent token and cost breakdown for an indexing job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostBreakdown {
    /// Tokens processed so far by this job.
    pub tokens_processed: u64,
    /// Estimated total tokens across all eligible chunks/articles.
    pub tokens_estimated: u64,
    /// Whether the configured provider is a metered cloud API.
    pub is_cloud: bool,
    /// Configured provider model identifier (or `"keyword-only"`).
    pub provider_model: String,
    /// Provider USD rate per 1M tokens when metered.
    pub provider_rate_per_million_usd: Option<f64>,
    /// Actual metered USD spend so far (`0.0` for local/keyword).
    pub actual_spend_usd: f64,
    /// Estimated total metered USD spend (`0.0` for local/keyword).
    pub actual_estimated_usd: f64,
    /// OpenRouter reference model used for hypothetical cloud comparison.
    pub openrouter_ref_model: String,
    /// OpenRouter reference USD rate per 1M input tokens.
    pub openrouter_ref_rate_per_million_usd: f64,
    /// Hypothetical USD spend on OpenRouter for `tokens_processed`.
    pub openrouter_ref_spend_usd: f64,
    /// Hypothetical USD spend on OpenRouter for `tokens_estimated`.
    pub openrouter_ref_estimated_usd: f64,
    /// Whether the OpenRouter reference rate came from a live API fetch.
    pub pricing_live: bool,
    /// Human-readable formula explanation.
    pub explanation: String,
}

#[derive(Debug, Deserialize)]
struct OpenRouterModelsPayload {
    #[serde(default)]
    data: Vec<OpenRouterModelEntry>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterModelEntry {
    id: String,
    #[serde(default)]
    pricing: Option<OpenRouterPricing>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterPricing {
    #[serde(default)]
    prompt: Option<String>,
}

struct CachedCatalog {
    entries: Vec<OpenRouterModelPrice>,
    fetched_at: Instant,
}

/// Thread-safe cached OpenRouter embedding pricing lookup with offline fallback.
pub struct OpenRouterPricingCache {
    endpoint_url: String,
    client: reqwest::Client,
    cache: RwLock<Option<CachedCatalog>>,
}

impl Default for OpenRouterPricingCache {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenRouterPricingCache {
    /// Creates a cache pointing at [`DEFAULT_OPENROUTER_EMBEDDINGS_URL`].
    pub fn new() -> Self {
        Self::with_endpoint_url(DEFAULT_OPENROUTER_EMBEDDINGS_URL)
    }

    /// Creates a cache using a custom OpenRouter-compatible models endpoint URL.
    pub fn with_endpoint_url(endpoint_url: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .build()
            .unwrap_or_default();
        Self {
            endpoint_url: endpoint_url.into(),
            client,
            cache: RwLock::new(None),
        }
    }

    /// Returns a price quote matching `model` (live if reachable, else cached/fallback).
    pub async fn quote_for_model(&self, model: &str) -> OpenRouterPriceQuote {
        {
            let guard = self.cache.read().await;
            if let Some(ref cat) = *guard {
                if cat.fetched_at.elapsed() < CACHE_TTL && !cat.entries.is_empty() {
                    return select_quote(&cat.entries, model, true);
                }
            }
        }

        if let Ok(fresh) = self.fetch_live_catalog().await {
            if !fresh.is_empty() {
                let quote = select_quote(&fresh, model, true);
                let mut guard = self.cache.write().await;
                *guard = Some(CachedCatalog {
                    entries: fresh,
                    fetched_at: Instant::now(),
                });
                return quote;
            }
        }

        {
            let guard = self.cache.read().await;
            if let Some(ref cat) = *guard {
                if !cat.entries.is_empty() {
                    return select_quote(&cat.entries, model, false);
                }
            }
        }

        select_quote(&offline_fallback_catalog(), model, false)
    }

    async fn fetch_live_catalog(&self) -> std::result::Result<Vec<OpenRouterModelPrice>, ()> {
        let resp = self
            .client
            .get(&self.endpoint_url)
            .send()
            .await
            .map_err(|err| {
                tracing::debug!(error = %err, "failed to fetch OpenRouter embedding pricing; using fallback");
            })?;
        if !resp.status().is_success() {
            return Err(());
        }
        let payload: OpenRouterModelsPayload = resp.json().await.map_err(|_| ())?;
        Ok(parse_openrouter_models(payload))
    }
}

fn parse_openrouter_models(payload: OpenRouterModelsPayload) -> Vec<OpenRouterModelPrice> {
    payload
        .data
        .into_iter()
        .filter_map(|entry| {
            let prompt_str = entry.pricing?.prompt?;
            let per_token: f64 = prompt_str.trim().parse().ok()?;
            if !per_token.is_finite() || per_token < 0.0 {
                return None;
            }
            Some(OpenRouterModelPrice {
                id: entry.id,
                usd_per_million_tokens: per_token * 1_000_000.0,
            })
        })
        .collect()
}

fn offline_fallback_catalog() -> Vec<OpenRouterModelPrice> {
    vec![
        OpenRouterModelPrice {
            id: FALLBACK_OPENROUTER_MODEL.to_string(),
            usd_per_million_tokens: FALLBACK_OPENROUTER_USD_PER_MILLION,
        },
        OpenRouterModelPrice {
            id: "google/gemini-embedding-2".to_string(),
            usd_per_million_tokens: 0.20,
        },
        OpenRouterModelPrice {
            id: "perplexity/pplx-embed-v2-context-0.6b".to_string(),
            usd_per_million_tokens: 0.02,
        },
        OpenRouterModelPrice {
            id: "baai/bge-base-en-v1.5".to_string(),
            usd_per_million_tokens: 0.005,
        },
        OpenRouterModelPrice {
            id: "intfloat/e5-large-v2".to_string(),
            usd_per_million_tokens: 0.01,
        },
    ]
}

fn select_quote(entries: &[OpenRouterModelPrice], model: &str, live: bool) -> OpenRouterPriceQuote {
    let needle_raw = model.trim().to_ascii_lowercase();
    let needle = needle_raw
        .split(':')
        .next()
        .unwrap_or(&needle_raw)
        .rsplit('/')
        .next()
        .unwrap_or(&needle_raw);

    if !needle.is_empty() {
        if let Some(hit) = entries
            .iter()
            .find(|e| {
                let id_lower = e.id.to_ascii_lowercase();
                let suffix = id_lower.rsplit('/').next().unwrap_or(&id_lower);
                id_lower == needle_raw || suffix == needle
            })
            .or_else(|| {
                entries.iter().find(|e| {
                    let id_lower = e.id.to_ascii_lowercase();
                    let suffix = id_lower.rsplit('/').next().unwrap_or(&id_lower);
                    suffix.contains(needle) || needle.contains(suffix)
                })
            })
        {
            return OpenRouterPriceQuote {
                model_id: hit.id.clone(),
                usd_per_million_tokens: hit.usd_per_million_tokens,
                live,
            };
        }
    }

    // Fall back to a widely used budget OpenRouter embedding tier, or median paid tier.
    if let Some(small) = entries
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(FALLBACK_OPENROUTER_MODEL))
    {
        return OpenRouterPriceQuote {
            model_id: small.id.clone(),
            usd_per_million_tokens: small.usd_per_million_tokens,
            live,
        };
    }

    let mut paid: Vec<&OpenRouterModelPrice> = entries
        .iter()
        .filter(|e| e.usd_per_million_tokens > 0.0)
        .collect();
    if !paid.is_empty() {
        paid.sort_by(|a, b| {
            a.usd_per_million_tokens
                .total_cmp(&b.usd_per_million_tokens)
        });
        let mid = paid[paid.len() / 2];
        return OpenRouterPriceQuote {
            model_id: mid.id.clone(),
            usd_per_million_tokens: mid.usd_per_million_tokens,
            live,
        };
    }

    OpenRouterPriceQuote {
        model_id: FALLBACK_OPENROUTER_MODEL.to_string(),
        usd_per_million_tokens: FALLBACK_OPENROUTER_USD_PER_MILLION,
        live: false,
    }
}

/// Computes a transparent [`CostBreakdown`] for a job using actual tokens/rates and `quote`.
pub fn build_cost_breakdown(
    tokens_processed: u64,
    tokens_estimated: u64,
    actual_spend_usd: f64,
    actual_estimated_usd: f64,
    provider: Option<&ProviderConfig>,
    quote: &OpenRouterPriceQuote,
) -> CostBreakdown {
    let ref_spend = (tokens_processed as f64 / 1_000_000.0) * quote.usd_per_million_tokens;
    let ref_est = (tokens_estimated as f64 / 1_000_000.0) * quote.usd_per_million_tokens;
    let is_cloud = provider.is_some_and(|p| p.is_cloud);
    let provider_model = provider
        .map(|p| p.model.clone())
        .unwrap_or_else(|| "keyword-only".to_string());
    let provider_rate = provider.and_then(|p| p.cost_per_million_tokens);
    let source_tag = if quote.live {
        "OpenRouter live"
    } else {
        "OpenRouter offline fallback"
    };

    let explanation = if is_cloud {
        let rate_str = provider_rate
            .map(|r| format!("${r:.4}/1M tokens"))
            .unwrap_or_else(|| "metered rate".to_string());
        format!(
            "{provider_model} ({rate_str}): tokens * rate / 1,000,000 = ${actual_spend_usd:.4} spent (~${actual_estimated_usd:.4} est.) | Equiv. {} @ ${:.4}/1M ({source_tag}): ~${ref_spend:.4}",
            quote.model_id, quote.usd_per_million_tokens
        )
    } else {
        format!(
            "Local/keyword ($0.00 actual) · Cloud equiv. via {} @ ${:.4}/1M ({source_tag}): (tokens / 1,000,000) * ${:.4} = ~${ref_spend:.4} (~${ref_est:.4} est.)",
            quote.model_id, quote.usd_per_million_tokens, quote.usd_per_million_tokens
        )
    };

    CostBreakdown {
        tokens_processed,
        tokens_estimated,
        is_cloud,
        provider_model,
        provider_rate_per_million_usd: provider_rate,
        actual_spend_usd,
        actual_estimated_usd,
        openrouter_ref_model: quote.model_id.clone(),
        openrouter_ref_rate_per_million_usd: quote.usd_per_million_tokens,
        openrouter_ref_spend_usd: ref_spend,
        openrouter_ref_estimated_usd: ref_est,
        pricing_live: quote.live,
        explanation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::get, Json, Router};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn fetches_live_openrouter_pricing_and_falls_back_gracefully() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let app = Router::new().route(
            "/api/v1/embeddings/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        { "id": "openai/text-embedding-3-small", "pricing": { "prompt": "0.00000002" } },
                        { "id": "google/gemini-embedding-2", "pricing": { "prompt": "0.0000002" } }
                    ]
                }))
            }),
        );
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let cache = OpenRouterPricingCache::with_endpoint_url(format!(
            "http://{addr}/api/v1/embeddings/models"
        ));
        let gemma_quote = cache.quote_for_model("embeddinggemma-2:latest").await;
        assert!(gemma_quote.live);
        assert_eq!(gemma_quote.model_id, "openai/text-embedding-3-small");
        assert!((gemma_quote.usd_per_million_tokens - 0.02).abs() < 1e-6);

        let gemini_quote = cache.quote_for_model("gemini-embedding-2-preview").await;
        assert!(gemini_quote.live);
        assert_eq!(gemini_quote.model_id, "google/gemini-embedding-2");
        assert!((gemini_quote.usd_per_million_tokens - 0.20).abs() < 1e-6);

        let breakdown = build_cost_breakdown(5_000_000, 10_000_000, 0.0, 0.0, None, &gemma_quote);
        assert_eq!(breakdown.actual_spend_usd, 0.0);
        assert!((breakdown.openrouter_ref_spend_usd - 0.10).abs() < 1e-6);
        assert!((breakdown.openrouter_ref_estimated_usd - 0.20).abs() < 1e-6);
        assert!(breakdown.explanation.contains("OpenRouter live"));

        server.abort();

        // Unreachable endpoint falls back offline cleanly without erroring.
        let closed = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let closed_addr = closed.local_addr().expect("addr");
        drop(closed);
        let offline = OpenRouterPricingCache::with_endpoint_url(format!(
            "http://{closed_addr}/api/v1/embeddings/models"
        ));
        let fb = offline.quote_for_model("embeddinggemma-2").await;
        assert!(!fb.live);
        assert_eq!(fb.model_id, FALLBACK_OPENROUTER_MODEL);
        assert!((fb.usd_per_million_tokens - 0.02).abs() < 1e-6);
    }
}
