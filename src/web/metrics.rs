//! Prometheus `/metrics` registry and HTTP request/search/job telemetry.

use axum::{
    extract::State,
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use prometheus::{
    Encoder, HistogramOpts, HistogramVec, IntCounterVec, IntGauge, Opts, Registry, TextEncoder,
};

/// Per-router Prometheus metric registry for Zimtonite web, search, and indexing telemetry.
#[derive(Clone)]
pub struct WebMetrics {
    registry: Registry,
    pub http_requests_total: IntCounterVec,
    pub search_queries_total: IntCounterVec,
    pub search_duration_seconds: HistogramVec,
    pub jobs_active: IntGauge,
    pub embedding_errors_total: IntCounterVec,
}

impl Default for WebMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl WebMetrics {
    /// Creates a new isolated Prometheus registry with Zimtonite metrics registered.
    pub fn new() -> Self {
        let registry = Registry::new();

        let http_requests_total = IntCounterVec::new(
            Opts::new(
                "zimtonite_http_requests_total",
                "Total HTTP requests handled",
            ),
            &["route", "status"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let search_queries_total = IntCounterVec::new(
            Opts::new(
                "zimtonite_search_queries_total",
                "Total search queries executed",
            ),
            &["mode"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let search_duration_seconds = HistogramVec::new(
            HistogramOpts::new(
                "zimtonite_search_duration_seconds",
                "Search query latency in seconds",
            ),
            &["mode"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let jobs_active = IntGauge::with_opts(Opts::new(
            "zimtonite_jobs_active",
            "Number of currently running or paused indexing jobs",
        ))
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let embedding_errors_total = IntCounterVec::new(
            Opts::new(
                "zimtonite_embedding_errors_total",
                "Total external embedding provider errors",
            ),
            &["provider"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let _ = registry.register(Box::new(http_requests_total.clone()));
        let _ = registry.register(Box::new(search_queries_total.clone()));
        let _ = registry.register(Box::new(search_duration_seconds.clone()));
        let _ = registry.register(Box::new(jobs_active.clone()));
        let _ = registry.register(Box::new(embedding_errors_total.clone()));

        Self {
            registry,
            http_requests_total,
            search_queries_total,
            search_duration_seconds,
            jobs_active,
            embedding_errors_total,
        }
    }

    /// Encodes all registered metrics in Prometheus text exposition format.
    pub fn gather_text(&self) -> std::result::Result<String, String> {
        let encoder = TextEncoder::new();
        let families = self.registry.gather();
        let mut buf = Vec::new();
        encoder
            .encode(&families, &mut buf)
            .map_err(|err| format!("failed to encode prometheus metrics: {err}"))?;
        String::from_utf8(buf)
            .map_err(|err| format!("prometheus metrics output was not valid UTF-8: {err}"))
    }
}

/// Builds the `/metrics` router.
pub fn router(metrics: WebMetrics) -> Router {
    Router::new()
        .route("/metrics", get(serve_metrics))
        .with_state(metrics)
}

async fn serve_metrics(State(metrics): State<WebMetrics>) -> Response {
    metrics
        .http_requests_total
        .with_label_values(&["/metrics", "200"])
        .inc();

    match metrics.gather_text() {
        Ok(text) => {
            let mut resp = (StatusCode::OK, text).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
            );
            resp
        }
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err).into_response(),
    }
}
