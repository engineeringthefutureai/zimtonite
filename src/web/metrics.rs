//! Prometheus `/metrics` registry and HTTP request/search/job telemetry.

use std::sync::Arc;

use axum::{
    extract::State,
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use prometheus::{
    Encoder, HistogramOpts, HistogramVec, IntCounterVec, IntGauge, IntGaugeVec, Opts, Registry,
    TextEncoder,
};

use crate::types::JobStatus;
use crate::web::backend::{AdminBackend, JobTelemetrySnapshot};

/// Per-router Prometheus metric registry for Zimtonite web, search, and indexing telemetry.
#[derive(Clone)]
pub struct WebMetrics {
    registry: Registry,
    pub http_requests_total: IntCounterVec,
    pub search_queries_total: IntCounterVec,
    pub search_duration_seconds: HistogramVec,
    pub jobs_active: IntGauge,
    pub embedding_errors_total: IntCounterVec,
    pub job_items_done: IntGaugeVec,
    pub job_items_total: IntGaugeVec,
    pub job_chunks_processed: IntGaugeVec,
    pub job_tokens_processed: IntGaugeVec,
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

        let job_items_done = IntGaugeVec::new(
            Opts::new(
                "zimtonite_job_items_done",
                "Completed items in the active indexing stage per book and mode",
            ),
            &["book", "stage", "mode"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let job_items_total = IntGaugeVec::new(
            Opts::new(
                "zimtonite_job_items_total",
                "Total items in the active indexing stage per book and mode",
            ),
            &["book", "stage", "mode"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let job_chunks_processed = IntGaugeVec::new(
            Opts::new(
                "zimtonite_job_chunks_processed",
                "Chunks processed or spooled so far per book and mode",
            ),
            &["book", "stage", "mode"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let job_tokens_processed = IntGaugeVec::new(
            Opts::new(
                "zimtonite_job_tokens_processed",
                "Tokens processed so far per book and mode",
            ),
            &["book", "stage", "mode"],
        )
        .unwrap_or_else(|_| unreachable!("static metric definition is valid"));

        let _ = registry.register(Box::new(http_requests_total.clone()));
        let _ = registry.register(Box::new(search_queries_total.clone()));
        let _ = registry.register(Box::new(search_duration_seconds.clone()));
        let _ = registry.register(Box::new(jobs_active.clone()));
        let _ = registry.register(Box::new(embedding_errors_total.clone()));
        let _ = registry.register(Box::new(job_items_done.clone()));
        let _ = registry.register(Box::new(job_items_total.clone()));
        let _ = registry.register(Box::new(job_chunks_processed.clone()));
        let _ = registry.register(Box::new(job_tokens_processed.clone()));

        Self {
            registry,
            http_requests_total,
            search_queries_total,
            search_duration_seconds,
            jobs_active,
            embedding_errors_total,
            job_items_done,
            job_items_total,
            job_chunks_processed,
            job_tokens_processed,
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

struct MetricsState<B> {
    backend: Arc<B>,
    metrics: WebMetrics,
}

impl<B> Clone for MetricsState<B> {
    fn clone(&self) -> Self {
        Self {
            backend: self.backend.clone(),
            metrics: self.metrics.clone(),
        }
    }
}

/// Builds the `/metrics` router, refreshing active job gauges on each scrape.
pub fn router<B: AdminBackend + 'static>(backend: Arc<B>, metrics: WebMetrics) -> Router {
    let state = MetricsState { backend, metrics };
    Router::new()
        .route("/metrics", get(serve_metrics::<B>))
        .with_state(state)
}

async fn serve_metrics<B: AdminBackend>(State(state): State<MetricsState<B>>) -> Response {
    state
        .metrics
        .http_requests_total
        .with_label_values(&["/metrics", "200"])
        .inc();

    if let Ok(jobs) = state.backend.list_jobs().await {
        state.metrics.job_items_done.reset();
        state.metrics.job_items_total.reset();
        state.metrics.job_chunks_processed.reset();
        state.metrics.job_tokens_processed.reset();

        let mut active_count = 0_i64;
        for job in jobs {
            if matches!(
                job.status,
                JobStatus::Running | JobStatus::Paused | JobStatus::Queued
            ) {
                active_count += 1;
                let snap = JobTelemetrySnapshot::from_job(job);
                let labels = [
                    snap.job.book_slug.as_str(),
                    snap.job.stage.as_str(),
                    snap.job.mode.as_str(),
                ];
                state
                    .metrics
                    .job_items_done
                    .with_label_values(&labels)
                    .set(i64::try_from(snap.job.items_done).unwrap_or(i64::MAX));
                state
                    .metrics
                    .job_items_total
                    .with_label_values(&labels)
                    .set(i64::try_from(snap.job.items_total).unwrap_or(i64::MAX));
                state
                    .metrics
                    .job_chunks_processed
                    .with_label_values(&labels)
                    .set(i64::try_from(snap.chunks_processed).unwrap_or(i64::MAX));
                state
                    .metrics
                    .job_tokens_processed
                    .with_label_values(&labels)
                    .set(i64::try_from(snap.job.tokens_processed).unwrap_or(i64::MAX));
            }
        }
        state.metrics.jobs_active.set(active_count);
    }

    match state.metrics.gather_text() {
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
