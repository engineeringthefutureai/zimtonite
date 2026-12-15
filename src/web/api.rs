//! JSON API endpoints: `/api/books`, `/api/search`, `/api/jobs`, and `/api/health`.

use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::types::{JobStatus, SearchMode, SearchQuery, SearchResponse};
use crate::web::backend::{AdminBackend, JobTelemetrySnapshot, LibraryBackend};
use crate::web::metrics::WebMetrics;

#[derive(Debug, Default, Deserialize)]
pub struct ApiSearchParams {
    pub q: Option<String>,
    pub book: Option<String>,
    pub mode: Option<String>,
    pub k: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub version: &'static str,
    pub books: usize,
    pub active_jobs: usize,
}

/// Shared state for JSON API handlers.
pub struct ApiState<B> {
    pub backend: Arc<B>,
    pub metrics: WebMetrics,
}

impl<B> Clone for ApiState<B> {
    fn clone(&self) -> Self {
        Self {
            backend: self.backend.clone(),
            metrics: self.metrics.clone(),
        }
    }
}

/// Builds the `/api/*` JSON router.
pub fn router<B>(backend: Arc<B>, metrics: WebMetrics) -> Router
where
    B: LibraryBackend + AdminBackend + 'static,
{
    let state = ApiState { backend, metrics };
    Router::new()
        .route("/api/books", get(api_books::<B>))
        .route("/api/search", get(api_search::<B>))
        .route("/api/jobs", get(api_jobs::<B>))
        .route("/api/jobs/{id}", get(api_job_detail::<B>))
        .route("/api/health", get(api_health::<B>))
        .with_state(state)
}

async fn api_books<B: LibraryBackend + AdminBackend>(State(state): State<ApiState<B>>) -> Response {
    state
        .metrics
        .http_requests_total
        .with_label_values(&["/api/books", "200"])
        .inc();
    match state.backend.list_books().await {
        Ok(books) => (StatusCode::OK, Json(books)).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn api_search<B: LibraryBackend + AdminBackend>(
    State(state): State<ApiState<B>>,
    Query(params): Query<ApiSearchParams>,
) -> Response {
    let q = params.q.as_deref().unwrap_or("").trim().to_string();
    let mode = params
        .mode
        .as_deref()
        .and_then(|m| m.parse::<SearchMode>().ok())
        .unwrap_or(SearchMode::Hybrid);

    if q.is_empty() {
        return (
            StatusCode::OK,
            Json(SearchResponse {
                hits: Vec::new(),
                mode_used: mode,
                fallback_reason: None,
                elapsed_ms: 0,
            }),
        )
            .into_response();
    }

    let query = SearchQuery {
        query: q,
        book: params.book.filter(|b| !b.trim().is_empty()),
        mode,
        k: params.k.unwrap_or(8).clamp(1, 20),
    };

    let timer = std::time::Instant::now();
    match state.backend.search(&query).await {
        Ok(resp) => {
            state
                .metrics
                .search_queries_total
                .with_label_values(&[resp.mode_used.as_str()])
                .inc();
            state
                .metrics
                .search_duration_seconds
                .with_label_values(&[resp.mode_used.as_str()])
                .observe(timer.elapsed().as_secs_f64());
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn api_jobs<B: LibraryBackend + AdminBackend>(State(state): State<ApiState<B>>) -> Response {
    match state.backend.list_jobs().await {
        Ok(jobs) => (StatusCode::OK, Json(jobs)).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn api_job_detail<B: LibraryBackend + AdminBackend>(
    State(state): State<ApiState<B>>,
    Path(id): Path<Uuid>,
) -> Response {
    match state.backend.get_job(id).await {
        Ok(Some(job)) => {
            let mut snap = JobTelemetrySnapshot::from_job(job);
            snap.cost = state.backend.job_cost_breakdown(&snap.job).await;
            (StatusCode::OK, Json(snap)).into_response()
        }
        Ok(None) => (StatusCode::NOT_FOUND, "job not found").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn api_health<B: LibraryBackend + AdminBackend>(
    State(state): State<ApiState<B>>,
) -> Response {
    let books = state
        .backend
        .list_books()
        .await
        .map(|b| b.len())
        .unwrap_or(0);
    let jobs = state.backend.list_jobs().await.unwrap_or_default();
    let active_jobs = jobs
        .iter()
        .filter(|j| {
            matches!(
                j.status,
                JobStatus::Running | JobStatus::Paused | JobStatus::Queued
            )
        })
        .count();

    state.metrics.jobs_active.set(active_jobs as i64);

    (
        StatusCode::OK,
        Json(HealthResponse {
            status: "ok",
            version: env!("CARGO_PKG_VERSION"),
            books,
            active_jobs,
        }),
    )
        .into_response()
}
