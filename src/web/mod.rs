//! Axum HTTP server: unified reader/admin Web UI, `/content/` ZIM server, JSON API, SSE, and `/metrics`.

pub mod admin;
pub mod api;
pub mod assets;
pub mod auth;
pub mod backend;
pub mod content;
pub mod layout;
pub mod metrics;
pub mod reader;

use std::sync::Arc;

use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Redirect, Response},
    Router,
};
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;

use crate::app::AppRuntime;
use crate::config::Config;
use crate::error::Result;
use crate::mcp::{self, McpBackend};
use crate::web::auth::{resolve_admin_password_hash, SessionStore};
use crate::web::backend::{AdminBackend, ContentBackend, LibraryBackend};
use crate::web::metrics::WebMetrics;

struct ReaderAuthGate<B> {
    config: Config,
    backend: Arc<B>,
    sessions: Arc<SessionStore>,
}

impl<B> Clone for ReaderAuthGate<B> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            backend: self.backend.clone(),
            sessions: self.sessions.clone(),
        }
    }
}

async fn enforce_reader_auth<B: AdminBackend>(
    State(gate): State<ReaderAuthGate<B>>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path();
    let bypass = path.starts_with("/static/")
        || assets::ROOT_ICON_PATHS.contains(&path)
        || path.starts_with("/admin")
        || path == "/api/health"
        || path == "/metrics"
        || path.starts_with("/mcp");

    if bypass {
        return next.run(req).await;
    }

    let require_auth = gate.backend.reader_require_auth().await.unwrap_or(false);
    if !require_auth {
        return next.run(req).await;
    }

    if gate
        .sessions
        .get_from_headers(req.headers())
        .await
        .is_some()
    {
        return next.run(req).await;
    }

    if path.starts_with("/api/") {
        return (StatusCode::UNAUTHORIZED, "authentication required").into_response();
    }

    let has_pw = resolve_admin_password_hash(&gate.config, gate.backend.as_ref())
        .await
        .ok()
        .flatten()
        .is_some();

    if has_pw {
        Redirect::to("/admin/login").into_response()
    } else {
        Redirect::to("/admin/setup").into_response()
    }
}

/// Builds the full Axum router with Web UI, `/content/`, `/api/*`, `/admin/*`, and `/metrics`.
pub fn build_app_router<B>(config: Config, backend: Arc<B>) -> Router
where
    B: ContentBackend + LibraryBackend + AdminBackend + 'static,
{
    let sessions = Arc::new(SessionStore::default());
    let metrics = WebMetrics::new();
    let gate = ReaderAuthGate {
        config: config.clone(),
        backend: backend.clone(),
        sessions: sessions.clone(),
    };

    Router::new()
        .merge(assets::router())
        .merge(content::router(backend.clone()))
        .merge(reader::router(backend.clone()))
        .merge(api::router(
            backend.clone(),
            metrics.clone(),
            config.clone(),
            sessions.clone(),
        ))
        .merge(metrics::router(backend.clone(), metrics.clone()))
        .merge(admin::router(config, backend, sessions, metrics))
        .layer(middleware::from_fn_with_state(
            gate,
            enforce_reader_auth::<B>,
        ))
        .layer(TraceLayer::new_for_http())
}

/// Builds the full Axum router including `/mcp` Streamable HTTP.
pub fn build_full_router<B>(config: Config, backend: Arc<B>) -> Router
where
    B: ContentBackend + LibraryBackend + AdminBackend + McpBackend + 'static,
{
    build_app_router(config, backend.clone()).merge(mcp::http_router(backend))
}

/// Starts the Zimtonite HTTP server and background job/library services.
pub async fn serve(config: Config) -> Result<()> {
    let runtime = AppRuntime::open(config.clone())?;
    runtime.start_background_services().await?;
    let app = build_full_router(config.clone(), runtime);
    let listener = TcpListener::bind(config.bind_addr).await?;
    tracing::info!(addr = %config.bind_addr, "listening for HTTP connections");
    axum::serve(listener, app).await?;
    Ok(())
}
