//! Axum HTTP server: unified reader/admin Web UI, `/content/` ZIM server, JSON API, SSE, and `/metrics`.

pub mod assets;
pub mod backend;
pub mod content;
pub mod layout;
pub mod reader;

use std::sync::Arc;

use axum::Router;
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;

use crate::config::Config;
use crate::error::Result;
use crate::web::backend::{ContentBackend, LibraryBackend, StubBackend};

/// Builds the Axum router from the configured backend services.
pub fn build_router<B>(backend: Arc<B>) -> Router
where
    B: ContentBackend + LibraryBackend + 'static,
{
    Router::new()
        .merge(assets::router())
        .merge(content::router(backend.clone()))
        .merge(reader::router(backend))
        .layer(TraceLayer::new_for_http())
}

/// Starts the Zimtonite HTTP server and background job/library services.
pub async fn serve(config: Config) -> Result<()> {
    config.ensure_dirs()?;
    let backend = Arc::new(StubBackend);
    let app = build_router(backend);
    let listener = TcpListener::bind(config.bind_addr).await?;
    tracing::info!(addr = %config.bind_addr, "listening for HTTP connections");
    axum::serve(listener, app).await?;
    Ok(())
}
