//! Axum HTTP server: unified reader/admin Web UI, `/content/` ZIM server, JSON API, SSE, and `/metrics`.

use crate::config::Config;
use crate::error::{Result, ZimtoniteError};

/// Starts the Zimtonite HTTP server and background job/library services.
pub async fn serve(config: Config) -> Result<()> {
    let _ = config;
    Err(ZimtoniteError::Internal(
        "web::serve not yet implemented".to_string(),
    ))
}
