//! Model Context Protocol (MCP) server over Streamable HTTP (`/mcp`) and stdio (`rmcp`).

use crate::config::Config;
use crate::error::{Result, ZimtoniteError};

/// Runs the MCP server over stdio for desktop MCP clients.
pub async fn serve_stdio(config: Config) -> Result<()> {
    let _ = config;
    Err(ZimtoniteError::Internal(
        "mcp::serve_stdio not yet implemented".to_string(),
    ))
}
