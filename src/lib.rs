//! Zimtonite: single-binary offline knowledge server for ZIM archives
//! with section-level hybrid search, Web UI, JSON API, and MCP server.

pub mod app;
pub mod chunker;
pub mod config;
pub mod db;
pub mod embed;
pub mod error;
pub mod eval;
pub mod index;
pub mod mcp;
pub mod search;
pub mod types;
pub mod web;
pub mod zim;

pub use config::{Cli, Command, Config};
pub use error::{Result, ZimtoniteError};
