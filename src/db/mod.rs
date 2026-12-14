//! SQLite catalog, durable job state/checkpoints, provider configs, settings, and auth tokens.

use std::path::Path;

use crate::error::{Result, ZimtoniteError};

/// Embedded SQLite persistence handle for Zimtonite state.
#[derive(Debug)]
pub struct Database {
    _private: (),
}

impl Database {
    /// Opens (or initializes and migrates) the SQLite database at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let _ = path;
        Err(ZimtoniteError::Index(
            "Database::open not yet implemented".to_string(),
        ))
    }
}
