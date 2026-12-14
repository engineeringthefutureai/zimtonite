//! 220-question section-level search benchmark runner (`zimtonite eval`).

use crate::config::{Config, EvalArgs};
use crate::error::{Result, ZimtoniteError};
use crate::types::EvalReport;

/// Executes the section-level evaluation suite and produces an [`EvalReport`].
pub async fn run_eval(config: &Config, args: &EvalArgs) -> Result<EvalReport> {
    let _ = (config, args);
    Err(ZimtoniteError::Search(
        "eval::run_eval not yet implemented".to_string(),
    ))
}
