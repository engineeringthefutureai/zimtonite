//! Unified error types for Zimtonite.

use http::StatusCode;
use thiserror::Error;

/// Crate-wide result alias using [`ZimtoniteError`].
pub type Result<T> = std::result::Result<T, ZimtoniteError>;

/// Unified error type across all Zimtonite subsystems.
#[derive(Debug, Error)]
pub enum ZimtoniteError {
    /// ZIM archive parsing, decompression, or entry lookup failure.
    #[error("ZIM error: {0}")]
    Zim(String),

    /// Deterministic HTML chunking or re-extraction failure.
    #[error("chunker error: {0}")]
    Chunker(String),

    /// SQLite database or migration error.
    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    /// External embedding provider returned an error or invalid response.
    #[error("embedding provider error: {0}")]
    Embedding(String),

    /// External embedding provider is unreachable or timed out (triggers keyword fallback in search).
    #[error("embedding provider unavailable: {0}")]
    EmbeddingUnavailable(String),

    /// HTTP client transport error.
    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),

    /// Index build, manifest, or vector store error.
    #[error("index error: {0}")]
    Index(String),

    /// Tantivy full-text index error.
    #[error("tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),

    /// Index manifest mismatch (e.g., query model/provider differs from indexed model).
    #[error("index manifest mismatch: {0}")]
    ManifestMismatch(String),

    /// Search execution or fusion error.
    #[error("search error: {0}")]
    Search(String),

    /// Authentication or session verification failure.
    #[error("authentication failed: {0}")]
    Auth(String),

    /// Authorization / CSRF / permission error.
    #[error("forbidden: {0}")]
    Forbidden(String),

    /// Startup or runtime configuration error.
    #[error("configuration error: {0}")]
    Config(String),

    /// TOML configuration parsing error.
    #[error("TOML parse error: {0}")]
    Toml(#[from] toml::de::Error),

    /// Filesystem or OS I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Input validation or schema error.
    #[error("validation error: {0}")]
    Validation(String),

    /// Requested resource (book, entry, chunk, job, provider) was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// State conflict (e.g., job already running, duplicate slug).
    #[error("conflict: {0}")]
    Conflict(String),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Internal unexpected invariant error.
    #[error("internal error: {0}")]
    Internal(String),
}

impl ZimtoniteError {
    /// Returns `true` if this error indicates an external embedding server outage
    /// where search should gracefully degrade to keyword-only mode.
    pub fn is_embedding_unavailable(&self) -> bool {
        matches!(self, Self::EmbeddingUnavailable(_))
            || matches!(self, Self::Http(err) if err.is_connect() || err.is_timeout())
    }

    /// Returns `true` if the error is likely transient and eligible for retry with backoff.
    pub fn is_transient(&self) -> bool {
        match self {
            Self::EmbeddingUnavailable(_) => true,
            Self::Http(err) => err.is_connect() || err.is_timeout() || err.is_request(),
            Self::Io(err) => matches!(
                err.kind(),
                std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted
                    | std::io::ErrorKind::WouldBlock
            ),
            _ => false,
        }
    }

    /// Returns `true` if the error indicates an HTTP 400 / API context-length overflow.
    pub fn is_context_length_error(&self) -> bool {
        let Self::Embedding(msg) = self else {
            return false;
        };
        let lower = msg.to_ascii_lowercase();
        [
            "maximum context length",
            "context length",
            "too many tokens",
            "exceeds the limit",
            "token limit",
            "input length",
        ]
        .iter()
        .any(|needle| lower.contains(needle))
    }

    /// Attempts to extract `(limit_tokens, actual_tokens)` from a context-length error message.
    pub fn context_length_bounds(&self) -> Option<(usize, usize)> {
        let Self::Embedding(msg) = self else {
            return None;
        };
        parse_context_length_bounds(msg)
    }

    /// Maps the error to an appropriate HTTP status code for API and Web responses.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Validation(_) | Self::Config(_) | Self::Toml(_) | Self::Json(_) => {
                StatusCode::BAD_REQUEST
            }
            Self::Auth(_) => StatusCode::UNAUTHORIZED,
            Self::Forbidden(_) => StatusCode::FORBIDDEN,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) | Self::ManifestMismatch(_) => StatusCode::CONFLICT,
            Self::EmbeddingUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Http(err) if err.is_timeout() => StatusCode::GATEWAY_TIMEOUT,
            Self::Http(_) | Self::Embedding(_) => StatusCode::BAD_GATEWAY,
            Self::Zim(_)
            | Self::Chunker(_)
            | Self::Database(_)
            | Self::Index(_)
            | Self::Tantivy(_)
            | Self::Search(_)
            | Self::Io(_)
            | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// Parses `(limit_tokens, actual_tokens)` from OpenAI / vLLM / llama.cpp context-limit errors.
pub fn parse_context_length_bounds(msg: &str) -> Option<(usize, usize)> {
    let lower = msg.to_ascii_lowercase();
    let limit = [
        "maximum context length is",
        "maximum context length:",
        "context length is",
        "context length of",
        "context window is",
        "token limit is",
        "max_model_len=",
    ]
    .iter()
    .find_map(|prefix| extract_first_usize_after(&lower, prefix))?;

    let actual = [
        "contains at least",
        "prompt contains",
        "requested",
        "resulted in",
        "input has",
        "passed",
    ]
    .iter()
    .find_map(|prefix| extract_first_usize_after(&lower, prefix))?;

    (actual > limit).then_some((limit, actual))
}

fn extract_first_usize_after(lower: &str, needle: &str) -> Option<usize> {
    let start = lower.find(needle)? + needle.len();
    let tail = &lower[start..];
    let window = &tail[..tail.len().min(32)];
    let digit_start = window.find(|c: char| c.is_ascii_digit())?;
    let digits: String = window[digit_start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<usize>().ok()
    }
}
