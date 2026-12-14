//! Vector truncation, L2 renormalization, scalar quantization, and HTTP client helpers.

use std::time::Duration;

use reqwest::StatusCode;

use crate::error::{Result, ZimtoniteError};

/// Truncates `vec` to `target_dims` (Matryoshka slicing) and renormalizes to unit L2 norm.
///
/// Renormalization is performed in `f64` *after* truncation so shortened vectors remain
/// unit-length for cosine similarity and int8 quantization.
pub fn truncate_and_l2_normalize(vec: &[f32], target_dims: usize) -> Vec<f32> {
    if target_dims == 0 || vec.is_empty() {
        return Vec::new();
    }

    let slice = &vec[..target_dims.min(vec.len())];
    let norm_sq: f64 = slice
        .iter()
        .map(|&x| {
            let v = f64::from(x);
            v * v
        })
        .sum();
    let norm = norm_sq.sqrt();

    if norm == 0.0 || !norm.is_finite() {
        return vec![0.0_f32; slice.len()];
    }

    slice
        .iter()
        .map(|&x| (f64::from(x) / norm) as f32)
        .collect()
}

/// Quantizes a unit-L2-normalized `f32` embedding vector symmetrically to signed `i8` (`[-127, 127]`).
pub fn quantize_i8(vec: &[f32]) -> Vec<i8> {
    vec.iter()
        .map(|&x| (x.clamp(-1.0, 1.0) * 127.0).round() as i8)
        .collect()
}

pub(crate) fn apply_prefix(prefix: Option<&str>, text: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}{text}"),
        _ => text.to_string(),
    }
}

pub(crate) fn build_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(120))
        .user_agent(concat!("zimtonite/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(Into::into)
}

pub(crate) fn map_reqwest_error(provider_name: &str, err: reqwest::Error) -> ZimtoniteError {
    if err.is_connect() || err.is_timeout() {
        ZimtoniteError::EmbeddingUnavailable(format!(
            "embedding provider '{provider_name}' unreachable: {err}"
        ))
    } else {
        ZimtoniteError::Http(err)
    }
}

pub(crate) fn map_http_status_error(
    provider_name: &str,
    status: StatusCode,
    body: &str,
) -> ZimtoniteError {
    let snippet: String = body.trim().chars().take(256).collect();
    let msg = if snippet.is_empty() {
        format!("embedding provider '{provider_name}' returned HTTP {status}")
    } else {
        format!("embedding provider '{provider_name}' returned HTTP {status}: {snippet}")
    };

    if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
        ZimtoniteError::EmbeddingUnavailable(msg)
    } else {
        ZimtoniteError::Embedding(msg)
    }
}
