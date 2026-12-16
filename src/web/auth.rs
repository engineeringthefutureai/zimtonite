//! Admin authentication, Argon2 password hashing, session cookies, and CSRF protection.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use argon2::{
    password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString},
    Algorithm, Argon2, Params, Version,
};
use axum::http::{header, HeaderMap, HeaderValue};
use tokio::sync::RwLock;

use crate::config::Config;
use crate::error::{Result, ZimtoniteError};
use crate::web::backend::AdminBackend;

pub const SESSION_COOKIE_NAME: &str = "zimtonite_session";
const SESSION_TTL: Duration = Duration::from_secs(12 * 60 * 60);
const TOKEN_HASH_SALT: &[u8] = b"zimtonite-mcp-token-v1";

/// Active authenticated admin session stored in memory.
#[derive(Debug, Clone)]
pub struct SessionInfo {
    /// Per-session CSRF synchronizer token validated on state-changing POST requests.
    pub csrf_token: String,
    /// Expiration timestamp.
    pub expires_at: Instant,
}

/// In-memory session store backing `HttpOnly; SameSite=Lax` admin cookies.
#[derive(Debug, Default)]
pub struct SessionStore {
    sessions: RwLock<HashMap<String, SessionInfo>>,
}

impl SessionStore {
    /// Creates a new authenticated session and returns `(session_id, csrf_token)`.
    pub async fn create_session(&self) -> (String, String) {
        let session_id = random_hex(32);
        let csrf_token = random_hex(24);
        let info = SessionInfo {
            csrf_token: csrf_token.clone(),
            expires_at: Instant::now() + SESSION_TTL,
        };
        let mut guard = self.sessions.write().await;
        guard.retain(|_, v| v.expires_at > Instant::now());
        guard.insert(session_id.clone(), info);
        (session_id, csrf_token)
    }

    /// Validates a session cookie from HTTP headers and returns its [`SessionInfo`].
    pub async fn get_from_headers(&self, headers: &HeaderMap) -> Option<SessionInfo> {
        let session_id = extract_cookie(headers, SESSION_COOKIE_NAME)?;
        let guard = self.sessions.read().await;
        let info = guard.get(&session_id)?;
        if info.expires_at > Instant::now() {
            Some(info.clone())
        } else {
            None
        }
    }

    /// Destroys the session named in the request cookie header.
    pub async fn remove_from_headers(&self, headers: &HeaderMap) {
        if let Some(session_id) = extract_cookie(headers, SESSION_COOKIE_NAME) {
            self.sessions.write().await.remove(&session_id);
        }
    }
}

/// Builds a `Set-Cookie` header value for an admin session (`HttpOnly; SameSite=Lax; Path=/`).
pub fn build_session_cookie(session_id: &str) -> Result<HeaderValue> {
    let raw = format!(
        "{SESSION_COOKIE_NAME}={session_id}; HttpOnly; SameSite=Lax; Path=/; Max-Age={}",
        SESSION_TTL.as_secs()
    );
    HeaderValue::from_str(&raw)
        .map_err(|err| ZimtoniteError::Internal(format!("invalid cookie header: {err}")))
}

/// Builds an expired `Set-Cookie` header value to clear the admin session cookie.
pub fn clear_session_cookie() -> HeaderValue {
    HeaderValue::from_static("zimtonite_session=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0")
}

/// Hashes an admin password using Argon2id with a 16-byte random salt.
pub fn hash_password(password: &str) -> Result<String> {
    if password.len() < 8 {
        return Err(ZimtoniteError::Validation(
            "password must be at least 8 characters".to_string(),
        ));
    }
    let mut salt_bytes = [0u8; 16];
    rand::fill(&mut salt_bytes);
    let salt = SaltString::encode_b64(&salt_bytes)
        .map_err(|err| ZimtoniteError::Auth(format!("salt encoding failed: {err}")))?;
    let hash = Argon2::default()
        .hash_password(password.as_bytes(), &salt)
        .map_err(|err| ZimtoniteError::Auth(format!("password hashing failed: {err}")))?;
    Ok(hash.to_string())
}

/// Verifies a candidate password against an Argon2 PHC string.
pub fn verify_password(password: &str, phc_hash: &str) -> bool {
    let Ok(parsed) = PasswordHash::new(phc_hash) else {
        return false;
    };
    Argon2::default()
        .verify_password(password.as_bytes(), &parsed)
        .is_ok()
}

/// Generates a new random MCP bearer token (`zt_<32 hex chars>`) and returns `(plaintext, prefix, hash)`.
pub fn generate_mcp_token() -> Result<(String, String, String)> {
    let secret = random_hex(24);
    let token = format!("zt_{secret}");
    let prefix: String = token.chars().take(11).collect();
    let hash = hash_mcp_token(&token)?;
    Ok((token, prefix, hash))
}

/// Computes a deterministic keyed digest for high-entropy MCP bearer tokens for DB lookup.
pub fn hash_mcp_token(token: &str) -> Result<String> {
    let params = Params::new(64, 1, 1, Some(32))
        .map_err(|err| ZimtoniteError::Auth(format!("invalid kdf params: {err}")))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    let mut out = [0u8; 32];
    argon2
        .hash_password_into(token.as_bytes(), TOKEN_HASH_SALT, &mut out)
        .map_err(|err| ZimtoniteError::Auth(format!("token hash failed: {err}")))?;
    Ok(hex_encode(&out))
}

/// Reports whether an admin password is configured, from startup config or SQLite.
///
/// Sources, in precedence order:
/// 1. `--admin-password-hash` / `ZIMTONITE_ADMIN_PASSWORD_HASH`
/// 2. `ZIMTONITE_ADMIN_PASSWORD`
/// 3. SQLite `admin_password_hash` via [`AdminBackend::get_admin_password_hash`]
///
/// This runs on every admin and reader-gate request, so it must stay cheap: it
/// never hashes the plaintext password (Argon2 per request would let anonymous
/// clients exhaust CPU and memory).
pub async fn admin_password_is_set<B: AdminBackend>(config: &Config, backend: &B) -> Result<bool> {
    if config
        .admin_password_hash
        .as_deref()
        .is_some_and(|hash| !hash.trim().is_empty())
    {
        return Ok(true);
    }
    if config
        .admin_password
        .as_deref()
        .is_some_and(|pass| !pass.is_empty())
    {
        return Ok(true);
    }
    Ok(backend.get_admin_password_hash().await?.is_some())
}

/// Constant-time comparison helper for CSRF tokens.
pub fn verify_csrf_token(
    session: &SessionInfo,
    submitted: Option<&str>,
    headers: &HeaderMap,
) -> bool {
    let candidate = submitted
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            headers
                .get("x-csrf-token")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });

    let Some(candidate) = candidate else {
        return false;
    };

    constant_time_eq(session.csrf_token.as_bytes(), candidate.as_bytes())
}

/// Compares byte strings without short-circuiting on the first mismatch.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_cookie(headers: &HeaderMap, name: &str) -> Option<String> {
    for val in headers.get_all(header::COOKIE) {
        let Ok(raw) = val.to_str() else {
            continue;
        };
        for pair in raw.split(';') {
            let Some((k, v)) = pair.trim().split_once('=') else {
                continue;
            };
            if k.trim() == name {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

fn random_hex(num_bytes: usize) -> String {
    let mut bytes = vec![0u8; num_bytes];
    rand::fill(bytes.as_mut_slice());
    hex_encode(&bytes)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Checks whether a request holds a valid authenticated admin session, or if setup is required.
#[derive(Debug, Clone)]
pub enum AdminAuthState {
    SetupRequired,
    Unauthenticated,
    Authenticated(SessionInfo),
}

pub async fn check_admin_auth<B: AdminBackend>(
    config: &Config,
    backend: &B,
    sessions: &Arc<SessionStore>,
    headers: &HeaderMap,
) -> Result<AdminAuthState> {
    if !admin_password_is_set(config, backend).await? {
        return Ok(AdminAuthState::SetupRequired);
    }
    match sessions.get_from_headers(headers).await {
        Some(info) => Ok(AdminAuthState::Authenticated(info)),
        None => Ok(AdminAuthState::Unauthenticated),
    }
}
