//! `/content/{book}/{*path}` and `/random/{book}` ZIM serving with strict CSP,
//! HTTP Range requests, immutable caching, and `.zim-hdr` injection.

use std::sync::Arc;

use axum::{
    body::Body,
    extract::{Path, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Redirect, Response},
    routing::get,
    Router,
};
use bytes::Bytes;
use maud::html;

use crate::error::ZimtoniteError;
use crate::types::BookRecord;
use crate::web::backend::ContentBackend;

const CONTENT_CACHE_CONTROL: &str = "public, max-age=31536000, immutable";

/// Builds the `/content/*` and `/random/*` router backed by `B`.
pub fn router<B>(backend: Arc<B>) -> Router
where
    B: ContentBackend + 'static,
{
    Router::new()
        .route("/content/{book}", get(content_book_root))
        .route("/content/{book}/", get(content_book_index::<B>))
        .route("/content/{book}/{*path}", get(content_entry::<B>))
        .route("/random/{book}", get(random_article::<B>))
        .with_state(backend)
}

async fn content_book_root(Path(book): Path<String>) -> Response {
    let encoded = urlencoding::encode(&book);
    Redirect::temporary(&format!("/content/{encoded}/")).into_response()
}

/// Builds a `/content/{book}/{path}` URL from a raw (decoded) ZIM path.
///
/// Each segment is percent-encoded, so ZIM paths containing `?`, `#`, `%` or
/// spaces round-trip through the browser back to the same entry. Slashes are
/// kept as segment separators.
fn content_location(book: &str, zim_path: &str) -> String {
    let encoded_book = urlencoding::encode(book);
    let encoded_path = zim_path
        .trim_start_matches('/')
        .split('/')
        .map(urlencoding::encode)
        .collect::<Vec<_>>()
        .join("/");
    format!("/content/{encoded_book}/{encoded_path}")
}

async fn content_book_index<B: ContentBackend>(
    State(backend): State<Arc<B>>,
    Path(book): Path<String>,
) -> Response {
    match backend.get_book(&book).await {
        Ok(Some(_)) => {}
        Ok(None) => return error_response(ZimtoniteError::NotFound(format!("book '{book}'"))),
        Err(err) => return error_response(err),
    }

    match backend.main_page_url(&book).await {
        Ok(Some(main_path)) => {
            Redirect::temporary(&content_location(&book, &main_path)).into_response()
        }
        Ok(None) => error_response(ZimtoniteError::NotFound(format!(
            "main page for book '{book}'"
        ))),
        Err(err) => error_response(err),
    }
}

async fn random_article<B: ContentBackend>(
    State(backend): State<Arc<B>>,
    Path(book): Path<String>,
) -> Response {
    match backend.random_article_url(&book).await {
        Ok(Some(path)) => Redirect::temporary(&content_location(&book, &path)).into_response(),
        Ok(None) => error_response(ZimtoniteError::NotFound(format!(
            "random article for book '{book}'"
        ))),
        Err(err) => error_response(err),
    }
}

async fn content_entry<B: ContentBackend>(
    State(backend): State<Arc<B>>,
    headers: HeaderMap,
    Path((book, path)): Path<(String, String)>,
) -> Response {
    let book_record = match backend.get_book(&book).await {
        Ok(Some(record)) => record,
        Ok(None) => return error_response(ZimtoniteError::NotFound(format!("book '{book}'"))),
        Err(err) => return error_response(err),
    };

    let resolved = match backend.get_entry(&book, &path).await {
        Ok(Some(entry)) => entry,
        Ok(None) => {
            return error_response(ZimtoniteError::NotFound(format!(
                "entry '{path}' in book '{book}'"
            )))
        }
        Err(err) => return error_response(err),
    };

    if let Some(target) = resolved.redirect_url {
        return Redirect::temporary(&content_location(&book, &target)).into_response();
    }

    let mime = resolved.entry.mime_type.as_str();
    let is_html = mime
        .split(';')
        .next()
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("text/html"));

    if is_html {
        let html_str = String::from_utf8_lossy(&resolved.entry.data);
        let injected = inject_zim_header(&html_str, &book_record);
        let mut resp = Response::new(Body::from(injected));
        *resp.status_mut() = StatusCode::OK;
        apply_content_headers(resp.headers_mut(), mime, book_record.allow_scripts);
        return resp;
    }

    serve_bytes_with_range(
        &headers,
        resolved.entry.data,
        mime,
        book_record.allow_scripts,
    )
}

fn serve_bytes_with_range(
    req_headers: &HeaderMap,
    data: Bytes,
    mime_type: &str,
    allow_scripts: bool,
) -> Response {
    let total_len = data.len();

    if let Some(range_header) = req_headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        match parse_byte_range(range_header, total_len) {
            Some((start, end)) => {
                let slice = data.slice(start..=end);
                let content_range = format!("bytes {start}-{end}/{total_len}");
                let mut resp = Response::new(Body::from(slice));
                *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
                apply_content_headers(resp.headers_mut(), mime_type, allow_scripts);
                if let Ok(val) = HeaderValue::from_str(&content_range) {
                    resp.headers_mut().insert(header::CONTENT_RANGE, val);
                }
                if let Ok(val) = HeaderValue::from_str(&(end - start + 1).to_string()) {
                    resp.headers_mut().insert(header::CONTENT_LENGTH, val);
                }
                return resp;
            }
            None => {
                let mut resp = Response::new(Body::from("Requested Range Not Satisfiable"));
                *resp.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
                if let Ok(val) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                    resp.headers_mut().insert(header::CONTENT_RANGE, val);
                }
                return resp;
            }
        }
    }

    let mut resp = Response::new(Body::from(data));
    *resp.status_mut() = StatusCode::OK;
    apply_content_headers(resp.headers_mut(), mime_type, allow_scripts);
    if let Ok(val) = HeaderValue::from_str(&total_len.to_string()) {
        resp.headers_mut().insert(header::CONTENT_LENGTH, val);
    }
    resp
}

fn apply_content_headers(headers: &mut HeaderMap, mime_type: &str, allow_scripts: bool) {
    if let Ok(ct) = HeaderValue::from_str(mime_type) {
        headers.insert(header::CONTENT_TYPE, ct);
    }
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(CONTENT_CACHE_CONTROL),
    );
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(content_csp(allow_scripts)),
    );
    if is_font_mime(mime_type) {
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_ORIGIN,
            HeaderValue::from_static("*"),
        );
    }
}

/// Returns the Content-Security-Policy header value for `/content/{book}/*`.
///
/// Scripts are blocked (`script-src 'none'`) unless `allow_scripts` is explicitly enabled.
/// When scripts are allowed, the response is also placed in a CSP `sandbox` *without*
/// `allow-same-origin`: ZIM scripts then run in an opaque origin, so they cannot read
/// same-origin admin pages (and their CSRF tokens) or ride the session cookie, since
/// `/content/*` shares an origin with `/admin/*`.
pub fn content_csp(allow_scripts: bool) -> &'static str {
    if allow_scripts {
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; media-src 'self' blob:; object-src 'none'; frame-ancestors 'self'; base-uri 'self'; form-action 'self'; sandbox allow-scripts allow-forms allow-popups allow-popups-to-escape-sandbox allow-modals allow-downloads"
    } else {
        "default-src 'self'; script-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; media-src 'self' blob:; object-src 'none'; frame-ancestors 'self'; base-uri 'self'; form-action 'self'"
    }
}

/// Fonts are fetched in CORS mode, and a sandboxed (opaque-origin) article page is
/// cross-origin to this server, so font responses must allow any origin. Fonts carry
/// no credentials-dependent data, so `*` is safe here.
fn is_font_mime(mime_type: &str) -> bool {
    let base = mime_type.split(';').next().unwrap_or("").trim();
    base.starts_with("font/")
        || base.eq_ignore_ascii_case("application/font-woff")
        || base.eq_ignore_ascii_case("application/font-woff2")
        || base.eq_ignore_ascii_case("application/x-font-woff")
        || base.eq_ignore_ascii_case("application/x-font-ttf")
        || base.eq_ignore_ascii_case("application/x-font-otf")
        || base.eq_ignore_ascii_case("application/vnd.ms-fontobject")
}

/// Parses a single HTTP `Range: bytes=...` specification into inclusive `(start, end)` offsets.
pub fn parse_byte_range(header_val: &str, total_len: usize) -> Option<(usize, usize)> {
    if total_len == 0 {
        return None;
    }
    let spec = header_val.trim().strip_prefix("bytes=")?;
    if spec.contains(',') {
        return None;
    }
    let (start_str, end_str) = spec.split_once('-')?;
    let start_str = start_str.trim();
    let end_str = end_str.trim();

    if start_str.is_empty() {
        let suffix_len: usize = end_str.parse().ok()?;
        if suffix_len == 0 {
            return None;
        }
        let start = total_len.saturating_sub(suffix_len);
        Some((start, total_len - 1))
    } else if end_str.is_empty() {
        let start: usize = start_str.parse().ok()?;
        if start >= total_len {
            return None;
        }
        Some((start, total_len - 1))
    } else {
        let start: usize = start_str.parse().ok()?;
        let end: usize = end_str.parse().ok()?;
        if start > end || start >= total_len {
            return None;
        }
        Some((start, end.min(total_len - 1)))
    }
}

/// Injects the defensively scoped `.zim-hdr` search bar into ZIM article HTML without
/// rewriting internal `#anchor` links or wrapping the document in an iframe.
pub fn inject_zim_header(raw_html: &str, book: &BookRecord) -> String {
    let hdr_link = r#"<link rel="stylesheet" href="/static/css/zim-hdr.css">"#;
    let hdr_bar = render_zim_header_bar(book);

    let mut html_out = raw_html.to_string();

    if let Some(head_close_idx) = find_ascii_ci(&html_out, "</head>") {
        html_out.insert_str(head_close_idx, hdr_link);
    } else if let Some(head_open_idx) = find_tag_end_ci(&html_out, "<head") {
        html_out.insert_str(head_open_idx, hdr_link);
    } else {
        html_out.insert_str(0, hdr_link);
    }

    if let Some(body_end_idx) = find_tag_end_ci(&html_out, "<body") {
        html_out.insert_str(body_end_idx, &hdr_bar);
    } else if let Some(body_close_idx) = find_ascii_ci(&html_out, "</body>") {
        html_out.insert_str(body_close_idx, &hdr_bar);
    } else {
        html_out.push_str(&hdr_bar);
    }

    html_out
}

fn render_zim_header_bar(book: &BookRecord) -> String {
    let encoded_slug = urlencoding::encode(&book.slug);
    let book_href = format!("/content/{encoded_slug}/");
    let random_href = format!("/random/{encoded_slug}");

    html! {
        header class="zim-hdr" role="banner" {
            div class="zim-hdr-inner" {
                div class="zim-hdr-left" {
                    a href="/" class="zim-hdr-brand" {
                        svg class="zim-hdr-logo" viewBox="0 0 24 24" fill="none" aria-hidden="true" {
                            polygon points="12,2 20,7 18,19 12,22 6,19 4,7" stroke="currentColor" stroke-width="1.5" fill="currentColor" fill-opacity="0.12" {}
                            polyline points="12,2 12,22" stroke="currentColor" stroke-width="1.2" {}
                            polyline points="4,7 12,11 20,7" stroke="currentColor" stroke-width="1.2" {}
                            polyline points="6,19 12,11 18,19" stroke="currentColor" stroke-width="1.2" {}
                        }
                        span class="zim-hdr-wordmark" { "Zimtonite" }
                    }
                    span class="zim-hdr-sep" aria-hidden="true" { "/" }
                    a href=(book_href) class="zim-hdr-book" { (&book.title) }
                }
                form class="zim-hdr-search" action="/search" method="get" {
                    input type="hidden" name="book" value=(&book.slug);
                    div class="zim-hdr-search-box" {
                        svg class="zim-hdr-search-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true" {
                            circle cx="11" cy="11" r="7" {}
                            line x1="20" y1="20" x2="16.2" y2="16.2" {}
                        }
                        input class="zim-hdr-input" type="search" name="q" placeholder="Search this archive or library…" aria-label="Search";
                    }
                }
                nav class="zim-hdr-actions" aria-label="Archive navigation" {
                    a href=(random_href) class="zim-hdr-link" { "Random" }
                    a href="/" class="zim-hdr-link" { "Library" }
                    a href="/admin/library" class="zim-hdr-link" { "Admin" }
                }
            }
        }
    }
    .into_string()
}

fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let needle_bytes = needle.as_bytes();
    let hay_bytes = haystack.as_bytes();
    if needle_bytes.is_empty() || hay_bytes.len() < needle_bytes.len() {
        return None;
    }
    hay_bytes
        .windows(needle_bytes.len())
        .position(|w| w.eq_ignore_ascii_case(needle_bytes))
}

fn find_tag_end_ci(haystack: &str, open_prefix: &str) -> Option<usize> {
    let start = find_ascii_ci(haystack, open_prefix)?;
    let rest = &haystack[start..];
    let after = rest.as_bytes().get(open_prefix.len())?;
    if !matches!(after, b'>' | b' ' | b'\t' | b'\r' | b'\n') {
        return None;
    }
    let rel_end = rest.find('>')?;
    Some(start + rel_end + 1)
}

fn error_response(err: ZimtoniteError) -> Response {
    (err.status_code(), err.to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IndexStatus;
    use crate::web::backend::ContentEntry;
    use crate::zim::ZimEntry;
    use async_trait::async_trait;
    use chrono::Utc;
    use std::collections::HashMap;

    struct MockContentBackend {
        books: HashMap<String, BookRecord>,
        entries: HashMap<(String, String), ContentEntry>,
    }

    impl MockContentBackend {
        fn sample(allow_scripts: bool) -> Self {
            let now = Utc::now();
            let book = BookRecord {
                id: 1,
                slug: "wiki".to_string(),
                filename: "wiki.zim".to_string(),
                title: "Wikipedia".to_string(),
                language: "eng".to_string(),
                description: "Test wiki".to_string(),
                snapshot_date: "2026-11".to_string(),
                article_count: 100,
                size_bytes: 1024,
                uuid: "uuid-1".to_string(),
                index_status: IndexStatus::Semantic,
                allow_scripts,
                chunker_version: Some(1),
                provider_id: None,
                created_at: now,
                updated_at: now,
            };

            let mut books = HashMap::new();
            books.insert("wiki".to_string(), book);

            let mut entries = HashMap::new();
            entries.insert(
                ("wiki".to_string(), "A/Airship".to_string()),
                ContentEntry {
                    entry: ZimEntry {
                        entry_idx: 1,
                        url: "A/Airship".to_string(),
                        title: "Airship".to_string(),
                        mime_type: "text/html; charset=utf-8".to_string(),
                        namespace: b'C',
                        redirect_target: None,
                        data: Bytes::from_static(
                            b"<!DOCTYPE html><html><head><title>Airship</title></head><body class=\"mw-body\"><h1 id=\"top\">Airship</h1><a href=\"#history\">History</a></body></html>",
                        ),
                    },
                    redirect_url: None,
                },
            );
            entries.insert(
                ("wiki".to_string(), "M/video.mp4".to_string()),
                ContentEntry {
                    entry: ZimEntry {
                        entry_idx: 2,
                        url: "M/video.mp4".to_string(),
                        title: "video.mp4".to_string(),
                        mime_type: "video/mp4".to_string(),
                        namespace: b'C',
                        redirect_target: None,
                        data: Bytes::from_static(b"0123456789ABCDEF"),
                    },
                    redirect_url: None,
                },
            );
            entries.insert(
                ("wiki".to_string(), "A/Dirigible".to_string()),
                ContentEntry {
                    entry: ZimEntry {
                        entry_idx: 3,
                        url: "A/Dirigible".to_string(),
                        title: "Dirigible".to_string(),
                        mime_type: "text/html".to_string(),
                        namespace: b'C',
                        redirect_target: Some(1),
                        data: Bytes::new(),
                    },
                    redirect_url: Some("A/Airship".to_string()),
                },
            );

            entries.insert(
                ("wiki".to_string(), "A/Odd".to_string()),
                ContentEntry {
                    entry: ZimEntry {
                        entry_idx: 4,
                        url: "A/Odd".to_string(),
                        title: "Odd".to_string(),
                        mime_type: "text/html".to_string(),
                        namespace: b'C',
                        redirect_target: Some(5),
                        data: Bytes::new(),
                    },
                    redirect_url: Some("A/What's On? 100%#1".to_string()),
                },
            );

            Self { books, entries }
        }
    }

    #[async_trait]
    impl ContentBackend for MockContentBackend {
        async fn get_book(&self, slug: &str) -> crate::error::Result<Option<BookRecord>> {
            Ok(self.books.get(slug).cloned())
        }

        async fn main_page_url(&self, slug: &str) -> crate::error::Result<Option<String>> {
            Ok(self
                .books
                .contains_key(slug)
                .then(|| "A/Airship".to_string()))
        }

        async fn random_article_url(&self, slug: &str) -> crate::error::Result<Option<String>> {
            Ok(self
                .books
                .contains_key(slug)
                .then(|| "A/Airship".to_string()))
        }

        async fn get_entry(
            &self,
            slug: &str,
            path: &str,
        ) -> crate::error::Result<Option<ContentEntry>> {
            Ok(self
                .entries
                .get(&(slug.to_string(), path.to_string()))
                .cloned())
        }
    }

    use http::Request;
    use tower::ServiceExt;

    #[tokio::test]
    async fn enforces_strict_csp_and_injects_header_preserving_anchors() {
        let app = router(Arc::new(MockContentBackend::sample(false)));
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/content/wiki/A/Airship")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");

        assert_eq!(res.status(), StatusCode::OK);
        let csp = res
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .expect("csp")
            .to_str()
            .expect("str");
        assert!(csp.contains("script-src 'none'"));
        assert_eq!(
            res.headers().get(header::CACHE_CONTROL).unwrap(),
            CONTENT_CACHE_CONTROL
        );

        let body = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .expect("body");
        let html = std::str::from_utf8(&body).expect("utf8");
        assert!(html.contains(r#"<link rel="stylesheet" href="/static/css/zim-hdr.css">"#));
        assert!(html.contains(r#"class="zim-hdr""#));
        assert!(html.contains(r##"<a href="#history">History</a>"##));
    }

    #[tokio::test]
    async fn allows_scripts_when_book_allow_scripts_is_true() {
        let app = router(Arc::new(MockContentBackend::sample(true)));
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/content/wiki/A/Airship")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");

        let csp = res
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .expect("csp")
            .to_str()
            .expect("str");
        assert!(csp.contains("script-src 'self' 'unsafe-inline'"));
        assert!(!csp.contains("script-src 'none'"));
        // Scripted ZIM pages must run in an opaque origin so they cannot reach /admin.
        assert!(csp.contains("sandbox allow-scripts"));
        assert!(!csp.contains("allow-same-origin"));
    }

    #[test]
    fn font_mime_detection_covers_common_types() {
        assert!(is_font_mime("font/woff2"));
        assert!(is_font_mime("application/font-woff; charset=binary"));
        assert!(is_font_mime("application/vnd.ms-fontobject"));
        assert!(!is_font_mime("text/html"));
        assert!(!is_font_mime("image/svg+xml"));
    }

    #[tokio::test]
    async fn serves_http_byte_ranges_and_redirects() {
        let app = router(Arc::new(MockContentBackend::sample(false)));

        let range_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/content/wiki/M/video.mp4")
                    .header(header::RANGE, "bytes=2-5")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(range_res.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            range_res.headers().get(header::ACCEPT_RANGES).unwrap(),
            "bytes"
        );
        assert_eq!(
            range_res.headers().get(header::CONTENT_RANGE).unwrap(),
            "bytes 2-5/16"
        );
        let bytes = axum::body::to_bytes(range_res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        assert_eq!(bytes.as_ref(), b"2345");

        let bad_range = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/content/wiki/M/video.mp4")
                    .header(header::RANGE, "bytes=99-120")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(bad_range.status(), StatusCode::RANGE_NOT_SATISFIABLE);

        let redirect_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/content/wiki/A/Dirigible")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(redirect_res.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(
            redirect_res.headers().get(header::LOCATION).unwrap(),
            "/content/wiki/A/Airship"
        );

        let odd_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/content/wiki/A/Odd")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(
            odd_res.headers().get(header::LOCATION).unwrap(),
            "/content/wiki/A/What%27s%20On%3F%20100%25%231"
        );

        let random_res = app
            .oneshot(
                Request::builder()
                    .uri("/random/wiki")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(random_res.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(
            random_res.headers().get(header::LOCATION).unwrap(),
            "/content/wiki/A/Airship"
        );
    }
}
