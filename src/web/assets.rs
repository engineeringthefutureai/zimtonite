//! Embedded static assets served under `/static/*` with immutable cache headers.

use std::sync::LazyLock;

use axum::{
    extract::Path,
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};

const CSS_ZIMTONITE: &[u8] = include_bytes!("../../assets/css/zimtonite.css");
const JS_HTMX: &[u8] = include_bytes!("../../assets/js/htmx.min.js");

const FONT_INTER_400_LATIN: &[u8] = include_bytes!("../../assets/fonts/inter-400-latin.woff2");
const FONT_INTER_400_LATIN_EXT: &[u8] =
    include_bytes!("../../assets/fonts/inter-400-latin-ext.woff2");
const FONT_INTER_500_LATIN: &[u8] = include_bytes!("../../assets/fonts/inter-500-latin.woff2");
const FONT_INTER_500_LATIN_EXT: &[u8] =
    include_bytes!("../../assets/fonts/inter-500-latin-ext.woff2");
const FONT_INTER_600_LATIN: &[u8] = include_bytes!("../../assets/fonts/inter-600-latin.woff2");
const FONT_INTER_600_LATIN_EXT: &[u8] =
    include_bytes!("../../assets/fonts/inter-600-latin-ext.woff2");
const FONT_JETBRAINS_400_LATIN: &[u8] =
    include_bytes!("../../assets/fonts/jetbrains-mono-400-latin.woff2");
const FONT_JETBRAINS_400_LATIN_EXT: &[u8] =
    include_bytes!("../../assets/fonts/jetbrains-mono-400-latin-ext.woff2");
const FONT_JETBRAINS_500_LATIN: &[u8] =
    include_bytes!("../../assets/fonts/jetbrains-mono-500-latin.woff2");
const FONT_JETBRAINS_500_LATIN_EXT: &[u8] =
    include_bytes!("../../assets/fonts/jetbrains-mono-500-latin-ext.woff2");
const FONT_SOURCE_SERIF_600_LATIN: &[u8] =
    include_bytes!("../../assets/fonts/source-serif-4-600-latin.woff2");
const FONT_SOURCE_SERIF_600_LATIN_EXT: &[u8] =
    include_bytes!("../../assets/fonts/source-serif-4-600-latin-ext.woff2");

/// Scoped stylesheet slice for the `.zim-hdr` bar injected into `/content/*` HTML.
///
/// Includes the `@font-face` declarations and section 20 (`.zim-hdr*`) rules from
/// `assets/css/zimtonite.css` without applying global reset rules to ZIM article HTML.
static ZIM_HDR_CSS: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let full = std::str::from_utf8(CSS_ZIMTONITE).unwrap_or("");
    let font_end = full.find("/* ---\n").or_else(|| {
        full.find("/* --------------------------------------------------------------------------\n   2. Design Tokens")
    });
    let hdr_start = full.find("/* --------------------------------------------------------------------------\n   20. Defensively Scoped");

    let mut out = String::new();
    if let Some(end) = font_end {
        out.push_str(&full[..end]);
    }
    if let Some(start) = hdr_start {
        out.push_str(&full[start..]);
    }
    if out.is_empty() {
        CSS_ZIMTONITE.to_vec()
    } else {
        out.into_bytes()
    }
});

const IMMUTABLE_CACHE: &str = "public, max-age=31536000, immutable";

/// Builds the `/static/*` asset router.
pub fn router<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/static/css/zimtonite.css", get(serve_css))
        .route("/static/css/zim-hdr.css", get(serve_zim_hdr_css))
        .route("/static/js/htmx.min.js", get(serve_htmx))
        .route("/static/fonts/{file}", get(serve_font))
}

async fn serve_css() -> Response {
    asset_response(CSS_ZIMTONITE, "text/css; charset=utf-8")
}

async fn serve_zim_hdr_css() -> Response {
    asset_response(ZIM_HDR_CSS.as_slice(), "text/css; charset=utf-8")
}

async fn serve_htmx() -> Response {
    asset_response(JS_HTMX, "application/javascript; charset=utf-8")
}

async fn serve_font(Path(file): Path<String>) -> Response {
    let bytes = match file.as_str() {
        "inter-400-latin.woff2" => FONT_INTER_400_LATIN,
        "inter-400-latin-ext.woff2" => FONT_INTER_400_LATIN_EXT,
        "inter-500-latin.woff2" => FONT_INTER_500_LATIN,
        "inter-500-latin-ext.woff2" => FONT_INTER_500_LATIN_EXT,
        "inter-600-latin.woff2" => FONT_INTER_600_LATIN,
        "inter-600-latin-ext.woff2" => FONT_INTER_600_LATIN_EXT,
        "jetbrains-mono-400-latin.woff2" => FONT_JETBRAINS_400_LATIN,
        "jetbrains-mono-400-latin-ext.woff2" => FONT_JETBRAINS_400_LATIN_EXT,
        "jetbrains-mono-500-latin.woff2" => FONT_JETBRAINS_500_LATIN,
        "jetbrains-mono-500-latin-ext.woff2" => FONT_JETBRAINS_500_LATIN_EXT,
        "source-serif-4-600-latin.woff2" => FONT_SOURCE_SERIF_600_LATIN,
        "source-serif-4-600-latin-ext.woff2" => FONT_SOURCE_SERIF_600_LATIN_EXT,
        _ => return (StatusCode::NOT_FOUND, "font not found").into_response(),
    };
    asset_response(bytes, "font/woff2")
}

fn asset_response(body: &'static [u8], content_type: &'static str) -> Response {
    let mut resp = (StatusCode::OK, body).into_response();
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(IMMUTABLE_CACHE),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use http::Request;
    use tower::ServiceExt;

    #[tokio::test]
    async fn serves_embedded_css_js_and_fonts_with_immutable_cache() {
        let app: Router<()> = router();

        let css_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/static/css/zimtonite.css")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(css_res.status(), StatusCode::OK);
        assert_eq!(
            css_res.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/css; charset=utf-8"
        );
        assert_eq!(
            css_res.headers().get(header::CACHE_CONTROL).unwrap(),
            IMMUTABLE_CACHE
        );

        let js_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/static/js/htmx.min.js")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(js_res.status(), StatusCode::OK);
        assert_eq!(
            js_res.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/javascript; charset=utf-8"
        );

        let font_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/static/fonts/inter-400-latin.woff2")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(font_res.status(), StatusCode::OK);
        assert_eq!(
            font_res.headers().get(header::CONTENT_TYPE).unwrap(),
            "font/woff2"
        );

        let hdr_css_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/static/css/zim-hdr.css")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(hdr_css_res.status(), StatusCode::OK);
        let hdr_body = axum::body::to_bytes(hdr_css_res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let hdr_text = std::str::from_utf8(&hdr_body).expect("utf8");
        assert!(hdr_text.contains(".zim-hdr"));
        assert!(!hdr_text.contains("ul, ol {\n  padding: 0;"));

        let missing_font = app
            .oneshot(
                Request::builder()
                    .uri("/static/fonts/unknown.woff2")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(missing_font.status(), StatusCode::NOT_FOUND);
    }
}
