//! Embedded static assets served under `/static/*` with immutable cache headers.

use std::sync::LazyLock;

use axum::{
    extract::Path,
    http::{header, HeaderValue, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};

const CSS_ZIMTONITE: &[u8] = include_bytes!("../../assets/css/zimtonite.css");
const JS_HTMX: &[u8] = include_bytes!("../../assets/js/htmx.min.js");

// Generated from favicon.svg by `contrib/icons/render_icons.py`.
const ICON_FAVICON_SVG: &[u8] = include_bytes!("../../assets/icons/favicon.svg");
const ICON_FAVICON_ICO: &[u8] = include_bytes!("../../assets/icons/favicon.ico");
const ICON_FAVICON_32: &[u8] = include_bytes!("../../assets/icons/favicon-32.png");
const ICON_APPLE_TOUCH: &[u8] = include_bytes!("../../assets/icons/apple-touch-icon.png");
const ICON_192: &[u8] = include_bytes!("../../assets/icons/icon-192.png");
const ICON_512: &[u8] = include_bytes!("../../assets/icons/icon-512.png");
const ICON_MASKABLE_512: &[u8] = include_bytes!("../../assets/icons/icon-maskable-512.png");
const WEB_MANIFEST: &[u8] = include_bytes!("../../assets/icons/manifest.webmanifest");

/// Root-level icon and manifest paths. Browsers and OSes probe several of these
/// (`/favicon.ico`, `/apple-touch-icon.png`) without any `<link>` tag, e.g. on
/// ZIM articles under `/content/*`, so they live at the site root.
pub const ROOT_ICON_PATHS: &[&str] = &[
    "/favicon.svg",
    "/favicon.ico",
    "/favicon-32.png",
    "/apple-touch-icon.png",
    "/apple-touch-icon-precomposed.png",
    "/icon-192.png",
    "/icon-512.png",
    "/icon-maskable-512.png",
    "/manifest.webmanifest",
];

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
/// Icon URLs are unversioned, so they get a one-day cache instead.
const FAVICON_CACHE: &str = "public, max-age=86400";

/// Builds the `/static/*` asset router.
pub fn router<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let mut router = Router::new();
    for path in ROOT_ICON_PATHS {
        router = router.route(path, get(serve_root_icon));
    }
    router
        .route("/static/css/zimtonite.css", get(serve_css))
        .route("/static/css/zim-hdr.css", get(serve_zim_hdr_css))
        .route("/static/js/htmx.min.js", get(serve_htmx))
        .route("/static/fonts/{file}", get(serve_font))
}

async fn serve_root_icon(uri: Uri) -> Response {
    let (bytes, content_type) = match uri.path() {
        "/favicon.svg" => (ICON_FAVICON_SVG, "image/svg+xml"),
        "/favicon.ico" => (ICON_FAVICON_ICO, "image/x-icon"),
        "/favicon-32.png" => (ICON_FAVICON_32, "image/png"),
        "/apple-touch-icon.png" | "/apple-touch-icon-precomposed.png" => {
            (ICON_APPLE_TOUCH, "image/png")
        }
        "/icon-192.png" => (ICON_192, "image/png"),
        "/icon-512.png" => (ICON_512, "image/png"),
        "/icon-maskable-512.png" => (ICON_MASKABLE_512, "image/png"),
        "/manifest.webmanifest" => (WEB_MANIFEST, "application/manifest+json"),
        _ => return (StatusCode::NOT_FOUND, "icon not found").into_response(),
    };
    let mut resp = asset_response(bytes, content_type);
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(FAVICON_CACHE),
    );
    resp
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
    let mut resp = asset_response(bytes, "font/woff2");
    // zim-hdr.css is loaded by sandboxed (opaque-origin) ZIM pages, whose font
    // fetches are cross-origin CORS requests.
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    resp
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
        assert_eq!(
            font_res
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .unwrap(),
            "*"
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

        let favicon_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/favicon.svg")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(favicon_res.status(), StatusCode::OK);
        assert_eq!(
            favicon_res.headers().get(header::CONTENT_TYPE).unwrap(),
            "image/svg+xml"
        );
        assert_eq!(
            favicon_res.headers().get(header::CACHE_CONTROL).unwrap(),
            FAVICON_CACHE
        );

        for (path, content_type) in [
            ("/favicon.ico", "image/x-icon"),
            ("/favicon-32.png", "image/png"),
            ("/apple-touch-icon.png", "image/png"),
            ("/apple-touch-icon-precomposed.png", "image/png"),
            ("/icon-192.png", "image/png"),
            ("/icon-512.png", "image/png"),
            ("/icon-maskable-512.png", "image/png"),
            ("/manifest.webmanifest", "application/manifest+json"),
        ] {
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(path)
                        .body(Body::empty())
                        .expect("request"),
                )
                .await
                .expect("response");
            assert_eq!(res.status(), StatusCode::OK, "{path}");
            assert_eq!(
                res.headers().get(header::CONTENT_TYPE).unwrap(),
                content_type,
                "{path}"
            );
            let body = axum::body::to_bytes(res.into_body(), usize::MAX)
                .await
                .expect("bytes");
            assert!(!body.is_empty(), "{path}");
        }

        let manifest: serde_json::Value =
            serde_json::from_slice(WEB_MANIFEST).expect("manifest is valid JSON");
        assert!(manifest["icons"].as_array().is_some_and(|i| i.len() == 4));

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
