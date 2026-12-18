//! Server-rendered Reader Home (`/`) and Search Results (`/search`) views using Maud and htmx.

use std::collections::HashMap;
use std::sync::Arc;

use axum::{
    extract::{Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use maud::{html, Html};
use serde::Deserialize;

use crate::types::{BookRecord, SearchHit, SearchMode, SearchQuery, SearchResponse};
use crate::web::backend::{ArticleInfobox, LibraryBackend, RecentArticle};
use crate::web::layout::{
    format_bytes, format_compact_count, format_int, icon_arrow_right, icon_book, icon_search,
    icon_warning, page_shell, render_index_badge, render_topbar, ThemeMode,
};

/// Query parameters for Reader Home (`GET /`).
#[derive(Debug, Default, Deserialize)]
pub struct HomeParams {
    pub theme: Option<String>,
}

/// Query parameters for Search Results (`GET /search`).
#[derive(Debug, Default, Deserialize)]
pub struct SearchParams {
    pub q: Option<String>,
    pub book: Option<String>,
    pub mode: Option<String>,
    pub k: Option<usize>,
    pub theme: Option<String>,
}

/// Builds the Reader router (`/` and `/search`) backed by `B`.
pub fn router<B>(backend: Arc<B>) -> Router
where
    B: LibraryBackend + 'static,
{
    Router::new()
        .route("/", get(reader_home::<B>))
        .route("/search", get(reader_search::<B>))
        .with_state(backend)
}

async fn reader_home<B: LibraryBackend>(
    State(backend): State<Arc<B>>,
    Query(params): Query<HomeParams>,
) -> Response {
    let theme = ThemeMode::from_param(params.theme.as_deref());
    let books = match backend.list_books().await {
        Ok(b) => b,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };
    let recent = backend.recent_articles(6).await.unwrap_or_default();

    let total_books = books.len();
    let total_articles: u64 = books.iter().map(|b| b.article_count).sum();
    let total_bytes: u64 = books.iter().map(|b| b.size_bytes).sum();

    let body = html! {
        main class="page-container" {
            section class="hero" {
                h1 class="type-display-lg" { "Your offline library" }
                p class="type-body-lg hero-subtitle tabular-nums" {
                    (total_books)
                    @if total_books == 1 { " book" } @else { " books" }
                    " · "
                    (format_int(total_articles))
                    " articles"
                }
                form action="/search" method="get" {
                    div class="search-field search-field-lg" {
                        span class="search-field-icon" { (icon_search("icon-xl")) }
                        input
                            class="search-field-input"
                            type="search"
                            name="q"
                            placeholder="Search articles, concepts, or ask a question…"
                            aria-label="Search articles";
                        @if !books.is_empty() {
                            select name="book" aria-label="Book scope" class="search-scope-pill" {
                                option value="" { "All books" }
                                @for book in &books {
                                    option value=(&book.slug) { (&book.title) }
                                }
                            }
                        }
                    }
                }
            }

            section class="section-block" {
                div class="section-header" {
                    h2 class="type-headline-md" { "Library" }
                    span class="type-mono-sm text-muted tabular-nums" {
                        (total_books)
                        @if total_books == 1 { " archive" } @else { " archives" }
                        " · "
                        (format_bytes(total_bytes))
                    }
                }

                @if books.is_empty() {
                    div class="empty-state stack-sm" {
                        p class="type-headline-sm" { "No ZIM archives in your library yet" }
                        p class="type-body-md text-muted" {
                            "Drop a .zim file into your zims directory or add one from the Admin library."
                        }
                        div style="margin-top: var(--gutter-md);" {
                            a href="/admin/books/add" class="btn btn-primary" { "Add book" }
                        }
                    }
                } @else {
                    div class="library-grid" {
                        @for book in &books {
                            (render_book_card(book))
                        }
                    }
                }
            }

            @if !recent.is_empty() {
                section {
                    div class="section-header" {
                        h2 class="type-headline-md" { "Recently read" }
                    }
                    div class="recent-list" {
                        @for item in &recent {
                            (render_recent_item(item))
                        }
                    }
                }
            }
        }
    };

    let markup = page_shell(
        "Your offline library",
        theme,
        render_topbar(None, None, false, false),
        body,
        true,
    );
    (StatusCode::OK, markup).into_response()
}

fn render_book_card(book: &BookRecord) -> Html {
    let encoded_slug = urlencoding::encode(&book.slug);
    let href = format!("/content/{encoded_slug}/");
    let initial = book
        .title
        .chars()
        .next()
        .map(|c| c.to_uppercase().to_string())
        .unwrap_or_else(|| "Z".to_string());

    html! {
        a href=(href) class="card-interactive" {
            div class="book-card-top" {
                div class="book-avatar" {
                    @if book.slug.starts_with("wikipedia") {
                        span class="book-avatar-letter" { (initial) }
                    } @else {
                        (icon_book("icon-lg"))
                    }
                }
                div class="book-meta" {
                    h3 class="type-headline-sm" { (&book.title) }
                    p class="type-label-sm text-muted" {
                        (&book.language) " · " (&book.snapshot_date)
                    }
                }
            }
            div class="book-card-footer" {
                span class="type-mono-sm text-muted tabular-nums" {
                    (format_compact_count(book.article_count)) " articles"
                }
                (render_index_badge(book.index_status))
            }
        }
    }
}

fn render_recent_item(item: &RecentArticle) -> Html {
    html! {
        a href=(&item.url) class="recent-item" {
            span class="recent-item-title" { (&item.title) }
            span class="recent-item-book" { (&item.book_title) }
        }
    }
}

async fn reader_search<B: LibraryBackend>(
    State(backend): State<Arc<B>>,
    headers: HeaderMap,
    Query(params): Query<SearchParams>,
) -> Response {
    let theme = ThemeMode::from_param(params.theme.as_deref());
    let books = match backend.list_books().await {
        Ok(b) => b,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };

    let book_titles: HashMap<&str, &str> = books
        .iter()
        .map(|b| (b.slug.as_str(), b.title.as_str()))
        .collect();

    let raw_query = params.q.as_deref().unwrap_or("").trim().to_string();
    let book_filter = params
        .book
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let requested_mode = params
        .mode
        .as_deref()
        .and_then(|m| m.parse::<SearchMode>().ok())
        .unwrap_or(SearchMode::Hybrid);
    let k = params.k.unwrap_or(8).clamp(1, 20);

    let search_response = if raw_query.is_empty() {
        None
    } else {
        // The page shows one card per article, and the engine may return two
        // passages of the same article, so fetch twice as many passages.
        let query = SearchQuery {
            query: raw_query.clone(),
            book: book_filter.clone(),
            mode: requested_mode,
            k: k * PASSAGES_PER_ARTICLE_FETCH,
        };
        match backend.search(&query).await {
            Ok(resp) => Some(resp),
            Err(err) => return (err.status_code(), err.to_string()).into_response(),
        }
    };

    let infobox = if let Some(resp) = &search_response {
        if let Some(first) = resp.hits.first() {
            backend.top_infobox(first).await.unwrap_or(None)
        } else {
            None
        }
    } else {
        None
    };

    let results = search_response.as_ref().map(|response| SearchResults {
        response,
        groups: group_hits_by_article(&response.hits, k),
    });
    let region = render_search_region(
        &raw_query,
        book_filter.as_deref(),
        requested_mode,
        &books,
        &book_titles,
        results.as_ref(),
        infobox.as_ref(),
    );

    let is_htmx = headers
        .get("hx-request")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));

    if is_htmx {
        return (StatusCode::OK, region).into_response();
    }

    let page_title = if raw_query.is_empty() {
        "Search".to_string()
    } else {
        format!("Search: {raw_query}")
    };

    let body = html! {
        div id="search-results-region" {
            (region)
        }
    };

    let markup = page_shell(
        &page_title,
        theme,
        render_topbar(
            (!raw_query.is_empty()).then_some(raw_query.as_str()),
            book_filter.as_deref(),
            false,
            false,
        ),
        body,
        true,
    );
    (StatusCode::OK, markup).into_response()
}

fn render_search_region(
    raw_query: &str,
    book_filter: Option<&str>,
    requested_mode: SearchMode,
    books: &[BookRecord],
    book_titles: &HashMap<&str, &str>,
    results: Option<&SearchResults<'_>>,
    infobox: Option<&ArticleInfobox>,
) -> Html {
    let response = results.map(|r| r.response);
    let groups: &[ArticleGroup<'_>] = results.map(|r| r.groups.as_slice()).unwrap_or_default();
    let active_mode = response.map(|r| r.mode_used).unwrap_or(requested_mode);
    let q_enc = urlencoding::encode(raw_query);
    let book_enc = book_filter.map(urlencoding::encode);

    let mode_url = |mode: SearchMode| -> String {
        let mut url = format!("/search?q={q_enc}&mode={}", mode.as_str());
        if let Some(ref b) = book_enc {
            url.push_str("&book=");
            url.push_str(b);
        }
        url
    };

    let book_url = |slug: Option<&str>| -> String {
        let mut url = format!("/search?q={q_enc}&mode={}", requested_mode.as_str());
        if let Some(s) = slug {
            url.push_str("&book=");
            url.push_str(&urlencoding::encode(s));
        }
        url
    };

    html! {
        div class="filter-bar" {
            div class="filter-bar-inner" {
                div class="filter-controls" {
                    div role="group" aria-label="Search mode" class="segmented" {
                        @for (mode, label) in [
                            (SearchMode::Hybrid, "Hybrid"),
                            (SearchMode::Semantic, "Semantic"),
                            (SearchMode::Keyword, "Keyword"),
                        ] {
                            @let cls = if active_mode == mode {
                                "segmented-item segmented-item-active"
                            } else {
                                "segmented-item"
                            };
                            @let href = mode_url(mode);
                            a
                                href=(href)
                                hx-get=(href)
                                hx-target="#search-results-region"
                                hx-swap="innerHTML"
                                hx-push-url="true"
                                aria-pressed=(if active_mode == mode { "true" } else { "false" })
                                class=(cls) {
                                (label)
                            }
                        }
                    }

                    div class="chip-group" {
                        @let all_cls = if book_filter.is_none() { "chip chip-active" } else { "chip" };
                        @let all_href = book_url(None);
                        a
                            href=(all_href)
                            hx-get=(all_href)
                            hx-target="#search-results-region"
                            hx-swap="innerHTML"
                            hx-push-url="true"
                            aria-pressed=(if book_filter.is_none() { "true" } else { "false" })
                            class=(all_cls) {
                            "All books"
                        }
                        @for book in books {
                            @let is_sel = book_filter == Some(book.slug.as_str());
                            @let cls = if is_sel { "chip chip-active" } else { "chip" };
                            @let href = book_url(Some(&book.slug));
                            a
                                href=(href)
                                hx-get=(href)
                                hx-target="#search-results-region"
                                hx-swap="innerHTML"
                                hx-push-url="true"
                                aria-pressed=(if is_sel { "true" } else { "false" })
                                class=(cls) {
                                (&book.title)
                            }
                        }
                    }
                }

                @if let Some(resp) = response {
                    span class="type-mono-sm text-muted tabular-nums" {
                        (groups.len())
                        @if groups.len() == 1 { " result" } @else { " results" }
                        " · "
                        (resp.elapsed_ms)
                        " ms"
                    }
                }
            }
        }

        main class="page-container page-container-compact" {
            @if let Some(resp) = response {
                @if let Some(reason) = &resp.fallback_reason {
                    div role="alert" class="alert alert-warning" style="margin-bottom: var(--gutter-lg);" {
                        div class="alert-content" {
                            (icon_warning("icon-lg"))
                            p class="type-body-md" {
                                strong { "Keyword fallback active: " }
                                (reason)
                            }
                        }
                    }
                }

                @if resp.hits.is_empty() {
                    div class="empty-state stack-sm" {
                        h1 class="type-headline-sm" { "No matching passages found" }
                        p class="type-body-md text-muted" {
                            "No indexed section met the relevance threshold for \"" (raw_query) "\"."
                        }
                        @if active_mode != SearchMode::Keyword {
                            div style="margin-top: var(--gutter-md);" {
                                a href=(mode_url(SearchMode::Keyword)) class="btn btn-secondary" {
                                    "Try keyword search"
                                }
                            }
                        }
                    }
                } @else {
                    div class="search-layout" {
                        div class="results-list" {
                            @for group in groups {
                                (render_search_hit(group.primary, &group.more, raw_query, book_titles))
                            }
                        }

                        @if let Some(box_data) = infobox {
                            aside class="search-rail" {
                                (render_infobox_card(box_data))
                            }
                        }
                    }
                }
            } @else {
                div class="empty-state stack-sm" {
                    h1 class="type-headline-sm" { "Search the offline library" }
                    p class="type-body-md text-muted" {
                        "Enter a query in the search bar above to retrieve matching article sections."
                    }
                }
            }
        }
    }
}

/// Passages fetched per article shown, matching the engine's per-article cap.
const PASSAGES_PER_ARTICLE_FETCH: usize = 2;

/// A search response together with its passages grouped into article cards.
struct SearchResults<'a> {
    response: &'a SearchResponse,
    groups: Vec<ArticleGroup<'a>>,
}

/// One search-page card: an article's best passage and its other matching passages.
struct ArticleGroup<'a> {
    primary: &'a SearchHit,
    more: Vec<&'a SearchHit>,
}

/// Groups ranked passages into one entry per article (same book and article
/// path), in order of each article's best passage, keeping at most
/// `max_articles` articles.
fn group_hits_by_article(hits: &[SearchHit], max_articles: usize) -> Vec<ArticleGroup<'_>> {
    let mut groups: Vec<ArticleGroup<'_>> = Vec::new();
    let mut by_article: HashMap<(&str, &str), usize> = HashMap::new();
    for hit in hits {
        let path = hit.url.split('#').next().unwrap_or(&hit.url);
        let key = (hit.book_slug.as_str(), path);
        if let Some(&idx) = by_article.get(&key) {
            groups[idx].more.push(hit);
        } else if groups.len() < max_articles {
            by_article.insert(key, groups.len());
            groups.push(ArticleGroup {
                primary: hit,
                more: Vec::new(),
            });
        }
    }
    groups
}

/// Short label for a secondary passage: its section path without the article title.
fn section_label(hit: &SearchHit) -> String {
    if hit.breadcrumb.len() > 1 {
        hit.breadcrumb[1..].join(" › ")
    } else if !hit.section.is_empty() {
        hit.section.clone()
    } else {
        hit.title.clone()
    }
}

/// The line under a result's title: where in the article the passage is,
/// without repeating the article title. `None` for the lead, whose place is
/// the top of the article.
fn section_path_line(hit: &SearchHit) -> Option<String> {
    let path = if hit.breadcrumb.len() > 1 {
        hit.breadcrumb[1..].join(" › ")
    } else {
        hit.section.clone()
    };
    if path.is_empty() || path == "Introduction" {
        None
    } else if path.starts_with("Infobox") {
        Some(path)
    } else {
        Some(format!("§ {path}"))
    }
}

fn render_search_hit(
    hit: &SearchHit,
    more: &[&SearchHit],
    query: &str,
    book_titles: &HashMap<&str, &str>,
) -> Html {
    let book_label = book_titles
        .get(hit.book_slug.as_str())
        .copied()
        .unwrap_or(hit.book_slug.as_str());

    html! {
        article class="result-item" {
            div class="result-header" {
                div {
                    a href=(&hit.url) class="result-title" { (&hit.title) }
                    @if let Some(path) = section_path_line(hit) {
                        p class="result-breadcrumb" { (path) }
                    }
                }
                span class="badge badge-neutral" { (book_label) }
            }
            p class="result-snippet" {
                (render_highlighted_snippet(&hit.snippet, query))
            }
            @if !more.is_empty() {
                p class="result-more" {
                    span class="text-muted" { "Also in this article: " }
                    @for (idx, other) in more.iter().enumerate() {
                        @if idx > 0 { " · " }
                        a href=(&other.url) { (section_label(other)) }
                    }
                }
            }
        }
    }
}

fn render_infobox_card(box_data: &ArticleInfobox) -> Html {
    html! {
        div class="infobox" {
            p class="type-label-sm text-muted" style="margin-bottom: var(--gutter-xs);" { "Top match" }
            h2 class="type-headline-md" style="margin-bottom: var(--gutter-sm);" { (&box_data.title) }
            @if let Some(summary) = &box_data.summary {
                p class="type-body-md" style="margin-bottom: var(--gutter-md);" { (summary) }
            }
            @if !box_data.rows.is_empty() {
                dl class="infobox-dl" {
                    @for (dt, dd) in &box_data.rows {
                        div class="infobox-row" {
                            dt class="infobox-dt" { (dt) }
                            dd class="infobox-dd tabular-nums" { (dd) }
                        }
                    }
                }
            }
            div style="padding-top: var(--gutter-md); border-top: 1px solid var(--rule); margin-top: var(--gutter-xs);" {
                a href=(&box_data.url) class="type-label-md cluster" {
                    span { "Read full article" }
                    (icon_arrow_right("icon-sm"))
                }
            }
        }
    }
}

/// Common English words that are not highlighted unless the query has nothing else.
const HIGHLIGHT_STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "with",
];

/// Splits `text` into `(start, end)` byte ranges of alphanumeric words.
fn word_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        match (ch.is_alphanumeric(), start) {
            (true, None) => start = Some(idx),
            (false, Some(s)) => {
                spans.push((s, idx));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    spans
}

/// Lowercased query words to highlight: whole words of at least two characters,
/// without stop words unless the query consists only of stop words.
fn highlight_terms(query: &str) -> Vec<String> {
    let words: Vec<String> = word_spans(query)
        .into_iter()
        .map(|(s, e)| query[s..e].to_lowercase())
        .filter(|w| w.chars().count() >= 2)
        .collect();
    let content: Vec<String> = words
        .iter()
        .filter(|w| !HIGHLIGHT_STOP_WORDS.contains(&w.as_str()))
        .cloned()
        .collect();
    if content.is_empty() {
        words
    } else {
        content
    }
}

/// Whether a snippet word matches a query term: the same word, or its plain plural.
fn word_matches_term(word: &str, term: &str) -> bool {
    word == term
        || word
            .strip_prefix(term)
            .is_some_and(|rest| rest == "s" || rest == "es")
}

/// Highlights query terms in `snippet` using `<mark>` while letting Maud HTML-escape all text.
///
/// Only whole words are marked (case-insensitive), so "is" never marks the
/// middle of "English".
pub fn render_highlighted_snippet(snippet: &str, query: &str) -> Html {
    let terms = highlight_terms(query);
    if terms.is_empty() {
        return html! { (snippet) };
    }

    let mut segments: Vec<(&str, bool)> = Vec::new();
    let mut cursor = 0;
    for (s, e) in word_spans(snippet) {
        let word = snippet[s..e].to_lowercase();
        if terms.iter().any(|t| word_matches_term(&word, t)) {
            if cursor < s {
                segments.push((&snippet[cursor..s], false));
            }
            segments.push((&snippet[s..e], true));
            cursor = e;
        }
    }
    if cursor < snippet.len() {
        segments.push((&snippet[cursor..], false));
    }

    html! {
        @for (part, highlighted) in segments {
            @if highlighted {
                mark { (part) }
            } @else {
                (part)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IndexStatus;
    use async_trait::async_trait;
    use axum::body::Body;
    use chrono::Utc;
    use http::Request;
    use tower::ServiceExt;

    struct MockReaderBackend {
        books: Vec<BookRecord>,
        fallback_reason: Option<String>,
        hits: Vec<SearchHit>,
    }

    impl MockReaderBackend {
        fn sample(fallback_reason: Option<String>, hits: Vec<SearchHit>) -> Self {
            let now = Utc::now();
            Self {
                books: vec![
                    BookRecord {
                        id: 1,
                        slug: "wikipedia_en".to_string(),
                        filename: "wikipedia_en.zim".to_string(),
                        title: "Wikipedia (English)".to_string(),
                        language: "English".to_string(),
                        description: "Encyclopedia".to_string(),
                        snapshot_date: "2026-11".to_string(),
                        article_count: 6_892_140,
                        size_bytes: 51_800_000_000,
                        uuid: "u1".to_string(),
                        index_status: IndexStatus::Semantic,
                        allow_scripts: false,
                        chunker_version: Some(1),
                        provider_id: Some("local".to_string()),
                        created_at: now,
                        updated_at: now,
                    },
                    BookRecord {
                        id: 2,
                        slug: "wiktionary_en".to_string(),
                        filename: "wiktionary_en.zim".to_string(),
                        title: "Wiktionary (English)".to_string(),
                        language: "English".to_string(),
                        description: "Dictionary".to_string(),
                        snapshot_date: "2026-10".to_string(),
                        article_count: 1_420_510,
                        size_bytes: 8_400_000_000,
                        uuid: "u2".to_string(),
                        index_status: IndexStatus::Keyword,
                        allow_scripts: false,
                        chunker_version: Some(1),
                        provider_id: None,
                        created_at: now,
                        updated_at: now,
                    },
                ],
                fallback_reason,
                hits,
            }
        }
    }

    #[async_trait]
    impl LibraryBackend for MockReaderBackend {
        async fn list_books(&self) -> crate::error::Result<Vec<BookRecord>> {
            Ok(self.books.clone())
        }

        async fn get_book(&self, slug: &str) -> crate::error::Result<Option<BookRecord>> {
            Ok(self.books.iter().find(|b| b.slug == slug).cloned())
        }

        async fn search(&self, query: &SearchQuery) -> crate::error::Result<SearchResponse> {
            let mode_used = if self.fallback_reason.is_some() {
                SearchMode::Keyword
            } else {
                query.mode
            };
            Ok(SearchResponse {
                hits: self.hits.clone(),
                mode_used,
                fallback_reason: self.fallback_reason.clone(),
                elapsed_ms: 42,
            })
        }
    }

    fn sample_hit() -> SearchHit {
        SearchHit {
            chunk_id: 10,
            book_id: 1,
            book_slug: "wikipedia_en".to_string(),
            title: "Airship".to_string(),
            section: "Metal-clad airships".to_string(),
            breadcrumb: vec![
                "Airship".to_string(),
                "History".to_string(),
                "Metal-clad airships".to_string(),
            ],
            snippet: "In 1897, David Schwarz designed the first metal-hulled airship.".to_string(),
            url: "/content/wikipedia_en/A/Airship#Metal-clad_airships".to_string(),
            rrf_score: 0.032,
            dense_rank: Some(1),
            bm25_rank: Some(2),
            title_matched: true,
            dense_score: Some(0.89),
        }
    }

    #[tokio::test]
    async fn renders_reader_home_with_book_cards_and_no_cdn_links() {
        let app = router(Arc::new(MockReaderBackend::sample(None, vec![])));
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/?theme=dark")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");

        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let html = std::str::from_utf8(&body).expect("utf8");

        assert!(html.contains(r#"data-theme="dark""#));
        assert!(html.contains("/static/css/zimtonite.css"));
        assert!(html.contains("/static/js/htmx.min.js"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("http://"));
        assert!(html.contains("Wikipedia (English)"));
        assert!(html.contains("Semantic"));
        assert!(html.contains("Keyword"));
        assert!(html.contains("6.89M articles"));
    }

    #[tokio::test]
    async fn renders_search_results_with_fallback_banner_breadcrumbs_and_anchors() {
        let app = router(Arc::new(MockReaderBackend::sample(
            Some("embedding server unreachable".to_string()),
            vec![sample_hit()],
        )));

        let res = app
            .oneshot(
                Request::builder()
                    .uri("/search?q=metal-hulled+airship&mode=hybrid")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");

        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let html = std::str::from_utf8(&body).expect("utf8");

        assert!(html.contains("Keyword fallback active:"));
        assert!(html.contains("embedding server unreachable"));
        assert!(html.contains("§ History › Metal-clad airships"));
        assert!(!html.contains("Airship › History"));
        assert!(html.contains("/content/wikipedia_en/A/Airship#Metal-clad_airships"));
        assert!(html.contains("<mark>airship</mark>"));
    }

    #[test]
    fn section_line_skips_the_article_title_and_the_lead() {
        let mut hit = sample_hit();
        assert_eq!(
            section_path_line(&hit).as_deref(),
            Some("§ History › Metal-clad airships")
        );
        hit.breadcrumb = vec!["Airship".to_string(), "Introduction".to_string()];
        assert_eq!(section_path_line(&hit), None);
        hit.breadcrumb = vec!["Airship".to_string(), "Infobox: Airship".to_string()];
        assert_eq!(section_path_line(&hit).as_deref(), Some("Infobox: Airship"));
        hit.breadcrumb.clear();
        hit.section = "Design".to_string();
        assert_eq!(section_path_line(&hit).as_deref(), Some("§ Design"));
    }

    fn highlighted(snippet: &str, query: &str) -> String {
        render_highlighted_snippet(snippet, query).into_string()
    }

    #[test]
    fn highlights_whole_words_only() {
        let html = highlighted(
            "Euclidean geometry is a mathematical system; his Elements. English publisher.",
            "what is the basis of geometry",
        );
        assert_eq!(html.matches("<mark>").count(), 1, "{html}");
        assert!(html.contains("<mark>geometry</mark>"));
        assert!(html.contains("mathematical system"));
        assert!(html.contains("English publisher"));
    }

    #[test]
    fn highlights_case_insensitive_plurals_and_stop_word_only_queries() {
        let html = highlighted(
            "Theorems and the Pythagorean theorem.",
            "pythagorean THEOREM",
        );
        assert!(html.contains("<mark>Theorems</mark>"));
        assert!(html.contains("<mark>Pythagorean</mark>"));
        assert!(html.contains("<mark>theorem</mark>"));

        // A title made only of stop words is still highlighted.
        let html = highlighted("The Who is an English rock band.", "The Who");
        assert!(html.contains("<mark>The</mark>"));
        assert!(html.contains("<mark>Who</mark>"));

        // Text is still escaped.
        let html = highlighted("<b>Café</b> au lait", "café");
        assert!(html.contains("&lt;b&gt;<mark>Café</mark>&lt;/b&gt;"));
    }

    #[tokio::test]
    async fn groups_passages_of_one_article_into_one_result() {
        let mut second = sample_hit();
        second.chunk_id = 11;
        second.section = "Rigid airships".to_string();
        second.breadcrumb = vec![
            "Airship".to_string(),
            "History".to_string(),
            "Rigid airships".to_string(),
        ];
        second.url = "/content/wikipedia_en/A/Airship#Rigid_airships".to_string();
        let mut other = sample_hit();
        other.chunk_id = 20;
        other.title = "Zeppelin".to_string();
        other.breadcrumb = vec!["Zeppelin".to_string()];
        other.url = "/content/wikipedia_en/A/Zeppelin".to_string();

        let app = router(Arc::new(MockReaderBackend::sample(
            None,
            vec![sample_hit(), other, second],
        )));
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/search?q=airship&mode=hybrid")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        let body = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let html = std::str::from_utf8(&body).expect("utf8");

        assert_eq!(html.matches(r#"class="result-item""#).count(), 2);
        assert!(html.contains("2 results"));
        assert!(html.contains("Also in this article: "));
        assert!(html.contains(
            r#"<a href="/content/wikipedia_en/A/Airship#Rigid_airships">History › Rigid airships</a>"#
        ));
        let airship = html.find(">Airship</a>").expect("airship card");
        let zeppelin = html.find(">Zeppelin</a>").expect("zeppelin card");
        assert!(airship < zeppelin, "cards keep the best passage's order");
    }

    #[test]
    fn grouping_keeps_at_most_the_requested_number_of_articles() {
        let mut hits = Vec::new();
        for i in 0..5 {
            let mut h = sample_hit();
            h.chunk_id = i;
            h.url = format!("/content/wikipedia_en/A/Article_{i}#s");
            hits.push(h);
        }
        let mut late_second = sample_hit();
        late_second.url = "/content/wikipedia_en/A/Article_0#other".to_string();
        hits.push(late_second);

        let groups = group_hits_by_article(&hits, 3);
        assert_eq!(groups.len(), 3);
        assert_eq!(
            groups[0].more.len(),
            1,
            "a later passage still joins its article"
        );
    }

    #[tokio::test]
    async fn renders_empty_state_when_no_hits_meet_threshold() {
        let app = router(Arc::new(MockReaderBackend::sample(None, vec![])));
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/search?q=unanswerable+question")
                    .header("HX-Request", "true")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");

        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let html = std::str::from_utf8(&body).expect("utf8");

        assert!(!html.contains("<!DOCTYPE html>"));
        assert!(html.contains("No matching passages found"));
    }
}
