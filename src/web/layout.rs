//! Shared Maud HTML layout shell, inline SVG icons, and formatting helpers.
//!
//! All CSS, fonts, and scripts are served locally under `/static/*` with zero external CDN URLs.

use maud::{html, Html, DOCTYPE};

use crate::types::IndexStatus;

/// Theme mode parsed from optional `?theme=` query parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Auto,
    Light,
    Dark,
}

impl ThemeMode {
    pub fn from_param(val: Option<&str>) -> Self {
        match val.map(str::trim) {
            Some("light") => Self::Light,
            Some("dark") => Self::Dark,
            _ => Self::Auto,
        }
    }

    pub fn attr(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Light => Some("light"),
            Self::Dark => Some("dark"),
        }
    }
}

/// Renders the shared document shell with embedded `/static/css/zimtonite.css` and `/static/js/htmx.min.js`.
pub fn page_shell(
    title: &str,
    theme: ThemeMode,
    topbar: Html,
    body_content: Html,
    include_footer: bool,
) -> Html {
    let version = env!("CARGO_PKG_VERSION");

    html! {
        (DOCTYPE)
        html lang="en" data-theme=[theme.attr()] {
            head {
                meta charset="utf-8";
                meta name="viewport" content="width=device-width, initial-scale=1.0";
                title { (title) " — Zimtonite" }
                link rel="icon" href="/favicon.ico" sizes="48x48";
                link rel="icon" type="image/svg+xml" href="/favicon.svg";
                link rel="apple-touch-icon" href="/apple-touch-icon.png";
                link rel="manifest" href="/manifest.webmanifest";
                meta name="theme-color" content="#0E7C7B";
                link rel="stylesheet" href="/static/css/zimtonite.css";
                script src="/static/js/htmx.min.js" defer {}
            }
            body {
                (topbar)
                (body_content)
                @if include_footer {
                    footer class="site-footer" {
                        div class="site-footer-inner" {
                            div class="cluster" {
                                span class="type-mono-sm tabular-nums" { "Zimtonite v" (version) }
                                span aria-hidden="true" { "·" }
                                span { "Offline ZIM knowledge server" }
                            }
                            p { "Content licensed by its publishers (e.g. CC BY-SA)" }
                        }
                    }
                }
            }
        }
    }
}

/// Renders the standard 56px top navigation bar for Reader and Admin pages.
pub fn render_topbar(
    query: Option<&str>,
    selected_book: Option<&str>,
    is_admin: bool,
    fluid: bool,
) -> Html {
    let inner_cls = if fluid {
        "topbar-inner topbar-inner-fluid"
    } else {
        "topbar-inner"
    };
    let admin_cls = if is_admin {
        "topbar-nav-link topbar-nav-link-active"
    } else {
        "topbar-nav-link"
    };

    html! {
        header class="topbar" {
            div class=(inner_cls) {
                div class="topbar-left" {
                    a href="/" class="topbar-brand" {
                        (icon_crystal("topbar-logo"))
                        span class="topbar-wordmark" { "Zimtonite" }
                    }
                }
                form class="topbar-search" action="/search" method="get" {
                    @if let Some(book) = selected_book {
                        @if !book.is_empty() {
                            input type="hidden" name="book" value=(book);
                        }
                    }
                    div class="search-field" {
                        span class="search-field-icon" { (icon_search("icon")) }
                        input
                            class="search-field-input"
                            type="search"
                            name="q"
                            value=[query]
                            placeholder="Search the library…"
                            aria-label="Search the library";
                        @if let Some(book) = selected_book {
                            @if !book.is_empty() {
                                span class="search-scope-pill" { (book) }
                            }
                        }
                    }
                }
                div class="topbar-actions" {
                    a href="/search" class="btn-icon topbar-mobile-search-btn" aria-label="Search library" {
                        (icon_search("icon-lg"))
                    }
                    button
                        type="button"
                        class="btn-icon"
                        aria-label="Toggle light or dark theme"
                        onclick="const r=document.documentElement;const cur=r.getAttribute('data-theme');const sysDark=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches;const next=cur==='dark'||(!cur&&sysDark)?'light':'dark';r.setAttribute('data-theme',next);" {
                        (icon_theme("icon"))
                    }
                    a href="/admin/library" class=(admin_cls) { "Admin" }
                }
            }
        }
    }
}

/// Renders an index status pill badge matching `docs/mockups/` and `zimtonite.css`.
pub fn render_index_badge(status: IndexStatus) -> Html {
    match status {
        IndexStatus::Semantic => html! {
            span class="badge badge-semantic" { "Semantic" }
        },
        IndexStatus::Keyword => html! {
            span class="badge badge-keyword" { "Keyword" }
        },
        IndexStatus::Stale => html! {
            span class="badge badge-stale" { "Stale" }
        },
        IndexStatus::None => html! {
            span class="badge badge-none" { "Not indexed" }
        },
    }
}

/// Formats byte counts cleanly for display (e.g., `51.8 GB`, `412 MB`).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    const TB: f64 = GB * 1024.0;

    let b = bytes as f64;
    if b >= TB {
        format!("{:.1} TB", b / TB)
    } else if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats an integer with ASCII comma separators (e.g., `6,892,140`).
pub fn format_int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Compact article count display (e.g., `6.89M`, `285k`, `642`).
pub fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn icon_crystal(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" aria-hidden="true" {
            polygon points="12,2 20,7 18,19 12,22 6,19 4,7" stroke="currentColor" stroke-width="1.5" fill="currentColor" fill-opacity="0.12" {}
            polyline points="12,2 12,22" stroke="currentColor" stroke-width="1.2" {}
            polyline points="4,7 12,11 20,7" stroke="currentColor" stroke-width="1.2" {}
            polyline points="6,19 12,11 18,19" stroke="currentColor" stroke-width="1.2" {}
        }
    }
}

pub fn icon_search(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            circle cx="11" cy="11" r="7" {}
            line x1="20" y1="20" x2="16.2" y2="16.2" {}
        }
    }
}

pub fn icon_theme(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" {}
        }
    }
}

pub fn icon_arrow_right(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            line x1="5" y1="12" x2="19" y2="12" {}
            polyline points="13,6 19,12 13,18" {}
        }
    }
}

pub fn icon_arrow_left(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            line x1="19" y1="12" x2="5" y2="12" {}
            polyline points="11,18 5,12 11,6" {}
        }
    }
}

pub fn icon_warning(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" {}
            line x1="12" y1="9" x2="12" y2="13" {}
            line x1="12" y1="17" x2="12.01" y2="17" {}
        }
    }
}

pub fn icon_info(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            circle cx="12" cy="12" r="9" {}
            line x1="12" y1="16" x2="12" y2="12" {}
            line x1="12" y1="8" x2="12.01" y2="8" {}
        }
    }
}

pub fn icon_check(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            polyline points="20,6 9,17 4,12" {}
        }
    }
}

pub fn icon_book(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" {}
            path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" {}
        }
    }
}

pub fn icon_jobs(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            circle cx="12" cy="12" r="9" {}
            polyline points="12,7 12,12 15,14" {}
        }
    }
}

pub fn icon_providers(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            circle cx="12" cy="5" r="2.5" {}
            circle cx="5" cy="19" r="2.5" {}
            circle cx="19" cy="19" r="2.5" {}
            line x1="10.8" y1="7.2" x2="6.2" y2="16.8" {}
            line x1="13.2" y1="7.2" x2="17.8" y2="16.8" {}
            line x1="7.5" y1="19" x2="16.5" y2="19" {}
        }
    }
}

pub fn icon_system(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            rect x="3" y="4" width="18" height="6" rx="1.5" {}
            rect x="3" y="14" width="18" height="6" rx="1.5" {}
            line x1="7" y1="7" x2="7.01" y2="7" {}
            line x1="7" y1="17" x2="7.01" y2="17" {}
        }
    }
}

pub fn icon_settings(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            circle cx="12" cy="12" r="3" {}
            path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" {}
        }
    }
}

pub fn icon_bug(class: &str) -> Html {
    html! {
        svg class=(class) viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" {
            path d="M8 6h8v7a4 4 0 0 1-8 0V6z" {}
            path d="M9 6V4a3 3 0 0 1 6 0v2" {}
            line x1="4" y1="10" x2="8" y2="10" {}
            line x1="16" y1="10" x2="20" y2="10" {}
            line x1="4" y1="15" x2="8.5" y2="14" {}
            line x1="20" y1="15" x2="15.5" y2="14" {}
        }
    }
}
