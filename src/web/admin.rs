//! Admin UI, first-run Argon2 setup, login/logout, CSRF checks, jobs SSE, and system/debug views.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Multipart, Path, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Redirect, Response,
    },
    routing::{get, post},
    Form, Router,
};
use futures::stream::Stream;
use maud::{html, Html};
use serde::Deserialize;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;
use uuid::Uuid;

use crate::app::parse_url_list;
use crate::config::Config;
use crate::index::BundleParts;
use crate::types::{
    BookRecord, IndexStatus, JobMode, JobProgressEvent, JobRecord, JobStage, JobStatus,
    ProviderAdapter, ProviderConfig, SearchHit,
};
use crate::web::auth::{
    admin_password_is_set, build_session_cookie, check_admin_auth, clear_session_cookie,
    constant_time_eq, generate_mcp_token, hash_password, verify_csrf_token, verify_password,
    AdminAuthState, SessionInfo, SessionStore,
};
use crate::web::backend::{AdminBackend, JobTelemetrySnapshot, LibraryBackend, ProviderTestReport};
use crate::web::layout::{
    format_bytes, format_int, icon_arrow_left, icon_book, icon_bug, icon_check, icon_info,
    icon_jobs, icon_providers, icon_settings, icon_system, icon_warning, page_shell,
    render_index_badge, render_topbar, ThemeMode,
};
use crate::web::metrics::WebMetrics;

/// Shared state for Admin handlers.
pub struct AdminState<B> {
    pub config: Config,
    pub backend: Arc<B>,
    pub sessions: Arc<SessionStore>,
    pub metrics: WebMetrics,
}

impl<B> Clone for AdminState<B> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            backend: self.backend.clone(),
            sessions: self.sessions.clone(),
            metrics: self.metrics.clone(),
        }
    }
}

/// Builds the `/admin/*` router.
pub fn router<B>(
    config: Config,
    backend: Arc<B>,
    sessions: Arc<SessionStore>,
    metrics: WebMetrics,
) -> Router
where
    B: AdminBackend + LibraryBackend + 'static,
{
    let state = AdminState {
        config,
        backend,
        sessions,
        metrics,
    };

    Router::new()
        .route("/admin", get(admin_root))
        .route("/admin/setup", get(setup_page::<B>).post(setup_submit::<B>))
        .route("/admin/login", get(login_page::<B>).post(login_submit::<B>))
        .route("/admin/logout", post(logout_submit::<B>))
        .route("/admin/library", get(library_page::<B>))
        .route(
            "/admin/library/{slug}/index",
            post(library_start_index::<B>),
        )
        .route(
            "/admin/library/{slug}/allow-scripts",
            post(library_toggle_scripts::<B>),
        )
        .route(
            "/admin/library/{slug}/export",
            get(library_export_bundle::<B>),
        )
        .route(
            "/admin/library/{slug}/import",
            post(library_import_bundle_for_slug::<B>).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/admin/library/import",
            post(library_import_bundle_selected::<B>).layer(DefaultBodyLimit::disable()),
        )
        .route("/admin/library/{slug}/delete", post(library_delete::<B>))
        .route("/admin/books/add", get(add_book_page::<B>))
        .route(
            "/admin/books/upload",
            post(books_upload::<B>).layer(DefaultBodyLimit::disable()),
        )
        .route("/admin/books/rescan", post(books_rescan::<B>))
        .route("/admin/books/download", post(books_download::<B>))
        .route("/admin/jobs", get(jobs_page::<B>))
        .route("/admin/jobs/{id}", get(job_detail_page::<B>))
        .route("/admin/jobs/{id}/events", get(job_events_sse::<B>))
        .route("/admin/jobs/{id}/log", get(job_log_download::<B>))
        .route("/admin/jobs/{id}/pause", post(job_pause::<B>))
        .route("/admin/jobs/{id}/resume", post(job_resume::<B>))
        .route("/admin/jobs/{id}/cancel", post(job_cancel::<B>))
        .route(
            "/admin/providers",
            get(providers_page::<B>).post(providers_save::<B>),
        )
        .route("/admin/providers/{id}/test", post(providers_test::<B>))
        .route("/admin/providers/{id}/delete", post(providers_delete::<B>))
        .route("/admin/debug", get(debug_page::<B>))
        .route("/admin/system", get(system_page::<B>))
        .route("/admin/settings", get(settings_page::<B>))
        .route("/admin/settings/tokens", post(settings_create_token::<B>))
        .route(
            "/admin/settings/tokens/{id}/revoke",
            post(settings_revoke_token::<B>),
        )
        .route(
            "/admin/settings/reader-auth",
            post(settings_reader_auth::<B>),
        )
        .route("/admin/settings/webhook", post(settings_webhook::<B>))
        .with_state(state)
}

async fn admin_root() -> Redirect {
    Redirect::temporary("/admin/library")
}

// ---------------------------------------------------------------------------
// Auth Gate Helpers
// ---------------------------------------------------------------------------

enum AuthGate {
    Ok(SessionInfo),
    Redirect(Response),
}

async fn require_admin_get<B: AdminBackend>(
    state: &AdminState<B>,
    headers: &HeaderMap,
) -> std::result::Result<AuthGate, Response> {
    match check_admin_auth(
        &state.config,
        state.backend.as_ref(),
        &state.sessions,
        headers,
    )
    .await
    {
        Ok(AdminAuthState::Authenticated(info)) => Ok(AuthGate::Ok(info)),
        Ok(AdminAuthState::SetupRequired) => Ok(AuthGate::Redirect(
            Redirect::to("/admin/setup").into_response(),
        )),
        Ok(AdminAuthState::Unauthenticated) => Ok(AuthGate::Redirect(
            Redirect::to("/admin/login").into_response(),
        )),
        Err(err) => Err((err.status_code(), err.to_string()).into_response()),
    }
}

async fn require_admin_post<B: AdminBackend>(
    state: &AdminState<B>,
    headers: &HeaderMap,
    submitted_csrf: Option<&str>,
) -> std::result::Result<SessionInfo, Response> {
    match check_admin_auth(
        &state.config,
        state.backend.as_ref(),
        &state.sessions,
        headers,
    )
    .await
    {
        Ok(AdminAuthState::SetupRequired) => Err(Redirect::to("/admin/setup").into_response()),
        Ok(AdminAuthState::Unauthenticated) => {
            Err((StatusCode::UNAUTHORIZED, "authentication required").into_response())
        }
        Ok(AdminAuthState::Authenticated(session)) => {
            if !verify_csrf_token(&session, submitted_csrf, headers) {
                return Err(
                    (StatusCode::FORBIDDEN, "invalid or missing CSRF token").into_response()
                );
            }
            Ok(session)
        }
        Err(err) => Err((err.status_code(), err.to_string()).into_response()),
    }
}

// ---------------------------------------------------------------------------
// First-run Setup & Login / Logout
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct SetupForm {
    password: String,
    confirm_password: String,
}

#[derive(Debug, Deserialize)]
struct LoginForm {
    password: String,
}

#[derive(Debug, Deserialize)]
struct CsrfOnlyForm {
    _csrf: Option<String>,
}

async fn setup_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
) -> Response {
    match check_admin_auth(
        &state.config,
        state.backend.as_ref(),
        &state.sessions,
        &headers,
    )
    .await
    {
        Ok(AdminAuthState::Authenticated(_)) => {
            return Redirect::to("/admin/library").into_response()
        }
        Ok(AdminAuthState::Unauthenticated) => return Redirect::to("/admin/login").into_response(),
        Ok(AdminAuthState::SetupRequired) => {}
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    }

    render_setup_form(None).into_response()
}

async fn setup_submit<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    Form(form): Form<SetupForm>,
) -> Response {
    match admin_password_is_set(&state.config, state.backend.as_ref()).await {
        Ok(true) => return Redirect::to("/admin/login").into_response(),
        Ok(false) => {}
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    }

    if form.password != form.confirm_password {
        return (
            StatusCode::BAD_REQUEST,
            render_setup_form(Some("Passwords do not match.")),
        )
            .into_response();
    }

    let hash = match hash_password(&form.password) {
        Ok(h) => h,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                render_setup_form(Some(&err.to_string())),
            )
                .into_response()
        }
    };

    if let Err(err) = state.backend.set_admin_password_hash(&hash).await {
        return (err.status_code(), err.to_string()).into_response();
    }

    let (session_id, _) = state.sessions.create_session().await;
    let mut resp = Redirect::to("/admin/library").into_response();
    if let Ok(cookie) = build_session_cookie(&session_id) {
        resp.headers_mut().insert(header::SET_COOKIE, cookie);
    }
    resp
}

fn render_setup_form(error: Option<&str>) -> Html {
    let body = html! {
        main class="auth-shell" {
            section class="card auth-card stack-lg" {
                div class="stack-xs" {
                    h1 class="type-headline-md" { "Create admin password" }
                    p class="type-body-md text-muted" {
                        "Set an administrator password to secure library management, indexing jobs, and API tokens."
                    }
                }
                @if let Some(msg) = error {
                    div role="alert" class="alert alert-danger" {
                        p class="type-body-md" { (msg) }
                    }
                }
                form method="post" action="/admin/setup" class="form-stack" {
                    div class="form-group" {
                        label for="setup-password" class="form-label" { "Password (at least 8 characters)" }
                        input id="setup-password" name="password" type="password" required minlength="8" class="input";
                    }
                    div class="form-group" {
                        label for="setup-confirm" class="form-label" { "Confirm password" }
                        input id="setup-confirm" name="confirm_password" type="password" required minlength="8" class="input";
                    }
                    button type="submit" class="btn btn-primary" { "Save password & sign in" }
                }
            }
        }
    };
    page_shell(
        "Admin Setup",
        ThemeMode::Auto,
        render_topbar(None, None, false, false),
        body,
        false,
    )
}

async fn login_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
) -> Response {
    match check_admin_auth(
        &state.config,
        state.backend.as_ref(),
        &state.sessions,
        &headers,
    )
    .await
    {
        Ok(AdminAuthState::SetupRequired) => return Redirect::to("/admin/setup").into_response(),
        Ok(AdminAuthState::Authenticated(_)) => {
            return Redirect::to("/admin/library").into_response()
        }
        Ok(AdminAuthState::Unauthenticated) => {}
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    }
    render_login_form(None).into_response()
}

async fn login_submit<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    Form(form): Form<LoginForm>,
) -> Response {
    let valid = match (
        &state.config.admin_password_hash,
        &state.config.admin_password,
    ) {
        (Some(hash), _) if !hash.trim().is_empty() => verify_password(&form.password, hash),
        (_, Some(plain)) if !plain.is_empty() => {
            constant_time_eq(form.password.as_bytes(), plain.as_bytes())
        }
        _ => match state.backend.get_admin_password_hash().await {
            Ok(Some(hash)) => verify_password(&form.password, &hash),
            Ok(None) => return Redirect::to("/admin/setup").into_response(),
            Err(err) => return (err.status_code(), err.to_string()).into_response(),
        },
    };

    if !valid {
        return (
            StatusCode::UNAUTHORIZED,
            render_login_form(Some("Invalid password.")),
        )
            .into_response();
    }

    let (session_id, _) = state.sessions.create_session().await;
    let mut resp = Redirect::to("/admin/library").into_response();
    if let Ok(cookie) = build_session_cookie(&session_id) {
        resp.headers_mut().insert(header::SET_COOKIE, cookie);
    }
    resp
}

fn render_login_form(error: Option<&str>) -> Html {
    let body = html! {
        main class="auth-shell" {
            section class="card auth-card stack-lg" {
                div class="stack-xs" {
                    h1 class="type-headline-md" { "Admin sign in" }
                    p class="type-body-md text-muted" {
                        "Enter the administrator password to manage books, jobs, and providers."
                    }
                }
                @if let Some(msg) = error {
                    div role="alert" class="alert alert-danger" {
                        p class="type-body-md" { (msg) }
                    }
                }
                form method="post" action="/admin/login" class="form-stack" {
                    div class="form-group" {
                        label for="login-password" class="form-label" { "Password" }
                        input id="login-password" name="password" type="password" required class="input";
                    }
                    button type="submit" class="btn btn-primary" { "Sign in" }
                }
            }
        }
    };
    page_shell(
        "Admin Sign In",
        ThemeMode::Auto,
        render_topbar(None, None, false, false),
        body,
        false,
    )
}

async fn logout_submit<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    state.sessions.remove_from_headers(&headers).await;
    let mut resp = Redirect::to("/admin/login").into_response();
    resp.headers_mut()
        .insert(header::SET_COOKIE, clear_session_cookie());
    resp
}

// ---------------------------------------------------------------------------
// Admin Shell Layout
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdminSection {
    Library,
    Jobs,
    Providers,
    Debug,
    System,
    Settings,
}

async fn admin_shell<B: AdminBackend>(
    state: &AdminState<B>,
    session: &SessionInfo,
    title: &str,
    active: AdminSection,
    theme: ThemeMode,
    main_content: Html,
    side_sheet: Option<Html>,
) -> Html {
    let jobs = state.backend.list_jobs().await.unwrap_or_default();
    let active_jobs_count = jobs
        .iter()
        .filter(|j| matches!(j.status, JobStatus::Running | JobStatus::Paused))
        .count();
    let any_paused = jobs.iter().any(|j| j.status == JobStatus::Paused);
    let badge_cls = if any_paused {
        "badge-numeric badge-numeric-warning"
    } else {
        "badge-numeric"
    };

    let nav_link =
        |sec: AdminSection, href: &str, label: &str, icon: Html, badge: Option<usize>| {
            let cls = if active == sec {
                "admin-nav-link admin-nav-link-active"
            } else {
                "admin-nav-link"
            };
            html! {
                a href=(href) class=(cls) {
                    span class="admin-nav-link-inner" {
                        (icon)
                        span class="admin-nav-label" { (label) }
                    }
                    @if let Some(cnt) = badge {
                        @if cnt > 0 {
                            span class=(badge_cls) { (cnt) }
                        }
                    }
                }
            }
        };

    let body = html! {
        div class="admin-shell" {
            aside class="admin-sidebar" {
                nav aria-label="Admin navigation" class="admin-nav" {
                    (nav_link(AdminSection::Library, "/admin/library", "Library", icon_book("icon"), None))
                    (nav_link(AdminSection::Jobs, "/admin/jobs", "Jobs", icon_jobs("icon"), Some(active_jobs_count)))
                    (nav_link(AdminSection::Providers, "/admin/providers", "Providers", icon_providers("icon"), None))
                    (nav_link(AdminSection::Debug, "/admin/debug", "Debug", icon_bug("icon"), None))
                    (nav_link(AdminSection::System, "/admin/system", "System", icon_system("icon"), None))
                    (nav_link(AdminSection::Settings, "/admin/settings", "Settings", icon_settings("icon"), None))
                    form method="post" action="/admin/logout" style="margin-top: var(--gutter-md);" {
                        input type="hidden" name="_csrf" value=(&session.csrf_token);
                        button type="submit" class="btn btn-ghost btn-sm" style="width: 100%; justify-content: flex-start;" {
                            span class="admin-nav-label" { "Sign out" }
                        }
                    }
                }
            }
            div class="admin-workspace" {
                main class="admin-main" {
                    (main_content)
                }
                @if let Some(sheet) = side_sheet {
                    aside class="admin-sheet" {
                        (sheet)
                    }
                }
            }
        }
    };

    page_shell(
        title,
        theme,
        render_topbar(None, None, true, true),
        body,
        false,
    )
}

// ---------------------------------------------------------------------------
// /admin/library
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct LibraryQuery {
    view: Option<String>,
    confirm_delete: Option<String>,
    notice: Option<String>,
    theme: Option<String>,
}

#[derive(Debug, Deserialize)]
struct IndexActionForm {
    _csrf: Option<String>,
    provider_id: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    reindex: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AllowScriptsForm {
    _csrf: Option<String>,
    allow: Option<String>,
}

async fn library_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<LibraryQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    let books = match state.backend.list_books().await {
        Ok(b) => b,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };
    let providers = state.backend.list_providers().await.unwrap_or_default();
    let total_bytes: u64 = books.iter().map(|b| b.size_bytes).sum();
    let indexed_count = books
        .iter()
        .filter(|b| b.index_status != crate::types::IndexStatus::None)
        .count();
    let is_grid = params.view.as_deref() == Some("grid");

    let confirm_delete_info = if let Some(ref slug) = params.confirm_delete {
        let reclaim = state
            .backend
            .estimate_book_reclaim_bytes(slug)
            .await
            .unwrap_or(0);
        Some((slug.clone(), reclaim))
    } else {
        None
    };

    let content = html! {
        div class="admin-page-header" {
            div {
                h1 class="type-headline-lg" { "Library" }
                p class="type-body-md text-muted tabular-nums" {
                    (books.len()) " books · " (format_bytes(total_bytes)) " · " (indexed_count) " indexed"
                }
            }
            div class="cluster" {
                div class="view-toggle" {
                    a href="/admin/library?view=grid" class=(if is_grid { "view-toggle-btn view-toggle-btn-active" } else { "view-toggle-btn" }) aria-label="Grid view" {
                        "Grid"
                    }
                    a href="/admin/library?view=table" class=(if !is_grid { "view-toggle-btn view-toggle-btn-active" } else { "view-toggle-btn" }) aria-label="Table view" {
                        "Table"
                    }
                }
                a href="/admin/books/add" class="btn btn-primary" { "Add book" }
            }
        }

        @if let Some(ref msg) = params.notice {
            div role="status" class="alert alert-info" style="margin-bottom: var(--gutter-md);" {
                div class="alert-content" {
                    (icon_info("icon"))
                    p class="type-body-md" { (msg) }
                }
            }
        }

        @if let Some((ref slug, reclaim_bytes)) = confirm_delete_info {
            div role="alert" class="alert alert-danger" style="margin-bottom: var(--gutter-lg);" {
                div class="alert-content" {
                    (icon_warning("icon-lg"))
                    div {
                        p class="type-body-md font-medium" {
                            "Delete archive \"" (slug) "\" and its indexes?"
                        }
                        p class="type-mono-sm text-muted tabular-nums" {
                            "Space reclaimed: " (format_bytes(reclaim_bytes))
                        }
                    }
                }
                div class="cluster" {
                    a href="/admin/library" class="btn btn-secondary btn-sm" { "Cancel" }
                    form method="post" action=(format!("/admin/library/{}/delete", urlencoding::encode(slug))) {
                        input type="hidden" name="_csrf" value=(&session.csrf_token);
                        button type="submit" class="btn btn-danger-solid btn-sm" { "Confirm delete" }
                    }
                }
            }
        }

        @if books.is_empty() {
            div class="empty-state stack-sm" {
                p class="type-headline-sm" { "No books in catalog" }
                p class="type-body-md text-muted" { "Add a ZIM file to start serving and indexing." }
                div style="margin-top: var(--gutter-md);" {
                    a href="/admin/books/add" class="btn btn-primary" { "Add book" }
                }
            }
        } @else if is_grid {
            div class="library-grid" {
                @for book in &books {
                    (render_admin_book_card(book, &session.csrf_token, &providers))
                }
            }
        } @else {
            div class="table-wrap" {
                table class="table table-relaxed" {
                    thead {
                        tr {
                            th scope="col" { "Book" }
                            th scope="col" { "Snapshot" }
                            th scope="col" class="table-num" { "Size" }
                            th scope="col" class="table-num" { "Articles" }
                            th scope="col" { "Index status" }
                            th scope="col" { "Scripts" }
                            th scope="col" class="table-num" { "Actions" }
                        }
                    }
                    tbody {
                        @for book in &books {
                            @let slug_enc = urlencoding::encode(&book.slug);
                            tr {
                                td {
                                    div {
                                        a href=(format!("/content/{slug_enc}/")) class="type-body-md font-medium" { (&book.title) }
                                        p class="type-label-sm text-muted" { (&book.language) " · " (&book.slug) }
                                    }
                                }
                                td class="type-mono-md text-muted tabular-nums" { (&book.snapshot_date) }
                                td class="table-num text-muted" { (format_bytes(book.size_bytes)) }
                                td class="table-num text-muted" { (format_int(book.article_count)) }
                                td { (render_index_badge(book.index_status)) }
                                td {
                                    form method="post" action=(format!("/admin/library/{slug_enc}/allow-scripts")) {
                                        input type="hidden" name="_csrf" value=(&session.csrf_token);
                                        input type="hidden" name="allow" value=(if book.allow_scripts { "false" } else { "true" });
                                        button type="submit" class="btn btn-secondary btn-sm" {
                                            @if book.allow_scripts { "Allowed" } @else { "Blocked" }
                                        }
                                    }
                                }
                                td class="table-num" {
                                    div class="cluster" style="justify-content: flex-end;" {
                                        form method="post" action=(format!("/admin/library/{slug_enc}/index")) class="cluster" {
                                            input type="hidden" name="_csrf" value=(&session.csrf_token);
                                            @if let Some(first_p) = providers.first() {
                                                input type="hidden" name="provider_id" value=(&first_p.id);
                                            }
                                            @let is_reindex = book.index_status != crate::types::IndexStatus::None;
                                            input type="hidden" name="reindex" value=(if is_reindex { "true" } else { "false" });
                                            select name="mode" aria-label="Indexing mode" class="select" style="width: auto; min-height: 30px; padding: 2px 8px;" {
                                                option value="full" selected { "Full" }
                                                option value="keyword" { "Keyword" }
                                                option value="semantic" { "Semantic" }
                                            }
                                            button type="submit" class="btn btn-secondary btn-sm" {
                                                @if is_reindex { "Reindex" } @else { "Index" }
                                            }
                                        }
                                        @if book.index_status != IndexStatus::None {
                                            a href=(format!("/admin/library/{slug_enc}/export")) class="btn btn-secondary btn-sm" {
                                                "Export"
                                            }
                                        }
                                        a href=(format!("/admin/library?confirm_delete={slug_enc}")) class="btn btn-danger btn-sm" {
                                            "Delete"
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        @if !books.is_empty() {
            section class="card stack-md" style="margin-top: var(--gutter-lg);" {
                div class="card-header" {
                    div {
                        h2 class="type-title-md" { "Import index bundle" }
                        p class="type-body-sm text-muted" {
                            "Upload a portable .tar.zst keyword, semantic, or combined index built on another machine. Complements existing indexes without overwriting the other half."
                        }
                    }
                }
                form method="post" action="/admin/library/import" enctype="multipart/form-data" class="cluster" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    select name="book_slug" required aria-label="Target book" class="select" style="width: auto;" {
                        @for book in &books {
                            option value=(&book.slug) { (&book.title) " (" (&book.slug) ")" }
                        }
                    }
                    input type="file" name="bundle" accept=".tar.zst,.zst" required class="input" style="max-width: 320px;";
                    button type="submit" class="btn btn-secondary btn-sm" { "Import bundle" }
                }
            }
        }
    };

    let markup = admin_shell(
        &state,
        &session,
        "Library — Admin",
        AdminSection::Library,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

fn render_admin_book_card(
    book: &BookRecord,
    csrf_token: &str,
    providers: &[ProviderConfig],
) -> Html {
    let slug_enc = urlencoding::encode(&book.slug);
    let is_reindex = book.index_status != crate::types::IndexStatus::None;

    html! {
        article class="card stack-md" {
            div class="card-header" {
                div {
                    a href=(format!("/content/{slug_enc}/")) class="type-headline-sm" { (&book.title) }
                    p class="type-label-sm text-muted" { (&book.language) " · " (&book.snapshot_date) }
                }
                (render_index_badge(book.index_status))
            }
            p class="type-mono-sm text-muted tabular-nums" {
                (format_bytes(book.size_bytes)) " · " (format_int(book.article_count)) " articles"
            }
            div class="card-footer" {
                form method="post" action=(format!("/admin/library/{slug_enc}/index")) class="cluster" {
                    input type="hidden" name="_csrf" value=(csrf_token);
                    @if let Some(first_p) = providers.first() {
                        input type="hidden" name="provider_id" value=(&first_p.id);
                    }
                    input type="hidden" name="reindex" value=(if is_reindex { "true" } else { "false" });
                    select name="mode" aria-label="Indexing mode" class="select" style="width: auto; min-height: 30px; padding: 2px 8px;" {
                        option value="full" selected { "Full" }
                        option value="keyword" { "Keyword" }
                        option value="semantic" { "Semantic" }
                    }
                    button type="submit" class="btn btn-secondary btn-sm" {
                        @if is_reindex { "Reindex" } @else { "Index" }
                    }
                }
                @if book.index_status != IndexStatus::None {
                    a href=(format!("/admin/library/{slug_enc}/export")) class="btn btn-secondary btn-sm" {
                        "Export"
                    }
                }
                a href=(format!("/admin/library?view=grid&confirm_delete={slug_enc}")) class="btn btn-danger btn-sm" {
                    "Delete"
                }
            }
        }
    }
}

async fn library_start_index<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(slug): Path<String>,
    Form(form): Form<IndexActionForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    let reindex = form.reindex.as_deref() == Some("true");
    let provider = form.provider_id.as_deref().filter(|s| !s.is_empty());
    let mode = match form.mode.as_deref() {
        Some(raw) => match raw.parse::<JobMode>() {
            Ok(m) => m,
            Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
        },
        None => JobMode::Full,
    };

    match state
        .backend
        .start_index_job_with_mode(&slug, provider, mode, reindex)
        .await
    {
        Ok(job) => Redirect::to(&format!("/admin/jobs/{}", job.id)).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn library_toggle_scripts<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(slug): Path<String>,
    Form(form): Form<AllowScriptsForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    let allow = form.allow.as_deref() == Some("true");
    match state.backend.set_allow_scripts(&slug, allow).await {
        Ok(_) => Redirect::to("/admin/library").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ExportBundleQuery {
    parts: Option<String>,
}

async fn library_export_bundle<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(slug): Path<String>,
    Query(params): Query<ExportBundleQuery>,
) -> Response {
    match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(_)) => {}
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    }
    let parts = match params.parts.as_deref() {
        Some(raw) => match raw.parse::<BundleParts>() {
            Ok(p) => p,
            Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
        },
        None => BundleParts::All,
    };

    match state.backend.export_index_bundle_stream(&slug, parts).await {
        Ok(rx) => {
            let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
            let mut resp = (StatusCode::OK, Body::from_stream(stream)).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/zstd"),
            );
            if let Ok(disp) = HeaderValue::from_str(&format!(
                "attachment; filename=\"{slug}-{}-index.tar.zst\"",
                parts.as_str()
            )) {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, disp);
            }
            resp
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn library_import_bundle_for_slug<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(slug): Path<String>,
    multipart: Multipart,
) -> Response {
    handle_library_bundle_import(&state, &headers, Some(slug), multipart).await
}

async fn library_import_bundle_selected<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
    handle_library_bundle_import(&state, &headers, None, multipart).await
}

/// Removes a temporary upload file when the handler returns, on every path.
struct UploadCleanup(std::path::PathBuf);

impl Drop for UploadCleanup {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

async fn handle_library_bundle_import<B: AdminBackend + LibraryBackend>(
    state: &AdminState<B>,
    headers: &HeaderMap,
    path_slug: Option<String>,
    mut multipart: Multipart,
) -> Response {
    use tokio::io::AsyncWriteExt;

    let _ = std::fs::create_dir_all(&state.config.spool_dir);
    let tmp_path = state
        .config
        .spool_dir
        .join(format!(".bundle-upload-{}.tar.zst", Uuid::new_v4()));

    let _cleanup = UploadCleanup(tmp_path.clone());

    let mut csrf_field: Option<String> = None;
    let mut form_slug: Option<String> = path_slug;
    let mut wrote_bundle = false;

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "_csrf" {
            if let Ok(val) = field.text().await {
                csrf_field = Some(val);
            }
        } else if name == "book_slug" && form_slug.is_none() {
            if let Ok(val) = field.text().await {
                let trimmed = val.trim().to_string();
                if !trimmed.is_empty() {
                    form_slug = Some(trimmed);
                }
            }
        } else if name == "bundle" {
            let mut file = match tokio::fs::File::create(&tmp_path).await {
                Ok(f) => f,
                Err(err) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to create upload buffer: {err}"),
                    )
                        .into_response();
                }
            };
            while let Ok(Some(chunk)) = field.chunk().await {
                if let Err(err) = file.write_all(&chunk).await {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to write uploaded bundle: {err}"),
                    )
                        .into_response();
                }
            }
            if let Err(err) = file.flush().await {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to flush uploaded bundle: {err}"),
                )
                    .into_response();
            }
            wrote_bundle = true;
        }
    }

    if let Err(resp) = require_admin_post(state, headers, csrf_field.as_deref()).await {
        return resp;
    }

    let Some(slug) = form_slug else {
        return (StatusCode::BAD_REQUEST, "missing target book slug").into_response();
    };
    if !wrote_bundle {
        return (StatusCode::BAD_REQUEST, "missing bundle file upload").into_response();
    }

    match state
        .backend
        .import_index_bundle_path(&slug, &tmp_path)
        .await
    {
        Ok(report) => {
            let notice = format!(
                "Imported bundle for '{}' (status: {}, tantivy: {}, vectors: {}).",
                report.book_slug,
                report.resulting_status,
                report.imported_tantivy,
                report.imported_vectors
            );
            Redirect::to(&format!(
                "/admin/library?notice={}",
                urlencoding::encode(&notice)
            ))
            .into_response()
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn library_delete<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(slug): Path<String>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.delete_book(&slug).await {
        Ok(report) => {
            let notice = format!(
                "Deleted '{}' and reclaimed {}.",
                report.slug,
                format_bytes(report.bytes_reclaimed)
            );
            Redirect::to(&format!(
                "/admin/library?notice={}",
                urlencoding::encode(&notice)
            ))
            .into_response()
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

// ---------------------------------------------------------------------------
// /admin/books/add
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct AddBookQuery {
    tab: Option<String>,
    q: Option<String>,
    lang: Option<String>,
    notice: Option<String>,
    theme: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpdsDownloadForm {
    _csrf: Option<String>,
    url: String,
    title: Option<String>,
}

async fn add_book_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<AddBookQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    let active_tab = match params.tab.as_deref() {
        Some("upload") => "upload",
        Some("folder") => "folder",
        _ => "catalog",
    };

    let catalog = state
        .backend
        .opds_catalog(params.q.as_deref(), params.lang.as_deref())
        .await
        .unwrap_or_default();

    let tab_cls = |name: &str| {
        if active_tab == name {
            "tab tab-active"
        } else {
            "tab"
        }
    };

    let content = html! {
        div class="stack-lg" {
            div {
                a href="/admin/library" class="type-label-sm cluster" style="margin-bottom: var(--gutter-xs);" {
                    (icon_arrow_left("icon-sm"))
                    span { "Back to Library" }
                }
                h1 class="type-headline-lg" { "Add book" }
            }

            @if let Some(ref msg) = params.notice {
                div role="status" class="alert alert-info" {
                    div class="alert-content" {
                        (icon_info("icon"))
                        p class="type-body-md" { (msg) }
                    }
                }
            }

            div class="tabs" role="tablist" aria-label="Add book sources" {
                a href="/admin/books/add?tab=catalog" class=(tab_cls("catalog")) { "Browse catalog" }
                a href="/admin/books/add?tab=upload" class=(tab_cls("upload")) { "Upload" }
                a href="/admin/books/add?tab=folder" class=(tab_cls("folder")) { "From folder" }
            }

            @if active_tab == "catalog" {
                div class="stack-lg" {
                    form method="post" action="/admin/books/download" class="card form-stack" {
                        input type="hidden" name="_csrf" value=(&session.csrf_token);
                        h2 class="type-title-md" { "Download from Kiwix OPDS / ZIM URL" }
                        div class="form-group" {
                            label for="opds-url" class="form-label" { "ZIM download URL" }
                            input id="opds-url" name="url" type="url" required placeholder="https://download.kiwix.org/zim/wikipedia/..." class="input input-mono";
                        }
                        div class="form-group" {
                            label for="opds-title" class="form-label" { "Display title (optional)" }
                            input id="opds-title" name="title" type="text" placeholder="Wikipedia (English)" class="input";
                        }
                        div {
                            button type="submit" class="btn btn-primary" { "Queue download" }
                        }
                    }

                    @if !catalog.is_empty() {
                        div class="card-list" {
                            @for entry in &catalog {
                                div class="card-list-row split" {
                                    div {
                                        h3 class="type-headline-sm" { (&entry.title) }
                                        p class="type-mono-sm text-muted tabular-nums" {
                                            (&entry.language) " · " (&entry.snapshot_date) " · " (format_bytes(entry.size_bytes))
                                        }
                                    }
                                    form method="post" action="/admin/books/download" {
                                        input type="hidden" name="_csrf" value=(&session.csrf_token);
                                        input type="hidden" name="url" value=(&entry.download_url);
                                        input type="hidden" name="title" value=(&entry.title);
                                        button type="submit" class="btn btn-primary btn-sm" { "Download" }
                                    }
                                }
                            }
                        }
                    }
                }
            } @else if active_tab == "upload" {
                form method="post" action="/admin/books/upload" enctype="multipart/form-data" class="card form-stack" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    h2 class="type-title-md" { "Upload ZIM archive" }
                    div class="dropzone stack-sm" {
                        label for="zim-file" class="form-label" { "Select a .zim file to upload into zims/" }
                        input id="zim-file" name="file" type="file" accept=".zim" required class="input";
                        p class="form-hint" { "Uploaded files are registered in SQLite and ready for indexing." }
                    }
                    div {
                        button type="submit" class="btn btn-primary" { "Upload ZIM" }
                    }
                }
            } @else {
                form method="post" action="/admin/books/rescan" class="card form-stack" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    h2 class="type-title-md" { "Scan local zims/ directory" }
                    p class="type-body-md text-muted" {
                        "Place .zim archives inside "
                        code class="type-mono-sm" { (state.config.zims_dir.display()) }
                        " and trigger a rescan to discover new or updated snapshots."
                    }
                    div {
                        button type="submit" class="btn btn-primary" { "Rescan zims/ folder" }
                    }
                }
            }
        }
    };

    let markup = admin_shell(
        &state,
        &session,
        "Add book — Admin",
        AdminSection::Library,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

async fn books_upload<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    use tokio::io::AsyncWriteExt;

    // The body limit is lifted for this route, so reject anonymous clients from
    // the session cookie before streaming anything to disk. CSRF lives in the
    // body and is checked after the fields are read.
    match check_admin_auth(
        &state.config,
        state.backend.as_ref(),
        &state.sessions,
        &headers,
    )
    .await
    {
        Ok(AdminAuthState::Authenticated(_)) => {}
        Ok(AdminAuthState::SetupRequired) => return Redirect::to("/admin/setup").into_response(),
        Ok(AdminAuthState::Unauthenticated) => {
            return (StatusCode::UNAUTHORIZED, "authentication required").into_response()
        }
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    }

    // Stream into zims_dir so the final move is a rename on the same filesystem.
    if let Err(err) = state.config.ensure_dirs() {
        return (err.status_code(), err.to_string()).into_response();
    }
    let tmp_path = state
        .config
        .zims_dir
        .join(format!(".upload-{}.zim.part", Uuid::new_v4()));
    let _cleanup = UploadCleanup(tmp_path.clone());

    let mut csrf_field: Option<String> = None;
    let mut filename: Option<String> = None;
    let mut wrote_file = false;

    loop {
        let mut field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(err) => {
                return (StatusCode::BAD_REQUEST, format!("invalid upload: {err}")).into_response()
            }
        };
        let name = field.name().unwrap_or("").to_string();
        if name == "_csrf" {
            match field.text().await {
                Ok(text) => csrf_field = Some(text),
                Err(err) => {
                    return (StatusCode::BAD_REQUEST, format!("invalid upload: {err}"))
                        .into_response()
                }
            }
        } else if name == "file" {
            filename = field.file_name().map(str::to_string);
            let mut file = match tokio::fs::File::create(&tmp_path).await {
                Ok(f) => f,
                Err(err) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to create upload buffer: {err}"),
                    )
                        .into_response();
                }
            };
            loop {
                match field.chunk().await {
                    Ok(Some(chunk)) => {
                        if let Err(err) = file.write_all(&chunk).await {
                            return (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("failed to write uploaded ZIM: {err}"),
                            )
                                .into_response();
                        }
                    }
                    Ok(None) => break,
                    Err(err) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            format!("upload interrupted: {err}"),
                        )
                            .into_response()
                    }
                }
            }
            if let Err(err) = file.sync_all().await {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to flush uploaded ZIM: {err}"),
                )
                    .into_response();
            }
            wrote_file = true;
        }
    }

    if let Err(resp) = require_admin_post(&state, &headers, csrf_field.as_deref()).await {
        return resp;
    }

    if !wrote_file {
        return (StatusCode::BAD_REQUEST, "missing uploaded ZIM file").into_response();
    }
    let name = filename.unwrap_or_else(|| "upload.zim".to_string());

    match state.backend.save_uploaded_zim(&name, &tmp_path).await {
        Ok(book) => {
            let notice = format!("Uploaded '{}'.", book.title);
            Redirect::to(&format!(
                "/admin/library?notice={}",
                urlencoding::encode(&notice)
            ))
            .into_response()
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn books_rescan<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.rescan_zims().await {
        Ok(report) => {
            let notice = format!(
                "Rescan complete: {} added, {} updated.",
                report.added.len(),
                report.updated.len()
            );
            Redirect::to(&format!(
                "/admin/library?notice={}",
                urlencoding::encode(&notice)
            ))
            .into_response()
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn books_download<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<OpdsDownloadForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state
        .backend
        .queue_opds_download(&form.url, form.title.as_deref())
        .await
    {
        Ok(job) => Redirect::to(&format!("/admin/jobs/{}", job.id)).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

// ---------------------------------------------------------------------------
// /admin/jobs & /admin/jobs/{id} & SSE
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct JobsQuery {
    theme: Option<String>,
}

async fn jobs_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<JobsQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    let jobs = match state.backend.list_jobs().await {
        Ok(j) => j,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };

    let active: Vec<&JobRecord> = jobs
        .iter()
        .filter(|j| matches!(j.status, JobStatus::Running | JobStatus::Paused))
        .collect();
    let queued: Vec<&JobRecord> = jobs
        .iter()
        .filter(|j| j.status == JobStatus::Queued)
        .collect();
    let history: Vec<&JobRecord> = jobs
        .iter()
        .filter(|j| {
            matches!(
                j.status,
                JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            )
        })
        .collect();

    let content = html! {
        div class="stack-xl" {
            h1 class="type-headline-lg" { "Jobs" }

            section id="jobs-active-section" class="stack-md"
                hx-get=[(!active.is_empty()).then_some("/admin/jobs")]
                hx-trigger=[(!active.is_empty()).then_some("every 5s")]
                hx-select=[(!active.is_empty()).then_some("#jobs-active-section")]
                hx-swap=[(!active.is_empty()).then_some("outerHTML")] {
                h2 class="type-title-md" { "Running & Paused" }
                @if active.is_empty() {
                    p class="type-body-md text-muted" { "No indexing jobs are currently running." }
                } @else {
                    @for job in active {
                        (render_active_job_card(job, &session.csrf_token))
                    }
                }
            }

            section class="stack-md" {
                h2 class="type-title-md" { "Queued" }
                @if queued.is_empty() {
                    p class="type-body-md text-muted" { "Queue is empty." }
                } @else {
                    div class="card-list" {
                        @for job in queued {
                            div class="queue-row" {
                                div {
                                    a href=(format!("/admin/jobs/{}", job.id)) class="type-body-md font-medium" {
                                        "Index · " (&job.book_slug)
                                    }
                                    @if let Some(ref p) = job.provider_id {
                                        span class="type-label-sm text-muted" { " · " (p) }
                                    }
                                }
                                form method="post" action=(format!("/admin/jobs/{}/cancel", job.id)) {
                                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                                    button type="submit" class="btn btn-danger btn-sm" { "Cancel" }
                                }
                            }
                        }
                    }
                }
            }

            section class="stack-md" {
                h2 class="type-title-md" { "History" }
                @if history.is_empty() {
                    p class="type-body-md text-muted" { "No completed jobs yet." }
                } @else {
                    div class="table-wrap" {
                        table class="table" {
                            thead {
                                tr {
                                    th scope="col" { "Book" }
                                    th scope="col" { "Stage" }
                                    th scope="col" { "Result" }
                                    th scope="col" class="table-num" { "Tokens" }
                                    th scope="col" class="table-num" { "Spend" }
                                    th scope="col" class="table-num" { "Log" }
                                }
                            }
                            tbody {
                                @for job in history {
                                    tr {
                                        td {
                                            a href=(format!("/admin/jobs/{}", job.id)) class="type-body-md font-medium" {
                                                (&job.book_slug)
                                            }
                                        }
                                        td class="type-body-md text-muted" { (job.stage.as_str()) }
                                        td { (render_job_status_badge(job.status)) }
                                        td class="table-num text-muted" { (format_int(job.tokens_processed)) }
                                        td class="table-num text-muted" { (format!("${:.2}", job.spend_usd)) }
                                        td class="table-num" {
                                            a href=(format!("/admin/jobs/{}/log", job.id)) class="type-label-sm" { "Download log" }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

    };

    let markup = admin_shell(
        &state,
        &session,
        "Jobs — Admin",
        AdminSection::Jobs,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

fn render_active_job_card(job: &JobRecord, csrf_token: &str) -> Html {
    let snap = JobTelemetrySnapshot::from_job(job.clone());
    let pct_str = format!("{:.1}", snap.percent);
    let bar_pct = progress_percent(job.items_done, job.items_total);
    let stages = [
        (JobStage::Scan, "Scan"),
        (JobStage::KeywordIndex, "Keyword"),
        (JobStage::Embed, "Embed"),
        (JobStage::VectorIndex, "Vector"),
        (JobStage::VerifyActivate, "Activate"),
    ];
    let cur_stage = job.stage.stage_number();
    let bar_cls = if job.status == JobStatus::Paused {
        "progress-bar progress-bar-warning"
    } else {
        "progress-bar"
    };

    html! {
        article class="card stack-md" {
            div class="split" {
                div {
                    a href=(format!("/admin/jobs/{}", job.id)) class="type-headline-sm" {
                        "Indexing · " (&job.book_slug)
                    }
                    p class="type-mono-sm text-muted tabular-nums" {
                        (job.mode.as_str()) " · " (job.stage.as_str()) " stage · " (pct_str) "% · " (job.status.as_str())
                        " · " (format_duration_human(snap.elapsed_secs)) " elapsed"
                    }
                }
                div class="cluster" {
                    @if job.status == JobStatus::Running {
                        form method="post" action=(format!("/admin/jobs/{}/pause", job.id)) {
                            input type="hidden" name="_csrf" value=(csrf_token);
                            button type="submit" class="btn btn-secondary btn-sm" { "Pause" }
                        }
                    } @else if job.status == JobStatus::Paused {
                        form method="post" action=(format!("/admin/jobs/{}/resume", job.id)) {
                            input type="hidden" name="_csrf" value=(csrf_token);
                            button type="submit" class="btn btn-primary btn-sm" { "Resume" }
                        }
                    }
                    form method="post" action=(format!("/admin/jobs/{}/cancel", job.id)) {
                        input type="hidden" name="_csrf" value=(csrf_token);
                        button type="submit" class="btn btn-danger btn-sm" { "Cancel" }
                    }
                }
            }

            div class="stepper-compact" {
                @for (stage, label) in stages {
                    @let num = stage.stage_number();
                    @let (item_cls, dot_cls) = match num.cmp(&cur_stage) {
                        std::cmp::Ordering::Less => ("stepper-compact-item stepper-compact-item-done", "status-dot status-dot-success"),
                        std::cmp::Ordering::Equal => {
                            let d = if job.status == JobStatus::Paused {
                                "status-dot status-dot-warning"
                            } else {
                                "status-dot status-dot-accent"
                            };
                            ("stepper-compact-item stepper-compact-item-active", d)
                        }
                        std::cmp::Ordering::Greater => ("stepper-compact-item", "status-dot status-dot-muted"),
                    };
                    div class=(item_cls) {
                        span class=(dot_cls) {}
                        span { (label) }
                    }
                }
            }

            div class="progress" {
                div class=(bar_cls) style=(format!("width: {bar_pct}%;")) {}
            }

            p class="type-mono-sm text-muted tabular-nums" {
                (format_int(job.items_done)) " / " (format_int(job.items_total)) " items"
                @if snap.chunks_processed > 0 {
                    " · " (format_int(snap.chunks_processed)) " chunks"
                }
                @if snap.total_html_articles > 0 {
                    " · " (format_int(snap.articles_processed)) " / " (format_int(snap.total_html_articles)) " articles"
                }
            }
        }
    }
}

async fn job_detail_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Query(params): Query<JobsQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    let job = match state.backend.get_job(id).await {
        Ok(Some(j)) => j,
        Ok(None) => return (StatusCode::NOT_FOUND, "job not found").into_response(),
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };
    let log_text = state.backend.get_job_log(id).await.unwrap_or_default();
    let mut snap = JobTelemetrySnapshot::from_job(job.clone());
    snap.cost = state.backend.job_cost_breakdown(&job).await;
    let pct = progress_percent(job.items_done, job.items_total);
    let pct_str = format!("{:.1}", snap.percent);
    let stages = [
        (JobStage::Scan, "Scan"),
        (JobStage::KeywordIndex, "Keyword index"),
        (JobStage::Embed, "Embed"),
        (JobStage::VectorIndex, "Vector index"),
        (JobStage::VerifyActivate, "Activate"),
    ];
    let cur_num = job.stage.stage_number();
    let sse_url = format!("/admin/jobs/{}/events", job.id);
    let api_url = format!("/api/jobs/{}", job.id);

    let content = html! {
        div class="stack-xl" {
            @if job.status == JobStatus::Paused {
                div role="alert" class="alert alert-warning" {
                    div class="alert-content" {
                        (icon_warning("icon-lg"))
                        p class="type-body-md font-medium" {
                            "Paused: "
                            (job.last_error.as_deref().unwrap_or("job paused by administrator or backpressure"))
                        }
                    }
                    div class="cluster" {
                        form method="post" action=(format!("/admin/jobs/{}/resume", job.id)) {
                            input type="hidden" name="_csrf" value=(&session.csrf_token);
                            button type="submit" class="btn btn-primary btn-sm" { "Resume" }
                        }
                        a href="/admin/providers" class="btn btn-secondary btn-sm" { "Check provider" }
                    }
                }
            }

            div class="admin-page-header" {
                div class="stack-xs" {
                    div class="cluster" {
                        h1 class="type-headline-md" { "Indexing · " (&job.book_slug) }
                        (render_job_status_badge(job.status))
                        span class="badge badge-neutral" { (job.mode.as_str()) " mode" }
                        span class="badge badge-neutral" id="job-conn-status" { "Connecting…" }
                    }
                    p class="type-mono-sm text-muted tabular-nums" {
                        "Job " (job.id) " · Stage: " (job.stage.as_str())
                        " · Elapsed: " span id="job-elapsed" { (format_duration_human(snap.elapsed_secs)) }
                    }
                }
                div class="cluster" {
                    @if job.status == JobStatus::Running {
                        form method="post" action=(format!("/admin/jobs/{}/pause", job.id)) {
                            input type="hidden" name="_csrf" value=(&session.csrf_token);
                            button type="submit" class="btn btn-secondary btn-sm" { "Pause" }
                        }
                    } @else if job.status == JobStatus::Paused {
                        form method="post" action=(format!("/admin/jobs/{}/resume", job.id)) {
                            input type="hidden" name="_csrf" value=(&session.csrf_token);
                            button type="submit" class="btn btn-primary btn-sm" { "Resume" }
                        }
                    }
                    @if !matches!(job.status, JobStatus::Completed | JobStatus::Cancelled | JobStatus::Failed) {
                        form method="post" action=(format!("/admin/jobs/{}/cancel", job.id)) {
                            input type="hidden" name="_csrf" value=(&session.csrf_token);
                            button type="submit" class="btn btn-danger btn-sm" { "Cancel" }
                        }
                    }
                    a href=(format!("/admin/jobs/{}/log", job.id)) class="btn btn-secondary btn-sm" {
                        "Download log"
                    }
                }
            }

            section class="card" {
                div class="stepper" {
                    @for (stage, label) in stages {
                        @let num = stage.stage_number();
                        @let step_cls = if num < cur_num || (job.status == JobStatus::Completed && num == 5) {
                            "step step-done"
                        } else if num == cur_num {
                            match job.status {
                                JobStatus::Paused => "step step-paused",
                                JobStatus::Failed => "step step-failed",
                                _ => "step step-active",
                            }
                        } else {
                            "step"
                        };
                        div class=(step_cls) {
                            div class="step-circle" {
                                @if step_cls == "step step-done" {
                                    (icon_check("icon-sm"))
                                } @else if num == cur_num {
                                    (pct) "%"
                                } @else {
                                    (num)
                                }
                            }
                            span class="step-label" { (label) }
                            span class="step-meta" {
                                @if step_cls == "step step-done" {
                                    "Done"
                                } @else if num == cur_num {
                                    (job.status.as_str())
                                } @else {
                                    "Pending"
                                }
                            }
                        }
                    }
                }
            }

            section class="card stack-md" id="job-live-panel" data-sse-url=(sse_url) data-api-url=(api_url) {
                div class="split" {
                    span class="type-display-lg tabular-nums" id="job-pct" { (pct_str) "%" }
                    span class="type-label-md text-muted" id="job-stage-label" { (job.stage.as_str()) " stage" }
                }
                div class="progress" {
                    div
                        class=(if job.status == JobStatus::Paused { "progress-bar progress-bar-warning" } else { "progress-bar" })
                        id="job-progress-bar"
                        style=(format!("width: {pct}%;")) {}
                }
                p class="type-mono-md text-muted tabular-nums" id="job-progress-meta" {
                    (format_int(job.items_done)) " / " (format_int(job.items_total)) " items"
                }
                p class="type-mono-sm text-muted tabular-nums" id="job-sub-meta" {
                    "Articles: " (format_int(snap.articles_processed)) " / " (format_int(snap.total_html_articles))
                    " · Chunks: " (format_int(snap.chunks_processed))
                }
            }

            section class="stat-grid" {
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "Throughput" }
                    span class="type-mono-md tabular-nums" id="job-rate" { "—" }
                }
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "Tokens (proc. / est.)" }
                    span class="type-mono-md tabular-nums" id="job-tokens" {
                        (format_int(job.tokens_processed))
                        @if snap.tokens_estimated > 0 {
                            " / ~" (format_int(snap.tokens_estimated))
                        }
                    }
                }
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "Spend / OpenRouter equiv." }
                    span class="type-mono-md tabular-nums" id="job-spend" {
                        @if let Some(ref cost) = snap.cost {
                            @if cost.is_cloud {
                                (format!("${:.4} / ~${:.4}", cost.actual_spend_usd, cost.actual_estimated_usd))
                            } @else {
                                "$0.00 local · " (format!("~${:.4} / ~${:.4} OpenRouter", cost.openrouter_ref_spend_usd, cost.openrouter_ref_estimated_usd))
                            }
                        } @else {
                            (format!("${:.2} / ${:.2}", job.spend_usd, job.estimated_cost_usd))
                        }
                    }
                }
                article class=(if job.error_count > 0 { "stat-card stat-card-warning" } else { "stat-card" }) {
                    span class="type-label-sm text-muted" { "Errors & retries" }
                    span class="type-mono-md tabular-nums" id="job-errors" {
                        (job.retry_count) " retries · " (job.error_count) " failures"
                    }
                }
            }

            p class="type-mono-sm text-muted tabular-nums" id="job-cost-note" {
                @if let Some(ref cost) = snap.cost {
                    (&cost.explanation)
                } @else {
                    "Cost formula: actual_spend = (tokens_processed / 1,000,000) * provider_rate_usd ($0.00 for local models)."
                }
            }

            section class="log-viewer" {
                div class="log-header" {
                    span class="type-label-sm font-medium" { "Job log" }
                    a href=(format!("/admin/jobs/{}/log", job.id)) class="type-label-sm" { "Download" }
                }
                div class="log-body" {
                    @if log_text.trim().is_empty() {
                        p class="log-line text-muted" { "No log entries recorded yet." }
                    } @else {
                        @for line in log_text.lines() {
                            p class="log-line" { (line) }
                        }
                    }
                }
            }

            script {
                (Html::from_already_escaped(r#"
                (function(){
                  var panel = document.getElementById('job-live-panel');
                  if (!panel) return;
                  var apiUrl = panel.getAttribute('data-api-url');
                  var sseUrl = panel.getAttribute('data-sse-url');
                  var connEl = document.getElementById('job-conn-status');
                  var pollTimer = null;

                  function fmtNum(n) {
                    return typeof n === 'number' ? n.toLocaleString() : '0';
                  }
                  function fmtDur(secs) {
                    if (secs == null) return '';
                    var s = Math.max(0, Math.round(secs));
                    var h = Math.floor(s / 3600);
                    var m = Math.floor((s % 3600) / 60);
                    var rem = s % 60;
                    if (h > 0) return h + 'h ' + m + 'm';
                    if (m > 0) return m + 'm ' + rem + 's';
                    return rem + 's';
                  }
                  function applySnapshot(d) {
                    var total = d.items_total || 0;
                    var done = d.items_done || 0;
                    var rawPct = typeof d.percent === 'number' ? d.percent : (total > 0 ? (done * 100 / total) : 0);
                    var clampedPct = Math.min(100, Math.max(0, rawPct));
                    document.getElementById('job-pct').textContent = clampedPct.toFixed(1) + '%';
                    document.getElementById('job-progress-bar').style.width = Math.floor(clampedPct) + '%';
                    document.getElementById('job-stage-label').textContent = d.stage + ' stage';
                    document.getElementById('job-progress-meta').textContent = fmtNum(done) + ' / ' + fmtNum(total) + ' items';
                    document.getElementById('job-sub-meta').textContent = 'Articles: ' + fmtNum(d.articles_processed || 0) + ' / ' + fmtNum(d.total_html_articles || 0) + ' · Chunks: ' + fmtNum(d.chunks_processed || 0);
                    if (typeof d.elapsed_secs === 'number') {
                      document.getElementById('job-elapsed').textContent = fmtDur(d.elapsed_secs);
                    }
                    if (typeof d.rate_per_sec === 'number' && d.rate_per_sec > 0) {
                      var unit = d.rate_unit || '/s';
                      var etaTxt = d.eta_seconds ? (' · ETA ' + fmtDur(d.eta_seconds)) : '';
                      document.getElementById('job-rate').textContent = Math.round(d.rate_per_sec) + ' ' + unit + etaTxt;
                    }
                    var tokTxt = fmtNum(d.tokens_processed || 0);
                    if (d.tokens_estimated > 0) tokTxt += ' / ~' + fmtNum(d.tokens_estimated);
                    document.getElementById('job-tokens').textContent = tokTxt;
                    if (d.cost) {
                      var spendEl = document.getElementById('job-spend');
                      if (spendEl) {
                        spendEl.textContent = d.cost.is_cloud
                          ? ('$' + d.cost.actual_spend_usd.toFixed(4) + ' / ~$' + d.cost.actual_estimated_usd.toFixed(4))
                          : ('$0.00 local · ~$' + d.cost.openrouter_ref_spend_usd.toFixed(4) + ' / ~$' + d.cost.openrouter_ref_estimated_usd.toFixed(4) + ' OpenRouter');
                      }
                      var noteEl = document.getElementById('job-cost-note');
                      if (noteEl && d.cost.explanation) {
                        noteEl.textContent = d.cost.explanation;
                      }
                    }
                    document.getElementById('job-errors').textContent = (d.retry_count || 0) + ' retries · ' + (d.error_count || 0) + ' failures';
                  }
                  function pollOnce() {
                    if (!apiUrl) return;
                    fetch(apiUrl, { credentials: 'same-origin' })
                      .then(function(r) { return r.ok ? r.json() : null; })
                      .then(function(d) { if (d) applySnapshot(d); })
                      .catch(function() {});
                  }
                  function startFallbackPolling() {
                    if (connEl) connEl.textContent = 'Polling fallback';
                    if (!pollTimer) {
                      pollOnce();
                      pollTimer = setInterval(pollOnce, 5000);
                    }
                  }
                  // Safety refresh every 15s even when SSE is connected so proxy stalls never freeze the UI.
                  setInterval(pollOnce, 15000);
                  if (window.EventSource && sseUrl) {
                    var es = new EventSource(sseUrl);
                    es.onopen = function() {
                      if (connEl) connEl.textContent = 'Live (SSE)';
                      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
                    };
                    es.addEventListener('progress', function(ev) {
                      try { applySnapshot(JSON.parse(ev.data)); } catch (_) {}
                    });
                    es.onerror = function() {
                      startFallbackPolling();
                    };
                  } else {
                    startFallbackPolling();
                  }
                })();
                "#.to_string()))
            }
        }
    };

    let markup = admin_shell(
        &state,
        &session,
        &format!("Job {} — Admin", job.book_slug),
        AdminSection::Jobs,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

async fn job_events_sse<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
) -> Response {
    match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(_)) => {}
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    }

    let initial = match state.backend.get_job(id).await {
        Ok(Some(job)) => {
            let snap = JobTelemetrySnapshot::from_job(job);
            Some(JobProgressEvent {
                job_id: snap.job.id,
                book_id: snap.job.book_id,
                book_slug: snap.job.book_slug,
                mode: snap.job.mode,
                stage: snap.job.stage,
                status: snap.job.status,
                items_done: snap.job.items_done,
                items_total: snap.job.items_total,
                rate_per_sec: 0.0,
                eta_seconds: None,
                tokens_processed: snap.job.tokens_processed,
                spend_usd: snap.job.spend_usd,
                error_count: snap.job.error_count,
                retry_count: snap.job.retry_count,
                articles_processed: snap.articles_processed,
                total_html_articles: snap.total_html_articles,
                indexed_articles: snap.indexed_articles,
                chunks_processed: snap.chunks_processed,
                tokens_estimated: snap.tokens_estimated,
                elapsed_secs: snap.elapsed_secs,
                rate_unit: snap.rate_unit,
                message: snap.job.last_error,
                timestamp: snap.job.updated_at,
            })
        }
        Ok(None) => return (StatusCode::NOT_FOUND, "job not found").into_response(),
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };

    let rx = state.backend.subscribe_job_events(id);
    let live = BroadcastStream::new(rx).filter_map(move |item| match item {
        Ok(ev) if ev.job_id == id => Some(Ok::<Event, Infallible>(
            Event::default()
                .event("progress")
                .data(serde_json::to_string(&ev).unwrap_or_default()),
        )),
        _ => None,
    });

    let init_stream = futures::stream::iter(initial.into_iter().map(|ev| {
        Ok::<Event, Infallible>(
            Event::default()
                .event("progress")
                .data(serde_json::to_string(&ev).unwrap_or_default()),
        )
    }));

    let combined: std::pin::Pin<
        Box<dyn Stream<Item = std::result::Result<Event, Infallible>> + Send>,
    > = Box::pin(init_stream.chain(live));

    let mut resp = Sse::new(combined)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

async fn job_log_download<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
) -> Response {
    match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(_)) => {}
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    }

    match state.backend.get_job_log(id).await {
        Ok(text) => {
            let mut resp = (StatusCode::OK, text).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            );
            if let Ok(disp) =
                HeaderValue::from_str(&format!("attachment; filename=\"job-{id}.log\""))
            {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, disp);
            }
            resp
        }
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn job_pause<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.pause_job(id).await {
        Ok(_) => Redirect::to(&format!("/admin/jobs/{id}")).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn job_resume<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.resume_job(id).await {
        Ok(_) => Redirect::to(&format!("/admin/jobs/{id}")).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn job_cancel<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.cancel_job(id).await {
        Ok(_) => Redirect::to(&format!("/admin/jobs/{id}")).into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

fn render_job_status_badge(status: JobStatus) -> Html {
    match status {
        JobStatus::Running => html! { span class="badge badge-semantic" { "Running" } },
        JobStatus::Paused => html! { span class="badge badge-warning" { "Paused" } },
        JobStatus::Queued => html! { span class="badge badge-neutral" { "Queued" } },
        JobStatus::Completed => html! { span class="badge badge-success" { "Completed" } },
        JobStatus::Failed => html! { span class="badge badge-danger" { "Failed" } },
        JobStatus::Cancelled => html! { span class="badge badge-neutral" { "Cancelled" } },
    }
}

fn progress_percent(done: u64, total: u64) -> u64 {
    if total == 0 {
        0
    } else {
        ((done.saturating_mul(100)) / total).min(100)
    }
}

fn format_duration_human(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

// ---------------------------------------------------------------------------
// /admin/providers
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct ProvidersQuery {
    edit: Option<String>,
    notice: Option<String>,
    theme: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ProviderForm {
    _csrf: Option<String>,
    id: Option<String>,
    name: String,
    adapter: String,
    base_url: String,
    #[serde(default)]
    batch_urls: Option<String>,
    model: String,
    dimensions: u32,
    api_key: Option<String>,
    is_cloud: Option<String>,
    query_prefix: Option<String>,
    doc_prefix: Option<String>,
}

async fn providers_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<ProvidersQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };
    let theme = ThemeMode::from_param(params.theme.as_deref());
    render_providers_view(
        &state,
        &session,
        theme,
        params.edit.as_deref(),
        params.notice.as_deref(),
        None,
    )
    .await
}

async fn render_providers_view<B: AdminBackend>(
    state: &AdminState<B>,
    session: &SessionInfo,
    theme: ThemeMode,
    edit_id: Option<&str>,
    notice: Option<&str>,
    test_banner: Option<(&str, ProviderTestReport)>,
) -> Response {
    let providers = match state.backend.list_providers().await {
        Ok(p) => p,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };
    let editing = edit_id.and_then(|id| providers.iter().find(|p| p.id == id));

    let content = html! {
        div class="stack-lg" {
            div class="admin-page-header" {
                div {
                    h1 class="type-headline-lg" { "Providers" }
                    p class="type-body-md text-muted" {
                        "Embedding backends used for semantic indexing and query vectors."
                    }
                }
            }

            @if let Some(msg) = notice {
                div role="status" class="alert alert-info" {
                    div class="alert-content" {
                        (icon_info("icon"))
                        p class="type-body-md" { (msg) }
                    }
                }
            }

            @if let Some((pname, report)) = test_banner {
                @let banner_class = if report.online.is_ok() { "alert alert-success" } else { "alert alert-danger" };
                div role=(if report.online.is_ok() { "status" } else { "alert" }) class=(banner_class) {
                    div class="alert-content stack-sm" {
                        @match &report.online {
                            Ok(tr) => {
                                div class="cluster" {
                                    (icon_check("icon"))
                                    p class="type-mono-sm tabular-nums" {
                                        "Online endpoint OK for " (pname) " (" (&report.online_url) "): model=" (&tr.model)
                                        " · " (tr.dimensions) " dimensions · " (tr.latency_ms) " ms"
                                    }
                                }
                            }
                            Err(err_msg) => {
                                div class="cluster" {
                                    (icon_warning("icon"))
                                    p class="type-body-md" {
                                        "Online endpoint failed for " (pname) " (" (&report.online_url) "): " (err_msg)
                                    }
                                }
                            }
                        }
                        @if !report.batch_endpoints.is_empty() {
                            ul class="type-mono-sm tabular-nums" style="margin: 0; padding-left: 1.25rem;" {
                                @for ep in &report.batch_endpoints {
                                    li {
                                        @if ep.ok {
                                            "Batch OK · " (&ep.url)
                                            @if let Some(ms) = ep.latency_ms {
                                                " · " (ms) " ms"
                                            }
                                            @if let Some(dims) = ep.dimensions {
                                                " · " (dims) " dimensions"
                                            }
                                        } @else {
                                            "Batch offline · " (&ep.url) " — " (ep.error.as_deref().unwrap_or("unavailable"))
                                        }
                                    }
                                }
                            }
                            p class="type-body-sm text-muted" {
                                "Offline batch endpoints are tolerated during indexing; the indexer probes down machines periodically until one recovers."
                            }
                        }
                    }
                }
            }

            @if providers.is_empty() {
                div class="empty-state stack-sm" {
                    p class="type-headline-sm" { "No embedding providers configured" }
                    p class="type-body-md text-muted" {
                        "Add an OpenAI-compatible or Gemini provider using the panel on the right. Keyword search works without a provider."
                    }
                }
            } @else {
                div class="stack-md" {
                    @for p in &providers {
                        @let p_enc = urlencoding::encode(&p.id);
                        article class="card stack-md" {
                            div class="card-header" {
                                div {
                                    h2 class="type-title-md" { (&p.name) }
                                    p class="type-mono-md text-muted" {
                                        (p.adapter.as_str()) " · Online URL: " (&p.base_url)
                                    }
                                    @if p.has_dedicated_batch_urls() {
                                        p class="type-mono-sm text-muted" {
                                            "Batch indexing URLs: " (p.normalized_batch_urls().join(", "))
                                        }
                                    } @else {
                                        p class="type-body-sm text-muted" {
                                            "Batch indexing URLs: Reuses online search URL"
                                        }
                                    }
                                }
                                @if p.is_cloud {
                                    span class="badge badge-warning" { "Cloud" }
                                } @else {
                                    span class="badge badge-neutral" { "Local" }
                                }
                            }
                            p class="type-body-md text-muted tabular-nums" {
                                "Model: " (&p.model) " · " (p.dimensions) " dimensions"
                                @if p.api_key.is_some() {
                                    " · API key configured"
                                }
                            }
                            div class="card-footer" {
                                form method="post" action=(format!("/admin/providers/{p_enc}/test")) {
                                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                                    button type="submit" class="btn btn-secondary btn-sm" { "Test" }
                                }
                                a href=(format!("/admin/providers?edit={p_enc}")) class="btn btn-secondary btn-sm" { "Edit" }
                                form method="post" action=(format!("/admin/providers/{p_enc}/delete")) style="margin-left: auto;" {
                                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                                    button type="submit" class="btn btn-danger btn-sm" { "Remove" }
                                }
                            }
                        }
                    }
                }
            }
        }

    };

    let sheet = html! {
        div class="stack-lg" {
            h2 class="type-headline-md" {
                @if editing.is_some() { "Edit provider" } @else { "Add provider" }
            }
            form method="post" action="/admin/providers" class="form-stack" {
                input type="hidden" name="_csrf" value=(&session.csrf_token);
                @if let Some(ed) = editing {
                    input type="hidden" name="id" value=(&ed.id);
                }
                div class="form-group" {
                    label for="p-name" class="form-label" { "Name" }
                    input id="p-name" name="name" type="text" required value=[editing.map(|e| e.name.as_str())] placeholder="EmbeddingGemma 2" class="input";
                }
                div class="form-group" {
                    label for="p-adapter" class="form-label" { "Adapter" }
                    select id="p-adapter" name="adapter" class="select" {
                        option value="openai_compatible" selected[editing.is_some_and(|e| e.adapter == ProviderAdapter::OpenAiCompatible)] { "OpenAI-compatible" }
                        option value="gemini" selected[editing.is_some_and(|e| e.adapter == ProviderAdapter::Gemini)] { "Gemini API" }
                    }
                }
                div class="form-group" {
                    label for="p-url" class="form-label" { "Online Base URL" }
                    input id="p-url" name="base_url" type="url" required value=[editing.map(|e| e.base_url.as_str())] placeholder="http://127.0.0.1:8080" class="input input-mono";
                }
                div class="form-group" {
                    label for="p-batch-urls" class="form-label" { "Batch indexing URLs (optional)" }
                    textarea id="p-batch-urls" name="batch_urls" rows="3" placeholder="Optional: one URL per line (or comma-separated). Leave empty to reuse the online search URL." class="input input-mono" {
                        (editing.map(|e| e.batch_urls.join("\n")).unwrap_or_default())
                    }
                }
                div class="form-group" {
                    label for="p-model" class="form-label" { "Model" }
                    input id="p-model" name="model" type="text" required value=[editing.map(|e| e.model.as_str())] placeholder="embeddinggemma-2" class="input input-mono";
                }
                div class="form-group" {
                    label for="p-dims" class="form-label" { "Dimensions" }
                    input id="p-dims" name="dimensions" type="number" min="1" required value=(editing.map(|e| e.dimensions).unwrap_or(256)) class="input input-mono tabular-nums";
                }
                div class="form-group" {
                    label for="p-key" class="form-label" { "API Key (optional; never displayed)" }
                    input id="p-key" name="api_key" type="password" placeholder=(if editing.is_some_and(|e| e.api_key.is_some()) { "Leave blank to keep existing key" } else { "sk-..." }) class="input input-mono";
                }
                div class="form-group" {
                    label class="checkbox-label" {
                        input type="checkbox" name="is_cloud" value="true" checked[editing.is_some_and(|e| e.is_cloud)] class="checkbox";
                        span { "Cloud provider (sends chunk text off-host)" }
                    }
                }
                div class="form-group" {
                    label for="p-qprefix" class="form-label" { "Query prefix (optional)" }
                    input id="p-qprefix" name="query_prefix" type="text" value=[editing.and_then(|e| e.query_prefix.as_deref())] class="input input-mono";
                }
                div class="form-group" {
                    label for="p-dprefix" class="form-label" { "Document prefix (optional)" }
                    input id="p-dprefix" name="doc_prefix" type="text" value=[editing.and_then(|e| e.doc_prefix.as_deref())] class="input input-mono";
                }
                div class="cluster" {
                    button type="submit" class="btn btn-primary" { "Save provider" }
                    @if editing.is_some() {
                        a href="/admin/providers" class="btn btn-secondary" { "Cancel" }
                    }
                }
            }
        }
    };

    let markup = admin_shell(
        state,
        session,
        "Providers — Admin",
        AdminSection::Providers,
        theme,
        content,
        Some(sheet),
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

async fn providers_save<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<ProviderForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }

    let adapter = match form.adapter.parse::<ProviderAdapter>() {
        Ok(a) => a,
        Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
    };

    let id = form
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let existing_key = state
        .backend
        .list_providers()
        .await
        .ok()
        .and_then(|list| list.into_iter().find(|p| p.id == id))
        .and_then(|p| p.api_key);

    let api_key = form
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .or(existing_key);

    let batch_urls = form
        .batch_urls
        .as_deref()
        .map(parse_url_list)
        .unwrap_or_default();

    let provider = ProviderConfig {
        id,
        name: form.name.trim().to_string(),
        adapter,
        base_url: form.base_url.trim().to_string(),
        batch_urls,
        model: form.model.trim().to_string(),
        dimensions: form.dimensions,
        api_key,
        is_cloud: form.is_cloud.as_deref() == Some("true"),
        query_prefix: form.query_prefix.filter(|s| !s.is_empty()),
        doc_prefix: form.doc_prefix.filter(|s| !s.is_empty()),
        cost_per_million_tokens: None,
    };

    match state.backend.save_provider(provider).await {
        Ok(_) => Redirect::to("/admin/providers?notice=Provider%20saved.").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn providers_test<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    let session = match require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let providers = match state.backend.list_providers().await {
        Ok(p) => p,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };

    let Some(provider) = providers.into_iter().find(|p| p.id == id) else {
        return (StatusCode::NOT_FOUND, "provider not found").into_response();
    };

    let report = state.backend.test_provider_detailed(&provider).await;
    if report.online.is_err() {
        state
            .metrics
            .embedding_errors_total
            .with_label_values(&[provider.id.as_str()])
            .inc();
    }

    render_providers_view(
        &state,
        &session,
        ThemeMode::Auto,
        None,
        None,
        Some((&provider.name, report)),
    )
    .await
}

async fn providers_delete<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.delete_provider(&id).await {
        Ok(_) => Redirect::to("/admin/providers?notice=Provider%20removed.").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

// ---------------------------------------------------------------------------
// /admin/debug
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct DebugQuery {
    q: Option<String>,
    book: Option<String>,
    k: Option<usize>,
    theme: Option<String>,
}

async fn debug_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<DebugQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    let books = state.backend.list_books().await.unwrap_or_default();
    let q = params.q.as_deref().unwrap_or("").trim().to_string();
    let book = params
        .book
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let k = params.k.unwrap_or(8).clamp(1, 20);

    let comparison = if q.is_empty() {
        None
    } else {
        match state.backend.debug_search(&q, book.as_deref(), k).await {
            Ok(c) => Some(c),
            Err(err) => return (err.status_code(), err.to_string()).into_response(),
        }
    };

    let content = html! {
        div class="stack-xl" {
            div {
                h1 class="type-headline-lg" { "Search debug" }
                p class="type-body-md text-muted" {
                    "Compare keyword vs. hybrid retrieval legs, RRF scores, and re-extracted ZIM chunks."
                }
            }

            form method="get" action="/admin/debug" class="card cluster" {
                input name="q" type="search" value=(&q) placeholder="Debug query…" class="input" style="flex: 1; min-width: 240px;";
                select name="book" aria-label="Book filter" class="select" style="width: 220px;" {
                    option value="" { "All books" }
                    @for b in &books {
                        option value=(&b.slug) selected[book.as_deref() == Some(b.slug.as_str())] { (&b.title) }
                    }
                }
                button type="submit" class="btn btn-primary" { "Compare" }
            }

            @if let Some(cmp) = comparison {
                div class="debug-grid" {
                    section class="card stack-md" {
                        div class="split" {
                            h2 class="type-title-md" { "Keyword (BM25 + Title)" }
                            span class="type-mono-sm text-muted tabular-nums" {
                                (cmp.keyword.hits.len()) " hits · " (cmp.keyword.elapsed_ms) " ms"
                            }
                        }
                        (render_debug_hit_list(&cmp.keyword.hits))
                    }

                    section class="card stack-md" {
                        div class="split" {
                            h2 class="type-title-md" { "Hybrid (Dense + BM25 + Title)" }
                            span class="type-mono-sm text-muted tabular-nums" {
                                (cmp.hybrid.hits.len()) " hits · " (cmp.hybrid.elapsed_ms) " ms"
                            }
                        }
                        @if let Some(reason) = &cmp.hybrid.fallback_reason {
                            p class="type-label-sm text-warning" { "Fallback: " (reason) }
                        }
                        (render_debug_hit_list(&cmp.hybrid.hits))
                    }
                }

                @if !cmp.chunks.is_empty() {
                    section class="stack-md" {
                        h2 class="type-title-md" { "Re-extracted chunk text" }
                        @for ch in &cmp.chunks {
                            div class="card stack-sm" {
                                p class="type-mono-sm text-muted tabular-nums" {
                                    "chunk_id=" (ch.pointer.chunk_id)
                                    " · book=" (ch.pointer.book_id)
                                    " · entry=" (ch.pointer.entry_idx)
                                    " · kind=" (ch.pointer.kind.as_str())
                                    " · tokens=" (ch.pointer.tokens)
                                }
                                p class="type-headline-sm" { (&ch.title) " — " (&ch.section_title) }
                                div class="chunk-preview" { (&ch.text) }
                            }
                        }
                    }
                }
            }
        }

        @if !books.is_empty() {
            section class="card stack-md" style="margin-top: var(--gutter-lg);" {
                div class="card-header" {
                    div {
                        h2 class="type-title-md" { "Import index bundle" }
                        p class="type-body-sm text-muted" {
                            "Upload a portable .tar.zst keyword, semantic, or combined index built on another machine. Complements existing indexes without overwriting the other half."
                        }
                    }
                }
                form method="post" action="/admin/library/import" enctype="multipart/form-data" class="cluster" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    select name="book_slug" required aria-label="Target book" class="select" style="width: auto;" {
                        @for book in &books {
                            option value=(&book.slug) { (&book.title) " (" (&book.slug) ")" }
                        }
                    }
                    input type="file" name="bundle" accept=".tar.zst,.zst" required class="input" style="max-width: 320px;";
                    button type="submit" class="btn btn-secondary btn-sm" { "Import bundle" }
                }
            }
        }
    };

    let markup = admin_shell(
        &state,
        &session,
        "Search debug — Admin",
        AdminSection::Debug,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

fn render_debug_hit_list(hits: &[SearchHit]) -> Html {
    if hits.is_empty() {
        return html! { p class="type-body-md text-muted" { "No hits." } };
    }
    html! {
        div class="card-list" {
            @for (idx, hit) in hits.iter().enumerate() {
                div class="card-list-row stack-xs" {
                    div class="split" {
                        a href=(&hit.url) class="type-body-md font-medium" {
                            "#" (idx + 1) " " (&hit.title) " › " (&hit.section)
                        }
                        span class="type-mono-sm text-muted tabular-nums" {
                            (format!("rrf {:.4}", hit.rrf_score))
                        }
                    }
                    p class="type-mono-sm text-muted tabular-nums" {
                        "dense_rank=" (hit.dense_rank.map(|r| r.to_string()).unwrap_or_else(|| "—".to_string()))
                        " · bm25_rank=" (hit.bm25_rank.map(|r| r.to_string()).unwrap_or_else(|| "—".to_string()))
                        " · title=" (hit.title_matched)
                        " · dense_score=" (hit.dense_score.map(|s| format!("{s:.4}")).unwrap_or_else(|| "—".to_string()))
                    }
                    p class="type-body-md" { (&hit.snippet) }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// /admin/system
// ---------------------------------------------------------------------------

async fn system_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<JobsQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    let sys = match state.backend.system_info().await {
        Ok(s) => s,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };

    let total_zim: u64 = sys.disk_usage.iter().map(|d| d.zim_bytes).sum();
    let total_idx: u64 = sys.disk_usage.iter().map(|d| d.index_bytes).sum();
    let total_spool: u64 = sys.disk_usage.iter().map(|d| d.spool_bytes).sum();

    let content = html! {
        div class="stack-xl" {
            div {
                h1 class="type-headline-lg" { "System" }
                p class="type-mono-sm text-muted tabular-nums" {
                    "Zimtonite v" (&sys.version)
                    @if let Some(rss) = sys.memory_rss_bytes {
                        " · Process RSS " (format_bytes(rss))
                    }
                }
            }

            section class="stat-grid" {
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "ZIM storage" }
                    span class="type-mono-md tabular-nums" { (format_bytes(total_zim)) }
                }
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "Index storage" }
                    span class="type-mono-md tabular-nums" { (format_bytes(total_idx)) }
                }
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "Active spool" }
                    span class="type-mono-md tabular-nums" { (format_bytes(total_spool)) }
                }
                article class="stat-card" {
                    span class="type-label-sm text-muted" { "Prometheus endpoint" }
                    a href="/metrics" class="type-mono-md" { "/metrics" }
                }
            }

            section class="stack-md" {
                h2 class="type-title-md" { "Disk usage per book" }
                @if sys.disk_usage.is_empty() {
                    p class="type-body-md text-muted" { "No books stored on disk." }
                } @else {
                    div class="table-wrap" {
                        table class="table" {
                            thead {
                                tr {
                                    th scope="col" { "Book" }
                                    th scope="col" class="table-num" { "ZIM" }
                                    th scope="col" class="table-num" { "Index" }
                                    th scope="col" class="table-num" { "Spool" }
                                }
                            }
                            tbody {
                                @for row in &sys.disk_usage {
                                    tr {
                                        td { (&row.title) }
                                        td class="table-num text-muted" { (format_bytes(row.zim_bytes)) }
                                        td class="table-num text-muted" { (format_bytes(row.index_bytes)) }
                                        td class="table-num text-muted" { (format_bytes(row.spool_bytes)) }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            section class="stack-md" {
                h2 class="type-title-md" { "Provider health" }
                @if sys.providers.is_empty() {
                    p class="type-body-md text-muted" { "No external embedding providers configured." }
                } @else {
                    div class="card-list" {
                        @for p in &sys.providers {
                            div class="card-list-row split" {
                                div class="cluster" {
                                    span class=(if p.healthy { "status-dot status-dot-success" } else { "status-dot status-dot-danger" }) {}
                                    span class="type-body-md font-medium" { (&p.name) }
                                    span class="type-mono-sm text-muted" { (&p.model) }
                                }
                                span class="type-mono-sm text-muted tabular-nums" {
                                    @if let Some(ms) = p.latency_ms {
                                        (ms) " ms"
                                    } @else if let Some(ref msg) = p.message {
                                        (msg)
                                    } @else if p.healthy {
                                        "healthy"
                                    } @else {
                                        "unreachable"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

    };

    let markup = admin_shell(
        &state,
        &session,
        "System — Admin",
        AdminSection::System,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

// ---------------------------------------------------------------------------
// /admin/settings
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct SettingsQuery {
    notice: Option<String>,
    theme: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CreateTokenForm {
    _csrf: Option<String>,
    name: String,
}

#[derive(Debug, Deserialize)]
struct ReaderAuthForm {
    _csrf: Option<String>,
    require_auth: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WebhookForm {
    _csrf: Option<String>,
    webhook_url: String,
}

async fn settings_page<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Query(params): Query<SettingsQuery>,
) -> Response {
    let session = match require_admin_get(&state, &headers).await {
        Ok(AuthGate::Ok(s)) => s,
        Ok(AuthGate::Redirect(r)) => return r,
        Err(r) => return r,
    };

    let theme = ThemeMode::from_param(params.theme.as_deref());
    render_settings_view(&state, &session, theme, params.notice.as_deref(), None).await
}

async fn render_settings_view<B: AdminBackend>(
    state: &AdminState<B>,
    session: &SessionInfo,
    theme: ThemeMode,
    notice: Option<&str>,
    created_plaintext_token: Option<&str>,
) -> Response {
    let tokens = state.backend.list_mcp_tokens().await.unwrap_or_default();
    let reader_auth = state.backend.reader_require_auth().await.unwrap_or(false);
    let webhook = state.backend.webhook_url().await.unwrap_or(None);

    let content = html! {
        div class="stack-xl" {
            h1 class="type-headline-lg" { "Settings" }

            @if let Some(msg) = notice {
                div role="status" class="alert alert-info" {
                    div class="alert-content" {
                        (icon_info("icon"))
                        p class="type-body-md" { (msg) }
                    }
                }
            }

            @if let Some(token) = created_plaintext_token {
                div role="status" class="alert alert-success" {
                    div class="stack-xs" {
                        p class="type-body-md font-medium" {
                            "New MCP API token created (copy now — it will not be shown again):"
                        }
                        code class="type-mono-md" { (token) }
                    }
                }
            }

            section class="card stack-md" {
                h2 class="type-title-md" { "MCP API tokens" }
                p class="type-body-md text-muted" {
                    "Clients connecting to /mcp must authenticate with Authorization: Bearer <token>."
                }
                form method="post" action="/admin/settings/tokens" class="cluster" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    input name="name" type="text" required placeholder="Token label (e.g. Claude Desktop)" class="input" style="max-width: 320px;";
                    button type="submit" class="btn btn-primary" { "Create token" }
                }

                @if !tokens.is_empty() {
                    div class="table-wrap" {
                        table class="table" {
                            thead {
                                tr {
                                    th scope="col" { "Name" }
                                    th scope="col" { "Prefix" }
                                    th scope="col" class="table-num" { "Action" }
                                }
                            }
                            tbody {
                                @for tok in &tokens {
                                    @let id_enc = urlencoding::encode(&tok.id);
                                    tr {
                                        td { (&tok.name) }
                                        td class="type-mono-sm text-muted" { (&tok.prefix) "…" }
                                        td class="table-num" {
                                            form method="post" action=(format!("/admin/settings/tokens/{id_enc}/revoke")) {
                                                input type="hidden" name="_csrf" value=(&session.csrf_token);
                                                button type="submit" class="btn btn-danger btn-sm" { "Revoke" }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            section class="card stack-md" {
                h2 class="type-title-md" { "Reader access control" }
                form method="post" action="/admin/settings/reader-auth" class="form-stack" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    label class="checkbox-label" {
                        input type="checkbox" name="require_auth" value="true" checked[reader_auth] class="checkbox";
                        span { "Require administrator login for reader pages (/, /search, /content/*)" }
                    }
                    div {
                        button type="submit" class="btn btn-secondary" { "Save access setting" }
                    }
                }
            }

            section class="card stack-md" {
                h2 class="type-title-md" { "Job notification webhook" }
                form method="post" action="/admin/settings/webhook" class="form-stack" {
                    input type="hidden" name="_csrf" value=(&session.csrf_token);
                    div class="form-group" {
                        label for="webhook-url" class="form-label" { "Webhook URL (optional)" }
                        input id="webhook-url" name="webhook_url" type="url" value=[webhook.as_deref()] placeholder="https://ntfy.sh/zimtonite-alerts" class="input input-mono";
                    }
                    div {
                        button type="submit" class="btn btn-secondary" { "Save webhook" }
                    }
                }
            }
        }
    };

    let markup = admin_shell(
        state,
        session,
        "Settings — Admin",
        AdminSection::Settings,
        theme,
        content,
        None,
    )
    .await;
    (StatusCode::OK, markup).into_response()
}

async fn settings_create_token<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<CreateTokenForm>,
) -> Response {
    let session = match require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let (plaintext, prefix, hash) = match generate_mcp_token() {
        Ok(v) => v,
        Err(err) => return (err.status_code(), err.to_string()).into_response(),
    };

    if let Err(err) = state
        .backend
        .create_mcp_token(form.name.trim(), &hash, &prefix)
        .await
    {
        return (err.status_code(), err.to_string()).into_response();
    }

    render_settings_view(&state, &session, ThemeMode::Auto, None, Some(&plaintext)).await
}

async fn settings_revoke_token<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Form(form): Form<CsrfOnlyForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    match state.backend.revoke_mcp_token(&id).await {
        Ok(_) => Redirect::to("/admin/settings?notice=Token%20revoked.").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn settings_reader_auth<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<ReaderAuthForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    let required = form.require_auth.as_deref() == Some("true");
    match state.backend.set_reader_require_auth(required).await {
        Ok(_) => Redirect::to("/admin/settings?notice=Reader%20auth%20updated.").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

async fn settings_webhook<B: AdminBackend + LibraryBackend>(
    State(state): State<AdminState<B>>,
    headers: HeaderMap,
    Form(form): Form<WebhookForm>,
) -> Response {
    if let Err(resp) = require_admin_post(&state, &headers, form._csrf.as_deref()).await {
        return resp;
    }
    let trimmed = form.webhook_url.trim();
    let val = (!trimmed.is_empty()).then_some(trimmed);
    match state.backend.set_webhook_url(val).await {
        Ok(_) => Redirect::to("/admin/settings?notice=Webhook%20updated.").into_response(),
        Err(err) => (err.status_code(), err.to_string()).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::ProviderTestResult;
    use crate::types::{SearchMode, SearchQuery, SearchResponse};
    use crate::web::auth::SESSION_COOKIE_NAME;
    use crate::web::backend::{
        ContentEntry, DebugSearchComparison, DeleteBookReport, McpTokenRecord, RescanReport,
        SystemInfo,
    };
    use crate::web::build_app_router;
    use async_trait::async_trait;
    use axum::body::Body;
    use http::Request;
    use tokio::sync::{broadcast, Mutex};
    use tower::ServiceExt;

    struct MockAdminBackend {
        password_hash: Mutex<Option<String>>,
        reader_auth: Mutex<bool>,
        webhook: Mutex<Option<String>>,
        tokens: Mutex<Vec<(McpTokenRecord, String)>>,
        books: Mutex<Vec<BookRecord>>,
        jobs: Mutex<Vec<JobRecord>>,
        providers: Mutex<Vec<ProviderConfig>>,
        uploads: Mutex<Vec<(String, u64)>>,
        tx: broadcast::Sender<JobProgressEvent>,
    }

    impl MockAdminBackend {
        fn new(password_hash: Option<String>) -> Self {
            let (tx, _) = broadcast::channel(16);
            Self {
                password_hash: Mutex::new(password_hash),
                reader_auth: Mutex::new(false),
                webhook: Mutex::new(None),
                tokens: Mutex::new(Vec::new()),
                books: Mutex::new(Vec::new()),
                jobs: Mutex::new(Vec::new()),
                providers: Mutex::new(Vec::new()),
                uploads: Mutex::new(Vec::new()),
                tx,
            }
        }
    }

    #[async_trait]
    impl crate::web::backend::ContentBackend for MockAdminBackend {
        async fn get_book(&self, slug: &str) -> crate::error::Result<Option<BookRecord>> {
            Ok(self
                .books
                .lock()
                .await
                .iter()
                .find(|b| b.slug == slug)
                .cloned())
        }
        async fn main_page_url(&self, _slug: &str) -> crate::error::Result<Option<String>> {
            Ok(None)
        }
        async fn random_article_url(&self, _slug: &str) -> crate::error::Result<Option<String>> {
            Ok(None)
        }
        async fn get_entry(
            &self,
            _slug: &str,
            _path: &str,
        ) -> crate::error::Result<Option<ContentEntry>> {
            Ok(None)
        }
    }

    #[async_trait]
    impl LibraryBackend for MockAdminBackend {
        async fn list_books(&self) -> crate::error::Result<Vec<BookRecord>> {
            Ok(self.books.lock().await.clone())
        }
        async fn get_book(&self, slug: &str) -> crate::error::Result<Option<BookRecord>> {
            Ok(self
                .books
                .lock()
                .await
                .iter()
                .find(|b| b.slug == slug)
                .cloned())
        }
        async fn search(&self, query: &SearchQuery) -> crate::error::Result<SearchResponse> {
            Ok(SearchResponse {
                hits: Vec::new(),
                mode_used: query.mode,
                fallback_reason: None,
                elapsed_ms: 5,
            })
        }
    }

    #[async_trait]
    impl AdminBackend for MockAdminBackend {
        async fn get_admin_password_hash(&self) -> crate::error::Result<Option<String>> {
            Ok(self.password_hash.lock().await.clone())
        }
        async fn set_admin_password_hash(&self, hash: &str) -> crate::error::Result<()> {
            *self.password_hash.lock().await = Some(hash.to_string());
            Ok(())
        }
        async fn reader_require_auth(&self) -> crate::error::Result<bool> {
            Ok(*self.reader_auth.lock().await)
        }
        async fn set_reader_require_auth(&self, required: bool) -> crate::error::Result<()> {
            *self.reader_auth.lock().await = required;
            Ok(())
        }
        async fn webhook_url(&self) -> crate::error::Result<Option<String>> {
            Ok(self.webhook.lock().await.clone())
        }
        async fn set_webhook_url(&self, url: Option<&str>) -> crate::error::Result<()> {
            *self.webhook.lock().await = url.map(str::to_string);
            Ok(())
        }
        async fn list_mcp_tokens(&self) -> crate::error::Result<Vec<McpTokenRecord>> {
            Ok(self
                .tokens
                .lock()
                .await
                .iter()
                .map(|(r, _)| r.clone())
                .collect())
        }
        async fn create_mcp_token(
            &self,
            name: &str,
            token_hash: &str,
            prefix: &str,
        ) -> crate::error::Result<McpTokenRecord> {
            let rec = McpTokenRecord {
                id: Uuid::new_v4().to_string(),
                name: name.to_string(),
                prefix: prefix.to_string(),
                created_at: chrono::Utc::now(),
                last_used_at: None,
            };
            self.tokens
                .lock()
                .await
                .push((rec.clone(), token_hash.to_string()));
            Ok(rec)
        }
        async fn revoke_mcp_token(&self, id: &str) -> crate::error::Result<bool> {
            let mut guard = self.tokens.lock().await;
            let len = guard.len();
            guard.retain(|(r, _)| r.id != id);
            Ok(guard.len() < len)
        }
        async fn verify_mcp_token_hash(&self, token_hash: &str) -> crate::error::Result<bool> {
            Ok(self
                .tokens
                .lock()
                .await
                .iter()
                .any(|(_, h)| h == token_hash))
        }
        async fn set_allow_scripts(
            &self,
            slug: &str,
            _allow: bool,
        ) -> crate::error::Result<BookRecord> {
            Err(crate::error::ZimtoniteError::NotFound(slug.to_string()))
        }
        async fn start_index_job(
            &self,
            slug: &str,
            _provider_id: Option<&str>,
            _reindex: bool,
        ) -> crate::error::Result<JobRecord> {
            Err(crate::error::ZimtoniteError::NotFound(slug.to_string()))
        }
        async fn delete_book(&self, slug: &str) -> crate::error::Result<DeleteBookReport> {
            Ok(DeleteBookReport {
                slug: slug.to_string(),
                bytes_reclaimed: 1024,
            })
        }
        async fn estimate_book_reclaim_bytes(&self, _slug: &str) -> crate::error::Result<u64> {
            Ok(1024)
        }
        async fn rescan_zims(&self) -> crate::error::Result<RescanReport> {
            Ok(RescanReport {
                added: Vec::new(),
                updated: Vec::new(),
            })
        }
        async fn save_uploaded_zim(
            &self,
            filename: &str,
            upload_path: &std::path::Path,
        ) -> crate::error::Result<BookRecord> {
            let size = std::fs::metadata(upload_path)?.len();
            self.uploads.lock().await.push((filename.to_string(), size));
            Err(crate::error::ZimtoniteError::Validation(
                "mock does not register books".to_string(),
            ))
        }
        async fn queue_opds_download(
            &self,
            _url: &str,
            _title: Option<&str>,
        ) -> crate::error::Result<JobRecord> {
            Err(crate::error::ZimtoniteError::Internal("unused".to_string()))
        }
        async fn list_jobs(&self) -> crate::error::Result<Vec<JobRecord>> {
            Ok(self.jobs.lock().await.clone())
        }
        async fn get_job(&self, id: Uuid) -> crate::error::Result<Option<JobRecord>> {
            Ok(self.jobs.lock().await.iter().find(|j| j.id == id).cloned())
        }
        async fn pause_job(&self, id: Uuid) -> crate::error::Result<JobRecord> {
            Err(crate::error::ZimtoniteError::NotFound(id.to_string()))
        }
        async fn resume_job(&self, id: Uuid) -> crate::error::Result<JobRecord> {
            Err(crate::error::ZimtoniteError::NotFound(id.to_string()))
        }
        async fn cancel_job(&self, id: Uuid) -> crate::error::Result<JobRecord> {
            Err(crate::error::ZimtoniteError::NotFound(id.to_string()))
        }
        async fn get_job_log(&self, _id: Uuid) -> crate::error::Result<String> {
            Ok(String::new())
        }
        fn subscribe_job_events(&self, _id: Uuid) -> broadcast::Receiver<JobProgressEvent> {
            self.tx.subscribe()
        }
        async fn list_providers(&self) -> crate::error::Result<Vec<ProviderConfig>> {
            Ok(self.providers.lock().await.clone())
        }
        async fn save_provider(
            &self,
            provider: ProviderConfig,
        ) -> crate::error::Result<ProviderConfig> {
            let mut guard = self.providers.lock().await;
            guard.retain(|p| p.id != provider.id);
            guard.push(provider.clone());
            Ok(provider)
        }
        async fn delete_provider(&self, id: &str) -> crate::error::Result<bool> {
            let mut guard = self.providers.lock().await;
            let len = guard.len();
            guard.retain(|p| p.id != id);
            Ok(guard.len() < len)
        }
        async fn test_provider(
            &self,
            provider: &ProviderConfig,
        ) -> crate::error::Result<ProviderTestResult> {
            Ok(ProviderTestResult {
                reachable: true,
                model: provider.model.clone(),
                dimensions: provider.dimensions,
                latency_ms: 42,
            })
        }
        async fn debug_search(
            &self,
            _query: &str,
            _book: Option<&str>,
            _k: usize,
        ) -> crate::error::Result<DebugSearchComparison> {
            Ok(DebugSearchComparison {
                keyword: SearchResponse {
                    hits: Vec::new(),
                    mode_used: SearchMode::Keyword,
                    fallback_reason: None,
                    elapsed_ms: 1,
                },
                hybrid: SearchResponse {
                    hits: Vec::new(),
                    mode_used: SearchMode::Hybrid,
                    fallback_reason: None,
                    elapsed_ms: 2,
                },
                chunks: Vec::new(),
            })
        }
        async fn system_info(&self) -> crate::error::Result<SystemInfo> {
            Ok(SystemInfo {
                version: "0.1.0".to_string(),
                memory_rss_bytes: Some(10_000_000),
                disk_usage: Vec::new(),
                providers: Vec::new(),
            })
        }
    }

    #[tokio::test]
    async fn first_run_redirects_admin_to_setup_and_sets_argon2_password() {
        let cfg = Config::with_data_dir(".").expect("cfg");
        let backend = Arc::new(MockAdminBackend::new(None));
        let app = build_app_router(cfg, backend.clone());

        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/admin/library")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(res.status(), StatusCode::SEE_OTHER);
        assert_eq!(res.headers().get(header::LOCATION).unwrap(), "/admin/setup");

        let setup_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/setup")
                    .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                    .body(Body::from(
                        "password=correct-horse&confirm_password=correct-horse",
                    ))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(setup_res.status(), StatusCode::SEE_OTHER);
        assert_eq!(
            setup_res.headers().get(header::LOCATION).unwrap(),
            "/admin/library"
        );

        let set_cookie = setup_res
            .headers()
            .get(header::SET_COOKIE)
            .expect("cookie")
            .to_str()
            .expect("str");
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Lax"));

        let stored_hash = backend
            .get_admin_password_hash()
            .await
            .expect("hash")
            .expect("some");
        assert!(stored_hash.starts_with("$argon2"));
    }

    #[tokio::test]
    async fn zim_upload_streams_files_past_default_body_limit() {
        let dir = tempfile::TempDir::new().expect("tmp");
        let cfg = Config::with_data_dir(dir.path()).expect("cfg");
        let hash = hash_password("admin-pass-123").expect("hash");
        let backend = Arc::new(MockAdminBackend::new(Some(hash)));
        let sessions = Arc::new(SessionStore::default());
        let (sid, csrf) = sessions.create_session().await;
        let app = router(cfg.clone(), backend.clone(), sessions, WebMetrics::new());

        // Larger than axum's 2 MB default body limit.
        let payload = vec![0x5a_u8; 3 * 1024 * 1024];
        let boundary = "zt-test-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"_csrf\"\r\n\r\n{csrf}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.zim\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&payload);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let content_type = format!("multipart/form-data; boundary={boundary}");

        let anon = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/books/upload")
                    .header(header::CONTENT_TYPE, &content_type)
                    .body(Body::from(body.clone()))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(anon.status(), StatusCode::UNAUTHORIZED);

        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/books/upload")
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .header(header::CONTENT_TYPE, &content_type)
                    .body(Body::from(body))
                    .expect("req"),
            )
            .await
            .expect("resp");
        // The mock rejects registration, but only after receiving the whole file.
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let uploads = backend.uploads.lock().await.clone();
        assert_eq!(uploads, vec![("big.zim".to_string(), payload.len() as u64)]);

        // The temporary upload buffer is cleaned up.
        let leftovers: Vec<_> = std::fs::read_dir(&cfg.zims_dir)
            .expect("zims dir")
            .filter_map(|e| e.ok())
            .collect();
        assert!(leftovers.is_empty());
    }

    #[tokio::test]
    async fn rejects_admin_post_without_csrf_token_and_allows_valid_csrf() {
        let cfg = Config::with_data_dir(".").expect("cfg");
        let hash = hash_password("admin-pass-123").expect("hash");
        let backend = Arc::new(MockAdminBackend::new(Some(hash)));
        let sessions = Arc::new(SessionStore::default());
        let (sid, csrf) = sessions.create_session().await;
        let metrics = WebMetrics::new();
        let app = router(cfg, backend.clone(), sessions, metrics);

        let missing_csrf = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/settings/reader-auth")
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                    .body(Body::from("require_auth=true"))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(missing_csrf.status(), StatusCode::FORBIDDEN);

        let valid_csrf = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/settings/reader-auth")
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                    .body(Body::from(format!("_csrf={csrf}&require_auth=true")))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(valid_csrf.status(), StatusCode::SEE_OTHER);
        assert!(backend.reader_require_auth().await.expect("flag"));
    }

    #[tokio::test]
    async fn serves_prometheus_metrics_and_json_health() {
        let cfg = Config::with_data_dir(".").expect("cfg");
        let backend = Arc::new(MockAdminBackend::new(Some("hash".to_string())));
        let app = build_app_router(cfg, backend);

        let health_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(health_res.status(), StatusCode::OK);

        let metrics_res = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(metrics_res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(metrics_res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let text = std::str::from_utf8(&body).expect("utf8");
        assert!(text.contains("zimtonite_http_requests_total"));
        assert!(text.contains("zimtonite_jobs_active"));
    }

    #[tokio::test]
    async fn saves_and_renders_provider_batch_urls() {
        let cfg = Config::with_data_dir(".").expect("cfg");
        let hash = hash_password("secret-pw").expect("hash");
        let backend = Arc::new(MockAdminBackend::new(Some(hash)));
        let sessions = Arc::new(SessionStore::default());
        let (sid, csrf) = sessions.create_session().await;
        let metrics = WebMetrics::new();
        let app = router(cfg, backend.clone(), sessions, metrics);

        let form_body = format!(
            "_csrf={csrf}&name=Cluster+Embed&adapter=openai_compatible\
             &base_url=http%3A%2F%2Fonline-svc%3A11434%2Fv1\
             &batch_urls=http%3A%2F%2Fgpu1%3A11434%2Fv1%0D%0Ahttp%3A%2F%2Fgpu2%3A11434%2Fv1\
             &model=embeddinggemma&dimensions=256"
        );
        let save_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/providers")
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                    .body(Body::from(form_body))
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(save_res.status(), StatusCode::SEE_OTHER);

        let saved = backend.list_providers().await.expect("list");
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].base_url, "http://online-svc:11434/v1");
        assert_eq!(
            saved[0].batch_urls,
            vec![
                "http://gpu1:11434/v1".to_string(),
                "http://gpu2:11434/v1".to_string(),
            ]
        );

        let page_res = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/admin/providers")
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(page_res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(page_res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let html = std::str::from_utf8(&bytes).expect("utf8");
        assert!(html.contains("Online URL: http://online-svc:11434/v1"));
        assert!(html.contains("Batch indexing URLs: http://gpu1:11434/v1, http://gpu2:11434/v1"));
    }

    #[tokio::test]
    async fn api_job_detail_metrics_and_sse_headers_work() {
        let cfg = Config::with_data_dir(".").expect("cfg");
        let hash = hash_password("secret-pw").expect("hash");
        let backend = Arc::new(MockAdminBackend::new(Some(hash)));
        let job_id = Uuid::new_v4();
        backend.jobs.lock().await.push(JobRecord {
            id: job_id,
            book_id: 1,
            book_slug: "wiki_en".to_string(),
            mode: JobMode::KeywordOnly,
            provider_id: None,
            stage: JobStage::KeywordIndex,
            status: JobStatus::Running,
            items_done: 181_000,
            items_total: 30_000_000,
            tokens_processed: 4_500_000,
            estimated_cost_usd: 0.0,
            spend_usd: 0.0,
            error_count: 0,
            retry_count: 0,
            last_error: None,
            checkpoint: Some(
                serde_json::json!({
                    "articles_processed": 95_000,
                    "total_html_articles": 7_100_000,
                    "indexed_articles": 94_000,
                    "chunks_spooled": 612_000,
                    "tokens_estimated": 200_000_000
                })
                .to_string(),
            ),
            created_at: chrono::Utc::now() - chrono::Duration::seconds(120),
            updated_at: chrono::Utc::now(),
            completed_at: None,
        });

        let sessions = Arc::new(SessionStore::default());
        let (sid, _csrf) = sessions.create_session().await;
        let metrics = WebMetrics::new();
        let app = axum::Router::new()
            .merge(crate::web::api::router(
                backend.clone(),
                metrics.clone(),
                cfg.clone(),
                sessions.clone(),
            ))
            .merge(crate::web::metrics::router(
                backend.clone(),
                metrics.clone(),
            ))
            .merge(router(cfg, backend, sessions, metrics));

        for uri in ["/api/jobs".to_string(), format!("/api/jobs/{job_id}")] {
            let anon_res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(uri)
                        .body(Body::empty())
                        .expect("req"),
                )
                .await
                .expect("resp");
            assert_eq!(anon_res.status(), StatusCode::UNAUTHORIZED);
        }

        let api_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}"))
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(api_res.status(), StatusCode::OK);
        let api_bytes = axum::body::to_bytes(api_res.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let json: serde_json::Value = serde_json::from_slice(&api_bytes).expect("json");
        assert_eq!(json["book_slug"], "wiki_en");
        assert_eq!(json["mode"], "keyword_only");
        assert_eq!(json["chunks_processed"], 612_000);
        assert_eq!(json["articles_processed"], 95_000);

        let metrics_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(metrics_res.status(), StatusCode::OK);
        let metrics_text = String::from_utf8(
            axum::body::to_bytes(metrics_res.into_body(), usize::MAX)
                .await
                .expect("bytes")
                .to_vec(),
        )
        .expect("utf8");
        assert!(metrics_text.contains("zimtonite_job_items_done"));
        assert!(metrics_text.contains("zimtonite_job_chunks_processed"));
        assert!(metrics_text.contains("book=\"wiki_en\""));

        let sse_res = app
            .oneshot(
                Request::builder()
                    .uri(format!("/admin/jobs/{job_id}/events"))
                    .header(header::COOKIE, format!("{SESSION_COOKIE_NAME}={sid}"))
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("resp");
        assert_eq!(sse_res.status(), StatusCode::OK);
        assert_eq!(
            sse_res
                .headers()
                .get("x-accel-buffering")
                .and_then(|v| v.to_str().ok()),
            Some("no")
        );
    }
}
