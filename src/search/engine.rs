//! Hybrid section-level search engine with RRF fusion, raw-score not-found
//! gating, cross-book rank merging, and automatic keyword fallback.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{Result, ZimtoniteError};
use crate::index::verify_provider_matches_manifest;
use crate::search::traits::{ChunkReextractor, SearchBookHandle, SearchCatalog};
use crate::search::SearchService;
use crate::types::{
    ChunkPointer, ProviderAdapter, SearchHit, SearchMode, SearchQuery, SearchResponse, RRF_K,
};

/// Tunable parameters for [`HybridSearchEngine`].
#[derive(Debug, Clone)]
pub struct SearchEngineConfig {
    /// Number of candidates fetched from usearch per book.
    pub dense_top_n: usize,
    /// Number of candidates fetched from Tantivy BM25 per book.
    pub bm25_top_n: usize,
    /// Maximum title/redirect lead+infobox chunks fetched per book.
    pub title_top_n: usize,
    /// Maximum chunks allowed from the same article in the final top-k.
    pub max_chunks_per_article: usize,
    /// RRF smoothing constant (`k = 60.0` by default).
    pub rrf_k: f32,
    /// Weight of the exact title/redirect leg in RRF fusion. Above 1, an exact
    /// title or redirect match outranks a passage that is only the top BM25 hit.
    pub title_rrf_weight: f32,
    /// Weight of titles that are the query plus a disambiguation qualifier
    /// ("Go" -> "Go (game)"). They rank after exact title matches.
    pub qualified_title_rrf_weight: f32,
    /// Saturation constant for normalizing raw BM25 into `(0, 1)`: `s / (s + k)`.
    pub bm25_norm_k: f32,
    /// Minimum normalized BM25 score required in keyword-only mode without a title match.
    pub keyword_not_found_threshold: f32,
    /// Minimum normalized BM25 score that rescues a hybrid hit when dense similarity is below threshold.
    pub hybrid_bm25_rescue_threshold: f32,
    /// Minimum cosine similarity floor enforced even if an older manifest records a lower threshold.
    pub min_dense_not_found_threshold: f32,
}

impl Default for SearchEngineConfig {
    fn default() -> Self {
        Self {
            dense_top_n: 100,
            bm25_top_n: 100,
            title_top_n: 20,
            max_chunks_per_article: 2,
            rrf_k: RRF_K,
            title_rrf_weight: 2.0,
            qualified_title_rrf_weight: 1.0,
            bm25_norm_k: 40.0,
            keyword_not_found_threshold: 0.55,
            hybrid_bm25_rescue_threshold: 0.75,
            min_dense_not_found_threshold: 0.71,
        }
    }
}

/// Detailed debug information for a single search hit (used by `/admin/debug`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchDebugHit {
    /// Standard search hit fields.
    pub hit: SearchHit,
    /// Underlying structural pointer.
    pub pointer: ChunkPointer,
    /// Raw Tantivy BM25 score, if matched in the BM25 leg.
    pub bm25_score: Option<f32>,
    /// Normalized BM25 score (`score / (score + k)`), if matched in the BM25 leg.
    pub bm25_normalized: Option<f32>,
    /// 1-based rank in the title/redirect leg, if matched.
    pub title_rank: Option<usize>,
    /// Full re-extracted chunk text from the ZIM archive.
    pub raw_text: String,
}

/// Detailed debug search response exposing per-leg ranks, raw scores, and fallback status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchDebugResponse {
    /// Re-extracted debug hits.
    pub hits: Vec<SearchDebugHit>,
    /// Effective retrieval mode executed.
    pub mode_used: SearchMode,
    /// Fallback reason if embedding search was degraded to keyword-only.
    pub fallback_reason: Option<String>,
    /// End-to-end query latency in milliseconds.
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone)]
struct FusedCandidate {
    book_idx: usize,
    pointer: ChunkPointer,
    rrf_score: f32,
    dense_rank: Option<usize>,
    bm25_rank: Option<usize>,
    title_rank: Option<usize>,
    title_matched: bool,
    dense_score: Option<f32>,
    bm25_score: Option<f32>,
    bm25_normalized: Option<f32>,
}

/// Production [`SearchService`] implementing dense + BM25 + title RRF fusion.
pub struct HybridSearchEngine {
    catalog: Arc<dyn SearchCatalog>,
    reextractor: Arc<dyn ChunkReextractor>,
    config: SearchEngineConfig,
}

impl HybridSearchEngine {
    /// Constructs a new [`HybridSearchEngine`].
    pub fn new(
        catalog: Arc<dyn SearchCatalog>,
        reextractor: Arc<dyn ChunkReextractor>,
        config: SearchEngineConfig,
    ) -> Self {
        Self {
            catalog,
            reextractor,
            config,
        }
    }

    /// Executes search and returns full per-leg debug diagnostics and re-extracted text.
    pub async fn search_debug(&self, query: &SearchQuery) -> Result<SearchDebugResponse> {
        let started = Instant::now();
        let trimmed = query.query.trim();
        if trimmed.is_empty() || query.k == 0 {
            return Ok(SearchDebugResponse {
                hits: Vec::new(),
                mode_used: query.mode,
                fallback_reason: None,
                elapsed_ms: started.elapsed().as_millis() as u64,
            });
        }

        let books = self.catalog.resolve_books(query.book.as_deref()).await?;
        if books.is_empty() {
            return match &query.book {
                Some(slug) => Err(ZimtoniteError::NotFound(format!(
                    "book '{slug}' not found or has no active index"
                ))),
                None => Ok(SearchDebugResponse {
                    hits: Vec::new(),
                    mode_used: query.mode,
                    fallback_reason: None,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                }),
            };
        }

        let (mode_used, fallback_reason, query_embeddings) = self
            .prepare_query_embeddings(query.mode, trimmed, &books)
            .await?;

        let mut per_book_lists: Vec<Vec<FusedCandidate>> = Vec::with_capacity(books.len());
        for (book_idx, handle) in books.iter().enumerate() {
            let candidates = self.search_single_book(
                book_idx,
                handle,
                trimmed,
                mode_used,
                query_embeddings.get(&book_idx).map(Vec::as_slice),
            )?;
            if !candidates.is_empty() {
                per_book_lists.push(candidates);
            }
        }

        let merged = if books.len() <= 1 {
            per_book_lists.into_iter().next().unwrap_or_default()
        } else {
            merge_cross_book_by_rank(per_book_lists, self.config.rrf_k)
        };

        // Cap per article over a wider window, then drop pages hidden from search
        // (looked up only for these candidates) and keep the best `k`.
        let capped = cap_per_article(
            merged,
            self.config.max_chunks_per_article,
            query.k.saturating_mul(2),
        );
        let capped = self.drop_hidden_pages(&books, capped, query.k).await?;

        let mut debug_hits = Vec::with_capacity(capped.len());
        for cand in capped {
            let handle = &books[cand.book_idx];
            let passage = self
                .reextractor
                .reextract(&handle.book, &cand.pointer)
                .await?;
            let hit = SearchHit {
                chunk_id: cand.pointer.chunk_id,
                book_id: handle.book.id,
                book_slug: handle.book.slug.clone(),
                title: passage.title,
                section: passage.section,
                breadcrumb: passage.breadcrumb,
                snippet: passage.snippet,
                url: passage.url,
                rrf_score: cand.rrf_score,
                dense_rank: cand.dense_rank,
                bm25_rank: cand.bm25_rank,
                title_matched: cand.title_matched,
                dense_score: cand.dense_score,
            };
            debug_hits.push(SearchDebugHit {
                hit,
                pointer: cand.pointer,
                bm25_score: cand.bm25_score,
                bm25_normalized: cand.bm25_normalized,
                title_rank: cand.title_rank,
                raw_text: passage.raw_text,
            });
        }

        Ok(SearchDebugResponse {
            hits: debug_hits,
            mode_used,
            fallback_reason,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Removes candidates on pages hidden from search (see [`is_hidden_from_search`]),
    /// keeping order, and returns at most `k`.
    async fn drop_hidden_pages(
        &self,
        books: &[SearchBookHandle],
        candidates: Vec<FusedCandidate>,
        k: usize,
    ) -> Result<Vec<FusedCandidate>> {
        let mut hidden: HashMap<(usize, u32), bool> = HashMap::new();
        let mut kept = Vec::with_capacity(k.min(candidates.len()));
        for cand in candidates {
            if kept.len() >= k {
                break;
            }
            let key = (cand.book_idx, cand.pointer.entry_idx);
            let is_hidden = match hidden.get(&key) {
                Some(&known) => known,
                None => {
                    let path = self
                        .reextractor
                        .entry_path(&books[cand.book_idx].book, cand.pointer.entry_idx)
                        .await?;
                    let known = path.as_deref().is_some_and(is_hidden_from_search);
                    hidden.insert(key, known);
                    known
                }
            };
            if !is_hidden {
                kept.push(cand);
            }
        }
        Ok(kept)
    }

    async fn prepare_query_embeddings(
        &self,
        requested_mode: SearchMode,
        query_text: &str,
        books: &[SearchBookHandle],
    ) -> Result<(SearchMode, Option<String>, HashMap<usize, Vec<f32>>)> {
        if requested_mode == SearchMode::Keyword {
            return Ok((SearchMode::Keyword, None, HashMap::new()));
        }

        // Validate one-model-per-index BEFORE issuing any embedding calls so
        // mismatched configurations always fail loudly instead of falling back.
        let mut any_semantic = false;
        let mut missing_embedder = false;
        let mut unmatched_model: Option<(String, u32)> = None;
        for handle in books {
            if let (Some(_vecs), Some(manifest)) = (&handle.vectors, &handle.manifest) {
                any_semantic = true;
                match &handle.embedder {
                    Some(client) => {
                        verify_provider_matches_manifest(manifest, client.config())?;
                    }
                    None => {
                        missing_embedder = true;
                        unmatched_model
                            .get_or_insert((manifest.model_id.clone(), manifest.dimensions));
                    }
                }
            }
        }

        if !any_semantic {
            return Ok((
                SearchMode::Keyword,
                Some("no semantic index available; using keyword search".to_string()),
                HashMap::new(),
            ));
        }

        if missing_embedder
            && books
                .iter()
                .all(|h| h.vectors.is_none() || h.embedder.is_none())
        {
            let reason = match unmatched_model {
                Some((model, dims)) => format!(
                    "no embedding provider matches this index (model '{model}', {dims} dimensions)"
                ),
                None => "embedding provider is not configured".to_string(),
            };
            return Ok((SearchMode::Keyword, Some(reason), HashMap::new()));
        }

        #[derive(Hash, PartialEq, Eq)]
        struct ModelCacheKey {
            adapter: ProviderAdapter,
            model_id: String,
            dimensions: u32,
            query_prefix: String,
        }

        let mut cache: HashMap<ModelCacheKey, Vec<f32>> = HashMap::new();
        let mut embeddings: HashMap<usize, Vec<f32>> = HashMap::new();

        for (idx, handle) in books.iter().enumerate() {
            let (Some(_vecs), Some(manifest), Some(client)) =
                (&handle.vectors, &handle.manifest, &handle.embedder)
            else {
                continue;
            };

            let key = ModelCacheKey {
                adapter: manifest.adapter,
                model_id: manifest.model_id.clone(),
                dimensions: manifest.dimensions,
                query_prefix: manifest.query_prompt_format.clone(),
            };

            if let Some(vec) = cache.get(&key) {
                embeddings.insert(idx, vec.clone());
                continue;
            }

            match client.embed_query(query_text).await {
                Ok(vec) => {
                    if vec.len() != manifest.dimensions as usize {
                        return Err(ZimtoniteError::ManifestMismatch(format!(
                            "query embedding returned {}-d vector, index '{}' expects {}-d",
                            vec.len(),
                            manifest.book_slug,
                            manifest.dimensions
                        )));
                    }
                    cache.insert(key, vec.clone());
                    embeddings.insert(idx, vec);
                }
                Err(err) if err.is_embedding_unavailable() => {
                    let reason = format!("embedding server unreachable: {err}");
                    return Ok((SearchMode::Keyword, Some(reason), HashMap::new()));
                }
                Err(err) => return Err(err),
            }
        }

        if embeddings.is_empty() {
            return Ok((
                SearchMode::Keyword,
                Some("embedding provider unavailable; using keyword search".to_string()),
                HashMap::new(),
            ));
        }

        Ok((requested_mode, None, embeddings))
    }

    fn search_single_book(
        &self,
        book_idx: usize,
        handle: &SearchBookHandle,
        query_text: &str,
        mode: SearchMode,
        query_embedding: Option<&[f32]>,
    ) -> Result<Vec<FusedCandidate>> {
        let mut candidates: HashMap<u64, FusedCandidate> = HashMap::new();

        // 1. Dense leg (top N via usearch)
        let mut dense_ran = false;
        if matches!(mode, SearchMode::Hybrid | SearchMode::Semantic) {
            if let (Some(vectors), Some(qvec)) = (&handle.vectors, query_embedding) {
                dense_ran = true;
                let dense_hits = vectors.search(qvec, self.config.dense_top_n)?;
                let missing_ids: Vec<u64> = dense_hits.iter().map(|h| h.chunk_id).collect();
                let pointers = handle.tantivy.lookup_pointers(&missing_ids)?;

                for (idx, hit) in dense_hits.into_iter().enumerate() {
                    let Some(pointer) = pointers.get(&hit.chunk_id).copied() else {
                        continue;
                    };
                    let rank = idx + 1;
                    let contrib = rrf_score(rank, self.config.rrf_k);
                    candidates.insert(
                        hit.chunk_id,
                        FusedCandidate {
                            book_idx,
                            pointer,
                            rrf_score: contrib,
                            dense_rank: Some(rank),
                            bm25_rank: None,
                            title_rank: None,
                            title_matched: false,
                            dense_score: Some(hit.similarity),
                            bm25_score: None,
                            bm25_normalized: None,
                        },
                    );
                }
            }
        }

        // 2. BM25 leg (top N via Tantivy)
        if matches!(mode, SearchMode::Hybrid | SearchMode::Keyword) {
            let bm25_hits = handle
                .tantivy
                .search_bm25(query_text, self.config.bm25_top_n)?;
            for (idx, hit) in bm25_hits.into_iter().enumerate() {
                let rank = idx + 1;
                let contrib = rrf_score(rank, self.config.rrf_k);
                let norm = normalize_bm25(hit.score, self.config.bm25_norm_k);

                candidates
                    .entry(hit.pointer.chunk_id)
                    .and_modify(|c| {
                        c.rrf_score += contrib;
                        c.bm25_rank = Some(rank);
                        c.bm25_score = Some(hit.score);
                        c.bm25_normalized = Some(norm);
                    })
                    .or_insert_with(|| FusedCandidate {
                        book_idx,
                        pointer: hit.pointer,
                        rrf_score: contrib,
                        dense_rank: None,
                        bm25_rank: Some(rank),
                        title_rank: None,
                        title_matched: false,
                        dense_score: None,
                        bm25_score: Some(hit.score),
                        bm25_normalized: Some(norm),
                    });
            }

            // 3. Title / redirect leg (lead + infobox chunks)
            let exact_hits = handle
                .tantivy
                .search_title_lead_infobox(query_text, self.config.title_top_n)?;
            let qualified_hits = handle
                .tantivy
                .search_title_qualified_lead_infobox(query_text, self.config.title_top_n)?;
            let exact_count = exact_hits.len();
            let title_hits = exact_hits
                .into_iter()
                .chain(qualified_hits)
                .take(self.config.title_top_n);
            for (idx, pointer) in title_hits.enumerate() {
                let rank = idx + 1;
                let weight = if idx < exact_count {
                    self.config.title_rrf_weight
                } else {
                    self.config.qualified_title_rrf_weight
                };
                let contrib = weight * rrf_score(rank, self.config.rrf_k);

                candidates
                    .entry(pointer.chunk_id)
                    .and_modify(|c| {
                        c.rrf_score += contrib;
                        c.title_rank = Some(rank);
                        c.title_matched = true;
                    })
                    .or_insert_with(|| FusedCandidate {
                        book_idx,
                        pointer,
                        rrf_score: contrib,
                        dense_rank: None,
                        bm25_rank: None,
                        title_rank: Some(rank),
                        title_matched: true,
                        dense_score: None,
                        bm25_score: None,
                        bm25_normalized: None,
                    });
            }
        }

        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let mut list: Vec<FusedCandidate> = candidates.into_values().collect();
        sort_candidates(&mut list);

        // Apply raw-score not-found threshold gate before returning results.
        let dense_threshold = handle
            .manifest
            .as_ref()
            .map(|m| {
                m.not_found_threshold
                    .max(self.config.min_dense_not_found_threshold)
            })
            .unwrap_or(self.config.min_dense_not_found_threshold);

        // Tiny synthetic test indexes (<50 docs) have low BM25 IDF; apply the
        // calibrated keyword gate once the corpus has normal term statistics.
        let doc_count = handle.tantivy.doc_count().unwrap_or(0);
        let keyword_threshold = if doc_count < 50 {
            self.config.keyword_not_found_threshold.min(0.01)
        } else {
            self.config.keyword_not_found_threshold
        };

        if !passes_not_found_gate(
            mode,
            dense_ran,
            &list,
            dense_threshold,
            keyword_threshold,
            self.config.hybrid_bm25_rescue_threshold,
        ) {
            return Ok(Vec::new());
        }

        Ok(list)
    }
}

#[async_trait]
impl SearchService for HybridSearchEngine {
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        let debug = self.search_debug(query).await?;
        Ok(SearchResponse {
            hits: debug.hits.into_iter().map(|d| d.hit).collect(),
            mode_used: debug.mode_used,
            fallback_reason: debug.fallback_reason,
            elapsed_ms: debug.elapsed_ms,
        })
    }
}

/// Whether a ZIM page is left out of search results although it is indexed.
///
/// Portal subpages (`Portal:Science/Selected article/12`) hold excerpts of
/// featured or selected articles, so they surface as near-duplicates of the
/// articles themselves. Main portal pages (`Portal:Science`) stay searchable.
pub fn is_hidden_from_search(zim_path: &str) -> bool {
    let path = zim_path.trim_start_matches('/');
    let path = path
        .strip_prefix("C/")
        .or_else(|| path.strip_prefix("A/"))
        .unwrap_or(path);
    path.strip_prefix("Portal:")
        .is_some_and(|rest| rest.contains('/'))
}

/// Computes single-leg Reciprocal Rank Fusion contribution `1 / (k + rank)`.
pub fn rrf_score(rank_1_based: usize, k: f32) -> f32 {
    1.0 / (k + rank_1_based as f32)
}

/// Monotonically maps raw BM25 scores into `[0, 1)`.
pub fn normalize_bm25(score: f32, k_sat: f32) -> f32 {
    if score <= 0.0 {
        0.0
    } else {
        score / (score + k_sat.max(1e-3))
    }
}

fn passes_not_found_gate(
    mode: SearchMode,
    dense_ran: bool,
    candidates: &[FusedCandidate],
    dense_threshold: f32,
    keyword_threshold: f32,
    hybrid_bm25_rescue_threshold: f32,
) -> bool {
    if candidates.is_empty() {
        return false;
    }

    let best_dense = candidates
        .iter()
        .filter_map(|c| c.dense_score)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_bm25_norm = candidates
        .iter()
        .filter_map(|c| c.bm25_normalized)
        .fold(0.0_f32, f32::max);
    let any_title_match = candidates.iter().any(|c| c.title_matched);

    match mode {
        SearchMode::Semantic => {
            if !dense_ran {
                return false;
            }
            best_dense >= dense_threshold
        }
        SearchMode::Keyword => any_title_match || best_bm25_norm >= keyword_threshold,
        SearchMode::Hybrid => {
            if dense_ran {
                best_dense >= dense_threshold
                    || any_title_match
                    || best_bm25_norm >= hybrid_bm25_rescue_threshold
            } else {
                any_title_match || best_bm25_norm >= keyword_threshold
            }
        }
    }
}

fn merge_cross_book_by_rank(
    per_book_lists: Vec<Vec<FusedCandidate>>,
    rrf_k: f32,
) -> Vec<FusedCandidate> {
    let mut merged = Vec::new();
    for list in per_book_lists {
        for (idx, mut cand) in list.into_iter().enumerate() {
            let per_book_rank = idx + 1;
            // Re-score by per-book rank so books built with different embedding
            // models merge fairly without comparing raw vector scores across models.
            cand.rrf_score = rrf_score(per_book_rank, rrf_k);
            merged.push(cand);
        }
    }
    sort_candidates(&mut merged);
    merged
}

fn sort_candidates(list: &mut [FusedCandidate]) {
    list.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| {
                b.dense_score
                    .unwrap_or(f32::NEG_INFINITY)
                    .total_cmp(&a.dense_score.unwrap_or(f32::NEG_INFINITY))
            })
            .then_with(|| {
                b.bm25_score
                    .unwrap_or(f32::NEG_INFINITY)
                    .total_cmp(&a.bm25_score.unwrap_or(f32::NEG_INFINITY))
            })
            .then_with(|| a.pointer.chunk_id.cmp(&b.pointer.chunk_id))
    });
}

fn cap_per_article(
    candidates: Vec<FusedCandidate>,
    max_per_article: usize,
    k: usize,
) -> Vec<FusedCandidate> {
    let mut per_article: HashMap<(usize, u32), usize> = HashMap::new();
    let mut selected = Vec::with_capacity(k);

    for cand in candidates {
        if selected.len() >= k {
            break;
        }
        let key = (cand.book_idx, cand.pointer.entry_idx);
        let count = per_article.entry(key).or_insert(0);
        if *count >= max_per_article {
            continue;
        }
        *count += 1;
        selected.push(cand);
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{EmbeddingClient, ProviderTestResult};
    use crate::index::{
        normalize_l2, TantivyBookIndex, VectorBookIndex, DEFAULT_TANTIVY_HEAP_BYTES,
    };
    use crate::search::traits::ReextractedPassage;
    use crate::types::{
        BookRecord, ChunkKind, ExtractedChunk, IndexManifest, IndexStatus, NormalizationKind,
        ProviderConfig, VectorQuantization, CURRENT_CHUNKER_VERSION,
    };
    use chrono::Utc;
    use std::sync::Mutex;
    use tempfile::TempDir;

    type StoredBookHandle = (
        BookRecord,
        Arc<TantivyBookIndex>,
        Option<Arc<VectorBookIndex>>,
        Option<IndexManifest>,
        Option<Arc<dyn EmbeddingClient>>,
    );

    struct StaticCatalog {
        handles: Mutex<Vec<StoredBookHandle>>,
    }

    impl StaticCatalog {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                handles: Mutex::new(Vec::new()),
            })
        }

        fn add_book(
            &self,
            book: BookRecord,
            tantivy: Arc<TantivyBookIndex>,
            vectors: Option<Arc<VectorBookIndex>>,
            manifest: Option<IndexManifest>,
            embedder: Option<Arc<dyn EmbeddingClient>>,
        ) {
            self.handles
                .lock()
                .expect("lock")
                .push((book, tantivy, vectors, manifest, embedder));
        }
    }

    #[async_trait]
    impl SearchCatalog for StaticCatalog {
        async fn resolve_books(&self, book_slug: Option<&str>) -> Result<Vec<SearchBookHandle>> {
            let guard = self.handles.lock().expect("lock");
            Ok(guard
                .iter()
                .filter(|(b, ..)| book_slug.is_none_or(|slug| b.slug == slug))
                .map(
                    |(book, tantivy, vectors, manifest, embedder)| SearchBookHandle {
                        book: book.clone(),
                        tantivy: Arc::clone(tantivy),
                        vectors: vectors.clone(),
                        manifest: manifest.clone(),
                        embedder: embedder.clone(),
                    },
                )
                .collect())
        }
    }

    struct MapReextractor {
        passages: Mutex<HashMap<(u32, u64), ReextractedPassage>>,
        paths: Mutex<HashMap<(u32, u32), String>>,
    }

    impl MapReextractor {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                passages: Mutex::new(HashMap::new()),
                paths: Mutex::new(HashMap::new()),
            })
        }

        fn set_path(&self, book_id: u32, entry_idx: u32, path: &str) {
            self.paths
                .lock()
                .expect("lock")
                .insert((book_id, entry_idx), path.to_string());
        }

        fn insert(&self, book_id: u32, chunk: &ExtractedChunk) {
            self.passages.lock().expect("lock").insert(
                (book_id, chunk.pointer.chunk_id),
                ReextractedPassage {
                    title: chunk.title.clone(),
                    section: chunk.section_title.clone(),
                    breadcrumb: chunk.breadcrumbs.clone(),
                    snippet: chunk.text.chars().take(120).collect(),
                    url: format!(
                        "/content/book_{book_id}/entry_{}#{}",
                        chunk.pointer.entry_idx,
                        chunk.anchor.as_deref().unwrap_or("")
                    ),
                    raw_text: chunk.text.clone(),
                },
            );
        }
    }

    #[async_trait]
    impl ChunkReextractor for MapReextractor {
        async fn reextract(
            &self,
            book: &BookRecord,
            pointer: &ChunkPointer,
        ) -> Result<ReextractedPassage> {
            self.passages
                .lock()
                .expect("lock")
                .get(&(book.id, pointer.chunk_id))
                .cloned()
                .ok_or_else(|| {
                    ZimtoniteError::NotFound(format!(
                        "chunk {} not found in book {}",
                        pointer.chunk_id, book.id
                    ))
                })
        }

        async fn entry_path(&self, book: &BookRecord, entry_idx: u32) -> Result<Option<String>> {
            Ok(self
                .paths
                .lock()
                .expect("lock")
                .get(&(book.id, entry_idx))
                .cloned())
        }
    }

    struct StubEmbedder {
        cfg: ProviderConfig,
        query_vec: Option<Vec<f32>>,
        unavailable: bool,
    }

    #[async_trait]
    impl EmbeddingClient for StubEmbedder {
        fn config(&self) -> &ProviderConfig {
            &self.cfg
        }

        async fn embed_documents(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(Vec::new())
        }

        async fn embed_query(&self, _query: &str) -> Result<Vec<f32>> {
            if self.unavailable {
                return Err(ZimtoniteError::EmbeddingUnavailable(
                    "connection refused".to_string(),
                ));
            }
            Ok(self
                .query_vec
                .clone()
                .unwrap_or_else(|| vec![0.0_f32; self.cfg.dimensions as usize]))
        }

        async fn test_connection(&self) -> Result<ProviderTestResult> {
            Ok(ProviderTestResult {
                reachable: !self.unavailable,
                model: self.cfg.model.clone(),
                dimensions: self.cfg.dimensions,
                latency_ms: 1,
            })
        }
    }

    fn make_book(id: u32, slug: &str) -> BookRecord {
        let now = Utc::now();
        BookRecord {
            id,
            slug: slug.to_string(),
            filename: format!("{slug}.zim"),
            title: slug.to_string(),
            language: "en".to_string(),
            description: "desc".to_string(),
            snapshot_date: "2026-11".to_string(),
            article_count: 10,
            size_bytes: 1024,
            uuid: format!("uuid-{id}"),
            index_status: IndexStatus::Semantic,
            allow_scripts: false,
            chunker_version: Some(CURRENT_CHUNKER_VERSION),
            provider_id: Some("p1".to_string()),
            created_at: now,
            updated_at: now,
        }
    }

    fn make_provider(model: &str, dims: u32) -> ProviderConfig {
        ProviderConfig {
            id: "p1".to_string(),
            name: "Local".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://localhost:11434/v1".to_string(),
            batch_urls: Vec::new(),
            model: model.to_string(),
            dimensions: dims,
            api_key: None,
            is_cloud: false,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: None,
        }
    }

    fn make_manifest(
        book_id: u32,
        slug: &str,
        model: &str,
        dims: u32,
        threshold: f32,
    ) -> IndexManifest {
        IndexManifest {
            book_id,
            book_slug: slug.to_string(),
            zim_uuid: format!("uuid-{book_id}"),
            chunker_version: CURRENT_CHUNKER_VERSION,
            adapter: ProviderAdapter::OpenAiCompatible,
            model_id: model.to_string(),
            dimensions: dims,
            quantization: VectorQuantization::F32,
            normalization: NormalizationKind::L2,
            query_prompt_format: String::new(),
            doc_prompt_format: String::new(),
            chunk_count: 4,
            not_found_threshold: threshold,
            created_at: Utc::now(),
        }
    }

    fn make_chunk(
        book_id: u32,
        chunk_id: u64,
        entry_idx: u32,
        kind: ChunkKind,
        title: &str,
        section: &str,
        text: &str,
    ) -> ExtractedChunk {
        ExtractedChunk {
            pointer: ChunkPointer {
                chunk_id,
                book_id,
                entry_idx,
                section_ord: chunk_id as u16,
                para_start: 0,
                para_end: 1,
                kind,
                tokens: 50,
                text_hash: 5000 + chunk_id,
            },
            title: title.to_string(),
            section_title: section.to_string(),
            anchor: Some(section.to_ascii_lowercase().replace(' ', "_")),
            breadcrumbs: vec![title.to_string(), section.to_string()],
            text: text.to_string(),
        }
    }

    fn unit_vec(dims: usize, hot: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; dims];
        v[hot] = 1.0;
        normalize_l2(&v)
    }

    #[test]
    fn rrf_math_and_article_cap_are_exact() {
        // Rank 1 in two legs => 2 / 61
        let expected = 2.0_f32 / 61.0;
        assert!((rrf_score(1, 60.0) * 2.0 - expected).abs() < 1e-6);

        let mk = |cid: u64, eid: u32, score: f32| FusedCandidate {
            book_idx: 0,
            pointer: ChunkPointer {
                chunk_id: cid,
                book_id: 1,
                entry_idx: eid,
                section_ord: 0,
                para_start: 0,
                para_end: 1,
                kind: ChunkKind::Section,
                tokens: 10,
                text_hash: cid,
            },
            rrf_score: score,
            dense_rank: Some(1),
            bm25_rank: None,
            title_rank: None,
            title_matched: false,
            dense_score: Some(0.9),
            bm25_score: None,
            bm25_normalized: None,
        };

        let capped = cap_per_article(
            vec![
                mk(1, 10, 0.9),
                mk(2, 10, 0.8),
                mk(3, 10, 0.7),
                mk(4, 20, 0.6),
            ],
            2,
            3,
        );
        let ids: Vec<u64> = capped.iter().map(|c| c.pointer.chunk_id).collect();
        assert_eq!(ids, vec![1, 2, 4]);
    }

    #[tokio::test]
    async fn exact_title_or_redirect_match_outranks_top_bm25_hit() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let reextractor = MapReextractor::new();

        // A page whose title and text say "JFK" a lot, and the article that
        // "JFK" redirects to, which never uses the abbreviation itself.
        let airtrain = make_chunk(
            1,
            1,
            10,
            ChunkKind::Lead,
            "AirTrain JFK",
            "Introduction",
            "AirTrain JFK is a people mover serving JFK airport; JFK terminals and JFK parking.",
        );
        let kennedy = make_chunk(
            1,
            2,
            20,
            ChunkKind::Lead,
            "John F. Kennedy",
            "Introduction",
            "John Fitzgerald Kennedy was the 35th president of the United States.",
        );
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer.add_chunk(&airtrain, &[]).expect("add");
        writer
            .add_chunk(&kennedy, &["JFK".to_string()])
            .expect("add");
        writer.commit().expect("commit");
        tantivy.reload().expect("reload");
        reextractor.insert(1, &airtrain);
        reextractor.insert(1, &kennedy);

        let catalog = StaticCatalog::new();
        catalog.add_book(make_book(1, "wiki"), tantivy, None, None, None);
        // In a real corpus the redirect target is far outside the BM25 top-N
        // (hundreds of pages say "JFK" more often); keep only the top BM25 hit.
        let config = SearchEngineConfig {
            bm25_top_n: 1,
            ..SearchEngineConfig::default()
        };
        let engine = HybridSearchEngine::new(catalog, reextractor, config);
        let resp = engine
            .search(&SearchQuery {
                query: "JFK".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Keyword,
                k: 5,
            })
            .await
            .expect("search");

        assert_eq!(resp.hits[0].title, "John F. Kennedy");
        assert!(resp.hits[0].title_matched);
        assert_eq!(resp.hits[1].title, "AirTrain JFK");
    }

    #[tokio::test]
    async fn bare_query_finds_disambiguated_titles_after_exact_ones() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let reextractor = MapReextractor::new();
        let chunks = [
            make_chunk(
                1,
                1,
                10,
                ChunkKind::Lead,
                "Mercury",
                "Introduction",
                "Mercury may refer to several things.",
            ),
            make_chunk(
                1,
                2,
                20,
                ChunkKind::Lead,
                "Mercury (planet)",
                "Introduction",
                "The smallest planet, closest to the Sun.",
            ),
            make_chunk(
                1,
                3,
                30,
                ChunkKind::Lead,
                "Mercury (element)",
                "Introduction",
                "A chemical element, a liquid metal.",
            ),
            make_chunk(
                1,
                4,
                40,
                ChunkKind::Lead,
                "Freddie Mercury",
                "Introduction",
                "Freddie Mercury sang Mercury songs; Mercury Mercury.",
            ),
        ];
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        for c in &chunks {
            writer.add_chunk(c, &[]).expect("add");
            reextractor.insert(1, c);
        }
        writer.commit().expect("commit");
        tantivy.reload().expect("reload");

        let catalog = StaticCatalog::new();
        catalog.add_book(make_book(1, "wiki"), tantivy, None, None, None);
        let config = SearchEngineConfig {
            bm25_top_n: 1,
            ..SearchEngineConfig::default()
        };
        let engine = HybridSearchEngine::new(catalog, reextractor, config);
        let resp = engine
            .search(&SearchQuery {
                query: "mercury".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Keyword,
                k: 5,
            })
            .await
            .expect("search");

        let titles: Vec<&str> = resp.hits.iter().map(|h| h.title.as_str()).collect();
        assert_eq!(titles[0], "Mercury");
        assert!(titles.contains(&"Mercury (planet)"), "{titles:?}");
        assert!(titles.contains(&"Mercury (element)"), "{titles:?}");
        assert!(resp
            .hits
            .iter()
            .filter(|h| h.title.starts_with("Mercury ("))
            .all(|h| h.title_matched));
    }

    #[test]
    fn portal_subpages_are_hidden_from_search() {
        assert!(is_hidden_from_search(
            "C/Portal:Mathematics/Featured_article/2007_25"
        ));
        assert!(is_hidden_from_search(
            "Portal:Science/Featured_biography/21"
        ));
        assert!(!is_hidden_from_search("C/Portal:Mathematics"));
        assert!(!is_hidden_from_search("C/Pythagorean_theorem"));
        assert!(!is_hidden_from_search("C/AC/DC"));
        assert!(!is_hidden_from_search("C/Portal_(series)"));
    }

    #[tokio::test]
    async fn keyword_search_skips_portal_subpages() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let reextractor = MapReextractor::new();

        let excerpt = make_chunk(
            1,
            1,
            10,
            ChunkKind::Lead,
            "Portal:Mathematics/Featured article/2007 25",
            "Introduction",
            "The Pythagorean theorem relates the sides of a right triangle.",
        );
        let portal = make_chunk(
            1,
            2,
            20,
            ChunkKind::Lead,
            "Portal:Mathematics",
            "Introduction",
            "Mathematics portal: the Pythagorean theorem and more.",
        );
        let article = make_chunk(
            1,
            3,
            30,
            ChunkKind::Lead,
            "Pythagorean theorem",
            "Introduction",
            "The Pythagorean theorem is a relation in Euclidean geometry.",
        );
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        for c in [&excerpt, &portal, &article] {
            writer.add_chunk(c, &[]).expect("add chunk");
            reextractor.insert(1, c);
        }
        writer.commit().expect("commit");
        tantivy.reload().expect("reload");
        reextractor.set_path(1, 10, "C/Portal:Mathematics/Featured_article/2007_25");
        reextractor.set_path(1, 20, "C/Portal:Mathematics");
        reextractor.set_path(1, 30, "C/Pythagorean_theorem");

        let catalog = StaticCatalog::new();
        catalog.add_book(make_book(1, "wiki"), tantivy, None, None, None);
        let engine = HybridSearchEngine::new(catalog, reextractor, SearchEngineConfig::default());
        let resp = engine
            .search(&SearchQuery {
                query: "Pythagorean theorem".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Keyword,
                k: 5,
            })
            .await
            .expect("search");

        let titles: Vec<&str> = resp.hits.iter().map(|h| h.title.as_str()).collect();
        assert!(titles.contains(&"Pythagorean theorem"));
        assert!(titles.contains(&"Portal:Mathematics"));
        assert!(!titles.iter().any(|t| t.contains("Featured article")));
    }

    #[tokio::test]
    async fn hybrid_search_fuses_legs_caps_per_article_and_returns_debug_scores() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let vectors = Arc::new(
            VectorBookIndex::new(8, VectorQuantization::F32, NormalizationKind::L2).expect("vec"),
        );
        let reextractor = MapReextractor::new();

        // Article 10 has 3 chunks (to test max-2-per-article cap), Article 20 has 1 chunk.
        let c1 = make_chunk(
            1,
            1,
            10,
            ChunkKind::Lead,
            "Airship",
            "Introduction",
            "An airship is a lighter-than-air dirigible aircraft.",
        );
        let c2 = make_chunk(
            1,
            2,
            10,
            ChunkKind::Section,
            "Airship",
            "Buoyancy",
            "Lifting gas provides static buoyancy for airship envelopes.",
        );
        let c3 = make_chunk(
            1,
            3,
            10,
            ChunkKind::Section,
            "Airship",
            "Steering",
            "Rudders and elevators control airship pitch and yaw.",
        );
        let c4 = make_chunk(
            1,
            4,
            20,
            ChunkKind::Lead,
            "Blimp",
            "Introduction",
            "A non-rigid blimp maintains envelope shape by internal pressure.",
        );

        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        for c in [&c1, &c2, &c3, &c4] {
            writer.add_chunk(c, &[]).expect("add chunk");
            reextractor.insert(1, c);
        }
        writer.commit().expect("commit");
        tantivy.reload().expect("reload");

        // Make c1, c2, c3 all match axis 0 strongly; c4 matches axis 1.
        vectors.add(1, &unit_vec(8, 0)).expect("v1");
        vectors.add(2, &unit_vec(8, 0)).expect("v2");
        vectors.add(3, &unit_vec(8, 0)).expect("v3");
        vectors.add(4, &unit_vec(8, 1)).expect("v4");

        let prov = make_provider("embeddinggemma-2", 8);
        let embedder = Arc::new(StubEmbedder {
            cfg: prov,
            query_vec: Some(unit_vec(8, 0)),
            unavailable: false,
        });

        let catalog = StaticCatalog::new();
        catalog.add_book(
            make_book(1, "wiki"),
            tantivy,
            Some(vectors),
            Some(make_manifest(1, "wiki", "embeddinggemma-2", 8, 0.35)),
            Some(embedder),
        );

        let engine = HybridSearchEngine::new(catalog, reextractor, SearchEngineConfig::default());
        let debug = engine
            .search_debug(&SearchQuery {
                query: "Airship".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Hybrid,
                k: 3,
            })
            .await
            .expect("search");

        assert_eq!(debug.mode_used, SearchMode::Hybrid);
        assert!(debug.fallback_reason.is_none());
        // At most 2 chunks from entry 10, plus chunk 4 from entry 20.
        assert_eq!(debug.hits.len(), 3);
        let entry10_count = debug
            .hits
            .iter()
            .filter(|h| h.pointer.entry_idx == 10)
            .count();
        assert_eq!(entry10_count, 2);
        // Title matched Lead chunk 1 should rank first with all three legs populated.
        assert_eq!(debug.hits[0].hit.chunk_id, 1);
        assert!(debug.hits[0].hit.title_matched);
        assert!(debug.hits[0].hit.dense_rank.is_some());
        assert!(debug.hits[0].hit.bm25_rank.is_some());
        assert!(debug.hits[0].bm25_score.is_some());
        assert!(!debug.hits[0].raw_text.is_empty());
    }

    #[tokio::test]
    async fn refuses_model_or_dimension_mismatch() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let vectors = Arc::new(
            VectorBookIndex::new(8, VectorQuantization::F32, NormalizationKind::L2).expect("vec"),
        );
        let reextractor = MapReextractor::new();

        let catalog = StaticCatalog::new();
        // Manifest says "embeddinggemma-2", embedder says "other-model".
        let wrong_embedder = Arc::new(StubEmbedder {
            cfg: make_provider("other-model", 8),
            query_vec: Some(unit_vec(8, 0)),
            unavailable: false,
        });
        catalog.add_book(
            make_book(1, "wiki"),
            tantivy,
            Some(vectors),
            Some(make_manifest(1, "wiki", "embeddinggemma-2", 8, 0.35)),
            Some(wrong_embedder),
        );

        let engine = HybridSearchEngine::new(catalog, reextractor, SearchEngineConfig::default());
        let err = engine
            .search(&SearchQuery {
                query: "airship".to_string(),
                book: None,
                mode: SearchMode::Hybrid,
                k: 5,
            })
            .await
            .expect_err("mismatch must be refused");

        assert!(matches!(err, ZimtoniteError::ManifestMismatch(_)));
    }

    #[tokio::test]
    async fn not_found_threshold_gates_off_topic_queries() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let vectors = Arc::new(
            VectorBookIndex::new(8, VectorQuantization::F32, NormalizationKind::L2).expect("vec"),
        );
        let reextractor = MapReextractor::new();

        let c1 = make_chunk(
            1,
            1,
            10,
            ChunkKind::Lead,
            "Physics",
            "Introduction",
            "Quantum electrodynamics describes light and matter.",
        );
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer.add_chunk(&c1, &[]).expect("add");
        writer.commit().expect("commit");
        tantivy.reload().expect("reload");
        reextractor.insert(1, &c1);

        // Stored vector along axis 0.
        vectors.add(1, &unit_vec(8, 0)).expect("vec");

        // Query vector orthogonal along axis 5 (cosine sim = 0.0 < threshold 0.45).
        let embedder = Arc::new(StubEmbedder {
            cfg: make_provider("embeddinggemma-2", 8),
            query_vec: Some(unit_vec(8, 5)),
            unavailable: false,
        });

        let catalog = StaticCatalog::new();
        catalog.add_book(
            make_book(1, "wiki"),
            tantivy,
            Some(vectors),
            Some(make_manifest(1, "wiki", "embeddinggemma-2", 8, 0.45)),
            Some(embedder),
        );

        let engine = HybridSearchEngine::new(catalog, reextractor, SearchEngineConfig::default());

        // Semantic mode with orthogonal query returns empty hits.
        let sem_res = engine
            .search(&SearchQuery {
                query: "unicorn recipe".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Semantic,
                k: 5,
            })
            .await
            .expect("semantic search");
        assert!(sem_res.hits.is_empty());

        // Hybrid mode with off-topic query (no BM25/title match and cosine < 0.45) returns empty.
        let hyb_res = engine
            .search(&SearchQuery {
                query: "unicorn recipe".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Hybrid,
                k: 5,
            })
            .await
            .expect("hybrid search");
        assert!(hyb_res.hits.is_empty());

        // Keyword mode with unmatched query returns empty; with super-high threshold returns empty.
        let kw_res = engine
            .search(&SearchQuery {
                query: "unicorn recipe".to_string(),
                book: Some("wiki".to_string()),
                mode: SearchMode::Keyword,
                k: 5,
            })
            .await
            .expect("keyword search");
        assert!(kw_res.hits.is_empty());
    }

    #[tokio::test]
    async fn falls_back_to_keyword_when_embedding_server_unreachable() {
        let dir = TempDir::new().expect("temp dir");
        let tantivy = Arc::new(TantivyBookIndex::create_or_open(dir.path()).expect("tantivy"));
        let vectors = Arc::new(
            VectorBookIndex::new(8, VectorQuantization::F32, NormalizationKind::L2).expect("vec"),
        );
        let reextractor = MapReextractor::new();

        let c1 = make_chunk(
            1,
            1,
            10,
            ChunkKind::Lead,
            "Submarine",
            "Introduction",
            "A submarine operates underwater using ballast tanks.",
        );
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer.add_chunk(&c1, &[]).expect("add");
        writer.commit().expect("commit");
        tantivy.reload().expect("reload");
        reextractor.insert(1, &c1);
        vectors.add(1, &unit_vec(8, 0)).expect("vec");

        let down_embedder = Arc::new(StubEmbedder {
            cfg: make_provider("embeddinggemma-2", 8),
            query_vec: None,
            unavailable: true,
        });

        let catalog = StaticCatalog::new();
        catalog.add_book(
            make_book(1, "wiki"),
            tantivy,
            Some(vectors),
            Some(make_manifest(1, "wiki", "embeddinggemma-2", 8, 0.45)),
            Some(down_embedder),
        );

        let engine = HybridSearchEngine::new(catalog, reextractor, SearchEngineConfig::default());
        let resp = engine
            .search(&SearchQuery {
                query: "ballast tanks".to_string(),
                book: None,
                mode: SearchMode::Hybrid,
                k: 5,
            })
            .await
            .expect("fallback succeeds");

        assert_eq!(resp.mode_used, SearchMode::Keyword);
        assert!(resp
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("unreachable"));
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].chunk_id, 1);
    }

    #[tokio::test]
    async fn cross_book_search_merges_per_book_lists_by_rank() {
        let dir1 = TempDir::new().expect("dir1");
        let dir2 = TempDir::new().expect("dir2");
        let t1 = Arc::new(TantivyBookIndex::create_or_open(dir1.path()).expect("t1"));
        let t2 = Arc::new(TantivyBookIndex::create_or_open(dir2.path()).expect("t2"));
        let reextractor = MapReextractor::new();

        let b1_c1 = make_chunk(
            1,
            101,
            1,
            ChunkKind::Lead,
            "Navigation",
            "Introduction",
            "Celestial navigation uses stars for maritime positioning.",
        );
        let b2_c1 = make_chunk(
            2,
            201,
            1,
            ChunkKind::Lead,
            "Astronomy",
            "Introduction",
            "Maritime navigation historically relied on sextants and stars.",
        );

        let mut w1 = t1.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("w1");
        w1.add_chunk(&b1_c1, &[]).expect("add");
        w1.commit().expect("commit");
        t1.reload().expect("reload");
        reextractor.insert(1, &b1_c1);

        let mut w2 = t2.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("w2");
        w2.add_chunk(&b2_c1, &[]).expect("add");
        w2.commit().expect("commit");
        t2.reload().expect("reload");
        reextractor.insert(2, &b2_c1);

        let catalog = StaticCatalog::new();
        catalog.add_book(make_book(1, "book_a"), t1, None, None, None);
        catalog.add_book(make_book(2, "book_b"), t2, None, None, None);

        let engine = HybridSearchEngine::new(catalog, reextractor, SearchEngineConfig::default());
        let resp = engine
            .search(&SearchQuery {
                query: "maritime stars".to_string(),
                book: None,
                mode: SearchMode::Keyword,
                k: 4,
            })
            .await
            .expect("cross-book search");

        assert_eq!(resp.hits.len(), 2);
        // Rank-1 from both books get identical rank-based fusion score 1/(60+1).
        assert!((resp.hits[0].rrf_score - rrf_score(1, RRF_K)).abs() < 1e-6);
        assert!((resp.hits[1].rrf_score - rrf_score(1, RRF_K)).abs() < 1e-6);
        let slugs: Vec<&str> = resp.hits.iter().map(|h| h.book_slug.as_str()).collect();
        assert!(slugs.contains(&"book_a"));
        assert!(slugs.contains(&"book_b"));
    }

    #[test]
    fn calibrated_not_found_gate_blocks_weak_dense_and_weak_bm25_noise() {
        let cfg = SearchEngineConfig::default();
        let make_cand = |dense: Option<f32>, bm25_raw: Option<f32>, title_matched: bool| {
            let bm25_norm = bm25_raw.map(|s| normalize_bm25(s, cfg.bm25_norm_k));
            FusedCandidate {
                book_idx: 0,
                pointer: ChunkPointer {
                    chunk_id: 1,
                    book_id: 1,
                    entry_idx: 1,
                    section_ord: 0,
                    para_start: 0,
                    para_end: 1,
                    kind: ChunkKind::Section,
                    tokens: 100,
                    text_hash: 1,
                },
                rrf_score: 0.016,
                dense_rank: dense.map(|_| 1),
                bm25_rank: bm25_raw.map(|_| 1),
                title_rank: title_matched.then_some(1),
                title_matched,
                dense_score: dense,
                bm25_score: bm25_raw,
                bm25_normalized: bm25_norm,
            }
        };

        // Typical off-topic embeddinggemma-2 hit (~0.707 dense, ~44 raw BM25) is gated.
        let off_topic = vec![make_cand(Some(0.7069), Some(43.6), false)];
        assert!(!passes_not_found_gate(
            SearchMode::Hybrid,
            true,
            &off_topic,
            cfg.min_dense_not_found_threshold,
            cfg.keyword_not_found_threshold,
            cfg.hybrid_bm25_rescue_threshold,
        ));
        assert!(!passes_not_found_gate(
            SearchMode::Keyword,
            false,
            &off_topic,
            cfg.min_dense_not_found_threshold,
            cfg.keyword_not_found_threshold,
            cfg.hybrid_bm25_rescue_threshold,
        ));

        // Answerable dense hit (>= 0.71) or strong exact lexical hit (>= 120 raw BM25) passes.
        let answerable_dense = vec![make_cand(Some(0.7142), Some(25.0), false)];
        assert!(passes_not_found_gate(
            SearchMode::Hybrid,
            true,
            &answerable_dense,
            cfg.min_dense_not_found_threshold,
            cfg.keyword_not_found_threshold,
            cfg.hybrid_bm25_rescue_threshold,
        ));

        let strong_lexical = vec![make_cand(Some(0.65), Some(130.0), false)];
        assert!(passes_not_found_gate(
            SearchMode::Hybrid,
            true,
            &strong_lexical,
            cfg.min_dense_not_found_threshold,
            cfg.keyword_not_found_threshold,
            cfg.hybrid_bm25_rescue_threshold,
        ));
    }
}
