//! 220-question section-level search benchmark runner (`zimtonite eval`).

use std::path::Path;
use std::time::Instant;

use async_trait::async_trait;

use crate::config::{Config, EvalArgs};
use crate::error::{Result, ZimtoniteError};
use crate::search::SearchService;
use crate::types::{EvalQuestion, EvalReport, SearchHit, SearchMode, SearchQuery, SearchResponse};

/// Backend service contract for running section-level search benchmarks.
///
/// Extends [`SearchService`] with an optional re-extraction timing hook so Wave 3
/// can measure standalone ZIM re-extraction latency alongside end-to-end search latency.
#[async_trait]
pub trait EvalBackend: SearchService + Send + Sync {
    /// Measures re-extraction time in milliseconds for a single search hit.
    async fn measure_reextract_ms(&self, _hit: &SearchHit) -> Result<f64> {
        Ok(0.0)
    }
}

/// Adapter allowing any [`SearchService`] to be evaluated directly.
pub struct SearchEvalAdapter<'a, S: SearchService + ?Sized>(pub &'a S);

#[async_trait]
impl<S: SearchService + ?Sized> SearchService for SearchEvalAdapter<'_, S> {
    async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        self.0.search(query).await
    }
}

#[async_trait]
impl<S: SearchService + ?Sized> EvalBackend for SearchEvalAdapter<'_, S> {}

/// Per-question evaluation outcome used to compute aggregate benchmark metrics.
#[derive(Debug, Clone)]
pub struct QuestionOutcome {
    pub is_unanswerable: bool,
    pub is_paraphrased: bool,
    pub first_match_rank: Option<usize>,
    pub returned_any_hits: bool,
    pub latency_ms: f64,
    pub reextract_times_ms: Vec<f64>,
}

/// Loads benchmark questions from a JSON array or JSONL file.
pub fn load_questions(path: &Path) -> Result<Vec<EvalQuestion>> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        ZimtoniteError::Config(format!(
            "failed to read eval questions file {}: {err}",
            path.display()
        ))
    })?;
    parse_questions_str(&raw)
}

/// Parses benchmark questions from either a JSON array or newline-delimited JSONL.
pub fn parse_questions_str(raw: &str) -> Result<Vec<EvalQuestion>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let questions: Vec<EvalQuestion> = serde_json::from_str(trimmed)?;
        return Ok(questions);
    }

    let mut out = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let q: EvalQuestion = serde_json::from_str(line).map_err(|err| {
            ZimtoniteError::Validation(format!("invalid JSONL question on line {}: {err}", idx + 1))
        })?;
        out.push(q);
    }
    Ok(out)
}

/// Evaluates a slice of [`EvalQuestion`]s against `backend` in a given retrieval mode.
pub async fn evaluate_questions<B: EvalBackend + ?Sized>(
    backend: &B,
    questions: &[EvalQuestion],
    mode: SearchMode,
    k: usize,
    book_override: Option<&str>,
) -> Result<EvalReport> {
    let cutoff_k = k.max(20);
    let mut outcomes = Vec::with_capacity(questions.len());

    for question in questions {
        let query = SearchQuery {
            query: question.question.clone(),
            book: book_override
                .map(str::to_string)
                .or_else(|| question.book_slug.clone()),
            mode,
            k: cutoff_k,
        };

        let start = Instant::now();
        let resp = backend.search(&query).await?;
        let measured_ms = start.elapsed().as_secs_f64() * 1000.0;
        let latency_ms = if resp.elapsed_ms > 0 {
            resp.elapsed_ms as f64
        } else {
            measured_ms
        };

        let mut reextract_times_ms = Vec::with_capacity(resp.hits.len());
        for hit in &resp.hits {
            reextract_times_ms.push(backend.measure_reextract_ms(hit).await?);
        }

        let first_match_rank = if question.is_unanswerable {
            None
        } else {
            find_first_gold_rank(question, &resp.hits)
        };

        outcomes.push(QuestionOutcome {
            is_unanswerable: question.is_unanswerable,
            is_paraphrased: question.is_paraphrased,
            first_match_rank,
            returned_any_hits: !resp.hits.is_empty(),
            latency_ms,
            reextract_times_ms,
        });
    }

    Ok(compute_report(mode, &outcomes))
}

/// Evaluates `questions` across BM25 (`Keyword`), dense (`Semantic`), and `Hybrid` modes.
pub async fn run_eval_matrix<B: EvalBackend + ?Sized>(
    backend: &B,
    questions: &[EvalQuestion],
    k: usize,
    book_override: Option<&str>,
) -> Result<Vec<EvalReport>> {
    let mut reports = Vec::with_capacity(3);
    for mode in [
        SearchMode::Keyword,
        SearchMode::Semantic,
        SearchMode::Hybrid,
    ] {
        reports.push(evaluate_questions(backend, questions, mode, k, book_override).await?);
    }
    Ok(reports)
}

/// Computes Recall@5, Recall@20, MRR@10, keyword/paraphrased split, false-positive rate,
/// and latency percentiles from per-question outcomes.
pub fn compute_report(mode: SearchMode, outcomes: &[QuestionOutcome]) -> EvalReport {
    let total_questions = outcomes.len();
    let answerable: Vec<&QuestionOutcome> =
        outcomes.iter().filter(|o| !o.is_unanswerable).collect();
    let unanswerable: Vec<&QuestionOutcome> =
        outcomes.iter().filter(|o| o.is_unanswerable).collect();

    let answerable_questions = answerable.len();
    let unanswerable_questions = unanswerable.len();

    let recall_at_5 = recall_at(&answerable, 5);
    let recall_at_20 = recall_at(&answerable, 20);
    let mrr_at_10 = mrr_at(&answerable, 10);

    let paraphrased: Vec<&QuestionOutcome> = answerable
        .iter()
        .copied()
        .filter(|o| o.is_paraphrased)
        .collect();
    let keyword: Vec<&QuestionOutcome> = answerable
        .iter()
        .copied()
        .filter(|o| !o.is_paraphrased)
        .collect();

    let paraphrased_recall_at_5 = recall_at(&paraphrased, 5);
    let keyword_recall_at_5 = recall_at(&keyword, 5);

    let false_positive_rate = if unanswerable.is_empty() {
        0.0
    } else {
        let fp = unanswerable.iter().filter(|o| o.returned_any_hits).count();
        fp as f64 / unanswerable.len() as f64
    };

    let mut latencies: Vec<f64> = outcomes.iter().map(|o| o.latency_ms).collect();
    latencies.sort_by(f64::total_cmp);
    let p50_latency_ms = percentile_sorted(&latencies, 50.0);
    let p95_latency_ms = percentile_sorted(&latencies, 95.0);

    let mut reextract_sum = 0.0_f64;
    let mut reextract_count = 0_usize;
    for outcome in outcomes {
        for &t in &outcome.reextract_times_ms {
            reextract_sum += t;
            reextract_count += 1;
        }
    }
    let avg_reextract_ms = if reextract_count == 0 {
        0.0
    } else {
        reextract_sum / reextract_count as f64
    };

    EvalReport {
        mode,
        total_questions,
        answerable_questions,
        unanswerable_questions,
        recall_at_5,
        recall_at_20,
        mrr_at_10,
        paraphrased_recall_at_5,
        keyword_recall_at_5,
        false_positive_rate,
        p50_latency_ms,
        p95_latency_ms,
        avg_reextract_ms,
    }
}

fn recall_at(outcomes: &[&QuestionOutcome], k: usize) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let hits = outcomes
        .iter()
        .filter(|o| o.first_match_rank.is_some_and(|r| r <= k))
        .count();
    hits as f64 / outcomes.len() as f64
}

fn mrr_at(outcomes: &[&QuestionOutcome], k: usize) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let sum: f64 = outcomes
        .iter()
        .map(|o| match o.first_match_rank {
            Some(rank) if rank >= 1 && rank <= k => 1.0 / rank as f64,
            _ => 0.0,
        })
        .sum();
    sum / outcomes.len() as f64
}

/// Computes the nearest-rank percentile on a non-empty ascending slice.
pub fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped = pct.clamp(0.0, 100.0);
    if clamped == 0.0 {
        return sorted[0];
    }
    let rank = ((clamped / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

/// Returns the 1-based rank of the first hit matching `(gold_title, gold_section)`.
pub fn find_first_gold_rank(question: &EvalQuestion, hits: &[SearchHit]) -> Option<usize> {
    let gold_title = question.gold_title.as_deref().map(normalize_heading)?;
    let gold_section = question.gold_section.as_deref().map(normalize_heading);

    for (idx, hit) in hits.iter().enumerate() {
        if normalize_heading(&hit.title) != gold_title {
            continue;
        }
        match &gold_section {
            Some(expected_sec) => {
                let sec_match = normalize_heading(&hit.section) == *expected_sec
                    || hit
                        .breadcrumb
                        .iter()
                        .any(|b| normalize_heading(b) == *expected_sec);
                if sec_match {
                    return Some(idx + 1);
                }
            }
            None => return Some(idx + 1),
        }
    }
    None
}

fn normalize_heading(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Executes the section-level evaluation suite using a caller-supplied [`EvalBackend`].
pub async fn run_eval_with_backend<B: EvalBackend + ?Sized>(
    config: &Config,
    args: &EvalArgs,
    backend: &B,
) -> Result<EvalReport> {
    let questions_path = resolve_questions_path(config, args)?;
    let questions = load_questions(&questions_path)?;
    let report =
        evaluate_questions(backend, &questions, args.mode, args.k, args.book.as_deref()).await?;

    if let Some(ref output_path) = args.output {
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(&report)?;
        std::fs::write(output_path, json)?;
    }

    Ok(report)
}

fn resolve_questions_path(config: &Config, args: &EvalArgs) -> Result<std::path::PathBuf> {
    if let Some(ref p) = args.questions {
        return Ok(p.clone());
    }
    let candidates = [
        config.data_dir.join("eval").join("questions.json"),
        config.data_dir.join("eval").join("questions.jsonl"),
        config.data_dir.join("eval").join("benchmark_en_100.json"),
        std::path::PathBuf::from("eval/questions.json"),
        std::path::PathBuf::from("eval/questions.jsonl"),
        std::path::PathBuf::from("eval/benchmark_en_100.json"),
    ];
    for candidate in candidates {
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(ZimtoniteError::Config(
        "no evaluation question set found; pass --questions <PATH>".to_string(),
    ))
}

/// Executes the section-level evaluation suite and produces an [`EvalReport`].
pub async fn run_eval(config: &Config, args: &EvalArgs) -> Result<EvalReport> {
    let runtime = crate::app::AppRuntime::open(config.clone())?;
    run_eval_with_backend(config, args, runtime.as_ref()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MockEvalBackend {
        responses: HashMap<(String, SearchMode), SearchResponse>,
        reextract_ms: f64,
    }

    #[async_trait]
    impl SearchService for MockEvalBackend {
        async fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
            Ok(self
                .responses
                .get(&(query.query.clone(), query.mode))
                .cloned()
                .unwrap_or(SearchResponse {
                    hits: Vec::new(),
                    mode_used: query.mode,
                    fallback_reason: None,
                    elapsed_ms: 10,
                }))
        }
    }

    #[async_trait]
    impl EvalBackend for MockEvalBackend {
        async fn measure_reextract_ms(&self, _hit: &SearchHit) -> Result<f64> {
            Ok(self.reextract_ms)
        }
    }

    fn make_hit(title: &str, section: &str) -> SearchHit {
        SearchHit {
            chunk_id: 1,
            book_id: 1,
            book_slug: "wiki".to_string(),
            title: title.to_string(),
            section: section.to_string(),
            breadcrumb: vec![title.to_string(), section.to_string()],
            snippet: "snippet".to_string(),
            url: format!("/content/wiki/A/{title}#{section}"),
            rrf_score: 0.03,
            dense_rank: Some(1),
            bm25_rank: Some(1),
            title_matched: true,
            dense_score: Some(0.9),
        }
    }

    #[test]
    fn computes_recall_mrr_percentiles_and_false_positive_rate() {
        let outcomes = vec![
            // Keyword question: rank 1 -> hits @5, @20, MRR 1.0
            QuestionOutcome {
                is_unanswerable: false,
                is_paraphrased: false,
                first_match_rank: Some(1),
                returned_any_hits: true,
                latency_ms: 10.0,
                reextract_times_ms: vec![1.5, 2.5],
            },
            // Paraphrased question: rank 2 -> hits @5, @20, MRR 0.5
            QuestionOutcome {
                is_unanswerable: false,
                is_paraphrased: true,
                first_match_rank: Some(2),
                returned_any_hits: true,
                latency_ms: 20.0,
                reextract_times_ms: vec![2.0],
            },
            // Paraphrased question: rank 10 -> misses @5, hits @20, MRR 0.1
            QuestionOutcome {
                is_unanswerable: false,
                is_paraphrased: true,
                first_match_rank: Some(10),
                returned_any_hits: true,
                latency_ms: 30.0,
                reextract_times_ms: vec![],
            },
            // Keyword question: miss -> 0.0
            QuestionOutcome {
                is_unanswerable: false,
                is_paraphrased: false,
                first_match_rank: None,
                returned_any_hits: true,
                latency_ms: 40.0,
                reextract_times_ms: vec![],
            },
            // Unanswerable 1: false positive
            QuestionOutcome {
                is_unanswerable: true,
                is_paraphrased: false,
                first_match_rank: None,
                returned_any_hits: true,
                latency_ms: 50.0,
                reextract_times_ms: vec![],
            },
            // Unanswerable 2: clean empty result
            QuestionOutcome {
                is_unanswerable: true,
                is_paraphrased: false,
                first_match_rank: None,
                returned_any_hits: false,
                latency_ms: 100.0,
                reextract_times_ms: vec![],
            },
        ];

        let report = compute_report(SearchMode::Hybrid, &outcomes);
        assert_eq!(report.total_questions, 6);
        assert_eq!(report.answerable_questions, 4);
        assert_eq!(report.unanswerable_questions, 2);
        assert!((report.recall_at_5 - 0.5).abs() < 1e-9);
        assert!((report.recall_at_20 - 0.75).abs() < 1e-9);
        let expected_mrr = (1.0 + 0.5 + 0.1 + 0.0) / 4.0;
        assert!((report.mrr_at_10 - expected_mrr).abs() < 1e-9);
        assert!((report.keyword_recall_at_5 - 0.5).abs() < 1e-9);
        assert!((report.paraphrased_recall_at_5 - 0.5).abs() < 1e-9);
        assert!((report.false_positive_rate - 0.5).abs() < 1e-9);
        assert!((report.p50_latency_ms - 30.0).abs() < 1e-9);
        assert!((report.p95_latency_ms - 100.0).abs() < 1e-9);
        assert!((report.avg_reextract_ms - 2.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn evaluates_jsonl_questions_and_matrix() {
        let jsonl = r#"
{"id":"q1","question":"first metal airship","is_paraphrased":false,"is_unanswerable":false,"gold_title":"Airship","gold_section":"History","book_slug":null}
{"id":"q2","question":"aluminium rigid dirigible pioneer","is_paraphrased":true,"is_unanswerable":false,"gold_title":"David Schwarz","gold_section":"Early life","book_slug":null}
{"id":"q3","question":"fictional mars treaty 2099","is_paraphrased":false,"is_unanswerable":true,"gold_title":null,"gold_section":null,"book_slug":null}
"#;
        let questions = parse_questions_str(jsonl).expect("parse jsonl");
        assert_eq!(questions.len(), 3);

        let mut responses = HashMap::new();
        responses.insert(
            ("first metal airship".to_string(), SearchMode::Hybrid),
            SearchResponse {
                hits: vec![make_hit("Airship", "History")],
                mode_used: SearchMode::Hybrid,
                fallback_reason: None,
                elapsed_ms: 12,
            },
        );
        responses.insert(
            (
                "aluminium rigid dirigible pioneer".to_string(),
                SearchMode::Hybrid,
            ),
            SearchResponse {
                hits: vec![
                    make_hit("Airship", "Design"),
                    make_hit("David Schwarz", "Early life"),
                ],
                mode_used: SearchMode::Hybrid,
                fallback_reason: None,
                elapsed_ms: 18,
            },
        );

        let backend = MockEvalBackend {
            responses,
            reextract_ms: 1.25,
        };

        let report = evaluate_questions(&backend, &questions, SearchMode::Hybrid, 20, None)
            .await
            .expect("eval");
        assert!((report.recall_at_5 - 1.0).abs() < 1e-9);
        assert!((report.mrr_at_10 - 0.75).abs() < 1e-9);
        assert!((report.false_positive_rate - 0.0).abs() < 1e-9);
        assert!((report.avg_reextract_ms - 1.25).abs() < 1e-9);

        let matrix = run_eval_matrix(&backend, &questions, 20, None)
            .await
            .expect("matrix");
        assert_eq!(matrix.len(), 3);
        assert_eq!(matrix[0].mode, SearchMode::Keyword);
        assert_eq!(matrix[1].mode, SearchMode::Semantic);
        assert_eq!(matrix[2].mode, SearchMode::Hybrid);
    }

    #[test]
    fn loads_and_validates_benchmark_en_100_json() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("eval")
            .join("benchmark_en_100.json");
        let questions = load_questions(&path).expect("load benchmark_en_100.json");
        assert!(questions.len() >= 60);

        let mut seen_ids = std::collections::HashSet::new();
        let mut keyword_count = 0usize;
        let mut paraphrased_count = 0usize;
        let mut unanswerable_count = 0usize;

        for q in &questions {
            assert!(!q.id.trim().is_empty(), "empty question id");
            assert!(
                seen_ids.insert(q.id.clone()),
                "duplicate question id {}",
                q.id
            );
            assert!(!q.question.trim().is_empty(), "empty question {}", q.id);

            if q.is_unanswerable {
                unanswerable_count += 1;
                assert!(
                    q.gold_title.is_none() && q.gold_section.is_none(),
                    "unanswerable question {} should not set gold_title/gold_section",
                    q.id
                );
            } else {
                if q.is_paraphrased {
                    paraphrased_count += 1;
                } else {
                    keyword_count += 1;
                }
                assert!(
                    q.gold_title
                        .as_deref()
                        .is_some_and(|t| !t.trim().is_empty()),
                    "answerable question {} missing gold_title",
                    q.id
                );
                assert!(
                    q.gold_section
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty()),
                    "answerable question {} missing gold_section",
                    q.id
                );
            }
        }

        assert!(keyword_count >= 25);
        assert!(paraphrased_count >= 25);
        assert!(unanswerable_count >= 15);
    }
}
