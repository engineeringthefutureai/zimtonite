//! Index manifest persistence, validation, and atomic staging swaps.

use std::path::{Path, PathBuf};

use crate::error::{Result, ZimtoniteError};
use crate::types::{IndexManifest, JobMode, ProviderConfig, CURRENT_CHUNKER_VERSION};

/// Filename of the per-book index manifest.
pub const MANIFEST_FILENAME: &str = "manifest.json";
/// Subdirectory holding the Tantivy BM25 index inside a book index folder.
pub const TANTIVY_SUBDIR: &str = "tantivy";
/// Filename of the usearch HNSW vector index inside a book index folder.
pub const VECTORS_FILENAME: &str = "vectors.usearch";

/// Returns the active index directory `indexes/<slug>/`.
pub fn book_index_dir(indexes_dir: &Path, slug: &str) -> PathBuf {
    indexes_dir.join(slug)
}

/// Returns the staging directory `indexes/<slug>.staging/`.
pub fn book_staging_dir(indexes_dir: &Path, slug: &str) -> PathBuf {
    indexes_dir.join(format!("{slug}.staging"))
}

/// Returns the isolated staging directory for a specific [`JobMode`], allowing
/// `keyword` and `semantic` jobs on the same book to run concurrently.
pub fn book_staging_dir_for_mode(indexes_dir: &Path, slug: &str, mode: JobMode) -> PathBuf {
    match mode {
        JobMode::Full => book_staging_dir(indexes_dir, slug),
        JobMode::KeywordOnly => indexes_dir.join(format!("{slug}.staging-keyword")),
        JobMode::SemanticOnly => indexes_dir.join(format!("{slug}.staging-semantic")),
    }
}

/// Returns the manifest path inside `book_dir`.
pub fn manifest_path(book_dir: &Path) -> PathBuf {
    book_dir.join(MANIFEST_FILENAME)
}

/// Reads and deserializes `manifest.json` from `book_dir`.
pub fn read_manifest(book_dir: &Path) -> Result<IndexManifest> {
    let path = manifest_path(book_dir);
    let raw = std::fs::read_to_string(&path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            ZimtoniteError::NotFound(format!("index manifest not found at {}", path.display()))
        } else {
            ZimtoniteError::Index(format!("failed to read manifest {}: {err}", path.display()))
        }
    })?;
    let manifest: IndexManifest = serde_json::from_str(&raw)?;
    Ok(manifest)
}

/// Atomically writes `manifest.json` into `book_dir` using a temporary file + rename.
pub fn write_manifest_atomic(book_dir: &Path, manifest: &IndexManifest) -> Result<()> {
    std::fs::create_dir_all(book_dir)?;
    let target = manifest_path(book_dir);
    let tmp = book_dir.join(".manifest.json.tmp");
    let json = serde_json::to_string_pretty(manifest)?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &target)?;
    Ok(())
}

/// Validates that `manifest` matches the current chunker, active ZIM UUID, and optional provider.
pub fn verify_manifest(
    manifest: &IndexManifest,
    expected_zim_uuid: &str,
    expected_provider: Option<&ProviderConfig>,
) -> Result<()> {
    if manifest.chunker_version != CURRENT_CHUNKER_VERSION {
        return Err(ZimtoniteError::ManifestMismatch(format!(
            "chunker version mismatch for '{}': index built with v{}, binary expects v{}",
            manifest.book_slug, manifest.chunker_version, CURRENT_CHUNKER_VERSION
        )));
    }
    if manifest.zim_uuid != expected_zim_uuid {
        return Err(ZimtoniteError::ManifestMismatch(format!(
            "ZIM UUID mismatch for '{}': index built for {}, active file is {}",
            manifest.book_slug, manifest.zim_uuid, expected_zim_uuid
        )));
    }
    if let Some(provider) = expected_provider {
        verify_provider_matches_manifest(manifest, provider)?;
    }
    Ok(())
}

/// Enforces the one-model-per-index invariant between a [`ProviderConfig`] and [`IndexManifest`].
pub fn verify_provider_matches_manifest(
    manifest: &IndexManifest,
    provider: &ProviderConfig,
) -> Result<()> {
    if provider.adapter != manifest.adapter
        || provider.model != manifest.model_id
        || provider.dimensions != manifest.dimensions
    {
        return Err(ZimtoniteError::ManifestMismatch(format!(
            "book '{}' is indexed with {} / {} ({}-d), but configured provider uses {} / {} ({}-d); reindexing required",
            manifest.book_slug,
            manifest.adapter,
            manifest.model_id,
            manifest.dimensions,
            provider.adapter,
            provider.model,
            provider.dimensions
        )));
    }
    Ok(())
}

/// Atomically promotes `indexes/<slug>.staging/` to `indexes/<slug>/`.
///
/// If an active `indexes/<slug>/` already exists, it is moved aside to a backup
/// path and deleted only after the staging directory is moved into place.
pub fn activate_staging_dir(indexes_dir: &Path, slug: &str) -> Result<()> {
    let staging = book_staging_dir(indexes_dir, slug);
    let active = book_index_dir(indexes_dir, slug);

    if !staging.exists() {
        return Err(ZimtoniteError::Index(format!(
            "staging directory does not exist: {}",
            staging.display()
        )));
    }

    let backup = indexes_dir.join(format!("{slug}.old.{}", uuid::Uuid::new_v4()));
    let had_active = active.exists();
    if had_active {
        std::fs::rename(&active, &backup)?;
    }

    if let Err(err) = std::fs::rename(&staging, &active) {
        if had_active && backup.exists() {
            let _ = std::fs::rename(&backup, &active);
        }
        return Err(ZimtoniteError::Index(format!(
            "failed to promote staging dir {} to {}: {err}",
            staging.display(),
            active.display()
        )));
    }

    if had_active && backup.exists() {
        std::fs::remove_dir_all(&backup)?;
    }

    Ok(())
}

/// Atomically promotes a subdirectory or file from staging into an active book index directory.
///
/// Used when Stage 2 activates `tantivy/` early so keyword search can serve while
/// Stages 3–4 run, and again in Stage 5 for `vectors.usearch` and `manifest.json`.
pub fn promote_staging_item(
    staging_dir: &Path,
    active_dir: &Path,
    relative_name: &str,
) -> Result<()> {
    let src = staging_dir.join(relative_name);
    if !src.exists() {
        return Err(ZimtoniteError::Index(format!(
            "staged item missing: {}",
            src.display()
        )));
    }
    std::fs::create_dir_all(active_dir)?;
    let dst = active_dir.join(relative_name);
    let backup = active_dir.join(format!(".{relative_name}.old.{}", uuid::Uuid::new_v4()));
    let had_dst = dst.exists();

    if had_dst {
        std::fs::rename(&dst, &backup)?;
    }

    if let Err(err) = std::fs::rename(&src, &dst) {
        if had_dst && backup.exists() {
            let _ = std::fs::rename(&backup, &dst);
        }
        return Err(ZimtoniteError::Index(format!(
            "failed to promote {} to {}: {err}",
            src.display(),
            dst.display()
        )));
    }

    if had_dst && backup.exists() {
        if backup.is_dir() {
            std::fs::remove_dir_all(&backup)?;
        } else {
            std::fs::remove_file(&backup)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NormalizationKind, ProviderAdapter, VectorQuantization};
    use chrono::Utc;
    use tempfile::TempDir;

    fn sample_manifest() -> IndexManifest {
        IndexManifest {
            book_id: 1,
            book_slug: "wiki_test".to_string(),
            zim_uuid: "uuid-123".to_string(),
            chunker_version: CURRENT_CHUNKER_VERSION,
            adapter: ProviderAdapter::OpenAiCompatible,
            model_id: "embeddinggemma-2".to_string(),
            dimensions: 256,
            quantization: VectorQuantization::I8,
            normalization: NormalizationKind::L2,
            query_prompt_format: "query: ".to_string(),
            doc_prompt_format: "doc: ".to_string(),
            chunk_count: 100,
            not_found_threshold: 0.35,
            created_at: Utc::now(),
        }
    }

    #[test]
    fn manifest_roundtrip_and_staging_swap() {
        let dir = TempDir::new().expect("temp dir");
        let indexes_dir = dir.path();
        let slug = "wiki_test";

        let active = book_index_dir(indexes_dir, slug);
        std::fs::create_dir_all(&active).expect("create active");
        std::fs::write(active.join("stale.txt"), "old").expect("write stale");

        let staging = book_staging_dir(indexes_dir, slug);
        let manifest = sample_manifest();
        write_manifest_atomic(&staging, &manifest).expect("write manifest");
        std::fs::write(staging.join("vectors.usearch"), "vecbytes").expect("write vec");

        activate_staging_dir(indexes_dir, slug).expect("activate staging");

        assert!(!staging.exists());
        assert!(!active.join("stale.txt").exists());
        assert!(active.join("vectors.usearch").exists());
        let read_back = read_manifest(&active).expect("read manifest");
        assert_eq!(read_back, manifest);
    }

    #[test]
    fn verify_manifest_detects_model_and_uuid_mismatch() {
        let manifest = sample_manifest();
        let matching_provider = ProviderConfig {
            id: "p1".to_string(),
            name: "Local".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://localhost:11434/v1".to_string(),
            batch_urls: Vec::new(),
            model: "embeddinggemma-2".to_string(),
            dimensions: 256,
            api_key: None,
            is_cloud: false,
            query_prefix: None,
            doc_prefix: None,
            cost_per_million_tokens: None,
        };
        assert!(verify_manifest(&manifest, "uuid-123", Some(&matching_provider)).is_ok());

        assert!(matches!(
            verify_manifest(&manifest, "uuid-other", Some(&matching_provider)),
            Err(ZimtoniteError::ManifestMismatch(_))
        ));

        let mut wrong_dims = matching_provider.clone();
        wrong_dims.dimensions = 768;
        assert!(matches!(
            verify_manifest(&manifest, "uuid-123", Some(&wrong_dims)),
            Err(ZimtoniteError::ManifestMismatch(_))
        ));
    }
}
