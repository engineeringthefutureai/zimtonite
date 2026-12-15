//! Portable `.tar.zst` index bundle export and import.
//!
//! Because v2 `chunk_id`s are derived deterministically from `zim_uuid`,
//! Tantivy keyword indexes and usearch vector indexes built on one host can
//! be exported, transferred, and merged additively on another host.

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Result, ZimtoniteError};
use crate::index::manifest::{
    book_index_dir, promote_staging_item, read_manifest, verify_manifest, write_manifest_atomic,
    MANIFEST_FILENAME, TANTIVY_SUBDIR, VECTORS_FILENAME,
};
use crate::index::tantivy_store::TantivyBookIndex;
use crate::index::vector_store::VectorBookIndex;
use crate::types::{
    BookRecord, IndexManifest, IndexStatus, NormalizationKind, CURRENT_CHUNKER_VERSION,
};

/// Bundle format version stored inside `bundle.json`.
pub const BUNDLE_FORMAT_VERSION: u32 = 1;
/// Metadata filename embedded at the root of every `.tar.zst` index bundle.
pub const BUNDLE_METADATA_FILENAME: &str = "bundle.json";

/// Subset of per-book index artifacts to include in an exported bundle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleParts {
    /// Include all available artifacts (`tantivy/`, `vectors.usearch`, `manifest.json`).
    #[default]
    All,
    /// Include only the Tantivy BM25 keyword index (`tantivy/`).
    Keyword,
    /// Include only the usearch vector index and `manifest.json`.
    Semantic,
}

impl BundleParts {
    /// Canonical lowercase string identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Keyword => "keyword",
            Self::Semantic => "semantic",
        }
    }
}

impl fmt::Display for BundleParts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BundleParts {
    type Err = ZimtoniteError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "keyword" | "bm25" => Ok(Self::Keyword),
            "semantic" | "vectors" => Ok(Self::Semantic),
            other => Err(ZimtoniteError::Validation(format!(
                "unknown bundle parts selector '{other}' (expected all, keyword, or semantic)"
            ))),
        }
    }
}

/// Self-describing metadata header stored inside every bundle as `bundle.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleMetadata {
    /// Bundle format version (`1`).
    pub format_version: u32,
    /// Source book slug.
    pub book_slug: String,
    /// Source ZIM archive UUID (must match destination ZIM).
    pub zim_uuid: String,
    /// Chunker version used when building the packaged indexes.
    pub chunker_version: u32,
    /// Whether `tantivy/` is packaged inside the archive.
    pub has_tantivy: bool,
    /// Whether `vectors.usearch` and `manifest.json` are packaged inside the archive.
    pub has_vectors: bool,
    /// Whether `manifest.json` is packaged inside the archive.
    pub has_manifest: bool,
    /// Recorded article count from the source book.
    pub article_count: Option<u64>,
    /// Recorded chunk count when known.
    pub chunk_count: Option<u64>,
    /// Bundle creation timestamp.
    pub created_at: DateTime<Utc>,
}

/// Outcome returned by [`import_book_bundle`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImportBundleReport {
    /// Target book slug on the destination instance.
    pub book_slug: String,
    /// True if `tantivy/` was imported and promoted.
    pub imported_tantivy: bool,
    /// True if `vectors.usearch` and `manifest.json` were imported and promoted.
    pub imported_vectors: bool,
    /// Resulting active index status of `target_book` after merging components.
    pub resulting_status: IndexStatus,
    /// Active manifest after import, if present.
    pub manifest: Option<IndexManifest>,
    /// Article count recorded in bundle metadata, if any.
    pub article_count: Option<u64>,
    /// Chunk count verified during import, if any.
    pub chunk_count: Option<u64>,
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Streams requested index components for `book` into a `.tar.zst` archive written to `writer`.
pub fn export_book_bundle<W: Write>(
    indexes_dir: &Path,
    book: &BookRecord,
    writer: W,
    parts: BundleParts,
) -> Result<BundleMetadata> {
    let active_dir = book_index_dir(indexes_dir, &book.slug);
    let tantivy_dir = active_dir.join(TANTIVY_SUBDIR);
    let vectors_path = active_dir.join(VECTORS_FILENAME);
    let manifest_file = active_dir.join(MANIFEST_FILENAME);

    let want_tantivy = matches!(parts, BundleParts::All | BundleParts::Keyword);
    let want_semantic = matches!(parts, BundleParts::All | BundleParts::Semantic);

    let has_tantivy = want_tantivy && tantivy_dir.exists();
    let has_vectors = want_semantic && vectors_path.exists() && manifest_file.exists();
    let has_manifest = has_vectors;

    if !has_tantivy && !has_vectors {
        return Err(ZimtoniteError::NotFound(format!(
            "no {} index artifacts available to export for '{}'",
            parts, book.slug
        )));
    }

    let manifest = if has_manifest {
        let m = read_manifest(&active_dir)?;
        verify_manifest(&m, &book.uuid, None)?;
        Some(m)
    } else {
        None
    };

    let chunk_count = if let Some(ref m) = manifest {
        Some(m.chunk_count)
    } else if has_tantivy {
        TantivyBookIndex::open_readonly(&tantivy_dir)
            .ok()
            .and_then(|idx| idx.doc_count().ok())
    } else {
        None
    };

    let metadata = BundleMetadata {
        format_version: BUNDLE_FORMAT_VERSION,
        book_slug: book.slug.clone(),
        zim_uuid: book.uuid.clone(),
        chunker_version: book.chunker_version.unwrap_or(CURRENT_CHUNKER_VERSION),
        has_tantivy,
        has_vectors,
        has_manifest,
        article_count: (book.article_count > 0).then_some(book.article_count),
        chunk_count,
        created_at: Utc::now(),
    };
    let meta_bytes = serde_json::to_vec_pretty(&metadata)?;

    let encoder = zstd::Encoder::new(writer, 3)?;
    let mut builder = tar::Builder::new(encoder);

    let mut header = tar::Header::new_gnu();
    header.set_size(meta_bytes.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    builder.append_data(&mut header, BUNDLE_METADATA_FILENAME, &meta_bytes[..])?;

    if has_tantivy {
        builder.append_dir_all(TANTIVY_SUBDIR, &tantivy_dir)?;
    }
    if has_vectors {
        builder.append_path_with_name(&vectors_path, VECTORS_FILENAME)?;
        builder.append_path_with_name(&manifest_file, MANIFEST_FILENAME)?;
    }

    builder.finish()?;
    let encoder = builder.into_inner()?;
    encoder.finish()?;
    Ok(metadata)
}

/// Reads only `bundle.json` from a `.tar.zst` index bundle file without extracting large payloads.
pub fn peek_bundle_metadata(path: &Path) -> Result<BundleMetadata> {
    let file = File::open(path)?;
    let decoder = zstd::Decoder::new(file)?;
    let mut archive = tar::Archive::new(decoder);

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        let raw_path = entry.path()?.into_owned();
        if let Ok(clean) = sanitize_bundle_rel_path(&raw_path) {
            if clean == Path::new(BUNDLE_METADATA_FILENAME) {
                let mut buf = Vec::new();
                entry.read_to_end(&mut buf)?;
                let meta: BundleMetadata = serde_json::from_slice(&buf)?;
                return Ok(meta);
            }
        }
    }

    Err(ZimtoniteError::Validation(format!(
        "bundle {} does not contain {}",
        path.display(),
        BUNDLE_METADATA_FILENAME
    )))
}

/// Validates and atomically imports a `.tar.zst` bundle stream for `target_book`.
///
/// Unpacks to a staging directory under `staging_root`, validates `zim_uuid`,
/// `chunker_version`, and index readability, then promotes components atomically
/// into `indexes/<slug>/` without removing pre-existing complementary components.
pub fn import_book_bundle<R: Read>(
    indexes_dir: &Path,
    staging_root: &Path,
    target_book: &BookRecord,
    reader: R,
) -> Result<ImportBundleReport> {
    std::fs::create_dir_all(staging_root)?;
    let unpack_dir = staging_root.join(format!(".bundle-import-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&unpack_dir)?;
    let _cleanup = TempDirGuard(unpack_dir.clone());

    let decoder = zstd::Decoder::new(reader)?;
    let mut archive = tar::Archive::new(decoder);

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        let entry_type = entry.header().entry_type();
        if !matches!(
            entry_type,
            tar::EntryType::Regular | tar::EntryType::Directory
        ) {
            return Err(ZimtoniteError::Validation(format!(
                "unsupported entry type in index bundle: {entry_type:?}"
            )));
        }

        let raw_path = entry.path()?.into_owned();
        let rel_path = sanitize_bundle_rel_path(&raw_path)?;
        if rel_path.as_os_str().is_empty() {
            continue;
        }
        let dest_path = unpack_dir.join(&rel_path);

        if entry_type == tar::EntryType::Directory {
            std::fs::create_dir_all(&dest_path)?;
        } else {
            if let Some(parent) = dest_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = File::create(&dest_path)?;
            std::io::copy(&mut entry, &mut out)?;
            out.flush()?;
        }
    }

    let meta_path = unpack_dir.join(BUNDLE_METADATA_FILENAME);
    if !meta_path.exists() {
        return Err(ZimtoniteError::Validation(format!(
            "missing {} in index bundle",
            BUNDLE_METADATA_FILENAME
        )));
    }
    let meta: BundleMetadata = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
    if meta.format_version != BUNDLE_FORMAT_VERSION {
        return Err(ZimtoniteError::Validation(format!(
            "unsupported bundle format version {}",
            meta.format_version
        )));
    }
    if meta.zim_uuid != target_book.uuid {
        return Err(ZimtoniteError::ManifestMismatch(format!(
            "bundle ZIM UUID {} does not match target book '{}' ({})",
            meta.zim_uuid, target_book.slug, target_book.uuid
        )));
    }
    if meta.chunker_version != CURRENT_CHUNKER_VERSION {
        return Err(ZimtoniteError::ManifestMismatch(format!(
            "bundle chunker version v{} does not match binary v{}",
            meta.chunker_version, CURRENT_CHUNKER_VERSION
        )));
    }

    let staged_tantivy = unpack_dir.join(TANTIVY_SUBDIR);
    let staged_vectors = unpack_dir.join(VECTORS_FILENAME);
    let staged_manifest = unpack_dir.join(MANIFEST_FILENAME);

    let mut verified_chunks = meta.chunk_count;
    let imported_tantivy = staged_tantivy.exists();
    if imported_tantivy {
        let tantivy = TantivyBookIndex::open_readonly(&staged_tantivy)?;
        let docs = tantivy.doc_count()?;
        verified_chunks = Some(docs);
    }

    let imported_vectors = staged_vectors.exists() || staged_manifest.exists();
    let mut updated_manifest = None;
    if imported_vectors {
        if !staged_vectors.exists() || !staged_manifest.exists() {
            return Err(ZimtoniteError::Validation(
                "semantic bundle must contain both vectors.usearch and manifest.json".to_string(),
            ));
        }
        let mut manifest = read_manifest(&unpack_dir)?;
        verify_manifest(&manifest, &target_book.uuid, None)?;
        let vec_index = VectorBookIndex::view(&staged_vectors, manifest.normalization)?;
        let probe = vec![0.0_f32; manifest.dimensions as usize];
        let _ = vec_index.search(&probe, 1)?;
        drop(vec_index);

        manifest.book_id = target_book.id;
        manifest.book_slug = target_book.slug.clone();
        write_manifest_atomic(&unpack_dir, &manifest)?;
        verified_chunks.get_or_insert(manifest.chunk_count);
        updated_manifest = Some(manifest);
    }

    if !imported_tantivy && !imported_vectors {
        return Err(ZimtoniteError::Validation(
            "bundle contained neither tantivy/ nor vectors.usearch".to_string(),
        ));
    }

    let active_dir = book_index_dir(indexes_dir, &target_book.slug);
    std::fs::create_dir_all(&active_dir)?;
    if imported_tantivy {
        promote_staging_item(&unpack_dir, &active_dir, TANTIVY_SUBDIR)?;
    }
    if imported_vectors {
        promote_staging_item(&unpack_dir, &active_dir, VECTORS_FILENAME)?;
        promote_staging_item(&unpack_dir, &active_dir, MANIFEST_FILENAME)?;
    }

    let has_tantivy_now = active_dir.join(TANTIVY_SUBDIR).exists();
    let active_manifest = updated_manifest.or_else(|| read_manifest(&active_dir).ok());
    let has_vectors_now = active_dir.join(VECTORS_FILENAME).exists()
        && active_manifest
            .as_ref()
            .is_some_and(|m| verify_manifest(m, &target_book.uuid, None).is_ok());

    let resulting_status = if has_tantivy_now && has_vectors_now {
        IndexStatus::Semantic
    } else if has_tantivy_now {
        IndexStatus::Keyword
    } else {
        let _ = NormalizationKind::L2;
        IndexStatus::None
    };

    Ok(ImportBundleReport {
        book_slug: target_book.slug.clone(),
        imported_tantivy,
        imported_vectors,
        resulting_status,
        manifest: active_manifest,
        article_count: meta.article_count,
        chunk_count: verified_chunks,
    })
}

fn sanitize_bundle_rel_path(path: &Path) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => clean.push(seg),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ZimtoniteError::Validation(format!(
                    "unsafe path in bundle archive: {}",
                    path.display()
                )));
            }
        }
    }

    if clean.as_os_str().is_empty() {
        return Ok(clean);
    }

    let first = clean
        .components()
        .next()
        .and_then(|c| c.as_os_str().to_str())
        .unwrap_or("");
    let allowed = first == BUNDLE_METADATA_FILENAME
        || first == MANIFEST_FILENAME
        || first == VECTORS_FILENAME
        || first == TANTIVY_SUBDIR;
    if !allowed {
        return Err(ZimtoniteError::Validation(format!(
            "unexpected entry '{}' in index bundle",
            clean.display()
        )));
    }
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::chunk_article_for_zim;
    use crate::index::DEFAULT_TANTIVY_HEAP_BYTES;
    use crate::types::{NormalizationKind, ProviderAdapter, VectorQuantization};
    use tempfile::TempDir;

    fn sample_book(id: u32, slug: &str, uuid: &str) -> BookRecord {
        let now = Utc::now();
        BookRecord {
            id,
            slug: slug.to_string(),
            filename: format!("{slug}.zim"),
            title: "Sample".to_string(),
            language: "en".to_string(),
            description: String::new(),
            snapshot_date: "2026-11".to_string(),
            article_count: 1,
            size_bytes: 1024,
            uuid: uuid.to_string(),
            index_status: IndexStatus::Semantic,
            allow_scripts: false,
            chunker_version: Some(CURRENT_CHUNKER_VERSION),
            provider_id: Some("prov-1".to_string()),
            created_at: now,
            updated_at: now,
        }
    }

    #[test]
    fn split_export_and_merge_import_preserve_complementary_components() {
        let src_dir = TempDir::new().expect("src");
        let dst_dir = TempDir::new().expect("dst");
        let src_book = sample_book(7, "src_wiki", "uuid-portable-1");
        let dst_book = sample_book(99, "dst_wiki", "uuid-portable-1");

        let chunks = chunk_article_for_zim(
            &src_book.uuid,
            10,
            "Mars",
            "<p>Mars is the fourth planet from the Sun.</p>",
        )
        .expect("chunks");
        assert_eq!(chunks.len(), 1);

        let src_active = book_index_dir(src_dir.path(), &src_book.slug);
        let tantivy = TantivyBookIndex::create_or_open(&src_active.join(TANTIVY_SUBDIR))
            .expect("create tantivy");
        let mut writer = tantivy.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer.add_chunk(&chunks[0], &[]).expect("add");
        writer.commit().expect("commit");
        drop(writer);
        drop(tantivy);

        let vec_idx =
            VectorBookIndex::new(8, VectorQuantization::I8, NormalizationKind::L2).expect("vec");
        vec_idx
            .add(chunks[0].pointer.chunk_id, &[1.0_f32; 8])
            .expect("add vec");
        vec_idx
            .save(&src_active.join(VECTORS_FILENAME))
            .expect("save vec");

        let manifest = IndexManifest {
            book_id: src_book.id,
            book_slug: src_book.slug.clone(),
            zim_uuid: src_book.uuid.clone(),
            chunker_version: CURRENT_CHUNKER_VERSION,
            adapter: ProviderAdapter::OpenAiCompatible,
            model_id: "embeddinggemma-2".to_string(),
            dimensions: 8,
            quantization: VectorQuantization::I8,
            normalization: NormalizationKind::L2,
            query_prompt_format: String::new(),
            doc_prompt_format: String::new(),
            chunk_count: 1,
            not_found_threshold: 0.71,
            created_at: Utc::now(),
        };
        write_manifest_atomic(&src_active, &manifest).expect("manifest");

        // Export keyword and semantic bundles separately.
        let kw_bundle_path = src_dir.path().join("kw.tar.zst");
        export_book_bundle(
            src_dir.path(),
            &src_book,
            File::create(&kw_bundle_path).expect("kw file"),
            BundleParts::Keyword,
        )
        .expect("export kw");

        let sem_bundle_path = src_dir.path().join("sem.tar.zst");
        export_book_bundle(
            src_dir.path(),
            &src_book,
            File::create(&sem_bundle_path).expect("sem file"),
            BundleParts::Semantic,
        )
        .expect("export sem");

        let peek = peek_bundle_metadata(&sem_bundle_path).expect("peek");
        assert!(peek.has_vectors);
        assert!(!peek.has_tantivy);

        // Import keyword first -> Keyword.
        let r1 = import_book_bundle(
            dst_dir.path(),
            dst_dir.path(),
            &dst_book,
            File::open(&kw_bundle_path).expect("open kw"),
        )
        .expect("import kw");
        assert!(r1.imported_tantivy);
        assert!(!r1.imported_vectors);
        assert_eq!(r1.resulting_status, IndexStatus::Keyword);

        // Import semantic next -> Semantic, preserving Tantivy!
        let r2 = import_book_bundle(
            dst_dir.path(),
            dst_dir.path(),
            &dst_book,
            File::open(&sem_bundle_path).expect("open sem"),
        )
        .expect("import sem");
        assert!(!r2.imported_tantivy);
        assert!(r2.imported_vectors);
        assert_eq!(r2.resulting_status, IndexStatus::Semantic);
        assert_eq!(r2.manifest.expect("manifest").book_id, dst_book.id);

        // Destination can look up the exact same portable chunk_id in both indexes.
        let dst_active = book_index_dir(dst_dir.path(), &dst_book.slug);
        let dst_tantivy =
            TantivyBookIndex::open_readonly(&dst_active.join(TANTIVY_SUBDIR)).expect("open");
        let hits = dst_tantivy.search_bm25("fourth planet", 5).expect("bm25");
        assert_eq!(hits[0].pointer.chunk_id, chunks[0].pointer.chunk_id);
        let dst_vec =
            VectorBookIndex::view(&dst_active.join(VECTORS_FILENAME), NormalizationKind::L2)
                .expect("vec view");
        assert_eq!(dst_vec.search(&[1.0_f32; 8], 1).expect("vec").len(), 1);
    }

    #[test]
    fn rejects_uuid_mismatch_and_unsafe_paths() {
        assert!(sanitize_bundle_rel_path(Path::new("../escape.txt")).is_err());
        assert!(sanitize_bundle_rel_path(Path::new("/abs/escape.txt")).is_err());

        let dir = TempDir::new().expect("dir");
        let bad_bundle = dir.path().join("unexpected.tar.zst");
        {
            let f = File::create(&bad_bundle).expect("file");
            let enc = zstd::Encoder::new(f, 3).expect("enc");
            let mut builder = tar::Builder::new(enc);
            let mut hdr = tar::Header::new_gnu();
            let payload = b"evil";
            hdr.set_size(payload.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            builder
                .append_data(&mut hdr, "evil.txt", &payload[..])
                .expect("append");
            builder.finish().expect("finish");
            builder.into_inner().expect("enc").finish().expect("zstd");
        }

        let book = sample_book(1, "test_book", "uuid-good");
        let err = import_book_bundle(
            dir.path(),
            dir.path(),
            &book,
            File::open(&bad_bundle).expect("open"),
        )
        .unwrap_err();
        assert!(matches!(err, ZimtoniteError::Validation(_)));

        // Valid archive with mismatched ZIM UUID is rejected.
        let meta = BundleMetadata {
            format_version: BUNDLE_FORMAT_VERSION,
            book_slug: "other".to_string(),
            zim_uuid: "uuid-other".to_string(),
            chunker_version: CURRENT_CHUNKER_VERSION,
            has_tantivy: false,
            has_vectors: false,
            has_manifest: false,
            article_count: None,
            chunk_count: None,
            created_at: Utc::now(),
        };
        let mismatch_bundle = dir.path().join("mismatch.tar.zst");
        {
            let f = File::create(&mismatch_bundle).expect("file");
            let enc = zstd::Encoder::new(f, 3).expect("enc");
            let mut builder = tar::Builder::new(enc);
            let bytes = serde_json::to_vec(&meta).expect("json");
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(bytes.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            builder
                .append_data(&mut hdr, BUNDLE_METADATA_FILENAME, &bytes[..])
                .expect("append");
            builder.finish().expect("finish");
            builder.into_inner().expect("enc").finish().expect("zstd");
        }
        let err2 = import_book_bundle(
            dir.path(),
            dir.path(),
            &book,
            File::open(&mismatch_bundle).expect("open"),
        )
        .unwrap_err();
        assert!(matches!(err2, ZimtoniteError::ManifestMismatch(_)));
    }
}
