//! ZIM archive reader, memory-mapped file access, and LRU cluster cache.

pub mod format;

use std::cmp::Ordering;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use lru::LruCache;
use memmap2::Mmap;
use rand::Rng;

use crate::error::{Result, ZimtoniteError};
pub use format::{DirEntryLocation, ZimDirEntry, ZimHeader};

/// Default number of decompressed ZIM clusters retained in the per-archive LRU cache.
const DEFAULT_CLUSTER_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// Maximum number of ZIM redirect hops followed before treating a chain as a loop.
const MAX_REDIRECT_HOPS: usize = 16;

/// Archive-level metadata parsed from ZIM `M/` namespace entries and header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZimMetadata {
    /// Archive UUID string.
    pub uuid: String,
    /// Human-readable ZIM title.
    pub title: String,
    /// ISO language code(s).
    pub language: String,
    /// Archive description.
    pub description: String,
    /// Snapshot date string (`YYYY-MM-DD` or `YYYY-MM`).
    pub snapshot_date: String,
    /// Total number of content/article entries.
    pub article_count: u64,
    /// Optional main page URL path inside the archive.
    pub main_page_url: Option<String>,
}

/// Resolved ZIM directory entry and optional payload bytes.
#[derive(Debug, Clone)]
pub struct ZimEntry {
    /// 0-based entry index inside the ZIM directory.
    pub entry_idx: u32,
    /// Entry URL/path within the ZIM archive.
    pub url: String,
    /// Entry title.
    pub title: String,
    /// Resolved MIME type (e.g., `text/html`, `image/png`).
    pub mime_type: String,
    /// ZIM namespace byte (e.g., `b'C'`, `b'A'`, `b'M'`).
    pub namespace: u8,
    /// Redirect target entry index if this entry is a ZIM redirect.
    pub redirect_target: Option<u32>,
    /// Decompressed entry payload bytes (empty for redirects).
    pub data: Bytes,
}

impl ZimEntry {
    /// Returns the full `{namespace}/{url}` path inside the ZIM archive.
    pub fn full_url(&self) -> String {
        format!("{}/{}", self.namespace as char, self.url)
    }

    /// Returns `true` if this entry is a ZIM redirect.
    pub fn is_redirect(&self) -> bool {
        self.redirect_target.is_some()
    }
}

/// Handle to an opened memory-mapped ZIM archive.
#[derive(Debug)]
pub struct ZimArchive {
    mmap: Mmap,
    header: ZimHeader,
    mime_types: Vec<String>,
    metadata: ZimMetadata,
    cluster_cache: Mutex<LruCache<u32, Arc<Vec<u8>>>>,
    /// Directory indices of random-article candidates, built on first need by
    /// [`Self::random_article_url`] for archives where random probing misses.
    random_candidates: OnceLock<Vec<u32>>,
}

impl ZimArchive {
    /// Opens a `.zim` archive from disk with memory mapping and an LRU cluster cache.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_cache_capacity(path, DEFAULT_CLUSTER_CACHE_CAPACITY)
    }

    /// Opens a `.zim` archive with a custom decompressed cluster cache capacity.
    pub fn open_with_cache_capacity(path: &Path, cache_capacity: NonZeroUsize) -> Result<Self> {
        let file = File::open(path).map_err(|e| {
            ZimtoniteError::Zim(format!("failed to open ZIM '{}': {e}", path.display()))
        })?;

        // SAFETY: The archive file is opened read-only and treated as immutable while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
            ZimtoniteError::Zim(format!("failed to mmap ZIM '{}': {e}", path.display()))
        })?;

        let header = format::parse_header(&mmap)?;
        let mime_types = format::parse_mime_types(&mmap, &header)?;

        let placeholder_meta = ZimMetadata {
            uuid: header.uuid.clone(),
            title: String::new(),
            language: String::new(),
            description: String::new(),
            snapshot_date: String::new(),
            article_count: 0,
            main_page_url: None,
        };

        let mut archive = Self {
            mmap,
            header,
            mime_types,
            metadata: placeholder_meta,
            cluster_cache: Mutex::new(LruCache::new(cache_capacity)),
            random_candidates: OnceLock::new(),
        };

        archive.metadata = archive.load_metadata(path)?;
        Ok(archive)
    }

    /// Returns parsed archive-level metadata.
    pub fn metadata(&self) -> Result<&ZimMetadata> {
        Ok(&self.metadata)
    }

    /// Returns the total number of directory entries in the ZIM archive.
    pub fn entry_count(&self) -> u32 {
        self.header.entry_count
    }

    /// Returns the total number of clusters in the ZIM archive.
    pub fn cluster_count(&self) -> u32 {
        self.header.cluster_count
    }

    /// Returns the parsed ZIM header.
    pub fn header(&self) -> &ZimHeader {
        &self.header
    }

    /// Reads lightweight directory metadata for `entry_idx` without decompressing any cluster.
    pub fn get_dir_entry(&self, entry_idx: u32) -> Result<Option<ZimDirEntry>> {
        if entry_idx >= self.header.entry_count {
            return Ok(None);
        }
        let dir = format::parse_dir_entry(&self.mmap, &self.header, &self.mime_types, entry_idx)?;
        Ok(Some(dir))
    }

    /// Looks up an entry by ZIM URL path (for `/content/{book}/{path}`).
    ///
    /// Accepts both namespaced paths (`C/Airship`, `M/Title`, `A/Airship`, `-/style.css`)
    /// and un-namespaced content paths (`Airship`, falling back across `C/`, `A/`, `I/`, `-/`).
    pub fn get_entry_by_url(&self, path: &str) -> Result<Option<ZimEntry>> {
        let trimmed = path.trim_start_matches('/');
        if trimmed.is_empty() {
            return Ok(None);
        }

        if let Some(dir) = self.find_dir_entry_by_path(trimmed)? {
            return self.materialize_dir_entry(dir).map(Some);
        }

        if trimmed.contains('%') {
            if let Ok(decoded) = urlencoding::decode(trimmed) {
                if decoded != trimmed {
                    if let Some(dir) = self.find_dir_entry_by_path(&decoded)? {
                        return self.materialize_dir_entry(dir).map(Some);
                    }
                }
            }
        }

        Ok(None)
    }

    /// Reads an entry by its 0-based directory index (for chunk re-extraction).
    pub fn get_entry_by_idx(&self, entry_idx: u32) -> Result<Option<ZimEntry>> {
        let Some(dir) = self.get_dir_entry(entry_idx)? else {
            return Ok(None);
        };
        self.materialize_dir_entry(dir).map(Some)
    }

    /// Follows any ZIM redirect chain starting at `entry_idx` and returns the target entry.
    pub fn resolve_redirect(&self, entry_idx: u32) -> Result<Option<ZimEntry>> {
        let Some(dir) = self.resolve_redirect_dir(entry_idx)? else {
            return Ok(None);
        };
        self.materialize_dir_entry(dir).map(Some)
    }

    /// Returns the number of non-redirect, main-article HTML candidates in `C/`/`A/`.
    ///
    /// Scans directory entries without decompressing clusters, excluding `Category:` and
    /// utility/maintenance namespaces while keeping `Portal:` pages.
    pub fn count_article_entries(&self) -> Result<u64> {
        let mut count = 0u64;
        for idx in 0..self.header.entry_count {
            if let Some(dir) = self.get_dir_entry(idx)? {
                if is_random_article_candidate(&dir) {
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Returns the `{namespace}/{url}` path of a random HTML content article.
    ///
    /// Picks uniformly among candidate articles. Random probing of directory
    /// entries is tried first (cheap, and enough for article-dense archives such
    /// as full Wikipedia). If every probe misses, as in small archives that are
    /// mostly media and redirects, it samples from a cached list of all
    /// candidates. Scanning forward from a random index instead would favour
    /// whichever article follows the longest run of non-articles.
    pub fn random_article_url(&self) -> Result<Option<String>> {
        let total = self.header.entry_count;
        if total == 0 {
            return Ok(None);
        }

        let mut rng = rand::rng();
        let probe_attempts = 64.min(total);
        for _ in 0..probe_attempts {
            let idx = rng.random_range(0..total);
            if let Some(dir) = self.get_dir_entry(idx)? {
                if self.is_usable_random_article(&dir)? {
                    return Ok(Some(dir.full_url()));
                }
            }
        }

        let candidates = self.random_candidates()?;
        if !candidates.is_empty() {
            // Candidates are pre-filtered on directory metadata only; a few may
            // still be meta-refresh stubs, so retry a bounded number of times.
            for _ in 0..32 {
                let idx = candidates[rng.random_range(0..candidates.len())];
                if let Some(dir) = self.get_dir_entry(idx)? {
                    if self.is_usable_random_article(&dir)? {
                        return Ok(Some(dir.full_url()));
                    }
                }
            }
        }

        Ok(self.metadata.main_page_url.clone())
    }

    fn random_candidates(&self) -> Result<&[u32]> {
        if let Some(list) = self.random_candidates.get() {
            return Ok(list);
        }
        let mut list = Vec::new();
        for idx in 0..self.header.entry_count {
            if let Some(dir) = self.get_dir_entry(idx)? {
                if is_random_article_candidate(&dir) {
                    list.push(idx);
                }
            }
        }
        Ok(self.random_candidates.get_or_init(|| list))
    }

    fn is_usable_random_article(&self, dir: &ZimDirEntry) -> Result<bool> {
        if !is_random_article_candidate(dir) {
            return Ok(false);
        }
        let entry = self.materialize_dir_entry(dir.clone())?;
        Ok(!is_html_meta_refresh(&entry.data))
    }

    fn resolve_redirect_dir(&self, entry_idx: u32) -> Result<Option<ZimDirEntry>> {
        let mut current = entry_idx;
        for _ in 0..=MAX_REDIRECT_HOPS {
            let Some(dir) = self.get_dir_entry(current)? else {
                return Ok(None);
            };
            match dir.location {
                DirEntryLocation::Redirect { target_idx } => {
                    current = target_idx;
                }
                _ => return Ok(Some(dir)),
            }
        }
        Err(ZimtoniteError::Zim(format!(
            "redirect loop exceeded {MAX_REDIRECT_HOPS} hops starting at entry {entry_idx}"
        )))
    }

    fn find_dir_entry_by_path(&self, path: &str) -> Result<Option<ZimDirEntry>> {
        let bytes = path.as_bytes();
        if bytes.len() >= 2 && bytes[1] == b'/' {
            let ns = bytes[0];
            let sub = &path[2..];
            if let Some(dir) = self.binary_search_entry(ns, sub)? {
                return Ok(Some(dir));
            }
        }

        for ns in [b'C', b'A', b'I', b'-'] {
            if let Some(dir) = self.binary_search_entry(ns, path)? {
                return Ok(Some(dir));
            }
        }

        Ok(None)
    }

    fn binary_search_entry(&self, ns: u8, url: &str) -> Result<Option<ZimDirEntry>> {
        let mut lo = 0u32;
        let mut hi = self.header.entry_count;
        let target_bytes = url.as_bytes();

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match format::cmp_dir_entry_key(&self.mmap, &self.header, mid, ns, target_bytes)? {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    let dir =
                        format::parse_dir_entry(&self.mmap, &self.header, &self.mime_types, mid)?;
                    return Ok(Some(dir));
                }
            }
        }
        Ok(None)
    }

    fn materialize_dir_entry(&self, dir: ZimDirEntry) -> Result<ZimEntry> {
        let (redirect_target, data) = match dir.location {
            DirEntryLocation::Redirect { target_idx } => (Some(target_idx), Bytes::new()),
            DirEntryLocation::Empty => (None, Bytes::new()),
            DirEntryLocation::Blob {
                cluster_idx,
                blob_idx,
            } => (None, self.read_blob(cluster_idx, blob_idx)?),
        };

        Ok(ZimEntry {
            entry_idx: dir.entry_idx,
            url: dir.url,
            title: dir.title,
            mime_type: dir.mime_type,
            namespace: dir.namespace,
            redirect_target,
            data,
        })
    }

    fn read_blob(&self, cluster_idx: u32, blob_idx: u32) -> Result<Bytes> {
        let (compression, extended, raw_payload) =
            format::cluster_raw_slice(&self.mmap, &self.header, cluster_idx)?;

        if format::is_uncompressed(compression) {
            return format::extract_blob(raw_payload, extended, blob_idx);
        }

        if let Some(cached) = self.cached_cluster(cluster_idx)? {
            return format::extract_blob(&cached, extended, blob_idx);
        }

        let decompressed = Arc::new(format::decompress_cluster_payload(
            compression,
            raw_payload,
        )?);
        self.insert_cached_cluster(cluster_idx, Arc::clone(&decompressed))?;
        format::extract_blob(&decompressed, extended, blob_idx)
    }

    fn cached_cluster(&self, cluster_idx: u32) -> Result<Option<Arc<Vec<u8>>>> {
        let mut cache = self
            .cluster_cache
            .lock()
            .map_err(|_| ZimtoniteError::Zim("cluster cache mutex poisoned".to_string()))?;
        Ok(cache.get(&cluster_idx).cloned())
    }

    fn insert_cached_cluster(&self, cluster_idx: u32, data: Arc<Vec<u8>>) -> Result<()> {
        let mut cache = self
            .cluster_cache
            .lock()
            .map_err(|_| ZimtoniteError::Zim("cluster cache mutex poisoned".to_string()))?;
        cache.put(cluster_idx, data);
        Ok(())
    }

    fn read_metadata_text(&self, key: &str) -> Result<Option<String>> {
        let Some(dir) = self.binary_search_entry(b'M', key)? else {
            return Ok(None);
        };
        let Some(resolved) = self.resolve_redirect_dir(dir.entry_idx)? else {
            return Ok(None);
        };
        let entry = self.materialize_dir_entry(resolved)?;
        let text = String::from_utf8_lossy(&entry.data).trim().to_string();
        if text.is_empty() {
            Ok(None)
        } else {
            Ok(Some(text))
        }
    }

    fn load_metadata(&self, path: &Path) -> Result<ZimMetadata> {
        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled ZIM")
            .to_string();

        let title = self.read_metadata_text("Title")?.unwrap_or(fallback_title);
        let language = self.read_metadata_text("Language")?.unwrap_or_default();
        let description = self.read_metadata_text("Description")?.unwrap_or_default();
        let snapshot_date = self.read_metadata_text("Date")?.unwrap_or_default();

        let article_count = match self.read_metadata_text("Counter")? {
            Some(counter) => {
                parse_counter_article_count(&counter).unwrap_or(u64::from(self.header.entry_count))
            }
            None => u64::from(self.header.entry_count),
        };

        let main_page_url = match self.header.main_page {
            Some(idx) => self.resolve_redirect_dir(idx)?.map(|dir| dir.full_url()),
            None => match self.binary_search_entry(b'W', "mainPage")? {
                Some(dir) => self
                    .resolve_redirect_dir(dir.entry_idx)?
                    .map(|resolved| resolved.full_url()),
                None => None,
            },
        };

        Ok(ZimMetadata {
            uuid: self.header.uuid.clone(),
            title,
            language,
            description,
            snapshot_date,
            article_count,
            main_page_url,
        })
    }
}

fn is_random_article_candidate(dir: &ZimDirEntry) -> bool {
    if dir.is_redirect() {
        return false;
    }
    if dir.namespace != b'C' && dir.namespace != b'A' {
        return false;
    }
    let mime_base = dir.mime_type.split(';').next().unwrap_or("").trim();
    if mime_base != "text/html" {
        return false;
    }
    !dir.url.starts_with('_') && !crate::chunker::is_non_article_namespace(&dir.url, &dir.title)
}

fn is_html_meta_refresh(data: &[u8]) -> bool {
    let head = &data[..data.len().min(1024)];
    let lower = String::from_utf8_lossy(head).to_ascii_lowercase();
    lower.contains("http-equiv=\"refresh\"") || lower.contains("http-equiv='refresh'")
}

fn parse_counter_article_count(counter: &str) -> Option<u64> {
    let mut html_count = 0u64;
    let mut found = false;
    for part in counter.split(';') {
        let Some((mime, count_str)) = part.split_once('=') else {
            continue;
        };
        let mime_base = mime.split(';').next().unwrap_or("").trim();
        if mime_base == "text/html" {
            if let Ok(count) = count_str.trim().parse::<u64>() {
                html_count += count;
                found = true;
            }
        }
    }
    found.then_some(html_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use tempfile::NamedTempFile;

    struct SyntheticEntry {
        namespace: u8,
        url: String,
        title: String,
        mime_idx: u16,
        data: Vec<u8>,
        redirect_to: Option<u32>,
    }

    fn build_synthetic_zim(
        major_version: u16,
        mime_types: &[&str],
        entries: Vec<SyntheticEntry>,
        compression: u8,
        extended_cluster: bool,
        main_page: u32,
        omit_title_ptr: bool,
    ) -> Vec<u8> {
        let mut out = vec![0u8; 80];
        let mime_list_pos = 80u64;
        for m in mime_types {
            out.extend_from_slice(m.as_bytes());
            out.push(0);
        }
        out.push(0);

        let url_ptr_pos = out.len() as u64;
        let entry_count = entries.len() as u32;
        out.resize(out.len() + entries.len() * 8, 0);

        let title_ptr_pos = if omit_title_ptr {
            u64::MAX
        } else {
            let pos = out.len() as u64;
            for i in 0..entry_count {
                out.extend_from_slice(&i.to_le_bytes());
            }
            pos
        };

        // Collect non-redirect blobs into cluster 0.
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        let mut dir_offsets = Vec::with_capacity(entries.len());
        for entry in &entries {
            dir_offsets.push(out.len() as u64);
            if let Some(target) = entry.redirect_to {
                out.extend_from_slice(&0xffffu16.to_le_bytes());
                out.push(0);
                out.push(entry.namespace);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&target.to_le_bytes());
            } else {
                let blob_idx = blobs.len() as u32;
                blobs.push(entry.data.clone());
                out.extend_from_slice(&entry.mime_idx.to_le_bytes());
                out.push(0);
                out.push(entry.namespace);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&blob_idx.to_le_bytes());
            }
            out.extend_from_slice(entry.url.as_bytes());
            out.push(0);
            out.extend_from_slice(entry.title.as_bytes());
            out.push(0);
        }

        for (i, off) in dir_offsets.iter().enumerate() {
            let p = url_ptr_pos as usize + i * 8;
            out[p..p + 8].copy_from_slice(&off.to_le_bytes());
        }

        // Build cluster 0 payload.
        let offset_size = if extended_cluster { 8 } else { 4 };
        let mut cluster_raw = Vec::new();
        let mut cur_off = (blobs.len() + 1) * offset_size;
        for b in &blobs {
            if extended_cluster {
                cluster_raw.extend_from_slice(&(cur_off as u64).to_le_bytes());
            } else {
                cluster_raw.extend_from_slice(&(cur_off as u32).to_le_bytes());
            }
            cur_off += b.len();
        }
        if extended_cluster {
            cluster_raw.extend_from_slice(&(cur_off as u64).to_le_bytes());
        } else {
            cluster_raw.extend_from_slice(&(cur_off as u32).to_le_bytes());
        }
        for b in &blobs {
            cluster_raw.extend_from_slice(b);
        }

        let compressed_payload = match compression {
            1 => cluster_raw,
            4 => {
                let mut enc = xz2::write::XzEncoder::new(Vec::new(), 6);
                enc.write_all(&cluster_raw).unwrap();
                enc.finish().unwrap()
            }
            5 => zstd::encode_all(&cluster_raw[..], 3).unwrap(),
            other => panic!("unexpected test compression {other}"),
        };

        let cluster_ptr_pos = out.len() as u64;
        let cluster_pos = cluster_ptr_pos + 8;
        out.extend_from_slice(&cluster_pos.to_le_bytes());

        let info = (compression & 0x0f) | if extended_cluster { 0x10 } else { 0 };
        out.push(info);
        out.extend_from_slice(&compressed_payload);

        let checksum_pos = out.len() as u64;
        out.extend_from_slice(&[0u8; 16]);

        // Write 80-byte header.
        out[0..4].copy_from_slice(&0x044d_495au32.to_le_bytes());
        out[4..6].copy_from_slice(&major_version.to_le_bytes());
        out[6..8].copy_from_slice(&3u16.to_le_bytes());
        out[8..24].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        out[24..28].copy_from_slice(&entry_count.to_le_bytes());
        out[28..32].copy_from_slice(&1u32.to_le_bytes());
        out[32..40].copy_from_slice(&url_ptr_pos.to_le_bytes());
        out[40..48].copy_from_slice(&title_ptr_pos.to_le_bytes());
        out[48..56].copy_from_slice(&cluster_ptr_pos.to_le_bytes());
        out[56..64].copy_from_slice(&mime_list_pos.to_le_bytes());
        out[64..68].copy_from_slice(&main_page.to_le_bytes());
        out[68..72].copy_from_slice(&u32::MAX.to_le_bytes());
        out[72..80].copy_from_slice(&checksum_pos.to_le_bytes());

        out
    }

    fn write_temp_zim(bytes: &[u8]) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(bytes).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn test_synthetic_v6_zstd_extended_and_redirects() {
        // Sorted by (namespace, url): C/Airship (0), C/Alias (1 -> 0), M/Counter (2), M/Title (3)
        let bytes = build_synthetic_zim(
            6,
            &["text/html", "text/plain"],
            vec![
                SyntheticEntry {
                    namespace: b'C',
                    url: "Airship".to_string(),
                    title: "Airship".to_string(),
                    mime_idx: 0,
                    data: b"<h1>Airship</h1><p>Dirigible</p>".to_vec(),
                    redirect_to: None,
                },
                SyntheticEntry {
                    namespace: b'C',
                    url: "Zeppelin".to_string(),
                    title: "Zeppelin".to_string(),
                    mime_idx: 0xffff,
                    data: Vec::new(),
                    redirect_to: Some(0),
                },
                SyntheticEntry {
                    namespace: b'M',
                    url: "Counter".to_string(),
                    title: String::new(),
                    mime_idx: 1,
                    data: b"text/html=1;image/png=0".to_vec(),
                    redirect_to: None,
                },
                SyntheticEntry {
                    namespace: b'M',
                    url: "Title".to_string(),
                    title: String::new(),
                    mime_idx: 1,
                    data: b"Synthetic ZIM".to_vec(),
                    redirect_to: None,
                },
            ],
            5,    // zstd
            true, // 64-bit extended cluster offsets
            1,    // main_page points to redirect C/Zeppelin -> C/Airship
            true, // titlePtrPos = u64::MAX
        );

        let tmp = write_temp_zim(&bytes);
        let archive = ZimArchive::open(tmp.path()).unwrap();
        let meta = archive.metadata().unwrap();
        assert_eq!(meta.title, "Synthetic ZIM");
        assert_eq!(meta.article_count, 1);
        assert_eq!(meta.main_page_url.as_deref(), Some("C/Airship"));
        assert_eq!(archive.entry_count(), 4);

        // Both C/Airship and un-namespaced Airship resolve identically.
        let by_full = archive.get_entry_by_url("C/Airship").unwrap().unwrap();
        let by_short = archive.get_entry_by_url("Airship").unwrap().unwrap();
        assert_eq!(by_full.entry_idx, 0);
        assert_eq!(by_short.entry_idx, 0);
        assert_eq!(by_full.data.as_ref(), b"<h1>Airship</h1><p>Dirigible</p>");

        // Redirect entry and resolution.
        let redir = archive.get_entry_by_url("Zeppelin").unwrap().unwrap();
        assert_eq!(redir.redirect_target, Some(0));
        assert!(redir.data.is_empty());
        let resolved = archive.resolve_redirect(redir.entry_idx).unwrap().unwrap();
        assert_eq!(resolved.url, "Airship");
        assert_eq!(resolved.data.as_ref(), b"<h1>Airship</h1><p>Dirigible</p>");

        // Random article picks C/Airship.
        let random_url = archive.random_article_url().unwrap().unwrap();
        assert_eq!(random_url, "C/Airship");
    }

    #[test]
    fn random_article_is_uniform_when_articles_are_sparse() {
        // Two articles separated by a long run of images: scanning forward from
        // a random index would almost always land on "Beta".
        let mut entries = vec![SyntheticEntry {
            namespace: b'C',
            url: "Alpha".to_string(),
            title: "Alpha".to_string(),
            mime_idx: 0,
            data: b"<h1>Alpha</h1>".to_vec(),
            redirect_to: None,
        }];
        for i in 0..400 {
            entries.push(SyntheticEntry {
                namespace: b'C',
                url: format!("Alpha_img_{i:03}.png"),
                title: String::new(),
                mime_idx: 1,
                data: vec![0x89, b'P', b'N', b'G'],
                redirect_to: None,
            });
        }
        entries.push(SyntheticEntry {
            namespace: b'C',
            url: "Beta".to_string(),
            title: "Beta".to_string(),
            mime_idx: 0,
            data: b"<h1>Beta</h1>".to_vec(),
            redirect_to: None,
        });
        let bytes = build_synthetic_zim(6, &["text/html", "image/png"], entries, 5, false, 0, true);
        let tmp = write_temp_zim(&bytes);
        let archive = ZimArchive::open(tmp.path()).unwrap();

        let mut alpha = 0;
        let mut beta = 0;
        for _ in 0..400 {
            match archive.random_article_url().unwrap().as_deref() {
                Some("C/Alpha") => alpha += 1,
                Some("C/Beta") => beta += 1,
                other => panic!("unexpected random pick {other:?}"),
            }
        }
        // Uniform gives ~200 each; the old forward scan gave Alpha only when a
        // probe hit it directly (~15%). P(alpha < 120 | uniform) is negligible.
        assert!(alpha >= 120 && beta >= 120, "alpha={alpha} beta={beta}");
    }

    #[test]
    fn test_synthetic_v5_xz_cluster() {
        let bytes = build_synthetic_zim(
            5,
            &["text/html", "image/png"],
            vec![
                SyntheticEntry {
                    namespace: b'A',
                    url: "Solar_System".to_string(),
                    title: "Solar System".to_string(),
                    mime_idx: 0,
                    data: b"<p>Eight planets</p>".to_vec(),
                    redirect_to: None,
                },
                SyntheticEntry {
                    namespace: b'I',
                    url: "sun.png".to_string(),
                    title: String::new(),
                    mime_idx: 1,
                    data: vec![0x89, b'P', b'N', b'G'],
                    redirect_to: None,
                },
            ],
            4,     // xz
            false, // 32-bit offsets
            0,
            false,
        );

        let tmp = write_temp_zim(&bytes);
        let archive = ZimArchive::open(tmp.path()).unwrap();
        let entry = archive.get_entry_by_url("Solar_System").unwrap().unwrap();
        assert_eq!(entry.namespace, b'A');
        assert_eq!(entry.data.as_ref(), b"<p>Eight planets</p>");

        let img = archive.get_entry_by_url("I/sun.png").unwrap().unwrap();
        assert_eq!(img.mime_type, "image/png");
        assert_eq!(img.data.as_ref(), &[0x89, b'P', b'N', b'G']);
    }

    #[test]
    fn test_synthetic_uncompressed_cluster() {
        let bytes = build_synthetic_zim(
            6,
            &["text/plain"],
            vec![SyntheticEntry {
                namespace: b'C',
                url: "hello.txt".to_string(),
                title: "Hello".to_string(),
                mime_idx: 0,
                data: b"plain uncompressed blob".to_vec(),
                redirect_to: None,
            }],
            1, // uncompressed
            false,
            u32::MAX,
            true,
        );

        let tmp = write_temp_zim(&bytes);
        let archive = ZimArchive::open(tmp.path()).unwrap();
        let entry = archive.get_entry_by_url("hello.txt").unwrap().unwrap();
        assert_eq!(entry.data.as_ref(), b"plain uncompressed blob");
    }

    fn locate_real_test_zim() -> Option<PathBuf> {
        if let Ok(env_path) = std::env::var("ZIMTONITE_TEST_ZIM") {
            let p = PathBuf::from(env_path);
            if p.exists() {
                return Some(p);
            }
        }
        let local = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("zims/wikipedia_en_100_full_2026-11.zim");
        if local.exists() {
            return Some(local);
        }
        None
    }

    #[test]
    fn test_real_wikipedia_100_zim() {
        let Some(zim_path) = locate_real_test_zim() else {
            eprintln!("skipping real ZIM test: zims/wikipedia_en_100_full_2026-11.zim not found");
            return;
        };

        let archive = ZimArchive::open(&zim_path).unwrap();
        assert_eq!(archive.header().major_version, 6);
        assert_eq!(archive.header().minor_version, 3);
        assert_eq!(archive.entry_count(), 52_402);
        assert_eq!(archive.cluster_count(), 379);

        let meta = archive.metadata().unwrap();
        assert_eq!(meta.title, "Wikipedia 100");
        assert_eq!(meta.language, "eng");
        assert_eq!(meta.snapshot_date, "2026-11-18");
        assert_eq!(meta.article_count, 43_687);
        assert_eq!(meta.main_page_url.as_deref(), Some("C/index"));

        let filtered_count = archive.count_article_entries().unwrap();
        assert!(filtered_count > 100 && filtered_count < 2_000);

        // Main page reads cleanly with both C/ prefix and without.
        let main_a = archive.get_entry_by_url("C/index").unwrap().unwrap();
        let main_b = archive.get_entry_by_url("index").unwrap().unwrap();
        assert_eq!(main_a.entry_idx, main_b.entry_idx);
        assert_eq!(main_a.mime_type, "text/html");
        assert!(!main_a.data.is_empty());

        // Real article reads cleanly.
        let elvis = archive.get_entry_by_url("Elvis_Presley").unwrap().unwrap();
        assert_eq!(elvis.title, "Elvis Presley");
        assert_eq!(elvis.mime_type, "text/html");
        let html = std::str::from_utf8(&elvis.data).unwrap();
        assert!(html.contains("Elvis Presley"));

        // Redirect entry resolves to Elvis_Presley.
        let redir = archive
            .get_entry_by_url("(Keep_Your)_Hands_Off_(Of_It)")
            .unwrap()
            .unwrap();
        assert!(redir.is_redirect());
        assert!(redir.data.is_empty());
        let resolved = archive.resolve_redirect(redir.entry_idx).unwrap().unwrap();
        assert_eq!(resolved.url, "Elvis_Presley");

        // Binary media entry (WebP image) reads cleanly.
        let media = archive
            .get_entry_by_url("_assets_/d1f33b1cb42dc60ec0e42c6954875701/James_Brown_1996_(HQ).jpg")
            .unwrap()
            .unwrap();
        assert_eq!(media.mime_type, "image/webp");
        assert!(media.data.starts_with(b"RIFF"));

        // Random article returns a valid HTML content URL.
        let rand_url = archive.random_article_url().unwrap().unwrap();
        let rand_entry = archive.get_entry_by_url(&rand_url).unwrap().unwrap();
        assert!(!rand_entry.is_redirect());
        assert!(rand_entry.mime_type.starts_with("text/html"));
        assert!(!is_html_meta_refresh(&rand_entry.data));
    }

    #[test]
    fn test_redirect_loop_and_invalid_header() {
        let bytes = build_synthetic_zim(
            6,
            &["text/html"],
            vec![
                SyntheticEntry {
                    namespace: b'C',
                    url: "A".to_string(),
                    title: "A".to_string(),
                    mime_idx: 0xffff,
                    data: Vec::new(),
                    redirect_to: Some(1),
                },
                SyntheticEntry {
                    namespace: b'C',
                    url: "B".to_string(),
                    title: "B".to_string(),
                    mime_idx: 0xffff,
                    data: Vec::new(),
                    redirect_to: Some(0),
                },
            ],
            5,
            false,
            u32::MAX,
            true,
        );
        let tmp = write_temp_zim(&bytes);
        let archive = ZimArchive::open(tmp.path()).unwrap();
        let err = archive.resolve_redirect(0).unwrap_err();
        assert!(err.to_string().contains("redirect loop"));

        let bad_tmp = write_temp_zim(
            b"NOTAZIMFILE00000000000000000000000000000000000000000000000000000000000000000000000",
        );
        assert!(ZimArchive::open(bad_tmp.path()).is_err());
    }
}
