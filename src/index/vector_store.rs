//! Pointer-only usearch HNSW vector index store.
//!
//! Stores dense chunk embeddings keyed by `chunk_id` (`u64`) using cosine
//! distance and supports configurable scalar quantization (`f32`, `f16`, `i8`)
//! plus memory-mapped `view()` opening for serving.

use std::path::Path;

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::error::{Result, ZimtoniteError};
use crate::types::{NormalizationKind, VectorQuantization};

/// A single nearest-neighbor match from usearch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorHit {
    /// Unique chunk identifier matching [`crate::types::ChunkPointer::chunk_id`].
    pub chunk_id: u64,
    /// Cosine similarity (`1.0 - distance`).
    pub similarity: f32,
    /// Raw usearch cosine distance.
    pub distance: f32,
}

/// Thread-safe wrapper around a per-book `usearch::Index`.
pub struct VectorBookIndex {
    inner: Index,
    dimensions: usize,
    quantization: VectorQuantization,
    normalization: NormalizationKind,
}

impl std::fmt::Debug for VectorBookIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorBookIndex")
            .field("dimensions", &self.dimensions)
            .field("quantization", &self.quantization)
            .field("normalization", &self.normalization)
            .field("len", &self.inner.size())
            .finish()
    }
}

impl VectorBookIndex {
    /// Creates an empty in-memory vector index configured for cosine distance.
    pub fn new(
        dimensions: usize,
        quantization: VectorQuantization,
        normalization: NormalizationKind,
    ) -> Result<Self> {
        if dimensions == 0 {
            return Err(ZimtoniteError::Validation(
                "vector dimensions must be greater than zero".to_string(),
            ));
        }

        let options = IndexOptions {
            dimensions,
            metric: MetricKind::Cos,
            quantization: to_scalar_kind(quantization),
            ..Default::default()
        };
        let inner = Index::new(&options).map_err(|err| {
            ZimtoniteError::Index(format!("failed to create usearch index: {err}"))
        })?;
        Ok(Self {
            inner,
            dimensions,
            quantization,
            normalization,
        })
    }

    /// Pre-allocates HNSW capacity for `capacity` vectors.
    pub fn reserve(&self, capacity: usize) -> Result<()> {
        if capacity == 0 {
            return Ok(());
        }
        self.inner.reserve(capacity).map_err(|err| {
            ZimtoniteError::Index(format!("failed to reserve usearch capacity: {err}"))
        })
    }

    /// Pre-allocates HNSW capacity for `capacity` vectors and up to `threads` concurrent writers.
    pub fn reserve_capacity_and_threads(&self, capacity: usize, threads: usize) -> Result<()> {
        if capacity == 0 {
            return Ok(());
        }
        self.inner
            .reserve_capacity_and_threads(capacity, threads.max(1))
            .map_err(|err| {
                ZimtoniteError::Index(format!(
                    "failed to reserve usearch capacity and threads: {err}"
                ))
            })
    }

    /// Adds a vector keyed by `chunk_id` using already-reserved capacity (thread-safe for parallel inserts).
    pub fn add_reserved(&self, chunk_id: u64, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimensions {
            return Err(ZimtoniteError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimensions,
                vector.len()
            )));
        }

        match self.normalization {
            NormalizationKind::L2 => {
                let normalized = normalize_l2(vector);
                self.inner.add(chunk_id, &normalized)
            }
            NormalizationKind::None => self.inner.add(chunk_id, vector),
        }
        .map_err(|err| ZimtoniteError::Index(format!("usearch add failed: {err}")))
    }

    /// Adds a vector keyed by `chunk_id`, normalizing if `NormalizationKind::L2` is active.
    pub fn add(&self, chunk_id: u64, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimensions {
            return Err(ZimtoniteError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimensions,
                vector.len()
            )));
        }

        if self.inner.capacity() <= self.inner.size() {
            let next_cap = (self.inner.capacity().max(64)) * 2;
            self.reserve(next_cap)?;
        }

        self.add_reserved(chunk_id, vector)
    }

    /// Searches for the `limit` nearest vectors by cosine similarity.
    pub fn search(&self, query: &[f32], limit: usize) -> Result<Vec<VectorHit>> {
        if query.len() != self.dimensions {
            return Err(ZimtoniteError::ManifestMismatch(format!(
                "query vector dimension mismatch: index expects {}, got {}",
                self.dimensions,
                query.len()
            )));
        }
        if limit == 0 || self.inner.size() == 0 {
            return Ok(Vec::new());
        }

        let matches = match self.normalization {
            NormalizationKind::L2 => {
                let normalized = normalize_l2(query);
                self.inner.search(&normalized, limit)
            }
            NormalizationKind::None => self.inner.search(query, limit),
        }
        .map_err(|err| ZimtoniteError::Search(format!("usearch search failed: {err}")))?;

        let hits = matches
            .keys
            .into_iter()
            .zip(matches.distances)
            .map(|(chunk_id, distance)| VectorHit {
                chunk_id,
                similarity: (1.0 - distance).clamp(-1.0, 1.0),
                distance,
            })
            .collect();
        Ok(hits)
    }

    /// Saves the vector index to `path` (e.g., `vectors.usearch`).
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let path_str = path_to_str(path)?;
        self.inner
            .save(path_str)
            .map_err(|err| ZimtoniteError::Index(format!("usearch save failed: {err}")))
    }

    /// Loads an existing vector index fully into RAM from `path`.
    pub fn load(path: &Path, normalization: NormalizationKind) -> Result<Self> {
        let path_str = path_to_str(path)?;
        let meta = Index::metadata(path_str)
            .map_err(|err| ZimtoniteError::Index(format!("usearch metadata read failed: {err}")))?;
        let quantization = from_scalar_kind(meta.quantization)?;
        let inner = Index::restore(path_str)
            .map_err(|err| ZimtoniteError::Index(format!("usearch load failed: {err}")))?;
        Ok(Self {
            inner,
            dimensions: meta.dimensions as usize,
            quantization,
            normalization,
        })
    }

    /// Memory-maps an existing vector index from `path` for low-RSS serving.
    pub fn view(path: &Path, normalization: NormalizationKind) -> Result<Self> {
        let path_str = path_to_str(path)?;
        let meta = Index::metadata(path_str)
            .map_err(|err| ZimtoniteError::Index(format!("usearch metadata read failed: {err}")))?;
        let quantization = from_scalar_kind(meta.quantization)?;
        let inner = Index::restore_view(path_str)
            .map_err(|err| ZimtoniteError::Index(format!("usearch view failed: {err}")))?;
        Ok(Self {
            inner,
            dimensions: meta.dimensions as usize,
            quantization,
            normalization,
        })
    }

    /// Returns the number of vectors currently in the index.
    pub fn len(&self) -> usize {
        self.inner.size()
    }

    /// Returns `true` when the index contains zero vectors.
    pub fn is_empty(&self) -> bool {
        self.inner.size() == 0
    }

    /// Returns the configured vector dimensionality.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Returns the scalar quantization kind.
    pub fn quantization(&self) -> VectorQuantization {
        self.quantization
    }
}

/// Applies unit L2 normalization to a vector slice (returns zeros if norm is zero).
pub fn normalize_l2(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm <= f64::EPSILON {
        return vec![0.0; vec.len()];
    }
    let inv = 1.0 / norm;
    vec.iter().map(|&v| (f64::from(v) * inv) as f32).collect()
}

fn to_scalar_kind(q: VectorQuantization) -> ScalarKind {
    match q {
        VectorQuantization::F32 => ScalarKind::F32,
        VectorQuantization::F16 => ScalarKind::F16,
        VectorQuantization::I8 => ScalarKind::I8,
    }
}

fn from_scalar_kind(sk: ScalarKind) -> Result<VectorQuantization> {
    match sk {
        ScalarKind::F32 => Ok(VectorQuantization::F32),
        ScalarKind::F16 => Ok(VectorQuantization::F16),
        ScalarKind::I8 => Ok(VectorQuantization::I8),
        other => Err(ZimtoniteError::Index(format!(
            "unsupported usearch scalar quantization in file: {other:?}"
        ))),
    }
}

fn path_to_str(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| {
        ZimtoniteError::Validation(format!("non-UTF-8 index path: {}", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn basis_vector(dims: usize, hot_idx: usize, secondary_idx: usize) -> Vec<f32> {
        let mut v = vec![0.01_f32; dims];
        v[hot_idx] = 1.0;
        v[secondary_idx] = 0.5;
        normalize_l2(&v)
    }

    #[test]
    fn save_load_and_mmap_view_roundtrip_i8_and_f32() {
        for quantization in [VectorQuantization::I8, VectorQuantization::F32] {
            let dir = TempDir::new().expect("temp dir");
            let file = dir.path().join("vectors.usearch");

            let dims = 256;
            let index = VectorBookIndex::new(dims, quantization, NormalizationKind::L2)
                .expect("create vector index");
            index.reserve(16).expect("reserve");

            let v1 = basis_vector(dims, 0, 1);
            let v2 = basis_vector(dims, 128, 129);
            index.add(11, &v1).expect("add v1");
            index.add(22, &v2).expect("add v2");
            assert_eq!(index.len(), 2);

            index.save(&file).expect("save usearch");

            let loaded =
                VectorBookIndex::load(&file, NormalizationKind::L2).expect("load vector index");
            assert_eq!(loaded.len(), 2);
            assert_eq!(loaded.dimensions(), dims);
            assert_eq!(loaded.quantization(), quantization);

            let hits_loaded = loaded.search(&v1, 2).expect("search loaded");
            assert_eq!(hits_loaded[0].chunk_id, 11);
            assert!(hits_loaded[0].similarity > 0.9);

            let viewed =
                VectorBookIndex::view(&file, NormalizationKind::L2).expect("mmap view index");
            let hits_viewed = viewed.search(&v2, 2).expect("search viewed");
            assert_eq!(hits_viewed[0].chunk_id, 22);
            assert!(hits_viewed[0].similarity > 0.9);
        }
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let index =
            VectorBookIndex::new(256, VectorQuantization::I8, NormalizationKind::L2).expect("new");
        let wrong = vec![1.0_f32; 64];
        assert!(index.add(1, &wrong).is_err());
        assert!(matches!(
            index.search(&wrong, 5),
            Err(ZimtoniteError::ManifestMismatch(_))
        ));
    }

    #[test]
    fn parallel_add_reserved_inserts_and_queries_correctly() {
        let dims = 64;
        let total = 128usize;
        let index =
            VectorBookIndex::new(dims, VectorQuantization::I8, NormalizationKind::L2).expect("new");
        index
            .reserve_capacity_and_threads(total, 4)
            .expect("reserve threads");

        let vectors: Vec<Vec<f32>> = (0..total)
            .map(|i| basis_vector(dims, i % dims, (i + 1) % dims))
            .collect();

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for worker in 0..4usize {
                let idx_ref = &index;
                let vecs_ref = &vectors;
                handles.push(s.spawn(move || -> Result<()> {
                    for i in (worker..total).step_by(4) {
                        idx_ref.add_reserved((i + 1) as u64, &vecs_ref[i])?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("thread join").expect("add_reserved");
            }
        });

        assert_eq!(index.len(), total);
        let hits = index.search(&vectors[0], 3).expect("search");
        assert!(!hits.is_empty());
        assert!(hits[0].similarity > 0.9);
    }
}
