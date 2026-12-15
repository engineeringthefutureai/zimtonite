//! Offline external embedding (e.g. Google Colab) shard export and vector ingest.
//!
//! Stage 3 can be replaced by an *external embed* path (`zimtonite index
//! --external-embed`): the chunk spool written by Stage 2 is exported as
//! zstd-compressed JSONL prompt shards into `spool/<job_id>.colab/`, an external
//! GPU worker embeds them and returns vector shards, and the vectors are
//! ingested in shard order into the regular `.vecs` spool so the existing
//! Stage 4 (HNSW) and Stage 5 (verify/activate) run unchanged.
//!
//! The export directory contains article text and lives under `spool/`, so it
//! is deleted together with the rest of the job spool in Stage 5.
//!
//! See `docs/colab-offline-indexing.md` for the full design.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Result, ZimtoniteError};
use crate::index::spool::{SpoolChunkRecord, SpoolReader};
use crate::types::{ProviderAdapter, ProviderConfig};

/// On-disk format version of `spool_manifest.json` and shard files.
pub const EXTERNAL_FORMAT_VERSION: u32 = 1;
/// Filename of the export manifest inside the export directory.
pub const EXTERNAL_MANIFEST_FILENAME: &str = "spool_manifest.json";
/// Default number of chunks per exported shard.
pub const DEFAULT_EXTERNAL_SHARD_CHUNKS: usize = 200_000;
/// Number of reference samples embedded locally for the remote parity gate.
pub const REFERENCE_SAMPLE_COUNT: usize = 32;
/// Magic header of external vector shards (`vecs_NNNN.f16.zst`).
pub const VECTOR_SHARD_MAGIC: &[u8; 8] = b"ZMTCV001";
/// Maximum deviation from unit L2 norm accepted for ingested vectors.
const UNIT_NORM_TOLERANCE: f64 = 1e-2;

/// Vector element encoding inside an external vector shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorShardDtype {
    /// IEEE 754 half precision (`dtype = 1`).
    F16,
    /// IEEE 754 single precision (`dtype = 2`).
    F32,
}

impl VectorShardDtype {
    fn from_code(code: u32) -> Result<Self> {
        match code {
            1 => Ok(Self::F16),
            2 => Ok(Self::F32),
            other => Err(ZimtoniteError::Index(format!(
                "unsupported vector shard dtype code {other}"
            ))),
        }
    }

    /// Numeric code stored in the shard header.
    pub const fn code(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::F32 => 2,
        }
    }

    const fn byte_width(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// One exported shard entry in [`ExternalManifest::shards`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalShard {
    /// Zero-based shard index.
    pub index: u32,
    /// Ordinal of the first chunk of this shard inside the job's chunk spool.
    pub first_chunk: u64,
    /// Chunk prompt shard filename (`chunks_NNNN.jsonl.zst`).
    pub chunks_file: String,
    /// Number of chunks in this shard.
    pub chunks_count: u64,
    /// Sum of estimated chunk tokens in this shard (excludes prompt prefix).
    pub tokens_estimated: u64,
    /// Expected vector shard filename (`vecs_NNNN.f16.zst`).
    pub vectors_file: String,
}

/// Locally computed reference embedding used by the remote parity gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceSample {
    /// Chunk identifier of the sampled chunk.
    pub chunk_id: u64,
    /// Exact prompt string (prefix included) that the remote worker must embed.
    pub prompt: String,
    /// Truncated, L2-normalized reference vector from the online endpoint.
    pub vector: Vec<f32>,
}

/// `spool_manifest.json`: describes an external embedding export.
///
/// Never contains secrets (API keys, tokens).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalManifest {
    /// Format version ([`EXTERNAL_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Indexing job that produced this export.
    pub job_id: Uuid,
    /// Book slug.
    pub book_slug: String,
    /// ZIM UUID the chunk ids are salted with.
    pub zim_uuid: String,
    /// Chunker version used for extraction.
    pub chunker_version: u32,
    /// Provider adapter (always `openai_compatible`).
    pub adapter: String,
    /// Provider model id the vectors must come from.
    pub model_id: String,
    /// Target (Matryoshka-truncated) dimensions.
    pub dimensions: u32,
    /// Vector normalization (`l2`).
    pub normalization: String,
    /// Query prefix applied by the online endpoint (recorded for validation).
    pub query_prefix: String,
    /// Document prefix already applied inside every exported prompt.
    pub doc_prefix: String,
    /// Expected vector shard encoding (`f16`).
    pub vector_format: String,
    /// Total exported chunks.
    pub total_chunks: u64,
    /// Total estimated tokens across all shards.
    pub total_tokens_estimated: u64,
    /// Chunks per shard (the last shard may be smaller).
    pub shard_chunks: u64,
    /// Shard list in spool order.
    pub shards: Vec<ExternalShard>,
    /// Reference samples for the remote parity gate (may be empty).
    #[serde(default)]
    pub reference_samples: Vec<ReferenceSample>,
}

/// Raw sample captured during export, embedded later through the online endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingReferenceSample {
    /// Chunk identifier.
    pub chunk_id: u64,
    /// Formatted chunk text *without* `doc_prefix` (the HTTP client applies it).
    pub body: String,
    /// Full prompt including `doc_prefix`.
    pub prompt: String,
}

#[derive(Serialize, Deserialize)]
struct ChunkLine<'a> {
    id: u64,
    n: u16,
    #[serde(borrow)]
    p: std::borrow::Cow<'a, str>,
}

#[derive(Deserialize)]
struct ChunkLineId {
    id: u64,
}

/// Returns the external export directory `spool/<job_id>.colab/`.
pub fn external_embed_dir(spool_dir: &Path, job_id: Uuid) -> PathBuf {
    spool_dir.join(format!("{job_id}.colab"))
}

/// Formats a spooled chunk as the document text sent to embedding providers
/// (before the provider's `doc_prefix`).
pub fn format_chunk_for_embedding(rec: &SpoolChunkRecord) -> String {
    if rec.section_title.is_empty() {
        format!("{}\n\n{}", rec.title, rec.text)
    } else {
        format!("{} - {}\n\n{}", rec.title, rec.section_title, rec.text)
    }
}

/// Builds the exact prompt string the external worker embeds for a chunk.
pub fn external_prompt(body: &str, doc_prefix: Option<&str>) -> String {
    match doc_prefix {
        Some(p) if !p.is_empty() => format!("{p}{body}"),
        _ => body.to_string(),
    }
}

/// Rejects providers whose model cannot run on an external GPU worker.
pub fn ensure_external_provider_supported(provider: &ProviderConfig) -> Result<()> {
    if provider.adapter != ProviderAdapter::OpenAiCompatible {
        return Err(ZimtoniteError::Validation(format!(
            "--external-embed requires an openai-compatible provider with an open-weights model; \
             provider '{}' uses adapter '{}'",
            provider.id, provider.adapter
        )));
    }
    if provider.dimensions == 0 {
        return Err(ZimtoniteError::Validation(format!(
            "--external-embed requires provider '{}' to declare its vector dimensions",
            provider.id
        )));
    }
    Ok(())
}

/// Shard file names for shard `index`.
pub fn shard_file_names(index: u32) -> (String, String) {
    (
        format!("chunks_{index:04}.jsonl.zst"),
        format!("vecs_{index:04}.f16.zst"),
    )
}

/// Identity of the job/book/provider an export belongs to.
#[derive(Debug, Clone)]
pub struct ExportHeader<'a> {
    /// Owning job id.
    pub job_id: Uuid,
    /// Book slug.
    pub book_slug: &'a str,
    /// ZIM UUID.
    pub zim_uuid: &'a str,
    /// Chunker version.
    pub chunker_version: u32,
    /// Provider whose model/prefix/dimensions the export targets.
    pub provider: &'a ProviderConfig,
}

/// Streams the chunk spool at `spool_path` into prompt shards under `out_dir`.
///
/// Returns a manifest without reference samples plus the raw sample candidates.
/// The manifest itself is *not* written; call [`write_external_manifest`] once
/// reference samples are embedded so its presence marks a complete export.
pub fn export_chunk_shards(
    spool_path: &Path,
    out_dir: &Path,
    header: &ExportHeader<'_>,
    total_chunks: u64,
    shard_chunks: usize,
) -> Result<(ExternalManifest, Vec<PendingReferenceSample>)> {
    let shard_chunks = shard_chunks.max(1) as u64;
    std::fs::create_dir_all(out_dir)?;
    let doc_prefix = header.provider.doc_prefix.as_deref();
    let sample_ordinals = reference_sample_ordinals(total_chunks, REFERENCE_SAMPLE_COUNT);

    let mut reader = SpoolReader::open(spool_path)?;
    let mut shards = Vec::new();
    let mut samples = Vec::with_capacity(sample_ordinals.len());
    let mut ordinal = 0_u64;
    let mut total_tokens = 0_u64;

    loop {
        let index = u32::try_from(shards.len())
            .map_err(|_| ZimtoniteError::Index("too many external shards".to_string()))?;
        let (chunks_file, vectors_file) = shard_file_names(index);
        let final_path = out_dir.join(&chunks_file);
        let tmp_path = out_dir.join(format!("{chunks_file}.tmp"));

        let first_chunk = ordinal;
        let mut count = 0_u64;
        let mut tokens = 0_u64;
        let mut encoder: Option<zstd::Encoder<'static, BufWriter<File>>> = None;

        while count < shard_chunks {
            let Some(rec) = reader.read_next()? else {
                break;
            };
            let enc = match encoder.as_mut() {
                Some(enc) => enc,
                None => {
                    let file = BufWriter::new(File::create(&tmp_path)?);
                    encoder.insert(zstd::Encoder::new(file, 9)?)
                }
            };
            let body = format_chunk_for_embedding(&rec);
            let prompt = external_prompt(&body, doc_prefix);
            let line = ChunkLine {
                id: rec.pointer.chunk_id,
                n: rec.pointer.tokens,
                p: std::borrow::Cow::Borrowed(&prompt),
            };
            serde_json::to_writer(&mut *enc, &line)?;
            enc.write_all(b"\n")?;

            if sample_ordinals.binary_search(&ordinal).is_ok() {
                samples.push(PendingReferenceSample {
                    chunk_id: rec.pointer.chunk_id,
                    body,
                    prompt,
                });
            }
            tokens += u64::from(rec.pointer.tokens.max(1));
            count += 1;
            ordinal += 1;
        }

        let Some(enc) = encoder else {
            break;
        };
        let mut inner = enc.finish()?;
        inner.flush()?;
        inner
            .into_inner()
            .map_err(|err| ZimtoniteError::Io(err.into_error()))?
            .sync_all()?;
        std::fs::rename(&tmp_path, &final_path)?;

        total_tokens += tokens;
        shards.push(ExternalShard {
            index,
            first_chunk,
            chunks_file,
            chunks_count: count,
            tokens_estimated: tokens,
            vectors_file,
        });
        if count < shard_chunks {
            break;
        }
    }

    if ordinal != total_chunks {
        return Err(ZimtoniteError::Index(format!(
            "chunk spool holds {ordinal} chunks but checkpoint expects {total_chunks}"
        )));
    }

    let provider = header.provider;
    let manifest = ExternalManifest {
        format_version: EXTERNAL_FORMAT_VERSION,
        job_id: header.job_id,
        book_slug: header.book_slug.to_string(),
        zim_uuid: header.zim_uuid.to_string(),
        chunker_version: header.chunker_version,
        adapter: provider.adapter.as_str().to_string(),
        model_id: provider.model.clone(),
        dimensions: provider.dimensions,
        normalization: "l2".to_string(),
        query_prefix: provider.query_prefix.clone().unwrap_or_default(),
        doc_prefix: provider.doc_prefix.clone().unwrap_or_default(),
        vector_format: "f16".to_string(),
        total_chunks,
        total_tokens_estimated: total_tokens,
        shard_chunks,
        shards,
        reference_samples: Vec::new(),
    };
    Ok((manifest, samples))
}

/// Deterministically spreads up to `count` sample ordinals across `total` chunks (sorted, unique).
pub fn reference_sample_ordinals(total: u64, count: usize) -> Vec<u64> {
    if total == 0 || count == 0 {
        return Vec::new();
    }
    let n = (count as u64).min(total);
    let mut out: Vec<u64> = (0..n).map(|i| i * total / n + (total / n) / 2).collect();
    out.iter_mut().for_each(|o| *o = (*o).min(total - 1));
    out.dedup();
    out
}

/// Atomically writes `spool_manifest.json` into `dir`.
pub fn write_external_manifest(dir: &Path, manifest: &ExternalManifest) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{EXTERNAL_MANIFEST_FILENAME}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(manifest)?)?;
    std::fs::rename(&tmp, dir.join(EXTERNAL_MANIFEST_FILENAME))?;
    Ok(())
}

/// Reads `spool_manifest.json` from `dir`, returning `Ok(None)` when absent.
pub fn read_external_manifest(dir: &Path) -> Result<Option<ExternalManifest>> {
    let path = dir.join(EXTERNAL_MANIFEST_FILENAME);
    match std::fs::read(&path) {
        Ok(raw) => Ok(Some(serde_json::from_slice(&raw)?)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(ZimtoniteError::Io(err)),
    }
}

/// Verifies an export manifest still matches the job, ZIM, chunker, and provider
/// (one model per index).
pub fn verify_external_manifest(
    manifest: &ExternalManifest,
    job_id: Uuid,
    zim_uuid: &str,
    chunker_version: u32,
    provider: &ProviderConfig,
    total_chunks: u64,
) -> Result<()> {
    let mut problems = Vec::new();
    if manifest.format_version != EXTERNAL_FORMAT_VERSION {
        problems.push(format!(
            "format_version {} != {EXTERNAL_FORMAT_VERSION}",
            manifest.format_version
        ));
    }
    if manifest.job_id != job_id {
        problems.push(format!("job_id {} != {job_id}", manifest.job_id));
    }
    if manifest.zim_uuid != zim_uuid {
        problems.push(format!("zim_uuid {} != {zim_uuid}", manifest.zim_uuid));
    }
    if manifest.chunker_version != chunker_version {
        problems.push(format!(
            "chunker_version {} != {chunker_version}",
            manifest.chunker_version
        ));
    }
    if manifest.model_id != provider.model {
        problems.push(format!(
            "model_id '{}' != provider model '{}'",
            manifest.model_id, provider.model
        ));
    }
    if manifest.dimensions != provider.dimensions {
        problems.push(format!(
            "dimensions {} != provider dimensions {}",
            manifest.dimensions, provider.dimensions
        ));
    }
    if manifest.doc_prefix != provider.doc_prefix.clone().unwrap_or_default() {
        problems.push("doc_prefix differs from provider".to_string());
    }
    if manifest.query_prefix != provider.query_prefix.clone().unwrap_or_default() {
        problems.push("query_prefix differs from provider".to_string());
    }
    if manifest.total_chunks != total_chunks {
        problems.push(format!(
            "total_chunks {} != spooled chunks {total_chunks}",
            manifest.total_chunks
        ));
    }
    let shard_sum: u64 = manifest.shards.iter().map(|s| s.chunks_count).sum();
    if shard_sum != manifest.total_chunks {
        problems.push(format!(
            "shard chunk counts sum to {shard_sum}, expected {}",
            manifest.total_chunks
        ));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(ZimtoniteError::ManifestMismatch(format!(
            "external embed export does not match this job: {}",
            problems.join("; ")
        )))
    }
}

/// Reads the ordered chunk ids of a prompt shard.
pub fn read_chunk_shard_ids(path: &Path) -> Result<Vec<u64>> {
    let decoder = zstd::Decoder::new(File::open(path)?)?;
    let reader = BufReader::new(decoder);
    let mut ids = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let parsed: ChunkLineId = serde_json::from_str(&line)?;
        ids.push(parsed.id);
    }
    Ok(ids)
}

/// Decodes and validates a vector shard into a `chunk_id -> vector` map.
///
/// Requires the expected dimensionality, finite values, unit L2 norm, and no
/// duplicate chunk ids.
pub fn read_vector_shard(path: &Path, expected_dims: u32) -> Result<HashMap<u64, Vec<f32>>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(zstd::Decoder::new(file)?);
    let mut header = [0_u8; 24];
    reader.read_exact(&mut header)?;
    if &header[0..8] != VECTOR_SHARD_MAGIC {
        return Err(ZimtoniteError::Index(format!(
            "invalid vector shard header in {}",
            path.display()
        )));
    }
    let dims = read_u32(&header[8..12])?;
    let dtype = VectorShardDtype::from_code(read_u32(&header[12..16])?)?;
    let count = u64::from_le_bytes(slice8(&header[16..24])?);
    if dims != expected_dims {
        return Err(ZimtoniteError::ManifestMismatch(format!(
            "vector shard {} has {dims} dimensions, index expects {expected_dims}",
            path.display()
        )));
    }

    let dims_usize = dims as usize;
    let record_len = 8 + dims_usize * dtype.byte_width();
    let mut buf = vec![0_u8; record_len];
    let capacity = usize::try_from(count.min(4_000_000)).unwrap_or(0);
    let mut out = HashMap::with_capacity(capacity);
    for _ in 0..count {
        reader.read_exact(&mut buf).map_err(|err| {
            ZimtoniteError::Index(format!("vector shard {} truncated: {err}", path.display()))
        })?;
        let chunk_id = u64::from_le_bytes(slice8(&buf[0..8])?);
        let body = &buf[8..];
        let vector: Vec<f32> = match dtype {
            VectorShardDtype::F16 => body
                .chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            VectorShardDtype::F32 => body
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        };
        let mut norm_sq = 0.0_f64;
        for &x in &vector {
            if !x.is_finite() {
                return Err(ZimtoniteError::Index(format!(
                    "vector shard {} has a non-finite value for chunk {chunk_id}",
                    path.display()
                )));
            }
            norm_sq += f64::from(x) * f64::from(x);
        }
        if (norm_sq.sqrt() - 1.0).abs() > UNIT_NORM_TOLERANCE {
            return Err(ZimtoniteError::Index(format!(
                "vector shard {} has non-unit vector for chunk {chunk_id} (norm {:.4})",
                path.display(),
                norm_sq.sqrt()
            )));
        }
        if out.insert(chunk_id, vector).is_some() {
            return Err(ZimtoniteError::Index(format!(
                "vector shard {} contains duplicate chunk {chunk_id}",
                path.display()
            )));
        }
    }
    let mut trailing = [0_u8; 1];
    if reader.read(&mut trailing)? != 0 {
        return Err(ZimtoniteError::Index(format!(
            "vector shard {} has trailing bytes after {count} records",
            path.display()
        )));
    }
    Ok(out)
}

/// Orders shard vectors to match `ids`, failing unless both contain exactly the same chunk ids.
pub fn order_shard_vectors(
    ids: &[u64],
    mut vectors: HashMap<u64, Vec<f32>>,
    shard_label: &str,
) -> Result<Vec<(u64, Vec<f32>)>> {
    if vectors.len() != ids.len() {
        return Err(ZimtoniteError::Index(format!(
            "{shard_label}: vector shard has {} records, chunk shard has {}",
            vectors.len(),
            ids.len()
        )));
    }
    let mut ordered = Vec::with_capacity(ids.len());
    for &id in ids {
        let vec = vectors.remove(&id).ok_or_else(|| {
            ZimtoniteError::Index(format!("{shard_label}: missing vector for chunk {id}"))
        })?;
        ordered.push((id, vec));
    }
    Ok(ordered)
}

/// Encodes vectors into an external vector shard (used by tests and tooling).
pub fn write_vector_shard(
    path: &Path,
    dims: u32,
    dtype: VectorShardDtype,
    records: &[(u64, Vec<f32>)],
) -> Result<()> {
    let file = BufWriter::new(File::create(path)?);
    let mut enc = zstd::Encoder::new(file, 3)?;
    enc.write_all(VECTOR_SHARD_MAGIC)?;
    enc.write_all(&dims.to_le_bytes())?;
    enc.write_all(&dtype.code().to_le_bytes())?;
    enc.write_all(&(records.len() as u64).to_le_bytes())?;
    for (id, vec) in records {
        if vec.len() != dims as usize {
            return Err(ZimtoniteError::Validation(format!(
                "vector for chunk {id} has {} dims, expected {dims}",
                vec.len()
            )));
        }
        enc.write_all(&id.to_le_bytes())?;
        for &x in vec {
            match dtype {
                VectorShardDtype::F16 => enc.write_all(&f32_to_f16(x).to_le_bytes())?,
                VectorShardDtype::F32 => enc.write_all(&x.to_le_bytes())?,
            }
        }
    }
    enc.finish()?.flush()?;
    Ok(())
}

/// Converts IEEE 754 half-precision bits to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let out = match (exp, mant) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: value = mant * 2^-24.
            let value = mant as f32 * f32::from_bits(0x3380_0000);
            return if sign != 0 { -value } else { value };
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000 | (mant << 13),
        _ => sign | ((exp + 112) << 23) | (mant << 13),
    };
    f32::from_bits(out)
}

/// Converts `f32` to IEEE 754 half-precision bits (round to nearest even).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = mant >> shift;
        let round_bit = 1_u32 << (shift - 1);
        let rounded =
            if (mant & round_bit) != 0 && ((mant & (round_bit - 1)) != 0 || (half_mant & 1) != 0) {
                half_mant + 1
            } else {
                half_mant
            };
        return sign | rounded as u16;
    }
    let half_mant = mant >> 13;
    let round_bit = 0x1000_u32;
    let mut out = (u32::from(sign) | ((half_exp as u32) << 10) | half_mant) as u16;
    if (mant & round_bit) != 0 && ((mant & (round_bit - 1)) != 0 || (half_mant & 1) != 0) {
        out += 1;
    }
    out
}

fn read_u32(bytes: &[u8]) -> Result<u32> {
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| ZimtoniteError::Index("malformed vector shard header".to_string()))?;
    Ok(u32::from_le_bytes(arr))
}

fn slice8(bytes: &[u8]) -> Result<[u8; 8]> {
    bytes
        .try_into()
        .map_err(|_| ZimtoniteError::Index("malformed vector shard record".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::spool::SpoolWriter;
    use crate::types::{ChunkKind, ChunkPointer};

    fn provider() -> ProviderConfig {
        ProviderConfig {
            id: "local".to_string(),
            name: "Local".to_string(),
            adapter: ProviderAdapter::OpenAiCompatible,
            base_url: "http://127.0.0.1:1/v1".to_string(),
            batch_urls: Vec::new(),
            model: "google/embeddinggemma-300m".to_string(),
            dimensions: 4,
            api_key: None,
            is_cloud: false,
            query_prefix: Some("task: search result | query: ".to_string()),
            doc_prefix: Some("title: none | text: ".to_string()),
            cost_per_million_tokens: None,
        }
    }

    fn record(id: u64, section: &str) -> SpoolChunkRecord {
        SpoolChunkRecord {
            pointer: ChunkPointer {
                chunk_id: id,
                book_id: 1,
                entry_idx: id as u32,
                section_ord: 0,
                para_start: 0,
                para_end: 1,
                kind: ChunkKind::Section,
                tokens: 10,
                text_hash: id,
            },
            title: format!("Title {id}"),
            section_title: section.to_string(),
            text: format!("Body text {id}"),
        }
    }

    fn write_spool(path: &Path, n: u64) {
        let mut w = SpoolWriter::create(path).expect("spool");
        for i in 0..n {
            let section = if i % 2 == 0 { "" } else { "History" };
            w.append(&record(u64::MAX - i, section)).expect("append");
        }
        w.flush().expect("flush");
    }

    #[test]
    fn f16_round_trips_common_values() {
        for &x in &[
            0.0_f32, -0.0, 1.0, -1.0, 0.5, 0.0625, -0.123_456, 65504.0, 6.0e-8,
        ] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() <= x.abs() * 1e-3 + 6e-8, "{x} -> {back}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f32_to_f16(1.0e9), 0x7c00);
    }

    #[test]
    fn sample_ordinals_are_spread_sorted_and_unique() {
        assert!(reference_sample_ordinals(0, 32).is_empty());
        assert_eq!(reference_sample_ordinals(3, 32), vec![0, 1, 2]);
        let s = reference_sample_ordinals(1000, 4);
        assert_eq!(s, vec![125, 375, 625, 875]);
    }

    #[test]
    fn exports_shards_with_prefixed_prompts_and_verifies_manifest() {
        let dir = tempfile::tempdir().expect("tmp");
        let spool = dir.path().join("job.bin");
        write_spool(&spool, 5);
        let prov = provider();
        let job_id = Uuid::new_v4();
        let header = ExportHeader {
            job_id,
            book_slug: "book",
            zim_uuid: "zim-uuid",
            chunker_version: 3,
            provider: &prov,
        };
        let out = dir.path().join("export");
        let (manifest, samples) = export_chunk_shards(&spool, &out, &header, 5, 2).expect("export");
        assert_eq!(manifest.shards.len(), 3);
        assert_eq!(
            manifest
                .shards
                .iter()
                .map(|s| s.chunks_count)
                .collect::<Vec<_>>(),
            vec![2, 2, 1]
        );
        assert_eq!(manifest.shards[2].first_chunk, 4);
        assert_eq!(manifest.total_tokens_estimated, 50);
        assert_eq!(samples.len(), 5);
        assert_eq!(samples[1].prompt, "title: none | text: Title 18446744073709551614 - History\n\nBody text 18446744073709551614");
        assert_eq!(
            samples[0].body,
            "Title 18446744073709551615\n\nBody text 18446744073709551615"
        );

        let ids = read_chunk_shard_ids(&out.join(&manifest.shards[0].chunks_file)).expect("ids");
        assert_eq!(ids, vec![u64::MAX, u64::MAX - 1]);

        write_external_manifest(&out, &manifest).expect("write");
        let back = read_external_manifest(&out)
            .expect("read")
            .expect("present");
        assert_eq!(back, manifest);
        verify_external_manifest(&back, job_id, "zim-uuid", 3, &prov, 5).expect("valid");

        let mut other = prov.clone();
        other.model = "other-model".to_string();
        let err = verify_external_manifest(&back, job_id, "zim-uuid", 3, &other, 5)
            .expect_err("model mismatch");
        assert!(err.to_string().contains("model_id"));
        assert!(read_external_manifest(&dir.path().join("missing"))
            .expect("ok")
            .is_none());
    }

    #[test]
    fn vector_shard_round_trip_validates_and_orders() {
        let dir = tempfile::tempdir().expect("tmp");
        let path = dir.path().join("vecs_0000.f16.zst");
        let records = vec![
            (7_u64, vec![0.0, 1.0, 0.0, 0.0]),
            (u64::MAX, vec![0.5, 0.5, 0.5, 0.5]),
        ];
        write_vector_shard(&path, 4, VectorShardDtype::F16, &records).expect("write");
        let map = read_vector_shard(&path, 4).expect("read");
        let ordered = order_shard_vectors(&[u64::MAX, 7], map, "shard 0").expect("order");
        assert_eq!(ordered[0].0, u64::MAX);
        assert_eq!(ordered[1].1, vec![0.0, 1.0, 0.0, 0.0]);

        assert!(read_vector_shard(&path, 8).is_err(), "dims mismatch");
        let map = read_vector_shard(&path, 4).expect("read");
        assert!(
            order_shard_vectors(&[7, 8], map, "s").is_err(),
            "id set mismatch"
        );

        let bad = dir.path().join("bad.zst");
        write_vector_shard(
            &bad,
            4,
            VectorShardDtype::F32,
            &[(1, vec![2.0, 0.0, 0.0, 0.0])],
        )
        .expect("write");
        assert!(read_vector_shard(&bad, 4)
            .expect_err("non unit")
            .to_string()
            .contains("non-unit"));

        let dup = dir.path().join("dup.zst");
        write_vector_shard(
            &dup,
            4,
            VectorShardDtype::F32,
            &[(1, vec![1.0, 0.0, 0.0, 0.0]), (1, vec![1.0, 0.0, 0.0, 0.0])],
        )
        .expect("write");
        assert!(read_vector_shard(&dup, 4).is_err(), "duplicate ids");
    }
}
