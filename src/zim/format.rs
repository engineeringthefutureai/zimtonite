//! Low-level ZIM v5/v6 binary format parsing and cluster decompression.

use std::io::Read;

use bytes::Bytes;
use uuid::Uuid;
use xz2::read::XzDecoder;

use crate::error::{Result, ZimtoniteError};

/// Magic bytes at offset 0 of a ZIM file (`"ZIM\x04"` in little-endian).
const ZIM_MAGIC: u32 = 0x044d_495a;

/// Fixed byte length of the ZIM file header.
const ZIM_HEADER_LEN: usize = 80;

/// Special MIME table index values in ZIM directory entries.
const MIME_REDIRECT: u16 = 0xffff;
const MIME_LINK_TARGET: u16 = 0xfffe;
const MIME_DELETED: u16 = 0xfffd;

/// Cluster compression identifiers stored in the low 4 bits of cluster info.
const COMP_DEFAULT: u8 = 0;
const COMP_NONE: u8 = 1;
const COMP_XZ: u8 = 4;
const COMP_ZSTD: u8 = 5;

/// Extended cluster offset flag in bit 4 of cluster info (64-bit vs 32-bit blob offsets).
const CLUSTER_EXTENDED_FLAG: u8 = 0x10;

/// Parsed 80-byte ZIM archive header.
#[derive(Debug, Clone)]
pub struct ZimHeader {
    pub major_version: u16,
    pub minor_version: u16,
    pub uuid: String,
    pub entry_count: u32,
    pub cluster_count: u32,
    pub url_ptr_pos: u64,
    pub title_ptr_pos: u64,
    pub cluster_ptr_pos: u64,
    pub mime_list_pos: u64,
    pub main_page: Option<u32>,
    pub layout_page: Option<u32>,
    pub checksum_pos: u64,
}

/// Directory entry payload location (content blob vs redirect vs empty).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirEntryLocation {
    Blob { cluster_idx: u32, blob_idx: u32 },
    Redirect { target_idx: u32 },
    Empty,
}

/// Lightweight metadata for a single ZIM directory entry (no cluster I/O).
#[derive(Debug, Clone)]
pub struct ZimDirEntry {
    pub entry_idx: u32,
    pub namespace: u8,
    pub url: String,
    pub title: String,
    pub mime_type: String,
    pub location: DirEntryLocation,
}

impl ZimDirEntry {
    /// Returns the redirect target index if this entry is a ZIM redirect.
    pub fn redirect_target(&self) -> Option<u32> {
        match self.location {
            DirEntryLocation::Redirect { target_idx } => Some(target_idx),
            _ => None,
        }
    }

    /// Returns `true` if this entry is a ZIM redirect.
    pub fn is_redirect(&self) -> bool {
        matches!(self.location, DirEntryLocation::Redirect { .. })
    }

    /// Returns the full `{namespace}/{url}` path within the ZIM archive.
    pub fn full_url(&self) -> String {
        format!("{}/{}", self.namespace as char, self.url)
    }
}

pub fn read_u16_le(data: &[u8], offset: usize) -> Result<u16> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| ZimtoniteError::Zim("u16 offset overflow".to_string()))?;
    let bytes: [u8; 2] = data
        .get(offset..end)
        .ok_or_else(|| ZimtoniteError::Zim(format!("unexpected EOF reading u16 at {offset}")))?
        .try_into()
        .map_err(|_| ZimtoniteError::Zim("invalid u16 slice".to_string()))?;
    Ok(u16::from_le_bytes(bytes))
}

pub fn read_u32_le(data: &[u8], offset: usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| ZimtoniteError::Zim("u32 offset overflow".to_string()))?;
    let bytes: [u8; 4] = data
        .get(offset..end)
        .ok_or_else(|| ZimtoniteError::Zim(format!("unexpected EOF reading u32 at {offset}")))?
        .try_into()
        .map_err(|_| ZimtoniteError::Zim("invalid u32 slice".to_string()))?;
    Ok(u32::from_le_bytes(bytes))
}

pub fn read_u64_le(data: &[u8], offset: usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| ZimtoniteError::Zim("u64 offset overflow".to_string()))?;
    let bytes: [u8; 8] = data
        .get(offset..end)
        .ok_or_else(|| ZimtoniteError::Zim(format!("unexpected EOF reading u64 at {offset}")))?
        .try_into()
        .map_err(|_| ZimtoniteError::Zim("invalid u64 slice".to_string()))?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_cstr(data: &[u8], offset: usize) -> Result<(String, usize)> {
    let slice = data
        .get(offset..)
        .ok_or_else(|| ZimtoniteError::Zim(format!("string offset out of bounds: {offset}")))?;
    let rel_end = slice
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| ZimtoniteError::Zim(format!("unterminated string at {offset}")))?;
    let text = String::from_utf8_lossy(&slice[..rel_end]).into_owned();
    Ok((text, offset + rel_end + 1))
}

/// Parses and validates the 80-byte ZIM header.
pub fn parse_header(data: &[u8]) -> Result<ZimHeader> {
    if data.len() < ZIM_HEADER_LEN {
        return Err(ZimtoniteError::Zim(format!(
            "file too short for ZIM header: {} bytes",
            data.len()
        )));
    }

    let magic = read_u32_le(data, 0)?;
    if magic != ZIM_MAGIC {
        return Err(ZimtoniteError::Zim(format!(
            "invalid ZIM magic: {magic:#010x}"
        )));
    }

    let major_version = read_u16_le(data, 4)?;
    let minor_version = read_u16_le(data, 6)?;
    if major_version != 5 && major_version != 6 {
        return Err(ZimtoniteError::Zim(format!(
            "unsupported ZIM major version: {major_version}.{minor_version}"
        )));
    }

    let uuid_bytes: [u8; 16] = data[8..24]
        .try_into()
        .map_err(|_| ZimtoniteError::Zim("invalid UUID slice".to_string()))?;
    let uuid = Uuid::from_bytes_le(uuid_bytes).to_string();

    let entry_count = read_u32_le(data, 24)?;
    let cluster_count = read_u32_le(data, 28)?;
    let url_ptr_pos = read_u64_le(data, 32)?;
    let title_ptr_pos = read_u64_le(data, 40)?;
    let cluster_ptr_pos = read_u64_le(data, 48)?;
    let mime_list_pos = read_u64_le(data, 56)?;
    let main_page_raw = read_u32_le(data, 64)?;
    let layout_page_raw = read_u32_le(data, 68)?;
    let checksum_pos = read_u64_le(data, 72)?;

    let file_len = data.len() as u64;
    if mime_list_pos > file_len {
        return Err(ZimtoniteError::Zim(
            "mime_list_pos exceeds file size".to_string(),
        ));
    }

    let url_table_end = url_ptr_pos
        .checked_add(u64::from(entry_count) * 8)
        .ok_or_else(|| ZimtoniteError::Zim("url_ptr_pos table overflow".to_string()))?;
    if url_table_end > file_len {
        return Err(ZimtoniteError::Zim(
            "url_ptr_pos table exceeds file size".to_string(),
        ));
    }

    let cluster_table_end = cluster_ptr_pos
        .checked_add(u64::from(cluster_count) * 8)
        .ok_or_else(|| ZimtoniteError::Zim("cluster_ptr_pos table overflow".to_string()))?;
    if cluster_table_end > file_len {
        return Err(ZimtoniteError::Zim(
            "cluster_ptr_pos table exceeds file size".to_string(),
        ));
    }

    Ok(ZimHeader {
        major_version,
        minor_version,
        uuid,
        entry_count,
        cluster_count,
        url_ptr_pos,
        title_ptr_pos,
        cluster_ptr_pos,
        mime_list_pos,
        main_page: (main_page_raw != u32::MAX).then_some(main_page_raw),
        layout_page: (layout_page_raw != u32::MAX).then_some(layout_page_raw),
        checksum_pos,
    })
}

/// Parses the null-terminated MIME type list starting at `mime_list_pos`.
pub fn parse_mime_types(data: &[u8], header: &ZimHeader) -> Result<Vec<String>> {
    let mut cursor = usize::try_from(header.mime_list_pos)
        .map_err(|_| ZimtoniteError::Zim("mime_list_pos exceeds addressable memory".to_string()))?;
    let mut mimes = Vec::new();
    while cursor < data.len() {
        if data[cursor] == 0 {
            break;
        }
        let (mime, next) = read_cstr(data, cursor)?;
        mimes.push(mime);
        cursor = next;
    }
    Ok(mimes)
}

/// Reads the byte offset of directory entry `entry_idx` from `urlPtrPos`.
fn dir_entry_offset(data: &[u8], header: &ZimHeader, entry_idx: u32) -> Result<usize> {
    if entry_idx >= header.entry_count {
        return Err(ZimtoniteError::Zim(format!(
            "entry index {entry_idx} out of bounds (count {})",
            header.entry_count
        )));
    }
    let ptr_off = usize::try_from(header.url_ptr_pos + u64::from(entry_idx) * 8)
        .map_err(|_| ZimtoniteError::Zim("urlPtrPos offset overflow".to_string()))?;
    let entry_pos = read_u64_le(data, ptr_off)?;
    usize::try_from(entry_pos)
        .map_err(|_| ZimtoniteError::Zim("directory entry offset overflow".to_string()))
}

/// Compares a directory entry's `(namespace, url)` bytes against a target without allocations.
pub fn cmp_dir_entry_key(
    data: &[u8],
    header: &ZimHeader,
    entry_idx: u32,
    target_ns: u8,
    target_url: &[u8],
) -> Result<std::cmp::Ordering> {
    let pos = dir_entry_offset(data, header, entry_idx)?;
    let mime_idx = read_u16_le(data, pos)?;
    let ns = *data
        .get(pos + 3)
        .ok_or_else(|| ZimtoniteError::Zim("truncated directory entry".to_string()))?;

    let ns_cmp = ns.cmp(&target_ns);
    if ns_cmp != std::cmp::Ordering::Equal {
        return Ok(ns_cmp);
    }

    let url_start = match mime_idx {
        MIME_REDIRECT => pos + 12,
        MIME_LINK_TARGET | MIME_DELETED => pos + 8,
        _ => pos + 16,
    };
    let tail = data
        .get(url_start..)
        .ok_or_else(|| ZimtoniteError::Zim("truncated directory entry url".to_string()))?;
    let url_len = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| ZimtoniteError::Zim("unterminated directory entry url".to_string()))?;
    Ok(tail[..url_len].cmp(target_url))
}

/// Parses a single directory entry at `entry_idx`.
pub fn parse_dir_entry(
    data: &[u8],
    header: &ZimHeader,
    mime_types: &[String],
    entry_idx: u32,
) -> Result<ZimDirEntry> {
    let pos = dir_entry_offset(data, header, entry_idx)?;
    if pos + 8 > data.len() {
        return Err(ZimtoniteError::Zim(format!(
            "truncated directory entry header at {pos}"
        )));
    }

    let mime_idx = read_u16_le(data, pos)?;
    let _param_len = data[pos + 2];
    let namespace = data[pos + 3];
    let _revision = read_u32_le(data, pos + 4)?;

    let (location, str_start, mime_type) = match mime_idx {
        MIME_REDIRECT => {
            let target_idx = read_u32_le(data, pos + 8)?;
            (
                DirEntryLocation::Redirect { target_idx },
                pos + 12,
                String::new(),
            )
        }
        MIME_LINK_TARGET | MIME_DELETED => (DirEntryLocation::Empty, pos + 8, String::new()),
        idx => {
            let cluster_idx = read_u32_le(data, pos + 8)?;
            let blob_idx = read_u32_le(data, pos + 12)?;
            let mime = mime_types
                .get(usize::from(idx))
                .cloned()
                .unwrap_or_else(|| "application/octet-stream".to_string());
            (
                DirEntryLocation::Blob {
                    cluster_idx,
                    blob_idx,
                },
                pos + 16,
                mime,
            )
        }
    };

    let (url, title_start) = read_cstr(data, str_start)?;
    let (title, _) = read_cstr(data, title_start)?;

    Ok(ZimDirEntry {
        entry_idx,
        namespace,
        url,
        title,
        mime_type,
        location,
    })
}

/// Returns the `(compression, extended, raw_payload_slice)` for a cluster.
pub fn cluster_raw_slice<'a>(
    data: &'a [u8],
    header: &ZimHeader,
    cluster_idx: u32,
) -> Result<(u8, bool, &'a [u8])> {
    if cluster_idx >= header.cluster_count {
        return Err(ZimtoniteError::Zim(format!(
            "cluster index {cluster_idx} out of bounds (count {})",
            header.cluster_count
        )));
    }

    let ptr_off = usize::try_from(header.cluster_ptr_pos + u64::from(cluster_idx) * 8)
        .map_err(|_| ZimtoniteError::Zim("clusterPtrPos offset overflow".to_string()))?;
    let cluster_pos = read_u64_le(data, ptr_off)?;

    let next_pos = if cluster_idx + 1 < header.cluster_count {
        read_u64_le(data, ptr_off + 8)?
    } else {
        last_cluster_end(data.len() as u64, header, cluster_pos)
    };

    let start = usize::try_from(cluster_pos)
        .map_err(|_| ZimtoniteError::Zim("cluster_pos overflow".to_string()))?;
    let end = usize::try_from(next_pos)
        .map_err(|_| ZimtoniteError::Zim("cluster next_pos overflow".to_string()))?;

    if start >= end || end > data.len() {
        return Err(ZimtoniteError::Zim(format!(
            "invalid cluster {cluster_idx} byte range [{start}..{end})"
        )));
    }

    let info = data[start];
    let compression = info & 0x0f;
    let extended = (info & CLUSTER_EXTENDED_FLAG) != 0;
    Ok((compression, extended, &data[start + 1..end]))
}

fn last_cluster_end(file_len: u64, header: &ZimHeader, cluster_pos: u64) -> u64 {
    let mut candidates = vec![file_len, header.url_ptr_pos, header.cluster_ptr_pos];
    if header.title_ptr_pos != u64::MAX {
        candidates.push(header.title_ptr_pos);
    }
    if header.checksum_pos != 0 && header.checksum_pos != u64::MAX {
        candidates.push(header.checksum_pos);
    }
    candidates
        .into_iter()
        .filter(|&pos| pos > cluster_pos && pos <= file_len)
        .min()
        .unwrap_or(file_len)
}

/// Decompresses a compressed cluster payload (`xz` or `zstd`).
pub fn decompress_cluster_payload(compression: u8, payload: &[u8]) -> Result<Vec<u8>> {
    match compression {
        COMP_DEFAULT | COMP_NONE => Ok(payload.to_vec()),
        COMP_XZ => {
            let mut decoder = XzDecoder::new(payload);
            let mut out = Vec::new();
            decoder.read_to_end(&mut out).map_err(|e| {
                ZimtoniteError::Zim(format!("xz cluster decompression failed: {e}"))
            })?;
            Ok(out)
        }
        COMP_ZSTD => {
            let mut decoder = zstd::stream::read::Decoder::new(payload).map_err(|e| {
                ZimtoniteError::Zim(format!("zstd decoder initialization failed: {e}"))
            })?;
            let mut out = Vec::new();
            decoder.read_to_end(&mut out).map_err(|e| {
                ZimtoniteError::Zim(format!("zstd cluster decompression failed: {e}"))
            })?;
            Ok(out)
        }
        other => Err(ZimtoniteError::Zim(format!(
            "unsupported cluster compression algorithm: {other}"
        ))),
    }
}

/// Extracts blob `blob_idx` from a decompressed (or uncompressed) cluster buffer.
pub fn extract_blob(cluster_bytes: &[u8], extended: bool, blob_idx: u32) -> Result<Bytes> {
    let offset_size: usize = if extended { 8 } else { 4 };
    if cluster_bytes.len() < offset_size {
        return Err(ZimtoniteError::Zim(
            "cluster buffer smaller than first offset".to_string(),
        ));
    }

    let first_offset = read_blob_offset(cluster_bytes, extended, 0)?;
    let table_entries = first_offset / (offset_size as u64);
    let blob_count = table_entries.saturating_sub(1);
    if u64::from(blob_idx) >= blob_count {
        return Err(ZimtoniteError::Zim(format!(
            "blob index {blob_idx} out of bounds (cluster has {blob_count} blobs)"
        )));
    }

    let idx = blob_idx as usize;
    let start_u64 = read_blob_offset(cluster_bytes, extended, idx * offset_size)?;
    let end_u64 = read_blob_offset(cluster_bytes, extended, (idx + 1) * offset_size)?;

    let start = usize::try_from(start_u64)
        .map_err(|_| ZimtoniteError::Zim("blob start offset overflow".to_string()))?;
    let end = usize::try_from(end_u64)
        .map_err(|_| ZimtoniteError::Zim("blob end offset overflow".to_string()))?;

    if start > end || end > cluster_bytes.len() {
        return Err(ZimtoniteError::Zim(format!(
            "invalid blob {blob_idx} byte range [{start}..{end}) in cluster of len {}",
            cluster_bytes.len()
        )));
    }

    Ok(Bytes::copy_from_slice(&cluster_bytes[start..end]))
}

fn read_blob_offset(cluster_bytes: &[u8], extended: bool, byte_offset: usize) -> Result<u64> {
    if extended {
        read_u64_le(cluster_bytes, byte_offset)
    } else {
        read_u32_le(cluster_bytes, byte_offset).map(u64::from)
    }
}

/// Returns `true` if `compression` represents an uncompressed cluster.
pub const fn is_uncompressed(compression: u8) -> bool {
    compression == COMP_DEFAULT || compression == COMP_NONE
}
