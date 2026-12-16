//! Temporary chunk and vector spool files used between indexing stages.
//!
//! Spool files exist strictly during an active indexing job (`spool/<job_id>.*`)
//! so Stage 3 can embed chunks in batches and resume across restarts without
//! re-parsing the ZIM archive. Stage 5 deletes all spool files unconditionally.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use uuid::Uuid;

use crate::error::{Result, ZimtoniteError};
use crate::types::{ChunkKind, ChunkPointer, ExtractedChunk};

const CHUNK_SPOOL_MAGIC: &[u8; 8] = b"ZMTSPL01";
const VECTOR_SPOOL_MAGIC: &[u8; 8] = b"ZMTVEC01";

/// Returns the temporary chunk spool path `spool/<job_id>.bin`.
pub fn chunk_spool_path(spool_dir: &Path, job_id: Uuid) -> PathBuf {
    spool_dir.join(format!("{job_id}.bin"))
}

/// Returns the temporary vector spool path `spool/<job_id>.vecs`.
pub fn vector_spool_path(spool_dir: &Path, job_id: Uuid) -> PathBuf {
    spool_dir.join(format!("{job_id}.vecs"))
}

/// Returns the temporary redirect-aliases path `spool/<job_id>.aliases.json`.
pub fn aliases_spool_path(spool_dir: &Path, job_id: Uuid) -> PathBuf {
    spool_dir.join(format!("{job_id}.aliases.json"))
}

/// Deletes all temporary spool files for `job_id` (ignoring missing files),
/// including the external-embed export directory `spool/<job_id>.colab/`.
pub fn delete_spool(spool_dir: &Path, job_id: Uuid) -> Result<()> {
    for path in [
        chunk_spool_path(spool_dir, job_id),
        vector_spool_path(spool_dir, job_id),
        aliases_spool_path(spool_dir, job_id),
    ] {
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(ZimtoniteError::Io(err)),
        }
    }
    let external_dir = spool_dir.join(format!("{job_id}.colab"));
    match std::fs::remove_dir_all(&external_dir) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(ZimtoniteError::Io(err)),
    }
    Ok(())
}

/// Persists Stage 1 redirect aliases to a temporary file alongside the spool.
pub fn write_aliases_spool(
    spool_dir: &Path,
    job_id: Uuid,
    aliases: &HashMap<u32, Vec<String>>,
) -> Result<()> {
    std::fs::create_dir_all(spool_dir)?;
    let path = aliases_spool_path(spool_dir, job_id);
    let tmp = spool_dir.join(format!(".{job_id}.aliases.json.tmp"));
    let json = serde_json::to_string(aliases)?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// Loads Stage 1 redirect aliases from the temporary spool sidecar if present.
pub fn read_aliases_spool(spool_dir: &Path, job_id: Uuid) -> Result<HashMap<u32, Vec<String>>> {
    let path = aliases_spool_path(spool_dir, job_id);
    if !path.exists() {
        return Ok(HashMap::new());
    }
    let raw = std::fs::read_to_string(&path)?;
    let aliases: HashMap<u32, Vec<String>> = serde_json::from_str(&raw)?;
    Ok(aliases)
}

/// Record stored in `spool/<job_id>.bin` for Stage 3 embedding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpoolChunkRecord {
    /// Structural chunk pointer.
    pub pointer: ChunkPointer,
    /// Article title.
    pub title: String,
    /// Section heading title.
    pub section_title: String,
    /// Normalized plain-text chunk body.
    pub text: String,
}

impl From<&ExtractedChunk> for SpoolChunkRecord {
    fn from(chunk: &ExtractedChunk) -> Self {
        Self {
            pointer: chunk.pointer,
            title: chunk.title.clone(),
            section_title: chunk.section_title.clone(),
            text: chunk.text.clone(),
        }
    }
}

/// Sequential binary writer for `spool/<job_id>.bin`.
pub struct SpoolWriter {
    writer: BufWriter<File>,
    records_written: u64,
}

impl SpoolWriter {
    /// Creates (or truncates) `path` and writes the chunk spool header.
    pub fn create(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(CHUNK_SPOOL_MAGIC)?;
        writer.flush()?;
        Ok(Self {
            writer,
            records_written: 0,
        })
    }

    /// Opens an existing chunk spool for appending after `existing_records` valid records.
    ///
    /// Any trailing partial record left by an abrupt crash is truncated cleanly.
    pub fn open_for_resume(path: &Path, existing_records: u64) -> Result<Self> {
        if !path.exists() || existing_records == 0 {
            return Self::create(path);
        }

        let valid_end = scan_valid_chunk_offset(path, existing_records)?;
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        file.set_len(valid_end)?;
        let mut file = file;
        file.seek(SeekFrom::End(0))?;
        Ok(Self {
            writer: BufWriter::new(file),
            records_written: existing_records,
        })
    }

    /// Appends a chunk record to the spool.
    pub fn append(&mut self, record: &SpoolChunkRecord) -> Result<()> {
        let p = &record.pointer;
        self.writer.write_all(&p.chunk_id.to_le_bytes())?;
        self.writer.write_all(&p.book_id.to_le_bytes())?;
        self.writer.write_all(&p.entry_idx.to_le_bytes())?;
        self.writer.write_all(&p.section_ord.to_le_bytes())?;
        self.writer.write_all(&p.para_start.to_le_bytes())?;
        self.writer.write_all(&p.para_end.to_le_bytes())?;
        self.writer.write_all(&[encode_chunk_kind(p.kind)])?;
        self.writer.write_all(&p.tokens.to_le_bytes())?;
        self.writer.write_all(&p.text_hash.to_le_bytes())?;
        write_len_str(&mut self.writer, &record.title)?;
        write_len_str(&mut self.writer, &record.section_title)?;
        write_len_str(&mut self.writer, &record.text)?;
        self.records_written += 1;
        Ok(())
    }

    /// Flushes buffered writes to disk.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }

    /// Returns the number of records written through this handle.
    pub fn records_written(&self) -> u64 {
        self.records_written
    }
}

/// Sequential binary reader for `spool/<job_id>.bin`.
pub struct SpoolReader {
    reader: BufReader<File>,
}

impl SpoolReader {
    /// Opens `path` and verifies the chunk spool header.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut magic = [0_u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != CHUNK_SPOOL_MAGIC {
            return Err(ZimtoniteError::Index(format!(
                "invalid chunk spool header in {}",
                path.display()
            )));
        }
        Ok(Self { reader })
    }

    /// Skips up to `count` records (used when resuming Stage 3 from a checkpoint).
    pub fn skip(&mut self, count: u64) -> Result<u64> {
        let mut skipped = 0;
        while skipped < count {
            if self.read_next()?.is_none() {
                break;
            }
            skipped += 1;
        }
        Ok(skipped)
    }

    /// Reads the next chunk record, or `None` at EOF.
    pub fn read_next(&mut self) -> Result<Option<SpoolChunkRecord>> {
        let mut head = [0_u8; 33];
        match self.reader.read_exact(&mut head) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(err) => return Err(ZimtoniteError::Io(err)),
        }

        let chunk_id = u64::from_le_bytes(head[0..8].try_into().map_err(slice_err)?);
        let book_id = u32::from_le_bytes(head[8..12].try_into().map_err(slice_err)?);
        let entry_idx = u32::from_le_bytes(head[12..16].try_into().map_err(slice_err)?);
        let section_ord = u16::from_le_bytes(head[16..18].try_into().map_err(slice_err)?);
        let para_start = u16::from_le_bytes(head[18..20].try_into().map_err(slice_err)?);
        let para_end = u16::from_le_bytes(head[20..22].try_into().map_err(slice_err)?);
        let kind = decode_chunk_kind(head[22])?;
        let tokens = u16::from_le_bytes(head[23..25].try_into().map_err(slice_err)?);
        let text_hash = u64::from_le_bytes(head[25..33].try_into().map_err(slice_err)?);

        let title = read_len_str(&mut self.reader)?;
        let section_title = read_len_str(&mut self.reader)?;
        let text = read_len_str(&mut self.reader)?;

        Ok(Some(SpoolChunkRecord {
            pointer: ChunkPointer {
                chunk_id,
                book_id,
                entry_idx,
                section_ord,
                para_start,
                para_end,
                kind,
                tokens,
                text_hash,
            },
            title,
            section_title,
            text,
        }))
    }

    /// Reads up to `batch_size` records from the spool.
    pub fn read_batch(&mut self, batch_size: usize) -> Result<Vec<SpoolChunkRecord>> {
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            match self.read_next()? {
                Some(rec) => batch.push(rec),
                None => break,
            }
        }
        Ok(batch)
    }
}

/// Sequential writer for Stage 3 -> Stage 4 temporary vectors (`spool/<job_id>.vecs`).
pub struct VectorSpoolWriter {
    writer: BufWriter<File>,
    dimensions: u32,
}

impl VectorSpoolWriter {
    /// Creates or resumes a vector spool aligned to `existing_vectors` records.
    pub fn create_or_resume(path: &Path, dimensions: u32, existing_vectors: u64) -> Result<Self> {
        if dimensions == 0 {
            return Err(ZimtoniteError::Validation(
                "vector spool dimensions must be > 0".to_string(),
            ));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        if existing_vectors > 0 && !path.exists() {
            return Err(ZimtoniteError::Index(format!(
                "vector spool {} is missing but the checkpoint records {existing_vectors} embedded chunks; restart the semantic stage",
                path.display()
            )));
        }

        if existing_vectors > 0 {
            let expected_len = 12_u64 + existing_vectors * (8_u64 + u64::from(dimensions) * 4);
            let file = OpenOptions::new().read(true).write(true).open(path)?;
            let mut header = [0_u8; 12];
            (&file).read_exact(&mut header)?;
            if &header[0..8] != VECTOR_SPOOL_MAGIC {
                return Err(ZimtoniteError::Index(format!(
                    "invalid vector spool header in {}",
                    path.display()
                )));
            }
            let file_dims = u32::from_le_bytes(header[8..12].try_into().map_err(slice_err)?);
            if file_dims != dimensions {
                return Err(ZimtoniteError::ManifestMismatch(format!(
                    "vector spool dimensions mismatch: file has {file_dims}, expected {dimensions}"
                )));
            }
            let actual_len = file.metadata()?.len();
            if actual_len < expected_len {
                // Recreating the file here would silently drop every vector the
                // checkpoint counts as embedded, so fail loudly instead.
                let record_bytes = 8_u64 + u64::from(dimensions) * 4;
                let on_disk = actual_len.saturating_sub(12) / record_bytes;
                return Err(ZimtoniteError::Index(format!(
                    "vector spool {} holds {on_disk} vectors but the checkpoint records {existing_vectors}; restart the semantic stage",
                    path.display()
                )));
            }
            // Drop any records written after the last checkpoint.
            file.set_len(expected_len)?;
            let mut file = file;
            file.seek(SeekFrom::End(0))?;
            return Ok(Self {
                writer: BufWriter::new(file),
                dimensions,
            });
        }

        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(VECTOR_SPOOL_MAGIC)?;
        writer.write_all(&dimensions.to_le_bytes())?;
        writer.flush()?;
        Ok(Self { writer, dimensions })
    }

    /// Appends one `(chunk_id, vector)` record to the vector spool.
    pub fn append(&mut self, chunk_id: u64, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimensions as usize {
            return Err(ZimtoniteError::Validation(format!(
                "vector spool dimension mismatch: expected {}, got {}",
                self.dimensions,
                vector.len()
            )));
        }
        self.writer.write_all(&chunk_id.to_le_bytes())?;
        for &val in vector {
            self.writer.write_all(&val.to_le_bytes())?;
        }
        Ok(())
    }

    /// Flushes buffered vector records and syncs them to disk.
    ///
    /// Callers checkpoint `chunks_embedded` right after this, so the data must be
    /// durable before the checkpoint is, or a crash could leave the checkpoint
    /// ahead of the spool.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()?;
        Ok(())
    }
}

/// Sequential reader for Stage 4 vector indexing (`spool/<job_id>.vecs`).
pub struct VectorSpoolReader {
    reader: BufReader<File>,
    dimensions: u32,
    record_count: u64,
}

impl VectorSpoolReader {
    /// Opens `path`, validates the header, and computes record count from file length.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        let mut header = [0_u8; 12];
        reader.read_exact(&mut header)?;
        if &header[0..8] != VECTOR_SPOOL_MAGIC {
            return Err(ZimtoniteError::Index(format!(
                "invalid vector spool header in {}",
                path.display()
            )));
        }
        let dimensions = u32::from_le_bytes(header[8..12].try_into().map_err(slice_err)?);
        let record_bytes = 8_u64 + u64::from(dimensions) * 4;
        let record_count = file_len.saturating_sub(12) / record_bytes.max(1);
        Ok(Self {
            reader,
            dimensions,
            record_count,
        })
    }

    /// Returns the vector dimensionality stored in the spool.
    pub fn dimensions(&self) -> u32 {
        self.dimensions
    }

    /// Returns the number of complete vector records in the spool.
    pub fn record_count(&self) -> u64 {
        self.record_count
    }

    /// Reads the next `(chunk_id, vector)` pair, or `None` at EOF.
    pub fn read_next(&mut self) -> Result<Option<(u64, Vec<f32>)>> {
        let mut id_buf = [0_u8; 8];
        match self.reader.read_exact(&mut id_buf) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(err) => return Err(ZimtoniteError::Io(err)),
        }
        let chunk_id = u64::from_le_bytes(id_buf);
        let byte_len = (self.dimensions as usize) * 4;
        let mut raw = vec![0_u8; byte_len];
        match self.reader.read_exact(&mut raw) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(err) => return Err(ZimtoniteError::Io(err)),
        }
        let mut vec = Vec::with_capacity(self.dimensions as usize);
        for chunk in raw.chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().map_err(slice_err)?;
            vec.push(f32::from_le_bytes(arr));
        }
        Ok(Some((chunk_id, vec)))
    }
}

fn scan_valid_chunk_offset(path: &Path, max_records: u64) -> Result<u64> {
    let mut reader = SpoolReader::open(path)?;
    let mut count = 0;
    let mut offset = CHUNK_SPOOL_MAGIC.len() as u64;
    while count < max_records {
        match reader.read_next()? {
            Some(_) => {
                count += 1;
                offset = reader.reader.stream_position()?;
            }
            None => break,
        }
    }
    Ok(offset)
}

fn write_len_str(writer: &mut BufWriter<File>, s: &str) -> Result<()> {
    let bytes = s.as_bytes();
    let len = u32::try_from(bytes.len())
        .map_err(|_| ZimtoniteError::Index("spooled string exceeds u32 length".to_string()))?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(bytes)?;
    Ok(())
}

fn read_len_str(reader: &mut BufReader<File>) -> Result<String> {
    let mut len_buf = [0_u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0_u8; len];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|err| ZimtoniteError::Index(format!("invalid UTF-8 in spool record: {err}")))
}

fn encode_chunk_kind(kind: ChunkKind) -> u8 {
    match kind {
        ChunkKind::Lead => 0,
        ChunkKind::Section => 1,
        ChunkKind::Infobox => 2,
        ChunkKind::Table => 3,
    }
}

fn decode_chunk_kind(byte: u8) -> Result<ChunkKind> {
    match byte {
        0 => Ok(ChunkKind::Lead),
        1 => Ok(ChunkKind::Section),
        2 => Ok(ChunkKind::Infobox),
        3 => Ok(ChunkKind::Table),
        other => Err(ZimtoniteError::Index(format!(
            "invalid chunk kind byte in spool: {other}"
        ))),
    }
}

fn slice_err(_: std::array::TryFromSliceError) -> ZimtoniteError {
    ZimtoniteError::Index("unexpected slice conversion error in spool".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_record(id: u64, text: &str) -> SpoolChunkRecord {
        SpoolChunkRecord {
            pointer: ChunkPointer {
                chunk_id: id,
                book_id: 3,
                entry_idx: id as u32,
                section_ord: 1,
                para_start: 0,
                para_end: 3,
                kind: ChunkKind::Section,
                tokens: 64,
                text_hash: 999 + id,
            },
            title: format!("Title {id}"),
            section_title: format!("Section {id}"),
            text: text.to_string(),
        }
    }

    #[test]
    fn chunk_spool_write_skip_read_and_delete() {
        let dir = TempDir::new().expect("temp dir");
        let job_id = Uuid::new_v4();
        let path = chunk_spool_path(dir.path(), job_id);

        let r1 = make_record(1, "First chunk body.");
        let r2 = make_record(2, "Second chunk body.");
        let r3 = make_record(3, "Third chunk body.");

        let mut writer = SpoolWriter::create(&path).expect("create spool");
        writer.append(&r1).expect("append r1");
        writer.append(&r2).expect("append r2");
        writer.append(&r3).expect("append r3");
        writer.flush().expect("flush");
        assert_eq!(writer.records_written(), 3);

        let mut reader = SpoolReader::open(&path).expect("open spool");
        assert_eq!(reader.skip(1).expect("skip"), 1);
        let batch = reader.read_batch(4).expect("read batch");
        assert_eq!(batch, vec![r2, r3]);

        delete_spool(dir.path(), job_id).expect("delete spool");
        assert!(!path.exists());
    }

    #[test]
    fn vector_spool_write_resume_and_read() {
        let dir = TempDir::new().expect("temp dir");
        let job_id = Uuid::new_v4();
        let path = vector_spool_path(dir.path(), job_id);

        let mut w1 = VectorSpoolWriter::create_or_resume(&path, 4, 0).expect("create");
        w1.append(10, &[0.1, 0.2, 0.3, 0.4]).expect("v10");
        w1.append(20, &[0.5, 0.6, 0.7, 0.8]).expect("v20");
        w1.flush().expect("flush");
        drop(w1);

        let mut w2 = VectorSpoolWriter::create_or_resume(&path, 4, 1).expect("resume at 1");
        w2.append(30, &[0.9, 0.1, 0.2, 0.3]).expect("v30");
        w2.flush().expect("flush");
        drop(w2);

        let mut r = VectorSpoolReader::open(&path).expect("open");
        assert_eq!(r.dimensions(), 4);
        assert_eq!(r.record_count(), 2);
        assert_eq!(
            r.read_next().expect("read 1"),
            Some((10, vec![0.1, 0.2, 0.3, 0.4]))
        );
        assert_eq!(
            r.read_next().expect("read 2"),
            Some((30, vec![0.9, 0.1, 0.2, 0.3]))
        );
        assert_eq!(r.read_next().expect("eof"), None);
    }

    #[test]
    fn vector_spool_resume_refuses_spool_shorter_than_checkpoint() {
        let dir = TempDir::new().expect("temp dir");
        let path = vector_spool_path(dir.path(), Uuid::new_v4());

        // Checkpoint claims vectors but the spool file does not exist.
        assert!(VectorSpoolWriter::create_or_resume(&path, 4, 3).is_err());

        let mut w = VectorSpoolWriter::create_or_resume(&path, 4, 0).expect("create");
        w.append(1, &[0.1, 0.2, 0.3, 0.4]).expect("v1");
        w.append(2, &[0.5, 0.6, 0.7, 0.8]).expect("v2");
        w.flush().expect("flush");
        drop(w);

        // Checkpoint is ahead of the spool: must error, not truncate to empty.
        let err = VectorSpoolWriter::create_or_resume(&path, 4, 5)
            .err()
            .expect("error");
        assert!(err.to_string().contains("holds 2 vectors"));
        assert_eq!(
            VectorSpoolReader::open(&path).expect("open").record_count(),
            2
        );
    }
}
