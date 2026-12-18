//! Pointer-only Tantivy BM25 and title index store.
//!
//! Chunk text (`body`, `title`, `section`, `aliases`, `title_exact`) is indexed
//! for BM25 and exact title matching without ever being stored in Tantivy. Only
//! structural [`ChunkPointer`] fields are persisted in the document store.

use std::path::Path;

use std::ops::Bound;
use tantivy::collector::TopDocs;

use tantivy::query::{BooleanQuery, Occur, Query, QueryParser, RangeQuery, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, NumericOptions, Schema, TantivyDocument, Term, TextFieldIndexing,
    TextOptions, Value, FAST, INDEXED, STORED, STRING,
};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy};

use crate::error::{Result, ZimtoniteError};
use crate::types::{ChunkKind, ChunkPointer, ExtractedChunk};

/// Tokenizer for BM25 text fields of new indexes: Tantivy's built-in English
/// stemmer, so "theorems" matches "theorem". Indexes built before it record the
/// `default` tokenizer in their schema and keep using it at query time.
pub const TEXT_TOKENIZER: &str = "en_stem";

/// Indexed-only (never stored) text options with positions, tokenized with [`TEXT_TOKENIZER`].
fn indexed_text_options() -> TextOptions {
    TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer(TEXT_TOKENIZER)
            .set_index_option(IndexRecordOption::WithFreqsAndPositions),
    )
}

/// Default Tantivy writer heap size (128 MiB).
pub const DEFAULT_TANTIVY_HEAP_BYTES: usize = 128 * 1024 * 1024;

/// A single BM25 search hit containing only the stored pointer and score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Hit {
    /// Structural pointer identifying the chunk inside the ZIM archive.
    pub pointer: ChunkPointer,
    /// Raw Tantivy BM25 score.
    pub score: f32,
}

/// Schema field handles for [`TantivyBookIndex`].
#[derive(Debug, Clone, Copy)]
pub struct TantivyFields {
    /// Indexed-only chunk body text (never stored).
    pub body: Field,
    /// Indexed-only article title text (never stored).
    pub title: Field,
    /// Indexed-only section heading text (never stored).
    pub section: Field,
    /// Indexed-only redirect alias text (never stored).
    pub aliases: Field,
    /// Indexed-only lowercased exact title and redirect aliases (never stored).
    pub title_exact: Field,
    /// Stored/indexed/fast unique chunk ID.
    pub chunk_id: Field,
    /// Stored/fast book catalog ID.
    pub book_id: Field,
    /// Stored/indexed/fast ZIM entry index.
    pub entry_idx: Field,
    /// Stored section ordinal within the article.
    pub section_ord: Field,
    /// Stored inclusive start paragraph index.
    pub para_start: Field,
    /// Stored exclusive end paragraph index.
    pub para_end: Field,
    /// Stored/indexed chunk kind (`lead`, `section`, `infobox`, `table`).
    pub kind: Field,
    /// Stored token count.
    pub tokens: Field,
    /// Stored deterministic XXH64 text hash.
    pub text_hash: Field,
}

impl TantivyFields {
    /// Builds the pointer-only Tantivy schema and returns `(Schema, TantivyFields)`.
    pub fn build_schema() -> (Schema, Self) {
        let mut builder = Schema::builder();

        // Indexed-only text fields: never marked STORED so no article or chunk
        // text is ever persisted in Tantivy's document store.
        let body = builder.add_text_field("body", indexed_text_options());
        let title = builder.add_text_field("title", indexed_text_options());
        let section = builder.add_text_field("section", indexed_text_options());
        let aliases = builder.add_text_field("aliases", indexed_text_options());
        let title_exact = builder.add_text_field("title_exact", STRING);

        let chunk_id = builder.add_u64_field("chunk_id", INDEXED | STORED | FAST);
        let book_id = builder.add_u64_field("book_id", STORED | FAST);
        let entry_idx = builder.add_u64_field("entry_idx", INDEXED | STORED | FAST);
        let stored_u64 = NumericOptions::default().set_stored();
        let section_ord = builder.add_u64_field("section_ord", stored_u64.clone());
        let para_start = builder.add_u64_field("para_start", stored_u64.clone());
        let para_end = builder.add_u64_field("para_end", stored_u64.clone());
        let kind = builder.add_text_field("kind", STRING | STORED);
        let tokens = builder.add_u64_field("tokens", stored_u64.clone());
        let text_hash = builder.add_u64_field("text_hash", stored_u64);

        let schema = builder.build();
        let fields = Self {
            body,
            title,
            section,
            aliases,
            title_exact,
            chunk_id,
            book_id,
            entry_idx,
            section_ord,
            para_start,
            para_end,
            kind,
            tokens,
            text_hash,
        };
        (schema, fields)
    }

    fn from_schema(schema: &Schema) -> Result<Self> {
        let get = |name: &str| {
            schema.get_field(name).map_err(|err| {
                ZimtoniteError::Index(format!("missing Tantivy schema field '{name}': {err}"))
            })
        };
        Ok(Self {
            body: get("body")?,
            title: get("title")?,
            section: get("section")?,
            aliases: get("aliases")?,
            title_exact: get("title_exact")?,
            chunk_id: get("chunk_id")?,
            book_id: get("book_id")?,
            entry_idx: get("entry_idx")?,
            section_ord: get("section_ord")?,
            para_start: get("para_start")?,
            para_end: get("para_end")?,
            kind: get("kind")?,
            tokens: get("tokens")?,
            text_hash: get("text_hash")?,
        })
    }
}

/// Per-book Tantivy index storing only [`ChunkPointer`] metadata.
pub struct TantivyBookIndex {
    index: Index,
    reader: IndexReader,
    fields: TantivyFields,
}

impl std::fmt::Debug for TantivyBookIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TantivyBookIndex")
            .field("fields", &self.fields)
            .finish()
    }
}

impl TantivyBookIndex {
    /// Creates a new Tantivy index or opens an existing one in `dir`.
    pub fn create_or_open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let meta_path = dir.join("meta.json");
        let (index, fields) = if meta_path.exists() {
            let index = Index::open_in_dir(dir)?;
            let fields = TantivyFields::from_schema(&index.schema())?;
            (index, fields)
        } else {
            let (schema, fields) = TantivyFields::build_schema();
            let index = Index::create_in_dir(dir, schema)?;
            (index, fields)
        };
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()?;
        Ok(Self {
            index,
            reader,
            fields,
        })
    }

    /// Opens an existing Tantivy index in `dir` for read-only serving.
    pub fn open_readonly(dir: &Path) -> Result<Self> {
        let index = Index::open_in_dir(dir)?;
        let fields = TantivyFields::from_schema(&index.schema())?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        Ok(Self {
            index,
            reader,
            fields,
        })
    }

    /// Returns the schema field handles.
    pub fn fields(&self) -> TantivyFields {
        self.fields
    }

    /// Returns a reference to the underlying Tantivy [`Schema`].
    pub fn schema(&self) -> Schema {
        self.index.schema()
    }

    /// Opens an [`IndexWriter`] wrapper with the given memory budget.
    pub fn writer(&self, heap_bytes: usize) -> Result<TantivyBookWriter> {
        let writer = self.index.writer(heap_bytes.max(15_000_000))?;
        Ok(TantivyBookWriter {
            writer,
            fields: self.fields,
        })
    }

    /// Reloads the reader so recently committed segments become visible.
    pub fn reload(&self) -> Result<()> {
        self.reader.reload()?;
        Ok(())
    }

    /// Returns the total number of indexed chunk documents.
    pub fn doc_count(&self) -> Result<u64> {
        Ok(self.reader.searcher().num_docs())
    }

    /// Searches BM25 across `title`, `section`, `aliases`, and `body`.
    pub fn search_bm25(&self, query_text: &str, limit: usize) -> Result<Vec<Bm25Hit>> {
        let trimmed = query_text.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let searcher = self.reader.searcher();
        let mut parser = QueryParser::for_index(
            &self.index,
            vec![
                self.fields.title,
                self.fields.section,
                self.fields.aliases,
                self.fields.body,
            ],
        );
        parser.set_field_boost(self.fields.title, 3.0);
        parser.set_field_boost(self.fields.aliases, 2.5);
        parser.set_field_boost(self.fields.section, 2.0);
        parser.set_field_boost(self.fields.body, 1.0);

        let (query, _errors) = parser.parse_query_lenient(trimmed);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit))?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let pointer = self.pointer_from_doc(&doc)?;
            hits.push(Bm25Hit { pointer, score });
        }
        Ok(hits)
    }

    /// Finds exact title or redirect alias matches and returns their `Lead` and `Infobox` pointers.
    pub fn search_title_lead_infobox(
        &self,
        query_text: &str,
        limit: usize,
    ) -> Result<Vec<ChunkPointer>> {
        let normalized = normalize_title_key(query_text);
        if normalized.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let title_term = Term::from_field_text(self.fields.title_exact, &normalized);
        let title_query: Box<dyn Query> =
            Box::new(TermQuery::new(title_term, IndexRecordOption::Basic));
        self.lead_infobox_pointers(title_query, limit)
    }

    /// Finds titles that are the query plus a parenthesised qualifier, the
    /// Wikipedia disambiguation style ("Go" finds "Go (game)" and "Go (verb)"),
    /// and returns their `Lead` and `Infobox` pointers. Exact matches are not included.
    pub fn search_title_qualified_lead_infobox(
        &self,
        query_text: &str,
        limit: usize,
    ) -> Result<Vec<ChunkPointer>> {
        let normalized = normalize_title_key(query_text);
        if normalized.is_empty() || normalized.ends_with(')') || limit == 0 {
            return Ok(Vec::new());
        }
        // Every key that starts with "<title> (" sorts before "<title> )".
        let lower = Term::from_field_text(self.fields.title_exact, &format!("{normalized} ("));
        let upper = Term::from_field_text(self.fields.title_exact, &format!("{normalized} )"));
        let title_query: Box<dyn Query> = Box::new(RangeQuery::new(
            Bound::Included(lower),
            Bound::Excluded(upper),
        ));
        self.lead_infobox_pointers(title_query, limit)
    }

    /// Runs `title_query` restricted to `Lead`/`Infobox` chunks, ordered lead first.
    fn lead_infobox_pointers(
        &self,
        title_query: Box<dyn Query>,
        limit: usize,
    ) -> Result<Vec<ChunkPointer>> {
        let searcher = self.reader.searcher();
        let lead_term = Term::from_field_text(self.fields.kind, ChunkKind::Lead.as_str());
        let infobox_term = Term::from_field_text(self.fields.kind, ChunkKind::Infobox.as_str());
        let kind_query: Box<dyn Query> = Box::new(BooleanQuery::new(vec![
            (
                Occur::Should,
                Box::new(TermQuery::new(lead_term, IndexRecordOption::Basic)),
            ),
            (
                Occur::Should,
                Box::new(TermQuery::new(infobox_term, IndexRecordOption::Basic)),
            ),
        ]));

        let combined =
            BooleanQuery::new(vec![(Occur::Must, title_query), (Occur::Must, kind_query)]);

        let top_docs = searcher.search(&combined, &TopDocs::with_limit(limit))?;
        let mut pointers = Vec::with_capacity(top_docs.len());
        for (_score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            pointers.push(self.pointer_from_doc(&doc)?);
        }

        // Order lead chunks before infobox chunks, then by section ordinal and paragraph start.
        pointers.sort_by_key(|p| {
            let kind_rank = match p.kind {
                ChunkKind::Lead => 0_u8,
                ChunkKind::Infobox => 1_u8,
                ChunkKind::Section => 2_u8,
                ChunkKind::Table => 3_u8,
            };
            (kind_rank, p.entry_idx, p.section_ord, p.para_start)
        });
        Ok(pointers)
    }

    /// Reads the raw stored [`TantivyDocument`] for a `chunk_id` (used for verification and tests).
    pub fn fetch_raw_doc_by_chunk_id(&self, chunk_id: u64) -> Result<Option<TantivyDocument>> {
        let searcher = self.reader.searcher();
        let term = Term::from_field_u64(self.fields.chunk_id, chunk_id);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(1))?;
        match top_docs.first() {
            Some((_, addr)) => Ok(Some(searcher.doc(*addr)?)),
            None => Ok(None),
        }
    }

    /// Resolves stored [`ChunkPointer`] metadata for a slice of `chunk_id` keys.
    pub fn lookup_pointers(
        &self,
        chunk_ids: &[u64],
    ) -> Result<std::collections::HashMap<u64, ChunkPointer>> {
        let mut out = std::collections::HashMap::with_capacity(chunk_ids.len());
        if chunk_ids.is_empty() {
            return Ok(out);
        }
        let searcher = self.reader.searcher();
        let clauses: Vec<(Occur, Box<dyn Query>)> = chunk_ids
            .iter()
            .map(|&id| {
                let term = Term::from_field_u64(self.fields.chunk_id, id);
                let q: Box<dyn Query> = Box::new(TermQuery::new(term, IndexRecordOption::Basic));
                (Occur::Should, q)
            })
            .collect();
        let query = BooleanQuery::new(clauses);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(chunk_ids.len()))?;
        for (_score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let ptr = self.pointer_from_doc(&doc)?;
            out.insert(ptr.chunk_id, ptr);
        }
        Ok(out)
    }

    /// Decodes a [`ChunkPointer`] from a stored [`TantivyDocument`].
    pub fn pointer_from_doc(&self, doc: &TantivyDocument) -> Result<ChunkPointer> {
        let get_u64 = |field: Field, name: &str| -> Result<u64> {
            doc.get_first(field)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| ZimtoniteError::Index(format!("missing stored field '{name}'")))
        };

        let kind_str = doc
            .get_first(self.fields.kind)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ZimtoniteError::Index("missing stored field 'kind'".to_string()))?;
        let kind: ChunkKind = kind_str.parse()?;

        Ok(ChunkPointer {
            chunk_id: get_u64(self.fields.chunk_id, "chunk_id")?,
            book_id: u32::try_from(get_u64(self.fields.book_id, "book_id")?)
                .map_err(|_| ZimtoniteError::Index("book_id overflow".to_string()))?,
            entry_idx: u32::try_from(get_u64(self.fields.entry_idx, "entry_idx")?)
                .map_err(|_| ZimtoniteError::Index("entry_idx overflow".to_string()))?,
            section_ord: u16::try_from(get_u64(self.fields.section_ord, "section_ord")?)
                .map_err(|_| ZimtoniteError::Index("section_ord overflow".to_string()))?,
            para_start: u16::try_from(get_u64(self.fields.para_start, "para_start")?)
                .map_err(|_| ZimtoniteError::Index("para_start overflow".to_string()))?,
            para_end: u16::try_from(get_u64(self.fields.para_end, "para_end")?)
                .map_err(|_| ZimtoniteError::Index("para_end overflow".to_string()))?,
            kind,
            tokens: u16::try_from(get_u64(self.fields.tokens, "tokens")?)
                .map_err(|_| ZimtoniteError::Index("tokens overflow".to_string()))?,
            text_hash: get_u64(self.fields.text_hash, "text_hash")?,
        })
    }
}

/// Write handle for indexing chunks into [`TantivyBookIndex`].
pub struct TantivyBookWriter {
    writer: IndexWriter,
    fields: TantivyFields,
}

impl TantivyBookWriter {
    /// Adds an extracted chunk and any article redirect aliases to Tantivy without storing text.
    pub fn add_chunk(&mut self, chunk: &ExtractedChunk, aliases: &[String]) -> Result<()> {
        let p = chunk.pointer;
        let mut doc = TantivyDocument::new();

        doc.add_text(self.fields.body, &chunk.text);
        doc.add_text(self.fields.title, &chunk.title);
        doc.add_text(self.fields.section, &chunk.section_title);

        let exact_title = normalize_title_key(&chunk.title);
        if !exact_title.is_empty() {
            doc.add_text(self.fields.title_exact, &exact_title);
        }
        for alias in aliases {
            if !alias.trim().is_empty() {
                doc.add_text(self.fields.aliases, alias);
                let exact_alias = normalize_title_key(alias);
                if !exact_alias.is_empty() {
                    doc.add_text(self.fields.title_exact, &exact_alias);
                }
            }
        }

        doc.add_u64(self.fields.chunk_id, p.chunk_id);
        doc.add_u64(self.fields.book_id, u64::from(p.book_id));
        doc.add_u64(self.fields.entry_idx, u64::from(p.entry_idx));
        doc.add_u64(self.fields.section_ord, u64::from(p.section_ord));
        doc.add_u64(self.fields.para_start, u64::from(p.para_start));
        doc.add_u64(self.fields.para_end, u64::from(p.para_end));
        doc.add_text(self.fields.kind, p.kind.as_str());
        doc.add_u64(self.fields.tokens, u64::from(p.tokens));
        doc.add_u64(self.fields.text_hash, p.text_hash);

        self.writer.add_document(doc)?;
        Ok(())
    }

    /// Deletes any existing documents belonging to `entry_idx` (useful on resume before re-adding).
    pub fn delete_entry(&mut self, entry_idx: u32) {
        let term = Term::from_field_u64(self.fields.entry_idx, u64::from(entry_idx));
        self.writer.delete_term(term);
    }

    /// Commits pending Tantivy segments durably to disk.
    pub fn commit(&mut self) -> Result<()> {
        self.writer.commit()?;
        Ok(())
    }
}

/// Normalizes an article title or redirect alias for exact case-insensitive lookup.
pub fn normalize_title_key(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_chunk(chunk_id: u64, entry_idx: u32, kind: ChunkKind, text: &str) -> ExtractedChunk {
        ExtractedChunk {
            pointer: ChunkPointer {
                chunk_id,
                book_id: 7,
                entry_idx,
                section_ord: 0,
                para_start: 0,
                para_end: 2,
                kind,
                tokens: 42,
                text_hash: 0xdead_beef_cafe_0000 + chunk_id,
            },
            title: "Zeppelin".to_string(),
            section_title: "Introduction".to_string(),
            anchor: Some("introduction".to_string()),
            breadcrumbs: vec!["Zeppelin".to_string(), "Introduction".to_string()],
            text: text.to_string(),
        }
    }

    #[test]
    fn stores_only_pointer_fields_and_zero_text() {
        let dir = TempDir::new().expect("temp dir");
        let index = TantivyBookIndex::create_or_open(dir.path()).expect("create index");

        // Verify schema itself marks all text payload fields as non-stored.
        let schema = index.schema();
        let fields = index.fields();
        for f in [
            fields.body,
            fields.title,
            fields.section,
            fields.aliases,
            fields.title_exact,
        ] {
            assert!(
                !schema.get_field_entry(f).is_stored(),
                "text field {:?} must never be STORED",
                schema.get_field_name(f)
            );
        }

        let chunk = sample_chunk(
            101,
            12,
            ChunkKind::Lead,
            "Count Ferdinand von Zeppelin pioneered rigid airship design.",
        );
        let mut writer = index.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer
            .add_chunk(&chunk, &["Rigid Airship".to_string()])
            .expect("add chunk");
        writer.commit().expect("commit");
        index.reload().expect("reload");

        // Verify retrieved document has None for body, title, section, aliases, title_exact.
        let doc = index
            .fetch_raw_doc_by_chunk_id(101)
            .expect("fetch doc")
            .expect("doc present");
        assert!(doc.get_first(fields.body).is_none());
        assert!(doc.get_first(fields.title).is_none());
        assert!(doc.get_first(fields.section).is_none());
        assert!(doc.get_first(fields.aliases).is_none());
        assert!(doc.get_first(fields.title_exact).is_none());

        let decoded = index.pointer_from_doc(&doc).expect("decode pointer");
        assert_eq!(decoded, chunk.pointer);

        // BM25 search still matches the indexed text without storing it.
        let bm25_hits = index.search_bm25("rigid airship", 10).expect("bm25 search");
        assert_eq!(bm25_hits.len(), 1);
        assert_eq!(bm25_hits[0].pointer, chunk.pointer);

        // Exact title and redirect alias matching returns Lead/Infobox pointers.
        let title_hits = index
            .search_title_lead_infobox("rigid airship", 10)
            .expect("title search");
        assert_eq!(title_hits, vec![chunk.pointer]);
    }

    #[test]
    fn qualified_titles_match_the_bare_query() {
        let dir = TempDir::new().expect("temp dir");
        let index = TantivyBookIndex::create_or_open(dir.path()).expect("create index");
        let mut writer = index.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        for (id, title) in [
            (1, "Go"),
            (2, "Go (game)"),
            (3, "Go (programming language)"),
            (4, "Gopher"),
            (5, "Go Go Go"),
            (6, "Go(game)"),
        ] {
            let mut chunk = sample_chunk(id, id as u32, ChunkKind::Lead, "text");
            chunk.title = title.to_string();
            writer.add_chunk(&chunk, &[]).expect("add chunk");
        }
        // Sections of a qualified article are not title matches.
        let mut section = sample_chunk(7, 2, ChunkKind::Section, "rules");
        section.title = "Go (game)".to_string();
        writer.add_chunk(&section, &[]).expect("add chunk");
        writer.commit().expect("commit");
        index.reload().expect("reload");

        let ids = |hits: Vec<ChunkPointer>| hits.iter().map(|p| p.chunk_id).collect::<Vec<_>>();
        assert_eq!(
            ids(index
                .search_title_qualified_lead_infobox("GO", 10)
                .expect("q")),
            vec![2, 3]
        );
        assert_eq!(
            ids(index.search_title_lead_infobox("go", 10).expect("exact")),
            vec![1]
        );
        assert!(index
            .search_title_qualified_lead_infobox("go (game)", 10)
            .expect("q")
            .is_empty());
    }

    #[test]
    fn new_indexes_match_english_word_forms() {
        let dir = TempDir::new().expect("temp dir");
        let index = TantivyBookIndex::create_or_open(dir.path()).expect("create index");
        let schema = index.schema();
        for f in [
            index.fields().body,
            index.fields().title,
            index.fields().section,
            index.fields().aliases,
        ] {
            let tokenizer = match schema.get_field_entry(f).field_type() {
                tantivy::schema::FieldType::Str(opts) => opts
                    .get_indexing_options()
                    .map(|i| i.tokenizer().to_string()),
                _ => None,
            };
            assert_eq!(tokenizer.as_deref(), Some(TEXT_TOKENIZER));
        }

        let chunk = sample_chunk(
            1,
            3,
            ChunkKind::Section,
            "Pythagoras proved the theorem about right triangles.",
        );
        let mut writer = index.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer.add_chunk(&chunk, &[]).expect("add chunk");
        writer.commit().expect("commit");
        index.reload().expect("reload");

        for query in ["theorems", "proving triangle", "Triangles"] {
            let hits = index.search_bm25(query, 10).expect("bm25");
            assert_eq!(hits.len(), 1, "query {query:?}");
        }
    }

    #[test]
    fn indexes_built_without_stemming_still_open_and_search() {
        let dir = TempDir::new().expect("temp dir");
        // The schema written by indexes built before stemming: `TEXT` uses the
        // `default` tokenizer.
        let mut builder = Schema::builder();
        for name in ["body", "title", "section", "aliases"] {
            builder.add_text_field(name, tantivy::schema::TEXT);
        }
        builder.add_text_field("title_exact", STRING);
        builder.add_u64_field("chunk_id", INDEXED | STORED | FAST);
        builder.add_u64_field("book_id", STORED | FAST);
        builder.add_u64_field("entry_idx", INDEXED | STORED | FAST);
        let stored_u64 = NumericOptions::default().set_stored();
        for name in ["section_ord", "para_start", "para_end"] {
            builder.add_u64_field(name, stored_u64.clone());
        }
        builder.add_text_field("kind", STRING | STORED);
        builder.add_u64_field("tokens", stored_u64.clone());
        builder.add_u64_field("text_hash", stored_u64);
        Index::create_in_dir(dir.path(), builder.build()).expect("legacy index");

        let index = TantivyBookIndex::create_or_open(dir.path()).expect("open legacy");
        let chunk = sample_chunk(1, 3, ChunkKind::Section, "The theorem about triangles.");
        let mut writer = index.writer(DEFAULT_TANTIVY_HEAP_BYTES).expect("writer");
        writer.add_chunk(&chunk, &[]).expect("add chunk");
        writer.commit().expect("commit");
        index.reload().expect("reload");

        assert_eq!(index.search_bm25("theorem", 10).expect("bm25").len(), 1);
        // Without stemming, other word forms do not match.
        assert!(index.search_bm25("theorems", 10).expect("bm25").is_empty());
        // Query-time title lookups work on old indexes too.
        assert_eq!(
            index
                .search_title_lead_infobox("zeppelin", 10)
                .expect("title")
                .len(),
            0
        );
        let readonly = TantivyBookIndex::open_readonly(dir.path()).expect("readonly");
        assert_eq!(
            readonly.search_bm25("triangles", 10).expect("bm25").len(),
            1
        );
    }
}
