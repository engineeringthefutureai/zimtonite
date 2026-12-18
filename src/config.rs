//! CLI parsing and startup configuration for Zimtonite.

use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use serde::Deserialize;

use crate::error::{Result, ZimtoniteError};
use crate::index::BundleParts;
use crate::types::{JobMode, SearchMode};

/// Default HTTP bind address for `zimtonite serve`.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8080";

/// Top-level Zimtonite CLI.
#[derive(Debug, Parser)]
#[command(
    name = "zimtonite",
    version,
    about = "Single-binary ZIM knowledge server with section-level hybrid search, Web UI, and MCP"
)]
pub struct Cli {
    /// Optional path to a TOML startup configuration file.
    #[arg(long, global = true, env = "ZIMTONITE_CONFIG", value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Runtime data directory (contains zims/, indexes/, spool/, zimtonite.db).
    #[arg(long, global = true, env = "ZIMTONITE_DATA_DIR", value_name = "DIR")]
    pub data_dir: Option<PathBuf>,

    /// Command to run.
    #[command(subcommand)]
    pub command: Command,
}

/// Supported CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the HTTP server (Web UI, /content/ ZIM server, JSON API, /mcp, /metrics).
    Serve(ServeArgs),
    /// Run a durable 5-stage indexing job headless against shared SQLite state.
    Index(IndexArgs),
    /// Run the 220-question section-level search evaluation benchmark.
    Eval(EvalArgs),
    /// Run the MCP server over stdio for desktop MCP clients.
    Mcp,
    /// Export a book's index artifacts into a portable `.tar.zst` bundle.
    Export(ExportArgs),
    /// Import a portable `.tar.zst` index bundle into this instance.
    Import(ImportArgs),
}

/// Arguments for `zimtonite serve`.
#[derive(Debug, Clone, Args)]
pub struct ServeArgs {
    /// Socket address to bind the HTTP server to.
    #[arg(long, env = "ZIMTONITE_BIND_ADDR", value_name = "ADDR")]
    pub bind: Option<SocketAddr>,

    /// Precomputed Argon2 PHC hash for the admin password.
    #[arg(long, env = "ZIMTONITE_ADMIN_PASSWORD_HASH", value_name = "HASH")]
    pub admin_password_hash: Option<String>,

    /// Plaintext admin password override (intended for env/first-boot; never logged).
    #[arg(
        long,
        env = "ZIMTONITE_ADMIN_PASSWORD",
        hide_env_values = true,
        value_name = "PASSWORD"
    )]
    pub admin_password: Option<String>,
}

/// Arguments for `zimtonite index <book>`.
#[derive(Debug, Clone, Args)]
pub struct IndexArgs {
    /// Target book slug or ZIM filename inside `zims_dir`.
    pub book: String,

    /// Optional embedding provider ID (omit for keyword-only or book's configured provider).
    #[arg(long, value_name = "ID")]
    pub provider: Option<String>,

    /// Force a full reindex even if an active index already exists.
    #[arg(long, default_value_t = false)]
    pub reindex: bool,

    /// Confirm estimated cloud embedding cost non-interactively before Stage 3.
    #[arg(long, default_value_t = false)]
    pub confirm_cost: bool,

    /// Optional hard USD spend cap that pauses the job if exceeded.
    #[arg(long, value_name = "USD")]
    pub max_cost_usd: Option<f64>,

    /// Optional batch indexing embedding URLs (comma-separated or repeated),
    /// overriding the provider's online URL for Stage 3 indexing only.
    #[arg(long = "batch-url", value_delimiter = ',', value_name = "URL")]
    pub batch_urls: Vec<String>,

    /// Indexing scope (`full`, `keyword`, or `semantic`).
    #[arg(long, default_value = "full", value_name = "MODE")]
    pub mode: JobMode,

    /// Worker thread count for parallel ZIM chunk extraction in Stage 2 / streaming Stage 3.
    #[arg(long, env = "ZIMTONITE_INDEX_THREADS", value_name = "N")]
    pub threads: Option<usize>,

    /// Interval in seconds between probes when batch embedding endpoints are offline.
    #[arg(long, env = "ZIMTONITE_EMBED_BATCH_PROBE_SECS", value_name = "SECS")]
    pub batch_probe_secs: Option<u64>,

    /// Maximum concurrent in-flight Stage 3 embedding requests per healthy endpoint (1-16).
    #[arg(long, env = "ZIMTONITE_EMBED_CONCURRENCY", value_name = "N")]
    pub concurrency: Option<usize>,

    /// Maximum chunks per Stage 3 embedding batch request (1-1024).
    #[arg(long, env = "ZIMTONITE_EMBED_MAX_BATCH_SIZE", value_name = "N")]
    pub max_batch_size: Option<usize>,

    /// Maximum estimated tokens per Stage 3 embedding batch request (512-131072).
    #[arg(long, env = "ZIMTONITE_EMBED_MAX_BATCH_TOKENS", value_name = "N")]
    pub max_batch_tokens: Option<usize>,

    /// Optional bearer API key override for Stage 3 batch embedding endpoints.
    ///
    /// A key given here shows up in process listings and `docker inspect`;
    /// prefer `--batch-api-key-file`.
    #[arg(
        long = "batch-api-key",
        env = "ZIMTONITE_EMBED_BATCH_API_KEY",
        hide_env_values = true,
        value_name = "KEY",
        conflicts_with = "batch_api_key_file"
    )]
    pub batch_api_key: Option<String>,

    /// File holding the bearer API key for Stage 3 batch embedding endpoints
    /// (e.g. a mounted Docker or Kubernetes secret). Surrounding whitespace is ignored.
    #[arg(
        long = "batch-api-key-file",
        env = "ZIMTONITE_EMBED_BATCH_API_KEY_FILE",
        value_name = "PATH"
    )]
    pub batch_api_key_file: Option<PathBuf>,

    /// Optional model ID override for Stage 3 batch embedding endpoints (e.g. 'google/embeddinggemma-2').
    #[arg(
        long = "batch-model",
        env = "ZIMTONITE_EMBED_BATCH_MODEL",
        value_name = "MODEL"
    )]
    pub batch_model: Option<String>,

    /// Embed offline on an external GPU (e.g. Google Colab) instead of over HTTP.
    ///
    /// Stage 3 exports prompt shards to `spool/<job_id>.colab/` and pauses until
    /// `contrib/colab/zt_colab.py` returns vector shards; rerun the same command
    /// to ingest them and activate the index. Works with `--mode full` (keyword
    /// index plus shards) and `--mode semantic` (shards only, no keyword index).
    #[arg(long, default_value_t = false)]
    pub external_embed: bool,

    /// Chunks per exported shard for `--external-embed`.
    #[arg(long, value_name = "N")]
    pub external_shard_chunks: Option<usize>,
}

/// Arguments for `zimtonite eval`.
#[derive(Debug, Clone, Args)]
pub struct EvalArgs {
    /// Path to the benchmark question JSON/JSONL file.
    #[arg(long, value_name = "PATH")]
    pub questions: Option<PathBuf>,

    /// Restrict evaluation to a specific book slug.
    #[arg(long, value_name = "SLUG")]
    pub book: Option<String>,

    /// Retrieval mode to evaluate (`hybrid`, `semantic`, or `keyword`).
    #[arg(long, default_value = "hybrid")]
    pub mode: SearchMode,

    /// Maximum cutoff rank `k` to evaluate.
    #[arg(long, default_value_t = 20)]
    pub k: usize,

    /// Optional path to write the JSON evaluation report.
    #[arg(long, value_name = "PATH")]
    pub output: Option<PathBuf>,
}

/// Arguments for `zimtonite export <book>`.
#[derive(Debug, Clone, Args)]
pub struct ExportArgs {
    /// Target book slug or ZIM filename inside `zims_dir`.
    pub book: String,

    /// Destination `.tar.zst` bundle path.
    #[arg(long, short = 'o', value_name = "PATH")]
    pub output: PathBuf,

    /// Subset of index artifacts to export (`all`, `keyword`, or `semantic`).
    #[arg(long, default_value = "all", value_name = "PARTS")]
    pub parts: BundleParts,
}

/// Arguments for `zimtonite import <bundle>`.
#[derive(Debug, Clone, Args)]
pub struct ImportArgs {
    /// Source `.tar.zst` bundle file path.
    pub bundle: PathBuf,

    /// Optional target book slug or filename (auto-matched by ZIM UUID when omitted).
    #[arg(long, value_name = "BOOK")]
    pub book: Option<String>,
}

/// Optional TOML configuration file structure.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct FileConfig {
    bind_addr: Option<SocketAddr>,
    data_dir: Option<PathBuf>,
    zims_dir: Option<PathBuf>,
    indexes_dir: Option<PathBuf>,
    spool_dir: Option<PathBuf>,
    db_path: Option<PathBuf>,
    admin_password_hash: Option<String>,
}

/// Resolved startup configuration shared across server, job runner, and CLI commands.
///
/// Custom `Debug` redacts `admin_password_hash` and `admin_password` so secrets
/// are never emitted into logs.
#[derive(Clone, PartialEq, Eq)]
pub struct Config {
    /// HTTP listen address.
    pub bind_addr: SocketAddr,
    /// Root runtime data directory (defaults to `.`).
    pub data_dir: PathBuf,
    /// Directory containing `.zim` archive files (`<data_dir>/zims` by default).
    pub zims_dir: PathBuf,
    /// Directory containing per-book Tantivy/usearch indexes (`<data_dir>/indexes` by default).
    pub indexes_dir: PathBuf,
    /// Temporary chunk spool directory used during active builds (`<data_dir>/spool` by default).
    pub spool_dir: PathBuf,
    /// Path to the SQLite database file (`<data_dir>/zimtonite.db` by default).
    pub db_path: PathBuf,
    /// Path to the TOML config file if one was provided.
    pub config_path: Option<PathBuf>,
    /// Optional Argon2 PHC password hash for the admin account.
    pub admin_password_hash: Option<String>,
    /// Optional plaintext admin password override from `ZIMTONITE_ADMIN_PASSWORD`.
    pub admin_password: Option<String>,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("bind_addr", &self.bind_addr)
            .field("data_dir", &self.data_dir)
            .field("zims_dir", &self.zims_dir)
            .field("indexes_dir", &self.indexes_dir)
            .field("spool_dir", &self.spool_dir)
            .field("db_path", &self.db_path)
            .field("config_path", &self.config_path)
            .field(
                "admin_password_hash",
                &self.admin_password_hash.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "admin_password",
                &self.admin_password.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

impl Config {
    /// Loads `.env` (if present), parses CLI arguments and environment overrides,
    /// and merges any TOML config file.
    pub fn from_cli() -> Result<(Self, Command)> {
        load_dotenv_if_present()?;
        let cli = Cli::parse();
        let config = Self::from_parsed_cli(&cli)?;
        Ok((config, cli.command))
    }

    /// Resolves a [`Config`] from an already-parsed [`Cli`] struct.
    pub fn from_parsed_cli(cli: &Cli) -> Result<Self> {
        let file_cfg = match &cli.config {
            Some(path) => read_toml_config(path)?,
            None => FileConfig::default(),
        };

        let data_dir = cli
            .data_dir
            .clone()
            .or(file_cfg.data_dir)
            .unwrap_or_else(|| PathBuf::from("."));

        let default_bind: SocketAddr = DEFAULT_BIND_ADDR
            .parse()
            .map_err(|err| ZimtoniteError::Config(format!("invalid default bind addr: {err}")))?;

        let (cli_bind, cli_hash, cli_pass) = match &cli.command {
            Command::Serve(args) => (
                args.bind,
                args.admin_password_hash.clone(),
                args.admin_password.clone(),
            ),
            Command::Index(_)
            | Command::Eval(_)
            | Command::Mcp
            | Command::Export(_)
            | Command::Import(_) => (
                env_socket_addr("ZIMTONITE_BIND_ADDR")?,
                non_empty_env("ZIMTONITE_ADMIN_PASSWORD_HASH"),
                non_empty_env("ZIMTONITE_ADMIN_PASSWORD"),
            ),
        };

        let bind_addr = cli_bind.or(file_cfg.bind_addr).unwrap_or(default_bind);
        let zims_dir = file_cfg.zims_dir.unwrap_or_else(|| data_dir.join("zims"));
        let indexes_dir = file_cfg
            .indexes_dir
            .unwrap_or_else(|| data_dir.join("indexes"));
        let spool_dir = file_cfg.spool_dir.unwrap_or_else(|| data_dir.join("spool"));
        let db_path = file_cfg
            .db_path
            .unwrap_or_else(|| data_dir.join("zimtonite.db"));

        let admin_password_hash = cli_hash.filter(|s| !s.trim().is_empty()).or_else(|| {
            file_cfg
                .admin_password_hash
                .filter(|s| !s.trim().is_empty())
        });

        let admin_password = cli_pass.filter(|s| !s.is_empty());

        Ok(Self {
            bind_addr,
            data_dir,
            zims_dir,
            indexes_dir,
            spool_dir,
            db_path,
            config_path: cli.config.clone(),
            admin_password_hash,
            admin_password,
        })
    }

    /// Creates a [`Config`] rooted at `data_dir` with standard layout defaults.
    pub fn with_data_dir(data_dir: impl Into<PathBuf>) -> Result<Self> {
        let data_dir = data_dir.into();
        let bind_addr: SocketAddr = DEFAULT_BIND_ADDR
            .parse()
            .map_err(|err| ZimtoniteError::Config(format!("invalid default bind addr: {err}")))?;

        Ok(Self {
            bind_addr,
            zims_dir: data_dir.join("zims"),
            indexes_dir: data_dir.join("indexes"),
            spool_dir: data_dir.join("spool"),
            db_path: data_dir.join("zimtonite.db"),
            data_dir,
            config_path: None,
            admin_password_hash: None,
            admin_password: None,
        })
    }

    /// Ensures the runtime data directories exist on disk.
    pub fn ensure_dirs(&self) -> Result<()> {
        std::fs::create_dir_all(&self.data_dir)?;
        std::fs::create_dir_all(&self.zims_dir)?;
        std::fs::create_dir_all(&self.indexes_dir)?;
        std::fs::create_dir_all(&self.spool_dir)?;
        if let Some(parent) = self.db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        Ok(())
    }
}

fn load_dotenv_if_present() -> Result<()> {
    match dotenvy::dotenv() {
        Ok(_) => Ok(()),
        Err(err) if err.not_found() => Ok(()),
        Err(err) => Err(ZimtoniteError::Config(format!(
            "failed to load .env file: {err}"
        ))),
    }
}

fn read_toml_config(path: &Path) -> Result<FileConfig> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        ZimtoniteError::Config(format!(
            "failed to read config file {}: {err}",
            path.display()
        ))
    })?;
    let parsed: FileConfig = toml::from_str(&raw)?;
    Ok(parsed)
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn env_socket_addr(name: &str) -> Result<Option<SocketAddr>> {
    match non_empty_env(name) {
        Some(raw) => raw.parse::<SocketAddr>().map(Some).map_err(|err| {
            ZimtoniteError::Config(format!("invalid {name} socket address '{raw}': {err}"))
        }),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::io::Write;

    #[test]
    fn resolves_default_paths_under_data_dir() {
        let cli = Cli::try_parse_from(["zimtonite", "serve"]).expect("cli parses");
        let cfg = Config::from_parsed_cli(&cli).expect("config builds");
        assert_eq!(cfg.data_dir, PathBuf::from("."));
        assert_eq!(cfg.zims_dir, PathBuf::from("./zims"));
        assert_eq!(cfg.indexes_dir, PathBuf::from("./indexes"));
        assert_eq!(cfg.spool_dir, PathBuf::from("./spool"));
        assert_eq!(cfg.db_path, PathBuf::from("./zimtonite.db"));
        assert_eq!(
            cfg.bind_addr,
            DEFAULT_BIND_ADDR.parse::<SocketAddr>().expect("valid addr")
        );
    }

    #[test]
    fn cli_overrides_toml_and_debug_redacts_secrets() {
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        writeln!(
            tmp,
            r#"
bind_addr = "0.0.0.0:9090"
data_dir = "/tmp/zimdata"
admin_password_hash = "$argon2id$v=19$m=19456,t=2,p=1$abc$xyz"
"#
        )
        .expect("write toml");

        let cli = Cli::try_parse_from([
            "zimtonite",
            "--config",
            tmp.path().to_str().expect("utf8 path"),
            "serve",
            "--bind",
            "127.0.0.1:7777",
            "--admin-password",
            "super-secret-pass",
        ])
        .expect("cli parses");

        let cfg = Config::from_parsed_cli(&cli).expect("config loads");
        assert_eq!(
            cfg.bind_addr,
            "127.0.0.1:7777".parse::<SocketAddr>().expect("valid addr")
        );
        assert_eq!(cfg.data_dir, PathBuf::from("/tmp/zimdata"));
        assert!(cfg.admin_password_hash.is_some());
        assert_eq!(cfg.admin_password.as_deref(), Some("super-secret-pass"));

        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-pass"));
        assert!(!dbg.contains("$argon2id$"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn parses_mcp_stdio_subcommand() {
        let cli = Cli::try_parse_from(["zimtonite", "--data-dir", "/tmp/z", "mcp"])
            .expect("mcp cli parses");
        assert!(matches!(cli.command, Command::Mcp));
        let cfg = Config::from_parsed_cli(&cli).expect("config builds");
        assert_eq!(cfg.data_dir, PathBuf::from("/tmp/z"));
    }

    #[test]
    fn parses_index_batch_urls_and_probe_secs() {
        let cli = Cli::try_parse_from([
            "zimtonite",
            "index",
            "wiki_en",
            "--batch-url",
            "http://gpu1:11435/v1,http://gpu2:11435/v1",
            "--batch-url",
            "http://gpu3:11435/v1",
            "--batch-probe-secs",
            "120",
            "--concurrency",
            "4",
            "--max-batch-size",
            "256",
            "--max-batch-tokens",
            "32768",
            "--batch-api-key",
            "secret-batch-key",
            "--batch-model",
            "google/embeddinggemma-2",
        ])
        .expect("index cli parses");
        match cli.command {
            Command::Index(args) => {
                assert_eq!(args.book, "wiki_en");
                assert_eq!(
                    args.batch_urls,
                    vec![
                        "http://gpu1:11435/v1",
                        "http://gpu2:11435/v1",
                        "http://gpu3:11435/v1",
                    ]
                );
                assert_eq!(args.batch_probe_secs, Some(120));
                assert_eq!(args.concurrency, Some(4));
                assert_eq!(args.max_batch_size, Some(256));
                assert_eq!(args.max_batch_tokens, Some(32768));
                assert_eq!(args.batch_api_key.as_deref(), Some("secret-batch-key"));
                assert_eq!(args.batch_model.as_deref(), Some("google/embeddinggemma-2"));
                assert!(!args.external_embed);
            }
            other => panic!("expected index subcommand, got {other:?}"),
        }
    }

    #[test]
    fn parses_index_external_embed_flags() {
        let cli = Cli::try_parse_from([
            "zimtonite",
            "index",
            "wiki_en",
            "--external-embed",
            "--external-shard-chunks",
            "50000",
        ])
        .expect("index cli parses");
        match cli.command {
            Command::Index(args) => {
                assert!(args.external_embed);
                assert_eq!(args.external_shard_chunks, Some(50_000));
            }
            other => panic!("expected index subcommand, got {other:?}"),
        }
    }

    #[test]
    fn parses_export_and_import_subcommands() {
        let exp = Cli::try_parse_from([
            "zimtonite",
            "export",
            "wiki_en",
            "--output",
            "/tmp/wiki.tar.zst",
            "--parts",
            "keyword",
        ])
        .expect("export parses");
        match exp.command {
            Command::Export(args) => {
                assert_eq!(args.book, "wiki_en");
                assert_eq!(args.output, PathBuf::from("/tmp/wiki.tar.zst"));
                assert_eq!(args.parts, BundleParts::Keyword);
            }
            other => panic!("expected export, got {other:?}"),
        }

        let imp = Cli::try_parse_from(["zimtonite", "import", "/tmp/wiki.tar.zst"])
            .expect("import parses");
        match imp.command {
            Command::Import(args) => {
                assert_eq!(args.bundle, PathBuf::from("/tmp/wiki.tar.zst"));
                assert!(args.book.is_none());
            }
            other => panic!("expected import, got {other:?}"),
        }
    }
}
