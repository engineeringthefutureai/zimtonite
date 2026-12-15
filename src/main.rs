//! Zimtonite CLI binary entry point.

use std::process::ExitCode;

use tracing_subscriber::EnvFilter;
use zimtonite::{eval, index, mcp, web, Command, Config, Result};

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();

    if let Err(err) = run().await {
        tracing::error!(error = %err, "zimtonite failed");
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

async fn run() -> Result<()> {
    let (config, command) = Config::from_cli()?;
    tracing::info!(?config, "loaded zimtonite configuration");

    match command {
        Command::Serve(_args) => web::serve(config).await,
        Command::Index(args) => {
            let job = index::run_index_job(&config, &args).await?;
            tracing::info!(job_id = %job.id, status = %job.status, "indexing job finished");
            Ok(())
        }
        Command::Eval(args) => {
            let report = eval::run_eval(&config, &args).await?;
            let json = serde_json::to_string_pretty(&report)?;
            println!("{json}");
            Ok(())
        }
        Command::Mcp => mcp::serve_stdio(config).await,
        Command::Export(args) => {
            let meta = index::run_export_bundle(&config, &args).await?;
            println!("{}", serde_json::to_string_pretty(&meta)?);
            Ok(())
        }
        Command::Import(args) => {
            let report = index::run_import_bundle(&config, &args).await?;
            tracing::info!(
                book = %report.book_slug,
                status = %report.resulting_status,
                tantivy = report.imported_tantivy,
                vectors = report.imported_vectors,
                "imported index bundle"
            );
            Ok(())
        }
    }
}

fn init_tracing() {
    let base = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string());
    let spec = if base.contains("tantivy") {
        base
    } else {
        format!("{base},tantivy=warn")
    };
    let filter = EnvFilter::try_new(spec).unwrap_or_else(|_| EnvFilter::new("info,tantivy=warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}
