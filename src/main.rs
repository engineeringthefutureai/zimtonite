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
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}
