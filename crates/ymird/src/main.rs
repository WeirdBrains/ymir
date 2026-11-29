//! `ymird`: one daemon for any mix of the model, inference and app roles.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use ymir_core::config::Roles;
use ymir_core::{Daemon, NodeConfig, Paths};

#[cfg(windows)]
mod winservice;

#[derive(Parser, Debug, Clone)]
#[command(version, about = "Ymir node daemon: the model, inference and app roles that node.toml turns on")]
struct Args {
    /// Config and state directory (default ~/.config/ymir).
    #[arg(long, env = "YMIR_HOME")]
    home: Option<PathBuf>,
    /// Config file (default `<home>/node.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Override `[roles]`, such as `model,inference,app` or `app`.
    #[arg(long)]
    roles: Option<String>,
    /// Append the log here instead of writing it to stderr (services without a journal).
    #[arg(long)]
    log_file: Option<PathBuf>,
    /// Run under the Windows service control manager (how the `ymird` service starts it).
    #[cfg(windows)]
    #[arg(long, hide = true)]
    windows_service: bool,
}

fn init_logging(log_file: Option<&std::path::Path>) -> Result<()> {
    let filter = || tracing_subscriber::EnvFilter::try_from_env("YMIR_LOG").unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    match log_file {
        Some(path) => {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            }
            let file = std::fs::OpenOptions::new().create(true).append(true).open(path).with_context(|| format!("opening {}", path.display()))?;
            tracing_subscriber::fmt().with_env_filter(filter()).with_ansi(false).with_writer(std::sync::Mutex::new(file)).init();
        }
        // No colour codes when stderr is a file (launchd's StandardErrorPath, a redirect).
        None => tracing_subscriber::fmt()
            .with_env_filter(filter())
            .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
            .with_writer(std::io::stderr)
            .init(),
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    init_logging(args.log_file.as_deref())?;
    #[cfg(windows)]
    if args.windows_service {
        return winservice::run(args);
    }
    let rt = tokio::runtime::Runtime::new()?;
    let restart = rt.block_on(async {
        let (daemon, _paths, update) = start(&args).await?;
        anyhow::Ok(ymir_core::lifecycle::serve_until_exit(daemon, &update, wait_for_signal()).await == ymir_core::lifecycle::Exit::Restart)
    })?;
    if restart {
        // The service manager starts ymird again (through `ymirctl update boot` for a bundle,
        // which runs the staged release on trial; directly for a package).
        tracing::info!("exiting for the update");
        std::process::exit(ymir_core::autoupdate::RESTART_EXIT_CODE);
    }
    Ok(())
}

/// Loads the config and starts the roles; an update on trial passes its health check once they serve.
async fn start(args: &Args) -> Result<(Daemon, Paths, ymir_core::autoupdate::UpdateSection)> {
    let paths = args.home.clone().map(Paths::new).unwrap_or_else(Paths::from_env);
    let config = args.config.clone().unwrap_or_else(|| paths.config());
    let mut cfg =
        NodeConfig::load(&config).with_context(|| format!("no usable config; run `ymirctl setup` first (looked at {})", config.display()))?;
    if let Some(r) = &args.roles {
        cfg.roles = Roles::parse(r)?;
    }
    let update = cfg.update.clone();
    let running = semver::Version::parse(env!("CARGO_PKG_VERSION"))?;
    let exe = std::env::current_exe().unwrap_or_default();
    // Drop releases an installed binary made obsolete; a package update on trial that failed
    // two starts is rolled back.
    if let Some(t) = ymir_core::lifecycle::before_start(&paths, &running, &exe, 2) {
        taur_rollback(&paths, &t).await;
    }
    // A release on trial that never comes up exits, so the next start can roll it back.
    let serving = Arc::new(std::sync::atomic::AtomicBool::new(false));
    ymir_core::autoupdate::trial_watchdog(&paths, ymir_core::autoupdate::TRIAL_TIMEOUT, serving.clone());
    let daemon = Daemon::start_at(cfg, paths.clone(), config).await?;
    // Serving: an update on trial passes its health check (see `ymirctl update boot`).
    serving.store(true, std::sync::atomic::Ordering::SeqCst);
    ymir_core::lifecycle::after_start(&paths);
    Ok((daemon, paths, update))
}

/// Has the TAUR helper put back the package a failed trial replaced, then exits so the service
/// manager starts the old version.
async fn taur_rollback(paths: &Paths, t: &ymir_core::taur::Trial) {
    tracing::error!(package = %t.target, previous = %t.previous, "the package update did not serve after {} starts; rolling back", t.boots);
    ymir_core::taur::mark_bad(paths, &t.target);
    ymir_core::taur::clear_trial(paths);
    let dir = ymir_core::taur::helper_dir();
    match ymir_core::taur::request_helper(&dir, true, std::time::Duration::from_secs(30 * 60)).await {
        Ok(s) if s.ok => {
            ymir_core::autoupdate::record(
                paths,
                &format!("rolled back package {} to {}: it did not serve after {} starts", t.target, t.previous, t.boots),
            );
            tracing::info!("{}", s.result);
            std::process::exit(ymir_core::autoupdate::RESTART_EXIT_CODE);
        }
        Ok(s) => {
            ymir_core::autoupdate::record(paths, &format!("rolling back package {} failed: {}", t.target, s.result));
            tracing::error!("rolling back: {}", s.result);
        }
        Err(e) => {
            ymir_core::autoupdate::record(paths, &format!("rolling back package {} failed: {e:#}", t.target));
            tracing::error!("rolling back: {e:#}");
        }
    }
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(windows)]
    {
        // Ctrl+C or Ctrl+Break in a console, the console closing, logoff and shutdown.
        use tokio::signal::windows;
        let (mut brk, mut close, mut logoff, mut shutdown) = (
            windows::ctrl_break().expect("Ctrl+Break handler"),
            windows::ctrl_close().expect("console close handler"),
            windows::ctrl_logoff().expect("logoff handler"),
            windows::ctrl_shutdown().expect("shutdown handler"),
        );
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = brk.recv() => {}
            _ = close.recv() => {}
            _ = logoff.recv() => {}
            _ = shutdown.recv() => {}
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
