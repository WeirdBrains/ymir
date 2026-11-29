//! What `ymird` does around [`Daemon`] for self-updates, kept here so tests that play the
//! service manager run the same steps: before the start (drop releases an installed binary made
//! obsolete, count a package trial), after it (commit an update on trial: it serves), and the
//! wait for an exit (a signal, a `shutdown` request, or an update's restart, which drains
//! first).

use std::future::Future;
use std::path::Path;
use std::time::Duration;

use semver::Version;

use crate::autoupdate::UpdateSection;
use crate::{Daemon, Paths};

/// Before [`Daemon::start_with`]: an installed binary (not one from `updates/releases/`) drops
/// staged and good releases that are not newer than it, and a package update on trial counts
/// this start. Returns the package trial to roll back when it has failed `max_boots` starts.
pub fn before_start(paths: &Paths, running: &Version, exe: &Path, max_boots: u32) -> Option<crate::taur::Trial> {
    if !exe.starts_with(crate::update::dir(paths).join("releases")) {
        crate::update::reconcile_installed(paths, running);
    }
    match crate::taur::trial_boot(paths, max_boots) {
        crate::taur::TrialBoot::RollBack(t) => Some(t),
        _ => None,
    }
}

/// Once the daemon serves: a bundle release on trial becomes the good one, and a package on
/// trial is committed.
pub fn after_start(paths: &Paths) {
    crate::update::commit_if_on_trial(paths);
    if let Some(t) = crate::taur::read_trial(paths) {
        crate::taur::clear_trial(paths);
        crate::autoupdate::record(paths, &format!("package {} committed after a healthy start (was {})", t.target, t.previous));
        tracing::info!(package = %t.target, "package update committed after a healthy start");
    }
}

/// How [`serve_until_exit`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// Stopped (a signal, or a `shutdown` request): exit 0.
    Stop,
    /// Drained for an update (or `ymirctl server restart`): exit with
    /// [`crate::autoupdate::RESTART_EXIT_CODE`] so the service manager starts it again.
    Restart,
}

/// Runs the background self-update when `[update] auto` is on, then waits for `stop`, a
/// `shutdown` control request or a restart; a restart drains first (at most `[update] grace`).
/// Shuts the daemon down either way.
pub async fn serve_until_exit(mut daemon: Daemon, update: &UpdateSection, stop: impl Future<Output = ()>) -> Exit {
    let ctl = daemon.update_control();
    let schedule = update.auto.then(|| tokio::spawn(crate::autoupdate::run(ctl.clone())));
    let restart = tokio::select! {
        _ = stop => false,
        _ = daemon.exit_requested() => false,
        _ = ctl.restart_requested() => true,
    };
    if let Some(s) = schedule {
        s.abort();
    }
    if restart {
        if !ctl.scheduled() {
            // Let the answer to `ymirctl update now` (or `server restart`) reach the operator first.
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        let grace = update.grace().unwrap_or(Duration::from_secs(120));
        daemon.drain_for_update(grace, ctl.scheduled(), Duration::from_secs(3600)).await;
    }
    daemon.shutdown().await;
    if restart { Exit::Restart } else { Exit::Stop }
}
