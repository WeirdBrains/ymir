//! `ymirctl server status|start|stop|restart|enable|disable`: the installed ymird service,
//! whichever kind is in use (a systemd user or system unit, a launchd agent or daemon, the
//! Windows logon task or service, an rc.d script). `restart` drains a running ymird first, the
//! same way an update's restart does.

use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use clap::Subcommand;
use ymir_core::Paths;
use ymir_core::control::{self, ControlRequest, StatusReport};
use ymir_core::service::{self, Scope, Target};

#[derive(clap::Args, Debug, Default, Clone)]
pub struct ServerArgs {
    /// The machine's service (a systemd system unit, a launchd daemon, the Windows service).
    /// Default: whichever is installed, the user one first.
    #[arg(long, conflicts_with = "user")]
    pub system: bool,
    /// This user's service (a systemd user unit, a launchd agent, the Windows logon task).
    #[arg(long)]
    pub user: bool,
    /// Print what would happen; change nothing.
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Subcommand, Debug)]
pub enum ServerCmd {
    /// The service's state (installed, enabled at boot or login, running), and the running
    /// ymird's version, uptime and roles when it answers.
    Status {
        #[command(flatten)]
        args: ServerArgs,
    },
    /// Start the service.
    Start {
        #[command(flatten)]
        args: ServerArgs,
    },
    /// Stop it cleanly (engines too). It starts again at the next boot or login if enabled.
    Stop {
        #[command(flatten)]
        args: ServerArgs,
    },
    /// Drain (requests under way finish, at most `[update] grace`), then restart: the service
    /// manager starts ymird again. When ymird isn't answering, the service manager restarts it.
    Restart {
        #[command(flatten)]
        args: ServerArgs,
        /// Have the service manager restart it right away, without draining.
        #[arg(long)]
        no_drain: bool,
        /// How long to wait for ymird to answer again, in seconds.
        #[arg(long, default_value_t = 300)]
        wait_secs: u64,
    },
    /// Start the service at boot (system) or login (user) from now on.
    Enable {
        #[command(flatten)]
        args: ServerArgs,
    },
    /// Stop starting it at boot or login (a running ymird keeps running; on macOS it is
    /// unloaded too).
    Disable {
        #[command(flatten)]
        args: ServerArgs,
    },
}

impl ServerCmd {
    fn args(&self) -> &ServerArgs {
        match self {
            Self::Status { args }
            | Self::Start { args }
            | Self::Stop { args }
            | Self::Restart { args, .. }
            | Self::Enable { args }
            | Self::Disable { args } => args,
        }
    }
}

/// `3d 4h`, `2h 5m`, `7m 3s`, `12s`.
pub fn uptime(secs: u64) -> String {
    let (d, h, m, s) = (secs / 86_400, secs / 3600 % 24, secs / 60 % 60, secs % 60);
    match (d, h, m) {
        (0, 0, 0) => format!("{s}s"),
        (0, 0, _) => format!("{m}m {s}s"),
        (0, _, _) => format!("{h}h {m}m"),
        _ => format!("{d}d {h}h"),
    }
}

/// One line for a running ymird: version, uptime, roles, node and pid.
pub fn daemon_line(s: &StatusReport, now_unix: u64) -> String {
    let up = s.started.map(|t| format!(", up {}", uptime(now_unix.saturating_sub(t)))).unwrap_or_default();
    let roles = if s.roles.is_empty() { "none".to_string() } else { s.roles.join(", ") };
    format!("ymird: running {}{up}; roles {roles}; node {} (pid {})", s.version, s.node, s.pid)
}

fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or_default()
}

async fn daemon_status(paths: &Paths) -> Option<StatusReport> {
    control::request(&paths.socket(), &ControlRequest::Status).await.ok()?.status
}

/// The scope to act on: `--system`/`--user`, else whichever service is installed (the user one
/// first), else the user one.
fn scope_of(args: &ServerArgs, explicit_home: Option<&Path>, paths: &Paths) -> Scope {
    if args.system {
        return Scope::System;
    }
    if args.user {
        return Scope::User;
    }
    let system_home = explicit_home.map(Path::to_path_buf).unwrap_or_else(|| service::system_home(service::Os::current()));
    service::installed_scope(&super::service_path(&paths.home), &system_home).unwrap_or(Scope::User)
}

pub async fn run(explicit_home: Option<&Path>, paths: Paths, out: &mut dyn Write, cmd: ServerCmd) -> Result<()> {
    let args = cmd.args().clone();
    let scope = scope_of(&args, explicit_home, &paths);
    let paths = super::service_paths(explicit_home, paths, scope);
    let t = Target::current(scope, None, &super::service_path(&paths.home))?;
    let kind = match scope {
        Scope::User => "user service",
        Scope::System => "system service",
    };
    let say = |out: &mut dyn Write, lines: Vec<String>| -> Result<()> {
        for l in lines {
            writeln!(out, "{l}")?;
        }
        Ok(())
    };
    match cmd {
        ServerCmd::Status { .. } => {
            writeln!(out, "{kind}")?;
            say(out, service::status(&t))?;
            match daemon_status(&paths).await {
                Some(s) => writeln!(out, "{}", daemon_line(&s, now_unix()))?,
                None => writeln!(out, "ymird: not answering on {}", paths.socket().display())?,
            }
        }
        ServerCmd::Start { .. } => {
            if !args.dry_run
                && let Some(s) = daemon_status(&paths).await
            {
                writeln!(out, "already running ({})", daemon_line(&s, now_unix()))?;
                return Ok(());
            }
            say(out, service::execute(&service::start_plan(&t), args.dry_run)?)?;
        }
        ServerCmd::Stop { .. } => {
            let mut log = Vec::new();
            if t.os == service::Os::Windows && scope == Scope::User {
                // A logon task can only be ended hard: ask ymird to stop cleanly first.
                if args.dry_run {
                    log.push("would ask ymird to stop over its control pipe".into());
                } else if super::stop_over_control(&paths).await {
                    log.push("ymird stopped".into());
                }
            }
            log.extend(service::execute(&service::stop_plan(&t), args.dry_run)?);
            say(out, log)?;
        }
        ServerCmd::Restart { no_drain, wait_secs, .. } => {
            let before = if args.dry_run { None } else { daemon_status(&paths).await };
            match before {
                Some(b) if !no_drain => {
                    let r = control::request(&paths.socket(), &ControlRequest::Restart).await?;
                    if !r.ok {
                        bail!("{}", r.message.unwrap_or_default());
                    }
                    writeln!(out, "{}", r.message.unwrap_or_default())?;
                    out.flush()?;
                    let after = wait_for_new(&paths, b.pid, b.started, Duration::from_secs(wait_secs)).await?;
                    writeln!(out, "{}", daemon_line(&after, now_unix()))?;
                }
                _ => {
                    if args.dry_run && !no_drain {
                        writeln!(out, "would ask a running ymird to drain and restart; when it isn't answering:")?;
                    }
                    say(out, service::execute(&service::restart_plan(&t), args.dry_run)?)?;
                }
            }
        }
        ServerCmd::Enable { .. } => say(out, service::execute(&service::enable_plan(&t), args.dry_run)?)?,
        ServerCmd::Disable { .. } => say(out, service::execute(&service::disable_plan(&t), args.dry_run)?)?,
    }
    Ok(())
}

/// Waits until a ymird other than the one (`pid`, `started`) answers.
pub async fn wait_for_new(paths: &Paths, pid: u32, started: Option<u64>, wait: Duration) -> Result<StatusReport> {
    let deadline = Instant::now() + wait;
    loop {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let Some(s) = daemon_status(paths).await
            && (s.pid != pid || s.started != started)
        {
            return Ok(s);
        }
        if Instant::now() > deadline {
            bail!("ymird did not answer again within {}s (see `ymirctl server status` and the service's log)", wait.as_secs());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uptimes() {
        assert_eq!(uptime(12), "12s");
        assert_eq!(uptime(7 * 60 + 3), "7m 3s");
        assert_eq!(uptime(2 * 3600 + 5 * 60 + 9), "2h 5m");
        assert_eq!(uptime(3 * 86_400 + 4 * 3600 + 1), "3d 4h");
    }
}
