//! `ymirctl update check`, `update now`, `update pool`, `update setup-taur` and the TAUR helper
//! (`update taur-apply`).

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ymir_core::autoupdate::{self as au, Available, Outcome};
use ymir_core::control::{self, ControlRequest};
use ymir_core::models::Target;
use ymir_core::taur;
use ymir_core::update_net::{NodeUpdate, NowReply, Op, PinRoot, Reply};
use ymir_core::{NodeConfig, Paths};

use crate::Exit;

/// `update check`'s exit status when an update is available (0: up to date).
pub const UPDATE_AVAILABLE: i32 = 10;
/// `update pool`'s exit status when a node failed, rolled back or was unreachable.
pub const POOL_INCOMPLETE: i32 = 2;

fn http() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder().user_agent(concat!("ymirctl/", env!("CARGO_PKG_VERSION"))).connect_timeout(Duration::from_secs(30)).build()?)
}

async fn ask(paths: &Paths, node: Option<String>, op: Op) -> Result<Reply> {
    let r = control::request(&paths.socket(), &ControlRequest::Update { node, update: op }).await?;
    if !r.ok {
        bail!("{}", r.message.unwrap_or_default());
    }
    r.update.context("ymird sent no update answer (is it older than this ymirctl?)")
}

fn write_available(out: &mut dyn Write, a: &Available) -> Result<()> {
    let latest = a.latest.as_deref().unwrap_or("unknown");
    if a.available {
        writeln!(out, "update available: {} -> {latest} ({} source); run `ymirctl update now`", a.running, a.source)?;
    } else {
        writeln!(out, "up to date: running {}, the {} source's latest is {latest}", a.running, a.source)?;
    }
    if let Some(n) = &a.note {
        writeln!(out, "note: {n}")?;
    }
    Ok(())
}

/// `ymirctl update check`: the running version against the newest available. Stages and
/// installs nothing. Exit status 0: up to date; [`UPDATE_AVAILABLE`]: an update is available.
pub async fn check(paths: &Paths, out: &mut dyn Write, json: bool) -> Result<()> {
    let a = if control::reachable(&paths.socket()).await {
        match ask(paths, None, Op::Check).await? {
            Reply::Check(a) => a,
            Reply::Failed { message } => bail!("{message}"),
            other => bail!("unexpected answer: {other:?}"),
        }
    } else {
        let cfg = NodeConfig::load(&paths.config()).map(|c| c.update).unwrap_or_default();
        cfg.validate()?;
        let running = semver::Version::parse(env!("CARGO_PKG_VERSION"))?;
        let exe = std::env::current_exe().unwrap_or_default();
        au::check_available(paths, &cfg, &running, &exe, &http()?).await?
    };
    if json {
        writeln!(out, "{}", serde_json::to_string_pretty(&a)?)?;
    } else {
        write_available(out, &a)?;
    }
    if a.available {
        return Err(Exit(UPDATE_AVAILABLE).into());
    }
    Ok(())
}

/// `ymirctl update now`: take the update (stage the bundle, or have the TAUR helper install the
/// package), then have the running ymird drain and restart into it, unless `no_restart`.
pub async fn now(paths: &Paths, out: &mut dyn Write, no_restart: bool) -> Result<()> {
    if control::reachable(&paths.socket()).await {
        match ask(paths, None, Op::Now { pin: None, restart: !no_restart }).await? {
            Reply::Now(n) => writeln!(out, "{}", n.line)?,
            Reply::Failed { message } => bail!("{message}"),
            other => bail!("unexpected answer: {other:?}"),
        }
        return Ok(());
    }
    // No ymird running: take it here; it runs at the next start.
    let cfg = NodeConfig::load(&paths.config()).map(|c| c.update).unwrap_or_default();
    cfg.validate()?;
    let running = semver::Version::parse(env!("CARGO_PKG_VERSION"))?;
    let exe = std::env::current_exe().unwrap_or_default();
    let http = http()?;
    let o = match cfg.source()? {
        au::SourceKind::Bundle => au::check_once(paths, &cfg, &running, &exe, &http).await,
        au::SourceKind::Taur => au::taur_update(paths, &cfg, &running, &http).await,
    };
    au::record(paths, &au::describe(&o));
    match o? {
        Outcome::UpToDate { latest } => writeln!(out, "up to date: the latest is {latest}")?,
        Outcome::Skipped(why) => writeln!(out, "nothing taken: {why}")?,
        Outcome::Staged { update_id, version } => {
            writeln!(out, "staged {update_id} {version}; ymird is not running, so it runs on trial at the next start")?
        }
        Outcome::Installed { version } => writeln!(out, "installed {version}; ymird is not running, so it runs at the next start")?,
    }
    Ok(())
}

pub struct PoolOptions {
    pub pin: Option<String>,
    pub root: Option<PathBuf>,
    /// Only check every node (what `--dry-run` and `--check` do).
    pub check: bool,
    /// How long a node may take to come back on the new version.
    pub timeout: Duration,
    /// How often to look.
    pub poll: Duration,
}

/// How one node's update ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolResult {
    Updated,
    UpToDate,
    /// Took nothing, and why.
    Skipped(String),
    RolledBack(String),
    Failed(String),
    Unreachable(String),
    Checked(Available),
}

pub struct Row {
    pub node: String,
    pub before: String,
    pub after: String,
    pub result: PoolResult,
}

fn node_arg(t: &Target) -> Option<String> {
    if t.local { None } else { Some(t.peer.clone()) }
}

/// `ymirctl update pool`: every node of the pool at once, each with its own trial and rollback.
pub async fn pool(paths: &Paths, out: &mut dyn Write, o: PoolOptions) -> Result<()> {
    let pin = match (&o.pin, &o.root) {
        (Some(pin), Some(root)) => {
            Some(PinRoot { pin: pin.clone(), root: std::fs::read(root).with_context(|| format!("reading {}", root.display()))? })
        }
        (None, None) => None,
        _ => bail!("--pin and --root go together"),
    };
    let r =
        control::request(&paths.socket(), &ControlRequest::UpdateTargets).await.context("ymird is not running here (it asks the pool for you)")?;
    if !r.ok {
        bail!("{}", r.message.unwrap_or_default());
    }
    let targets = r.update_targets;
    writeln!(
        out,
        "{} {} node(s): {}",
        if o.check { "checking" } else { "updating" },
        targets.len(),
        targets.iter().map(|t| t.label.as_str()).collect::<Vec<_>>().join(", ")
    )?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let mut futs = futures::stream::FuturesUnordered::new();
    for t in &targets {
        let tx = tx.clone();
        let pin = pin.clone();
        let o = &o;
        futs.push(async move { if o.check { check_node(paths, t, pin.is_some()).await } else { update_node(paths, t, pin, o, &tx).await } });
    }
    drop(tx);
    let mut rows = Vec::new();
    loop {
        tokio::select! {
            Some(line) = rx.recv() => { writeln!(out, "{line}")?; out.flush()?; }
            next = futures::StreamExt::next(&mut futs) => match next {
                Some(row) => rows.push(row),
                None => break,
            },
        }
    }
    while let Ok(line) = rx.try_recv() {
        writeln!(out, "{line}")?;
    }
    rows.sort_by(|a, b| a.node.cmp(&b.node));
    write_table(out, &rows)?;
    let available = rows.iter().any(|r| matches!(&r.result, PoolResult::Checked(a) if a.available));
    let bad = rows.iter().any(|r| matches!(r.result, PoolResult::RolledBack(_) | PoolResult::Failed(_) | PoolResult::Unreachable(_)));
    if bad {
        return Err(Exit(POOL_INCOMPLETE).into());
    }
    if o.check && available {
        return Err(Exit(UPDATE_AVAILABLE).into());
    }
    Ok(())
}

fn write_table(out: &mut dyn Write, rows: &[Row]) -> Result<()> {
    let w = rows.iter().map(|r| r.node.len()).max().unwrap_or(4).max(4);
    let v = rows.iter().map(|r| r.before.len().max(r.after.len())).max().unwrap_or(6).max(6);
    writeln!(out)?;
    writeln!(out, "{:w$}  {:v$}  {:v$}  RESULT", "NODE", "BEFORE", "AFTER")?;
    for r in rows {
        let result = match &r.result {
            PoolResult::Updated => "updated".to_string(),
            PoolResult::UpToDate => "up to date".to_string(),
            PoolResult::Skipped(why) => format!("skipped: {why}"),
            PoolResult::RolledBack(why) => format!("rolled back: {why}"),
            PoolResult::Failed(why) => format!("failed: {why}"),
            PoolResult::Unreachable(why) => format!("unreachable: {why}"),
            PoolResult::Checked(a) => match (&a.note, a.available) {
                (_, true) => "update available".to_string(),
                (Some(n), false) => format!("no update: {n}"),
                (None, false) => "up to date".to_string(),
            },
        };
        writeln!(out, "{:w$}  {:v$}  {:v$}  {result}", r.node, r.before, r.after)?;
    }
    Ok(())
}

async fn status_of(paths: &Paths, t: &Target) -> Result<NodeUpdate> {
    match ask(paths, node_arg(t), Op::Status).await? {
        Reply::Status(n) => Ok(n),
        Reply::Failed { message } => bail!("{message}"),
        other => bail!("unexpected answer: {other:?}"),
    }
}

async fn check_node(paths: &Paths, t: &Target, pinning: bool) -> Row {
    let row = |before: String, after: String, result| Row { node: t.label.clone(), before, after, result };
    let st = match status_of(paths, t).await {
        Ok(s) => s,
        Err(e) => return row("?".into(), "?".into(), PoolResult::Unreachable(format!("{e:#}"))),
    };
    match ask(paths, node_arg(t), Op::Check).await {
        Ok(Reply::Check(mut a)) => {
            if pinning && !st.trusted && st.source == "bundle" {
                a.note = Some(format!("{}would pin the root first", a.note.map(|n| format!("{n}; ")).unwrap_or_default()));
            }
            let after = a.latest.clone().unwrap_or_else(|| "?".into());
            row(st.version, after, PoolResult::Checked(a))
        }
        Ok(Reply::Failed { message }) => row(st.version, "?".into(), PoolResult::Failed(message)),
        Ok(other) => row(st.version, "?".into(), PoolResult::Failed(format!("unexpected answer: {other:?}"))),
        Err(e) => row(st.version, "?".into(), PoolResult::Unreachable(format!("{e:#}"))),
    }
}

async fn update_node(paths: &Paths, t: &Target, pin: Option<PinRoot>, o: &PoolOptions, tx: &tokio::sync::mpsc::UnboundedSender<String>) -> Row {
    let name = t.label.clone();
    let say = |m: String| {
        let _ = tx.send(format!("[{name}] {m}"));
    };
    let row = |before: String, after: String, result| Row { node: t.label.clone(), before, after, result };
    let before = match status_of(paths, t).await {
        Ok(s) => s.version,
        Err(e) => {
            say(format!("unreachable: {e:#}"));
            return row("?".into(), "?".into(), PoolResult::Unreachable(format!("{e:#}")));
        }
    };
    let now: NowReply = match ask(paths, node_arg(t), Op::Now { pin, restart: true }).await {
        Ok(Reply::Now(n)) => n,
        Ok(Reply::Failed { message }) => {
            say(format!("failed: {message}"));
            return row(before.clone(), before, PoolResult::Failed(message));
        }
        Ok(other) => return row(before.clone(), before, PoolResult::Failed(format!("unexpected answer: {other:?}"))),
        Err(e) => {
            say(format!("unreachable: {e:#}"));
            return row(before.clone(), before, PoolResult::Unreachable(format!("{e:#}")));
        }
    };
    if now.pinned {
        say("pinned the update root".into());
    }
    say(now.line.clone());
    let Some(target) = now.target.clone() else {
        let r = if now.line.starts_with("up to date") {
            PoolResult::UpToDate
        } else {
            PoolResult::Skipped(now.line.trim_start_matches("skipped: ").to_string())
        };
        return row(before.clone(), before, r);
    };
    if !now.restarting {
        return row(before, target, PoolResult::Skipped(now.line));
    }
    let deadline = Instant::now() + o.timeout;
    let mut last_said = String::new();
    loop {
        tokio::time::sleep(o.poll).await;
        let (said, done) = match status_of(paths, t).await {
            Ok(n) if n.rolled_back.contains(&target) => {
                let why = format!("{target} did not serve on trial; {} runs again", n.version);
                (format!("rolled back: {why}"), Some(row(before.clone(), n.version.clone(), PoolResult::RolledBack(why))))
            }
            Ok(n) if (n.version == target || n.good.as_deref() == Some(target.as_str())) && !n.trial && !n.restarting => {
                (format!("healthy on {target}"), Some(row(before.clone(), target.clone(), PoolResult::Updated)))
            }
            Ok(n) if n.trial => (format!("on trial with {target}"), None),
            Ok(n) if n.restarting => ("draining".into(), None),
            Ok(n) => (format!("running {}", n.version), None),
            Err(_) => ("restarting (not answering yet)".into(), None),
        };
        if said != last_said {
            say(said.clone());
            last_said = said;
        }
        if let Some(r) = done {
            return r;
        }
        if Instant::now() >= deadline {
            let why =
                format!("not healthy on {target} within {}m (a trial that doesn't serve rolls itself back on the node)", o.timeout.as_secs() / 60);
            say(why.clone());
            return row(before, "?".into(), PoolResult::Failed(why));
        }
    }
}

// ---- the TAUR helper -------------------------------------------------------------------------

#[cfg(unix)]
fn is_root() -> bool {
    // SAFETY: geteuid has no preconditions.
    unsafe { libc::geteuid() == 0 }
}
#[cfg(not(unix))]
fn is_root() -> bool {
    false
}

fn run(cmd: &[&str]) -> Result<()> {
    let st = std::process::Command::new(cmd[0]).args(&cmd[1..]).status().with_context(|| format!("running {}", cmd[0]))?;
    if !st.success() {
        bail!("`{}` failed ({st})", cmd.join(" "));
    }
    Ok(())
}

/// `sudo ymirctl update setup-taur`: installs (or with `remove`, removes) the root-side helper
/// for the `taur` source.
pub fn setup_taur(out: &mut dyn Write, user: Option<String>, server: String, dry_run: bool, remove: bool) -> Result<()> {
    if !cfg!(target_os = "linux") {
        bail!("the TAUR source is for Arch Linux");
    }
    let unit_dir = PathBuf::from("/etc/systemd/system");
    if remove {
        if dry_run {
            writeln!(out, "would disable {}.path and remove its units, {} and {}", taur::UNIT, taur::CONFIG, taur::HELPER_DIR)?;
            return Ok(());
        }
        if !is_root() {
            bail!("run it as root: sudo ymirctl update setup-taur --remove");
        }
        let _ = run(&["systemctl", "disable", "--now", &format!("{}.path", taur::UNIT)]);
        for f in [unit_dir.join(format!("{}.path", taur::UNIT)), unit_dir.join(format!("{}.service", taur::UNIT)), PathBuf::from(taur::CONFIG)] {
            let _ = std::fs::remove_file(&f);
        }
        let _ = std::fs::remove_dir_all(taur::HELPER_DIR);
        let _ = run(&["systemctl", "daemon-reload"]);
        writeln!(out, "removed the TAUR helper; set [update] source = \"bundle\" (or leave self-update off) in node.toml")?;
        return Ok(());
    }
    let user = user.or_else(|| std::env::var("SUDO_USER").ok()).filter(|u| !u.is_empty()).context("--user: the account that runs ymird")?;
    let exe = std::fs::canonicalize(std::env::current_exe()?)?;
    let cfg = taur::HelperConfig { server, user: user.clone() };
    let plan = taur::setup_plan(&cfg, &exe)?;
    let owned = std::process::Command::new("pacman").arg("-Qo").arg(&exe).output().map(|o| o.status.success()).unwrap_or(false);
    if !owned {
        let msg = format!("{} is not installed by pacman; the TAUR source is for the ymir-bin and ymir-cuda-bin packages", exe.display());
        if !dry_run {
            bail!("{msg}");
        }
        writeln!(out, "note: {msg}")?;
    }
    if dry_run {
        for (p, text) in &plan.files {
            writeln!(out, "would write {}:\n{text}", p.display())?;
        }
        writeln!(out, "would create {} owned by {user}, then `systemctl enable --now {}.path`", taur::HELPER_DIR, taur::UNIT)?;
        return Ok(());
    }
    if !is_root() {
        bail!("run it as root: sudo ymirctl update setup-taur");
    }
    for (p, text) in &plan.files {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o644))?;
        }
        writeln!(out, "wrote {}", p.display())?;
    }
    std::fs::create_dir_all(taur::HELPER_DIR)?;
    run(&["chown", &format!("{user}:"), taur::HELPER_DIR])?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(taur::HELPER_DIR, std::fs::Permissions::from_mode(0o755))?;
    }
    run(&["systemctl", "daemon-reload"])?;
    run(&["systemctl", "enable", "--now", &format!("{}.path", taur::UNIT)])?;
    writeln!(out, "the TAUR helper is on: {user}'s ymird can ask it for signed ymir packages from {}", cfg.server)?;
    writeln!(out, "next, as {user}: set [update] source = \"taur\" in node.toml, then `systemctl --user restart ymird`")?;
    Ok(())
}

/// `ymirctl update taur-apply` (root, from `ymir-taur-upgrade.service`).
pub async fn taur_apply(out: &mut dyn Write) -> Result<()> {
    if !is_root() {
        bail!("the TAUR helper runs as root from {}.service", taur::UNIT);
    }
    let cfg = taur::read_config()?;
    let s = taur::apply(&http()?, &cfg, &taur::helper_dir(), std::path::Path::new("/var/cache/ymir-taur"), std::path::Path::new(taur::HELPER_STATE))
        .await?;
    writeln!(out, "{}", s.result)?;
    Ok(())
}

/// The update lines `ymirctl update status` adds.
pub fn status_lines(paths: &Paths, out: &mut dyn Write) -> Result<()> {
    let cfg = NodeConfig::load(&paths.config()).map(|c| c.update).unwrap_or_default();
    let restart = match cfg.restart {
        au::RestartMode::Auto => format!(
            "auto (drain up to {}, then restart{}{})",
            cfg.grace,
            cfg.window.as_deref().map(|w| format!(" inside {w}")).unwrap_or_default(),
            if cfg.jitter == "0s" { String::new() } else { format!(", after up to {} of jitter", cfg.jitter) }
        ),
        au::RestartMode::Manual => "manual (an update runs at the next start)".into(),
    };
    writeln!(out, "source: {}{}", cfg.source, if cfg.source == "taur" { format!(" ({})", cfg.taur) } else { String::new() })?;
    writeln!(out, "restart: {restart}")?;
    let exe = std::env::current_exe().unwrap_or_default();
    if cfg.source == "bundle"
        && let Some(pm) = au::package_manager(&exe)
    {
        writeln!(out, "package-managed: {}", au::package_note(&pm, &exe))?;
    }
    if cfg.source == "taur" {
        let dir = taur::helper_dir();
        writeln!(out, "taur helper: {}", if taur::helper_installed(&dir) { "set up" } else { "not set up (`sudo ymirctl update setup-taur`)" })?;
        if let Some(s) = taur::read_status(&dir) {
            writeln!(out, "taur helper last: {}", s.result)?;
        }
        if let Some(t) = taur::read_trial(paths) {
            writeln!(out, "package on trial: {} (from {}, {} start(s))", t.target, t.previous, t.boots)?;
        }
        let bad = taur::bad(paths);
        if !bad.is_empty() {
            writeln!(out, "packages rolled back: {}", bad.join(", "))?;
        }
    }
    Ok(())
}

/// The version `ymird --version` prints, if it runs.
fn installed_version(ymird: &std::path::Path) -> Option<semver::Version> {
    let out = std::process::Command::new(ymird).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace().find_map(|w| semver::Version::parse(w).ok())
}

/// Chooses what `update boot` starts: drops releases the installed binary made obsolete, then
/// the good release, a candidate on trial, or after two failed starts a rollback (recorded for
/// `update status` and `update pool`).
fn select(paths: &Paths, installed: &std::path::Path) -> Result<(PathBuf, String)> {
    use ymir_core::update::{Boot, Updater};
    if let Some(v) = installed_version(installed) {
        ymir_core::update::reconcile_installed(paths, &v);
    }
    let mut u = Updater::open(paths, weirdnet_update::Timestamp::now())?;
    Ok(match u.boot()? {
        Boot::Installed => (installed.to_path_buf(), "installed binary".to_string()),
        Boot::Run { id, path, trial } => (path, format!("release {id}{}", if trial { " (on trial)" } else { "" })),
        Boot::RolledBack { failed, run } => {
            let v = ymir_core::update::id_version(&failed).map(|v| format!(" ({v})")).unwrap_or_default();
            au::record(paths, &format!("rolled back {failed}{v}: it did not serve after 2 starts"));
            (run.map(|r| r.1).unwrap_or_else(|| installed.to_path_buf()), format!("rolled back from {failed}"))
        }
    })
}

/// `ymirctl update boot`: print what to start, or with `exec` start it. On Unix it replaces
/// this process (the service manager restarts it after an update's exit). Elsewhere (a Windows
/// logon task, which doesn't restart a task that exits) it stays as the parent and starts the
/// daemon again itself after an update's exit, or after a failed start of a release on trial.
pub fn boot(paths: &Paths, out: &mut dyn Write, exec: bool, installed: PathBuf, args: Vec<String>) -> Result<()> {
    if !exec {
        let (path, _) = select(paths, &installed)?;
        writeln!(out, "{}", path.display())?;
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let (path, note) = select(paths, &installed)?;
        eprintln!("ymirctl update boot: starting {note}");
        let e = std::process::Command::new(&path).args(&args).env(au::BOOT_ENV, "1").exec();
        bail!("starting {}: {e}", path.display());
    }
    #[cfg(not(unix))]
    {
        let mut failed_starts = 0;
        loop {
            let (path, note) = select(paths, &installed)?;
            eprintln!("ymirctl update boot: starting {note}");
            let st = std::process::Command::new(&path).args(&args).env(au::BOOT_ENV, "1").env("YMIR_SERVICE", "1").status()?;
            match st.code() {
                Some(au::RESTART_EXIT_CODE) => failed_starts = 0,
                Some(0) => return Ok(()),
                // A failed start: start again (as a service manager would), so a release on
                // trial is counted and rolled back; give up after a few in a row.
                _ if failed_starts < 3 => {
                    failed_starts += 1;
                    std::thread::sleep(Duration::from_secs(5));
                }
                code => std::process::exit(code.unwrap_or(1)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_lines_up() {
        let rows = vec![
            Row { node: "spark-1".into(), before: "0.24.0".into(), after: "0.25.0".into(), result: PoolResult::Updated },
            Row {
                node: "gpu-box".into(),
                before: "0.24.0".into(),
                after: "0.24.0".into(),
                result: PoolResult::RolledBack("it did not serve".into()),
            },
        ];
        let mut out = Vec::new();
        write_table(&mut out, &rows).unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("NODE     BEFORE  AFTER   RESULT"), "{s}");
        assert!(s.contains("spark-1  0.24.0  0.25.0  updated"), "{s}");
        assert!(s.contains("rolled back: it did not serve"), "{s}");
    }
}
