//! Hands-off self-update: `ymird` checks a feed on a schedule, and stages and starts new releases
//! itself (`[update]` in node.toml, on by default).
//!
//! The feed is a GitHub repository's latest release (`github:OWNER/REPO`, the default
//! `github:WeirdBrains/ymir`) or any `https://` URL that answers the same JSON (`tag_name`,
//! `assets[].name`, `browser_download_url`, `size`). Release assets can't hold the bundle's
//! `llama.cpp/` paths, so a release carries each bundle as one `.update.tar.gz`
//! (`scripts/weirdnet-release/run updates`): it is downloaded whole, unpacked into
//! `updates/incoming/`, and handed to [`Updater::stage`], which checks it against the pinned root
//! like any other bundle (signatures, scope, expiry, anti-rollback, no downgrade, OS and CPU, each
//! file's size and BLAKE3). Nothing from the feed is trusted: a feed can only offer bytes that the
//! org's release key signed.
//!
//! After staging, a daemon started by `ymirctl update boot` under a service manager (systemd,
//! launchd) shuts down cleanly and exits with [`RESTART_EXIT_CODE`]; the service restarts it, and
//! `update boot` runs the staged release on trial. A trial that isn't serving within
//! [`TRIAL_TIMEOUT`] exits with an error (see [`trial_watchdog`]), and after two failed starts the
//! previous good release comes back and the update is marked bad for good. Elsewhere (a daemon in
//! a terminal, or one not started through `update boot`) the update is only staged and logged.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use semver::Version;
use serde::{Deserialize, Serialize};
use weirdnet_update::Timestamp;
use weirdnet_update::health::HealthState;

use crate::Paths;
use crate::update::{self, Updater};
use crate::update_publish;

/// `ymird` exits with this after staging an update, so the service manager restarts it
/// (systemd `Restart=on-failure` counts it as a failure; launchd `KeepAlive` restarts anyway).
pub const RESTART_EXIT_CODE: i32 = 75;
/// A release on trial that isn't serving by then exits, so the next start can roll it back.
pub const TRIAL_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// The largest bundle a feed may send.
const MAX_BUNDLE: u64 = 4 << 30;
const DEFAULT_FEED: &str = "github:WeirdBrains/ymir";

/// `[update]` in node.toml.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateSection {
    /// Check the feed and take new releases without being asked. Needs a pinned update root
    /// (`ymirctl update trust`) in the bundle mode, or the TAUR helper (`ymirctl update
    /// setup-taur`) in the TAUR mode; without one nothing is checked.
    #[serde(default = "yes")]
    pub auto: bool,
    /// The release channel; only `stable` is published.
    #[serde(default = "stable")]
    pub channel: String,
    /// How often to check, such as `6h`, `30m` or `1d` (at least `5m`).
    #[serde(default = "six_hours")]
    pub interval: String,
    /// `github:OWNER/REPO`, or an `https://` URL answering a GitHub-style latest-release JSON.
    #[serde(default = "default_feed")]
    pub feed: String,
    /// Which build to take: `auto` (the one running now), `plain` or `cuda`.
    #[serde(default = "auto")]
    pub variant: String,
    /// `auto`: once an update is in place, drain and restart into it (under a service manager).
    /// `manual`: stage only; it runs at the next start. (`true`/`false` mean the same.)
    #[serde(default)]
    pub restart: RestartMode,
    /// Where updates come from: `bundle` (signed update bundles from `feed`, run on trial with
    /// rollback; the default) or `taur` (an Arch install from the `ymir-bin`/`ymir-cuda-bin`
    /// packages, upgraded by the root-side helper `ymirctl update setup-taur` installs).
    #[serde(default = "bundle")]
    pub source: String,
    /// The TAUR server the `taur` source asks for new versions.
    #[serde(default = "default_taur")]
    pub taur: String,
    /// Only restart inside this daily window of local time, such as `02:00-05:00` (it may wrap
    /// midnight, `23:00-01:00`). Unset: any time. `ymirctl update check` ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,
    /// The longest a restart waits for requests under way (the drain), such as `2m`.
    #[serde(default = "two_minutes")]
    pub grace: String,
    /// The most a scheduled restart waits at random first, so nodes that took a release
    /// together don't restart together (`0s` turns it off). `ymirctl update check` skips it.
    #[serde(default = "ten_minutes")]
    pub jitter: String,
    /// Who may update this node over Weirdnet (`ymirctl update pool`): peer ids of the owner's
    /// linked devices. Empty (the default): any of them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pool_callers: Vec<String>,
}

/// `[update] restart`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestartMode {
    #[default]
    Auto,
    Manual,
}

impl Serialize for RestartMode {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(match self {
            RestartMode::Auto => "auto",
            RestartMode::Manual => "manual",
        })
    }
}

impl<'de> Deserialize<'de> for RestartMode {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Bool(bool),
            Str(String),
        }
        match Raw::deserialize(d)? {
            Raw::Bool(true) => Ok(RestartMode::Auto),
            Raw::Bool(false) => Ok(RestartMode::Manual),
            Raw::Str(s) => match s.as_str() {
                "auto" => Ok(RestartMode::Auto),
                "manual" => Ok(RestartMode::Manual),
                other => Err(serde::de::Error::custom(format!("[update] restart {other:?}: auto or manual"))),
            },
        }
    }
}

fn yes() -> bool {
    true
}
fn stable() -> String {
    update::CHANNEL.into()
}
fn six_hours() -> String {
    "6h".into()
}
fn default_feed() -> String {
    DEFAULT_FEED.into()
}
fn auto() -> String {
    "auto".into()
}
fn bundle() -> String {
    "bundle".into()
}
fn default_taur() -> String {
    crate::taur::DEFAULT_SERVER.into()
}
fn two_minutes() -> String {
    "2m".into()
}
fn ten_minutes() -> String {
    "10m".into()
}

impl Default for UpdateSection {
    fn default() -> Self {
        Self {
            auto: true,
            channel: stable(),
            interval: six_hours(),
            feed: default_feed(),
            variant: auto(),
            restart: RestartMode::Auto,
            source: bundle(),
            taur: default_taur(),
            window: None,
            grace: two_minutes(),
            jitter: ten_minutes(),
            pool_callers: Vec::new(),
        }
    }
}

/// `[update] source`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Bundle,
    Taur,
}

impl UpdateSection {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Checks every setting; node.toml loading calls it.
    pub fn validate(&self) -> Result<()> {
        if self.channel != update::CHANNEL {
            bail!("[update] channel {:?}: only {:?} is published", self.channel, update::CHANNEL);
        }
        self.interval()?;
        Feed::parse(&self.feed)?;
        if !matches!(self.variant.as_str(), "auto" | "plain" | "cuda") {
            bail!("[update] variant {:?}: auto, plain or cuda", self.variant);
        }
        self.source()?;
        crate::taur::check_server(&self.taur)?;
        self.window()?;
        self.grace()?;
        self.jitter()?;
        Ok(())
    }

    pub fn interval(&self) -> Result<Duration> {
        let d = parse_duration(&self.interval).with_context(|| format!("[update] interval {:?}", self.interval))?;
        if d < Duration::from_secs(300) {
            bail!("[update] interval {:?} is below 5m", self.interval);
        }
        Ok(d)
    }

    pub fn source(&self) -> Result<SourceKind> {
        match self.source.as_str() {
            "bundle" => Ok(SourceKind::Bundle),
            "taur" => Ok(SourceKind::Taur),
            s => bail!("[update] source {s:?}: bundle or taur"),
        }
    }

    pub fn window(&self) -> Result<Option<Window>> {
        self.window.as_deref().map(|w| Window::parse(w).with_context(|| format!("[update] window {w:?}"))).transpose()
    }

    pub fn grace(&self) -> Result<Duration> {
        let d = parse_duration(&self.grace).with_context(|| format!("[update] grace {:?}", self.grace))?;
        if d > Duration::from_secs(3600) {
            bail!("[update] grace {:?} is over 1h", self.grace);
        }
        Ok(d)
    }

    pub fn jitter(&self) -> Result<Duration> {
        let d = parse_duration(&self.jitter).with_context(|| format!("[update] jitter {:?}", self.jitter))?;
        if d > Duration::from_secs(6 * 3600) {
            bail!("[update] jitter {:?} is over 6h", self.jitter);
        }
        Ok(d)
    }
}

/// A daily window of local time, `HH:MM-HH:MM` (it may wrap midnight).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Minutes after midnight.
    pub start: u32,
    pub end: u32,
}

impl Window {
    pub fn parse(s: &str) -> Result<Self> {
        let (a, b) = s.split_once('-').ok_or_else(|| anyhow!("HH:MM-HH:MM"))?;
        let hm = |x: &str| -> Result<u32> {
            let (h, m) = x.trim().split_once(':').ok_or_else(|| anyhow!("HH:MM-HH:MM"))?;
            let (h, m): (u32, u32) = (h.parse()?, m.parse()?);
            if h > 23 || m > 59 {
                bail!("{x:?} is not a time of day");
            }
            Ok(h * 60 + m)
        };
        let w = Window { start: hm(a)?, end: hm(b)? };
        if w.start == w.end {
            bail!("the window is empty");
        }
        Ok(w)
    }

    /// Whether `minute` (after midnight) is inside.
    pub fn contains(&self, minute: u32) -> bool {
        if self.start < self.end { minute >= self.start && minute < self.end } else { minute >= self.start || minute < self.end }
    }

    /// How long from `minute` until the window opens (zero when inside).
    pub fn until_open(&self, minute: u32) -> Duration {
        if self.contains(minute) {
            return Duration::ZERO;
        }
        Duration::from_secs(u64::from((self.start + 24 * 60 - minute) % (24 * 60)) * 60)
    }
}

/// Minutes after local midnight now.
fn local_minute() -> u32 {
    use chrono::Timelike;
    let now = chrono::Local::now();
    now.hour() * 60 + now.minute()
}

/// `90s`, `30m`, `6h`, `1d`, or plain seconds.
pub fn parse_duration(s: &str) -> Result<Duration> {
    let s = s.trim();
    let (num, mult) = match s.char_indices().last() {
        Some((i, 's')) => (&s[..i], 1),
        Some((i, 'm')) => (&s[..i], 60),
        Some((i, 'h')) => (&s[..i], 3600),
        Some((i, 'd')) => (&s[..i], 86_400),
        _ => (s, 1),
    };
    let n: u64 = num.trim().parse().map_err(|_| anyhow!("not a duration (such as 30m, 6h, 1d)"))?;
    Ok(Duration::from_secs(n.checked_mul(mult).ok_or_else(|| anyhow!("too long"))?))
}

/// `http://` to this machine only (a local mirror, or a test).
fn loopback(s: &str) -> bool {
    ["http://127.0.0.1", "http://localhost", "http://[::1]"]
        .iter()
        .any(|p| s.strip_prefix(p).is_some_and(|rest| rest.is_empty() || rest.starts_with(':') || rest.starts_with('/')))
}

/// Where releases are announced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Feed {
    GitHub { owner: String, repo: String },
    Url(String),
}

impl Feed {
    pub fn parse(s: &str) -> Result<Self> {
        if let Some(rest) = s.strip_prefix("github:") {
            let (owner, repo) = rest.split_once('/').ok_or_else(|| anyhow!("[update] feed {s:?}: github:OWNER/REPO"))?;
            let ok = |x: &str| !x.is_empty() && x.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
            if !ok(owner) || !ok(repo) {
                bail!("[update] feed {s:?}: github:OWNER/REPO");
            }
            return Ok(Feed::GitHub { owner: owner.into(), repo: repo.into() });
        }
        if s.starts_with("https://") || loopback(s) {
            return Ok(Feed::Url(s.into()));
        }
        bail!("[update] feed {s:?}: github:OWNER/REPO or an https:// URL")
    }

    /// The URL of the latest-release JSON.
    pub fn latest_url(&self) -> String {
        match self {
            Feed::GitHub { owner, repo } => format!("https://api.github.com/repos/{owner}/{repo}/releases/latest"),
            Feed::Url(u) => u.clone(),
        }
    }
}

/// A release as the feed describes it (GitHub's release JSON, the fields used here).
#[derive(Debug, Clone, Deserialize)]
pub struct FeedRelease {
    pub tag_name: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub assets: Vec<FeedAsset>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FeedAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
}

/// The bundle asset for this machine: `ymir[-cuda]-VERSION-OS-ARCH.update.tar.gz`.
pub fn asset_name(cuda: bool, version: &Version) -> Option<String> {
    let (os, arch) = update::this_target()?;
    let arch = match arch {
        weirdnet_update::manifest::Arch::X86_64 => "x86_64",
        weirdnet_update::manifest::Arch::Aarch64 => "aarch64",
    };
    Some(format!("ymir{}-{version}-{}-{arch}.update.tar.gz", if cuda { "-cuda" } else { "" }, os.as_str()))
}

/// Whether the running build is the CUDA one: its `llama.cpp/engine.toml` (next to a release's
/// `ymird`, or under `../lib/ymir/` for an installed one) names a CUDA variant or backend.
pub fn running_cuda(exe: &Path) -> bool {
    let Some(dir) = exe.parent() else { return false };
    for p in [dir.join("llama.cpp/engine.toml"), dir.join("../lib/ymir/llama.cpp/engine.toml")] {
        if let Ok(text) = std::fs::read_to_string(&p) {
            return text.lines().any(|l| {
                let l = l.trim();
                (l.starts_with("variant") || l.starts_with("backends")) && l.contains("cuda")
            });
        }
    }
    false
}

/// What one check did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The feed's latest release is not newer than the running one.
    UpToDate { latest: Version },
    /// Nothing done, and why (no root pinned, an update already staged or on trial, the release
    /// was rolled back before, no bundle for this machine).
    Skipped(String),
    /// A new release is staged for the next start.
    Staged { update_id: String, version: Version },
    /// A newer package was installed (the `taur` source); the next start runs it.
    Installed { version: String },
}

/// Reads the feed, and stages a newer release's bundle for this machine.
pub async fn check_once(paths: &Paths, cfg: &UpdateSection, running: &Version, exe: &Path, http: &reqwest::Client) -> Result<Outcome> {
    if let Some(pm) = package_manager(exe) {
        return Ok(Outcome::Skipped(package_note(&pm, exe)));
    }
    {
        let u = Updater::open(paths, Timestamp::now())?;
        let s = u.status();
        if !s.trusted {
            return Ok(Outcome::Skipped("no update root is pinned (`ymirctl update trust`)".into()));
        }
        if let HealthState::Staged { update_id } | HealthState::Trial { update_id, .. } = &s.health {
            return Ok(Outcome::Skipped(format!("{update_id} is already staged or on trial")));
        }
    }
    let url = Feed::parse(&cfg.feed)?.latest_url();
    let resp = http.get(&url).header("Accept", "application/vnd.github+json").send().await.with_context(|| format!("asking {url}"))?;
    if !resp.status().is_success() {
        bail!("{url}: the feed answered {}", resp.status());
    }
    let rel: FeedRelease = resp.json().await.with_context(|| format!("{url}: not a release JSON"))?;
    if rel.draft || rel.prerelease {
        return Ok(Outcome::Skipped(format!("{} is a draft or pre-release", rel.tag_name)));
    }
    let latest = Version::parse(rel.tag_name.trim_start_matches('v')).with_context(|| format!("release tag {:?}", rel.tag_name))?;
    if latest <= *running {
        return Ok(Outcome::UpToDate { latest });
    }
    let id = update_publish::update_id(update_publish::seq_for(&latest)?);
    {
        let u = Updater::open(paths, Timestamp::now())?;
        if u.status().bad.contains(&id) {
            return Ok(Outcome::Skipped(format!("{id} ({latest}) was rolled back here before")));
        }
    }
    let cuda = match cfg.variant.as_str() {
        "cuda" => true,
        "plain" => false,
        _ => running_cuda(exe),
    };
    let Some(name) = asset_name(cuda, &latest) else { return Ok(Outcome::Skipped("no bundles are published for this OS or CPU".into())) };
    let Some(asset) = rel.assets.iter().find(|a| a.name == name) else {
        return Ok(Outcome::Skipped(format!("{} has no {name}", rel.tag_name)));
    };
    if asset.size > MAX_BUNDLE {
        bail!("{name}: {} bytes is more than a bundle may be", asset.size);
    }
    let incoming = update::dir(paths).join("incoming");
    let _ = std::fs::remove_dir_all(&incoming);
    std::fs::create_dir_all(&incoming)?;
    let result = async {
        let file = incoming.join(&name);
        download(http, &asset.browser_download_url, &file, asset.size).await?;
        let (paths, running, incoming) = (paths.clone(), running.clone(), incoming.clone());
        tokio::task::spawn_blocking(move || -> Result<Outcome> {
            let dir = unpack(&file, &incoming.join("bundle"))?;
            let mut u = Updater::open(&paths, Timestamp::now())?;
            let v = u.stage(&dir, &running, Timestamp::now())?;
            Ok(Outcome::Staged { update_id: v.manifest.update_id.clone(), version: v.manifest.version.clone() })
        })
        .await?
    }
    .await;
    let _ = std::fs::remove_dir_all(&incoming);
    result
}

async fn download(http: &reqwest::Client, url: &str, dest: &Path, size: u64) -> Result<()> {
    use futures::StreamExt;
    use tokio::io::AsyncWriteExt;
    let resp = http.get(url).send().await.with_context(|| format!("downloading {url}"))?;
    if !resp.status().is_success() {
        bail!("{url}: the server answered {}", resp.status());
    }
    let mut out = tokio::fs::File::create(dest).await?;
    let mut n = 0u64;
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.with_context(|| format!("downloading {url}"))?;
        n += chunk.len() as u64;
        if n > MAX_BUNDLE || (size > 0 && n > size) {
            bail!("{url}: more bytes than the feed announced");
        }
        out.write_all(&chunk).await?;
    }
    out.flush().await?;
    if size > 0 && n != size {
        bail!("{url}: {n} bytes, the feed announced {size}");
    }
    Ok(())
}

/// Unpacks a bundle `.tar.gz` (one top directory of plain files) into `dest` and returns that
/// directory. Links, devices, absolute paths and `..` are refused.
pub fn unpack(tar_gz: &Path, dest: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(dest)?;
    let f = std::fs::File::open(tar_gz).with_context(|| tar_gz.display().to_string())?;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(std::io::BufReader::new(f)));
    ar.set_preserve_permissions(false);
    ar.set_overwrite(true);
    let mut top: Option<PathBuf> = None;
    for e in ar.entries().context("reading the bundle archive")? {
        let mut e = e.context("reading the bundle archive")?;
        let path = e.path()?.into_owned();
        if path.is_absolute() || path.components().any(|c| !matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) {
            bail!("the bundle archive has an unsafe path: {}", path.display());
        }
        match e.header().entry_type() {
            tar::EntryType::Regular | tar::EntryType::Directory => {}
            t => bail!("the bundle archive has a {t:?} entry ({}); only files and directories are taken", path.display()),
        }
        let first = path.components().find(|c| matches!(c, std::path::Component::Normal(_)));
        if let Some(std::path::Component::Normal(first)) = first {
            match &top {
                None => top = Some(PathBuf::from(first)),
                Some(t) if t.as_os_str() != first => bail!("the bundle archive has more than one top directory"),
                _ => {}
            }
        }
        if !e.unpack_in(dest)? {
            bail!("the bundle archive has an unsafe path: {}", path.display());
        }
    }
    let top = top.ok_or_else(|| anyhow!("the bundle archive is empty"))?;
    let dir = dest.join(top);
    if !dir.join("manifest.env").is_file() {
        bail!("the bundle archive has no manifest.env at the top of {}", dir.display());
    }
    Ok(dir)
}

/// Whether a service manager restarts this process when it exits with an error.
pub fn under_service_manager() -> bool {
    let set = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty() && v != "0");
    set("INVOCATION_ID") || set("YMIR_SERVICE") || (cfg!(target_os = "macos") && set("XPC_SERVICE_NAME") && set("LAUNCH_JOB_LABEL"))
}

/// Whether this process was started through `ymirctl update boot`, so a restart picks up a
/// staged release: the env it sets, or this binary living in a staged release directory.
pub fn booted_by_updater(paths: &Paths, exe: &Path) -> bool {
    std::env::var_os(BOOT_ENV).is_some() || exe.starts_with(update::dir(paths).join("releases"))
}

/// Set by `ymirctl update boot --exec` for the daemon it starts.
pub const BOOT_ENV: &str = "YMIR_UPDATE_BOOT";

/// What the last scheduled check found (`updates/autoupdate.json`), for `ymirctl update status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastCheck {
    /// Unix seconds.
    pub at: u64,
    /// One line: "up to date (latest 0.15.3)", "staged ...", "skipped: ...", "failed: ...".
    pub result: String,
}

fn last_check_path(paths: &Paths) -> PathBuf {
    update::dir(paths).join("autoupdate.json")
}

/// Records a check's result; failures to write are ignored (the log has it too).
pub fn record(paths: &Paths, result: &str) {
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if let Ok(json) = serde_json::to_vec(&LastCheck { at, result: result.into() }) {
        let p = last_check_path(paths);
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
}

/// The last scheduled check, if any.
pub fn last_check(paths: &Paths) -> Option<LastCheck> {
    serde_json::from_slice(&std::fs::read(last_check_path(paths)).ok()?).ok()
}

/// One line for an outcome.
pub fn describe(o: &Result<Outcome>) -> String {
    match o {
        Ok(Outcome::UpToDate { latest }) => format!("up to date (latest {latest})"),
        Ok(Outcome::Skipped(why)) => format!("skipped: {why}"),
        Ok(Outcome::Staged { update_id, version }) => format!("staged {update_id} ({version})"),
        Ok(Outcome::Installed { version }) => format!("installed package {version}"),
        Err(e) => format!("failed: {e:#}"),
    }
}

/// Which package manager installed `exe`, if any: a binary under `/usr` (not `/usr/local`),
/// the Nix store or a Homebrew cellar. The bundle source stages nothing for those (the package
/// manager owns the files); the `taur` source covers Arch's `ymir-bin` and `ymir-cuda-bin`.
pub fn package_manager(exe: &Path) -> Option<String> {
    if std::env::var_os("YMIR_UPDATE_NOT_PACKAGED").is_some_and(|v| v == "1") {
        return None;
    }
    let exe = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let s = exe.to_string_lossy();
    if s.starts_with("/nix/store/") {
        return Some("Nix".into());
    }
    if s.contains("/Cellar/") || s.starts_with("/opt/homebrew/") {
        return Some("Homebrew".into());
    }
    if cfg!(unix) && s.starts_with("/usr/") && !s.starts_with("/usr/local/") {
        let pm = if Path::new("/var/lib/pacman/local").is_dir() {
            "pacman"
        } else if Path::new("/var/lib/dpkg/status").is_file() {
            "dpkg"
        } else if Path::new("/var/lib/rpm").is_dir() || Path::new("/usr/lib/sysimage/rpm").is_dir() {
            "rpm"
        } else {
            "the system's package manager"
        };
        return Some(pm.into());
    }
    None
}

/// What the bundle source says about a package-managed install.
pub fn package_note(pm: &str, exe: &Path) -> String {
    let taur =
        if pm == "pacman" { "; or set [update] source = \"taur\" (`sudo ymirctl update setup-taur`) to take ymir-bin updates from TAUR" } else { "" };
    format!("{} is installed by {pm}, so signed bundles are not staged here (the package manager owns it); update it with {pm}{taur}", exe.display())
}

/// What `ymirctl update check` reports: the running version against the newest available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Available {
    /// `bundle` or `taur`.
    pub source: String,
    pub running: String,
    /// The newest the source offers (`None` when it couldn't be read).
    pub latest: Option<String>,
    /// Whether `ymirctl update now` would take something.
    pub available: bool,
    /// Why not, or anything else worth knowing (a package-managed install, a rolled-back release).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Reads the source and compares, without staging or installing anything.
pub async fn check_available(paths: &Paths, cfg: &UpdateSection, running: &Version, exe: &Path, http: &reqwest::Client) -> Result<Available> {
    match cfg.source()? {
        SourceKind::Taur => {
            let (pkg, installed) = crate::taur::installed()?;
            let latest = crate::taur::latest(http, &cfg.taur, &pkg).await?;
            let note = (!crate::taur::helper_installed(&crate::taur::helper_dir()))
                .then(|| "the TAUR helper is not set up (`sudo ymirctl update setup-taur`)".to_string());
            Ok(Available {
                source: "taur".into(),
                running: format!("{pkg} {installed}"),
                available: latest > installed,
                latest: Some(latest.to_string()),
                note,
            })
        }
        SourceKind::Bundle => {
            let url = Feed::parse(&cfg.feed)?.latest_url();
            let resp = http.get(&url).header("Accept", "application/vnd.github+json").send().await.with_context(|| format!("asking {url}"))?;
            if !resp.status().is_success() {
                bail!("{url}: the feed answered {}", resp.status());
            }
            let rel: FeedRelease = resp.json().await.with_context(|| format!("{url}: not a release JSON"))?;
            let latest = Version::parse(rel.tag_name.trim_start_matches('v')).with_context(|| format!("release tag {:?}", rel.tag_name))?;
            let mut a = Available {
                source: "bundle".into(),
                running: running.to_string(),
                latest: Some(latest.to_string()),
                available: latest > *running,
                note: None,
            };
            if !a.available {
                return Ok(a);
            }
            let u = Updater::open(paths, Timestamp::now())?;
            let id = update_publish::update_id(update_publish::seq_for(&latest)?);
            let st = u.status();
            let cuda = match cfg.variant.as_str() {
                "cuda" => true,
                "plain" => false,
                _ => running_cuda(exe),
            };
            let note = if let Some(pm) = package_manager(exe) {
                Some(package_note(&pm, exe))
            } else if !st.trusted {
                Some("no update root is pinned (`ymirctl update trust`)".into())
            } else if st.bad.contains(&id) {
                Some(format!("{latest} was rolled back here before"))
            } else if let HealthState::Staged { update_id } | HealthState::Trial { update_id, .. } = &st.health {
                Some(format!("{update_id} is already staged or on trial"))
            } else if asset_name(cuda, &latest).is_none_or(|n| !rel.assets.iter().any(|x| x.name == n)) {
                Some(format!("{} has no bundle for this machine", rel.tag_name))
            } else {
                None
            };
            if let Some(n) = note {
                a.available = false;
                a.note = Some(n);
            }
            Ok(a)
        }
    }
}

/// The `taur` source: ask the root-side helper to install the newer package, and wait for it.
/// The new package goes on trial (`updates/taur-trial.json`): see [`crate::taur::Trial`].
pub async fn taur_update(paths: &Paths, cfg: &UpdateSection, running: &Version, http: &reqwest::Client) -> Result<Outcome> {
    let (pkg, installed) = crate::taur::installed()?;
    let dir = crate::taur::helper_dir();
    // The package may be newer than this process already (installed by hand): restart into it.
    if installed.pkgver > *running {
        return Ok(Outcome::Installed { version: format!("{pkg} {installed}") });
    }
    let latest = crate::taur::latest(http, &cfg.taur, &pkg).await?;
    if latest <= installed {
        return Ok(Outcome::UpToDate { latest: latest.pkgver });
    }
    if crate::taur::bad(paths).contains(&latest.to_string()) {
        return Ok(Outcome::Skipped(format!("{pkg} {latest} was rolled back here before")));
    }
    if !crate::taur::helper_installed(&dir) {
        return Ok(Outcome::Skipped(format!("{pkg} {latest} is on TAUR, but the TAUR helper is not set up (`sudo ymirctl update setup-taur`)")));
    }
    let s = crate::taur::request_helper(&dir, false, Duration::from_secs(30 * 60)).await?;
    if !s.ok {
        bail!("the TAUR helper: {}", s.result);
    }
    let (pkg, now) = crate::taur::installed()?;
    if now.pkgver > *running {
        crate::taur::write_trial(paths, &crate::taur::Trial { previous: installed.to_string(), target: now.to_string(), boots: 0 })?;
        Ok(Outcome::Installed { version: format!("{pkg} {now}") })
    } else {
        Ok(Outcome::Skipped(s.result))
    }
}

/// The running daemon's update state: the settings, and the restart it asks for once an update
/// is in place (`ymird` waits on [`UpdateControl::restart_requested`], drains and exits with
/// [`RESTART_EXIT_CODE`]).
pub struct UpdateControl {
    pub paths: Paths,
    pub cfg: UpdateSection,
    pub running: Version,
    pub exe: PathBuf,
    restart: tokio::sync::Notify,
    restarting: std::sync::atomic::AtomicBool,
    scheduled: std::sync::atomic::AtomicBool,
    busy: tokio::sync::Mutex<()>,
    http: Option<reqwest::Client>,
    /// Whether something starts this daemon again after it exits for an update: `None` works
    /// it out ([`under_service_manager`], [`booted_by_updater`]); tests that play the service
    /// manager say so.
    managed: Option<bool>,
}

impl UpdateControl {
    pub fn new(paths: Paths, cfg: UpdateSection, running: Version) -> Arc<Self> {
        Self::new_for(paths, cfg, running, std::env::current_exe().unwrap_or_default(), None)
    }

    /// [`Self::new`] for the binary `exe`, with `managed` saying whether a restart is picked up
    /// (`None`: work it out from the environment).
    pub fn new_for(paths: Paths, cfg: UpdateSection, running: Version, exe: PathBuf, managed: Option<bool>) -> Arc<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("ymird/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(120))
            .build()
            .ok();
        Arc::new(Self {
            paths,
            cfg,
            running,
            exe,
            restart: tokio::sync::Notify::new(),
            restarting: std::sync::atomic::AtomicBool::new(false),
            scheduled: std::sync::atomic::AtomicBool::new(false),
            busy: tokio::sync::Mutex::new(()),
            http,
            managed,
        })
    }

    fn http(&self) -> Result<&reqwest::Client> {
        self.http.as_ref().ok_or_else(|| anyhow!("no HTTP client"))
    }

    /// Why nothing would start this daemon again after it exits, if nothing would (it isn't
    /// under a service manager).
    pub fn service_blocker(&self) -> Option<String> {
        match self.managed {
            Some(true) => None,
            Some(false) => Some("nothing starts ymird again after it exits".into()),
            None if under_service_manager() => None,
            None => Some("ymird is not running under a service manager (`ymirctl service install`), so nothing would start it again".into()),
        }
    }

    /// Why this daemon can't restart itself into an update, if it can't.
    pub fn restart_blocker(&self) -> Option<String> {
        if let Some(m) = self.managed {
            return (!m).then(|| "nothing starts ymird again after it exits".to_string());
        }
        if !under_service_manager() {
            return Some("ymird is not running under a service manager (`ymirctl service install`), so nothing would start it again".into());
        }
        match self.cfg.source() {
            Ok(SourceKind::Taur) => None,
            _ if booted_by_updater(&self.paths, &self.exe) => None,
            _ => Some("ymird was not started through `ymirctl update boot --exec` (reinstall the service with `ymirctl service install`)".into()),
        }
    }

    /// One update: stage a bundle or have the TAUR helper install the package.
    pub async fn update_once(&self) -> Result<Outcome> {
        let _one = self.busy.lock().await;
        let http = self.http()?;
        let o = match self.cfg.source()? {
            SourceKind::Bundle => check_once(&self.paths, &self.cfg, &self.running, &self.exe, http).await,
            SourceKind::Taur => taur_update(&self.paths, &self.cfg, &self.running, http).await,
        };
        record(&self.paths, &describe(&o));
        o
    }

    pub async fn available(&self) -> Result<Available> {
        check_available(&self.paths, &self.cfg, &self.running, &self.exe, self.http()?).await
    }

    /// Ask `ymird` to drain and restart now (once). `scheduled`: the background update, which
    /// first waits while another node of the pool is draining (so model nodes that took a
    /// release together don't all go down together); an operator's `update now` or `update pool`
    /// doesn't wait.
    pub fn request_restart(&self, scheduled: bool) {
        if !self.restarting.swap(true, std::sync::atomic::Ordering::SeqCst) {
            self.scheduled.store(scheduled, std::sync::atomic::Ordering::SeqCst);
            self.restart.notify_one();
        }
    }

    /// Whether the restart asked for is the background one (see [`Self::request_restart`]).
    pub fn scheduled(&self) -> bool {
        self.scheduled.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn restart_pending(&self) -> bool {
        self.restarting.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub async fn restart_requested(&self) {
        self.restart.notified().await;
    }

    /// `ymirctl update now` (and `update pool`): update, then (with `restart`) restart right
    /// away; no jitter, no window and no waiting on other nodes.
    pub async fn update_now(&self, restart: bool) -> Result<NowResult> {
        let o = self.update_once().await?;
        let line = describe(&Ok(o.clone()));
        let target = match &o {
            Outcome::Staged { version, .. } => Some(version.to_string()),
            Outcome::Installed { version } => {
                version.split_whitespace().last().and_then(|v| crate::taur::ArchVersion::parse(v).ok()).map(|v| v.pkgver.to_string())
            }
            _ => None,
        };
        if target.is_none() {
            return Ok(NowResult { line, target, restarting: false });
        }
        if !restart {
            return Ok(NowResult { line: format!("{line}; it runs at the next start"), target, restarting: false });
        }
        Ok(match self.restart_blocker() {
            None => {
                self.request_restart(false);
                NowResult { line: format!("{line}; draining and restarting into it"), target, restarting: true }
            }
            Some(why) => NowResult { line: format!("{line}; not restarting: {why}. It runs at the next start"), target, restarting: false },
        })
    }
}

/// What [`UpdateControl::update_now`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NowResult {
    pub line: String,
    /// The version staged or installed.
    pub target: Option<String>,
    pub restarting: bool,
}

/// A random wait in `[0, max)`.
pub fn jitter(max: Duration) -> Duration {
    let mut b = [0u8; 8];
    if max.is_zero() || getrandom::fill(&mut b).is_err() {
        return Duration::ZERO;
    }
    Duration::from_millis(u64::from_le_bytes(b) % (max.as_millis().max(1) as u64))
}

/// The schedule: the first check a few minutes after the start, then every `interval`. When an
/// update is in place and the daemon can restart into it (`restart = "auto"`), it waits for the
/// window and a random jitter, then asks for the restart and the loop ends.
pub async fn run(ctl: Arc<UpdateControl>) {
    let cfg = ctl.cfg.clone();
    let interval = match cfg.validate().and_then(|_| cfg.interval()) {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!("self-update off: {e:#}");
            return;
        }
    };
    let blocker = ctl.restart_blocker();
    let can_restart = cfg.restart == RestartMode::Auto && blocker.is_none();
    if cfg.source().ok() == Some(SourceKind::Bundle)
        && let Some(pm) = package_manager(&ctl.exe)
    {
        tracing::info!("self-update: {}", package_note(&pm, &ctl.exe));
    }
    // Spread the first check so a pool restarted together doesn't ask at once.
    let spread = jitter(Duration::from_secs(180));
    tracing::info!(source = %cfg.source, every = %cfg.interval, restart = can_restart, "self-update on");
    tokio::time::sleep(Duration::from_secs(120) + spread).await;
    loop {
        if ctl.restart_pending() {
            return;
        }
        match ctl.update_once().await {
            Ok(Outcome::UpToDate { latest }) => tracing::debug!(%latest, "self-update: up to date"),
            Ok(Outcome::Skipped(why)) => tracing::info!("self-update: {why}"),
            Ok(o @ (Outcome::Staged { .. } | Outcome::Installed { .. })) => {
                let what = describe(&Ok(o));
                if !can_restart {
                    let why = if cfg.restart == RestartMode::Manual {
                        "[update] restart = \"manual\"".to_string()
                    } else {
                        blocker.clone().unwrap_or_default()
                    };
                    tracing::info!("self-update: {what}; it runs at the next start of the service ({why})");
                    tokio::time::sleep(interval).await;
                    continue;
                }
                if let Ok(Some(w)) = cfg.window() {
                    let wait = w.until_open(local_minute());
                    if !wait.is_zero() {
                        tracing::info!(
                            "self-update: {what}; restarting when the window {} opens (in {}m)",
                            cfg.window.as_deref().unwrap_or(""),
                            wait.as_secs() / 60
                        );
                        tokio::time::sleep(wait).await;
                    }
                }
                let j = jitter(cfg.jitter().unwrap_or_default());
                tracing::info!("self-update: {what}; draining and restarting into it in {}s (rolls back if it doesn't come up)", j.as_secs());
                tokio::time::sleep(j).await;
                ctl.request_restart(true);
                return;
            }
            Err(e) => tracing::warn!("self-update check failed: {e:#}"),
        }
        tokio::time::sleep(interval).await;
    }
}

/// For a release on trial: if the daemon isn't serving within `timeout`, exit with an error so
/// the service manager restarts it and `update boot` counts the failed start (and rolls back
/// after two). `serving` is set once the daemon serves.
pub fn trial_watchdog(paths: &Paths, timeout: Duration, serving: Arc<std::sync::atomic::AtomicBool>) {
    let bundle = Updater::open(paths, Timestamp::now()).ok().and_then(|u| match u.status().health {
        HealthState::Trial { update_id, .. } => Some(update_id),
        _ => None,
    });
    let Some(update_id) = bundle.or_else(|| crate::taur::read_trial(paths).map(|t| format!("package {}", t.target))) else { return };
    std::thread::spawn(move || {
        std::thread::sleep(timeout);
        if !serving.load(std::sync::atomic::Ordering::SeqCst) {
            tracing::error!(update = %update_id, "the release on trial is not serving after {}s; exiting so it can be rolled back", timeout.as_secs());
            std::process::exit(1);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_default_and_validate() {
        let d = UpdateSection::default();
        assert!(d.auto && d.restart == RestartMode::Auto && d.source().unwrap() == SourceKind::Bundle);
        assert_eq!(d.interval().unwrap(), Duration::from_secs(6 * 3600));
        d.validate().unwrap();
        let c: crate::NodeConfig = toml::from_str("").unwrap();
        assert_eq!(c.update, d);
        let c: crate::NodeConfig = toml::from_str("[update]\nauto = false\ninterval = \"30m\"\nvariant = \"cuda\"\n").unwrap();
        assert!(!c.update.auto);
        assert_eq!(c.update.interval().unwrap(), Duration::from_secs(1800));
        for bad in [
            UpdateSection { channel: "beta".into(), ..d.clone() },
            UpdateSection { interval: "1m".into(), ..d.clone() },
            UpdateSection { interval: "soon".into(), ..d.clone() },
            UpdateSection { feed: "http://example.com/x".into(), ..d.clone() },
            UpdateSection { feed: "github:nope".into(), ..d.clone() },
            UpdateSection { variant: "rocm".into(), ..d.clone() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert_eq!(parse_duration("1d").unwrap(), Duration::from_secs(86_400));
        assert_eq!(parse_duration("90").unwrap(), Duration::from_secs(90));
    }

    #[test]
    fn restart_source_window_grace_and_jitter() {
        let d = UpdateSection::default();
        assert_eq!((d.grace().unwrap(), d.jitter().unwrap(), d.window().unwrap()), (Duration::from_secs(120), Duration::from_secs(600), None));
        let parse = |t: &str| toml::from_str::<crate::NodeConfig>(t).map(|c| c.update);
        assert_eq!(parse("[update]\nrestart = \"manual\"\n").unwrap().restart, RestartMode::Manual);
        assert_eq!(parse("[update]\nrestart = \"auto\"\n").unwrap().restart, RestartMode::Auto);
        assert_eq!(parse("[update]\nrestart = false\n").unwrap().restart, RestartMode::Manual);
        assert_eq!(parse("[update]\nrestart = true\n").unwrap().restart, RestartMode::Auto);
        let e = parse("[update]\nrestart = \"later\"\n").unwrap_err().to_string();
        assert!(e.contains("auto or manual"), "{e}");
        let u = parse("[update]\nsource = \"taur\"\nwindow = \"23:30-01:15\"\ngrace = \"30s\"\njitter = \"0s\"\npool_callers = [\"12D3KooWabc\"]\n")
            .unwrap();
        u.validate().unwrap();
        assert_eq!(u.source().unwrap(), SourceKind::Taur);
        assert_eq!((u.grace().unwrap(), u.jitter().unwrap()), (Duration::from_secs(30), Duration::ZERO));
        assert_eq!(u.pool_callers, ["12D3KooWabc"]);
        // Round trip: the defaults stay out of a written node.toml, the rest survive.
        let back: UpdateSection = toml::from_str(&toml::to_string(&u).unwrap()).unwrap();
        assert_eq!(back, u);
        assert!(!toml::to_string(&d).unwrap().contains("window"));

        // A window that wraps midnight.
        let w = u.window().unwrap().unwrap();
        assert_eq!((w.start, w.end), (23 * 60 + 30, 75));
        assert!(w.contains(23 * 60 + 30) && w.contains(0) && w.contains(74) && !w.contains(75) && !w.contains(12 * 60));
        assert_eq!(w.until_open(23 * 60 + 45), Duration::ZERO);
        assert_eq!(w.until_open(23 * 60), Duration::from_secs(30 * 60));
        assert_eq!(w.until_open(2 * 60), Duration::from_secs((21 * 60 + 30) * 60));
        let day = Window::parse("02:00-05:00").unwrap();
        assert!(day.contains(120) && day.contains(299) && !day.contains(300) && !day.contains(119));
        assert_eq!(day.until_open(6 * 60), Duration::from_secs(20 * 3600));
        for bad in ["02:00", "2-5", "24:00-01:00", "01:60-02:00", "03:00-03:00", "a:b-c:d"] {
            assert!(Window::parse(bad).is_err(), "{bad}");
        }

        for bad in [
            UpdateSection { source: "apt".into(), ..d.clone() },
            UpdateSection { taur: "http://pkg.example.com".into(), ..d.clone() },
            UpdateSection { window: Some("noon".into()), ..d.clone() },
            UpdateSection { grace: "2h".into(), ..d.clone() },
            UpdateSection { grace: "a while".into(), ..d.clone() },
            UpdateSection { jitter: "7h".into(), ..d.clone() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn jitter_stays_under_its_bound() {
        assert_eq!(jitter(Duration::ZERO), Duration::ZERO);
        for _ in 0..200 {
            assert!(jitter(Duration::from_secs(600)) <= Duration::from_secs(600));
        }
    }

    #[test]
    fn package_managed_installs_are_recognized() {
        assert_eq!(package_manager(Path::new("/nix/store/abc-ymir-0.25.0/bin/ymird")).as_deref(), Some("Nix"));
        assert_eq!(package_manager(Path::new("/opt/homebrew/Cellar/ymir/0.25.0/bin/ymird")).as_deref(), Some("Homebrew"));
        assert_eq!(package_manager(Path::new("/usr/local/Cellar/ymir/0.25.0/bin/ymird")).as_deref(), Some("Homebrew"));
        if cfg!(unix) && std::env::var_os("YMIR_UPDATE_NOT_PACKAGED").is_none() {
            assert!(package_manager(Path::new("/usr/bin/ymird-not-here")).is_some(), "a binary under /usr belongs to the system");
        }
        for own in ["/usr/local/bin/ymird", "/home/u/.local/bin/ymird", "/opt/ymir/bin/ymird"] {
            assert_eq!(package_manager(Path::new(own)), None, "{own}");
        }
        let note = package_note("pacman", Path::new("/usr/bin/ymird"));
        assert!(note.contains("pacman") && note.contains("setup-taur") && note.contains("source = \"taur\""), "{note}");
        assert!(!package_note("dpkg", Path::new("/usr/bin/ymird")).contains("taur"));
    }

    #[test]
    fn the_last_check_is_kept() {
        let t = tempfile::tempdir().unwrap();
        let paths = Paths::new(t.path().to_path_buf());
        assert!(last_check(&paths).is_none());
        std::fs::create_dir_all(update::dir(&paths)).unwrap();
        record(&paths, &describe(&Ok(Outcome::UpToDate { latest: Version::new(0, 15, 4) })));
        let c = last_check(&paths).unwrap();
        assert_eq!(c.result, "up to date (latest 0.15.4)");
        assert!(c.at > 0);
    }

    #[test]
    fn feeds() {
        assert_eq!(Feed::parse(DEFAULT_FEED).unwrap().latest_url(), "https://api.github.com/repos/WeirdBrains/ymir/releases/latest");
        assert_eq!(Feed::parse("https://example.com/latest.json").unwrap().latest_url(), "https://example.com/latest.json");
    }

    #[test]
    fn asset_names() {
        let v = Version::new(0, 15, 3);
        let n = asset_name(false, &v).unwrap();
        assert!(n.starts_with("ymir-0.15.3-") && n.ends_with(".update.tar.gz"), "{n}");
        assert!(asset_name(true, &v).unwrap().starts_with("ymir-cuda-0.15.3-"));
    }

    #[test]
    fn cuda_is_read_from_the_engine() {
        let t = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(t.path().join("llama.cpp")).unwrap();
        let exe = t.path().join("ymird");
        std::fs::write(t.path().join("llama.cpp/engine.toml"), "variant = \"default\"\nbackends = [\"cpu\", \"vulkan\"]\n").unwrap();
        assert!(!running_cuda(&exe));
        std::fs::write(t.path().join("llama.cpp/engine.toml"), "variant = \"cuda\"\nbackends = [\"cpu\", \"cuda\"]\n").unwrap();
        assert!(running_cuda(&exe));
    }

    /// A test org, a signed bundle of `version` packed as the release flow packs it, and a local
    /// feed serving it.
    #[cfg(unix)]
    mod feed {
        use super::*;
        use weirdnet_update::envelope::Domain;
        use weirdnet_update::{Delegation, Root, Signed, SigningKey};

        fn key(n: u8) -> SigningKey {
            SigningKey::from_seed(&[n; 32])
        }

        fn org() -> (SigningKey, Vec<u8>, String) {
            let (r, rel) = (key(1), key(10));
            let root = Root {
                version: 1,
                org: "weirdbrains".into(),
                keys: vec![r.public()],
                threshold: 1,
                release: vec![Delegation::any(rel.public())],
                release_threshold: 1,
                timestamp: vec![],
                timestamp_threshold: 0,
                expires: None,
            };
            (rel, Signed::sign(Domain::Root, &root, &[&r]).unwrap().to_bytes().unwrap(), root.pin().to_string())
        }

        fn packed(dir: &Path, rel: &SigningKey, root: &[u8], version: &Version) -> (String, Vec<u8>) {
            let name = asset_name(false, version).unwrap();
            let top = name.trim_end_matches(".tar.gz").to_string();
            let b = dir.join(&top);
            std::fs::create_dir_all(b.join("llama.cpp")).unwrap();
            std::fs::write(b.join("ymird"), b"#!/bin/sh\n").unwrap();
            std::fs::write(b.join("llama.cpp/engine.toml"), b"variant = \"default\"\n").unwrap();
            let (platform, arch) = update::this_target().unwrap();
            let spec = update_publish::BundleSpec {
                version: version.clone(),
                seq: update_publish::seq_for(version).unwrap(),
                platform,
                arch,
                notes: String::new(),
                valid_secs: 86_400,
            };
            update_publish::sign_bundle(&b, rel, root, None, &spec, Timestamp::now()).unwrap();
            let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            {
                let mut t = tar::Builder::new(&mut gz);
                t.append_dir_all(&top, &b).unwrap();
                t.finish().unwrap();
            }
            (name, gz.finish().unwrap())
        }

        async fn serve(tag: &str, name: &str, body: Vec<u8>) -> String {
            use axum::{Router, routing::get};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let json = serde_json::json!({
                "tag_name": tag,
                "assets": [{"name": name, "browser_download_url": format!("{base}/dl/{name}"), "size": body.len()}],
            });
            let body = Arc::new(body);
            let app = Router::new()
                .route("/latest", get(move || async move { axum::Json(json.clone()) }))
                .route("/dl/{name}", get(move || async move { (*body).clone() }));
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            format!("{base}/latest")
        }

        #[tokio::test]
        async fn a_newer_release_on_the_feed_is_downloaded_verified_and_staged() {
            let t = tempfile::tempdir().unwrap();
            let (rel, root, pin) = org();
            let v = Version::new(0, 15, 3);
            let (name, body) = packed(t.path(), &rel, &root, &v);
            let feed = serve("v0.15.3", &name, body).await;
            let paths = Paths::new(t.path().join("home"));
            let cfg = UpdateSection { feed, ..UpdateSection::default() };
            let http = reqwest::Client::new();
            let exe = t.path().join("bin/ymird");

            // No root pinned: nothing is taken.
            let o = check_once(&paths, &cfg, &Version::new(0, 15, 2), &exe, &http).await.unwrap();
            assert!(matches!(o, Outcome::Skipped(ref w) if w.contains("pinned")), "{o:?}");

            Updater::open(&paths, Timestamp::now()).unwrap().trust(&pin, &root, Timestamp::now()).unwrap();
            // Not newer than what runs.
            let o = check_once(&paths, &cfg, &Version::new(0, 15, 3), &exe, &http).await.unwrap();
            assert_eq!(o, Outcome::UpToDate { latest: v.clone() });

            let o = check_once(&paths, &cfg, &Version::new(0, 15, 2), &exe, &http).await.unwrap();
            assert_eq!(o, Outcome::Staged { update_id: "com.weirdbrains.ymir-stable-15003".into(), version: v.clone() });
            assert!(!update::dir(&paths).join("incoming").exists());
            // Staged once; the next check leaves it alone until it runs.
            let o = check_once(&paths, &cfg, &Version::new(0, 15, 2), &exe, &http).await.unwrap();
            assert!(matches!(o, Outcome::Skipped(ref w) if w.contains("already staged")), "{o:?}");
            let mut u = Updater::open(&paths, Timestamp::now()).unwrap();
            assert!(matches!(u.boot().unwrap(), update::Boot::Run { trial: true, .. }));
        }

        #[tokio::test]
        async fn a_bundle_not_signed_by_the_pinned_org_is_refused() {
            let t = tempfile::tempdir().unwrap();
            let (_, root, pin) = org();
            let (other_rel, other_root, _) = {
                let (r, rel) = (key(2), key(11));
                let root = Root {
                    version: 1,
                    org: "evil".into(),
                    keys: vec![r.public()],
                    threshold: 1,
                    release: vec![Delegation::any(rel.public())],
                    release_threshold: 1,
                    timestamp: vec![],
                    timestamp_threshold: 0,
                    expires: None,
                };
                (rel, Signed::sign(Domain::Root, &root, &[&r]).unwrap().to_bytes().unwrap(), ())
            };
            let v = Version::new(0, 15, 3);
            let (name, body) = packed(t.path(), &other_rel, &other_root, &v);
            let feed = serve("v0.15.3", &name, body).await;
            let paths = Paths::new(t.path().join("home"));
            Updater::open(&paths, Timestamp::now()).unwrap().trust(&pin, &root, Timestamp::now()).unwrap();
            let cfg = UpdateSection { feed, ..UpdateSection::default() };
            let e = check_once(&paths, &cfg, &Version::new(0, 15, 2), &t.path().join("ymird"), &reqwest::Client::new()).await.unwrap_err();
            assert!(format!("{e:#}").contains("refused"), "{e:#}");
            assert!(matches!(Updater::open(&paths, Timestamp::now()).unwrap().status().health, HealthState::Idle));
        }

        type Tb<'a> = tar::Builder<&'a mut flate2::write::GzEncoder<Vec<u8>>>;

        #[test]
        fn unsafe_archives_are_refused() {
            let t = tempfile::tempdir().unwrap();
            let mk = |entries: &dyn Fn(&mut Tb)| {
                let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
                {
                    let mut b = tar::Builder::new(&mut gz);
                    entries(&mut b);
                    b.finish().unwrap();
                }
                gz.finish().unwrap()
            };
            let link = mk(&|b| {
                let mut h = tar::Header::new_gnu();
                h.set_entry_type(tar::EntryType::Symlink);
                h.set_size(0);
                b.append_link(&mut h, "x/ymird", "/etc/passwd").unwrap();
            });
            let p = t.path().join("link.tar.gz");
            std::fs::write(&p, link).unwrap();
            assert!(unpack(&p, &t.path().join("out")).is_err());
            let two = mk(&|b| {
                for n in ["a/manifest.env", "b/ymird"] {
                    let mut h = tar::Header::new_gnu();
                    h.set_size(1);
                    h.set_mode(0o644);
                    h.set_cksum();
                    b.append_data(&mut h, n, &b"x"[..]).unwrap();
                }
            });
            let p = t.path().join("two.tar.gz");
            std::fs::write(&p, two).unwrap();
            let e = unpack(&p, &t.path().join("out2")).unwrap_err().to_string();
            assert!(e.contains("more than one top"), "{e}");
        }
    }
}
