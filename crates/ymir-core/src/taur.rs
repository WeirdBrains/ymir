//! The `taur` update source: an Arch Linux install from the `ymir-bin` or `ymir-cuda-bin`
//! package, kept current from a TAUR server (`[update] source = "taur"`).
//!
//! Who does what:
//! - `ymird` (the user's daemon, unprivileged) asks the TAUR server's RPC
//!   (`/rpc/v5/info?arg[]=PKG`) for the newest version of the package pacman says is installed.
//!   When it is newer, it writes the request file [`REQUEST`] in [`HELPER_DIR`] and waits for the
//!   helper's [`STATUS`]. It never runs pacman and passes nothing to the helper but "check now".
//! - The helper, `ymirctl update taur-apply`, runs as root from the system unit
//!   `ymir-taur-upgrade.service`, started by `ymir-taur-upgrade.path` when the request file
//!   changes (`sudo ymirctl update setup-taur` installs both). It reads its settings only from the
//!   root-owned [`CONFIG`], decides the package and version itself (pacman and the TAUR RPC),
//!   downloads that version's prebuilt `.pkg.tar.zst` and its detached `.sig` from the WeirdBrains
//!   GitHub release, and installs it with `pacman -U` only if the signature is good under the
//!   WeirdBrains package key compiled into Ymir ([`KEY_FPR`], checked with `gpgv` against a keyring
//!   holding only that key) and the package's own name and version are the ones expected.
//!
//! So the TAUR server decides *when* there is a new version and *which* version, and the release
//! key decides *what* gets installed: a TAUR server (or anyone in the path) that lies can at most
//! offer a different WeirdBrains-signed ymir package, never other bytes. The helper never runs a
//! PKGBUILD from the server as root or otherwise: the `-bin` recipes only repackage the same
//! release, and building them would let whoever controls the server run code that ends up
//! installed by root.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use semver::Version;
use serde::{Deserialize, Serialize};

/// The WeirdBrains TAUR server.
pub const DEFAULT_SERVER: &str = "https://pkg.taur.weirdbrains.com";
/// The packages this source follows, plain and CUDA.
pub const PACKAGES: [&str; 2] = ["ymir-bin", "ymir-cuda-bin"];
/// The WeirdBrains package signing key (the key that signs the release's Arch packages).
pub const KEY_FPR: &str = "E05FF9A93D096A3B2EC58E59EBB13A175E6D2B42";
/// That key's public part only, as a binary keyring for `gpgv`.
pub const KEYRING: &[u8] = include_bytes!("../keys/weirdbrains-packages.gpg");
/// Where the signed packages are downloaded from.
pub const RELEASES: &str = "https://github.com/WeirdBrains/ymir/releases/download";
/// The request and status directory, owned by the node's user (the helper reads and writes it).
pub const HELPER_DIR: &str = "/var/lib/ymir-taur";
/// The request file `ymird` touches.
pub const REQUEST: &str = "request";
/// The helper's last result.
pub const STATUS: &str = "status.json";
/// The helper's settings, root-owned.
pub const CONFIG: &str = "/etc/ymir/taur.toml";
/// The units' name.
pub const UNIT: &str = "ymir-taur-upgrade";
/// The largest package downloaded.
const MAX_PACKAGE: u64 = 2 << 30;

/// `https://`, or `http://` to this machine (a test server).
pub fn check_server(s: &str) -> Result<()> {
    let ok = s.starts_with("https://")
        || ["http://127.0.0.1", "http://localhost", "http://[::1]"]
            .iter()
            .any(|p| s.strip_prefix(p).is_some_and(|r| r.is_empty() || r.starts_with(':') || r.starts_with('/')));
    if !ok || s.contains(char::is_whitespace) {
        bail!("[update] taur {s:?}: an https:// URL");
    }
    Ok(())
}

/// An Arch package version, `PKGVER-PKGREL` (Ymir's pkgver is semver).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchVersion {
    pub pkgver: Version,
    pub pkgrel: u32,
}

impl ArchVersion {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        // An epoch (`1:`) is not used by Ymir's packages.
        if s.contains(':') {
            bail!("{s:?}: an epoch is not expected");
        }
        let (v, rel) = s.rsplit_once('-').ok_or_else(|| anyhow!("{s:?}: not PKGVER-PKGREL"))?;
        Ok(Self {
            pkgver: Version::parse(v).with_context(|| format!("{s:?}: pkgver"))?,
            pkgrel: rel.parse().map_err(|_| anyhow!("{s:?}: pkgrel is not a number"))?,
        })
    }
}

impl std::fmt::Display for ArchVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{}", self.pkgver, self.pkgrel)
    }
}

impl PartialOrd for ArchVersion {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for ArchVersion {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (&self.pkgver, self.pkgrel).cmp(&(&o.pkgver, o.pkgrel))
    }
}

/// `pacman -Q`'s line for the first of [`PACKAGES`] that is installed: (name, version).
pub fn installed() -> Result<(String, ArchVersion)> {
    for p in PACKAGES {
        let out = std::process::Command::new("pacman").args(["-Q", p]).output().context("running pacman (is this Arch Linux?)")?;
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            let mut it = line.split_whitespace();
            if let (Some(name), Some(v)) = (it.next(), it.next())
                && name == p
            {
                return Ok((p.to_string(), ArchVersion::parse(v)?));
            }
        }
    }
    bail!("neither ymir-bin nor ymir-cuda-bin is installed (pacman -Q)")
}

#[derive(Deserialize)]
struct RpcInfo {
    #[serde(default)]
    results: Vec<RpcPackage>,
}
#[derive(Deserialize)]
struct RpcPackage {
    #[serde(rename = "Name")]
    name: String,
    #[serde(rename = "Version")]
    version: String,
}

/// The RPC URL asking for `pkg`.
pub fn info_url(server: &str, pkg: &str) -> String {
    format!("{}/rpc/v5/info?arg[]={pkg}", server.trim_end_matches('/'))
}

/// Picks `pkg`'s version from an RPC `info` answer.
pub fn parse_info(body: &[u8], pkg: &str) -> Result<ArchVersion> {
    let info: RpcInfo = serde_json::from_slice(body).context("the TAUR server's answer is not RPC info JSON")?;
    let p = info.results.into_iter().find(|r| r.name == pkg).ok_or_else(|| anyhow!("the TAUR server has no {pkg}"))?;
    ArchVersion::parse(&p.version)
}

/// The newest version of `pkg` on the TAUR server.
pub async fn latest(http: &reqwest::Client, server: &str, pkg: &str) -> Result<ArchVersion> {
    let url = info_url(server, pkg);
    let resp = http.get(&url).send().await.with_context(|| format!("asking {url}"))?;
    if !resp.status().is_success() {
        bail!("{url}: the TAUR server answered {}", resp.status());
    }
    let body = resp.bytes().await.with_context(|| format!("reading {url}"))?;
    if body.len() > 1 << 20 {
        bail!("{url}: the answer is too large");
    }
    parse_info(&body, pkg)
}

/// The package file a release carries: `ymir-bin-0.25.0-1-x86_64.pkg.tar.zst`.
pub fn package_file(pkg: &str, v: &ArchVersion, arch: &str) -> String {
    format!("{pkg}-{v}-{arch}.pkg.tar.zst")
}

/// Where the release keeps it.
pub fn package_url(v: &ArchVersion, file: &str) -> String {
    format!("{RELEASES}/v{}/{file}", v.pkgver)
}

/// The primary key fingerprint of a good signature in `gpgv --status-fd` output.
pub fn valid_signer(status: &str) -> Option<String> {
    status.lines().find_map(|l| {
        let f: Vec<&str> = l.strip_prefix("[GNUPG:] VALIDSIG ")?.split_whitespace().collect();
        // VALIDSIG <fpr> <date> <ts> <expires> <version> <reserved> <pk-algo> <hash-algo> <class> <primary-fpr>
        f.get(9).or(f.first()).map(|s| s.to_string())
    })
}

/// Checks `sig` over `file` with only the WeirdBrains key; errors unless it is good and made by
/// [`KEY_FPR`].
pub fn verify_signature(file: &Path, sig: &Path, scratch: &Path) -> Result<()> {
    let keyring = scratch.join("weirdbrains-packages.gpg");
    std::fs::write(&keyring, KEYRING)?;
    let out = std::process::Command::new("gpgv")
        .arg("--keyring")
        .arg(&keyring)
        .args(["--status-fd", "1"])
        .arg(sig)
        .arg(file)
        .output()
        .context("running gpgv (install gnupg)")?;
    let status = String::from_utf8_lossy(&out.stdout);
    match valid_signer(&status) {
        Some(f) if out.status.success() && f.eq_ignore_ascii_case(KEY_FPR) => Ok(()),
        Some(f) => bail!("{} is signed by {f}, not the WeirdBrains package key {KEY_FPR}", file.display()),
        None => bail!("{}: no good signature by the WeirdBrains package key", file.display()),
    }
}

/// The helper's settings ([`CONFIG`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelperConfig {
    /// The TAUR server.
    pub server: String,
    /// The account whose ymird asks (owns [`HELPER_DIR`]).
    pub user: String,
}

/// What the helper did last ([`STATUS`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelperStatus {
    /// Unix seconds.
    pub at: u64,
    pub ok: bool,
    /// One line.
    pub result: String,
    /// The package version installed afterwards.
    #[serde(default)]
    pub installed: Option<String>,
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Whether the helper is set up on this machine.
pub fn helper_installed(dir: &Path) -> bool {
    Path::new(CONFIG).is_file() && dir.is_dir()
}

pub fn read_status(dir: &Path) -> Option<HelperStatus> {
    serde_json::from_slice(&std::fs::read(dir.join(STATUS)).ok()?).ok()
}

fn write_status(dir: &Path, s: &HelperStatus) -> Result<()> {
    let p = dir.join(STATUS);
    let tmp = dir.join(".status.tmp");
    let _ = std::fs::remove_file(&tmp);
    std::fs::write(&tmp, serde_json::to_vec(s)?)?;
    std::fs::rename(&tmp, &p)?;
    Ok(())
}

/// ymird's side: asks the helper to upgrade (or with `rollback`, to undo its last upgrade) and
/// waits (up to `wait`) for its answer.
pub async fn request_helper(dir: &Path, rollback: bool, wait: Duration) -> Result<HelperStatus> {
    let asked = now_secs();
    std::fs::write(dir.join(REQUEST), if rollback { "rollback\n".to_string() } else { format!("{asked}\n") })
        .with_context(|| format!("writing {}", dir.join(REQUEST).display()))?;
    let deadline = std::time::Instant::now() + wait;
    loop {
        if let Some(s) = read_status(dir)
            && s.at >= asked
        {
            return Ok(s);
        }
        if std::time::Instant::now() >= deadline {
            bail!("the TAUR helper did not answer within {}s (is {UNIT}.path enabled? `systemctl status {UNIT}.path`)", wait.as_secs());
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// The helper's own record (root-owned): what it last upgraded from and to, so a rollback can
/// only go back to the version it replaced.
pub const HELPER_STATE: &str = "/var/lib/ymir-taur-helper/last.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastUpgrade {
    pub pkg: String,
    pub previous: String,
    pub installed: String,
}

/// What the request file asks: `rollback` (undo the last upgrade) or anything else (upgrade).
pub fn wants_rollback(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(REQUEST)).is_ok_and(|t| t.trim() == "rollback")
}

/// The root side (`ymirctl update taur-apply`): upgrade the installed package if the server has
/// a newer one (or, when the request file says `rollback`, put back the version the last upgrade
/// replaced), and record the result in `dir`'s status file.
pub async fn apply(http: &reqwest::Client, cfg: &HelperConfig, dir: &Path, cache: &Path, state: &Path) -> Result<HelperStatus> {
    let r = if wants_rollback(dir) { rollback_inner(http, cache, state).await } else { apply_inner(http, cfg, cache, state).await };
    let installed = installed().ok().map(|(_, v)| v.to_string());
    let s = match &r {
        Ok(line) => HelperStatus { at: now_secs(), ok: true, result: line.clone(), installed },
        Err(e) => HelperStatus { at: now_secs(), ok: false, result: format!("failed: {e:#}"), installed },
    };
    let _ = std::fs::remove_file(dir.join(REQUEST));
    write_status(dir, &s)?;
    r.map(|_| s)
}

async fn apply_inner(http: &reqwest::Client, cfg: &HelperConfig, cache: &Path, state: &Path) -> Result<String> {
    check_server(&cfg.server)?;
    let (pkg, current) = installed()?;
    let newest = latest(http, &cfg.server, &pkg).await?;
    if newest <= current {
        return Ok(format!("{pkg} {current} is current (TAUR has {newest})"));
    }
    install_signed(http, &pkg, &newest, cache).await?;
    if let Some(parent) = state.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(state, serde_json::to_vec(&LastUpgrade { pkg: pkg.clone(), previous: current.to_string(), installed: newest.to_string() })?)?;
    Ok(format!("installed {pkg} {newest} (was {current}); signature by {KEY_FPR} checked"))
}

async fn rollback_inner(http: &reqwest::Client, cache: &Path, state: &Path) -> Result<String> {
    let last: LastUpgrade = serde_json::from_slice(&std::fs::read(state).context("no upgrade to roll back")?).context("the helper's record")?;
    let (pkg, current) = installed()?;
    if pkg != last.pkg || current.to_string() != last.installed {
        bail!("{pkg} {current} is installed, not the {} {} the last upgrade put in; nothing rolled back", last.pkg, last.installed);
    }
    let previous = ArchVersion::parse(&last.previous)?;
    install_signed(http, &pkg, &previous, cache).await?;
    let _ = std::fs::remove_file(state);
    Ok(format!("rolled back {pkg} {current} to {previous}; signature by {KEY_FPR} checked"))
}

/// Downloads `pkg` at `v` from the release, checks its signature and contents, and installs it.
async fn install_signed(http: &reqwest::Client, pkg: &str, v: &ArchVersion, cache: &Path) -> Result<()> {
    let arch = match std::env::consts::ARCH {
        a @ ("x86_64" | "aarch64") => a,
        a => bail!("no {pkg} package for {a}"),
    };
    let file = package_file(pkg, v, arch);
    let _ = std::fs::remove_dir_all(cache);
    std::fs::create_dir_all(cache)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(cache, std::fs::Permissions::from_mode(0o700))?;
    }
    let result = async {
        let pkg_path = cache.join(&file);
        // Not next to the package under the `.sig` name: pacman would check it against its own
        // keyring too, which doesn't hold the WeirdBrains key.
        let sig_path = cache.join("package.sig");
        download(http, &package_url(v, &file), &pkg_path, MAX_PACKAGE).await?;
        download(http, &package_url(v, &format!("{file}.sig")), &sig_path, 64 << 10).await?;
        verify_signature(&pkg_path, &sig_path, cache)?;
        let info = std::process::Command::new("pacman").arg("-Qip").arg(&pkg_path).output().context("pacman -Qip")?;
        if !info.status.success() {
            bail!("pacman cannot read {file}");
        }
        let (name, version) = pkginfo(&String::from_utf8_lossy(&info.stdout));
        if name.as_deref() != Some(pkg) || version.as_deref() != Some(v.to_string().as_str()) {
            bail!("{file} holds {} {}, not {pkg} {v}", name.unwrap_or_default(), version.unwrap_or_default());
        }
        let st = std::process::Command::new("pacman").args(["-U", "--noconfirm"]).arg(&pkg_path).status().context("pacman -U")?;
        if !st.success() {
            bail!("pacman -U {file} failed ({st})");
        }
        Ok(())
    }
    .await;
    let _ = std::fs::remove_dir_all(cache);
    result
}

/// A package update on trial (ymird's side, `updates/taur-trial.json`): started from `previous`,
/// running `target`, `boots` starts so far without serving. Two failed starts (or a trial that
/// isn't serving within the trial timeout) ask the helper to put `previous` back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trial {
    pub previous: String,
    pub target: String,
    #[serde(default)]
    pub boots: u32,
}

fn trial_path(paths: &crate::Paths) -> PathBuf {
    crate::update::dir(paths).join("taur-trial.json")
}
fn bad_path(paths: &crate::Paths) -> PathBuf {
    crate::update::dir(paths).join("taur-bad.json")
}

pub fn read_trial(paths: &crate::Paths) -> Option<Trial> {
    serde_json::from_slice(&std::fs::read(trial_path(paths)).ok()?).ok()
}

pub fn write_trial(paths: &crate::Paths, t: &Trial) -> Result<()> {
    std::fs::create_dir_all(crate::update::dir(paths))?;
    std::fs::write(trial_path(paths), serde_json::to_vec(t)?)?;
    Ok(())
}

pub fn clear_trial(paths: &crate::Paths) {
    let _ = std::fs::remove_file(trial_path(paths));
}

/// Package versions rolled back here (never taken again by the `taur` source).
pub fn bad(paths: &crate::Paths) -> Vec<String> {
    std::fs::read(bad_path(paths)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn mark_bad(paths: &crate::Paths, v: &str) {
    let mut b = bad(paths);
    if !b.iter().any(|x| x == v) {
        b.push(v.to_string());
    }
    if let Ok(json) = serde_json::to_vec(&b) {
        let _ = std::fs::create_dir_all(crate::update::dir(paths));
        let _ = std::fs::write(bad_path(paths), json);
    }
}

/// What a start of ymird does with a package trial.
#[derive(Debug, PartialEq, Eq)]
pub enum TrialBoot {
    None,
    /// Counted; keep going.
    Trying(Trial),
    /// Too many failed starts: roll back.
    RollBack(Trial),
}

/// Counts this start against a package trial (call before anything that could fail).
pub fn trial_boot(paths: &crate::Paths, max_failed: u32) -> TrialBoot {
    let Some(mut t) = read_trial(paths) else { return TrialBoot::None };
    if t.boots >= max_failed {
        return TrialBoot::RollBack(t);
    }
    t.boots += 1;
    let _ = write_trial(paths, &t);
    TrialBoot::Trying(t)
}

/// `Name` and `Version` from `pacman -Qip`.
pub fn pkginfo(text: &str) -> (Option<String>, Option<String>) {
    let field = |k: &str| {
        text.lines().find_map(|l| {
            let (a, b) = l.split_once(':')?;
            (a.trim() == k).then(|| b.trim().to_string())
        })
    };
    (field("Name"), field("Version"))
}

async fn download(http: &reqwest::Client, url: &str, dest: &Path, max: u64) -> Result<()> {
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
        if n > max {
            bail!("{url}: larger than {max} bytes");
        }
        out.write_all(&chunk).await?;
    }
    out.flush().await?;
    Ok(())
}

/// The helper's units: a path unit watching the request file, and the one-shot service it starts.
pub fn units(ymirctl: &Path) -> (String, String) {
    let path = format!(
        "# Written by `ymirctl update setup-taur`. Starts {UNIT}.service when ymird asks for an update.\n\
[Unit]\n\
Description=Ymir TAUR update requests\n\
\n\
[Path]\n\
PathModified={HELPER_DIR}/{REQUEST}\n\
Unit={UNIT}.service\n\
\n\
[Install]\n\
WantedBy=multi-user.target\n"
    );
    let service = format!(
        "# Written by `ymirctl update setup-taur`. Upgrades ymir-bin/ymir-cuda-bin from the TAUR server in\n\
# {CONFIG}, installing only a release package signed by the WeirdBrains key {KEY_FPR}.\n\
[Unit]\n\
Description=Ymir TAUR upgrade (signed packages only)\n\
After=network-online.target\n\
Wants=network-online.target\n\
\n\
[Service]\n\
Type=oneshot\n\
ExecStart={} update taur-apply\n\
TimeoutStartSec=30min\n\
PrivateTmp=yes\n\
ProtectHome=yes\n\
ProtectKernelTunables=yes\n\
ProtectKernelModules=yes\n\
ProtectControlGroups=yes\n\
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6\n\
RestrictSUIDSGID=yes\n\
LockPersonality=yes\n",
        ymirctl.display()
    );
    (path, service)
}

/// What `setup-taur` writes, for a dry run and for the real one.
pub struct Setup {
    pub files: Vec<(PathBuf, String)>,
}

pub fn setup_plan(cfg: &HelperConfig, ymirctl: &Path) -> Result<Setup> {
    if !ymirctl.is_absolute() {
        bail!("{}: the helper runs ymirctl by its absolute path", ymirctl.display());
    }
    check_server(&cfg.server)?;
    if cfg.user.is_empty() || cfg.user == "root" || !cfg.user.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) {
        bail!("--user {:?}: the (non-root) account that runs ymird", cfg.user);
    }
    let (path, service) = units(ymirctl);
    Ok(Setup {
        files: vec![
            (PathBuf::from(CONFIG), toml::to_string(cfg)?),
            (PathBuf::from(format!("/etc/systemd/system/{UNIT}.path")), path),
            (PathBuf::from(format!("/etc/systemd/system/{UNIT}.service")), service),
        ],
    })
}

pub fn read_config() -> Result<HelperConfig> {
    let text = std::fs::read_to_string(CONFIG).with_context(|| format!("reading {CONFIG} (run `sudo ymirctl update setup-taur`)"))?;
    let c: HelperConfig = toml::from_str(&text).with_context(|| CONFIG.to_string())?;
    check_server(&c.server)?;
    Ok(c)
}

/// The helper directory, for ymird and the helper.
pub fn helper_dir() -> PathBuf {
    std::env::var_os("YMIR_TAUR_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(HELPER_DIR))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_like_vercmp_for_ymir() {
        let v = |s| ArchVersion::parse(s).unwrap();
        assert!(v("0.25.0-1") > v("0.24.0-1"));
        assert!(v("0.24.0-2") > v("0.24.0-1"));
        assert!(v("0.24.10-1") > v("0.24.9-3"));
        assert_eq!(v("0.24.0-1").to_string(), "0.24.0-1");
        assert!(ArchVersion::parse("1:0.24.0-1").is_err());
        assert!(ArchVersion::parse("0.24.0").is_err());
    }

    #[test]
    fn rpc_info_is_read() {
        let body = br#"{"resultcount":1,"results":[{"Name":"ymir-bin","Version":"0.25.0-1","URLPath":"/x"}],"type":"multiinfo","version":5}"#;
        assert_eq!(parse_info(body, "ymir-bin").unwrap().to_string(), "0.25.0-1");
        assert!(parse_info(body, "ymir-cuda-bin").is_err());
        assert_eq!(info_url("https://pkg.taur.weirdbrains.com/", "ymir-bin"), "https://pkg.taur.weirdbrains.com/rpc/v5/info?arg[]=ymir-bin");
    }

    #[test]
    fn servers_must_be_https() {
        check_server(DEFAULT_SERVER).unwrap();
        check_server("http://127.0.0.1:8080").unwrap();
        assert!(check_server("http://pkg.taur.weirdbrains.com").is_err());
        assert!(check_server("ftp://x").is_err());
    }

    #[test]
    fn package_names_and_urls() {
        let v = ArchVersion::parse("0.25.0-1").unwrap();
        let f = package_file("ymir-cuda-bin", &v, "x86_64");
        assert_eq!(f, "ymir-cuda-bin-0.25.0-1-x86_64.pkg.tar.zst");
        assert_eq!(package_url(&v, &f), format!("{RELEASES}/v0.25.0/{f}"));
    }

    #[test]
    fn the_signer_is_the_primary_key() {
        let s = "[GNUPG:] NEWSIG\n[GNUPG:] GOODSIG EBB13A175E6D2B42 WeirdBrains\n[GNUPG:] VALIDSIG AAAA 2026-11-29 1795956659 0 4 0 22 10 00 E05FF9A93D096A3B2EC58E59EBB13A175E6D2B42\n";
        assert_eq!(valid_signer(s).as_deref(), Some(KEY_FPR));
        assert_eq!(valid_signer("[GNUPG:] BADSIG X\n"), None);
    }

    #[test]
    fn pacman_qip_fields() {
        let t = "Name            : ymir-bin\nVersion         : 0.25.0-1\nDescription     : x: y\n";
        assert_eq!(pkginfo(t), (Some("ymir-bin".into()), Some("0.25.0-1".into())));
    }

    #[test]
    fn the_keyring_is_the_pinned_key() {
        // A binary OpenPGP public key packet (tag 6), small: the public part only.
        assert!(KEYRING.len() < 1024 && KEYRING[0] == 0x98, "{:x}", KEYRING[0]);
        let id = hex::decode(&KEY_FPR[24..]).unwrap();
        assert!(KEYRING.windows(8).any(|w| w == id.as_slice()), "the key id is in the signature packet");
    }

    #[test]
    fn package_trials_count_starts_then_roll_back() {
        let t = tempfile::tempdir().unwrap();
        let paths = crate::Paths::new(t.path().to_path_buf());
        assert_eq!(trial_boot(&paths, 2), TrialBoot::None);
        write_trial(&paths, &Trial { previous: "0.24.0-1".into(), target: "0.25.0-1".into(), boots: 0 }).unwrap();
        assert!(matches!(trial_boot(&paths, 2), TrialBoot::Trying(Trial { boots: 1, .. })));
        assert!(matches!(trial_boot(&paths, 2), TrialBoot::Trying(Trial { boots: 2, .. })));
        assert!(matches!(trial_boot(&paths, 2), TrialBoot::RollBack(_)));
        mark_bad(&paths, "0.25.0-1");
        mark_bad(&paths, "0.25.0-1");
        assert_eq!(bad(&paths), vec!["0.25.0-1".to_string()]);
        clear_trial(&paths);
        assert!(read_trial(&paths).is_none());
        let d = t.path().join("helper");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(REQUEST), "rollback\n").unwrap();
        assert!(wants_rollback(&d));
        std::fs::write(d.join(REQUEST), "1795960000\n").unwrap();
        assert!(!wants_rollback(&d));
    }

    #[test]
    #[cfg(unix)] // Arch only; `/usr/bin/ymirctl` is not an absolute path on Windows.
    fn setup_refuses_root_and_odd_users() {
        let c = |u: &str| HelperConfig { server: DEFAULT_SERVER.into(), user: u.into() };
        assert!(setup_plan(&c("root"), Path::new("/usr/bin/ymirctl")).is_err());
        assert!(setup_plan(&c("a b"), Path::new("/usr/bin/ymirctl")).is_err());
        let s = setup_plan(&c("m3"), Path::new("/usr/bin/ymirctl")).unwrap();
        assert_eq!(s.files.len(), 3);
        assert!(s.files[2].1.contains("ExecStart=/usr/bin/ymirctl update taur-apply"));
        assert!(s.files[1].1.contains("PathModified=/var/lib/ymir-taur/request"));
    }
}
