//! Self-update across restarts, in one process: a feed on 127.0.0.1 serving signed bundles, and
//! a stand-in for the service manager plus `ymirctl update boot` that starts each node's daemon
//! again when it exits for an update. A bundle's `ymird` is a text file naming its version (or
//! `broken`, a release whose daemon dies before it serves); the stand-in starts the daemon with
//! that version through the same `ymir_core::lifecycle` steps `ymird` runs.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use semver::Version;
use weirdnet_update::envelope::Domain;
use weirdnet_update::{Delegation, Root, Signed, SigningKey, Timestamp};
use ymir_core::daemon::DaemonOptions;
use ymir_core::lifecycle::{self, Exit};
use ymir_core::update::{Boot, Updater};
use ymir_core::{Daemon, NodeConfig, Paths};

/// An update org (test keys): its pin, its first root (bytes and a file) and its release key.
pub struct Org {
    pub pin: String,
    pub root: Vec<u8>,
    pub root_file: PathBuf,
    pub release: SigningKey,
}

pub fn org(dir: &Path, seed: u8) -> Org {
    let (r, release) = (SigningKey::from_seed(&[seed; 32]), SigningKey::from_seed(&[seed.wrapping_add(100); 32]));
    let root = Root {
        version: 1,
        org: "weirdbrains".into(),
        keys: vec![r.public()],
        threshold: 1,
        release: vec![Delegation::any(release.public())],
        release_threshold: 1,
        timestamp: vec![],
        timestamp_threshold: 0,
        expires: None,
    };
    let bytes = Signed::sign(Domain::Root, &root, &[&r]).unwrap().to_bytes().unwrap();
    let root_file = dir.join(format!("root-{seed}.env"));
    std::fs::write(&root_file, &bytes).unwrap();
    Org { pin: root.pin().to_string(), root: bytes, root_file, release }
}

/// A feed's release: `version`'s bundle for this machine, signed by `org`; `broken` makes its
/// daemon die before it serves. Returns the asset name and the .tar.gz.
pub fn release(dir: &Path, org: &Org, version: &str, broken: bool) -> (String, Vec<u8>) {
    let v = Version::parse(version).unwrap();
    let name = ymir_core::autoupdate::asset_name(false, &v).unwrap();
    let top = name.trim_end_matches(".tar.gz").to_string();
    let b = dir.join(format!("bundles-{}", org.pin)).join(&top);
    let _ = std::fs::remove_dir_all(&b);
    std::fs::create_dir_all(b.join("llama.cpp")).unwrap();
    std::fs::write(b.join("ymird"), if broken { "broken".to_string() } else { format!("ymird {version}") }).unwrap();
    std::fs::write(b.join("llama.cpp/engine.toml"), b"variant = \"default\"\n").unwrap();
    let (platform, arch) = ymir_core::update::this_target().unwrap();
    let spec = ymir_core::update_publish::BundleSpec {
        version: v.clone(),
        seq: ymir_core::update_publish::seq_for(&v).unwrap(),
        platform,
        arch,
        notes: String::new(),
        valid_secs: 86_400,
    };
    ymir_core::update_publish::sign_bundle(&b, &org.release, &org.root, None, &spec, Timestamp::now()).unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    {
        let mut t = tar::Builder::new(&mut gz);
        t.append_dir_all(&top, &b).unwrap();
        t.finish().unwrap();
    }
    (name, gz.finish().unwrap())
}

/// A GitHub-style feed on 127.0.0.1: `/latest` names what [`Feed::offer`] last set.
/// What the feed offers: the version, the asset name and its bytes.
type Offer = (String, String, Vec<u8>);

#[derive(Clone)]
pub struct Feed {
    pub url: String,
    current: Arc<Mutex<Option<Offer>>>,
}

impl Feed {
    pub async fn start() -> Self {
        use axum::extract::{Path as P, State};
        use axum::routing::get;
        type Cur = Arc<Mutex<Option<Offer>>>;
        let current: Cur = Arc::new(Mutex::new(None));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let b = base.clone();
        let app = axum::Router::new()
            .route(
                "/latest",
                get(move |State(c): State<Cur>| {
                    let base = b.clone();
                    async move {
                        let c = c.lock().unwrap().clone();
                        match c {
                            Some((tag, name, body)) => axum::Json(serde_json::json!({
                                "tag_name": tag,
                                "assets": [{"name": name, "browser_download_url": format!("{base}/dl/{name}"), "size": body.len()}],
                            })),
                            None => axum::Json(serde_json::json!({"tag_name": "v0.0.1", "assets": []})),
                        }
                    }
                }),
            )
            .route(
                "/dl/{name}",
                get(|State(c): State<Cur>, P(_name): P<String>| async move { c.lock().unwrap().as_ref().map(|x| x.2.clone()).unwrap_or_default() }),
            )
            .with_state(current.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { url: format!("{base}/latest"), current }
    }

    pub fn offer(&self, version: &str, (name, body): (String, Vec<u8>)) {
        *self.current.lock().unwrap() = Some((format!("v{version}"), name, body));
    }
}

/// What the stand-in saw, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A daemon started with this version (`trial`: a release on trial).
    Started {
        version: String,
        trial: bool,
    },
    /// A release's daemon died before it served.
    Crashed {
        update: String,
    },
    RolledBack {
        update: String,
    },
    /// Exited for a restart (drained).
    Restarting,
}

/// A node run by the stand-in: it starts the daemon again after each restart until stopped.
pub struct Supervised {
    pub paths: Paths,
    pub events: Arc<Mutex<Vec<Event>>>,
    stop: tokio::sync::watch::Sender<bool>,
    task: tokio::task::JoinHandle<Result<()>>,
}

impl Supervised {
    /// Runs the node at `home` (its node.toml) as installed version `installed`.
    pub fn start(home: &Path, installed: &str) -> Self {
        let paths = Paths::new(home);
        let events = Arc::new(Mutex::new(Vec::new()));
        let (stop, stop_rx) = tokio::sync::watch::channel(false);
        let installed = Version::parse(installed).unwrap();
        let exe = home.join("installed/ymird");
        let (p, ev) = (paths.clone(), events.clone());
        let task = tokio::spawn(async move {
            let say = |e: Event| ev.lock().unwrap().push(e);
            loop {
                if *stop_rx.borrow() {
                    return Ok(());
                }
                // `ymirctl update boot`: which binary runs, counting a trial's start.
                let boot = Updater::open(&p, Timestamp::now())?.boot()?;
                let (version, bin, trial, id) = match boot {
                    Boot::Run { id, path, trial } => (std::fs::read_to_string(&path)?, path, trial, Some(id)),
                    Boot::Installed => (format!("ymird {installed}"), exe.clone(), false, None),
                    Boot::RolledBack { failed, run } => {
                        say(Event::RolledBack { update: failed });
                        match run {
                            Some((id, path)) => (std::fs::read_to_string(&path)?, path, false, Some(id)),
                            None => (format!("ymird {installed}"), exe.clone(), false, None),
                        }
                    }
                };
                if version.trim() == "broken" {
                    say(Event::Crashed { update: id.unwrap_or_default() });
                    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                    continue;
                }
                let version = Version::parse(version.trim().trim_start_matches("ymird ").trim())?;
                lifecycle::before_start(&p, &version, &bin, 2);
                let cfg = NodeConfig::load(&p.config())?;
                let update = cfg.update.clone();
                let opts = DaemonOptions { version: version.clone(), exe: bin, managed: Some(true), voice_keys: None };
                let daemon = Daemon::start_with(cfg, p.clone(), p.config(), opts).await?;
                lifecycle::after_start(&p);
                say(Event::Started { version: version.to_string(), trial });
                let mut rx = stop_rx.clone();
                let stopped = async move {
                    let _ = rx.wait_for(|s| *s).await;
                };
                match lifecycle::serve_until_exit(daemon, &update, stopped).await {
                    Exit::Restart => say(Event::Restarting),
                    Exit::Stop => return Ok(()),
                }
            }
        });
        Self { paths, events, stop, task }
    }

    pub fn events(&self) -> Vec<Event> {
        self.events.lock().unwrap().clone()
    }

    /// The version the running daemon reports, if it answers.
    pub async fn version(&self) -> Option<String> {
        let r = ymir_core::control::request(&self.paths.socket(), &ymir_core::control::ControlRequest::Status).await.ok()?;
        r.status.map(|s| s.version)
    }

    pub async fn stop(self) -> Result<()> {
        let _ = self.stop.send(true);
        self.task.await?
    }
}

/// Appends `[update]` settings to a home's node.toml.
pub fn update_section(home: &Path, feed: &str, extra: &str) {
    let p = home.join("node.toml");
    let mut t = std::fs::read_to_string(&p).unwrap();
    t.push_str(&format!("[update]\nauto = false\nfeed = \"{feed}\"\ngrace = \"60s\"\n{extra}"));
    std::fs::write(&p, t).unwrap();
}
