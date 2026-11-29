//! `/ymir/update/1`: updates across the pool (`ymirctl update pool`). Each node serves its own
//! update state to the owner's linked devices (narrowed by `[update] pool_callers`):
//!
//! - `status`: the version running, the update source, what is staged, on trial, good or
//!   rolled back, and the last check.
//! - `check`: the newest version the node's source offers (nothing is staged or installed).
//! - `now`: what `ymirctl update now` does on that node (stage a bundle or have the TAUR helper
//!   install the package, then drain and restart into it on trial), with an optional org root to
//!   pin first when the node has none. A pinned root is never replaced, and a different pin is
//!   refused.
//!
//! The asking side runs every node at once (`ymirctl update pool`): each node's update has its
//! own trial and rolls itself back if its new version doesn't serve; the asker only watches.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use weirdnet_agent::remote::{Authorize, Caller, Channel, Dialer, RemoteError};
use weirdnet_agent::serve::{channel, stream_limits};
use weirdnet_net::node::{Message, Node};
use weirdnet_update::Timestamp;
use weirdnet_update::health::HealthState;

use crate::autoupdate::{Available, UpdateControl};
use crate::update::{self, Updater};

/// Ymir's protocol for updates on Weirdnet.
pub const UPDATE_PROTOCOL: &str = "/ymir/update/1";

/// The org root to pin on a node that has none.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinRoot {
    /// The root fingerprint (hex).
    pub pin: String,
    /// The first signed root (`Signed::to_bytes`).
    pub root: Vec<u8>,
}

/// What to do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Status,
    Check,
    Now {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pin: Option<PinRoot>,
        #[serde(default = "yes")]
        restart: bool,
    },
}

fn yes() -> bool {
    true
}

/// A request on [`UPDATE_PROTOCOL`] (JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    /// The caller's certificate, when the transport doesn't carry it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cert: Option<Vec<u8>>,
    pub op: Op,
}

/// A node's update state.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NodeUpdate {
    pub node: String,
    /// The ymird version running.
    pub version: String,
    /// `bundle` or `taur`.
    pub source: String,
    /// Whether an update root is pinned (bundle source).
    pub trusted: bool,
    /// The good release's version, when one runs (bundle source).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub good: Option<String>,
    /// A version staged or on trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<String>,
    /// Whether the running version is on trial.
    pub trial: bool,
    /// Versions rolled back here.
    #[serde(default)]
    pub rolled_back: Vec<String>,
    /// The last check or update, one line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<String>,
    /// Draining to restart into an update.
    pub restarting: bool,
}

/// What `now` did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NowReply {
    pub line: String,
    /// The version it is moving to, when it staged or installed one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    pub restarting: bool,
    /// Set when this request pinned the root.
    #[serde(default)]
    pub pinned: bool,
    /// The version running when asked.
    pub before: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reply", rename_all = "snake_case")]
pub enum Reply {
    Status(NodeUpdate),
    Check(Available),
    Now(NowReply),
    Failed { message: String },
}

/// A node's side: answers from its [`UpdateControl`].
pub struct UpdateService {
    name: String,
    ctl: Arc<UpdateControl>,
    auth: Option<Arc<dyn Authorize>>,
    started: std::time::SystemTime,
}

impl UpdateService {
    pub fn new(name: impl Into<String>, ctl: Arc<UpdateControl>) -> Self {
        Self { name: name.into(), ctl, auth: None, started: std::time::SystemTime::now() }
    }

    /// The ymird version running here.
    pub fn running(&self) -> String {
        self.ctl.running.to_string()
    }

    /// `ymirctl server restart`: drain and exit for the service manager to start ymird again.
    pub fn restart(&self) -> Result<String> {
        if let Some(why) = self.ctl.service_blocker() {
            bail!("not restarting: {why}; restart it yourself");
        }
        self.ctl.request_restart(false);
        Ok("draining, then restarting (the service manager starts ymird again)".into())
    }

    /// When this daemon started (seconds since the Unix epoch).
    pub fn started_unix(&self) -> u64 {
        self.started.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or_default()
    }

    /// A service for `paths` with the default `[update]` settings (tests and tools).
    pub fn for_home(name: impl Into<String>, paths: crate::Paths) -> Arc<Self> {
        let v = semver::Version::parse(env!("CARGO_PKG_VERSION")).expect("semver");
        Arc::new(Self::new(name, UpdateControl::new(paths, crate::autoupdate::UpdateSection::default(), v)))
    }

    pub fn with_auth(mut self, auth: Arc<dyn Authorize>) -> Self {
        self.auth = Some(auth);
        self
    }

    pub async fn serve(&self, mut ch: Channel, caller: Caller) -> Result<(), RemoteError> {
        let Some(req) = ch.recv::<Request>().await? else { return Ok(()) };
        let caller = match (caller.cert_bytes.is_some(), req.cert.clone()) {
            (false, Some(cert)) => caller.with_cert(cert),
            _ => caller,
        };
        if let Some(auth) = &self.auth
            && let Err(e) = auth.authorize(&caller)
        {
            let message = format!("refused: only the owner's linked devices allowed by [update] pool_callers may update this node ({e})");
            return ch.send(&Reply::Failed { message }).await;
        }
        tracing::info!(caller = %caller.peer, op = ?std::mem::discriminant(&req.op), "update request over Weirdnet");
        ch.send(&self.handle(&req.op).await).await
    }

    /// Answers `op` (the local control socket uses this too).
    pub async fn handle(&self, op: &Op) -> Reply {
        let r = match op {
            Op::Status => status(&self.name, &self.ctl).map(Reply::Status),
            Op::Check => self.ctl.available().await.map(Reply::Check),
            Op::Now { pin, restart } => self.now(pin.as_ref(), *restart).await.map(Reply::Now),
        };
        r.unwrap_or_else(|e| Reply::Failed { message: format!("{e:#}") })
    }

    async fn now(&self, pin: Option<&PinRoot>, restart: bool) -> Result<NowReply> {
        let pinned = match pin {
            Some(p) => pin_if_missing(&self.ctl.paths, p)?,
            None => false,
        };
        let n = self.ctl.update_now(restart).await?;
        Ok(NowReply { line: n.line, target: n.target, restarting: n.restarting, pinned, before: self.ctl.running.to_string() })
    }
}

/// Pins `p` when no root is pinned; the same pin again is fine; a different one is refused (a
/// pinned root is never replaced over the network). Returns whether it pinned.
pub fn pin_if_missing(paths: &crate::Paths, p: &PinRoot) -> Result<bool> {
    let mut u = Updater::open(paths, Timestamp::now())?;
    match u.pin() {
        Some(have) if have.to_string().eq_ignore_ascii_case(p.pin.trim()) => Ok(false),
        Some(have) => {
            bail!("this node is pinned to {have}, not {}; a pinned root is never replaced (remove it on the node itself to start over)", p.pin)
        }
        None => {
            u.trust(p.pin.trim(), &p.root, Timestamp::now())?;
            Ok(true)
        }
    }
}

/// This node's update state.
pub fn status(name: &str, ctl: &UpdateControl) -> Result<NodeUpdate> {
    let u = Updater::open(&ctl.paths, Timestamp::now())?;
    let s = u.status();
    let mut n = NodeUpdate {
        node: name.to_string(),
        version: ctl.running.to_string(),
        source: ctl.cfg.source.clone(),
        trusted: s.trusted,
        good: s.good.as_deref().and_then(update::id_version).map(|v| v.to_string()),
        last: crate::autoupdate::last_check(&ctl.paths).map(|c| c.result),
        restarting: ctl.restart_pending(),
        ..Default::default()
    };
    match &s.health {
        HealthState::Staged { update_id } => n.pending = update::id_version(update_id).map(|v| v.to_string()),
        HealthState::Trial { update_id, .. } => {
            n.pending = update::id_version(update_id).map(|v| v.to_string());
            n.trial = true;
        }
        _ => {}
    }
    n.rolled_back = s.bad.iter().filter_map(|id| update::id_version(id)).map(|v| v.to_string()).collect();
    if ctl.cfg.source == "taur" {
        if let Some(t) = crate::taur::read_trial(&ctl.paths) {
            n.trial = true;
            n.pending = crate::taur::ArchVersion::parse(&t.target).ok().map(|v| v.pkgver.to_string());
        }
        n.rolled_back
            .extend(crate::taur::bad(&ctl.paths).iter().filter_map(|v| crate::taur::ArchVersion::parse(v).ok()).map(|v| v.pkgver.to_string()));
    }
    Ok(n)
}

pub struct UpdateServer {
    task: tokio::task::JoinHandle<()>,
}

impl UpdateServer {
    pub fn start<Q: Message, R: Message>(node: &Arc<Node<Q, R>>, service: Arc<UpdateService>) -> Result<Self, RemoteError> {
        let mut limits = stream_limits();
        limits.max_streams = 8;
        let mut incoming = node.accept_streams(UPDATE_PROTOCOL, limits).map_err(|e| RemoteError::Failed { message: e.to_string() })?;
        let task = tokio::spawn(async move {
            while let Some(stream) = futures::StreamExt::next(&mut incoming).await {
                let caller = Caller::new(stream.peer().to_string());
                let svc = service.clone();
                tokio::spawn(async move {
                    let _ = svc.serve(channel(stream), caller).await;
                });
            }
        });
        Ok(Self { task })
    }
}

impl Drop for UpdateServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Asks other nodes.
pub struct UpdateClient {
    dialer: Arc<dyn Dialer>,
    cert: Option<Vec<u8>>,
}

impl UpdateClient {
    pub fn new(dialer: Arc<dyn Dialer>, cert: Option<Vec<u8>>) -> Self {
        Self { dialer, cert }
    }

    /// `op` on `peer`; `label` names it in errors.
    pub async fn request(&self, peer: &str, label: &str, op: Op) -> Result<Reply> {
        let req = Request { cert: self.cert.clone(), op };
        let explain = |e: RemoteError| match e {
            RemoteError::Unsupported { .. } | RemoteError::Protocol { .. } => {
                anyhow!("{label} runs no ymird with {UPDATE_PROTOCOL} (older than 0.25.0, or not a Ymir node)")
            }
            e => anyhow!("{label}: {e}"),
        };
        let mut ch = self.dialer.open(peer, UPDATE_PROTOCOL).await.map_err(explain)?;
        ch.send(&req).await.map_err(explain)?;
        match ch.recv::<Reply>().await {
            Ok(Some(r)) => Ok(r),
            Ok(None) => Err(anyhow!("{label} closed the stream")),
            Err(e) => Err(explain(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_and_replies_round_trip_as_json() {
        let r = Request { cert: None, op: Op::Now { pin: Some(PinRoot { pin: "ab".into(), root: vec![1, 2] }), restart: true } };
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains(r#""op":"now""#), "{s}");
        assert_eq!(serde_json::from_str::<Request>(&s).unwrap(), r);
        let bare: Request = serde_json::from_str(r#"{"op":{"op":"now"}}"#).unwrap();
        assert_eq!(bare.op, Op::Now { pin: None, restart: true });
        let reply = Reply::Status(NodeUpdate { node: "a".into(), version: "0.25.0".into(), ..Default::default() });
        let s = serde_json::to_string(&reply).unwrap();
        assert_eq!(serde_json::from_str::<Reply>(&s).unwrap(), reply);
    }
}
