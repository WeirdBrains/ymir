//! This device's place in the user's Weirdnet: the user identity, its own node key and
//! certificate, and the linked-devices roster it shares with Morph (decision 18).
//!
//! Stored under `<state>/pool/` (0700), secrets in 0600 files: `seed` (the user key seed) on a
//! full device, or `credential.json` (the user's public key only) on a service node linked
//! cert-only (M10), `node.key`, `keys` (epoch keys), and the public `roster.json`. The layout is
//! `weirdnet_sync::Identity`'s. The OS keyring comes later, as for the bridge token.
//!
//! A cert-only (service) node holds a certificate and a user-signed service grant with its
//! roles, never the seed: it verifies, serves and syncs, but cannot link, approve or revoke
//! devices. An inference node's grant lists the sync types it holds keys for; a model node's
//! is roster-only (no data keys).
//!
//! The roster is kept current by `weirdnet-sync` (`/weirdnet/sync/2`): [`Membership::tick`] runs
//! a pass against every linked device, as Morph does, so devices linked or revoked elsewhere reach
//! this node. Ymir has no synced record types yet (context sync is M5), so a pass carries the
//! roster and the key chain only.
//!
//! The pull itself (snapshot, pull every type in one session, merge back) is
//! `weirdnet_sync::pull_types_shared`.
//!
//! The op log lives in append-only CBOR segments under `oplog/` ([`crate::oplog_store`]; it was
//! `log.json`, rewritten whole on every save, through 0.28.1). After each pass the live log is
//! pruned ([`prune`]): superseded entries of the whole-record types become stubs and the segments
//! holding them are rewritten.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use weirdnet_net::user::NodeCert;
use weirdnet_net::{Keypair, Multiaddr, Node, PeerId, PublicKey, WEIRDNET};
use weirdnet_sync::{Device, DeviceClass, EpochKeys, LinkBundle, LogEntry, LogPage, RecordOptions, RecordValue, Roster, SyncState};

use crate::oplog_store::SegmentStore;

pub mod prune;
pub use prune::Pruned;

/// The sync type Ymir announces. It carries no records yet; the roster rides along with every
/// pass.
pub const SYNC_TYPE: &str = "ymir.pool";

/// The sync type of conversations (see [`crate::context`]): sealed under the roster's key, so
/// only the user's own devices can read it.
pub const CONTEXT_TYPE: &str = "ymir.context";

/// Bragi's wake cards (B4, weirdnet-push): sealed records between the user's full devices only.
/// No service grant ever lists this type, so a cert-only node can neither hold their key nor
/// receive them (see [`ServiceRole::types`] and [`Membership::service_bundle`]).
pub const WAKE_TYPE: &str = "bragi.wake";

/// The placement plan the `ymir.scheduler` lease holder publishes (M6, see [`crate::placement`]):
/// sealed like the conversations, and synced between inference nodes only (a model node's grant
/// does not list it).
pub const PLAN_TYPE: &str = "ymir.plan";

/// The owner's stored cloned voices (SV3, see [`crate::voices::replica`]): sealed records between inference
/// nodes that hold a voice store. A service grant lists it for the inference role only (a model node's does
/// not), so a model node can neither hold its key nor receive a clip. A cert-only inference node linked before
/// 0.28 has no such type in its grant until it is linked again.
pub const VOICES_TYPE: &str = "ymir.voices";

/// The role a service grant gives an inference node (`ymir.inference`).
pub const ROLE_INFERENCE: &str = "ymir.inference";

/// The role a service grant gives a model node (`ymir.model`).
pub const ROLE_MODEL: &str = "ymir.model";
/// The synced training jobs (P3b): unsealed records, which a cert-only model node holds the
/// per-type key for (weirdnet-sync 0.8.3), never the epoch key that opens `ymir.context`.
pub const TRAIN_TYPE: &str = crate::train_job::JOB_KIND;
/// Where a model node keeps its lease voter's terms (`Voter::export`), written before each grant.
const VOTER_FILE: &str = "voter.cbor";

/// `credential.json` on a service node: the user's public key (protobuf, hex), as
/// `weirdnet_sync::Identity` writes it.
const CREDENTIAL: &str = "credential.json";

#[derive(Serialize, Deserialize)]
struct Credential {
    user_key: String,
}

/// What a cert-only link makes of a node: an inference node holds the pool's and the
/// conversations' keys; a model node holds no data keys (roster only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceRole {
    Inference,
    Model,
}

impl ServiceRole {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "inference" => Ok(Self::Inference),
            "model" => Ok(Self::Model),
            other => bail!("unknown service role {other:?} (inference or model)"),
        }
    }

    /// The roles its grant carries.
    pub fn roles(self) -> Vec<String> {
        match self {
            Self::Inference => vec![ROLE_INFERENCE.to_string()],
            Self::Model => vec![ROLE_MODEL.to_string()],
        }
    }

    /// The sync types its grant lets it hold keys for: an inference node the pool and context
    /// records, a model node the pool and the training jobs (never the context). Since
    /// weirdnet-sync 0.8.3 a device is refused (`type-not-granted`) for any type it syncs that
    /// its grant does not list, so the pool must be here for both.
    pub fn types(self) -> Vec<String> {
        match self {
            Self::Inference => vec![SYNC_TYPE.to_string(), CONTEXT_TYPE.to_string(), PLAN_TYPE.to_string(), VOICES_TYPE.to_string()],
            Self::Model => vec![SYNC_TYPE.to_string(), TRAIN_TYPE.to_string()],
        }
    }
}

/// What a cert-only device syncs: the pool and every type its grant holds keys for (the
/// context for an inference node, the training jobs for a model node). Since weirdnet-sync
/// 0.8.3 a peer sends only the types both sides list, so a granted type left off here never
/// arrives.
fn service_types(bundle: &LinkBundle) -> Vec<String> {
    let mut types = vec![SYNC_TYPE.to_string()];
    for t in &bundle.grant.types {
        if !types.contains(t) {
            types.push(t.clone());
        }
    }
    types
}

/// Overwrites `path` with zeros, syncs it and deletes it. Gone is gone only as far as the
/// filesystem allows (copy-on-write filesystems and backups may keep the old blocks).
fn shred(path: &Path) -> Result<()> {
    let len = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?.len() as usize;
    {
        let mut f = std::fs::OpenOptions::new().write(true).open(path).with_context(|| format!("opening {}", path.display()))?;
        f.write_all(&vec![0u8; len])?;
        f.sync_all()?;
    }
    std::fs::remove_file(path).with_context(|| format!("deleting {}", path.display()))
}

/// What a link transfer carries besides the identity: the roster, in Morph's format, so a Morph
/// device and a Ymir node can link each other.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LinkSettings {
    #[serde(default)]
    pub roster: Roster,
    /// Where the user's other devices can be dialed (`/ip4/…/tcp/…/p2p/PEER`), from the device
    /// that sent the link: a device on another network (no mDNS, no DHT) finds the nodes this way.
    /// Bragi sends and reads the same field; older senders leave it out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peers: Vec<String>,
}

impl LinkSettings {
    /// The `peers` a link transfer's settings carry (none when it has no such field or isn't JSON).
    pub fn peers_in(settings: &str) -> Vec<String> {
        serde_json::from_str::<LinkSettings>(settings).map(|s| s.peers).unwrap_or_default()
    }
}

pub type SyncNode = Node<Vec<u8>, Vec<u8>>;

pub struct Membership {
    dir: PathBuf,
    node_key: Keypair,
    state: Arc<Mutex<SyncState>>,
    /// Whether sync passes also carry conversations (inference and app roles; a model-only
    /// node holds no conversation state).
    context_sync: std::sync::atomic::AtomicBool,
    voices_sync: std::sync::atomic::AtomicBool,
    /// Held across [`Membership::save`]: the sync loop, the control socket and link flows all
    /// save, and two saves at once must not interleave (an older snapshot written last).
    /// The op log's segments on disk ([`crate::oplog_store`]); held across a save or a prune.
    saving: Mutex<SegmentStore>,
    /// Our last `applied/<peer>` record in [`SYNC_TYPE`] (its body and when), for [`Membership::tick`].
    applied_sent: Mutex<Option<(std::time::Instant, String)>>,
    /// When each full device's wake cards were last pulled ([`WAKE_TYPE`]): every
    /// [`WAKE_PULL_EVERY`], since each type pulled is a sync session of its own.
    wake_pulled: Mutex<std::collections::HashMap<String, std::time::Instant>>,
}

/// How often a sync pass pulls a full device's wake cards.
pub const WAKE_PULL_EVERY: std::time::Duration = std::time::Duration::from_secs(120);

/// Bragi's wake cards, on a full device only (a cert-only node holds no key for them).
fn configure_wake(st: &mut SyncState) -> Result<()> {
    if !st.is_service() {
        st.configure(WAKE_TYPE, RecordOptions { sealed: true, ..Default::default() }).map_err(|e| anyhow!("wake records: {e}"))?;
    }
    Ok(())
}

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// The user key from its 32-byte seed.
fn user_from_seed(seed: &[u8]) -> Result<Keypair> {
    let mut bytes: [u8; 32] = seed.try_into().map_err(|_| anyhow!("the identity seed is not 32 bytes"))?;
    let key = Keypair::ed25519_from_bytes(&mut bytes).map_err(|e| anyhow!("identity seed: {e}"))?;
    Ok(key)
}

pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    // A temporary name of its own per write: two writers of one file sharing `x.tmp` would
    // rename it away from each other ("writing x: No such file or directory", seen in p2).
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.{}.{n}.tmp", std::process::id()));
    {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

/// Reloads the op log from its segments ([`crate::oplog_store`], importing `log.json` once),
/// so our own sequence numbers carry on and conversations survive a restart, and restores the
/// pruning watermark.
fn load_log(dir: &Path, st: &mut SyncState) -> Result<SegmentStore> {
    let (store, loaded) = SegmentStore::open(dir)?;
    let mut by_node: std::collections::BTreeMap<String, Vec<LogEntry>> = Default::default();
    for e in loaded.entries {
        by_node.entry(e.node_id.0.clone()).or_default().push(e);
    }
    for (node, ops) in by_node {
        let (from_seq, to_seq) = (ops.iter().map(|e| e.seq).min().unwrap_or(0), ops.iter().map(|e| e.seq).max().unwrap_or(0));
        let node_id = weirdnet_sync::NodeId::new(node);
        st.log.integrate(&LogPage { node_id: node_id.clone(), from_seq, to_seq, ops });
        let c = st.log.contiguous(&node_id);
        st.log.set_cursor(&node_id, c);
    }
    st.log.set_compaction(loaded.compaction);
    Ok(store)
}

/// The stored voices are sealed records too, and their clips (up to 30 MiB) go chunked: the record cap is a
/// little over the largest clip a node accepts (`[voices] max_reference_mib` at most 30).
fn configure_voices(st: &mut SyncState) -> Result<()> {
    let limits = weirdnet_sync::Limits { record_max: 34 * 1024 * 1024, ..Default::default() };
    st.configure(VOICES_TYPE, RecordOptions { sealed: true, limits }).map_err(|e| anyhow!("voice records: {e}"))
}

pub(crate) fn ensure_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

impl Membership {
    /// Whether `dir` holds an identity.
    pub fn exists(dir: &Path) -> bool {
        (dir.join("seed").is_file() || dir.join(CREDENTIAL).is_file()) && dir.join("node.key").is_file()
    }

    /// A new Weirdnet user identity with this device as its first node. For a Ymir cloud of its
    /// own, or tests; to join Morph's devices, link from Morph instead.
    pub fn create(dir: &Path, label: &str) -> Result<Self> {
        if Self::exists(dir) {
            bail!("{} already holds an identity", dir.display());
        }
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).map_err(|e| anyhow!("random seed: {e}"))?;
        let user = user_from_seed(&seed)?;
        let node_key = Keypair::generate_ed25519();
        let cert = Roster::self_certify(&WEIRDNET, &user, &node_key.public().to_peer_id().to_string(), label, now_ms())
            .map_err(|e| anyhow!("certifying this node: {e}"))?;
        let mut roster = Roster::new();
        roster.upsert(cert.clone());
        let m = Self::build(dir, Some(seed.to_vec()), user.public(), node_key, cert, roster, EpochKeys::default())?;
        m.save()?;
        Ok(m)
    }

    /// The identity a device link delivered: `seed`, the node certificate the existing device
    /// made for `node_key`, and its roster.
    pub fn adopt(dir: &Path, node_key: Keypair, seed: &[u8], cert: NodeCert, settings: &str) -> Result<Self> {
        if Self::exists(dir) {
            bail!("{} already holds an identity", dir.display());
        }
        let user = user_from_seed(seed)?;
        let peer = node_key.public().to_peer_id().to_string();
        if cert.peer_id != peer || cert.user_id != weirdnet_net::user::user_id(&user.public()) || !WEIRDNET.verify_cert(&user.public(), &cert) {
            bail!("the link's certificate is not for this node and identity");
        }
        let given: LinkSettings =
            if settings.trim().is_empty() { LinkSettings::default() } else { serde_json::from_str(settings).unwrap_or_default() };
        let mut roster = Roster::new();
        roster.merge(&given.roster, &user.public(), &WEIRDNET);
        roster.upsert(cert.clone());
        let m = Self::build(dir, Some(seed.to_vec()), user.public(), node_key, cert, roster, EpochKeys::default())?;
        m.save()?;
        Ok(m)
    }

    /// The identity a cert-only (service) link delivered: the user's public key (protobuf), the
    /// certificate the linking device made for `node_key`, and the sync bundle (a
    /// `weirdnet_sync::LinkBundle` with the service grant, the roster and, for an inference node,
    /// the epoch keys). No seed.
    pub fn adopt_service(dir: &Path, node_key: Keypair, user_key: &[u8], cert: NodeCert, bundle: &[u8]) -> Result<Self> {
        if Self::exists(dir) {
            bail!("{} already holds an identity", dir.display());
        }
        Self::take_service(dir, node_key, user_key, cert, bundle)
    }

    fn take_service(dir: &Path, node_key: Keypair, user_key: &[u8], cert: NodeCert, bundle: &[u8]) -> Result<Self> {
        let user_key = PublicKey::try_decode_protobuf(user_key).map_err(|e| anyhow!("user key: {e}"))?;
        if cert.user_id != weirdnet_net::user::user_id(&user_key) {
            bail!("the link's certificate is not for this identity");
        }
        let bundle = LinkBundle::from_bytes(bundle).map_err(|e| anyhow!("the link's sync bundle: {e}"))?;
        let st = SyncState::new_service(user_key, cert, &node_key, service_types(&bundle), &bundle)
            .map_err(|e| anyhow!("the cert-only link did not check out: {e}"))?;
        let m = Self::wrap(dir, node_key, st)?;
        m.save()?;
        Ok(m)
    }

    /// Moves a node that holds the seed to cert-only (M10's migration): `user_key`, `cert` and
    /// `bundle` come from a cert-only link a seed holder sent to this node's own key. The new
    /// state keeps this node's op log; then `seed` is overwritten and deleted, and
    /// `credential.json` takes its place. Refuses a link for another identity or another key.
    pub fn convert_to_service(dir: &Path, user_key: &[u8], cert: NodeCert, bundle: &[u8]) -> Result<Self> {
        let old = Self::open(dir)?.ok_or_else(|| anyhow!("{} holds no identity", dir.display()))?;
        if old.is_service() {
            bail!("this node is already cert-only");
        }
        if cert.peer_id != old.peer_id().to_string() {
            bail!("the link was made for another node key");
        }
        if cert.user_id != old.user_id() {
            bail!("the link is for another identity ({}), not this node's ({})", cert.user_id, old.user_id());
        }
        let user_key = PublicKey::try_decode_protobuf(user_key).map_err(|e| anyhow!("user key: {e}"))?;
        let bundle = LinkBundle::from_bytes(bundle).map_err(|e| anyhow!("the link's sync bundle: {e}"))?;
        let mut st = SyncState::new_service(user_key, cert, old.node_key(), service_types(&bundle), &bundle)
            .map_err(|e| anyhow!("the cert-only link did not check out: {e}"))?;
        {
            let o = old.lock();
            st.roster.merge(&o.roster, &o.user_key, &WEIRDNET);
            st.log = o.log.clone();
            st.clock = o.clock.clone();
            // Older epoch keys this node already holds stay readable for records sealed before.
            if !bundle.grant.roster_only() {
                st.keys.merge(&o.keys);
            }
        }
        let node_key = old.node_key.clone();
        drop(old);
        // credential.json first, so the directory always holds an identity.
        let m = Self::wrap(dir, node_key, st)?;
        m.save()?;
        shred(&dir.join("seed"))?;
        Ok(m)
    }

    fn wrap(dir: &Path, node_key: Keypair, mut st: SyncState) -> Result<Self> {
        ensure_dir(dir)?;
        st.configure(CONTEXT_TYPE, RecordOptions { sealed: true, ..Default::default() }).map_err(|e| anyhow!("context records: {e}"))?;
        st.configure(PLAN_TYPE, RecordOptions { sealed: true, ..Default::default() }).map_err(|e| anyhow!("plan records: {e}"))?;
        configure_voices(&mut st)?;
        configure_wake(&mut st)?;
        // The log came with `st`; the segments here are only indexed, so a save adds what they lack.
        let (store, _) = SegmentStore::open(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            node_key,
            state: Arc::new(Mutex::new(st)),
            context_sync: std::sync::atomic::AtomicBool::new(false),
            voices_sync: std::sync::atomic::AtomicBool::new(false),
            saving: Mutex::new(store),
            applied_sent: Mutex::new(None),
            wake_pulled: Mutex::default(),
        })
    }

    /// The identity stored in `dir`, if any.
    pub fn open(dir: &Path) -> Result<Option<Self>> {
        if !Self::exists(dir) {
            return Ok(None);
        }
        let seed = match std::fs::read(dir.join("seed")) {
            Ok(s) => Some(s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).context("reading the identity seed"),
        };
        let user_key = match &seed {
            Some(s) => user_from_seed(s)?.public(),
            None => {
                let c: Credential = serde_json::from_slice(&std::fs::read(dir.join(CREDENTIAL)).context("reading credential.json")?)
                    .context("reading credential.json")?;
                let bytes = hex::decode(&c.user_key).context("credential.json")?;
                PublicKey::try_decode_protobuf(&bytes).map_err(|e| anyhow!("credential.json: {e}"))?
            }
        };
        let node_key = Keypair::from_protobuf_encoding(&std::fs::read(dir.join("node.key")).context("reading the node key")?)
            .map_err(|e| anyhow!("node key: {e}"))?;
        let roster: Roster = match std::fs::read(dir.join("roster.json")) {
            Ok(b) => serde_json::from_slice(&b).context("reading roster.json")?,
            Err(_) => Roster::new(),
        };
        let keys = std::fs::read(dir.join("keys")).ok().and_then(|b| EpochKeys::import(&b).ok()).unwrap_or_default();
        let peer = node_key.public().to_peer_id().to_string();
        let cert = roster.get(&peer).cloned().ok_or_else(|| anyhow!("the roster has no certificate for this node"))?;
        Self::build(dir, seed, user_key, node_key, cert, roster, keys).map(Some)
    }

    fn build(
        dir: &Path,
        seed: Option<Vec<u8>>,
        user_key: PublicKey,
        node_key: Keypair,
        our_cert: NodeCert,
        roster: Roster,
        keys: EpochKeys,
    ) -> Result<Self> {
        ensure_dir(dir)?;
        let service = seed.is_none();
        let mut st = SyncState {
            user_id: our_cert.user_id.clone(),
            user_key,
            our_node: weirdnet_sync::NodeId::new(our_cert.peer_id.clone()),
            our_cert,
            seed,
            // The pool, and the training jobs (P3b), served to every device granted them.
            types: vec![SYNC_TYPE.to_string(), TRAIN_TYPE.to_string()],
            roster,
            log: weirdnet_sync::OpLog::new(),
            clock: None,
            device: Device::from_node_key(&node_key).ok(),
            keys,
            auto_first_rotation: !service,
            records: Default::default(),
            // A lease voter is set on model nodes for the training job board (`train_board`).
            voter: None,
        };
        st.configure(CONTEXT_TYPE, RecordOptions { sealed: true, ..Default::default() }).map_err(|e| anyhow!("context records: {e}"))?;
        st.configure(PLAN_TYPE, RecordOptions { sealed: true, ..Default::default() }).map_err(|e| anyhow!("plan records: {e}"))?;
        configure_voices(&mut st)?;
        configure_wake(&mut st)?;
        let store = load_log(dir, &mut st)?;
        st.publish_device_key(now_ms()).map_err(|e| anyhow!("device key: {e}"))?;
        st.refresh_keys();
        Ok(Self {
            dir: dir.to_path_buf(),
            node_key,
            state: Arc::new(Mutex::new(st)),
            context_sync: std::sync::atomic::AtomicBool::new(false),
            voices_sync: std::sync::atomic::AtomicBool::new(false),
            saving: Mutex::new(store),
            applied_sent: Mutex::new(None),
            wake_pulled: Mutex::default(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SyncState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Writes the roster and keys (and, the first time, the seed or credential and the node key),
    /// and appends the op log entries no segment holds yet ([`crate::oplog_store`]).
    pub fn save(&self) -> Result<()> {
        let mut store = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        ensure_dir(&self.dir)?;
        let (seed, user_key, roster, keys, fresh, compaction) = {
            let st = self.lock();
            (
                st.seed.clone(),
                st.user_key.encode_protobuf(),
                serde_json::to_vec_pretty(&st.roster)?,
                st.keys.export(),
                store.pending(&st.log),
                st.log.compaction().clone(),
            )
        };
        match &seed {
            Some(seed) if !self.dir.join("seed").is_file() => write_private(&self.dir.join("seed"), seed)?,
            Some(_) => {}
            None if !self.dir.join(CREDENTIAL).is_file() => {
                let c = serde_json::to_vec_pretty(&Credential { user_key: hex::encode(user_key) })?;
                write_private(&self.dir.join(CREDENTIAL), &c)?;
            }
            None => {}
        }
        if !self.dir.join("node.key").is_file() {
            write_private(&self.dir.join("node.key"), &self.node_key.to_protobuf_encoding().map_err(|e| anyhow!("node key: {e}"))?)?;
        }
        write_private(&self.dir.join("roster.json"), &roster)?;
        write_private(&self.dir.join("keys"), &keys)?;
        store.write_new(fresh)?;
        store.save_compaction(&compaction)?;
        if let Some((olds, ks)) = store.merge_plan() {
            let entries = self.entries_of(&ks);
            store.merge(&olds, entries)?;
        }
        Ok(())
    }

    /// The log's current entries for `keys` (stubs where pruned), in order.
    fn entries_of(&self, keys: &[(String, u64)]) -> Vec<LogEntry> {
        let st = self.lock();
        let want: std::collections::HashSet<&(String, u64)> = keys.iter().collect();
        st.log.iter().filter(|e| want.contains(&(e.node_id.0.clone(), e.seq))).cloned().collect()
    }

    /// Bytes the op log takes on disk, and its segment count.
    pub fn log_disk(&self) -> (u64, usize) {
        let s = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        (s.bytes(), s.segments())
    }

    /// One pruning run on the live log ([`prune`]): superseded entries of the whole-record
    /// types become stubs, and deleted voices go once every peer that holds them has applied
    /// the delete and it is [`weirdnet_sync::TOMBSTONE_GC_MS`] old. The segments holding a new
    /// stub are rewritten, then the watermark is saved.
    pub fn prune(&self) -> Result<Pruned> {
        self.prune_at(now_ms() as u64)
    }

    /// [`Membership::prune`] at `now_ms` (tests move the clock past the tombstone age).
    pub fn prune_at(&self, now_ms: u64) -> Result<Pruned> {
        let peers = self.voice_holders();
        let mut store = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let (out, rewrite, compaction) = {
            let mut st = self.lock();
            let out = prune::run(&mut st, &peers, now_ms);
            let segs = store.holding(&out.stubbed);
            let mut rewrite = Vec::new();
            for (n, keys) in segs {
                let want: std::collections::HashSet<(String, u64)> = keys.into_iter().collect();
                rewrite.push((n, st.log.iter().filter(|e| want.contains(&(e.node_id.0.clone(), e.seq))).cloned().collect::<Vec<_>>()));
            }
            (out, rewrite, st.log.compaction().clone())
        };
        for (n, entries) in rewrite {
            store.rewrite(&n, entries)?;
        }
        store.save_compaction(&compaction)?;
        if !out.stubbed.is_empty() {
            tracing::info!(stubs = out.stubbed.len(), bytes = out.bytes, tombstones = out.tombstones, "pruned the op log");
        }
        Ok(out)
    }

    /// The other active devices that hold the stored voices, each with what it last said it
    /// applied of them (its `applied/<peer>` record, written by itself; `None` without one).
    fn voice_holders(&self) -> Vec<(String, Option<prune::Applied>)> {
        let me = self.peer_id().to_string();
        let peers: Vec<String> = self.lock().roster.active().filter(|c| c.peer_id != me).map(|c| c.peer_id.clone()).collect();
        let holders: Vec<String> = peers.into_iter().filter(|p| self.syncs_voices_with(p)).collect();
        let st = self.lock();
        holders
            .into_iter()
            .map(|p| {
                let a = prune::applied_of(&st, &p);
                (p, a)
            })
            .collect()
    }

    /// Publishes what this node has applied of the stored voices (`applied/<peer>` in
    /// [`SYNC_TYPE`]) when it changed, at most every [`prune::APPLIED_EVERY`]: the evidence
    /// another node needs before it drops a voice's tombstone. Only a node that holds voices
    /// and has a peer to tell writes one.
    fn publish_applied(&self) {
        if !self.holds_voices() || self.voice_peers() == 0 {
            return;
        }
        let me = self.peer_id().to_string();
        let (body, ours) = {
            let st = self.lock();
            (prune::applied_now(&st), prune::applied_of(&st, &me))
        };
        let Ok(text) = serde_json::to_string(&body.types) else { return };
        let mut sent = self.applied_sent.lock().unwrap_or_else(|e| e.into_inner());
        let unchanged = ours.as_ref().is_some_and(|a| serde_json::to_string(&a.types).ok().as_deref() == Some(text.as_str()));
        let recent = sent.as_ref().is_some_and(|(at, _)| at.elapsed() < prune::APPLIED_EVERY);
        if unchanged || recent {
            return;
        }
        let Ok(bytes) = serde_json::to_vec(&body) else { return };
        match self.write_record(SYNC_TYPE, &format!("{}{me}", prune::APPLIED_PREFIX), &bytes) {
            Ok(()) => *sent = Some((std::time::Instant::now(), text)),
            Err(e) => tracing::debug!("publishing what this node applied: {e:#}"),
        }
    }

    /// Whether sync passes carry the stored voices (a node that holds a voice store).
    pub fn set_voices_sync(&self, on: bool) {
        self.voices_sync.store(on, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether sync passes carry conversations too.
    pub fn set_context_sync(&self, on: bool) {
        self.context_sync.store(on, std::sync::atomic::Ordering::SeqCst);
    }

    /// Writes one record of `typ` (sealed for [`CONTEXT_TYPE`]) and saves.
    pub fn write_record(&self, typ: &str, record_id: &str, value: &[u8]) -> Result<()> {
        {
            let mut st = self.lock();
            let mut r = st.write(now_ms() as u64, typ, record_id, value);
            // Sealing needs an epoch key. A lone device starts the chain itself; with several,
            // the first rotation comes from a sync pass once every device has published its key
            // (`weirdnet-sync` decides who starts it), so the write waits for that.
            if matches!(&r, Err(weirdnet_sync::SyncError::Refused(m)) if m == "no-epoch-key") && st.roster.active().count() == 1 {
                st.rotate(now_ms()).map_err(|e| anyhow!("starting the key chain: {e}"))?;
                r = st.write(now_ms() as u64, typ, record_id, value);
            }
            r.map_err(|e| anyhow!("writing {typ}/{record_id}: {e}"))?;
        }
        self.save()
    }

    /// Publishes the placement plan `name` while holding `lease` (weirdnet-sync 0.8
    /// `publish_plan`: refused once the lease is invalid or a newer term has published), and saves.
    pub fn publish_plan(&self, name: &str, lease: &weirdnet_sync::LeaseHandle, body: &[u8]) -> Result<weirdnet_sync::Plan> {
        let plan = {
            let mut st = self.lock();
            let mut r = st.publish_plan(now_ms() as u64, PLAN_TYPE, name, lease, body);
            // As in `write_record`: a lone device starts the key chain itself.
            if matches!(&r, Err(weirdnet_sync::SyncError::Refused(m)) if m == "no-epoch-key") && st.roster.active().count() == 1 {
                st.rotate(now_ms()).map_err(|e| anyhow!("starting the key chain: {e}"))?;
                r = st.publish_plan(now_ms() as u64, PLAN_TYPE, name, lease, body);
            }
            r.map_err(|e| anyhow!("publishing {PLAN_TYPE}/{name}: {e}"))?
        };
        self.save()?;
        Ok(plan)
    }

    /// The newest placement plan `name` signed by a device with the inference role (the only
    /// ones that stand for the scheduler lease, so the only ones that can publish).
    pub fn current_plan(&self, name: &str) -> Option<weirdnet_sync::Plan> {
        let st = self.lock();
        st.current_plan_where(PLAN_TYPE, name, |p| st.roster.has_role(p, ROLE_INFERENCE))
    }

    /// The latest value of every record of `typ` this node can read, by record id.
    pub fn records(&self, typ: &str) -> Vec<(String, Vec<u8>)> {
        let st = self.lock();
        st.latest_entries(typ)
            .into_iter()
            .filter_map(|e| match st.read(e) {
                Ok(RecordValue::Ready(v)) => Some((e.record_id.clone(), v.to_vec())),
                _ => None,
            })
            .collect()
    }

    /// The ids of the records of `typ` this node can read (no values read, so a chunked clip is not loaded).
    pub fn record_ids(&self, typ: &str) -> Vec<String> {
        let st = self.lock();
        st.latest_entries(typ).into_iter().map(|e| e.record_id.clone()).collect()
    }

    /// The latest value of one record of `typ`, when this node holds it whole.
    pub fn record(&self, typ: &str, record_id: &str) -> Option<Vec<u8>> {
        let st = self.lock();
        let e = st.latest_entries(typ).into_iter().find(|e| e.record_id == record_id)?;
        match st.read(e) {
            Ok(RecordValue::Ready(v)) => Some(v.to_vec()),
            _ => None,
        }
    }

    /// Whether this node's own grant covers the stored voices (a full device always does; a cert-only node linked
    /// before 0.28 does not until it is linked again).
    pub fn holds_voices(&self) -> bool {
        let st = self.lock();
        match st.roster.grant_of(&st.our_cert.peer_id) {
            Some(g) if g.class == DeviceClass::Service => g.types.iter().any(|t| t == VOICES_TYPE),
            _ => true,
        }
    }

    /// How many other active devices the stored voices sync with (cert-only inference nodes, and full devices).
    pub fn voice_peers(&self) -> usize {
        let me = self.peer_id().to_string();
        let peers: Vec<String> = self.lock().roster.active().filter(|c| c.peer_id != me).map(|c| c.peer_id.clone()).collect();
        peers.iter().filter(|p| self.syncs_voices_with(p)).count()
    }

    /// One pull of conversations from `peer` now (blocking), for a request that names a
    /// conversation this node doesn't hold yet. True when the pass went through.
    pub fn pull_context(&self, node: &SyncNode, peer: &str, addrs: &[Multiaddr]) -> bool {
        let Ok(peer) = PeerId::from_str(peer) else { return false };
        let out = weirdnet_sync::pull_from_shared(&self.state, node, peer, addrs, CONTEXT_TYPE);
        if out.error.is_none() {
            let _ = self.save();
        }
        out.error.is_none()
    }

    pub fn node_key(&self) -> &Keypair {
        &self.node_key
    }

    pub fn peer_id(&self) -> PeerId {
        self.node_key.public().to_peer_id()
    }

    pub fn state(&self) -> Arc<Mutex<SyncState>> {
        self.state.clone()
    }

    pub fn user_key(&self) -> PublicKey {
        self.lock().user_key.clone()
    }

    pub fn user_id(&self) -> String {
        self.lock().user_id.clone()
    }

    pub fn our_cert(&self) -> NodeCert {
        self.lock().our_cert.clone()
    }

    pub fn roster(&self) -> Roster {
        self.lock().roster.clone()
    }

    /// The roster as it is now, for the agent's `RosterAuth` and `LinkedNodes`.
    pub fn roster_view(&self) -> Arc<dyn Fn() -> Roster + Send + Sync> {
        let st = self.state.clone();
        Arc::new(move || st.lock().unwrap_or_else(|e| e.into_inner()).roster.clone())
    }

    /// The transfer payload for a device linked from here.
    pub fn link_settings(&self) -> String {
        self.link_settings_with(Vec::new())
    }

    /// [`link_settings`](Self::link_settings) with `peers`: where the new device can dial the
    /// user's other devices.
    pub fn link_settings_with(&self, peers: Vec<String>) -> String {
        serde_json::to_string(&LinkSettings { roster: self.roster(), peers }).unwrap_or_else(|_| "{}".into())
    }

    /// The seed, for a device link sent from here. A cert-only node has none.
    pub fn seed(&self) -> Result<weirdnet_net::Key32> {
        let st = self.lock();
        let seed = st.seed.as_ref().ok_or_else(|| anyhow!("this node is linked cert-only and holds no seed; link devices from one that does"))?;
        weirdnet_net::Key32::from_slice(seed).map_err(|e| anyhow!("identity seed: {e}"))
    }

    /// Whether this node is linked cert-only (no seed).
    pub fn is_service(&self) -> bool {
        self.lock().is_service()
    }

    /// The user keypair, for signing a device's certificate from here (needs the seed).
    pub fn user_keypair(&self) -> Result<Keypair> {
        let st = self.lock();
        let seed = st.seed.as_ref().ok_or_else(|| anyhow!("this node is linked cert-only and holds no seed; link devices from one that does"))?;
        user_from_seed(seed)
    }

    /// The sync bundle for a cert-only link to `peer` as `role` (signs its service grant,
    /// which joins this roster too, and rotates first if an inference node needs keys and
    /// there is no key chain yet). Needs the seed. Saves.
    pub fn service_bundle(&self, peer: &str, role: ServiceRole) -> Result<zeroize::Zeroizing<Vec<u8>>> {
        let b = {
            let mut st = self.lock();
            if st.is_service() {
                bail!("this node is linked cert-only and holds no seed; link devices from one that does");
            }
            let types = role.types();
            // Wake cards stay between full devices: a grant that lists them is a bug.
            if types.iter().any(|t| t == WAKE_TYPE) {
                bail!("a service grant must never list {WAKE_TYPE}");
            }
            st.service_bundle(peer, &role.roles(), &types, now_ms()).map_err(|e| anyhow!("the service grant: {e}"))?
        };
        self.save()?;
        b.to_bytes().map_err(|e| anyhow!("the sync bundle: {e}"))
    }

    /// Votes on the training job board's claims (`ymir.train/` leases) when this device's grant
    /// has the model role and the training jobs: limits from Ymir's job policy, terms kept in
    /// `voter.cbor` and written before each grant (so a restart never hands out a term twice).
    /// Returns whether it votes.
    pub fn enable_train_voter(&self) -> Result<bool> {
        self.enable_train_voter_with(&crate::train_job::JobPolicy::default())
    }

    /// [`Self::enable_train_voter`] with the claim and takeover limits of `p`. After a start
    /// the voter refuses for as long as its longest grant (the claim time), so a restart never
    /// grants a lease another voter may still count as held.
    pub fn enable_train_voter_with(&self, p: &crate::train_job::JobPolicy) -> Result<bool> {
        use weirdnet_sync::{Voter, Voters};
        let mut st = self.lock();
        let me = st.our_cert.peer_id.clone();
        let granted = st.roster.grant_of(&me).map(|g| g.roles.iter().any(|r| r == ROLE_MODEL) && g.types.iter().any(|t| t == TRAIN_TYPE));
        if !granted.unwrap_or(false) {
            st.set_voter(None);
            return Ok(false);
        }
        let candidates = Voters::Role(crate::train_job::JOB_ROLE.to_string());
        let path = self.dir.join(VOTER_FILE);
        let base = match std::fs::read(&path) {
            Ok(b) => Voter::import(&b, candidates).map_err(|e| anyhow!("{}: {e}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Voter::new(candidates),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let (claim, takeover) = (std::time::Duration::from_millis(p.claim_ms), std::time::Duration::from_millis(p.takeover_after_ms));
        let voter = base
            .with_max_duration(claim)
            .with_limits(format!("{TRAIN_TYPE}/"), claim, takeover)
            .with_persist(move |b| write_private(&path, b).map_err(std::io::Error::other));
        st.set_voter(Some(voter));
        Ok(true)
    }

    /// Whether this device stands for the placement scheduler's lease
    /// ([`crate::placement::SCHEDULER_LEASE`]): its user-signed grant has the inference role (a
    /// cert-only inference node). A device holding the seed normally has no such grant and does
    /// not stand.
    pub fn scheduler_candidate(&self) -> bool {
        let st = self.lock();
        st.roster.has_role(&st.our_cert.peer_id, ROLE_INFERENCE)
    }

    /// How many active devices stand for (and vote on) the scheduler lease.
    pub fn scheduler_voters(&self) -> usize {
        weirdnet_sync::Voters::Role(ROLE_INFERENCE.to_string()).resolve(&self.lock().roster).len()
    }

    /// Votes on the scheduler lease when this device is a candidate
    /// ([`Self::scheduler_candidate`]); terms kept in `voter.cbor` as for the training board
    /// (a service grant has one role, so a device never needs both voters). Returns whether it votes.
    pub fn enable_scheduler_voter(&self) -> Result<bool> {
        use weirdnet_sync::{Voter, Voters};
        if !self.scheduler_candidate() {
            return Ok(false);
        }
        let candidates = Voters::Role(ROLE_INFERENCE.to_string());
        let path = self.dir.join(VOTER_FILE);
        let base = match std::fs::read(&path) {
            Ok(b) => Voter::import(&b, candidates).map_err(|e| anyhow!("{}: {e}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Voter::new(candidates),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let voter = base.with_persist(move |b| write_private(&path, b).map_err(std::io::Error::other));
        self.lock().set_voter(Some(voter));
        Ok(true)
    }

    /// Whether the stored voices pass with `peer`: both ends hold them (a full device, or a service device whose
    /// grant lists them). A model node, or a cert-only inference node linked before the type existed, does not.
    pub(crate) fn syncs_voices_with(&self, peer: &str) -> bool {
        let st = self.lock();
        let holds = |p: &str| match st.roster.grant_of(p) {
            Some(g) if g.class == DeviceClass::Service => g.types.iter().any(|t| t == VOICES_TYPE),
            _ => true,
        };
        let me = st.our_cert.peer_id.clone();
        holds(&me) && holds(peer)
    }

    /// Whether the training jobs pass with `peer`: both ends hold them (a full device, or a
    /// service device whose grant lists them). A cert-only inference node holds no key for them.
    fn syncs_jobs_with(&self, peer: &str) -> bool {
        let st = self.lock();
        let holds = |p: &str| match st.roster.grant_of(p) {
            Some(g) if g.class == DeviceClass::Service => g.types.iter().any(|t| t == TRAIN_TYPE),
            _ => true,
        };
        let me = st.our_cert.peer_id.clone();
        holds(&me) && st.types.iter().any(|t| t == TRAIN_TYPE) && holds(peer)
    }

    /// Whether a pass should pull `peer`'s wake cards: both ends are full devices (no service
    /// grant lists [`WAKE_TYPE`]) and the last pull is [`WAKE_PULL_EVERY`] old.
    fn wake_pull_due(&self, peer: &str) -> bool {
        let full = {
            let st = self.lock();
            !st.is_service() && st.roster.grant_of(peer).is_none_or(|g| g.class != DeviceClass::Service)
        };
        full && self.wake_pulled.lock().unwrap_or_else(|e| e.into_inner()).get(peer).is_none_or(|t| t.elapsed() >= WAKE_PULL_EVERY)
    }

    /// The next sync pass pulls every full device's wake cards again.
    pub fn refresh_wake_cards(&self) {
        self.wake_pulled.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// `peer`'s class and roles as its user-signed grant states them, if it has one.
    pub fn grant_of(&self, peer: &str) -> Option<(DeviceClass, Vec<String>)> {
        let st = self.lock();
        st.roster.grant_of(peer).map(|g| (g.class, g.roles.clone()))
    }

    /// The user linked `cert`'s device from here: it joins the roster (and the key chain once
    /// its device key is known).
    pub fn approve(&self, cert: NodeCert) -> Result<()> {
        if self.is_service() {
            bail!("this node is linked cert-only and cannot approve devices; link from one that holds the seed");
        }
        self.lock().approve(cert, now_ms()).map_err(|e| anyhow!("approving the device: {e}"))?;
        self.save()
    }

    /// Revokes a device everywhere this roster reaches.
    pub fn revoke(&self, peer: &str) -> Result<NodeCert> {
        let cert = {
            let mut st = self.lock();
            if peer == st.our_cert.peer_id {
                bail!("this is this node's own certificate");
            }
            let seed = st
                .seed
                .as_ref()
                .ok_or_else(|| anyhow!("this node is linked cert-only and cannot revoke devices; revoke from one that holds the seed"))?;
            let user = user_from_seed(seed)?;
            st.revoke(&user, peer, now_ms()).map_err(|e| anyhow!("revoking {peer}: {e}"))?
        };
        self.save()?;
        Ok(cert)
    }

    /// One sync pass against every other active device in the roster (blocking; call from a
    /// blocking task). `addrs` gives the addresses to dial a device at. Returns the devices
    /// reached.
    pub fn tick(&self, node: &SyncNode, addrs: &dyn Fn(&NodeCert) -> Vec<Multiaddr>) -> usize {
        let me = node.peer_id().to_string();
        let peers: Vec<NodeCert> = self.lock().roster.active().filter(|c| c.peer_id != me).cloned().collect();
        let mut reached = 0;
        let context = self.context_sync.load(std::sync::atomic::Ordering::SeqCst);
        let voices = self.voices_sync.load(std::sync::atomic::Ordering::SeqCst);
        for cert in peers {
            let Ok(peer) = PeerId::from_str(&cert.peer_id) else { continue };
            let a = addrs(&cert);
            // One session for every type due (weirdnet-sync 0.8.5 `pull_types_shared`: one Hello
            // and roster catch-up), pulled into a snapshot and merged back, so our handler can
            // answer a peer pulling from us at the same moment. A type the peer refuses fails alone.
            let wake = self.wake_pull_due(&cert.peer_id);
            let jobs = self.syncs_jobs_with(&cert.peer_id);
            let mut types = vec![SYNC_TYPE];
            if context {
                types.push(CONTEXT_TYPE);
                types.push(PLAN_TYPE);
            }
            if voices && self.syncs_voices_with(&cert.peer_id) {
                types.push(VOICES_TYPE);
            }
            if wake {
                types.push(WAKE_TYPE);
            }
            if jobs {
                types.push(TRAIN_TYPE);
            }
            let outs = weirdnet_sync::pull_types_shared(&self.state, node, peer, &a, &types);
            for (typ, out) in &outs.types {
                let Some(e) = &out.error else {
                    if typ == SYNC_TYPE {
                        reached += 1;
                    } else if typ == WAKE_TYPE {
                        self.wake_pulled.lock().unwrap_or_else(|e| e.into_inner()).insert(cert.peer_id.clone(), std::time::Instant::now());
                    }
                    continue;
                };
                tracing::debug!(peer = %cert.peer_id, typ = %typ, applied = out.applied, "sync pass: {e}");
            }
        }
        if let Err(e) = self.save() {
            tracing::warn!("saving the roster: {e}");
        }
        // After every pass (and so on the sync loop's schedule): tell peers what we applied, then prune.
        self.publish_applied();
        if let Err(e) = self.prune() {
            tracing::warn!("pruning the op log: {e:#}");
        }
        reached
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weirdnet_sync::CallerCheck;

    #[test]
    fn no_service_grant_lists_the_wake_cards() {
        for role in [ServiceRole::Inference, ServiceRole::Model] {
            assert!(!role.types().iter().any(|t| t == WAKE_TYPE), "{role:?} would hold Bragi's wake cards");
        }
    }

    #[test]
    fn concurrent_saves_do_not_trip_over_each_other() {
        let tmp = tempfile::tempdir().unwrap();
        let m = Arc::new(Membership::create(&tmp.path().join("a"), "box-a").unwrap());
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let m = m.clone();
                std::thread::spawn(move || (0..40).try_for_each(|_| m.save()))
            })
            .collect();
        for t in threads {
            t.join().unwrap().unwrap();
        }
        let left: Vec<_> = std::fs::read_dir(tmp.path().join("a"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(left.is_empty(), "no temporary files are left behind");
        assert!(Membership::open(&tmp.path().join("a")).unwrap().is_some());
    }

    #[test]
    fn create_open_link_and_revoke() {
        let tmp = tempfile::tempdir().unwrap();
        let a_dir = tmp.path().join("a");
        let a = Membership::create(&a_dir, "box-a").unwrap();
        assert!(Membership::create(&a_dir, "again").is_err(), "never overwrites an identity");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(a_dir.join("seed")).unwrap().permissions().mode() & 0o777, 0o600);
        }

        // Link a second device the way device-link does: a cert from the seed holder.
        let b_key = Keypair::generate_ed25519();
        let user = user_from_seed(&a.seed().unwrap().0).unwrap();
        let b_cert = Roster::self_certify(&WEIRDNET, &user, &b_key.public().to_peer_id().to_string(), "box-b", now_ms()).unwrap();
        a.approve(b_cert.clone()).unwrap();
        let (seed, settings) = (a.seed().unwrap(), a.link_settings());
        let b = Membership::adopt(&tmp.path().join("b"), b_key, &seed.0, b_cert.clone(), &settings).unwrap();
        assert_eq!(b.user_id(), a.user_id());
        let a_peer = a.peer_id().to_string();
        let b_peer = b.peer_id().to_string();
        assert_eq!(b.roster().check_caller(&WEIRDNET, &b.user_key(), &a_peer, None), CallerCheck::Linked);
        assert_eq!(a.roster().check_caller(&WEIRDNET, &a.user_key(), &b_peer, Some(&b_cert)), CallerCheck::Linked);

        // A stranger with another identity is not admitted.
        let c = Membership::create(&tmp.path().join("c"), "stranger").unwrap();
        assert_eq!(a.roster().check_caller(&WEIRDNET, &a.user_key(), &c.peer_id().to_string(), Some(&c.our_cert())), CallerCheck::WrongUser);

        // Reopening keeps the roster; revoking sticks.
        let again = Membership::open(&a_dir).unwrap().unwrap();
        assert_eq!(again.peer_id(), a.peer_id());
        again.revoke(&b_peer).unwrap();
        let reopened = Membership::open(&a_dir).unwrap().unwrap();
        assert_eq!(reopened.roster().check_caller(&WEIRDNET, &reopened.user_key(), &b_peer, None), CallerCheck::Revoked);
        assert!(reopened.revoke(&a_peer).is_err());
    }
}
