//! Op log pruning (weirdnet-sync 0.8.7), run on the live state by [`super::Membership::prune`]
//! after every sync pass ([`super::Membership::tick`], so on the sync loop's schedule).
//!
//! **Superseded entries.** [`WHOLE_RECORD_TYPES`] are the types whose every write replaces the
//! whole record, newest HLC winning (`SyncState::write`, read back through `latest_entries`):
//!
//! - `ymir.voices`: `meta.<id>` (rewritten on every edit, a tombstone on delete) and `clip.<id>`
//!   (written once, then overwritten by a one-byte marker on delete). A replaced or deleted
//!   clip, and the chunks only it used, become stubs.
//! - `ymir.context`: `<conv>/m/<id>`, `<conv>/meta`, `<conv>/train`, each a whole value.
//! - `ymir.pool`: the guest grants `guest/<user>`, and the `applied/<peer>` records below.
//!
//! Left out on purpose: `ymir.plan` (the current plan is the highest term and version signed by
//! an inference device, not the newest HLC, so a newer entry need not replace an older one),
//! `ymir.train` and `weirdnet.lease` (the job board and its leases have their own fencing
//! rules), and `bragi.wake` (Bragi's type; Ymir only relays it).
//!
//! **Tombstones.** Only the stored voices' deletes are ever dropped (a conversation's delete is
//! a flag on its meta record while its messages stay, so dropping it would bring them back).
//! A delete goes when weirdnet-sync's [`weirdnet_sync::can_gc_tombstone`] allows it (90 days old)
//! *and* every other active device that holds the voices has said, in its own
//! `applied/<peer>` record, that it applied the delete's seq. A device that never wrote one (an
//! older Ymir) keeps every tombstone alive.
//!
//! The byte-identical rewrite case cannot arise for voices: every write is sealed with a fresh
//! nonce before it is chunked, so a clip written again never reuses chunks another node may
//! have pruned (tested in `oplog_pruning.rs`).

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use weirdnet_sync::{LogEntry, NodeId, PrunePolicy, PruneReport, RecordValue, SyncState};

use super::{CONTEXT_TYPE, SYNC_TYPE, VOICES_TYPE};

/// Types pruned of superseded entries (see the module docs for why each, and the ones left out).
pub const WHOLE_RECORD_TYPES: [&str; 3] = [VOICES_TYPE, CONTEXT_TYPE, SYNC_TYPE];
/// Record id prefix, in [`SYNC_TYPE`], of what each device has applied.
pub const APPLIED_PREFIX: &str = "applied/";
/// The least time between two `applied/<peer>` records of one device.
pub const APPLIED_EVERY: std::time::Duration = std::time::Duration::from_secs(600);

/// An `applied/<peer>` record: per type, per node, every seq up to this is applied here.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Applied {
    pub v: u32,
    pub at_ms: i64,
    pub types: BTreeMap<String, BTreeMap<String, u64>>,
}

/// What one [`super::Membership::prune`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pruned {
    pub stubbed: Vec<(NodeId, u64)>,
    pub entries: usize,
    pub chunks: usize,
    pub tombstones: usize,
    pub bytes: usize,
}

impl Pruned {
    fn add(&mut self, r: PruneReport) {
        self.stubbed.extend(r.stubbed);
        self.entries += r.entries;
        self.chunks += r.chunks;
        self.tombstones += r.tombstones;
        self.bytes += r.bytes;
    }
}

fn key(e: &LogEntry) -> (String, u64) {
    (e.node_id.0.clone(), e.seq)
}

/// Both passes over `st`'s live log. `peers` are the other devices holding voices, each with its
/// `applied/<peer>` record.
pub(super) fn run(st: &mut SyncState, peers: &[(String, Option<Applied>)], now_ms: u64) -> Pruned {
    let mut out = Pruned::default();
    out.add(st.log.prune_superseded(&PrunePolicy::new(WHOLE_RECORD_TYPES)));
    let deleted = voice_tombstones(st);
    if !deleted.is_empty() {
        let r = st.log.prune_tombstones(&PrunePolicy::new([VOICES_TYPE]), now_ms, |e| deleted.contains(&key(e)), |e| every_peer_applied(peers, e));
        out.add(r);
    }
    out
}

/// Whether every peer in `peers` has applied `e` (its author always has).
pub(crate) fn every_peer_applied(peers: &[(String, Option<Applied>)], e: &LogEntry) -> bool {
    peers.iter().all(|(p, a)| {
        *p == e.node_id.0 || a.as_ref().and_then(|a| a.types.get(&e.typ)).and_then(|m| m.get(&e.node_id.0)).is_some_and(|s| *s >= e.seq)
    })
}

/// The latest entries of the stored voices that are deletes: a `meta.<id>` tombstone, and the
/// `clip.<id>` marker written with it.
fn voice_tombstones(st: &SyncState) -> HashSet<(String, u64)> {
    let latest = st.latest_entries(VOICES_TYPE);
    let mut out = HashSet::new();
    let mut ids = HashSet::new();
    for e in &latest {
        let Some(id) = e.record_id.strip_prefix("meta.") else { continue };
        if let Ok(RecordValue::Ready(v)) = st.read(e)
            && crate::voices::replica::is_tombstone(id, &v)
        {
            out.insert(key(e));
            ids.insert(id.to_string());
        }
    }
    for e in &latest {
        let Some(id) = e.record_id.strip_prefix("clip.") else { continue };
        // A real clip is chunked; the marker is one byte, so this never opens a clip.
        if ids.contains(id)
            && e.value.as_ref().is_none_or(|v| v.blob.is_none())
            && matches!(st.read(e), Ok(RecordValue::Ready(v)) if crate::voices::replica::is_no_clip(&v))
        {
            out.insert(key(e));
        }
    }
    out
}

/// `peer`'s own `applied/<peer>` record (one another device wrote under its name is ignored).
pub(crate) fn applied_of(st: &SyncState, peer: &str) -> Option<Applied> {
    let id = format!("{APPLIED_PREFIX}{peer}");
    let e = st.latest_entries(SYNC_TYPE).into_iter().find(|e| e.record_id == id)?;
    if e.node_id.0 != peer {
        return None;
    }
    match st.read(e) {
        Ok(RecordValue::Ready(v)) => serde_json::from_slice(&v).ok(),
        _ => None,
    }
}

/// What this node has applied of the stored voices now: per node, every seq it holds without a gap
/// (all types) or has pulled of the voices.
pub(crate) fn applied_now(st: &SyncState) -> Applied {
    let mut nodes: BTreeMap<String, u64> = BTreeMap::new();
    let seen: HashSet<NodeId> = st.log.iter().filter(|e| e.typ == VOICES_TYPE).map(|e| e.node_id.clone()).collect();
    for n in seen {
        let s = st.log.contiguous(&n).max(st.log.cursor_for(&n, VOICES_TYPE));
        nodes.insert(n.0, s);
    }
    let mut types = BTreeMap::new();
    types.insert(VOICES_TYPE.to_string(), nodes);
    Applied { v: 1, at_ms: super::now_ms(), types }
}
