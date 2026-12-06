//! SV3: stored voices replicate to every inference node of the owner (`docs/design/stored-voices.md`).
//!
//! A voice travels as two sealed records of the `ymir.voices` sync type (sealed under the owner's epoch or
//! type-scoped key, so the records open only on the owner's nodes and a model node holds no key for them):
//!
//! - `meta.<id>`: JSON, the voice's [`Meta`] (name, description, transcript, consent, clip facts; no use counters)
//!   or a tombstone (`deleted`), with the time it was written.
//! - `clip.<id>`: the WAV, written once (a voice's clip never changes) and chunked by Weirdnet.
//!
//! [`Replicator::reconcile`] makes the local store and the records agree and is safe to run at any time: it
//! publishes what is newer here (a new voice with its clip first, an edit or a consent change as a small record), applies
//! what is newer there (checking it as `add` does, the owner's own consent only), and applies deletes. The newest
//! `updated_at` wins; a delete always wins. A node writes a tombstone for a voice it deleted, found by a
//! persisted set of the ids it has held (`replica.json`), so a node that was offline during a delete does not
//! bring the voice back and a node that joins late learns about deletes it never saw as voices.
//! Use counts, last-used times and the audit log stay on each node.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::store::{Applied, VoiceStore};
use super::{Meta, PendingVoice, SyncInfo, code, is_voice_id};
use crate::membership::{Membership, VOICES_TYPE};

const META: &str = "meta.";
const CLIP: &str = "clip.";
/// A deleted voice's clip record is overwritten with this (a record cannot be removed).
const NO_CLIP: &[u8] = &[0];

/// Whether `value` is the `meta.<id>` tombstone of voice `id` (op log pruning, `membership::prune`).
pub(crate) fn is_tombstone(id: &str, value: &[u8]) -> bool {
    serde_json::from_slice::<Envelope>(value).is_ok_and(|e| e.v == 1 && e.deleted && e.id == id)
}

/// Whether `value` is the marker a deleted voice's clip record is overwritten with.
pub(crate) fn is_no_clip(value: &[u8]) -> bool {
    value == NO_CLIP
}

/// The records of the `ymir.voices` type, by record id.
pub trait Records: Send + Sync {
    fn ids(&self) -> Vec<String>;
    /// The latest value, when this node holds it whole.
    fn get(&self, id: &str) -> Option<Vec<u8>>;
    fn put(&self, id: &str, value: &[u8]) -> anyhow::Result<()>;
}

/// [`Records`] over this node's Weirdnet sync state.
pub struct SyncRecords {
    membership: Arc<Membership>,
}

impl SyncRecords {
    pub fn new(membership: Arc<Membership>) -> Self {
        Self { membership }
    }
}

impl Records for SyncRecords {
    fn ids(&self) -> Vec<String> {
        self.membership.record_ids(VOICES_TYPE)
    }

    fn get(&self, id: &str) -> Option<Vec<u8>> {
        self.membership.record(VOICES_TYPE, id)
    }

    fn put(&self, id: &str, value: &[u8]) -> anyhow::Result<()> {
        self.membership.write_record(VOICES_TYPE, id, value)
    }
}

/// The `meta.<id>` record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Envelope {
    v: u32,
    id: String,
    updated_at: i64,
    #[serde(default)]
    deleted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    meta: Option<Meta>,
}

/// What a replicator needs to know about the node, asked at each pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probe {
    /// Whether this node's Weirdnet grant covers the stored voices.
    pub enabled: bool,
    /// Other devices voices sync with.
    pub replicas: usize,
}

/// What one pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    pub published: usize,
    pub applied: usize,
    pub deleted: usize,
    pub pending: Vec<PendingVoice>,
    pub error: Option<String>,
}

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

pub struct Replicator {
    store: Arc<VoiceStore>,
    records: Arc<dyn Records>,
    seen_path: PathBuf,
    /// Ids this node has held (created, or received). Persisted.
    seen: Mutex<BTreeSet<String>>,
    /// Voices a pass refused, by the `updated_at` refused, so a bad record (and its clip) is not read again each pass.
    refused: Mutex<HashMap<String, (i64, String, std::time::Instant)>>,
    /// How long a refusal stands before the record is looked at again.
    retry: Duration,
    /// One pass at a time.
    pass: Mutex<()>,
}

#[derive(Serialize, Deserialize, Default)]
struct SeenFile {
    seen: Vec<String>,
}

impl Replicator {
    pub fn new(store: Arc<VoiceStore>, records: Arc<dyn Records>) -> Self {
        let seen_path = store.dir().join("replica.json");
        let seen = std::fs::read(&seen_path)
            .ok()
            .and_then(|b| serde_json::from_slice::<SeenFile>(&b).ok())
            .map(|f| f.seen.into_iter().filter(|i| is_voice_id(i)).collect())
            .unwrap_or_default();
        Self {
            store,
            records,
            seen_path,
            seen: Mutex::new(seen),
            refused: Mutex::new(HashMap::new()),
            retry: Duration::from_secs(600),
            pass: Mutex::new(()),
        }
    }

    /// How long a refused voice is left alone before it is looked at again (a clip may have arrived since).
    pub fn with_retry(mut self, retry: Duration) -> Self {
        self.retry = retry;
        self
    }

    fn save_seen(&self, seen: &BTreeSet<String>) {
        if seen.is_empty() {
            return;
        }
        let Ok(bytes) = serde_json::to_vec(&SeenFile { seen: seen.iter().cloned().collect() }) else { return };
        let tmp = self.seen_path.with_extension("tmp");
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &self.seen_path);
        }
    }

    fn envelopes(&self) -> BTreeMap<String, Envelope> {
        let mut out = BTreeMap::new();
        for rid in self.records.ids() {
            let Some(id) = rid.strip_prefix(META).filter(|i| is_voice_id(i)) else { continue };
            let Some(e) = self.records.get(&rid).and_then(|b| serde_json::from_slice::<Envelope>(&b).ok()) else { continue };
            if e.id == id && e.v == 1 && (e.deleted || e.meta.as_ref().is_some_and(|m| m.id == id)) {
                out.insert(id.to_string(), e);
            }
        }
        out
    }

    fn put_meta(&self, id: &str, e: &Envelope) -> anyhow::Result<()> {
        self.records.put(&format!("{META}{id}"), &serde_json::to_vec(e)?)
    }

    /// Publishes a voice held here: its clip once, then its record.
    fn publish(&self, id: &str, with_clip: bool) -> anyhow::Result<()> {
        let mut meta = self.store.export_meta(id).map_err(|e| anyhow::anyhow!("{e}"))?;
        if with_clip {
            let clip = self.store.export_clip(id).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.records.put(&format!("{CLIP}{id}"), &clip)?;
        }
        meta.use_count = 0;
        meta.last_used_at = None;
        let e = Envelope { v: 1, id: id.to_string(), updated_at: meta.updated_at, deleted: false, meta: Some(meta) };
        self.put_meta(id, &e)
    }

    /// Tells the other nodes this voice was deleted.
    fn tombstone(&self, id: &str, have_clip: bool) -> anyhow::Result<()> {
        if have_clip {
            self.records.put(&format!("{CLIP}{id}"), NO_CLIP)?;
        }
        self.put_meta(id, &Envelope { v: 1, id: id.to_string(), updated_at: now_ms(), deleted: true, meta: None })
    }

    /// One pass: publish, apply and delete until this node and the records agree.
    pub fn reconcile(&self, probe: Probe) -> Report {
        let _one = self.pass.lock().unwrap_or_else(|e| e.into_inner());
        let mut report = Report::default();
        if !probe.enabled {
            report.error = Some("this node's Weirdnet link does not cover stored voices (`ymir.voices`): link it again from a device that holds the seed (`ymirctl link`) to replicate them".into());
            self.finish(&probe, &report);
            return report;
        }
        let local: BTreeMap<String, i64> = match self.store.stamps() {
            Ok(v) => v.into_iter().collect(),
            Err(e) => {
                report.error = Some(e.to_string());
                self.finish(&probe, &report);
                return report;
            }
        };
        let envs = self.envelopes();
        let rids: BTreeSet<String> = self.records.ids().into_iter().collect();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let before = seen.len();
        let fail = |report: &mut Report, what: &str, e: String| {
            tracing::debug!("stored voices: {what}: {e}");
            report.error.get_or_insert(format!("{what}: {e}"));
        };
        let ids: BTreeSet<&String> = local.keys().chain(envs.keys()).collect();
        for id in ids {
            let have_clip_record = rids.contains(&format!("{CLIP}{id}"));
            match (envs.get(id), local.get(id)) {
                (Some(e), Some(_)) if e.deleted => match self.store.remove_synced(id) {
                    Ok(_) => {
                        report.deleted += 1;
                        seen.insert(id.clone());
                    }
                    Err(x) => fail(&mut report, "deleting a voice another node deleted", x.to_string()),
                },
                (Some(e), None) if e.deleted => {
                    seen.insert(id.clone());
                }
                (Some(e), Some(&ts)) => {
                    seen.insert(id.clone());
                    if e.updated_at > ts {
                        let Some(meta) = e.meta.clone() else { continue };
                        match self.store.apply(meta, None) {
                            Ok(Applied::Updated) => report.applied += 1,
                            Ok(_) => {}
                            Err(x) => fail(&mut report, "applying an edit", x.to_string()),
                        }
                    } else if ts > e.updated_at {
                        match self.publish(id, !have_clip_record) {
                            Ok(()) => report.published += 1,
                            Err(x) => fail(&mut report, "publishing an edit", x.to_string()),
                        }
                    }
                }
                (Some(_), None) if seen.contains(id) => {
                    // Held here once and gone: deleted on this node.
                    match self.tombstone(id, have_clip_record) {
                        Ok(()) => report.published += 1,
                        Err(x) => fail(&mut report, "publishing a delete", x.to_string()),
                    }
                }
                (Some(e), None) => {
                    let Some(meta) = e.meta.clone() else { continue };
                    if let Some((at, why, when)) = self.refused.lock().unwrap_or_else(|x| x.into_inner()).get(id)
                        && *at == e.updated_at
                        && when.elapsed() < self.retry
                    {
                        report.pending.push(PendingVoice { id: id.clone(), name: meta.name, why: why.clone() });
                        continue;
                    }
                    let clip = have_clip_record.then(|| self.records.get(&format!("{CLIP}{id}"))).flatten().filter(|c| c.len() > NO_CLIP.len());
                    match self.store.apply(meta.clone(), clip.as_deref()) {
                        Ok(Applied::Added) => {
                            report.applied += 1;
                            seen.insert(id.clone());
                            self.refused.lock().unwrap_or_else(|x| x.into_inner()).remove(id);
                        }
                        Ok(Applied::NeedsClip) => {
                            report.pending.push(PendingVoice { id: id.clone(), name: meta.name, why: "waiting for the clip".into() });
                        }
                        Ok(_) => {}
                        Err(x) if x.code == code::SYNC_REFUSED => {
                            self.refused
                                .lock()
                                .unwrap_or_else(|y| y.into_inner())
                                .insert(id.clone(), (e.updated_at, x.message.clone(), std::time::Instant::now()));
                            report.pending.push(PendingVoice { id: id.clone(), name: meta.name, why: x.message });
                        }
                        Err(x) => fail(&mut report, "storing a voice from another node", x.to_string()),
                    }
                }
                (None, Some(_)) => {
                    seen.insert(id.clone());
                    match self.publish(id, true) {
                        Ok(()) => report.published += 1,
                        Err(x) => fail(&mut report, "publishing a voice", x.to_string()),
                    }
                }
                (None, None) => {}
            }
        }
        if seen.len() != before {
            self.save_seen(&seen);
        }
        drop(seen);
        self.finish(&probe, &report);
        report
    }

    fn finish(&self, probe: &Probe, report: &Report) {
        self.store.set_sync(Some(SyncInfo {
            enabled: probe.enabled,
            replicas: probe.replicas,
            pending: report.pending.clone(),
            last_at: Some(now_ms()),
            last_error: report.error.clone(),
        }));
    }

    /// Runs passes until `stop`: when the store changes (`wake`), and every `every` (records arrive by sync).
    pub async fn run(
        self: Arc<Self>,
        wake: Arc<tokio::sync::Notify>,
        every: Duration,
        probe: Arc<dyn Fn() -> Probe + Send + Sync>,
        mut stop: tokio::sync::watch::Receiver<bool>,
    ) {
        loop {
            let (me, probe) = (self.clone(), probe.clone());
            let r = tokio::task::spawn_blocking(move || me.reconcile(probe())).await;
            if let Ok(r) = r
                && (r.published + r.applied + r.deleted > 0 || r.error.is_some())
            {
                tracing::info!(
                    published = r.published,
                    applied = r.applied,
                    deleted = r.deleted,
                    pending = r.pending.len(),
                    "stored voices replicated"
                );
            }
            tokio::select! {
                _ = wake.notified() => {}
                _ = tokio::time::sleep(every) => {}
                _ = stop.wait_for(|s| *s) => return,
            }
        }
    }
}
