//! The op log on disk: append-only CBOR segments under `<pool>/oplog/`, replacing the
//! `log.json` that [`crate::membership::Membership::save`] used to rewrite whole on every save.
//!
//! - `seg-<n>-<writer>.cbor`: one CBOR map `{v: 1, entries: [LogEntry...]}`, the byte fields as CBOR
//!   byte strings (`weirdnet_sync`'s serde for [`LogEntry`]). A save writes only the entries
//!   no segment holds yet, as a new segment. Every file is written crash-safe: a temporary
//!   file of its own, fsync, rename, then an fsync of the directory. So a segment on disk is
//!   whole or absent; a crash mid-write leaves a `.seg-*.tmp` that the next open removes.
//!   `<writer>` is random per open, so two processes saving one pool directory (`ymirctl pool`
//!   commands next to `ymird`) never overwrite each other's segments; at worst an entry is held
//!   twice, which loads once.
//! - `compaction.cbor`: [`Compaction`], the pruning watermark ([`OpLog::compaction`]), written
//!   after the segments it describes and restored with [`OpLog::set_compaction`].
//!
//! Pruning ([`OpLog::prune_superseded`], [`OpLog::prune_tombstones`]) turns entries into
//! stubs in memory; [`SegmentStore::rewrite`] then rewrites (crash-safe) every segment holding
//! one, so the old payload (a superseded 30 MiB voice clip, say) leaves the disk.
//! When there are more than [`MERGE_AT`] segments, the small ones (under [`SMALL`]) are merged
//! into one ([`SegmentStore::compact`]); big segments are left alone so a clip is not copied
//! again and again. A key held by two segments (a merge interrupted after its new segment was
//! written) loads once, a stub winning over a full entry.
//!
//! `log.json` (before 0.28.3) is imported once: its entries are written as segments, read back
//! and checked, and the file is then **removed**, not kept as a backup. A backup would keep
//! every superseded value (and the sealed clips of deleted voices) on disk, which is what this
//! format exists to stop, and it could not serve a rollback either: an older Ymir reading it
//! would miss every entry written since. An unreadable `log.json` is renamed
//! `log.json.unreadable` and kept for the user.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use weirdnet_sync::{Compaction, LogEntry, NodeId, OpLog};

/// More segments than this and the small ones are merged.
pub const MERGE_AT: usize = 16;
/// A segment under this size is merged ([`SegmentStore::compact`]); a bigger one stays.
pub const SMALL: u64 = 4 * 1024 * 1024;
const DIR: &str = "oplog";
const LEGACY: &str = "log.json";
const COMPACTION: &str = "compaction.cbor";

type Key = (String, u64);

#[derive(Serialize, Deserialize)]
struct SegmentFile {
    v: u32,
    entries: Vec<LogEntry>,
}

#[derive(Debug, Clone)]
struct Segment {
    keys: Vec<Key>,
    bytes: u64,
}

/// What [`SegmentStore::open`] found.
#[derive(Debug, Default)]
pub struct Loaded {
    /// Every entry, once each, by node then seq.
    pub entries: Vec<LogEntry>,
    pub compaction: Compaction,
    /// Entries imported from `log.json` this open.
    pub imported: Option<usize>,
}

/// The segments of one pool directory and which entries each holds.
#[derive(Debug)]
pub struct SegmentStore {
    dir: PathBuf,
    segments: BTreeMap<String, Segment>,
    at: HashMap<Key, String>,
    saved: Compaction,
    writer: u64,
}

fn key(e: &LogEntry) -> Key {
    (e.node_id.0.clone(), e.seq)
}

/// The number of a segment file name, `seg-<n>[-<writer>].cbor`.
fn seg_number(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("seg-")?.strip_suffix(".cbor")?;
    let (n, writer) = rest.split_once('-').unwrap_or((rest, "0"));
    u64::from_str_radix(writer, 16).ok()?;
    n.parse().ok()
}

fn encode(entries: Vec<LogEntry>) -> Result<Vec<u8>> {
    cbor4ii::serde::to_vec(Vec::new(), &SegmentFile { v: 1, entries }).map_err(|e| anyhow!("encoding an op log segment: {e}"))
}

fn decode(bytes: &[u8]) -> Result<Vec<LogEntry>> {
    let f: SegmentFile = cbor4ii::serde::from_slice(bytes).map_err(|e| anyhow!("{e}"))?;
    if f.v != 1 {
        return Err(anyhow!("segment format {} is newer than this Ymir", f.v));
    }
    Ok(f.entries)
}

/// Fsyncs a directory, so a rename in it survives a power cut.
fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

impl SegmentStore {
    /// Opens (creating) `<pool>/oplog/`, imports `<pool>/log.json` if there is one, and loads
    /// every segment.
    pub fn open(pool: &Path) -> Result<(Self, Loaded)> {
        let dir = pool.join(DIR);
        crate::membership::ensure_dir(&dir)?;
        let mut w = [0u8; 8];
        getrandom::fill(&mut w).map_err(|e| anyhow!("a segment writer id: {e}"))?;
        let mut me = Self { dir, segments: BTreeMap::new(), at: HashMap::new(), saved: Compaction::default(), writer: u64::from_le_bytes(w) };
        let mut all: BTreeMap<Key, LogEntry> = BTreeMap::new();
        let mut names: Vec<(u64, String, PathBuf)> = Vec::new();
        for f in std::fs::read_dir(&me.dir).with_context(|| format!("reading {}", me.dir.display()))?.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') && name.ends_with(".tmp") {
                // A write that never reached its rename (a crash mid-write).
                let _ = std::fs::remove_file(f.path());
            } else if let Some(n) = seg_number(&name) {
                names.push((n, name, f.path()));
            }
        }
        names.sort();
        let mut full: Vec<(String, Key)> = Vec::new();
        for (_, n, path) in names {
            let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            let entries = match decode(&bytes) {
                Ok(e) => e,
                Err(e) => {
                    // Never written by us half-way (rename), so damage from outside: keep the file.
                    tracing::warn!("{} is unreadable ({e}); its entries are skipped", path.display());
                    continue;
                }
            };
            let keys = entries.iter().map(key).collect::<Vec<_>>();
            for e in entries {
                me.at.insert(key(&e), n.clone());
                if !e.is_stub() {
                    full.push((n.clone(), key(&e)));
                }
                put(&mut all, e);
            }
            me.segments.insert(n, Segment { keys, bytes: bytes.len() as u64 });
        }
        if let Ok(bytes) = std::fs::read(me.dir.join(COMPACTION)) {
            match cbor4ii::serde::from_slice::<Compaction>(&bytes) {
                Ok(c) => me.saved = c,
                Err(e) => tracing::warn!("{COMPACTION} is unreadable ({e}); the pruning watermark starts over"),
            }
        }
        // A full copy of an entry that is a stub elsewhere: a prune or merge that died half-way.
        // Its segment is rewritten so the old payload leaves the disk.
        let stale: std::collections::BTreeSet<String> =
            full.into_iter().filter(|(_, k)| all.get(k).is_some_and(LogEntry::is_stub)).map(|(n, _)| n).collect();
        for n in stale {
            let keys = me.segments[&n].keys.clone();
            let entries = keys.iter().filter_map(|k| all.get(k).cloned()).collect();
            me.rewrite(&n, entries)?;
        }
        let imported = me.import(pool, &mut all)?;
        let compaction = me.saved.clone();
        Ok((me, Loaded { entries: all.into_values().collect(), compaction, imported }))
    }

    /// The one-time import of `log.json` (also after a downgrade wrote one again): its
    /// entries no segment holds go into a new segment, which is read back, then the file goes.
    fn import(&mut self, pool: &Path, all: &mut BTreeMap<Key, LogEntry>) -> Result<Option<usize>> {
        let legacy = pool.join(LEGACY);
        let Ok(bytes) = std::fs::read(&legacy) else { return Ok(None) };
        let entries = match serde_json::from_slice::<Vec<LogEntry>>(&bytes) {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!("log.json is unreadable ({e}); kept as log.json.unreadable, the op log starts from the segments");
                std::fs::rename(&legacy, pool.join("log.json.unreadable")).with_context(|| format!("renaming {}", legacy.display()))?;
                return Ok(None);
            }
        };
        let fresh: Vec<LogEntry> = entries.into_iter().filter(|e| !self.at.contains_key(&key(e))).collect();
        let count = fresh.len();
        if !fresh.is_empty() {
            let n = self.write_new(fresh.clone())?.ok_or_else(|| anyhow!("importing log.json wrote nothing"))?;
            let back = decode(&std::fs::read(self.dir.join(&n))?)?;
            if back != fresh {
                return Err(anyhow!("importing log.json: the segment read back differs; log.json is kept"));
            }
            for e in fresh {
                put(all, e);
            }
        }
        std::fs::remove_file(&legacy).with_context(|| format!("removing {}", legacy.display()))?;
        sync_dir(pool);
        tracing::info!(entries = count, "imported log.json into the op log segments and removed it");
        Ok(Some(count))
    }

    /// Entries of `log` no segment holds yet.
    pub fn pending(&self, log: &OpLog) -> Vec<LogEntry> {
        log.iter().filter(|e| !self.at.contains_key(&key(e))).cloned().collect()
    }

    /// A new segment's file name: one past the highest number held, and this writer.
    fn next(&self) -> String {
        let n = self.segments.keys().filter_map(|s| seg_number(s)).max().map_or(1, |n| n + 1);
        format!("seg-{n:010}-{:016x}.cbor", self.writer)
    }

    fn write_segment(&self, name: &str, entries: Vec<LogEntry>) -> Result<(Vec<Key>, u64)> {
        let keys = entries.iter().map(key).collect::<Vec<_>>();
        let bytes = encode(entries)?;
        crate::membership::write_private(&self.dir.join(name), &bytes)?;
        sync_dir(&self.dir);
        Ok((keys, bytes.len() as u64))
    }

    /// Writes `entries` as a new segment (nothing when empty). Returns its file name.
    pub fn write_new(&mut self, entries: Vec<LogEntry>) -> Result<Option<String>> {
        if entries.is_empty() {
            return Ok(None);
        }
        let n = self.next();
        let (keys, bytes) = self.write_segment(&n, entries)?;
        for k in &keys {
            self.at.insert(k.clone(), n.clone());
        }
        self.segments.insert(n.clone(), Segment { keys, bytes });
        Ok(Some(n))
    }

    /// The segments holding any of `stubbed` (from a [`weirdnet_sync::PruneReport`]), each with
    /// every key it holds, to read from the log and pass to [`SegmentStore::rewrite`].
    pub fn holding(&self, stubbed: &[(NodeId, u64)]) -> BTreeMap<String, Vec<Key>> {
        let mut out = BTreeMap::new();
        for (node, seq) in stubbed {
            if let Some(n) = self.at.get(&(node.0.clone(), *seq)) {
                out.entry(n.clone()).or_insert_with(|| self.segments.get(n).map(|s| s.keys.clone()).unwrap_or_default());
            }
        }
        out
    }

    /// Rewrites segment `n` with `entries` (its keys, as the log now holds them: stubs where pruned).
    pub fn rewrite(&mut self, n: &str, entries: Vec<LogEntry>) -> Result<()> {
        let (keys, bytes) = self.write_segment(n, entries)?;
        self.segments.insert(n.to_string(), Segment { keys, bytes });
        Ok(())
    }

    /// The small segments to merge, with their keys, when there are more than [`MERGE_AT`].
    pub fn merge_plan(&self) -> Option<(Vec<String>, Vec<Key>)> {
        if self.segments.len() <= MERGE_AT {
            return None;
        }
        let small: Vec<String> = self.segments.iter().filter(|(_, s)| s.bytes < SMALL).map(|(n, _)| n.clone()).collect();
        if small.len() < 2 {
            return None;
        }
        let mut seen = HashSet::new();
        let keys = small.iter().flat_map(|n| self.segments[n].keys.iter().cloned()).filter(|k| seen.insert(k.clone())).collect();
        Some((small, keys))
    }

    /// Writes `entries` (the keys of `olds`) as one new segment, then removes `olds`.
    pub fn merge(&mut self, olds: &[String], entries: Vec<LogEntry>) -> Result<()> {
        let n = self.next();
        let (keys, bytes) = self.write_segment(&n, entries)?;
        for k in &keys {
            self.at.insert(k.clone(), n.clone());
        }
        self.segments.insert(n, Segment { keys, bytes });
        for o in olds {
            self.segments.remove(o);
            let path = self.dir.join(o);
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        }
        sync_dir(&self.dir);
        Ok(())
    }

    /// Persists the pruning watermark when it moved.
    pub fn save_compaction(&mut self, c: &Compaction) -> Result<()> {
        if *c == self.saved {
            return Ok(());
        }
        let bytes = cbor4ii::serde::to_vec(Vec::new(), c).map_err(|e| anyhow!("encoding {COMPACTION}: {e}"))?;
        crate::membership::write_private(&self.dir.join(COMPACTION), &bytes)?;
        sync_dir(&self.dir);
        self.saved = c.clone();
        Ok(())
    }

    /// Bytes on disk over every segment.
    pub fn bytes(&self) -> u64 {
        self.segments.values().map(|s| s.bytes).sum()
    }

    pub fn segments(&self) -> usize {
        self.segments.len()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

/// Inserts `e`, a stub winning over a full entry of the same key.
fn put(all: &mut BTreeMap<Key, LogEntry>, e: LogEntry) {
    match all.get(&key(&e)) {
        Some(have) if have.is_stub() || !e.is_stub() => {}
        _ => {
            all.insert(key(&e), e);
        }
    }
}
