//! The op log on disk (append-only CBOR segments, `oplog_store`) and its pruning
//! (weirdnet-sync 0.8.7 stubs, `membership::prune`): the import of `log.json`, restarts with
//! stubs, the size after a voice is replaced or deleted, a 32 MiB voice, a peer still holding
//! pre-prune state, a byte-identical rewrite, dropped tombstones, and a crash mid-write.
//! Loopback nodes only.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use weirdnet_net::{Keypair, Multiaddr, WEIRDNET};
use weirdnet_sync::{LogEntry, Roster, SyncState};
use ymir_core::membership::{CONTEXT_TYPE, Membership, SYNC_TYPE, SyncNode, VOICES_TYPE};

const MIB: usize = 1024 * 1024;

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

fn entries(m: &Membership) -> Vec<LogEntry> {
    m.state().lock().unwrap().log.iter().cloned().collect()
}

fn of(m: &Membership, rid: &str) -> Vec<LogEntry> {
    entries(m).into_iter().filter(|e| e.typ == VOICES_TYPE && e.record_id == rid).collect()
}

fn chunks_of(e: &LogEntry) -> Vec<Vec<u8>> {
    e.value.as_ref().and_then(|v| v.blob.as_ref()).map(|b| b.chunk_hashes().map(<[u8]>::to_vec).collect()).unwrap_or_default()
}

/// What `log.json` (before the segments) would hold for this log.
fn legacy_size(m: &Membership) -> usize {
    serde_json::to_vec(&entries(m)).unwrap().len()
}

fn oplog_files(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir.join("oplog")).unwrap().flatten().map(|f| f.file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

fn own_seq(m: &Membership) -> u64 {
    let me = m.peer_id().to_string();
    entries(m).iter().filter(|e| e.node_id.0 == me).map(|e| e.seq).max().unwrap_or(0)
}

fn tombstone(id: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({"v": 1, "id": id, "updated_at": 1, "deleted": true})).unwrap()
}

#[test]
fn an_existing_log_json_is_imported_once_then_removed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a");
    let m = Membership::create(&dir, "a").unwrap();
    m.write_record(VOICES_TYPE, "meta.v1", br#"{"v":1}"#).unwrap();
    m.write_record(CONTEXT_TYPE, "c1/m/1", b"hello").unwrap();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(MIB, 1)).unwrap();
    let before = entries(&m);
    let last = own_seq(&m);
    drop(m);

    // As 0.28.1 left it: the whole log in log.json, no segments.
    std::fs::remove_dir_all(dir.join("oplog")).unwrap();
    std::fs::write(dir.join("log.json"), serde_json::to_vec(&before).unwrap()).unwrap();

    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(entries(&m), before, "every entry came over");
    assert!(!dir.join("log.json").exists(), "log.json is removed after a successful import");
    assert!(oplog_files(&dir).iter().any(|f| f.starts_with("seg-")), "{:?}", oplog_files(&dir));
    assert_eq!(m.record(VOICES_TYPE, "clip.v1").unwrap(), bytes(MIB, 1));
    assert_eq!(m.record(CONTEXT_TYPE, "c1/m/1").unwrap(), b"hello");

    // Our own seqs carry on, and a reopen needs no log.json.
    m.write_record(CONTEXT_TYPE, "c1/m/2", b"again").unwrap();
    assert_eq!(own_seq(&m), last + 1);
    let now = entries(&m);
    drop(m);
    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(entries(&m), now);
    assert!(!dir.join("log.json").exists());

    // An unreadable log.json is kept, renamed, and the segments still load.
    drop(m);
    std::fs::write(dir.join("log.json"), b"{not json").unwrap();
    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(entries(&m), now);
    assert!(dir.join("log.json.unreadable").exists() && !dir.join("log.json").exists());
}

#[test]
fn stubs_and_the_watermark_survive_a_restart() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a");
    let m = Membership::create(&dir, "a").unwrap();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(MIB, 1)).unwrap();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(MIB, 2)).unwrap();
    let old = of(&m, "clip.v1").into_iter().min_by_key(|e| e.seq).unwrap();
    let p = m.prune().unwrap();
    assert!(p.entries >= 1 && p.chunks >= 1, "{p:?}");
    assert!(p.stubbed.iter().any(|(n, s)| n.0 == old.node_id.0 && *s == old.seq));
    let before = entries(&m);
    let compaction = m.state().lock().unwrap().log.compaction().clone();
    assert!(compaction.stubbed_to(&old.node_id) >= old.seq);
    let last = own_seq(&m);
    drop(m);

    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(entries(&m), before, "stubs reload as stubs, at the same seqs");
    assert!(entries(&m).iter().filter(|e| e.seq == old.seq && e.node_id == old.node_id).all(|e| e.is_stub()));
    assert_eq!(m.state().lock().unwrap().log.compaction(), &compaction);
    assert_eq!(m.record(VOICES_TYPE, "clip.v1").unwrap(), bytes(MIB, 2));
    assert!(m.prune().unwrap().stubbed.is_empty(), "nothing left to prune");
    m.write_record(CONTEXT_TYPE, "c/m/1", b"x").unwrap();
    assert_eq!(own_seq(&m), last + 1, "seqs carry on past the stubs");
}

#[test]
fn the_log_shrinks_when_a_voice_is_replaced_or_deleted() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a");
    let m = Membership::create(&dir, "a").unwrap();
    m.write_record(VOICES_TYPE, "meta.v1", br#"{"v":1,"id":"v1"}"#).unwrap();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(4 * MIB, 1)).unwrap();
    let (one, _) = m.log_disk();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(4 * MIB, 2)).unwrap();
    let (two, _) = m.log_disk();
    let legacy_two = legacy_size(&m);
    m.prune().unwrap();
    let (replaced, _) = m.log_disk();
    m.write_record(VOICES_TYPE, "meta.v1", &tombstone("v1")).unwrap();
    m.write_record(VOICES_TYPE, "clip.v1", &[0]).unwrap();
    m.prune().unwrap();
    let (deleted, _) = m.log_disk();
    let legacy_deleted = legacy_size(&m);
    eprintln!(
        "4 MiB voice: one {one} B; replaced {two} B (log.json {legacy_two} B), pruned {replaced} B; deleted+pruned {deleted} B (log.json {legacy_deleted} B)"
    );
    assert!(two > one + 3 * MIB as u64, "both clips on disk before pruning");
    assert!(replaced < one + MIB as u64 / 4, "the replaced clip left the disk: {replaced} vs {one}");
    assert!(deleted < 256 * 1024, "the deleted clip left the disk: {deleted}");
    assert!(m.record(VOICES_TYPE, "clip.v1").unwrap() == [0]);
}

#[test]
fn a_32_mib_voice_no_longer_balloons_the_log() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a");
    let m = Membership::create(&dir, "a").unwrap();
    let clip = bytes(32 * MIB, 7);
    let t = Instant::now();
    m.write_record(VOICES_TYPE, "clip.big", &clip).unwrap();
    let (first, _) = m.log_disk();
    for i in 0..10 {
        m.write_record(CONTEXT_TYPE, &format!("c/m/{i}"), b"small").unwrap();
    }
    let (after, segs) = m.log_disk();
    let legacy = legacy_size(&m);
    eprintln!(
        "32 MiB voice: {first} B on disk after its write, {after} B in {segs} segments after 10 more saves; log.json would be {legacy} B, rewritten whole on each of the 11 saves ({:?})",
        t.elapsed()
    );
    assert!(first < 33 * MIB as u64, "about the clip's own size: {first}");
    assert!(after - first < 64 * 1024, "small saves append small segments: {first} -> {after}");
    assert!(legacy > 3 * after as usize, "log.json was several times the clip: {legacy}");

    // Replaced by another 32 MiB clip and pruned: one clip's worth again.
    m.write_record(VOICES_TYPE, "clip.big", &bytes(32 * MIB, 8)).unwrap();
    m.prune().unwrap();
    let (pruned, _) = m.log_disk();
    eprintln!("32 MiB voice replaced and pruned: {pruned} B");
    assert!(pruned < 33 * MIB as u64, "{pruned}");
    drop(m);
    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(m.record(VOICES_TYPE, "clip.big").unwrap(), bytes(32 * MIB, 8));
}

#[test]
fn a_crash_mid_write_leaves_the_log_whole() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a");
    let m = Membership::create(&dir, "a").unwrap();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(MIB, 1)).unwrap();
    m.write_record(CONTEXT_TYPE, "c/m/1", b"x").unwrap();
    let seg_full = oplog_files(&dir).into_iter().filter(|f| f.starts_with("seg-")).collect::<Vec<_>>();
    let saved_full: Vec<Vec<u8>> = seg_full.iter().map(|f| std::fs::read(dir.join("oplog").join(f)).unwrap()).collect();
    m.write_record(VOICES_TYPE, "clip.v1", &bytes(MIB, 2)).unwrap();
    m.prune().unwrap();
    let before = entries(&m);
    drop(m);

    let o = dir.join("oplog");
    // A segment write that died before its rename: a torn temporary file.
    let real = std::fs::read(o.join(&seg_full[0])).unwrap();
    std::fs::write(o.join(".seg-0000000999.cbor.4242.0.tmp"), &real[..real.len() / 2]).unwrap();
    // A prune that died after its rewrite and a merge that died before removing its inputs:
    // the pre-prune segments, full entries and all, under new numbers next to the stubbed ones.
    for (i, b) in saved_full.iter().enumerate() {
        std::fs::write(o.join(format!("seg-{:010}.cbor", 500 + i)), b).unwrap();
    }
    // The watermark write that never happened.
    let _ = std::fs::remove_file(o.join("compaction.cbor"));

    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(entries(&m), before, "stubs win over the stale full copies; the torn write is ignored");
    assert!(!oplog_files(&dir).iter().any(|f| f.ends_with(".tmp")), "the torn temporary file is removed");
    assert_eq!(m.record(VOICES_TYPE, "clip.v1").unwrap(), bytes(MIB, 2));
    let (disk, _) = m.log_disk();
    assert!(disk < MIB as u64 + MIB as u64 / 2, "the stale full copies were rewritten as stubs: {disk} B");
    m.write_record(CONTEXT_TYPE, "c/m/2", b"y").unwrap();
    drop(m);
    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(m.record(CONTEXT_TYPE, "c/m/2").unwrap(), b"y");
}

#[test]
fn small_segments_merge_and_big_ones_stay() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("a");
    let m = Membership::create(&dir, "a").unwrap();
    m.write_record(VOICES_TYPE, "clip.big", &bytes(5 * MIB, 3)).unwrap();
    for i in 0..40 {
        m.write_record(CONTEXT_TYPE, &format!("c/m/{i}"), b"small").unwrap();
    }
    let (_, segs) = m.log_disk();
    assert!(segs <= ymir_core::oplog_store::MERGE_AT + 1, "{segs} segments");
    let before = entries(&m);
    drop(m);
    let m = Membership::open(&dir).unwrap().unwrap();
    assert_eq!(entries(&m), before);
}

// ---- two devices over loopback ----

fn addrs(n: &SyncNode) -> Vec<Multiaddr> {
    n.reachable_addrs().into_iter().map(|a| a.parse().unwrap()).collect()
}

fn pull(st: &Arc<Mutex<SyncState>>, node: &SyncNode, from: &SyncNode, typ: &str) -> Option<String> {
    weirdnet_sync::pull_from_shared(st, node, from.peer_id(), &addrs(from), typ).error.map(|e| e.to_string())
}

fn node(m: &Membership) -> Arc<SyncNode> {
    Arc::new(weirdnet_sync::start_node(m.node_key().clone(), weirdnet_sync::node_config(true), m.state()).unwrap())
}

fn wait(what: &str, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !f() {
        assert!(Instant::now() < deadline, "waiting for {what}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_peer_with_pre_prune_state_interoperates_and_tombstones_wait_for_every_peer() {
    let tmp = tempfile::tempdir().unwrap();
    let a = Membership::create(&tmp.path().join("a"), "a").unwrap();
    a.write_record(VOICES_TYPE, "meta.x", br#"{"v":1}"#).unwrap();
    let user = a.user_keypair().unwrap();
    let bkey = Keypair::generate_ed25519();
    let bpeer = bkey.public().to_peer_id().to_string();
    let bcert = Roster::self_certify(&WEIRDNET, &user, &bpeer, "b", 1).unwrap();
    a.approve(bcert.clone()).unwrap();
    let b = Membership::adopt(&tmp.path().join("b"), bkey, &a.seed().unwrap().0, bcert, &a.link_settings()).unwrap();
    a.set_voices_sync(true);
    b.set_voices_sync(true);
    let (an, bn) = (node(&a), node(&b));
    let apeer = a.peer_id().to_string();
    let a_tick = || a.tick(&an, &|c| if c.peer_id == bpeer { addrs(&bn) } else { Vec::new() });
    let b_tick = || b.tick(&bn, &|c| if c.peer_id == apeer { addrs(&an) } else { Vec::new() });
    wait("b holds the key chain", || {
        let _ = pull(&b.state(), &bn, &an, SYNC_TYPE);
        b.write_record(VOICES_TYPE, "meta.b", br#"{"v":1}"#).is_ok()
    });

    // b holds voice x's first clip.
    let v1 = bytes(MIB, 11);
    a.write_record(VOICES_TYPE, "clip.x", &v1).unwrap();
    wait("v1 on b", || {
        let _ = pull(&b.state(), &bn, &an, VOICES_TYPE);
        b.record(VOICES_TYPE, "clip.x").as_deref() == Some(&v1[..])
    });
    let v1_entry = of(&a, "clip.x").into_iter().find(|e| !e.is_stub()).unwrap();

    // a replaces it and prunes; b has not pruned (pre-prune state: v1 in full).
    let v2 = bytes(MIB, 12);
    a.write_record(VOICES_TYPE, "clip.x", &v2).unwrap();
    let p = a.prune().unwrap();
    assert!(p.stubbed.iter().any(|(n, s)| n.0 == apeer && *s == v1_entry.seq), "{p:?}");
    assert!(p.chunks > 0);

    // b pulls from the pruned a: it gets v2, and never a stub.
    wait("v2 on b", || {
        let _ = pull(&b.state(), &bn, &an, VOICES_TYPE);
        b.record(VOICES_TYPE, "clip.x").as_deref() == Some(&v2[..])
    });
    assert!(!entries(&b).iter().any(|e| e.is_stub()), "stubs never go over the wire");
    assert!(entries(&b).iter().any(|e| e.node_id.0 == apeer && e.seq == v1_entry.seq && !e.is_stub()), "b still holds v1 in full");

    // a pulls from b, which serves the old v1 entries in full: a's stubs stay stubs.
    let _ = pull(&a.state(), &an, &bn, VOICES_TYPE);
    assert!(entries(&a).iter().any(|e| e.node_id.0 == apeer && e.seq == v1_entry.seq && e.is_stub()));
    assert_eq!(a.record(VOICES_TYPE, "clip.x").unwrap(), v2);

    // b prunes its own copy the same way.
    let pb = b.prune().unwrap();
    assert!(pb.stubbed.iter().any(|(n, s)| n.0 == apeer && *s == v1_entry.seq), "{pb:?}");

    // The byte-identical rewrite: v1 again. It is sealed with a fresh nonce, so its chunks are
    // new ones, never the pruned ones another node may lack; b reads it whole.
    a.write_record(VOICES_TYPE, "clip.x", &v1).unwrap();
    let again = of(&a, "clip.x").into_iter().max_by_key(|e| e.seq).unwrap();
    let (old, new) = (chunks_of(&v1_entry), chunks_of(&again));
    assert!(!old.is_empty() && !new.is_empty());
    assert!(old.iter().all(|h| !new.contains(h)), "a byte-identical rewrite reused a chunk");
    wait("v1 again on b", || {
        let _ = pull(&b.state(), &bn, &an, VOICES_TYPE);
        b.record(VOICES_TYPE, "clip.x").as_deref() == Some(&v1[..])
    });

    // Delete x. Even past the tombstone age, a keeps the delete until b says it applied it.
    a.write_record(VOICES_TYPE, "clip.x", &[0]).unwrap();
    a.write_record(VOICES_TYPE, "meta.x", &tombstone("x")).unwrap();
    let later = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64) + weirdnet_sync::TOMBSTONE_GC_MS + 1;
    assert_eq!(a.prune_at(later).unwrap().tombstones, 0, "b has not applied the delete");
    assert!(a.record_ids(VOICES_TYPE).contains(&"meta.x".to_string()));

    // b's sync pass applies it and publishes `applied/<b>`; a's pass brings that in.
    wait("b applied the delete", || {
        b_tick();
        b.record(VOICES_TYPE, "meta.x").is_some_and(|v| v == tombstone("x"))
    });
    wait("a knows b applied it", || {
        a_tick();
        a.prune_at(later).unwrap().tombstones > 0 || !a.record_ids(VOICES_TYPE).contains(&"meta.x".to_string())
    });
    let ids = a.record_ids(VOICES_TYPE);
    assert!(!ids.contains(&"meta.x".to_string()) && !ids.contains(&"clip.x".to_string()), "{ids:?}");
    assert!(ids.contains(&"meta.b".to_string()), "other voices stay");
    // Not before its age, though: a fresh delete of b's voice stays.
    b.write_record(VOICES_TYPE, "meta.b", &tombstone("b")).unwrap();
    let _ = pull(&a.state(), &an, &bn, VOICES_TYPE);
    a.prune().unwrap();
    assert!(a.record_ids(VOICES_TYPE).contains(&"meta.b".to_string()));
}

#[test]
fn two_writers_of_one_directory_never_overwrite_each_other() {
    use ymir_core::oplog_store::SegmentStore;
    let tmp = tempfile::tempdir().unwrap();
    let m = Membership::create(&tmp.path().join("a"), "a").unwrap();
    for i in 0..4 {
        m.write_record(CONTEXT_TYPE, &format!("c/m/{i}"), b"x").unwrap();
    }
    let all = entries(&m);
    let dir = tmp.path().join("b");
    // `ymird` and a `ymirctl pool` command, say, both opened the directory empty.
    let (mut one, _) = SegmentStore::open(&dir).unwrap();
    let (mut two, _) = SegmentStore::open(&dir).unwrap();
    one.write_new(all[..2].to_vec()).unwrap();
    two.write_new(all[2..].to_vec()).unwrap();
    let (_, loaded) = SegmentStore::open(&dir).unwrap();
    assert_eq!(loaded.entries, all);
}
