//! The stored-voice store against the machine's real OS keychain (Secret Service on Linux, Keychain on macOS,
//! Credential Manager on Windows). Ignored by default, and never part of CI: it writes a throwaway entry
//! (service `ymir-keychaincheck-<random>`, never the `ymir` / `voices-node-key` entry a node uses) into the
//! user's keychain and deletes it again. It touches no Ymir home, node or real voice (the store lives in a
//! temporary folder), and prints no key, clip or transcript.
//!
//! Run, with the keychain unlocked:
//!   YMIR_KEYCHAIN_CHECK=live cargo test -p ymir-core --test real_keyring -- --ignored --nocapture
//! and the no-keychain case, with the session bus pointed at nothing:
//!   YMIR_KEYCHAIN_CHECK=none DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent/bus \
//!     cargo test -p ymir-core --test real_keyring -- --ignored --nocapture

use std::io::Read;
use std::sync::Arc;

use ymir_core::voices::keys::{KeyProvider, NativeKeyring, OsKeyring};
use ymir_core::voices::store::VoiceStore;
use ymir_core::voices::{ConsentInput, Limits, NewVoice, code};

fn mode() -> String {
    std::env::var("YMIR_KEYCHAIN_CHECK").unwrap_or_default()
}

/// A mono 16-bit 16 kHz WAV of `ms` milliseconds: a synthetic pattern, not speech.
fn wav(ms: u32) -> Vec<u8> {
    let frames = (16_000 * ms / 1000) as usize;
    let mut data = Vec::new();
    for i in 0..frames {
        data.extend_from_slice(&(((i % 97) as i16 - 48) * 301).to_le_bytes());
    }
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&16_000u32.to_le_bytes());
    w.extend_from_slice(&32_000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    w
}

fn new_voice(name: &str) -> NewVoice {
    NewVoice {
        name: name.into(),
        description: Some("keychain check".into()),
        audio: wav(1500),
        ref_text: Some("zebra quartz marmalade".into()),
        consent: ConsentInput::own_voice(),
    }
}

/// Deletes the throwaway entries even when an assertion fails.
struct Cleanup(Vec<OsKeyring>);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for k in &self.0 {
            let r = k.delete_entry();
            eprintln!("cleanup: throwaway keychain entry deleted: {}", r.is_ok());
        }
    }
}

fn scratch() -> tempfile::TempDir {
    let base = std::env::var("YMIR_KEYCHAIN_CHECK_DIR").unwrap_or_else(|_| std::env::temp_dir().display().to_string());
    tempfile::Builder::new().prefix("ymir-keychaincheck-").tempdir_in(base).unwrap()
}

#[test]
#[ignore = "writes a throwaway entry into the real OS keychain; run by hand"]
fn the_real_keychain_holds_the_node_key() {
    if mode() != "live" {
        eprintln!("skipped: YMIR_KEYCHAIN_CHECK is not `live`");
        return;
    }
    let mut id = [0u8; 6];
    getrandom::fill(&mut id).unwrap();
    let tag: String = id.iter().map(|b| format!("{b:02x}")).collect();
    let service = format!("ymir-keychaincheck-{tag}");
    let service2 = format!("ymir-keychaincheck-other-{tag}");
    let keys = OsKeyring::native_named(&service, "voices-node-key").expect("the Secret Service is reachable");
    let other = OsKeyring::native_named(&service2, "voices-node-key").unwrap();
    let _cleanup = Cleanup(vec![keys.clone(), other.clone()]);

    // 1. The keychain answers, and holds nothing for a fresh throwaway entry.
    assert!(keys.load().expect("the keychain answers").is_none(), "a fresh entry has no key");
    // 2. Create, then read back the same 32 bytes (compared, never printed).
    let made = keys.create().expect("the keychain stores a key");
    let again = keys.load().unwrap().expect("the key is there");
    assert_eq!(*made, *again);
    eprintln!("ok: key created in the real keychain and read back (32 bytes, not shown)");

    // 3. Seal and unseal a synthetic voice through the real keychain.
    let home = scratch();
    let dir = home.path().join("voices");
    let store = VoiceStore::new(dir.clone(), Limits::default(), 90, Arc::new(keys.clone()), "keychain-check");
    let clip = wav(1500);
    let v = store.add(new_voice("Check Voice")).expect("add");
    assert_eq!(store.status().state, "ready");
    let r = store.resolve_for_speech("Check Voice").expect("resolve");
    assert_eq!(&r.audio[..], &clip[..], "the clip comes back byte for byte");
    assert_eq!(r.ref_text.as_deref(), Some("zebra quartz marmalade"));
    eprintln!("ok: voice sealed and unsealed through the real keychain");

    // Nothing readable on disk.
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        let b = std::fs::read(e.path()).unwrap();
        assert!(!b.windows(4).any(|w| w == b"RIFF"), "a clip marker on disk in {:?}", e.file_name());
        assert!(!b.windows(5).any(|w| w == b"zebra"), "the transcript on disk in {:?}", e.file_name());
        assert!(!b.windows(11).any(|w| w == b"Check Voice"), "the name on disk in {:?}", e.file_name());
    }
    eprintln!("ok: nothing readable on disk");

    // 4. A new provider and store (a restart) reads the voice back.
    let store2 = VoiceStore::new(
        dir.clone(),
        Limits::default(),
        90,
        Arc::new(OsKeyring::native_named(&service, "voices-node-key").unwrap()),
        "keychain-check",
    );
    assert_eq!(store2.list().unwrap().voices.len(), 1);
    assert_eq!(&store2.resolve_for_speech(&v.id).unwrap().audio[..], &clip[..]);
    eprintln!("ok: a restarted store reads the voice with the keychain's key");

    // 5. A keychain without the key (another throwaway entry, empty) opens nothing and makes no new key.
    let lost = VoiceStore::new(dir.clone(), Limits::default(), 90, Arc::new(other.clone()), "keychain-check");
    let e = lost.resolve_for_speech(&v.id).expect_err("no key, no voice");
    assert_eq!(e.code, code::STORE_UNAVAILABLE, "{e}");
    assert!(other.load().unwrap().is_none(), "a lost key is not replaced by a new one");
    assert_eq!(lost.status().state, "unavailable");
    eprintln!("ok: a keychain with no key refuses and makes none");

    // 6. Delete overwrites with zeros, then unlinks. A hard link keeps the inode readable to prove it.
    let clip_path = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "clip")).unwrap();
    let meta_path = clip_path.with_extension("meta");
    let (clip_link, meta_link) = (home.path().join("clip.link"), home.path().join("meta.link"));
    std::fs::hard_link(&clip_path, &clip_link).unwrap();
    std::fs::hard_link(&meta_path, &meta_link).unwrap();
    let sealed_len = std::fs::metadata(&clip_path).unwrap().len();
    assert!(sealed_len > 0);
    store.remove(&v.id).expect("remove");
    assert!(!clip_path.exists() && !meta_path.exists(), "unlinked");
    for link in [&clip_link, &meta_link] {
        let mut b = Vec::new();
        std::fs::File::open(link).unwrap().read_to_end(&mut b).unwrap();
        assert!(!b.is_empty() && b.iter().all(|x| *x == 0), "the old bytes are zeros ({})", link.file_name().unwrap().to_string_lossy());
    }
    assert!(store.list().unwrap().voices.is_empty());
    eprintln!("ok: delete overwrote the clip and record with zeros ({sealed_len} bytes) and unlinked them");
}

#[test]
#[ignore = "run by hand with the session bus pointed at nothing"]
fn no_keychain_means_no_voices_and_no_plaintext() {
    if mode() != "none" {
        eprintln!("skipped: YMIR_KEYCHAIN_CHECK is not `none`");
        return;
    }
    let bus = std::env::var("DBUS_SESSION_BUS_ADDRESS").unwrap_or_default();
    assert!(bus.contains("/nonexistent/"), "this test needs DBUS_SESSION_BUS_ADDRESS pointed at nothing, got {bus:?}");
    let home = scratch();
    let dir = home.path().join("voices");
    // The production provider, as ymird builds it.
    let store = VoiceStore::new(dir.clone(), Limits::default(), 90, Arc::new(NativeKeyring::new()), "keychain-check");
    let st = store.status();
    assert_eq!(st.state, "unavailable", "{st:?}");
    eprintln!("ok: status is unavailable: {}", st.reason.as_deref().unwrap_or(""));
    let e = store.add(new_voice("Check Voice")).expect_err("add is refused");
    assert_eq!(e.code, code::STORE_UNAVAILABLE, "{e}");
    eprintln!("ok: add refused with {}", e.code);
    let e = store.resolve_for_speech("Check Voice").expect_err("speech is refused");
    assert_eq!(e.code, code::STORE_UNAVAILABLE, "{e}");
    // Nothing was written: no voice, no key check, no audit row, no clip bytes anywhere in the folder.
    let files: Vec<_> = std::fs::read_dir(&dir).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    for f in &files {
        let b = std::fs::read(f).unwrap_or_default();
        assert!(!b.windows(4).any(|w| w == b"RIFF"), "plaintext clip written to {f:?}");
        assert!(!f.extension().is_some_and(|x| x == "clip" || x == "meta"), "a voice file was written: {f:?}");
    }
    eprintln!("ok: nothing written ({} files in the folder)", files.len());
}
