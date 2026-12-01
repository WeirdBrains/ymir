//! Store tests. Keys come from `MemoryKeys`: no test touches a real OS keyring or any Ymir node.

use std::sync::Arc;

use super::keys::{KeyProvider, MemoryKeys};
use super::store::{VoiceStore, check_wav};
use super::*;

/// A mono 16-bit WAV of `ms` milliseconds at 16 kHz, a recognisable pattern (not silence).
fn wav(ms: u32) -> Vec<u8> {
    wav_with(ms, 16_000, 1, 16)
}

fn wav_with(ms: u32, rate: u32, channels: u16, bits: u16) -> Vec<u8> {
    let frames = (u64::from(rate) * u64::from(ms) / 1000) as usize;
    let block = usize::from(channels) * usize::from(bits / 8);
    let mut data = Vec::with_capacity(frames * block);
    for i in 0..frames * usize::from(channels) {
        let s = ((i % 97) as i16 - 48) * 301;
        if bits == 16 {
            data.extend_from_slice(&s.to_le_bytes());
        } else {
            data.push((s >> 8) as u8 ^ 0x5a);
        }
    }
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&channels.to_le_bytes());
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * block as u32).to_le_bytes());
    w.extend_from_slice(&(block as u16).to_le_bytes());
    w.extend_from_slice(&bits.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    w
}

fn new_voice(name: &str) -> NewVoice {
    NewVoice {
        name: name.into(),
        description: Some("my narrator voice".into()),
        audio: wav(1500),
        ref_text: Some("zebra quartz marmalade".into()),
        consent: ConsentInput::own_voice(),
    }
}

struct Fx {
    dir: tempfile::TempDir,
    keys: Arc<MemoryKeys>,
}

impl Fx {
    fn new() -> Self {
        Self { dir: tempfile::tempdir().unwrap(), keys: MemoryKeys::new() }
    }

    fn store_with(&self, keys: Arc<dyn KeyProvider>, limits: Limits) -> VoiceStore {
        VoiceStore::new(self.dir.path().join("voices"), limits, 90, keys, "test-device")
    }

    fn store(&self) -> VoiceStore {
        self.store_with(self.keys.clone(), Limits::default())
    }

    fn files(&self) -> Vec<std::path::PathBuf> {
        std::fs::read_dir(self.dir.path().join("voices")).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default()
    }
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn add_list_show_and_resolve_round_trip() {
    let fx = Fx::new();
    let s = fx.store();
    let v = s.add(new_voice("Narrator")).unwrap();
    assert!(is_voice_id(&v.id));
    assert_eq!((v.state, v.clone, v.stored), (State::Ready, true, true));
    assert_eq!(v.consent.basis, "self");
    assert_eq!(v.audio.duration_ms, 1500);
    assert_eq!(v.audio.sample_rate, 16_000);

    let l = s.list().unwrap();
    assert_eq!(l.voices.len(), 1);
    assert!(l.voices[0].ref_text.is_none(), "a list carries no transcript");
    assert!(l.voices[0].has_ref_text);
    assert_eq!(l.limits, Limits::default());
    assert_eq!(l.consent_statement.version, STATEMENT_VERSION);
    assert_eq!((l.store.state.as_str(), l.store.voices), ("ready", 1));

    let shown = s.get("narrator").unwrap();
    assert_eq!(shown.ref_text.as_deref(), Some("zebra quartz marmalade"));
    assert_eq!(s.get(&v.id).unwrap().name, "Narrator");

    let r = s.resolve_for_speech("NARRATOR").unwrap();
    assert_eq!(&r.audio[..], &new_voice("x").audio[..]);
    assert_eq!((r.format.as_str(), r.ref_text.as_deref()), ("wav", Some("zebra quartz marmalade")));
}

#[test]
fn nothing_readable_is_on_disk() {
    let fx = Fx::new();
    let s = fx.store();
    let clip = new_voice("x").audio;
    s.add(new_voice("Secret Narrator")).unwrap();
    s.record_use("voice_aaaaaaaaaaaaaaaa", "m", "n", 3);
    assert!(fx.files().len() >= 4, "{:?}", fx.files());
    for f in fx.files() {
        let b = std::fs::read(&f).unwrap();
        for needle in [&clip[44..300], b"RIFF", b"Secret Narrator", b"narrator voice", b"zebra quartz", b"basis", b"self", b"consent"] {
            assert!(!contains(&b, needle), "{} holds `{}`", f.display(), String::from_utf8_lossy(needle));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600, "{}", f.display());
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(fx.dir.path().join("voices")).unwrap().permissions().mode() & 0o777, 0o700);
    }
}

#[test]
fn no_keyring_holds_no_voices_and_writes_nothing() {
    let fx = Fx::new();
    let s = fx.store_with(MemoryKeys::unavailable("no Secret Service"), Limits::default());
    let e = s.add(new_voice("Narrator")).unwrap_err();
    assert_eq!(e.code, code::STORE_UNAVAILABLE);
    assert!(e.message.contains("no Secret Service"), "{e}");
    assert!(fx.files().is_empty(), "no plaintext fallback: {:?}", fx.files());
    assert_eq!(s.list().unwrap_err().code, code::STORE_UNAVAILABLE);
    assert_eq!(s.status().state, "unavailable");
    assert_eq!(s.resolve_for_speech("Narrator").unwrap_err().code, code::STORE_UNAVAILABLE);
}

#[test]
fn an_empty_store_lists_nothing_and_does_not_make_a_key() {
    let fx = Fx::new();
    let s = fx.store();
    let l = s.list().unwrap();
    assert!(l.voices.is_empty());
    assert_eq!(l.store.state, "ready");
    assert!(fx.keys.load().unwrap().is_none(), "listing makes no key");
    assert_eq!(s.get("nobody").unwrap_err().code, code::NOT_FOUND);
    assert_eq!(s.resolve_for_speech("nobody").unwrap_err().code, code::NOT_FOUND);
}

#[test]
fn a_lost_or_different_key_never_opens_the_voices() {
    let fx = Fx::new();
    fx.store().add(new_voice("Narrator")).unwrap();
    // The keychain lost the key: refuse, and do not mint a new one over existing voices.
    fx.keys.forget();
    let s = fx.store();
    assert_eq!(s.list().unwrap_err().code, code::STORE_UNAVAILABLE);
    assert_eq!(s.add(new_voice("Another")).unwrap_err().code, code::STORE_UNAVAILABLE);
    assert!(fx.keys.load().unwrap().is_none());
    // A different key.
    let other = MemoryKeys::new();
    other.create().unwrap();
    let s = fx.store_with(other, Limits::default());
    let e = s.resolve_for_speech("Narrator").unwrap_err();
    assert_eq!(e.code, code::STORE_UNAVAILABLE);
    assert!(e.message.contains("different or replaced key"), "{e}");
}

#[test]
fn a_new_store_instance_reads_what_an_old_one_wrote() {
    let fx = Fx::new();
    let id = fx.store().add(new_voice("Narrator")).unwrap().id;
    let s = fx.store();
    assert_eq!(s.get(&id).unwrap().name, "Narrator");
}

#[test]
fn consent_is_the_owners_own_only() {
    let fx = Fx::new();
    let s = fx.store();
    let mut v = new_voice("Narrator");
    v.consent.confirmed = false;
    assert_eq!(s.add(v).unwrap_err().code, code::NEEDS_CONSENT);
    for basis in ["permission", "someone", ""] {
        let mut v = new_voice("Narrator");
        v.consent.basis = basis.into();
        let e = s.add(v).unwrap_err();
        assert_eq!(e.code, code::NEEDS_CONSENT, "{basis}");
    }
    let mut v = new_voice("Narrator");
    v.consent.statement_version = 0;
    assert_eq!(s.add(v).unwrap_err().code, code::NEEDS_CONSENT);
    assert!(fx.files().is_empty(), "a refused voice leaves nothing: {:?}", fx.files());
    assert!(s.add(new_voice("Narrator")).is_ok());
}

#[test]
fn disable_refuses_use_and_enable_needs_consent_again() {
    let fx = Fx::new();
    let s = fx.store();
    let id = s.add(new_voice("Narrator")).unwrap().id;
    let d = s.disable("narrator").unwrap();
    assert_eq!(d.state, State::Disabled);
    assert!(d.consent.withdrawn_at.is_some());
    assert_eq!(s.resolve_for_speech(&id).unwrap_err().code, code::CONSENT_WITHDRAWN);
    let mut c = ConsentInput::own_voice();
    c.basis = "permission".into();
    assert_eq!(s.enable("Narrator", c).unwrap_err().code, code::NEEDS_CONSENT);
    let mut c = ConsentInput::own_voice();
    c.confirmed = false;
    assert_eq!(s.enable("Narrator", c).unwrap_err().code, code::NEEDS_CONSENT);
    assert_eq!(s.resolve_for_speech(&id).unwrap_err().code, code::CONSENT_WITHDRAWN);
    let e = s.enable("Narrator", ConsentInput::own_voice()).unwrap();
    assert_eq!((e.state, e.consent.withdrawn_at), (State::Ready, None));
    assert!(s.resolve_for_speech(&id).is_ok());
}

#[test]
fn names_are_checked_and_unique_ignoring_case() {
    let fx = Fx::new();
    let s = fx.store();
    for bad in ["", " lead", "trail ", "semi;colon", "slash/name", "new\nline", &"x".repeat(65), "voice_abcdefghijklmnop"] {
        assert_eq!(s.add(new_voice(bad)).unwrap_err().code, code::BAD_NAME, "{bad:?}");
    }
    assert!(s.add(new_voice("Anna")).is_ok());
    assert_eq!(s.add(new_voice("anna")).unwrap_err().code, code::NAME_TAKEN);
    assert!(s.add(new_voice("Anna 2.0-b_c")).is_ok());
    let mut v = new_voice("Descr");
    v.description = Some("d".repeat(201));
    assert_eq!(s.add(v).unwrap_err().code, code::BAD_NAME);
}

#[test]
fn wav_rules() {
    let fx = Fx::new();
    let s = fx.store();
    let add = |audio: Vec<u8>| {
        let mut v = new_voice("W");
        v.audio = audio;
        s.add(v).unwrap_err()
    };
    assert_eq!(add(b"not a wav at all, just text".to_vec()).code, code::BAD_AUDIO);
    assert_eq!(add(wav_with(1500, 16_000, 3, 16)).code, code::BAD_AUDIO);
    assert_eq!(add(wav_with(1500, 4_000, 1, 16)).code, code::BAD_AUDIO);
    assert_eq!(add(wav_with(1500, 96_000, 1, 16)).code, code::BAD_AUDIO);
    assert_eq!(add(wav_with(1500, 16_000, 1, 8)).code, code::BAD_AUDIO);
    assert_eq!(add(wav(200)).code, code::BAD_AUDIO, "under half a second");
    assert!(check_wav(&wav_with(1500, 48_000, 2, 16)).is_ok());
    assert!(fx.files().is_empty());
}

#[test]
fn caps_are_enforced_and_configurable() {
    let fx = Fx::new();
    // Defaults: 30 s a clip.
    let s = fx.store();
    let mut v = new_voice("Long");
    v.audio = wav(31_000);
    let e = s.add(v).unwrap_err();
    assert_eq!(e.code, code::TOO_LONG);
    assert!(e.message.contains("max_reference_seconds"), "{e}");

    // A smaller clip size.
    let section = VoiceSection { max_reference_mib: 1, max_total_mib: 2, ..Default::default() };
    let s = fx.store_with(MemoryKeys::new(), section.limits());
    let mut v = new_voice("Big");
    v.audio = wav(40_000); // 1.28 MB > 1 MiB, and > 30 s
    assert_eq!(s.add(v).unwrap_err().code, code::TOO_LARGE);

    // Raised seconds admit a longer clip.
    let section = VoiceSection { max_reference_seconds: 60, ..Default::default() };
    let s = fx.store_with(fx.keys.clone(), section.limits());
    let mut v = new_voice("Longer");
    v.audio = wav(31_000);
    assert!(s.add(v).is_ok());

    // Voice count.
    let fx = Fx::new();
    let section = VoiceSection { max_voices: 2, ..Default::default() };
    let s = fx.store_with(fx.keys.clone(), section.limits());
    s.add(new_voice("A")).unwrap();
    s.add(new_voice("B")).unwrap();
    let e = s.add(new_voice("C")).unwrap_err();
    assert_eq!(e.code, code::LIMIT);
    assert!(e.message.contains("max_voices"), "{e}");
    s.remove("A").unwrap();
    assert!(s.add(new_voice("C")).is_ok());

    // Total size: each clip is about 48 KB.
    let fx = Fx::new();
    let limits = Limits { max_total_bytes: 100_000, ..Limits::default() };
    let s = fx.store_with(fx.keys.clone(), limits);
    s.add(new_voice("A")).unwrap();
    s.add(new_voice("B")).unwrap();
    let e = s.add(new_voice("C")).unwrap_err();
    assert_eq!(e.code, code::LIMIT);
    assert!(e.message.contains("max_total_mib"), "{e}");

    // Transcript length.
    let fx = Fx::new();
    let s = fx.store_with(fx.keys.clone(), VoiceSection { max_ref_text_chars: 10, ..Default::default() }.limits());
    let mut v = new_voice("T");
    v.ref_text = Some("x".repeat(11));
    assert_eq!(s.add(v).unwrap_err().code, code::BAD_TEXT);
}

#[test]
fn section_defaults_bounds_and_toml() {
    let d = VoiceSection::default();
    assert_eq!((d.max_voices, d.max_total_mib, d.max_reference_seconds, d.max_reference_mib), (32, 256, 30, 30));
    assert!(d.validate().is_ok());
    assert!(d.is_default());
    assert_eq!(Limits::default().max_total_bytes, 256 << 20);

    let c: crate::config::NodeConfig = toml::from_str("[voices]\nmax_voices = 64\nmax_reference_seconds = 120\nstore = \"off\"\n").unwrap();
    assert_eq!((c.voices.max_voices, c.voices.max_reference_seconds, c.voices.store), (64, 120, StoreMode::Off));
    assert!(c.validate().is_ok());
    assert_eq!(c.voices.max_total_mib, 256, "unset keys keep the default");
    // A default section is not written back.
    assert!(!crate::config::NodeConfig::default().to_toml().unwrap().contains("[voices]"));
    assert!(c.to_toml().unwrap().contains("[voices]"));

    let bad = |t: &str| {
        toml::from_str::<crate::config::NodeConfig>(t).map(|c| c.validate()).map_err(anyhow::Error::from).and_then(|r| r).unwrap_err().to_string()
    };
    assert!(bad("[voices]\nmax_voices = 0").contains("max_voices"));
    assert!(bad("[voices]\nmax_voices = 257").contains("1 to 256"));
    assert!(bad("[voices]\nmax_total_mib = 4097").contains("max_total_mib"));
    assert!(bad("[voices]\nmax_reference_seconds = 301").contains("max_reference_seconds"));
    assert!(bad("[voices]\nmax_reference_mib = 31").contains("30 MiB"));
    assert!(bad("[voices]\nmax_ref_text_chars = 20001").contains("max_ref_text_chars"));
    assert!(bad("[voices]\naudit_days = 0").contains("audit_days"));
    assert!(bad("[voices]\nmax_total_mib = 10").contains("one clip would not fit"));
    assert!(bad("[voices]\nstore = \"maybe\"").contains("maybe"));
    // The removed consent knobs are not accepted anywhere.
    assert!(bad("[voices]\npermission = true").contains("permission"));
    assert!(bad("[voices]\nspeaker_name = \"x\"").contains("speaker_name"));
}

#[test]
fn edit_renames_and_clears() {
    let fx = Fx::new();
    let s = fx.store();
    s.add(new_voice("A")).unwrap();
    s.add(new_voice("B")).unwrap();
    assert_eq!(s.edit("A", Edit::default()).unwrap_err().code, code::NOTHING_TO_CHANGE);
    assert_eq!(s.edit("A", Edit { name: Some("b".into()), ..Default::default() }).unwrap_err().code, code::NAME_TAKEN);
    let v = s.edit("A", Edit { name: Some("Alpha".into()), description: Some(String::new()), ref_text: Some("  ".into()) }).unwrap();
    assert_eq!((v.name.as_str(), v.description.as_str(), v.has_ref_text), ("Alpha", "", false));
    assert_eq!(s.get("alpha").unwrap().ref_text, None);
    assert_eq!(s.get("A").unwrap_err().code, code::NOT_FOUND);
    // The audio and consent do not change on an edit.
    assert!(s.resolve_for_speech("Alpha").is_ok());
}

#[test]
fn remove_overwrites_and_leaves_an_audit_row_without_content() {
    let fx = Fx::new();
    let s = fx.store();
    let id = s.add(new_voice("Narrator")).unwrap().id;
    let clip_path = fx.dir.path().join("voices").join(format!("{id}.clip"));
    assert!(clip_path.exists());
    let (rid, name) = s.remove("narrator").unwrap();
    assert_eq!((rid.as_str(), name.as_str()), (id.as_str(), "Narrator"));
    assert!(!clip_path.exists());
    assert!(!fx.dir.path().join("voices").join(format!("{id}.meta")).exists());
    assert_eq!(s.get(&id).unwrap_err().code, code::NOT_FOUND);
    // The log still says it happened, found by id or by its old name.
    let rows = s.audit_rows(Some("Narrator"), None).unwrap();
    assert_eq!(rows.iter().map(|r| r.op.as_str()).collect::<Vec<_>>(), ["create", "delete"]);
    assert_eq!(s.audit_rows(Some(&id), None).unwrap().len(), 2);
    let json = serde_json::to_string(&rows).unwrap();
    assert!(!json.contains("zebra") && !json.contains("narrator voice"), "{json}");
}

#[test]
fn use_is_audited_with_counts_only() {
    let fx = Fx::new();
    let s = fx.store();
    let id = s.add(new_voice("Narrator")).unwrap().id;
    s.record_use_at(&id, "tts-model", "node-a", 120, 5_000_000_000_000);
    s.record_use_at(&id, "tts-model", "node-a", 10, 5_000_000_001_000);
    let v = s.get(&id).unwrap();
    assert_eq!(v.use_count, 2);
    assert_eq!(v.last_used_at, Some(5_000_000_001_000));
    let rows = s.audit_rows(None, Some(5_000_000_000_000)).unwrap();
    let uses: Vec<_> = rows.iter().filter(|r| r.op == "use").collect();
    assert_eq!(uses.len(), 2);
    assert_eq!((uses[0].model.as_deref(), uses[0].node.as_deref(), uses[0].chars), (Some("tts-model"), Some("node-a"), Some(120)));
    assert!(uses[0].name.is_none(), "a use row carries no name text");
    // Unknown or malformed ids are ignored.
    s.record_use("../etc/passwd", "m", "n", 1);
    s.record_use("voice_aaaaaaaaaaaaaaaa", "m", "n", 1);
}

#[test]
fn audit_rows_older_than_the_retention_are_dropped() {
    let fx = Fx::new();
    let s = VoiceStore::new(fx.dir.path().join("voices"), Limits::default(), 1, fx.keys.clone(), "d");
    let now = 10 * 86_400_000;
    let v = s.add_at(new_voice("Old"), now - 5 * 86_400_000).unwrap();
    assert_eq!(s.audit_rows(None, None).unwrap().len(), 1);
    s.edit_at(&v.id, Edit { description: Some("x".into()), ..Default::default() }, now).unwrap();
    let rows = s.audit_rows(None, None).unwrap();
    assert_eq!(rows.iter().map(|r| r.op.as_str()).collect::<Vec<_>>(), ["edit"], "the create row aged out");
}

#[test]
fn a_sealed_file_does_not_open_on_another_voice() {
    let fx = Fx::new();
    let s = fx.store();
    let a = s.add(new_voice("A")).unwrap().id;
    let b = s.add(new_voice("B")).unwrap().id;
    let dir = fx.dir.path().join("voices");
    // A's record under B's name: the id is part of what is authenticated.
    std::fs::copy(dir.join(format!("{a}.meta")), dir.join(format!("{b}.meta"))).unwrap();
    assert_eq!(fx.store().get(&b).unwrap_err().code, code::STORE_UNAVAILABLE);
    // A flipped byte is caught.
    let p = dir.join(format!("{a}.clip"));
    let mut bytes = std::fs::read(&p).unwrap();
    let n = bytes.len() / 2;
    bytes[n] ^= 1;
    std::fs::write(&p, bytes).unwrap();
    assert_eq!(fx.store().resolve_for_speech(&a).unwrap_err().code, code::STORE_UNAVAILABLE);
}

#[test]
fn debug_output_carries_no_clip_text_or_key() {
    let v = new_voice("Narrator");
    let d = format!("{v:?}");
    assert!(!d.contains("zebra") && !d.contains("narrator voice"), "{d}");
    let fx = Fx::new();
    let s = fx.store();
    s.add(new_voice("Narrator")).unwrap();
    let r = s.resolve_for_speech("Narrator").unwrap();
    let d = format!("{r:?}{s:?}");
    assert!(!d.contains("zebra"), "{d}");
    assert!(d.contains("audio_bytes"));
}

#[test]
fn ids_and_names_do_not_collide() {
    assert!(!is_voice_id("voice_abcdefgh2345672345"), "18 characters is not an id");
    assert!(is_voice_id("voice_abcdefghijklm234"));
    assert!(!is_voice_id("voice_ABCDEFGHIJKLM234"));
    assert!(!is_voice_id("voice_abcdefghijklm01!"));
    assert!(!is_voice_id("../voice_abcdefghijklm234"));
}
