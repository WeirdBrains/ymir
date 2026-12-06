//! SV4 over `/ymir/voices/1` (docs/design/stored-voices.md): a device that holds no voices asks an inference node to
//! speak with one of its stored voices (`Op::Speak`), the way in before Weirdnet's infer/2 has `Voice::Stored`. The
//! node resolves the voice from its own store into the inline clone and speaks through its pool (here the mock
//! speaker of `common/speech.rs` on an in-memory dialer); only the speech comes back. The voice store uses an
//! in-memory key: nothing touches an OS keyring, a real engine or any Ymir node.

use std::path::Path;
use std::sync::Arc;

use weirdnet_agent::remote::infer::v2::{SpeakRequest, Voice};
use weirdnet_agent::remote::{Authorize, Caller, MemoryDialer, RemoteError};
use weirdnet_agent::speech::AudioFormat;
use ymir_core::voices::ConsentInput;
use ymir_core::voices::code;
use ymir_core::voices::ctl::{self, Held, VoiceAddJob, VoiceCall};
use ymir_core::voices::keys::MemoryKeys;
use ymir_core::voices::speak::StoredVoice;
use ymir_core::voices::store::VoiceStore;
use ymir_core::voices_net::{VoicesClient, VoicesService};

#[path = "common/speech.rs"]
mod speech;

const TEXT: &str = "zebra quartz marmalade";

fn wav() -> Vec<u8> {
    let (rate, frames) = (16_000u32, 24_000usize);
    let mut data = Vec::new();
    for i in 0..frames {
        data.extend_from_slice(&(((i % 97) as i16 - 48) * 301).to_le_bytes());
    }
    let mut w = b"RIFF".to_vec();
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    for v in [16u32, 0x0001_0001, rate, rate * 2, 0x0010_0002] {
        w.extend_from_slice(&v.to_le_bytes());
    }
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    w
}

struct Fx {
    client: VoicesClient,
    held: Held,
    seen: speech::Seen,
    dir: tempfile::TempDir,
}

/// An inference node `inf` with a store and (when `speaks`) the mock pool; `allow`: whether the roster admits the caller.
fn node(allow: bool, speaks: bool) -> Fx {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(VoiceStore::new(dir.path().join("voices"), Default::default(), 90, MemoryKeys::new(), "inf"));
    let held: Held = Ok(store);
    let (pool, seen) = speech::pool();
    let auth: Arc<dyn Authorize> = Arc::new(move |_: &Caller| if allow { Ok(()) } else { Err(RemoteError::refused("not-a-linked-device")) });
    let svc = Arc::new(VoicesService::new(held.clone(), auth).with_speech(speaks.then(|| Arc::new(pool))));
    let d = MemoryDialer::new();
    d.route("inf", move |ch, _| {
        let svc = svc.clone();
        tokio::spawn(async move {
            let _ = svc.serve(ch, Caller::new("laptop")).await;
        });
    });
    Fx { client: VoicesClient::new(Arc::new(d), None), held, seen, dir }
}

async fn add(fx: &Fx, name: &str, ref_text: Option<&str>) -> String {
    let clip = wav();
    let job = VoiceAddJob {
        name: name.into(),
        description: None,
        ref_text: ref_text.map(str::to_string),
        consent: ConsentInput::own_voice(),
        bytes: clip.len() as u64,
        node: None,
    };
    ctl::add(&fx.held, job, clip).await.unwrap().voice.unwrap().id
}

fn request() -> SpeakRequest {
    SpeakRequest::text("hello from the laptop").with_format(AudioFormat::Wav)
}

fn files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() { out.extend(files(&p)) } else { out.push(p) }
    }
    out
}

#[tokio::test]
async fn a_device_without_voices_speaks_with_one_and_gets_the_speech_only() {
    let fx = node(true, true);
    let id = add(&fx, "Dad", Some(TEXT)).await;
    for reference in ["dad", id.as_str()] {
        let (reply, audio) = fx.client.speak("inf", "inf", request(), StoredVoice::new(reference)).await.unwrap();
        assert_eq!(reply.bytes, audio.len() as u64);
        assert_eq!(&audio[..4], b"RIFF");
        assert_eq!(reply.model, "mock-tts");
        let used = reply.voice.expect("the voice it was spoken with");
        assert_eq!((used.id.as_str(), used.name.as_str()), (id.as_str(), "Dad"));
    }
    // The speaker got the stored clip and transcript as an inline clone, with consent from the record.
    let seen = fx.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    for r in &seen {
        match &r.voice {
            Some(Voice::Clone { audio, text, consent, .. }) => {
                assert_eq!(audio, &wav());
                assert_eq!(text.as_deref(), Some(TEXT));
                assert!(*consent);
            }
            other => panic!("{other:?}"),
        }
    }
    // Each use is in the voice's audit log; the clip and transcript are on disk only sealed.
    let audit = ctl::serve(&fx.held, VoiceCall::Audit { voice: Some(id.clone()), since_ms: None }).await.unwrap().audit;
    assert!(audit.len() >= 3, "{audit:?}");
    for f in files(fx.dir.path()) {
        let b = std::fs::read(&f).unwrap();
        let has = |n: &[u8]| b.windows(n.len()).any(|w| w == n);
        assert!(!has(b"RIFF") && !has(TEXT.as_bytes()) && !has(b"hello from the laptop"), "{} holds plaintext", f.display());
    }
}

#[tokio::test]
async fn unknown_disabled_and_conflicting_voices_are_refused_and_nothing_is_spoken() {
    let fx = node(true, true);
    let id = add(&fx, "Dad", Some(TEXT)).await;
    let e = fx.client.speak("inf", "inf", request(), StoredVoice::new("nobody")).await.unwrap_err().to_string();
    assert!(e.starts_with(code::NOT_FOUND), "{e}");
    ctl::serve(&fx.held, VoiceCall::Disable { voice: id.clone() }).await.unwrap();
    let e = fx.client.speak("inf", "inf", request(), StoredVoice::new("Dad")).await.unwrap_err().to_string();
    assert!(e.starts_with(code::CONSENT_WITHDRAWN), "{e}");
    ctl::serve(&fx.held, VoiceCall::Enable { voice: id, consent: ConsentInput::own_voice() }).await.unwrap();
    let own = request().with_voice(Voice::preset("vivian"));
    let e = fx.client.speak("inf", "inf", own, StoredVoice::new("Dad")).await.unwrap_err().to_string();
    assert!(e.starts_with(code::CONFLICT), "{e}");
    assert!(fx.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_caller_the_roster_refuses_gets_nothing() {
    let fx = node(false, true);
    add(&fx, "Dad", Some(TEXT)).await;
    let e = fx.client.speak("inf", "inf", request(), StoredVoice::new("Dad")).await.unwrap_err().to_string();
    assert!(e.contains("refused") && e.contains("linked devices"), "{e}");
    assert!(fx.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_node_that_does_not_speak_or_is_older_says_so() {
    let fx = node(true, false);
    add(&fx, "Dad", Some(TEXT)).await;
    let e = fx.client.speak("inf", "inf", request(), StoredVoice::new("Dad")).await.unwrap_err().to_string();
    assert!(e.starts_with(code::STORE_UNAVAILABLE) && e.contains("does not speak"), "{e}");
    // A ymird before 0.29.0 cannot read the request and closes the stream.
    let d = MemoryDialer::new();
    d.route("old", |ch, _| {
        tokio::spawn(async move {
            drop(ch);
        });
    });
    let e = VoicesClient::new(Arc::new(d), None).speak("old", "old", request(), StoredVoice::new("Dad")).await.unwrap_err().to_string();
    assert!(e.contains("older than 0.29.0"), "{e}");
}
