//! Stored cloned voices (docs/design/stored-voices.md, SV1 and SV2): `ymirctl voice ...`, `ymirctl speak
//! --voice-id` and the MCP voice tools through ymird's control socket, over the mock speaker pool
//! (`common/speech.rs`). The store is real (encrypted files in a temp home) with an in-memory node key
//! (`MemoryKeys`): no test touches an OS keyring, a Ymir node or an engine.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

#[path = "common/speech.rs"]
mod speech;

use base64::Engine as _;
use clap::Parser;
use serde_json::{Value, json};
use speech::Seen;
use weirdnet_agent::remote::catalog::{CatalogModel, ModelState, Purpose};
use weirdnet_agent::remote::infer::v2::{SpeakRequest, Voice};
use weirdnet_agent::speech::{CloneMode, SpeechProfile};
use weirdnet_media::pcm::{Pcm, encode_wav};
use ymir_core::Paths;
use ymir_core::control::{self, ControlHandler};
use ymir_core::voices::ctl::Held;
use ymir_core::voices::keys::{KeyProvider, MemoryKeys};
use ymir_core::voices::store::VoiceStore;
use ymir_core::voices::{VoiceSection, code};
use ymirctl::speak::{Chunking, Options, OutFormat, Text};

/// Every log line any test here makes.
#[derive(Clone, Default)]
struct Logs(Arc<Mutex<Vec<u8>>>);

impl Write for Logs {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn logs() -> &'static Logs {
    static LOGS: OnceLock<Logs> = OnceLock::new();
    LOGS.get_or_init(|| {
        let l = Logs::default();
        let sink = l.clone();
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing_subscriber::filter::LevelFilter::TRACE)
            .with_writer(move || sink.clone())
            .with_ansi(false)
            .try_init();
        l
    })
}

const TRANSCRIPT: &str = "zebra quartz marmalade";
const DESCRIPTION: &str = "my narrator voice";
const NAME: &str = "Narrator";

/// A tone clip, `ms` long, recognisable bytes.
fn clip(ms: u32) -> Vec<u8> {
    let n = (16 * ms) as usize;
    encode_wav(&Pcm::new(16_000, 1, (0..n).map(|i| ((i % 101) as i16 - 50) * 211).collect()))
}

struct Fx {
    home: tempfile::TempDir,
    seen: Seen,
    keys: Arc<MemoryKeys>,
    socket: PathBuf,
}

impl Fx {
    async fn new() -> Self {
        Self::with(VoiceSection::default(), None).await
    }

    /// `keys`: the node's key provider (default: a fresh in-memory key); `section`: the `[voices]` caps.
    async fn with(section: VoiceSection, keys: Option<Arc<MemoryKeys>>) -> Self {
        let keys = keys.unwrap_or_default();
        let home = tempfile::tempdir().unwrap();
        let paths = Paths::new(home.path().to_path_buf());
        let store = VoiceStore::new(paths.voices(), section.limits(), section.audit_days, keys.clone() as Arc<dyn KeyProvider>, "tts");
        let seen = node(home.path(), Ok(Arc::new(store))).await;
        Self { socket: paths.socket(), home, seen, keys }
    }

    fn dir(&self) -> PathBuf {
        self.home.path().to_path_buf()
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.home.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    /// `ymirctl ARGS` against this node.
    async fn ctl(&self, args: &[&str]) -> anyhow::Result<String> {
        let h = self.home.path().display().to_string();
        let mut argv = vec!["ymirctl", "--home", &h];
        argv.extend_from_slice(args);
        let cli = ymirctl::Cli::try_parse_from(argv)?;
        let mut out = Vec::new();
        ymirctl::run(cli, &mut out, &mut std::io::empty()).await?;
        Ok(String::from_utf8(out).unwrap())
    }

    async fn add(&self, name: &str, wav: &[u8]) -> String {
        let f = self.file("clip.wav", wav);
        self.ctl(&["voice", "add", name, "--audio", f.to_str().unwrap(), "--text", TRANSCRIPT, "--desc", DESCRIPTION, "--consent-self"])
            .await
            .unwrap()
    }

    fn voice_files(&self) -> Vec<PathBuf> {
        std::fs::read_dir(Paths::new(self.dir()).voices()).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default()
    }
}

/// The control socket under `home`, over the mock pool (with a few more speakers' profiles in its catalog).
async fn node(home: &Path, voices: Held) -> Seen {
    let profile = |mode: Option<CloneMode>, secs: Option<u32>| {
        let mut p = SpeechProfile::new().with_presets(vec!["vivian".into()]).with_formats(vec![weirdnet_agent::speech::AudioFormat::Wav]);
        if let Some(m) = mode {
            p = p.with_clone(m);
        }
        if let Some(s) = secs {
            p = p.with_max_reference_seconds(s);
        }
        p
    };
    let extra = vec![
        CatalogModel::new("no-clone-tts", Purpose::Speak, ModelState::Warm).with_speech(profile(None, None)),
        CatalogModel::new("text-tts", Purpose::Speak, ModelState::Warm).with_speech(profile(Some(CloneMode::AudioTextRequired), None)),
        CatalogModel::new("short-tts", Purpose::Speak, ModelState::Warm).with_speech(profile(Some(CloneMode::AudioAndText), Some(1))),
    ];
    let (pool, seen) = speech::pool_with(extra);
    let handler = Arc::new(ControlHandler {
        node: "tts".into(),
        roles: vec!["inference".into(), "app".into()],
        bridge_port: None,
        main_model: None,
        coordinator: None,
        model_node: None,
        alerter: None,
        network: None,
        context: None,
        pool: Some(Arc::new(pool)),
        models: None,
        train: None,
        jobs: None,
        blobs: None,
        exit: Arc::new(tokio::sync::Notify::new()),
        update: ymir_core::update_net::UpdateService::for_home("test", Paths::new(std::env::temp_dir().join("ymir-update-unused"))),
        group_workers: None,
        voices,
        voice_net: None,
    });
    let paths = Paths::new(home.to_path_buf());
    std::fs::create_dir_all(paths.state()).unwrap();
    let listener = control::bind(&paths.socket()).await.unwrap();
    let (tx, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        let _keep = tx;
        control::serve(listener, handler, rx).await;
    });
    seen
}

fn opts(text: &str, stored: &str) -> Options {
    Options {
        text: Some(Text::Plain(text.into())),
        stored: Some(stored.into()),
        format: OutFormat::Wav,
        chunk: Chunking::Auto,
        pause_ms: 300,
        crossfade_ms: 10,
        ..Default::default()
    }
}

/// What no listing may hold: the transcript and the clip. (A description is shown in a list, like a name.)
fn assert_no_text(label: &str, text: &str) {
    assert!(!text.contains(TRANSCRIPT), "{label} holds the transcript");
    let b64 = base64::engine::general_purpose::STANDARD.encode(&clip(1500)[44..120]);
    assert!(!text.contains(&b64), "{label} holds clip bytes");
}

/// What no log or tool answer may hold: transcript, description or clip.
fn assert_no_content(label: &str, text: &str) {
    assert!(!text.contains(DESCRIPTION), "{label} holds the description");
    assert_no_text(label, text);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_voice_commands_from_add_to_rm() {
    let logs = logs();
    let fx = Fx::new().await;
    let wav = clip(1500);

    // add: refused without the consent flag (nothing stored), and with a clip that is not a WAV.
    let f = fx.file("clip.wav", &wav);
    let e = fx.ctl(&["voice", "add", NAME, "--audio", f.to_str().unwrap()]).await.unwrap_err().to_string();
    assert!(e.contains("voice-needs-consent") && e.contains("--consent-self"), "{e}");
    assert!(fx.voice_files().is_empty(), "{:?}", fx.voice_files());
    // `permission` is not a basis any more: the flag does not exist.
    assert!(fx.ctl(&["voice", "add", NAME, "--audio", f.to_str().unwrap(), "--consent-permission", "Dad"]).await.is_err());
    let junk = fx.file("junk.wav", b"RIFF-not-really");
    let e = fx.ctl(&["voice", "add", NAME, "--audio", junk.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains("ffmpeg") || e.contains("voice-bad-audio") || e.contains("converting"), "{e}");

    let out = fx.add(NAME, &wav).await;
    assert!(out.starts_with(&format!("stored {NAME} as voice_")), "{out}");
    assert!(out.contains("state:       ready") && out.contains("consent:     self"), "{out}");
    assert!(!out.contains(TRANSCRIPT), "add prints no transcript: {out}");
    assert_eq!(fx.voice_files().len(), 4, "clip, record, key check and audit log: {:?}", fx.voice_files());
    // The same name again, in another case, is refused.
    let f = fx.file("again.wav", &wav);
    let e = fx.ctl(&["voice", "add", "narrator", "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-name-taken"), "{e}");

    // list: no transcript, the caps and the count.
    let list = fx.ctl(&["voice", "list"]).await.unwrap();
    assert!(list.contains(NAME) && list.contains("ready") && list.contains("yes"), "{list}");
    assert!(list.contains("1 of 32 voices") && list.contains("up to 30 s and 30 MiB"), "{list}");
    assert_no_text("list", &list);
    let j: Value = serde_json::from_str(&fx.ctl(&["voice", "list", "--json"]).await.unwrap()).unwrap();
    assert_eq!(j["voices"][0]["clone"], true);
    assert_eq!(j["voices"][0]["stored"], true);
    assert_eq!(j["voices"][0]["consent"]["basis"], "self");
    assert_eq!(j["limits"]["max_voices"], 32);
    assert_eq!(j["limits"]["max_total_bytes"], 256 << 20);
    assert_eq!(j["consent_statement"]["version"], 1);
    assert_no_text("list --json", &j.to_string());
    let id = j["voices"][0]["id"].as_str().unwrap().to_string();

    // show (by name, by id): the transcript is here and only here.
    let show = fx.ctl(&["voice", "show", "narrator"]).await.unwrap();
    assert!(show.contains(&id) && show.contains(TRANSCRIPT) && show.contains(DESCRIPTION), "{show}");
    assert!(fx.ctl(&["voice", "show", &id]).await.unwrap().contains(TRANSCRIPT));
    let e = fx.ctl(&["voice", "show", "nobody"]).await.unwrap_err().to_string();
    assert!(e.starts_with("voice-not-found"), "{e}");

    // edit.
    fx.ctl(&["voice", "edit", NAME, "--name", "Anna", "--desc", ""]).await.unwrap();
    let show = fx.ctl(&["voice", "show", "Anna"]).await.unwrap();
    assert!(!show.contains(DESCRIPTION) && show.contains(TRANSCRIPT), "{show}");
    fx.ctl(&["voice", "edit", "Anna", "--clear-text"]).await.unwrap();
    assert!(fx.ctl(&["voice", "show", "Anna"]).await.unwrap().contains("transcript:  (none)"));
    let e = fx.ctl(&["voice", "edit", "Anna"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-nothing-to-change"), "{e}");
    fx.ctl(&["voice", "edit", "Anna", "--text", TRANSCRIPT]).await.unwrap();

    // disable: speaking is refused until it is enabled again with fresh consent.
    fx.ctl(&["voice", "disable", "Anna"]).await.unwrap();
    assert!(fx.ctl(&["voice", "list"]).await.unwrap().contains("disabled"));
    let e = ymirctl::speak::speak(&fx.socket, &opts("Hello there.", "Anna"), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("voice-consent-withdrawn"), "{e}");
    assert!(fx.seen.lock().unwrap().is_empty());
    let e = fx.ctl(&["voice", "enable", "Anna"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-needs-consent"), "{e}");
    fx.ctl(&["voice", "enable", "Anna", "--consent-self"]).await.unwrap();
    assert!(ymirctl::speak::speak(&fx.socket, &opts("Hello there.", "Anna"), None, &mut |_| {}).await.is_ok());

    // audit: every change and the use, no text.
    let audit = fx.ctl(&["voice", "audit", "Anna"]).await.unwrap();
    let ops: Vec<&str> = audit.lines().filter_map(|l| l.split_whitespace().nth(3)).collect();
    assert_eq!(ops, ["create", "edit", "edit", "edit", "disable", "enable", "use"], "{audit}");
    assert!(audit.contains("mock-tts on tts, 12 characters"), "{audit}");
    assert_no_content("audit", &audit);
    assert!(fx.ctl(&["voice", "audit", "--since", "1h", "--json"]).await.unwrap().contains("\"op\": \"use\""));

    // rm: asks first, and there is no terminal here.
    let e = fx.ctl(&["voice", "rm", "Anna"]).await.unwrap_err().to_string();
    assert!(e.contains("--yes"), "{e}");
    assert_eq!(fx.voice_files().iter().filter(|p| p.extension().is_some_and(|e| e == "clip")).count(), 1);
    let out = fx.ctl(&["voice", "rm", "Anna", "--yes"]).await.unwrap();
    assert!(out.starts_with("deleted Anna"), "{out}");
    assert!(fx.voice_files().iter().all(|p| p.extension().is_none_or(|e| e != "clip" && e != "meta")), "{:?}", fx.voice_files());
    let e = ymirctl::speak::speak(&fx.socket, &opts("Hello there.", "Anna"), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("voice-not-found"), "{e}");
    // The log of the voice outlives it, without content.
    let audit = fx.ctl(&["voice", "audit", &id]).await.unwrap();
    assert!(audit.contains("delete"), "{audit}");

    let all = String::from_utf8_lossy(&logs.0.lock().unwrap()).to_string();
    assert_no_content("the logs", &all);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn speaking_with_a_stored_voice_sends_the_clip_as_an_inline_clone() {
    let logs = logs();
    let fx = Fx::new().await;
    let wav = clip(1500);
    fx.add(NAME, &wav).await;
    let id = fx.ctl(&["voice", "list", "--json"]).await.unwrap();
    let id = serde_json::from_str::<Value>(&id).unwrap()["voices"][0]["id"].as_str().unwrap().to_string();

    // By name and by id (an id wins): the speaker gets what an inline clone would, with the stored consent.
    for reference in [NAME, "narrator", id.as_str()] {
        fx.seen.lock().unwrap().clear();
        let out = ymirctl::speak::speak(&fx.socket, &opts("In my own voice.", reference), None, &mut |_| {}).await.unwrap();
        assert_eq!(out.model, "mock-tts");
        let seen = fx.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        match &seen[0].voice {
            Some(Voice::Clone { audio, format, text, consent }) => {
                assert_eq!((audio, format.as_str(), text.as_deref(), *consent), (&wav, "wav", Some(TRANSCRIPT), true))
            }
            other => panic!("{other:?}"),
        }
    }

    // Long text: every piece carries the same stored voice, each use is counted.
    fx.seen.lock().unwrap().clear();
    let long: String = ["aaa ", "bbb ", "ccc "].iter().map(|w| format!("{}end.", w.repeat(24))).collect::<Vec<_>>().join("\n\n");
    let out = ymirctl::speak::speak(&fx.socket, &opts(&long, NAME), None, &mut |_| {}).await.unwrap();
    assert_eq!(out.pieces, 3);
    assert!(fx.seen.lock().unwrap().iter().all(|r| matches!(&r.voice, Some(Voice::Clone { audio, .. }) if audio == &wav)));
    let show: Value = serde_json::from_str(&fx.ctl(&["voice", "show", NAME, "--json"]).await.unwrap()).unwrap();
    assert_eq!(show["use_count"], 3 + 3);

    // Routing sees the clone: a stored voice with a transcript goes to a model that clones.
    let target = control::speak_target_with(&fx.socket, &SpeakRequest::text("hi"), Some(&id)).await.unwrap();
    assert_eq!(target.model, "mock-tts");

    // A stored voice and a voice of its own in one request: refused by ymird.
    let req = SpeakRequest::text("x").with_voice(Voice::preset("ryan"));
    let e = control::speak_with(&fx.socket, req, Some(NAME)).await.unwrap_err().to_string();
    assert!(e.contains("not both"), "{e}");
    // The CLI will not take both at all.
    assert!(fx.ctl(&["speak", "hi", "--voice-id", NAME, "--voice", "ryan", "--out", "-"]).await.is_err());
    assert!(fx.ctl(&["speak", "hi", "--voice-id", NAME, "--design", "warm", "--out", "-"]).await.is_err());

    let all = String::from_utf8_lossy(&logs.0.lock().unwrap()).to_string();
    assert_no_content("the logs", &all);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_named_model_that_cannot_use_the_voice_is_refused_with_the_reason() {
    let fx = Fx::new().await;
    let wav = clip(2500);
    let f = fx.file("clip.wav", &wav);
    // One voice with a transcript, one without.
    fx.ctl(&["voice", "add", "WithText", "--audio", f.to_str().unwrap(), "--text", TRANSCRIPT, "--consent-self"]).await.unwrap();
    fx.ctl(&["voice", "add", "NoText", "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap();
    let say = |model: &'static str, voice: &'static str| {
        let mut o = opts("Hello there.", voice);
        o.model = Some(model.into());
        let socket = fx.socket.clone();
        async move { ymirctl::speak::speak(&socket, &o, None, &mut |_| {}).await.unwrap_err().to_string() }
    };
    let e = say("no-clone-tts", "WithText").await;
    assert!(e.contains("model-cannot-clone") && e.contains("no-clone-tts"), "{e}");
    let e = say("text-tts", "NoText").await;
    assert!(e.contains("voice-needs-text") && e.contains("NoText"), "{e}");
    let e = say("short-tts", "WithText").await;
    assert!(e.contains("voice-clip-too-long-for-model") && e.contains("1 s") && e.contains("2.5 s"), "{e}");
    // The voices are kept, and nothing reached a speaker.
    assert!(fx.seen.lock().unwrap().is_empty());
    let l: Value = serde_json::from_str(&fx.ctl(&["voice", "list", "--json"]).await.unwrap()).unwrap();
    assert!(l["voices"].as_array().unwrap().iter().all(|v| v["state"] == "ready") && l["voices"].as_array().unwrap().len() == 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_caps_come_from_config_and_are_enforced() {
    let section = VoiceSection { max_voices: 1, max_reference_seconds: 2, max_ref_text_chars: 10, ..Default::default() };
    let fx = Fx::with(section, None).await;
    let f = fx.file("long.wav", &clip(3000));
    let e = fx.ctl(&["voice", "add", "Long", "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-too-long") && e.contains("max_reference_seconds"), "{e}");
    let f = fx.file("ok.wav", &clip(1500));
    let e = fx
        .ctl(&["voice", "add", "Wordy", "--audio", f.to_str().unwrap(), "--text", "this is more than ten", "--consent-self"])
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("voice-bad-text") && e.contains("max_ref_text_chars"), "{e}");
    fx.ctl(&["voice", "add", "One", "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap();
    let e = fx.ctl(&["voice", "add", "Two", "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-limit") && e.contains("max_voices"), "{e}");
    let list = fx.ctl(&["voice", "list"]).await.unwrap();
    assert!(list.contains("1 of 1 voices") && list.contains("up to 2 s"), "{list}");
    // A bad name.
    let e = fx.ctl(&["voice", "add", "bad;name", "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-bad-name"), "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_keyring_means_no_voices_and_nothing_written() {
    let fx = Fx::with(VoiceSection::default(), Some(MemoryKeys::unavailable("no Secret Service on this box"))).await;
    let f = fx.file("clip.wav", &clip(1500));
    let e = fx.ctl(&["voice", "add", NAME, "--audio", f.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains(code::STORE_UNAVAILABLE) && e.contains("no Secret Service"), "{e}");
    assert!(fx.voice_files().is_empty(), "never a plaintext fallback: {:?}", fx.voice_files());
    let e = fx.ctl(&["voice", "list"]).await.unwrap_err().to_string();
    assert!(e.contains(code::STORE_UNAVAILABLE), "{e}");
    let e = ymirctl::speak::speak(&fx.socket, &opts("Hello.", NAME), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains(code::STORE_UNAVAILABLE), "{e}");
    assert!(fx.keys.load().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_without_a_store_says_why() {
    let home = tempfile::tempdir().unwrap();
    node(home.path(), Err("this node holds no stored voices: they live on inference nodes ([roles] inference = true)".into())).await;
    let socket = Paths::new(home.path().to_path_buf()).socket();
    let e = control::voice(&socket, ymir_core::voices::ctl::VoiceCall::List, None).await.unwrap_err().to_string();
    assert!(e.contains("voice-store-unavailable") && e.contains("inference nodes"), "{e}");
    let e = ymirctl::speak::speak(&socket, &opts("Hello.", NAME), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("voice-store-unavailable"), "{e}");
    // Inline cloning and presets never touch the store.
    let mut o = opts("Hello.", NAME);
    o.stored = None;
    o.voice = Some(Voice::preset("vivian"));
    assert!(ymirctl::speak::speak(&socket, &o, None, &mut |_| {}).await.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_mcp_tools_are_gated_and_never_return_audio_or_a_transcript() {
    use ymirctl::mcp::{Policy, YmirTools};
    let logs = logs();
    let fx = Fx::new().await;
    let paths = Paths::new(fx.dir());
    let root = fx.dir().join("clips");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("me.wav"), clip(1500)).unwrap();
    let tools = |read_only: bool| {
        YmirTools::new(paths.clone(), Some(fx.dir()), Policy { read_only, allow_remove: false }).with_roots(std::slice::from_ref(&root)).unwrap()
    };
    let rpc = ymirctl::mcp::server(tools(false));
    let mut n = 0;
    let mut call = |tool: &'static str, args: Value| {
        n += 1;
        let (rpc, id) = (&rpc, n);
        async move {
            let r = rpc
                .handle_async(None, json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": tool, "arguments": args}}))
                .await
                .unwrap();
            r["result"].clone()
        }
    };
    let clip_path = root.join("me.wav").display().to_string();

    // Gated: confirm, and the user's own-voice consent.
    let r = call("ymir_voice_add", json!({"name": NAME, "clip_path": clip_path, "consent": true})).await;
    assert_eq!(r["isError"], true, "{r}");
    assert!(r.to_string().contains("confirm=true"), "{r}");
    let r = call("ymir_voice_add", json!({"name": NAME, "clip_path": clip_path, "confirm": true})).await;
    assert_eq!(r["isError"], true, "{r}");
    assert!(r.to_string().contains("consent=true"), "{r}");
    assert!(fx.voice_files().is_empty());
    // A clip outside the roots is refused.
    let outside = fx.file("outside.wav", &clip(1500));
    let r = call("ymir_voice_add", json!({"name": NAME, "clip_path": outside, "consent": true, "confirm": true})).await;
    assert_eq!(r["isError"], true, "{r}");

    let r = call(
        "ymir_voice_add",
        json!({"name": NAME, "clip_path": clip_path, "ref_text": TRANSCRIPT, "description": DESCRIPTION, "consent": true, "confirm": true}),
    )
    .await;
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(r["structuredContent"]["voice"]["name"], NAME);
    assert_eq!(r["structuredContent"]["voice"]["consent"]["basis"], "self");
    assert!(r["structuredContent"]["voice"].get("ref_text").is_none(), "{r}");

    let r = call("ymir_voices_stored", json!({})).await;
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(r["structuredContent"]["voices"][0]["has_ref_text"], true);
    assert_eq!(r["structuredContent"]["limits"]["max_voices"], 32);
    assert!(!r.to_string().contains(TRANSCRIPT), "{r}");

    // ymir_speak with a stored voice.
    fx.seen.lock().unwrap().clear();
    let r = call("ymir_speak", json!({"text": "Spoken for an agent.", "stored_voice": NAME})).await;
    assert_eq!(r["isError"], false, "{r}");
    assert!(matches!(&fx.seen.lock().unwrap()[0].voice, Some(Voice::Clone { audio, .. }) if audio == &clip(1500)));
    assert!(!r.to_string().contains(TRANSCRIPT), "{r}");
    let r = call("ymir_speak", json!({"text": "x", "stored_voice": NAME, "voice": "vivian"})).await;
    assert_eq!(r["isError"], true, "{r}");

    // edit and rm are gated too, and neither answers with the transcript.
    let r = call("ymir_voice_edit", json!({"voice": NAME, "name": "Renamed"})).await;
    assert_eq!(r["isError"], true, "{r}");
    let r = call("ymir_voice_edit", json!({"voice": NAME, "name": "Renamed", "confirm": true})).await;
    assert_eq!(r["isError"], false, "{r}");
    assert!(!r.to_string().contains(TRANSCRIPT), "{r}");
    let r = call("ymir_voice_rm", json!({"voice": "Renamed"})).await;
    assert_eq!(r["isError"], true, "{r}");
    assert_eq!(fx.voice_files().iter().filter(|p| p.extension().is_some_and(|e| e == "clip")).count(), 1);
    let r = call("ymir_voice_rm", json!({"voice": "Renamed", "confirm": true})).await;
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(r["structuredContent"]["name"], "Renamed");
    assert_eq!(fx.voice_files().iter().filter(|p| p.extension().is_some_and(|e| e == "clip")).count(), 0);

    // --read-only: the listing stays, the mutating tools are gone.
    let ro = ymirctl::mcp::server(tools(true));
    let r = ro.handle_async(None, json!({"jsonrpc": "2.0", "id": 99, "method": "tools/list"})).await.unwrap();
    let names: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(names.contains(&"ymir_voices_stored"), "{names:?}");
    assert!(names.iter().all(|n| !["ymir_voice_add", "ymir_voice_edit", "ymir_voice_rm"].contains(n)), "{names:?}");
    assert!(ymirctl::mcp::mutating_tools().iter().filter(|t| t.starts_with("ymir_voice_")).count() == 3);

    let all = String::from_utf8_lossy(&logs.0.lock().unwrap()).to_string();
    assert_no_content("the logs", &all);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_clip_is_sealed_on_disk_in_a_private_folder() {
    let fx = Fx::new().await;
    let wav = clip(1500);
    fx.add(NAME, &wav).await;
    for f in fx.voice_files() {
        let b = std::fs::read(&f).unwrap();
        assert!(!b.windows(8).any(|w| w == &wav[44..52]), "{} holds clip bytes", f.display());
        assert!(!b.windows(NAME.len()).any(|w| w == NAME.as_bytes()), "{} holds the name", f.display());
        assert!(!b.windows(TRANSCRIPT.len()).any(|w| w == TRANSCRIPT.as_bytes()), "{} holds the transcript", f.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let paths = Paths::new(fx.dir());
        let d = paths.voices();
        assert_eq!(std::fs::metadata(&d).unwrap().permissions().mode() & 0o777, 0o700, "{}", d.display());
    }
    // A restarted node with the same key reads it; one that lost the key refuses.
    let paths = Paths::new(fx.dir());
    let again = VoiceStore::new(paths.voices(), Default::default(), 90, fx.keys.clone(), "tts");
    assert_eq!(again.get(NAME).unwrap().name, NAME);
    fx.keys.forget();
    let lost = VoiceStore::new(paths.voices(), Default::default(), 90, fx.keys.clone(), "tts");
    assert_eq!(lost.get(NAME).unwrap_err().code, code::STORE_UNAVAILABLE);
}
