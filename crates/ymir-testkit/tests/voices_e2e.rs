//! Stored cloned voices end to end (docs/design/stored-voices.md SV2): a real ymird (model, inference and app
//! roles, the node key held in memory) whose engines are the mock engine in both speech flavors. A voice is added
//! through `ymirctl voice`, then spoken by name through `ymirctl speak --voice-id`; the mock records a hash of the
//! reference it received (llama-server's `speaker_ref_b64`, vLLM-Omni's `ref_audio` data: URL) and of its
//! transcript, which must be the stored ones. Nothing touches the network, a real engine, a model or an OS keyring.

use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use serde_json::Value;
use sha2::{Digest, Sha256};
use weirdnet_media::pcm::{Pcm, encode_wav};
use ymir_core::daemon::DaemonOptions;
use ymir_core::voices::keys::MemoryKeys;
use ymir_core::{Daemon, NodeConfig, Paths};
use ymirctl::speak::{Chunking, Options, OutFormat, Text};

const MOCK: &str = env!("CARGO_BIN_EXE_ymir-mock-engine");
/// A catalog speaker that clones (vLLM-Omni Qwen3-TTS Base), and one that only speaks preset voices.
const BASE: &str = "qwen3-tts-0.6b-base";
const PLAIN: &str = "qwen3-tts-0.6b-customvoice";
const TRANSCRIPT: &str = "zebra quartz marmalade";

fn sha(b: &[u8]) -> String {
    hex::encode(Sha256::digest(b))
}

struct Node {
    daemon: Daemon,
    paths: Paths,
    dir: tempfile::TempDir,
    keys: Arc<MemoryKeys>,
}

impl Node {
    async fn start(voices_toml: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let models = dir.path().join("models");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&models).unwrap();
        let rec = |n: &str| dir.path().join(format!("{n}.rec")).display().to_string();
        let toml = format!(
            r#"[node]
name = "voice-node"
[roles]
model = true
inference = true
app = true
[model]
vllm_omni = "system:{MOCK}"
models_dir = "{models}"
[[model.local]]
id = "qwen3-tts-0.6b-base"
backend = "vllm-omni"
role = "speak"
file = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
args = ["--mock-voices", "vivian", "--mock-clone", "--mock-record", "{r_omni}"]
[[model.local]]
id = "qwen3-tts-0.6b-customvoice"
backend = "vllm-omni"
role = "speak"
file = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
args = ["--mock-voices", "vivian", "--mock-clone", "--mock-record", "{r_plain}"]
[inference]
[inference.alerts]
probe_secs = 3600
[app.bridge]
port = 0
{voices_toml}
"#,
            models = models.display(),
            r_omni = rec("omni"),
            r_plain = rec("plain"),
        );
        std::fs::write(home.join("node.toml"), toml).unwrap();
        let paths = Paths::new(&home);
        let cfg = NodeConfig::load(&paths.config()).unwrap();
        cfg.validate().unwrap();
        let keys = MemoryKeys::new();
        let opts = DaemonOptions { voice_keys: Some(keys.clone()), ..Default::default() };
        let daemon = Daemon::start_with(cfg, paths.clone(), paths.config(), opts).await.unwrap();
        let node = Self { daemon, paths, dir, keys };
        node.wait_listed().await;
        node
    }

    async fn wait_listed(&self) {
        let token = ymir_core::token::load(&self.paths).unwrap().unwrap();
        let base = format!("http://127.0.0.1:{}", self.daemon.bridge_addr.unwrap().port());
        let http = reqwest::Client::new();
        for _ in 0..150 {
            let r = http.get(format!("{base}/v1/models")).bearer_auth(&token).send().await.unwrap();
            let v: Value = r.json().await.unwrap();
            let ids: Vec<&str> = v["data"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
            if [BASE, PLAIN].iter().all(|i| ids.contains(i)) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("speakers never listed");
    }

    async fn ctl(&self, args: &[&str]) -> anyhow::Result<String> {
        let h = self.paths.home.display().to_string();
        let mut argv = vec!["ymirctl", "--home", &h];
        argv.extend_from_slice(args);
        let cli = <ymirctl::Cli as clap::Parser>::try_parse_from(argv)?;
        let mut out = Vec::new();
        ymirctl::run(cli, &mut out, &mut std::io::empty()).await?;
        Ok(String::from_utf8(out).unwrap())
    }

    /// What the engine `n` received so far: the hashes it recorded, one row per request with a reference.
    fn recorded(&self, n: &str) -> Vec<Value> {
        std::fs::read_to_string(self.dir.path().join(format!("{n}.rec")))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }
}

fn speak_opts(model: &str, voice: &str) -> Options {
    Options {
        text: Some(Text::Plain("Said in my own voice.".into())),
        model: Some(model.into()),
        stored: Some(voice.into()),
        format: OutFormat::Wav,
        chunk: Chunking::Auto,
        pause_ms: 300,
        crossfade_ms: 10,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stored_voice_reaches_the_engine_as_the_same_clip() {
    let node = Node::start("[voices]\nmax_voices = 2\n").await;
    let socket = node.paths.socket();
    let wav = encode_wav(&Pcm::new(16_000, 1, (0..16_000 * 2).map(|i| ((i % 89) as i16 - 44) * 307).collect()));
    let clip = node.dir.path().join("me.wav");
    std::fs::write(&clip, &wav).unwrap();
    node.ctl(&["voice", "add", "Narrator", "--audio", clip.to_str().unwrap(), "--text", TRANSCRIPT, "--consent-self"]).await.unwrap();

    // vLLM-Omni: the clip as a data: URL (the mock refuses any other reference), with the stored transcript.
    let out = ymirctl::speak::speak(&socket, &speak_opts(BASE, "Narrator"), None, &mut |_| {}).await.unwrap();
    assert_eq!((out.model.as_str(), out.nodes.as_slice()), (BASE, ["voice-node".to_string()].as_slice()));
    let want_b64 = sha(base64::engine::general_purpose::STANDARD.encode(&wav).as_bytes());
    let rows = node.recorded("omni");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["ref_b64_sha256"], want_b64);
    assert_eq!(rows[0]["ref_text_sha256"], sha(TRANSCRIPT.as_bytes()));
    assert_eq!(rows[0]["omni"], true);

    // No model named: the pool picks the speaker that clones, never the one that does not.
    let mut o = speak_opts(BASE, "Narrator");
    o.model = None;
    let out = ymirctl::speak::speak(&socket, &o, None, &mut |_| {}).await.unwrap();
    assert_eq!(out.model, BASE);
    assert_eq!(node.recorded("omni").len(), 2);
    let audit = node.ctl(&["voice", "audit", "Narrator"]).await.unwrap();
    assert_eq!(audit.matches(" use ").count(), 2, "{audit}");
    assert!(audit.contains(&format!("{BASE} on voice-node, 21 characters")), "{audit}");
    assert!(!audit.contains(TRANSCRIPT));

    // A speaker that does not clone: refused with the reason, and nothing reached any engine.
    let e = ymirctl::speak::speak(&socket, &speak_opts(PLAIN, "Narrator"), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("model-cannot-clone") && e.contains(PLAIN), "{e}");
    assert!(node.recorded("plain").is_empty());

    // Withdrawn consent: refused before any engine is asked.
    node.ctl(&["voice", "disable", "Narrator"]).await.unwrap();
    let e = ymirctl::speak::speak(&socket, &speak_opts(BASE, "Narrator"), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("voice-consent-withdrawn"), "{e}");
    assert_eq!(node.recorded("omni").len(), 2);
    node.ctl(&["voice", "enable", "Narrator", "--consent-self"]).await.unwrap();

    // The caps in node.toml: two voices, the third is refused.
    node.ctl(&["voice", "add", "Second", "--audio", clip.to_str().unwrap(), "--consent-self"]).await.unwrap();
    let e = node.ctl(&["voice", "add", "Third", "--audio", clip.to_str().unwrap(), "--consent-self"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-limit") && e.contains("max_voices"), "{e}");

    // On disk: sealed, and gone after rm.
    for f in std::fs::read_dir(node.paths.voices()).unwrap().flatten() {
        let b = std::fs::read(f.path()).unwrap();
        assert!(!b.windows(8).any(|w| w == &wav[44..52]), "{:?} holds clip bytes", f.path());
        assert!(!b.windows(TRANSCRIPT.len()).any(|w| w == TRANSCRIPT.as_bytes()), "{:?} holds the transcript", f.path());
    }
    node.ctl(&["voice", "rm", "Narrator", "--yes"]).await.unwrap();
    let e = ymirctl::speak::speak(&socket, &speak_opts(BASE, "Narrator"), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("voice-not-found"), "{e}");
    node.daemon.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn inline_cloning_is_unchanged_and_never_touches_the_store() {
    // `store = "off"`: no store at all; inline clones work as before and make no key and no folder.
    let node = Node::start("[voices]\nstore = \"off\"\n").await;
    let socket = node.paths.socket();
    let e = node.ctl(&["voice", "list"]).await.unwrap_err().to_string();
    assert!(e.contains("voice-store-unavailable") && e.contains("store = \"off\""), "{e}");
    let e = ymirctl::speak::speak(&socket, &speak_opts(BASE, "Narrator"), None, &mut |_| {}).await.unwrap_err().to_string();
    assert!(e.contains("voice-store-unavailable"), "{e}");
    let wav = encode_wav(&Pcm::new(16_000, 1, vec![300; 16_000]));
    let mut o = speak_opts(BASE, "x");
    o.stored = None;
    o.voice = Some(ymirctl::speak::clone_voice(wav.clone(), Some(TRANSCRIPT.into()), true).unwrap());
    ymirctl::speak::speak(&socket, &o, None, &mut |_| {}).await.unwrap();
    let rows = node.recorded("omni");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["ref_b64_sha256"], sha(base64::engine::general_purpose::STANDARD.encode(&wav).as_bytes()));
    assert!(!node.paths.voices().exists(), "nothing was created for the store");
    assert!(ymir_core::voices::keys::KeyProvider::load(&*node.keys).unwrap().is_none(), "no key was made for a store that is off");
    node.daemon.shutdown().await;
}
