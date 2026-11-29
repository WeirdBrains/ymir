//! vLLM on demand (0.25.0): a vLLM engine starts on the first request for its model, never with
//! ymird; it reserves only what its model needs (`--gpu-memory-utilization` sized from its weights,
//! KV for its context and headroom); and it stops `keep_warm` after its last request finishes,
//! never while a request is in flight. Against the mock engine as `vllm serve`.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::Parser as _;
use serde_json::json;
use ymir_core::control::{self, ControlRequest, ModelState, NodeModel};
use ymir_core::{Daemon, NodeConfig, Paths};

const MOCK: &str = env!("CARGO_BIN_EXE_ymir-mock-engine");
const KEEP_WARM: u64 = 3;

async fn ctl(home: &Path, args: &[&str]) -> Result<String> {
    let mut argv = vec!["ymirctl".to_string(), "--home".into(), home.display().to_string()];
    argv.extend(args.iter().map(|a| a.to_string()));
    let cli = ymirctl::Cli::try_parse_from(argv)?;
    let mut out = Vec::new();
    ymirctl::run(cli, &mut out, &mut std::io::empty()).await?;
    Ok(String::from_utf8(out)?)
}

async fn state(paths: &Paths, id: &str) -> NodeModel {
    let s = control::request(&paths.socket(), &ControlRequest::Status).await.unwrap().status.unwrap();
    s.models.into_iter().find(|m| m.id == id).unwrap_or_else(|| panic!("{id} not in status"))
}

async fn wait_for(paths: &Paths, id: &str, secs: u64, want: impl Fn(&NodeModel) -> bool) -> NodeModel {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        let m = state(paths, id).await;
        if want(&m) {
            return m;
        }
        assert!(Instant::now() < deadline, "{id} stuck: {m:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn cmdline(pid: u32) -> Vec<String> {
    std::fs::read(format!("/proc/{pid}/cmdline"))
        .map(|b| b.split(|c| *c == 0).filter(|s| !s.is_empty()).map(|s| String::from_utf8_lossy(s).into_owned()).collect())
        .unwrap_or_default()
}

/// A small vLLM model folder: 2 layers, 2 KV heads of 64, 4096 tokens trained, 1 MiB of weights.
fn model_dir(dir: &Path) -> std::path::PathBuf {
    let m = dir.join("tiny-vllm");
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(
        m.join("config.json"),
        r#"{"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "hidden_size": 256, "max_position_embeddings": 4096, "torch_dtype": "bfloat16"}"#,
    )
    .unwrap();
    std::fs::write(m.join("model.safetensors"), vec![0u8; 1 << 20]).unwrap();
    m
}

struct Node {
    _dir: tempfile::TempDir,
    paths: Paths,
    daemon: Option<Daemon>,
    http: reqwest::Client,
    url: String,
    token: String,
}

impl Node {
    async fn chat(&self, text: &str, stream: bool) -> Result<String> {
        let body = json!({"model": "tiny", "stream": stream, "messages": [{"role": "user", "content": text}]});
        let r = self.http.post(format!("{}/chat/completions", self.url)).bearer_auth(&self.token).json(&body).send().await?;
        anyhow::ensure!(r.status().is_success(), "{}", r.status());
        Ok(r.text().await?)
    }
}

async fn node() -> Result<Node> {
    let dir = tempfile::tempdir()?;
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home)?;
    let m = model_dir(dir.path());
    let toml = format!(
        "[node]\nname = \"vllm-warm\"\n[roles]\nmodel = true\ninference = true\napp = true\n\
         [model]\nllamacpp = \"off\"\nvllm = \"system:{MOCK}\"\nmodels_dir = \"{}\"\nkeep_warm = \"{KEEP_WARM}s\"\n\
         [[model.local]]\nid = \"tiny\"\nbackend = \"vllm\"\nfile = \"{}\"\n\
         [inference]\n[inference.alerts]\nprobe_secs = 3600\n[app.bridge]\nport = 0\n",
        dir.path().join("models").display(),
        m.display()
    );
    std::fs::write(home.join("node.toml"), toml)?;
    let paths = Paths::new(&home);
    let cfg = NodeConfig::load(&paths.config())?;
    let daemon = Daemon::start(cfg, paths.clone()).await?;
    let port = daemon.bridge_addr.unwrap().port();
    let token = ymir_core::token::load(&paths)?.unwrap();
    Ok(Node {
        _dir: dir,
        paths,
        daemon: Some(daemon),
        http: reqwest::Client::builder().no_proxy().build()?,
        url: format!("http://127.0.0.1:{port}/v1"),
        token,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn vllm_starts_on_demand_sized_to_its_model_and_stops_after_keep_warm() -> Result<()> {
    // 60 ms a streamed word: a long answer outlasts the keep-warm window.
    // SAFETY: set before any engine is spawned; this test binary runs one test.
    unsafe { std::env::set_var("YMIR_MOCK_WORD_MS", "60") };
    let n = node().await?;

    // Not started with ymird: no engine, the reservation already sized and shown.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let m = state(&n.paths, "tiny").await;
    assert_eq!((m.state.clone(), m.pid), (ModelState::Unloaded, None), "{m:?}");
    assert_eq!((m.keep_warm_secs, m.unload_in_secs), (Some(KEEP_WARM), None));
    let reservation = m.reservation.clone().expect("a reservation");
    assert!(
        reservation.starts_with("reserves ") && reservation.contains("weights 0.0 GiB + KV") && reservation.contains("tokens x 1 seq"),
        "{reservation}"
    );
    let shown = ctl(&n.paths.home, &["status"]).await?;
    assert!(shown.contains(&reservation) && shown.contains(&format!("keep_warm {KEEP_WARM}s")), "{shown}");

    // The first request starts it, with the sized share (never vLLM's 0.9).
    let answer = n.chat("hi", false).await?;
    assert!(answer.contains("Hello from tiny"), "{answer}");
    let m = wait_for(&n.paths, "tiny", 10, |m| m.state == ModelState::Ready && m.in_flight == 0).await;
    let args = cmdline(m.pid.expect("an engine pid"));
    let at = args.iter().position(|a| a == "--gpu-memory-utilization").unwrap_or_else(|| panic!("no utilization flag in {args:?}"));
    assert_eq!(args.iter().filter(|a| a.starts_with("--gpu-memory-utilization")).count(), 1, "{args:?}");
    let util: f64 = args[at + 1].parse()?;
    assert!(util > 0.0 && util < 0.9, "{util}");
    assert!(m.reservation.as_deref().unwrap().contains(&format!("({} of", args[at + 1])), "{:?} vs {util}", m.reservation);

    // Counting down, shown in status.
    let m = wait_for(&n.paths, "tiny", 5, |m| m.unload_in_secs.is_some()).await;
    assert!(m.unload_in_secs.unwrap() <= KEEP_WARM, "{m:?}");
    let shown = ctl(&n.paths.home, &["status"]).await?;
    assert!(shown.contains("warm for ") && shown.contains(&format!("more (keep_warm {KEEP_WARM}s)")), "{shown}");

    // A request inside the window starts the window again.
    tokio::time::sleep(Duration::from_millis(2000)).await;
    n.chat("again", false).await?;
    let again = Instant::now();
    tokio::time::sleep(Duration::from_millis(2000)).await;
    let m = state(&n.paths, "tiny").await;
    assert_eq!(m.state, ModelState::Ready, "stopped 4 s after the first request though the second came at 2 s: {m:?}");

    // ...and it stops after the window, cleanly, freeing the engine.
    let pid = m.pid.unwrap();
    let m = wait_for(&n.paths, "tiny", KEEP_WARM + 6, |m| m.state == ModelState::Unloaded).await;
    assert!(again.elapsed() >= Duration::from_secs(KEEP_WARM), "stopped {:?} after the last request", again.elapsed());
    assert_eq!((m.pid, m.unload_in_secs), (None, None));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(cmdline(pid).is_empty(), "engine {pid} still running");

    // Never stopped with a request in flight: a ~7 s stream outlasts the 3 s window.
    let long = vec!["word"; 110].join(" ");
    let streaming = {
        let (http, url, token) = (n.http.clone(), n.url.clone(), n.token.clone());
        tokio::spawn(async move {
            let body = json!({"model": "tiny", "stream": true, "messages": [{"role": "user", "content": long}]});
            http.post(format!("{url}/chat/completions")).bearer_auth(&token).json(&body).send().await.unwrap().text().await.unwrap()
        })
    };
    wait_for(&n.paths, "tiny", 10, |m| m.state == ModelState::Ready && m.in_flight == 1).await;
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(KEEP_WARM + 2) {
        let m = state(&n.paths, "tiny").await;
        if m.in_flight == 0 {
            break;
        }
        assert_eq!(m.state, ModelState::Ready, "stopped with a request in flight: {m:?}");
        assert_eq!(m.unload_in_secs, None, "no countdown while serving");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert!(started.elapsed() >= Duration::from_secs(KEEP_WARM + 2), "the stream ended early");
    let text = streaming.await?;
    assert!(text.contains("[DONE]"), "{text}");
    let done = Instant::now();
    wait_for(&n.paths, "tiny", KEEP_WARM + 6, |m| m.state == ModelState::Unloaded).await;
    assert!(done.elapsed() >= Duration::from_secs(KEEP_WARM) - Duration::from_millis(500), "stopped {:?} after the stream ended", done.elapsed());

    n_stop(n).await;
    Ok(())
}

async fn n_stop(mut n: Node) {
    n.daemon.take().unwrap().shutdown().await;
}
