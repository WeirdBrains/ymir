//! The self-update lifecycle on one node, with `ymird`'s own steps (`ymir_core::lifecycle`) and
//! a stand-in for the service manager and `ymirctl update boot`:
//!
//! - `ymirctl update check` reports the update and stages nothing (exit status 10);
//! - `ymirctl update now` stages it, and the daemon drains (an answer streaming through the
//!   bridge finishes whole) and restarts into it on trial; serving commits it (the good release);
//! - a release whose daemon never serves is started twice on trial, then rolled back to the good
//!   one and marked bad; `update check` then says it was rolled back;
//! - `ymirctl server restart` drains and restarts the same way, without an update.

use std::path::Path;
use std::time::Duration;

use anyhow::Result;
use serde_json::json;
use weirdnet_update::Timestamp;
use weirdnet_update::health::HealthState;
use ymir_core::update::Updater;

#[path = "common/pool.rs"]
mod pool;
#[path = "common/update.rs"]
mod update;
use pool::{MOCK, ctl, eventually};
use update::*;

fn node_home(root: &Path, feed: &str) -> std::path::PathBuf {
    let home = root.join("node");
    let models = root.join("models");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("alpha.gguf"), b"GGUF mock").unwrap();
    let toml = format!(
        "[node]\nname = \"solo\"\n[roles]\nmodel = true\ninference = true\napp = true\n[model]\nllamacpp = \"system:{MOCK}\"\nvllm = \"off\"\nmodels_dir = \"{}\"\n[[model.local]]\nid = \"alpha\"\nfile = \"alpha.gguf\"\nrole = \"main\"\n[inference.alerts]\nprobe_secs = 3600\n[app.bridge]\nport = 0\n",
        models.display()
    );
    std::fs::write(home.join("node.toml"), toml).unwrap();
    update_section(&home, feed, "");
    home
}

/// Streams a chat through the node's bridge; returns the whole answer.
async fn chat(paths: &ymir_core::Paths, q: &str, started: tokio::sync::oneshot::Sender<()>) -> Result<String> {
    let st = ymir_core::control::request(&paths.socket(), &ymir_core::control::ControlRequest::Status).await?.status.unwrap();
    let port = st.bridge_port.unwrap();
    let token = ymir_core::token::load(paths)?.unwrap();
    let mut r = reqwest::Client::builder()
        .no_proxy()
        .build()?
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .bearer_auth(&token)
        .json(&json!({"model": "alpha", "stream": true, "temperature": 1, "messages": [{"role": "user", "content": q}]}))
        .send()
        .await?;
    anyhow::ensure!(r.status() == 200, "{}", r.status());
    let (mut text, mut buf, mut started) = (String::new(), String::new(), Some(started));
    while let Some(chunk) = r.chunk().await? {
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(i) = buf.find("\n\n") {
            let event: String = buf.drain(..i + 2).collect();
            let Some(data) = event.trim().strip_prefix("data:") else { continue };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(data.trim()) else { continue };
            anyhow::ensure!(v.get("error").is_none(), "the stream failed after {text:?}: {v}");
            if let Some(t) = v["choices"][0]["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                text.push_str(t);
                if let Some(s) = started.take() {
                    let _ = s.send(());
                }
            }
        }
    }
    Ok(text)
}

fn status(paths: &ymir_core::Paths) -> ymir_core::update::Status {
    Updater::open(paths, Timestamp::now()).unwrap().status()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn update_now_drains_restarts_into_a_trial_commits_it_and_rolls_back_a_broken_one() -> Result<()> {
    // SAFETY: set before any daemon starts in this test (each test file is its own process).
    unsafe { std::env::set_var("YMIR_MOCK_WORD_MS", "40") };
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let feed = Feed::start().await;
    let o = org(root, 1);
    let home = node_home(root, &feed.url);
    ctl(&home, &["update", "trust", "--pin", &o.pin, "--root", o.root_file.to_str().unwrap()]).await?;
    let node = Supervised::start(&home, "0.24.0");
    eventually(60, "the node answers", async || Ok(node.version().await.as_deref() == Some("0.24.0"))).await?;

    // Nothing new yet: up to date (exit 0).
    let out = ctl(&home, &["update", "check"]).await?;
    assert!(out.starts_with("up to date: running 0.24.0"), "{out}");

    // 90.0.0 on the feed: `check` reports it with exit status 10 and stages nothing.
    feed.offer("90.0.0", release(root, &o, "90.0.0", false));
    let e = ctl(&home, &["update", "check"]).await.unwrap_err();
    assert_eq!(e.downcast_ref::<ymirctl::Exit>().map(|x| x.0), Some(ymirctl::update_cli::UPDATE_AVAILABLE), "{e:#}");
    let json = {
        let mut out = Vec::new();
        let _ = pool::ctl_with(&home, &["update", "check", "--json"], &mut out, "").await;
        serde_json::from_slice::<serde_json::Value>(&out)?
    };
    assert_eq!(json["running"], "0.24.0");
    assert_eq!(json["latest"], "90.0.0");
    assert_eq!(json["available"], true);
    assert!(matches!(status(&node.paths).health, HealthState::Idle), "check staged nothing");
    assert!(
        !ymir_core::update::dir(&node.paths).join("releases").exists()
            || std::fs::read_dir(ymir_core::update::dir(&node.paths).join("releases"))?.next().is_none()
    );

    // An answer is streaming when `update now` runs: the drain lets it finish whole.
    let q = (0..30).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
    let (tx, rx) = tokio::sync::oneshot::channel();
    let p = node.paths.clone();
    let answer = tokio::spawn(async move { chat(&p, &q, tx).await });
    rx.await?;
    let out = ctl(&home, &["update", "now"]).await?;
    assert!(out.contains("staged com.weirdbrains.ymir-stable-90000000 (90.0.0)") && out.contains("draining and restarting"), "{out}");
    let text = answer.await??;
    assert!(text.ends_with("w28 w29"), "the answer under way finished whole: {text:?}");
    eventually(60, "the node is back on 90.0.0", async || Ok(node.version().await.as_deref() == Some("90.0.0"))).await?;
    let s = status(&node.paths);
    assert_eq!(s.good.as_deref(), Some("com.weirdbrains.ymir-stable-90000000"), "serving committed it");
    assert!(matches!(s.health, HealthState::Committed { .. }), "{:?}", s.health);
    assert!(node.events().contains(&Event::Started { version: "90.0.0".into(), trial: true }), "{:?}", node.events());
    assert!(node.events().contains(&Event::Restarting));
    let out = ctl(&home, &["update", "check"]).await?;
    assert!(out.starts_with("up to date: running 90.0.0"), "{out}");

    // 91.0.0 never serves: two starts on trial, then back to 90.0.0, and 91.0.0 stays out.
    feed.offer("91.0.0", release(root, &o, "91.0.0", true));
    let out = ctl(&home, &["update", "now"]).await?;
    assert!(out.contains("91.0.0") && out.contains("draining and restarting"), "{out}");
    let bad = "com.weirdbrains.ymir-stable-91000000".to_string();
    eventually(60, "91.0.0 is rolled back and 90.0.0 serves", async || {
        Ok(node.events().contains(&Event::RolledBack { update: bad.clone() }) && node.version().await.as_deref() == Some("90.0.0"))
    })
    .await?;
    assert_eq!(node.events().iter().filter(|e| **e == Event::Crashed { update: bad.clone() }).count(), 2, "{:?}", node.events());
    let s = status(&node.paths);
    assert_eq!(s.bad, std::slice::from_ref(&bad));
    assert_eq!(s.good.as_deref(), Some("com.weirdbrains.ymir-stable-90000000"));
    let out = ctl(&home, &["update", "check"]).await?;
    assert!(out.contains("91.0.0 was rolled back here before"), "{out}");
    let out = ctl(&home, &["update", "now"]).await?;
    assert!(out.contains("rolled back here before") && !out.contains("restarting"), "{out}");

    // `server restart` drains and restarts without an update: a new daemon, the same version.
    let before = ymir_core::control::request(&node.paths.socket(), &ymir_core::control::ControlRequest::Status).await?.status.unwrap();
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let out = ctl(&home, &["server", "restart", "--user", "--wait-secs", "60"]).await?;
    assert!(out.contains("draining, then restarting"), "{out}");
    assert!(out.contains("ymird: running 90.0.0") && out.contains("roles"), "{out}");
    let after = ymir_core::control::request(&node.paths.socket(), &ymir_core::control::ControlRequest::Status).await?.status.unwrap();
    assert!(after.started > before.started, "{:?} then {:?}", before.started, after.started);
    let out = ctl(&home, &["server", "status", "--user"]).await?;
    assert!(out.contains("ymird: running 90.0.0, up ") && out.contains("node solo"), "{out}");

    node.stop().await
}
