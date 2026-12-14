//! A node that carries on a stalled training job by itself (training plan P3b, `[train]
//! auto_resume`). Four daemons on 127.0.0.1: the app node holds the seed and posts the job;
//! gpu1, gpu2 and gpu3 are cert-only model nodes, the job board's voters. gpu1 and gpu2 opt in
//! (gpu1 with a short wait, so it picks the new job up first); gpu3 carries on other nodes' jobs
//! only by hand (`resume = true`, no `auto_resume`). gpu1 is shut down mid-run: gpu3, though it
//! could claim (gpu2 and gpu3 are a majority), never does, and gpu2 runs the job again from the
//! start (gpu1 held the only copy of any checkpoint; train_blobs.rs covers carrying one on).
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde_json::json;
use weirdnet_net::{Keypair, WEIRDNET};
use weirdnet_sync::Roster;
use ymir_core::control::{self, ControlRequest};
use ymir_core::membership::{Membership, ServiceRole};
use ymir_core::train::{Hyper, RunSpec};
use ymir_core::train_job::{self, JobPolicy, JobRecord, JobState, TrainJob};
use ymir_core::train_jobs_ctl::cli_ctx;
use ymir_core::{Daemon, NodeConfig, Paths};

const MOCK: &str = env!("CARGO_BIN_EXE_ymir-mock-engine");
const TRAINER: &str = env!("CARGO_BIN_EXE_ymir-mock-trainer");

fn home(base: &Path, name: &str, model: bool, peers: &[String], env: &[(&str, &str)], train: &str) -> Result<Paths> {
    let root = base.join(name);
    std::fs::create_dir_all(root.join("ymir"))?;
    std::fs::create_dir_all(root.join("models"))?;
    std::fs::write(root.join("models/alpha.gguf"), b"GGUF mock base")?;
    let peers = peers.iter().map(|p| format!("\"{p}\"")).collect::<Vec<_>>().join(", ");
    let env: String = env.iter().map(|(k, v)| format!("{k} = \"{v}\"\n")).collect();
    let toml = format!(
        "[node]\nname = \"{name}\"\n[roles]\nmodel = {model}\ninference = false\napp = {app}\n[network]\nlisten = [\"/ip4/127.0.0.1/tcp/0\"]\nmdns = false\ndiscovery = false\nrelays = []\npeers = [{peers}]\nsync_secs = 1\n[model]\nllamacpp = \"system:{MOCK}\"\nvllm = \"off\"\nmodels_dir = \"{}\"\n[[model.local]]\nid = \"alpha\"\nfile = \"alpha.gguf\"\nrole = \"main\"\nrevision = \"r1\"\n[train]\ntrainer = \"{TRAINER}\"\nbuild = \"b0000\"\nresume = true\n{train}[train.env]\n{env}[app.bridge]\nport = 0\n",
        root.join("models").display(),
        app = !model,
    );
    let paths = Paths::new(root.join("ymir"));
    std::fs::write(paths.config(), toml)?;
    Ok(paths)
}

async fn addr(p: &Paths) -> Result<String> {
    let s = control::request(&p.socket(), &ControlRequest::Status).await?.status.unwrap();
    let n = s.network.expect("on Weirdnet");
    let a = n.listening.iter().find(|a| a.starts_with("/ip4/127.0.0.1/tcp/")).expect("a loopback listener");
    Ok(format!("{}/p2p/{}", a.split("/p2p/").next().unwrap(), n.peer))
}

fn dataset(dir: &Path) -> Result<PathBuf> {
    let path = dir.join("kad.jsonl");
    let row = |id: &str, q: &str, a: &str| json!({"id": id, "ok": true, "usable": true, "messages": [{"role": "user", "content": q}], "completion": a, "attempts": 1});
    let body =
        format!("{}\n{}\n", row("1", "What is a DHT?", "A distributed hash table."), row("2", "What is Kademlia?", "A DHT with an XOR metric."));
    std::fs::write(&path, body)?;
    let manifest = ymir_core::dataset::Manifest {
        format: ymir_core::dataset::MANIFEST_FORMAT.into(),
        job: "dataset-1".into(),
        teacher: ymir_core::dataset::Teacher { model: "teacher-8b".into(), license: "apache-2.0".into(), license_source: "operator".into() },
        input_name: "prompts.jsonl".into(),
        input_sha256: "00".into(),
        output_name: "kad.jsonl".into(),
        defaults: Default::default(),
        sources: None,
        cache: ymir_core::batch::CacheMode::Bypass,
        rows_in_input: 2,
        rows_answered: 2,
        rows_usable: 2,
        rows_failed: 0,
        cache_hits: 0,
        standins: 0,
        answered_by: Default::default(),
        created_ms: 0,
        updated_ms: 0,
    };
    std::fs::write(ymir_core::dataset::manifest_path(&path), serde_json::to_vec(&manifest)?)?;
    Ok(path)
}

/// Notes each new holder of the job's lease.
fn seen(holders: &mut Vec<String>, j: &JobRecord<TrainJob>) {
    if let Some(l) = &j.lease
        && holders.last() != Some(&l.holder)
    {
        holders.push(l.holder.clone());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_node_that_opted_in_takes_over_a_stalled_job() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let base = tmp.path();
    let data = dataset(base)?;

    let app_p = home(base, "app", false, &[], &[], "")?;
    let holder = Membership::create(&app_p.pool(), "app")?;
    let user = holder.user_keypair()?;
    let user_pub = user.public().encode_protobuf();
    let mut gpus = Vec::new();
    for name in ["gpu1", "gpu2", "gpu3"] {
        let key = Keypair::generate_ed25519();
        let peer = key.public().to_peer_id().to_string();
        let cert = Roster::self_certify(&WEIRDNET, &user, &peer, name, 1)?;
        let bundle = holder.service_bundle(&peer, ServiceRole::Model)?;
        holder.approve(cert.clone())?;
        gpus.push((name, key, peer, cert, bundle));
    }
    drop(holder);

    let started = Instant::now();
    let mut peers: Vec<String> = Vec::new();
    let mut daemons = Vec::new();
    let mut ids = Vec::new();
    for (name, key, peer, cert, bundle) in gpus {
        let train = match name {
            "gpu1" => "auto_resume = true\nauto_resume_after_secs = 1\n",
            "gpu2" => "auto_resume = true\nauto_resume_after_secs = 15\n",
            _ => "",
        };
        // gpu1 is slow, so it is still on its first epoch when it goes down: a checkpoint lives
        // on the node that wrote it, and gpu1 won't be there to serve it.
        let step = if name == "gpu1" { "6000" } else { "300" };
        let p = home(base, name, true, &peers, &[("YMIR_MOCK_TRAINER_STEP_MS", step)], train)?;
        Membership::adopt_service(&p.pool(), key, &user_pub, cert, &bundle)?;
        let d = Daemon::start(NodeConfig::load(&p.config())?, p.clone()).await?;
        peers.push(addr(&p).await?);
        daemons.push(Some(d));
        ids.push(peer);
    }
    let app_p = home(base, "app", false, &peers, &[], "")?;
    let app = Daemon::start(NodeConfig::load(&app_p.config())?, app_p.clone()).await?;
    let cfg_app = NodeConfig::load(&app_p.config())?;
    let ca = cli_ctx(&app_p, &cfg_app).await?;

    // The voters grant nothing inside their restart grace (the default claim time).
    let grace = Duration::from_millis(JobPolicy::default().claim_ms) + Duration::from_secs(2);
    tokio::time::sleep(grace.saturating_sub(started.elapsed())).await;

    // The app posts a job and runs nothing itself.
    let policy = JobPolicy { claim_ms: 3_000, renew_ms: 300, takeover_after_ms: 1_000, max_attempts: 4, retry_backoff_ms: 0, ..Default::default() };
    let spec = RunSpec { base: "alpha".into(), dataset: data.clone(), hyper: Hyper { epochs: 4, ..Default::default() }, ..Default::default() };
    let id = train_job::post(&app_p, &cfg_app, &ca, &spec, policy).await?;

    let mut holders: Vec<String> = Vec::new();
    // gpu1's runner picks it up ...
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        let j = ca.store.get(&id)?.expect("posted");
        seen(&mut holders, &j);
        if j.state == JobState::Running && j.lease.as_ref().is_some_and(|l| l.holder == ids[0]) {
            break;
        }
        if Instant::now() > deadline {
            bail!("gpu1 never took the job: {j:?}");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // ... and goes down mid-run, before any checkpoint. gpu2 takes over (after its wait); gpu3 never does.
    daemons[0].take().unwrap().shutdown().await;
    let deadline = Instant::now() + Duration::from_secs(120);
    let done = loop {
        let j = ca.store.get(&id)?.expect("posted");
        seen(&mut holders, &j);
        if j.state == JobState::Done {
            break j;
        }
        if matches!(j.state, JobState::Failed | JobState::Cancelled | JobState::Paused) || Instant::now() > deadline {
            bail!("the job wasn't carried on to the end: {j:?}, held by {holders:?}");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    let names =
        |hs: &[String]| hs.iter().map(|h| ids.iter().position(|i| i == h).map_or("?".to_string(), |n| format!("gpu{}", n + 1))).collect::<Vec<_>>();
    // (The app sees the board through its sync, which can skip a short hold: the run's own record
    // says who finished it.)
    let by = done.result.as_ref().and_then(|r| r["node"].as_str()).unwrap_or("?").to_string();
    assert_eq!(by, "gpu2", "carried on by the node that opted in, held by {:?}", names(&holders));
    assert!(!names(&holders).contains(&"gpu3".to_string()), "gpu3 never claims: {:?}", names(&holders));
    assert_eq!(done.attempts, 2);

    for d in daemons.into_iter().flatten() {
        d.shutdown().await;
    }
    app.shutdown().await;
    Ok(())
}
