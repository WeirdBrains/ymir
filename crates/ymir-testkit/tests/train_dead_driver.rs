//! A job driver that dies mid-run (training plan P3b). On Weirdnet the job's claim lives in
//! `ymird` (the board's claim renews itself there) while `ymirctl train run --job` drives the run;
//! when that process is killed, `ymird` must let go of the claim, or the job stays held, and never
//! taken over, until the daemon stops. Its reservation of the node must go too, once the run's
//! lock is stale, so the node's models load again. Two daemons on 127.0.0.1: the app node holds
//! the seed; gpu1 is a cert-only model node (the only voter) running the mock trainer slowly. The
//! driver is a task in this process, aborted mid-run; its lock is then pointed at a process that
//! has exited, as a killed `ymirctl`'s would be.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde_json::json;
use weirdnet_net::{Keypair, WEIRDNET};
use weirdnet_sync::Roster;
use ymir_core::control::{self, ControlRequest};
use ymir_core::membership::{Membership, ServiceRole};
use ymir_core::train::{self, Hyper, RunSpec};
use ymir_core::train_job::{self, JobPolicy, JobState, JobUpdate};
use ymir_core::train_jobs_ctl::cli_ctx;
use ymir_core::{Daemon, NodeConfig, Paths};

const MOCK: &str = env!("CARGO_BIN_EXE_ymir-mock-engine");
const TRAINER: &str = env!("CARGO_BIN_EXE_ymir-mock-trainer");

fn home(base: &Path, name: &str, model: bool, peers: &[String], env: &[(&str, &str)]) -> Result<Paths> {
    let root = base.join(name);
    std::fs::create_dir_all(root.join("ymir"))?;
    std::fs::create_dir_all(root.join("models"))?;
    std::fs::write(root.join("models/alpha.gguf"), b"GGUF mock base")?;
    let peers = peers.iter().map(|p| format!("\"{p}\"")).collect::<Vec<_>>().join(", ");
    let env: String = env.iter().map(|(k, v)| format!("{k} = \"{v}\"\n")).collect();
    let toml = format!(
        "[node]\nname = \"{name}\"\n[roles]\nmodel = {model}\ninference = false\napp = {app}\n[network]\nlisten = [\"/ip4/127.0.0.1/tcp/0\"]\nmdns = false\ndiscovery = false\nrelays = []\npeers = [{peers}]\nsync_secs = 1\n[model]\nllamacpp = \"system:{MOCK}\"\nvllm = \"off\"\nmodels_dir = \"{}\"\n[[model.local]]\nid = \"alpha\"\nfile = \"alpha.gguf\"\nrole = \"main\"\nrevision = \"r1\"\n[train]\ntrainer = \"{TRAINER}\"\nbuild = \"b0000\"\nresume = true\n[train.env]\n{env}[app.bridge]\nport = 0\n",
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

/// Who holds this box's model role, as its ymird reports it.
async fn reserved(p: &Paths) -> Result<Option<String>> {
    let s = control::request(&p.socket(), &ControlRequest::Status).await?.status.unwrap();
    Ok(s.nodes.into_iter().find(|n| n.local).and_then(|n| n.reserved))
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

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

#[tokio::test(flavor = "multi_thread")]
async fn a_killed_job_driver_loses_its_claim_and_its_reservation() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let base = tmp.path();
    let data = dataset(base)?;

    let app_p = home(base, "app", false, &[], &[])?;
    let holder = Membership::create(&app_p.pool(), "app")?;
    let user = holder.user_keypair()?;
    let key = Keypair::generate_ed25519();
    let peer = key.public().to_peer_id().to_string();
    let cert = Roster::self_certify(&WEIRDNET, &user, &peer, "gpu1", 1)?;
    let bundle = holder.service_bundle(&peer, ServiceRole::Model)?;
    holder.approve(cert.clone())?;
    let user_pub = user.public().encode_protobuf();
    drop(holder);

    let gpu1_p = home(base, "gpu1", true, &[], &[("YMIR_MOCK_TRAINER_STEP_MS", "1000")])?;
    Membership::adopt_service(&gpu1_p.pool(), key, &user_pub, cert, &bundle)?;
    let gpu1 = Daemon::start(NodeConfig::load(&gpu1_p.config())?, gpu1_p.clone()).await?;
    let started = Instant::now();
    let gpu1_addr = addr(&gpu1_p).await?;
    let app_p = home(base, "app", false, &[gpu1_addr], &[])?;
    let app = Daemon::start(NodeConfig::load(&app_p.config())?, app_p.clone()).await?;
    let cfg1 = NodeConfig::load(&gpu1_p.config())?;
    let c1 = cli_ctx(&gpu1_p, &cfg1).await?;
    assert!(c1.fetch.is_some(), "the driver goes through gpu1's ymird");

    // The voter grants nothing inside its restart grace (the default claim time).
    let grace = Duration::from_millis(JobPolicy::default().claim_ms) + Duration::from_secs(2);
    tokio::time::sleep(grace.saturating_sub(started.elapsed())).await;

    // The driver starts a slow 5-epoch job (a second per step) ...
    let policy = JobPolicy { claim_ms: 3_000, renew_ms: 300, takeover_after_ms: 1_000, max_attempts: 3, retry_backoff_ms: 0, ..Default::default() };
    let spec = RunSpec { base: "alpha".into(), dataset: data.clone(), hyper: Hyper { epochs: 5, ..Default::default() }, ..Default::default() };
    let (posted_tx, mut posted_rx) = tokio::sync::mpsc::unbounded_channel();
    // The driver gets its own thread and runtime, as a separate ymirctl process would: its job
    // store calls block, which must not stall the daemons' runtime.
    let (kill_tx, kill_rx) = std::sync::mpsc::channel::<()>();
    let driver = {
        let (p, cfg) = (gpu1_p.clone(), cfg1.clone());
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("driver runtime");
            let c = rt.block_on(cli_ctx(&p, &cfg)).expect("driver ctx");
            rt.spawn(async move {
                let mut cancel: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> = Box::pin(std::future::pending());
                let _ = train_job::start(&p, &cfg, &c, &spec, policy, &mut cancel, &mut |u| {
                    if let JobUpdate::Posted { job } = u {
                        let _ = posted_tx.send(job);
                    }
                })
                .await;
            });
            let _ = kill_rx.recv();
            // Gone at once, mid-run, with no goodbye: like a killed process.
            rt.shutdown_background();
        })
    };
    let id = tokio::time::timeout(Duration::from_secs(60), posted_rx.recv()).await?.expect("posted");

    // ... and is running under its claim, the node reserved for the run.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let j = c1.store.get(&id)?;
        let held = j.as_ref().is_some_and(|j| j.state == JobState::Running && j.lease.as_ref().is_some_and(|l| l.holder == c1.me));
        let r = reserved(&gpu1_p).await?;
        if held && r.as_deref().is_some_and(|h| h.starts_with(train::RUN_HOLDER)) {
            break;
        }
        if Instant::now() > deadline {
            bail!("the job never ran under its claim with the node reserved: {j:?}, reserved {r:?}");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // The driver dies: nothing more from it, not even a release. Its lock now names a process
    // that has exited, as a killed ymirctl's would.
    let _ = kill_tx.send(());
    let _ = tokio::task::spawn_blocking(move || driver.join()).await;
    let mut gone = std::process::Command::new("true").spawn()?;
    gone.wait()?;
    let lock_path = train::lock_path(&gpu1_p);
    let mut lock: train::Lock = serde_json::from_slice(&std::fs::read(&lock_path)?)?;
    lock.pid = Some(gone.id());
    std::fs::write(&lock_path, serde_json::to_vec(&lock)?)?;
    assert!(train::held(&gpu1_p).is_none(), "the lock is stale");

    // ymird lets go of the claim within a few renewals, so the lease lapses and the job is
    // stalled (takeover can start), and it releases the run's reservation.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let j = c1.store.get(&id)?.expect("the job");
        let r = reserved(&gpu1_p).await?;
        if j.stalled(now()) && r.is_none() {
            break;
        }
        if Instant::now() > deadline {
            bail!("30 s after the driver died: stalled {}, lease {:?}, node reserved for {r:?}", j.stalled(now()), j.lease);
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    // A person (or another node) carries it on: resume claims it again.
    let c1 = cli_ctx(&gpu1_p, &cfg1).await?;
    let mut cancel: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> = Box::pin(std::future::pending());
    let deadline = Instant::now() + Duration::from_secs(30);
    let record = loop {
        match train_job::resume(&gpu1_p, &cfg1, &c1, &id, false, false, &mut cancel, &mut |_| {}).await {
            Ok(r) => break r,
            Err(e) if Instant::now() < deadline && ["holds the job", "claimed again", "no quorum"].iter().any(|w| format!("{e:#}").contains(w)) => {
                tokio::time::sleep(Duration::from_millis(500)).await
            }
            Err(e) => bail!("resuming after the driver died: {e:#}"),
        }
    };
    assert_eq!(record.status, train::RunStatus::Done);
    assert_eq!(c1.store.get(&id)?.unwrap().state, JobState::Done);

    app.shutdown().await;
    gpu1.shutdown().await;
    Ok(())
}
