//! Pooled models (v0.26.0): one vLLM model served by several machines over Ray. Separate daemons
//! over Weirdnet on 127.0.0.1: an inference node, a model node that is the group's head and one
//! or two that are only Ray members. `ray` and `vllm` are mocks (`ymir-mock-ray`, and the mock
//! engine as `vllm serve`), so this checks what v0.26.0 adds on top of M7's groups: the group
//! comes up for the first request, its catalog entry names the head and members, status and
//! nodes show it, each rank is sized from the model folder, NCCL gets the policy's HCA and env,
//! it stops after its keep-warm time, and a member that fails takes every member down.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use clap::Parser as _;
use weirdnet_net::{Keypair, WEIRDNET};
use weirdnet_sync::Roster;
use ymir_core::control::{self, ControlRequest};
use ymir_core::membership::Membership;
use ymir_core::{Daemon, NodeConfig, Paths};

const MOCK: &str = env!("CARGO_BIN_EXE_ymir-mock-engine");

async fn ctl_with(home: &Path, args: &[&str], out: &mut dyn Write, input: &str) -> Result<()> {
    let mut argv = vec!["ymirctl".to_string(), "--home".into(), home.display().to_string()];
    argv.extend(args.iter().map(|a| a.to_string()));
    let cli = ymirctl::Cli::try_parse_from(argv)?;
    let mut input = std::io::Cursor::new(input.as_bytes().to_vec());
    ymirctl::run(cli, out, &mut input).await
}

async fn ctl(home: &Path, args: &[&str]) -> Result<String> {
    let mut out = Vec::new();
    ctl_with(home, args, &mut out, "").await?;
    Ok(String::from_utf8(out)?)
}

/// A daemon's home in `root/name`.
struct Home {
    home: PathBuf,
    paths: Paths,
}

/// node.toml for `roles`, on Weirdnet over 127.0.0.1 only, dialing `peers`.
fn home(root: &Path, name: &str, roles: &str, peers: &[String], models: &[&str]) -> Result<Home> {
    let home = root.join(name);
    let models_dir = root.join("models");
    std::fs::create_dir_all(&home)?;
    std::fs::create_dir_all(&models_dir)?;
    let mut local = String::new();
    for (i, id) in models.iter().enumerate() {
        std::fs::write(models_dir.join(format!("{id}.gguf")), b"GGUF mock")?;
        let role = if i == 0 { "role = \"main\"\n" } else { "" };
        local.push_str(&format!("[[model.local]]\nid = \"{id}\"\nfile = \"{id}.gguf\"\n{role}"));
    }
    let peers = peers.iter().map(|p| format!("\"{p}\"")).collect::<Vec<_>>().join(", ");
    let (m, i, a) = (roles.contains("model"), roles.contains("inference"), roles.contains("app"));
    let toml = format!(
        "[node]\nname = \"{name}\"\n[roles]\nmodel = {m}\ninference = {i}\napp = {a}\n[network]\nlisten = [\"/ip4/127.0.0.1/tcp/0\"]\nmdns = false\ndiscovery = false\nrelays = []\nsync_secs = 1\npeers = [{peers}]\n[model]\nllamacpp = \"system:{MOCK}\"\nvllm = \"off\"\nmodels_dir = \"{}\"\n{local}[inference.alerts]\nprobe_secs = 3600\n[app.bridge]\nport = 0\n",
        models_dir.display()
    );
    std::fs::write(home.join("node.toml"), toml)?;
    Ok(Home { paths: Paths::new(&home), home })
}

/// What `pool link` and `pool add` do, without the network: `from` certifies a new node for
/// `to` and the identity lands there.
fn prelink(from: &Membership, to: &Home, label: &str) -> Membership {
    let key = Keypair::generate_ed25519();
    let mut seed = from.seed().unwrap().0;
    let user = Keypair::ed25519_from_bytes(&mut seed).unwrap();
    let cert = Roster::self_certify(&WEIRDNET, &user, &key.public().to_peer_id().to_string(), label, 1).unwrap();
    from.approve(cert.clone()).unwrap();
    Membership::adopt(&to.paths.pool(), key, &from.seed().unwrap().0, cert, &from.link_settings()).unwrap()
}

async fn start(h: &Home) -> Result<Daemon> {
    Daemon::start(NodeConfig::load(&h.paths.config())?, h.paths.clone()).await
}

/// `/ip4/127.0.0.1/tcp/PORT/p2p/PEER` for a running daemon, from its control status.
async fn addr(h: &Home) -> Result<String> {
    let s = control::request(&h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
    let n = s.network.expect("on Weirdnet");
    let a = n.listening.iter().find(|a| a.starts_with("/ip4/127.0.0.1/tcp/")).expect("a loopback listener");
    let a = a.split("/p2p/").next().unwrap();
    Ok(format!("{a}/p2p/{}", n.peer))
}

/// Retries `f` until it is true or `secs` pass.
async fn eventually(secs: u64, what: &str, mut f: impl AsyncFnMut() -> Result<bool>) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        if f().await? {
            return Ok(());
        }
        if Instant::now() > deadline {
            bail!("gave up waiting for: {what}");
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

const MOCK_RAY: &str = env!("CARGO_BIN_EXE_ymir-mock-ray");

fn free_port() -> u16 {
    ymir_testkit::config_port()
}

fn append(h: &Home, text: &str) -> Result<()> {
    std::fs::OpenOptions::new().append(true).open(h.home.join("node.toml"))?.write_all(text.as_bytes())?;
    Ok(())
}

/// Makes a model node a `vllm-ray` member: its private link, the mock `ray` (and `ray_args`),
/// the mock engine as `vllm`, and for the leader a `[[model.split]]` with `engine = "vllm"`.
fn member(h: &Home, leader_port: Option<u16>, ray_args: &[&str]) -> Result<()> {
    let p = h.home.join("node.toml");
    let t = std::fs::read_to_string(&p)?;
    let args = ray_args.iter().map(|a| format!("\"{a}\"")).collect::<Vec<_>>().join(", ");
    std::fs::write(
        &p,
        t.replacen(
            "vllm = \"off\"\n",
            &format!("vllm = \"system:{MOCK}\"\nprivate_link = \"127.0.0.1\"\nray = \"system:{MOCK_RAY}\"\nray_args = [{args}]\n"),
            1,
        ),
    )?;
    if let Some(port) = leader_port {
        append(
            h,
            &format!("[[model.split]]\nid = \"big\"\nengine = \"vllm\"\nfile = \"big-model\"\nserve_port = {port}\ncontext = 8192\nslots = 2\n"),
        )?;
    }
    Ok(())
}

async fn peer(h: &Home) -> Result<String> {
    Ok(control::request(&h.paths.socket(), &ControlRequest::Status).await?.status.unwrap().network.unwrap().peer)
}

async fn listening(port: u16) -> bool {
    tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok()
}

fn log(h: &Home, role: &str) -> String {
    std::fs::read_to_string(h.paths.logs().join(format!("split-big-{role}.log"))).unwrap_or_default()
}

/// The pid of the mock head's child (Ray's `gcs_server` and raylet stand-in).
fn head_child(h: &Home) -> Option<u32> {
    log(h, "ray-head").lines().find_map(|l| l.strip_prefix("mock ray: child ")?.trim().parse().ok())
}

fn running(pid: u32) -> bool {
    // A zombie is gone for our purposes (its parent was killed with it).
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.rsplit_once(')').is_some_and(|(_, r)| r.trim_start().starts_with('Z')))
}

/// The pooled model's folder in the shared models dir: 8 layers, 8 KV heads of 128, 32768 tokens
/// trained, 3 GiB of weights (a sparse file, so it takes no disk).
fn big_model(models: &Path) -> Result<()> {
    let m = models.join("big-model");
    std::fs::create_dir_all(&m)?;
    std::fs::write(
        m.join("config.json"),
        r#"{"num_hidden_layers": 8, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096, "max_position_embeddings": 32768, "torch_dtype": "bfloat16"}"#,
    )?;
    std::fs::File::create(m.join("model.safetensors"))?.set_len(3 << 30)?;
    Ok(())
}

struct Pool {
    _tmp: tempfile::TempDir,
    inf_h: Home,
    lead_h: Home,
    work_h: Vec<Home>,
    inf: Daemon,
    lead: Daemon,
    work: Vec<Daemon>,
    ray_port: u16,
    lead_peer: String,
    work_peers: Vec<String>,
}

/// An inference node, a head and `workers` members, with `big` in the pool policy as a pooled
/// `vllm-ray` model (`policy_extra` adds to its `[[inference.split]]`); `work_ray_args` go to the
/// first member's `ray start`.
async fn pool(workers: usize, policy_extra: &str, work_ray_args: &[&str]) -> Result<Pool> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().to_path_buf();
    let inf_tmp = home(&root, "inf", "inference app", &[], &[])?;
    let first = Membership::create(&inf_tmp.paths.pool(), "inf")?;
    let lead_h = home(&root, "lead", "model", &[], &[])?;
    prelink(&first, &lead_h, "lead");
    let mut work_h = Vec::new();
    for i in 0..workers {
        let h = home(&root, &format!("work{i}"), "model", &[], &[])?;
        prelink(&first, &h, &format!("work{i}"));
        work_h.push(h);
    }
    drop(first);
    big_model(&root.join("models"))?;
    let (serve, ray_port) = (free_port(), free_port());
    member(&lead_h, Some(serve), &[])?;
    for (i, h) in work_h.iter().enumerate() {
        member(h, None, if i == 0 { work_ray_args } else { &[] })?;
    }
    let lead = start(&lead_h).await?;
    let mut work = Vec::new();
    for h in &work_h {
        work.push(start(h).await?);
    }
    let lead_peer = peer(&lead_h).await?;
    let mut work_peers = Vec::new();
    let mut models = vec![addr(&lead_h).await?];
    for h in &work_h {
        work_peers.push(peer(h).await?);
        models.push(addr(h).await?);
    }
    let inf_h = home(&root, "inf", "inference app", &models, &[])?;
    let mut policy = format!(
        "[[inference.pooled]]\nid = \"big\"\nbackend = \"vllm-ray\"\nsize = \"{}GiB\"\nhead = \"{lead_peer}\"\nray_port = {ray_port}\ntensor_parallel = 1\npipeline_parallel = {}\n\
         nccl_ib_hca = \"rocep1s0f1,roceP2p1s0f1\"\nenv = {{ NCCL_DEBUG = \"INFO\" }}\n{policy_extra}\n\
         [[inference.pooled.node]]\nnode = \"{lead_peer}\"\nlink = \"127.0.0.1\"\nmemory = \"6GiB\"\n",
        6 * workers + 2,
        workers + 1
    );
    for p in &work_peers {
        policy.push_str(&format!("[[inference.pooled.node]]\nnode = \"{p}\"\nlink = \"127.0.0.1\"\nmemory = \"6GiB\"\n"));
    }
    append(&inf_h, &policy)?;
    let inf = start(&inf_h).await?;
    eventually(60, "the model nodes join", async || Ok(ctl(&inf_h.home, &["nodes"]).await?.matches("serving").count() == workers + 1)).await?;
    Ok(Pool { _tmp: tmp, inf_h, lead_h, work_h, inf, lead, work, ray_port, lead_peer, work_peers })
}

impl Pool {
    async fn shutdown(self) {
        self.inf.shutdown().await;
        self.lead.shutdown().await;
        for w in self.work {
            w.shutdown().await;
        }
    }
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pooled_model_starts_on_its_first_request_shows_as_one_model_and_stops_when_idle() -> Result<()> {
    let p = pool(2, "keep_warm = \"4s\"", &[]).await?;
    let inf = p.inf.coordinator.clone().expect("the inference role");

    // Before any request: one catalog entry, loadable, answered by the head, all members listed.
    let entry = inf.agent_catalog().into_iter().find(|m| m.id == "big").expect("big in the catalog");
    let pooled = entry.pooled.clone().expect("a pooled entry");
    assert_eq!(pooled.served_by, p.lead_peer);
    assert_eq!(pooled.members, [p.lead_peer.clone(), p.work_peers[0].clone(), p.work_peers[1].clone()]);
    assert_eq!(pooled.backend, "vllm-ray");
    assert!(!pooled.up);
    assert!(entry.standin.is_none(), "a pooled model starts for the request itself");
    let st = ctl(&p.inf_h.home, &["group", "status"]).await?;
    assert!(st.contains("big  stopped  vllm-ray") && st.contains("starts on the first request"), "{st}");
    assert!(!listening(p.ray_port).await);

    // The first request brings the whole group up (no `group up`), then answers from the head.
    let a = ctl(&p.inf_h.home, &["chat", "--model", "big", "hello"]).await?;
    assert!(a.contains("Hello from big"), "the pooled model answers: {a}");
    assert!(listening(p.ray_port).await, "the Ray head is up");
    let vllm = log(&p.lead_h, "leader");
    assert!(vllm.contains("nodes=3 tp=1 pp=3"), "vllm serve ran on the 3-node cluster: {vllm}");
    // Each rank was sized from the folder: a third of 3 GiB of weights and of the KV cache
    // (8192 tokens x 2 sequences), not vLLM's 0.9 of the machine.
    let util: f64 = vllm
        .lines()
        .find_map(|l| l.strip_prefix("mock vllm: gpu-memory-utilization=")?.split_whitespace().next()?.parse().ok())
        .expect("a sized --gpu-memory-utilization");
    assert!(util > 0.0 && util < 0.9, "{util}");
    assert!(vllm.contains("max-model-len=8192"), "{vllm}");
    // NCCL got the policy's HCA list and extra env on the head and on every member.
    for (h, role) in [(&p.lead_h, "ray-head"), (&p.work_h[0], "ray-worker"), (&p.work_h[1], "ray-worker")] {
        let l = log(h, role);
        for want in ["mock ray env NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1", "mock ray env NCCL_DEBUG=INFO", "mock ray env NCCL_SOCKET_IFNAME==lo"] {
            assert!(l.contains(want), "{role}: {want}: {l}");
        }
    }
    let entry = inf.agent_catalog().into_iter().find(|m| m.id == "big").unwrap();
    assert!(entry.pooled.as_ref().is_some_and(|p| p.up), "the catalog says it is up");

    // Status on the inference node, nodes, and the head's own status show the pooled state.
    let s = ctl(&p.inf_h.home, &["status"]).await?;
    assert!(s.contains("Pooled models:") && s.contains("big  up  vllm-ray") && s.contains("tp 1 x pp 3"), "{s}");
    let n = ctl(&p.inf_h.home, &["nodes"]).await?;
    assert!(n.contains("pooled: big (head)") && n.matches("pooled: big (member)").count() == 2, "{n}");
    let hs = ctl(&p.lead_h.home, &["status"]).await?;
    assert!(hs.contains("Group split-big here: head of big, running (ray-head, leader)"), "{hs}");
    assert!(hs.contains("each rank reserves"), "the head shows its sizing: {hs}");
    let ws = ctl(&p.work_h[0].home, &["status"]).await?;
    assert!(ws.contains("Group split-big here: member of big, running (ray-worker)"), "{ws}");

    // A request keeps it up; then, idle for its keep_warm (4 s), every member stops.
    let child = head_child(&p.lead_h).expect("the head's child pid");
    ctl(&p.inf_h.home, &["chat", "--model", "big", "again"]).await?;
    assert!(listening(p.ray_port).await, "still up right after a request");
    eventually(30, "the idle group stops", async || Ok(!listening(p.ray_port).await)).await?;
    eventually(15, "with the head's child", async || Ok(!running(child))).await?;
    let st = ctl(&p.inf_h.home, &["group", "status"]).await?;
    assert!(st.contains("stopped  big  idle for 4s (keep_warm)") && st.contains("no group is up"), "{st}");
    eventually(15, "the members leave", async || Ok(ctl(&p.work_h[1].home, &["status"]).await.is_ok_and(|s| !s.contains("Group split-big")))).await?;

    // The next request starts it again.
    let a = ctl(&p.inf_h.home, &["chat", "--model", "big", "back?"]).await?;
    assert!(a.contains("Hello from big"), "{a}");
    assert!(listening(p.ray_port).await);
    p.shutdown().await;
    Ok(())
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_member_that_fails_takes_every_member_down_at_once() -> Result<()> {
    // The member's `ray start` dies 8 s after joining, as a crashed raylet or GPU would.
    let p = pool(1, "keep_warm = \"off\"", &["--mock-die-after", "8"]).await?;
    let a = ctl(&p.inf_h.home, &["chat", "--model", "big", "hello"]).await?;
    assert!(a.contains("Hello from big"), "{a}");
    let child = head_child(&p.lead_h).expect("the head's child pid");
    let st = ctl(&p.inf_h.home, &["group", "status"]).await?;
    assert!(st.contains("big  up") && st.contains("stays up"), "keep_warm off: {st}");
    eventually(60, "the lost member takes the group down", async || {
        Ok(ctl(&p.inf_h.home, &["group", "status"]).await?.contains("lost  big  a process of the group on"))
    })
    .await?;
    eventually(15, "the head stops", async || Ok(!listening(p.ray_port).await)).await?;
    eventually(15, "and its child", async || Ok(!running(child))).await?;
    assert!(log(&p.work_h[0], "ray-worker").contains("mock ray worker dies"), "{}", log(&p.work_h[0], "ray-worker"));
    let s = ctl(&p.inf_h.home, &["status"]).await?;
    assert!(s.contains("big  stopped") && s.contains("last stopped: a process of the group on"), "{s}");
    p.shutdown().await;
    Ok(())
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_member_short_of_room_is_refused_before_anything_starts() -> Result<()> {
    // Each of the 2 ranks needs about 3.8 GiB (half of 3 GiB of weights, half the KV cache, its
    // runtime): 6 GiB a member fits, 2 GiB on the member doesn't (the plan's 8 GiB in all does).
    let p = pool(1, "", &[]).await?;
    let toml = p.inf_h.home.join("node.toml");
    let t = std::fs::read_to_string(&toml)?;
    let w = &p.work_peers[0];
    std::fs::write(
        &toml,
        t.replace(
            &format!("node = \"{w}\"\nlink = \"127.0.0.1\"\nmemory = \"6GiB\""),
            &format!("node = \"{w}\"\nlink = \"127.0.0.1\"\nmemory = \"2GiB\""),
        ),
    )?;
    let Pool { _tmp, inf_h, lead_h, inf, lead, work, ray_port, .. } = p;
    inf.shutdown().await;
    let inf = start(&inf_h).await?;
    eventually(60, "the model nodes join", async || Ok(ctl(&inf_h.home, &["nodes"]).await?.matches("serving").count() == 2)).await?;
    let e = ctl(&inf_h.home, &["group", "up", "big"]).await.unwrap_err().to_string();
    assert!(e.contains("pooled vLLM sizing") && e.contains("gives the group 2.0 GiB"), "{e}");
    eventually(15, "nothing is left running", async || Ok(!listening(ray_port).await)).await?;
    assert!(!log(&lead_h, "leader").contains("mock vllm"), "vLLM never started");
    inf.shutdown().await;
    lead.shutdown().await;
    for w in work {
        w.shutdown().await;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn status_answers_while_a_pooled_model_starts_and_group_down_stops_the_start() -> Result<()> {
    // The member joins the head's Ray only after 60 s, so the start is still waiting on it.
    let p = pool(1, "keep_warm = \"off\"", &["--mock-join-delay", "60"]).await?;
    let home = p.inf_h.home.clone();
    // ymirctl's future is not Send: run it on a thread of its own.
    let up = tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread().enable_all().build().expect("a runtime").block_on(ctl(&home, &["group", "up", "big"]))
    });
    eventually(30, "the head's Ray is up and waiting", async || Ok(listening(p.ray_port).await)).await?;
    // Status, group status and nodes answer at once (they waited on the start before 0.26.1).
    let t = std::time::Duration::from_secs(5);
    let st = tokio::time::timeout(t, ctl(&p.inf_h.home, &["group", "status"])).await.expect("group status answers")?;
    assert!(st.contains("big  starting  vllm-ray"), "{st}");
    let hs = tokio::time::timeout(t, ctl(&p.lead_h.home, &["status"])).await.expect("the head's status answers")?;
    assert!(hs.contains("Group split-big here: head of big, starting"), "{hs}");
    tokio::time::timeout(t, ctl(&p.work_h[0].home, &["status"])).await.expect("the member's status answers")?;
    // A member's part is up once its `ray start` runs (the head's start waits for it to join),
    // and its status names the group only from then: before, it reads "member of ?".
    eventually(15, "the member's part is up", async || {
        Ok(ctl(&p.work_h[0].home, &["status"]).await.is_ok_and(|s| s.contains("Group split-big here: member of big")))
    })
    .await?;
    tokio::time::timeout(t, ctl(&p.inf_h.home, &["nodes"])).await.expect("nodes answers")?;
    // `group down` stops the start: the head's Ray goes, the start fails, nothing is left.
    let child = head_child(&p.lead_h).expect("the head's child pid");
    let down =
        tokio::time::timeout(std::time::Duration::from_secs(30), ctl(&p.inf_h.home, &["group", "down", "big"])).await.expect("group down answers");
    assert!(down.is_ok(), "{down:?}");
    eventually(15, "the head stops", async || Ok(!listening(p.ray_port).await)).await?;
    eventually(15, "with its child", async || Ok(!running(child))).await?;
    let e = tokio::time::timeout(std::time::Duration::from_secs(30), up).await.expect("the start ends")?.unwrap_err().to_string();
    assert!(e.contains("stopped while it started"), "{e}");
    eventually(15, "the members leave", async || {
        Ok(ctl(&p.work_h[0].home, &["status"]).await.is_ok_and(|s| !s.contains("Group split-big"))
            && ctl(&p.lead_h.home, &["status"]).await.is_ok_and(|s| !s.contains("Group split-big")))
    })
    .await?;
    let st = ctl(&p.inf_h.home, &["group", "status"]).await?;
    assert!(st.contains("big  stopped"), "{st}");
    p.shutdown().await;
    Ok(())
}
