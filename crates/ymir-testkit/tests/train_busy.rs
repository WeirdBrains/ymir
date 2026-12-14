//! Training jobs on a node that is busy or too small (training plan P3b): a GPU held by someone
//! else, a reservation refused after the claim, and hardware needs that do not fit. Mock trainer,
//! the file job store, no ymird.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use serde_json::json;
use ymir_core::train::{self, Hyper, RunSpec};
use ymir_core::train_job::{self, BlobFetch, Ctx, FileJobStore, JobPolicy, JobState, JobUpdate, LocalBlobs, Needs};
use ymir_core::{NodeConfig, Paths};

const MOCK: &str = env!("CARGO_BIN_EXE_ymir-mock-engine");
const TRAINER: &str = env!("CARGO_BIN_EXE_ymir-mock-trainer");

struct Node {
    root: PathBuf,
    paths: Paths,
}

impl Node {
    fn new(base: &Path, name: &str) -> Result<Self> {
        let root = base.join(name);
        std::fs::create_dir_all(root.join("ymir"))?;
        std::fs::create_dir_all(root.join("models"))?;
        std::fs::write(root.join("models/alpha.gguf"), b"GGUF mock base")?;
        Ok(Self { paths: Paths::new(root.join("ymir")), root })
    }

    /// node.toml for `name`: base `alpha` at `revision`, the mock trainer, `[train] resume`, and
    /// trainer env.
    fn config(&self, name: &str, revision: &str, resume: bool, env: &[(&str, &str)]) -> Result<NodeConfig> {
        let env: String = env.iter().map(|(k, v)| format!("{k} = \"{v}\"\n")).collect();
        let toml = format!(
            "[node]\nname = \"{name}\"\n[roles]\nmodel = true\ninference = true\napp = false\n[model]\nllamacpp = \"system:{MOCK}\"\nvllm = \"off\"\nmodels_dir = \"{}\"\n[[model.local]]\nid = \"alpha\"\nfile = \"alpha.gguf\"\nrole = \"main\"\nrevision = \"{revision}\"\n[train]\ntrainer = \"{TRAINER}\"\nbuild = \"b0000\"\nresume = {resume}\n[train.env]\nYMIR_MOCK_TRAINER_RECORD = \"{}\"\n{env}",
            self.root.join("models").display(),
            self.root.join("trainer.calls").display()
        );
        std::fs::write(self.paths.config(), &toml)?;
        Ok(toml::from_str(&toml)?)
    }
}

/// A generated dataset (P1) of two usable rows with its manifest.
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

/// The shared stores (the synced record's stand-in) as seen by device `me`.
fn ctx(shared: &Path, me: &str) -> Result<Ctx> {
    Ok(Ctx {
        store: Arc::new(FileJobStore::open(shared.join("jobs"))?),
        blobs: Arc::new(LocalBlobs::open(shared.join("blobs"))?),
        me: me.into(),
        fetch: None,
    })
}

fn quick() -> JobPolicy {
    JobPolicy { claim_ms: 2_000, renew_ms: 100, takeover_after_ms: 0, max_attempts: 3, retry_backoff_ms: 0, ..Default::default() }
}

fn spec(data: &Path, epochs: u32) -> RunSpec {
    RunSpec { base: "alpha".into(), dataset: data.to_path_buf(), hyper: Hyper { epochs, ..Default::default() }, ..Default::default() }
}

fn never() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
    Box::pin(std::future::pending())
}

/// Takes this node's GPU for another holder while the job's files are fetched, after the claim:
/// a reservation refused between the claim and the run.
struct GrabTheGpu(Paths);

#[async_trait::async_trait]
impl BlobFetch for GrabTheGpu {
    async fn ensure(&self, _root: &str, _holders: &[String]) -> Result<Option<String>> {
        train::take_lock(&self.0, "someone else", None, None)?;
        Ok(None)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_whose_gpu_is_held_leaves_the_job_queued_and_spends_no_attempt() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let shared = tmp.path().join("shared");
    let data = dataset(tmp.path())?;
    let n = Node::new(tmp.path(), "gpu1")?;
    let cfg = n.config("gpu1", "r1", false, &[])?;
    let c = ctx(&shared, "gpu1")?;
    train::take_lock(&n.paths, train::OPERATOR, None, None)?;

    let mut seen = Vec::new();
    let err = train_job::start(&n.paths, &cfg, &c, &spec(&data, 2), quick(), &mut never(), &mut |u| seen.push(u)).await.unwrap_err();
    assert!(format!("{err:#}").contains("held by operator"), "{err:#}");
    let id = seen.iter().find_map(|u| if let JobUpdate::Posted { job } = u { Some(job.clone()) } else { None }).expect("posted");
    let job = c.store.get(&id)?.expect("the job");
    assert_eq!(job.state, JobState::Queued, "a busy node is not the job's fault: {:?}", job.failure);
    assert_eq!(job.attempts, 0, "and it spends no attempt");

    // Once the GPU is free, the same node runs it.
    train::drop_lock(&n.paths, train::OPERATOR)?;
    let record = train_job::resume(&n.paths, &cfg, &c, &id, false, false, &mut never(), &mut |_| {}).await?;
    assert_eq!(record.status, train::RunStatus::Done);
    assert_eq!(c.store.get(&id)?.unwrap().state, JobState::Done);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reservation_refused_after_the_claim_fails_the_attempt_with_a_retry() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let shared = tmp.path().join("shared");
    let data = dataset(tmp.path())?;
    let n = Node::new(tmp.path(), "gpu1")?;
    let cfg = n.config("gpu1", "r1", false, &[])?;
    let c = ctx(&shared, "gpu1")?;
    let grabbing = Ctx { fetch: Some(Arc::new(GrabTheGpu(n.paths.clone()))), ..ctx(&shared, "gpu1")? };

    let mut seen = Vec::new();
    let err = train_job::start(&n.paths, &cfg, &grabbing, &spec(&data, 2), quick(), &mut never(), &mut |u| seen.push(u)).await.unwrap_err();
    assert!(format!("{err:#}").contains("held by someone else"), "{err:#}");
    let id = seen.iter().find_map(|u| if let JobUpdate::Posted { job } = u { Some(job.clone()) } else { None }).expect("posted");
    let job = c.store.get(&id)?.expect("the job");
    assert_eq!(job.state, JobState::Queued, "a refused reservation is retried, not final: {:?}", job.failure);
    assert_eq!(job.attempts, 1);
    assert!(job.failure.as_deref().is_some_and(|f| f.contains("someone else")), "{:?}", job.failure);

    train::drop_lock(&n.paths, "someone else")?;
    let record = train_job::resume(&n.paths, &cfg, &c, &id, false, false, &mut never(), &mut |_| {}).await?;
    assert_eq!(record.status, train::RunStatus::Done);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_is_refused_before_the_claim_where_its_needs_dont_fit() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let shared = tmp.path().join("shared");
    let data = dataset(tmp.path())?;
    let n = Node::new(tmp.path(), "gpu1")?;
    let cfg = n.config("gpu1", "r1", false, &[])?;
    let c = ctx(&shared, "gpu1")?;

    // More disk than any test machine has: refused here, before a claim, so no attempt is spent.
    let huge = RunSpec { needs: Needs { gpu_mem_mb: None, disk_mb: Some(u64::MAX / 2) }, ..spec(&data, 1) };
    let mut seen = Vec::new();
    let err = train_job::start(&n.paths, &cfg, &c, &huge, quick(), &mut never(), &mut |u| seen.push(u)).await.unwrap_err();
    assert!(format!("{err:#}").contains("MiB of disk"), "{err:#}");
    let id = seen.iter().find_map(|u| if let JobUpdate::Posted { job } = u { Some(job.clone()) } else { None }).expect("posted");
    let job = c.store.get(&id)?.expect("the job");
    assert_eq!((job.state, job.attempts), (JobState::Queued, 0));
    assert_eq!(job.payload.needs.disk_mb, Some(u64::MAX / 2), "the given figure is recorded");
    assert!(job.payload.needs.gpu_mem_mb.is_some_and(|g| g >= 1024), "the left-out figure is estimated: {:?}", job.payload.needs);
    Ok(())
}
