//! Model sources end to end: `ymir_core::model_source`'s external source against a real program
//! (`ymir-mock-source`) over the JSON-lines protocol, and `ymirctl models pull` and `list` with a
//! `[[model.source]]` in node.toml. No network.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use sha2::{Digest, Sha256};
use weirdnet_model::ModelStore;
use ymir_core::Paths;
use ymir_core::model_source::{self, ModelRef, ModelSource, Registry, SourceConfig, Stage, external::ExternalSource};

/// GGUF header bytes (version 3, no tensors) for a `llama` model, then weights.
fn gguf(pad: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    let kv = [("general.architecture", "llama"), ("general.type", "model")];
    out.extend((kv.len() as u64).to_le_bytes());
    let s = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    for (k, v) in kv {
        s(&mut out, k);
        out.extend(8u32.to_le_bytes());
        s(&mut out, v);
    }
    out.extend((0..pad).map(|i| (i % 251) as u8));
    out
}

struct Fx {
    _t: tempfile::TempDir,
    files: PathBuf,
    models: PathBuf,
    home: PathBuf,
    weights: Vec<u8>,
}

fn fixture() -> Fx {
    let t = tempfile::tempdir().unwrap();
    let files = t.path().join("served");
    std::fs::create_dir_all(&files).unwrap();
    let weights = gguf(20_000);
    std::fs::write(files.join("tiny-Q8_0.gguf"), &weights).unwrap();
    let (models, home) = (t.path().join("models"), t.path().join("home"));
    std::fs::create_dir_all(&home).unwrap();
    Fx { files, models, home, weights, _t: t }
}

fn cfg(fx: &Fx, env: &[(&str, &str)]) -> SourceConfig {
    let mut e: BTreeMap<String, String> = env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    e.insert("YMIR_MOCK_SOURCE_DIR".into(), fx.files.to_string_lossy().into_owned());
    SourceConfig {
        scheme: "example".into(),
        enabled: true,
        command: env!("CARGO_BIN_EXE_ymir-mock-source").into(),
        args: vec![],
        env: e,
        timeout_secs: 5,
        fetch_idle_secs: 5,
    }
}

fn want() -> ModelRef {
    ModelRef::parse("example:alice/tiny@1").unwrap()
}

async fn pull_with(fx: &Fx, env: &[(&str, &str)]) -> anyhow::Result<model_source::Pulled> {
    let reg = Registry::from_config(&[cfg(fx, env)])?;
    let source = reg.get("example").unwrap();
    model_source::pull(&ModelStore::new(&fx.models), source.as_ref(), &want(), None, &|_, _, _| {}).await
}

#[tokio::test]
async fn a_program_resolves_and_fetches_a_model_that_ymir_checks_and_places() {
    let fx = fixture();
    let source = ExternalSource::new(cfg(&fx, &[]));
    let resolved = source.resolve(&want()).await.unwrap();
    assert_eq!(resolved.files.len(), 1);
    assert_eq!(resolved.files[0].sha256, Some(Sha256::digest(&fx.weights).into()));
    assert_eq!(resolved.provenance.attestation, b"mock attestation for example:alice/tiny@1");

    let seen = Mutex::new(Vec::new());
    let store = ModelStore::new(&fx.models);
    let p = model_source::pull(&store, &source, &want(), None, &|s, d, t| seen.lock().unwrap().push((s, d, t))).await.unwrap();
    assert_eq!(std::fs::read(&p.path).unwrap(), fx.weights);
    let fetching = seen.lock().unwrap().iter().filter(|(s, _, _)| *s == Stage::Fetching).count();
    assert!(fetching > 3, "progress lines come through: {fetching}");
    let rec = model_source::source_of(p.model.provenance.as_ref().unwrap()).unwrap();
    assert_eq!((rec.reference.as_str(), rec.publisher.as_str(), rec.manifest_id.as_str()), ("example:alice/tiny@1", "alice", "mock-manifest"));
    assert_eq!(rec.attestation_bytes().unwrap(), b"mock attestation for example:alice/tiny@1");
}

#[tokio::test]
async fn files_without_a_sha256_are_hashed_and_bad_bytes_are_refused() {
    let fx = fixture();
    let p = pull_with(&fx, &[("YMIR_MOCK_SOURCE_NO_SHA", "1")]).await.unwrap();
    assert_eq!(p.model.provenance.unwrap().files[0].sha256, hex::encode(Sha256::digest(&fx.weights)));

    let fx = fixture();
    let err = pull_with(&fx, &[("YMIR_MOCK_SOURCE_FAULT", "bad-bytes")]).await.unwrap_err();
    assert!(format!("{err:#}").contains("do not match"), "{err:#}");
    assert!(model_source::stored_models(&ModelStore::new(&fx.models)).is_empty());
}

#[tokio::test]
async fn a_misbehaving_program_is_reported_in_its_own_words() {
    for (fault, expect) in [
        ("not-found", "no such model here (not_found)"),
        ("garbage", "not a protocol answer"),
        ("die", "giving up on purpose"),
        ("silent", "said nothing for 1 s"),
        ("protocol-2", "speaks protocol 2"),
        ("wrong-id", "answered request 100"),
    ] {
        let fx = fixture();
        let c = SourceConfig { timeout_secs: 1, ..cfg(&fx, &[("YMIR_MOCK_SOURCE_FAULT", fault)]) };
        let err = ExternalSource::new(c).resolve(&want()).await.unwrap_err();
        assert!(format!("{err:#}").contains(expect), "{fault}: {err:#}");
    }
    // A program for another scheme is refused at the handshake.
    let fx = fixture();
    let err = ExternalSource::new(cfg(&fx, &[("YMIR_MOCK_SOURCE_SCHEME", "other")])).resolve(&want()).await.unwrap_err();
    assert!(err.to_string().contains("serves [\"other\"]"), "{err:#}");
    // A program that isn't there.
    let err = ExternalSource::new(SourceConfig { command: fx.files.join("missing").to_string_lossy().into_owned(), ..cfg(&fx, &[]) })
        .resolve(&want())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("starting the example source"), "{err:#}");
}

fn node_toml(fx: &Fx, record: &Path) -> String {
    let c = cfg(fx, &[("YMIR_MOCK_SOURCE_RECORD", &record.to_string_lossy())]);
    let mut t = String::from("[node]\nname = \"n\"\n\n[[model.source]]\n");
    t += &format!("scheme = \"example\"\ncommand = {}\n", toml::Value::String(c.command.clone()));
    t += "[model.source.env]\n";
    for (k, v) in &c.env {
        t += &format!("{k} = {}\n", toml::Value::String(v.clone()));
    }
    t
}

async fn ymirctl(paths: &Paths, cmd: ymirctl::models::ModelsCmd) -> anyhow::Result<String> {
    let mut out = Vec::new();
    ymirctl::models::run(paths, &mut out, &mut Cursor::new(Vec::new()), cmd).await?;
    Ok(String::from_utf8(out).unwrap())
}

fn pull_cmd(fx: &Fx, repo: &str) -> ymirctl::models::ModelsCmd {
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        cmd: ymirctl::models::ModelsCmd,
    }
    Cli::parse_from(["models", "pull", repo, "--dir", &fx.models.to_string_lossy()]).cmd
}

fn list_cmd(fx: &Fx) -> ymirctl::models::ModelsCmd {
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        cmd: ymirctl::models::ModelsCmd,
    }
    Cli::parse_from(["models", "list", "--dir", &fx.models.to_string_lossy()]).cmd
}

#[tokio::test]
async fn ymirctl_pulls_from_a_source_in_node_toml_and_lists_where_it_came_from() {
    let fx = fixture();
    let record = fx.home.join("requests.jsonl");
    let paths = Paths::new(&fx.home);
    std::fs::write(paths.config(), node_toml(&fx, &record)).unwrap();
    let out = ymirctl(&paths, pull_cmd(&fx, "example:alice/tiny@1")).await.unwrap();
    assert!(out.contains("example:alice/tiny@1: fetched, sizes and SHA-256 verified"), "{out}");
    assert!(out.contains("Source: example:alice/tiny@1 (publisher alice, manifest mock-manifest, version 1)"), "{out}");
    assert!(out.contains("[[model.local]]") && out.contains("id = \"tiny\""), "{out}");
    let list = ymirctl(&paths, list_cmd(&fx)).await.unwrap();
    assert!(list.contains("from example:alice/tiny@1"), "{list}");
    let ops: Vec<String> = std::fs::read_to_string(&record)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["op"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ops, ["hello", "resolve", "hello", "fetch"]);
    // Again: already there, resolved but not fetched.
    let again = ymirctl(&paths, pull_cmd(&fx, "example:alice/tiny@1")).await.unwrap();
    assert!(again.contains("already here"), "{again}");
    assert_eq!(std::fs::read_to_string(&record).unwrap().lines().count(), 6);
}

#[tokio::test]
async fn hub_only_flags_with_a_source_reference_never_start_the_program() {
    let fx = fixture();
    let record = fx.home.join("requests.jsonl");
    let paths = Paths::new(&fx.home);
    std::fs::write(paths.config(), node_toml(&fx, &record)).unwrap();
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        cmd: ymirctl::models::ModelsCmd,
    }
    for flags in [&["--quant", "Q4_K_M"][..], &["--node", "auto"], &["--serve"]] {
        let mut argv = vec!["models", "pull", "example:alice/tiny@1"];
        argv.extend_from_slice(flags);
        let err = ymirctl(&paths, Cli::parse_from(argv).cmd).await.unwrap_err();
        assert!(err.to_string().contains("does not apply"), "{flags:?}: {err:#}");
    }
    assert!(!record.exists(), "the source was not asked");
}
