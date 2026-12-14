use std::sync::Mutex;

use super::*;
use crate::NodeConfig;

/// GGUF header bytes (version 3, no tensors), a model of architecture `llama`, then weights.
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
    out.extend(std::iter::repeat_n(7u8, pad));
    out
}

fn sha(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

/// What the in-process source does wrong, if anything.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// Writes other bytes of the same size.
    Bytes,
    /// Writes one byte more.
    Size,
    /// Leaves a file out.
    Missing,
    /// Gives no SHA-256 (Ymir hashes the file).
    NoSha,
    /// Answers with another name.
    OtherName,
}

struct Fake {
    files: Vec<(String, Vec<u8>)>,
    fault: Fault,
    fetches: Mutex<u32>,
}

impl Fake {
    fn new(fault: Fault) -> Fake {
        Fake { files: vec![("tiny-Q8_0.gguf".into(), gguf(8192))], fault, fetches: Mutex::new(0) }
    }
}

#[async_trait]
impl ModelSource for Fake {
    fn scheme(&self) -> &str {
        "example"
    }

    async fn resolve(&self, r: &ModelRef) -> Result<ResolvedModel> {
        let mut reference = r.clone();
        if reference.version == "latest" {
            reference.version = "7".into();
        }
        if self.fault == Fault::OtherName {
            reference.name = "something-else".into();
        }
        Ok(ResolvedModel {
            files: self
                .files
                .iter()
                .map(|(p, b)| ModelFile {
                    path: p.clone(),
                    size: b.len() as u64,
                    sha256: (self.fault != Fault::NoSha).then(|| sha(b)),
                    content_root: Some([9u8; 32]),
                })
                .collect(),
            provenance: Provenance {
                publisher: reference.publisher.clone(),
                manifest_id: "m-1".into(),
                version: reference.version.clone(),
                attestation: b"signed proof".to_vec(),
            },
            reference,
        })
    }

    async fn fetch(&self, m: &ResolvedModel, dest: &Path, progress: &(dyn Fn(u64, u64) + Send + Sync)) -> Result<()> {
        *self.fetches.lock().unwrap() += 1;
        let total = m.total_size();
        let mut done = 0;
        for (p, b) in &self.files {
            if self.fault == Fault::Missing {
                continue;
            }
            let mut b = b.clone();
            match self.fault {
                Fault::Bytes => *b.last_mut().unwrap() ^= 0xff,
                Fault::Size => b.push(0),
                _ => {}
            }
            std::fs::write(dest.join(p), &b)?;
            done += b.len() as u64;
            progress(done, total);
        }
        Ok(())
    }
}

fn r(s: &str) -> ModelRef {
    ModelRef::parse(s).unwrap()
}

#[test]
fn references_parse_and_print_back() {
    let m = r("example:alice/tiny-model@3");
    assert_eq!((m.scheme.as_str(), m.publisher.as_str(), m.name.as_str(), m.version.as_str()), ("example", "alice", "tiny-model", "3"));
    assert_eq!(m.to_string(), "example:alice/tiny-model@3");
    assert_eq!(r("  ex+1.a-b:p/n@latest ").to_string(), "ex+1.a-b:p/n@latest");
    for bad in [
        "alice/tiny@3",
        "example:alice/tiny",
        "example:tiny@3",
        "Example:a/b@1",
        "example:/b@1",
        "example:a/@1",
        "example:a/b@",
        "example:a b/c@1",
        "1x:a/b@1",
        "example:a/b/c@1",
    ] {
        assert!(ModelRef::parse(bad).is_err(), "{bad} parsed");
    }
}

#[test]
fn only_a_valid_scheme_counts_as_one() {
    assert_eq!(ModelRef::scheme_of("example:a/b@1"), Some("example"));
    for s in ["owner/name", "kokoro-82m", "/srv/models/x.gguf", "C:\\models\\x.gguf", "Qwen/Qwen3-8B-GGUF", "./x.gguf"] {
        assert_eq!(ModelRef::scheme_of(s), None, "{s}");
    }
}

#[test]
fn an_empty_registry_routes_nothing() {
    let reg = Registry::new();
    assert!(reg.is_empty());
    for s in ["example:a/b@1", "owner/name", "kokoro-82m", "/srv/models/x.gguf", "hf:owner/name@main"] {
        assert!(reg.route(s).is_none(), "{s}");
    }
    let empty = Registry::from_config(&[]).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn a_registered_scheme_routes_only_its_own_references() {
    let mut reg = Registry::new();
    reg.register(Arc::new(Fake::new(Fault::None))).unwrap();
    assert_eq!(reg.schemes(), ["example"]);
    for s in ["owner/name", "kokoro-82m", "/srv/models/x.gguf", "other:a/b@1", "C:\\m\\x.gguf"] {
        assert!(reg.route(s).is_none(), "{s}");
    }
    let (src, m) = reg.route("example:a/b@1").unwrap().unwrap();
    assert_eq!(src.scheme(), "example");
    assert_eq!(m, r("example:a/b@1"));
    assert!(reg.route("example:no-version").unwrap().is_err());
    assert!(reg.register(Arc::new(Fake::new(Fault::None))).unwrap_err().to_string().contains("two model sources"));
}

fn cfg(scheme: &str) -> SourceConfig {
    SourceConfig {
        scheme: scheme.into(),
        enabled: true,
        command: "/usr/bin/example-source".into(),
        args: vec![],
        env: BTreeMap::new(),
        timeout_secs: 60,
        fetch_idle_secs: 600,
    }
}

#[test]
fn source_entries_are_checked() {
    assert!(validate(&[cfg("example"), cfg("other")]).is_ok());
    let err = |c: &[SourceConfig]| validate(c).unwrap_err().to_string();
    assert!(err(&[cfg("hf")]).contains("reserved"));
    assert!(err(&[cfg("example"), cfg("example")]).contains("twice"));
    assert!(err(&[SourceConfig { command: " ".into(), ..cfg("example") }]).contains("no command"));
    assert!(err(&[SourceConfig { timeout_secs: 0, ..cfg("example") }]).contains("above 0"));
    assert!(validate(&[cfg("Bad")]).is_err());
    // Disabled entries are checked but not registered.
    let reg = Registry::from_config(&[SourceConfig { enabled: false, ..cfg("example") }, cfg("other")]).unwrap();
    assert_eq!(reg.schemes(), ["other"]);
}

#[test]
fn a_config_without_sources_is_unchanged() {
    let text = "[node]\nname = \"n\"\n";
    let c: NodeConfig = toml::from_str(text).unwrap();
    c.validate().unwrap();
    assert!(c.model.source.is_empty());
    assert!(!c.to_toml().unwrap().contains("source"), "an unset list is not written");
    assert!(Registry::from_config(&c.model.source).unwrap().is_empty());
}

#[test]
fn a_config_with_a_source_round_trips() {
    let text = "[node]\nname = \"n\"\n\n[[model.source]]\nscheme = \"example\"\ncommand = \"/opt/example/bin/source\"\nargs = [\"serve\"]\ntimeout_secs = 30\n";
    let c: NodeConfig = toml::from_str(text).unwrap();
    c.validate().unwrap();
    assert_eq!(
        c.model.source,
        [SourceConfig { args: vec!["serve".into()], timeout_secs: 30, command: "/opt/example/bin/source".into(), ..cfg("example") }]
    );
    let back: NodeConfig = toml::from_str(&c.to_toml().unwrap()).unwrap();
    assert_eq!(back.model.source, c.model.source);
    let bad: NodeConfig = toml::from_str("[[model.source]]\nscheme = \"hf\"\ncommand = \"x\"\n").unwrap();
    assert!(bad.validate().unwrap_err().to_string().contains("reserved"));
}

#[test]
fn wire_forms_are_hex_and_base64() {
    let f = ModelFile { path: "a.gguf".into(), size: 3, sha256: Some([0xab; 32]), content_root: None };
    let v = serde_json::to_value(&f).unwrap();
    assert_eq!(v["sha256"], "ab".repeat(32));
    assert!(v.get("content_root").is_none());
    assert_eq!(serde_json::from_value::<ModelFile>(v).unwrap(), f);
    let p = Provenance { publisher: "p".into(), manifest_id: "m".into(), version: "1".into(), attestation: vec![1, 2, 3] };
    let v = serde_json::to_value(&p).unwrap();
    assert_eq!(v["attestation"], "AQID");
    assert_eq!(serde_json::from_value::<Provenance>(v).unwrap(), p);
    assert!(serde_json::from_value::<ModelFile>(serde_json::json!({"path": "a", "size": 1, "sha256": "abcd"})).is_err());
}

#[tokio::test]
async fn answers_are_checked_against_the_question() {
    let fake = Fake::new(Fault::None);
    let want = r("example:alice/tiny@3");
    let mut got = fake.resolve(&want).await.unwrap();
    check_resolved(&want, &got).unwrap();
    let latest = r("example:alice/tiny@latest");
    check_resolved(&latest, &fake.resolve(&latest).await.unwrap()).unwrap();
    got.reference.version = "4".into();
    assert!(check_resolved(&want, &got).unwrap_err().to_string().contains("version 4"));
    let mut got = fake.resolve(&want).await.unwrap();
    got.provenance.version = "2".into();
    assert!(check_resolved(&want, &got).is_err());
    let mut got = fake.resolve(&want).await.unwrap();
    got.files[0].path = "../escape.gguf".into();
    assert!(check_resolved(&want, &got).is_err());
    let mut got = fake.resolve(&want).await.unwrap();
    got.files[0].path = "pytorch_model.bin".into();
    assert!(check_resolved(&want, &got).is_err(), "pickles are refused");
    let mut got = fake.resolve(&want).await.unwrap();
    got.files.push(got.files[0].clone());
    assert!(check_resolved(&want, &got).unwrap_err().to_string().contains("twice"));
    let mut got = fake.resolve(&want).await.unwrap();
    got.files.clear();
    assert!(check_resolved(&want, &got).is_err());
}

fn store() -> (tempfile::TempDir, ModelStore) {
    let d = tempfile::tempdir().unwrap();
    let s = ModelStore::new(d.path().join("models"));
    (d, s)
}

fn quiet(_: Stage, _: u64, _: u64) {}

#[tokio::test]
async fn a_pull_places_the_model_with_its_provenance() {
    let (d, store) = store();
    let fake = Fake::new(Fault::None);
    let seen = Mutex::new(Vec::new());
    let p = pull(&store, &fake, &r("example:alice/Tiny@3"), None, &|s, done, total| seen.lock().unwrap().push((s, done, total))).await.unwrap();
    assert!(!p.already);
    assert_eq!(p.id, "tiny");
    assert!(p.path.is_file(), "{}", p.path.display());
    assert_eq!(std::fs::read(&p.path).unwrap(), fake.files[0].1);
    let size = fake.files[0].1.len() as u64;
    let seen = seen.into_inner().unwrap();
    assert!(seen.contains(&(Stage::Fetching, size, size)) && seen.contains(&(Stage::Checking, size, size)), "{seen:?}");
    let listed = stored_models(&store).into_iter().find(|m| m.id == "tiny").expect("listed");
    let rec = source_of(listed.provenance.as_ref().unwrap()).expect("source record");
    assert_eq!(rec.reference, "example:alice/Tiny@3");
    assert_eq!(rec.publisher, "alice");
    assert_eq!(rec.manifest_id, "m-1");
    assert_eq!(rec.attestation_bytes().unwrap(), b"signed proof");
    assert_eq!(rec.content_roots["tiny-Q8_0.gguf"], hex::encode([9u8; 32]));
    assert!(rec.summary().starts_with("example:alice/Tiny@3 (publisher alice"));
    assert_eq!(listed.provenance.as_ref().unwrap().files[0].sha256, hex::encode(sha(&fake.files[0].1)));
    // Nothing is left beside the store.
    let left: Vec<_> = std::fs::read_dir(d.path()).unwrap().flatten().map(|e| e.file_name()).collect();
    assert_eq!(left, ["models"], "{left:?}");

    // The same reference again is already there, without a fetch.
    let again = pull(&store, &fake, &r("example:alice/Tiny@3"), None, &quiet).await.unwrap();
    assert!(again.already);
    assert_eq!(*fake.fetches.lock().unwrap(), 1);
    // Another version under the same id is refused.
    let err = pull(&store, &fake, &r("example:alice/Tiny@4"), None, &quiet).await.unwrap_err();
    assert!(err.to_string().contains("already has"), "{err:#}");
    // It may go under another id.
    let other = pull(&store, &fake, &r("example:alice/Tiny@4"), Some("tiny-v4"), &quiet).await.unwrap();
    assert_eq!(other.id, "tiny-v4");
}

#[tokio::test]
async fn a_file_without_a_sha256_is_hashed_by_ymir() {
    let (_d, store) = store();
    let fake = Fake::new(Fault::NoSha);
    let p = pull(&store, &fake, &r("example:alice/tiny@3"), None, &quiet).await.unwrap();
    assert_eq!(p.model.provenance.unwrap().files[0].sha256, hex::encode(sha(&fake.files[0].1)));
}

#[tokio::test]
async fn bad_fetches_place_nothing() {
    for (fault, want) in
        [(Fault::Bytes, "do not match"), (Fault::Size, "the source said"), (Fault::Missing, "did not write"), (Fault::OtherName, "answered with")]
    {
        let (d, store) = store();
        let err = pull(&store, &Fake::new(fault), &r("example:alice/tiny@3"), None, &quiet).await.unwrap_err();
        assert!(format!("{err:#}").contains(want), "{want}: {err:#}");
        assert!(stored_models(&store).is_empty());
        let left: Vec<_> = std::fs::read_dir(d.path()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert!(left.iter().all(|n| n == "models"), "{left:?}");
    }
}

#[tokio::test]
async fn a_gguf_version_with_other_files_places_only_the_gguf() {
    let (_d, store) = store();
    let mut fake = Fake::new(Fault::None);
    fake.files.push(("config.json".into(), br#"{"architectures":["LlamaForCausalLM"]}"#.to_vec()));
    fake.files.push(("README.md".into(), b"# tiny\n".to_vec()));
    let p = pull(&store, &fake, &r("example:alice/tiny@3"), None, &quiet).await.unwrap();
    assert!(p.path.is_file() && p.path.extension().is_some_and(|e| e == "gguf"), "{}", p.path.display());
    let files = &p.model.provenance.as_ref().unwrap().files;
    assert_eq!(files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["tiny-Q8_0.gguf"]);
    assert_eq!(placed_files(&p.resolved).len(), 1);
    let again = pull(&store, &fake, &r("example:alice/tiny@3"), None, &quiet).await.unwrap();
    assert!(again.already);
    assert_eq!(*fake.fetches.lock().unwrap(), 1);
}
