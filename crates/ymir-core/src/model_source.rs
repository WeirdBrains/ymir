//! Model sources (docs/design/model-sources.md): a model named `scheme:publisher/name@version`
//! comes from the source registered for its scheme. The source resolves the name to its files and
//! a provenance record, which the source itself verifies, then fetches the files into a staging
//! directory. Ymir checks each file's name and size, hashes any file the source gave no SHA-256
//! for, and places the files in the model store with [`ModelStore::import_files`], which checks
//! every SHA-256 before anything moves. The provenance goes into the entry's `provenance.json`
//! ([`ORIGIN_SOURCE`], with a [`SourceRecord`] under [`PROVENANCE_KEY`]).
//!
//! The one kind of source Ymir ships is [`external::ExternalSource`]: a program named in
//! `node.toml` (`[[model.source]]`) that speaks a small JSON-lines protocol on stdin and stdout.
//! With no source registered nothing here runs: Hub repos, catalog ids and local files go the
//! way they always have ([`Registry::route`] answers `None` for them).
//!
//! The shapes ([`ModelRef`], [`ModelFile`], [`Provenance`], [`ResolvedModel`], [`ModelSource`])
//! follow the model-source trait planned for `weirdnet-model`, so moving to it is a rename.

pub mod external;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use weirdnet_model::artifact::ArtifactFile;
use weirdnet_model::{Imported, ModelLayout, ModelStore, StoredModel};

/// [`weirdnet_model::Provenance::origin`] of a model placed from a model source.
pub const ORIGIN_SOURCE: &str = "source";
/// The key of the [`SourceRecord`] in the provenance record's extra fields.
pub const PROVENANCE_KEY: &str = "source";
/// The most files one model may have.
pub const MAX_FILES: usize = 4096;
/// The largest attestation kept (the source's own proof, opaque to Ymir).
pub const MAX_ATTESTATION: usize = 16 << 20;
/// Bytes left free after a pull, as for a Hub pull.
pub const PULL_SPARE: u64 = 256 << 20;
/// Schemes a source can't take: they already mean something to Ymir, the Hub or Weirdnet.
pub const RESERVED_SCHEMES: &[&str] = &["hf", "http", "https", "file", "local", "weirdnet", "weirdnet-ymir"];

/// A model's name at a source: `scheme:publisher/name@version`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelRef {
    pub scheme: String,
    pub publisher: String,
    pub name: String,
    pub version: String,
}

impl ModelRef {
    /// Parses `scheme:publisher/name@version`. Every part is required.
    pub fn parse(s: &str) -> Result<ModelRef> {
        let s = s.trim();
        let bad = |why: &str| anyhow!("{s:?} is not a model reference ({why}; expected scheme:publisher/name@version)");
        let (scheme, rest) = s.split_once(':').ok_or_else(|| bad("no scheme"))?;
        check_scheme(scheme).map_err(|e| bad(&e.to_string()))?;
        let (path, version) = rest.rsplit_once('@').ok_or_else(|| bad("no @version"))?;
        let (publisher, name) = path.split_once('/').ok_or_else(|| bad("no publisher/name"))?;
        for (what, v) in [("publisher", publisher), ("name", name), ("version", version)] {
            check_part(what, v).map_err(|e| bad(&e.to_string()))?;
        }
        Ok(ModelRef { scheme: scheme.into(), publisher: publisher.into(), name: name.into(), version: version.into() })
    }

    /// The scheme `s` starts with, when it has one that a source could take.
    pub fn scheme_of(s: &str) -> Option<&str> {
        let (scheme, _) = s.trim().split_once(':')?;
        check_scheme(scheme).ok().map(|_| scheme)
    }
}

impl fmt::Display for ModelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}/{}@{}", self.scheme, self.publisher, self.name, self.version)
    }
}

/// A scheme: a lower-case letter, then up to 31 lower-case letters, digits, `+`, `-` or `.`.
pub fn check_scheme(s: &str) -> Result<()> {
    let mut chars = s.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_lowercase());
    if !first_ok || s.len() > 32 || !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '+' | '-' | '.')) {
        bail!("scheme {s:?}: a lower-case letter, then lower-case letters, digits, '+', '-' or '.' (32 at most)");
    }
    Ok(())
}

fn check_part(what: &str, v: &str) -> Result<()> {
    if v.is_empty() || v.len() > 256 {
        bail!("the {what} must be 1 to 256 characters");
    }
    if v.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '/' | '@' | '\\')) {
        bail!("the {what} {v:?} has a space, a control character, '/', '@' or '\\'");
    }
    Ok(())
}

/// One file of a resolved model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    /// `/`-separated, relative to the model (checked with [`weirdnet_model::artifact::check_name`]).
    pub path: String,
    pub size: u64,
    /// Lower-case hex on the wire. Ymir hashes the file itself when this is missing.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "hex32")]
    pub sha256: Option<[u8; 32]>,
    /// The source's own content address (opaque to Ymir; recorded, not checked).
    #[serde(default, skip_serializing_if = "Option::is_none", with = "hex32")]
    pub content_root: Option<[u8; 32]>,
}

/// Where a model came from, as its source vouches. Ymir records it and never interprets
/// `attestation`; the source checked it in [`ModelSource::resolve`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub publisher: String,
    pub manifest_id: String,
    pub version: String,
    /// Base64 on the wire.
    #[serde(default, with = "b64")]
    pub attestation: Vec<u8>,
}

/// What [`ModelSource::resolve`] found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedModel {
    pub reference: ModelRef,
    pub files: Vec<ModelFile>,
    pub provenance: Provenance,
}

impl ResolvedModel {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// A place models come from, picked by the scheme of their reference.
#[async_trait]
pub trait ModelSource: Send + Sync {
    /// The scheme it answers for, such as `example`.
    fn scheme(&self) -> &str;
    /// Finds the model's files and checks its provenance.
    async fn resolve(&self, r: &ModelRef) -> Result<ResolvedModel>;
    /// Writes every file of `m` under `dest` (an empty directory) at its `path`, calling
    /// `progress(done, total)` in bytes as it goes.
    async fn fetch(&self, m: &ResolvedModel, dest: &Path, progress: &(dyn Fn(u64, u64) + Send + Sync)) -> Result<()>;
}

/// The registered sources, one per scheme. Empty unless `node.toml` names some.
#[derive(Clone, Default)]
pub struct Registry {
    sources: BTreeMap<String, Arc<dyn ModelSource>>,
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry").field("schemes", &self.schemes()).finish()
    }
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    /// The enabled `[[model.source]]` entries, each as an [`external::ExternalSource`].
    pub fn from_config(cfgs: &[SourceConfig]) -> Result<Self> {
        validate(cfgs)?;
        let mut r = Registry::new();
        for c in cfgs.iter().filter(|c| c.enabled) {
            r.register(Arc::new(external::ExternalSource::new(c.clone())))?;
        }
        Ok(r)
    }

    /// Adds a source. Its scheme must be valid, not reserved and not taken.
    pub fn register(&mut self, source: Arc<dyn ModelSource>) -> Result<()> {
        let scheme = source.scheme().to_string();
        check_scheme(&scheme)?;
        if RESERVED_SCHEMES.contains(&scheme.as_str()) {
            bail!("scheme {scheme:?} is reserved");
        }
        if self.sources.contains_key(&scheme) {
            bail!("two model sources for scheme {scheme:?}");
        }
        self.sources.insert(scheme, source);
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    pub fn schemes(&self) -> Vec<&str> {
        self.sources.keys().map(String::as_str).collect()
    }

    pub fn get(&self, scheme: &str) -> Option<Arc<dyn ModelSource>> {
        self.sources.get(scheme).cloned()
    }

    /// The source for `spec` and its parsed reference, when `spec` starts with a registered
    /// scheme. `None` for everything else (a Hub repo, a catalog id, a path, an unregistered
    /// scheme), which then goes the usual way. A registered scheme with a malformed rest is an
    /// error rather than a fall-through.
    pub fn route(&self, spec: &str) -> Option<Result<(Arc<dyn ModelSource>, ModelRef)>> {
        if self.sources.is_empty() {
            return None;
        }
        let source = self.get(ModelRef::scheme_of(spec)?)?;
        Some(ModelRef::parse(spec).map(|r| (source, r)))
    }
}

/// One `[[model.source]]` entry in `node.toml`: a program that serves a scheme.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceConfig {
    pub scheme: String,
    #[serde(default = "yes", skip_serializing_if = "is_yes")]
    pub enabled: bool,
    /// The program (a path, or a name on `PATH`). It runs as the user `ymirctl` runs as.
    pub command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// More environment variables for it (plain values: put no secrets here).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Seconds to wait for the handshake and for a resolve (default 60).
    #[serde(default = "timeout_secs", skip_serializing_if = "is_timeout_secs")]
    pub timeout_secs: u64,
    /// Seconds a fetch may go without a progress line before it is stopped (default 600).
    #[serde(default = "idle_secs", skip_serializing_if = "is_idle_secs")]
    pub fetch_idle_secs: u64,
}

fn yes() -> bool {
    true
}

fn is_yes(b: &bool) -> bool {
    *b
}

fn timeout_secs() -> u64 {
    60
}

fn is_timeout_secs(v: &u64) -> bool {
    *v == timeout_secs()
}

fn idle_secs() -> u64 {
    600
}

fn is_idle_secs(v: &u64) -> bool {
    *v == idle_secs()
}

/// Checks the `[[model.source]]` entries: valid, unreserved and distinct schemes, a command,
/// and timeouts above zero.
pub fn validate(cfgs: &[SourceConfig]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for c in cfgs {
        let at = || format!("[[model.source]] {:?}", c.scheme);
        check_scheme(&c.scheme).with_context(at)?;
        if RESERVED_SCHEMES.contains(&c.scheme.as_str()) {
            bail!("{}: the scheme is reserved", at());
        }
        if !seen.insert(c.scheme.as_str()) {
            bail!("{}: listed twice", at());
        }
        if c.command.trim().is_empty() {
            bail!("{}: no command", at());
        }
        if c.timeout_secs == 0 || c.fetch_idle_secs == 0 {
            bail!("{}: timeout_secs and fetch_idle_secs must be above 0", at());
        }
    }
    Ok(())
}

/// Checks a source's answer against what was asked: the same scheme and name, the same version
/// unless `latest` was asked for, a provenance for that version, and a non-empty list of distinct,
/// plain file names Ymir would accept.
pub fn check_resolved(want: &ModelRef, got: &ResolvedModel) -> Result<()> {
    let r = &got.reference;
    if r.scheme != want.scheme || r.name != want.name {
        bail!("asked for {want}, the source answered with {r}");
    }
    if want.version != "latest" && r.version != want.version {
        bail!("asked for {want}, the source answered with version {}", r.version);
    }
    check_part("version", &r.version)?;
    check_part("publisher", &r.publisher)?;
    if got.provenance.version != r.version {
        bail!("{r}: the provenance is for version {}", got.provenance.version);
    }
    if got.provenance.publisher.is_empty() {
        bail!("{r}: the provenance names no publisher");
    }
    if got.provenance.attestation.len() > MAX_ATTESTATION {
        bail!("{r}: the attestation is over {} MiB", MAX_ATTESTATION >> 20);
    }
    if got.files.is_empty() || got.files.len() > MAX_FILES {
        bail!("{r}: {} files (1 to {MAX_FILES} expected)", got.files.len());
    }
    let mut names = BTreeSet::new();
    for f in &got.files {
        weirdnet_model::artifact::check_name(&f.path).map_err(|e| anyhow!("{r}: {e}"))?;
        if !names.insert(f.path.to_ascii_lowercase()) {
            bail!("{r}: {} is listed twice", f.path);
        }
    }
    Ok(())
}

/// What Ymir keeps about a model from a source, in its `provenance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
    pub scheme: String,
    /// The reference as the source resolved it.
    pub reference: String,
    /// The reference as it was asked for.
    pub requested: String,
    pub publisher: String,
    pub manifest_id: String,
    pub version: String,
    /// The source's proof, base64 (opaque to Ymir).
    #[serde(default)]
    pub attestation: String,
    /// SHA-256 of the attestation bytes (hex), to compare records without decoding them.
    #[serde(default)]
    pub attestation_sha256: String,
    /// The source's content addresses by file path, where it gave them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub content_roots: BTreeMap<String, String>,
    /// Unix time in milliseconds.
    #[serde(default)]
    pub fetched_ms: u64,
}

impl SourceRecord {
    pub fn new(requested: &ModelRef, m: &ResolvedModel) -> Self {
        let p = &m.provenance;
        SourceRecord {
            scheme: m.reference.scheme.clone(),
            reference: m.reference.to_string(),
            requested: requested.to_string(),
            publisher: p.publisher.clone(),
            manifest_id: p.manifest_id.clone(),
            version: p.version.clone(),
            attestation: base64::engine::general_purpose::STANDARD.encode(&p.attestation),
            attestation_sha256: hex::encode(Sha256::digest(&p.attestation)),
            content_roots: m.files.iter().filter_map(|f| f.content_root.map(|r| (f.path.clone(), hex::encode(r)))).collect(),
            fetched_ms: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0),
        }
    }

    /// One line for listings: the reference, then who vouches for it.
    pub fn summary(&self) -> String {
        format!("{} (publisher {}, manifest {}, version {})", self.reference, self.publisher, self.manifest_id, self.version)
    }

    /// The attestation's bytes.
    pub fn attestation_bytes(&self) -> Option<Vec<u8>> {
        base64::engine::general_purpose::STANDARD.decode(&self.attestation).ok()
    }
}

/// The source record in a provenance record, when the model came from a model source.
pub fn source_of(p: &weirdnet_model::Provenance) -> Option<SourceRecord> {
    if p.origin != ORIGIN_SOURCE {
        return None;
    }
    serde_json::from_value(p.extra.get(PROVENANCE_KEY)?.clone()).ok()
}

/// The provenance record Ymir writes for a model from a source (the store fills in the id,
/// kind, files and revision when it places them).
pub fn provenance_for(requested: &ModelRef, m: &ResolvedModel) -> weirdnet_model::Provenance {
    let rec = SourceRecord::new(requested, m);
    let mut p = weirdnet_model::Provenance::new(ORIGIN_SOURCE);
    p.uploaded_ms = Some(rec.fetched_ms);
    p.extra.insert(PROVENANCE_KEY.into(), serde_json::to_value(&rec).unwrap_or_default());
    p
}

/// The store id a reference gets by default: its name in lower case.
pub fn default_id(r: &ModelRef) -> String {
    r.name.to_ascii_lowercase()
}

/// Where a pull is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The source is writing the files (bytes so far, total).
    Fetching,
    /// Ymir is hashing files the source gave no SHA-256 for, then checking every file.
    Checking,
}

/// What [`pull`] did.
#[derive(Debug, Clone)]
pub struct Pulled {
    pub id: String,
    pub resolved: ResolvedModel,
    pub record: SourceRecord,
    /// The entry as the store lists it.
    pub model: StoredModel,
    /// The file (GGUF) or directory (safetensors, MLX) a `[[model.local]]` entry points at.
    pub path: PathBuf,
    /// The store already held exactly these files from this reference; nothing was fetched.
    pub already: bool,
}

/// The models in `store` (GGUF files and safetensors or MLX directories).
pub fn stored_models(store: &ModelStore) -> Vec<StoredModel> {
    let mut all = store.list();
    all.extend(store.dir_models());
    all
}

/// The file or directory a `[[model.local]]` entry for `m` points at.
pub fn entry_path(store: &ModelStore, m: &StoredModel) -> PathBuf {
    match m.layout {
        ModelLayout::Gguf => store.dir().join(m.files.first().map(String::as_str).unwrap_or_default()),
        layout => store.model_dir(layout, &m.id).unwrap_or_else(|_| store.dir().join(&m.id)),
    }
}

/// Resolves `want` at `source`, fetches it into a staging directory beside the store, checks it
/// and places it in `store` as `id` (default: [`default_id`]) with its provenance. The same
/// reference with the same files again is "already there"; anything else under a taken id is
/// refused. The staging directory is removed whatever happens.
pub async fn pull(
    store: &ModelStore,
    source: &dyn ModelSource,
    want: &ModelRef,
    id: Option<&str>,
    progress: &(dyn Fn(Stage, u64, u64) + Send + Sync),
) -> Result<Pulled> {
    if source.scheme() != want.scheme {
        bail!("{want}: the {} source does not serve this scheme", source.scheme());
    }
    let resolved = source.resolve(want).await.with_context(|| format!("resolving {want}"))?;
    check_resolved(want, &resolved)?;
    let id = id.map(str::to_string).unwrap_or_else(|| default_id(&resolved.reference));
    let record = SourceRecord::new(want, &resolved);
    if let Some(m) = stored_models(store).into_iter().find(|m| m.id == id) {
        if same_model(&m, &resolved) {
            let path = entry_path(store, &m);
            return Ok(Pulled { id, record: m.provenance.as_ref().and_then(source_of).unwrap_or(record), resolved, model: m, path, already: true });
        }
        bail!("the models directory already has {id:?}; choose another id");
    }
    let total = resolved.total_size();
    // The same floor as a Hub pull: the files and 256 MiB.
    if let Ok(disk) = store.disk_space()
        && disk.free < total.saturating_add(PULL_SPARE)
    {
        bail!("not enough free space for {want}: {} bytes free, {total} needed and {PULL_SPARE} spare", disk.free);
    }
    std::fs::create_dir_all(store.dir()).with_context(|| format!("creating {}", store.dir().display()))?;
    let staging = crate::upload::staging_dir(store.dir())?;
    let result = place(store, source, want, &resolved, &id, &staging, progress).await;
    let _ = std::fs::remove_dir_all(&staging);
    if let Some(parent) = staging.parent() {
        let _ = std::fs::remove_dir(parent);
    }
    let model = result?;
    let path = entry_path(store, &model);
    Ok(Pulled { id, resolved, record, model, path, already: false })
}

/// The files of m the store places: only the .gguf files when there are any (the store takes
/// GGUF files alone), otherwise all of them.
pub fn placed_files(m: &ResolvedModel) -> Vec<&ModelFile> {
    let is_gguf = |f: &&ModelFile| f.path.to_ascii_lowercase().ends_with(".gguf");
    if m.files.iter().any(|f| is_gguf(&f)) { m.files.iter().filter(is_gguf).collect() } else { m.files.iter().collect() }
}

/// Whether a stored model holds exactly the files of `m`, from the same reference.
fn same_model(stored: &StoredModel, m: &ResolvedModel) -> bool {
    let Some(p) = &stored.provenance else { return false };
    let Some(rec) = source_of(p) else { return false };
    let placed = placed_files(m);
    if rec.reference != m.reference.to_string() || p.files.len() != placed.len() {
        return false;
    }
    placed.iter().all(|f| {
        p.files.iter().any(|g| g.path == f.path && g.size == f.size && f.sha256.is_none_or(|s| g.sha256.eq_ignore_ascii_case(&hex::encode(s))))
    })
}

async fn place(
    store: &ModelStore,
    source: &dyn ModelSource,
    want: &ModelRef,
    m: &ResolvedModel,
    id: &str,
    staging: &Path,
    progress: &(dyn Fn(Stage, u64, u64) + Send + Sync),
) -> Result<StoredModel> {
    let total = m.total_size();
    progress(Stage::Fetching, 0, total);
    source.fetch(m, staging, &|done, all| progress(Stage::Fetching, done, all)).await.with_context(|| format!("fetching {want}"))?;
    let mut files = check_fetched(staging, m, progress).await?;
    // The store takes GGUF files alone, so a GGUF version places only its .gguf files; the
    // rest (config.json, README.md, ...) are checked like the others and then left out.
    let placed: Vec<&str> = placed_files(m).iter().map(|f| f.path.as_str()).collect();
    files.retain(|f| placed.contains(&f.path.as_str()));
    let provenance = provenance_for(want, m);
    let (store2, staging2, id2) = (store.clone(), staging.to_path_buf(), id.to_string());
    let imported = tokio::task::spawn_blocking(move || store2.import_files(&staging2, &files, &provenance, &id2, false, &mut |_| true))
        .await
        .map_err(|e| anyhow!("placing {id}: {e}"))?
        .map_err(|e| anyhow!("{want}: the fetched files do not match what the source resolved, or can't be placed: {e}"))?;
    match imported {
        Imported::Model(model) => Ok(model),
        Imported::Adapter(a) => {
            let _ = store.remove_adapter(&a);
            bail!("{want} is a LoRA adapter, not a model; model sources place models only")
        }
        Imported::Projector(p) => {
            let _ = store.remove_projector(&p);
            bail!("{want} is a vision projector, not a model; model sources place models only")
        }
        other => bail!("{want}: the store placed it as {:?}, not a model", other.id()),
    }
}

/// The fetched files as the store's list: every file present under `staging`, a regular file of
/// the size the source said, with the source's SHA-256 or (when it gave none) Ymir's own.
async fn check_fetched(staging: &Path, m: &ResolvedModel, progress: &(dyn Fn(Stage, u64, u64) + Send + Sync)) -> Result<Vec<ArtifactFile>> {
    let total = m.total_size();
    let mut done = 0u64;
    let mut out = Vec::with_capacity(m.files.len());
    for f in &m.files {
        let path = f.path.split('/').fold(staging.to_path_buf(), |p, part| p.join(part));
        let meta = std::fs::symlink_metadata(&path).map_err(|_| anyhow!("{}: the source did not write {}", m.reference, f.path))?;
        if !meta.file_type().is_file() {
            bail!("{}: {} is not a regular file", m.reference, f.path);
        }
        if meta.len() != f.size {
            bail!("{}: {} is {} bytes, the source said {}", m.reference, f.path, meta.len(), f.size);
        }
        let sha = match f.sha256 {
            Some(s) => hex::encode(s),
            None => {
                let p = path.clone();
                tokio::task::spawn_blocking(move || crate::upload::sha256_file(&p)).await.map_err(|e| anyhow!("hashing: {e}"))??.0
            }
        };
        done += f.size;
        progress(Stage::Checking, done, total);
        out.push(ArtifactFile { path: f.path.clone(), size: f.size, sha256: sha });
    }
    Ok(out)
}

/// Lower-case hex for `Option<[u8; 32]>`.
mod hex32 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<[u8; 32]>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            Some(b) => s.serialize_str(&hex::encode(b)),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<[u8; 32]>, D::Error> {
        let Some(s) = Option::<String>::deserialize(d)? else { return Ok(None) };
        let v = hex::decode(s.trim()).map_err(serde::de::Error::custom)?;
        let b: [u8; 32] = v.try_into().map_err(|_| serde::de::Error::custom("expected 32 bytes (64 hex characters)"))?;
        Ok(Some(b))
    }
}

/// Standard base64 for byte strings.
mod b64 {
    use base64::Engine as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&base64::engine::general_purpose::STANDARD.encode(v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let s = String::deserialize(d)?;
        base64::engine::general_purpose::STANDARD.decode(s.trim()).map_err(serde::de::Error::custom)
    }
}
