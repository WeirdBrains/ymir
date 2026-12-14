//! `ymirctl models pull scheme:publisher/name@version`: a model from a source named in
//! `node.toml` (`[[model.source]]`), resolved, fetched, checked and placed by
//! `ymir_core::model_source` (docs/design/model-sources.md). Only references whose scheme has a
//! source get here ([`route`]); Hub repos, catalog ids and anything else never do.

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use weirdnet_model::{ModelLayout, ModelStore};
use ymir_core::model_source::{self, ModelRef, ModelSource, Registry, Stage};
use ymir_core::{NodeConfig, Paths};

use super::{PullArgs, gib, local, plan};

/// The source and reference for `spec` when `spec` names a model at a source this node has.
/// `None` (the usual pull) when it has none, or `spec` is not such a reference.
pub fn route(paths: &Paths, spec: &str) -> Result<Option<(Arc<dyn ModelSource>, ModelRef)>> {
    if ModelRef::scheme_of(spec).is_none() {
        return Ok(None);
    }
    let Ok(cfg) = NodeConfig::load(&paths.config()) else { return Ok(None) };
    route_in(&cfg, spec)
}

/// [`route`] against a loaded config.
pub fn route_in(cfg: &NodeConfig, spec: &str) -> Result<Option<(Arc<dyn ModelSource>, ModelRef)>> {
    if cfg.model.source.is_empty() {
        return Ok(None);
    }
    Registry::from_config(&cfg.model.source)?.route(spec).transpose()
}

/// The models directory a pull without `--dir` uses (as for a Hub pull).
fn store_for(paths: &Paths, cfg: Option<&NodeConfig>, a: &PullArgs) -> ModelStore {
    let dir = a.dir.dir.clone().or_else(|| cfg.map(NodeConfig::models_dir)).unwrap_or_else(|| ModelStore::from_env().dir().to_path_buf());
    ymir_core::models::store(dir, &paths.state())
}

/// Flags of a Hub pull that mean nothing for a model from a source.
fn check_flags(a: &PullArgs, want: &ModelRef) -> Result<()> {
    let bad = [
        (a.node.node.is_some(), "--node (a model from a source is pulled on the machine that has the source: run it there without --node)"),
        (a.quant.is_some(), "--quant"),
        (a.file.is_some(), "--file"),
        (a.accept_license.is_some(), "--accept-license"),
        (a.adapter_for.is_some(), "--adapter-for"),
        (a.serve || a.load, "--serve and --load (add the printed entry, or use --register, and restart ymird)"),
        (a.force, "--force"),
    ];
    if let Some((_, flag)) = bad.iter().find(|(on, _)| *on) {
        bail!("{want} comes from the {} model source; {flag} does not apply", want.scheme);
    }
    Ok(())
}

pub async fn pull(paths: &Paths, out: &mut dyn Write, a: &PullArgs, source: Arc<dyn ModelSource>, want: ModelRef) -> Result<()> {
    check_flags(a, &want)?;
    let cfg = NodeConfig::load(&paths.config()).ok();
    let store = store_for(paths, cfg.as_ref(), a);
    if a.dry_run {
        let m = source.resolve(&want).await?;
        model_source::check_resolved(&want, &m)?;
        writeln!(out, "{}: {} file(s), {} to fetch from the {} source", m.reference, m.files.len(), gib(m.total_size()), want.scheme)?;
        writeln!(out, "Publisher {}, manifest {}, version {}", m.provenance.publisher, m.provenance.manifest_id, m.provenance.version)?;
        for f in &m.files {
            writeln!(out, "  {}  {}", gib(f.size), f.path)?;
        }
        return Ok(writeln!(out, "Dry run: nothing was fetched.")?);
    }
    let tty = std::io::stderr().is_terminal();
    let last = Mutex::new((None::<Stage>, u64::MAX));
    let label = want.to_string();
    let progress = |stage: Stage, done: u64, total: u64| {
        let pct = (done * 100).checked_div(total).unwrap_or(100);
        let step = if tty { 1 } else { 25 };
        let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
        if l.0 == Some(stage) && l.1 / step == pct / step {
            return;
        }
        *l = (Some(stage), pct);
        let what = match stage {
            Stage::Fetching => "fetching",
            Stage::Checking => "checking",
        };
        let line = format!("{label}: {what} {pct}% ({} of {})", gib(done), gib(total));
        if tty {
            eprint!("\r{line}   ");
        } else {
            eprintln!("{line}");
        }
    };
    let pulled = model_source::pull(&store, source.as_ref(), &want, a.id.as_deref(), &progress).await;
    if tty {
        eprintln!();
    }
    let p = pulled?;
    let how = if p.already { "already here, verified when it was placed" } else { "fetched, sizes and SHA-256 verified" };
    writeln!(out, "{}: {how}: {} file(s), {}, as {:?} in {}", p.record.reference, p.model.files.len(), gib(p.model.size), p.id, p.path.display())?;
    writeln!(out, "Source: {}", p.record.summary())?;
    let backend = match p.model.layout {
        ModelLayout::Safetensors => "vllm",
        ModelLayout::Mlx => "mlx",
        _ => "llamacpp",
    };
    let role = a.role.clone().unwrap_or_else(|| {
        if want.name.to_ascii_lowercase().contains("embed") {
            "embedding".into()
        } else if cfg.as_ref().is_some_and(|c| c.main_model().is_some()) {
            "chat".into()
        } else {
            "main".into()
        }
    });
    let cap = plan::capacity(&weirdnet_model::hw::detect());
    let entry = plan::local_model(&p.id, backend, &role, &p.path.to_string_lossy(), a.context, cap.accelerated);
    let stanza = plan::stanza(&entry);
    writeln!(out, "\nnode.toml entry:\n{stanza}")?;
    if a.register {
        let config = paths.config();
        local::register(&config, &p.id, &stanza)?;
        writeln!(out, "Added {:?} to {} (the old file is {}.bak). Restart ymird to load it.", p.id, config.display(), config.display())?;
    } else {
        writeln!(out, "node.toml was not changed. Add the entry above and restart ymird, or pull again with --register.")?;
    }
    Ok(())
}

/// The source line `models list` shows for a stored model, if it came from a source.
pub fn shown(m: &weirdnet_model::StoredModel) -> Option<String> {
    m.provenance.as_ref().and_then(model_source::source_of).map(|r| r.reference)
}

#[cfg(test)]
mod tests {
    use super::super::{DirArgs, NodeArgs};
    use super::*;

    fn args(repo: &str) -> PullArgs {
        PullArgs {
            repo: repo.into(),
            accept_license: None,
            quant: None,
            file: None,
            context: None,
            id: None,
            role: None,
            register: false,
            dry_run: false,
            force: false,
            serve: false,
            load: false,
            adapter_for: None,
            dir: DirArgs { dir: None },
            node: NodeArgs::default(),
        }
    }

    const SPECS: &[&str] =
        &["acme/Tiny-GGUF", "kokoro-82m", "/srv/models/tiny.gguf", "C:\\models\\tiny.gguf", "example:alice/tiny@1", "hf:acme/tiny@main"];

    #[test]
    fn without_a_source_every_pull_takes_the_usual_path() {
        let d = tempfile::tempdir().unwrap();
        let paths = Paths::new(d.path());
        // No node.toml at all.
        for s in SPECS {
            assert!(route(&paths, s).unwrap().is_none(), "{s}");
        }
        // A node.toml with no [[model.source]].
        std::fs::write(paths.config(), "[node]\nname = \"n\"\n").unwrap();
        for s in SPECS {
            assert!(route(&paths, s).unwrap().is_none(), "{s}");
        }
    }

    #[test]
    fn a_source_takes_only_its_own_scheme() {
        let d = tempfile::tempdir().unwrap();
        let paths = Paths::new(d.path());
        std::fs::write(paths.config(), "[node]\nname = \"n\"\n\n[[model.source]]\nscheme = \"example\"\ncommand = \"example-source\"\n").unwrap();
        for s in SPECS.iter().filter(|s| !s.starts_with("example:")) {
            assert!(route(&paths, s).unwrap().is_none(), "{s}");
        }
        let (source, want) = route(&paths, "example:alice/tiny@1").unwrap().expect("routed");
        assert_eq!(source.scheme(), "example");
        assert_eq!(want.to_string(), "example:alice/tiny@1");
        assert!(route(&paths, "example:alice-tiny").is_err(), "a malformed reference for a registered scheme is an error");
    }

    #[test]
    fn hub_only_flags_are_refused() {
        let want = ModelRef::parse("example:alice/tiny@1").unwrap();
        assert!(check_flags(&args("example:alice/tiny@1"), &want).is_ok());
        let err = |a: PullArgs| check_flags(&a, &want).unwrap_err().to_string();
        assert!(err(PullArgs { quant: Some("Q4_K_M".into()), ..args("x") }).contains("--quant"));
        assert!(err(PullArgs { node: NodeArgs { node: Some("auto".into()) }, ..args("x") }).contains("--node"));
        assert!(err(PullArgs { serve: true, ..args("x") }).contains("--serve"));
    }
}
