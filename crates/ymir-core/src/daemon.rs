//! One `ymird`: whichever of the three roles `node.toml` turns on, wired through the in-process
//! fast path, and over Weirdnet to the user's other devices once this one has an identity.

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use weirdnet_backends::{EngineKind, Supervisor, SupervisorOptions};
use weirdnet_semcache::{AnswerCache, ExactCache, NoCache};

use crate::control::{self, ControlHandler};
use crate::group::{self, RpcWorkers};
use crate::membership::{Membership, SyncNode};
use crate::{Coordinator, LocalModelNode, ModelNode, NodeConfig, Paths, host, remote};

/// This device on Weirdnet.
pub struct Network {
    pub membership: Arc<Membership>,
    pub node: Arc<SyncNode>,
    pub hints: remote::Hints,
    /// The synced training job board (P3b), for `ymirctl train run --job` on this box.
    pub jobs: Option<Arc<crate::train_board::BoardJobStore>>,
    /// This node's training bundles (datasets, checkpoints), served on `/ymir/blobs/1`, and the
    /// client that fetches others' into it.
    pub blobs: Option<(Arc<crate::train_job::LocalBlobs>, Arc<crate::blobs_net::BlobsClient>)>,
}

impl Network {
    /// Starts the Weirdnet node when this device has an identity and `[network]` allows it.
    pub async fn start(cfg: &NodeConfig, paths: &Paths) -> Result<Option<Self>> {
        if !cfg.network.enabled {
            return Ok(None);
        }
        let Some(m) = Membership::open(&paths.pool())? else { return Ok(None) };
        // A model node votes on the training job board's claims once its grant has the jobs.
        if cfg.roles.model {
            match m.enable_train_voter() {
                Ok(true) => tracing::info!("training jobs: voting on {}/ claims", crate::membership::TRAIN_TYPE),
                Ok(false) => tracing::debug!("training jobs: no {} grant, not voting", crate::membership::TRAIN_TYPE),
                Err(e) => tracing::warn!("training jobs: the lease voter: {e:#}"),
            }
        }
        let m = Arc::new(m);
        let ncfg = cfg.network.node_config(&cfg.name())?;
        let hints = cfg.network.hints()?;
        let (key, state) = (m.node_key().clone(), m.state());
        let node =
            tokio::task::spawn_blocking(move || weirdnet_sync::start_node(key, ncfg, state)).await?.map_err(|e| anyhow!("starting Weirdnet: {e}"))?;
        tracing::info!(peer = %node.peer_id(), user = %m.user_id(), devices = m.roster().active().count(), "Weirdnet: on");
        let node = Arc::new(node);
        let jobs = {
            let hints = hints.clone();
            let leases = weirdnet_sync::Leases::new(node.clone(), m.state())
                .with_addrs(move |p| hints.iter().find(|(h, _)| h.to_string() == p).map(|(_, a)| a.clone()).unwrap_or_default());
            match crate::train_board::BoardJobStore::open(&weirdnet_agent::jobs::SyncHandle::from_leases(leases), m.peer_id().to_string()) {
                Ok(b) => Some(Arc::new(b)),
                Err(e) => {
                    tracing::warn!("training jobs: the synced board: {e:#}");
                    None
                }
            }
        };
        let blobs = match crate::train_job::LocalBlobs::for_node(paths, cfg) {
            Ok(b) => {
                let b = Arc::new(b);
                Some((b.clone(), Arc::new(remote::blobs_client(&node, &m, &hints, b))))
            }
            Err(e) => {
                tracing::warn!("training files: {e:#}");
                None
            }
        };
        Ok(Some(Self { membership: m, node, hints, jobs, blobs }))
    }

    /// Sync passes against the user's other devices every `every` (roster changes, revocations).
    fn sync_loop(&self, every: std::time::Duration, mut stop: watch::Receiver<bool>) -> JoinHandle<()> {
        let (m, node, hints) = (self.membership.clone(), self.node.clone(), self.hints.clone());
        tokio::spawn(async move {
            loop {
                let (m, node, hints) = (m.clone(), node.clone(), hints.clone());
                let _ = tokio::task::spawn_blocking(move || {
                    m.tick(&node, &|c| hints.iter().find(|(p, _)| p.to_string() == c.peer_id).map(|(_, a)| a.clone()).unwrap_or_default())
                })
                .await;
                tokio::select! {
                    _ = tokio::time::sleep(every) => {}
                    _ = stop.wait_for(|s| *s) => return,
                }
            }
        })
    }
}

/// Who places models from this inference node, and where its plan goes: alone with no
/// Weirdnet; with the `ymir.scheduler` lease held, on a cert-only inference node (which also
/// votes on it), publishing the plan under `ymir.plan`; or, on one that holds the seed, while
/// no cert-only inference node exists to hold the lease (unfenced, unpublished).
fn placement_book(network: Option<&Network>, serving: &mut Vec<Box<dyn std::any::Any + Send + Sync>>) -> Box<dyn crate::placement::PlanBook> {
    use crate::placement::{Alone, Lead, PLAN_NAME, PlacementPlan, PlanBook, PublishedPlan};
    use weirdnet_sync::Term;

    struct Seed(Arc<crate::membership::Membership>);
    impl PlanBook for Seed {
        fn lead(&self) -> Lead {
            if self.0.scheduler_voters() == 0 { Lead::Alone } else { Lead::No }
        }
        fn still_holds(&self, _: Term) -> bool {
            false
        }
        fn current(&self) -> Option<PublishedPlan> {
            read_plan(&self.0)
        }
        fn publish(&self, _: Term, _: &PlacementPlan) -> anyhow::Result<PublishedPlan> {
            anyhow::bail!("a seed holder places without the lease and publishes no plan")
        }
    }

    struct Held {
        m: Arc<crate::membership::Membership>,
        elector: Arc<weirdnet_sync::Elector>,
    }
    impl PlanBook for Held {
        fn lead(&self) -> Lead {
            self.elector.handle().map_or(Lead::No, |h| Lead::Held(h.term()))
        }
        fn still_holds(&self, term: Term) -> bool {
            self.elector.handle().is_some_and(|h| h.term() == term && h.is_valid())
        }
        fn current(&self) -> Option<PublishedPlan> {
            read_plan(&self.m)
        }
        fn publish(&self, term: Term, plan: &PlacementPlan) -> anyhow::Result<PublishedPlan> {
            let h = self.elector.handle().filter(|h| h.term() == term).ok_or_else(|| anyhow::anyhow!("the lease at term {term} is gone"))?;
            let p = self.m.publish_plan(PLAN_NAME, &h, &serde_json::to_vec(plan)?)?;
            Ok(PublishedPlan { term: p.term, version: p.version, signer: p.signer, plan: plan.clone() })
        }
    }

    fn read_plan(m: &crate::membership::Membership) -> Option<PublishedPlan> {
        let p = m.current_plan(PLAN_NAME)?;
        Some(PublishedPlan { term: p.term, version: p.version, signer: p.signer, plan: serde_json::from_slice(&p.body).unwrap_or_default() })
    }

    let Some(net) = network else { return Box::new(Alone(true)) };
    let m = net.membership.clone();
    if !m.scheduler_candidate() {
        tracing::info!("placement: this node holds the seed, so it places only while no cert-only inference node holds the scheduler lease");
        return Box::new(Seed(m));
    }
    if let Err(e) = m.enable_scheduler_voter() {
        tracing::warn!("placement: the scheduler lease voter: {e:#}; not placing");
        return Box::new(Alone(false));
    }
    let Ok(name) = weirdnet_sync::LeaseName::new(crate::placement::SCHEDULER_LEASE) else { return Box::new(Alone(false)) };
    let hints = net.hints.clone();
    let leases = weirdnet_sync::Leases::new(net.node.clone(), m.state())
        .with_addrs(move |p| hints.iter().find(|(h, _)| h.to_string() == p).map(|(_, a)| a.clone()).unwrap_or_default());
    let elector = Arc::new(leases.elect(name, weirdnet_sync::LeaseConfig::for_role(crate::membership::ROLE_INFERENCE)));
    serving.push(Box::new(elector.clone()));
    Box::new(Held { m, elector })
}

pub struct Daemon {
    pub name: String,
    pub bridge_addr: Option<SocketAddr>,
    pub coordinator: Option<Arc<Coordinator>>,
    paths: Paths,
    supervisor: Option<Supervisor>,
    stop: watch::Sender<bool>,
    tasks: Vec<JoinHandle<()>>,
    socket_id: Option<(u64, u64)>,
    reaper: Option<JoinHandle<()>>,
    /// Weirdnet servers (inference, model node), kept until shutdown.
    serving: Vec<Box<dyn std::any::Any + Send + Sync>>,
    network: Option<Network>,
    /// Woken by a `shutdown` control request.
    exit: Arc<tokio::sync::Notify>,
    /// This node's part of split-model groups, stopped on shutdown.
    group_workers: Option<Arc<RpcWorkers>>,
    /// The model role, drained before an update's restart.
    model_node: Option<Arc<LocalModelNode>>,
    /// The app role's bridge, which finishes its requests when asked to stop.
    bridge_task: Option<JoinHandle<()>>,
    /// Self-update: settings, state, and the restart an update asks for.
    update: Arc<crate::autoupdate::UpdateControl>,
}

/// Lets go of a training run's reservation whose run is gone: the holder is a run's
/// (`ymir-train RUN`) and no live lock names it (the `ymirctl` that ran it died, so its lock went
/// stale). Locks taken by hand, and runs whose process is alive, are left alone.
async fn release_orphaned_run(paths: &Paths, node: &LocalModelNode) {
    let Some(holder) = node.reserved() else { return };
    if !holder.starts_with(crate::train::RUN_HOLDER) || crate::train::held(paths).is_some_and(|l| l.holder == holder) {
        return;
    }
    match node.release(&holder).await {
        Ok(()) => tracing::warn!(%holder, "training: the run holding this node is gone; released it, so models load again"),
        Err(e) => tracing::warn!(%holder, "training: releasing the reservation of a run that is gone: {e}"),
    }
}

/// (device, inode) of a file, to tell our socket from a successor's.
fn file_id(p: &std::path::Path) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::symlink_metadata(p).ok().map(|m| (m.dev(), m.ino()))
    }
    #[cfg(not(unix))]
    {
        std::fs::symlink_metadata(p).ok().map(|_| (0, 0))
    }
}

/// How [`Daemon::start_with`] runs: the version and binary its self-update reports and
/// compares, and whether a restart into an update is picked up by a service manager.
#[derive(Debug, Clone)]
pub struct DaemonOptions {
    pub version: semver::Version,
    pub exe: std::path::PathBuf,
    /// `None`: worked out from the environment ([`crate::autoupdate::UpdateControl::restart_blocker`]).
    pub managed: Option<bool>,
    /// Where the stored-voices node key comes from. `None`: the OS keychain, asked only when a voice is first used.
    /// Tests pass `voices::keys::MemoryKeys`; none touches a real keychain.
    pub voice_keys: Option<Arc<dyn crate::voices::keys::KeyProvider>>,
}

impl Default for DaemonOptions {
    fn default() -> Self {
        Self {
            version: semver::Version::parse(env!("CARGO_PKG_VERSION")).expect("the crate version is semver"),
            exe: std::env::current_exe().unwrap_or_default(),
            managed: None,
            voice_keys: None,
        }
    }
}

impl Daemon {
    /// Starts the enabled roles. Returns once the control socket and the bridge are listening;
    /// models load on first use or on `ymirctl load`.
    pub async fn start(cfg: NodeConfig, paths: Paths) -> Result<Self> {
        let config = paths.config();
        Self::start_at(cfg, paths, config).await
    }

    /// [`Daemon::start`] with `cfg` read from `config` (`ymird --config`): an upload saved into
    /// this node's config (`/ymir/uploads/1`) edits that file.
    pub async fn start_at(cfg: NodeConfig, paths: Paths, config: std::path::PathBuf) -> Result<Self> {
        Self::start_with(cfg, paths, config, DaemonOptions::default()).await
    }

    /// [`Daemon::start_at`] with `opts` (`ymird` passes the defaults; tests that play the
    /// service manager across an update pass the release's version and binary).
    pub async fn start_with(cfg: NodeConfig, paths: Paths, config: std::path::PathBuf, opts: DaemonOptions) -> Result<Self> {
        cfg.validate()?;
        paths.ensure_state().with_context(|| format!("creating {}", paths.state().display()))?;
        let name = cfg.name();
        let roles = cfg.roles;
        if !(roles.model || roles.inference || roles.app) {
            return Err(anyhow!("no roles are on in {}; set [roles] model, inference and/or app", paths.config().display()));
        }

        // Model role.
        let mut model_node = None;
        let mut supervisor = None;
        let mut group_workers: Option<Arc<RpcWorkers>> = None;
        let mut model_hw = None;
        let mut planner_task = None;
        if roles.model {
            let engines = cfg.engines(&paths);
            if engines.is_empty() {
                tracing::warn!(
                    "model role: no engine found (llama.cpp is `{}`, and this install ships no engine); loads will fail until llama-server is installed",
                    cfg.model.llamacpp
                );
            }
            for e in &engines {
                tracing::info!(engine = e.kind.name(), program = %e.program.display(), "model role: engine");
            }
            let mut launches = cfg.launches();
            launches.retain(|l| match preflight_vllm(&cfg, &engines, l) {
                Ok(()) => true,
                Err(e) => {
                    tracing::error!(model = %l.id, "{e}");
                    false
                }
            });
            crate::adapters::drop_wrong_base(&cfg, &mut launches);
            crate::adapters::keep_servable(&mut launches);
            let hw = weirdnet_model::hw::detect();
            // A GB10's vLLM wheels have no FlashAttention-2 code for sm_121: a transcriber needs
            // other attention backends (the operator's own flags win).
            for l in launches.iter_mut().filter(|l| l.engine == EngineKind::Vllm && l.wrap.is_none() && l.transcribe) {
                let add = crate::vllm::transcriber_args(&l.extra_args, &hw);
                if !add.is_empty() {
                    tracing::info!(model = %l.id, "GB10 (sm_121): vLLM transcriber gets {}", add.join(" "));
                    l.extra_args.extend(add);
                }
            }
            for problem in crate::vllm::frontend_problems(cfg.vllm_python_in_effect(), &launches, &cfg.models_dir()) {
                tracing::warn!("{problem}");
            }
            // Contexts: each model's full trained length, cut only where its KV cache would not fit.
            let budget = weirdnet_model::hw::budget(
                &hw,
                weirdnet_model::hw::parse_size(&cfg.model.memory_budget),
                cfg.model.reserve.as_deref().and_then(weirdnet_model::hw::parse_size),
            );
            let plans = crate::kvfit::plan_launches(&mut launches, &budget, &cfg.models_dir());
            crate::kvfit::log_plans(&plans);
            let explicit: std::collections::HashSet<String> = plans.iter().filter(|p| p.explicit).map(|p| p.id.clone()).collect();
            // vLLM reserves only what its model needs at the context planned above (weights, KV
            // for its context and sequences, runtime and CUDA graphs, a vision encoder), never
            // vLLM's share of the whole machine; a model that can't be sized is not served.
            let sizing = Arc::new(crate::vllm_reserve::VllmSizing::new(&launches, &cfg.vllm_overrides(), budget.pool_bytes, &cfg.models_dir()));
            launches.retain_mut(|l| {
                if !crate::vllm_reserve::sized_here(l) {
                    return true;
                }
                match sizing.apply(l) {
                    Ok(r) => {
                        tracing::info!(model = %l.id, "vLLM reserves {}", r.line());
                        true
                    }
                    Err(e) => {
                        tracing::error!(
                            model = %l.id,
                            "not served: its vLLM reservation can't be sized ({e:#}); `ymirctl models pull {}` saves its config.json and weight size, or set gpu_memory_utilization on it",
                            l.source
                        );
                        false
                    }
                }
            });
            model_hw = Some((hw.clone(), budget));
            // Split models (M7): the leader's llama-server is wrapped, and appears when a group is up.
            let key = group::load_or_create_key(&paths.state().join("split.key")).with_context(|| "creating the split-model key")?;
            launches.extend(cfg.split_launches(&key));
            let sup = Supervisor::new(engines, launches.clone(), SupervisorOptions { log_dir: Some(paths.logs()), ..Default::default() });
            supervisor = Some(sup.clone());
            // Limits measured at load (GGUF and projector headers) are kept next to the model files,
            // so a model not loaded since a restart still reports its image and audio figures
            // (video design, milestone 1/2). Reading them back touches the disk: off the runtime.
            {
                let (sup, store) = (sup.clone(), weirdnet_model::ModelStore::new(cfg.models_dir()));
                tokio::task::spawn_blocking(move || sup.set_limits_store(Some(store))).await.ok();
            }
            // A training run (or an operator) holds this node's GPU: start no model until it ends.
            if let Some(lock) = crate::train::held(&paths) {
                sup.reserve(&lock.holder).await.map_err(|e| anyhow!("reserving for {}: {e}", lock.holder))?;
                tracing::warn!(holder = %lock.holder, "this node's GPU is held (state/train/lock.json): no model loads until it is released");
            }
            // At load time, contexts follow what runs beside them (`ctxplan`).
            let probe = Arc::new(crate::ctxplan::SystemProbe::new(&hw, &budget));
            let gpu_pool = budget.pool_bytes;
            let planner = Arc::new(crate::ctxplan::Planner::new(sup.clone(), budget, probe, cfg.models_dir(), &explicit).with_sizing(sizing.clone()));
            planner_task = Some(planner.spawn_keeper());
            let node = Arc::new(LocalModelNode::new(&name, sup, &launches));
            node.set_planner(planner);
            node.set_sizing(sizing);
            node.set_revisions(cfg.revisions().into_iter().map(|(id, rev, _)| (id, rev)));
            for (id, origin, license) in cfg.origins() {
                node.set_origin(&id, origin, license);
            }
            let mut worker_cfg = cfg.worker_config(&paths, key);
            worker_cfg.gpu_pool = gpu_pool;
            let workers: Arc<RpcWorkers> = Arc::new(RpcWorkers::new(worker_cfg));
            node.set_group_workers(workers.clone());
            group_workers = Some(workers);
            model_node = Some(node);
        }

        // Inference role.
        let main_model = cfg.main_model().map(|m| m.id.clone());
        let coordinator = if roles.inference {
            let nodes: Vec<Arc<dyn ModelNode>> = model_node.iter().map(|n| n.clone() as Arc<dyn ModelNode>).collect();
            if nodes.is_empty() {
                tracing::info!("inference role without a local model role: it uses the model nodes among the user's devices");
            }
            let cache: Arc<dyn AnswerCache> =
                if cfg.inference.cache.mode == "off" { Arc::new(NoCache) } else { Arc::new(ExactCache::<weirdnet_semcache::MemoryStore>::new(256)) };
            let coord = Coordinator::with_options(nodes, main_model.clone(), cache, cfg.coordinator_options());
            coord.set_batch_cap(cfg.network.batch_per_device.unwrap_or_else(|| ((cfg.network.slots + cfg.network.queue) / 2).max(1)));
            Some(Arc::new(coord))
        } else {
            None
        };

        let (stop, stop_rx) = watch::channel(false);
        let mut tasks = Vec::new();
        tasks.extend(planner_task.take());
        if let (Some(c), false) = (&coordinator, cfg.inference.split.is_empty()) {
            tasks.push(c.spawn_group_watch(std::time::Duration::from_secs(5)));
        }
        let mut serving: Vec<Box<dyn std::any::Any + Send + Sync>> = Vec::new();
        let mut models_service = None;
        let mut bridge_task = None;

        // Weirdnet: the roles reach the user's other devices.
        let voice_keys: Arc<dyn crate::voices::keys::KeyProvider> =
            opts.voice_keys.clone().unwrap_or_else(|| Arc::new(crate::voices::keys::NativeKeyring::new()));
        // Before the inference role is served: infer/2 `Voice::Stored` resolves here (SV4).
        let voices = match (cfg.voices.store, roles.inference) {
            (crate::voices::StoreMode::Off, _) => Err("this node holds no stored voices ([voices] store = \"off\")".to_string()),
            (_, false) => Err("this node holds no stored voices: they live on inference nodes ([roles] inference = true)".to_string()),
            _ => Ok(Arc::new(crate::voices::store::VoiceStore::new(
                paths.voices(),
                cfg.voices.limits(),
                cfg.voices.audit_days,
                voice_keys.clone(),
                name.clone(),
            ))),
        };
        let network = Network::start(&cfg, &paths).await?;
        let ropts = remote::RemoteOptions::default();
        // Conversations: the inference and app roles keep them and sync them among themselves.
        let context = network.as_ref().filter(|_| roles.inference || roles.app).map(|n| {
            n.membership.set_context_sync(true);
            crate::context::ContextStore::new(n.membership.clone())
        });
        // Updates: this node's state, `ymirctl update now`, and `/ymir/update/1` for `update pool`.
        let update_ctl =
            crate::autoupdate::UpdateControl::new_for(paths.clone(), cfg.update.clone(), opts.version.clone(), opts.exe.clone(), opts.managed);
        let update_service = Arc::new(crate::update_net::UpdateService::new(name.clone(), update_ctl.clone()));
        if let Some(net) = &network {
            let svc = crate::update_net::UpdateService::new(name.clone(), update_ctl.clone());
            match remote::serve_update(&net.node, &net.membership, &cfg.update.pool_callers, svc) {
                Ok(server) => serving.push(Box::new(server)),
                Err(e) => tracing::warn!("serving updates on Weirdnet: {e}"),
            }
        }
        if let Some(net) = &network {
            tasks.push(net.sync_loop(std::time::Duration::from_secs(cfg.network.sync_secs.max(1)), stop_rx.clone()));
            if let Some((blobs, _)) = &net.blobs {
                match remote::serve_blobs(&net.node, &net.membership, blobs.clone()) {
                    Ok(server) => serving.push(Box::new(server)),
                    Err(e) => tracing::warn!("serving training files on Weirdnet: {e}"),
                }
            }
            if let Some(c) = &coordinator {
                let (server, feed) = remote::serve(
                    &net.node,
                    c.clone(),
                    &net.membership,
                    net.hints.clone(),
                    context.clone(),
                    host::admission(cfg.network.slots, cfg.network.queue),
                    voices.as_ref().ok().map(|_| voices.clone()),
                )
                .map_err(|e| anyhow!("serving the inference role on Weirdnet: {e}"))?;
                serving.push(Box::new(server));
                serving.push(Box::new(feed));
                if cfg.inference.remote_rollouts {
                    let svc = crate::rollouts_net::RolloutsService::new(paths.config(), c.clone());
                    let server = remote::serve_rollouts(&net.node, &net.membership, &cfg.inference.rollout_callers, svc)
                        .map_err(|e| anyhow!("serving rollouts on Weirdnet: {e}"))?;
                    serving.push(Box::new(server));
                }
                if cfg.inference.agent.enabled {
                    let auth = remote::roster_auth(&net.membership);
                    let t = crate::tasks::serve(&net.node, c.clone(), auth, &cfg.node.name, &cfg.inference.agent)
                        .await
                        .map_err(|e| anyhow!("serving agent tasks on Weirdnet: {e}"))?;
                    tasks.push(t);
                }
                // Pool mode for the semantic cache (M6): shared with the other inference nodes
                // that embed with the same model.
                if let Some(sem) = c.semantic().filter(|s| s.opts.pool) {
                    match crate::semcache_net::start(sem, &net.node, &net.membership, &net.hints, ropts.find_wait) {
                        Ok(p) => {
                            serving.push(Box::new(p));
                            tracing::info!(embedding = %sem.opts.embedding_model, "semantic cache: shared with the pool's inference nodes");
                        }
                        Err(e) => tracing::warn!("semantic cache: pool mode off, staying local: {e}"),
                    }
                }
                let d = remote::discover_model_nodes(
                    c.clone(),
                    net.node.clone(),
                    net.membership.clone(),
                    net.hints.clone(),
                    ropts.clone(),
                    std::time::Duration::from_secs(10),
                );
                tasks.push(d);
                tracing::info!("inference role: serving the user's devices on Weirdnet");
            }
            if roles.model
                && let Some(sup) = &supervisor
            {
                let (hw, budget) = model_hw.clone().unwrap_or_else(|| {
                    let hw = weirdnet_model::hw::detect();
                    let budget = weirdnet_model::hw::budget(
                        &hw,
                        weirdnet_model::hw::parse_size(&cfg.model.memory_budget),
                        cfg.model.reserve.as_deref().and_then(weirdnet_model::hw::parse_size),
                    );
                    (hw, budget)
                });
                let accelerated = hw.gpus.iter().any(|g| g.accel != weirdnet_model::hw::Accel::Cpu);
                let (server, service) = remote::serve_model(
                    &net.node,
                    sup.clone(),
                    &net.membership,
                    4,
                    32,
                    Some((hw, budget)),
                    coordinator.is_some(),
                    group_workers.clone().map(|w| w as Arc<dyn weirdnet_backends::node::GroupWorkers>),
                    &cfg.model.callers,
                    Some(&paths.model_fence()),
                )
                .map_err(|e| anyhow!("serving the model role on Weirdnet: {e}"))?;
                if cfg.model.callers.is_empty() {
                    tracing::warn!("model role: any linked device may use this node, apps included; set [model] callers to the inference nodes");
                }
                if let Some(n) = &model_node {
                    n.attach_host(service.host().clone());
                }
                for (id, rev, quant) in cfg.revisions() {
                    service.set_model_info(&id, Some(rev), quant);
                }
                for (id, origin, license) in cfg.origins() {
                    service.set_model_origin(&id, origin, license);
                }
                let node_service = service.clone();
                // A group part here whose process stopped by itself is cleaned up and leaves the
                // record at once, so the inference node takes the other members down too.
                if let Some(w) = &group_workers {
                    let svc = service.clone();
                    tasks.push(w.spawn_watch(
                        std::time::Duration::from_secs(2),
                        Arc::new(move |g: &str| {
                            svc.group_lost(g);
                        }),
                    ));
                }
                serving.push(Box::new(server));
                serving.push(Box::new(service));
                if cfg.model.remote_manage {
                    // The owner's devices manage this node's model files (models/1); a pulled model is
                    // added to the supervisor in memory. An upload is also recorded and, unless the
                    // uploader says `--no-persist`, saved in node.toml (/ymir/uploads/1).
                    let store = crate::models::store(cfg.models_dir(), &paths.state());
                    let policy =
                        weirdnet_backends::models::WritePolicy::default().with_keep_free(cfg.model.keep_free()).with_uploads(cfg.model.upload);
                    let (server, svc) = remote::serve_models(
                        net,
                        sup.clone(),
                        store,
                        budget,
                        cfg.model.upload_engine(),
                        policy,
                        remote::PlacedInfo { record: node_service.clone(), local: model_node.clone() },
                    )
                    .map_err(|e| anyhow!("serving model management on Weirdnet: {e}"))?;
                    serving.push(Box::new(server));
                    let uploads = crate::upload_net::UploadsService::new(config.clone(), cfg.models_dir(), svc.clone(), node_service, accelerated);
                    let server =
                        remote::serve_uploads(&net.node, &net.membership, uploads).map_err(|e| anyhow!("serving uploads on Weirdnet: {e}"))?;
                    serving.push(Box::new(server));
                    let server = remote::serve_train_status(
                        &net.node,
                        &net.membership,
                        paths.clone(),
                        cfg.clone(),
                        net.jobs.clone().map(|j| j as Arc<dyn crate::train_job::JobStore>),
                    )
                    .map_err(|e| anyhow!("serving training status on Weirdnet: {e}"))?;
                    serving.push(Box::new(server));
                    models_service = Some(svc);
                }
                if cfg.train.remote {
                    // The owner's devices start runs here (`ymirctl train run --node`); node.toml is
                    // never touched from here.
                    let server = remote::serve_train(&net.node, &net.membership, paths.clone(), cfg.clone())
                        .map_err(|e| anyhow!("serving training runs on Weirdnet: {e}"))?;
                    serving.push(Box::new(server));
                    if cfg.train.callers.is_empty() {
                        tracing::warn!("training: any linked device may start a run on this node; set [train] callers to narrow it");
                    }
                    tracing::info!("training: taking runs from the user's devices on Weirdnet ({})", crate::train_net::TRAIN_PROTOCOL);
                }
                tracing::info!(
                    "model role: serving the user's inference nodes on Weirdnet{}",
                    if coordinator.is_some() { " (alongside the inference role)" } else { "" }
                );
            }
        }

        // Idle unload.
        let reaper = supervisor.as_ref().map(|sup| sup.spawn_reaper(std::time::Duration::from_secs(2)));

        // Keep the stand-in warm, unless it is a vLLM model here: vLLM engines start only on a
        // request for them (they hold their reservation while up), never with the daemon.
        let standin_is_vllm = cfg.standin().is_some_and(|id| cfg.model.local.iter().any(|m| m.id == id && m.backend.as_deref() == Some("vllm")));
        if standin_is_vllm && cfg.inference.standin_warm {
            tracing::info!("stand-in {} is a vLLM model: it starts on its first request, not with ymird", cfg.standin().unwrap_or_default());
        }
        if let (Some(c), Some(standin), true, false) = (&coordinator, cfg.standin(), cfg.inference.standin_warm, standin_is_vllm) {
            let c = c.clone();
            tasks.push(tokio::spawn(async move {
                match c.load(&standin, None, false).await {
                    Ok(on) => tracing::info!(model = %standin, node = %on, "stand-in warm"),
                    Err(e) => tracing::warn!(model = %standin, "stand-in not warm: {e}"),
                }
            }));
        }

        // Placement and replication (M6): one inference node at a time keeps the listed models
        // loaded on their number of model nodes (see `placement`).
        if let (Some(c), false, true) = (&coordinator, cfg.inference.placement.is_empty(), cfg.inference.scheduler_eligible) {
            let book = placement_book(network.as_ref(), &mut serving);
            tasks.push(c.spawn_placement(cfg.inference.placement.clone(), book));
        }

        let mut alerter = None;
        // Alerts: engine events and health probes, on the inference role (which aggregates
        // health), or on a lone model node for its own engines.
        if (roles.inference || roles.model) && cfg.inference.alerts.enabled {
            match cfg.inference.alerts.alerter(&name) {
                Ok(a) => {
                    let a = Arc::new(a.with_product("ymir"));
                    alerter = Some(a.clone());
                    let mut disks = cfg.inference.alerts.disks.clone();
                    if disks.is_empty() {
                        disks.push(paths.home.clone());
                        if roles.model {
                            disks.push(cfg.models_dir());
                        }
                    }
                    let every = std::time::Duration::from_secs(cfg.inference.alerts.probe_secs.max(5));
                    tasks.push(tokio::spawn(weirdnet_alerts::engine::monitor(a, supervisor.clone(), disks, every, stop_rx.clone())));
                }
                Err(e) => tracing::error!("alerts are off: {e}"),
            }
        }

        // App role: the loopback bridge over the in-process pool.
        let mut bridge_addr = None;
        let mut app_pool = None;
        if roles.app {
            let pool = match (&coordinator, &network) {
                (Some(c), _) => host::local_pool_with_voices(
                    c.clone(),
                    &name,
                    host::admission(cfg.network.slots, cfg.network.queue),
                    context.clone(),
                    voices.as_ref().ok().map(|_| voices.clone()),
                ),
                (None, Some(net)) => remote::connect_pool(net.node.clone(), &net.membership, &net.hints, &ropts),
                (None, None) => {
                    return Err(anyhow!(
                        "the app role needs an inference node: turn on the inference role here, or link this device to the user's devices (`ymirctl pool link`)"
                    ));
                }
            };
            let pool = Arc::new(pool);
            app_pool = Some(pool.clone());
            let token = crate::token::load_or_create(&paths)?;
            let bridge = bind_bridge(&cfg.app.bridge, token).await?;
            let addr = bridge.local_addr()?;
            bridge_addr = Some(addr);
            let mut rx = stop_rx.clone();
            // Kept apart from `tasks`: an update's drain waits for it to finish its requests.
            bridge_task = Some(tokio::spawn(async move {
                let shutdown = async move {
                    let _ = rx.wait_for(|s| *s).await;
                };
                if let Err(e) = bridge.serve(pool, shutdown).await {
                    tracing::error!("bridge: {e}");
                }
            }));
            tracing::info!("app role: bridge on http://{addr}/v1");
        }

        // Control socket.
        let listener = control::bind(&paths.socket()).await?;
        let socket_id = file_id(&paths.socket());
        let exit = Arc::new(tokio::sync::Notify::new());
        // Stored voices replicate to the owner's other inference nodes (SV3), and `ymirctl voice --node` reaches
        // them over `/ymir/voices/1`.
        let voice_net = network.as_ref().map(|net| {
            if let Ok(store) = &voices {
                // SV4: the owner's devices that hold no voices speak with them here, through this node's inference
                // role in process (the bridge's own pool when it has one).
                let speech = coordinator.as_ref().map(|c| {
                    app_pool.clone().unwrap_or_else(|| {
                        Arc::new(host::local_pool_with_voices(
                            c.clone(),
                            &name,
                            host::admission(cfg.network.slots, cfg.network.queue),
                            context.clone(),
                            voices.as_ref().ok().map(|_| voices.clone()),
                        ))
                    })
                });
                let svc = crate::voices_net::VoicesService::new(voices.clone(), remote::roster_auth(&net.membership)).with_speech(speech);
                match crate::voices_net::VoicesServer::start(&net.node, Arc::new(svc)) {
                    Ok(server) => serving.push(Box::new(server)),
                    Err(e) => tracing::warn!("serving stored voices on Weirdnet: {e}"),
                }
                if cfg.voices.sync {
                    use crate::voices::replica::{Probe, Replicator, SyncRecords};
                    net.membership.set_voices_sync(true);
                    let wake = Arc::new(tokio::sync::Notify::new());
                    let w = wake.clone();
                    store.on_change(Arc::new(move || w.notify_one()));
                    let rep = Arc::new(Replicator::new(store.clone(), Arc::new(SyncRecords::new(net.membership.clone()))));
                    let m = net.membership.clone();
                    let probe: Arc<dyn Fn() -> Probe + Send + Sync> =
                        Arc::new(move || Probe { enabled: m.holds_voices(), replicas: m.voice_peers() });
                    tasks.push(tokio::spawn(rep.run(wake, std::time::Duration::from_secs(cfg.network.sync_secs.max(1)), probe, stop_rx.clone())));
                }
            }
            Arc::new(remote::voice_net(&net.node, &net.membership, &net.hints))
        });
        // Training jobs: claims measure what this node has free; a job driver that went silent (a
        // `ymirctl train run --job` that was killed) loses its claim, and a run's reservation
        // whose lock is gone (its process died) is let go, so the models load again.
        if let Some(jobs) = network.as_ref().and_then(|n| n.jobs.clone()) {
            if let Some(node) = model_node.clone() {
                let work = cfg.train.work_dir(&paths);
                jobs.set_capacity(Arc::new(move || crate::train_needs::Capacity {
                    gpu_mem_mb: node.gpu_free_after_unload().map(|b| b >> 20),
                    disk_mb: crate::train_needs::disk_free_mb(&work),
                }));
            }
            let mut stop = stop_rx.clone();
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
                        _ = stop.wait_for(|s| *s) => return,
                    }
                    jobs.sweep();
                }
            }));
        }
        if let Some(node) = model_node.clone() {
            let (paths, mut stop) = (paths.clone(), stop_rx.clone());
            tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                        _ = stop.wait_for(|s| *s) => return,
                    }
                    release_orphaned_run(&paths, node.as_ref()).await;
                }
            }));
        }
        // `[train] auto_resume`: carry on stalled jobs here, in-process (training plan P3b).
        if cfg.train.auto_resume {
            let net = network.as_ref();
            match (model_node.is_some(), net.and_then(|n| n.jobs.clone()), net.and_then(|n| n.blobs.clone())) {
                (true, Some(board), Some((blobs, fetch))) => {
                    let ctx = crate::train_job::Ctx {
                        store: board.clone(),
                        blobs,
                        me: net.map(|n| n.membership.peer_id().to_string()).unwrap_or_default(),
                        fetch: Some(fetch),
                    };
                    tasks.push(tokio::spawn(crate::train_runner::run(paths.clone(), cfg.clone(), board, ctx, stop_rx.clone())));
                }
                _ => tracing::warn!(
                    "[train] auto_resume needs the model role and the synced job board (Weirdnet on, a device identity); not carrying on jobs"
                ),
            }
        }
        let handler = Arc::new(ControlHandler {
            voice_net,
            node: name.clone(),
            roles: roles.names().into_iter().map(str::to_string).collect(),
            bridge_port: bridge_addr.map(|a| a.port()),
            main_model,
            coordinator: coordinator.clone(),
            model_node: model_node.clone(),
            alerter,
            network: network.as_ref().map(|n| (n.membership.clone(), n.node.clone())),
            models: network.as_ref().map(|n| Arc::new(remote::models_hub(&n.node, &n.membership, &n.hints, &ropts, &name, models_service))),
            train: network.as_ref().map(|n| Arc::new(remote::train_hub(&n.node, &n.membership, &n.hints, &ropts, &name))),
            jobs: network.as_ref().and_then(|n| n.jobs.clone().map(|j| (j, n.membership.peer_id().to_string()))),
            blobs: network.as_ref().and_then(|n| n.blobs.as_ref().map(|(_, c)| c.clone())),
            context,
            pool: app_pool,
            exit: exit.clone(),
            update: update_service,
            group_workers: group_workers.clone(),
            voices,
        });
        tasks.push(tokio::spawn(control::serve(listener, handler, stop_rx)));
        tracing::info!(node = %name, roles = ?roles.names(), "ymird started");
        Ok(Self {
            name,
            bridge_addr,
            coordinator,
            paths,
            supervisor,
            stop,
            tasks,
            socket_id,
            reaper,
            serving,
            network,
            exit,
            group_workers,
            model_node,
            bridge_task,
            update: update_ctl,
        })
    }

    /// Resolves when a `shutdown` control request arrives (`ymirctl service stop` on a Windows
    /// scheduled task). The caller then runs [`Daemon::shutdown`].
    pub async fn exit_requested(&self) {
        self.exit.notified().await;
    }

    /// This node's self-update ([`crate::autoupdate::UpdateControl`]): `ymird` runs its schedule
    /// and waits on its restart.
    pub fn update_control(&self) -> Arc<crate::autoupdate::UpdateControl> {
        self.update.clone()
    }

    /// Other model nodes of the pool that are draining (restarting into an update, or drained
    /// by an operator), as this node's inference role sees them.
    pub fn others_draining(&self) -> Vec<String> {
        let me = self.model_node.as_ref().map(|n| n.name().to_string()).unwrap_or_else(|| self.name.clone());
        self.coordinator
            .as_ref()
            .map(|c| c.nodes().into_iter().filter(|n| n.name() != me && n.draining()).map(|n| n.name().to_string()).collect())
            .unwrap_or_default()
    }

    /// Before an update's restart: with `wait_for_pool` (the background update), first wait while
    /// another model node of the pool is draining (at most `max_wait`), so nodes don't all go
    /// down together; then stop taking new requests (the model role drains, which the pool sees,
    /// and the bridge stops accepting) and let the ones under way finish, at most `grace`. The
    /// leases this node holds are let go in [`Daemon::shutdown`], which comes next.
    pub async fn drain_for_update(&mut self, grace: std::time::Duration, wait_for_pool: bool, max_wait: std::time::Duration) {
        use std::time::Instant;
        if wait_for_pool {
            let until = Instant::now() + max_wait;
            loop {
                let busy = self.others_draining();
                if busy.is_empty() {
                    break;
                }
                if Instant::now() >= until {
                    tracing::warn!(nodes = ?busy, "update: still draining after {}s; restarting anyway", max_wait.as_secs());
                    break;
                }
                tracing::info!(nodes = ?busy, "update: waiting for other nodes to finish their restart first");
                tokio::time::sleep(std::time::Duration::from_secs(15)).await;
            }
        }
        let deadline = Instant::now() + grace;
        tracing::info!("update: draining (at most {}s) before the restart", grace.as_secs());
        if let Some(n) = &self.model_node {
            match tokio::time::timeout(grace, n.drain(true)).await {
                Ok(Ok(())) => tracing::info!("update: the model role is drained"),
                Ok(Err(e)) => tracing::warn!("update: draining the model role: {e}"),
                Err(_) => tracing::warn!("update: requests still running after {}s; restarting anyway", grace.as_secs()),
            }
        }
        let _ = self.stop.send(true);
        if let Some(t) = &self.bridge_task {
            while !t.is_finished() && Instant::now() < deadline {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }
    }

    /// Stops the bridge and control socket, then every engine.
    pub async fn shutdown(self) {
        let _ = self.stop.send(true);
        if let Some(r) = &self.reaper {
            r.abort();
        }
        for t in self.tasks.into_iter().chain(self.bridge_task) {
            t.abort();
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), t).await;
        }
        drop(self.serving);
        if let Some(net) = self.network {
            drop(net.membership);
            // Requests still running hold the node (through the model nodes they route to), so
            // ask it to stop whether or not this is the last holder: connections close now, and
            // an asker whose answer was under way sees the node go and resumes elsewhere.
            net.node.halt();
            if let Ok(node) = Arc::try_unwrap(net.node) {
                let _ = tokio::task::spawn_blocking(move || node.stop()).await;
            }
        }
        // Group processes (rpc-server, Ray, the leader's vLLM) with their whole process groups.
        if let Some(w) = &self.group_workers {
            w.down_all().await;
        }
        if let Some(s) = &self.supervisor {
            s.shutdown().await;
        }
        // Only our own socket: a new ymird may already have replaced it while engines stopped.
        if self.socket_id.is_some() && file_id(&self.paths.socket()) == self.socket_id {
            let _ = std::fs::remove_file(self.paths.socket());
        }
        tracing::info!("ymird stopped");
    }
}

/// Drops an Inkling vLLM launch that this node's vLLM cannot load, with a clear error. Wrapped
/// servers and container images are left alone (the operator picked them).
fn preflight_vllm(cfg: &NodeConfig, engines: &[weirdnet_backends::EngineConfig], l: &weirdnet_backends::ModelLaunch) -> Result<()> {
    if l.engine != EngineKind::Vllm || l.wrap.is_some() {
        return Ok(());
    }
    let inkling = crate::vllm::is_inkling(&l.source) || l.extra_args.iter().any(|a| a == "inkling");
    if !inkling {
        return Ok(());
    }
    if crate::config::vllm_via_image(&cfg.model) {
        return Ok(());
    }
    let Some(eng) = engines.iter().find(|e| e.kind == EngineKind::Vllm) else {
        anyhow::bail!("{}", crate::vllm::inkling_unsupported_message(None));
    };
    crate::vllm::ensure_inkling(&eng.program, false)
}

/// The app role's loopback OpenAI bridge (`weirdnet-openai`), bound but not serving: `[app.bridge]`
/// `port` on 127.0.0.1 and `max_request_bytes` (the crate's 32 MiB when unset), which bounds every
/// body, `/v1/audio/speech` (a `data:` reference clip included) and `/v1/audio/transcriptions`
/// uploads too. Its routes are the crate's: `/v1/models`, chat, completions, embeddings,
/// `/v1/audio/speech` and `/v1/audio/transcriptions` (0.2.5), all over the pool it serves.
pub async fn bind_bridge(section: &crate::config::BridgeSection, token: String) -> Result<weirdnet_openai::Bridge> {
    let bridge = weirdnet_openai::Bridge::bind(weirdnet_openai::BridgeOptions::new(section.port, token))
        .await
        .with_context(|| format!("binding the bridge on 127.0.0.1:{}", section.port))?;
    Ok(match section.max_request_bytes {
        Some(n) => bridge.with_max_request_bytes(usize::try_from(n).unwrap_or(usize::MAX)),
        None => bridge,
    })
}
