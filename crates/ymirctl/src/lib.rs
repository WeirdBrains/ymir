//! `ymirctl`: an app node for `chat`, and the admin front end. The logic lives here so tests can
//! drive it in process.

use std::io::{BufRead, Write};
use std::path::PathBuf;

pub mod bench;
pub mod engines;
pub mod eval;
pub mod mcp;
pub mod mcp_servers;
pub mod models;
pub mod pool;
pub mod server_cli;
pub mod speak;
pub mod train;
pub mod transcribe;
pub mod update_cli;
pub mod update_fetch;
pub mod voice;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use weirdnet_model::hw::human_gib;
use ymir_core::client::BridgeClient;
use ymir_core::config::Roles;
use ymir_core::control::{self, ControlRequest, ModelState, StatusReport};
use ymir_core::service::{self, Scope, ServiceSpec, Target};
use ymir_core::setup::{self, SetupOptions};
use ymir_core::{NodeConfig, Paths};

/// An exit status other than 0 or 1, for scripts (`update check`: 10 when an update is
/// available). `main` exits with it and prints nothing more.
#[derive(Debug)]
pub struct Exit(pub i32);

impl std::fmt::Display for Exit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "exit status {}", self.0)
    }
}

impl std::error::Error for Exit {}

#[derive(Parser, Debug)]
#[command(name = "ymirctl", version, about = "Ymir: a private cloud of LLM models on your own machines")]
pub struct Cli {
    /// Config and state directory (default ~/.config/ymir).
    #[arg(long, global = true, env = "YMIR_HOME")]
    pub home: Option<PathBuf>,
    #[command(subcommand)]
    pub cmd: Cmd,
}

#[derive(Subcommand, Debug)]
pub enum UpdateCmd {
    /// Pin the org root the updates must chain to (hex fingerprint and the first signed root file).
    Trust {
        #[arg(long)]
        pin: String,
        #[arg(long)]
        root: PathBuf,
    },
    /// Verify a bundle directory and stage it for the next start.
    Stage { bundle: PathBuf },
    /// Download a bundle and stage it. SOURCE is the bundle directory's https:// URL (or a
    /// directory). With --announcement, a signed announcement file (as relays carry them) is
    /// checked against the pinned root first, and the source must serve the manifest it names;
    /// without SOURCE its first https:// source is used.
    Fetch {
        source: Option<String>,
        #[arg(long)]
        announcement: Option<PathBuf>,
    },
    /// Hear update announcements from a Weirdnet relay that carries them (`/weirdnet/updates/1`),
    /// check each against the pinned root, and with --fetch download and stage a new one from its
    /// https:// source. Runs until stopped, or with --once until the first announcement.
    Watch {
        /// The relay's address with its peer id (`/dns4/relay.example/tcp/4001/p2p/ID`).
        #[arg(long)]
        relay: String,
        #[arg(long)]
        fetch: bool,
        #[arg(long)]
        once: bool,
        /// With --once: how long to wait for an announcement.
        #[arg(long, default_value_t = 30)]
        wait_secs: u64,
    },
    /// Publisher side: sign a bundle directory (a plain file set with `ymird` at the top) with a
    /// release key, writing `manifest.env` and the org root as `roots/1.env`. The key file holds
    /// the seed as 64 hex characters and is never printed. The result is checked as a node
    /// would check it before anything is written.
    SignBundle {
        dir: PathBuf,
        /// The release key file.
        #[arg(long)]
        key: PathBuf,
        /// The signed org root file.
        #[arg(long)]
        root: PathBuf,
        /// The root fingerprint the root file must have.
        #[arg(long)]
        pin: Option<String>,
        /// The release version (default: this ymirctl's).
        #[arg(long)]
        version: Option<String>,
        /// The update's seq (default: from the version, MAJOR*10^6 + MINOR*10^3 + PATCH).
        #[arg(long)]
        seq: Option<u64>,
        #[arg(long, default_value = "linux")]
        os: String,
        #[arg(long)]
        arch: String,
        #[arg(long, default_value = "")]
        notes: String,
        /// How many days the manifest can be staged for.
        #[arg(long, default_value_t = 90)]
        valid_days: u64,
    },
    /// Compare the running version with the newest the `[update]` source offers (signed bundles
    /// from the feed, or the TAUR package). Stages and installs nothing. Exit status: 0 up to
    /// date, 10 an update is available, 1 the check failed.
    Check {
        #[arg(long)]
        json: bool,
        /// Check every node of the pool instead (the same as `update pool --check`).
        #[arg(long)]
        pool: bool,
    },
    /// Update now: stage the newer bundle (or have the TAUR helper install the newer package),
    /// then have the running ymird drain and restart into it on trial (it rolls back if the new
    /// version doesn't serve). No jitter and no `[update] window`.
    Now {
        /// Take the update but don't restart; it runs at the next start.
        #[arg(long)]
        no_restart: bool,
    },
    /// Update every node of the pool over Weirdnet at once, each with its own trial and rollback,
    /// and show each node's progress and result. Needs this device linked to the pool (and
    /// allowed by each node's `[update] pool_callers`). Exit status 2 when a node failed, rolled
    /// back or could not be reached.
    Pool {
        /// Pin this org root (hex fingerprint) on nodes that have none (with --root). A node
        /// pinned to a different root refuses; a pinned root is never replaced.
        #[arg(long, requires = "root")]
        pin: Option<String>,
        /// The first signed root file for --pin.
        #[arg(long, requires = "pin")]
        root: Option<PathBuf>,
        /// Check every node and show what would happen; changes nothing.
        #[arg(long)]
        dry_run: bool,
        /// Only check every node (exit status 10 when any has an update).
        #[arg(long)]
        check: bool,
        /// How long a node may take to come back healthy on the new version.
        #[arg(long, default_value = "20m")]
        timeout: String,
    },
    /// What is pinned, the update source and restart settings, the good release, a trial under
    /// way, and releases marked bad.
    Status,
    /// Arch Linux, as root: set up the helper the `taur` source upgrades `ymir-bin` or
    /// `ymir-cuda-bin` through (a system path unit and a one-shot service that install only
    /// release packages signed by the WeirdBrains package key). Then set `[update] source =
    /// "taur"` in node.toml.
    SetupTaur {
        /// The account that runs ymird (default: $SUDO_USER).
        #[arg(long)]
        user: Option<String>,
        /// The TAUR server.
        #[arg(long, default_value = ymir_core::taur::DEFAULT_SERVER)]
        server: String,
        #[arg(long)]
        dry_run: bool,
        /// Remove the helper instead.
        #[arg(long)]
        remove: bool,
    },
    /// The TAUR helper itself (root, started by `ymir-taur-upgrade.service`).
    #[command(hide = true)]
    TaurApply,
    /// Choose what to start (the good release, a candidate on trial, or a rollback) and print its path;
    /// with `--exec`, run it with the arguments after `--`. Use this as the service's ExecStart.
    Boot {
        #[arg(long)]
        exec: bool,
        /// The daemon to run when no release is installed (default `ymird` on PATH).
        #[arg(long, default_value = "ymird")]
        installed: PathBuf,
        #[arg(last = true)]
        args: Vec<String>,
    },
}

#[derive(Subcommand, Debug)]
pub enum Cmd {
    /// Show what hardware this machine has and the model memory budget.
    Hw {
        #[arg(long)]
        json: bool,
    },
    /// Detect the hardware, pick a backend and models that fit, and write node.toml.
    Setup(SetupArgs),
    /// Engines Ymir manages: `engines install vllm` puts vLLM and Ray in a venv ymird finds on its
    /// own; `status`, `upgrade`, `uninstall`.
    Engines {
        #[command(subcommand)]
        cmd: engines::EnginesCmd,
    },
    /// Self-update: pin the org root, stage a signed bundle, start with rollback.
    Update {
        #[command(subcommand)]
        cmd: UpdateCmd,
    },
    /// Show the running node: roles, models and their state.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// List the pool's models (the merged catalog), or search, download and remove model files on this node.
    Models {
        #[command(subcommand)]
        cmd: Option<models::ModelsCmd>,
    },
    /// Load a model on a model node.
    Load {
        model: String,
        #[arg(long)]
        node: Option<String>,
    },
    /// Unload a model everywhere it is loaded.
    Unload { model: String },
    /// Move a loaded model to another model node: it loads there (the node needs its own copy;
    /// `ymirctl models pull`), new requests go there, and it unloads from the old node once
    /// what it has finishes (at most --grace seconds).
    Move {
        model: String,
        /// The node to move it to (see `ymirctl nodes`).
        #[arg(long)]
        to: String,
        /// The node to move it from (default: where it is loaded).
        #[arg(long)]
        from: Option<String>,
        #[arg(long, default_value_t = 60)]
        grace: u64,
    },
    /// The model nodes the pool routes to.
    Nodes,
    /// Stop sending a model node new requests; it finishes what it has. `--resume` undoes it.
    Drain {
        /// The node's name (see `ymirctl nodes`).
        node: String,
        #[arg(long)]
        resume: bool,
    },
    /// Conversations kept by the inference and app nodes and synced among them.
    Context {
        #[command(subcommand)]
        cmd: ContextCmd,
    },
    /// Ask the pool something and stream the answer.
    Chat {
        /// Model id (default: the main model).
        #[arg(long, short)]
        model: Option<String>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long)]
        temperature: Option<f64>,
        #[arg(long)]
        max_tokens: Option<u64>,
        /// Wait for the model to load instead of taking a stand-in's answer.
        #[arg(long)]
        wait: bool,
        /// For a LoRA adapter model on llama.cpp: how strongly the adapter applies to this answer
        /// (its default is 1.0, or the scale set for it).
        #[arg(long, allow_negative_numbers = true)]
        adapter_scale: Option<f32>,
        /// The prompt; `-` reads it from stdin.
        #[arg(required = true, num_args = 1..)]
        prompt: Vec<String>,
    },
    /// Speech to text through the pool: an audio or video file (or stdin) to text, JSON, SRT or
    /// VTT. `--chunk auto` cuts long audio at silences to the transcriber's reported length.
    Transcribe(transcribe::TranscribeArgs),
    /// Text to speech through the pool: text, a file, stdin or a multi-speaker script, with a
    /// preset, designed, cloned or stored voice; long text is split, spoken and stitched.
    #[command(visible_alias = "say")]
    Speak(speak::SpeakArgs),
    /// Stored cloned voices on this node, kept encrypted and referred to by name when you speak
    /// (`ymirctl speak --voice-id NAME`): add a clip of your own voice, list, show, edit, disable,
    /// enable, delete and read the audit log.
    Voice {
        /// Another of your nodes to run this on (its name as `ymirctl nodes` shows it), over Weirdnet. Voices
        /// replicate between your inference nodes on their own; this reaches one that holds them, or adds a voice
        /// to a node you are not on.
        #[arg(long, global = true)]
        node: Option<String>,
        #[command(subcommand)]
        cmd: voice::VoiceCmd,
    },
    /// Split models: a model too big for one node, served by a group of nodes over a private link.
    Group {
        #[command(subcommand)]
        cmd: GroupCmd,
    },
    /// Spread a list of prompts (one per line of FILE, or stdin with `-`) over the pool at batch
    /// priority; prints each answer in order. With `--jsonl`, FILE holds one JSON row per line
    /// (`prompt` or `messages`, optional `system`, sampling and `seed`) and the answers of the
    /// teacher model `--model` are written as JSONL to `--out` with a manifest next to it.
    Batch {
        file: String,
        #[arg(long, short)]
        model: Option<String>,
        /// Tasks in flight at once.
        #[arg(long)]
        concurrency: Option<usize>,
        /// Extra tries for a task that fails in a way another try could fix.
        #[arg(long)]
        retries: Option<u32>,
        #[command(flatten)]
        jsonl: BatchJsonlArgs,
    },
    /// Benchmark the pool's models on each node (a node×model matrix over Weirdnet, or through the
    /// bridge): time to first token, tokens per second, latency and deterministic quality checks. One
    /// request at a time; saves timestamped JSON, Markdown and CSV. `bench list` shows what can run,
    /// `bench compare A.json B.json` compares two results.
    Bench(bench::BenchCmd),
    /// Score models of the pool on a held-out JSONL file: deterministic checks (`expect`, with the
    /// bench scorers) and, with `--judge`, rubric grading by another model.
    Eval(eval::EvalArgs),
    /// Fine-tune on this node (training plan P3a): run the pinned trainer for a LoRA adapter,
    /// hold or free a node's GPU, check the trainer, list runs.
    Train {
        #[command(subcommand)]
        cmd: train::TrainCmd,
    },
    /// This node's place in your Weirdnet: link it, link other devices, revoke.
    Pool {
        #[command(subcommand)]
        cmd: pool::PoolCmd,
    },
    /// Serve this node to MCP clients (Cursor, Claude Desktop, VS Code): pool status, models, chat
    /// (text, images, audio), completions, embeddings and model search as tools. Stdio by default.
    Mcp(mcp::McpArgs),
    /// The outside MCP servers this node's agent tasks may use: list, add (a local command or an
    /// HTTP endpoint), remove, enable, disable, test. Secrets are env:/file: references only.
    McpServers(mcp_servers::McpServersCmd),
    /// The loopback bridge.
    Bridge {
        #[command(subcommand)]
        cmd: BridgeCmd,
    },
    /// Run ymird as a background service: a systemd user unit (Linux), a launchd agent (macOS) or
    /// a logon task (Windows); with --system, a machine service.
    Service {
        #[command(subcommand)]
        cmd: ServiceCmd,
    },
    /// Control the installed ymird service, whichever kind is in use: status (with the running
    /// version, uptime and roles), start, stop, restart (drains first), enable and disable at
    /// boot or login.
    Server {
        #[command(subcommand)]
        cmd: server_cli::ServerCmd,
    },
}

#[derive(clap::Args, Debug, Default, Clone)]
pub struct ServiceArgs {
    /// Write the unit here instead of the user-service directory (never starts it).
    #[arg(long)]
    pub unit_dir: Option<PathBuf>,
    /// Print what would happen; change nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// The machine's service instead of this user's (root, or an elevated prompt on Windows): a
    /// systemd system unit, a launchd daemon, or the Windows service `NT SERVICE\ymird`. Its node
    /// directory defaults to /var/lib/ymir, /Library/Application Support/Ymir or %ProgramData%\Ymir.
    #[arg(long)]
    pub system: bool,
}

/// `ymirctl batch --jsonl`: data generation (see `ymir_core::dataset`).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct BatchJsonlArgs {
    /// FILE is JSONL rows; write the answers as JSONL to `--out`, with `OUT.manifest.json`.
    #[arg(long)]
    pub jsonl: bool,
    /// The output file (JSONL). It must not exist unless `--resume`.
    #[arg(long, requires = "jsonl")]
    pub out: Option<PathBuf>,
    /// The teacher model's license (an SPDX id such as `apache-2.0`), recorded in the manifest.
    /// Some licenses forbid training on a model's outputs: check before you generate. Without it,
    /// the license comes from `--license-from`, else from the pool's catalog when it knows the
    /// teacher's (a model pulled from the Hub or uploaded with one).
    #[arg(long, requires = "jsonl")]
    pub license: Option<String>,
    /// Read the teacher's license from this Hugging Face repo's model card (OWNER/NAME): the
    /// repo the teacher's weights came from.
    #[arg(long, requires = "jsonl", conflicts_with = "license")]
    pub license_from: Option<String>,
    /// Accept `--license unknown`.
    #[arg(long, requires = "jsonl")]
    pub allow_unknown_license: bool,
    /// A sources manifest (JSON: a topic and each source's id, title, url and license). Every row
    /// must then name its `source`; the dataset's manifest records the sources.
    #[arg(long, requires = "jsonl")]
    pub sources: Option<PathBuf>,
    /// Continue an interrupted run: rows already answered in `--out` are skipped.
    #[arg(long, requires = "jsonl")]
    pub resume: bool,
    /// System prompt for rows that don't set one.
    #[arg(long, requires = "jsonl")]
    pub system: Option<String>,
    #[arg(long, requires = "jsonl")]
    pub temperature: Option<f32>,
    #[arg(long, requires = "jsonl")]
    pub top_p: Option<f32>,
    #[arg(long, requires = "jsonl")]
    pub max_tokens: Option<u32>,
    /// Seed for rows that don't set one.
    #[arg(long, requires = "jsonl")]
    pub seed: Option<u64>,
    /// `bypass` (default) asks for fresh answers and stores none; `refresh` asks for fresh answers
    /// and lets them refresh the cache; `use` lets the cache answer. Either way, rows answered from
    /// the cache are marked and not usable.
    #[arg(long, value_enum, requires = "jsonl")]
    pub cache: Option<CacheArg>,
}

#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheArg {
    Use,
    Bypass,
    Refresh,
}

#[derive(Subcommand, Debug)]
pub enum ServiceCmd {
    /// Write the user service, then enable and start it.
    Install {
        #[command(flatten)]
        args: ServiceArgs,
        /// Write it but don't enable or start it.
        #[arg(long)]
        no_start: bool,
        /// The ymird binary (default: next to ymirctl, else on PATH).
        #[arg(long)]
        ymird: Option<PathBuf>,
        /// Start ymird directly instead of through `ymirctl update boot --exec` (the default,
        /// which runs a staged update on trial and rolls it back if it doesn't serve). Without
        /// it the bundle source only stages updates. A package-managed ymird (/usr/bin) and the
        /// Windows service always start directly.
        #[arg(long)]
        no_managed_updates: bool,
        /// The default since 0.25.0 (kept for scripts).
        #[arg(long, hide = true)]
        managed_updates: bool,
        /// With --system on Linux, macOS and FreeBSD: the account ymird runs as (default: $SUDO_USER).
        #[arg(long)]
        run_as: Option<String>,
    },
    /// Start the installed service.
    Start {
        #[command(flatten)]
        args: ServiceArgs,
    },
    /// Stop it cleanly (engines too). It starts again at the next login or boot.
    Stop {
        #[command(flatten)]
        args: ServiceArgs,
    },
    /// Stop, disable and remove the service.
    Uninstall {
        #[command(flatten)]
        args: ServiceArgs,
    },
    /// Is it installed and running?
    Status {
        #[command(flatten)]
        args: ServiceArgs,
    },
}

#[derive(Subcommand, Debug)]
pub enum BridgeCmd {
    /// Print the bridge token (the API key for Jan and other OpenAI clients).
    Token {
        /// Make a new token (restart ymird to use it).
        #[arg(long)]
        rotate: bool,
    },
}

#[derive(clap::Args, Debug, Default)]
pub struct SetupArgs {
    #[arg(long)]
    pub name: Option<String>,
    /// Use this external llama-server instead of the one shipped with Ymir.
    #[arg(long)]
    pub llama_server: Option<PathBuf>,
    /// Engine for chat models: llamacpp or mlx (Apple Silicon; the default there). Embedding and
    /// vision models always use llama.cpp.
    #[arg(long, value_parser = ["llamacpp", "mlx"])]
    pub backend: Option<String>,
    /// Serve this GGUF (repeatable; the first is the main model) instead of catalog models.
    #[arg(long = "model")]
    pub models: Vec<PathBuf>,
    /// Also propose catalog models when --model is given.
    #[arg(long)]
    pub catalog: bool,
    /// Memory models may use, such as `10GiB` (default: auto).
    #[arg(long)]
    pub memory_budget: Option<String>,
    /// Unified memory kept for the OS, such as `12GiB`.
    #[arg(long)]
    pub reserve: Option<String>,
    /// Where GGUF files live (default $WEIRDNET_MODELS_DIR or the shared Weirdnet models dir).
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    /// Bridge port on 127.0.0.1 (default 8484).
    #[arg(long)]
    pub port: Option<u16>,
    /// Roles to turn on (default: model,inference,app).
    #[arg(long)]
    pub roles: Option<String>,
    /// Download the proposed catalog models (asks first unless --yes).
    #[arg(long)]
    pub download: bool,
    /// Answer yes to download prompts.
    #[arg(long)]
    pub yes: bool,
    /// Replace an existing node.toml.
    #[arg(long)]
    pub force: bool,
    /// Print the proposal and write nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Also install and start ymird as a user service (systemd, launchd or a Windows logon task).
    #[arg(long)]
    pub service: bool,
    /// With --service: write the unit here instead (never starts it).
    #[arg(long, requires = "service")]
    pub unit_dir: Option<PathBuf>,
    /// With --service: write the unit but don't start it.
    #[arg(long, requires = "service")]
    pub no_start: bool,
    /// With --service: the ymird binary (default: next to ymirctl, else on PATH).
    #[arg(long, requires = "service")]
    pub ymird: Option<PathBuf>,
}

#[derive(clap::Subcommand, Debug)]
pub enum GroupCmd {
    /// Plan and start the group for MODEL (marked `split` in the pool policy). A pooled model
    /// with `on_demand` (the default) also comes up by itself on its first request.
    Up {
        model: String,
        /// Start it even on a link slower than its `min_link_gbps`, or one whose speed can't be read.
        #[arg(long)]
        force: bool,
    },
    /// Stop the group; its members return to normal placement.
    Down { model: String },
    /// Every pooled model (up, starting or stopped), its head and members, its keep-warm
    /// countdown, and why the last groups went down.
    Status,
}

#[derive(clap::Subcommand, Debug)]
pub enum ContextCmd {
    /// List the conversations here, or show one.
    Show { conversation: Option<String> },
    /// Add a message to a conversation.
    Add {
        conversation: String,
        text: String,
        #[arg(long, default_value = "user")]
        role: String,
    },
    /// Add a user message, then have the pool answer the conversation; the answer is written back
    /// and syncs to the other nodes.
    Ask {
        conversation: String,
        text: String,
        #[arg(long, short)]
        model: Option<String>,
    },
    /// Delete a conversation on every node (a tombstone that syncs).
    Delete { conversation: String },
    /// Mark a conversation for training, or with `--off` withdraw it (training plan P2). Off
    /// unless you turn it on; it syncs to your other devices.
    Train {
        conversation: String,
        #[arg(long)]
        off: bool,
    },
    /// Write the conversations marked for training to OUT as chat-format JSONL, with system
    /// prompts, tool calls, attachments and reasoning stripped, plus OUT.manifest.json. Both
    /// are owner-only and stay on this device; only counts are printed.
    Export {
        /// Required: the export is for training data.
        #[arg(long, required = true)]
        training: bool,
        /// Keep system prompts.
        #[arg(long)]
        keep_system: bool,
        /// Replace matches of this regular expression with `[redacted]` (repeatable).
        #[arg(long = "redact", value_name = "REGEX")]
        redact: Vec<String>,
        out: std::path::PathBuf,
    },
    /// List the conversations an earlier export's manifest holds that are no longer for
    /// training here (withdrawn or deleted), so the dataset can be rebuilt without them.
    Withdrawn { manifest: std::path::PathBuf },
}

pub async fn run(cli: Cli, out: &mut dyn Write, input: &mut dyn BufRead) -> Result<()> {
    let cli_home = cli.home.clone();
    let mut paths = cli.home.map(Paths::new).unwrap_or_else(Paths::from_env);
    if cli_home.is_none() && std::env::var_os("YMIR_HOME").is_none_or(|h| h.is_empty()) && cli.cmd.uses_the_running_node() {
        paths = follow_system_service(paths);
    }
    match cli.cmd {
        Cmd::Hw { json } => hw(out, json),
        Cmd::Setup(args) => setup_cmd(&paths, args, out, input).await,
        Cmd::Engines { cmd } => engines::run(&paths, cmd, out),
        Cmd::Status { json } => status(&paths, out, json).await,
        Cmd::Models { cmd: None } => models(&paths, out).await,
        Cmd::Models { cmd: Some(cmd) } => models::run(&paths, out, input, cmd).await,
        Cmd::Load { model, node } => admin(&paths, out, ControlRequest::Load { model, node }).await,
        Cmd::Service { cmd } => service_cmd(cli_home.as_deref(), paths, out, cmd).await,
        Cmd::Server { cmd } => server_cli::run(cli_home.as_deref(), paths, out, cmd).await,
        Cmd::Update { cmd: UpdateCmd::Watch { relay, fetch, once, wait_secs } } => {
            let o = update_fetch::watch::Options { relay, fetch, once, wait: std::time::Duration::from_secs(wait_secs) };
            update_fetch::watch::run(&paths, out, o).await
        }
        Cmd::Update { cmd: UpdateCmd::Check { json, pool } } => {
            if pool {
                let o = update_cli::PoolOptions {
                    pin: None,
                    root: None,
                    check: true,
                    timeout: std::time::Duration::ZERO,
                    poll: std::time::Duration::from_secs(3),
                };
                update_cli::pool(&paths, out, o).await
            } else {
                update_cli::check(&paths, out, json).await
            }
        }
        Cmd::Update { cmd: UpdateCmd::Now { no_restart } } => update_cli::now(&paths, out, no_restart).await,
        Cmd::Update { cmd: UpdateCmd::Pool { pin, root, dry_run, check, timeout } } => {
            let timeout = ymir_core::autoupdate::parse_duration(&timeout).context("--timeout")?;
            let poll = std::time::Duration::from_millis(std::env::var("YMIR_UPDATE_POOL_POLL_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000));
            update_cli::pool(&paths, out, update_cli::PoolOptions { pin, root, check: dry_run || check, timeout, poll }).await
        }
        Cmd::Update { cmd: UpdateCmd::SetupTaur { user, server, dry_run, remove } } => update_cli::setup_taur(out, user, server, dry_run, remove),
        Cmd::Update { cmd: UpdateCmd::TaurApply } => update_cli::taur_apply(out).await,
        Cmd::Update { cmd } => update_cmd(&paths, out, cmd),
        Cmd::Unload { model } => admin(&paths, out, ControlRequest::Unload { model }).await,
        Cmd::Move { model, to, from, grace } => admin(&paths, out, ControlRequest::Move { model, to, from, grace_secs: grace }).await,
        Cmd::Nodes => nodes(&paths, out).await,
        Cmd::Drain { node, resume } => admin(&paths, out, ControlRequest::Drain { node, on: !resume }).await,
        Cmd::Context { cmd } => context_cmd(&paths, out, cmd).await,
        Cmd::Group { cmd } => match cmd {
            GroupCmd::Up { model, force } => admin(&paths, out, ControlRequest::Group { action: "up".into(), model: Some(model), force }).await,
            GroupCmd::Down { model } => admin(&paths, out, ControlRequest::Group { action: "down".into(), model: Some(model), force: false }).await,
            GroupCmd::Status => {
                let r = control::request(&paths.socket(), &ControlRequest::Group { action: "status".into(), model: None, force: false }).await?;
                if !r.ok {
                    bail!("{}", r.message.unwrap_or_default());
                }
                if r.groups.is_empty() {
                    writeln!(out, "no group is up")?;
                }
                for g in &r.groups {
                    // Device names from the pooled entry of the same model, when it has them.
                    let show = |n: &str| r.pooled.iter().find(|p| p.model == g.model).map_or(n.to_string(), |p| p.display(n).to_string());
                    let members: Vec<String> = g.members.iter().map(|m| show(m)).collect();
                    writeln!(out, "{}  leader {}  members {}", g.model, show(&g.leader), members.join(", "))?;
                }
                for p in r.pooled.iter().filter(|p| p.state != "up") {
                    writeln!(out, "{}", pooled_line(p))?;
                }
                for p in r.pooled.iter().filter(|p| p.state == "up") {
                    writeln!(out, "{}", pooled_line(p))?;
                }
                for l in &r.group_losses {
                    if l.idle {
                        writeln!(out, "stopped  {}  {}", l.model, l.reason)?;
                    } else {
                        writeln!(out, "lost  {}  {}", l.model, l.reason)?;
                    }
                }
                Ok(())
            }
        },
        Cmd::Chat { model, system, temperature, max_tokens, wait, adapter_scale, prompt } => {
            chat(&paths, out, input, model, system, temperature, max_tokens, wait, adapter_scale, prompt).await
        }
        Cmd::Transcribe(args) => transcribe::run(&paths.socket(), args, out, input).await,
        Cmd::Speak(args) => speak::run(&paths.socket(), args, out, input, speak::stdout_is_tty()).await,
        Cmd::Voice { node, cmd } => {
            voice::run(&paths.socket(), node.as_deref(), cmd, out, input, std::io::IsTerminal::is_terminal(&std::io::stdin())).await
        }
        Cmd::Batch { file, model, concurrency, retries, jsonl } if jsonl.jsonl => {
            batch_jsonl(&paths, out, file, model, concurrency, retries, jsonl).await
        }
        Cmd::Batch { file, model, concurrency, retries, .. } => {
            let text = if file == "-" {
                let mut s = String::new();
                input.read_to_string(&mut s)?;
                s
            } else {
                std::fs::read_to_string(&file).with_context(|| format!("reading {file}"))?
            };
            let prompts: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
            let r = control::request(&paths.socket(), &ControlRequest::Batch { prompts, model, concurrency, retries }).await?;
            if !r.ok {
                bail!("{}", r.message.unwrap_or_default());
            }
            for i in &r.batch {
                if i.ok {
                    writeln!(out, "{}\t{}\t{}", i.index, i.node, i.text.replace('\n', " "))?;
                } else {
                    writeln!(out, "{}\tFAILED after {} tries: {}", i.index, i.attempts, i.text)?;
                }
            }
            writeln!(out, "# {}", r.message.unwrap_or_default())?;
            Ok(())
        }
        Cmd::Mcp(args) => mcp::run(cli_home, paths, args).await,
        Cmd::McpServers(cmd) => mcp_servers::run(&paths, cmd, out, input).await,
        Cmd::Bench(cmd) => bench_cmd(&paths, cmd, out).await,
        Cmd::Eval(a) => eval::run(&paths, a, out).await,
        Cmd::Train { cmd } => train::run(&paths, out, cmd).await,
        Cmd::Pool { cmd } => {
            let cfg = load_cfg(&paths)?;
            pool::run(&paths, &cfg, cmd, out, input).await
        }
        Cmd::Bridge { cmd: BridgeCmd::Token { rotate } } => {
            let t = if rotate { ymir_core::token::rotate(&paths)? } else { ymir_core::token::load_or_create(&paths)? };
            writeln!(out, "{t}")?;
            if rotate {
                writeln!(out, "# restart ymird to use the new token")?;
            }
            Ok(())
        }
    }
}

fn hw(out: &mut dyn Write, json: bool) -> Result<()> {
    let hw = weirdnet_model::hw::detect();
    let b = weirdnet_model::hw::budget(&hw, None, None);
    if json {
        writeln!(out, "{}", serde_json::to_string_pretty(&json!({"hardware": hw, "budget": b}))?)?;
        return Ok(());
    }
    print_hw(out, &hw, &b)
}

fn print_hw(out: &mut dyn Write, hw: &weirdnet_model::hw::Hardware, b: &weirdnet_model::hw::Budget) -> Result<()> {
    writeln!(out, "Machine: {} {}, {} CPU threads, {} RAM", hw.os, hw.arch, hw.cpu_threads, human_gib(hw.ram_bytes))?;
    if hw.gpus.is_empty() {
        writeln!(out, "Accelerator: none found (CPU only)")?;
    }
    for g in &hw.gpus {
        let cc = g.compute_capability.map(|(a, b)| format!(", sm_{a}{b}")).unwrap_or_default();
        let kind = if g.unified { "unified" } else { "dedicated" };
        writeln!(out, "Accelerator: {} ({:?}{cc}), {} {kind}", g.name, g.accel, human_gib(g.memory_bytes))?;
    }
    writeln!(out, "Model memory: {} usable of {} (reserve {})", human_gib(b.usable_bytes), human_gib(b.pool_bytes), human_gib(b.reserve_bytes))?;
    writeln!(
        out,
        "vLLM: {}",
        if hw.vllm_supported() { "supported on this hardware (optional)" } else { "not supported on this hardware (llama.cpp only)" }
    )?;
    if hw.needs_cuda13() {
        writeln!(out, "Note: sm_121 needs CUDA 13 builds of llama.cpp and vLLM")?;
    }
    Ok(())
}

async fn setup_cmd(paths: &Paths, args: SetupArgs, out: &mut dyn Write, input: &mut dyn BufRead) -> Result<()> {
    let cfg_path = paths.config();
    if cfg_path.exists() && !args.force && !args.dry_run {
        bail!("{} already exists; use --force to replace it", cfg_path.display());
    }
    for m in &args.models {
        if !m.is_file() {
            bail!("{} is not a file", m.display());
        }
    }
    let opts = SetupOptions {
        name: args.name,
        llama_server: args.llama_server,
        models: args.models,
        catalog: args.catalog,
        memory_budget: args.memory_budget,
        reserve: args.reserve,
        models_dir: args.models_dir,
        bridge_port: args.port,
        backend: args.backend,
        engines_dir: Some(paths.engines()),
    };
    let hw = weirdnet_model::hw::detect();
    if opts.backend.as_deref() == Some("mlx") && !ymir_core::mlx::supported(&hw.os, &hw.arch) {
        bail!("--backend mlx needs an Apple Silicon Mac (this is {} {})", hw.os, hw.arch);
    }
    let mut p = setup::propose(hw, &opts);
    if let Some(r) = &args.roles {
        p.config.roles = Roles::parse(r)?;
    }
    print_hw(out, &p.hardware, &p.plan.budget)?;
    for n in &p.plan.notes {
        writeln!(out, "Note: {n}")?;
    }
    match (&p.engine, &p.llama_server) {
        (setup::EngineSource::Bundled(b), _) => {
            writeln!(out, "llama.cpp: {}, shipped with Ymir ({})", b.describe(), b.dir.display())?;
            if let Some(hint) = b.info.as_ref().and_then(|i| ymir_core::engine::advice(&p.hardware, i)) {
                writeln!(out, "Note: {hint}")?;
            }
        }
        (_, Some(l)) => writeln!(out, "llama.cpp: {} (external)", l.display())?,
        (_, None) => writeln!(
            out,
            "llama.cpp: not found. This Ymir build ships without an engine; install a release package (it includes llama.cpp) or pass --llama-server PATH"
        )?,
    }
    match (p.backend.as_str(), &p.mlx_server) {
        ("mlx", Some(s)) => writeln!(out, "MLX-LM: {} (chat models; embeddings use llama.cpp)", s.display())?,
        ("mlx", None) => writeln!(
            out,
            "MLX-LM: not installed (chat models). `--download` installs mlx-lm {} into {}",
            ymir_core::mlx::MLX_LM_VERSION,
            ymir_core::mlx::venv(&paths.engines()).display()
        )?,
        _ => {}
    }
    match &p.vllm {
        Some(v) => writeln!(out, "vLLM: {}", v.display())?,
        None if p.hardware.vllm_supported() => {
            writeln!(out, "vLLM: not installed (optional; GGUF models use llama.cpp; `ymirctl engines install vllm` adds vLLM and Ray)")?
        }
        None => {}
    }
    writeln!(out, "Models:")?;
    for m in &p.config.model.local {
        let size = weirdnet_model::hw::find(&m.id).map(|e| format!(" ({})", weirdnet_model::human(e.weights_bytes()))).unwrap_or_default();
        let mlx = (m.backend.as_deref() == Some("mlx")).then(|| ymir_core::mlx::weights(&m.id)).flatten();
        let size = mlx.map(|w| format!(" ({})", weirdnet_model::human(w.size))).unwrap_or(size);
        let missing =
            if p.to_download.iter().any(|e| e.spec.id == m.id) || p.mlx_download.iter().any(|w| w.id == m.id) { ", not downloaded" } else { "" };
        let engine = m.backend.as_deref().unwrap_or("llamacpp");
        let vision = match ymir_core::vision::for_model(&m.id) {
            Some(v) if engine == "llamacpp" => {
                format!(", images (projector {}{})", weirdnet_model::human(v.size), if p.projectors.contains(&v) { ", not downloaded" } else { "" })
            }
            _ => String::new(),
        };
        writeln!(out, "  {} [{}] {engine}{size}{missing}{vision}", m.id, m.role.as_deref().unwrap_or("chat"))?;
    }
    if args.dry_run {
        writeln!(out, "\n{}", p.config.to_toml()?)?;
        if args.service {
            writeln!(out, "Service:")?;
            let spec = service_spec(paths, args.ymird.clone(), true, Scope::User, None)?;
            let t = Target::current(Scope::User, args.unit_dir.as_deref(), &spec.home)?;
            let plan = service::install_plan(&spec, &t, &service::Host::detect(&t), !args.no_start)?;
            for line in service::execute(&plan, true)? {
                writeln!(out, "{line}")?;
            }
        }
        return Ok(());
    }
    if args.download && !p.to_download.is_empty() {
        let store = weirdnet_model::ModelStore::new(p.config.models_dir());
        for e in p.to_download.clone() {
            for line in e.spec.consent_text(store.hub()) {
                writeln!(out, "{line}")?;
            }
            if !args.yes && !confirm(out, input, "Download it? [y/N] ")? {
                writeln!(out, "Skipped {}", e.spec.id)?;
                continue;
            }
            // Every shard of a sharded checkpoint, under the one Consent (they share the entry's id).
            let parts = e.files();
            let st = store.clone();
            let path = tokio::task::spawn_blocking(move || {
                let consent = weirdnet_model::Consent::given(&parts[0]);
                let mut last = 0u32;
                weirdnet_model::download_parts(&st, &parts, &consent, &mut |pr| {
                    let pct = (pr.fraction() * 100.0) as u32;
                    if pct >= last + 10 {
                        last = pct;
                        eprintln!("  {pct}%");
                    }
                    true
                })
            })
            .await??;
            writeln!(out, "Downloaded {}", path.display())?;
            p.to_download.retain(|d| d.spec.id != e.spec.id);
        }
    }
    if args.download && !p.projectors.is_empty() {
        let store = weirdnet_model::ModelStore::new(p.config.models_dir());
        for v in p.projectors.clone() {
            let spec = v.spec();
            for line in spec.consent_text(store.hub()) {
                writeln!(out, "{line}")?;
            }
            if !args.yes && !confirm(out, input, "Download it? [y/N] ")? {
                writeln!(out, "Skipped {} (the model works, without images)", spec.id)?;
                continue;
            }
            let st = store.clone();
            let path = tokio::task::spawn_blocking(move || {
                let consent = weirdnet_model::Consent::given(&spec);
                weirdnet_model::download(&st, &spec, &consent, &mut |_| true)
            })
            .await??;
            writeln!(out, "Downloaded {}", path.display())?;
            p.projectors.retain(|x| x.model != v.model);
        }
    }
    if args.download && p.backend == "mlx" && (p.mlx_server.is_none() || !p.mlx_download.is_empty()) {
        mlx_setup(paths, &mut p, args.yes, out, input).await?;
    }
    p.config.save(&cfg_path)?;
    ymir_core::token::load_or_create(paths)?;
    writeln!(out, "\nWrote {}", cfg_path.display())?;
    writeln!(out, "Roles: {}", p.config.roles.names().join(", "))?;
    let projectors: Vec<String> = p.projectors.iter().map(|v| format!("{} projector", v.model)).collect();
    let pending: Vec<&str> = p
        .to_download
        .iter()
        .map(|e| e.spec.id.as_str())
        .chain(p.mlx_download.iter().map(|w| w.id))
        .chain(projectors.iter().map(String::as_str))
        .collect();
    if !pending.is_empty() {
        writeln!(out, "Not downloaded yet: {} (run `ymirctl setup --download --force`)", pending.join(", "))?;
    }
    if p.backend == "mlx" && p.mlx_server.is_none() {
        writeln!(out, "MLX-LM is not installed yet (run `ymirctl setup --download --force`)")?;
    }
    if args.service {
        let spec = service_spec(paths, args.ymird.clone(), true, Scope::User, None)?;
        let t = Target::current(Scope::User, args.unit_dir.as_deref(), &spec.home)?;
        let plan = service::install_plan(&spec, &t, &service::Host::detect(&t), !args.no_start)?;
        for line in service::execute(&plan, false)? {
            writeln!(out, "{line}")?;
        }
        writeln!(out, "Next: `ymirctl status`, then `ymirctl chat \"Hello\"`.")?;
    } else {
        writeln!(out, "Next: run `ymird` (or `ymirctl service install`), then `ymirctl chat \"Hello\"`.")?;
    }
    if p.config.roles.app {
        writeln!(out, "OpenAI clients (Jan): base URL http://127.0.0.1:{}/v1, API key from `ymirctl bridge token`.", p.config.app.bridge.port)?;
    }
    Ok(())
}

/// Installs MLX-LM into the managed venv and downloads the MLX weights, asking first.
async fn mlx_setup(paths: &Paths, p: &mut setup::Proposal, yes: bool, out: &mut dyn Write, input: &mut dyn BufRead) -> Result<()> {
    let venv = ymir_core::mlx::venv(&paths.engines());
    if p.mlx_server.is_none() {
        writeln!(
            out,
            "MLX-LM: installs mlx-lm {} and its Python dependencies from PyPI into {} (about 500 MB; uses `uv` if it is on PATH, else python3).",
            ymir_core::mlx::MLX_LM_VERSION,
            venv.display()
        )?;
        if !yes && !confirm(out, input, "Install it? [y/N] ")? {
            writeln!(out, "Skipped MLX-LM; MLX models will not load until it is installed")?;
            return Ok(());
        }
        let v = venv.clone();
        p.mlx_server = Some(tokio::task::spawn_blocking(move || ymir_core::mlx::install(&v)).await??);
        writeln!(out, "Installed {}", p.mlx_server.as_ref().map(|s| s.display().to_string()).unwrap_or_default())?;
    }
    let models_dir = p.config.models_dir();
    for w in p.mlx_download.clone() {
        writeln!(
            out,
            "{}: downloads {} ({}) from Hugging Face, revision {}, into {}.",
            w.id,
            w.repo,
            weirdnet_model::human(w.size),
            &w.revision[..12],
            w.dir(&models_dir).display()
        )?;
        if !yes && !confirm(out, input, "Download it? [y/N] ")? {
            writeln!(out, "Skipped {}", w.id)?;
            continue;
        }
        let (v, d) = (venv.clone(), models_dir.clone());
        let dest = tokio::task::spawn_blocking(move || ymir_core::mlx::download(&v, w, &d)).await??;
        writeln!(out, "Downloaded {}", dest.display())?;
        p.mlx_download.retain(|x| x.id != w.id);
    }
    Ok(())
}

/// A path for a service definition: absolute, symlinks resolved on Unix. On Windows `canonicalize`
/// gives `\\?\` paths, which some tools reject, so it is only made absolute there.
pub(crate) fn service_path(p: &std::path::Path) -> PathBuf {
    if cfg!(windows) {
        std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
    } else {
        std::fs::canonicalize(p).unwrap_or_else(|_| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()))
    }
}

fn service_spec(paths: &Paths, ymird: Option<PathBuf>, managed: bool, scope: Scope, run_as: Option<String>) -> Result<ServiceSpec> {
    let ymird = ymird.or_else(service::find_ymird).context("ymird not found next to ymirctl or on PATH; pass --ymird")?;
    // A package-managed ymird is updated by its package manager (or the `taur` source), not by
    // staged releases: start it directly.
    let managed = managed && ymir_core::autoupdate::package_manager(&ymird).is_none();
    let ymirctl = if managed { Some(service_path(&std::env::current_exe().context("finding ymirctl")?)) } else { None };
    Ok(ServiceSpec { ymird: service_path(&ymird), home: service_path(&paths.home), ymirctl, scope, run_as })
}

/// The node directory a service command acts on: `--home`/`YMIR_HOME` when given, else the user
/// default, or with `--system` the machine default.
pub(crate) fn service_paths(explicit_home: Option<&std::path::Path>, paths: Paths, scope: Scope) -> Paths {
    match (explicit_home, scope) {
        (None, Scope::System) => Paths::new(service::system_home(service::Os::current())),
        _ => paths,
    }
}

async fn service_cmd(explicit_home: Option<&std::path::Path>, paths: Paths, out: &mut dyn Write, cmd: ServiceCmd) -> Result<()> {
    for l in service_lines(explicit_home, paths, cmd).await? {
        writeln!(out, "{l}")?;
    }
    Ok(())
}

/// Runs a `service` subcommand and returns what it did, one line each.
pub(crate) async fn service_lines(explicit_home: Option<&std::path::Path>, paths: Paths, cmd: ServiceCmd) -> Result<Vec<String>> {
    let args = match &cmd {
        ServiceCmd::Install { args, .. }
        | ServiceCmd::Start { args }
        | ServiceCmd::Stop { args }
        | ServiceCmd::Uninstall { args }
        | ServiceCmd::Status { args } => args.clone(),
    };
    let scope = if args.system { Scope::System } else { Scope::User };
    let paths = service_paths(explicit_home, paths, scope);
    let t = Target::current(scope, args.unit_dir.as_deref(), &service_path(&paths.home))?;
    let windows_task = t.os == service::Os::Windows && scope == Scope::User && !t.custom;
    let lines = match cmd {
        ServiceCmd::Install { no_start, ymird, no_managed_updates, managed_updates: _, run_as, .. } => {
            if !paths.config().exists() && !args.dry_run {
                bail!("{} does not exist; run `ymirctl{} setup` first", paths.config().display(), home_flag(explicit_home, scope, &paths));
            }
            let run_as = run_as.or_else(|| std::env::var("SUDO_USER").ok().filter(|u| !u.is_empty()));
            let windows_service = t.os == service::Os::Windows && scope == Scope::System;
            let spec = service_spec(&paths, ymird, !no_managed_updates && !windows_service, scope, run_as)?;
            if windows_task && !args.dry_run && control::reachable(&paths.socket()).await {
                // Reinstalling over a running task: let the old ymird stop cleanly first.
                stop_over_control(&paths).await;
            }
            service::execute(&service::install_plan(&spec, &t, &service::Host::detect(&t), !no_start)?, args.dry_run)?
        }
        ServiceCmd::Start { .. } => service::execute(&service::start_plan(&t), args.dry_run)?,
        ServiceCmd::Stop { .. } | ServiceCmd::Uninstall { .. } => {
            let mut log = Vec::new();
            // A Windows task can only be ended hard, which would leave engines running: ask ymird
            // to shut down over the control pipe first, then end the task if it is still there.
            if windows_task {
                if args.dry_run {
                    log.push("would ask ymird to stop over its control pipe".into());
                } else if stop_over_control(&paths).await {
                    log.push("ymird stopped".into());
                }
            }
            let plan = if matches!(cmd, ServiceCmd::Stop { .. }) { service::stop_plan(&t) } else { service::uninstall_plan(&t) };
            log.extend(service::execute(&plan, args.dry_run)?);
            log
        }
        ServiceCmd::Status { .. } => {
            let mut log = service::status(&t);
            if !t.custom {
                let up = control::reachable(&paths.socket()).await;
                log.push(format!("ymird: {}", if up { "answering (`ymirctl status` for details)" } else { "not answering" }));
            }
            log
        }
    };
    Ok(lines)
}

/// ` --home DIR` when the service's node directory isn't the one `ymirctl` uses by default.
fn home_flag(explicit_home: Option<&std::path::Path>, scope: Scope, paths: &Paths) -> String {
    if explicit_home.is_none() && scope == Scope::System { format!(" --home \"{}\"", paths.home.display()) } else { String::new() }
}

/// Asks the `ymird` at `paths` to shut down and waits (up to a minute) until it stops answering.
/// Returns whether it was running.
pub(crate) async fn stop_over_control(paths: &Paths) -> bool {
    if control::request(&paths.socket(), &ControlRequest::Shutdown).await.is_err() {
        return false;
    }
    for _ in 0..240 {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        if !control::reachable(&paths.socket()).await {
            break;
        }
    }
    true
}

fn confirm(out: &mut dyn Write, input: &mut dyn BufRead, prompt: &str) -> Result<bool> {
    write!(out, "{prompt}")?;
    out.flush()?;
    let mut line = String::new();
    input.read_line(&mut line)?;
    Ok(matches!(line.trim(), "y" | "Y" | "yes"))
}

pub(crate) fn load_cfg(paths: &Paths) -> Result<NodeConfig> {
    NodeConfig::load(&paths.config()).with_context(|| "run `ymirctl setup` first")
}

async fn status(paths: &Paths, out: &mut dyn Write, json: bool) -> Result<()> {
    let r = control::request(&paths.socket(), &ControlRequest::Status).await?;
    let s = r.status.context(r.message.unwrap_or_else(|| "no status".into()))?;
    if json {
        writeln!(out, "{}", serde_json::to_string_pretty(&s)?)?;
        return Ok(());
    }
    writeln!(out, "Node {} (ymird {}, pid {}), roles: {}", s.node, s.version, s.pid, s.roles.join(", "))?;
    if let Some(p) = s.bridge_port {
        writeln!(out, "Bridge: http://127.0.0.1:{p}/v1")?;
    }
    if let Some(m) = &s.main_model {
        writeln!(out, "Main model: {m}")?;
    }
    for m in &s.models {
        let state = match &m.state {
            ModelState::Failed(why) => format!("failed: {why}"),
            other => format!("{other:?}").to_lowercase(),
        };
        let mut extra = String::new();
        if let Some(b) = &m.base {
            extra.push_str(&format!(", LoRA adapter on {b}"));
        }
        if m.wrapped {
            extra.push_str(", wrapped");
        }
        if let Some(c) = m.capabilities {
            let media: Vec<&str> =
                [(c.vision, "images"), (c.audio, "audio"), (c.video, "video")].into_iter().filter_map(|(on, n)| on.then_some(n)).collect();
            if !media.is_empty() {
                extra.push_str(&format!(", takes {}", media.join(" and ")));
            }
            if c.transcribe {
                extra.push_str(", transcribes (speech to text)");
            }
            if c.speak {
                extra.push_str(&format!(", speaks (text to speech){}", speech_line(m.speech.as_ref())));
                if let Some(l) = &m.license {
                    extra.push_str(&format!(", license {l}"));
                }
                match m.guests {
                    Some(false) => extra.push_str(", not for guests"),
                    Some(true) if m.license.as_deref().is_some_and(|l| weirdnet_model::speech::restricting_license(Some(l)).is_some()) => {
                        extra.push_str(", guests allowed (guests = true)")
                    }
                    _ => {}
                }
            }
        }
        if m.capabilities.is_none_or(|c| c.chat && !c.speak) && m.base.is_none() {
            let measured = if m.context_tokens.is_some_and(|c| c > 0) { " (measured)" } else { "" };
            let ctx = m.context_tokens.filter(|c| *c > 0).or_else(|| ymir_core::model_node::request_context(m.engine, m.context, m.slots));
            match ctx {
                Some(c) => extra.push_str(&format!(", context {c} per request{measured}")),
                None => extra.push_str(", context not reported"),
            }
            match m.capabilities.and_then(|c| ymir_core::model_node::limits_line(&c.limits)) {
                Some(l) => extra.push_str(&format!(", limits: {l}")),
                None => extra.push_str(", media limits not reported"),
            }
        }
        if let Some(s) = m.last_load_secs {
            extra.push_str(&format!(", loads in {s:.1}s"));
        }
        if m.crashes > 0 {
            extra.push_str(&format!(", {} crashes", m.crashes));
        }
        extra.push_str(&keep_warm_note(m));
        writeln!(out, "  {:<24} {:<10} {:<9} on {} ({}, {} in flight{extra})", m.id, m.purpose, state, m.node, m.engine.name(), m.in_flight)?;
        if let Some(r) = &m.reservation {
            writeln!(out, "  {:<24} {r}", "")?;
        }
    }
    if !s.pooled.is_empty() {
        writeln!(out, "Pooled models:")?;
        for p in &s.pooled {
            writeln!(out, "  {}", pooled_line(p))?;
        }
    }
    for g in &s.group_parts {
        let link = match (&g.interface, g.gbps) {
            (Some(i), Some(gb)) => format!(", NCCL on {i} ({gb} Gb/s)"),
            (Some(i), None) => format!(", NCCL on {i}"),
            _ => String::new(),
        };
        writeln!(
            out,
            "Group {} here: {} of {}, {} ({}){link}",
            g.group,
            g.role,
            g.model.as_deref().unwrap_or("?"),
            if g.starting {
                "starting"
            } else if g.alive {
                "running"
            } else {
                "a process exited"
            },
            g.processes.join(", ")
        )?;
        if let Some(r) = &g.reservation {
            writeln!(out, "  {r}")?;
        }
    }
    if s.nodes.len() > 1 || s.nodes.iter().any(|n| !n.local) {
        writeln!(out, "Model nodes:")?;
        write_nodes(out, &s.nodes)?;
    }
    if !s.alerts.is_empty() {
        writeln!(out, "Alerts: {}", s.alerts.join(", "))?;
    }
    if let Some(c) = &s.cache {
        write_cache(out, c)?;
    }
    match &s.network {
        Some(n) => {
            let linked = n.devices.iter().filter(|d| d.active && !d.me).count();
            writeln!(out, "Weirdnet: {} as {}, {} linked devices, {} connected", n.user, n.peer, linked, n.connected.len())?;
            for a in &n.listening {
                writeln!(out, "  listening {a}")?;
            }
        }
        None => writeln!(out, "Weirdnet: off (link with `ymirctl pool link`)")?,
    }
    Ok(())
}

fn write_cache(out: &mut dyn Write, c: &ymir_core::semantic::CacheStatus) -> Result<()> {
    write!(out, "Semantic cache: {} ({}), {} entries here", c.mode, c.embedding_model, c.entries)?;
    if c.mode == "pool" {
        write!(out, ", {} member{}", c.members.len(), if c.members.len() == 1 { "" } else { "s" })?;
        if !c.down.is_empty() {
            write!(out, ", {} unreachable", c.down.len())?;
        }
    }
    writeln!(out)?;
    if let Some(st) = &c.stats {
        writeln!(
            out,
            "  hits: {} local copy, {} own shards, {} other nodes; {} misses ({} degraded); {} errors, {} timeouts",
            st.l1_hits, st.shard_hits, st.peer_hits, st.misses, st.degraded, st.peer_errors, st.timeouts
        )?;
    }
    Ok(())
}

/// What a speaker does, for `ymirctl status`: `: 54 voices (af_heart, ...), clones, 24 kHz`.
pub fn speech_line(p: Option<&weirdnet_agent::speech::SpeechProfile>) -> String {
    let Some(p) = p else { return String::new() };
    let mut parts = Vec::new();
    match p.presets.as_deref() {
        Some([one]) => parts.push(format!("voice {one}")),
        Some(v) if !v.is_empty() => {
            let shown: Vec<&str> = v.iter().take(3).map(String::as_str).collect();
            let more = if v.len() > 3 { ", ..." } else { "" };
            parts.push(format!("{} voices ({}{more})", v.len(), shown.join(", ")));
        }
        _ => {}
    }
    if p.design {
        parts.push("designs voices".into());
    }
    if p.clone.is_some() {
        parts.push("clones".into());
    }
    if let Some(n) = p.script_speakers {
        parts.push(format!("scripts of up to {n} speakers"));
    }
    if let Some(l) = &p.languages {
        parts.push(format!("{} languages", l.len()));
    }
    if let Some(hz) = p.sample_rate {
        parts.push(format!("{} kHz", f64::from(hz) / 1000.0));
    }
    if let Some(c) = p.max_input_chars {
        parts.push(format!("up to {c} characters"));
    }
    if parts.is_empty() { String::new() } else { format!(": {}", parts.join(", ")) }
}

/// `, warm for 7m 3s more (keep_warm 10m 0s)` for a loaded model counting down to its unload,
/// `, keep_warm 10m 0s` while it serves or is unloaded, nothing when it stays loaded.
fn keep_warm_note(m: &ymir_core::control::NodeModel) -> String {
    let Some(k) = m.keep_warm_secs else { return String::new() };
    let k = server_cli::uptime(k);
    match m.unload_in_secs {
        Some(left) => format!(", warm for {} more (keep_warm {k})", server_cli::uptime(left)),
        None => format!(", keep_warm {k}"),
    }
}

/// One pooled model: `big  up  vllm-ray  head spark-1, members spark-1, spark-2  tp 2 x pp 1  stops in 7m (keep_warm 10m)`.
pub fn pooled_line(p: &ymir_core::pooled::PooledStatus) -> String {
    let mut l = format!("{}  {}  {}", p.model, p.state, p.backend);
    if let Some(h) = &p.head {
        l.push_str(&format!("  head {}", p.display(h)));
    }
    if !p.members.is_empty() {
        let m: Vec<&str> = p.members.iter().map(|m| p.display(m)).collect();
        l.push_str(&format!(", members {}", m.join(", ")));
    }
    if let (Some(tp), Some(pp)) = (p.tp, p.pp) {
        l.push_str(&format!("  tp {tp} x pp {pp}"));
    }
    if p.in_flight > 0 {
        l.push_str(&format!("  {} in flight", p.in_flight));
    }
    match (p.stop_in_secs, p.keep_warm_secs) {
        (Some(left), Some(k)) => l.push_str(&format!("  stops in {} (keep_warm {})", server_cli::uptime(left), server_cli::uptime(k))),
        (None, Some(k)) => l.push_str(&format!("  keep_warm {}", server_cli::uptime(k))),
        (_, None) => l.push_str("  stays up"),
    }
    if p.state == "stopped" {
        l.push_str(if p.on_demand { ", starts on the first request" } else { ", starts with `ymirctl group up`" });
    }
    if let Some(why) = p.last_stop.as_ref().filter(|_| p.state != "up") {
        l.push_str(&format!("; last stopped: {why}"));
    }
    l
}

fn write_nodes(out: &mut dyn Write, nodes: &[control::NodeSummary]) -> Result<()> {
    for n in nodes {
        let state = match (&n.reserved, n.draining) {
            (Some(_), _) => "reserved",
            (None, true) => "draining",
            (None, false) => "serving",
        };
        let here = if n.local { " (this box)" } else { "" };
        let mut holder = n.reserved.as_ref().map(|h| format!(" (held by {h})")).unwrap_or_default();
        if !n.groups.is_empty() {
            holder.push_str(&format!(", pooled: {}", n.groups.join(", ")));
        }
        match &n.label {
            Some(label) if *label != n.name => writeln!(
                out,
                "  {label:<16} {:<9} {} of {} models ready, {} in flight{here}{holder}  {}",
                state, n.ready, n.models, n.in_flight, n.name
            )?,
            _ => writeln!(out, "  {:<24} {:<9} {} of {} models ready, {} in flight{here}{holder}", n.name, state, n.ready, n.models, n.in_flight)?,
        }
    }
    Ok(())
}

impl Cmd {
    /// Commands that only talk to the running node (or read its state), so with no node in the
    /// default directory they may follow the system service's (`follow_system_service`).
    /// `setup`, `pool`, `service`, `update` and the like never do: they would act on another node.
    fn uses_the_running_node(&self) -> bool {
        matches!(
            self,
            Cmd::Status { .. }
                | Cmd::Models { cmd: None }
                | Cmd::Load { .. }
                | Cmd::Unload { .. }
                | Cmd::Nodes
                | Cmd::Drain { .. }
                | Cmd::Chat { .. }
                | Cmd::Transcribe(_)
                | Cmd::Speak(_)
                | Cmd::Voice { .. }
                | Cmd::Group { .. }
        )
    }
}

/// With no node in the default directory (no `--home`, no `YMIR_HOME`, no node.toml there) and a
/// system service installed: its node directory when this account can use it (said on stderr),
/// else the default one, with a hint on stderr naming the directory and the account to run as.
fn follow_system_service(paths: Paths) -> Paths {
    if paths.config().exists() {
        return paths;
    }
    let Some((home, user)) = ymir_core::service::system_service_home() else { return paths };
    let sys = Paths::new(&home);
    if !sys.config().exists() && !home.exists() {
        return paths;
    }
    // The control socket and token live in state/, private to the service's account.
    if std::fs::read_dir(sys.state()).is_ok() && std::fs::metadata(sys.config()).is_ok() {
        eprintln!("ymirctl: no node in {}; using the system service's node at {} (pass --home to choose)", paths.home.display(), home.display());
        return sys;
    }
    let who = user.map(|u| format!("sudo -u {u} ")).unwrap_or_else(|| "sudo ".into());
    eprintln!(
        "ymirctl: no node in {}; the system service's node is {} and only its account can use it: {who}ymirctl --home {} ...",
        paths.home.display(),
        home.display(),
        home.display()
    );
    paths
}

async fn nodes(paths: &Paths, out: &mut dyn Write) -> Result<()> {
    let r = control::request(&paths.socket(), &ControlRequest::Status).await?;
    let s = r.status.context(r.message.unwrap_or_else(|| "no status".into()))?;
    if s.nodes.is_empty() {
        writeln!(out, "No model nodes (this node has neither the inference nor the model role).")?;
    }
    write_nodes(out, &s.nodes)?;
    for u in &s.unjoined {
        writeln!(out, "  {:<16} not used: {}  {}", u.label.as_deref().unwrap_or(&u.name), u.reason, u.name)?;
    }
    Ok(())
}

/// The backend `--via` names: each node over Weirdnet, or the loopback bridge.
async fn bench_backend(paths: &Paths, via: bench::Via, hints: &[String]) -> Result<Box<dyn bench::Backend>> {
    let cfg = load_cfg(paths)?;
    Ok(match via {
        bench::Via::Bridge => Box::new(bench::BridgeBackend(bridge(paths).await?)),
        bench::Via::Weirdnet => {
            let direct = ymir_core::direct::Direct::start(&cfg, paths, hints, std::time::Duration::from_secs(15))
                .await
                .context("could not reach Weirdnet as this device (use `--via bridge` to go through the local ymird instead)")?;
            Box::new(bench::DirectBackend { direct })
        }
    })
}

async fn bench_cmd(paths: &Paths, cmd: bench::BenchCmd, out: &mut dyn Write) -> Result<()> {
    match cmd.sub {
        Some(bench::BenchSub::Compare(a)) => bench::compare(&a, out),
        Some(bench::BenchSub::Hints(h)) => match h.action {
            bench::HintsAction::Add => {
                let mut text = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)?;
                let n = bench::hints::add(&bench::hints::default_file(paths), &text)?;
                writeln!(out, "Saved {n} new address{} in {}.", if n == 1 { "" } else { "es" }, bench::hints::default_file(paths).display())?;
                Ok(())
            }
            bench::HintsAction::List => {
                for a in bench::hints::resolve(paths, &[])? {
                    writeln!(out, "{a}")?;
                }
                Ok(())
            }
        },
        Some(bench::BenchSub::List(a)) => {
            let backend = bench_backend(paths, a.via, &bench::hints::resolve(paths, &a.hint)?).await?;
            bench::list(backend.as_ref(), a.real_names, out).await
        }
        None => {
            let backend = bench_backend(paths, cmd.run.via, &bench::hints::resolve(paths, &cmd.run.hint)?).await?;
            bench::run(backend.as_ref(), &cmd.run, out, &mut std::io::stderr()).await.map(|_| ())
        }
    }
}

pub(crate) async fn bridge(paths: &Paths) -> Result<BridgeClient> {
    let cfg = load_cfg(paths)?;
    let mut client = BridgeClient::for_node(paths, &cfg)?;
    // The running daemon knows the real port (it may differ from node.toml when that says 0).
    if let Ok(r) = control::request(&paths.socket(), &ControlRequest::Status).await
        && let Some(StatusReport { bridge_port: Some(port), .. }) = r.status
    {
        client = BridgeClient::new(port, ymir_core::token::load(paths)?.unwrap_or_default());
    }
    Ok(client)
}

async fn models(paths: &Paths, out: &mut dyn Write) -> Result<()> {
    let v = bridge(paths).await?.models().await?;
    for m in v["data"].as_array().into_iter().flatten() {
        writeln!(out, "{}", pool_line(m))?;
    }
    Ok(())
}

/// One `ymirctl models` line for a `/v1/models` entry: id, purpose, state, and where it came
/// from with its license when the pool knows (`upload, MIT`; U8).
fn pool_line(m: &serde_json::Value) -> String {
    let w = &m["weirdnet"];
    let ready = match w["state"].as_str() {
        Some("warm") => "ready",
        Some("busy") => "ready (busy)",
        Some("loading") => "loading",
        _ => "on disk",
    };
    let from: Vec<&str> = [w["origin"].as_str(), w["license"].as_str()].into_iter().flatten().collect();
    let line = format!("{:<24} {:<10} {:<13} {}", m["id"].as_str().unwrap_or("?"), w["purpose"].as_str().unwrap_or(""), ready, from.join(", "));
    line.trim_end().to_string()
}

async fn for_training(paths: &Paths) -> Result<Vec<ymir_core::context::RawConversation>> {
    let r = control::request(&paths.socket(), &ControlRequest::ContextForTraining).await?;
    if !r.ok {
        bail!("{}", r.message.unwrap_or_default());
    }
    Ok(r.training)
}

async fn context_cmd(paths: &Paths, out: &mut dyn Write, cmd: ContextCmd) -> Result<()> {
    use ymir_core::convexport;
    let req = match cmd {
        ContextCmd::Export { training: _, keep_system, redact, out: path } => {
            let all = for_training(paths).await?;
            let m = convexport::export(&all, &convexport::Rules { keep_system, redact }, &path)?;
            writeln!(
                out,
                "{} of {} conversation(s) marked for training written to {} ({} turns, {} redaction(s)); manifest {}",
                m.conversations_exported,
                m.conversations_flagged,
                path.display(),
                m.turns_exported,
                m.redactions,
                convexport::manifest_path(&path).display()
            )?;
            let d = &m.dropped;
            writeln!(
                out,
                "stripped: {} system, {} tool, {} attachment(s), {} reasoning; cut at {} incomplete and {} stand-in answer(s), {} message(s) after a cut",
                d.system, d.tool, d.attachments, d.reasoning, d.incomplete, d.standin, d.after_cut
            )?;
            return Ok(());
        }
        ContextCmd::Withdrawn { manifest } => {
            let earlier: convexport::Manifest =
                serde_json::from_slice(&std::fs::read(&manifest).with_context(|| format!("reading {}", manifest.display()))?)
                    .with_context(|| format!("{} is not a conversation export manifest", manifest.display()))?;
            if earlier.format != convexport::FORMAT {
                bail!("{} is a `{}` manifest, not `{}`", manifest.display(), earlier.format, convexport::FORMAT);
            }
            let gone = convexport::withdrawn(&earlier, &for_training(paths).await?);
            for id in &gone {
                writeln!(out, "{id}")?;
            }
            writeln!(out, "# {} of {} conversation(s) in that export are no longer for training", gone.len(), earlier.conversations.len())?;
            return Ok(());
        }
        ContextCmd::Train { conversation, off } => ControlRequest::ContextTrain { conversation, on: !off },
        ContextCmd::Show { conversation } => ControlRequest::ContextShow { conversation },
        ContextCmd::Add { conversation, text, role } => ControlRequest::ContextAdd { conversation, role, text },
        ContextCmd::Ask { conversation, text, model } => ControlRequest::Chat { conversation, text, model },
        ContextCmd::Delete { conversation } => ControlRequest::ContextDelete { conversation },
    };
    let r = control::request(&paths.socket(), &req).await?;
    let msg = r.message.clone().unwrap_or_default();
    if !r.ok {
        bail!("{msg}");
    }
    if let Some(c) = r.chat {
        writeln!(out, "{}", c.text)?;
        let moved = if c.resumes > 0 { format!(", moved {} time(s) mid-answer", c.resumes) } else { String::new() };
        writeln!(out, "# {} via {}{moved}", c.model, c.node)?;
        for step in &c.path {
            writeln!(out, "#   {step}")?;
        }
    } else if !r.conversations.is_empty() {
        for c in r.conversations {
            let train = if c.training { "  [training]" } else { "" };
            writeln!(out, "{}  {}  ({} messages){train}", c.id, if c.title.is_empty() { "-" } else { &c.title }, c.messages.len())?;
            for (role, text) in c.messages {
                writeln!(out, "  {role}: {text}")?;
            }
        }
    } else {
        writeln!(out, "{msg}")?;
    }
    Ok(())
}

async fn admin(paths: &Paths, out: &mut dyn Write, req: ControlRequest) -> Result<()> {
    let r = control::request(&paths.socket(), &req).await?;
    let msg = r.message.unwrap_or_default();
    if !r.ok {
        bail!("{msg}");
    }
    writeln!(out, "{msg}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn chat(
    paths: &Paths,
    out: &mut dyn Write,
    input: &mut dyn BufRead,
    model: Option<String>,
    system: Option<String>,
    temperature: Option<f64>,
    max_tokens: Option<u64>,
    wait: bool,
    adapter_scale: Option<f32>,
    prompt: Vec<String>,
) -> Result<()> {
    let text = if prompt == ["-"] {
        let mut s = String::new();
        input.read_to_string(&mut s)?;
        s
    } else {
        prompt.join(" ")
    };
    let mut messages = Vec::new();
    if let Some(s) = system {
        messages.push(json!({"role": "system", "content": s}));
    }
    messages.push(json!({"role": "user", "content": text}));
    let mut extra = serde_json::Map::new();
    if let Some(t) = temperature {
        extra.insert("temperature".into(), Value::from(t));
    }
    if let Some(n) = max_tokens {
        extra.insert("max_tokens".into(), Value::from(n));
    }
    if wait {
        extra.insert("wait_for_model".into(), Value::Bool(true));
    }
    if let Some(s) = adapter_scale {
        extra.insert("adapter_scale".into(), Value::from(s));
    }
    let client = bridge(paths).await?;
    let mut io_err = None;
    let outcome = client
        .chat_stream(model.as_deref(), messages, extra, |t| {
            if let Err(e) = out.write_all(t.as_bytes()).and_then(|_| out.flush()) {
                io_err.get_or_insert(e);
            }
        })
        .await?;
    if let Some(e) = io_err {
        return Err(e.into());
    }
    writeln!(out)?;
    if outcome.cache_hit {
        writeln!(out, "(cached)")?;
    }
    if let Some(s) = &outcome.standin {
        writeln!(out, "(answered by the stand-in {s} while the model loads)")?;
    }
    Ok(())
}

fn update_cmd(paths: &Paths, out: &mut dyn Write, cmd: UpdateCmd) -> Result<()> {
    use ymir_core::update::Updater;
    let now = weirdnet_update::Timestamp::now();
    if let UpdateCmd::SignBundle { dir, key, root, pin, version, seq, os, arch, notes, valid_days } = cmd {
        use ymir_core::update_publish as p;
        let version = semver::Version::parse(version.as_deref().unwrap_or(env!("CARGO_PKG_VERSION")))?;
        let seq = match seq {
            Some(s) => s,
            None => p::seq_for(&version)?,
        };
        let spec = p::BundleSpec { version, seq, platform: p::platform(&os)?, arch: p::arch(&arch)?, notes, valid_secs: valid_days * 86_400 };
        let k = p::read_key(&key)?;
        let root_env = std::fs::read(&root).with_context(|| format!("reading {}", root.display()))?;
        let s = p::sign_bundle(&dir, &k, &root_env, pin.as_deref(), &spec, now)?;
        writeln!(out, "signed {} {} ({} files, {} bytes) for {os}/{arch} under root {}", s.update_id, spec.version, s.files, s.bytes, s.pin)?;
        return Ok(());
    }
    let mut u = Updater::open(paths, now)?;
    match cmd {
        UpdateCmd::Trust { pin, root } => {
            u.trust(&pin, &std::fs::read(&root).with_context(|| format!("reading {}", root.display()))?, now)?;
            writeln!(out, "pinned: updates must chain to {pin}")?;
            let exe = std::env::current_exe().unwrap_or_default();
            if let Some(pm) = ymir_core::autoupdate::package_manager(&exe) {
                writeln!(out, "note: {}", ymir_core::autoupdate::package_note(&pm, &exe))?;
                if pm == "pacman" {
                    writeln!(
                        out,
                        "      Arch: `sudo ymirctl update setup-taur`, then [update] source = \"taur\" in node.toml, updates this install from TAUR (signed packages only)"
                    )?;
                }
            }
        }
        UpdateCmd::Stage { bundle } => {
            let running = semver::Version::parse(env!("CARGO_PKG_VERSION"))?;
            let v = u.stage(&bundle, &running, now)?;
            writeln!(out, "staged {} {}; it runs on trial at the next start", v.manifest.update_id, v.manifest.version)?;
        }
        UpdateCmd::Fetch { source, announcement } => {
            let running = semver::Version::parse(env!("CARGO_PKG_VERSION"))?;
            let mut announced = None;
            let mut source = source;
            if let Some(file) = &announcement {
                let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
                let Some(a) = u.check_announcement(&bytes, now)? else {
                    writeln!(out, "nothing new: that announcement is not newer than the update already taken")?;
                    return Ok(());
                };
                writeln!(out, "announced: {} (seq {}){}", a.update_id, a.seq, if a.security { ", a security update" } else { "" })?;
                if source.is_none() {
                    source = a.sources.iter().find(|s| s.starts_with("https://")).cloned();
                }
                announced = Some(a.manifest_hash);
            }
            let source =
                source.ok_or_else(|| anyhow::anyhow!("name a source: an https:// URL or a directory (the announcement has no https:// source)"))?;
            let src = crate::update_fetch::source(&source)?;
            let f = u.fetch(src.as_ref(), announced.as_ref(), &running, now)?;
            writeln!(
                out,
                "fetched {} files ({} bytes) from {}; staged {} {}; it runs on trial at the next start",
                f.files,
                f.bytes,
                src.describe(),
                f.update.manifest.update_id,
                f.update.manifest.version
            )?;
        }
        UpdateCmd::SignBundle { .. } => unreachable!("handled before the updater opens"),
        UpdateCmd::Watch { .. } => bail!("`update watch` runs in the async dispatcher"),
        UpdateCmd::Check { .. } | UpdateCmd::Now { .. } | UpdateCmd::Pool { .. } | UpdateCmd::SetupTaur { .. } | UpdateCmd::TaurApply => {
            bail!("this update command runs in the async dispatcher")
        }
        UpdateCmd::Status => {
            let s = u.status();
            writeln!(out, "running: {}", env!("CARGO_PKG_VERSION"))?;
            update_cli::status_lines(paths, out)?;
            writeln!(out, "root: {}", if s.trusted { "pinned" } else { "not pinned" })?;
            writeln!(out, "good release: {}", s.good.as_deref().unwrap_or("none (the installed binary)"))?;
            writeln!(out, "health: {:?}", s.health)?;
            if !s.bad.is_empty() {
                writeln!(out, "marked bad: {}", s.bad.join(", "))?;
            }
            let cfg = NodeConfig::load(&paths.config()).map(|c| c.update).unwrap_or_default();
            writeln!(
                out,
                "self-update: {}",
                if cfg.auto { format!("on, every {} from {}", cfg.interval, cfg.feed) } else { "off ([update] auto = false)".into() }
            )?;
            if let Some(c) = ymir_core::autoupdate::last_check(paths) {
                let ago = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0).saturating_sub(c.at);
                writeln!(out, "last check: {} ({}m ago)", c.result, ago / 60)?;
            }
        }
        UpdateCmd::Boot { exec, installed, args } => {
            drop(u);
            update_cli::boot(paths, out, exec, installed, args)?;
        }
    }
    Ok(())
}

/// The teacher's license and where it came from: `--license` (the operator), `--license-from`
/// (the Hub repo's model card), or the pool's catalog.
async fn teacher_license(paths: &Paths, out: &mut dyn Write, teacher: &str, license: Option<String>, from: Option<&str>) -> Result<(String, String)> {
    if let Some(l) = license {
        return Ok((l, "operator".into()));
    }
    if let Some(repo) = from {
        // The token goes to the public Hub only, never to a mirror (as for downloads).
        let hub_url = weirdnet_model::ModelStore::from_env().hub().to_string();
        let token = ymir_core::models::find_hf_token(&paths.state()).map(|(t, _)| t).filter(|_| hub_url == weirdnet_model::store::HUB);
        let repo_s = repo.to_string();
        let l = tokio::task::spawn_blocking(move || models::hub::MlxHub::new(&hub_url, token).license(&repo_s)).await??;
        let Some(l) = l else { bail!("{repo}'s model card states no license; give it with --license (or `unknown` with --allow-unknown-license)") };
        writeln!(out, "Teacher license: {l} (from {repo}'s model card on the Hub)")?;
        return Ok((l, format!("hub:{repo}")));
    }
    let models = bridge(paths).await?.models().await.ok();
    if let Some((l, origin)) = models.as_ref().and_then(|m| ymir_core::dataset::catalog_license(m, teacher)) {
        let via = origin.map(|o| format!(", {o}")).unwrap_or_default();
        writeln!(out, "Teacher license: {l} (the pool's catalog{via})")?;
        return Ok((l, "pool".into()));
    }
    bail!(
        "--jsonl needs the teacher's license (some forbid training on outputs) and the pool doesn't know `{teacher}`'s: give --license, or --license-from OWNER/NAME to read it from the Hub repo's model card; `--license unknown` with --allow-unknown-license"
    )
}

#[allow(clippy::too_many_arguments)]
async fn batch_jsonl(
    paths: &Paths,
    out: &mut dyn Write,
    file: String,
    model: Option<String>,
    concurrency: Option<usize>,
    retries: Option<u32>,
    a: BatchJsonlArgs,
) -> Result<()> {
    use ymir_core::batch::CacheMode;
    use ymir_core::dataset::{Generate, RowDefaults};
    if file == "-" {
        bail!("--jsonl reads a file, not stdin (its hash goes in the manifest)");
    }
    let Some(teacher) = model else { bail!("--jsonl needs --model: the teacher model") };
    let Some(output) = a.out else { bail!("--jsonl needs --out FILE") };
    let (license, license_source) = teacher_license(paths, out, &teacher, a.license, a.license_from.as_deref()).await?;
    let g = Generate {
        input: PathBuf::from(file),
        output,
        teacher,
        license,
        license_source,
        allow_unknown_license: a.allow_unknown_license,
        defaults: RowDefaults { system: a.system, temperature: a.temperature, top_p: a.top_p, max_tokens: a.max_tokens, seed: a.seed },
        sources: a.sources,
        resume: a.resume,
        concurrency,
        retries,
        cache: match a.cache.unwrap_or(CacheArg::Bypass) {
            CacheArg::Use => CacheMode::Use,
            CacheArg::Bypass => CacheMode::Bypass,
            CacheArg::Refresh => CacheMode::Refresh,
        },
    };
    let s = ymir_core::dataset::generate(&paths.socket(), &g, &mut |done, total| {
        if total > 0 {
            eprintln!("{done}/{total} rows");
        }
    })
    .await?;
    let m = &s.manifest;
    writeln!(
        out,
        "{} sent, {} skipped (already answered); {} of {} rows answered, {} usable, {} failed, {} from the cache, {} by a stand-in",
        s.sent, s.skipped, m.rows_answered, m.rows_in_input, m.rows_usable, m.rows_failed, m.cache_hits, m.standins
    )?;
    writeln!(out, "manifest: {}", s.manifest_path.display())?;
    Ok(())
}

#[cfg(test)]
mod pool_line_tests {
    use serde_json::json;

    #[test]
    fn a_pool_line_says_where_a_model_came_from_when_known() {
        let up = json!({"id": "tuned", "weirdnet": {"purpose": "chat", "state": "warm", "origin": "upload", "license": "MIT"}});
        assert_eq!(super::pool_line(&up), format!("{:<24} {:<10} {:<13} upload, MIT", "tuned", "chat", "ready"));
        let hub = json!({"id": "qwen", "weirdnet": {"purpose": "chat", "state": "loadable", "origin": "hub", "license": null}});
        assert!(super::pool_line(&hub).ends_with("on disk       hub"), "{}", super::pool_line(&hub));
        let old = json!({"id": "e", "weirdnet": {"purpose": "embedding", "state": "warm"}});
        assert_eq!(super::pool_line(&old), format!("{:<24} {:<10} ready", "e", "embedding"));
    }
}
