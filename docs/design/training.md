# Training and fine-tuning around Ymir: implementation plan

Status: plan, updated 2026-12-14. P1 is built (`ymirctl batch --jsonl` and `ymirctl eval`, the teacher
license from the Hub or the pool catalog, and seed prompts from sources, 2026-11-25); only a synced job record is left. P4a (LoRA adapters on a loaded
base) is built. P2 (consented conversation export) is built on the Ymir side. P3a (one run on one node) is built and
tested against a mock trainer; no real run has been made. P4b (versioned rollout, canary and rollback) is built and
tested against mock models. P3b is built (checkpoints, trainer interface 2, resumable jobs), and its job record is synced:
`ymird` keeps it on `weirdnet-agent` 0.5.14's `jobs` board whenever it is on Weirdnet, and moves datasets and checkpoints between
nodes over `/ymir/blobs/1`; like P3a it is tested against a mock trainer only. This document turns the four training proposals in the
white paper's "Training and fine-tuning (proposal)" section
([`docs/whitepaper/sections/10-training.tex`](../whitepaper/sections/10-training.tex)) into work items, maps each onto the modules
that exist today, and sets the order. The order below was confirmed by the project lead on 2026-11-22, and
m3talsmith answered the open questions the same day (see "Decisions").

Multi-node training (decided 2026-12-14: an external PyTorch trainer behind a trainer protocol; single-node training
stays on `llama-finetune`) is a draft: see [External PyTorch trainer](#external-pytorch-trainer-trainer-protocol-3).

Ymir is designed by m3talsmith and published by [Weird Brains LLC](https://weirdbrains.com).

## Ground rules this plan keeps

- **Training stays out of Ymir.** [DESIGN.md](../DESIGN.md#non-goals) says Ymir feeds, schedules and serves a
  separate trainer, and does not train models itself. Ymir supplies data generation, evals, serving and (later)
  scheduling a job onto a node; the trainer is a separate program that Ymir starts or talks to: upstream
  llama.cpp's full fine-tuning plus a step that extracts a LoRA adapter, pinned to one build (decision 1).
- **One GPU per run.** Multi-machine training over Weirdnet spends most of its time waiting on the network
  (white paper, "Why training stays on one machine or a private link"). Every slice below trains on one node.
  Two-node data-parallel LoRA on a private link is listed last, as optional.
- **Generic code goes to Weirdnet, through the Weirdnet lead.** [AGENTS.md](../../AGENTS.md): job records,
  sync schemas, engine adapters, routing and model download are `weirdnet-*` concerns. This repo never edits a
  `weirdnet-*` crate; each item that needs one is listed under "Needed from Weirdnet" and sent to the lead.
- **Inference nodes serve live traffic.** Any training run, and any large generation or eval run, on an
  inference or model node that serves the pool needs the project lead's OK for that run first. Development and
  tests use `YMIR_HOME` in a temp directory, mock engines and no real models, as every other test here does.
- **Licenses.** A teacher model's license decides whether its outputs may train another model. Every dataset
  carries the teacher's model id and license, and the tools refuse to start a run whose teacher license is
  unknown unless the operator overrides it explicitly.

## What exists today

| Piece | Where | Use for training |
|---|---|---|
| Loopback OpenAI bridge (`weirdnet-openai`) | `ymird`, `127.0.0.1:8484` | Any OpenAI client can generate data and run evals now (white paper listing). |
| `ymirctl batch` | [`crates/ymir-core/src/batch.rs`](../../crates/ymir-core/src/batch.rs), `crates/ymirctl/src/lib.rs` | Fans prompts over the pool at `batch` priority with retries by job id. Input is one plain prompt per line; output is tab-separated text. No system prompt, sampling, seed, JSONL, resume or synced job record. |
| `ymirctl bench` | [`crates/ymirctl/src/bench/`](../../crates/ymirctl/src/bench/mod.rs) | Deterministic scoring (exact, numbers, JSON, lines, sandboxed code) at temperature 0 with per-request seeds and nonces; per node and model. The scorers are the start of an eval harness. |
| Context store | [`crates/ymir-core/src/context.rs`](../../crates/ymir-core/src/context.rs) | Conversations as sealed `weirdnet-sync` records (`{conversation}/meta`, `{conversation}/m/...`), shared with Bragi. Destined for `weirdnet-agent`'s `context` module. No training flag. |
| Fairness and priorities | DESIGN.md, ["Fairness and priorities"](../DESIGN.md#fairness-and-priorities) | `interactive` > `batch` > `background`, deficit round robin per device, so generation does not starve chat. |
| Drain, load, unload | `ymir-core` control and coordinator | Free a node's GPU by hand before a run. |
| `ymirctl models pull --node ... --serve` | [`crates/ymir-core/src/models.rs`](../../crates/ymir-core/src/models.rs), `crates/ymirctl/src/models/` | Rolls a merged fine-tune (GGUF) onto any node without a restart. |
| `LocalModel.args` | [`crates/ymir-core/src/config.rs`](../../crates/ymir-core/src/config.rs) | Extra engine arguments, so `--lora FILE` on llama-server works today by hand; nothing in the catalog knows about it. |

## The proposals

### P1. Data generation, distillation and evals through the bridge and batch (path built, use proposed)

**Status (2026-11-22).** First slice built: `ymirctl batch --jsonl` (rows with system prompt, sampling and seed;
wait-for-model; `usable`, `cache_hit` and `standin` per row; manifest with the operator's license; a sources
manifest with each source's license; `--resume`) and `ymirctl eval` (bench scorers, optional judge). The cache mode is on
the wire (`weirdnet-agent` 0.5.1: batch generation and evals send `bypass` with `wait_for_model`, and the
coordinator honours it), and answer-cache entries are keyed on the weights revision where a node reports one.
Left: the synced job record.

**Teacher license and seed prompts (2026-11-25).** Without `--license`, `batch --jsonl` takes the teacher's license
from `--license-from OWNER/NAME` (the Hub repo's model card: `cardData.license`, `license_name` for `other`, else a
`license:` tag; `license_source` `hub:OWNER/NAME`) or from the pool catalog's `weirdnet.license` for the teacher (from
its node's provenance records; `license_source` `pool`), and still refuses when neither knows it. `--license` stays
the operator's (`operator`). `ymirctl train seed questions --sources FILE --texts DIR --out Q.jsonl` cuts each
source's text (`DIR/ID.txt` or `.md`, fetched by the operator) into excerpts at paragraph breaks and writes one row per
excerpt asking the teacher for questions it answers; after `batch --jsonl` over those rows, `train seed prompts
ANSWERS --out PROMPTS.jsonl` turns the `Question:` lines of the usable answers into stand-alone prompt rows that keep
their source (duplicates dropped), ready for the dataset run (`ymir_core::seed`).

**Scope.** A teacher model in the pool answers or labels a file of prompts; the answers become a dataset for a
student. The same path scores a candidate model on held-out prompts, optionally with a second model as judge.

**Work (Ymir side).**
- `ymirctl batch --jsonl`: input rows of `{"id", "messages" | "prompt", "system", "temperature", "seed",
  "max_tokens", "response_format"}`; output rows of `{"id", "messages", "completion", "model", "node",
  "attempts", "usage"}`. Plain-text mode stays as it is.
- Teacher integrity: generation requests set `wait_for_model` (never accept a stand-in's answer as teacher
  data), skip the answer cache (`weirdnet-semcache` would otherwise return near-duplicates for similar
  prompts), and record the model that actually answered. Rows answered by any other model are marked and
  excluded by default.
- `--resume OUT.jsonl`: skip rows whose id is already in the output, so a long run survives the submitting
  machine stopping (a stopgap until the synced job record exists).
- A dataset manifest next to the output: teacher model id and revision, license as reported by the Hub,
  prompt file hash, row counts, date. Written by `ymirctl`, read by the trainer.
- `ymirctl eval`: held-out JSONL with expected answers, scored with the `bench` scorers (moved into a shared
  module, not copied); optional `--judge MODEL` with a fixed rubric prompt; a report comparing two models or
  two versions, with the same seeds for both.

**Dependencies.** None on other proposals. Code: `ymir-core::batch`, `ymirctl` batch and bench, `weirdnet-agent`
infer/2 (`Request.seed`, `sampling`, `response_format`, `wait_for_model` exist in 0.5).

**Needed from Weirdnet.** Skipping the answer cache over infer/2: done (`Request::cache`, `weirdnet-agent`
0.5.1; `weirdnet-semcache` 0.2.1 `get_rev`/`put_rev`; `weirdnet-openai` 0.2.1 `cache` / `x-weirdnet-cache`). Later: the synced job record
for batch hand-off, which replaces `--resume`: `weirdnet-agent`'s `jobs` board exists and training jobs use it (P3b), but batch
doesn't yet.

**Data and compute.** Seed prompts from the operator. Compute is the existing pool at `batch` priority; no new
hardware. Thousands of prompts are an overnight job on a few nodes.

**Risks.** Teacher licenses (several open-weight licenses restrict training on outputs). Teacher errors become
student errors, so the eval set must be held out and never generated by the same run. A large run still loads
the live pool; runs over a few hundred prompts against serving nodes wait for the lead's OK. LLM judges are
biased toward their own family; report judge and deterministic scores separately.

### P2. Training data from synced conversations, with consent (Ymir side built)

**Status (2026-11-24).** Built in Ymir: the `{conversation}/train` record (`ymir_core::context::Train`, in the
interim context module, the same record Bragi writes, since `weirdnet-agent` has no `context` module yet), `ymirctl
context train ID [--off]`, `context export --training OUT.jsonl [--keep-system] [--redact REGEX]...` with the strip
rules below, an owner-only output and a `ymir-conversations/1` manifest, and `context withdrawn MANIFEST`. See
[DESIGN.md](../DESIGN.md#training-data-from-conversations-with-consent-training-plan-p2). Bragi's per-chat toggle
writes the same record in every shell (Bragi main, 2026-11-24).

**Scope.** A trainer running on one of the user's linked devices exports only the conversations the user has
marked for training, with chosen parts stripped, as a dataset. Model nodes never hold conversations, and
nothing leaves the user's devices.

**Work.**
- A per-conversation opt-in flag. Keep it in its own last-writer-wins record (`{conversation}/train`), not in
  `meta`: `meta` is one register, so an older client that rewrites the title without knowing the field would
  silently clear the flag. Absent means "not for training"; the default is off and never inferred.
- `ymirctl context export --training OUT.jsonl`: reads the local replica, takes flagged, non-deleted
  conversations, applies strip rules (drop system prompts, drop tool results, drop attachments, redact by
  pattern), and writes chat-format JSONL plus the same manifest as P1 (with conversation ids and record
  times, so a later export can honour a withdrawn flag or a deletion).
- Bragi: a toggle per conversation, in both shells (a Bragi change, coordinated with its owner).

**Dependencies.** Independent of P1, but shares P1's manifest and JSONL format. Code: `ymir-core::context`,
`membership` (`CONTEXT_TYPE`), Bragi's `bragi-core`.

**Needed from Weirdnet.** The context schema is generic and is moving to `weirdnet-agent`'s `context` module;
the training flag record should be added there (or agreed with the lead before Ymir adds it to the interim
module), so Bragi and Ymir read the same record.

**Data and compute.** Only what the user marks. Export is local disk I/O; no GPU.

**Risks.** Privacy is the whole risk: an export is a copy outside the encrypted store, so it is written with
owner-only permissions, never synced, never logged, and the tool prints counts, not content. Withdrawing
consent cannot recall a dataset already used; the manifest makes it possible to rebuild without it. Bridge
conversations are kept 24 hours, so most chats worth training on are Bragi chats.

### P3. Fine-tuning as a pool job (proposal)

**Scope.** A LoRA or QLoRA run on one capable GPU node at background priority, with serving paused or moved off
that node, checkpoints synced, and resume on another capable node if the first goes down.

**Status (2026-11-24).** P3a is built: `ymirctl train run | reserve | release | check | list`
([`crates/ymir-core/src/train.rs`](../../crates/ymir-core/src/train.rs), `crates/ymirctl/src/train.rs`) on
`weirdnet-backends` 0.4.3's node reservation. It is tested end to end against the mock trainer
(`ymir-mock-trainer`, [`crates/ymir-testkit/tests/p3a.rs`](../../crates/ymir-testkit/tests/p3a.rs)), with no real
node or model. The llama.cpp trainer that speaks the interface below is
[`scripts/trainer.py`](../../scripts/trainer.py) (see "The llama.cpp trainer"), tested against a fake
`llama-finetune`. `train run --node X` (option C, 2026-11-24) starts a run on another of the owner's model nodes
from any linked device, app-only ones included, over Ymir's own Weirdnet protocol `/ymir/train/1`
([`crates/ymir-core/src/train_net.rs`](../../crates/ymir-core/src/train_net.rs),
[`crates/ymir-testkit/tests/p3a_remote.rs`](../../crates/ymir-testkit/tests/p3a_remote.rs)); see "Runs on another
node" below. Left: a real run on a node the lead clears.

**Runs on another node (P3a, option C).** Built only on published crates (`weirdnet-net` 0.8.2's
`accept_streams`/`open_stream`, `weirdnet-agent` 0.5.2's channels and `RosterAuth`); no `weirdnet-backends` node/1
command was added, since it has none for jobs. `ymirctl` asks its own `ymird`, which finds the node on the roster
(a label or peer id) and sends the dataset and its manifest inline (up to 24 MiB) with the run's settings,
presenting this device's certificate. The node's `ymird` serves `/ymir/train/1` only with `[train] remote = true`
(off by default), to the owner's linked, unrevoked devices, narrowed by `[train] callers` (peer ids). It runs the
same `train::run` in process, so the run reserves the node through that `ymird` like a local run, and streams the
run's lines back. Closing the stream (Ctrl-C) cancels the run and frees the GPU. node.toml is never edited over the
network: `--add` is refused with `--node`, `--from` names a GGUF inside the node's models directory, and the
adapter is served with `ymirctl models adapter serve ID --base BASE --node X`. One run per node at a time (the run's
lock). The run lives as long as the caller's stream; a run that outlives the caller and can be carried on by another
node is a P3b job (`train run --job`, below), whose record is synced across devices.

What a run does: checks the trainer's interface and its build against `[train] build`, and refuses any other. It
takes only a dataset with its manifest (P1's `ymir-dataset/1`, whose teacher license must be known unless
`--allow-unknown-license`, or P2's `ymir-conversations/1`, whose hash must match), and writes the usable rows as
chat JSONL. It holds the node's GPU: a lock file `ymird` honours at start, and, while `ymird` runs, a reservation that
unloads its models and places nothing there, refused when the node is the only one serving a loaded model unless
`--force`. Then it runs `train` and `extract-lora`, imports the adapter through the upload path
([model-upload.md](model-upload.md), U5, 2026-11-24) into `models_dir/adapters/ID/ID.gguf` with a `provenance.json`
(origin `train`: base, dataset record, trainer and run) and `adapter.json` beside it, writes `run.json` (dataset,
license, hyperparameters, trainer build, steps, loss, adapter hash and revision) and drops the full model unless
`--keep-full`. With `--add` it puts the adapter in node.toml with its content revision (`sha256:` and 16 hex digits,
the same an upload of the file gives; runs before 2026-11-24 used the run id) and the base's revision and
quantisation. `ymirctl models upload --from-run RUN_DIR` takes a run's adapter with that record on another node. A failed or cancelled run (Ctrl-C sends the trainer SIGTERM) releases the GPU too.

**Trainer interface (version 1).** `TRAINER version` prints `{"interface": 1, "engine": "llama.cpp", "build":
"bNNNN"}`. `TRAINER train --base BASE.gguf --data DATA.jsonl --config CONFIG.json --out FULL.gguf` fine-tunes
(`CONFIG.json`: `epochs`, `learning_rate`, `context`, `batch`, `seed`, `rank`), and `TRAINER extract-lora --base
BASE.gguf --tuned FULL.gguf --rank N --out ADAPTER.gguf` writes the adapter. Both print JSON lines on stdout
(`progress` with `step`, `steps`, `loss`; `log`; `done`; `error` with `message`); exit 0 with the output file is
success. `[train]` in node.toml names the `trainer`, its `build`, an optional `work_dir` (the full model is as large as
the base) and `env` for it.

**The llama.cpp trainer** ([`scripts/trainer.py`](../../scripts/trainer.py), 2026-11-24). It is pinned to the engine's
build ([`packaging/engines/llama.cpp.toml`](../../packaging/engines/llama.cpp.toml), b12628) and refuses any other;
`version` reports the build `llama-finetune --version` prints, so Ymir's check sees the real one.
- `train` runs upstream `llama-finetune` on an F32 GGUF base (upstream trains F32 models only, so a quantised served
  model trains from an F32 copy with `--from`). Each conversation is rendered with the base's chat template (jinja2)
  into one text, written 0600 next to the output and removed afterwards. Upstream tokenizes that text as a whole,
  in sequences of `context` tokens with half-overlap, and trains on every token, prompts included; `-c`, `-b` and
  `-ub` are all `context` (`n_ctx % n_batch == 0`), so `batch` is not used. GPU layers: `YMIR_TRAINER_NGL`
  (default all), flash attention off (it has no backward pass). Upstream's progress bars become `progress` events
  over all epochs, and the last validation loss a `log`.
- Before training, `llama-tokenize` from the same build counts the rendered text as `llama-finetune` will tokenize
  it (2026-11-25). Upstream cuts it into windows of the trained context n (`-c` rounded up to a multiple of 256,
  as llama.cpp pads it) every n/2 tokens, `(tokens - n - 1) / (n/2)` of them, and keeps 5% back for validation,
  so one training step needs `2n + 1` tokens: 513 at context 256 or less. A shorter text is refused with its
  count and the shortfall; with less, upstream's size_t arithmetic underflows and `ggml_opt_dataset_init`
  asserts. Without `llama-tokenize` (an older `build --trainer`), that crash becomes the same refusal.
- `extract-lora` takes every `blk.*` matrix's difference between the tuned model and the base and keeps its top
  `rank` singular directions (truncated SVD): `lora_b = U·S` [out, rank], `lora_a = Vᵀ` [rank, in], the layout
  `convert_lora_to_gguf.py` writes, with `adapter.lora.alpha = rank` so llama.cpp applies it at scale 1. Matrices
  smaller than the rank are zero-padded; unchanged ones are left out; norms, embeddings and the output head stay
  the base's. It logs how much of the change the rank keeps.
- The SVD is randomized and truncated (2026-11-25): a sketch of `rank + 16` columns with 5 power iterations, in
  float32, so each matrix costs O(m·n·(rank + 16)) rather than a full SVD's O(m·n·min(m, n)); matrices whose
  smaller side is at most four sketches wide take the exact SVD. With PyTorch (a CUDA build) in the trainer's venv it
  runs on the GPU, else on the CPU, `YMIR_TRAINER_THREADS` matrices at a time (default min(4, CPUs)) with one BLAS
  thread each: OpenBLAS's own 16 threads spun on a busy machine, which was most of the first real run's 79 minutes.
  `YMIR_TRAINER_SVD` = `auto` (default), `cuda`, `cpu` or `exact` (the old full float64 SVD). On Qwen2.5-0.5B
  (168 matrices, rank 16, RTX 3060, a machine at load 30) extraction took 8 s on the CPU and 4 s on the GPU, the
  kept share the same as the exact SVD's to 0.1%.
- Upstream's release archives don't carry `llama-finetune`: `scripts/engine.py build --trainer` builds it at the
  pin. The Python side needs numpy, gguf 0.19.0 (llama.cpp's gguf-py at the pin) and jinja2
  ([`scripts/trainer-requirements.txt`](../../scripts/trainer-requirements.txt)), in a venv named by
  `YMIR_TRAINER_PYTHON`, never installed system-wide.
- Special tokens: upstream `llama-finetune` at b12628 tokenizes with `parse_special = false`, so the chat
  template's special tokens (`<|im_start|>` and the like) would train as plain text rather than as the tokens
  the model emits. Decision 7: `engine.py build --trainer` applies
  [`packaging/engines/patches/llama-finetune-parse-special.patch`](../../packaging/engines/patches/llama-finetune-parse-special.patch)
  to `examples/training/finetune.cpp` only (`parse_special = true`, and `--ymir-patches` prints
  `parse-special`), and the trainer refuses a `llama-finetune` that doesn't name it (`REQUIRED_PATCHES` in
  `trainer.py`). `trainer.py version` lists the patches next to the build. `llama-server` and `rpc-server` are
  built from unpatched sources.
- Tests: [`scripts/test_trainer.py`](../../scripts/test_trainer.py) (a fake `llama-finetune` with upstream's
  arguments, version line and progress bars, `--ymir-patches`, and the base's control tokens tokenized as specials;
  the extracted adapter reproduces a rank-2 change exactly), [`scripts/test_engine.py`](../../scripts/test_engine.py)
  (`build --trainer` applies the patch before cmake, a serving build doesn't, and the patch applies to the
  pinned upstream source) and
  [`crates/ymir-testkit/tests/p3a_llamacpp.rs`](../../crates/ymir-testkit/tests/p3a_llamacpp.rs) (`ymirctl train run`
  through the real wrapper). Linux CI runs both. No model has been trained with it.

**P3b (2026-11-25, synced 2026-11-26).** Built first on a one-node stand-in, then moved onto the synced record:
`weirdnet-agent`'s `jobs` feature (asked for on 2026-11-25 as part of 0.6.0; Ymir now runs it from `weirdnet-agent`
0.5.14, per Cargo.lock), a `JobBoard<P>` of `JobRecord<P>` over `weirdnet-sync`'s op log with majority-vote leases.
- *llama.cpp at the pin has no checkpoints.* `examples/training/finetune.cpp` at b12628 loops `llama_opt_epoch` over
  the epochs and calls `llama_model_save_to_file` once at the end; nothing saves the optimizer's state, and
  `llama_opt_epoch` doesn't shuffle. The learning rate is constant unless `-lr-min` is given (Ymir doesn't). So
  `trainer.py train --checkpoint-dir DIR` runs `llama-finetune --epochs 1` once per epoch, each from the last epoch's
  model, and each epoch trains on the same sequences in the same order as one long run would; only AdamW's moments
  start again at each epoch (`"optimizer": "reset"` in the checkpoint).
- *Trainer interface 2.* `train ... --checkpoint-dir DIR` writes `DIR/epoch-NNNN/` (the model so far and
  `checkpoint.json`: format `ymir-train-checkpoint/1`, epoch, steps, loss, seed, the sha256 of the run's data and
  config, every file's hash) and prints `{"event": "checkpoint", "dir", "epoch", "step"}`; `--resume CKPT` carries on
  after CKPT's epoch and refuses a checkpoint of other data or settings. Ymir checks each checkpoint's files before it
  keeps it, keeps only the newest in the run, and drops them when the run is done (a failed run keeps its last).
  Interface 1 trainers still run plain runs.
- *Jobs* ([`crates/ymir-core/src/train_job.rs`](../../crates/ymir-core/src/train_job.rs)). `ymirctl train run --job`
  posts a job (`ymir.train`: base and its revision, the dataset as a content-addressed bundle, settings, adapter id,
  trainer build) and runs it under a claim: a lease (60 s, renewed every 20 s) whose term fences every write, so a
  node that lost the job can't overwrite the next holder's record. Each checkpoint goes into the blob store and the
  record (its root and who holds it). The run ends the job as done, failed with a retry (after the GPU was held: a
  crash, out of memory, a lost node; up to 3 attempts, 60 s apart), failed for good (before: the job can't run here or
  anywhere), or paused (Ctrl-C, no attempt spent). If the lease is lost the run stops. `train resume JOB` claims it
  again, after [`check_resumable`]: the same trainer build (interface 2), the base at the same revision, the `--from`
  file in the models directory, the adapter id free, and `[train] resume = true` for another node's job. A lapsed
  lease can be taken over after 5 minutes, so a network blip doesn't move a multi-GB job. `train jobs` and
  `train job pause|unpause|cancel` (owner only) manage them.
- *Job stores.* `JobStore` is Ymir's interface to the record. `BoardJobStore`
  ([`crates/ymir-core/src/train_board.rs`](../../crates/ymir-core/src/train_board.rs)) implements it on the board's
  `JobBoard<TrainJob>`: each job is signed events of record type `ymir.train` in the user's op log, synced like any
  other record, and claims are majority-vote leases among devices with the job role (`ymir.model`). A model node votes on
  claims once its grant includes `ymir.train`. It is the default store: `ymird` opens the board at start whenever it is
  on Weirdnet (the device has an identity from `ymirctl pool init` or a link, and `[network] enabled`, on by
  default, isn't turned off), and `ymirctl train run --job`, `jobs`, `resume`, `job` and `status` reach it through
  `ymird`'s control socket (`ControlJobStore`, [`crates/ymir-core/src/train_jobs_ctl.rs`](../../crates/ymir-core/src/train_jobs_ctl.rs)),
  claiming as the device's peer id. `FileJobStore` (files under the train work directory, same semantics, one node)
  is the fallback when Weirdnet is off or this box's `ymird` isn't reachable. `LocalBlobs` keeps bundles on the node
  (hard links where possible); on Weirdnet `ymird` fetches a job's dataset and checkpoint from their holders over
  `/ymir/blobs/1` ([`crates/ymir-core/src/blobs_net.rs`](../../crates/ymir-core/src/blobs_net.rs)), checks them
  against their manifests, and adds itself to the checkpoint's holders on resume.
- *Taking over by itself* ([`crates/ymir-core/src/train_runner.rs`](../../crates/ymir-core/src/train_runner.rs)). With
  `[train] auto_resume = true` (off by default, set per node; other nodes' jobs also need `resume = true`), `ymird`
  watches the board (`JobBoard::watch_every`) and resumes in-process a job nobody is running: queued past its
  back-off, or running under a lease that lapsed past the job's takeover wait. `ymird` owns the claim, the
  reservation and the trainer, so nothing depends on a `ymirctl` staying up, and every check of `train resume`
  applies before the claim (base, trainer build, needs, GPU lock, sole server). To keep a node that flaps from burning
  a job's attempts: a lapse, or a new job nobody claimed, waits `auto_resume_after_secs` (default 300) more before
  this node takes it, a job this node failed waits that long again, doubled each time up to 6 hours, and the runner
  never takes a job's last attempt (left for `train resume JOB` by hand). One job at a time; stopping `ymird` stops
  the trainer and lets the claim go. A checkpoint is held by the node that wrote it until another resumes from it:
  if that node is gone for good, the job can't be carried on from it (the fetch fails and the attempt is spent).
- *Needs* ([`crates/ymir-core/src/train_needs.rs`](../../crates/ymir-core/src/train_needs.rs)). `train run --job`
  records the job's `needs`: `--needs-gpu-mb` and `--needs-disk-mb` when given, otherwise a deliberately high
  estimate from the trained file's size (llama-finetune trains the whole model in F32, then extracts the LoRA): GPU
  memory 4 times the file (weights, gradients, two AdamW moments) plus 25 percent and 1 GiB; disk 3 times the file
  plus twice the dataset and 1 GiB. A node checks them against its free GPU memory, counting what reserving it frees
  by unloading its models, and the free disk under its train work directory, in three places: `train resume` before
  it claims (`check_resumable`, with the reason), `ymird`'s claim eligibility (so the vote refuses an unfit node),
  and `ymird`'s sole-server check and the GPU lock, asked before the claim. A figure the node can't measure (no GPU
  probe) isn't checked. A busy node (GPU lock held, reservation refused) leaves the job queued and spends no
  attempt; a reservation refused after the claim anyway fails the attempt with a retry, not for good.
- *A driver that dies.* The claim lives in `ymird` (`BoardJobStore`) and renews on its own thread, while
  `ymirctl` only sends calls over the control socket. Until 2026-12-14 a killed `ymirctl` left that claim renewing
  until `ymird` stopped, and the run's reservation kept the node's models unloaded. Now `ymird` drops a claim no
  control call has touched for 3 renewal periods (3 s at least), which releases its lease so the job stalls and
  can be taken over, and it releases a run's reservation once no live process holds the run's GPU lock. `ymirctl`
  keeps the claim touched while it fetches the dataset and checkpoint.
- Tests: [`crates/ymir-testkit/tests/p3b.rs`](../../crates/ymir-testkit/tests/p3b.rs) (two node homes sharing the
  stand-in stores: a job lost after epoch 1 is refused by a node with another base revision or without `resume`,
  then carried on from epoch 1's checkpoint by one with them; Ctrl-C pauses; a run that loses its lease stops and
  writes nothing over the new holder; an interface 1 trainer can't run a job; the `ymirctl` commands), the store's
  unit tests (fencing, takeover wait, back-off, attempts, owner operations, candidates, blob hashes) and
  `scripts/test_trainer.py` (per-epoch checkpoints, resume and its refusals). On the synced board:
  [`train_board.rs`](../../crates/ymir-testkit/tests/train_board.rs) (three linked devices carry a job through
  `BoardJobStore`, with the same scenario on `FileJobStore`), p3b.rs's synced-board scenario,
  [`train_daemon.rs`](../../crates/ymir-testkit/tests/train_daemon.rs) (two `ymird`s; `train run --job` over the
  control socket), [`train_blobs.rs`](../../crates/ymir-testkit/tests/train_blobs.rs) (a resume on another machine
  that fetches the dataset and checkpoint over `/ymir/blobs/1`),
  [`train_busy.rs`](../../crates/ymir-testkit/tests/train_busy.rs) (a busy GPU leaves the job queued with no attempt spent; a
  reservation refused after the claim fails with a retry; needs that don't fit are refused before the claim),
  [`train_auto_resume.rs`](../../crates/ymir-testkit/tests/train_auto_resume.rs) (three model nodes, two opted in: when
  the one running the job goes down, an opted-in one runs it again, and the node that didn't opt in never claims) and
  [`train_dead_driver.rs`](../../crates/ymir-testkit/tests/train_dead_driver.rs) (a killed driver loses its claim and its
  reservation, and `train resume` carries the job on) and
  [`train_isolation.rs`](../../crates/ymir-testkit/tests/train_isolation.rs) (a cert-only model node takes part in the
  board but can't open sealed conversations).

**Work, in two parts.**
- **P3a, one node, no hand-off.** `ymirctl train reserve --node X` drains the node, unloads its models, and
  marks it unavailable for placement until `release` (or until the run ends); `ymirctl train run` starts the
  separate trainer there with a dataset (P1/P2 manifest), a base model already on that node, and a config;
  progress and logs stream back; the adapter is written into the node's models directory. The trainer is an
  external program (its own repo or package; see open questions), invoked with a documented interface:
  dataset path, base model path, output path, hyperparameters, a cancel signal, progress on stdout as JSON
  lines.
- **P3b, synced job record and resume.** The run's record (dataset content root, base model, config, last
  checkpoint content root) is synced, and another node with enough memory and the same base model resumes from
  the last checkpoint when the first is lost. Builds on the synced job record planned for batch hand-off.

**Dependencies.** P1 or P2 for data (or a dataset supplied by hand). P4a, to serve what it produces.

**Needed from Weirdnet.** A node reservation in the `weirdnet-backends` node protocol and supervisor: done in 0.4.3
(approved by the project lead 2026-11-24; `Supervisor::reserve`/`release`, node/1 `Reserve`/`Release`, `Capability::reserved`).
The synced job record: done (`weirdnet-agent`'s `jobs`, used from 0.5.14). Checkpoint transfer as content roots (`weirdnet-net`, exists).

**Data and compute.** QLoRA of a 7B to 8B model fits in roughly 10 to 16 GB of GPU memory; LoRA in 16-bit needs
about 20 to 24 GB; hours per run for tens of thousands of rows. Disk: the base model plus a few hundred MB of
checkpoints (an adapter is usually well under 1 percent of the model; optimizer state is larger).

**Risks.** It takes a serving node out of the pool: every run on a node that serves live traffic needs the
lead's OK, and reserve refuses a node that is the only one serving a model unless forced. The trainer's Python
and CUDA stack must not be installed system-wide without asking; ship it as a separate, pinned environment.
Resume is only correct if the data order and seeds are recorded, so P3b must checkpoint them.

### P4. Distribution, hot swap and versioned rollout (partly built)

**Status (2026-11-24).** P4a (LoRA adapters on a loaded base, llama.cpp and vLLM) is built. P4b
(versioned rollout and canaries) is built in Ymir's pool policy (decision 5) and tested against mock models; see
"P4b design" below. Pulling a merged GGUF onto any node and serving it
without a restart is already built.

**Scope.** Built: pull a merged GGUF onto any node and serve it without a restart. Proposed: serve LoRA adapters
on a loaded base, name versions in the catalog, send a small share of traffic to a new version, and roll back by
moving traffic to the previous version, which stays loaded until the new one proves itself.

**Work, in two parts.**
- **P4a, adapters on a base.** A first-class `lora` list on `LocalModel` (adapter path, scale, the catalog id it
  serves as, e.g. `base-model+support-v2`), instead of raw `args`. llama.cpp first (`--lora`, `--lora-scaled`;
  llama-server can also change adapter scale at runtime), then vLLM (`--enable-lora`, `--lora-modules`), where
  each adapter is its own model name. The catalog advertises each adapter as a model with its base, so routing
  and failover need no change. `ymirctl models pull` learns adapter files (a GGUF LoRA next to its base).
- **P4b, versions and canary.** Version names in the catalog (`support@2`, `support@3`), a pool-policy weight
  per version (for example 5 percent to the new one), rollback by setting the weight back, and the previous
  version kept loaded until an operator retires it. `ymirctl eval` (P1) on the same held-out set is the gate.

**P4a design (first slice, 2026-11-23).** The engine work is `weirdnet-backends` 0.4 (`LoraAdapter`,
`ModelLaunch::adapters`, `Supervisor::add_adapter`/`remove_adapter`, a status row per adapter with its `base`,
and `models/1` pulls with `adapter_for`). Ymir adds `[[model.local.lora]]` (`id`, `file`, `scale`,
`revision`), drops adapters that don't match their base at start, counts adapter weights in the base's
context plan, shows adapters with their base in the status, and `ymirctl models adapter add | remove | list`
plus `models pull --adapter-for BASE --node NAME --serve`. Details in
[DESIGN.md](../DESIGN.md#lora-adapters-on-a-loaded-base-training-plan-p4a-2026-11-23). Second slice (same
day): live scale changes, a per-request scale over infer/2, adapters served and unserved on a running base
(vLLM at run time; llama-server only for files it started with, a new file still restarts the base), and the
adapter's base in catalog/1, on `weirdnet-backends` 0.4.1, `weirdnet-agent` 0.5.2 and `weirdnet-openai` 0.2.2.
Third slice (same day, no Weirdnet change), which completes P4a: `lora_slots` on a vLLM `[[model.local]]` starts
it with LoRA on so adapters can be served on it later without a restart (`ymirctl models adapter slots`), and the
base-revision check: adapters record the base `revision` and `quant` they were trained on (`base_revision`,
`base_quant`, filled in by `adapter add`), and one whose base has moved on is not served (logged at start,
flagged by `adapter list`, refused by `adapter add`).

**P4b design (2026-11-24, no Weirdnet change).** `[[inference.rollout]]` in the inference node's node.toml names a
rollout and its versions (`[[inference.rollout.version]]`: `version`, `model`, `weight`); `ymir_core::rollout`.
A request for the name goes to one version by weight, chosen from a hash of the conversation (the synced conversation
id, else its system prompt and first user message), so a conversation stays on one version while the weights stay
the same, and raising a canary only moves the conversations it gains. `name@N` pins a version whatever its weight
(evals, checks). A version whose model no node has is passed over for another with traffic; with every weight at 0
the name is refused. The catalog lists the name and each `name@N`. `Accepted` names what the app asked for, so
a version isn't reported as a stand-in, and answers are cached under the version's model id. `ymirctl models
rollout list | add | weight | rollback | retire` edits node.toml and applies it to the running ymird at once
(`ControlRequest::Rollouts`). `--canary PCT` names a share outright (0 to 100), set exactly and uncapped (m3talsmith,
2026-11-25). Through a raw weight a version may take up to 10 percent of new conversations freely. More than that needs
`--eval FILE`, a `ymirctl eval --out` file in which its model passes at least the share of the checks (and of the
judge, when both were judged) that the version with the most traffic passes on the same rows, or `--force`.
`rollback` moves the newest version's traffic back to the one before it. `retire` drops a version without traffic,
and its model stays loaded until an operator unloads it. Not built: weights shared by several inference nodes
(each reads its own node.toml), and an automatic rollback on errors.

**Dependencies.** P4a needs nothing else and closes the loop with an adapter trained by hand. P4b needs P1's
eval and P4a.

**Needed from Weirdnet.** Engine launch arguments for adapters and their capability record (`weirdnet-backends`
adapters); adapter files in model search and download (`weirdnet-model`); weighted routing between versions of
one model (`weirdnet-agent` pool or Ymir's `balance`; to be agreed with the lead, since routing is listed as
Weirdnet's).

**Data and compute.** None beyond serving; an adapter adds little memory over its base.

**Risks.** A canary sends some real requests to a worse model; keep the share small and make rollback one
command. Answers from different versions must not share answer-cache entries: done for revisions a node reports
(`[[model.local]] revision`, keyed with `get_rev`/`put_rev`); P4 must set it for every fine-tune. Adapters are tied to the exact base revision and quantisation; loading one on another base must be
refused, not attempted (done in P4a for adapters in `node.toml` that record their base).

### Optional: two-node data-parallel LoRA on a private link (design, 2026-11-25)

> **Superseded in part (2026-12-14).** Multi-node training now goes through the external PyTorch trainer
> ([below](#external-pytorch-trainer-trainer-protocol-3)). Its "interface 3" is the session protocol there,
> and ranks are the trainer's own business. The private-link rules here (configured addresses, never a default route)
> are kept for the later cross-machine "sync" case.

**Status.** Design only; nothing is built. It needs two decisions from m3talsmith first (below).

**Why it can't be llama.cpp.** The pinned trainer cannot do it: `llama-finetune` at b12628
(`examples/training/finetune.cpp`) is one process on one context, looping `llama_opt_epoch` over the dataset and saving
once; it has no rank, no gradient exchange and no optimizer state to share. Data-parallel training needs a trainer that
averages gradients between processes, which in practice is PyTorch with `torch.distributed` (NCCL over the link) and
PEFT for the LoRA, the "PEFT/TRL trainer behind the same interface" decision 1 left for later. Its bases are
safetensors, not GGUF: the adapter it makes is converted to a GGUF LoRA (llama.cpp's `convert_lora_to_gguf.py`) for
P4a to serve, and the base it trains on has to be the same weights as the served GGUF (recorded by revision).

**Shape.**
- Trainer interface 3: `train` takes `--world-size N --rank R --rendezvous ADDR:PORT`; `version` says
  `"data_parallel": true`. Rank 0 writes checkpoints (interface 2's format) and the adapter; other ranks write nothing.
- The link is configured on each node, never discovered: `[[train.link]] node = "PEER", address = "...", min_gbps = 10`
  in node.toml (the address is the peer's on the private link). Ymir refuses an address on an interface that carries
  Weirdnet traffic or a default route, so the run can't fall back to the internet.
- `ymirctl train run --nodes A,B` (or a P3b job with `needs.nodes = 2`): the asking `ymird` reserves both GPUs over
  `/ymir/train/1` as today; the two nodes run a link probe (one TCP stream for two seconds over the configured
  addresses) and refuse below `min_gbps`; both must have the same base revision and trainer build. Then each node starts
  its rank with the same dataset (sent with the run, as now) and streams its lines; rank 0's are the run's. Either
  rank failing or its caller closing cancels both and releases both GPUs.
- With P3b, the job's lease is held by rank 0's node; resume restarts both ranks from rank 0's last checkpoint, on the
  same pair or another pair that passes the same checks.
- Tests: the mock trainer with ranks on loopback (a fake rendezvous), the probe against loopback with a threshold, and
  the refusals (no link configured, a slow link, mismatched revision or build, one node not opted in).

**Decisions needed (m3talsmith).** (1) A second trainer: PyTorch + PEFT for data-parallel runs, pinned like the
llama.cpp one, with its Python dependencies on the nodes. (2) Which two nodes share a private link of 10 Gb/s or more,
and the OK for a first run on them (both serve the pool).

## External PyTorch trainer (trainer protocol 3)

> **Status: Draft** (Ymir maintainers, 2026-12-14; revised twice the same day after the coordinator maintainers' reviews;
> clarified 2026-12-15 after questions from a second implementation of protocol 3, including the lend socket's bytes).
> Nothing in this section is built. It is written to be reviewed by the maintainers of the external coordinator
> before either side codes against it. Places where it departs from the coordinator's design, or from the review of
> this draft, are listed under "Where this draft pushes back", and the questions that need an answer are at the end.

**Decision (m3talsmith, 2026-12-14).** Multi-node training in Ymir uses an external PyTorch trainer, driven by an
external coordinator and worker daemon (the "coordinator" and the "driver" below), over the trainer protocol defined
here. This replaces the 2026-11-22 llama.cpp-only decision for multi-node work only. Single-node training stays on
`llama-finetune` (P3a, P3b) for now. The Nov 25 "two-node data-parallel LoRA" design above (a rendezvous over a private
link) is superseded by this section: its private-link case becomes the `sync` method inside one site (see "Sync inside
a site"), and its "interface 3" is replaced by the interface 3 below.

The coordinator's own design (its job model, its DiLoCo-style rounds, its lineage records) is not part of this repo
and is not repeated here. This section specifies what Ymir needs to be a good host: the trainer's interface, how Ymir
lends a GPU and takes it back, the formats that cross the boundary, and how an externally trained adapter is served.

**Terms.** *Coordinator*: the external program that owns a job, runs the round loop, aggregates deltas and publishes
checkpoints. *Driver*: the external worker daemon on a node; it holds the node's keys, talks to the coordinator and
swarm, and drives the trainer. *Supervisor*: whatever starts the trainer process and signals it. There are two
(below). *Trainer*: the PyTorch child process.

### What is settled and where it lands

| Position | Made concrete in |
|---|---|
| A job picks one recipe from a signed set (full fine-tune, adapter, continued training) and carries parameters only, never code | "Recipes and job parameters" |
| Inner optimizer and schedule, H inner steps per round, a Nesterov SGD outer step, target rounds, a versioned delta codec | "Recipes and job parameters", "Deltas and the codec" |
| GPUs are lent only through `Supervisor::reserve`, opt in per node, under the node owner's identity; when serving needs the GPU back the worker gives up the round | "Lending the GPU and taking it back" |
| Every signed delta carries the lease's fencing term and the checkpoint root it was computed from; also H, dtype and optimizer-state continuity | "Deltas and the codec" |
| Checkpoints and deltas are safetensors, sharded and content-addressed; lineage ties the safetensors base to the GGUF `base_revision` and `base_quant` Ymir serves | "Checkpoints, lineage and the GGUF bridge" |
| GGUF LoRA conversion happens on the Ymir side at adapter add, in Rust; whole-model results ship a GGUF sibling | same |
| A generic `JobRecord` and `JobBoard` in `weirdnet-agent` carry the coordinator's payload, not Ymir's `TrainJob` | "Job record and lease" (asks, not edits) |
| Rollout: model source, then adapter add with the base check, then a canary capped at 10% without an eval; only eval-gated milestones become public versions | "Rollout on the Ymir side" |
| A configurable host deny-list covers worker, standby, auditor, seed and reservation-target roles | "Host deny-list" |

### Where this draft pushes back

1. **LoRA aggregation: freeze A, average B (recipe `adapter` v1).** Averaging B·A and re-factoring is correct for
   one round but breaks the next: the factorisation has a gauge freedom, so the workers' AdamW moments no longer
   match the new factors, the truncation to rank r throws away part of the average each time, and momentum has to
   live in the full d_out × d_in space. Freezing A makes the average exact and keeps everything in the small B space.
   See "LoRA aggregation".
2. **GGUF conversion at adapter add is right, with conditions:** a clean Rust converter inside `ymir-core` (no Python
   on serving nodes), validation against the base GGUF's tensor table, and a lineage that says which GGUF builds it
   vouches for and who vouches. Whole-model results ship a signed GGUF sibling; Ymir never converts them.
3. **"Serving needs the GPU" had no signal.** `Supervisor::reserve` stops the engines and refuses every start until
   `release`. This draft defines the signal (demand for a displaced model, a window ending, the owner), the timing,
   and an exit after yielding, because only process exit reliably returns CUDA memory.
4. **One reservation per session, and lending is a node setting.** A reserve stops the engines, and reloading a
   multi-GB model takes about as long as a round, so a loan is a window the owner opts into, not a per-round loan.
   Windows and the lend mode are node settings only; an invitation may hint, never set.
5. **Adapter deltas are raw f32, not int8.** An adapter's B matrices are under 1 percent of the model.
6. **A coordinator's eval does not lift Ymir's 10 percent cap.** It is a loss measured by a party the serving node
   does not control; the lineage records who measured it (`eval.measured_by`).

**Adjustments to the review's positions** (kept, but changed in a detail):

- *The license note.* llama.cpp, including `convert_lora_to_gguf.py`, is MIT licensed (checked in the pinned
  checkout), and Ymir is BSD-3-Clause, so reading the layout is fine. The converter is still written clean from the
  GGUF specification and Ymir's own `extract-lora` output, with no code copied; nothing GPL is consulted, and any
  MIT code ever ported keeps its notice.
- *Signals through a sandbox.* A signal from outside a PID namespace reaches its init only if the init installed a
  handler, and a sandbox launcher does not forward signals. So the `abandon` line on stdin is the primary path,
  SIGUSR1 goes to the trainer's **host pid** as a backup, and the last resort is SIGKILL to the sandbox's init, which
  ends the whole namespace. `bwrap --info-fd` reports the host pid of the sandbox's init (`child-pid`); by default the
  init is bwrap's own reaper and ymird finds the trainer as that pid's only child (`/proc/<init>/task/<init>/children`).
  With `--as-pid-1` the trainer is the init and the reported pid is the trainer's; a trainer that runs as pid 1
  **installs handlers for SIGTERM and SIGUSR1 itself** (the kernel drops default-action signals to a namespace init)
  and must reap its own children (data-loader and `torch.distributed` workers), which is why the scan is the default.
- *Who kills the trainer when ymird dies.* `--die-with-parent` is `PR_SET_PDEATHSIG(SIGKILL)`, which fires when the
  **thread** that spawned bwrap exits, not the process. So ymird spawns every sandbox from **one dedicated, long-lived
  OS thread** (a `std::thread` that lives as long as ymird and takes spawn requests over a channel), never from
  `spawn_blocking` or a tokio worker, whose threads come and go. End of file on stdin plus `--die-with-parent` is the
  backstop; a `pidfd` watcher is not, because it dies with ymird.
- *Deterministic tokens per step.* Weighting deltas by "assigned steps × tokens per step" needs tokens per step to be
  a recipe constant. So all recipes pack data into fixed-length sequences (loss-masked padding where needed), and the
  coordinator ignores the self-reported token count for weighting. The weight measures **assigned compute**, not
  loss-bearing tokens: padding is masked from the loss but counts toward tokens per step. If reputation scales the
  weight, it does so as an **integer multiplier**, so weights stay exact integers.
- *Deterministic aggregation* is canonical only on the CPU: per-tensor streaming, an explicit element-wise loop in a
  fixed worker order (no threaded or library reduction), fp64 accumulation, round-half-even back to fp32 or bf16,
  fixed tie-breaking in trimmed mean and median, and a deterministic clipping norm (see "Aggregation"). A GPU path may
  exist but is not canonical until tested bit-identical.
- *`allow_requesters`* is a **node setting** checked per job (below). The requester is taken from the **signed job
  record or the round-start certificate chain**, never from what the driver claims, and the entries are **user ids**,
  not device ids. Empty means no job runs.
- *Dedicated account.* Option (a), an AppArmor profile granting `userns,` to the pinned `bwrap` only, looks
  sufficient: the failure seen on a GB10 node is bwrap bringing up loopback (`RTM_NEWADDR`) in a user namespace
  without capabilities, which the profile fixes. Option (b), a separate OS user, is specified under "The `user`
  sandbox (option (b)) in detail" and stays second.
- *GB10 compute apps.* The check runs in ymird, outside the sandbox, so it sees host pids. The **authoritative**
  check is "the sandbox's init is gone (its `pidfd` is readable) and the PID namespace is empty"; `nvidia-smi
  --query-compute-apps` is best effort. Whether a GB10 node lists CUDA contexts of a child PID namespace at all is
  to be tested before it is relied on.

### One Trainer abstraction

Ymir has one trainer abstraction with two backends. The llama.cpp backend does not change. The PyTorch backend adds
a session mode, because a multi-round job needs a process that survives between rounds (CUDA start-up and model load
cost tens of seconds; AdamW moments and the error-feedback residual live in it).

```rust
// crates/ymir-core/src/train/trainer.rs (new; the existing `train.rs` spawn code moves behind it)
#[async_trait]
pub trait Trainer: Send + Sync {
    async fn version(&self) -> Result<TrainerVersion>;                 // interface 1, 2 and 3
    /// One run to the end on this node: P3a and P3b today. llama.cpp: `train` then `extract-lora`.
    async fn run(&self, spec: RunSpec, ev: &dyn EventSink) -> Result<RunOutcome>;
    /// A long-lived session for round-based jobs. Backends without rounds return `Unsupported`.
    async fn open(&self, spec: SessionSpec, ev: &dyn EventSink) -> Result<Box<dyn Session>>;
}
#[async_trait]
pub trait Session: Send {
    async fn round(&mut self, spec: RoundSpec, ev: &dyn EventSink) -> Result<RoundOutcome>;
    async fn abandon(&mut self, reason: Abandon, grace: Duration) -> Result<()>;
    async fn close(self: Box<Self>) -> Result<()>;
}
```

| | llama.cpp backend (interfaces 1 and 2) | PyTorch backend (interface 3) |
|---|---|---|
| Use | Single node, one run; P3a and P3b | Rounds for an externally coordinated pool; single node later, as a one-worker pool |
| Process | One program run per stage (`train`, `extract-lora`) | One long-lived process per session |
| Base and checkpoints | F32 GGUF; per epoch, `ymir-train-checkpoint/1` | safetensors shards; per round, `ymir-train-checkpoint/2` (below) |
| Adapter | Full fine-tune, then truncated SVD to a rank | LoRA trained directly (B trained, A frozen); GGUF at adapter add |
| Cancel | SIGTERM, then a kill after `CANCEL_GRACE` (10 s) | `abandon` line, SIGUSR1, SIGTERM, SIGKILL; exits 75 |
| Job record | `ymir.train` (`TrainJob`) on the `jobs` board | the coordinator's own signed record at `lend`; on the requester's side, optionally a generic `JobRecord` |
| Selection | `[train] trainer` as today | `[train.torch]`, only for a session a driver opens |

`TrainerVersion` gains `interface: 3`, `engine: "pytorch"` and a `capabilities` object (below). A single-node `train run`
refuses an interface 3 trainer with a message until single-node torch is built; a session refuses an interface 1 or 2
trainer.

### Who does what, and the process boundary

```text
 Driver                          Supervisor A: ymird (on Ymir nodes)         Trainer (child process)
 external worker daemon,  <---->  reservation, lock file, signals,   <---->  PyTorch, stdio JSON lines,
 holds the keys and the           work directory, deny-list,                 no keys, no network, files
 coordinator session              metrics, timeouts                          only under its work directory
        lend socket (narrow, owner only)          stdin / stdout (protocol 3)
```

- **The trainer holds no keys and opens no sockets.** It reads and writes files under one work directory and speaks
  JSON lines on stdin and stdout. It signs nothing and does not talk to the swarm.
- **The driver** owns the coordinator session, fetches checkpoints and data into the work directory, signs deltas
  with the node's key, and uploads them.
- **Two supervisors, one contract.** On a Ymir node the supervisor is ymird: it reserves the GPU, spawns and signals
  the trainer, enforces the sandbox, and decides when the GPU goes back. On any other node (and for the
  coordinator's own aggregation and eval runs) the supervisor is the coordinator's own program. Both implement the
  same contract: spawn flags, handshake, signals and timing, timeouts, exit codes. The external trainer package ships
  **golden transcripts** (recorded request and reply sequences, including abandon, every error code and a restart
  mid-round) and a **mock trainer** that replays them deterministically, and both supervisors run them in CI, pinned
  to the package version. A contract change is a protocol version change.
- **The lend socket is narrow.** The driver reaches ymird through a socket of its own (`train-lend.sock`, mode 0600,
  the owner's uid) that accepts only `lend`, `budget`, `open`, `round`, `abandon`, `close`, a read-only `status` and a
  static `profile`, and pushes one event, `reclaim` (table below). It is not ymird's control socket: a driver, or anything that steals its connection, cannot run `ymirctl` operations,
  change config or read conversations. It is never exposed on Weirdnet: a lend request comes from a process on the
  owner's own machine or not at all, which is how "under the node owner's identity" holds.

| Lend socket | Direction | Carries | Notes |
|---|---|---|---|
| `profile` | driver to ymird | nothing | Cached and static: devices, trainer build, lock hash, recipes, the `[train.lend]` settings and the work-directory cap. **No reservation** and no trainer start; what the driver puts in the join hardware profile |
| `lend` | driver to ymird | the coordinator's signed job record, with its `needs` | Checks requester, deny-list, rate limit and caps; opens the session; the reservation is taken at `open` |
| `budget` | driver to ymird | `bytes` | Disk granted before each fetch |
| `open`, `round`, `abandon`, `close` | driver to ymird | as in protocol 3 | ymird forwards to the trainer after its own checks |
| `status` | driver to ymird | nothing | Read only |
| `reclaim` (event) | ymird to driver | `reason` (`serving`, `window`, `owner`, `idle`, `cap`), `deadline_ms` | Pushed when ymird decides to take the GPU back, at t0 of the timing below, so the driver can tell the coordinator before the round's `yielded` |

A **dropped driver connection** is treated as `abandon(reason = lease)` for a running round (the driver cannot upload
it any more), followed by `close` and `Supervisor::release` after a grace of 60 s in which the same driver may
reconnect and resume the session between rounds. The exact bytes are under "The lend socket on the wire".

### The lend socket on the wire

**Transport.** A Unix stream socket at `<state>/train-lend.sock` (beside `ymird.sock`), mode 0600, owned by the node
owner's uid; ymird also checks the connecting process's uid (`SO_PEERCRED`) and drops any other. **One driver
connection at a time**: while one is open, a second connection's first request gets `error busy` and that connection
is closed.

**Framing is protocol 3's.** UTF-8 JSON, one object per line, LF-terminated, at most 1 MiB per line. A request is
`{"id": <u64>, "op": "<name>", …fields}` and gets exactly one terminal reply, `{"id", "ok": {…}}` or
`{"id", "error": {"code", "message", "retryable"}}`, with any number of `{"id", "progress": {…}}` lines before it.
ymird's only unsolicited line is the event `{"event": "reclaim", …}`. Requests may be pipelined (an `abandon` is sent
while its `round` is in flight), replies are matched by `id` and may arrive out of order, and an `id` still in flight
may not be reused (`bad_input`). A line with neither an `id` nor an `event`, or with both, or that is not one JSON
object, is a protocol violation: ymird closes the connection, which counts as a dropped driver connection (above).
An unknown request field gets `error unsupported`; unknown fields in a reply or event are ignored.

**Paths.** Every path in a request or reply on this socket is **relative to the session's work directory** (no
leading `/`, no `..` or empty segment). ymird resolves it for the trainer, which sees the work directory as `/work`,
and refuses any other path with `bad_input`. The driver learns the work directory's host path from `lend`'s reply and
fetches into it.

**Session order.** `lend` (checks only; no reservation, no trainer) → `open` (ymird spawns the sandboxed trainer,
sends `hello` itself and checks `build` and `lock_sha256` against `[train.torch]`, takes the reservation through
`Supervisor::reserve`, then forwards `open`; the reservation is taken here because the trainer loads the base onto the
GPU at `open`) → any number of `round` → `close`. The driver never sends `hello`. A `round` before `open` is done is
`bad_input`, as in protocol 3.

| Op | Request fields | `ok` reply | Errors |
|---|---|---|---|
| `profile` | none | `lend_protocol: 1`; `trainer` `{build, lock_sha256, protocol: 3, torch, cuda}`; `devices` `[{index, name, cc, mem_mb}]`; `recipes` `[{name, version, sha256}]`; `codecs` `[{name, version}]`; `lend` `{enabled, windows, reclaim, sandbox}`; `max_work_bytes`. Cached from the last `hello` at install or start; **no reservation, no trainer start** | none in normal use |
| `lend` | `job`: the signed job record (below) | `session` (an opaque string), `work_dir` (the work directory's absolute host path), `max_work_bytes` (the least of `max_work_gb`, free space and the record's `needs.disk_mb`), `resumed` (`true` when it reattaches to this job's session inside the 60 s reconnect grace) | `refused` (lending off, requester not in `allow_requesters`, deny-listed, needs over the caps, no working sandbox, no trainer installed); `throttled` with `retry_after_ms`; `bad_input` (record malformed, signature or grant chain invalid, job id fails the sanitiser); `busy` (another holder: a single-node run, an operator hold or another job's session) |
| `budget` | `bytes` (u64: what the next fetch will write) | `granted` (equal to `bytes`), `used`, `outstanding` (granted but not yet seen on disk), `max` | `disk` when `used + outstanding + bytes` would exceed `max_work_bytes` |
| `open` | as protocol 3, without the work directory (it is implied) | as protocol 3 | as protocol 3; `busy` if the reservation fails |
| `round` | as protocol 3, plus an optional `deadline_ms` (below) | as protocol 3 | as protocol 3; `disk` or `internal` when ymird kills the trainer (see "Supervision") |
| `abandon` | `round`, `reason` (`lease` or `deadline`), `salvage` | as protocol 3 | as protocol 3. ymird sets `grace_ms` itself; a driver-supplied `grace_ms` is `unsupported` |
| `close` | none | sent once the trainer has exited, the GPU is confirmed free and the reservation is released | none in normal use |
| `status` | none | `session`: `null` or `{job, state, round, term, used, max_work_bytes, reserved, idle_ms}` with `state` one of `lent`, `open`, `round`, `yielding`, `closing`; `throttle`: `null` or `{retry_after_ms}` | none in normal use |
| `reclaim` (event) | n/a | `{"event": "reclaim", "session", "reason", "deadline_ms"}`, `reason` as in the table above; `deadline_ms` is the time from the event to SIGKILL at the latest (`g + 10 000` during a round), or to the release when no round runs | n/a |

A throttled `lend` is answered `{"id", "error": {"code": "throttled", "message", "retryable": true, "retry_after_ms": <u64>}}`.
Error codes on this socket are protocol 3's plus `throttled` and `busy`.

**The signed job record** that `lend` carries is the **coordinator's own signed record**, not `weirdnet-agent`'s
`JobRecord`: a `JobRecord` is a view folded from signed events in the requester's op log, has no signature of its own,
and a worker of another identity does not sync that log, so it cannot be checked on the worker's node. (The
coordinator may still keep the job on a `JobBoard` among the requester's own devices; see "Job record and lease".)

```text
job = { "record": base64(record bytes), "signer": <peer id>, "sig": <Ed25519 signature, 128 lowercase hex digits>,
        "key": base64(the requester's user public key, libp2p protobuf encoding),
        "cert": base64(protocol::encode(the signer's NodeCert)), "grant": base64(protocol::encode(the signer's DeviceGrant)) }
sig = Ed25519-sign(signer's device key, DOMAIN_JOB || record bytes)
record_sha256 = SHA-256(record bytes)      # the "job record hash" in the round-start statement
```

The record bytes are a UTF-8 JSON object **carried verbatim** (never re-serialised), so the signature and the hash cover
exactly those bytes. Required fields: `format` (`"ymir-train-job/1"`), `id` (the job id, sanitised as above),
`requester` (the Weirdnet user id), `created_ms`, `recipe` `{name, version, sha256}`, `needs` `{gpu_mem_mb, disk_mb}`
`payload_sha256` (the hash of the coordinator's own payload, which ymird never reads) and **`coordinators`**; other
fields are ignored. `coordinators` is a list of 1 to 8 distinct peer ids, all devices of `requester`: the first is the
job's coordinator and the rest are its **standbys**, in takeover order. The record's `signer` must be one of them.
`DOMAIN_JOB` is `ymir-train-job-sig/1` (see "Domain strings" under "Checkpoints, lineage and the GGUF bridge"), with
golden vectors in the trainer package.

**Encodings of `key`, `cert` and `grant`**, as in the weirdnet versions Ymir builds with (`weirdnet-net` 0.8.3,
`weirdnet-sync` 0.8.7), until weirdnet offers a portable chain (see the asks under "Job record and lease"). base64 is
the standard alphabet with padding (RFC 4648, section 4).

- `cert` and `grant` are **`weirdnet_sync::protocol::encode` of the whole struct**: weirdnet-net's `NodeCert` and
  weirdnet-sync's `DeviceGrant`, as CBOR through `cbor4ii`'s serde support, the same bytes these structs have inside a
  synced roster. ymird reads them with `protocol::decode`. The CBOR need not be canonical, because no signature covers
  it; the signatures cover the texts below.
- `NodeCert.cert` is the user key's signature over the UTF-8 text `weirdnet-node-cert/1\n<user_id>\n<peer_id>\n<issued_at>`
  (the `WEIRDNET` profile's certificate domain, `issued_at` in decimal milliseconds). `label` is not signed. A revoked
  certificate (`revoked_at` and `revocation` set, the latter a signature over `weirdnet-node-revoke/1\n<user_id>\n<peer_id>\n<revoked_at>`)
  is refused.
- `DeviceGrant.sig` is the user key's signature over `weirdnet-sync/v1/grant\n` followed by `protocol::encode` of the
  tuple `(user_id, peer_id, class, roles, types, issued_at)`, with roles and types sorted and deduplicated. A second
  implementation that signs grants must reproduce that tuple's CBOR exactly.
- **No golden vectors exist yet** for any of this. The tests in weirdnet-net 0.8.3 (`certificates_cards_and_grants`)
  and weirdnet-sync 0.8.7 (`roster.rs`) sign and then verify with generated keys (fixed seeds in weirdnet-net, random
  keys in weirdnet-sync) and assert no fixed bytes for a certificate, a revocation, a grant or their CBOR. Until
  weirdnet publishes vectors (asked below), a second implementation can check itself only against signatures and
  encodings that weirdnet's own code produced.
- `key` is the user's public key in libp2p's protobuf encoding. Its user id is the lowercase hex of the first 16 bytes
  of its SHA-256, and it must equal the record's `requester` and the `user_id` of both `cert` and `grant`.

ymird checks the record's signature under `signer`; that `cert` verifies under `key` for `signer` and is not revoked;
that `grant` verifies under `key`, is for `signer`, lists the role `train.coordinator` and is fresh (its `issued_at` at
most 7 days old, see "Job record and lease"); that `signer` is in the record's `coordinators`; and that `requester`
is in `allow_requesters`.

**`deadline_ms`** in a `round` is the time from when ymird forwards the round to the trainer until the round's
deadline. ymird strips it before forwarding (the trainer never sees it) and, when the deadline passes, starts the
abandon escalation with `reason` `deadline` (see "Supervision"). Without it the round has no deadline; the heartbeat
rule still applies.

Why stdio JSON lines rather than a socket or a CLI per stage:

- A CLI per stage pays CUDA start-up and model load every round and cannot keep optimizer state in memory.
- A socket adds a listener to authenticate; stdio is private to the parent, and end of file on stdin means "the
  parent is gone", which ends the process and frees the GPU.
- It is the framing Ymir already uses for model sources (`docs/design/model-sources.md`): one JSON object per line,
  an `id` on each reply, exactly one of `ok`, `progress` or `error`, stderr as free text of which the supervisor keeps
  the last 20 lines. One parser and one set of tests.
- Tensors never travel over the pipe. Everything big is a file in the work directory. Lines are at most 1 MiB.

**Plumbing rules for both ends.**

- The trainer reads stdin on a **dedicated thread** that parses lines and posts them to the training loop, so an
  `abandon` is seen while a step is running; all stdout writes go through **one lock** so lines never interleave
  (progress, events and replies come from different threads).
- A **late `abandon` is a no-op**: if the round already finished, the trainer answers `ok` to the `abandon`, keeps the
  delta it wrote, and the driver uploads it. Only a round still running is given up.
- The driver **persists `(job, term, round)` before each round** starts, so after a crash it cannot start a round
  with a lower term or repeat one under the same term.
- The supervisor's death must end the trainer. On a Ymir node the sandbox is started with `--die-with-parent`
  (`PR_SET_PDEATHSIG(SIGKILL)`, tied to the spawning thread) from **one dedicated long-lived OS thread** in ymird,
  never `spawn_blocking`; end of file on stdin ends the trainer in any case. These two are the backstop; ymird holds a
  `pidfd` for the sandbox's init only to wait on it, not as a guard against its own death.
- ymird's restart ends the session. The reservation survives through the lock file as for a single-node run, and
  ymird releases it at start if no driver reconnects within 60 s.
- **An in-flight round when the session ends this way is lost, not resumed.** The trainer died with ymird, so no
  delta exists unless the round's `ok` reply was already sent, in which case the complete delta on disk may still be
  uploaded (the late-abandon rule). The driver reports the round to the coordinator as `yielded` (reason
  `supervisor`, no attempt spent) and persists nothing new; the next round, if any, starts with `reset_optimizer`
  unless the saved `opt-state/` of the previous round matches. On the 60 s no-reconnect release the work directory
  is kept until the job's next `lend` or the owner's cleanup, never reused by another job.

Inside one machine with several GPUs (`devices` in `open`) the trainer starts its own worker processes with
`torch.distributed` (FSDP or DDP); only rank 0 speaks the protocol.

### Recipes and job parameters

A **recipe** is code that ships inside the pinned build of the external trainer package, which reaches a node as a pinned, signed
artifact (below). `recipes.json` lists, per recipe: name, version, its code files (path, size, sha256), the
parameter schema (types, bounds, defaults), the architectures it supports, the data format, what is trained, what a
delta contains and how deltas merge. A job names `{name, version, sha256}`, where **the recipe hash covers the
recipe's code files and the build's `lock_sha256`** (the hash of the exact dependency set), so a recipe cannot be
kept while its dependencies change. `recipes.json` is signed with an **offline Ed25519 release key** (the key never
sits on a build or CI machine), and **each node pins a list of trusted recipe-signer keys**
(`[train.torch] trusted_signers`, Ed25519 public keys); a build or `recipes.json` not signed by one of them is not run.
**Anti-replay:** `recipes.json` and every artifact carry a **signed monotonic sequence number**; the node persists the
highest it has accepted (`state/train/seq.json`) and refuses a lower one, so an old, validly signed build with a
since-fixed flaw cannot be replayed onto it. The trainer refuses
any recipe it does not have at that hash, validates parameters against the schema (unknown keys are errors), and
cannot load code from a job: no `trust_remote_code`, no pickle (weights and optimizer state are safetensors; data is
JSONL, Parquet or safetensors; `torch.load` is not used on job input), and model architectures only from transformers'
built-in classes **on the recipe's list, which is limited to the architectures the Ymir converter's name map covers**
(see "The GGUF bridge"): a recipe never trains something Ymir could not serve.

**`recipes.json` payload (provisional).** The payload below and the signed-file layout around it **stay provisional
until the shared trainer's first release** (the project lead's decision); nothing here is final.

```json
{
  "format": "ymir-trainer-recipes/1",
  "seq": 7,
  "build": "trainer-0.1.0",
  "protocol": 3,
  "lock_sha256": "<the build's lock hash, covering every per-architecture lock>",
  "locks": [ { "arch": "x86_64", "sha256": "…" }, { "arch": "aarch64", "sha256": "…" } ],
  "codecs": [ { "name": "raw", "version": 1 }, { "name": "int8-ef", "version": 1 } ],
  "recipes": [
    {
      "name": "adapter", "version": 1, "sha256": "<recipe files + lock_sha256>",
      "files": [ { "path": "recipes/adapter.py", "size": 18342, "sha256": "…" } ],
      "architectures": ["llama", "qwen2"],
      "data_formats": ["chat-jsonl", "chat-parquet"],
      "trains": "lora_b",
      "delta": { "codecs": [ { "name": "raw", "version": 1 } ] },
      "merge": { "mean": "weighted", "outer": "nesterov_sgd" },
      "params": {
        "inner.lr":        { "type": "number",  "min": 1e-7, "max": 1e-2, "default": 2e-5 },
        "inner.seq_len":   { "type": "integer", "min": 128, "max": 32768, "default": 2048 },
        "inner.micro_batch": { "type": "integer", "min": 1, "max": 64, "default": 4 },
        "inner.grad_accum":  { "type": "integer", "min": 1, "max": 1024, "default": 8 },
        "steps.H":         { "type": "integer", "min": 1, "max": 100000 },
        "outer.optimizer": { "type": "string",  "enum": ["nesterov_sgd"], "default": "nesterov_sgd" },
        "lora.rank":       { "type": "integer", "min": 1, "max": 256, "default": 16 }
      }
    }
  ]
}
```

`seq` is the signed monotonic sequence number above. `params` keys are dotted paths into the job parameters; a
parameter is `number`, `integer`, `string`, `boolean` or `array`, with inclusive `min` and `max`, an optional `enum` and
an optional `default` (no default means required). A parameter not listed is an error, **including the batching
parameters**: every recipe lists `inner.micro_batch`, `inner.grad_accum` and `inner.seq_len` with bounds. The
coordinator fills them in, within those bounds; nothing is allowed implicitly, so a value outside a recipe's tested
range is refused (`refused`) rather than tried.

**A recipe's `sha256` (provisional).** Pinned in the style of `checkpoint.root`, and provisional, like the payload
and the signed-file layout, until the shared trainer's first release:

```text
recipe_sha256 = SHA-256( "ymir-train-recipe/1" || u64(len(name)) || name || u64(version)
                         || u64(len(files)) || f_1 || … || f_n || lock_sha256 (32 bytes) )
f = u64(len(path)) || path (UTF-8, `/` separators, relative to the package root, no `..`) || u64(size) || sha256 (32 bytes)
files sorted bytewise by path
lock_sha256 = SHA-256( "ymir-train-locks/1" || u64(len(locks)) || l_1 || … || l_n )
l = u64(len(arch)) || arch (ASCII) || SHA-256 of that architecture's lock file (32 bytes)
locks sorted bytewise by arch
u64(x) = x as an unsigned 64-bit integer, 8 bytes, little-endian
```

Every integer is a little-endian `u64`, and the 32-byte values are raw bytes, not hex. `files` are exactly the
recipe's code files listed in `recipes.json`: each entry there is `{path, size, sha256}` (size in bytes, sha256 as
64 lowercase hex characters in JSON), the same three values `f` hashes, so the recipe hash can be recomputed from
`recipes.json` alone. Before it runs a recipe, the trainer checks that every listed file in the installed package has that
size and hash, and that the recomputed `recipe_sha256` equals the entry's `sha256`; the per-file `size` is part of
the provisional schema like everything else here. `lock_sha256` covers every architecture's lock, so one recipe hash holds
for x86_64 and aarch64 workers alike.

| Recipe (v1) | Trains | Data | Delta carries | Merge |
|---|---|---|---|---|
| `full-ft` | Every parameter | Chat JSONL, rendered with the base's chat template (jinja2, sandboxed), packed to fixed-length sequences, loss on assistant tokens | All parameter changes, int8 with error feedback | Weighted mean, Nesterov outer step |
| `continued` | Every parameter | Plain text, packed to the sequence length, loss on all tokens | Same as `full-ft` | Same |
| `adapter` | LoRA `B` matrices on the linear projections; `A` frozen (below) | Chat JSONL, as `full-ft` | `B` only, raw `f32` | Weighted mean of `B`, Nesterov outer step on `B` |

The parameters a job supplies. Everything else in the coordinator's job payload (pool policy, trust, output,
licences) is the coordinator's and does not reach the trainer.

```json
{
  "recipe": { "name": "adapter", "version": 1, "sha256": "<code files + lock_sha256>" },
  "base":   { "arch": "qwen2", "root": "<checkpoint root>" },
  "inner":  { "optimizer": "adamw", "lr": 2e-5, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0,
              "schedule": { "kind": "cosine", "warmup": 0.05, "min_ratio": 0.1 },
              "grad_clip": 1.0, "seq_len": 2048, "micro_batch": 4, "grad_accum": 8 },
  "steps":  { "H": 200, "min": 50, "max": 800 },
  "outer":  { "optimizer": "nesterov_sgd", "lr": 0.7, "momentum": 0.9 },
  "rounds": { "target": 20 },
  "dtype":  { "compute": "bf16", "master": "fp32", "tf32": false },
  "codec":  { "name": "raw", "version": 1, "dtype": "f32" },
  "lora":   { "rank": 16, "alpha": 16, "targets": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
              "a": { "file": "lora_a.safetensors", "root": "<sha256 of that file>", "init": "kaiming_uniform", "seed": 7 } },
  "data":   { "format": "chat-jsonl", "seed": 99 }
}
```

(The GGUF builds the result is vouched for are lineage, not trainer parameters; see below.)

**Data.** The **recipe owns tokenizing and packing**: the coordinator hands over raw records, never token ids.
`data.format` is one of `chat-jsonl`, `chat-parquet`, `text-jsonl` and `text-parquet` (Parquet read with a
pinned reader, columns named by the recipe); anything else the coordinator converts before the round. Shards count
**sequences**, not records or bytes: a round's assignment is a shard plus `offset_seqs` and `seqs`, carried in the
`round` request's `data` object and reported back as the cursor in `delta.json`, and packing is **deterministic given (shard, seed, tokenizer hash)**, so an auditor or a standby
reproduces the exact sequences. The tokenizer's hash is part of the base (`base.tokenizer_sha256`) and is reported
in `delta.json`.

**How many sequences a shard holds.** The coordinator counts them with the trainer package's one-shot `count` entry
point (like `aggregate`, not a session, run by the coordinator): it reads a shard and the base's tokenizer, applies the
recipe's packing, and writes `{shard, tokenizer_sha256, seq_len, recipe, seqs}`. The count does not depend on the seed
(the seed only orders sequences), so one count per shard, tokenizer, `seq_len` and recipe version serves every round.
The same code also answers a **`count` op** on the protocol (see the op table): after `hello`, a `count` request
carries the recipe, the shard (directory, `shard` name, files with size and sha256), the tokenizer file (path, size,
sha256) and `seq_len`, and the `ok` reply is that same object. The program form and the op give identical results.
In bwrap mode nothing changes: the coordinator runs the `count` program as described. Under the `user` sandbox,
where the trainer is reached only through its socket, the op is the way in (see "The `user` sandbox (option (b)) in
detail", item 8).
A round assigns `seqs = steps × micro_batch × grad_accum` (times the data-parallel ranks when `devices` has more than
one); the trainer refuses a `round` whose `seqs` does not match that, or whose `offset_seqs + seqs` exceeds what its
own packing of the shard yields, with `bad_input`.

**The count's `tokenizer_sha256` is checked, not informational.** It is the SHA-256 of the base's tokenizer file that
the recipe loads (`tokenizer.json`, as listed in the checkpoint's files). A count is valid for a job only when that
hash equals the base's `base.tokenizer_sha256`, its `recipe` equals the job's `{name, version, sha256}` (packing is
recipe code) and its `seq_len` equals `inner.seq_len`; the coordinator assigns nothing from a count that fails any of
these. The trainer hashes the tokenizer it loads at `open`, refuses a base whose hash differs from
`base.tokenizer_sha256` (`bad_input`), and reports the hash in `delta.json`. So the same shard, tokenizer, recipe and
`seq_len` always give the same `seqs`, on the coordinator and on every worker.

- **Schedule.** The learning rate is a function of job progress, `p = (round + i / H_assigned) / rounds.target` for
  inner step `i` of a round in which this worker was assigned `H_assigned` steps. A worker whose H was scaled, or that
  missed a round, is on the right point of the schedule without a global step counter.
- **Steps are the unit of work.** An inner step is one optimizer step over `micro_batch × grad_accum × seq_len` tokens,
  a constant of the recipe and parameters (data is packed to fixed lengths), so `tokens = steps × tokens_per_step` is
  not something a worker gets to choose.
- **Who sets step counts and failure limits.** The **recipe** only bounds the parameters in its schema. The **job**
  sets `steps.H`, `steps.min` and `steps.max` (trainer parameters) and, in the coordinator's own payload (not a
  trainer parameter), the limit on consecutive rounds that publish no checkpoint (`max_unpublished_rounds`, 3 by
  default). The **coordinator** applies both: it scales each worker's steps per round from its measured `step_ms`
  (speed-based scaling, within `[steps.min, steps.max]`, passed as the round's `steps`) and fails the job when the
  limit is reached. Neither is recipe code, and the trainer only sees the resulting `steps`.
- **Outer step.** Defaults from the DiLoCo paper (outer learning rate 0.7, Nesterov momentum 0.9), starting points to
  be measured in the first pools. It runs on the coordinator (see "Aggregation").
- **Dtype.** Compute in `dtype.compute` with fp32 master weights for `full-ft` and `continued`; `adapter` keeps B in
  fp32. Both are recorded in every delta.
- **Resource estimate.** Each recipe has an estimator (the `estimate` op: GPU memory, disk, a step-time guess) that
  feeds `Needs` on the job. Planning figures, not measurements: full fine-tune with AdamW needs about 16 bytes per
  parameter before activations (bf16 weights 2, fp32 master 4, two fp32 moments 8, gradients 2), about 16 GB for
  1B parameters and 48 GB for 3B; an adapter needs about 2 bytes per parameter for the frozen base plus activations.
  First pools should be adapter jobs.

### The session protocol (version 3)

JSON lines on stdin and stdout. Requests carry an `id`; every request gets exactly one terminal reply (`ok` or
`error`) with that `id` and any number of `progress` lines before it. Every stdout line is exactly one
of two kinds: a **reply** (an `id` and exactly one of `ok`, `progress` or `error`) or an unsolicited **event** (no `id`,
an `event` field: log lines and heartbeats). **A line with neither an `id` nor an `event`, or with both, is a protocol
violation**, as is a line that is not one JSON object; the supervisor kills the trainer (see "Supervision") and the
round ends as `internal`. An unknown field in a request gets `error unsupported`; unknown fields in a reply or event
are ignored. A `hello` whose `protocol` is not 3 gets `error unsupported` and the trainer exits 14.

| Op | Request carries | Terminal reply |
|---|---|---|
| `hello` | `protocol: 3` | `ok`: engine, build, lock hash, torch, CUDA, Python, recipes, codecs, dtypes, devices, flags, `salvage: false` |
| `estimate` | recipe, parameters, base summary, devices | `ok`: `gpu_mem_mb`, `disk_mb`, `step_ms`, or `error refused` |
| `open` | job id, recipe, parameters, base files (path, size, sha256), root, tensor table, work directory, devices, seed | `ok`: parameter counts, memory; or `error` |
| `round` | round, term, checkpoint (directory, root, files with sha256), data (directory, files, `shard`, `offset_seqs`, `seqs`, `seed`), steps, progress offset, `clip_norm`, `prev`, `reset_optimizer`, `snapshot_every`, output directory | `ok`: the delta's directory and report hash; or `error` |
| `abandon` | round, reason, `grace_ms` (the grace period `g` before SIGTERM, not the time to SIGKILL; see "Timing"), `salvage` | `ok` (the round's own reply is `error yielded`); `salvage: true` gets `error unsupported` |
| `count` | recipe, shard (directory, `shard`, files with size and sha256), tokenizer (path, size, sha256), `seq_len` | `ok`: `{shard, tokenizer_sha256, seq_len, recipe, seqs}`; or `error`. One-shot: only right after `hello` on a connection with no `open`; afterwards only `close` or end of file (anything else is `bad_input`). Needs no GPU |
| `eval` | checkpoint, held-out set, limit | `ok`: loss, tokens. Coordinator use; reserved |
| `close` | nothing | `ok`, then the process exits 0 |

```text
-> {"id":0,"op":"hello","protocol":3}
<- {"id":0,"ok":{"protocol":3,"engine":"pytorch","build":"trainer-0.1.0","lock_sha256":"…","torch":"2.11.0+cu128",
    "recipes":[{"name":"adapter","version":1,"sha256":"…"}],"codecs":[{"name":"raw","version":1},{"name":"int8-ef","version":1}],
    "dtypes":["bf16","fp16","fp32"],"devices":[{"index":0,"name":"…","cc":"8.6","mem_mb":12288}],"deterministic":true,"salvage":false}}
-> {"id":2,"op":"round","round":5,"term":3,"checkpoint":{"dir":"/w/ckpt-5","root":"…","files":[…]},"data":{"dir":"/w/data","files":[…],"shard":"w2/r5","offset_seqs":1600,"seqs":1600,"seed":4417},
    "steps":200,"progress":0.25,"clip_norm":null,"prev":{"round":4,"accepted":true},"reset_optimizer":false,"out":"/w/out-5"}
<- {"id":2,"progress":{"phase":"train","step":37,"steps":200,"loss":2.31,"lr":1.9e-5,"grad_norm":0.8,"tokens":151552,"tok_s":9120,"step_ms":410,"mem_mb":{"used":7100,"peak":7400}}}
<- {"id":2,"ok":{"delta":"/w/out-5","report":"delta.json","report_sha256":"…"}}
```

Rules the trainer enforces on every round:

- **Inputs are read-only and read once.** The supervisor makes the checkpoint and data files read-only to the
  trainer (a read-only bind mount, or file modes, in the sandbox). The trainer opens each file without following
  symlinks (`O_NOFOLLOW` / `RESOLVE_NO_SYMLINKS`), refuses anything that is not a regular file or has more than one
  hard link, and **hashes while loading from the same open descriptor**, loading tensors from that descriptor, so a
  file cannot change between the hash and the load. A path that is a symlink anywhere is a `bad_input` error.
- **The checkpoint is checked against the tensor table.** `open` carries the **tensor table** (name, shape, dtype of
  every tensor the job trains or reads). Every tensor in every file is checked against it (names, shapes, dtypes,
  no extras, none missing), and the safetensors header size is capped (8 MiB) as is each file's size (the table's
  size plus the header). Anything else is `bad_input`.
- **Term fence.** The session remembers the highest `term` seen for the job and refuses a lower one (`error
  stale_term`). The driver checks the same, from the `(job, term, round)` it persisted.
- **Residual commit.** `prev.accepted` means the previous delta was **included in that round's aggregate**. A delta
  that was late, rejected, down-weighted to zero or never uploaded is `accepted: false` and the residual rolls back to
  its value before that round; `true` commits it. The first round has no `prev`.
- **Optimizer state.** AdamW moments stay in the process and are saved to `work/opt-state/` at the end of each
  round, so a restarted session picks them up when the next `checkpoint.root` continues the same lineage.
  `reset_optimizer` is set by the driver after a rollback or a missed round; the trainer also resets after an
  abandoned round and reports it. After a rollback, residual and moments are dropped.
- **Round start.** The trainer refuses `round` before `open` is done with `error bad_input` (the session stays open), and `abandon` is accepted from the moment the
  signal handler and the stdin reader are installed (`hello`'s reply is sent only after that).

### Deltas and the codec

A worker's contribution is a **pseudo-gradient** `Δ = θ_start − θ_end` in fp32 per trained tensor (as in DiLoCo),
written into the round's output directory:

```text
out-5/
  delta-00001.safetensors      # per tensor: <name>.q (int8) + <name>.s (f32 scales), or <name> raw f32
  …
  delta.json                   # the report; its sha256 goes in the ok reply and in the signed statement
  norms.json                   # per-tensor norms, only when there are too many for delta.json (over 512 tensors)
```

`delta.json` (`ymir-train-delta/1`) holds what only the trainer knows. What the driver adds (identity, content
roots, signature) is outside it:

```json
{
  "format": "ymir-train-delta/1",
  "job": "j-123", "round": 5, "term": 3,
  "checkpoint": { "root": "<as given>", "manifest_sha256": "…", "verified": true },
  "recipe": { "name": "adapter", "version": 1, "sha256": "…" },
  "steps": { "assigned": 200, "done": 200 },
  "tokens": { "claimed": 1638400, "per_step": 8192 },
  "data": { "cursor": { "shard": "w2/r5", "offset_seqs": 1600, "seqs": 1600 }, "seed": 4417, "tokenizer_sha256": "…",
            "datasets": [ { "root": "<dataset root>" } ] },
  "batching": { "micro_batch": 4, "grad_accum": 8, "seq_len": 2048, "oom_retries": 0 },
  "dtype": { "compute": "bf16", "master": "fp32", "tf32": false },
  "device": { "class": "sm_86", "name": "…", "driver": "…", "count": 1,
              "deterministic": { "algorithms": false, "cublas_workspace": null, "tf32": false } },
  "optimizer": { "state": "carried", "from_round": 4, "steps_since_reset": 1000 },
  "residual": { "state": "none" },
  "codec": { "name": "raw", "version": 1, "dtype": "f32" },
  "tensors": { "table_sha256": "…", "count": 224 },
  "norm": { "pre_clip": 0.93, "clip": null, "post_clip": 0.93, "quant_rel_err": 0.0, "per_tensor": { "q_proj.0": 0.04 } },
  "loss": { "sum": 3685.0, "count": 1638400, "first": 2.41, "last": 2.12 },
  "metrics": { "grad_norm_p50": 0.81, "grad_norm_p99": 2.7, "nonfinite_steps": 0, "tok_s": 9080, "peak_mem_mb": 7400,
               "wall_ms": { "verify": 4200, "train": 82000, "encode": 900, "write": 700 } },
  "trainer": { "build": "trainer-0.1.0", "lock_sha256": "…", "torch": "2.11.0+cu128", "cuda": "12.8" },
  "files": [ { "path": "delta-00001.safetensors", "size": 70123456, "sha256": "…" } ]
}
```

When `oom_retries` is above zero the reported `micro_batch` and `grad_accum` are the **effective** ones after the
retry (their product is unchanged). `loss` is a sum and a count so a coordinator can combine workers exactly.
`norm.per_tensor` moves to `norms.json` (and `norm.per_tensor` becomes its sha256) when large.

**`tensors.table_sha256`.** The tensor-table hash in `delta.json` and in the signed statement, in the same style as
`checkpoint.root`:

```text
table_sha256 = SHA-256( DOMAIN_TABLE || u64(len(tensors)) || t_1 || … || t_n )
t = u64(len(name)) || name (UTF-8) || u64(len(dtype)) || dtype (ASCII) || u64(rank) || u64(dim_1) || … || u64(dim_rank)
tensors in the tensor table's own order (the order `open` gave, which is also the aggregation order); not re-sorted
u64(x) = x as an unsigned 64-bit integer, 8 bytes, little-endian
```

Every integer is a little-endian `u64`: the tensor count, each name's UTF-8 byte length, each dtype's length, the rank
and every dimension. `dtype` is the tensor's safetensors dtype string in the checkpoint (`F32`, `BF16`, `F16`, …), not
the delta's encoding; a scalar has rank 0 and no dimensions. `DOMAIN_TABLE` is `ymir-train-tensor-table/1` (see
"Domain strings" under "Checkpoints, lineage and the GGUF bridge"), with golden vectors in the trainer package.

The driver signs a statement (encoding is the coordinator's; deterministic CBOR is the obvious choice) that binds at
least: job id, round, **fencing term**, **checkpoint root**, worker identity and device, the delta's content root (below), the
sha256 of `delta.json`, `steps`, `dtype`, `optimizer`, `codec` and the tensor-table hash. The coordinator accepts a
delta only when `term` equals the lease's current term and `checkpoint.root` equals the round's root.

**The delta's content root** (`delta_root`) is the same construction as `checkpoint.root` (see "Checkpoints, lineage
and the GGUF bridge") over the files of the round's output directory (every `delta-*.safetensors`, `delta.json`, and
`norms.json` when present), with `DOMAIN` = `ymir-train-delta-root/1` in place of the checkpoint root's (see
"Domain strings"), with golden vectors.
That bare root, bound by the signed statement, is the content object; Ymir itself never consumes deltas. How the
driver carries the files to the coordinator is the coordinator's choice: a version of a private per-job, per-worker
repository is an acceptable carrier when its files give that root, but its version signature does not replace the
signed statement, and the coordinator checks `delta_root` and `delta.json`'s sha256 whatever the carrier.

**Self-reported fields are not trusted for weight.** The coordinator weights a delta by `assigned steps × tokens
per step` (both recipe constants, never the worker's `tokens.claimed`; this measures assigned compute, padding
included, not loss-bearing tokens), optionally times an **integer** reputation multiplier, requires `steps.done ≤ steps.assigned` (and
treats `done < assigned` without a yield as a fault), and relies on audits (short replays on the same hardware
class) for the question of whether the work was done. Loss and norm are signals for those audits, not inputs to the
weight.

**Optimizer-state continuity** (`optimizer.state`): `fresh`, `carried` (moments continue from `from_round`), `reset`
(after an abandoned or not-included round, a rollback, a restart without saved state, or `reset_optimizer`).

**The int8 codec (`int8-ef` version 1)**, for `full-ft` and `continued`. The job names it; the trainer refuses a name
or version it does not implement; a change is wire-incompatible and bumps `version`. Version 1:

1. `x = Δ + e` with the worker's error-feedback residual `e` (fp32). **If any element of `x` is not finite the round
   fails (`non_finite`) before the residual is touched or written.**
2. **Clip.** If the global L2 norm of `x` exceeds `clip_norm` (an absolute number the coordinator puts in the round
   request), scale `x` down to it. The norm is an fp64 sum of squares over every element of `x` in tensor-table and
   element order, **raw tensors included**. The clip factor `c = clip_norm / norm.pre_clip` is computed in fp64 and
   rounded half-even to f32 once; every element (raw tensors too) becomes `x × c` in f32. The norm before clipping is `norm.pre_clip`. The clipped-off part is discarded, not
   carried into the residual, or the bound would be defeated. `clip_norm` is the worker-side bound; the coordinator
   rejects a delta whose `pre_clip` exceeds a larger bound `reject_norm ≥ clip_norm`.
3. **Quantise** per block of 256 values of the flattened tensor: scale `s = absmax / 127`, the f32 nearest the exact
   quotient (round-half-even; dividing the f32 `absmax` in f32, or in fp64 and rounding once to f32, gives the same
   bits), and `q = round-half-even(x / s)` with `x / s` computed in **f32**, clamped to **−127..127**. **A block whose absmax is 0 (or whose `s` would underflow to 0) has `s = 0` and all
   `q = 0`. The final block of a tensor may be short (`numel mod 256` values) and takes its own scale from only its
   own values; no padding is stored.** Tensors under 65 536 values (norms, biases) are sent raw in **f32** (not f16), after the clip, and keep **no
   residual** (their `e` is always 0).
   Overhead is 4 bytes per 256 values, 1.6 percent.
4. **Residual.** `e' = x_clipped − dequant(quant(x_clipped))`, committed or rolled back by `prev.accepted`.
5. **Decode** is `q × s` in fp32, exact in IEEE arithmetic, so every aggregator and auditor gets the same numbers.
   Every decoder (coordinator, auditor, trainer) **rejects**: a non-finite scale; a scale whose sign bit is set,
   **including −0.0** (encoders write +0.0); `s = 0` with any
   `q ≠ 0`; any `q = −128`; a scale count other than `ceil(numel / 256)` or a `q` count other than `numel`; a tensor
   whose name, shape or dtype is not in the tensor table; a safetensors header over the cap or a file whose size is not
   what the table implies. Rejection is a hard error, never a clamp.

Stochastic rounding is not used: error feedback removes the bias, and a seeded RNG would make audits harder to compare.

### LoRA aggregation

Three options exist for aggregating LoRA adapters. This draft makes the second the first `adapter` recipe.

| Option | Correct for one round | Keeps AdamW moments valid | Outer momentum lives in | Upload | Cost and risks |
|---|---|---|---|---|---|
| Average A and B separately | No: mean(B)·mean(A) differs from mean(B·A) by the covariance of the workers' A and B | Yes | A and B | A and B | Drifts from the intended update; small for small H, not zero |
| **A. Average B·A, re-factor by truncated SVD to rank r** | Yes, before truncation | **No**: the new factors are one choice out of a family (B·G, G⁻¹·A), so moments no longer match; reset every round | The full `d_out × d_in` matrix per target, fp32 | A and B | The mean of N rank-r matrices has rank up to N·r: truncating drops part of it every round; momentum is as large as the model; randomized SVD differs across hardware, so a standby recomputing a round gets different checkpoint bytes |
| **B. Freeze A (shared), train and average only B** | **Yes, exactly**: mean(B_i)·A = mean(B_i·A) | Yes | B | B only, about half | Less expressive than training both; reported close in the literature |
| C. Average full weights, extract the adapter when publishing | Yes | Yes | Full weights | Full model | Defeats the point of an adapter job; it is `full-ft` plus Ymir's existing `extract-lora` |

On B: freezing a random A and training only B is LoRA-FA ([arXiv 2308.03303](https://arxiv.org/abs/2308.03303)), the
asymmetry result that B does most of the work ([arXiv 2402.16842](https://arxiv.org/abs/2402.16842)) and the reason
federated LoRA freezes A before averaging ([arXiv 2403.12313](https://arxiv.org/abs/2403.12313)). Whether it loses
quality on the target tasks is a measurement for the first pools; the recipe is versioned so a v2 (option A, with its
resets accepted) can be added if the gap is real.

Specifics for `adapter` v1:

- **A is a file in the round-0 checkpoint** (`lora_a.safetensors`, listed in `checkpoint.json` and in the checkpoint
  root like any other file), generated once at job creation and never regenerated from the seed in a worker, because
  the same seed gives different numbers on different devices and torch versions. The seed is recorded for
  reproducibility only. `lora.a.root` in the parameters **equals the sha256 of that file**; the trainer checks it
  at `open` and refuses a mismatch. A is never part of a delta.
- B starts at zero. `alpha` and `rank` are fixed for the job. `targets` are linear projections only (no embeddings or
  output head), which is also what GGUF LoRA can carry here.
- The delta is B only, raw f32.

### Aggregation and the outer step

The coordinator needs the same codec and tensor code as the workers, so the trainer package ships a second entry
point, `aggregate`, that is not a session: a one-shot program reading a round's included deltas, the previous
checkpoint and its outer state, and writing the next checkpoint plus a round report. Ymir does not run it. It lives
in the shared package so one implementation decodes deltas for workers, auditors and the coordinator. **Aggregation is
deterministic**, and the canonical path is defined exactly:

- **Per-tensor streaming.** One tensor at a time across all included deltas, in the tensor table's order, so memory is
  bounded by one tensor times the worker count.
- **An explicit element-wise loop in a fixed worker order** (by worker identity, bytewise), accumulating in fp64. No
  threaded reduction, BLAS call or library `sum`, whose order is not specified. Threads may split a tensor by element
  ranges, never by workers.
- **Weights** are the integers from "Deltas" above; the division by the total weight happens once per element, in fp64.
- **Rounding** from fp64 to fp32 or bf16 is round-half-even, done explicitly.
- **Robust aggregators** (trimmed mean, median, when a pool uses one) sort per element by value and break ties by the
  worker order; the trim count is an integer fixed by the job.
- **The clipping norm** the coordinator uses (for `reject_norm` and any server-side clip) is computed the same way: an
  fp64 sum of squares in tensor-table and element order.

The CPU result is canonical: a standby or auditor must reproduce the same checkpoint bytes, and a GPU path is allowed
only after it is tested bit-identical.

**The outer step.** The **recipe** fixes the outer optimizer (`nesterov_sgd` for every v1 recipe); the **job
parameters** set its `outer.lr` (η) and `outer.momentum` (μ) within the recipe's bounds; the **coordinator** runs it,
through `aggregate`. It is Nesterov momentum on the weighted mean of the decoded deltas (on `B` only for `adapter`),
per element, in fp64 from the stored values:

```text
mean = Σ w_i · Δ_i / Σ w_i            # or the pool's robust aggregator, as above
m    = μ · m + mean                    # m is the outer momentum, 0 before round 0
θ    = θ − η · (mean + μ · m)
```

That is PyTorch's `SGD(nesterov=True)` with dampening 0 and no weight decay, with the pseudo-gradient as the gradient.
`m` is stored in fp32 in the checkpoint's `outer/` shards and `θ` in the master dtype, each rounded half-even from fp64.

### Checkpoints, lineage and the GGUF bridge

**Checkpoint format (`ymir-train-checkpoint/2`).** A directory of safetensors shards, tensors never split across
shards, shards of at most 2 GiB with names sorted so the layout is deterministic, a `model.safetensors.index.json`,
and `checkpoint.json` listing every file's size and sha256, the round, the global step count, the recipe, the dtype
and the parent checkpoint. The coordinator's outer state (Nesterov momentum) is in `outer/` shards in the same
directory, so a checkpoint is enough to resume the job; for `adapter` it also holds `lora_a.safetensors`.

**`checkpoint.root`.** A domain-separated SHA-256 over canonical, sorted entries:

```text
root = SHA-256( DOMAIN || u64(len(entries)) || entry_1 || … || entry_n )
entry = u64(len(path)) || path (UTF-8, `/` separators, no `..`) || u64(size) || blake3_root (32 bytes) || sha256 (32 bytes)
entries sorted bytewise by path; no other manifest field is hashed
u64(x) = x as an unsigned 64-bit integer, 8 bytes, little-endian
```

**Every integer in the root is a little-endian `u64`:** the entry count, each path's length (its UTF-8 byte
length) and each file's size are all encoded as unsigned 64-bit little-endian integers, 8 bytes each, with no
varints and no other widths.

The manifest's signature, version, timestamps and any other metadata are **excluded**, so the same bytes give the same
root whoever signed or re-published them. `DOMAIN` is **`ymir-train-checkpoint-root/1`** (see "Domain strings"
below), and the trainer package ships **golden vectors** (entry lists and their
roots) that Ymir's implementation is tested against; the trainer never interprets `root`. The supervisor or driver
recomputes it from the file list and the trainer checks each file's `sha256` while loading, so a `root` in a signed
delta is tied to bytes that were verified. `blake3_root` is the file's **content root** in the swarm, carried through
unverified by the trainer; shards are at most 2 GiB.

**Domain strings.** Every domain string in this protocol is **owned by the protocol, published here, and the same in
every implementation**, so two implementations compute identical hashes and signatures. Each names the protocol's
own formats, in the `ymir-train-…/N` family of `ymir-train-delta/1` and `ymir-train-job/1`, and never a coordinator's
or any other project's name. A domain string is not a secret: it only keeps one hash or signature from being read as
another. Each is ASCII with no NUL and is followed directly by the hashed bytes, none is a prefix of another, and a
change of construction bumps the trailing number.

| Domain string | Used in |
|---|---|
| `ymir-train-checkpoint-root/1` | `checkpoint.root` |
| `ymir-train-delta-root/1` | `delta_root` ("Deltas and the codec") |
| `ymir-train-tensor-table/1` | `tensors.table_sha256` |
| `ymir-train-job-sig/1` | The job record's signature at `lend` ("The lend socket on the wire") |
| `ymir-train-recipe/1` | A recipe's `sha256` (provisional, "Recipes and job parameters") |
| `ymir-train-locks/1` | The build's `lock_sha256` (provisional, same place) |

This replaces the earlier wording that left these strings to the coordinator, which worked with one implementation
but not with two. The trainer package's golden vectors use these strings. Weirdnet's own strings
(`weirdnet-node-cert/1`, `weirdnet-node-revoke/1`, `weirdnet-sync/v1/grant`) belong to weirdnet and are unchanged.

**The lineage file is a sibling manifest file, not under the root.** It refers to the checkpoint by its root, so it
cannot be one of the hashed entries (the hash would be circular); it is signed with the version manifest.

**Lineage** is the record in the manifest of every milestone, defined by the coordinator. For Ymir to use a result it
needs these fields beyond what the coordinator records for itself. `base.gguf`, `converted_from` and
`eval.measured_by` are **signed lineage fields** (covered by the version manifest's signature):

| Field | Why Ymir needs it |
|---|---|
| `base.safetensors_root`, `base.config_sha256`, `arch` | The exact weights trained, and the config the converter needs to map tensor names |
| `base.gguf: [{revision, quant, sha256, by}]` | The GGUF builds this adapter is vouched for, in Ymir's terms (`revision` and `quant` as in `node.toml`). **Each entry carries the GGUF file's `sha256`**: `(revision, quant)` alone is only a claim, and a `by: publisher` vouch is for those exact bytes. Ymir compares it with the loaded GGUF's hash. `by` is `manifest` (the same signed manifest holds the safetensors and the GGUF) or `publisher` (the publisher's signed statement). **`operator` is never a valid value in a manifest** |
| `lora: {rank, alpha, targets, a_sha256}` | The conversion's inputs |
| `recipe`, `trainer.build`, `codec` | Reproducibility and audit |
| `eval: {passed, metric, set_root, round, measured_by}` | Informational for Ymir; see "Rollout". `measured_by` names who measured it (`coordinator`, a named auditor, `ymir`) |
| `chat_template_sha256` | The template the training data was rendered with |

**The GGUF bridge.** A safetensors base does not map to one GGUF: a GGUF is a derived artifact (convert, quantise,
possibly an importance matrix, its own chat template), and one safetensors revision gives many. Ymir refuses an adapter
whose `base_revision` or `base_quant` differ from the loaded model's (P4a, `LocalAdapter::base_mismatch`). So an
externally trained adapter is applied to a base only when its lineage lists that base's `(revision, quant, sha256)`
under `base.gguf` with `by` `manifest` or `publisher`, or the **local operator** overrides on the node (`--base-is`), which is
recorded in the adapter's local provenance as `by: operator` and exists only there. A manifest that carries
`by: operator` is rejected whole. Ymir cannot prove a quantised GGUF came from a given safetensors revision; `by` says
who vouches, and is not a check.

**Conversion at adapter add** (agreed, with conditions). `ymirctl models adapter add --from SCHEME:PUBLISHER/NAME@VERSION
--base ID` resolves through the model source, fetches the safetensors adapter and lineage into scratch, checks the
provenance the source verified, checks `base.gguf` against the loaded base, converts, and installs
`adapters/ID/ID.gguf` with a `provenance.json` (origin `external`, with the lineage's hashes). Conditions:

1. **The converter is Rust in `ymir-core`.** It is written clean from the GGUF specification and from the output of
   Ymir's own `extract-lora` (documented above), not from any other converter's source. (llama.cpp's converter is MIT
   licensed, Ymir BSD-3-Clause; the rule is still no copied code, and nothing GPL is consulted.) It writes GGUF LoRA with
   `adapter.lora.alpha = rank` and `alpha/rank` folded into B so llama.cpp applies it at scale 1, from the adapter's A
   and B and a per-architecture tensor-name map. It does not need the base weights.
2. **Recipes are limited to the architectures the name map covers.** The map starts with the llama-style
   architectures the tests cover (a golden test per architecture: a tiny model, a known adapter, the GGUF adapter
   applied by llama.cpp against the torch forward pass). Adding an architecture means a map entry and a golden test
   before a recipe may list it.
3. **It validates against the exact GGUF.** Before installing it reads the base GGUF's tensor table and refuses an
   adapter naming a tensor the GGUF lacks or whose shape does not match.
4. **Template check.** An adapter trained with one chat template and served on a GGUF with another is a quality
   failure the shape check misses; adapter add warns when the base GGUF's template hash differs from
   `chat_template_sha256`.

**Whole-model results (`full-ft`, `continued`).** Ymir serves GGUF on llama.cpp and **never runs a Python converter**.
A milestone that Ymir should serve ships a **GGUF sibling** in the same signed manifest, with a
`converted_from {safetensors_root, tool, version, commit, quant, imatrix_sha256}` record **signed through the version
manifest**: the convert and quantize tools are pinned to a source commit, and the importance matrix (if any) by its
hash, so the conversion can be reproduced. An informational `converted_by` (who ran it) sits beside it and is not
checked. Ymir checks that the manifest signature is valid (through the source's verified provenance) and that
`safetensors_root` equals the lineage's checkpoint, then serves it as an ordinary model with `by: manifest`. A milestone with no GGUF sibling is not servable on llama.cpp
nodes (vLLM nodes can serve safetensors directly).

### Lending the GPU and taking it back

**Opt in and identity.** Lending is off. The owner turns it on in `node.toml`; no message from the network can.

```toml
[train.lend]
enabled = false                 # opt in per node
windows = []                    # e.g. ["22:00-06:00"] local time; empty means whenever the node is idle
idle_after_secs = 600           # "idle": nothing asked of this node's models for this long
reclaim = "demand"              # "demand", "window" (only when the window ends) or "never" (until the owner releases)
reclaim_after_secs = 15         # a request for a displaced model that no replica answers has waited this long
session_idle_max_secs = 1800    # a session with no round for this long is closed and the GPU released
max_work_gb = 40                # the largest work directory a job may use on this node
allow_requesters = []           # user ids (not device ids) whose jobs may run here; empty means none
lend_rate = { per_hour = 4, backoff_max_secs = 3600 }   # lend attempts per requester (see "Throttling")
max_gpu_mem_pct = 90

[train.torch]
python = "~/.local/share/ymir/trainer/torch-trainer-0.1.0/bin/python"
build = "trainer-0.1.0"
artifact_sha256 = "<sha256 of the signed artifact>"
artifact_signer = "ed25519:<public key>"
work_dir = "/var/lib/ymir/train"
trusted_signers = ["ed25519:<public key>"]   # recipe-signer keys this node trusts
sandbox = "bwrap"               # "bwrap" or "user"; there is no "off" (a sandbox-off mode exists only in test builds)
env = { }                       # extra variables for the trainer; the rest of the environment is not passed
```

**Signer key text.** `artifact_signer` and every `trusted_signers` entry is `ed25519:` followed by the 32-byte
Ed25519 public key as **64 lowercase hex digits**; anything else is a config error. The layout of the signed files
(how the signature and the sequence number attach to the artifact and to `recipes.json`) **stays provisional until
the shared trainer's first release**, which fixes it.

- **A node setting only.** `windows`, `reclaim` and the rest above are set by the owner in `node.toml`. They are
  **reported to the coordinator in the node's join hardware profile** (`lend: {enabled, windows, reclaim, sandbox}`,
  and the work-directory cap), so a coordinator can plan around them. An invitation or job may carry a *hint* (a
  suggested window); it is shown to the owner and never applied.
- **Per job requester.** ymird takes the requester from the **signed job record** passed with `lend` (and checks it
  again against the round-start certificate chain at every round), **never from the driver's own claim**, and refuses a
  job whose requester is not in `allow_requesters`. Entries are **user ids**, not device ids, so a requester's new
  device needs no edit. Empty by default, so a node runs nothing until its owner names someone. A guest or any
  identity not named cannot cause a lend.
- **Throttling.** Every reserve evicts served models, so lend attempts are **rate-limited per requester** (proposal:
  at most `lend_rate.per_hour` = 4 accepted lends per requester per hour, refused or failed ones included). After a
  lend that ended in a fault, a `reclaim` or an early close, the next attempt from that requester waits an
  exponential backoff (1 min, doubling, up to `backoff_max_secs`). A throttled `lend` is answered `error throttled`
  with a `retry_after_ms`, and `ymirctl train status` shows it.
- **The job id is sanitised.** It must match `[A-Za-z0-9._-]{1,64}`, else the lend is refused. The reservation holder
  is `external:ID` with the sanitised id, the lock file stores it only as a JSON string, and the work directory is
  named by the SHA-256 of the id, never by the id. No part of a job-supplied string becomes a path or a shell word.
- **The work directory is capped before anything is fetched.** `lend` carries the job's `Needs.disk_mb`; ymird
  refuses a job over `max_work_gb` or free space, creates the directory (0700, owned by the trainer's account; in the
  `user` sandbox laid out with ACLs as described there) and
  answers `budget` requests: the driver asks for `bytes` before each fetch and is refused beyond the cap. ymird
  also checks usage while a round runs and ends the session when the cap is exceeded.

The reservation goes through the same code as a single-node run: the lock file `state/train/lock.json` (so the hold
outlives a ymird restart), `Supervisor::reserve`, and the refusal when the node is the only one serving a loaded
model unless forced. Only one holder at a time: a lend and a `ymirctl train run` exclude each other, and an operator
hold wins (`take_lock`). A lent GPU runs under the node owner's identity: no guest or device scope is widened to run
it.

**Reserved for how long.** One reservation per **session**: ymird reserves at the session's `open`, holds it
through checkpoint fetches and delta uploads, and releases it when the session closes, the window ends, the GPU is
reclaimed, or **no round has started for `session_idle_max_secs`** (the driver is gone or the coordinator has nothing
for it). The idle timer runs only **between rounds**: it starts when `open` or a round ends and stops when the next round starts, so
it never cuts a round short (a round that overruns is the deadline's business, under "Supervision"). When it fires,
ymird pushes `reclaim(reason = idle)`, closes the trainer and releases. Reloading served models costs on the order of
a round, so the loan is deliberately coarse: for nodes lent in a window (nights) or that serve nothing.

**What "serving needs the GPU back" means.** Three signals, whichever comes first:

1. **Demand.** Between reserve and release the supervisor refuses engine starts "as unavailable", including a model
   the node had loaded when it was reserved (the displaced set, recorded at reserve). If a request for a displaced
   model has gone unanswered by any replica for `reclaim_after_secs`, ymird reclaims. A pool with another replica
   never reclaims for it.
2. **Window.** The end of a `windows` entry.
3. **The owner.** `ymirctl train reclaim` (new), or a local stop.

Giving up a round discards it; the trainer does not hold the GPU to finish it. `abandon.salvage` (send a shorter
delta from the steps already done) is **reserved**: the field exists, defaults to `false`, and `true` gets `error
unsupported` until a later protocol version defines it.

**Yielding.** The trainer yields at a **micro-batch boundary**, not at an optimizer step: it checks an abort flag after
every micro-batch, so with gradient accumulation it reacts in one micro-batch's time and throws away the partial
accumulation (the round is discarded anyway). With several GPUs the flag is **all-reduced (max) across ranks every
micro-batch**, so all ranks stop at the same boundary and none is left waiting in a collective. The flag is set by the
`abandon` line on stdin (the primary path, read by the stdin thread) or by SIGUSR1 (a backup).

**Signal safety.** The supervisor spawns the trainer with **SIGUSR1 ignored** (an ignored signal stays ignored across
`exec`), and the trainer installs its handler (which only sets the flag) before it imports torch and before it
answers `hello`. A SIGUSR1 sent early is therefore harmless instead of killing a process whose default action is to
terminate. The supervisor sends `abandon` or SIGUSR1 only after `hello`'s reply. **Before `hello` has replied** no round can be
running and the handlers may not be installed yet, so a supervisor that must take the GPU back sends neither, skips
SIGTERM and goes **straight to SIGKILL** (to the trainer and to the sandbox's init).

**Timing**, from the moment the supervisor decides (t0). The grace `g` is `max(5 s, 2 × median micro-batch ms)`, at
most 30 s:

```text
t0        {"op":"abandon","round":5,"reason":"serving","grace_ms":g} on stdin, and SIGUSR1 to the trainer's host pid
          trainer: stops at the next micro-batch boundary (all ranks together), writes nothing,
                   replies to the round with {"error":{"code":"yielded","retryable":true,"steps_done":k}},
                   replies ok to abandon, closes CUDA, exits 75 (EX_TEMPFAIL)        typical: one micro-batch + under 2 s
t0 + g    still running: SIGTERM to the trainer's host pid only (not to the sandbox's init)
t0 + g + 10 s   still running: SIGKILL to the trainer and to the sandbox's init (the existing CANCEL_GRACE)
exit      wait for the process; then confirm the GPU is free (below); then Supervisor::release(holder);
          the lock file is dropped; engines load on the next request
```

**Confirming the GPU is free.** The check runs in ymird, outside the sandbox, so every pid it sees is a host pid. The
**authoritative** check is: the sandbox's init is gone (its `pidfd` is readable and the process reaped) **and the PID
namespace is empty** (no host process left whose `/proc/PID/ns/pid` is that namespace; with the init gone the kernel
kills the rest, and ymird waits for it). On top, best effort: where NVML reports `memory.used`, ymird waits (up to
5 s) for it to fall to the node's baseline; **on GB10 (unified memory) `memory.used` is N/A**, so it checks that none of
the sandbox's host pids appears in `nvidia-smi --query-compute-apps=pid --format=csv,noheader` (up to 5 s). Whether a
GB10 node lists CUDA contexts from a child PID namespace there at all is tested at install (T3) before the best-effort
check is trusted. If the process is still alive after SIGKILL, ymird keeps the
reservation, marks the lend faulted (an alert, a one-hour cooldown, no lending until the owner clears it) and does
not release into a GPU it cannot trust.

This order is **canonical for both supervisors**: the `abandon` line and SIGUSR1 at t0, SIGTERM to the trainer at
t0 + g, SIGKILL to the trainer and the sandbox's init at t0 + g + 10 s; no step is skipped once `hello` has replied. **The SIGTERM step is kept**: a supervisor
may not go from the `abandon` straight to SIGKILL (the only exception is a take-back before `hello`'s reply, see
"Signal safety" above).
`grace_ms` in the `abandon` line is `g` itself, the grace before SIGTERM, not the total time until SIGKILL. With
`--as-pid-1` the trainer is the init, so SIGTERM reaches it through its own handler. `steps_done` in the `yielded`
error is the number of optimizer steps the round completed; it is optional and a missing value means 0.

Worst case from t0 to released is `g + 10 s + 5 s`: 20 s at the default grace, 45 s at the largest. Windows has no
signals: the `abandon` line is the request and the grace ends in terminating the process (Windows workers are out of
scope at first). The same escalation applies to `reason` `owner`, `lease` (the driver lost the lease) and `deadline`.
`yielded` costs the worker nothing: no attempt is spent and no reputation lost.

**Supervision.** The supervisor kills the trainer if: `hello` takes more than 120 s; nothing arrives (a heartbeat or
progress line, at least every 5 s while a round runs) for 120 s; or stdout carries a line that is not valid protocol
JSON (all three end the round as `internal`). Two cases are defined exactly:

- **The round deadline** (`deadline_ms`, see "The lend socket on the wire") is the moment of **abandon**, not of
  SIGKILL: at the deadline ymird starts the escalation above with `reason` `deadline` (t0 = the deadline), so SIGTERM
  comes at deadline + g and SIGKILL at deadline + g + 10 s.
- **The work-directory cap.** When usage passes `max_work_bytes` while the trainer runs, ymird sends **SIGKILL at
  once** to the trainer and the sandbox's init (no `abandon` and no grace, because the trainer is writing past the
  cap), answers the round `error disk` (`retryable: false`) on the driver's id, and ends the session, as `disk` always
  does; the GPU is then confirmed free and released as usual.

**The sandbox fails closed.** The trainer runs with no network and sees only what it needs:

- Launched through `bwrap` with `--die-with-parent --new-session --unshare-all` (user, ipc, pid, uts, cgroup and
  **net**), a `--proc` and a minimal `--dev` with the NVIDIA device nodes, the venv and system libraries
  `--ro-bind`, the **work directory the only read-write bind**, `$HOME`, `/run`, `/tmp` of the host and every
  socket directory **not bound** (a fresh `tmpfs` for `/tmp`), and a scrubbed environment (only `PATH`, `HOME=/work`
  and `[train.torch] env`; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `PYTHONNOUSERSITE=1`). The PID namespace
  hides ymird, the driver and everything else. bwrap starts the trainer with `--chdir` set to the work directory and
  sets `PWD` to that directory itself; `PWD` is expected and allowed, and a trainer must not depend on any variable
  not listed here.
- **If the sandbox cannot start, the lend is refused**; there is no weaker fallback ("offline variables only" is not
  one). On distributions where AppArmor restricts unprivileged user namespaces (Ubuntu 24.04 and later, and the GB10
  nodes), `bwrap` fails: on a GB10 node it stops bringing up loopback (`RTM_NEWADDR` refused) in a user namespace
  that has no capabilities. The install step fixes this once, with root: `ymirctl train torch install --sandbox` either
  - **(a), the default:** installs an AppArmor profile, attached to the pinned `bwrap` binary's root-owned path only,
    whose single grant beyond the default is `userns,`. That is sufficient for the failure above; nothing else gets
    user namespaces, or
  - **(b):** creates a dedicated account (`ymir-train`, no login, no home) and a root-owned systemd unit
    `ymir-trainer@.service` (`PrivateNetwork=yes`, `ProtectHome=yes`, `ProtectSystem=strict`, `ReadWritePaths=` the
    work directory, `NoNewPrivileges=yes`, an empty capability set, the NVIDIA devices only) that ymird starts through
    a polkit rule limited to that unit, plus an **nftables rule dropping all egress for that uid**
    (`meta skuid "ymir-train" drop`) as a second layer under the unit's own network isolation. Stdio, signals, the
    GPU-free check, the escalation, the work directory and devices are specified under "The `user` sandbox (option
    (b)) in detail" below; with `ProtectHome=yes` the venv and the work directory live outside any home (under
    `/var/lib/ymir-train`).
- **There is no unsandboxed mode and no owner override** (decided by the project lead, 2026-12-15). A node without a
  working sandbox (`bwrap`, or the account of option (b)) **refuses the lend**, and neither the owner, a job, an
  invitation nor the driver can turn the sandbox off: `[train.torch] sandbox` accepts only `"bwrap"` and `"user"`.
  A sandbox-off mode exists **only in test builds and test harnesses** (for example the mock trainer in CI against a
  stub launcher); a release build of ymird has no such mode and no setting that reaches one.

#### The `user` sandbox (option (b)) in detail

`sandbox = "user"` runs the trainer as its own system account under a root-owned systemd service instead of as a
child of the supervisor. Checked against systemd's own documentation (`systemd.exec`, `systemd.kill`,
`systemd.resource-control`, `systemd.socket`) and tried as an unprivileged user-manager experiment on a systemd 262
development box (results below). Everything here is installed once, with root, by the install step; nothing in it is
set by a job, an invitation or the driver.

**Units.** A socket unit and a template service, installed by the install step:

```ini
# ymir-trainer.socket
[Socket]
ListenStream=/run/ymir-train/trainer.sock
SocketUser=<node owner>
SocketMode=0600
Accept=yes
MaxConnections=1

# ymir-trainer@.service
[Service]
User=ymir-train
StandardInput=socket
StandardOutput=socket
StandardError=journal
ExecStart=<venv>/bin/python -m <trainer entry point>
Restart=no
KillMode=mixed
KillSignal=SIGTERM
TimeoutStopSec=10s
SendSIGKILL=yes
FinalKillSignal=SIGKILL
PrivateNetwork=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/var/lib/ymir-train
NoNewPrivileges=yes
CapabilityBoundingSet=
Environment=HOME=/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
DevicePolicy=closed
DeviceAllow=/dev/nvidiactl rw
DeviceAllow=/dev/nvidia-uvm rw
DeviceAllow=/dev/nvidia0 rw          # one line per GPU the node lends
PrivatePIDs=yes                      # systemd 257 and later; see "Signals"
```

plus the egress-drop nftables rule for the account, and a polkit rule (below). A service starts with a clean
environment, so the variables above and `[train.torch] env` are the trainer's whole environment, as in bwrap mode.

1. **Stdio: a socket unit with `Accept=yes`.** The supervisor connects to `trainer.sock` (mode 0600, the owner's
   uid, so only the owner's processes can) and systemd starts one `ymir-trainer@….service` instance with that
   connection as its stdin and stdout. `MaxConnections=1` keeps it to one trainer per node. No start permission is
   needed, and nothing has to hand file descriptors to systemd. When the supervisor dies the kernel closes its end of
   the connection and **the trainer reads end of file on stdin**, which ends it as in bwrap mode. (Tried: killing the
   connecting process with SIGKILL gave the instance end of file at once, and the instance was gone a moment later.)
   A transient unit given the supervisor's pipe (`systemd-run --pipe`, a `StartTransientUnit` call with the
   descriptors) also delivers end of file when the supervisor's write end closes (tried too, including after
   `systemd-run` itself was SIGKILLed), but it needs permission to create transient system units, which is broader
   than this design wants; the socket unit is the canonical path. There is no `--die-with-parent`, so end of file is
   the death signal; a supervisor that restarts stops any leftover instance before it releases the reservation.
2. **Signals.** The supervisor never signals a pid itself (it is another uid, so `kill(2)` would fail anyway). It
   finds its instance as the only active unit matching `ymir-trainer@*.service` (`MaxConnections=1`; an instance's
   name embeds a connection number and the connecting process, which is not a stable format to parse) and signals
   through systemd: `KillUnit` on D-Bus, the same as `systemctl kill --kill-whom=main --signal=SIGUSR1` for the
   backup abandon signal. `MainPID` (`systemctl show -p MainPID`) is for logs only. Allowed by a **polkit rule**
   that grants the node owner `org.freedesktop.systemd1.manage-units` only for units matching `ymir-trainer@*.service`
   and only the `stop` and `kill` verbs. **`PrivatePIDs=yes` on systemd 257 and later**: the trainer is pid 1 of its
   own namespace and sees only its own processes (tried: a `PrivatePIDs` service saw three processes, its shell as
   pid 1), so, as with `--as-pid-1`, it installs its own SIGTERM and SIGUSR1 handlers and reaps its children. Signals
   sent through systemd still reach it. **Fallback on older systemd** (Ubuntu 24.04 ships 255): no PID namespace,
   and `ProtectProc=invisible` with `ProcSubset=pid` instead, so other users' processes are hidden from the trainer.
3. **GPU-free check.** Authoritative: **both** the instance is gone or `inactive` / `failed` **and** its cgroup is
   empty (`cgroup.events` shows `populated 0`, or the cgroup no longer exists). With `KillMode=mixed` systemd only
   reports the unit stopped once the cgroup is empty, but the supervisor checks the cgroup itself rather than trust
   one signal. The pids are host pids with or without `PrivatePIDs` (the check runs outside), so the best-effort
   checks stay as in bwrap mode: NVML `memory.used` back to baseline, and on GB10 none of the pids the supervisor saw
   in the instance's `cgroup.procs` during the session in `nvidia-smi --query-compute-apps`.
4. **Escalation.** The supervisor drives the timing; the unit's settings make systemd's part exact:
   - t0: the `abandon` line on the socket and `KillUnit(main, SIGUSR1)`;
   - t0 + g: `StopUnit`. With `KillMode=mixed` and `KillSignal=SIGTERM` systemd sends SIGTERM to the **main process
     only**, matching "SIGTERM to the trainer only";
   - t0 + g + 10 s: systemd sends `FinalKillSignal=SIGKILL` to every process left in the cgroup
     (`TimeoutStopSec=10s`, `SendSIGKILL=yes`). If the trainer exits on SIGTERM earlier, systemd SIGKILLs any
     remaining children at that moment;
   - immediate SIGKILL (work directory over its cap, or a take-back before `hello`'s reply):
     `KillUnit(all, SIGKILL)`, i.e. `systemctl kill --kill-whom=all --signal=SIGKILL`.

   Tried with `TimeoutStopSec=3s` and a main process that ignores SIGTERM: the stop took 3.2 s and ended in SIGKILL;
   a main process that exits on SIGTERM stopped in 18 ms with its child killed; `--kill-whom=all --signal=SIGKILL`
   left the cgroup empty in 6 ms.
5. **Work directory: ACLs, no shared group and no copy.** The install step creates `/var/lib/ymir-train/` (root,
   0755) and `/var/lib/ymir-train/<owner uid>/` owned by the node owner (0750, ACL `u:ymir-train:--x`). The
   supervisor creates each session directory there (named by the SHA-256 of the job id, as in bwrap mode), owned by
   the owner, with:
   - `in/` for everything the driver fetches (checkpoints, data): owner `rwx`; ACL and default ACL
     `u:ymir-train:r-x`, so the trainer can read and never write what it trains on (tried: files created there get an
     effective `r--` for the named user);
   - `out/` and `state/` for what the trainer writes (deltas, `opt-state/`, snapshots): ACL and default ACL
     `u:ymir-train:rwx` and `u:<owner>:rwx`, so the driver reads deltas and the supervisor deletes old rounds.

   The checkpoint and data paths of protocol 3 point into `in/`, outputs into `out/`; paths stay relative to the
   session directory on the lend socket, and the trainer sees host paths (there is no `/work` remap). **Accounting
   is the same as bwrap mode**: usage is the allocated size (`st_blocks`) of every file under the session directory,
   whoever owns it, walked by the supervisor; `budget` grants cover fetches into `in/`; and anything the supervisor
   cannot stat (a trainer that removed the owner's access from its own files) counts as over the cap: immediate
   SIGKILL, `disk`. A project quota on `/var/lib/ymir-train`, where the filesystem has them, is an optional backstop.
6. **Scope: any supervisor that follows this document**, not only ymird. After the one-time root install the
   supervisor needs no privilege beyond connecting to the socket as the owner and the polkit `stop` and `kill` verbs
   on the trainer instances. On a Ymir node the names are `ymir-train`, `ymir-trainer.socket` and
   `ymir-trainer@.service`; another supervisor's install may use its own names with the same properties. One lender
   per node either way (`MaxConnections=1` and the reservation).
7. **Devices: `DevicePolicy=closed` with `DeviceAllow=`, and no `PrivateDevices=yes`.** `PrivateDevices=yes`
   builds a new `/dev` with only pseudo devices, and `DeviceAllow=` does not put the NVIDIA nodes back. So the host
   `/dev` stays visible and the eBPF device policy allows exactly `/dev/nvidiactl`, `/dev/nvidia-uvm` and the
   `/dev/nvidiaN` of each lent GPU, read and write; not `nvidia-uvm-tools` (profiling), not `nvidia-modeset`, and
   `/dev/nvidia-caps/*` (read) only on MIG systems. Paths, not `char-nvidia`: the `char-…` group names select by
   major number, and `nvidia`, `nvidiactl` and `nvidia-modeset` share major 195. Path entries need the nodes to exist
   when the instance starts, and `NoNewPrivileges=yes` stops the setuid `nvidia-modprobe` from creating
   `nvidia-uvm` on demand, so the install step makes them exist at boot (`nvidia-uvm` loaded and its nodes created,
   for example by `nvidia-persistenced` or a boot-time `nvidia-modprobe -u -c=0`).
8. **One-shot requests (`count`): the same socket and the same unit.** The connection's first request is still
   `hello`, followed by one `count` op instead of `open`. The supervisor takes **no GPU reservation** for it and
   sends no `abandon` (a take-back before or during a count is the immediate SIGKILL); the trainer does not
   initialise CUDA for a count, answers, and exits 0 on end of file (or on `close`). It is one unit, `DeviceAllow=`
   included: a template cannot vary its device list per connection, and a second socket would need a second
   template, since with `Accept=yes` the instances are named after the socket. The inputs go into `in/` of a
   directory of their own under `/var/lib/ymir-train/<owner uid>/` (same ACLs, removed afterwards); the result is
   the reply line, so nothing is written. With `MaxConnections=1` a count cannot run while a lend session holds the
   connection: systemd closes the extra connection at once, and the caller retries later (counts are cached per
   shard, tokenizer, `seq_len` and recipe, so this is rare). An installation that needs counts beside a session
   may add a second socket and template pair with the same properties; that is optional.

### Job record and lease

The coordinator uses a generic `JobRecord` and `JobBoard` from `weirdnet-agent` with its own payload, not Ymir's
`TrainJob`. Ymir's `ymir.train` record stays as it is for single-node jobs. These crates belong to the Weirdnet lead, so
the rest of this section is a list of **asks, not edits**. What Ymir's board (`weirdnet-agent` 0.5.14, `jobs`) does
today: one owner's op log, a record with `owner`, `dataset`, `base_revision`, a generic payload, a state of queued,
running, paused, failed, done or cancelled, a lease with a term, one checkpoint reference (`seq`, `step`, `root`, `bytes`,
`holders`), and claims that are majority-vote leases among that user's own devices with a role grant.

**Phase 1 (first pools): the requester's own devices are the coordinator, the standbys and the voters; every other
identity is a worker only.** That is exactly what the board's single-identity voting already does, so phase 1 needs
only small asks. The signed **round-start statement** carries a **node certificate issued by the requester's user
key** for the device that signs it, that device's **`DeviceGrant`**, and the **job record's hash** (`record_sha256`,
see "The lend socket on the wire"), together about 1 KiB. A worker, being no voter,
checks before it computes a round:

1. the certificate chain is **valid and not revoked**, and its **user equals the job's requester**. Weirdnet's
   `NodeCert` has no expiry today (see the asks below); until it has, "unexpired" is not checked;
2. the signing device holds the **training grant**: its `DeviceGrant` (weirdnet-sync's roster grant, signed by the
   requester's user key; the newest by `issued_at` wins) lists the role **`train.coordinator`**. A node certificate
   carries no role, so the grant travels beside it. The grant is weirdnet's, not a coordinator-defined format. The
   grant must be **fresh**: its `issued_at` at most **7 days** before the round start (ymird checks the same at `lend`);
   and the signing device must be **named in the job record's `coordinators`** (the coordinator or a standby). A
   valid, fresh grant alone is not enough: the user may grant `train.coordinator` to devices that have nothing to do
   with this job, and the list check is one lookup in a record the worker already holds;
3. the statement's **term is at least the highest term this node has persisted** for the job (the driver persists
   `(job, term, round)` before every round). A round start from a different named device than the last one must
   carry a **strictly higher** term. How far a standby jumps when it takes over (for example term + 2) is the
   coordinator's rule, not checked here: workers only require the strictly higher term, and they follow the highest
   valid term from any named device;
4. the **checkpoint root matches** the one it will fetch (recomputed from the manifest it verified, see above), and
   the job record hash matches the record it was lent for.

**Changing the coordinator list** means a new signed record, so a new `record_sha256`: a worker lent for the old
record refuses round starts that name the new one, and the driver lends again with the new record.

**Known limit of phase 1:** any **named** coordinator or standby can sign a round start with a higher term, so a
**compromised named device can fence out the real coordinator** (workers follow the highest term). The list keeps
this to the devices the job names rather than every device with the grant.
Phase 1 accepts that inside one user's devices; it is why phase 2 needs a lease proof signed by a voter majority.

**Revocation and freshness across identities.** A worker of another identity cannot read the requester's roster. It
sees a revoked certificate (the revocation is signed and travels with the certificate and the user's card), but it
cannot see that a grant was withdrawn, because a grant is withdrawn by a newer grant without the role. There is no
revocation proof to carry (absence of a newer grant cannot be proven), and weirdnet has no signed roster head yet. So
**the bound is grant age**: a `train.coordinator` grant counts only while its signed `issued_at` is at most 7 days old,
and the requester's full device re-issues it before then. A withdrawn grant therefore stops working within 7 days at
most. A coordinator's own 7-day membership term is consistent with this but is not the check: workers and ymird check
the signed `issued_at`. When weirdnet adds grant expiry, a `train.coordinator` grant must carry an `expires_at` no
later than `issued_at` + 7 days, and the age rule stays as the fallback for grants without one.

**Phase 2: cross-identity voting**, where voters come from several identities: an **odd** number of voters, **at least
three**, named by the pool's membership, with the lease proof below. Large items (checkpoint manifests, round logs) go
in the record **by hash**, because a record item is capped at 64 KiB.

| Ask of `weirdnet-agent` | Phase | Why |
|---|---|---|
| A **Recruiting** state between queued and running (and `Paused` for lost quorum, with a way back to `Recruiting`) | 1 | A job waits for a minimum of workers before round 0 and recruits again when quorum is lost |
| **Payload and record fields generic or optional**: `dataset` and `base_revision` are not meaningful for a job whose inputs are repository versions | 1 | They are fixed fields on the record today |
| **An append-only per-round log** attached to a job (round, included deltas' roots, checkpoint root, lease holder and term), items by hash | 1 | A signed round log; one checkpoint reference cannot carry it |
| **Checkpoint references with several roots** (shards and outer state), or one manifest root covering both | 1 | A resume needs the weights and the outer momentum |
| **Voting across identities**: voters are named by the pool's membership (an odd set of at least three), not only one user's devices with a role | 2 | A pool spans several users |
| A **lease proof** a non-voter can verify: the term, the holder and enough voter signatures | 2 | A worker must tell a stale coordinator from the current one without being a voter |
| The deny-list hook: claim and voting refuse candidates on a deny-list | 1 | See "Host deny-list" |
| **Grant expiry**: an optional `expires_at` on `DeviceGrant`, inside its signing bytes and versioned so existing grants still verify (and later on `NodeCert`) | 1 | "Unexpired" in the checks above needs it; until then a grant lasts until it is replaced or the certificate is revoked |
| **A portable grant chain**: one encoding of `(user public key, NodeCert, DeviceGrant)` and a public function that verifies it without a roster replica, returning the user id and roles | 1 | A worker of another identity, ymird and the coordinator check the same bytes the same way |
| **A portable signed job record**: a `JobRecord` export signed by the posting device, carrying that chain | later | So the record at `lend` and the board converge on one format |
| **A signed roster head**: the user key's signature over the roster's epoch and a digest of its certificates and newest grant per device, with a timestamp, small enough to travel in a round-start statement | 2 | Lets a worker of another identity see that a grant was withdrawn sooner than the 7-day age bound |
| **Golden vectors**, none of which exist today: the grant signing bytes (the CBOR of the signed tuple), the certificate and revocation texts, and `protocol::encode` of a `NodeCert` and a `DeviceGrant`, with fixed keys and the expected signatures, shipped with the portable chain | 1 | A second implementation must reproduce those bytes exactly to sign grants |

### Rollout on the Ymir side

Four steps, each gated by the one before.

1. **Model source.** A reference in the coordinator's scheme resolves through a model source (`[[model.source]]`,
   `docs/design/model-sources.md`). Only a **public version**, which is a milestone that passed the coordinator's eval
   gate (or a version a private repository's member may read), resolves. Internal checkpoints of a running job are
   not versions and `latest` never names one.
2. **Adapter add with the base check.** Lineage check against the loaded base, conversion, validation against the
   base GGUF, then `base_revision` and `base_quant` recorded from the base so P4a's check holds at every start.
3. **Canary.** `ymirctl models rollout add` with the adapter as a new version of a rollout. An adapter whose provenance
   origin is `external` is **capped at 10 percent** of new conversations unless Ymir's own `ymirctl eval --out` file
   passes (P4b's `--eval`) or the operator uses `--force`. This applies to `--canary PCT` too, which is uncapped for the
   operator's own adapters. The cap is on the version's provenance, so naming the adapter differently does not lift it.
4. **Promotion** is an ordinary weight change once the eval passes, with `rollback` as today.

The `eval` block in the lineage is shown by `adapter list` with its `measured_by` and does **not** lift the cap: it is
a held-out loss measured by a party the serving node does not control, not Ymir's checks on the pool's own tasks.

### Host deny-list

A deny-list names hosts that may never take a role in a training pool: **worker, standby, auditor, seed and
reservation target**. It is configurable per operator and enforced in two places: in node config, and when invites
are issued or accepted. In Ymir:

```toml
[train.deny]
peers = ["12D3Koo…"]            # peer ids (labels and hostnames change and can be spoofed, so they are not matched)
pinned = ["12D3Koo…"]           # entries that no command removes; only a hand edit of node.toml does
```

- **Matched on the peer id**, and a deny wins over any allow, any invite and any explicit `--node`.
- **"Denied" means never dialled**, not only never assigned. A host the operator has put off limits must not be
  connected to, probed or updated by this machinery, and a seed role is a dial. Ymir applies the list at the dial:
  `/ymir/train/1`, `/ymir/blobs/1`, the model-source fetch, `train run --node`, and the driver's session when it names
  a peer. A deny-listed peer's messages are dropped without an answer.
- **Fails closed.** A `[train.deny]` that does not parse disables lending and training on the node.
- **Never a reservation target.** ymird refuses a lend whose `nodes` include a denied peer, and a node that finds its
  own id in the list refuses to lend, in case the list is the pool's shared one.
- **The reference deployment has a host that must always be on it.** It is in the operator's `node.toml` as a `pinned`
  entry (configs are kept off-repo, see AGENTS.md), so no update, setup run or command takes it off.

The coordinator carries its own copy in the pool's invitation flow; the two lists are configured separately and
neither reads the other, so a mistake in one does not remove the other's protection.

### Progress and metrics

One schema for the supervisor's display, the driver's report and the delta. Progress lines (with the request's `id`)
and event lines:

```json
{"id":2,"progress":{"phase":"train","round":5,"step":37,"steps":200,"microbatch":4,"loss":2.31,"lr":1.9e-5,"grad_norm":0.8,
  "tokens":151552,"tok_s":9120,"step_ms":410,"mem_mb":{"used":7100,"peak":7400},"elapsed_ms":15170}}
{"event":"heartbeat","t_ms":1760000000000,"phase":"train"}
{"event":"log","level":"warn","message":"3 non-finite gradients skipped"}
```

Phases: `verify`, `load`, `train`, `encode`, `write`, `eval`. `progress` is sent at least every 5 s, and every 10 steps in
`train`. ymird exposes the latest line through `ymirctl train status` and keeps per-session totals (rounds done,
yielded, failed; tokens; GPU seconds). The numbers in a delta are computed by the trainer, the same ones the display
shows.

### Failures and exit codes

Every failure with a reply carries `{"error":{"code","message","retryable"}}`. **Only the errors marked "yes" under
"Ends the session" end the process**, with the exit code shown, after the reply: `stale_term`, `device`, `disk`,
`internal`, `yielded`, and `unsupported` when it answers a `hello` for another protocol version. Every other error
answers its one request and the session stays open for the next request; its exit code is used only by a one-shot
program (`aggregate`, a mock) that stops on it.

| Exit | `error.code` | Ends the session | Meaning | Handling |
|---|---|---|---|---|
| 0 | n/a | after `close` | After `close`; or a one-shot program that finished | Success |
| 10 | `refused` | no | This node cannot run it: recipe, architecture, dtype or build unsupported, or the model does not fit | Not retried here; the driver tells the coordinator |
| 11 | `bad_input` | no | A file fails its hash, tensor table or header cap, is a symlink, or is malformed; or a request is out of order (a `round` before `open` is done, or anything but `close` after a `count`) | Driver re-fetches (up to 3 times); then the round fails for this worker. Out of order is a driver bug: not re-fetched |
| 12 | `non_finite` | no | Loss, gradients or `x` not finite beyond the recipe's skip budget | The round is lost; counted against the worker; no delta; residual untouched |
| 13 | `stale_term` | yes | A round with a term below one already seen | Not retried; the driver resynchronises |
| 14 | `unsupported` | only for `hello` | An unknown field in a request, an op or value this build does not implement (for example `salvage: true`), or a `hello` for another protocol version | Not retried |
| 20 | `oom` | no | CUDA out of memory | Retried once with half the micro-batch (`grad_accum` doubled); the retry is recorded in `delta.json`; then `refused`-like |
| 21 | `device` | yes | CUDA or driver error, device lost, ECC (the CUDA context cannot be trusted afterwards) | Lend faulted; cooldown; owner alerted |
| 30 | `disk` | yes | No space in the work directory | Round fails; the supervisor cleans old rounds |
| 70 | `internal` | yes | An unhandled exception (traceback on stderr) | One retry on a fresh process; then the job's attempt is spent |
| 75 | `yielded` | yes | The round was given up on `abandon`; carries `steps_done` (optional, missing means 0) | Not a failure: no attempt spent |
| 137, 143 | n/a | yes | Killed (SIGKILL, SIGTERM) by the supervisor | `yielded` when an `abandon` was sent; `disk` for the work-directory cap; else `internal` |

Exits 70 and 75 are `EX_SOFTWARE` and `EX_TEMPFAIL` from `sysexits.h`. The others are this protocol's own and stay clear
of sysexits (64 to 78) and of the shell's 126 to 165.

### Sync inside a site

The coordinator's job model has `method: sync` for several GPUs on one machine or one LAN. On one machine the trainer
handles it alone (`devices` in `open`, FSDP or DDP; one rank 0, abort flag all-reduced). Across machines on a private
link (the Nov 25 design above) the same trainer would run ranks on two nodes with a rendezvous address, which needs a
second reservation and a link probe. That is a later slice and keeps the Nov 25 section's configuration rules (an
address on a private interface, never a default route).

### Packaging the Python and CUDA environment

The trainer is a pinned environment, never installed system-wide, **never shared with another tool's environment**
(in particular **never the vLLM venv**, which pins its own torch), and not part of the ymird package. It is pinned
by build: `[train.torch] build` must equal what `hello` reports and the lock file hash must match.

- **What ships.** The external trainer package arrives as a **pinned, signed artifact**: `[train.torch]` names its
  SHA-256 and the Ed25519 key it must be signed by, and `ymirctl train torch install` refuses an artifact whose hash or
  signature does not match. Ymir does not fetch it from any fixed location; the operator supplies it. It carries its
  recipes, the codec, `aggregate`, golden transcripts, a mock trainer, and **one lock file per architecture** with exact
  versions and hashes. `ymirctl train torch install` (new) creates a virtual environment under
  `~/.local/share/ymir/trainer/torch-BUILD/` with `pip install --require-hashes --only-binary=:all:` (no source
  builds, no build-time code execution), using a standalone CPython (3.12, pinned). Only a node that opts in to lend
  gets it.
- **x86_64 with an NVIDIA GPU.** torch **2.11.0 with CUDA 12.8** (sm_75 to sm_120). Measured on an RTX 3060 (12 GB,
  2026-11-25): an 820 MB wheel plus several GB of `nvidia-*` packages, 6.7 GB on disk; budget 7 GB plus the work
  directory. **Candidate:** 2.14.0+cu132 on x86_64 too, for one torch everywhere, if its arch list covers the x86 GPUs
  in use and the nodes' drivers meet CUDA 13.2's minimum; until that is checked, 2.11.0+cu128 stays the x86_64 lock.
- **aarch64 with an NVIDIA GB10 (sm_121).** torch **2.14.0 with CUDA 13.2**: the wheel
  `torch-2.14.0+cu132-cp312-cp312-manylinux_2_28_aarch64.whl`, sha256
  `ace5d911d05b47e8c673ade02ff1736c70c66c3fa97cf85fe3d70d28c302799c` (the starting point for the lock file; not yet
  verified to be the exact set that ran). Reported working for bf16 matmul and backward on a GB10 node by the
  coordinator's maintainers. Before any job on such a node: `torch.cuda.get_arch_list()` must include `sm_121`, and
  the golden transcripts and the converter's golden test must pass. The `nvidia-*` and `triton` wheels are
  hash-locked like torch itself. CUDA 12.8 builds stop at sm_120, so the old x86_64 pin cannot be reused here. Disk and
  download are of the same order.
- **Not at first.** AMD (ROCm), Apple (MLX/MPS), Windows and FreeBSD trainers. `hello` reports devices, so a driver can
  say "no suitable device" cleanly.
- **Network and updates.** The artifact is checked by hash and signature before anything is unpacked. Its dependency
  wheels are pinned by hash in its lock file and fetched through `ymirctl`, once, at install; the running trainer has no network. A new build is a new environment beside the old one.
- **Disk for a round** (per worker, planning figures): the checkpoint (2P bytes in bf16, 4P in fp32), optimizer state
  for `full-ft` (8P) and the residual (4P), the delta (P in int8), plus the previous round until its delta is
  included: roughly 20P for `full-ft` (20 GB at 1B parameters), well under 1 GB for `adapter`.
- **Determinism.** `deterministic: true` sets `torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG` and
  disables TF32; it costs speed and is for auditors. It does not make results equal across GPU architectures;
  auditors compare within tolerance, on the same hardware class, from short windows (`snapshot_every` writes
  intermediate states a replay can start from; `replay` is a `round` whose checkpoint is a snapshot).

### Testing without a GPU

- **The package's golden transcripts and mock trainer** (above) run in the CI of both supervisors: ymird's lend,
  signal timing, escalation, sandbox flags (against a stub launcher), deny-list, `yielded` and late-abandon paths; and
  the coordinator's supervisor.
- **The package's own tests** run on CPU with a tiny random model: codec round trips and the error-feedback residual
  (including all-zero blocks, short final blocks, `q = −128` and non-finite scale rejection), aggregation of two
  workers equals one worker on the union for `adapter` with frozen A (exactly) and for `full-ft` (within the
  quantisation bound), byte-identical aggregation for a fixed order, term fences, `prev.accepted` commit and
  rollback, optimizer-state resume, symlink and tensor-table refusals.
- **The converter** against a GGUF built from a tiny model with a known adapter (applied by llama.cpp, matched to the
  torch forward pass), and a shape mismatch refused.
- **A first real round** is a single-worker adapter job on a node the owner clears (every real run on a serving node
  needs the project lead's OK, as for P3a).

### Slices, in order

1. **T0.** The `Trainer` trait, the package's mock trainer wired in, protocol 3 in ymird, the narrow lend socket (`profile`,
   `lend`, `budget` and the `reclaim` event), reclaim and the timing, the dedicated spawn thread, `[train.deny]`,
   `allow_requesters` from the signed record, per-requester throttling, the signed-sequence check. Ymir only; testable in CI.
2. **T1.** The converter and `models adapter add --from SCHEME:...`, with the 10 percent rule and the GGUF-sibling
   check.
3. **T2.** The trainer package: `adapter` v1, the raw codec, `hello` to `round` on one GPU; then `full-ft` with
   `int8-ef`.
4. **T3.** `ymirctl train torch install` and the sandbox install step, including the GB10 checks above.
5. **T4.** A first real single-worker round on a cleared node; then two workers through the coordinator.
6. The `weirdnet-agent` phase 1 asks are needed before multi-worker pools; the phase 2 asks before pools across
   several requesters.

### Provisional choices for first tests

A coordinator may start with these simplifications, under the conditions given:

- **Deltas carried inside the coordinator's own message, up to 8 MiB.** Accepted between the driver and the
  coordinator only. The delta is still the files above with their content root, and the signed statement still binds
  that root and `delta.json`'s sha256. Nothing crosses the trainer pipe or the lend socket inline (files only, lines of
  at most 1 MiB), and nothing that size goes into a board record (64 KiB items).
- **A checkpoint as one f32 file.** Accepted while it is at most 2 GiB: one safetensors file in the checkpoint layout,
  with `checkpoint.json`, the outer state in `outer/` once there is momentum, and `checkpoint.root` computed over the
  entry list as usual. Above 2 GiB it must be sharded.
- **Coordinator job state in memory.** Accepted for test pools only. Workers persist the highest term they have seen,
  so a restarted coordinator that forgets its term is fenced out until it starts above it; at least the term must be
  kept durably, and real pools need the board (or another durable store) so a standby can take over.

### Open questions

The round-2 review answered the earlier questions (the domain string, the signed lineage fields, the lend-socket
shape, data packing, the phase 1 lease and `converted_from`); the answers are folded in above. Still open:

1. **Throttle numbers.** Is 4 lends per requester per hour, with backoff to an hour after a fault or reclaim, right
   for the first pools?
2. **One torch everywhere.** Does 2.14.0+cu132 on x86_64 cover the x86 GPUs and drivers in use, so the x86_64 lock
   can move to it?
3. **The GB10 wheel set.** Confirm the exact wheel set (torch, `nvidia-*`, `triton`, with hashes) of the reported
   run, so the aarch64 lock file is the one that was tested.
4. **Phase 2 lease proof.** Its format (term, holder, voter signatures) and size under the 64 KiB item cap.

## Order (confirmed 2026-11-22)

Smallest useful end-to-end slice first. Slices 1 and 2 together give a complete loop with no new GPU
scheduling: generate a dataset through the pool, train an adapter by hand on a machine that is not serving,
serve it as an adapter, and score it against the base through the pool.

1. **P1: JSONL batch, teacher integrity, manifest, resume, and `ymirctl eval`.** Ymir only, no Weirdnet change
   needed to start, usable on day one.
2. **P4a: LoRA adapters on a loaded base (llama.cpp first).** Built (2026-11-23). Small Ymir change; asks the lead for the
   `weirdnet-backends` adapter arguments. Closes the loop.
3. **P2: consented conversation export.** Built on the Ymir side (2026-11-24); the flag record is shared with Bragi.
4. **P3a: reserve a node and run the external trainer on it, one node, no hand-off.** Built (2026-11-24) on the
   `weirdnet-backends` 0.4.3 reservation, tested with a mock trainer; each run on a serving node needs the lead's OK.
5. **P4b: versions, canary weights and rollback**, gated by P1's eval. Built (2026-11-24) against mock models.
6. **P3b: synced training job record and checkpoint resume.** Built (2026-11-25, synced 2026-11-26) on
   `weirdnet-agent` 0.5.14's `jobs` board, tested with a mock trainer.
7. Optional, later: two-node data-parallel LoRA over a private link (10 Gb/s or faster), never over Weirdnet. Designed
   (2026-11-25, above); waits on a second trainer and a node pair.
8. Multi-node training over Weirdnet with an external coordinator (decided 2026-12-14): a PyTorch trainer, rounds of H
   local steps, GPUs lent through the node reservation. Draft ([above](#external-pytorch-trainer-trainer-protocol-3)).

## Testing

- Unit tests for the JSONL formats, manifest, resume, export strip rules and flag semantics, under a temp
  `YMIR_HOME`.
- Integration tests in `ymir-testkit` against a fake pool with mock engines: a generation run with a stand-in
  answer (excluded), a cached answer (skipped), retries, resume; an eval comparing two mock models; an adapter
  advertised in the catalog.
- No test downloads a model, starts a GPU backend or trains. The llama.cpp trainer is tested against a fake
  `llama-finetune`; a real-trainer run happens only on a node the lead has cleared.

## Decisions (2026-11-22, m3talsmith)

1. **Trainer** (updated by m3talsmith 2026-11-24): upstream llama.cpp full fine-tuning, then a conversion step that
   extracts a LoRA adapter from the fine-tuned weights, pinned to one specific llama.cpp build. Ymir refuses a
   trainer that reports another build (`[train] build`). The adapter is a GGUF LoRA, which P4a serves on llama.cpp.
   A PEFT/TRL trainer for vLLM can come later behind the same interface (P3a). The decision of 2026-11-22 was
   llama.cpp's finetune.
2. **Non-goal:** reworded in [DESIGN.md](../DESIGN.md#non-goals) to "Ymir feeds, schedules and serves a
   separate trainer".
3. **First dataset and eval topic:** "Decentralized networks: how they work". Datasets stay configurable and none
   is built in; the tests use a small synthetic fixture on this topic (`crates/ymir-testkit/tests/fixtures/decentralized-networks.jsonl` as batch input, and `decentralized-networks.dataset.jsonl` with its manifest as a dataset `train run` takes). That one renders to 256 tokens, too few for a real `llama-finetune` step; `decentralized-networks-large.dataset.jsonl` (16 conversations, 1297 tokens with Qwen2.5's template) is the one for a first real run. Sources for the real dataset can be fetched
   by m3talsmith when needed.
4. **Conversation training flag (P2):** the Bragi toggle comes after Bragi v1; the Ymir side of P2 can be built
   before it, but nothing is exported until a conversation can be flagged.
5. **Version traffic weights (P4b):** in Ymir's `balance` for now (see the proposal below).
6. **White paper:** committed under [`docs/whitepaper/`](../whitepaper/) by m3talsmith. The proposals this plan
   implements are in [`sections/10-training.tex`](../whitepaper/sections/10-training.tex).

## Decisions (2026-11-24, m3talsmith)

7. **Trainer pin and special tokens** (updated by m3talsmith 2026-11-24): patch `llama-finetune` in Ymir's
   trainer build to tokenize with `parse_special = true`, staying on b12628, and drop the patch once upstream
   releases the fix and the pin moves past it. This replaces the same day's first answer (move the pin, no local
   patch), because no upstream build has the fix: `examples/training/finetune.cpp` calls `common_tokenize(ctx, params.prompt,
   true)` (`parse_special` defaults to false) at b12628, at the latest build b12680 and at `v1.0.0`, and the file
   was last changed in ggml-org/llama.cpp#20834 (2026-07-23). The fix in flight is draft
   ggml-org/llama.cpp#31258 (LoRA fine-tuning with a chat-rendering path that tokenizes with `parse_special =
   true`), not merged. The patch is
   [`packaging/engines/patches/llama-finetune-parse-special.patch`](../../packaging/engines/patches/llama-finetune-parse-special.patch),
   applied by `engine.py build --trainer` only and required by `trainer.py`. The trainer and the bundled
   serving engine share one pin ([`packaging/engines/llama.cpp.toml`](../../packaging/engines/llama.cpp.toml):
   `engine.py build --trainer` builds `llama-finetune` at it, and `trainer.py` refuses any other build), so a later
   pin move moves the serving engine too, and needs the Inkling checks in [DESIGN.md](../DESIGN.md) redone at the new
   build. `weirdnet-backends` does not pin a llama.cpp build.
8. **Releases ("Just release"):** once work is on main and CI is green, agents tag, publish and release without
   waiting for m3talsmith's approval, following AGENTS.md. This replaces "nothing publishes without m3talsmith's
   OK" from 2026-11-22.

### Proposal: where version weights could live later

Weights in Ymir's `balance` keep P4b inside this repo: the pool policy names versions and a weight each, and
`balance` picks a version before it picks a replica. Two alternatives, for later and only with the Weirdnet lead:

- **In the `weirdnet-agent` pool**, as a weighted choice between catalog entries that share a version family.
  Every Weirdnet app would get canaries, at the cost of a protocol change (catalog entries would need a family
  and a version).
- **On the client**, where the app picks a version per conversation (sticky), so one conversation never mixes
  versions. This is simpler to reason about for evals but needs every client to agree on the rule.

Either way, a conversation should stay on one version once it starts, and answer-cache keys must include the
version.
