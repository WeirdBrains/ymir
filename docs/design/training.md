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
(approved by Michael 2026-11-24; `Supervisor::reserve`/`release`, node/1 `Reserve`/`Release`, `Capability::reserved`).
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

> **Status: Draft** (llm dev for Ymir, 2026-12-14). Nothing in this section is built. It is written to be reviewed by
> the maintainers of the external coordinator before either side codes against it; the places where it departs from
> what the coordinator's design asked for are called out under "Where this draft pushes back", and the questions that
> need an answer are at the end.

**Decision (m3talsmith, 2026-12-14).** Multi-node training in Ymir uses an external PyTorch trainer, driven by an
external coordinator and worker daemon (the "coordinator" below), over the trainer protocol defined here. This replaces the 2026-11-22 llama.cpp-only decision for multi-node work
only. Single-node training stays on `llama-finetune` (P3a, P3b) for now. The Nov 25 "two-node data-parallel LoRA"
design above (a rendezvous over a private link) is superseded by this section: its private-link case becomes the
`sync` method inside one site (see "Sync inside a site"), and its "interface 3" is replaced by the interface 3 below.

The coordinator's own design (its job model, its DiLoCo-style rounds and its lineage records) is not part of this repo
and this section does not repeat it. It specifies what Ymir needs to be a good host: the trainer's interface, how
Ymir lends a GPU and takes it back, and the formats that cross the boundary.

### What is settled and where it lands

These positions were agreed with the coordinator's maintainers before this draft. Each links to the part that makes it concrete.

| Position | Made concrete in |
|---|---|
| A job picks one recipe from a signed set (full fine-tune, adapter, continued training) and carries parameters only, never code | "Recipes and job parameters" |
| Inner optimizer and schedule, H inner steps per round, a Nesterov SGD outer step, target rounds, a versioned delta codec | "Recipes and job parameters", "Deltas and the codec" |
| GPUs are lent only through `Supervisor::reserve`, opt in per node, under the node owner's identity; when serving needs the GPU back the worker gives up the round | "Lending the GPU and taking it back" |
| Every signed delta carries the lease's fencing term and the checkpoint root it was computed from; also H, dtype and optimizer-state continuity | "Deltas and the codec" |
| Checkpoints and deltas are safetensors, sharded and content-addressed; lineage ties the safetensors base to the GGUF `base_revision` and `base_quant` Ymir serves | "Checkpoints, lineage and the GGUF bridge" |
| GGUF LoRA conversion happens on the Ymir side at adapter add | same, with conditions |
| A generic `JobRecord` and `JobBoard` in `weirdnet-agent` carry a coordinator-defined payload, not Ymir's `TrainJob` | "Job record and lease" (asks, not edits) |
| Rollout: model source, then adapter add with the base check, then a canary capped at 10% without an eval; only eval-gated milestones become public versions | "Rollout on the Ymir side" |
| A configurable host deny-list covers worker, standby, auditor, seed and reservation-target roles | "Host deny-list" |

### Where this draft pushes back

1. **LoRA aggregation: freeze A, average B (recipe `adapter` v1), and keep "average B·A and re-factor by SVD" for a
   later recipe.** Averaging B·A and re-factoring is correct for one round but breaks the next: the factorisation
   has a gauge freedom, so the workers' AdamW moments no longer match the new factors and must be reset every round,
   the truncation to rank r throws away part of the average each time, and Nesterov momentum has to live in the full
   d_out × d_in space. Freezing A makes the average exact (mean(B_i)·A = mean(B_i·A)), keeps momentum and moments
   in the small B space and halves the upload. See "LoRA aggregation".
2. **GGUF conversion at adapter add is right, but two conditions come with it.** It must be a converter in Rust
   inside `ymir-core`, not Python on every serving node, and a safetensors base does not map to one GGUF: the
   lineage has to name which GGUF revisions and quantisations it vouches for, and say who vouches. See "The GGUF
   bridge".
3. **"Serving needs the GPU" has no signal today.** `Supervisor::reserve` stops the engines and refuses every start
   on the node until `release`; nothing says "someone wants the model back". This draft defines the signal (demand
   for a displaced model, a window ending, or the owner) and the timing, and it makes the trainer process exit after
   it gives up a round, because only process exit reliably returns CUDA memory. See "Lending the GPU".
4. **The reservation is per node and per session, not per round, by default.** A reserve stops the engines, and
   reloading a multi-GB model takes about as long as a round of a few hundred steps. Lending a node that serves is
   therefore a window the owner opts into, not a per-round loan. Per-round lending is available for nodes that serve
   nothing between rounds. See "Lending the GPU".
5. **Adapter jobs should not use the int8 codec.** An adapter's B matrices are under 1 percent of the model; int8
   saves megabytes and adds quantisation noise to the few numbers that matter. The int8 codec with error feedback
   is for full fine-tune and continued training.
6. **A coordinator's eval gate does not lift Ymir's 10 percent cap.** The gate measures held-out loss on a coordinator the
   serving node does not control. The cap lifts only on Ymir's own `ymirctl eval` against the pool's tasks, or the
   operator's `--force`. See "Rollout on the Ymir side".

### One Trainer abstraction

Ymir has one trainer abstraction with two backends. The existing llama.cpp backend does not change. The PyTorch
backend adds a session mode, because a multi-round job needs a process that survives between rounds (CUDA start-up
and model load cost tens of seconds; AdamW moments and the error-feedback residual live in it).

```rust
// crates/ymir-core/src/train/trainer.rs (new; the existing `train.rs` spawn code moves behind it)
#[async_trait]
pub trait Trainer: Send + Sync {
    /// What the program is: engine, pinned build, interface, and what it can do.
    async fn version(&self) -> Result<TrainerVersion>;                 // interface 1, 2 and 3
    /// One run to the end on this node: P3a and P3b today. llama.cpp: `train` then `extract-lora`.
    async fn run(&self, spec: RunSpec, ev: &dyn EventSink) -> Result<RunOutcome>;
    /// A long-lived session for round-based jobs. Backends without rounds return `Unsupported`.
    async fn open(&self, spec: SessionSpec, ev: &dyn EventSink) -> Result<Box<dyn Session>>;
}
#[async_trait]
pub trait Session: Send {
    async fn round(&mut self, spec: RoundSpec, ev: &dyn EventSink) -> Result<RoundOutcome>; // delta files, report
    async fn abandon(&mut self, reason: Abandon, grace: Duration) -> Result<()>;           // give the round up
    async fn close(self: Box<Self>) -> Result<()>;
}
```

| | llama.cpp backend (interfaces 1 and 2) | PyTorch backend (interface 3) |
|---|---|---|
| Use | Single node, one run; P3a and P3b | Rounds for an externally coordinated pool; single node later, as a one-worker pool |
| Process | One program run per stage (`train`, `extract-lora`) | One long-lived process per session |
| Base and checkpoints | F32 GGUF; per epoch, `ymir-train-checkpoint/1` | safetensors shards; per round, `ymir-train-checkpoint/2` (below) |
| Adapter | Full fine-tune, then truncated SVD to a rank | LoRA trained directly (B trained, A frozen); GGUF at adapter add |
| Cancel | SIGTERM, then a kill after `CANCEL_GRACE` (10 s) | `abandon`, SIGUSR1, SIGTERM, SIGKILL; exits 75 |
| Job record | `ymir.train` (`TrainJob`) on the `jobs` board | generic `JobRecord` with a coordinator-defined payload, owned by the coordinator |
| Selection | `[train] trainer` as today | `[train.torch]`, only for a session a driver opens |

`TrainerVersion` gains `interface: 3`, `engine: "pytorch"` and a `capabilities` object (below). A single-node `train run`
refuses an interface 3 trainer with a message until single-node torch is built; a session refuses an interface 1 or 2
trainer. Two backends behind one trait keeps the reservation lock, the work directory, the event sink and the
progress display in one place.

### Who does what, and the process boundary

Three parties, two boundaries.

```text
 Driver                          ymird (lender, supervisor)                 Trainer (child process)
 external worker daemon, <---->  reservation, lock file, signals,   <---->  PyTorch, stdio JSON lines,
 holds the keys and the           work directory, deny-list,                 no keys, no network, files
 coordinator session              metrics, timeouts                          only under its work directory
        control socket (owner only)               stdin / stdout (protocol 3)
```

- **The trainer holds no keys and opens no sockets.** It reads and writes files under one work directory and speaks
  JSON lines on stdin and stdout. It does not sign anything and does not talk to the swarm.
- **The driver** (the external worker daemon) owns the coordinator session, fetches checkpoints and data
  into the work directory, signs deltas with the node's key, and uploads them. It reaches ymird over the control
  socket, which is owner-only (mode 0600, the same OS user). It is never exposed on Weirdnet: a lend request comes
  from a process on the owner's own machine or not at all, which is how "under the node owner's identity" holds.
- **ymird** reserves the GPU, starts and supervises the trainer, relays and validates the driver's requests (paths
  must be inside the work directory; unknown fields are refused), and decides when the GPU goes back.

Why the trainer speaks stdio JSON lines rather than a socket or a CLI per stage:

- A CLI per stage (what llama.cpp gets) pays CUDA start-up and model load on every round and cannot keep optimizer
  state or the residual in memory.
- A socket adds a listener that must be authenticated and bound to loopback; stdio is private to the parent, and
  end of file on stdin is a reliable "the parent is gone", which ends the process and frees the GPU.
- It is the framing Ymir already uses for model sources (`docs/design/model-sources.md`): one JSON object per line,
  an `id` on each reply, exactly one of `ok`, `progress` or `error`, stderr as free text of which ymird keeps the
  last 20 lines. One parser and one set of tests for both.
- Tensors never travel over the pipe. Everything big is a file in the work directory; the pipe carries paths,
  hashes, numbers and small reports. Lines are at most 1 MiB.

A restart of ymird ends the session: ymird's death closes the pipe, the trainer exits, and the round is lost, which
the round semantics already tolerate. The reservation survives the restart through the lock file as it does for a
single-node run, and ymird releases it at start if no driver reconnects within 60 s.

Inside one machine with several GPUs (`devices` in `open`) the trainer starts its own worker processes with
`torch.distributed` (FSDP or DDP). They are the trainer's business; only rank 0 speaks the protocol.

### Recipes and job parameters

A **recipe** is code that ships inside the pinned trainer build, listed in a `recipes.json` that the release signs:
name, version, the parameter schema (types, bounds, defaults), the architectures it supports, the data format, what
is trained, what a delta contains, and how deltas merge. A job names `{name, version, sha256}` of a recipe and
supplies parameters. The trainer refuses any recipe it does not have at that hash, validates the parameters against
the schema (unknown keys are errors), and has no way to load code from a job: no `trust_remote_code`, no pickle
(weights and optimizer state are safetensors; data is JSONL or safetensors; `torch.load` is not used on job input),
and model architectures only from transformers' built-in classes on the recipe's list.

| Recipe (v1) | Trains | Data | Delta carries | Merge |
|---|---|---|---|---|
| `full-ft` | Every parameter | Chat JSONL, rendered with the base's chat template (jinja2, sandboxed), loss on assistant tokens | All parameter changes, int8 with error feedback | Weighted mean, Nesterov outer step |
| `continued` | Every parameter | Plain text, packed to the context length, loss on all tokens | Same as `full-ft` | Same |
| `adapter` | LoRA `B` matrices on the linear projections; `A` frozen (below) | Chat JSONL, as `full-ft` | `B` only, raw `f32` | Weighted mean of `B`, Nesterov outer step on `B` |

The parameters a job supplies. Everything else in the coordinator's job payload (pool policy, trust, output,
licences) is the coordinator's and does not reach the trainer.

```json
{
  "recipe": { "name": "adapter", "version": 1, "sha256": "<recipes.json entry>" },
  "base":   { "arch": "qwen2", "root": "<checkpoint root>", "gguf": [ { "revision": "sha256:ab12cd34ef567890", "quant": "Q4_K_M", "by": "manifest" } ] },
  "inner":  { "optimizer": "adamw", "lr": 2e-5, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0,
              "schedule": { "kind": "cosine", "warmup": 0.05, "min_ratio": 0.1 },
              "grad_clip": 1.0, "seq_len": 2048, "micro_batch": 4, "grad_accum": 8 },
  "steps":  { "H": 200, "min": 50, "max": 800 },
  "outer":  { "optimizer": "nesterov_sgd", "lr": 0.7, "momentum": 0.9 },
  "rounds": { "target": 20 },
  "dtype":  { "compute": "bf16", "master": "fp32", "tf32": false },
  "codec":  { "name": "raw", "version": 1, "dtype": "f32" },
  "lora":   { "rank": 16, "alpha": 16, "targets": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
              "a": { "init": "kaiming_uniform", "seed": 7, "root": "<root of the A tensors>" } },
  "data":   { "format": "chat-jsonl", "seed": 99 }
}
```

- **Schedule.** The learning rate is a function of job progress, `p = (round + i / H_assigned) / rounds.target` for
  inner step `i` of a round in which this worker was assigned `H_assigned` steps. A worker whose H was scaled to its
  speed, or that missed a round, is therefore on the right point of the schedule without a global step counter.
- **Outer step.** Defaults from the DiLoCo paper (outer learning rate 0.7, Nesterov momentum 0.9) as starting
  points to be measured in the first pools, not as settled values. The outer step runs on the coordinator (see "Aggregation").
- **Dtype.** The trainer computes in `dtype.compute` with `master` weights in `fp32` for `full-ft` and `continued`;
  `adapter` keeps B in `fp32` and computes in `compute`. Both are recorded in every delta.
- **Resource estimate.** Each recipe has an estimator the driver and ymird call before a round
  (`estimate` op: GPU memory, disk, a step time guess for the device). It feeds `Needs` on the job (`gpu_mem_mb`,
  `disk_mb`). Rough figures for planning, not measurements: full fine-tune with AdamW needs about 16 bytes per
  parameter before activations (bf16 weights 2, fp32 master 4, two fp32 moments 8, gradients 2), so about 16 GB for
  1B parameters and 48 GB for 3B; an adapter needs about 2 bytes per parameter for the frozen base plus
  activations, a few GB for 1B and under 12 GB for 3B at short sequences. First pools should therefore be adapter
  jobs; full fine-tune of 1B and up needs a 24 GB card or a unified-memory machine.

### The session protocol (version 3)

JSON lines on stdin and stdout, in the style of the model-source protocol. Requests carry an `id`; every request gets
exactly one terminal reply (`ok` or `error`) with that `id` and any number of `progress` lines before it. Lines
without an `id` are unsolicited `event` lines (log lines and heartbeats). stderr is free text and is kept for error
messages. Unknown fields in a request are an error; unknown fields in a reply are ignored, so the trainer can add
fields within a protocol version.

| Op | Request carries | Terminal reply |
|---|---|---|
| `hello` | `protocol: 3` | `ok`: engine, build, lock hash, torch, CUDA, Python, recipes, codecs, dtypes, devices, `deterministic`, `sync` |
| `estimate` | recipe, parameters, base summary, devices | `ok`: `gpu_mem_mb`, `disk_mb`, `step_ms` (a guess), or `error refused` |
| `open` | job id, recipe, parameters, base files (path, size, sha256), root, work directory, devices, seed | `ok`: parameter counts, memory used; or `error` (the base fails its hashes, the recipe is unknown, it does not fit) |
| `round` | round, term, checkpoint (directory, root, files with sha256), data shard, steps, progress offset, `clip_norm`, `prev`, `reset_optimizer`, `snapshot_every`, output directory | `ok`: the delta's directory and report hash; or `error` |
| `abandon` | round, reason, `grace_ms` | `ok` (the round's own reply is `error yielded`) |
| `eval` | checkpoint, held-out set, limit | `ok`: loss, tokens. Coordinator use; reserved for later |
| `close` | nothing | `ok`, then the process exits 0 |

A session in lines:

```text
-> {"id":0,"op":"hello","protocol":3}
<- {"id":0,"ok":{"protocol":3,"engine":"pytorch","build":"ymir-torch-0.1.0","lock_sha256":"…","torch":"2.11.0+cu128",
    "recipes":[{"name":"adapter","version":1,"sha256":"…"}],"codecs":[{"name":"raw","version":1},{"name":"int8-ef","version":1}],
    "dtypes":["bf16","fp16","fp32"],"devices":[{"index":0,"name":"…","cc":"8.6","mem_mb":12288}],"deterministic":true,"sync":false}}
-> {"id":1,"op":"open","job":"j-123","recipe":{…},"params":{…},"base":{"dir":"/w/base","root":"…","files":[…]},"work":"/w","devices":[0],"seed":1234}
<- {"id":1,"progress":{"phase":"verify","done":3,"total":3}}
<- {"id":1,"ok":{"params":1236000000,"trainable":18000000,"mem_mb":4100}}
-> {"id":2,"op":"round","round":5,"term":3,"checkpoint":{"dir":"/w/ckpt-5","root":"…","files":[…]},"data":{"dir":"/w/data","files":[…],"shard":"w2/r5","seed":4417},
    "steps":200,"progress":0.25,"clip_norm":null,"prev":{"round":4,"status":"accepted"},"reset_optimizer":false,"out":"/w/out-5"}
<- {"id":2,"progress":{"phase":"train","step":37,"steps":200,"loss":2.31,"lr":1.9e-5,"grad_norm":0.8,"tokens":151552,"tok_s":9120,"step_ms":410,"mem_mb":{"used":7100,"peak":7400}}}
<- {"id":2,"ok":{"delta":"/w/out-5","report":"delta.json","report_sha256":"…"}}
```

Round handling the trainer enforces:

- **Verify before load.** Every file of the checkpoint is hashed against the list in the request while it is read;
  a mismatch is `error bad_input` and nothing trains. The `root` in the request is not interpreted: it is an opaque
  string the trainer echoes into the report, so a delta is only ever tied to a checkpoint whose bytes were checked.
- **Term fence.** The session remembers the highest `term` it has seen for the job and refuses a `round` with a
  lower one (`error stale_term`, not retryable). The driver checks the same on its side.
- **Residual commit.** `prev` tells the trainer whether last round's delta was `accepted` or `dropped` (late,
  rejected, never uploaded). On `dropped` the error-feedback residual rolls back to its value before that round;
  on `accepted` it commits. The first round has no `prev`.
- **Optimizer state.** AdamW moments stay in the process between rounds and are also saved to
  `work/opt-state/` at the end of each round (safetensors, same dtype), so a restarted session picks them up when
  the next round's `checkpoint.root` continues the same lineage. `reset_optimizer` is set by the driver after a
  rollback or a missed round; the trainer also resets on its own after an abandoned round and reports it.
- **No hidden state across lineages.** After a rollback to an earlier checkpoint, residual and moments are dropped.

### Deltas and the codec

A worker's contribution is a **pseudo-gradient**: `Δ = θ_start − θ_end` in `fp32` per trained tensor (as in DiLoCo),
written by the trainer into the round's output directory:

```text
out-5/
  delta-00001.safetensors      # per tensor: <name>.q (int8) + <name>.s (f32 scales), or <name> raw
  …
  delta.json                   # the report; its sha256 goes in the ok reply and in the signed statement
```

`delta.json` (`ymir-train-delta/1`) is written by the trainer and holds what only the trainer knows. Fields the
driver adds (identity, content roots, signature) are outside it:

```json
{
  "format": "ymir-train-delta/1",
  "job": "j-123", "round": 5, "term": 3,
  "checkpoint": { "root": "<as given>", "manifest_sha256": "…", "verified": true },
  "recipe": { "name": "adapter", "version": 1 },
  "steps": { "assigned": 200, "done": 200 }, "tokens": 1638400, "data": { "shard": "w2/r5", "seed": 4417 },
  "dtype": { "compute": "bf16", "master": "fp32", "tf32": false, "deterministic": false },
  "optimizer": { "state": "carried", "from_round": 4, "steps_since_reset": 1000 },
  "residual": { "state": "none" },
  "codec": { "name": "raw", "version": 1, "dtype": "f32" },
  "norm": { "pre_clip": 0.93, "clip": null, "post_clip": 0.93, "quant_rel_err": 0.0 },
  "metrics": { "loss_first": 2.41, "loss_last": 2.12, "loss_mean": 2.25, "grad_norm_p50": 0.81, "grad_norm_p99": 2.7,
               "nonfinite_steps": 0, "tok_s": 9080, "peak_mem_mb": 7400, "wall_ms": { "verify": 4200, "train": 82000, "encode": 900, "write": 700 } },
  "trainer": { "build": "ymir-torch-0.1.0", "lock_sha256": "…", "torch": "2.11.0+cu128", "cuda": "12.8", "device": { "name": "…", "cc": "8.6" } },
  "files": [ { "path": "delta-00001.safetensors", "size": 70123456, "sha256": "…" } ]
}
```

What the driver signs (encoding is the coordinator's; deterministic CBOR is the obvious choice) is a statement that binds,
at least: job id, round, **fencing term**, **checkpoint root**, worker identity and device, the delta's content root,
the sha256 of `delta.json`, `steps`, `tokens`, `dtype`, `optimizer` and `codec`, so the coordinator can weigh or reject a
delta on those fields alone. The coordinator accepts a delta only when `term` equals the lease's
current term and `checkpoint.root` equals the round's root; a stale coordinator's round can never be mixed into a
newer one.

**Optimizer-state continuity** (`optimizer.state`): `fresh` (first round), `carried` (moments continue from
`from_round`), `reset` (cleared: after an abandoned or dropped round, a rollback, a trainer restart without saved
state, or `reset_optimizer`). `steps_since_reset` lets the coordinator discount a delta computed on cold moments.

**The int8 codec (`int8-ef` version 1)**, for `full-ft` and `continued`. The job names it; the trainer refuses a
name or version it does not implement; a version change is wire-incompatible and bumps `version`. Fixed by version 1:

1. `x = Δ + e`: add the worker's error-feedback residual `e` (fp32, persisted with the optimizer state).
2. **Clip.** If the global L2 norm of `x` exceeds `clip_norm` (an absolute number the coordinator sets in the round
   request, derived from the norm of earlier accepted rounds), scale `x` down to it. The norm before clipping is
   reported as `norm.pre_clip`. The clipped-off part is discarded, not carried into the residual, or the bound would
   be defeated. The relation to the coordinator's norm bound: `clip_norm` is the worker-side bound, and the coordinator
   rejects a delta whose `pre_clip` exceeds a larger rejection bound (`reject_norm ≥ clip_norm`). An honest worker
   that clips is accepted with a flag; a delta that was already beyond the rejection bound is rejected and counted.
3. **Quantise** per block: flatten each tensor, cut it into blocks of 256 values, one `f32` scale per block
   `absmax / 127`, round to nearest even, clamp to ±127. The overhead is 4 bytes per 256 values, 1.6 percent.
   Tensors under 65 536 values (norms, biases) are sent raw in `f16` and need no scale.
4. **Residual.** `e' = x_clipped − dequant(quant(x_clipped))`, kept in memory and in `work/residual/` and committed
   or rolled back by `prev` (above).
5. **Decode** is `q × s` in `fp32`, exact in IEEE arithmetic, so every aggregator and auditor gets the same numbers
   whatever its hardware. (Encode may differ in the last bit between devices; nothing depends on it.)

Per-tensor scales are cheaper but let one outlier flatten a whole matrix to a few levels, which block scales
avoid. Stochastic rounding is not used, because error feedback already removes the bias and a seeded RNG would
make audits harder to compare.

### LoRA aggregation

There are three options. This draft recommends the second as the first `adapter` recipe.

| Option | Correct for one round | Keeps AdamW moments valid | Outer momentum lives in | Upload | Cost and risks |
|---|---|---|---|---|---|
| Average A and B separately | No: mean(B)·mean(A) differs from mean(B·A) by the covariance of the workers' A and B | Yes | A and B | A and B | Drifts from the intended update; small for small H, not zero |
| **A. Average B·A, re-factor by truncated SVD to rank r** | Yes, before truncation | **No**: the new factors are one choice out of a family (B·G, G⁻¹·A), so moments no longer match; reset every round | The full `d_out × d_in` matrix per target, fp32 | A and B | The mean of N rank-r matrices has rank up to N·r: truncating to r drops part of it every round; momentum is as large as the model; randomized SVD gives a different answer on different hardware, so a standby recomputing a round does not get the same checkpoint bytes |
| **B. Freeze A (shared), train and average only B** | **Yes, exactly**: mean(B_i)·A = mean(B_i·A) | Yes | B | B only, about half | Less expressive than training both; reported close in the literature |
| C. Average full weights, extract the adapter when publishing | Yes | Yes | Full weights | Full model | Defeats the point of an adapter job; it is `full-ft` plus Ymir's existing `extract-lora` |

On B: freezing a random A and training only B is LoRA-FA ([arXiv 2308.03303](https://arxiv.org/abs/2308.03303)), the
asymmetry result that B does most of the work ([arXiv 2402.16842](https://arxiv.org/abs/2402.16842)) and the
reason federated LoRA freezes A before averaging ([arXiv 2403.12313](https://arxiv.org/abs/2403.12313)). Whether it
loses quality on the target tasks is a measurement for the first pools; the `adapter` recipe is versioned so a v2 (option A, with
its resets accepted) can be added if the gap is real.

Specifics for `adapter` v1: B starts at zero and A is generated once at job creation and **shipped as a tensor** in
the round-0 checkpoint (`lora.a.root` in the parameters), not regenerated from the seed in each worker, because the
same seed gives different numbers on different devices and torch versions. The seed is recorded for reproducibility
only. `alpha` and `rank` are fixed for the job; `targets` are linear projections only (no embeddings or output head),
which is also what GGUF LoRA can carry.

### Aggregation and the outer step

The coordinator needs the same codec and tensor code as the workers, so the trainer package ships a second entry
point, `aggregate`, that is not a session: a one-shot program (`trainer aggregate --spec SPEC.json`) reading the
round's accepted deltas and the previous checkpoint with its outer state and writing the next checkpoint (weighted
by tokens, then the Nesterov step; `full-ft` and `continued` per tensor, `adapter` on B) plus a round report. Ymir
does not run it: it is the external coordinator's tool. It lives in the shared package so one implementation decodes
deltas for workers, auditors and the coordinator.

### Checkpoints, lineage and the GGUF bridge

**Checkpoint format (`ymir-train-checkpoint/2`).** A directory of safetensors shards, tensors never split across
shards, shards of at most 2 GiB with names sorted so the layout is deterministic, a `model.safetensors.index.json`,
and `checkpoint.json` listing every file's size and sha256, the round, the global step count, the recipe, the dtype
and the parent checkpoint. The coordinator's outer state (Nesterov momentum) is in `outer/` shards in the same
directory, so a checkpoint is enough to resume the job. The coordinator adds its own content roots when it builds the
manifest; `ModelFile` already carries both a `sha256` and a `content_root` per file (`model_source.rs`), so the
trainer's check (sha256) and the swarm's (content root) are bound by one manifest, and the `root` in a signed delta
is the manifest's content root of the checkpoint.

**Lineage** is the record in the manifest of every milestone, defined by the coordinator. For Ymir to use a result,
it needs these fields in it, beyond what the coordinator records for itself:

| Field | Why Ymir needs it |
|---|---|
| `base.safetensors_root`, `base.config_sha256`, `arch` | Name the exact weights trained, and the architecture's config, which the converter needs to map tensor names |
| `base.gguf: [{revision, quant, by}]` | The GGUF builds this adapter is vouched for, in Ymir's own terms (`revision` and `quant` as in `node.toml`). `by` says who vouches: `manifest` (the same signed Manifest holds both the safetensors and the GGUF) or `publisher` |
| `lora: {rank, alpha, targets, a_root}` | The conversion's inputs |
| `recipe`, `trainer.build`, `codec` | Reproducibility and audit |
| `eval: {passed, metric, set_root, round}` | Informational for Ymir; see "Rollout" |

**The GGUF bridge.** A safetensors base does not map to one GGUF. A GGUF is a derived artifact (convert, then
quantise, possibly with an importance matrix and with its own chat template), and one revision of the safetensors
base gives many of them. Ymir refuses an adapter whose `base_revision` or `base_quant` differ from the loaded
model's (P4a, `LocalAdapter::base_mismatch`). So an externally trained adapter is applied to a base only when its lineage lists
that base's `(revision, quant)` under `base.gguf`, or the operator overrides, which is recorded in the adapter's
provenance. Ymir cannot prove a quantised GGUF came from a given safetensors revision, so `by` is the honest answer
to who vouches; it is not a check.

**Conversion at adapter add** (agreed, with conditions). `ymirctl models adapter add --from SCHEME:PUBLISHER/NAME@VERSION
--base ID` resolves through the model source (already in), fetches the safetensors adapter and lineage into
scratch, checks the provenance the source verified, checks `base.gguf` against the loaded base, converts, and
installs `adapters/ID/ID.gguf` with a `provenance.json` (origin `external`, with the lineage's hashes). Conditions:

1. **The converter is Rust in `ymir-core`.** Every serving node that adds an adapter needs it, and most serving nodes
   have no Python and should not need the multi-GB torch environment. It writes what `extract-lora` writes today
   (GGUF LoRA, layout of `convert_lora_to_gguf.py`, `adapter.lora.alpha = rank` with `alpha/rank` folded into B so
   llama.cpp applies it at scale 1) from the adapter's A and B and a per-architecture tensor-name map, starting
   with the architectures the recipes list. It does not need the base weights.
2. **It validates against the exact GGUF.** Before installing, it reads the base GGUF's tensor table and refuses an
   adapter naming a tensor the GGUF lacks or whose shape does not match. This is the strongest argument for
   converting on the Ymir side, and it is a check the coordinator cannot do.
3. **The base's tokenizer and template are not part of the adapter.** An adapter trained with one chat template
   served on a GGUF with another is a quality failure the shape check will not catch; the lineage records the
   template hash the data was rendered with, and adapter add warns when the base GGUF's differs.

Full fine-tune and continued results are whole models, not adapters. Ymir serves GGUF on llama.cpp; turning a
safetensors checkpoint into a quantised GGUF needs llama.cpp's converter and `llama-quantize` (Python and a
build). This draft leaves that to the publisher: a `full-ft` milestone that Ymir should serve ships a GGUF in the
same Manifest, and `by: manifest` then holds. vLLM nodes can serve safetensors directly. See the open questions.

### Lending the GPU and taking it back

**Opt in and identity.** Lending is off. The owner turns it on in `node.toml`; no message from the network can.

```toml
[train.lend]
enabled = false                 # opt in per node
mode = "session"                # "session": reserved while a session is open; "round": reserved only while a round computes
windows = []                    # e.g. ["22:00-06:00"] local time; empty means whenever the node is idle
idle_after_secs = 600           # "idle": nothing asked of this node's models for this long
reclaim = "demand"              # "demand", "window" (only when the window ends) or "never" (until the owner releases)
reclaim_after_secs = 15         # a request for a displaced model that no replica answers has waited this long
max_gpu_mem_pct = 90

[train.torch]
python = "~/.local/share/ymir/trainer/torch-ymir-torch-0.1.0/bin/python"
build = "ymir-torch-0.1.0"
work_dir = "/var/lib/ymir/train"
env = { }                       # extra variables for the trainer; the rest of the environment is not passed
```

The reservation's holder name is `external:JOB`. It goes through the same code as a single-node run: the lock file
`state/train/lock.json` (so the hold outlives a ymird restart), `Supervisor::reserve`, and the refusal when the node
is the only one serving a loaded model unless forced. Only one holder at a time: a lend and a `ymirctl train run`
exclude each other, and an operator hold wins (`take_lock`). A lent GPU runs under the node owner's identity: the
trainer is a child of ymird, as the same OS user, and no guest or device scope is widened to run it; a guest
cannot ask for a lend.

**Reserved for how long.** A reserve drains every engine on the node and stops it; the models load again on the next
request. Reloading a multi-GB model costs on the order of the minutes a round of a few hundred steps takes. So:

- `mode = "session"` (default): reserve when the first round starts, hold through checkpoint fetches and delta
  uploads, release when the session closes, the window ends or the GPU is reclaimed. For nodes lent in a window
  (nights) or that serve nothing.
- `mode = "round"`: reserve for the compute of one round and release when its delta is written, so fetches and
  uploads overlap with serving. Only worth it on a node whose models are cheap to reload or are not loaded anyway.

**What "serving needs the GPU back" means.** Three signals, whichever comes first:

1. **Demand.** Between reserve and release the supervisor refuses engine starts "as unavailable", including a model
   the node had loaded when it was reserved (the displaced set, recorded at reserve). If a request for a displaced
   model has gone unanswered by any replica for `reclaim_after_secs`, ymird reclaims. (A pool with another replica
   never reclaims for it.)
2. **Window.** The end of a `windows` entry.
3. **The owner.** `ymirctl train reclaim` (new; `release` with the wind-down below), or a local `ymirctl` stop.

Giving up a round, as settled, discards it; the trainer does not hold the GPU to finish it.

**Timing**, from the moment ymird decides (t0). The grace `g` is `max(5 s, 2 × median step_ms)`, at most 30 s, so a
slow step has time to end:

```text
t0        ymird sends  {"op":"abandon","round":5,"reason":"serving","grace_ms":g}   and SIGUSR1
          trainer: sets a flag; stops at the end of the current optimizer step (never mid-step), writes nothing,
                   replies to the round with {"error":{"code":"yielded","retryable":true,"steps_done":k}},
                   replies ok to abandon, closes CUDA, exits 75 (EX_TEMPFAIL)          typical: one step + under 2 s
t0 + g    still running: SIGTERM (the same signal a cancel uses today)
t0 + g + 10 s   still running: SIGKILL (the existing CANCEL_GRACE)
exit      ymird waits for the process, then waits until the trainer's GPU memory is returned (NVML, up to 5 s)
then      Supervisor::release(holder); the lock file is dropped; engines load on the next request
```

Worst case from t0 to released is `g + 10 s + 5 s`, 20 s at the default grace and 45 s at the largest. If the trainer
is still alive after SIGKILL (a process stuck in the driver), ymird keeps the reservation, marks the node's lend
faulted (an alert, a cooldown of an hour, no more lending until the owner clears it) and does not release into a GPU
it cannot trust. Windows has no signals: the `abandon` line is the request, and the grace ends in terminating the
process (training workers on Windows are out of scope at first, as in the coordinator's own plan).

The same escalation applies to `reason` `owner` (a `release` or `reclaim` by hand), `lease` (the driver says the
session's lease was lost) and `deadline` (the round's deadline passed). `yielded` costs the worker nothing: no
attempt is spent and no reputation is lost; the driver tells the coordinator the round is forfeited. `salvage` (send a
shorter delta from the steps already done, which token weighting already supports) is not done in this
draft; see the open questions.

**Supervision.** ymird kills the trainer if: `hello` takes more than 120 s; nothing arrives (a heartbeat or progress
line, at least every 5 s while a round runs) for 120 s; the round runs past its deadline plus the grace; stdout
carries a line that is not valid protocol JSON; or the work directory outgrows its limit. It scrubs the environment
(only `PATH`, `HOME` and the `[train.torch] env` keys are passed), starts the trainer with no network namespace where
the platform offers one (Linux: `unshare --net` through a user namespace, or `bwrap` when present; otherwise the
offline variables only), and sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `PYTHONNOUSERSITE=1` and a `TORCH_HOME`
under the work directory. A trainer that crashes releases the reservation on the same path.

### Job record and lease

The coordinator uses a generic `JobRecord` and `JobBoard` from `weirdnet-agent` with its own payload, not Ymir's `TrainJob`.
Ymir's `ymir.train` record stays as it is for single-node jobs. These crates belong to the Weirdnet lead, so the
rest of this section is a list of **asks, not edits**; nothing here changes a `weirdnet-*` crate. What Ymir's board
(`weirdnet-agent` 0.5.14, `jobs`) does today: one owner's op log, a record with `owner`, `dataset`, a `base_revision`,
a generic payload, a state of queued, running, paused, failed, done or cancelled, a lease with a term, one
checkpoint reference (`seq`, `step`, `root`, `bytes`, `holders`), and claims that are majority-vote leases among that
user's own devices with a role grant.

| Ask of `weirdnet-agent` | Why an externally coordinated pool needs it |
|---|---|
| A **Recruiting** state between queued and running (and `Paused` for lost quorum, with a way back to `Recruiting`) | A job waits for `min workers` before round 0 and recruits again when quorum is lost |
| **Voting across identities**: the voters of a lease are a set of members named by the pool's membership (the requester's and the members' identities), not only one user's devices with a role | A pool spans several users. The voters should be the coordinator candidates and standbys; the workers are not voters |
| A **lease proof** a non-voter can verify: the term, the holder and enough voter signatures | A worker must tell a stale coordinator from the current one before it spends a round on its `term`, without being a voter |
| **Payload and record fields optional or generic**: `dataset` and `base_revision` are not meaningful for a job whose inputs are repo versions | They are fixed fields on the record today |
| **An append-only per-round log** attached to a job (round number, accepted deltas' roots, the checkpoint root, who held the lease) beside the single `CheckpointRef` | A signed round log; one checkpoint reference cannot carry it |
| **Checkpoint references with several roots** (checkpoint shards and outer state), or a manifest root that covers both | A resume needs the weights and the outer momentum |
| The deny-list hook: claim and voting refuse candidates on a deny-list | See "Host deny-list" |

### Rollout on the Ymir side

Four steps, each gated by the one before. Each uses a Ymir mechanism that exists or is already planned.

1. **Model source.** A reference in the coordinator's scheme resolves through a model source (`[[model.source]]`,
   `docs/design/model-sources.md`). Only a **public version**, which is a milestone that passed the coordinator's eval gate
   (or a version a private repo's member may read), resolves. Internal checkpoints of a running job are not
   versions and `latest` never names one.
2. **Adapter add with the base check.** As above: lineage check against the loaded base, conversion, validation
   against the base GGUF, then `base_revision` and `base_quant` recorded from the base so P4a's check holds at every
   start.
3. **Canary.** `ymirctl models rollout add` with the adapter as a new version of a rollout. An adapter whose
   provenance origin is `external` is **capped at 10 percent** of new conversations unless Ymir's own `ymirctl eval --out`
   file passes (P4b's `--eval`) or the operator uses `--force`. This applies to `--canary PCT` too, which is uncapped
   for the operator's own adapters. The cap is on the version's provenance, so it cannot be lifted by naming the
   adapter differently.
4. **Promotion** is an ordinary weight change once the eval passes, with `rollback` as today.

The eval in the coordinator's lineage (`eval.passed`) is shown by `adapter list` and does not lift the cap: it is a held-out
loss measured by a coordinator, not Ymir's checks on the pool's own tasks.

### Host deny-list

A deny-list names hosts that may never take a role in a training pool: **worker, standby, auditor, seed and
reservation target**. It is configurable per operator and enforced in two places, as the coordinator asks: in
node config, and when invites are issued or accepted. In Ymir:

```toml
[train.deny]
peers = ["12D3Koo…"]            # peer ids (labels and hostnames change and can be spoofed, so they are not matched)
pinned = ["12D3Koo…"]           # entries that no command removes; only a hand edit of node.toml does
```

- **Matched on the peer id**, and a deny wins over any allow, any invite and any explicit `--node`.
- **"Denied" means never dialled**, not only never assigned. A host the operator has put off limits must not be
  connected to, probed or updated by this machinery, and a seed role is a dial. Ymir applies the list at the dial:
  `/ymir/train/1`, `/ymir/blobs/1`, the model-source fetch, `train run --node`, and the driver's session when it
  names a peer, so a deny-listed peer is never contacted whatever role it was asked to take. A deny-listed peer's
  messages are dropped without an answer.
- **Fails closed.** A `[train.deny]` that does not parse disables lending and training on the node; it does not
  mean "no deny-list".
- **Never a reservation target.** ymird refuses a lend whose `nodes` include a denied peer, and a node that finds its
  own id in the list refuses to lend, in case the list is the pool's shared one.
- **The reference deployment has a host that must always be on it.** It is in the operator's `node.toml` as a
  `pinned` entry (configs are kept off-repo, see AGENTS.md), so no update, setup run or command takes it off.

The coordinator carries its own copy in the pool's invitation flow; the two lists are configured separately and neither reads
the other, so a mistake in one does not remove the other's protection.

### Progress and metrics

One schema for ymird's display, the driver's report and the delta's `metrics`. Progress lines (each with the
request's `id`) and event lines:

```json
{"id":2,"progress":{"phase":"train","round":5,"step":37,"steps":200,"loss":2.31,"lr":1.9e-5,"grad_norm":0.8,
  "tokens":151552,"tok_s":9120,"step_ms":410,"mem_mb":{"used":7100,"peak":7400},"elapsed_ms":15170}}
{"event":"heartbeat","t_ms":1760000000000,"phase":"train"}
{"event":"log","level":"warn","message":"3 non-finite gradients skipped"}
```

Phases: `verify` (hashing files), `load`, `train`, `encode`, `write`, `eval`. `progress` is sent at least every 5 s, and every
10 steps in `train`. ymird exposes the latest line through `ymirctl train status` and keeps per-session totals (rounds
done, yielded, failed; tokens; GPU seconds) in the node's metrics. The numbers that go into a delta are computed by
the trainer, the same ones the display shows, so what an operator sees is what the coordinator is told.

### Failures and exit codes

Every failure with a reply carries `{"error":{"code","message","retryable"}}` before the process exits.

| Exit | `error.code` | Meaning | Handling |
|---|---|---|---|
| 0 | n/a | After `close`; or a one-shot program that finished | Success |
| 10 | `refused` | This node cannot run it: recipe, architecture, dtype or build unsupported; the model does not fit the GPU | Not retried here; the driver tells the coordinator, which may place it elsewhere |
| 11 | `bad_input` | A checkpoint or data file fails its hash, or is malformed | Driver re-fetches (up to 3 times); then the round fails for this worker |
| 12 | `non_finite` | Loss or gradients not finite beyond the recipe's skip budget | The round is lost; counted against the worker; no delta |
| 13 | `stale_term` | A round with a term below one already seen | Not retried; the driver resynchronises with the lease |
| 20 | `oom` | CUDA out of memory | Retried once with half the micro-batch (`grad_accum` doubled, same result); then `refused`-like |
| 21 | `device` | CUDA or driver error, device lost, ECC | Lend faulted; cooldown; owner alerted |
| 30 | `disk` | No space in the work directory | Round fails; ymird cleans old rounds |
| 70 | `internal` | An unhandled exception (traceback on stderr) | One retry on a fresh process; then the job's attempt is spent |
| 75 | `yielded` | The round was given up on `abandon` | Not a failure: no attempt spent, nothing lost but the round |
| 137, 143 | n/a | Killed (SIGKILL, SIGTERM) by ymird | Treated as `yielded` when ymird sent an `abandon`, else as `internal` |

Exits 70 and 75 are `EX_SOFTWARE` and `EX_TEMPFAIL` from `sysexits.h`. The other numbers are this protocol's own and stay
clear of sysexits (64 to 78) and of the shell's own 126 to 165.

### Sync inside a site

The coordinator's job model has `method: sync` for several GPUs on one machine or one LAN. On one machine the trainer handles it
alone (`devices` in `open`, FSDP or DDP; the session still has one rank 0). Across machines on a private link
(the Nov 25 design above) the same trainer would run ranks on two nodes with a rendezvous address, which needs a
second reservation and a link probe. That is not in this draft's scope: it is listed as a later slice and keeps
the Nov 25 section's configuration rules (an address on a private interface, never a default route).

### Packaging the Python and CUDA environment

The trainer is a pinned environment, never installed system-wide, and not part of the ymird package. Like the llama.cpp
trainer it is pinned by build: `[train.torch] build` must equal what `hello` reports, and a lock file hash must
match.

- **What ships.** A Python package (working name `ymir-torch-trainer`; see the open questions for where it lives
  and who owns it) with its recipes, the codec, `aggregate` and a lock file of exact versions and hashes. `ymirctl
  train torch install` (new) creates a virtual environment under `~/.local/share/ymir/trainer/torch-BUILD/` from the
  lock file with `pip install --require-hashes`, using a standalone CPython (3.12, pinned) so it does not depend on
  the distribution's Python (the dev box ships 3.14, and other nodes differ). Only a node that opts in to lend
  gets it.
- **x86_64 with an NVIDIA GPU.** torch from the CUDA 12.8 wheels (sm_75 to sm_120). Measured on the dev box
  (RTX 3060, 12 GB, driver 615, 2026-11-25, Python 3.14): torch 2.11.0+cu128 and its NVIDIA libraries are an
  820 MB wheel plus several GB of `nvidia-*` packages, and the environment is 6.7 GB on disk. Budget 7 GB plus the
  work directory.
- **aarch64 with an NVIDIA GB10 (DGX Spark class, sm_121).** DESIGN.md already records that CUDA 12.8 builds stop
  at sm_120 and that torch, vLLM and llama.cpp need CUDA 13 builds on sm_121. **This draft has not verified** that a
  torch wheel for aarch64 and CUDA 13 exists at the pinned torch version, or that a bf16 LoRA step runs on it. That
  is the first thing to test on one of those nodes, before multi-node jobs depend on them, and the fallback is NVIDIA's torch
  container or wheels. Disk and download are of the same order as x86_64.
- **Not at first.** AMD (ROCm), Apple (MLX/MPS), Windows and FreeBSD trainers. `hello` reports devices, so the
  driver can say "no suitable device" cleanly.
- **Network and updates.** Wheels come from the index named in the lock file, with hashes, through `ymirctl`, once, at
  install; the running trainer has no network. A new build is a new environment beside the old one; a session never
  mixes. The wheels could later be versions in the coordinator's own repository (a bootstrap problem, listed as a question).
- **Disk for a round** (per worker, planning figures): the checkpoint (`2P` bytes in bf16 for `P` parameters, 4P
  in fp32), optimizer state for `full-ft` (8P) and the residual (4P), the delta (`P` in int8), plus the previous round
  until its delta is accepted: roughly `20P` for `full-ft` (20 GB at 1B parameters), well under 1 GB for `adapter`.
  The estimator reports it as `Needs.disk_mb`.
- **Determinism.** `deterministic: true` sets `torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG` and
  disables TF32; it costs speed and is for auditors. It does not make results equal across
  GPU architectures; auditors compare within tolerance, with workers of the same hardware class, from short
  windows (`snapshot_every` writes intermediate states a replay can start from; `replay` is a `round` whose checkpoint
  is a snapshot and whose `steps` is the window).

### Testing without a GPU

- **A mock PyTorch trainer** (`ymir-mock-torch` beside `ymir-mock-trainer`) speaks protocol 3 with deterministic
  fake tensors, a fake codec and scripted failures (every exit code), so ymird's lend, signal timing, escalation,
  deny-list and `yielded` paths run in CI. Tests use the `YMIR_HOME` temp-directory convention, no model and no GPU.
- **The trainer package's own tests** run on CPU with a tiny random model: codec round trips and error-feedback
  residual, aggregation of two workers equals one worker on the union for `adapter` with frozen A (exactly) and for
  a `full-ft` pseudo-gradient (within the quantisation bound), term fences, `prev` commit and rollback, resume of the
  optimizer state, deterministic outputs for a fixed seed.
- **The converter** is tested against a GGUF built from a tiny model with a known adapter: the GGUF adapter applied
  by llama.cpp matches the torch forward pass to a tolerance, and a shape mismatch is refused.
- **A first real round** is a single-worker adapter job on a node the owner clears (every real run on a serving
  node needs the project lead's OK, as for P3a).

### Slices, in order

1. **T0.** The `Trainer` trait, a `ymir-mock-torch` trainer, protocol 3 in ymird, the `lend` control request,
   reclaim and the timing, and `[train.deny]`. Ymir only; all testable in CI.
2. **T1.** The converter and `models adapter add --from SCHEME:...`, with the 10 percent rule. Needs the model source
   (in) and the lineage fields from the coordinator.
3. **T2.** The trainer package: `adapter` v1, the raw codec, `hello` to `round` on one GPU; then `full-ft` with
   `int8-ef`. Lives where the open questions say.
4. **T3.** `ymirctl train torch install` and the packaging, including the arm64 check above.
5. **T4.** A first real single-worker round on a cleared node; then two workers through the coordinator.
6. Weirdnet asks (previous section) are needed before multi-identity pools, not before T0 to T3.

### Open questions for the coordinator's maintainers

1. **Who drives?** This draft has the external worker daemon drive ymird through an owner-only control socket, with ymird
   relaying to the trainer. The alternative is that ymird runs the worker role itself and the daemon is only the
   network. The first keeps the coordinator's protocol out of Ymir and the keys in the daemon; the second halves the
   hops. Which does the coordinator want, and does the daemon run as the same OS user as ymird on the nodes you have
   in mind?
2. **Where does the trainer package live, and who owns it?** A repo of its own (the working name here is
   `ymir-torch-trainer`; a neutral name may be better), versioned independently of both projects, with a signed
   `recipes.json` and a pinned lock file. Who signs the recipe set, and how is a node told which signer to trust?
3. **Is frozen-A `adapter` v1 acceptable**, with option A (SVD re-factor) as a later `adapter` v2 if the first pools measure a gap?
   And is the `raw f32` codec for adapters fine?
4. **What is `checkpoint.root` exactly?** This draft takes the manifest's content root of the checkpoint directory,
   with sha256 per file from `ModelFile` for the trainer's check. Is that how the coordinator builds its manifest?
5. **Who vouches for the GGUF mapping?** `base.gguf` with `by: manifest` or `publisher`. For a base imported from
   Hugging Face with a GGUF built by someone else, the coordinator cannot vouch either. Should an import record both and
   mark the pair `by: operator` only when someone confirms it?
6. **Does a coordinator eval pass lift Ymir's 10 percent cap?** This draft says no; Ymir's own eval does. If the coordinator's gate
   includes task evals the pool can reproduce, say how, and the two gates could be unified.
7. **Salvage.** Settled: a round given up is discarded. A shorter delta from the first k of H steps is a legitimate
   smaller contribution, costs one to three seconds of GPU to encode and fits inside the grace for adapters. Should
   the protocol reserve `abandon.salvage` for later?
8. **Lend mode and windows.** Who sets "session" or "round", and is a window a node setting only (this draft) or may
   a pool's invitation propose one?
9. **Lease proof and voters.** Who are the voters for a pool that spans identities (coordinator candidates and
   standbys only, or every member), and what does a worker verify before it computes a round for a `term`?
10. **Full fine-tune and continued results.** Ymir serves GGUF on llama.cpp. Will the coordinator's publishers ship a GGUF sibling in the
    milestone's manifest, or should Ymir grow a convert-and-quantise step (a pinned Python converter on the node)?
11. **The shape of `round` and `delta.json`.** Does the coordinator need fields this draft omits (for example a
    per-layer norm for similarity checks, or intermediate states for audit replay)? Adding them to
    `delta.json` is cheap now and breaking later.
12. **arm64 and CUDA 13.** Does the coordinator already run torch on GB10? If so, which build, so the lock file can start from it.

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
