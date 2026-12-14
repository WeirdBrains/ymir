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
  against their manifests, and adds itself to the checkpoint's holders on resume. Not yet: a node taking over stalled
  jobs by itself (`train resume JOB` is run by hand), and hardware checks beyond the base and trainer (`needs` is
  recorded, not enforced).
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
  that fetches the dataset and checkpoint over `/ymir/blobs/1`) and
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
