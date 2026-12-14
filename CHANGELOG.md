# Changelog

All notable changes to Ymir are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Model sources: `ymirctl models pull scheme:publisher/name@version` pulls a model from a source named in `node.toml`
  (`[[model.source]]`: a scheme, a command and its arguments). The source is a program speaking a small JSON-lines
  protocol on stdio (handshake, resolve, fetch with progress, coded errors; docs/design/model-sources.md). It resolves
  the reference to files and a provenance record it has verified; Ymir checks the files' names, sizes and SHA-256,
  places the model in the store and records the provenance (publisher, manifest id, version, attestation) in its
  `provenance.json`. `models pull` prints the source and `models list` shows `from <reference>`. The types and the
  `ModelSource` trait (`ymir_core::model_source`) follow the model-source trait planned for `weirdnet-model`. With no
  source configured, nothing changes.
- Training jobs: `ymirctl train run --job --needs-gpu-mb N --needs-disk-mb N` records a job's hardware needs; without
  them Ymir records a conservative estimate from the base file and dataset sizes. `train resume` and `ymird`'s claim
  vote refuse a node whose free GPU memory (counting what unloading its models frees) or disk under the train
  directory is too small, with the reason.
- Training jobs: `[train] auto_resume = true` in node.toml (off by default; other nodes' jobs also need `resume = true`)
  makes `ymird` resume a stalled job by itself, in-process, after every check `train resume` makes. A lapse or an
  unclaimed new job waits `auto_resume_after_secs` (default 300) more, a job the node failed waits that long again,
  doubled each time up to 6 hours, and a job's last attempt is left for `train resume JOB`.

### Fixed

- Training jobs: a node whose GPU is held or whose reservation is refused no longer fails the job for good. It is
  checked before the claim (no attempt spent), and a refusal after the claim fails the attempt with a retry.
- Training jobs: when the `ymirctl` driving a job dies, `ymird` drops its claim (the lease lapses and the job can be
  taken over) and releases the run's reservation, instead of renewing the claim until `ymird` stops.

## [0.29.0] - 2026-12-06

### Added

- Stored voices, SV4's Ymir side: a device that holds no voices (an app-only laptop, Bragi) speaks with one held by your
  inference nodes. `ymirctl speak --voice-id NAME` finds a node that holds it (or `--node NODE`; also `ymirctl say
  --voice-stored NAME`); on the wire it is `/ymir/voices/1` `Op::Speak`, answered with the speech only. The node resolves
  the voice in memory into the inline clone, as for a local request; unknown, disabled and unfitting voices come back in the
  store's words. One code path (`ymir_core::voices::speak`, over Ymir's `StoredVoice`) serves the control socket, the wire,
  infer/2 `Voice::Stored` (W1) and the bridge's `{"stored"}` (W2). New error codes
  `guest-voice` and `voice-conflict`; the speech reply names the stored voice used.
- Stored voices over infer/2 and the bridge (Weirdnet W1/W2): `/v1/audio/speech` takes `"voice": {"stored": "<id or
  name>"}`, and any pool client can send infer/2 `Voice::Stored`. The inference node resolves it from its own store, in
  memory, into the inline clone before a model node is asked, routes on the stored clip's needs, and notes the use in the
  voice's audit log; guests get `guest-voice`. An empty reference, or a stored voice with a clip of its own, is a 400.
- The op log is pruned (weirdnet-sync 0.8.7): after every sync pass, superseded entries of the whole-record types
  (`ymir.voices`, `ymir.context`, `ymir.pool`) become stubs, with the chunks only they used, so a replaced or deleted
  voice's clip leaves the disk. A stored voice's tombstone goes after 90 days once every other device holding voices has
  published that it applied it (`applied/<peer>` in `ymir.pool`; an older Ymir never does, so it keeps them).

### Changed

- The op log is stored as append-only CBOR segments under `state/pool/oplog/` (crash-safe writes, the pruning watermark
  in `compaction.cbor`, small segments merged) instead of `log.json` rewritten whole on every save: a 32 MiB voice took
  120 MB of JSON, rewritten on each save, and now takes 34 MB once. An existing `log.json` is imported on first start and
  then removed (not kept: it would hold every superseded value).
- Rollback: a node rolled back to 0.28.1 or older finds no `log.json`, so it starts with an empty op log and re-pulls it
  from your other devices (a lone node loses its synced records). Writes made before that pull may reuse sequence numbers
  your other devices ignore.
- weirdnet-sync 0.8.7.
- weirdnet-agent 0.5.14, weirdnet-openai 0.2.6 and weirdnet-backends =0.4.16 (an unresolved stored voice is a 400,
  never the default voice).
- Upgrade note: on first start 0.29.0 moves the op log from log.json to segments (state/pool/oplog/) and prunes it; see Rollback above before going back to 0.28.1 or older

## [0.28.1] - 2026-12-02

### Fixed

- Tests: the model-hub mock now closes connections after the client has read (a Windows runner saw "Peer disconnected" on a whole response), and the pool-update test waits up to ten minutes (was three) for a node to report its rollback on a loaded runner.
- Voices: a reader that races a delete no longer sees a half-deleted voice (the metadata read maps a since-deleted file to not-found and delete removes the metadata first), so listing voices cannot fail with "a voice record is damaged"

## [0.28.0] - 2026-12-02

### Added

- The catalog's vLLM speech-to-text models (`weirdnet-model` 0.5.6/0.5.7): `qwen3-asr-1.7b`, `whisper-large-v3-turbo` and
  `cohere-transcribe-03-2026` (gated: accept its terms on the Hub, `HF_TOKEN` on the node) show in `ymirctl models catalog
  --purpose transcribe` (`shards`, `gated`, and `download_bytes` counting every shard of a sharded checkpoint, where it
  counted the first), and `ymirctl models pull ID --register` registers them. A `[[model.local]]` with a catalog id runs as
  the catalog says: the entry's engine flags follow the operator's `args` (`--trust-remote-code` for Cohere), Whisper's audio
  window is 30 s, and no `file` means the entry's Hub repo. Each vLLM transcriber starts with `VLLM_USE_RUST_FRONTEND=0` in its
  own environment (`weirdnet-backends` 0.4.15). `ymirctl setup --download` fetches every shard of a sharded catalog model under
  one consent. Pins: `weirdnet-model` 0.5.7, `weirdnet-backends` =0.4.15.
- Stored voices replicate between your inference nodes (SV3): a voice added, edited, disabled, enabled or deleted on one
  inference node reaches the others as sealed `ymir.voices` records (the clip once, chunked; the record without use counts),
  each node re-sealing it under its own keychain key and checking it as `voice add` does (your own voice only, this node's
  `[voices]` caps). A delete reaches every node, including one that was offline. Model nodes, app-only devices and guests hold
  none. `[voices] sync = false` keeps a node's voices to itself. `ymirctl voice list` shows replication (devices synced with,
  voices waiting for their clip or refused here), and a request for a voice that has not arrived yet answers
  `voice-not-synced`. A cert-only inference node linked before this version has no `ymir.voices` in its grant and reports
  replication off until it is linked again (`ymirctl pool link --cert-only` there, `pool add CODE --service inference` on a
  device that holds the seed).
- `/ymir/voices/1` and `ymirctl voice --node NAME ...`: add to, list, show, edit, disable, enable, delete and audit another of
  your nodes' stored voices over Weirdnet (your linked devices only; a stored clip never comes out of it).
- Stored voices replicate between inference nodes (SV3). Upgrade note: a cert-only inference node linked before 0.28.0 must be linked again (ymirctl pool link --cert-only there, pool add CODE --service inference on a device that holds the seed) before its voices replicate

### Fixed

- Stored voices: a reader (`voice list`, `show`, the replication export) that ran while a voice was being deleted could find its record half overwritten and fail with "a voice record is damaged". A delete now moves the files out of sight before it overwrites them, a reader that had one open gets "no such voice", and `list` skips a voice deleted since it read the folder.

## [0.27.0] - 2026-12-02

### Added

- Pooled vLLM picks the model's reasoning and tool-call parsers: the head reads `architectures` in the model's
  `config.json` and passes `--reasoning-parser` / `--tool-call-parser` (with `--enable-auto-tool-choice`) for
  MiniMax-M2 (`minimax_m2`) and GLM-4.5+ (`glm45`), so reasoning streams separately from the answer.
  `reasoning_parser` and `tool_parser` on `[[model.split]]` set them for any model (`"none"` turns one off); a parser
  flag in `args` still wins. The head logs `pooled vLLM parsers: ...`.
- `ymirctl status`, `nodes` and `group status` show pooled members by device name (`spark-2`) instead of peer id
  (`PooledStatus::names` in the JSON; `head` and `members` are unchanged).
- `[model] vllm_frontend` (`auto`, `python`, `rust`): a node with a non-wrapped vLLM transcriber starts vLLM with the
  Python frontend (`VLLM_USE_RUST_FRONTEND=0`, through `engines/vllm-python-frontend`), because vLLM 0.34's Rust frontend has
  no `/v1/audio/transcriptions`. On the Rust frontend ymird warns about a transcriber and about a model folder with no
  `tokenizer.json`.
- GB10 (`sm_121`) vLLM transcribers start with `--mm-encoder-attn-backend TORCH_SDPA --attention-backend TRITON_ATTN`
  (unless `args` set them), and a transcriber with no `context` gets 8192 (or its trained length; none for Whisper) with a
  larger reservation (4 GiB KV and a 3 GiB audio encoder on top of the weights, was 1 GiB): Qwen3-ASR-1.7B needs about 0.12
  of a GB10.
- `ymirctl load`, `move`, `drain`, `reserve` and `release` take a node's device name (`--node spark-1`, case aside, or a part of
  one name) as well as its peer id; `load` and `move` say `spark-1`, not the peer id. `ymirctl speak` and `transcribe` name the
  model node that served (`spark-1 via dev-box`), where they named only the inference node (`served_by` on the control reply).
- `ymirctl transcribe --format json` (and the MCP tool) on a model whose engine refuses `verbose_json` (Qwen3-ASR on vLLM)
  asks again without timestamps instead of failing with a 400.
- `ymirctl engines install vllm` installs `vllm[audio]` (and Ray): Whisper and Qwen3-ASR need the audio extra to read
  audio. Run it again on a node with an older venv to add the missing packages.
- `ymirctl models pull --role` and `models upload --role` list every role: `main`, `standin`, `embedding`, `chat`,
  `transcribe` and `speak`.
- Speech-to-text on vLLM by hand: DESIGN.md has `node.toml` stanzas for Qwen3-ASR-1.7B, Whisper large-v3-turbo and Cohere
  Transcribe (`--trust-remote-code`), checked by a config test, until `weirdnet-model`'s catalog has entries for them.
- Stored cloned voices (SV1 and SV2 of [docs/design/stored-voices.md](docs/design/stored-voices.md)): keep your own
  voice on an inference node so the reference clip is not sent on every call. `ymirctl voice add NAME --audio FILE
  --consent-self`, `list`, `show`, `edit`, `disable`, `enable`, `rm` and `audit`; `ymirctl speak --voice-id ID|NAME` (and
  `stored_voice` on the MCP `ymir_speak`); MCP `ymir_voices_stored`, `ymir_voice_add`, `ymir_voice_edit`, `ymir_voice_rm`
  (the last three hidden by `--read-only` and behind `confirm`). Clips and transcripts rest encrypted
  (XChaCha20-Poly1305, a per-voice key sealed under a node key in the OS keychain); a node whose keychain gives it no key
  holds no voices and never writes plaintext. Consent is `self` only; only speech uses a voice, and a model that cannot
  clone, needs a transcript or takes shorter clips is refused with the reason. Limits are `[voices]` keys in `node.toml`
  (`max_voices` 32, `max_total_mib` 256, `max_reference_seconds` 30, `max_reference_mib` 30, `max_ref_text_chars` 2000,
  `audit_days` 90, `store` auto or off), each with a hard upper bound. Replication between nodes, guests (never) and
  Bragi are not built yet.

### Fixed

- The systemd unit (`ymirctl service install`, the packaged `ymird.service` and the Arch packages) allows ten starts in ten
  minutes (`StartLimitBurst=10`, was 5): an operator's manual restarts count toward the limit, and five in ten minutes left
  spark-1 down for six minutes. `ymirctl server restart` runs `systemctl reset-failed` first. Units already installed keep the
  old limit until `ymirctl service install` is run again.
- `ymirctl status`, `models`, `nodes` and `group status` no longer hang while a pooled model starts (a member held
  its group table locked for the whole start). The starting model shows `starting`; a member's part shows
  `starting` until its processes are up (`GroupPart::starting`).
- `ymirctl group down MODEL` stops a pooled model that is still starting: the coordinator and the members cancel the
  start and stop what had started, and the start fails with "stopped while it started". Before, it said no group was
  up and the start went on.

### Changed

- Stored voices are checked against a real keychain (Secret Service) by the ignored test `real_keyring`, with a throwaway entry

## [0.26.0] - 2026-11-29

### Added

- Pooled models: one model too big for any one machine, served by vLLM on a Ray cluster across a few nodes and run
  by the pool like any other model. `[[inference.pooled]]` (another name for `[[inference.split]]`, with `head` for
  `leader`) names the members, the head, `tensor_parallel` / `pipeline_parallel`, the NCCL/Gloo `interface` (per
  policy or per member), an optional `nccl_ib_hca` and `env` (`NCCL_*`, `GLOO_*`, `UCX_*`, `TORCH_*`, `CUDA_*`).
  With `on_demand` (the default) the first request starts the Ray head, the workers and then vLLM on the head (up to
  45 minutes for weights to load; requests meanwhile wait for the same start), and it stops `keep_warm` (default
  `10m`, `"off"` keeps it up) after the last request. Members start and stop together: any member's Ray worker or
  vLLM dying, or a member leaving, tears the whole group down at once.
- Per-member sizing for pooled vLLM: the head reads the model folder and splits weights and KV over the `TP x PP`
  ranks, adding vLLM's runtime and CUDA-graph reserve; every rank must fit its GPU and every member its `memory`,
  or the group is refused before vLLM starts, naming the member. It passes `--gpu-memory-utilization` and
  `--max-model-len` (`--gpu-memory-utilization` in the args skips it).
- Link speed: a `vllm-ray` group wants 100 Gb/s or more (`min_link_gbps`; llama.cpp RPC keeps 10). A slower link is
  refused unless `force = true` (or `ymirctl group up --force`); with no `gbps` set, members read their interface's
  speed when the group starts.
- The catalog lists a pooled model once, served by the head, with its members (weirdnet-agent 0.5.13
  `CatalogModel::pooled`). `ymirctl status` and `group status` show each pooled model's state, members, `tp x pp`,
  requests in flight and when it stops; members show their part ("Group X here", with the NCCL interface and, on
  the head, the sizing); `ymirctl nodes` marks members.
- Pooled models: one model too big for any machine served by vLLM on a Ray cluster across nodes, started on demand, sized per member, stopped after keep_warm, torn down together when any member fails, and listed once in the catalog by its head

### Changed

- `group status` says whether a group was stopped (idle or by hand) or lost.
- Members report their own group processes dying (weirdnet-backends 0.4.14 `NodeService::group_lost`), so a dead
  remote Ray worker takes its group down, not only a lost node.
- A `vllm-ray` leader whose model can't be sized (a Hub id not on disk) is refused unless its args set
  `--gpu-memory-utilization`.

### Fixed

- Found on the first real pooled run (spark-1 and spark-2, two DGX Sparks): Ray's head ran its autoscaler monitor's metrics on
  `0.0.0.0:44217`, outside the firewalled ports, so the group was refused; Ray processes now get
  `AUTOSCALER_METRIC_PORT=10009`. Ray's memory monitor killed a vLLM worker mid-start because on unified memory the
  GPU reservation counts as host memory; Ray processes now get `RAY_memory_monitor_refresh_ms=0` (vLLM sizes its own
  memory; the kernel's OOM killer still applies).
- A pooled model whose starting request went away mid-start stayed "starting" and later requests waited on a start
  nobody ran; the start's busy mark is now cleared however it ends.
- vLLM's Ray executor started rank 0's torch.distributed store on a random all-interface port (it ignores
  `VLLM_PORT`), so the group was refused once the model had loaded. Ymir now writes a small `sitecustomize.py` shim
  under `state/vllm-shim` and puts it first on the group's `PYTHONPATH`; it takes that port from `VLLM_PORT` (10900 and
  up, firewalled) and does nothing without it or on a vLLM that no longer has the method.

## [0.25.0] - 2026-11-29

### Added

- Updates restart themselves: with `[update] restart = "auto"` (the default; `"manual"` only stages), a node that took
  an update drains (requests under way finish, new ones go elsewhere, for at most `[update] grace`, default `2m`),
  exits 75 and is started again by its service manager into the new release on trial; a trial that doesn't serve is
  rolled back after two failed starts and the release is marked bad. Background updates wait for
  `[update] window` (a daily local-time window such as `02:00-05:00`, may wrap midnight; unset: any time) and a random
  `[update] jitter` (default `10m`, `0s` off) so nodes that took a release together don't restart together.
- `ymirctl update check` is read-only: it compares the running version with the newest the source offers and stages
  nothing (`--json`; exit status 0 up to date, 10 an update is available, 1 the check failed; `--pool` checks every
  node). `ymirctl update now` takes the update and drains and restarts into it at once, with no window and no jitter
  (`--no-restart` only stages).
- `ymirctl update pool`: updates every node of the pool over Weirdnet (`/ymir/update/1`) at once, each with its own
  trial and rollback, with live per-node progress and a final table (before, after, result); exit status 2 when a node
  failed, rolled back or could not be reached. `--pin HEX --root FILE` pins the org root on nodes that have none first;
  a node pinned to another root refuses and its pin is never replaced. `--check` (or `--dry-run`) shows what would
  happen and changes nothing; `--timeout` (default `20m`) bounds each node's way back. Nodes accept it from the
  owner's linked devices, or only the peer ids in `[update] pool_callers`.
- The `taur` update source for Arch installs of `ymir-bin` / `ymir-cuda-bin` (`[update] source = "taur"`,
  `[update] taur`, default `https://pkg.taur.weirdbrains.com`): `sudo ymirctl update setup-taur [--user NAME]` installs
  a root-side helper (`ymir-taur-upgrade.path` and `.service`, settings in root-owned `/etc/ymir/taur.toml`). ymird
  only asks the TAUR server for the newest version and writes a "check now" request; the helper picks the version
  itself, downloads that release's prebuilt package and detached signature from the WeirdBrains GitHub release, and
  runs `pacman -U` only when `gpgv` accepts it under the WeirdBrains package key compiled into Ymir
  (`E05FF9A93D096A3B2EC58E59EBB13A175E6D2B42`) and the package name and version are the expected ones. It never builds
  a PKGBUILD as root.
- `ymirctl server status|start|stop|restart|enable|disable` controls the installed ymird service (systemd user or
  system unit, launchd agent or daemon, the Windows task or service, FreeBSD rc.d; `--user`/`--system`, or the one
  installed). `status` shows the unit's state, whether it starts at boot or login, and, when ymird answers, its
  version, uptime, roles and node. `restart` drains first, like an update (`--no-drain` restarts at once,
  `--wait-secs` bounds the wait for the new process). `enable`/`disable` turn starting at boot or login on and off
  (`systemctl enable`/`disable`; `launchctl enable` + `bootstrap` / `bootout` + `disable`; `schtasks /Change`, `sc.exe config start=`; `sysrc`).
  `--dry-run` prints the commands. (Under `ymirctl`; there is no separate `ymir` binary.)
- `ymirctl nodes` shows each model node by its device name on the roster (with its peer id at the end of the
  line), and lists devices that announce the model role but can't be used from here, with why, instead of leaving
  them out: most often their `[model] callers` lists other nodes only ("not used: it refuses this node: its
  [model] callers doesn't list this node's peer id (…)"); the inference node also logs it once. `StatusReport`
  carries `NodeSummary::label` and `unjoined`.
- With no node in the default directory (no `--home`, no `YMIR_HOME`, no `node.toml` there), `ymirctl status`,
  `nodes`, `models`, `load`, `unload`, `drain`, `chat`, `transcribe`, `speak` and `group` use the installed system
  service's node directory (the `--home` or `YMIR_HOME` in its unit, plist or rc.d script, else the OS default)
  when this account can use it, and say so on stderr; otherwise they name the directory and the account to run as
  (`sudo -u ymir ymirctl --home /var/lib/ymir ...`). `setup`, `pool`, `service`, `update` and the rest never
  switch directories.
- `ymirctl status` JSON (`StatusReport`) carries `started` (Unix seconds), and the control socket takes `Restart`
  (drain, then exit 75 for the service manager).
- vLLM keep-warm: a vLLM model stops `[model] keep_warm` after its last request finishes (default `10m`; `30s`,
  `2h`, `off` to stay loaded), and never while a request is in flight; a model's own `keep_warm` (the same setting as
  `idle_ttl`, which it now also accepts) wins. `ymirctl status` shows the countdown ("warm for 7m 3s more (keep_warm
  10m 0s)") and `NodeModel` carries `keep_warm_secs` and `unload_in_secs` (`weirdnet-backends` 0.4.13). It is the
  same idle reaper that unloaded qwen3-vl-8b on spark-2 after its `idle_ttl = "1800s"`: one setting now, not two.
- Hands-off updates (auto restart, update check/now/pool with rollback, the taur source), server commands, node names, and vLLM reserving only what its model needs, started on demand and stopped after keep_warm

### Changed

- `ymirctl service install` (and `setup --service`) starts ymird through `ymirctl update boot --exec` by default, so updates get a trial and
  a rollback (`--no-managed-updates` starts ymird directly; a package-managed ymird under `/usr`, Nix or Homebrew and
  the Windows service always start directly). The systemd unit sets `RestartForceExitStatus=75`, so an update's
  restart happens whatever `Restart=` says. Reinstall the service (`ymirctl service install`) to get both.
- A package-managed install (pacman, dpkg, rpm, Nix, Homebrew) no longer stages signed bundles over files the package
  manager owns; `update check` says so and points pacman installs at the `taur` source.
- vLLM reserves only what its model needs: Ymir sets `--gpu-memory-utilization` for every vLLM model it starts from
  that model's weights, plus the KV cache for its planned context times its concurrent sequences (`--max-num-seqs`,
  else `slots`, else 1; `--kv-cache-dtype` counted), plus runtime headroom (1 GiB + 5% of the weights, + 1 GiB of
  CUDA graphs unless `--enforce-eager`), plus 3 GiB for the vision encoder of a model that reads images or video,
  over the node's GPU memory (unified memory on a Spark), rounded up to a hundredth (at most 0.95). A transcriber or
  embedding model counts its weights, 1 GiB of KV and the runtime. vLLM's own default (0.9 of the machine: about
  111 GB for qwen3-vl-8b on spark-2) is never used: a vLLM model whose size can't be read (not in its folder, not pulled
  with `ymirctl models pull`, not in the Hugging Face cache) is not served, and ymird logs why and how to fix it
  (`ymirctl models pull REPO` saves its `config.json` and weight size). `gpu_memory_utilization
  = 0.3` on the model (or `--gpu-memory-utilization` in its `args`) overrides the sizing. The reservation and its
  breakdown are logged at start and when the context planner changes the context, and shown under the model in
  `ymirctl status` ("reserves 26.6 GiB (0.21 of 128.0 GiB): weights 16.3 GiB + KV 4.5 GiB (32768 tokens x 1 seq) +
  runtime 2.8 GiB + vision encoder 3.0 GiB"; `NodeModel::reservation`). The context planner holds a vLLM context to
  the override, else 0.95 of the node, instead of 0.9.
- vLLM engines start only on demand, on the first request for their model, never with ymird: a stand-in that is a
  vLLM model is no longer loaded at start by `standin_warm` (placement replicas, which an operator lists on purpose,
  still load).
- Registering a vLLM model (`ymirctl models pull`, setup) no longer writes `idle_ttl = "1800s"`; it follows
  `[model] keep_warm`.
- Requires `weirdnet-agent` 0.5.12 and `weirdnet-backends` 0.4.13.

### Fixed

- A node whose package was upgraded under it kept an older staged or "good" update release and kept booting or
  reporting it (dev-box stuck on an old staged update): the updater now drops staged and good releases that are
  not newer than the installed version, and boots the installed one.
- The bridge's `/v1/audio/speech` with a named voice on a speaker that isn't loaded yet (no speech profile in the
  catalog) answered that the model has no preset voices; `weirdnet-agent` 0.5.12 leaves such a speaker to its node,
  which loads it first and then checks the voice.
- A vLLM model with `video = true` (Qwen3-VL, Qwen2.5-VL) was published with `inputs.vision = false` and no image
  cost, so Bragi couldn't size frames and refused to attach video ("image cost isn't reported").
  `weirdnet-backends` 0.4.12 publishes such a model as taking images too, and reads the image cost of Qwen-VL models
  from the model directory's `preprocessor_config.json`: `image_patch` = `patch_size × merge_size` and
  `image_tokens` = `max_pixels / image_patch²` (vLLM's `--mm-processor-kwargs` `max_pixels` over the file's). For
  Qwen3-VL-8B that is 32 px patches and at most 16384 tokens per image; a video frame costs at most what an image of
  its size does (these models merge two frames, so about half). Known before the first load too. Other processors
  stay unknown; `limits = { image_tokens = …, image_patch = … }` in node.toml still sets them by hand.

### Tests

- Testkit `speak_pool`: a speaker on a model-only node is published with `capabilities.speak` in its capability record,
  shows purpose `speak` in another node's merged catalog, and speaks there through `ymirctl speak` (loading it on the
  model node) and the bridge's `/v1/audio/speech`. A speaker listed as `chat` in the pool catalog means the inference
  node runs a daemon before 0.24.0 (`weirdnet-backends` before 0.4.10 does not read `capabilities.speak`). A cold
  speaker answers a preset voice through the bridge, and an unknown voice is refused with the voices it has.
- Testkit `update_restart`: one node under a stand-in service manager: `update check` (exit 10, nothing staged),
  `update now` while an answer streams (it finishes whole), the restart into a trial and its commit, a broken release
  crashing twice and rolled back, and `server restart`/`status`.
- Testkit `nodes_view`: model nodes by name, and a model node whose `[model] callers` leaves the inference node out
  listed as not used, with why.
- Testkit `update_pool`: four nodes: the asking node and a pinned node update, a node with no root is pinned and
  updates, a node pinned to another root refuses and keeps its pin, a node whose release never serves rolls back
  alone; `--check` changes nothing; exit status 2.
- Testkit `vllm_keep_warm` (mock vLLM): not started with ymird; the first request starts it with one sized
  `--gpu-memory-utilization` (below 0.9, the one `ymirctl status` shows); the countdown in status; a request inside
  the window starts it again; it stops after the window and the engine exits; a stream longer than the window is never
  cut and the window starts when it ends. `speak_e2e` checks a Qwen3-VL folder's reservation counts its vision
  encoder. Unit tests for the sizing math (`vllm_reserve`): utilization rounding and bounds, qwen3-vl-8b at 32768
  tokens, sequences, fp8 KV, `--enforce-eager`, transcribers, refusals, overrides and re-sizing.

## [0.24.0] - 2026-11-28

### Added

- Model-node fencing for placement (M6): the `ymir.scheduler` lease holder's loads and unloads carry its term
  (`weirdnet-backends` 0.4.11 `LoadFenced`/`UnloadFenced`), model nodes keep the newest term seen in
  `state/model-fence.cbor` and refuse older ones, and a refused holder stops placing until it holds a newer term.
- `ymirctl engines install vllm` records the CUDA vLLM's own kernels are built with (the wheel version's `cuNNN` tag, or 13.2 for
  the default nightly) and warns when it is newer than the driver's, with the way out: a newer driver, or the new
  `--vllm-cuda cuNNN`, which installs from that vLLM nightly variant's index. On driver 580 (CUDA 13.0) the default nightly's
  CUDA 13.2 kernels break Inkling 2 Mini's vision encoder ("the provided PTX was compiled with an unsupported toolchain").
- M6 published placement plan with fencing: the `ymir.scheduler` lease holder publishes where its managed models are
  as a signed plan (`weirdnet-sync` 0.8 `publish_plan`, sealed type `ymir.plan`, name `placement`) after each round
  that changed it, and checks before each round and each step that its lease is valid and no newer term has published
  (a `FenceGuard` over the terms seen). Cert-only inference grants now list `ymir.plan` (nodes linked earlier keep
  placing but publish nothing until relinked).
- M6 cloud-wide swap: a cold request loads its model on the cheapest node (already loading it, then no eviction in
  its swap group, the fewest models loaded, the quietest, this device), and `[inference.placement] idle_unload_secs`
  (at least 60) unloads models nobody asked for in that long, never below `replicas`, never the main model, the
  stand-in or the cache's embedding model, never with answers in flight.
- M6 pool-mode semantic cache: `[inference.cache] mode = "pool"` shares the semantic cache between the pool's
  inference nodes (`weirdnet-semcache` 0.2.3 `PooledSemanticCache`): each serves its shards on
  `/weirdnet-semcache/shared/1` to the other members only (roster, then membership), members are the roster devices
  announcing the same embedding model, lookups go L1 → home → replica with 150 ms bounds and an outage is a miss, and
  stores run in the background. `ymirctl status` shows the cache's mode, entries, members and counters.
- `ymirctl transcribe FILE|-` (audio milestones 1 and 3): sends audio to the pool's transcriber over the control socket (raw
  bytes after the request line, at most 31 MiB), normalized to 16 kHz mono WAV first (ffmpeg for non-WAV input), printed as
  text, JSON, SRT or VTT, with `--language`, `--prompt`, `--model`, `--timestamps` and `--out`. `--chunk auto` splits long clips
  at silences to the model's catalog/1 `audio_max_seconds` and re-aligns the timestamps; it refuses when the limit is not
  reported.
- `weirdnet-media` 0.1.0 (new dependency, in `release.toml`) does the media work: WAV decoding and 16 kHz mono
  normalization, ffmpeg through its hardened runner for other formats, silence-aware chunk plans, re-alignment and SRT/VTT.
- MCP `ymir_transcribe` (read-only; allowed under `--read-only`). It takes a path or base64 audio, never a URL. `ymirctl mcp --root DIR`
  limits the paths it may read.
- Testkit mock engine `/v1/audio/speech` in llama-server and vLLM-Omni flavors (`/props` voices, `/v1/audio/voices`,
  `x-audio-sample-rate`, sine WAV/PCM).
- `weirdnet-agent` 0.5.11 (speech out; `release.toml` updated). `InferenceHost::open_speak` refuses a guest's cloned voice
  (`guest-clone`) and a model outside its grant (`guest-model`).
- `ymirctl speak`: text, `-`, `--file` or a multi-speaker `--script`, with `--voice` (also `N=NAME` per speaker),
  `--design`, or `--clone-audio`/`--clone-text`/`--clone-consent`. It also takes `--model`,
  `--format wav|mp3|opus|flac|pcm16`, `--out FILE|-` (it never writes raw audio to a terminal) and `--chunk auto|off`.
  Long text is split to the model's `max_input_chars` and stitched with pauses and crossfades. It runs over the control
  socket (`ControlRequest::Speak`, with the clips and audio as raw bytes) through `Pool::speak`.
- MCP `ymir_speak` (mutating, so it is hidden under `--read-only`). `out` needs `confirm=true` and must be under
  `--root`. A reference clip is a path under `--root` or base64, never a URL or `data:`, and needs `consent`. It returns
  the path or base64 audio, plus the duration and usage.
- `weirdnet-openai` 0.2.5 (`release.toml` requires it). The loopback bridge now serves `POST /v1/audio/speech`
  (OpenAI fields plus `weirdnet` extensions: design, `data:` reference clips with consent, scripts, seed, language;
  `stream_format: "audio"`) and `POST /v1/audio/transcriptions` (multipart; json, verbose_json, text, srt, vtt).
  `/v1/models` lists `weirdnet.speech` and `weirdnet.inputs`. `[app.bridge] max_request_bytes` bounds audio bodies
  too, with a 413. Speech with no speaker in the pool is a 400.
- `weirdnet-model` 0.5.5 (`release.toml` requires it): the text-to-speech catalog.
  - `ymirctl models catalog [--purpose speak] [--json]` lists the eight speakers (five Qwen3-TTS, Kokoro 82M,
    VoxCPM2, Fish Audio Drama 3) with engine, size, license and speech profile.
  - `ymirctl models pull ID` takes catalog ids. GGUF speakers download with their projector; vLLM-Omni speakers
    are fetched by the engine.
  - Fish Audio Drama 3 (Fish Audio Community License) needs `--accept-license fish-audio-community`. Without it,
    it is refused before any request, by id or by either of its Hub repos.
- `ymirctl engines install vllm-omni`: vLLM-Omni and its matching vLLM release in a managed venv
  (`<home>/engines/vllm-omni`), with the same driver CUDA checks as `engines install vllm`. `backend = "vllm-omni"`
  speakers run from it.
- `weirdnet-backends` 0.4.10 (`release.toml` requires it): text to speech served (audio milestones 7 to 9).
  - `role = "speak"` on a `[[model.local]]`: llama.cpp with the model's projector, or `backend = "vllm-omni"` (run from
    `[model] vllm_omni`, default the managed venv). Validated with `ModelLaunch::check_speech`. The earlier refusal of
    `role = "speak"` and catalog speaker ids (in node.toml and `models pull --register`) is gone.
  - `[model.local.speak]`: the speech profile's fields, narrowing only (`presets`, `languages`, `max_input_chars`, ...),
    and `guests`. Speakers under a restricting license (Fish Audio Drama 3) are closed to guests of a shared pool unless
    `guests = true` (`guest-license`); `guests = false` closes any speaker.
  - The inference role routes infer/2 `Speak` to a node whose copy speaks (`Coordinator::speak`, cold load, failover);
    catalog/1 publishes purpose `speak`, the reported profile and the license, so `/v1/models` has `weirdnet.speech`.
    `ymirctl speak`, MCP `ymir_speak` and `POST /v1/audio/speech` reach real speakers.
  - `ymirctl status` shows `speaks (text to speech)` with the voices, cloning, sample rate, license and `not for guests`;
    MCP `ymir_models` adds `speech`, `license` and `limits`.
- Native video (video design Phase 2): `video = true` on a vLLM `[[model.local]]` (`ModelLaunch::with_video`) with
  `limits = { video_max_seconds, video_max_bytes, video_frames_per_minute }`. catalog/1 publishes `inputs.video` and the
  limits, the bridge's `/v1/models` `weirdnet.video`, and `ymirctl status` shows them, so Bragi V4 (`d39a236`) sends whole
  clips when they fit. llama.cpp and MLX models can't set it.
- M6 model-node fencing on weirdnet-backends 0.4.11, Intel macOS dropped, vllm-ray port hardening, rollout list without an inference role

### Changed

- Needs `weirdnet-backends` 0.4.11.
- `weirdnet-semcache` 0.2.3 with the `pool` feature (was 0.2.2).

### Removed

- Intel (x86_64) macOS: macOS is now Apple Silicon (`aarch64-apple-darwin`) only. The release no longer builds
  `ymir-VERSION-x86_64-apple-darwin.tar.gz`/`.zip` or the `ymir-VERSION-macos-x86_64.update.tar.gz` self-update bundle, the
  Homebrew formula is arm64-only, the pinned llama.cpp `macos-x64` engine is gone, and the macOS workflow no longer runs on
  `macos-15-intel`. v0.23.0 is the last release with an Intel Mac build; Intel Macs can still build from source with
  llama.cpp, unsupported.

### Fixed

- `ymirctl models rollout list` on a node without the inference role said "ymird is not running here" while ymird was running. It now says the node has no inference role, so no rollouts are routed there (and lists any in node.toml without suggesting `add`).

### Security

- `vllm-ray`: `ray_trust_firewall = true` now allows all-interface Ray listeners only on the firewalled ports, the new
  `[model] ray_trusted_ports` (default `6390-6399` and `10000-10999`, the documented `ymir_ray` firewall ranges). An
  all-interface listener on any other port is refused. The 0.22.1 run on two DGX Sparks had two outside any firewall rule
  (`*:42477`, a vLLM worker, and `0.0.0.0:44217`, a Ray agent) that the check let through.
- Ray's and vLLM's ports are pinned into those ranges unless `ray_args` sets them: node manager, object manager,
  runtime-env agent, dashboard agent and metrics ports (10003 to 10008), workers 10010 to 10899, the head's client server 10001,
  and `VLLM_PORT=10900` for vLLM's internal ports. The default `ray_port` is 6390 (was 6379, Redis's port).

## [0.23.0] - 2026-11-27

### Added

- Sharing a pool with another Weirdnet identity (`weirdnet-agent` 0.5.9 guests): `ymirctl pool share USER_ID` records a synced
  guest grant (optional `--peer` pinning, `--models` allowlist, `--scopes`, `--expires`) and prints a `wnet-pool1:` token and a
  `weirdnet-pool://share/` link with the pool's inference nodes; `pool unshare` revokes it on every node and `pool guests` lists
  grants. Guests get catalog/1 and infer/2 only: `Input::Context` (conversations), wake cards, tasks, admin, models, uploads and
  training stay on the roster check. Revocation refuses the next request, and catalog subscriptions are now re-checked every 5 s.
  See [docs/design/pool-sharing.md](docs/design/pool-sharing.md).
- Video milestone 2 (transcription role and route, measured limits): a `[[model.local]]` with `role = "transcribe"` (Voxtral
  through llama.cpp with its audio projector, Whisper through vLLM) is published in catalog/1 with purpose `transcribe` and
  served over infer/2 `Transcribe` (`weirdnet-agent` 0.5.9 `Pool::transcribe`). The inference role routes it
  (`Catalog::route_transcribe`) to a model node whose copy transcribes, loading it if cold and failing over between nodes;
  a pool without a transcriber, or a named model that doesn't transcribe, gets a 400. A transcriber is never the main chat
  model or a stand-in target, MLX is refused for it, and transcripts and audio are neither cached nor logged.
- Limits measured at load (`weirdnet-backends` 0.4.9): ymird keeps measured limits in the models dir
  (`Supervisor::set_limits_store`), so GGUF and projector figures survive a restart, and the context the engine reports at
  load (llama-server `/props`, vLLM `max_model_len`) is the context per request in catalog/1 and `ymirctl status`
  (`context N per request (measured)`). The operator's `[model.local] limits` still win field by field; unknown fields stay absent.
- `ymirctl status` shows `transcribes (speech to text)`; `ymirctl pool models` and the status JSON show purpose `transcribe`.
- Cross-identity pool sharing (M11: ymirctl pool share/unshare/guests, weirdnet-agent 0.5.9 guests) and video milestone 2 (transcription role and route over infer/2, limits measured at load).

### Changed

- `weirdnet-agent` 0.5.9, `weirdnet-backends` 0.4.9, `weirdnet-model` 0.5.4.

## [0.22.1] - 2026-11-27

### Fixed

- `vllm-ray` listener check: Ymir now checks every process under the Ray and vLLM processes it starts, the members of their
  process groups and, transitively, all their children in any process group or session. It used to check only the `ray start`
  process group, which missed Ray's workers (vLLM's workers, NCCL, torch.distributed); on a real two-node run they listened on
  the LAN and Tailscale addresses and the group was not refused. The leader's `vllm serve` tree is checked as well, and stopping
  a group kills what is left of the tree. Tested with a mock worker in its own process group ([m7_ray.rs](crates/ymir-testkit/tests/m7_ray.rs)).
- Ray's workers are pinned to the private link: the Ray head, members' `ray start` and `vllm serve` get `VLLM_HOST_IP`,
  `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` for the link's address and interface.
- All-interface Ray listeners allowed by `ray_trust_firewall` are logged at info (once per process and port set), not debug.
- `ymirctl engines install vllm` picks a PyTorch CUDA build the GPU driver can run: it reads the driver's CUDA version from
  `nvidia-smi` and, for CUDA 13.0 or newer, uses PyPI's PyTorch (a CUDA 13.0 build) instead of `--torch-backend=auto`, which
  chose cu132 on driver 580 and broke Inkling 2 Mini's vision encoder. CUDA 12.6 to 12.9 drivers get PyTorch's matching index
  (with `--version`; the nightly needs CUDA 13), older drivers are refused, and the new `--torch-backend` overrides. The install
  fails when `torch.version.cuda` is newer than the driver's, and `ymir-install.json` records the driver CUDA, the backend and
  PyTorch's version and CUDA.
- The installer's Inkling 2 Mini check also accepts `Inkling2LoopForConditionalGeneration`.
- The installer runs `uv` and pip from the engines dir, so a `uv.toml` the service user cannot read in the caller's working
  directory (`sudo -u ymir` from a home) no longer stops it.
- Vllm-ray fixes from the first real GPU run: the listener check follows Ray's whole process tree, Ray and vLLM workers are pinned to the private link, and ymirctl engines install vllm picks a PyTorch CUDA build the driver can run.

## [0.22.0] - 2026-11-26

### Added

- `ymirctl engines install vllm`: vLLM and Ray in a managed venv (`<home>/engines/vllm`), with `uv` when it is on PATH
  (else `python3 -m venv` and pip, Python 3.10 to 3.13), for CUDA, ROCm or CPU (detected, or `--accel`; ROCm and CPU need
  `--index-url`), `--version`, `--dry-run`, `--reinstall`. It checks that `vllm` and `ray` run and records what it installed.
  By default it installs vLLM's nightly (`https://wheels.vllm.ai/nightly`), the only vLLM that runs Inkling 2 Mini until
  0.35.0 (vllm-project/vllm#69028, merged 2026-11-21; 0.34.0 lacks it), checks that vLLM's registry has
  `InklingForConditionalGeneration`, and records it so ymird's Inkling check accepts the nightly's `0.34.1rc1.devN`
  version. `--version V` installs a PyPI release instead.
  `ymirctl engines status`, `upgrade vllm`, `uninstall vllm` (only a venv it made). `ymird` finds both programs with the
  default `vllm = "auto"` / `ray = "auto"`, so no `PATH` or `node.toml` change is needed.
- M7 vLLM with Ray groups: `[[inference.split]] backend = "vllm-ray"`. The leader runs `ray start --head` on its private link,
  waits until every member's `ray start --address` has joined (`ray status`), then runs `vllm serve
  --distributed-executor-backend ray` on loopback, with `--tensor-parallel-size` and `--pipeline-parallel-size` from the plan
  (default: the fewest GPUs per member, by the number of members; `tensor_parallel`, `pipeline_parallel` and per-node `gpus`
  override them). New settings: `[model] ray`, `ray_args`, `ray_trust_firewall`, and `[[model.split]] engine = "vllm"`. Ray has no
  authentication, so Ymir checks every Ray process group's TCP listeners and refuses any that is not on the private link or
  loopback. Ray's GCS listens on all interfaces anyway, so a real cluster needs a host firewall and `ray_trust_firewall = true`.
  Linux only. Tested with mock `ray` and `vllm` ([m7_ray.rs](crates/ymir-testkit/tests/m7_ray.rs)); not yet on real GPUs.
- Limits for video clients (LF-43): catalog/1 entries carry `context`, the window one request can count on (smallest
  across nodes, llama.cpp's context split over its slots, absent when any node doesn't say), and `limits`, the strictest
  `MediaLimits` across nodes (images per request, per-image token cost or patch, edge, audio length, request bytes), from the
  engine or `limits = { ... }` on a `[model.local]`; nothing is defaulted. `[bridge] max_request_bytes` sets the OpenAI
  bridge's body limit (a 413 names it). `ymirctl status` shows both. Weirdnet: agent 0.5.7, backends 0.4.8, openai 0.2.4.
- M7 vLLM with Ray groups (vllm-ray, private-link only), ymirctl engines install vllm (a managed vLLM nightly that runs Inkling 2 Mini, plus Ray), and video limits in catalog/1.

### Changed

- Group processes (`rpc-server`, the leader's `llama-server`) now stop with their whole process group (SIGTERM, 10 s, then
  SIGKILL), and `ymird` stops every group on shutdown, so nothing a group started outlives it.
- `[model] vllm = "auto"` (the default) and the new `ray = "auto"` use the managed venv under the engines dir
  (`engines/vllm/bin/`) when it exists, before `PATH`.

## [0.21.0] - 2026-11-26

### Added

- FreeBSD (M9 BSD packages): `ymirctl service install --system --run-as USER` writes an rc.d script
  (`/usr/local/etc/rc.d/ymird`): `daemon(8)` runs `ymird` as that account, restarts it 5 s after it exits and writes its
  output to `state/logs/ymird.log`; `sysrc ymird_enable=YES` and `service ymird restart` start it, `service stop` and
  `uninstall` stop it, unset `ymird_enable` and remove the script. FreeBSD has no per-user services, so user scope is
  refused there; the system node folder defaults to `/var/db/ymir`.
- `scripts/package.py --target x86_64-unknown-freebsd` (or aarch64) writes `ymir-VERSION-TRIPLE.tar.gz` and, on a FreeBSD
  host, `ymir-VERSION-TRIPLE.pkg` (`pkg create`; its message names the `misc/llama-cpp` port, since there is no bundled
  engine for FreeBSD).
- Releases carry `ymir-VERSION-x86_64-unknown-freebsd.tar.gz` and `.pkg`, built in a FreeBSD 14.2 VM by a new
  Release workflow job (x86_64 only; no bundled engine).
- `.github/workflows/freebsd.yml`: a FreeBSD 14.2 VM builds and tests `ymird` and `ymirctl`, packages them, installs the
  pkg, and runs the rc.d service through a chat with the mock engine, a stop (no engine left) and an uninstall.
- M6 semantic answer cache: `[inference.cache] embedding_model = "ID"` (with `threshold`, a cosine distance, default
  0.12; `ttl`, default `24h`; `entries`, default 1024) puts `weirdnet-semcache` 0.2.2's `SemanticCache` behind the
  exact cache. Single-turn, text-only prompts with no tools are embedded with that model (only while it is loaded)
  and replay a stored answer for the same model, weights, system prompt and sampling when they mean the same; hits
  are served by `semantic-cache`. `cache: bypass` and `refresh` apply. `[inference.cache]` is now validated (mode,
  threshold, ttl, entries).
- FreeBSD x86_64 tar.gz and pkg on the GitHub release (M9), the M6 semantic answer cache, and one sync session per device (weirdnet-sync 0.8.5).

### Changed

- `weirdnet-semcache` 0.2.1 → 0.2.2.
- Device sync pulls the roster and every other type due (conversations, wake cards, training jobs) from each device in one session (`weirdnet-sync` 0.8.5 `pull_types_shared`: one hello and roster catch-up, not one per type). A type a device refuses fails alone; devices on 0.7.1 to 0.8.4 answer it. `weirdnet-sync` 0.8.4 → 0.8.5.

## [0.20.0] - 2026-11-26

### Added

- Push wake-ups, Ymir's side (M9, with Bragi 0.15.0's B4; `weirdnet-push` 0.1.1): a node that holds the seed syncs Bragi's wake cards (`bragi.wake`, sealed) with the user's other full devices and can wake a Bragi device so it syncs: `ymirctl pool wake` lists the devices, `ymirctl pool wake DEVICE [--connection]` sends a sealed, content-free wake through the relay the device keeps a wake connection to (Bragi's opt-in "Wake through your relay"). No service grant lists `bragi.wake`, so a cert-only inference or model node never holds the cards (`service_bundle` refuses a grant that would). Cards are pulled every 2 minutes, not every sync pass. APNs and FCM are not built.
- M6, moving a model between nodes: `ymirctl move MODEL --to NODE [--from NODE] [--grace 60]` loads the model on
  the target (which needs its own copy), sends new requests there at once, lets the old node finish the answers
  it is streaming (at most the grace time) and then unloads it there. A target without a copy, a model loaded
  nowhere else, the same node twice and a failed load on the target are refused, with the old node left as it
  was (`Coordinator::move_model`, `ControlRequest::Move`).
- M6, placement and replication: `[inference.placement] replicas = { MODEL = N }` (and `every_secs`, default 15)
  keeps each listed model loaded on N model nodes that take new requests, one step per model per round: load it
  on the node with its own copy and the fewest loaded models (never a draining or reserved node, one where it
  failed to load, or one where it would evict another ready model of its swap group), or unload it from an
  idle extra (never one with answers in flight). Models not listed are left alone. A count of 0 or over 64 is
  refused when node.toml loads.
- One inference node places at a time: a cert-only inference node (`ymir.inference` grant) votes on and stands
  for the `ymir.scheduler` lease (weirdnet-sync 0.8 leases; terms kept in `voter.cbor`) and places while it
  holds it; one that holds the seed places only while no cert-only inference node exists;
  `scheduler_eligible = false` never places (`Membership::scheduler_candidate`, `enable_scheduler_voter`).
- The MCP tool `ymir_move_model` does the same, marked MUTATES THE POOL and only with `confirm: true`
  (`grace` capped at 600 s); `--read-only` hides it.
- Tests: `crates/ymir-core/tests/move_model.rs` (fake nodes) and `crates/ymir-testkit/tests/m6_move.rs`
  (separate daemons over Weirdnet: a slow answer streaming from the old node finishes whole, the move waits
  for it, new answers come from the new node, refusals change nothing, and the MCP tool moves it back). The
  daemon-test helpers that `m6.rs` had are now shared in `tests/common/pool.rs`. Placement:
  `placement::tests`, `m6_placement.rs` (daemons: two replicas come up, stay at two, follow a drain and settle
  back) and `m6_scheduler_lease.rs` (two cert-only inference nodes: one holder at a time, takeover with a
  higher term).
- M6 placement and replication under the scheduler lease, ymirctl move and ymir_move_model, push wake-ups (Ymir side)

## [0.19.0] - 2026-11-26

### Added

- Training files over Weirdnet (P3b blob transfer, `/ymir/blobs/1`): a board job's dataset and checkpoints
  move between the owner's devices, so another node resumes a job without a shared folder or copying files
  by hand. Every `ymird` on Weirdnet serves its training store (`LocalBlobs`) to the owner's linked devices
  and fetches from them (`blobs_net::BlobsClient`); `ymirctl train run --job` / `train resume` ask it to
  (`JobCall::Fetch`), into the same store. Before a run the job's dataset is fetched from its poster (or
  any holder of its checkpoint) and its last checkpoint from the checkpoint's holders, in order, trying the
  next one when a holder is unreachable, refuses, stalls for 60 s or sends anything wrong.
- A fetch trusts nothing the holder says about the files: the manifest must hash to the asked root, the file
  list comes from the manifest, each file's size and sha256 are checked as it arrives into a staging
  folder, and only a complete bundle enters the store. A node that fetched a checkpoint to resume adds
  itself to the checkpoint's holders on the job (`JobStore::set_holders`, the board's `Claim::set_holders`).
- Training files over Weirdnet (P3b blob transfer, /ymir/blobs/1): another node resumes a board job with its dataset and checkpoint fetched from the devices that hold them, each file checked against its manifest; no shared folder or copying by hand.

## [0.18.0] - 2026-11-26

### Added

- Resumable training jobs on the synced job board (training plan P3b, between nodes):
  `ymir_core::train_board::BoardJobStore`, the `JobStore` over `weirdnet-agent`'s `JobBoard<TrainJob>`
  (job type `ymir.train`, claims as majority-vote leases among the devices with the model role). A claim
  waits up to 30 s for the voters to answer (`CLAIM_QUORUM_WAIT`, a job just posted reaches them first).
  On Weirdnet `ymird` holds the board, and `ymirctl train run --job`, `train resume`, `train jobs`,
  `train job pause|unpause|cancel` and `train status` use it through the control socket
  (`ControlRequest::Jobs`, `train_jobs_ctl::ControlJobStore`); off Weirdnet, or with no `ymird` running,
  they keep the node's file store. `/ymir/train-status/1` lists the board's jobs too.
- Model nodes work the board: their service grant is `["ymir.pool", "ymir.train"]` (it was roster only),
  and a model node with that grant votes on `ymir.train/` claims (`Membership::enable_train_voter`;
  terms kept in `voter.cbor`, written before each grant; after a start it grants nothing for one claim
  time, 60 s by default). A cert-only model node holds the key for the training jobs only, never the
  epoch key: it cannot open conversations (`ymir.context`). Re-link existing cert-only model nodes
  (`ymirctl pool add --service ... model` from a seed holder) to give them the new grant.
- The sync pass pulls `ymir.train` with every device that holds it (full devices, and service devices
  granted it); a cert-only device syncs every type in its grant.
- Training jobs on the synced job board between nodes (P3b): ymird holds it, model nodes vote on and claim jobs without access to conversations; weirdnet-sync 0.8.4

### Known limits

- A job's dataset and checkpoints stay in the store of the node that wrote them (`LocalBlobs`): the
  board carries the job and its checkpoint pointer to every device, but another node can only resume
  the job if it already has those files. Moving them over Weirdnet is the next step.

### Changed

- `JobStore::claim`, `finish`, `fail` and `release` are async (the board asks the voters); checkpoints and
  renewals stay as they were. `ClaimError::NoQuorum`.
- weirdnet-agent 0.5.6 (feature `jobs`) and weirdnet-sync 0.8.4: per-type keys for service devices
  (0.8.3) and type-scoped sealed records (0.8.4), so a cert-only inference node still seals and opens
  `ymir.context`. Since 0.8.3 a peer refuses a service device's sync for any type outside its grant
  (`type-not-granted`), so the model node's grant lists `ymir.pool` too.

### Fixed

- Two saves of a device's Weirdnet state at once (the sync pass and a control request, say) no longer fail
  with "writing .../roster.json: No such file or directory": each write has its own temporary file and
  saves take turns (the p2 failure under load).

## [0.17.0] - 2026-11-26

### Added

- `[model] upload = false`: the node refuses uploads (`not-allowed`, "uploads are off on this node") while pulls,
  listing and removals keep working (model-upload U10, weirdnet-backends 0.4.7 `WritePolicy::with_uploads`).
  `ymirctl models upload` says that node has uploads off, and `--node auto` passes over it to the next node with room.
- Uploads can be turned off per node ([model] upload = false); weirdnet-backends 0.4.7 and weirdnet-net 0.8.3

### Changed

- weirdnet-backends 0.4.7 and weirdnet-net 0.8.3. Local placement lists the store with `StoredEntry::list` instead of
  building entries from JSON; `/ymir/uploads/1` takes 16 streams at once (was 64), since dropped streams are now
  released promptly.

## [0.16.0] - 2026-11-25

### Added

- `ymirctl models upload DIR|PROJECTOR` without `--node` (model-upload U9): on a machine that serves models (the model role) a directory of safetensors or MLX weights, a PEFT adapter or a GGUF vision projector is placed in this machine's models directory with its provenance and saved in node.toml, as a node does with an upload (it serves after a restart); on a machine that serves none it goes to the other model node with the most room after what it keeps free. `--node auto` picks that node for any upload.
- `ymirctl models upload ... --rollout NAME --inference NODE`: the upload joins that inference node's rollout over Weirdnet (`/ymir/rollouts/1`), saved in its node.toml unless `--no-persist`, instead of this machine's.
- `ymirctl batch --jsonl` without `--license` takes the teacher's license from `--license-from OWNER/NAME` (the Hub
  repo's model card) or from the pool catalog, and records where it came from (`hub:OWNER/NAME`, `pool`); it still
  refuses when neither knows it.
- `ymirctl train status [--node NODE]`: a model node's runs and jobs over Weirdnet (`/ymir/train-status/1`, read-only,
  any of the owner's linked devices), for Bragi's training view.
- `ymirctl train seed questions` and `train seed prompts`: seed prompts from source texts the operator fetched, in two
  passes through the teacher (excerpts to questions, questions to prompt rows that keep their source).
- Resumable training jobs (training plan P3b, Ymir side): `ymirctl train run --job` checkpoints after each epoch, and
  `ymirctl train resume JOB` carries a failed, lost or paused job on from its last checkpoint, checked against the
  job's dataset, settings, base revision and trainer build; `train jobs` lists them and `train job pause|unpause|cancel`
  manages them. Ctrl-C pauses a job. A job has a lease with a fencing term, attempts (3) and a retry back-off. The job
  record is kept on the node until `weirdnet-agent` 0.6.0 syncs it (`ymir_core::train_job`); then `[train] resume =
  true` lets a node carry on other nodes' jobs.
- Trainer interface 2: `train --checkpoint-dir DIR` and `--resume CKPT` (`ymir-train-checkpoint/1`); Ymir still runs
  interface 1 trainers for plain runs. `scripts/trainer.py` speaks it: with checkpoints it runs `llama-finetune` one
  epoch at a time (the pinned build saves weights only, so AdamW's state restarts each epoch).
- Model uploads without --node (local placement, --node auto, rollouts on another inference node); resumable training jobs (P3b); teacher license from the Hub or pool; train seed questions|prompts; training status over /ymir/train-status/1

### Changed

- `--projector-for` no longer needs `--node`. `ymir_core::upload_net::save_entry` (node.toml saving, shared by `/ymir/uploads/1` and local uploads), `ymir_core::upload::local::place` and `is_outgoing_only`.

## [0.15.4] - 2026-11-25

### Added

- `ymirctl update status` shows whether self-update is on, its interval and feed, and the last check's result (kept in `updates/autoupdate.json`).

### Fixed

- Ymirctl update status shows the self-update settings and the last check.

## [0.15.3] - 2026-11-25

### Added

- Hands-off self-update: `ymird` checks the release feed on a schedule (`[update]` in node.toml: on by default, `interval = "6h"`, `channel`, `feed`, `variant`, `restart`), downloads this machine's signed `.update.tar.gz`, verifies and stages it against the pinned root, and restarts into it under its service; a release that doesn't come up healthy is rolled back to the last good one. `ymirctl update check` does one check by hand. Nothing happens without a pinned update root.
- The pool catalog says where each model came from (`hub`, `upload`, `train`) and its license, when its node knows
  (model upload U8): model nodes put both in their capability record from provenance records and node.toml, and on
  every upload, peer copy and Hub pull; catalog/1, `/v1/models` (`weirdnet.origin`, `weirdnet.license`),
  `ymirctl models` and the MCP `ymir_models` tool show them.

### Changed

- weirdnet-agent 0.5.4, weirdnet-backends 0.4.5 and weirdnet-openai 0.2.3 (Weirdnet request D).
- A model placed in a node's store but not served (for example a projector for an embedding model) is logged as a
  warning on that node.

### Fixed

- Hands-off self-update in ymird ([update]); model origin and license in the pool catalog (U8).

## [0.15.2] - 2026-11-25

### Added

- Signed self-update bundles with every release: `ymirctl update sign-bundle` signs a bundle directory with a release key (checked against the org root and verified as a node would before anything is written), and the release flow (`scripts/weirdnet_release.py updates VERSION --upload`, weirdnet-project-helpers 0.4.0) publishes `ymir-VERSION-linux-{x86_64,aarch64}.update.tar.gz`, the CUDA ones and the macOS ones. A node takes one with `ymirctl update stage` and a restart.

### Fixed

- Signed self-update bundles with every release (ymirctl update sign-bundle; weirdnet_release.py updates).

## [0.15.1] - 2026-11-25

### Added

- A larger synthetic training fixture, `crates/ymir-testkit/tests/fixtures/decentralized-networks-large.dataset.jsonl` with its `ymir-dataset/1` manifest (16 conversations, 1297 tokens with Qwen2.5's chat template), long enough for a real `llama-finetune` step at context 256; the small fixture renders to 256 tokens.
- `scripts/engine.py build --trainer` also builds `llama-tokenize`, which the trainer uses to count the training text.

### Changed

- `scripts/trainer.py extract-lora` is fast: a randomized, truncated SVD, on the GPU through PyTorch when the trainer's venv has a CUDA build of it, else on the CPU several matrices at a time with one BLAS thread each. A rank 16 adapter for Qwen2.5-0.5B took 79 minutes on a busy machine before (28 minutes on a less busy one), and now 8 s on the CPU or 4 s on the GPU. `YMIR_TRAINER_SVD` (`auto`, `cuda`, `cpu`, `exact`) and `YMIR_TRAINER_THREADS` choose where and how wide.

### Fixed

- `scripts/trainer.py train` refuses a dataset too short to train on, with its token count and how many it needs, instead of letting `llama-finetune` crash (`GGML_ASSERT ... ggml_opt_dataset_init`). Upstream needs at least 2 x context + 1 tokens, with the context rounded up to a multiple of 256 as llama.cpp does, so at least 513. Without `llama-tokenize` next to `llama-finetune` (an older trainer build), the crash is turned into the same refusal.
- The trainer refuses a dataset too short for llama-finetune, a larger synthetic training fixture, and a fast extract-lora (seconds instead of over an hour).

## [0.15.0] - 2026-11-25

### Added

- More upload formats (model-upload plan, U7): `ymirctl models upload DIR --node NAME` sends a directory of safetensors weights to a vLLM node, or MLX weights to an MLX node, and a PEFT LoRA adapter directory with `--adapter-for` a vLLM model; `ymirctl models upload mmproj.gguf --node NAME --projector-for MODEL` sends a vision projector for a llama.cpp model. The directory is checked and hashed here (pickles, code and symlinks are refused) and again on the node, which places it, serves it and saves it in its `node.toml`: a `backend = "vllm"` or `"mlx"` entry, a LoRA on the base, or the model's `mmproj`. On the machine itself an upload is still a GGUF model or GGUF LoRA.
- Canary percentages (decision 8 in the model-upload plan): `ymirctl models rollout add NAME@N --model ID --canary PCT`, `ymirctl models rollout weight NAME@N --canary PCT` (also with `--inference NODE`, as `/ymir/rollouts/1`'s new `share` change) and `ymirctl models upload ... --rollout NAME --canary PCT` give a version exactly PCT percent of new conversations, any of 0 to 100 (such as 20 or 50); the other versions share the rest in their present proportions. A percentage named this way is not capped at the 10% canary share and needs no eval; an `--eval` given with it must pass.
- `[model] upload_engine` (`llamacpp`, `vllm` or `mlx`): the engine an uploaded full model must suit on that node. Unset, it is llama.cpp, unless `llamacpp = "off"`; then vLLM, then MLX. Before, every node took GGUF only.
- More upload formats and canary percentages

### Changed

- `ymirctl models upload ... --rollout NAME --canary` takes a percentage now (it was a raw weight, gated above 10%), and `--force` there only skips a failing `--eval`. Raising a version with a raw weight, `ymirctl models rollout weight NAME@N W`, keeps the canary share and the eval gate.

## [0.14.0] - 2026-11-25

### Added

- Upload to a pool (model-upload plan, U6): `ymirctl models upload FILE --node all` (every model node but this one) or `--node A,B` sends the file once, to the node with the most free space (or `--stage NODE`), and the other nodes copy it from that node, node to node (Weirdnet's `ModelsClient::replicate`), so this machine's uplink carries it once. Each node's free space is read first: a node without room after what it keeps free (`[model] upload_keep_free`, by default the larger of 10% and 20 GiB) is left out before anything is sent. Each copy is recorded and saved in that node's `node.toml` unless `--no-persist`. A node that can't copy from the other (it can't reach it, or runs an older Ymir) gets the file from this machine instead, and the output says so.
- Every model node's models/1 service can copy uploads from the owner's other nodes (a peer dialer with the node's certificate), and answers their copies of its own uploads.
- Upload to a pool: send once, the other nodes copy it node to node

## [0.13.0] - 2026-11-25

### Added

- Rollouts over Weirdnet (`/ymir/rollouts/1`, the follow-up to model-upload U4): `ymirctl models rollout list|add|weight|rollback|retire ... --inference NODE` reads and changes another inference node's rollouts by that node's rules (above the 10 percent canary share the request carries the eval rows from `--eval FILE`, or `--force`). A change applies at once and is saved in that node's node.toml; `--no-persist` changes only its live rollouts. Any of the owner's linked devices may, narrowed by `[inference] rollout_callers` (peer ids); `[inference] remote_rollouts = false` turns it off.
- Rollouts over Weirdnet: /ymir/rollouts/1 and ymirctl models rollout --inference

### Changed

- The rollout rules (`apply`, the canary gate, the eval gate, the node.toml rewrite) and the eval's scored row moved from `ymirctl` into `ymir_core::rollout_edit`, shared by both paths; behaviour unchanged.

### Fixed

- The Release workflow no longer puts the WiX debug database (`YmirSetup-VERSION.wixpdb`) among the release files or in `SHA256SUMS` (the bundle is built with `-pdbtype none`, as the MSIs were).

## [0.12.0] - 2026-11-25

### Added

- `ymirctl models upload FILE --node NAME --rollout ROLLOUT` (model-upload slice U3): the upload becomes the next version of a rollout on this machine, named `ID-rN`, at weight 0 once the node serves it. `--canary W` gives it traffic through the rollout gate (up to 10% freely; more with `--eval ROWS [--judge MODEL]`, which scores it against the version with the most traffic, or `--force`).
- `ymirctl models rollout list` shows each version's origin, license, base and dataset hash.
- `ymirctl status` rows carry the weights' revision each node reports.
- Model uploads join rollouts: ymirctl models upload FILE --node X --rollout NAME adds the next version at weight 0, --canary W goes through the eval gate, and rollout list shows provenance.

## [0.11.0] - 2026-11-24

### Added

- `ymirctl models upload FILE --node NAME` (model-upload slice U2): send a GGUF model or LoRA adapter (or a training run's adapter, `--from-run`) from this device to another of your model nodes over Weirdnet. It goes in 48 KiB chunks checked on the node, resumes after Ctrl-C or a dropped link, keeps `[model] upload_keep_free` free on the node (default: the larger of 10% and 20 GiB), is served by the node's `ymird`, gets its revision recorded for the pool, and is saved in that node's node.toml unless `--no-persist` (Ymir's `/ymir/uploads/1`). Any linked device may upload. Refusals say why (`exists`, `no-space`, `wrong-arch`, ...). A llama.cpp adapter is used from its base's next start, and the message says so.
- Model uploads to other nodes: ymirctl models upload FILE --node X (resumable, saved in the node's node.toml), on weirdnet-model 0.5.3 and weirdnet-backends 0.4.4.

### Changed

- `weirdnet-model` 0.5.3 and `weirdnet-backends` 0.4.4. `ymirctl models upload` and `train run` now use `weirdnet-model`'s artifact inspection, `Provenance` (`weirdnet-provenance/1`) and `ModelStore::import`; an uploaded model goes to `models_dir/ID/` (was `models_dir/uploads/ID/`, where earlier uploads stay). Behaviour is otherwise the same.

## [0.10.0] - 2026-11-24

### Added

- A trainable dataset fixture, `crates/ymir-testkit/tests/fixtures/decentralized-networks.dataset.jsonl` with its `ymir-dataset/1` manifest (synthetic, CC0-1.0), which `ymirctl train run --dataset` accepts; a test checks the manifest's hashes and counts against the fixtures.
- `ymirctl train run --node NAME`: start a training run on another of your model nodes from any linked device, app-only ones included, over Weirdnet (`/ymir/train/1`). The node takes runs only with `[train] remote = true` (off by default), from your linked devices (`[train] callers` narrows them); the dataset and its manifest go with the run (up to 24 MiB), the node reserves itself for the run as a local run does, progress streams back, and Ctrl-C cancels it there. `--add` is refused with `--node` (node.toml is never edited over the network), and `--from` names a GGUF in the node's models directory.
- Train run --node over Weirdnet; trainable dataset fixture

## [0.9.0] - 2026-11-24

### Added

- `ymirctl models upload FILE [--name ID] [--adapter-for BASE] [--license L] [--no-register]`: put a GGUF model or GGUF LoRA adapter trained elsewhere into this node's models directory. The header is checked (an adapter against its base's architecture), the file is hashed while it is copied in atomically, a `provenance.json` beside it records the files, hashes, revision, license (optional) and base, and the entry is added to node.toml with that revision (`--no-register` only prints it). At least 10 percent of the disk or 20 GiB stays free. Local only; uploading to other nodes comes next ([plan](docs/design/model-upload.md)).
- `ymirctl models upload [FILE] --from-run RUN_DIR`: upload a `ymirctl train run` adapter with its run record as the provenance (origin `train`: base, dataset record, trainer, run). The file must match the record's SHA-256 and the base here the revision it was trained on.
- Training: llama-finetune parses chat-template special tokens; model upload (U1, U5); M9 bundle fetcher; Windows bench sandbox

### Changed

- `ymirctl train run` puts its adapter in `models_dir/adapters/ID/ID.gguf` (was `adapters/ID.gguf`) with a `provenance.json` and `adapter.json` beside it, through the same import as uploads, and `--add` registers it with its content revision (`sha256:...`, the same on every node) instead of the run id. Adapters from earlier runs stay where they are.
- The llama.cpp trainer for `ymirctl train`, `scripts/trainer.py`, pinned to the engine's llama.cpp build (b12628). `train` runs upstream `llama-finetune` on an F32 GGUF base with conversations rendered in the base's chat template, and `extract-lora` keeps the top `rank` singular directions of each weight's change as a GGUF LoRA adapter. `scripts/engine.py build --trainer` builds `llama-finetune`, which upstream's release files don't include, and `scripts/trainer-requirements.txt` lists its Python packages. Tested against a fake `llama-finetune` only.
- M9 bundle fetcher: `ymirctl update fetch SOURCE [--announcement FILE]` downloads a signed bundle directory over HTTPS (or from a directory). Its manifest is checked against the pinned root before anything else is downloaded, each file is read up to its signed size, and an announced manifest must match. `ymirctl update watch --relay ADDR [--fetch] [--once]` hears Ymir's update announcements from a Weirdnet relay that carries them (`/weirdnet/updates/1`) and can stage what it hears. Moves to `weirdnet-update` 0.2.2 with its `wire` feature.
- The llama.cpp trainer's `llama-finetune` now tokenizes the training text with `parse_special = true`, so the chat template's special tokens (`<|im_start|>` and the like) train as the tokens the model emits instead of as text. Upstream b12628 has no such option, so `scripts/engine.py build --trainer` applies `packaging/engines/patches/llama-finetune-parse-special.patch` to `llama-finetune`'s source only (`llama-server` and `rpc-server` stay upstream's), and `scripts/trainer.py` refuses a `llama-finetune` without it. `trainer.py version` also lists the patches. The patch goes when upstream releases a fix (tracked: draft ggml-org/llama.cpp#31258).
- `ymirctl bench` scores code answers on Windows too: Python runs in a Job Object (5 s of CPU per process, 2 GB of memory, at most 8 processes, all killed afterwards) in an empty directory with an empty environment. The network is not cut off there, unlike `unshare` on Linux. On macOS code questions stay unscored, now said plainly and checked in CI: macOS refuses both memory limits (`ulimit -v` and `-d`), so the sandbox never ran code there.

### Fixed

- `scripts/engine.py build` passes the pinned build number to llama.cpp, whose shallow clone otherwise reported `build 1`, and `scripts/trainer.py` reads llama.cpp 1.0's version line (`version: 1.0.0-dev (build 12628, ...)`). Before this, a `llama-finetune` from `build --trainer` was always refused as the wrong build.
- `ymirctl bench`'s code sandbox now applies its limits where `sh` is dash (Debian, Ubuntu). It used to set every limit in one `ulimit` call, which dash refuses, with the error hidden, so code ran with no CPU, memory, file-size or process limit, only the 10 s wall clock. Each limit is now set on its own, with each shell's spelling. If one can't be set, code questions are left unscored.

## [0.8.0] - 2026-11-24

### Added

- M10, cert-only server links: a server can join with a node certificate and a user-signed service grant, never the identity seed. `ymirctl pool add CODE --service inference|model` sends one (an inference node gets the pool's and conversations' keys, a model node none), `pool link --cert-only` accepts only that, and `pool cert-only` moves a node linked with the seed (same peer id; the `seed` file is overwritten and deleted). A cert-only node keeps `credential.json` (the user's public key) instead of `seed` and cannot link, approve or revoke devices; revoking it from a seed holder leaves the identity unchanged. `pool devices` shows cert-only nodes and their roles. Moves to `weirdnet-sync` 0.7.1 and `weirdnet-device-link` 0.4.2.
- Training plan P3a, fine-tuning on one node: `ymirctl train run --base ID --dataset FILE` trains a LoRA adapter with the trainer in `[train]`. The project lead's choice is upstream llama.cpp's full fine-tuning plus a LoRA extraction step, pinned to one build, and a trainer reporting another build is refused. Only datasets with a manifest are taken (a generated dataset's teacher license must be known). The node's GPU is held for the run: a running ymird unloads its models and loads none until the run ends, refused when the node is the only one serving a loaded model unless `--force`, and a ymird started meanwhile loads nothing. The adapter goes to `adapters/` in the models directory with a `run.json` record, and `--add` puts it in node.toml. `train reserve`/`release` hold and free a node by hand, `train check` tests the trainer, `train list` shows runs. `ymirctl nodes` shows reserved nodes. Moves to `weirdnet-backends` 0.4.3 (node reservations).
- Training plan P4b, versioned rollouts: `[[inference.rollout]]` gives a model name versions with traffic weights. Each conversation stays on one version, `NAME@N` pins one, and the catalog lists both. `ymirctl models rollout list|add|weight|rollback|retire` changes them in node.toml and in the running ymird at once. A version gets up to 10% of new conversations freely; more needs `--eval FILE` (a `ymirctl eval --out` file in which it does at least as well as the version with the most traffic) or `--force`. Answers are cached per version, and apps are told the name they asked for.
- `crates/ymir-testkit/tests/release_requires.rs`: CI fails when `release.toml` `[[requires]]` no longer matches Cargo.toml and Cargo.lock.
- Cert-only server links, ymirctl train with node GPU reservations (mock trainer only), weighted model rollouts with canary, eval gate and rollback, and a green Windows CI.

### Fixed

- `ymirctl bench` scores code answers only on Linux, macOS and BSD, where they run in the sandbox (`ulimit`, and `unshare` when it works). On Windows, code questions are left unscored instead of failing, and Windows CI passes again.
- The training lock is not checked for a dead process on Windows: a hold there lasts until `ymirctl train release`.

## [0.7.0] - 2026-11-24

### Added

- Training plan P2, consented conversation export: `ymirctl context train ID [--off]` gives or withdraws a conversation's training consent (its own `{conversation}/train` record, off unless set, synced); `context show` marks `[training]`. `ymirctl context export --training OUT.jsonl [--keep-system] [--redact REGEX]...` writes only consented, live conversations as chat-format JSONL, with system prompts, tool calls, attachments and reasoning stripped, cut at incomplete or stand-in answers, plus `OUT.manifest.json` (`ymir-conversations/1`); both owner-only, and only counts are printed. `ymirctl context withdrawn MANIFEST` lists what an earlier export should drop. Messages deleted in Bragi are skipped.
- Consented conversation export for training (skips messages deleted in Bragi), and engine launches that survive a taken port.

### Fixed

- A model's engine could lose the port ymird told it to another process before binding it, and then fail to start, or another server answered in its place. `weirdnet-backends` 0.4.2 checks that the server on the port is the launched engine (its key, its model) and tries again on a new port, without counting a crash. `release.toml` requires 0.4.2. The mock engine's `/v1/models` is behind its key, like llama-server and vLLM.
- Tests: a free-port race made `mcp_http::token_host_and_origin_are_checked` flaky under load (it picked a free port, let it go, and the server bound it later, by which time another test could have it). `ymirctl mcp --http` and the mock engine now bind port 0 in tests and the test reads the port they print; tests that must write a port into a config pick it outside the OS's ephemeral range (`ymir_testkit::config_port`). The mock engine and mock rpc-server print the port they actually bound.

## [0.6.0] - 2026-11-23

### Added

- `lora_slots = N` on a vLLM `[[model.local]]`: the base starts with LoRA on even with no adapters listed, so adapters can be served on it later without a restart. `ymirctl models adapter slots BASE N|--off` sets it; `adapter list` shows it.
- The base-revision check: `[[model.local.lora]]` takes `base_revision` and `base_quant`, the base's revision and quantisation the adapter was trained on. If the base has moved on, ymird doesn't serve the adapter (an error in the log names both revisions; the base still serves) and `adapter list` marks it NOT SERVED. `ymirctl models adapter add` records the base's current ones (`--base-revision`, `--base-quant` to override) and refuses an adapter that wouldn't serve.
- An opt-in real-vLLM test of runtime LoRA with `lora_slots` (`YMIR_TEST_VLLM_LORA`).
- LoRA slots for vLLM bases, ymirctl models adapter slots, and the adapter base-revision check.

## [0.5.0] - 2026-11-23

### Added

- Live LoRA adapter changes, without restarting the base where the engine allows: `ymirctl models adapter scale ID S|--reset --node NAME` (llama.cpp, from the next request), `adapter serve ID --base BASE --node NAME` (an adapter already on the node's disk) and `adapter unserve ID --node NAME` (its files stay). vLLM loads and unloads adapters at run time; llama-server only re-enables files it started with, so a new adapter file still serves after the base's next load. In memory only; `node.toml` is unchanged.
- `ymirctl chat --adapter-scale S`, and `"adapter_scale"` in a bridge request body: how strongly a LoRA adapter applies to one answer (llama.cpp).
- The catalog names each adapter's base (catalog/1 `base`; `weirdnet.base` in the bridge's `/v1/models`), so apps can label adapters.
- Live LoRA adapter changes and per-request scale, on the current Weirdnet crates.

### Changed

- `release.toml` requires `weirdnet-backends` 0.4.1 from crates.io (`[[requires]]`), so a release cannot go out against an unpublished or overridden engine crate.
- `weirdnet-agent` 0.5.2, `weirdnet-backends` 0.4.1, `weirdnet-openai` 0.2.2 and `weirdnet-alerts` 0.2.2 (with `backends`). Engine alerts come from `weirdnet-alerts`' monitor again; Ymir's interim copy (`ymir_core::engine_alerts`) is removed.

### Fixed

- The context plan's log line gives the whole estimate for a context set in `node.toml` too (KV and buffers, and the total with weights), at start-up and at load time.

## [0.4.0] - 2026-11-23

### Added

- LoRA adapters on a loaded base (training plan P4a): `[[model.local.lora]]` (`id`, `file`, `scale`, `revision`) serves each adapter as its own model id on its base's engine (llama.cpp `--lora` with the adapter and scale per request; vLLM `--enable-lora`). The catalog and `ymirctl status` list adapters with their base, requests are routed by the adapter's id like any model, and the context planner counts adapter weights in the base's memory. `ymirctl models adapter add | remove | list` edits `node.toml`; `ymirctl models pull REPO --node NAME --adapter-for BASE --serve` pulls an adapter onto a node and serves it without a restart. Adapters that don't match their base are dropped at start with an error, and the base still serves.
- LoRA adapters on a loaded base model, and context sizing that matches what is actually loaded.

### Fixed

- `ymirctl models context` agrees with the load-time planner: with ymird running it sizes each model as ymird would if it were asked for now, beside what runs and on measured free memory, with a loaded model's own memory counted back. On a 128 GB Spark it had shown Inkling at 321,536 tokens with 41.2 GiB free and warned that the 382,976 it ran with might not fit: it showed the start-up plan, which keeps room for every model in `node.toml` that could run beside it (there qwen3.8-27b-nvfp4 at 131,072 and the embedding model, about 33 GiB). Without ymird it still shows the start-up plan, and says so.
- A long prompt is no longer taken for a stalled node. The inference node keeps its asker alive (a `Meta` frame every 5 s) until the first token, within an allowance that grows with the prompt, and waits as long for a remote model node's first frame. `ymirctl chat` on a 128 GB Spark had failed with "stalled: no frame for 25000 ms" during Inkling's 62 s on a 17.9k-token prompt.
- The load-time plan's log line gives the whole estimate (KV and buffers, weights and the 10% for the engine's other buffers): 85.5 GiB for Inkling at 479,232 tokens on a 128 GB Spark, which measured 79.4 GiB loaded and 81.0 GiB after a 17.9k-token prompt.

### Changed

- `weirdnet-backends` 0.4 (LoRA adapters). Engine alerts are forwarded by ymird until `weirdnet-alerts` accepts 0.4.

## [0.3.1] - 2026-11-23

### Fixed

- The context plan counts both f32 score matrices llama.cpp keeps for attention with a score bias (Inkling 2 Mini, T5), plus the mask and relative positions, as llama.cpp's own reservation shows (`llama-fit-params`: 66.4 GiB of compute at 701,440 tokens). v0.3.0 counted one and planned Inkling at 701,440 tokens (70.9 GiB) beside a busy gemma4-e4b on a 128 GB Spark; llama-server mapped 108 GiB while setting up and the node ran out of memory. Inkling now gets 437,248 tokens alone on a Spark and 397,312 beside a busy gemma4-e4b. Plain `-fa off` still counts one matrix, now with its mask.
- Inkling 2 Mini's context plan counts both attention score matrices, so it no longer runs a node out of memory.

## [0.3.0] - 2026-11-23

### Fixed

- The context plan no longer under-counts models that llama.cpp can't flash-attend: Inkling 2 Mini (and T5, or any model under `-fa off`) keeps a context x micro-batch x heads f32 score buffer, 48 GiB for Inkling at 1M tokens, which v0.2.0 left out (it planned 1M on a 128 GB Spark from a 53.9 GiB estimate; llama-server used 104.6 GiB). Server slots (4 by default) now widen sliding-window caches, Gemma's shared-KV layers are not counted, and 20% of the free memory is kept free. Inkling 2 Mini now gets 721,920 tokens alone on a Spark.
- The updater installs bundled programs executable: `llama-server`, `rpc-server` and any other native binary or script in a package (ELF, Mach-O, `#!`, or executable in the bundle) get mode 755, not just `ymird` and `ymirctl`.

### Changed

- Contexts follow the models that run beside them: when a model is asked for, ymird sizes its context against the memory actually free (measured, and estimated from the running models), unloading idle models first (no request in flight, none for 30 s) when the requested model would otherwise be cut; a busy model is never unloaded. ymird logs what it unloaded and the context it chose, and the catalog reports that context. Models not loaded are re-sized as what runs changes.

### Added

- Inkling 2 Mini gets the largest context that really fits beside the node's other models.

## [0.2.0] - 2026-11-23

### Changed

- Models run with as much context as they can take: ymird gives each model its full trained context (GGUF header, or `config.json` with RoPE scaling for vLLM) and cuts it only where the KV cache would not fit beside the weights and the node's other models, saying why in the log. Sliding-window layers, looped layers and the KV cache type are counted. An explicit `context` is kept. `ymirctl models pull` no longer writes `context = 32768` (or `--max-model-len 262144` for Inkling on a Spark), and setup leaves llama.cpp contexts to ymird. The catalog advertises the context each server is started with.

### Added

- `ymirctl models context` shows each model's context and why; `--auto ID` or `--old-defaults` lifts contexts that older pulls wrote by default.
- Second public release: models get the largest context that fits.

## [0.1.0] - 2026-11-22

### Added

- First-class Inkling 2 Mini support: `ymirctl models pull thinkingmachines/Inkling-2-Mini` registers a vLLM Hub id (with Inkling reasoning/tool parsers, DSpark, the `vllm/vllm-openai:inkling-2-mini` image, and a 262144 context cap on DGX Spark / GB10); `pull ggml-org/Inkling-2-Mini-GGUF` also fetches `mmproj-Inkling-2-Mini-Q8_0.gguf` (any `mmproj-*.gguf` in the same repo is pulled this way). `ymirctl models search` lists safetensors/vLLM repos on vLLM-capable nodes (`--format vllm` or `--format all`). ymird refuses to launch Inkling on a vLLM older than 0.35.0 unless the node uses that image or a wrapped server. MLX is not supported until mlx-lm#2086 lands in a release; pull says so.
- `[model] vllm = "image:registry/name:tag"` and `[[model.local]] image` run vLLM through docker or podman (host networking, `--entrypoint vllm` so the supervisor's `vllm serve` still works).
- Bundled llama.cpp is pinned at b12628 (Inkling 2 Mini GGUF support, including the NVFP4 loop-scale fix from ggml-org/llama.cpp#32704).
- One `ymird` for the model, inference and app roles, with `ymirctl` setup, status, load, unload and chat.
- Loopback OpenAI bridge: `/v1/models`, `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`.
- llama.cpp and vLLM engines, swap groups, idle unload, and crash restarts with backoff.
- Wrapping a stock OpenAI-compatible server, such as `vllm serve`.
- Stand-in answers, flagged, while a large model loads.
- Health alerts by email, webhook and log, including the default route on Wi-Fi.
- User-level service install (systemd user unit, launchd agent).
- `ymird` runs on Windows, as a logon task (user level) or as the Windows service `NT SERVICE\ymird` (`--system`).
- `ymirctl service start` and `stop`, and `--system` for a systemd system unit or launchd daemon.
- Windows MSI and `YmirSetup` installers that register the Windows service.
- Linux tar.gz, zip, deb and pkg.tar.zst packages, a TAUR recipe and a Nix flake.
- llama.cpp bundled in every release file, used by `ymirctl setup` by default: `ymir` (CPU and Vulkan) and `ymir-cuda` (CUDA 13 with its runtime).
- rpm packages, a release workflow for Linux, macOS and Windows, and a smoke test that runs a real model from an unpacked archive.
- `ymirctl models search`, `pull`, `list` and `remove`: find a model on Hugging Face with a fit verdict for this node, download it (resumable, checksum-verified, split GGUFs, optional token), and print or register its `[[model.local]]` entry.
- `ymirctl batch --jsonl`: data generation through the pool. JSONL rows with their own messages, system prompt, sampling and seed; the teacher model waits to load (no stand-in); answers go to `--out` with `usable`, `cache_hit` and `standin` per row and a manifest with the teacher's license (`--license` required); `--resume` continues an interrupted run; `--sources` records a sources manifest (topic, URLs and licenses) and the source of every row.
- Requests can skip or refresh the answer cache (infer/2 `cache`, `weirdnet-agent` 0.5.1): `batch --jsonl` bypasses it by default (`--cache refresh|use`) and `eval` always does; the bridge takes `"cache": false|"refresh"` or `x-weirdnet-cache: off|refresh`.
- `[[model.local]] revision`: the weights revision goes in the capability record and keys the answer cache, so new weights under the same model id never replay old answers; answers report it in their metadata.
- `ymirctl eval`: score models on a held-out JSONL file with the bench scorers (`expect`) and an optional `--judge` model for rubrics.
- `ymirctl mcp`: an MCP server for Cursor, Claude Desktop and VS Code over stdio or loopback streamable HTTP. Tools for status, nodes, models, chat with images and audio, completions, embeddings, model search and the service; load, unload and pull need `confirm: true`, and `ymir_remove_model` needs `--allow-remove` too. Built on `weirdnet-mcp`.
- `ymirctl models search | pull | list | remove --node <name|peer-id|auto|all>`: the same on the model nodes among your devices over Weirdnet (`/weirdnet-backends/models/1`, owner only). `auto` picks the node that fits best, a pull streams its progress, `pull --serve` serves the model from the node's running `ymird` without a restart (in memory; `node.toml` is not edited remotely), and `remove` stops serving and deletes. `[model] remote_manage = false` turns it off on a node.
- First public 0.1.0 release.
