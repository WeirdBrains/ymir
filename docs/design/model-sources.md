# Model sources

Status: in Ymir since 2026-12-14 (unreleased). Code: `crates/ymir-core/src/model_source.rs` and
`model_source/external.rs`, `crates/ymirctl/src/models/source.rs`; tests in the module and in
`crates/ymir-testkit/tests/model_source.rs` (with `ymir-mock-source`).

A model source serves models named `scheme:publisher/name@version`. Ymir doesn't know any scheme
itself: a source registered for a scheme resolves the name to a list of files and a provenance
record that the source has verified, and fetches the files. Ymir checks what arrives, places it in
the model store and keeps the provenance with it.

With no source registered nothing changes: Hub repos, catalog ids and local files go the way they
always have, and `node.toml` files without `[[model.source]]` load and save byte for byte as before.

## Types

The shapes follow the model-source trait planned for `weirdnet-model`, so moving to it is a rename.

```rust
pub struct ModelRef { pub scheme: String, pub publisher: String, pub name: String, pub version: String }
pub struct ModelFile { pub path: String, pub size: u64, pub sha256: Option<[u8; 32]>, pub content_root: Option<[u8; 32]> }
pub struct Provenance { pub publisher: String, pub manifest_id: String, pub version: String, pub attestation: Vec<u8> }
pub struct ResolvedModel { pub reference: ModelRef, pub files: Vec<ModelFile>, pub provenance: Provenance }

#[async_trait]
pub trait ModelSource: Send + Sync {
    fn scheme(&self) -> &str;
    async fn resolve(&self, r: &ModelRef) -> Result<ResolvedModel>;
    async fn fetch(&self, m: &ResolvedModel, dest: &Path, progress: &(dyn Fn(u64, u64) + Send + Sync)) -> Result<()>;
}
```

`Registry` holds one source per scheme. `Registry::route(spec)` answers `None` unless `spec`
starts with a registered scheme, so nothing else is ever routed to a source. A registered scheme
followed by a malformed reference is an error rather than a fall-through.

Reference rules: the scheme is a lower-case letter, then up to 31 lower-case letters, digits,
`+`, `-` or `.`; publisher, name and version are 1 to 256 characters with no whitespace, control
characters, `/`, `@` or `\`. `hf`, `http`, `https`, `file`, `local`, `weirdnet` and `weirdnet-ymir`
are reserved. A version of `latest` lets the source pick; the answer carries the real one.

## Configuration

```toml
[[model.source]]
scheme = "example"                  # required
command = "/usr/local/bin/example"  # required: a path, or a name on PATH
args = ["model-source"]             # optional
enabled = true                      # optional (default true)
timeout_secs = 60                   # handshake and resolve (default 60)
fetch_idle_secs = 600               # longest gap between fetch lines (default 600)

[model.source.env]                  # optional, plain values (no secrets)
EXAMPLE_DATA_DIR = "/srv/example"
```

The program runs as the user `ymirctl` runs as. Only the operator adds one, in `node.toml`;
nothing over the network can.

## Protocol (JSON lines on stdio, version 1)

Each operation (resolve, fetch) starts the program once. Ymir writes one request per line on its
stdin; the program answers with lines on stdout carrying the request's `id`. Each answer line has
exactly one of `ok`, `progress` or `error`. stderr is free text; Ymir keeps the last 20 lines for
error messages. Lines are at most 32 MiB.

```text
-> {"id":0,"op":"hello","protocol":1,"scheme":"example"}
<- {"id":0,"ok":{"protocol":1,"schemes":["example"]}}

-> {"id":1,"op":"resolve","reference":{"scheme":"example","publisher":"alice","name":"tiny","version":"3"},"text":"example:alice/tiny@3"}
<- {"id":1,"ok":{"reference":{"scheme":"example","publisher":"alice","name":"tiny","version":"3"},
                 "files":[{"path":"tiny-Q8_0.gguf","size":4096,"sha256":"<64 hex>","content_root":"<64 hex>"}],
                 "provenance":{"publisher":"alice","manifest_id":"...","version":"3","attestation":"<base64>"}}}

-> {"id":1,"op":"fetch","resolved":{...the resolve answer...},"dest":"/abs/path/to/empty/dir"}
<- {"id":1,"progress":{"done":1024,"total":4096}}
<- {"id":1,"ok":{}}

<- {"id":1,"error":{"code":"not_found","message":"no such model"}}
```

- `hello` comes first in every run. A program that answers another protocol number, or doesn't
  list the configured scheme, is refused.
- `resolve` must verify the provenance before answering. `sha256` and `content_root` are lower-case
  hex and optional; `attestation` is base64 and opaque to Ymir (16 MiB at most).
- `fetch` writes every file at `dest/<path>` (paths are `/`-separated), sending progress lines as it
  goes, then `ok`.
- Error codes: `not_found`, `denied`, `invalid`, `unavailable`, `unsupported`, `internal` (any
  other code is shown as it is).
- After the answer Ymir closes stdin; the program should exit. It is stopped after 5 s otherwise,
  and at once when a line takes longer than the timeout.

## What Ymir checks

1. The answer is for the reference asked for: same scheme and name, same version unless `latest`
   was asked for, and the provenance is for that version and names a publisher.
2. 1 to 4096 files, distinct, each a plain relative name Ymir would take from an upload
   (`weirdnet_model::artifact::check_name`: no `..`, no hidden parts, no pickles or code).
3. Room: the files plus 256 MiB must fit, as for a Hub pull.
4. After the fetch, into a staging directory beside the models directory: each file is there, a
   regular file (not a symlink), of the size the source said. Files without a `sha256` are hashed
   by Ymir.
5. `ModelStore::import_files` reads the headers and checks every file's size and SHA-256 again
   before it moves anything into place, and writes `provenance.json`. Adapters and projectors are
   refused (sources place models only). The staging directory is always removed.

The same reference with the same files under the same id again is "already here" (resolved, not
fetched). A different model under a taken id is refused; `--id` picks another.

## Provenance in the catalog

`provenance.json` gets `"origin": "source"` and a `source` record:

```json
{
  "origin": "source",
  "source": {
    "scheme": "example",
    "reference": "example:alice/tiny@3",
    "requested": "example:alice/tiny@3",
    "publisher": "alice",
    "manifest_id": "...",
    "version": "3",
    "attestation": "<base64>",
    "attestation_sha256": "<hex>",
    "content_roots": {"tiny-Q8_0.gguf": "<hex>"},
    "fetched_ms": 1765700000000
  }
}
```

`ymirctl models pull` prints the source line after placing a model, and `ymirctl models list` shows
`from <reference>` beside every model that came from a source (safetensors and MLX directories from
a source are listed under "From model sources").

## Commands

- `ymirctl models pull scheme:publisher/name@version [--id ID] [--role ROLE] [--context N]
  [--register] [--dry-run] [--dir DIR]`: resolve, fetch, check and place, then print (or append)
  the `[[model.local]]` entry (llama.cpp for GGUF, vLLM for safetensors, MLX for MLX).
  `--dry-run` resolves and lists the files without fetching.
- Hub-only flags (`--quant`, `--file`, `--accept-license`, `--adapter-for`, `--serve`, `--load`,
  `--force`) and `--node` are refused for a source reference before the program runs: a source pull
  happens on the machine that has the source.
