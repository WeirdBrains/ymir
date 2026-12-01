# Stored cloned voices

Status: design, 2026-12-01. Not built. Asked for by Michael through llm fu: "store cloned voices in Ymir so a reference clip
isn't sent on every call." Read [audio.md](audio.md) first (speech out, the speech profile, the cloning rules this document
changes) and [pool-sharing.md](pool-sharing.md) (guests).

## Summary

- A **stored voice** is a reference clip (WAV, at most 30 s and 30 MiB), an optional transcript, a name, and a **consent
  record**, kept encrypted on the owner's **inference nodes**. It is created only by an explicit clone-voice call and never as
  a side effect of speaking.
- A speak request names it (`{"stored": "<id or name>"}`) instead of carrying the clip. The inference node that takes the
  request loads the clip into memory, checks the consent flag, routes to a node whose model clones, and sends the clip to
  the engine exactly as today (in memory, one request). **Model nodes store nothing.**
- Owner only: the whole voice API runs on the roster check (the owner's linked devices). A guest is refused for every
  operation and for speaking with a stored voice, whatever its grant says.
- Storage reuses what holds conversations: the encrypted `weirdnet-storage` database on the inference node, replicated
  between inference nodes as a sealed `weirdnet-sync` type, `ymir.voices`. No new key to look after (recommended below; the
  alternatives are in the decisions).
- Needs three small Weirdnet changes before speaking by reference works end to end for Bragi (request at the end);
  `ymirctl` and MCP can use it earlier, through ymird.

## What changes in the audio design

[audio.md](audio.md) decided "A clip lives in memory for one request" and listed "Voice libraries stored on nodes:
deliberately absent (privacy decision above)". This document reverses that for **one place only**. Everything else in
"Voice cloning: safety and privacy" stays:

| audio.md rule | After this design |
|---|---|
| A clip lives in memory for one request | Unchanged for the engine side: a model node (llama-server, vLLM-Omni) gets the clip per request and keeps nothing. The clip now also *rests*, encrypted, on inference nodes |
| Ymir never uses vLLM-Omni's `POST /v1/audio/voices` or `custom_voice_dir`, no `--allowed-local-media-path`, no `http(s)://` or `file://` reference | Unchanged. Stored voices are Ymir's own store, not the engine's |
| `cache_salt` per request | Unchanged |
| `consent: true` on every clone request | Inline clones keep it. A stored voice carries its consent record from creation; the stored record stands in for the per-request flag, and only while it says confirmed |
| Guests: clone off unless the grant has `clone = true` | Stored voices are **never** available to guests, even with `clone = true` |
| Speech out is content: not cached, logged or stored | Text and audio *output* still are not. Only a voice the owner explicitly created is stored |

Inline cloning (`Voice::Clone` with a clip, `ymirctl speak --ref-audio`) keeps working unchanged and stores nothing.

## Decisions to confirm (recommendations)

1. **Where it rests:** on inference nodes only, replicated between them (sealed sync type `ymir.voices`). Model nodes and
   app-only devices never hold a clip. Recommended; alternative: one "home" node (simpler, one copy, but a single point of
   loss).
2. **Encryption:** SQLCipher database with the node's key from the OS keyring (`weirdnet-keys`, as for `ymir.context`),
   plus per-voice encryption of the clip with a random key kept in the record, so that a delete (tombstone) destroys the
   clip's key as well as its row. Replication under the roster's `SyncKey`. Details and the other options below.
3. **Consent:** explicit, per voice, stored with who/when/basis, revocable (a withdrawn voice is refused until re-confirmed).
4. **Guests:** never. No per-grant switch.
5. **WAV only on the wire.** Clients (ymirctl, Bragi) convert other formats with `weirdnet-media`/ffmpeg before they upload,
   so no node runs ffmpeg on an uploaded clip.
6. **Caps:** 30 s and 30 MiB per clip (as today), at most 32 voices and 256 MiB in all per pool, names of at most 64
   characters, transcripts of at most 2000.
7. **No download of a clip.** The API never returns audio. The owner keeps the original file; to preview a voice they
   speak with it.
8. **Transcribe:** no voice reference. No target transcriber uses one (speaker diarization is not in the audio design).
   *Question for llm fu/Michael: what did "and transcribe where relevant" mean? If it is speaker identification, that is a
   separate design.*

## Data model

A voice is one sealed record pair in the `ymir.voices` sync type, record ids `voice/<id>/meta` (a JSON register) and
`voice/<id>/clip` (one chunked sealed value). Both are last-writer-wins by hybrid logical clock, like conversations.

```jsonc
// voice/<id>/meta  (JSON, sealed)
{
  "v": 1,
  "id": "voice_7k3q9d2m4x8w5n6p",      // "voice_" + 16 chars of base32, random (80 bits)
  "name": "Dad",                         // 1-64 chars, unique ignoring case within the pool
  "description": "reading, living room", // optional, 0-200 chars
  "created_at": 1764620000000,           // Unix ms
  "created_by": {"peer": "12D3...", "device": "Michael's iPhone", "user": "08e2b657..."},
  "updated_at": 1764620000000,
  "audio": {"format": "wav", "duration_ms": 18400, "bytes": 882044, "sample_rate": 24000, "channels": 1},
  "ref_text": "optional transcript of the clip",     // 0-2000 chars; content, never logged
  "consent": {
    "confirmed": true,
    "basis": "self",                      // "self" | "permission"
    "speaker_name": null,                 // required when basis = "permission"
    "statement_version": 1,               // the wording the client showed (served by the list call)
    "at": 1764620000000,
    "by_peer": "12D3...",
    "withdrawn_at": null                  // set by PATCH; the voice is then "disabled"
  },
  "use_count": 0, "last_used_at": null,   // updated at most once a minute (not per request, to limit writes)
  "key_wrapped": "base64"                 // the clip's random 256-bit key, wrapped by the node database (see Encryption)
}
// deleted: the same record id overwritten with {"v":1,"id":"voice_...","deleted_at":1764630000000}; ref_text, key_wrapped
// and the clip value are dropped. Records are never removed, so the deletion syncs (as unshare does for guest grants).
```

Derived, never stored: `state` (`ready`, or `disabled` when consent is withdrawn), `usable_with` (speech models in the
pool's catalog that clone and whose profile admits this clip: duration, bytes, transcript present when the model requires
one), and `replicas`.

**Names and ids.** Calls take an id or a name; an id that matches wins. Names are unique ignoring case. Two inference
nodes that create the same name at once both succeed locally; when the records meet, the later HLC is renamed `name (2)`
and flagged `renamed: true` in the next list, so the owner sees it and nothing is dropped.

**What is not kept:** no hash of the clip (it would let anyone with the metadata test a guess), no thumbnail or embedding, no
copy of any synthesized audio.

## Storage and encryption at rest

**Location.** On a node with the inference role, in `<home>/state/voices.db` (an encrypted `weirdnet-storage` database, mode
0600, inside the 0700 `state/`), the same facility that holds `ymir.context` replicas. Replication is the sealed sync type
`ymir.voices`: pages sealed under the roster's `SyncKey`, pulled on every sync pass (`[network] sync_secs`, default 30), only
by devices granted the type. `--service inference` grants it (with `ymir.pool` and `ymir.context`); `--service model` and
app-only devices (Bragi) do not configure it, so they never pull a clip. Eviction never applies to it (a voice is at most 30
MiB, and all of them at most 256 MiB).

`[voices]` in `node.toml` (new): `store = "auto" | "off"` (auto: held when the node has the inference role and a database
key), `max_voices = 32`, `max_total_bytes = 268435456`, `audit_days = 90`.

**Options for the key (recommend A with per-voice keys):**

| | How | For | Against |
|---|---|---|---|
| **A. Node key from the OS keyring** (recommended) | The database key `weirdnet-keys` already keeps for the node; each voice's clip is also sealed with its own random key stored in the meta record | No new key to manage or lose beyond what contexts already need; headless-safe where the keyring works; per-voice keys make delete destroy the key, so copies in backups and old sync pages are unreadable | A node whose keyring is wiped loses its replica (it rebuilds from another inference node; if none has it, the voice is gone and is re-added) |
| B. A separate pool "voice key", wrapped to each inference node | One more key, rotated on its own | The sync grant could not read clips without it, so even a full device that did not get the key cannot | New key distribution and rotation machinery in `weirdnet-sync`/`weirdnet-keys`; not worth it for audio the owner's own devices may already read |
| C. A passphrase typed at start | Key derived from it | Nothing at rest without the owner present | ymird cannot start headless (alien-blue, m1/m2, starbase run unattended); rejected |
| D. A key file in `state/` | 0600 file next to the database | Works with no keyring | Same disk, same attacker: encryption in name only. Allowed only as an explicit `[voices] key_file = true`, never the silent fallback |

**No key, no store.** If `weirdnet-keys` cannot give the node a key, the node holds no voices: `store` is off for it,
create is refused there (`voice-store-unavailable`), list reports `store.state = "unavailable"` with the reason, and speaking
by reference goes to a node that holds them. It never falls back to plaintext. `ymirctl status` shows "voices: unavailable
(no database key)".

**Delete.** A delete writes the tombstone (the clip's value dropped, `key_wrapped` and `ref_text` removed), and the node runs
`PRAGMA secure_delete` and truncates the freed pages for that database (the same setting is applied to the whole file). Nodes
learn the tombstone on their next sync and do the same. A node that is offline until later keeps serving the voice until it
syncs, as a guest grant revocation lags until a node learns it; the owner can end it at once by deleting on that node
(`ymirctl --node`) or taking the node out of the pool.

**What a full device could read.** Any of the owner's devices holding the roster seed holds the `SyncKey` and could unseal a
pulled page. The grants decide who pulls; they are not a second cryptographic boundary. That is the owner's own devices, the
same trust as conversations, and the reason B is not recommended.

## Consent model

- **Creating** needs `consent.confirmed = true` and a `basis`: `"self"` (this is my voice) or `"permission"` (the speaker
  agreed; `speaker_name` required). The client must show the statement that the list call serves as `consent_statement`
  (`version`, `text`) and send back the `version` it showed. Ymir stores who confirmed (device and user), when, the basis and
  the version; it does not try to verify the claim (it cannot).
- **Each use** re-reads the record. `state = disabled` (consent withdrawn) is refused with `voice-consent-withdrawn`. The
  per-request `consent: true` of an inline clone is replaced by the stored record: ymird builds the request to the model node
  with `consent: true` only when the record is confirmed and not withdrawn.
- **Withdrawing** is `PATCH {"consent": {"withdrawn": true}}`: the voice stays but is refused until re-confirmed with a
  fresh `{"consent": {"confirmed": true, "basis": ..., "statement_version": ...}}`. **Delete** is the permanent form.
- The consent record is kept with the voice and in the audit log after a delete (the audit row keeps id, name, basis,
  speaker name, who and when; never the clip or transcript).

## Access control

| Caller | Create/list/get/patch/delete | Speak with a stored voice |
|---|---|---|
| Owner's linked device (roster certificate), including ymirctl through ymird | yes | yes |
| Guest (any grant, `clone = true` or not) | no: the protocol never admits guests | no: `guest-voice` (checked before `guest-clone`) |
| Cert-only model node | no | n/a (it receives a normal inline clone from the inference node) |

Enforcement points: (1) `/ymir/voices/1` is served with `roster_auth`, which already refuses guests (as for uploads and
training); (2) `InferenceHost::open_speak` checks `identify(caller)` and refuses a guest that names a stored voice
(`guest-voice`); (3) the control socket is the local 0700 `state/` socket, as for every other control request; (4) the
stored reference is resolved on the inference node after admission, never on the client.

## API

Three surfaces, one set of documents. **Wire:** Weirdnet protocol `/ymir/voices/1` between the owner's devices (CBOR carrying
the JSON below), which Bragi and ymird use. **Control:** `ControlRequest::Voice*` on the ymird socket, for ymirctl and MCP.
**HTTP:** Ymir's own HTTP face is the OpenAI bridge in `weirdnet-openai`, which has no voice routes yet (request W2), so the
HTTP below is what `bragi serve` serves (it forwards to the protocol), and what the bridge would serve under
`/v1/audio/voices` once W2 lands. Bragi builds against the HTTP shape now.

Errors are JSON `{"error": {"code": "voice-name-taken", "message": "..."}}` with the HTTP status shown.

### Create

`POST /v1/voices/stored`, `Content-Type: application/json`

```json
{
  "name": "Dad",
  "description": "reading, living room",
  "audio": "<base64 of a WAV>",
  "format": "wav",
  "ref_text": "The transcript, if you have it.",
  "consent": { "confirmed": true, "basis": "permission", "speaker_name": "Dad", "statement_version": 1 }
}
```

(`multipart/form-data` with the same fields and `audio` as a file part is accepted too, for clips near the cap.) Response
`201`:

```json
{
  "voice": {
    "id": "voice_7k3q9d2m4x8w5n6p",
    "name": "Dad",
    "description": "reading, living room",
    "clone": true,
    "stored": true,
    "state": "ready",
    "created_at": 1764620000000,
    "updated_at": 1764620000000,
    "created_by": { "device": "Michael's iPhone" },
    "audio": { "format": "wav", "duration_ms": 18400, "bytes": 882044, "sample_rate": 24000, "channels": 1 },
    "has_ref_text": true,
    "consent": { "confirmed": true, "basis": "permission", "speaker_name": "Dad", "statement_version": 1, "at": 1764620000000, "withdrawn_at": null },
    "usable_with": ["qwen3-tts-1.7b-base", "qwen3-tts-0.6b-base", "voxcpm2"],
    "use_count": 0,
    "last_used_at": null,
    "replicas": { "held": 1, "inference_nodes": 2 }
  }
}
```

The call returns when the voice is stored on the node that took it (and visible to it); `replicas.held` rises as the other
inference nodes sync. Errors: `400 voice-bad-name` (empty, over 64 chars, or characters outside letters, digits, spaces and
`_ . -`), `400 voice-bad-audio` (not a WAV Ymir can read: 16-bit PCM, 1 or 2 channels, 8 to 48 kHz), `400 voice-too-long`
(over the cap in `limits.max_reference_seconds`), `413 voice-too-large` (over `max_reference_bytes`; the request cap is the
bridge's), `400 voice-needs-consent` (`confirmed` not true, or `basis` missing, or `speaker_name` missing for
`permission`, or `statement_version` not the current one), `409 voice-name-taken`, `409 voice-limit` (count or total bytes),
`403 voice-owner-only`, `503 voice-store-unavailable`.

### List

`GET /v1/voices/stored`

```json
{
  "voices": [ { "id": "voice_7k3q9d2m4x8w5n6p", "name": "Dad", "clone": true, "stored": true, "state": "ready",
                "audio": { "format": "wav", "duration_ms": 18400, "bytes": 882044, "sample_rate": 24000, "channels": 1 },
                "has_ref_text": true, "consent": { "confirmed": true, "basis": "permission", "speaker_name": "Dad",
                "statement_version": 1, "at": 1764620000000, "withdrawn_at": null },
                "usable_with": ["voxcpm2"], "created_at": 1764620000000, "updated_at": 1764620000000,
                "use_count": 3, "last_used_at": 1764700000000, "replicas": { "held": 2, "inference_nodes": 2 } } ],
  "limits": { "max_voices": 32, "max_total_bytes": 268435456, "max_reference_seconds": 30,
              "max_reference_bytes": 31457280, "name_max": 64, "description_max": 200, "ref_text_max_chars": 2000 },
  "consent_statement": { "version": 1, "text": "I confirm this is my own voice, or that the speaker has given me permission to clone it, and I will not use it to deceive anyone." },
  "store": { "state": "ready", "reason": null }
}
```

The list has no `ref_text` and no description beyond what is shown; it never has audio. `store.state` is `unavailable` with a
`reason` (`no-database-key`, `store-off`) when the node that answered holds no voices; the call then tries another inference
node first, and only reports unavailable when none holds them. The statement text is Ymir's wording to show; a client may
translate it but must send back its `version`.

### Get, edit, delete

- `GET /v1/voices/stored/{id-or-name}`: the voice as in create, plus `ref_text`. `404 voice-not-found`.
- `PATCH /v1/voices/stored/{id}`: any of `name`, `description`, `ref_text` (`null` clears it), `consent`:
  `{"withdrawn": true}` to disable, or a full `{"confirmed": true, "basis": ..., "speaker_name": ..., "statement_version": ...}`
  to re-enable. The audio cannot be replaced; create a new voice. Returns the voice. Errors as for create, plus
  `404 voice-not-found`.
- `DELETE /v1/voices/stored/{id}` returns `200 {"deleted": "voice_7k3q9d2m4x8w5n6p", "at": 1764630000000}`; a second delete
  returns `200` with `"already": true` (so a retried delete is safe). Unknown ids are `404 voice-not-found`.

### Speaking with a stored voice

- **HTTP (Bragi, later the bridge):** `POST /v1/audio/speech` with `"voice": {"stored": "voice_7k3q9d2m4x8w5n6p"}` (an id or a
  name). A string `voice` is still a preset name; `weirdnet.ref_audio` still means an inline clone. `model` may be left out:
  the pool picks the best clone-capable speaker the clip fits.
- **infer/2 (needs W1):** `Voice::Stored { reference: String }` (id or name), resolved by the inference node in
  `open_speak` after admission into a `Voice::Clone` for the model node, with the stored `ref_text` as `text` and
  `consent: true` from the record. `Done`'s meta gains `voice: {"id": ..., "name": ...}`.
- **ymirctl / MCP (no Weirdnet change needed):** `ymirctl speak "..." --voice-id NAME|ID`; MCP `ymir_speak` takes
  `stored_voice`. ymird on a node that holds the store builds the inline clone itself (`SpeakJob` gains a `stored` field of
  Ymir's own), so this works before W1.
- **Errors on speak:** `404 voice-not-found`; `403 voice-consent-withdrawn`; `403 guest-voice`; `400 model-cannot-clone`
  (a named model whose profile has no clone; the message names the model); `400 voice-needs-text` (the model requires a
  transcript, `CloneMode::AudioTextRequired` as Drama 3, and the voice has none); `400 voice-clip-too-long-for-model` (the
  profile's `max_reference_seconds` is below the clip's; the voice is kept, the message names the limit and the models it does
  fit); `503 voice-not-synced` with `Retry-After: 5` (this node has not received the voice yet; the next inference node is tried
  first). A transcript the model does not use (VoxCPM2) is not an error: `Done`'s meta `ignored: ["reference_text"]`, as today.

### What Bragi's `/v1/voices` returns

`GET /v1/voices` keeps its shape (the speech models and their voices, plus `lines` and `prefs`) and gains stored voices:

```json
{
  "voices": [
    { "model": "kokoro-82m", "presets": ["af_heart", "am_michael"], "clone": false, "stored_voices": [] },
    { "model": "voxcpm2", "presets": [], "clone": true,
      "stored_voices": [ { "id": "voice_7k3q9d2m4x8w5n6p", "name": "Dad", "clone": true, "stored": true, "state": "ready",
                           "has_ref_text": true, "audio": { "duration_ms": 18400 } } ] },
    { "model": "qwen3-tts-1.7b-base", "presets": [], "clone": true, "stored_voices": [ { "id": "voice_7k3q9d2m4x8w5n6p", "name": "Dad", "clone": true, "stored": true, "state": "ready" } ] }
  ],
  "stored_voices": [ { "id": "voice_7k3q9d2m4x8w5n6p", "name": "Dad", "clone": true, "stored": true, "state": "ready", "usable_with": ["voxcpm2", "qwen3-tts-1.7b-base"] } ],
  "stored": { "state": "ready", "limits": { "max_voices": 32, "max_reference_seconds": 30 }, "consent_statement": { "version": 1, "text": "..." } },
  "lines": ["..."], "prefs": { }
}
```

Each model that clones lists the stored voices it can use under `stored_voices` (others have `[]`), every entry carrying
`"clone": true` as the marker, so a picker shows a preset and a cloned voice differently. A `state: "disabled"` voice is listed
(greyed, with a way to re-enable) but is not selectable. The flat `stored_voices` is for the clone-voice screen. The screen
needs: list, create (record or pick a WAV; Bragi converts other formats first; show `consent_statement`; ask for basis and a
speaker name), rename/edit, disable/enable, delete with confirmation, and a "preview" button that calls `/v1/audio/speech`
with `{"stored": id}`.

### ymirctl

`ymirctl voices [MODEL]` stays as it is (the speakers' profiles). Stored voices get their own group, `ymirctl voice`:

```
ymirctl voice add NAME --audio FILE [--text T | --text-file F] [--desc D] (--consent-self | --consent-permission "SPEAKER")
ymirctl voice list [--json]
ymirctl voice show ID|NAME [--json]            # includes the transcript
ymirctl voice edit ID|NAME [--name N] [--desc D] [--text T | --clear-text]
ymirctl voice disable ID|NAME
ymirctl voice enable ID|NAME (--consent-self | --consent-permission "SPEAKER")
ymirctl voice rm ID|NAME [--yes]               # asks first unless --yes; permanent
ymirctl voice audit [ID|NAME] [--since 7d] [--json]
ymirctl speak "text" --voice-id ID|NAME        # (alias --stored) instead of --ref-audio
```

`add` converts a non-WAV file with ffmpeg through `weirdnet-media`'s hardened runner (it needs `ffmpeg` on the machine
running ymirctl) and refuses clips over the cap before sending. It prints the consent statement and requires one of the two
consent flags; there is no interactive "yes" to hit by accident. `--node PEER` runs any of these against a named inference
node. MCP: `voices_stored` (read-only, no transcript), `voice_add` and `voice_rm` (mutating: refused under `--read-only`, behind
the `confirm` gate, `voice_add` also needs `consent`), `voice_edit`; `ymir_speak` takes `stored_voice`. No MCP tool returns
audio or a transcript of a stored voice.

## Logging and audit

- **Never logged, anywhere (ymird, ymirctl, MCP, engines' command lines):** clip bytes, base64 of them, `ref_text`, the
  description, synthesized text or audio. The clip goes to the engine only as the request body; no temp file (the existing
  in-memory handling). Engine logs are the engine's own: Ymir never starts an engine with a flag that logs request bodies.
- **Logged (info):** operation, voice id (not the name), caller peer id, result code, byte count, duration.
- **Audit log:** an append-only table `voice_audit` in the same encrypted database, replicated as sealed records
  `voice/_audit/<hlc>`: `create`, `edit`, `disable`, `enable`, `delete`, and `use` (one row per speak request: voice id,
  calling device, the model and node it ran on, input character count, time). Rows keep id, name, basis and speaker name for
  create/delete, and no text or audio. `ymirctl voice audit` reads it; rows older than `[voices] audit_days` (90) are dropped
  by a node on write. `last_used_at` and `use_count` in the meta record update at most once a minute.
- A log-capture test asserts the first rule on every path (below).

## Placement and sync across nodes

- **Who holds them:** every node with the inference role and a database key (`store = "auto"`). A pool with three inference
  nodes has three copies; `store = "off"` on a laptop keeps a copy off it. At least one holder must exist or create fails
  with `voice-store-unavailable`.
- **Who serves:** whichever inference node receives the speak request resolves the voice from its own replica, picks the
  model node by the existing placement (`Catalog::route_speak` with needs built from the clip: duration, bytes, transcript
  present), and sends the clip with the request. A voice has no affinity to a model node; model nodes and M6 placement or
  fencing see only an ordinary inline clone.
- **Writes:** on the node the client reached; replication follows on the sync pass (about 30 s). A request landing on a node
  that has not received the voice answers `voice-not-synced` (retryable), and the client's pool failover tries another inference
  node first.
- **Deletes and withdrawals** are records like any other: a tombstone or `withdrawn_at` syncs, and each node re-reads the
  record on every use, so a connected node refuses within one sync pass.
- **Mixed versions:** a node without this feature does not know the `ymir.voices` type (it is not configured there, so never
  pulled) and does not serve `/ymir/voices/1`. A client that dials the protocol and gets "unsupported" shows "update Ymir on
  this node". `replicas.inference_nodes` counts only nodes that answered the protocol, so the screen can say "stored on 2 of
  3 nodes". Voices are usable as soon as one capable inference node holds them.
- **Model node cache (not done):** the inference node still sends the clip to the model node on each synthesis. A cache on
  the model node would keep audio on a machine that is otherwise data-free (it holds no keys) and is rejected for now.

## Migration from the no-cache design

Nothing to migrate: no clip has ever been stored. The change is additive: inline `Voice::Clone` and `--ref-audio` behave
exactly as before; `speak` with no stored voice never touches the store; a node with `[voices] store = "off"` or no database
key behaves like today's nodes. The sync type and the protocol are new, so older nodes ignore them. On release:
[audio.md](audio.md)'s "Voice libraries stored on nodes: deliberately absent" and the clip-in-memory rule get a pointer to this
document; DESIGN.md gains the voices section.

## Milestones

Each is built and tested on mocks and in-process transports only. Nothing runs against a real engine or on a Ymir node
(Michael, 2026-12-01: don't test on our machines); live checks are for a machine Michael names.

1. **SV1: store and rules (`ymir-core::voices`).** Types, name/consent/cap validation, WAV probe in Rust, the encrypted
   store with per-voice keys, tombstones with secure delete, the audit table, `[voices]` config, the `ymirctl status` line.
   No network. *Done when:* units and the encryption tests below pass.
2. **SV2: control socket, `ymirctl voice`, MCP, and speak by reference through ymird.** `ControlRequest::Voice*`;
   `SpeakJob.stored` resolved by ymird into an inline clone; `ymirctl speak --voice-id`; MCP tools. Works on a node that holds
   the store; no Weirdnet change. *Done when:* the e2e with the mock engine shows the clip reaching the mock llama-server and
   vLLM-Omni as `speaker_ref_b64` / a `data:` URL, and the refusals below.
3. **SV3: `/ymir/voices/1` and replication.** The roster-only protocol (create, list, get, patch, delete, plus an
   inference-node-to-inference-node fetch of a missing voice), the sealed `ymir.voices` type, `--service` grants,
   `replicas`, `voice-not-synced`. *Done when:* two in-process inference nodes and an app node replicate, delete and refuse a
   guest.
4. **SV4: speak by reference on the wire.** Needs W1 (and W2 for the bridge): `Voice::Stored` resolved in `open_speak`,
   `guest-voice`, `Done` meta, routing from clip needs. *Done when:* an app-only client speaks with a stored voice through an
   inference node and a mock model node, a guest is refused, and the model node never sees `Voice::Stored`.
5. **SV5: Bragi.** The clone-voice screen, `GET /v1/voices` additions, the `/v1/voices/stored` HTTP in `bragi serve`,
   `voices` MCP tools in bragi-mcp. Bragi's own tests; a Bragi owner writes it against this document.
6. **SV6: hardening and docs.** Log-capture test on every path, key-loss behavior, backup/restore note (the store is not in
   `state/` backups unless the key is), audit retention, the DESIGN.md and audio.md edits, an operator page, the
   compatibility rows. A real-model run (VoxCPM2 and Qwen3-TTS Base cloning from a stored voice) only on a machine Michael
   names.

## Tests

- **Units (SV1):** names (length, characters, case-insensitive uniqueness, the `(2)` rename on merge); consent state machine
  (create, withdraw, re-enable needs a fresh statement version, delete keeps the audit row); caps (30 s, 30 MiB, 32 voices,
  256 MiB, transcript length); the WAV probe on hostile input (truncated header, wrong `data` size, 24-bit, 8 channels,
  `RIFF` lying about length); tombstone and HLC merge (create/delete/create-again with the same name; concurrent same-name
  creates); `usable_with` against catalog profiles (needs text, max reference seconds).
- **Encryption (SV1):** the raw `voices.db` bytes contain no `RIFF`/`WAVE` marker, no transcript and no name; a wrong key does
  not open it; after delete a unique byte pattern from the clip is absent from the file and its `-wal`; a second database
  holding the same voice under another key cannot unseal the first's clip; a node with no key reports `store.unavailable` and
  refuses create without writing a file.
- **Control, CLI, MCP (SV2):** `ymirctl voice add/list/show/edit/disable/enable/rm/audit` against an in-process ymird; `rm`
  without `--yes` and no terminal refuses; `add` without a consent flag refuses; `--read-only` MCP refuses `voice_add` and
  `voice_rm`; no MCP result carries audio or a stored transcript; the socket is 0700.
- **Speak e2e (SV2, SV4):** `speak_e2e.rs` additions with the mock engine: a stored voice on both flavors (the engine sees the
  same bytes as an inline clone and `ref_text` as `speaker_ref_text`/`ref_text`), `cache_salt` still per request, withdrawn →
  `voice-consent-withdrawn`, deleted → `voice-not-found`, a model without clone → `model-cannot-clone`, transcript required and
  absent → `voice-needs-text`, clip longer than the profile's reference limit → `voice-clip-too-long-for-model`, name and id
  both resolve, id wins over a name that equals another voice's id; no clip, transcript or description in the log capture;
  inline cloning unchanged (a regression test with the stored feature off).
- **Pool (SV3, SV4):** `pool_sharing.rs`: a guest dialing `/ymir/voices/1` is refused and a guest speaking with `{"stored"}` gets
  `guest-voice`, also with a `clone = true` grant; the owner's devices succeed. Two inference nodes plus an app node: create on
  one, list on the other within a sync pass, delete on one refuses on the other after the pass, a node with `store = "off"` is
  skipped, a node that has not synced answers `voice-not-synced` and the client's second attempt succeeds, an old node (type
  unconfigured) is skipped and counted out of `replicas.inference_nodes`.
- **Never in CI or on a node:** real-engine runs, live GPU. Mock speakers only.

## Weirdnet requests (for the Weirdnet Lead Developer)

All additive and `#[non_exhaustive]`; nothing here blocks SV1 to SV3.

- **W1, `weirdnet-agent`:** `infer::v2::Voice::Stored { reference: String }` (an id or a name; no audio), accepted by
  `SpeakRequest::check` (no consent flag on it), mapped by `SpeakRequest::needs()` to a clone need with unknown reference
  duration and bytes (the host resolves them), and a peer that does not know the variant treats it as `Unsupported`. `Meta`
  gains `voice: Option<{id, name}>`. Ymir resolves it in `InferHost::open_speak`; no new host trait is required.
- **W2, `weirdnet-openai`:** in `/v1/audio/speech`, `voice` may be an object `{"stored": "<id or name>"}` mapped to
  `Voice::Stored` (a string stays a preset name; unknown objects are a 400). Optional, later: a host trait for
  `GET|POST|DELETE /v1/audio/voices` so the bridge can serve the HTTP in this document under that path.
- **W3, `weirdnet-sync`/`weirdnet-storage` (confirm only):** a sealed type configured per node can hold a chunked value of
  up to 32 MiB, and `secure_delete` can be set on the storage database. If either is not so, say which, and the clip size cap
  or the delete rule moves.

## Open questions for Michael

1. Keyring-held key with per-voice keys (A, recommended) or something stronger (B) or a key file on headless nodes (D)?
2. Replicate to every inference node (recommended), or one home node?
3. Guests never (recommended), or an owner-set per-grant list of stored voice ids later?
4. Is the `permission` basis (someone else's voice, with their name recorded) allowed, or only `self`?
5. The caps: 32 voices, 256 MiB, 30 s, 30 MiB.
6. No way to download a clip back (recommended)?
7. What "and transcribe where relevant" should mean (the design has nothing for it).
8. Naming: `ymirctl voice` and Bragi's `/v1/voices/stored` for the HTTP; the OpenAI-shaped `/v1/audio/voices` on the bridge later.
