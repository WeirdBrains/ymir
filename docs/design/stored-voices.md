# Stored cloned voices

Status: **decided, SV1 and SV2 built (2026-12-01), SV3 (replication, `/ymir/voices/1`, `--node`) built (2026-12-02); SV4 built (2026-12-06): a device without voices speaks with one over `/ymir/voices/1`, and infer/2 `Voice::Stored` (W1, weirdnet-agent 0.5.14) and the bridge's `"voice": {"stored": ...}` (W2, weirdnet-openai 0.2.6) resolve on the inference node; SV5 (Bragi's clone-voice screen) built against `/ymir/voices/1` (2026-12-06).** Asked for by
The project lead through the lead maintainer: "store cloned voices in Ymir so a reference clip isn't sent on every call." the project lead approved the design
on 2026-12-01 with the decisions in [Decisions](#decisions-approved-2026-12-01). Read [audio.md](audio.md) first (speech out,
the speech profile, the cloning rules this document changes) and [pool-sharing.md](pool-sharing.md) (guests).

## Summary

- A **stored voice** is a reference clip (WAV; at most 30 s and 30 MiB by default, configurable), an optional transcript, a
  name, and a **consent record** ("this is my own voice"), kept encrypted on the owner's **inference nodes**. It is created
  only by an explicit clone-voice call (`ymirctl voice add`) and never as a side effect of speaking.
- A speak request names it (`ymirctl speak --voice-id NAME`; on the wire `{"stored": "<id or name>"}`) instead of carrying the
  clip. The node loads the clip into memory, checks the consent record, routes to a node whose model clones, and sends the clip
  to the engine exactly as today (in memory, one request). **Model nodes store nothing.**
- **Speak only.** Only text-to-voice refers to a stored voice. Transcribers never do, and nothing is ever cloned implicitly:
  a new voice always needs an explicit `voice add` with consent.
- Owner only: the whole voice API runs on the roster check (the owner's linked devices; locally, the private control
  socket). A guest is refused for every operation and for speaking with a stored voice, whatever its grant says.
- **Consent is `self` only**: the voice is the owner's own. There is no `permission` basis and no speaker name.
- Storage is Ymir's own sealed file store on the node (XChaCha20-Poly1305, a node key in the OS keychain, a random key per
  voice); a node with no keychain holds no voices and never falls back to plaintext. Replication to every inference node is
  the sealed sync type `ymir.voices` (SV3, built).
- The caps (32 voices, 256 MiB, 30 s and 30 MiB per clip, ...) are defaults, and every one is a `[voices]` key in `node.toml`
  with a hard upper bound, so they can grow later.
- Speaking by reference through `ymird` (`ymirctl`, MCP) needs no Weirdnet change and works now on a node that holds the
  store. Speaking by reference from an app-only device (Bragi) needs three small Weirdnet changes (request at the end).

## What changes in the audio design

[audio.md](audio.md) decided "A clip lives in memory for one request" and listed "Voice libraries stored on nodes:
deliberately absent (privacy decision above)". This document reverses that for **one place only**. Everything else in
"Voice cloning: safety and privacy" stays:

| audio.md rule | After this design |
|---|---|
| A clip lives in memory for one request | Unchanged for the engine side: a model node (llama-server, vLLM-Omni) gets the clip per request and keeps nothing. The clip now also *rests*, encrypted, on inference nodes |
| Ymir never uses vLLM-Omni's `POST /v1/audio/voices` or `custom_voice_dir`, no `--allowed-local-media-path`, no `http(s)://` or `file://` reference | Unchanged. Stored voices are Ymir's own store, not the engine's |
| `cache_salt` per request | Unchanged |
| `consent: true` on every clone request | Inline clones keep it. A stored voice carries its consent record (`self`) from creation; the stored record stands in for the per-request flag, and only while it says confirmed |
| Guests: clone off unless the grant has `clone = true` | Stored voices are **never** available to guests, even with `clone = true` |
| Speech out is content: not cached, logged or stored | Text and audio *output* still are not. Only a voice the owner explicitly created is stored |

Inline cloning (`Voice::Clone` with a clip, `ymirctl speak --ref-audio`) keeps working unchanged and stores nothing.

## Decisions (approved 2026-12-01)

The project lead's answers to the open questions of the first draft, and what each became:

1. **Encryption: the OS keychain's node key plus a random key per voice.** A node whose keychain is unavailable holds no
   voices and never writes plaintext. Replication between nodes is sealed under the roster's key (SV3).
2. **Replicate to every inference node** (SV3). Model nodes and app-only devices never hold a clip.
3. **Guests: never, for any operation.** No per-grant switch.
4. **Consent basis: `self` only.** The `permission` basis and the speaker name are removed from the design, the API, `ymirctl`
   and the tests. A request with another basis is refused (`voice-needs-consent`).
5. **Caps are defaults, and configurable.** 32 voices, 256 MiB in all, 30 s and 30 MiB a clip, 2000 characters of
   transcript, 90 days of audit log are the defaults; each is a `[voices]` key with a hard upper bound (see
   [Configuration](#configuration)). The project lead may expand them later: raising a key is a config change, no code.
6. **Transcribe: nothing.** Dropped from the design: no transcriber refers to a stored voice; only speak (text to voice) does;
   new voices need an explicit clone entry (`voice add`); nothing is cloned implicitly. If "transcribe where relevant" was meant
   as speaker identification or diarization, that needs a clarified, separate design.
7. **WAV only on the wire.** Clients (`ymirctl`, Bragi) convert other formats with `weirdnet-media`/ffmpeg before they upload,
   so no node runs ffmpeg on an uploaded clip. `ymirctl voice add` does this itself (it needs `ffmpeg` only when the clip is
   not already a 16-bit PCM WAV).
8. **No download of a clip.** The API never returns audio. The owner keeps the original file; to preview a voice they speak
   with it. (The first draft's recommendation; it was not contradicted, and it is built that way.)
9. **Names:** 1 to 64 characters of letters, digits, spaces and `_ . -`, unique ignoring case, and not shaped like a voice id.
   Descriptions up to 200 characters. These two are fixed.

### Deviations from the first draft, found while building SV1

- **A file store, not SQLCipher.** The first draft put voices in an encrypted `weirdnet-storage` database. Ymir has no keyring
  or storage integration of its own yet, and SQLCipher would have pulled a vendored OpenSSL and a large dependency tree into
  `ymird`. SV1 uses one sealed file pair per voice and a sealed audit log instead (below), with the node key held through the
  `keyring-core` crate (Keychain, Credential Manager, Secret Service). The sealed-file format is also what SV3 replicates.
- **Delete is "overwrite and unlink", not key destruction.** The first draft said deleting a voice destroys its key so old
  copies become unreadable. That does not hold: the per-voice key is wrapped by the node key in the same file, and the node key
  stays. A delete overwrites the clip and record with zeros, flushes and unlinks them. The per-voice key still pays for itself:
  it binds each file to its voice id (a file moved onto another voice does not open) and gives SV3 something to ship to a
  replica without handing over the node key. Copies of the folder taken before a delete (a backup, an old sync page) stay
  readable by anyone holding the node key, as with any encrypted store; `voice rm` is not a way to recall a backup.
- **Checked against a real keychain (2026-12-02, dev-box, GNOME Keyring over the Secret Service).** The ignored test
  `crates/ymir-core/tests/real_keyring.rs` (run by hand, `YMIR_KEYCHAIN_CHECK=live`) uses a throwaway keychain entry and a
  temporary folder: key creation and read-back, seal and unseal of a synthetic clip, a restarted store reading it, a
  keychain without the key refusing (and making no new key), and delete overwriting the clip and record with zeros before the
  unlink. With the session bus pointed at nothing (`YMIR_KEYCHAIN_CHECK=none`) the node's own provider reports the store
  `unavailable`, `voice add` fails with `voice-store-unavailable`, and no file is written. The throwaway entries are deleted.
- **The `ymirctl status` voices line is not built.** Reading the keychain on every `status` would prompt on desktops; `voice
  list` reports the store's state (`ready` or `unavailable` with the reason) instead.

### Configuration

`[voices]` in `node.toml`. Every key is optional; a value outside its bounds stops `ymird` and `ymirctl` from loading the
config with a message naming the key. A change applies to voices added afterwards (a voice already stored stays).

| Key | Default | Hard bounds | Meaning |
|---|---|---|---|
| `store` | `"auto"` | `auto`, `off` | `auto`: held when the node has the inference role and the OS keychain gives it a key. `off`: this node holds none |
| `max_voices` | 32 | 1 to 256 | Voices on this node |
| `max_total_mib` | 256 | 1 to 4096 | All clips together; at least `max_reference_mib` |
| `max_reference_seconds` | 30 | 1 to 300 | One clip's length |
| `max_reference_mib` | 30 | 1 to 30 | One clip's size; 30 MiB is infer/2's own `MAX_REFERENCE_BYTES`, above which no node takes a clip |
| `max_ref_text_chars` | 2000 | 1 to 20000 | A transcript |
| `audit_days` | 90 | 1 to 3650 | How long the audit log keeps rows |

```toml
[voices]
max_voices = 64
max_reference_seconds = 120
```

A model's own limits still apply when it is used: a clip longer than a model's `max_reference_seconds` is kept and refused for
that model (`voice-clip-too-long-for-model`).

## Data model

On a node a voice is one sealed file pair (`voice_<id>.meta`, a JSON record, and `voice_<id>.clip`, the WAV; see
[Storage](#storage-and-encryption-at-rest)). In SV3 the same pair replicates as the sealed sync type `ymir.voices`, record ids
`voice/<id>/meta` and `voice/<id>/clip`, last-writer-wins by hybrid logical clock, like conversations. The JSON below is the
record as stored today.

```jsonc
// voice/<id>/meta  (JSON, sealed)
{
  "v": 1,
  "id": "voice_7k3q9d2m4x8w5n6p",      // "voice_" + 16 chars of base32, random (80 bits)
  "name": "Dad",                         // 1-64 chars, unique ignoring case within the pool
  "description": "reading, living room", // optional, 0-200 chars
  "created_at": 1764620000000,           // Unix ms
  "created_by": {"device": "My phone"},   // the node that added it (SV3 adds peer and user)
  "updated_at": 1764620000000,
  "audio": {"format": "wav", "duration_ms": 18400, "bytes": 882044, "sample_rate": 24000, "channels": 1},
  "ref_text": "optional transcript of the clip",     // 0-2000 chars; content, never logged
  "consent": {
    "confirmed": true,
    "basis": "self",                      // the only basis: the voice is the owner's own
    "statement_version": 1,               // the wording the client showed (served by the list call)
    "at": 1764620000000,
    "withdrawn_at": null                  // set by PATCH; the voice is then "disabled"
  },
  "use_count": 0, "last_used_at": null,   // rewritten on each use
}
// The record sits inside the sealed file with the voice's own key; the file also holds that key, wrapped by the node key.
// deleted (SV1): the clip and record files are overwritten with zeros and unlinked; the audit log keeps id, name and when.
// deleted (SV3): the record id is overwritten with {"v":1,"id":"voice_...","deleted_at":...} and syncs as a tombstone.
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

**Location.** On a node with the inference role (and `[voices] store = "auto"`), in `<home>/state/voices/` (mode 0700, every
file 0600), inside the 0700 `state/`:

| File | Holds |
|---|---|
| `voice_<id>.meta` | `YVM1`, the voice's random 256-bit key sealed under the node key, then the record JSON (name, description, transcript, consent, counters) sealed under the voice's key |
| `voice_<id>.clip` | `YVC1`, then the WAV sealed under the voice's key |
| `audit.log` | One hex line per row, each a JSON audit row sealed under a key derived from the node key |
| `keycheck` | A sealed constant that tells a wrong node key from a damaged voice |

Sealing is XChaCha20-Poly1305 with a random 192-bit nonce per seal. The associated data names the purpose and the voice id, so
a file moved onto another voice, or a record swapped for another's, fails to open. Writes go to a temporary file and rename.
Nothing readable is on disk: no `RIFF` marker, no name, no transcript, no consent text (a test reads every byte of the folder).

**The node key.** One random 256-bit key per node, held in the OS keychain (service `ymir`, entry `voices-node-key`) through
`keyring-core` and its native stores (macOS Keychain, Windows Credential Manager, Secret Service on Linux). It is created when
the first voice is added and asked for only when a voice command or a stored-voice speech runs: a node that never touches a
voice never talks to the keychain, so a headless box with no Secret Service starts as it always did.

**No key, no store.** If the keychain cannot give the node a key, the node holds no voices: `voice add` is refused
(`voice-store-unavailable`, with the keychain's reason) and **nothing is written**, `voice list` reports `store.state =
"unavailable"` with the reason, and speaking by reference fails with the same code. It never falls back to plaintext. A
keychain that lost its key while voices exist is refused too (no new key is made over existing voices), and so is a key that
does not open them (`keycheck`). Options the first draft weighed and rejected: a passphrase (ymird could not start headless),
a key file in `state/` (same disk, same attacker; encryption in name only), a pool voice key (new key-distribution machinery).

**Delete.** `voice rm` overwrites the clip and the record with zeros, flushes, and unlinks them. The audit log keeps that it
happened (id, name, when), never the clip or transcript. In SV3 a delete also writes a tombstone that syncs; a node offline
until later keeps serving the voice until it syncs, as a guest grant revocation lags until a node learns it, and the owner
can end it at once by deleting on that node or taking the node out of the pool.

**What a full device could read** (SV3). Any of the owner's devices holding the roster seed holds the `SyncKey` and could
unseal a pulled page. The grants decide who pulls; they are not a second cryptographic boundary. That is the owner's own
devices, the same trust as conversations. Replication grants (`--service inference`; not `--service model`, not app-only
devices) are the SV3 design as before: pages sealed under the roster's `SyncKey`, pulled on every sync pass (`[network]
sync_secs`, default 30).

## Consent model

- **Creating** needs `consent.confirmed = true`, `consent.basis = "self"` and the `statement_version` of the current wording.
  The client must show the statement that the list call serves as `consent_statement` (`version`, `text`: "I confirm this is
  my own voice, and I will not use a clone of it to deceive anyone.") and send back the `version` it showed. Ymir stores
  the basis, the version and when; it does not try to verify the claim (it cannot). Any other basis, an unconfirmed flag or
  another version is refused with `voice-needs-consent` and nothing is stored.
- **Each use** re-reads the record. `state = disabled` (consent withdrawn) is refused with `voice-consent-withdrawn`. The
  per-request `consent: true` of an inline clone is replaced by the stored record: ymird builds the request to the model node
  with `consent: true` only when the record is confirmed and not withdrawn.
- **Withdrawing** is `ymirctl voice disable`: the voice stays but is refused until re-confirmed with `voice enable
  --consent-self` (a fresh confirmation of the current statement). **Delete** is the permanent form.
- The audit log keeps, after a delete, the id, name, who and when; never the clip or transcript.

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

**Status:** the wire protocol and HTTP below are SV3/SV4 and not built. What SV2 built is the same operations on `ymird`'s private
control socket (`ControlRequest::Voice` and `VoiceAdd`, answered in `ControlResponse.voices`) with the same field names, error
codes and rules; the JSON here is the shape the wire protocol will carry.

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
  "consent": { "confirmed": true, "basis": "self", "statement_version": 1 }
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
    "created_by": { "device": "My phone" },
    "audio": { "format": "wav", "duration_ms": 18400, "bytes": 882044, "sample_rate": 24000, "channels": 1 },
    "has_ref_text": true,
    "consent": { "confirmed": true, "basis": "self", "statement_version": 1, "at": 1764620000000, "withdrawn_at": null },
    "usable_with": ["qwen3-tts-1.7b-base", "qwen3-tts-0.6b-base", "voxcpm2"],
    "use_count": 0,
    "last_used_at": null,
    "replicas": { "held": 1, "inference_nodes": 2 }
  }
}
```

The call returns when the voice is stored on the node that took it (and visible to it); `replicas.held` rises as the other
inference nodes sync. Errors: `400 voice-bad-name` (empty, over 64 chars, characters outside letters, digits, spaces and
`_ . -`, or shaped like a voice id), `400 voice-bad-audio` (not a WAV Ymir can read: 16-bit PCM, 1 or 2 channels, 8 to 48 kHz), `400 voice-too-long`
(over `limits.max_reference_seconds`), `413 voice-too-large` (over `max_reference_bytes`; the request cap is the
bridge's), `400 voice-needs-consent` (`confirmed` not true, `basis` not `self`, or `statement_version` not the current one),
`400 voice-bad-text` (a transcript over `limits.max_ref_text_chars`), `409 voice-name-taken`, `409 voice-limit` (count or total bytes),
`403 voice-owner-only`, `503 voice-store-unavailable`.

### List

`GET /v1/voices/stored`

```json
{
  "voices": [ { "id": "voice_7k3q9d2m4x8w5n6p", "name": "Dad", "clone": true, "stored": true, "state": "ready",
                "audio": { "format": "wav", "duration_ms": 18400, "bytes": 882044, "sample_rate": 24000, "channels": 1 },
                "has_ref_text": true, "consent": { "confirmed": true, "basis": "self",
                "statement_version": 1, "at": 1764620000000, "withdrawn_at": null },
                "usable_with": ["voxcpm2"], "created_at": 1764620000000, "updated_at": 1764620000000,
                "use_count": 3, "last_used_at": 1764700000000, "replicas": { "held": 2, "inference_nodes": 2 } } ],
  "limits": { "max_voices": 32, "max_total_bytes": 268435456, "max_reference_seconds": 30,
              "max_reference_bytes": 31457280, "max_ref_text_chars": 2000 },   // the node's [voices] settings
  "consent_statement": { "version": 1, "text": "I confirm this is my own voice, and I will not use a clone of it to deceive anyone." },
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
  `{"withdrawn": true}` to disable, or a full `{"confirmed": true, "basis": "self", "statement_version": ...}`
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
- **ymirctl / MCP (no Weirdnet change needed):** `ymirctl speak "..." --voice-id NAME|ID` (also `ymirctl say
  --voice-stored NAME`); MCP `ymir_speak` takes `stored_voice`. ymird on a node that holds the store builds the inline clone
  itself (`SpeakJob` gains a `stored` field of Ymir's own), so this works before W1.
- **A device that holds no voices (SV4, built 2026-12-06, no Weirdnet change):** `ymirctl speak --voice-id NAME [--node
  NODE]` on an app-only device, and Bragi, send `/ymir/voices/1` `Op::Speak { request, stored }` (Ymir 0.29.0) to an
  inference node that holds the voice (`--node`, else the owner's devices the voices sync with, in turn: one that holds no
  store, has not received the voice, is older or unreachable is passed over; an unknown, disabled or unfitting voice is a
  final answer). The node resolves the voice from its own store into the inline clone in memory, speaks through its own
  inference role (its pool in process) and sends back the speech only (`Reply::Spoken`, with `voice: {id, name}`). The
  roster check admits the owner's devices only, so a guest never gets this far. All three ways in (control socket, this,
  and later infer/2) go through one function, `ymir_core::voices::speak::speak`, over Ymir's own `StoredVoice {
  reference }`, which W1's `Voice::Stored` and W2's `{"stored"}` map onto. Errors add `guest-voice` (an `Asker::Guest`, for
  the W1 path) and `voice-conflict` (a stored voice and a voice of its own in one request).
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
needs: list, create (record or pick a WAV; Bragi converts other formats first; show `consent_statement`; confirm it is the user's own voice), rename/edit, disable/enable, delete with confirmation, and a "preview" button that calls `/v1/audio/speech`
with `{"stored": id}`.

### ymirctl

`ymirctl voices [MODEL]` stays as it is (the speakers' profiles). Stored voices get their own group, `ymirctl voice` (built in
SV2; it talks to the running `ymird`'s private control socket, so it acts on this node's store):

```
ymirctl voice add NAME --audio FILE [--text T | --text-file F] [--desc D] --consent-self
ymirctl voice list [--json]                    # the voices, the caps in force and the store's state; no transcripts
ymirctl voice show ID|NAME [--json]            # includes the transcript
ymirctl voice edit ID|NAME [--name N] [--desc D] [--text T | --text-file F | --clear-text]
ymirctl voice disable ID|NAME
ymirctl voice enable ID|NAME --consent-self
ymirctl voice rm ID|NAME [--yes]               # asks for the name first unless --yes; with no terminal it refuses; permanent
ymirctl voice audit [ID|NAME] [--since 7d] [--json]
ymirctl speak "text" --voice-id ID|NAME        # (alias --stored) instead of --ref-audio, --voice or --design
```

`add` prints the consent statement and requires `--consent-self`; there is no interactive "yes" to hit by accident and no
other basis. A clip that is not a 16-bit PCM WAV is converted with ffmpeg through `weirdnet-media`'s hardened runner (24 kHz
mono; it needs `ffmpeg` on the machine running ymirctl); the node refuses clips over its caps. `speak --voice-id` first looks
the voice up, so an older `ymird` (which would ignore the unknown field and speak in the model's default voice) is refused with
"update it", and a disabled voice is refused with its reason; the speech then names the voice by id. Naming a model that cannot
use the voice fails with `model-cannot-clone`, `voice-needs-text` or `voice-clip-too-long-for-model` (the voice is kept).
`--node PEER` (running any of these against a named inference node) came with SV3; `speak --node` (with `--voice-id`) with
SV4, and without it a device that holds no voices finds a node that does.

MCP (built in SV2, `ymir_` prefix like every Ymir tool): `ymir_voices_stored` (read-only; never a transcript), `ymir_voice_add`,
`ymir_voice_edit` and `ymir_voice_rm` (mutating: hidden under `--read-only`, each behind `confirm: true`; `ymir_voice_add` also
needs `consent: true`, to be passed only after the user confirmed the voice is their own, and reads its clip only from a file
under the allowed roots or as base64, never a URL); `ymir_speak` takes `stored_voice`. No MCP tool returns audio of a stored
voice or its transcript; `ymir_speak` returns the speech it made, as before. Disable and enable stay CLI-only.

## Logging and audit

- **Never logged, anywhere (ymird, ymirctl, MCP, engines' command lines):** clip bytes, base64 of them, `ref_text`, the
  description, synthesized text or audio. The clip goes to the engine only as the request body; no temp file (the existing
  in-memory handling). Engine logs are the engine's own: Ymir never starts an engine with a flag that logs request bodies.
- **Logged:** nothing about a voice in SV1/SV2 beyond the control socket's own debug lines (which carry no request content). SV3
  logs at info: operation, voice id (not the name), caller peer id, result code, byte count, duration.
- **Audit log:** `audit.log` in the store (sealed, above; SV3 replicates it as sealed records `voice/_audit/<hlc>`): `create`,
  `edit`, `disable`, `enable`, `delete`, and `use` (one row per speak request: voice id, the model and node it ran on, input
  character count, time; a long text spoken in pieces is one row per piece). Create and delete rows keep the voice's name, and
  no row holds text, a transcript or audio. `ymirctl voice audit` reads it; rows older than `[voices] audit_days` (90) are dropped
  on write. `last_used_at` and `use_count` in the record are rewritten on each use.
- A log-capture test asserts the first rule on every path (below).

## Placement and sync across nodes

- **Who holds them:** every node with the inference role and a database key (`store = "auto"`). A pool with three inference
  nodes has three copies; `store = "off"` on a laptop keeps a copy off it. At least one holder must exist or create fails
  with `voice-store-unavailable`.
- **Who serves:** whichever inference node receives the speak request resolves the voice from its own replica, picks the
  model node by the existing placement (`Catalog::route_speak` with needs built from the clip: duration, bytes, transcript
  present), and sends the clip with the request. A voice has no affinity to a model node; model nodes and M6 placement or
  fencing see only an ordinary inline clone.
- **Writes:** on the node the client reached (SV1/SV2: the node whose control socket is used, and the only holder); replication follows on the sync pass (about 30 s). A request landing on a node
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

### SV3 as built

How a voice travels. Two sealed records of the sync type `ymir.voices`, sealed by Weirdnet under the owner's keys (the epoch
key, or the type-scoped key on a cert-only node), so a node whose grant lacks the type holds no key for them:

- `meta.<voice id>`: JSON, the voice's `Meta` without the use counters, or a tombstone `{deleted: true}`, with the time written.
- `clip.<voice id>`: the WAV, written once (a clip never changes) and chunked (a record is at most 34 MiB; the clip cap is 30).
  A deleted voice's clip record is overwritten with one byte.

`Replicator::reconcile` runs on a local change (the store's `on_change` hook) and every `[network] sync_secs`, and is idempotent:
a voice held here and not in the records is published (clip first); a record newer than the voice here is applied (the voice's
`updated_at` decides; the newest wins); a record older is published over; a tombstone deletes (a delete always wins); a record
for a voice never held here is stored with `VoiceStore::apply`, which checks what `add` checks (consent basis `self` and
confirmed, name, description and transcript limits, WAV, this node's own caps) and refuses anything else with
`voice-sync-refused`. A refused or incomplete voice is listed as `pending` in `voice list` (name, id, why) and a request that
names it gets `voice-not-synced` instead of `voice-not-found`; a refusal is looked at again every ten minutes. A voice this
node held and no longer has is published as a tombstone: the set of ids ever held is kept in `replica.json` in the store
folder (ids only), so a node that was offline during a delete drops the voice when it returns, and a node that joins late
never stores a deleted one.

Decisions and deviations:

- **Each node seals under its own node key.** A received voice is re-sealed with a fresh per-voice key under the receiving node's
  key, not a copy of the sender's files; the sender's keychain key never leaves it. Two nodes' folders do not open with each
  other's keys.
- **Not replicated:** use counts and last-used times (each node counts its own), and the audit log (the draft replicated it as
  `voice/_audit/<hlc>`; each node's log stays on it, with `sync-add`, `sync-edit` and `sync-delete` rows, caller `peer`, for what
  arrived). `created_by.device` travels, so a voice says which node added it.
- **Name clash:** a received voice whose name another voice here holds is stored as `Name-xxxx` (the end of its id) and the
  new name is not published back.
- **Only inference nodes.** `store = "auto"` holds voices on an inference-role node with a keychain key; the type is in the
  grant of `--service inference` and not of `--service model`. App-only devices and model nodes hold none (tested). A node
  whose grant lacks the type (a cert-only inference node linked before 0.28.0) reports `replication: off` with the reason and
  changes nothing: link it again (`ymirctl pool link --cert-only` there, `pool add CODE --service inference` on a seed
  holder) to give it the grant. A node that holds the seed and the inference role replicates too (and, as before, could read
  anything the roster key opens). Guests never: `ymir.voices` is a roster type, and `/ymir/voices/1` uses `roster_auth`.
- **`/ymir/voices/1` is the control socket's calls over the network**, for `ymirctl voice --node NAME` (a device name from the
  roster, or a peer id) and so an app-only device can add a voice to, list, show, edit, disable, enable, delete and read the
  audit log of an inference node's store. A stored clip never comes out of it (replication carries clips between inference
  nodes; a `show` returns the transcript only), and an add carries the clip in. CBOR, 32 MiB frames. The draft's
  node-to-node fetch of a missing voice is not a protocol: the voice arrives by sync, and until then `voice-not-synced` lets the
  client's failover try another inference node.
- **`replicas`** is `sync.replicas`: the devices this node syncs voices with (inference nodes with the grant, and devices that
  hold the seed), not a count of nodes that answered the protocol; "stored on 2 of 3 nodes" is not built.
- **A delete is a tombstone, then pruned (W4, weirdnet-sync 0.8.7).** The local files are overwritten and unlinked as before and
  the record is replaced by a tombstone and a one-byte clip. After the next sync pass each holder prunes its op log
  (`membership::prune`): the old clip entry and the chunks only it used become stubs, and the segment files holding them are
  rewritten, so the sealed clip leaves `state/pool/oplog/`. The tombstone itself goes once it is 90 days old and every other
  device that holds voices has published (`applied/<peer>` in `ymir.pool`) that it applied it. A device that has not pruned yet,
  or an older Ymir, still holds the old clip until it does, and a backup taken before is not recalled; `voice rm` says so.
- **Cost.** A clip is in the op log of every holder (and of any device that carries the type along), written once to an
  append-only segment (0.28.3; before, `log.json` was rewritten whole on each save, about 3.6 times the clip as JSON), and a chunked record is read whole into memory when it is applied or published (at most 34 MiB at a time, one
  at a time). With the defaults (32 voices, 256 MiB of clips) the log can reach a few hundred MiB; lower `max_total_mib` on a small
  node, or set `sync = false` there.
- **`[voices] sync`** (default true) turns replication off on one node: it neither publishes nor takes records and does not serve
  the sync type. `store = "off"` already keeps a laptop's copy off it.

## Migration from the no-cache design

Nothing to migrate: no clip has ever been stored. The change is additive: inline `Voice::Clone` and `--ref-audio` behave
exactly as before; `speak` with no stored voice never touches the store; a node with `[voices] store = "off"` or no database
key behaves like today's nodes. The sync type and the protocol are new, so older nodes ignore them. On release:
[audio.md](audio.md)'s "Voice libraries stored on nodes: deliberately absent" and the clip-in-memory rule get a pointer to this
document; DESIGN.md gains the voices section.

## Milestones

Each is built and tested on mocks and in-process transports only. Nothing runs against a real engine or on a Ymir node
(the project lead, 2026-12-01: don't test on our machines); live checks are for a machine the project lead names.

1. **SV1: store and rules (`ymir-core::voices`). Built 2026-12-01.** Types, name/consent/cap validation, the WAV probe, the
   encrypted store with per-voice keys, secure delete, the audit log, the `[voices]` config with its hard bounds. No network.
   Deviations from the first draft are listed under Decisions (file store, delete semantics, no status line).
2. **SV2: control socket, `ymirctl voice`, MCP, and speak by reference through ymird. Built 2026-12-01.**
   `ControlRequest::Voice` and `VoiceAdd`; `SpeakJob.stored` resolved by ymird into an inline clone; `ymirctl speak --voice-id`;
   MCP tools. Works on a node that holds the store; no Weirdnet change. The e2e with the mock engine (vLLM-Omni flavor) shows
   the stored clip and transcript reaching the engine as the `data:` reference an inline clone sends (compared by hash),
   and the refusals. The llama-server flavor's `speaker_ref_b64` path is covered by the existing inline-clone tests: the mock
   llama-server cannot be given a cloning profile without a real projector header (the catalog derives it from one).
3. **SV3: replication and `/ymir/voices/1`. Built 2026-12-02.** The sealed `ymir.voices` sync type (two records per voice, see
   [SV3 as built](#sv3-as-built)), `ServiceRole::Inference` grants that list it, the reconcile loop, `voice-not-synced`,
   `[voices] sync`, the roster-only `/ymir/voices/1` (the control socket's `VoiceCall` and add, over CBOR), `ymirctl voice
   --node`, and `sync` (replication state, pending voices) in `voice list`. Tests: replication between stores with in-memory
   records (new, edit, consent, delete, offline return, late joiner, caps, name clash, a refused record, a clip still on its
   way), the protocol over an in-memory dialer (CBOR round trip, a refused caller changes nothing, wrong clip length, an older
   node named), and `ymir-testkit/tests/voices_pool.rs`: two cert-only inference nodes, a cert-only model node and the app
   node over Weirdnet on 127.0.0.1 (each store with its own in-memory key) replicate add, edit, disable, enable and delete, the
   app node adds to `inf1` and `inf2` with `--node`, and the model node and app node hold no record of the type. A guest or
   stranger is refused by the same `roster_auth` the other roster-only protocols use (covered with the in-memory dialer's
   refusing authorizer here, and by `guests.rs` for `RosterAuth`).
4. **SV4: speak by reference on the wire.** Ymir side built 2026-12-06 (above, "A device that holds no voices"):
   `voices::speak` (`StoredVoice`, `Asker`, `apply`, `speak`), `/ymir/voices/1` `Op::Speak`/`Reply::Spoken`,
   `SpeakJob.node`, `SpeechReply.voice`, `ymirctl speak --node`/`say`/`--voice-stored`. Tests: `voices::tests::
   speak_by_reference` (owner by name and id, guest refused before the store is read, unknown/disabled/no store/conflict,
   a named model that cannot use it, no plaintext written), `voices_speak_wire.rs` (over the in-memory dialer: the speech
   only comes back, the mock speaker gets the stored clip and transcript as an inline clone, refusals, a refused caller, a
   node that does not speak, an older node), and `voices_pool.rs` (separate ymirds over Weirdnet on 127.0.0.1: the app node,
   which holds no voices, speaks with one through `inf1`/`inf2` and the model node's mock vLLM-Omni cloner, by name and with
   `say --voice-stored --node inf2`; the cloner gets the stored clip's hash; not-found and disabled come back in the store's
   words). **W1/W2 adopted (2026-12-06; weirdnet-agent 0.5.14, weirdnet-openai 0.2.6, weirdnet-backends =0.4.16):**
   `InferenceHost::open_speak` (`with_voices`, from `remote::serve` and `host::local_pool_with_voices`) refuses a guest's
   `Voice::Stored` (`guest-voice`, before any model is picked), looks the voice up in this node's store and routes on the
   stored clip's own needs (transcript, bytes, length), not a guess; the speaker resolves it in memory through
   `voices::speak::apply` into the inline clone just before the model node is asked (so no engine ever sees
   `Voice::Stored`; weirdnet-backends 0.4.16 refuses one that slips through rather than speak in the default voice), and
   notes the use in the audit log. `StoredVoice::of`/`voice` map Ymir's type onto Weirdnet's. A stored voice per script
   speaker is refused for now (`voice-conflict`). Tests: the wire form and the empty reference
   (`voices::tests::speak_by_reference`), the bridge's `/v1/audio/speech` with `{"stored"}` by name and id, with no model
   named, and its 400s (empty, with `ref_audio`, unknown, disabled; `voices_e2e.rs`), a guest's `Voice::Stored` →
   `guest-voice` (`pool_sharing.rs`). Not done: `Done`'s meta `voice` (Weirdnet has no field for it yet), the bridge's
   `/v1/audio/voices` listing stored voices.
5. **SV5: Bragi.** The clone-voice screen is built (2026-12-06, in `WeirdBrains/bragi`): `bragi_core::stored_voices`
   (a temporary client for `/ymir/voices/1`, like Bragi's other Ymir protocol clients) for list, add (record or pick a WAV,
   transcript, name, the node's consent statement, own voice only), rename, edit, disable/enable, delete with confirmation
   and preview (`Op::Speak`); the demo node serves a stand-in. Not built yet: the `GET /v1/voices` additions and
   `/v1/voices/stored` HTTP in `bragi serve`, and `voices` MCP tools in bragi-mcp.
6. **SV6: hardening and docs.** Partly: the log-capture test (every SV1/SV2 path) and key-loss behavior are in. Left: a
   backup/restore note (the store is not usable from a backup without the keychain key), the operator page, the compatibility
   rows, the DESIGN.md/audio.md pointers (done with SV2), and a real-model run (VoxCPM2 and Qwen3-TTS Base cloning from a
   stored voice) only on a machine the project lead names.

## Tests

- **Units (SV1, `voices::tests`):** names (length, characters, case-insensitive uniqueness, id-shaped names refused); consent
  state machine (create needs `self`, a fresh confirmation to re-enable, `permission` and an unconfirmed flag refused, delete
  keeps the audit row); caps (seconds, bytes, voice count, total bytes, transcript length) with configured values; the
  `[voices]` bounds and unknown keys (`permission`, `speaker_name`) refused; the WAV probe (not a WAV, 3 channels, 4 kHz and
  96 kHz, 8-bit, under half a second); audit retention; a file moved onto another voice does not open.
- **Encryption (SV1):** every byte of the folder holds no `RIFF`, name, description, transcript or consent text, files are 0600
  and the folder 0700; a different key does not open the voices and a lost key makes no new one; a node with no key reports
  `unavailable` and refuses `add` without writing a file; debug output carries no clip, transcript or key. Keys come from an
  in-memory provider: no test touches an OS keyring.
- **Control, CLI, MCP (SV2, `voices_cli.rs`):** `ymirctl voice add/list/show/edit/disable/enable/rm/audit` against an
  in-process control socket; `rm` without `--yes` and no terminal refuses; `add` without `--consent-self` refuses and
  `--consent-permission` does not exist; `--read-only` MCP hides `ymir_voice_add`, `ymir_voice_edit` and `ymir_voice_rm`, and
  each needs `confirm` (add also `consent`); no MCP result carries audio or a stored transcript; a log capture at TRACE over
  every flow holds no clip, transcript or description; a node with no store, or no key, says why.
- **Speak e2e (SV2, `voices_cli.rs` over the mock pool, `voices_e2e.rs` over a real ymird with the mock engine):** a stored
  voice reaches the speaker as the inline clone an inline request builds (same bytes, transcript, `consent: true`), by name and
  by id, once per piece of a long text; routing sees the clone; a voice and a voice of its own in one request are refused;
  withdrawn → `voice-consent-withdrawn`, deleted → `voice-not-found`, a model without clone → `model-cannot-clone`,
  transcript required and absent → `voice-needs-text`, clip longer than the profile's reference limit →
  `voice-clip-too-long-for-model`; the mock engine records hashes of the reference and transcript it got and they match the
  stored ones; `store = "off"` leaves inline cloning unchanged and makes no key and no folder; the caps in `node.toml` apply.
- **Pool (SV3, SV4): built (above), including `pool_sharing.rs`'s guest speaking with `Voice::Stored` → `guest-voice`; still open:** a guest dialing `/ymir/voices/1` is refused and a guest speaking with
  `{"stored"}` gets `guest-voice` with a `clone = true` grant; the owner's devices succeed. Two inference nodes plus an
  app node: create on one, list on the other within a sync pass, delete on one refuses on the other after the pass, a node with
  `store = "off"` is skipped, a node that has not synced answers `voice-not-synced` and the client's second attempt succeeds,
  an old node (type unconfigured) is skipped and counted out of `replicas.inference_nodes`; concurrent same-name creates merge
  with the `(2)` rename.
- **Never in CI or on a node:** real-engine runs, live GPU. Mock speakers only.

## Weirdnet requests (for the Weirdnet Lead Developer)

All additive and `#[non_exhaustive]`; nothing here blocks SV1 to SV3 (W1 and W2 are SV4).

- **W1, `weirdnet-agent`:** `infer::v2::Voice::Stored { reference: String }` (an id or a name; no audio), accepted by
  `SpeakRequest::check` (no consent flag on it), mapped by `SpeakRequest::needs()` to a clone need with unknown reference
  duration and bytes (the host resolves them), and a peer that does not know the variant treats it as `Unsupported`. `Meta`
  gains `voice: Option<{id, name}>`. Ymir resolves it in `InferHost::open_speak`; no new host trait is required.
- **W2, `weirdnet-openai`:** in `/v1/audio/speech`, `voice` may be an object `{"stored": "<id or name>"}` mapped to
  `Voice::Stored` (a string stays a preset name; unknown objects are a 400). Optional, later: a host trait for
  `GET|POST|DELETE /v1/audio/voices` so the bridge can serve the HTTP in this document under that path.
- **W3, `weirdnet-sync` (confirmed by SV3, 2026-12-02):** a sealed type configured per node (`Limits { record_max: 34 MiB, .. }`,
  accepted by `Limits::check` with the default 48 KiB chunks) holds a chunked clip; `voices_pool.rs` replicates a 3.8 MB clip
  between cert-only inference nodes over Weirdnet on 127.0.0.1. A full 30 MiB clip was not sent in a test.
- **W4, `weirdnet-sync` (new, not blocking):** a way to drop superseded entries of a record (and the chunks of an overwritten
  chunked value) from the op log, so a deleted voice's clip does not stay in every holder's `state/pool/log.json`; and saving
  the op log incrementally, so a sync pass does not rewrite every stored clip. **Done:** weirdnet-sync 0.8.7 stubs
  (`prune_superseded`, `prune_tombstones`), adopted with Ymir's CBOR segments (`ymir_core::oplog_store`).

## Still open

- Naming: `ymirctl voice` and Bragi's `/v1/voices/stored` for the HTTP; the OpenAI-shaped `/v1/audio/voices` on the bridge later
  (not answered; built as proposed).
- Whether a pool wants a second, non-owner basis someday, or a per-grant list of stored voices for guests (both decided
  against for now: `self` only, guests never).
