//! Stored cloned voices (docs/design/stored-voices.md, milestones SV1 to SV4): a reference clip, an optional
//! transcript, a name and the owner's consent, kept encrypted on this node so a speech request can name the
//! voice instead of carrying the clip.
//!
//! - [`store::VoiceStore`] is the encrypted store (one sealed file pair per voice under `state/voices/`, a sealed
//!   audit log), with the node key from a [`keys::KeyProvider`] (the OS keychain; none, no voices).
//! - [`VoiceSection`] is `[voices]` in `node.toml`: whether this node holds voices, and the caps, all
//!   configurable up to hard bounds.
//! - Nothing here logs or prints clip bytes, transcripts, descriptions or keys. Errors carry a stable
//!   [`VoiceError::code`].

pub mod ctl;
pub mod keys;
pub mod replica;
pub mod speak;
pub mod store;

#[cfg(test)]
mod tests;

use std::fmt;

use serde::{Deserialize, Serialize};

/// The wording a client shows next to the consent box, and the version it sends back.
pub const CONSENT_STATEMENT: &str = "I confirm this is my own voice, and I will not use a clone of it to deceive anyone.";
pub const STATEMENT_VERSION: u32 = 1;
/// The only consent basis: the voice is the owner's own.
pub const BASIS_SELF: &str = "self";

/// Longest name and description, in characters (not configurable).
pub const NAME_MAX: usize = 64;
pub const DESCRIPTION_MAX: usize = 200;

/// Hard upper bounds for the `[voices]` caps: a configured value above one is refused when the config loads.
pub const HARD_MAX_VOICES: usize = 256;
pub const HARD_MAX_TOTAL_MIB: u64 = 4096;
pub const HARD_MAX_REFERENCE_SECONDS: u32 = 300;
/// infer/2 refuses a reference clip over this (`weirdnet-agent`'s `MAX_REFERENCE_BYTES`, 30 MiB), so a larger
/// stored clip could never be used.
pub const HARD_MAX_REFERENCE_MIB: u64 = (weirdnet_agent::remote::infer::v2::MAX_REFERENCE_BYTES >> 20) as u64;
pub const HARD_MAX_REF_TEXT_CHARS: usize = 20_000;
pub const HARD_MAX_AUDIT_DAYS: u32 = 3650;

pub const DEFAULT_MAX_VOICES: usize = 32;
pub const DEFAULT_MAX_TOTAL_MIB: u64 = 256;
pub const DEFAULT_MAX_REFERENCE_SECONDS: u32 = 30;
pub const DEFAULT_MAX_REFERENCE_MIB: u64 = HARD_MAX_REFERENCE_MIB;
pub const DEFAULT_MAX_REF_TEXT_CHARS: usize = 2000;
pub const DEFAULT_AUDIT_DAYS: u32 = 90;

/// Whether this node holds stored voices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoreMode {
    /// Held when the node has the inference role and the OS keychain gives it a key.
    #[default]
    Auto,
    /// This node holds none.
    Off,
}

/// `[voices]`. Every cap is a default, not a promise: raise or lower it here (within the hard bounds); a limit
/// applies to voices added afterwards, and a voice already stored stays.
///
/// ```toml
/// [voices]
/// store = "auto"                 # auto | off
/// max_voices = 32                # 1 to 256
/// max_total_mib = 256            # all clips together, 1 to 4096
/// max_reference_seconds = 30     # one clip's length, 1 to 300
/// max_reference_mib = 30         # one clip's size, 1 to 30 (infer/2 takes no more)
/// max_ref_text_chars = 2000      # a transcript, 1 to 20000
/// audit_days = 90                # how long the audit log keeps rows, 1 to 3650
/// sync = true                    # replicate to the owner's other inference nodes (and receive theirs)
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceSection {
    #[serde(default)]
    pub store: StoreMode,
    #[serde(default = "d_voices")]
    pub max_voices: usize,
    #[serde(default = "d_total")]
    pub max_total_mib: u64,
    #[serde(default = "d_seconds")]
    pub max_reference_seconds: u32,
    #[serde(default = "d_mib")]
    pub max_reference_mib: u64,
    #[serde(default = "d_text")]
    pub max_ref_text_chars: usize,
    #[serde(default = "d_audit")]
    pub audit_days: u32,
    /// Replicate stored voices to the owner's other inference nodes, and take theirs (SV3). Off keeps this node's
    /// voices to itself and ignores the others'. Replication needs this node's Weirdnet link to cover `ymir.voices`.
    #[serde(default = "d_sync")]
    pub sync: bool,
}

fn d_voices() -> usize {
    DEFAULT_MAX_VOICES
}
fn d_total() -> u64 {
    DEFAULT_MAX_TOTAL_MIB
}
fn d_seconds() -> u32 {
    DEFAULT_MAX_REFERENCE_SECONDS
}
fn d_mib() -> u64 {
    DEFAULT_MAX_REFERENCE_MIB
}
fn d_text() -> usize {
    DEFAULT_MAX_REF_TEXT_CHARS
}
fn d_audit() -> u32 {
    DEFAULT_AUDIT_DAYS
}
fn d_sync() -> bool {
    true
}

impl Default for VoiceSection {
    fn default() -> Self {
        Self {
            store: StoreMode::Auto,
            max_voices: DEFAULT_MAX_VOICES,
            max_total_mib: DEFAULT_MAX_TOTAL_MIB,
            max_reference_seconds: DEFAULT_MAX_REFERENCE_SECONDS,
            max_reference_mib: DEFAULT_MAX_REFERENCE_MIB,
            max_ref_text_chars: DEFAULT_MAX_REF_TEXT_CHARS,
            audit_days: DEFAULT_AUDIT_DAYS,
            sync: true,
        }
    }
}

fn in_range<T: PartialOrd + fmt::Display + Copy>(key: &str, v: T, lo: T, hi: T, note: &str) -> anyhow::Result<()> {
    if v < lo || v > hi {
        anyhow::bail!("[voices] {key} = {v}: give a value from {lo} to {hi}{note}");
    }
    Ok(())
}

impl VoiceSection {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Refuses a value outside its hard bounds, and a total smaller than one clip.
    pub fn validate(&self) -> anyhow::Result<()> {
        in_range("max_voices", self.max_voices, 1, HARD_MAX_VOICES, "")?;
        in_range("max_total_mib", self.max_total_mib, 1, HARD_MAX_TOTAL_MIB, "")?;
        in_range("max_reference_seconds", self.max_reference_seconds, 1, HARD_MAX_REFERENCE_SECONDS, "")?;
        in_range("max_reference_mib", self.max_reference_mib, 1, HARD_MAX_REFERENCE_MIB, " (infer/2 takes no clip over 30 MiB)")?;
        in_range("max_ref_text_chars", self.max_ref_text_chars, 1, HARD_MAX_REF_TEXT_CHARS, "")?;
        in_range("audit_days", self.audit_days, 1, HARD_MAX_AUDIT_DAYS, "")?;
        if self.max_total_mib < self.max_reference_mib {
            anyhow::bail!(
                "[voices] max_total_mib = {} is below max_reference_mib = {}: one clip would not fit",
                self.max_total_mib,
                self.max_reference_mib
            );
        }
        Ok(())
    }

    /// The caps in bytes and seconds.
    pub fn limits(&self) -> Limits {
        Limits {
            max_voices: self.max_voices,
            max_total_bytes: self.max_total_mib << 20,
            max_reference_seconds: self.max_reference_seconds,
            max_reference_bytes: self.max_reference_mib << 20,
            max_ref_text_chars: self.max_ref_text_chars,
        }
    }
}

/// The effective caps (see [`VoiceSection`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_voices: usize,
    pub max_total_bytes: u64,
    pub max_reference_seconds: u32,
    pub max_reference_bytes: u64,
    pub max_ref_text_chars: usize,
}

impl Default for Limits {
    fn default() -> Self {
        VoiceSection::default().limits()
    }
}

/// What the client lists next to the caps, so it shows the exact statement and sends its version back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsentStatement {
    pub version: u32,
    pub text: String,
}

impl ConsentStatement {
    pub fn current() -> Self {
        Self { version: STATEMENT_VERSION, text: CONSENT_STATEMENT.into() }
    }
}

/// A failure with a stable code (`voice-not-found`, ...), shown as `code: message`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceError {
    pub code: &'static str,
    pub message: String,
}

impl VoiceError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
    }
}

impl fmt::Display for VoiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for VoiceError {}

pub type Result<T> = std::result::Result<T, VoiceError>;

/// The error codes.
pub mod code {
    pub const BAD_NAME: &str = "voice-bad-name";
    pub const BAD_AUDIO: &str = "voice-bad-audio";
    pub const TOO_LONG: &str = "voice-too-long";
    pub const TOO_LARGE: &str = "voice-too-large";
    pub const NEEDS_CONSENT: &str = "voice-needs-consent";
    pub const NAME_TAKEN: &str = "voice-name-taken";
    pub const LIMIT: &str = "voice-limit";
    pub const NOT_FOUND: &str = "voice-not-found";
    pub const CONSENT_WITHDRAWN: &str = "voice-consent-withdrawn";
    pub const STORE_UNAVAILABLE: &str = "voice-store-unavailable";
    pub const BAD_TEXT: &str = "voice-bad-text";
    pub const NOTHING_TO_CHANGE: &str = "voice-nothing-to-change";
    pub const MODEL_CANNOT_CLONE: &str = "model-cannot-clone";
    pub const NEEDS_TEXT: &str = "voice-needs-text";
    pub const CLIP_TOO_LONG_FOR_MODEL: &str = "voice-clip-too-long-for-model";
    /// The voice is stored on another of the owner's nodes and has not reached this one yet (SV3).
    pub const NOT_SYNCED: &str = "voice-not-synced";
    /// A voice that arrived from another node was refused here (damaged, not the owner's own, over a cap).
    pub const SYNC_REFUSED: &str = "voice-sync-refused";
    /// A guest of a shared pool named a stored voice (SV4): never allowed, whatever the grant says.
    pub const GUEST_VOICE: &str = "guest-voice";
    /// A request named a stored voice and set a voice of its own.
    pub const CONFLICT: &str = "voice-conflict";
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInfo {
    /// Always `wav` for now.
    pub format: String,
    pub duration_ms: u64,
    pub bytes: u64,
    pub sample_rate: u32,
    pub channels: u16,
}

/// The owner's consent as stored. `basis` is always `self`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Consent {
    pub confirmed: bool,
    pub basis: String,
    pub statement_version: u32,
    pub at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withdrawn_at: Option<i64>,
}

/// What a client sends to confirm consent (creating or re-enabling a voice).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsentInput {
    pub confirmed: bool,
    pub basis: String,
    pub statement_version: u32,
}

impl ConsentInput {
    /// The current statement, confirmed as the owner's own voice.
    pub fn own_voice() -> Self {
        Self { confirmed: true, basis: BASIS_SELF.into(), statement_version: STATEMENT_VERSION }
    }

    pub(crate) fn check(&self) -> Result<()> {
        if !self.confirmed {
            return Err(VoiceError::new(code::NEEDS_CONSENT, "confirm the voice is your own (consent.confirmed = true)"));
        }
        if self.basis != BASIS_SELF {
            return Err(VoiceError::new(
                code::NEEDS_CONSENT,
                format!("consent.basis is `{BASIS_SELF}`, the only basis: a stored voice is the owner's own, not `{}`", self.basis),
            ));
        }
        if self.statement_version != STATEMENT_VERSION {
            return Err(VoiceError::new(
                code::NEEDS_CONSENT,
                format!(
                    "consent.statement_version {} is not the current {STATEMENT_VERSION}: show the statement from the list and send its version",
                    self.statement_version
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatedBy {
    /// The node (or device label) that added it.
    pub device: String,
}

/// The sealed record: everything about a voice except its audio.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Meta {
    pub v: u32,
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub created_at: i64,
    pub created_by: CreatedBy,
    pub updated_at: i64,
    pub audio: AudioInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
    pub consent: Consent,
    #[serde(default)]
    pub use_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_at: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Ready,
    /// Consent withdrawn: refused until it is confirmed again.
    Disabled,
}

/// A voice as a client sees it. `ref_text` is only in a `show`, never in a list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceView {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// The marker a voice picker shows: this is a cloned voice, not a preset.
    pub clone: bool,
    pub stored: bool,
    pub state: State,
    pub created_at: i64,
    pub updated_at: i64,
    pub created_by: CreatedBy,
    pub audio: AudioInfo,
    pub has_ref_text: bool,
    pub consent: Consent,
    pub use_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
    /// Speech models in the pool that clone and admit this clip; absent when the pool's catalog was not asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usable_with: Option<Vec<String>>,
}

impl VoiceView {
    pub(crate) fn of(m: &Meta, with_text: bool) -> Self {
        Self {
            id: m.id.clone(),
            name: m.name.clone(),
            description: m.description.clone(),
            clone: true,
            stored: true,
            state: if m.consent.confirmed && m.consent.withdrawn_at.is_none() { State::Ready } else { State::Disabled },
            created_at: m.created_at,
            updated_at: m.updated_at,
            created_by: m.created_by.clone(),
            audio: m.audio.clone(),
            has_ref_text: m.ref_text.as_deref().is_some_and(|t| !t.is_empty()),
            consent: m.consent.clone(),
            use_count: m.use_count,
            last_used_at: m.last_used_at,
            ref_text: if with_text { m.ref_text.clone() } else { None },
            usable_with: None,
        }
    }
}

/// A voice to add.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewVoice {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// A WAV file (16-bit PCM, 1 or 2 channels, 8 to 48 kHz).
    #[serde(with = "serde_bytes")]
    pub audio: Vec<u8>,
    #[serde(default)]
    pub ref_text: Option<String>,
    pub consent: ConsentInput,
}

impl fmt::Debug for NewVoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // No clip, transcript or description in debug output.
        f.debug_struct("NewVoice").field("name", &self.name).field("audio_bytes", &self.audio.len()).finish_non_exhaustive()
    }
}

/// Changes to a voice. An empty `description` or `ref_text` clears it. The audio cannot be replaced.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
}

/// What an audit row records. No text, audio or transcript, ever.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRow {
    pub at: i64,
    /// `create`, `edit`, `disable`, `enable`, `delete` or `use`; `sync-add`, `sync-edit` and `sync-delete` when a
    /// change came from another of the owner's nodes.
    pub op: String,
    pub voice: String,
    /// The voice's name at the time (create, edit and delete rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Who asked: `local` for the control socket, `peer` for a change that replicated in.
    pub caller: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// Characters of text spoken (use rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chars: Option<u64>,
}

/// How the store stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreStatus {
    /// `ready`, `unavailable` or `off`.
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub voices: usize,
    pub total_bytes: u64,
}

/// A voice other nodes have that this one does not hold yet (or refused).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingVoice {
    pub id: String,
    pub name: String,
    /// Why it is not here: `waiting for the clip` or the refusal.
    pub why: String,
}

/// How replication of the store to the owner's other inference nodes stands (SV3). Absent when this node does
/// not replicate (no store, or `[voices] sync = false`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SyncInfo {
    /// Whether this node can publish and receive voices (its Weirdnet grant lists `ymir.voices`).
    pub enabled: bool,
    /// Other devices this node syncs stored voices with: the owner's other inference nodes, and the devices that
    /// hold the seed (which only carry the sealed records along).
    pub replicas: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<PendingVoice>,
    /// When the last reconcile finished (ms since the Unix epoch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

/// What one `list` answers: the voices, the caps, the statement to show, and the store's state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceList {
    pub voices: Vec<VoiceView>,
    pub limits: Limits,
    pub consent_statement: ConsentStatement,
    pub store: StoreStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync: Option<SyncInfo>,
}

/// A voice's reference, loaded for one speech request. Wiped on drop.
pub struct Resolved {
    pub id: String,
    pub name: String,
    pub audio: zeroize::Zeroizing<Vec<u8>>,
    pub format: String,
    pub ref_text: Option<String>,
    pub duration_ms: u64,
}

impl fmt::Debug for Resolved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resolved").field("id", &self.id).field("audio_bytes", &self.audio.len()).finish_non_exhaustive()
    }
}

/// `voice_` and 16 base32 characters.
pub fn is_voice_id(s: &str) -> bool {
    s.strip_prefix("voice_").is_some_and(|r| r.len() == 16 && r.bytes().all(|b| b.is_ascii_lowercase() || (b'2'..=b'7').contains(&b)))
}

/// Checks a name: 1 to [`NAME_MAX`] characters of letters, digits, space, `_`, `.` and `-`, no space at either end, and
/// not shaped like a voice id (an id always wins over a name).
pub fn check_name(name: &str) -> Result<()> {
    let n = name.chars().count();
    if n == 0 || n > NAME_MAX {
        return Err(VoiceError::new(code::BAD_NAME, format!("a voice name takes 1 to {NAME_MAX} characters, not {n}")));
    }
    if name.trim() != name {
        return Err(VoiceError::new(code::BAD_NAME, "a voice name has no space at either end"));
    }
    if !name.chars().all(|c| c.is_alphanumeric() || matches!(c, ' ' | '_' | '.' | '-')) {
        return Err(VoiceError::new(code::BAD_NAME, "a voice name takes letters, digits, spaces, `_`, `.` and `-`"));
    }
    if is_voice_id(name) {
        return Err(VoiceError::new(code::BAD_NAME, "that name looks like a voice id; ids always win over names, so pick another"));
    }
    Ok(())
}
