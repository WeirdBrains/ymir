//! The control-socket face of the store (`ControlRequest::Voice`, `VoiceAdd`) and speak by reference.
//!
//! The store is `Err(reason)` on a node that holds no voices (no inference role, `[voices] store = "off"`); every
//! call then answers `voice-store-unavailable` with that reason.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use weirdnet_agent::remote::infer::v2::Voice;
use weirdnet_agent::speech::SpeechProfile;

use super::store::VoiceStore;
use super::{AuditRow, ConsentInput, Edit, NewVoice, Resolved, VoiceError, VoiceList, VoiceView, code};

/// What a node reports for its store: the store, or why it has none.
pub type Held = std::result::Result<Arc<VoiceStore>, String>;

/// One call on the stored voices. `voice` is an id or a name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceCall {
    List,
    Get {
        voice: String,
    },
    Edit {
        voice: String,
        edit: Edit,
    },
    /// Withdraws consent.
    Disable {
        voice: String,
    },
    /// Confirms consent again (the owner's own voice).
    Enable {
        voice: String,
        consent: ConsentInput,
    },
    /// Deletes for good.
    Remove {
        voice: String,
    },
    Audit {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voice: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        since_ms: Option<i64>,
    },
}

/// A voice to add; `bytes` of WAV follow the request line, raw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceAddJob {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
    pub consent: ConsentInput,
    pub bytes: u64,
    /// Another of the owner's nodes to store it on (`ymirctl voice add --node`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Removed {
    pub id: String,
    pub name: String,
}

/// The answer to a voice call; one field is set (`audit` is empty or not).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VoiceReply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list: Option<VoiceList>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<VoiceView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removed: Option<Removed>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audit: Vec<AuditRow>,
}

fn store(held: &Held) -> super::Result<Arc<VoiceStore>> {
    held.clone().map_err(|reason| VoiceError::new(code::STORE_UNAVAILABLE, reason))
}

async fn blocking<T: Send + 'static>(s: Arc<VoiceStore>, f: impl FnOnce(&VoiceStore) -> super::Result<T> + Send + 'static) -> super::Result<T> {
    tokio::task::spawn_blocking(move || f(&s)).await.map_err(|_| VoiceError::new(code::STORE_UNAVAILABLE, "the voice store stopped"))?
}

/// Runs one call.
pub async fn serve(held: &Held, call: VoiceCall) -> super::Result<VoiceReply> {
    let s = store(held)?;
    let mut r = VoiceReply::default();
    match call {
        VoiceCall::List => r.list = Some(blocking(s, VoiceStore::list).await?),
        VoiceCall::Get { voice } => r.voice = Some(blocking(s, move |s| s.get(&voice)).await?),
        VoiceCall::Edit { voice, edit } => r.voice = Some(blocking(s, move |s| s.edit(&voice, edit)).await?),
        VoiceCall::Disable { voice } => r.voice = Some(blocking(s, move |s| s.disable(&voice)).await?),
        VoiceCall::Enable { voice, consent } => r.voice = Some(blocking(s, move |s| s.enable(&voice, consent)).await?),
        VoiceCall::Remove { voice } => {
            let (id, name) = blocking(s, move |s| s.remove(&voice)).await?;
            r.removed = Some(Removed { id, name });
        }
        VoiceCall::Audit { voice, since_ms } => r.audit = blocking(s, move |s| s.audit_rows(voice.as_deref(), since_ms)).await?,
    }
    Ok(r)
}

/// Adds the voice `job` describes, with its clip.
pub async fn add(held: &Held, job: VoiceAddJob, audio: Vec<u8>) -> super::Result<VoiceReply> {
    let s = store(held)?;
    let v =
        blocking(s, move |s| s.add(NewVoice { name: job.name, description: job.description, audio, ref_text: job.ref_text, consent: job.consent }))
            .await?;
    Ok(VoiceReply { voice: Some(v), ..Default::default() })
}

/// The voice for a speech request, loaded and checked: refused when consent is withdrawn.
pub async fn resolve(held: &Held, reference: &str) -> super::Result<Resolved> {
    let s = store(held)?;
    let r = reference.to_string();
    blocking(s, move |s| s.resolve_for_speech(&r)).await
}

/// The voice as a clone for the request, with the record's consent standing for the per-request flag.
pub fn as_clone(r: &Resolved) -> Voice {
    Voice::clone_from(r.audio.to_vec(), r.format.clone(), r.ref_text.clone(), true)
}

/// Whether `profile` (the named model's, when known) can use the voice; the stored voice is kept either way.
pub fn check_model(model: &str, profile: &SpeechProfile, voice: &VoiceView) -> super::Result<()> {
    let Some(mode) = profile.clone else {
        return Err(VoiceError::new(code::MODEL_CANNOT_CLONE, format!("the model `{model}` does not clone voices (see `ymirctl voices`)")));
    };
    if mode.needs_text() && !voice.has_ref_text {
        return Err(VoiceError::new(
            code::NEEDS_TEXT,
            format!(
                "the model `{model}` needs the clip's transcript and the voice `{}` has none (add one: `ymirctl voice edit {} --text ...`)",
                voice.name, voice.name
            ),
        ));
    }
    if let Some(max) = profile.max_reference_seconds
        && voice.audio.duration_ms > u64::from(max) * 1000
    {
        return Err(VoiceError::new(
            code::CLIP_TOO_LONG_FOR_MODEL,
            format!(
                "the model `{model}` takes reference clips up to {max} s and the voice `{}` is {:.1} s",
                voice.name,
                voice.audio.duration_ms as f64 / 1000.0
            ),
        ));
    }
    if let Some(max) = profile.max_reference_bytes
        && voice.audio.bytes > max
    {
        return Err(VoiceError::new(
            code::CLIP_TOO_LONG_FOR_MODEL,
            format!("the model `{model}` takes reference clips up to {max} bytes and the voice `{}` is {}", voice.name, voice.audio.bytes),
        ));
    }
    Ok(())
}

/// Records that a speech request used the voice (after it was made).
pub async fn used(held: &Held, id: String, model: String, node: String, chars: u64) {
    if let Ok(s) = store(held) {
        let _ = tokio::task::spawn_blocking(move || s.record_use(&id, &model, &node, chars)).await;
    }
}
