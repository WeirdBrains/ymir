//! Speak with a stored voice (SV4, docs/design/stored-voices.md, "Speaking with a stored voice"). A request names the
//! voice ([`StoredVoice`]); a node that holds the store turns it into the inline clone the model node gets, in memory,
//! with the record's consent standing for the per-request flag. The clip and its transcript are never written
//! anywhere on the way: they go from the sealed file to the request and are dropped with it.
//!
//! Three ways in, one path ([`speak`]): `ymirctl speak --voice-id` through this node's control socket, the same
//! through another of the owner's nodes over `/ymir/voices/1` (`Op::Speak`, for a device that holds no voices),
//! and, once Weirdnet has them, infer/2 `Voice::Stored` (request W1) and the bridge's `"voice": {"stored": ...}`
//! (W2), which map onto [`StoredVoice`].

use serde::{Deserialize, Serialize};
use weirdnet_agent::CancelToken;
use weirdnet_agent::pool::Pool;
use weirdnet_agent::remote::infer::v2::{SpeakRequest, Voice};
use weirdnet_agent::remote::pool::Speech;
use weirdnet_agent::speech::SpeechProfile;

use super::ctl::{self, Held, VoiceCall};
use super::{VoiceError, code};

/// The stored voice a speech request names, by id or name. Ymir's own form of infer/2 `Voice::Stored { reference }`
/// (weirdnet-agent 0.5.14, W1) and of the bridge's `"voice": {"stored": "..."}` (weirdnet-openai 0.2.6, W2): it
/// travels in Ymir's own requests (`SpeakJob::stored`, `Op::Speak`), and theirs maps onto it ([`Self::of`]); the
/// inference host resolves either the same way ([`apply`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredVoice {
    pub reference: String,
}

impl StoredVoice {
    pub fn new(reference: impl Into<String>) -> Self {
        Self { reference: reference.into() }
    }

    /// The stored voice `voice` names, if it is one.
    pub fn of(voice: &Voice) -> Option<Self> {
        match voice {
            Voice::Stored { reference } => Some(Self::new(reference.clone())),
            _ => None,
        }
    }

    /// As infer/2 names it.
    pub fn voice(&self) -> Voice {
        Voice::stored(self.reference.clone())
    }
}

/// Who asks to speak with a stored voice: one of the owner's devices, or a guest of a shared pool (always refused,
/// whatever its grant says).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asker {
    Owner,
    Guest,
}

/// The stored voice a request was spoken with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsedVoice {
    pub id: String,
    pub name: String,
}

/// Puts `stored` into `request` as an inline clone. In order: a guest is refused (`guest-voice`); a request that
/// also sets a voice of its own is refused (`voice-conflict`); a node with no store says why
/// (`voice-store-unavailable`); an unknown voice is `voice-not-found` (or `voice-not-synced` when it is on its way
/// here); a disabled one is `voice-consent-withdrawn`; a `named` model that cannot use it says why
/// (`model-cannot-clone`, `voice-needs-text`, `voice-clip-too-long-for-model`). Only then is the clip opened.
pub async fn apply(
    held: &Held,
    asker: Asker,
    stored: &StoredVoice,
    request: &mut SpeakRequest,
    named: Option<(&str, &SpeechProfile)>,
) -> super::Result<UsedVoice> {
    if asker == Asker::Guest {
        return Err(VoiceError::new(code::GUEST_VOICE, "a guest of a shared pool never speaks with the owner's stored voices"));
    }
    if request.voice.is_some() {
        return Err(VoiceError::new(
            code::CONFLICT,
            "a request names a stored voice or sets a voice of its own (a preset, design or clip), not both",
        ));
    }
    let reference = stored.reference.trim();
    if reference.is_empty() {
        return Err(VoiceError::new(code::NOT_FOUND, "name the stored voice by its id or name (`ymirctl voice list`)"));
    }
    if let Some((model, profile)) = named {
        let view = ctl::serve(held, VoiceCall::Get { voice: reference.to_string() })
            .await?
            .voice
            .ok_or_else(|| VoiceError::new(code::NOT_FOUND, "no such voice"))?;
        ctl::check_model(model, profile, &view)?;
    }
    let loaded = ctl::resolve(held, reference).await?;
    request.voice = Some(ctl::as_clone(&loaded));
    Ok(UsedVoice { id: loaded.id.clone(), name: loaded.name.clone() })
}

/// The profile of the model `request` names, when the pool's catalog knows it (a speaker that has not reported one
/// yet is left to its node).
pub async fn named_profile(pool: &Pool, request: &SpeakRequest) -> Option<(String, SpeechProfile)> {
    let model = request.model.clone()?;
    let catalog = pool.catalog().await.ok()?;
    let m = catalog.find(&model).filter(|m| !crate::coordinator::speaker_unknown(m))?;
    Some((model, m.speech.clone().unwrap_or_default()))
}

/// Speaks `request` with `stored` through `pool`: [`apply`], the speech, then the use is noted in the voice's
/// audit log. Errors are `code: message`.
pub async fn speak(pool: &Pool, held: &Held, asker: Asker, stored: &StoredVoice, mut request: SpeakRequest) -> Result<(Speech, UsedVoice), String> {
    let named = named_profile(pool, &request).await;
    let used = apply(held, asker, stored, &mut request, named.as_ref().map(|(m, p)| (m.as_str(), p))).await.map_err(|e| e.to_string())?;
    let chars = u64::from(request.needs().input_chars);
    let s = pool.speak(request, &CancelToken::new()).await.map_err(|e| e.to_string())?;
    ctl::used(held, used.id.clone(), s.model.clone(), s.node.clone(), chars).await;
    Ok((s, used))
}

/// Whether a failure to speak with a stored voice on one node is worth trying on the next of the owner's nodes
/// (it holds no store, has not received the voice yet, is older or unreachable), rather than final (the voice is
/// unknown, disabled or does not fit the model, or the request is wrong).
pub fn try_next(error: &str) -> bool {
    const FINAL: [&str; 8] = [
        code::NOT_FOUND,
        code::CONSENT_WITHDRAWN,
        code::MODEL_CANNOT_CLONE,
        code::NEEDS_TEXT,
        code::CLIP_TOO_LONG_FOR_MODEL,
        code::CONFLICT,
        code::GUEST_VOICE,
        "refused",
    ];
    !FINAL.iter().any(|c| error.starts_with(c))
}
