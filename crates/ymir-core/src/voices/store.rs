//! The encrypted voice store.
//!
//! Layout under `<home>/state/voices/` (directory 0700, files 0600):
//!
//! - `voice_<id>.meta`: `YVM1`, the voice's random 256-bit key sealed under the node key, then the [`Meta`] JSON
//!   sealed under the voice's key (name, description, transcript and consent are all inside).
//! - `voice_<id>.clip`: `YVC1`, then the WAV sealed under the voice's key.
//! - `audit.log`: one hex-encoded sealed JSON [`AuditRow`] per line, sealed under a key derived from the node key.
//! - `keycheck`: a sealed constant, to tell a wrong node key from a corrupt voice.
//!
//! Sealing is XChaCha20-Poly1305 with a random 192-bit nonce, and the associated data names the file's purpose
//! and the voice id, so a file moved onto another voice does not open. The node key comes from a
//! [`KeyProvider`]; with none the store is `unavailable` and refuses everything (never plaintext). A delete
//! overwrites the clip and the record with zeros and unlinks them.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::keys::{Key, KeyProvider};
use super::{
    AudioInfo, AuditRow, BASIS_SELF, Consent, ConsentInput, ConsentStatement, CreatedBy, DESCRIPTION_MAX, Edit, Limits, Meta, NewVoice, Resolved,
    Result, STATEMENT_VERSION, State, StoreStatus, VoiceError, VoiceList, VoiceView, check_name, code, is_voice_id,
};

const META_MAGIC: &[u8; 4] = b"YVM1";
const CLIP_MAGIC: &[u8; 4] = b"YVC1";
const CHECK_MAGIC: &[u8; 4] = b"YVK1";
const NONCE: usize = 24;
const TAG: usize = 16;
/// The sealed per-voice key: nonce, 32 key bytes, tag.
const SEALED_KEY: usize = NONCE + 32 + TAG;
const CHECK_PLAIN: &[u8] = b"ymir-voices-v1";

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

fn seal(key: &[u8; 32], aad: &[u8], plain: &[u8]) -> Result<Vec<u8>> {
    let mut nonce = [0u8; NONCE];
    getrandom::fill(&mut nonce).map_err(|e| unavailable(format!("no random numbers: {e}")))?;
    let c = XChaCha20Poly1305::new(key.into());
    let ct = c.encrypt(XNonce::from_slice(&nonce), Payload { msg: plain, aad }).map_err(|_| unavailable("encryption failed"))?;
    let mut out = Vec::with_capacity(NONCE + ct.len());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ct);
    Ok(out)
}

fn open(key: &[u8; 32], aad: &[u8], blob: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    if blob.len() < NONCE + TAG {
        return None;
    }
    let (nonce, ct) = blob.split_at(NONCE);
    let c = XChaCha20Poly1305::new(key.into());
    c.decrypt(XNonce::from_slice(nonce), Payload { msg: ct, aad }).ok().map(Zeroizing::new)
}

fn unavailable(reason: impl Into<String>) -> VoiceError {
    VoiceError::new(code::STORE_UNAVAILABLE, reason)
}

fn io(what: &str, e: std::io::Error) -> VoiceError {
    // The path is not in the message, and never any content.
    unavailable(format!("{what}: {e}"))
}

fn aad(purpose: &str, id: &str) -> Vec<u8> {
    format!("ymir.voice.{purpose}|{id}").into_bytes()
}

fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

/// Overwrites a file with zeros, flushes, and unlinks it.
fn shred(path: &Path) {
    if let Ok(len) = std::fs::metadata(path).map(|m| m.len())
        && let Ok(mut f) = std::fs::OpenOptions::new().write(true).open(path)
    {
        let zeros = [0u8; 64 * 1024];
        let mut left = len;
        while left > 0 {
            let n = left.min(zeros.len() as u64) as usize;
            if f.write_all(&zeros[..n]).is_err() {
                break;
            }
            left -= n as u64;
        }
        let _ = f.sync_all();
    }
    let _ = std::fs::remove_file(path);
}

fn base32(b: &[u8]) -> String {
    const A: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
    let (mut acc, mut bits, mut out) = (0u32, 0u32, String::new());
    for &x in b {
        acc = (acc << 8) | u32::from(x);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(A[((acc >> bits) & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(A[((acc << (5 - bits)) & 31) as usize] as char);
    }
    out
}

fn new_id() -> Result<String> {
    let mut b = [0u8; 10];
    getrandom::fill(&mut b).map_err(|e| unavailable(format!("no random numbers: {e}")))?;
    Ok(format!("voice_{}", base32(&b)))
}

/// A WAV a stored voice can be: 16-bit PCM, one or two channels, 8 to 48 kHz, at least a little audio.
pub fn check_wav(bytes: &[u8]) -> Result<AudioInfo> {
    use weirdnet_media::probe::{SampleFormat, wav_header};
    let bad = |m: String| VoiceError::new(code::BAD_AUDIO, m);
    let w = wav_header(bytes, None)
        .map_err(|_| bad("the clip is not a WAV file Ymir can read (send 16-bit PCM WAV; ymirctl converts other formats)".into()))?;
    if w.format != SampleFormat::Int || w.bits_per_sample != 16 {
        return Err(bad(format!("the WAV is {}-bit; a stored voice takes 16-bit PCM", w.bits_per_sample)));
    }
    if !(1..=2).contains(&w.channels) {
        return Err(bad(format!("the WAV has {} channels; a stored voice takes 1 or 2", w.channels)));
    }
    if !(8_000..=48_000).contains(&w.sample_rate) {
        return Err(bad(format!("the WAV is {} Hz; a stored voice takes 8000 to 48000", w.sample_rate)));
    }
    let ms = w.duration_ms();
    if ms < 500 {
        return Err(bad("the WAV is under half a second of audio".into()));
    }
    Ok(AudioInfo { format: "wav".into(), duration_ms: ms, bytes: bytes.len() as u64, sample_rate: w.sample_rate, channels: w.channels })
}

/// The encrypted store. Methods block (file and key access); call them from `spawn_blocking` in async code.
pub struct VoiceStore {
    dir: PathBuf,
    limits: Limits,
    audit_days: u32,
    keys: Arc<dyn KeyProvider>,
    device: String,
    /// The node key, once loaded; re-asked of the provider while it is not.
    kek: Mutex<Option<Key>>,
    /// Serializes changes.
    write: Mutex<()>,
}

impl std::fmt::Debug for VoiceStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceStore").field("dir", &self.dir).field("limits", &self.limits).finish_non_exhaustive()
    }
}

impl VoiceStore {
    /// A store in `dir` (made on first write). `device` is the label recorded as who added a voice.
    pub fn new(dir: PathBuf, limits: Limits, audit_days: u32, keys: Arc<dyn KeyProvider>, device: impl Into<String>) -> Self {
        Self { dir, limits, audit_days, keys, device: device.into(), kek: Mutex::new(None), write: Mutex::new(()) }
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    fn files(&self) -> Vec<String> {
        let mut ids: Vec<String> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().into_string().ok()?;
                let id = n.strip_suffix(".meta")?;
                is_voice_id(id).then(|| id.to_string())
            })
            .collect();
        ids.sort();
        ids
    }

    fn meta_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.meta"))
    }

    fn clip_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.clip"))
    }

    fn ensure_dir(&self) -> Result<()> {
        std::fs::create_dir_all(&self.dir).map_err(|e| io("making the voices folder", e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&self.dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| io("securing the voices folder", e))?;
        }
        Ok(())
    }

    /// The node key, loading it when it is not held yet. With `create` a missing key is made (a first voice).
    fn key(&self, create: bool) -> Result<Key> {
        let mut held = self.kek.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = held.as_ref() {
            return Ok(k.clone());
        }
        let loaded = self.keys.load().map_err(|e| unavailable(format!("no database key ({e})")))?;
        let key = match loaded {
            Some(k) => {
                self.check_key(&k)?;
                k
            }
            None if !self.files().is_empty() => {
                return Err(unavailable("the voices here were sealed under a key this node no longer has (the OS keychain has none)"));
            }
            None if create => {
                let k = self.keys.create().map_err(|e| unavailable(format!("no database key ({e})")))?;
                self.ensure_dir()?;
                let blob = seal(&k, b"ymir.voices.keycheck", CHECK_PLAIN)?;
                let mut out = CHECK_MAGIC.to_vec();
                out.extend_from_slice(&blob);
                write_private(&self.dir.join("keycheck"), &out).map_err(|e| io("writing the key check", e))?;
                k
            }
            None => return Err(unavailable("no voices have been added on this node yet")),
        };
        *held = Some(key.clone());
        Ok(key)
    }

    fn check_key(&self, k: &Key) -> Result<()> {
        let Ok(b) = std::fs::read(self.dir.join("keycheck")) else { return Ok(()) };
        let ok = b.strip_prefix(CHECK_MAGIC).and_then(|r| open(k, b"ymir.voices.keycheck", r)).is_some_and(|p| &p[..] == CHECK_PLAIN);
        if ok { Ok(()) } else { Err(unavailable("the OS keychain's key does not open the voices stored here (a different or replaced key)")) }
    }

    fn audit_key(k: &Key) -> Key {
        let mut h = Sha256::new();
        h.update(b"ymir.voices.audit");
        h.update(&k[..]);
        let mut out = Zeroizing::new([0u8; 32]);
        out.copy_from_slice(&h.finalize());
        out
    }

    /// How the store stands, without making a key or a file.
    pub fn status(&self) -> StoreStatus {
        let ids = self.files();
        let total: u64 = ids.iter().filter_map(|i| std::fs::metadata(self.clip_path(i)).ok()).map(|m| m.len()).sum();
        let (state, reason) = match self.key(false) {
            Ok(_) => ("ready", None),
            Err(e) if e.message.starts_with("no voices have been added") => ("ready", None),
            Err(e) => ("unavailable", Some(e.message)),
        };
        StoreStatus { state: state.into(), reason, voices: ids.len(), total_bytes: total }
    }

    fn read_meta(&self, key: &Key, id: &str) -> Result<(Meta, Key)> {
        let b = std::fs::read(self.meta_path(id)).map_err(|_| VoiceError::new(code::NOT_FOUND, "no such voice"))?;
        let rest = b.strip_prefix(META_MAGIC).filter(|r| r.len() > SEALED_KEY).ok_or_else(|| unavailable("a voice record is damaged"))?;
        let (wrapped, sealed) = rest.split_at(SEALED_KEY);
        let dek = open(key, &aad("dek", id), wrapped).ok_or_else(|| unavailable("a voice record does not open with this node's key"))?;
        let mut d = Zeroizing::new([0u8; 32]);
        if dek.len() != 32 {
            return Err(unavailable("a voice record is damaged"));
        }
        d.copy_from_slice(&dek);
        let json = open(&d, &aad("meta", id), sealed).ok_or_else(|| unavailable("a voice record does not open with its key"))?;
        let meta: Meta = serde_json::from_slice(&json).map_err(|_| unavailable("a voice record is damaged"))?;
        if meta.id != id {
            return Err(unavailable("a voice record does not belong to its file"));
        }
        Ok((meta, d))
    }

    fn write_meta(&self, key: &Key, dek: &Key, meta: &Meta) -> Result<()> {
        let wrapped = seal(key, &aad("dek", &meta.id), &dek[..])?;
        let json = Zeroizing::new(serde_json::to_vec(meta).map_err(|_| unavailable("encoding a voice record"))?);
        let sealed = seal(dek, &aad("meta", &meta.id), &json)?;
        let mut out = META_MAGIC.to_vec();
        out.extend_from_slice(&wrapped);
        out.extend_from_slice(&sealed);
        write_private(&self.meta_path(&meta.id), &out).map_err(|e| io("writing a voice record", e))
    }

    fn all(&self, key: &Key) -> Result<Vec<Meta>> {
        let mut out = Vec::new();
        for id in self.files() {
            out.push(self.read_meta(key, &id)?.0);
        }
        Ok(out)
    }

    /// An id, or a name (ignoring case), to the voice's id.
    fn find(&self, key: &Key, reference: &str) -> Result<String> {
        if is_voice_id(reference) {
            if self.meta_path(reference).exists() {
                return Ok(reference.to_string());
            }
            return Err(VoiceError::new(code::NOT_FOUND, format!("no stored voice `{reference}`")));
        }
        let lower = reference.to_lowercase();
        for m in self.all(key)? {
            if m.name.to_lowercase() == lower {
                return Ok(m.id);
            }
        }
        Err(VoiceError::new(code::NOT_FOUND, format!("no stored voice named `{reference}` (see `ymirctl voice list`)")))
    }

    fn audit(&self, key: &Key, row: &AuditRow) {
        let _ = self.append_audit(key, row);
    }

    fn append_audit(&self, key: &Key, row: &AuditRow) -> Result<()> {
        self.ensure_dir()?;
        let ak = Self::audit_key(key);
        let path = self.dir.join("audit.log");
        let mut lines: Vec<String> = std::fs::read_to_string(&path).map(|s| s.lines().map(str::to_string).collect()).unwrap_or_default();
        let cutoff = row.at - i64::from(self.audit_days) * 86_400_000;
        lines.retain(|l| {
            hex::decode(l)
                .ok()
                .and_then(|b| open(&ak, b"ymir.voices.audit", &b))
                .and_then(|j| serde_json::from_slice::<AuditRow>(&j).ok())
                .is_some_and(|r| r.at >= cutoff)
        });
        let json = serde_json::to_vec(row).map_err(|_| unavailable("encoding an audit row"))?;
        lines.push(hex::encode(seal(&ak, b"ymir.voices.audit", &json)?));
        let mut text = lines.join("\n");
        text.push('\n');
        write_private(&path, text.as_bytes()).map_err(|e| io("writing the audit log", e))
    }

    fn row(&self, op: &str, m: &Meta, at: i64) -> AuditRow {
        AuditRow { at, op: op.into(), voice: m.id.clone(), name: Some(m.name.clone()), caller: "local".into(), model: None, node: None, chars: None }
    }

    /// The caps, the statement to show, the store's state and every voice (without transcripts).
    pub fn list(&self) -> Result<VoiceList> {
        let store = self.status();
        let voices = match self.key(false) {
            Ok(k) => {
                let mut v: Vec<VoiceView> = self.all(&k)?.iter().map(|m| VoiceView::of(m, false)).collect();
                v.sort_by_key(|a| a.name.to_lowercase());
                v
            }
            Err(_) if store.voices == 0 && store.state == "ready" => Vec::new(),
            Err(e) => return Err(e),
        };
        Ok(VoiceList { voices, limits: self.limits, consent_statement: ConsentStatement::current(), store })
    }

    /// One voice, with its transcript.
    pub fn get(&self, reference: &str) -> Result<VoiceView> {
        let k = self.key(false).map_err(not_found_if_empty(reference))?;
        let id = self.find(&k, reference)?;
        Ok(VoiceView::of(&self.read_meta(&k, &id)?.0, true))
    }

    /// Adds a voice: checks the name, consent, caps and WAV, then stores it sealed.
    pub fn add(&self, new: NewVoice) -> Result<VoiceView> {
        self.add_at(new, now_ms())
    }

    pub(crate) fn add_at(&self, new: NewVoice, now: i64) -> Result<VoiceView> {
        check_name(&new.name)?;
        let description = new.description.clone().unwrap_or_default();
        if description.chars().count() > DESCRIPTION_MAX {
            return Err(VoiceError::new(code::BAD_NAME, format!("a description takes at most {DESCRIPTION_MAX} characters")));
        }
        let ref_text = new.ref_text.clone().filter(|t| !t.trim().is_empty());
        if let Some(t) = &ref_text
            && t.chars().count() > self.limits.max_ref_text_chars
        {
            return Err(VoiceError::new(
                code::BAD_TEXT,
                format!("a transcript takes at most {} characters ([voices] max_ref_text_chars)", self.limits.max_ref_text_chars),
            ));
        }
        new.consent.check()?;
        if new.audio.len() as u64 > self.limits.max_reference_bytes {
            return Err(VoiceError::new(
                code::TOO_LARGE,
                format!("the clip is {} bytes; at most {} ([voices] max_reference_mib)", new.audio.len(), self.limits.max_reference_bytes),
            ));
        }
        let audio = check_wav(&new.audio)?;
        if audio.duration_ms > u64::from(self.limits.max_reference_seconds) * 1000 {
            return Err(VoiceError::new(
                code::TOO_LONG,
                format!(
                    "the clip is {:.1} s; at most {} s ([voices] max_reference_seconds)",
                    audio.duration_ms as f64 / 1000.0,
                    self.limits.max_reference_seconds
                ),
            ));
        }
        let _w = self.write.lock().unwrap_or_else(|e| e.into_inner());
        let key = self.key(true)?;
        let existing = self.all(&key)?;
        if existing.len() >= self.limits.max_voices {
            return Err(VoiceError::new(
                code::LIMIT,
                format!("{} voices are stored; at most {} ([voices] max_voices)", existing.len(), self.limits.max_voices),
            ));
        }
        let used: u64 = existing.iter().map(|m| m.audio.bytes).sum();
        if used + audio.bytes > self.limits.max_total_bytes {
            return Err(VoiceError::new(
                code::LIMIT,
                format!(
                    "the stored clips are {used} bytes and this one adds {}; at most {} ([voices] max_total_mib)",
                    audio.bytes, self.limits.max_total_bytes
                ),
            ));
        }
        let lower = new.name.to_lowercase();
        if existing.iter().any(|m| m.name.to_lowercase() == lower) {
            return Err(VoiceError::new(code::NAME_TAKEN, format!("a voice named `{}` exists", new.name)));
        }
        let id = new_id()?;
        let mut dek = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut dek[..]).map_err(|e| unavailable(format!("no random numbers: {e}")))?;
        let meta = Meta {
            v: 1,
            id: id.clone(),
            name: new.name.clone(),
            description,
            created_at: now,
            created_by: CreatedBy { device: self.device.clone() },
            updated_at: now,
            audio,
            ref_text,
            consent: Consent { confirmed: true, basis: BASIS_SELF.into(), statement_version: STATEMENT_VERSION, at: now, withdrawn_at: None },
            use_count: 0,
            last_used_at: None,
        };
        self.ensure_dir()?;
        let sealed = seal(&dek, &aad("clip", &id), &new.audio)?;
        let mut clip = CLIP_MAGIC.to_vec();
        clip.extend_from_slice(&sealed);
        write_private(&self.clip_path(&id), &clip).map_err(|e| io("writing the clip", e))?;
        if let Err(e) = self.write_meta(&key, &dek, &meta) {
            shred(&self.clip_path(&id));
            return Err(e);
        }
        self.audit(&key, &self.row("create", &meta, now));
        Ok(VoiceView::of(&meta, true))
    }

    /// Renames, or changes the description or transcript.
    pub fn edit(&self, reference: &str, e: Edit) -> Result<VoiceView> {
        self.edit_at(reference, e, now_ms())
    }

    pub(crate) fn edit_at(&self, reference: &str, e: Edit, now: i64) -> Result<VoiceView> {
        if e == Edit::default() {
            return Err(VoiceError::new(code::NOTHING_TO_CHANGE, "give a new name, description or transcript"));
        }
        let _w = self.write.lock().unwrap_or_else(|x| x.into_inner());
        let key = self.key(false).map_err(not_found_if_empty(reference))?;
        let id = self.find(&key, reference)?;
        let (mut m, dek) = self.read_meta(&key, &id)?;
        if let Some(n) = &e.name {
            check_name(n)?;
            let lower = n.to_lowercase();
            if self.all(&key)?.iter().any(|o| o.id != id && o.name.to_lowercase() == lower) {
                return Err(VoiceError::new(code::NAME_TAKEN, format!("a voice named `{n}` exists")));
            }
            m.name.clone_from(n);
        }
        if let Some(d) = &e.description {
            if d.chars().count() > DESCRIPTION_MAX {
                return Err(VoiceError::new(code::BAD_NAME, format!("a description takes at most {DESCRIPTION_MAX} characters")));
            }
            m.description = d.clone();
        }
        if let Some(t) = &e.ref_text {
            if t.chars().count() > self.limits.max_ref_text_chars {
                return Err(VoiceError::new(
                    code::BAD_TEXT,
                    format!("a transcript takes at most {} characters ([voices] max_ref_text_chars)", self.limits.max_ref_text_chars),
                ));
            }
            m.ref_text = Some(t.clone()).filter(|t| !t.trim().is_empty());
        }
        m.updated_at = now;
        self.write_meta(&key, &dek, &m)?;
        self.audit(&key, &self.row("edit", &m, now));
        Ok(VoiceView::of(&m, true))
    }

    /// Withdraws consent: the voice stays but is refused until [`Self::enable`].
    pub fn disable(&self, reference: &str) -> Result<VoiceView> {
        self.set_consent(reference, None, now_ms())
    }

    /// Confirms consent again (the owner's own voice).
    pub fn enable(&self, reference: &str, consent: ConsentInput) -> Result<VoiceView> {
        consent.check()?;
        self.set_consent(reference, Some(consent), now_ms())
    }

    pub(crate) fn set_consent(&self, reference: &str, confirm: Option<ConsentInput>, now: i64) -> Result<VoiceView> {
        let _w = self.write.lock().unwrap_or_else(|x| x.into_inner());
        let key = self.key(false).map_err(not_found_if_empty(reference))?;
        let id = self.find(&key, reference)?;
        let (mut m, dek) = self.read_meta(&key, &id)?;
        let op = match confirm {
            Some(c) => {
                m.consent = Consent { confirmed: true, basis: c.basis, statement_version: c.statement_version, at: now, withdrawn_at: None };
                "enable"
            }
            None => {
                m.consent.withdrawn_at = Some(now);
                "disable"
            }
        };
        m.updated_at = now;
        self.write_meta(&key, &dek, &m)?;
        self.audit(&key, &self.row(op, &m, now));
        Ok(VoiceView::of(&m, true))
    }

    /// Deletes a voice for good: the clip and the record are overwritten and removed. The audit log keeps that it
    /// happened (id, name, when), never the clip or transcript.
    pub fn remove(&self, reference: &str) -> Result<(String, String)> {
        let now = now_ms();
        let _w = self.write.lock().unwrap_or_else(|x| x.into_inner());
        let key = self.key(false).map_err(not_found_if_empty(reference))?;
        let id = self.find(&key, reference)?;
        let (m, _) = self.read_meta(&key, &id)?;
        shred(&self.clip_path(&id));
        shred(&self.meta_path(&id));
        self.audit(&key, &self.row("delete", &m, now));
        Ok((m.id, m.name))
    }

    /// The audit rows (oldest first), for one voice or all, since a time.
    pub fn audit_rows(&self, reference: Option<&str>, since_ms: Option<i64>) -> Result<Vec<AuditRow>> {
        let key = match self.key(false) {
            Ok(k) => k,
            Err(e) if e.message.starts_with("no voices have been added") => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let want = match reference {
            Some(r) if is_voice_id(r) => Some(r.to_string()),
            Some(r) => {
                // A deleted voice is found by its name in the log too.
                let lower = r.to_lowercase();
                let live = self.find(&key, r).ok();
                let rows = self.read_audit(&key);
                Some(
                    live.or_else(|| {
                        rows.iter().rev().find(|x| x.name.as_deref().map(str::to_lowercase).as_deref() == Some(&lower)).map(|x| x.voice.clone())
                    })
                    .ok_or_else(|| VoiceError::new(code::NOT_FOUND, format!("no voice `{r}` in the audit log")))?,
                )
            }
            None => None,
        };
        Ok(self.read_audit(&key).into_iter().filter(|r| want.as_deref().is_none_or(|w| r.voice == w) && since_ms.is_none_or(|s| r.at >= s)).collect())
    }

    fn read_audit(&self, key: &Key) -> Vec<AuditRow> {
        let ak = Self::audit_key(key);
        std::fs::read_to_string(self.dir.join("audit.log"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| hex::decode(l).ok().and_then(|b| open(&ak, b"ymir.voices.audit", &b)).and_then(|j| serde_json::from_slice(&j).ok()))
            .collect()
    }

    /// Loads a voice for one speech request: refused while consent is withdrawn. Nothing is audited here
    /// ([`Self::record_use`] does it once the speech was made).
    pub fn resolve_for_speech(&self, reference: &str) -> Result<Resolved> {
        let key = self.key(false).map_err(not_found_if_empty(reference))?;
        let id = self.find(&key, reference)?;
        let (m, dek) = self.read_meta(&key, &id)?;
        if !m.consent.confirmed || m.consent.withdrawn_at.is_some() {
            return Err(VoiceError::new(
                code::CONSENT_WITHDRAWN,
                format!("the voice `{}` is disabled; confirm it is your own voice again with `ymirctl voice enable`", m.name),
            ));
        }
        let b = std::fs::read(self.clip_path(&id)).map_err(|_| unavailable("a voice's clip is missing"))?;
        let sealed = b.strip_prefix(CLIP_MAGIC).ok_or_else(|| unavailable("a voice's clip is damaged"))?;
        let audio = open(&dek, &aad("clip", &id), sealed).ok_or_else(|| unavailable("a voice's clip does not open"))?;
        Ok(Resolved { id: m.id, name: m.name, audio, format: m.audio.format, ref_text: m.ref_text, duration_ms: m.audio.duration_ms })
    }

    /// Notes that a speech request used the voice: an audit row (model, node, characters) and the use count.
    pub fn record_use(&self, id: &str, model: &str, node: &str, chars: u64) {
        self.record_use_at(id, model, node, chars, now_ms());
    }

    pub(crate) fn record_use_at(&self, id: &str, model: &str, node: &str, chars: u64, now: i64) {
        if !is_voice_id(id) {
            return;
        }
        let _w = self.write.lock().unwrap_or_else(|x| x.into_inner());
        let Ok(key) = self.key(false) else { return };
        let Ok((mut m, dek)) = self.read_meta(&key, id) else { return };
        self.audit(
            &key,
            &AuditRow {
                at: now,
                op: "use".into(),
                voice: id.to_string(),
                name: None,
                caller: "local".into(),
                model: Some(model.to_string()),
                node: Some(node.to_string()),
                chars: Some(chars),
            },
        );
        m.use_count += 1;
        m.last_used_at = Some(now);
        let _ = self.write_meta(&key, &dek, &m);
    }
}

/// An empty store answers "not found" for a voice name, not "unavailable".
fn not_found_if_empty(reference: &str) -> impl Fn(VoiceError) -> VoiceError + '_ {
    move |e| {
        if e.message.starts_with("no voices have been added") {
            VoiceError::new(code::NOT_FOUND, format!("no stored voice `{reference}` (none have been added on this node)"))
        } else {
            e
        }
    }
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Ready => "ready",
            State::Disabled => "disabled",
        }
    }
}
