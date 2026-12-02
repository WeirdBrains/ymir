//! `ymirctl voice`: stored cloned voices on this node (`docs/design/stored-voices.md`). Every command goes to the
//! running ymird's control socket, which holds the encrypted store. Nothing here logs or prints a clip; a
//! transcript is shown only by `voice show`.
//!
//! A voice is the owner's own: `add` and `enable` need `--consent-self` (there is no other basis, and no prompt to
//! answer by accident). `rm` is permanent and asks for the voice's name unless `--yes`.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use serde_json::json;
use weirdnet_media::ffmpeg::{Input, Runner};
use weirdnet_media::{audio, probe};
use ymir_core::control;
use ymir_core::voices::ctl::{VoiceAddJob, VoiceCall, VoiceReply};
use ymir_core::voices::{ConsentInput, ConsentStatement, Edit, HARD_MAX_REFERENCE_MIB, VoiceList, VoiceView, store::check_wav};

#[derive(Subcommand, Debug, Clone)]
pub enum VoiceCmd {
    /// Store a cloned voice: a clip of your own voice (WAV, or any audio ffmpeg reads), a name, and your consent.
    Add(AddArgs),
    /// The stored voices, the caps and the store's state.
    List {
        #[arg(long)]
        json: bool,
    },
    /// One voice, with its transcript.
    Show {
        /// An id (`voice_...`) or a name.
        voice: String,
        #[arg(long)]
        json: bool,
    },
    /// Rename a voice or change its description or transcript (the clip cannot change; add a new voice).
    Edit(EditArgs),
    /// Withdraw consent: the voice stays but is refused until `enable`.
    Disable { voice: String },
    /// Confirm again that the voice is your own.
    Enable {
        voice: String,
        /// This is my own voice, and I will not use a clone of it to deceive anyone.
        #[arg(long)]
        consent_self: bool,
    },
    /// Delete a voice for good (the clip and record are overwritten). Asks for the name first.
    Rm {
        voice: String,
        /// Delete without asking.
        #[arg(long, short)]
        yes: bool,
    },
    /// What was done with the stored voices: creates, edits, disables, deletes and each use (no text, no audio).
    Audit {
        voice: Option<String>,
        /// Only the last so long: `90m`, `12h`, `7d`.
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug, Clone)]
pub struct AddArgs {
    /// The voice's name: letters, digits, spaces, `_`, `.`, `-` (at most 64 characters).
    pub name: String,
    /// The reference clip.
    #[arg(long, short)]
    pub audio: PathBuf,
    /// What the clip says (some models need it, some use it).
    #[arg(long, conflicts_with = "text_file")]
    pub text: Option<String>,
    #[arg(long)]
    pub text_file: Option<PathBuf>,
    #[arg(long, alias = "description")]
    pub desc: Option<String>,
    /// This is my own voice, and I will not use a clone of it to deceive anyone. Required.
    #[arg(long)]
    pub consent_self: bool,
}

#[derive(Args, Debug, Clone)]
pub struct EditArgs {
    pub voice: String,
    #[arg(long)]
    pub name: Option<String>,
    /// A new description (`""` clears it).
    #[arg(long, alias = "description")]
    pub desc: Option<String>,
    #[arg(long, conflicts_with_all = ["text_file", "clear_text"])]
    pub text: Option<String>,
    #[arg(long, conflicts_with = "clear_text")]
    pub text_file: Option<PathBuf>,
    #[arg(long)]
    pub clear_text: bool,
}

/// `YYYY-MM-DD HH:MM UTC` of Unix milliseconds.
pub fn when(ms: i64) -> String {
    let secs = ms.div_euclid(1000);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02} UTC", rem / 3600, rem % 3600 / 60)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

fn secs(ms: u64) -> String {
    format!("{:.1} s", ms as f64 / 1000.0)
}

fn state(v: &VoiceView) -> &'static str {
    v.state.as_str()
}

fn print_statement(s: &ConsentStatement) {
    eprintln!("Consent (statement {}): {}", s.version, s.text);
}

fn read_text(path: &Path) -> Result<String> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    String::from_utf8(b).with_context(|| format!("{} is not UTF-8 text", path.display()))
}

/// The clip as a WAV the store takes: as is when it already is one, else through ffmpeg (24 kHz mono 16-bit).
pub fn clip_wav(path: &Path, ffmpeg: Option<&(dyn weirdnet_media::ffmpeg::Exec + Send + Sync)>) -> Result<Vec<u8>> {
    let max = HARD_MAX_REFERENCE_MIB << 20;
    let len = std::fs::metadata(path).with_context(|| format!("opening {}", path.display()))?.len();
    if len == 0 {
        bail!("{} is empty", path.display());
    }
    let mut head = [0u8; 12];
    let n = std::io::Read::read(&mut std::fs::File::open(path)?, &mut head)?;
    if probe::looks_like_wav(&head[..n]) && len <= max {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        if check_wav(&b).is_ok() {
            return Ok(b);
        }
    }
    let located;
    let ff: &(dyn weirdnet_media::ffmpeg::Exec + Send + Sync) = match ffmpeg {
        Some(f) => f,
        None => {
            located = Runner::locate(None)
                .context("this clip is not a 16-bit WAV, so converting it needs ffmpeg (with ffprobe); install it or give a 16-bit WAV")?;
            &located
        }
    };
    let wav = audio::extract(ff, &Input::file(path), &audio::Extract::new(24_000, 1, 300_000)).context("converting the clip to WAV")?;
    if wav.len() as u64 > max {
        bail!("the converted clip is {} bytes; at most {max}", wav.len());
    }
    Ok(wav)
}

fn view_lines(out: &mut dyn Write, v: &VoiceView, with_text: bool) -> Result<()> {
    writeln!(out, "{}  {}", v.id, v.name)?;
    if !v.description.is_empty() {
        writeln!(out, "  description: {}", v.description)?;
    }
    writeln!(out, "  state:       {}", state(v))?;
    writeln!(
        out,
        "  clip:        {} of {}, {} Hz, {} channel{}, {} bytes",
        secs(v.audio.duration_ms),
        v.audio.format,
        v.audio.sample_rate,
        v.audio.channels,
        if v.audio.channels == 1 { "" } else { "s" },
        v.audio.bytes
    )?;
    writeln!(out, "  consent:     {} (statement {}) on {}", v.consent.basis, v.consent.statement_version, when(v.consent.at))?;
    if let Some(w) = v.consent.withdrawn_at {
        writeln!(out, "  withdrawn:   {}", when(w))?;
    }
    writeln!(out, "  added:       {} on {}", when(v.created_at), v.created_by.device)?;
    writeln!(
        out,
        "  used:        {} time{}{}",
        v.use_count,
        if v.use_count == 1 { "" } else { "s" },
        v.last_used_at.map(|t| format!(", last {}", when(t))).unwrap_or_default()
    )?;
    if with_text {
        match &v.ref_text {
            Some(t) => writeln!(out, "  transcript:  {t}")?,
            None => writeln!(out, "  transcript:  (none)")?,
        }
    } else {
        writeln!(out, "  transcript:  {}", if v.has_ref_text { "yes" } else { "none" })?;
    }
    Ok(())
}

fn list_lines(out: &mut dyn Write, l: &VoiceList) -> Result<()> {
    if l.store.state != "ready" {
        writeln!(out, "voices: {} ({})", l.store.state, l.store.reason.as_deref().unwrap_or("no reason given"))?;
        return Ok(());
    }
    if l.voices.is_empty() {
        writeln!(out, "no stored voices (add one: `ymirctl voice add NAME --audio CLIP --consent-self`)")?;
    } else {
        writeln!(out, "{:<24} {:<26} {:<9} {:>8}  {:<10} {:>5}", "ID", "NAME", "STATE", "LENGTH", "TRANSCRIPT", "USES")?;
        for v in &l.voices {
            writeln!(
                out,
                "{:<24} {:<26} {:<9} {:>8}  {:<10} {:>5}",
                v.id,
                v.name,
                state(v),
                secs(v.audio.duration_ms),
                if v.has_ref_text { "yes" } else { "none" },
                v.use_count
            )?;
        }
    }
    let lim = &l.limits;
    writeln!(
        out,
        "{} of {} voices, {:.1} of {} MiB; clips up to {} s and {} MiB, transcripts up to {} characters (caps are set under [voices] in node.toml)",
        l.store.voices,
        lim.max_voices,
        l.store.total_bytes as f64 / (1 << 20) as f64,
        lim.max_total_bytes >> 20,
        lim.max_reference_seconds,
        lim.max_reference_bytes >> 20,
        lim.max_ref_text_chars
    )?;
    if let Some(sy) = &l.sync {
        if !sy.enabled {
            writeln!(out, "replication: off ({})", sy.last_error.as_deref().unwrap_or("this node's link does not cover stored voices"))?;
        } else {
            writeln!(
                out,
                "replication: on, syncing with {} other device{}{}",
                sy.replicas,
                if sy.replicas == 1 { "" } else { "s" },
                sy.last_at.map(|t| format!(", last pass {}", when(t))).unwrap_or_default()
            )?;
            if let Some(e) = &sy.last_error {
                writeln!(out, "  last problem: {e}")?;
            }
        }
        for p in &sy.pending {
            writeln!(out, "  not here yet: {} ({}): {}", p.name, p.id, p.why)?;
        }
    }
    Ok(())
}

fn json(out: &mut dyn Write, v: &impl serde::Serialize) -> Result<()> {
    writeln!(out, "{}", serde_json::to_string_pretty(v)?)?;
    Ok(())
}

/// The consent to send for the owner's own voice: the node's current statement, confirmed.
pub async fn own_voice_consent(socket: &Path) -> Result<ConsentInput> {
    let list = call(socket, None, VoiceCall::List).await?.list.context("ymird sent no voice list")?;
    Ok(ConsentInput { confirmed: true, basis: ymir_core::voices::BASIS_SELF.into(), statement_version: list.consent_statement.version })
}

async fn call(socket: &Path, node: Option<&str>, c: VoiceCall) -> Result<VoiceReply> {
    control::voice(socket, c, node).await
}

/// `ymirctl voice ...`. `confirm_tty`: whether a person can answer the delete question.
pub async fn run(socket: &Path, node: Option<&str>, cmd: VoiceCmd, out: &mut dyn Write, input: &mut dyn BufRead, confirm_tty: bool) -> Result<()> {
    run_with(socket, node, cmd, out, input, confirm_tty, None).await
}

/// [`run`] with the ffmpeg to convert a clip with (tests pass a fake).
pub async fn run_with(
    socket: &Path,
    node: Option<&str>,
    cmd: VoiceCmd,
    out: &mut dyn Write,
    input: &mut dyn BufRead,
    confirm_tty: bool,
    ffmpeg: Option<std::sync::Arc<dyn weirdnet_media::ffmpeg::Exec + Send + Sync>>,
) -> Result<()> {
    match cmd {
        VoiceCmd::Add(a) => {
            let list = call(socket, node, VoiceCall::List).await?.list.context("ymird sent no voice list")?;
            print_statement(&list.consent_statement);
            if !a.consent_self {
                bail!("voice-needs-consent: confirm the voice is your own with --consent-self (a stored voice is always the owner's own)");
            }
            let ref_text = match (&a.text, &a.text_file) {
                (Some(t), _) => Some(t.clone()),
                (None, Some(p)) => Some(read_text(p)?),
                (None, None) => None,
            };
            let clip = clip_wav(&a.audio, ffmpeg.as_deref())?;
            let job = VoiceAddJob {
                name: a.name,
                description: a.desc,
                ref_text,
                consent: ConsentInput {
                    confirmed: true,
                    basis: ymir_core::voices::BASIS_SELF.into(),
                    statement_version: list.consent_statement.version,
                },
                bytes: 0,
                node: node.map(str::to_string),
            };
            let v = control::voice_add(socket, job, &clip).await?.voice.context("ymird sent no voice")?;
            writeln!(out, "stored {} as {}", v.name, v.id)?;
            view_lines(out, &v, false)
        }
        VoiceCmd::List { json: j } => {
            let l = call(socket, node, VoiceCall::List).await?.list.context("ymird sent no voice list")?;
            if j { json(out, &l) } else { list_lines(out, &l) }
        }
        VoiceCmd::Show { voice, json: j } => {
            let v = call(socket, node, VoiceCall::Get { voice }).await?.voice.context("ymird sent no voice")?;
            if j { json(out, &v) } else { view_lines(out, &v, true) }
        }
        VoiceCmd::Edit(e) => {
            let ref_text = match (&e.text, &e.text_file, e.clear_text) {
                (_, _, true) => Some(String::new()),
                (Some(t), _, _) => Some(t.clone()),
                (None, Some(p), _) => Some(read_text(p)?),
                (None, None, false) => None,
            };
            let edit = Edit { name: e.name, description: e.desc, ref_text };
            let v = call(socket, node, VoiceCall::Edit { voice: e.voice, edit }).await?.voice.context("ymird sent no voice")?;
            writeln!(out, "updated {}", v.name)?;
            view_lines(out, &v, false)
        }
        VoiceCmd::Disable { voice } => {
            let v = call(socket, node, VoiceCall::Disable { voice }).await?.voice.context("ymird sent no voice")?;
            writeln!(out, "{} is disabled: speech with it is refused until `ymirctl voice enable {}`", v.name, v.name)?;
            Ok(())
        }
        VoiceCmd::Enable { voice, consent_self } => {
            let list = call(socket, node, VoiceCall::List).await?.list.context("ymird sent no voice list")?;
            print_statement(&list.consent_statement);
            if !consent_self {
                bail!("voice-needs-consent: confirm the voice is your own with --consent-self");
            }
            let consent =
                ConsentInput { confirmed: true, basis: ymir_core::voices::BASIS_SELF.into(), statement_version: list.consent_statement.version };
            let v = call(socket, node, VoiceCall::Enable { voice, consent }).await?.voice.context("ymird sent no voice")?;
            writeln!(out, "{} is enabled", v.name)?;
            Ok(())
        }
        VoiceCmd::Rm { voice, yes } => {
            if !yes {
                if !confirm_tty {
                    bail!("deleting a voice is permanent: pass --yes (there is no terminal to ask)");
                }
                let v = call(socket, node, VoiceCall::Get { voice: voice.clone() }).await?.voice.context("ymird sent no voice")?;
                write!(out, "Delete the voice {} ({}) for good? Type its name to confirm: ", v.name, v.id)?;
                out.flush()?;
                let mut answer = String::new();
                input.read_line(&mut answer)?;
                if answer.trim() != v.name {
                    bail!("not deleted");
                }
            }
            let r = call(socket, node, VoiceCall::Remove { voice }).await?.removed.context("ymird sent no answer")?;
            writeln!(out, "deleted {} ({})", r.name, r.id)?;
            Ok(())
        }
        VoiceCmd::Audit { voice, since, json: j } => {
            let since_ms = match since {
                Some(s) => {
                    Some(now_ms() - i64::try_from(ymir_core::autoupdate::parse_duration(&s).context("--since")?.as_millis()).unwrap_or(i64::MAX))
                }
                None => None,
            };
            let rows = call(socket, node, VoiceCall::Audit { voice, since_ms }).await?.audit;
            if j {
                return json(out, &json!({ "audit": rows }));
            }
            if rows.is_empty() {
                writeln!(out, "no audit rows")?;
            }
            for r in rows {
                let extra = match (&r.model, &r.node, r.chars) {
                    (Some(m), Some(n), Some(c)) => format!("  {m} on {n}, {c} characters"),
                    _ => r.name.as_deref().map(|n| format!("  {n}")).unwrap_or_default(),
                };
                writeln!(out, "{}  {:<11} {}{extra}", when(r.at), r.op, r.voice)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_read_in_utc() {
        assert_eq!(when(0), "1970-01-01 00:00 UTC");
        assert_eq!(when(1_764_620_000_000), "2025-12-01 20:13 UTC");
        assert_eq!(when(951_782_400_000 + 3_600_000 * 5 + 60_000 * 7), "2000-02-29 05:07 UTC");
    }
}
