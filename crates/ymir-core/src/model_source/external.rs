//! [`ExternalSource`]: a model source that is a program, named in `node.toml`
//! (`[[model.source]]`), speaking JSON lines on stdin and stdout (docs/design/model-sources.md).
//!
//! Each operation runs the program once. Ymir writes one request per line and the program answers
//! with lines carrying the request's `id`:
//!
//! ```text
//! -> {"id":0,"op":"hello","protocol":1,"scheme":"example"}
//! <- {"id":0,"ok":{"protocol":1,"schemes":["example"]}}
//! -> {"id":1,"op":"resolve","reference":{"scheme":"example","publisher":"p","name":"n","version":"3"},"text":"example:p/n@3"}
//! <- {"id":1,"ok":{"reference":{...},"files":[{"path":"m.gguf","size":4096,"sha256":"<hex>"}],"provenance":{...}}}
//! -> {"id":1,"op":"fetch","resolved":{...},"dest":"/abs/staging/dir"}
//! <- {"id":1,"progress":{"done":1024,"total":4096}}
//! <- {"id":1,"ok":{}}
//! <- {"id":1,"error":{"code":"not_found","message":"..."}}
//! ```
//!
//! Then Ymir closes stdin and the program exits. Its stderr is kept (the last lines) for error
//! messages. Nothing on the wire is a secret, and the program never sees the Hugging Face token.

use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use super::{ModelRef, ModelSource, ResolvedModel, SourceConfig};

/// The protocol version Ymir speaks.
pub const PROTOCOL: u32 = 1;
/// The longest line read from a source (an attestation travels in a resolve answer).
pub const MAX_LINE: usize = 32 << 20;
/// Lines of the program's stderr kept for error messages.
const STDERR_LINES: usize = 20;

/// Error codes a source may answer with. Any other code is shown as it is.
pub mod code {
    pub const NOT_FOUND: &str = "not_found";
    pub const DENIED: &str = "denied";
    pub const INVALID: &str = "invalid";
    pub const UNAVAILABLE: &str = "unavailable";
    pub const UNSUPPORTED: &str = "unsupported";
    pub const INTERNAL: &str = "internal";
}

/// A request line.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    Hello { protocol: u32, scheme: String },
    Resolve { reference: ModelRef, text: String },
    Fetch { resolved: Box<ResolvedModel>, dest: String },
}

/// An answer line: exactly one of `ok`, `progress` or `error`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Reply {
    pub id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ok: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<ProgressLine>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorLine>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgressLine {
    pub done: u64,
    pub total: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorLine {
    pub code: String,
    pub message: String,
}

/// The `hello` answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hello {
    pub protocol: u32,
    pub schemes: Vec<String>,
}

/// An error a source answered with (as opposed to one in talking to it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceError {
    pub scheme: String,
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the {} source: {} ({})", self.scheme, self.message, self.code)
    }
}

impl std::error::Error for SourceError {}

/// A model source that is a program. See the module docs for the protocol.
#[derive(Debug, Clone)]
pub struct ExternalSource {
    cfg: SourceConfig,
}

impl ExternalSource {
    pub fn new(cfg: SourceConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &SourceConfig {
        &self.cfg
    }
}

#[async_trait]
impl ModelSource for ExternalSource {
    fn scheme(&self) -> &str {
        &self.cfg.scheme
    }

    async fn resolve(&self, r: &ModelRef) -> Result<ResolvedModel> {
        let mut s = Session::start(&self.cfg).await?;
        let wait = Duration::from_secs(self.cfg.timeout_secs);
        let v = s.call(Request::Resolve { reference: r.clone(), text: r.to_string() }, wait, &|_, _| {}).await?;
        s.finish().await;
        serde_json::from_value(v).map_err(|e| anyhow!("the {} source answered resolve with something else: {e}", self.cfg.scheme))
    }

    async fn fetch(&self, m: &ResolvedModel, dest: &Path, progress: &(dyn Fn(u64, u64) + Send + Sync)) -> Result<()> {
        let mut s = Session::start(&self.cfg).await?;
        let wait = Duration::from_secs(self.cfg.fetch_idle_secs);
        let dest = std::path::absolute(dest).unwrap_or_else(|_| dest.to_path_buf());
        s.call(Request::Fetch { resolved: Box::new(m.clone()), dest: dest.to_string_lossy().into_owned() }, wait, progress).await?;
        s.finish().await;
        Ok(())
    }
}

/// One run of the program.
struct Session {
    scheme: String,
    child: Child,
    stdin: Option<ChildStdin>,
    out: BufReader<ChildStdout>,
    next: u64,
    tail: Arc<Mutex<VecDeque<String>>>,
}

impl Session {
    /// Starts the program and shakes hands.
    async fn start(cfg: &SourceConfig) -> Result<Session> {
        let mut child = Command::new(&cfg.command)
            .args(&cfg.args)
            .envs(&cfg.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting the {} source ({})", cfg.scheme, cfg.command))?;
        let stdin = child.stdin.take();
        let out = BufReader::new(child.stdout.take().context("no stdout")?);
        let tail = Arc::new(Mutex::new(VecDeque::new()));
        if let Some(err) = child.stderr.take() {
            let tail = tail.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(err).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut t = tail.lock().unwrap_or_else(|e| e.into_inner());
                    if t.len() == STDERR_LINES {
                        t.pop_front();
                    }
                    t.push_back(line.chars().take(500).collect());
                }
            });
        }
        let mut s = Session { scheme: cfg.scheme.clone(), child, stdin, out, next: 0, tail };
        let v = s.call(Request::Hello { protocol: PROTOCOL, scheme: cfg.scheme.clone() }, Duration::from_secs(cfg.timeout_secs), &|_, _| {}).await?;
        let hello: Hello = serde_json::from_value(v).map_err(|e| anyhow!("the {} source answered hello with something else: {e}", cfg.scheme))?;
        if hello.protocol != PROTOCOL {
            bail!("the {} source speaks protocol {}, Ymir speaks {PROTOCOL}", cfg.scheme, hello.protocol);
        }
        if !hello.schemes.iter().any(|s| s == &cfg.scheme) {
            bail!("the program configured for {:?} serves {:?}", cfg.scheme, hello.schemes);
        }
        Ok(s)
    }

    /// Sends `req` and reads its answer, passing progress lines on. `wait` is how long any one
    /// line may take.
    async fn call(&mut self, req: Request, wait: Duration, progress: &(dyn Fn(u64, u64) + Send + Sync)) -> Result<Value> {
        let id = self.next;
        self.next += 1;
        let mut line = serde_json::to_value(&req)?;
        line["id"] = json!(id);
        let mut bytes = serde_json::to_vec(&line)?;
        bytes.push(b'\n');
        let stdin = self.stdin.as_mut().context("stdin is closed")?;
        if let Err(e) = async {
            stdin.write_all(&bytes).await?;
            stdin.flush().await
        }
        .await
        {
            return Err(self.died(&format!("could not write to it ({e})")).await);
        }
        loop {
            let raw = self.read_line(wait).await?;
            let reply: Reply = serde_json::from_slice(&raw).map_err(|e| {
                let shown: String = String::from_utf8_lossy(&raw).chars().take(200).collect();
                anyhow!("the {} source wrote a line that is not a protocol answer ({e}): {shown}", self.scheme)
            })?;
            if reply.id != id {
                bail!("the {} source answered request {} while {id} was waiting", self.scheme, reply.id);
            }
            match (reply.ok, reply.progress, reply.error) {
                (Some(v), None, None) => return Ok(v),
                (None, Some(p), None) => progress(p.done, p.total),
                (None, None, Some(e)) => return Err(SourceError { scheme: self.scheme.clone(), code: e.code, message: e.message }.into()),
                _ => bail!("the {} source wrote an answer with none or several of ok, progress and error", self.scheme),
            }
        }
    }

    async fn read_line(&mut self, wait: Duration) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let read = tokio::time::timeout(wait, (&mut self.out).take(MAX_LINE as u64 + 1).read_until(b'\n', &mut buf)).await;
        match read {
            Err(_) => {
                let _ = self.child.start_kill();
                bail!("the {} source said nothing for {} s; stopped it{}", self.scheme, wait.as_secs(), self.stderr_note())
            }
            Ok(Err(e)) => Err(self.died(&format!("reading its output failed ({e})")).await),
            Ok(Ok(0)) => Err(self.died("it exited without answering").await),
            Ok(Ok(_)) if buf.len() > MAX_LINE => {
                let _ = self.child.start_kill();
                bail!("the {} source wrote a line over {} MiB", self.scheme, MAX_LINE >> 20)
            }
            Ok(Ok(_)) => {
                while buf.last().is_some_and(|b| *b == b'\n' || *b == b'\r') {
                    buf.pop();
                }
                Ok(buf)
            }
        }
    }

    async fn died(&mut self, what: &str) -> anyhow::Error {
        let status = tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await.ok().and_then(Result::ok);
        // Give the stderr reader a moment to take the last lines.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let how = status.map(|s| format!(" ({s})")).unwrap_or_default();
        anyhow!("the {} source failed: {what}{how}{}", self.scheme, self.stderr_note())
    }

    fn stderr_note(&self) -> String {
        let t = self.tail.lock().unwrap_or_else(|e| e.into_inner());
        if t.is_empty() { String::new() } else { format!("; its last output: {}", t.iter().cloned().collect::<Vec<_>>().join(" | ")) }
    }

    /// Closes stdin and waits a little for the program to exit, then stops it.
    async fn finish(mut self) {
        drop(self.stdin.take());
        if tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await.is_err() {
            let _ = self.child.start_kill();
            let _ = self.child.wait().await;
        }
    }
}
