//! `/ymir/voices/1`: manage the stored voices of another of the owner's nodes (`ymirctl voice --node`). The
//! owner's linked devices (the roster; a guest or a stranger is refused) send a [`VoiceCall`] or a voice to add
//! and get the node's answer, exactly as the control socket would give it. A clip travels only as the audio of an
//! add, going in; a stored clip never goes out over this protocol (replication, [`crate::voices::replica`], moves
//! it between inference nodes as sealed records). CBOR frames (a clip is up to 30 MiB).

use std::sync::Arc;

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use weirdnet_agent::remote::{Authorize, Caller, Channel, Dialer, RemoteError};
use weirdnet_agent::serve::{channel, stream_limits};
use weirdnet_net::node::{Message, Node};

use crate::voices::ctl::{self, Held, VoiceAddJob, VoiceCall, VoiceReply};

pub const VOICES_PROTOCOL: &str = "/ymir/voices/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Call(VoiceCall),
    Add {
        job: VoiceAddJob,
        #[serde(with = "serde_bytes")]
        audio: Vec<u8>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    /// The caller's certificate, when the transport doesn't carry it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cert: Option<Vec<u8>>,
    pub op: Op,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Reply {
    Done(Box<VoiceReply>),
    /// `code: message`, as the control socket words it.
    Failed(String),
}

/// A node's side: answers from its voice store (or why it has none).
pub struct VoicesService {
    held: Held,
    auth: Arc<dyn Authorize>,
}

impl VoicesService {
    pub fn new(held: Held, auth: Arc<dyn Authorize>) -> Self {
        Self { held, auth }
    }

    pub async fn serve(&self, mut ch: Channel, caller: Caller) -> Result<(), RemoteError> {
        let Some(req) = ch.recv_cbor::<Request>().await? else { return Ok(()) };
        let caller = match (caller.cert_bytes.is_some(), req.cert.clone()) {
            (false, Some(cert)) => caller.with_cert(cert),
            _ => caller,
        };
        if let Err(e) = self.auth.authorize(&caller) {
            return ch.send_cbor(&Reply::Failed(format!("refused: only the owner's linked devices may use the stored voices ({e})"))).await;
        }
        tracing::info!(caller = %caller.peer, "stored voices request over Weirdnet");
        ch.send_cbor(&self.handle(req.op).await).await
    }

    pub async fn handle(&self, op: Op) -> Reply {
        let r = match op {
            Op::Call(call) => ctl::serve(&self.held, call).await,
            Op::Add { job, audio } => {
                if job.bytes != audio.len() as u64 {
                    return Reply::Failed(format!(
                        "{}: the clip is {} bytes, not the {} the request says",
                        crate::voices::code::BAD_AUDIO,
                        audio.len(),
                        job.bytes
                    ));
                }
                ctl::add(&self.held, job, audio).await
            }
        };
        match r {
            Ok(r) => Reply::Done(Box::new(r)),
            Err(e) => Reply::Failed(e.to_string()),
        }
    }
}

pub struct VoicesServer {
    task: tokio::task::JoinHandle<()>,
}

impl VoicesServer {
    pub fn start<Q: Message, R: Message>(node: &Arc<Node<Q, R>>, service: Arc<VoicesService>) -> Result<Self, RemoteError> {
        let mut limits = stream_limits();
        limits.max_streams = 4;
        let mut incoming = node.accept_streams(VOICES_PROTOCOL, limits).map_err(|e| RemoteError::Failed { message: e.to_string() })?;
        let task = tokio::spawn(async move {
            while let Some(stream) = futures::StreamExt::next(&mut incoming).await {
                let caller = Caller::new(stream.peer().to_string());
                let svc = service.clone();
                tokio::spawn(async move {
                    let _ = svc.serve(channel(stream), caller).await;
                });
            }
        });
        Ok(Self { task })
    }
}

impl Drop for VoicesServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Asks other nodes.
pub struct VoicesClient {
    dialer: Arc<dyn Dialer>,
    cert: Option<Vec<u8>>,
}

impl VoicesClient {
    pub fn new(dialer: Arc<dyn Dialer>, cert: Option<Vec<u8>>) -> Self {
        Self { dialer, cert }
    }

    /// `op` on `peer`; `label` names it in errors. The answer is the node's, or its refusal as an error.
    pub async fn request(&self, peer: &str, label: &str, op: Op) -> Result<VoiceReply> {
        let req = Request { cert: self.cert.clone(), op };
        let explain = |e: RemoteError| match e {
            RemoteError::Unsupported { .. } | RemoteError::Protocol { .. } => {
                anyhow!("{label} runs no ymird with {VOICES_PROTOCOL} (older than 0.28.0, or not a Ymir node)")
            }
            e => anyhow!("{label}: {e}"),
        };
        let mut ch = self.dialer.open(peer, VOICES_PROTOCOL).await.map_err(explain)?;
        ch.send_cbor(&req).await.map_err(explain)?;
        match ch.recv_cbor::<Reply>().await {
            Ok(Some(Reply::Done(r))) => Ok(*r),
            Ok(Some(Reply::Failed(m))) => Err(anyhow!("{m}")),
            Ok(None) => Err(anyhow!("{label} closed the stream")),
            Err(e) => Err(explain(e)),
        }
    }
}

/// This node's way to the user's other nodes' stores: who they are, and the calls.
pub struct VoiceNet {
    client: VoicesClient,
    membership: Arc<crate::membership::Membership>,
}

impl VoiceNet {
    pub fn new(client: VoicesClient, membership: Arc<crate::membership::Membership>) -> Self {
        Self { client, membership }
    }

    /// `(peer id, device label)` of every active device, this one included.
    pub fn devices(&self) -> Vec<(String, String)> {
        self.membership.roster().active().map(|c| (c.peer_id.clone(), c.label.clone())).collect()
    }

    pub fn me(&self) -> String {
        self.membership.peer_id().to_string()
    }

    pub async fn call(&self, peer: &str, label: &str, op: Op) -> Result<VoiceReply> {
        self.client.request(peer, label, op).await
    }
}

#[cfg(test)]
mod tests {
    use weirdnet_agent::remote::MemoryDialer;

    use super::*;
    use crate::voices::keys::MemoryKeys;
    use crate::voices::store::VoiceStore;
    use crate::voices::{ConsentInput, code};

    fn wav() -> Vec<u8> {
        let (rate, frames) = (16_000u32, 24_000usize);
        let mut data = Vec::new();
        for i in 0..frames {
            data.extend_from_slice(&(((i % 97) as i16 - 48) * 301).to_le_bytes());
        }
        let mut w = b"RIFF".to_vec();
        w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        for v in [16u32, 0x0001_0001, rate, rate * 2, 0x0010_0002] {
            w.extend_from_slice(&v.to_le_bytes());
        }
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(data.len() as u32).to_le_bytes());
        w.extend_from_slice(&data);
        w
    }

    fn job(clip: &[u8]) -> VoiceAddJob {
        VoiceAddJob {
            name: "Remote".into(),
            description: None,
            ref_text: Some("zebra".into()),
            consent: ConsentInput::own_voice(),
            bytes: clip.len() as u64,
            node: None,
        }
    }

    fn served(allow: bool) -> (VoicesClient, Arc<VoiceStore>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(VoiceStore::new(dir.path().join("v"), Default::default(), 90, MemoryKeys::new(), "n"));
        let auth: Arc<dyn Authorize> = Arc::new(move |_: &Caller| if allow { Ok(()) } else { Err(RemoteError::refused("not-a-linked-device")) });
        let svc = Arc::new(VoicesService::new(Ok(store.clone()), auth));
        let d = MemoryDialer::new();
        d.route("inf", move |ch, _| {
            let svc = svc.clone();
            tokio::spawn(async move {
                let _ = svc.serve(ch, Caller::new("peer")).await;
            });
        });
        (VoicesClient::new(Arc::new(d), None), store, dir)
    }

    #[tokio::test]
    async fn a_linked_device_adds_lists_and_deletes_over_cbor() {
        let (c, store, _d) = served(true);
        let clip = wav();
        let r = c.request("inf", "inf", Op::Add { job: job(&clip), audio: clip.clone() }).await.unwrap();
        let v = r.voice.unwrap();
        assert_eq!(store.get(&v.id).unwrap().name, "Remote");
        let l = c.request("inf", "inf", Op::Call(VoiceCall::List)).await.unwrap().list.unwrap();
        assert_eq!(l.voices.len(), 1);
        // The clip never comes back out; a show carries the transcript only.
        let g = c.request("inf", "inf", Op::Call(VoiceCall::Get { voice: "remote".into() })).await.unwrap().voice.unwrap();
        assert_eq!(g.ref_text.as_deref(), Some("zebra"));
        let e = c.request("inf", "inf", Op::Call(VoiceCall::Get { voice: "nope".into() })).await.unwrap_err().to_string();
        assert!(e.starts_with(code::NOT_FOUND), "{e}");
        c.request("inf", "inf", Op::Call(VoiceCall::Remove { voice: v.id.clone() })).await.unwrap();
        assert!(store.get(&v.id).is_err());
    }

    #[tokio::test]
    async fn a_caller_the_roster_refuses_gets_nothing_and_changes_nothing() {
        let (c, store, _d) = served(false);
        let clip = wav();
        for op in [Op::Add { job: job(&clip), audio: clip.clone() }, Op::Call(VoiceCall::List)] {
            let e = c.request("inf", "inf", op).await.unwrap_err().to_string();
            assert!(e.contains("refused") && e.contains("linked devices"), "{e}");
        }
        assert!(store.list().unwrap().voices.is_empty());
    }

    #[tokio::test]
    async fn a_clip_of_the_wrong_length_is_refused_and_an_older_node_is_named() {
        let (c, store, _d) = served(true);
        let clip = wav();
        let mut j = job(&clip);
        j.bytes += 1;
        let e = c.request("inf", "inf", Op::Add { job: j, audio: clip }).await.unwrap_err().to_string();
        assert!(e.starts_with(code::BAD_AUDIO), "{e}");
        assert!(store.list().unwrap().voices.is_empty());
        let d = MemoryDialer::new();
        d.route_only("old", &["/ymir/update/1"], |_, _| {});
        let e = VoicesClient::new(Arc::new(d), None).request("old", "old", Op::Call(VoiceCall::List)).await.unwrap_err().to_string();
        assert!(e.contains("old runs no ymird with /ymir/voices/1"), "{e}");
    }
}
