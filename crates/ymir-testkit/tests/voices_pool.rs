//! Stored voices across separate daemons over Weirdnet on 127.0.0.1 (docs/design/stored-voices.md SV3): two
//! cert-only inference nodes (each with its own in-memory node key and its own store), a cert-only model node and
//! the app node that holds the seed (no store). A voice added on one inference node, by `ymirctl voice --node`
//! from the app node, reaches the other as sealed `ymir.voices` records; edits, disable/enable and a delete follow;
//! the model node and the app node hold none of it. Nothing touches an OS keyring, a real engine or any real node.

use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use weirdnet_net::{Keypair, WEIRDNET};
use weirdnet_sync::Roster;
use ymir_core::daemon::DaemonOptions;
use ymir_core::membership::{Membership, ServiceRole, VOICES_TYPE};
use ymir_core::voices::keys::{KeyProvider, MemoryKeys};
use ymir_core::voices::store::VoiceStore;
use ymir_core::{Daemon, NodeConfig};

#[path = "common/pool.rs"]
mod pool;
use pool::*;

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn wav() -> Vec<u8> {
    // 20 s of 48 kHz stereo: 3.8 MB, a clip of 80 chunks.
    let (rate, frames) = (48_000u32, 960_000usize);
    let mut data = Vec::new();
    for i in 0..frames {
        let s = (((i % 97) as i16 - 48) * 301).to_le_bytes();
        data.extend_from_slice(&s);
        data.extend_from_slice(&s);
    }
    let mut w = b"RIFF".to_vec();
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    for v in [16u32, 0x0002_0001, rate, rate * 4, 0x0010_0004] {
        w.extend_from_slice(&v.to_le_bytes());
    }
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    w
}

/// What `pool link --cert-only` and `pool add --service` do, without the network.
fn prelink_service(from: &Membership, to: &Home, label: &str, role: ServiceRole) -> Membership {
    let key = Keypair::generate_ed25519();
    let peer = key.public().to_peer_id().to_string();
    let user = from.user_keypair().unwrap();
    let cert = Roster::self_certify(&WEIRDNET, &user, &peer, label, 1).unwrap();
    let bundle = from.service_bundle(&peer, role).unwrap();
    from.approve(cert.clone()).unwrap();
    Membership::adopt_service(&to.paths.pool(), key, &user.public().encode_protobuf(), cert, &bundle).unwrap()
}

fn set_listen_and_peers(h: &Home, port: u16, peers: &[String]) {
    let p = h.home.join("node.toml");
    let t = std::fs::read_to_string(&p).unwrap();
    let list = peers.iter().map(|a| format!("\"{a}\"")).collect::<Vec<_>>().join(", ");
    std::fs::write(&p, t.replace("/ip4/127.0.0.1/tcp/0", &format!("/ip4/127.0.0.1/tcp/{port}")).replace("peers = []", &format!("peers = [{list}]")))
        .unwrap();
}

async fn start_with(h: &Home, keys: Arc<MemoryKeys>) -> Result<Daemon> {
    let cfg = NodeConfig::load(&h.paths.config())?;
    Daemon::start_with(cfg, h.paths.clone(), h.paths.config(), DaemonOptions { voice_keys: Some(keys), ..Default::default() }).await
}

fn store_of(h: &Home, keys: &Arc<MemoryKeys>) -> VoiceStore {
    VoiceStore::new(h.paths.voices(), Default::default(), 90, keys.clone() as Arc<dyn KeyProvider>, "reader")
}

fn has_voice_files(h: &Home) -> bool {
    std::fs::read_dir(h.paths.voices()).map(|d| d.flatten().any(|e| e.file_name().to_string_lossy().starts_with("voice_"))).unwrap_or(false)
}

fn held_types(dir: &Path) -> Vec<String> {
    Membership::open(dir).unwrap().map(|m| m.record_ids(VOICES_TYPE)).unwrap_or_default()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn voices_replicate_between_inference_nodes_and_nowhere_else() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let app = home(root, "app", "app", &[], &[])?;
    let first = Membership::create(&app.paths.pool(), "app")?;
    let inf1 = home(root, "inf1", "inference", &[], &[])?;
    let inf2 = home(root, "inf2", "inference", &[], &[])?;
    let modl = home(root, "mod1", "model", &[], &["mm"])?;
    let (m1, m2, mm) = (
        prelink_service(&first, &inf1, "inf1", ServiceRole::Inference),
        prelink_service(&first, &inf2, "inf2", ServiceRole::Inference),
        prelink_service(&first, &modl, "mod1", ServiceRole::Model),
    );
    let homes = [&app, &inf1, &inf2, &modl];
    let ports: Vec<u16> = (0..4).map(|_| free_port()).collect();
    let peer_ids = [first.peer_id().to_string(), m1.peer_id().to_string(), m2.peer_id().to_string(), mm.peer_id().to_string()];
    for (i, h) in homes.iter().enumerate() {
        let peers: Vec<String> = (0..4).filter(|j| *j != i).map(|j| format!("/ip4/127.0.0.1/tcp/{}/p2p/{}", ports[j], peer_ids[j])).collect();
        set_listen_and_peers(h, ports[i], &peers);
    }
    drop((first, m1, m2, mm));
    let keys: Vec<Arc<MemoryKeys>> = (0..4).map(|_| MemoryKeys::new()).collect();
    let mut daemons = Vec::new();
    for (h, k) in homes.iter().zip(&keys) {
        daemons.push(start_with(h, k.clone()).await?);
    }

    let clip = root.join("clip.wav");
    std::fs::write(&clip, wav())?;
    let clip = clip.to_str().unwrap();
    // The app node reaches inf1's store over /ymir/voices/1; it holds none itself.
    eventually(90, "the app node reaches inf1", async || Ok(ctl(&app.home, &["voice", "--node", "inf1", "list"]).await.is_ok())).await?;
    assert!(ctl(&app.home, &["voice", "list"]).await.unwrap_err().to_string().contains("voice-store-unavailable"));
    let added =
        ctl(&app.home, &["voice", "--node", "inf1", "add", "Narrator", "--audio", clip, "--text", "zebra quartz marmalade", "--consent-self"])
            .await?;
    assert!(added.contains("stored Narrator"), "{added}");
    assert!(has_voice_files(&inf1) && !has_voice_files(&inf2));

    // It reaches inf2, with the clip, under inf2's own key.
    eventually(90, "inf2 holds the voice", async || Ok(ctl(&inf2.home, &["voice", "list"]).await?.contains("Narrator"))).await?;
    let (s1, s2) = (store_of(&inf1, &keys[1]), store_of(&inf2, &keys[2]));
    let id = s1.get("Narrator")?.id;
    assert_eq!(s2.get(&id)?.ref_text.as_deref(), Some("zebra quartz marmalade"));
    assert_eq!(&s1.resolve_for_speech(&id)?.audio[..], &s2.resolve_for_speech(&id)?.audio[..], "the same clip");
    assert!(store_of(&inf2, &keys[1]).get(&id).is_err(), "sealed under inf2's key, not inf1's");
    let list = ctl(&inf2.home, &["voice", "list"]).await?;
    assert!(list.contains("replication: on, syncing with 2 other devices"), "{list}");

    // An edit on inf2, a disable on inf1, then enable and a delete on inf2.
    ctl(&inf2.home, &["voice", "edit", "Narrator", "--name", "Storyteller"]).await?;
    eventually(60, "inf1 sees the new name", async || Ok(ctl(&inf1.home, &["voice", "list"]).await?.contains("Storyteller"))).await?;
    ctl(&inf1.home, &["voice", "disable", "Storyteller"]).await?;
    eventually(60, "inf2 sees it disabled", async || Ok(ctl(&inf2.home, &["voice", "show", "Storyteller"]).await?.contains("disabled"))).await?;
    ctl(&inf2.home, &["voice", "enable", "Storyteller", "--consent-self"]).await?;
    eventually(60, "inf1 sees it enabled", async || Ok(!ctl(&inf1.home, &["voice", "show", "Storyteller"]).await?.contains("disabled"))).await?;
    ctl(&inf2.home, &["voice", "rm", "Storyteller", "--yes"]).await?;
    eventually(60, "inf1 drops the voice", async || Ok(!ctl(&inf1.home, &["voice", "list"]).await?.contains("Storyteller"))).await?;
    assert!(!has_voice_files(&inf1) && !has_voice_files(&inf2), "deleted and shredded on both");

    // A voice added now, and the model node and app node: nothing of it.
    ctl(&app.home, &["voice", "--node", "inf2", "add", "Again", "--audio", clip, "--consent-self"]).await?;
    eventually(60, "inf1 holds the second voice", async || Ok(ctl(&inf1.home, &["voice", "list"]).await?.contains("Again"))).await?;
    assert!(held_types(&modl.paths.pool()).is_empty(), "the model node holds no stored voices");
    assert!(held_types(&app.paths.pool()).is_empty(), "the app node holds none either");
    assert!(!held_types(&inf1.paths.pool()).is_empty());
    assert!(!has_voice_files(&modl) && !has_voice_files(&app));

    for d in daemons {
        d.shutdown().await;
    }
    Ok(())
}
