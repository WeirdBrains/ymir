//! A speaker on a model-only node, reached through another node's inference role (a report from
//! 0.24.0: kokoro-82m showed as `chat` in the merged catalog and speech was refused). The model
//! node's capability record carries `capabilities.speak`; the inference node's merged catalog
//! gives it purpose `speak`; `/v1/audio/speech` on that node's bridge speaks with it while it
//! is still cold (loading it on the model node), and so does `ymirctl speak`. Separate
//! `ymird`s over Weirdnet on 127.0.0.1 with the mock engine.

use anyhow::Result;
use serde_json::json;
use ymir_core::control::{self, ControlRequest};
use ymir_core::membership::Membership;

#[path = "common/pool.rs"]
mod pool;
use pool::*;

/// Adds a speaker (`tts`, the mock engine with its projector) to a model node's home.
fn add_speaker(h: &Home, root: &std::path::Path) -> Result<()> {
    let models = root.join("models");
    std::fs::create_dir_all(&models)?;
    std::fs::write(models.join("tts.gguf"), b"GGUF mock")?;
    std::fs::write(models.join("mmproj-tts.gguf"), b"GGUF mock projector")?;
    let p = h.home.join("node.toml");
    let t = std::fs::read_to_string(&p)?;
    let speaker = "[[model.local]]\nid = \"tts\"\nrole = \"speak\"\nfile = \"tts.gguf\"\nmmproj = \"mmproj-tts.gguf\"\nargs = [\"--mock-voices\", \"af_heart,am_adam\"]\n";
    let t = t.replacen("[inference.alerts]", &format!("{speaker}[inference.alerts]"), 1);
    std::fs::write(&p, t)?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_speaker_on_a_model_only_node_is_a_speaker_in_the_pool() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let inf_tmp = home(root, "inf", "inference,app", &[], &[])?;
    let first = Membership::create(&inf_tmp.paths.pool(), "inf")?;
    let ms_h = home(root, "ms", "model", &[], &[])?;
    add_speaker(&ms_h, root)?;
    prelink(&first, &ms_h, "ms");
    drop(first);
    let ms = start(&ms_h).await?;
    let inf_h = home(root, "inf", "inference,app", &[addr(&ms_h).await?], &[])?;
    let inf = start(&inf_h).await?;

    // The model node's own view: a speaker.
    let own = control::request(&ms_h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
    let m = own.models.iter().find(|m| m.id == "tts").expect("tts on the model node");
    assert_eq!(m.purpose, "speak", "{m:?}");

    // The inference node's merged catalog, from the model node's capability record.
    eventually(60, "tts is in the inference node's catalog as a speaker", async || {
        let s = control::request(&inf_h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
        Ok(s.models.iter().any(|m| m.id == "tts" && m.purpose == "speak"))
    })
    .await?;
    let s = control::request(&inf_h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
    assert!(s.models.iter().filter(|m| m.id == "tts").all(|m| m.purpose == "speak"), "{:?}", s.models);

    // Cold (never loaded, so its voices aren't known yet), it speaks through that node's bridge
    // with a preset voice: the bridge leaves the voice to the node (weirdnet-agent 0.5.12),
    // which loads it first.
    let (http, url, token) = bridge(&inf, &inf_h);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let r = http
            .post(format!("{url}/audio/speech"))
            .bearer_auth(&token)
            .json(&json!({"model": "tts", "input": "Hello there.", "voice": "af_heart", "response_format": "wav"}))
            .send()
            .await?;
        let status = r.status();
        let body = r.bytes().await?;
        if status == 200 {
            assert!(body.starts_with(b"RIFF"), "a WAV file");
            break;
        }
        let last = format!("{status}: {}", String::from_utf8_lossy(&body));
        assert!(!last.contains("does not speak"), "refused as a non-speaker: {last}");
        assert!(!last.contains("no preset voices"), "the voice was refused before the speaker loaded: {last}");
        if std::time::Instant::now() > deadline {
            let s = control::request(&inf_h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
            let o = control::request(&ms_h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
            panic!(
                "no speech: {last}\ninference: {:?}\nmodel node: {:?}",
                s.models.iter().filter(|m| m.id == "tts").collect::<Vec<_>>(),
                o.models.iter().filter(|m| m.id == "tts").collect::<Vec<_>>()
            );
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    // A voice the engine doesn't have is still refused, by the node, naming what it has.
    let r =
        http.post(format!("{url}/audio/speech")).bearer_auth(&token).json(&json!({"model": "tts", "input": "Hi.", "voice": "nobody"})).send().await?;
    let (status, body) = (r.status(), r.text().await?);
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("nobody") && body.contains("af_heart"), "{body}");

    // `ymirctl speak` on the inference node.
    let o = ymirctl::speak::Options {
        text: Some(ymirctl::speak::Text::Plain("Hello from the model node.".into())),
        model: Some("tts".into()),
        voice: Some(weirdnet_agent::remote::infer::v2::Voice::preset("af_heart")),
        voices: Vec::new(),
        stored: None,
        node: None,
        instructions: None,
        language: None,
        speed: None,
        seed: None,
        format: ymirctl::speak::OutFormat::Wav,
        chunk: ymirctl::speak::Chunking::Auto,
        pause_ms: 300,
        crossfade_ms: 10,
    };
    let out = ymirctl::speak::speak(&inf_h.paths.socket(), &o, None, &mut |_| {}).await?;
    assert_eq!(out.model, "tts");
    assert!(out.audio.starts_with(b"RIFF") && out.audio.len() > 44, "a WAV file");

    // Loaded there: the voices its engine reported reach the inference node's catalog.
    eventually(30, "the model node's voices reach the inference node", async || {
        let s = control::request(&inf_h.paths.socket(), &ControlRequest::Status).await?.status.unwrap();
        Ok(s.models
            .iter()
            .any(|m| m.id == "tts" && m.speech.as_ref().and_then(|p| p.presets.as_ref()).is_some_and(|p| p.iter().any(|v| v == "af_heart"))))
    })
    .await?;

    inf.shutdown().await;
    ms.shutdown().await;
    Ok(())
}
