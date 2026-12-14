//! A stand-in for a model source program (`ymir_core::model_source::external`): JSON lines on
//! stdin and stdout, protocol 1.
//!
//! It serves every file in `YMIR_MOCK_SOURCE_DIR` as the model of any reference with scheme
//! `YMIR_MOCK_SOURCE_SCHEME` (default `example`): resolve lists them with their sizes and SHA-256
//! (none with `YMIR_MOCK_SOURCE_NO_SHA=1`) and a provenance whose attestation is
//! `mock attestation for <reference>`; fetch copies them to `dest` in 4 KiB steps, a progress line
//! each. `YMIR_MOCK_SOURCE_FAULT` makes it misbehave: `not-found` (resolve answers an error),
//! `bad-bytes` (fetch flips a byte), `garbage` (a line that is not JSON), `die` (exits 3 after
//! printing to stderr), `silent` (never answers), `protocol-2` (says it speaks protocol 2),
//! `wrong-id` (answers with another id). Each request line is appended to
//! `YMIR_MOCK_SOURCE_RECORD` when set.

use std::io::{BufRead, Write};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn b64(data: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn main() {
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let dir = std::path::PathBuf::from(env("YMIR_MOCK_SOURCE_DIR").unwrap_or_else(|| ".".into()));
    let scheme = env("YMIR_MOCK_SOURCE_SCHEME").unwrap_or_else(|| "example".into());
    let fault = env("YMIR_MOCK_SOURCE_FAULT").unwrap_or_default();
    let no_sha = env("YMIR_MOCK_SOURCE_NO_SHA").is_some();
    let stdout = std::io::stdout();
    let say = |v: Value| {
        let mut o = stdout.lock();
        let _ = writeln!(o, "{v}");
        let _ = o.flush();
    };
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap_or_default()))
        .collect();
    files.sort();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if let Some(rec) = env("YMIR_MOCK_SOURCE_RECORD")
            && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(rec)
        {
            let _ = writeln!(f, "{line}");
        }
        let req: Value = serde_json::from_str(&line).unwrap_or_default();
        let id = if fault == "wrong-id" { json!(req["id"].as_u64().unwrap_or(0) + 100) } else { req["id"].clone() };
        match req["op"].as_str().unwrap_or_default() {
            "hello" => match fault.as_str() {
                "garbage" => say(json!("not an answer")),
                "die" => {
                    eprintln!("mock source: giving up on purpose");
                    std::process::exit(3);
                }
                "silent" => std::thread::sleep(std::time::Duration::from_secs(3600)),
                "protocol-2" => say(json!({"id": id, "ok": {"protocol": 2, "schemes": [scheme]}})),
                _ => say(json!({"id": id, "ok": {"protocol": 1, "schemes": [scheme]}})),
            },
            "resolve" => {
                if fault == "not-found" {
                    say(json!({"id": id, "error": {"code": "not_found", "message": "no such model here"}}));
                    continue;
                }
                let reference = req["reference"].clone();
                let list: Vec<Value> = files
                    .iter()
                    .map(|(p, b)| {
                        let mut f = json!({"path": p, "size": b.len(), "content_root": hex::encode([7u8; 32])});
                        if !no_sha {
                            f["sha256"] = json!(hex::encode(Sha256::digest(b)));
                        }
                        f
                    })
                    .collect();
                let text = req["text"].as_str().unwrap_or_default();
                say(json!({"id": id, "ok": {
                    "reference": reference,
                    "files": list,
                    "provenance": {
                        "publisher": reference["publisher"],
                        "manifest_id": "mock-manifest",
                        "version": reference["version"],
                        "attestation": b64(format!("mock attestation for {text}").as_bytes()),
                    },
                }}));
            }
            "fetch" => {
                let dest = std::path::PathBuf::from(req["dest"].as_str().unwrap_or_default());
                let total: usize = files.iter().map(|f| f.1.len()).sum();
                let mut done = 0;
                for (p, b) in &files {
                    let mut b = b.clone();
                    if fault == "bad-bytes"
                        && let Some(x) = b.last_mut()
                    {
                        *x ^= 0xff;
                    }
                    let mut out = std::fs::File::create(dest.join(p)).expect("dest is writable");
                    for c in b.chunks(4096) {
                        out.write_all(c).expect("written");
                        done += c.len();
                        say(json!({"id": id, "progress": {"done": done, "total": total}}));
                    }
                }
                say(json!({"id": id, "ok": {}}));
            }
            other => say(json!({"id": id, "error": {"code": "unsupported", "message": format!("no op {other:?}")}})),
        }
    }
}
