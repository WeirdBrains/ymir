//! `ymirctl update pool` across separate daemons over Weirdnet on 127.0.0.1, each run by a
//! stand-in for its service manager (see `common/update.rs`):
//!
//! - `--check` (and `--dry-run`) reports every node and changes nothing; a node without a
//!   pinned root says it would be pinned;
//! - the update runs on every node at once: the asking node and a node with the root already
//!   pinned update, a node with no root gets the `--pin`/`--root` one first and updates, a node
//!   pinned to another root refuses (its pin is kept), and a node whose new release never serves
//!   rolls itself back. The table says so, and the exit status is 2.

use std::net::TcpListener;

use anyhow::Result;
use weirdnet_update::Timestamp;
use ymir_core::membership::Membership;
use ymir_core::update::Updater;

#[path = "common/pool.rs"]
mod pool;
#[path = "common/update.rs"]
mod update;
use pool::*;
use update::*;

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// A fixed listening port, so a node is found again where it was after it restarts.
fn fix_port(h: &Home, port: u16) {
    let p = h.home.join("node.toml");
    let t = std::fs::read_to_string(&p).unwrap();
    std::fs::write(&p, t.replace("/ip4/127.0.0.1/tcp/0", &format!("/ip4/127.0.0.1/tcp/{port}"))).unwrap();
}

async fn peer_of(h: &Home) -> Result<String> {
    let s = ymir_core::control::request(&h.paths.socket(), &ymir_core::control::ControlRequest::Status).await?.status.unwrap();
    Ok(s.network.expect("on Weirdnet").peer)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn update_pool_pins_where_missing_refuses_another_pin_and_rolls_back_alone() -> Result<()> {
    // SAFETY: set before ymirctl runs in this test (each test file is its own process).
    unsafe { std::env::set_var("YMIR_UPDATE_POOL_POLL_MS", "300") };
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let (o, other) = (org(root, 1), org(root, 2));
    let (good, broken) = (Feed::start().await, Feed::start().await);
    good.offer("90.0.0", release(root, &o, "90.0.0", false));
    broken.offer("90.0.0", release(root, &o, "90.0.0", true));

    // inf (inference and app, where ymirctl asks) and three model nodes: a (no root pinned),
    // b (pinned to another org's root), c (its 90.0.0 never serves).
    let inf_tmp = home(root, "inf", "inference,app", &[], &[])?;
    let first = Membership::create(&inf_tmp.paths.pool(), "inf")?;
    let ports: Vec<u16> = (0..4).map(|_| free_port()).collect();
    let mut model_homes = Vec::new();
    let mut addrs = Vec::new();
    for (i, name) in ["a", "b", "c"].into_iter().enumerate() {
        let h = home(root, name, "model", &[], &[name])?;
        prelink(&first, &h, name);
        fix_port(&h, ports[i + 1]);
        update_section(&h.home, if name == "c" { &broken.url } else { &good.url }, "");
        model_homes.push(h);
    }
    drop(first);
    ctl(&model_homes[1].home, &["update", "trust", "--pin", &other.pin, "--root", other.root_file.to_str().unwrap()]).await?;
    ctl(&model_homes[2].home, &["update", "trust", "--pin", &o.pin, "--root", o.root_file.to_str().unwrap()]).await?;
    let mut nodes = Vec::new();
    for h in &model_homes {
        nodes.push(Supervised::start(&h.home, "0.24.0"));
    }
    for (i, (h, n)) in model_homes.iter().zip(&nodes).enumerate() {
        eventually(60, "a model node answers", async || Ok(n.version().await.is_some())).await?;
        addrs.push(format!("/ip4/127.0.0.1/tcp/{}/p2p/{}", ports[i + 1], peer_of(h).await?));
    }
    let inf_h = home(root, "inf", "inference,app", &addrs, &[])?;
    fix_port(&inf_h, ports[0]);
    update_section(&inf_h.home, &good.url, "");
    ctl(&inf_h.home, &["update", "trust", "--pin", &o.pin, "--root", o.root_file.to_str().unwrap()]).await?;
    let inf = Supervised::start(&inf_h.home, "0.24.0");
    eventually(60, "inf answers", async || Ok(inf.version().await.is_some())).await?;
    eventually(90, "all three model nodes join", async || Ok(ctl(&inf_h.home, &["nodes"]).await?.matches("serving").count() == 3)).await?;
    let pin_args = ["--pin", o.pin.as_str(), "--root", o.root_file.to_str().unwrap()];

    // The read-only view: every node, nothing changed.
    let mut out = Vec::new();
    let mut args = vec!["update", "pool", "--check"];
    args.extend(pin_args);
    let e = ctl_with(&inf_h.home, &args, &mut out, "").await.unwrap_err();
    let out = String::from_utf8(out)?;
    assert_eq!(e.downcast_ref::<ymirctl::Exit>().map(|x| x.0), Some(ymirctl::update_cli::UPDATE_AVAILABLE), "{e:#}\n{out}");
    assert!(out.contains("checking 4 node(s)"), "{out}");
    let line = |out: &str, node: &str| {
        out.lines().find(|l| l.starts_with(&format!("{node} "))).unwrap_or_else(|| panic!("no row for {node}:\n{out}")).to_string()
    };
    assert!(line(&out, "inf").contains("update available"), "{out}");
    assert!(line(&out, "a").contains("no update root is pinned") && line(&out, "a").contains("would pin the root first"), "{out}");
    assert!(line(&out, "c").contains("update available"), "{out}");
    assert!(!Updater::open(&model_homes[0].paths, Timestamp::now())?.status().trusted, "--check pinned nothing");
    let mut args = vec!["update", "pool", "--dry-run"];
    args.extend(pin_args);
    assert!(ctl(&inf_h.home, &args).await.is_err(), "--dry-run is --check: exit status 10");
    for n in nodes.iter().chain([&inf]) {
        assert_eq!(n.version().await.as_deref(), Some("0.24.0"));
    }

    // The update, everywhere at once.
    let mut out = Vec::new();
    // Ten minutes: a node that does not serve on trial rolls itself back on its own deadline, and a loaded runner (the
    // whole workspace's tests run at once) can take longer than three minutes to report it. A run that is not loaded waits no longer.
    let mut args = vec!["update", "pool", "--timeout", "10m"];
    args.extend(pin_args);
    let e = ctl_with(&inf_h.home, &args, &mut out, "").await.unwrap_err();
    let out = String::from_utf8(out)?;
    assert_eq!(e.downcast_ref::<ymirctl::Exit>().map(|x| x.0), Some(ymirctl::update_cli::POOL_INCOMPLETE), "{e:#}\n{out}");
    assert!(out.contains("updating 4 node(s)"), "{out}");
    assert!(out.contains("[a] pinned the update root"), "live progress: {out}");
    assert!(out.contains("[c] ") && out.contains("NODE"), "{out}");
    assert!(line(&out, "inf").contains("updated") && line(&out, "inf").contains("90.0.0"), "{out}");
    assert!(line(&out, "a").contains("updated"), "{out}");
    let b = line(&out, "b");
    assert!(b.contains("failed") && b.contains("never replaced"), "{out}");
    assert!(line(&out, "c").contains("rolled back: 90.0.0 did not serve on trial; 0.24.0 runs again"), "{out}");

    // On the nodes themselves.
    assert_eq!(inf.version().await.as_deref(), Some("90.0.0"));
    assert_eq!(nodes[0].version().await.as_deref(), Some("90.0.0"));
    let a = Updater::open(&model_homes[0].paths, Timestamp::now())?.status();
    assert!(a.trusted);
    assert_eq!(nodes[1].version().await.as_deref(), Some("0.24.0"), "b took nothing");
    let pinned_b = Updater::open(&model_homes[1].paths, Timestamp::now())?.pin().map(|p| p.to_string());
    assert_eq!(pinned_b.as_deref(), Some(other.pin.as_str()), "b's pin is kept");
    eventually(60, "c serves its old version again", async || Ok(nodes[2].version().await.as_deref() == Some("0.24.0"))).await?;
    let c = Updater::open(&model_homes[2].paths, Timestamp::now())?.status();
    assert_eq!(c.bad, ["com.weirdbrains.ymir-stable-90000000"]);
    assert!(nodes[2].events().iter().any(|e| matches!(e, Event::RolledBack { .. })), "{:?}", nodes[2].events());

    inf.stop().await?;
    for n in nodes {
        n.stop().await?;
    }
    Ok(())
}
