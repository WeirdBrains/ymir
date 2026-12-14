//! `ymirctl nodes` on an inference node: model nodes by their device names (with peer ids),
//! and a device that announces the model role but refuses this node (its `[model] callers`
//! leaves it out) listed with why, instead of missing silently.

use anyhow::Result;
use ymir_core::membership::Membership;

#[path = "common/pool.rs"]
mod pool;
use pool::*;

async fn peer_and_addr(h: &Home) -> Result<(String, String)> {
    let s = ymir_core::control::request(&h.paths.socket(), &ymir_core::control::ControlRequest::Status).await?.status.unwrap();
    let n = s.network.expect("on Weirdnet");
    let a = n.listening.iter().find(|a| a.starts_with("/ip4/127.0.0.1/tcp/")).expect("a loopback listener").clone();
    Ok((n.peer.clone(), format!("{a}/p2p/{}", n.peer)))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nodes_shows_names_and_the_nodes_that_refuse_this_one() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let inf_tmp = home(root, "inf", "inference", &[], &[])?;
    let first = Membership::create(&inf_tmp.paths.pool(), "inf")?;
    let (open_h, closed_h, other_h) =
        (home(root, "spark-1", "model", &[], &["alpha"])?, home(root, "spark-2", "model", &[], &["beta"])?, home(root, "other", "app", &[], &[])?);
    prelink(&first, &open_h, "spark-1");
    prelink(&first, &closed_h, "spark-2");
    let other_peer = prelink(&first, &other_h, "other").peer_id().to_string();
    drop(first);
    // spark-2 takes callers from another device only, as spark-1/spark-2 did with `[model] callers = [spark-1]`.
    let toml = std::fs::read_to_string(closed_h.paths.config())?;
    std::fs::write(closed_h.paths.config(), toml.replace("[model]\n", &format!("[model]\ncallers = [\"{other_peer}\"]\n")))?;

    let open = start(&open_h).await?;
    let closed = start(&closed_h).await?;
    let ((p_open, a_open), (p_closed, a_closed)) = (peer_and_addr(&open_h).await?, peer_and_addr(&closed_h).await?);
    let inf_h = home(root, "inf", "inference", &[a_open, a_closed], &[])?;
    let inf = start(&inf_h).await?;

    eventually(60, "spark-1 joins and spark-2 is listed as not used", async || {
        let n = ctl(&inf_h.home, &["nodes"]).await?;
        Ok(n.contains("serving") && n.contains("not used"))
    })
    .await?;
    let nodes = ctl(&inf_h.home, &["nodes"]).await?;
    assert!(nodes.lines().any(|l| l.trim_start().starts_with("spark-1 ") && l.contains("serving") && l.ends_with(&p_open)), "{nodes}");
    let refused = nodes.lines().find(|l| l.trim_start().starts_with("spark-2 ")).unwrap_or_else(|| panic!("{nodes}"));
    assert!(refused.contains("not used: it refuses this node: its [model] callers doesn't list this node's peer id"), "{nodes}");
    assert!(refused.ends_with(&p_closed), "{nodes}");
    let st = ymir_core::control::request(&inf_h.paths.socket(), &ymir_core::control::ControlRequest::Status).await?.status.unwrap();
    assert_eq!(st.unjoined.len(), 1);
    assert_eq!((st.unjoined[0].label.as_deref(), st.nodes[0].label.as_deref()), (Some("spark-2"), Some("spark-1")));

    inf.shutdown().await;
    open.shutdown().await;
    closed.shutdown().await;
    Ok(())
}
