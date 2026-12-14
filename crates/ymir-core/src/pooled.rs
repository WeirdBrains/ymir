//! Pooled models (v0.26.0): one vLLM model served by several machines over Ray, sized,
//! started and stopped together. The group machinery is [`crate::group`] and [`crate::ray`];
//! this module holds what is new on top of it:
//!
//! - [`size_group`]: what each member reserves. vLLM's world is `tensor_parallel x
//!   pipeline_parallel` ranks, one GPU each; tensor parallelism splits every layer's weights and
//!   KV heads across its ranks and pipeline parallelism splits the layers, so each rank holds
//!   `1 / world` of the weights and of the KV cache, plus its own runtime (activations, CUDA
//!   graphs) and, for a vision model, room for the encoder. vLLM takes one
//!   `--gpu-memory-utilization` for every rank, so the share is the largest rank's need over one
//!   GPU's memory, and each member must have room for its ranks.
//! - [`link_speed`]: a member reads its private link's speed from the kernel, so a slow link is
//!   refused before NCCL crawls over it.
//! - [`check_env`]: the extra environment a pool policy may give Ray and vLLM.
//! - [`PooledStatus`] and [`GroupPart`]: what `ymirctl status`, `nodes` and `group status` show.

use serde::{Deserialize, Serialize};

use crate::vllm_reserve::{CUDA_GRAPHS, RUNTIME_BASE, RUNTIME_WEIGHT_PCT, VISION_ENCODER, utilization};

const GIB: u64 = 1 << 30;

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / GIB as f64)
}

/// `90s`, `10m`, `2h`, `1h30m`.
pub fn human_secs(secs: u64) -> String {
    match (secs / 3600, secs % 3600 / 60, secs % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, 0) => format!("{m}m"),
        (0, m, s) => format!("{m}m{s}s"),
        (h, 0, 0) => format!("{h}h"),
        (h, m, _) => format!("{h}h{m}m"),
    }
}

/// One member as the sizing sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberRoom {
    pub name: String,
    /// GPUs it gives the group.
    pub gpus: u32,
    /// Memory the group may use there (`[[inference.split.node]] memory`).
    pub memory: u64,
}

/// What the model needs in total, before it is split.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupNeed {
    pub weights: u64,
    /// The KV cache for the whole context times the sequences.
    pub kv: u64,
    pub context: u32,
    pub sequences: u32,
    pub vision: bool,
    /// `--enforce-eager`: no CUDA graphs.
    pub eager: bool,
}

/// One member's part: its ranks and what they reserve there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemberShare {
    pub name: String,
    pub ranks: u32,
    pub bytes: u64,
    pub memory: u64,
}

/// What a pooled model reserves on each rank and member.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupSizing {
    pub tp: u32,
    pub pp: u32,
    pub weights: u64,
    pub kv: u64,
    pub runtime: u64,
    pub vision: u64,
    /// One rank's total: the above.
    pub per_rank: u64,
    /// One GPU's memory, which the utilization is a share of.
    pub gpu: u64,
    pub utilization: f64,
    pub members: Vec<MemberShare>,
}

impl GroupSizing {
    /// One line for logs and `ymirctl status`.
    pub fn line(&self) -> String {
        let vision = if self.vision > 0 { format!(" + vision encoder {}", gib(self.vision)) } else { String::new() };
        let members = self
            .members
            .iter()
            .map(|m| format!("{} {} ({} rank{})", m.name, gib(m.bytes), m.ranks, if m.ranks == 1 { "" } else { "s" }))
            .collect::<Vec<_>>();
        format!(
            "tp {} x pp {}: each rank reserves {} ({:.2} of {}): weights {} + KV {} + runtime {}{vision}; {}",
            self.tp,
            self.pp,
            gib(self.per_rank),
            self.utilization,
            gib(self.gpu),
            gib(self.weights),
            gib(self.kv),
            gib(self.runtime),
            members.join(", ")
        )
    }
}

/// Splits `need` over `tp x pp` ranks on `members` (the head first; ranks fill each member's
/// GPUs in order, as Ray places vLLM's workers) with `gpu` bytes per GPU. `Err` says which member
/// lacks room, or that the world doesn't fit the GPUs.
pub fn size_group(need: &GroupNeed, tp: u32, pp: u32, members: &[MemberRoom], gpu: u64) -> Result<GroupSizing, String> {
    let world = tp.max(1) * pp.max(1);
    let gpus: u32 = members.iter().map(|m| m.gpus).sum();
    if world > gpus {
        return Err(format!("tensor_parallel {tp} x pipeline_parallel {pp} needs {world} GPUs; the group has {gpus}"));
    }
    if need.weights == 0 {
        return Err("the weights' size is unknown".into());
    }
    let w = u64::from(world);
    let weights = need.weights.div_ceil(w);
    let kv = need.kv.div_ceil(w);
    let runtime = RUNTIME_BASE + weights / 100 * RUNTIME_WEIGHT_PCT + if need.eager { 0 } else { CUDA_GRAPHS };
    let vision = if need.vision { VISION_ENCODER } else { 0 };
    let per_rank = weights + kv + runtime + vision;
    if gpu > 0 && per_rank as f64 > gpu as f64 * crate::vllm_reserve::MAX_UTILIZATION {
        return Err(format!(
            "each of the {world} ranks needs {} but a GPU has {} (at most {} of it); add members or GPUs, or a smaller context",
            gib(per_rank),
            gib(gpu),
            crate::vllm_reserve::MAX_UTILIZATION
        ));
    }
    let mut left = world;
    let mut shares = Vec::new();
    for m in members {
        let ranks = m.gpus.min(left);
        left -= ranks;
        let bytes = per_rank * u64::from(ranks);
        if bytes > m.memory {
            return Err(format!(
                "{} would hold {ranks} rank{} of {} each ({} in all) but gives the group {}",
                m.name,
                if ranks == 1 { "" } else { "s" },
                gib(per_rank),
                gib(bytes),
                gib(m.memory)
            ));
        }
        shares.push(MemberShare { name: m.name.clone(), ranks, bytes, memory: m.memory });
    }
    Ok(GroupSizing { tp, pp, weights, kv, runtime, vision, per_rank, gpu, utilization: utilization(per_rank, gpu), members: shares })
}

/// An interface's speed in Gb/s from `/sys/class/net/IFACE/speed` (Mb/s); `None` when the kernel
/// doesn't say (a virtual interface, a link that is down, not Linux). Loopback counts as fast.
pub fn link_speed(iface: &str) -> Option<f64> {
    if iface == "lo" || iface.starts_with("lo0") {
        return Some(f64::INFINITY);
    }
    if !valid_iface(iface) {
        return None;
    }
    let mbps: i64 = std::fs::read_to_string(format!("/sys/class/net/{iface}/speed")).ok()?.trim().parse().ok()?;
    (mbps > 0).then(|| mbps as f64 / 1000.0)
}

/// Whether `iface` exists on this machine.
pub fn iface_exists(iface: &str) -> bool {
    valid_iface(iface) && (std::path::Path::new("/sys/class/net").join(iface).exists() || crate::ray::iface_names().iter().any(|n| n == iface))
}

/// An interface name: 1 to 15 characters of letters, digits, `.`, `_`, `-`, `@`.
pub fn valid_iface(s: &str) -> bool {
    !s.is_empty() && s.len() <= 15 && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '@'))
}

/// `NCCL_IB_HCA`'s value: RDMA device names (with an optional `:port`), comma-separated, with
/// NCCL's optional `^` (exclude) or `=` (exact) prefix.
pub fn valid_hca(s: &str) -> bool {
    let body = s.strip_prefix('^').or_else(|| s.strip_prefix('=')).unwrap_or(s);
    !body.is_empty() && body.split(',').all(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':' | '.')))
}

/// Prefixes the extra Ray and vLLM environment may use.
pub const ENV_PREFIXES: &[&str] = &["NCCL_", "GLOO_", "UCX_", "TORCH_", "CUDA_"];

/// Checks a pool policy's `env`: known prefixes only, and nothing Ymir sets itself (the link
/// binding and the API key stay Ymir's).
pub fn check_env<'a>(env: impl IntoIterator<Item = (&'a String, &'a String)>) -> Result<(), String> {
    const OWN: &[&str] = &["NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"];
    for (k, v) in env {
        if !ENV_PREFIXES.iter().any(|p| k.starts_with(p)) || !k.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') {
            return Err(format!("env `{k}` is not an NCCL_, GLOO_, UCX_, TORCH_ or CUDA_ setting"));
        }
        if OWN.contains(&k.as_str()) {
            return Err(format!("env `{k}` is set by Ymir from the link (use `interface`)"));
        }
        if v.contains('\0') || v.contains('\n') {
            return Err(format!("env `{k}` has a newline or NUL"));
        }
    }
    Ok(())
}

/// A pooled model as the inference node sees it (`ymirctl status`, `group status`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PooledStatus {
    pub model: String,
    pub backend: String,
    /// `stopped`, `starting` or `up`.
    pub state: String,
    /// The head (leader): the configured one, or the one the group runs on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    /// The members it runs on (up), else the configured nodes.
    #[serde(default)]
    pub members: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp: Option<u32>,
    pub on_demand: bool,
    /// How long it stays up with no request; absent when it stays up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_warm_secs: Option<u64>,
    /// Seconds until it stops, while it is up with no request in flight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_in_secs: Option<u64>,
    /// Requests in flight now.
    #[serde(default)]
    pub in_flight: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_ms: Option<u64>,
    /// Why it last went down by itself (a lost member, idle), when it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_stop: Option<String>,
    /// Device names (from the roster) of the head and members that are peer ids, for display;
    /// `head` and `members` keep the ids. Since 0.26.1.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub names: std::collections::BTreeMap<String, String>,
}

impl PooledStatus {
    /// How to show a head or member: its device name when known (`Ymir on spark-2` is `spark-2`), else as is.
    pub fn display<'a>(&'a self, node: &'a str) -> &'a str {
        self.names.get(node).map(|l| l.strip_prefix("Ymir on ").unwrap_or(l)).filter(|l| !l.is_empty()).unwrap_or(node)
    }

    /// Fills [`PooledStatus::names`] for the head and members found in `labels` (peer id to label).
    pub fn name_nodes(&mut self, labels: &std::collections::HashMap<String, String>) {
        for n in self.head.iter().chain(self.members.iter()) {
            if let Some(l) = labels.get(n).filter(|l| !l.is_empty()) {
                self.names.insert(n.clone(), l.clone());
            }
        }
    }
}

/// This node's part of a group (`ymirctl status` on a member).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupPart {
    pub group: String,
    pub model: Option<String>,
    /// `head` or `member`.
    pub role: String,
    /// The processes running here (`ray-head`, `leader`, `ray-worker`, ...).
    pub processes: Vec<String>,
    pub alive: bool,
    /// The interface NCCL and Gloo use here, and its speed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gbps: Option<f64>,
    /// The head's sizing line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reservation: Option<String>,
    /// Still starting here (no processes listed yet). Since 0.26.1.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub starting: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_nodes_show_by_device_name() {
        let mut p: PooledStatus = serde_json::from_value(serde_json::json!({
            "model": "big", "backend": "vllm-ray", "state": "stopped", "head": "spark-1",
            "members": ["spark-1", "12D3KooWpeer"], "on_demand": true
        }))
        .unwrap();
        assert!(p.names.is_empty(), "older daemons send none");
        let labels = std::collections::HashMap::from([("12D3KooWpeer".to_string(), "Ymir on spark-2".to_string()), ("x".into(), "y".into())]);
        p.name_nodes(&labels);
        assert_eq!(p.names.len(), 1);
        assert_eq!((p.display("spark-1"), p.display("12D3KooWpeer")), ("spark-1", "spark-2"));
        let back: serde_json::Value = serde_json::to_value(&p).unwrap();
        assert_eq!(back["members"][1], "12D3KooWpeer", "ids stay ids");
    }

    fn room(name: &str, gpus: u32, gib_: u64) -> MemberRoom {
        MemberRoom { name: name.into(), gpus, memory: gib_ * GIB }
    }

    /// A 235B-A22B MoE at 4-bit (about 125 GB, 116 GiB of weights) at 32768 tokens x 4 sequences
    /// across two DGX Sparks (one GPU of about 119.7 GiB each, the group may use 115 GiB of each).
    #[test]
    fn two_sparks_split_a_big_model_evenly() {
        let need = GroupNeed { weights: 116 * GIB, kv: 24 * GIB, context: 32768, sequences: 4, vision: false, eager: false };
        let gpu = 119 * GIB + GIB * 7 / 10;
        let s = size_group(&need, 2, 1, &[room("spark-1", 1, 115), room("spark-2", 1, 115)], gpu).unwrap();
        assert_eq!(s.weights, 58 * GIB);
        assert_eq!(s.kv, 12 * GIB);
        // 1 GiB base + 5% of the rank's weights + 1 GiB of CUDA graphs.
        assert_eq!(s.runtime, GIB + s.weights / 100 * 5 + GIB);
        assert_eq!(s.per_rank, s.weights + s.kv + s.runtime);
        assert_eq!(s.members.iter().map(|m| (m.name.as_str(), m.ranks)).collect::<Vec<_>>(), [("spark-1", 1), ("spark-2", 1)]);
        assert_eq!(s.utilization, 0.63, "74.9 GiB of 119.7");
        // tp 1 x pp 2 splits the same way.
        let p = size_group(&need, 1, 2, &[room("spark-1", 1, 115), room("spark-2", 1, 115)], gpu).unwrap();
        assert_eq!(p.per_rank, s.per_rank);
        assert!(s.line().contains("tp 2 x pp 1"), "{}", s.line());
    }

    #[test]
    fn the_same_model_does_not_fit_one_spark_or_a_short_member() {
        let need = GroupNeed { weights: 116 * GIB, kv: 24 * GIB, context: 32768, sequences: 4, vision: false, eager: false };
        let gpu = 119 * GIB;
        let e = size_group(&need, 1, 1, &[room("spark-1", 1, 115), room("spark-2", 1, 115)], gpu).unwrap_err();
        assert!(e.contains("each of the 1 ranks needs"), "{e}");
        let e = size_group(&need, 2, 1, &[room("spark-1", 1, 115), room("spark-2", 1, 60)], gpu).unwrap_err();
        assert!(e.starts_with("spark-2 would hold 1 rank"), "{e}");
        let e = size_group(&need, 2, 2, &[room("spark-1", 1, 115), room("spark-2", 1, 115)], gpu).unwrap_err();
        assert!(e.contains("needs 4 GPUs; the group has 2"), "{e}");
        assert!(size_group(&GroupNeed { weights: 0, ..need }, 2, 1, &[room("a", 1, 115), room("b", 1, 115)], gpu).is_err());
    }

    #[test]
    fn ranks_fill_each_members_gpus_in_order_and_vision_and_eager_count() {
        let need = GroupNeed { weights: 80 * GIB, kv: 16 * GIB, context: 8192, sequences: 1, vision: true, eager: true };
        let s = size_group(&need, 2, 2, &[room("head", 2, 80), room("a", 1, 40), room("b", 4, 40)], 48 * GIB).unwrap();
        assert_eq!(s.members.iter().map(|m| m.ranks).collect::<Vec<_>>(), [2, 1, 1]);
        assert_eq!(s.vision, VISION_ENCODER);
        assert_eq!(s.runtime, GIB + 20 * GIB / 100 * 5, "no CUDA graphs with --enforce-eager");
        assert_eq!(s.members[0].bytes, 2 * s.per_rank);
    }

    #[test]
    fn env_is_held_to_nccl_and_friends_and_hca_and_iface_names_are_checked() {
        let ok: std::collections::BTreeMap<String, String> =
            [("NCCL_DEBUG".into(), "INFO".into()), ("UCX_NET_DEVICES".into(), "enp1s0f1np1".into())].into();
        assert!(check_env(&ok).is_ok());
        for bad in ["LD_PRELOAD", "VLLM_API_KEY", "PATH", "NCCL_SOCKET_IFNAME", "nccl_debug"] {
            let m: std::collections::BTreeMap<String, String> = [(bad.to_string(), "x".to_string())].into();
            assert!(check_env(&m).is_err(), "{bad}");
        }
        assert!(valid_hca("rocep1s0f1,roceP2p1s0f1") && valid_hca("=mlx5_0:1") && valid_hca("^mlx5_1"));
        assert!(!valid_hca("") && !valid_hca("a b") && !valid_hca("x;rm"));
        assert!(valid_iface("enp1s0f1np1") && !valid_iface("../../etc") && !valid_iface("a-very-long-interface-name"));
        assert_eq!(link_speed("lo"), Some(f64::INFINITY));
        assert_eq!(link_speed("../x"), None);
        assert_eq!((human_secs(600).as_str(), human_secs(45).as_str(), human_secs(5400).as_str()), ("10m", "45s", "1h30m"));
    }
}
