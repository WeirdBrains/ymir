//! A training job's hardware needs (training plan P3b): what a node needs free to carry a job
//! on, estimated when the job is posted (or given with `--needs-gpu-mb`/`--needs-disk-mb`), and
//! checked before a node claims it, so a job only lands where it can run.
//!
//! The estimate is deliberately on the high side for the pinned trainer, upstream llama.cpp's
//! `llama-finetune`, which trains every weight of an F32 GGUF:
//!
//! - GPU memory: the weights, their gradients and AdamW's two moments, so four times the file
//!   that is trained, plus a quarter on top for activations and the compute graph, plus 1 GiB.
//! - Disk, under the train work directory: the full fine-tuned model, the newest checkpoint (a
//!   copy of the model so far) and a fetched checkpoint to resume from, so three times the file,
//!   plus the dataset twice (its bundle and the rendered text) and 1 GiB.
//!
//! What a node has: free GPU memory as the context planner measures it (`nvidia-smi` on a
//! discrete NVIDIA GPU, `MemAvailable` on unified memory), counting what a reservation would free:
//! while any of the node's models is loaded, at least the memory budget its models share, since
//! reserving unloads them. Free disk is the work directory's file system. A figure a node can't
//! measure (no probe for its GPU, or not a unix file system) is not checked.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::train::Hyper;
use crate::train_job::Needs;

const MIB: u64 = 1 << 20;
/// What the estimate adds on top for the runtime itself.
const SLACK_MB: u64 = 1024;

/// The estimate for training a GGUF of `model_bytes` on a dataset of `dataset_bytes`, with
/// `given`'s figures taking the place of the estimate's.
pub fn estimate(model_bytes: u64, dataset_bytes: u64, _hyper: &Hyper, given: &Needs) -> Needs {
    let mb = |b: u64| b.div_ceil(MIB);
    let gpu = mb(model_bytes.saturating_mul(4)).saturating_mul(5).div_ceil(4).saturating_add(SLACK_MB);
    let disk = mb(model_bytes.saturating_mul(3)).saturating_add(mb(dataset_bytes.saturating_mul(2))).saturating_add(SLACK_MB);
    Needs { gpu_mem_mb: given.gpu_mem_mb.or(Some(gpu)), disk_mb: given.disk_mb.or(Some(disk)) }
}

/// What a node has free for a run, in MiB; `None`: not measured here (not checked).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capacity {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_mem_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_mb: Option<u64>,
}

/// Whether `have` covers `needs`; else what it lacks, in words.
pub fn check(needs: &Needs, have: &Capacity) -> Result<(), String> {
    let mut short = Vec::new();
    if let (Some(n), Some(h)) = (needs.gpu_mem_mb, have.gpu_mem_mb)
        && h < n
    {
        short.push(format!("{n} MiB of GPU memory (this node has {h} MiB free once its models are unloaded)"));
    }
    if let (Some(n), Some(h)) = (needs.disk_mb, have.disk_mb)
        && h < n
    {
        short.push(format!("{n} MiB of disk for its work (this node has {h} MiB free there)"));
    }
    if short.is_empty() { Ok(()) } else { Err(format!("the job needs {}", short.join(" and "))) }
}

/// GPU memory a run would have once a reservation unloads this node's models: `free` now, or
/// while models are loaded at least `pool` (the budget they share), in bytes.
pub fn gpu_after_unload(free: Option<u64>, pool: u64, models_loaded: bool) -> Option<u64> {
    free.map(|f| if models_loaded { f.max(pool) } else { f })
}

/// Free space on the file system that holds `path` (or its nearest existing parent), in MiB.
pub fn disk_free_mb(path: &Path) -> Option<u64> {
    let mut p = path;
    while !p.exists() {
        p = p.parent()?;
    }
    free_bytes(p).map(|b| b / MIB)
}

#[cfg(unix)]
fn free_bytes(p: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a NUL-terminated path and `s` a statvfs to fill.
    let r = unsafe { libc::statvfs(c.as_ptr(), &mut s) };
    #[allow(clippy::unnecessary_cast)]
    (r == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
}

#[cfg(not(unix))]
fn free_bytes(_p: &Path) -> Option<u64> {
    None
}

/// This box's capacity measured by the CLI itself (no `ymird` runs here, so no model is loaded).
pub fn measure_local(paths: &crate::Paths, cfg: &crate::NodeConfig) -> Capacity {
    use crate::ctxplan::MemProbe as _;
    let hw = weirdnet_model::hw::detect();
    let budget = weirdnet_model::hw::budget(
        &hw,
        weirdnet_model::hw::parse_size(&cfg.model.memory_budget),
        cfg.model.reserve.as_deref().and_then(weirdnet_model::hw::parse_size),
    );
    let free = crate::ctxplan::SystemProbe::new(&hw, &budget).free_bytes();
    Capacity { gpu_mem_mb: gpu_after_unload(free, budget.pool_bytes, false).map(|b| b / MIB), disk_mb: disk_free_mb(&cfg.train.work_dir(paths)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_estimate_is_four_times_the_weights_plus_a_quarter_and_given_figures_win() {
        let gib = 1u64 << 30;
        let n = estimate(2 * gib, 10 * MIB, &Hyper::default(), &Needs::default());
        // 8 GiB of weights, gradients and moments, +25 %, +1 GiB.
        assert_eq!(n.gpu_mem_mb, Some(8 * 1024 * 5 / 4 + 1024));
        // Three copies of the model, the dataset twice, +1 GiB.
        assert_eq!(n.disk_mb, Some(6 * 1024 + 20 + 1024));
        let given = Needs { gpu_mem_mb: Some(1), disk_mb: None };
        let n = estimate(2 * gib, 0, &Hyper::default(), &given);
        assert_eq!(n.gpu_mem_mb, Some(1));
        assert_eq!(n.disk_mb, Some(6 * 1024 + 1024));
    }

    #[test]
    fn a_node_short_of_either_figure_is_refused_and_unmeasured_ones_pass() {
        let needs = Needs { gpu_mem_mb: Some(10_000), disk_mb: Some(5_000) };
        assert!(check(&needs, &Capacity { gpu_mem_mb: Some(12_000), disk_mb: Some(5_000) }).is_ok());
        let e = check(&needs, &Capacity { gpu_mem_mb: Some(8_000), disk_mb: Some(1_000) }).unwrap_err();
        assert!(e.contains("10000 MiB of GPU memory") && e.contains("8000 MiB free") && e.contains("5000 MiB of disk"), "{e}");
        assert!(check(&needs, &Capacity::default()).is_ok(), "nothing measured, nothing checked");
        assert!(check(&Needs::default(), &Capacity { gpu_mem_mb: Some(0), disk_mb: Some(0) }).is_ok());
    }

    #[test]
    fn loaded_models_count_as_free_once_a_reservation_unloads_them() {
        assert_eq!(gpu_after_unload(Some(2), 10, true), Some(10));
        assert_eq!(gpu_after_unload(Some(12), 10, true), Some(12));
        assert_eq!(gpu_after_unload(Some(2), 10, false), Some(2));
        assert_eq!(gpu_after_unload(None, 10, true), None);
    }

    #[cfg(unix)]
    #[test]
    fn free_disk_is_measured_on_the_nearest_existing_parent() {
        let d = tempfile::tempdir().unwrap();
        assert!(disk_free_mb(&d.path().join("not/yet/made")).is_some());
    }
}
