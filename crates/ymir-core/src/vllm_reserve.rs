//! How much memory a vLLM model reserves: sized for that model, never vLLM's fraction of the
//! machine.
//!
//! vLLM pre-allocates `--gpu-memory-utilization` of the GPU's total memory (0.9 by default) at
//! start, whatever the model needs: on a 128 GB unified-memory node an 8B vision model took
//! 111 GB. Ymir instead adds up what this model needs and passes that share:
//!
//! - its weights (the safetensors in its folder, or what `ymirctl models pull` recorded);
//! - the KV cache for its context times its concurrent sequences (`--max-num-seqs`, else the
//!   model's `slots`, else 1), in the cache's dtype (`--kv-cache-dtype`); an embedding model
//!   has no chat context and gets [`FIXED_KV`], a transcriber [`TRANSCRIBER_KV`] and [`AUDIO_ENCODER`];
//! - runtime headroom: [`RUNTIME_BASE`] plus [`RUNTIME_WEIGHT_PCT`] of the weights for
//!   activations, the sampler and the allocator, plus [`CUDA_GRAPHS`] unless `--enforce-eager`;
//! - for a model that reads images or video, [`VISION_ENCODER`] for the vision encoder's
//!   activations on the largest input vLLM profiles with.
//!
//! The total over the node's GPU memory (unified memory on Spark-class machines), rounded up to
//! the next hundredth, is the utilization (at most [`MAX_UTILIZATION`]). A model whose size can't
//! be read is not started: there is no fallback to vLLM's default. `gpu_memory_utilization` on
//! the model (or `--gpu-memory-utilization` in its `args`) overrides the sizing.

use std::path::Path;

use anyhow::{Result, bail};
use weirdnet_backends::{EngineKind, ModelLaunch};

use crate::kvfit::{self, Resolved, arg_value, strip_arg};

const GIB: u64 = 1 << 30;
/// Activations, the sampler and allocator slack every model has.
pub const RUNTIME_BASE: u64 = GIB;
/// Activation headroom that grows with the model, in percent of the weights.
pub const RUNTIME_WEIGHT_PCT: u64 = 5;
/// CUDA graphs captured at start (none with `--enforce-eager`).
pub const CUDA_GRAPHS: u64 = GIB;
/// The vision encoder's activations on the largest image or clip vLLM profiles.
pub const VISION_ENCODER: u64 = 3 * GIB;
/// The KV cache and buffers of an embedding model, which has no chat context to size for.
pub const FIXED_KV: u64 = GIB;
/// The KV cache of a transcriber: its audio and text for [`crate::kvfit::TRANSCRIBER_CONTEXT`]
/// tokens (about 1 GiB for Qwen3-ASR-1.7B), a few requests, and vLLM's profiling buffers. One
/// GiB was too little: Qwen3-ASR-1.7B on a GB10 needed about 0.12 of the node (2026-12-01).
pub const TRANSCRIBER_KV: u64 = 4 * GIB;
/// The audio encoder's activations on the longest clip vLLM profiles with.
pub const AUDIO_ENCODER: u64 = 3 * GIB;
/// The most Ymir asks vLLM for: the rest stays for the OS and the CUDA context.
pub const MAX_UTILIZATION: f64 = 0.95;
/// The vLLM flags for the utilization.
pub const UTIL_FLAGS: &[&str] = &["--gpu-memory-utilization", "--gpu_memory_utilization"];

/// What a vLLM model reserves, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Reservation {
    pub weights: u64,
    pub kv: u64,
    pub context: u32,
    pub sequences: u32,
    pub runtime: u64,
    pub vision: u64,
    /// The sum of the above (sized), or the override's share of `pool`.
    pub total: u64,
    /// The node's GPU memory the utilization is a share of.
    pub pool: u64,
    pub utilization: f64,
    /// Set by `gpu_memory_utilization` or `--gpu-memory-utilization` rather than sized.
    pub overridden: bool,
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / GIB as f64)
}

impl Reservation {
    /// One line for logs and `ymirctl status`.
    pub fn line(&self) -> String {
        if self.overridden {
            return format!("reserves {} ({:.2} of {}, set by gpu_memory_utilization)", gib(self.total), self.utilization, gib(self.pool));
        }
        let encoder = if self.context == 0 { "audio encoder" } else { "vision encoder" };
        let vision = if self.vision > 0 { format!(" + {encoder} {}", gib(self.vision)) } else { String::new() };
        let kv = if self.context == 0 {
            format!("{} (no chat context)", gib(self.kv))
        } else {
            format!("{} ({} tokens x {} seq)", gib(self.kv), self.context, self.sequences)
        };
        format!(
            "reserves {} ({:.2} of {}): weights {} + KV {kv} + runtime {}{vision}",
            gib(self.total),
            self.utilization,
            gib(self.pool),
            gib(self.weights),
            gib(self.runtime),
        )
    }
}

/// The utilization for `bytes` of `pool`: rounded up to a hundredth, between 0.01 and
/// [`MAX_UTILIZATION`].
pub fn utilization(bytes: u64, pool: u64) -> f64 {
    if pool == 0 {
        return MAX_UTILIZATION;
    }
    let hundredths = (u128::from(bytes) * 100).div_ceil(u128::from(pool)).max(1);
    (hundredths as f64 / 100.0).min(MAX_UTILIZATION)
}

/// Whether `l` reads images or video (its encoder needs room): marked `video`, or a local
/// folder with an image processor (`preprocessor_config.json`).
pub fn reads_images(l: &ModelLaunch) -> bool {
    l.video || l.capabilities().vision || Path::new(&l.source).join("preprocessor_config.json").is_file()
}

fn runtime_of(l: &ModelLaunch, weights: u64) -> u64 {
    let eager = l.extra_args.iter().any(|a| a == "--enforce-eager");
    RUNTIME_BASE + weights / 100 * RUNTIME_WEIGHT_PCT + if eager { 0 } else { CUDA_GRAPHS }
}

fn total_fits(l: &ModelLaunch, total: u64, pool: u64) -> Result<()> {
    if pool > 0 && total as f64 > pool as f64 * MAX_UTILIZATION {
        bail!("{} needs {} but the node has {} (at most {MAX_UTILIZATION} of it for one model)", l.id, gib(total), gib(pool));
    }
    Ok(())
}

/// Sizes a transcriber or embedding model (no chat context): its weights and the runtime, plus
/// [`FIXED_KV`] for an embedding model, or [`TRANSCRIBER_KV`] and the [`AUDIO_ENCODER`] for a
/// transcriber (reported in `vision`, the encoder's share).
pub fn size_fixed(l: &ModelLaunch, weights: u64, pool: u64) -> Result<Reservation> {
    if weights == 0 {
        bail!("the weights' size for {} is unknown", l.source);
    }
    let runtime = runtime_of(l, weights);
    let (kv, encoder) = if l.transcribe { (TRANSCRIBER_KV, AUDIO_ENCODER) } else { (FIXED_KV, 0) };
    let total = weights + kv + runtime + encoder;
    total_fits(l, total, pool)?;
    Ok(Reservation {
        weights,
        kv,
        context: 0,
        sequences: 0,
        runtime,
        vision: encoder,
        total,
        pool,
        utilization: utilization(total, pool),
        overridden: false,
    })
}

/// Sizes `l` (a vLLM launch with its context planned) from its resolved shape and weights.
pub fn size(l: &ModelLaunch, r: &Resolved, pool: u64) -> Result<Reservation> {
    let Some(context) = l.context.filter(|c| *c > 0) else {
        bail!("{} has no context to size its KV cache for; set `context`", l.id);
    };
    let sequences = arg_value(&l.extra_args, &["--max-num-seqs", "--max_num_seqs"])
        .and_then(|v| v.parse::<u32>().ok())
        .or(l.slots)
        .filter(|n| *n > 0)
        .unwrap_or(1);
    let cache = kvfit::cache_type(EngineKind::Vllm, &l.extra_args);
    let tokens = u64::from(context) * u64::from(sequences);
    let kv = r.shape.kv_bytes(tokens, u64::from(sequences), cache);
    let runtime = runtime_of(l, r.weights);
    let vision = if reads_images(l) { VISION_ENCODER } else { 0 };
    let total = r.weights + kv + runtime + vision;
    total_fits(l, total, pool)?;
    Ok(Reservation {
        weights: r.weights,
        kv,
        context,
        sequences,
        runtime,
        vision,
        total,
        pool,
        utilization: utilization(total, pool),
        overridden: false,
    })
}

/// The operator's share for `l`, if any: `gpu_memory_utilization` from node.toml, else
/// `--gpu-memory-utilization` in its `args`.
pub fn override_of(l: &ModelLaunch, configured: Option<f64>) -> Option<f64> {
    configured.or_else(|| arg_value(&l.extra_args, UTIL_FLAGS).and_then(|v| v.parse::<f64>().ok())).filter(|u| *u > 0.0 && *u <= 1.0)
}

/// The node's vLLM sizing: the operator's overrides (read once, before Ymir sets any flag) and
/// the reservation each model got, for `ymirctl status`. Shared by the daemon (at start) and the
/// context planner (which re-sizes a model whose context it changes).
#[derive(Debug, Default)]
pub struct VllmSizing {
    pool: u64,
    models_dir: std::path::PathBuf,
    overrides: std::collections::HashMap<String, f64>,
    current: std::sync::Mutex<std::collections::HashMap<String, Reservation>>,
}

impl VllmSizing {
    /// `configured`: each model's `gpu_memory_utilization` from node.toml.
    pub fn new(launches: &[ModelLaunch], configured: &std::collections::HashMap<String, f64>, pool: u64, models_dir: &Path) -> Self {
        let overrides =
            launches.iter().filter(|l| sized_here(l)).filter_map(|l| Some((l.id.clone(), override_of(l, configured.get(&l.id).copied())?))).collect();
        Self { pool, models_dir: models_dir.to_path_buf(), overrides, current: Default::default() }
    }

    /// The operator's share for `id`, if set.
    pub fn override_for(&self, id: &str) -> Option<f64> {
        self.overrides.get(id).copied()
    }

    /// The most of the node `id`'s context may be planned into: its override, else
    /// [`MAX_UTILIZATION`].
    pub fn cap_for(&self, id: &str) -> f64 {
        self.override_for(id).unwrap_or(MAX_UTILIZATION)
    }

    /// Sets `--gpu-memory-utilization` on `l` (a vLLM launch Ymir starts, its context planned):
    /// the override when there is one, else the sized share, and keeps the reservation. `Err`
    /// when it can't be sized: the launch must not start (there is no fallback to vLLM's
    /// default).
    pub fn apply(&self, l: &mut ModelLaunch) -> Result<Reservation> {
        let r = match self.override_for(&l.id) {
            Some(u) => Reservation {
                weights: 0,
                kv: 0,
                context: l.context.unwrap_or(0),
                sequences: 0,
                runtime: 0,
                vision: 0,
                total: (self.pool as f64 * u) as u64,
                pool: self.pool,
                utilization: u,
                overridden: true,
            },
            None if l.transcribe || l.embedding => {
                let (_, weights) = kvfit::vllm_files(l, &self.models_dir)?;
                size_fixed(l, weights, self.pool)?
            }
            None => {
                let resolved = kvfit::resolve(l, &self.models_dir)?;
                size(l, &resolved, self.pool)?
            }
        };
        l.extra_args = strip_arg(&l.extra_args, UTIL_FLAGS);
        l.extra_args.extend([UTIL_FLAGS[0].to_string(), format!("{:.2}", r.utilization)]);
        self.current.lock().unwrap_or_else(|e| e.into_inner()).insert(l.id.clone(), r.clone());
        Ok(r)
    }

    /// What `id` reserves, when sized here.
    pub fn reservation(&self, id: &str) -> Option<Reservation> {
        self.current.lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned()
    }
}

/// Whether `l` is a vLLM engine Ymir starts (not a wrapped server).
pub fn sized_here(l: &ModelLaunch) -> bool {
    l.engine == EngineKind::Vllm && l.wrap.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvfit::KvShape;

    /// Qwen3-VL-8B's text model: 36 layers, 8 KV heads of 128, bf16 (K and V: 2 x 8 x 128 per layer).
    fn qwen3_vl_8b() -> Resolved {
        Resolved {
            shape: KvShape { full_elems: 36 * 2 * 8 * 128, full_layers: 36, heads: 32, trained: Some(262_144), ..Default::default() },
            weights: 17_500_000_000,
        }
    }

    fn vl_launch(context: u32) -> ModelLaunch {
        let mut l = ModelLaunch::new("qwen3-vl-8b", EngineKind::Vllm, "/nowhere/qwen3-vl-8b").with_video(true);
        l.context = Some(context);
        l
    }

    #[test]
    fn utilization_rounds_up_and_is_bounded() {
        assert_eq!(utilization(27 * GIB, 128 * GIB), 0.22);
        assert_eq!(utilization(32 * GIB, 128 * GIB), 0.25, "exact stays");
        assert_eq!(utilization(1, 128 * GIB), 0.01);
        assert_eq!(utilization(200 * GIB, 128 * GIB), MAX_UTILIZATION);
    }

    #[test]
    fn a_vision_model_reserves_weights_kv_runtime_and_its_encoder() {
        let pool = 128 * GIB;
        let r = size(&vl_launch(32_768), &qwen3_vl_8b(), pool).unwrap();
        // 147,456 bytes per token (36 x 2 x 8 x 128 x bf16) x 32,768 tokens = 4.5 GiB.
        assert_eq!(r.kv, 36 * 2 * 8 * 128 * 2 * 32_768);
        assert_eq!((r.context, r.sequences), (32_768, 1));
        assert_eq!(r.runtime, RUNTIME_BASE + 17_500_000_000 / 100 * 5 + CUDA_GRAPHS);
        assert_eq!(r.vision, VISION_ENCODER);
        assert_eq!(r.total, r.weights + r.kv + r.runtime + r.vision);
        // 26.6 GiB: 0.21 of 128 GiB, where vLLM's default took 0.9 (111 GB on spark-2).
        assert_eq!(r.utilization, 0.21, "{}", r.line());
        assert!(
            r.line().contains("weights 16.3 GiB + KV 4.5 GiB (32768 tokens x 1 seq)") && r.line().contains("vision encoder 3.0 GiB"),
            "{}",
            r.line()
        );
    }

    #[test]
    fn sequences_cache_dtype_and_eager_change_the_size() {
        let pool = 128 * GIB;
        let base = size(&vl_launch(32_768), &qwen3_vl_8b(), pool).unwrap();
        let mut four = vl_launch(32_768);
        four.extra_args = vec!["--max-num-seqs".into(), "4".into()];
        let r = size(&four, &qwen3_vl_8b(), pool).unwrap();
        assert_eq!((r.sequences, r.kv), (4, base.kv * 4));
        four.extra_args.extend(["--kv-cache-dtype".into(), "fp8".into(), "--enforce-eager".into()]);
        let r = size(&four, &qwen3_vl_8b(), pool).unwrap();
        assert_eq!(r.kv, base.kv * 2, "fp8 halves the cache");
        assert_eq!(r.runtime, base.runtime - CUDA_GRAPHS);
        let mut slots = vl_launch(8192);
        slots.slots = Some(2);
        assert_eq!(size(&slots, &qwen3_vl_8b(), pool).unwrap().sequences, 2);
        // A text model has no encoder allowance.
        let mut text = ModelLaunch::new("t", EngineKind::Vllm, "/nowhere/t");
        text.context = Some(8192);
        assert_eq!(size(&text, &qwen3_vl_8b(), pool).unwrap().vision, 0);
    }

    #[test]
    fn what_does_not_fit_or_has_no_context_is_refused() {
        let e = size(&vl_launch(32_768), &qwen3_vl_8b(), 16 * GIB).unwrap_err().to_string();
        assert!(e.contains("needs") && e.contains("the node has 16.0 GiB"), "{e}");
        let mut none = vl_launch(1);
        none.context = None;
        assert!(size(&none, &qwen3_vl_8b(), 128 * GIB).unwrap_err().to_string().contains("set `context`"));
    }

    #[test]
    fn overrides_win_and_the_flag_is_set_once() {
        let pool = 128 * GIB;
        let mut l = vl_launch(32_768);
        l.extra_args = vec!["--gpu-memory-utilization".into(), "0.5".into()];
        let none = std::collections::HashMap::new();
        let s = VllmSizing::new(std::slice::from_ref(&l), &none, pool, Path::new("/nowhere"));
        let r = s.apply(&mut l).unwrap();
        assert!(r.overridden && r.utilization == 0.5 && r.line().contains("set by gpu_memory_utilization"), "{r:?}");
        assert_eq!(l.extra_args, ["--gpu-memory-utilization", "0.50"]);
        assert_eq!((s.cap_for("qwen3-vl-8b"), s.cap_for("other")), (0.5, MAX_UTILIZATION));
        // node.toml's over the args.
        let configured = std::collections::HashMap::from([("qwen3-vl-8b".to_string(), 0.3)]);
        let s = VllmSizing::new(std::slice::from_ref(&l), &configured, pool, Path::new("/nowhere"));
        assert_eq!(s.apply(&mut l).unwrap().utilization, 0.3);
        assert_eq!(l.extra_args, ["--gpu-memory-utilization", "0.30"]);
        assert_eq!(s.reservation("qwen3-vl-8b").map(|r| r.utilization), Some(0.3));
        // No override and nothing to read: refused, not vLLM's default.
        let mut unknown = vl_launch(32_768);
        let s = VllmSizing::new(std::slice::from_ref(&unknown), &none, pool, Path::new("/nowhere"));
        assert!(s.apply(&mut unknown).is_err());
        assert!(unknown.extra_args.is_empty() && s.reservation("qwen3-vl-8b").is_none());
    }

    #[test]
    fn a_transcriber_is_sized_from_its_weights() {
        let mut l = ModelLaunch::new("whisper", EngineKind::Vllm, "openai/whisper-large-v3");
        l.transcribe = true;
        let r = size_fixed(&l, 3 * GIB, 128 * GIB).unwrap();
        assert_eq!(r.total, 3 * GIB + TRANSCRIBER_KV + AUDIO_ENCODER + RUNTIME_BASE + 3 * GIB / 100 * 5 + CUDA_GRAPHS);
        assert_eq!(r.utilization, 0.10);
        assert!(r.line().contains("KV 4.0 GiB (no chat context)") && r.line().contains("audio encoder 3.0 GiB"), "{}", r.line());
        assert!(size_fixed(&l, 0, 128 * GIB).is_err());
        // Qwen3-ASR-1.7B (about 4.4 GiB of weights) on a 121 GiB GB10 stays above vLLM's profiling need (0.12 worked).
        let asr = size_fixed(&l, 4_700_000_000, 121 * GIB).unwrap();
        assert!((0.11..=0.13).contains(&asr.utilization), "{}", asr.utilization);
        // An embedding model keeps the small fixed cache and no encoder.
        let mut e = ModelLaunch::new("emb", EngineKind::Vllm, "Qwen/Qwen3-Embedding-0.6B");
        e.embedding = true;
        let r = size_fixed(&e, 3 * GIB, 128 * GIB).unwrap();
        assert_eq!((r.kv, r.vision), (FIXED_KV, 0));
    }

    #[test]
    fn a_sized_launch_from_a_model_folder_gets_its_flag() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("m");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "hidden_size": 256, "max_position_embeddings": 4096, "torch_dtype": "bfloat16"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), vec![0u8; 1 << 20]).unwrap();
        let mut l = ModelLaunch::new("m", EngineKind::Vllm, dir.to_string_lossy());
        l.context = Some(4096);
        let s = VllmSizing::new(std::slice::from_ref(&l), &Default::default(), 8 * GIB, tmp.path());
        let r = s.apply(&mut l).unwrap();
        assert!(!r.overridden && r.weights == 1 << 20 && r.vision == 0, "{r:?}");
        assert_eq!(l.extra_args, ["--gpu-memory-utilization".to_string(), format!("{:.2}", r.utilization)]);
        // Sized again (a new context): one flag, Ymir's own is not taken for an override.
        l.context = Some(2048);
        let again = s.apply(&mut l).unwrap();
        assert!(!again.overridden && again.kv * 2 == r.kv, "{again:?}");
        assert_eq!(l.extra_args.len(), 2);
    }
}
