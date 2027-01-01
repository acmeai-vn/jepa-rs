pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod cuda_ffi;

pub use cpu::CpuBackend;

use crate::config::ModelConfig;
use crate::error::{AppError, Result};
use crate::rng::ChaCha20Rng;

/// Default `cuBLASLt` workspace size allocated once at backend initialization (32 MiB).
pub const DEFAULT_CUBLASLT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Token chunk size used by chunked vocab CE so `[B*T, V]` FP32 is never materialized.
pub const CE_TOKEN_CHUNK: usize = 1024;

/// Auto activation checkpoint threshold (80% of total GPU VRAM).
pub const AUTO_CKPT_VRAM_PERCENT: usize = 80;

const SIGREG_MAX_WARPS_PER_BLOCK: usize = 32;
const SIGREG_CACHE_U_MAX_SAMPLES: usize = 4096;

/// Plans SIGReg Epps-Pulley dynamic shared memory (`(cache_u, smem_bytes)`) against a GPU's
/// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` limit.
///
/// Falls back to `cache_u = false` when caching `n_samples` FP64 projections would exceed
/// `max_optin_smem_bytes` or when `n_samples > 4096`. Errors if even the uncached
/// `(32 + 2 * num_knots) * 8` bytes exceed `max_optin_smem_bytes`.
pub fn plan_sigreg_smem(
    n_samples: usize,
    num_knots: usize,
    max_optin_smem_bytes: u32,
) -> Result<(bool, u32)> {
    let cap = max_optin_smem_bytes as usize;
    let base_doubles =
        SIGREG_MAX_WARPS_PER_BLOCK
            .checked_add(num_knots.checked_mul(2).ok_or_else(|| {
                AppError::InvalidInput("sigreg smem num_knots overflow".to_string())
            })?)
            .ok_or_else(|| AppError::InvalidInput("sigreg smem overflow".to_string()))?;
    let base_bytes = base_doubles
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| AppError::InvalidInput("sigreg smem byte overflow".to_string()))?;
    if base_bytes > cap {
        return Err(AppError::InvalidInput(format!(
            "sigreg requires at least {base_bytes} bytes of dynamic smem (> device opt-in cap {max_optin_smem_bytes})"
        )));
    }
    if n_samples <= SIGREG_CACHE_U_MAX_SAMPLES {
        if let Some(cached_bytes) = base_doubles
            .checked_add(n_samples)
            .and_then(|d| d.checked_mul(std::mem::size_of::<f64>()))
        {
            if cached_bytes <= cap {
                return Ok((true, cached_bytes as u32));
            }
        }
    }
    Ok((false, base_bytes as u32))
}

// Per-token activation slot counts (mirroring FlashAttention-2 + RMSNorm/SwiGLU saved state).
const PREFILL_BF16_D_SLOTS: usize = 8;
const PREFILL_BF16_FF_SLOTS: usize = 3;
const PREFILL_F32_SCALAR_SLOTS: usize = 2;
const ROLLOUT_BF16_D_SLOTS: usize = 8;
const ROLLOUT_BF16_FF_SLOTS: usize = 3;
const ROLLOUT_F32_SCALAR_SLOTS: usize = 2;

/// Runtime 16-bit floating-point storage/GEMM format selected from GPU compute capability.
///
/// - Ampere+ (`sm_80+`): native `BF16` Tensor Cores with FP32 accumulation (no GradScaler needed).
/// - Turing (`sm_75..79`, e.g. Tesla T4): `FP16` Tensor Cores with FP32 accumulation + `DynamicGradScaler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfPrecision {
    Bf16,
    Fp16,
}

impl HalfPrecision {
    pub fn from_compute_capability(major: i32, minor: i32) -> Result<Self> {
        if major >= 8 {
            Ok(Self::Bf16)
        } else if major == 7 && minor >= 5 {
            Ok(Self::Fp16)
        } else {
            Err(AppError::Cuda(format!(
                "compute capability sm_{major}{minor} is unsupported; jepa-rs requires Turing sm_75+ (FP16) or Ampere sm_80+ (BF16); pass --device cpu on this host"
            )))
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
        }
    }

    pub fn is_fp16(self) -> bool {
        matches!(self, Self::Fp16)
    }

    pub fn f32_to_bits(self, v: f32) -> u16 {
        match self {
            Self::Bf16 => half::bf16::from_f32(v).to_bits(),
            Self::Fp16 => half::f16::from_f32(v).to_bits(),
        }
    }

    pub fn bits_to_f32(self, bits: u16) -> f32 {
        match self {
            Self::Bf16 => half::bf16::from_bits(bits).to_f32(),
            Self::Fp16 => half::f16::from_bits(bits).to_f32(),
        }
    }

    pub fn quantize_f32(self, v: f32) -> f32 {
        self.bits_to_f32(self.f32_to_bits(v))
    }
}

/// Maximum consecutive FP16 overflow skips before aborting to avoid wasting GPU quota.
pub const FP16_MAX_CONSECUTIVE_SKIPS: u64 = 20;

/// Dynamic loss scaler used on Turing `sm_75` (`FP16` Tensor Core) training loops.
///
/// Disabled (`scale = 1.0`) on Ampere+ `BF16` GPUs so zero inner-loop D2H syncs occur.
#[derive(Debug, Clone)]
pub struct DynamicGradScaler {
    enabled: bool,
    scale: f32,
    min_scale: f32,
    max_scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: u64,
    growth_tracker: u64,
    skipped_steps: u64,
    consecutive_skips: u64,
}

impl DynamicGradScaler {
    pub fn for_precision(precision: HalfPrecision) -> Self {
        match precision {
            HalfPrecision::Bf16 => Self {
                enabled: false,
                scale: 1.0,
                min_scale: 1.0,
                max_scale: 1.0,
                growth_factor: 2.0,
                backoff_factor: 0.5,
                growth_interval: 200,
                growth_tracker: 0,
                skipped_steps: 0,
                consecutive_skips: 0,
            },
            HalfPrecision::Fp16 => Self {
                enabled: true,
                scale: 256.0,
                min_scale: 1.0,
                max_scale: 1024.0,
                growth_factor: 2.0,
                backoff_factor: 0.5,
                growth_interval: 200,
                growth_tracker: 0,
                skipped_steps: 0,
                consecutive_skips: 0,
            },
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn scale(&self) -> f32 {
        if self.enabled { self.scale } else { 1.0 }
    }

    pub fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    pub fn consecutive_skips(&self) -> u64 {
        self.consecutive_skips
    }

    pub fn update(&mut self, found_finite: bool) {
        if !self.enabled {
            return;
        }
        if found_finite {
            self.consecutive_skips = 0;
            self.growth_tracker += 1;
            if self.growth_tracker >= self.growth_interval {
                self.growth_tracker = 0;
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
            }
        } else {
            self.growth_tracker = 0;
            self.skipped_steps += 1;
            self.consecutive_skips += 1;
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
        }
    }
}

/// Parsed `--device` specification (`cpu`, `cuda`, or `cuda:<ordinal>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSpec {
    Cpu,
    Cuda(i32),
}

impl DeviceSpec {
    pub fn parse(raw: &str) -> Result<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        if normalized == "cpu" {
            return Ok(Self::Cpu);
        }
        if normalized == "cuda" {
            return Ok(Self::Cuda(0));
        }
        if let Some(rest) = normalized.strip_prefix("cuda:") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                let ord = rest.parse::<i32>().map_err(|_| {
                    AppError::InvalidInput(format!(
                        "invalid CUDA device ordinal in '{raw}' (expected cuda:<non-negative integer>)"
                    ))
                })?;
                return Ok(Self::Cuda(ord));
            }
            return Err(AppError::InvalidInput(format!(
                "invalid device '{raw}'; expected 'cpu', 'cuda', or 'cuda:<N>'"
            )));
        }
        Err(AppError::InvalidInput(format!(
            "unsupported device '{raw}'; expected 'cpu', 'cuda', or 'cuda:<N>'"
        )))
    }
}

/// CLI policy for `--grad-checkpointing auto|on|off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradCheckpointMode {
    Auto,
    On,
    Off,
}

impl GradCheckpointMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "true" | "1" => Ok(Self::On),
            "off" | "false" | "0" => Ok(Self::Off),
            other => Err(AppError::InvalidInput(format!(
                "invalid --grad-checkpointing mode '{other}' (expected auto|on|off)"
            ))),
        }
    }
}

/// Activation checkpointing decision returned by [`estimate_prefill_checkpointing`] and
/// [`estimate_dual_checkpointing`].
///
/// Per spec §6.2, `rollout_checkpoint` (`q_len = 1`) is **always `false`**.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointDecision {
    pub prefill_checkpoint: bool,
    pub rollout_checkpoint: bool,
}

/// Cache key for `cuBLASLt` heuristic plans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmPlanKey {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub trans_a: bool,
    pub trans_b: bool,
}

impl GemmPlanKey {
    pub fn new(m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool) -> Self {
        Self {
            m,
            n,
            k,
            trans_a,
            trans_b,
        }
    }

    /// Returns a bucketed key with `(m, n, k)` rounded up to multiples of 32.
    pub fn padded_32(m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool) -> Result<Self> {
        Ok(Self {
            m: pad_to_multiple_of_32(m)?,
            n: pad_to_multiple_of_32(n)?,
            k: pad_to_multiple_of_32(k)?,
            trans_a,
            trans_b,
        })
    }
}

/// Rounds `n` up to the next multiple of 32 (keeping `0` as `0`).
pub fn pad_to_multiple_of_32(n: usize) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    n.checked_add(31)
        .map(|v| v & !31)
        .ok_or_else(|| AppError::InvalidInput(format!("overflow padding {n} to multiple of 32")))
}

/// Column-major operands implementing row-major `D[m, n] = op(A) * op(B)` via
/// `D^T[n, m] = op(B)^T * op(A)^T` (`first = B^T`, `second = A^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColMajorGemmMapping {
    pub op_first_transpose: bool,
    pub op_second_transpose: bool,
    pub first_rows: usize,
    pub first_cols: usize,
    pub first_ld: usize,
    pub second_rows: usize,
    pub second_cols: usize,
    pub second_ld: usize,
    pub out_rows: usize,
    pub out_cols: usize,
    pub out_ld: usize,
}

/// Maps row-major GEMM `D[m, n] = opA(A) * opB(B)` to column-major cuBLASLt descriptors.
pub fn map_row_major_gemm_to_col_major(
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
) -> ColMajorGemmMapping {
    // Row-major X[R, C] has identical bytes to col-major X^T[C, R] with ld = C.
    let (first_rows, first_cols, first_ld, op_first_transpose) = if !trans_b {
        // B_row is [k, n] -> B_col is [n, k], need B_row^T = B_col (N).
        (n, k, n, false)
    } else {
        // B_row is [n, k] -> B_col is [k, n], need B_row = B_col^T (T).
        (k, n, k, true)
    };
    let (second_rows, second_cols, second_ld, op_second_transpose) = if !trans_a {
        // A_row is [m, k] -> A_col is [k, m], need A_row^T = A_col (N).
        (k, m, k, false)
    } else {
        // A_row is [k, m] -> A_col is [m, k], need A_row = A_col^T (T).
        (m, k, m, true)
    };
    ColMajorGemmMapping {
        op_first_transpose,
        op_second_transpose,
        first_rows,
        first_cols,
        first_ld,
        second_rows,
        second_cols,
        second_ld,
        out_rows: n,
        out_cols: m,
        out_ld: n,
    }
}

/// Byte layout for `StaticKvArena` (`k_cache`, `v_cache` BF16; `dk_cache`, `dv_cache` FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticKvArenaLayout {
    pub n_layers: usize,
    pub max_batch_size: usize,
    pub n_heads: usize,
    pub seq_cap: usize,
    pub head_dim: usize,
    pub elems_per_tensor: usize,
    pub k_cache_bytes: usize,
    pub v_cache_bytes: usize,
    pub dk_cache_bytes: usize,
    pub dv_cache_bytes: usize,
    pub total_bytes: usize,
}

impl StaticKvArenaLayout {
    pub fn new(model: &ModelConfig, max_batch_size: usize) -> Result<Self> {
        model.validate()?;
        if max_batch_size == 0 {
            return Err(AppError::InvalidInput(
                "max_batch_size must be > 0 for StaticKvArenaLayout".to_string(),
            ));
        }
        let seq_cap = model
            .ctx_len
            .checked_add(model.latent_steps)
            .ok_or_else(|| AppError::InvalidInput("ctx_len + latent_steps overflow".to_string()))?;
        let head_dim = model.d_model / model.n_heads;
        let elems_per_tensor = checked_numel(&[
            model.n_layers,
            max_batch_size,
            model.n_heads,
            seq_cap,
            head_dim,
        ])?;
        let bf16_bytes = elems_per_tensor
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| AppError::InvalidInput("KV BF16 byte size overflow".to_string()))?;
        let f32_bytes = elems_per_tensor
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| AppError::InvalidInput("KV FP32 byte size overflow".to_string()))?;
        let total_bytes = bf16_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(f32_bytes.checked_mul(2)?))
            .ok_or_else(|| {
                AppError::InvalidInput("StaticKvArena total bytes overflow".to_string())
            })?;

        Ok(Self {
            n_layers: model.n_layers,
            max_batch_size,
            n_heads: model.n_heads,
            seq_cap,
            head_dim,
            elems_per_tensor,
            k_cache_bytes: bf16_bytes,
            v_cache_bytes: bf16_bytes,
            dk_cache_bytes: f32_bytes,
            dv_cache_bytes: f32_bytes,
            total_bytes,
        })
    }
}

/// Byte layout for `ActivationArena` (prefill/parallel slab, uncheckpointed rollout slab, scratch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivationArenaLayout {
    pub max_batch_size: usize,
    pub prefill_checkpoint: bool,
    pub per_layer_token_bytes: usize,
    pub prefill_bytes: usize,
    pub rollout_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
}

impl ActivationArenaLayout {
    pub fn new(
        model: &ModelConfig,
        max_batch_size: usize,
        prefill_checkpoint: bool,
    ) -> Result<Self> {
        model.validate()?;
        if max_batch_size == 0 {
            return Err(AppError::InvalidInput(
                "max_batch_size must be > 0 for ActivationArenaLayout".to_string(),
            ));
        }
        let bf16_sz = std::mem::size_of::<u16>();
        let f32_sz = std::mem::size_of::<f32>();

        let per_layer_token_bytes = model
            .d_model
            .checked_mul(PREFILL_BF16_D_SLOTS * bf16_sz)
            .and_then(|v| v.checked_add(model.d_ff.checked_mul(PREFILL_BF16_FF_SLOTS * bf16_sz)?))
            .and_then(|v| {
                v.checked_add(
                    model
                        .n_heads
                        .checked_add(PREFILL_F32_SCALAR_SLOTS)?
                        .checked_mul(f32_sz)?,
                )
            })
            .ok_or_else(|| {
                AppError::InvalidInput("per-layer activation byte size overflow".to_string())
            })?;

        let n_prefill_tokens = max_batch_size
            .checked_mul(model.ctx_len)
            .ok_or_else(|| AppError::InvalidInput("prefill token count overflow".to_string()))?;

        let prefill_bytes = if prefill_checkpoint {
            // Save only layer input boundaries (BF16 [L, B*T, d_model]) plus 1-layer recompute slab.
            let boundary_bytes = model
                .n_layers
                .checked_mul(n_prefill_tokens)
                .and_then(|v| v.checked_mul(model.d_model))
                .and_then(|v| v.checked_mul(bf16_sz))
                .ok_or_else(|| {
                    AppError::InvalidInput("checkpoint boundary byte size overflow".to_string())
                })?;
            let recompute_slab = n_prefill_tokens
                .checked_mul(per_layer_token_bytes)
                .ok_or_else(|| {
                    AppError::InvalidInput("recompute slab byte size overflow".to_string())
                })?;
            boundary_bytes.checked_add(recompute_slab).ok_or_else(|| {
                AppError::InvalidInput("checkpointed prefill bytes overflow".to_string())
            })?
        } else {
            model
                .n_layers
                .checked_mul(n_prefill_tokens)
                .and_then(|v| v.checked_mul(per_layer_token_bytes))
                .ok_or_else(|| {
                    AppError::InvalidInput("uncheckpointed prefill bytes overflow".to_string())
                })?
        };

        // Rollout (`q_len = 1`) is never checkpointed.
        let rollout_per_layer_tok = model
            .d_model
            .checked_mul(ROLLOUT_BF16_D_SLOTS * bf16_sz)
            .and_then(|v| v.checked_add(model.d_ff.checked_mul(ROLLOUT_BF16_FF_SLOTS * bf16_sz)?))
            .and_then(|v| {
                v.checked_add(
                    model
                        .n_heads
                        .checked_add(ROLLOUT_F32_SCALAR_SLOTS)?
                        .checked_mul(f32_sz)?,
                )
            })
            .ok_or_else(|| {
                AppError::InvalidInput("rollout per-layer byte size overflow".to_string())
            })?;
        let rollout_bytes = model
            .n_layers
            .checked_mul(model.latent_steps)
            .and_then(|v| v.checked_mul(max_batch_size))
            .and_then(|v| v.checked_mul(rollout_per_layer_tok))
            .ok_or_else(|| AppError::InvalidInput("rollout arena bytes overflow".to_string()))?;

        // Working scratch: max of layer FP32 residual/grad pair and chunked CE logits/probs.
        let ce_tokens = n_prefill_tokens.min(CE_TOKEN_CHUNK);
        let ce_scratch = ce_tokens
            .checked_mul(model.vocab_size)
            .and_then(|v| v.checked_mul(f32_sz))
            .ok_or_else(|| AppError::InvalidInput("chunked CE scratch overflow".to_string()))?;
        let grad_scratch = n_prefill_tokens
            .checked_mul(model.d_model)
            .and_then(|v| v.checked_mul(f32_sz * 2))
            .ok_or_else(|| AppError::InvalidInput("grad scratch overflow".to_string()))?;
        let scratch_bytes = ce_scratch.checked_add(grad_scratch).ok_or_else(|| {
            AppError::InvalidInput("activation scratch bytes overflow".to_string())
        })?;

        let total_bytes = prefill_bytes
            .checked_add(rollout_bytes)
            .and_then(|v| v.checked_add(scratch_bytes))
            .ok_or_else(|| {
                AppError::InvalidInput("ActivationArena total bytes overflow".to_string())
            })?;

        Ok(Self {
            max_batch_size,
            prefill_checkpoint,
            per_layer_token_bytes,
            prefill_bytes,
            rollout_bytes,
            scratch_bytes,
            total_bytes,
        })
    }
}

/// Breakdown of estimated GPU VRAM usage used by `--grad-checkpointing auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramEstimate {
    pub free_bytes: usize,
    pub total_bytes: usize,
    pub model_state_bytes: usize,
    pub kv_arena_bytes: usize,
    pub uncheckpointed_activation_bytes: usize,
    pub workspace_bytes: usize,
    pub projected_total_bytes: usize,
    pub threshold_bytes: usize,
}

fn estimate_reasoner_params(model: &ModelConfig) -> Result<usize> {
    model.validate()?;
    let d = model.d_model;
    let d_ff = model.d_ff;
    let tok_emb = model.vocab_size.checked_mul(d);
    let per_block = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(d.checked_mul(d_ff)?.checked_mul(3)?))
        .and_then(|v| v.checked_add(d.checked_mul(2)?));
    let blocks = per_block.and_then(|v| v.checked_mul(model.n_layers));
    let latent_in_proj = d
        .checked_mul(d)
        .and_then(|v| v.checked_add(d)?.checked_add(1));
    let predictor = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(d));
    tok_emb
        .and_then(|v| v.checked_add(blocks?))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| v.checked_add(latent_in_proj?))
        .and_then(|v| v.checked_add(predictor?))
        .ok_or_else(|| AppError::InvalidInput("model parameter count overflow".to_string()))
}

/// Estimates Reasoner parameters (embedding + blocks + final norm + latent_in_proj + predictor)
/// multiplied by FP32 master (4) + BF16 shadow (2) + FP32 grad (4) + AdamW m/v (8) + EMA (4) = 22 B/param.
pub fn estimate_model_state_bytes(model: &ModelConfig) -> Result<usize> {
    estimate_reasoner_params(model)?
        .checked_mul(22)
        .ok_or_else(|| AppError::InvalidInput("model state byte estimate overflow".to_string()))
}

/// Decides `CudaDualTalker` block gradient checkpointing from `cuMemGetInfo` readings and config.
///
/// Accounts for:
/// - `DualTalker` state: FP32 master (4) + BF16 shadow (2) + FP32 grad (4) + AdamW m/v (8) = 18 B/param.
/// - `AdaptedReasoner` + `RefReasoner` weights: (FP32 master 4 + BF16 shadow 2) * 2 = 12 B/param.
/// - `StaticKvArenaLayout` and concurrent Stage 3b `AdaptedReasoner` activation arena (uncheckpointed).
/// - Uncheckpointed `DualTalker` encoder and decoder block caches (`14 * qn * 2 + 3 * q_ff_n * 2 + 3 * kvn * 2`
///   BF16 bytes plus norm/LSE FP32 scalars per decoder layer, plus encoder block caches).
/// - `cuBLASLt` workspace and chunked CE scratch.
///
/// Compares projected bytes against `(free_bytes * 3) / 4`. `rollout_checkpoint` is always `false`.
pub fn estimate_dual_checkpointing(
    mode: GradCheckpointMode,
    free_bytes: usize,
    total_bytes: usize,
    model: &ModelConfig,
    max_batch_size: usize,
    m_lat: usize,
) -> Result<(CheckpointDecision, VramEstimate)> {
    model.validate()?;
    if max_batch_size == 0 {
        return Err(AppError::InvalidInput(
            "max_batch_size must be > 0 for estimate_dual_checkpointing".to_string(),
        ));
    }
    if m_lat == 0 {
        return Err(AppError::InvalidInput(
            "m_lat must be > 0 for estimate_dual_checkpointing".to_string(),
        ));
    }

    let d = model.d_model;
    let d_ff = model.d_ff;
    let bf16_sz = std::mem::size_of::<u16>();
    let f32_sz = std::mem::size_of::<f32>();

    let tok_emb = model.vocab_size.checked_mul(d);
    let enc_per_block = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(d.checked_mul(d_ff)?.checked_mul(3)?))
        .and_then(|v| v.checked_add(d.checked_mul(2)?));
    let enc_blocks = enc_per_block.and_then(|v| v.checked_mul(model.dual_enc_layers));
    let dec_per_block = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_add(d.checked_mul(d_ff)?.checked_mul(3)?))
        .and_then(|v| v.checked_add(d.checked_mul(3)?));
    let dec_blocks = dec_per_block.and_then(|v| v.checked_mul(model.dual_dec_layers));
    let lm_head = if model.tie_embeddings {
        Some(0usize)
    } else {
        model.vocab_size.checked_mul(d)
    };
    let dual_params = tok_emb
        .and_then(|v| v.checked_add(enc_blocks?))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| v.checked_add(dec_blocks?))
        .and_then(|v| v.checked_add(d))
        .and_then(|v| v.checked_add(lm_head?))
        .ok_or_else(|| AppError::InvalidInput("DualTalker parameter count overflow".to_string()))?;

    let dual_state_bytes = dual_params
        .checked_mul(18)
        .ok_or_else(|| AppError::InvalidInput("DualTalker state bytes overflow".to_string()))?;
    let reasoner_weights_bytes = estimate_reasoner_params(model)?
        .checked_mul(12)
        .ok_or_else(|| AppError::InvalidInput("Reasoner weights bytes overflow".to_string()))?;
    let model_state_bytes = dual_state_bytes
        .checked_add(reasoner_weights_bytes)
        .ok_or_else(|| AppError::InvalidInput("dual model state bytes overflow".to_string()))?;

    let kv_layout = StaticKvArenaLayout::new(model, max_batch_size)?;
    let reasoner_act = ActivationArenaLayout::new(model, max_batch_size, false)?;

    let q_rows = max_batch_size
        .checked_mul(model.ctx_len)
        .ok_or_else(|| AppError::InvalidInput("dual q_rows overflow".to_string()))?;
    let kv_rows = max_batch_size
        .checked_mul(m_lat)
        .ok_or_else(|| AppError::InvalidInput("dual kv_rows overflow".to_string()))?;
    let qn = q_rows
        .checked_mul(d)
        .ok_or_else(|| AppError::InvalidInput("dual qn overflow".to_string()))?;
    let q_ff_n = q_rows
        .checked_mul(d_ff)
        .ok_or_else(|| AppError::InvalidInput("dual q_ff_n overflow".to_string()))?;
    let kvn = kv_rows
        .checked_mul(d)
        .ok_or_else(|| AppError::InvalidInput("dual kvn overflow".to_string()))?;
    let kv_ff_n = kv_rows
        .checked_mul(d_ff)
        .ok_or_else(|| AppError::InvalidInput("dual kv_ff_n overflow".to_string()))?;

    let dec_layer_bytes = qn
        .checked_mul(14 * bf16_sz)
        .and_then(|v| v.checked_add(q_ff_n.checked_mul(3 * bf16_sz)?))
        .and_then(|v| v.checked_add(kvn.checked_mul(3 * bf16_sz)?))
        .and_then(|v| {
            let scalars = model.n_heads.checked_mul(2)?.checked_add(3)?;
            v.checked_add(q_rows.checked_mul(scalars)?.checked_mul(f32_sz)?)
        })
        .ok_or_else(|| AppError::InvalidInput("dual decoder cache bytes overflow".to_string()))?;
    let dual_dec_act_bytes = dec_layer_bytes
        .checked_mul(model.dual_dec_layers)
        .ok_or_else(|| AppError::InvalidInput("dual decoder total cache overflow".to_string()))?;

    let enc_layer_bytes = kvn
        .checked_mul(9 * bf16_sz)
        .and_then(|v| v.checked_add(kv_ff_n.checked_mul(3 * bf16_sz)?))
        .and_then(|v| {
            let scalars = model.n_heads.checked_add(2)?;
            v.checked_add(kv_rows.checked_mul(scalars)?.checked_mul(f32_sz)?)
        })
        .ok_or_else(|| AppError::InvalidInput("dual encoder cache bytes overflow".to_string()))?;
    let dual_enc_act_bytes = enc_layer_bytes
        .checked_mul(model.dual_enc_layers)
        .ok_or_else(|| AppError::InvalidInput("dual encoder total cache overflow".to_string()))?;

    let uncheckpointed_activation_bytes = reasoner_act
        .total_bytes
        .checked_add(dual_enc_act_bytes)
        .and_then(|v| v.checked_add(dual_dec_act_bytes))
        .ok_or_else(|| {
            AppError::InvalidInput("dual uncheckpointed activation bytes overflow".to_string())
        })?;

    let ce_scratch_bytes = q_rows
        .min(CE_TOKEN_CHUNK)
        .checked_mul(model.vocab_size)
        .and_then(|v| v.checked_mul(f32_sz))
        .ok_or_else(|| AppError::InvalidInput("dual CE scratch bytes overflow".to_string()))?;
    let workspace_bytes = DEFAULT_CUBLASLT_WORKSPACE_BYTES
        .checked_add(ce_scratch_bytes)
        .ok_or_else(|| AppError::InvalidInput("dual workspace bytes overflow".to_string()))?;

    let projected_total_bytes = model_state_bytes
        .saturating_add(kv_layout.total_bytes)
        .saturating_add(uncheckpointed_activation_bytes)
        .saturating_add(workspace_bytes);
    let threshold_bytes = (free_bytes / 4)
        .saturating_mul(3)
        .saturating_add(((free_bytes % 4) * 3) / 4);

    let prefill_checkpoint = match mode {
        GradCheckpointMode::On => true,
        GradCheckpointMode::Off => false,
        GradCheckpointMode::Auto => free_bytes == 0 || projected_total_bytes > threshold_bytes,
    };

    Ok((
        CheckpointDecision {
            prefill_checkpoint,
            rollout_checkpoint: false,
        },
        VramEstimate {
            free_bytes,
            total_bytes,
            model_state_bytes,
            kv_arena_bytes: kv_layout.total_bytes,
            uncheckpointed_activation_bytes,
            workspace_bytes,
            projected_total_bytes,
            threshold_bytes,
        },
    ))
}

/// Decides prefill activation checkpointing from `cuMemGetInfo` readings and model config.
///
/// - `GradCheckpointMode::On`: enables prefill recompute (`rollout_checkpoint` stays `false`).
/// - `GradCheckpointMode::Off`: disables prefill recompute (`rollout_checkpoint` stays `false`).
/// - `GradCheckpointMode::Auto`: enables prefill recompute when projected VRAM
///   (`already_used + model_state + kv_arena + uncheckpointed_act + workspace`) exceeds 80%
///   of `total_bytes`.
pub fn estimate_prefill_checkpointing(
    mode: GradCheckpointMode,
    free_bytes: usize,
    total_bytes: usize,
    model: &ModelConfig,
    batch_size: usize,
) -> Result<(CheckpointDecision, VramEstimate)> {
    let model_state_bytes = estimate_model_state_bytes(model)?;
    let kv_layout = StaticKvArenaLayout::new(model, batch_size)?;
    let unckpt_act = ActivationArenaLayout::new(model, batch_size, false)?;
    let workspace_bytes = DEFAULT_CUBLASLT_WORKSPACE_BYTES;

    let already_used = total_bytes.saturating_sub(free_bytes);
    let projected_total_bytes = already_used
        .saturating_add(model_state_bytes)
        .saturating_add(kv_layout.total_bytes)
        .saturating_add(unckpt_act.total_bytes)
        .saturating_add(workspace_bytes);
    let threshold_bytes = (total_bytes / 100)
        .saturating_mul(AUTO_CKPT_VRAM_PERCENT)
        .saturating_add(((total_bytes % 100) * AUTO_CKPT_VRAM_PERCENT) / 100);

    let prefill_checkpoint = match mode {
        GradCheckpointMode::On => true,
        GradCheckpointMode::Off => false,
        GradCheckpointMode::Auto => total_bytes == 0 || projected_total_bytes > threshold_bytes,
    };

    Ok((
        CheckpointDecision {
            prefill_checkpoint,
            rollout_checkpoint: false,
        },
        VramEstimate {
            free_bytes,
            total_bytes,
            model_state_bytes,
            kv_arena_bytes: kv_layout.total_bytes,
            uncheckpointed_activation_bytes: unckpt_act.total_bytes,
            workspace_bytes,
            projected_total_bytes,
            threshold_bytes,
        },
    ))
}

/// Checked product of tensor dimensions.
pub fn checked_numel(shape: &[usize]) -> Result<usize> {
    let mut total = 1usize;
    for &dim in shape {
        total = total.checked_mul(dim).ok_or_else(|| {
            AppError::InvalidInput(format!(
                "tensor shape overflow computing numel for {shape:?}"
            ))
        })?;
    }
    Ok(total)
}

/// CPU-resident contiguous FP32 tensor with checked shape helpers.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let n = checked_numel(&shape)?;
        Ok(Self {
            shape,
            data: vec![0.0; n],
        })
    }

    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = checked_numel(&shape)?;
        if data.len() != expected {
            return Err(AppError::ShapeMismatch {
                name: "Tensor::from_vec".to_string(),
                expected: vec![expected],
                got: vec![data.len()],
            });
        }
        Ok(Self { shape, data })
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self> {
        let expected = checked_numel(&new_shape)?;
        if self.data.len() != expected {
            return Err(AppError::ShapeMismatch {
                name: "Tensor::reshape".to_string(),
                expected: vec![self.data.len()],
                got: vec![expected],
            });
        }
        Ok(Self {
            shape: new_shape,
            data: self.data.clone(),
        })
    }
}

/// Build GPT-NeoX half-split RoPE lookup tables `[max_len, head_dim]`.
///
/// Mirrors `jepa_lab.model.layers.RotaryEmbedding._build_cache`:
/// `inv_freq[i] = theta^(-2i / head_dim)` for `i in 0..head_dim/2`,
/// concatenated as `(freqs, freqs)` before taking `cos`/`sin`.
pub fn build_rope_tables(max_len: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim > 0 && head_dim % 2 == 0,
        "RoPE head_dim must be positive and even, got {head_dim}"
    );
    assert!(
        theta.is_finite() && theta > 0.0,
        "RoPE theta must be finite and positive, got {theta}"
    );
    let half = head_dim / 2;
    let theta_f64 = theta as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta_f64.powf((2 * i) as f64 / head_dim as f64))
        .collect();

    let total = max_len
        .checked_mul(head_dim)
        .unwrap_or_else(|| panic!("RoPE table size overflow: {max_len} x {head_dim}"));
    let mut cos_tab = vec![0.0f32; total];
    let mut sin_tab = vec![0.0f32; total];

    for pos in 0..max_len {
        let row_off = pos * head_dim;
        let pos_f64 = pos as f64;
        for i in 0..half {
            let angle = pos_f64 * inv_freq[i];
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            cos_tab[row_off + i] = c;
            cos_tab[row_off + half + i] = c;
            sin_tab[row_off + i] = s;
            sin_tab[row_off + half + i] = s;
        }
    }

    (cos_tab, sin_tab)
}

/// Core tensor ops backend (host-slice interface).
///
/// Attention and RoPE tensors use canonical `[B, H, T, head_dim]` (BHSD) layout
/// so static KV-cache slices along `T` stay contiguous.
///
/// Backward gradient write contract:
/// - **Overwrite (`=`):** `rmsnorm_bwd(d_x)`, `hybridnorm_bwd(d_x)`, `l2_norm_bwd(d_x)`,
///   `rope_inplace_bwd(x)`, `swiglu_bwd(d_gate, d_up)`, `dropout_bwd(d_x)`,
///   `attn_prefill_bwd(d_q)`, `attn_step_bwd(d_q_step)`, `cross_attn_bwd(d_q)`.
/// - **Accumulate (`+=`):** `embedding_bwd(d_w)`, `rmsnorm_bwd(d_w)`,
///   `hybridnorm_bwd(d_w)`, `attn_prefill_bwd(d_k, d_v)`,
///   `attn_step_bwd(d_k_cache, d_v_cache)`, `cross_attn_bwd(d_k, d_v)`.
///
/// Note: `CudaBackend` can implement this trait for host-level `self-test`
/// parity while also offering device-resident arena methods mirroring the same
/// signatures to avoid D2H round-trips between ops.
pub trait Backend {
    /// Row-major `out = op(a) * op(b)` where `op(a): [m, k]`, `op(b): [k, n]`, `out: [m, n]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fwd(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()>;

    fn embedding_fwd(&self, w: &[f32], ids: &[u32], dim: usize, out: &mut [f32]) -> Result<()>;

    /// Scatter-adds `d_out` rows into `d_w` (`+=`).
    fn embedding_bwd(&self, d_out: &[f32], ids: &[u32], dim: usize, d_w: &mut [f32]) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_fwd(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut [f32],
        inv_rms: &mut [f32],
    ) -> Result<()>;

    /// Overwrites `d_x` (`=`) and accumulates `d_w` (`+=`).
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_bwd(
        &self,
        d_out: &[f32],
        x: &[f32],
        w: &[f32],
        inv_rms: &[f32],
        rows: usize,
        dim: usize,
        d_x: &mut [f32],
        d_w: &mut [f32],
    ) -> Result<()>;

    /// `n = RMSNorm_f32(x, w, eps)`, `out = n / (||n||_2 + eps)` (matches `layers.py:42-45`).
    #[allow(clippy::too_many_arguments)]
    fn hybridnorm_fwd(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut [f32],
        rms_out: &mut [f32],
        inv_rms: &mut [f32],
        l2_norm: &mut [f32],
    ) -> Result<()>;

    /// Overwrites `d_x` (`=`) and accumulates `d_w` (`+=`).
    #[allow(clippy::too_many_arguments)]
    fn hybridnorm_bwd(
        &self,
        d_out: &[f32],
        x: &[f32],
        w: &[f32],
        rms_out: &[f32],
        inv_rms: &[f32],
        l2_norm: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        d_x: &mut [f32],
        d_w: &mut [f32],
    ) -> Result<()>;

    /// `out = x / (||x||_2 + eps)`.
    fn l2_norm_fwd(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        out: &mut [f32],
        norm: &mut [f32],
    ) -> Result<()>;

    /// Overwrites `d_x` (`=`). Exact limit `d_out / eps` when `||x||_2 == 0`.
    #[allow(clippy::too_many_arguments)]
    fn l2_norm_bwd(
        &self,
        d_out: &[f32],
        x: &[f32],
        norm: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
        d_x: &mut [f32],
    ) -> Result<()>;

    /// In-place GPT-NeoX half-split RoPE on `[B, H, T, hd]` with per-row `pos_offsets[b]`.
    #[allow(clippy::too_many_arguments)]
    fn rope_inplace_fwd(
        &self,
        x: &mut [f32],
        cos_tab: &[f32],
        sin_tab: &[f32],
        pos_offsets: &[usize],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
    ) -> Result<()>;

    /// Inverse in-place RoPE rotation (transpose of orthogonal forward matrix).
    #[allow(clippy::too_many_arguments)]
    fn rope_inplace_bwd(
        &self,
        x: &mut [f32],
        cos_tab: &[f32],
        sin_tab: &[f32],
        pos_offsets: &[usize],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
    ) -> Result<()>;

    fn swiglu_fwd(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()>;

    fn swiglu_bwd(
        &self,
        d_out: &[f32],
        gate: &[f32],
        up: &[f32],
        d_gate: &mut [f32],
        d_up: &mut [f32],
    ) -> Result<()>;

    fn dropout_fwd(
        &self,
        x: &[f32],
        p: f32,
        mask_out: &mut [u8],
        out: &mut [f32],
        rng: &mut ChaCha20Rng,
    ) -> Result<()>;

    fn dropout_bwd(&self, d_out: &[f32], mask: &[u8], p: f32, d_x: &mut [f32]) -> Result<()>;

    /// Multi-head self-attention prefill on `[B, H, T, hd]`.
    /// Masks keys `k >= valid_lens[b]` to `-inf` and zeros padded queries `q >= valid_lens[b]`.
    /// When `k_cache` and `v_cache` (`[B, H, cache_cap, hd]`) are provided, writes valid K/V
    /// into `[0..valid_len]` and zeros `[valid_len..t]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_fwd(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        is_causal: bool,
        valid_lens: Option<&[usize]>,
        cache_cap: usize,
        k_cache: Option<&mut [f32]>,
        v_cache: Option<&mut [f32]>,
        out: &mut [f32],
        lse: &mut [f32],
    ) -> Result<()>;

    /// Self-attention prefill backward. Overwrites `d_q` (`=`) and accumulates `d_k`, `d_v` (`+=`).
    /// Padded positions `>= valid_lens[b]` receive `d_q = 0` and leave `d_k`, `d_v` untouched.
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_bwd(
        &self,
        d_out: &[f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &[f32],
        lse: &[f32],
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        is_causal: bool,
        valid_lens: Option<&[usize]>,
        d_q: &mut [f32],
        d_k: &mut [f32],
        d_v: &mut [f32],
    ) -> Result<()>;

    /// Single-step (`q_len = 1`) static KV-cache attention attending `[0..=pos_offsets[b]]`.
    /// `q_step`, `out_step`: `[B, H, hd]`; `k_cache`, `v_cache`: `[B, H, cache_cap, hd]`; `lse_step`: `[B, H]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_step_fwd(
        &self,
        q_step: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        b: usize,
        cache_cap: usize,
        h: usize,
        hd: usize,
        pos_offsets: &[usize],
        out_step: &mut [f32],
        lse_step: &mut [f32],
    ) -> Result<()>;

    /// Single-step backward. Overwrites `d_q_step` (`=`) and accumulates `d_k_cache`, `d_v_cache`
    /// (`+=`) in-place over `[0..=pos_offsets[b]]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_step_bwd(
        &self,
        d_out_step: &[f32],
        q_step: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        out_step: &[f32],
        lse_step: &[f32],
        b: usize,
        cache_cap: usize,
        h: usize,
        hd: usize,
        pos_offsets: &[usize],
        d_q_step: &mut [f32],
        d_k_cache: &mut [f32],
        d_v_cache: &mut [f32],
    ) -> Result<()>;

    /// Non-causal cross-attention: `q, out`: `[B, H, t_q, hd]`, `k, v`: `[B, H, m_kv, hd]`, `lse`: `[B, H, t_q]`.
    #[allow(clippy::too_many_arguments)]
    fn cross_attn_fwd(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        out: &mut [f32],
        lse: &mut [f32],
    ) -> Result<()>;

    /// Cross-attention backward. Overwrites `d_q` (`=`) and accumulates `d_k`, `d_v` (`+=`).
    #[allow(clippy::too_many_arguments)]
    fn cross_attn_bwd(
        &self,
        d_out: &[f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &[f32],
        lse: &[f32],
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        d_q: &mut [f32],
        d_k: &mut [f32],
        d_v: &mut [f32],
    ) -> Result<()>;
}

/// Alignment granularity (bytes) for single-stream `DeviceBuf` reuse buckets.
pub const DEVICE_POOL_ALIGN_BYTES: usize = 256;

/// Rounds a device allocation byte size up to a multiple of [`DEVICE_POOL_ALIGN_BYTES`].
pub fn pool_bucket_bytes(byte_len: usize) -> Result<usize> {
    if byte_len == 0 {
        return Ok(0);
    }
    let rem = byte_len % DEVICE_POOL_ALIGN_BYTES;
    if rem == 0 {
        Ok(byte_len)
    } else {
        byte_len
            .checked_add(DEVICE_POOL_ALIGN_BYTES - rem)
            .ok_or_else(|| AppError::InvalidInput("DeviceBuf pool bucket overflow".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_pool_bucket_bytes() {
        assert_eq!(pool_bucket_bytes(0).unwrap(), 0);
        assert_eq!(pool_bucket_bytes(1).unwrap(), 256);
        assert_eq!(pool_bucket_bytes(255).unwrap(), 256);
        assert_eq!(pool_bucket_bytes(256).unwrap(), 256);
        assert_eq!(pool_bucket_bytes(257).unwrap(), 512);
        assert_eq!(pool_bucket_bytes(1024).unwrap(), 1024);
        assert!(pool_bucket_bytes(usize::MAX).is_err());
    }

    fn tier1_lab_v3_model() -> ModelConfig {
        ModelConfig {
            vocab_size: 32768,
            ctx_len: 1024,
            d_model: 640,
            n_heads: 10,
            d_ff: 1792,
            n_layers: 12,
            mono_layers: 3,
            dual_enc_layers: 4,
            dual_dec_layers: 8,
            latent_steps: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        }
    }

    fn tier2_prod_model() -> ModelConfig {
        ModelConfig {
            vocab_size: 32768,
            ctx_len: 2048,
            d_model: 1024,
            n_heads: 16,
            d_ff: 2816,
            n_layers: 16,
            mono_layers: 4,
            dual_enc_layers: 4,
            dual_dec_layers: 8,
            latent_steps: 32,
            rope_theta: 50000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        }
    }

    #[test]
    fn test_pad_to_multiple_of_32_and_gemm_plan_key() {
        assert_eq!(pad_to_multiple_of_32(0).unwrap(), 0);
        assert_eq!(pad_to_multiple_of_32(1).unwrap(), 32);
        assert_eq!(pad_to_multiple_of_32(31).unwrap(), 32);
        assert_eq!(pad_to_multiple_of_32(32).unwrap(), 32);
        assert_eq!(pad_to_multiple_of_32(33).unwrap(), 64);
        assert_eq!(pad_to_multiple_of_32(640).unwrap(), 640);
        assert_eq!(pad_to_multiple_of_32(1025).unwrap(), 1056);
        assert!(pad_to_multiple_of_32(usize::MAX).is_err());

        let k1 = GemmPlanKey::padded_32(17, 640, 1790, false, true).unwrap();
        let k2 = GemmPlanKey::new(32, 640, 1792, false, true);
        let k3 = GemmPlanKey::new(32, 640, 1792, true, true);
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);

        let mut set = HashSet::new();
        set.insert(k1);
        assert!(set.contains(&k2));
        assert!(!set.contains(&k3));
    }

    #[test]
    fn test_map_row_major_gemm_to_col_major_all_transposes() {
        let m = 16;
        let n = 640;
        let k = 1792;

        // N, N
        let nn = map_row_major_gemm_to_col_major(m, n, k, false, false);
        assert!(!nn.op_first_transpose && !nn.op_second_transpose);
        assert_eq!((nn.first_rows, nn.first_cols, nn.first_ld), (n, k, n));
        assert_eq!((nn.second_rows, nn.second_cols, nn.second_ld), (k, m, k));
        assert_eq!((nn.out_rows, nn.out_cols, nn.out_ld), (n, m, n));

        // N, T
        let nt = map_row_major_gemm_to_col_major(m, n, k, false, true);
        assert!(nt.op_first_transpose && !nt.op_second_transpose);
        assert_eq!((nt.first_rows, nt.first_cols, nt.first_ld), (k, n, k));
        assert_eq!((nt.second_rows, nt.second_cols, nt.second_ld), (k, m, k));

        // T, N
        let tn = map_row_major_gemm_to_col_major(m, n, k, true, false);
        assert!(!tn.op_first_transpose && tn.op_second_transpose);
        assert_eq!((tn.first_rows, tn.first_cols, tn.first_ld), (n, k, n));
        assert_eq!((tn.second_rows, tn.second_cols, tn.second_ld), (m, k, m));

        // T, T
        let tt = map_row_major_gemm_to_col_major(m, n, k, true, true);
        assert!(tt.op_first_transpose && tt.op_second_transpose);
        assert_eq!((tt.first_rows, tt.first_cols, tt.first_ld), (k, n, k));
        assert_eq!((tt.second_rows, tt.second_cols, tt.second_ld), (m, k, m));
    }

    #[test]
    fn test_static_kv_and_activation_arena_sizing_tier1_and_tier2() {
        let t1 = tier1_lab_v3_model();
        let kv1 = StaticKvArenaLayout::new(&t1, 16).unwrap();
        // [12, 16, 10, 1024+16, 64] = 127_795_200 elems
        assert_eq!(kv1.seq_cap, 1040);
        assert_eq!(kv1.head_dim, 64);
        assert_eq!(kv1.elems_per_tensor, 12 * 16 * 10 * 1040 * 64);
        assert_eq!(kv1.k_cache_bytes, kv1.elems_per_tensor * 2);
        assert_eq!(kv1.v_cache_bytes, kv1.elems_per_tensor * 2);
        assert_eq!(kv1.dk_cache_bytes, kv1.elems_per_tensor * 4);
        assert_eq!(kv1.dv_cache_bytes, kv1.elems_per_tensor * 4);
        assert_eq!(kv1.total_bytes, kv1.elems_per_tensor * 12);

        let act1_full = ActivationArenaLayout::new(&t1, 16, false).unwrap();
        let act1_ckpt = ActivationArenaLayout::new(&t1, 16, true).unwrap();
        assert_eq!(
            act1_full.per_layer_token_bytes,
            8 * 640 * 2 + 3 * 1792 * 2 + (10 + 2) * 4
        );
        assert_eq!(act1_full.rollout_bytes, act1_ckpt.rollout_bytes);
        assert!(act1_ckpt.prefill_bytes < act1_full.prefill_bytes / 4);

        let t2 = tier2_prod_model();
        let kv2 = StaticKvArenaLayout::new(&t2, 8).unwrap();
        assert_eq!(kv2.seq_cap, 2080);
        assert_eq!(kv2.head_dim, 64);
        assert_eq!(kv2.elems_per_tensor, 16 * 8 * 16 * 2080 * 64);
        assert_eq!(kv2.total_bytes, kv2.elems_per_tensor * 12);

        let act2_full = ActivationArenaLayout::new(&t2, 8, false).unwrap();
        let act2_ckpt = ActivationArenaLayout::new(&t2, 8, true).unwrap();
        assert_eq!(
            act2_full.per_layer_token_bytes,
            8 * 1024 * 2 + 3 * 2816 * 2 + (16 + 2) * 4
        );
        assert_eq!(act2_full.rollout_bytes, act2_ckpt.rollout_bytes);
        assert!(act2_ckpt.prefill_bytes < act2_full.prefill_bytes / 4);
        assert!(StaticKvArenaLayout::new(&t1, 0).is_err());
        assert!(ActivationArenaLayout::new(&t1, 0, false).is_err());
    }

    #[test]
    fn test_estimate_prefill_checkpointing_policy() {
        const GIB: usize = 1024 * 1024 * 1024;
        let t1 = tier1_lab_v3_model();
        let t2 = tier2_prod_model();

        // Mode parsing
        assert_eq!(
            GradCheckpointMode::parse("auto").unwrap(),
            GradCheckpointMode::Auto
        );
        assert_eq!(
            GradCheckpointMode::parse("ON").unwrap(),
            GradCheckpointMode::On
        );
        assert_eq!(
            GradCheckpointMode::parse("off").unwrap(),
            GradCheckpointMode::Off
        );
        assert!(GradCheckpointMode::parse("maybe").is_err());

        // Tier 1 on empty 40 GiB A100: stays well below 80% -> prefill recompute OFF.
        let (d1, est1) =
            estimate_prefill_checkpointing(GradCheckpointMode::Auto, 40 * GIB, 40 * GIB, &t1, 16)
                .unwrap();
        assert!(!d1.prefill_checkpoint);
        assert!(!d1.rollout_checkpoint);
        assert!(est1.projected_total_bytes < est1.threshold_bytes);
        assert!(est1.projected_total_bytes > 4 * GIB && est1.projected_total_bytes < 12 * GIB);

        // Explicit ON enables prefill recompute only; rollout stays false.
        let (d_on, _) =
            estimate_prefill_checkpointing(GradCheckpointMode::On, 80 * GIB, 80 * GIB, &t1, 16)
                .unwrap();
        assert!(d_on.prefill_checkpoint);
        assert!(!d_on.rollout_checkpoint);

        // Explicit OFF disables prefill recompute even when VRAM is tight.
        let (d_off, _) =
            estimate_prefill_checkpointing(GradCheckpointMode::Off, GIB, 40 * GIB, &t2, 16)
                .unwrap();
        assert!(!d_off.prefill_checkpoint);
        assert!(!d_off.rollout_checkpoint);

        // Tier 2 on 40 GiB A100 with 16 GiB free (24 GiB already occupied) exceeds 80% -> auto ON.
        let (d2_tight, est2_tight) =
            estimate_prefill_checkpointing(GradCheckpointMode::Auto, 16 * GIB, 40 * GIB, &t2, 8)
                .unwrap();
        assert!(d2_tight.prefill_checkpoint);
        assert!(!d2_tight.rollout_checkpoint);
        assert!(est2_tight.projected_total_bytes > est2_tight.threshold_bytes);

        // Tier 2 on fresh 80 GiB A100 fits comfortably -> auto OFF.
        let (d2_80, est2_80) =
            estimate_prefill_checkpointing(GradCheckpointMode::Auto, 80 * GIB, 80 * GIB, &t2, 8)
                .unwrap();
        assert!(!d2_80.prefill_checkpoint);
        assert!(!d2_80.rollout_checkpoint);
        assert!(est2_80.projected_total_bytes < est2_80.threshold_bytes);

        // Degenerate total_bytes == 0 conservatively enables prefill recompute (still never rollout).
        let (d_zero, _) =
            estimate_prefill_checkpointing(GradCheckpointMode::Auto, 0, 0, &t1, 16).unwrap();
        assert!(d_zero.prefill_checkpoint);
        assert!(!d_zero.rollout_checkpoint);
    }

    #[test]
    fn test_half_precision_and_dynamic_grad_scaler() {
        assert_eq!(
            HalfPrecision::from_compute_capability(7, 5).unwrap(),
            HalfPrecision::Fp16
        );
        assert_eq!(
            HalfPrecision::from_compute_capability(8, 0).unwrap(),
            HalfPrecision::Bf16
        );
        assert_eq!(
            HalfPrecision::from_compute_capability(8, 9).unwrap(),
            HalfPrecision::Bf16
        );
        assert!(HalfPrecision::from_compute_capability(7, 0).is_err());
        assert!(HalfPrecision::from_compute_capability(6, 1).is_err());

        for hp in [HalfPrecision::Bf16, HalfPrecision::Fp16] {
            let b1 = hp.f32_to_bits(1.5);
            assert_eq!(hp.bits_to_f32(b1), 1.5);
            assert_eq!(hp.quantize_f32(0.0), 0.0);
        }
        assert!(HalfPrecision::Fp16.quantize_f32(70000.0).is_infinite());

        let mut bf_scaler = DynamicGradScaler::for_precision(HalfPrecision::Bf16);
        assert!(!bf_scaler.is_enabled());
        assert_eq!(bf_scaler.scale(), 1.0);
        bf_scaler.update(false);
        assert_eq!(bf_scaler.scale(), 1.0);
        assert_eq!(bf_scaler.skipped_steps(), 0);
        assert_eq!(bf_scaler.consecutive_skips(), 0);

        let mut fp_scaler = DynamicGradScaler::for_precision(HalfPrecision::Fp16);
        assert!(fp_scaler.is_enabled());
        assert_eq!(fp_scaler.scale(), 256.0);
        assert_eq!(fp_scaler.consecutive_skips(), 0);
        fp_scaler.update(false);
        assert_eq!(fp_scaler.scale(), 128.0);
        assert_eq!(fp_scaler.skipped_steps(), 1);
        assert_eq!(fp_scaler.consecutive_skips(), 1);
        for _ in 0..20 {
            fp_scaler.update(false);
        }
        assert_eq!(fp_scaler.scale(), 1.0);
        assert_eq!(fp_scaler.consecutive_skips(), 21);
        assert!(fp_scaler.consecutive_skips() >= FP16_MAX_CONSECUTIVE_SKIPS);
        fp_scaler.update(true);
        assert_eq!(fp_scaler.consecutive_skips(), 0);
        for _ in 0..199 {
            fp_scaler.update(true);
        }
        assert_eq!(fp_scaler.scale(), 2.0);
        for _ in 0..(200 * 20) {
            fp_scaler.update(true);
        }
        assert_eq!(fp_scaler.scale(), 1024.0);
    }
}
