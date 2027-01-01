[English](changelog.md) | [Tiếng Việt](changelog.vi.md)

# Version & Technology History — `jepa-rs`

This document tracks the evolution of the **`jepa-rs`** training engine from its pure-Rust CPU reference core (`v0.0.1`) to **`v0.4.1`**. Each milestone records:
1. **Technologies & techniques applied** (with links to primary papers, standards, and internal modules).
2. **Problems & bottlenecks solved**.
3. **Verification results & real-world measurements**.

> **Reference Baseline (PyTorch Trainer):** On the 12-layer recipe (`d_model=640`, `n_heads=10`, `d_ff=1792`, `ctx_len=1024`, `latent_steps=16`, `batch_size=16`, `grad_accum=2`, `15,000` Phase 2 SST steps on an NVIDIA A100), the reference PyTorch trainer ran for **>13 hours without finishing** due to `16 × 12 = 192` `torch.utils.checkpoint` recompute frames per microbatch, repeated `torch.cat` KV-cache allocations on every `q_len=1` rollout step, and exact-length QA bucketing fragmenting `B=16` batches into sequential `B=1` launches with continuous `.item()` CPU–GPU stream synchronizations.

---

## Evolution Summary (`v0.0.1` → `v0.4.1`)

| Version | Scope / Architecture | Verification / Performance | Key Milestone |
|---|---|---|---|
| **`v0.0.1`** *(CPU Reference Core)* | Pure-`std` Rust `FP32` · `0` proc-macro | PyTorch & finite-diff parity **`< 1e-4`** | Built-in YAML, JSON, `.safetensors`, `JEPQ` v1 `.jbin`, `ChaCha20Rng`, hand-written forward/backward for `JEPAReasoner`, `MonoTalker`, `DualTalker`, `LoRA`, `VICReg`, `SIGReg`, `InfoNCE`, `AdamW`, `EMA` |
| **`v0.0.2`** *(CUDA `sm_80` — V3.0)* | Single-arch NVIDIA A100 `sm_80` | **`89/89`** CUDA self-tests · **>20×** speedup vs PyTorch on A100 (>13h → <1h) | Direct CUDA Driver API (`libcuda`) + `cuBLASLt` BF16→FP32, 6 custom `.cu` modules, `StaticKvArena` 0-copy BPTT rollout, Batched Masked Varlen QA, `MetricsDevBuf` 0-sync inner loop, `--warm-resume-weights` |
| **`v0.0.3`** *(Skydive Duo V3.1 & Multi-CTA)* | A100 `sm_80` + CPU Reference | `54` Rust tests · `19` CPU self-tests · `91` Python parity tests | 12-layer `DualTalker` decoder (`dual_decoder_lr_scale`), LS-JEPA Phase 2B replay (`phase2b_replay_frac`), Stage 3A masked backbone freeze (`stage3a_freeze_frac`, per-parameter `__meta__.steps` AdamW), 9 multi-CTA tiled `VICReg`/`Uniformity` kernels |
| **`v0.1.0`** *(Open-Source `jepa-rs`)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`69/69`** Rust tests · **`19/19`** CPU & **`95+`** CUDA self-tests · Linux + Windows CI | Multi-arch `sm_80+` `.fatbin` + PTX (`Ampere`/`Ada`/`Hopper`/`Blackwell`), `--device cuda[:N]`, dynamic per-GPU opt-in shared memory (`plan_sigreg_smem`), `CudaDualTalker` block gradient checkpointing (16–24 GB GPUs), native **`jepa-rs phase1`** completing the 4-stage CLI, domain-agnostic presets & bilingual docs |
| **`v0.2.0`** *(ASM-Muon, PolarReg & Parity CLI)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | `89/89` Rust tests · `19/19` CPU self-tests · `nvcc` 6 `.fatbin` verified | Opt-in Hybrid **`ASM-Muon` + `AdamW`** optimizer (50% less 2D state VRAM), pure-`FP32` **`Weak-SIGReg`** & Thrust-free **`PolarReg`**, **`LS-JEPA`** multi-horizon rollout drift telemetry (`K=1,4,8,16`) & convex endpoint anchor, and **`NumericBridge`** per-layer **`jepa-rs parity`** CLI (6th subcommand) |
| **`v0.2.1`** *(Turing `sm_75` FP16 & GradScaler)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`103/103`** T4 CUDA self-tests · **`4/4`** T4 `parity` modes · **`57.9s`** build (`0` warnings) | Native **Turing `sm_75` (`Tesla T4`, RTX 20xx)** support via `-DJEPA_USE_FP16=1` dual fatbins, `cuBLASLt` `CUDA_R_16F`→`FP32` accumulate, single-pass `scale_f32_inplace_kernel`, and **`DynamicGradScaler`** (disabled / 0-sync on Ampere+ BF16) |
| **`v0.3.0`** *(`AF-Muon` & `WeaveProfiler`)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`106/106`** prod + **`107/107`** weave T4 CUDA self-tests · **`4/4`** T4 `parity` modes · **`56–58s`** build (`0` warnings) | AdamW-Free **`AF-Muon`** optimizer (`optimizer_kind=2`, **-20.4% VRAM vs `ASM-Muon`**, **-50% vs `AdamW`**) + compile-time gated **`WeaveProfiler`** (`--features cuda,weave-profile`, 1 reg/warp, 0 smem, Perfetto JSON export) |
| **`v0.3.1`** *(Coalesced `FP32` `vicreg_tiled`)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`108/108`** prod + **`109/109`** weave T4 CUDA self-tests · `d=640` parity `0.000e0` / `2.05e-8` · **`56.8s`** build (`0` warnings) | Coalesced 32-col `FP32` `vicreg_center_and_var` + pure-`FP32` `vicreg_cov_*`/`vicreg_unif_*` + 1-pass `vicreg_unif_bwd` + `WeaveProfiler` `unif_dots`/`unif_bwd` + `d=640` parity self-test |
| **`v0.4.0`** *(`StepJEPA` & `A²-JEPA` Scope 1)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`111/111`** prod + **`112/112`** weave T4 CUDA self-tests · V3.1 (`4/4`) + V4 `phase2` + tight `ctx=8` T4 `parity` · V3.1→V4 warm-resume E2E (`grad_accum=2`) · **`1m 01s`** build (`0` warnings) | Optional `JEPQ` v2 `STEP_QA` (`kind = 5`), domain-agnostic `StepHeads` / `CudaStepHeads`, `DualTalker` `step_slot_emb`, 14 strict-`FP32` step-head CUDA kernels, 15-slot `MetricsDevBuf`, Phase 2 `--step-qa`, V4 `parity --mode phase2` & Step-QA self-tests |
| **`v0.4.1`** *(Turing `sm_75` FP16 Scale-1 Guard)* | **Current** · Rust `2024` (`1.85+`) · `AGPL-3.0-only` | Local CPU unit tests, `self-test --device cpu`, and `JEPA_CUDA_CHECK_ONLY=1` clippy clean (Colab T4 hardware re-run pending) | Decouples `check_finite` from `grad_scale == 1.0` so FP16 never drops NaN/Inf protection at `min_scale = 1.0`, hardens `DynamicGradScaler` (`256` init / `1024` max), adds `20`-skip fail-fast abort, and adds `cuda_fp16_scale1_nan_guard` self-test |

---

## Detailed Version Notes

### `v0.0.1` — Pure-Rust CPU Reference Core (`0` proc-macro)
- **Technologies & techniques applied:**
  - **JEPA for language modeling** inspired by [I-JEPA (`arXiv:2301.08243`)](https://arxiv.org/abs/2301.08243) and [V-JEPA (`arXiv:2404.08471`)](https://arxiv.org/abs/2404.08471), built on standard Transformer blocks: [RMSNorm (`arXiv:1910.07467`)](https://arxiv.org/abs/1910.07467), [half-split RoPE (`arXiv:2104.09864`)](https://arxiv.org/abs/2104.09864), and [SwiGLU (`arXiv:2002.05202`)](https://arxiv.org/abs/2002.05202).
  - Pure-`std` implementations (only `memmap2 =0.9.5` and `half =2.4.1`, **0 proc-macro crates**): YAML subset parser, JSON parser/serializer, atomic [HuggingFace Safetensors](https://huggingface.co/docs/safetensors/index) I/O, `JEPQ` v1 binary QA reader (see [`data-formats.md`](data-formats.md)), and deterministic [ChaCha20 (RFC 8439)](https://datatracker.ietf.org/doc/html/rfc8439) RNG.
  - Hand-written forward/backward passes for [`JEPAReasoner`](../src/model/reasoner.rs), [`MonoTalker`](../src/model/mono_talker.rs), [`DualTalker`](../src/model/dual_talker.rs), and [LoRA (`arXiv:2106.09685`)](https://arxiv.org/abs/2106.09685).
  - Full collapse-prevention loss suite & optimizer: [VICReg (`arXiv:2105.04906`)](https://arxiv.org/abs/2105.04906), [Hypersphere Uniformity (`arXiv:2005.10242`)](https://arxiv.org/abs/2005.10242), **SIGReg** (17-knot `FP64` Epps-Pulley ECF quadrature), [InfoNCE (`arXiv:1807.03748`)](https://arxiv.org/abs/1807.03748), [AdamW (`arXiv:1711.05101`)](https://arxiv.org/abs/1711.05101), and cosine backbone-only EMA.
- **Problem solved:** Provided a self-contained `FP32` mathematical oracle that compiles and tests cleanly on CPU without PyTorch, `libtorch`, `bindgen`, or C++ SDKs, anchoring parity for every downstream CUDA kernel.
- **Results:**
  - All ops, losses, optimizer steps, EMA updates, and BPTT rollouts match finite differences and the PyTorch reference within `max_abs_diff < 1e-4`.
  - Exact key compatibility with Safetensors alphabetical tied-weight deduplication (`lm_head.weight` / `tok_emb.weight`).

---

### `v0.0.2` — CUDA `sm_80` Acceleration Engine (V3.0)
- **Technologies & techniques applied:**
  - Direct CUDA Driver API (`libcuda`) + `cuBLASLt` (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F` accumulation) in [`src/backend/cuda_ffi.rs`](../src/backend/cuda_ffi.rs) and [`src/backend/cuda.rs`](../src/backend/cuda.rs) without heavy ML crate stacks (`candle`/`cudarc`).
  - Ampere mixed-precision policy: `FP32` master weights, `BF16` shadow weights updated in-place inside `adamw_step_and_cast_bf16`, and `FP32` kept for RMSNorm/HybridNorm, RoPE, softmax accumulators, LoRA, losses, AdamW, EMA, and global gradient norm.
  - Six custom CUDA C++ kernel modules: `norm_rope.cu`, `swiglu.cu`, [`flash_attn.cu`](../cuda/flash_attn.cu) (online-softmax tiling following [FlashAttention-2 (`arXiv:2307.08691`)](https://arxiv.org/abs/2307.08691)), [`cross_attn.cu`](../cuda/cross_attn.cu), [`losses.cu`](../cuda/losses.cu), and `optim_ema.cu`.
  - **`StaticKvArena` (0-copy BPTT rollout):** single upfront `[n_layers, B_max, n_heads, ctx_len + M, head_dim]` allocation; prefill writes `[0..t0[b]]`, rollout steps write in-place at `t0[b] + s`, and backward accumulates `dK`/`dV` directly without `torch.cat`.
  - **Batched Masked Varlen QA & `MetricsDevBuf`:** packs full `B=16` QA batches (padded to multiples of 32 with exact `valid_len[b]` masking), uses counter-based **Philox 4×32-10** PRNG for exact dropout mask replay, and accumulates metrics on GPU to eliminate inner-loop `cudaStreamSynchronize` stalls.
  - `--warm-resume-weights` support for continuing directly from an interrupted Python `latest/` checkpoint.
- **Problem solved:** Eliminated the **>13-hour** Phase 2 SST bottleneck caused by 192 recompute frames, repeated `torch.cat` KV-cache copies, `B=1` bucketing fragmentation, and per-step `.item()` synchronizations.
- **Results:**
  - **`89/89`** CUDA hardware self-tests passed on Google Colab A100 (`sm_80`).
  - Phase 2 training throughput accelerated **>20×** vs PyTorch on A100, dropping runs from >13 hours unfinished to under an hour (e.g., resuming steps `13350 → 15000` decreased loss smoothly from `0.536 → 0.452`).

---

### `v0.0.3` — Skydive Duo V3.1 & Multi-CTA Tiled `VICReg`/`Uniformity`
- **Technologies & techniques applied:**
  - **Skydive Duo V3.1 recipe:** scaled `DualTalker` decoder to 12 layers (`dual_dec_layers=12`) with independent `dual_decoder_lr_scale`.
  - **LS-JEPA Phase 2B Replay (`phase2b_replay_frac`):** mixes pretraining batches directly into Phase 2B to preserve base representations during QA alignment.
  - **Stage 3A Masked Backbone Freeze (`stage3a_freeze_frac`):** freezes the decoder backbone during initial Stage 3A warmup so latent bridges (`latent_encoder.*`, `cross_attn.*`, `cross_attn_norm.*`) stabilize first, persisting per-parameter `__meta__.steps` in `optimizer.safetensors` for exact AdamW bias correction upon unfreeze.
  - **9 multi-CTA tiled `VICReg`/`Uniformity` kernels** in [`cuda/losses.cu`](../cuda/losses.cu), replacing the legacy 1-CTA `vicreg_unif_fwd_bwd_kernel` with parallel multi-CTA reductions across all GPU SMs.
- **Problem solved:** Removed the 1-CTA regularization bottleneck at larger batch sizes, fixed AdamW bias-correction drift on staged unfreezing, and prevented forgetting during Phase 2B alignment.
- **Results:**
  - `54` Rust tests, `19` CPU self-tests, and `91` Python parity tests passing 100%.
  - [`test_masked_unfreeze_tracks_per_param_steps_and_safetensors_roundtrip`](../src/train/mod.rs) confirms unfreezing at step 4 updates frozen weights identically to a fresh `AdamWState` at `t = 1`.

---

### `v0.1.0` — Standalone Open-Source `jepa-rs` Release (`AGPL-3.0-only`)
- **Technologies & techniques applied:**
  - **Rust `2024` Edition (`rust-version = "1.85"`):** strict `unsafe extern "C"`, explicit inner `unsafe { ... }` blocks inside all `unsafe fn` (`unsafe_op_in_unsafe_fn`), `cargo::...` directives in [`build.rs`](../build.rs), and zero `std::env::set_var` in tests.
  - **Multi-architecture `sm_80+` CUDA build system ([`src/cuda_build_spec.rs`](../src/cuda_build_spec.rs), [`build.rs`](../build.rs)):**
    - Migrated from single-arch `.cubin` to **multi-arch `.fatbin` + forward-compatible PTX** on the highest SM (`Ampere sm_80/86`, `Ada sm_89`, `Hopper sm_90`, `Blackwell sm_100/120`).
    - Auto-intersects `[80, 86, 89, 90, 100, 120]` with `nvcc --list-gpu-code` (skipping `sm_90a`/`sm_100a` suffixes), honors `JEPA_CUDA_ARCHS=native` or custom lists (`80,89`), and supports `JEPA_CUDA_CHECK_ONLY=1` for toolkit-free typechecking.
    - Cross-platform linkers for Linux (`/usr/local/cuda/lib64`, `/usr/lib64-nvidia`, `lib64/stubs` link-time only) and Windows MSVC (`lib/x64`).
  - **Multi-GPU Selection & Dynamic Opt-In Shared Memory ([`src/backend/mod.rs`](../src/backend/mod.rs), [`src/backend/cuda.rs`](../src/backend/cuda.rs)):**
    - Parses `--device cpu|cuda|cuda:<N>` (`DeviceSpec::parse`), checks `cuDeviceGetCount` and `cc_major >= 8` before context creation.
    - Queries `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97` per GPU instead of a hardcoded A100 `163 KB` ceiling; `plan_sigreg_smem` and `int cache_u` in `sigreg_epps_pulley_fwd_bwd_kernel` automatically disable projection caching on `99 KB` consumer GPUs (`sm_86`/`sm_89`).
  - **`CudaDualTalker` Block Gradient Checkpointing ([`src/model/cuda_model.rs`](../src/model/cuda_model.rs)):**
    - `estimate_dual_checkpointing` accounts for `DualTalker`, `AdaptedReasoner` + `RefReasoner`, `StaticKvArena`, concurrent Stage 3B activation arena, and encoder/decoder caches against `75%` of free VRAM (`80%` of total VRAM for Reasoner prefill).
    - When enabled, saves only BF16 block input boundaries and deterministically recomputes each block in reverse order during backward, fitting 12-layer Dual-Talker runs on 16–24 GB GPUs (RTX 3090/4090, Colab L4).
  - **Native Phase 1 Pretraining Engine (`jepa-rs phase1`):**
    - Adds [`ReasonerPhase1`](../src/model/phase1.rs), `CudaReasonerPhase1`, [`run_phase1`](../src/train/phase1.rs), and `run_phase1_cuda` (tied/untied `lm_head.weight`, `drop_last = false` partial-tail validation safe for `0 < val_ds.len() < batch_size`, and CPU/CUDA `loss_scale.is_finite()` + target-bounds validation).
    - Case-insensitive, boundary-safe split discovery (`discover_train_shards` / `discover_val_shards`) prevents validation leakage on mixed directories.
  - **Open-Source Hygiene:** Lean 5-command CLI (`phase1`, `phase2`, `mono`, `dual`, `self-test` — `parity-dump` removed), `--help`/`-h` support on root and subcommands, domain-agnostic `Option<DataConfig>`, 3 preset YAML configs (`configs/`), wire-format spec [`data-formats.md`](data-formats.md), executable strict-LF [`scripts/build_cuda.sh`](../scripts/build_cuda.sh) (`100755`), and free GitHub Actions CI (`ubuntu-latest` + `windows-latest`).
- **Problem solved:** Turned a single-GPU internal Colab trainer into a portable, standalone, domain-agnostic open-source engine spanning `16 GB` consumer GPUs to `H100`/`B200` across all 4 training stages with zero Python runtime or test dependencies.
- **Results:**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --all-targets -- -D warnings`: **PASS (0 warnings)**
  - `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda --all-targets -- -D warnings`: **PASS (0 warnings)**
  - `cargo test`: **`69/69` PASS** (18 unit + 51 integration, including full `phase1 -> phase2 -> mono -> dual` pipeline test)
  - `jepa-rs self-test --device cpu`: **`19/19` PASS** (plus new `cuda_dual_talker_ckpt_*` and `cuda_phase1_*` CUDA self-test sections)
  - Hygiene audit: `0` proc-macro crates, `0` private strings, `0` `\r` bytes in `cuda/*`, `scripts/build_cuda.sh`, and `docs/*.md`, preserving [`AGPL-3.0-only`](../LICENSE).

> *Environment note:* On toolkit-free hosts, `--features cuda` is verified via `JEPA_CUDA_CHECK_ONLY=1`; full `nvcc` `.fatbin` compilation and `jepa-rs self-test --device cuda` run on `sm_80+` GPU hosts via `./scripts/build_cuda.sh`.

---

### `v0.2.0` — Hybrid `ASM-Muon`, `Weak-SIGReg` / `PolarReg`, `LS-JEPA` Drift & `jepa-rs parity` CLI
- **Technologies & techniques applied:**
  - **Hybrid `ASM-Muon` + `AdamW` Optimizer ([`arXiv:2612.34357`](https://arxiv.org/abs/2612.34357), [`src/optim/muon.rs`](../src/optim/muon.rs), [`cuda/optim_ema.cu`](../cuda/optim_ema.cu)):** Opt-in via `train.optimizer: asm_muon` (`muon_momentum`, `muon_nesterov`, `muon_ns_steps`, `muon_theta_peak`). Routes 2D hidden matrices to single-buffer `ASM-Muon` (quintic Newton–Schulz with short-side Gram optimization, BF16-operand / FP32-accumulate contract, angle-scheduled step with Frobenius norm floor, decoupled weight decay scaled by `lr_eff * wd`), while keeping embeddings, 1D norms, scalars, and LoRA adapters on `AdamW`. Supported uniformly across `phase1`, `phase2`, `mono`, and `dual` (including Stage 3A masked freeze) with `__meta__.optimizer_kind` in `optimizer.safetensors` and zero inner-loop D2H syncs.
  - **`Weak-SIGReg` ([`arXiv:2603.05924`](https://arxiv.org/abs/2603.05924), [`src/losses/weak_sigreg.rs`](../src/losses/weak_sigreg.rs)) & `PolarReg` ([`arXiv:2611.31216`](https://arxiv.org/abs/2611.31216), [`src/losses/polarreg.rs`](../src/losses/polarreg.rs), [`cuda/losses.cu`](../cuda/losses.cu)):** Opt-in via `train.reg_mode: sigreg | weak_sigreg | polarreg`. `Weak-SIGReg` replaces `FP64` `sin`/`cos` Epps–Pulley loops with pure-`FP32` sketched covariance matching against exact Gram target $G = \hat{D}^T \hat{D}$. `PolarReg` decouples hypersphere directional quantile matching ($\mathcal{C}_d$ via Student-$t_\nu$ / Hill Cornish–Fisher) from pre-L2 `Predictor` radial quantile matching ($\tilde{Q}_{\chi_d}$ via Wilson–Hilferty + Acklam `normal_icdf`) using a Thrust-free power-of-2 bitonic sort over capped-512 even-stride subsamples so $\langle \nabla \mathcal{L}_{\text{SST}}, \nabla \ell_{\text{rad}} \rangle \equiv 0$.
  - **`LS-JEPA` Multi-Horizon Rollout Drift Telemetry & Endpoint Anchor ([`arXiv:2612.40732`](https://arxiv.org/abs/2612.40732), [`src/train/collapse.rs`](../src/train/collapse.rs)):** Logs `drift_loss_k{k}`, `rel_drift_k{k}_pct`, and `rel_drift_pct` across `K = [1, 4, 8, 16]` on Phase 2 checkpoint saves against the EMA target reasoner (zero inner-loop overhead). Adds opt-in `train.endpoint_loss_weight` (default `0.0`) blending the final rollout step `s = rollout_ks[b] - 1` strictly inside `rollout_loss_weight` without overwriting trajectory gradients.
  - **`NumericBridge` Per-Layer Cross-Backend Parity CLI ([`arXiv:2612.41334`](https://arxiv.org/abs/2612.41334), [`src/train/parity.rs`](../src/train/parity.rs)):** Adds the 6th public CLI subcommand `jepa-rs parity --config <yaml> [--ckpt <safetensors>] [--target-ckpt <safetensors>] [--mode phase1|phase2|mono|dual] [--device cuda|cuda:<N>|cpu] [--seed 20261229] [--cos-tol 1e-3] [--abs-tol 5e-2] [--json-out <path>]`. Pure-`std` (`0` `unsafe`, `f64` accumulation), traces forward layers, rollout steps, loss, per-parameter `grad.<name>`, and `param_grads.all`, pinpointing `first_divergent_stage` and classifying `nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, or `bf16_rounding_drift`.
- **Backward compatibility:** Default values (`optimizer: adamw`, `reg_mode: sigreg`, `endpoint_loss_weight: 0.0`) preserve exact `v0.1.0` math, YAML configs, and `optimizer.safetensors` wire compatibility.
- **Verification note:** CPU test suite, `jepa-rs self-test --device cpu`, `jepa-rs parity --device cpu`, and `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda --all-targets -- -D warnings` pass with `0` warnings and `0` new crates; full `nvcc` `.fatbin` compilation and live GPU `jepa-rs self-test --device cuda` / `jepa-rs parity --device cuda` require an `sm_80+` CUDA host.

---

### `v0.2.1` — Turing `sm_75` (`FP16` Tensor Core) & `DynamicGradScaler`
- **Technologies & techniques applied:**
  - **Dual-precision CUDA compilation ([`cuda/common.cuh`](../cuda/common.cuh), [`src/cuda_build_spec.rs`](../src/cuda_build_spec.rs), [`build.rs`](../build.rs)):** Replaces raw `__nv_bfloat16` declarations across all 5 half-precision `.cu` modules (`norm_rope`, `swiglu`, `flash_attn`, `cross_attn`, `optim_ema`; `losses.cu` was already pure `FP32`/`FP64`) with `jepa_f16_t`. Compiles `sm_75..79` with `-DJEPA_USE_FP16=1` into `*_fp16.fatbin` (`__half`, un-clamped IEEE conversions so overflow propagates to `Inf`) and `sm_80+` into `*.fatbin` (`__nv_bfloat16`). Minimum supported GPU drops from `sm_80` to **`sm_75`** (`Tesla T4`, `RTX 20xx`).
  - **Runtime precision dispatch ([`src/backend/mod.rs`](../src/backend/mod.rs), [`src/backend/cuda.rs`](../src/backend/cuda.rs)):** Introduces `HalfPrecision` (`Bf16` on `sm_80+`, `Fp16` on `sm_75..79`). `CublasLtEngine` automatically selects `CUDA_R_16F` vs `CUDA_R_16BF` while preserving `CUBLAS_COMPUTE_32F` Tensor Core accumulation. Host helpers (`alloc_bf16_ones`, `download_bf16_to_f32`, `parity.rs`, and `self_test.rs`) use `HalfPrecision` seamlessly.
  - **`DynamicGradScaler` & single-pass unscale+clip ([`cuda/optim_ema.cu`](../cuda/optim_ema.cu), [`src/model/cuda_model.rs`](../src/model/cuda_model.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Adds `scale_f32_inplace_kernel` and `step_masked_scaled` / `step_all_scaled` wired into all 4 CUDA training loops (`phase1`, `phase2`, `mono`, `dual`). On `sm_75` (`FP16`), starts at `scale=1024`, skips optimizer + EMA updates and halves scale on non-finite `norm_sq`, and doubles after `200` finite steps (up to `65536`). On `sm_80+` (`BF16`), `DynamicGradScaler` is disabled (`scale = 1.0`), preserving the exact **zero-sync** inner loop.
  - **Recommended T4 recipe:** Combine `sm_75` `FP16` Tensor Cores with `v0.2.0`'s pure-`FP32` `reg_mode: weak_sigreg` (avoiding Turing's 1:32 `FP64` throttle) and `optimizer: asm_muon` (50% less 2D state VRAM inside 15 GB).
- **Problem solved:** Unlocks native GPU acceleration (`65 TFLOPS` FP16 Tensor Cores) and live `jepa-rs self-test --device cuda` / `parity --device cuda` on free-tier Colab Tesla T4 (`sm_75`) and RTX 20xx GPUs without sacrificing `BF16` performance on Ampere/Ada/Hopper/Blackwell.
- **Verification (real NVIDIA Tesla T4 `sm_75`, `14,912 MiB` on Google Colab):**
  - `JEPA_CUDA_ARCHS=75 bash scripts/build_cuda.sh`: built in **`57.92s`** (`0` warnings, 6 non-zero `*_fp16.fatbin` modules: `cross_attn`, `flash_attn`, `losses`, `norm_rope`, `optim_ema`, `swiglu`).
  - `jepa-rs self-test --device cuda`: **`103/103` PASS** (`0` failed), including FlashAttention prefill/split-K, Cross-Attention, `Weak-SIGReg`, `PolarReg`, `ASM-Muon`, `scale_f32_inplace`, and all E2E Phase 1 / Phase 2 / Mono / Dual + LoRA checks.
  - `jepa-rs parity --device cuda`: **`4/4` modes** (`phase1`, `phase2`, `mono`, `dual`) plus `weak_sigreg` and `polarreg` **PASS** (`first_div=none`, `0` NaN, `1-cos` between `1e-8` and `1e-6`).
  - `ASM-Muon + Weak-SIGReg + Endpoint + DynamicGradScaler` E2E + `--resume`: `fp16_scale=1024`, `skip=0`, `optimizer_kind=1`, Phase 1 losses matching CPU `FP32` to 5 significant digits (`4.88174 / 4.87717`).
  - Fixed `parity --mode phase1` header label to print runtime `gpu.half_precision().name()` (`cuda:0(fp16)` on `sm_75`).
- **Backward compatibility:** 100% compatible with `v0.1.0` and `v0.2.0` configs, CLI flags, and `.safetensors` checkpoints. Zero new external crates and zero `<thrust/...>` headers.

---

### `v0.3.0` — AdamW-Free `AF-Muon` Optimizer & Compile-Time `WeaveProfiler`
- **Technologies & techniques applied:**
  - **`AF-Muon` Optimizer ([`arXiv:2610.01395`](https://arxiv.org/abs/2610.01395), [`src/optim/muon.rs`](../src/optim/muon.rs), [`cuda/optim_ema.cu`](../cuda/optim_ema.cu)):** Opt-in via `train.optimizer: af_muon` (`optimizer_kind = 2`, `af_muon_cap = 4.0`, `af_muon_eps = 1e-8`, `af_muon_aux_lr_scale = 1.0`). Completely removes `AdamW` second-moment `v` buffers across the entire model: 2D hidden matrices reuse quintic Newton–Schulz (`AsmMuon`), vocabulary tables (`tok_emb.weight`, `lm_head.weight`) use per-row **support-aware finite-cap LMO** with exact 28-step `f64` KKT bisection (`af_muon_vocab_lmo_step_and_cast_bf16_kernel`, 1 CTA/row, `256 B` smem), and 1D norms/scalars/`lora_*` use RMS-normalized updates (`af_muon_rms1d_update_and_cast_bf16_kernel`, reusing `muon_momentum_and_norm_sq_kernel` with 0 D2H syncs). Cuts optimizer state VRAM on 12L `d=640, V=32768, d_ff=1792` from `~656 MB` (`AdamW`) → `~412 MB` (`ASM-Muon`) → **`~328 MB` (`AF-Muon`, -20.4% vs `ASM-Muon`, -50.0% vs `AdamW`)**.
  - **`WeaveProfiler` Intra-Kernel Warp Timeline Profiler ([`arXiv:2612.06990`](https://arxiv.org/abs/2612.06990), [`cuda/weave_prof.cuh`](../cuda/weave_prof.cuh), [`src/train/weave_profile.rs`](../src/train/weave_profile.rs)):** Compile-time gated via `--features cuda,weave-profile` (`JEPA_WEAVE_PROFILE=1` in `scripts/build_cuda.sh`), guaranteeing strictly **0% overhead** in default release builds. Uses 1 × 32-bit register cursor per warp, `0` bytes shared memory, `0` cross-warp atomics, `%globaltimer` ns clock, and cache-streaming `st.global.cs.v4.u32` 16-byte stores across `flash_attn.cu`, `cross_attn.cu`, and `losses.cu`. CLI flags `--weave-profile-out <path.json>` and `--weave-profile-steps <N>` print a terminal warp-stall table (`p50`/`p95`/`imbal`) and export Perfetto / `chrome://tracing` JSON.
- **Backward compatibility:** Default `optimizer: adamw`, `v0.1.0`–`v0.2.1` configs, CLI flags, and `optimizer.safetensors` (`id=0`, `id=1`) remain 100% compatible. Zero new external crates and zero `<thrust/...>` headers.
- **Verification (real NVIDIA Tesla T4 `sm_75`, `14,912 MiB` on Google Colab):**
  - Production build (`--features cuda`, `JEPA_CUDA_ARCHS=75`): built in **`58.17s`** (`0` warnings, 6 non-zero `*_fp16.fatbin` modules), **`106/106` PASS** (`cuda_af_muon_vocab_lmo` = `0.000e0`, `cuda_af_muon_rms1d` = `0.000e0`, `cuda_af_muon_full_step` = `5.142e-5`); production binary cleanly rejects `--weave-profile-out` (`exit=1`), verifying 0% overhead feature-gating.
  - `jepa-rs parity --device cuda`: **`4/4` modes** (`phase1` reporting `cuda:0(fp16)`, `phase2`, `mono`, `dual`) plus `weak_sigreg` and `polarreg` **PASS** (`first_div=none`, `0` NaN).
  - `AF-Muon + Weak-SIGReg + Endpoint + DynamicGradScaler` E2E + `--resume`: `step=4`, `fp16_scale=1024`, `skip=0`, `__meta__.optimizer_kind=2`, **0** AdamW `.m`/`.v` keys, `optimizer.safetensors` **50.0% smaller than `AdamW`** (`364,040 B` vs `727,440 B`) and `8.7%` smaller than `ASM-Muon` (`398,584 B`) on tiny `V=128` (`~20.4%` vs `ASM-Muon` at `V=32768`).
  - `WeaveProfiler` build (`JEPA_WEAVE_PROFILE=1`, real `nvcc -DJEPA_WEAVE_PROFILE=1` PTX): built in **`56.17s`** (`0` warnings), **`107/107` PASS** (`cuda_weave_profile_capture` = `96` events, `overflow_slices=0`), live 2-step `phase2` trace captured **`1,152` events** across **`8` stages** (`overflow_slices=0`, `145,343 B` Perfetto JSON).
  - Host verification: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda,weave-profile --all-targets -- -D warnings` (`0` warnings), and `cargo test` (`97/97` PASS).

---

### `v0.3.1` — Coalesced Pure-`FP32` `vicreg_tiled` Pipeline & Expanded `WeaveProfiler`
- **Technologies & techniques applied:**
  - **Coalesced 32-column `FP32` `vicreg_center_and_var_kernel` ([`cuda/losses.cu`](../cuda/losses.cu), [`src/backend/cuda.rs`](../src/backend/cuda.rs)):** Changes grid from `(dim, 1, 1)` to `(ceil(dim/32), 1, 1)` with a 1D `block=(256, 1, 1)` layout (`tx = tid & 31`, `ty = tid >> 5`, preserving `WeaveProfiler` warp IDs). Uses `__shared__ float s_col[8][33]` (`1,056 B`), IEEE `__fsqrt_rn`/`__fdiv_rn` scalar math, `__ballot_sync` CTA-wide Pass 3 skip, a single `atomicAdd(loss_out, tile_loss)` per CTA, and `zc_out` reuse.
  - **Pure-`FP32` Covariance & Uniformity + 1-Pass `vicreg_unif_bwd_kernel`:** Converts `tile_off_sq`, `z_u`, `norms`, `dots`, and `unif_meta` from `f64` to `f32` (halving `CudaStream`-pooled VRAM and `dots_tiled` shared memory from `16,896 B` to `8,448 B`, and removing `1:32` T4 / `1:64` L4 `FP64` throttling). Keeps `double` solely inside the 1-CTA `vicreg_cov_loss_gate_kernel` (`<= 400` tiles) to guard `raw_cov - bias`. Replaces `vicreg_unif_bwd_kernel`'s 2-pass `q=0..511` scan with a 1-pass `reg_g[8]` register-cached loop for `dim <= 2048`.
  - **Expanded `WeaveProfiler` & real-scale self-test:** Adds `WEAVE_PID_UNIF_DOTS = 21` (`losses.vicreg_tiled.unif_dots`) and `WEAVE_PID_UNIF_BWD = 22` (`losses.vicreg_tiled.unif_bwd`), plus `cuda_vicreg_d640_loss` / `cuda_vicreg_d640_grad` (`n=512, d=640`, masked) parity checks against the CPU `f64` oracle (`TOL_FP32 = 1e-4`).
- **Backward compatibility:** 100% compatible with `v0.1.0`–`v0.3.0` CLI flags, YAML configs, and `.safetensors` checkpoints. Zero new external crates and zero `<thrust/...>` headers.
- **Verification (real NVIDIA Tesla T4 `sm_75`, `14,912 MiB` on Google Colab):**
  - Production build (`--features cuda`, `JEPA_CUDA_ARCHS=75`): built in **`56.83s`** (`0` warnings, `losses_fp16.fatbin=558,672 B`), **`108/108` PASS** (`cuda_vicreg_d640_loss = 0.000e0`, `cuda_vicreg_d640_grad = 2.049e-8`, all collapsed/zero stress = `0.000e0`).
  - `NumericBridge` `parity --device cuda`: **`4/4` modes** (`phase1`, `phase2`, `mono`, `dual`) + `weak_sigreg` + `polarreg` **PASS** (`first_div=none`, `0` NaN); `AF-Muon` E2E + `--resume` **PASS** (`kind=2`, `mv_keys=0`, **`-50.0%`** vs `AdamW`).
  - `WeaveProfiler` build (`JEPA_WEAVE_PROFILE=1`): **`109/109` PASS**; tiny `phase2` (`1,216` events, `losses.vicreg_tiled.unif_bwd` balanced `imbal=1.05`, `37.5 µs`/warp) and real-scale `d=640` (`n_layers=2, ctx=128, bs=8`, **`32,256` events** across **`13` stages**, `overflow_slices=0`, `4.14 MB` Perfetto JSON).
  - Host checks: `cargo fmt --all -- --check`, `cargo clippy` (CPU, `cuda`, `cuda,weave-profile` `-D warnings`), `cargo test` (**`97/97` PASS**), and LF audit (`0` CR bytes).

---

### `v0.4.0` — `StepJEPA` & `A²-JEPA` Inverse-Dynamics / Halting Engine (Scope 1)
- **Technologies & techniques applied:**
  - **Domain-agnostic `JEPQ` v2 `STEP_QA` format & config ([`src/io/qa_pack.rs`](../src/io/qa_pack.rs), [`src/config.rs`](../src/config.rs)):** Adds `JBIN_VERSION_V2 = 2` and `KIND_STEP_QA = 5` (`StepQaRecord`) with `STEP_QA_IGNORE_LABEL = 0xFFFF` and `validate_and_filter_step_qa`. Adds opt-in `ModelConfig` fields (`step_max_k` in `0..=64`, `domain_classes`, `constraint_classes`, `action_classes`) and `TrainConfig` fields (`lambda_inv`, `lambda_halt`, `step_qa_frac`), all defaulting to `0` / `0.0`.
  - **Student-only `StepHeads` & `DualTalker` `step_slot_emb` ([`src/losses/step_jepa.rs`](../src/losses/step_jepa.rs), [`src/model/step_heads.rs`](../src/model/step_heads.rs), [`src/model/reasoner.rs`](../src/model/reasoner.rs), [`src/model/dual_talker.rs`](../src/model/dual_talker.rs)):** Adds masked BCE (`bce_with_logits_masked_fwd_bwd`) and masked small-class CE (`small_ce_masked_fwd_bwd`) with exact `0.0` loss/grad when all targets are ignored (`active_count == 0` / all `0xFFFF`). Adds `StepHeads` (`step_boundary_emb`, `halting_head`, `inv_dynamics` MLP + RMSNorm + multi-head CE) excluded from EMA target models (`JEPAReasoner::new_phase2_target`, `is_v4_step_head_param`) and routed through `AdamW`/`ASM-Muon`/`AF-Muon`. Adds optional `step_slot_emb` on `DualTalker` / `CudaDualTalker`.
  - **Strict-`FP32` CUDA Step-Head Kernels & 15-Slot `MetricsDevBuf` ([`cuda/losses.cu`](../cuda/losses.cu), [`src/backend/cuda.rs`](../src/backend/cuda.rs), [`src/model/cuda_model.rs`](../src/model/cuda_model.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Adds 14 custom strict-`FP32` kernels (`step_emb_add_bf16`, `step_emb_grad_reduce_f32`, `inv_dyn_concat_f32`, `inv_dyn_split_grad_f32`, `silu_f32_fwd/bwd`, `rmsnorm_f32_fwd/bwd`, `linear_f32_fwd/bwd_dx/bwd_dw`, `halting_bce_fwd_bwd`, `small_ce_bias_fwd_bwd`, `metrics_add_scalar`), `CudaStepHeads`, and 4 new `MetricSlot` entries (`StepJepaLoss = 11`, `InvLoss = 12`, `HaltLoss = 13`, `StepQaCount = 14`). Wires `--step-qa <path.jbin>` into both CPU and CUDA `phase2` loops with accurate `grad_accum_steps` telemetry scaling and V3→V4 warm-resume support.
  - **V4 `parity --mode phase2` & Step-QA Self-Tests ([`src/train/parity.rs`](../src/train/parity.rs), [`src/train/self_test.rs`](../src/train/self_test.rs)):** Extends `parity --mode phase2` to trace `step_qa_step_traced` vs `phase2_step_qa_cuda_traced` when V4 fields are enabled (leaving the non-V4 branch untouched and byte-identical to `v0.3.1`). Adds `cpu_step_jepa_bce_halt`, `cpu_step_jepa_inv_dyn`, `cuda_step_jepa_bce_halt`, `cuda_step_jepa_inv_dyn` (including explicit all-`0xFFFF` exact-zero loss/grad guard), and `cuda_step_jepa_phase2_2step` (`OptimizerKind::AfMuon` + `RegMode::WeakSigreg`).
- **Backward compatibility:** 100% compatible with `v0.1.0`–`v0.3.1` configs, CLI flags, `JEPQ` v1 (`kind = 1..4`), and `.safetensors` checkpoints. Zero new external crates, zero proc-macros, and zero `<thrust/...>` headers.
- **Verification (real NVIDIA Tesla T4 `sm_75`, `14,912 MiB` on Google Colab):**
  - Production build (`--features cuda`, `JEPA_CUDA_ARCHS=75`): built in **`1m 01s`** (`0` warnings, `losses_fp16.fatbin=708,440 B`), **`111/111` PASS** (`cuda_step_jepa_bce_halt = 3.725e-9`, `cuda_step_jepa_inv_dyn = 3.576e-7` incl. all-`0xFFFF` exact-zero guard, `cuda_step_jepa_phase2_2step = 1.706e-3`); production binary cleanly rejects `--weave-profile-out` (`exit=1`).
  - `NumericBridge` `parity --device cuda` (`cpu(fp32)` vs `cuda:0(fp16)`): **`4/4`** V3.1 modes (`phase1`, `phase2`, `mono`, `dual`) + **V4 `phase2`** (`54/54` stages, `halting_logits` `1-cos=1.13e-6`, `inv_dynamics.norm` `3.51e-7`, `domain/constraint/action_logits` `<=9.68e-7`, `grad.step_boundary_emb.weight` `7.80e-7`, `param_grads.all` `8.16e-7`) + **tight `ctx_len=8, latent_steps=2, step_max_k=4`** (`param_grads.all 1-cos=5.50e-7`) all **PASS** (`first_div=none`, `0` NaN).
  - `JEPQ` v2 `KIND_STEP_QA=5` + `--step-qa` + V3.1→V4 `--warm-resume-weights` + strict `--resume` (`AF-Muon` + `Weak-SIGReg`, `grad_accum_steps=2`): **PASS** (`step=8`, `train_loss=6.23447 = 3.96280 + 1.25701 + 0.13809 + 0.87657`, warm-resume notice lists all 11 newly initialized V4 keys, EMA `extra_tensors.safetensors` has `0` V4 keys, `optimizer.safetensors` keeps `kind=2`, `mv_keys=0`).
  - `WeaveProfiler` build (`JEPA_WEAVE_PROFILE=1`): built in **`57.94s`** (`0` warnings), **`112/112` PASS** (`0` failed), tiny `phase2` trace `1,216` events (`overflow_slices=0`), real-scale `d=640` trace **`32,256` events** across `13` stages (`overflow_slices=0`, `4.14 MB`).
  - Host checks: `cargo fmt --check`, `cargo clippy` (CPU & CUDA `-D warnings`), `cargo check --features cuda,weave-profile`, `cargo test` (**`113/113` PASS**), `self-test --device cpu` (**`21/21` PASS**), LF & `<thrust/` audit (`0` hits).

---

### `v0.4.1` — Turing `sm_75` FP16 Scale-1 NaN/Inf Guard & `DynamicGradScaler` Hardening
- **Root cause fixed (live Colab Tesla T4 `phase2` permanent `NaN` at step 800):**
  - Previously, `CudaHybridOptimizer::step_masked_scaled` used `if grad_scale == 1.0` to take the Ampere+ `BF16` 0-sync fast path (skipping the `norm_sq_buf` D2H readback and finite check). On Turing `sm_75` (`FP16`), once 9 consecutive overflows backed `DynamicGradScaler` down from `512` to `min_scale = 1.0`, that branch silently disabled NaN/Inf rejection, allowing non-finite gradients to poison `f32_master` and EMA `target` permanently.
- **Changes made:**
  - **Decoupled finite-check from `grad_scale` ([`src/model/cuda_model.rs`](../src/model/cuda_model.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Adds `check_finite: bool` to `step_masked_scaled` and `step_all_scaled`, wired to `scaler.is_enabled()` across all 4 CUDA loops (`phase1`, `phase2`, `mono`, `dual`). Keeps Ampere+ `BF16` (`check_finite == false`, `grad_scale == 1.0`) strictly 0-sync, skips redundant `×1.0` `launch_scale_f32_inplace` passes when no scaling/clipping is needed, and guarantees non-finite/negative `norm_sq` is always rejected on `FP16` even at `scale = 1.0`.
  - **Hardened `DynamicGradScaler` & fail-fast abort ([`src/backend/mod.rs`](../src/backend/mod.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Lowers `HalfPrecision::Fp16` defaults from `scale = 1024 / max_scale = 65536` to **`scale = 256 / max_scale = 1024`** to reduce early overflow spikes under small Step-QA microbatches, tracks `consecutive_skips: u64`, and aborts cleanly with an actionable error (`FP16_MAX_CONSECUTIVE_SKIPS = 20`) instead of wasting GPU quota on sustained divergence.
  - **Regression self-test ([`src/train/self_test.rs`](../src/train/self_test.rs)):** Adds `cuda_fp16_scale1_nan_guard` confirming `step_all_scaled(..., grad_scale=1.0, check_finite=true)` rejects a `NaN` gradient without modifying `f32_master`, then accepts a finite gradient and updates cleanly (`112` prod / `113` weave CUDA self-tests on hardware).
- **Backward compatibility:** 100% compatible with `v0.1.0`–`v0.4.0` CLI flags, YAML configs, `JEPQ` v1/v2 data, and `.safetensors` checkpoints. Zero new external crates.
- **Verification status:** Verified locally via `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda --all-targets -- -D warnings`, `cargo test` (including updated `DynamicGradScaler` unit tests), and `cargo run -- self-test --device cpu`. Live NVIDIA Tesla T4 (`sm_75`) CUDA self-test (`112/112`) and `phase2` re-run are pending Colab verification.

---

## Roadmap (`v0.5.0+`)

| Target Version | Planned Scope | Goal |
|---|---|---|
| **`v0.5.0`** | **`Cut Cross-Entropy (CCE)`** ([`arXiv:2411.09009`](https://arxiv.org/abs/2411.09009)) + `uint32` token shards (`128k–256k` vocab), native Rust `.bin`/`.jbin` packer, and optional `FP8` (`sm_89+`) / Multi-GPU DDP | Eliminate global logit buffers for large-vocab tokenizers and scale multi-GPU training throughput |
