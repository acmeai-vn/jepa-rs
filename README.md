<p align="center">
  <img src="assets/jepa-rs-banner.webp" alt="jepa-rs — Framework-free Rust and custom NVIDIA CUDA sm_75+ 4-stage training engine for JEPA-Reasoner and Dual-Talker language models" width="100%" />
</p>

<h1 align="center">jepa-rs</h1>

<p align="center">
  <strong>Framework-free Rust + Custom Multi-Arch CUDA (<code>sm_75+</code> Turing FP16 / Ampere+ BF16) 4-Stage JEPA-LM Training Engine</strong>
</p>

<p align="center">
  <a href="https://github.com/acmeai-vn/jepa-rs/actions/workflows/ci.yml"><img src="https://github.com/acmeai-vn/jepa-rs/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%201.85%2B-orange?logo=rust" alt="Rust 2024 Edition (1.85+)" />
  <img src="https://img.shields.io/badge/CUDA-sm__75%2B%20FP16%20%7C%20sm__80%2B%20BF16-76B900?logo=nvidia" alt="CUDA sm_75+ FP16 and sm_80+ BF16 Fatbin and PTX" />
  <img src="https://img.shields.io/badge/Dependencies-0%20proc--macros-blue" alt="Zero proc-macro dependencies" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--only-green" alt="AGPL-3.0-only License" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.vi.md">Tiếng Việt</a> ·
  <a href="docs/changelog.md">Version &amp; Technology History</a> ·
  <a href="docs/data-formats.md">Data Formats</a> ·
  <a href="llms.txt">llms.txt</a>
</p>

**`jepa-rs`** is a standalone, framework-free Rust + custom NVIDIA CUDA (`sm_75+`) training engine for **JEPA-Reasoner** and **Mono/Dual-Talker** language models. Built with **0 ML frameworks**, **0 proc-macro crates** (only 2 tiny Rust crates: `memmap2` and `half`, plus raw `libcuda` + `cuBLASLt` on GPU), and zero Python runtime dependencies, it compiles the entire 4-stage pipeline (`phase1` → `phase2` → `mono` → `dual`) into one native binary—running **>20× faster** than reference PyTorch on NVIDIA A100 BPTT rollouts via a zero-copy `StaticKvArena`.

---

## Rust (`jepa-rs`) vs. Python (`PyTorch`): Bottlenecks & Architectural Advantage

> **Real-world A100 benchmark context:** On a 12-layer `JEPAReasoner` (`d_model=640`, `n_heads=10`, `d_ff=1792`, `ctx_len=1024`, `latent_steps=16`, `batch_size=16`, `grad_accum=2`, `15,000` steps of Phase 2 JEPA SST + QA Alignment + VICReg/SIGReg + EMA on an **NVIDIA A100 40 GB**), the reference Python/PyTorch trainer ran for **>13 hours and remained unfinished** (compute-starved at ~6 GB VRAM). **`jepa-rs`** finishes the same workload in **~25–40 minutes (>20× faster)**, passes **`111`** CUDA hardware self-tests (`112` with `WeaveProfiler`) and `< 1e-4` FP32 numerical parity, supports `--warm-resume-weights` straight from an interrupted Python checkpoint, and exports HuggingFace `.safetensors`.

| Dimension | Reference Python + PyTorch Trainer | `jepa-rs` (Framework-free Rust + CUDA `sm_75+`) |
|-----------|------------------------------------|-------------------------------------------------|
| **Phase 2 SST wall-clock (15k steps, 12L, A100)** | **`> 13 hours` (unfinished)** | **`~25–40 min` (`>20×` faster)** |
| **BPTT rollout KV cache (`16 steps × 12 layers`)** | `torch.cat` reallocates & copies KV every step + `192` `torch.utils.checkpoint` recompute frames per microbatch | **`StaticKvArena` allocated once:** 0 copies, 0 allocations, in-place writes & `dK`/`dV` accumulation (`0` rollout recompute) |
| **Variable-length QA batching (`Phase 2B` / `Stage 3B`)** | Exact-length `(seq_len, lat_pos)` bucketing shatters `B=16` into `15–16` sequential `B=1` launches (starves Tensor Cores, noisy covariance) | **Batched Masked Varlen (`B=16` in 1 padded launch):** exact pad-zeroing, counter-based Philox dropout replay, full-batch `VICReg`/`SIGReg` stats |
| **Inner-loop CPU–GPU synchronization** | Frequent `cudaStreamSynchronize` stalls from `.item()` logging, Python GC, and host-side loops | **`0` inner-loop syncs:** metrics accumulate asynchronously on GPU (`MetricsDevBuf`) and download only every `--log-every` steps |
| **Vocabulary Cross-Entropy VRAM** | Materializing `[B*T, V]` FP32 logits spikes gigabytes of HBM | **Chunked `1024`-token fused CE (`chunked_lm_head_ce_bwd`):** full `[B*T, V]` FP32 tensor is never materialized |
| **Collapse-prevention losses (`SIGReg` & `VICReg`)** | Multi-op PyTorch autograd graph (high launch & HBM traffic overhead) | **Fused 17-knot `FP64` Epps-Pulley `SIGReg`** (dynamic smem) + **9 multi-CTA tiled `VICReg`/`Uniformity` kernels** |
| **Optimizer, BF16 cast & EMA** | Separate `AdamW`, dtype casts, and Python-loop EMA ops | **Fused `adamw_step_and_cast_bf16`** (updates FP32 master + syncs BF16 shadows in 1 pass) + fused GPU backbone EMA |
| **16–24 GB consumer GPU scaling** | Manual checkpoint wiring & allocator fragmentation OOMs on 12L Dual-Talker | **Hardware-aware `--grad-checkpointing auto`** (`cuMemGetInfo` `80%` total / `75%` free VRAM) + FIFO stream pool + dynamic `99 KB`/`163 KB` opt-in smem |
| **Dependencies & footprint** | Multi-GB Python + PyTorch + CUDA wheel stack | **Single native binary (~a few MB):** 2 Rust crates (`memmap2`, `half`), **0 proc-macros**, **0 Python runtime deps**, raw `libcuda` + `cuBLASLt` on GPU |
| **GPU portability & startup** | Bound to matching Python/CUDA wheel ABI; multi-second import cold start | **1 portable `.fatbin` + PTX binary** (`sm_75`–`sm_120`: Turing FP16 / Ampere–Blackwell BF16), `< 50 ms` startup |

### 5 Core Python Bottlenecks in JEPA Training — and How `jepa-rs` Solves Them

Standard LLM pretraining is mostly large parallel matrix multiplications where Python overhead is hidden. **JEPA-LM training is fundamentally harder** because of recurrent latent rollouts and variable-length QA alignment:

1. **Autoregressive `q_len = 1` BPTT Rollout ("Death by a Thousand Launches"):** In Python/PyTorch, rolling out `16` latent steps across `12` layers triggers `192` `torch.utils.checkpoint` frames per microbatch and repeatedly calls `torch.cat` to copy the entire KV cache forward and backward. `jepa-rs` eliminates both completely via **`StaticKvArena`**: KV buffers and gradient accumulators (`dK`/`dV`) live in one fixed allocation written strictly in-place, with zero rollout recomputation.
2. **`B = 1` Microbatch Fragmentation on Variable-Length QA:** Exact-length bucketing by `(seq_len, lat_pos)` splits a `batch_size = 16` QA batch into up to 16 tiny sequential `B = 1` launches—underutilizing A100/H100 Tensor Cores and destabilizing covariance/ECF statistics. `jepa-rs` executes the full `B = 16` batch in a single **Batched Masked Varlen** pass padded to multiples of 32, guaranteeing zero gradient bleed from padding while using counter-based **Philox 4×32-10** PRNG for deterministic dropout mask replay.
3. **Host–Device `.item()` Sync Stalls & Unfused Autograd Graphs:** Logging losses with `.item()` forces `cudaStreamSynchronize` after every microbatch, stalling the GPU pipeline while Python runs host control flow and launches dozens of tiny regularization ops. `jepa-rs` keeps the inner loop **100% asynchronous** with GPU-resident `MetricsDevBuf`, fused `FP64` `SIGReg`, **9 multi-CTA tiled `VICReg`/`Uniformity` kernels**, and fused `adamw_step_and_cast_bf16`.
4. **Full-Vocab Logit Spikes & Allocator Fragmentation on 16–24 GB GPUs:** Materializing `[B*T, V]` FP32 logits and retaining all 12 `DualTalker` decoder caches causes OOM crashes on RTX 3090/4090 or Colab L4. `jepa-rs` never allocates the full FP32 logit matrix (`1024`-token chunked CE) and automatically enables deterministic block-boundary recomputation on `CudaDualTalker` (`75%` free VRAM threshold) backed by a FIFO stream pool.
5. **Multi-GB Environment Fragility on Cloud/Colab Workers:** Python training stacks break frequently across PyTorch/CUDA/ABI upgrades and take seconds just to import. `jepa-rs` ships as one self-contained binary with **0 proc-macro crates**, multi-arch `.fatbin` + PTX portability (`sm_75`–`sm_120`), and a built-in `jepa-rs self-test` parity harness.

---

## Key Features

- **Minimal dependency footprint**: Rust `2024` edition (`rust-version = 1.85`), only `memmap2 =0.9.5` and `half =2.4.1`, plus built-in `std`-only YAML config parser, JSON parser/serializer, `.safetensors` reader/writer, `JEPQ` binary QA loader, and `ChaCha20Rng`.
- **Custom `sm_75+` CUDA C++ kernels + `cuBLASLt`**:
  - Six `.cu` modules (`norm_rope`, `swiglu`, `flash_attn`, `cross_attn`, `losses`, `optim_ema`) compiled directly to dual-precision `.fatbin` (`*_fp16.fatbin` for `sm_75`, `*.fatbin` for `sm_80+`) by `build.rs` using `nvcc`.
  - FP32 master weights, FP16 (`sm_75` + `DynamicGradScaler`) or BF16 (`sm_80+`) forward/backward activations, `cuBLASLt` tensor-core GEMMs, multi-GPU device selection (`--device cuda:<N>`), and dynamic shared-memory planning for `SIGReg`.
  - Adaptive activation gradient checkpointing (`--grad-checkpointing auto|on|off`) that estimates VRAM headroom against 80% of total GPU VRAM for Reasoner prefill (`estimate_prefill_checkpointing`) and 75% of free GPU VRAM for Dual-Talker (`estimate_dual_checkpointing`).
- **Full 4-stage JEPA-LM architecture**:
  - **Phase 1 (`phase1`)**: Causal Transformer LM pretraining (`ReasonerPhase1`) with RoPE, RMSNorm/HybridNorm, and SwiGLU.
  - **Phase 2 (`phase2`)**: `JEPAReasoner` Self-Supervised Thinking (SST) with online/EMA target backbones, parallel + BPTT latent rollouts, VICReg + SIGReg Epps-Pulley collapse prevention, InfoNCE + Cosine QA alignment, and Phase 2B pretraining replay.
  - **Mono-Talker (`mono`)**: Lightweight latent-to-token probe decoder conditioned on frozen Reasoner rollouts.
  - **Dual-Talker (`dual`)**: Skydive Duo V3.1 encoder-decoder with cross-attention over multi-layer Reasoner latents, Top-K Reasoner LoRA adaptation, Latent Anchor regularization, and two-stage training (Stage 3A/3B).
- **Built-in parity & stress verifiers (`self-test` & `parity`)**: `self-test` verifies CPU math, CUDA kernels, and numerical edge cases; `parity` runs `NumericBridge`-style per-layer cross-backend tracing (`phase1|phase2|mono|dual`) pinpointing `first_divergent_stage` and root causes (`nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, `bf16_rounding_drift`) with optional `--json-out`.
- **`v0.2.0` Opt-In Training & Regularization Upgrades** (all defaults preserve exact `v0.1.0` behavior):
  - **Hybrid `ASM-Muon` + `AdamW` optimizer** (`train.optimizer: asm_muon`, `muon_momentum`, `muon_nesterov`, `muon_ns_steps`, `muon_theta_peak`): cuts 2D optimizer state VRAM in half (`4 B/param` vs `8 B/param`) with zero inner-loop D2H syncs.
  - **`Weak-SIGReg` & `PolarReg`** (`train.reg_mode: sigreg | weak_sigreg | polarreg`): replaces `FP64` `sin`/`cos` Epps–Pulley loops with pure-`FP32` sketched covariance matching (`Weak-SIGReg`) or Thrust-free directional + pre-L2 radial quantile matching (`PolarReg`).
  - **`LS-JEPA` multi-horizon drift telemetry & endpoint anchor** (`train.endpoint_loss_weight: 0.0..1.0`): logs `drift_loss_k{1,4,8,16}` and `rel_drift_pct` on Phase 2 checkpoints and stabilizes deep rollouts with a convex endpoint anchor.
- **`v0.3.0` AdamW-Free `AF-Muon` & Compile-Time `WeaveProfiler`**:
  - **`AF-Muon` (`train.optimizer: af_muon`, `optimizer_kind = 2`)**: Eliminates all `AdamW` second-moment buffers across vocab (`tok_emb.weight`, `lm_head.weight` via support-aware finite-cap LMO), 1D norms/scalars/`lora_*` (RMS-normalized updates), and 2D hidden matrices (`ASM-Muon`). On 12L `d=640, V=32768, d_ff=1792`, optimizer state VRAM drops **`~656 MB` (`AdamW`) → `~412 MB` (`ASM-Muon`) → `~328 MB` (`AF-Muon`, -20.4% vs `ASM-Muon`, -50.0% vs `AdamW`)**. Configurable via `af_muon_cap` (`4.0`), `af_muon_eps` (`1e-8`), `af_muon_aux_lr_scale` (`1.0`).
  - **`WeaveProfiler` (`--features cuda,weave-profile` / `JEPA_WEAVE_PROFILE=1`)**: Intra-kernel per-warp timeline profiler using 1 × 32-bit register/warp, `0` shared memory, `0` cross-warp atomics, and cache-streaming 16-byte stores (`0%` overhead in default release builds). Pass `--weave-profile-out <trace.json> [--weave-profile-steps N]` to print a warp-stall table (`p50`/`p95`/`imbal`) and export Perfetto/`chrome://tracing` JSON.
- **`v0.4.0` Opt-In `StepJEPA` & `A²-JEPA` Scope 1** (defaults `0`/`0.0` preserve exact `v0.1.0`–`v0.3.1` behavior):
  - Domain-agnostic `JEPQ` v2 `STEP_QA` (`kind = 5`, `STEP_QA_IGNORE_LABEL = 0xFFFF`), student-only `StepHeads` / `CudaStepHeads` (`step_boundary_emb`, `halting_head`, `inv_dynamics`), `DualTalker` `step_slot_emb`, 14 strict-`FP32` step-head CUDA kernels, 15-slot `MetricsDevBuf`, Phase 2 `--step-qa <path.jbin>`, and V4 `parity --mode phase2` / Step-QA self-tests (verified live on NVIDIA Tesla T4 `sm_75` FP16: `111/111` prod & `112/112` weave CUDA self-tests, V3.1 + V4 `parity`, and V3.1→V4 `--step-qa` warm-resume E2E).
- **`v0.4.1` Turing `sm_75` FP16 Scale-1 NaN/Inf Guard & `DynamicGradScaler` Hardening**:
  - Decouples `check_finite` from `grad_scale == 1.0` across all 4 CUDA loops so `FP16` always rejects non-finite `norm_sq` even after backing off to `min_scale = 1.0`, lowers `FP16` `DynamicGradScaler` defaults to `scale=256 / max_scale=1024`, adds a `20`-skip consecutive fail-fast abort, and adds the `cuda_fp16_scale1_nan_guard` regression test (`112` prod / `113` weave CUDA self-tests).

---

## Supported NVIDIA GPUs (`sm_75+`)

| Architecture | Compute Capability | Precision Path | Example GPUs |
|--------------|--------------------|----------------|--------------|
| Turing | `sm_75` | `FP16` Tensor Cores + `FP32` accumulate + `DynamicGradScaler` | Tesla T4, RTX 2060–2080 Ti |
| Ampere | `sm_80`, `sm_86` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | A100, A10G, RTX 3060–3090 |
| Ada Lovelace | `sm_89` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | L4, L40S, RTX 4070–4090 |
| Hopper | `sm_90` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | H100 |
| Blackwell | `sm_100`, `sm_120` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | B200, RTX 50xx |

Pre-Turing GPUs (`< sm_75`, e.g., V100 / P100) are not supported; pass `--device cpu` on those hosts.

### Controlling `nvcc` Target Architectures (`JEPA_CUDA_ARCHS`)

| `JEPA_CUDA_ARCHS` | Behavior |
|-------------------|----------|
| *(unset)* | Auto-intersects `[75, 80, 86, 89, 90, 100, 120]` with `nvcc --list-gpu-code` (dual `.fatbin`: `sm_75` FP16 + `sm_80+` BF16 with PTX on highest SM). |
| `native` | Passes `-arch=native` for fast single-machine builds (auto-detects FP16 vs BF16 via `nvidia-smi`). |
| `75` or `80,89` | Compiles only the listed `sm_75+` architectures (`75` emits FP16 fatbins; `80+` emits BF16 fatbins). |

---

## Building

### 1. CPU-Only

```bash
cargo build --release
./target/release/jepa-rs self-test --device cpu
```

### 2. Linux / Google Colab (CUDA)

Requires `nvcc` and CUDA Driver/cuBLASLt libraries (`libcuda`, `libcublasLt`).

```bash
# Auto-installs minimal rustup if needed, builds --release --features cuda,
# and runs `jepa-rs self-test --device cuda`:
./scripts/build_cuda.sh

# Fast build for a single GPU (e.g., L4 sm_89) and custom output binary path:
JEPA_CUDA_ARCHS=89 OUT_BIN=/usr/local/bin/jepa-rs ./scripts/build_cuda.sh
```

Or directly via Cargo:

```bash
cargo build --release --features cuda
./target/release/jepa-rs self-test --device cuda
```

### 3. Windows (MSVC + CUDA Toolkit)

Requires Visual Studio Build Tools (MSVC x64 C++ toolchain) and the NVIDIA CUDA Toolkit (`CUDA_PATH` set, `nvcc.exe` on `PATH` or under `%CUDA_PATH%\bin`).

```powershell
cargo build --release --features cuda
.\target\release\jepa-rs.exe self-test --device cuda
```

### 4. Typechecking CUDA Bindings Without a GPU / Toolkit

```bash
JEPA_CUDA_CHECK_ONLY=1 cargo check --features cuda --all-targets
```

---

## Preset Configurations (`configs/`)

All shipped presets are domain-agnostic and omit the optional `data:` section:

- [`configs/tiny_cpu.yaml`](configs/tiny_cpu.yaml): 2-layer smoke config (`d_model=128`, `ctx_len=128`, FP32) for fast CPU verification.
- [`configs/small_16gb_gpu.yaml`](configs/small_16gb_gpu.yaml): 8-layer BF16 config (`d_model=512`, `ctx_len=512`, `grad_checkpointing=true`) sized for 16 GB GPUs (L4, RTX 4080, A10G).
- [`configs/base_40gb_gpu.yaml`](configs/base_40gb_gpu.yaml): 12L JEPA-Reasoner + 12L Skydive Duo V3.1 recipe (`d_model=640`, `n_heads=10`, `d_ff=1792`, `ctx_len=1024`, `latent_steps=16`, VICReg + SIGReg + LS-JEPA replay + Top-4 LoRA + Latent Anchor) sized for 40 GB+ GPUs (A100, H100, L40S).

---

## 4-Stage CLI Quickstart

Prepare `.bin` token shards and `.jbin` QA/probe packs following [`docs/data-formats.md`](docs/data-formats.md). Use `--device cuda` (or `--device cuda:0`, `cuda:1`, ...) for GPU runs, or `--device cpu` for small CPU experiments.

```bash
# 0. Verify numerical parity & device health
jepa-rs self-test --device cuda

# 1. Phase 1: Causal next-token pretraining
jepa-rs phase1 \
  --config configs/base_40gb_gpu.yaml \
  --shards ./data/shards \
  --ckpt-dir ./runs/phase1 \
  --device cuda \
  --grad-checkpointing auto

# 2. Phase 2: JEPA-Reasoner SST + VICReg/SIGReg + QA Alignment
jepa-rs phase2 \
  --config configs/base_40gb_gpu.yaml \
  --shards ./data/shards \
  --qa-sst ./data/qa_sst.jbin \
  --qa-align ./data/qa_align.jbin \
  --phase1-ckpt ./runs/phase1/reasoner_phase1.safetensors \
  --ckpt-dir ./runs/phase2 \
  --device cuda

# 3. Stage 3 (Mono): Mono-Talker latent probe
jepa-rs mono \
  --config configs/base_40gb_gpu.yaml \
  --reasoner-ckpt ./runs/phase2/reasoner_phase2.safetensors \
  --mono-probe ./data/mono_probe.jbin \
  --ckpt-dir ./runs/mono \
  --device cuda

# 4. Stage 3 (Dual): Skydive Duo V3.1 encoder-decoder + Top-4 Reasoner LoRA
jepa-rs dual \
  --config configs/base_40gb_gpu.yaml \
  --shards ./data/shards \
  --qa-train ./data/qa_dual_train.jbin \
  --qa-val ./data/qa_dual_val.jbin \
  --phase1-ckpt ./runs/phase1/reasoner_phase1.safetensors \
  --reasoner-ckpt ./runs/phase2/reasoner_phase2.safetensors \
  --ckpt-dir ./runs/dual \
  --device cuda

# 5. Per-layer cross-backend parity check (CPU FP32 oracle vs CUDA FP16 sm_75 / BF16 sm_80+)
jepa-rs parity \
  --config configs/base_40gb_gpu.yaml \
  --mode phase2 \
  --device cuda \
  --cos-tol 1e-3 \
  --abs-tol 5e-2 \
  --json-out ./runs/parity_phase2.json
```

Run `jepa-rs --help` to inspect all flags (`--max-steps`, `--phase2a-steps`, `--phase2b-steps`, `--stage3a-steps`, `--stage3b-steps`, `--step-qa`, `--val-shards`, `--eval-every`, `--label-smoothing`, `--warm-resume-weights`, `--resume`, `--ckpt`, `--target-ckpt`, `--seed`, `--cos-tol`, `--abs-tol`, `--json-out`).

---

## Checkpoints, Resume & `.safetensors` Layout

Every training stage saves atomically (temp file + `fsync` + rename) inside `--ckpt-dir`:

```text
<ckpt-dir>/
├── latest/
│   ├── model.safetensors          # FP32 master weights
│   ├── optimizer.safetensors      # Optimizer state by optimizer_kind (0=AdamW, 1=ASM-Muon, 2=AF-Muon) + step metadata
│   ├── train_state.json           # Step counters, EMA step, best_val_loss, metrics
│   └── extra_tensors.safetensors  # Phase 2 EMA target / Dual LoRA adapter weights (when applicable)
├── best_val/                      # Present in phase1 and dual when validation improves
│   └── ...
├── metrics.jsonl                  # Append-only per-save JSON metrics log
└── <stage_output>.safetensors     # Final exported weights
```

Final exported weights per subcommand:

- `phase1` → `reasoner_phase1.safetensors`
- `phase2` → `reasoner_phase2.safetensors`
- `mono` → `mono_talker.safetensors`
- `dual` → `dual_talker.safetensors` (plus `reasoner_adapted.safetensors` when LoRA weights are present)

Pass `--resume` to continue an interrupted run from `<ckpt-dir>/latest/` (refuses to overwrite an incomplete `latest/` missing `optimizer.safetensors` so progress is never silently lost).

---

## Frequently Asked Questions (FAQ)

### Why use Framework-free Rust + raw CUDA Driver API instead of PyTorch or `candle`/`burn`?
Standard PyTorch JEPA rollout loops spend most wall-clock time on Python dispatch, `torch.cat` KV-cache copies, `B=1` bucketing, and `.item()` CPU–GPU syncs (>13 hours for a 15k-step 12L Phase 2 run on A100). Using Rust `2024` (only `memmap2` and `half`, **0 proc-macro crates**) with direct `libcuda` + `cuBLASLt` FFI (plus `nvcc` for the 6 `.cu` modules on GPU) gives zero-sync `StaticKvArena` execution, fast compile times, and full numerical parity (`< 1e-4` CPU FP32 reference).

### Which NVIDIA GPUs are supported, and can I train on 16–24 GB GPUs (Tesla T4, RTX 3090/4090, Colab L4)?
Yes. `jepa-rs` targets Turing (`sm_75`, FP16 + `DynamicGradScaler` — e.g., Tesla T4, RTX 20xx), Ampere (`sm_80`, `sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`, `sm_120`) in one dual-precision `.fatbin` + PTX binary. `plan_sigreg_smem` adapts dynamically to `99 KB` consumer opt-in shared memory, and `--grad-checkpointing auto` enables deterministic block recomputation on `CudaDualTalker` so 12-layer recipes fit on 16–24 GB GPUs.

### Are checkpoints compatible with HuggingFace `.safetensors` and PyTorch?
Yes. Every stage writes atomic HuggingFace `.safetensors` files with exact alphabetical tied-weight deduplication (`lm_head.weight` written, `tok_emb.weight` omitted when `tie_embeddings = true`). Under standard `step_max_k = 0` configs (`v0.1.0`–`v0.3.1`), exported files (`reasoner_phase1.safetensors`, `reasoner_phase2.safetensors`, `mono_talker.safetensors`, `dual_talker.safetensors`, `reasoner_adapted.safetensors`) load directly with `safetensors.torch.load_model(..., strict=True)`. When `v0.4.0` `StepJEPA`/`A²-JEPA` (`step_max_k > 0`) is enabled, Reasoner checkpoints also contain student-only V4 head keys (`step_boundary_emb.*`, `halting_head.*`, `inv_dynamics.*`) and `dual_talker.safetensors` includes `step_slot_emb.weight`; filter only those explicit prefixes if loading into a V3 PyTorch model without V4 heads.

### How do I prepare custom datasets (`.bin` and `.jbin`)?
Tokenize text into little-endian `uint16` `.bin` shards (using `train*.bin` / `val*.bin` prefixes so splits never leak) and pack QA/probe datasets into the 16-byte-header `JEPQ` v1 (`kind = 1..=4`) or `JEPQ` v2 (`kind = 5`, `STEP_QA`) `.jbin` format. Exact byte layouts and reference Python packing snippets live in [`docs/data-formats.md`](docs/data-formats.md).

---

## License

`jepa-rs` is licensed under [`AGPL-3.0-only`](LICENSE).
