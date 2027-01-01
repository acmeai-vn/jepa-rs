[English](changelog.md) | [Tiếng Việt](changelog.vi.md)

# Lịch sử phiên bản & Công nghệ — `jepa-rs`

Tài liệu này theo dõi quá trình tiến hóa của engine huấn luyện **`jepa-rs`** từ bản lõi tham chiếu CPU `v0.0.1` đến bản **`v0.4.1`**. Mỗi mốc ghi rõ:
1. **Công nghệ / kỹ thuật áp dụng** (kèm liên kết bài báo gốc, đặc tả chuẩn & mã nguồn nội bộ).
2. **Vấn đề / điểm nghẽn được khắc phục**.
3. **Kết quả kiểm chứng & đo thực tế**.

> **Mốc đối chiếu (PyTorch Reference Baseline):** Trên cấu hình 12 tầng (`d_model=640`, `n_heads=10`, `d_ff=1792`, `ctx_len=1024`, `latent_steps=16`, `batch_size=16`, `grad_accum=2`, `15.000` bước Phase 2 SST trên NVIDIA A100), bộ trainer PyTorch tham chiếu chạy **>13 giờ vẫn chưa hoàn tất** do `16 × 12 = 192` khung `torch.utils.checkpoint` recompute mỗi microbatch, cấp phát và sao chép lại KV-cache bằng `torch.cat` ở mỗi bước rollout `q_len=1`, cùng cơ chế exact-length QA bucketing làm vỡ batch `B=16` thành nhiều lượt `B=1` tuần tự kèm đồng bộ `.item()` CPU–GPU liên tục.

---

## Bảng tổng quan tiến hóa (`v0.0.1` → `v0.4.1`)

| Phiên bản | Phạm vi / Kiến trúc | Kết quả kiểm chứng / Hiệu năng | Cột mốc chính |
|---|---|---|---|
| **`v0.0.1`** *(CPU Reference Core)* | Pure-`std` Rust `FP32` · `0` proc-macro | Khớp PyTorch & finite-diff **`< 1e-4`** | Bộ đọc/ghi YAML, JSON, `.safetensors`, `JEPQ` v1 `.jbin`, `ChaCha20Rng`, forward/backward viết tay cho `JEPAReasoner`, `MonoTalker`, `DualTalker`, `LoRA`, `VICReg`, `SIGReg`, `InfoNCE`, `AdamW`, `EMA` |
| **`v0.0.2`** *(CUDA `sm_80` — V3.0)* | Single-arch NVIDIA A100 `sm_80` | **`89/89`** CUDA self-tests · **>20×** nhanh hơn PyTorch trên A100 (từ >13h xuống dưới 1 giờ) | CUDA Driver API (`libcuda`) + `cuBLASLt` BF16→FP32, 6 module `.cu`, `StaticKvArena` 0-copy BPTT rollout, Batched Masked Varlen QA, `MetricsDevBuf` 0-sync inner loop, `--warm-resume-weights` |
| **`v0.0.3`** *(Skydive Duo V3.1 & Multi-CTA)* | A100 `sm_80` + CPU Reference | `54` Rust tests · `19` CPU self-tests · `91` Python parity tests | Decoder `DualTalker` 12 tầng (`dual_decoder_lr_scale`), LS-JEPA replay Phase 2B (`phase2b_replay_frac`), Stage 3A masked backbone freeze (`stage3a_freeze_frac`, `__meta__.steps` AdamW), 9 kernel multi-CTA tiled `VICReg`/`Uniformity` |
| **`v0.1.0`** *(Mã nguồn mở `jepa-rs`)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`69/69`** Rust tests · **`19/19`** CPU & **`95+`** CUDA self-tests · CI Linux + Windows | Đa kiến trúc `sm_80+` `.fatbin` + PTX (`Ampere`/`Ada`/`Hopper`/`Blackwell`), `--device cuda[:N]`, dynamic opt-in shared memory (`plan_sigreg_smem`), block gradient checkpointing cho `CudaDualTalker` (GPU 16–24 GB), lệnh **`jepa-rs phase1`** trọn vẹn 4 giai đoạn, cấu hình trung lập & tài liệu song ngữ |
| **`v0.2.0`** *(ASM-Muon, PolarReg & Parity CLI)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | `89/89` Rust tests · `19/19` CPU self-tests · 6 `.fatbin` `nvcc` | Bộ tối ưu lai **`ASM-Muon` + `AdamW`** (giảm 50% VRAM trạng thái 2D), **`Weak-SIGReg`** thuần `FP32` & **`PolarReg`** không Thrust, đo độ trôi đa chân trời **`LS-JEPA`** (`K=1,4,8,16`) & neo điểm cuối, cùng CLI đối chiếu số học từng tầng **`jepa-rs parity`** (lệnh thứ 6) |
| **`v0.2.1`** *(Turing `sm_75` FP16 & GradScaler)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`103/103`** CUDA self-test trên T4 · **`4/4`** `parity` mode · build **`57.9s`** (`0` cảnh báo) | Hỗ trợ gốc **Turing `sm_75` (`Tesla T4`, RTX 20xx)** qua dual fatbin `-DJEPA_USE_FP16=1`, `cuBLASLt` `CUDA_R_16F`→`FP32`, `scale_f32_inplace_kernel`, và **`DynamicGradScaler`** (tắt / 0-sync trên Ampere+ BF16) |
| **`v0.3.0`** *(`AF-Muon` & `WeaveProfiler`)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`106/106`** prod + **`107/107`** weave CUDA self-test trên T4 · **`4/4`** `parity` mode · build **`56–58s`** (`0` cảnh báo) | Bộ tối ưu 0-AdamW **`AF-Muon`** (`optimizer_kind=2`, **-20.4% VRAM so với `ASM-Muon`**, **-50% so với `AdamW`**) + **`WeaveProfiler`** bật lúc compile (`--features cuda,weave-profile`, 1 thanh ghi/warp, 0 smem, xuất Perfetto JSON) |
| **`v0.3.1`** *(`vicreg_tiled` coalesced `FP32`)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`108/108`** prod + **`109/109`** weave CUDA self-test trên T4 · parity `d=640` `0.000e0` / `2.05e-8` · build **`56.8s`** (`0` cảnh báo) | `vicreg_center_and_var` 32 cột coalesced `FP32` + `vicreg_cov_*`/`vicreg_unif_*` thuần `FP32` + `vicreg_unif_bwd` 1 lượt + `WeaveProfiler` `unif_dots`/`unif_bwd` + self-test `d=640` |
| **`v0.4.0`** *(`StepJEPA` & `A²-JEPA` Scope 1)* | Rust `2024` (`1.85+`) · `AGPL-3.0-only` | **`111/111`** prod + **`112/112`** weave CUDA self-test trên T4 · V3.1 (`4/4`) + V4 `phase2` + tight `ctx=8` `parity` · warm-resume V3.1→V4 (`grad_accum=2`) · build **`1m 01s`** (`0` cảnh báo) | `JEPQ` v2 `STEP_QA` (`kind = 5`), `StepHeads` / `CudaStepHeads` trung lập miền dữ liệu, `DualTalker` `step_slot_emb`, 14 kernel CUDA `FP32`, `MetricsDevBuf` 15 slot, `--step-qa`, `parity --mode phase2` V4 & bộ self-test Step-QA |
| **`v0.4.1`** *(Chặn `NaN` FP16 tại `scale = 1.0`)* | **Hiện tại** · Rust `2024` (`1.85+`) · `AGPL-3.0-only` | Unit test CPU, `self-test --device cpu` và `JEPA_CUDA_CHECK_ONLY=1` clippy sạch (chờ chạy kiểm chứng lại trên T4 Colab) | Tách `check_finite` khỏi `grad_scale == 1.0` để FP16 luôn kiểm tra NaN/Inf kể cả tại `min_scale = 1.0`, hạ `DynamicGradScaler` mặc định (`256` / max `1024`), thêm fail-fast sau `20` bước skip liên tiếp, và thêm self-test `cuda_fp16_scale1_nan_guard` |

---

## Chi tiết từng phiên bản

### `v0.0.1` — Lõi tham chiếu CPU thuần Rust (`0` proc-macro)
- **Công nghệ / kỹ thuật áp dụng:**
  - Kiến trúc nền tảng **JEPA cho ngôn ngữ** lấy cảm hứng từ [I-JEPA (`arXiv:2301.08243`)](https://arxiv.org/abs/2301.08243) và [V-JEPA (`arXiv:2404.08471`)](https://arxiv.org/abs/2404.08471), xây dựng trên khối Transformer chuẩn: [RMSNorm (`arXiv:1910.07467`)](https://arxiv.org/abs/1910.07467), [RoPE half-split (`arXiv:2104.09864`)](https://arxiv.org/abs/2104.09864), [SwiGLU (`arXiv:2002.05202`)](https://arxiv.org/abs/2002.05202).
  - Tự cài đặt thuần `std` (chỉ phụ thuộc `memmap2 =0.9.5` và `half =2.4.1`, **0 proc-macro crate**): parser YAML con, JSON, I/O nguyên tử [HuggingFace Safetensors](https://huggingface.co/docs/safetensors/index), bộ nạp nhị phân `JEPQ` v1 (xem [`data-formats.md`](data-formats.md)), và PRNG tất định [ChaCha20 (RFC 8439)](https://datatracker.ietf.org/doc/html/rfc8439).
  - Toàn bộ đường lan truyền xuôi/ngược viết tay cho [`JEPAReasoner`](../src/model/reasoner.rs), [`MonoTalker`](../src/model/mono_talker.rs), [`DualTalker`](../src/model/dual_talker.rs) và bộ thích nghi [LoRA (`arXiv:2106.09685`)](https://arxiv.org/abs/2106.09685).
  - Đầy đủ hàm loss chống sụp đổ biểu diễn & tối ưu: [VICReg (`arXiv:2105.04906`)](https://arxiv.org/abs/2105.04906), [Hypersphere Uniformity (`arXiv:2005.10242`)](https://arxiv.org/abs/2005.10242), **SIGReg** (Epps-Pulley ECF quadrature 17 điểm nút `FP64`), [InfoNCE (`arXiv:1807.03748`)](https://arxiv.org/abs/1807.03748), [AdamW (`arXiv:1711.05101`)](https://arxiv.org/abs/1711.05101) và cosine EMA backbone-only.
- **Khắc phục vấn đề gì:** Thiết lập một bản chuẩn số học `FP32` độc lập, biên dịch và kiểm thử nhanh ngay trên CPU mà không cần PyTorch, `libtorch`, `bindgen` hay SDK C++, làm oracle kiểm chứng cho toàn bộ các kernel CUDA phía sau.
- **Kết quả đạt được:**
  - Mọi phép toán, loss, optimizer, EMA và bước BPTT rollout khớp finite-difference & bản PyTorch tham chiếu với `max_abs_diff < 1e-4`.
  - Tương thích 100% quy tắc đặt tên key và loại bỏ trùng lặp theo bảng chữ cái cho trọng số tied (`lm_head.weight` / `tok_emb.weight`) của Safetensors.

---

### `v0.0.2` — Engine tăng tốc CUDA `sm_80` (V3.0)
- **Công nghệ / kỹ thuật áp dụng:**
  - Gọi trực tiếp CUDA Driver API (`libcuda`) và `cuBLASLt` (`CUDA_R_16BF`, cộng dồn `CUBLAS_COMPUTE_32F`) trong [`src/backend/cuda_ffi.rs`](../src/backend/cuda_ffi.rs) & [`src/backend/cuda.rs`](../src/backend/cuda.rs), không kéo framework ML nặng (`candle`/`cudarc`).
  - Chính sách độ chính xác hỗn hợp chuẩn Ampere: trọng số gốc `FP32`, trọng số bóng `BF16` đồng bộ ngay bên trong kernel `adamw_step_and_cast_bf16`, luôn giữ `FP32` cho RMSNorm/HybridNorm, RoPE, softmax accumulator, LoRA, loss, AdamW, EMA và gradient norm.
  - Sáu module kernel CUDA C++ viết tay: `norm_rope.cu`, `swiglu.cu`, [`flash_attn.cu`](../cuda/flash_attn.cu) (tiling kiểu [FlashAttention-2 (`arXiv:2307.08691`)](https://arxiv.org/abs/2307.08691)), [`cross_attn.cu`](../cuda/cross_attn.cu), [`losses.cu`](../cuda/losses.cu), `optim_ema.cu`.
  - **`StaticKvArena` (0-copy BPTT rollout):** cấp phát 1 lần bộ đệm `[n_layers, B_max, n_heads, ctx_len + M, head_dim]`, prefill ghi thẳng `[0..t0[b]]`, từng bước rollout ghi in-place vào `t0[b] + s`, backward tích lũy `dK`/`dV` trực tiếp không gọi `torch.cat`.
  - **Batched Masked Varlen QA & `MetricsDevBuf`:** gom trọn batch QA `B=16` (pad đến bội số 32, mask chính xác `valid_len[b]`), dùng PRNG counter-based **Philox 4×32-10** để tái tạo mặt nạ dropout chính xác lúc backward/recompute, ghi chỉ số vào bộ đệm GPU để loại bỏ đồng bộ `cudaStreamSynchronize` ở vòng lặp trong.
  - Hỗ trợ `--warm-resume-weights` để tiếp tục trực tiếp từ checkpoint `latest/` của phiên Python đang chạy dở.
- **Khắc phục vấn đề gì:** Xóa bỏ hoàn toàn nút thắt **>13 giờ** của Phase 2 SST bằng Python trên A100 (192 khung recompute, cấp phát lại KV-cache bằng `torch.cat`, vỡ batch thành `B=1` và `.item()` sync liên tục).
- **Kết quả đạt được:**
  - **`89/89`** bài kiểm tra phần cứng CUDA self-test đạt PASS trên Google Colab A100 (`sm_80`).
  - Huấn luyện Phase 2 thực tế trên A100 tăng tốc **>20×** so với bản Python, rút từ >13 giờ chưa xong xuống còn dưới 1 giờ (ví dụ tiếp tục từ bước `13350 → 15000` giảm loss mượt mà `0.536 → 0.452`).

---

### `v0.0.3` — Skydive Duo V3.1 & Multi-CTA Tiled `VICReg`/`Uniformity`
- **Công nghệ / kỹ thuật áp dụng:**
  - **Kiến trúc Skydive Duo V3.1:** mở rộng decoder `DualTalker` lên 12 tầng (`dual_dec_layers=12`) kèm hệ số tốc độ học riêng `dual_decoder_lr_scale`.
  - **LS-JEPA Phase 2B Replay (`phase2b_replay_frac`):** pha trộn dữ liệu pretraining ngay trong Phase 2B để chống quên biểu diễn nền khi căn chỉnh QA.
  - **Stage 3A Masked Backbone Freeze (`stage3a_freeze_frac`):** khóa tạm backbone trong chặng đầu Stage 3A để khởi động cầu nối latent (`latent_encoder.*`, `cross_attn.*`, `cross_attn_norm.*`), đồng thời lưu `__meta__.steps` theo từng tham số trong `optimizer.safetensors` để hiệu chỉnh bias AdamW chính xác khi mở khóa.
  - **9 kernel multi-CTA tiled `VICReg`/`Uniformity`** trong [`cuda/losses.cu`](../cuda/losses.cu): thay thế kernel 1-CTA `vicreg_unif_fwd_bwd_kernel` cũ bằng chuỗi kernel chia tile đa CTA chạy song song trên toàn bộ SM của GPU.
- **Khắc phục vấn đề gì:** Khắc phục tình trạng nút thắt 1-CTA của hàm regularization trên batch lớn, tránh trôi bias AdamW khi unfreeze từng nhóm tham số, và ngăn quên kiến thức nền ở Phase 2B.
- **Kết quả đạt được:**
  - `54` Rust tests, `19` CPU self-tests và `91` Python parity tests đều đạt 100% PASS.
  - Bộ test [`test_masked_unfreeze_tracks_per_param_steps_and_safetensors_roundtrip`](../src/train/mod.rs) xác nhận tham số unfreeze ở bước 4 cập nhật đúng như `t = 1` của `AdamWState` mới.

---

### `v0.1.0` — Phát hành mã nguồn mở độc lập `jepa-rs` (`AGPL-3.0-only`)
- **Công nghệ / kỹ thuật áp dụng:**
  - **Nâng cấp Rust `2024` Edition (`rust-version = "1.85"`):** bắt buộc `unsafe extern "C"`, bọc `unsafe { ... }` tường minh bên trong mọi `unsafe fn` (`unsafe_op_in_unsafe_fn`), chỉ thị `cargo::...` trong [`build.rs`](../build.rs), không dùng `std::env::set_var` trong test.
  - **Hệ thống biên dịch CUDA đa kiến trúc `sm_80+` ([`src/cuda_build_spec.rs`](../src/cuda_build_spec.rs), [`build.rs`](../build.rs)):**
    - Đổi từ `.cubin` đơn kiến trúc sang **`.fatbin` đa SASS + PTX** ở SM cao nhất để tương thích tiến (Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_100/120`).
    - Tự động giao danh sách SM `[80, 86, 89, 90, 100, 120]` với `nvcc --list-gpu-code` (bỏ qua hậu tố `sm_90a`/`sm_100a`), hỗ trợ `JEPA_CUDA_ARCHS=native` hoặc danh sách tùy biến (`80,89`), kèm chế độ `JEPA_CUDA_CHECK_ONLY=1` để typecheck không cần toolkit.
    - Hỗ trợ linker cả Linux (`/usr/local/cuda/lib64`, `/usr/lib64-nvidia`, `lib64/stubs` link-time only) lẫn Windows MSVC (`lib/x64`).
  - **Đa GPU & Shared Memory động thích ứng ([`src/backend/mod.rs`](../src/backend/mod.rs), [`src/backend/cuda.rs`](../src/backend/cuda.rs)):**
    - Phân tích `--device cpu|cuda|cuda:<N>` (`DeviceSpec::parse`), kiểm tra `cuDeviceGetCount` và `cc_major >= 8` trước khi tạo context.
    - Truy vấn `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97` theo từng GPU (thay vì hardcode trần `163 KB` của A100); hàm `plan_sigreg_smem` và tham số `int cache_u` trong `sigreg_epps_pulley_fwd_bwd_kernel` tự động chuyển sang chế độ không cache trên GPU tiêu dùng `99 KB` (`sm_86`/`sm_89`).
  - **Block Gradient Checkpointing cho `CudaDualTalker` ([`src/model/cuda_model.rs`](../src/model/cuda_model.rs)):**
    - `estimate_dual_checkpointing` ước lượng tổng VRAM (bao gồm `DualTalker`, `AdaptedReasoner` + `RefReasoner`, `StaticKvArena`, arena kích hoạt Stage 3B và cache enc/dec) theo ngưỡng `75%` VRAM trống (`80%` tổng VRAM cho Reasoner prefill).
    - Khi bật checkpointing, chỉ lưu biên đầu vào `BF16` của từng block và recompute tất định theo chiều ngược lúc backward (không lưu đồng thời 12 cache decoder), giúp chạy mượt trên GPU 16–24 GB (RTX 3090/4090, Colab L4).
  - **Hoàn thiện Engine Pretraining Phase 1 (`jepa-rs phase1`):**
    - Bổ sung [`ReasonerPhase1`](../src/model/phase1.rs), `CudaReasonerPhase1`, [`run_phase1`](../src/train/phase1.rs) và `run_phase1_cuda` (hỗ trợ tied/untied `lm_head.weight`, validation `drop_last = false` an toàn với batch đuôi nhỏ `0 < val_ds.len() < batch_size`, kiểm tra `loss_scale.is_finite()` và miền target trên cả CPU & CUDA).
    - Cách ly train/val shard an toàn (`discover_train_shards` / `discover_val_shards` không phân biệt hoa/thường, có kiểm tra ranh giới tên file `val`/`test`).
  - **Đóng gói mã nguồn mở sạch:** CLI công khai 5 lệnh (`phase1`, `phase2`, `mono`, `dual`, `self-test` — gỡ `parity-dump`), hỗ trợ `--help`/`-h` ở cả cấp gốc lẫn từng subcommand, loại bỏ mọi mặc định riêng tư trong `DataConfig`, kèm 3 cấu hình mẫu (`configs/`), đặc tả nhị phân [`data-formats.md`](data-formats.md), script [`scripts/build_cuda.sh`](../scripts/build_cuda.sh) (`100755`, LF), và GitHub Actions CI miễn phí (Linux + Windows).
- **Khắc phục vấn đề gì:** Biến trainer nội bộ chỉ chạy được trên Colab A100 thành engine mã nguồn mở độc lập, đa kiến trúc NVIDIA (`sm_80+`), chạy được từ GPU 16 GB đến H100/B200, phủ kín cả 4 giai đoạn huấn luyện và sạch 100% phụ thuộc Python trong test/runtime.
- **Kết quả đạt được:**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --all-targets -- -D warnings`: **PASS (0 warnings)**
  - `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda --all-targets -- -D warnings`: **PASS (0 warnings)**
  - `cargo test`: **`69/69` PASS** (18 unit + 51 integration, gồm test pipeline đầy đủ `phase1 -> phase2 -> mono -> dual`)
  - `jepa-rs self-test --device cpu`: **`19/19` PASS** (và bổ sung các kiểm tra CUDA `cuda_dual_talker_ckpt_*`, `cuda_phase1_*` cho host GPU)
  - Audit vệ sinh repo: `0` proc-macro crates, `0` chuỗi riêng tư, `0` byte `\r` trong `cuda/*`, `scripts/build_cuda.sh` và `docs/*.md`, giữ nguyên giấy phép [`AGPL-3.0-only`](../LICENSE).

> *Lưu ý môi trường:* Bản phát hành `v0.1.0` được kiểm chứng biên dịch/lint `--features cuda` qua `JEPA_CUDA_CHECK_ONLY=1` trên CI không GPU; biên dịch `.fatbin` thực tế và `jepa-rs self-test --device cuda` được thực thi trên host GPU `sm_80+` qua `./scripts/build_cuda.sh`.

---

### `v0.2.0` — `ASM-Muon` lai, `Weak-SIGReg` / `PolarReg`, `LS-JEPA` Drift & CLI `jepa-rs parity`
- **Công nghệ / kỹ thuật áp dụng:**
  - **Bộ tối ưu lai `ASM-Muon` + `AdamW` ([`arXiv:2612.34357`](https://arxiv.org/abs/2612.34357), [`src/optim/muon.rs`](../src/optim/muon.rs), [`cuda/optim_ema.cu`](../cuda/optim_ema.cu)):** Bật tùy chọn qua `train.optimizer: asm_muon` (`muon_momentum`, `muon_nesterov`, `muon_ns_steps`, `muon_theta_peak`). Đưa các ma trận 2D ẩn sang `ASM-Muon` 1 bộ đệm (Newton–Schulz bậc 5 tối ưu cạnh ngắn, chuẩn BF16-operand / FP32-accumulate, bước góc có sàn chuẩn Frobenius, weight decay tách rời theo `lr_eff * wd`), giữ embedding, norm 1D, scalar và LoRA trên `AdamW`. Hỗ trợ đồng nhất `phase1`, `phase2`, `mono`, `dual` (gồm khóa mặt nạ Stage 3A), lưu `__meta__.optimizer_kind` trong `optimizer.safetensors` và 0 đồng bộ D2H vòng lặp trong.
  - **`Weak-SIGReg` ([`arXiv:2603.05924`](https://arxiv.org/abs/2603.05924), [`src/losses/weak_sigreg.rs`](../src/losses/weak_sigreg.rs)) & `PolarReg` ([`arXiv:2611.31216`](https://arxiv.org/abs/2611.31216), [`src/losses/polarreg.rs`](../src/losses/polarreg.rs), [`cuda/losses.cu`](../cuda/losses.cu)):** Bật qua `train.reg_mode: sigreg | weak_sigreg | polarreg`. `Weak-SIGReg` thay thế vòng lặp `FP64` `sin`/`cos` bằng khớp hiệp phương sai ngẫu nhiên thuần `FP32` theo đích Gram chính xác $G = \hat{D}^T \hat{D}$. `PolarReg` tách bạch điều chuẩn góc ($\mathcal{C}_d$ qua Student-$t_\nu$ / Hill Cornish–Fisher) và điều chuẩn bán kính pre-L2 `Predictor` ($\tilde{Q}_{\chi_d}$ qua Wilson–Hilferty + Acklam `normal_icdf`) bằng bitonic sort không Thrust trên mẫu đều tối đa 512 hàng, đảm bảo $\langle \nabla \mathcal{L}_{\text{SST}}, \nabla \ell_{\text{rad}} \rangle \equiv 0$.
  - **Đo độ trôi đa chân trời & neo điểm cuối `LS-JEPA` ([`arXiv:2612.40732`](https://arxiv.org/abs/2612.40732), [`src/train/collapse.rs`](../src/train/collapse.rs)):** Ghi `drift_loss_k{k}`, `rel_drift_k{k}_pct` và `rel_drift_pct` tại `K = [1, 4, 8, 16]` mỗi khi lưu checkpoint Phase 2 đối chiếu EMA target reasoner (0 overhead vòng lặp trong). Thêm `train.endpoint_loss_weight` (mặc định `0.0`) pha trộn lồi bước cuối `s = rollout_ks[b] - 1` bên trong `rollout_loss_weight` mà không ghi đè gradient quỹ đạo.
  - **CLI đối chiếu số học từng tầng `jepa-rs parity` kiểu `NumericBridge` ([`arXiv:2612.41334`](https://arxiv.org/abs/2612.41334), [`src/train/parity.rs`](../src/train/parity.rs)):** Lệnh thứ 6 `jepa-rs parity --config <yaml> [--ckpt <safetensors>] [--target-ckpt <safetensors>] [--mode phase1|phase2|mono|dual] [--device cuda|cuda:<N>|cpu] [--seed 20261229] [--cos-tol 1e-3] [--abs-tol 5e-2] [--json-out <path>]`. Thuần `std` (`0` `unsafe`, tích lũy `f64`), theo dõi từng tầng forward, `rollout_step_{s}`, `loss`, `grad.<name>` và `param_grads.all`, chỉ đích danh `first_divergent_stage` và phân loại nguyên nhân gốc.
- **Tương thích ngược:** Giá trị mặc định (`optimizer: adamw`, `reg_mode: sigreg`, `endpoint_loss_weight: 0.0`) giữ nguyên 100% toán học, YAML và định dạng `optimizer.safetensors` của `v0.1.0`.
- **Lưu ý kiểm chứng:** Bộ test CPU, `jepa-rs self-test --device cpu`, `jepa-rs parity --device cpu` và `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda --all-targets -- -D warnings` đạt `0` cảnh báo và `0` crate mới; biên dịch `.fatbin` qua `nvcc` cùng kiểm chứng trực tiếp `jepa-rs self-test --device cuda` / `jepa-rs parity --device cuda` cần máy chủ có GPU NVIDIA `sm_80+`.

---

### `v0.2.1` — Hỗ trợ Turing `sm_75` (`FP16` Tensor Core) & `DynamicGradScaler`
- **Công nghệ / kỹ thuật áp dụng:**
  - **Biên dịch CUDA độ chính xác kép ([`cuda/common.cuh`](../cuda/common.cuh), [`src/cuda_build_spec.rs`](../src/cuda_build_spec.rs), [`build.rs`](../build.rs)):** Thay `__nv_bfloat16` trong cả 5 module `.cu` dùng half-precision (`norm_rope`, `swiglu`, `flash_attn`, `cross_attn`, `optim_ema`; `losses.cu` vốn thuần `FP32`/`FP64`) bằng typedef `jepa_f16_t`. Biên dịch `sm_75..79` với `-DJEPA_USE_FP16=1` ra `*_fp16.fatbin` (`__half`, không kẹp giá trị để tràn số truyền thẳng `Inf` cho `GradScaler`) và `sm_80+` ra `*.fatbin` (`__nv_bfloat16`). Kiến trúc tối thiểu giảm từ `sm_80` xuống **`sm_75`** (`Tesla T4`, `RTX 20xx`).
  - **Tự chọn độ chính xác lúc chạy ([`src/backend/mod.rs`](../src/backend/mod.rs), [`src/backend/cuda.rs`](../src/backend/cuda.rs)):** Bổ sung `HalfPrecision` (`Bf16` trên `sm_80+`, `Fp16` trên `sm_75..79`). `CublasLtEngine` tự chuyển đổi `CUDA_R_16F` vs `CUDA_R_16BF` trong khi vẫn giữ tích lũy Tensor Core `CUBLAS_COMPUTE_32F`. Các hàm phía host (`alloc_bf16_ones`, `download_bf16_to_f32`, `parity.rs`, `self_test.rs`) đều tự đồng bộ theo `HalfPrecision`.
  - **`DynamicGradScaler` & unscale+clip 1 lượt ([`cuda/optim_ema.cu`](../cuda/optim_ema.cu), [`src/model/cuda_model.rs`](../src/model/cuda_model.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Thêm `scale_f32_inplace_kernel` và `step_masked_scaled` / `step_all_scaled` gắn vào cả 4 vòng lặp CUDA (`phase1`, `phase2`, `mono`, `dual`). Trên `sm_75` (`FP16`), khởi đầu `scale=1024`, tự bỏ qua bước optimizer + EMA và giảm nửa scale nếu `norm_sq` không hữu hạn, tăng đôi sau `200` bước ổn định (trần `65536`). Trên `sm_80+` (`BF16`), tắt scaler (`scale = 1.0`) để giữ nguyên đường **0-sync**.
  - **Công thức tối ưu cho T4:** Kết hợp `FP16` Tensor Core trên `sm_75` với `reg_mode: weak_sigreg` (thuần `FP32`, tránh điểm nghẽn `FP64` 1:32 của T4) và `optimizer: asm_muon` (giảm 50% VRAM trạng thái 2D cho vừa 15 GB).
- **Khắc phục vấn đề gì:** Mở khóa tăng tốc GPU gốc (`65 TFLOPS` FP16 Tensor Core) và chạy thật `jepa-rs self-test --device cuda` / `parity --device cuda` ngay trên Colab Free Tesla T4 (`sm_75`) và RTX 20xx mà không ảnh hưởng đường `BF16` của Ampere/Ada/Hopper/Blackwell.
- **Kiểm chứng thực tế (NVIDIA Tesla T4 `sm_75`, `14.912 MiB` trên Google Colab):**
  - `JEPA_CUDA_ARCHS=75 bash scripts/build_cuda.sh`: biên dịch trong **`57.92s`** (`0` cảnh báo, đủ 6 module `*_fp16.fatbin`: `cross_attn`, `flash_attn`, `losses`, `norm_rope`, `optim_ema`, `swiglu`).
  - `jepa-rs self-test --device cuda`: **`103/103` PASS** (`0` fail), gồm đầy đủ FlashAttention prefill/split-K, Cross-Attention, `Weak-SIGReg`, `PolarReg`, `ASM-Muon`, `scale_f32_inplace` và toàn bộ E2E Phase 1 / Phase 2 / Mono / Dual + LoRA.
  - `jepa-rs parity --device cuda`: **`4/4` mode** (`phase1`, `phase2`, `mono`, `dual`) cộng thêm `weak_sigreg` và `polarreg` đều **PASS** (`first_div=none`, `0` NaN, `1-cos` ở mức `1e-8..1e-6`).
  - `ASM-Muon + Weak-SIGReg + Endpoint + DynamicGradScaler` E2E + `--resume`: `fp16_scale=1024`, `skip=0`, `optimizer_kind=1`, loss Phase 1 khớp CPU `FP32` tới 5 chữ số có nghĩa (`4.88174 / 4.87717`).
  - Đã sửa nhãn header ở `parity --mode phase1` để in đúng `gpu.half_precision().name()` (`cuda:0(fp16)` trên `sm_75`).
- **Tương thích ngược:** Tương thích 100% cấu hình, CLI và checkpoint `.safetensors` của `v0.1.0`/`v0.2.0`. Không thêm crate ngoài, không dùng `<thrust/...>`.

---

### `v0.3.0` — Bộ tối ưu `AF-Muon` (0-AdamW) & `WeaveProfiler` nội kernel
- **Công nghệ / kỹ thuật áp dụng:**
  - **Bộ tối ưu `AF-Muon` ([`arXiv:2610.01395`](https://arxiv.org/abs/2610.01395), [`src/optim/muon.rs`](../src/optim/muon.rs), [`cuda/optim_ema.cu`](../cuda/optim_ema.cu)):** Bật tùy chọn qua `train.optimizer: af_muon` (`optimizer_kind = 2`, `af_muon_cap = 4.0`, `af_muon_eps = 1e-8`, `af_muon_aux_lr_scale = 1.0`). Loại bỏ hoàn toàn bộ đệm bậc hai `v` của `AdamW` trên toàn bộ model: ma trận 2D ẩn tái dùng Newton–Schulz bậc 5 (`AsmMuon`), bảng từ vựng (`tok_emb.weight`, `lm_head.weight`) dùng **support-aware finite-cap LMO** với bisection KKT 28 bước `f64` (`af_muon_vocab_lmo_step_and_cast_bf16_kernel`, 1 CTA/hàng, `256 B` smem), và norm 1D/scalar/`lora_*` dùng chuẩn hóa RMS (`af_muon_rms1d_update_and_cast_bf16_kernel`, tái dùng `muon_momentum_and_norm_sq_kernel`, 0 D2H sync). Giảm VRAM optimizer trên model 12L (`d=640, V=32768, d_ff=1792`) từ `~656 MB` (`AdamW`) → `~412 MB` (`ASM-Muon`) → **`~328 MB` (`AF-Muon`, -20.4% so với `ASM-Muon`, -50.0% so với `AdamW`)**.
  - **`WeaveProfiler` đo timeline nội kernel theo warp ([`arXiv:2612.06990`](https://arxiv.org/abs/2612.06990), [`cuda/weave_prof.cuh`](../cuda/weave_prof.cuh), [`src/train/weave_profile.rs`](../src/train/weave_profile.rs)):** Bật lúc compile qua `--features cuda,weave-profile` (hoặc `JEPA_WEAVE_PROFILE=1` với `scripts/build_cuda.sh`), đảm bảo **0% overhead** trên bản release mặc định. Chỉ dùng 1 thanh ghi 32-bit/warp, `0` shared memory, `0` atomic liên warp, đồng hồ `%globaltimer` ns và ghi bypass cache `st.global.cs.v4.u32` (16 byte) trên `flash_attn.cu`, `cross_attn.cu` và `losses.cu`. Hỗ trợ cờ `--weave-profile-out <path.json>` và `--weave-profile-steps <N>`, in bảng thống kê warp stall (`p50`/`p95`/`imbal`) và xuất JSON tương thích Perfetto / `chrome://tracing`.
- **Tương thích ngược:** Mặc định `optimizer: adamw`, cấu hình `v0.1.0`–`v0.2.1`, CLI và `optimizer.safetensors` (`id=0`, `id=1`) giữ nguyên 100%. Không thêm crate ngoài, không dùng `<thrust/...>`.
- **Kiểm chứng thực tế (NVIDIA Tesla T4 `sm_75`, `14.912 MiB` trên Google Colab):**
  - Bản Production (`--features cuda`, `JEPA_CUDA_ARCHS=75`): biên dịch trong **`58.17s`** (`0` cảnh báo, đủ 6 module `*_fp16.fatbin`), **`106/106` PASS** (`cuda_af_muon_vocab_lmo` = `0.000e0`, `cuda_af_muon_rms1d` = `0.000e0`, `cuda_af_muon_full_step` = `5.142e-5`); binary production từ chối sạch `--weave-profile-out` (`exit=1`), xác nhận cơ chế feature-gate 0% overhead.
  - `jepa-rs parity --device cuda`: **`4/4` mode** (`phase1` hiển thị đúng `cuda:0(fp16)`, `phase2`, `mono`, `dual`) cộng thêm `weak_sigreg` và `polarreg` đều **PASS** (`first_div=none`, `0` NaN).
  - `AF-Muon + Weak-SIGReg + Endpoint + DynamicGradScaler` E2E + `--resume`: `step=4`, `fp16_scale=1024`, `skip=0`, `__meta__.optimizer_kind=2`, **0** key `.m`/`.v` của AdamW, file `optimizer.safetensors` **nhỏ hơn `AdamW` 50.0%** (`364,040 B` vs `727,440 B`) và nhỏ hơn `ASM-Muon` `8.7%` (`398,584 B`) trên mô hình tiny `V=128` (`~20.4%` so với `ASM-Muon` ở `V=32768`).
  - Bản `WeaveProfiler` (`JEPA_WEAVE_PROFILE=1`, biên dịch PTX thật `nvcc -DJEPA_WEAVE_PROFILE=1`): biên dịch trong **`56.17s`** (`0` cảnh báo), **`107/107` PASS** (`cuda_weave_profile_capture` = `96` events, `overflow_slices=0`), trace live `phase2` (2 bước) thu được **`1,152` events** trên **`8` stages** (`overflow_slices=0`, file Perfetto JSON `145,343 B`).
  - Kiểm tra trên host: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda,weave-profile --all-targets -- -D warnings` (`0` cảnh báo) và `cargo test` (`97/97` PASS).

---

### `v0.3.1` — Tối ưu `vicreg_tiled` Coalesced Thuần `FP32` & Mở rộng `WeaveProfiler`
- **Công nghệ / kỹ thuật áp dụng:**
  - **`vicreg_center_and_var_kernel` coalesced 32 cột `FP32` ([`cuda/losses.cu`](../cuda/losses.cu), [`src/backend/cuda.rs`](../src/backend/cuda.rs)):** Đổi grid từ `(dim, 1, 1)` sang `(ceil(dim/32), 1, 1)`, giữ block 1D `(256, 1, 1)` (`tx = tid & 31`, `ty = tid >> 5`, bảo toàn warp ID cho `WeaveProfiler`), `__shared__ float s_col[8][33]` (`1.056 B`), `__fsqrt_rn`/`__fdiv_rn`, `__ballot_sync` bỏ qua Pass 3 toàn CTA, gom `atomicAdd(loss_out, tile_loss)` còn **1 lần/CTA**, và tái dùng `zc_out`.
  - **Nhánh Covariance & Uniformity thuần `FP32` + `vicreg_unif_bwd` 1 lượt:** Chuyển `tile_off_sq`, `z_u`, `norms`, `dots`, `unif_meta` từ `f64` → `f32` (giảm 2× VRAM trong pool `CudaStream` và giảm smem của `dots_tiled` từ `16.896 B` → `8.448 B`, gỡ điểm nghẽn `FP64` `1:32` T4 / `1:64` L4). Giữ `double` duy nhất ở 1-CTA `vicreg_cov_loss_gate_kernel` (`<= 400` ô) để chống triệt tiêu số học ở `raw_cov - bias`. Thay 2 lượt quét của `vicreg_unif_bwd_kernel` bằng 1 lượt register-cache `reg_g[8]` cho `dim <= 2048`.
  - **Mở rộng `WeaveProfiler` & self-test kích thước thật:** Thêm `WEAVE_PID_UNIF_DOTS = 21` (`losses.vicreg_tiled.unif_dots`), `WEAVE_PID_UNIF_BWD = 22` (`losses.vicreg_tiled.unif_bwd`), và bài test `cuda_vicreg_d640_loss` / `cuda_vicreg_d640_grad` (`n=512, d=640`, có mask) đối chiếu CPU `f64` oracle (`TOL_FP32 = 1e-4`).
- **Tương thích ngược:** Tương thích 100% CLI, YAML và checkpoint `.safetensors` `v0.1.0`–`v0.3.0`. Không thêm crate ngoài, không dùng `<thrust/...>`.
- **Kiểm chứng thực tế (NVIDIA Tesla T4 `sm_75`, `14.912 MiB` trên Google Colab):**
  - Bản Production (`--features cuda`, `JEPA_CUDA_ARCHS=75`): biên dịch trong **`56.83s`** (`0` cảnh báo, `losses_fp16.fatbin=558,672 B`), **`108/108` PASS** (`cuda_vicreg_d640_loss = 0.000e0`, `cuda_vicreg_d640_grad = 2.049e-8`, mọi stress test collapsed/zero = `0.000e0`).
  - `NumericBridge` `parity --device cuda`: **`4/4` mode** (`phase1`, `phase2`, `mono`, `dual`) + `weak_sigreg` + `polarreg` **PASS** (`first_div=none`, `0` NaN); `AF-Muon` E2E + `--resume` **PASS** (`kind=2`, `mv_keys=0`, **`-50.0%`** so với `AdamW`).
  - Bản `WeaveProfiler` (`JEPA_WEAVE_PROFILE=1`): **`109/109` PASS**; tiny `phase2` (`1,216` events, `losses.vicreg_tiled.unif_bwd` cân bằng `imbal=1.05`, `37.5 µs`/warp) và real-scale `d=640` (`n_layers=2, ctx=128, bs=8`, **`32,256` events** trên **`13` stages**, `overflow_slices=0`, file Perfetto JSON `4.14 MB`).
  - Kiểm tra trên host: `cargo fmt --all -- --check`, `cargo clippy` (CPU, `cuda`, `cuda,weave-profile` `-D warnings`), `cargo test` (**`97/97` PASS**) và LF audit (`0` byte `\r`).

---

### `v0.4.0` — Engine `StepJEPA` & `A²-JEPA` Inverse-Dynamics / Halting (Scope 1)
- **Công nghệ / kỹ thuật áp dụng:**
  - **Định dạng `JEPQ` v2 `STEP_QA` & cấu hình trung lập miền dữ liệu ([`src/io/qa_pack.rs`](../src/io/qa_pack.rs), [`src/config.rs`](../src/config.rs)):** Bổ sung `JBIN_VERSION_V2 = 2`, `KIND_STEP_QA = 5` (`StepQaRecord`), nhãn bỏ qua `STEP_QA_IGNORE_LABEL = 0xFFFF` và `validate_and_filter_step_qa`. Thêm các trường tùy chọn `ModelConfig` (`step_max_k` trong `0..=64`, `domain_classes`, `constraint_classes`, `action_classes`) và `TrainConfig` (`lambda_inv`, `lambda_halt`, `step_qa_frac`), mặc định toàn bộ là `0` / `0.0`.
  - **`StepHeads` chỉ phía student & `DualTalker` `step_slot_emb` ([`src/losses/step_jepa.rs`](../src/losses/step_jepa.rs), [`src/model/step_heads.rs`](../src/model/step_heads.rs), [`src/model/reasoner.rs`](../src/model/reasoner.rs), [`src/model/dual_talker.rs`](../src/model/dual_talker.rs)):** Cài đặt `bce_with_logits_masked_fwd_bwd` và `small_ce_masked_fwd_bwd` đảm bảo loss/grad bằng đúng `0.0` khi mọi nhãn bị bỏ qua (`active_count == 0` / toàn bộ `0xFFFF`). Thêm `StepHeads` (`step_boundary_emb`, `halting_head`, `inv_dynamics` MLP + RMSNorm + CE đa đầu) tách khỏi EMA target (`JEPAReasoner::new_phase2_target`, `is_v4_step_head_param`) và định tuyến qua `AdamW`/`ASM-Muon`/`AF-Muon`. Thêm `step_slot_emb` tùy chọn trên `DualTalker` / `CudaDualTalker`.
  - **14 kernel CUDA `FP32` cho step-head & `MetricsDevBuf` 15 slot ([`cuda/losses.cu`](../cuda/losses.cu), [`src/backend/cuda.rs`](../src/backend/cuda.rs), [`src/model/cuda_model.rs`](../src/model/cuda_model.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Bổ sung 14 kernel `FP32` (`step_emb_add_bf16`, `step_emb_grad_reduce_f32`, `inv_dyn_concat_f32`, `inv_dyn_split_grad_f32`, `silu_f32_fwd/bwd`, `rmsnorm_f32_fwd/bwd`, `linear_f32_fwd/bwd_dx/bwd_dw`, `halting_bce_fwd_bwd`, `small_ce_bias_fwd_bwd`, `metrics_add_scalar`), `CudaStepHeads` và 4 slot metric mới (`StepJepaLoss = 11`, `InvLoss = 12`, `HaltLoss = 13`, `StepQaCount = 14`). Tích hợp `--step-qa <path.jbin>` vào cả vòng lặp `phase2` CPU và CUDA kèm chuẩn hóa telemetry cho `grad_accum_steps > 1` và hỗ trợ warm-resume V3→V4.
  - **Mở rộng `parity --mode phase2` cho V4 & self-test Step-QA ([`src/train/parity.rs`](../src/train/parity.rs), [`src/train/self_test.rs`](../src/train/self_test.rs)):** Mở rộng `parity --mode phase2` để đối chiếu `step_qa_step_traced` với `phase2_step_qa_cuda_traced` khi bật trường V4 (nhánh không V4 giữ nguyên 100% giống `v0.3.1`). Bổ sung `cpu_step_jepa_bce_halt`, `cpu_step_jepa_inv_dyn`, `cuda_step_jepa_bce_halt`, `cuda_step_jepa_inv_dyn` (gồm ca toàn bộ `0xFFFF` trả `0.0` chính xác) và `cuda_step_jepa_phase2_2step` (`OptimizerKind::AfMuon` + `RegMode::WeakSigreg`).
- **Tương thích ngược:** Tương thích 100% cấu hình, CLI, định dạng `JEPQ` v1 (`kind = 1..4`) và checkpoint `.safetensors` `v0.1.0`–`v0.3.1`. Không thêm crate ngoài, không có proc-macro và không dùng `<thrust/...>`.
- **Kiểm chứng thực tế (NVIDIA Tesla T4 `sm_75`, `14.912 MiB` trên Google Colab):**
  - Bản Production (`--features cuda`, `JEPA_CUDA_ARCHS=75`): biên dịch trong **`1m 01s`** (`0` cảnh báo, `losses_fp16.fatbin=708,440 B`), **`111/111` PASS** (`cuda_step_jepa_bce_halt = 3.725e-9`, `cuda_step_jepa_inv_dyn = 3.576e-7` gồm ca all-`0xFFFF` trả đúng `0.0`, `cuda_step_jepa_phase2_2step = 1.706e-3`); binary production từ chối sạch `--weave-profile-out` (`exit=1`).
  - `NumericBridge` `parity --device cuda` (`cpu(fp32)` vs `cuda:0(fp16)`): **`4/4`** mode V3.1 (`phase1`, `phase2`, `mono`, `dual`) + **V4 `phase2`** (`54/54` stages, `halting_logits` `1-cos=1.13e-6`, `inv_dynamics.norm` `3.51e-7`, `domain/constraint/action_logits` `<=9.68e-7`, `grad.step_boundary_emb.weight` `7.80e-7`, `param_grads.all` `8.16e-7`) + **cấu hình hẹp `ctx_len=8, latent_steps=2, step_max_k=4`** (`param_grads.all 1-cos=5.50e-7`) đều **PASS** (`first_div=none`, `0` NaN).
  - `JEPQ` v2 `KIND_STEP_QA=5` + `--step-qa` + `--warm-resume-weights` V3.1→V4 + strict `--resume` (`AF-Muon` + `Weak-SIGReg`, `grad_accum_steps=2`): **PASS** (`step=8`, `train_loss=6.23447 = 3.96280 + 1.25701 + 0.13809 + 0.87657`, notice warm-resume liệt kê đủ 11 V4 key khởi tạo mới, EMA `extra_tensors.safetensors` có `0` V4 key, `optimizer.safetensors` giữ `kind=2`, `mv_keys=0`).
  - Bản `WeaveProfiler` (`JEPA_WEAVE_PROFILE=1`): biên dịch trong **`57.94s`** (`0` cảnh báo), **`112/112` PASS** (`0` fail), trace `phase2` tiny `1,216` events (`overflow_slices=0`), real-scale `d=640` **`32,256` events** trên `13` stages (`overflow_slices=0`, `4.14 MB`).
  - Kiểm tra trên host: `cargo fmt --check`, `cargo clippy` (CPU & CUDA `-D warnings`), `cargo check --features cuda,weave-profile`, `cargo test` (**`113/113` PASS**), `self-test --device cpu` (**`21/21` PASS**), LF & `<thrust/` audit (`0` hit).

---

### `v0.4.1` — Sửa lỗi lọt `NaN`/`Inf` trên Turing `sm_75` FP16 tại `scale = 1.0` & Gia cố `DynamicGradScaler`
- **Nguyên nhân gốc đã khắc phục (lỗi `NaN` vĩnh viễn tại step 800 trên Colab Tesla T4 `phase2`):**
  - Trước đây, `CudaHybridOptimizer::step_masked_scaled` dùng điều kiện `if grad_scale == 1.0` để chọn nhánh nhanh 0-sync của Ampere+ `BF16` (bỏ qua bước đọc `norm_sq_buf` về host và bỏ qua kiểm tra `is_finite()`). Trên Turing `sm_75` (`FP16`), sau 9 bước tràn liên tiếp làm `DynamicGradScaler` hạ từ `512` xuống `min_scale = 1.0`, nhánh này vô tình tắt luôn lá chắn chống NaN/Inf, khiến trọng số `f32_master` và EMA `target` bị nhiễm `NaN` vĩnh viễn.
- **Thay đổi kỹ thuật:**
  - **Tách `check_finite` khỏi `grad_scale` ([`src/model/cuda_model.rs`](../src/model/cuda_model.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Bổ sung tham số `check_finite: bool` cho `step_masked_scaled` và `step_all_scaled`, truyền `scaler.is_enabled()` ở cả 4 vòng lặp CUDA (`phase1`, `phase2`, `mono`, `dual`). Giữ nguyên 0-sync cho Ampere+ `BF16` (`check_finite == false`, `grad_scale == 1.0`), bỏ qua kernel `×1.0` thừa khi không cần scale/clip, và luôn chặn `norm_sq` không hữu hạn/âm trên `FP16` kể cả khi `scale = 1.0`.
  - **Gia cố `DynamicGradScaler` & fail-fast ([`src/backend/mod.rs`](../src/backend/mod.rs), [`src/train/cuda_trainer.rs`](../src/train/cuda_trainer.rs)):** Hạ mặc định `HalfPrecision::Fp16` từ `scale = 1024 / max_scale = 65536` xuống **`scale = 256 / max_scale = 1024`** để hạn chế tràn sớm với microbatch Step-QA nhỏ, bổ sung bộ đếm `consecutive_skips: u64`, và dừng sớm kèm thông báo hướng dẫn rõ ràng khi chạm ngưỡng `FP16_MAX_CONSECUTIVE_SKIPS = 20` để không đốt quota GPU.
  - **Self-test hồi quy ([`src/train/self_test.rs`](../src/train/self_test.rs)):** Bổ sung `cuda_fp16_scale1_nan_guard` kiểm tra `step_all_scaled(..., grad_scale=1.0, check_finite=true)` từ chối gradient `NaN` mà không làm bẩn `f32_master`, sau đó nhận gradient hữu hạn và cập nhật bình thường (tổng `112` prod / `113` weave CUDA self-tests khi chạy trên phần cứng).
- **Tương thích ngược:** Tương thích 100% CLI, YAML, dữ liệu `JEPQ` v1/v2 và checkpoint `.safetensors` `v0.1.0`–`v0.4.0`. Không thêm crate ngoài.
- **Trạng thái kiểm chứng:** Đã xác minh trên máy cục bộ bằng `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `JEPA_CUDA_CHECK_ONLY=1 cargo clippy --features cuda --all-targets -- -D warnings`, `cargo test` (gồm unit test `DynamicGradScaler` mới) và `cargo run -- self-test --device cpu`. Kiểm chứng CUDA thực tế (`112/112`) và chạy lại `phase2` trên Tesla T4 (`sm_75`) sẽ thực hiện ở phiên Colab kế tiếp.

---

## Định hướng tiếp theo (Roadmap `v0.5.0+`)

| Phiên bản dự kiến | Hạng mục chính | Mục tiêu |
|---|---|---|
| **`v0.5.0`** | **`Cut Cross-Entropy (CCE)`** ([`arXiv:2411.09009`](https://arxiv.org/abs/2411.09009)) + shard `uint32` (`128k–256k` vocab), packer `.bin`/`.jbin` thuần Rust, và tùy chọn `FP8` (`sm_89+`) / Multi-GPU DDP | Xóa bỏ bộ đệm logit toàn cục cho từ điển lớn và mở rộng huấn luyện đa GPU |
