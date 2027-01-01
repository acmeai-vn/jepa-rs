<p align="center">
  <img src="assets/jepa-rs-banner.webp" alt="jepa-rs — Engine huấn luyện JEPA-Reasoner và Dual-Talker 4 giai đoạn bằng Rust + CUDA sm_75+, không dùng framework ML" width="100%" />
</p>

<h1 align="center">jepa-rs</h1>

<p align="center">
  <strong>Engine huấn luyện JEPA-LM 4 giai đoạn bằng Rust + CUDA đa kiến trúc (<code>sm_75+</code> Turing FP16 / Ampere+ BF16) — không framework ML</strong>
</p>

<p align="center">
  <a href="https://github.com/acmeai-vn/jepa-rs/actions/workflows/ci.yml"><img src="https://github.com/acmeai-vn/jepa-rs/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%201.85%2B-orange?logo=rust" alt="Rust 2024 Edition (1.85+)" />
  <img src="https://img.shields.io/badge/CUDA-sm__75%2B%20FP16%20%7C%20sm__80%2B%20BF16-76B900?logo=nvidia" alt="CUDA sm_75+ FP16 và sm_80+ BF16 Fatbin và PTX" />
  <img src="https://img.shields.io/badge/Dependencies-0%20proc--macros-blue" alt="0 proc-macro dependencies" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--only-green" alt="AGPL-3.0-only License" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.vi.md">Tiếng Việt</a> ·
  <a href="docs/changelog.vi.md">Lịch sử phiên bản &amp; Công nghệ</a> ·
  <a href="docs/data-formats.md">Định dạng dữ liệu</a> ·
  <a href="llms.txt">llms.txt</a>
</p>

**`jepa-rs`** là engine huấn luyện độc lập viết bằng Rust + NVIDIA CUDA tùy biến (`sm_75+`), **không dùng framework ML** (PyTorch/`libtorch`/`candle`/`burn`), dành cho mô hình ngôn ngữ **JEPA-Reasoner** và **Mono/Dual-Talker**. Chỉ phụ thuộc 2 crate Rust nhỏ (`memmap2`, `half`, **0 proc-macro crate**), gọi trực tiếp `libcuda` + `cuBLASLt` trên GPU và 0 Python lúc chạy, `jepa-rs` biên dịch toàn bộ 4 giai đoạn (`phase1` → `phase2` → `mono` → `dual`) thành một binary duy nhất — nhanh hơn **>20×** bản PyTorch tham chiếu trên NVIDIA A100 nhờ `StaticKvArena` 0-copy.

---

## So sánh `jepa-rs` (Rust + CUDA) với bản Python (PyTorch): Điểm nghẽn & Sự vượt trội

> **Bối cảnh đo thực tế trên NVIDIA A100 40 GB:** Với mô hình `JEPAReasoner` 12 tầng (`d_model=640`, `n_heads=10`, `d_ff=1792`, `ctx_len=1024`, `latent_steps=16`, `batch_size=16`, `grad_accum=2`, `15.000` bước Phase 2 JEPA SST + QA Alignment + VICReg/SIGReg + EMA), bộ trainer Python/PyTorch tham chiếu chạy **>13 giờ vẫn chưa xong** (GPU bị đói compute ở mức ~6 GB VRAM). **`jepa-rs`** rút gọn cùng khối lượng huấn luyện xuống **~25–40 phút (nhanh hơn >20×)**, vượt qua **`111`** bài kiểm tra phần cứng CUDA self-test (`112` với `WeaveProfiler`), khớp số học FP32 `< 1e-4`, hỗ trợ `--warm-resume-weights` tiếp nối thẳng từ checkpoint Python dở dang và xuất `.safetensors`.

| Tiêu chí | Bản Python + PyTorch tham chiếu | `jepa-rs` (Rust + CUDA `sm_75+`, không framework ML) |
|----------|----------------------------------|------------------------------------------------------|
| **Thời gian Phase 2 SST (15k steps, 12L, A100)** | **`> 13 giờ` (chưa xong)** | **`~25–40 phút` (nhanh hơn `>20×`)** |
| **KV-cache khi BPTT rollout (`16 bước × 12 tầng`)** | `torch.cat` cấp phát & sao chép lại KV mỗi bước + `192` khung `torch.utils.checkpoint` recompute/microbatch | **`StaticKvArena` cấp phát 1 lần:** 0 copy, 0 alloc, ghi in-place & cộng dồn `dK`/`dV` (`0` rollout recompute) |
| **Batch QA độ dài thay đổi (`Phase 2B` / `Stage 3B`)** | Bucketing theo `(seq_len, lat_pos)` chính xác làm vỡ `B=16` thành `15–16` lượt `B=1` tuần tự (bỏ đói Tensor Core, nhiễu covariance) | **Batched Masked Varlen (`B=16` trong 1 lượt pad):** mask sạch `0` gradient từ pad, Philox replay dropout, thống kê `VICReg`/`SIGReg` toàn batch |
| **Đồng bộ CPU–GPU trong vòng lặp trong** | Khựng `cudaStreamSynchronize` liên tục do `.item()`, Python GC và luồng điều khiển phía host | **`0` đồng bộ vòng lặp trong:** tích lũy metric bất đồng bộ trên GPU (`MetricsDevBuf`), chỉ tải về mỗi `--log-every` bước |
| **VRAM cho Cross-Entropy từ vựng lớn** | Dựng toàn bộ logits FP32 `[B*T, V]` gây tăng vọt hàng GB HBM | **Chunked `1024`-token fused CE (`chunked_lm_head_ce_bwd`):** không bao giờ dựng ma trận `[B*T, V]` FP32 đầy đủ |
| **Kernel chống sụp đổ (`SIGReg` & `VICReg`)** | Đồ thị autograd rời rạc nhiều phép toán (tốn launch overhead & băng thông HBM) | **Kernel `SIGReg` Epps-Pulley `FP64` 17 nút gộp** (smem động) + **9 kernel multi-CTA tiled `VICReg`/`Uniformity`** |
| **Optimizer, ép kiểu BF16 & EMA** | Tách rời `AdamW`, cast dtype và vòng lặp EMA trên Python | **Gộp `adamw_step_and_cast_bf16`** (cập nhật FP32 master + đồng bộ bóng BF16 trong 1 lượt) + EMA GPU gộp |
| **Tối ưu GPU tiêu dùng 16–24 GB VRAM** | Chỉnh checkpoint thủ công, dễ OOM do phân mảnh bộ nhớ khi chạy Dual-Talker 12L | **`--grad-checkpointing auto`** (`cuMemGetInfo` `80%` tổng / `75%` trống) + FIFO stream pool + smem động `99 KB`/`163 KB` |
| **Cây phụ thuộc & dung lượng** | Stack Python + PyTorch + CUDA wheel nặng nhiều GB | **1 binary gốc gọn nhẹ (~vài MB):** 2 crate Rust (`memmap2`, `half`), **0 proc-macro**, **0 Python lúc chạy**, gọi trực tiếp `libcuda` + `cuBLASLt` trên GPU |
| **Độ tương thích GPU & khởi động** | Trói chặt ABI wheel Python/CUDA; mất vài giây để import | **1 binary `.fatbin` + PTX đa kiến trúc** (`sm_75`–`sm_120`: Turing FP16 / Ampere–Blackwell BF16), khởi động `< 50 ms` |

### 5 điểm nghẽn cốt lõi khi huấn luyện JEPA bằng Python & cách `jepa-rs` giải quyết

Với pretraining LLM thông thường, các phép nhân ma trận song song lớn giúp che đi độ trễ của Python. Ngược lại, **huấn luyện JEPA-LM khó hơn nhiều** vì có rollout tiềm ẩn tự hồi quy và căn chỉnh QA độ dài thay đổi:

1. **Tử huyệt BPTT Rollout `q_len = 1` ("hàng trăm kernel nhỏ"):** Trên Python/PyTorch, mỗi microbatch rollout `16` bước qua `12` tầng tạo ra `192` khung `torch.utils.checkpoint` và liên tục gọi `torch.cat` sao chép toàn bộ KV-cache ở cả lượt xuôi lẫn ngược. `jepa-rs` xóa bỏ hoàn toàn hai gánh nặng này bằng **`StaticKvArena`**: bộ đệm KV và `dK`/`dV` nằm cố định trong 1 vùng nhớ, ghi in-place và không recompute rollout.
2. **Vỡ batch `B = 1` trên dữ liệu QA độ dài khác nhau:** Bucketing theo đúng cặp `(seq_len, lat_pos)` chặt nhỏ `batch_size = 16` thành tối đa 16 lượt `B = 1` nối tiếp nhau — làm lãng phí sức mạnh Tensor Core của A100/H100 và khiến thống kê phương sai/hiệp phương sai kém ổn định. `jepa-rs` gom trọn `B = 16` vào 1 lượt **Batched Masked Varlen** (pad đến bội số 32), triệt tiêu hoàn toàn gradient từ pad token và tái tạo dropout chính xác bằng **Philox 4×32-10**.
3. **Khựng pipeline vì `.item()` & đồ thị autograd rời rạc:** Ghi log bằng `.item()` ép `cudaStreamSynchronize` sau mỗi microbatch, làm GPU phải đứng chờ Python xử lý logic và gọi hàng chục kernel regularization rời rạc. `jepa-rs` giữ vòng lặp trong **bất đồng bộ 100%** với `MetricsDevBuf` trên GPU, `SIGReg` `FP64` gộp, **9 kernel multi-CTA tiled `VICReg`/`Uniformity`**, và `adamw_step_and_cast_bf16`.
4. **Đỉnh VRAM từ logits từ vựng & phân mảnh allocator trên GPU 16–24 GB:** Việc dựng `[B*T, V]` FP32 và giữ đồng thời 12 cache decoder `DualTalker` dễ gây tràn VRAM (OOM) trên RTX 3090/4090 hoặc Colab L4. `jepa-rs` dùng chunked CE `1024` token (không dựng full logit FP32) và tự bật recompute tất định theo biên block trên `CudaDualTalker` (ngưỡng `75%` VRAM trống) kết hợp FIFO stream pool.
5. **Môi trường Python/CUDA cồng kềnh và dễ gãy trên cloud:** Stack huấn luyện Python thường xuyên lỗi lệch phiên bản PyTorch/CUDA/ABI và tốn nhiều giây khởi động. `jepa-rs` đóng gói thành một binary duy nhất với **0 proc-macro crate**, đa kiến trúc `.fatbin` + PTX (`sm_75`–`sm_120`), đi kèm lệnh tự kiểm chứng `jepa-rs self-test`.

---

## Tính năng chính

- **Tối giản tối đa phụ thuộc**: Rust edition `2024` (`rust-version = 1.85`), chỉ dùng `memmap2 =0.9.5` và `half =2.4.1`; tự cài đặt bộ phân tích YAML, JSON, đọc/ghi `.safetensors`, nạp dữ liệu nhị phân `JEPQ` và `ChaCha20Rng` thuần `std`.
- **Kernel CUDA C++ `sm_75+` tùy biến + `cuBLASLt`**:
  - Sáu module `.cu` (`norm_rope`, `swiglu`, `flash_attn`, `cross_attn`, `losses`, `optim_ema`) được `build.rs` biên dịch thẳng ra `.fatbin` độ chính xác kép (`*_fp16.fatbin` cho `sm_75`, `*.fatbin` cho `sm_80+`) qua `nvcc`.
  - Trọng số gốc FP32, lan truyền xuôi/ngược FP16 (`sm_75` + `DynamicGradScaler`) hoặc BF16 (`sm_80+`), nhân ma trận tensor-core qua `cuBLASLt`, chọn GPU qua `--device cuda:<N>`, và cấp phát shared memory động thích ứng cho `SIGReg`.
  - Gradient checkpointing tự động (`--grad-checkpointing auto|on|off`) ước lượng VRAM theo ngưỡng 80% tổng VRAM cho Reasoner prefill (`estimate_prefill_checkpointing`) và 75% VRAM trống cho Dual-Talker (`estimate_dual_checkpointing`).
- **Đầy đủ kiến trúc JEPA-LM 4 giai đoạn**:
  - **Phase 1 (`phase1`)**: Huấn luyện trước Transformer nhân quả (`ReasonerPhase1`) với RoPE, RMSNorm/HybridNorm và SwiGLU.
  - **Phase 2 (`phase2`)**: `JEPAReasoner` Self-Supervised Thinking (SST) với cặp backbone online/EMA target, rollout song song + BPTT, chống sụp đổ biểu diễn bằng VICReg + SIGReg Epps-Pulley, căn chỉnh QA InfoNCE + Cosine và replay Phase 2B.
  - **Mono-Talker (`mono`)**: Bộ giải mã nhẹ ánh xạ chuỗi trạng thái tiềm ẩn của Reasoner sang token.
  - **Dual-Talker (`dual`)**: Bộ mã hóa-giải mã Skydive Duo V3.1 dùng cross-attention lên biểu diễn đa tầng của Reasoner, tinh chỉnh Top-K LoRA trên Reasoner, ràng buộc Latent Anchor và huấn luyện 2 chặng (Stage 3A/3B).
- **Bộ tự kiểm tra & đối chiếu số học từng tầng (`self-test` & `parity`)**: `self-test` kiểm chứng phép toán CPU, kernel CUDA và các ca biên số học; `parity` chạy đối chiếu từng tầng kiểu `NumericBridge` (`phase1|phase2|mono|dual`), tự chỉ đích danh `first_divergent_stage`, phân loại nguyên nhân gốc (`nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, `bf16_rounding_drift`) và hỗ trợ `--json-out`.
- **Nâng cấp tùy chọn `v0.2.0`** (giá trị mặc định giữ nguyên 100% hành vi `v0.1.0`):
  - **Bộ tối ưu lai `ASM-Muon` + `AdamW`** (`train.optimizer: asm_muon`, `muon_momentum`, `muon_nesterov`, `muon_ns_steps`, `muon_theta_peak`): giảm một nửa VRAM trạng thái optimizer 2D (`4 B/param` so với `8 B/param`), không đồng bộ D2H trong vòng lặp trong.
  - **`Weak-SIGReg` & `PolarReg`** (`train.reg_mode: sigreg | weak_sigreg | polarreg`): thay thế vòng lặp `FP64` `sin`/`cos` bằng khớp hiệp phương sai ngẫu nhiên thuần `FP32` (`Weak-SIGReg`) hoặc khớp phân vị góc + bán kính pre-L2 không Thrust (`PolarReg`).
  - **Đo độ trôi đa chân trời & neo điểm cuối `LS-JEPA`** (`train.endpoint_loss_weight: 0.0..1.0`): ghi `drift_loss_k{1,4,8,16}` và `rel_drift_pct` khi lưu checkpoint Phase 2 và ổn định rollout sâu bằng neo điểm cuối lồi.
- **Nâng cấp `v0.3.0`: `AF-Muon` (0-AdamW) & `WeaveProfiler` nội kernel**:
  - **`AF-Muon` (`train.optimizer: af_muon`, `optimizer_kind = 2`)**: Loại bỏ hoàn toàn bộ đệm bậc hai `v` của `AdamW` trên toàn model — bảng từ vựng (`tok_emb.weight`, `lm_head.weight` qua *support-aware finite-cap LMO*), tham số 1D/scalar/`lora_*` (chuẩn hóa RMS), và ma trận 2D ẩn (`ASM-Muon`). Trên 12L `d=640, V=32768, d_ff=1792`, VRAM optimizer giảm **`~656 MB` (`AdamW`) → `~412 MB` (`ASM-Muon`) → `~328 MB` (`AF-Muon`, -20.4% so với `ASM-Muon`, -50.0% so với `AdamW`)**. Tùy chỉnh qua `af_muon_cap` (`4.0`), `af_muon_eps` (`1e-8`), `af_muon_aux_lr_scale` (`1.0`).
  - **`WeaveProfiler` (`--features cuda,weave-profile` / `JEPA_WEAVE_PROFILE=1`)**: Profiler nội kernel theo từng warp chỉ tốn 1 thanh ghi 32-bit/warp, `0` shared memory, `0` atomic liên warp, ghi bypass cache 16 byte (`0%` overhead ở bản release mặc định). Truyền `--weave-profile-out <trace.json> [--weave-profile-steps N]` để in bảng warp-stall (`p50`/`p95`/`imbal`) và xuất JSON Perfetto/`chrome://tracing`.
- **Nâng cấp tùy chọn `v0.4.0`: `StepJEPA` & `A²-JEPA` Scope 1** (mặc định `0`/`0.0` giữ nguyên 100% hành vi `v0.1.0`–`v0.3.1`):
  - Định dạng `JEPQ` v2 `STEP_QA` (`kind = 5`, `STEP_QA_IGNORE_LABEL = 0xFFFF`) trung lập miền dữ liệu, `StepHeads` / `CudaStepHeads` chỉ phía student (`step_boundary_emb`, `halting_head`, `inv_dynamics`), `DualTalker` `step_slot_emb`, 14 kernel CUDA `FP32` cho step-head, `MetricsDevBuf` 15 slot, cờ `--step-qa <path.jbin>` cho `phase2`, cùng `parity --mode phase2` V4 và bộ self-test Step-QA (đã kiểm chứng thực tế trên NVIDIA Tesla T4 `sm_75` FP16: `111/111` prod & `112/112` weave CUDA self-test, `parity` V3.1 + V4, và warm-resume V3.1→V4 `--step-qa` E2E).
- **Bản vá `v0.4.1` — Chặn `NaN`/`Inf` trên Turing `sm_75` FP16 tại `scale = 1.0` & Gia cố `DynamicGradScaler`**:
  - Tách `check_finite` khỏi `grad_scale == 1.0` ở cả 4 vòng lặp CUDA để `FP16` luôn từ chối `norm_sq` không hữu hạn kể cả khi đã hạ về `min_scale = 1.0`, hạ mặc định `DynamicGradScaler` `FP16` xuống `scale=256 / max_scale=1024`, thêm cơ chế dừng sớm sau `20` bước skip liên tiếp, và bổ sung self-test `cuda_fp16_scale1_nan_guard` (`112` prod / `113` weave CUDA self-tests).

---

## GPU NVIDIA được hỗ trợ (`sm_75+`)

| Kiến trúc | Compute Capability | Độ chính xác | GPU tiêu biểu |
|-----------|--------------------|--------------|---------------|
| Turing | `sm_75` | `FP16` Tensor Cores + `FP32` accumulate + `DynamicGradScaler` | Tesla T4, RTX 2060–2080 Ti |
| Ampere | `sm_80`, `sm_86` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | A100, A10G, RTX 3060–3090 |
| Ada Lovelace | `sm_89` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | L4, L40S, RTX 4070–4090 |
| Hopper | `sm_90` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | H100 |
| Blackwell | `sm_100`, `sm_120` | `BF16` Tensor Cores + `FP32` accumulate (0-sync) | B200, RTX 50xx |

Các GPU đời cũ hơn Turing (`< sm_75`, ví dụ V100 / P100) không được hỗ trợ; dùng `--device cpu` trên các máy đó.

### Tùy chỉnh kiến trúc `nvcc` qua `JEPA_CUDA_ARCHS`

| `JEPA_CUDA_ARCHS` | Cơ chế |
|-------------------|--------|
| *(không đặt)* | Tự động lấy giao của `[75, 80, 86, 89, 90, 100, 120]` với `nvcc --list-gpu-code` (dual `.fatbin`: `sm_75` FP16 + `sm_80+` BF16 kèm PTX ở SM cao nhất). |
| `native` | Truyền `-arch=native` để biên dịch nhanh cho đúng GPU hiện tại (tự nhận diện FP16/BF16 qua `nvidia-smi`). |
| `75` hoặc `80,89` | Chỉ biên dịch các kiến trúc `sm_75+` chỉ định (`75` tạo FP16 fatbin; `80+` tạo BF16 fatbin). |

---

## Hướng dẫn biên dịch

### 1. Chỉ dùng CPU

```bash
cargo build --release
./target/release/jepa-rs self-test --device cpu
```

### 2. Linux / Google Colab (CUDA)

Yêu cầu `nvcc` cùng thư viện CUDA Driver / cuBLASLt (`libcuda`, `libcublasLt`).

```bash
# Tự cài rustup minimal nếu máy chưa có, build --release --features cuda,
# và chạy `jepa-rs self-test --device cuda`:
./scripts/build_cuda.sh

# Build nhanh cho 1 GPU cụ thể (ví dụ L4 sm_89) và xuất binary ra đường dẫn riêng:
JEPA_CUDA_ARCHS=89 OUT_BIN=/usr/local/bin/jepa-rs ./scripts/build_cuda.sh
```

Hoặc gọi trực tiếp bằng Cargo:

```bash
cargo build --release --features cuda
./target/release/jepa-rs self-test --device cuda
```

### 3. Windows (MSVC + CUDA Toolkit)

Yêu cầu Visual Studio Build Tools (MSVC x64 C++) và NVIDIA CUDA Toolkit (có biến môi trường `CUDA_PATH` và `nvcc.exe`).

```powershell
cargo build --release --features cuda
.\target\release\jepa-rs.exe self-test --device cuda
```

### 4. Kiểm tra biên dịch binding CUDA không cần GPU / Toolkit

```bash
JEPA_CUDA_CHECK_ONLY=1 cargo check --features cuda --all-targets
```

---

## Cấu hình mẫu (`configs/`)

Tất cả cấu hình đi kèm đều trung lập về miền dữ liệu và không chứa khối `data:`:

- [`configs/tiny_cpu.yaml`](configs/tiny_cpu.yaml): Cấu hình thử nghiệm 2 tầng (`d_model=128`, `ctx_len=128`, FP32) để kiểm tra nhanh trên CPU.
- [`configs/small_16gb_gpu.yaml`](configs/small_16gb_gpu.yaml): Cấu hình 8 tầng BF16 (`d_model=512`, `ctx_len=512`, `grad_checkpointing=true`) phù hợp cho GPU 16 GB (L4, RTX 4080, A10G).
- [`configs/base_40gb_gpu.yaml`](configs/base_40gb_gpu.yaml): Công thức chuẩn 12L JEPA-Reasoner + 12L Skydive Duo V3.1 (`d_model=640`, `n_heads=10`, `d_ff=1792`, `ctx_len=1024`, `latent_steps=16`, VICReg + SIGReg + LS-JEPA replay + Top-4 LoRA + Latent Anchor) cho GPU từ 40 GB trở lên (A100, H100, L40S).

---

## Hướng dẫn nhanh 4 giai đoạn CLI

Chuẩn bị shard token `.bin` và gói QA/probe `.jbin` theo đúng đặc tả tại [`docs/data-formats.md`](docs/data-formats.md). Dùng `--device cuda` (hoặc `cuda:0`, `cuda:1`, ...) khi chạy GPU, hoặc `--device cpu` khi thử nghiệm trên CPU.

```bash
# 0. Tự kiểm tra độ khớp số học và thiết bị
jepa-rs self-test --device cuda

# 1. Phase 1: Pretraining dự đoán token kế tiếp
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

# 3. Giai đoạn 3 (Mono): Mono-Talker latent probe
jepa-rs mono \
  --config configs/base_40gb_gpu.yaml \
  --reasoner-ckpt ./runs/phase2/reasoner_phase2.safetensors \
  --mono-probe ./data/mono_probe.jbin \
  --ckpt-dir ./runs/mono \
  --device cuda

# 4. Giai đoạn 3 (Dual): Skydive Duo V3.1 encoder-decoder + Top-4 Reasoner LoRA
jepa-rs dual \
  --config configs/base_40gb_gpu.yaml \
  --shards ./data/shards \
  --qa-train ./data/qa_dual_train.jbin \
  --qa-val ./data/qa_dual_val.jbin \
  --phase1-ckpt ./runs/phase1/reasoner_phase1.safetensors \
  --reasoner-ckpt ./runs/phase2/reasoner_phase2.safetensors \
  --ckpt-dir ./runs/dual \
  --device cuda

# 5. Đối chiếu số học từng tầng chéo backend (CPU FP32 oracle vs CUDA FP16 sm_75 / BF16 sm_80+)
jepa-rs parity \
  --config configs/base_40gb_gpu.yaml \
  --mode phase2 \
  --device cuda \
  --cos-tol 1e-3 \
  --abs-tol 5e-2 \
  --json-out ./runs/parity_phase2.json
```

Chạy `jepa-rs --help` để xem toàn bộ tham số tùy chọn (`--max-steps`, `--phase2a-steps`, `--phase2b-steps`, `--stage3a-steps`, `--stage3b-steps`, `--step-qa`, `--val-shards`, `--eval-every`, `--label-smoothing`, `--warm-resume-weights`, `--resume`, `--ckpt`, `--target-ckpt`, `--seed`, `--cos-tol`, `--abs-tol`, `--json-out`).

---

## Checkpoint, Resume & Cấu trúc `.safetensors`

Mỗi giai đoạn lưu checkpoint nguyên tử (ghi file tạm + `fsync` + đổi tên) bên trong `--ckpt-dir`:

```text
<ckpt-dir>/
├── latest/
│   ├── model.safetensors          # Trọng số gốc FP32
│   ├── optimizer.safetensors      # Trạng thái optimizer theo optimizer_kind (0=AdamW, 1=ASM-Muon, 2=AF-Muon) + step metadata
│   ├── train_state.json           # Số bước, EMA step, best_val_loss, chỉ số huấn luyện
│   └── extra_tensors.safetensors  # Trọng số EMA target (Phase 2) hoặc LoRA (Dual) khi có
├── best_val/                      # Lưu ở phase1 và dual khi val_loss cải thiện
│   └── ...
├── metrics.jsonl                  # Nhật ký JSON theo từng lần lưu
└── <stage_output>.safetensors     # Trọng số xuất cuối cùng
```

Tệp trọng số đầu ra theo từng lệnh:

- `phase1` → `reasoner_phase1.safetensors`
- `phase2` → `reasoner_phase2.safetensors`
- `mono` → `mono_talker.safetensors`
- `dual` → `dual_talker.safetensors` (kèm `reasoner_adapted.safetensors` khi có trọng số LoRA)

Truyền `--resume` để tiếp tục từ `<ckpt-dir>/latest/` (tự động từ chối ghi đè nếu `latest/` thiếu `optimizer.safetensors`).

---

## Câu hỏi thường gặp (FAQ)

### Tại sao dùng Rust không framework + CUDA Driver API thay vì PyTorch hay `candle`/`burn`?
Vòng lặp BPTT rollout của JEPA trên PyTorch tốn phần lớn thời gian cho overhead Python, sao chép KV-cache bằng `torch.cat`, vỡ batch `B=1` và đồng bộ `.item()` liên tục (>13 giờ cho 15k bước Phase 2 trên A100). Rust `2024` (chỉ 2 crate `memmap2`, `half`, **0 proc-macro crate**) kết hợp trực tiếp `libcuda` + `cuBLASLt` (cùng `nvcc` cho 6 module `.cu` trên GPU) mang lại `StaticKvArena` 0-sync, biên dịch nhanh và khớp số học FP32 (`< 1e-4`).

### Hỗ trợ những GPU NVIDIA nào, có chạy được trên GPU 16–24 GB (Tesla T4, RTX 3090/4090, Colab L4) không?
Có. `jepa-rs` hỗ trợ Turing (`sm_75`, FP16 + `DynamicGradScaler` — Tesla T4, RTX 20xx), Ampere (`sm_80`, `sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`) và Blackwell (`sm_100`, `sm_120`) trong một binary `.fatbin` độ chính xác kép + PTX duy nhất. Hàm `plan_sigreg_smem` tự thích ứng với ngưỡng `99 KB` opt-in shared memory của GPU tiêu dùng, và `--grad-checkpointing auto` tự bật recompute theo block cho `CudaDualTalker` để vừa VRAM 16–24 GB.

### Checkpoint có tương thích HuggingFace `.safetensors` và PyTorch không?
Có. Mọi giai đoạn đều lưu `.safetensors` nguyên tử theo đúng quy tắc loại trùng lặp trọng số tied theo bảng chữ cái (`lm_head.weight` được ghi, bỏ `tok_emb.weight` khi `tie_embeddings = true`). Với cấu hình chuẩn `step_max_k = 0` (`v0.1.0`–`v0.3.1`), các file xuất cuối nạp trực tiếp bằng `safetensors.torch.load_model(..., strict=True)`. Khi bật `v0.4.0` `StepJEPA`/`A²-JEPA` (`step_max_k > 0`), checkpoint Reasoner có thêm các key V4 phía student (`step_boundary_emb.*`, `halting_head.*`, `inv_dynamics.*`) và `dual_talker.safetensors` có thêm `step_slot_emb.weight`; chỉ cần lọc đúng 4 tiền tố này khi nạp vào model PyTorch V3 chưa có đầu V4.

### Làm sao chuẩn bị dữ liệu riêng (`.bin` và `.jbin`)?
Đóng gói văn bản đã tokenize thành shard `uint16` little-endian `.bin` (đặt tiền tố `train*.bin` / `val*.bin` để tự tách train/val không rò rỉ) và đóng gói dữ liệu QA/probe thành định dạng `JEPQ` v1 (`kind = 1..=4`) hoặc `JEPQ` v2 (`kind = 5`, `STEP_QA`) `.jbin` (header 16 byte). Chi tiết từng byte và đoạn code Python mẫu có sẵn trong [`docs/data-formats.md`](docs/data-formats.md).

---

## Giấy phép

`jepa-rs` được phát hành theo giấy phép [`AGPL-3.0-only`](LICENSE).
