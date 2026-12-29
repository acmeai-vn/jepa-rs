[English](README.md) | [Tiếng Việt](README.vi.md) · [Lịch sử phiên bản & Công nghệ](docs/changelog.vi.md) · [Định dạng dữ liệu](docs/data-formats.md)

# `jepa-rs`

Engine huấn luyện bằng Rust + CUDA (`sm_80+`) không phụ thuộc runtime bên ngoài cho mô hình ngôn ngữ **JEPA-Reasoner** và **Mono/Dual-Talker**.

`jepa-rs` đóng gói toàn bộ quy trình huấn luyện 4 giai đoạn — Phase 1 pretraining dự đoán token kế tiếp, Phase 2 JEPA-Reasoner rollout & căn chỉnh ngữ nghĩa tiềm ẩn, Mono-Talker probing, và Dual-Talker decoding — thành một binary gốc duy nhất với **0 proc-macro crate** và **0 phụ thuộc Python lúc chạy**.

---

## Tính năng chính

- **Tối giản tối đa phụ thuộc**: Rust edition `2024` (`rust-version = 1.85`), chỉ dùng `memmap2 =0.9.5` và `half =2.4.1`; tự cài đặt bộ phân tích YAML, JSON, đọc/ghi `.safetensors`, nạp dữ liệu nhị phân `JEPQ` và `ChaCha20Rng` thuần `std`.
- **Kernel CUDA `sm_80+` tùy biến + `cuBLASLt`**:
  - Sáu module `.cu` (`norm_rope`, `swiglu`, `flash_attn`, `cross_attn`, `losses`, `optim_ema`) được `build.rs` biên dịch thẳng ra `.fatbin` qua `nvcc`.
  - Trọng số gốc FP32, lan truyền xuôi/ngược BF16, nhân ma trận tensor-core qua `cuBLASLt`, chọn GPU qua `--device cuda:<N>`, và cấp phát shared memory động thích ứng cho `SIGReg`.
  - Gradient checkpointing tự động (`--grad-checkpointing auto|on|off`) ước lượng VRAM theo ngưỡng 80% tổng VRAM cho Reasoner prefill (`estimate_prefill_checkpointing`) và 75% VRAM trống cho Dual-Talker (`estimate_dual_checkpointing`).
- **Đầy đủ kiến trúc JEPA-LM 4 giai đoạn**:
  - **Phase 1 (`phase1`)**: Huấn luyện trước Transformer nhân quả (`ReasonerPhase1`) với RoPE, RMSNorm/HybridNorm và SwiGLU.
  - **Phase 2 (`phase2`)**: `JEPAReasoner` Self-Supervised Thinking (SST) với cặp backbone online/EMA target, rollout song song + BPTT, chống sụp đổ biểu diễn bằng VICReg + SIGReg Epps-Pulley, căn chỉnh QA InfoNCE + Cosine và replay Phase 2B.
  - **Mono-Talker (`mono`)**: Bộ giải mã nhẹ ánh xạ chuỗi trạng thái tiềm ẩn của Reasoner sang token.
  - **Dual-Talker (`dual`)**: Bộ mã hóa-giải mã Skydive Duo V3.1 dùng cross-attention lên biểu diễn đa tầng của Reasoner, tinh chỉnh Top-K LoRA trên Reasoner, ràng buộc Latent Anchor và huấn luyện 2 chặng (Stage 3A/3B).
- **Bộ tự kiểm tra đối chiếu CPU/CUDA tích hợp (`self-test`)**: Kiểm chứng độ chính xác số học và các trường hợp biên cho mọi phép toán CPU/CUDA.

---

## GPU NVIDIA được hỗ trợ (`sm_80+`)

| Kiến trúc | Compute Capability | GPU tiêu biểu |
|-----------|--------------------|---------------|
| Ampere | `sm_80`, `sm_86` | A100, A10G, RTX 3060–3090 |
| Ada Lovelace | `sm_89` | L4, L40S, RTX 4070–4090 |
| Hopper | `sm_90` | H100 |
| Blackwell | `sm_100`, `sm_120` | B200, RTX 50xx |

Các GPU đời cũ hơn Ampere (`< sm_80`, ví dụ T4 / V100) không được hỗ trợ vì kernel sử dụng tập lệnh BF16 / tensor-core từ `sm_80+`.

### Tùy chỉnh kiến trúc `nvcc` qua `JEPA_CUDA_ARCHS`

| `JEPA_CUDA_ARCHS` | Cơ chế |
|-------------------|--------|
| *(không đặt)* | Tự động lấy giao của `[80, 86, 89, 90, 100, 120]` với `nvcc --list-gpu-code` (nhúng PTX ở SM cao nhất để tương thích ngược/tiến). |
| `native` | Truyền `-arch=native` để biên dịch nhanh cho đúng GPU hiện tại. |
| `80,89` (hoặc `sm_80,sm_89`) | Chỉ biên dịch các kiến trúc `sm_80+` được chỉ định. |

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
```

Chạy `jepa-rs --help` để xem toàn bộ tham số tùy chọn (`--max-steps`, `--phase2a-steps`, `--phase2b-steps`, `--stage3a-steps`, `--stage3b-steps`, `--val-shards`, `--eval-every`, `--label-smoothing`, `--warm-resume-weights`, `--resume`).

---

## Checkpoint, Resume & Cấu trúc `.safetensors`

Mỗi giai đoạn lưu checkpoint nguyên tử (ghi file tạm + `fsync` + đổi tên) bên trong `--ckpt-dir`:

```text
<ckpt-dir>/
├── latest/
│   ├── model.safetensors          # Trọng số gốc FP32
│   ├── optimizer.safetensors      # Trạng thái m/v AdamW + step metadata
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

## Giấy phép

`jepa-rs` được phát hành theo giấy phép [`AGPL-3.0-only`](LICENSE).
