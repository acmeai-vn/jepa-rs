# Data Formats (`.bin` & `.jbin`)

`jepa-rs` reads two binary formats directly via `memmap2` and `std::fs` without any Python runtime dependency. All multi-byte integers are **little-endian**.

## 1. Special Token IDs

Token IDs `0..8` are reserved by `SPECIAL_TOKENS` in [`src/config.rs`](../src/config.rs):

| ID | Token |
|---:|-------|
| `0` | `<\|pad\|>` |
| `1` | `<\|bos\|>` |
| `2` | `<\|eos\|>` |
| `3` | `<\|im_start\|>` |
| `4` | `<\|im_end\|>` |
| `5` | `<\|think\|>` |
| `6` | `<\|latent_start\|>` |
| `7` | `<\|latent_end\|>` |

`model.vocab_size` must satisfy `8 <= vocab_size <= 65535` so every token ID fits in `uint16`.

---

## 2. Pretraining Token Shards (`.bin`)

Each `.bin` file is a headerless, contiguous array of little-endian `uint16` token IDs:

- **Byte size**: must be even (`size_bytes % 2 == 0`).
- **Minimum tokens**: at least `ctx_len + 1` tokens per shard (`size_bytes / 2 >= ctx_len + 1`).
- **Windowing**: non-overlapping stride `ctx_len` produces input `x = tokens[t .. t + ctx_len]` and next-token target `y = tokens[t + 1 .. t + 1 + ctx_len]`.

### Shard Discovery Rules (`--shards` & `--val-shards`)

Defined in [`src/io/memmap.rs`](../src/io/memmap.rs):

- **Training shards** (`discover_train_shards`):
  1. Case-insensitive `.bin` files in `--shards` with prefix `train` (boundary-checked: `train.bin`, `train_000.bin`, `train-000.bin`, `train000.bin`).
  2. Fallback: if no `train*` files exist, all `.bin` files in `--shards` excluding `val*` and `test*` prefixes.
- **Validation shards** (`discover_val_shards`):
  1. If `--val-shards <dir>` is set: uses `val*.bin` in `<dir>`, or all `.bin` files in `<dir>` if no `val*` prefix is present.
  2. Otherwise: uses `val*.bin` inside `--shards` (optional — Phase 1 falls back to training loss tracking if none exist).

---

## 3. Packed QA & Probe Format (`.jbin` / `JEPQ` v1)

Defined in [`src/io/qa_pack.rs`](../src/io/qa_pack.rs).

### File Header (16 bytes)

| Offset | Size | Type | Value / Meaning |
|-------:|-----:|------|-----------------|
| `0` | `4` | `[u8; 4]` | Magic bytes `b"JEPQ"` |
| `4` | `4` | `u32` LE | Format version (`1`) |
| `8` | `4` | `u32` LE | Record kind (`1..=4`) |
| `12` | `4` | `u32` LE | `num_records` |

Immediately after the 16-byte header follow `num_records` records packed back-to-back with **zero** trailing bytes.

### Record Kind `1`: `KIND_QA_SST` (`--qa-sst`)

Used by Phase 2A/2B SST on QA sequences.

| Field | Type | Description |
|-------|------|-------------|
| `len` | `u16` LE | Sequence length |
| `lat_pos` | `i16` LE | Latent boundary index (`-1` for none, or `0 <= lat_pos < len`) |
| `ids` | `u16[len]` LE | Token IDs |

### Record Kind `2`: `KIND_QA_ALIGN` (`--qa-align`)

Used by Phase 2B InfoNCE + Cosine QA Alignment.

| Field | Type | Description |
|-------|------|-------------|
| `p_len` | `u16` LE | Prompt token length |
| `a_len` | `u16` LE | Answer token length |
| `p_ids` | `u16[p_len]` LE | Prompt token IDs |
| `a_ids` | `u16[a_len]` LE | Answer token IDs |

### Record Kind `3`: `KIND_QA_DUAL` (`--qa-train`, `--qa-val`)

Used by Dual-Talker SFT (Stage 3A/3B).

| Field | Type | Description |
|-------|------|-------------|
| `rp_len` | `u16` LE | Reasoner prompt length |
| `seq_len` | `u16` LE | Decoder context & target length |
| `prompt_len` | `u16` LE | Prompt prefix length inside decoder sequence (`prompt_len <= seq_len`) |
| `rp_ids` | `u16[rp_len]` LE | Reasoner prompt token IDs |
| `ctx_ids` | `u16[seq_len]` LE | Decoder input token IDs |
| `tgt_ids` | `i32[seq_len]` LE | Decoder target token IDs (`-100` for masked prompt/pad tokens) |

### Record Kind `4`: `KIND_MONO_PROBE` (`--mono-probe`)

Used by Mono-Talker latent-to-token probing.

| Field | Type | Description |
|-------|------|-------------|
| `p_len` | `u16` LE | Reasoner prompt length |
| `t_len` | `u16` LE | Target token count (truncated to `latent_steps` at load time) |
| `p_ids` | `u16[p_len]` LE | Prompt token IDs |
| `t_ids` | `u16[t_len]` LE | Probe target token IDs |

---

## 4. Reference Python Packing Snippet

```python
import struct
from pathlib import Path

def write_bin_shard(path: Path, token_ids: list[int]) -> None:
    path.write_bytes(struct.pack(f"<{len(token_ids)}H", *token_ids))

def write_jbin(path: Path, kind: int, records: list[bytes]) -> None:
    header = struct.pack("<4sIII", b"JEPQ", 1, kind, len(records))
    path.write_bytes(header + b"".join(records))

def pack_qa_sst(ids: list[int], lat_pos: int = -1) -> bytes:
    return struct.pack(f"<Hh{len(ids)}H", len(ids), lat_pos, *ids)

def pack_qa_align(p_ids: list[int], a_ids: list[int]) -> bytes:
    return struct.pack(f"<HH{len(p_ids)}H{len(a_ids)}H", len(p_ids), len(a_ids), *p_ids, *a_ids)

def pack_qa_dual(rp_ids: list[int], ctx_ids: list[int], tgt_ids: list[int], prompt_len: int) -> bytes:
    assert len(ctx_ids) == len(tgt_ids) and prompt_len <= len(ctx_ids)
    return struct.pack(
        f"<HHH{len(rp_ids)}H{len(ctx_ids)}H{len(tgt_ids)}i",
        len(rp_ids), len(ctx_ids), prompt_len, *rp_ids, *ctx_ids, *tgt_ids,
    )

def pack_mono_probe(p_ids: list[int], t_ids: list[int]) -> bytes:
    return struct.pack(f"<HH{len(p_ids)}H{len(t_ids)}H", len(p_ids), len(t_ids), *p_ids, *t_ids)
```
