use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};

use crate::error::{AppError, Result};
use crate::io::json::{JsonValue, parse_json, write_escaped_string};

const MAX_HEADER_BYTES: u64 = 256 * 1024 * 1024;
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    F16,
    I32,
    I64,
}

impl DType {
    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::I32 => "I32",
            DType::I64 => "I64",
        }
    }

    pub fn from_str_tag(tag: &str) -> Result<Self> {
        match tag {
            "F32" => Ok(DType::F32),
            "BF16" => Ok(DType::BF16),
            "F16" => Ok(DType::F16),
            "I32" => Ok(DType::I32),
            "I64" => Ok(DType::I64),
            other => Err(AppError::Format(format!(
                "unsupported safetensors dtype '{other}'"
            ))),
        }
    }

    pub fn size_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorData {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

fn checked_numel(shape: &[usize], name: &str) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            AppError::Format(format!("shape overflow for tensor '{name}': {shape:?}"))
        })
    })
}

fn checked_byte_len(shape: &[usize], dtype: DType, name: &str) -> Result<usize> {
    let n = checked_numel(shape, name)?;
    n.checked_mul(dtype.size_bytes()).ok_or_else(|| {
        AppError::Format(format!(
            "byte size overflow for tensor '{name}' ({dtype:?}, {shape:?})"
        ))
    })
}

impl TensorData {
    pub fn from_f32(shape: Vec<usize>, values: &[f32], dtype: DType) -> Result<Self> {
        let numel = checked_numel(&shape, "<from_f32>")?;
        if numel != values.len() {
            return Err(AppError::ShapeMismatch {
                name: "<from_f32>".to_string(),
                expected: shape,
                got: vec![values.len()],
            });
        }
        let mut bytes =
            Vec::with_capacity(numel.checked_mul(dtype.size_bytes()).ok_or_else(|| {
                AppError::InvalidInput("tensor byte length overflow".to_string())
            })?);
        match dtype {
            DType::F32 => {
                for &v in values {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            DType::BF16 => {
                for &v in values {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            DType::F16 => {
                for &v in values {
                    bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            DType::I32 | DType::I64 => {
                return Err(AppError::InvalidInput(format!(
                    "cannot build integer dtype {dtype:?} tensor from f32 slice"
                )));
            }
        }
        Ok(Self {
            dtype,
            shape,
            bytes,
        })
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let expected_bytes = checked_byte_len(&self.shape, self.dtype, "<to_f32_vec>")?;
        if self.bytes.len() != expected_bytes {
            return Err(AppError::Format(format!(
                "tensor byte length mismatch: expected {expected_bytes} bytes for {:?} {:?}, got {}",
                self.dtype,
                self.shape,
                self.bytes.len()
            )));
        }
        match self.dtype {
            DType::F32 => Ok(self
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            DType::BF16 => Ok(self
                .bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            DType::F16 => Ok(self
                .bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            DType::I32 | DType::I64 => Err(AppError::Format(format!(
                "cannot convert integer dtype {:?} tensor to f32",
                self.dtype
            ))),
        }
    }
}

fn json_exact_u64(val: &JsonValue, context: &str) -> Result<u64> {
    let n = val
        .as_f64()
        .ok_or_else(|| AppError::Format(format!("expected number for {context}")))?;
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > (1u64 << 53) as f64 {
        return Err(AppError::Format(format!(
            "expected non-negative exact integer for {context}, got {n}"
        )));
    }
    Ok(n as u64)
}

pub fn restore_tied_tok_emb(tensors: &mut BTreeMap<String, TensorData>) {
    if !tensors.contains_key("tok_emb.weight") {
        if let Some(lm_head) = tensors.get("lm_head.weight").cloned() {
            tensors.insert("tok_emb.weight".to_string(), lm_head);
        }
    }
}

pub fn read_safetensors(path: &Path) -> Result<BTreeMap<String, TensorData>> {
    let mut file = File::open(path).map_err(|err| {
        AppError::Io(std::io::Error::new(
            err.kind(),
            format!("failed to open safetensors '{}': {err}", path.display()),
        ))
    })?;
    let file_len = file.metadata()?.len();
    if file_len < 8 {
        return Err(AppError::Format(format!(
            "safetensors '{}' is too short ({file_len} bytes)",
            path.display()
        )));
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > file_len - 8 {
        return Err(AppError::Format(format!(
            "invalid safetensors header length {header_len} in '{}' (file_len={file_len})",
            path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes).map_err(|err| {
        AppError::Format(format!(
            "safetensors header in '{}' is not valid UTF-8: {err}",
            path.display()
        ))
    })?;
    let header_json = parse_json(header_str).map_err(|err| match err {
        AppError::Format(msg) => AppError::Format(format!(
            "invalid safetensors JSON header in '{}': {msg}",
            path.display()
        )),
        other => other,
    })?;
    let obj = header_json.as_object().ok_or_else(|| {
        AppError::Format(format!(
            "safetensors header in '{}' must be a JSON object",
            path.display()
        ))
    })?;

    let data_base = 8u64 + header_len;
    let data_len = file_len - data_base;

    struct TensorEntry {
        name: String,
        dtype: DType,
        shape: Vec<usize>,
        begin: u64,
        end: u64,
    }

    let mut entries = Vec::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            if !matches!(val, JsonValue::Object(_)) {
                return Err(AppError::Format(format!(
                    "__metadata__ in '{}' must be a JSON object",
                    path.display()
                )));
            }
            continue;
        }
        let meta = val.as_object().ok_or_else(|| {
            AppError::Format(format!(
                "tensor metadata for '{name}' in '{}' must be a JSON object",
                path.display()
            ))
        })?;
        let dtype_str = meta
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                AppError::Format(format!(
                    "missing or non-string dtype for tensor '{name}' in '{}'",
                    path.display()
                ))
            })?;
        let dtype = DType::from_str_tag(dtype_str)?;

        let shape_arr = meta
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                AppError::Format(format!(
                    "missing or non-array shape for tensor '{name}' in '{}'",
                    path.display()
                ))
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim_val in shape_arr {
            let dim_u64 = json_exact_u64(dim_val, &format!("{name}.shape"))?;
            let dim = usize::try_from(dim_u64).map_err(|_| {
                AppError::Format(format!(
                    "shape dimension {dim_u64} overflows usize for '{name}'"
                ))
            })?;
            shape.push(dim);
        }

        let offsets_arr = meta
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                AppError::Format(format!(
                    "missing or non-array data_offsets for tensor '{name}' in '{}'",
                    path.display()
                ))
            })?;
        if offsets_arr.len() != 2 {
            return Err(AppError::Format(format!(
                "data_offsets for tensor '{name}' must have length 2, got {}",
                offsets_arr.len()
            )));
        }
        let begin = json_exact_u64(&offsets_arr[0], &format!("{name}.data_offsets[0]"))?;
        let end = json_exact_u64(&offsets_arr[1], &format!("{name}.data_offsets[1]"))?;
        if begin > end || end > data_len {
            return Err(AppError::Format(format!(
                "invalid data_offsets [{begin}, {end}] for tensor '{name}' in '{}' (data_len={data_len})",
                path.display()
            )));
        }
        let expected_bytes = checked_byte_len(&shape, dtype, name)? as u64;
        if end - begin != expected_bytes {
            return Err(AppError::Format(format!(
                "byte length mismatch for tensor '{name}' in '{}': offsets cover {} bytes, expected {expected_bytes}",
                path.display(),
                end - begin
            )));
        }
        entries.push(TensorEntry {
            name: name.clone(),
            dtype,
            shape,
            begin,
            end,
        });
    }

    // Validate non-overlapping data slices.
    entries.sort_by_key(|e| (e.begin, e.end));
    let mut prev_end = 0u64;
    for entry in &entries {
        if entry.begin < prev_end {
            return Err(AppError::Format(format!(
                "overlapping data_offsets detected for tensor '{}' in '{}'",
                entry.name,
                path.display()
            )));
        }
        prev_end = entry.end;
    }

    let mut out = BTreeMap::new();
    for entry in entries {
        let len = (entry.end - entry.begin) as usize;
        let mut bytes = vec![0u8; len];
        if len > 0 {
            file.seek(SeekFrom::Start(data_base + entry.begin))?;
            file.read_exact(&mut bytes)?;
        }
        out.insert(
            entry.name,
            TensorData {
                dtype: entry.dtype,
                shape: entry.shape,
                bytes,
            },
        );
    }
    Ok(out)
}

fn temp_sibling(path: &Path) -> Result<PathBuf> {
    let file_name = path
        .file_name()
        .ok_or_else(|| {
            AppError::InvalidInput(format!(
                "safetensors path '{}' has no file name",
                path.display()
            ))
        })?
        .to_string_lossy();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.{}.{seq}.tmp", std::process::id());
    Ok(path.with_file_name(tmp_name))
}

pub fn write_safetensors_atomic(path: &Path, tensors: &BTreeMap<String, TensorData>) -> Result<()> {
    let mut header = String::from("{");
    let mut offset = 0u64;
    for (idx, (name, tensor)) in tensors.iter().enumerate() {
        let expected_bytes = checked_byte_len(&tensor.shape, tensor.dtype, name)?;
        if tensor.bytes.len() != expected_bytes {
            return Err(AppError::Format(format!(
                "tensor '{name}' byte length {} does not match {:?} {:?} ({expected_bytes} bytes)",
                tensor.bytes.len(),
                tensor.dtype,
                tensor.shape
            )));
        }
        let end = offset.checked_add(expected_bytes as u64).ok_or_else(|| {
            AppError::Format(format!("safetensors total offset overflow at '{name}'"))
        })?;
        if idx > 0 {
            header.push(',');
        }
        write_escaped_string(name, &mut header);
        header.push_str(":{\"dtype\":\"");
        header.push_str(tensor.dtype.as_str());
        header.push_str("\",\"shape\":[");
        for (d_idx, dim) in tensor.shape.iter().enumerate() {
            if d_idx > 0 {
                header.push(',');
            }
            let _ = write!(header, "{dim}");
        }
        let _ = write!(header, "],\"data_offsets\":[{offset},{end}]}}");
        offset = end;
    }
    header.push('}');
    // Align header length to an 8-byte boundary using JSON whitespace (spaces).
    let rem = header.len() % 8;
    if rem != 0 {
        for _ in 0..(8 - rem) {
            header.push(' ');
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let tmp_path = temp_sibling(path)?;
    let write_res = (|| -> Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(header.as_bytes())?;
        for tensor in tensors.values() {
            if !tensor.bytes.is_empty() {
                file.write_all(&tensor.bytes)?;
            }
        }
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}
