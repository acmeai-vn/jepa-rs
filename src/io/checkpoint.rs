use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{AppError, Result};
use crate::io::json::{JsonValue, parse_json, to_json_string};
use crate::io::safetensors::{TensorData, read_safetensors, write_safetensors_atomic};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct LoadedCheckpoint {
    pub model: BTreeMap<String, TensorData>,
    pub optimizer: Option<BTreeMap<String, TensorData>>,
    pub extra: Option<BTreeMap<String, TensorData>>,
    pub state: JsonValue,
}

#[derive(Debug, Clone)]
pub struct WarmResumeState {
    pub model: BTreeMap<String, TensorData>,
    pub extra: Option<BTreeMap<String, TensorData>>,
    pub step: usize,
    pub ema_step: usize,
    pub best_val_loss: f64,
}

fn validate_tag(tag: &str) -> Result<()> {
    if tag.is_empty() || tag == "." || tag == ".." || tag.contains('/') || tag.contains('\\') {
        return Err(AppError::InvalidInput(format!(
            "invalid checkpoint tag: {tag:?}"
        )));
    }
    Ok(())
}

fn temp_sibling(path: &Path) -> Result<PathBuf> {
    let file_name = path
        .file_name()
        .ok_or_else(|| {
            AppError::InvalidInput(format!("path '{}' has no file name", path.display()))
        })?
        .to_string_lossy();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id())))
}

pub fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = temp_sibling(path)?;
    let write_res = (|| -> Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(text.as_bytes())?;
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

pub fn copy_file_atomic(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = temp_sibling(dst)?;
    let copy_res = (|| -> Result<()> {
        let mut reader = File::open(src)?;
        let mut writer = File::create(&tmp_path)?;
        std::io::copy(&mut reader, &mut writer)?;
        writer.sync_all()?;
        drop(writer);
        drop(reader);
        fs::rename(&tmp_path, dst)?;
        Ok(())
    })();
    if copy_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    copy_res
}

fn cleanup_stale_tmp_files(dir: &Path) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') && name_str.ends_with(".tmp") {
            let _ = fs::remove_file(&path);
        }
    }
    Ok(())
}

/// Resolve a file or checkpoint directory to its underlying `.safetensors` file.
pub fn resolve_safetensors_path(ckpt_path: &Path) -> Result<PathBuf> {
    if ckpt_path.is_file() {
        return Ok(ckpt_path.to_path_buf());
    }
    if ckpt_path.is_dir() {
        let candidates = [
            ckpt_path.join("model.safetensors"),
            ckpt_path.join("reasoner_phase1.safetensors"),
            ckpt_path.join("reasoner_phase2.safetensors"),
            ckpt_path.join("best_val").join("model.safetensors"),
            ckpt_path.join("latest").join("model.safetensors"),
        ];
        for cand in candidates {
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err(AppError::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!(
            "could not find safetensors checkpoint at '{}'",
            ckpt_path.display()
        ),
    )))
}

pub fn load_model_safetensors(ckpt_path: &Path) -> Result<BTreeMap<String, TensorData>> {
    let resolved = resolve_safetensors_path(ckpt_path)?;
    read_safetensors(&resolved)
}

#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint_atomic(
    ckpt_dir: &Path,
    tag: &str,
    model_tensors: &BTreeMap<String, TensorData>,
    opt_tensors: Option<&BTreeMap<String, TensorData>>,
    extra_tensors: Option<&BTreeMap<String, TensorData>>,
    state_json: &JsonValue,
    keep_only_latest_and_best: bool,
) -> Result<PathBuf> {
    validate_tag(tag)?;
    let tag_dir = ckpt_dir.join(tag);
    fs::create_dir_all(&tag_dir)?;

    cleanup_stale_tmp_files(ckpt_dir)?;
    cleanup_stale_tmp_files(&tag_dir)?;

    write_safetensors_atomic(&tag_dir.join("model.safetensors"), model_tensors)?;

    let extra_path = tag_dir.join("extra_tensors.safetensors");
    if let Some(extra) = extra_tensors {
        write_safetensors_atomic(&extra_path, extra)?;
    } else if extra_path.exists() {
        let _ = fs::remove_file(&extra_path);
    }

    let opt_path = tag_dir.join("optimizer.safetensors");
    if let Some(opt) = opt_tensors {
        write_safetensors_atomic(&opt_path, opt)?;
    } else if opt_path.exists() {
        let _ = fs::remove_file(&opt_path);
    }

    let json_text = to_json_string(state_json);
    write_text_atomic(&tag_dir.join("train_state.json"), &json_text)?;

    if keep_only_latest_and_best {
        for entry in fs::read_dir(ckpt_dir)? {
            let entry = entry?;
            let child = entry.path();
            if !child.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.starts_with('.')
                || name_str == "latest"
                || name_str == "best_val"
                || name_str == tag
            {
                continue;
            }
            if child.join("train_state.json").is_file() {
                fs::remove_dir_all(&child)?;
            }
        }
    }

    Ok(tag_dir)
}

/// Replace Python-emitted unquoted `Infinity`, `-Infinity`, and `NaN` literals with `null`.
fn normalize_python_nonfinite_json(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            let ch = input[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        let rest = &input[i..];
        let prev_is_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if !prev_is_ident {
            let matched = if rest.starts_with("-Infinity") {
                Some(9usize)
            } else if rest.starts_with("Infinity") {
                Some(8usize)
            } else if rest.starts_with("NaN") {
                Some(3usize)
            } else {
                None
            };
            if let Some(len) = matched {
                let next_is_ident = bytes
                    .get(i + len)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
                if !next_is_ident {
                    out.push_str("null");
                    i += len;
                    continue;
                }
            }
        }
        let ch = rest.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_state_json(path: &Path) -> Result<JsonValue> {
    let raw = fs::read_to_string(path).map_err(|err| {
        AppError::Io(std::io::Error::new(
            err.kind(),
            format!("failed to read '{}': {err}", path.display()),
        ))
    })?;
    let normalized = normalize_python_nonfinite_json(&raw);
    parse_json(&normalized).map_err(|err| match err {
        AppError::Format(msg) => AppError::Format(format!(
            "invalid train_state.json '{}': {msg}",
            path.display()
        )),
        other => other,
    })
}

fn parse_optional_usize(state: &JsonValue, key: &str, default_val: usize) -> Result<usize> {
    match state.get(key) {
        None | Some(JsonValue::Null) => Ok(default_val),
        Some(JsonValue::Number(n)) => {
            if !n.is_finite() || *n < 0.0 || n.fract() != 0.0 || *n > (1u64 << 53) as f64 {
                return Err(AppError::Format(format!(
                    "train_state.json key '{key}' must be a non-negative integer, got {n}"
                )));
            }
            Ok(*n as usize)
        }
        Some(other) => Err(AppError::Format(format!(
            "train_state.json key '{key}' must be a number, got {other:?}"
        ))),
    }
}

pub fn load_checkpoint(ckpt_dir: &Path, tag: &str) -> Result<LoadedCheckpoint> {
    validate_tag(tag)?;
    let tag_dir = ckpt_dir.join(tag);
    let model_path = tag_dir.join("model.safetensors");
    let state_path = tag_dir.join("train_state.json");
    if !model_path.is_file() {
        return Err(AppError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "checkpoint model weights not found: '{}'",
                model_path.display()
            ),
        )));
    }
    if !state_path.is_file() {
        return Err(AppError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "checkpoint train_state.json not found: '{}'",
                state_path.display()
            ),
        )));
    }
    let model = read_safetensors(&model_path)?;
    let state = parse_state_json(&state_path)?;
    let opt_path = tag_dir.join("optimizer.safetensors");
    let optimizer = if opt_path.is_file() {
        Some(read_safetensors(&opt_path)?)
    } else {
        None
    };
    let extra_path = tag_dir.join("extra_tensors.safetensors");
    let extra = if extra_path.is_file() {
        Some(read_safetensors(&extra_path)?)
    } else {
        None
    };
    Ok(LoadedCheckpoint {
        model,
        optimizer,
        extra,
        state,
    })
}

pub fn load_warm_resume_weights(python_latest_dir: &Path) -> Result<WarmResumeState> {
    let model_path = python_latest_dir.join("model.safetensors");
    let state_path = python_latest_dir.join("train_state.json");
    if !model_path.is_file() {
        return Err(AppError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "warm-resume model.safetensors not found: '{}'",
                model_path.display()
            ),
        )));
    }
    if !state_path.is_file() {
        return Err(AppError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "warm-resume train_state.json not found: '{}'",
                state_path.display()
            ),
        )));
    }
    let model = read_safetensors(&model_path)?;
    let extra_path = python_latest_dir.join("extra_tensors.safetensors");
    let extra = if extra_path.is_file() {
        Some(read_safetensors(&extra_path)?)
    } else {
        None
    };
    let state = parse_state_json(&state_path)?;
    let step = parse_optional_usize(&state, "step", 0)?;
    let ema_step = parse_optional_usize(&state, "ema_step", step)?;
    let best_val_loss = match state.get("best_val_loss") {
        Some(JsonValue::Number(n)) if n.is_finite() => *n,
        _ => f64::INFINITY,
    };
    Ok(WarmResumeState {
        model,
        extra,
        step,
        ema_step,
        best_val_loss,
    })
}

pub fn append_metrics_jsonl(ckpt_dir: &Path, record: &JsonValue) -> Result<()> {
    fs::create_dir_all(ckpt_dir)?;
    let metrics_path = ckpt_dir.join("metrics.jsonl");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&metrics_path)?;
    let mut line = to_json_string(record);
    line.push('\n');
    file.write_all(line.as_bytes())?;
    file.sync_all()?;
    Ok(())
}
