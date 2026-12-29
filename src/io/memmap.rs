use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{AppError, Result};

pub struct MemmapShardDataset {
    ctx_len: usize,
    stride: usize,
    shard_paths: Vec<PathBuf>,
    mmaps: Vec<Mmap>,
    cum_windows: Vec<usize>,
    total_windows: usize,
}

impl MemmapShardDataset {
    pub fn open(shard_paths: &[PathBuf], ctx_len: usize, stride: Option<usize>) -> Result<Self> {
        if ctx_len == 0 {
            return Err(AppError::InvalidInput(
                "ctx_len must be a positive integer, got 0".to_string(),
            ));
        }
        let effective_stride = stride.unwrap_or(ctx_len);
        if effective_stride == 0 {
            return Err(AppError::InvalidInput(
                "stride must be a positive integer, got 0".to_string(),
            ));
        }
        if shard_paths.is_empty() {
            return Err(AppError::InvalidInput(
                "shard_paths must not be empty".to_string(),
            ));
        }
        let min_tokens = ctx_len
            .checked_add(1)
            .ok_or_else(|| AppError::InvalidInput("ctx_len + 1 overflows usize".to_string()))?;

        let mut mmaps = Vec::with_capacity(shard_paths.len());
        let mut cum_windows = Vec::with_capacity(shard_paths.len());
        let mut running = 0usize;

        for path in shard_paths {
            let file = File::open(path).map_err(|err| {
                AppError::Io(std::io::Error::new(
                    err.kind(),
                    format!("failed to open shard '{}': {err}", path.display()),
                ))
            })?;
            let file_size = file.metadata()?.len();
            if file_size % 2 != 0 {
                return Err(AppError::Format(format!(
                    "shard '{}' has odd byte size {file_size}; expected size % 2 == 0 for uint16",
                    path.display()
                )));
            }
            let num_tokens = usize::try_from(file_size / 2).map_err(|_| {
                AppError::Format(format!(
                    "shard '{}' token count {} overflows usize",
                    path.display(),
                    file_size / 2
                ))
            })?;
            if num_tokens < min_tokens {
                return Err(AppError::Format(format!(
                    "shard '{}' has {num_tokens} tokens, fewer than ctx_len + 1 ({min_tokens})",
                    path.display()
                )));
            }

            // SAFETY: Shard files are read-only, immutable uint16 token blobs staged locally.
            let mmap = unsafe { Mmap::map(&file) }.map_err(|err| {
                AppError::Io(std::io::Error::new(
                    err.kind(),
                    format!("failed to mmap shard '{}': {err}", path.display()),
                ))
            })?;

            let num_windows = (num_tokens - ctx_len - 1) / effective_stride + 1;
            running = running.checked_add(num_windows).ok_or_else(|| {
                AppError::Format("total memmap window count overflows usize".to_string())
            })?;
            mmaps.push(mmap);
            cum_windows.push(running);
        }

        Ok(Self {
            ctx_len,
            stride: effective_stride,
            shard_paths: shard_paths.to_vec(),
            mmaps,
            cum_windows,
            total_windows: running,
        })
    }

    pub fn len(&self) -> usize {
        self.total_windows
    }

    pub fn is_empty(&self) -> bool {
        self.total_windows == 0
    }

    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    pub fn get_window(&self, idx: usize, x_out: &mut [u32], y_out: &mut [u32]) -> Result<()> {
        if idx >= self.total_windows {
            return Err(AppError::InvalidInput(format!(
                "window index {idx} out of range for dataset of length {}",
                self.total_windows
            )));
        }
        if x_out.len() != self.ctx_len {
            return Err(AppError::ShapeMismatch {
                name: "x_out".to_string(),
                expected: vec![self.ctx_len],
                got: vec![x_out.len()],
            });
        }
        if y_out.len() != self.ctx_len {
            return Err(AppError::ShapeMismatch {
                name: "y_out".to_string(),
                expected: vec![self.ctx_len],
                got: vec![y_out.len()],
            });
        }

        let shard_idx = self.cum_windows.partition_point(|&cum| cum <= idx);
        let prev_cum = if shard_idx > 0 {
            self.cum_windows[shard_idx - 1]
        } else {
            0
        };
        let local_idx = idx - prev_cum;
        let start_tok = local_idx
            .checked_mul(self.stride)
            .ok_or_else(|| AppError::Format("window start token overflow".to_string()))?;
        let byte_start = start_tok
            .checked_mul(2)
            .ok_or_else(|| AppError::Format("window byte offset overflow".to_string()))?;
        let win_bytes = (self.ctx_len + 1)
            .checked_mul(2)
            .ok_or_else(|| AppError::Format("window byte length overflow".to_string()))?;
        let byte_end = byte_start
            .checked_add(win_bytes)
            .ok_or_else(|| AppError::Format("window byte end overflow".to_string()))?;

        let slice = self.mmaps[shard_idx]
            .get(byte_start..byte_end)
            .ok_or_else(|| {
                AppError::Format(format!(
                    "window bytes [{byte_start}, {byte_end}) out of bounds for shard '{}'",
                    self.shard_paths[shard_idx].display()
                ))
            })?;

        let mut prev_tok = u16::from_le_bytes([slice[0], slice[1]]) as u32;
        for i in 0..self.ctx_len {
            let next_off = (i + 1) * 2;
            let next_tok = u16::from_le_bytes([slice[next_off], slice[next_off + 1]]) as u32;
            x_out[i] = prev_tok;
            y_out[i] = next_tok;
            prev_tok = next_tok;
        }
        Ok(())
    }

    pub fn shard_count(&self) -> usize {
        self.mmaps.len()
    }
}

pub fn discover_bin_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("bin"))
        })
        .collect();
    paths.sort();
    Ok(paths)
}

fn has_split_prefix(path: &Path, prefix: &str) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let bytes = stem.as_bytes();
    let pbytes = prefix.as_bytes();
    if bytes.len() < pbytes.len() || !bytes[..pbytes.len()].eq_ignore_ascii_case(pbytes) {
        return false;
    }
    match bytes.get(pbytes.len()) {
        None => true,
        Some(&b) => matches!(b, b'_' | b'-' | b'.') || b.is_ascii_digit(),
    }
}

fn filter_by_split_prefix(paths: &[PathBuf], prefix: &str) -> Vec<PathBuf> {
    paths
        .iter()
        .filter(|p| has_split_prefix(p, prefix))
        .cloned()
        .collect()
}

pub fn discover_train_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let all = discover_bin_shards(dir)?;
    let train_only = filter_by_split_prefix(&all, "train");
    if !train_only.is_empty() {
        return Ok(train_only);
    }
    let non_eval: Vec<PathBuf> = all
        .into_iter()
        .filter(|p| !has_split_prefix(p, "val") && !has_split_prefix(p, "test"))
        .collect();
    if non_eval.is_empty() {
        return Err(AppError::InvalidInput(format!(
            "no .bin training shards found in '{}'",
            dir.display()
        )));
    }
    Ok(non_eval)
}

pub fn discover_val_shards(
    shards_dir: &Path,
    val_shards_override: Option<&Path>,
) -> Result<Vec<PathBuf>> {
    if let Some(vdir) = val_shards_override {
        let all = discover_bin_shards(vdir)?;
        let val_only = filter_by_split_prefix(&all, "val");
        if !val_only.is_empty() {
            return Ok(val_only);
        }
        if all.is_empty() {
            return Err(AppError::InvalidInput(format!(
                "no .bin validation shards found in '{}'",
                vdir.display()
            )));
        }
        return Ok(all);
    }
    let all = discover_bin_shards(shards_dir)?;
    Ok(filter_by_split_prefix(&all, "val"))
}
