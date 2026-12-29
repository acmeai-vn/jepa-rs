use std::fs;
use std::path::Path;

use crate::error::{AppError, Result};

pub const JBIN_MAGIC: &[u8; 4] = b"JEPQ";
pub const JBIN_VERSION: u32 = 1;
pub const KIND_QA_SST: u32 = 1;
pub const KIND_QA_ALIGN: u32 = 2;
pub const KIND_QA_DUAL: u32 = 3;
pub const KIND_MONO_PROBE: u32 = 4;

const HEADER_BYTES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaSstRecord {
    pub lat_pos: Option<usize>,
    pub ids: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaAlignRecord {
    pub p_ids: Vec<u16>,
    pub a_ids: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaDualRecord {
    pub rp_ids: Vec<u16>,
    pub ctx_ids: Vec<u16>,
    pub tgt_ids: Vec<i32>,
    pub prompt_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonoProbeRecord {
    pub p_ids: Vec<u16>,
    pub t_ids: Vec<u16>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    path: &'a Path,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize, label: &str) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            AppError::Format(format!(
                "offset overflow reading {label} in '{}'",
                self.path.display()
            ))
        })?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            AppError::Format(format!(
                "unexpected EOF reading {label} (needed {n} bytes, {} remaining) in '{}'",
                self.remaining(),
                self.path.display()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u16(&mut self, label: &str) -> Result<u16> {
        let b = self.take(2, label)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self, label: &str) -> Result<i16> {
        let b = self.take(2, label)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self, label: &str) -> Result<u32> {
        let b = self.take(4, label)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u16_vec(&mut self, count: usize, label: &str) -> Result<Vec<u16>> {
        let byte_len = count.checked_mul(2).ok_or_else(|| {
            AppError::Format(format!(
                "length overflow reading {label} in '{}'",
                self.path.display()
            ))
        })?;
        let raw = self.take(byte_len, label)?;
        Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn read_i32_vec(&mut self, count: usize, label: &str) -> Result<Vec<i32>> {
        let byte_len = count.checked_mul(4).ok_or_else(|| {
            AppError::Format(format!(
                "length overflow reading {label} in '{}'",
                self.path.display()
            ))
        })?;
        let raw = self.take(byte_len, label)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn finish(self) -> Result<()> {
        if self.pos != self.bytes.len() {
            return Err(AppError::Format(format!(
                "unexpected {} trailing bytes in '{}'",
                self.bytes.len() - self.pos,
                self.path.display()
            )));
        }
        Ok(())
    }
}

fn open_jbin<'a>(
    bytes: &'a [u8],
    path: &'a Path,
    expected_kind: u32,
    min_record_bytes: usize,
) -> Result<(Cursor<'a>, usize)> {
    if bytes.len() < HEADER_BYTES {
        return Err(AppError::Format(format!(
            "jbin '{}' is too short ({} bytes, expected >= {HEADER_BYTES})",
            path.display(),
            bytes.len()
        )));
    }
    let mut cur = Cursor {
        bytes,
        pos: 0,
        path,
    };
    let magic = cur.take(4, "magic")?;
    if magic != JBIN_MAGIC {
        return Err(AppError::Format(format!(
            "invalid jbin magic {magic:?} in '{}' (expected {JBIN_MAGIC:?})",
            path.display()
        )));
    }
    let version = cur.read_u32("version")?;
    if version != JBIN_VERSION {
        return Err(AppError::Format(format!(
            "unsupported jbin version {version} in '{}' (expected {JBIN_VERSION})",
            path.display()
        )));
    }
    let kind = cur.read_u32("kind")?;
    if kind != expected_kind {
        return Err(AppError::Format(format!(
            "jbin kind mismatch in '{}': expected {expected_kind}, got {kind}",
            path.display()
        )));
    }
    let num_records = cur.read_u32("num_records")? as usize;
    let max_possible = cur.remaining() / min_record_bytes;
    if num_records > max_possible {
        return Err(AppError::Format(format!(
            "jbin '{}' declares {num_records} records, exceeding capacity {max_possible} for {} payload bytes",
            path.display(),
            cur.remaining()
        )));
    }
    Ok((cur, num_records))
}

fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|err| {
        AppError::Io(std::io::Error::new(
            err.kind(),
            format!("failed to read jbin '{}': {err}", path.display()),
        ))
    })
}

pub fn load_qa_sst(path: &Path) -> Result<Vec<QaSstRecord>> {
    let bytes = read_bytes(path)?;
    let (mut cur, num_records) = open_jbin(&bytes, path, KIND_QA_SST, 4)?;
    let mut records = Vec::with_capacity(num_records);
    for idx in 0..num_records {
        let len = cur.read_u16("qa_sst.len")? as usize;
        let lat_pos_raw = cur.read_i16("qa_sst.lat_pos")?;
        let lat_pos = if lat_pos_raw == -1 {
            None
        } else if lat_pos_raw >= 0 && (lat_pos_raw as usize) < len {
            Some(lat_pos_raw as usize)
        } else {
            return Err(AppError::Format(format!(
                "invalid lat_pos {lat_pos_raw} for record {idx} (len={len}) in '{}'",
                path.display()
            )));
        };
        let ids = cur.read_u16_vec(len, "qa_sst.ids")?;
        records.push(QaSstRecord { lat_pos, ids });
    }
    cur.finish()?;
    Ok(records)
}

pub fn load_qa_align(path: &Path) -> Result<Vec<QaAlignRecord>> {
    let bytes = read_bytes(path)?;
    let (mut cur, num_records) = open_jbin(&bytes, path, KIND_QA_ALIGN, 4)?;
    let mut records = Vec::with_capacity(num_records);
    for _ in 0..num_records {
        let p_len = cur.read_u16("qa_align.p_len")? as usize;
        let a_len = cur.read_u16("qa_align.a_len")? as usize;
        let p_ids = cur.read_u16_vec(p_len, "qa_align.p_ids")?;
        let a_ids = cur.read_u16_vec(a_len, "qa_align.a_ids")?;
        records.push(QaAlignRecord { p_ids, a_ids });
    }
    cur.finish()?;
    Ok(records)
}

pub fn load_qa_dual(path: &Path) -> Result<Vec<QaDualRecord>> {
    let bytes = read_bytes(path)?;
    let (mut cur, num_records) = open_jbin(&bytes, path, KIND_QA_DUAL, 6)?;
    let mut records = Vec::with_capacity(num_records);
    for idx in 0..num_records {
        let rp_len = cur.read_u16("qa_dual.rp_len")? as usize;
        let seq_len = cur.read_u16("qa_dual.seq_len")? as usize;
        let prompt_len = cur.read_u16("qa_dual.prompt_len")? as usize;
        if prompt_len > seq_len {
            return Err(AppError::Format(format!(
                "invalid prompt_len {prompt_len} > seq_len {seq_len} for record {idx} in '{}'",
                path.display()
            )));
        }
        let rp_ids = cur.read_u16_vec(rp_len, "qa_dual.rp_ids")?;
        let ctx_ids = cur.read_u16_vec(seq_len, "qa_dual.ctx_ids")?;
        let tgt_ids = cur.read_i32_vec(seq_len, "qa_dual.tgt_ids")?;
        records.push(QaDualRecord {
            rp_ids,
            ctx_ids,
            tgt_ids,
            prompt_len,
        });
    }
    cur.finish()?;
    Ok(records)
}

pub fn load_mono_probe(path: &Path) -> Result<Vec<MonoProbeRecord>> {
    let bytes = read_bytes(path)?;
    let (mut cur, num_records) = open_jbin(&bytes, path, KIND_MONO_PROBE, 4)?;
    let mut records = Vec::with_capacity(num_records);
    for _ in 0..num_records {
        let p_len = cur.read_u16("mono_probe.p_len")? as usize;
        let t_len = cur.read_u16("mono_probe.t_len")? as usize;
        let p_ids = cur.read_u16_vec(p_len, "mono_probe.p_ids")?;
        let t_ids = cur.read_u16_vec(t_len, "mono_probe.t_ids")?;
        records.push(MonoProbeRecord { p_ids, t_ids });
    }
    cur.finish()?;
    Ok(records)
}
