use std::fs;
use std::path::Path;

use crate::config::ModelConfig;
use crate::error::{AppError, Result};

pub const JBIN_MAGIC: &[u8; 4] = b"JEPQ";
pub const JBIN_VERSION: u32 = 1;
pub const JBIN_VERSION_V2: u32 = 2;
pub const KIND_QA_SST: u32 = 1;
pub const KIND_QA_ALIGN: u32 = 2;
pub const KIND_QA_DUAL: u32 = 3;
pub const KIND_MONO_PROBE: u32 = 4;
pub const KIND_STEP_QA: u32 = 5;
pub const STEP_QA_IGNORE_LABEL: u16 = 0xFFFF;

const HEADER_BYTES: usize = 16;
const STEP_QA_RECORD_HEADER_BYTES: usize = 16;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepQaRecord {
    pub q_ids: Vec<u16>,
    pub domain_id: u16,
    pub constraint_id: u16,
    pub action_id: u16,
    pub step_spans: Vec<(u16, u16)>,
    pub step_tok_ids: Vec<u16>,
    pub ans_ids: Vec<u16>,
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

    fn read_u8(&mut self, label: &str) -> Result<u8> {
        let b = self.take(1, label)?;
        Ok(b[0])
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
    open_jbin_versioned(bytes, path, JBIN_VERSION, expected_kind, min_record_bytes)
}

fn open_jbin_versioned<'a>(
    bytes: &'a [u8],
    path: &'a Path,
    expected_version: u32,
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
    if version != expected_version {
        return Err(AppError::Format(format!(
            "unsupported jbin version {version} in '{}' (expected {expected_version})",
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

pub fn encode_step_qa(records: &[StepQaRecord]) -> Result<Vec<u8>> {
    let num_records = u32::try_from(records.len()).map_err(|_| {
        AppError::InvalidInput(format!(
            "step_qa record count {} exceeds u32::MAX",
            records.len()
        ))
    })?;
    let mut out = Vec::with_capacity(HEADER_BYTES);
    out.extend_from_slice(JBIN_MAGIC);
    out.extend_from_slice(&JBIN_VERSION_V2.to_le_bytes());
    out.extend_from_slice(&KIND_STEP_QA.to_le_bytes());
    out.extend_from_slice(&num_records.to_le_bytes());

    for (idx, rec) in records.iter().enumerate() {
        if rec.q_ids.is_empty() {
            return Err(AppError::InvalidInput(format!(
                "step_qa record {idx} must have q_len >= 1"
            )));
        }
        let q_len = u16::try_from(rec.q_ids.len()).map_err(|_| {
            AppError::InvalidInput(format!(
                "step_qa record {idx} q_len {} exceeds u16::MAX",
                rec.q_ids.len()
            ))
        })?;
        if rec.step_spans.is_empty() {
            return Err(AppError::InvalidInput(format!(
                "step_qa record {idx} must have step_count >= 1"
            )));
        }
        let step_count = u8::try_from(rec.step_spans.len()).map_err(|_| {
            AppError::InvalidInput(format!(
                "step_qa record {idx} step_count {} exceeds u8::MAX",
                rec.step_spans.len()
            ))
        })?;
        let step_tok_len = u16::try_from(rec.step_tok_ids.len()).map_err(|_| {
            AppError::InvalidInput(format!(
                "step_qa record {idx} step_tok_len {} exceeds u16::MAX",
                rec.step_tok_ids.len()
            ))
        })?;
        let ans_len = u16::try_from(rec.ans_ids.len()).map_err(|_| {
            AppError::InvalidInput(format!(
                "step_qa record {idx} ans_len {} exceeds u16::MAX",
                rec.ans_ids.len()
            ))
        })?;
        for (s_idx, &(offset, len)) in rec.step_spans.iter().enumerate() {
            if len == 0 {
                return Err(AppError::InvalidInput(format!(
                    "step_qa record {idx} span {s_idx} must have len >= 1"
                )));
            }
            let end = (offset as usize).checked_add(len as usize);
            if end.is_none_or(|e| e > rec.step_tok_ids.len()) {
                return Err(AppError::InvalidInput(format!(
                    "step_qa record {idx} span {s_idx} ({offset}..+{len}) exceeds step_tok_len {}",
                    rec.step_tok_ids.len()
                )));
            }
        }

        out.extend_from_slice(&q_len.to_le_bytes());
        out.extend_from_slice(&rec.domain_id.to_le_bytes());
        out.extend_from_slice(&rec.constraint_id.to_le_bytes());
        out.extend_from_slice(&rec.action_id.to_le_bytes());
        out.push(step_count);
        out.push(0u8);
        out.extend_from_slice(&step_tok_len.to_le_bytes());
        out.extend_from_slice(&ans_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        for &(offset, len) in &rec.step_spans {
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
        for &id in &rec.q_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        for &id in &rec.step_tok_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        for &id in &rec.ans_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
    Ok(out)
}

pub fn load_step_qa(path: &Path) -> Result<Vec<StepQaRecord>> {
    let bytes = read_bytes(path)?;
    // Minimum valid record: 16B header + 1 span (4B) + 1 q_id (2B) + 1 step_tok (2B) = 24B.
    let (mut cur, num_records) = open_jbin_versioned(
        &bytes,
        path,
        JBIN_VERSION_V2,
        KIND_STEP_QA,
        STEP_QA_RECORD_HEADER_BYTES + 8,
    )?;
    let mut records = Vec::with_capacity(num_records);
    for idx in 0..num_records {
        let q_len = cur.read_u16("step_qa.q_len")? as usize;
        if q_len == 0 {
            return Err(AppError::Format(format!(
                "invalid q_len 0 for step_qa record {idx} in '{}'",
                path.display()
            )));
        }
        let domain_id = cur.read_u16("step_qa.domain_id")?;
        let constraint_id = cur.read_u16("step_qa.constraint_id")?;
        let action_id = cur.read_u16("step_qa.action_id")?;
        let step_count = cur.read_u8("step_qa.step_count")? as usize;
        if step_count == 0 {
            return Err(AppError::Format(format!(
                "invalid step_count 0 for step_qa record {idx} in '{}'",
                path.display()
            )));
        }
        let reserved = cur.read_u8("step_qa.reserved")?;
        if reserved != 0 {
            return Err(AppError::Format(format!(
                "non-zero reserved byte {reserved} for step_qa record {idx} in '{}'",
                path.display()
            )));
        }
        let step_tok_len = cur.read_u16("step_qa.step_tok_len")? as usize;
        let ans_len = cur.read_u16("step_qa.ans_len")? as usize;
        let reserved2 = cur.read_u16("step_qa.reserved2")?;
        if reserved2 != 0 {
            return Err(AppError::Format(format!(
                "non-zero reserved2 field {reserved2} for step_qa record {idx} in '{}'",
                path.display()
            )));
        }

        let mut step_spans = Vec::with_capacity(step_count);
        for s_idx in 0..step_count {
            let offset = cur.read_u16("step_qa.span.offset")?;
            let len = cur.read_u16("step_qa.span.len")?;
            if len == 0 {
                return Err(AppError::Format(format!(
                    "invalid span len 0 at span {s_idx} of step_qa record {idx} in '{}'",
                    path.display()
                )));
            }
            let end = (offset as usize).checked_add(len as usize);
            if end.is_none_or(|e| e > step_tok_len) {
                return Err(AppError::Format(format!(
                    "span {s_idx} ({offset}..+{len}) exceeds step_tok_len {step_tok_len} in step_qa record {idx} of '{}'",
                    path.display()
                )));
            }
            step_spans.push((offset, len));
        }

        let q_ids = cur.read_u16_vec(q_len, "step_qa.q_ids")?;
        let step_tok_ids = cur.read_u16_vec(step_tok_len, "step_qa.step_tok_ids")?;
        let ans_ids = cur.read_u16_vec(ans_len, "step_qa.ans_ids")?;
        records.push(StepQaRecord {
            q_ids,
            domain_id,
            constraint_id,
            action_id,
            step_spans,
            step_tok_ids,
            ans_ids,
        });
    }
    cur.finish()?;
    Ok(records)
}

fn check_head_label(name: &str, label: u16, num_classes: usize, idx: usize) -> Result<()> {
    if num_classes > 0 && label != STEP_QA_IGNORE_LABEL && (label as usize) >= num_classes {
        return Err(AppError::Format(format!(
            "step_qa record {idx} has out-of-range {name}={label} (expected 0..{num_classes} or 0x{STEP_QA_IGNORE_LABEL:04X})"
        )));
    }
    Ok(())
}

pub fn validate_and_filter_step_qa(
    records: Vec<StepQaRecord>,
    cfg: &ModelConfig,
) -> Result<(Vec<StepQaRecord>, usize)> {
    let mut kept = Vec::with_capacity(records.len());
    let mut skipped = 0usize;
    let max_span_len = cfg.ctx_len.min(u16::MAX as usize) as u16;
    for (idx, mut rec) in records.into_iter().enumerate() {
        check_head_label("domain_id", rec.domain_id, cfg.domain_classes, idx)?;
        check_head_label(
            "constraint_id",
            rec.constraint_id,
            cfg.constraint_classes,
            idx,
        )?;
        check_head_label("action_id", rec.action_id, cfg.action_classes, idx)?;

        if rec.step_spans.len() > cfg.step_max_k
            || rec.q_ids.len().saturating_add(rec.step_spans.len()) > cfg.ctx_len
        {
            skipped += 1;
            continue;
        }
        for span in &mut rec.step_spans {
            if (span.1 as usize) > cfg.ctx_len {
                span.1 = max_span_len;
            }
        }
        kept.push(rec);
    }
    Ok((kept, skipped))
}
