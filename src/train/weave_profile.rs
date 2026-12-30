//! Pure-`std` host collector, statistics aggregator, and Chrome Trace / Perfetto JSON exporter
//! for `WeaveProfiler` (`arXiv:2612.06990`) per-warp intra-kernel GPU timelines.
//!
//! Layout matches `cuda/weave_prof.cuh` byte-for-byte:
//! - 16-byte record (`t_start: u64`, `duration: u32`, `stage_id: u16`, `meta: u16`).
//! - `stage_id = (kernel_id << 8) | phase_id`.
//! - `meta = (sm_id << 6) | (warp_id & 0x3F)`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::{AppError, Result};
use crate::io::json::{JsonValue, to_json_string};

pub const DEFAULT_WEAVE_SLICES: u32 = 4096;
pub const DEFAULT_WEAVE_CAP: u32 = 256;
pub const MAX_WEAVE_SLICES: u32 = 65535;
pub const MAX_WEAVE_CAP: u32 = 32767;
pub const MAX_TRACE_EVENTS: usize = 100_000;

// Kernel IDs (must match `cuda/weave_prof.cuh`).
pub const WEAVE_KID_FA_PREFILL_FWD: u8 = 1;
pub const WEAVE_KID_FA_PREFILL_BWD: u8 = 2;
pub const WEAVE_KID_FA_STEP_SPLITK: u8 = 3;
pub const WEAVE_KID_CA_FWD: u8 = 4;
pub const WEAVE_KID_CA_BWD: u8 = 5;
pub const WEAVE_KID_CE_INPLACE: u8 = 6;
pub const WEAVE_KID_WEAK_SIGREG: u8 = 7;
pub const WEAVE_KID_VICREG_TILED: u8 = 8;

// Phase IDs (must match `cuda/weave_prof.cuh`).
pub const WEAVE_PID_Q_LOAD: u8 = 1;
pub const WEAVE_PID_KV_TILE_LOAD_SYNC: u8 = 2;
pub const WEAVE_PID_QK_DOT: u8 = 3;
pub const WEAVE_PID_SOFTMAX_ONLINE: u8 = 4;
pub const WEAVE_PID_PV_ACCUM: u8 = 5;
pub const WEAVE_PID_OUT_STORE: u8 = 6;
pub const WEAVE_PID_KV_LOAD_SYNC: u8 = 7;
pub const WEAVE_PID_DS_COMPUTE: u8 = 8;
pub const WEAVE_PID_DQ_ACCUM: u8 = 9;
pub const WEAVE_PID_DKV_ACCUM: u8 = 10;
pub const WEAVE_PID_DKV_ATOMIC: u8 = 11;
pub const WEAVE_PID_SPLITK_SCAN: u8 = 12;
pub const WEAVE_PID_SPLITK_REDUCE: u8 = 13;
pub const WEAVE_PID_LOGSUMEXP: u8 = 14;
pub const WEAVE_PID_GRAD_STORE: u8 = 15;
pub const WEAVE_PID_PROJ_LOAD: u8 = 16;
pub const WEAVE_PID_COV_REDUCE: u8 = 17;
pub const WEAVE_PID_GRAD_WRITE: u8 = 18;
pub const WEAVE_PID_STATS_REDUCE: u8 = 19;
pub const WEAVE_PID_COV_UNIF: u8 = 20;
pub const WEAVE_PID_UNIF_DOTS: u8 = 21;
pub const WEAVE_PID_UNIF_BWD: u8 = 22;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WeaveEvent {
    pub t_start: u64,
    pub duration: u32,
    pub stage_id: u16,
    pub meta: u16,
}

const _: () = assert!(std::mem::size_of::<WeaveEvent>() == 16);

impl WeaveEvent {
    pub fn pack(t_start: u64, duration: u32, kid: u8, pid: u8, sm_id: u16, warp_id: u8) -> Self {
        Self {
            t_start,
            duration,
            stage_id: ((kid as u16) << 8) | (pid as u16),
            meta: (sm_id << 6) | ((warp_id as u16) & 0x3F),
        }
    }

    pub fn kernel_id(self) -> u8 {
        (self.stage_id >> 8) as u8
    }

    pub fn phase_id(self) -> u8 {
        (self.stage_id & 0xFF) as u8
    }

    pub fn sm_id(self) -> u16 {
        self.meta >> 6
    }

    pub fn warp_id(self) -> u8 {
        (self.meta & 0x3F) as u8
    }

    pub fn is_empty(self) -> bool {
        self.t_start == 0 && self.stage_id == 0
    }

    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.t_start.to_le_bytes());
        out[8..12].copy_from_slice(&self.duration.to_le_bytes());
        out[12..14].copy_from_slice(&self.stage_id.to_le_bytes());
        out[14..16].copy_from_slice(&self.meta.to_le_bytes());
        out
    }

    pub fn from_le_chunk(chunk: &[u8]) -> Option<Self> {
        if chunk.len() != 16 {
            return None;
        }
        let t_start = u64::from_le_bytes(chunk[0..8].try_into().ok()?);
        let duration = u32::from_le_bytes(chunk[8..12].try_into().ok()?);
        let stage_id = u16::from_le_bytes(chunk[12..14].try_into().ok()?);
        let meta = u16::from_le_bytes(chunk[14..16].try_into().ok()?);
        Some(Self {
            t_start,
            duration,
            stage_id,
            meta,
        })
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Vec<Self> {
        bytes
            .chunks_exact(16)
            .filter_map(Self::from_le_chunk)
            .filter(|ev| !ev.is_empty())
            .collect()
    }
}

pub fn kernel_name(kid: u8) -> &'static str {
    match kid {
        WEAVE_KID_FA_PREFILL_FWD => "flash_attn.prefill_fwd",
        WEAVE_KID_FA_PREFILL_BWD => "flash_attn.prefill_bwd",
        WEAVE_KID_FA_STEP_SPLITK => "flash_attn.step_splitk",
        WEAVE_KID_CA_FWD => "cross_attn.fwd",
        WEAVE_KID_CA_BWD => "cross_attn.bwd",
        WEAVE_KID_CE_INPLACE => "losses.ce_inplace",
        WEAVE_KID_WEAK_SIGREG => "losses.weak_sigreg",
        WEAVE_KID_VICREG_TILED => "losses.vicreg_tiled",
        _ => "unknown_kernel",
    }
}

pub fn phase_name(pid: u8) -> &'static str {
    match pid {
        WEAVE_PID_Q_LOAD => "q_load",
        WEAVE_PID_KV_TILE_LOAD_SYNC => "kv_tile_load_sync",
        WEAVE_PID_QK_DOT => "qk_dot",
        WEAVE_PID_SOFTMAX_ONLINE => "softmax_online",
        WEAVE_PID_PV_ACCUM => "pv_accum",
        WEAVE_PID_OUT_STORE => "out_store",
        WEAVE_PID_KV_LOAD_SYNC => "kv_load_sync",
        WEAVE_PID_DS_COMPUTE => "ds_compute",
        WEAVE_PID_DQ_ACCUM => "dq_accum",
        WEAVE_PID_DKV_ACCUM => "dkv_accum",
        WEAVE_PID_DKV_ATOMIC => "dkv_atomic",
        WEAVE_PID_SPLITK_SCAN => "splitk_scan",
        WEAVE_PID_SPLITK_REDUCE => "splitk_reduce",
        WEAVE_PID_LOGSUMEXP => "logsumexp",
        WEAVE_PID_GRAD_STORE => "grad_store",
        WEAVE_PID_PROJ_LOAD => "proj_load",
        WEAVE_PID_COV_REDUCE => "cov_reduce",
        WEAVE_PID_GRAD_WRITE => "grad_write",
        WEAVE_PID_STATS_REDUCE => "stats_reduce",
        WEAVE_PID_COV_UNIF => "cov_unif",
        WEAVE_PID_UNIF_DOTS => "unif_dots",
        WEAVE_PID_UNIF_BWD => "unif_bwd",
        _ => "unknown_phase",
    }
}

pub fn stage_name(stage_id: u16) -> String {
    let kid = (stage_id >> 8) as u8;
    let pid = (stage_id & 0xFF) as u8;
    format!("{}.{}", kernel_name(kid), phase_name(pid))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeaveProfileConfig {
    pub out_path: PathBuf,
    pub steps: usize,
    pub max_slices: u32,
    pub slice_cap: u32,
}

impl WeaveProfileConfig {
    pub fn from_cli(out_path: PathBuf, steps: usize) -> Result<Self> {
        if steps == 0 {
            return Err(AppError::InvalidInput(
                "--weave-profile-steps must be >= 1".to_string(),
            ));
        }
        let max_slices = parse_env_u32(
            "JEPA_WEAVE_SLICES",
            DEFAULT_WEAVE_SLICES,
            1,
            MAX_WEAVE_SLICES,
        )?;
        let slice_cap = parse_env_u32("JEPA_WEAVE_CAP", DEFAULT_WEAVE_CAP, 1, MAX_WEAVE_CAP)?;
        Ok(Self {
            out_path,
            steps,
            max_slices,
            slice_cap,
        })
    }

    pub fn buffer_bytes(&self) -> Result<usize> {
        (self.max_slices as usize)
            .checked_mul(self.slice_cap as usize)
            .and_then(|slots| slots.checked_mul(16))
            .ok_or_else(|| AppError::InvalidInput("weave-profile buffer size overflow".to_string()))
    }
}

fn parse_env_u32(name: &str, default_val: u32, min_val: u32, max_val: u32) -> Result<u32> {
    let Ok(raw) = std::env::var(name) else {
        return Ok(default_val);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(default_val);
    }
    let val = trimmed
        .parse::<u32>()
        .map_err(|_| AppError::InvalidInput(format!("invalid integer for {name}: '{raw}'")))?;
    if val < min_val || val > max_val {
        return Err(AppError::InvalidInput(format!(
            "{name} must be in {min_val}..={max_val}, got {val}"
        )));
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeaveStageSummary {
    pub stage_id: u16,
    pub name: String,
    pub events: usize,
    pub total_ns: u64,
    pub mean_ns: f64,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub max_ns: u64,
    pub imbalance: f64,
    pub pct: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeaveReport {
    pub max_slices: u32,
    pub slice_cap: u32,
    pub captured_events: usize,
    pub overflow_slices: usize,
    pub grand_total_ns: u64,
    pub stages: Vec<WeaveStageSummary>,
}

fn percentile_sorted(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

impl WeaveReport {
    pub fn from_raw_slices(raw_bytes: &[u8], max_slices: u32, slice_cap: u32) -> Self {
        let slice_bytes = (slice_cap as usize).saturating_mul(16);
        let mut by_stage: BTreeMap<u16, Vec<u64>> = BTreeMap::new();
        let mut captured_events = 0usize;
        let mut overflow_slices = 0usize;
        let mut grand_total_ns = 0u64;

        for s in 0..(max_slices as usize) {
            let start = s.saturating_mul(slice_bytes);
            if start >= raw_bytes.len() {
                break;
            }
            let end = start.saturating_add(slice_bytes).min(raw_bytes.len());
            let mut slice_count = 0usize;
            for chunk in raw_bytes[start..end].chunks_exact(16) {
                let Some(ev) = WeaveEvent::from_le_chunk(chunk) else {
                    continue;
                };
                if ev.is_empty() {
                    continue;
                }
                slice_count += 1;
                captured_events += 1;
                let dur = ev.duration as u64;
                grand_total_ns = grand_total_ns.saturating_add(dur);
                by_stage.entry(ev.stage_id).or_default().push(dur);
            }
            if slice_cap > 0 && slice_count >= slice_cap as usize {
                overflow_slices += 1;
            }
        }

        let mut stages = Vec::with_capacity(by_stage.len());
        for (stage_id, mut durs) in by_stage {
            durs.sort_unstable();
            let count = durs.len();
            let total_ns: u64 = durs.iter().copied().fold(0u64, u64::saturating_add);
            let mean_ns = if count > 0 {
                (total_ns as f64) / (count as f64)
            } else {
                0.0
            };
            let p50_ns = percentile_sorted(&durs, 0.50);
            let p95_ns = percentile_sorted(&durs, 0.95);
            let max_ns = *durs.last().unwrap_or(&0);
            let imbalance = if p50_ns > 0 {
                (p95_ns as f64) / (p50_ns as f64)
            } else {
                1.0
            };
            let pct = if grand_total_ns > 0 {
                100.0 * (total_ns as f64) / (grand_total_ns as f64)
            } else {
                0.0
            };
            stages.push(WeaveStageSummary {
                stage_id,
                name: stage_name(stage_id),
                events: count,
                total_ns,
                mean_ns,
                p50_ns,
                p95_ns,
                max_ns,
                imbalance,
                pct,
            });
        }
        stages.sort_by(|a, b| {
            b.total_ns
                .cmp(&a.total_ns)
                .then_with(|| a.stage_id.cmp(&b.stage_id))
        });

        Self {
            max_slices,
            slice_cap,
            captured_events,
            overflow_slices,
            grand_total_ns,
            stages,
        }
    }

    pub fn format_table(&self) -> String {
        let mut out = format!(
            "weave-profile: {} slices x {} cap | captured={} events | overflow_slices={}\n",
            self.max_slices, self.slice_cap, self.captured_events, self.overflow_slices
        );
        out.push_str(&format!(
            "{:<38} {:>8} {:>10} {:>9} {:>9} {:>9} {:>9} {:>6} {:>6}\n",
            "stage", "events", "total_ms", "mean_ns", "p50_ns", "p95_ns", "max_ns", "imbal", "pct"
        ));
        for st in &self.stages {
            out.push_str(&format!(
                "{:<38} {:>8} {:>10.3} {:>9.0} {:>9} {:>9} {:>9} {:>6.2} {:>5.1}%\n",
                st.name,
                st.events,
                (st.total_ns as f64) / 1.0e6,
                st.mean_ns,
                st.p50_ns,
                st.p95_ns,
                st.max_ns,
                st.imbalance,
                st.pct
            ));
        }
        out
    }

    pub fn write_chrome_trace_json(&self, path: &Path, raw_bytes: &[u8]) -> Result<()> {
        let all_events = WeaveEvent::from_le_bytes(raw_bytes);
        let min_ts = all_events.iter().map(|e| e.t_start).min().unwrap_or(0);
        let step = if all_events.len() > MAX_TRACE_EVENTS {
            (all_events.len() as f64) / (MAX_TRACE_EVENTS as f64)
        } else {
            1.0
        };
        let emit_count = all_events.len().min(MAX_TRACE_EVENTS);
        let mut trace_events = Vec::with_capacity(emit_count);
        for i in 0..emit_count {
            let idx = if all_events.len() > MAX_TRACE_EVENTS {
                ((i as f64) * step).floor() as usize
            } else {
                i
            };
            let ev = all_events[idx.min(all_events.len() - 1)];
            let mut obj = BTreeMap::new();
            let kid = ev.kernel_id();
            obj.insert(
                "name".to_string(),
                JsonValue::String(stage_name(ev.stage_id)),
            );
            obj.insert(
                "cat".to_string(),
                JsonValue::String(kernel_name(kid).to_string()),
            );
            obj.insert("ph".to_string(), JsonValue::String("X".to_string()));
            obj.insert(
                "ts".to_string(),
                JsonValue::Number((ev.t_start.saturating_sub(min_ts) as f64) / 1000.0),
            );
            obj.insert(
                "dur".to_string(),
                JsonValue::Number((ev.duration as f64) / 1000.0),
            );
            obj.insert("pid".to_string(), JsonValue::Number(ev.sm_id() as f64));
            obj.insert("tid".to_string(), JsonValue::Number(ev.warp_id() as f64));
            trace_events.push(JsonValue::Object(obj));
        }

        let mut summary_stages = Vec::with_capacity(self.stages.len());
        for st in &self.stages {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(st.name.clone()));
            m.insert("events".to_string(), JsonValue::Number(st.events as f64));
            m.insert(
                "total_ns".to_string(),
                JsonValue::Number(st.total_ns as f64),
            );
            m.insert("mean_ns".to_string(), JsonValue::Number(st.mean_ns));
            m.insert("p50_ns".to_string(), JsonValue::Number(st.p50_ns as f64));
            m.insert("p95_ns".to_string(), JsonValue::Number(st.p95_ns as f64));
            m.insert("max_ns".to_string(), JsonValue::Number(st.max_ns as f64));
            m.insert("imbalance".to_string(), JsonValue::Number(st.imbalance));
            m.insert("pct".to_string(), JsonValue::Number(st.pct));
            summary_stages.push(JsonValue::Object(m));
        }

        let mut summary = BTreeMap::new();
        summary.insert(
            "max_slices".to_string(),
            JsonValue::Number(self.max_slices as f64),
        );
        summary.insert(
            "slice_cap".to_string(),
            JsonValue::Number(self.slice_cap as f64),
        );
        summary.insert(
            "captured_events".to_string(),
            JsonValue::Number(self.captured_events as f64),
        );
        summary.insert(
            "overflow_slices".to_string(),
            JsonValue::Number(self.overflow_slices as f64),
        );
        summary.insert(
            "grand_total_ns".to_string(),
            JsonValue::Number(self.grand_total_ns as f64),
        );
        summary.insert("stages".to_string(), JsonValue::Array(summary_stages));

        let mut root = BTreeMap::new();
        root.insert(
            "displayTimeUnit".to_string(),
            JsonValue::String("ns".to_string()),
        );
        root.insert("traceEvents".to_string(), JsonValue::Array(trace_events));
        root.insert("jepaSummary".to_string(), JsonValue::Object(summary));

        let text = to_json_string(&JsonValue::Object(root));
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("json.tmp");
        std::fs::write(&tmp_path, text.as_bytes())?;
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }
}
