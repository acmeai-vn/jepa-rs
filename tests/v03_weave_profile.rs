use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use jepa_rs::io::json::parse_json;
use jepa_rs::train::weave_profile::{
    WEAVE_KID_CA_FWD, WEAVE_KID_FA_PREFILL_FWD, WEAVE_KID_VICREG_TILED,
    WEAVE_PID_KV_TILE_LOAD_SYNC, WEAVE_PID_QK_DOT, WEAVE_PID_UNIF_BWD, WEAVE_PID_UNIF_DOTS,
    WeaveEvent, WeaveReport, stage_name,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

#[test]
fn test_weave_event_16b_roundtrip_and_bit_unpacking() {
    assert_eq!(std::mem::size_of::<WeaveEvent>(), 16);
    let ev = WeaveEvent::pack(
        1_234_567_890,
        420,
        WEAVE_KID_FA_PREFILL_FWD,
        WEAVE_PID_QK_DOT,
        17,
        5,
    );
    let bytes = ev.to_le_bytes();
    let decoded = WeaveEvent::from_le_chunk(&bytes).unwrap();
    assert_eq!(decoded, ev);
    assert_eq!(decoded.kernel_id(), WEAVE_KID_FA_PREFILL_FWD);
    assert_eq!(decoded.phase_id(), WEAVE_PID_QK_DOT);
    assert_eq!(decoded.sm_id(), 17);
    assert_eq!(decoded.warp_id(), 5);
    assert_eq!(
        stage_name(decoded.stage_id),
        "flash_attn.prefill_fwd.qk_dot"
    );
    assert_eq!(
        stage_name(((WEAVE_KID_VICREG_TILED as u16) << 8) | (WEAVE_PID_UNIF_DOTS as u16)),
        "losses.vicreg_tiled.unif_dots"
    );
    assert_eq!(
        stage_name(((WEAVE_KID_VICREG_TILED as u16) << 8) | (WEAVE_PID_UNIF_BWD as u16)),
        "losses.vicreg_tiled.unif_bwd"
    );
}

#[test]
fn test_weave_report_percentiles_overflow_and_chrome_trace_json() {
    let max_slices = 2u32;
    let slice_cap = 4u32;
    let mut raw = vec![0u8; (max_slices as usize) * (slice_cap as usize) * 16];
    let mut put = |slice: usize, slot: usize, ev: WeaveEvent| {
        let off = (slice * (slice_cap as usize) + slot) * 16;
        raw[off..off + 16].copy_from_slice(&ev.to_le_bytes());
    };

    // Slice 0 fills all 4 slots -> counts as overflow slice.
    put(
        0,
        0,
        WeaveEvent::pack(1000, 100, WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_QK_DOT, 0, 0),
    );
    put(
        0,
        1,
        WeaveEvent::pack(1200, 200, WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_QK_DOT, 0, 0),
    );
    put(
        0,
        2,
        WeaveEvent::pack(1500, 300, WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_QK_DOT, 0, 0),
    );
    put(
        0,
        3,
        WeaveEvent::pack(2000, 400, WEAVE_KID_FA_PREFILL_FWD, WEAVE_PID_QK_DOT, 0, 0),
    );

    // Slice 1 has 1 event -> not overflow.
    put(
        1,
        0,
        WeaveEvent::pack(
            1100,
            1500,
            WEAVE_KID_CA_FWD,
            WEAVE_PID_KV_TILE_LOAD_SYNC,
            1,
            2,
        ),
    );

    let report = WeaveReport::from_raw_slices(&raw, max_slices, slice_cap);
    assert_eq!(report.captured_events, 5);
    assert_eq!(report.overflow_slices, 1);
    assert_eq!(report.grand_total_ns, 2500);
    assert_eq!(report.stages.len(), 2);

    // Sorted descending by total_ns: cross_attn (1500) before flash_attn (1000).
    assert_eq!(report.stages[0].name, "cross_attn.fwd.kv_tile_load_sync");
    assert_eq!(report.stages[0].total_ns, 1500);
    assert!((report.stages[0].pct - 60.0).abs() < 1e-6);

    assert_eq!(report.stages[1].name, "flash_attn.prefill_fwd.qk_dot");
    assert_eq!(report.stages[1].total_ns, 1000);
    assert_eq!(report.stages[1].max_ns, 400);
    assert!(report.stages[1].p95_ns >= report.stages[1].p50_ns);
    assert!(report.stages[1].imbalance >= 1.0);

    let total_pct: f64 = report.stages.iter().map(|s| s.pct).sum();
    assert!((total_pct - 100.0).abs() < 1e-6);

    let table = report.format_table();
    assert!(table.contains("overflow_slices=1"));
    assert!(table.contains("flash_attn.prefill_fwd.qk_dot"));

    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let out_path = std::env::temp_dir().join(format!(
        "jepa_rs_weave_test_{}_{seq}.json",
        std::process::id()
    ));
    report.write_chrome_trace_json(&out_path, &raw).unwrap();
    let json_text = fs::read_to_string(&out_path).unwrap();
    let parsed = parse_json(&json_text).unwrap();
    assert_eq!(
        parsed.get("displayTimeUnit").and_then(|v| v.as_str()),
        Some("ns")
    );
    let trace_len = match parsed.get("traceEvents") {
        Some(jepa_rs::io::json::JsonValue::Array(a)) => a.len(),
        _ => panic!("expected traceEvents array"),
    };
    assert_eq!(trace_len, 5);
    assert!(parsed.get("jepaSummary").is_some());
    let _ = fs::remove_file(&out_path);
}
