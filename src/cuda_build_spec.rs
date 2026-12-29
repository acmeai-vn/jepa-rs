//! Pure-`std` multi-architecture CUDA build specification shared by `build.rs` and the library crate.

/// Required kernel `.cu` stems compiled into `$OUT_DIR/<stem>.fatbin`.
pub const EXPECTED_KERNEL_STEMS: [&str; 6] = [
    "norm_rope",
    "swiglu",
    "flash_attn",
    "cross_attn",
    "losses",
    "optim_ema",
];

/// Default target SM architectures intersected with `nvcc --list-gpu-code`.
pub const CANDIDATE_DEFAULT_SMS: [u32; 6] = [80, 86, 89, 90, 100, 120];

/// Fallback SM architectures used when `nvcc --list-gpu-code` is unavailable.
pub const FALLBACK_DEFAULT_SMS: [u32; 4] = [80, 86, 89, 90];

/// Parses `nvcc --list-gpu-code` output into sorted, deduplicated base SM versions.
///
/// Architecture-specific suffixes such as `sm_90a` or `sm_100a` and virtual `compute_*`
/// targets are ignored so standard forward-compatible SASS/PTX flags are emitted.
pub fn parse_nvcc_list_gpu_code(stdout: &str) -> Vec<u32> {
    let mut sms = Vec::new();
    for line in stdout.lines() {
        let Some(rest) = line.trim().strip_prefix("sm_") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(sm) = rest.parse::<u32>() {
            sms.push(sm);
        }
    }
    sms.sort_unstable();
    sms.dedup();
    sms
}

/// Resolves `nvcc` architecture flags from `JEPA_CUDA_ARCHS` and optional toolkit SM support.
///
/// When `archs_env` is `None`, intersects [`CANDIDATE_DEFAULT_SMS`] with `supported_sms`,
/// falling back to [`FALLBACK_DEFAULT_SMS`] only if `supported_sms` is `None` or empty.
/// Returns `Err` if `supported_sms` is non-empty with no `sm_80+` targets, or if
/// `archs_env` contains empty, malformed, or pre-Ampere (`< 80`) entries.
pub fn resolve_cuda_arch_flags(
    archs_env: Option<&str>,
    supported_sms: Option<&[u32]>,
) -> std::result::Result<Vec<String>, String> {
    if let Some(raw) = archs_env {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(
                "JEPA_CUDA_ARCHS cannot be empty; expected \"native\" or comma-separated SM versions >= 80"
                    .to_string(),
            );
        }
        if trimmed.eq_ignore_ascii_case("native") {
            return Ok(vec!["-arch=native".to_string()]);
        }

        let mut sms = Vec::new();
        for part in trimmed.split(',') {
            let token = part.trim();
            if token.is_empty() {
                return Err(format!(
                    "empty architecture entry in JEPA_CUDA_ARCHS={raw:?}"
                ));
            }
            let digits = token
                .strip_prefix("sm_")
                .or_else(|| token.strip_prefix("SM_"))
                .unwrap_or(token);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "invalid CUDA architecture {token:?} in JEPA_CUDA_ARCHS={raw:?}"
                ));
            }
            let sm = digits.parse::<u32>().map_err(|err| {
                format!("invalid CUDA architecture {token:?} in JEPA_CUDA_ARCHS={raw:?}: {err}")
            })?;
            if sm < 80 {
                return Err(format!(
                    "CUDA architecture sm_{sm} is unsupported (minimum is sm_80 / Ampere)"
                ));
            }
            sms.push(sm);
        }
        sms.sort_unstable();
        sms.dedup();
        return Ok(format_gencode_flags(&sms));
    }

    let sms: Vec<u32> = match supported_sms {
        Some(supported) if !supported.is_empty() => {
            let filtered: Vec<u32> = CANDIDATE_DEFAULT_SMS
                .iter()
                .copied()
                .filter(|sm| supported.contains(sm))
                .collect();
            if filtered.is_empty() {
                return Err(
                    "nvcc reports no supported sm_80+ architectures from candidate set [80, 86, 89, 90, 100, 120]"
                        .to_string(),
                );
            }
            filtered
        }
        _ => FALLBACK_DEFAULT_SMS.to_vec(),
    };

    Ok(format_gencode_flags(&sms))
}

fn format_gencode_flags(sms: &[u32]) -> Vec<String> {
    let mut flags = Vec::with_capacity(sms.len() * 2);
    let last_idx = sms.len().saturating_sub(1);
    for (idx, &sm) in sms.iter().enumerate() {
        flags.push("-gencode".to_string());
        if idx == last_idx {
            // Embed PTX for the highest target SM so newer GPUs can JIT-compile forward.
            flags.push(format!("arch=compute_{sm},code=[sm_{sm},compute_{sm}]"));
        } else {
            flags.push(format!("arch=compute_{sm},code=sm_{sm}"));
        }
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_fallback_and_blackwell_and_pre_ampere_rejection() {
        let expected_fallback = vec![
            "-gencode",
            "arch=compute_80,code=sm_80",
            "-gencode",
            "arch=compute_86,code=sm_86",
            "-gencode",
            "arch=compute_89,code=sm_89",
            "-gencode",
            "arch=compute_90,code=[sm_90,compute_90]",
        ];
        assert_eq!(
            resolve_cuda_arch_flags(None, None).unwrap(),
            expected_fallback
        );
        assert_eq!(
            resolve_cuda_arch_flags(None, Some(&[])).unwrap(),
            expected_fallback
        );

        let blackwell = resolve_cuda_arch_flags(None, Some(&[80, 86, 89, 90, 100, 120])).unwrap();
        assert_eq!(
            blackwell,
            vec![
                "-gencode",
                "arch=compute_80,code=sm_80",
                "-gencode",
                "arch=compute_86,code=sm_86",
                "-gencode",
                "arch=compute_89,code=sm_89",
                "-gencode",
                "arch=compute_90,code=sm_90",
                "-gencode",
                "arch=compute_100,code=sm_100",
                "-gencode",
                "arch=compute_120,code=[sm_120,compute_120]",
            ]
        );

        assert!(resolve_cuda_arch_flags(None, Some(&[75])).is_err());
    }
}
