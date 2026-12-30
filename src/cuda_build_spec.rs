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

/// Minimum supported SM version (Turing `sm_75` using FP16 Tensor Cores + FP32 accumulate).
pub const MIN_SUPPORTED_SM: u32 = 75;

/// Minimum SM version with native BF16 Tensor Cores (Ampere `sm_80`).
pub const MIN_BF16_SM: u32 = 80;

/// Default target SM architectures intersected with `nvcc --list-gpu-code`.
pub const CANDIDATE_DEFAULT_SMS: [u32; 7] = [75, 80, 86, 89, 90, 100, 120];

/// Fallback SM architectures used when `nvcc --list-gpu-code` is unavailable.
pub const FALLBACK_DEFAULT_SMS: [u32; 5] = [75, 80, 86, 89, 90];

/// Dual-precision `nvcc` compilation plan separating Turing FP16 (`sm_75..79`)
/// from Ampere+ BF16 (`sm_80+`) fatbins built from the same `.cu` sources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaBuildPlan {
    pub bf16_flags: Vec<String>,
    pub fp16_flags: Vec<String>,
}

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

/// Resolves dual-precision `nvcc` flags from `JEPA_CUDA_ARCHS`, optional toolkit SM support,
/// and optional detected `native_sm` (used when `JEPA_CUDA_ARCHS=native`).
///
/// SMs in `75..80` (Turing, e.g. Tesla T4 `sm_75`) compile with `-DJEPA_USE_FP16=1` into
/// `*_fp16.fatbin`; SMs `>= 80` compile with native BF16 into `*.fatbin`.
pub fn resolve_cuda_build_plan(
    archs_env: Option<&str>,
    supported_sms: Option<&[u32]>,
    native_sm: Option<u32>,
) -> std::result::Result<CudaBuildPlan, String> {
    if let Some(raw) = archs_env {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(
                "JEPA_CUDA_ARCHS cannot be empty; expected \"native\" or comma-separated SM versions >= 75"
                    .to_string(),
            );
        }
        if trimmed.eq_ignore_ascii_case("native") {
            let native_flag = vec!["-arch=native".to_string()];
            return Ok(match native_sm {
                Some(sm) if (MIN_SUPPORTED_SM..MIN_BF16_SM).contains(&sm) => CudaBuildPlan {
                    bf16_flags: Vec::new(),
                    fp16_flags: native_flag,
                },
                Some(sm) if sm < MIN_SUPPORTED_SM => {
                    return Err(format!(
                        "detected native CUDA architecture sm_{sm} is unsupported (minimum is sm_75 / Turing)"
                    ));
                }
                _ => CudaBuildPlan {
                    bf16_flags: native_flag,
                    fp16_flags: Vec::new(),
                },
            });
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
            if sm < MIN_SUPPORTED_SM {
                return Err(format!(
                    "CUDA architecture sm_{sm} is unsupported (minimum is sm_75 / Turing)"
                ));
            }
            sms.push(sm);
        }
        sms.sort_unstable();
        sms.dedup();
        return Ok(partition_sms_into_plan(&sms));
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
                    "nvcc reports no supported sm_75+ architectures from candidate set [75, 80, 86, 89, 90, 100, 120]"
                        .to_string(),
                );
            }
            filtered
        }
        _ => FALLBACK_DEFAULT_SMS.to_vec(),
    };

    Ok(partition_sms_into_plan(&sms))
}

fn partition_sms_into_plan(sms: &[u32]) -> CudaBuildPlan {
    let fp16_sms: Vec<u32> = sms
        .iter()
        .copied()
        .filter(|&sm| (MIN_SUPPORTED_SM..MIN_BF16_SM).contains(&sm))
        .collect();
    let bf16_sms: Vec<u32> = sms
        .iter()
        .copied()
        .filter(|&sm| sm >= MIN_BF16_SM)
        .collect();
    CudaBuildPlan {
        fp16_flags: if fp16_sms.is_empty() {
            Vec::new()
        } else {
            format_gencode_flags(&fp16_sms)
        },
        bf16_flags: if bf16_sms.is_empty() {
            Vec::new()
        } else {
            format_gencode_flags(&bf16_sms)
        },
    }
}

/// Resolves combined `nvcc` architecture flags (convenience wrapper over [`resolve_cuda_build_plan`]).
#[allow(dead_code)]
pub fn resolve_cuda_arch_flags(
    archs_env: Option<&str>,
    supported_sms: Option<&[u32]>,
) -> std::result::Result<Vec<String>, String> {
    let plan = resolve_cuda_build_plan(archs_env, supported_sms, None)?;
    if !plan.bf16_flags.is_empty() {
        Ok(plan.bf16_flags)
    } else {
        Ok(plan.fp16_flags)
    }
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
    fn test_default_fallback_and_blackwell_and_pre_turing_rejection() {
        let expected_bf16 = vec![
            "-gencode",
            "arch=compute_80,code=sm_80",
            "-gencode",
            "arch=compute_86,code=sm_86",
            "-gencode",
            "arch=compute_89,code=sm_89",
            "-gencode",
            "arch=compute_90,code=[sm_90,compute_90]",
        ];
        assert_eq!(resolve_cuda_arch_flags(None, None).unwrap(), expected_bf16);
        assert_eq!(
            resolve_cuda_arch_flags(None, Some(&[])).unwrap(),
            expected_bf16
        );

        let fallback_plan = resolve_cuda_build_plan(None, None, None).unwrap();
        assert_eq!(
            fallback_plan.fp16_flags,
            vec!["-gencode", "arch=compute_75,code=[sm_75,compute_75]"]
        );

        let t4_only = resolve_cuda_build_plan(Some("75"), None, None).unwrap();
        assert!(t4_only.bf16_flags.is_empty());
        assert_eq!(
            t4_only.fp16_flags,
            vec!["-gencode", "arch=compute_75,code=[sm_75,compute_75]"]
        );

        let native_t4 = resolve_cuda_build_plan(Some("native"), None, Some(75)).unwrap();
        assert!(native_t4.bf16_flags.is_empty());
        assert_eq!(native_t4.fp16_flags, vec!["-arch=native"]);

        let native_a100 = resolve_cuda_build_plan(Some("native"), None, Some(80)).unwrap();
        assert_eq!(native_a100.bf16_flags, vec!["-arch=native"]);
        assert!(native_a100.fp16_flags.is_empty());

        let blackwell =
            resolve_cuda_build_plan(None, Some(&[75, 80, 86, 89, 90, 100, 120]), None).unwrap();
        assert_eq!(
            blackwell.fp16_flags,
            vec!["-gencode", "arch=compute_75,code=[sm_75,compute_75]"]
        );
        assert_eq!(
            blackwell.bf16_flags,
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

        assert!(resolve_cuda_build_plan(None, Some(&[70]), None).is_err());
        assert!(resolve_cuda_build_plan(Some("70"), None, None).is_err());
    }
}
