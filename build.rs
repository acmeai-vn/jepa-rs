use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "src/cuda_build_spec.rs"]
mod cuda_build_spec;

fn main() {
    println!("cargo::rerun-if-env-changed=CARGO_FEATURE_CUDA");
    println!("cargo::rerun-if-env-changed=CARGO_FEATURE_WEAVE_PROFILE");
    println!("cargo::rerun-if-env-changed=JEPA_CUDA_CHECK_ONLY");
    println!("cargo::rerun-if-env-changed=JEPA_CUDA_ARCHS");
    println!("cargo::rerun-if-env-changed=NVCC");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-env-changed=CUDA_HOME");

    // Default CPU build: zero nvcc invocations and zero CUDA link flags.
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let cuda_dir = manifest_dir.join("cuda");

    println!("cargo::rerun-if-changed={}", cuda_dir.display());
    let common_hdr = cuda_dir.join("common.cuh");
    if common_hdr.exists() {
        println!("cargo::rerun-if-changed={}", common_hdr.display());
    }
    let weave_hdr = cuda_dir.join("weave_prof.cuh");
    if weave_hdr.exists() {
        println!("cargo::rerun-if-changed={}", weave_hdr.display());
    }

    let check_only = env::var("JEPA_CUDA_CHECK_ONLY").as_deref() == Ok("1");
    if check_only {
        for stem in cuda_build_spec::EXPECTED_KERNEL_STEMS {
            for suffix in ["", "_fp16"] {
                let fatbin = out_dir.join(format!("{stem}{suffix}.fatbin"));
                if !fatbin.exists() {
                    fs::write(&fatbin, []).unwrap_or_else(|err| {
                        panic!(
                            "failed to write placeholder fatbin '{}': {err}",
                            fatbin.display()
                        )
                    });
                }
            }
        }
        // Intentionally omit `cargo::rustc-link-*` so `cargo check --features cuda`
        // can typecheck CUDA FFI and runtime wrappers without a local CUDA toolkit.
        return;
    }

    let nvcc = discover_nvcc();
    let archs_env = env::var("JEPA_CUDA_ARCHS").ok();
    let supported_sms = if archs_env.is_none() {
        query_supported_sms(&nvcc)
    } else {
        None
    };
    let native_sm = if archs_env
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("native"))
    {
        query_native_sm()
    } else {
        None
    };
    let plan = cuda_build_spec::resolve_cuda_build_plan(
        archs_env.as_deref(),
        supported_sms.as_deref(),
        native_sm,
    )
    .unwrap_or_else(|err| panic!("invalid CUDA architecture configuration: {err}"));

    let mut cu_files = collect_cu_files(&cuda_dir);
    cu_files.sort();

    for stem in cuda_build_spec::EXPECTED_KERNEL_STEMS {
        let expected_cu = cuda_dir.join(format!("{stem}.cu"));
        if !expected_cu.exists() {
            panic!(
                "missing required CUDA kernel source '{}' (set JEPA_CUDA_CHECK_ONLY=1 to typecheck Rust bindings without compiling kernels)",
                expected_cu.display()
            );
        }
        if !cu_files.contains(&expected_cu) {
            cu_files.push(expected_cu);
        }
    }

    let weave_profile = env::var_os("CARGO_FEATURE_WEAVE_PROFILE").is_some();
    let bf16_extra: Vec<&str> = if weave_profile {
        vec!["-DJEPA_WEAVE_PROFILE=1"]
    } else {
        Vec::new()
    };
    let fp16_extra: Vec<&str> = if weave_profile {
        vec!["-DJEPA_USE_FP16=1", "-DJEPA_WEAVE_PROFILE=1"]
    } else {
        vec!["-DJEPA_USE_FP16=1"]
    };

    for cu_path in cu_files {
        println!("cargo::rerun-if-changed={}", cu_path.display());
        let stem = cu_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_else(|| panic!("invalid UTF-8 kernel filename '{}'", cu_path.display()));
        let bf16_fatbin = out_dir.join(format!("{stem}.fatbin"));
        if !plan.bf16_flags.is_empty() {
            compile_cu_to_fatbin(
                &nvcc,
                &cuda_dir,
                &cu_path,
                &bf16_fatbin,
                &plan.bf16_flags,
                &bf16_extra,
            );
        } else {
            fs::write(&bf16_fatbin, []).unwrap_or_else(|err| {
                panic!(
                    "failed to write empty BF16 fatbin '{}': {err}",
                    bf16_fatbin.display()
                )
            });
        }

        let fp16_fatbin = out_dir.join(format!("{stem}_fp16.fatbin"));
        if !plan.fp16_flags.is_empty() {
            compile_cu_to_fatbin(
                &nvcc,
                &cuda_dir,
                &cu_path,
                &fp16_fatbin,
                &plan.fp16_flags,
                &fp16_extra,
            );
        } else {
            fs::write(&fp16_fatbin, []).unwrap_or_else(|err| {
                panic!(
                    "failed to write empty FP16 fatbin '{}': {err}",
                    fp16_fatbin.display()
                )
            });
        }
    }

    emit_cuda_link_flags();
}

fn compile_cu_to_fatbin(
    nvcc: &str,
    cuda_dir: &Path,
    cu_path: &Path,
    fatbin_path: &Path,
    arch_flags: &[String],
    extra_flags: &[&str],
) {
    let output = Command::new(nvcc)
        .args(arch_flags)
        .args(extra_flags)
        .args(["-O3", "--use_fast_math", "-fatbin", "-I"])
        .arg(cuda_dir)
        .arg(cu_path)
        .arg("-o")
        .arg(fatbin_path)
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "failed to invoke '{nvcc}' for '{}': {err}",
                cu_path.display()
            )
        });

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let hint = if arch_flags.iter().any(|f| f == "-arch=native") {
            "\nhint: `-arch=native` failed; try setting a numeric architecture (e.g. JEPA_CUDA_ARCHS=75 or JEPA_CUDA_ARCHS=86) or unsetting JEPA_CUDA_ARCHS to auto-detect supported sm_75+ targets."
        } else {
            ""
        };
        panic!(
            "nvcc failed for '{}' -> '{}' (exit {:?})\nstdout:\n{stdout}\nstderr:\n{stderr}{hint}",
            cu_path.display(),
            fatbin_path.display(),
            output.status.code()
        );
    }
}

fn query_native_sm() -> Option<u32> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().next()?.trim();
    let mut parts = line.split('.');
    let major: u32 = parts.next()?.trim().parse().ok()?;
    let minor: u32 = parts.next()?.trim().parse().ok()?;
    Some(major * 10 + minor)
}

fn discover_nvcc() -> String {
    if let Some(nvcc) = env::var_os("NVCC").filter(|v| !v.is_empty()) {
        return nvcc.to_string_lossy().into_owned();
    }
    let exe_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
            let candidate = PathBuf::from(root).join("bin").join(exe_name);
            if candidate.is_file() {
                return candidate.to_string_lossy().into_owned();
            }
        }
    }
    "nvcc".to_string()
}

fn query_supported_sms(nvcc: &str) -> Option<Vec<u32>> {
    let output = Command::new(nvcc).arg("--list-gpu-code").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let sms = cuda_build_spec::parse_nvcc_list_gpu_code(&stdout);
    if sms.is_empty() { None } else { Some(sms) }
}

fn collect_cu_files(cuda_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(cuda_dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("cu") {
            files.push(path);
        }
    }
    files
}

fn emit_cuda_link_flags() {
    let mut roots: Vec<PathBuf> = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(p) = env::var_os(var).filter(|v| !v.is_empty()) {
            let root = PathBuf::from(p);
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
    }

    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let mut emitted: Vec<PathBuf> = Vec::new();
    let mut emit_if_dir = |path: PathBuf| {
        if path.is_dir() && !emitted.contains(&path) {
            println!("cargo::rustc-link-search=native={}", path.display());
            emitted.push(path);
        }
    };

    if is_windows {
        for root in &roots {
            emit_if_dir(root.join("lib").join("x64"));
        }
    } else {
        let default_root = PathBuf::from("/usr/local/cuda");
        if !roots.contains(&default_root) {
            roots.push(default_root);
        }
        // Link-time search order:
        // 1. `<cuda_root>/lib64`
        // 2. `/usr/lib64-nvidia` (container driver library dir)
        // 3. `<cuda_root>/lib64/stubs` (link-time `-L` ONLY so `-lcuda` resolves without rpath)
        for root in &roots {
            emit_if_dir(root.join("lib64"));
        }
        emit_if_dir(PathBuf::from("/usr/lib64-nvidia"));
        for root in &roots {
            emit_if_dir(root.join("lib64").join("stubs"));
        }
    }

    println!("cargo::rustc-link-lib=cuda");
    println!("cargo::rustc-link-lib=cublasLt");
}
