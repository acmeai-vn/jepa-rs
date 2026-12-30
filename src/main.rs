use std::collections::BTreeMap;
use std::path::PathBuf;

use jepa_rs::backend::{CpuBackend, DeviceSpec, GradCheckpointMode};
use jepa_rs::config::load_config;
use jepa_rs::error::{AppError, Result};
#[cfg(feature = "cuda")]
use jepa_rs::train::cuda_trainer::{
    run_dual_cuda, run_mono_cuda, run_phase1_cuda, run_phase2_cuda,
};
use jepa_rs::train::dual::{DualArgs, run_dual};
use jepa_rs::train::mono::{MonoArgs, run_mono};
use jepa_rs::train::parity::{ParityArgs, ParityMode, run_parity};
use jepa_rs::train::phase1::{Phase1Args, run_phase1};
use jepa_rs::train::phase2::{Phase2Args, run_phase2};
use jepa_rs::train::self_test::run_self_test_with_weave;

const USAGE: &str = "\
Usage:
  jepa-rs self-test [--device cpu|cuda|cuda:<N>] [--weave-profile-out <path.json>]

  jepa-rs phase1 --config <yaml> --shards <dir> --ckpt-dir <dir> \\
      [--val-shards <dir>] [--device cpu|cuda|cuda:<N>] \\
      [--grad-checkpointing auto|on|off] [--val-batches 16] \\
      [--log-every 50] [--max-steps N] [--resume] \\
      [--weave-profile-out <path.json>] [--weave-profile-steps N]

  jepa-rs phase2 --config <yaml> --shards <dir> --phase1-ckpt <safetensors> \\
      --ckpt-dir <dir> [--qa-sst <jbin>] [--qa-align <jbin>] [--step-qa <jbin>] \\
      [--device cpu|cuda|cuda:<N>] [--grad-checkpointing auto|on|off] \\
      [--log-every 50] [--resume] [--warm-resume-weights <ckpt_dir>] \\
      [--rewarmup-steps N] [--max-steps N] [--phase2a-steps N] [--phase2b-steps N] \\
      [--weave-profile-out <path.json>] [--weave-profile-steps N]

  jepa-rs mono --config <yaml> --reasoner-ckpt <safetensors> --mono-probe <jbin> \\
      --ckpt-dir <dir> [--device cpu|cuda|cuda:<N>] [--log-every 50] [--resume] [--max-steps N] \\
      [--weave-profile-out <path.json>] [--weave-profile-steps N]

  jepa-rs dual --config <yaml> --shards <dir> --qa-train <jbin> --qa-val <jbin> \\
      --phase1-ckpt <safetensors> --reasoner-ckpt <safetensors> --ckpt-dir <dir> \\
      [--stage3a-steps N] [--stage3b-steps N] [--eval-every 100] \\
      [--label-smoothing 0.05] [--grad-checkpointing auto|on|off] \\
      [--device cpu|cuda|cuda:<N>] [--log-every 50] [--resume] \\
      [--weave-profile-out <path.json>] [--weave-profile-steps N]

  jepa-rs parity --config <yaml> [--ckpt <safetensors>] [--target-ckpt <safetensors>] \\
      [--mode phase1|phase2|mono|dual] [--device cuda|cuda:<N>|cpu] \\
      [--seed 20261229] [--cos-tol 1e-3] [--abs-tol 5e-2] [--json-out <path>]
";

struct ParsedFlags {
    values: BTreeMap<String, String>,
    bools: BTreeMap<String, bool>,
}

fn parse_flags(
    args: &[String],
    allowed_values: &[&str],
    allowed_bools: &[&str],
) -> Result<ParsedFlags> {
    let mut values = BTreeMap::new();
    let mut bools = BTreeMap::new();
    let mut i = 0usize;
    while i < args.len() {
        let token = &args[i];
        if !token.starts_with("--") {
            return Err(AppError::InvalidInput(format!(
                "unexpected positional argument '{token}'"
            )));
        }
        let (flag, inline_val) = match token.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (token.as_str(), None),
        };
        if allowed_bools.contains(&flag) {
            if inline_val.is_some() {
                return Err(AppError::InvalidInput(format!(
                    "flag '{flag}' does not take a value"
                )));
            }
            bools.insert(flag.to_string(), true);
            i += 1;
            continue;
        }
        if allowed_values.contains(&flag) {
            let val = match inline_val {
                Some(v) => {
                    i += 1;
                    v.to_string()
                }
                None => {
                    let next = args.get(i + 1).ok_or_else(|| {
                        AppError::InvalidInput(format!("missing value for flag '{flag}'"))
                    })?;
                    i += 2;
                    next.clone()
                }
            };
            values.insert(flag.to_string(), val);
            continue;
        }
        return Err(AppError::InvalidInput(format!("unknown flag '{flag}'")));
    }
    Ok(ParsedFlags { values, bools })
}

fn req_path(flags: &ParsedFlags, key: &str) -> Result<PathBuf> {
    flags
        .values
        .get(key)
        .map(PathBuf::from)
        .ok_or_else(|| AppError::InvalidInput(format!("missing required flag '{key}'")))
}

fn opt_usize(flags: &ParsedFlags, key: &str) -> Result<Option<usize>> {
    match flags.values.get(key) {
        Some(s) => s
            .parse::<usize>()
            .map(Some)
            .map_err(|_| AppError::InvalidInput(format!("invalid integer for '{key}': '{s}'"))),
        None => Ok(None),
    }
}

fn opt_f32(flags: &ParsedFlags, key: &str, default_val: f32) -> Result<f32> {
    match flags.values.get(key) {
        Some(s) => s
            .parse::<f32>()
            .map_err(|_| AppError::InvalidInput(format!("invalid float for '{key}': '{s}'"))),
        None => Ok(default_val),
    }
}

fn opt_f64(flags: &ParsedFlags, key: &str, default_val: f64) -> Result<f64> {
    match flags.values.get(key) {
        Some(s) => s
            .parse::<f64>()
            .map_err(|_| AppError::InvalidInput(format!("invalid float for '{key}': '{s}'"))),
        None => Ok(default_val),
    }
}

fn opt_u64(flags: &ParsedFlags, key: &str, default_val: u64) -> Result<u64> {
    match flags.values.get(key) {
        Some(s) => s
            .parse::<u64>()
            .map_err(|_| AppError::InvalidInput(format!("invalid u64 for '{key}': '{s}'"))),
        None => Ok(default_val),
    }
}

fn parse_device(flags: &ParsedFlags) -> Result<(String, bool)> {
    let dev = flags
        .values
        .get("--device")
        .map(String::as_str)
        .unwrap_or("cpu");
    let is_cuda = matches!(DeviceSpec::parse(dev)?, DeviceSpec::Cuda(_));
    Ok((dev.to_string(), is_cuda))
}

fn parse_grad_checkpointing(flags: &ParsedFlags) -> Result<String> {
    let mode = flags
        .values
        .get("--grad-checkpointing")
        .map(String::as_str)
        .unwrap_or("auto");
    let _ = GradCheckpointMode::parse(mode)?;
    Ok(mode.to_string())
}

fn parse_weave_profile_flags(
    flags: &ParsedFlags,
    is_cuda: bool,
) -> Result<(Option<PathBuf>, usize)> {
    let out = flags.values.get("--weave-profile-out").map(PathBuf::from);
    let steps = opt_usize(flags, "--weave-profile-steps")?.unwrap_or(1);
    if steps == 0 {
        return Err(AppError::InvalidInput(
            "--weave-profile-steps must be >= 1".to_string(),
        ));
    }
    if out.is_some() {
        if !is_cuda {
            return Err(AppError::InvalidInput(
                "--weave-profile-out requires --device cuda".to_string(),
            ));
        }
        if !cfg!(feature = "weave-profile") {
            return Err(AppError::InvalidInput(
                "--weave-profile-out requires building with --features cuda,weave-profile"
                    .to_string(),
            ));
        }
    }
    Ok((out, steps))
}

fn run_cli(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first() else {
        eprint!("{USAGE}");
        return Err(AppError::InvalidInput("missing subcommand".to_string()));
    };
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        print!("{USAGE}");
        return Ok(());
    }
    let rest = &args[1..];
    if matches!(
        cmd.as_str(),
        "phase1" | "phase2" | "mono" | "dual" | "self-test" | "parity"
    ) && rest.iter().any(|a| a == "--help" || a == "-h")
    {
        print!("{USAGE}");
        return Ok(());
    }
    match cmd.as_str() {
        "phase1" => {
            let flags = parse_flags(
                rest,
                &[
                    "--config",
                    "--shards",
                    "--val-shards",
                    "--ckpt-dir",
                    "--device",
                    "--grad-checkpointing",
                    "--val-batches",
                    "--log-every",
                    "--max-steps",
                    "--weave-profile-out",
                    "--weave-profile-steps",
                ],
                &["--resume"],
            )?;
            let cfg_path = req_path(&flags, "--config")?;
            let cfg = load_config(&cfg_path)?;
            let (device, is_cuda) = parse_device(&flags)?;
            let (weave_profile_out, weave_profile_steps) =
                parse_weave_profile_flags(&flags, is_cuda)?;
            let p1_args = Phase1Args {
                shards_dir: req_path(&flags, "--shards")?,
                val_shards_dir: flags.values.get("--val-shards").map(PathBuf::from),
                ckpt_dir: req_path(&flags, "--ckpt-dir")?,
                device,
                grad_checkpointing: parse_grad_checkpointing(&flags)?,
                val_batches: opt_usize(&flags, "--val-batches")?.unwrap_or(16),
                log_every: opt_usize(&flags, "--log-every")?.unwrap_or(50),
                max_steps: opt_usize(&flags, "--max-steps")?,
                resume: *flags.bools.get("--resume").unwrap_or(&false),
                weave_profile_out,
                weave_profile_steps,
            };
            let out = if is_cuda {
                #[cfg(feature = "cuda")]
                {
                    run_phase1_cuda(&cfg, &p1_args)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(AppError::Cuda(
                        "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                    ));
                }
            } else {
                run_phase1(&cfg, &p1_args, &CpuBackend)?
            };
            println!("saved {}", out.display());
            Ok(())
        }
        "phase2" => {
            let flags = parse_flags(
                rest,
                &[
                    "--config",
                    "--shards",
                    "--qa-sst",
                    "--qa-align",
                    "--step-qa",
                    "--phase1-ckpt",
                    "--ckpt-dir",
                    "--device",
                    "--grad-checkpointing",
                    "--log-every",
                    "--warm-resume-weights",
                    "--rewarmup-steps",
                    "--max-steps",
                    "--phase2a-steps",
                    "--phase2b-steps",
                    "--weave-profile-out",
                    "--weave-profile-steps",
                ],
                &["--resume"],
            )?;
            let cfg_path = req_path(&flags, "--config")?;
            let cfg = load_config(&cfg_path)?;
            let (device, is_cuda) = parse_device(&flags)?;
            let (weave_profile_out, weave_profile_steps) =
                parse_weave_profile_flags(&flags, is_cuda)?;
            let warm_resume_weights = flags.values.get("--warm-resume-weights").map(PathBuf::from);
            let default_rewarmup = if warm_resume_weights.is_some() { 50 } else { 0 };
            let rewarmup_steps = opt_usize(&flags, "--rewarmup-steps")?.unwrap_or(default_rewarmup);
            let p2_args = Phase2Args {
                shards_dir: req_path(&flags, "--shards")?,
                qa_sst_path: flags.values.get("--qa-sst").map(PathBuf::from),
                qa_align_path: flags.values.get("--qa-align").map(PathBuf::from),
                step_qa_path: flags.values.get("--step-qa").map(PathBuf::from),
                phase1_ckpt: req_path(&flags, "--phase1-ckpt")?,
                ckpt_dir: req_path(&flags, "--ckpt-dir")?,
                device,
                grad_checkpointing: parse_grad_checkpointing(&flags)?,
                log_every: opt_usize(&flags, "--log-every")?.unwrap_or(50),
                resume: *flags.bools.get("--resume").unwrap_or(&false),
                warm_resume_weights,
                rewarmup_steps,
                max_steps: opt_usize(&flags, "--max-steps")?,
                phase2a_steps: opt_usize(&flags, "--phase2a-steps")?,
                phase2b_steps: opt_usize(&flags, "--phase2b-steps")?,
                weave_profile_out,
                weave_profile_steps,
            };
            let out = if is_cuda {
                #[cfg(feature = "cuda")]
                {
                    run_phase2_cuda(&cfg, &p2_args)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(AppError::Cuda(
                        "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                    ));
                }
            } else {
                run_phase2(&cfg, &p2_args, &CpuBackend)?
            };
            println!("saved {}", out.display());
            Ok(())
        }
        "mono" => {
            let flags = parse_flags(
                rest,
                &[
                    "--config",
                    "--reasoner-ckpt",
                    "--mono-probe",
                    "--ckpt-dir",
                    "--device",
                    "--log-every",
                    "--max-steps",
                    "--weave-profile-out",
                    "--weave-profile-steps",
                ],
                &["--resume"],
            )?;
            let cfg_path = req_path(&flags, "--config")?;
            let cfg = load_config(&cfg_path)?;
            let (device, is_cuda) = parse_device(&flags)?;
            let (weave_profile_out, weave_profile_steps) =
                parse_weave_profile_flags(&flags, is_cuda)?;
            let m_args = MonoArgs {
                reasoner_ckpt: req_path(&flags, "--reasoner-ckpt")?,
                mono_probe_path: req_path(&flags, "--mono-probe")?,
                ckpt_dir: req_path(&flags, "--ckpt-dir")?,
                device,
                log_every: opt_usize(&flags, "--log-every")?.unwrap_or(50),
                resume: *flags.bools.get("--resume").unwrap_or(&false),
                max_steps: opt_usize(&flags, "--max-steps")?,
                weave_profile_out,
                weave_profile_steps,
            };
            let out = if is_cuda {
                #[cfg(feature = "cuda")]
                {
                    run_mono_cuda(&cfg, &m_args)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(AppError::Cuda(
                        "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                    ));
                }
            } else {
                run_mono(&cfg, &m_args, &CpuBackend)?
            };
            println!("saved {}", out.display());
            Ok(())
        }
        "dual" => {
            let flags = parse_flags(
                rest,
                &[
                    "--config",
                    "--shards",
                    "--qa-train",
                    "--qa-val",
                    "--phase1-ckpt",
                    "--reasoner-ckpt",
                    "--ckpt-dir",
                    "--stage3a-steps",
                    "--stage3b-steps",
                    "--eval-every",
                    "--label-smoothing",
                    "--grad-checkpointing",
                    "--device",
                    "--log-every",
                    "--weave-profile-out",
                    "--weave-profile-steps",
                ],
                &["--resume"],
            )?;
            let cfg_path = req_path(&flags, "--config")?;
            let cfg = load_config(&cfg_path)?;
            let (device, is_cuda) = parse_device(&flags)?;
            let (weave_profile_out, weave_profile_steps) =
                parse_weave_profile_flags(&flags, is_cuda)?;
            let d_args = DualArgs {
                shards_dir: req_path(&flags, "--shards")?,
                qa_train_path: req_path(&flags, "--qa-train")?,
                qa_val_path: req_path(&flags, "--qa-val")?,
                phase1_ckpt: req_path(&flags, "--phase1-ckpt")?,
                reasoner_ckpt: req_path(&flags, "--reasoner-ckpt")?,
                ckpt_dir: req_path(&flags, "--ckpt-dir")?,
                stage3a_steps: opt_usize(&flags, "--stage3a-steps")?,
                stage3b_steps: opt_usize(&flags, "--stage3b-steps")?,
                eval_every: opt_usize(&flags, "--eval-every")?.unwrap_or(100),
                label_smoothing: opt_f32(&flags, "--label-smoothing", 0.05)?,
                grad_checkpointing: parse_grad_checkpointing(&flags)?,
                device,
                log_every: opt_usize(&flags, "--log-every")?.unwrap_or(50),
                resume: *flags.bools.get("--resume").unwrap_or(&false),
                weave_profile_out,
                weave_profile_steps,
            };
            let out = if is_cuda {
                #[cfg(feature = "cuda")]
                {
                    run_dual_cuda(&cfg, &d_args)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(AppError::Cuda(
                        "cuda backend is not compiled in; rebuild with --features cuda".to_string(),
                    ));
                }
            } else {
                run_dual(&cfg, &d_args, &CpuBackend)?
            };
            println!("saved {}", out.display());
            Ok(())
        }
        "self-test" => {
            let flags = parse_flags(rest, &["--device", "--weave-profile-out"], &[])?;
            let (device, is_cuda) = parse_device(&flags)?;
            let (weave_out, _) = parse_weave_profile_flags(&flags, is_cuda)?;
            run_self_test_with_weave(&device, weave_out.as_deref())
        }
        "parity" => {
            let flags = parse_flags(
                rest,
                &[
                    "--config",
                    "--ckpt",
                    "--target-ckpt",
                    "--mode",
                    "--device",
                    "--seed",
                    "--cos-tol",
                    "--abs-tol",
                    "--json-out",
                ],
                &[],
            )?;
            let cfg_path = req_path(&flags, "--config")?;
            let cfg = load_config(&cfg_path)?;
            let mode = match flags.values.get("--mode") {
                Some(raw) => ParityMode::parse(raw)?,
                None => ParityMode::Phase2,
            };
            let device = flags
                .values
                .get("--device")
                .map(String::as_str)
                .unwrap_or("cuda")
                .to_string();
            let p_args = ParityArgs {
                mode,
                device,
                ckpt_path: flags.values.get("--ckpt").map(PathBuf::from),
                target_ckpt_path: flags.values.get("--target-ckpt").map(PathBuf::from),
                seed: opt_u64(&flags, "--seed", 20261229)?,
                cos_tol: opt_f64(&flags, "--cos-tol", 1e-3)?,
                abs_tol: opt_f32(&flags, "--abs-tol", 5e-2)?,
                json_out: flags.values.get("--json-out").map(PathBuf::from),
            };
            let report = run_parity(&cfg, &p_args)?;
            print!("{}", report.format_table());
            if !report.passed {
                return Err(AppError::Format(format!(
                    "parity check failed for mode={} ({} vs {})",
                    report.mode, report.ref_backend, report.cand_backend
                )));
            }
            Ok(())
        }
        other => Err(AppError::InvalidInput(format!(
            "unknown subcommand '{other}' (expected self-test, phase1, phase2, mono, dual, or parity)"
        ))),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(err) = run_cli(&args) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
