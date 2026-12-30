use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::{AppError, Result};

pub const SPECIAL_TOKENS: [&str; 8] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think|>",
    "<|latent_start|>",
    "<|latent_end|>",
];

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub mono_layers: usize,
    pub dual_enc_layers: usize,
    pub dual_dec_layers: usize,
    pub latent_steps: usize,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub tie_embeddings: bool,
    pub step_max_k: usize,
    pub domain_classes: usize,
    pub constraint_classes: usize,
    pub action_classes: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32768,
            ctx_len: 1024,
            d_model: 640,
            n_heads: 10,
            d_ff: 1792,
            n_layers: 12,
            mono_layers: 3,
            dual_enc_layers: 3,
            dual_dec_layers: 3,
            latent_steps: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-6,
            tie_embeddings: true,
            step_max_k: 0,
            domain_classes: 0,
            constraint_classes: 0,
            action_classes: 0,
        }
    }
}

impl ModelConfig {
    pub fn has_step_jepa(&self) -> bool {
        self.step_max_k > 0
    }

    pub fn has_inv_dynamics(&self) -> bool {
        self.domain_classes > 0 || self.constraint_classes > 0 || self.action_classes > 0
    }

    pub fn validate(&self) -> Result<()> {
        let positive_ints = [
            ("vocab_size", self.vocab_size),
            ("ctx_len", self.ctx_len),
            ("d_model", self.d_model),
            ("n_heads", self.n_heads),
            ("d_ff", self.d_ff),
            ("n_layers", self.n_layers),
            ("mono_layers", self.mono_layers),
            ("dual_enc_layers", self.dual_enc_layers),
            ("dual_dec_layers", self.dual_dec_layers),
            ("latent_steps", self.latent_steps),
        ];
        for (name, val) in positive_ints {
            if val == 0 {
                return Err(AppError::Config(format!(
                    "model.{name} must be a positive integer, got {val}"
                )));
            }
        }
        if self.vocab_size > 65535 {
            return Err(AppError::Config(format!(
                "model.vocab_size must be <= 65535 to fit uint16 shards, got {}",
                self.vocab_size
            )));
        }
        if self.vocab_size < SPECIAL_TOKENS.len() {
            return Err(AppError::Config(format!(
                "model.vocab_size must be >= {} (SPECIAL_TOKENS count), got {}",
                SPECIAL_TOKENS.len(),
                self.vocab_size
            )));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(AppError::Config(format!(
                "model.d_model ({}) must be divisible by model.n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        let head_dim = self.d_model / self.n_heads;
        if head_dim % 2 != 0 {
            return Err(AppError::Config(format!(
                "head_dim (d_model / n_heads = {head_dim}) must be even for RoPE"
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(AppError::Config(format!(
                "model.rope_theta must be finite and > 0, got {}",
                self.rope_theta
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(AppError::Config(format!(
                "model.norm_eps must be finite and > 0, got {}",
                self.norm_eps
            )));
        }
        if self.step_max_k > 64 {
            return Err(AppError::Config(format!(
                "model.step_max_k must be in 0..=64, got {}",
                self.step_max_k
            )));
        }
        for (name, count) in [
            ("domain_classes", self.domain_classes),
            ("constraint_classes", self.constraint_classes),
            ("action_classes", self.action_classes),
        ] {
            if count != 0 && !(2..=1024).contains(&count) {
                return Err(AppError::Config(format!(
                    "model.{name} must be 0 or in 2..=1024, got {count}"
                )));
            }
        }
        if self.has_inv_dynamics() && !self.has_step_jepa() {
            return Err(AppError::Config(
                "model.step_max_k must be > 0 when any inverse-dynamics head (*_classes) is enabled"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptimizerKind {
    #[default]
    AdamW,
    AsmMuon,
    AfMuon,
}

impl OptimizerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            OptimizerKind::AdamW => "adamw",
            OptimizerKind::AsmMuon => "asm_muon",
            OptimizerKind::AfMuon => "af_muon",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "adamw" => Ok(OptimizerKind::AdamW),
            "asm_muon" => Ok(OptimizerKind::AsmMuon),
            "af_muon" => Ok(OptimizerKind::AfMuon),
            other => Err(AppError::Config(format!(
                "train.optimizer must be 'adamw', 'asm_muon', or 'af_muon', got '{other}'"
            ))),
        }
    }

    pub fn id(self) -> i64 {
        match self {
            OptimizerKind::AdamW => 0,
            OptimizerKind::AsmMuon => 1,
            OptimizerKind::AfMuon => 2,
        }
    }

    pub fn from_id(id: i64) -> Result<Self> {
        match id {
            0 => Ok(OptimizerKind::AdamW),
            1 => Ok(OptimizerKind::AsmMuon),
            2 => Ok(OptimizerKind::AfMuon),
            other => Err(AppError::Format(format!(
                "unsupported optimizer_kind id {other} (expected 0=adamw, 1=asm_muon, or 2=af_muon)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegMode {
    #[default]
    Sigreg,
    WeakSigreg,
    PolarReg,
}

impl RegMode {
    pub fn as_str(self) -> &'static str {
        match self {
            RegMode::Sigreg => "sigreg",
            RegMode::WeakSigreg => "weak_sigreg",
            RegMode::PolarReg => "polarreg",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "sigreg" => Ok(RegMode::Sigreg),
            "weak_sigreg" => Ok(RegMode::WeakSigreg),
            "polarreg" => Ok(RegMode::PolarReg),
            other => Err(AppError::Config(format!(
                "train.reg_mode must be 'sigreg', 'weak_sigreg', or 'polarreg', got '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    pub optimizer: OptimizerKind,
    pub muon_momentum: f64,
    pub muon_nesterov: bool,
    pub muon_ns_steps: usize,
    pub muon_theta_peak: f64,
    pub af_muon_cap: f64,
    pub af_muon_eps: f64,
    pub af_muon_aux_lr_scale: f64,
    pub reg_mode: RegMode,
    pub endpoint_loss_weight: f64,
    pub ema_m_start: f64,
    pub ema_m_end: f64,
    pub cosine_k: f64,
    pub rollout_k_schedule: Vec<usize>,
    pub parallel_sst_frac: f64,
    pub rollout_loss_weight: f64,
    pub qa_align_frac: f64,
    pub phase2b_replay_frac: f64,
    pub use_vicreg_reg: bool,
    pub lambda_var: f64,
    pub lambda_cov: f64,
    pub lambda_unif: f64,
    pub use_sigreg: bool,
    pub lambda_sigreg: f64,
    pub sigreg_num_slices: usize,
    pub answer_align_weight: f64,
    pub use_multilayer_latents: bool,
    pub stage3a_freeze_frac: f64,
    pub dual_decoder_lr_scale: f64,
    pub reasoner_lora_rank: usize,
    pub reasoner_lora_alpha: f64,
    pub reasoner_lora_layers: usize,
    pub reasoner_lora_lr_scale: f64,
    pub latent_anchor_weight: f64,
    pub context_dropout_p: f64,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub warmup_steps: usize,
    pub max_steps: usize,
    pub grad_clip: f64,
    pub seed: u64,
    pub bf16: bool,
    pub grad_checkpointing: bool,
    pub checkpoint_every_steps: usize,
    pub checkpoint_every_minutes: usize,
    pub step_qa_frac: f64,
    pub lambda_inv: f64,
    pub lambda_halt: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            optimizer: OptimizerKind::AdamW,
            muon_momentum: 0.95,
            muon_nesterov: true,
            muon_ns_steps: 5,
            muon_theta_peak: 0.016,
            af_muon_cap: 4.0,
            af_muon_eps: 1e-8,
            af_muon_aux_lr_scale: 1.0,
            reg_mode: RegMode::Sigreg,
            endpoint_loss_weight: 0.0,
            ema_m_start: 0.98,
            ema_m_end: 0.996,
            cosine_k: 4.0,
            rollout_k_schedule: vec![4, 8, 16],
            parallel_sst_frac: 0.40,
            rollout_loss_weight: 0.65,
            qa_align_frac: 0.08,
            phase2b_replay_frac: 0.0,
            use_vicreg_reg: true,
            lambda_var: 0.40,
            lambda_cov: 0.02,
            lambda_unif: 0.15,
            use_sigreg: false,
            lambda_sigreg: 0.0,
            sigreg_num_slices: 64,
            answer_align_weight: 0.0,
            use_multilayer_latents: false,
            stage3a_freeze_frac: 0.10,
            dual_decoder_lr_scale: 1.0,
            reasoner_lora_rank: 0,
            reasoner_lora_alpha: 32.0,
            reasoner_lora_layers: 4,
            reasoner_lora_lr_scale: 0.25,
            latent_anchor_weight: 0.10,
            context_dropout_p: 0.35,
            batch_size: 16,
            grad_accum_steps: 1,
            lr: 3e-4,
            weight_decay: 0.1,
            warmup_steps: 200,
            max_steps: 10000,
            grad_clip: 1.0,
            seed: 20261215,
            bf16: true,
            grad_checkpointing: true,
            checkpoint_every_steps: 1000,
            checkpoint_every_minutes: 25,
            step_qa_frac: 0.0,
            lambda_inv: 0.0,
            lambda_halt: 0.0,
        }
    }
}

impl TrainConfig {
    pub fn active_reg_mode(&self) -> Option<RegMode> {
        if self.use_sigreg && self.lambda_sigreg > 0.0 {
            Some(self.reg_mode)
        } else {
            None
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.muon_momentum.is_finite() || self.muon_momentum <= 0.0 || self.muon_momentum >= 1.0
        {
            return Err(AppError::Config(format!(
                "train.muon_momentum must be finite and in (0, 1), got {}",
                self.muon_momentum
            )));
        }
        if !(1..=10).contains(&self.muon_ns_steps) {
            return Err(AppError::Config(format!(
                "train.muon_ns_steps must be in 1..=10, got {}",
                self.muon_ns_steps
            )));
        }
        if !self.muon_theta_peak.is_finite() || self.muon_theta_peak <= 0.0 {
            return Err(AppError::Config(format!(
                "train.muon_theta_peak must be finite and > 0, got {}",
                self.muon_theta_peak
            )));
        }
        if !self.af_muon_cap.is_finite() || self.af_muon_cap < 1.0 {
            return Err(AppError::Config(format!(
                "train.af_muon_cap must be finite and >= 1.0, got {}",
                self.af_muon_cap
            )));
        }
        if !self.af_muon_eps.is_finite() || self.af_muon_eps <= 0.0 {
            return Err(AppError::Config(format!(
                "train.af_muon_eps must be finite and > 0.0, got {}",
                self.af_muon_eps
            )));
        }
        if !self.af_muon_aux_lr_scale.is_finite() || self.af_muon_aux_lr_scale <= 0.0 {
            return Err(AppError::Config(format!(
                "train.af_muon_aux_lr_scale must be finite and > 0.0, got {}",
                self.af_muon_aux_lr_scale
            )));
        }
        if !self.endpoint_loss_weight.is_finite()
            || !(0.0..=1.0).contains(&self.endpoint_loss_weight)
        {
            return Err(AppError::Config(format!(
                "train.endpoint_loss_weight must be finite and in [0, 1], got {}",
                self.endpoint_loss_weight
            )));
        }
        if self.reg_mode != RegMode::Sigreg && self.use_sigreg && self.lambda_sigreg <= 0.0 {
            return Err(AppError::Config(format!(
                "train.lambda_sigreg must be > 0 when train.reg_mode is '{}' and use_sigreg is true (got {})",
                self.reg_mode.as_str(),
                self.lambda_sigreg
            )));
        }
        if !(self.ema_m_start.is_finite()
            && self.ema_m_end.is_finite()
            && 0.0 < self.ema_m_start
            && self.ema_m_start <= self.ema_m_end
            && self.ema_m_end < 1.0)
        {
            return Err(AppError::Config(format!(
                "EMA momentum must satisfy 0 < ema_m_start ({}) <= ema_m_end ({}) < 1",
                self.ema_m_start, self.ema_m_end
            )));
        }
        if !self.cosine_k.is_finite() || self.cosine_k <= 0.0 {
            return Err(AppError::Config(format!(
                "train.cosine_k must be finite and > 0, got {}",
                self.cosine_k
            )));
        }
        if self.rollout_k_schedule.is_empty() || self.rollout_k_schedule.contains(&0) {
            return Err(AppError::Config(format!(
                "train.rollout_k_schedule must be non-empty positive integers, got {:?}",
                self.rollout_k_schedule
            )));
        }
        for (name, val) in [
            ("parallel_sst_frac", self.parallel_sst_frac),
            ("qa_align_frac", self.qa_align_frac),
            ("answer_align_weight", self.answer_align_weight),
            ("stage3a_freeze_frac", self.stage3a_freeze_frac),
            ("step_qa_frac", self.step_qa_frac),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(AppError::Config(format!(
                    "train.{name} must be in [0, 1], got {val}"
                )));
            }
        }
        if !self.phase2b_replay_frac.is_finite()
            || self.phase2b_replay_frac < 0.0
            || self.phase2b_replay_frac >= 1.0
        {
            return Err(AppError::Config(format!(
                "train.phase2b_replay_frac must be in [0, 1), got {}",
                self.phase2b_replay_frac
            )));
        }
        if !self.rollout_loss_weight.is_finite()
            || self.rollout_loss_weight <= 0.0
            || self.rollout_loss_weight > 1.0
        {
            return Err(AppError::Config(format!(
                "train.rollout_loss_weight must be in (0, 1], got {}",
                self.rollout_loss_weight
            )));
        }
        if !self.context_dropout_p.is_finite()
            || self.context_dropout_p < 0.0
            || self.context_dropout_p >= 1.0
        {
            return Err(AppError::Config(format!(
                "train.context_dropout_p must be in [0, 1), got {}",
                self.context_dropout_p
            )));
        }
        for (name, val) in [
            ("lambda_var", self.lambda_var),
            ("lambda_cov", self.lambda_cov),
            ("lambda_unif", self.lambda_unif),
            ("lambda_sigreg", self.lambda_sigreg),
            ("lambda_inv", self.lambda_inv),
            ("lambda_halt", self.lambda_halt),
            ("latent_anchor_weight", self.latent_anchor_weight),
            ("weight_decay", self.weight_decay),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(AppError::Config(format!(
                    "train.{name} must be finite and >= 0, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("dual_decoder_lr_scale", self.dual_decoder_lr_scale),
            ("reasoner_lora_alpha", self.reasoner_lora_alpha),
            ("reasoner_lora_lr_scale", self.reasoner_lora_lr_scale),
            ("lr", self.lr),
            ("grad_clip", self.grad_clip),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(AppError::Config(format!(
                    "train.{name} must be finite and > 0, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("sigreg_num_slices", self.sigreg_num_slices),
            ("reasoner_lora_layers", self.reasoner_lora_layers),
            ("batch_size", self.batch_size),
            ("grad_accum_steps", self.grad_accum_steps),
            ("max_steps", self.max_steps),
            ("checkpoint_every_steps", self.checkpoint_every_steps),
            ("checkpoint_every_minutes", self.checkpoint_every_minutes),
        ] {
            if val == 0 {
                return Err(AppError::Config(format!(
                    "train.{name} must be a positive integer, got {val}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DataConfig {
    pub bg_ratio: f64,
    pub domain_weights: BTreeMap<String, usize>,
    pub min_doc_words: usize,
    pub dedup_jaccard_threshold: f64,
    pub split_seed: u64,
    pub shard_tokens: usize,
    pub drive_root: String,
    pub local_cache_dir: String,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            bg_ratio: 0.0,
            domain_weights: BTreeMap::new(),
            min_doc_words: 30,
            dedup_jaccard_threshold: 0.80,
            split_seed: 20261215,
            shard_tokens: 50_000_000,
            drive_root: String::new(),
            local_cache_dir: String::new(),
        }
    }
}

impl DataConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.bg_ratio.is_finite() || !(0.0..=1.0).contains(&self.bg_ratio) {
            return Err(AppError::Config(format!(
                "data.bg_ratio must be in [0, 1], got {}",
                self.bg_ratio
            )));
        }
        if self.min_doc_words == 0 {
            return Err(AppError::Config(
                "data.min_doc_words must be a positive integer, got 0".to_string(),
            ));
        }
        if !self.dedup_jaccard_threshold.is_finite()
            || self.dedup_jaccard_threshold <= 0.0
            || self.dedup_jaccard_threshold > 1.0
        {
            return Err(AppError::Config(format!(
                "data.dedup_jaccard_threshold must be in (0, 1], got {}",
                self.dedup_jaccard_threshold
            )));
        }
        if self.shard_tokens == 0 {
            return Err(AppError::Config(
                "data.shard_tokens must be a positive integer, got 0".to_string(),
            ));
        }
        for (group, &weight) in &self.domain_weights {
            if group.trim().is_empty() || weight == 0 {
                return Err(AppError::Config(format!(
                    "data.domain_weights must map non-empty domains to positive integers, got {group:?}: {weight}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentConfig {
    pub name: String,
    pub tier: String,
    pub model: ModelConfig,
    pub train: TrainConfig,
    pub data: Option<DataConfig>,
}

impl Default for ExperimentConfig {
    fn default() -> Self {
        Self {
            name: "tier1_lab".to_string(),
            tier: "tier1".to_string(),
            model: ModelConfig::default(),
            train: TrainConfig::default(),
            data: None,
        }
    }
}

impl ExperimentConfig {
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(AppError::Config(
                "Config 'name' must be a non-empty string".to_string(),
            ));
        }
        if self.tier.trim().is_empty() {
            return Err(AppError::Config(
                "Config 'tier' must be a non-empty string".to_string(),
            ));
        }
        self.model.validate()?;
        self.train.validate()?;
        if self.train.lambda_halt > 0.0 && !self.model.has_step_jepa() {
            return Err(AppError::Config(format!(
                "train.lambda_halt ({}) must be 0 when model.step_max_k == 0",
                self.train.lambda_halt
            )));
        }
        if self.train.lambda_inv > 0.0 && !self.model.has_inv_dynamics() {
            return Err(AppError::Config(format!(
                "train.lambda_inv ({}) must be 0 when all inverse-dynamics heads (*_classes) are 0",
                self.train.lambda_inv
            )));
        }
        if let Some(data) = &self.data {
            data.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum YamlValue {
    Null,
    Scalar { text: String, quoted: bool },
    List(Vec<YamlScalar>),
    Map(BTreeMap<String, YamlValue>),
}

#[derive(Debug, Clone)]
struct YamlScalar {
    text: String,
    quoted: bool,
}

struct YamlLine<'a> {
    line_no: usize,
    indent: usize,
    content: &'a str,
}

pub fn load_config(path: &Path) -> Result<ExperimentConfig> {
    let text = fs::read_to_string(path).map_err(|err| {
        AppError::Io(std::io::Error::new(
            err.kind(),
            format!("failed to read config '{}': {err}", path.display()),
        ))
    })?;
    parse_config_str(&text).map_err(|err| match err {
        AppError::Config(msg) => AppError::Config(format!("in '{}': {msg}", path.display())),
        other => other,
    })
}

pub fn parse_config_str(input: &str) -> Result<ExperimentConfig> {
    let stripped = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut lines = Vec::new();
    for (idx, raw_line) in stripped.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let indent_bytes = line
            .bytes()
            .take_while(|b| *b == b' ' || *b == b'\t')
            .count();
        if line.as_bytes()[..indent_bytes].contains(&b'\t') {
            return Err(AppError::Config(format!(
                "line {line_no}: tab indentation is not supported in YAML"
            )));
        }
        let after_indent = &line[indent_bytes..];
        let content = strip_inline_comment(after_indent);
        if content.is_empty() {
            continue;
        }
        lines.push(YamlLine {
            line_no,
            indent: indent_bytes,
            content,
        });
    }

    if lines.is_empty() {
        return Err(AppError::Config("config file is empty".to_string()));
    }

    let root_indent = lines[0].indent;
    if root_indent != 0 {
        return Err(AppError::Config(format!(
            "line {}: unexpected top-level indentation ({root_indent})",
            lines[0].line_no
        )));
    }
    let mut pos = 0usize;
    let root = parse_mapping(&lines, &mut pos, root_indent)?;
    if pos != lines.len() {
        return Err(AppError::Config(format!(
            "line {}: unexpected trailing content",
            lines[pos].line_no
        )));
    }

    let mut cfg = ExperimentConfig::default();
    for (key, value) in root {
        match key.as_str() {
            "name" => cfg.name = expect_string("name", &value)?,
            "tier" => cfg.tier = expect_string("tier", &value)?,
            "model" => apply_model(&mut cfg.model, &value)?,
            "train" => apply_train(&mut cfg.train, &value)?,
            "data" => {
                if expect_map("data", &value)?.is_some() {
                    let mut data = cfg.data.take().unwrap_or_default();
                    apply_data(&mut data, &value)?;
                    cfg.data = Some(data);
                }
            }
            other => {
                return Err(AppError::Config(format!(
                    "Unknown top-level config key: '{other}'"
                )));
            }
        }
    }
    cfg.validate()?;
    Ok(cfg)
}

fn strip_inline_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'#' && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t') {
            return s[..i].trim_end();
        }
        i += 1;
    }
    s.trim_end()
}

fn parse_mapping(
    lines: &[YamlLine<'_>],
    pos: &mut usize,
    expected_indent: usize,
) -> Result<BTreeMap<String, YamlValue>> {
    let mut map = BTreeMap::new();
    while *pos < lines.len() {
        let line = &lines[*pos];
        if line.indent < expected_indent {
            break;
        }
        if line.indent > expected_indent {
            return Err(AppError::Config(format!(
                "line {}: unexpected indentation (expected {expected_indent}, got {})",
                line.line_no, line.indent
            )));
        }
        let (key, rest) = split_key_value(line.content, line.line_no)?;
        if map.contains_key(&key) {
            return Err(AppError::Config(format!(
                "line {}: duplicate key '{key}'",
                line.line_no
            )));
        }
        *pos += 1;

        let value = if rest.is_empty() {
            if let Some(next) = lines.get(*pos) {
                if next.indent > expected_indent {
                    YamlValue::Map(parse_mapping(lines, pos, next.indent)?)
                } else {
                    YamlValue::Null
                }
            } else {
                YamlValue::Null
            }
        } else {
            let parsed = parse_inline_value(rest, line.line_no)?;
            if let Some(next) = lines.get(*pos) {
                if next.indent > expected_indent {
                    return Err(AppError::Config(format!(
                        "line {}: unexpected nested block under scalar/list key '{key}'",
                        next.line_no
                    )));
                }
            }
            parsed
        };
        map.insert(key, value);
    }
    Ok(map)
}

fn split_key_value(content: &str, line_no: usize) -> Result<(String, &str)> {
    let bytes = content.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b':' {
            let next = bytes.get(i + 1);
            if next.is_none() || next == Some(&b' ') || next == Some(&b'\t') {
                let raw_key = content[..i].trim();
                let key = parse_scalar(raw_key, line_no)?.text;
                if key.is_empty() {
                    return Err(AppError::Config(format!("line {line_no}: empty YAML key")));
                }
                let rest = content[i + 1..].trim_start();
                return Ok((key, rest));
            }
        }
        i += 1;
    }
    Err(AppError::Config(format!(
        "line {line_no}: expected 'key: value' mapping entry, got '{content}'"
    )))
}

fn parse_inline_value(raw: &str, line_no: usize) -> Result<YamlValue> {
    if raw.starts_with('[') {
        Ok(YamlValue::List(parse_flow_list(raw, line_no)?))
    } else {
        let scalar = parse_scalar(raw, line_no)?;
        Ok(YamlValue::Scalar {
            text: scalar.text,
            quoted: scalar.quoted,
        })
    }
}

fn parse_flow_list(raw: &str, line_no: usize) -> Result<Vec<YamlScalar>> {
    if !raw.ends_with(']') {
        return Err(AppError::Config(format!(
            "line {line_no}: unterminated or trailing content after flow list '{raw}'"
        )));
    }
    let inner = raw[1..raw.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }

    let mut items = Vec::new();
    let bytes = inner.as_bytes();
    let mut start = 0;
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b',' {
            let segment = inner[start..i].trim();
            if segment.is_empty() {
                return Err(AppError::Config(format!(
                    "line {line_no}: empty item in flow list '{raw}'"
                )));
            }
            items.push(parse_scalar(segment, line_no)?);
            start = i + 1;
        }
        i += 1;
    }
    if in_single || in_double {
        return Err(AppError::Config(format!(
            "line {line_no}: unterminated quote in flow list '{raw}'"
        )));
    }
    let last = inner[start..].trim();
    if last.is_empty() {
        return Err(AppError::Config(format!(
            "line {line_no}: trailing comma or empty item in flow list '{raw}'"
        )));
    }
    items.push(parse_scalar(last, line_no)?);
    Ok(items)
}

fn parse_scalar(raw: &str, line_no: usize) -> Result<YamlScalar> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        let mut closed = false;
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                let next = chars.next().ok_or_else(|| {
                    AppError::Config(format!("line {line_no}: dangling escape in string"))
                })?;
                match next {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => {
                        return Err(AppError::Config(format!(
                            "line {line_no}: unsupported escape '\\{other}' in double-quoted string"
                        )));
                    }
                }
            } else if ch == '"' {
                closed = true;
                break;
            } else {
                out.push(ch);
            }
        }
        if !closed {
            return Err(AppError::Config(format!(
                "line {line_no}: unterminated double-quoted string"
            )));
        }
        if !chars.as_str().trim().is_empty() {
            return Err(AppError::Config(format!(
                "line {line_no}: unexpected trailing content after closing quote"
            )));
        }
        Ok(YamlScalar {
            text: out,
            quoted: true,
        })
    } else if let Some(rest) = trimmed.strip_prefix('\'') {
        let mut out = String::new();
        let mut chars = rest.chars().peekable();
        let mut closed = false;
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                } else {
                    closed = true;
                    break;
                }
            } else {
                out.push(ch);
            }
        }
        if !closed {
            return Err(AppError::Config(format!(
                "line {line_no}: unterminated single-quoted string"
            )));
        }
        let trailing: String = chars.collect();
        if !trailing.trim().is_empty() {
            return Err(AppError::Config(format!(
                "line {line_no}: unexpected trailing content after closing quote"
            )));
        }
        Ok(YamlScalar {
            text: out,
            quoted: true,
        })
    } else {
        Ok(YamlScalar {
            text: trimmed.to_string(),
            quoted: false,
        })
    }
}

fn expect_map<'a>(
    section: &str,
    value: &'a YamlValue,
) -> Result<Option<&'a BTreeMap<String, YamlValue>>> {
    match value {
        YamlValue::Null => Ok(None),
        YamlValue::Map(map) => Ok(Some(map)),
        _ => Err(AppError::Config(format!(
            "Config section '{section}' must be a mapping"
        ))),
    }
}

fn expect_string(field: &str, value: &YamlValue) -> Result<String> {
    match value {
        YamlValue::Scalar { text, .. } => Ok(text.clone()),
        _ => Err(AppError::Config(format!("'{field}' must be a string"))),
    }
}

fn expect_bool(field: &str, value: &YamlValue) -> Result<bool> {
    match value {
        YamlValue::Scalar {
            text,
            quoted: false,
        } if text == "true" => Ok(true),
        YamlValue::Scalar {
            text,
            quoted: false,
        } if text == "false" => Ok(false),
        _ => Err(AppError::Config(format!(
            "'{field}' must be a boolean (true or false)"
        ))),
    }
}

fn expect_usize(field: &str, value: &YamlValue) -> Result<usize> {
    match value {
        YamlValue::Scalar {
            text,
            quoted: false,
        } => text.parse::<usize>().map_err(|_| {
            AppError::Config(format!(
                "'{field}' must be a non-negative integer, got '{text}'"
            ))
        }),
        _ => Err(AppError::Config(format!(
            "'{field}' must be a non-negative integer"
        ))),
    }
}

fn expect_u64(field: &str, value: &YamlValue) -> Result<u64> {
    match value {
        YamlValue::Scalar {
            text,
            quoted: false,
        } => text.parse::<u64>().map_err(|_| {
            AppError::Config(format!(
                "'{field}' must be a non-negative integer, got '{text}'"
            ))
        }),
        _ => Err(AppError::Config(format!(
            "'{field}' must be a non-negative integer"
        ))),
    }
}

fn expect_f64(field: &str, value: &YamlValue) -> Result<f64> {
    match value {
        YamlValue::Scalar {
            text,
            quoted: false,
        } => {
            let parsed = text.parse::<f64>().map_err(|_| {
                AppError::Config(format!("'{field}' must be a finite number, got '{text}'"))
            })?;
            if !parsed.is_finite() {
                return Err(AppError::Config(format!(
                    "'{field}' must be a finite number, got '{text}'"
                )));
            }
            Ok(parsed)
        }
        _ => Err(AppError::Config(format!(
            "'{field}' must be a finite number"
        ))),
    }
}

fn expect_usize_list(field: &str, value: &YamlValue) -> Result<Vec<usize>> {
    match value {
        YamlValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if item.quoted {
                    return Err(AppError::Config(format!(
                        "'{field}' entries must be unquoted positive integers, got '{}'",
                        item.text
                    )));
                }
                let n = item.text.parse::<usize>().map_err(|_| {
                    AppError::Config(format!(
                        "'{field}' entries must be positive integers, got '{}'",
                        item.text
                    ))
                })?;
                out.push(n);
            }
            Ok(out)
        }
        _ => Err(AppError::Config(format!(
            "'{field}' must be a list of positive integers"
        ))),
    }
}

fn apply_model(cfg: &mut ModelConfig, value: &YamlValue) -> Result<()> {
    let Some(map) = expect_map("model", value)? else {
        return Ok(());
    };
    for (k, v) in map {
        let field = format!("model.{k}");
        match k.as_str() {
            "vocab_size" => cfg.vocab_size = expect_usize(&field, v)?,
            "ctx_len" => cfg.ctx_len = expect_usize(&field, v)?,
            "d_model" => cfg.d_model = expect_usize(&field, v)?,
            "n_heads" => cfg.n_heads = expect_usize(&field, v)?,
            "d_ff" => cfg.d_ff = expect_usize(&field, v)?,
            "n_layers" => cfg.n_layers = expect_usize(&field, v)?,
            "mono_layers" => cfg.mono_layers = expect_usize(&field, v)?,
            "dual_enc_layers" => cfg.dual_enc_layers = expect_usize(&field, v)?,
            "dual_dec_layers" => cfg.dual_dec_layers = expect_usize(&field, v)?,
            "latent_steps" => cfg.latent_steps = expect_usize(&field, v)?,
            "rope_theta" => cfg.rope_theta = expect_f64(&field, v)?,
            "norm_eps" => cfg.norm_eps = expect_f64(&field, v)?,
            "tie_embeddings" => cfg.tie_embeddings = expect_bool(&field, v)?,
            "step_max_k" => cfg.step_max_k = expect_usize(&field, v)?,
            "domain_classes" => cfg.domain_classes = expect_usize(&field, v)?,
            "constraint_classes" => cfg.constraint_classes = expect_usize(&field, v)?,
            "action_classes" => cfg.action_classes = expect_usize(&field, v)?,
            other => {
                return Err(AppError::Config(format!(
                    "Unknown key in 'model': '{other}'"
                )));
            }
        }
    }
    Ok(())
}

fn apply_train(cfg: &mut TrainConfig, value: &YamlValue) -> Result<()> {
    let Some(map) = expect_map("train", value)? else {
        return Ok(());
    };
    let mut saw_use_sigreg = false;
    let mut saw_non_default_reg_mode = false;
    for (k, v) in map {
        let field = format!("train.{k}");
        match k.as_str() {
            "optimizer" => cfg.optimizer = OptimizerKind::parse(&expect_string(&field, v)?)?,
            "muon_momentum" => cfg.muon_momentum = expect_f64(&field, v)?,
            "muon_nesterov" => cfg.muon_nesterov = expect_bool(&field, v)?,
            "muon_ns_steps" => cfg.muon_ns_steps = expect_usize(&field, v)?,
            "muon_theta_peak" => cfg.muon_theta_peak = expect_f64(&field, v)?,
            "af_muon_cap" => cfg.af_muon_cap = expect_f64(&field, v)?,
            "af_muon_eps" => cfg.af_muon_eps = expect_f64(&field, v)?,
            "af_muon_aux_lr_scale" => cfg.af_muon_aux_lr_scale = expect_f64(&field, v)?,
            "reg_mode" => {
                let parsed = RegMode::parse(&expect_string(&field, v)?)?;
                if parsed != RegMode::Sigreg {
                    saw_non_default_reg_mode = true;
                }
                cfg.reg_mode = parsed;
            }
            "endpoint_loss_weight" => cfg.endpoint_loss_weight = expect_f64(&field, v)?,
            "ema_m_start" => cfg.ema_m_start = expect_f64(&field, v)?,
            "ema_m_end" => cfg.ema_m_end = expect_f64(&field, v)?,
            "cosine_k" => cfg.cosine_k = expect_f64(&field, v)?,
            "rollout_k_schedule" => cfg.rollout_k_schedule = expect_usize_list(&field, v)?,
            "parallel_sst_frac" => cfg.parallel_sst_frac = expect_f64(&field, v)?,
            "rollout_loss_weight" => cfg.rollout_loss_weight = expect_f64(&field, v)?,
            "qa_align_frac" => cfg.qa_align_frac = expect_f64(&field, v)?,
            "phase2b_replay_frac" => cfg.phase2b_replay_frac = expect_f64(&field, v)?,
            "use_vicreg_reg" => cfg.use_vicreg_reg = expect_bool(&field, v)?,
            "lambda_var" => cfg.lambda_var = expect_f64(&field, v)?,
            "lambda_cov" => cfg.lambda_cov = expect_f64(&field, v)?,
            "lambda_unif" => cfg.lambda_unif = expect_f64(&field, v)?,
            "use_sigreg" => {
                saw_use_sigreg = true;
                cfg.use_sigreg = expect_bool(&field, v)?;
            }
            "lambda_sigreg" => cfg.lambda_sigreg = expect_f64(&field, v)?,
            "sigreg_num_slices" => cfg.sigreg_num_slices = expect_usize(&field, v)?,
            "answer_align_weight" => cfg.answer_align_weight = expect_f64(&field, v)?,
            "use_multilayer_latents" => cfg.use_multilayer_latents = expect_bool(&field, v)?,
            "stage3a_freeze_frac" => cfg.stage3a_freeze_frac = expect_f64(&field, v)?,
            "dual_decoder_lr_scale" => cfg.dual_decoder_lr_scale = expect_f64(&field, v)?,
            "reasoner_lora_rank" => cfg.reasoner_lora_rank = expect_usize(&field, v)?,
            "reasoner_lora_alpha" => cfg.reasoner_lora_alpha = expect_f64(&field, v)?,
            "reasoner_lora_layers" => cfg.reasoner_lora_layers = expect_usize(&field, v)?,
            "reasoner_lora_lr_scale" => cfg.reasoner_lora_lr_scale = expect_f64(&field, v)?,
            "latent_anchor_weight" => cfg.latent_anchor_weight = expect_f64(&field, v)?,
            "context_dropout_p" => cfg.context_dropout_p = expect_f64(&field, v)?,
            "batch_size" => cfg.batch_size = expect_usize(&field, v)?,
            "grad_accum_steps" => cfg.grad_accum_steps = expect_usize(&field, v)?,
            "lr" => cfg.lr = expect_f64(&field, v)?,
            "weight_decay" => cfg.weight_decay = expect_f64(&field, v)?,
            "warmup_steps" => cfg.warmup_steps = expect_usize(&field, v)?,
            "max_steps" => cfg.max_steps = expect_usize(&field, v)?,
            "grad_clip" => cfg.grad_clip = expect_f64(&field, v)?,
            "seed" => cfg.seed = expect_u64(&field, v)?,
            "bf16" => cfg.bf16 = expect_bool(&field, v)?,
            "grad_checkpointing" => cfg.grad_checkpointing = expect_bool(&field, v)?,
            "checkpoint_every_steps" => cfg.checkpoint_every_steps = expect_usize(&field, v)?,
            "checkpoint_every_minutes" => cfg.checkpoint_every_minutes = expect_usize(&field, v)?,
            "step_qa_frac" => cfg.step_qa_frac = expect_f64(&field, v)?,
            "lambda_inv" => cfg.lambda_inv = expect_f64(&field, v)?,
            "lambda_halt" => cfg.lambda_halt = expect_f64(&field, v)?,
            other => {
                return Err(AppError::Config(format!(
                    "Unknown key in 'train': '{other}'"
                )));
            }
        }
    }
    if saw_non_default_reg_mode && !saw_use_sigreg {
        cfg.use_sigreg = true;
    }
    Ok(())
}

fn apply_data(cfg: &mut DataConfig, value: &YamlValue) -> Result<()> {
    let Some(map) = expect_map("data", value)? else {
        return Ok(());
    };
    for (k, v) in map {
        let field = format!("data.{k}");
        match k.as_str() {
            "bg_ratio" => cfg.bg_ratio = expect_f64(&field, v)?,
            "domain_weights" => {
                let weights_map = expect_map("data.domain_weights", v)?.ok_or_else(|| {
                    AppError::Config(
                        "data.domain_weights must map domains to positive integer weights"
                            .to_string(),
                    )
                })?;
                let mut parsed = BTreeMap::new();
                for (domain, w_val) in weights_map {
                    let w_field = format!("data.domain_weights.{domain}");
                    parsed.insert(domain.clone(), expect_usize(&w_field, w_val)?);
                }
                cfg.domain_weights = parsed;
            }
            "min_doc_words" => cfg.min_doc_words = expect_usize(&field, v)?,
            "dedup_jaccard_threshold" => cfg.dedup_jaccard_threshold = expect_f64(&field, v)?,
            "split_seed" => cfg.split_seed = expect_u64(&field, v)?,
            "shard_tokens" => cfg.shard_tokens = expect_usize(&field, v)?,
            "drive_root" => cfg.drive_root = expect_string(&field, v)?,
            "local_cache_dir" => cfg.local_cache_dir = expect_string(&field, v)?,
            other => {
                return Err(AppError::Config(format!(
                    "Unknown key in 'data': '{other}'"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_all_repo_configs() {
        let smoke_yaml = concat!(
            "name: tiny_smoke\n",
            "tier: smoke\n",
            "model:\n",
            "  vocab_size: 256\n",
            "  ctx_len: 64\n",
            "  d_model: 64\n",
            "  n_heads: 4\n",
            "  d_ff: 128\n",
            "  n_layers: 2\n",
            "  mono_layers: 1\n",
            "  dual_enc_layers: 1\n",
            "  dual_dec_layers: 2\n",
            "  latent_steps: 4\n",
        );
        let smoke_cfg = parse_config_str(smoke_yaml).unwrap();
        assert_eq!(smoke_cfg.name, "tiny_smoke");
        assert!(smoke_cfg.data.is_none());

        let lab_yaml = concat!(
            "name: lab_v3\n",
            "tier: lab\n",
            "model:\n",
            "  vocab_size: 32768\n",
            "  ctx_len: 1024\n",
            "  d_model: 640\n",
            "  n_heads: 10\n",
            "  d_ff: 1792\n",
            "  n_layers: 12\n",
            "  latent_steps: 16\n",
            "  norm_eps: 1e-6\n",
            "train:\n",
            "  use_sigreg: true\n",
            "  lambda_sigreg: 0.25\n",
            "  sigreg_num_slices: 64\n",
            "  answer_align_weight: 0.50\n",
            "  use_multilayer_latents: true\n",
            "  reasoner_lora_rank: 16\n",
            "  rollout_k_schedule: [4, 8, 16]\n",
            "  lr: 3e-4\n",
            "data:\n",
            "  bg_ratio: 0.7\n",
            "  domain_weights:\n",
            "    science: 4\n",
            "    code: 2\n",
            "    books: 1\n",
            "  drive_root: /data/jepa\n",
            "  local_cache_dir: /tmp/jepa_shards\n",
        );
        let cfg = parse_config_str(lab_yaml).unwrap();
        assert_eq!(cfg.model.vocab_size, 32768);
        assert_eq!(cfg.model.d_model, 640);
        assert_eq!(cfg.model.n_heads, 10);
        assert_eq!(cfg.model.d_ff, 1792);
        assert_eq!(cfg.model.n_layers, 12);
        assert_eq!(cfg.model.latent_steps, 16);
        assert!(cfg.train.use_sigreg);
        assert_eq!(cfg.train.lambda_sigreg, 0.25);
        assert_eq!(cfg.train.sigreg_num_slices, 64);
        assert_eq!(cfg.train.answer_align_weight, 0.50);
        assert!(cfg.train.use_multilayer_latents);
        assert_eq!(cfg.train.reasoner_lora_rank, 16);
        assert_eq!(cfg.train.rollout_k_schedule, vec![4, 8, 16]);
        let data = cfg.data.as_ref().unwrap();
        assert_eq!(data.domain_weights.get("science"), Some(&4));
        assert_eq!(data.domain_weights.get("code"), Some(&2));
        assert_eq!(data.domain_weights.get("books"), Some(&1));
        assert_eq!(data.drive_root, "/data/jepa");
        assert_eq!(cfg.model.norm_eps, 1.0e-6);
        assert_eq!(cfg.train.lr, 3.0e-4);
    }

    #[test]
    fn test_config_rejects_invalid() {
        let cases = [
            ("vocab_size too large", "model:\n  vocab_size: 70000\n"),
            (
                "vocab_size below special tokens",
                "model:\n  vocab_size: 7\n",
            ),
            ("odd head_dim", "model:\n  d_model: 33\n  n_heads: 3\n"),
            (
                "d_model not divisible by n_heads",
                "model:\n  d_model: 64\n  n_heads: 6\n",
            ),
            (
                "ema decreasing",
                "train:\n  ema_m_start: 0.99\n  ema_m_end: 0.95\n",
            ),
            ("unknown top-level key", "bogus_key: 1\n"),
            ("unknown model key", "model:\n  nope: 1\n"),
            ("empty file", "# only a comment\n\n"),
            ("duplicate key", "name: a\nname: b\n"),
            ("tab indent", "model:\n\tvocab_size: 1024\n"),
            ("non-finite float", "train:\n  lr: inf\n"),
            ("quoted bool", "train:\n  bf16: \"true\"\n"),
            (
                "empty rollout schedule",
                "train:\n  rollout_k_schedule: []\n",
            ),
            (
                "zero domain weight",
                "data:\n  domain_weights:\n    science: 0\n",
            ),
            (
                "context_dropout_p == 1.0",
                "train:\n  context_dropout_p: 1.0\n",
            ),
            (
                "answer_align_weight > 1.0",
                "train:\n  answer_align_weight: 1.2\n",
            ),
        ];
        for (label, yaml) in cases {
            let err = parse_config_str(yaml);
            assert!(err.is_err(), "expected error for {label}, got Ok");
        }
    }

    #[test]
    fn test_yaml_comments_and_quotes() {
        let yaml = concat!(
            "\u{feff}# header comment\n",
            "name: \"custom#name\" # inline comment\n",
            "tier: 'tier0'\n",
            "model:\n",
            "  norm_eps: 1e-5 # sci notation\n",
            "  rope_theta: 10000\n",
            "data:\n",
            "  drive_root: \"/path/with: colon/and # hash\"\n",
        );
        let cfg = parse_config_str(yaml).unwrap();
        assert_eq!(cfg.name, "custom#name");
        assert_eq!(cfg.tier, "tier0");
        assert_eq!(cfg.model.norm_eps, 1e-5);
        assert_eq!(cfg.model.rope_theta, 10000.0);
        assert_eq!(
            cfg.data.as_ref().unwrap().drive_root,
            "/path/with: colon/and # hash"
        );
    }

    #[test]
    fn test_special_tokens_exact_order() {
        assert_eq!(
            SPECIAL_TOKENS,
            [
                "<|pad|>",
                "<|bos|>",
                "<|eos|>",
                "<|im_start|>",
                "<|im_end|>",
                "<|think|>",
                "<|latent_start|>",
                "<|latent_end|>",
            ]
        );
    }
}
