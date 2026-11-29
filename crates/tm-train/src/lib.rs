#![forbid(unsafe_code)]

//! On-device & workstation parameter-efficient fine-tuning (`ADR-015`, `ADR-029`):
//! - **Phase `T2a` (`mtp_trainer`)**: Trains a `LinearMtpHead` speculative draft cell
//!   (`general.type = "mtp"`) on top of any frozen supported `CpuModel`.
//! - **Phases `T2b + T3 + T4 + D0/D1` (`qlora`, `qwen35_qlora`, `gemma4_qlora`, `lfm2_qlora`, `mamba2_qlora`, `accel`, `prepare`, `eval`)**:
//!   Trains GGUF LoRA adapters (`general.type = "adapter"`) across ALL 5 model families directly
//!   on frozen quantized GGUF weights, with optional Apple Metal, Vulkan, and NVIDIA CUDA GPU
//!   linear acceleration (`LinearAccel`), boundary-isolated sequence packing (`--pack`), general
//!   replay (`--replay`), validation early stopping, and domain/general PPL + closed-book QA evaluation.

pub mod accel;
pub mod augment;
pub mod dataset;
pub mod eval;
pub mod gemma4_qlora;
pub mod inkling2_qlora;
pub mod lfm2_qlora;
pub mod mamba2_qlora;
pub mod moe_qlora;
pub mod mtp_trainer;
pub mod optim;
pub mod prepare;
pub mod qlora;
pub mod qwen35_qlora;

use std::time::Instant;

use thiserror::Error;
use tm_cpu::ThreadPool;
use tm_gguf::GgufError;
use tm_lora::{LoraAdapter, LoraError, LoraSet};
use tm_models::ModelError;
use tm_runtime::CpuModel;
use tm_tokenizer::TokenizerError;

pub use accel::LinearAccel;
pub use augment::{
    DataAugmentConfig, DataAugmentReport, is_qa_grounded_in_chunk, parse_generated_qa_pairs,
    run_data_augment,
};
pub use dataset::{TrainDataset, TrainSample, write_tmsft_file};
pub use eval::{
    PplEvalReport, QaEvalReport, QaItemResult, QaSample, evaluate_closed_book_qa, load_qa_jsonl,
    normalize_qa_text,
};
pub use gemma4_qlora::{Gemma4Trainer, estimate_gemma4_qlora_dirty_bytes};
pub use inkling2_qlora::{
    Inkling2Trainer, MoeAdapterConfig, apply_parallel_expert_fwd, backward_parallel_expert,
    hot_expert_tensor_names, init_lora_adapter_inkling2, parallel_expert_tensor_name,
};
pub use lfm2_qlora::{Lfm2Trainer, estimate_lfm2_qlora_dirty_bytes};
pub use mamba2_qlora::{Mamba2Trainer, estimate_mamba2_qlora_dirty_bytes};
pub use mtp_trainer::{MtpTrainConfig, MtpTrainReport, train_mtp_head};
pub use optim::{
    AdamW, AdamWConfig, LoraGradStore, LoraTargets, SplitMix64, init_lora_adapter,
    init_lora_adapter_for_cpu_model, init_lora_adapter_gemma4, init_lora_adapter_lfm2,
    init_lora_adapter_mamba2, init_lora_adapter_qwen35, load_train_checkpoint, lr_at_step,
    save_train_checkpoint,
};
pub use prepare::{
    DataPrepareConfig, DataPrepareReport, chunk_document_paragraphs, normalize_plain_text,
    run_data_prepare,
};
pub use qlora::{
    CheckpointMode, LlamaTrainer, QloraConfig, QloraStepMetrics, QloraTrainReport,
    check_training_memory_budget, estimate_qlora_dirty_bytes, run_qlora_training,
};
pub use qwen35_qlora::{
    Qwen35Trainer, estimate_qwen35_qlora_dirty_bytes, init_lora_adapter_qwen35_moe,
};

#[derive(Debug, Error)]
pub enum TrainError {
    #[error(transparent)]
    Gguf(Box<GgufError>),
    #[error(transparent)]
    Lora(Box<LoraError>),
    #[error(transparent)]
    Model(Box<ModelError>),
    #[error(transparent)]
    Tokenizer(Box<TokenizerError>),
    #[error("I/O error on '{path}': {message}")]
    Io { path: String, message: String },
    #[error("dataset '{path}' error: {detail}")]
    Dataset { path: String, detail: String },
    #[error("invalid training configuration: {0}")]
    InvalidConfig(String),
    #[error(
        "insufficient RAM for training: need {required_mib:.1} MiB dirty RAM, only {available_mib:.1} MiB safely available{note}"
    )]
    OutOfMemoryBudget {
        required_mib: f64,
        available_mib: f64,
        note: String,
    },
    #[error("checkpoint '{path}' error: {detail}")]
    Checkpoint { path: String, detail: String },
    #[error("GPU training accelerator error: {0}")]
    Accelerator(String),
}

impl From<GgufError> for TrainError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(Box::new(e))
    }
}

impl From<LoraError> for TrainError {
    fn from(e: LoraError) -> Self {
        Self::Lora(Box::new(e))
    }
}

impl From<ModelError> for TrainError {
    fn from(e: ModelError) -> Self {
        Self::Model(Box::new(e))
    }
}

impl From<TokenizerError> for TrainError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(Box::new(e))
    }
}

/// Estimates anonymous dirty-page RAM required to QLoRA fine-tune any supported [`CpuModel`].
pub fn estimate_cpu_qlora_dirty_bytes(
    model: &CpuModel<'_>,
    max_seq: usize,
    rank: usize,
    targets: &LoraTargets,
    ckpt_mode: CheckpointMode,
) -> u64 {
    match model {
        CpuModel::Llama(m) => estimate_qlora_dirty_bytes(m, max_seq, rank, targets, ckpt_mode),
        CpuModel::Qwen35(m) => {
            estimate_qwen35_qlora_dirty_bytes(m, max_seq, rank, targets, ckpt_mode)
        }
        CpuModel::Gemma4(m) => {
            estimate_gemma4_qlora_dirty_bytes(m, max_seq, rank, targets, ckpt_mode)
        }
        CpuModel::Lfm2(m) => estimate_lfm2_qlora_dirty_bytes(m, max_seq, rank, targets, ckpt_mode),
        CpuModel::Mamba2(m) => {
            estimate_mamba2_qlora_dirty_bytes(m, max_seq, rank, targets, ckpt_mode)
        }
        CpuModel::Inkling2(m) => {
            let c = &m.cfg;
            let max_blks = c.max_depth_blocks();
            let visit_ckpts = c.n_layers * max_seq * c.n_embd * (1 + max_blks) * 4;
            let work = (max_seq * c.n_embd * 48 + 16 * c.vocab_padded) * 4;
            let param_est = c.n_layers_phys * (rank * 10 + 256) * c.n_embd * 16;
            (visit_ckpts + work + param_est) as u64
        }
        CpuModel::Qwen4Exp(m) => {
            let c = &m.cfg;
            ((max_seq * c.hc_dim() * 16 + c.vocab_size * 2) * 4) as u64
        }
    }
}

enum PolyTrainer<'a> {
    Llama(Box<LlamaTrainer<'a>>),
    Qwen35(Box<Qwen35Trainer<'a>>),
    Gemma4(Box<Gemma4Trainer<'a>>),
    Lfm2(Box<Lfm2Trainer<'a>>),
    Mamba2(Box<Mamba2Trainer<'a>>),
    Inkling2(Box<Inkling2Trainer<'a>>),
}

impl<'a> PolyTrainer<'a> {
    fn new(
        model: &'a CpuModel<'a>,
        max_seq: usize,
        max_rank: usize,
        ckpt_mode: CheckpointMode,
    ) -> Result<Self, TrainError> {
        match model {
            CpuModel::Llama(m) => Ok(Self::Llama(Box::new(LlamaTrainer::new(
                m, max_seq, max_rank, ckpt_mode,
            )))),
            CpuModel::Qwen35(m) => Ok(Self::Qwen35(Box::new(Qwen35Trainer::new(
                m, max_seq, max_rank, ckpt_mode,
            )))),
            CpuModel::Gemma4(m) => Ok(Self::Gemma4(Box::new(Gemma4Trainer::new(
                m, max_seq, max_rank, ckpt_mode,
            )))),
            CpuModel::Lfm2(m) => Ok(Self::Lfm2(Box::new(Lfm2Trainer::new(
                m, max_seq, max_rank, ckpt_mode,
            )))),
            CpuModel::Mamba2(m) => Ok(Self::Mamba2(Box::new(Mamba2Trainer::new(
                m, max_seq, max_rank, ckpt_mode,
            )))),
            CpuModel::Inkling2(m) => Ok(Self::Inkling2(Box::new(Inkling2Trainer::new(
                m, max_seq, max_rank,
            )))),
            CpuModel::Qwen4Exp(m) => Err(TrainError::InvalidConfig(format!(
                "QLoRA fine-tuning is not yet supported on architecture '{}'",
                m.cfg.arch
            ))),
        }
    }

    fn set_doc_offs(&mut self, offs: &[usize]) {
        match self {
            Self::Llama(t) => t.set_doc_offs(offs),
            Self::Qwen35(t) => t.set_doc_offs(offs),
            Self::Gemma4(t) => t.set_doc_offs(offs),
            Self::Lfm2(t) => t.set_doc_offs(offs),
            Self::Mamba2(t) => t.set_doc_offs(offs),
            Self::Inkling2(t) => t.set_doc_offs(offs),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_microbatch(
        &mut self,
        accel: Option<&mut (dyn LinearAccel + '_)>,
        pool: &ThreadPool,
        adapter: &LoraAdapter,
        grads: &mut LoraGradStore,
        tokens: &[u32],
        loss_mask: &[u8],
        grad_scale: f32,
    ) -> (f32, usize) {
        match self {
            Self::Llama(t) => t.forward_backward_microbatch_with_accel(
                accel, pool, adapter, grads, tokens, loss_mask, grad_scale,
            ),
            Self::Qwen35(t) => t.forward_backward_microbatch(
                accel, pool, adapter, grads, tokens, loss_mask, grad_scale,
            ),
            Self::Gemma4(t) => t.forward_backward_microbatch(
                accel, pool, adapter, grads, tokens, loss_mask, grad_scale,
            ),
            Self::Lfm2(t) => t.forward_backward_microbatch(
                accel, pool, adapter, grads, tokens, loss_mask, grad_scale,
            ),
            Self::Mamba2(t) => t.forward_backward_microbatch(
                accel, pool, adapter, grads, tokens, loss_mask, grad_scale,
            ),
            Self::Inkling2(t) => t
                .forward_backward_accum_with_accel(
                    pool, adapter, grads, tokens, loss_mask, grad_scale, accel,
                )
                .unwrap_or((0.0, 0)),
        }
    }

    fn forward_loss_sum(
        &mut self,
        accel: Option<&mut (dyn LinearAccel + '_)>,
        pool: &ThreadPool,
        loras: Option<&LoraSet>,
        tokens: &[u32],
        loss_mask: &[u8],
    ) -> (f64, usize) {
        match self {
            Self::Llama(t) => t.forward_loss_sum_with_accel(accel, pool, loras, tokens, loss_mask),
            Self::Qwen35(t) => t.forward_loss_sum_with_accel(accel, pool, loras, tokens, loss_mask),
            Self::Gemma4(t) => t.forward_loss_sum_with_accel(accel, pool, loras, tokens, loss_mask),
            Self::Lfm2(t) => t.forward_loss_sum_with_accel(accel, pool, loras, tokens, loss_mask),
            Self::Mamba2(t) => t.forward_loss_sum_with_accel(accel, pool, loras, tokens, loss_mask),
            Self::Inkling2(t) => {
                t.forward_loss_sum_with_accel(pool, loras, tokens, loss_mask, accel)
            }
        }
    }
}

fn eval_ppl_on_trainer(
    trainer: &mut PolyTrainer<'_>,
    mut accel: Option<&mut (dyn LinearAccel + '_)>,
    pool: &ThreadPool,
    dataset: &TrainDataset,
    loras: Option<&LoraSet>,
    max_seq: usize,
) -> (f64, f64, usize) {
    let mut nll_sum = 0.0f64;
    let mut total_sup = 0usize;
    for sample in &dataset.samples {
        let keep = sample.tokens.len().min(max_seq + 1);
        if keep < 2 {
            continue;
        }
        trainer.set_doc_offs(&sample.doc_offs);
        let (ls, ns) = trainer.forward_loss_sum(
            accel.as_deref_mut(),
            pool,
            loras,
            &sample.tokens[..keep],
            &sample.loss_mask[..keep],
        );
        nll_sum += ls;
        total_sup += ns;
    }
    trainer.set_doc_offs(&[]);
    if total_sup == 0 {
        return (0.0, 1.0, 0);
    }
    let nll = nll_sum / (total_sup as f64);
    (nll, nll.exp(), total_sup)
}

/// Evaluates exact token-weighted Cross-Entropy NLL and Perplexity (`exp(NLL)`) over `dataset`
/// with optional `LoraSet` and optional GPU `LinearAccel` (`ADR-029` `D1`: `tinymodel eval --ppl`).
pub fn eval_dataset_ppl(
    label: &str,
    model: &CpuModel<'_>,
    pool: &ThreadPool,
    dataset: &TrainDataset,
    loras: Option<&LoraSet>,
    max_seq: usize,
    accel: Option<&mut (dyn LinearAccel + '_)>,
) -> Result<PplEvalReport, TrainError> {
    let seq_cap = max_seq.max(2);
    let max_rank = loras
        .map(|ls| tm_lora::BoundLora::from_lora_set(ls).max_rank)
        .unwrap_or(1)
        .max(1);
    let mut trainer = PolyTrainer::new(model, seq_cap, max_rank, CheckpointMode::Fp16)?;
    let t0 = Instant::now();
    let (nll, ppl, sup_toks) =
        eval_ppl_on_trainer(&mut trainer, accel, pool, dataset, loras, seq_cap);
    Ok(PplEvalReport {
        label: label.to_string(),
        nll,
        perplexity: ppl,
        supervised_tokens: sup_toks,
        total_samples: dataset.samples.len(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

/// Polymorphic QLoRA fine-tuning loop across ALL 5 architectures (`llama`, `qwen3`, `qwen35`,
/// `gemma4`, `lfm2`, `mamba2`) with optional Metal / Vulkan / CUDA GPU linear acceleration (`accel`).
pub fn run_cpu_qlora_training<F>(
    model: &CpuModel<'_>,
    pool: &ThreadPool,
    dataset: &TrainDataset,
    cfg: &QloraConfig,
    accel: Option<&mut (dyn LinearAccel + '_)>,
    on_step: F,
) -> Result<(LoraAdapter, QloraTrainReport), TrainError>
where
    F: FnMut(&QloraStepMetrics) -> Result<(), TrainError>,
{
    run_cpu_qlora_training_ext(model, pool, dataset, None, cfg, accel, on_step, |_, _| {})
}

/// Extended QLoRA fine-tuning loop supporting `--epochs`, deterministic per-epoch shuffling,
/// packed document boundaries (`doc_offs`), periodic validation PPL (`val_dataset`), early stopping,
/// and automatic best-adapter retention (`ADR-029` `D1`).
#[allow(clippy::too_many_arguments)]
pub fn run_cpu_qlora_training_ext<F, V>(
    model: &CpuModel<'_>,
    pool: &ThreadPool,
    dataset: &TrainDataset,
    val_dataset: Option<&TrainDataset>,
    cfg: &QloraConfig,
    mut accel: Option<&mut (dyn LinearAccel + '_)>,
    mut on_step: F,
    mut on_val: V,
) -> Result<(LoraAdapter, QloraTrainReport), TrainError>
where
    F: FnMut(&QloraStepMetrics) -> Result<(), TrainError>,
    V: FnMut(usize, &PplEvalReport),
{
    let grad_accum = cfg.grad_accum.max(1);
    let n_samples = dataset.samples.len();
    if n_samples == 0 {
        return Err(TrainError::InvalidConfig(
            "empty training dataset".to_string(),
        ));
    }
    let total_planned_steps = if let Some(ep) = cfg.epochs {
        if ep == 0 {
            return Err(TrainError::InvalidConfig(
                "--epochs must be >= 1".to_string(),
            ));
        }
        (ep.saturating_mul(n_samples)).div_ceil(grad_accum).max(1)
    } else {
        if cfg.steps == 0 {
            return Err(TrainError::InvalidConfig("steps must be >= 1".to_string()));
        }
        cfg.steps
    };
    let max_seq = cfg.seq_len.max(2);

    let est_bytes =
        estimate_cpu_qlora_dirty_bytes(model, max_seq, cfg.rank, &cfg.targets, cfg.checkpoint_mode);
    check_training_memory_budget(est_bytes)?;

    let (mut adapter, mut opt) = if let Some(ref resume_p) = cfg.resume_ckpt {
        load_train_checkpoint(resume_p, cfg.optim)?
    } else if let Some(ref init_p) = cfg.init_adapter_path {
        let ad = LoraAdapter::open(init_p)?;
        let op = AdamW::new(&ad, cfg.optim);
        (ad, op)
    } else {
        let ad = match (model, cfg.moe_adapter.as_ref()) {
            (CpuModel::Inkling2(m), Some(mc)) => init_lora_adapter_inkling2(
                m,
                pool,
                cfg.rank,
                cfg.alpha,
                mc,
                Some(dataset),
                cfg.seed,
            )?,
            (CpuModel::Inkling2(m), None) => {
                let default_mc = MoeAdapterConfig::default();
                init_lora_adapter_inkling2(
                    m,
                    pool,
                    cfg.rank,
                    cfg.alpha,
                    &default_mc,
                    Some(dataset),
                    cfg.seed,
                )?
            }
            (CpuModel::Qwen35(m), Some(mc)) => {
                init_lora_adapter_qwen35_moe(m, cfg.rank, cfg.alpha, &cfg.targets, mc, cfg.seed)?
            }
            _ => {
                init_lora_adapter_for_cpu_model(model, cfg.rank, cfg.alpha, &cfg.targets, cfg.seed)?
            }
        };
        let op = AdamW::new(&ad, cfg.optim);
        (ad, op)
    };

    let max_rank = adapter
        .pairs
        .values()
        .map(|p| p.rank)
        .max()
        .unwrap_or(cfg.rank);
    let mut grads = LoraGradStore::from_adapter(&adapter);
    let trainable_params = grads.total_trainable_params();
    let mut trainer = PolyTrainer::new(model, max_seq, max_rank, cfg.checkpoint_mode)?;

    let do_shuffle = cfg.shuffle || cfg.epochs.is_some();
    let build_epoch_order = |epoch_idx: usize| -> Vec<usize> {
        let mut ord: Vec<usize> = (0..n_samples).collect();
        if do_shuffle && ord.len() > 1 {
            let mut rng =
                SplitMix64::new(cfg.seed ^ (epoch_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for i in (1..ord.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                ord.swap(i, j);
            }
        }
        ord
    };

    let eval_every = if val_dataset.is_some() {
        if cfg.eval_every > 0 {
            cfg.eval_every
        } else {
            (total_planned_steps / 5).clamp(1, 50)
        }
    } else {
        0
    };

    let t_total = Instant::now();
    let start_step = opt.step as usize;
    let mut sample_cursor = start_step * grad_accum;
    let mut cur_epoch = sample_cursor / n_samples;
    let mut epoch_order = build_epoch_order(cur_epoch);

    let mut init_val_ppl = None;
    let mut best_val_nll = f64::INFINITY;
    let mut best_val_ppl = None;
    let mut final_val_ppl = None;
    let mut best_step = start_step;
    let mut best_adapter: Option<LoraAdapter> = None;
    let mut bad_evals = 0usize;
    let mut early_stopped = false;
    let mut last_eval_step = usize::MAX;

    if let Some(vds) = val_dataset {
        let t_v = Instant::now();
        let mut lset = LoraSet::new();
        lset.push(adapter.clone(), 1.0);
        let (vnll, vppl, vsup) = eval_ppl_on_trainer(
            &mut trainer,
            accel.as_deref_mut(),
            pool,
            vds,
            Some(&lset),
            max_seq,
        );
        let vrep = PplEvalReport {
            label: "val".to_string(),
            nll: vnll,
            perplexity: vppl,
            supervised_tokens: vsup,
            total_samples: vds.samples.len(),
            elapsed_sec: t_v.elapsed().as_secs_f64(),
        };
        init_val_ppl = Some(vppl);
        best_val_nll = vnll;
        best_val_ppl = Some(vppl);
        final_val_ppl = Some(vppl);
        if cfg.save_best {
            best_adapter = Some(adapter.clone());
        }
        on_val(start_step, &vrep);
        last_eval_step = start_step;
    }

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut min_loss = f32::INFINITY;
    let mut total_toks = 0usize;
    let mut sup_toks = 0usize;
    let mut executed_steps = 0usize;

    let end_step = cfg
        .stop_at_step
        .unwrap_or(total_planned_steps)
        .min(total_planned_steps);
    for step in start_step..end_step {
        let t_step = Instant::now();
        grads.zero_grad();
        let micro_scale = 1.0f32 / (grad_accum as f32);

        let mut step_loss_sum = 0.0f64;
        let mut step_sup = 0usize;
        let mut step_toks = 0usize;

        for _ in 0..grad_accum {
            let ep = sample_cursor / n_samples;
            if ep != cur_epoch {
                cur_epoch = ep;
                epoch_order = build_epoch_order(cur_epoch);
            }
            let s_idx = epoch_order[sample_cursor % n_samples];
            let sample = &dataset.samples[s_idx];
            sample_cursor += 1;
            let keep = sample.tokens.len().min(max_seq + 1);
            trainer.set_doc_offs(&sample.doc_offs);
            let (l, n_sup) = trainer.step_microbatch(
                accel.as_deref_mut(),
                pool,
                &adapter,
                &mut grads,
                &sample.tokens[..keep],
                &sample.loss_mask[..keep],
                micro_scale,
            );
            step_loss_sum += (l as f64) * (micro_scale as f64);
            step_sup += n_sup;
            step_toks += keep - 1;
        }
        trainer.set_doc_offs(&[]);

        let g_norm = grads.clip_grad_norm(cfg.optim.max_grad_norm);
        let cur_lr = lr_at_step(
            step,
            total_planned_steps,
            cfg.warmup_steps,
            cfg.optim.lr,
            0.1,
        );
        opt.step_update(&mut adapter, &grads, cur_lr);

        let step_loss = step_loss_sum as f32;
        if step == start_step {
            initial_loss = step_loss;
        }
        final_loss = step_loss;
        if step_loss < min_loss {
            min_loss = step_loss;
        }
        total_toks += step_toks;
        sup_toks += step_sup;
        executed_steps += 1;

        if cfg.save_every > 0
            && (step + 1).is_multiple_of(cfg.save_every)
            && let Some(ref ckpt_p) = cfg.ckpt_path
        {
            save_train_checkpoint(ckpt_p, &adapter, &opt)?;
        }

        let metrics = QloraStepMetrics {
            step: step + 1,
            loss: step_loss,
            lr: cur_lr,
            grad_norm: g_norm,
            supervised_tokens: step_sup,
            total_tokens: step_toks,
            step_ms: t_step.elapsed().as_secs_f64() * 1e3,
        };
        on_step(&metrics)?;

        if eval_every > 0
            && (step + 1).is_multiple_of(eval_every)
            && let Some(vds) = val_dataset
        {
            let t_v = Instant::now();
            let mut lset = LoraSet::new();
            lset.push(adapter.clone(), 1.0);
            let (vnll, vppl, vsup) = eval_ppl_on_trainer(
                &mut trainer,
                accel.as_deref_mut(),
                pool,
                vds,
                Some(&lset),
                max_seq,
            );
            let vrep = PplEvalReport {
                label: "val".to_string(),
                nll: vnll,
                perplexity: vppl,
                supervised_tokens: vsup,
                total_samples: vds.samples.len(),
                elapsed_sec: t_v.elapsed().as_secs_f64(),
            };
            final_val_ppl = Some(vppl);
            last_eval_step = step + 1;
            if vnll + 1e-5 < best_val_nll {
                best_val_nll = vnll;
                best_val_ppl = Some(vppl);
                best_step = step + 1;
                bad_evals = 0;
                if cfg.save_best {
                    best_adapter = Some(adapter.clone());
                }
            } else {
                bad_evals += 1;
            }
            on_val(step + 1, &vrep);

            if cfg.early_stop_patience > 0 && bad_evals >= cfg.early_stop_patience {
                early_stopped = true;
                break;
            }
        }
    }

    let final_step_num = start_step + executed_steps;
    if let Some(vds) = val_dataset
        && last_eval_step != final_step_num
        && executed_steps > 0
    {
        let t_v = Instant::now();
        let mut lset = LoraSet::new();
        lset.push(adapter.clone(), 1.0);
        let (vnll, vppl, vsup) =
            eval_ppl_on_trainer(&mut trainer, accel, pool, vds, Some(&lset), max_seq);
        let vrep = PplEvalReport {
            label: "val".to_string(),
            nll: vnll,
            perplexity: vppl,
            supervised_tokens: vsup,
            total_samples: vds.samples.len(),
            elapsed_sec: t_v.elapsed().as_secs_f64(),
        };
        final_val_ppl = Some(vppl);
        if vnll + 1e-5 < best_val_nll {
            best_val_ppl = Some(vppl);
            best_step = final_step_num;
            if cfg.save_best {
                best_adapter = Some(adapter.clone());
            }
        }
        on_val(final_step_num, &vrep);
    }

    if let Some(ref ckpt_p) = cfg.ckpt_path {
        save_train_checkpoint(ckpt_p, &adapter, &opt)?;
    }

    let chosen_adapter = if cfg.save_best {
        best_adapter.unwrap_or(adapter)
    } else {
        adapter
    };
    if val_dataset.is_none() {
        best_step = final_step_num;
    }

    let report = QloraTrainReport {
        initial_loss,
        final_loss,
        min_loss,
        init_val_ppl,
        best_val_ppl,
        final_val_ppl,
        best_step,
        early_stopped,
        total_steps: executed_steps,
        total_tokens: total_toks,
        supervised_tokens: sup_toks,
        trainable_params,
        estimated_dirty_bytes: est_bytes,
        elapsed_sec: t_total.elapsed().as_secs_f64(),
    };
    Ok((chosen_adapter, report))
}
