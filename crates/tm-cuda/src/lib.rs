//! NVIDIA CUDA GPU backend for `tinymodel` (`libcuda` Driver API + MMVQ `__dp4a` / `wmma` Tensor Core kernels).
//!
//! All `unsafe` CUDA Driver FFI calls live in `driver.rs` and `kernels.rs` with explicit `// SAFETY:`
//! comments (`AGENTS.md` Rule #2). Every kernel launch validates block dimensions and dynamic shared
//! memory against the device's hardware limits before calling `cuLaunchKernel`.

pub mod driver;
pub mod hy4_runner;
pub mod inkling2_runner;
pub mod kernels;
pub mod llama_runner;
pub mod qwen35_runner;
pub mod qwen4exp_runner;
pub mod train_accel;

pub use driver::{
    CUdeviceptr, CudaBuffer, CudaContext, CudaDeviceInfo, CudaEvent, CudaHostMappedArena,
    CudaHostRegistered, CudaPinnedBuffer,
};
pub use hy4_runner::Hy4CudaRunner;
pub use inkling2_runner::{
    CudaHostMoeFn, CudaHostMoeWindowFn, DFlashCudaRunner, Inkling2CudaRunner,
    MAX_INKLING2_CUDA_SPEC_WINDOW,
};
pub use kernels::{BLOCK_Q8_1_BYTES, CudaKernels, CudaMat, MMVQ_MAX_TOK, dtype_cuda_tag};
pub use llama_runner::{
    CudaProfileReport, CudaStageStat, HybridMissStatsSnapshot, LlamaCudaRunner, Tier3StatsSnapshot,
    set_hybrid_cpu_miss_override,
};
pub use qwen4exp_runner::Qwen4ExpCudaRunner;
pub use qwen35_runner::Qwen35CudaRunner;
pub use train_accel::{CudaGpuAccel, DEFAULT_CUDA_MIN_MACS};

use thiserror::Error;
use tm_core::KvType;

/// Errors raised by the CUDA GPU backend.
#[derive(Debug, Error)]
pub enum CudaError {
    #[error("failed to load NVIDIA CUDA driver (libcuda): {0}")]
    DriverLoad(String),
    #[error("CUDA call '{call}' failed: {detail}")]
    DriverCall { call: &'static str, detail: String },
    #[error("no NVIDIA CUDA GPU device found")]
    NoDevice,
    #[error("CUDA device '{0}' not found")]
    DeviceNotFound(String),
    #[error("CUDA thread block size {requested} exceeds device limit ({limit}) for '{kernel}'")]
    BlockTooLarge {
        kernel: &'static str,
        requested: u32,
        limit: u32,
    },
    #[error("CUDA shared memory {requested} B exceeds device limit ({limit} B) for '{kernel}'")]
    SharedMemTooLarge {
        kernel: &'static str,
        requested: u32,
        limit: u32,
    },
    #[error(
        "model requires {needed_mib:.1} MiB of CUDA VRAM (max_ctx={max_ctx}), exceeding free VRAM {free_mib:.1} MiB on '{device}'"
    )]
    OutOfDeviceMemory {
        needed_mib: f64,
        free_mib: f64,
        max_ctx: usize,
        device: String,
    },
    #[error("invalid dimensions: {0}")]
    InvalidDimensions(String),
    #[error("GGUF error: {0}")]
    Gguf(#[from] tm_gguf::GgufError),
    #[error("model error: {0}")]
    Model(#[from] tm_models::ModelError),
    #[error("LoRA error: {0}")]
    Lora(#[from] tm_lora::LoraError),
    #[error("unsupported CUDA weight dtype {0:?}")]
    UnsupportedDType(tm_core::DType),
    #[error("unsupported CUDA model architecture '{0}'")]
    UnsupportedArch(String),
}

/// Unified NVIDIA CUDA GPU runner dispatching across supported model families.
#[allow(clippy::large_enum_variant)]
pub enum CudaRunner {
    Llama(LlamaCudaRunner),
    Qwen35(Qwen35CudaRunner),
    Qwen4Exp(Qwen4ExpCudaRunner),
    Inkling2(Inkling2CudaRunner),
    Hy4(Box<Hy4CudaRunner>),
}

impl CudaRunner {
    pub fn from_gguf(gguf: &tm_gguf::GgufFile, max_ctx: usize) -> Result<Self, CudaError> {
        Self::from_gguf_with_kv_type(gguf, max_ctx, KvType::F16)
    }

    pub fn from_strata(
        model_path: &std::path::Path,
        engram_path: Option<&std::path::Path>,
        max_ctx: usize,
    ) -> Result<(Self, String), CudaError> {
        let (r, tok_json) = Hy4CudaRunner::from_strata(model_path, engram_path, max_ctx)?;
        Ok((CudaRunner::Hy4(Box::new(r)), tok_json))
    }

    pub fn from_gguf_with_kv_type(
        gguf: &tm_gguf::GgufFile,
        max_ctx: usize,
        kv_type: KvType,
    ) -> Result<Self, CudaError> {
        Self::from_gguf_with_draft_reserve(gguf, max_ctx, kv_type, 0)
    }

    pub fn from_gguf_with_draft_reserve(
        gguf: &tm_gguf::GgufFile,
        max_ctx: usize,
        kv_type: KvType,
        draft_reserve_bytes: usize,
    ) -> Result<Self, CudaError> {
        Self::from_gguf_with_options(
            gguf,
            max_ctx,
            kv_type,
            draft_reserve_bytes,
            draft_reserve_bytes > 0,
        )
    }

    pub fn from_gguf_with_options(
        gguf: &tm_gguf::GgufFile,
        max_ctx: usize,
        kv_type: KvType,
        draft_reserve_bytes: usize,
        want_spec: bool,
    ) -> Result<Self, CudaError> {
        let arch = gguf.req_str("general.architecture")?;
        match arch {
            "llama" | "qwen2" | "qwen3" | "smollm3" | "phi3" | "mistral" | "mistral3" | "olmo2"
            | "olmo3" | "granite" | "exaone" | "olmoe" | "granitemoe" | "qwen2moe" | "qwen3moe"
            | "bailingmoe2" => Ok(CudaRunner::Llama(LlamaCudaRunner::from_gguf_with_kv_type(
                gguf, max_ctx, kv_type,
            )?)),
            "qwen35" | "qwen35moe" => Ok(CudaRunner::Qwen35(
                Qwen35CudaRunner::from_gguf_with_kv_type(gguf, max_ctx, kv_type)?,
            )),
            "qwen4exp" => Ok(CudaRunner::Qwen4Exp(
                Qwen4ExpCudaRunner::from_gguf_with_options(gguf, max_ctx, kv_type, want_spec)?,
            )),
            "inkling2" | "inkling2_loop" => Ok(CudaRunner::Inkling2(
                Inkling2CudaRunner::from_gguf_with_draft_reserve(
                    gguf,
                    max_ctx,
                    kv_type,
                    draft_reserve_bytes,
                )?,
            )),
            other => Err(CudaError::UnsupportedArch(other.to_string())),
        }
    }

    pub fn arch(&self) -> &str {
        match self {
            CudaRunner::Llama(r) => &r.cfg.arch,
            CudaRunner::Qwen35(r) => &r.cfg.arch,
            CudaRunner::Qwen4Exp(r) => &r.cfg.arch,
            CudaRunner::Inkling2(r) => &r.cfg.arch,
            CudaRunner::Hy4(r) => &r.cfg.arch,
        }
    }

    pub fn device_info(&self) -> &CudaDeviceInfo {
        match self {
            CudaRunner::Llama(r) => r.ctx.info(),
            CudaRunner::Qwen35(r) => r.ctx.info(),
            CudaRunner::Qwen4Exp(r) => r.ctx.info(),
            CudaRunner::Inkling2(r) => r.ctx.info(),
            CudaRunner::Hy4(r) => r.ctx.info(),
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_info().name
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            CudaRunner::Llama(r) => r.cfg.vocab_size,
            CudaRunner::Qwen35(r) => r.cfg.vocab_size,
            CudaRunner::Qwen4Exp(r) => r.cfg.vocab_size,
            CudaRunner::Inkling2(r) => r.cfg.vocab_size,
            CudaRunner::Hy4(r) => r.cfg.vocab_size,
        }
    }

    pub fn n_layers(&self) -> usize {
        match self {
            CudaRunner::Llama(r) => r.cfg.n_layers,
            CudaRunner::Qwen35(r) => r.cfg.n_layers,
            CudaRunner::Qwen4Exp(r) => r.cfg.n_layers,
            CudaRunner::Inkling2(r) => r.cfg.n_layers,
            CudaRunner::Hy4(r) => r.cfg.n_layers,
        }
    }

    pub fn n_embd(&self) -> usize {
        match self {
            CudaRunner::Llama(r) => r.cfg.n_embd,
            CudaRunner::Qwen35(r) => r.cfg.n_embd,
            CudaRunner::Qwen4Exp(r) => r.cfg.n_embd,
            CudaRunner::Inkling2(r) => r.cfg.n_embd,
            CudaRunner::Hy4(r) => r.cfg.n_embd,
        }
    }

    pub fn vram_allocated_bytes(&self) -> usize {
        match self {
            CudaRunner::Llama(r) => r.vram_bytes,
            CudaRunner::Qwen35(r) => r.vram_bytes,
            CudaRunner::Qwen4Exp(r) => r.vram_bytes,
            CudaRunner::Inkling2(r) => r.vram_bytes,
            CudaRunner::Hy4(r) => r.vram_bytes,
        }
    }

    pub fn active_decode_bytes_override(&self) -> Option<u64> {
        match self {
            CudaRunner::Hy4(r) => Some(r.active_decode_bytes as u64),
            _ => None,
        }
    }

    pub fn bos_eos_ids(&self) -> Option<(u32, u32)> {
        match self {
            CudaRunner::Hy4(r) => Some((r.cfg.bos_id, r.cfg.eos_id)),
            _ => None,
        }
    }

    pub fn host_offloaded_moe_layers(&self) -> usize {
        match self {
            CudaRunner::Llama(r) => r.host_offloaded_moe_layers,
            CudaRunner::Qwen35(r) => r.host_offloaded_moe_layers,
            CudaRunner::Qwen4Exp(r) => r.host_offloaded_moe_layers,
            CudaRunner::Inkling2(r) => r.host_offloaded_moe_layers,
            _ => 0,
        }
    }

    pub fn weights_mode_override(&self) -> Option<String> {
        match self {
            CudaRunner::Qwen4Exp(r)
                if r.disk_offloaded_moe_layers > 0 || r.hybrid_miss_stats().is_some() =>
            {
                Some(r.weights_mode_summary())
            }
            _ => None,
        }
    }

    pub fn tier3_stats(&self) -> Option<Tier3StatsSnapshot> {
        match self {
            CudaRunner::Qwen4Exp(r) => r.tier3_stats(),
            _ => None,
        }
    }

    pub fn hybrid_miss_stats(&self) -> Option<HybridMissStatsSnapshot> {
        match self {
            CudaRunner::Qwen4Exp(r) => r.hybrid_miss_stats(),
            _ => None,
        }
    }

    pub fn builtin_spec_name(&self) -> Option<&'static str> {
        match self {
            CudaRunner::Qwen35(r) if r.has_dflash() => Some("dflash"),
            CudaRunner::Qwen35(r) if r.has_builtin_mtp() => Some("mtp"),
            CudaRunner::Qwen4Exp(r) if r.has_builtin_mtp() => Some("mtp"),
            CudaRunner::Hy4(r) if r.has_builtin_dfly2() => Some("dfly2"),
            _ => None,
        }
    }

    pub fn attach_dflash_gguf(&mut self, df_gguf: &tm_gguf::GgufFile) -> Result<(), CudaError> {
        match self {
            CudaRunner::Qwen35(r) => r.attach_dflash_gguf(df_gguf),
            _ => Err(CudaError::UnsupportedArch(format!(
                "external -md dflash attachment is not supported for architecture '{}'",
                self.arch()
            ))),
        }
    }

    pub fn attach_mtp_gguf(&mut self, mtp_gguf: &tm_gguf::GgufFile) -> Result<(), CudaError> {
        match self {
            CudaRunner::Qwen4Exp(r) => r.attach_mtp_gguf(mtp_gguf),
            _ => Err(CudaError::UnsupportedArch(format!(
                "external --mtp GGUF attachment is not supported for architecture '{}'",
                self.arch()
            ))),
        }
    }

    pub fn try_attach_builtin_nextn(
        &mut self,
        main_gguf: &tm_gguf::GgufFile,
    ) -> Result<bool, CudaError> {
        match self {
            CudaRunner::Qwen4Exp(r) => r.try_attach_builtin_nextn(main_gguf),
            _ => Ok(false),
        }
    }

    pub fn bind_lora(
        &mut self,
        base_gguf: &tm_gguf::GgufFile,
        loras: &tm_lora::LoraSet,
    ) -> Result<(), CudaError> {
        if loras.is_empty() {
            return Ok(());
        }
        match self {
            CudaRunner::Inkling2(r) => r.bind_lora(base_gguf, loras),
            _ => Err(CudaError::UnsupportedArch(format!(
                "CUDA --lora dynamic adapter binding is currently supported on Inkling-2 (got '{}'); use CPU or lora-merge",
                self.arch()
            ))),
        }
    }

    /// Runs a greedy speculative step using a built-in GPU draft head (`nextn` MTP or `DFly2`),
    /// writing `1 + accepted` committed tokens into `out_committed` and returning `(drafted, accepted)`.
    pub fn spec_step_builtin_greedy(
        &mut self,
        x_tok: u32,
        pos: usize,
        draft_k: usize,
        out_committed: &mut Vec<u32>,
    ) -> Result<(usize, usize), CudaError> {
        match self {
            CudaRunner::Qwen35(r) if r.has_dflash() => {
                r.spec_step_dflash_greedy(x_tok, pos, draft_k, out_committed)
            }
            CudaRunner::Qwen35(r) if r.has_builtin_mtp() => {
                r.spec_step_mtp_greedy(x_tok, pos, draft_k, out_committed)
            }
            CudaRunner::Qwen4Exp(r) if r.has_builtin_mtp() => {
                r.spec_step_mtp_greedy(x_tok, pos, draft_k, out_committed)
            }
            CudaRunner::Hy4(r) if r.has_builtin_dfly2() => {
                r.spec_step_dfly2_greedy(x_tok, pos, draft_k, 0.25, out_committed)
            }
            _ => {
                let next = self.forward_token_greedy(x_tok, pos)?;
                out_committed.clear();
                out_committed.push(next);
                Ok((0, 0))
            }
        }
    }

    /// Verifies `[x_tok, drafts...]` greedily on the target model, writing `1 + accepted` committed
    /// tokens into `out_committed` and returning `(drafted, accepted)`.
    pub fn verify_window_greedy(
        &mut self,
        x_tok: u32,
        drafts: &[u32],
        pos: usize,
        out_committed: &mut Vec<u32>,
    ) -> Result<(usize, usize), CudaError> {
        if drafts.is_empty() {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((0, 0));
        }
        match self {
            CudaRunner::Llama(r) => {
                let (_c, acc) = r.verify_window_greedy(x_tok, drafts, pos, out_committed)?;
                let eff_d = drafts.len().min(tm_models::MAX_SPEC_WINDOW);
                Ok((eff_d, acc))
            }
            CudaRunner::Qwen35(r) => {
                let (_c, acc) = r.verify_window_greedy(x_tok, drafts, pos, out_committed)?;
                let eff_d = drafts.len().min(tm_models::MAX_SPEC_WINDOW);
                Ok((eff_d, acc))
            }
            CudaRunner::Qwen4Exp(r) => {
                let (_c, acc) = r.verify_window_greedy(x_tok, drafts, pos, out_committed)?;
                let eff_d = drafts.len().min(tm_models::MAX_SPEC_WINDOW);
                Ok((eff_d, acc))
            }
            CudaRunner::Hy4(r) => {
                let (_c, acc) = r.verify_window_greedy(x_tok, drafts, pos, out_committed)?;
                let eff_d = drafts.len().min(tm_models::MAX_SPEC_WINDOW);
                Ok((eff_d, acc))
            }
            CudaRunner::Inkling2(r) => {
                let next = r.forward_token_greedy(x_tok, pos)?;
                out_committed.clear();
                out_committed.push(next);
                Ok((0, 0))
            }
        }
    }

    pub fn reset_state(&mut self) -> Result<(), CudaError> {
        match self {
            CudaRunner::Llama(r) => r.reset_state(),
            CudaRunner::Qwen35(r) => r.reset_state(),
            CudaRunner::Qwen4Exp(r) => r.reset_state(),
            CudaRunner::Inkling2(r) => r.reset_state(),
            CudaRunner::Hy4(r) => r.reset_state(),
        }
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<&[f32], CudaError> {
        match self {
            CudaRunner::Llama(r) => r.forward_token(token_id, pos, compute_logits),
            CudaRunner::Qwen35(r) => r.forward_token(token_id, pos, compute_logits),
            CudaRunner::Qwen4Exp(r) => r.forward_token(token_id, pos, compute_logits),
            CudaRunner::Inkling2(r) => r.forward_token(token_id, pos, compute_logits),
            CudaRunner::Hy4(r) => r.forward_token(token_id, pos, compute_logits),
        }
    }

    pub fn forward_token_greedy(&mut self, token_id: u32, pos: usize) -> Result<u32, CudaError> {
        match self {
            CudaRunner::Llama(r) => r.forward_token_greedy(token_id, pos),
            CudaRunner::Qwen35(r) => r.forward_token_greedy(token_id, pos),
            CudaRunner::Qwen4Exp(r) => r.forward_token_greedy(token_id, pos),
            CudaRunner::Inkling2(r) => r.forward_token_greedy(token_id, pos),
            CudaRunner::Hy4(r) => r.forward_token_greedy(token_id, pos),
        }
    }

    pub fn forward_batch(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<&[f32], CudaError> {
        match self {
            CudaRunner::Llama(r) => r.forward_batch(token_ids, start_pos, compute_last_logits),
            CudaRunner::Qwen35(r) => r.forward_batch(token_ids, start_pos, compute_last_logits),
            CudaRunner::Qwen4Exp(r) => r.forward_batch(token_ids, start_pos, compute_last_logits),
            CudaRunner::Inkling2(r) => r.forward_batch(token_ids, start_pos, compute_last_logits),
            CudaRunner::Hy4(r) => r.forward_batch(token_ids, start_pos, compute_last_logits),
        }
    }

    pub fn forward_embed(
        &mut self,
        embed: &[f32],
        pos: usize,
        compute_logits: bool,
    ) -> Result<&[f32], CudaError> {
        match self {
            CudaRunner::Llama(r) => r.forward_embed(embed, pos, compute_logits),
            CudaRunner::Qwen35(r) => r.forward_embed(embed, pos, compute_logits),
            CudaRunner::Qwen4Exp(r) => r.forward_embed(embed, pos, compute_logits),
            CudaRunner::Inkling2(r) => r.forward_embed(embed, pos, compute_logits),
            CudaRunner::Hy4(r) => r.forward_embed(embed, pos, compute_logits),
        }
    }

    /// Evaluates `n_tokens` contiguous pre-projected embeddings (`[n_tokens, n_embd]`) starting
    /// at `start_pos`, using batched GEMM waves on `Qwen4Exp` and sequential `forward_embed`
    /// fallback on other architectures (`ADR-051`).
    pub fn forward_embed_batch(
        &mut self,
        embeds: &[f32],
        n_tokens: usize,
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if let CudaRunner::Qwen4Exp(r) = self {
            return r.forward_embed_batch(embeds, n_tokens, start_pos, compute_last_logits);
        }
        if n_tokens == 0 {
            return self.forward_batch(&[], start_pos, false);
        }
        let d = self.n_embd();
        let expected_len = n_tokens.checked_mul(d).ok_or_else(|| {
            CudaError::InvalidDimensions("embed batch length overflow".to_string())
        })?;
        if embeds.len() != expected_len {
            return Err(CudaError::InvalidDimensions(format!(
                "invalid embed batch len {} (expected {expected_len} for {n_tokens}x{d})",
                embeds.len()
            )));
        }
        for i in 0..(n_tokens - 1) {
            let _ = self.forward_embed(&embeds[i * d..(i + 1) * d], start_pos + i, false)?;
        }
        let last = n_tokens - 1;
        self.forward_embed(
            &embeds[last * d..(last + 1) * d],
            start_pos + last,
            compute_last_logits,
        )
    }

    pub fn profile(
        &mut self,
        n_runs: usize,
        ctx_pos: usize,
    ) -> Result<CudaProfileReport, CudaError> {
        match self {
            CudaRunner::Llama(r) => r.profile(n_runs, ctx_pos),
            CudaRunner::Qwen35(r) => r.profile(n_runs, ctx_pos),
            CudaRunner::Qwen4Exp(r) => r.profile(n_runs, ctx_pos),
            CudaRunner::Inkling2(r) => r.profile(n_runs, ctx_pos),
            CudaRunner::Hy4(r) => r.profile(n_runs, ctx_pos),
        }
    }
}
