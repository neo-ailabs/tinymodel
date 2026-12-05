#![forbid(unsafe_code)]

//! Unified CPU inference `Session`, polymorphic model/state dispatch across all supported
//! architectures (`llama`, `qwen3`, `qwen35`, `gemma4`, `lfm2`), `Q8_0` KV cache (`F-14`),
//! speculative decoding (`F-12`, `ADR-005`), and LRU `PrefixCache` (`F-13`).

pub mod holdback;
pub mod persist;
pub mod prefix_cache;
pub mod spec;

use std::path::Path;
use std::time::Instant;

pub use tm_core::KvType;
use tm_cpu::{KernelTable, ThreadPool, active_kernels};
use tm_gguf::GgufFile;
pub use tm_lora::{LoraAdapter, LoraError, LoraMergeOptions, LoraMergeReport, LoraSet};
use tm_models::{
    Gemma4Model, Gemma4State, Inkling2Model, Inkling2State, LayerState, Lfm2Model, Lfm2State,
    LlamaModel, LlamaState, MAX_SPEC_WINDOW, Mamba2Model, Mamba2State, ModelError, Qwen4ExpModel,
    Qwen4ExpState, Qwen35Model, Qwen35State, SpecVerifyBuf, argmax,
};
pub use tm_models::{
    PreprocessedImage, RgbImage, VisionConfig, VisionEmbeddings, VisionModel, VisionProjectorType,
};

pub use holdback::{HoldbackStep, StopHoldback, utf8_safe_emit_len};
pub use persist::SessionPersistError;
pub use prefix_cache::{CachedLayer, PrefixCache};
pub use spec::{
    DraftChoice, LinearMtpHead, MAX_DRAFT_TOKENS, MIN_NET_GAIN_THRESHOLD, MtpDrafter,
    SpecController, SpecMode, SpecStats, SuffixDrafter,
};
pub use tm_models::{
    DEFAULT_KV_PAGE_SIZE, LlamaPagedScratch, PagedDecodeItem, PagedKvPool, PagedKvStats,
    PagedPrefillReport, SeqPageTable,
};

/// Returns `true` if any logit is `NaN` or `±Inf` (`ARCHITECTURE.md` §6: cache must be purged).
#[inline]
pub fn has_non_finite_logits(logits: &[f32]) -> bool {
    !logits.iter().all(|v| v.is_finite())
}

/// A contiguous text or vision segment in a multimodal prompt (`ADR-019`).
pub enum MultimodalChunk<'a> {
    Tokens(&'a [u32]),
    Image(&'a VisionEmbeddings),
}

/// Staged multimodal image encoding (`ADR-019`):
/// memory-maps `mmproj_path`, runs the Vision Encoder + Projector on `image`, and **immediately
/// drops** the `mmproj` mmap and `VisionModel` before returning so zero vision weights stay
/// resident during LLM decoding.
pub fn encode_image_staged(
    mmproj_path: &Path,
    image: &RgbImage,
    pool: &ThreadPool,
    kt: &KernelTable,
) -> Result<VisionEmbeddings, ModelError> {
    let gguf = GgufFile::open(mmproj_path)?;
    let vision = VisionModel::from_gguf(&gguf)?;
    let pre = image.preprocess(&vision.cfg);
    vision.encode(&pre, pool, kt)
}

/// Unified CPU model wrapper supporting all `tinymodel` architectures.
#[allow(clippy::large_enum_variant)]
pub enum CpuModel<'a> {
    Llama(LlamaModel<'a>),
    Qwen35(Qwen35Model<'a>),
    Qwen4Exp(Box<Qwen4ExpModel<'a>>),
    Gemma4(Gemma4Model<'a>),
    Lfm2(Lfm2Model<'a>),
    Mamba2(Mamba2Model<'a>),
    Inkling2(Box<Inkling2Model<'a>>),
}

/// Unified pre-allocated inference state matching `CpuModel`.
#[allow(clippy::large_enum_variant)]
pub enum CpuState {
    Llama(LlamaState),
    Qwen35(Qwen35State),
    Qwen4Exp(Box<Qwen4ExpState>),
    Gemma4(Gemma4State),
    Lfm2(Lfm2State),
    Mamba2(Mamba2State),
    Inkling2(Box<Inkling2State>),
}

impl<'a> CpuModel<'a> {
    /// Loads and validates any supported GGUF model (`llama`, `qwen2`, `qwen3`, `smollm3`, `phi3`, `mistral`, `mistral3`, `olmo2`, `olmo3`, `granite`, `qwen35`, `qwen4exp`, `gemma2`, `gemma3`, `gemma4`, `lfm2`, `lfm3`, `mamba2`, `nemotron_h`, `falcon-h1`, `granitehybrid`, `inkling2`, `inkling2_loop`).
    pub fn from_gguf(gguf: &'a GgufFile) -> Result<Self, ModelError> {
        let arch = gguf.req_str("general.architecture")?;
        match arch {
            "llama" | "qwen2" | "qwen3" | "smollm3" | "phi3" | "mistral" | "mistral3" | "olmo2"
            | "olmo3" | "granite" | "exaone" | "olmoe" | "granitemoe" | "qwen2moe" | "qwen3moe"
            | "bailingmoe2" => Ok(CpuModel::Llama(LlamaModel::from_gguf(gguf)?)),
            "qwen35" | "qwen35moe" => Ok(CpuModel::Qwen35(Qwen35Model::from_gguf(gguf)?)),
            "qwen4exp" => Ok(CpuModel::Qwen4Exp(Box::new(Qwen4ExpModel::from_gguf(
                gguf,
            )?))),
            "gemma2" | "gemma3" | "gemma4" => Ok(CpuModel::Gemma4(Gemma4Model::from_gguf(gguf)?)),
            "lfm2" | "lfm3" => Ok(CpuModel::Lfm2(Lfm2Model::from_gguf(gguf)?)),
            "mamba2" | "nemotron_h" | "falcon-h1" | "granitehybrid" | "granitemoehybrid" => {
                Ok(CpuModel::Mamba2(Mamba2Model::from_gguf(gguf)?))
            }
            "inkling2" | "inkling2_loop" => Ok(CpuModel::Inkling2(Box::new(
                Inkling2Model::from_gguf(gguf)?,
            ))),
            other => Err(ModelError::UnsupportedArch(other.to_string())),
        }
    }

    pub fn arch(&self) -> &str {
        match self {
            CpuModel::Llama(m) => &m.cfg.arch,
            CpuModel::Qwen35(m) => &m.cfg.arch,
            CpuModel::Qwen4Exp(m) => &m.cfg.arch,
            CpuModel::Gemma4(m) => &m.cfg.arch,
            CpuModel::Lfm2(m) => &m.cfg.arch,
            CpuModel::Mamba2(m) => &m.cfg.arch,
            CpuModel::Inkling2(m) => &m.cfg.arch,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            CpuModel::Llama(m) => m.cfg.vocab_size,
            CpuModel::Qwen35(m) => m.cfg.vocab_size,
            CpuModel::Qwen4Exp(m) => m.cfg.vocab_size,
            CpuModel::Gemma4(m) => m.cfg.vocab_size,
            CpuModel::Lfm2(m) => m.cfg.vocab_size,
            CpuModel::Mamba2(m) => m.cfg.vocab_size,
            CpuModel::Inkling2(m) => m.cfg.vocab_size,
        }
    }

    pub fn n_embd(&self) -> usize {
        match self {
            CpuModel::Llama(m) => m.cfg.n_embd,
            CpuModel::Qwen35(m) => m.cfg.n_embd,
            CpuModel::Qwen4Exp(m) => m.cfg.n_embd,
            CpuModel::Gemma4(m) => m.cfg.n_embd,
            CpuModel::Lfm2(m) => m.cfg.n_embd,
            CpuModel::Mamba2(m) => m.cfg.n_embd,
            CpuModel::Inkling2(m) => m.cfg.n_embd,
        }
    }

    pub fn n_layers(&self) -> usize {
        match self {
            CpuModel::Llama(m) => m.cfg.n_layers,
            CpuModel::Qwen35(m) => m.cfg.n_layers,
            CpuModel::Qwen4Exp(m) => m.cfg.n_layers,
            CpuModel::Gemma4(m) => m.cfg.n_layers,
            CpuModel::Lfm2(m) => m.cfg.n_layers,
            CpuModel::Mamba2(m) => m.cfg.n_layers,
            CpuModel::Inkling2(m) => m.cfg.n_layers,
        }
    }

    /// Estimates anonymous dirty RAM required for `CpuState` at `max_ctx` with `F16` KV cache.
    pub fn estimate_dirty_bytes(&self, max_ctx: usize) -> u64 {
        self.estimate_dirty_bytes_with_kv(max_ctx, KvType::F16)
    }

    /// Estimates anonymous dirty RAM required for `CpuState` at `max_ctx` and `kv_type` (`F16` or `Q8_0`).
    pub fn estimate_dirty_bytes_with_kv(&self, max_ctx: usize, kv_type: KvType) -> u64 {
        let kv_bytes_for = |n_layers: usize, kv_dim: usize| -> u64 {
            match kv_type {
                KvType::F16 => (2 * n_layers * max_ctx * kv_dim * 2) as u64,
                KvType::Q8_0 => (2 * n_layers * max_ctx * (kv_dim / 32) * 34) as u64,
            }
        };
        match self {
            CpuModel::Llama(m) => {
                let c = &m.cfg;
                let kv = kv_bytes_for(c.n_layers, c.n_head_kv * c.head_dim);
                let ff_max = c.n_ff.max(c.max_n_ff_exp).max(c.max_n_ff_shexp);
                let sc = ((c.vocab_size + 36 * (c.n_embd + ff_max + c.n_expert)) * 4) as u64;
                kv + sc
            }
            CpuModel::Qwen35(m) => {
                let c = &m.cfg;
                let kv = kv_bytes_for(m.num_full_attn_layers(), c.n_head_kv * c.head_dim);
                let gdn = (m.num_gdn_layers()
                    * (c.ssm_dt_rank * c.ssm_state_size * c.ssm_head_v_dim()
                        + c.conv_dim() * c.ssm_conv_kernel)
                    * 4) as u64;
                let ff_max = c.n_ff.max(c.max_n_ff_exp).max(c.max_n_ff_shexp);
                let sc = ((c.vocab_size + 40 * (c.n_embd + ff_max + c.conv_dim() + c.n_expert)) * 4)
                    as u64;
                kv + gdn + sc
            }
            CpuModel::Qwen4Exp(m) => {
                let c = &m.cfg;
                let kv = kv_bytes_for(m.num_full_attn_layers(), c.n_head_kv * c.head_dim)
                    + (m.num_full_attn_layers() * max_ctx * c.indexer_key_len * 4) as u64;
                let gdn = (m.num_gdn_layers()
                    * (c.ssm_dt_rank * c.ssm_state_size * c.ssm_head_v_dim()
                        + c.conv_dim() * c.ssm_conv_kernel)
                    * 4) as u64;
                let ff_max = c.max_n_ff_exp.max(c.max_n_ff_shexp);
                let sc = ((c.vocab_size + 48 * (c.hc_dim() + ff_max + c.conv_dim() + c.n_expert))
                    * 4) as u64;
                kv + gdn + sc
            }
            CpuModel::Gemma4(m) => {
                let c = &m.cfg;
                let mut kv = 0u64;
                for il in 0..c.n_layer_kv_from_start {
                    kv += kv_bytes_for(1, c.n_head_kv * c.head_dim(il));
                }
                let sc = ((c.vocab_size + 40 * (c.n_embd + c.max_n_ff())) * 4) as u64;
                kv + sc
            }
            CpuModel::Lfm2(m) => {
                let c = &m.cfg;
                let mut kv = 0u64;
                let mut conv = 0u64;
                for il in 0..c.n_layers {
                    if c.is_shortconv(il) {
                        conv += (c.n_embd * c.shortconv_l_cache * 4) as u64;
                    } else {
                        kv += kv_bytes_for(1, c.n_head_kv_per_layer[il] * c.head_dim);
                    }
                }
                let sc = ((c.vocab_size + 36 * (c.n_embd + c.n_ff)) * 4) as u64;
                kv + conv + sc
            }
            CpuModel::Mamba2(m) => {
                let c = &m.cfg;
                let mut kv = 0u64;
                for lw in &m.layers {
                    if lw.kv_slot.is_some() {
                        let n_kv = match &lw.block {
                            tm_models::Mamba2Block::AttnOnly { attn }
                            | tm_models::Mamba2Block::AttnAndFfn { attn, .. }
                            | tm_models::Mamba2Block::ParallelAttnSsmAndFfn { attn, .. } => {
                                attn.n_head_kv
                            }
                            _ => 0,
                        };
                        kv += kv_bytes_for(1, n_kv * c.head_dim);
                    }
                }
                let ssm = (m.n_ssm_layers
                    * (c.ssm_inner_size * c.ssm_state_size + c.conv_dim() * c.ssm_conv_kernel)
                    * 4) as u64;
                let sc =
                    ((c.vocab_size + 40 * (c.n_embd + c.max_n_ff() + c.d_in_proj())) * 4) as u64;
                kv + ssm + sc
            }
            CpuModel::Inkling2(m) => {
                let c = &m.cfg;
                let mut kv = 0u64;
                for il in 0..c.n_layers {
                    let ip = c.layer_phys(il);
                    kv += kv_bytes_for(1, c.kv_dim(ip));
                }
                let conv = (c.total_shortconv_floats() * 4) as u64;
                let direct_slots = if m.stats.nvme_direct_expert_layers > 0 {
                    (c.n_expert_used * 8 * 1024 * 1024) as u64
                } else {
                    0
                };
                let sc = ((2 * c.vocab_padded + 64 * (c.n_embd + c.n_ff_exp)) * 4) as u64;
                kv + conv + direct_slots + sc
            }
        }
    }

    pub fn new_state(&self, max_ctx: usize) -> CpuState {
        self.new_state_with_kv(max_ctx, KvType::F16)
    }

    pub fn new_state_with_kv(&self, max_ctx: usize, kv_type: KvType) -> CpuState {
        let mut st = match self {
            CpuModel::Llama(m) => {
                CpuState::Llama(LlamaState::new_with_kv_type(&m.cfg, max_ctx, kv_type))
            }
            CpuModel::Qwen35(m) => {
                CpuState::Qwen35(Qwen35State::new_with_kv_type(m, max_ctx, kv_type))
            }
            CpuModel::Qwen4Exp(m) => CpuState::Qwen4Exp(Box::new(Qwen4ExpState::new_with_kv_type(
                m, max_ctx, kv_type,
            ))),
            CpuModel::Gemma4(m) => {
                CpuState::Gemma4(Gemma4State::new_with_kv_type(m, max_ctx, kv_type))
            }
            CpuModel::Lfm2(m) => CpuState::Lfm2(Lfm2State::new_with_kv_type(m, max_ctx, kv_type)),
            CpuModel::Mamba2(m) => {
                CpuState::Mamba2(Mamba2State::new_with_kv_type(m, max_ctx, kv_type))
            }
            CpuModel::Inkling2(m) => CpuState::Inkling2(Box::new(Inkling2State::new_with_kv_type(
                m, max_ctx, kv_type,
            ))),
        };
        st.ensure_lora_rank(self.max_lora_rank());
        st
    }

    /// Validates `loras` against `base_gguf` BEFORE mutating model state (`AGENTS.md` Rule #6),
    /// then binds all matching LoRA slots across the model.
    pub fn bind_lora(&mut self, base_gguf: &GgufFile, loras: &LoraSet) -> Result<(), LoraError> {
        if let CpuModel::Qwen4Exp(m) = self {
            return Err(LoraError::UnsupportedBaseArch(m.cfg.arch.clone()));
        }
        loras.validate_against_gguf(base_gguf)?;
        match self {
            CpuModel::Llama(m) => m.bind_lora(loras),
            CpuModel::Qwen35(m) => m.bind_lora(loras),
            CpuModel::Gemma4(m) => m.bind_lora(loras),
            CpuModel::Lfm2(m) => m.bind_lora(loras),
            CpuModel::Mamba2(m) => m.bind_lora(loras),
            CpuModel::Inkling2(m) => m.bind_lora(loras),
            CpuModel::Qwen4Exp(_) => unreachable!(),
        }
        Ok(())
    }

    pub fn max_lora_rank(&self) -> usize {
        match self {
            CpuModel::Llama(m) => m.lora.max_rank,
            CpuModel::Qwen35(m) => m.lora.max_rank,
            CpuModel::Gemma4(m) => m.lora.max_rank,
            CpuModel::Lfm2(m) => m.lora.max_rank,
            CpuModel::Mamba2(m) => m.lora.max_rank,
            CpuModel::Inkling2(m) => m.lora.max_rank,
            CpuModel::Qwen4Exp(_) => 0,
        }
    }

    /// Allocates architecture-matched `SpecVerifyBuf` for speculative verification & replay commit.
    pub fn new_spec_buf(&self) -> SpecVerifyBuf {
        match self {
            CpuModel::Llama(m) => SpecVerifyBuf::new_kv_only(m.cfg.vocab_size, m.cfg.n_embd),
            CpuModel::Gemma4(m) => SpecVerifyBuf::new_kv_only(m.cfg.vocab_size, m.cfg.n_embd),
            CpuModel::Qwen35(m) => SpecVerifyBuf::new_qwen35(
                m.cfg.vocab_size,
                m.cfg.n_embd,
                m.num_gdn_layers(),
                m.cfg.conv_dim(),
                m.cfg.ssm_conv_kernel,
                m.cfg.ssm_n_group,
                m.cfg.ssm_dt_rank,
                m.cfg.ssm_state_size,
            ),
            CpuModel::Qwen4Exp(m) => SpecVerifyBuf::new_qwen35(
                m.cfg.vocab_size,
                m.cfg.n_embd,
                m.num_gdn_layers(),
                m.cfg.conv_dim(),
                m.cfg.ssm_conv_kernel,
                m.cfg.ssm_n_group,
                m.cfg.ssm_dt_rank,
                m.cfg.ssm_state_size,
            ),
            CpuModel::Lfm2(m) => SpecVerifyBuf::new_lfm2(
                m.cfg.vocab_size,
                m.cfg.n_embd,
                m.num_shortconv_layers(),
                m.cfg.shortconv_l_cache,
            ),
            CpuModel::Mamba2(m) => SpecVerifyBuf::new_mamba2(
                m.cfg.vocab_size,
                m.cfg.n_embd,
                m.n_ssm_layers,
                m.cfg.ssm_inner_size,
                m.cfg.bc_dim(),
                m.cfg.ssm_n_head,
                m.cfg.ssm_state_size,
                m.cfg.ssm_conv_kernel,
            ),
            CpuModel::Inkling2(m) => SpecVerifyBuf::new_inkling2(
                m.cfg.vocab_size,
                m.cfg.n_embd,
                m.cfg.total_shortconv_floats(),
            ),
        }
    }

    pub fn forward_token(
        &self,
        state: &mut CpuState,
        pool: &ThreadPool,
        kt: &KernelTable,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), ModelError> {
        match (self, state) {
            (CpuModel::Llama(m), CpuState::Llama(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            (CpuModel::Qwen35(m), CpuState::Qwen35(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            (CpuModel::Qwen4Exp(m), CpuState::Qwen4Exp(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            (CpuModel::Gemma4(m), CpuState::Gemma4(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            (CpuModel::Lfm2(m), CpuState::Lfm2(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            (CpuModel::Mamba2(m), CpuState::Mamba2(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            (CpuModel::Inkling2(m), CpuState::Inkling2(s)) => {
                m.forward_token(s, pool, kt, token_id, pos, compute_logits)
            }
            _ => unreachable!("CpuModel and CpuState variants always match"),
        }
    }

    /// Runs a single-position forward pass from a precomputed embedding (`embed.len() == n_embd`),
    /// used for multimodal vision token injection (`ADR-019`).
    pub fn forward_embed(
        &self,
        state: &mut CpuState,
        pool: &ThreadPool,
        kt: &KernelTable,
        embed: &[f32],
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), ModelError> {
        match (self, state) {
            (CpuModel::Llama(m), CpuState::Llama(s)) => {
                m.forward_embed(s, pool, kt, embed, pos, compute_logits)
            }
            (CpuModel::Qwen35(m), CpuState::Qwen35(s)) => {
                m.forward_embed(s, pool, kt, embed, pos, compute_logits)
            }
            (CpuModel::Qwen4Exp(m), CpuState::Qwen4Exp(s)) => {
                m.forward_embed(s, pool, kt, embed, pos, compute_logits)
            }
            (CpuModel::Gemma4(m), CpuState::Gemma4(s)) => {
                m.forward_embed(s, pool, kt, embed, pos, compute_logits)
            }
            (CpuModel::Lfm2(m), CpuState::Lfm2(s)) => {
                m.forward_embed(s, pool, kt, embed, pos, compute_logits)
            }
            (CpuModel::Mamba2(m), CpuState::Mamba2(s)) => {
                m.forward_embed(s, pool, kt, embed, pos, compute_logits)
            }
            (CpuModel::Inkling2(m), CpuState::Inkling2(_)) => Err(ModelError::UnsupportedArch(
                format!("forward_embed not yet implemented for '{}'", m.cfg.arch),
            )),
            _ => unreachable!("CpuModel and CpuState variants always match"),
        }
    }

    pub fn forward_batch(
        &self,
        state: &mut CpuState,
        pool: &ThreadPool,
        kt: &KernelTable,
        token_ids: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<(), ModelError> {
        match (self, state) {
            (CpuModel::Llama(m), CpuState::Llama(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            (CpuModel::Qwen35(m), CpuState::Qwen35(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            (CpuModel::Qwen4Exp(m), CpuState::Qwen4Exp(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            (CpuModel::Gemma4(m), CpuState::Gemma4(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            (CpuModel::Lfm2(m), CpuState::Lfm2(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            (CpuModel::Mamba2(m), CpuState::Mamba2(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            (CpuModel::Inkling2(m), CpuState::Inkling2(s)) => {
                m.forward_batch(s, pool, kt, token_ids, start_pos, compute_last_logits)
            }
            _ => unreachable!("CpuModel and CpuState variants always match"),
        }
    }

    pub fn verify_speculative(
        &self,
        state: &mut CpuState,
        spec_buf: &mut SpecVerifyBuf,
        pool: &ThreadPool,
        kt: &KernelTable,
        window_tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), ModelError> {
        match (self, state) {
            (CpuModel::Llama(m), CpuState::Llama(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            (CpuModel::Qwen35(m), CpuState::Qwen35(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            (CpuModel::Qwen4Exp(m), CpuState::Qwen4Exp(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            (CpuModel::Gemma4(m), CpuState::Gemma4(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            (CpuModel::Lfm2(m), CpuState::Lfm2(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            (CpuModel::Mamba2(m), CpuState::Mamba2(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            (CpuModel::Inkling2(m), CpuState::Inkling2(s)) => {
                m.verify_speculative(s, spec_buf, pool, kt, window_tokens, start_pos)
            }
            _ => unreachable!("CpuModel and CpuState variants always match"),
        }
    }

    pub fn commit_speculative(
        &self,
        state: &mut CpuState,
        spec_buf: &mut SpecVerifyBuf,
        pool: &ThreadPool,
        kt: &KernelTable,
        committed: usize,
    ) {
        match (self, state) {
            (CpuModel::Llama(m), CpuState::Llama(s)) => {
                m.commit_speculative(s, spec_buf, committed);
            }
            (CpuModel::Qwen35(m), CpuState::Qwen35(s)) => {
                m.commit_speculative(s, spec_buf, pool, kt, committed);
            }
            (CpuModel::Qwen4Exp(m), CpuState::Qwen4Exp(s)) => {
                m.commit_speculative(s, spec_buf, pool, kt, committed);
            }
            (CpuModel::Gemma4(m), CpuState::Gemma4(s)) => {
                m.commit_speculative(s, spec_buf, committed);
            }
            (CpuModel::Lfm2(m), CpuState::Lfm2(s)) => {
                m.commit_speculative(s, spec_buf, committed);
            }
            (CpuModel::Mamba2(m), CpuState::Mamba2(s)) => {
                m.commit_speculative(s, spec_buf, pool, kt, committed);
            }
            (CpuModel::Inkling2(m), CpuState::Inkling2(s)) => {
                m.commit_speculative(s, spec_buf, committed);
            }
            _ => unreachable!("CpuModel and CpuState variants always match"),
        }
    }

    pub fn embed_token(&self, token_id: u32, out_emb: &mut [f32]) {
        match self {
            CpuModel::Llama(m) => m.embed_token(token_id, out_emb),
            CpuModel::Qwen35(m) => m.embed_token(token_id, out_emb),
            CpuModel::Qwen4Exp(m) => m.embed_token(token_id, out_emb),
            CpuModel::Gemma4(m) => m.embed_token(token_id, out_emb),
            CpuModel::Lfm2(m) => m.embed_token(token_id, out_emb),
            CpuModel::Mamba2(m) => m.embed_token(token_id, out_emb),
            CpuModel::Inkling2(m) => m.embed_token(token_id, out_emb),
        }
    }

    /// Returns `(output_norm, rms_eps, output_dtype, output_bytes, final_logit_softcap)`
    /// for frozen output-head training (`ADR-015` Phase T2a `train-mtp`).
    pub fn output_head_raw(&self) -> (&[f32], f32, tm_core::DType, &[u8], Option<f32>) {
        match self {
            CpuModel::Llama(m) => (
                &m.output_norm,
                m.cfg.rms_eps,
                m.output.dtype,
                m.output.bytes,
                None,
            ),
            CpuModel::Qwen35(m) => m.output_head_raw(),
            CpuModel::Qwen4Exp(m) => m.output_head_raw(),
            CpuModel::Gemma4(m) => m.output_head_raw(),
            CpuModel::Lfm2(m) => m.output_head_raw(),
            CpuModel::Mamba2(m) => m.output_head_raw(),
            CpuModel::Inkling2(m) => (
                &m.output_norm,
                m.cfg.rms_eps,
                m.output.dtype,
                m.output.bytes(),
                None,
            ),
        }
    }

    pub fn project_logits_from_hidden(
        &self,
        state: &mut CpuState,
        pool: &ThreadPool,
        kt: &KernelTable,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) {
        match (self, state) {
            (CpuModel::Llama(m), CpuState::Llama(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            (CpuModel::Qwen35(m), CpuState::Qwen35(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            (CpuModel::Qwen4Exp(m), CpuState::Qwen4Exp(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            (CpuModel::Gemma4(m), CpuState::Gemma4(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            (CpuModel::Lfm2(m), CpuState::Lfm2(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            (CpuModel::Mamba2(m), CpuState::Mamba2(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            (CpuModel::Inkling2(m), CpuState::Inkling2(s)) => {
                m.project_logits_from_hidden(s, pool, kt, hidden, out_logits);
            }
            _ => unreachable!("CpuModel and CpuState variants always match"),
        }
    }
}

impl CpuState {
    pub fn max_ctx(&self) -> usize {
        match self {
            CpuState::Llama(s) => s.max_ctx,
            CpuState::Qwen35(s) => s.max_ctx,
            CpuState::Qwen4Exp(s) => s.max_ctx,
            CpuState::Gemma4(s) => s.max_ctx,
            CpuState::Lfm2(s) => s.max_ctx,
            CpuState::Mamba2(s) => s.max_ctx,
            CpuState::Inkling2(s) => s.max_ctx,
        }
    }

    pub fn reset(&mut self) {
        match self {
            CpuState::Llama(s) => s.reset(),
            CpuState::Qwen35(s) => s.reset(),
            CpuState::Qwen4Exp(s) => s.reset(),
            CpuState::Gemma4(s) => s.reset(),
            CpuState::Lfm2(s) => s.reset(),
            CpuState::Mamba2(s) => s.reset(),
            CpuState::Inkling2(s) => s.reset(),
        }
    }

    pub fn ensure_lora_rank(&mut self, max_rank: usize) {
        match self {
            CpuState::Llama(s) => s.lora_scratch.ensure_rank(max_rank),
            CpuState::Qwen35(s) => s.lora_scratch.ensure_rank(max_rank),
            CpuState::Gemma4(s) => s.lora_scratch.ensure_rank(max_rank),
            CpuState::Lfm2(s) => s.lora_scratch.ensure_rank(max_rank),
            CpuState::Mamba2(s) => s.lora_scratch.ensure_rank(max_rank),
            CpuState::Inkling2(s) => s.lora_scratch.ensure_rank(max_rank),
            CpuState::Qwen4Exp(_) => {}
        }
    }

    pub fn logits(&self) -> &[f32] {
        match self {
            CpuState::Llama(s) => s.logits(),
            CpuState::Qwen35(s) => s.logits(),
            CpuState::Qwen4Exp(s) => s.logits(),
            CpuState::Gemma4(s) => s.logits(),
            CpuState::Lfm2(s) => s.logits(),
            CpuState::Mamba2(s) => s.logits(),
            CpuState::Inkling2(s) => s.logits(),
        }
    }

    pub fn last_hidden(&self) -> &[f32] {
        match self {
            CpuState::Llama(s) => s.last_hidden(),
            CpuState::Qwen35(s) => &s.last_hidden,
            CpuState::Qwen4Exp(s) => &s.last_hidden,
            CpuState::Gemma4(s) => &s.last_hidden,
            CpuState::Lfm2(s) => &s.last_hidden,
            CpuState::Mamba2(s) => &s.last_hidden,
            CpuState::Inkling2(s) => &s.last_hidden,
        }
    }

    pub fn layers_slice(&self) -> Option<&[LayerState]> {
        match self {
            CpuState::Llama(_) => None,
            CpuState::Qwen35(s) => Some(&s.layers),
            CpuState::Qwen4Exp(s) => Some(&s.layers),
            CpuState::Gemma4(s) => Some(&s.layers),
            CpuState::Lfm2(s) => Some(&s.layers),
            CpuState::Mamba2(s) => Some(&s.layers),
            CpuState::Inkling2(s) => Some(&s.layers),
        }
    }

    pub fn layers_mut(&mut self) -> Option<&mut [LayerState]> {
        match self {
            CpuState::Llama(_) => None,
            CpuState::Qwen35(s) => Some(&mut s.layers),
            CpuState::Qwen4Exp(s) => Some(&mut s.layers),
            CpuState::Gemma4(s) => Some(&mut s.layers),
            CpuState::Lfm2(s) => Some(&mut s.layers),
            CpuState::Mamba2(s) => Some(&mut s.layers),
            CpuState::Inkling2(s) => Some(&mut s.layers),
        }
    }
}

/// Stateful inference session combining `CpuModel`, `CpuState`, `PrefixCache`, and optional `SpecVerifyBuf`.
pub struct Session<'a> {
    pub model: &'a CpuModel<'a>,
    pub state: CpuState,
    pub cache: PrefixCache,
    spec_buf: Option<SpecVerifyBuf>,
    pos: usize,
}

/// Statistics returned by `Session::prefill_with_cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillCacheReport {
    pub total_tokens: usize,
    pub cached_tokens: usize,
    pub evaluated_tokens: usize,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a CpuModel<'a>, max_ctx: usize, prefix_cache_bytes: usize) -> Self {
        Self::new_with_options(model, max_ctx, prefix_cache_bytes, KvType::F16)
    }

    pub fn new_with_options(
        model: &'a CpuModel<'a>,
        max_ctx: usize,
        prefix_cache_bytes: usize,
        kv_type: KvType,
    ) -> Self {
        Self {
            model,
            state: model.new_state_with_kv(max_ctx, kv_type),
            cache: PrefixCache::new(prefix_cache_bytes),
            spec_buf: None,
            pos: 0,
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// Saves current session state and `history_tokens` to disk (`F-15`).
    pub fn save_state_file(
        &self,
        path: &Path,
        history_tokens: &[u32],
    ) -> Result<(), SessionPersistError> {
        persist::save_session_file(self, path, history_tokens)
    }

    /// Validates and restores a saved session file from disk (`F-15`), returning saved `history_tokens`.
    pub fn load_state_file(&mut self, path: &Path) -> Result<Vec<u32>, SessionPersistError> {
        persist::load_session_file(self, path)
    }

    /// Clears `PrefixCache` and resets session state when non-finite logits are detected (`ARCHITECTURE.md` §6).
    pub fn purge_on_non_finite(&mut self) {
        self.cache.clear();
        self.state.reset();
        self.pos = 0;
    }

    pub fn logits(&self) -> &[f32] {
        self.state.logits()
    }

    /// Pre-allocates `SpecVerifyBuf` up front (zero heap allocations during speculative generation).
    pub fn enable_speculation(&mut self) {
        if self.spec_buf.is_none() {
            self.spec_buf = Some(self.model.new_spec_buf());
        }
    }

    /// Evaluates an interleaved sequence of text token chunks and projected visual embeddings
    /// from position 0, computing final logits on the very last position (`ADR-019`).
    ///
    /// Validates total sequence length, token IDs, and embedding dimensions BEFORE mutating
    /// session state (`AGENTS.md` Rule #6).
    pub fn prefill_multimodal(
        &mut self,
        pool: &ThreadPool,
        chunks: &[MultimodalChunk<'_>],
    ) -> Result<usize, ModelError> {
        let kt = active_kernels();
        let mut total = 0usize;
        for chunk in chunks {
            match chunk {
                MultimodalChunk::Tokens(toks) => {
                    for &tid in *toks {
                        if (tid as usize) >= self.model.vocab_size() {
                            return Err(ModelError::TokenOutOfRange {
                                token_id: tid,
                                vocab_size: self.model.vocab_size(),
                            });
                        }
                    }
                    total += toks.len();
                }
                MultimodalChunk::Image(vis) => {
                    if vis.d_llm != self.model.n_embd() {
                        return Err(ModelError::InvalidConfig(format!(
                            "vision embedding dim {} does not match LLM n_embd {}",
                            vis.d_llm,
                            self.model.n_embd()
                        )));
                    }
                    total += vis.n_tokens;
                }
            }
        }
        if total == 0 {
            return Ok(0);
        }
        if total > self.state.max_ctx() {
            return Err(ModelError::ContextOverflow {
                pos: total - 1,
                max_ctx: self.state.max_ctx(),
            });
        }

        self.state.reset();
        let mut pos = 0usize;
        for chunk in chunks {
            match chunk {
                MultimodalChunk::Tokens(toks) => {
                    if toks.is_empty() {
                        continue;
                    }
                    let is_last = pos + toks.len() == total;
                    self.model
                        .forward_batch(&mut self.state, pool, kt, toks, pos, is_last)?;
                    pos += toks.len();
                }
                MultimodalChunk::Image(vis) => {
                    for idx in 0..vis.n_tokens {
                        let is_last = pos + 1 == total;
                        self.model.forward_embed(
                            &mut self.state,
                            pool,
                            kt,
                            vis.token_embed(idx),
                            pos,
                            is_last,
                        )?;
                        pos += 1;
                    }
                }
            }
        }
        self.pos = pos;
        Ok(pos)
    }

    /// Saves an explicit checkpoint for `prefix_tokens` (must match current session state at `prefix_tokens.len()`).
    pub fn save_checkpoint(&mut self, prefix_tokens: &[u32]) {
        match &self.state {
            CpuState::Llama(s) => self.cache.save_llama(prefix_tokens, s),
            other => {
                if let Some(layers) = other.layers_slice() {
                    self.cache
                        .save_layers(prefix_tokens, other.max_ctx(), layers);
                }
            }
        }
    }

    /// Evaluates `prompt_tokens` from position 0, reusing the longest cached prefix/checkpoint
    /// (`<= prompt_tokens.len() - 1`), saving a checkpoint at `prompt_tokens.len() - 1` (and optional
    /// `checkpoint_every` intervals), and computing exact final logits at `prompt_tokens.len() - 1`.
    pub fn prefill_with_cache(
        &mut self,
        pool: &ThreadPool,
        prompt_tokens: &[u32],
        checkpoint_every: Option<usize>,
    ) -> Result<PrefillCacheReport, ModelError> {
        let kt = active_kernels();
        let total = prompt_tokens.len();
        if total == 0 {
            return Ok(PrefillCacheReport {
                total_tokens: 0,
                cached_tokens: 0,
                evaluated_tokens: 0,
            });
        }
        if total > self.state.max_ctx() {
            return Err(ModelError::ContextOverflow {
                pos: total - 1,
                max_ctx: self.state.max_ctx(),
            });
        }
        for &tid in prompt_tokens {
            if (tid as usize) >= self.model.vocab_size() {
                return Err(ModelError::TokenOutOfRange {
                    token_id: tid,
                    vocab_size: self.model.vocab_size(),
                });
            }
        }

        let max_restore = total.saturating_sub(1);
        self.state.reset();
        let matched = match &mut self.state {
            CpuState::Llama(s) => self.cache.restore_llama(prompt_tokens, max_restore, s),
            other => {
                let mctx = other.max_ctx();
                if let Some(layers) = other.layers_mut() {
                    self.cache
                        .restore_layers(prompt_tokens, max_restore, mctx, layers)
                } else {
                    0
                }
            }
        };

        if total == 1 {
            self.model
                .forward_token(&mut self.state, pool, kt, prompt_tokens[0], 0, true)?;
            self.pos = 1;
            return Ok(PrefillCacheReport {
                total_tokens: 1,
                cached_tokens: 0,
                evaluated_tokens: 1,
            });
        }

        let pre_end = total - 1;
        if matched < pre_end {
            if let Some(step_k) = checkpoint_every.filter(|&k| k > 0) {
                let mut cur = matched;
                while cur < pre_end {
                    let next_boundary = ((cur / step_k) + 1) * step_k;
                    let seg_end = next_boundary.min(pre_end);
                    self.model.forward_batch(
                        &mut self.state,
                        pool,
                        kt,
                        &prompt_tokens[cur..seg_end],
                        cur,
                        false,
                    )?;
                    cur = seg_end;
                    if cur < pre_end && cur.is_multiple_of(step_k) {
                        self.save_checkpoint(&prompt_tokens[..cur]);
                    }
                }
            } else {
                self.model.forward_batch(
                    &mut self.state,
                    pool,
                    kt,
                    &prompt_tokens[matched..pre_end],
                    matched,
                    false,
                )?;
            }
            self.save_checkpoint(&prompt_tokens[..pre_end]);
        }

        self.model.forward_token(
            &mut self.state,
            pool,
            kt,
            prompt_tokens[pre_end],
            pre_end,
            true,
        )?;
        self.pos = total;

        Ok(PrefillCacheReport {
            total_tokens: total,
            cached_tokens: matched,
            evaluated_tokens: total - matched,
        })
    }

    /// Advances the session by 1 generated token at `self.pos`.
    pub fn decode_step(
        &mut self,
        pool: &ThreadPool,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<(), ModelError> {
        let kt = active_kernels();
        let cur_pos = self.pos;
        self.model
            .forward_token(&mut self.state, pool, kt, token_id, cur_pos, compute_logits)?;
        self.pos = cur_pos + 1;
        Ok(())
    }

    /// Generates up to `max_new_tokens` greedy tokens after prompt prefill (`self.pos == prompt_tokens.len()`)
    /// using speculative decoding (`SuffixDrafter`, optional `MtpDrafter`, and `SpecController`).
    ///
    /// Guarantees **100% deterministic token-exact parity** with single-token greedy decoding
    /// across all architectures (`Llama`, `Qwen3`, `Qwen3.5` GDN, `Gemma 4` PLE/SWA, `LFM2` ShortConv)!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_speculative<F>(
        &mut self,
        pool: &ThreadPool,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        mode: SpecMode,
        suffix: &mut SuffixDrafter,
        mut mtp: Option<&mut dyn MtpDrafter>,
        controller: &mut SpecController,
        mut should_stop: F,
    ) -> Result<(Vec<u32>, SpecStats), ModelError>
    where
        F: FnMut(&[u32], u32) -> bool,
    {
        let mut stats = SpecStats::default();
        if max_new_tokens == 0 {
            return Ok((Vec::new(), stats));
        }
        if mode != SpecMode::Off {
            self.enable_speculation();
        }

        let kt = active_kernels();
        let vocab = self.model.vocab_size();
        let n_embd = self.model.n_embd();
        let max_ctx = self.state.max_ctx();

        let first_tok = argmax(self.state.logits());
        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(first_tok);
        if should_stop(&generated, first_tok) || max_new_tokens == 1 {
            return Ok((generated, stats));
        }

        let mut history = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        history.extend_from_slice(prompt_tokens);
        suffix.observe_sequence(&history);
        suffix.observe_step(&history, first_tok);
        history.push(first_tok);

        // Pre-allocated MTP scratch (allocated once before generation loop — zero per-token heap allocs)
        let (mut mtp_prev_h, mut mtp_next_h, mut mtp_emb, mut mtp_logits) = if mtp.is_some() {
            (
                vec![0.0f32; n_embd],
                vec![0.0f32; n_embd],
                vec![0.0f32; n_embd],
                vec![0.0f32; vocab],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let mut cur_tok = first_tok;
        let mut draft_buf = [0u32; MAX_DRAFT_TOKENS];
        let mut win_buf = [0u32; MAX_SPEC_WINDOW];

        while generated.len() < max_new_tokens {
            let rem_tokens = max_new_tokens - generated.len();
            let rem_ctx = max_ctx.saturating_sub(self.pos + 1);
            let max_k = rem_tokens.min(rem_ctx).min(MAX_DRAFT_TOKENS);

            let mut probe_one = [0u32; 1];
            let suffix_ready = max_k > 0 && suffix.draft(&history, 1, &mut probe_one) > 0;
            let raw_choice = controller.choose(mode, mtp.is_some(), suffix_ready);
            let choice = raw_choice.clamp_len(max_k);

            if mode == SpecMode::Auto
                && matches!(choice, DraftChoice::None)
                && (suffix_ready || mtp.is_some())
            {
                stats.auto_disabled_steps += 1;
            }

            let mut drafted_len = 0usize;
            let mut draft_ns = 0u64;
            let mut used_mtp = false;

            match choice {
                DraftChoice::None => {}
                DraftChoice::Suffix(k) => {
                    drafted_len = suffix.draft(&history, k, &mut draft_buf);
                }
                DraftChoice::Mtp(k) => {
                    if let Some(mtp_head) = mtp.as_deref_mut() {
                        used_mtp = true;
                        let td = Instant::now();
                        mtp_prev_h.copy_from_slice(self.state.last_hidden());
                        let mut prev_tok_for_mtp = cur_tok;
                        for slot in draft_buf.iter_mut().take(k) {
                            self.model.embed_token(prev_tok_for_mtp, &mut mtp_emb);
                            mtp_head.draft_hidden(pool, kt, &mtp_prev_h, &mtp_emb, &mut mtp_next_h);
                            self.model.project_logits_from_hidden(
                                &mut self.state,
                                pool,
                                kt,
                                &mtp_next_h,
                                &mut mtp_logits,
                            );
                            let pred = argmax(&mtp_logits);
                            *slot = pred;
                            mtp_prev_h.copy_from_slice(&mtp_next_h);
                            prev_tok_for_mtp = pred;
                            drafted_len += 1;
                        }
                        draft_ns = td.elapsed().as_nanos() as u64;
                    }
                }
            }

            if drafted_len == 0 {
                let t0 = Instant::now();
                let step_pos = self.pos;
                self.model
                    .forward_token(&mut self.state, pool, kt, cur_tok, step_pos, true)?;
                self.pos = step_pos + 1;
                controller.record_base_step(t0.elapsed().as_nanos() as u64);
                stats.single_steps += 1;
                stats.committed_tokens += 1;

                let next_tok = argmax(self.state.logits());
                generated.push(next_tok);
                suffix.observe_step(&history, next_tok);
                history.push(next_tok);
                cur_tok = next_tok;

                if should_stop(&generated, next_tok) {
                    break;
                }
                continue;
            }

            let w = 1 + drafted_len;
            win_buf[0] = cur_tok;
            win_buf[1..w].copy_from_slice(&draft_buf[..drafted_len]);

            let spec_buf = self
                .spec_buf
                .as_mut()
                .expect("spec_buf initialized via enable_speculation");
            let start_pos = self.pos;
            let tv = Instant::now();
            self.model.verify_speculative(
                &mut self.state,
                spec_buf,
                pool,
                kt,
                &win_buf[..w],
                start_pos,
            )?;
            let verify_ns = tv.elapsed().as_nanos() as u64;

            let mut accepted = 0usize;
            let mut committed = 0usize;
            let mut stop_hit = false;

            for j in 0..=drafted_len {
                let target_tok = argmax(spec_buf.logits_at(j, vocab));
                if j < drafted_len && target_tok == win_buf[j + 1] {
                    accepted += 1;
                    generated.push(target_tok);
                    suffix.observe_step(&history, target_tok);
                    history.push(target_tok);
                    cur_tok = target_tok;

                    if should_stop(&generated, target_tok) || generated.len() >= max_new_tokens {
                        committed = j + 1;
                        stop_hit = true;
                        break;
                    }
                } else {
                    // Either draft `j + 1` was rejected OR all `drafted_len` drafts matched (`j == drafted_len`):
                    // `target_tok` is the exact greedy bonus/correction token!
                    committed = j + 1;
                    generated.push(target_tok);
                    suffix.observe_step(&history, target_tok);
                    history.push(target_tok);
                    cur_tok = target_tok;
                    if should_stop(&generated, target_tok) {
                        stop_hit = true;
                    }
                    break;
                }
            }

            self.model
                .commit_speculative(&mut self.state, spec_buf, pool, kt, committed);
            self.pos = start_pos + committed;

            stats.verify_calls += 1;
            stats.drafted_tokens += drafted_len;
            stats.accepted_tokens += accepted;
            stats.committed_tokens += committed;

            if used_mtp {
                controller.record_mtp_verify(drafted_len, accepted, draft_ns, verify_ns);
            } else {
                controller.record_suffix_verify(drafted_len, accepted, verify_ns);
            }

            if stop_hit {
                break;
            }
        }

        Ok((generated, stats))
    }
}
