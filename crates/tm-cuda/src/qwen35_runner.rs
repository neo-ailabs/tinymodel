//! CUDA GPU runner for `Qwen3.5` hybrid Gated DeltaNet + Full Attention (`GDN_CONTRACT` compliant).

use std::ffi::c_void;

use tm_core::{DType, KvType, dequantize_row_bytes};
use tm_gguf::GgufFile;
use tm_models::{
    MAX_SPEC_WINDOW, Qwen35AttnWeights, Qwen35Config, Qwen35FfnWeights, Qwen35LayerWeights,
    Qwen35Model, RawMatView,
};

use crate::CudaError;
use crate::driver::{
    CUdeviceptr, CUfunction, CudaBuffer, CudaContext, CudaEvent, CudaGraphExec, CudaPinnedBuffer,
};
use crate::kernels::{BLOCK_Q8_1_BYTES, CudaKernels, CudaMat};
use crate::llama_runner::{
    CudaMoeLayer, CudaMoeScratch, CudaProfileReport, CudaStageStat, HybridCpuMissEngine,
    MAX_CUDA_BATCH, moe_expert_only_bytes, moe_weight_bytes, plan_moe_layer_placement,
    try_load_expert_profile, upload_mat,
};

#[allow(clippy::large_enum_variant)]
enum CudaQwen35Attn {
    FullAttn {
        q_norm: CudaBuffer,
        k_norm: CudaBuffer,
        wqg: CudaMat,
        wk: CudaMat,
        wv: CudaMat,
        wo: CudaMat,
        k_cache: CudaBuffer,
        v_cache: CudaBuffer,
    },
    Gdn {
        wqkv: CudaMat,
        wz: CudaMat,
        w_alpha: CudaMat,
        w_beta: CudaMat,
        conv1d: CudaBuffer,
        ssm_a: CudaBuffer,
        ssm_dt_bias: CudaBuffer,
        ssm_norm: CudaBuffer,
        w_out: CudaMat,
        conv_hist: CudaBuffer, // [hist_len, conv_dim]
        ssm_state: CudaBuffer, // [hv, s_dim, dv_dim]
        conv_snap: CudaBuffer,
        ssm_snap: CudaBuffer,
        spec_qkv: CudaBuffer,
        spec_alpha: CudaBuffer,
        spec_beta: CudaBuffer,
    },
}

enum CudaQwen35Ffn {
    Dense {
        w_gate: CudaMat,
        w_up: CudaMat,
        w_down: CudaMat,
    },
    Moe(Box<CudaMoeLayer>),
}

struct CudaQwen35Layer {
    attn_norm: CudaBuffer,
    post_attn_norm: CudaBuffer,
    attn: CudaQwen35Attn,
    ffn: CudaQwen35Ffn,
}

struct CudaQwen35Mtp {
    enorm: CudaBuffer,
    hnorm: CudaBuffer,
    eh_proj: CudaMat,
    shared_head_norm: CudaBuffer,
    layer: CudaQwen35Layer,
    hlast: CudaBuffer,         // [d]
    last_hmtp: CudaBuffer,     // [d]
    fix_seeds: CudaBuffer,     // [MAX_SPEC_WINDOW, d]
    mtp_seeds: CudaBuffer,     // [MAX_CUDA_BATCH, d]
    mtp_eh_cat: CudaBuffer,    // [MAX_CUDA_BATCH, 2 * d]
    mtp_draft_ids: CudaBuffer, // [MAX_SPEC_WINDOW] u32
    fix_tokens: [u32; MAX_SPEC_WINDOW],
    n_fix: usize,
}

struct CudaQwen35DFlashLayer {
    attn_norm: CudaBuffer,
    wq: CudaMat,
    wk: CudaMat,
    wv: CudaMat,
    wo: CudaMat,
    attn_q_norm: CudaBuffer,
    attn_k_norm: CudaBuffer,
    ffn_norm: CudaBuffer,
    ffn_gate: CudaMat,
    ffn_up: CudaMat,
    ffn_down: CudaMat,
    k_cache: CudaBuffer, // [max_ctx, kv_dim] F16
    v_cache: CudaBuffer, // [max_ctx, kv_dim] F16
}

/// `ADR-040`: 100%-GPU `VARIANT_DFLASH` (e.g. `inclusionAI/Qwen3.8-27B-UBTree` DFlash backbone)
/// parallel block-diffusion speculative drafter sharing `Qwen35CudaRunner`'s `token_embd` & `output`.
struct CudaQwen35DFlash {
    block_size: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_dim: usize,
    rms_eps: f32,
    mask_token_id: u32,
    /// 0-based target layer indices whose post-layer `x` outputs are concatenated into `taps_buf`.
    extract_after_layers: Vec<usize>,
    fn_k_ctx_norm_rope_kv: CUfunction,
    fn_qk_norm_rope: CUfunction,
    fn_noncausal_attn: CUfunction,
    fc: CudaMat,
    enc_output_norm: CudaBuffer,
    output_norm: CudaBuffer,
    rope_inv_freqs: CudaBuffer,
    layers: Vec<CudaQwen35DFlashLayer>,
    // Pre-allocated Arena buffers (zero heap allocations during decode/draft)
    taps_buf: CudaBuffer, // [MAX_CUDA_BATCH, n_taps * d] f32
    inj_raw_buf: CudaBuffer,
    inj_g_buf: CudaBuffer,
    inj_k_buf: CudaBuffer,
    inj_v_buf: CudaBuffer,
    xq_scratch: CudaBuffer,
    draft_inp_ids: CudaBuffer,
    inp_l_buf: CudaBuffer,
    norm_blk_buf: CudaBuffer,
    q_blk_buf: CudaBuffer,
    k_blk_buf: CudaBuffer,
    v_blk_buf: CudaBuffer,
    attn_blk_buf: CudaBuffer,
    proj_blk_buf: CudaBuffer,
    ffn_gate_blk_buf: CudaBuffer,
    ffn_up_blk_buf: CudaBuffer,
    draft_ids_dev: CudaBuffer,
    pending_inj: Option<(usize, usize)>,
}

/// High-throughput CUDA runner for `Qwen3.5` (`qwen35` & `qwen35moe`, e.g. `Qwen3.6-35B-A3B`).
pub struct Qwen35CudaRunner {
    pub ctx: CudaContext,
    pub kernels: CudaKernels,
    pub cfg: Qwen35Config,
    pub max_ctx: usize,
    pub kv_type: KvType,
    pub vram_bytes: usize,
    pub model_weight_bytes: usize,
    pub host_offloaded_moe_layers: usize,

    token_embd: CudaMat,
    output_norm: CudaBuffer,
    output: CudaMat,
    rope_inv_freqs: CudaBuffer,
    layers: Vec<CudaQwen35Layer>,
    mtp: Option<CudaQwen35Mtp>,
    dflash: Option<CudaQwen35DFlash>,

    // Pre-allocated Arena scratch buffers on GPU
    pinned_ids: CudaPinnedBuffer,
    pinned_pos: CudaPinnedBuffer,
    token_ids_buf: CudaBuffer,
    pos_buf: CudaBuffer,
    decode_graphs: [Option<CudaGraphExec>; 3],
    verify_graphs: [Option<CudaGraphExec>; MAX_SPEC_WINDOW],
    x: CudaBuffer,
    xb: CudaBuffer,
    xb2: CudaBuffer,
    hmain_buf: CudaBuffer,
    qg_or_qkv: CudaBuffer,
    q_buf: CudaBuffer,
    k_buf: CudaBuffer,
    v_buf: CudaBuffer,
    gate_buf: CudaBuffer,
    alpha_buf: CudaBuffer,
    beta_buf: CudaBuffer,
    beta_act_buf: CudaBuffer,
    g_buf: CudaBuffer,
    hb: CudaBuffer,
    hb2: CudaBuffer,
    xq_scratch: CudaBuffer,
    moe_scratch: Option<CudaMoeScratch>,
    logits_dev: CudaBuffer,
    argmax_dev: CudaBuffer,
    logits_host: Vec<f32>,
}

impl Qwen35CudaRunner {
    pub fn from_gguf(gguf: &GgufFile, max_ctx: usize) -> Result<Self, CudaError> {
        Self::from_gguf_with_kv_type(gguf, max_ctx, KvType::F16)
    }

    pub fn from_gguf_with_kv_type(
        gguf: &GgufFile,
        max_ctx: usize,
        kv_type: KvType,
    ) -> Result<Self, CudaError> {
        let cpu_m = Qwen35Model::from_gguf(gguf)?;
        let cfg = cpu_m.cfg.clone();
        let ctx = CudaContext::new(None)?;
        let kernels = CudaKernels::load(&ctx)?;

        let q_dim = cfg.n_head * cfg.head_dim;
        let qg_dim = 2 * q_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let conv_dim = cfg.conv_dim();
        let hk = cfg.ssm_n_group;
        let hv = cfg.ssm_dt_rank;
        let s_dim = cfg.ssm_state_size;
        let dv_dim = cfg.ssm_head_v_dim();
        let k_gdn_dim = hk * s_dim;
        let v_gdn_dim = cfg.ssm_d_inner;
        let hist_len = cfg.ssm_conv_kernel.saturating_sub(1);

        if kv_type == KvType::Q8_0 && !kv_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidDimensions(format!(
                "Q8_0 KV cache requires kv_dim ({kv_dim}) divisible by 32"
            )));
        }
        let kv_layer_bytes = match kv_type {
            KvType::F16 => max_ctx * kv_dim * 2,
            KvType::Q8_0 => max_ctx * (kv_dim / 32) * 34,
        };

        let tied_output =
            std::ptr::eq(cpu_m.token_embd.bytes.as_ptr(), cpu_m.output.bytes.as_ptr());
        let mut weight_bytes = cpu_m.token_embd.bytes.len()
            + if tied_output {
                0
            } else {
                cpu_m.output.bytes.len()
            };
        let mut state_bytes = 0usize;
        let mut moe_exp_sizes = Vec::new();
        let mut accum_layer_bytes = |l: &Qwen35LayerWeights<'_>, record_moe_offload: bool| {
            match &l.ffn {
                Qwen35FfnWeights::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    weight_bytes += w_gate.bytes.len() + w_up.bytes.len() + w_down.bytes.len();
                }
                Qwen35FfnWeights::Moe(moe) => {
                    weight_bytes += moe_weight_bytes(moe);
                    if record_moe_offload {
                        moe_exp_sizes.push(moe_expert_only_bytes(moe));
                    }
                }
            }
            match &l.attn {
                Qwen35AttnWeights::FullAttn {
                    wqg, wk, wv, wo, ..
                } => {
                    weight_bytes +=
                        wqg.bytes.len() + wk.bytes.len() + wv.bytes.len() + wo.bytes.len();
                    state_bytes += 2 * kv_layer_bytes;
                }
                Qwen35AttnWeights::Gdn {
                    wqkv,
                    wz,
                    w_alpha,
                    w_beta,
                    w_out,
                    ..
                } => {
                    weight_bytes += wqkv.bytes.len()
                        + wz.bytes.len()
                        + w_alpha.bytes.len()
                        + w_beta.bytes.len()
                        + w_out.bytes.len();
                    state_bytes += 2 * (hist_len * conv_dim + hv * s_dim * dv_dim) * 4;
                }
            }
        };
        for l in &cpu_m.layers {
            accum_layer_bytes(l, true);
        }
        if let Some(ref mtp_w) = cpu_m.mtp {
            accum_layer_bytes(&mtp_w.layer, false);
            weight_bytes += mtp_w.eh_proj.bytes.len();
        }

        let (free_vram, _) = ctx.mem_info()?;
        let reserve = if moe_exp_sizes.is_empty() {
            64 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        };
        let needed_bytes = weight_bytes + state_bytes + reserve;
        let expert_profile = if moe_exp_sizes.is_empty() {
            None
        } else {
            try_load_expert_profile(gguf.path(), moe_exp_sizes.len(), cfg.n_expert)
        };
        let Some(moe_placement) = plan_moe_layer_placement(
            free_vram,
            needed_bytes,
            &moe_exp_sizes,
            cfg.n_expert,
            expert_profile.as_ref(),
        ) else {
            return Err(CudaError::OutOfDeviceMemory {
                needed_mib: needed_bytes as f64 / (1024.0 * 1024.0),
                free_mib: free_vram as f64 / (1024.0 * 1024.0),
                max_ctx,
                device: ctx.info().name.clone(),
            });
        };

        let token_embd = upload_mat(&ctx, &cpu_m.token_embd)?;
        let output_norm = ctx.alloc_from_f32(&cpu_m.output_norm)?;
        let output = if tied_output {
            token_embd.clone()
        } else {
            upload_mat(&ctx, &cpu_m.output)?
        };
        let inv_f32: Vec<f32> = cpu_m.rope_inv_freqs.iter().map(|&v| v as f32).collect();
        let rope_inv_freqs = ctx.alloc_from_f32(&inv_f32)?;

        let spec_rows = MAX_SPEC_WINDOW + 1;
        let upload_one_layer = |l: &Qwen35LayerWeights<'_>,
                                host_map_moe: bool,
                                slot_ovr: Option<usize>,
                                prof_row: Option<&[u64]>|
         -> Result<CudaQwen35Layer, CudaError> {
            let attn = match &l.attn {
                Qwen35AttnWeights::FullAttn {
                    q_norm,
                    k_norm,
                    wqg,
                    wk,
                    wv,
                    wo,
                } => CudaQwen35Attn::FullAttn {
                    q_norm: ctx.alloc_from_f32(q_norm)?,
                    k_norm: ctx.alloc_from_f32(k_norm)?,
                    wqg: upload_mat(&ctx, wqg)?,
                    wk: upload_mat(&ctx, wk)?,
                    wv: upload_mat(&ctx, wv)?,
                    wo: upload_mat(&ctx, wo)?,
                    k_cache: ctx.alloc_zeroed(kv_layer_bytes)?,
                    v_cache: ctx.alloc_zeroed(kv_layer_bytes)?,
                },
                Qwen35AttnWeights::Gdn {
                    wqkv,
                    wz,
                    w_alpha,
                    w_beta,
                    conv1d,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_norm,
                    w_out,
                } => CudaQwen35Attn::Gdn {
                    wqkv: upload_mat(&ctx, wqkv)?,
                    wz: upload_mat(&ctx, wz)?,
                    w_alpha: upload_mat(&ctx, w_alpha)?,
                    w_beta: upload_mat(&ctx, w_beta)?,
                    conv1d: ctx.alloc_from_f32(conv1d)?,
                    ssm_a: ctx.alloc_from_f32(ssm_a)?,
                    ssm_dt_bias: ctx.alloc_from_f32(ssm_dt_bias)?,
                    ssm_norm: ctx.alloc_from_f32(ssm_norm)?,
                    w_out: upload_mat(&ctx, w_out)?,
                    conv_hist: ctx.alloc_zeroed(hist_len.max(1) * conv_dim * 4)?,
                    ssm_state: ctx.alloc_zeroed(hv * s_dim * dv_dim * 4)?,
                    conv_snap: ctx.alloc_zeroed(hist_len.max(1) * conv_dim * 4)?,
                    ssm_snap: ctx.alloc_zeroed(hv * s_dim * dv_dim * 4)?,
                    spec_qkv: ctx.alloc_zeroed(spec_rows * conv_dim * 4)?,
                    spec_alpha: ctx.alloc_zeroed(spec_rows * hv * 4)?,
                    spec_beta: ctx.alloc_zeroed(spec_rows * hv * 4)?,
                },
            };
            let ffn = match &l.ffn {
                Qwen35FfnWeights::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => CudaQwen35Ffn::Dense {
                    w_gate: upload_mat(&ctx, w_gate)?,
                    w_up: upload_mat(&ctx, w_up)?,
                    w_down: upload_mat(&ctx, w_down)?,
                },
                Qwen35FfnWeights::Moe(moe) => {
                    CudaQwen35Ffn::Moe(Box::new(CudaMoeLayer::upload_with_offload_and_cache(
                        &ctx,
                        moe,
                        cfg.n_embd,
                        host_map_moe,
                        slot_ovr,
                        prof_row,
                    )?))
                }
            };
            Ok(CudaQwen35Layer {
                attn_norm: ctx.alloc_from_f32(&l.attn_norm)?,
                post_attn_norm: ctx.alloc_from_f32(&l.post_attn_norm)?,
                attn,
                ffn,
            })
        };

        let mut moe_seen = 0usize;
        let mut offload_moe_count = 0usize;
        let mut max_offloaded_sub_exp_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (il, l) in cpu_m.layers.iter().enumerate() {
            let (host_map, slot_ovr, prof_row) = if matches!(l.ffn, Qwen35FfnWeights::Moe(_)) {
                let (hm, so) = moe_placement
                    .get(moe_seen)
                    .copied()
                    .unwrap_or((false, None));
                let pr = expert_profile
                    .as_ref()
                    .and_then(|p| p.layer_scores(moe_seen, cfg.n_expert));
                moe_seen += 1;
                (hm, so, pr)
            } else {
                (false, None, None)
            };
            let uploaded = upload_one_layer(l, host_map, slot_ovr, prof_row)?;
            if let CudaQwen35Ffn::Moe(ref m) = uploaded.ffn
                && m.host_mapped
            {
                offload_moe_count += 1;
                max_offloaded_sub_exp_bytes =
                    max_offloaded_sub_exp_bytes.max(m.max_single_sub_exp_bytes());
            }
            if gguf.shard_count() > 1 && matches!(l.ffn, Qwen35FfnWeights::Moe(_)) {
                gguf.drop_tensor_page_cache(&format!("blk.{il}.ffn_gate_exps.weight"));
                gguf.drop_tensor_page_cache(&format!("blk.{il}.ffn_up_exps.weight"));
                gguf.drop_tensor_page_cache(&format!("blk.{il}.ffn_down_exps.weight"));
            }
            layers.push(uploaded);
        }

        let mtp = if let Some(ref mtp_w) = cpu_m.mtp {
            let eh_proj = upload_mat(&ctx, &mtp_w.eh_proj)?;
            // `P1-3`: Pin MTP fusion projection in Ampere/Ada/Blackwell L2 persisting cache!
            ctx.pin_l2_persisting(eh_proj.ptr(), eh_proj.buf.len());
            Some(CudaQwen35Mtp {
                enorm: ctx.alloc_from_f32(&mtp_w.enorm)?,
                hnorm: ctx.alloc_from_f32(&mtp_w.hnorm)?,
                eh_proj,
                shared_head_norm: ctx.alloc_from_f32(&mtp_w.shared_head_norm)?,
                layer: upload_one_layer(&mtp_w.layer, false, None, None)?,
                hlast: ctx.alloc_zeroed(cfg.n_embd * 4)?,
                last_hmtp: ctx.alloc_zeroed(cfg.n_embd * 4)?,
                fix_seeds: ctx.alloc_zeroed(MAX_SPEC_WINDOW * cfg.n_embd * 4)?,
                mtp_seeds: ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd * 4)?,
                mtp_eh_cat: ctx.alloc_zeroed(MAX_CUDA_BATCH * 2 * cfg.n_embd * 4)?,
                mtp_draft_ids: ctx.alloc_zeroed(MAX_SPEC_WINDOW * 4)?,
                fix_tokens: [0; MAX_SPEC_WINDOW],
                n_fix: 0,
            })
        } else {
            None
        };

        let ff_max = cfg
            .n_ff
            .max(cfg.max_n_ff_exp)
            .max(cfg.max_n_ff_shexp)
            .max(cfg.n_embd);
        let max_cols = (2 * cfg.n_embd)
            .max(ff_max)
            .max(q_dim)
            .max(v_gdn_dim)
            .next_multiple_of(32);

        let pinned_ids = ctx.alloc_pinned(MAX_CUDA_BATCH * 4)?;
        let pinned_pos = ctx.alloc_pinned(4)?;
        let token_ids_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * 4)?;
        let pos_buf = ctx.alloc_zeroed(4)?;
        let x = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd * 4)?;
        let xb = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd.max(q_dim).max(v_gdn_dim) * 4)?;
        let xb2 = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd * 4)?;
        let hmain_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd * 4)?;
        let qg_or_qkv = ctx.alloc_zeroed(MAX_CUDA_BATCH * qg_dim.max(conv_dim) * 4)?;
        let q_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * q_dim.max(k_gdn_dim) * 4)?;
        let k_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * kv_dim.max(k_gdn_dim) * 4)?;
        let v_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * kv_dim.max(v_gdn_dim) * 4)?;
        let gate_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * q_dim.max(v_gdn_dim) * 4)?;
        let alpha_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hv * 4)?;
        let beta_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hv * 4)?;
        let beta_act_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hv * 4)?;
        let g_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hv * 4)?;
        let hb = ctx.alloc_zeroed(MAX_CUDA_BATCH * ff_max.max(1) * 4)?;
        let hb2 = ctx.alloc_zeroed(MAX_CUDA_BATCH * ff_max.max(1) * 4)?;
        let xq_scratch = ctx.alloc_zeroed(MAX_CUDA_BATCH * (max_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let mut moe_scratch = if cfg.n_expert > 0 {
            Some(CudaMoeScratch::alloc_with_stage(
                &ctx,
                cfg.n_embd,
                cfg.n_expert,
                cfg.n_expert_used,
                cfg.max_n_ff_exp,
                max_offloaded_sub_exp_bytes,
            )?)
        } else {
            None
        };
        if let Some(ref mut ms) = moe_scratch
            && offload_moe_count > 0
        {
            let mut moe_refs: Vec<&mut CudaMoeLayer> = layers
                .iter_mut()
                .filter_map(|l| match &mut l.ffn {
                    CudaQwen35Ffn::Moe(m) => Some(m.as_mut()),
                    _ => None,
                })
                .collect();
            ms.hybrid_cpu_miss = HybridCpuMissEngine::try_new(
                &ctx,
                &kernels,
                cfg.n_embd,
                cfg.max_n_ff_exp,
                cfg.n_expert_used,
                &mut moe_refs,
            )?;
        }
        let logits_dev = ctx.alloc_zeroed(spec_rows * cfg.vocab_size * 4)?;
        let argmax_dev = ctx.alloc_zeroed(spec_rows * 4)?;
        ctx.synchronize()?;

        let (free_after, _) = ctx.mem_info()?;
        let vram_bytes = free_vram.saturating_sub(free_after);

        Ok(Self {
            ctx,
            kernels,
            cfg: cfg.clone(),
            max_ctx,
            kv_type,
            vram_bytes,
            model_weight_bytes: weight_bytes,
            host_offloaded_moe_layers: offload_moe_count,
            token_embd,
            output_norm,
            output,
            rope_inv_freqs,
            layers,
            mtp,
            dflash: None,
            pinned_ids,
            pinned_pos,
            token_ids_buf,
            pos_buf,
            decode_graphs: [None, None, None],
            verify_graphs: std::array::from_fn(|_| None),
            x,
            xb,
            xb2,
            hmain_buf,
            qg_or_qkv,
            q_buf,
            k_buf,
            v_buf,
            gate_buf,
            alpha_buf,
            beta_buf,
            beta_act_buf,
            g_buf,
            hb,
            hb2,
            xq_scratch,
            moe_scratch,
            logits_dev,
            argmax_dev,
            logits_host: vec![0.0f32; cfg.vocab_size],
        })
    }

    #[inline]
    pub fn has_builtin_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    #[inline]
    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// `ADR-040`: Attaches a standalone `VARIANT_DFLASH` GGUF block-diffusion drafter
    /// (e.g. `inclusionAI/Qwen3.8-27B-UBTree` converted to `general.architecture == "dflash"`).
    /// Drops any unused built-in `nextn` MTP head to reclaim its VRAM before allocating the drafter.
    pub fn attach_dflash_gguf(&mut self, df_gguf: &GgufFile) -> Result<(), CudaError> {
        let arch = df_gguf.req_str("general.architecture")?;
        if arch != "dflash" {
            return Err(CudaError::UnsupportedArch(format!(
                "expected dflash draft architecture, got '{arch}'"
            )));
        }
        let n_layers = df_gguf.req_usize("dflash.block_count")?;
        let block_size = df_gguf
            .get_meta("dflash.block_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(16);
        let n_embd = df_gguf.req_usize("dflash.embedding_length")?;
        if n_embd != self.cfg.n_embd {
            return Err(CudaError::InvalidDimensions(format!(
                "dflash embedding_length ({n_embd}) != target n_embd ({})",
                self.cfg.n_embd
            )));
        }
        let n_ff = df_gguf.req_usize("dflash.feed_forward_length")?;
        let n_head = df_gguf.req_usize("dflash.attention.head_count")?;
        let n_head_kv = df_gguf
            .get_meta("dflash.attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .unwrap_or(n_head);
        let head_dim = df_gguf
            .get_meta("dflash.attention.key_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(n_embd / n_head.max(1));
        if head_dim == 0
            || head_dim > 256
            || n_head == 0
            || n_head_kv == 0
            || !n_head.is_multiple_of(n_head_kv)
        {
            return Err(CudaError::InvalidDimensions(format!(
                "unsupported dflash attention geometry: n_head={n_head}, n_head_kv={n_head_kv}, head_dim={head_dim}"
            )));
        }
        let rope_dim = df_gguf
            .get_meta("dflash.rope.dimension_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(head_dim);
        let rope_freq_base = df_gguf
            .get_meta("dflash.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(10_000_000.0);
        let rms_eps = df_gguf
            .get_meta("dflash.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let mask_token_id = df_gguf
            .get_meta("tokenizer.ggml.mask_token_id")
            .or_else(|| df_gguf.get_meta("dflash.mask_token_id"))
            .and_then(|v| v.as_usize())
            .ok_or_else(|| {
                CudaError::InvalidDimensions(
                    "dflash GGUF missing tokenizer.ggml.mask_token_id / dflash.mask_token_id"
                        .to_string(),
                )
            })?;
        if mask_token_id >= self.cfg.vocab_size {
            return Err(CudaError::InvalidDimensions(format!(
                "dflash mask_token_id ({mask_token_id}) >= target vocab_size ({})",
                self.cfg.vocab_size
            )));
        }
        let raw_target_layers = df_gguf
            .get_meta("dflash.target_layers")
            .and_then(|v| v.as_usize_array())
            .ok_or_else(|| {
                CudaError::InvalidDimensions(
                    "dflash GGUF missing dflash.target_layers array".to_string(),
                )
            })?;
        if raw_target_layers.is_empty() {
            return Err(CudaError::InvalidDimensions(
                "dflash.target_layers cannot be empty".to_string(),
            ));
        }
        let mut extract_after_layers = Vec::with_capacity(raw_target_layers.len());
        for &id in &raw_target_layers {
            if id == 0 || id > self.cfg.n_layers {
                return Err(CudaError::InvalidDimensions(format!(
                    "dflash.target_layers entry {id} outside 1..={}",
                    self.cfg.n_layers
                )));
            }
            extract_after_layers.push(id - 1);
        }

        // Release built-in `nextn` MTP VRAM before allocating the external DFlash drafter.
        self.mtp = None;
        self.dflash = None;
        self.decode_graphs = [None, None, None];
        self.verify_graphs = std::array::from_fn(|_| None);
        self.ctx.synchronize()?;

        let (free_before, _) = self.ctx.mem_info()?;
        let load_vec_f32 =
            |name: &str, ltag: &str, dims: &[usize]| -> Result<CudaBuffer, CudaError> {
                let (ti, bytes) = df_gguf.req_tensor(name, ltag, dims)?;
                let len: usize = dims.iter().product();
                let mut out = vec![0.0f32; len];
                dequantize_row_bytes(ti.dtype, bytes, &mut out);
                self.ctx.alloc_from_f32(&out)
            };
        let load_mat =
            |name: &str, ltag: &str, cols: usize, rows: usize| -> Result<CudaMat, CudaError> {
                let (ti, bytes) = df_gguf.req_tensor(name, ltag, &[cols, rows])?;
                let mv = RawMatView {
                    name: ti.name.as_str(),
                    bytes,
                    dtype: ti.dtype,
                    rows,
                    cols,
                    row_offset: 0,
                    is_sliced: false,
                    lora_slot: None,
                };
                upload_mat(&self.ctx, &mv)
            };

        let d = n_embd;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let enc_dim = extract_after_layers.len() * d;
        let fc = load_mat("fc.weight", "global", enc_dim, d)?;
        let enc_output_norm = load_vec_f32("enc.output_norm.weight", "global", &[d])?;
        let output_norm = load_vec_f32("output_norm.weight", "global", &[d])?;

        let half_rope = rope_dim / 2;
        let mut inv_f32 = Vec::with_capacity(half_rope);
        let base_f = rope_freq_base as f64;
        for i in 0..half_rope {
            inv_f32.push(base_f.powf(-((2 * i) as f64) / (rope_dim as f64)) as f32);
        }
        let rope_inv_freqs = self.ctx.alloc_from_f32(&inv_f32)?;

        let kv_layer_bytes = self.max_ctx * kv_dim * 2;
        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let ltag = format!("blk.{il}");
            layers.push(CudaQwen35DFlashLayer {
                attn_norm: load_vec_f32(&format!("{ltag}.attn_norm.weight"), &ltag, &[d])?,
                wq: load_mat(&format!("{ltag}.attn_q.weight"), &ltag, d, q_dim)?,
                wk: load_mat(&format!("{ltag}.attn_k.weight"), &ltag, d, kv_dim)?,
                wv: load_mat(&format!("{ltag}.attn_v.weight"), &ltag, d, kv_dim)?,
                wo: load_mat(&format!("{ltag}.attn_output.weight"), &ltag, q_dim, d)?,
                attn_q_norm: load_vec_f32(
                    &format!("{ltag}.attn_q_norm.weight"),
                    &ltag,
                    &[head_dim],
                )?,
                attn_k_norm: load_vec_f32(
                    &format!("{ltag}.attn_k_norm.weight"),
                    &ltag,
                    &[head_dim],
                )?,
                ffn_norm: load_vec_f32(&format!("{ltag}.ffn_norm.weight"), &ltag, &[d])?,
                ffn_gate: load_mat(&format!("{ltag}.ffn_gate.weight"), &ltag, d, n_ff)?,
                ffn_up: load_mat(&format!("{ltag}.ffn_up.weight"), &ltag, d, n_ff)?,
                ffn_down: load_mat(&format!("{ltag}.ffn_down.weight"), &ltag, n_ff, d)?,
                k_cache: self.ctx.alloc_zeroed(kv_layer_bytes)?,
                v_cache: self.ctx.alloc_zeroed(kv_layer_bytes)?,
            });
        }

        let fn_k_ctx_norm_rope_kv = self.ctx.get_function("dflash_k_ctx_norm_rope_kv_f16")?;
        let fn_qk_norm_rope = self.ctx.get_function("dflash_qk_norm_rope_f16round_f32")?;
        let fn_noncausal_attn = self.ctx.get_function("dflash_noncausal_attn_f32")?;

        let max_cols = enc_dim.max(n_ff).max(q_dim).max(d).next_multiple_of(32);
        let max_bs = (MAX_SPEC_WINDOW + 1).max(16);
        let df = CudaQwen35DFlash {
            block_size,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rms_eps,
            mask_token_id: mask_token_id as u32,
            extract_after_layers,
            fn_k_ctx_norm_rope_kv,
            fn_qk_norm_rope,
            fn_noncausal_attn,
            fc,
            enc_output_norm,
            output_norm,
            rope_inv_freqs,
            layers,
            taps_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * enc_dim * 4)?,
            inj_raw_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?,
            inj_g_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?,
            inj_k_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * kv_dim * 4)?,
            inj_v_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * kv_dim * 4)?,
            xq_scratch: self
                .ctx
                .alloc_zeroed(MAX_CUDA_BATCH * (max_cols / 32) * BLOCK_Q8_1_BYTES)?,
            draft_inp_ids: self.ctx.alloc_zeroed(max_bs * 4)?,
            inp_l_buf: self.ctx.alloc_zeroed(max_bs * d * 4)?,
            norm_blk_buf: self.ctx.alloc_zeroed(max_bs * d * 4)?,
            q_blk_buf: self.ctx.alloc_zeroed(max_bs * q_dim * 4)?,
            k_blk_buf: self.ctx.alloc_zeroed(max_bs * kv_dim * 4)?,
            v_blk_buf: self.ctx.alloc_zeroed(max_bs * kv_dim * 4)?,
            attn_blk_buf: self.ctx.alloc_zeroed(max_bs * q_dim * 4)?,
            proj_blk_buf: self.ctx.alloc_zeroed(max_bs * d * 4)?,
            ffn_gate_blk_buf: self.ctx.alloc_zeroed(max_bs * n_ff * 4)?,
            ffn_up_blk_buf: self.ctx.alloc_zeroed(max_bs * n_ff * 4)?,
            draft_ids_dev: self.ctx.alloc_zeroed(max_bs * 4)?,
            pending_inj: None,
        };
        self.ctx.synchronize()?;
        let (free_after, _) = self.ctx.mem_info()?;
        let added = free_before.saturating_sub(free_after);
        self.vram_bytes = self.vram_bytes.saturating_add(added);
        eprintln!(
            "[tm-cuda] qwen35 attached dflash drafter: {} layers, B={}, taps={:?}, +{:.1} MiB VRAM",
            df.layers.len(),
            df.block_size,
            df.extract_after_layers,
            added as f64 / (1024.0 * 1024.0),
        );
        self.dflash = Some(df);
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), CudaError> {
        let zero_layer = |l: &CudaQwen35Layer| -> Result<(), CudaError> {
            match &l.attn {
                CudaQwen35Attn::FullAttn {
                    k_cache, v_cache, ..
                } => {
                    k_cache.zero()?;
                    v_cache.zero()?;
                }
                CudaQwen35Attn::Gdn {
                    conv_hist,
                    ssm_state,
                    ..
                } => {
                    conv_hist.zero()?;
                    ssm_state.zero()?;
                }
            }
            Ok(())
        };
        for l in &self.layers {
            zero_layer(l)?;
        }
        if let Some(ref mut mtp) = self.mtp {
            zero_layer(&mtp.layer)?;
            mtp.hlast.zero()?;
            mtp.last_hmtp.zero()?;
            mtp.n_fix = 0;
        }
        if let Some(ref mut df) = self.dflash {
            for dl in &df.layers {
                dl.k_cache.zero()?;
                dl.v_cache.zero()?;
            }
            df.pending_inj = None;
        }
        self.ctx.synchronize()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_one_layer(
        &self,
        layer: &CudaQwen35Layer,
        n_tok: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        save_spec_gdn: bool,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let conv_dim = self.cfg.conv_dim();
        let hk = self.cfg.ssm_n_group;
        let hv = self.cfg.ssm_dt_rank;
        let s_dim = self.cfg.ssm_state_size;
        let dv_dim = self.cfg.ssm_head_v_dim();
        let k_gdn_dim = hk * s_dim;
        let d_conv = self.cfg.ssm_conv_kernel;
        let is_q8_kv = self.kv_type == KvType::Q8_0;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let can_share_xq = n_tok <= MAX_CUDA_BATCH && d.is_multiple_of(32);

        self.kernels.launch_rms_norm(
            &self.ctx,
            self.x.device_ptr(),
            layer.attn_norm.device_ptr(),
            self.xb.device_ptr(),
            d,
            n_tok,
            self.cfg.rms_eps,
        )?;

        match &layer.attn {
            CudaQwen35Attn::FullAttn {
                q_norm,
                k_norm,
                wqg,
                wk,
                wv,
                wo,
                k_cache,
                v_cache,
            } => {
                let uses_q8 = matches!(
                    wqg.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if can_share_xq && uses_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        self.xb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    wqg,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.qg_or_qkv.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    wk,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.k_buf.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    wv,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.v_buf.device_ptr(),
                    n_tok,
                    false,
                )?;

                {
                    let total = (n_tok * q_dim) as u32;
                    let mut pqg = self.qg_or_qkv.device_ptr();
                    let mut pq = self.q_buf.device_ptr();
                    let mut pg = self.gate_buf.device_ptr();
                    let mut nh = self.cfg.n_head as i32;
                    let mut hd = self.cfg.head_dim as i32;
                    let mut nt = n_tok as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut pqg as *mut CUdeviceptr).cast(),
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pg as *mut CUdeviceptr).cast(),
                        (&mut nh as *mut i32).cast(),
                        (&mut hd as *mut i32).cast(),
                        (&mut nt as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `split_qwen35_q_gate_f32`.
                    unsafe {
                        self.ctx.launch(
                            "split_qwen35_q_gate_f32",
                            self.kernels.split_qwen35_q_gate_f32,
                            (total.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                self.kernels.launch_qk_rms_norm(
                    &self.ctx,
                    self.q_buf.device_ptr(),
                    q_norm.device_ptr(),
                    self.cfg.n_head,
                    self.cfg.head_dim,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
                self.kernels.launch_qk_rms_norm(
                    &self.ctx,
                    self.k_buf.device_ptr(),
                    k_norm.device_ptr(),
                    self.cfg.n_head_kv,
                    self.cfg.head_dim,
                    n_tok,
                    self.cfg.rms_eps,
                )?;

                self.kernels.launch_rope_qk(
                    &self.ctx,
                    self.q_buf.device_ptr(),
                    self.k_buf.device_ptr(),
                    self.rope_inv_freqs.device_ptr(),
                    self.cfg.n_head,
                    self.cfg.n_head_kv,
                    self.cfg.head_dim,
                    self.cfg.rope_dim,
                    2, // NeoX partial RoPE
                    start_pos,
                    pos_dev_ptr,
                    n_tok,
                )?;

                if is_q8_kv {
                    self.kernels.launch_write_kv_q8_0(
                        &self.ctx,
                        self.k_buf.device_ptr(),
                        self.v_buf.device_ptr(),
                        k_cache.device_ptr(),
                        v_cache.device_ptr(),
                        kv_dim,
                        start_pos,
                        pos_dev_ptr,
                        n_tok,
                    )?;
                } else {
                    self.kernels.launch_write_kv_f16(
                        &self.ctx,
                        self.k_buf.device_ptr(),
                        self.v_buf.device_ptr(),
                        k_cache.device_ptr(),
                        v_cache.device_ptr(),
                        kv_dim,
                        start_pos,
                        pos_dev_ptr,
                        n_tok,
                    )?;
                }

                self.kernels.launch_flash_attn_gqa(
                    &self.ctx,
                    self.q_buf.device_ptr(),
                    k_cache.device_ptr(),
                    v_cache.device_ptr(),
                    self.xb.device_ptr(),
                    is_q8_kv,
                    self.cfg.n_head,
                    self.cfg.n_head_kv,
                    self.cfg.head_dim,
                    start_pos,
                    pos_dev_ptr,
                    n_tok,
                    0,
                    attn_scale,
                    0.0,
                )?;

                self.kernels.launch_sigmoid_gate_mul(
                    &self.ctx,
                    self.xb.device_ptr(),
                    self.gate_buf.device_ptr(),
                    n_tok * q_dim,
                )?;

                self.kernels.launch_linear(
                    &self.ctx,
                    wo,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    false,
                    self.xb2.device_ptr(),
                    n_tok,
                    false,
                )?;
            }
            CudaQwen35Attn::Gdn {
                wqkv,
                wz,
                w_alpha,
                w_beta,
                conv1d,
                ssm_a,
                ssm_dt_bias,
                ssm_norm,
                w_out,
                conv_hist,
                ssm_state,
                conv_snap,
                ssm_snap,
                spec_qkv,
                spec_alpha,
                spec_beta,
            } => {
                let uses_q8 = matches!(
                    wqkv.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if can_share_xq && uses_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        self.xb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    wqkv,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.qg_or_qkv.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    wz,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.gate_buf.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    w_alpha,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.alpha_buf.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    w_beta,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && uses_q8,
                    self.beta_buf.device_ptr(),
                    n_tok,
                    false,
                )?;

                let (opt_conv_snap, opt_state_snap) = if save_spec_gdn {
                    let bytes_qkv = n_tok * conv_dim * 4;
                    let bytes_ab = n_tok * hv * 4;
                    self.kernels.launch_copy_2d_rows(
                        &self.ctx,
                        spec_qkv.device_ptr(),
                        self.qg_or_qkv.device_ptr(),
                        bytes_qkv / 4,
                        bytes_qkv / 4,
                        bytes_qkv / 4,
                        1,
                    )?;
                    self.kernels.launch_copy_2d_rows(
                        &self.ctx,
                        spec_alpha.device_ptr(),
                        self.alpha_buf.device_ptr(),
                        bytes_ab / 4,
                        bytes_ab / 4,
                        bytes_ab / 4,
                        1,
                    )?;
                    self.kernels.launch_copy_2d_rows(
                        &self.ctx,
                        spec_beta.device_ptr(),
                        self.beta_buf.device_ptr(),
                        bytes_ab / 4,
                        bytes_ab / 4,
                        bytes_ab / 4,
                        1,
                    )?;
                    (conv_snap.device_ptr(), ssm_snap.device_ptr())
                } else {
                    (0, 0)
                };

                if n_tok == 1 && !save_spec_gdn {
                    self.launch_gdn_recurrence_one_step(
                        self.qg_or_qkv.device_ptr(),
                        self.alpha_buf.device_ptr(),
                        self.beta_buf.device_ptr(),
                        self.xb.device_ptr(),
                        conv_hist.device_ptr(),
                        conv1d.device_ptr(),
                        ssm_a.device_ptr(),
                        ssm_dt_bias.device_ptr(),
                        ssm_state.device_ptr(),
                        conv_dim,
                        d_conv,
                        k_gdn_dim,
                        hk,
                        hv,
                        s_dim,
                        dv_dim,
                    )?;
                    let mut py = self.xb.device_ptr();
                    let mut pz = self.gate_buf.device_ptr();
                    let mut pnw = ssm_norm.device_ptr();
                    let mut cdv = dv_dim as i32;
                    let mut eps = self.cfg.rms_eps;
                    let mut args: [*mut c_void; 5] = [
                        (&mut py as *mut CUdeviceptr).cast(),
                        (&mut pz as *mut CUdeviceptr).cast(),
                        (&mut pnw as *mut CUdeviceptr).cast(),
                        (&mut cdv as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                    ];
                    // SAFETY: Matches `gdn_rms_norm_gated_f32`.
                    unsafe {
                        self.ctx.launch(
                            "gdn_rms_norm_gated_f32",
                            self.kernels.gdn_rms_norm_gated_f32,
                            (hv as u32, 1, 1),
                            (32, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                } else {
                    self.kernels.launch_gdn_multi_step(
                        &self.ctx,
                        self.qg_or_qkv.device_ptr(),
                        self.gate_buf.device_ptr(),
                        self.alpha_buf.device_ptr(),
                        self.beta_buf.device_ptr(),
                        conv_hist.device_ptr(),
                        conv_hist.device_ptr(),
                        opt_conv_snap,
                        conv1d.device_ptr(),
                        ssm_a.device_ptr(),
                        ssm_dt_bias.device_ptr(),
                        ssm_norm.device_ptr(),
                        ssm_state.device_ptr(),
                        ssm_state.device_ptr(),
                        opt_state_snap,
                        self.q_buf.device_ptr(),
                        self.k_buf.device_ptr(),
                        self.v_buf.device_ptr(),
                        self.g_buf.device_ptr(),
                        self.beta_act_buf.device_ptr(),
                        self.xb.device_ptr(),
                        conv_dim,
                        d_conv,
                        hk,
                        hv,
                        s_dim,
                        dv_dim,
                        self.cfg.rms_eps,
                        0, // SiLU output gate for Qwen3.5 / Qwen3.6
                        n_tok,
                    )?;
                }

                self.kernels.launch_linear(
                    &self.ctx,
                    w_out,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    false,
                    self.xb2.device_ptr(),
                    n_tok,
                    false,
                )?;
            }
        }

        self.kernels.launch_add_scaled(
            &self.ctx,
            self.x.device_ptr(),
            self.xb2.device_ptr(),
            1.0,
            n_tok * d,
        )?;

        self.kernels.launch_rms_norm(
            &self.ctx,
            self.x.device_ptr(),
            layer.post_attn_norm.device_ptr(),
            self.xb.device_ptr(),
            d,
            n_tok,
            self.cfg.rms_eps,
        )?;
        match &layer.ffn {
            CudaQwen35Ffn::Dense {
                w_gate,
                w_up,
                w_down,
            } => {
                let ffn_uses_q8 = matches!(
                    w_gate.dtype,
                    DType::Q2_0 | DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if can_share_xq && ffn_uses_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        self.xb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    w_gate,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && ffn_uses_q8,
                    self.hb.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    w_up,
                    self.xb.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    can_share_xq && ffn_uses_q8,
                    self.hb2.device_ptr(),
                    n_tok,
                    false,
                )?;
                let down_uses_q8 = matches!(
                    w_down.dtype,
                    DType::Q2_0 | DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if n_tok <= MAX_CUDA_BATCH
                    && (n_tok <= crate::kernels::MMVQ_MAX_TOK
                        || crate::kernels::is_mmq_dtype(w_down.dtype, self.cfg.n_ff))
                    && down_uses_q8
                    && self.cfg.n_ff.is_multiple_of(32)
                {
                    self.kernels.launch_swiglu_quantize_q8_1(
                        &self.ctx,
                        self.hb.device_ptr(),
                        self.hb2.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        self.cfg.n_ff,
                        n_tok,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        w_down,
                        self.hb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        true,
                        self.xb2.device_ptr(),
                        n_tok,
                        false,
                    )?;
                } else {
                    self.kernels.launch_swiglu(
                        &self.ctx,
                        self.hb.device_ptr(),
                        self.hb2.device_ptr(),
                        n_tok * self.cfg.n_ff,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        w_down,
                        self.hb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        false,
                        self.xb2.device_ptr(),
                        n_tok,
                        false,
                    )?;
                }
            }
            CudaQwen35Ffn::Moe(moe) => {
                let scratch = self.moe_scratch.as_ref().ok_or_else(|| {
                    CudaError::InvalidDimensions(
                        "Qwen3.5 MoE layer present without CudaMoeScratch".to_string(),
                    )
                })?;
                moe.encode(
                    &self.ctx,
                    &self.kernels,
                    scratch,
                    self.xq_scratch.device_ptr(),
                    self.hb.device_ptr(),
                    self.hb2.device_ptr(),
                    self.xb.device_ptr(),
                    self.xb2.device_ptr(),
                    d,
                    n_tok,
                )?;
            }
        }
        self.kernels.launch_add_scaled(
            &self.ctx,
            self.x.device_ptr(),
            self.xb2.device_ptr(),
            1.0,
            n_tok * d,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gdn_recurrence_one_step(
        &self,
        qkv_t: CUdeviceptr,
        alpha_t: CUdeviceptr,
        beta_t: CUdeviceptr,
        y_t: CUdeviceptr,
        conv_hist_ptr: CUdeviceptr,
        conv1d_ptr: CUdeviceptr,
        ssm_a_ptr: CUdeviceptr,
        ssm_dt_bias_ptr: CUdeviceptr,
        ssm_state_ptr: CUdeviceptr,
        conv_dim: usize,
        d_conv: usize,
        k_gdn_dim: usize,
        hk: usize,
        hv: usize,
        s_dim: usize,
        dv_dim: usize,
    ) -> Result<(), CudaError> {
        {
            let mut pqkv = qkv_t;
            let mut phist = conv_hist_ptr;
            let mut pcw = conv1d_ptr;
            let mut pq = self.q_buf.device_ptr();
            let mut pk = self.k_buf.device_ptr();
            let mut pv = self.v_buf.device_ptr();
            let mut cd = conv_dim as i32;
            let mut dc = d_conv as i32;
            let mut kd = k_gdn_dim as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut pqkv as *mut CUdeviceptr).cast(),
                (&mut phist as *mut CUdeviceptr).cast(),
                (&mut pcw as *mut CUdeviceptr).cast(),
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut pk as *mut CUdeviceptr).cast(),
                (&mut pv as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut dc as *mut i32).cast(),
                (&mut kd as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_conv1d_silu_split_step_f32`.
            unsafe {
                self.ctx.launch(
                    "gdn_conv1d_silu_split_step_f32",
                    self.kernels.gdn_conv1d_silu_split_step_f32,
                    ((conv_dim as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        {
            let mut pq = self.q_buf.device_ptr();
            let mut pk = self.k_buf.device_ptr();
            let mut sd = s_dim as i32;
            let mut eps = self.cfg.rms_eps;
            let mut args: [*mut c_void; 4] = [
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut pk as *mut CUdeviceptr).cast(),
                (&mut sd as *mut i32).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            // SAFETY: Matches `gdn_l2_norm_qk_f32`.
            unsafe {
                self.ctx.launch(
                    "gdn_l2_norm_qk_f32",
                    self.kernels.gdn_l2_norm_qk_f32,
                    (hk as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        {
            let mut pa = alpha_t;
            let mut pb = beta_t;
            let mut psa = ssm_a_ptr;
            let mut pdb = ssm_dt_bias_ptr;
            let mut pg = self.g_buf.device_ptr();
            let mut pbo = self.beta_act_buf.device_ptr();
            let mut chv = hv as i32;
            let mut args: [*mut c_void; 7] = [
                (&mut pa as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut psa as *mut CUdeviceptr).cast(),
                (&mut pdb as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbo as *mut CUdeviceptr).cast(),
                (&mut chv as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_gates_f32`.
            unsafe {
                self.ctx.launch(
                    "gdn_gates_f32",
                    self.kernels.gdn_gates_f32,
                    ((hv as u32).div_ceil(64), 1, 1),
                    (64, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        {
            let mut pst = ssm_state_ptr;
            let mut pq = self.q_buf.device_ptr();
            let mut pk = self.k_buf.device_ptr();
            let mut pv = self.v_buf.device_ptr();
            let mut pg = self.g_buf.device_ptr();
            let mut pb = self.beta_act_buf.device_ptr();
            let mut py = y_t;
            let mut chk = hk as i32;
            let mut chv = hv as i32;
            let mut csd = s_dim as i32;
            let mut cdv = dv_dim as i32;
            let mut args: [*mut c_void; 11] = [
                (&mut pst as *mut CUdeviceptr).cast(),
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut pk as *mut CUdeviceptr).cast(),
                (&mut pv as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut py as *mut CUdeviceptr).cast(),
                (&mut chk as *mut i32).cast(),
                (&mut chv as *mut i32).cast(),
                (&mut csd as *mut i32).cast(),
                (&mut cdv as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_recurrence_step_f32` (ADR-042 16-col 64B-coalesced).
            unsafe {
                self.ctx.launch(
                    "gdn_recurrence_step_f32",
                    self.kernels.gdn_recurrence_step_f32,
                    (hv as u32, (dv_dim as u32).div_ceil(16), 1),
                    (32, 8, 1),
                    0,
                    &mut args,
                )
            }
        }
    }

    fn maybe_capture_dflash_tap(&self, il: usize, n_tok: usize) -> Result<(), CudaError> {
        let Some(ref df) = self.dflash else {
            return Ok(());
        };
        let d = self.cfg.n_embd;
        let enc_dim = df.extract_after_layers.len() * d;
        for (t_idx, &tap_il) in df.extract_after_layers.iter().enumerate() {
            if tap_il == il {
                let dst = df.taps_buf.device_ptr() + (t_idx * d * 4) as u64;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    dst,
                    self.x.device_ptr(),
                    d,
                    enc_dim,
                    d,
                    n_tok,
                )?;
            }
        }
        Ok(())
    }

    fn encode_dflash_inject(&self, start_pos: usize, count: usize) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let Some(ref df) = self.dflash else {
            return Ok(());
        };
        let d = self.cfg.n_embd;
        self.kernels.launch_linear(
            &self.ctx,
            &df.fc,
            df.taps_buf.device_ptr(),
            df.xq_scratch.device_ptr(),
            false,
            df.inj_raw_buf.device_ptr(),
            count,
            false,
        )?;
        self.kernels.launch_rms_norm(
            &self.ctx,
            df.inj_raw_buf.device_ptr(),
            df.enc_output_norm.device_ptr(),
            df.inj_g_buf.device_ptr(),
            d,
            count,
            df.rms_eps,
        )?;
        let can_share_xq = count <= MAX_CUDA_BATCH && d.is_multiple_of(32);
        let mut xq_ready = false;
        for dl in &df.layers {
            let uses_q8 = matches!(
                dl.wk.dtype,
                DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
            );
            if can_share_xq && uses_q8 && !xq_ready {
                self.kernels.launch_quantize_q8_1(
                    &self.ctx,
                    df.inj_g_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    d,
                    count,
                )?;
                xq_ready = true;
            }
            self.kernels.launch_linear(
                &self.ctx,
                &dl.wk,
                df.inj_g_buf.device_ptr(),
                df.xq_scratch.device_ptr(),
                xq_ready && uses_q8,
                df.inj_k_buf.device_ptr(),
                count,
                false,
            )?;
            let v_uses_q8 = matches!(
                dl.wv.dtype,
                DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
            );
            self.kernels.launch_linear(
                &self.ctx,
                &dl.wv,
                df.inj_g_buf.device_ptr(),
                df.xq_scratch.device_ptr(),
                xq_ready && v_uses_q8,
                df.inj_v_buf.device_ptr(),
                count,
                false,
            )?;
            let mut pk = df.inj_k_buf.device_ptr();
            let mut pv = df.inj_v_buf.device_ptr();
            let mut pnw = dl.attn_k_norm.device_ptr();
            let mut pinv = df.rope_inv_freqs.device_ptr();
            let mut pkc = dl.k_cache.device_ptr();
            let mut pvc = dl.v_cache.device_ptr();
            let mut nhkv = df.n_head_kv as i32;
            let mut hd = df.head_dim as i32;
            let mut rd = df.rope_dim as i32;
            let mut sp = start_pos as i32;
            let mut eps = df.rms_eps;
            let mut args: [*mut c_void; 11] = [
                (&mut pk as *mut CUdeviceptr).cast(),
                (&mut pv as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut pinv as *mut CUdeviceptr).cast(),
                (&mut pkc as *mut CUdeviceptr).cast(),
                (&mut pvc as *mut CUdeviceptr).cast(),
                (&mut nhkv as *mut i32).cast(),
                (&mut hd as *mut i32).cast(),
                (&mut rd as *mut i32).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            // SAFETY: Matches `dflash_k_ctx_norm_rope_kv_f16` kernel signature.
            unsafe {
                self.ctx.launch(
                    "dflash_k_ctx_norm_rope_kv_f16",
                    df.fn_k_ctx_norm_rope_kv,
                    (df.n_head_kv as u32, count as u32, 1),
                    (128, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    fn encode_chunk(
        &self,
        n_tok: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        preloaded_embed: bool,
        compute_last_logits: bool,
        compute_argmax: bool,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        if !preloaded_embed {
            self.kernels.launch_embed(
                &self.ctx,
                &self.token_embd,
                self.token_ids_buf.device_ptr(),
                self.x.device_ptr(),
                n_tok,
                1.0,
            )?;
        }

        for (il, layer) in self.layers.iter().enumerate() {
            self.encode_one_layer(layer, n_tok, start_pos, pos_dev_ptr, false)?;
            self.maybe_capture_dflash_tap(il, n_tok)?;
        }

        if self.mtp.is_some() {
            self.kernels.launch_rms_norm(
                &self.ctx,
                self.x.device_ptr(),
                self.output_norm.device_ptr(),
                self.hmain_buf.device_ptr(),
                d,
                n_tok,
                self.cfg.rms_eps,
            )?;
        }

        if compute_last_logits {
            let normed_last = if self.mtp.is_some() {
                self.hmain_buf.device_ptr() + ((n_tok - 1) * d * 4) as u64
            } else {
                let last_x = self.x.device_ptr() + ((n_tok - 1) * d * 4) as u64;
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    last_x,
                    self.output_norm.device_ptr(),
                    self.xb.device_ptr(),
                    d,
                    1,
                    self.cfg.rms_eps,
                )?;
                self.xb.device_ptr()
            };
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                normed_last,
                self.xq_scratch.device_ptr(),
                false,
                self.logits_dev.device_ptr(),
                1,
                false,
            )?;
            if compute_argmax {
                self.kernels.launch_argmax(
                    &self.ctx,
                    self.logits_dev.device_ptr(),
                    self.argmax_dev.device_ptr(),
                    self.cfg.vocab_size,
                )?;
            }
        }
        if let Some(ref ms) = self.moe_scratch
            && let Some(ref hyb) = ms.hybrid_cpu_miss
        {
            self.kernels.launch_moe_hybrid_mark_step_done(
                &self.ctx,
                hyb.mailbox.device_ptr(),
                hyb.d_step_seq.device_ptr(),
            )?;
        }
        Ok(())
    }

    fn encode_mtp_chunk(
        &self,
        mtp: &CudaQwen35Mtp,
        token_ids_ptr: CUdeviceptr,
        seeds_ptr: CUdeviceptr,
        n_tok: usize,
        start_pos: usize,
        draft_out_slot: Option<usize>,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        self.kernels.launch_embed(
            &self.ctx,
            &self.token_embd,
            token_ids_ptr,
            self.xb2.device_ptr(),
            n_tok,
            1.0,
        )?;
        self.kernels.launch_mtp_rms_norm_cat2(
            &self.ctx,
            self.xb2.device_ptr(),
            mtp.enorm.device_ptr(),
            seeds_ptr,
            mtp.hnorm.device_ptr(),
            mtp.mtp_eh_cat.device_ptr(),
            d,
            self.cfg.rms_eps,
            n_tok,
        )?;
        self.kernels.launch_linear(
            &self.ctx,
            &mtp.eh_proj,
            mtp.mtp_eh_cat.device_ptr(),
            self.xq_scratch.device_ptr(),
            false,
            self.x.device_ptr(),
            n_tok,
            false,
        )?;

        self.encode_one_layer(&mtp.layer, n_tok, start_pos, 0, false)?;

        if let Some(slot) = draft_out_slot {
            let last_x = self.x.device_ptr() + ((n_tok - 1) * d * 4) as u64;
            self.kernels.launch_rms_norm(
                &self.ctx,
                last_x,
                mtp.shared_head_norm.device_ptr(),
                mtp.last_hmtp.device_ptr(),
                d,
                1,
                self.cfg.rms_eps,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                mtp.last_hmtp.device_ptr(),
                self.xq_scratch.device_ptr(),
                false,
                self.logits_dev.device_ptr(),
                1,
                false,
            )?;
            self.kernels.launch_argmax(
                &self.ctx,
                self.logits_dev.device_ptr(),
                mtp.mtp_draft_ids.device_ptr() + (slot * 4) as u64,
                self.cfg.vocab_size,
            )?;
        }
        Ok(())
    }

    fn restore_and_replay_gdn_states(&self, committed: usize) -> Result<(), CudaError> {
        let conv_dim = self.cfg.conv_dim();
        let hk = self.cfg.ssm_n_group;
        let hv = self.cfg.ssm_dt_rank;
        let s_dim = self.cfg.ssm_state_size;
        let dv_dim = self.cfg.ssm_head_v_dim();
        let d_conv = self.cfg.ssm_conv_kernel;

        for layer in &self.layers {
            if let CudaQwen35Attn::Gdn {
                conv1d,
                ssm_a,
                ssm_dt_bias,
                ssm_norm,
                conv_hist,
                ssm_state,
                conv_snap,
                ssm_snap,
                spec_qkv,
                spec_alpha,
                spec_beta,
                ..
            } = &layer.attn
            {
                if committed == 0 {
                    conv_hist.copy_from_device(conv_snap, conv_snap.len())?;
                    ssm_state.copy_from_device(ssm_snap, ssm_snap.len())?;
                } else {
                    self.kernels.launch_gdn_multi_step(
                        &self.ctx,
                        spec_qkv.device_ptr(),
                        0,
                        spec_alpha.device_ptr(),
                        spec_beta.device_ptr(),
                        conv_snap.device_ptr(),
                        conv_hist.device_ptr(),
                        0,
                        conv1d.device_ptr(),
                        ssm_a.device_ptr(),
                        ssm_dt_bias.device_ptr(),
                        ssm_norm.device_ptr(),
                        ssm_snap.device_ptr(),
                        ssm_state.device_ptr(),
                        0,
                        self.q_buf.device_ptr(),
                        self.k_buf.device_ptr(),
                        self.v_buf.device_ptr(),
                        self.g_buf.device_ptr(),
                        self.beta_act_buf.device_ptr(),
                        0, // skip output RMSNorm on rollback replay
                        conv_dim,
                        d_conv,
                        hk,
                        hv,
                        s_dim,
                        dv_dim,
                        self.cfg.rms_eps,
                        0,
                        committed,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn run_decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
        compute_argmax: bool,
    ) -> Result<(), CudaError> {
        if let Some((inj_p, inj_c)) = self.dflash.as_mut().and_then(|df| df.pending_inj.take()) {
            self.encode_dflash_inject(inj_p, inj_c)?;
        }
        self.pinned_ids.write_u32_at(0, &[token_id]);
        self.pinned_pos.write_u32_at(0, &[pos as u32]);
        self.token_ids_buf
            .copy_from_pinned_async(0, &self.pinned_ids, 0, 4)?;
        self.pos_buf
            .copy_from_pinned_async(0, &self.pinned_pos, 0, 4)?;
        let slot = if !compute_logits {
            0
        } else if !compute_argmax {
            1
        } else {
            2
        };
        if self.decode_graphs[slot].is_none() {
            let pos_ptr = self.pos_buf.device_ptr();
            let ctx = self.ctx.clone();
            let g = CudaGraphExec::capture(&ctx, || {
                self.encode_chunk(1, 0, pos_ptr, false, compute_logits, compute_argmax)
            })?;
            self.decode_graphs[slot] = Some(g);
        }
        let hybrid_step = if let Some(ref ms) = self.moe_scratch
            && let Some(ref hyb) = ms.hybrid_cpu_miss
        {
            Some(hyb.arm_graph_step()?)
        } else {
            None
        };
        self.decode_graphs[slot]
            .as_ref()
            .expect("captured qwen35 decode graph")
            .launch()?;
        if let (Some(expected_step), Some(ms)) = (hybrid_step, &self.moe_scratch)
            && let Some(ref hyb) = ms.hybrid_cpu_miss
        {
            hyb.drain_until_step_done(expected_step, &self.ctx)?;
        }
        if let Some(ref mut df) = self.dflash {
            df.pending_inj = Some((pos, 1));
        }
        if let Some(ref mut mtp) = self.mtp {
            let d = self.cfg.n_embd;
            if mtp.n_fix < MAX_SPEC_WINDOW {
                let slot = mtp.n_fix;
                mtp.fix_tokens[slot] = token_id;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    mtp.fix_seeds.device_ptr() + (slot * d * 4) as u64,
                    mtp.hlast.device_ptr(),
                    d,
                    d,
                    d,
                    1,
                )?;
                mtp.n_fix += 1;
            }
            mtp.hlast.copy_from_device(&self.hmain_buf, d * 4)?;
        }
        Ok(())
    }

    /// Evaluates `[x_tok, drafts...]` (`w = 1 + drafts.len()`) on the main trunk with GDN snapshot/replay!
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
            return Ok((1, 0));
        }
        let d_len = drafts.len().min(MAX_SPEC_WINDOW);
        let w = 1 + d_len;
        if pos + w > self.max_ctx {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((1, 0));
        }

        let mut win = [0u32; MAX_SPEC_WINDOW + 1];
        win[0] = x_tok;
        win[1..w].copy_from_slice(&drafts[..d_len]);
        self.pinned_ids.write_u32_at(0, &win[..w]);
        self.pinned_pos.write_u32_at(0, &[pos as u32]);
        self.token_ids_buf
            .copy_from_pinned_async(0, &self.pinned_ids, 0, w * 4)?;
        self.pos_buf
            .copy_from_pinned_async(0, &self.pinned_pos, 0, 4)?;

        let d = self.cfg.n_embd;
        let g_slot = d_len - 1;
        if self.verify_graphs[g_slot].is_none() {
            let pos_ptr = self.pos_buf.device_ptr();
            let ctx = self.ctx.clone();
            let g = CudaGraphExec::capture(&ctx, || {
                self.kernels.launch_embed(
                    &self.ctx,
                    &self.token_embd,
                    self.token_ids_buf.device_ptr(),
                    self.x.device_ptr(),
                    w,
                    1.0,
                )?;
                for (il, layer) in self.layers.iter().enumerate() {
                    self.encode_one_layer(layer, w, 0, pos_ptr, true)?;
                    self.maybe_capture_dflash_tap(il, w)?;
                }
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    self.x.device_ptr(),
                    self.output_norm.device_ptr(),
                    self.hmain_buf.device_ptr(),
                    d,
                    w,
                    self.cfg.rms_eps,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    &self.output,
                    self.hmain_buf.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    false,
                    self.logits_dev.device_ptr(),
                    w,
                    false,
                )?;
                self.kernels.launch_argmax_rows(
                    &self.ctx,
                    self.logits_dev.device_ptr(),
                    self.argmax_dev.device_ptr(),
                    self.cfg.vocab_size,
                    w,
                )?;
                if let Some(ref ms) = self.moe_scratch
                    && let Some(ref hyb) = ms.hybrid_cpu_miss
                {
                    self.kernels.launch_moe_hybrid_mark_step_done(
                        &self.ctx,
                        hyb.mailbox.device_ptr(),
                        hyb.d_step_seq.device_ptr(),
                    )?;
                }
                Ok(())
            })?;
            self.verify_graphs[g_slot] = Some(g);
        }
        let hybrid_step = if let Some(ref ms) = self.moe_scratch
            && let Some(ref hyb) = ms.hybrid_cpu_miss
        {
            Some(hyb.arm_graph_step()?)
        } else {
            None
        };
        self.verify_graphs[g_slot]
            .as_ref()
            .expect("captured qwen35 verify graph")
            .launch()?;
        if let (Some(expected_step), Some(ms)) = (hybrid_step, &self.moe_scratch)
            && let Some(ref hyb) = ms.hybrid_cpu_miss
        {
            hyb.drain_until_step_done(expected_step, &self.ctx)?;
        }

        let mut picks = [0u32; MAX_SPEC_WINDOW + 1];
        // SAFETY: `[u32]` is POD; `w <= MAX_SPEC_WINDOW + 1`.
        let pick_bytes =
            unsafe { core::slice::from_raw_parts_mut(picks.as_mut_ptr().cast::<u8>(), w * 4) };
        self.argmax_dev.copy_to_bytes(pick_bytes)?;

        let mut accepted = 0usize;
        while accepted < d_len && picks[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let committed = accepted + 1;
        out_committed.clear();
        out_committed.extend_from_slice(&picks[..committed]);

        if committed < w {
            self.restore_and_replay_gdn_states(committed)?;
        }

        if let Some(ref mut df) = self.dflash {
            df.pending_inj = Some((pos, committed));
        }

        if let Some(ref mut mtp) = self.mtp {
            mtp.n_fix = accepted;
            mtp.fix_tokens[..accepted].copy_from_slice(&drafts[..accepted]);
            if accepted > 0 {
                mtp.fix_seeds
                    .copy_from_device(&self.hmain_buf, accepted * d * 4)?;
            }
            self.kernels.launch_copy_2d_rows(
                &self.ctx,
                mtp.hlast.device_ptr(),
                self.hmain_buf.device_ptr() + (accepted * d * 4) as u64,
                d,
                d,
                d,
                1,
            )?;
        }

        Ok((committed, accepted))
    }

    /// `ADR-040`: Runs a 1-pass parallel block-diffusion `VARIANT_DFLASH` speculative step
    /// (`flush pending_inj -> 5-layer non-causal draft block -> verify_graphs + GDN replay`).
    pub fn spec_step_dflash_greedy(
        &mut self,
        x_tok: u32,
        pos: usize,
        draft_len: usize,
        out_committed: &mut Vec<u32>,
    ) -> Result<(usize, usize), CudaError> {
        let Some(block_size) = self.dflash.as_ref().map(|df| df.block_size) else {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((0, 0));
        };
        let d_max = draft_len
            .min(MAX_SPEC_WINDOW)
            .min(block_size.saturating_sub(1));
        if d_max == 0 || pos + 1 + d_max > self.max_ctx {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((0, 0));
        }

        if let Some((inj_p, inj_c)) = self.dflash.as_mut().and_then(|df| df.pending_inj.take()) {
            self.encode_dflash_inject(inj_p, inj_c)?;
        }

        let bs = 1 + d_max;
        let d = self.cfg.n_embd;
        let mask_id = self.dflash.as_ref().expect("dflash present").mask_token_id;
        let mut blk_ids = [mask_id; MAX_SPEC_WINDOW + 1];
        blk_ids[0] = x_tok;
        self.pinned_ids.write_u32_at(0, &blk_ids[..bs]);

        {
            let df = self.dflash.as_ref().expect("dflash present");
            df.draft_inp_ids
                .copy_from_pinned_async(0, &self.pinned_ids, 0, bs * 4)?;
            self.kernels.launch_embed(
                &self.ctx,
                &self.token_embd,
                df.draft_inp_ids.device_ptr(),
                df.inp_l_buf.device_ptr(),
                bs,
                1.0,
            )?;

            let can_share_xq = bs <= MAX_CUDA_BATCH && d.is_multiple_of(32);
            for dl in &df.layers {
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    df.inp_l_buf.device_ptr(),
                    dl.attn_norm.device_ptr(),
                    df.norm_blk_buf.device_ptr(),
                    d,
                    bs,
                    df.rms_eps,
                )?;
                let wq_q8 = matches!(
                    dl.wq.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                let wk_q8 = matches!(
                    dl.wk.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                let wv_q8 = matches!(
                    dl.wv.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                let any_qkv_q8 = can_share_xq && (wq_q8 || wk_q8 || wv_q8);
                if any_qkv_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        df.norm_blk_buf.device_ptr(),
                        df.xq_scratch.device_ptr(),
                        d,
                        bs,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    &dl.wq,
                    df.norm_blk_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    any_qkv_q8 && wq_q8,
                    df.q_blk_buf.device_ptr(),
                    bs,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    &dl.wk,
                    df.norm_blk_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    any_qkv_q8 && wk_q8,
                    df.k_blk_buf.device_ptr(),
                    bs,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    &dl.wv,
                    df.norm_blk_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    any_qkv_q8 && wv_q8,
                    df.v_blk_buf.device_ptr(),
                    bs,
                    false,
                )?;

                {
                    let mut pq = df.q_blk_buf.device_ptr();
                    let mut pk = df.k_blk_buf.device_ptr();
                    let mut pv = df.v_blk_buf.device_ptr();
                    let mut pqn = dl.attn_q_norm.device_ptr();
                    let mut pkn = dl.attn_k_norm.device_ptr();
                    let mut pinv = df.rope_inv_freqs.device_ptr();
                    let mut nh = df.n_head as i32;
                    let mut nhkv = df.n_head_kv as i32;
                    let mut hd = df.head_dim as i32;
                    let mut rd = df.rope_dim as i32;
                    let mut p0 = pos as i32;
                    let mut eps = df.rms_eps;
                    let mut args: [*mut c_void; 12] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pqn as *mut CUdeviceptr).cast(),
                        (&mut pkn as *mut CUdeviceptr).cast(),
                        (&mut pinv as *mut CUdeviceptr).cast(),
                        (&mut nh as *mut i32).cast(),
                        (&mut nhkv as *mut i32).cast(),
                        (&mut hd as *mut i32).cast(),
                        (&mut rd as *mut i32).cast(),
                        (&mut p0 as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                    ];
                    // SAFETY: Matches `dflash_qk_norm_rope_f16round_f32` kernel signature.
                    unsafe {
                        self.ctx.launch(
                            "dflash_qk_norm_rope_f16round_f32",
                            df.fn_qk_norm_rope,
                            ((df.n_head + df.n_head_kv) as u32, bs as u32, 1),
                            (128, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                {
                    let mut pq = df.q_blk_buf.device_ptr();
                    let mut pk = df.k_blk_buf.device_ptr();
                    let mut pv = df.v_blk_buf.device_ptr();
                    let mut pkc = dl.k_cache.device_ptr();
                    let mut pvc = dl.v_cache.device_ptr();
                    let mut po = df.attn_blk_buf.device_ptr();
                    let mut nh = df.n_head as i32;
                    let mut nhkv = df.n_head_kv as i32;
                    let mut hd = df.head_dim as i32;
                    let mut cbs = bs as i32;
                    let mut cstart = 0i32;
                    let mut p0 = pos as i32;
                    let mut args: [*mut c_void; 12] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut pvc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut nh as *mut i32).cast(),
                        (&mut nhkv as *mut i32).cast(),
                        (&mut hd as *mut i32).cast(),
                        (&mut cbs as *mut i32).cast(),
                        (&mut cstart as *mut i32).cast(),
                        (&mut p0 as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `dflash_noncausal_attn_f32` kernel signature.
                    unsafe {
                        self.ctx.launch(
                            "dflash_noncausal_attn_f32",
                            df.fn_noncausal_attn,
                            (df.n_head as u32, bs as u32, 1),
                            (32, 8, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                self.kernels.launch_linear(
                    &self.ctx,
                    &dl.wo,
                    df.attn_blk_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    false,
                    df.proj_blk_buf.device_ptr(),
                    bs,
                    false,
                )?;
                self.kernels.launch_add_scaled(
                    &self.ctx,
                    df.inp_l_buf.device_ptr(),
                    df.proj_blk_buf.device_ptr(),
                    1.0,
                    bs * d,
                )?;

                self.kernels.launch_rms_norm(
                    &self.ctx,
                    df.inp_l_buf.device_ptr(),
                    dl.ffn_norm.device_ptr(),
                    df.norm_blk_buf.device_ptr(),
                    d,
                    bs,
                    df.rms_eps,
                )?;
                let g_q8 = matches!(
                    dl.ffn_gate.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                let u_q8 = matches!(
                    dl.ffn_up.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                let any_gu_q8 = can_share_xq && (g_q8 || u_q8);
                if any_gu_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        df.norm_blk_buf.device_ptr(),
                        df.xq_scratch.device_ptr(),
                        d,
                        bs,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    &dl.ffn_gate,
                    df.norm_blk_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    any_gu_q8 && g_q8,
                    df.ffn_gate_blk_buf.device_ptr(),
                    bs,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    &dl.ffn_up,
                    df.norm_blk_buf.device_ptr(),
                    df.xq_scratch.device_ptr(),
                    any_gu_q8 && u_q8,
                    df.ffn_up_blk_buf.device_ptr(),
                    bs,
                    false,
                )?;
                let down_q8 = matches!(
                    dl.ffn_down.dtype,
                    DType::Q2_0 | DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if bs <= MAX_CUDA_BATCH
                    && (bs <= crate::kernels::MMVQ_MAX_TOK
                        || crate::kernels::is_mmq_dtype(dl.ffn_down.dtype, df.n_ff))
                    && down_q8
                    && df.n_ff.is_multiple_of(32)
                {
                    self.kernels.launch_swiglu_quantize_q8_1(
                        &self.ctx,
                        df.ffn_gate_blk_buf.device_ptr(),
                        df.ffn_up_blk_buf.device_ptr(),
                        df.xq_scratch.device_ptr(),
                        df.n_ff,
                        bs,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        &dl.ffn_down,
                        df.ffn_gate_blk_buf.device_ptr(),
                        df.xq_scratch.device_ptr(),
                        true,
                        df.proj_blk_buf.device_ptr(),
                        bs,
                        false,
                    )?;
                } else {
                    self.kernels.launch_swiglu(
                        &self.ctx,
                        df.ffn_gate_blk_buf.device_ptr(),
                        df.ffn_up_blk_buf.device_ptr(),
                        bs * df.n_ff,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        &dl.ffn_down,
                        df.ffn_gate_blk_buf.device_ptr(),
                        df.xq_scratch.device_ptr(),
                        false,
                        df.proj_blk_buf.device_ptr(),
                        bs,
                        false,
                    )?;
                }
                self.kernels.launch_add_scaled(
                    &self.ctx,
                    df.inp_l_buf.device_ptr(),
                    df.proj_blk_buf.device_ptr(),
                    1.0,
                    bs * d,
                )?;
            }

            // Read predicted draft tokens from noise positions `1..bs` (`d_max` rows).
            let noise_rows = df.inp_l_buf.device_ptr() + (d * 4) as u64;
            self.kernels.launch_rms_norm(
                &self.ctx,
                noise_rows,
                df.output_norm.device_ptr(),
                df.norm_blk_buf.device_ptr(),
                d,
                d_max,
                df.rms_eps,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                df.norm_blk_buf.device_ptr(),
                df.xq_scratch.device_ptr(),
                false,
                self.logits_dev.device_ptr(),
                d_max,
                false,
            )?;
            self.kernels.launch_argmax_rows(
                &self.ctx,
                self.logits_dev.device_ptr(),
                df.draft_ids_dev.device_ptr(),
                self.cfg.vocab_size,
                d_max,
            )?;
        }

        let mut drafts = [0u32; MAX_SPEC_WINDOW];
        // SAFETY: `[u32]` is POD; `d_max <= MAX_SPEC_WINDOW`.
        let draft_bytes =
            unsafe { core::slice::from_raw_parts_mut(drafts.as_mut_ptr().cast::<u8>(), d_max * 4) };
        self.dflash
            .as_ref()
            .expect("dflash present")
            .draft_ids_dev
            .copy_to_bytes(draft_bytes)?;

        let (_committed, accepted) =
            self.verify_window_greedy(x_tok, &drafts[..d_max], pos, out_committed)?;
        Ok((d_max, accepted))
    }

    /// Runs a full `P0-1` built-in `nextn` MTP speculative step (`draft_len` chained GPU drafts +
    /// single-pass `1 + draft_len` main-trunk verify + zero-matmul GDN recurrence replay)!
    pub fn spec_step_mtp_greedy(
        &mut self,
        x_tok: u32,
        pos: usize,
        draft_len: usize,
        out_committed: &mut Vec<u32>,
    ) -> Result<(usize, usize), CudaError> {
        let d_max = draft_len.min(MAX_SPEC_WINDOW);
        if d_max == 0 || self.mtp.is_none() || pos + 1 + d_max > self.max_ctx {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((0, 0));
        }

        let d = self.cfg.n_embd;
        // 1. Draft `d_max` tokens on GPU (`0` intermediate host syncs!)
        let mut drafts = [0u32; MAX_SPEC_WINDOW];
        {
            let mtp = self.mtp.as_ref().expect("checked is_some");
            let n_fix = mtp.n_fix;
            let n_in = n_fix + 1;
            let mut in_toks = [0u32; MAX_SPEC_WINDOW + 1];
            in_toks[..n_fix].copy_from_slice(&mtp.fix_tokens[..n_fix]);
            in_toks[n_fix] = x_tok;
            self.pinned_ids.write_u32_at(0, &in_toks[..n_in]);
            self.token_ids_buf
                .copy_from_pinned_async(0, &self.pinned_ids, 0, n_in * 4)?;

            if n_fix > 0 {
                mtp.mtp_seeds
                    .copy_from_device(&mtp.fix_seeds, n_fix * d * 4)?;
            }
            self.kernels.launch_copy_2d_rows(
                &self.ctx,
                mtp.mtp_seeds.device_ptr() + (n_fix * d * 4) as u64,
                mtp.hlast.device_ptr(),
                d,
                d,
                d,
                1,
            )?;

            self.encode_mtp_chunk(
                mtp,
                self.token_ids_buf.device_ptr(),
                mtp.mtp_seeds.device_ptr(),
                n_in,
                pos - n_fix,
                Some(0),
            )?;

            for step in 1..d_max {
                self.encode_mtp_chunk(
                    mtp,
                    mtp.mtp_draft_ids.device_ptr() + ((step - 1) * 4) as u64,
                    mtp.last_hmtp.device_ptr(),
                    1,
                    pos + step,
                    Some(step),
                )?;
            }

            // Single 16-byte D2H readback of all `d_max` drafted token IDs!
            // SAFETY: `[u32]` is POD; `d_max <= MAX_SPEC_WINDOW`.
            let draft_bytes = unsafe {
                core::slice::from_raw_parts_mut(drafts.as_mut_ptr().cast::<u8>(), d_max * 4)
            };
            mtp.mtp_draft_ids.copy_to_bytes(draft_bytes)?;
        }

        // 2. Verify `[x_tok, drafts[0..d_max]]` on the main trunk; return `(drafted, accepted)`.
        let (_committed, accepted) =
            self.verify_window_greedy(x_tok, &drafts[..d_max], pos, out_committed)?;
        Ok((d_max, accepted))
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if pos >= self.max_ctx || (token_id as usize) >= self.cfg.vocab_size {
            return Err(CudaError::InvalidDimensions(format!(
                "invalid token_id={token_id} or pos={pos}"
            )));
        }
        self.run_decode_step(token_id, pos, compute_logits, false)?;
        if compute_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    pub fn forward_token_greedy(&mut self, token_id: u32, pos: usize) -> Result<u32, CudaError> {
        if pos >= self.max_ctx || (token_id as usize) >= self.cfg.vocab_size {
            return Err(CudaError::InvalidDimensions(format!(
                "invalid token_id={token_id} or pos={pos}"
            )));
        }
        self.run_decode_step(token_id, pos, true, true)?;
        self.argmax_dev.read_u32()
    }

    pub fn forward_batch(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if token_ids.is_empty() {
            return Ok(&self.logits_host);
        }
        let end_pos = start_pos + token_ids.len() - 1;
        if end_pos >= self.max_ctx {
            return Err(CudaError::InvalidDimensions(format!(
                "end_pos {end_pos} >= max_ctx {}",
                self.max_ctx
            )));
        }
        for &tid in token_ids {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(CudaError::InvalidDimensions(format!(
                    "token_id {tid} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
        }
        let d = self.cfg.n_embd;
        let mut off = 0usize;
        while off < token_ids.len() {
            let b = (token_ids.len() - off).min(MAX_CUDA_BATCH);
            let is_last = off + b == token_ids.len();
            self.pinned_ids.write_u32_at(0, &token_ids[off..off + b]);
            self.token_ids_buf
                .copy_from_pinned_async(0, &self.pinned_ids, 0, b * 4)?;
            self.encode_chunk(
                b,
                start_pos + off,
                0,
                false,
                is_last && compute_last_logits,
                false,
            )?;
            if self.dflash.is_some() {
                self.encode_dflash_inject(start_pos + off, b)?;
                if let Some(ref mut df) = self.dflash {
                    df.pending_inj = None;
                }
            }
            // Warm built-in `nextn` MTP KV cache over the prefill chunk (`seeds = [hlast, hmain[0..b-1]]`)!
            if let Some(ref mtp) = self.mtp {
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    mtp.mtp_seeds.device_ptr(),
                    mtp.hlast.device_ptr(),
                    d,
                    d,
                    d,
                    1,
                )?;
                if b > 1 {
                    self.kernels.launch_copy_2d_rows(
                        &self.ctx,
                        mtp.mtp_seeds.device_ptr() + (d * 4) as u64,
                        self.hmain_buf.device_ptr(),
                        (b - 1) * d,
                        (b - 1) * d,
                        (b - 1) * d,
                        1,
                    )?;
                }
                self.encode_mtp_chunk(
                    mtp,
                    self.token_ids_buf.device_ptr(),
                    mtp.mtp_seeds.device_ptr(),
                    b,
                    start_pos + off,
                    None,
                )?;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    mtp.hlast.device_ptr(),
                    self.hmain_buf.device_ptr() + ((b - 1) * d * 4) as u64,
                    d,
                    d,
                    d,
                    1,
                )?;
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.n_fix = 0;
            }
            off += b;
        }
        if compute_last_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    pub fn forward_embed(
        &mut self,
        embed: &[f32],
        pos: usize,
        compute_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if pos >= self.max_ctx || embed.len() != self.cfg.n_embd {
            return Err(CudaError::InvalidDimensions(format!(
                "invalid forward_embed len={} or pos={pos}",
                embed.len()
            )));
        }
        self.x.copy_from_f32(embed)?;
        self.encode_chunk(1, pos, 0, true, compute_logits, false)?;
        if compute_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    pub fn profile(
        &mut self,
        n_runs: usize,
        ctx_pos: usize,
    ) -> Result<CudaProfileReport, CudaError> {
        let runs = n_runs.max(1);
        let pos = ctx_pos.min(self.max_ctx.saturating_sub(1));
        let _ = self.forward_token_greedy(1, pos)?;

        let ev0 = CudaEvent::new(&self.ctx)?;
        let ev1 = CudaEvent::new(&self.ctx)?;
        self.token_ids_buf.copy_from_u32(&[1])?;
        self.pos_buf.copy_from_u32(&[pos as u32])?;
        ev0.record()?;
        if let Some(ref g) = self.decode_graphs[2] {
            for _ in 0..runs {
                g.launch()?;
            }
        } else {
            for _ in 0..runs {
                self.encode_chunk(1, pos, 0, false, true, true)?;
            }
        }
        ev1.record()?;
        ev1.synchronize()?;
        let total_ms = ev1.elapsed_ms(&ev0)? as f64 / runs as f64;
        let tps = 1000.0 / total_ms.max(1e-9);
        let eff_bw = (self.model_weight_bytes as f64 / 1e9) / (total_ms / 1e3).max(1e-12);
        let peak_bw = self.ctx.info().peak_mem_bw_gbps.max(1.0);

        Ok(CudaProfileReport {
            device_name: self.ctx.info().name.clone(),
            arch: self.cfg.arch.clone(),
            total_ms_per_tok: total_ms,
            tok_per_sec: tps,
            model_weight_bytes: self.model_weight_bytes,
            effective_bw_gbps: eff_bw,
            peak_bw_gbps: peak_bw,
            bw_utilization_pct: 100.0 * eff_bw / peak_bw,
            stages: vec![CudaStageStat {
                name: "full_decode_step_gpu",
                ms_per_tok: total_ms,
                pct: 100.0,
            }],
        })
    }
}
