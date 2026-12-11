//! NVIDIA CUDA GPU runner for `Qwen3.8-Flash-Next` (`general.architecture == "qwen4exp"`).
//!
//! - Uploads all 48 trunk + 512-expert `Q2_0` / `GSQ-RCO` mixed-precision weights into VRAM
//!   while keeping the `26.8 GiB` `per_layer_token_embd.weight` N-gram table in zero-copy host `mmap`
//!   (gathering only `16 × 160 = 10 KiB/tok` per decode step!).
//! - Pre-populates `(token_ids_buf, pos_buf, ple_emb_buf)` before launching a single captured
//!   `CudaGraphExec` across all 48 layers!

use std::ffi::c_void;
use std::sync::Arc;

use tm_core::{KvType, dequantize_row_bytes};
use tm_gguf::{DirectTensorReader, GgufFile, PageAlignedSlot};
use tm_models::{
    ExpertGatingFunc, MAX_SPEC_WINDOW, PackedExperts, Qwen4ExpAttnWeights, Qwen4ExpConfig,
    Qwen4ExpHcWeights, Qwen4ExpModel, Qwen4ExpPleWeights, RawMatView, SharedExpertWeights,
    SparseMoeConfig, SparseMoeFfn,
};

use crate::CudaError;
use crate::driver::{
    CUdeviceptr, CUfunction, CudaBuffer, CudaContext, CudaEvent, CudaGraphExec, CudaPinnedBuffer,
};
use crate::kernels::{BLOCK_Q8_1_BYTES, CudaKernels, CudaMat, is_q8_1_mmvq_dtype};
use crate::llama_runner::{
    CudaMoeLayer, CudaMoeScratch, CudaProfileReport, CudaStageStat, HybridCpuMissEngine,
    HybridMissStatsSnapshot, MAX_CUDA_BATCH, MoeDirectFileSrc, MoeLoadAccel, MoeTensorFileSrc,
    Tier3SharedIo, Tier3StatsSnapshot, moe_expert_only_bytes, moe_weight_bytes,
    plan_moe_host_dram_slots, plan_moe_layer_placement, try_load_expert_profile, upload_mat,
    upload_mat_concat, upload_mat_host_mapped,
};

struct Qwen4ExpCudaKernels {
    init_hc: CUfunction,
    hc_rms_norm: CUfunction,
    hc_rms_norm_quant_q8_1: Option<CUfunction>,
    scale_silu: CUfunction,
    scale_silu_quant_q8_1: Option<CUfunction>,
    split_lo_inject_silu_quant_q8_1: Option<CUfunction>,
    hc_mix_gate: CUfunction,
    hc_up_q8_0_mix_gate: Option<CUfunction>,
    hc_combine: CUfunction,
    hc_combine_rms_norm_quant_q8_1: Option<CUfunction>,
    mtp_add_streams: CUfunction,
    ple_gate_norm: CUfunction,
    ple_dilated_conv: CUfunction,
    gdn_norm_gated_sigmoid: CUfunction,
    gdn_norm_gated_sigmoid_quant_q8_1: Option<CUfunction>,
    gdn_dual_ab_gates_step: Option<CUfunction>,
    gdn_dual_ba_q8_0_gates_step: Option<CUfunction>,
    qsa_idx_prep_pool: CUfunction,
    qsa_prep_qkv_f16: Option<CUfunction>,
    qsa_prep_qkv_q8_0: Option<CUfunction>,
    qsa_score_blocks: Option<CUfunction>,
    qsa_select_from_scores: Option<CUfunction>,
    qsa_select_blocks: CUfunction,
    qsa_sparse_attn_f16: CUfunction,
    qsa_sparse_attn_f16_split: Option<CUfunction>,
    qsa_sparse_attn_q8_0_split: Option<CUfunction>,
    qsa_sparse_attn_merge: Option<CUfunction>,
    qsa_sparse_attn_q8_0: CUfunction,
}

impl Qwen4ExpCudaKernels {
    fn load(ctx: &CudaContext) -> Result<Self, CudaError> {
        Ok(Self {
            init_hc: ctx.get_function("qwen4exp_init_hc_f32")?,
            hc_rms_norm: ctx.get_function("qwen4exp_hc_rms_norm_f32")?,
            hc_rms_norm_quant_q8_1: ctx.get_function("qwen4exp_hc_rms_norm_quant_q8_1_f32").ok(),
            scale_silu: ctx.get_function("qwen4exp_scale_silu_f32")?,
            scale_silu_quant_q8_1: ctx.get_function("qwen4exp_scale_silu_quant_q8_1_f32").ok(),
            split_lo_inject_silu_quant_q8_1: ctx
                .get_function("qwen4exp_split_lo_inject_silu_quant_q8_1_f32")
                .ok(),
            hc_mix_gate: ctx.get_function("qwen4exp_hc_mix_gate_f32")?,
            hc_up_q8_0_mix_gate: ctx.get_function("qwen4exp_hc_up_q8_0_mix_gate_f32").ok(),
            hc_combine: ctx.get_function("qwen4exp_hc_combine_f32")?,
            hc_combine_rms_norm_quant_q8_1: ctx
                .get_function("qwen4exp_hc_combine_rms_norm_quant_q8_1_f32")
                .ok(),
            mtp_add_streams: ctx.get_function("qwen4exp_mtp_add_streams_f32")?,
            ple_gate_norm: ctx.get_function("qwen4exp_ple_gate_norm_f32")?,
            ple_dilated_conv: ctx.get_function("qwen4exp_ple_dilated_conv_add_f32")?,
            gdn_norm_gated_sigmoid: ctx.get_function("gdn_rms_norm_gated_sigmoid_f32")?,
            gdn_norm_gated_sigmoid_quant_q8_1: ctx
                .get_function("gdn_rms_norm_gated_sigmoid_quant_q8_1_f32")
                .ok(),
            gdn_dual_ab_gates_step: ctx.get_function("gdn_dual_ab_gates_step_f32").ok(),
            gdn_dual_ba_q8_0_gates_step: ctx.get_function("gdn_dual_ba_q8_0_gates_step_f32").ok(),
            qsa_idx_prep_pool: ctx.get_function("qwen4exp_qsa_idx_prep_pool_f32")?,
            qsa_prep_qkv_f16: ctx.get_function("qwen4exp_qsa_prep_qkv_f16_f32").ok(),
            qsa_prep_qkv_q8_0: ctx.get_function("qwen4exp_qsa_prep_qkv_q8_0_f32").ok(),
            qsa_score_blocks: ctx.get_function("qwen4exp_qsa_score_blocks_f32").ok(),
            qsa_select_from_scores: ctx.get_function("qwen4exp_qsa_select_from_scores_f32").ok(),
            qsa_select_blocks: ctx.get_function("qwen4exp_qsa_select_blocks_f32")?,
            qsa_sparse_attn_f16: ctx.get_function("qwen4exp_qsa_sparse_attn_f16_kv")?,
            qsa_sparse_attn_f16_split: ctx
                .get_function("qwen4exp_qsa_sparse_attn_f16_split_kv")
                .ok(),
            qsa_sparse_attn_q8_0_split: ctx
                .get_function("qwen4exp_qsa_sparse_attn_q8_0_split_kv")
                .ok(),
            qsa_sparse_attn_merge: ctx.get_function("qwen4exp_qsa_sparse_attn_merge_f32").ok(),
            qsa_sparse_attn_q8_0: ctx.get_function("qwen4exp_qsa_sparse_attn_q8_0_kv")?,
        })
    }
}

struct CudaHc {
    norm: CudaBuffer,
    down: CudaMat,
    up: CudaMat,
    inject: Option<CudaMat>,
    down_inject: Option<CudaMat>,
}

impl CudaHc {
    fn upload(ctx: &CudaContext, h: &Qwen4ExpHcWeights<'_>) -> Result<Self, CudaError> {
        let (down, inject, down_inject) = if let Some(ref inj) = h.inject
            && let Some((fused, mut slices)) = upload_mat_concat(ctx, &[&h.down, inj])?
        {
            let inj_mat = slices.pop().expect("2 slices");
            let down_mat = slices.pop().expect("2 slices");
            (down_mat, Some(inj_mat), Some(fused))
        } else {
            (
                upload_mat(ctx, &h.down)?,
                match &h.inject {
                    Some(inj) => Some(upload_mat(ctx, inj)?),
                    None => None,
                },
                None,
            )
        };
        Ok(Self {
            norm: ctx.alloc_from_f32(&h.norm)?,
            down,
            up: upload_mat(ctx, &h.up)?,
            inject,
            down_inject,
        })
    }
}

struct CudaPle {
    key: CudaMat,
    value: CudaMat,
    norm_key: CudaBuffer,
    norm_query: CudaBuffer,
    norm_conv: CudaBuffer,
    conv1d: CudaBuffer,
}

impl CudaPle {
    fn upload(ctx: &CudaContext, p: &Qwen4ExpPleWeights<'_>) -> Result<Self, CudaError> {
        Ok(Self {
            key: upload_mat(ctx, &p.key)?,
            value: upload_mat(ctx, &p.value)?,
            norm_key: ctx.alloc_from_f32(&p.norm_key)?,
            norm_query: ctx.alloc_from_f32(&p.norm_query)?,
            norm_conv: ctx.alloc_from_f32(&p.norm_conv)?,
            conv1d: ctx.alloc_from_f32(&p.conv1d)?,
        })
    }
}

struct CudaGdnSpecState {
    conv_snap: CudaBuffer,
    ssm_snap: CudaBuffer,
    spec_qkv: CudaBuffer,
    spec_alpha: CudaBuffer,
    spec_beta: CudaBuffer,
}

#[allow(clippy::large_enum_variant)]
enum CudaQwen4Attn {
    FullQsa {
        q_norm: CudaBuffer,
        k_norm: CudaBuffer,
        wqg: CudaMat,
        wk: CudaMat,
        wv: CudaMat,
        wqkv_all: Option<CudaMat>,
        wo: CudaMat,
        idx_q_proj: CudaMat,
        idx_k_proj: CudaMat,
        idx_qk_proj: Option<CudaMat>,
        idx_q_norm: CudaBuffer,
        idx_k_norm: CudaBuffer,
        pool_ratio: usize,
        k_cache: CudaBuffer,
        v_cache: CudaBuffer,
        idx_k_cache: CudaBuffer,
        idx_pooled: CudaBuffer,
    },
    GdnSigmoid {
        wqkv: CudaMat,
        wz: CudaMat,
        wqkv_z: Option<CudaMat>,
        w_alpha: CudaMat,
        w_beta: CudaMat,
        conv1d: CudaBuffer,
        ssm_a: CudaBuffer,
        ssm_dt_bias: CudaBuffer,
        ssm_norm: CudaBuffer,
        w_out: CudaMat,
        conv_hist: CudaBuffer,
        ssm_state: CudaBuffer,
        spec: Option<CudaGdnSpecState>,
    },
}

struct CudaQwen4Layer {
    hc_attn: CudaHc,
    hc_ffn: CudaHc,
    ple: Option<CudaPle>,
    attn: CudaQwen4Attn,
    moe: CudaMoeLayer,
}

struct CudaQwen4Mtp {
    norm_emb: CudaBuffer,             // [d] F32 (`w + 1.0`)
    norm_hid: CudaBuffer,             // [hc_dim] F32 (`w + 1.0`)
    norm_hid_grouped: bool, // `true` for upstream `#33626` per-stream `hnorm`, `false` for Strata `mtp.*`
    fc_emb: CudaMat,        // [d, d]
    fc_hid: CudaMat,        // [d, d]
    mix_hc: CudaHc,         // `mtp.hyper_connection_mixer.*`
    layer: CudaQwen4Layer,  // 1 QSA + 512-expert MoE layer
    res_hc_buf: CudaBuffer, // [MAX_CUDA_BATCH, hc_dim]
    trunk_hc_hist: CudaBuffer, // [MAX_CUDA_BATCH, hc_dim] saved after trunk layer 47
    hlast_hc: CudaBuffer,   // [hc_dim] last committed trunk 4-stream state
    last_mtp_hc: CudaBuffer, // [hc_dim] last chained MTP 4-stream state
    fix_seeds: CudaBuffer,  // [MAX_SPEC_WINDOW, hc_dim]
    mtp_seeds: CudaBuffer,  // [MAX_CUDA_BATCH, hc_dim]
    mtp_e2_buf: CudaBuffer, // [MAX_CUDA_BATCH, d]
    mtp_hn_buf: CudaBuffer, // [MAX_CUDA_BATCH, hc_dim]
    mtp_draft_ids: CudaBuffer, // [MAX_SPEC_WINDOW] u32
    pinned_mtp_pos: CudaPinnedBuffer, // [MAX_SPEC_WINDOW + 1] u32
    mtp_pos_buf: CudaBuffer, // [MAX_SPEC_WINDOW + 1] u32
    draft_graphs: Box<[[Option<CudaGraphExec>; MAX_SPEC_WINDOW]; MAX_SPEC_WINDOW + 1]>,
    fix_tokens: [u32; MAX_SPEC_WINDOW],
    n_fix: usize,
}

const TOK_EMBD_CACHE_SLOTS: usize = 4096;

/// `ADR-048`: Disk-backed (`O_DIRECT`) `token_embd.weight` row gather with a compact direct-mapped
/// quantized row cache (`4,096` slots = `~8.5 MiB` DRAM) — frees `515.3 MiB` of pinned DRAM on
/// constrained `12 GiB` hosts (`+4` extra Tier-2 MoE experts per layer!) with `0` OS page cache.
struct DiskTokenEmbd {
    reader: Arc<DirectTensorReader>,
    base_off: usize,
    dtype: tm_core::DType,
    row_bytes: usize,
    cache_tags: Vec<u32>,
    cache_raw: Vec<u8>,
    io_slot: PageAlignedSlot,
    pinned_emb: CudaPinnedBuffer,
}

pub struct Qwen4ExpCudaRunner {
    pub ctx: CudaContext,
    pub kernels: CudaKernels,
    qk: Qwen4ExpCudaKernels,
    pub cfg: Qwen4ExpConfig,
    pub max_ctx: usize,
    pub kv_type: KvType,
    pub vram_bytes: usize,
    pub model_weight_bytes: usize,
    pub active_decode_bytes: usize,
    pub host_offloaded_moe_layers: usize,
    pub disk_offloaded_moe_layers: usize,
    tier3_shared: Option<Arc<Tier3SharedIo>>,
    tier_vram_slots_total: usize,
    tier_dram_slots_total: usize,
    tier_disk_slots_total: usize,

    token_embd: CudaMat,
    disk_token_embd: Option<DiskTokenEmbd>,
    hc_head: CudaHc,
    output: CudaMat,
    rope_inv_freqs: CudaBuffer,
    layers: Vec<CudaQwen4Layer>,
    mtp: Option<CudaQwen4Mtp>,

    // Host PLE N-gram state (owns read-only `GgufFile` mmap handle — zero RAM copy, 100% safe!)
    ple_gguf: Option<(GgufFile, tm_core::DType, usize)>,
    ple_direct: Option<(Arc<DirectTensorReader>, usize, PageAlignedSlot)>,
    ple_cache_tags: Vec<u32>,
    ple_cache_vals: Vec<f32>,
    seq_tokens: Vec<u32>,
    pinned_ids: CudaPinnedBuffer,
    pinned_pos: CudaPinnedBuffer,
    pinned_ple: CudaPinnedBuffer,

    token_ids_buf: CudaBuffer,
    pos_buf: CudaBuffer,
    decode_graphs: [Option<CudaGraphExec>; 3],
    verify_graphs: [Option<CudaGraphExec>; MAX_SPEC_WINDOW],
    rollback_graphs: [Option<CudaGraphExec>; MAX_SPEC_WINDOW],
    ple_emb_buf: CudaBuffer,
    ple_xq_buf: CudaBuffer,
    ple_conv_hist: CudaBuffer,
    ple_conv_snap: CudaBuffer,
    spec_ple_normed: CudaBuffer,
    ple_key_buf: CudaBuffer,
    ple_val_buf: CudaBuffer,
    ple_gated_buf: CudaBuffer,
    ple_normed_buf: CudaBuffer,
    res_hc_buf: CudaBuffer,
    hc_xn_buf: CudaBuffer,
    hc_lo_buf: CudaBuffer,
    hc_gate_buf: CudaBuffer,
    hc_inject_buf: CudaBuffer,
    cur_buf: CudaBuffer,
    sub_out_buf: CudaBuffer,
    qkv_buf: CudaBuffer,
    q_buf: CudaBuffer,
    k_buf: CudaBuffer,
    v_buf: CudaBuffer,
    z_buf: CudaBuffer,
    alpha_buf: CudaBuffer,
    beta_buf: CudaBuffer,
    gdn_g_buf: CudaBuffer,
    gdn_b_buf: CudaBuffer,
    idx_q_buf: CudaBuffer,
    idx_k_buf: CudaBuffer,
    qsa_scores_buf: CudaBuffer,
    qsa_allowed_buf: CudaBuffer,
    max_qsa_blocks: usize,
    hb_buf: CudaBuffer,
    hb2_buf: CudaBuffer,
    xq_scratch: CudaBuffer,
    moe_scratch: CudaMoeScratch,
    logits_dev: CudaBuffer,
    argmax_dev: CudaBuffer,
    logits_host: Vec<f32>,
}

#[cfg(unix)]
fn open_shard_fds(gguf: &GgufFile) -> Vec<Option<std::fs::File>> {
    (0..gguf.shard_count())
        .map(|s_idx| std::fs::File::open(gguf.shard_path(s_idx)).ok())
        .collect()
}

fn open_shard_direct_readers(gguf: &GgufFile) -> Vec<Option<Arc<DirectTensorReader>>> {
    (0..gguf.shard_count())
        .map(|s_idx| {
            DirectTensorReader::open(gguf.shard_path(s_idx))
                .ok()
                .map(Arc::new)
        })
        .collect()
}

fn resolve_moe_direct_srcs(
    gguf: &GgufFile,
    shard_direct: &[Option<Arc<DirectTensorReader>>],
    il: usize,
    fused_gate_up: bool,
) -> Option<MoeDirectFileSrc> {
    let lookup = |name: &str| -> Option<(Arc<DirectTensorReader>, usize)> {
        let info = gguf.tensor_info(name)?;
        let rdr = shard_direct.get(info.shard_idx)?.as_ref()?;
        Some((Arc::clone(rdr), gguf.tensor_file_offset(info)))
    };
    if fused_gate_up {
        let up = lookup(&format!("blk.{il}.ffn_gate_up_exps.weight"))?;
        let down = lookup(&format!("blk.{il}.ffn_down_exps.weight"))?;
        Some(MoeDirectFileSrc {
            gate: None,
            up: Some(up),
            down: Some(down),
        })
    } else {
        let gate = lookup(&format!("blk.{il}.ffn_gate_exps.weight"));
        let up = lookup(&format!("blk.{il}.ffn_up_exps.weight"))?;
        let down = lookup(&format!("blk.{il}.ffn_down_exps.weight"))?;
        Some(MoeDirectFileSrc {
            gate,
            up: Some(up),
            down: Some(down),
        })
    }
}

#[cfg(unix)]
fn resolve_moe_file_srcs<'a>(
    gguf: &GgufFile,
    shard_fds: &'a [Option<std::fs::File>],
    il: usize,
    fused_gate_up: bool,
) -> MoeTensorFileSrc<'a> {
    let lookup = |name: &str| -> Option<(&'a std::fs::File, usize)> {
        let info = gguf.tensor_info(name)?;
        let file = shard_fds.get(info.shard_idx)?.as_ref()?;
        Some((file, gguf.tensor_file_offset(info)))
    };
    if fused_gate_up {
        MoeTensorFileSrc {
            gate: None,
            up: lookup(&format!("blk.{il}.ffn_gate_up_exps.weight")),
            down: lookup(&format!("blk.{il}.ffn_down_exps.weight")),
        }
    } else {
        MoeTensorFileSrc {
            gate: lookup(&format!("blk.{il}.ffn_gate_exps.weight")),
            up: lookup(&format!("blk.{il}.ffn_up_exps.weight")),
            down: lookup(&format!("blk.{il}.ffn_down_exps.weight")),
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn fadvise_tensor_dontneed(gguf: &GgufFile, shard_fds: &[Option<std::fs::File>], name: &str) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let Some(info) = gguf.tensor_info(name) else {
        return;
    };
    let Some(Some(file)) = shard_fds.get(info.shard_idx) else {
        return;
    };
    let start = gguf.tensor_file_offset(info).next_multiple_of(4096);
    let end = (gguf.tensor_file_offset(info) + info.byte_len) & !4095usize;
    if end > start {
        // SAFETY: `file` is a valid open read-only GGUF shard FD; `POSIX_FADV_DONTNEED` immediately
        // evicts clean kernel page-cache pages for this already-uploaded tensor so Linux cgroup v2
        // `memory.current` never hits reclaim pressure during 100GB+ MoE upload.
        let _ = unsafe {
            posix_fadvise(
                file.as_raw_fd(),
                start as i64,
                (end - start) as i64,
                POSIX_FADV_DONTNEED,
            )
        };
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn drop_non_ple_shard_page_cache(gguf: &GgufFile) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let ple_loc = gguf.tensor_info("per_layer_token_embd.weight").map(|pi| {
        let start = gguf.tensor_file_offset(pi) & !4095usize;
        let end = (gguf.tensor_file_offset(pi) + pi.byte_len).next_multiple_of(4096);
        (pi.shard_idx, start as i64, end as i64)
    });
    for s_idx in 0..gguf.shard_count() {
        let Ok(file) = std::fs::File::open(gguf.shard_path(s_idx)) else {
            continue;
        };
        let fd = file.as_raw_fd();
        if let Some((ple_shard, ple_start, ple_end)) = ple_loc
            && ple_shard == s_idx
        {
            if ple_start > 0 {
                // SAFETY: `fd` is a valid open read-only GGUF file descriptor; `POSIX_FADV_DONTNEED`
                // only drops clean kernel page-cache pages before `per_layer_token_embd.weight`.
                let _ = unsafe { posix_fadvise(fd, 0, ple_start, POSIX_FADV_DONTNEED) };
            }
            // SAFETY: Drops trailing clean page-cache pages after `per_layer_token_embd.weight`.
            let _ = unsafe { posix_fadvise(fd, ple_end, 0, POSIX_FADV_DONTNEED) };
        } else {
            // SAFETY: All tensors in non-PLE shards have already been copied into VRAM or pinned DDR.
            let _ = unsafe { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) };
        }
    }
}

fn hc_bytes(h: &Qwen4ExpHcWeights<'_>) -> usize {
    h.norm.len() * 4 + h.down.bytes.len() + h.up.bytes.len() + h.inject.map_or(0, |i| i.bytes.len())
}

const PLE_CACHE_SLOTS: usize = 32_768;

impl Qwen4ExpCudaRunner {
    pub fn from_gguf_with_kv_type(
        gguf: &GgufFile,
        max_ctx: usize,
        kv_type: KvType,
    ) -> Result<Self, CudaError> {
        Self::from_gguf_with_options(gguf, max_ctx, kv_type, false)
    }

    pub fn from_gguf_with_options(
        gguf: &GgufFile,
        max_ctx: usize,
        kv_type: KvType,
        want_spec: bool,
    ) -> Result<Self, CudaError> {
        let cpu_m = Qwen4ExpModel::from_gguf(gguf)?;
        let cfg = cpu_m.cfg.clone();
        let ctx = CudaContext::new(None)?;
        let kernels = CudaKernels::load(&ctx)?;
        let qk = Qwen4ExpCudaKernels::load(&ctx)?;

        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let conv_dim = cfg.conv_dim();
        let idx_d = cfg.indexer_key_len;

        let kv_layer_bytes = match kv_type {
            KvType::F16 => max_ctx * kv_dim * 2,
            KvType::Q8_0 => max_ctx * (kv_dim / 32) * 34,
        };
        // NVIDIA `cuMemAlloc` rounds allocations >= 2 MiB up to 2 MiB physical pages (`ADR-046`).
        let kv_alloc_bytes = if kv_layer_bytes >= 2 * 1024 * 1024 {
            kv_layer_bytes.next_multiple_of(2 * 1024 * 1024)
        } else {
            kv_layer_bytes
        };
        let n_full = cpu_m.num_full_attn_layers();
        let n_gdn = cpu_m.num_gdn_layers();
        let total_state_bytes = n_full * (2 * kv_alloc_bytes + max_ctx * idx_d * 2 * 2)
            + n_gdn
                * ((cfg.ssm_conv_kernel.saturating_sub(1)) * conv_dim * 4
                    + cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_head_v_dim() * 4);

        let tied_out = std::ptr::eq(cpu_m.token_embd.bytes.as_ptr(), cpu_m.output.bytes.as_ptr());
        let mut model_weight_bytes = cpu_m.token_embd.bytes.len()
            + if tied_out {
                0
            } else {
                cpu_m.output.bytes.len()
            }
            + hc_bytes(&cpu_m.hc_head);
        let mut active_decode_bytes = if tied_out {
            cpu_m.output.bytes.len()
        } else {
            cpu_m.output.bytes.len() + cpu_m.token_embd.dtype.row_bytes(d)
        } + hc_bytes(&cpu_m.hc_head);

        let mut moe_exp_sizes = Vec::new();
        for lw in &cpu_m.layers {
            let hb = hc_bytes(&lw.hc_attn) + hc_bytes(&lw.hc_ffn);
            let ab = match &lw.attn {
                Qwen4ExpAttnWeights::FullQsa {
                    wqg,
                    wk,
                    wv,
                    wo,
                    idx_q_proj,
                    idx_k_proj,
                    ..
                } => {
                    wqg.bytes.len()
                        + wk.bytes.len()
                        + wv.bytes.len()
                        + wo.bytes.len()
                        + idx_q_proj.bytes.len()
                        + idx_k_proj.bytes.len()
                }
                Qwen4ExpAttnWeights::GdnSigmoid {
                    wqkv,
                    wz,
                    w_alpha,
                    w_beta,
                    w_out,
                    ..
                } => {
                    wqkv.bytes.len()
                        + wz.bytes.len()
                        + w_alpha.bytes.len()
                        + w_beta.bytes.len()
                        + w_out.bytes.len()
                }
            };
            let pb = lw
                .ple
                .as_ref()
                .map_or(0, |p| p.key.bytes.len() + p.value.bytes.len());
            let mb = moe_weight_bytes(&lw.moe);
            model_weight_bytes += hb + ab + pb + mb;

            let exp_only = moe_expert_only_bytes(&lw.moe);
            moe_exp_sizes.push(exp_only);
            let non_exp_mb = mb.saturating_sub(exp_only);
            let active_exp = (exp_only / cfg.n_expert.max(1)) * cfg.n_expert_used;
            active_decode_bytes += hb + ab + pb + non_exp_mb + active_exp;
        }

        let (free_vram, _) = ctx.mem_info()?;
        let spec_rows = MAX_SPEC_WINDOW + 1;
        let gdn_hist_b = cfg.ssm_conv_kernel.saturating_sub(1).max(1) * conv_dim * 4;
        let gdn_state_b = cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_head_v_dim() * 4;
        let gdn_spec_per_layer = gdn_hist_b
            + gdn_state_b
            + spec_rows * conv_dim * 4
            + 2 * spec_rows * cfg.ssm_dt_rank * 4;
        let mut sibling_mtp_reserve = 0usize;
        let mut has_sibling_mtp_file = false;
        if want_spec {
            if let Some(parent) = gguf.path().parent() {
                for cand in [
                    "mtp-q2_0.gguf",
                    "mtp-q4_0.gguf",
                    "mtp-q8_0.gguf",
                    "mtp.gguf",
                ] {
                    let p = parent.join(cand);
                    if let Ok(meta) = std::fs::metadata(&p)
                        && meta.is_file()
                    {
                        sibling_mtp_reserve =
                            (meta.len() as usize).saturating_add(96 * 1024 * 1024);
                        has_sibling_mtp_file = true;
                        break;
                    }
                }
            }
            if sibling_mtp_reserve == 0 && cfg.nextn_predict_layers >= 1 {
                // `ADR-043` + `ADR-045` (`P2-1`): On offloaded 15-24 GB GPUs where MTP MoE experts
                // stay 100% in `DEVICEMAP` (`cache_slots = 0`), keep `480 MiB` headroom so both
                // `decode_graphs` (circuit-broken pure steps) and `verify_graphs` (MTP steps) coexist cleanly!
                sibling_mtp_reserve = if model_weight_bytes + total_state_bytes > free_vram {
                    480 * 1024 * 1024
                } else {
                    512 * 1024 * 1024
                };
            }
        }
        let max_cols = [
            d,
            hc_dim,
            hc_lr,
            conv_dim,
            cfg.ssm_d_inner,
            2 * q_dim,
            cfg.max_n_ff_exp,
            cfg.max_n_ff_shexp,
        ]
        .into_iter()
        .max()
        .unwrap_or(d)
        .next_multiple_of(256);
        let max_shexp = cfg.max_n_ff_shexp.max(cfg.ssm_d_inner).max(d);
        let max_qsa_blocks = max_ctx + 4;
        let has_fused_gate_up = has_sibling_mtp_file
            || cpu_m
                .layers
                .iter()
                .any(|lw| matches!(lw.moe.experts, PackedExperts::FusedGateUp { .. }));
        let rows_slots_est = MAX_CUDA_BATCH * cfg.n_expert_used.max(1);
        let max_q_cols_est = d.max(cfg.max_n_ff_exp.max(1)).next_multiple_of(32);
        let shexp_q_cols_est = max_q_cols_est
            .max(4 * cfg.max_n_ff_exp.max(1))
            .next_multiple_of(32);
        let est_sub_exp_bytes = cpu_m
            .layers
            .iter()
            .map(|lw| match &lw.moe.experts {
                PackedExperts::Separate {
                    gate_exp_bytes,
                    up_exp_bytes,
                    down_exp_bytes,
                    ..
                } => (*gate_exp_bytes).max(*up_exp_bytes).max(*down_exp_bytes),
                PackedExperts::FusedGateUp {
                    gate_up_exp_bytes,
                    down_exp_bytes,
                    ..
                } => (*gate_up_exp_bytes).max(*down_exp_bytes),
            })
            .max()
            .unwrap_or(0);
        let logits_rows = if want_spec { spec_rows } else { 1 };
        let gdn_spec_budget = if want_spec {
            n_gdn * gdn_spec_per_layer
        } else {
            0
        };
        let scratch_bytes_est = MAX_CUDA_BATCH * (9 * hc_dim + 4 * d + hc_lr + 2 * hc) * 4
            + MAX_CUDA_BATCH * d.div_ceil(32) * BLOCK_Q8_1_BYTES
            + MAX_CUDA_BATCH * conv_dim.max(2 * q_dim) * 4
            + MAX_CUDA_BATCH * (cfg.ssm_n_group * cfg.ssm_state_size).max(q_dim) * 4
            + MAX_CUDA_BATCH * (cfg.ssm_n_group * cfg.ssm_state_size).max(kv_dim) * 4
            + MAX_CUDA_BATCH * cfg.ssm_d_inner.max(kv_dim) * 4
            + MAX_CUDA_BATCH * cfg.ssm_d_inner.max(q_dim) * 4
            + 4 * MAX_CUDA_BATCH * cfg.ssm_dt_rank * 4
            + MAX_CUDA_BATCH * (cfg.indexer_n_head + 1) * idx_d.max(1) * 4
            + MAX_CUDA_BATCH * max_qsa_blocks * 5
            + 2 * MAX_CUDA_BATCH * max_shexp * 4
            + MAX_CUDA_BATCH * (max_cols / 32) * BLOCK_Q8_1_BYTES
            + MAX_CUDA_BATCH * (cfg.n_expert.max(1) + 1) * 4
            + rows_slots_est
                * (12
                    + (if has_fused_gate_up { 3 } else { 2 }) * cfg.max_n_ff_exp.max(1) * 4
                    + d * 4
                    + (max_q_cols_est / 32) * BLOCK_Q8_1_BYTES)
            + MAX_CUDA_BATCH * (shexp_q_cols_est / 32) * BLOCK_Q8_1_BYTES
            + 64 * est_sub_exp_bytes.next_multiple_of(16)
            + gdn_spec_budget
            + logits_rows * (cfg.vocab_size + 1) * 4;
        // `ADR-036` + `ADR-044`: Reclaim `~452 MiB` in Pure (`!want_spec`) mode (`0` MTP/spec reserve +
        // fused weight slabs + deferred spec scratch, keeping `608 MiB` driver 2 MiB-slab & CudaGraph
        // headroom on top of `plan_moe_layer_placement`'s `96-192 MiB` safety -> `+3..4` extra hot
        // experts/layer on 15 GB T4 with `~140 MiB` physical GDDR6 safety margin!).
        let driver_graph_pad = if want_spec {
            448 * 1024 * 1024
        } else {
            608 * 1024 * 1024
        };
        let scratch_and_graph_reserve = scratch_bytes_est
            .saturating_add(driver_graph_pad)
            .saturating_add(sibling_mtp_reserve);
        let full_needed_bytes = model_weight_bytes + total_state_bytes + scratch_and_graph_reserve;
        let host_map_token_embd = !tied_out && full_needed_bytes > free_vram;
        let needed_bytes = if host_map_token_embd {
            full_needed_bytes.saturating_sub(cpu_m.token_embd.bytes.len())
        } else {
            full_needed_bytes
        };
        let expert_profile = try_load_expert_profile(gguf.path(), cfg.n_layers, cfg.n_expert);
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

        #[cfg(unix)]
        let shard_fds = open_shard_fds(gguf);
        let shard_direct = open_shard_direct_readers(gguf);

        // `ADR-048`: Plan Tier-2 (`DEVICEMAP` DRAM) vs Tier-3 (`DISK O_DIRECT`) expert slots
        // BEFORE allocating `token_embd` so constrained hosts (`12 GiB` 0-Swap RAM) can immediately
        // offload `token_embd.weight` (`515 MiB`) to Tier-3 `O_DIRECT` + 8.5 MiB cache (`+4` DRAM slots/layer!).
        let extra_tier3_ram_reserve = 160 * 1024 * 1024usize;
        let (host_slots_plan, planned_disk_layers) = plan_moe_host_dram_slots(
            &moe_placement,
            &moe_exp_sizes,
            cfg.n_expert,
            expert_profile.as_ref(),
            extra_tier3_ram_reserve,
        );
        let use_disk_token_embd = planned_disk_layers > 0
            && host_map_token_embd
            && !tied_out
            && !want_spec
            && gguf
                .tensor_info("token_embd.weight")
                .and_then(|ti| shard_direct.get(ti.shard_idx)?.as_ref())
                .is_some();

        let (token_embd, disk_token_embd) = if use_disk_token_embd {
            let ti = gguf
                .tensor_info("token_embd.weight")
                .expect("checked Some above");
            let rdr = Arc::clone(
                shard_direct[ti.shard_idx]
                    .as_ref()
                    .expect("checked Some above"),
            );
            let rb = ti.dtype.row_bytes(d);
            let dummy = CudaMat {
                buf: Arc::new(ctx.alloc_zeroed(16)?),
                offset: 0,
                dtype: ti.dtype,
                rows: cfg.vocab_size,
                cols: d,
                row_bytes: rb,
            };
            let dte = DiskTokenEmbd {
                reader: rdr,
                base_off: gguf.tensor_file_offset(ti),
                dtype: ti.dtype,
                row_bytes: rb,
                cache_tags: vec![u32::MAX; TOK_EMBD_CACHE_SLOTS],
                cache_raw: vec![0u8; TOK_EMBD_CACHE_SLOTS * rb],
                io_slot: PageAlignedSlot::new(rb.max(4096) + 8192),
                pinned_emb: ctx.alloc_pinned(MAX_CUDA_BATCH * d * 4)?,
            };
            (dummy, Some(dte))
        } else if host_map_token_embd {
            (upload_mat_host_mapped(&ctx, &cpu_m.token_embd)?, None)
        } else {
            (upload_mat(&ctx, &cpu_m.token_embd)?, None)
        };
        let output = if tied_out {
            token_embd.clone()
        } else {
            upload_mat(&ctx, &cpu_m.output)?
        };
        if gguf.shard_count() > 1 || planned_disk_layers > 0 {
            if disk_token_embd.is_none() {
                gguf.drop_tensor_page_cache("token_embd.weight");
                #[cfg(all(
                    target_os = "linux",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                fadvise_tensor_dontneed(gguf, &shard_fds, "token_embd.weight");
            }
            if !tied_out {
                gguf.drop_tensor_page_cache("output.weight");
                #[cfg(all(
                    target_os = "linux",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                fadvise_tensor_dontneed(gguf, &shard_fds, "output.weight");
            }
        }
        let hc_head = CudaHc::upload(&ctx, &cpu_m.hc_head)?;
        let inv_f32: Vec<f32> = cpu_m.rope_inv_freqs.iter().map(|&v| v as f32).collect();
        let rope_inv_freqs = ctx.alloc_from_f32(&inv_f32)?;

        let tier3_shared = if planned_disk_layers > 0 {
            Some(Tier3SharedIo::new(
                &ctx,
                est_sub_exp_bytes,
                cfg.n_expert_used,
            )?)
        } else {
            None
        };

        // `ADR-045` (`P2-2`) + `ADR-048` (3-Tier): Pre-size ONE contiguous 4096B-aligned
        // `CU_MEMHOSTALLOC_DEVICEMAP` host arena covering ONLY the planned Tier-2 DRAM slots
        // (`host_slots_plan[il] <= ne - vram_slots`), leaving Tier-3 experts strictly on Disk!
        let mut total_arena_bytes = 0usize;
        let mut max_vram_cache_sub_bytes = 0usize;
        let mut tier_vram_slots_total = 0usize;
        let mut tier_dram_slots_total = 0usize;
        let mut tier_disk_slots_total = 0usize;
        for (il, lw) in cpu_m.layers.iter().enumerate() {
            let (host_map_moe, slot_ovr) = moe_placement.get(il).copied().unwrap_or((false, None));
            let ne = lw.moe.cfg.n_expert;
            if !host_map_moe {
                tier_vram_slots_total += ne;
                continue;
            }
            let slots = slot_ovr.unwrap_or(0).min(ne);
            if slots >= ne {
                tier_vram_slots_total += ne;
                continue;
            }
            let host_n = if planned_disk_layers > 0 {
                host_slots_plan
                    .get(il)
                    .copied()
                    .unwrap_or(0)
                    .min(ne - slots)
            } else {
                ne - slots
            };
            let disk_n = (ne - slots).saturating_sub(host_n);
            tier_vram_slots_total += slots;
            tier_dram_slots_total += host_n;
            tier_disk_slots_total += disk_n;
            match &lw.moe.experts {
                PackedExperts::Separate {
                    gate_exps,
                    gate_exp_bytes,
                    up_exp_bytes,
                    down_exp_bytes,
                    ..
                } => {
                    if gate_exps.is_some() {
                        if host_n > 0 {
                            total_arena_bytes = total_arena_bytes.saturating_add(
                                (host_n * *gate_exp_bytes).max(16).next_multiple_of(4096),
                            );
                        }
                        max_vram_cache_sub_bytes =
                            max_vram_cache_sub_bytes.max(slots * *gate_exp_bytes);
                    }
                    if host_n > 0 {
                        total_arena_bytes = total_arena_bytes.saturating_add(
                            (host_n * *up_exp_bytes).max(16).next_multiple_of(4096),
                        );
                        total_arena_bytes = total_arena_bytes.saturating_add(
                            (host_n * *down_exp_bytes).max(16).next_multiple_of(4096),
                        );
                    }
                    max_vram_cache_sub_bytes = max_vram_cache_sub_bytes
                        .max(slots * *up_exp_bytes)
                        .max(slots * *down_exp_bytes);
                }
                PackedExperts::FusedGateUp {
                    gate_up_exp_bytes,
                    down_exp_bytes,
                    ..
                } => {
                    if host_n > 0 {
                        total_arena_bytes = total_arena_bytes.saturating_add(
                            (host_n * *gate_up_exp_bytes).max(16).next_multiple_of(4096),
                        );
                        total_arena_bytes = total_arena_bytes.saturating_add(
                            (host_n * *down_exp_bytes).max(16).next_multiple_of(4096),
                        );
                    }
                    max_vram_cache_sub_bytes = max_vram_cache_sub_bytes
                        .max(slots * *gate_up_exp_bytes)
                        .max(slots * *down_exp_bytes);
                }
            }
        }
        let mut moe_load_accel = if total_arena_bytes > 0 || max_vram_cache_sub_bytes > 0 {
            let io_threads =
                std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 4));
            let arena = if total_arena_bytes > 0 {
                ctx.alloc_host_mapped_arena(total_arena_bytes.saturating_add(8192))
                    .ok()
            } else {
                None
            };
            let pinned_stage = if max_vram_cache_sub_bytes > 0 {
                ctx.alloc_pinned_uninit(max_vram_cache_sub_bytes).ok()
            } else {
                None
            };
            Some(MoeLoadAccel {
                arena,
                pinned_stage,
                pool: tm_cpu::ThreadPool::new(io_threads),
            })
        } else {
            None
        };

        if planned_disk_layers > 0 {
            let nl = cfg.n_layers.max(1);
            let exp_b = moe_exp_sizes.first().copied().unwrap_or(0) / cfg.n_expert.max(1);
            eprintln!(
                "[tm-cuda] qwen4exp 3-tier placement (0-swap): vram={}/{} ({:.2} GiB), dram={}/{} ({:.2} GiB DEVICEMAP), disk={}/{} ({:.2} GiB O_DIRECT), disk_tok_emb={}, promote={}",
                tier_vram_slots_total / nl,
                cfg.n_expert,
                (tier_vram_slots_total * exp_b) as f64 / (1024.0 * 1024.0 * 1024.0),
                tier_dram_slots_total / nl,
                cfg.n_expert,
                total_arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                tier_disk_slots_total / nl,
                cfg.n_expert,
                (tier_disk_slots_total * exp_b) as f64 / (1024.0 * 1024.0 * 1024.0),
                disk_token_embd.is_some(),
                tier3_shared.as_ref().is_some_and(|s| s.promote_enabled),
            );
        }

        let mut offload_moe_count = 0usize;
        let mut disk_moe_count = 0usize;
        let mut max_offloaded_sub_exp_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (il, lw) in cpu_m.layers.iter().enumerate() {
            let hc_attn = CudaHc::upload(&ctx, &lw.hc_attn)?;
            let hc_ffn = CudaHc::upload(&ctx, &lw.hc_ffn)?;
            let ple = match &lw.ple {
                Some(p) => Some(CudaPle::upload(&ctx, p)?),
                None => None,
            };
            let attn = match &lw.attn {
                Qwen4ExpAttnWeights::FullQsa {
                    q_norm,
                    k_norm,
                    wqg,
                    wk,
                    wv,
                    wo,
                    idx_q_proj,
                    idx_k_proj,
                    idx_q_norm,
                    idx_k_norm,
                } => {
                    let pool_r = cfg.compress_ratios.get(il).copied().unwrap_or(4).max(1);
                    let (wqg_m, wk_m, wv_m, wqkv_all) = if let Some((fused, mut slices)) =
                        upload_mat_concat(&ctx, &[wqg, wk, wv])?
                    {
                        let v_m = slices.pop().expect("3 slices");
                        let k_m = slices.pop().expect("3 slices");
                        let qg_m = slices.pop().expect("3 slices");
                        (qg_m, k_m, v_m, Some(fused))
                    } else {
                        (
                            upload_mat(&ctx, wqg)?,
                            upload_mat(&ctx, wk)?,
                            upload_mat(&ctx, wv)?,
                            None,
                        )
                    };
                    let (iq_m, ik_m, idx_qk_proj) = if let Some((fused, mut slices)) =
                        upload_mat_concat(&ctx, &[idx_q_proj, idx_k_proj])?
                    {
                        let k_m = slices.pop().expect("2 slices");
                        let q_m = slices.pop().expect("2 slices");
                        (q_m, k_m, Some(fused))
                    } else {
                        (
                            upload_mat(&ctx, idx_q_proj)?,
                            upload_mat(&ctx, idx_k_proj)?,
                            None,
                        )
                    };
                    CudaQwen4Attn::FullQsa {
                        q_norm: ctx.alloc_from_f32(q_norm)?,
                        k_norm: ctx.alloc_from_f32(k_norm)?,
                        wqg: wqg_m,
                        wk: wk_m,
                        wv: wv_m,
                        wqkv_all,
                        wo: upload_mat(&ctx, wo)?,
                        idx_q_proj: iq_m,
                        idx_k_proj: ik_m,
                        idx_qk_proj,
                        idx_q_norm: ctx.alloc_from_f32(idx_q_norm)?,
                        idx_k_norm: ctx.alloc_from_f32(idx_k_norm)?,
                        pool_ratio: pool_r,
                        k_cache: ctx.alloc_zeroed(kv_layer_bytes)?,
                        v_cache: ctx.alloc_zeroed(kv_layer_bytes)?,
                        idx_k_cache: ctx.alloc_zeroed(max_ctx * idx_d * 2)?,
                        idx_pooled: ctx.alloc_zeroed((max_ctx / pool_r + 2) * idx_d * 2)?,
                    }
                }
                Qwen4ExpAttnWeights::GdnSigmoid {
                    wqkv,
                    wz,
                    w_alpha,
                    w_beta,
                    conv1d,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_norm,
                    w_out,
                    ..
                } => {
                    let (wqkv_m, wz_m, wqkv_z) =
                        if let Some((fused, mut slices)) = upload_mat_concat(&ctx, &[wqkv, wz])? {
                            let z_m = slices.pop().expect("2 slices");
                            let qkv_m = slices.pop().expect("2 slices");
                            (qkv_m, z_m, Some(fused))
                        } else {
                            (upload_mat(&ctx, wqkv)?, upload_mat(&ctx, wz)?, None)
                        };
                    CudaQwen4Attn::GdnSigmoid {
                        wqkv: wqkv_m,
                        wz: wz_m,
                        wqkv_z,
                        w_alpha: upload_mat(&ctx, w_alpha)?,
                        w_beta: upload_mat(&ctx, w_beta)?,
                        conv1d: ctx.alloc_from_f32(conv1d)?,
                        ssm_a: ctx.alloc_from_f32(ssm_a)?,
                        ssm_dt_bias: ctx.alloc_from_f32(ssm_dt_bias)?,
                        ssm_norm: ctx.alloc_from_f32(ssm_norm)?,
                        w_out: upload_mat(&ctx, w_out)?,
                        conv_hist: ctx.alloc_zeroed(gdn_hist_b)?,
                        ssm_state: ctx.alloc_zeroed(gdn_state_b)?,
                        spec: if want_spec {
                            Some(CudaGdnSpecState {
                                conv_snap: ctx.alloc_zeroed(gdn_hist_b)?,
                                ssm_snap: ctx.alloc_zeroed(gdn_state_b)?,
                                spec_qkv: ctx.alloc_zeroed(spec_rows * conv_dim * 4)?,
                                spec_alpha: ctx.alloc_zeroed(spec_rows * cfg.ssm_dt_rank * 4)?,
                                spec_beta: ctx.alloc_zeroed(spec_rows * cfg.ssm_dt_rank * 4)?,
                            })
                        } else {
                            None
                        },
                    }
                }
            };
            let (host_map_moe, slot_ovr) = moe_placement.get(il).copied().unwrap_or((false, None));
            let host_slot_ovr = if planned_disk_layers > 0 && host_map_moe {
                host_slots_plan.get(il).copied()
            } else {
                None
            };
            let prof_row = expert_profile
                .as_ref()
                .and_then(|p| p.layer_scores(il, cfg.n_expert));
            #[cfg(unix)]
            let moe_file_srcs = if host_map_moe {
                let is_fused = matches!(lw.moe.experts, PackedExperts::FusedGateUp { .. });
                Some(resolve_moe_file_srcs(gguf, &shard_fds, il, is_fused))
            } else {
                None
            };
            #[cfg(not(unix))]
            let moe_file_srcs: Option<MoeTensorFileSrc<'_>> = None;
            let moe_direct_srcs = if host_map_moe && planned_disk_layers > 0 {
                let is_fused = matches!(lw.moe.experts, PackedExperts::FusedGateUp { .. });
                resolve_moe_direct_srcs(gguf, &shard_direct, il, is_fused)
            } else {
                None
            };
            let moe = CudaMoeLayer::upload_with_3tier(
                &ctx,
                &lw.moe,
                d,
                host_map_moe,
                slot_ovr,
                host_slot_ovr,
                prof_row,
                moe_load_accel.as_mut(),
                moe_file_srcs,
                moe_direct_srcs.as_ref(),
                tier3_shared.as_ref(),
            )?;
            if moe.host_mapped {
                offload_moe_count += 1;
                max_offloaded_sub_exp_bytes =
                    max_offloaded_sub_exp_bytes.max(moe.max_single_sub_exp_bytes());
            }
            if moe.has_disk_tier() {
                disk_moe_count += 1;
            }
            if gguf.shard_count() > 1 || planned_disk_layers > 0 {
                let ng = format!("blk.{il}.ffn_gate_exps.weight");
                let nu = format!("blk.{il}.ffn_up_exps.weight");
                let nd = format!("blk.{il}.ffn_down_exps.weight");
                if moe_file_srcs.is_none() && moe_direct_srcs.is_none() {
                    gguf.drop_tensor_page_cache(&ng);
                    gguf.drop_tensor_page_cache(&nu);
                    gguf.drop_tensor_page_cache(&nd);
                }
                #[cfg(all(
                    target_os = "linux",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                {
                    fadvise_tensor_dontneed(gguf, &shard_fds, &ng);
                    fadvise_tensor_dontneed(gguf, &shard_fds, &nu);
                    fadvise_tensor_dontneed(gguf, &shard_fds, &nd);
                    // Periodically drop clean page cache from uploaded dense trunk tensors on 12 GiB hosts!
                    if planned_disk_layers > 0 && (il + 1).is_multiple_of(4) {
                        drop_non_ple_shard_page_cache(gguf);
                    }
                }
            }
            layers.push(CudaQwen4Layer {
                hc_attn,
                hc_ffn,
                ple,
                attn,
                moe,
            });
        }
        // Release temporary `pinned_stage` (~105 MiB) and I/O worker pool immediately after load.
        drop(moe_load_accel);

        // `ADR-036`: On Linux cgroup v2, `madvise(MADV_DONTNEED)` only unmaps PTEs while leaving clean
        // MoE shard pages in `active_file`, causing `probe_system_memory()` to see ~2 GiB free and skip
        // PLE pre-faulting (`r=1` cold AutoFS stalls!). Evict non-PLE shard page-cache pages via
        // `posix_fadvise(POSIX_FADV_DONTNEED)` first, then parallel-fault & best-effort `mlock` PLE!
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        drop_non_ple_shard_page_cache(gguf);

        let ple_direct = if disk_moe_count > 0
            && let Some(pi) = gguf.tensor_info("per_layer_token_embd.weight")
            && let Some(Some(rdr)) = shard_direct.get(pi.shard_idx)
        {
            let rb = pi.dtype.row_bytes(pi.dims.first().copied().unwrap_or(128));
            Some((
                Arc::clone(rdr),
                gguf.tensor_file_offset(pi),
                PageAlignedSlot::new(rb.max(4096) + 8192),
            ))
        } else {
            None
        };

        let ple_gguf = match cpu_m.per_layer_token_embd {
            Some(RawMatView { dtype, cols, .. }) => {
                let pf = GgufFile::open(gguf.path())?;
                if ple_direct.is_none()
                    && let Ok((_, ple_b)) = pf.tensor_bytes("per_layer_token_embd.weight", "global")
                    && let Ok(mem) = tm_core::probe_system_memory()
                    && {
                        let ple_headroom = if ple_b.len() >= (4 << 30) {
                            16u64 << 30
                        } else {
                            4u64 << 30
                        };
                        mem.available_bytes > (ple_b.len() as u64).saturating_add(ple_headroom)
                    }
                    && ple_b.len() >= (64 << 20)
                {
                    let n_workers = 16usize;
                    let chunk = ple_b.len().div_ceil(n_workers);
                    std::thread::scope(|s| {
                        for w_i in 0..n_workers {
                            let start = (w_i * chunk).min(ple_b.len());
                            let end = ((w_i + 1) * chunk).min(ple_b.len());
                            let sub = &ple_b[start..end];
                            s.spawn(move || {
                                let mut acc = 0u8;
                                for b in sub.iter().step_by(4096) {
                                    acc ^= *b;
                                }
                                std::hint::black_box(acc);
                            });
                        }
                    });
                }
                Some((pf, dtype, cols))
            }
            None => None,
        };

        let pinned_ids = ctx.alloc_pinned(MAX_CUDA_BATCH * 4)?;
        let pinned_pos = ctx.alloc_pinned(4)?;
        let pinned_ple = ctx.alloc_pinned(MAX_CUDA_BATCH * d * 4)?;
        let token_ids_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * 4)?;
        let pos_buf = ctx.alloc_zeroed(4)?;
        let ple_emb_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?;
        let ple_xq_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * d.div_ceil(32) * BLOCK_Q8_1_BYTES)?;
        let ple_hist_bytes = cfg.ple_hist_len().max(1) * hc_dim * 4;
        let ple_conv_hist = ctx.alloc_zeroed(ple_hist_bytes)?;
        let ple_conv_snap = ctx.alloc_zeroed(ple_hist_bytes)?;
        let n_ple_layers = layers.iter().filter(|l| l.ple.is_some()).count().max(1);
        let spec_ple_normed = ctx.alloc_zeroed(if want_spec {
            n_ple_layers * spec_rows * hc_dim * 4
        } else {
            16
        })?;
        let ple_key_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?;
        let ple_val_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?;
        let ple_gated_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?;
        let ple_normed_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?;
        let res_hc_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?;
        let hc_xn_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?;
        let hc_lo_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * (hc_lr + hc) * 4)?;
        let hc_gate_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?;
        let hc_inject_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * hc * 4)?;
        let cur_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?;
        let sub_out_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?;
        let qkv_buf_elems = if offload_moe_count == 0 {
            (MAX_CUDA_BATCH * conv_dim.max(2 * q_dim + 2 * kv_dim)).max(conv_dim + cfg.ssm_d_inner)
        } else {
            (MAX_CUDA_BATCH * conv_dim.max(2 * q_dim))
                .max(conv_dim + cfg.ssm_d_inner)
                .max(2 * q_dim + 2 * kv_dim)
        };
        let qkv_buf = ctx.alloc_zeroed(qkv_buf_elems * 4)?;
        let q_buf = ctx
            .alloc_zeroed(MAX_CUDA_BATCH * (cfg.ssm_n_group * cfg.ssm_state_size).max(q_dim) * 4)?;
        let k_buf = ctx.alloc_zeroed(
            MAX_CUDA_BATCH * (cfg.ssm_n_group * cfg.ssm_state_size).max(kv_dim) * 4,
        )?;
        let v_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.ssm_d_inner.max(kv_dim) * 4)?;
        let z_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.ssm_d_inner.max(q_dim) * 4)?;
        let alpha_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.ssm_dt_rank * 4)?;
        let beta_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.ssm_dt_rank * 4)?;
        let gdn_g_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.ssm_dt_rank * 4)?;
        let gdn_b_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.ssm_dt_rank * 4)?;
        let idx_q_elems = (MAX_CUDA_BATCH * cfg.indexer_n_head * idx_d.max(1))
            .max((cfg.indexer_n_head + 1) * idx_d.max(1));
        let idx_q_buf = ctx.alloc_zeroed(idx_q_elems * 4)?;
        let idx_k_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * idx_d.max(1) * 4)?;
        let qsa_scores_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * max_qsa_blocks * 4)?;
        let qsa_allowed_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * max_qsa_blocks)?;
        let hb_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * max_shexp * 4)?;
        let hb2_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * max_shexp * 4)?;
        let xq_scratch = ctx.alloc_zeroed(MAX_CUDA_BATCH * (max_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let mut moe_scratch = CudaMoeScratch::alloc_with_stage_opts(
            &ctx,
            d,
            cfg.n_expert,
            cfg.n_expert_used,
            cfg.max_n_ff_exp,
            max_offloaded_sub_exp_bytes,
            has_fused_gate_up,
        )?;
        if offload_moe_count > 0 {
            let mut moe_refs: Vec<&mut CudaMoeLayer> =
                layers.iter_mut().map(|l| &mut l.moe).collect();
            moe_scratch.hybrid_cpu_miss = HybridCpuMissEngine::try_new(
                &ctx,
                &kernels,
                d,
                cfg.max_n_ff_exp,
                cfg.n_expert_used,
                &mut moe_refs,
            )?;
        }
        let logits_dev = ctx.alloc_zeroed(logits_rows * cfg.vocab_size * 4)?;
        let argmax_dev = ctx.alloc_zeroed(logits_rows * 4)?;
        ctx.synchronize()?;

        let (free_after, _) = ctx.mem_info()?;
        let vram_bytes = free_vram.saturating_sub(free_after);

        let (ple_cache_tags, ple_cache_vals) = match ple_gguf {
            Some((_, _, hd)) if hd > 0 => (
                vec![u32::MAX; PLE_CACHE_SLOTS],
                vec![0.0f32; PLE_CACHE_SLOTS * hd],
            ),
            _ => (Vec::new(), Vec::new()),
        };

        let mut runner = Self {
            ctx,
            kernels,
            qk,
            cfg: cfg.clone(),
            max_ctx,
            kv_type,
            vram_bytes,
            model_weight_bytes,
            active_decode_bytes,
            host_offloaded_moe_layers: offload_moe_count,
            disk_offloaded_moe_layers: disk_moe_count,
            tier3_shared,
            tier_vram_slots_total,
            tier_dram_slots_total,
            tier_disk_slots_total,
            token_embd,
            disk_token_embd,
            hc_head,
            output,
            rope_inv_freqs,
            layers,
            mtp: None,
            ple_gguf,
            ple_direct,
            ple_cache_tags,
            ple_cache_vals,
            seq_tokens: vec![cfg.ple_eos_token_id; max_ctx.max(1)],
            pinned_ids,
            pinned_pos,
            pinned_ple,
            token_ids_buf,
            pos_buf,
            decode_graphs: [None, None, None],
            verify_graphs: std::array::from_fn(|_| None),
            rollback_graphs: std::array::from_fn(|_| None),
            ple_emb_buf,
            ple_xq_buf,
            ple_conv_hist,
            ple_conv_snap,
            spec_ple_normed,
            ple_key_buf,
            ple_val_buf,
            ple_gated_buf,
            ple_normed_buf,
            res_hc_buf,
            hc_xn_buf,
            hc_lo_buf,
            hc_gate_buf,
            hc_inject_buf,
            cur_buf,
            sub_out_buf,
            qkv_buf,
            q_buf,
            k_buf,
            v_buf,
            z_buf,
            alpha_buf,
            beta_buf,
            gdn_g_buf,
            gdn_b_buf,
            idx_q_buf,
            idx_k_buf,
            qsa_scores_buf,
            qsa_allowed_buf,
            max_qsa_blocks,
            hb_buf,
            hb2_buf,
            xq_scratch,
            moe_scratch,
            logits_dev,
            argmax_dev,
            logits_host: vec![0.0; cfg.vocab_size],
        };

        // Auto-discover sibling `mtp-*.gguf` (`qwen4exp-mtp`) when speculation is enabled!
        if want_spec && let Some(parent) = gguf.path().parent() {
            for cand in [
                "mtp-q2_0.gguf",
                "mtp-q4_0.gguf",
                "mtp-q8_0.gguf",
                "mtp.gguf",
            ] {
                let p = parent.join(cand);
                if p.is_file()
                    && let Ok(mg) = GgufFile::open(&p)
                    && mg.req_str("general.architecture").ok() == Some("qwen4exp-mtp")
                {
                    let _ = runner.attach_mtp_gguf(&mg);
                    break;
                }
            }
        }

        Ok(runner)
    }

    #[inline]
    pub fn has_builtin_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn tier3_stats(&self) -> Option<Tier3StatsSnapshot> {
        self.tier3_shared.as_ref().map(|s| s.snapshot())
    }

    pub fn hybrid_miss_stats(&self) -> Option<HybridMissStatsSnapshot> {
        self.moe_scratch
            .hybrid_cpu_miss
            .as_ref()
            .map(|h| h.snapshot())
    }

    pub fn weights_mode_summary(&self) -> String {
        let mut base = if self.disk_offloaded_moe_layers > 0 {
            let nl = self.cfg.n_layers.max(1);
            let v = self.tier_vram_slots_total / nl;
            let d = self.tier_dram_slots_total / nl;
            let k = self.tier_disk_slots_total / nl;
            format!(
                "device-vram({v})+ddr_moe_{}({d})+disk_odirect({k})",
                self.host_offloaded_moe_layers
            )
        } else if self.host_offloaded_moe_layers > 0 {
            format!("device-vram+ddr_moe_{}", self.host_offloaded_moe_layers)
        } else {
            "device-vram".to_string()
        };
        if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
            base.push_str(&format!(
                "+cpu_miss({}t,gpu={}/{})",
                hyb.cfg.threads, hyb.cfg.gpu_miss_num, hyb.cfg.gpu_miss_den
            ));
        }
        base
    }

    /// Attaches either a packed `qwen4exp-mtp` GGUF (`Strata/terminal/tools/mtp_pack.py`, 31 `mtp.*`
    /// tensors) OR an upstream `llama.cpp` `#33626` `qwen4exp` MTP GGUF (`blk.{n_layers}.nextn.*`).
    pub fn attach_mtp_gguf(&mut self, mtp_gguf: &GgufFile) -> Result<(), CudaError> {
        let arch = mtp_gguf.req_str("general.architecture")?;
        if arch == "qwen4exp"
            && mtp_gguf
                .tensor_info(&format!("blk.{}.nextn.eh_proj.weight", self.cfg.n_layers))
                .is_some()
        {
            return self.attach_upstream_nextn_mtp(mtp_gguf);
        }
        if arch != "qwen4exp-mtp" {
            return Err(CudaError::UnsupportedArch(format!(
                "expected 'qwen4exp-mtp' or upstream 'qwen4exp' nextn GGUF for Qwen4Exp MTP, got '{arch}'"
            )));
        }
        let (free_before, _) = self.ctx.mem_info()?;
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_low_rank;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_nh = self.cfg.indexer_n_head;
        let idx_d = self.cfg.indexer_key_len;
        let ne = self.cfg.n_expert;

        let load_gemma_norm = |name: &str, len: usize| -> Result<Vec<f32>, CudaError> {
            let (ti, bytes) = mtp_gguf.tensor_bytes(name, "mtp")?;
            let actual: usize = ti.dims.iter().product();
            if actual != len {
                return Err(CudaError::InvalidDimensions(format!(
                    "MTP norm '{name}' expected {len} elems, got {:?}",
                    ti.dims
                )));
            }
            let mut v = vec![0.0f32; len];
            dequantize_row_bytes(ti.dtype, bytes, &mut v);
            for x in &mut v {
                *x += 1.0;
            }
            Ok(v)
        };
        let load_mat_view =
            |name: &'static str, cols: usize, rows: usize| -> Result<RawMatView<'_>, CudaError> {
                let (ti, bytes) = mtp_gguf.req_tensor(name, "mtp", &[cols, rows])?;
                Ok(RawMatView {
                    name: ti.name.as_str(),
                    bytes,
                    dtype: ti.dtype,
                    rows,
                    cols,
                    row_offset: 0,
                    is_sliced: false,
                    lora_slot: None,
                })
            };
        let upload_mtp_hc = |pfx: &str, with_inject: bool| -> Result<CudaHc, CudaError> {
            let norm = load_gemma_norm(&format!("{pfx}.hc_norm.weight"), hc_dim)?;
            let n_down = format!("{pfx}.input_mix_weight_down.weight");
            let (di, db) = mtp_gguf.req_tensor(&n_down, "mtp", &[hc_dim, hc_lr])?;
            let down = upload_mat(
                &self.ctx,
                &RawMatView {
                    name: di.name.as_str(),
                    bytes: db,
                    dtype: di.dtype,
                    rows: hc_lr,
                    cols: hc_dim,
                    row_offset: 0,
                    is_sliced: false,
                    lora_slot: None,
                },
            )?;
            let n_up = format!("{pfx}.input_mix_weight_up.weight");
            let (ui, ub) = mtp_gguf.req_tensor(&n_up, "mtp", &[hc_lr, hc_dim])?;
            let up = upload_mat(
                &self.ctx,
                &RawMatView {
                    name: ui.name.as_str(),
                    bytes: ub,
                    dtype: ui.dtype,
                    rows: hc_dim,
                    cols: hc_lr,
                    row_offset: 0,
                    is_sliced: false,
                    lora_slot: None,
                },
            )?;
            let inject = if with_inject {
                let n_inj = format!("{pfx}.block_inject_weight.weight");
                let (ii, ib) = mtp_gguf.req_tensor(&n_inj, "mtp", &[hc_dim, hc])?;
                Some(upload_mat(
                    &self.ctx,
                    &RawMatView {
                        name: ii.name.as_str(),
                        bytes: ib,
                        dtype: ii.dtype,
                        rows: hc,
                        cols: hc_dim,
                        row_offset: 0,
                        is_sliced: false,
                        lora_slot: None,
                    },
                )?)
            } else {
                None
            };
            Ok(CudaHc {
                norm: self.ctx.alloc_from_f32(&norm)?,
                down,
                up,
                inject,
                down_inject: None,
            })
        };

        let norm_emb = self
            .ctx
            .alloc_from_f32(&load_gemma_norm("mtp.pre_fc_norm_embedding.weight", d)?)?;
        let norm_hid = self
            .ctx
            .alloc_from_f32(&load_gemma_norm("mtp.pre_fc_norm_hidden.weight", hc_dim)?)?;
        let fc_emb = upload_mat(&self.ctx, &load_mat_view("mtp.fc_embedding.weight", d, d)?)?;
        let fc_hid = upload_mat(&self.ctx, &load_mat_view("mtp.fc_hidden.weight", d, d)?)?;
        let mix_hc = upload_mtp_hc("mtp.hyper_connection_mixer", false)?;
        let hc_attn = upload_mtp_hc("mtp.layers.0.attn_hyper_connection", true)?;
        let hc_ffn = upload_mtp_hc("mtp.layers.0.mlp_hyper_connection", true)?;

        let q_norm = self.ctx.alloc_from_f32(&load_gemma_norm(
            "mtp.layers.0.self_attn.q_norm.weight",
            self.cfg.head_dim,
        )?)?;
        let k_norm = self.ctx.alloc_from_f32(&load_gemma_norm(
            "mtp.layers.0.self_attn.k_norm.weight",
            self.cfg.head_dim,
        )?)?;
        let wqg = upload_mat(
            &self.ctx,
            &load_mat_view("mtp.layers.0.self_attn.q_proj.weight", d, 2 * q_dim)?,
        )?;
        let wk = upload_mat(
            &self.ctx,
            &load_mat_view("mtp.layers.0.self_attn.k_proj.weight", d, kv_dim)?,
        )?;
        let wv = upload_mat(
            &self.ctx,
            &load_mat_view("mtp.layers.0.self_attn.v_proj.weight", d, kv_dim)?,
        )?;
        let wo = upload_mat(
            &self.ctx,
            &load_mat_view("mtp.layers.0.self_attn.o_proj.weight", q_dim, d)?,
        )?;

        let (iqk_info, iqk_bytes) = mtp_gguf.req_tensor(
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp",
            &[d, (idx_nh + 1) * idx_d],
        )?;
        let iqk_rb = iqk_info.dtype.row_bytes(d);
        let q_rows = idx_nh * idx_d;
        let idx_q_proj = upload_mat(
            &self.ctx,
            &RawMatView {
                name: iqk_info.name.as_str(),
                bytes: &iqk_bytes[..q_rows * iqk_rb],
                dtype: iqk_info.dtype,
                rows: q_rows,
                cols: d,
                row_offset: 0,
                is_sliced: true,
                lora_slot: None,
            },
        )?;
        let idx_k_proj = upload_mat(
            &self.ctx,
            &RawMatView {
                name: iqk_info.name.as_str(),
                bytes: &iqk_bytes[q_rows * iqk_rb..(q_rows + idx_d) * iqk_rb],
                dtype: iqk_info.dtype,
                rows: idx_d,
                cols: d,
                row_offset: q_rows,
                is_sliced: true,
                lora_slot: None,
            },
        )?;
        let idx_q_norm = self.ctx.alloc_from_f32(&load_gemma_norm(
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
            idx_d,
        )?)?;
        let idx_k_norm = self.ctx.alloc_from_f32(&load_gemma_norm(
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
            idx_d,
        )?)?;

        let kv_layer_bytes = match self.kv_type {
            KvType::F16 => self.max_ctx * kv_dim * 2,
            KvType::Q8_0 => self.max_ctx * (kv_dim / 32) * 34,
        };
        let pool_ratio = 4usize;
        let attn = CudaQwen4Attn::FullQsa {
            q_norm,
            k_norm,
            wqg,
            wk,
            wv,
            wqkv_all: None,
            wo,
            idx_q_proj,
            idx_k_proj,
            idx_qk_proj: None,
            idx_q_norm,
            idx_k_norm,
            pool_ratio,
            k_cache: self.ctx.alloc_zeroed(kv_layer_bytes)?,
            v_cache: self.ctx.alloc_zeroed(kv_layer_bytes)?,
            idx_k_cache: self.ctx.alloc_zeroed(self.max_ctx * idx_d * 2)?,
            idx_pooled: self
                .ctx
                .alloc_zeroed((self.max_ctx / pool_ratio + 2) * idx_d * 2)?,
        };

        // Load 512-expert `FusedGateUp` + Sigmoid-gated shared expert
        let gate_inp = load_mat_view("mtp.layers.0.mlp.gate.weight", d, ne)?;
        let (gu_info, gu_bytes) =
            mtp_gguf.tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj", "mtp")?;
        if gu_info.dims.len() != 3 || gu_info.dims[0] != d || gu_info.dims[2] != ne {
            return Err(CudaError::InvalidDimensions(format!(
                "MTP gate_up_proj unexpected dims {:?}",
                gu_info.dims
            )));
        }
        let n_ff_exp = gu_info.dims[1] / 2;
        let (dn_info, dn_bytes) = mtp_gguf.req_tensor(
            "mtp.layers.0.mlp.experts.down_proj",
            "mtp",
            &[n_ff_exp, d, ne],
        )?;
        let gu_rb = gu_info.dtype.row_bytes(d);
        let dn_rb = dn_info.dtype.row_bytes(n_ff_exp);
        let sh_gate = load_mat_view(
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
            d,
            self.cfg.max_n_ff_shexp,
        )?;
        let sh_up = load_mat_view(
            "mtp.layers.0.mlp.shared_expert.up_proj.weight",
            d,
            self.cfg.max_n_ff_shexp,
        )?;
        let sh_down = load_mat_view(
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            self.cfg.max_n_ff_shexp,
            d,
        )?;
        let sh_gate_inp = load_mat_view("mtp.layers.0.mlp.shared_expert_gate.weight", d, 1)?;
        let moe_view = SparseMoeFfn {
            cfg: SparseMoeConfig {
                n_expert: ne,
                n_expert_used: self.cfg.n_expert_used,
                n_ff_exp,
                n_ff_shexp: self.cfg.max_n_ff_shexp,
                gating_func: ExpertGatingFunc::Softmax,
                norm_weights: true,
                norm_weights_eps: 0.0,
                weights_scale: 1.0,
            },
            gate_inp,
            gate_inp_bias: None,
            exp_probs_b: None,
            experts: PackedExperts::FusedGateUp {
                gate_up_exps: gu_bytes,
                gate_up_dtype: gu_info.dtype,
                gate_up_exp_bytes: 2 * n_ff_exp * gu_rb,
                half_exp_bytes: n_ff_exp * gu_rb,
                down_exps: dn_bytes,
                down_dtype: dn_info.dtype,
                down_exp_bytes: d * dn_rb,
            },
            shared_expert: Some(SharedExpertWeights {
                n_ff_shexp: self.cfg.max_n_ff_shexp,
                w_gate: sh_gate,
                w_up: sh_up,
                w_down: sh_down,
                w_gate_inp_shexp: Some(sh_gate_inp),
            }),
            parallel_name: String::new(),
            parallel_lora_slot: None,
        };
        let (free_for_mtp, _) = self.ctx.mem_info()?;
        let mtp_moe_host = self.host_offloaded_moe_layers > 0
            || free_for_mtp < moe_weight_bytes(&moe_view) + 256 * 1024 * 1024;
        let moe = CudaMoeLayer::upload_with_offload_and_cache(
            &self.ctx,
            &moe_view,
            d,
            mtp_moe_host,
            if mtp_moe_host { Some(0) } else { None },
            None,
        )?;

        let mtp = CudaQwen4Mtp {
            norm_emb,
            norm_hid,
            norm_hid_grouped: false,
            fc_emb,
            fc_hid,
            mix_hc,
            layer: CudaQwen4Layer {
                hc_attn,
                hc_ffn,
                ple: None,
                attn,
                moe,
            },
            res_hc_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            trunk_hc_hist: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            hlast_hc: self.ctx.alloc_zeroed(hc_dim * 4)?,
            last_mtp_hc: self.ctx.alloc_zeroed(hc_dim * 4)?,
            fix_seeds: self.ctx.alloc_zeroed(MAX_SPEC_WINDOW * hc_dim * 4)?,
            mtp_seeds: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            mtp_e2_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?,
            mtp_hn_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            mtp_draft_ids: self.ctx.alloc_zeroed(MAX_SPEC_WINDOW * 4)?,
            pinned_mtp_pos: self.ctx.alloc_pinned((MAX_SPEC_WINDOW + 1) * 4)?,
            mtp_pos_buf: self.ctx.alloc_zeroed((MAX_SPEC_WINDOW + 1) * 4)?,
            draft_graphs: Box::new(std::array::from_fn(|_| std::array::from_fn(|_| None))),
            fix_tokens: [0; MAX_SPEC_WINDOW],
            n_fix: 0,
        };
        let needed_exp_gate =
            MAX_CUDA_BATCH * self.cfg.n_expert_used.max(1) * 2 * n_ff_exp.max(1) * 4;
        if self.moe_scratch.exp_gate.byte_len() < needed_exp_gate {
            self.moe_scratch.exp_gate = self.ctx.alloc_zeroed(needed_exp_gate)?;
        }
        self.ensure_spec_buffers()?;
        self.ctx.synchronize()?;
        let (free_after, _) = self.ctx.mem_info()?;
        self.vram_bytes += free_before.saturating_sub(free_after);
        self.decode_graphs = [None, None, None];
        self.verify_graphs = std::array::from_fn(|_| None);
        self.rollback_graphs = std::array::from_fn(|_| None);
        self.mtp = Some(mtp);
        Ok(())
    }

    /// Attaches built-in `blk.{n_layers}.nextn.*` MTP weights from the main GGUF on demand (`ADR-043`),
    /// leaving `--spec off` Pure mode completely free of 41st-layer execution & VRAM/RAM overhead.
    pub fn try_attach_builtin_nextn(&mut self, main_gguf: &GgufFile) -> Result<bool, CudaError> {
        if self.mtp.is_some() || self.cfg.nextn_predict_layers == 0 {
            return Ok(self.mtp.is_some());
        }
        let eh_name = format!("blk.{}.nextn.eh_proj.weight", self.cfg.n_layers);
        if main_gguf.tensor_info(&eh_name).is_none() {
            return Ok(false);
        }
        self.attach_upstream_nextn_mtp(main_gguf)?;
        Ok(true)
    }

    /// Attaches upstream `llama.cpp` `#33626` `qwen4exp` `nextn` MTP (`blk.{n_layers}.nextn.*` + `blk.{n_layers}` QSA/MoE).
    pub fn attach_upstream_nextn_mtp(&mut self, mtp_gguf: &GgufFile) -> Result<(), CudaError> {
        let (free_before, _) = self.ctx.mem_info()?;
        let il = self.cfg.n_layers;
        let ltag = format!("blk.{il}");
        let d = self.cfg.n_embd;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_low_rank;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_d = self.cfg.indexer_key_len;

        let load_norm_folded = |name: &str, len: usize| -> Result<Vec<f32>, CudaError> {
            let (ti, bytes) = mtp_gguf.tensor_bytes(name, &ltag)?;
            let actual: usize = ti.dims.iter().product();
            if actual != len {
                return Err(CudaError::InvalidDimensions(format!(
                    "MTP norm '{name}' expected {len} elems, got {:?}",
                    ti.dims
                )));
            }
            let mut v = vec![0.0f32; len];
            dequantize_row_bytes(ti.dtype, bytes, &mut v);
            Ok(v)
        };
        let load_mat_req =
            |name: &str, cols: usize, rows: usize| -> Result<RawMatView<'_>, CudaError> {
                let (ti, bytes) = mtp_gguf.req_tensor(name, &ltag, &[cols, rows])?;
                Ok(RawMatView {
                    name: ti.name.as_str(),
                    bytes,
                    dtype: ti.dtype,
                    rows,
                    cols,
                    row_offset: 0,
                    is_sliced: false,
                    lora_slot: None,
                })
            };

        let norm_emb = self.ctx.alloc_from_f32(&load_norm_folded(
            &format!("blk.{il}.nextn.enorm.weight"),
            d,
        )?)?;
        let norm_hid = self.ctx.alloc_from_f32(&load_norm_folded(
            &format!("blk.{il}.nextn.hnorm.weight"),
            hc_dim,
        )?)?;
        let mix_hc = CudaHc {
            norm: self.ctx.alloc_from_f32(&load_norm_folded(
                &format!("blk.{il}.nextn.hc_head_norm.weight"),
                hc_dim,
            )?)?,
            down: upload_mat(
                &self.ctx,
                &load_mat_req(
                    &format!("blk.{il}.nextn.hc_head_down.weight"),
                    hc_dim,
                    hc_lr,
                )?,
            )?,
            up: upload_mat(
                &self.ctx,
                &load_mat_req(&format!("blk.{il}.nextn.hc_head_up.weight"), hc_lr, hc_dim)?,
            )?,
            inject: None,
            down_inject: None,
        };

        // `blk.{il}.nextn.eh_proj.weight` packs `[fc_embedding | fc_hidden]` along columns (`[2*d, d]`,
        // `conversion/qwen4exp.py:196`). Split each row cleanly into `[d, d]` + `[d, d]` so `fc_emb`
        // runs once per token instead of `hc` times while keeping mathematical identity!
        let eh_name = format!("blk.{il}.nextn.eh_proj.weight");
        let (eh_info, eh_bytes) = mtp_gguf.req_tensor(&eh_name, &ltag, &[2 * d, d])?;
        let (fc_emb, fc_hid) = if d.is_multiple_of(eh_info.dtype.block_elements()) {
            let full_rb = eh_info.dtype.row_bytes(2 * d);
            let half_rb = eh_info.dtype.row_bytes(d);
            let mut emb_buf = vec![0u8; d * half_rb];
            let mut hid_buf = vec![0u8; d * half_rb];
            for r in 0..d {
                let row = &eh_bytes[r * full_rb..(r + 1) * full_rb];
                emb_buf[r * half_rb..(r + 1) * half_rb].copy_from_slice(&row[..half_rb]);
                hid_buf[r * half_rb..(r + 1) * half_rb].copy_from_slice(&row[half_rb..2 * half_rb]);
            }
            let fc_emb = upload_mat(
                &self.ctx,
                &RawMatView {
                    name: eh_info.name.as_str(),
                    bytes: &emb_buf,
                    dtype: eh_info.dtype,
                    rows: d,
                    cols: d,
                    row_offset: 0,
                    is_sliced: true,
                    lora_slot: None,
                },
            )?;
            let fc_hid = upload_mat(
                &self.ctx,
                &RawMatView {
                    name: eh_info.name.as_str(),
                    bytes: &hid_buf,
                    dtype: eh_info.dtype,
                    rows: d,
                    cols: d,
                    row_offset: 0,
                    is_sliced: true,
                    lora_slot: None,
                },
            )?;
            (fc_emb, fc_hid)
        } else {
            let full_rb = eh_info.dtype.row_bytes(2 * d);
            let mut row_f32 = vec![0.0f32; 2 * d];
            let mut emb_bytes = vec![0u8; d * d * 4];
            let mut hid_bytes = vec![0u8; d * d * 4];
            for r in 0..d {
                dequantize_row_bytes(
                    eh_info.dtype,
                    &eh_bytes[r * full_rb..(r + 1) * full_rb],
                    &mut row_f32,
                );
                for c in 0..d {
                    let off = (r * d + c) * 4;
                    emb_bytes[off..off + 4].copy_from_slice(&row_f32[c].to_le_bytes());
                    hid_bytes[off..off + 4].copy_from_slice(&row_f32[d + c].to_le_bytes());
                }
            }
            let fc_emb = upload_mat(
                &self.ctx,
                &RawMatView {
                    name: eh_info.name.as_str(),
                    bytes: &emb_bytes,
                    dtype: tm_core::DType::F32,
                    rows: d,
                    cols: d,
                    row_offset: 0,
                    is_sliced: true,
                    lora_slot: None,
                },
            )?;
            let fc_hid = upload_mat(
                &self.ctx,
                &RawMatView {
                    name: eh_info.name.as_str(),
                    bytes: &hid_bytes,
                    dtype: tm_core::DType::F32,
                    rows: d,
                    cols: d,
                    row_offset: 0,
                    is_sliced: true,
                    lora_slot: None,
                },
            )?;
            (fc_emb, fc_hid)
        };

        let lw = Qwen4ExpModel::load_extra_block(mtp_gguf, &self.cfg, il)?;
        let hc_attn = CudaHc::upload(&self.ctx, &lw.hc_attn)?;
        let hc_ffn = CudaHc::upload(&self.ctx, &lw.hc_ffn)?;
        let kv_layer_bytes = match self.kv_type {
            KvType::F16 => self.max_ctx * kv_dim * 2,
            KvType::Q8_0 => self.max_ctx * (kv_dim / 32) * 34,
        };
        let attn = match &lw.attn {
            Qwen4ExpAttnWeights::FullQsa {
                q_norm,
                k_norm,
                wqg,
                wk,
                wv,
                wo,
                idx_q_proj,
                idx_k_proj,
                idx_q_norm,
                idx_k_norm,
            } => {
                let pool_ratio = self
                    .cfg
                    .compress_ratios
                    .get(il)
                    .copied()
                    .unwrap_or(4)
                    .max(1);
                let (wqg_m, wk_m, wv_m, wqkv_all) = if let Some((fused, mut slices)) =
                    upload_mat_concat(&self.ctx, &[wqg, wk, wv])?
                {
                    let v_m = slices.pop().expect("3 slices");
                    let k_m = slices.pop().expect("3 slices");
                    let qg_m = slices.pop().expect("3 slices");
                    (qg_m, k_m, v_m, Some(fused))
                } else {
                    (
                        upload_mat(&self.ctx, wqg)?,
                        upload_mat(&self.ctx, wk)?,
                        upload_mat(&self.ctx, wv)?,
                        None,
                    )
                };
                let (iq_m, ik_m, idx_qk_proj) = if let Some((fused, mut slices)) =
                    upload_mat_concat(&self.ctx, &[idx_q_proj, idx_k_proj])?
                {
                    let k_m = slices.pop().expect("2 slices");
                    let q_m = slices.pop().expect("2 slices");
                    (q_m, k_m, Some(fused))
                } else {
                    (
                        upload_mat(&self.ctx, idx_q_proj)?,
                        upload_mat(&self.ctx, idx_k_proj)?,
                        None,
                    )
                };
                CudaQwen4Attn::FullQsa {
                    q_norm: self.ctx.alloc_from_f32(q_norm)?,
                    k_norm: self.ctx.alloc_from_f32(k_norm)?,
                    wqg: wqg_m,
                    wk: wk_m,
                    wv: wv_m,
                    wqkv_all,
                    wo: upload_mat(&self.ctx, wo)?,
                    idx_q_proj: iq_m,
                    idx_k_proj: ik_m,
                    idx_qk_proj,
                    idx_q_norm: self.ctx.alloc_from_f32(idx_q_norm)?,
                    idx_k_norm: self.ctx.alloc_from_f32(idx_k_norm)?,
                    pool_ratio,
                    k_cache: self.ctx.alloc_zeroed(kv_layer_bytes)?,
                    v_cache: self.ctx.alloc_zeroed(kv_layer_bytes)?,
                    idx_k_cache: self.ctx.alloc_zeroed(self.max_ctx * idx_d * 2)?,
                    idx_pooled: self
                        .ctx
                        .alloc_zeroed((self.max_ctx / pool_ratio + 2) * idx_d * 2)?,
                }
            }
            Qwen4ExpAttnWeights::GdnSigmoid { .. } => {
                return Err(CudaError::InvalidDimensions(format!(
                    "upstream nextn MTP blk.{il} must be FullQsa attention, got GdnSigmoid"
                )));
            }
        };

        let (free_for_mtp, _) = self.ctx.mem_info()?;
        let mtp_moe_host = self.host_offloaded_moe_layers > 0
            || free_for_mtp < moe_weight_bytes(&lw.moe) + 384 * 1024 * 1024;
        #[cfg(unix)]
        let mtp_shard_fds = open_shard_fds(mtp_gguf);
        #[cfg(unix)]
        let mtp_file_srcs = if mtp_moe_host {
            let is_fused = matches!(lw.moe.experts, PackedExperts::FusedGateUp { .. });
            Some(resolve_moe_file_srcs(
                mtp_gguf,
                &mtp_shard_fds,
                il,
                is_fused,
            ))
        } else {
            None
        };
        #[cfg(not(unix))]
        let mtp_file_srcs: Option<MoeTensorFileSrc<'_>> = None;
        let mut mtp_accel = if mtp_moe_host {
            let io_threads =
                std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 4));
            let arena_bytes = moe_expert_only_bytes(&lw.moe).saturating_add(4096);
            Some(MoeLoadAccel {
                arena: self.ctx.alloc_host_mapped_arena(arena_bytes).ok(),
                pinned_stage: None,
                pool: tm_cpu::ThreadPool::new(io_threads),
            })
        } else {
            None
        };
        let moe = CudaMoeLayer::upload_with_offload_cache_and_accel(
            &self.ctx,
            &lw.moe,
            d,
            mtp_moe_host,
            if mtp_moe_host { Some(0) } else { None },
            None,
            mtp_accel.as_mut(),
            mtp_file_srcs,
        )?;
        drop(mtp_accel);
        if mtp_moe_host && self.moe_scratch.prefill_stage.is_none() {
            let prev_hybrid = self.moe_scratch.hybrid_cpu_miss.take();
            let has_fused = matches!(lw.moe.experts, PackedExperts::FusedGateUp { .. });
            let mut new_scratch = CudaMoeScratch::alloc_with_stage_opts(
                &self.ctx,
                d,
                self.cfg.n_expert,
                self.cfg.n_expert_used,
                self.cfg.max_n_ff_exp,
                moe.max_single_sub_exp_bytes(),
                has_fused,
            )?;
            new_scratch.hybrid_cpu_miss = prev_hybrid;
            self.moe_scratch = new_scratch;
        }
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            for suffix in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                let nm = format!("blk.{il}.{suffix}");
                if mtp_file_srcs.is_none() {
                    mtp_gguf.drop_tensor_page_cache(&nm);
                }
                fadvise_tensor_dontneed(mtp_gguf, &mtp_shard_fds, &nm);
            }
        }

        let mtp = CudaQwen4Mtp {
            norm_emb,
            norm_hid,
            norm_hid_grouped: true,
            fc_emb,
            fc_hid,
            mix_hc,
            layer: CudaQwen4Layer {
                hc_attn,
                hc_ffn,
                ple: None,
                attn,
                moe,
            },
            res_hc_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            trunk_hc_hist: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            hlast_hc: self.ctx.alloc_zeroed(hc_dim * 4)?,
            last_mtp_hc: self.ctx.alloc_zeroed(hc_dim * 4)?,
            fix_seeds: self.ctx.alloc_zeroed(MAX_SPEC_WINDOW * hc_dim * 4)?,
            mtp_seeds: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            mtp_e2_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * d * 4)?,
            mtp_hn_buf: self.ctx.alloc_zeroed(MAX_CUDA_BATCH * hc_dim * 4)?,
            mtp_draft_ids: self.ctx.alloc_zeroed(MAX_SPEC_WINDOW * 4)?,
            pinned_mtp_pos: self.ctx.alloc_pinned((MAX_SPEC_WINDOW + 1) * 4)?,
            mtp_pos_buf: self.ctx.alloc_zeroed((MAX_SPEC_WINDOW + 1) * 4)?,
            draft_graphs: Box::new(std::array::from_fn(|_| std::array::from_fn(|_| None))),
            fix_tokens: [0; MAX_SPEC_WINDOW],
            n_fix: 0,
        };
        self.ensure_spec_buffers()?;
        self.ctx.synchronize()?;
        let (free_after, _) = self.ctx.mem_info()?;
        self.vram_bytes += free_before.saturating_sub(free_after);
        self.decode_graphs = [None, None, None];
        self.verify_graphs = std::array::from_fn(|_| None);
        self.rollback_graphs = std::array::from_fn(|_| None);
        self.mtp = Some(mtp);
        Ok(())
    }

    fn ensure_spec_buffers(&mut self) -> Result<(), CudaError> {
        let spec_rows = MAX_SPEC_WINDOW + 1;
        let hc_dim = self.cfg.hc_dim();
        let n_ple_layers = self
            .layers
            .iter()
            .filter(|l| l.ple.is_some())
            .count()
            .max(1);
        let req_ple_bytes = n_ple_layers * spec_rows * hc_dim * 4;
        let req_logits_bytes = spec_rows * self.cfg.vocab_size * 4;
        let req_argmax_bytes = spec_rows * 4;
        let mut reallocated = false;
        if self.spec_ple_normed.byte_len() < req_ple_bytes {
            self.spec_ple_normed = self.ctx.alloc_zeroed(req_ple_bytes)?;
            reallocated = true;
        }
        if self.logits_dev.byte_len() < req_logits_bytes {
            self.logits_dev = self.ctx.alloc_zeroed(req_logits_bytes)?;
            reallocated = true;
        }
        if self.argmax_dev.byte_len() < req_argmax_bytes {
            self.argmax_dev = self.ctx.alloc_zeroed(req_argmax_bytes)?;
            reallocated = true;
        }
        let need_gdn_alloc = self
            .layers
            .iter()
            .any(|l| matches!(&l.attn, CudaQwen4Attn::GdnSigmoid { spec: None, .. }));
        if need_gdn_alloc {
            let conv_dim = self.cfg.conv_dim();
            let hist_b = self.cfg.ssm_conv_kernel.saturating_sub(1).max(1) * conv_dim * 4;
            let state_b =
                self.cfg.ssm_dt_rank * self.cfg.ssm_state_size * self.cfg.ssm_head_v_dim() * 4;
            for l in &mut self.layers {
                if let CudaQwen4Attn::GdnSigmoid { spec, .. } = &mut l.attn
                    && spec.is_none()
                {
                    *spec = Some(CudaGdnSpecState {
                        conv_snap: self.ctx.alloc_zeroed(hist_b)?,
                        ssm_snap: self.ctx.alloc_zeroed(state_b)?,
                        spec_qkv: self.ctx.alloc_zeroed(spec_rows * conv_dim * 4)?,
                        spec_alpha: self
                            .ctx
                            .alloc_zeroed(spec_rows * self.cfg.ssm_dt_rank * 4)?,
                        spec_beta: self
                            .ctx
                            .alloc_zeroed(spec_rows * self.cfg.ssm_dt_rank * 4)?,
                    });
                }
            }
            reallocated = true;
        }
        if reallocated {
            self.decode_graphs = [None, None, None];
            self.verify_graphs = std::array::from_fn(|_| None);
            self.rollback_graphs = std::array::from_fn(|_| None);
            if let Some(ref mut mtp) = self.mtp {
                *mtp.draft_graphs = std::array::from_fn(|_| std::array::from_fn(|_| None));
            }
        }
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), CudaError> {
        self.ple_conv_hist.zero()?;
        let zero_attn = |attn: &mut CudaQwen4Attn| -> Result<(), CudaError> {
            match attn {
                CudaQwen4Attn::FullQsa {
                    k_cache,
                    v_cache,
                    idx_k_cache,
                    idx_pooled,
                    ..
                } => {
                    k_cache.zero()?;
                    v_cache.zero()?;
                    idx_k_cache.zero()?;
                    idx_pooled.zero()?;
                }
                CudaQwen4Attn::GdnSigmoid {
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
        for l in &mut self.layers {
            zero_attn(&mut l.attn)?;
        }
        if let Some(ref mut mtp) = self.mtp {
            zero_attn(&mut mtp.layer.attn)?;
            mtp.hlast_hc.zero()?;
            mtp.last_mtp_hc.zero()?;
            mtp.n_fix = 0;
        }
        self.ctx.synchronize()
    }

    #[inline]
    fn prefetch_ple_row(ptr: *const u8, rb: usize) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `_mm_prefetch` is a non-faulting CPU cache hint instruction.
        unsafe {
            core::arch::x86_64::_mm_prefetch(
                ptr.cast::<core::ffi::c_char>(),
                core::arch::x86_64::_MM_HINT_T0,
            );
            if rb > 64 {
                core::arch::x86_64::_mm_prefetch(
                    ptr.add(64).cast::<core::ffi::c_char>(),
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (ptr, rb);
    }

    #[inline]
    fn compute_ple_token_rows(
        seq_tokens: &[u32],
        cfg: &tm_models::Qwen4ExpConfig,
        pos: usize,
        tok: u32,
        out_rows: &mut [(usize, usize); 32],
    ) -> usize {
        let ng = cfg.ple_ngram_size;
        let per_g = cfg.ple_heads_per_ngram;
        let eos = cfg.ple_eos_token_id;
        let mut ctx_toks = [0u64; 8];
        ctx_toks[0] = tok as u64;
        let mut cut = false;
        for (s, ct) in ctx_toks.iter_mut().enumerate().take(ng).skip(1) {
            let prev = if cut || pos < s {
                None
            } else {
                Some(seq_tokens[pos - s])
            };
            match prev {
                None => {
                    cut = true;
                    *ct = eos as u64;
                }
                Some(pt) => {
                    if pt == eos {
                        cut = true;
                    }
                    *ct = if cut { eos as u64 } else { pt as u64 };
                }
            }
        }

        let mut n_pairs = 0usize;
        for n in 2..=ng {
            let mut mixed = ctx_toks[0].wrapping_mul(cfg.ple_layer_multipliers[0]);
            for (j, &cj) in ctx_toks.iter().enumerate().take(n).skip(1) {
                mixed ^= cj.wrapping_mul(cfg.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_g;
            for g in 0..per_g {
                let h_i = base + g;
                let row =
                    (mixed % cfg.ple_head_vocab_sizes[h_i] + cfg.ple_head_offsets[h_i]) as usize;
                if n_pairs < out_rows.len() {
                    out_rows[n_pairs] = (row, h_i);
                    n_pairs += 1;
                }
            }
        }
        n_pairs
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn stage_ple_token_row(
        seq_tokens: &[u32],
        cfg: &tm_models::Qwen4ExpConfig,
        ple_bytes: &[u8],
        dtype: tm_core::DType,
        hd: usize,
        rb: usize,
        pos: usize,
        tok: u32,
        dst: &mut [f32],
    ) {
        let mut rows = [(0usize, 0usize); 32];
        let n_rows = Self::compute_ple_token_rows(seq_tokens, cfg, pos, tok, &mut rows);
        for &(row, _) in &rows[..n_rows] {
            Self::prefetch_ple_row(ple_bytes[row * rb..].as_ptr(), rb);
        }
        for &(row, h_i) in &rows[..n_rows] {
            let byte_off = row * rb;
            tm_core::dequantize_row_bytes(
                dtype,
                &ple_bytes[byte_off..byte_off + rb],
                &mut dst[h_i * hd..(h_i + 1) * hd],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn stage_ple_token_row_cached(
        seq_tokens: &[u32],
        cfg: &tm_models::Qwen4ExpConfig,
        ple_bytes: &[u8],
        dtype: tm_core::DType,
        hd: usize,
        rb: usize,
        pos: usize,
        tok: u32,
        cache_tags: &mut [u32],
        cache_vals: &mut [f32],
        dst: &mut [f32],
    ) {
        if cache_tags.len() != PLE_CACHE_SLOTS || hd == 0 {
            Self::stage_ple_token_row(seq_tokens, cfg, ple_bytes, dtype, hd, rb, pos, tok, dst);
            return;
        }
        let mut rows = [(0usize, 0usize); 32];
        let n_rows = Self::compute_ple_token_rows(seq_tokens, cfg, pos, tok, &mut rows);
        let mut misses = [(0usize, 0usize); 32];
        let mut n_miss = 0usize;

        for &(row, h_i) in &rows[..n_rows] {
            let slot = row & (PLE_CACHE_SLOTS - 1);
            if u64::from(cache_tags[slot]) == row as u64 {
                dst[h_i * hd..(h_i + 1) * hd]
                    .copy_from_slice(&cache_vals[slot * hd..(slot + 1) * hd]);
            } else {
                Self::prefetch_ple_row(ple_bytes[row * rb..].as_ptr(), rb);
                misses[n_miss] = (row, h_i);
                n_miss += 1;
            }
        }

        for &(row, h_i) in &misses[..n_miss] {
            let byte_off = row * rb;
            let dst_slice = &mut dst[h_i * hd..(h_i + 1) * hd];
            tm_core::dequantize_row_bytes(dtype, &ple_bytes[byte_off..byte_off + rb], dst_slice);
            if let Ok(tag32) = u32::try_from(row)
                && tag32 != u32::MAX
            {
                let slot = row & (PLE_CACHE_SLOTS - 1);
                cache_tags[slot] = tag32;
                cache_vals[slot * hd..(slot + 1) * hd].copy_from_slice(dst_slice);
            }
        }
    }

    /// `ADR-048`: Stages `token_ids` embeddings directly from Tier-3 Disk (`O_DIRECT` + `4,096`-slot
    /// quantized row cache) into `self.cur_buf`, returning `true` (`preloaded_embed = true`) when active.
    fn stage_token_embd_to_gpu(&mut self, token_ids: &[u32]) -> Result<bool, CudaError> {
        let Some(ref mut dte) = self.disk_token_embd else {
            return Ok(false);
        };
        let n_tok = token_ids.len();
        if n_tok == 0 {
            return Ok(true);
        }
        let d = self.cfg.n_embd;
        let rb = dte.row_bytes;
        let dst_all = dte.pinned_emb.as_f32_slice_mut(n_tok * d);
        for (i, &tid) in token_ids.iter().enumerate() {
            let slot = (tid as usize) & (TOK_EMBD_CACHE_SLOTS - 1);
            let dst_row = &mut dst_all[i * d..(i + 1) * d];
            if dte.cache_tags[slot] == tid {
                let raw = &dte.cache_raw[slot * rb..(slot + 1) * rb];
                dequantize_row_bytes(dte.dtype, raw, dst_row);
            } else {
                let f_off = (dte.base_off + (tid as usize) * rb) as u64;
                let raw = dte.reader.read_into_slot(f_off, rb, &mut dte.io_slot)?;
                dte.cache_tags[slot] = tid;
                dte.cache_raw[slot * rb..(slot + 1) * rb].copy_from_slice(raw);
                dequantize_row_bytes(dte.dtype, raw, dst_row);
            }
        }
        self.cur_buf
            .copy_from_pinned_async(0, &dte.pinned_emb, 0, n_tok * d * 4)?;
        Ok(true)
    }

    fn stage_ple_to_gpu(&mut self, token_ids: &[u32], start_pos: usize) -> Result<(), CudaError> {
        for (i, &tid) in token_ids.iter().enumerate() {
            self.seq_tokens[start_pos + i] = tid;
        }
        let Some((ref ple_f, dtype, hd)) = self.ple_gguf else {
            return Ok(());
        };
        let n_tok = token_ids.len();
        let rb = dtype.row_bytes(hd);
        let d = self.cfg.n_embd;
        let seq_ref: &[u32] = &self.seq_tokens;
        let cfg_ref = &self.cfg;
        let cache_tags = &mut self.ple_cache_tags[..];
        let cache_vals = &mut self.ple_cache_vals[..];
        let dst_all = self.pinned_ple.as_f32_slice_mut(n_tok * d);

        if let Some((ref rdr, ple_base_off, ref mut io_slot)) = self.ple_direct {
            // `ADR-048`: Zero-page-cache `O_DIRECT` PLE Engram gather (`0 B` OS page cache on 20.27 GiB Shard 2!).
            if n_tok >= 32 && d > 0 {
                let n_workers = n_tok.div_ceil(32).min(6);
                let chunk_toks = n_tok.div_ceil(n_workers);
                let rdr_ref = rdr.as_ref();
                let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
                std::thread::scope(|s| {
                    for (w_i, dst_chunk) in dst_all.chunks_mut(chunk_toks * d).enumerate() {
                        let t_start = w_i * chunk_toks;
                        let t_end = (t_start + chunk_toks).min(n_tok);
                        let sub_toks = &token_ids[t_start..t_end];
                        let err_ref = &err_slot;
                        s.spawn(move || {
                            let mut w_slot = PageAlignedSlot::new(rb.max(4096) + 8192);
                            let mut rows = [(0usize, 0usize); 32];
                            for (k, &tok) in sub_toks.iter().enumerate() {
                                let n_rows = Self::compute_ple_token_rows(
                                    seq_ref,
                                    cfg_ref,
                                    start_pos + t_start + k,
                                    tok,
                                    &mut rows,
                                );
                                let dst_tok = &mut dst_chunk[k * d..(k + 1) * d];
                                for &(row, h_i) in &rows[..n_rows] {
                                    let f_off = (ple_base_off + row * rb) as u64;
                                    match rdr_ref.read_into_slot(f_off, rb, &mut w_slot) {
                                        Ok(raw) => tm_core::dequantize_row_bytes(
                                            dtype,
                                            raw,
                                            &mut dst_tok[h_i * hd..(h_i + 1) * hd],
                                        ),
                                        Err(e) => {
                                            if let Ok(mut g) = err_ref.lock()
                                                && g.is_none()
                                            {
                                                *g = Some(format!("PLE O_DIRECT read failed: {e}"));
                                            }
                                            return;
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
                if let Ok(mut g) = err_slot.lock()
                    && let Some(msg) = g.take()
                {
                    return Err(CudaError::InvalidDimensions(msg));
                }
                if cache_tags.len() == PLE_CACHE_SLOTS && hd > 0 {
                    let warm_start = n_tok.saturating_sub(256);
                    let mut rows = [(0usize, 0usize); 32];
                    for (i, &tok) in token_ids.iter().enumerate().take(n_tok).skip(warm_start) {
                        let n_rows = Self::compute_ple_token_rows(
                            seq_ref,
                            cfg_ref,
                            start_pos + i,
                            tok,
                            &mut rows,
                        );
                        let src_tok = &dst_all[i * d..(i + 1) * d];
                        for &(row, h_i) in &rows[..n_rows] {
                            if let Ok(tag32) = u32::try_from(row)
                                && tag32 != u32::MAX
                            {
                                let slot = row & (PLE_CACHE_SLOTS - 1);
                                cache_tags[slot] = tag32;
                                cache_vals[slot * hd..(slot + 1) * hd]
                                    .copy_from_slice(&src_tok[h_i * hd..(h_i + 1) * hd]);
                            }
                        }
                    }
                }
            } else {
                let mut rows = [(0usize, 0usize); 32];
                for (i, &tok) in token_ids.iter().enumerate().take(n_tok) {
                    let n_rows = Self::compute_ple_token_rows(
                        seq_ref,
                        cfg_ref,
                        start_pos + i,
                        tok,
                        &mut rows,
                    );
                    let dst_tok = &mut dst_all[i * d..(i + 1) * d];
                    for &(row, h_i) in &rows[..n_rows] {
                        let dst_slice = &mut dst_tok[h_i * hd..(h_i + 1) * hd];
                        let slot = row & (PLE_CACHE_SLOTS - 1);
                        if cache_tags.len() == PLE_CACHE_SLOTS
                            && u64::from(cache_tags[slot]) == row as u64
                        {
                            dst_slice.copy_from_slice(&cache_vals[slot * hd..(slot + 1) * hd]);
                        } else {
                            let f_off = (ple_base_off + row * rb) as u64;
                            let raw = rdr.read_into_slot(f_off, rb, io_slot)?;
                            tm_core::dequantize_row_bytes(dtype, raw, dst_slice);
                            if cache_tags.len() == PLE_CACHE_SLOTS
                                && let Ok(tag32) = u32::try_from(row)
                                && tag32 != u32::MAX
                            {
                                cache_tags[slot] = tag32;
                                cache_vals[slot * hd..(slot + 1) * hd].copy_from_slice(dst_slice);
                            }
                        }
                    }
                }
            }
            return self
                .ple_emb_buf
                .copy_from_pinned_async(0, &self.pinned_ple, 0, n_tok * d * 4);
        }

        let (_, ple_bytes) = ple_f.tensor_bytes("per_layer_token_embd.weight", "global")?;

        if n_tok >= 32 && d > 0 {
            let n_workers = n_tok.div_ceil(32).min(8);
            let chunk_toks = n_tok.div_ceil(n_workers);
            std::thread::scope(|s| {
                for (w_i, dst_chunk) in dst_all.chunks_mut(chunk_toks * d).enumerate() {
                    let t_start = w_i * chunk_toks;
                    let t_end = (t_start + chunk_toks).min(n_tok);
                    let sub_toks = &token_ids[t_start..t_end];
                    s.spawn(move || {
                        for (k, &tok) in sub_toks.iter().enumerate() {
                            Self::stage_ple_token_row(
                                seq_ref,
                                cfg_ref,
                                ple_bytes,
                                dtype,
                                hd,
                                rb,
                                start_pos + t_start + k,
                                tok,
                                &mut dst_chunk[k * d..(k + 1) * d],
                            );
                        }
                    });
                }
            });
            if cache_tags.len() == PLE_CACHE_SLOTS && hd > 0 {
                let warm_start = n_tok.saturating_sub(256);
                let mut rows = [(0usize, 0usize); 32];
                for (i, &tok) in token_ids.iter().enumerate().take(n_tok).skip(warm_start) {
                    let n_rows = Self::compute_ple_token_rows(
                        seq_ref,
                        cfg_ref,
                        start_pos + i,
                        tok,
                        &mut rows,
                    );
                    let src_tok = &dst_all[i * d..(i + 1) * d];
                    for &(row, h_i) in &rows[..n_rows] {
                        if let Ok(tag32) = u32::try_from(row)
                            && tag32 != u32::MAX
                        {
                            let slot = row & (PLE_CACHE_SLOTS - 1);
                            cache_tags[slot] = tag32;
                            cache_vals[slot * hd..(slot + 1) * hd]
                                .copy_from_slice(&src_tok[h_i * hd..(h_i + 1) * hd]);
                        }
                    }
                }
            }
        } else {
            for (i, &tok) in token_ids.iter().enumerate().take(n_tok) {
                Self::stage_ple_token_row_cached(
                    seq_ref,
                    cfg_ref,
                    ple_bytes,
                    dtype,
                    hd,
                    rb,
                    start_pos + i,
                    tok,
                    cache_tags,
                    cache_vals,
                    &mut dst_all[i * d..(i + 1) * d],
                );
            }
        }
        self.ple_emb_buf
            .copy_from_pinned_async(0, &self.pinned_ple, 0, n_tok * d * 4)
    }

    #[inline]
    fn hc_down_uses_q8(&self, mat: &CudaMat, hc_dim: usize, n_tok: usize) -> bool {
        if n_tok <= crate::kernels::MMVQ_MAX_TOK {
            is_q8_1_mmvq_dtype(mat.dtype)
        } else {
            crate::kernels::is_mmq_dtype(mat.dtype, hc_dim)
                && self.kernels.mmq_q8_1_gemm_bn16_f32.is_some()
                && self.kernels.mmq_q8_1_gemm_bn64_f32.is_some()
        }
    }

    fn launch_hc_mix_at(
        &self,
        res_hc_ptr: CUdeviceptr,
        hc_w: &CudaHc,
        mixed_ptr: CUdeviceptr,
        inject_ptr: Option<CUdeviceptr>,
        n_tok: usize,
        norm_already_done: bool,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * d;
        let hc_lr = self.cfg.hc_low_rank;

        let down_q8 = self.hc_down_uses_q8(&hc_w.down, hc_dim, n_tok);
        let inj_q8 = hc_w
            .inject
            .as_ref()
            .is_some_and(|m| self.hc_down_uses_q8(m, hc_dim, n_tok));
        let want_xn_q8 = hc_dim.is_multiple_of(32) && (down_q8 || inj_q8);

        if !norm_already_done {
            if want_xn_q8
                && d.is_multiple_of(32)
                && let Some(fn_norm_q8) = self.qk.hc_rms_norm_quant_q8_1
            {
                let mut pr = res_hc_ptr;
                let mut pw = hc_w.norm.device_ptr();
                let mut px = self.hc_xn_buf.device_ptr();
                let mut pq = self.xq_scratch.device_ptr();
                let mut cd = d as i32;
                let mut ch = hc as i32;
                let mut eps = self.cfg.rms_eps;
                let mut args: [*mut c_void; 7] = [
                    (&mut pr as *mut CUdeviceptr).cast(),
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut px as *mut CUdeviceptr).cast(),
                    (&mut pq as *mut CUdeviceptr).cast(),
                    (&mut cd as *mut i32).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                // SAFETY: Matches `qwen4exp_hc_rms_norm_quant_q8_1_f32`.
                unsafe {
                    self.ctx.launch(
                        "qwen4exp_hc_rms_norm_quant_q8_1_f32",
                        fn_norm_q8,
                        (hc as u32, n_tok as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            } else {
                let mut pr = res_hc_ptr;
                let mut pw = hc_w.norm.device_ptr();
                let mut px = self.hc_xn_buf.device_ptr();
                let mut cd = d as i32;
                let mut ch = hc as i32;
                let mut eps = self.cfg.rms_eps;
                let mut args: [*mut c_void; 6] = [
                    (&mut pr as *mut CUdeviceptr).cast(),
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut px as *mut CUdeviceptr).cast(),
                    (&mut cd as *mut i32).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                // SAFETY: Matches `qwen4exp_hc_rms_norm_f32`.
                unsafe {
                    self.ctx.launch(
                        "qwen4exp_hc_rms_norm_f32",
                        self.qk.hc_rms_norm,
                        (hc as u32, n_tok as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                if want_xn_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        self.hc_xn_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        hc_dim,
                        n_tok,
                    )?;
                }
            }
        }

        let up_q8_mmvq = n_tok <= crate::kernels::MMVQ_MAX_TOK
            && hc_lr.is_multiple_of(32)
            && is_q8_1_mmvq_dtype(hc_w.up.dtype);
        let up_q8_mmq = n_tok > crate::kernels::MMVQ_MAX_TOK
            && hc_lr.is_multiple_of(32)
            && crate::kernels::is_mmq_dtype(hc_w.up.dtype, hc_lr)
            && self.kernels.mmq_q8_1_gemm_bn16_f32.is_some()
            && self.kernels.mmq_q8_1_gemm_bn64_f32.is_some();
        let up_q8 = up_q8_mmvq || up_q8_mmq;
        let can_fuse_up_mix = up_q8_mmvq
            && hc_w.up.dtype == tm_core::DType::Q8_0
            && hc_lr <= 512
            && self.qk.hc_up_q8_0_mix_gate.is_some();

        let use_fused_di_split = inject_ptr.is_some()
            && hc_w.down_inject.is_some()
            && hc_lr.is_multiple_of(32)
            && hc <= 32
            && self.qk.split_lo_inject_silu_quant_q8_1.is_some();

        let (lo_f32_ptr, lo_xq_ready) = if use_fused_di_split
            && let (Some(w_di), Some(p_inj), Some(fn_split)) = (
                hc_w.down_inject.as_ref(),
                inject_ptr,
                self.qk.split_lo_inject_silu_quant_q8_1,
            ) {
            self.kernels.launch_linear(
                &self.ctx,
                w_di,
                self.hc_xn_buf.device_ptr(),
                self.xq_scratch.device_ptr(),
                want_xn_q8 && down_q8,
                self.hc_lo_buf.device_ptr(),
                n_tok,
                false,
            )?;
            let need_lo_f32 = !can_fuse_up_mix && !up_q8;
            // Non-aliasing F32 output buffer (`sub_out_buf` is `[MAX_CUDA_BATCH, d >= hc_lr]` and free during HC mix!).
            let dst_lo_ptr = if need_lo_f32 {
                self.sub_out_buf.device_ptr()
            } else {
                0
            };
            let dst_q8_ptr = if up_q8 {
                self.xq_scratch.device_ptr()
            } else {
                0
            };
            let mut pp = self.hc_lo_buf.device_ptr();
            let mut plo = dst_lo_ptr;
            let mut pinj = p_inj;
            let mut pq = dst_q8_ptr;
            let mut sc = 1.0 / (hc as f32);
            let mut clr = hc_lr as i32;
            let mut chc = hc as i32;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut pp as *mut CUdeviceptr).cast(),
                (&mut plo as *mut CUdeviceptr).cast(),
                (&mut pinj as *mut CUdeviceptr).cast(),
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut sc as *mut f32).cast(),
                (&mut clr as *mut i32).cast(),
                (&mut chc as *mut i32).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            let n_blocks = (hc_lr / 32) as u32;
            // SAFETY: Matches `qwen4exp_split_lo_inject_silu_quant_q8_1_f32`.
            unsafe {
                self.ctx.launch(
                    "qwen4exp_split_lo_inject_silu_quant_q8_1_f32",
                    fn_split,
                    (n_blocks.div_ceil(4), n_tok as u32, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )?;
            }
            (dst_lo_ptr, up_q8)
        } else {
            self.kernels.launch_linear(
                &self.ctx,
                &hc_w.down,
                self.hc_xn_buf.device_ptr(),
                self.xq_scratch.device_ptr(),
                want_xn_q8 && down_q8,
                self.hc_lo_buf.device_ptr(),
                n_tok,
                false,
            )?;
            if let (Some(w_inj), Some(p_inj)) = (&hc_w.inject, inject_ptr) {
                self.kernels.launch_linear(
                    &self.ctx,
                    w_inj,
                    self.hc_xn_buf.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    want_xn_q8 && inj_q8,
                    p_inj,
                    n_tok,
                    false,
                )?;
            }
            let lo_xq = if up_q8 && let Some(fn_silu_q8) = self.qk.scale_silu_quant_q8_1 {
                let mut pl = self.hc_lo_buf.device_ptr();
                let mut pq = self.xq_scratch.device_ptr();
                let mut sc = 1.0 / (hc as f32);
                let mut cols_i = hc_lr as i32;
                let mut nt = n_tok as i32;
                let mut wf32 = i32::from(!can_fuse_up_mix);
                let mut args: [*mut c_void; 6] = [
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut pq as *mut CUdeviceptr).cast(),
                    (&mut sc as *mut f32).cast(),
                    (&mut cols_i as *mut i32).cast(),
                    (&mut nt as *mut i32).cast(),
                    (&mut wf32 as *mut i32).cast(),
                ];
                let n_blocks = (hc_lr / 32) as u32;
                // SAFETY: Matches `qwen4exp_scale_silu_quant_q8_1_f32`.
                unsafe {
                    self.ctx.launch(
                        "qwen4exp_scale_silu_quant_q8_1_f32",
                        fn_silu_q8,
                        (n_blocks.div_ceil(4), n_tok as u32, 1),
                        (32, 4, 1),
                        0,
                        &mut args,
                    )?;
                }
                true
            } else {
                let mut pl = self.hc_lo_buf.device_ptr();
                let mut sc = 1.0 / (hc as f32);
                let mut n = n_tok * hc_lr;
                let mut args: [*mut c_void; 3] = [
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut sc as *mut f32).cast(),
                    (&mut n as *mut usize).cast(),
                ];
                // SAFETY: Matches `qwen4exp_scale_silu_f32`.
                unsafe {
                    self.ctx.launch(
                        "qwen4exp_scale_silu_f32",
                        self.qk.scale_silu,
                        (((n_tok * hc_lr) as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                false
            };
            (self.hc_lo_buf.device_ptr(), lo_xq)
        };

        if can_fuse_up_mix
            && lo_xq_ready
            && let Some(fn_up_mix) = self.qk.hc_up_q8_0_mix_gate
        {
            let mut pu = hc_w.up.ptr();
            let mut pq = self.xq_scratch.device_ptr();
            let mut px = self.hc_xn_buf.device_ptr();
            let mut pm = mixed_ptr;
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut clr = hc_lr as i32;
            let mut args: [*mut c_void; 7] = [
                (&mut pu as *mut CUdeviceptr).cast(),
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut clr as *mut i32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_hc_up_q8_0_mix_gate_f32`.
            return unsafe {
                self.ctx.launch(
                    "qwen4exp_hc_up_q8_0_mix_gate_f32",
                    fn_up_mix,
                    ((d as u32).div_ceil(4), n_tok as u32, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
            };
        }

        self.kernels.launch_linear(
            &self.ctx,
            &hc_w.up,
            lo_f32_ptr,
            self.xq_scratch.device_ptr(),
            lo_xq_ready,
            self.hc_gate_buf.device_ptr(),
            n_tok,
            false,
        )?;

        {
            let mut px = self.hc_xn_buf.device_ptr();
            let mut pg = self.hc_gate_buf.device_ptr();
            let mut pm = mixed_ptr;
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_hc_mix_gate_f32`.
            unsafe {
                self.ctx.launch(
                    "qwen4exp_hc_mix_gate_f32",
                    self.qk.hc_mix_gate,
                    ((d as u32).div_ceil(256), n_tok as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )
            }
        }
    }

    fn launch_hc_mix(
        &self,
        hc_w: &CudaHc,
        mixed_ptr: CUdeviceptr,
        inject_ptr: Option<CUdeviceptr>,
        n_tok: usize,
        norm_already_done: bool,
    ) -> Result<(), CudaError> {
        self.launch_hc_mix_at(
            self.res_hc_buf.device_ptr(),
            hc_w,
            mixed_ptr,
            inject_ptr,
            n_tok,
            norm_already_done,
        )
    }

    fn launch_hc_combine_and_next_norm_at(
        &self,
        res_hc_ptr: CUdeviceptr,
        sub_ptr: CUdeviceptr,
        inject_ptr: CUdeviceptr,
        next_hc_w: &CudaHc,
        n_tok: usize,
    ) -> Result<bool, CudaError> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * d;
        let Some(fn_comb_norm) = self.qk.hc_combine_rms_norm_quant_q8_1 else {
            return Ok(false);
        };
        let down_q8 = self.hc_down_uses_q8(&next_hc_w.down, hc_dim, n_tok);
        let inj_q8 = next_hc_w
            .inject
            .as_ref()
            .is_some_and(|m| self.hc_down_uses_q8(m, hc_dim, n_tok));
        let want_xn_q8 = hc_dim.is_multiple_of(32) && (down_q8 || inj_q8);
        if want_xn_q8 && !d.is_multiple_of(32) {
            return Ok(false);
        }
        let mut pr = res_hc_ptr;
        let mut ps = sub_ptr;
        let mut pi = inject_ptr;
        let mut pw = next_hc_w.norm.device_ptr();
        let mut px = self.hc_xn_buf.device_ptr();
        let mut pq = if want_xn_q8 {
            self.xq_scratch.device_ptr()
        } else {
            0
        };
        let mut cd = d as i32;
        let mut ch = hc as i32;
        let mut eps = self.cfg.rms_eps;
        let mut args: [*mut c_void; 9] = [
            (&mut pr as *mut CUdeviceptr).cast(),
            (&mut ps as *mut CUdeviceptr).cast(),
            (&mut pi as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pq as *mut CUdeviceptr).cast(),
            (&mut cd as *mut i32).cast(),
            (&mut ch as *mut i32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        // SAFETY: Matches `qwen4exp_hc_combine_rms_norm_quant_q8_1_f32`.
        unsafe {
            self.ctx.launch(
                "qwen4exp_hc_combine_rms_norm_quant_q8_1_f32",
                fn_comb_norm,
                (hc as u32, n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    fn launch_hc_combine_at(
        &self,
        res_hc_ptr: CUdeviceptr,
        sub_ptr: CUdeviceptr,
        inject_ptr: CUdeviceptr,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let mut pr = res_hc_ptr;
        let mut ps = sub_ptr;
        let mut pi = inject_ptr;
        let mut cd = d as i32;
        let mut ch = hc as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut pr as *mut CUdeviceptr).cast(),
            (&mut ps as *mut CUdeviceptr).cast(),
            (&mut pi as *mut CUdeviceptr).cast(),
            (&mut cd as *mut i32).cast(),
            (&mut ch as *mut i32).cast(),
        ];
        // SAFETY: Matches `qwen4exp_hc_combine_f32`.
        unsafe {
            self.ctx.launch(
                "qwen4exp_hc_combine_f32",
                self.qk.hc_combine,
                (((hc * d) as u32).div_ceil(256), n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_one_qwen4_layer(
        &self,
        l: &CudaQwen4Layer,
        res_hc_ptr: CUdeviceptr,
        n_tok: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        save_spec_state: bool,
        ple_xq_ready: bool,
        ple_ordinal: &mut usize,
        already_normed_attn: bool,
        next_hc_norm: Option<&CudaHc>,
    ) -> Result<bool, CudaError> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * d;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let hk = self.cfg.ssm_n_group;
        let hv = self.cfg.ssm_dt_rank;
        let s_dim = self.cfg.ssm_state_size;
        let dv_dim = self.cfg.ssm_head_v_dim();
        let conv_dim = self.cfg.conv_dim();
        let idx_nh = self.cfg.indexer_n_head;
        let idx_d = self.cfg.indexer_key_len;

        if let Some(ref ple) = l.ple {
            let (ple_xq_ptr, key_xq_ok, val_xq_ok) = if ple_xq_ready {
                (
                    self.ple_xq_buf.device_ptr(),
                    is_q8_1_mmvq_dtype(ple.key.dtype),
                    is_q8_1_mmvq_dtype(ple.value.dtype),
                )
            } else {
                (self.xq_scratch.device_ptr(), false, false)
            };
            self.kernels.launch_linear(
                &self.ctx,
                &ple.key,
                self.ple_emb_buf.device_ptr(),
                ple_xq_ptr,
                key_xq_ok,
                self.ple_key_buf.device_ptr(),
                n_tok,
                false,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &ple.value,
                self.ple_emb_buf.device_ptr(),
                ple_xq_ptr,
                val_xq_ok,
                self.ple_val_buf.device_ptr(),
                n_tok,
                false,
            )?;
            {
                let mut pr = res_hc_ptr;
                let mut pk = self.ple_key_buf.device_ptr();
                let mut pv = self.ple_val_buf.device_ptr();
                let mut pnk = ple.norm_key.device_ptr();
                let mut pnq = ple.norm_query.device_ptr();
                let mut pnc = ple.norm_conv.device_ptr();
                let mut pg = self.ple_gated_buf.device_ptr();
                let mut pn = self.ple_normed_buf.device_ptr();
                let mut cd = d as i32;
                let mut ch = hc as i32;
                let mut eps = self.cfg.rms_eps;
                let mut args: [*mut c_void; 11] = [
                    (&mut pr as *mut CUdeviceptr).cast(),
                    (&mut pk as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut CUdeviceptr).cast(),
                    (&mut pnk as *mut CUdeviceptr).cast(),
                    (&mut pnq as *mut CUdeviceptr).cast(),
                    (&mut pnc as *mut CUdeviceptr).cast(),
                    (&mut pg as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut CUdeviceptr).cast(),
                    (&mut cd as *mut i32).cast(),
                    (&mut ch as *mut i32).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                // SAFETY: Matches `qwen4exp_ple_gate_norm_f32`.
                unsafe {
                    self.ctx.launch(
                        "qwen4exp_ple_gate_norm_f32",
                        self.qk.ple_gate_norm,
                        (hc as u32, n_tok as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            if save_spec_state {
                let dst_off = (*ple_ordinal) * (MAX_SPEC_WINDOW + 1) * hc_dim * 4;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    self.spec_ple_normed.device_ptr() + dst_off as u64,
                    self.ple_normed_buf.device_ptr(),
                    n_tok * hc_dim,
                    n_tok * hc_dim,
                    n_tok * hc_dim,
                    1,
                )?;
            }
            *ple_ordinal += 1;
            {
                let mut pr = res_hc_ptr;
                let mut pg = self.ple_gated_buf.device_ptr();
                let mut pn = self.ple_normed_buf.device_ptr();
                let mut pcw = ple.conv1d.device_ptr();
                let mut ph = self.ple_conv_hist.device_ptr();
                let mut chd = hc_dim as i32;
                let mut ck = self.cfg.ple_conv_kernel as i32;
                let mut cs = self.cfg.ple_ngram_size as i32;
                let mut nt = n_tok as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut pr as *mut CUdeviceptr).cast(),
                    (&mut pg as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut CUdeviceptr).cast(),
                    (&mut pcw as *mut CUdeviceptr).cast(),
                    (&mut ph as *mut CUdeviceptr).cast(),
                    (&mut chd as *mut i32).cast(),
                    (&mut ck as *mut i32).cast(),
                    (&mut cs as *mut i32).cast(),
                    (&mut nt as *mut i32).cast(),
                ];
                // SAFETY: Matches `qwen4exp_ple_dilated_conv_add_f32`.
                unsafe {
                    self.ctx.launch(
                        "qwen4exp_ple_dilated_conv_add_f32",
                        self.qk.ple_dilated_conv,
                        ((hc_dim as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        // 1. Attention / GDN HC Mix
        self.launch_hc_mix_at(
            res_hc_ptr,
            &l.hc_attn,
            self.cur_buf.device_ptr(),
            Some(self.hc_inject_buf.device_ptr()),
            n_tok,
            already_normed_attn && l.ple.is_none(),
        )?;

        let can_share_q8 = n_tok <= crate::kernels::MMVQ_MAX_TOK && d.is_multiple_of(32);
        let mmq_ready = self.kernels.mmq_q8_1_gemm_bn16_f32.is_some()
            && self.kernels.mmq_q8_1_gemm_bn64_f32.is_some();
        match &l.attn {
            CudaQwen4Attn::GdnSigmoid {
                wqkv,
                wz,
                wqkv_z,
                w_alpha,
                w_beta,
                conv1d,
                ssm_a,
                ssm_dt_bias,
                ssm_norm,
                w_out,
                conv_hist,
                ssm_state,
                spec,
            } => {
                let qkv_q8 = if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                    is_q8_1_mmvq_dtype(wqkv.dtype)
                } else {
                    mmq_ready && crate::kernels::is_mmq_dtype(wqkv.dtype, d)
                };
                let z_q8 = if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                    is_q8_1_mmvq_dtype(wz.dtype)
                } else {
                    mmq_ready && crate::kernels::is_mmq_dtype(wz.dtype, d)
                };
                let ab_q8 = can_share_q8
                    && (is_q8_1_mmvq_dtype(w_alpha.dtype) || is_q8_1_mmvq_dtype(w_beta.dtype));
                let xq_cur_ready = d.is_multiple_of(32) && (qkv_q8 || z_q8 || ab_q8);
                if xq_cur_ready {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                let fused_qkv_z = n_tok == 1 && !save_spec_state && wqkv_z.is_some();
                let z_step_ptr = if fused_qkv_z && let Some(w_qz) = wqkv_z.as_ref() {
                    self.kernels.launch_linear(
                        &self.ctx,
                        w_qz,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        xq_cur_ready && qkv_q8,
                        self.qkv_buf.device_ptr(),
                        1,
                        false,
                    )?;
                    self.qkv_buf.device_ptr() + (conv_dim * 4) as u64
                } else {
                    self.kernels.launch_linear(
                        &self.ctx,
                        wqkv,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        xq_cur_ready && qkv_q8,
                        self.qkv_buf.device_ptr(),
                        n_tok,
                        false,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        wz,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        xq_cur_ready && z_q8,
                        self.z_buf.device_ptr(),
                        n_tok,
                        false,
                    )?;
                    self.z_buf.device_ptr()
                };
                let fused_ab_f32 = n_tok == 1
                    && !save_spec_state
                    && w_alpha.dtype == tm_core::DType::F32
                    && w_beta.dtype == tm_core::DType::F32
                    && d >= 1024
                    && d.is_multiple_of(8)
                    && ((w_alpha.ptr()
                        | w_beta.ptr()
                        | self.cur_buf.device_ptr()
                        | (w_alpha.row_bytes as u64)
                        | (w_beta.row_bytes as u64))
                        & 15)
                        == 0
                    && self.qk.gdn_dual_ab_gates_step.is_some();
                let fused_ab_q8_0 = n_tok == 1
                    && !save_spec_state
                    && xq_cur_ready
                    && w_alpha.dtype == tm_core::DType::Q8_0
                    && w_beta.dtype == tm_core::DType::Q8_0
                    && d >= 1024
                    && d.is_multiple_of(32)
                    && self.qk.gdn_dual_ba_q8_0_gates_step.is_some();
                let fused_ab_gates = fused_ab_f32 || fused_ab_q8_0;

                if fused_ab_f32 && let Some(fn_ab) = self.qk.gdn_dual_ab_gates_step {
                    let mut pwa = w_alpha.ptr();
                    let mut pwb = w_beta.ptr();
                    let mut px = self.cur_buf.device_ptr();
                    let mut psa = ssm_a.device_ptr();
                    let mut pdb = ssm_dt_bias.device_ptr();
                    let mut pg = self.gdn_g_buf.device_ptr();
                    let mut pbo = self.gdn_b_buf.device_ptr();
                    let mut chv = hv as i32;
                    let mut cols_i = d as i32;
                    let mut args: [*mut c_void; 9] = [
                        (&mut pwa as *mut CUdeviceptr).cast(),
                        (&mut pwb as *mut CUdeviceptr).cast(),
                        (&mut px as *mut CUdeviceptr).cast(),
                        (&mut psa as *mut CUdeviceptr).cast(),
                        (&mut pdb as *mut CUdeviceptr).cast(),
                        (&mut pg as *mut CUdeviceptr).cast(),
                        (&mut pbo as *mut CUdeviceptr).cast(),
                        (&mut chv as *mut i32).cast(),
                        (&mut cols_i as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `gdn_dual_ab_gates_step_f32`.
                    unsafe {
                        self.ctx.launch(
                            "gdn_dual_ab_gates_step_f32",
                            fn_ab,
                            (hv as u32, 1, 1),
                            (32, 4, 1),
                            0,
                            &mut args,
                        )?;
                    }
                } else if fused_ab_q8_0 && let Some(fn_ab_q8) = self.qk.gdn_dual_ba_q8_0_gates_step
                {
                    let mut pwa = w_alpha.ptr();
                    let mut pwb = w_beta.ptr();
                    let mut pxq = self.xq_scratch.device_ptr();
                    let mut psa = ssm_a.device_ptr();
                    let mut pdb = ssm_dt_bias.device_ptr();
                    let mut pg = self.gdn_g_buf.device_ptr();
                    let mut pbo = self.gdn_b_buf.device_ptr();
                    let mut chv = hv as i32;
                    let mut cols_i = d as i32;
                    let mut args: [*mut c_void; 9] = [
                        (&mut pwa as *mut CUdeviceptr).cast(),
                        (&mut pwb as *mut CUdeviceptr).cast(),
                        (&mut pxq as *mut CUdeviceptr).cast(),
                        (&mut psa as *mut CUdeviceptr).cast(),
                        (&mut pdb as *mut CUdeviceptr).cast(),
                        (&mut pg as *mut CUdeviceptr).cast(),
                        (&mut pbo as *mut CUdeviceptr).cast(),
                        (&mut chv as *mut i32).cast(),
                        (&mut cols_i as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `gdn_dual_ba_q8_0_gates_step_f32`.
                    unsafe {
                        self.ctx.launch(
                            "gdn_dual_ba_q8_0_gates_step_f32",
                            fn_ab_q8,
                            (hv as u32, 1, 1),
                            (32, 4, 1),
                            0,
                            &mut args,
                        )?;
                    }
                } else {
                    self.kernels.launch_linear(
                        &self.ctx,
                        w_alpha,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        xq_cur_ready && is_q8_1_mmvq_dtype(w_alpha.dtype),
                        self.alpha_buf.device_ptr(),
                        n_tok,
                        false,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        w_beta,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        xq_cur_ready && is_q8_1_mmvq_dtype(w_beta.dtype),
                        self.beta_buf.device_ptr(),
                        n_tok,
                        false,
                    )?;
                }
                if save_spec_state && let Some(sp_bufs) = spec.as_ref() {
                    sp_bufs
                        .spec_qkv
                        .copy_from_device(&self.qkv_buf, n_tok * conv_dim * 4)?;
                    sp_bufs
                        .spec_alpha
                        .copy_from_device(&self.alpha_buf, n_tok * hv * 4)?;
                    sp_bufs
                        .spec_beta
                        .copy_from_device(&self.beta_buf, n_tok * hv * 4)?;
                }

                let mut gdn_out_q8_ready = false;
                if n_tok > 1 || save_spec_state {
                    let (conv_snap_ptr, ssm_snap_ptr) = if save_spec_state {
                        spec.as_ref().map_or((0, 0), |sp| {
                            (sp.conv_snap.device_ptr(), sp.ssm_snap.device_ptr())
                        })
                    } else {
                        (0, 0)
                    };
                    self.kernels.launch_gdn_multi_step(
                        &self.ctx,
                        self.qkv_buf.device_ptr(),
                        self.z_buf.device_ptr(),
                        self.alpha_buf.device_ptr(),
                        self.beta_buf.device_ptr(),
                        conv_hist.device_ptr(),
                        conv_hist.device_ptr(),
                        conv_snap_ptr,
                        conv1d.device_ptr(),
                        ssm_a.device_ptr(),
                        ssm_dt_bias.device_ptr(),
                        ssm_norm.device_ptr(),
                        ssm_state.device_ptr(),
                        ssm_state.device_ptr(),
                        ssm_snap_ptr,
                        self.q_buf.device_ptr(),
                        self.k_buf.device_ptr(),
                        self.hb_buf.device_ptr(),
                        self.gdn_g_buf.device_ptr(),
                        self.gdn_b_buf.device_ptr(),
                        self.v_buf.device_ptr(),
                        conv_dim,
                        self.cfg.ssm_conv_kernel,
                        hk,
                        hv,
                        s_dim,
                        dv_dim,
                        self.cfg.rms_eps,
                        1, // Sigmoid gated RMSNorm (`qwen4exp`)
                        n_tok,
                    )?;
                } else {
                    let qkv_t = self.qkv_buf.device_ptr();
                    let z_t = z_step_ptr;
                    let a_t = self.alpha_buf.device_ptr();
                    let b_t = self.beta_buf.device_ptr();
                    let out_t = self.v_buf.device_ptr();

                    // 1. Causal Conv1d + SiLU BEFORE split
                    {
                        let mut pqkv = qkv_t;
                        let mut phist = conv_hist.device_ptr();
                        let mut pcw = conv1d.device_ptr();
                        let mut pq = self.q_buf.device_ptr();
                        let mut pk = self.k_buf.device_ptr();
                        let mut pv = self.hb_buf.device_ptr();
                        let mut cd = conv_dim as i32;
                        let mut dc = self.cfg.ssm_conv_kernel as i32;
                        let mut kd = (hk * s_dim) as i32;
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
                    // 2. Per-head Q (`* 1/sqrt(S)`) & K L2 norm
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
                    // 3. Gates `g` and `beta` (skipped when already computed by `gdn_dual_ab_gates_step_f32`!)
                    if !fused_ab_gates {
                        let mut pa = a_t;
                        let mut pb = b_t;
                        let mut psa = ssm_a.device_ptr();
                        let mut pdb = ssm_dt_bias.device_ptr();
                        let mut pg = self.gdn_g_buf.device_ptr();
                        let mut pbo = self.gdn_b_buf.device_ptr();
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
                    // 4. Warp-sharded GDN state recurrence (`vh % HK`)
                    {
                        let mut pst = ssm_state.device_ptr();
                        let mut pq = self.q_buf.device_ptr();
                        let mut pk = self.k_buf.device_ptr();
                        let mut pv = self.hb_buf.device_ptr();
                        let mut pg = self.gdn_g_buf.device_ptr();
                        let mut pb = self.gdn_b_buf.device_ptr();
                        let mut py = out_t;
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
                            )?;
                        }
                    }
                    // Sigmoid-gated RMSNorm (`qwen4exp.cpp:667`) + optional fused `Q8_1` quantize (`ADR-035`)!
                    if is_q8_1_mmvq_dtype(w_out.dtype)
                        && dv_dim.is_multiple_of(32)
                        && let Some(fn_gnq) = self.qk.gdn_norm_gated_sigmoid_quant_q8_1
                    {
                        let mut po = out_t;
                        let mut pz = z_t;
                        let mut pn = ssm_norm.device_ptr();
                        let mut pxq = self.xq_scratch.device_ptr();
                        let mut dv = dv_dim as i32;
                        let mut eps = self.cfg.rms_eps;
                        let mut args: [*mut c_void; 6] = [
                            (&mut po as *mut CUdeviceptr).cast(),
                            (&mut pz as *mut CUdeviceptr).cast(),
                            (&mut pn as *mut CUdeviceptr).cast(),
                            (&mut pxq as *mut CUdeviceptr).cast(),
                            (&mut dv as *mut i32).cast(),
                            (&mut eps as *mut f32).cast(),
                        ];
                        // SAFETY: Matches `gdn_rms_norm_gated_sigmoid_quant_q8_1_f32`.
                        unsafe {
                            self.ctx.launch(
                                "gdn_rms_norm_gated_sigmoid_quant_q8_1_f32",
                                fn_gnq,
                                (hv as u32, 1, 1),
                                (32, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        gdn_out_q8_ready = true;
                    } else {
                        let mut po = out_t;
                        let mut pz = z_t;
                        let mut pn = ssm_norm.device_ptr();
                        let mut dv = dv_dim as i32;
                        let mut eps = self.cfg.rms_eps;
                        let mut args: [*mut c_void; 5] = [
                            (&mut po as *mut CUdeviceptr).cast(),
                            (&mut pz as *mut CUdeviceptr).cast(),
                            (&mut pn as *mut CUdeviceptr).cast(),
                            (&mut dv as *mut i32).cast(),
                            (&mut eps as *mut f32).cast(),
                        ];
                        // SAFETY: Matches `gdn_rms_norm_gated_sigmoid_f32`.
                        unsafe {
                            self.ctx.launch(
                                "gdn_rms_norm_gated_sigmoid_f32",
                                self.qk.gdn_norm_gated_sigmoid,
                                (hv as u32, 1, 1),
                                (32, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                }

                self.kernels.launch_linear(
                    &self.ctx,
                    w_out,
                    self.v_buf.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    gdn_out_q8_ready,
                    self.sub_out_buf.device_ptr(),
                    n_tok,
                    false,
                )?;
            }
            CudaQwen4Attn::FullQsa {
                q_norm,
                k_norm,
                wqg,
                wk,
                wv,
                wqkv_all,
                wo,
                idx_q_proj,
                idx_k_proj,
                idx_qk_proj,
                idx_q_norm,
                idx_k_norm,
                pool_ratio,
                k_cache,
                v_cache,
                idx_k_cache,
                idx_pooled,
            } => {
                let is_q8_kv = self.kv_type == KvType::Q8_0;
                let fused_prep = if is_q8_kv {
                    if self.cfg.head_dim <= 256 && self.cfg.head_dim.is_multiple_of(32) {
                        self.qk
                            .qsa_prep_qkv_q8_0
                            .map(|f| (f, "qwen4exp_qsa_prep_qkv_q8_0_f32"))
                    } else {
                        None
                    }
                } else if self.cfg.head_dim <= 256 {
                    self.qk
                        .qsa_prep_qkv_f16
                        .map(|f| (f, "qwen4exp_qsa_prep_qkv_f16_f32"))
                } else {
                    None
                };

                let qsa_cur_q8 = d.is_multiple_of(32)
                    && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                        is_q8_1_mmvq_dtype(wqg.dtype)
                            || is_q8_1_mmvq_dtype(wk.dtype)
                            || is_q8_1_mmvq_dtype(wv.dtype)
                            || is_q8_1_mmvq_dtype(idx_q_proj.dtype)
                            || is_q8_1_mmvq_dtype(idx_k_proj.dtype)
                    } else {
                        mmq_ready
                            && (crate::kernels::is_mmq_dtype(wqg.dtype, d)
                                || crate::kernels::is_mmq_dtype(wk.dtype, d)
                                || crate::kernels::is_mmq_dtype(wv.dtype, d))
                    };
                if qsa_cur_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        self.cur_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                let qkv_packed_elems = 2 * q_dim + 2 * kv_dim;
                let use_wqkv_all = wqkv_all.is_some()
                    && (n_tok == 1 || fused_prep.is_some())
                    && n_tok * qkv_packed_elems * 4 <= self.qkv_buf.byte_len();
                let (qg_in_ptr, k_in_ptr, v_in_ptr, qkv_packed_stride) =
                    if use_wqkv_all && let Some(w_all) = wqkv_all.as_ref() {
                        let w_all_q8 = qsa_cur_q8
                            && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                                is_q8_1_mmvq_dtype(w_all.dtype)
                            } else {
                                mmq_ready && crate::kernels::is_mmq_dtype(w_all.dtype, d)
                            };
                        self.kernels.launch_linear(
                            &self.ctx,
                            w_all,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            w_all_q8,
                            self.qkv_buf.device_ptr(),
                            n_tok,
                            false,
                        )?;
                        let base = self.qkv_buf.device_ptr();
                        (
                            base,
                            base + (2 * q_dim * 4) as u64,
                            base + ((2 * q_dim + kv_dim) * 4) as u64,
                            if n_tok > 1 {
                                qkv_packed_elems as i32
                            } else {
                                0i32
                            },
                        )
                    } else {
                        self.kernels.launch_linear(
                            &self.ctx,
                            wqg,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            qsa_cur_q8
                                && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                                    is_q8_1_mmvq_dtype(wqg.dtype)
                                } else {
                                    mmq_ready && crate::kernels::is_mmq_dtype(wqg.dtype, d)
                                },
                            self.qkv_buf.device_ptr(),
                            n_tok,
                            false,
                        )?;
                        self.kernels.launch_linear(
                            &self.ctx,
                            wk,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            qsa_cur_q8
                                && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                                    is_q8_1_mmvq_dtype(wk.dtype)
                                } else {
                                    mmq_ready && crate::kernels::is_mmq_dtype(wk.dtype, d)
                                },
                            self.k_buf.device_ptr(),
                            n_tok,
                            false,
                        )?;
                        self.kernels.launch_linear(
                            &self.ctx,
                            wv,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            qsa_cur_q8
                                && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                                    is_q8_1_mmvq_dtype(wv.dtype)
                                } else {
                                    mmq_ready && crate::kernels::is_mmq_dtype(wv.dtype, d)
                                },
                            self.v_buf.device_ptr(),
                            n_tok,
                            false,
                        )?;
                        (
                            self.qkv_buf.device_ptr(),
                            self.k_buf.device_ptr(),
                            self.v_buf.device_ptr(),
                            0i32,
                        )
                    };
                let idx_packed_elems = (idx_nh + 1) * idx_d;
                let use_idx_qk = idx_qk_proj.is_some()
                    && n_tok * idx_packed_elems * 4 <= self.hc_gate_buf.byte_len();
                let (idx_q_in_ptr, idx_k_in_ptr, idx_q_out_ptr, idx_packed_stride) =
                    if use_idx_qk && let Some(w_iqk) = idx_qk_proj.as_ref() {
                        let w_iqk_q8 = qsa_cur_q8
                            && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                                is_q8_1_mmvq_dtype(w_iqk.dtype)
                            } else {
                                mmq_ready && crate::kernels::is_mmq_dtype(w_iqk.dtype, d)
                            };
                        // `hc_gate_buf` (`[MAX_CUDA_BATCH, hc_dim]`) is free during QSA attention -> non-aliasing!
                        let base = self.hc_gate_buf.device_ptr();
                        self.kernels.launch_linear(
                            &self.ctx,
                            w_iqk,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            w_iqk_q8,
                            base,
                            n_tok,
                            false,
                        )?;
                        (
                            base,
                            base + (idx_nh * idx_d * 4) as u64,
                            self.idx_q_buf.device_ptr(),
                            idx_packed_elems as i32,
                        )
                    } else {
                        self.kernels.launch_linear(
                            &self.ctx,
                            idx_q_proj,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            qsa_cur_q8 && is_q8_1_mmvq_dtype(idx_q_proj.dtype),
                            self.idx_q_buf.device_ptr(),
                            n_tok,
                            false,
                        )?;
                        self.kernels.launch_linear(
                            &self.ctx,
                            idx_k_proj,
                            self.cur_buf.device_ptr(),
                            self.xq_scratch.device_ptr(),
                            qsa_cur_q8 && is_q8_1_mmvq_dtype(idx_k_proj.dtype),
                            self.idx_k_buf.device_ptr(),
                            n_tok,
                            false,
                        )?;
                        (
                            self.idx_q_buf.device_ptr(),
                            self.idx_k_buf.device_ptr(),
                            0u64,
                            0i32,
                        )
                    };

                // Indexer Q norm+RoPE & raw K F16 cache + block-`pool_ratio` mean pool
                {
                    let mut pq = idx_q_in_ptr;
                    let mut pk = idx_k_in_ptr;
                    let mut pqn = idx_q_norm.device_ptr();
                    let mut pkn = idx_k_norm.device_ptr();
                    let mut pif = self.rope_inv_freqs.device_ptr();
                    let mut pkc = idx_k_cache.device_ptr();
                    let mut ppl = idx_pooled.device_ptr();
                    let mut nh = idx_nh as i32;
                    let mut idm = idx_d as i32;
                    let mut rd = self.cfg.rope_dim as i32;
                    let mut pr = *pool_ratio as i32;
                    let mut eps = self.cfg.rms_eps;
                    let mut sp = start_pos as i32;
                    let mut pp = pos_dev_ptr;
                    let mut pq_out = idx_q_out_ptr;
                    let mut pstride = idx_packed_stride;
                    let mut args: [*mut c_void; 16] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pqn as *mut CUdeviceptr).cast(),
                        (&mut pkn as *mut CUdeviceptr).cast(),
                        (&mut pif as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut ppl as *mut CUdeviceptr).cast(),
                        (&mut nh as *mut i32).cast(),
                        (&mut idm as *mut i32).cast(),
                        (&mut rd as *mut i32).cast(),
                        (&mut pr as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut pp as *mut CUdeviceptr).cast(),
                        (&mut pq_out as *mut CUdeviceptr).cast(),
                        (&mut pstride as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `qwen4exp_qsa_idx_prep_pool_f32`.
                    unsafe {
                        self.ctx.launch(
                            "qwen4exp_qsa_idx_prep_pool_f32",
                            self.qk.qsa_idx_prep_pool,
                            (n_tok as u32, (idx_nh + 1) as u32, 1),
                            (128, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                let scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
                if let Some((fn_prep, prep_name)) = fused_prep {
                    let mut pqg = qg_in_ptr;
                    let mut pk = k_in_ptr;
                    let mut pv = v_in_ptr;
                    let mut pqn = q_norm.device_ptr();
                    let mut pkn = k_norm.device_ptr();
                    let mut pif = self.rope_inv_freqs.device_ptr();
                    let mut pq = self.q_buf.device_ptr();
                    let mut pg = self.z_buf.device_ptr();
                    let mut pkc = k_cache.device_ptr();
                    let mut pvc = v_cache.device_ptr();
                    let mut nh = self.cfg.n_head as i32;
                    let mut nhkv = self.cfg.n_head_kv as i32;
                    let mut hd = self.cfg.head_dim as i32;
                    let mut rd = self.cfg.rope_dim as i32;
                    let mut eps = self.cfg.rms_eps;
                    let mut sp = start_pos as i32;
                    let mut pp = pos_dev_ptr;
                    let mut pstride = qkv_packed_stride;
                    let mut args: [*mut c_void; 18] = [
                        (&mut pqg as *mut CUdeviceptr).cast(),
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pqn as *mut CUdeviceptr).cast(),
                        (&mut pkn as *mut CUdeviceptr).cast(),
                        (&mut pif as *mut CUdeviceptr).cast(),
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pg as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut pvc as *mut CUdeviceptr).cast(),
                        (&mut nh as *mut i32).cast(),
                        (&mut nhkv as *mut i32).cast(),
                        (&mut hd as *mut i32).cast(),
                        (&mut rd as *mut i32).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut pp as *mut CUdeviceptr).cast(),
                        (&mut pstride as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `qwen4exp_qsa_prep_qkv_{f16,q8_0}_f32` (`head_dim <= 256`).
                    unsafe {
                        self.ctx.launch(
                            prep_name,
                            fn_prep,
                            (
                                (self.cfg.n_head + 2 * self.cfg.n_head_kv) as u32,
                                n_tok as u32,
                                1,
                            ),
                            (32, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                } else {
                    // Split interleaved `[q_h, gate_h]` per head
                    {
                        let total = (n_tok * q_dim) as u32;
                        let mut pqg = qg_in_ptr;
                        let mut pq = self.q_buf.device_ptr();
                        let mut pg = self.z_buf.device_ptr();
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
                        k_in_ptr,
                        k_norm.device_ptr(),
                        self.cfg.n_head_kv,
                        self.cfg.head_dim,
                        n_tok,
                        self.cfg.rms_eps,
                    )?;
                    self.kernels.launch_rope_qk(
                        &self.ctx,
                        self.q_buf.device_ptr(),
                        k_in_ptr,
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
                            k_in_ptr,
                            v_in_ptr,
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
                            k_in_ptr,
                            v_in_ptr,
                            k_cache.device_ptr(),
                            v_cache.device_ptr(),
                            kv_dim,
                            start_pos,
                            pos_dev_ptr,
                            n_tok,
                        )?;
                    }
                }

                let top_blocks = self
                    .cfg
                    .indexer_top_k
                    .checked_div(*pool_ratio)
                    .map_or(i32::MAX, |v| v as i32);
                let may_need_select = pos_dev_ptr != 0
                    || ((start_pos + n_tok) / (*pool_ratio).max(1)) > (top_blocks as usize);
                if may_need_select {
                    if let (Some(fn_score), Some(fn_sel)) =
                        (self.qk.qsa_score_blocks, self.qk.qsa_select_from_scores)
                    {
                        {
                            let mut pq = self.idx_q_buf.device_ptr();
                            let mut ppl = idx_pooled.device_ptr();
                            let mut psc = self.qsa_scores_buf.device_ptr();
                            let mut pal = self.qsa_allowed_buf.device_ptr();
                            let mut nh = idx_nh as i32;
                            let mut idm = idx_d as i32;
                            let mut pr = *pool_ratio as i32;
                            let mut tb = top_blocks;
                            let mut mb = self.max_qsa_blocks as i32;
                            let mut sp = start_pos as i32;
                            let mut pp = pos_dev_ptr;
                            let mut args: [*mut c_void; 11] = [
                                (&mut pq as *mut CUdeviceptr).cast(),
                                (&mut ppl as *mut CUdeviceptr).cast(),
                                (&mut psc as *mut CUdeviceptr).cast(),
                                (&mut pal as *mut CUdeviceptr).cast(),
                                (&mut nh as *mut i32).cast(),
                                (&mut idm as *mut i32).cast(),
                                (&mut pr as *mut i32).cast(),
                                (&mut tb as *mut i32).cast(),
                                (&mut mb as *mut i32).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut pp as *mut CUdeviceptr).cast(),
                            ];
                            // SAFETY: Matches `qwen4exp_qsa_score_blocks_f32`.
                            unsafe {
                                self.ctx.launch(
                                    "qwen4exp_qsa_score_blocks_f32",
                                    fn_score,
                                    (32, n_tok as u32, 1),
                                    (128, 1, 1),
                                    0,
                                    &mut args,
                                )?;
                            }
                        }
                        {
                            let mut psc = self.qsa_scores_buf.device_ptr();
                            let mut pal = self.qsa_allowed_buf.device_ptr();
                            let mut pr = *pool_ratio as i32;
                            let mut tb = top_blocks;
                            let mut mb = self.max_qsa_blocks as i32;
                            let mut sp = start_pos as i32;
                            let mut pp = pos_dev_ptr;
                            let mut args: [*mut c_void; 7] = [
                                (&mut psc as *mut CUdeviceptr).cast(),
                                (&mut pal as *mut CUdeviceptr).cast(),
                                (&mut pr as *mut i32).cast(),
                                (&mut tb as *mut i32).cast(),
                                (&mut mb as *mut i32).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut pp as *mut CUdeviceptr).cast(),
                            ];
                            // SAFETY: Matches `qwen4exp_qsa_select_from_scores_f32`.
                            unsafe {
                                self.ctx.launch(
                                    "qwen4exp_qsa_select_from_scores_f32",
                                    fn_sel,
                                    (8, n_tok as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &mut args,
                                )?;
                            }
                        }
                    } else {
                        let mut pq = self.idx_q_buf.device_ptr();
                        let mut ppl = idx_pooled.device_ptr();
                        let mut psc = self.qsa_scores_buf.device_ptr();
                        let mut pal = self.qsa_allowed_buf.device_ptr();
                        let mut nh = idx_nh as i32;
                        let mut idm = idx_d as i32;
                        let mut pr = *pool_ratio as i32;
                        let mut tb = top_blocks;
                        let mut mb = self.max_qsa_blocks as i32;
                        let mut sp = start_pos as i32;
                        let mut pp = pos_dev_ptr;
                        let mut args: [*mut c_void; 11] = [
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut ppl as *mut CUdeviceptr).cast(),
                            (&mut psc as *mut CUdeviceptr).cast(),
                            (&mut pal as *mut CUdeviceptr).cast(),
                            (&mut nh as *mut i32).cast(),
                            (&mut idm as *mut i32).cast(),
                            (&mut pr as *mut i32).cast(),
                            (&mut tb as *mut i32).cast(),
                            (&mut mb as *mut i32).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut pp as *mut CUdeviceptr).cast(),
                        ];
                        // SAFETY: Matches `qwen4exp_qsa_select_blocks_f32`.
                        unsafe {
                            self.ctx.launch(
                                "qwen4exp_qsa_select_blocks_f32",
                                self.qk.qsa_select_blocks,
                                (n_tok as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                }

                let n_splits_kv = 8usize;
                let split_part_bytes = n_tok * self.cfg.n_head * n_splits_kv * 258 * 4;
                let split_fn = if is_q8_kv {
                    if self.cfg.head_dim.is_multiple_of(32) {
                        self.qk
                            .qsa_sparse_attn_q8_0_split
                            .map(|f| (f, "qwen4exp_qsa_sparse_attn_q8_0_split_kv"))
                    } else {
                        None
                    }
                } else {
                    self.qk
                        .qsa_sparse_attn_f16_split
                        .map(|f| (f, "qwen4exp_qsa_sparse_attn_f16_split_kv"))
                };
                if n_tok <= 16
                    && self.cfg.head_dim <= 256
                    && self.ple_key_buf.byte_len() >= split_part_bytes
                    && let (Some((fn_split, split_name)), Some(fn_merge)) =
                        (split_fn, self.qk.qsa_sparse_attn_merge)
                {
                    {
                        let mut pq = self.q_buf.device_ptr();
                        let mut pkc = k_cache.device_ptr();
                        let mut pvc = v_cache.device_ptr();
                        let mut pal = self.qsa_allowed_buf.device_ptr();
                        let mut ppart = self.ple_key_buf.device_ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut nhkv = self.cfg.n_head_kv as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut pr = *pool_ratio as i32;
                        let mut tb = top_blocks;
                        let mut mb = self.max_qsa_blocks as i32;
                        let mut sc = scale;
                        let mut sp = start_pos as i32;
                        let mut pp = pos_dev_ptr;
                        let mut args: [*mut c_void; 14] = [
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pkc as *mut CUdeviceptr).cast(),
                            (&mut pvc as *mut CUdeviceptr).cast(),
                            (&mut pal as *mut CUdeviceptr).cast(),
                            (&mut ppart as *mut CUdeviceptr).cast(),
                            (&mut nh as *mut i32).cast(),
                            (&mut nhkv as *mut i32).cast(),
                            (&mut hd as *mut i32).cast(),
                            (&mut pr as *mut i32).cast(),
                            (&mut tb as *mut i32).cast(),
                            (&mut mb as *mut i32).cast(),
                            (&mut sc as *mut f32).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut pp as *mut CUdeviceptr).cast(),
                        ];
                        // SAFETY: Matches `qwen4exp_qsa_sparse_attn_{f16,q8_0}_split_kv`; `ple_key_buf >= split_part_bytes`.
                        unsafe {
                            self.ctx.launch(
                                split_name,
                                fn_split,
                                (self.cfg.n_head as u32, n_tok as u32, n_splits_kv as u32),
                                (32, 4, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                    {
                        let mut ppart = self.ple_key_buf.device_ptr();
                        let mut po = self.qkv_buf.device_ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut ns = n_splits_kv as i32;
                        let mut args: [*mut c_void; 5] = [
                            (&mut ppart as *mut CUdeviceptr).cast(),
                            (&mut po as *mut CUdeviceptr).cast(),
                            (&mut nh as *mut i32).cast(),
                            (&mut hd as *mut i32).cast(),
                            (&mut ns as *mut i32).cast(),
                        ];
                        // SAFETY: Matches `qwen4exp_qsa_sparse_attn_merge_f32`.
                        unsafe {
                            self.ctx.launch(
                                "qwen4exp_qsa_sparse_attn_merge_f32",
                                fn_merge,
                                (self.cfg.n_head as u32, n_tok as u32, 1),
                                (32, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                } else {
                    let mut pq = self.q_buf.device_ptr();
                    let mut pkc = k_cache.device_ptr();
                    let mut pvc = v_cache.device_ptr();
                    let mut pal = self.qsa_allowed_buf.device_ptr();
                    let mut po = self.qkv_buf.device_ptr();
                    let mut nh = self.cfg.n_head as i32;
                    let mut nhkv = self.cfg.n_head_kv as i32;
                    let mut hd = self.cfg.head_dim as i32;
                    let mut pr = *pool_ratio as i32;
                    let mut tb = top_blocks;
                    let mut mb = self.max_qsa_blocks as i32;
                    let mut sc = scale;
                    let mut sp = start_pos as i32;
                    let mut pp = pos_dev_ptr;
                    let mut args: [*mut c_void; 14] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut pvc as *mut CUdeviceptr).cast(),
                        (&mut pal as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut nh as *mut i32).cast(),
                        (&mut nhkv as *mut i32).cast(),
                        (&mut hd as *mut i32).cast(),
                        (&mut pr as *mut i32).cast(),
                        (&mut tb as *mut i32).cast(),
                        (&mut mb as *mut i32).cast(),
                        (&mut sc as *mut f32).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut pp as *mut CUdeviceptr).cast(),
                    ];
                    let (func, kname) = if is_q8_kv {
                        (
                            self.qk.qsa_sparse_attn_q8_0,
                            "qwen4exp_qsa_sparse_attn_q8_0_kv",
                        )
                    } else {
                        (
                            self.qk.qsa_sparse_attn_f16,
                            "qwen4exp_qsa_sparse_attn_f16_kv",
                        )
                    };
                    // SAFETY: Matches `qwen4exp_qsa_sparse_attn_{f16,q8_0}_kv`.
                    unsafe {
                        self.ctx.launch(
                            kname,
                            func,
                            (self.cfg.n_head as u32, n_tok as u32, 1),
                            (32, 4, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                let wo_uses_q8 = q_dim.is_multiple_of(32)
                    && if n_tok <= crate::kernels::MMVQ_MAX_TOK {
                        is_q8_1_mmvq_dtype(wo.dtype)
                    } else {
                        mmq_ready && crate::kernels::is_mmq_dtype(wo.dtype, q_dim)
                    };
                let qsa_out_q8_ready = if wo_uses_q8 {
                    self.kernels.launch_sigmoid_gate_mul_quantize_q8_1(
                        &self.ctx,
                        self.qkv_buf.device_ptr(),
                        self.z_buf.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        q_dim,
                        n_tok,
                    )?
                } else {
                    false
                };
                if !qsa_out_q8_ready {
                    self.kernels.launch_sigmoid_gate_mul(
                        &self.ctx,
                        self.qkv_buf.device_ptr(),
                        self.z_buf.device_ptr(),
                        n_tok * q_dim,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    wo,
                    self.qkv_buf.device_ptr(),
                    self.xq_scratch.device_ptr(),
                    qsa_out_q8_ready,
                    self.sub_out_buf.device_ptr(),
                    n_tok,
                    false,
                )?;
            }
        }

        let attn_inj_ptr = self.hc_inject_buf.device_ptr();
        let ffn_norm_fused = self.launch_hc_combine_and_next_norm_at(
            res_hc_ptr,
            self.sub_out_buf.device_ptr(),
            attn_inj_ptr,
            &l.hc_ffn,
            n_tok,
        )?;
        if !ffn_norm_fused {
            self.launch_hc_combine_at(
                res_hc_ptr,
                self.sub_out_buf.device_ptr(),
                attn_inj_ptr,
                n_tok,
            )?;
        }

        // 2. MoE FFN + gated shared expert
        self.launch_hc_mix_at(
            res_hc_ptr,
            &l.hc_ffn,
            self.cur_buf.device_ptr(),
            Some(self.hc_inject_buf.device_ptr()),
            n_tok,
            ffn_norm_fused,
        )?;
        l.moe.encode(
            &self.ctx,
            &self.kernels,
            &self.moe_scratch,
            self.xq_scratch.device_ptr(),
            self.hb_buf.device_ptr(),
            self.hb2_buf.device_ptr(),
            self.cur_buf.device_ptr(),
            self.sub_out_buf.device_ptr(),
            d,
            n_tok,
        )?;
        let ffn_inj_ptr = self.hc_inject_buf.device_ptr();
        if let Some(next_hc) = next_hc_norm
            && self.launch_hc_combine_and_next_norm_at(
                res_hc_ptr,
                self.sub_out_buf.device_ptr(),
                ffn_inj_ptr,
                next_hc,
                n_tok,
            )?
        {
            return Ok(true);
        }
        self.launch_hc_combine_at(
            res_hc_ptr,
            self.sub_out_buf.device_ptr(),
            ffn_inj_ptr,
            n_tok,
        )?;
        Ok(false)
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
        self.encode_chunk_impl(
            n_tok,
            start_pos,
            pos_dev_ptr,
            preloaded_embed,
            compute_last_logits,
            compute_argmax,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_chunk_impl(
        &self,
        n_tok: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        preloaded_embed: bool,
        compute_last_logits: bool,
        compute_argmax: bool,
        save_spec_state: bool,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * d;

        if !preloaded_embed {
            self.kernels.launch_embed(
                &self.ctx,
                &self.token_embd,
                self.token_ids_buf.device_ptr(),
                self.cur_buf.device_ptr(),
                n_tok,
                1.0,
            )?;
        }

        // Initialize 4-stream `res_hc [n_tok, hc, d]`
        {
            let total = (n_tok * hc_dim) as u32;
            let mut px = self.cur_buf.device_ptr();
            let mut pr = self.res_hc_buf.device_ptr();
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pr as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_init_hc_f32`.
            unsafe {
                self.ctx.launch(
                    "qwen4exp_init_hc_f32",
                    self.qk.init_hc,
                    (total.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }

        let ple_xq_ready = n_tok <= crate::kernels::MMVQ_MAX_TOK
            && d.is_multiple_of(32)
            && self.layers.iter().any(|l| {
                l.ple.as_ref().is_some_and(|p| {
                    is_q8_1_mmvq_dtype(p.key.dtype) || is_q8_1_mmvq_dtype(p.value.dtype)
                })
            });
        if ple_xq_ready {
            self.kernels.launch_quantize_q8_1(
                &self.ctx,
                self.ple_emb_buf.device_ptr(),
                self.ple_xq_buf.device_ptr(),
                d,
                n_tok,
            )?;
        }

        let mut ple_ordinal = 0usize;
        let mut next_normed = false;
        let n_layers = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            let next_hc = if i + 1 < n_layers {
                let nl = &self.layers[i + 1];
                if nl.ple.is_none() {
                    Some(&nl.hc_attn)
                } else {
                    None
                }
            } else if save_spec_state || compute_last_logits {
                Some(&self.hc_head)
            } else {
                None
            };
            next_normed = self.encode_one_qwen4_layer(
                l,
                self.res_hc_buf.device_ptr(),
                n_tok,
                start_pos,
                pos_dev_ptr,
                save_spec_state,
                ple_xq_ready,
                &mut ple_ordinal,
                next_normed,
                next_hc,
            )?;
        }

        if let Some(ref mtp) = self.mtp {
            self.kernels.launch_copy_2d_rows(
                &self.ctx,
                mtp.trunk_hc_hist.device_ptr(),
                self.res_hc_buf.device_ptr(),
                n_tok * hc_dim,
                n_tok * hc_dim,
                n_tok * hc_dim,
                1,
            )?;
        }

        // Output head HC Mix + `output.weight`
        if save_spec_state {
            self.launch_hc_mix(
                &self.hc_head,
                self.cur_buf.device_ptr(),
                None,
                n_tok,
                next_normed,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                self.cur_buf.device_ptr(),
                self.xq_scratch.device_ptr(),
                false,
                self.logits_dev.device_ptr(),
                n_tok,
                false,
            )?;
            self.kernels.launch_argmax_rows(
                &self.ctx,
                self.logits_dev.device_ptr(),
                self.argmax_dev.device_ptr(),
                self.cfg.vocab_size,
                n_tok,
            )?;
        } else if compute_last_logits {
            self.launch_hc_mix(
                &self.hc_head,
                self.cur_buf.device_ptr(),
                None,
                n_tok,
                next_normed,
            )?;
            let last_x = self.cur_buf.device_ptr() + ((n_tok - 1) * d * 4) as u64;
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                last_x,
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
        if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
            self.kernels.launch_moe_hybrid_mark_step_done(
                &self.ctx,
                hyb.mailbox.device_ptr(),
                hyb.d_step_seq.device_ptr(),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_chunk(
        &self,
        mtp: &CudaQwen4Mtp,
        seeds_ptr: CUdeviceptr,
        tokens_ptr: CUdeviceptr,
        n_tok: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        argmax_out_ptr: CUdeviceptr,
    ) -> Result<(), CudaError> {
        if n_tok == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * d;

        // 1. Token embedding + `mtp.pre_fc_norm_embedding` + `mtp.fc_embedding` -> `mtp_e2_buf [n_tok, d]`
        self.kernels.launch_embed(
            &self.ctx,
            &self.token_embd,
            tokens_ptr,
            self.cur_buf.device_ptr(),
            n_tok,
            1.0,
        )?;
        self.kernels.launch_rms_norm(
            &self.ctx,
            self.cur_buf.device_ptr(),
            mtp.norm_emb.device_ptr(),
            self.sub_out_buf.device_ptr(),
            d,
            n_tok,
            self.cfg.rms_eps,
        )?;
        self.kernels.launch_linear(
            &self.ctx,
            &mtp.fc_emb,
            self.sub_out_buf.device_ptr(),
            self.xq_scratch.device_ptr(),
            false,
            mtp.mtp_e2_buf.device_ptr(),
            n_tok,
            false,
        )?;

        // 2. Hidden state norm (`hnorm`): upstream `#33626` uses per-stream grouped RMSNorm over `d`
        //    (`qwen4exp.cpp:429`), whereas Strata `qwen4exp-mtp` uses full `hc_dim` RMSNorm.
        if mtp.norm_hid_grouped {
            let mut ps = seeds_ptr;
            let mut pw = mtp.norm_hid.device_ptr();
            let mut po = mtp.mtp_hn_buf.device_ptr();
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut eps = self.cfg.rms_eps;
            let mut args: [*mut c_void; 6] = [
                (&mut ps as *mut CUdeviceptr).cast(),
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_hc_rms_norm_f32` (`grid = (hc, n_tok, 1)`, `block = (256, 1, 1)`).
            unsafe {
                self.ctx.launch(
                    "qwen4exp_hc_rms_norm_f32",
                    self.qk.hc_rms_norm,
                    (hc as u32, n_tok as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        } else {
            self.kernels.launch_rms_norm(
                &self.ctx,
                seeds_ptr,
                mtp.norm_hid.device_ptr(),
                mtp.mtp_hn_buf.device_ptr(),
                hc_dim,
                n_tok,
                self.cfg.rms_eps,
            )?;
        }
        self.kernels.launch_linear(
            &self.ctx,
            &mtp.fc_hid,
            mtp.mtp_hn_buf.device_ptr(),
            self.xq_scratch.device_ptr(),
            false,
            mtp.res_hc_buf.device_ptr(),
            n_tok * hc,
            false,
        )?;

        // 3. Broadcast-add `mtp_e2_buf [n_tok, d]` across all 4 streams of `mtp.res_hc_buf [n_tok, hc, d]`
        {
            let mut pr = mtp.res_hc_buf.device_ptr();
            let mut pe = mtp.mtp_e2_buf.device_ptr();
            let mut cd = d as i32;
            let mut chd = hc_dim as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pr as *mut CUdeviceptr).cast(),
                (&mut pe as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut chd as *mut i32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_mtp_add_streams_f32`.
            unsafe {
                self.ctx.launch(
                    "qwen4exp_mtp_add_streams_f32",
                    self.qk.mtp_add_streams,
                    ((hc_dim as u32).div_ceil(256), n_tok as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }

        // 4. Single MTP QSA + 512-expert MoE + shared-expert layer
        let mut dummy_ple = 0usize;
        self.encode_one_qwen4_layer(
            &mtp.layer,
            mtp.res_hc_buf.device_ptr(),
            n_tok,
            start_pos,
            pos_dev_ptr,
            false,
            false,
            &mut dummy_ple,
            false,
            None,
        )?;

        // 5. Optional draft head (`mtp.hyper_connection_mixer` + trunk `output.weight` + `argmax`)
        if argmax_out_ptr != 0 {
            let last_hc_ptr = mtp.res_hc_buf.device_ptr() + ((n_tok - 1) * hc_dim * 4) as u64;
            self.kernels.launch_copy_2d_rows(
                &self.ctx,
                mtp.last_mtp_hc.device_ptr(),
                last_hc_ptr,
                hc_dim,
                hc_dim,
                hc_dim,
                1,
            )?;
            self.launch_hc_mix_at(
                last_hc_ptr,
                &mtp.mix_hc,
                self.cur_buf.device_ptr(),
                None,
                1,
                false,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                self.cur_buf.device_ptr(),
                self.xq_scratch.device_ptr(),
                false,
                self.logits_dev.device_ptr(),
                1,
                false,
            )?;
            self.kernels.launch_argmax(
                &self.ctx,
                self.logits_dev.device_ptr(),
                argmax_out_ptr,
                self.cfg.vocab_size,
            )?;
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
        let hc_dim = self.cfg.hc_count * self.cfg.n_embd;
        if pos > 0 {
            if let Some(ref mtp) = self.mtp
                && mtp.n_fix == MAX_SPEC_WINDOW
            {
                let flush_n = mtp.n_fix;
                self.pinned_ids.write_u32_at(0, &mtp.fix_tokens[..flush_n]);
                self.token_ids_buf
                    .copy_from_pinned_async(0, &self.pinned_ids, 0, flush_n * 4)?;
                self.encode_mtp_chunk(
                    mtp,
                    mtp.fix_seeds.device_ptr(),
                    self.token_ids_buf.device_ptr(),
                    flush_n,
                    (pos - 1).saturating_sub(flush_n),
                    0,
                    0,
                )?;
            }
            if let Some(ref mut m) = self.mtp {
                if m.n_fix == MAX_SPEC_WINDOW {
                    m.n_fix = 0;
                }
                let idx = m.n_fix;
                m.fix_tokens[idx] = token_id;
                let dst = m.fix_seeds.device_ptr() + (idx * hc_dim * 4) as u64;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    dst,
                    m.hlast_hc.device_ptr(),
                    hc_dim,
                    hc_dim,
                    hc_dim,
                    1,
                )?;
                m.n_fix = idx + 1;
            }
        } else if let Some(ref mut m) = self.mtp {
            m.n_fix = 0;
        }

        self.pinned_ids.write_u32_at(0, &[token_id]);
        self.pinned_pos.write_u32_at(0, &[pos as u32]);
        self.token_ids_buf
            .copy_from_pinned_async(0, &self.pinned_ids, 0, 4)?;
        self.pos_buf
            .copy_from_pinned_async(0, &self.pinned_pos, 0, 4)?;
        let preloaded_embed = self.stage_token_embd_to_gpu(&[token_id])?;
        self.stage_ple_to_gpu(&[token_id], pos)?;
        if self.disk_offloaded_moe_layers > 0 {
            let pos_ptr = self.pos_buf.device_ptr();
            if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
                hyb.arm_non_graph();
            }
            let res = self.encode_chunk(
                1,
                0,
                pos_ptr,
                preloaded_embed,
                compute_logits,
                compute_argmax,
            );
            if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
                hyb.disarm();
            }
            res?;
        } else {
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
                    self.encode_chunk(
                        1,
                        0,
                        pos_ptr,
                        preloaded_embed,
                        compute_logits,
                        compute_argmax,
                    )
                })?;
                self.decode_graphs[slot] = Some(g);
            }
            let hybrid_step = if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
                Some(hyb.arm_graph_step()?)
            } else {
                None
            };
            self.decode_graphs[slot]
                .as_ref()
                .expect("captured qwen4exp decode graph")
                .launch()?;
            if let (Some(expected_step), Some(hyb)) =
                (hybrid_step, &self.moe_scratch.hybrid_cpu_miss)
            {
                hyb.drain_until_step_done(expected_step, &self.ctx)?;
            }
        }

        if let Some(ref m) = self.mtp {
            self.kernels.launch_copy_2d_rows(
                &self.ctx,
                m.hlast_hc.device_ptr(),
                m.trunk_hc_hist.device_ptr(),
                hc_dim,
                hc_dim,
                hc_dim,
                1,
            )?;
        }
        Ok(())
    }

    /// Evaluates `[x_tok, drafts...]` (`w = 1 + drafts.len()`) at `pos`, writes the `1 + accepted`
    /// committed greedy predictions into `out_committed`, and rolls back `ple_conv_hist`,
    /// `seq_tokens`, and all `GdnSigmoid` states to `pos + committed` without re-running matmuls.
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
        self.ensure_spec_buffers()?;
        let start_pos = pos;
        let mut win_buf = [0u32; MAX_SPEC_WINDOW + 1];
        win_buf[0] = x_tok;
        win_buf[1..w].copy_from_slice(&drafts[..d_len]);
        let win_toks = &win_buf[..w];
        let mut picks = [0u32; MAX_SPEC_WINDOW + 1];

        // Snapshot recurrent PLE state; GDN conv/SSM states are snapshotted inline by `launch_gdn_multi_step`.
        self.ple_conv_snap
            .copy_from_device(&self.ple_conv_hist, self.ple_conv_hist.byte_len())?;

        self.pinned_ids.write_u32_at(0, win_toks);
        self.pinned_pos.write_u32_at(0, &[start_pos as u32]);
        self.token_ids_buf
            .copy_from_pinned_async(0, &self.pinned_ids, 0, w * 4)?;
        self.pos_buf
            .copy_from_pinned_async(0, &self.pinned_pos, 0, 4)?;
        let preloaded_embed = self.stage_token_embd_to_gpu(win_toks)?;
        self.stage_ple_to_gpu(win_toks, start_pos)?;
        if self.disk_offloaded_moe_layers > 0 {
            let pos_ptr = self.pos_buf.device_ptr();
            if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
                hyb.arm_non_graph();
            }
            let res = self.encode_chunk_impl(w, 0, pos_ptr, preloaded_embed, false, false, true);
            if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
                hyb.disarm();
            }
            res?;
        } else {
            let g_slot = d_len - 1;
            if self.verify_graphs[g_slot].is_none() {
                let pos_ptr = self.pos_buf.device_ptr();
                let ctx = self.ctx.clone();
                let g = CudaGraphExec::capture(&ctx, || {
                    self.encode_chunk_impl(w, 0, pos_ptr, preloaded_embed, false, false, true)
                })?;
                self.verify_graphs[g_slot] = Some(g);
            }
            let hybrid_step = if let Some(ref hyb) = self.moe_scratch.hybrid_cpu_miss {
                Some(hyb.arm_graph_step()?)
            } else {
                None
            };
            self.verify_graphs[g_slot]
                .as_ref()
                .expect("captured qwen4exp verify graph")
                .launch()?;
            if let (Some(expected_step), Some(hyb)) =
                (hybrid_step, &self.moe_scratch.hybrid_cpu_miss)
            {
                hyb.drain_until_step_done(expected_step, &self.ctx)?;
            }
        }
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

        // Record true trunk 4-stream hidden states for neural MTP (`trunk_hc_hist[0..committed]`).
        let hc_dim = self.cfg.hc_count * self.cfg.n_embd;
        if let Some(ref mut mtp) = self.mtp {
            let n_fix = committed.saturating_sub(1);
            mtp.n_fix = n_fix;
            mtp.fix_tokens[..n_fix].copy_from_slice(&picks[..n_fix]);
            if n_fix > 0 {
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    mtp.fix_seeds.device_ptr(),
                    mtp.trunk_hc_hist.device_ptr(),
                    n_fix * hc_dim,
                    n_fix * hc_dim,
                    n_fix * hc_dim,
                    1,
                )?;
            }
            let last_src = mtp.trunk_hc_hist.device_ptr() + ((committed - 1) * hc_dim * 4) as u64;
            self.kernels.launch_copy_2d_rows(
                &self.ctx,
                mtp.hlast_hc.device_ptr(),
                last_src,
                hc_dim,
                hc_dim,
                hc_dim,
                1,
            )?;
        }

        if committed < w {
            // Clear rejected `seq_tokens` slots so future PLE N-gram hashes see clean history.
            for p in (start_pos + committed)..(start_pos + w) {
                if p < self.seq_tokens.len() {
                    self.seq_tokens[p] = self.cfg.ple_eos_token_id;
                }
            }
            // `ADR-047` (`B-P1-2`): Replay exact `committed` PLE + GDN steps via a single captured
            // `rollback_graphs[committed - 1]` (eliminating 30+ eager launches & blocking sync!).
            let rb_slot = committed - 1;
            if self.rollback_graphs[rb_slot].is_none() {
                let ctx = self.ctx.clone();
                let hk = self.cfg.ssm_n_group;
                let hv = self.cfg.ssm_dt_rank;
                let s_dim = self.cfg.ssm_state_size;
                let dv_dim = self.cfg.ssm_head_v_dim();
                let conv_dim = self.cfg.conv_dim();
                let g = CudaGraphExec::capture(&ctx, || {
                    self.ple_conv_hist
                        .copy_from_device(&self.ple_conv_snap, self.ple_conv_hist.byte_len())?;
                    let mut ple_ord = 0usize;
                    for l in &self.layers {
                        if let Some(ref ple) = l.ple {
                            let src_off = ple_ord * (MAX_SPEC_WINDOW + 1) * hc_dim * 4;
                            let mut pr = self.res_hc_buf.device_ptr();
                            let mut pg = self.ple_gated_buf.device_ptr();
                            let mut pn = self.spec_ple_normed.device_ptr() + src_off as u64;
                            let mut pcw = ple.conv1d.device_ptr();
                            let mut ph = self.ple_conv_hist.device_ptr();
                            let mut chd = hc_dim as i32;
                            let mut ck = self.cfg.ple_conv_kernel as i32;
                            let mut cs = self.cfg.ple_ngram_size as i32;
                            let mut nt = committed as i32;
                            let mut args: [*mut c_void; 9] = [
                                (&mut pr as *mut CUdeviceptr).cast(),
                                (&mut pg as *mut CUdeviceptr).cast(),
                                (&mut pn as *mut CUdeviceptr).cast(),
                                (&mut pcw as *mut CUdeviceptr).cast(),
                                (&mut ph as *mut CUdeviceptr).cast(),
                                (&mut chd as *mut i32).cast(),
                                (&mut ck as *mut i32).cast(),
                                (&mut cs as *mut i32).cast(),
                                (&mut nt as *mut i32).cast(),
                            ];
                            // SAFETY: Replays `committed` steps of `ple_conv_hist` into scratch `res_hc_buf`.
                            unsafe {
                                self.ctx.launch(
                                    "qwen4exp_ple_dilated_conv_add_f32",
                                    self.qk.ple_dilated_conv,
                                    ((hc_dim as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &mut args,
                                )?;
                            }
                            ple_ord += 1;
                        }
                    }
                    for l in &self.layers {
                        if let CudaQwen4Attn::GdnSigmoid {
                            conv1d,
                            ssm_a,
                            ssm_dt_bias,
                            ssm_norm,
                            conv_hist,
                            ssm_state,
                            spec: Some(sp_bufs),
                            ..
                        } = &l.attn
                        {
                            self.kernels.launch_gdn_multi_step(
                                &self.ctx,
                                sp_bufs.spec_qkv.device_ptr(),
                                0,
                                sp_bufs.spec_alpha.device_ptr(),
                                sp_bufs.spec_beta.device_ptr(),
                                sp_bufs.conv_snap.device_ptr(),
                                conv_hist.device_ptr(),
                                0,
                                conv1d.device_ptr(),
                                ssm_a.device_ptr(),
                                ssm_dt_bias.device_ptr(),
                                ssm_norm.device_ptr(),
                                sp_bufs.ssm_snap.device_ptr(),
                                ssm_state.device_ptr(),
                                0,
                                self.q_buf.device_ptr(),
                                self.k_buf.device_ptr(),
                                self.hb_buf.device_ptr(),
                                self.gdn_g_buf.device_ptr(),
                                self.gdn_b_buf.device_ptr(),
                                0, // state-only replay!
                                conv_dim,
                                self.cfg.ssm_conv_kernel,
                                hk,
                                hv,
                                s_dim,
                                dv_dim,
                                self.cfg.rms_eps,
                                1,
                                committed,
                            )?;
                        }
                    }
                    Ok(())
                })?;
                self.rollback_graphs[rb_slot] = Some(g);
            }
            self.rollback_graphs[rb_slot]
                .as_ref()
                .expect("captured qwen4exp rollback graph")
                .launch()?;
        }

        Ok((committed, accepted))
    }

    /// Runs `1..=draft_max` neural MTP draft steps (`qwen4exp-mtp`) followed by batched 48-layer
    /// `Qwen4Exp` target verification (`1 + draft_max` tokens) in greedy mode.
    pub fn spec_step_mtp_greedy(
        &mut self,
        x_tok: u32,
        pos: usize,
        draft_max: usize,
        out_committed: &mut Vec<u32>,
    ) -> Result<(usize, usize), CudaError> {
        let dmax = draft_max.min(MAX_SPEC_WINDOW);
        if dmax == 0 || self.mtp.is_none() || pos == 0 || pos + 1 + dmax > self.max_ctx {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((0, 0));
        }

        let hc_dim = self.cfg.hc_count * self.cfg.n_embd;
        let mut drafts = [0u32; MAX_SPEC_WINDOW];
        let mut mtp = self.mtp.take().expect("mtp checked");
        let draft_res: Result<(), CudaError> = (|| {
            let n_fix = mtp.n_fix;
            let batch_n = n_fix + 1;
            let mut mtp_toks = [0u32; MAX_SPEC_WINDOW + 1];
            mtp_toks[..n_fix].copy_from_slice(&mtp.fix_tokens[..n_fix]);
            mtp_toks[n_fix] = x_tok;
            self.pinned_ids.write_u32_at(0, &mtp_toks[..batch_n]);
            self.token_ids_buf
                .copy_from_pinned_async(0, &self.pinned_ids, 0, batch_n * 4)?;

            let mtp_start = (pos - 1).saturating_sub(n_fix);
            let mut mtp_positions = [0u32; MAX_SPEC_WINDOW + 1];
            mtp_positions[0] = mtp_start as u32;
            for (k, slot) in mtp_positions.iter_mut().enumerate().take(dmax).skip(1) {
                *slot = (pos - 1 + k) as u32;
            }
            mtp.pinned_mtp_pos.write_u32_at(0, &mtp_positions[..dmax]);
            mtp.mtp_pos_buf
                .copy_from_pinned_async(0, &mtp.pinned_mtp_pos, 0, dmax * 4)?;

            // `ADR-047` (`B-P1-2`): Execute entire `n_fix` repair + `dmax` chained MTP draft steps
            // in a single captured CUDA Graph (`1` launch vs `~140` eager `cuLaunchKernel` calls!).
            if mtp.draft_graphs[n_fix][dmax - 1].is_none() {
                let ctx = self.ctx.clone();
                let g = CudaGraphExec::capture(&ctx, || {
                    if n_fix > 0 {
                        self.kernels.launch_copy_2d_rows(
                            &self.ctx,
                            mtp.mtp_seeds.device_ptr(),
                            mtp.fix_seeds.device_ptr(),
                            n_fix * hc_dim,
                            n_fix * hc_dim,
                            n_fix * hc_dim,
                            1,
                        )?;
                    }
                    self.kernels.launch_copy_2d_rows(
                        &self.ctx,
                        mtp.mtp_seeds.device_ptr() + (n_fix * hc_dim * 4) as u64,
                        mtp.hlast_hc.device_ptr(),
                        hc_dim,
                        hc_dim,
                        hc_dim,
                        1,
                    )?;
                    self.encode_mtp_chunk(
                        &mtp,
                        mtp.mtp_seeds.device_ptr(),
                        self.token_ids_buf.device_ptr(),
                        batch_n,
                        0,
                        mtp.mtp_pos_buf.device_ptr(),
                        mtp.mtp_draft_ids.device_ptr(),
                    )?;
                    for k in 1..dmax {
                        let prev_tok_ptr = mtp.mtp_draft_ids.device_ptr() + ((k - 1) * 4) as u64;
                        let next_tok_ptr = mtp.mtp_draft_ids.device_ptr() + (k * 4) as u64;
                        let pos_k_ptr = mtp.mtp_pos_buf.device_ptr() + (k * 4) as u64;
                        self.encode_mtp_chunk(
                            &mtp,
                            mtp.last_mtp_hc.device_ptr(),
                            prev_tok_ptr,
                            1,
                            0,
                            pos_k_ptr,
                            next_tok_ptr,
                        )?;
                    }
                    Ok(())
                })?;
                mtp.draft_graphs[n_fix][dmax - 1] = Some(g);
            }
            mtp.draft_graphs[n_fix][dmax - 1]
                .as_ref()
                .expect("captured qwen4exp mtp draft graph")
                .launch()?;

            // SAFETY: `[u32]` is POD; `dmax <= MAX_SPEC_WINDOW`.
            let draft_bytes = unsafe {
                core::slice::from_raw_parts_mut(drafts.as_mut_ptr().cast::<u8>(), dmax * 4)
            };
            mtp.mtp_draft_ids.copy_to_bytes(draft_bytes)?;
            mtp.n_fix = 0;
            Ok(())
        })();
        self.mtp = Some(mtp);
        draft_res?;

        let (_committed, accepted) =
            self.verify_window_greedy(x_tok, &drafts[..dmax], pos, out_committed)?;
        Ok((dmax, accepted))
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
        if start_pos + token_ids.len() > self.max_ctx {
            return Err(CudaError::InvalidDimensions(format!(
                "batch end {} exceeds max_ctx {}",
                start_pos + token_ids.len(),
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
        let hc_dim = self.cfg.hc_count * self.cfg.n_embd;
        let mut off = 0usize;
        while off < token_ids.len() {
            let chunk = &token_ids[off..(off + MAX_CUDA_BATCH).min(token_ids.len())];
            let is_last = off + chunk.len() == token_ids.len();
            self.pinned_ids.write_u32_at(0, chunk);
            self.token_ids_buf
                .copy_from_pinned_async(0, &self.pinned_ids, 0, chunk.len() * 4)?;
            let preloaded_embed = self.stage_token_embd_to_gpu(chunk)?;
            self.stage_ple_to_gpu(chunk, start_pos + off)?;
            self.encode_chunk(
                chunk.len(),
                start_pos + off,
                0,
                preloaded_embed,
                compute_last_logits && is_last,
                false,
            )?;

            if let Some(ref mtp) = self.mtp {
                // Warm MTP QSA KV cache with `(H_{p}, tok_{p + 1})` pairs across prefill chunks!
                if start_pos + off > 0 {
                    // Pair `(hlast_hc = H_{start_pos + off - 1}, chunk[0])` at MTP pos `start_pos + off - 1`.
                    if mtp.n_fix > 0 {
                        let nf = mtp.n_fix;
                        self.pinned_ids.write_u32_at(0, &mtp.fix_tokens[..nf]);
                        self.token_ids_buf.copy_from_pinned_async(
                            0,
                            &self.pinned_ids,
                            0,
                            nf * 4,
                        )?;
                        self.encode_mtp_chunk(
                            mtp,
                            mtp.fix_seeds.device_ptr(),
                            self.token_ids_buf.device_ptr(),
                            nf,
                            (start_pos + off - 1).saturating_sub(nf),
                            0,
                            0,
                        )?;
                    }
                    self.pinned_ids.write_u32_at(0, &chunk[..1]);
                    self.token_ids_buf
                        .copy_from_pinned_async(0, &self.pinned_ids, 0, 4)?;
                    self.encode_mtp_chunk(
                        mtp,
                        mtp.hlast_hc.device_ptr(),
                        self.token_ids_buf.device_ptr(),
                        1,
                        start_pos + off - 1,
                        0,
                        0,
                    )?;
                }
                if chunk.len() >= 2 {
                    self.pinned_ids.write_u32_at(0, &chunk[1..]);
                    self.token_ids_buf.copy_from_pinned_async(
                        0,
                        &self.pinned_ids,
                        0,
                        (chunk.len() - 1) * 4,
                    )?;
                    self.encode_mtp_chunk(
                        mtp,
                        mtp.trunk_hc_hist.device_ptr(),
                        self.token_ids_buf.device_ptr(),
                        chunk.len() - 1,
                        start_pos + off,
                        0,
                        0,
                    )?;
                }
                let last_src =
                    mtp.trunk_hc_hist.device_ptr() + ((chunk.len() - 1) * hc_dim * 4) as u64;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    mtp.hlast_hc.device_ptr(),
                    last_src,
                    hc_dim,
                    hc_dim,
                    hc_dim,
                    1,
                )?;
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.n_fix = 0;
            }
            off += chunk.len();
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
                "invalid embed len {} or pos {pos}",
                embed.len()
            )));
        }
        self.cur_buf.copy_from_f32(embed)?;
        self.stage_ple_to_gpu(&[self.cfg.ple_image_token_id], pos)?;
        self.encode_chunk(1, pos, 0, true, compute_logits, false)?;
        if compute_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    /// Evaluates a contiguous batch of `n_tokens` pre-projected embeddings (e.g. visual tokens
    /// from `VisionModel::encode`) in `MAX_CUDA_BATCH` waves while keeping PLE and optional MTP
    /// QSA KV caches synchronized (`ADR-051`).
    pub fn forward_embed_batch(
        &mut self,
        embeds: &[f32],
        n_tokens: usize,
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if n_tokens == 0 {
            return Ok(&self.logits_host);
        }
        let d = self.cfg.n_embd;
        let expected_len = n_tokens.checked_mul(d).ok_or_else(|| {
            CudaError::InvalidDimensions("embed batch length overflow".to_string())
        })?;
        if embeds.len() != expected_len {
            return Err(CudaError::InvalidDimensions(format!(
                "invalid embed batch len {} (expected {expected_len} for {n_tokens}x{d})",
                embeds.len()
            )));
        }
        let end_pos = start_pos.checked_add(n_tokens).ok_or_else(|| {
            CudaError::InvalidDimensions("embed batch position overflow".to_string())
        })?;
        if end_pos > self.max_ctx {
            return Err(CudaError::InvalidDimensions(format!(
                "embed batch end {end_pos} exceeds max_ctx {}",
                self.max_ctx
            )));
        }
        let img_ids = [self.cfg.ple_image_token_id; MAX_CUDA_BATCH];
        let hc_dim = self.cfg.hc_count * self.cfg.n_embd;
        let mut off = 0usize;
        while off < n_tokens {
            let chunk_n = (n_tokens - off).min(MAX_CUDA_BATCH);
            let is_last = off + chunk_n == n_tokens;
            let chunk_ids = &img_ids[..chunk_n];
            self.cur_buf
                .copy_from_f32(&embeds[off * d..(off + chunk_n) * d])?;
            self.stage_ple_to_gpu(chunk_ids, start_pos + off)?;
            self.encode_chunk(
                chunk_n,
                start_pos + off,
                0,
                true,
                compute_last_logits && is_last,
                false,
            )?;

            if let Some(ref mtp) = self.mtp {
                // Keep MTP QSA KV cache synchronized across visual token spans.
                if start_pos + off > 0 {
                    if mtp.n_fix > 0 {
                        let nf = mtp.n_fix;
                        self.pinned_ids.write_u32_at(0, &mtp.fix_tokens[..nf]);
                        self.token_ids_buf.copy_from_pinned_async(
                            0,
                            &self.pinned_ids,
                            0,
                            nf * 4,
                        )?;
                        self.encode_mtp_chunk(
                            mtp,
                            mtp.fix_seeds.device_ptr(),
                            self.token_ids_buf.device_ptr(),
                            nf,
                            (start_pos + off - 1).saturating_sub(nf),
                            0,
                            0,
                        )?;
                    }
                    self.pinned_ids.write_u32_at(0, &chunk_ids[..1]);
                    self.token_ids_buf
                        .copy_from_pinned_async(0, &self.pinned_ids, 0, 4)?;
                    self.encode_mtp_chunk(
                        mtp,
                        mtp.hlast_hc.device_ptr(),
                        self.token_ids_buf.device_ptr(),
                        1,
                        start_pos + off - 1,
                        0,
                        0,
                    )?;
                }
                if chunk_n >= 2 {
                    self.pinned_ids.write_u32_at(0, &chunk_ids[1..]);
                    self.token_ids_buf.copy_from_pinned_async(
                        0,
                        &self.pinned_ids,
                        0,
                        (chunk_n - 1) * 4,
                    )?;
                    self.encode_mtp_chunk(
                        mtp,
                        mtp.trunk_hc_hist.device_ptr(),
                        self.token_ids_buf.device_ptr(),
                        chunk_n - 1,
                        start_pos + off,
                        0,
                        0,
                    )?;
                }
                let last_src = mtp.trunk_hc_hist.device_ptr() + ((chunk_n - 1) * hc_dim * 4) as u64;
                self.kernels.launch_copy_2d_rows(
                    &self.ctx,
                    mtp.hlast_hc.device_ptr(),
                    last_src,
                    hc_dim,
                    hc_dim,
                    hc_dim,
                    1,
                )?;
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.n_fix = 0;
            }
            off += chunk_n;
        }
        if compute_last_logits {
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
        ev0.record()?;
        for _ in 0..runs {
            self.run_decode_step(1, pos, true, true)?;
        }
        ev1.record()?;
        ev1.synchronize()?;
        let total_ms = ev1.elapsed_ms(&ev0)? as f64 / runs as f64;
        let tps = 1000.0 / total_ms.max(1e-9);
        let eff_bw = (self.active_decode_bytes as f64 / 1e9) / (total_ms / 1e3).max(1e-12);
        let peak_bw = self.ctx.info().peak_mem_bw_gbps.max(1.0);
        Ok(CudaProfileReport {
            device_name: self.ctx.info().name.clone(),
            arch: self.cfg.arch.clone(),
            total_ms_per_tok: total_ms,
            tok_per_sec: tps,
            model_weight_bytes: self.active_decode_bytes,
            effective_bw_gbps: eff_bw,
            peak_bw_gbps: peak_bw,
            bw_utilization_pct: 100.0 * eff_bw / peak_bw,
            stages: vec![CudaStageStat {
                name: "full_qwen4exp_decode_step_gpu",
                ms_per_tok: total_ms,
                pct: 100.0,
            }],
        })
    }
}
