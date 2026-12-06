//! Typed kernel table & launch wrappers for `cuda_ops.ptx`.

use std::ffi::c_void;
use std::sync::Arc;

use tm_core::DType;

use crate::CudaError;
use crate::driver::{CUdeviceptr, CUfunction, CudaBuffer, CudaContext};

/// Maximum tokens handled by the register-cached MMVQ decode/small-batch path;
/// batches above `MMVQ_MAX_TOK` dispatch to MMQ (`m16n8k32.s8`/`dp4a`) or `wmma` Tensor Core GEMM!
pub const MMVQ_MAX_TOK: usize = 16;

/// Size of one `BlockQ8_1` (`half2 ds` + `int8_t qs[32]`) in bytes.
pub const BLOCK_Q8_1_BYTES: usize = 36;

/// Returns `true` when `(dt, cols)` is supported by native INT8 Tensor Core / `dp4a` MMQ GEMM.
#[inline]
pub fn is_mmq_dtype(dt: DType, cols: usize) -> bool {
    match dt {
        DType::Q4_0 | DType::Q4_1 | DType::Q8_0 => cols.is_multiple_of(32),
        DType::Q4K | DType::Q5K => cols.is_multiple_of(256),
        _ => false,
    }
}

/// Maps `tm_core::DType` to the integer tag expected by `cuda_ops.cu`.
pub fn dtype_cuda_tag(dt: DType) -> Result<i32, CudaError> {
    match dt {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::Q4_0 => Ok(2),
        DType::Q4_1 => Ok(3),
        DType::Q5_0 => Ok(6),
        DType::Q5_1 => Ok(7),
        DType::Q8_0 => Ok(8),
        DType::Q3K => Ok(11),
        DType::Q4K => Ok(12),
        DType::Q5K => Ok(13),
        DType::Q6K => Ok(14),
        DType::Iq4Nl => Ok(20),
        DType::Iq4Xs => Ok(23),
        DType::BF16 => Ok(30),
        DType::NvFp4 => Ok(40),
        DType::Q2_0 => Ok(42),
        other => Err(CudaError::UnsupportedDType(other)),
    }
}

/// Returns `true` when `dt` uses the `Q8_1` (`__dp4a`) MMVQ path in `launch_linear`.
#[inline]
pub fn is_q8_1_mmvq_dtype(dt: DType) -> bool {
    matches!(
        dt,
        DType::Q2_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::Q3K
            | DType::Q4K
            | DType::Q5K
            | DType::Q6K
            | DType::Iq4Nl
            | DType::Iq4Xs
    )
}

/// Device weight matrix handle carrying its own `DType` (`AGENTS.md` Rule #5).
#[derive(Clone)]
pub struct CudaMat {
    pub buf: Arc<CudaBuffer>,
    pub offset: usize,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

impl CudaMat {
    #[inline]
    pub fn ptr(&self) -> CUdeviceptr {
        self.buf.device_ptr_at(self.offset)
    }
}

/// Resolved `CUfunction` handles for every kernel in `cuda_ops.ptx`.
pub struct CudaKernels {
    pub quantize_q8_1_f32: CUfunction,
    pub swiglu_quantize_q8_1_f32: CUfunction,
    pub swiglu_fused_quantize_q8_1_f32: CUfunction,
    pub mmvq_q2_0_q8_1: CUfunction,
    pub mmvq_q4_0_q8_1: CUfunction,
    pub mmvq_q4_1_q8_1: Option<CUfunction>,
    pub mmvq_q5_0_q8_1: CUfunction,
    pub mmvq_q5_1_q8_1: Option<CUfunction>,
    pub mmvq_q8_0_q8_1: CUfunction,
    pub mmvq_q8_0_coop4w_q8_1: Option<CUfunction>,
    pub mmvq_q3_k_q8_1: CUfunction,
    pub mmvq_q4_k_q8_1: CUfunction,
    pub mmvq_q5_k_q8_1: CUfunction,
    pub mmvq_q6_k_q8_1: CUfunction,
    pub mmvq_iq4_nl_q8_1: CUfunction,
    pub mmvq_iq4_xs_q8_1: CUfunction,
    pub mmvq_float_f32: CUfunction,
    pub wmma_gemm_mixed_f32: CUfunction,
    pub wmma_gemm_mixed_64x64_f32: CUfunction,
    pub mmq_q8_1_gemm_bn16_f32: Option<CUfunction>,
    pub mmq_q8_1_gemm_bn64_f32: Option<CUfunction>,
    pub mmq_q8_1_gemm_bm32_bn16_k4_f32: Option<CUfunction>,
    pub embed_tokens_f32: CUfunction,
    pub rms_norm_rows_f32: CUfunction,
    pub qk_rms_norm_inplace_f32: CUfunction,
    pub add_bias_rows_f32: CUfunction,
    pub add_scaled_inplace_f32: CUfunction,
    pub scale_inplace_f32: CUfunction,
    pub copy_2d_rows_f32: CUfunction,
    pub swiglu_f32: CUfunction,
    pub swiglu_fused_f32: CUfunction,
    pub sigmoid_gate_mul_f32: CUfunction,
    pub sigmoid_gate_mul_quantize_q8_1_f32: Option<CUfunction>,
    pub scale_rows_by_sigmoid_scalar_f32: CUfunction,
    pub split_qwen35_q_gate_f32: CUfunction,
    pub apply_rope_qk_f32: CUfunction,
    pub write_kv_cache_f16: CUfunction,
    pub write_kv_cache_q8_0: CUfunction,
    pub flash_attn_gqa_f16_kv: CUfunction,
    pub flash_attn_gqa_q8_0_kv: CUfunction,
    pub gdn_conv1d_silu_split_step_f32: CUfunction,
    pub gdn_l2_norm_qk_f32: CUfunction,
    pub gdn_gates_f32: CUfunction,
    pub gdn_recurrence_step_f32: CUfunction,
    pub gdn_rms_norm_gated_f32: CUfunction,
    pub gdn_conv1d_silu_split_batch_f32: CUfunction,
    pub gdn_l2_gates_batch_f32: CUfunction,
    pub gdn_recurrence_batch_f32: CUfunction,
    pub gdn_rms_norm_gated_rows_f32: CUfunction,
    pub moe_router_topk_f32: CUfunction,
    pub moe_router_topk_quant_q8_1_f32: Option<CUfunction>,
    pub moe_indexed_gemv_q8_1: CUfunction,
    pub moe_indexed_gemv_q8_1_staged: Option<CUfunction>,
    pub moe_indexed_dual_gu_act_f32: CUfunction,
    pub moe_indexed_dual_gu_act_staged_f32: Option<CUfunction>,
    pub moe_indexed_dual_gu_act_nr2_q8_0_f32: Option<CUfunction>,
    pub moe_stage_decode_misses: Option<CUfunction>,
    pub moe_select_gpu_hybrid_slots: Option<CUfunction>,
    pub moe_hybrid_dispatch_decode: Option<CUfunction>,
    pub moe_hybrid_collect_slots_f32: Option<CUfunction>,
    pub moe_hybrid_mark_step_done: Option<CUfunction>,
    pub moe_cache_tick_promote: CUfunction,
    pub moe_cache_tick_decide: Option<CUfunction>,
    pub moe_cache_exec_swap: Option<CUfunction>,
    pub moe_build_expert_buckets_u32: CUfunction,
    pub moe_build_expert_buckets_tiled_u32: Option<CUfunction>,
    pub moe_build_active_miss_list: Option<CUfunction>,
    pub moe_stage_miss_wave: Option<CUfunction>,
    pub wmma_moe_grouped_f32: CUfunction,
    pub wmma_moe_grouped_filtered_f32: Option<CUfunction>,
    pub mmq_moe_grouped_q8_0_q8_1_f32: Option<CUfunction>,
    pub mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32: Option<CUfunction>,
    pub mmq_moe_grouped_kquant_q8_1_f32: Option<CUfunction>,
    pub moe_reduce_slots_f32: CUfunction,
    pub moe_reduce_slots_shexp_add_f32: Option<CUfunction>,
    pub shexp_dual_q8_0_swiglu_step_f32: Option<CUfunction>,
    pub moe_indexed_gemv_f32: CUfunction,
    pub mtp_rms_norm_cat2_f32: CUfunction,
    pub elemwise_mul_add_f32: CUfunction,
    pub dfly_bias_sigmoid_slot_f32: CUfunction,
    pub argmax_f32: CUfunction,
    pub row_ldexp_scale_f32: CUfunction,
    pub wmma_gemm_bwd_transposed_f32: CUfunction,
    pub gemm_bwd_transposed_f32: CUfunction,
    pub gemm_fwd_reg64x64_f32: CUfunction,
    pub gemm_bwd_transposed_reg32x64_f32: CUfunction,
}

#[allow(clippy::too_many_arguments)]
impl CudaKernels {
    pub fn load(ctx: &CudaContext) -> Result<Self, CudaError> {
        Ok(Self {
            quantize_q8_1_f32: ctx.get_function("quantize_q8_1_f32")?,
            swiglu_quantize_q8_1_f32: ctx.get_function("swiglu_quantize_q8_1_f32")?,
            swiglu_fused_quantize_q8_1_f32: ctx.get_function("swiglu_fused_quantize_q8_1_f32")?,
            mmvq_q2_0_q8_1: ctx.get_function("mmvq_q2_0_q8_1")?,
            mmvq_q4_0_q8_1: ctx.get_function("mmvq_q4_0_q8_1")?,
            mmvq_q4_1_q8_1: ctx.get_function("mmvq_q4_1_q8_1").ok(),
            mmvq_q5_0_q8_1: ctx.get_function("mmvq_q5_0_q8_1")?,
            mmvq_q5_1_q8_1: ctx.get_function("mmvq_q5_1_q8_1").ok(),
            mmvq_q8_0_q8_1: ctx.get_function("mmvq_q8_0_q8_1")?,
            mmvq_q8_0_coop4w_q8_1: ctx.get_function("mmvq_q8_0_coop4w_q8_1").ok(),
            mmvq_q3_k_q8_1: ctx.get_function("mmvq_q3_k_q8_1")?,
            mmvq_q4_k_q8_1: ctx.get_function("mmvq_q4_k_q8_1")?,
            mmvq_q5_k_q8_1: ctx.get_function("mmvq_q5_k_q8_1")?,
            mmvq_q6_k_q8_1: ctx.get_function("mmvq_q6_k_q8_1")?,
            mmvq_iq4_nl_q8_1: ctx.get_function("mmvq_iq4_nl_q8_1")?,
            mmvq_iq4_xs_q8_1: ctx.get_function("mmvq_iq4_xs_q8_1")?,
            mmvq_float_f32: ctx.get_function("mmvq_float_f32")?,
            wmma_gemm_mixed_f32: ctx.get_function("wmma_gemm_mixed_f32")?,
            wmma_gemm_mixed_64x64_f32: ctx.get_function("wmma_gemm_mixed_64x64_f32")?,
            mmq_q8_1_gemm_bn16_f32: ctx.get_function("mmq_q8_1_gemm_bn16_f32").ok(),
            mmq_q8_1_gemm_bn64_f32: ctx.get_function("mmq_q8_1_gemm_bn64_f32").ok(),
            mmq_q8_1_gemm_bm32_bn16_k4_f32: ctx.get_function("mmq_q8_1_gemm_bm32_bn16_k4_f32").ok(),
            embed_tokens_f32: ctx.get_function("embed_tokens_f32")?,
            rms_norm_rows_f32: ctx.get_function("rms_norm_rows_f32")?,
            qk_rms_norm_inplace_f32: ctx.get_function("qk_rms_norm_inplace_f32")?,
            add_bias_rows_f32: ctx.get_function("add_bias_rows_f32")?,
            add_scaled_inplace_f32: ctx.get_function("add_scaled_inplace_f32")?,
            scale_inplace_f32: ctx.get_function("scale_inplace_f32")?,
            copy_2d_rows_f32: ctx.get_function("copy_2d_rows_f32")?,
            swiglu_f32: ctx.get_function("swiglu_f32")?,
            swiglu_fused_f32: ctx.get_function("swiglu_fused_f32")?,
            sigmoid_gate_mul_f32: ctx.get_function("sigmoid_gate_mul_f32")?,
            sigmoid_gate_mul_quantize_q8_1_f32: ctx
                .get_function("sigmoid_gate_mul_quantize_q8_1_f32")
                .ok(),
            scale_rows_by_sigmoid_scalar_f32: ctx
                .get_function("scale_rows_by_sigmoid_scalar_f32")?,
            split_qwen35_q_gate_f32: ctx.get_function("split_qwen35_q_gate_f32")?,
            apply_rope_qk_f32: ctx.get_function("apply_rope_qk_f32")?,
            write_kv_cache_f16: ctx.get_function("write_kv_cache_f16")?,
            write_kv_cache_q8_0: ctx.get_function("write_kv_cache_q8_0")?,
            flash_attn_gqa_f16_kv: ctx.get_function("flash_attn_gqa_f16_kv")?,
            flash_attn_gqa_q8_0_kv: ctx.get_function("flash_attn_gqa_q8_0_kv")?,
            gdn_conv1d_silu_split_step_f32: ctx.get_function("gdn_conv1d_silu_split_step_f32")?,
            gdn_l2_norm_qk_f32: ctx.get_function("gdn_l2_norm_qk_f32")?,
            gdn_gates_f32: ctx.get_function("gdn_gates_f32")?,
            gdn_recurrence_step_f32: ctx.get_function("gdn_recurrence_step_f32")?,
            gdn_rms_norm_gated_f32: ctx.get_function("gdn_rms_norm_gated_f32")?,
            gdn_conv1d_silu_split_batch_f32: ctx.get_function("gdn_conv1d_silu_split_batch_f32")?,
            gdn_l2_gates_batch_f32: ctx.get_function("gdn_l2_gates_batch_f32")?,
            gdn_recurrence_batch_f32: ctx.get_function("gdn_recurrence_batch_f32")?,
            gdn_rms_norm_gated_rows_f32: ctx.get_function("gdn_rms_norm_gated_rows_f32")?,
            moe_router_topk_f32: ctx.get_function("moe_router_topk_f32")?,
            moe_router_topk_quant_q8_1_f32: ctx.get_function("moe_router_topk_quant_q8_1_f32").ok(),
            moe_indexed_gemv_q8_1: ctx.get_function("moe_indexed_gemv_q8_1")?,
            moe_indexed_gemv_q8_1_staged: ctx.get_function("moe_indexed_gemv_q8_1_staged").ok(),
            moe_indexed_dual_gu_act_f32: ctx.get_function("moe_indexed_dual_gu_act_f32")?,
            moe_indexed_dual_gu_act_staged_f32: ctx
                .get_function("moe_indexed_dual_gu_act_staged_f32")
                .ok(),
            moe_indexed_dual_gu_act_nr2_q8_0_f32: ctx
                .get_function("moe_indexed_dual_gu_act_nr2_q8_0_f32")
                .ok(),
            moe_stage_decode_misses: ctx.get_function("moe_stage_decode_misses").ok(),
            moe_select_gpu_hybrid_slots: ctx.get_function("moe_select_gpu_hybrid_slots").ok(),
            moe_hybrid_dispatch_decode: ctx.get_function("moe_hybrid_dispatch_decode").ok(),
            moe_hybrid_collect_slots_f32: ctx.get_function("moe_hybrid_collect_slots_f32").ok(),
            moe_hybrid_mark_step_done: ctx.get_function("moe_hybrid_mark_step_done").ok(),
            moe_cache_tick_promote: ctx.get_function("moe_cache_tick_promote")?,
            moe_cache_tick_decide: ctx.get_function("moe_cache_tick_decide").ok(),
            moe_cache_exec_swap: ctx.get_function("moe_cache_exec_swap").ok(),
            moe_build_expert_buckets_u32: ctx.get_function("moe_build_expert_buckets_u32")?,
            moe_build_expert_buckets_tiled_u32: ctx
                .get_function("moe_build_expert_buckets_tiled_u32")
                .ok(),
            moe_build_active_miss_list: ctx.get_function("moe_build_active_miss_list").ok(),
            moe_stage_miss_wave: ctx.get_function("moe_stage_miss_wave").ok(),
            wmma_moe_grouped_f32: ctx.get_function("wmma_moe_grouped_f32")?,
            wmma_moe_grouped_filtered_f32: ctx.get_function("wmma_moe_grouped_filtered_f32").ok(),
            mmq_moe_grouped_q8_0_q8_1_f32: ctx.get_function("mmq_moe_grouped_q8_0_q8_1_f32").ok(),
            mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32: ctx
                .get_function("mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32")
                .ok(),
            mmq_moe_grouped_kquant_q8_1_f32: ctx
                .get_function("mmq_moe_grouped_kquant_q8_1_f32")
                .ok(),
            moe_reduce_slots_f32: ctx.get_function("moe_reduce_slots_f32")?,
            moe_reduce_slots_shexp_add_f32: ctx.get_function("moe_reduce_slots_shexp_add_f32").ok(),
            shexp_dual_q8_0_swiglu_step_f32: ctx
                .get_function("shexp_dual_q8_0_swiglu_step_f32")
                .ok(),
            moe_indexed_gemv_f32: ctx.get_function("moe_indexed_gemv_f32")?,
            mtp_rms_norm_cat2_f32: ctx.get_function("mtp_rms_norm_cat2_f32")?,
            elemwise_mul_add_f32: ctx.get_function("elemwise_mul_add_f32")?,
            dfly_bias_sigmoid_slot_f32: ctx.get_function("dfly_bias_sigmoid_slot_f32")?,
            argmax_f32: ctx.get_function("argmax_f32")?,
            row_ldexp_scale_f32: ctx.get_function("row_ldexp_scale_f32")?,
            wmma_gemm_bwd_transposed_f32: ctx.get_function("wmma_gemm_bwd_transposed_f32")?,
            gemm_bwd_transposed_f32: ctx.get_function("gemm_bwd_transposed_f32")?,
            gemm_fwd_reg64x64_f32: ctx.get_function("gemm_fwd_reg64x64_f32")?,
            gemm_bwd_transposed_reg32x64_f32: ctx
                .get_function("gemm_bwd_transposed_reg32x64_f32")?,
        })
    }

    /// Quantizes `x` (`[n_tok, cols]` f32) into `xq_buf` (`[n_tok, cols / 32]` `BlockQ8_1`).
    pub fn launch_quantize_q8_1(
        &self,
        ctx: &CudaContext,
        x_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        cols: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let mut p_x = x_ptr;
        let mut p_xq = xq_ptr;
        let mut c_cols = cols as i32;
        let mut c_ntok = n_tok as i32;
        let n_blocks = (cols / 32) as u32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_xq as *mut CUdeviceptr).cast(),
            (&mut c_cols as *mut i32).cast(),
            (&mut c_ntok as *mut i32).cast(),
        ];
        // SAFETY: Argument types match `quantize_q8_1_f32(const float*, BlockQ8_1*, int, int)`.
        unsafe {
            ctx.launch(
                "quantize_q8_1_f32",
                self.quantize_q8_1_f32,
                (n_blocks.div_ceil(4), n_tok as u32, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    /// Fuses `silu(gate) * up` with `Q8_1` activation quantization in a single pass.
    pub fn launch_swiglu_quantize_q8_1(
        &self,
        ctx: &CudaContext,
        gate_ptr: CUdeviceptr,
        up_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        cols: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let mut p_g = gate_ptr;
        let mut p_u = up_ptr;
        let mut p_xq = xq_ptr;
        let mut c_cols = cols as i32;
        let mut c_ntok = n_tok as i32;
        let n_blocks = (cols / 32) as u32;
        let mut args: [*mut c_void; 5] = [
            (&mut p_g as *mut CUdeviceptr).cast(),
            (&mut p_u as *mut CUdeviceptr).cast(),
            (&mut p_xq as *mut CUdeviceptr).cast(),
            (&mut c_cols as *mut i32).cast(),
            (&mut c_ntok as *mut i32).cast(),
        ];
        // SAFETY: Matches `swiglu_quantize_q8_1_f32`.
        unsafe {
            ctx.launch(
                "swiglu_quantize_q8_1_f32",
                self.swiglu_quantize_q8_1_f32,
                (n_blocks.div_ceil(4), n_tok as u32, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    /// Fuses `[gate, up]` (`[n_rows, 2 * n_ff]`) SwiGLU + `Q8_1` quantization (`[n_rows, n_ff / 32]`).
    pub fn launch_swiglu_fused_quantize_q8_1(
        &self,
        ctx: &CudaContext,
        gate_up_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        n_ff: usize,
        n_rows: usize,
    ) -> Result<(), CudaError> {
        let mut p_gu = gate_up_ptr;
        let mut p_xq = xq_ptr;
        let mut c_nff = n_ff as i32;
        let mut c_rows = n_rows as i32;
        let n_blocks = (n_ff / 32) as u32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_gu as *mut CUdeviceptr).cast(),
            (&mut p_xq as *mut CUdeviceptr).cast(),
            (&mut c_nff as *mut i32).cast(),
            (&mut c_rows as *mut i32).cast(),
        ];
        // SAFETY: Matches `swiglu_fused_quantize_q8_1_f32`.
        unsafe {
            ctx.launch(
                "swiglu_fused_quantize_q8_1_f32",
                self.swiglu_fused_quantize_q8_1_f32,
                (n_blocks.div_ceil(4), n_rows as u32, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    /// Dispatches `out[n_tok, w.rows] = x[n_tok, w.cols] @ w^T`:
    /// - For `n_tok <= MMVQ_MAX_TOK`: uses `__dp4a` MMVQ (`xq_ptr` pre-quantized when `xq_already_quantized` is true);
    /// - For `n_tok > MMVQ_MAX_TOK` and `cc >= 7.0`: uses `wmma` `16×16×16` FP16 Tensor Core GEMM!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_linear(
        &self,
        ctx: &CudaContext,
        w: &CudaMat,
        x_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        xq_already_quantized: bool,
        out_ptr: CUdeviceptr,
        n_tok: usize,
        force_mmvq: bool,
    ) -> Result<(), CudaError> {
        if n_tok == 0 || w.rows == 0 {
            return Ok(());
        }
        // ADR-042: Small-row float fastpath (e.g. GDN `w_alpha` / `w_beta` `[48, 5120]` F32):
        // Uses 2D-chunked 4-warp cooperative 128-bit `mmvq_float_f32` (`grid = (rows, ceil(n_tok/16), 1)`)
        // to saturate all SMs instead of under-occupied 64-row WMMA CTAs (`8` CTAs on `pp512`!).
        let wmma_ctas = w.rows.div_ceil(64) * n_tok.div_ceil(if n_tok >= 64 { 64 } else { 32 });
        let small_row_float_2d = !force_mmvq
            && (w.rows <= 64 || (w.rows <= 512 && wmma_ctas < (ctx.info().sm_count as usize) * 2))
            && w.cols >= 1024
            && matches!(w.dtype, DType::F32 | DType::F16 | DType::BF16)
            && w.cols.is_multiple_of(8)
            && ((w.ptr() as usize) | (x_ptr as usize) | w.row_bytes) & 15 == 0;
        if small_row_float_2d {
            let mut p_w = w.ptr();
            let mut p_x = x_ptr;
            let mut p_out = out_ptr;
            let mut tag = dtype_cuda_tag(w.dtype)?;
            let mut rows = w.rows as i32;
            let mut cols = w.cols as i32;
            let mut rb = w.row_bytes;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_out as *mut CUdeviceptr).cast(),
                (&mut tag as *mut i32).cast(),
                (&mut rows as *mut i32).cast(),
                (&mut cols as *mut i32).cast(),
                (&mut rb as *mut usize).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            let grid_y = (n_tok as u32).div_ceil(MMVQ_MAX_TOK as u32);
            // SAFETY: Matches 2D-chunked `mmvq_float_f32` (`blockIdx.y * 16`, 4-warp cooperative).
            return unsafe {
                ctx.launch(
                    "mmvq_float_f32",
                    self.mmvq_float_f32,
                    (w.rows as u32, grid_y, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
            };
        }

        // ADR-042: For `n_tok = 1..16` (covering Pure `w=1`, MTP `w=2..4`, UBTree `k=6` `w=7`,
        // `k=8` `w=9`, up to `k=15` `w=16`), 1-warp/row `MMVQ` streams weights ONCE at ~210 GB/s
        // (`2.1x` faster than `bn16` at `w=9`!). Switch to `bn16` (`17..32`) and `bn64` (`> 32`)
        // only when `n_tok > MMVQ_MAX_TOK` (avoiding 2x weight streaming).
        let use_mmq = !force_mmvq
            && is_mmq_dtype(w.dtype, w.cols)
            && n_tok > MMVQ_MAX_TOK
            && self.mmq_q8_1_gemm_bn16_f32.is_some()
            && self.mmq_q8_1_gemm_bn64_f32.is_some();

        if use_mmq {
            if !xq_already_quantized {
                self.launch_quantize_q8_1(ctx, x_ptr, xq_ptr, w.cols, n_tok)?;
            }
            let mut p_w = w.ptr();
            let mut p_xq = xq_ptr;
            let mut p_out = out_ptr;
            let mut tag = dtype_cuda_tag(w.dtype)?;
            let mut rows = w.rows as i32;
            let mut cols = w.cols as i32;
            let mut rb = w.row_bytes;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_xq as *mut CUdeviceptr).cast(),
                (&mut p_out as *mut CUdeviceptr).cast(),
                (&mut tag as *mut i32).cast(),
                (&mut rows as *mut i32).cast(),
                (&mut cols as *mut i32).cast(),
                (&mut rb as *mut usize).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            let bn64_ctas = n_tok.div_ceil(64) * w.rows.div_ceil(128);
            let prefer_bm32_k4 = self.mmq_q8_1_gemm_bm32_bn16_k4_f32.is_some()
                && w.cols >= 512
                && (w.rows <= 512 || (n_tok > 32 && bn64_ctas * 2 < ctx.info().sm_count as usize));
            if prefer_bm32_k4 {
                let func = self.mmq_q8_1_gemm_bm32_bn16_k4_f32.expect("checked Some");
                // SAFETY: Matches `mmq_q8_1_gemm_bm32_bn16_k4_f32` (`BM=32, BN=16`, 4-warp K-split).
                return unsafe {
                    ctx.launch(
                        "mmq_q8_1_gemm_bm32_bn16_k4_f32",
                        func,
                        ((n_tok as u32).div_ceil(16), (w.rows as u32).div_ceil(32), 1),
                        (32, 4, 1),
                        0,
                        &mut args,
                    )
                };
            }
            if n_tok <= 32 {
                let func = self.mmq_q8_1_gemm_bn16_f32.expect("checked Some");
                // SAFETY: Matches `mmq_q8_1_gemm_bn16_f32` (`BM=64, BN=16, BK=128`).
                return unsafe {
                    ctx.launch(
                        "mmq_q8_1_gemm_bn16_f32",
                        func,
                        ((n_tok as u32).div_ceil(16), (w.rows as u32).div_ceil(64), 1),
                        (32, 4, 1),
                        0,
                        &mut args,
                    )
                };
            }
            let func = self.mmq_q8_1_gemm_bn64_f32.expect("checked Some");
            // SAFETY: Matches `mmq_q8_1_gemm_bn64_f32` (`BM=128, BN=64, BK=64`, L2-ordered grid).
            return unsafe {
                ctx.launch(
                    "mmq_q8_1_gemm_bn64_f32",
                    func,
                    (
                        (n_tok as u32).div_ceil(64),
                        (w.rows as u32).div_ceil(128),
                        1,
                    ),
                    (32, 8, 1),
                    0,
                    &mut args,
                )
            };
        }

        let use_wmma = !force_mmvq
            && n_tok > MMVQ_MAX_TOK
            && ctx.info().has_fp16_wmma()
            && w.cols.is_multiple_of(32);

        if use_wmma {
            let mut p_w = w.ptr();
            let mut p_x = x_ptr;
            let mut p_out = out_ptr;
            let mut tag = dtype_cuda_tag(w.dtype)?;
            let mut rows = w.rows as i32;
            let mut cols = w.cols as i32;
            let mut rb = w.row_bytes;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_out as *mut CUdeviceptr).cast(),
                (&mut tag as *mut i32).cast(),
                (&mut rows as *mut i32).cast(),
                (&mut cols as *mut i32).cast(),
                (&mut rb as *mut usize).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            if !ctx.info().has_hardware_wmma() {
                // SAFETY: Matches `gemm_fwd_reg64x64_f32` (native FP32 FMA for TU116/TU117).
                return unsafe {
                    ctx.launch(
                        "gemm_fwd_reg64x64_f32",
                        self.gemm_fwd_reg64x64_f32,
                        ((w.rows as u32).div_ceil(64), (n_tok as u32).div_ceil(64), 1),
                        (32, 4, 1),
                        0,
                        &mut args,
                    )
                };
            }
            if n_tok >= 64 {
                // SAFETY: Matches `wmma_gemm_mixed_64x64_f32`.
                return unsafe {
                    ctx.launch(
                        "wmma_gemm_mixed_64x64_f32",
                        self.wmma_gemm_mixed_64x64_f32,
                        ((w.rows as u32).div_ceil(64), (n_tok as u32).div_ceil(64), 1),
                        (32, 4, 1),
                        0,
                        &mut args,
                    )
                };
            }
            // SAFETY: Matches `wmma_gemm_mixed_f32`.
            return unsafe {
                ctx.launch(
                    "wmma_gemm_mixed_f32",
                    self.wmma_gemm_mixed_f32,
                    ((w.rows as u32).div_ceil(64), (n_tok as u32).div_ceil(32), 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
            };
        }

        // Chunk `n_tok` in windows of `MMVQ_MAX_TOK` (8)
        let mut off = 0usize;
        let mut q_ready = xq_already_quantized;
        while off < n_tok {
            let b = (n_tok - off).min(MMVQ_MAX_TOK);
            let x_sub = x_ptr + (off * w.cols * 4) as u64;
            let out_sub = out_ptr + (off * w.rows * 4) as u64;

            match w.dtype {
                DType::Q2_0
                | DType::Q4_0
                | DType::Q5_0
                | DType::Q8_0
                | DType::Q3K
                | DType::Q4K
                | DType::Q5K
                | DType::Q6K
                | DType::Iq4Nl
                | DType::Iq4Xs => {
                    let xq_sub = if q_ready && off == 0 && n_tok <= MMVQ_MAX_TOK {
                        xq_ptr
                    } else {
                        self.launch_quantize_q8_1(ctx, x_sub, xq_ptr, w.cols, b)?;
                        q_ready = false;
                        xq_ptr
                    };
                    let coop_rows_ok = w.rows <= 16384 || w.cols >= 8192;
                    let (func, kname, coop_4w): (CUfunction, &'static str, bool) = match w.dtype {
                        DType::Q2_0 => (self.mmvq_q2_0_q8_1, "mmvq_q2_0_q8_1", false),
                        DType::Q4_0 => (
                            self.mmvq_q4_0_q8_1,
                            "mmvq_q4_0_q8_1",
                            b == 1 && w.cols >= 2048 && coop_rows_ok,
                        ),
                        DType::Q5_0 => (self.mmvq_q5_0_q8_1, "mmvq_q5_0_q8_1", false),
                        DType::Q8_0 => {
                            if b == 1 && w.cols >= 1024 && coop_rows_ok {
                                (self.mmvq_q8_0_q8_1, "mmvq_q8_0_q8_1", true)
                            } else if (2..=4).contains(&b)
                                && w.cols >= 1024
                                && coop_rows_ok
                                && let Some(fn_coop) = self.mmvq_q8_0_coop4w_q8_1
                            {
                                (fn_coop, "mmvq_q8_0_coop4w_q8_1", true)
                            } else {
                                (self.mmvq_q8_0_q8_1, "mmvq_q8_0_q8_1", false)
                            }
                        }
                        DType::Q3K => (self.mmvq_q3_k_q8_1, "mmvq_q3_k_q8_1", false),
                        DType::Q4K => (
                            self.mmvq_q4_k_q8_1,
                            "mmvq_q4_k_q8_1",
                            b == 1 && w.cols >= 1024 && coop_rows_ok,
                        ),
                        DType::Q5K => (
                            self.mmvq_q5_k_q8_1,
                            "mmvq_q5_k_q8_1",
                            b == 1 && w.cols >= 1024 && coop_rows_ok,
                        ),
                        DType::Q6K => (
                            self.mmvq_q6_k_q8_1,
                            "mmvq_q6_k_q8_1",
                            b == 1 && w.cols >= 2048 && coop_rows_ok,
                        ),
                        DType::Iq4Nl => (self.mmvq_iq4_nl_q8_1, "mmvq_iq4_nl_q8_1", false),
                        DType::Iq4Xs => (
                            self.mmvq_iq4_xs_q8_1,
                            "mmvq_iq4_xs_q8_1",
                            b == 1 && w.cols >= 1024 && coop_rows_ok,
                        ),
                        _ => unreachable!(),
                    };
                    let grid_x = if coop_4w {
                        w.rows as u32
                    } else {
                        (w.rows as u32).div_ceil(4)
                    };
                    let mut p_w = w.ptr();
                    let mut p_xq = xq_sub;
                    let mut p_out = out_sub;
                    let mut rows = w.rows as i32;
                    let mut cols = w.cols as i32;
                    let mut nt = b as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_w as *mut CUdeviceptr).cast(),
                        (&mut p_xq as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut nt as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `mmvq_*_q8_1` signature.
                    unsafe {
                        ctx.launch(kname, func, (grid_x, 1, 1), (32, 4, 1), 0, &mut args)?;
                    }
                }
                DType::Q4_1 if self.mmvq_q4_1_q8_1.is_some() => {
                    let func = self.mmvq_q4_1_q8_1.expect("checked Some");
                    let xq_sub = if q_ready && off == 0 && n_tok <= MMVQ_MAX_TOK {
                        xq_ptr
                    } else {
                        self.launch_quantize_q8_1(ctx, x_sub, xq_ptr, w.cols, b)?;
                        q_ready = false;
                        xq_ptr
                    };
                    let coop_4w = b == 1 && w.cols >= 2048 && (w.rows <= 16384 || w.cols >= 8192);
                    let grid_x = if coop_4w {
                        w.rows as u32
                    } else {
                        (w.rows as u32).div_ceil(4)
                    };
                    let mut p_w = w.ptr();
                    let mut p_xq = xq_sub;
                    let mut p_out = out_sub;
                    let mut rows = w.rows as i32;
                    let mut cols = w.cols as i32;
                    let mut nt = b as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_w as *mut CUdeviceptr).cast(),
                        (&mut p_xq as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut nt as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `mmvq_q4_1_q8_1` signature.
                    unsafe {
                        ctx.launch(
                            "mmvq_q4_1_q8_1",
                            func,
                            (grid_x, 1, 1),
                            (32, 4, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                DType::Q5_1 if self.mmvq_q5_1_q8_1.is_some() => {
                    let func = self.mmvq_q5_1_q8_1.expect("checked Some");
                    let xq_sub = if q_ready && off == 0 && n_tok <= MMVQ_MAX_TOK {
                        xq_ptr
                    } else {
                        self.launch_quantize_q8_1(ctx, x_sub, xq_ptr, w.cols, b)?;
                        q_ready = false;
                        xq_ptr
                    };
                    let coop_4w = b == 1 && w.cols >= 1024 && (w.rows <= 16384 || w.cols >= 8192);
                    let grid_x = if coop_4w {
                        w.rows as u32
                    } else {
                        (w.rows as u32).div_ceil(4)
                    };
                    let mut p_w = w.ptr();
                    let mut p_xq = xq_sub;
                    let mut p_out = out_sub;
                    let mut rows = w.rows as i32;
                    let mut cols = w.cols as i32;
                    let mut nt = b as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_w as *mut CUdeviceptr).cast(),
                        (&mut p_xq as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut nt as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `mmvq_q5_1_q8_1` signature.
                    unsafe {
                        ctx.launch(
                            "mmvq_q5_1_q8_1",
                            func,
                            (grid_x, 1, 1),
                            (32, 4, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                DType::F16
                | DType::BF16
                | DType::F32
                | DType::Q4_1
                | DType::Q5_1
                | DType::NvFp4 => {
                    let coop_4w = w.cols >= 1024
                        && matches!(w.dtype, DType::BF16 | DType::F16 | DType::F32)
                        && w.cols.is_multiple_of(8)
                        && ((w.ptr() as usize) | (x_sub as usize) | w.row_bytes) & 15 == 0;
                    let grid_x = if coop_4w {
                        w.rows as u32
                    } else {
                        (w.rows as u32).div_ceil(4)
                    };
                    let mut p_w = w.ptr();
                    let mut p_x = x_sub;
                    let mut p_out = out_sub;
                    let mut tag = dtype_cuda_tag(w.dtype)?;
                    let mut rows = w.rows as i32;
                    let mut cols = w.cols as i32;
                    let mut rb = w.row_bytes;
                    let mut nt = b as i32;
                    let mut args: [*mut c_void; 8] = [
                        (&mut p_w as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut tag as *mut i32).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut rb as *mut usize).cast(),
                        (&mut nt as *mut i32).cast(),
                    ];
                    // SAFETY: Matches `mmvq_float_f32` signature.
                    unsafe {
                        ctx.launch(
                            "mmvq_float_f32",
                            self.mmvq_float_f32,
                            (grid_x, 1, 1),
                            (32, 4, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                other => return Err(CudaError::UnsupportedDType(other)),
            }
            off += b;
        }
        Ok(())
    }

    pub fn launch_embed(
        &self,
        ctx: &CudaContext,
        emb: &CudaMat,
        token_ids_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        n_tok: usize,
        emb_scale: f32,
    ) -> Result<(), CudaError> {
        let mut p_emb = emb.ptr();
        let mut p_ids = token_ids_ptr;
        let mut p_out = out_ptr;
        let mut tag = dtype_cuda_tag(emb.dtype)?;
        let mut n_embd = emb.cols as i32;
        let mut rb = emb.row_bytes;
        let mut scale = emb_scale;
        let mut args: [*mut c_void; 7] = [
            (&mut p_emb as *mut CUdeviceptr).cast(),
            (&mut p_ids as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut tag as *mut i32).cast(),
            (&mut n_embd as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        // SAFETY: Matches `embed_tokens_f32`.
        unsafe {
            ctx.launch(
                "embed_tokens_f32",
                self.embed_tokens_f32,
                ((emb.cols as u32).div_ceil(256), n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_rms_norm(
        &self,
        ctx: &CudaContext,
        x_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dim: usize,
        n_tok: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let mut p_x = x_ptr;
        let mut p_w = w_ptr;
        let mut p_out = out_ptr;
        let mut c_dim = dim as i32;
        let mut c_eps = eps;
        let mut args: [*mut c_void; 5] = [
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_w as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut c_dim as *mut i32).cast(),
            (&mut c_eps as *mut f32).cast(),
        ];
        // SAFETY: Matches `rms_norm_rows_f32`.
        unsafe {
            ctx.launch(
                "rms_norm_rows_f32",
                self.rms_norm_rows_f32,
                (n_tok as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_qk_rms_norm(
        &self,
        ctx: &CudaContext,
        qk_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        n_heads: usize,
        norm_dim: usize,
        n_tok: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let mut p_qk = qk_ptr;
        let mut p_w = w_ptr;
        let mut nh = n_heads as i32;
        let mut nd = norm_dim as i32;
        let mut c_eps = eps;
        let mut args: [*mut c_void; 5] = [
            (&mut p_qk as *mut CUdeviceptr).cast(),
            (&mut p_w as *mut CUdeviceptr).cast(),
            (&mut nh as *mut i32).cast(),
            (&mut nd as *mut i32).cast(),
            (&mut c_eps as *mut f32).cast(),
        ];
        // SAFETY: Matches `qk_rms_norm_inplace_f32`.
        unsafe {
            ctx.launch(
                "qk_rms_norm_inplace_f32",
                self.qk_rms_norm_inplace_f32,
                (n_heads as u32, n_tok as u32, 1),
                (32, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_add_bias(
        &self,
        ctx: &CudaContext,
        x_ptr: CUdeviceptr,
        bias_ptr: CUdeviceptr,
        dim: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let total = (n_tok * dim) as u32;
        let mut p_x = x_ptr;
        let mut p_b = bias_ptr;
        let mut c_dim = dim as i32;
        let mut nt = n_tok as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_b as *mut CUdeviceptr).cast(),
            (&mut c_dim as *mut i32).cast(),
            (&mut nt as *mut i32).cast(),
        ];
        // SAFETY: Matches `add_bias_rows_f32`.
        unsafe {
            ctx.launch(
                "add_bias_rows_f32",
                self.add_bias_rows_f32,
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_add_scaled(
        &self,
        ctx: &CudaContext,
        dst_ptr: CUdeviceptr,
        src_ptr: CUdeviceptr,
        scale: f32,
        n: usize,
    ) -> Result<(), CudaError> {
        let mut p_dst = dst_ptr;
        let mut p_src = src_ptr;
        let mut sc = scale;
        let mut len = n;
        let mut args: [*mut c_void; 4] = [
            (&mut p_dst as *mut CUdeviceptr).cast(),
            (&mut p_src as *mut CUdeviceptr).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut len as *mut usize).cast(),
        ];
        // SAFETY: Matches `add_scaled_inplace_f32`.
        unsafe {
            ctx.launch(
                "add_scaled_inplace_f32",
                self.add_scaled_inplace_f32,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_scale_inplace(
        &self,
        ctx: &CudaContext,
        dst_ptr: CUdeviceptr,
        scale: f32,
        n: usize,
    ) -> Result<(), CudaError> {
        if (scale - 1.0).abs() < 1e-12 {
            return Ok(());
        }
        let mut p_dst = dst_ptr;
        let mut sc = scale;
        let mut len = n;
        let mut args: [*mut c_void; 3] = [
            (&mut p_dst as *mut CUdeviceptr).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut len as *mut usize).cast(),
        ];
        // SAFETY: Matches `scale_inplace_f32`.
        unsafe {
            ctx.launch(
                "scale_inplace_f32",
                self.scale_inplace_f32,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_copy_2d_rows(
        &self,
        ctx: &CudaContext,
        dst_ptr: CUdeviceptr,
        src_ptr: CUdeviceptr,
        cols: usize,
        dst_stride: usize,
        src_stride: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        if cols == 0 || n_tok == 0 {
            return Ok(());
        }
        let mut pd = dst_ptr;
        let mut ps = src_ptr;
        let mut c_cols = cols as i32;
        let mut ds = dst_stride;
        let mut ss = src_stride;
        let mut args: [*mut c_void; 5] = [
            (&mut pd as *mut CUdeviceptr).cast(),
            (&mut ps as *mut CUdeviceptr).cast(),
            (&mut c_cols as *mut i32).cast(),
            (&mut ds as *mut usize).cast(),
            (&mut ss as *mut usize).cast(),
        ];
        // SAFETY: Matches `copy_2d_rows_f32`.
        unsafe {
            ctx.launch(
                "copy_2d_rows_f32",
                self.copy_2d_rows_f32,
                ((cols as u32).div_ceil(256), n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_swiglu(
        &self,
        ctx: &CudaContext,
        gate_ptr: CUdeviceptr,
        up_ptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), CudaError> {
        let mut p_g = gate_ptr;
        let mut p_u = up_ptr;
        let mut len = n;
        let mut args: [*mut c_void; 3] = [
            (&mut p_g as *mut CUdeviceptr).cast(),
            (&mut p_u as *mut CUdeviceptr).cast(),
            (&mut len as *mut usize).cast(),
        ];
        // SAFETY: Matches `swiglu_f32`.
        unsafe {
            ctx.launch(
                "swiglu_f32",
                self.swiglu_f32,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_swiglu_fused(
        &self,
        ctx: &CudaContext,
        gate_up_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        n_ff: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let total = (n_tok * n_ff) as u32;
        let mut p_gu = gate_up_ptr;
        let mut p_out = out_ptr;
        let mut c_nff = n_ff as i32;
        let mut nt = n_tok as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_gu as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut c_nff as *mut i32).cast(),
            (&mut nt as *mut i32).cast(),
        ];
        // SAFETY: Matches `swiglu_fused_f32`.
        unsafe {
            ctx.launch(
                "swiglu_fused_f32",
                self.swiglu_fused_f32,
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_sigmoid_gate_mul(
        &self,
        ctx: &CudaContext,
        dst_ptr: CUdeviceptr,
        gate_ptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), CudaError> {
        let mut p_d = dst_ptr;
        let mut p_g = gate_ptr;
        let mut len = n;
        let mut args: [*mut c_void; 3] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_g as *mut CUdeviceptr).cast(),
            (&mut len as *mut usize).cast(),
        ];
        // SAFETY: Matches `sigmoid_gate_mul_f32`.
        unsafe {
            ctx.launch(
                "sigmoid_gate_mul_f32",
                self.sigmoid_gate_mul_f32,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// Fuses `src * sigmoid(gate)` + `Q8_1` activation quantization (`0-ULP` bit-exact!).
    pub fn launch_sigmoid_gate_mul_quantize_q8_1(
        &self,
        ctx: &CudaContext,
        src_ptr: CUdeviceptr,
        gate_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        cols: usize,
        n_tok: usize,
    ) -> Result<bool, CudaError> {
        let Some(func) = self.sigmoid_gate_mul_quantize_q8_1_f32 else {
            return Ok(false);
        };
        let mut p_s = src_ptr;
        let mut p_g = gate_ptr;
        let mut p_xq = xq_ptr;
        let mut c_cols = cols as i32;
        let mut c_ntok = n_tok as i32;
        let n_blocks = (cols / 32) as u32;
        let mut args: [*mut c_void; 5] = [
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_g as *mut CUdeviceptr).cast(),
            (&mut p_xq as *mut CUdeviceptr).cast(),
            (&mut c_cols as *mut i32).cast(),
            (&mut c_ntok as *mut i32).cast(),
        ];
        // SAFETY: Matches `sigmoid_gate_mul_quantize_q8_1_f32`.
        unsafe {
            ctx.launch(
                "sigmoid_gate_mul_quantize_q8_1_f32",
                func,
                (n_blocks.div_ceil(4), n_tok as u32, 1),
                (32, 4, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_qk(
        &self,
        ctx: &CudaContext,
        q_ptr: CUdeviceptr,
        k_ptr: CUdeviceptr,
        inv_freqs_ptr: CUdeviceptr,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        rope_dim: usize,
        rope_type: i32,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        if rope_type < 0 || rope_dim == 0 {
            return Ok(());
        }
        let max_pairs = (n_head.max(n_head_kv) * (rope_dim / 2)) as u32;
        let mut p_q = q_ptr;
        let mut p_k = k_ptr;
        let mut p_f = inv_freqs_ptr;
        let mut nh = n_head as i32;
        let mut nhkv = n_head_kv as i32;
        let mut hd = head_dim as i32;
        let mut rd = rope_dim as i32;
        let mut rt = rope_type;
        let mut sp = start_pos as i32;
        let mut p_pos = pos_dev_ptr;
        let mut args: [*mut c_void; 10] = [
            (&mut p_q as *mut CUdeviceptr).cast(),
            (&mut p_k as *mut CUdeviceptr).cast(),
            (&mut p_f as *mut CUdeviceptr).cast(),
            (&mut nh as *mut i32).cast(),
            (&mut nhkv as *mut i32).cast(),
            (&mut hd as *mut i32).cast(),
            (&mut rd as *mut i32).cast(),
            (&mut rt as *mut i32).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut p_pos as *mut CUdeviceptr).cast(),
        ];
        // SAFETY: Matches `apply_rope_qk_f32`.
        unsafe {
            ctx.launch(
                "apply_rope_qk_f32",
                self.apply_rope_qk_f32,
                (max_pairs.div_ceil(128), n_tok as u32, 1),
                (128, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_write_kv_f16(
        &self,
        ctx: &CudaContext,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        kc_ptr: CUdeviceptr,
        vc_ptr: CUdeviceptr,
        kv_dim: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let total = (n_tok * kv_dim) as u32;
        let mut pk = k_ptr;
        let mut pv = v_ptr;
        let mut pkc = kc_ptr;
        let mut pvc = vc_ptr;
        let mut kvd = kv_dim as i32;
        let mut sp = start_pos as i32;
        let mut nt = n_tok as i32;
        let mut p_pos = pos_dev_ptr;
        let mut args: [*mut c_void; 8] = [
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pv as *mut CUdeviceptr).cast(),
            (&mut pkc as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut kvd as *mut i32).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut nt as *mut i32).cast(),
            (&mut p_pos as *mut CUdeviceptr).cast(),
        ];
        // SAFETY: Matches `write_kv_cache_f16`.
        unsafe {
            ctx.launch(
                "write_kv_cache_f16",
                self.write_kv_cache_f16,
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_write_kv_q8_0(
        &self,
        ctx: &CudaContext,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        kc_ptr: CUdeviceptr,
        vc_ptr: CUdeviceptr,
        kv_dim: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let mut pk = k_ptr;
        let mut pv = v_ptr;
        let mut pkc = kc_ptr;
        let mut pvc = vc_ptr;
        let mut kvd = kv_dim as i32;
        let mut sp = start_pos as i32;
        let mut p_pos = pos_dev_ptr;
        let mut args: [*mut c_void; 7] = [
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pv as *mut CUdeviceptr).cast(),
            (&mut pkc as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut kvd as *mut i32).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut p_pos as *mut CUdeviceptr).cast(),
        ];
        // SAFETY: Matches `write_kv_cache_q8_0`.
        unsafe {
            ctx.launch(
                "write_kv_cache_q8_0",
                self.write_kv_cache_q8_0,
                ((kv_dim / 32) as u32, n_tok as u32, 1),
                (32, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_flash_attn_gqa(
        &self,
        ctx: &CudaContext,
        q_ptr: CUdeviceptr,
        kc_ptr: CUdeviceptr,
        vc_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        is_q8_kv: bool,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        n_tok: usize,
        swa_window: usize,
        attn_scale: f32,
        softcap: f32,
    ) -> Result<(), CudaError> {
        let mut pq = q_ptr;
        let mut pkc = kc_ptr;
        let mut pvc = vc_ptr;
        let mut pout = out_ptr;
        let mut nh = n_head as i32;
        let mut nhkv = n_head_kv as i32;
        let mut hd = head_dim as i32;
        let mut sp = start_pos as i32;
        let mut swa = swa_window as i32;
        let mut sc = attn_scale;
        let mut cap = softcap;
        let mut p_pos = pos_dev_ptr;
        let mut args: [*mut c_void; 12] = [
            (&mut pq as *mut CUdeviceptr).cast(),
            (&mut pkc as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut nh as *mut i32).cast(),
            (&mut nhkv as *mut i32).cast(),
            (&mut hd as *mut i32).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut swa as *mut i32).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut cap as *mut f32).cast(),
            (&mut p_pos as *mut CUdeviceptr).cast(),
        ];
        let (func, kname, block_warps) = if is_q8_kv {
            (self.flash_attn_gqa_q8_0_kv, "flash_attn_gqa_q8_0_kv", 4u32)
        } else {
            (self.flash_attn_gqa_f16_kv, "flash_attn_gqa_f16_kv", 8u32)
        };
        // SAFETY: Matches `flash_attn_gqa_{f16,q8_0}_kv`.
        unsafe {
            ctx.launch(
                kname,
                func,
                (n_head as u32, n_tok as u32, 1),
                (32, block_warps, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_argmax(
        &self,
        ctx: &CudaContext,
        logits_ptr: CUdeviceptr,
        out_id_ptr: CUdeviceptr,
        vocab_size: usize,
    ) -> Result<(), CudaError> {
        self.launch_argmax_rows(ctx, logits_ptr, out_id_ptr, vocab_size, 1)
    }

    pub fn launch_argmax_rows(
        &self,
        ctx: &CudaContext,
        logits_ptr: CUdeviceptr,
        out_id_ptr: CUdeviceptr,
        vocab_size: usize,
        n_rows: usize,
    ) -> Result<(), CudaError> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut pl = logits_ptr;
        let mut pid = out_id_ptr;
        let mut vs = vocab_size as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut pl as *mut CUdeviceptr).cast(),
            (&mut pid as *mut CUdeviceptr).cast(),
            (&mut vs as *mut i32).cast(),
        ];
        // SAFETY: Matches `argmax_f32` (`Grid: (1, n_rows, 1)`).
        unsafe {
            ctx.launch(
                "argmax_f32",
                self.argmax_f32,
                (1, n_rows as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mtp_rms_norm_cat2(
        &self,
        ctx: &CudaContext,
        a_ptr: CUdeviceptr,
        wa_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        wb_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dim: usize,
        eps: f32,
        n_rows: usize,
    ) -> Result<(), CudaError> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut pa = a_ptr;
        let mut pwa = wa_ptr;
        let mut pb = b_ptr;
        let mut pwb = wb_ptr;
        let mut pout = out_ptr;
        let mut d = dim as i32;
        let mut e = eps;
        let mut args: [*mut c_void; 7] = [
            (&mut pa as *mut CUdeviceptr).cast(),
            (&mut pwa as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut pwb as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut d as *mut i32).cast(),
            (&mut e as *mut f32).cast(),
        ];
        // SAFETY: Matches `mtp_rms_norm_cat2_f32`.
        unsafe {
            ctx.launch(
                "mtp_rms_norm_cat2_f32",
                self.mtp_rms_norm_cat2_f32,
                (2, n_rows as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_elemwise_mul_add(
        &self,
        ctx: &CudaContext,
        dst_ptr: CUdeviceptr,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        let mut pd = dst_ptr;
        let mut pa = a_ptr;
        let mut pb = b_ptr;
        let mut cn = n;
        let mut args: [*mut c_void; 4] = [
            (&mut pd as *mut CUdeviceptr).cast(),
            (&mut pa as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut cn as *mut usize).cast(),
        ];
        // SAFETY: Matches `elemwise_mul_add_f32`.
        unsafe {
            ctx.launch(
                "elemwise_mul_add_f32",
                self.elemwise_mul_add_f32,
                ((n as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_dfly_bias_sigmoid_slot(
        &self,
        ctx: &CudaContext,
        logit_ptr: CUdeviceptr,
        bias_ptr: CUdeviceptr,
        probs_out_ptr: CUdeviceptr,
        slot: usize,
    ) -> Result<(), CudaError> {
        let mut pl = logit_ptr;
        let mut pb = bias_ptr;
        let mut pp = probs_out_ptr;
        let mut cs = slot as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut pl as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut pp as *mut CUdeviceptr).cast(),
            (&mut cs as *mut i32).cast(),
        ];
        // SAFETY: Matches `dfly_bias_sigmoid_slot_f32`.
        unsafe {
            ctx.launch(
                "dfly_bias_sigmoid_slot_f32",
                self.dfly_bias_sigmoid_slot_f32,
                (1, 1, 1),
                (1, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_scale_rows_by_sigmoid_scalar(
        &self,
        ctx: &CudaContext,
        dst_ptr: CUdeviceptr,
        gate_ptr: CUdeviceptr,
        cols: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let mut pd = dst_ptr;
        let mut pg = gate_ptr;
        let mut c_cols = cols as i32;
        let mut c_nt = n_tok as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut pd as *mut CUdeviceptr).cast(),
            (&mut pg as *mut CUdeviceptr).cast(),
            (&mut c_cols as *mut i32).cast(),
            (&mut c_nt as *mut i32).cast(),
        ];
        // SAFETY: Matches `scale_rows_by_sigmoid_scalar_f32`.
        unsafe {
            ctx.launch(
                "scale_rows_by_sigmoid_scalar_f32",
                self.scale_rows_by_sigmoid_scalar_f32,
                ((cols as u32).div_ceil(256), n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_router_topk(
        &self,
        ctx: &CudaContext,
        logits_ptr: CUdeviceptr,
        probs_bias_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        n_expert: usize,
        k_used: usize,
        gating_code: i32,
        norm_weights: bool,
        norm_eps: f32,
        weights_scale: f32,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let mut pl = logits_ptr;
        let mut pb = probs_bias_ptr;
        let mut pids = top_ids_ptr;
        let mut pw = top_weights_ptr;
        let mut c_ne = n_expert as i32;
        let mut c_ku = k_used as i32;
        let mut c_gf = gating_code;
        let mut c_nw = i32::from(norm_weights);
        let mut c_eps = norm_eps;
        let mut c_sc = weights_scale;
        let mut args: [*mut c_void; 10] = [
            (&mut pl as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut c_ne as *mut i32).cast(),
            (&mut c_ku as *mut i32).cast(),
            (&mut c_gf as *mut i32).cast(),
            (&mut c_nw as *mut i32).cast(),
            (&mut c_eps as *mut f32).cast(),
            (&mut c_sc as *mut f32).cast(),
        ];
        // SAFETY: Matches `moe_router_topk_f32` (`Block: (64, 1, 1)`, up to 512 experts).
        unsafe {
            ctx.launch(
                "moe_router_topk_f32",
                self.moe_router_topk_f32,
                (n_tok as u32, 1, 1),
                (64, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_indexed_gemv_q8_1(
        &self,
        ctx: &CudaContext,
        w_exps_ptr: CUdeviceptr,
        vram_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        exp_scales_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_stride_bytes: usize,
        slot_count: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
    ) -> Result<(), CudaError> {
        let mut pw = w_exps_ptr;
        let mut pvc = vram_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pxq = xq_ptr;
        let mut pxf = x_f32_ptr;
        let mut pids = top_ids_ptr;
        let mut pws = top_weights_ptr;
        let mut psc = exp_scales_ptr;
        let mut pout = out_ptr;
        let mut dt = dtype;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut rb = row_bytes;
        let mut es = exp_stride_bytes;
        let mut sc = slot_count as i32;
        let mut xm = x_mode;
        let mut om = out_mode;
        let mut args: [*mut c_void; 17] = [
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut pxf as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut dt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut es as *mut usize).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut xm as *mut i32).cast(),
            (&mut om as *mut i32).cast(),
        ];
        let rows_per_cta = if xq_ptr != 0
            && ((dtype == 8 && cols.is_multiple_of(32))
                || (matches!(dtype, 12..=14) && cols.is_multiple_of(256)))
        {
            8u32
        } else {
            4u32
        };
        // SAFETY: Matches `moe_indexed_gemv_q8_1`.
        unsafe {
            ctx.launch(
                "moe_indexed_gemv_q8_1",
                self.moe_indexed_gemv_q8_1,
                (
                    (rows as u32).div_ceil(rows_per_cta),
                    slot_count as u32,
                    n_tok as u32,
                ),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_moe_reduce_slots(
        &self,
        ctx: &CudaContext,
        slot_outs_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        rows: usize,
        slot_count: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let mut ps = slot_outs_ptr;
        let mut po = out_ptr;
        let mut r = rows as i32;
        let mut sc = slot_count as i32;
        let mut nt = n_tok as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut ps as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut nt as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_reduce_slots_f32`.
        unsafe {
            ctx.launch(
                "moe_reduce_slots_f32",
                self.moe_reduce_slots_f32,
                ((rows as u32).div_ceil(256), n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_indexed_dual_gu_act(
        &self,
        ctx: &CudaContext,
        w_gate_ptr: CUdeviceptr,
        w_up_ptr: CUdeviceptr,
        vram_gate_cache_ptr: CUdeviceptr,
        vram_up_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        gate_scales_ptr: CUdeviceptr,
        up_scales_ptr: CUdeviceptr,
        out_act_ptr: CUdeviceptr,
        gate_dtype: i32,
        up_dtype: i32,
        n_ff_exp: usize,
        cols: usize,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        gate_exp_stride: usize,
        up_exp_stride: usize,
        up_sub_offset_bytes: usize,
        slot_count: usize,
        n_tok: usize,
        act_mode: i32,
        situ_beta: f32,
        situ_lb: f32,
    ) -> Result<(), CudaError> {
        let mut pwg = w_gate_ptr;
        let mut pwu = w_up_ptr;
        let mut pvgc = vram_gate_cache_ptr;
        let mut pvuc = vram_up_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pxq = xq_ptr;
        let mut pxf = x_f32_ptr;
        let mut pids = top_ids_ptr;
        let mut pgs = gate_scales_ptr;
        let mut pus = up_scales_ptr;
        let mut pout = out_act_ptr;
        let mut gdt = gate_dtype;
        let mut udt = up_dtype;
        let mut r = n_ff_exp as i32;
        let mut c = cols as i32;
        let mut grb = gate_row_bytes;
        let mut urb = up_row_bytes;
        let mut ges = gate_exp_stride;
        let mut ues = up_exp_stride;
        let mut uso = up_sub_offset_bytes;
        let mut sc = slot_count as i32;
        let mut am = act_mode;
        let mut sb = situ_beta;
        let mut sl = situ_lb;
        let mut args: [*mut c_void; 24] = [
            (&mut pwg as *mut CUdeviceptr).cast(),
            (&mut pwu as *mut CUdeviceptr).cast(),
            (&mut pvgc as *mut CUdeviceptr).cast(),
            (&mut pvuc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut pxf as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pgs as *mut CUdeviceptr).cast(),
            (&mut pus as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut gdt as *mut i32).cast(),
            (&mut udt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut grb as *mut usize).cast(),
            (&mut urb as *mut usize).cast(),
            (&mut ges as *mut usize).cast(),
            (&mut ues as *mut usize).cast(),
            (&mut uso as *mut usize).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut am as *mut i32).cast(),
            (&mut sb as *mut f32).cast(),
            (&mut sl as *mut f32).cast(),
        ];
        // SAFETY: Matches `moe_indexed_dual_gu_act_f32` (`NR=1`, 4 rows/CTA).
        unsafe {
            ctx.launch(
                "moe_indexed_dual_gu_act_f32",
                self.moe_indexed_dual_gu_act_f32,
                (
                    (n_ff_exp as u32).div_ceil(4),
                    slot_count as u32,
                    n_tok as u32,
                ),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_cache_tick_promote(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        hit_counts_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        exp_of_slot_ptr: CUdeviceptr,
        host_g_ptr: CUdeviceptr,
        vram_g_ptr: CUdeviceptr,
        g_exp_bytes: usize,
        host_u_ptr: CUdeviceptr,
        vram_u_ptr: CUdeviceptr,
        u_exp_bytes: usize,
        host_d_ptr: CUdeviceptr,
        vram_d_ptr: CUdeviceptr,
        d_exp_bytes: usize,
        n_ent: usize,
        n_expert: usize,
        cache_slots: usize,
    ) -> Result<(), CudaError> {
        let mut pids = top_ids_ptr;
        let mut phc = hit_counts_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut peo = exp_of_slot_ptr;
        let mut phg = host_g_ptr;
        let mut pvg = vram_g_ptr;
        let mut gb = g_exp_bytes;
        let mut phu = host_u_ptr;
        let mut pvu = vram_u_ptr;
        let mut ub = u_exp_bytes;
        let mut phd = host_d_ptr;
        let mut pvd = vram_d_ptr;
        let mut db = d_exp_bytes;
        let mut ne = n_ent as i32;
        let mut nx = n_expert as i32;
        let mut cs = cache_slots as i32;
        let mut args: [*mut c_void; 16] = [
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut phc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut phg as *mut CUdeviceptr).cast(),
            (&mut pvg as *mut CUdeviceptr).cast(),
            (&mut gb as *mut usize).cast(),
            (&mut phu as *mut CUdeviceptr).cast(),
            (&mut pvu as *mut CUdeviceptr).cast(),
            (&mut ub as *mut usize).cast(),
            (&mut phd as *mut CUdeviceptr).cast(),
            (&mut pvd as *mut CUdeviceptr).cast(),
            (&mut db as *mut usize).cast(),
            (&mut ne as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut cs as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_cache_tick_promote`.
        unsafe {
            ctx.launch(
                "moe_cache_tick_promote",
                self.moe_cache_tick_promote,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[inline]
    pub fn has_compact_moe_swap(&self) -> bool {
        self.moe_cache_tick_decide.is_some() && self.moe_cache_exec_swap.is_some()
    }

    #[inline]
    pub fn has_prefill_wave_staging(&self) -> bool {
        self.moe_build_active_miss_list.is_some()
            && self.moe_stage_miss_wave.is_some()
            && self.wmma_moe_grouped_filtered_f32.is_some()
    }

    #[inline]
    pub fn has_decode_miss_staging(&self) -> bool {
        self.moe_stage_decode_misses.is_some()
            && self.moe_indexed_gemv_q8_1_staged.is_some()
            && self.moe_indexed_dual_gu_act_staged_f32.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_select_gpu_hybrid_slots(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        out_gpu_ids_ptr: CUdeviceptr,
        out_gpu_weights_ptr: CUdeviceptr,
        ku: usize,
        k_gpu_miss: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_select_gpu_hybrid_slots else {
            return Ok(());
        };
        let mut pids = top_ids_ptr;
        let mut pws = top_weights_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pgi = out_gpu_ids_ptr;
        let mut pgw = out_gpu_weights_ptr;
        let mut c_ku = ku as i32;
        let mut c_kg = k_gpu_miss as i32;
        let mut args: [*mut c_void; 7] = [
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pgi as *mut CUdeviceptr).cast(),
            (&mut pgw as *mut CUdeviceptr).cast(),
            (&mut c_ku as *mut i32).cast(),
            (&mut c_kg as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_select_gpu_hybrid_slots` parameter types and bounds.
        unsafe {
            ctx.launch(
                "moe_select_gpu_hybrid_slots",
                func,
                (1, 1, 1),
                (32, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_stage_decode_misses(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        host_g_ptr: CUdeviceptr,
        g_exp_bytes: usize,
        host_u_ptr: CUdeviceptr,
        u_exp_bytes: usize,
        host_d_ptr: CUdeviceptr,
        d_exp_bytes: usize,
        stage_buf_ptr: CUdeviceptr,
        slot_cap_bytes: usize,
        rows_slots: usize,
        part_mask: i32,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_stage_decode_misses else {
            return Ok(());
        };
        let mut pids = top_ids_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut phg = host_g_ptr;
        let mut gb = g_exp_bytes;
        let mut phu = host_u_ptr;
        let mut ub = u_exp_bytes;
        let mut phd = host_d_ptr;
        let mut db = d_exp_bytes;
        let mut pst = stage_buf_ptr;
        let mut cap = slot_cap_bytes;
        let mut rs = rows_slots as i32;
        let mut pm = part_mask;
        let mut args: [*mut c_void; 12] = [
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut phg as *mut CUdeviceptr).cast(),
            (&mut gb as *mut usize).cast(),
            (&mut phu as *mut CUdeviceptr).cast(),
            (&mut ub as *mut usize).cast(),
            (&mut phd as *mut CUdeviceptr).cast(),
            (&mut db as *mut usize).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut cap as *mut usize).cast(),
            (&mut rs as *mut i32).cast(),
            (&mut pm as *mut i32).cast(),
        ];
        let n_cta = ctx.info().sm_count.clamp(32, 160) as u32;
        // SAFETY: Matches `moe_stage_decode_misses`.
        unsafe {
            ctx.launch(
                "moe_stage_decode_misses",
                func,
                (n_cta, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_indexed_gemv_q8_1_staged(
        &self,
        ctx: &CudaContext,
        w_exps_ptr: CUdeviceptr,
        vram_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        decode_stage_buf_ptr: CUdeviceptr,
        decode_stage_cap_bytes: usize,
        xq_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        exp_scales_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_stride_bytes: usize,
        slot_count: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_indexed_gemv_q8_1_staged else {
            return self.launch_moe_indexed_gemv_q8_1(
                ctx,
                w_exps_ptr,
                vram_cache_ptr,
                slot_of_exp_ptr,
                xq_ptr,
                x_f32_ptr,
                top_ids_ptr,
                top_weights_ptr,
                exp_scales_ptr,
                out_ptr,
                dtype,
                rows,
                cols,
                row_bytes,
                exp_stride_bytes,
                slot_count,
                n_tok,
                x_mode,
                out_mode,
            );
        };
        let mut pw = w_exps_ptr;
        let mut pvc = vram_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pst = decode_stage_buf_ptr;
        let mut scap = decode_stage_cap_bytes;
        let mut pxq = xq_ptr;
        let mut pxf = x_f32_ptr;
        let mut pids = top_ids_ptr;
        let mut pws = top_weights_ptr;
        let mut psc = exp_scales_ptr;
        let mut pout = out_ptr;
        let mut dt = dtype;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut rb = row_bytes;
        let mut es = exp_stride_bytes;
        let mut sc = slot_count as i32;
        let mut xm = x_mode;
        let mut om = out_mode;
        let mut args: [*mut c_void; 19] = [
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut scap as *mut usize).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut pxf as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut dt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut es as *mut usize).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut xm as *mut i32).cast(),
            (&mut om as *mut i32).cast(),
        ];
        let rows_per_cta = if xq_ptr != 0
            && ((dtype == 8 && cols.is_multiple_of(32))
                || (matches!(dtype, 12..=14) && cols.is_multiple_of(256)))
        {
            8u32
        } else {
            4u32
        };
        // SAFETY: Matches `moe_indexed_gemv_q8_1_staged`.
        unsafe {
            ctx.launch(
                "moe_indexed_gemv_q8_1_staged",
                func,
                (
                    (rows as u32).div_ceil(rows_per_cta),
                    slot_count as u32,
                    n_tok as u32,
                ),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_indexed_dual_gu_act_staged(
        &self,
        ctx: &CudaContext,
        w_gate_ptr: CUdeviceptr,
        w_up_ptr: CUdeviceptr,
        vram_gate_cache_ptr: CUdeviceptr,
        vram_up_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        decode_stage_buf_ptr: CUdeviceptr,
        decode_stage_cap_bytes: usize,
        xq_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        gate_scales_ptr: CUdeviceptr,
        up_scales_ptr: CUdeviceptr,
        out_act_ptr: CUdeviceptr,
        gate_dtype: i32,
        up_dtype: i32,
        n_ff_exp: usize,
        cols: usize,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        gate_exp_stride: usize,
        up_exp_stride: usize,
        up_sub_offset_bytes: usize,
        slot_count: usize,
        n_tok: usize,
        act_mode: i32,
        situ_beta: f32,
        situ_lb: f32,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_indexed_dual_gu_act_staged_f32 else {
            return self.launch_moe_indexed_dual_gu_act(
                ctx,
                w_gate_ptr,
                w_up_ptr,
                vram_gate_cache_ptr,
                vram_up_cache_ptr,
                slot_of_exp_ptr,
                xq_ptr,
                x_f32_ptr,
                top_ids_ptr,
                gate_scales_ptr,
                up_scales_ptr,
                out_act_ptr,
                gate_dtype,
                up_dtype,
                n_ff_exp,
                cols,
                gate_row_bytes,
                up_row_bytes,
                gate_exp_stride,
                up_exp_stride,
                up_sub_offset_bytes,
                slot_count,
                n_tok,
                act_mode,
                situ_beta,
                situ_lb,
            );
        };
        let mut pwg = w_gate_ptr;
        let mut pwu = w_up_ptr;
        let mut pvgc = vram_gate_cache_ptr;
        let mut pvuc = vram_up_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pst = decode_stage_buf_ptr;
        let mut scap = decode_stage_cap_bytes;
        let mut pxq = xq_ptr;
        let mut pxf = x_f32_ptr;
        let mut pids = top_ids_ptr;
        let mut pgs = gate_scales_ptr;
        let mut pus = up_scales_ptr;
        let mut pout = out_act_ptr;
        let mut gdt = gate_dtype;
        let mut udt = up_dtype;
        let mut r = n_ff_exp as i32;
        let mut c = cols as i32;
        let mut grb = gate_row_bytes;
        let mut urb = up_row_bytes;
        let mut ges = gate_exp_stride;
        let mut ues = up_exp_stride;
        let mut uso = up_sub_offset_bytes;
        let mut sc = slot_count as i32;
        let mut am = act_mode;
        let mut sb = situ_beta;
        let mut sl = situ_lb;
        let mut args: [*mut c_void; 26] = [
            (&mut pwg as *mut CUdeviceptr).cast(),
            (&mut pwu as *mut CUdeviceptr).cast(),
            (&mut pvgc as *mut CUdeviceptr).cast(),
            (&mut pvuc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut scap as *mut usize).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut pxf as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pgs as *mut CUdeviceptr).cast(),
            (&mut pus as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut gdt as *mut i32).cast(),
            (&mut udt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut grb as *mut usize).cast(),
            (&mut urb as *mut usize).cast(),
            (&mut ges as *mut usize).cast(),
            (&mut ues as *mut usize).cast(),
            (&mut uso as *mut usize).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut am as *mut i32).cast(),
            (&mut sb as *mut f32).cast(),
            (&mut sl as *mut f32).cast(),
        ];
        // SAFETY: Matches `moe_indexed_dual_gu_act_staged_f32` (`NR=1`, 4 rows/CTA).
        unsafe {
            ctx.launch(
                "moe_indexed_dual_gu_act_staged_f32",
                func,
                (
                    (n_ff_exp as u32).div_ceil(4),
                    slot_count as u32,
                    n_tok as u32,
                ),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_reduce_slots_shexp_add(
        &self,
        ctx: &CudaContext,
        slot_outs_ptr: CUdeviceptr,
        shexp_out_ptr: CUdeviceptr,
        opt_shexp_gate_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        rows: usize,
        slot_count: usize,
        n_tok: usize,
    ) -> Result<bool, CudaError> {
        let Some(func) = self.moe_reduce_slots_shexp_add_f32 else {
            return Ok(false);
        };
        let mut ps = slot_outs_ptr;
        let mut psh = shexp_out_ptr;
        let mut pg = opt_shexp_gate_ptr;
        let mut po = out_ptr;
        let mut r = rows as i32;
        let mut sc = slot_count as i32;
        let mut nt = n_tok as i32;
        let mut args: [*mut c_void; 7] = [
            (&mut ps as *mut CUdeviceptr).cast(),
            (&mut psh as *mut CUdeviceptr).cast(),
            (&mut pg as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut nt as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_reduce_slots_shexp_add_f32`.
        unsafe {
            ctx.launch(
                "moe_reduce_slots_shexp_add_f32",
                func,
                ((rows as u32).div_ceil(256), n_tok as u32, 1),
                (256, 1, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    pub fn launch_shexp_dual_q8_0_swiglu_step(
        &self,
        ctx: &CudaContext,
        w_gate_ptr: CUdeviceptr,
        w_up_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        out_act_ptr: CUdeviceptr,
        rows: usize,
        cols: usize,
    ) -> Result<bool, CudaError> {
        self.launch_shexp_dual_q8_0_swiglu(
            ctx,
            w_gate_ptr,
            w_up_ptr,
            xq_ptr,
            out_act_ptr,
            rows,
            cols,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_shexp_dual_q8_0_swiglu(
        &self,
        ctx: &CudaContext,
        w_gate_ptr: CUdeviceptr,
        w_up_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        out_act_ptr: CUdeviceptr,
        rows: usize,
        cols: usize,
        n_tok: usize,
    ) -> Result<bool, CudaError> {
        let Some(func) = self.shexp_dual_q8_0_swiglu_step_f32 else {
            return Ok(false);
        };
        let mut pwg = w_gate_ptr;
        let mut pwu = w_up_ptr;
        let mut pxq = xq_ptr;
        let mut pout = out_act_ptr;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut pwg as *mut CUdeviceptr).cast(),
            (&mut pwu as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
        ];
        // SAFETY: Matches `shexp_dual_q8_0_swiglu_step_f32` (`blockIdx.y = tok`).
        unsafe {
            ctx.launch(
                "shexp_dual_q8_0_swiglu_step_f32",
                func,
                (rows as u32, n_tok as u32, 1),
                (32, 4, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    /// `ADR-047` (`B-P2-2`): Fused concurrent `moe_router_topk` + `quantize_q8_1(ffn_in)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_router_topk_quant_q8_1(
        &self,
        ctx: &CudaContext,
        logits_ptr: CUdeviceptr,
        probs_bias_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        x_in_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        n_expert: usize,
        k_used: usize,
        gating_func: i32,
        norm_weights: bool,
        norm_eps: f32,
        weights_scale: f32,
        cols: usize,
        n_tok: usize,
    ) -> Result<bool, CudaError> {
        let Some(func) = self.moe_router_topk_quant_q8_1_f32 else {
            return Ok(false);
        };
        let mut pl = logits_ptr;
        let mut pb = probs_bias_ptr;
        let mut pids = top_ids_ptr;
        let mut pws = top_weights_ptr;
        let mut px = x_in_ptr;
        let mut pq = out_q8_ptr;
        let mut ne = n_expert as i32;
        let mut ku = k_used as i32;
        let mut gf = gating_func;
        let mut nw = i32::from(norm_weights);
        let mut eps = norm_eps;
        let mut wsc = weights_scale;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 13] = [
            (&mut pl as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pq as *mut CUdeviceptr).cast(),
            (&mut ne as *mut i32).cast(),
            (&mut ku as *mut i32).cast(),
            (&mut gf as *mut i32).cast(),
            (&mut nw as *mut i32).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut wsc as *mut f32).cast(),
            (&mut c as *mut i32).cast(),
        ];
        let q_ctas = ((cols / 32) as u32).div_ceil(2);
        // SAFETY: Matches `moe_router_topk_quant_q8_1_f32`.
        unsafe {
            ctx.launch(
                "moe_router_topk_quant_q8_1_f32",
                func,
                (1 + q_ctas, n_tok as u32, 1),
                (64, 1, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    /// `ADR-047` (`B-P2-3`): `NR=2` (8 rows/CTA) all-VRAM `Q8_0` dual `Gate + Up + SwiGLU/SiTU`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_indexed_dual_gu_act_nr2_q8_0(
        &self,
        ctx: &CudaContext,
        w_gate_ptr: CUdeviceptr,
        w_up_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        top_ids_ptr: CUdeviceptr,
        gate_scales_ptr: CUdeviceptr,
        up_scales_ptr: CUdeviceptr,
        out_act_ptr: CUdeviceptr,
        n_ff_exp: usize,
        cols: usize,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        gate_exp_stride: usize,
        up_exp_stride: usize,
        up_sub_offset_bytes: usize,
        slot_count: usize,
        n_tok: usize,
        act_mode: i32,
        situ_beta: f32,
        situ_lb: f32,
    ) -> Result<bool, CudaError> {
        let Some(func) = self.moe_indexed_dual_gu_act_nr2_q8_0_f32 else {
            return Ok(false);
        };
        let mut pwg = w_gate_ptr;
        let mut pwu = w_up_ptr;
        let mut pxq = xq_ptr;
        let mut pids = top_ids_ptr;
        let mut pgs = gate_scales_ptr;
        let mut pus = up_scales_ptr;
        let mut pout = out_act_ptr;
        let mut r = n_ff_exp as i32;
        let mut c = cols as i32;
        let mut grb = gate_row_bytes;
        let mut urb = up_row_bytes;
        let mut ges = gate_exp_stride;
        let mut ues = up_exp_stride;
        let mut uso = up_sub_offset_bytes;
        let mut sc = slot_count as i32;
        let mut am = act_mode;
        let mut sb = situ_beta;
        let mut sl = situ_lb;
        let mut args: [*mut c_void; 18] = [
            (&mut pwg as *mut CUdeviceptr).cast(),
            (&mut pwu as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut pgs as *mut CUdeviceptr).cast(),
            (&mut pus as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut grb as *mut usize).cast(),
            (&mut urb as *mut usize).cast(),
            (&mut ges as *mut usize).cast(),
            (&mut ues as *mut usize).cast(),
            (&mut uso as *mut usize).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut am as *mut i32).cast(),
            (&mut sb as *mut f32).cast(),
            (&mut sl as *mut f32).cast(),
        ];
        // SAFETY: Matches `moe_indexed_dual_gu_act_nr2_q8_0_f32` (`NR=2`, 8 rows/CTA).
        unsafe {
            ctx.launch(
                "moe_indexed_dual_gu_act_nr2_q8_0_f32",
                func,
                (
                    (n_ff_exp as u32).div_ceil(8),
                    slot_count as u32,
                    n_tok as u32,
                ),
                (32, 4, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    /// `ADR-047` (`B-P0-2b`): Fused grouped MoE `Gate + Up + SwiGLU -> BlockQ8_1` (`Q8_0`, all-VRAM).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mmq_moe_grouped_dual_gu_swiglu_q8_0(
        &self,
        ctx: &CudaContext,
        w_gate_ptr: CUdeviceptr,
        w_up_ptr: CUdeviceptr,
        xq_in_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        gate_scales_ptr: CUdeviceptr,
        up_scales_ptr: CUdeviceptr,
        out_xq_ptr: CUdeviceptr,
        n_ff_exp: usize,
        cols: usize,
        gate_row_bytes: usize,
        up_row_bytes: usize,
        gate_exp_stride: usize,
        up_exp_stride: usize,
        n_expert: usize,
        slot_count: usize,
        n_tok: usize,
        tile_n: usize,
    ) -> Result<bool, CudaError> {
        let Some(func) = self.mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32 else {
            return Ok(false);
        };
        let tn = tile_n.max(1);
        let n_ent = n_tok * slot_count;
        let max_tiles = (n_ent.div_ceil(tn) + n_ent.min(n_expert)).max(1) as u32;
        let mut pwg = w_gate_ptr;
        let mut pwu = w_up_ptr;
        let mut pxq = xq_in_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut pgs = gate_scales_ptr;
        let mut pus = up_scales_ptr;
        let mut pout = out_xq_ptr;
        let mut r = n_ff_exp as i32;
        let mut c = cols as i32;
        let mut grb = gate_row_bytes;
        let mut urb = up_row_bytes;
        let mut ges = gate_exp_stride;
        let mut ues = up_exp_stride;
        let mut nx = n_expert as i32;
        let mut sc = slot_count as i32;
        let mut c_tn = tn as i32;
        let mut args: [*mut c_void; 18] = [
            (&mut pwg as *mut CUdeviceptr).cast(),
            (&mut pwu as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut pgs as *mut CUdeviceptr).cast(),
            (&mut pus as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut grb as *mut usize).cast(),
            (&mut urb as *mut usize).cast(),
            (&mut ges as *mut usize).cast(),
            (&mut ues as *mut usize).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut c_tn as *mut i32).cast(),
        ];
        // SAFETY: Matches `mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32` (`BM = 64`).
        unsafe {
            ctx.launch(
                "mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32",
                func,
                ((n_ff_exp as u32).div_ceil(64), max_tiles, 1),
                (32, 4, 1),
                0,
                &mut args,
            )?;
        }
        Ok(true)
    }

    /// Launches capture-safe two-stage compact VRAM <-> Host Pinned Pool full-duplex swap
    /// (`moe_cache_tick_decide` `(1,1,1)` + 160-CTA `moe_cache_exec_swap` `(160,1,1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_cache_tick_swap(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        hit_counts_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        exp_of_vram_slot_ptr: CUdeviceptr,
        exp_of_host_slot_ptr: CUdeviceptr,
        swap_cmd_ptr: CUdeviceptr,
        host_g_ptr: CUdeviceptr,
        vram_g_ptr: CUdeviceptr,
        g_exp_bytes: usize,
        host_u_ptr: CUdeviceptr,
        vram_u_ptr: CUdeviceptr,
        u_exp_bytes: usize,
        host_d_ptr: CUdeviceptr,
        vram_d_ptr: CUdeviceptr,
        d_exp_bytes: usize,
        n_ent: usize,
        n_expert: usize,
        cache_slots: usize,
        host_slots: usize,
    ) -> Result<(), CudaError> {
        let (Some(fn_decide), Some(fn_swap)) =
            (self.moe_cache_tick_decide, self.moe_cache_exec_swap)
        else {
            return Ok(());
        };
        {
            let mut pids = top_ids_ptr;
            let mut phc = hit_counts_ptr;
            let mut pso = slot_of_exp_ptr;
            let mut pev = exp_of_vram_slot_ptr;
            let mut peh = exp_of_host_slot_ptr;
            let mut pcmd = swap_cmd_ptr;
            let mut ne = n_ent as i32;
            let mut nx = n_expert as i32;
            let mut cs = cache_slots as i32;
            let mut hs = host_slots as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut pids as *mut CUdeviceptr).cast(),
                (&mut phc as *mut CUdeviceptr).cast(),
                (&mut pso as *mut CUdeviceptr).cast(),
                (&mut pev as *mut CUdeviceptr).cast(),
                (&mut peh as *mut CUdeviceptr).cast(),
                (&mut pcmd as *mut CUdeviceptr).cast(),
                (&mut ne as *mut i32).cast(),
                (&mut nx as *mut i32).cast(),
                (&mut cs as *mut i32).cast(),
                (&mut hs as *mut i32).cast(),
            ];
            // SAFETY: Matches `moe_cache_tick_decide`.
            unsafe {
                ctx.launch(
                    "moe_cache_tick_decide",
                    fn_decide,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        {
            let mut pcmd = swap_cmd_ptr;
            let mut phg = host_g_ptr;
            let mut pvg = vram_g_ptr;
            let mut gb = g_exp_bytes;
            let mut phu = host_u_ptr;
            let mut pvu = vram_u_ptr;
            let mut ub = u_exp_bytes;
            let mut phd = host_d_ptr;
            let mut pvd = vram_d_ptr;
            let mut db = d_exp_bytes;
            let mut args: [*mut c_void; 10] = [
                (&mut pcmd as *mut CUdeviceptr).cast(),
                (&mut phg as *mut CUdeviceptr).cast(),
                (&mut pvg as *mut CUdeviceptr).cast(),
                (&mut gb as *mut usize).cast(),
                (&mut phu as *mut CUdeviceptr).cast(),
                (&mut pvu as *mut CUdeviceptr).cast(),
                (&mut ub as *mut usize).cast(),
                (&mut phd as *mut CUdeviceptr).cast(),
                (&mut pvd as *mut CUdeviceptr).cast(),
                (&mut db as *mut usize).cast(),
            ];
            let n_swap_cta = ctx.info().sm_count.clamp(64, 160) as u32;
            // SAFETY: Matches `moe_cache_exec_swap`.
            unsafe {
                ctx.launch(
                    "moe_cache_exec_swap",
                    fn_swap,
                    (n_swap_cta, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )
            }
        }
    }

    pub fn launch_moe_build_active_miss_list(
        &self,
        ctx: &CudaContext,
        exp_offs_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        miss_exp_ids_ptr: CUdeviceptr,
        stage_slot_of_exp_ptr: CUdeviceptr,
        out_n_miss_ptr: CUdeviceptr,
        n_expert: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_build_active_miss_list else {
            return Ok(());
        };
        let mut peo = exp_offs_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pmids = miss_exp_ids_ptr;
        let mut psso = stage_slot_of_exp_ptr;
        let mut pnm = out_n_miss_ptr;
        let mut c_nx = n_expert as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pmids as *mut CUdeviceptr).cast(),
            (&mut psso as *mut CUdeviceptr).cast(),
            (&mut pnm as *mut CUdeviceptr).cast(),
            (&mut c_nx as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_build_active_miss_list`.
        unsafe {
            ctx.launch(
                "moe_build_active_miss_list",
                func,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_stage_miss_wave(
        &self,
        ctx: &CudaContext,
        host_exps_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        miss_exp_ids_ptr: CUdeviceptr,
        d_n_miss_ptr: CUdeviceptr,
        stage_buf_ptr: CUdeviceptr,
        exp_bytes: usize,
        wave_id: usize,
        wave_slots: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_stage_miss_wave else {
            return Ok(());
        };
        if wave_slots == 0 {
            return Ok(());
        }
        let mut phe = host_exps_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pmids = miss_exp_ids_ptr;
        let mut pnm = d_n_miss_ptr;
        let mut pst = stage_buf_ptr;
        let mut eb = exp_bytes;
        let mut wid = wave_id as i32;
        let mut ws = wave_slots as i32;
        let mut args: [*mut c_void; 8] = [
            (&mut phe as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pmids as *mut CUdeviceptr).cast(),
            (&mut pnm as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut eb as *mut usize).cast(),
            (&mut wid as *mut i32).cast(),
            (&mut ws as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_stage_miss_wave`.
        unsafe {
            ctx.launch(
                "moe_stage_miss_wave",
                func,
                (wave_slots as u32, 4, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_moe_build_expert_buckets(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        n_ent: usize,
        n_expert: usize,
    ) -> Result<(), CudaError> {
        let mut pids = top_ids_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut c_ne = n_ent as i32;
        let mut c_nx = n_expert as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut c_ne as *mut i32).cast(),
            (&mut c_nx as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_build_expert_buckets_u32`.
        unsafe {
            ctx.launch(
                "moe_build_expert_buckets_u32",
                self.moe_build_expert_buckets_u32,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_build_expert_buckets_tiled(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        n_ent: usize,
        n_expert: usize,
        tile_n: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.moe_build_expert_buckets_tiled_u32 else {
            return self.launch_moe_build_expert_buckets(
                ctx,
                top_ids_ptr,
                exp_offs_ptr,
                tile_offs_ptr,
                sorted_ts_ptr,
                n_ent,
                n_expert,
            );
        };
        let mut pids = top_ids_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut c_ne = n_ent as i32;
        let mut c_nx = n_expert as i32;
        let mut c_tn = tile_n.max(1) as i32;
        let mut args: [*mut c_void; 7] = [
            (&mut pids as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut c_ne as *mut i32).cast(),
            (&mut c_nx as *mut i32).cast(),
            (&mut c_tn as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_build_expert_buckets_tiled_u32`.
        unsafe {
            ctx.launch(
                "moe_build_expert_buckets_tiled_u32",
                func,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_wmma_moe_grouped(
        &self,
        ctx: &CudaContext,
        w_exps_ptr: CUdeviceptr,
        vram_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        exp_scales_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_stride_bytes: usize,
        sub_offset_bytes: usize,
        n_expert: usize,
        slot_count: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
    ) -> Result<(), CudaError> {
        let n_ent = n_tok * slot_count;
        let max_tiles = (n_ent.div_ceil(16) + n_ent.min(n_expert)).max(1) as u32;
        let mut pw = w_exps_ptr;
        let mut pvc = vram_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut px = x_f32_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut pws = top_weights_ptr;
        let mut psc = exp_scales_ptr;
        let mut pout = out_ptr;
        let mut dt = dtype;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut rb = row_bytes;
        let mut es = exp_stride_bytes;
        let mut so = sub_offset_bytes;
        let mut nx = n_expert as i32;
        let mut sc = slot_count as i32;
        let mut xm = x_mode;
        let mut om = out_mode;
        let mut args: [*mut c_void; 20] = [
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut dt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut es as *mut usize).cast(),
            (&mut so as *mut usize).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut xm as *mut i32).cast(),
            (&mut om as *mut i32).cast(),
        ];
        // SAFETY: Matches `wmma_moe_grouped_f32`.
        unsafe {
            ctx.launch(
                "wmma_moe_grouped_f32",
                self.wmma_moe_grouped_f32,
                ((rows as u32).div_ceil(64), max_tiles, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_wmma_moe_grouped_filtered(
        &self,
        ctx: &CudaContext,
        w_exps_ptr: CUdeviceptr,
        vram_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        exp_scales_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_stride_bytes: usize,
        sub_offset_bytes: usize,
        n_expert: usize,
        slot_count: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        opt_n_miss_ptr: CUdeviceptr,
        filter_mode: i32,
        wave_id: usize,
        wave_slots: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.wmma_moe_grouped_filtered_f32 else {
            return self.launch_wmma_moe_grouped(
                ctx,
                w_exps_ptr,
                vram_cache_ptr,
                slot_of_exp_ptr,
                x_f32_ptr,
                exp_offs_ptr,
                tile_offs_ptr,
                sorted_ts_ptr,
                top_weights_ptr,
                exp_scales_ptr,
                out_ptr,
                dtype,
                rows,
                cols,
                row_bytes,
                exp_stride_bytes,
                sub_offset_bytes,
                n_expert,
                slot_count,
                n_tok,
                x_mode,
                out_mode,
            );
        };
        let n_ent = n_tok * slot_count;
        let max_tiles = (n_ent.div_ceil(16) + n_ent.min(n_expert)).max(1) as u32;
        let mut pw = w_exps_ptr;
        let mut pvc = vram_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut px = x_f32_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut pws = top_weights_ptr;
        let mut psc = exp_scales_ptr;
        let mut pout = out_ptr;
        let mut dt = dtype;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut rb = row_bytes;
        let mut es = exp_stride_bytes;
        let mut so = sub_offset_bytes;
        let mut nx = n_expert as i32;
        let mut sc = slot_count as i32;
        let mut xm = x_mode;
        let mut om = out_mode;
        let mut pnm = opt_n_miss_ptr;
        let mut fm = filter_mode;
        let mut wid = wave_id as i32;
        let mut ws = wave_slots as i32;
        let mut args: [*mut c_void; 24] = [
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut dt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut es as *mut usize).cast(),
            (&mut so as *mut usize).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut xm as *mut i32).cast(),
            (&mut om as *mut i32).cast(),
            (&mut pnm as *mut CUdeviceptr).cast(),
            (&mut fm as *mut i32).cast(),
            (&mut wid as *mut i32).cast(),
            (&mut ws as *mut i32).cast(),
        ];
        // SAFETY: Matches `wmma_moe_grouped_filtered_f32`.
        unsafe {
            ctx.launch(
                "wmma_moe_grouped_filtered_f32",
                func,
                ((rows as u32).div_ceil(64), max_tiles, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mmq_moe_grouped_q8_0(
        &self,
        ctx: &CudaContext,
        w_exps_ptr: CUdeviceptr,
        vram_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        xq_in_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        exp_scales_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_stride_bytes: usize,
        sub_offset_bytes: usize,
        n_expert: usize,
        slot_count: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        opt_n_miss_ptr: CUdeviceptr,
        filter_mode: i32,
        wave_id: usize,
        wave_slots: usize,
        tile_n: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.mmq_moe_grouped_q8_0_q8_1_f32 else {
            return Err(CudaError::DriverCall {
                call: "mmq_moe_grouped_q8_0_q8_1_f32",
                detail: "kernel unavailable in loaded PTX".to_string(),
            });
        };
        let tn = tile_n.max(1);
        let n_ent = n_tok * slot_count;
        let max_tiles = (n_ent.div_ceil(tn) + n_ent.min(n_expert)).max(1) as u32;
        let mut pw = w_exps_ptr;
        let mut pvc = vram_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pxq = xq_in_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut pws = top_weights_ptr;
        let mut psc = exp_scales_ptr;
        let mut pout = out_ptr;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut rb = row_bytes;
        let mut es = exp_stride_bytes;
        let mut so = sub_offset_bytes;
        let mut nx = n_expert as i32;
        let mut sc = slot_count as i32;
        let mut xm = x_mode;
        let mut om = out_mode;
        let mut pnm = opt_n_miss_ptr;
        let mut fm = filter_mode;
        let mut wid = wave_id as i32;
        let mut ws = wave_slots as i32;
        let mut c_tn = tn as i32;
        let mut args: [*mut c_void; 24] = [
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut es as *mut usize).cast(),
            (&mut so as *mut usize).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut xm as *mut i32).cast(),
            (&mut om as *mut i32).cast(),
            (&mut pnm as *mut CUdeviceptr).cast(),
            (&mut fm as *mut i32).cast(),
            (&mut wid as *mut i32).cast(),
            (&mut ws as *mut i32).cast(),
            (&mut c_tn as *mut i32).cast(),
        ];
        // SAFETY: Matches `mmq_moe_grouped_q8_0_q8_1_f32`.
        unsafe {
            ctx.launch(
                "mmq_moe_grouped_q8_0_q8_1_f32",
                func,
                ((rows as u32).div_ceil(64), max_tiles, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    /// `ADR-046` (`P3-2`): Native INT8 `dp4a` grouped MoE prefill for `Q4_K`/`Q5_K`/`Q6_K` (`dtype` = 12/13/14).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mmq_moe_grouped_kquant(
        &self,
        ctx: &CudaContext,
        w_exps_ptr: CUdeviceptr,
        vram_cache_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        xq_in_ptr: CUdeviceptr,
        exp_offs_ptr: CUdeviceptr,
        tile_offs_ptr: CUdeviceptr,
        sorted_ts_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        exp_scales_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_stride_bytes: usize,
        sub_offset_bytes: usize,
        n_expert: usize,
        slot_count: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        opt_n_miss_ptr: CUdeviceptr,
        filter_mode: i32,
        wave_id: usize,
        wave_slots: usize,
        tile_n: usize,
    ) -> Result<(), CudaError> {
        let Some(func) = self.mmq_moe_grouped_kquant_q8_1_f32 else {
            return Err(CudaError::DriverCall {
                call: "mmq_moe_grouped_kquant_q8_1_f32",
                detail: "kernel unavailable in loaded PTX".to_string(),
            });
        };
        let tn = tile_n.max(1);
        let n_ent = n_tok * slot_count;
        let max_tiles = (n_ent.div_ceil(tn) + n_ent.min(n_expert)).max(1) as u32;
        let mut pw = w_exps_ptr;
        let mut pvc = vram_cache_ptr;
        let mut pso = slot_of_exp_ptr;
        let mut pxq = xq_in_ptr;
        let mut peo = exp_offs_ptr;
        let mut pto = tile_offs_ptr;
        let mut pst = sorted_ts_ptr;
        let mut pws = top_weights_ptr;
        let mut psc = exp_scales_ptr;
        let mut pout = out_ptr;
        let mut dt = dtype;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut rb = row_bytes;
        let mut es = exp_stride_bytes;
        let mut so = sub_offset_bytes;
        let mut nx = n_expert as i32;
        let mut sc = slot_count as i32;
        let mut xm = x_mode;
        let mut om = out_mode;
        let mut pnm = opt_n_miss_ptr;
        let mut fm = filter_mode;
        let mut wid = wave_id as i32;
        let mut ws = wave_slots as i32;
        let mut c_tn = tn as i32;
        let mut args: [*mut c_void; 25] = [
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pvc as *mut CUdeviceptr).cast(),
            (&mut pso as *mut CUdeviceptr).cast(),
            (&mut pxq as *mut CUdeviceptr).cast(),
            (&mut peo as *mut CUdeviceptr).cast(),
            (&mut pto as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pout as *mut CUdeviceptr).cast(),
            (&mut dt as *mut i32).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut rb as *mut usize).cast(),
            (&mut es as *mut usize).cast(),
            (&mut so as *mut usize).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut sc as *mut i32).cast(),
            (&mut xm as *mut i32).cast(),
            (&mut om as *mut i32).cast(),
            (&mut pnm as *mut CUdeviceptr).cast(),
            (&mut fm as *mut i32).cast(),
            (&mut wid as *mut i32).cast(),
            (&mut ws as *mut i32).cast(),
            (&mut c_tn as *mut i32).cast(),
        ];
        // SAFETY: Matches `mmq_moe_grouped_kquant_q8_1_f32` (`BM = 8` rows/CTA = 2 rows/warp).
        unsafe {
            ctx.launch(
                "mmq_moe_grouped_kquant_q8_1_f32",
                func,
                ((rows as u32).div_ceil(8), max_tiles, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    /// Launches the 4-stage register-resident multi-token GDN pass (`0-ULP` bit-exact to `n_tok` single steps!).
    /// `gate_mode`: `0` = SiLU (`Qwen3.5/3.6`), `1` = Sigmoid (`Qwen3.8`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gdn_multi_step(
        &self,
        ctx: &CudaContext,
        qkv_ptr: CUdeviceptr,
        z_ptr: CUdeviceptr,
        alpha_ptr: CUdeviceptr,
        beta_ptr: CUdeviceptr,
        conv_hist_in_ptr: CUdeviceptr,
        conv_hist_out_ptr: CUdeviceptr,
        opt_conv_snap_ptr: CUdeviceptr,
        conv_w_ptr: CUdeviceptr,
        ssm_a_ptr: CUdeviceptr,
        ssm_dt_bias_ptr: CUdeviceptr,
        ssm_norm_ptr: CUdeviceptr,
        state_in_ptr: CUdeviceptr,
        state_out_ptr: CUdeviceptr,
        opt_state_snap_ptr: CUdeviceptr,
        q_scratch_ptr: CUdeviceptr,
        k_scratch_ptr: CUdeviceptr,
        v_scratch_ptr: CUdeviceptr,
        g_scratch_ptr: CUdeviceptr,
        beta_act_scratch_ptr: CUdeviceptr,
        opt_y_out_ptr: CUdeviceptr,
        conv_dim: usize,
        d_conv: usize,
        hk: usize,
        hv: usize,
        s_dim: usize,
        dv_dim: usize,
        rms_eps: f32,
        gate_mode: i32,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let k_dim = hk * s_dim;
        {
            let mut pqkv = qkv_ptr;
            let mut phin = conv_hist_in_ptr;
            let mut phout = conv_hist_out_ptr;
            let mut psnap = opt_conv_snap_ptr;
            let mut pcw = conv_w_ptr;
            let mut pq = q_scratch_ptr;
            let mut pk = k_scratch_ptr;
            let mut pv = v_scratch_ptr;
            let mut cd = conv_dim as i32;
            let mut dc = d_conv as i32;
            let mut kd = k_dim as i32;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 12] = [
                (&mut pqkv as *mut CUdeviceptr).cast(),
                (&mut phin as *mut CUdeviceptr).cast(),
                (&mut phout as *mut CUdeviceptr).cast(),
                (&mut psnap as *mut CUdeviceptr).cast(),
                (&mut pcw as *mut CUdeviceptr).cast(),
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut pk as *mut CUdeviceptr).cast(),
                (&mut pv as *mut CUdeviceptr).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut dc as *mut i32).cast(),
                (&mut kd as *mut i32).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_conv1d_silu_split_batch_f32`.
            unsafe {
                ctx.launch(
                    "gdn_conv1d_silu_split_batch_f32",
                    self.gdn_conv1d_silu_split_batch_f32,
                    ((conv_dim as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        {
            let mut pq = q_scratch_ptr;
            let mut pk = k_scratch_ptr;
            let mut pa = alpha_ptr;
            let mut pb = beta_ptr;
            let mut psa = ssm_a_ptr;
            let mut pdb = ssm_dt_bias_ptr;
            let mut pg = g_scratch_ptr;
            let mut pbo = beta_act_scratch_ptr;
            let mut chk = hk as i32;
            let mut chv = hv as i32;
            let mut csd = s_dim as i32;
            let mut eps = rms_eps;
            let mut args: [*mut c_void; 12] = [
                (&mut pq as *mut CUdeviceptr).cast(),
                (&mut pk as *mut CUdeviceptr).cast(),
                (&mut pa as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut psa as *mut CUdeviceptr).cast(),
                (&mut pdb as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbo as *mut CUdeviceptr).cast(),
                (&mut chk as *mut i32).cast(),
                (&mut chv as *mut i32).cast(),
                (&mut csd as *mut i32).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            // SAFETY: Matches `gdn_l2_gates_batch_f32`.
            unsafe {
                ctx.launch(
                    "gdn_l2_gates_batch_f32",
                    self.gdn_l2_gates_batch_f32,
                    ((hk + 1) as u32, n_tok as u32, 1),
                    (32, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        {
            let mut pst_in = state_in_ptr;
            let mut pst_out = state_out_ptr;
            let mut pst_snap = opt_state_snap_ptr;
            let mut pq = q_scratch_ptr;
            let mut pk = k_scratch_ptr;
            let mut pv = v_scratch_ptr;
            let mut pg = g_scratch_ptr;
            let mut pb = beta_act_scratch_ptr;
            let mut py = opt_y_out_ptr;
            let mut chk = hk as i32;
            let mut chv = hv as i32;
            let mut csd = s_dim as i32;
            let mut cdv = dv_dim as i32;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 14] = [
                (&mut pst_in as *mut CUdeviceptr).cast(),
                (&mut pst_out as *mut CUdeviceptr).cast(),
                (&mut pst_snap as *mut CUdeviceptr).cast(),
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
                (&mut nt as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_recurrence_batch_f32` (ADR-042 16-col 64B-coalesced).
            unsafe {
                ctx.launch(
                    "gdn_recurrence_batch_f32",
                    self.gdn_recurrence_batch_f32,
                    (hv as u32, (dv_dim as u32).div_ceil(16), 1),
                    (32, 8, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        if opt_y_out_ptr != 0 {
            let mut py = opt_y_out_ptr;
            let mut pz = z_ptr;
            let mut pnw = ssm_norm_ptr;
            let mut chv = hv as i32;
            let mut cdv = dv_dim as i32;
            let mut eps = rms_eps;
            let mut gm = gate_mode;
            let mut args: [*mut c_void; 7] = [
                (&mut py as *mut CUdeviceptr).cast(),
                (&mut pz as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut chv as *mut i32).cast(),
                (&mut cdv as *mut i32).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut gm as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_rms_norm_gated_rows_f32`.
            unsafe {
                ctx.launch(
                    "gdn_rms_norm_gated_rows_f32",
                    self.gdn_rms_norm_gated_rows_f32,
                    (hv as u32, n_tok as u32, 1),
                    (32, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    /// Dispatches transposed backward GEMM `dx[n_tok, w.cols] = (accum ? dx : 0) + dy[n_tok, w.rows] @ w`:
    /// - For `n_tok >= 16`, `cc >= 7.0`, `w.cols % 32 == 0`, and `!force_fp32`: runs `row_ldexp_scale_f32`
    ///   (`scales_ptr` / `inv_scales_ptr`, each `[n_tok]` floats) + `wmma_gemm_bwd_transposed_f32` on Tensor Cores;
    /// - Otherwise: runs exact FP32 shared-memory tiled `gemm_bwd_transposed_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_linear_bwd_transposed(
        &self,
        ctx: &CudaContext,
        w: &CudaMat,
        dy_ptr: CUdeviceptr,
        dx_ptr: CUdeviceptr,
        scales_ptr: CUdeviceptr,
        inv_scales_ptr: CUdeviceptr,
        n_tok: usize,
        accum: bool,
        force_fp32: bool,
    ) -> Result<(), CudaError> {
        if n_tok == 0 || w.cols == 0 {
            return Ok(());
        }
        if w.rows == 0 {
            if !accum {
                // Zero `dx[n_tok, w.cols]` when `rows == 0` and not accumulating.
                let mut p_dx = dx_ptr;
                let mut zero_scale = 0.0f32;
                let mut n_elem = (n_tok * w.cols) as i32;
                let mut args: [*mut c_void; 3] = [
                    (&mut p_dx as *mut CUdeviceptr).cast(),
                    (&mut zero_scale as *mut f32).cast(),
                    (&mut n_elem as *mut i32).cast(),
                ];
                // SAFETY: Matches `scale_inplace_f32(float*, float, int)`.
                unsafe {
                    ctx.launch(
                        "scale_inplace_f32",
                        self.scale_inplace_f32,
                        ((n_elem as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            return Ok(());
        }

        let tag = dtype_cuda_tag(w.dtype)?;
        let use_tiled_fast = !force_fp32 && n_tok >= 16 && w.cols.is_multiple_of(32);

        if use_tiled_fast && !ctx.info().has_hardware_wmma() {
            let mut p_w = w.ptr();
            let mut p_dy = dy_ptr;
            let mut p_dx = dx_ptr;
            let mut c_tag = tag;
            let mut c_rows = w.rows as i32;
            let mut c_cols = w.cols as i32;
            let mut c_rb = w.row_bytes;
            let mut c_ntok = n_tok as i32;
            let mut c_acc = i32::from(accum);
            let mut args: [*mut c_void; 9] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_dy as *mut CUdeviceptr).cast(),
                (&mut p_dx as *mut CUdeviceptr).cast(),
                (&mut c_tag as *mut i32).cast(),
                (&mut c_rows as *mut i32).cast(),
                (&mut c_cols as *mut i32).cast(),
                (&mut c_rb as *mut usize).cast(),
                (&mut c_ntok as *mut i32).cast(),
                (&mut c_acc as *mut i32).cast(),
            ];
            // SAFETY: Matches `gemm_bwd_transposed_reg32x64_f32`.
            return unsafe {
                ctx.launch(
                    "gemm_bwd_transposed_reg32x64_f32",
                    self.gemm_bwd_transposed_reg32x64_f32,
                    ((w.cols as u32).div_ceil(32), (n_tok as u32).div_ceil(64), 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
            };
        }

        let use_wmma =
            use_tiled_fast && ctx.info().has_fp16_wmma() && scales_ptr != 0 && inv_scales_ptr != 0;

        if use_wmma {
            let mut p_dy_s = dy_ptr;
            let mut p_sc = scales_ptr;
            let mut p_isc = inv_scales_ptr;
            let mut c_rows_s = w.rows as i32;
            let mut c_ntok_s = n_tok as i32;
            let mut s_args: [*mut c_void; 5] = [
                (&mut p_dy_s as *mut CUdeviceptr).cast(),
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut p_isc as *mut CUdeviceptr).cast(),
                (&mut c_rows_s as *mut i32).cast(),
                (&mut c_ntok_s as *mut i32).cast(),
            ];
            // SAFETY: Matches `row_ldexp_scale_f32(const float*, float*, float*, int, int)`.
            unsafe {
                ctx.launch(
                    "row_ldexp_scale_f32",
                    self.row_ldexp_scale_f32,
                    (n_tok as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut s_args,
                )?;
            }

            let mut p_w = w.ptr();
            let mut p_dy = dy_ptr;
            let mut p_sc2 = scales_ptr;
            let mut p_isc2 = inv_scales_ptr;
            let mut p_dx = dx_ptr;
            let mut c_tag = tag;
            let mut c_rows = w.rows as i32;
            let mut c_cols = w.cols as i32;
            let mut c_rb = w.row_bytes;
            let mut c_ntok = n_tok as i32;
            let mut c_acc = i32::from(accum);
            let mut args: [*mut c_void; 11] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_dy as *mut CUdeviceptr).cast(),
                (&mut p_sc2 as *mut CUdeviceptr).cast(),
                (&mut p_isc2 as *mut CUdeviceptr).cast(),
                (&mut p_dx as *mut CUdeviceptr).cast(),
                (&mut c_tag as *mut i32).cast(),
                (&mut c_rows as *mut i32).cast(),
                (&mut c_cols as *mut i32).cast(),
                (&mut c_rb as *mut usize).cast(),
                (&mut c_ntok as *mut i32).cast(),
                (&mut c_acc as *mut i32).cast(),
            ];
            // SAFETY: Matches `wmma_gemm_bwd_transposed_f32`.
            return unsafe {
                ctx.launch(
                    "wmma_gemm_bwd_transposed_f32",
                    self.wmma_gemm_bwd_transposed_f32,
                    ((w.cols as u32).div_ceil(32), (n_tok as u32).div_ceil(64), 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
            };
        }

        let mut p_w = w.ptr();
        let mut p_dy = dy_ptr;
        let mut p_dx = dx_ptr;
        let mut c_tag = tag;
        let mut c_rows = w.rows as i32;
        let mut c_cols = w.cols as i32;
        let mut c_rb = w.row_bytes;
        let mut c_ntok = n_tok as i32;
        let mut c_acc = i32::from(accum);
        let mut args: [*mut c_void; 9] = [
            (&mut p_w as *mut CUdeviceptr).cast(),
            (&mut p_dy as *mut CUdeviceptr).cast(),
            (&mut p_dx as *mut CUdeviceptr).cast(),
            (&mut c_tag as *mut i32).cast(),
            (&mut c_rows as *mut i32).cast(),
            (&mut c_cols as *mut i32).cast(),
            (&mut c_rb as *mut usize).cast(),
            (&mut c_ntok as *mut i32).cast(),
            (&mut c_acc as *mut i32).cast(),
        ];
        // SAFETY: Matches `gemm_bwd_transposed_f32`.
        unsafe {
            ctx.launch(
                "gemm_bwd_transposed_f32",
                self.gemm_bwd_transposed_f32,
                ((w.cols as u32).div_ceil(32), (n_tok as u32).div_ceil(16), 1),
                (32, 4, 1),
                0,
                &mut args,
            )
        }
    }

    #[inline]
    pub fn has_hybrid_cpu_miss(&self) -> bool {
        self.moe_hybrid_dispatch_decode.is_some()
            && self.moe_hybrid_collect_slots_f32.is_some()
            && self.moe_hybrid_mark_step_done.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_hybrid_dispatch_decode(
        &self,
        ctx: &CudaContext,
        top_ids_ptr: CUdeviceptr,
        top_weights_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        ffn_in_ptr: CUdeviceptr,
        out_gpu_top_ids_ptr: CUdeviceptr,
        mb_ptr: CUdeviceptr,
        d_seq_ptr: CUdeviceptr,
        d_active_seq_ptr: CUdeviceptr,
        layer_idx: usize,
        rows_slots: usize,
        n_tok: usize,
        ku: usize,
        d: usize,
        host_lim: i32,
    ) -> Result<(), CudaError> {
        let Some(f) = self.moe_hybrid_dispatch_decode else {
            return Ok(());
        };
        let mut p_ids = top_ids_ptr;
        let mut p_ws = top_weights_ptr;
        let mut p_soe = slot_of_exp_ptr;
        let mut p_in = ffn_in_ptr;
        let mut p_gids = out_gpu_top_ids_ptr;
        let mut p_mb = mb_ptr;
        let mut p_seq = d_seq_ptr;
        let mut p_act = d_active_seq_ptr;
        let mut c_li = layer_idx as i32;
        let mut c_rs = rows_slots as i32;
        let mut c_nt = n_tok as i32;
        let mut c_ku = ku as i32;
        let mut c_d = d as i32;
        let mut c_hl = host_lim;
        let mut args: [*mut c_void; 14] = [
            (&mut p_ids as *mut CUdeviceptr).cast(),
            (&mut p_ws as *mut CUdeviceptr).cast(),
            (&mut p_soe as *mut CUdeviceptr).cast(),
            (&mut p_in as *mut CUdeviceptr).cast(),
            (&mut p_gids as *mut CUdeviceptr).cast(),
            (&mut p_mb as *mut CUdeviceptr).cast(),
            (&mut p_seq as *mut CUdeviceptr).cast(),
            (&mut p_act as *mut CUdeviceptr).cast(),
            (&mut c_li as *mut i32).cast(),
            (&mut c_rs as *mut i32).cast(),
            (&mut c_nt as *mut i32).cast(),
            (&mut c_ku as *mut i32).cast(),
            (&mut c_d as *mut i32).cast(),
            (&mut c_hl as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_hybrid_dispatch_decode` parameter layout in `cuda_ops.cu`.
        unsafe {
            ctx.launch(
                "moe_hybrid_dispatch_decode",
                f,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_moe_hybrid_collect_slots(
        &self,
        ctx: &CudaContext,
        mb_ptr: CUdeviceptr,
        cpu_out_off_bytes: usize,
        d_active_seq_ptr: CUdeviceptr,
        slot_outs_ptr: CUdeviceptr,
        d: usize,
    ) -> Result<(), CudaError> {
        let Some(f) = self.moe_hybrid_collect_slots_f32 else {
            return Ok(());
        };
        let mut p_mb = mb_ptr;
        let mut c_off = cpu_out_off_bytes;
        let mut p_act = d_active_seq_ptr;
        let mut p_out = slot_outs_ptr;
        let mut c_d = d as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut p_mb as *mut CUdeviceptr).cast(),
            (&mut c_off as *mut usize).cast(),
            (&mut p_act as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut c_d as *mut i32).cast(),
        ];
        // SAFETY: Matches `moe_hybrid_collect_slots_f32` parameter layout in `cuda_ops.cu`.
        unsafe {
            ctx.launch(
                "moe_hybrid_collect_slots_f32",
                f,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    pub fn launch_moe_hybrid_mark_step_done(
        &self,
        ctx: &CudaContext,
        mb_ptr: CUdeviceptr,
        d_step_seq_ptr: CUdeviceptr,
    ) -> Result<(), CudaError> {
        let Some(f) = self.moe_hybrid_mark_step_done else {
            return Ok(());
        };
        let mut p_mb = mb_ptr;
        let mut p_sseq = d_step_seq_ptr;
        let mut args: [*mut c_void; 2] = [
            (&mut p_mb as *mut CUdeviceptr).cast(),
            (&mut p_sseq as *mut CUdeviceptr).cast(),
        ];
        // SAFETY: Matches `moe_hybrid_mark_step_done` parameter layout in `cuda_ops.cu`.
        unsafe {
            ctx.launch(
                "moe_hybrid_mark_step_done",
                f,
                (1, 1, 1),
                (1, 1, 1),
                0,
                &mut args,
            )
        }
    }
}
