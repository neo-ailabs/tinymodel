//! NVIDIA CUDA GPU forward & transposed-backward quantized GEMM accelerator (`ADR-029` `D0`)
//! for `tinymodel finetune --cuda` across Turing (`sm_75`), Ampere, Ada, Hopper, and Blackwell GPUs.
//!
//! Pre-allocates reusable device activation/gradient/Q8_1/scale buffers so **zero heap or device
//! allocations** occur in the microbatch hot path (`AGENTS.md` Rule #4). Caches frozen quantized
//! weight matrices in VRAM while free VRAM exceeds a 512 MiB safety reserve, and transparently
//! streams any overflow matrices through a single reusable device staging buffer so even 7B–8B
//! models execute 100% of their linear GEMMs on an 8 GB GPU without OOM.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use tm_core::{DType, QK4_0, dequantize_row_bytes};
use tm_gguf::GgufFile;

use crate::CudaError;
use crate::driver::{CudaBuffer, CudaContext};
use crate::kernels::{BLOCK_Q8_1_BYTES, CudaKernels, CudaMat, dtype_cuda_tag};

/// Default minimum MAC count (`n_tok * rows * cols`) to amortize PCIe H2D/D2H + stream sync.
pub const DEFAULT_CUDA_MIN_MACS: usize = 2_097_152;

/// Safety VRAM headroom (`512 MiB`) preserved when permanently caching weight matrices in VRAM.
const DEFAULT_VRAM_RESERVE_BYTES: usize = 512 * 1024 * 1024;

enum CachedCudaWeight {
    /// Resident permanently in GPU VRAM.
    Vram(CudaMat),
    /// Exceeded permanent VRAM cache budget; streamed from GGUF mmap (or owned normalized bytes)
    /// into `staging_w_buf` on demand so Tensor Cores still accelerate every layer without OOM.
    HostStaging {
        owned_norm: Option<Vec<u8>>,
        lookup_name: String,
        dtype: DType,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
    /// Unsupported / non-2D tensor; fall back to CPU.
    Unsupported,
}

/// Normalizes a 2D `[rows, cols]` GGUF weight slice into a native CUDA `dtype` (`cuda_ops.cu`).
///
/// - All 15 native CUDA dtypes (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q2_0`,
///   `Q3K`, `Q4K`, `Q5K`, `Q6K`, `Iq4Nl`, `Iq4Xs`, `NvFp4`): zero-copy borrowed slice!
/// - `Q4_0x4` (M3 offline 4-row interleaved `Q4_0`): 0-ULP lossless byte uninterleave to `Q4_0`.
/// - `TQ2_0` / `Iq2Xxs` / `Iq3Xxs`: one-time dequantization to `F32`.
fn normalize_cuda_mat_bytes<'a>(
    dtype: DType,
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
) -> Result<(DType, Cow<'a, [u8]>, usize), CudaError> {
    if dtype_cuda_tag(dtype).is_ok() {
        if rows == 0 {
            return Ok((dtype, Cow::Borrowed(&[]), 0));
        }
        if !bytes.len().is_multiple_of(rows) {
            return Err(CudaError::InvalidDimensions(format!(
                "CUDA weight {dtype:?} {rows}x{cols} byte_len {} not divisible by rows",
                bytes.len()
            )));
        }
        let row_bytes = bytes.len() / rows;
        return Ok((dtype, Cow::Borrowed(bytes), row_bytes));
    }

    if dtype == DType::Q4_0x4 {
        if !rows.is_multiple_of(4) || !cols.is_multiple_of(QK4_0) {
            return Err(CudaError::InvalidDimensions(format!(
                "Q4_0x4 matrix {rows}x{cols} must have rows%4==0 and cols%32==0"
            )));
        }
        let cols_blocks = cols / QK4_0;
        let row_stride = cols_blocks * 18;
        let mut dst = vec![0u8; rows * row_stride];
        for rg in 0..(rows / 4) {
            let src_g = &bytes[rg * cols_blocks * 72..(rg + 1) * cols_blocks * 72];
            for ib in 0..cols_blocks {
                let sb = &src_g[ib * 72..(ib + 1) * 72];
                let off0 = (rg * 4) * row_stride + ib * 18;
                let off1 = (rg * 4 + 1) * row_stride + ib * 18;
                let off2 = (rg * 4 + 2) * row_stride + ib * 18;
                let off3 = (rg * 4 + 3) * row_stride + ib * 18;
                dst[off0..off0 + 2].copy_from_slice(&sb[0..2]);
                dst[off0 + 2..off0 + 10].copy_from_slice(&sb[8..16]);
                dst[off0 + 10..off0 + 18].copy_from_slice(&sb[24..32]);

                dst[off1..off1 + 2].copy_from_slice(&sb[2..4]);
                dst[off1 + 2..off1 + 10].copy_from_slice(&sb[16..24]);
                dst[off1 + 10..off1 + 18].copy_from_slice(&sb[32..40]);

                dst[off2..off2 + 2].copy_from_slice(&sb[4..6]);
                dst[off2 + 2..off2 + 10].copy_from_slice(&sb[40..48]);
                dst[off2 + 10..off2 + 18].copy_from_slice(&sb[56..64]);

                dst[off3..off3 + 2].copy_from_slice(&sb[6..8]);
                dst[off3 + 2..off3 + 10].copy_from_slice(&sb[48..56]);
                dst[off3 + 10..off3 + 18].copy_from_slice(&sb[64..72]);
            }
        }
        return Ok((DType::Q4_0, Cow::Owned(dst), row_stride));
    }

    if matches!(dtype, DType::TQ2_0 | DType::Iq2Xxs | DType::Iq3Xxs)
        && rows > 0
        && bytes.len().is_multiple_of(rows)
    {
        let row_bytes_in = bytes.len() / rows;
        let mut f32_vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_row_bytes(
                dtype,
                &bytes[r * row_bytes_in..(r + 1) * row_bytes_in],
                &mut f32_vals[r * cols..(r + 1) * cols],
            );
        }
        let out_bytes: Vec<u8> = f32_vals.into_iter().flat_map(f32::to_le_bytes).collect();
        return Ok((DType::F32, Cow::Owned(out_bytes), cols * 4));
    }

    Err(CudaError::UnsupportedDType(dtype))
}

/// NVIDIA CUDA GPU quantized GEMM accelerator for QLoRA fine-tuning (`ADR-029`).
pub struct CudaGpuAccel {
    ctx: CudaContext,
    kernels: CudaKernels,
    mats: HashMap<String, CachedCudaWeight>,
    staging_w_buf: Option<Arc<CudaBuffer>>,
    in_buf: CudaBuffer,
    out_buf: CudaBuffer,
    xq_buf: CudaBuffer,
    scales_buf: CudaBuffer,
    inv_scales_buf: CudaBuffer,
    min_macs: usize,
    vram_reserve_bytes: usize,
    vram_cached_bytes: usize,
    staged_mat_count: usize,
    force_fp32_bwd: bool,
    gguf: Arc<GgufFile>,
}

impl CudaGpuAccel {
    pub fn from_gguf(gguf: Arc<GgufFile>, max_seq: usize) -> Result<Self, CudaError> {
        Self::from_gguf_with_context(CudaContext::new(None)?, gguf, max_seq)
    }

    pub fn from_gguf_with_context(
        ctx: CudaContext,
        gguf: Arc<GgufFile>,
        max_seq: usize,
    ) -> Result<Self, CudaError> {
        let kernels = CudaKernels::load(&ctx)?;
        let mut max_dim = 4096usize;
        for tname in gguf.tensor_names() {
            if let Some(info) = gguf.tensor_info(tname)
                && info.dims.len() == 2
            {
                max_dim = max_dim.max(info.dims[0]).max(info.dims[1]);
            }
        }
        let seq_cap = max_seq.max(16);
        let act_bytes = (seq_cap * max_dim.max(1) * 4).max(64);
        let xq_bytes = (seq_cap * max_dim.div_ceil(32) * BLOCK_Q8_1_BYTES).max(64);
        let scale_bytes = (seq_cap * 4).max(64);

        let in_buf = ctx.alloc_uninit(act_bytes)?;
        let out_buf = ctx.alloc_uninit(act_bytes)?;
        let xq_buf = ctx.alloc_uninit(xq_bytes)?;
        let scales_buf = ctx.alloc_uninit(scale_bytes)?;
        let inv_scales_buf = ctx.alloc_uninit(scale_bytes)?;

        Ok(Self {
            ctx,
            kernels,
            mats: HashMap::new(),
            staging_w_buf: None,
            in_buf,
            out_buf,
            xq_buf,
            scales_buf,
            inv_scales_buf,
            min_macs: DEFAULT_CUDA_MIN_MACS,
            vram_reserve_bytes: DEFAULT_VRAM_RESERVE_BYTES,
            vram_cached_bytes: 0,
            staged_mat_count: 0,
            force_fp32_bwd: false,
            gguf,
        })
    }

    pub fn with_min_macs(mut self, min_macs: usize) -> Self {
        self.min_macs = min_macs;
        self
    }

    pub fn with_vram_reserve_bytes(mut self, reserve_bytes: usize) -> Self {
        self.vram_reserve_bytes = reserve_bytes;
        self
    }

    pub fn with_force_fp32_bwd(mut self, force_fp32: bool) -> Self {
        self.force_fp32_bwd = force_fp32;
        self
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info().name
    }

    pub fn vram_cached_bytes(&self) -> usize {
        self.vram_cached_bytes
    }

    pub fn staged_mat_count(&self) -> usize {
        self.staged_mat_count
    }

    fn ensure_scratch(
        &mut self,
        in_bytes: usize,
        out_bytes: usize,
        n_tok: usize,
        cols: usize,
    ) -> bool {
        if self.in_buf.byte_len() < in_bytes {
            let Ok(b) = self.ctx.alloc_uninit(in_bytes) else {
                return false;
            };
            self.in_buf = b;
        }
        if self.out_buf.byte_len() < out_bytes {
            let Ok(b) = self.ctx.alloc_uninit(out_bytes) else {
                return false;
            };
            self.out_buf = b;
        }
        let xq_need = n_tok
            .saturating_mul(cols.div_ceil(32))
            .saturating_mul(BLOCK_Q8_1_BYTES);
        if xq_need > self.xq_buf.byte_len() {
            let Ok(b) = self.ctx.alloc_uninit(xq_need) else {
                return false;
            };
            self.xq_buf = b;
        }
        let sc_need = n_tok.saturating_mul(4);
        if sc_need > self.scales_buf.byte_len() {
            let Ok(b1) = self.ctx.alloc_uninit(sc_need) else {
                return false;
            };
            let Ok(b2) = self.ctx.alloc_uninit(sc_need) else {
                return false;
            };
            self.scales_buf = b1;
            self.inv_scales_buf = b2;
        }
        true
    }

    fn resolve_mat(&mut self, tensor_name: &str, rows: usize, cols: usize) -> Option<CudaMat> {
        if !self.mats.contains_key(tensor_name) {
            let lookup = if tensor_name == "output.weight"
                && self.gguf.tensor_info("output.weight").is_none()
            {
                "token_embd.weight"
            } else {
                tensor_name
            };
            let entry = (|| -> CachedCudaWeight {
                let Ok((info, raw_bytes)) = self.gguf.tensor_bytes(lookup, "cuda_accel") else {
                    return CachedCudaWeight::Unsupported;
                };
                if info.dims.len() != 2 || info.dims[0] != cols || info.dims[1] != rows {
                    return CachedCudaWeight::Unsupported;
                }
                let Ok((eff_dt, norm_bytes, row_bytes)) =
                    normalize_cuda_mat_bytes(info.dtype, raw_bytes, rows, cols)
                else {
                    return CachedCudaWeight::Unsupported;
                };
                let byte_len = norm_bytes.len();
                let can_cache_vram = self
                    .ctx
                    .mem_info()
                    .map(|(free, _)| free > byte_len.saturating_add(self.vram_reserve_bytes))
                    .unwrap_or(false);

                if can_cache_vram && let Ok(buf) = self.ctx.alloc_from_bytes(&norm_bytes) {
                    self.vram_cached_bytes += byte_len;
                    return CachedCudaWeight::Vram(CudaMat {
                        buf: Arc::new(buf),
                        offset: 0,
                        dtype: eff_dt,
                        rows,
                        cols,
                        row_bytes,
                    });
                }

                self.staged_mat_count += 1;
                CachedCudaWeight::HostStaging {
                    owned_norm: match norm_bytes {
                        Cow::Borrowed(_) => None,
                        Cow::Owned(v) => Some(v),
                    },
                    lookup_name: lookup.to_string(),
                    dtype: eff_dt,
                    rows,
                    cols,
                    row_bytes,
                }
            })();
            self.mats.insert(tensor_name.to_string(), entry);
        }

        match self.mats.get(tensor_name)? {
            CachedCudaWeight::Vram(m) if m.rows == rows && m.cols == cols => Some(m.clone()),
            CachedCudaWeight::HostStaging {
                owned_norm,
                lookup_name,
                dtype,
                rows: m_rows,
                cols: m_cols,
                row_bytes,
            } if *m_rows == rows && *m_cols == cols => {
                let eff_dt = *dtype;
                let rb = *row_bytes;
                let src_slice: &[u8] = if let Some(owned) = owned_norm {
                    owned.as_slice()
                } else {
                    let (_info, raw) = self.gguf.tensor_bytes(lookup_name, "cuda_accel").ok()?;
                    raw
                };
                let need = src_slice.len().max(16);
                let need_realloc = self
                    .staging_w_buf
                    .as_ref()
                    .is_none_or(|b| b.byte_len() < need);
                if need_realloc {
                    self.staging_w_buf = None;
                    let buf = self.ctx.alloc_uninit(need).ok()?;
                    self.staging_w_buf = Some(Arc::new(buf));
                }
                let st_buf = self.staging_w_buf.as_ref()?.clone();
                st_buf.copy_from_bytes(src_slice).ok()?;
                Some(CudaMat {
                    buf: st_buf,
                    offset: 0,
                    dtype: eff_dt,
                    rows,
                    cols,
                    row_bytes: rb,
                })
            }
            _ => None,
        }
    }

    /// Forward `y[n_tok, rows] = x[n_tok, cols] @ W[rows, cols]^T` on CUDA GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_fwd(
        &mut self,
        tensor_name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        y: &mut [f32],
        n_tok: usize,
    ) -> bool {
        if n_tok == 0 || rows == 0 || cols == 0 || n_tok * rows * cols < self.min_macs {
            return false;
        }
        if x.len() < n_tok * cols || y.len() < n_tok * rows {
            return false;
        }
        let in_bytes = n_tok * cols * 4;
        let out_bytes = n_tok * rows * 4;
        if !self.ensure_scratch(in_bytes, out_bytes, n_tok, cols) {
            return false;
        }
        let Some(mat) = self.resolve_mat(tensor_name, rows, cols) else {
            return false;
        };
        if self.in_buf.copy_from_f32(&x[..n_tok * cols]).is_err() {
            return false;
        }
        if self
            .kernels
            .launch_linear(
                &self.ctx,
                &mat,
                self.in_buf.device_ptr(),
                self.xq_buf.device_ptr(),
                false,
                self.out_buf.device_ptr(),
                n_tok,
                false,
            )
            .is_err()
        {
            return false;
        }
        self.out_buf.copy_to_f32(&mut y[..n_tok * rows]).is_ok()
    }

    /// Transposed backward `dx[n_tok, cols] = (accum ? dx : 0) + dy[n_tok, rows] @ W[rows, cols]`
    /// on CUDA GPU!
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bwd_transposed(
        &mut self,
        tensor_name: &str,
        rows: usize,
        cols: usize,
        dy: &[f32],
        dx: &mut [f32],
        n_tok: usize,
        accum: bool,
    ) -> bool {
        if n_tok == 0 || rows == 0 || cols == 0 || n_tok * rows * cols < self.min_macs {
            return false;
        }
        if dy.len() < n_tok * rows || dx.len() < n_tok * cols {
            return false;
        }
        let in_bytes = n_tok * rows * 4;
        let out_bytes = n_tok * cols * 4;
        if !self.ensure_scratch(in_bytes, out_bytes, n_tok, cols) {
            return false;
        }
        let Some(mat) = self.resolve_mat(tensor_name, rows, cols) else {
            return false;
        };
        if self.in_buf.copy_from_f32(&dy[..n_tok * rows]).is_err() {
            return false;
        }
        if accum && self.out_buf.copy_from_f32(&dx[..n_tok * cols]).is_err() {
            return false;
        }
        if self
            .kernels
            .launch_linear_bwd_transposed(
                &self.ctx,
                &mat,
                self.in_buf.device_ptr(),
                self.out_buf.device_ptr(),
                self.scales_buf.device_ptr(),
                self.inv_scales_buf.device_ptr(),
                n_tok,
                accum,
                self.force_fp32_bwd,
            )
            .is_err()
        {
            return false;
        }
        self.out_buf.copy_to_f32(&mut dx[..n_tok * cols]).is_ok()
    }
}
