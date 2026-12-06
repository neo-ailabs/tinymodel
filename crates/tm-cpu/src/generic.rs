//! Scalar reference implementations (`generic` ISA tier).
//!
//! Serves as the ground-truth arithmetic reference for all SIMD/GPU parity tests.
//! Algorithm matches ggml's `ggml_vec_dot_q4_0_q8_0` scalar path:
//! Copyright (c) 2023-2026 The ggml authors (MIT License).
//! Upstream reference: llama.cpp `ggml/src/ggml-cpu/quants.c` (commit `3cf03257`).

use tm_core::{
    BlockIQ2XXS, BlockIQ3XXS, BlockIQ4NL, BlockNvFp4, BlockQ2_0, BlockQ4_0, BlockQ4_0x4, BlockQ4_1,
    BlockQ4K, BlockQ5_1, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8_1, BlockQ8K, BlockTQ2_0,
    IQ2XXS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL, QK_K, QK_NVFP4_SUB, QK4_0,
    QK4_NL, QK8_0, QK8_1, UE4M3_TO_F32_LUT, f16_to_f32, unpack_q5k_scales_mins,
};

/// Scalar dot product between one row of `BlockQ4_0` and one vector of `BlockQ8_0`.
#[inline]
pub fn vec_dot_q4_0_q8_0(x: &[BlockQ4_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let mut sumi0: i32 = 0;
        let mut sumi1: i32 = 0;

        for j in 0..(QK8_0 / 2) {
            let byte = bx.qs[j];
            let v0 = ((byte & 0x0F) as i32) - 8;
            let v1 = ((byte >> 4) as i32) - 8;

            sumi0 += v0 * (by.qs[j] as i32);
            sumi1 += v1 * (by.qs[j + QK8_0 / 2] as i32);
        }

        let sumi = sumi0 + sumi1;
        let scale = f16_to_f32(bx.d) * f16_to_f32(by.d);
        sumf = (sumi as f32).mul_add(scale, sumf);
    }

    sumf
}

/// Scalar GEMV: `out[r] = dot(w[r], x)` for `r in 0..rows`.
/// `w` has `rows * cols_blocks` blocks (row-major); `x` has `cols_blocks` blocks.
pub fn gemv_q4_0_q8_0(
    w: &[BlockQ4_0],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);

    for r in 0..rows {
        let row = &w[r * cols_blocks..(r + 1) * cols_blocks];
        out[r] = vec_dot_q4_0_q8_0(row, x);
    }
}

/// Scalar multi-token GEMM: `out[t * rows + r] = dot(w[r], x[t])`.
/// `w`: `rows * cols_blocks`; `x`: `n_tokens * cols_blocks`; `out`: `n_tokens * rows`.
pub fn gemm_q4_0_q8_0(
    w: &[BlockQ4_0],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);

    for t in 0..n_tokens {
        let xt = &x[t * cols_blocks..(t + 1) * cols_blocks];
        let ot = &mut out[t * rows..(t + 1) * rows];
        gemv_q4_0_q8_0(w, xt, ot, rows, cols_blocks);
    }
}

/// Scalar dot product between `BlockQ4_1` and `BlockQ8_1`.
#[inline]
pub fn vec_dot_q4_1_q8_1(x: &[BlockQ4_1], y: &[BlockQ8_1]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let mut sumi0: i32 = 0;
        let mut sumi1: i32 = 0;

        for j in 0..(QK8_1 / 2) {
            let byte = bx.qs[j];
            let v0 = (byte & 0x0F) as i32;
            let v1 = (byte >> 4) as i32;

            sumi0 += v0 * (by.qs[j] as i32);
            sumi1 += v1 * (by.qs[j + QK8_1 / 2] as i32);
        }

        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(bx.d) * f16_to_f32(by.d)) * (sumi as f32)
            + f16_to_f32(bx.m) * f16_to_f32(by.s);
    }

    sumf
}

/// Scalar dot product between `BlockQ5_1` and `BlockQ8_1`.
#[inline]
pub fn vec_dot_q5_1_q8_1(x: &[BlockQ5_1], y: &[BlockQ8_1]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let qh = u32::from_le_bytes(bx.qh);
        let mut sumi0: i32 = 0;
        let mut sumi1: i32 = 0;

        for j in 0..(QK8_1 / 2) {
            let byte = bx.qs[j];
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let v0 = ((byte & 0x0F) as i32) | xh0;
            let v1 = ((byte >> 4) as i32) | xh1;

            sumi0 += v0 * (by.qs[j] as i32);
            sumi1 += v1 * (by.qs[j + QK8_1 / 2] as i32);
        }

        let sumi = sumi0 + sumi1;
        sumf += (f16_to_f32(bx.d) * f16_to_f32(by.d)) * (sumi as f32)
            + f16_to_f32(bx.m) * f16_to_f32(by.s);
    }

    sumf
}

/// Scalar dot product between `BlockQ8_0` and `BlockQ8_0`.
#[inline]
pub fn vec_dot_q8_0_q8_0(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let mut sumi: i32 = 0;
        for j in 0..QK8_0 {
            sumi += (bx.qs[j] as i32) * (by.qs[j] as i32);
        }
        sumf += (sumi as f32) * (f16_to_f32(bx.d) * f16_to_f32(by.d));
    }

    sumf
}

/// Scalar dot product between `BlockQ4K` and `BlockQ8K`.
/// Matches ggml `ggml_vec_dot_q4_K_q8_K` (Copyright (c) 2023-2026 The ggml authors, MIT).
#[inline]
pub fn vec_dot_q4_k_q8_k(x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let (sc, mins) = unpack_q5k_scales_mins(&bx.scales);

        let mut sumi_mins: i32 = 0;
        for j in 0..(QK_K / 16) {
            sumi_mins += (by.bsums[j] as i32) * (mins[j / 2] as i32);
        }

        let mut sumi: i32 = 0;
        for chunk in 0..4 {
            let ql = &bx.qs[chunk * 32..(chunk + 1) * 32];
            let q8_lo = &by.qs[chunk * 64..chunk * 64 + 32];
            let q8_hi = &by.qs[chunk * 64 + 32..(chunk + 1) * 64];

            let mut dot_lo: i32 = 0;
            let mut dot_hi: i32 = 0;
            for l in 0..32 {
                let q4_lo = (ql[l] & 0x0F) as i32;
                let q4_hi = (ql[l] >> 4) as i32;
                dot_lo += q4_lo * (q8_lo[l] as i32);
                dot_hi += q4_hi * (q8_hi[l] as i32);
            }
            sumi += (sc[2 * chunk] as i32) * dot_lo + (sc[2 * chunk + 1] as i32) * dot_hi;
        }

        let d = f16_to_f32(bx.d) * by.d;
        let dmin = f16_to_f32(bx.dmin) * by.d;
        sumf += d * (sumi as f32) - dmin * (sumi_mins as f32);
    }

    sumf
}

/// Scalar dot product between `BlockQ5K` and `BlockQ8K`.
/// Matches ggml `ggml_vec_dot_q5_K_q8_K` (Copyright (c) 2023-2026 The ggml authors, MIT).
#[inline]
pub fn vec_dot_q5_k_q8_k(x: &[BlockQ5K], y: &[BlockQ8K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let (sc, mins) = unpack_q5k_scales_mins(&bx.scales);

        let mut sumi_mins: i32 = 0;
        for j in 0..(QK_K / 16) {
            sumi_mins += (by.bsums[j] as i32) * (mins[j / 2] as i32);
        }

        let mut sumi: i32 = 0;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let ql = &bx.qs[chunk * 32..(chunk + 1) * 32];
            let q8_lo = &by.qs[chunk * 64..chunk * 64 + 32];
            let q8_hi = &by.qs[chunk * 64 + 32..(chunk + 1) * 64];

            let mut dot_lo: i32 = 0;
            let mut dot_hi: i32 = 0;
            for l in 0..32 {
                let q5_lo = ((ql[l] & 0x0F) + if (bx.qh[l] & u1) != 0 { 16 } else { 0 }) as i32;
                let q5_hi = ((ql[l] >> 4) + if (bx.qh[l] & u2) != 0 { 16 } else { 0 }) as i32;
                dot_lo += q5_lo * (q8_lo[l] as i32);
                dot_hi += q5_hi * (q8_hi[l] as i32);
            }
            sumi += (sc[2 * chunk] as i32) * dot_lo + (sc[2 * chunk + 1] as i32) * dot_hi;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }

        let d = f16_to_f32(bx.d) * by.d;
        let dmin = f16_to_f32(bx.dmin) * by.d;
        sumf += d * (sumi as f32) - dmin * (sumi_mins as f32);
    }

    sumf
}

/// Scalar dot product between `BlockQ6K` and `BlockQ8K`.
/// Matches ggml `ggml_vec_dot_q6_K_q8_K` (Copyright (c) 2023-2026 The ggml authors, MIT).
#[inline]
pub fn vec_dot_q6_k_q8_k(x: &[BlockQ6K], y: &[BlockQ8K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;

    for (bx, by) in x.iter().zip(y.iter()) {
        let mut aux8 = [0i8; QK_K];
        for half in 0..2 {
            let ql = &bx.ql[half * 64..(half + 1) * 64];
            let qh = &bx.qh[half * 32..(half + 1) * 32];
            let a = &mut aux8[half * 128..(half + 1) * 128];
            for l in 0..32 {
                a[l] = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8).wrapping_sub(32);
                a[l + 32] =
                    (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8).wrapping_sub(32);
                a[l + 64] = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8).wrapping_sub(32);
                a[l + 96] =
                    (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8).wrapping_sub(32);
            }
        }

        let mut isum: i32 = 0;
        for (j, &sc) in bx.scales.iter().enumerate().take(QK_K / 16) {
            let scale = sc as i32;
            let mut sub: i32 = 0;
            let base = j * 16;
            for l in 0..16 {
                sub += (aux8[base + l] as i32) * (by.qs[base + l] as i32);
            }
            isum += scale * sub;
        }

        sumf += f16_to_f32(bx.d) * by.d * (isum as f32);
    }

    sumf
}

/// Scalar `f32` dot product.
#[inline]
pub fn vec_dot_f32(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sum = 0.0f32;
    for (&a, &b) in x.iter().zip(y.iter()) {
        sum += a * b;
    }
    sum
}

/// Scalar GEMV for `Q8_0 x Q8_0`.
pub fn gemv_q8_0_q8_0(
    w: &[BlockQ8_0],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = vec_dot_q8_0_q8_0(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

/// Scalar GEMV for `Q4_K x Q8_K`.
pub fn gemv_q4_k_q8_k(
    w: &[BlockQ4K],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = vec_dot_q4_k_q8_k(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

/// Scalar GEMV for `Q5_K x Q8_K`.
pub fn gemv_q5_k_q8_k(
    w: &[BlockQ5K],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = vec_dot_q5_k_q8_k(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

/// Scalar GEMV for `Q6_K x Q8_K`.
pub fn gemv_q6_k_q8_k(
    w: &[BlockQ6K],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = vec_dot_q6_k_q8_k(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

/// Scalar GEMV for `Q4_1 x Q8_1`.
pub fn gemv_q4_1_q8_1(
    w: &[BlockQ4_1],
    x: &[BlockQ8_1],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = vec_dot_q4_1_q8_1(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

/// Scalar GEMV for `Q5_1 x Q8_1`.
pub fn gemv_q5_1_q8_1(
    w: &[BlockQ5_1],
    x: &[BlockQ8_1],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = vec_dot_q5_1_q8_1(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

/// Scalar `f32 x bf16` dot product matching 8-wide SIMD pairwise FMA bit-for-bit.
pub fn dot_f32_bf16(x: &[f32], w_bf16: &[u16]) -> f32 {
    let n = x.len();
    assert_eq!(w_bf16.len(), n);
    let chunks8 = n / 8;
    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    for c in 0..chunks8 {
        let base = c * 8;
        for lane in 0..4 {
            let w0 = f32::from_bits((w_bf16[base + lane] as u32) << 16);
            let w1 = f32::from_bits((w_bf16[base + 4 + lane] as u32) << 16);
            acc0[lane] = w0.mul_add(x[base + lane], acc0[lane]);
            acc1[lane] = w1.mul_add(x[base + 4 + lane], acc1[lane]);
        }
    }
    let mut sum =
        ((acc0[0] + acc1[0]) + (acc0[1] + acc1[1])) + ((acc0[2] + acc1[2]) + (acc0[3] + acc1[3]));
    for i in chunks8 * 8..n {
        let w = f32::from_bits((w_bf16[i] as u32) << 16);
        sum = w.mul_add(x[i], sum);
    }
    sum
}

/// Scalar `f32 x f16` dot product (for F16 KV attention).
#[inline]
pub fn dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_f16.len());
    let mut sum = 0.0f32;
    for (&qv, &kh) in q.iter().zip(k_f16.iter()) {
        sum += qv * f16_to_f32(kh);
    }
    sum
}

/// Scalar `out[d] += w * f16_to_f32(v_f16[d])` (for F16 V aggregation).
#[inline]
pub fn axpy_f32_f16(out: &mut [f32], w: f32, v_f16: &[u16]) {
    debug_assert_eq!(out.len(), v_f16.len());
    for (o, &vh) in out.iter_mut().zip(v_f16.iter()) {
        *o += w * f16_to_f32(vh);
    }
}

/// Scalar `f32` -> IEEE 754 `f16` (`u16`) slice conversion.
#[inline]
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = tm_core::f32_to_f16(s);
    }
}

/// Scalar `f32 -> Q8_0` activation quantization.
#[inline]
pub fn quantize_q8_0(src: &[f32], dst: &mut [BlockQ8_0]) {
    tm_core::quantize_row_q8_0(src, dst);
}

/// Scalar `f32 -> Q8_1` activation quantization.
#[inline]
pub fn quantize_q8_1(src: &[f32], dst: &mut [BlockQ8_1]) {
    tm_core::quantize_row_q8_1(src, dst);
}

#[inline]
fn sum_sq_8wide_f32(x: &[f32]) -> f32 {
    let n = x.len();
    let chunks8 = n / 8;
    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    for c in 0..chunks8 {
        let base = c * 8;
        for lane in 0..4 {
            let v0 = x[base + lane];
            let v1 = x[base + 4 + lane];
            acc0[lane] = v0.mul_add(v0, acc0[lane]);
            acc1[lane] = v1.mul_add(v1, acc1[lane]);
        }
    }
    let s0 = acc0[0] + acc1[0];
    let s1 = acc0[1] + acc1[1];
    let s2 = acc0[2] + acc1[2];
    let s3 = acc0[3] + acc1[3];
    let mut sum = (s0 + s1) + (s2 + s3);
    for &v in &x[chunks8 * 8..] {
        sum = v.mul_add(v, sum);
    }
    sum
}

/// Scalar reference `RMSNorm` matching 8-wide SIMD pairwise FMA reduction bit-for-bit.
pub fn rms_norm_f32(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    assert_eq!(out.len(), n);
    assert_eq!(weight.len(), n);
    if n == 0 {
        return;
    }
    let ss = sum_sq_8wide_f32(x);
    let scale = (1.0 / (((ss as f64) / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..n {
        out[i] = (x[i] * scale) * weight[i];
    }
}

/// Scalar reference in-place `L2` normalization matching 8-wide SIMD pairwise FMA bit-for-bit.
pub fn l2_norm_f32(x: &mut [f32], eps: f32) {
    let ss = sum_sq_8wide_f32(x);
    let scale = (1.0 / ((ss as f64) + (eps as f64)).sqrt()) as f32;
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Scalar reference single-head, single-token Gated DeltaNet recurrent step.
///
/// Uses 8-wide pairwise `f32::mul_add` accumulation + single state store per element so
/// SIMD (`vfmaq_f32` + `vpaddq_f32`) matches this reference **bit-for-bit** (`to_bits()`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrence_head(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    g: f32,
    beta: f32,
    scale: f32,
    s_vh: &mut [f32],
    o_h: &mut [f32],
    head_dim: usize,
) {
    assert_eq!(q_h.len(), head_dim);
    assert_eq!(k_h.len(), head_dim);
    assert_eq!(v_h.len(), head_dim);
    assert_eq!(s_vh.len(), head_dim * head_dim);
    assert_eq!(o_h.len(), head_dim);

    let chunks8 = head_dim / 8;
    for j in 0..head_dim {
        let s_row = &mut s_vh[j * head_dim..(j + 1) * head_dim];

        // Pass 1: read-only dot product `sum_kv = sum_i ((s_row[i] * g) * k_h[i])`
        let mut kv0 = [0.0f32; 4];
        let mut kv1 = [0.0f32; 4];
        for c in 0..chunks8 {
            let base = c * 8;
            for lane in 0..4 {
                let d0 = s_row[base + lane] * g;
                let d1 = s_row[base + 4 + lane] * g;
                kv0[lane] = d0.mul_add(k_h[base + lane], kv0[lane]);
                kv1[lane] = d1.mul_add(k_h[base + 4 + lane], kv1[lane]);
            }
        }
        let mut sum_kv =
            ((kv0[0] + kv1[0]) + (kv0[1] + kv1[1])) + ((kv0[2] + kv1[2]) + (kv0[3] + kv1[3]));
        for i in chunks8 * 8..head_dim {
            let d = s_row[i] * g;
            sum_kv = d.mul_add(k_h[i], sum_kv);
        }

        let delta_j = (v_h[j] - sum_kv) * beta;

        // Pass 2: single memory write `s_row[i] = delta_j * k_h[i] + (s_row[i] * g)` + query dot
        let mut oq0 = [0.0f32; 4];
        let mut oq1 = [0.0f32; 4];
        for c in 0..chunks8 {
            let base = c * 8;
            for lane in 0..4 {
                let u0 = delta_j.mul_add(k_h[base + lane], s_row[base + lane] * g);
                let u1 = delta_j.mul_add(k_h[base + 4 + lane], s_row[base + 4 + lane] * g);
                s_row[base + lane] = u0;
                s_row[base + 4 + lane] = u1;
                oq0[lane] = u0.mul_add(q_h[base + lane], oq0[lane]);
                oq1[lane] = u1.mul_add(q_h[base + 4 + lane], oq1[lane]);
            }
        }
        let mut sum_oq =
            ((oq0[0] + oq1[0]) + (oq0[1] + oq1[1])) + ((oq0[2] + oq1[2]) + (oq0[3] + oq1[3]));
        for i in chunks8 * 8..head_dim {
            let u = delta_j.mul_add(k_h[i], s_row[i] * g);
            s_row[i] = u;
            sum_oq = u.mul_add(q_h[i], sum_oq);
        }

        o_h[j] = sum_oq * scale;
    }
}

/// Scalar reference single-head Mamba-2 selective state scan (`ADR-017`).
///
/// Updates `s_h` (`[head_dim, d_state]` row-major) in-place:
///   `s_h[j, k] = b_g[k].mul_add(x_h[j] * dt_sp, s_h[j, k] * da)`
///   `y_h[j]    = x_h[j].mul_add(d_skip, sum_k(s_h[j, k] * c_g[k]))`
/// Uses an 8-wide pairwise reduction tree identical to `neon_v80` and `avx2` so all CPU ISAs
/// achieve **0-ULP bit-for-bit parity** (`AGENTS.md` Rule #3 & §9).
#[allow(clippy::too_many_arguments)]
pub fn mamba2_scan_head(
    x_h: &[f32],
    b_g: &[f32],
    c_g: &[f32],
    da: f32,
    dt_sp: f32,
    d_skip: f32,
    s_h: &mut [f32],
    y_h: &mut [f32],
    head_dim: usize,
    d_state: usize,
) {
    assert_eq!(x_h.len(), head_dim);
    assert_eq!(b_g.len(), d_state);
    assert_eq!(c_g.len(), d_state);
    assert_eq!(s_h.len(), head_dim * d_state);
    assert_eq!(y_h.len(), head_dim);

    let chunks8 = d_state / 8;
    for j in 0..head_dim {
        let s_row = &mut s_h[j * d_state..(j + 1) * d_state];
        let x_val = x_h[j];
        let x_dt = x_val * dt_sp;

        let mut acc0 = [0.0f32; 4];
        let mut acc1 = [0.0f32; 4];
        for c in 0..chunks8 {
            let base = c * 8;
            for lane in 0..4 {
                let u0 = b_g[base + lane].mul_add(x_dt, s_row[base + lane] * da);
                let u1 = b_g[base + 4 + lane].mul_add(x_dt, s_row[base + 4 + lane] * da);
                s_row[base + lane] = u0;
                s_row[base + 4 + lane] = u1;
                acc0[lane] = u0.mul_add(c_g[base + lane], acc0[lane]);
                acc1[lane] = u1.mul_add(c_g[base + 4 + lane], acc1[lane]);
            }
        }
        let mut sum_y = ((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
            + ((acc0[2] + acc1[2]) + (acc0[3] + acc1[3]));
        for k in chunks8 * 8..d_state {
            let u = b_g[k].mul_add(x_dt, s_row[k] * da);
            s_row[k] = u;
            sum_y = u.mul_add(c_g[k], sum_y);
        }
        y_h[j] = x_val.mul_add(d_skip, sum_y);
    }
}

/// Scalar reference 4-row GEMV for `BlockQ4_0x4 x BlockQ8_0`.
///
/// Accumulates exact 32-element `i32` dot products per super-block with `f32::mul_add` so
/// `generic`, `neon_v80`, `dotprod`, and `i8mm` (`smmla`) are **100% bit-for-bit identical**
/// across all scales and all batch widths (`1..=MAX_CPU_BATCH`).
pub fn gemv_q4_0x4_q8_0(
    w: &[BlockQ4_0x4],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(rows % 4, 0);
    assert_eq!(w.len(), (rows / 4) * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);

    for rg in 0..(rows / 4) {
        let w_group = &w[rg * cols_blocks..(rg + 1) * cols_blocks];
        let mut acc = [0.0f32; 4];

        for (sb, by) in w_group.iter().zip(x.iter()) {
            let dy = f16_to_f32(by.d);
            for (m, acc_m) in acc.iter_mut().enumerate() {
                let pair_off = if m < 2 { 0 } else { 32 };
                let lane_off = if m % 2 == 0 { 0 } else { 8 };
                let mut sumi: i32 = 0;
                for j in 0..8 {
                    let b_lo = sb.qs[pair_off + lane_off + j];
                    let b_hi = sb.qs[pair_off + 16 + lane_off + j];
                    let q0 = ((b_lo & 0x0F) as i32) - 8;
                    let q1 = ((b_hi & 0x0F) as i32) - 8;
                    let q2 = ((b_lo >> 4) as i32) - 8;
                    let q3 = ((b_hi >> 4) as i32) - 8;
                    sumi += q0 * (by.qs[j] as i32)
                        + q1 * (by.qs[8 + j] as i32)
                        + q2 * (by.qs[16 + j] as i32)
                        + q3 * (by.qs[24 + j] as i32);
                }
                let scale = f16_to_f32(sb.d[m]) * dy;
                *acc_m = (sumi as f32).mul_add(scale, *acc_m);
            }
        }

        out[rg * 4..rg * 4 + 4].copy_from_slice(&acc);
    }
}

/// Scalar reference multi-token GEMM for `BlockQ4_0x4 x BlockQ8_0` (`out` is `[n_tokens, rows]`).
pub fn gemm_q4_0x4_q8_0(
    w: &[BlockQ4_0x4],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(rows % 4, 0);
    assert_eq!(w.len(), (rows / 4) * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);

    for t in 0..n_tokens {
        let xt = &x[t * cols_blocks..(t + 1) * cols_blocks];
        let ot = &mut out[t * rows..(t + 1) * rows];
        gemv_q4_0x4_q8_0(w, xt, ot, rows, cols_blocks);
    }
}

/// Scalar multi-token shared-weight GEMM for `Q8_0 x Q8_0`.
pub fn gemm_q8_0_q8_0(
    w: &[BlockQ8_0],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_q8_0_q8_0(
            w,
            &x[t * cols_blocks..(t + 1) * cols_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar multi-token shared-weight GEMM for `Q6_K x Q8_K`.
pub fn gemm_q6_k_q8_k(
    w: &[BlockQ6K],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_q6_k_q8_k(
            w,
            &x[t * cols_blocks..(t + 1) * cols_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar `f32 -> Q8_K` activation quantization.
#[inline]
pub fn quantize_q8_k(src: &[f32], dst: &mut [BlockQ8K]) {
    tm_core::quantize_row_q8_k(src, dst);
}

/// Scalar `f32 x BlockQ8_0` dot product (for `Q8_0` quantized KV cache attention)
/// using 8-wide pairwise FMA per 32-element block so SIMD matches bit-for-bit.
#[inline]
pub fn dot_f32_q8_0(q: &[f32], k_q8: &[BlockQ8_0]) -> f32 {
    assert_eq!(q.len(), k_q8.len() * QK8_0);
    let mut total = 0.0f32;
    for (ib, blk) in k_q8.iter().enumerate() {
        let q_blk = &q[ib * QK8_0..(ib + 1) * QK8_0];
        let mut acc0 = [0.0f32; 4];
        let mut acc1 = [0.0f32; 4];
        for c in 0..4 {
            let base = c * 8;
            for lane in 0..4 {
                acc0[lane] = (blk.qs[base + lane] as f32).mul_add(q_blk[base + lane], acc0[lane]);
                acc1[lane] =
                    (blk.qs[base + 4 + lane] as f32).mul_add(q_blk[base + 4 + lane], acc1[lane]);
            }
        }
        let bsum = ((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
            + ((acc0[2] + acc1[2]) + (acc0[3] + acc1[3]));
        total = bsum.mul_add(f16_to_f32(blk.d), total);
    }
    total
}

/// Scalar `BlockQ8_0 x f32` GEMV (`out[r] = dot_f32_q8_0(x, W[r])`).
pub fn gemv_f32_q8_0(w: &[BlockQ8_0], x: &[f32], out: &mut [f32], rows: usize, cols_blocks: usize) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks * QK8_0);
    assert_eq!(out.len(), rows);
    for (r, dst) in out.iter_mut().enumerate() {
        *dst = dot_f32_q8_0(x, &w[r * cols_blocks..(r + 1) * cols_blocks]);
    }
}

/// Scalar multi-token shared-weight `BlockQ8_0 x f32` GEMM (`out[t * rows + r] = dot_f32_q8_0(x[t], W[r])`).
pub fn gemm_f32_q8_0(
    w: &[BlockQ8_0],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    let cols = cols_blocks * QK8_0;
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_f32_q8_0(
            w,
            &x[t * cols..(t + 1) * cols],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar `out[d] += w * dequant(v_q8[d])` (for `Q8_0` quantized V cache aggregation),
/// matching NEON `vfmaq_f32` bit-for-bit.
#[inline]
pub fn axpy_f32_q8_0(out: &mut [f32], w: f32, v_q8: &[BlockQ8_0]) {
    assert_eq!(out.len(), v_q8.len() * QK8_0);
    for (ib, blk) in v_q8.iter().enumerate() {
        let scale = w * f16_to_f32(blk.d);
        let o_blk = &mut out[ib * QK8_0..(ib + 1) * QK8_0];
        for (o, &vq) in o_blk.iter_mut().zip(blk.qs.iter()) {
            *o = (vq as f32).mul_add(scale, *o);
        }
    }
}

/// Scalar dot product between `BlockQ2_0` (64 weights, 2.25 bpw) and `BlockQ8_0` (2 blocks per `BlockQ2_0`).
/// Adapted from `Strata/src/quant/dot_generic.cpp` (`dot_q2_0_q8_0_generic`, MIT License).
#[inline]
pub fn vec_dot_q2_0_q8_0(x: &[BlockQ2_0], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(y.len(), x.len() * 2);
    let mut sumf = 0.0f32;
    for (ib, bx) in x.iter().enumerate() {
        let d0 = f16_to_f32(bx.d);
        let yb0 = &y[ib * 2];
        let yb1 = &y[ib * 2 + 1];
        let mut s0: i32 = 0;
        let mut s1: i32 = 0;
        for b in 0..8 {
            let byte0 = bx.qs[b];
            s0 += (((byte0 & 3) as i32) - 1) * (yb0.qs[b * 4] as i32)
                + ((((byte0 >> 2) & 3) as i32) - 1) * (yb0.qs[b * 4 + 1] as i32)
                + ((((byte0 >> 4) & 3) as i32) - 1) * (yb0.qs[b * 4 + 2] as i32)
                + ((((byte0 >> 6) & 3) as i32) - 1) * (yb0.qs[b * 4 + 3] as i32);
            let byte1 = bx.qs[8 + b];
            s1 += (((byte1 & 3) as i32) - 1) * (yb1.qs[b * 4] as i32)
                + ((((byte1 >> 2) & 3) as i32) - 1) * (yb1.qs[b * 4 + 1] as i32)
                + ((((byte1 >> 4) & 3) as i32) - 1) * (yb1.qs[b * 4 + 2] as i32)
                + ((((byte1 >> 6) & 3) as i32) - 1) * (yb1.qs[b * 4 + 3] as i32);
        }
        let sub = (s0 as f32) * f16_to_f32(yb0.d) + (s1 as f32) * f16_to_f32(yb1.d);
        sumf = d0.mul_add(sub, sumf);
    }
    sumf
}

pub fn gemv_q2_0_q8_0(
    w: &[BlockQ2_0],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks * 2);
    assert_eq!(out.len(), rows);
    for (r, o) in out.iter_mut().enumerate() {
        *o = vec_dot_q2_0_q8_0(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

pub fn gemm_q2_0_q8_0(
    w: &[BlockQ2_0],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    let q8_blocks = cols_blocks * 2;
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * q8_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_q2_0_q8_0(
            w,
            &x[t * q8_blocks..(t + 1) * q8_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar dot product between BitNet b1.58 ternary `BlockTQ2_0` (256 weights) and `BlockQ8K`.
/// Adapted from llama.cpp `ggml_vec_dot_tq2_0_q8_K_generic` (MIT License).
#[inline]
pub fn vec_dot_tq2_0_q8_k(x: &[BlockTQ2_0], y: &[BlockQ8K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (bx, by) in x.iter().zip(y.iter()) {
        let mut sumi: i32 = 0;
        for half in 0..2 {
            let qs = &bx.qs[half * 32..(half + 1) * 32];
            let qy = &by.qs[half * 128..(half + 1) * 128];
            for l in 0..4 {
                let sh = l * 2;
                for k in 0..32 {
                    sumi += (qy[l * 32 + k] as i32) * ((((qs[k] >> sh) & 3) as i32) - 1);
                }
            }
        }
        let d = f16_to_f32(bx.d) * by.d;
        sumf = (sumi as f32).mul_add(d, sumf);
    }
    sumf
}

pub fn gemv_tq2_0_q8_k(
    w: &[BlockTQ2_0],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for (r, o) in out.iter_mut().enumerate() {
        *o = vec_dot_tq2_0_q8_k(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

pub fn gemm_tq2_0_q8_k(
    w: &[BlockTQ2_0],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_tq2_0_q8_k(
            w,
            &x[t * cols_blocks..(t + 1) * cols_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar dot product between `BlockIQ2XXS` (2.0625 bpw) and `BlockQ8K`.
/// Adapted from llama.cpp / Strata `dot_iq2_xxs_q8_K_generic` (MIT License).
#[inline]
pub fn vec_dot_iq2_xxs_q8_k(x: &[BlockIQ2XXS], y: &[BlockQ8K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (bx, by) in x.iter().zip(y.iter()) {
        let mut bsum: i32 = 0;
        for ib32 in 0..8 {
            let aux0 = (bx.qs[ib32 * 4] as u32) | ((bx.qs[ib32 * 4 + 1] as u32) << 16);
            let aux1 = (bx.qs[ib32 * 4 + 2] as u32) | ((bx.qs[ib32 * 4 + 3] as u32) << 16);
            let g_idx = aux0.to_le_bytes();
            let ls = (2 * (aux1 >> 28) + 1) as i32;
            let mut sumi: i32 = 0;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[g_idx[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let q8 = &by.qs[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..8 {
                    let s = if (signs & (1u8 << j)) != 0 { -1 } else { 1 };
                    sumi += (grid[j] as i32) * (q8[j] as i32) * s;
                }
            }
            bsum += sumi * ls;
        }
        let d = f16_to_f32(bx.d) * by.d;
        sumf = (bsum as f32).mul_add(d, sumf);
    }
    0.125 * sumf
}

pub fn gemv_iq2_xxs_q8_k(
    w: &[BlockIQ2XXS],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for (r, o) in out.iter_mut().enumerate() {
        *o = vec_dot_iq2_xxs_q8_k(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

pub fn gemm_iq2_xxs_q8_k(
    w: &[BlockIQ2XXS],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_iq2_xxs_q8_k(
            w,
            &x[t * cols_blocks..(t + 1) * cols_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar dot product between `BlockIQ3XXS` (3.0625 bpw) and `BlockQ8K`.
/// Adapted from llama.cpp / Strata `dot_iq3_xxs_q8_K_generic` (MIT License).
#[inline]
pub fn vec_dot_iq3_xxs_q8_k(x: &[BlockIQ3XXS], y: &[BlockQ8K]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (bx, by) in x.iter().zip(y.iter()) {
        let q3 = &bx.qs[0..QK_K / 4];
        let gas = &bx.qs[QK_K / 4..];
        let mut bsum: i32 = 0;
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                gas[ib32 * 4],
                gas[ib32 * 4 + 1],
                gas[ib32 * 4 + 2],
                gas[ib32 * 4 + 3],
            ]);
            let ls = (2 * (aux32 >> 28) + 1) as i32;
            let q3_sub = &q3[ib32 * 8..(ib32 + 1) * 8];
            let mut sumi: i32 = 0;
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[q3_sub[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[q3_sub[2 * l + 1] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let q8 = &by.qs[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..4 {
                    let s0 = if (signs & (1u8 << j)) != 0 { -1 } else { 1 };
                    let s1 = if (signs & (1u8 << (j + 4))) != 0 {
                        -1
                    } else {
                        1
                    };
                    sumi += (g1[j] as i32) * (q8[j] as i32) * s0
                        + (g2[j] as i32) * (q8[j + 4] as i32) * s1;
                }
            }
            bsum += sumi * ls;
        }
        let d = f16_to_f32(bx.d) * by.d;
        sumf = (bsum as f32).mul_add(d, sumf);
    }
    0.25 * sumf
}

pub fn gemv_iq3_xxs_q8_k(
    w: &[BlockIQ3XXS],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for (r, o) in out.iter_mut().enumerate() {
        *o = vec_dot_iq3_xxs_q8_k(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

pub fn gemm_iq3_xxs_q8_k(
    w: &[BlockIQ3XXS],
    x: &[BlockQ8K],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_iq3_xxs_q8_k(
            w,
            &x[t * cols_blocks..(t + 1) * cols_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar dot product between `BlockIQ4NL` (non-linear 4-bit codebook) and `BlockQ8_0`.
/// Adapted from llama.cpp / Strata `dot_iq4_nl_q8_0_generic` (MIT License).
#[inline]
pub fn vec_dot_iq4_nl_q8_0(x: &[BlockIQ4NL], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf = 0.0f32;
    for (bx, by) in x.iter().zip(y.iter()) {
        let mut sumi1: i32 = 0;
        let mut sumi2: i32 = 0;
        for j in 0..(QK4_NL / 2) {
            let b = bx.qs[j];
            sumi1 += (by.qs[j] as i32) * (KVALUES_IQ4NL[(b & 0x0F) as usize] as i32);
            sumi2 += (by.qs[j + QK4_NL / 2] as i32) * (KVALUES_IQ4NL[(b >> 4) as usize] as i32);
        }
        let d = f16_to_f32(bx.d) * f16_to_f32(by.d);
        sumf = ((sumi1 + sumi2) as f32).mul_add(d, sumf);
    }
    sumf
}

pub fn gemv_iq4_nl_q8_0(
    w: &[BlockIQ4NL],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks);
    assert_eq!(out.len(), rows);
    for (r, o) in out.iter_mut().enumerate() {
        *o = vec_dot_iq4_nl_q8_0(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

pub fn gemm_iq4_nl_q8_0(
    w: &[BlockIQ4NL],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * cols_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_iq4_nl_q8_0(
            w,
            &x[t * cols_blocks..(t + 1) * cols_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar dot product between `BlockNvFp4` (64 weights = 4 x 16 sub-blocks with `UE4M3` scales)
/// and `2 * BlockQ8_0` (`y.len() == x.len() * 2`).
/// Ported from llama.cpp `ggml_vec_dot_nvfp4_q8_0_generic` (`ggml/src/ggml-cpu/quants.c`, MIT License).
#[inline]
pub fn vec_dot_nvfp4_q8_0(x: &[BlockNvFp4], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(y.len(), x.len() * 2);
    let mut sumf = 0.0f32;
    for (ib, bx) in x.iter().enumerate() {
        let by0 = &y[2 * ib];
        let by1 = &y[2 * ib + 1];
        let dy0 = f16_to_f32(by0.d);
        let dy1 = f16_to_f32(by1.d);
        for s in 0..4 {
            let q8_qs = if s < 2 {
                &by0.qs[(s & 1) * QK_NVFP4_SUB..(s & 1) * QK_NVFP4_SUB + QK_NVFP4_SUB]
            } else {
                &by1.qs[(s & 1) * QK_NVFP4_SUB..(s & 1) * QK_NVFP4_SUB + QK_NVFP4_SUB]
            };
            let qs_sub = &bx.qs[s * (QK_NVFP4_SUB / 2)..(s + 1) * (QK_NVFP4_SUB / 2)];
            let mut sumi: i32 = 0;
            for j in 0..(QK_NVFP4_SUB / 2) {
                let b = qs_sub[j];
                sumi += (q8_qs[j] as i32) * (KVALUES_FP4[(b & 0x0F) as usize] as i32);
                sumi +=
                    (q8_qs[j + QK_NVFP4_SUB / 2] as i32) * (KVALUES_FP4[(b >> 4) as usize] as i32);
            }
            let d = UE4M3_TO_F32_LUT[bx.d[s] as usize] * if s < 2 { dy0 } else { dy1 };
            sumf = (sumi as f32).mul_add(d, sumf);
        }
    }
    sumf
}

pub fn gemv_nvfp4_q8_0(
    w: &[BlockNvFp4],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), cols_blocks * 2);
    assert_eq!(out.len(), rows);
    for (r, o) in out.iter_mut().enumerate() {
        *o = vec_dot_nvfp4_q8_0(&w[r * cols_blocks..(r + 1) * cols_blocks], x);
    }
}

pub fn gemm_nvfp4_q8_0(
    w: &[BlockNvFp4],
    x: &[BlockQ8_0],
    out: &mut [f32],
    rows: usize,
    cols_blocks: usize,
    n_tokens: usize,
) {
    let q8_blocks = cols_blocks * 2;
    assert_eq!(w.len(), rows * cols_blocks);
    assert_eq!(x.len(), n_tokens * q8_blocks);
    assert_eq!(out.len(), n_tokens * rows);
    for t in 0..n_tokens {
        gemv_nvfp4_q8_0(
            w,
            &x[t * q8_blocks..(t + 1) * q8_blocks],
            &mut out[t * rows..(t + 1) * rows],
            rows,
            cols_blocks,
        );
    }
}

/// Scalar `out[i] = w.mul_add(x[i], out[i])` (`out += w * x`).
#[inline]
pub fn axpy_f32(out: &mut [f32], w: f32, x: &[f32]) {
    assert_eq!(out.len(), x.len());
    for (o, &xi) in out.iter_mut().zip(x.iter()) {
        *o = xi.mul_add(w, *o);
    }
}

/// Scalar transposed `Q4_0` column-block accumulation (`dx_tile[t, 0..32] += sum_r dy[t, r] * W[r, cb]`),
/// preserving strict `r = 0..rows` FMA rounding order per `(t, c)`.
pub fn gemm_q4_0_transposed_tile(
    w: &[BlockQ4_0],
    cols_blocks: usize,
    cb: usize,
    dy: &[f32],
    dx_tile: &mut [f32],
    rows: usize,
    n_tok: usize,
) {
    assert_eq!(w.len(), rows * cols_blocks);
    assert!(cb < cols_blocks);
    assert_eq!(dy.len(), n_tok * rows);
    assert_eq!(dx_tile.len(), n_tok * QK4_0);

    for r in 0..rows {
        let blk = &w[r * cols_blocks + cb];
        let d = f16_to_f32(blk.d);
        let mut wf = [0.0f32; QK4_0];
        for j in 0..(QK4_0 / 2) {
            let byte = blk.qs[j];
            wf[j] = (((byte & 0x0F) as i32 - 8) as f32) * d;
            wf[j + QK4_0 / 2] = (((byte >> 4) as i32 - 8) as f32) * d;
        }
        for t in 0..n_tok {
            let dy_val = dy[t * rows + r];
            let dst = &mut dx_tile[t * QK4_0..(t + 1) * QK4_0];
            for j in 0..QK4_0 {
                dst[j] = wf[j].mul_add(dy_val, dst[j]);
            }
        }
    }
}
