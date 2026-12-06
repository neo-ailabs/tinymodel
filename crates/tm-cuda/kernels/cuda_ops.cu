// CUDA C compute kernels for `tinymodel` (`tm-cuda`).
//
// Portions of the MMVQ Q8_1 `__dp4a` dot-product formulation and warp-sharded GDN state
// update are adapted from ggml / llama.cpp and `Strata/src/kernels/cuda/{native_mmvq.cu,native_gdn.cu}`:
//   MIT License — Copyright (c) 2023-2026 The ggml authors / Strata contributors.
//
// Target: `compute_75+` (NVIDIA Turing T4 `sm_75`, Ampere `sm_80/86`, Ada `sm_89`, Hopper `sm_90+`).

#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
#include <stdint.h>

using namespace nvcuda;

// ============================================================================
// GGUF Quantization Block Layouts & Safe Unaligned Load Helpers
// ============================================================================

// Must match `tm_core::DType` integer tags passed from Rust:
#define DTYPE_F32    0
#define DTYPE_F16    1
#define DTYPE_Q4_0   2
#define DTYPE_Q4_1   3
#define DTYPE_Q5_0   6
#define DTYPE_Q5_1   7
#define DTYPE_Q8_0   8
#define DTYPE_Q3_K   11
#define DTYPE_Q4_K   12
#define DTYPE_Q5_K   13
#define DTYPE_Q6_K   14
#define DTYPE_IQ4_NL 20
#define DTYPE_IQ4_XS 23
#define DTYPE_BF16   30
#define DTYPE_NVFP4  40
#define DTYPE_Q2_0   42

__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__constant__ int8_t c_kvalues_fp4[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float decode_ue4m3_f32(uint8_t ue) {
    const uint8_t mag = ue & 0x7Fu;
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    const uint32_t exp = (ue >> 3) & 0x0Fu;
    const uint32_t mant = ue & 0x07u;
    const float raw = (exp == 0u)
        ? (float(mant) * (1.0f / 1024.0f))
        : __uint_as_float(((exp + 119u) << 23) | (mant << 20));
    return (ue & 0x80u) ? -raw : raw;
}

// Register-only `PRMT` (`__byte_perm`) 8-nibble NVFP4 (E2M1) unpacker:
// Decodes 4 packed FP4 bytes (`qs4`) into two signed `int8x4` `dp4a` words (`w_lo` = low nibbles,
// `w_hi` = high nibbles) in registers with ZERO `__constant__` cache lookups or warp serialization!
__device__ __forceinline__ void unpack_nvfp4_8_s8x4(uint32_t qs4, uint32_t& w_lo, uint32_t& w_hi) {
    const uint32_t m_lo = qs4 & 0x07070707u;
    const uint32_t sel_lo = (m_lo & 0x07u)
                          | ((m_lo >> 4) & 0x0070u)
                          | ((m_lo >> 8) & 0x0700u)
                          | ((m_lo >> 12) & 0x7000u);
    const uint32_t mag_lo = __byte_perm(0x03020100u, 0x0C080604u, sel_lo);
    const uint32_t nz_lo = (mag_lo | (mag_lo >> 1) | (mag_lo >> 2) | (mag_lo >> 3)) & 0x01010101u;
    const uint32_t s_lo = ((qs4 & 0x08080808u) >> 3) & nz_lo;
    w_lo = (mag_lo ^ (s_lo * 0xFFu)) + s_lo;

    const uint32_t hi4 = qs4 >> 4;
    const uint32_t m_hi = hi4 & 0x07070707u;
    const uint32_t sel_hi = (m_hi & 0x07u)
                          | ((m_hi >> 4) & 0x0070u)
                          | ((m_hi >> 8) & 0x0700u)
                          | ((m_hi >> 12) & 0x7000u);
    const uint32_t mag_hi = __byte_perm(0x03020100u, 0x0C080604u, sel_hi);
    const uint32_t nz_hi = (mag_hi | (mag_hi >> 1) | (mag_hi >> 2) | (mag_hi >> 3)) & 0x01010101u;
    const uint32_t s_hi = ((hi4 & 0x08080808u) >> 3) & nz_hi;
    w_hi = (mag_hi ^ (s_hi * 0xFFu)) + s_hi;
}

struct BlockQ5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
}; // 22 bytes (32 weights, 2-byte aligned)

struct BlockQ5_1 {
    half2 dm;
    uint8_t qh[4];
    uint8_t qs[16];
}; // 24 bytes (32 weights, 4-byte aligned)

struct BlockIQ4NL {
    half d;
    uint8_t qs[16];
}; // 18 bytes (32 weights, 2-byte aligned)

struct BlockQ3K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
}; // 110 bytes (256 weights, 2-byte aligned)

struct BlockIQ4XS {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
}; // 136 bytes (256 weights, 2-byte aligned)

struct BlockQ2_0 {
    half d;
    uint8_t qs[16];
}; // 18 bytes (64 weights, 2-byte aligned)

struct BlockNvFp4 {
    uint8_t d[4];
    uint8_t qs[32];
}; // 36 bytes (64 weights)

struct BlockQ4_0 {
    half d;
    uint8_t qs[16];
}; // 18 bytes (2-byte aligned)

struct BlockQ4_1 {
    half2 dm;       // x = d, y = min
    uint8_t qs[16]; // 4-byte aligned!
}; // 20 bytes (4-byte aligned)

struct BlockQ8_0 {
    half d;
    int8_t qs[32];
}; // 34 bytes (2-byte aligned)

struct BlockQ8_1 {
    half2 ds;       // x = d, y = d * sum(qs[0..31])
    int8_t qs[32];  // 4-byte aligned when array base is 4-byte aligned!
}; // 36 bytes

struct BlockQ4K {
    half2 dm;           // d, dmin
    uint8_t scales[12];
    uint8_t qs[128];
}; // 144 bytes (4-byte aligned)

struct BlockQ5K {
    half2 dm;           // d, dmin
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
}; // 176 bytes (4-byte aligned)

struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
}; // 210 bytes (2-byte aligned)

static_assert(sizeof(BlockQ2_0) == 18 && alignof(BlockQ2_0) == 2, "BlockQ2_0 layout");
static_assert(sizeof(BlockQ4_0) == 18 && alignof(BlockQ4_0) == 2, "BlockQ4_0 layout");
static_assert(sizeof(BlockQ4_1) == 20 && alignof(BlockQ4_1) == 4, "BlockQ4_1 layout");
static_assert(sizeof(BlockQ8_0) == 34 && alignof(BlockQ8_0) == 2, "BlockQ8_0 layout");
static_assert(sizeof(BlockQ8_1) == 36 && alignof(BlockQ8_1) == 4, "BlockQ8_1 layout");
static_assert(sizeof(BlockQ4K) == 144 && alignof(BlockQ4K) == 4, "BlockQ4K layout");
static_assert(sizeof(BlockQ5K) == 176 && alignof(BlockQ5K) == 4, "BlockQ5K layout");
static_assert(sizeof(BlockQ6K) == 210 && alignof(BlockQ6K) == 2, "BlockQ6K layout");

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + int(pa[0]) * int(pb[0]) + int(pa[1]) * int(pb[1]) + int(pa[2]) * int(pb[2]) + int(pa[3]) * int(pb[3]);
#endif
}

// Branchless load of 32-bit int from a 2-byte-aligned address (`BlockQ4_0` 18B / `BlockQ8_0` 34B / `BlockQ6K` 210B):
// MUST stay 100% branchless (`0` intra-warp divergence when even/odd blocks alternate mod-4 alignment!).
__device__ __forceinline__ int load_i32_2b(const void* p) {
    const uint16_t* u = static_cast<const uint16_t*>(p);
    return int(uint32_t(__ldg(&u[0])) | (uint32_t(__ldg(&u[1])) << 16));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset, 32));
    }
    return v;
}

__device__ __forceinline__ void decode_q4k_scale_min(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Coalesces `BlockQ4K` / `BlockQ5K` `half2 dm` + `uint8_t scales[12]` (16 bytes total) into a single
// 16-byte `uint4` load when 16B-aligned (`144 % 16 == 0`, `176 % 16 == 0`), avoiding 6-7 tiny byte/word
// PCIe transactions per super-block on zero-copy `DEVICEMAP` MoE misses while staying 0-ULP bit-exact!
__device__ __forceinline__ void load_q4k_dm_scales(
    const void* blk_ptr,
    float2& dm_out,
    int chunk64,
    uint8_t& sc0,
    uint8_t& m0,
    uint8_t& sc1,
    uint8_t& m1
) {
    uint32_t w0, w1, w2, w3;
    if ((reinterpret_cast<uintptr_t>(blk_ptr) & 15u) == 0u) {
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk_ptr);
        w0 = hdr.x;
        w1 = hdr.y;
        w2 = hdr.z;
        w3 = hdr.w;
    } else {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk_ptr);
        w0 = p32[0];
        w1 = p32[1];
        w2 = p32[2];
        w3 = p32[3];
    }
    dm_out = __half22float2(*reinterpret_cast<const half2*>(&w0));
    uint32_t sc_words[3] = {w1, w2, w3};
    const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(sc_words);
    decode_q4k_scale_min(2 * chunk64 + 0, s_bytes, sc0, m0);
    decode_q4k_scale_min(2 * chunk64 + 1, s_bytes, sc1, m1);
}

// Unpack one byte of `BlockQ2_0` (4 x 2-bit codes in 0..3) into signed int8x4 `(c - 1)` in {-1, 0, +1, +2} with zero borrow.
__device__ __forceinline__ int unpack_q2_0_byte_s8x4(uint8_t byte) {
    const uint32_t u = uint32_t(byte);
    const uint32_t p = (u & 3u) | (((u >> 2) & 3u) << 8) | (((u >> 4) & 3u) << 16) | (((u >> 6) & 3u) << 24);
    return int(((p | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}

// Dequantize one element `elem_in_row` (0..cols-1) from row `w_row` of any supported GGUF dtype.
__device__ __forceinline__ float dequant_elem(
    int dtype,
    const uint8_t* __restrict__ w_row,
    int col
) {
    switch (dtype) {
        case DTYPE_F32: {
            return reinterpret_cast<const float*>(w_row)[col];
        }
        case DTYPE_F16: {
            return __half2float(reinterpret_cast<const half*>(w_row)[col]);
        }
        case DTYPE_BF16: {
            return bf16_to_f32(reinterpret_cast<const uint16_t*>(w_row)[col]);
        }
        case DTYPE_Q4_0: {
            const int b = col >> 5;
            const int i = col & 31;
            const BlockQ4_0& blk = reinterpret_cast<const BlockQ4_0*>(w_row)[b];
            const float d = __half2float(blk.d);
            const uint8_t byte = blk.qs[i & 15];
            const int q = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            return d * float(q - 8);
        }
        case DTYPE_Q4_1: {
            const int b = col >> 5;
            const int i = col & 31;
            const BlockQ4_1& blk = reinterpret_cast<const BlockQ4_1*>(w_row)[b];
            const float2 dm = __half22float2(blk.dm);
            const uint8_t byte = blk.qs[i & 15];
            const int q = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            return dm.x * float(q) + dm.y;
        }
        case DTYPE_Q5_0: {
            const int b = col >> 5;
            const int i = col & 31;
            const BlockQ5_0& blk = reinterpret_cast<const BlockQ5_0*>(w_row)[b];
            const uint32_t qh = uint32_t(load_i32_2b(blk.qh));
            const int j = i & 15;
            const int nib = (i < 16) ? (blk.qs[j] & 0x0F) : (blk.qs[j] >> 4);
            const int hi = ((qh >> i) & 1u) << 4;
            return __half2float(blk.d) * float((nib | hi) - 16);
        }
        case DTYPE_Q5_1: {
            const int b = col >> 5;
            const int i = col & 31;
            const BlockQ5_1& blk = reinterpret_cast<const BlockQ5_1*>(w_row)[b];
            const float2 dm = __half22float2(blk.dm);
            const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
            const int j = i & 15;
            const int nib = (i < 16) ? (blk.qs[j] & 0x0F) : (blk.qs[j] >> 4);
            const int hi = ((qh >> i) & 1u) << 4;
            return dm.x * float(nib | hi) + dm.y;
        }
        case DTYPE_IQ4_NL: {
            const int b = col >> 5;
            const int i = col & 31;
            const BlockIQ4NL& blk = reinterpret_cast<const BlockIQ4NL*>(w_row)[b];
            const int nib = (i < 16) ? (blk.qs[i] & 0x0F) : (blk.qs[i - 16] >> 4);
            return __half2float(blk.d) * float(c_kvalues_iq4nl[nib]);
        }
        case DTYPE_Q3_K: {
            const int sb = col >> 8;
            const int rem = col & 255;
            const BlockQ3K& blk = reinterpret_cast<const BlockQ3K*>(w_row)[sb];
            const uint32_t a0 = uint32_t(load_i32_2b(blk.scales + 0));
            const uint32_t a1 = uint32_t(load_i32_2b(blk.scales + 4));
            const uint32_t tmp = uint32_t(load_i32_2b(blk.scales + 8));
            const uint32_t km1 = 0x03030303u;
            const uint32_t km2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            aux[0] = (a0 & km2) | ((tmp & km1) << 4);
            aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
            aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            const int is = rem >> 4; // 0..15
            const int sc = int(reinterpret_cast<const int8_t*>(aux)[is]) - 32;
            const int half128 = rem >> 7;
            const int j = (rem >> 5) & 3;
            const int l = rem & 31;
            const uint8_t m = uint8_t(1u << (4 * half128 + j));
            const int qv = int((blk.qs[half128 * 32 + l] >> (2 * j)) & 3u) - ((blk.hmask[l] & m) ? 0 : 4);
            return __half2float(blk.d) * float(sc) * float(qv);
        }
        case DTYPE_IQ4_XS: {
            const int sb = col >> 8;
            const int rem = col & 255;
            const BlockIQ4XS& blk = reinterpret_cast<const BlockIQ4XS*>(w_row)[sb];
            const int ib = rem >> 5;
            const int in32 = rem & 31;
            const int ls = int((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                         | int(((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const uint8_t qb = blk.qs[ib * 16 + (in32 & 15)];
            const int nib = (in32 < 16) ? (qb & 0x0F) : (qb >> 4);
            return __half2float(blk.d) * float(ls - 32) * float(c_kvalues_iq4nl[nib]);
        }
        case DTYPE_Q8_0: {
            const int b = col >> 5;
            const int i = col & 31;
            const BlockQ8_0& blk = reinterpret_cast<const BlockQ8_0*>(w_row)[b];
            return __half2float(blk.d) * float(blk.qs[i]);
        }
        case DTYPE_Q2_0: {
            const int b = col >> 6;
            const int in64 = col & 63;
            const BlockQ2_0& blk = reinterpret_cast<const BlockQ2_0*>(w_row)[b];
            const uint8_t byte = blk.qs[in64 >> 2];
            const int code = (byte >> (2 * (in64 & 3))) & 3;
            return __half2float(blk.d) * float(code - 1);
        }
        case DTYPE_NVFP4: {
            static constexpr float kFp4Lut[16] = {
                0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
            };
            const int b = col >> 6;
            const int in64 = col & 63;
            const int sub = in64 >> 4;
            const int idx = in64 & 15;
            const BlockNvFp4& blk = reinterpret_cast<const BlockNvFp4*>(w_row)[b];
            const uint8_t ue = blk.d[sub];
            float d = 0.0f;
            if ((ue & 0x7F) != 0 && (ue & 0x7F) != 0x7F) {
                const uint32_t exp = (ue >> 3) & 0x0F;
                const uint32_t mant = ue & 0x07;
                const float raw = (exp == 0)
                    ? (float(mant) * (1.0f / 1024.0f))
                    : __uint_as_float(((exp + 119u) << 23) | (mant << 20));
                d = (ue & 0x80) ? -raw : raw;
            }
            const uint8_t qbyte = blk.qs[sub * 8 + (idx & 7)];
            const int nib = (idx < 8) ? (qbyte & 0x0F) : (qbyte >> 4);
            return d * kFp4Lut[nib];
        }
        case DTYPE_Q4_K: {
            const int sb = col >> 8;
            const int rem = col & 255;
            const BlockQ4K& blk = reinterpret_cast<const BlockQ4K*>(w_row)[sb];
            const float2 dm = __half22float2(blk.dm);
            const int chunk64 = rem >> 6;          // 0..3
            const int in64 = rem & 63;
            const int half32 = in64 >> 5;          // 0..1
            const int l = in64 & 31;
            const int is = 2 * chunk64 + half32;
            uint8_t sc, m;
            decode_q4k_scale_min(is, blk.scales, sc, m);
            const uint8_t qbyte = blk.qs[chunk64 * 32 + l];
            const int q = (half32 == 0) ? (qbyte & 0x0F) : (qbyte >> 4);
            return dm.x * float(sc) * float(q) - dm.y * float(m);
        }
        case DTYPE_Q5_K: {
            const int sb = col >> 8;
            const int rem = col & 255;
            const BlockQ5K& blk = reinterpret_cast<const BlockQ5K*>(w_row)[sb];
            const float2 dm = __half22float2(blk.dm);
            const int chunk64 = rem >> 6;
            const int in64 = rem & 63;
            const int half32 = in64 >> 5;
            const int l = in64 & 31;
            const int is = 2 * chunk64 + half32;
            uint8_t sc, m;
            decode_q4k_scale_min(is, blk.scales, sc, m);
            const uint8_t qbyte = blk.qs[chunk64 * 32 + l];
            const int ql = (half32 == 0) ? (qbyte & 0x0F) : (qbyte >> 4);
            const int bit = chunk64 * 2 + half32;
            const int qh = ((blk.qh[l] >> bit) & 1) << 4;
            return dm.x * float(sc) * float(ql | qh) - dm.y * float(m);
        }
        case DTYPE_Q6_K: {
            const int sb = col >> 8;
            const int rem = col & 255;
            const BlockQ6K& blk = reinterpret_cast<const BlockQ6K*>(w_row)[sb];
            const float d = __half2float(blk.d);
            const int half128 = rem >> 7;       // 0..1
            const int in128 = rem & 127;
            const int quad = in128 >> 5;        // 0..3
            const int l = in128 & 31;
            const uint8_t* ql_ptr = blk.ql + half128 * 64;
            const uint8_t* qh_ptr = blk.qh + half128 * 32;
            const int8_t* sc_ptr = blk.scales + half128 * 8;
            int q_low = 0;
            if (quad == 0) q_low = ql_ptr[l] & 0x0F;
            else if (quad == 1) q_low = ql_ptr[l + 32] & 0x0F;
            else if (quad == 2) q_low = ql_ptr[l] >> 4;
            else q_low = ql_ptr[l + 32] >> 4;
            const int q_high = ((qh_ptr[l] >> (2 * quad)) & 3) << 4;
            const int q = (q_low | q_high) - 32;
            const int sc = int(sc_ptr[(l >> 4) + 2 * quad]);
            return d * float(sc) * float(q);
        }
        default:
            return 0.0f;
    }
}

// ============================================================================
// ADR-041 / ADR-042: Register-Templated Multi-Token MMVQ Helpers (0-byte
// __local_depot, 1-warp & 4-warp cooperative) and Native INT8 Tensor Core
// (`m16n8k32.s8`) / `dp4a` 2-Stage Pipelined MMQ Quantized GEMM
// ============================================================================

#define MMVQ_MAX_TOK 16

// Shared 4-warp cooperative multi-token epilogue reduction (used by 2D-chunked `mmvq_float_f32`!)
template<int MAX_T>
static __device__ __forceinline__ void mmvq_coop4w_reduce_store(
    float (&acc)[MAX_T],
    float* __restrict__ partial_flat,
    float* __restrict__ out,
    int row,
    int rows,
    int n_tok,
    int warp_id,
    int lane
) {
    if (warp_id > 0) {
        float* wp = partial_flat + (warp_id - 1) * (MMVQ_MAX_TOK * 32);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) wp[t * 32 + lane] = acc[t];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                float sum = acc[t]
                    + partial_flat[0 * (MMVQ_MAX_TOK * 32) + t * 32 + lane]
                    + partial_flat[1 * (MMVQ_MAX_TOK * 32) + t * 32 + lane]
                    + partial_flat[2 * (MMVQ_MAX_TOK * 32) + t * 32 + lane];
                sum = warp_reduce_sum(sum);
                if (lane == 0) out[size_t(t) * rows + row] = sum;
            }
        }
    }
}

template<int MAX_T>
static __device__ __forceinline__ void mmvq_q4_0_multi(
    const BlockQ4_0* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_blocks,
    int n_tok,
    int lane
) {
    const int iqs = 2 * (lane & 1);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = lane >> 1; kbx < n_blocks; kbx += 16) {
        const BlockQ4_0& wb = w_row[kbx];
        const float d_w = __half2float(__ldg(&wb.d));
        const int v0 = load_i32_2b(wb.qs + 4 * iqs);
        const int v1 = load_i32_2b(wb.qs + 4 * (iqs + 1));
        const int lo0 = v0 & 0x0F0F0F0F;
        const int hi0 = (v0 >> 4) & 0x0F0F0F0F;
        const int lo1 = v1 & 0x0F0F0F0F;
        const int hi1 = (v1 >> 4) & 0x0F0F0F0F;

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
                const float2 ds = __half22float2(__ldg(&xb.ds));
                const int* xqs = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
                sumi = dp4a_i8(lo0, __ldg(&xqs[iqs]), sumi);
                sumi = dp4a_i8(hi0, __ldg(&xqs[iqs + 4]), sumi);
                sumi = dp4a_i8(lo1, __ldg(&xqs[iqs + 1]), sumi);
                sumi = dp4a_i8(hi1, __ldg(&xqs[iqs + 5]), sumi);
                acc[t] += d_w * (float(sumi) * ds.x - 4.0f * ds.y);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

template<int MAX_T>
static __device__ __forceinline__ void mmvq_q4_1_multi(
    const BlockQ4_1* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_blocks,
    int n_tok,
    int lane
) {
    const int iqs = 2 * (lane & 1);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = lane >> 1; kbx < n_blocks; kbx += 16) {
        const BlockQ4_1& wb = w_row[kbx];
        const float2 dm = __half22float2(__ldg(&wb.dm));
        const int* wqs = reinterpret_cast<const int*>(wb.qs);
        const int v0 = __ldg(&wqs[iqs]);
        const int v1 = __ldg(&wqs[iqs + 1]);
        const int lo0 = v0 & 0x0F0F0F0F;
        const int hi0 = (v0 >> 4) & 0x0F0F0F0F;
        const int lo1 = v1 & 0x0F0F0F0F;
        const int hi1 = (v1 >> 4) & 0x0F0F0F0F;

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
                const float2 ds = __half22float2(__ldg(&xb.ds));
                const int* xqs = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
                sumi = dp4a_i8(lo0, __ldg(&xqs[iqs]), sumi);
                sumi = dp4a_i8(hi0, __ldg(&xqs[iqs + 4]), sumi);
                sumi = dp4a_i8(lo1, __ldg(&xqs[iqs + 1]), sumi);
                sumi = dp4a_i8(hi1, __ldg(&xqs[iqs + 5]), sumi);
                acc[t] += dm.x * ds.x * float(sumi) + 0.5f * dm.y * ds.y;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

template<int MAX_T>
static __device__ __forceinline__ void mmvq_q8_0_multi(
    const BlockQ8_0* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_blocks,
    int n_tok,
    int lane
) {
    const int iqs = 2 * (lane & 3);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = lane >> 2; kbx < n_blocks; kbx += 8) {
        const BlockQ8_0& wb = w_row[kbx];
        const float d_w = __half2float(__ldg(&wb.d));
        const int w0 = load_i32_2b(wb.qs + 4 * iqs);
        const int w1 = load_i32_2b(wb.qs + 4 * (iqs + 1));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
                const int* xqs = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
                sumi = dp4a_i8(w0, __ldg(&xqs[iqs]), sumi);
                sumi = dp4a_i8(w1, __ldg(&xqs[iqs + 1]), sumi);
                acc[t] += d_w * __low2float(__ldg(&xb.ds)) * float(sumi);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

// `ADR-047` (`B-P1-1`): 4-warp cooperative `Q8_0 x Q8_1` MMVQ for `n_tok = 1..4` (`0-ULP` bit-exact
// between `n_tok = 1` and `n_tok = 2..4`!). Saturates SMs on narrow/long-K projections (`hc_down_inject [260, 8192]`).
template<int MAX_T>
static __device__ __forceinline__ void mmvq_q8_0_coop4w(
    float (*partial)[3][32],
    const BlockQ8_0* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_blocks,
    int n_tok,
    int lane,
    int warp_id
) {
    const int tid = warp_id * 32 + lane;
    const int iqs = 2 * (tid & 3);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = tid >> 2; kbx < n_blocks; kbx += 32) {
        const BlockQ8_0& wb = w_row[kbx];
        const float d_w = __half2float(__ldg(&wb.d));
        const int w0 = load_i32_2b(wb.qs + 4 * iqs);
        const int w1 = load_i32_2b(wb.qs + 4 * (iqs + 1));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
                const int* xqs = reinterpret_cast<const int*>(xb.qs);
                int sumi = 0;
                sumi = dp4a_i8(w0, __ldg(&xqs[iqs]), sumi);
                sumi = dp4a_i8(w1, __ldg(&xqs[iqs + 1]), sumi);
                acc[t] += d_w * __low2float(__ldg(&xb.ds)) * float(sumi);
            }
        }
    }

    if (warp_id > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) partial[t][warp_id - 1][lane] = acc[t];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                float s = acc[t];
                s += partial[t][0][lane] + partial[t][1][lane] + partial[t][2][lane];
                s = warp_reduce_sum(s);
                if (lane == 0) out[size_t(t) * rows + row] = s;
            }
        }
    }
}

template<int MAX_T>
static __device__ __forceinline__ void mmvq_q4_k_multi(
    const BlockQ4K* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_sb,
    int n_q8,
    int n_tok,
    int lane
) {
    const int chunk64 = lane >> 3;
    const int q_idx = lane & 7;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const BlockQ4K& blk = w_row[sb];
        const float2 dm = __half22float2(__ldg(&blk.dm));
        uint8_t sc0, m0, sc1, m1;
        decode_q4k_scale_min(2 * chunk64 + 0, blk.scales, sc0, m0);
        decode_q4k_scale_min(2 * chunk64 + 1, blk.scales, sc1, m1);
        const int packed = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
        const int q_lo = packed & 0x0F0F0F0F;
        const int q_hi = (packed >> 4) & 0x0F0F0F0F;

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1* x_sb = xq + size_t(t) * n_q8 + sb * 8;
                const BlockQ8_1& xb0 = x_sb[2 * chunk64 + 0];
                const BlockQ8_1& xb1 = x_sb[2 * chunk64 + 1];
                const int dot0 = dp4a_i8(q_lo, __ldg(&reinterpret_cast<const int*>(xb0.qs)[q_idx]), 0);
                const int dot1 = dp4a_i8(q_hi, __ldg(&reinterpret_cast<const int*>(xb1.qs)[q_idx]), 0);
                const float2 ds0 = __half22float2(__ldg(&xb0.ds));
                const float2 ds1 = __half22float2(__ldg(&xb1.ds));
                float term = dm.x * (float(sc0) * ds0.x * float(dot0) + float(sc1) * ds1.x * float(dot1));
                if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
                acc[t] += term;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

template<int MAX_T>
static __device__ __forceinline__ void mmvq_q5_k_multi(
    const BlockQ5K* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_sb,
    int n_q8,
    int n_tok,
    int lane
) {
    const int chunk64 = lane >> 3;
    const int q_idx = lane & 7;
    const int bit0 = 2 * chunk64;
    const int bit1 = 2 * chunk64 + 1;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const BlockQ5K& blk = w_row[sb];
        const float2 dm = __half22float2(__ldg(&blk.dm));
        uint8_t sc0, m0, sc1, m1;
        decode_q4k_scale_min(bit0, blk.scales, sc0, m0);
        decode_q4k_scale_min(bit1, blk.scales, sc1, m1);
        const int packed = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
        const int qh4 = __ldg(&reinterpret_cast<const int*>(blk.qh)[q_idx]);
        const int q0 = (packed & 0x0F0F0F0F) | (((qh4 >> bit0) & 0x01010101) << 4);
        const int q1 = ((packed >> 4) & 0x0F0F0F0F) | (((qh4 >> bit1) & 0x01010101) << 4);

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1* x_sb = xq + size_t(t) * n_q8 + sb * 8;
                const BlockQ8_1& xb0 = x_sb[bit0];
                const BlockQ8_1& xb1 = x_sb[bit1];
                const int dot0 = dp4a_i8(q0, __ldg(&reinterpret_cast<const int*>(xb0.qs)[q_idx]), 0);
                const int dot1 = dp4a_i8(q1, __ldg(&reinterpret_cast<const int*>(xb1.qs)[q_idx]), 0);
                const float2 ds0 = __half22float2(__ldg(&xb0.ds));
                const float2 ds1 = __half22float2(__ldg(&xb1.ds));
                float term = dm.x * (float(sc0) * ds0.x * float(dot0) + float(sc1) * ds1.x * float(dot1));
                if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
                acc[t] += term;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

template<int MAX_T>
static __device__ __forceinline__ void mmvq_q6_k_multi(
    const BlockQ6K* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int row,
    int rows,
    int n_sb,
    int n_q8,
    int n_tok,
    int lane
) {
    const int half128 = lane >> 4;
    const int sub_pair = (lane >> 3) & 1;
    const int q_idx = lane & 7;
    const int sc_half = q_idx >> 2;
    const int quad_a = sub_pair;
    const int quad_b = sub_pair + 2;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const BlockQ6K& blk = w_row[sb];
        const float d = __half2float(__ldg(&blk.d));
        const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
        const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
        const int8_t* sc_ptr = blk.scales + half128 * 8;
        const int qa_raw = (ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4);
        const int qb_raw = ((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4);
        const int qa = (qa_raw + 0x60606060) ^ 0x80808080;
        const int qb = (qb_raw + 0x60606060) ^ 0x80808080;
        const float sca = float(__ldg(&sc_ptr[sc_half + 2 * quad_a]));
        const float scb = float(__ldg(&sc_ptr[sc_half + 2 * quad_b]));

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const BlockQ8_1* x_sb = xq + size_t(t) * n_q8 + sb * 8 + half128 * 4;
                const BlockQ8_1& xba = x_sb[quad_a];
                const BlockQ8_1& xbb = x_sb[quad_b];
                const int dota = dp4a_i8(qa, __ldg(&reinterpret_cast<const int*>(xba.qs)[q_idx]), 0);
                const int dotb = dp4a_i8(qb, __ldg(&reinterpret_cast<const int*>(xbb.qs)[q_idx]), 0);
                acc[t] += d * (sca * __low2float(__ldg(&xba.ds)) * float(dota) + scb * __low2float(__ldg(&xbb.ds)) * float(dotb));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

// 4-warp cooperative 128-bit vectorized float (`F32`/`BF16`/`F16`) multi-token helper (`0` `__local_depot`)
template<int MAX_T>
static __device__ __forceinline__ void mmvq_float_coop4w_multi(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ x,
    float* __restrict__ out,
    float* __restrict__ partial_flat,
    int dtype,
    int row,
    int rows,
    int cols,
    int b_tok,
    int warp_id,
    int lane
) {
    const int tid = warp_id * 32 + lane;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if (dtype == DTYPE_F32) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n4 = cols >> 2;
        for (int i = tid; i < n4; i += 128) {
            const float4 wv = __ldg(&w4[i]);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < b_tok) {
                    const float4 xv = __ldg(&x4[size_t(t) * n4 + i]);
                    acc[t] = fmaf(wv.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv.w, xv.w, acc[t]);
                }
            }
        }
    } else if (dtype == DTYPE_BF16) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n8 = cols >> 3;
        const int n4 = cols >> 2;
        for (int i = tid; i < n8; i += 128) {
            const uint4 wv = __ldg(&w8[i]);
            const float wf0 = bf16_to_f32(uint16_t(wv.x & 0xFFFFu));
            const float wf1 = bf16_to_f32(uint16_t(wv.x >> 16));
            const float wf2 = bf16_to_f32(uint16_t(wv.y & 0xFFFFu));
            const float wf3 = bf16_to_f32(uint16_t(wv.y >> 16));
            const float wf4 = bf16_to_f32(uint16_t(wv.z & 0xFFFFu));
            const float wf5 = bf16_to_f32(uint16_t(wv.z >> 16));
            const float wf6 = bf16_to_f32(uint16_t(wv.w & 0xFFFFu));
            const float wf7 = bf16_to_f32(uint16_t(wv.w >> 16));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < b_tok) {
                    const float4 xa = __ldg(&x4[size_t(t) * n4 + 2 * i + 0]);
                    const float4 xb = __ldg(&x4[size_t(t) * n4 + 2 * i + 1]);
                    acc[t] = fmaf(wf0, xa.x, acc[t]);
                    acc[t] = fmaf(wf1, xa.y, acc[t]);
                    acc[t] = fmaf(wf2, xa.z, acc[t]);
                    acc[t] = fmaf(wf3, xa.w, acc[t]);
                    acc[t] = fmaf(wf4, xb.x, acc[t]);
                    acc[t] = fmaf(wf5, xb.y, acc[t]);
                    acc[t] = fmaf(wf6, xb.z, acc[t]);
                    acc[t] = fmaf(wf7, xb.w, acc[t]);
                }
            }
        }
    } else {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n8 = cols >> 3;
        const int n4 = cols >> 2;
        for (int i = tid; i < n8; i += 128) {
            const uint4 wv = __ldg(&w8[i]);
            const float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            const float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            const float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            const float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < b_tok) {
                    const float4 xa = __ldg(&x4[size_t(t) * n4 + 2 * i + 0]);
                    const float4 xb = __ldg(&x4[size_t(t) * n4 + 2 * i + 1]);
                    acc[t] = fmaf(h0.x, xa.x, acc[t]);
                    acc[t] = fmaf(h0.y, xa.y, acc[t]);
                    acc[t] = fmaf(h1.x, xa.z, acc[t]);
                    acc[t] = fmaf(h1.y, xa.w, acc[t]);
                    acc[t] = fmaf(h2.x, xb.x, acc[t]);
                    acc[t] = fmaf(h2.y, xb.y, acc[t]);
                    acc[t] = fmaf(h3.x, xb.z, acc[t]);
                    acc[t] = fmaf(h3.y, xb.w, acc[t]);
                }
            }
        }
    }

    mmvq_coop4w_reduce_store<MAX_T>(acc, partial_flat, out, row, rows, b_tok, warp_id, lane);
}

// Register-templated 1-warp fallback for `mmvq_float_f32` (`cols < 1024` or unaligned, `0` `__local_depot`)
template<int MAX_T>
static __device__ __forceinline__ void mmvq_float_1w_multi(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ x,
    float* __restrict__ out,
    int dtype,
    int row,
    int rows,
    int cols,
    int b_tok,
    int lane
) {
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if (dtype == DTYPE_F16) {
        const half2* wh2 = reinterpret_cast<const half2*>(w_row);
        const int n2 = cols >> 1;
        for (int i = lane; i < n2; i += 32) {
            const float2 wf = __half22float2(wh2[i]);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < b_tok) {
                    const float* xt = x + size_t(t) * cols + 2 * i;
                    acc[t] = fmaf(wf.x, xt[0], fmaf(wf.y, xt[1], acc[t]));
                }
            }
        }
    } else if (dtype == DTYPE_BF16) {
        const uint32_t* wb2 = reinterpret_cast<const uint32_t*>(w_row);
        const int n2 = cols >> 1;
        for (int i = lane; i < n2; i += 32) {
            const uint32_t p = wb2[i];
            const float w0 = bf16_to_f32(uint16_t(p & 0xFFFFu));
            const float w1 = bf16_to_f32(uint16_t(p >> 16));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < b_tok) {
                    const float* xt = x + size_t(t) * cols + 2 * i;
                    acc[t] = fmaf(w0, xt[0], fmaf(w1, xt[1], acc[t]));
                }
            }
        }
    } else {
        const float* wf = reinterpret_cast<const float*>(w_row);
        for (int c = lane; c < cols; c += 32) {
            const float wv = wf[c];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < b_tok) {
                    acc[t] = fmaf(wv, x[size_t(t) * cols + c], acc[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < b_tok) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) out[size_t(t) * rows + row] = sum;
        }
    }
}

static constexpr int SMEM_MMQ_STRIDE4 = 12; // 12 int32s (48B = 3x int4) -> 16B aligned + zero bank conflicts

#if __CUDA_ARCH__ < 800
// Bit-exact `16x8x32` signed int8 dot products via `dp4a_i8` on sm_75 (sm_80+ uses `mma_m16n8k32_s8_regs`).
static __device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0,
    int& d1,
    int& d2,
    int& d3,
    const int32_t* __restrict__ smem_w_row0,
    const int32_t* __restrict__ smem_x_tok0,
    int lane
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int wa0 = smem_w_row0[g * SMEM_MMQ_STRIDE4 + kk];
        const int wa1 = smem_w_row0[(g + 8) * SMEM_MMQ_STRIDE4 + kk];
        const int xb0 = smem_x_tok0[(2 * t + 0) * SMEM_MMQ_STRIDE4 + kk];
        const int xb1 = smem_x_tok0[(2 * t + 1) * SMEM_MMQ_STRIDE4 + kk];
        d0 = dp4a_i8(wa0, xb0, d0);
        d1 = dp4a_i8(wa0, xb1, d1);
        d2 = dp4a_i8(wa1, xb0, d2);
        d3 = dp4a_i8(wa1, xb1, d3);
    }
}
#endif

// Unpacks one 32-element quantized weight block `(r, kb)` directly into 16B-aligned SMEM
// (`2 x int4` = 8 signed int8x4 words) using aligned 32-bit `__ldg` loads + `__funnelshift_r`.
static __device__ __forceinline__ void unpack_mmq_w_block(
    int32_t* __restrict__ dst_i32,
    float& dw,
    float& mw,
    const uint8_t* __restrict__ w_bytes,
    int dtype,
    int r,
    int rows,
    int kb,
    int n_blocks,
    size_t row_bytes
) {
    int4* dst4 = reinterpret_cast<int4*>(dst_i32);
    if (r >= rows || kb >= n_blocks) {
        dst4[0] = make_int4(0, 0, 0, 0);
        dst4[1] = make_int4(0, 0, 0, 0);
        dw = 0.0f;
        mw = 0.0f;
        return;
    }
    const uint8_t* w_row = w_bytes + size_t(r) * row_bytes;
    if (dtype == DTYPE_Q4_0) {
        const BlockQ4_0& wb = reinterpret_cast<const BlockQ4_0*>(w_row)[kb];
        dw = __half2float(__ldg(&wb.d));
        mw = -8.0f * dw;
        const uint32_t v0 = uint32_t(load_i32_2b(wb.qs + 0));
        const uint32_t v1 = uint32_t(load_i32_2b(wb.qs + 4));
        const uint32_t v2 = uint32_t(load_i32_2b(wb.qs + 8));
        const uint32_t v3 = uint32_t(load_i32_2b(wb.qs + 12));
        dst4[0] = make_int4(
            int32_t(v0 & 0x0F0F0F0Fu),
            int32_t(v1 & 0x0F0F0F0Fu),
            int32_t(v2 & 0x0F0F0F0Fu),
            int32_t(v3 & 0x0F0F0F0Fu)
        );
        dst4[1] = make_int4(
            int32_t((v0 >> 4) & 0x0F0F0F0Fu),
            int32_t((v1 >> 4) & 0x0F0F0F0Fu),
            int32_t((v2 >> 4) & 0x0F0F0F0Fu),
            int32_t((v3 >> 4) & 0x0F0F0F0Fu)
        );
    } else if (dtype == DTYPE_Q4_1) {
        const BlockQ4_1& wb = reinterpret_cast<const BlockQ4_1*>(w_row)[kb];
        const float2 dm = __half22float2(__ldg(&wb.dm));
        dw = dm.x;
        mw = dm.y;
        const uint32_t* wqs = reinterpret_cast<const uint32_t*>(wb.qs);
        const uint32_t v0 = __ldg(&wqs[0]), v1 = __ldg(&wqs[1]), v2 = __ldg(&wqs[2]), v3 = __ldg(&wqs[3]);
        dst4[0] = make_int4(
            int32_t(v0 & 0x0F0F0F0Fu),
            int32_t(v1 & 0x0F0F0F0Fu),
            int32_t(v2 & 0x0F0F0F0Fu),
            int32_t(v3 & 0x0F0F0F0Fu)
        );
        dst4[1] = make_int4(
            int32_t((v0 >> 4) & 0x0F0F0F0Fu),
            int32_t((v1 >> 4) & 0x0F0F0F0Fu),
            int32_t((v2 >> 4) & 0x0F0F0F0Fu),
            int32_t((v3 >> 4) & 0x0F0F0F0Fu)
        );
    } else if (dtype == DTYPE_Q8_0) {
        const BlockQ8_0& wb = reinterpret_cast<const BlockQ8_0*>(w_row)[kb];
        dw = __half2float(__ldg(&wb.d));
        mw = 0.0f;
        dst4[0] = make_int4(
            load_i32_2b(wb.qs + 0), load_i32_2b(wb.qs + 4),
            load_i32_2b(wb.qs + 8), load_i32_2b(wb.qs + 12)
        );
        dst4[1] = make_int4(
            load_i32_2b(wb.qs + 16), load_i32_2b(wb.qs + 20),
            load_i32_2b(wb.qs + 24), load_i32_2b(wb.qs + 28)
        );
    } else if (dtype == DTYPE_Q4_K) {
        const int sb = kb >> 3;
        const int rem = kb & 7;
        const int chunk64 = rem >> 1;
        const int half32 = rem & 1;
        const BlockQ4K& blk = reinterpret_cast<const BlockQ4K*>(w_row)[sb];
        const float2 dm = __half22float2(__ldg(&blk.dm));
        uint8_t sc, mn;
        decode_q4k_scale_min(rem, blk.scales, sc, mn);
        dw = dm.x * float(sc);
        mw = -dm.y * float(mn);
        const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(blk.qs + chunk64 * 32);
        const uint32_t sh = half32 ? 4u : 0u;
        dst4[0] = make_int4(
            int32_t((__ldg(&qs4[0]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[1]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[2]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[3]) >> sh) & 0x0F0F0F0Fu)
        );
        dst4[1] = make_int4(
            int32_t((__ldg(&qs4[4]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[5]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[6]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[7]) >> sh) & 0x0F0F0F0Fu)
        );
    } else { // DTYPE_Q5_K
        const int sb = kb >> 3;
        const int rem = kb & 7;
        const int chunk64 = rem >> 1;
        const int half32 = rem & 1;
        const BlockQ5K& blk = reinterpret_cast<const BlockQ5K*>(w_row)[sb];
        const float2 dm = __half22float2(__ldg(&blk.dm));
        uint8_t sc, mn;
        decode_q4k_scale_min(rem, blk.scales, sc, mn);
        dw = dm.x * float(sc);
        mw = -dm.y * float(mn);
        const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(blk.qs + chunk64 * 32);
        const uint32_t* qh4 = reinterpret_cast<const uint32_t*>(blk.qh);
        const uint32_t sh = half32 ? 4u : 0u;
        dst4[0] = make_int4(
            int32_t(((__ldg(&qs4[0]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[0]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[1]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[1]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[2]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[2]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[3]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[3]) >> rem) & 0x01010101u) << 4))
        );
        dst4[1] = make_int4(
            int32_t(((__ldg(&qs4[4]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[4]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[5]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[5]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[6]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[6]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[7]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[7]) >> rem) & 0x01010101u) << 4))
        );
    }
}

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void mma_m16n8k32_s8_regs(
    int& d0,
    int& d1,
    int& d2,
    int& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
}
#endif

// Compile-time `DTYPE`-specialized 32-element weight block unpacker into 16B-aligned SMEM
// (`0` runtime dtype branches inside the inner `kb0` loop!).
template<int DTYPE>
static __device__ __forceinline__ void unpack_mmq_w_block_typed(
    int32_t* __restrict__ dst_i32,
    float& dw,
    float& mw,
    const uint8_t* __restrict__ w_bytes,
    int r,
    int rows,
    int kb,
    int n_blocks,
    size_t row_bytes
) {
    int4* dst4 = reinterpret_cast<int4*>(dst_i32);
    if (r >= rows || kb >= n_blocks) {
        dst4[0] = make_int4(0, 0, 0, 0);
        dst4[1] = make_int4(0, 0, 0, 0);
        dw = 0.0f;
        mw = 0.0f;
        return;
    }
    const uint8_t* w_row = w_bytes + size_t(r) * row_bytes;
    if (DTYPE == DTYPE_Q4_0) {
        const BlockQ4_0& wb = reinterpret_cast<const BlockQ4_0*>(w_row)[kb];
        dw = __half2float(__ldg(&wb.d));
        mw = -8.0f * dw;
        const uint32_t v0 = uint32_t(load_i32_2b(wb.qs + 0));
        const uint32_t v1 = uint32_t(load_i32_2b(wb.qs + 4));
        const uint32_t v2 = uint32_t(load_i32_2b(wb.qs + 8));
        const uint32_t v3 = uint32_t(load_i32_2b(wb.qs + 12));
        dst4[0] = make_int4(
            int32_t(v0 & 0x0F0F0F0Fu),
            int32_t(v1 & 0x0F0F0F0Fu),
            int32_t(v2 & 0x0F0F0F0Fu),
            int32_t(v3 & 0x0F0F0F0Fu)
        );
        dst4[1] = make_int4(
            int32_t((v0 >> 4) & 0x0F0F0F0Fu),
            int32_t((v1 >> 4) & 0x0F0F0F0Fu),
            int32_t((v2 >> 4) & 0x0F0F0F0Fu),
            int32_t((v3 >> 4) & 0x0F0F0F0Fu)
        );
    } else if (DTYPE == DTYPE_Q4_1) {
        const BlockQ4_1& wb = reinterpret_cast<const BlockQ4_1*>(w_row)[kb];
        const float2 dm = __half22float2(__ldg(&wb.dm));
        dw = dm.x;
        mw = dm.y;
        const uint32_t* wqs = reinterpret_cast<const uint32_t*>(wb.qs);
        const uint32_t v0 = __ldg(&wqs[0]), v1 = __ldg(&wqs[1]), v2 = __ldg(&wqs[2]), v3 = __ldg(&wqs[3]);
        dst4[0] = make_int4(
            int32_t(v0 & 0x0F0F0F0Fu),
            int32_t(v1 & 0x0F0F0F0Fu),
            int32_t(v2 & 0x0F0F0F0Fu),
            int32_t(v3 & 0x0F0F0F0Fu)
        );
        dst4[1] = make_int4(
            int32_t((v0 >> 4) & 0x0F0F0F0Fu),
            int32_t((v1 >> 4) & 0x0F0F0F0Fu),
            int32_t((v2 >> 4) & 0x0F0F0F0Fu),
            int32_t((v3 >> 4) & 0x0F0F0F0Fu)
        );
    } else if (DTYPE == DTYPE_Q8_0) {
        const BlockQ8_0& wb = reinterpret_cast<const BlockQ8_0*>(w_row)[kb];
        dw = __half2float(__ldg(&wb.d));
        mw = 0.0f;
        dst4[0] = make_int4(
            load_i32_2b(wb.qs + 0), load_i32_2b(wb.qs + 4),
            load_i32_2b(wb.qs + 8), load_i32_2b(wb.qs + 12)
        );
        dst4[1] = make_int4(
            load_i32_2b(wb.qs + 16), load_i32_2b(wb.qs + 20),
            load_i32_2b(wb.qs + 24), load_i32_2b(wb.qs + 28)
        );
    } else if (DTYPE == DTYPE_Q4_K) {
        const int sb = kb >> 3;
        const int rem = kb & 7;
        const int chunk64 = rem >> 1;
        const int half32 = rem & 1;
        const BlockQ4K& blk = reinterpret_cast<const BlockQ4K*>(w_row)[sb];
        const float2 dm = __half22float2(__ldg(&blk.dm));
        uint8_t sc, mn;
        decode_q4k_scale_min(rem, blk.scales, sc, mn);
        dw = dm.x * float(sc);
        mw = -dm.y * float(mn);
        const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(blk.qs + chunk64 * 32);
        const uint32_t sh = half32 ? 4u : 0u;
        dst4[0] = make_int4(
            int32_t((__ldg(&qs4[0]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[1]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[2]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[3]) >> sh) & 0x0F0F0F0Fu)
        );
        dst4[1] = make_int4(
            int32_t((__ldg(&qs4[4]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[5]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[6]) >> sh) & 0x0F0F0F0Fu),
            int32_t((__ldg(&qs4[7]) >> sh) & 0x0F0F0F0Fu)
        );
    } else { // DTYPE_Q5_K
        const int sb = kb >> 3;
        const int rem = kb & 7;
        const int chunk64 = rem >> 1;
        const int half32 = rem & 1;
        const BlockQ5K& blk = reinterpret_cast<const BlockQ5K*>(w_row)[sb];
        const float2 dm = __half22float2(__ldg(&blk.dm));
        uint8_t sc, mn;
        decode_q4k_scale_min(rem, blk.scales, sc, mn);
        dw = dm.x * float(sc);
        mw = -dm.y * float(mn);
        const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(blk.qs + chunk64 * 32);
        const uint32_t* qh4 = reinterpret_cast<const uint32_t*>(blk.qh);
        const uint32_t sh = half32 ? 4u : 0u;
        dst4[0] = make_int4(
            int32_t(((__ldg(&qs4[0]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[0]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[1]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[1]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[2]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[2]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[3]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[3]) >> rem) & 0x01010101u) << 4))
        );
        dst4[1] = make_int4(
            int32_t(((__ldg(&qs4[4]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[4]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[5]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[5]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[6]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[6]) >> rem) & 0x01010101u) << 4)),
            int32_t(((__ldg(&qs4[7]) >> sh) & 0x0F0F0F0Fu) | (((__ldg(&qh4[7]) >> rem) & 0x01010101u) << 4))
        );
    }
}

// Compile-time `DTYPE`-specialized `BM=128, BN=64, BK=64` MMQ main loop with hoisted `A`/`B`/`dx`
// register fragments (`-75%` weight `LDS`, `-50%` activation `LDS`, `0` runtime dtype branches!).
// Receives caller's single 21.5 KiB SMEM buffers so SMEM is NOT duplicated across instantiations.
template<int DTYPE>
static __device__ __forceinline__ void mmq_bn64_typed_loop(
    float (&acc)[2][4][4],
    int32_t (*smem_w)[128][SMEM_MMQ_STRIDE4],
    int32_t (*smem_x)[64][SMEM_MMQ_STRIDE4],
    float (*smem_dw)[128],
    float (*smem_mw)[128],
    float2 (*smem_dx)[64],
    const uint8_t* __restrict__ w_bytes,
    const BlockQ8_1* __restrict__ xq,
    int rows,
    int n_blocks,
    size_t row_bytes,
    int n_tok,
    int row_base,
    int tok_base,
    int warp_m,
    int warp_n,
    int lane,
    int tid
) {
    const int g = lane >> 2;
    const int t_in = lane & 3;
    const int r_load = tid >> 1; // 0..127
    const int b_load = tid & 1;  // 0..1
    constexpr bool HAS_MIN = (DTYPE != DTYPE_Q8_0);
    constexpr bool STORE_MW = (DTYPE != DTYPE_Q8_0 && DTYPE != DTYPE_Q4_0);

    for (int kb0 = 0; kb0 < n_blocks; kb0 += 2) {
        // 256 threads load 128x2 = 256 weight blocks (100% threads active, coalesced adjacent pairs!)
        {
            float dw, mw;
            unpack_mmq_w_block_typed<DTYPE>(
                smem_w[b_load][r_load],
                dw,
                mw,
                w_bytes,
                row_base + r_load,
                rows,
                kb0 + b_load,
                n_blocks,
                row_bytes
            );
            smem_dw[b_load][r_load] = dw;
            if (STORE_MW) smem_mw[b_load][r_load] = mw;
        }
        // 128 threads load 64x2 = 128 activation BlockQ8_1 blocks (2x int4 SMEM stores!)
        if (tid < 128) {
            const int t_load = tid >> 1;
            const int tok = tok_base + t_load;
            const int kb = kb0 + b_load;
            int4* xdst4 = reinterpret_cast<int4*>(smem_x[b_load][t_load]);
            if (tok < n_tok && kb < n_blocks) {
                const BlockQ8_1& xb = xq[size_t(tok) * n_blocks + kb];
                const int32_t* xqs = reinterpret_cast<const int32_t*>(xb.qs);
                xdst4[0] = make_int4(__ldg(&xqs[0]), __ldg(&xqs[1]), __ldg(&xqs[2]), __ldg(&xqs[3]));
                xdst4[1] = make_int4(__ldg(&xqs[4]), __ldg(&xqs[5]), __ldg(&xqs[6]), __ldg(&xqs[7]));
                smem_dx[b_load][t_load] = __half22float2(__ldg(&xb.ds));
            } else {
                xdst4[0] = make_int4(0, 0, 0, 0);
                xdst4[1] = make_int4(0, 0, 0, 0);
                smem_dx[b_load][t_load] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b_sub = 0; b_sub < 2; ++b_sub) {
#if __CUDA_ARCH__ >= 800
            // Hoist B fragments & activation scales ONCE across both `mr = 0..1` (`-50%` X/dx LDS!)
            uint32_t b0_reg[4], b1_reg[4];
            float2 dx0_reg[4], dx1_reg[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tok_off = warp_n * 32 + nt * 8;
                const int32_t* xb = &smem_x[b_sub][tok_off][0];
                b0_reg[nt] = uint32_t(xb[g * SMEM_MMQ_STRIDE4 + t_in]);
                b1_reg[nt] = uint32_t(xb[g * SMEM_MMQ_STRIDE4 + 4 + t_in]);
                const int t0 = tok_off + 2 * t_in;
                dx0_reg[nt] = smem_dx[b_sub][t0];
                dx1_reg[nt] = smem_dx[b_sub][t0 + 1];
            }
#pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                const int r_tile = warp_m * 32 + mr * 16;
                const int r_m0 = r_tile + g;
                const int r_m1 = r_m0 + 8;
                const float dw0 = smem_dw[b_sub][r_m0];
                const float dw1 = smem_dw[b_sub][r_m1];
                const float mw0 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw0) : (STORE_MW ? smem_mw[b_sub][r_m0] : 0.0f);
                const float mw1 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw1) : (STORE_MW ? smem_mw[b_sub][r_m1] : 0.0f);
                // Hoist A fragments ONCE across all `nt = 0..3` (`-75%` W LDS!)
                const int32_t* w_base = &smem_w[b_sub][r_tile][0];
                const uint32_t a0 = uint32_t(w_base[g * SMEM_MMQ_STRIDE4 + t_in]);
                const uint32_t a1 = uint32_t(w_base[(g + 8) * SMEM_MMQ_STRIDE4 + t_in]);
                const uint32_t a2 = uint32_t(w_base[g * SMEM_MMQ_STRIDE4 + 4 + t_in]);
                const uint32_t a3 = uint32_t(w_base[(g + 8) * SMEM_MMQ_STRIDE4 + 4 + t_in]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8_regs(d0, d1, d2, d3, a0, a1, a2, a3, b0_reg[nt], b1_reg[nt]);
                    const float2 dx0 = dx0_reg[nt];
                    const float2 dx1 = dx1_reg[nt];
                    if (HAS_MIN) {
                        acc[mr][nt][0] += float(d0) * (dw0 * dx0.x) + mw0 * dx0.y;
                        acc[mr][nt][1] += float(d1) * (dw0 * dx1.x) + mw0 * dx1.y;
                        acc[mr][nt][2] += float(d2) * (dw1 * dx0.x) + mw1 * dx0.y;
                        acc[mr][nt][3] += float(d3) * (dw1 * dx1.x) + mw1 * dx1.y;
                    } else {
                        acc[mr][nt][0] += float(d0) * (dw0 * dx0.x);
                        acc[mr][nt][1] += float(d1) * (dw0 * dx1.x);
                        acc[mr][nt][2] += float(d2) * (dw1 * dx0.x);
                        acc[mr][nt][3] += float(d3) * (dw1 * dx1.x);
                    }
                }
            }
#else
#pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                const int r_tile = warp_m * 32 + mr * 16;
                const int r_m0 = r_tile + g;
                const int r_m1 = r_m0 + 8;
                const float dw0 = smem_dw[b_sub][r_m0];
                const float dw1 = smem_dw[b_sub][r_m1];
                const float mw0 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw0) : (STORE_MW ? smem_mw[b_sub][r_m0] : 0.0f);
                const float mw1 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw1) : (STORE_MW ? smem_mw[b_sub][r_m1] : 0.0f);
                const int32_t* w_base = &smem_w[b_sub][r_tile][0];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tok_off = warp_n * 32 + nt * 8;
                    const int t0 = tok_off + 2 * t_in;
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, w_base, &smem_x[b_sub][tok_off][0], lane);
                    const float2 dx0 = smem_dx[b_sub][t0];
                    const float2 dx1 = smem_dx[b_sub][t0 + 1];
                    if (HAS_MIN) {
                        acc[mr][nt][0] += float(d0) * (dw0 * dx0.x) + mw0 * dx0.y;
                        acc[mr][nt][1] += float(d1) * (dw0 * dx1.x) + mw0 * dx1.y;
                        acc[mr][nt][2] += float(d2) * (dw1 * dx0.x) + mw1 * dx0.y;
                        acc[mr][nt][3] += float(d3) * (dw1 * dx1.x) + mw1 * dx1.y;
                    } else {
                        acc[mr][nt][0] += float(d0) * (dw0 * dx0.x);
                        acc[mr][nt][1] += float(d1) * (dw0 * dx1.x);
                        acc[mr][nt][2] += float(d2) * (dw1 * dx0.x);
                        acc[mr][nt][3] += float(d3) * (dw1 * dx1.x);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }
}

// `ADR-047` (`B-P0-1`): High-occupancy `BM=32, BN=16` intra-CTA 4-warp Split-K INT8 Tensor Core GEMM loop!
template<int DTYPE>
static __device__ __forceinline__ void mmq_bm32_bn16_k4_typed_loop(
    float (&acc)[2][2][4],
    int32_t (*smem_w)[32][SMEM_MMQ_STRIDE4],
    int32_t (*smem_x)[16][SMEM_MMQ_STRIDE4],
    float (*smem_dw)[32],
    float (*smem_mw)[32],
    float2 (*smem_dx)[16],
    const uint8_t* __restrict__ w_bytes,
    const BlockQ8_1* __restrict__ xq,
    int rows,
    int n_blocks,
    size_t row_bytes,
    int n_tok,
    int row_base,
    int tok_base,
    int warp_id,
    int lane
) {
    const int g = lane >> 2;
    const int t_in = lane & 3;
    constexpr bool HAS_MIN = (DTYPE != DTYPE_Q8_0);
    constexpr bool STORE_MW = (DTYPE != DTYPE_Q8_0 && DTYPE != DTYPE_Q4_0);

    for (int kb = warp_id; kb < n_blocks; kb += 4) {
        {
            float dw, mw;
            unpack_mmq_w_block_typed<DTYPE>(
                smem_w[warp_id][lane],
                dw,
                mw,
                w_bytes,
                row_base + lane,
                rows,
                kb,
                n_blocks,
                row_bytes
            );
            smem_dw[warp_id][lane] = dw;
            if (STORE_MW) smem_mw[warp_id][lane] = mw;
        }
        if (lane < 16) {
            const int tok = tok_base + lane;
            int4* xdst4 = reinterpret_cast<int4*>(smem_x[warp_id][lane]);
            if (tok < n_tok) {
                const BlockQ8_1& xb = xq[size_t(tok) * n_blocks + kb];
                const int32_t* xqs = reinterpret_cast<const int32_t*>(xb.qs);
                xdst4[0] = make_int4(__ldg(&xqs[0]), __ldg(&xqs[1]), __ldg(&xqs[2]), __ldg(&xqs[3]));
                xdst4[1] = make_int4(__ldg(&xqs[4]), __ldg(&xqs[5]), __ldg(&xqs[6]), __ldg(&xqs[7]));
                smem_dx[warp_id][lane] = __half22float2(__ldg(&xb.ds));
            } else {
                xdst4[0] = make_int4(0, 0, 0, 0);
                xdst4[1] = make_int4(0, 0, 0, 0);
                smem_dx[warp_id][lane] = make_float2(0.0f, 0.0f);
            }
        }
        __syncwarp();

#if __CUDA_ARCH__ >= 800
        uint32_t b0_reg[2], b1_reg[2];
        float2 dx0_reg[2], dx1_reg[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int32_t* xb = &smem_x[warp_id][nt * 8][0];
            b0_reg[nt] = uint32_t(xb[g * SMEM_MMQ_STRIDE4 + t_in]);
            b1_reg[nt] = uint32_t(xb[g * SMEM_MMQ_STRIDE4 + 4 + t_in]);
            const int t0 = nt * 8 + 2 * t_in;
            dx0_reg[nt] = smem_dx[warp_id][t0];
            dx1_reg[nt] = smem_dx[warp_id][t0 + 1];
        }
#pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            const int r_tile = mr * 16;
            const int r_m0 = r_tile + g;
            const int r_m1 = r_m0 + 8;
            const float dw0 = smem_dw[warp_id][r_m0];
            const float dw1 = smem_dw[warp_id][r_m1];
            const float mw0 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw0) : (STORE_MW ? smem_mw[warp_id][r_m0] : 0.0f);
            const float mw1 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw1) : (STORE_MW ? smem_mw[warp_id][r_m1] : 0.0f);
            const int32_t* w_base = &smem_w[warp_id][r_tile][0];
            const uint32_t a0 = uint32_t(w_base[g * SMEM_MMQ_STRIDE4 + t_in]);
            const uint32_t a1 = uint32_t(w_base[(g + 8) * SMEM_MMQ_STRIDE4 + t_in]);
            const uint32_t a2 = uint32_t(w_base[g * SMEM_MMQ_STRIDE4 + 4 + t_in]);
            const uint32_t a3 = uint32_t(w_base[(g + 8) * SMEM_MMQ_STRIDE4 + 4 + t_in]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int d0, d1, d2, d3;
                mma_m16n8k32_s8_regs(d0, d1, d2, d3, a0, a1, a2, a3, b0_reg[nt], b1_reg[nt]);
                const float2 dx0 = dx0_reg[nt];
                const float2 dx1 = dx1_reg[nt];
                if (HAS_MIN) {
                    acc[mr][nt][0] += float(d0) * (dw0 * dx0.x) + mw0 * dx0.y;
                    acc[mr][nt][1] += float(d1) * (dw0 * dx1.x) + mw0 * dx1.y;
                    acc[mr][nt][2] += float(d2) * (dw1 * dx0.x) + mw1 * dx0.y;
                    acc[mr][nt][3] += float(d3) * (dw1 * dx1.x) + mw1 * dx1.y;
                } else {
                    acc[mr][nt][0] += float(d0) * (dw0 * dx0.x);
                    acc[mr][nt][1] += float(d1) * (dw0 * dx1.x);
                    acc[mr][nt][2] += float(d2) * (dw1 * dx0.x);
                    acc[mr][nt][3] += float(d3) * (dw1 * dx1.x);
                }
            }
        }
#else
#pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
            const int r_tile = mr * 16;
            const int r_m0 = r_tile + g;
            const int r_m1 = r_m0 + 8;
            const float dw0 = smem_dw[warp_id][r_m0];
            const float dw1 = smem_dw[warp_id][r_m1];
            const float mw0 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw0) : (STORE_MW ? smem_mw[warp_id][r_m0] : 0.0f);
            const float mw1 = (DTYPE == DTYPE_Q4_0) ? (-8.0f * dw1) : (STORE_MW ? smem_mw[warp_id][r_m1] : 0.0f);
            const int32_t* w_base = &smem_w[warp_id][r_tile][0];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int t0 = nt * 8 + 2 * t_in;
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, w_base, &smem_x[warp_id][nt * 8][0], lane);
                const float2 dx0 = smem_dx[warp_id][t0];
                const float2 dx1 = smem_dx[warp_id][t0 + 1];
                if (HAS_MIN) {
                    acc[mr][nt][0] += float(d0) * (dw0 * dx0.x) + mw0 * dx0.y;
                    acc[mr][nt][1] += float(d1) * (dw0 * dx1.x) + mw0 * dx1.y;
                    acc[mr][nt][2] += float(d2) * (dw1 * dx0.x) + mw1 * dx0.y;
                    acc[mr][nt][3] += float(d3) * (dw1 * dx1.x) + mw1 * dx1.y;
                } else {
                    acc[mr][nt][0] += float(d0) * (dw0 * dx0.x);
                    acc[mr][nt][1] += float(d1) * (dw0 * dx1.x);
                    acc[mr][nt][2] += float(d2) * (dw1 * dx0.x);
                    acc[mr][nt][3] += float(d3) * (dw1 * dx1.x);
                }
            }
        }
#endif
        __syncwarp();
    }
}

// `ADR-046` (`P3-2`): Native INT8 `dp4a` Grouped MoE Prefill for K-quants (`Q4_K`, `Q5_K`, `Q6_K`,
// `BM = 8` rows/CTA = `2` rows/warp, adaptive `MAX_N = 8 / 16`, `__launch_bounds__(128, 4)`):
// Keeps compact `<= 4.5 KiB` `smem_xq[16][8]` (`1` `QK_K=256` superblock per iteration) so `4` CTAs/SM
// co-reside with `aux_stream` `moe_stage_miss_wave` on Turing `sm_75` (`0` register spills)!
template<int MAX_N, int QTYPE>
static __device__ __forceinline__ void mmq_moe_grouped_kquant_impl(
    BlockQ8_1 (*smem_xq)[8],
    uint32_t* s_ts,
    uint32_t* s_xrow,
    int& s_exp_id,
    int& s_valid_n,
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const BlockQ8_1* __restrict__ xq_in,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode,
    const uint32_t* __restrict__ opt_n_miss,
    int filter_mode,
    int wave_id,
    int wave_slots
) {
    if (filter_mode == 2 && (wave_slots <= 0 || (opt_n_miss != nullptr && uint32_t(wave_id) * uint32_t(wave_slots) >= *opt_n_miss))) return;
    const int tile_id = int(blockIdx.y);
    if (uint32_t(tile_id) >= tile_offs[n_expert]) return;

    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int r0 = int(blockIdx.x) * 8 + warp_id * 2;
    const int r1 = r0 + 1;

    if (tid == 0) {
        int lo = 0, hi = n_expert - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_offs[mid]) <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        s_exp_id = lo;
        const uint32_t b_start = exp_offs[lo];
        const uint32_t b_end = exp_offs[lo + 1];
        const uint32_t t_base = b_start + uint32_t(tile_id - int(tile_offs[lo])) * uint32_t(MAX_N);
        const int vn = min(MAX_N, int(b_end - t_base));
        s_valid_n = vn;
        for (int m = 0; m < vn; ++m) {
            const uint32_t ts = sorted_ts[t_base + m];
            s_ts[m] = ts;
            s_xrow[m] = (x_mode == 0) ? (ts / uint32_t(slot_count)) : ts;
        }
    }
    __syncthreads();

    const int exp_id = s_exp_id;
    const int valid_n = s_valid_n;
    const uint8_t* exp_base = nullptr;
    if (filter_mode == 1) {
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : -1;
        if (c_slot < 0 || opt_vram_cache == nullptr) return;
        exp_base = opt_vram_cache + size_t(c_slot) * expert_stride_bytes;
    } else if (filter_mode == 2) {
        const int rank = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : -1;
        if (rank < 0 || (rank / wave_slots) != wave_id || opt_vram_cache == nullptr) return;
        exp_base = opt_vram_cache + size_t(rank % wave_slots) * expert_stride_bytes;
    } else {
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - exp_id);
        exp_base = (c_slot >= 0 && opt_vram_cache != nullptr)
            ? (opt_vram_cache + size_t(c_slot) * expert_stride_bytes)
            : (w_exps + size_t(-1 - c_slot) * expert_stride_bytes);
    }
    const uint8_t* w_bytes = exp_base + sub_offset_bytes;
    const uint8_t* w_row0 = (r0 < rows) ? (w_bytes + size_t(r0) * row_bytes) : nullptr;
    const uint8_t* w_row1 = (r1 < rows) ? (w_bytes + size_t(r1) * row_bytes) : nullptr;

    const int n_sb = cols >> 8;
    const int n_blocks = cols >> 5;
    float acc0[MAX_N];
    float acc1[MAX_N];
#pragma unroll
    for (int m = 0; m < MAX_N; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int chunk64 = lane >> 3;
    const int q_idx = lane & 7;
    const int half128 = lane >> 4;
    const int sub_pair = (lane >> 3) & 1;
    const int sc_half = q_idx >> 2;
    const int quad_a = sub_pair;
    const int quad_b = sub_pair + 2;

    for (int sb = 0; sb < n_sb; ++sb) {
        const int kb0 = sb * 8;
        const int total_load = valid_n * 8;
        if (tid < total_load) {
            const int m = tid >> 3;
            const int b = tid & 7;
            smem_xq[m][b] = xq_in[size_t(s_xrow[m]) * n_blocks + kb0 + b];
        }
        __syncthreads();

        if (QTYPE == DTYPE_Q4_K || QTYPE == DTYPE_Q5_K) {
            float d0_sc0 = 0.0f, d0_sc1 = 0.0f, d0_m0 = 0.0f, d0_m1 = 0.0f;
            int gq0_a = 0, gq0_b = 0;
            if (w_row0 != nullptr) {
                float2 dm;
                uint8_t sc0, m0, sc1, m1;
                if (QTYPE == DTYPE_Q4_K) {
                    const BlockQ4K& blk = reinterpret_cast<const BlockQ4K*>(w_row0)[sb];
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    gq0_a = pk & 0x0F0F0F0F;
                    gq0_b = (pk >> 4) & 0x0F0F0F0F;
                } else {
                    const BlockQ5K& blk = reinterpret_cast<const BlockQ5K*>(w_row0)[sb];
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    const int qh = __ldg(&reinterpret_cast<const int*>(blk.qh)[q_idx]);
                    gq0_a = (pk & 0x0F0F0F0F) | (((qh >> (2 * chunk64)) & 0x01010101) << 4);
                    gq0_b = ((pk >> 4) & 0x0F0F0F0F) | (((qh >> (2 * chunk64 + 1)) & 0x01010101) << 4);
                }
                d0_sc0 = dm.x * float(sc0);
                d0_sc1 = dm.x * float(sc1);
                d0_m0 = dm.y * float(m0);
                d0_m1 = dm.y * float(m1);
            }
            float d1_sc0 = 0.0f, d1_sc1 = 0.0f, d1_m0 = 0.0f, d1_m1 = 0.0f;
            int gq1_a = 0, gq1_b = 0;
            if (w_row1 != nullptr) {
                float2 dm;
                uint8_t sc0, m0, sc1, m1;
                if (QTYPE == DTYPE_Q4_K) {
                    const BlockQ4K& blk = reinterpret_cast<const BlockQ4K*>(w_row1)[sb];
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    gq1_a = pk & 0x0F0F0F0F;
                    gq1_b = (pk >> 4) & 0x0F0F0F0F;
                } else {
                    const BlockQ5K& blk = reinterpret_cast<const BlockQ5K*>(w_row1)[sb];
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    const int qh = __ldg(&reinterpret_cast<const int*>(blk.qh)[q_idx]);
                    gq1_a = (pk & 0x0F0F0F0F) | (((qh >> (2 * chunk64)) & 0x01010101) << 4);
                    gq1_b = ((pk >> 4) & 0x0F0F0F0F) | (((qh >> (2 * chunk64 + 1)) & 0x01010101) << 4);
                }
                d1_sc0 = dm.x * float(sc0);
                d1_sc1 = dm.x * float(sc1);
                d1_m0 = dm.y * float(m0);
                d1_m1 = dm.y * float(m1);
            }
            const int b0 = 2 * chunk64;
            const int b1 = b0 + 1;
#pragma unroll
            for (int m = 0; m < MAX_N; ++m) {
                if (m < valid_n) {
                    const BlockQ8_1& xb0 = smem_xq[m][b0];
                    const BlockQ8_1& xb1 = smem_xq[m][b1];
                    const int x0 = reinterpret_cast<const int*>(xb0.qs)[q_idx];
                    const int x1 = reinterpret_cast<const int*>(xb1.qs)[q_idx];
                    const float2 ds0 = __half22float2(xb0.ds);
                    const float2 ds1 = __half22float2(xb1.ds);
                    if (w_row0 != nullptr) {
                        const int dot0 = dp4a_i8(gq0_a, x0, 0);
                        const int dot1 = dp4a_i8(gq0_b, x1, 0);
                        float t = d0_sc0 * ds0.x * float(dot0) + d0_sc1 * ds1.x * float(dot1);
                        if (q_idx == 0) t -= d0_m0 * ds0.y + d0_m1 * ds1.y;
                        acc0[m] += t;
                    }
                    if (w_row1 != nullptr) {
                        const int dot0 = dp4a_i8(gq1_a, x0, 0);
                        const int dot1 = dp4a_i8(gq1_b, x1, 0);
                        float t = d1_sc0 * ds0.x * float(dot0) + d1_sc1 * ds1.x * float(dot1);
                        if (q_idx == 0) t -= d1_m0 * ds0.y + d1_m1 * ds1.y;
                        acc1[m] += t;
                    }
                }
            }
        } else {
            // DTYPE_Q6_K
            float d0_a = 0.0f, d0_b = 0.0f;
            int qa0 = 0, qb0 = 0;
            if (w_row0 != nullptr) {
                const BlockQ6K& blk = reinterpret_cast<const BlockQ6K*>(w_row0)[sb];
                const float d = __half2float(__ldg(&blk.d));
                const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
                const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
                const int8_t* sc_ptr = blk.scales + half128 * 8;
                qa0 = (((ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                qb0 = ((((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                d0_a = d * float(__ldg(&sc_ptr[sc_half + 2 * quad_a]));
                d0_b = d * float(__ldg(&sc_ptr[sc_half + 2 * quad_b]));
            }
            float d1_a = 0.0f, d1_b = 0.0f;
            int qa1 = 0, qb1 = 0;
            if (w_row1 != nullptr) {
                const BlockQ6K& blk = reinterpret_cast<const BlockQ6K*>(w_row1)[sb];
                const float d = __half2float(__ldg(&blk.d));
                const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
                const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
                const int8_t* sc_ptr = blk.scales + half128 * 8;
                qa1 = (((ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                qb1 = ((((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                d1_a = d * float(__ldg(&sc_ptr[sc_half + 2 * quad_a]));
                d1_b = d * float(__ldg(&sc_ptr[sc_half + 2 * quad_b]));
            }
            const int ba = half128 * 4 + quad_a;
            const int bb = half128 * 4 + quad_b;
#pragma unroll
            for (int m = 0; m < MAX_N; ++m) {
                if (m < valid_n) {
                    const BlockQ8_1& xba = smem_xq[m][ba];
                    const BlockQ8_1& xbb = smem_xq[m][bb];
                    const int xa = reinterpret_cast<const int*>(xba.qs)[q_idx];
                    const int xb = reinterpret_cast<const int*>(xbb.qs)[q_idx];
                    const float xda = __low2float(xba.ds);
                    const float xdb = __low2float(xbb.ds);
                    if (w_row0 != nullptr) {
                        const int dota = dp4a_i8(qa0, xa, 0);
                        const int dotb = dp4a_i8(qb0, xb, 0);
                        acc0[m] += d0_a * xda * float(dota) + d0_b * xdb * float(dotb);
                    }
                    if (w_row1 != nullptr) {
                        const int dota = dp4a_i8(qa1, xa, 0);
                        const int dotb = dp4a_i8(qb1, xb, 0);
                        acc1[m] += d1_a * xda * float(dota) + d1_b * xdb * float(dotb);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float e_sc = (exp_scales != nullptr) ? exp_scales[exp_id] : 1.0f;
#pragma unroll
    for (int m = 0; m < MAX_N; ++m) {
        if (m < valid_n) {
            const float v0 = warp_reduce_sum(acc0[m]);
            const float v1 = warp_reduce_sum(acc1[m]);
            if (lane == 0) {
                const uint32_t ts_idx = s_ts[m];
                const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
                const float sc = e_sc * w_slot;
                if (r0 < rows) out[size_t(ts_idx) * rows + r0] = v0 * sc;
                if (r1 < rows) out[size_t(ts_idx) * rows + r1] = v1 * sc;
            }
        }
    }
}

// `ADR-044` (`P1-2`): Native INT8 `dp4a` Grouped MoE Prefill (`Q8_0 x Q8_1`, `BM = 64`, adaptive `MAX_N = 8 / 16`):
// Eliminates software `Q8_0 -> FP16` SMEM dequantization and `F32 -> FP16` per-tile activation conversion!
// Grid: (ceil(rows / 64), max_tiles, 1), Block: (32, 4, 1), `<= 4.5 KiB` SMEM, `0` register spills.
template<int MAX_N>
static __device__ __forceinline__ void mmq_moe_grouped_q8_0_impl(
    BlockQ8_1 (*smem_xq)[8],
    uint32_t* s_ts,
    uint32_t* s_xrow,
    int& s_exp_id,
    int& s_valid_n,
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const BlockQ8_1* __restrict__ xq_in,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode,
    const uint32_t* __restrict__ opt_n_miss,
    int filter_mode,
    int wave_id,
    int wave_slots
) {
    if (filter_mode == 2 && (wave_slots <= 0 || (opt_n_miss != nullptr && uint32_t(wave_id) * uint32_t(wave_slots) >= *opt_n_miss))) return;
    const int tile_id = int(blockIdx.y);
    if (uint32_t(tile_id) >= tile_offs[n_expert]) return;

    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;

    if (tid == 0) {
        int lo = 0, hi = n_expert - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_offs[mid]) <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        s_exp_id = lo;
        const uint32_t b_start = exp_offs[lo];
        const uint32_t b_end = exp_offs[lo + 1];
        const uint32_t t_base = b_start + uint32_t(tile_id - int(tile_offs[lo])) * uint32_t(MAX_N);
        const int vn = min(MAX_N, int(b_end - t_base));
        s_valid_n = vn;
        for (int m = 0; m < vn; ++m) {
            const uint32_t ts = sorted_ts[t_base + m];
            s_ts[m] = ts;
            s_xrow[m] = (x_mode == 0) ? (ts / uint32_t(slot_count)) : ts;
        }
    }
    __syncthreads();

    const int exp_id = s_exp_id;
    const int valid_n = s_valid_n;
    const uint8_t* exp_base = nullptr;
    if (filter_mode == 1) {
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : -1;
        if (c_slot < 0 || opt_vram_cache == nullptr) return;
        exp_base = opt_vram_cache + size_t(c_slot) * expert_stride_bytes;
    } else if (filter_mode == 2) {
        const int rank = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : -1;
        if (rank < 0 || (rank / wave_slots) != wave_id || opt_vram_cache == nullptr) return;
        exp_base = opt_vram_cache + size_t(rank % wave_slots) * expert_stride_bytes;
    } else {
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - exp_id);
        exp_base = (c_slot >= 0 && opt_vram_cache != nullptr)
            ? (opt_vram_cache + size_t(c_slot) * expert_stride_bytes)
            : (w_exps + size_t(-1 - c_slot) * expert_stride_bytes);
    }
    const uint8_t* w_bytes = exp_base + sub_offset_bytes;

    const int n_blocks = cols >> 5;
    const int sub_r = lane >> 2;
    const int t_in = lane & 3;
    const int r0 = row_base + warp_id * 16 + sub_r;
    const int r1 = r0 + 8;
    const BlockQ8_0* w_row0 = (r0 < rows) ? reinterpret_cast<const BlockQ8_0*>(w_bytes + size_t(r0) * row_bytes) : nullptr;
    const BlockQ8_0* w_row1 = (r1 < rows) ? reinterpret_cast<const BlockQ8_0*>(w_bytes + size_t(r1) * row_bytes) : nullptr;

#if __CUDA_ARCH__ >= 800
    // `ADR-047` (`B-P0-2`): Direct register-loaded INT8 Tensor Core `mma.m16n8k32.s8` (`0` weight SMEM,
    // `4x` fewer accumulator registers than scalar `dp4a`, exact int32 block dot product!).
    constexpr int N_TILES = MAX_N / 8;
    float acc0[N_TILES][2];
    float acc1[N_TILES][2];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc0[nt][0] = 0.0f;
        acc0[nt][1] = 0.0f;
        acc1[nt][0] = 0.0f;
        acc1[nt][1] = 0.0f;
    }

    for (int kb0 = 0; kb0 < n_blocks; kb0 += 8) {
        const int k_len = min(8, n_blocks - kb0);
        const int total_load = valid_n * k_len;
        if (tid < total_load) {
            const int m = tid / k_len;
            const int b = tid % k_len;
            smem_xq[m][b] = xq_in[size_t(s_xrow[m]) * n_blocks + kb0 + b];
        }
        __syncthreads();

        for (int b = 0; b < k_len; ++b) {
            float dw0 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u;
            if (w_row0 != nullptr) {
                const BlockQ8_0& wb0 = w_row0[kb0 + b];
                dw0 = __half2float(__ldg(&wb0.d));
                a0 = uint32_t(load_i32_2b(wb0.qs + 4 * t_in));
                a2 = uint32_t(load_i32_2b(wb0.qs + 16 + 4 * t_in));
            }
            float dw1 = 0.0f;
            uint32_t a1 = 0u, a3 = 0u;
            if (w_row1 != nullptr) {
                const BlockQ8_0& wb1 = w_row1[kb0 + b];
                dw1 = __half2float(__ldg(&wb1.d));
                a1 = uint32_t(load_i32_2b(wb1.qs + 4 * t_in));
                a3 = uint32_t(load_i32_2b(wb1.qs + 16 + 4 * t_in));
            }
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0 = 0u, b1 = 0u;
                const int mg = nt * 8 + sub_r;
                if (mg < valid_n) {
                    const int32_t* xqs = reinterpret_cast<const int32_t*>(smem_xq[mg][b].qs);
                    b0 = uint32_t(xqs[t_in]);
                    b1 = uint32_t(xqs[4 + t_in]);
                }
                int d0, d1, d2, d3;
                mma_m16n8k32_s8_regs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const int m0 = nt * 8 + 2 * t_in;
                const int m1 = m0 + 1;
                const float xd0 = (m0 < valid_n) ? __low2float(smem_xq[m0][b].ds) : 0.0f;
                const float xd1 = (m1 < valid_n) ? __low2float(smem_xq[m1][b].ds) : 0.0f;
                acc0[nt][0] += float(d0) * (dw0 * xd0);
                acc0[nt][1] += float(d1) * (dw0 * xd1);
                acc1[nt][0] += float(d2) * (dw1 * xd0);
                acc1[nt][1] += float(d3) * (dw1 * xd1);
            }
        }
        __syncthreads();
    }

    const float e_sc = (exp_scales != nullptr) ? exp_scales[exp_id] : 1.0f;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * 8 + 2 * t_in;
        const int m1 = m0 + 1;
        if (m0 < valid_n) {
            const uint32_t ts_idx = s_ts[m0];
            const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
            const float sc = e_sc * w_slot;
            if (r0 < rows) out[size_t(ts_idx) * rows + r0] = acc0[nt][0] * sc;
            if (r1 < rows) out[size_t(ts_idx) * rows + r1] = acc1[nt][0] * sc;
        }
        if (m1 < valid_n) {
            const uint32_t ts_idx = s_ts[m1];
            const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
            const float sc = e_sc * w_slot;
            if (r0 < rows) out[size_t(ts_idx) * rows + r0] = acc0[nt][1] * sc;
            if (r1 < rows) out[size_t(ts_idx) * rows + r1] = acc1[nt][1] * sc;
        }
    }
#else
    const int iqs = 2 * t_in;
    float acc0[MAX_N];
    float acc1[MAX_N];
#pragma unroll
    for (int m = 0; m < MAX_N; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int kb0 = 0; kb0 < n_blocks; kb0 += 8) {
        const int k_len = min(8, n_blocks - kb0);
        const int total_load = valid_n * k_len;
        if (tid < total_load) {
            const int m = tid / k_len;
            const int b = tid % k_len;
            smem_xq[m][b] = xq_in[size_t(s_xrow[m]) * n_blocks + kb0 + b];
        }
        __syncthreads();

        for (int b = 0; b < k_len; ++b) {
            float dw0 = 0.0f;
            int w0_a = 0, w1_a = 0;
            if (w_row0 != nullptr) {
                const BlockQ8_0& wb0 = w_row0[kb0 + b];
                dw0 = __half2float(__ldg(&wb0.d));
                w0_a = load_i32_2b(wb0.qs + 4 * iqs);
                w1_a = load_i32_2b(wb0.qs + 4 * (iqs + 1));
            }
            float dw1 = 0.0f;
            int w0_b = 0, w1_b = 0;
            if (w_row1 != nullptr) {
                const BlockQ8_0& wb1 = w_row1[kb0 + b];
                dw1 = __half2float(__ldg(&wb1.d));
                w0_b = load_i32_2b(wb1.qs + 4 * iqs);
                w1_b = load_i32_2b(wb1.qs + 4 * (iqs + 1));
            }
#pragma unroll
            for (int m = 0; m < MAX_N; ++m) {
                if (m < valid_n) {
                    const BlockQ8_1& xb = smem_xq[m][b];
                    const float xd = __low2float(xb.ds);
                    const int* xqs = reinterpret_cast<const int*>(xb.qs);
                    const int x0 = xqs[iqs];
                    const int x1 = xqs[iqs + 1];
                    if (w_row0 != nullptr) {
                        int s0 = dp4a_i8(w0_a, x0, 0);
                        s0 = dp4a_i8(w1_a, x1, s0);
                        acc0[m] += (dw0 * xd) * float(s0);
                    }
                    if (w_row1 != nullptr) {
                        int s1 = dp4a_i8(w0_b, x0, 0);
                        s1 = dp4a_i8(w1_b, x1, s1);
                        acc1[m] += (dw1 * xd) * float(s1);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float e_sc = (exp_scales != nullptr) ? exp_scales[exp_id] : 1.0f;
#pragma unroll
    for (int m = 0; m < MAX_N; ++m) {
        if (m < valid_n) {
            float v0 = acc0[m];
            v0 += __shfl_down_sync(0xffffffffu, v0, 2);
            v0 += __shfl_down_sync(0xffffffffu, v0, 1);
            float v1 = acc1[m];
            v1 += __shfl_down_sync(0xffffffffu, v1, 2);
            v1 += __shfl_down_sync(0xffffffffu, v1, 1);
            if ((lane & 3) == 0) {
                const uint32_t ts_idx = s_ts[m];
                const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
                const float sc = e_sc * w_slot;
                if (r0 < rows) out[size_t(ts_idx) * rows + r0] = v0 * sc;
                if (r1 < rows) out[size_t(ts_idx) * rows + r1] = v1 * sc;
            }
        }
    }
#endif
}

// `ADR-047` (`B-P0-2b`): Fused Grouped MoE `Gate + Up + SwiGLU -> BlockQ8_1` (`Q8_0 x Q8_1`, `BM = 64`, `MAX_N = 8/16`):
// Uses hardware `mma.m16n8k32.s8` on `sm_80+`, reads `smem_xq` once for both `gate` and `up`, and writes quantized
// `BlockQ8_1` directly to `out_xq` (eliminating `exp_gate`/`exp_up` F32 DRAM traffic and `swiglu_quantize_q8_1_f32`!).
template<int MAX_N>
static __device__ __forceinline__ void mmq_moe_grouped_dual_gu_swiglu_q8_0_impl(
    BlockQ8_1 (*smem_xq)[8],
    float (*smem_act)[64],
    uint32_t* s_ts,
    uint32_t* s_xrow,
    int& s_exp_id,
    int& s_valid_n,
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const BlockQ8_1* __restrict__ xq_in,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    BlockQ8_1* __restrict__ out_xq,
    int n_ff_exp,
    int cols,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_stride,
    size_t up_exp_stride,
    int n_expert,
    int slot_count
) {
    const int tile_id = int(blockIdx.y);
    if (uint32_t(tile_id) >= tile_offs[n_expert]) return;

    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;

    if (tid == 0) {
        int lo = 0, hi = n_expert - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_offs[mid]) <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        s_exp_id = lo;
        const uint32_t b_start = exp_offs[lo];
        const uint32_t b_end = exp_offs[lo + 1];
        const uint32_t t_base = b_start + uint32_t(tile_id - int(tile_offs[lo])) * uint32_t(MAX_N);
        const int vn = min(MAX_N, int(b_end - t_base));
        s_valid_n = vn;
        for (int m = 0; m < vn; ++m) {
            const uint32_t ts = sorted_ts[t_base + m];
            s_ts[m] = ts;
            s_xrow[m] = ts / uint32_t(slot_count);
        }
    }
    __syncthreads();

    const int exp_id = s_exp_id;
    const int valid_n = s_valid_n;
    const uint8_t* wg_bytes = w_gate_exps + size_t(exp_id) * gate_exp_stride;
    const uint8_t* wu_bytes = w_up_exps + size_t(exp_id) * up_exp_stride;
    const int n_blocks = cols >> 5;
    const int sub_r = lane >> 2;
    const int t_in = lane & 3;
    const int r_loc0 = warp_id * 16 + sub_r;
    const int r_loc1 = r_loc0 + 8;
    const int r0 = row_base + r_loc0;
    const int r1 = row_base + r_loc1;
    const BlockQ8_0* wg_row0 = (r0 < n_ff_exp) ? reinterpret_cast<const BlockQ8_0*>(wg_bytes + size_t(r0) * gate_row_bytes) : nullptr;
    const BlockQ8_0* wg_row1 = (r1 < n_ff_exp) ? reinterpret_cast<const BlockQ8_0*>(wg_bytes + size_t(r1) * gate_row_bytes) : nullptr;
    const BlockQ8_0* wu_row0 = (r0 < n_ff_exp) ? reinterpret_cast<const BlockQ8_0*>(wu_bytes + size_t(r0) * up_row_bytes) : nullptr;
    const BlockQ8_0* wu_row1 = (r1 < n_ff_exp) ? reinterpret_cast<const BlockQ8_0*>(wu_bytes + size_t(r1) * up_row_bytes) : nullptr;
    const float g_sc = (gate_scales != nullptr) ? gate_scales[exp_id] : 1.0f;
    const float u_sc = (up_scales != nullptr) ? up_scales[exp_id] : 1.0f;

#if __CUDA_ARCH__ >= 800
    constexpr int N_TILES = MAX_N / 8;
    float g0[N_TILES][2], g1[N_TILES][2];
    float u0[N_TILES][2], u1[N_TILES][2];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        g0[nt][0] = 0.0f; g0[nt][1] = 0.0f;
        g1[nt][0] = 0.0f; g1[nt][1] = 0.0f;
        u0[nt][0] = 0.0f; u0[nt][1] = 0.0f;
        u1[nt][0] = 0.0f; u1[nt][1] = 0.0f;
    }

    for (int kb0 = 0; kb0 < n_blocks; kb0 += 8) {
        const int k_len = min(8, n_blocks - kb0);
        const int total_load = valid_n * k_len;
        if (tid < total_load) {
            const int m = tid / k_len;
            const int b = tid % k_len;
            smem_xq[m][b] = xq_in[size_t(s_xrow[m]) * n_blocks + kb0 + b];
        }
        __syncthreads();

        for (int b = 0; b < k_len; ++b) {
            uint32_t b0_reg[N_TILES], b1_reg[N_TILES];
            float xd0_reg[N_TILES], xd1_reg[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0 = 0u, b1 = 0u;
                const int mg = nt * 8 + sub_r;
                if (mg < valid_n) {
                    const int32_t* xqs = reinterpret_cast<const int32_t*>(smem_xq[mg][b].qs);
                    b0 = uint32_t(xqs[t_in]);
                    b1 = uint32_t(xqs[4 + t_in]);
                }
                b0_reg[nt] = b0;
                b1_reg[nt] = b1;
                const int m0 = nt * 8 + 2 * t_in;
                const int m1 = m0 + 1;
                xd0_reg[nt] = (m0 < valid_n) ? __low2float(smem_xq[m0][b].ds) : 0.0f;
                xd1_reg[nt] = (m1 < valid_n) ? __low2float(smem_xq[m1][b].ds) : 0.0f;
            }
            {
                float dw0 = 0.0f, dw1 = 0.0f;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (wg_row0 != nullptr) {
                    const BlockQ8_0& wb0 = wg_row0[kb0 + b];
                    dw0 = __half2float(__ldg(&wb0.d));
                    a0 = uint32_t(load_i32_2b(wb0.qs + 4 * t_in));
                    a2 = uint32_t(load_i32_2b(wb0.qs + 16 + 4 * t_in));
                }
                if (wg_row1 != nullptr) {
                    const BlockQ8_0& wb1 = wg_row1[kb0 + b];
                    dw1 = __half2float(__ldg(&wb1.d));
                    a1 = uint32_t(load_i32_2b(wb1.qs + 4 * t_in));
                    a3 = uint32_t(load_i32_2b(wb1.qs + 16 + 4 * t_in));
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8_regs(d0, d1, d2, d3, a0, a1, a2, a3, b0_reg[nt], b1_reg[nt]);
                    g0[nt][0] += float(d0) * (dw0 * xd0_reg[nt]);
                    g0[nt][1] += float(d1) * (dw0 * xd1_reg[nt]);
                    g1[nt][0] += float(d2) * (dw1 * xd0_reg[nt]);
                    g1[nt][1] += float(d3) * (dw1 * xd1_reg[nt]);
                }
            }
            {
                float dw0 = 0.0f, dw1 = 0.0f;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (wu_row0 != nullptr) {
                    const BlockQ8_0& wb0 = wu_row0[kb0 + b];
                    dw0 = __half2float(__ldg(&wb0.d));
                    a0 = uint32_t(load_i32_2b(wb0.qs + 4 * t_in));
                    a2 = uint32_t(load_i32_2b(wb0.qs + 16 + 4 * t_in));
                }
                if (wu_row1 != nullptr) {
                    const BlockQ8_0& wb1 = wu_row1[kb0 + b];
                    dw1 = __half2float(__ldg(&wb1.d));
                    a1 = uint32_t(load_i32_2b(wb1.qs + 4 * t_in));
                    a3 = uint32_t(load_i32_2b(wb1.qs + 16 + 4 * t_in));
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8_regs(d0, d1, d2, d3, a0, a1, a2, a3, b0_reg[nt], b1_reg[nt]);
                    u0[nt][0] += float(d0) * (dw0 * xd0_reg[nt]);
                    u0[nt][1] += float(d1) * (dw0 * xd1_reg[nt]);
                    u1[nt][0] += float(d2) * (dw1 * xd0_reg[nt]);
                    u1[nt][1] += float(d3) * (dw1 * xd1_reg[nt]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int m0 = nt * 8 + 2 * t_in;
        const int m1 = m0 + 1;
        if (m0 < valid_n) {
            const float ga0 = g0[nt][0] * g_sc;
            const float ua0 = u0[nt][0] * u_sc;
            smem_act[m0][r_loc0] = (ga0 / (1.0f + expf(-ga0))) * ua0;
            const float ga1 = g1[nt][0] * g_sc;
            const float ua1 = u1[nt][0] * u_sc;
            smem_act[m0][r_loc1] = (ga1 / (1.0f + expf(-ga1))) * ua1;
        }
        if (m1 < valid_n) {
            const float ga0 = g0[nt][1] * g_sc;
            const float ua0 = u0[nt][1] * u_sc;
            smem_act[m1][r_loc0] = (ga0 / (1.0f + expf(-ga0))) * ua0;
            const float ga1 = g1[nt][1] * g_sc;
            const float ua1 = u1[nt][1] * u_sc;
            smem_act[m1][r_loc1] = (ga1 / (1.0f + expf(-ga1))) * ua1;
        }
    }
    __syncthreads();
#else
    const int iqs = 2 * t_in;
    for (int m_base = 0; m_base < valid_n; m_base += 4) {
        const int m_cnt = min(4, valid_n - m_base);
        float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int kb0 = 0; kb0 < n_blocks; kb0 += 8) {
            const int k_len = min(8, n_blocks - kb0);
            const int total_load = m_cnt * k_len;
            if (tid < total_load) {
                const int mc = tid / k_len;
                const int b = tid % k_len;
                smem_xq[mc][b] = xq_in[size_t(s_xrow[m_base + mc]) * n_blocks + kb0 + b];
            }
            __syncthreads();
            for (int b = 0; b < k_len; ++b) {
                float dgw0 = 0.0f, dgw1 = 0.0f, duw0 = 0.0f, duw1 = 0.0f;
                int gw0a = 0, gw1a = 0, gw0b = 0, gw1b = 0;
                int uw0a = 0, uw1a = 0, uw0b = 0, uw1b = 0;
                if (wg_row0 != nullptr) {
                    const BlockQ8_0& wb = wg_row0[kb0 + b];
                    dgw0 = __half2float(__ldg(&wb.d));
                    gw0a = load_i32_2b(wb.qs + 4 * iqs);
                    gw1a = load_i32_2b(wb.qs + 4 * (iqs + 1));
                }
                if (wg_row1 != nullptr) {
                    const BlockQ8_0& wb = wg_row1[kb0 + b];
                    dgw1 = __half2float(__ldg(&wb.d));
                    gw0b = load_i32_2b(wb.qs + 4 * iqs);
                    gw1b = load_i32_2b(wb.qs + 4 * (iqs + 1));
                }
                if (wu_row0 != nullptr) {
                    const BlockQ8_0& wb = wu_row0[kb0 + b];
                    duw0 = __half2float(__ldg(&wb.d));
                    uw0a = load_i32_2b(wb.qs + 4 * iqs);
                    uw1a = load_i32_2b(wb.qs + 4 * (iqs + 1));
                }
                if (wu_row1 != nullptr) {
                    const BlockQ8_0& wb = wu_row1[kb0 + b];
                    duw1 = __half2float(__ldg(&wb.d));
                    uw0b = load_i32_2b(wb.qs + 4 * iqs);
                    uw1b = load_i32_2b(wb.qs + 4 * (iqs + 1));
                }
#pragma unroll
                for (int mc = 0; mc < 4; ++mc) {
                    if (mc < m_cnt) {
                        const BlockQ8_1& xb = smem_xq[mc][b];
                        const float xd = __low2float(xb.ds);
                        const int* xqs = reinterpret_cast<const int*>(xb.qs);
                        const int x0 = xqs[iqs];
                        const int x1 = xqs[iqs + 1];
                        if (wg_row0 != nullptr) g0[mc] += (dgw0 * xd) * float(dp4a_i8(gw1a, x1, dp4a_i8(gw0a, x0, 0)));
                        if (wg_row1 != nullptr) g1[mc] += (dgw1 * xd) * float(dp4a_i8(gw1b, x1, dp4a_i8(gw0b, x0, 0)));
                        if (wu_row0 != nullptr) u0[mc] += (duw0 * xd) * float(dp4a_i8(uw1a, x1, dp4a_i8(uw0a, x0, 0)));
                        if (wu_row1 != nullptr) u1[mc] += (duw1 * xd) * float(dp4a_i8(uw1b, x1, dp4a_i8(uw0b, x0, 0)));
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int mc = 0; mc < 4; ++mc) {
            if (mc < m_cnt) {
                float gv0 = g0[mc], gv1 = g1[mc], uv0 = u0[mc], uv1 = u1[mc];
                gv0 += __shfl_down_sync(0xffffffffu, gv0, 2); gv0 += __shfl_down_sync(0xffffffffu, gv0, 1);
                gv1 += __shfl_down_sync(0xffffffffu, gv1, 2); gv1 += __shfl_down_sync(0xffffffffu, gv1, 1);
                uv0 += __shfl_down_sync(0xffffffffu, uv0, 2); uv0 += __shfl_down_sync(0xffffffffu, uv0, 1);
                uv1 += __shfl_down_sync(0xffffffffu, uv1, 2); uv1 += __shfl_down_sync(0xffffffffu, uv1, 1);
                if (t_in == 0) {
                    const float ga0 = gv0 * g_sc;
                    const float ga1 = gv1 * g_sc;
                    smem_act[m_base + mc][r_loc0] = (ga0 / (1.0f + expf(-ga0))) * (uv0 * u_sc);
                    smem_act[m_base + mc][r_loc1] = (ga1 / (1.0f + expf(-ga1))) * (uv1 * u_sc);
                }
            }
        }
    }
    __syncthreads();
#endif

    const int n_out_blks = n_ff_exp >> 5;
    const int row_blk_base = row_base >> 5;
    for (int idx = warp_id; idx < valid_n * 2; idx += 4) {
        const int m = idx >> 1;
        const int sub_b = idx & 1;
        const int blk_g = row_blk_base + sub_b;
        if (blk_g < n_out_blks) {
            const float val = smem_act[m][sub_b * 32 + lane];
            const float amax = warp_reduce_max(fabsf(val));
            const float sum_x = warp_reduce_sum(val);
            const float d_q = amax / 127.0f;
            const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            BlockQ8_1& dst = out_xq[size_t(s_ts[m]) * n_out_blks + blk_g];
            dst.qs[lane] = int8_t(max(-127, min(127, q)));
            if (lane == 0) {
                dst.ds = __floats2half2_rn(
                    fminf(d_q, 65504.0f),
                    fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
                );
            }
        }
    }
}

extern "C" {

// ============================================================================
// 1. Dynamic Activation Quantization (`f32 -> Q8_1` & `f32 -> Q8_0`)
// ============================================================================

// Grid: (ceil(n_blocks / 4), n_tok, 1), Block: (32, 4, 1)
// Stores `ds = half2(d, sum_of_original_floats)` matching `ggml-cuda` & `Strata` (`q8_1_finite.hpp`).
__global__ void quantize_q8_1_f32(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ out,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int blk_idx = int(blockIdx.x) * int(blockDim.y) + int(threadIdx.y);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (blk_idx >= n_blocks || tok >= n_tok) return;

    const float val = x[size_t(tok) * cols + blk_idx * 32 + lane];
    const float amax = warp_reduce_max(fabsf(val));
    const float sum_x = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const int8_t qs = int8_t(max(-127, min(127, q)));

    BlockQ8_1& dst = out[size_t(tok) * n_blocks + blk_idx];
    dst.qs[lane] = qs;
    if (lane == 0) {
        dst.ds = __floats2half2_rn(
            fminf(d, 65504.0f),
            fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
        );
    }
}

// Fused SwiGLU + Q8_1 quantization (`y_q8_1 = quantize_q8_1(silu(gate) * up)`), eliminating
// an entire global-memory roundtrip of `[n_tok, n_ff]` floats before `ffn_down`!
// Grid: (ceil(n_blocks / 4), n_tok, 1), Block: (32, 4, 1)
__global__ void swiglu_quantize_q8_1_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_1* __restrict__ out,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int blk_idx = int(blockIdx.x) * int(blockDim.y) + int(threadIdx.y);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (blk_idx >= n_blocks || tok >= n_tok) return;

    const size_t idx = size_t(tok) * cols + blk_idx * 32 + lane;
    const float g = gate[idx];
    const float val = (g / (1.0f + expf(-g))) * up[idx];
    const float amax = warp_reduce_max(fabsf(val));
    const float sum_x = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const int8_t qs = int8_t(max(-127, min(127, q)));

    BlockQ8_1& dst = out[size_t(tok) * n_blocks + blk_idx];
    dst.qs[lane] = qs;
    if (lane == 0) {
        dst.ds = __floats2half2_rn(
            fminf(d, 65504.0f),
            fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
        );
    }
}

// Fused `[gate, up]` (`[n_rows, 2 * n_ff]`) SwiGLU + `Q8_1` quantization (`[n_rows, n_ff / 32]`).
// Grid: (ceil(n_blocks / 4), n_rows, 1), Block: (32, 4, 1)
__global__ void swiglu_fused_quantize_q8_1_f32(
    const float* __restrict__ gate_up,
    BlockQ8_1* __restrict__ out,
    int n_ff,
    int n_rows
) {
    const int n_blocks = n_ff >> 5;
    const int blk_idx = int(blockIdx.x) * int(blockDim.y) + int(threadIdx.y);
    const int row = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (blk_idx >= n_blocks || row >= n_rows) return;

    const float* src = gate_up + size_t(row) * (2 * n_ff);
    const int col = blk_idx * 32 + lane;
    const float g = src[col];
    const float val = (g / (1.0f + expf(-g))) * src[n_ff + col];
    const float amax = warp_reduce_max(fabsf(val));
    const float sum_x = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const int8_t qs = int8_t(max(-127, min(127, q)));

    BlockQ8_1& dst = out[size_t(row) * n_blocks + blk_idx];
    dst.qs[lane] = qs;
    if (lane == 0) {
        dst.ds = __floats2half2_rn(
            fminf(d, 65504.0f),
            fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
        );
    }
}

// ============================================================================
// 2. MMVQ Quantized Decode GEMV / Small-Batch Shared-Weight GEMM (`n_tok = 1..16`)
// ============================================================================

// `Qi = 4` (`VDR = 2`): 2 lanes cooperate on one `BlockQ4_0` (`iqs = 0` or `2`), reading
// coalesced aligned 32-bit chunks via `__funnelshift_r` + `__ldg`.
__device__ __forceinline__ float dot_q4_0_q8_1_half(const BlockQ4_0& wb, const BlockQ8_1& xb, int iqs) {
    const float d_w = __half2float(__ldg(&wb.d));
    const int v0 = load_i32_2b(wb.qs + 4 * iqs);
    const int v1 = load_i32_2b(wb.qs + 4 * (iqs + 1));
    const int* xqs = reinterpret_cast<const int*>(xb.qs);
    int sumi = 0;
    sumi = dp4a_i8(v0 & 0x0F0F0F0F, __ldg(&xqs[iqs]), sumi);
    sumi = dp4a_i8((v0 >> 4) & 0x0F0F0F0F, __ldg(&xqs[iqs + 4]), sumi);
    sumi = dp4a_i8(v1 & 0x0F0F0F0F, __ldg(&xqs[iqs + 1]), sumi);
    sumi = dp4a_i8((v1 >> 4) & 0x0F0F0F0F, __ldg(&xqs[iqs + 5]), sumi);
    const float2 ds = __half22float2(__ldg(&xb.ds));
    return d_w * (float(sumi) * ds.x - 4.0f * ds.y);
}

// Dual-mode `Q4_0 × Q8_1` MMVQ (ADR-042):
// - `n_tok == 1 && cols >= 2048`: `grid.x = rows`, 4 warps cooperate on 1 row (`384 B` SMEM)
// - `n_tok > 1` or `cols < 2048`: `grid.x = ceil(rows / 4)`, 1 warp per row (`0 B` SMEM, `0` barriers,
//   register-templated `<2>/<4>/<8>/<10>/<16>` + aligned 32-bit `__funnelshift_r` + `__ldg`!)
__global__ void __launch_bounds__(128, 4) mmvq_q4_0_q8_1(
    const BlockQ4_0* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    if (n_tok == 1 && cols >= 2048 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ4_0* w_row = w + size_t(row) * n_blocks;
        const int tid = warp_id * 32 + lane;
        const int iqs = 2 * (tid & 1);
        float acc = 0.0f;
        for (int kbx = tid >> 1; kbx < n_blocks; kbx += 64) {
            acc += dot_q4_0_q8_1_half(w_row[kbx], xq[kbx], iqs);
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ4_0* w_row = w + size_t(row) * n_blocks;
    if (n_tok <= 1) {
        mmvq_q4_0_multi<1>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 2) {
        mmvq_q4_0_multi<2>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 4) {
        mmvq_q4_0_multi<4>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 8) {
        mmvq_q4_0_multi<8>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 10) {
        mmvq_q4_0_multi<10>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else {
        mmvq_q4_0_multi<16>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    }
}

// Dual-mode `Q4_1 × Q8_1` MMVQ (`20B` 4-byte aligned `BlockQ4_1`, used by `ffn_down` in GGUF `-Q4_0` models!):
// `sum_j (dm.x * q_j + dm.y) * x_j = dm.x * ds.x * sum(q_j * x_q_j) + dm.y * ds.y` (`0.5 * dm.y * ds.y` per half-block).
__global__ void __launch_bounds__(128, 4) mmvq_q4_1_q8_1(
    const BlockQ4_1* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    if (n_tok == 1 && cols >= 2048 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ4_1* w_row = w + size_t(row) * n_blocks;
        const int tid = warp_id * 32 + lane;
        const int iqs = 2 * (tid & 1);
        float acc = 0.0f;
        for (int kbx = tid >> 1; kbx < n_blocks; kbx += 64) {
            const BlockQ4_1& wb = w_row[kbx];
            const BlockQ8_1& xb = xq[kbx];
            const int* wqs = reinterpret_cast<const int*>(wb.qs);
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int v = __ldg(&wqs[iqs + i]);
                sumi = dp4a_i8(v & 0x0F0F0F0F, __ldg(&xqs[iqs + i]), sumi);
                sumi = dp4a_i8((v >> 4) & 0x0F0F0F0F, __ldg(&xqs[iqs + i + 4]), sumi);
            }
            const float2 dm = __half22float2(__ldg(&wb.dm));
            const float2 ds = __half22float2(__ldg(&xb.ds));
            acc += dm.x * ds.x * float(sumi) + 0.5f * dm.y * ds.y;
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ4_1* w_row = w + size_t(row) * n_blocks;
    if (n_tok <= 1) {
        mmvq_q4_1_multi<1>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 2) {
        mmvq_q4_1_multi<2>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 4) {
        mmvq_q4_1_multi<4>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 8) {
        mmvq_q4_1_multi<8>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 10) {
        mmvq_q4_1_multi<10>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else {
        mmvq_q4_1_multi<16>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    }
}

// `Qi = 8` (`VDR = 2`): 4 lanes cooperate on one `BlockQ8_0` (`iqs = 0, 2, 4, 6`),
// reading aligned 32-bit chunks via `__funnelshift_r` + `__ldg` with `__launch_bounds__(128, 4)`!
__global__ void __launch_bounds__(128, 4) mmvq_q8_0_q8_1(
    const BlockQ8_0* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    if (n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ8_0* w_row = w + size_t(row) * n_blocks;
        const int tid = warp_id * 32 + lane;
        const int iqs = 2 * (tid & 3);
        float acc = 0.0f;
        for (int kbx = tid >> 2; kbx < n_blocks; kbx += 32) {
            const BlockQ8_0& wb = w_row[kbx];
            const float d_w = __half2float(__ldg(&wb.d));
            const int w0 = load_i32_2b(wb.qs + 4 * iqs);
            const int w1 = load_i32_2b(wb.qs + 4 * (iqs + 1));
            const BlockQ8_1& xb = xq[kbx];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
            sumi = dp4a_i8(w0, __ldg(&xqs[iqs]), sumi);
            sumi = dp4a_i8(w1, __ldg(&xqs[iqs + 1]), sumi);
            acc += d_w * __low2float(__ldg(&xb.ds)) * float(sumi);
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ8_0* w_row = w + size_t(row) * n_blocks;
    if (n_tok <= 1) {
        mmvq_q8_0_multi<1>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 2) {
        mmvq_q8_0_multi<2>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 4) {
        mmvq_q8_0_multi<4>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 8) {
        mmvq_q8_0_multi<8>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else if (n_tok <= 10) {
        mmvq_q8_0_multi<10>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    } else {
        mmvq_q8_0_multi<16>(w_row, xq, out, row, rows, n_blocks, n_tok, lane);
    }
}

// `ADR-047` (`B-P1-1`): Dedicated multi-token (`2 <= n_tok <= 4`) 4-warp cooperative `Q8_0 x Q8_1` MMVQ
// (`0-ULP` bit-exact with `mmvq_q8_0_q8_1` `n_tok=1` while keeping `mmvq_q8_0_q8_1` lean at `<= 64` regs / `384B` smem!).
// Grid: (rows, 1, 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) mmvq_q8_0_coop4w_q8_1(
    const BlockQ8_0* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const BlockQ8_0* w_row = w + size_t(row) * n_blocks;
    __shared__ float partial[4][3][32];
    if (n_tok <= 2) {
        mmvq_q8_0_coop4w<2>(partial, w_row, xq, out, row, rows, n_blocks, n_tok, lane, warp_id);
    } else {
        mmvq_q8_0_coop4w<4>(partial, w_row, xq, out, row, rows, n_blocks, n_tok, lane, warp_id);
    }
}

// `Q2_0 x Q8_1` MMVQ (`BlockQ2_0`: 64 weights in 18B = 2 x `BlockQ8_1`):
// 4 lanes cooperate on one `BlockQ2_0` (`sub = lane & 3`, reading 4 bytes = 16 weights = 4 `dp4a_i8` calls!).
__global__ void __launch_bounds__(128, 1) mmvq_q2_0_q8_1(
    const BlockQ2_0* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_b64 = cols >> 6;
    const int n_q8 = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;

    const BlockQ2_0* w_row = w + size_t(row) * n_b64;
    const int sub = lane & 3;         // 0..3 -> 16 weights each
    const int q8_half = sub >> 1;     // 0 or 1 (which of the two 32-elem BlockQ8_1s)
    const int q8_quad = (sub & 1) * 4;// 0 or 4 (int32 offset inside BlockQ8_1.qs)
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int b64 = lane >> 2; b64 < n_b64; b64 += 8) {
        const BlockQ2_0& wb = w_row[b64];
        const float d_w = __half2float(wb.d);
        const uint32_t raw4 = uint32_t(load_i32_2b(wb.qs + 4 * sub));
        const int s0 = unpack_q2_0_byte_s8x4(uint8_t(raw4 & 0xFFu));
        const int s1 = unpack_q2_0_byte_s8x4(uint8_t((raw4 >> 8) & 0xFFu));
        const int s2 = unpack_q2_0_byte_s8x4(uint8_t((raw4 >> 16) & 0xFFu));
        const int s3 = unpack_q2_0_byte_s8x4(uint8_t((raw4 >> 24) & 0xFFu));

        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_q8 + 2 * b64 + q8_half];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            int sumi = 0;
            sumi = dp4a_i8(s0, xqs[0], sumi);
            sumi = dp4a_i8(s1, xqs[1], sumi);
            sumi = dp4a_i8(s2, xqs[2], sumi);
            sumi = dp4a_i8(s3, xqs[3], sumi);
            acc[t] += d_w * __low2float(xb.ds) * float(sumi);
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            out[size_t(t) * rows + row] = sum;
        }
    }
}
// `Q5_0 x Q8_1` MMVQ (`BlockQ5_0`: 32 weights in 22B):
// `sub = lane & 3` (`j0 = sub * 4` in `0, 4, 8, 12`), 8 blocks per warp iteration!
__global__ void __launch_bounds__(128, 4) mmvq_q5_0_q8_1(
    const BlockQ5_0* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;

    const BlockQ5_0* w_row = w + size_t(row) * n_blocks;
    const int sub = lane & 3;
    const int j0 = sub * 4;
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int kbx = lane >> 2; kbx < n_blocks; kbx += 8) {
        const BlockQ5_0& wb = w_row[kbx];
        const float d_w = __half2float(wb.d);
        const uint32_t qh = uint32_t(load_i32_2b(wb.qh));
        const uint32_t qs4 = uint32_t(load_i32_2b(wb.qs + j0));
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
            const int q0 = int((qb & 0x0Fu) | (((qh >> (j0 + k)) & 1u) << 4)) - 16;
            const int q1 = int((qb >> 4) | (((qh >> (16 + j0 + k)) & 1u) << 4)) - 16;
            w_lo |= uint32_t(uint8_t(int8_t(q0))) << (8 * k);
            w_hi |= uint32_t(uint8_t(int8_t(q1))) << (8 * k);
        }
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[sub], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + sub], sumi);
            acc[t] += d_w * __low2float(xb.ds) * float(sumi);
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

__device__ __forceinline__ void unpack_q5_1_pair(int vl, int vh, int& vi0, int& vi1) {
    vi0  = (vl >>  0) & 0x0F0F0F0F;
    vi0 |= (vh <<  4) & 0x00000010;
    vi0 |= (vh << 11) & 0x00001000;
    vi0 |= (vh << 18) & 0x00100000;
    vi0 |= (vh << 25) & 0x10000000;

    vi1  = (vl >>  4) & 0x0F0F0F0F;
    vi1 |= (vh >> 12) & 0x00000010;
    vi1 |= (vh >>  5) & 0x00001000;
    vi1 |= (vh <<  2) & 0x00100000;
    vi1 |= (vh <<  9) & 0x10000000;
}

// Dual-mode `Q5_1 x Q8_1` MMVQ (`24B` 4-byte aligned `BlockQ5_1`, `__launch_bounds__(128, 8)`):
__global__ void __launch_bounds__(128, 4) mmvq_q5_1_q8_1(
    const BlockQ5_1* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    if (n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ5_1* w_row = w + size_t(row) * n_blocks;
        const int tid = warp_id * 32 + lane;
        const int iqs = 2 * (tid & 1);
        float acc = 0.0f;
        for (int kbx = tid >> 1; kbx < n_blocks; kbx += 64) {
            const BlockQ5_1& wb = w_row[kbx];
            const BlockQ8_1& xb = xq[kbx];
            const int* wqs = reinterpret_cast<const int*>(wb.qs);
            const int qh32 = *reinterpret_cast<const int*>(wb.qh);
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int vi0, vi1;
                unpack_q5_1_pair(wqs[iqs + i], qh32 >> (4 * (iqs + i)), vi0, vi1);
                sumi = dp4a_i8(vi0, xqs[iqs + i], sumi);
                sumi = dp4a_i8(vi1, xqs[iqs + i + 4], sumi);
            }
            const float2 dm = __half22float2(wb.dm);
            const float2 ds = __half22float2(xb.ds);
            acc += dm.x * ds.x * float(sumi) + 0.5f * dm.y * ds.y;
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ5_1* w_row = w + size_t(row) * n_blocks;
    const int iqs = 2 * (lane & 1);
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int kbx = lane >> 1; kbx < n_blocks; kbx += 16) {
        const BlockQ5_1& wb = w_row[kbx];
        const float2 dm = __half22float2(wb.dm);
        const int* wqs = reinterpret_cast<const int*>(wb.qs);
        const int qh32 = *reinterpret_cast<const int*>(wb.qh);
        int vi0_0, vi1_0, vi0_1, vi1_1;
        unpack_q5_1_pair(wqs[iqs], qh32 >> (4 * iqs), vi0_0, vi1_0);
        unpack_q5_1_pair(wqs[iqs + 1], qh32 >> (4 * (iqs + 1)), vi0_1, vi1_1);

        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
            const float2 ds = __half22float2(xb.ds);
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
            sumi = dp4a_i8(vi0_0, xqs[iqs], sumi);
            sumi = dp4a_i8(vi1_0, xqs[iqs + 4], sumi);
            sumi = dp4a_i8(vi0_1, xqs[iqs + 1], sumi);
            sumi = dp4a_i8(vi1_1, xqs[iqs + 5], sumi);
            acc[t] += dm.x * ds.x * float(sumi) + 0.5f * dm.y * ds.y;
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

// `IQ4_NL x Q8_1` MMVQ (`BlockIQ4NL`: 32 weights in 18B):
__global__ void __launch_bounds__(128, 1) mmvq_iq4_nl_q8_1(
    const BlockIQ4NL* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;

    const BlockIQ4NL* w_row = w + size_t(row) * n_blocks;
    const int sub = lane & 3;
    const int j0 = sub * 4;
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int kbx = lane >> 2; kbx < n_blocks; kbx += 8) {
        const BlockIQ4NL& wb = w_row[kbx];
        const float d_w = __half2float(wb.d);
        const uint32_t qs4 = uint32_t(load_i32_2b(wb.qs + j0));
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
            w_lo |= uint32_t(uint8_t(c_kvalues_iq4nl[qb & 0x0Fu])) << (8 * k);
            w_hi |= uint32_t(uint8_t(c_kvalues_iq4nl[qb >> 4])) << (8 * k);
        }
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_blocks + kbx];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[sub], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + sub], sumi);
            acc[t] += d_w * __low2float(xb.ds) * float(sumi);
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

// `Q3_K x Q8_1` MMVQ (`BlockQ3K`: 256 weights in 110B):
// `is = lane >> 1` (0..15 sub-blocks of 16), `part = lane & 1` (8 elements per lane -> 2 `dp4a_i8`!).
__global__ void __launch_bounds__(128, 1) mmvq_q3_k_q8_1(
    const BlockQ3K* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_sb = cols >> 8;
    const int n_q8 = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;

    const BlockQ3K* w_row = w + size_t(row) * n_sb;
    const int is = lane >> 1;            // 0..15
    const int part = lane & 1;           // 0..1
    const int half128 = is >> 3;         // 0..1
    const int j = (is >> 1) & 3;         // 0..3
    const int shift = 2 * j;
    const uint8_t m = uint8_t(1u << (4 * half128 + j));
    const int l0 = (is & 1) * 16 + part * 8; // 0, 8, 16, 24
    const int q8_sub = is >> 1;          // 0..7 (which 32-elem BlockQ8_1)
    const int q8_quad = (is & 1) * 4 + part * 2; // int32 index inside BlockQ8_1.qs (0, 2, 4, 6)
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const BlockQ3K& blk = w_row[sb];
        const float d_all = __half2float(blk.d);
        const uint32_t a0 = uint32_t(load_i32_2b(blk.scales + 0));
        const uint32_t a1 = uint32_t(load_i32_2b(blk.scales + 4));
        const uint32_t tmp = uint32_t(load_i32_2b(blk.scales + 8));
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        uint32_t aux[4];
        aux[0] = (a0 & km2) | ((tmp & km1) << 4);
        aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
        aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        const float dl = d_all * float(int(reinterpret_cast<const int8_t*>(aux)[is]) - 32);

        const uint8_t* qp = blk.qs + half128 * 32 + l0;
        const uint8_t* hp = blk.hmask + l0;
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int qv0 = int((qp[k] >> shift) & 3u) - ((hp[k] & m) ? 0 : 4);
            const int qv1 = int((qp[4 + k] >> shift) & 3u) - ((hp[4 + k] & m) ? 0 : 4);
            w0 |= uint32_t(uint8_t(int8_t(qv0))) << (8 * k);
            w1 |= uint32_t(uint8_t(int8_t(qv1))) << (8 * k);
        }
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_q8 + sb * 8 + q8_sub];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            int sumi = dp4a_i8(int(w0), xqs[0], 0);
            sumi = dp4a_i8(int(w1), xqs[1], sumi);
            acc[t] += dl * __low2float(xb.ds) * float(sumi);
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

// `IQ4_XS x Q8_1` MMVQ (`BlockIQ4XS`: 256 weights in 136B):
// `ib = lane >> 2` (0..7 sub-blocks of 32), `quad = lane & 3` (`j0 = quad * 4` in `0, 4, 8, 12`).
__global__ void __launch_bounds__(128, 4) mmvq_iq4_xs_q8_1(
    const BlockIQ4XS* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_sb = cols >> 8;
    const int n_q8 = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int ib = lane >> 2;
    const int quad = lane & 3;
    const int j0 = quad * 4;

    if (n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockIQ4XS* w_row = w + size_t(row) * n_sb;
        float acc = 0.0f;
        for (int sb = warp_id; sb < n_sb; sb += 4) {
            const BlockIQ4XS& blk = w_row[sb];
            const int ls = int((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                         | int(((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = __half2float(blk.d) * float(ls - 32);
            const uint32_t qs4 = uint32_t(load_i32_2b(blk.qs + ib * 16 + j0));
            uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
                w_lo |= uint32_t(uint8_t(c_kvalues_iq4nl[qb & 0x0Fu])) << (8 * k);
                w_hi |= uint32_t(uint8_t(c_kvalues_iq4nl[qb >> 4])) << (8 * k);
            }
            const BlockQ8_1& xb = xq[sb * 8 + ib];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[quad], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + quad], sumi);
            acc += dl * __low2float(xb.ds) * float(sumi);
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;

    const BlockIQ4XS* w_row = w + size_t(row) * n_sb;
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        const BlockIQ4XS& blk = w_row[sb];
        const int ls = int((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                     | int(((blk.scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = __half2float(blk.d) * float(ls - 32);
        const uint32_t qs4 = uint32_t(load_i32_2b(blk.qs + ib * 16 + j0));
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
            w_lo |= uint32_t(uint8_t(c_kvalues_iq4nl[qb & 0x0Fu])) << (8 * k);
            w_hi |= uint32_t(uint8_t(c_kvalues_iq4nl[qb >> 4])) << (8 * k);
        }
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_q8 + sb * 8 + ib];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[quad], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + quad], sumi);
            acc[t] += dl * __low2float(xb.ds) * float(sumi);
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

// Each superblock has 256 elements = 8 sub-blocks of 32 (`BlockQ8_1`).
// Across 32 lanes: `sub = lane >> 2` (0..7), `quad = lane & 3` (0..3, 4 bytes = 4 elements per quad!).
// Wait: 8 sub-blocks * 8 quads/sub-block = 64 quads per 256-elem superblock -> each lane handles 2 quads!

__global__ void __launch_bounds__(128, 4) mmvq_q4_k_q8_1(
    const BlockQ4K* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_sb = cols >> 8;
    const int n_q8 = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int chunk64 = lane >> 3;
    const int q_idx = lane & 7;

    if (n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ4K* w_row = w + size_t(row) * n_sb;
        float acc = 0.0f;
        for (int sb = warp_id; sb < n_sb; sb += 4) {
            const BlockQ4K& blk = w_row[sb];
            const float2 dm = __half22float2(__ldg(&blk.dm));
            uint8_t sc0, m0, sc1, m1;
            decode_q4k_scale_min(2 * chunk64 + 0, blk.scales, sc0, m0);
            decode_q4k_scale_min(2 * chunk64 + 1, blk.scales, sc1, m1);
            const int packed = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
            const BlockQ8_1* x_sb = xq + sb * 8;
            const BlockQ8_1& xb0 = x_sb[2 * chunk64 + 0];
            const BlockQ8_1& xb1 = x_sb[2 * chunk64 + 1];
            const int dot0 = dp4a_i8(packed & 0x0F0F0F0F, __ldg(&reinterpret_cast<const int*>(xb0.qs)[q_idx]), 0);
            const int dot1 = dp4a_i8((packed >> 4) & 0x0F0F0F0F, __ldg(&reinterpret_cast<const int*>(xb1.qs)[q_idx]), 0);
            const float2 ds0 = __half22float2(__ldg(&xb0.ds));
            const float2 ds1 = __half22float2(__ldg(&xb1.ds));
            float term = dm.x * (float(sc0) * ds0.x * float(dot0) + float(sc1) * ds1.x * float(dot1));
            if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
            acc += term;
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ4K* w_row = w + size_t(row) * n_sb;
    if (n_tok <= 1) {
        mmvq_q4_k_multi<1>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 2) {
        mmvq_q4_k_multi<2>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 4) {
        mmvq_q4_k_multi<4>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 8) {
        mmvq_q4_k_multi<8>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 10) {
        mmvq_q4_k_multi<10>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else {
        mmvq_q4_k_multi<16>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    }
}

__global__ void __launch_bounds__(128, 4) mmvq_q5_k_q8_1(
    const BlockQ5K* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_sb = cols >> 8;
    const int n_q8 = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int chunk64 = lane >> 3;
    const int q_idx = lane & 7;

    if (n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ5K* w_row = w + size_t(row) * n_sb;
        float acc = 0.0f;
        for (int sb = warp_id; sb < n_sb; sb += 4) {
            const BlockQ5K& blk = w_row[sb];
            const float2 dm = __half22float2(__ldg(&blk.dm));
            uint8_t sc0, m0, sc1, m1;
            decode_q4k_scale_min(2 * chunk64 + 0, blk.scales, sc0, m0);
            decode_q4k_scale_min(2 * chunk64 + 1, blk.scales, sc1, m1);

            const int packed = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
            const int qh4 = __ldg(&reinterpret_cast<const int*>(blk.qh)[q_idx]);
            const int hi0 = ((qh4 >> (2 * chunk64)) & 0x01010101) << 4;
            const int hi1 = ((qh4 >> (2 * chunk64 + 1)) & 0x01010101) << 4;
            const int q0 = (packed & 0x0F0F0F0F) | hi0;
            const int q1 = ((packed >> 4) & 0x0F0F0F0F) | hi1;

            const BlockQ8_1* x_sb = xq + sb * 8;
            const BlockQ8_1& xb0 = x_sb[2 * chunk64 + 0];
            const BlockQ8_1& xb1 = x_sb[2 * chunk64 + 1];
            const int dot0 = dp4a_i8(q0, __ldg(&reinterpret_cast<const int*>(xb0.qs)[q_idx]), 0);
            const int dot1 = dp4a_i8(q1, __ldg(&reinterpret_cast<const int*>(xb1.qs)[q_idx]), 0);
            const float2 ds0 = __half22float2(__ldg(&xb0.ds));
            const float2 ds1 = __half22float2(__ldg(&xb1.ds));

            float term = dm.x * (float(sc0) * ds0.x * float(dot0) + float(sc1) * ds1.x * float(dot1));
            if (q_idx == 0) {
                term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
            }
            acc += term;
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ5K* w_row = w + size_t(row) * n_sb;
    if (n_tok <= 1) {
        mmvq_q5_k_multi<1>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 2) {
        mmvq_q5_k_multi<2>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 4) {
        mmvq_q5_k_multi<4>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 8) {
        mmvq_q5_k_multi<8>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 10) {
        mmvq_q5_k_multi<10>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else {
        mmvq_q5_k_multi<16>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    }
}

__global__ void __launch_bounds__(128, 4) mmvq_q6_k_q8_1(
    const BlockQ6K* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int n_sb = cols >> 8;
    const int n_q8 = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    const int half128 = lane >> 4;
    const int sub_pair = (lane >> 3) & 1;
    const int q_idx = lane & 7;
    const int sc_half = q_idx >> 2;
    const int quad_a = sub_pair;
    const int quad_b = sub_pair + 2;

    if (n_tok == 1 && cols >= 2048 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const BlockQ6K* w_row = w + size_t(row) * n_sb;
        float acc = 0.0f;
        for (int sb = warp_id; sb < n_sb; sb += 4) {
            const BlockQ6K& blk = w_row[sb];
            const float d = __half2float(__ldg(&blk.d));
            const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
            const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
            const int8_t* sc_ptr = blk.scales + half128 * 8;

            const int qa_raw = (ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4);
            const int qb_raw = ((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4);
            const int qa = (qa_raw + 0x60606060) ^ 0x80808080;
            const int qb = (qb_raw + 0x60606060) ^ 0x80808080;

            const float sca = float(__ldg(&sc_ptr[sc_half + 2 * quad_a]));
            const float scb = float(__ldg(&sc_ptr[sc_half + 2 * quad_b]));
            const BlockQ8_1* x_sb = xq + sb * 8 + half128 * 4;
            const BlockQ8_1& xba = x_sb[quad_a];
            const BlockQ8_1& xbb = x_sb[quad_b];
            const int dota = dp4a_i8(qa, __ldg(&reinterpret_cast<const int*>(xba.qs)[q_idx]), 0);
            const int dotb = dp4a_i8(qb, __ldg(&reinterpret_cast<const int*>(xbb.qs)[q_idx]), 0);
            acc += d * (sca * __low2float(__ldg(&xba.ds)) * float(dota) + scb * __low2float(__ldg(&xbb.ds)) * float(dotb));
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ6K* w_row = w + size_t(row) * n_sb;
    if (n_tok <= 1) {
        mmvq_q6_k_multi<1>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 2) {
        mmvq_q6_k_multi<2>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 4) {
        mmvq_q6_k_multi<4>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 8) {
        mmvq_q6_k_multi<8>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else if (n_tok <= 10) {
        mmvq_q6_k_multi<10>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    } else {
        mmvq_q6_k_multi<16>(w_row, xq, out, row, rows, n_sb, n_q8, n_tok, lane);
    }
}

// Unquantized F16 / BF16 / F32 GEMV & 2D-chunked small-row GEMM (ADR-042):
// Grid: `(rows, ceil(n_tok / 16), 1)` for 4-warp cooperative 128-bit path, or `(ceil(rows / 4), ceil(n_tok / 16), 1)` fallback.
// Zero `__local_depot` spills across all token counts!
__global__ void __launch_bounds__(128, 4) mmvq_float_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tok_off = int(blockIdx.y) * MMVQ_MAX_TOK;
    const int b_tok = min(n_tok - tok_off, MMVQ_MAX_TOK);
    if (b_tok <= 0) return;

    const float* x_chunk = x + size_t(tok_off) * cols;
    float* out_chunk = out + size_t(tok_off) * rows;
    __shared__ float partial[3][MMVQ_MAX_TOK][32];

    // 4-warp cooperative 128-bit vectorized fastpath for ALL `b_tok = 1..16` (`BF16`, `F16`, and `F32`!)
    if (cols >= 1024
        && (dtype == DTYPE_BF16 || dtype == DTYPE_F16 || dtype == DTYPE_F32)
        && (cols & 7) == 0
        && ((uintptr_t(w_bytes) | uintptr_t(x) | row_bytes) & 15u) == 0u) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const uint8_t* w_row = w_bytes + size_t(row) * row_bytes;
        float* pf = &partial[0][0][0];
        if (b_tok == 1) {
            mmvq_float_coop4w_multi<1>(w_row, x_chunk, out_chunk, pf, dtype, row, rows, cols, 1, warp_id, lane);
        } else if (b_tok <= 2) {
            mmvq_float_coop4w_multi<2>(w_row, x_chunk, out_chunk, pf, dtype, row, rows, cols, b_tok, warp_id, lane);
        } else if (b_tok <= 4) {
            mmvq_float_coop4w_multi<4>(w_row, x_chunk, out_chunk, pf, dtype, row, rows, cols, b_tok, warp_id, lane);
        } else if (b_tok <= 8) {
            mmvq_float_coop4w_multi<8>(w_row, x_chunk, out_chunk, pf, dtype, row, rows, cols, b_tok, warp_id, lane);
        } else if (b_tok <= 10) {
            mmvq_float_coop4w_multi<10>(w_row, x_chunk, out_chunk, pf, dtype, row, rows, cols, b_tok, warp_id, lane);
        } else {
            mmvq_float_coop4w_multi<16>(w_row, x_chunk, out_chunk, pf, dtype, row, rows, cols, b_tok, warp_id, lane);
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const uint8_t* w_row = w_bytes + size_t(row) * row_bytes;
    if (b_tok == 1) {
        mmvq_float_1w_multi<1>(w_row, x_chunk, out_chunk, dtype, row, rows, cols, 1, lane);
    } else if (b_tok <= 2) {
        mmvq_float_1w_multi<2>(w_row, x_chunk, out_chunk, dtype, row, rows, cols, b_tok, lane);
    } else if (b_tok <= 4) {
        mmvq_float_1w_multi<4>(w_row, x_chunk, out_chunk, dtype, row, rows, cols, b_tok, lane);
    } else if (b_tok <= 8) {
        mmvq_float_1w_multi<8>(w_row, x_chunk, out_chunk, dtype, row, rows, cols, b_tok, lane);
    } else if (b_tok <= 10) {
        mmvq_float_1w_multi<10>(w_row, x_chunk, out_chunk, dtype, row, rows, cols, b_tok, lane);
    } else {
        mmvq_float_1w_multi<16>(w_row, x_chunk, out_chunk, dtype, row, rows, cols, b_tok, lane);
    }
}

// ============================================================================
// 3. Turing/Ampere+ `wmma` 16x16x16 FP16 Tensor Core Batched Prefill GEMM
// ============================================================================
// Bank-conflict-free shared-memory stride (`40` halves = `80` bytes = 20 32-bit banks, odd multiple of 4).
static constexpr int WMMA_SMEM_STRIDE = 40;

// Vectorized block dequantizer unpacking `[64 rows x 32 cols]` of `W` at `k0` (`k0 % 32 == 0`)
// into `smem_w[64, ld_smem]` across 128 threads (`2` threads per row, `16` contiguous cols per thread).
static __device__ __forceinline__ void dequant_tile_64x32_to_smem_f16(
    half* __restrict__ smem_w,
    int ld_smem,
    const uint8_t* __restrict__ w_bytes,
    int dtype,
    int row_base,
    int rows,
    int k0,
    size_t row_bytes,
    int tid
) {
    const int r_local = tid >> 1; // 0..63
    const int half_id = tid & 1;  // 0..1
    const int r = row_base + r_local;
    half* dst_row = smem_w + r_local * ld_smem;

    if (r >= rows) {
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = __float2half(0.0f);
        return;
    }

    const uint8_t* w_row = w_bytes + size_t(r) * row_bytes;
    if (dtype == DTYPE_Q8_0) {
        const BlockQ8_0& blk = reinterpret_cast<const BlockQ8_0*>(w_row)[k0 >> 5];
        const float d = __half2float(blk.d);
        const int8_t* qs = blk.qs + half_id * 16;
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int w4 = load_i32_2b(qs + 4 * m);
            const int8_t* b4 = reinterpret_cast<const int8_t*>(&w4);
            dst[4 * m + 0] = __float2half(d * float(b4[0]));
            dst[4 * m + 1] = __float2half(d * float(b4[1]));
            dst[4 * m + 2] = __float2half(d * float(b4[2]));
            dst[4 * m + 3] = __float2half(d * float(b4[3]));
        }
    } else if (dtype == DTYPE_Q4_0) {
        const BlockQ4_0& blk = reinterpret_cast<const BlockQ4_0*>(w_row)[k0 >> 5];
        const float d = __half2float(blk.d);
        const uint8_t* qs = blk.qs + half_id * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = qs[j];
            dst_row[half_id * 8 + j] = __float2half(d * float(int(byte & 0x0Fu) - 8));
            dst_row[16 + half_id * 8 + j] = __float2half(d * float(int(byte >> 4) - 8));
        }
    } else if (dtype == DTYPE_Q4_1) {
        const BlockQ4_1& blk = reinterpret_cast<const BlockQ4_1*>(w_row)[k0 >> 5];
        const float2 dm = __half22float2(blk.dm);
        const uint8_t* qs = blk.qs + half_id * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = qs[j];
            dst_row[half_id * 8 + j] = __float2half(dm.x * float(byte & 0x0Fu) + dm.y);
            dst_row[16 + half_id * 8 + j] = __float2half(dm.x * float(byte >> 4) + dm.y);
        }
    } else if (dtype == DTYPE_Q5_1) {
        const BlockQ5_1& blk = reinterpret_cast<const BlockQ5_1*>(w_row)[k0 >> 5];
        const float2 dm = __half22float2(blk.dm);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
        const uint8_t* qs = blk.qs + half_id * 8;
        const int j_base = half_id * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = qs[j];
            const int jb = j_base + j;
            const int q0 = int(byte & 0x0Fu) | int(((qh >> jb) & 1u) << 4);
            const int q1 = int(byte >> 4) | int(((qh >> (16 + jb)) & 1u) << 4);
            dst_row[jb] = __float2half(dm.x * float(q0) + dm.y);
            dst_row[16 + jb] = __float2half(dm.x * float(q1) + dm.y);
        }
    } else if (dtype == DTYPE_Q2_0) {
        const BlockQ2_0& blk = reinterpret_cast<const BlockQ2_0*>(w_row)[k0 >> 6];
        const float d = __half2float(blk.d);
        const uint32_t p4 = uint32_t(load_i32_2b(blk.qs + ((k0 & 32) >> 2) + half_id * 4));
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int code = int((p4 >> (2 * j)) & 3u) - 1;
            dst[j] = __float2half(d * float(code));
        }
    } else if (dtype == DTYPE_F16) {
        const half* src = reinterpret_cast<const half*>(w_row) + k0 + half_id * 16;
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = src[j];
    } else if (dtype == DTYPE_BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w_row) + k0 + half_id * 16;
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = __float2half(bf16_to_f32(src[j]));
    } else if (dtype == DTYPE_F32) {
        const float* src = reinterpret_cast<const float*>(w_row) + k0 + half_id * 16;
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = __float2half(src[j]);
    } else if (dtype == DTYPE_Q3_K) {
        const BlockQ3K& blk = reinterpret_cast<const BlockQ3K*>(w_row)[k0 >> 8];
        const int rem0 = (k0 & 255) + half_id * 16;
        const int is = rem0 >> 4;
        const uint32_t a_sc = uint32_t(load_i32_2b(blk.scales + ((is & 4) ? 4 : 0)));
        const uint32_t tmp = uint32_t(load_i32_2b(blk.scales + 8));
        const int byte_lane = is & 3;
        const uint32_t nib = ((a_sc >> ((is >= 8) ? 4 : 0)) >> (8 * byte_lane)) & 0x0Fu;
        const uint32_t hi2 = ((tmp >> (2 * (is >> 2))) >> (8 * byte_lane)) & 0x03u;
        const float d_sc = __half2float(blk.d) * float(int(nib | (hi2 << 4)) - 32);
        const int half128 = rem0 >> 7;
        const int j_q = (rem0 >> 5) & 3;
        const int l0 = rem0 & 31;
        const uint8_t m = uint8_t(1u << (4 * half128 + j_q));
        const uint8_t* qs = blk.qs + half128 * 32 + l0;
        const uint8_t* hm = blk.hmask + l0;
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qv = int((qs[j] >> (2 * j_q)) & 3u) - ((hm[j] & m) ? 0 : 4);
            dst[j] = __float2half(d_sc * float(qv));
        }
    } else if (dtype == DTYPE_IQ4_XS) {
        const BlockIQ4XS& blk = reinterpret_cast<const BlockIQ4XS*>(w_row)[k0 >> 8];
        const int ib = (k0 & 255) >> 5;
        const int ls = int((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                     | int(((blk.scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = __half2float(blk.d) * float(ls - 32);
        const uint8_t* qs = blk.qs + ib * 16;
        half* dst = dst_row + half_id * 16;
        if (half_id == 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = __float2half(dl * float(c_kvalues_iq4nl[qs[j] & 0x0Fu]));
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = __float2half(dl * float(c_kvalues_iq4nl[qs[j] >> 4]));
        }
    } else if (dtype == DTYPE_Q4_K) {
        const BlockQ4K& blk = reinterpret_cast<const BlockQ4K*>(w_row)[k0 >> 8];
        const float2 dm = __half22float2(blk.dm);
        const int rem32 = k0 & 255;
        const int chunk64 = rem32 >> 6;
        const int half32 = (rem32 >> 5) & 1;
        uint8_t sc, m;
        decode_q4k_scale_min(2 * chunk64 + half32, blk.scales, sc, m);
        const float d_sc = dm.x * float(sc);
        const float d_min = dm.y * float(m);
        const uint8_t* qs = blk.qs + chunk64 * 32 + half_id * 16;
        half* dst = dst_row + half_id * 16;
        if (half32 == 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = __float2half(d_sc * float(qs[j] & 0x0Fu) - d_min);
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[j] = __float2half(d_sc * float(qs[j] >> 4) - d_min);
        }
    } else if (dtype == DTYPE_Q5_K) {
        const BlockQ5K& blk = reinterpret_cast<const BlockQ5K*>(w_row)[k0 >> 8];
        const float2 dm = __half22float2(blk.dm);
        const int rem32 = k0 & 255;
        const int chunk64 = rem32 >> 6;
        const int half32 = (rem32 >> 5) & 1;
        uint8_t sc, m;
        decode_q4k_scale_min(2 * chunk64 + half32, blk.scales, sc, m);
        const float d_sc = dm.x * float(sc);
        const float d_min = dm.y * float(m);
        const uint8_t* qs = blk.qs + chunk64 * 32 + half_id * 16;
        const uint8_t* qh = blk.qh + half_id * 16;
        const int qh_shift = 2 * chunk64 + half32;
        half* dst = dst_row + half_id * 16;
        if (half32 == 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int q5 = int(qs[j] & 0x0Fu) | int(((qh[j] >> qh_shift) & 1u) << 4);
                dst[j] = __float2half(d_sc * float(q5) - d_min);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int q5 = int(qs[j] >> 4) | int(((qh[j] >> qh_shift) & 1u) << 4);
                dst[j] = __float2half(d_sc * float(q5) - d_min);
            }
        }
    } else if (dtype == DTYPE_NVFP4) {
        const BlockNvFp4& blk = reinterpret_cast<const BlockNvFp4*>(w_row)[k0 >> 6];
        const int sub = ((k0 & 32) >> 4) + half_id;
        const float d = decode_ue4m3_f32(blk.d[sub]);
        const uint8_t* qp = blk.qs + sub * 8;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u;
        const uint32_t qs0 = aligned4 ? reinterpret_cast<const uint32_t*>(qp)[0] : uint32_t(load_i32_2b(qp));
        const uint32_t qs1 = aligned4 ? reinterpret_cast<const uint32_t*>(qp)[1] : uint32_t(load_i32_2b(qp + 4));
        uint32_t w_lo0, w_hi0, w_lo1, w_hi1;
        unpack_nvfp4_8_s8x4(qs0, w_lo0, w_hi0);
        unpack_nvfp4_8_s8x4(qs1, w_lo1, w_hi1);
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[k]      = __float2half(d * float(int8_t((w_lo0 >> (8 * k)) & 0xFFu)));
            dst[4 + k]  = __float2half(d * float(int8_t((w_lo1 >> (8 * k)) & 0xFFu)));
            dst[8 + k]  = __float2half(d * float(int8_t((w_hi0 >> (8 * k)) & 0xFFu)));
            dst[12 + k] = __float2half(d * float(int8_t((w_hi1 >> (8 * k)) & 0xFFu)));
        }
    } else if (dtype == DTYPE_Q6_K) {
        const BlockQ6K& blk = reinterpret_cast<const BlockQ6K*>(w_row)[k0 >> 8];
        const int rem0 = (k0 & 255) + half_id * 16;
        const int half128 = rem0 >> 7;
        const int in128 = rem0 & 127;
        const int quad = in128 >> 5;
        const int l0 = in128 & 31;
        const float d_sc = __half2float(blk.d) * float(blk.scales[half128 * 8 + (l0 >> 4) + 2 * quad]);
        const uint8_t* ql_ptr = blk.ql + half128 * 64 + ((quad & 1) ? 32 : 0) + l0;
        const uint8_t* qh_ptr = blk.qh + half128 * 32 + l0;
        const int ql_shift = (quad >= 2) ? 4 : 0;
        const int qh_shift = 2 * quad;
        half* dst = dst_row + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = int(((ql_ptr[j] >> ql_shift) & 0x0Fu) | (((qh_ptr[j] >> qh_shift) & 3u) << 4)) - 32;
            dst[j] = __float2half(d_sc * float(q));
        }
    } else {
        half* dst = dst_row + half_id * 16;
        const int c0 = k0 + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst[j] = __float2half(dequant_elem(dtype, w_row, c0 + j));
        }
    }
}

// Computes `out[n_tok, rows] = x[n_tok, cols] @ W[rows, cols]^T` (`BM = 64, BN = 32, BK = 32`).
// Grid: (ceil(rows / 64), ceil(n_tok / 32), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) wmma_gemm_mixed_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;
    const int tok_base = int(blockIdx.y) * 32;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) half smem_x[32 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) float smem_c[4 * 16 * 16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        dequant_tile_64x32_to_smem_f16(smem_w, WMMA_SMEM_STRIDE, w_bytes, dtype, row_base, rows, k0, row_bytes, tid);

#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int t_local = idx >> 5;
            const int c_local = idx & 31;
            const int t = tok_base + t_local;
            const float val = (t < n_tok) ? x[size_t(t) * cols + k0 + c_local] : 0.0f;
            smem_x[t_local * WMMA_SMEM_STRIDE + c_local] = __float2half(val);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b0, frag_b1;
            wmma::load_matrix_sync(frag_a, smem_w + (warp_id * 16) * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(frag_b0, smem_x + 0 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(frag_b1, smem_x + 16 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::mma_sync(acc0, frag_a, frag_b0, acc0);
            wmma::mma_sync(acc1, frag_a, frag_b1, acc1);
        }
        __syncthreads();
    }

    float* warp_smem = smem_c + warp_id * 256;
    wmma::store_matrix_sync(warp_smem, acc0, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = row_base + warp_id * 16 + (idx >> 4);
        const int t = tok_base + (idx & 15);
        if (r < rows && t < n_tok) out[size_t(t) * rows + r] = warp_smem[idx];
    }
    __syncwarp();
    wmma::store_matrix_sync(warp_smem, acc1, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = row_base + warp_id * 16 + (idx >> 4);
        const int t = tok_base + 16 + (idx & 15);
        if (r < rows && t < n_tok) out[size_t(t) * rows + r] = warp_smem[idx];
    }
}

// Wide-N `64x64x32` Tensor Core GEMM for large prefill (`n_tok >= 64`): halves weight dequantization & DRAM traffic!
// Grid: (ceil(rows / 64), ceil(n_tok / 64), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) wmma_gemm_mixed_64x64_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;
    const int tok_base = int(blockIdx.y) * 64;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) half smem_x[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) float smem_c[4 * 16 * 16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1, acc2, acc3;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
    wmma::fill_fragment(acc2, 0.0f);
    wmma::fill_fragment(acc3, 0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        dequant_tile_64x32_to_smem_f16(smem_w, WMMA_SMEM_STRIDE, w_bytes, dtype, row_base, rows, k0, row_bytes, tid);

#pragma unroll
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int t_local = idx >> 5;
            const int c_local = idx & 31;
            const int t = tok_base + t_local;
            const float val = (t < n_tok) ? x[size_t(t) * cols + k0 + c_local] : 0.0f;
            smem_x[t_local * WMMA_SMEM_STRIDE + c_local] = __float2half(val);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1, b2, b3;
            wmma::load_matrix_sync(frag_a, smem_w + (warp_id * 16) * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(b0, smem_x + 0 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(b1, smem_x + 16 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(b2, smem_x + 32 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(b3, smem_x + 48 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::mma_sync(acc0, frag_a, b0, acc0);
            wmma::mma_sync(acc1, frag_a, b1, acc1);
            wmma::mma_sync(acc2, frag_a, b2, acc2);
            wmma::mma_sync(acc3, frag_a, b3, acc3);
        }
        __syncthreads();
    }

    float* warp_smem = smem_c + warp_id * 256;
    const wmma::fragment<wmma::accumulator, 16, 16, 16, float>* accs[4] = {&acc0, &acc1, &acc2, &acc3};
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        wmma::store_matrix_sync(warp_smem, *accs[sub], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = row_base + warp_id * 16 + (idx >> 4);
            const int t = tok_base + sub * 16 + (idx & 15);
            if (r < rows && t < n_tok) out[size_t(t) * rows + r] = warp_smem[idx];
        }
        __syncwarp();
    }
}

// ============================================================================
// 3b. ADR-041 Native Coalesced INT8 Tensor Core (`m16n8k32.s8`) / `dp4a` MMQ
// ============================================================================

// Compact `BM=64, BN=16, BK=128` MMQ GEMM for speculative verify (`5 <= n_tok <= 32`):
// Grid: (ceil(n_tok / 16), ceil(rows / 64), 1), Block: (32, 4, 1) -> ~13.75 KiB SMEM.
__global__ void __launch_bounds__(128, 3) mmq_q8_1_gemm_bn16_f32(
    const uint8_t* __restrict__ w_bytes,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y); // 0..3
    const int tid = warp_id * 32 + lane;  // 0..127
    const int tok_base = int(blockIdx.x) * 16;
    const int row_base = int(blockIdx.y) * 64;

    __shared__ __align__(16) union {
        struct {
            int32_t w[4][64][SMEM_MMQ_STRIDE4];
            int32_t x[4][16][SMEM_MMQ_STRIDE4];
        } q;
        float c_out[16][65];
    } smem;
    __shared__ float smem_dw[4][64];
    __shared__ float smem_mw[4][64];
    __shared__ float2 smem_dx[4][16];

    float acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }

    const int g = lane >> 2;
    const int t_in = lane & 3;
    const int r_m0 = warp_id * 16 + g;
    const int r_m1 = r_m0 + 8;
    const bool has_min = (dtype != DTYPE_Q8_0);

    for (int kb0 = 0; kb0 < n_blocks; kb0 += 4) {
        // 128 threads load 64x4 = 256 weight blocks (4 contiguous blocks per row per 4 consecutive lanes!)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r_local = idx >> 2;
            const int b_sub = idx & 3;
            float dw, mw;
            unpack_mmq_w_block(
                smem.q.w[b_sub][r_local],
                dw,
                mw,
                w_bytes,
                dtype,
                row_base + r_local,
                rows,
                kb0 + b_sub,
                n_blocks,
                row_bytes
            );
            smem_dw[b_sub][r_local] = dw;
            if (has_min) smem_mw[b_sub][r_local] = mw;
        }
        // 64 threads load 16x4 = 64 activation BlockQ8_1 blocks (2x int4 SMEM stores!)
        if (tid < 64) {
            const int t_local = tid >> 2;
            const int b_sub = tid & 3;
            const int tok = tok_base + t_local;
            const int kb = kb0 + b_sub;
            int4* xdst4 = reinterpret_cast<int4*>(smem.q.x[b_sub][t_local]);
            if (tok < n_tok && kb < n_blocks) {
                const BlockQ8_1& xb = xq[size_t(tok) * n_blocks + kb];
                const int32_t* xqs = reinterpret_cast<const int32_t*>(xb.qs);
                xdst4[0] = make_int4(xqs[0], xqs[1], xqs[2], xqs[3]);
                xdst4[1] = make_int4(xqs[4], xqs[5], xqs[6], xqs[7]);
                smem_dx[b_sub][t_local] = __half22float2(xb.ds);
            } else {
                xdst4[0] = make_int4(0, 0, 0, 0);
                xdst4[1] = make_int4(0, 0, 0, 0);
                smem_dx[b_sub][t_local] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b_sub = 0; b_sub < 4; ++b_sub) {
            const float dw0 = smem_dw[b_sub][r_m0];
            const float dw1 = smem_dw[b_sub][r_m1];
            const float mw0 = has_min ? smem_mw[b_sub][r_m0] : 0.0f;
            const float mw1 = has_min ? smem_mw[b_sub][r_m1] : 0.0f;
            const int32_t* w_base = &smem.q.w[b_sub][warp_id * 16][0];
#if __CUDA_ARCH__ >= 800
            const uint32_t a0 = uint32_t(w_base[g * SMEM_MMQ_STRIDE4 + t_in]);
            const uint32_t a1 = uint32_t(w_base[(g + 8) * SMEM_MMQ_STRIDE4 + t_in]);
            const uint32_t a2 = uint32_t(w_base[g * SMEM_MMQ_STRIDE4 + 4 + t_in]);
            const uint32_t a3 = uint32_t(w_base[(g + 8) * SMEM_MMQ_STRIDE4 + 4 + t_in]);
#endif
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int t0 = nt * 8 + 2 * t_in;
                const int t1 = t0 + 1;
                int d0, d1, d2, d3;
#if __CUDA_ARCH__ >= 800
                const int32_t* xb = &smem.q.x[b_sub][nt * 8][0];
                const uint32_t b0 = uint32_t(xb[g * SMEM_MMQ_STRIDE4 + t_in]);
                const uint32_t b1 = uint32_t(xb[g * SMEM_MMQ_STRIDE4 + 4 + t_in]);
                mma_m16n8k32_s8_regs(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
                mma_m16n8k32_s8(d0, d1, d2, d3, w_base, &smem.q.x[b_sub][nt * 8][0], lane);
#endif
                const float2 dx0 = smem_dx[b_sub][t0];
                const float2 dx1 = smem_dx[b_sub][t1];
                if (has_min) {
                    acc[nt][0] += float(d0) * (dw0 * dx0.x) + mw0 * dx0.y;
                    acc[nt][1] += float(d1) * (dw0 * dx1.x) + mw0 * dx1.y;
                    acc[nt][2] += float(d2) * (dw1 * dx0.x) + mw1 * dx0.y;
                    acc[nt][3] += float(d3) * (dw1 * dx1.x) + mw1 * dx1.y;
                } else {
                    acc[nt][0] += float(d0) * (dw0 * dx0.x);
                    acc[nt][1] += float(d1) * (dw0 * dx1.x);
                    acc[nt][2] += float(d2) * (dw1 * dx0.x);
                    acc[nt][3] += float(d3) * (dw1 * dx1.x);
                }
            }
        }
        __syncthreads();
    }

    // Coalesced epilogue store through reused SMEM union: `smem.c_out[t_local][r_local]`
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int t0 = nt * 8 + 2 * t_in;
        smem.c_out[t0 + 0][r_m0] = acc[nt][0];
        smem.c_out[t0 + 1][r_m0] = acc[nt][1];
        smem.c_out[t0 + 0][r_m1] = acc[nt][2];
        smem.c_out[t0 + 1][r_m1] = acc[nt][3];
    }
    __syncthreads();

    const int r_l = tid & 63;
    const int r_g = row_base + r_l;
    if (r_g < rows) {
#pragma unroll
        for (int t_l = tid >> 6; t_l < 16; t_l += 2) {
            const int t_g = tok_base + t_l;
            if (t_g < n_tok) {
                out[size_t(t_g) * rows + r_g] = smem.c_out[t_l][r_l];
            }
        }
    }
}

// `ADR-047` (`B-P0-1`): High-occupancy `BM=32, BN=16` intra-CTA 4-warp Split-K INT8 Tensor Core GEMM!
// Each warp owns its own K-slice (`kb = warp_id, warp_id+4, ...`) with `__syncwarp()` only (`0` CTA barriers
// in K-loop!), followed by deterministic fixed-order `((w0+w1)+w2)+w3` epilogue (`0` atomicAdd, `0` spills).
// Grid: (ceil(n_tok / 16), ceil(rows / 32), 1), Block: (32, 4, 1) -> ~10.75 KiB SMEM.
__global__ void __launch_bounds__(128, 4) mmq_q8_1_gemm_bm32_bn16_k4_f32(
    const uint8_t* __restrict__ w_bytes,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int tok_base = int(blockIdx.x) * 16;
    const int row_base = int(blockIdx.y) * 32;

    __shared__ __align__(16) union {
        struct {
            int32_t w[4][32][SMEM_MMQ_STRIDE4];
            int32_t x[4][16][SMEM_MMQ_STRIDE4];
        } q;
        float c_part[4][16][33];
    } smem;
    __shared__ float smem_dw[4][32];
    __shared__ float smem_mw[4][32];
    __shared__ float2 smem_dx[4][16];

    float acc[2][2][4];
#pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mr][nt][i] = 0.0f;
        }
    }

    if (dtype == DTYPE_Q4_0) {
        mmq_bm32_bn16_k4_typed_loop<DTYPE_Q4_0>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok, row_base, tok_base, warp_id, lane
        );
    } else if (dtype == DTYPE_Q4_1) {
        mmq_bm32_bn16_k4_typed_loop<DTYPE_Q4_1>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok, row_base, tok_base, warp_id, lane
        );
    } else if (dtype == DTYPE_Q8_0) {
        mmq_bm32_bn16_k4_typed_loop<DTYPE_Q8_0>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok, row_base, tok_base, warp_id, lane
        );
    } else if (dtype == DTYPE_Q4_K) {
        mmq_bm32_bn16_k4_typed_loop<DTYPE_Q4_K>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok, row_base, tok_base, warp_id, lane
        );
    } else {
        mmq_bm32_bn16_k4_typed_loop<DTYPE_Q5_K>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok, row_base, tok_base, warp_id, lane
        );
    }

    __syncthreads();
    const int g = lane >> 2;
    const int t_in = lane & 3;
#pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
        const int r_m0 = mr * 16 + g;
        const int r_m1 = r_m0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int t0 = nt * 8 + 2 * t_in;
            smem.c_part[warp_id][t0 + 0][r_m0] = acc[mr][nt][0];
            smem.c_part[warp_id][t0 + 1][r_m0] = acc[mr][nt][1];
            smem.c_part[warp_id][t0 + 0][r_m1] = acc[mr][nt][2];
            smem.c_part[warp_id][t0 + 1][r_m1] = acc[mr][nt][3];
        }
    }
    __syncthreads();

    const int r_l = tid & 31;
    const int r_g = row_base + r_l;
    if (r_g < rows) {
#pragma unroll
        for (int t_l = tid >> 5; t_l < 16; t_l += 4) {
            const int t_g = tok_base + t_l;
            if (t_g < n_tok) {
                const float s = ((smem.c_part[0][t_l][r_l] + smem.c_part[1][t_l][r_l])
                               + smem.c_part[2][t_l][r_l])
                               + smem.c_part[3][t_l][r_l];
                out[size_t(t_g) * rows + r_g] = s;
            }
        }
    }
}

// Wide `BM=128, BN=64, BK=64` compile-time `DTYPE`-specialized + hoisted-fragment MMQ GEMM (ADR-042):
// Grid: (ceil(n_tok / 64), ceil(rows / 128), 1), Block: (32, 8, 1) -> ~21.5 KiB SMEM (`0` extra SMEM!).
__global__ void __launch_bounds__(256, 2) mmq_q8_1_gemm_bn64_f32(
    const uint8_t* __restrict__ w_bytes,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y); // 0..7
    const int tid = warp_id * 32 + lane;  // 0..255
    const int tok_base = int(blockIdx.x) * 64;
    const int row_base = int(blockIdx.y) * 128;

    __shared__ __align__(16) union {
        struct {
            int32_t w[2][128][SMEM_MMQ_STRIDE4];
            int32_t x[2][64][SMEM_MMQ_STRIDE4];
        } q;
        float c_out[32][129];
    } smem;
    __shared__ float smem_dw[2][128];
    __shared__ float smem_mw[2][128];
    __shared__ float2 smem_dx[2][64];

    float acc[2][4][4]; // [mr=0..1 (32 rows)][nt=0..3 (32 toks)][4]
#pragma unroll
    for (int mr = 0; mr < 2; ++mr) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mr][nt][i] = 0.0f;
        }
    }

    const int warp_m = warp_id >> 1; // 0..3 -> 32 rows (2 x 16)
    const int warp_n = warp_id & 1;  // 0..1 -> 32 tokens (4 x 8)
    const int g = lane >> 2;
    const int t_in = lane & 3;

    if (dtype == DTYPE_Q4_0) {
        mmq_bn64_typed_loop<DTYPE_Q4_0>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok,
            row_base, tok_base, warp_m, warp_n, lane, tid
        );
    } else if (dtype == DTYPE_Q4_1) {
        mmq_bn64_typed_loop<DTYPE_Q4_1>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok,
            row_base, tok_base, warp_m, warp_n, lane, tid
        );
    } else if (dtype == DTYPE_Q8_0) {
        mmq_bn64_typed_loop<DTYPE_Q8_0>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok,
            row_base, tok_base, warp_m, warp_n, lane, tid
        );
    } else if (dtype == DTYPE_Q4_K) {
        mmq_bn64_typed_loop<DTYPE_Q4_K>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok,
            row_base, tok_base, warp_m, warp_n, lane, tid
        );
    } else {
        mmq_bn64_typed_loop<DTYPE_Q5_K>(
            acc, smem.q.w, smem.q.x, smem_dw, smem_mw, smem_dx,
            w_bytes, xq, rows, n_blocks, row_bytes, n_tok,
            row_base, tok_base, warp_m, warp_n, lane, tid
        );
    }

    // Two-pass coalesced epilogue store (`32 tokens x 128 rows` per pass through `smem.c_out[32][129]`)
    const int r_l = tid & 127;
    const int r_g = row_base + r_l;
#pragma unroll
    for (int wn_pass = 0; wn_pass < 2; ++wn_pass) {
        if (warp_n == wn_pass) {
#pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                const int r_m0 = warp_m * 32 + mr * 16 + g;
                const int r_m1 = r_m0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + 2 * t_in;
                    smem.c_out[t0 + 0][r_m0] = acc[mr][nt][0];
                    smem.c_out[t0 + 1][r_m0] = acc[mr][nt][1];
                    smem.c_out[t0 + 0][r_m1] = acc[mr][nt][2];
                    smem.c_out[t0 + 1][r_m1] = acc[mr][nt][3];
                }
            }
        }
        __syncthreads();
        if (r_g < rows) {
#pragma unroll
            for (int t_l = tid >> 7; t_l < 32; t_l += 2) {
                const int t_g = tok_base + wn_pass * 32 + t_l;
                if (t_g < n_tok) {
                    out[size_t(t_g) * rows + r_g] = smem.c_out[t_l][r_l];
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Token Embedding, Norms, Activations & Elementwise Ops
// ============================================================================

__device__ __forceinline__ float accurate_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax < 0.0625f) {
        const float x2 = x * x;
        return x * fmaf(x2, fmaf(x2, 2.0f / 15.0f, -1.0f / 3.0f), 1.0f);
    }
    if (ax > 10.0f) {
        return (x >= 0.0f) ? 1.0f : -1.0f;
    }
    const float e = expf(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

__device__ __forceinline__ float block256_reduce_sum(float v, int tid, float warp_sums[8]) {
    v = warp_reduce_sum(v);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        const float s = (tid < 8) ? warp_sums[tid] : 0.0f;
        const float tot = warp_reduce_sum(s);
        if (tid == 0) warp_sums[0] = tot;
    }
    __syncthreads();
    const float res = warp_sums[0];
    __syncthreads();
    return res;
}

// Grid: (ceil(n_embd / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void embed_tokens_f32(
    const uint8_t* __restrict__ emb_bytes,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int dtype,
    int n_embd,
    size_t row_bytes,
    float emb_scale
) {
    const int col = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int tok_idx = int(blockIdx.y);
    if (col >= n_embd) return;
    const uint32_t tid = token_ids[tok_idx];
    const uint8_t* row = emb_bytes + size_t(tid) * row_bytes;
    out[size_t(tok_idx) * n_embd + col] = dequant_elem(dtype, row, col) * emb_scale;
}

// RMSNorm per row: Grid (n_tok, 1, 1), Block (256, 1, 1)
__global__ void rms_norm_rows_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* x_row = x + size_t(row) * dim;
    float* out_row = out + size_t(row) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += int(blockDim.x)) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid < 32) {
        const float s = (tid < (int(blockDim.x) >> 5)) ? warp_sums[tid] : 0.0f;
        const float total = warp_reduce_sum(s);
        if (tid == 0) warp_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float scale = warp_sums[0];
    for (int i = tid; i < dim; i += int(blockDim.x)) {
        out_row[i] = x_row[i] * scale * w[i];
    }
}

// Per-head (or full-vector) QK RMSNorm in-place: Grid (n_heads, n_tok, 1), Block (32, 1, 1)
__global__ void qk_rms_norm_inplace_f32(
    float* __restrict__ qk,
    const float* __restrict__ w,
    int n_heads,
    int norm_dim,
    float eps
) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int row_stride = n_heads * norm_dim;
    float* vec = qk + size_t(t) * row_stride + size_t(h) * norm_dim;

    float sq = 0.0f;
    for (int i = lane; i < norm_dim; i += 32) {
        const float v = vec[i];
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(sq / float(norm_dim) + eps);
    for (int i = lane; i < norm_dim; i += 32) {
        vec[i] *= scale * w[i];
    }
}

__global__ void add_bias_rows_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int dim,
    int n_tok
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_tok) * dim;
    if (idx >= total) return;
    x[idx] += bias[idx % dim];
}

__global__ void add_scaled_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float scale,
    size_t n
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += scale * src[idx];
}

__global__ void scale_inplace_f32(float* __restrict__ dst, float scale, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] *= scale;
}

// Strided 2D row copy (`dst[t * dst_stride + i] = src[t * src_stride + i]` for `i in 0..cols`, `t in 0..n_tok`):
// Grid: (ceil(cols / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void copy_2d_rows_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int cols,
    size_t dst_stride,
    size_t src_stride
) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (i < cols) dst[size_t(t) * dst_stride + i] = src[size_t(t) * src_stride + i];
}

// SwiGLU: `gate[i] = silu(gate[i]) * up[i]`
__global__ void swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    size_t n
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = gate[idx];
    gate[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

// Split fused `[gate, up]` row-wise `[n_tok, 2 * n_ff]` -> `out[n_tok, n_ff] = silu(gate) * up`
__global__ void swiglu_fused_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_ff,
    int n_tok
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_tok) * n_ff;
    if (idx >= total) return;
    const int t = int(idx / n_ff);
    const int c = int(idx % n_ff);
    const float* row = gate_up + size_t(t) * (2 * n_ff);
    const float g = row[c];
    out[idx] = (g / (1.0f + expf(-g))) * row[n_ff + c];
}

// Sigmoid gate multiply: `dst[i] *= sigmoid(gate[i])`
__global__ void sigmoid_gate_mul_f32(
    float* __restrict__ dst,
    const float* __restrict__ gate,
    size_t n
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = gate[idx];
    dst[idx] *= 1.0f / (1.0f + expf(-g));
}

// `ADR-035`: Fused `dst * sigmoid(gate)` + `Q8_1` activation quantization (`0-ULP` bit-exact
// with `sigmoid_gate_mul_f32` + `quantize_q8_1_f32`, eliminating `qkv_buf` global roundtrip before `wo`!).
// Grid: (ceil((cols / 32) / 4), n_tok, 1), Block: (32, 4, 1)
__global__ void sigmoid_gate_mul_quantize_q8_1_f32(
    const float* __restrict__ src,
    const float* __restrict__ gate,
    BlockQ8_1* __restrict__ out,
    int cols,
    int n_tok
) {
    const int n_blocks = cols >> 5;
    const int blk_idx = int(blockIdx.x) * int(blockDim.y) + int(threadIdx.y);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (blk_idx >= n_blocks || tok >= n_tok) return;

    const size_t idx = size_t(tok) * cols + blk_idx * 32 + lane;
    const float g = gate[idx];
    const float val = src[idx] * (1.0f / (1.0f + expf(-g)));
    const float amax = warp_reduce_max(fabsf(val));
    const float sum_x = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const int8_t qs = int8_t(max(-127, min(127, q)));

    BlockQ8_1& dst = out[size_t(tok) * n_blocks + blk_idx];
    dst.qs[lane] = qs;
    if (lane == 0) {
        dst.ds = __floats2half2_rn(
            fminf(d, 65504.0f),
            fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
        );
    }
}

// MTP / DFly2 dual RMSNorm + concat: `out[t, 0..dim] = rms_norm(a[t], wa, eps)`, `out[t, dim..2*dim] = rms_norm(b[t], wb, eps)`
// Grid: (2, n_rows, 1), Block: (256, 1, 1)
__global__ void mtp_rms_norm_cat2_f32(
    const float* __restrict__ a,
    const float* __restrict__ wa,
    const float* __restrict__ b,
    const float* __restrict__ wb,
    float* __restrict__ out,
    int dim,
    float eps
) {
    const int part = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];

    const float* src = (part == 0) ? (a + size_t(row) * dim) : (b + size_t(row) * dim);
    const float* w = (part == 0) ? wa : wb;
    float* dst = out + size_t(row) * (2 * dim) + size_t(part) * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(dim) + eps);
    for (int i = tid; i < dim; i += 256) {
        dst[i] = src[i] * inv * w[i];
    }
}

// Elementwise fused multiply-add: `dst[i] += a[i] * b[i]`
__global__ void elemwise_mul_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    size_t n
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = fmaf(a[idx], b[idx], dst[idx]);
}

// Single-scalar bias + sigmoid store into `probs_out[slot]` (for DFly2 confidence head):
// Grid: (1, 1, 1), Block: (1, 1, 1)
__global__ void dfly_bias_sigmoid_slot_f32(
    const float* __restrict__ logit,
    const float* __restrict__ bias,
    float* __restrict__ probs_out,
    int slot
) {
    probs_out[slot] = 1.0f / (1.0f + expf(-(logit[0] + bias[0])));
}

// Per-row scalar sigmoid gate multiply (`dst[t * cols + c] *= sigmoid(gate[t])`) — stream-ordered, CUDA-Graph safe!
// Grid: (ceil(cols / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void scale_rows_by_sigmoid_scalar_f32(
    float* __restrict__ dst,
    const float* __restrict__ gate,
    int cols,
    int n_tok
) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (c >= cols || t >= n_tok) return;
    const float g = gate[t];
    const float sig = 1.0f / (1.0f + expf(-g));
    dst[size_t(t) * cols + c] *= sig;
}

// Split Qwen3.5 interleaved `[n_head * 2 * head_dim]` (`[q_h, gate_h]` per head!) into `q` and `gate`!
__global__ void split_qwen35_q_gate_f32(
    const float* __restrict__ qg,
    float* __restrict__ q,
    float* __restrict__ gate,
    int n_head,
    int head_dim,
    int n_tok
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int q_dim = n_head * head_dim;
    const size_t total = size_t(n_tok) * q_dim;
    if (idx >= total) return;
    const int t = int(idx / q_dim);
    const int rem = int(idx % q_dim);
    const int h = rem / head_dim;
    const int d = rem % head_dim;
    const float* src = qg + size_t(t) * (2 * q_dim) + size_t(h) * (2 * head_dim);
    q[idx] = src[d];
    gate[idx] = src[head_dim + d];
}

// ============================================================================
// 5. RoPE (NeoX & Norm) + F16 / Q8_0 KV Cache Write
// ============================================================================

// Applies RoPE to Q and K for `[n_tok]` tokens starting at `start_pos`.
// `rope_type`: 0 = Norm (adjacent pairs `2*i, 2*i+1`), 2 = NeoX (split half `i, i + rope_dim/2`), -1 = NoPE!
// Grid: (ceil(max(q_dim, kv_dim) / 128), n_tok, 1), Block: (128, 1, 1)
__global__ void apply_rope_qk_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ inv_freqs,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    int rope_type,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    if (rope_type < 0 || rope_dim <= 0) return;
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int tok = int(blockIdx.y);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int half_rope = rope_dim >> 1;
    const int q_pairs = n_head * half_rope;
    const int k_pairs = n_head_kv * half_rope;

    if (idx < q_pairs) {
        const int h = idx / half_rope;
        const int pair = idx % half_rope;
        const float angle = float(pos) * inv_freqs[pair];
        float s, c;
        sincosf(angle, &s, &c);
        float* qh = q + (size_t(tok) * n_head + h) * head_dim;
        if (rope_type == 2) {
            const float x0 = qh[pair];
            const float x1 = qh[pair + half_rope];
            qh[pair] = x0 * c - x1 * s;
            qh[pair + half_rope] = x0 * s + x1 * c;
        } else {
            const float x0 = qh[2 * pair];
            const float x1 = qh[2 * pair + 1];
            qh[2 * pair] = x0 * c - x1 * s;
            qh[2 * pair + 1] = x0 * s + x1 * c;
        }
    }

    if (idx < k_pairs) {
        const int h = idx / half_rope;
        const int pair = idx % half_rope;
        const float angle = float(pos) * inv_freqs[pair];
        float s, c;
        sincosf(angle, &s, &c);
        float* kh = k + (size_t(tok) * n_head_kv + h) * head_dim;
        if (rope_type == 2) {
            const float x0 = kh[pair];
            const float x1 = kh[pair + half_rope];
            kh[pair] = x0 * c - x1 * s;
            kh[pair + half_rope] = x0 * s + x1 * c;
        } else {
            const float x0 = kh[2 * pair];
            const float x1 = kh[2 * pair + 1];
            kh[2 * pair] = x0 * c - x1 * s;
            kh[2 * pair + 1] = x0 * s + x1 * c;
        }
    }
}

// Writes K and V `[n_tok, kv_dim]` into `F16` KV cache at `start_pos .. start_pos + n_tok`
__global__ void write_kv_cache_f16(
    const float* __restrict__ k,
    const float* __restrict__ v,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int kv_dim,
    int start_pos,
    int n_tok,
    const int* __restrict__ pos_dev
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_tok) * kv_dim;
    if (idx >= total) return;
    const int tok = int(idx / kv_dim);
    const int col = int(idx % kv_dim);
    const int base_pos = pos_dev ? (*pos_dev) : start_pos;
    const size_t dst = size_t(base_pos + tok) * kv_dim + col;
    k_cache[dst] = __float2half(k[idx]);
    v_cache[dst] = __float2half(v[idx]);
}

// Writes K and V `[n_tok, kv_dim]` into `Q8_0` KV cache (`BlockQ8_0`)!
// Grid: (kv_dim / 32, n_tok, 1), Block: (32, 1, 1)
__global__ void write_kv_cache_q8_0(
    const float* __restrict__ k,
    const float* __restrict__ v,
    BlockQ8_0* __restrict__ k_cache,
    BlockQ8_0* __restrict__ v_cache,
    int kv_dim,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int blk = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_blk = kv_dim >> 5;

    const float kv_k = k[size_t(tok) * kv_dim + blk * 32 + lane];
    const float kv_v = v[size_t(tok) * kv_dim + blk * 32 + lane];

    const float amax_k = warp_reduce_max(fabsf(kv_k));
    const float dk = amax_k / 127.0f;
    const float idk = (dk != 0.0f) ? (1.0f / dk) : 0.0f;
    const int8_t qk = int8_t(max(-127, min(127, int(roundf(kv_k * idk)))));

    const float amax_v = warp_reduce_max(fabsf(kv_v));
    const float dv = amax_v / 127.0f;
    const float idv = (dv != 0.0f) ? (1.0f / dv) : 0.0f;
    const int8_t qv = int8_t(max(-127, min(127, int(roundf(kv_v * idv)))));

    const int base_pos = pos_dev ? (*pos_dev) : start_pos;
    const size_t dst_idx = size_t(base_pos + tok) * n_blk + blk;
    k_cache[dst_idx].qs[lane] = qk;
    v_cache[dst_idx].qs[lane] = qv;
    if (lane == 0) {
        k_cache[dst_idx].d = __float2half(dk);
        v_cache[dst_idx].d = __float2half(dv);
    }
}

// ============================================================================
// 6. Online-Softmax FlashDecoding & Causal Batched GQA Attention (`F16` & `Q8_0` KV)
// ============================================================================
// Grid: (n_head, n_tok, 1), Block: (32, 8, 1) = 8 warps cooperating across KV positions! (ADR-042)
// Fastpath (`head_dim % 8 == 0 && head_dim <= 256 && 16B-aligned K/V`): 128-bit `uint4` (`__ldg`)
// vectorized loads (`512B/warp` per K/V step) + 4x `__half22float2` + all-256-thread coalesced epilogue!
__global__ void __launch_bounds__(256, 2) flash_attn_gqa_f16_kv(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int start_pos,
    int swa_window,
    float attn_scale,
    float softcap,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int warp_id = int(threadIdx.y); // 0..7
    const int lane = int(threadIdx.x);    // 0..31
    const int tid = warp_id * 32 + lane;  // 0..255

    const int kv_h = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * head_dim;
    const int cur_pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int t_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;

    const float* q_vec = q + (size_t(tok) * n_head + h) * head_dim;
    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        q_reg[e] = 0.0f;
        o_reg[e] = 0.0f;
    }

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;

    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_w[8];
    __shared__ float smem_inv_l;
    __shared__ float smem_o[8 * 256];

    const bool vec_fast = ((head_dim & 7) == 0)
        && (head_dim <= 256)
        && ((kv_dim & 7) == 0)
        && (((uintptr_t(k_cache) | uintptr_t(v_cache)) & 15u) == 0u);

    if (vec_fast) {
        const int active_lanes = head_dim >> 3; // 8, 16, 24, or 32
        if (lane < active_lanes) {
            const int d0 = lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_reg[j] = __ldg(&q_vec[d0 + j]);
            }
        }
        const size_t kv_stride_u4 = size_t(kv_dim) >> 3;
        const size_t kvh_off_u4 = size_t(kv_h) * size_t(active_lanes);
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache) + kvh_off_u4;
        const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache) + kvh_off_u4;

        for (int p = t_start + warp_id; p <= cur_pos; p += 8) {
            float dot = 0.0f;
            if (lane < active_lanes) {
                const uint4 kv = __ldg(&k_u4[size_t(p) * kv_stride_u4 + lane]);
                const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
                const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
                const float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
                const float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
                dot = fmaf(q_reg[0], k0.x,
                      fmaf(q_reg[1], k0.y,
                      fmaf(q_reg[2], k1.x,
                      fmaf(q_reg[3], k1.y,
                      fmaf(q_reg[4], k2.x,
                      fmaf(q_reg[5], k2.y,
                      fmaf(q_reg[6], k3.x, q_reg[7] * k3.y)))))));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) {
                dot = softcap * tanhf(dot / softcap);
            }

            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            if (lane < active_lanes) {
                const uint4 vv = __ldg(&v_u4[size_t(p) * kv_stride_u4 + lane]);
                const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
                const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
                const float2 v2 = __half22float2(*reinterpret_cast<const half2*>(&vv.z));
                const float2 v3 = __half22float2(*reinterpret_cast<const half2*>(&vv.w));
                o_reg[0] = fmaf(o_reg[0], alpha, weight * v0.x);
                o_reg[1] = fmaf(o_reg[1], alpha, weight * v0.y);
                o_reg[2] = fmaf(o_reg[2], alpha, weight * v1.x);
                o_reg[3] = fmaf(o_reg[3], alpha, weight * v1.y);
                o_reg[4] = fmaf(o_reg[4], alpha, weight * v2.x);
                o_reg[5] = fmaf(o_reg[5], alpha, weight * v2.y);
                o_reg[6] = fmaf(o_reg[6], alpha, weight * v3.x);
                o_reg[7] = fmaf(o_reg[7], alpha, weight * v3.y);
            }
        }

        if (lane < active_lanes) {
            const int d0 = lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem_o[warp_id * 256 + d0 + j] = o_reg[j];
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = e * 32 + lane;
            if (d < head_dim) q_reg[e] = q_vec[d];
        }

        for (int p = t_start + warp_id; p <= cur_pos; p += 8) {
            const half* kp = k_cache + size_t(p) * kv_dim + size_t(kv_h) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = e * 32 + lane;
                if (d < head_dim) {
                    dot = fmaf(q_reg[e], __half2float(kp[d]), dot);
                }
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) {
                dot = softcap * tanhf(dot / softcap);
            }

            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const half* vp = v_cache + size_t(p) * kv_dim + size_t(kv_h) * head_dim;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = e * 32 + lane;
                if (d < head_dim) {
                    o_reg[e] = fmaf(o_reg[e], alpha, weight * __half2float(vp[d]));
                }
            }
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = e * 32 + lane;
            if (d < head_dim) {
                smem_o[warp_id * 256 + d] = o_reg[e];
            }
        }
    }

    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_max = smem_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m_max = fmaxf(m_max, smem_m[w]);
        if (lane < 8) {
            smem_w[lane] = (smem_l[lane] > 0.0f) ? expf(smem_m[lane] - m_max) : 0.0f;
        }
        __syncwarp();
        if (lane == 0) {
            float l_sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) l_sum += smem_l[w] * smem_w[w];
            smem_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            acc = fmaf(smem_o[w * 256 + tid], smem_w[w], acc);
        }
        out[(size_t(tok) * n_head + h) * head_dim + tid] = acc * smem_inv_l;
    }
}

__global__ void __launch_bounds__(128) flash_attn_gqa_q8_0_kv(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_cache,
    const BlockQ8_0* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int start_pos,
    int swa_window,
    float attn_scale,
    float softcap,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);

    const int kv_h = h / (n_head / n_head_kv);
    const int kv_blks_per_tok = (n_head_kv * head_dim) >> 5;
    const int head_blks = head_dim >> 5;
    const int cur_pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int t_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;

    const float* q_vec = q + (size_t(tok) * n_head + h) * head_dim;
    float q_reg[8] = {0.0f};
    float o_reg[8] = {0.0f};
    for (int b = 0; b < head_blks; ++b) {
        q_reg[b] = q_vec[b * 32 + lane];
    }

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;

    for (int p = t_start + warp_id; p <= cur_pos; p += 4) {
        const BlockQ8_0* kp = k_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * head_blks;
        float dot = 0.0f;
        for (int b = 0; b < head_blks; ++b) {
            dot += q_reg[b] * (__half2float(kp[b].d) * float(kp[b].qs[lane]));
        }
        dot = warp_reduce_sum(dot) * attn_scale;
        if (softcap > 0.0f) {
            dot = softcap * tanhf(dot / softcap);
        }

        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float weight = expf(dot - m_new);
        l_i = l_i * alpha + weight;
        m_i = m_new;

        const BlockQ8_0* vp = v_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * head_blks;
        for (int b = 0; b < head_blks; ++b) {
            o_reg[b] = o_reg[b] * alpha + weight * (__half2float(vp[b].d) * float(vp[b].qs[lane]));
        }
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4 * 256];

    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
    for (int b = 0; b < head_blks; ++b) {
        smem_o[warp_id * 256 + b * 32 + lane] = o_reg[b];
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_max = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float l_sum = 0.0f;
        float w_scale[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_scale[w] = (smem_l[w] > 0.0f) ? expf(smem_m[w] - m_max) : 0.0f;
            l_sum += smem_l[w] * w_scale[w];
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* out_vec = out + (size_t(tok) * n_head + h) * head_dim;
        for (int b = 0; b < head_blks; ++b) {
            const int d = b * 32 + lane;
            const float acc = smem_o[0 * 256 + d] * w_scale[0]
                            + smem_o[1 * 256 + d] * w_scale[1]
                            + smem_o[2 * 256 + d] * w_scale[2]
                            + smem_o[3 * 256 + d] * w_scale[3];
            out_vec[d] = acc * inv_l;
        }
    }
}

// ============================================================================
// 7. Qwen3.5 Gated DeltaNet (`GDN_CONTRACT` Compliant!)
// ============================================================================
// Strictly enforces all 5 `GDN_CONTRACT` invariants:
//   1. SiLU applied on `conv1d` output BEFORE splitting into q, k, v;
//   2. `q` L2-normalized and scaled by `1 / sqrt(S)`;
//   3. `k` L2-normalized; `v` NOT L2-normalized;
//   4. Key head index is `vh % h_k` (opposite of FLA!);
//   5. Output gate uses `rms_norm(out) * silu(z)`.

// Single-step causal Conv1d + SiLU + split into `(q_raw, k_raw, v)`:
// Grid: (ceil(conv_dim / 256), 1, 1), Block: (256, 1, 1)
__global__ void gdn_conv1d_silu_split_step_f32(
    const float* __restrict__ qkv_in,
    float* __restrict__ conv_hist,    // [hist_len, conv_dim], where hist_len = d_conv - 1
    const float* __restrict__ conv_w, // [conv_dim, d_conv]
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int conv_dim,
    int d_conv,
    int k_dim
) {
    const int ch = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (ch >= conv_dim) return;
    const int hist_len = d_conv - 1;
    const float x_cur = qkv_in[ch];
    const float* w_ch = conv_w + size_t(ch) * d_conv;

    float sum = 0.0f;
    for (int k = 0; k < hist_len; ++k) {
        sum += conv_hist[size_t(k) * conv_dim + ch] * w_ch[k];
    }
    sum += x_cur * w_ch[hist_len];

    // Shift history left and append `x_cur`
    for (int k = 0; k < hist_len - 1; ++k) {
        conv_hist[size_t(k) * conv_dim + ch] = conv_hist[size_t(k + 1) * conv_dim + ch];
    }
    if (hist_len > 0) {
        conv_hist[size_t(hist_len - 1) * conv_dim + ch] = x_cur;
    }

    // SiLU BEFORE splitting into q / k / v (`GDN_CONTRACT` #1)
    const float act = sum / (1.0f + expf(-sum));
    if (ch < k_dim) {
        q_out[ch] = act;
    } else if (ch < 2 * k_dim) {
        k_out[ch - k_dim] = act;
    } else {
        v_out[ch - 2 * k_dim] = act;
    }
}

// L2 normalize Q (`* 1/sqrt(S)`) and K per head (`S = state_size`, e.g. 128):
// Grid: (h_k, 1, 1), Block: (32, 1, 1)
__global__ void gdn_l2_norm_qk_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    int s_dim,
    float eps
) {
    const int hk = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    float* qh = q + size_t(hk) * s_dim;
    float* kh = k + size_t(hk) * s_dim;

    float sq_q = 0.0f, sq_k = 0.0f;
    for (int i = lane; i < s_dim; i += 32) {
        sq_q += qh[i] * qh[i];
        sq_k += kh[i] * kh[i];
    }
    sq_q = warp_reduce_sum(sq_q);
    sq_k = warp_reduce_sum(sq_k);
    const float inv_q = rsqrtf(sq_q + eps) * rsqrtf(float(s_dim));
    const float inv_k = rsqrtf(sq_k + eps);
    for (int i = lane; i < s_dim; i += 32) {
        qh[i] *= inv_q;
        kh[i] *= inv_k;
    }
}

// Computes GDN `g[hv] = -exp(ssm_a[hv]) * softplus(alpha[hv] + dt_bias[hv])` and `beta[hv] = sigmoid(beta_raw[hv])`
__global__ void gdn_gates_f32(
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int h_v
) {
    const int hv = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (hv >= h_v) return;
    const float x = alpha[hv] + dt_bias[hv];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    // Note: in GGUF `ssm_a` is already stored as `-exp(A_log)` (negative)! Check `qwen35.rs`:
    // Wait: let's match `qwen35.rs` (`ssm_a[hv] * softplus(...)`)!
    g_out[hv] = ssm_a[hv] * sp;
    beta_out[hv] = 1.0f / (1.0f + expf(-beta_raw[hv]));
}

// `ADR-033`: Fused dual `F32` GEMV (`w_alpha` `[cols, h_v]` + `w_beta` `[cols, h_v]`) + `gdn_gates_f32`
// for single-step decode (`n_tok == 1`), reading `x[cols]` once into registers (`0-ULP` bit-exact
// with `mmvq_float_f32` + `gdn_gates_f32`!).
// Grid: (h_v, 1, 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) gdn_dual_ab_gates_step_f32(
    const float* __restrict__ w_alpha,
    const float* __restrict__ w_beta,
    const float* __restrict__ x,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int h_v,
    int cols
) {
    const int hv = int(blockIdx.x);
    if (hv >= h_v) return;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;

    const float4* wa4 = reinterpret_cast<const float4*>(w_alpha + size_t(hv) * cols);
    const float4* wb4 = reinterpret_cast<const float4*>(w_beta + size_t(hv) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n4 = cols >> 2;

    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        const float4 xv = x4[i];
        const float4 av = wa4[i];
        const float4 bv = wb4[i];
        acc_a = fmaf(av.x, xv.x, acc_a);
        acc_a = fmaf(av.y, xv.y, acc_a);
        acc_a = fmaf(av.z, xv.z, acc_a);
        acc_a = fmaf(av.w, xv.w, acc_a);
        acc_b = fmaf(bv.x, xv.x, acc_b);
        acc_b = fmaf(bv.y, xv.y, acc_b);
        acc_b = fmaf(bv.z, xv.z, acc_b);
        acc_b = fmaf(bv.w, xv.w, acc_b);
    }

    __shared__ float partial_a[3][32];
    __shared__ float partial_b[3][32];
    if (warp_id > 0) {
        partial_a[warp_id - 1][lane] = acc_a;
        partial_b[warp_id - 1][lane] = acc_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        acc_a += partial_a[0][lane] + partial_a[1][lane] + partial_a[2][lane];
        acc_b += partial_b[0][lane] + partial_b[1][lane] + partial_b[2][lane];
        acc_a = warp_reduce_sum(acc_a);
        acc_b = warp_reduce_sum(acc_b);
        if (lane == 0) {
            const float xa = acc_a + dt_bias[hv];
            const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
            g_out[hv] = ssm_a[hv] * sp;
            beta_out[hv] = 1.0f / (1.0f + expf(-acc_b));
        }
    }
}

// `ADR-044`: Fused dual `Q8_0 x Q8_1` GEMV (`w_alpha` `[h_v, cols]` + `w_beta` `[h_v, cols]`) +
// `gdn_gates_f32` for single-step decode (`n_tok == 1`), reading `xq[kbx]` once into registers
// (`0-ULP` bit-exact with `mmvq_q8_0_q8_1` `coop_4w` + `gdn_gates_f32`!).
// Grid: (h_v, 1, 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) gdn_dual_ba_q8_0_gates_step_f32(
    const BlockQ8_0* __restrict__ w_alpha,
    const BlockQ8_0* __restrict__ w_beta,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int h_v,
    int cols
) {
    const int hv = int(blockIdx.x);
    if (hv >= h_v) return;
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int iqs = 2 * (tid & 3);

    const BlockQ8_0* wa_row = w_alpha + size_t(hv) * n_blocks;
    const BlockQ8_0* wb_row = w_beta + size_t(hv) * n_blocks;

    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (int kbx = tid >> 2; kbx < n_blocks; kbx += 32) {
        const BlockQ8_1& xb = xq[kbx];
        const float xd = __low2float(__ldg(&xb.ds));
        const int* xqs = reinterpret_cast<const int*>(xb.qs);
        const int x0 = __ldg(&xqs[iqs]);
        const int x1 = __ldg(&xqs[iqs + 1]);

        const BlockQ8_0& wab = wa_row[kbx];
        int sa = dp4a_i8(load_i32_2b(wab.qs + 4 * iqs), x0, 0);
        sa = dp4a_i8(load_i32_2b(wab.qs + 4 * (iqs + 1)), x1, sa);
        acc_a += __half2float(__ldg(&wab.d)) * xd * float(sa);

        const BlockQ8_0& wbb = wb_row[kbx];
        int sb = dp4a_i8(load_i32_2b(wbb.qs + 4 * iqs), x0, 0);
        sb = dp4a_i8(load_i32_2b(wbb.qs + 4 * (iqs + 1)), x1, sb);
        acc_b += __half2float(__ldg(&wbb.d)) * xd * float(sb);
    }

    __shared__ float partial_a[3][32];
    __shared__ float partial_b[3][32];
    if (warp_id > 0) {
        partial_a[warp_id - 1][lane] = acc_a;
        partial_b[warp_id - 1][lane] = acc_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        acc_a += partial_a[0][lane] + partial_a[1][lane] + partial_a[2][lane];
        acc_b += partial_b[0][lane] + partial_b[1][lane] + partial_b[2][lane];
        acc_a = warp_reduce_sum(acc_a);
        acc_b = warp_reduce_sum(acc_b);
        if (lane == 0) {
            const float xa = acc_a + dt_bias[hv];
            const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
            g_out[hv] = ssm_a[hv] * sp;
            beta_out[hv] = 1.0f / (1.0f + expf(-acc_b));
        }
    }
}

// Coalesced SMEM-transposed GDN recurrence step (`state` layout `[h_v, s_dim, dv_dim]`, ADR-042):
// Grid: (h_v, ceil(dv_dim / 16), 1), Block: (32, 8, 1) -> 64-byte coalesced GDDR6 state bursts, 0-ULP bit-exact!
__global__ void __launch_bounds__(256, 2) gdn_recurrence_step_f32(
    float* __restrict__ state,      // [h_v, s_dim, dv_dim]
    const float* __restrict__ q,    // [h_k, s_dim] (already L2-normed * 1/sqrt(S))
    const float* __restrict__ k,    // [h_k, s_dim] (already L2-normed)
    const float* __restrict__ v,    // [h_v, dv_dim]
    const float* __restrict__ g,    // [h_v]
    const float* __restrict__ beta, // [h_v]
    float* __restrict__ out,        // [h_v, dv_dim]
    int h_k,
    int h_v,
    int s_dim,
    int dv_dim
) {
    const int hv = int(blockIdx.x);
    const int col_base = int(blockIdx.y) * 16;
    const int warp_id = int(threadIdx.y); // 0..7
    const int lane = int(threadIdx.x);    // 0..31
    if (hv >= h_v) return;

    const int kh = hv % h_k; // `GDN_CONTRACT` #4: `vh % HK`!
    const float* q_h = q + size_t(kh) * s_dim;
    const float* k_h = k + size_t(kh) * s_dim;
    const float decay = expf(g[hv]);
    const float b_val = beta[hv];

    if (s_dim == 128 && col_base + 16 <= dv_dim) {
        __shared__ float smem_s[16][132];
        float* st_head = state + size_t(hv) * 128u * dv_dim + col_base;
        const int tid = warp_id * 32 + lane;
        const int sub_i = tid >> 4;  // 0..15
        const int c_loc = tid & 15;  // 0..15 -> 64-byte coalesced burst!

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int i = grp * 16 + sub_i;
            smem_s[c_loc][i] = st_head[size_t(i) * dv_dim + c_loc];
        }
        __syncthreads();

        const int c0 = warp_id * 2;
        const int c1 = c0 + 1;
        const float v0 = v[size_t(hv) * dv_dim + col_base + c0];
        const float v1 = v[size_t(hv) * dv_dim + col_base + c1];
        float s0[4], s1[4], k_reg[4], q_reg[4];
        float kv_p0 = 0.0f, kv_p1 = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            const float sv0 = smem_s[c0][i] * decay;
            const float sv1 = smem_s[c1][i] * decay;
            const float kv = __ldg(&k_h[i]);
            s0[r] = sv0;
            s1[r] = sv1;
            k_reg[r] = kv;
            q_reg[r] = __ldg(&q_h[i]);
            kv_p0 += sv0 * kv;
            kv_p1 += sv1 * kv;
        }
        const float delta0 = (v0 - warp_reduce_sum(kv_p0)) * b_val;
        const float delta1 = (v1 - warp_reduce_sum(kv_p1)) * b_val;
        float out_p0 = 0.0f, out_p1 = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            const float sn0 = s0[r] + k_reg[r] * delta0;
            const float sn1 = s1[r] + k_reg[r] * delta1;
            smem_s[c0][i] = sn0;
            smem_s[c1][i] = sn1;
            out_p0 += sn0 * q_reg[r];
            out_p1 += sn1 * q_reg[r];
        }
        const float y0 = warp_reduce_sum(out_p0);
        const float y1 = warp_reduce_sum(out_p1);
        if (lane == 0) {
            out[size_t(hv) * dv_dim + col_base + c0] = y0;
            out[size_t(hv) * dv_dim + col_base + c1] = y1;
        }
        __syncthreads();

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int i = grp * 16 + sub_i;
            st_head[size_t(i) * dv_dim + c_loc] = smem_s[c_loc][i];
        }
        return;
    }

    // Fallback for non-128 `s_dim` or tail `dv_dim`
    for (int sub = 0; sub < 2; ++sub) {
        const int col = col_base + warp_id * 2 + sub;
        if (col >= dv_dim) continue;
        float* st_h = state + size_t(hv) * s_dim * dv_dim + col;
        const float v_col = v[size_t(hv) * dv_dim + col];
        float kv_partial = 0.0f;
        for (int i = lane; i < s_dim; i += 32) {
            kv_partial += (st_h[size_t(i) * dv_dim] * decay) * k_h[i];
        }
        const float kv_mem = warp_reduce_sum(kv_partial);
        const float delta = (v_col - kv_mem) * b_val;
        float out_partial = 0.0f;
        for (int i = lane; i < s_dim; i += 32) {
            const float s_new = st_h[size_t(i) * dv_dim] * decay + k_h[i] * delta;
            st_h[size_t(i) * dv_dim] = s_new;
            out_partial += s_new * q_h[i];
        }
        const float y_col = warp_reduce_sum(out_partial);
        if (lane == 0) {
            out[size_t(hv) * dv_dim + col] = y_col;
        }
    }
}

// Gated RMSNorm per value head: `out[hv, d] = rms_norm(out[hv, :], ssm_norm[:]) * silu(z[hv, d])`
// Grid: (h_v, 1, 1), Block: (32, 1, 1)
__global__ void gdn_rms_norm_gated_f32(
    float* __restrict__ out,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    int dv_dim,
    float eps
) {
    const int hv = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    float* y = out + size_t(hv) * dv_dim;
    const float* zh = z + size_t(hv) * dv_dim;

    float sq = 0.0f;
    for (int d = lane; d < dv_dim; d += 32) {
        sq += y[d] * y[d];
    }
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(sq / float(dv_dim) + eps);
    for (int d = lane; d < dv_dim; d += 32) {
        const float zv = zh[d];
        const float silu_z = zv / (1.0f + expf(-zv));
        y[d] = y[d] * scale * norm_w[d] * silu_z;
    }
}

// ============================================================================
// 7b. Multi-Token Fused GDN Prefill & Speculative Verify / Rollback Kernels (`0-ULP` bit-exact!)
// ============================================================================

// Register-resident multi-token causal Conv1d + SiLU BEFORE split (`GDN_CONTRACT` #1) + optional snapshot save:
// Grid: (ceil(conv_dim / 256), 1, 1), Block: (256, 1, 1)
__global__ void gdn_conv1d_silu_split_batch_f32(
    const float* __restrict__ qkv_in,   // [n_tok, conv_dim]
    const float* __restrict__ hist_in,  // [hist_len, conv_dim] (`hist_in == hist_out` normally, or `conv_snap` on replay)
    float* __restrict__ hist_out,       // [hist_len, conv_dim]
    float* __restrict__ opt_hist_snap,  // optional [hist_len, conv_dim] saved BEFORE `t = 0`
    const float* __restrict__ conv_w,   // [conv_dim, d_conv] (`d_conv <= 9`)
    float* __restrict__ q_out,          // [n_tok, k_dim]
    float* __restrict__ k_out,          // [n_tok, k_dim]
    float* __restrict__ v_out,          // [n_tok, v_dim]
    int conv_dim,
    int d_conv,
    int k_dim,
    int n_tok
) {
    const int ch = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (ch >= conv_dim) return;
    const int hist_len = d_conv - 1;
    const int v_dim = conv_dim - 2 * k_dim;
    const float* w_ch = conv_w + size_t(ch) * d_conv;

    float h_reg[8];
    float w_reg[9];
    for (int k = 0; k < hist_len; ++k) {
        const float hv = hist_in[size_t(k) * conv_dim + ch];
        h_reg[k] = hv;
        if (opt_hist_snap != nullptr) {
            opt_hist_snap[size_t(k) * conv_dim + ch] = hv;
        }
        w_reg[k] = w_ch[k];
    }
    w_reg[hist_len] = w_ch[hist_len];

    for (int t = 0; t < n_tok; ++t) {
        const float x_cur = qkv_in[size_t(t) * conv_dim + ch];
        float sum = 0.0f;
        for (int k = 0; k < hist_len; ++k) {
            sum += h_reg[k] * w_reg[k];
        }
        sum += x_cur * w_reg[hist_len];

        for (int k = 0; k < hist_len - 1; ++k) {
            h_reg[k] = h_reg[k + 1];
        }
        if (hist_len > 0) {
            h_reg[hist_len - 1] = x_cur;
        }

        const float act = sum / (1.0f + expf(-sum));
        if (ch < k_dim) {
            q_out[size_t(t) * k_dim + ch] = act;
        } else if (ch < 2 * k_dim) {
            k_out[size_t(t) * k_dim + (ch - k_dim)] = act;
        } else {
            v_out[size_t(t) * v_dim + (ch - 2 * k_dim)] = act;
        }
    }

    for (int k = 0; k < hist_len; ++k) {
        hist_out[size_t(k) * conv_dim + ch] = h_reg[k];
    }
}

// Batched Q/K L2 normalization (`* 1/sqrt(S)` on Q; V untouched) + `(g, beta)` gate computation across `n_tok` rows:
// Grid: (h_k + 1, n_tok, 1), Block: (32, 1, 1)
__global__ void gdn_l2_gates_batch_f32(
    float* __restrict__ q_all,          // [n_tok, h_k * s_dim]
    float* __restrict__ k_all,          // [n_tok, h_k * s_dim]
    const float* __restrict__ alpha,    // [n_tok, h_v]
    const float* __restrict__ beta_raw, // [n_tok, h_v]
    const float* __restrict__ ssm_a,    // [h_v]
    const float* __restrict__ dt_bias,  // [h_v]
    float* __restrict__ g_out,          // [n_tok, h_v]
    float* __restrict__ beta_out,       // [n_tok, h_v]
    int h_k,
    int h_v,
    int s_dim,
    float eps
) {
    const int blk = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);

    if (blk < h_k) {
        float* qh = q_all + (size_t(tok) * h_k + blk) * s_dim;
        float* kh = k_all + (size_t(tok) * h_k + blk) * s_dim;
        float sq_q = 0.0f, sq_k = 0.0f;
        for (int i = lane; i < s_dim; i += 32) {
            sq_q += qh[i] * qh[i];
            sq_k += kh[i] * kh[i];
        }
        sq_q = warp_reduce_sum(sq_q);
        sq_k = warp_reduce_sum(sq_k);
        const float inv_q = rsqrtf(sq_q + eps) * rsqrtf(float(s_dim));
        const float inv_k = rsqrtf(sq_k + eps);
        for (int i = lane; i < s_dim; i += 32) {
            qh[i] *= inv_q;
            kh[i] *= inv_k;
        }
    } else {
        const float* a_t = alpha + size_t(tok) * h_v;
        const float* b_t = beta_raw + size_t(tok) * h_v;
        float* g_t = g_out + size_t(tok) * h_v;
        float* bo_t = beta_out + size_t(tok) * h_v;
        for (int hv = lane; hv < h_v; hv += 32) {
            const float x = a_t[hv] + dt_bias[hv];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            g_t[hv] = ssm_a[hv] * sp;
            bo_t[hv] = 1.0f / (1.0f + expf(-b_t[hv]));
        }
    }
}

// Coalesced SMEM-transposed multi-token GDN state recurrence (`0-ULP` bit-identical to `n_tok` single-step launches!, ADR-042):
// Grid: (h_v, ceil(dv_dim / 16), 1), Block: (32, 8, 1) -> 64-byte coalesced GDDR6 state/snap bursts, 2 cols/warp!
__global__ void __launch_bounds__(256, 2) gdn_recurrence_batch_f32(
    const float* __restrict__ state_in,   // [h_v, s_dim, dv_dim]
    float* __restrict__ state_out,        // [h_v, s_dim, dv_dim]
    float* __restrict__ opt_state_snap,   // optional [h_v, s_dim, dv_dim] saved BEFORE `t = 0`
    const float* __restrict__ q_all,      // [n_tok, h_k, s_dim]
    const float* __restrict__ k_all,      // [n_tok, h_k, s_dim]
    const float* __restrict__ v_all,      // [n_tok, h_v, dv_dim]
    const float* __restrict__ g_all,      // [n_tok, h_v]
    const float* __restrict__ beta_all,   // [n_tok, h_v]
    float* __restrict__ opt_y_out,        // optional [n_tok, h_v, dv_dim] (`nullptr` during rollback state replay!)
    int h_k,
    int h_v,
    int s_dim,
    int dv_dim,
    int n_tok
) {
    const int hv = int(blockIdx.x);
    const int col_base = int(blockIdx.y) * 16;
    const int warp_id = int(threadIdx.y); // 0..7
    const int lane = int(threadIdx.x);    // 0..31
    if (hv >= h_v) return;

    const int kh = hv % h_k; // `GDN_CONTRACT` #4 (`vh % HK`)

    if (s_dim == 128 && col_base + 16 <= dv_dim) {
        __shared__ float smem_s[16][132];
        const size_t head_off = size_t(hv) * 128u * dv_dim + col_base;
        const float* st_in_head = state_in + head_off;
        float* st_out_head = state_out + head_off;
        float* st_snap_head = (opt_state_snap != nullptr) ? (opt_state_snap + head_off) : nullptr;

        const int tid = warp_id * 32 + lane;
        const int sub_i = tid >> 4; // 0..15
        const int c_loc = tid & 15; // 0..15 -> 64-byte coalesced GDDR6 burst!

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int i = grp * 16 + sub_i;
            const float sv0 = __ldg(&st_in_head[size_t(i) * dv_dim + c_loc]);
            if (st_snap_head != nullptr) {
                st_snap_head[size_t(i) * dv_dim + c_loc] = sv0;
            }
            smem_s[c_loc][i] = sv0;
        }
        __syncthreads();

        const int c0 = warp_id * 2;
        const int c1 = c0 + 1;
        float s0[4], s1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            s0[r] = smem_s[c0][i];
            s1[r] = smem_s[c1][i];
        }

        for (int t = 0; t < n_tok; ++t) {
            const float decay = expf(__ldg(&g_all[size_t(t) * h_v + hv]));
            const float b_val = __ldg(&beta_all[size_t(t) * h_v + hv]);
            const size_t v_base = (size_t(t) * h_v + hv) * dv_dim + col_base;
            const float v0 = __ldg(&v_all[v_base + c0]);
            const float v1 = __ldg(&v_all[v_base + c1]);
            const float* q_h = q_all + (size_t(t) * h_k + kh) * 128;
            const float* k_h = k_all + (size_t(t) * h_k + kh) * 128;

            float k_reg[4];
            float kv_p0 = 0.0f, kv_p1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = r * 32 + lane;
                const float sv0 = s0[r] * decay;
                const float sv1 = s1[r] * decay;
                const float kv = __ldg(&k_h[i]);
                s0[r] = sv0;
                s1[r] = sv1;
                k_reg[r] = kv;
                kv_p0 += sv0 * kv;
                kv_p1 += sv1 * kv;
            }
            const float delta0 = (v0 - warp_reduce_sum(kv_p0)) * b_val;
            const float delta1 = (v1 - warp_reduce_sum(kv_p1)) * b_val;

            if (opt_y_out != nullptr) {
                float out_p0 = 0.0f, out_p1 = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int i = r * 32 + lane;
                    const float qv = __ldg(&q_h[i]);
                    const float sn0 = s0[r] + k_reg[r] * delta0;
                    const float sn1 = s1[r] + k_reg[r] * delta1;
                    s0[r] = sn0;
                    s1[r] = sn1;
                    out_p0 += sn0 * qv;
                    out_p1 += sn1 * qv;
                }
                const float y0 = warp_reduce_sum(out_p0);
                const float y1 = warp_reduce_sum(out_p1);
                if (lane == 0) {
                    opt_y_out[v_base + c0] = y0;
                    opt_y_out[v_base + c1] = y1;
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s0[r] += k_reg[r] * delta0;
                    s1[r] += k_reg[r] * delta1;
                }
            }
        }

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            smem_s[c0][i] = s0[r];
            smem_s[c1][i] = s1[r];
        }
        __syncthreads();

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int i = grp * 16 + sub_i;
            st_out_head[size_t(i) * dv_dim + c_loc] = smem_s[c_loc][i];
        }
        return;
    }

    // General `s_dim <= 256` register fallback (static trip count 8 -> 0 `__local_depot` spill!)
    for (int sub = 0; sub < 2; ++sub) {
        const int col = col_base + warp_id * 2 + sub;
        if (col >= dv_dim) continue;
        const size_t base_st = size_t(hv) * s_dim * dv_dim + col;
        const float* st_in = state_in + base_st;
        float* st_out = state_out + base_st;
        float* st_snap = (opt_state_snap != nullptr) ? (opt_state_snap + base_st) : nullptr;

        float s_reg[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = r * 32 + lane;
            if (i < s_dim) {
                const float sv0 = st_in[size_t(i) * dv_dim];
                s_reg[r] = sv0;
                if (st_snap != nullptr) st_snap[size_t(i) * dv_dim] = sv0;
            } else {
                s_reg[r] = 0.0f;
            }
        }
        for (int t = 0; t < n_tok; ++t) {
            const float decay = expf(g_all[size_t(t) * h_v + hv]);
            const float b_val = beta_all[size_t(t) * h_v + hv];
            const float v_col = v_all[(size_t(t) * h_v + hv) * dv_dim + col];
            const float* q_h = q_all + (size_t(t) * h_k + kh) * s_dim;
            const float* k_h = k_all + (size_t(t) * h_k + kh) * s_dim;
            float kv_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int i = r * 32 + lane;
                if (i < s_dim) {
                    s_reg[r] *= decay;
                    kv_partial += s_reg[r] * k_h[i];
                }
            }
            const float kv_mem = warp_reduce_sum(kv_partial);
            const float delta = (v_col - kv_mem) * b_val;
            float out_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int i = r * 32 + lane;
                if (i < s_dim) {
                    s_reg[r] += k_h[i] * delta;
                    if (opt_y_out != nullptr) out_partial += s_reg[r] * q_h[i];
                }
            }
            if (opt_y_out != nullptr) {
                const float y_col = warp_reduce_sum(out_partial);
                if (lane == 0) opt_y_out[(size_t(t) * h_v + hv) * dv_dim + col] = y_col;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = r * 32 + lane;
            if (i < s_dim) st_out[size_t(i) * dv_dim] = s_reg[r];
        }
    }
}

// Batched gated RMSNorm across `(h_v, n_tok)` (`gate_mode == 0`: SiLU for Qwen3.5/3.6, `1`: Sigmoid for Qwen3.8):
// Grid: (h_v, n_tok, 1), Block: (32, 1, 1)
__global__ void gdn_rms_norm_gated_rows_f32(
    float* __restrict__ out,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    int h_v,
    int dv_dim,
    float eps,
    int gate_mode
) {
    const int hv = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const size_t base = (size_t(tok) * h_v + hv) * dv_dim;
    float* y = out + base;
    const float* zh = z + base;

    float sq = 0.0f;
    for (int d = lane; d < dv_dim; d += 32) {
        sq += y[d] * y[d];
    }
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(sq / float(dv_dim) + eps);
    for (int d = lane; d < dv_dim; d += 32) {
        const float zv = zh[d];
        const float g_act = (gate_mode == 1) ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
        y[d] = y[d] * scale * norm_w[d] * g_act;
    }
}

// ============================================================================
// 8. Fine-Grained Sparse MoE Router + Parallel `__dp4a` Indexed Expert Projection
// ============================================================================
// Grid: (n_tok, 1, 1), Block: (64, 1, 1) — supports up to 512 experts (`Qwen3.8` & `Hy4`),
// deterministic `<` index tie-breaking matching CPU, Metal, and Vulkan!
__global__ void moe_router_topk_f32(
    const float* __restrict__ logits,       // [n_tok, n_expert]
    const float* __restrict__ probs_bias,   // optional [n_expert] (null if absent)
    uint32_t* __restrict__ top_ids,         // [n_tok, k_used]
    float* __restrict__ top_weights,        // [n_tok, k_used]
    int n_expert,
    int k_used,
    int gating_func,     // 0/1 = Softmax, 2 = Sigmoid, 3 = SoftmaxWeight, 4 = SqrtSoftplus
    int norm_weights,
    float norm_eps,
    float weights_scale
) {
    const int tid = int(threadIdx.x); // 0..63
    const int lane = tid & 31;
    const int warp_id = tid >> 5;     // 0..1
    const int t = int(blockIdx.x);
    const float* row = logits + size_t(t) * n_expert;
    uint32_t* out_ids = top_ids + size_t(t) * k_used;
    float* out_w = top_weights + size_t(t) * k_used;

    __shared__ float sh_probs[512];
    __shared__ float sh_sel[512];
    __shared__ float sh_max[2];
    __shared__ float sh_sum[2];
    __shared__ float sh_w0[2];
    __shared__ int sh_i0[2];
    const int ne = min(n_expert, 512);

    if (gating_func == 2) {
        for (int e = tid; e < ne; e += 64) {
            sh_probs[e] = 1.0f / (1.0f + expf(-row[e]));
        }
    } else if (gating_func == 4) {
        for (int e = tid; e < ne; e += 64) {
            const float x = row[e];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            sh_probs[e] = sqrtf(fmaxf(sp, 0.0f));
        }
    } else if (gating_func == 3) {
        for (int e = tid; e < ne; e += 64) {
            sh_probs[e] = row[e];
        }
    } else {
        float local_mx = -CUDART_INF_F;
        for (int e = tid; e < ne; e += 64) local_mx = fmaxf(local_mx, row[e]);
        local_mx = warp_reduce_max(local_mx);
        if (lane == 0) sh_max[warp_id] = local_mx;
        __syncthreads();
        const float mx = fmaxf(sh_max[0], sh_max[1]);

        float local_s = 0.0f;
        for (int e = tid; e < ne; e += 64) {
            const float p = expf(row[e] - mx);
            sh_probs[e] = p;
            local_s += p;
        }
        local_s = warp_reduce_sum(local_s);
        if (lane == 0) sh_sum[warp_id] = local_s;
        __syncthreads();
        const float inv = 1.0f / (sh_sum[0] + sh_sum[1]);
        for (int e = tid; e < ne; e += 64) sh_probs[e] *= inv;
    }

    for (int e = tid; e < ne; e += 64) {
        sh_sel[e] = sh_probs[e] + (probs_bias ? probs_bias[e] : 0.0f);
    }
    __syncthreads();

    for (int k = 0; k < k_used; ++k) {
        float best_v = -CUDART_INF_F;
        int best_i = 0x7fffffff;
        for (int e = tid; e < ne; e += 64) {
            const float v = sh_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sh_w0[warp_id] = best_v;
            sh_i0[warp_id] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            int win_i = sh_i0[0];
            float win_v = sh_w0[0];
            if (sh_w0[1] > win_v || (sh_w0[1] == win_v && sh_i0[1] < win_i)) {
                win_v = sh_w0[1];
                win_i = sh_i0[1];
            }
            if (win_i < 0 || win_i >= ne) {
                win_i = k % max(ne, 1);
            }
            out_ids[k] = uint32_t(win_i);
            out_w[k] = sh_probs[win_i];
            sh_sel[win_i] = -CUDART_INF_F;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (gating_func == 3) {
            float mx = -CUDART_INF_F;
            for (int k = 0; k < k_used; ++k) mx = fmaxf(mx, out_w[k]);
            float s = 0.0f;
            for (int k = 0; k < k_used; ++k) {
                out_w[k] = expf(out_w[k] - mx);
                s += out_w[k];
            }
            for (int k = 0; k < k_used; ++k) out_w[k] /= s;
        } else if (norm_weights) {
            float s = 0.0f;
            for (int k = 0; k < k_used; ++k) s += out_w[k];
            const float denom = (norm_eps > 0.0f) ? (s + norm_eps) : fmaxf(s, 6.1035156e-5f);
            for (int k = 0; k < k_used; ++k) out_w[k] /= denom;
        }

        if (weights_scale != 0.0f && fabsf(weights_scale - 1.0f) > 1e-12f) {
            for (int k = 0; k < k_used; ++k) {
                out_w[k] *= weights_scale;
            }
        }
    }
}

// `ADR-047` (`B-P2-2`): Fused concurrent `moe_router_topk_f32` (`blockIdx.x == 0`) + `quantize_q8_1_f32`
// (`blockIdx.x >= 1`) in a single 64-thread CTA grid (`0-ULP` bit-exact with separate launches!).
// Grid: (1 + ceil((cols >> 5) / 2), n_tok, 1), Block: (64, 1, 1)
__global__ void moe_router_topk_quant_q8_1_f32(
    const float* __restrict__ logits,       // [n_tok, n_expert]
    const float* __restrict__ probs_bias,   // optional [n_expert]
    uint32_t* __restrict__ top_ids,         // [n_tok, k_used]
    float* __restrict__ top_weights,        // [n_tok, k_used]
    const float* __restrict__ x_in,         // [n_tok, cols]
    BlockQ8_1* __restrict__ out_q8,         // [n_tok, cols / 32]
    int n_expert,
    int k_used,
    int gating_func,
    int norm_weights,
    float norm_eps,
    float weights_scale,
    int cols
) {
    const int tid = int(threadIdx.x); // 0..63
    const int lane = tid & 31;
    const int warp_id = tid >> 5;     // 0..1
    const int t = int(blockIdx.y);

    if (blockIdx.x > 0) {
        const int n_blocks = cols >> 5;
        const int blk_idx = (int(blockIdx.x) - 1) * 2 + warp_id;
        if (blk_idx >= n_blocks) return;
        const float val = x_in[size_t(t) * cols + blk_idx * 32 + lane];
        const float amax = warp_reduce_max(fabsf(val));
        const float sum_x = warp_reduce_sum(val);
        const float d = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        BlockQ8_1& dst = out_q8[size_t(t) * n_blocks + blk_idx];
        dst.qs[lane] = int8_t(max(-127, min(127, q)));
        if (lane == 0) {
            dst.ds = __floats2half2_rn(
                fminf(d, 65504.0f),
                fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
            );
        }
        return;
    }

    const float* row = logits + size_t(t) * n_expert;
    uint32_t* out_ids = top_ids + size_t(t) * k_used;
    float* out_w = top_weights + size_t(t) * k_used;

    __shared__ float sh_probs[512];
    __shared__ float sh_sel[512];
    __shared__ float sh_max[2];
    __shared__ float sh_sum[2];
    __shared__ float sh_w0[2];
    __shared__ int sh_i0[2];
    const int ne = min(n_expert, 512);

    if (gating_func == 2) {
        for (int e = tid; e < ne; e += 64) {
            sh_probs[e] = 1.0f / (1.0f + expf(-row[e]));
        }
    } else if (gating_func == 4) {
        for (int e = tid; e < ne; e += 64) {
            const float x = row[e];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            sh_probs[e] = sqrtf(fmaxf(sp, 0.0f));
        }
    } else if (gating_func == 3) {
        for (int e = tid; e < ne; e += 64) {
            sh_probs[e] = row[e];
        }
    } else {
        float local_mx = -CUDART_INF_F;
        for (int e = tid; e < ne; e += 64) local_mx = fmaxf(local_mx, row[e]);
        local_mx = warp_reduce_max(local_mx);
        if (lane == 0) sh_max[warp_id] = local_mx;
        __syncthreads();
        const float mx = fmaxf(sh_max[0], sh_max[1]);

        float local_s = 0.0f;
        for (int e = tid; e < ne; e += 64) {
            const float p = expf(row[e] - mx);
            sh_probs[e] = p;
            local_s += p;
        }
        local_s = warp_reduce_sum(local_s);
        if (lane == 0) sh_sum[warp_id] = local_s;
        __syncthreads();
        const float inv = 1.0f / (sh_sum[0] + sh_sum[1]);
        for (int e = tid; e < ne; e += 64) sh_probs[e] *= inv;
    }

    for (int e = tid; e < ne; e += 64) {
        sh_sel[e] = sh_probs[e] + (probs_bias ? probs_bias[e] : 0.0f);
    }
    __syncthreads();

    for (int k = 0; k < k_used; ++k) {
        float best_v = -CUDART_INF_F;
        int best_i = 0x7fffffff;
        for (int e = tid; e < ne; e += 64) {
            const float v = sh_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sh_w0[warp_id] = best_v;
            sh_i0[warp_id] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            int win_i = sh_i0[0];
            float win_v = sh_w0[0];
            if (sh_w0[1] > win_v || (sh_w0[1] == win_v && sh_i0[1] < win_i)) {
                win_v = sh_w0[1];
                win_i = sh_i0[1];
            }
            if (win_i < 0 || win_i >= ne) {
                win_i = k % max(ne, 1);
            }
            out_ids[k] = uint32_t(win_i);
            out_w[k] = sh_probs[win_i];
            sh_sel[win_i] = -CUDART_INF_F;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (gating_func == 3) {
            float mx = -CUDART_INF_F;
            for (int k = 0; k < k_used; ++k) mx = fmaxf(mx, out_w[k]);
            float s = 0.0f;
            for (int k = 0; k < k_used; ++k) {
                out_w[k] = expf(out_w[k] - mx);
                s += out_w[k];
            }
            for (int k = 0; k < k_used; ++k) out_w[k] /= s;
        } else if (norm_weights) {
            float s = 0.0f;
            for (int k = 0; k < k_used; ++k) s += out_w[k];
            const float denom = (norm_eps > 0.0f) ? (s + norm_eps) : fmaxf(s, 6.1035156e-5f);
            for (int k = 0; k < k_used; ++k) out_w[k] /= denom;
        }
        if (weights_scale != 0.0f && fabsf(weights_scale - 1.0f) > 1e-12f) {
            for (int k = 0; k < k_used; ++k) {
                out_w[k] *= weights_scale;
            }
        }
    }
}

// Parallel multi-slot `__dp4a` MoE expert projection across ALL `(rows, slot_count, n_tok)` simultaneously!
// Grid: (ceil(rows / 4), slot_count, n_tok), Block: (32, 4, 1)
// - `x_mode == 0`: `xq` is `[n_tok, cols/32]`, `x_f32` is `[n_tok, cols]` (shared input per token, e.g. `gate`/`up`)
// - `x_mode == 1`: `xq` is `[n_tok * slot_count, cols/32]`, `x_f32` is `[n_tok * slot_count, cols]` (per-slot input, e.g. `down`)
// - `out_mode == 0`: writes `out[(t * slot_count + slot) * rows + row] = acc`
// - `out_mode == 1`: writes `out[(t * slot_count + slot) * rows + row] = top_weights[t * slot_count + slot] * acc`
// Shared `__dp4a` MoE expert row dot-product helper:
__device__ __forceinline__ float dot_moe_row_q8_1(
    const uint8_t* __restrict__ w_row,
    const BlockQ8_1* __restrict__ xr,
    const float* __restrict__ xt,
    int dtype,
    int cols,
    int lane
) {
    const int n_q8 = cols >> 5;
    float acc = 0.0f;

    if (dtype == DTYPE_Q8_0 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ8_0* wr = reinterpret_cast<const BlockQ8_0*>(w_row);
        const int iqs = 2 * (lane & 3);
        for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
            const BlockQ8_0& wb = wr[kbx];
            const BlockQ8_1& xb = xr[kbx];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(load_i32_2b(wb.qs + 4 * iqs), xqs[iqs], 0);
            sumi = dp4a_i8(load_i32_2b(wb.qs + 4 * (iqs + 1)), xqs[iqs + 1], sumi);
            acc += __half2float(wb.d) * __low2float(xb.ds) * float(sumi);
        }
    } else if (dtype == DTYPE_Q4_0 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ4_0* wr = reinterpret_cast<const BlockQ4_0*>(w_row);
        const int iqs = 2 * (lane & 1);
        for (int kbx = lane >> 1; kbx < n_q8; kbx += 16) {
            acc += dot_q4_0_q8_1_half(wr[kbx], xr[kbx], iqs);
        }
    } else if (dtype == DTYPE_Q4_1 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ4_1* wr = reinterpret_cast<const BlockQ4_1*>(w_row);
        const int iqs = 2 * (lane & 1);
        for (int kbx = lane >> 1; kbx < n_q8; kbx += 16) {
            const BlockQ4_1& wb = wr[kbx];
            const BlockQ8_1& xb = xr[kbx];
            const int* wqs = reinterpret_cast<const int*>(wb.qs);
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
            const int v0 = wqs[iqs];
            const int v1 = wqs[iqs + 1];
            sumi = dp4a_i8(v0 & 0x0F0F0F0F, xqs[iqs], sumi);
            sumi = dp4a_i8((v0 >> 4) & 0x0F0F0F0F, xqs[iqs + 4], sumi);
            sumi = dp4a_i8(v1 & 0x0F0F0F0F, xqs[iqs + 1], sumi);
            sumi = dp4a_i8((v1 >> 4) & 0x0F0F0F0F, xqs[iqs + 5], sumi);
            const float2 dm = __half22float2(wb.dm);
            const float2 ds = __half22float2(xb.ds);
            acc += dm.x * ds.x * float(sumi) + 0.5f * dm.y * ds.y;
        }
    } else if (dtype == DTYPE_Q2_0 && xr != nullptr && (cols & 63) == 0) {
        const BlockQ2_0* wr = reinterpret_cast<const BlockQ2_0*>(w_row);
        const int n_b64 = cols >> 6;
        const int sub = lane & 3;
        const int q8_half = sub >> 1;
        const int q8_quad = (sub & 1) * 4;
        for (int b64 = lane >> 2; b64 < n_b64; b64 += 8) {
            const BlockQ2_0& wb = wr[b64];
            const BlockQ8_1& xb = xr[2 * b64 + q8_half];
            const uint32_t raw4 = uint32_t(load_i32_2b(wb.qs + 4 * sub));
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            int sumi = 0;
            sumi = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t(raw4 & 0xFFu)), xqs[0], sumi);
            sumi = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((raw4 >> 8) & 0xFFu)), xqs[1], sumi);
            sumi = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((raw4 >> 16) & 0xFFu)), xqs[2], sumi);
            sumi = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((raw4 >> 24) & 0xFFu)), xqs[3], sumi);
            acc += __half2float(wb.d) * __low2float(xb.ds) * float(sumi);
        }
    } else if (dtype == DTYPE_Q4_K && xr != nullptr && (cols & 255) == 0) {
        const BlockQ4K* wr = reinterpret_cast<const BlockQ4K*>(w_row);
        const int n_sb = cols >> 8;
        const int chunk64 = lane >> 3;
        const int q_idx = lane & 7;
#pragma unroll 2
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ4K& blk = wr[sb];
            float2 dm;
            uint8_t sc0, m0, sc1, m1;
            load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
            const int packed = reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx];
            const BlockQ8_1& xb0 = xr[sb * 8 + 2 * chunk64 + 0];
            const BlockQ8_1& xb1 = xr[sb * 8 + 2 * chunk64 + 1];
            const int dot0 = dp4a_i8(packed & 0x0F0F0F0F, reinterpret_cast<const int*>(xb0.qs)[q_idx], 0);
            const int dot1 = dp4a_i8((packed >> 4) & 0x0F0F0F0F, reinterpret_cast<const int*>(xb1.qs)[q_idx], 0);
            const float2 ds0 = __half22float2(xb0.ds);
            const float2 ds1 = __half22float2(xb1.ds);
            float term = dm.x * (float(sc0) * ds0.x * float(dot0) + float(sc1) * ds1.x * float(dot1));
            if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
            acc += term;
        }
    } else if (dtype == DTYPE_Q5_K && xr != nullptr && (cols & 255) == 0) {
        const BlockQ5K* wr = reinterpret_cast<const BlockQ5K*>(w_row);
        const int n_sb = cols >> 8;
        const int chunk64 = lane >> 3;
        const int q_idx = lane & 7;
#pragma unroll 2
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ5K& blk = wr[sb];
            float2 dm;
            uint8_t sc0, m0, sc1, m1;
            load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
            const int packed = reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx];
            const int qh4 = reinterpret_cast<const int*>(blk.qh)[q_idx];
            const int q0 = (packed & 0x0F0F0F0F) | (((qh4 >> (2 * chunk64)) & 0x01010101) << 4);
            const int q1 = ((packed >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * chunk64 + 1)) & 0x01010101) << 4);
            const BlockQ8_1& xb0 = xr[sb * 8 + 2 * chunk64 + 0];
            const BlockQ8_1& xb1 = xr[sb * 8 + 2 * chunk64 + 1];
            const int dot0 = dp4a_i8(q0, reinterpret_cast<const int*>(xb0.qs)[q_idx], 0);
            const int dot1 = dp4a_i8(q1, reinterpret_cast<const int*>(xb1.qs)[q_idx], 0);
            const float2 ds0 = __half22float2(xb0.ds);
            const float2 ds1 = __half22float2(xb1.ds);
            float term = dm.x * (float(sc0) * ds0.x * float(dot0) + float(sc1) * ds1.x * float(dot1));
            if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
            acc += term;
        }
    } else if (dtype == DTYPE_Q6_K && xr != nullptr && (cols & 255) == 0) {
        const BlockQ6K* wr = reinterpret_cast<const BlockQ6K*>(w_row);
        const int n_sb = cols >> 8;
        const int half128 = lane >> 4;
        const int sub_pair = (lane >> 3) & 1;
        const int q_idx = lane & 7;
        const int sc_half = q_idx >> 2;
        const int quad_a = sub_pair;
        const int quad_b = sub_pair + 2;
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ6K& blk = wr[sb];
            const float d = __half2float(blk.d);
            const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
            const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
            const int8_t* sc_ptr = blk.scales + half128 * 8;
            const int qa = (((ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
            const int qb = ((((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
            const BlockQ8_1& xba = xr[sb * 8 + half128 * 4 + quad_a];
            const BlockQ8_1& xbb = xr[sb * 8 + half128 * 4 + quad_b];
            const int dota = dp4a_i8(qa, reinterpret_cast<const int*>(xba.qs)[q_idx], 0);
            const int dotb = dp4a_i8(qb, reinterpret_cast<const int*>(xbb.qs)[q_idx], 0);
            acc += d * (float(sc_ptr[sc_half + 2 * quad_a]) * __low2float(xba.ds) * float(dota)
                      + float(sc_ptr[sc_half + 2 * quad_b]) * __low2float(xbb.ds) * float(dotb));
        }
    } else if (dtype == DTYPE_Q5_0 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ5_0* wr = reinterpret_cast<const BlockQ5_0*>(w_row);
        const int sub = lane & 3;
        const int j0 = sub * 4;
        for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
            const BlockQ5_0& wb = wr[kbx];
            const BlockQ8_1& xb = xr[kbx];
            const uint32_t qh = uint32_t(load_i32_2b(wb.qh));
            const uint32_t qs4 = uint32_t(load_i32_2b(wb.qs + j0));
            uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
                const int q0 = int((qb & 0x0Fu) | (((qh >> (j0 + k)) & 1u) << 4)) - 16;
                const int q1 = int((qb >> 4) | (((qh >> (16 + j0 + k)) & 1u) << 4)) - 16;
                w_lo |= uint32_t(uint8_t(int8_t(q0))) << (8 * k);
                w_hi |= uint32_t(uint8_t(int8_t(q1))) << (8 * k);
            }
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[sub], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + sub], sumi);
            acc += __half2float(wb.d) * __low2float(xb.ds) * float(sumi);
        }
    } else if (dtype == DTYPE_Q5_1 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ5_1* wr = reinterpret_cast<const BlockQ5_1*>(w_row);
        const int iqs = 2 * (lane & 1);
        for (int kbx = lane >> 1; kbx < n_q8; kbx += 16) {
            const BlockQ5_1& wb = wr[kbx];
            const BlockQ8_1& xb = xr[kbx];
            const float2 dm = __half22float2(wb.dm);
            const float2 ds = __half22float2(xb.ds);
            const int* wqs = reinterpret_cast<const int*>(wb.qs);
            const int qh32 = *reinterpret_cast<const int*>(wb.qh);
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int vi0_0, vi1_0, vi0_1, vi1_1;
            unpack_q5_1_pair(wqs[iqs], qh32 >> (4 * iqs), vi0_0, vi1_0);
            unpack_q5_1_pair(wqs[iqs + 1], qh32 >> (4 * (iqs + 1)), vi0_1, vi1_1);
            int sumi = 0;
            sumi = dp4a_i8(vi0_0, xqs[iqs], sumi);
            sumi = dp4a_i8(vi1_0, xqs[iqs + 4], sumi);
            sumi = dp4a_i8(vi0_1, xqs[iqs + 1], sumi);
            sumi = dp4a_i8(vi1_1, xqs[iqs + 5], sumi);
            acc += dm.x * ds.x * float(sumi) + 0.5f * dm.y * ds.y;
        }
    } else if (dtype == DTYPE_IQ4_NL && xr != nullptr && (cols & 31) == 0) {
        const BlockIQ4NL* wr = reinterpret_cast<const BlockIQ4NL*>(w_row);
        const int sub = lane & 3;
        for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
            const BlockIQ4NL& wb = wr[kbx];
            const BlockQ8_1& xb = xr[kbx];
            const uint32_t qs4 = uint32_t(load_i32_2b(wb.qs + 4 * sub));
            uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
                w_lo |= uint32_t(uint8_t(c_kvalues_iq4nl[qb & 0x0Fu])) << (8 * k);
                w_hi |= uint32_t(uint8_t(c_kvalues_iq4nl[qb >> 4])) << (8 * k);
            }
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[sub], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + sub], sumi);
            acc += __half2float(wb.d) * __low2float(xb.ds) * float(sumi);
        }
    } else if (dtype == DTYPE_Q3_K && xr != nullptr && (cols & 255) == 0) {
        const BlockQ3K* wr = reinterpret_cast<const BlockQ3K*>(w_row);
        const int n_sb = cols >> 8;
        const int is = lane >> 1;
        const int part = lane & 1;
        const int half128 = is >> 3;
        const int j = (is >> 1) & 3;
        const int shift = 2 * j;
        const uint8_t m = uint8_t(1u << (4 * half128 + j));
        const int l0 = (is & 1) * 16 + part * 8;
        const int q8_sub = is >> 1;
        const int q8_quad = (is & 1) * 4 + part * 2;
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ3K& blk = wr[sb];
            const float d_all = __half2float(blk.d);
            const uint32_t a0 = uint32_t(load_i32_2b(blk.scales + 0));
            const uint32_t a1 = uint32_t(load_i32_2b(blk.scales + 4));
            const uint32_t tmp = uint32_t(load_i32_2b(blk.scales + 8));
            const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            aux[0] = (a0 & km2) | ((tmp & km1) << 4);
            aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
            aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            const float dl = d_all * float(int(reinterpret_cast<const int8_t*>(aux)[is]) - 32);
            const uint8_t* qp = blk.qs + half128 * 32 + l0;
            const uint8_t* hp = blk.hmask + l0;
            uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qv0 = int((qp[k] >> shift) & 3u) - ((hp[k] & m) ? 0 : 4);
                const int qv1 = int((qp[4 + k] >> shift) & 3u) - ((hp[4 + k] & m) ? 0 : 4);
                w0 |= uint32_t(uint8_t(int8_t(qv0))) << (8 * k);
                w1 |= uint32_t(uint8_t(int8_t(qv1))) << (8 * k);
            }
            const BlockQ8_1& xb = xr[sb * 8 + q8_sub];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            int sumi = dp4a_i8(int(w0), xqs[0], 0);
            sumi = dp4a_i8(int(w1), xqs[1], sumi);
            acc += dl * __low2float(xb.ds) * float(sumi);
        }
    } else if (dtype == DTYPE_NVFP4 && xr != nullptr && (cols & 63) == 0) {
        const BlockNvFp4* wr = reinterpret_cast<const BlockNvFp4*>(w_row);
        const bool aligned4 = (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u;
        const int n_b64 = cols >> 6;
        const int sub = lane & 3;
        const int q8_half = sub >> 1;
        const int q8_quad = (sub & 1) * 4;
        for (int b64 = lane >> 2; b64 < n_b64; b64 += 8) {
            const BlockNvFp4& wb = wr[b64];
            const float d_w = decode_ue4m3_f32(wb.d[sub]);
            const uint8_t* qp = wb.qs + sub * 8;
            const uint32_t qs0 = aligned4 ? reinterpret_cast<const uint32_t*>(qp)[0] : uint32_t(load_i32_2b(qp));
            const uint32_t qs1 = aligned4 ? reinterpret_cast<const uint32_t*>(qp)[1] : uint32_t(load_i32_2b(qp + 4));
            uint32_t w_lo0, w_hi0, w_lo1, w_hi1;
            unpack_nvfp4_8_s8x4(qs0, w_lo0, w_hi0);
            unpack_nvfp4_8_s8x4(qs1, w_lo1, w_hi1);
            const BlockQ8_1& xb = xr[2 * b64 + q8_half];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            int sumi = dp4a_i8(int(w_lo0), xqs[0], 0);
            sumi = dp4a_i8(int(w_lo1), xqs[1], sumi);
            sumi = dp4a_i8(int(w_hi0), xqs[2], sumi);
            sumi = dp4a_i8(int(w_hi1), xqs[3], sumi);
            acc += d_w * __low2float(xb.ds) * float(sumi);
        }
    } else if (dtype == DTYPE_IQ4_XS && xr != nullptr && (cols & 255) == 0) {
        const BlockIQ4XS* wr = reinterpret_cast<const BlockIQ4XS*>(w_row);
        const int n_sb = cols >> 8;
        const int ib = lane >> 2;
        const int quad = lane & 3;
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockIQ4XS& blk = wr[sb];
            const int ls = int((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                         | int(((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = __half2float(blk.d) * float(ls - 32);
            const uint32_t qs4 = uint32_t(load_i32_2b(blk.qs + ib * 16 + quad * 4));
            uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qb = (qs4 >> (8 * k)) & 0xFFu;
                w_lo |= uint32_t(uint8_t(c_kvalues_iq4nl[qb & 0x0Fu])) << (8 * k);
                w_hi |= uint32_t(uint8_t(c_kvalues_iq4nl[qb >> 4])) << (8 * k);
            }
            const BlockQ8_1& xb = xr[sb * 8 + ib];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(int(w_lo), xqs[quad], 0);
            sumi = dp4a_i8(int(w_hi), xqs[4 + quad], sumi);
            acc += dl * __low2float(xb.ds) * float(sumi);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            acc += dequant_elem(dtype, w_row, c) * xt[c];
        }
    }
    return acc;
}

__device__ __forceinline__ void moe_indexed_gemv_q8_1_impl(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const uint8_t* __restrict__ opt_decode_stage_buf,
    size_t decode_stage_cap_bytes,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    int slot_count,
    int x_mode,
    int out_mode
) {
    const int slot = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const int lane = int(threadIdx.x);

    const size_t ts_idx = size_t(tok) * slot_count + slot;
    const size_t x_row_idx = (x_mode == 0) ? size_t(tok) : ts_idx;
    const int n_q8 = cols >> 5;
    const BlockQ8_1* xr_glob = (xq != nullptr) ? (xq + x_row_idx * n_q8) : nullptr;
    __shared__ BlockQ8_1 s_xr[256];
    const BlockQ8_1* xr = xr_glob;
    if (xr_glob != nullptr && (cols & 31) == 0 && n_q8 <= 256) {
        const int tid = int(threadIdx.y) * 32 + lane;
        for (int i = tid; i < n_q8; i += 128) {
            s_xr[i] = xr_glob[i];
        }
        __syncthreads();
        xr = s_xr;
    }

    // `ADR-044` (`P1-3`) + `ADR-046` (`P3-2`): `NR=2` 2-row register reuse + `__ldg` for
    // `DTYPE_Q8_0`, `DTYPE_Q6_K`, `DTYPE_Q5_K`, and `DTYPE_Q4_K` (`0-ULP` exact per row!)
    const bool nr2_q8 = (dtype == DTYPE_Q8_0 && xr != nullptr && (cols & 31) == 0);
    const bool nr2_kq = ((dtype == DTYPE_Q4_K || dtype == DTYPE_Q5_K || dtype == DTYPE_Q6_K)
                         && xr != nullptr && (cols & 255) == 0);
    if (nr2_q8 || nr2_kq) {
        const int row0 = int(blockIdx.x) * 8 + int(threadIdx.y) * 2;
        if (row0 >= rows) return;
        const bool has_r1 = (row0 + 1 < rows);

        const uint32_t exp_id = top_ids[ts_idx];
        if (exp_id == 0xFFFFFFFFu) {
            if (lane == 0) {
                out[ts_idx * rows + row0] = 0.0f;
                if (has_r1) out[ts_idx * rows + row0 + 1] = 0.0f;
            }
            return;
        }
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - int(exp_id));
        const uint8_t* exp_base = (c_slot >= 0 && opt_vram_cache != nullptr)
            ? (opt_vram_cache + size_t(c_slot) * expert_stride_bytes)
            : ((opt_decode_stage_buf != nullptr && decode_stage_cap_bytes > 0)
                ? (opt_decode_stage_buf + (3u * ts_idx + ((x_mode == 0) ? 1u : 2u)) * decode_stage_cap_bytes)
                : (w_exps + size_t(-1 - c_slot) * expert_stride_bytes));
        const uint8_t* w_raw0 = exp_base + size_t(row0) * row_bytes;
        const uint8_t* w_raw1 = has_r1 ? (exp_base + size_t(row0 + 1) * row_bytes) : nullptr;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (nr2_q8) {
            const BlockQ8_0* wr0 = reinterpret_cast<const BlockQ8_0*>(w_raw0);
            const BlockQ8_0* wr1 = reinterpret_cast<const BlockQ8_0*>(w_raw1);
            const int iqs = 2 * (lane & 3);
            for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
                const BlockQ8_1& xb = xr[kbx];
                const float x_d = __low2float(xb.ds);
                const int x0 = reinterpret_cast<const int*>(xb.qs)[iqs];
                const int x1 = reinterpret_cast<const int*>(xb.qs)[iqs + 1];

                const BlockQ8_0& wb0 = wr0[kbx];
                int s0 = dp4a_i8(load_i32_2b(wb0.qs + 4 * iqs), x0, 0);
                s0 = dp4a_i8(load_i32_2b(wb0.qs + 4 * (iqs + 1)), x1, s0);
                acc0 += __half2float(__ldg(&wb0.d)) * x_d * float(s0);

                if (has_r1) {
                    const BlockQ8_0& wb1 = wr1[kbx];
                    int s1 = dp4a_i8(load_i32_2b(wb1.qs + 4 * iqs), x0, 0);
                    s1 = dp4a_i8(load_i32_2b(wb1.qs + 4 * (iqs + 1)), x1, s1);
                    acc1 += __half2float(__ldg(&wb1.d)) * x_d * float(s1);
                }
            }
        } else if (dtype == DTYPE_Q6_K) {
            const BlockQ6K* wr0 = reinterpret_cast<const BlockQ6K*>(w_raw0);
            const BlockQ6K* wr1 = reinterpret_cast<const BlockQ6K*>(w_raw1);
            const int n_sb = cols >> 8;
            const int half128 = lane >> 4;
            const int sub_pair = (lane >> 3) & 1;
            const int q_idx = lane & 7;
            const int sc_half = q_idx >> 2;
            const int quad_a = sub_pair;
            const int quad_b = sub_pair + 2;
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockQ8_1& xba = xr[sb * 8 + half128 * 4 + quad_a];
                const BlockQ8_1& xbb = xr[sb * 8 + half128 * 4 + quad_b];
                const int xa = reinterpret_cast<const int*>(xba.qs)[q_idx];
                const int xb = reinterpret_cast<const int*>(xbb.qs)[q_idx];
                const float xda = __low2float(xba.ds);
                const float xdb = __low2float(xbb.ds);

                {
                    const BlockQ6K& blk = wr0[sb];
                    const float d = __half2float(__ldg(&blk.d));
                    const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
                    const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
                    const int8_t* sc_ptr = blk.scales + half128 * 8;
                    const int qa = (((ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                    const int qb = ((((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                    const int dota = dp4a_i8(qa, xa, 0);
                    const int dotb = dp4a_i8(qb, xb, 0);
                    acc0 += d * (float(__ldg(&sc_ptr[sc_half + 2 * quad_a])) * xda * float(dota)
                               + float(__ldg(&sc_ptr[sc_half + 2 * quad_b])) * xdb * float(dotb));
                }
                if (has_r1) {
                    const BlockQ6K& blk = wr1[sb];
                    const float d = __half2float(__ldg(&blk.d));
                    const int ql4 = load_i32_2b(blk.ql + half128 * 64 + sub_pair * 32 + q_idx * 4);
                    const int qh4 = load_i32_2b(blk.qh + half128 * 32 + q_idx * 4);
                    const int8_t* sc_ptr = blk.scales + half128 * 8;
                    const int qa = (((ql4 & 0x0F0F0F0F) | (((qh4 >> (2 * quad_a)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                    const int qb = ((((ql4 >> 4) & 0x0F0F0F0F) | (((qh4 >> (2 * quad_b)) & 0x03030303) << 4)) + 0x60606060) ^ 0x80808080;
                    const int dota = dp4a_i8(qa, xa, 0);
                    const int dotb = dp4a_i8(qb, xb, 0);
                    acc1 += d * (float(__ldg(&sc_ptr[sc_half + 2 * quad_a])) * xda * float(dota)
                               + float(__ldg(&sc_ptr[sc_half + 2 * quad_b])) * xdb * float(dotb));
                }
            }
        } else if (dtype == DTYPE_Q5_K) {
            const BlockQ5K* wr0 = reinterpret_cast<const BlockQ5K*>(w_raw0);
            const BlockQ5K* wr1 = reinterpret_cast<const BlockQ5K*>(w_raw1);
            const int n_sb = cols >> 8;
            const int chunk64 = lane >> 3;
            const int q_idx = lane & 7;
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockQ8_1& xb0 = xr[sb * 8 + 2 * chunk64 + 0];
                const BlockQ8_1& xb1 = xr[sb * 8 + 2 * chunk64 + 1];
                const int x0 = reinterpret_cast<const int*>(xb0.qs)[q_idx];
                const int x1 = reinterpret_cast<const int*>(xb1.qs)[q_idx];
                const float2 ds0 = __half22float2(xb0.ds);
                const float2 ds1 = __half22float2(xb1.ds);

                {
                    const BlockQ5K& blk = wr0[sb];
                    float2 dm;
                    uint8_t sc0, m0, sc1, m1;
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    const int qh = __ldg(&reinterpret_cast<const int*>(blk.qh)[q_idx]);
                    const int q0 = (pk & 0x0F0F0F0F) | (((qh >> (2 * chunk64)) & 0x01010101) << 4);
                    const int q1 = ((pk >> 4) & 0x0F0F0F0F) | (((qh >> (2 * chunk64 + 1)) & 0x01010101) << 4);
                    const int d0 = dp4a_i8(q0, x0, 0);
                    const int d1 = dp4a_i8(q1, x1, 0);
                    float term = dm.x * (float(sc0) * ds0.x * float(d0) + float(sc1) * ds1.x * float(d1));
                    if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
                    acc0 += term;
                }
                if (has_r1) {
                    const BlockQ5K& blk = wr1[sb];
                    float2 dm;
                    uint8_t sc0, m0, sc1, m1;
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    const int qh = __ldg(&reinterpret_cast<const int*>(blk.qh)[q_idx]);
                    const int q0 = (pk & 0x0F0F0F0F) | (((qh >> (2 * chunk64)) & 0x01010101) << 4);
                    const int q1 = ((pk >> 4) & 0x0F0F0F0F) | (((qh >> (2 * chunk64 + 1)) & 0x01010101) << 4);
                    const int d0 = dp4a_i8(q0, x0, 0);
                    const int d1 = dp4a_i8(q1, x1, 0);
                    float term = dm.x * (float(sc0) * ds0.x * float(d0) + float(sc1) * ds1.x * float(d1));
                    if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
                    acc1 += term;
                }
            }
        } else {
            // DTYPE_Q4_K
            const BlockQ4K* wr0 = reinterpret_cast<const BlockQ4K*>(w_raw0);
            const BlockQ4K* wr1 = reinterpret_cast<const BlockQ4K*>(w_raw1);
            const int n_sb = cols >> 8;
            const int chunk64 = lane >> 3;
            const int q_idx = lane & 7;
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockQ8_1& xb0 = xr[sb * 8 + 2 * chunk64 + 0];
                const BlockQ8_1& xb1 = xr[sb * 8 + 2 * chunk64 + 1];
                const int x0 = reinterpret_cast<const int*>(xb0.qs)[q_idx];
                const int x1 = reinterpret_cast<const int*>(xb1.qs)[q_idx];
                const float2 ds0 = __half22float2(xb0.ds);
                const float2 ds1 = __half22float2(xb1.ds);

                {
                    const BlockQ4K& blk = wr0[sb];
                    float2 dm;
                    uint8_t sc0, m0, sc1, m1;
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    const int d0 = dp4a_i8(pk & 0x0F0F0F0F, x0, 0);
                    const int d1 = dp4a_i8((pk >> 4) & 0x0F0F0F0F, x1, 0);
                    float term = dm.x * (float(sc0) * ds0.x * float(d0) + float(sc1) * ds1.x * float(d1));
                    if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
                    acc0 += term;
                }
                if (has_r1) {
                    const BlockQ4K& blk = wr1[sb];
                    float2 dm;
                    uint8_t sc0, m0, sc1, m1;
                    load_q4k_dm_scales(&blk, dm, chunk64, sc0, m0, sc1, m1);
                    const int pk = __ldg(&reinterpret_cast<const int*>(blk.qs)[chunk64 * 8 + q_idx]);
                    const int d0 = dp4a_i8(pk & 0x0F0F0F0F, x0, 0);
                    const int d1 = dp4a_i8((pk >> 4) & 0x0F0F0F0F, x1, 0);
                    float term = dm.x * (float(sc0) * ds0.x * float(d0) + float(sc1) * ds1.x * float(d1));
                    if (q_idx == 0) term -= dm.y * (float(m0) * ds0.y + float(m1) * ds1.y);
                    acc1 += term;
                }
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            const float e_sc = (exp_scales != nullptr) ? exp_scales[exp_id] : 1.0f;
            const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
            const float sc = e_sc * w_slot;
            out[ts_idx * rows + row0] = acc0 * sc;
            if (has_r1) out[ts_idx * rows + row0 + 1] = acc1 * sc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= rows) return;

    const uint32_t exp_id = top_ids[ts_idx];
    if (exp_id == 0xFFFFFFFFu) {
        if (lane == 0) out[ts_idx * rows + row] = 0.0f;
        return;
    }
    const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - int(exp_id));
    const uint8_t* exp_base = (c_slot >= 0 && opt_vram_cache != nullptr)
        ? (opt_vram_cache + size_t(c_slot) * expert_stride_bytes)
        : ((opt_decode_stage_buf != nullptr && decode_stage_cap_bytes > 0)
            ? (opt_decode_stage_buf + (3u * ts_idx + ((x_mode == 0) ? 1u : 2u)) * decode_stage_cap_bytes)
            : (w_exps + size_t(-1 - c_slot) * expert_stride_bytes));
    const uint8_t* w_row = exp_base + size_t(row) * row_bytes;
    const float* xt = (x_f32 != nullptr) ? (x_f32 + x_row_idx * cols) : nullptr;

    float acc = dot_moe_row_q8_1(w_row, xr, xt, dtype, cols, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (exp_scales != nullptr) {
            acc *= exp_scales[exp_id];
        }
        const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
        out[ts_idx * rows + row] = w_slot * acc;
    }
}

__global__ void __launch_bounds__(128, 4) moe_indexed_gemv_q8_1(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    int slot_count,
    int x_mode,
    int out_mode
) {
    moe_indexed_gemv_q8_1_impl(
        w_exps, opt_vram_cache, opt_slot_of_exp, nullptr, 0,
        xq, x_f32, top_ids, top_weights, exp_scales, out,
        dtype, rows, cols, row_bytes, expert_stride_bytes, slot_count, x_mode, out_mode
    );
}

__global__ void __launch_bounds__(128, 4) moe_indexed_gemv_q8_1_staged(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const uint8_t* __restrict__ opt_decode_stage_buf,
    size_t decode_stage_cap_bytes,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    int slot_count,
    int x_mode,
    int out_mode
) {
    moe_indexed_gemv_q8_1_impl(
        w_exps, opt_vram_cache, opt_slot_of_exp, opt_decode_stage_buf, decode_stage_cap_bytes,
        xq, x_f32, top_ids, top_weights, exp_scales, out,
        dtype, rows, cols, row_bytes, expert_stride_bytes, slot_count, x_mode, out_mode
    );
}

// `P0-3` + `P1` + `P2` + `ADR-034`: Fused dual `Gate + Up + SwiGLU / SiTU` decode/small-batch MoE kernel!
// Grid: (ceil(n_ff_exp / 4), slot_count, n_tok), Block: (32, 4, 1)
__device__ __forceinline__ void moe_indexed_dual_gu_act_impl(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ opt_vram_gate_cache,
    const uint8_t* __restrict__ opt_vram_up_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const uint8_t* __restrict__ opt_decode_stage_buf,
    size_t decode_stage_cap_bytes,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    float* __restrict__ out_act,
    int gate_dtype,
    int up_dtype,
    int n_ff_exp,
    int cols,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_stride,
    size_t up_exp_stride,
    size_t up_sub_offset_bytes,
    int slot_count,
    int act_mode,
    float situ_beta,
    float situ_lb
) {
    const int slot = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const int lane = int(threadIdx.x);

    const int n_q8 = cols >> 5;
    const BlockQ8_1* xr_glob = (xq != nullptr) ? (xq + size_t(tok) * n_q8) : nullptr;
    __shared__ BlockQ8_1 s_xr[256];
    const BlockQ8_1* xr = xr_glob;
    if (xr_glob != nullptr && (cols & 31) == 0 && n_q8 <= 256) {
        const int tid = int(threadIdx.y) * 32 + lane;
        for (int i = tid; i < n_q8; i += 128) {
            s_xr[i] = xr_glob[i];
        }
        __syncthreads();
        xr = s_xr;
    }

    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_ff_exp) return;

    const size_t ts_idx = size_t(tok) * slot_count + slot;
    const uint32_t exp_id = top_ids[ts_idx];
    if (exp_id == 0xFFFFFFFFu) return;
    const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - int(exp_id));
    const bool use_stage = (c_slot < 0 && opt_decode_stage_buf != nullptr && decode_stage_cap_bytes > 0);
    const bool fused_gu = (up_sub_offset_bytes > 0);
    const uint8_t* wg_base = (c_slot >= 0 && opt_vram_gate_cache != nullptr)
        ? (opt_vram_gate_cache + size_t(c_slot) * gate_exp_stride)
        : (use_stage
            ? (opt_decode_stage_buf + (3u * ts_idx + (fused_gu ? 1u : 0u)) * decode_stage_cap_bytes)
            : (w_gate_exps + size_t(-1 - c_slot) * gate_exp_stride));
    const uint8_t* wu_base = (c_slot >= 0 && opt_vram_up_cache != nullptr)
        ? (opt_vram_up_cache + size_t(c_slot) * up_exp_stride + up_sub_offset_bytes)
        : (use_stage
            ? (opt_decode_stage_buf + (3u * ts_idx + 1u) * decode_stage_cap_bytes + up_sub_offset_bytes)
            : (w_up_exps + size_t(-1 - c_slot) * up_exp_stride + up_sub_offset_bytes));
    const uint8_t* wg_row = wg_base + size_t(row) * gate_row_bytes;
    const uint8_t* wu_row = wu_base + size_t(row) * up_row_bytes;
    const float* xt = (x_f32 != nullptr) ? (x_f32 + size_t(tok) * cols) : nullptr;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // `ADR-044` v2: `NR=1` (`128` CTAs for `n_ff_exp=512`, full `sm_75` warp occupancy) + `__ldg` for `DTYPE_Q8_0`
    if (gate_dtype == DTYPE_Q8_0 && up_dtype == DTYPE_Q8_0 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ8_0* wgr = reinterpret_cast<const BlockQ8_0*>(wg_row);
        const BlockQ8_0* wur = reinterpret_cast<const BlockQ8_0*>(wu_row);
        const int iqs = 2 * (lane & 3);
        for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
            const BlockQ8_1& xb = xr[kbx];
            const float x_d = __low2float(xb.ds);
            const int x0 = reinterpret_cast<const int*>(xb.qs)[iqs];
            const int x1 = reinterpret_cast<const int*>(xb.qs)[iqs + 1];

            const BlockQ8_0& wgb = wgr[kbx];
            int sg = dp4a_i8(load_i32_2b(wgb.qs + 4 * iqs), x0, 0);
            sg = dp4a_i8(load_i32_2b(wgb.qs + 4 * (iqs + 1)), x1, sg);
            acc_g += __half2float(__ldg(&wgb.d)) * x_d * float(sg);

            const BlockQ8_0& wub = wur[kbx];
            int su = dp4a_i8(load_i32_2b(wub.qs + 4 * iqs), x0, 0);
            su = dp4a_i8(load_i32_2b(wub.qs + 4 * (iqs + 1)), x1, su);
            acc_u += __half2float(__ldg(&wub.d)) * x_d * float(su);
        }
    } else if (gate_dtype == DTYPE_Q4_0 && up_dtype == DTYPE_Q4_0 && xr != nullptr && (cols & 31) == 0) {
        const BlockQ4_0* wgr = reinterpret_cast<const BlockQ4_0*>(wg_row);
        const BlockQ4_0* wur = reinterpret_cast<const BlockQ4_0*>(wu_row);
        const int sub = lane & 3;
        for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
            const BlockQ8_1& xb = xr[kbx];
            const float2 x_ds = __half22float2(xb.ds);
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            const int x_lo = xqs[sub];
            const int x_hi = xqs[4 + sub];

            const BlockQ4_0& wgb = wgr[kbx];
            const int vg = load_i32_2b(wgb.qs + 4 * sub);
            int sg = dp4a_i8(vg & 0x0f0f0f0f, x_lo, 0);
            sg = dp4a_i8((vg >> 4) & 0x0f0f0f0f, x_hi, sg);
            acc_g += __half2float(wgb.d) * (x_ds.x * float(sg) - (sub == 0 ? 8.0f * x_ds.y : 0.0f));

            const BlockQ4_0& wub = wur[kbx];
            const int vu = load_i32_2b(wub.qs + 4 * sub);
            int su = dp4a_i8(vu & 0x0f0f0f0f, x_lo, 0);
            su = dp4a_i8((vu >> 4) & 0x0f0f0f0f, x_hi, su);
            acc_u += __half2float(wub.d) * (x_ds.x * float(su) - (sub == 0 ? 8.0f * x_ds.y : 0.0f));
        }
    } else if (gate_dtype == DTYPE_Q2_0 && up_dtype == DTYPE_Q2_0 && xr != nullptr && (cols & 63) == 0) {
        const BlockQ2_0* wgr = reinterpret_cast<const BlockQ2_0*>(wg_row);
        const BlockQ2_0* wur = reinterpret_cast<const BlockQ2_0*>(wu_row);
        const int n_b64 = cols >> 6;
        const int sub = lane & 3;
        const int q8_half = sub >> 1;
        const int q8_quad = (sub & 1) * 4;
        for (int b64 = lane >> 2; b64 < n_b64; b64 += 8) {
            const BlockQ8_1& xb = xr[2 * b64 + q8_half];
            const float x_d = __low2float(xb.ds);
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            const int x0 = xqs[0], x1 = xqs[1], x2 = xqs[2], x3 = xqs[3];

            const BlockQ2_0& wgb = wgr[b64];
            const uint32_t rg = uint32_t(load_i32_2b(wgb.qs + 4 * sub));
            int sg = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t(rg & 0xFFu)), x0, 0);
            sg = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((rg >> 8) & 0xFFu)), x1, sg);
            sg = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((rg >> 16) & 0xFFu)), x2, sg);
            sg = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((rg >> 24) & 0xFFu)), x3, sg);
            acc_g += __half2float(wgb.d) * x_d * float(sg);

            const BlockQ2_0& wub = wur[b64];
            const uint32_t ru = uint32_t(load_i32_2b(wub.qs + 4 * sub));
            int su = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t(ru & 0xFFu)), x0, 0);
            su = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((ru >> 8) & 0xFFu)), x1, su);
            su = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((ru >> 16) & 0xFFu)), x2, su);
            su = dp4a_i8(unpack_q2_0_byte_s8x4(uint8_t((ru >> 24) & 0xFFu)), x3, su);
            acc_u += __half2float(wub.d) * x_d * float(su);
        }
    } else if (gate_dtype == DTYPE_NVFP4 && up_dtype == DTYPE_NVFP4 && xr != nullptr && (cols & 63) == 0) {
        const BlockNvFp4* wgr = reinterpret_cast<const BlockNvFp4*>(wg_row);
        const BlockNvFp4* wur = reinterpret_cast<const BlockNvFp4*>(wu_row);
        const bool aligned_g = (reinterpret_cast<uintptr_t>(wg_row) & 3u) == 0u;
        const bool aligned_u = (reinterpret_cast<uintptr_t>(wu_row) & 3u) == 0u;
        const int n_b64 = cols >> 6;
        const int sub = lane & 3;
        const int q8_half = sub >> 1;
        const int q8_quad = (sub & 1) * 4;
        for (int b64 = lane >> 2; b64 < n_b64; b64 += 8) {
            const BlockQ8_1& xb = xr[2 * b64 + q8_half];
            const float x_d = __low2float(xb.ds);
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + q8_quad;
            const int x0 = xqs[0], x1 = xqs[1], x2 = xqs[2], x3 = xqs[3];

            const BlockNvFp4& wgb = wgr[b64];
            const uint8_t* qpg = wgb.qs + sub * 8;
            const uint32_t qg0 = aligned_g ? reinterpret_cast<const uint32_t*>(qpg)[0] : uint32_t(load_i32_2b(qpg));
            const uint32_t qg1 = aligned_g ? reinterpret_cast<const uint32_t*>(qpg)[1] : uint32_t(load_i32_2b(qpg + 4));
            uint32_t g_lo0, g_hi0, g_lo1, g_hi1;
            unpack_nvfp4_8_s8x4(qg0, g_lo0, g_hi0);
            unpack_nvfp4_8_s8x4(qg1, g_lo1, g_hi1);
            int sg = dp4a_i8(int(g_lo0), x0, 0);
            sg = dp4a_i8(int(g_lo1), x1, sg);
            sg = dp4a_i8(int(g_hi0), x2, sg);
            sg = dp4a_i8(int(g_hi1), x3, sg);
            acc_g += decode_ue4m3_f32(wgb.d[sub]) * x_d * float(sg);

            const BlockNvFp4& wub = wur[b64];
            const uint8_t* qpu = wub.qs + sub * 8;
            const uint32_t qu0 = aligned_u ? reinterpret_cast<const uint32_t*>(qpu)[0] : uint32_t(load_i32_2b(qpu));
            const uint32_t qu1 = aligned_u ? reinterpret_cast<const uint32_t*>(qpu)[1] : uint32_t(load_i32_2b(qpu + 4));
            uint32_t u_lo0, u_hi0, u_lo1, u_hi1;
            unpack_nvfp4_8_s8x4(qu0, u_lo0, u_hi0);
            unpack_nvfp4_8_s8x4(qu1, u_lo1, u_hi1);
            int su = dp4a_i8(int(u_lo0), x0, 0);
            su = dp4a_i8(int(u_lo1), x1, su);
            su = dp4a_i8(int(u_hi0), x2, su);
            su = dp4a_i8(int(u_hi1), x3, su);
            acc_u += decode_ue4m3_f32(wub.d[sub]) * x_d * float(su);
        }
    } else if ((gate_dtype == DTYPE_Q4_K || gate_dtype == DTYPE_Q5_K)
            && (up_dtype == DTYPE_Q4_K || up_dtype == DTYPE_Q5_K)
            && xr != nullptr
            && (cols & 255) == 0) {
        const BlockQ4K* wgr4 = reinterpret_cast<const BlockQ4K*>(wg_row);
        const BlockQ5K* wgr5 = reinterpret_cast<const BlockQ5K*>(wg_row);
        const BlockQ4K* wur4 = reinterpret_cast<const BlockQ4K*>(wu_row);
        const BlockQ5K* wur5 = reinterpret_cast<const BlockQ5K*>(wu_row);
        const int n_sb = cols >> 8;
        const int chunk64 = lane >> 3;
        const int q_idx = lane & 7;
#pragma unroll 2
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ8_1& xb0 = xr[sb * 8 + 2 * chunk64 + 0];
            const BlockQ8_1& xb1 = xr[sb * 8 + 2 * chunk64 + 1];
            const int x0 = reinterpret_cast<const int*>(xb0.qs)[q_idx];
            const int x1 = reinterpret_cast<const int*>(xb1.qs)[q_idx];
            const float2 ds0 = __half22float2(xb0.ds);
            const float2 ds1 = __half22float2(xb1.ds);

            float2 dmg;
            uint8_t gsc0, gm0, gsc1, gm1;
            int gq0, gq1;
            if (gate_dtype == DTYPE_Q4_K) {
                const BlockQ4K& gb = wgr4[sb];
                load_q4k_dm_scales(&gb, dmg, chunk64, gsc0, gm0, gsc1, gm1);
                const int gp = __ldg(&reinterpret_cast<const int*>(gb.qs)[chunk64 * 8 + q_idx]);
                gq0 = gp & 0x0F0F0F0F;
                gq1 = (gp >> 4) & 0x0F0F0F0F;
            } else {
                const BlockQ5K& gb = wgr5[sb];
                load_q4k_dm_scales(&gb, dmg, chunk64, gsc0, gm0, gsc1, gm1);
                const int gp = __ldg(&reinterpret_cast<const int*>(gb.qs)[chunk64 * 8 + q_idx]);
                const int gqh = __ldg(&reinterpret_cast<const int*>(gb.qh)[q_idx]);
                gq0 = (gp & 0x0F0F0F0F) | (((gqh >> (2 * chunk64)) & 0x01010101) << 4);
                gq1 = ((gp >> 4) & 0x0F0F0F0F) | (((gqh >> (2 * chunk64 + 1)) & 0x01010101) << 4);
            }
            const int gd0 = dp4a_i8(gq0, x0, 0);
            const int gd1 = dp4a_i8(gq1, x1, 0);
            float tg = dmg.x * (float(gsc0) * ds0.x * float(gd0) + float(gsc1) * ds1.x * float(gd1));
            if (q_idx == 0) tg -= dmg.y * (float(gm0) * ds0.y + float(gm1) * ds1.y);
            acc_g += tg;

            float2 dmu;
            uint8_t usc0, um0, usc1, um1;
            int uq0, uq1;
            if (up_dtype == DTYPE_Q4_K) {
                const BlockQ4K& ub = wur4[sb];
                load_q4k_dm_scales(&ub, dmu, chunk64, usc0, um0, usc1, um1);
                const int upk = __ldg(&reinterpret_cast<const int*>(ub.qs)[chunk64 * 8 + q_idx]);
                uq0 = upk & 0x0F0F0F0F;
                uq1 = (upk >> 4) & 0x0F0F0F0F;
            } else {
                const BlockQ5K& ub = wur5[sb];
                load_q4k_dm_scales(&ub, dmu, chunk64, usc0, um0, usc1, um1);
                const int upk = __ldg(&reinterpret_cast<const int*>(ub.qs)[chunk64 * 8 + q_idx]);
                const int uqh = __ldg(&reinterpret_cast<const int*>(ub.qh)[q_idx]);
                uq0 = (upk & 0x0F0F0F0F) | (((uqh >> (2 * chunk64)) & 0x01010101) << 4);
                uq1 = ((upk >> 4) & 0x0F0F0F0F) | (((uqh >> (2 * chunk64 + 1)) & 0x01010101) << 4);
            }
            const int ud0 = dp4a_i8(uq0, x0, 0);
            const int ud1 = dp4a_i8(uq1, x1, 0);
            float tu = dmu.x * (float(usc0) * ds0.x * float(ud0) + float(usc1) * ds1.x * float(ud1));
            if (q_idx == 0) tu -= dmu.y * (float(um0) * ds0.y + float(um1) * ds1.y);
            acc_u += tu;
        }
    } else {
        acc_g = dot_moe_row_q8_1(wg_row, xr, xt, gate_dtype, cols, lane);
        acc_u = dot_moe_row_q8_1(wu_row, xr, xt, up_dtype, cols, lane);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (gate_scales != nullptr) acc_g *= gate_scales[exp_id];
        if (up_scales != nullptr) acc_u *= up_scales[exp_id];
        float act;
        if (act_mode == 1) {
            const float ag = situ_beta * accurate_tanh_f32(acc_g / situ_beta) / (1.0f + expf(-acc_g));
            const float au = (situ_lb > 0.0f) ? (situ_lb * accurate_tanh_f32(acc_u / situ_lb)) : acc_u;
            act = ag * au;
        } else {
            act = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        }
        out_act[ts_idx * n_ff_exp + row] = act;
    }
}

__global__ void __launch_bounds__(128, 4) moe_indexed_dual_gu_act_f32(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ opt_vram_gate_cache,
    const uint8_t* __restrict__ opt_vram_up_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    float* __restrict__ out_act,
    int gate_dtype,
    int up_dtype,
    int n_ff_exp,
    int cols,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_stride,
    size_t up_exp_stride,
    size_t up_sub_offset_bytes,
    int slot_count,
    int act_mode,
    float situ_beta,
    float situ_lb
) {
    moe_indexed_dual_gu_act_impl(
        w_gate_exps, w_up_exps, opt_vram_gate_cache, opt_vram_up_cache, opt_slot_of_exp, nullptr, 0,
        xq, x_f32, top_ids, gate_scales, up_scales, out_act,
        gate_dtype, up_dtype, n_ff_exp, cols, gate_row_bytes, up_row_bytes, gate_exp_stride, up_exp_stride,
        up_sub_offset_bytes, slot_count, act_mode, situ_beta, situ_lb
    );
}

__global__ void __launch_bounds__(128, 4) moe_indexed_dual_gu_act_staged_f32(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ opt_vram_gate_cache,
    const uint8_t* __restrict__ opt_vram_up_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const uint8_t* __restrict__ opt_decode_stage_buf,
    size_t decode_stage_cap_bytes,
    const BlockQ8_1* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    float* __restrict__ out_act,
    int gate_dtype,
    int up_dtype,
    int n_ff_exp,
    int cols,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_stride,
    size_t up_exp_stride,
    size_t up_sub_offset_bytes,
    int slot_count,
    int act_mode,
    float situ_beta,
    float situ_lb
) {
    moe_indexed_dual_gu_act_impl(
        w_gate_exps, w_up_exps, opt_vram_gate_cache, opt_vram_up_cache, opt_slot_of_exp,
        opt_decode_stage_buf, decode_stage_cap_bytes,
        xq, x_f32, top_ids, gate_scales, up_scales, out_act,
        gate_dtype, up_dtype, n_ff_exp, cols, gate_row_bytes, up_row_bytes, gate_exp_stride, up_exp_stride,
        up_sub_offset_bytes, slot_count, act_mode, situ_beta, situ_lb
    );
}

// `ADR-047` (`B-P2-3`): `NR=2` (`8` rows/CTA = `2` rows/warp) all-VRAM `Q8_0` dual `Gate + Up + SwiGLU/SiTU`
// decode kernel (`0-ULP` bit-exact with `moe_indexed_dual_gu_act_f32`, halves `s_xr` SMEM fills & boosts ILP on
// high-SM GPUs like Blackwell `188` SMs while leaving `sm_75` 40-SM `NR=1` untouched!).
// Grid: (ceil(n_ff_exp / 8), slot_count, n_tok), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) moe_indexed_dual_gu_act_nr2_q8_0_f32(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const BlockQ8_1* __restrict__ xq,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    float* __restrict__ out_act,
    int n_ff_exp,
    int cols,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_stride,
    size_t up_exp_stride,
    size_t up_sub_offset_bytes,
    int slot_count,
    int act_mode,
    float situ_beta,
    float situ_lb
) {
    const int slot = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    const int n_q8 = cols >> 5;
    const BlockQ8_1* xr_glob = xq + size_t(tok) * n_q8;
    __shared__ BlockQ8_1 s_xr[256];
    const BlockQ8_1* xr = xr_glob;
    if (n_q8 <= 256) {
        const int tid = warp_id * 32 + lane;
        for (int i = tid; i < n_q8; i += 128) s_xr[i] = xr_glob[i];
        __syncthreads();
        xr = s_xr;
    }

    const int r0 = int(blockIdx.x) * 8 + warp_id;
    const int r1 = r0 + 4;
    if (r0 >= n_ff_exp) return;

    const size_t ts_idx = size_t(tok) * slot_count + slot;
    const uint32_t exp_id = top_ids[ts_idx];
    if (exp_id == 0xFFFFFFFFu) return;

    const uint8_t* wg_base = w_gate_exps + size_t(exp_id) * gate_exp_stride;
    const uint8_t* wu_base = w_up_exps + size_t(exp_id) * up_exp_stride + up_sub_offset_bytes;
    const BlockQ8_0* wgr0 = reinterpret_cast<const BlockQ8_0*>(wg_base + size_t(r0) * gate_row_bytes);
    const BlockQ8_0* wur0 = reinterpret_cast<const BlockQ8_0*>(wu_base + size_t(r0) * up_row_bytes);
    const bool has_r1 = (r1 < n_ff_exp);
    const BlockQ8_0* wgr1 = has_r1 ? reinterpret_cast<const BlockQ8_0*>(wg_base + size_t(r1) * gate_row_bytes) : nullptr;
    const BlockQ8_0* wur1 = has_r1 ? reinterpret_cast<const BlockQ8_0*>(wu_base + size_t(r1) * up_row_bytes) : nullptr;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    const int iqs = 2 * (lane & 3);
    for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
        const BlockQ8_1& xb = xr[kbx];
        const float x_d = __low2float(xb.ds);
        const int x0 = reinterpret_cast<const int*>(xb.qs)[iqs];
        const int x1 = reinterpret_cast<const int*>(xb.qs)[iqs + 1];

        const BlockQ8_0& wgb0 = wgr0[kbx];
        int sg0 = dp4a_i8(load_i32_2b(wgb0.qs + 4 * iqs), x0, 0);
        sg0 = dp4a_i8(load_i32_2b(wgb0.qs + 4 * (iqs + 1)), x1, sg0);
        g0 += __half2float(__ldg(&wgb0.d)) * x_d * float(sg0);

        const BlockQ8_0& wub0 = wur0[kbx];
        int su0 = dp4a_i8(load_i32_2b(wub0.qs + 4 * iqs), x0, 0);
        su0 = dp4a_i8(load_i32_2b(wub0.qs + 4 * (iqs + 1)), x1, su0);
        u0 += __half2float(__ldg(&wub0.d)) * x_d * float(su0);

        if (has_r1) {
            const BlockQ8_0& wgb1 = wgr1[kbx];
            int sg1 = dp4a_i8(load_i32_2b(wgb1.qs + 4 * iqs), x0, 0);
            sg1 = dp4a_i8(load_i32_2b(wgb1.qs + 4 * (iqs + 1)), x1, sg1);
            g1 += __half2float(__ldg(&wgb1.d)) * x_d * float(sg1);

            const BlockQ8_0& wub1 = wur1[kbx];
            int su1 = dp4a_i8(load_i32_2b(wub1.qs + 4 * iqs), x0, 0);
            su1 = dp4a_i8(load_i32_2b(wub1.qs + 4 * (iqs + 1)), x1, su1);
            u1 += __half2float(__ldg(&wub1.d)) * x_d * float(su1);
        }
    }

    g0 = warp_reduce_sum(g0);
    u0 = warp_reduce_sum(u0);
    if (has_r1) {
        g1 = warp_reduce_sum(g1);
        u1 = warp_reduce_sum(u1);
    }
    if (lane == 0) {
        const float gs = (gate_scales != nullptr) ? gate_scales[exp_id] : 1.0f;
        const float us = (up_scales != nullptr) ? up_scales[exp_id] : 1.0f;
        g0 *= gs; u0 *= us;
        float act0;
        if (act_mode == 1) {
            const float ag = situ_beta * accurate_tanh_f32(g0 / situ_beta) / (1.0f + expf(-g0));
            const float au = (situ_lb > 0.0f) ? (situ_lb * accurate_tanh_f32(u0 / situ_lb)) : u0;
            act0 = ag * au;
        } else {
            act0 = (g0 / (1.0f + expf(-g0))) * u0;
        }
        out_act[ts_idx * n_ff_exp + r0] = act0;
        if (has_r1) {
            g1 *= gs; u1 *= us;
            float act1;
            if (act_mode == 1) {
                const float ag = situ_beta * accurate_tanh_f32(g1 / situ_beta) / (1.0f + expf(-g1));
                const float au = (situ_lb > 0.0f) ? (situ_lb * accurate_tanh_f32(u1 / situ_lb)) : u1;
                act1 = ag * au;
            } else {
                act1 = (g1 / (1.0f + expf(-g1))) * u1;
            }
            out_act[ts_idx * n_ff_exp + r1] = act1;
        }
    }
}

// `ADR-039`: Cache-aware GPU/CPU hybrid slot partitioner for single-token `DEVICEMAP` decode.
// Keeps all VRAM-cached hits (`c_slot >= 0`) plus the first `k_gpu_miss` cold misses on GPU,
// and marks remaining cold misses with `0xFFFFFFFFu` (`weight = 0.0f`) so GPU skips them cleanly
// while CPU evaluates them in parallel from host DDR.
// Grid: (1, 1, 1), Block: (32, 1, 1)
__global__ void moe_select_gpu_hybrid_slots(
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ opt_slot_of_exp,
    uint32_t* __restrict__ out_gpu_ids,
    float* __restrict__ out_gpu_weights,
    int ku,
    int k_gpu_miss
) {
    if (threadIdx.x == 0) {
        int miss_seen = 0;
        for (int s = 0; s < ku; ++s) {
            const uint32_t e = top_ids[s];
            const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[e] : (-1 - int(e));
            if (c_slot >= 0 || miss_seen < k_gpu_miss) {
                if (c_slot < 0) ++miss_seen;
                out_gpu_ids[s] = e;
                out_gpu_weights[s] = top_weights[s];
            } else {
                out_gpu_ids[s] = 0xFFFFFFFFu;
                out_gpu_weights[s] = 0.0f;
            }
        }
    }
}

// `ADR-034` + `ADR-035` + `ADR-039`: Full-SM (`Grid=(sm_count, 1, 1), Block=(256, 1, 1)`) compact
// active-miss `uint4` burst staging with split `part_mask` (`1` = `gate + up`, `2` = `down`, `3` = `all`):
// - Scans `ts = 0..rows_slots-1` (`<= 21` ints in L1), gathers ONLY actual cold misses (`exp_id != 0xFFFFFFFFu && c_slot < 0`),
//   fast-exits in ~0.3 us when `n_miss == 0`, and stripes ALL SMs across `0..n_miss` so even a
//   1-expert miss saturates 100% of PCIe read tags!
// - `part_mask = 1` runs on `main_stream`, while `part_mask = 2` (`down`, ~40% of miss bytes) runs
//   concurrently on `aux_stream` overlapped with `moe_indexed_dual_gu_act_staged` compute!
__global__ void moe_stage_decode_misses(
    const uint32_t* __restrict__ top_ids,
    const int32_t* __restrict__ opt_slot_of_exp,
    const uint8_t* __restrict__ host_g,
    size_t g_exp_bytes,
    const uint8_t* __restrict__ host_u,
    size_t u_exp_bytes,
    const uint8_t* __restrict__ host_d,
    size_t d_exp_bytes,
    uint8_t* __restrict__ stage_buf,
    size_t slot_cap_bytes,
    int rows_slots,
    int part_mask
) {
    if (stage_buf == nullptr || slot_cap_bytes == 0 || rows_slots <= 0) return;
    __shared__ int s_n_miss;
    __shared__ uint8_t miss_ts[24];
    __shared__ int miss_sh[24];

    const int part_bits = part_mask & 0xFF;
    const int host_lim = (part_mask >> 8) - 1;
    const int lim = min(rows_slots, 21);
    if (threadIdx.x < 32u) {
        const int lane = int(threadIdx.x);
        uint32_t exp_id = 0xFFFFFFFFu;
        int c_slot = 0;
        if (lane < lim) {
            exp_id = top_ids[lane];
            if (exp_id != 0xFFFFFFFFu) {
                c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - int(exp_id));
            }
        }
        const bool is_host_miss = (lane < lim)
            && (exp_id != 0xFFFFFFFFu)
            && (c_slot < 0)
            && (host_lim < 0 || (-1 - c_slot) < host_lim);
        const uint32_t mask = __ballot_sync(0xffffffffu, is_host_miss);
        if (lane == 0) {
            s_n_miss = __popc(mask);
        }
        if (is_host_miss) {
            const int rank = __popc(mask & ((1u << lane) - 1u));
            miss_ts[rank] = uint8_t(lane);
            miss_sh[rank] = -1 - c_slot;
        }
    }
    __syncthreads();
    const int n_miss = s_n_miss;
    if (n_miss == 0) return;

    const size_t gtid = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    const size_t stride = size_t(gridDim.x) * 256u;

    auto copy_all_misses = [&](const uint8_t* h_base, size_t nbytes, size_t sub_slot) {
        if (h_base == nullptr || nbytes == 0) return;
        const size_t n16 = nbytes >> 4;
        if (n16 > 0 && ((reinterpret_cast<uintptr_t>(h_base) | reinterpret_cast<uintptr_t>(stage_buf) | nbytes | slot_cap_bytes) & 15u) == 0u) {
            const size_t total16 = size_t(n_miss) * n16;
            for (size_t idx = gtid; idx < total16; idx += stride) {
                const size_t m = idx / n16;
                const size_t off16 = idx % n16;
                const uint4* s16 = reinterpret_cast<const uint4*>(h_base + size_t(miss_sh[m]) * nbytes);
                uint4* d16 = reinterpret_cast<uint4*>(stage_buf + (3u * size_t(miss_ts[m]) + sub_slot) * slot_cap_bytes);
                d16[off16] = s16[off16];
            }
            return;
        }
        for (int m = 0; m < n_miss; ++m) {
            const uint8_t* src = h_base + size_t(miss_sh[m]) * nbytes;
            uint8_t* dst = stage_buf + (3u * size_t(miss_ts[m]) + sub_slot) * slot_cap_bytes;
            const size_t n4 = nbytes >> 2;
            if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3u) == 0u) {
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
                for (size_t i = gtid; i < n4; i += stride) d4[i] = s4[i];
                for (size_t b = (n4 << 2) + gtid; b < nbytes; b += stride) dst[b] = src[b];
            } else {
                for (size_t b = gtid; b < nbytes; b += stride) dst[b] = src[b];
            }
        }
    };

    if ((part_bits & 1) != 0) {
        copy_all_misses(host_g, g_exp_bytes, 0u);
        copy_all_misses(host_u, u_exp_bytes, 1u);
    }
    if ((part_bits & 2) != 0) {
        copy_all_misses(host_d, d_exp_bytes, 2u);
    }
}

// `P2`: Capture-safe on-GPU frequency-aged hot-expert VRAM cache promoter (`0` host syncs, `0-ULP` lossless!):
// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void moe_cache_tick_promote(
    const uint32_t* __restrict__ top_ids,
    uint32_t* __restrict__ hit_counts,   // [n_expert + 1] (`hit_counts[n_expert]` = step counter)
    int32_t* __restrict__ slot_of_exp,   // [n_expert] (`-1` = host DDR, `0..cache_slots-1` = VRAM slot)
    uint32_t* __restrict__ exp_of_slot,  // [cache_slots]
    const uint8_t* __restrict__ host_g,
    uint8_t* __restrict__ vram_g,
    size_t g_exp_bytes,
    const uint8_t* __restrict__ host_u,
    uint8_t* __restrict__ vram_u,
    size_t u_exp_bytes,
    const uint8_t* __restrict__ host_d,
    uint8_t* __restrict__ vram_d,
    size_t d_exp_bytes,
    int n_ent,
    int n_expert,
    int cache_slots
) {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t s_step;
    __shared__ int s_promote_exp;
    __shared__ int s_victim_slot;

    if (tid == 0) {
        const uint32_t st = hit_counts[n_expert] + 1u;
        hit_counts[n_expert] = st;
        s_step = st;
        s_promote_exp = -1;
        s_victim_slot = -1;
    }
    __syncthreads();

    if ((s_step & 63u) == 0u) {
        for (int e = tid; e < n_expert; e += 256) {
            const uint32_t old_hc = hit_counts[e];
            // `ADR-036`: Preserve bit 30 (`0x40000000u`) on pinned `STRP` global core slots so
            // multi-hundred/multi-thousand-token generations never decay core priors to 0 or thrash!
            hit_counts[e] = ((old_hc & 0x3FFFFFFFu) >> 1) | (old_hc & 0x40000000u);
        }
        __syncthreads();
    }

    const int scan_ent = min(n_ent, 4096);
    for (int i = tid; i < scan_ent; i += 256) {
        const uint32_t e = top_ids[i];
        if (e < uint32_t(n_expert)) {
            atomicAdd(&hit_counts[e], 4u);
        }
    }
    __syncthreads();

    if (tid == 0 && cache_slots > 0) {
        int best_miss = -1;
        uint32_t best_miss_cnt = 0u;
        if (n_ent <= 16) {
            for (int i = 0; i < n_ent; ++i) {
                const uint32_t e = top_ids[i];
                if (e < uint32_t(n_expert) && slot_of_exp[e] < 0) {
                    const uint32_t c = hit_counts[e];
                    if (c > best_miss_cnt) {
                        best_miss_cnt = c;
                        best_miss = int(e);
                    }
                }
            }
        } else {
            for (int e = 0; e < n_expert; ++e) {
                if (slot_of_exp[e] < 0) {
                    const uint32_t c = hit_counts[e];
                    if (c > best_miss_cnt) {
                        best_miss_cnt = c;
                        best_miss = e;
                    }
                }
            }
        }
        if (best_miss >= 0) {
            int cold_slot = 0;
            uint32_t cold_cnt = 0xFFFFFFFFu;
            for (int s = 0; s < cache_slots; ++s) {
                const uint32_t ce = exp_of_slot[s];
                const uint32_t c = (ce < uint32_t(n_expert)) ? hit_counts[ce] : 0u;
                if (c < cold_cnt) {
                    cold_cnt = c;
                    cold_slot = s;
                }
            }
            if (best_miss_cnt >= cold_cnt + 8u) {
                const uint32_t old_e = exp_of_slot[cold_slot];
                if (old_e < uint32_t(n_expert)) {
                    slot_of_exp[old_e] = -1 - int32_t(old_e);
                }
                slot_of_exp[best_miss] = cold_slot;
                exp_of_slot[cold_slot] = uint32_t(best_miss);
                s_promote_exp = best_miss;
                s_victim_slot = cold_slot;
            }
        }
    }
    __syncthreads();

    const int pe = s_promote_exp;
    const int vs = s_victim_slot;
    if (pe < 0 || vs < 0) return;

    auto copy_blob = [&](const uint8_t* src_base, uint8_t* dst_base, size_t nbytes) {
        if (src_base == nullptr || dst_base == nullptr || nbytes == 0) return;
        const uint8_t* src = src_base + size_t(pe) * nbytes;
        uint8_t* dst = dst_base + size_t(vs) * nbytes;
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | nbytes) & 15u) == 0u) {
            const size_t n_u128 = nbytes >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint4* d16 = reinterpret_cast<uint4*>(dst);
            for (size_t i = size_t(tid); i < n_u128; i += 256) {
                d16[i] = s16[i];
            }
            return;
        }
        const size_t n_u32 = nbytes >> 2;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        for (size_t i = size_t(tid); i < n_u32; i += 256) {
            d32[i] = s32[i];
        }
        for (size_t b = (n_u32 << 2) + size_t(tid); b < nbytes; b += 256) {
            dst[b] = src[b];
        }
    };
    copy_blob(host_g, vram_g, g_exp_bytes);
    copy_blob(host_u, vram_u, u_exp_bytes);
    copy_blob(host_d, vram_d, d_exp_bytes);
}

// `ADR-032` + `ADR-034` + `ADR-035`: Capture-safe two-stage compact complementary VRAM <-> Host Pinned Pool swap
// with **Zipf-Protected Hysteresis** (`0` 1-off Zipf thrashing + fast recurrent topic/code promotion, `0-ULP` lossless!):
// - Because our compact host pool is complementary (`56 GiB` cold + `27 GiB` hot), swapping writes `D2H` back over PCIe;
//   1-off Zipf tail flukes stay read-only staged (`moe_stage_decode_misses`), while genuinely recurrent experts
//   (`>= 4` hits in decode or `>= 7` hits in prefill) promote cleanly into the nimble tail `12%` working-set slots!
__global__ void moe_cache_tick_decide(
    const uint32_t* __restrict__ top_ids,
    uint32_t* __restrict__ hit_counts,        // [n_expert + 1] (`hit_counts[n_expert]` = step counter)
    int32_t* __restrict__ slot_of_exp,        // [n_expert]
    uint32_t* __restrict__ exp_of_vram_slot,  // [cache_slots]
    uint32_t* __restrict__ exp_of_host_slot,  // [host_slots]
    int32_t* __restrict__ swap_cmd,           // [64]: up to 32 `{host_slot, vram_slot}` pairs (`-1` terminated)
    int n_ent,
    int n_expert,
    int cache_slots,
    int host_slots
) {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t s_step;
    if (tid < 64) {
        swap_cmd[tid] = -1;
    }
    if (tid == 0) {
        const uint32_t st = hit_counts[n_expert] + 1u;
        hit_counts[n_expert] = st;
        s_step = st;
    }
    __syncthreads();

    if ((s_step & 63u) == 0u) {
        for (int e = tid; e < n_expert; e += 256) {
            const uint32_t old_hc = hit_counts[e];
            // `ADR-036`: Preserve bit 30 (`0x40000000u`) on pinned `STRP` global core slots so
            // multi-hundred/multi-thousand-token generations never decay core priors to 0 or thrash!
            hit_counts[e] = ((old_hc & 0x3FFFFFFFu) >> 1) | (old_hc & 0x40000000u);
        }
        __syncthreads();
    }

    const int scan_ent = min(n_ent, 8192);
    for (int i = tid; i < scan_ent; i += 256) {
        const uint32_t e = top_ids[i];
        if (e < uint32_t(n_expert)) {
            atomicAdd(&hit_counts[e], 4u);
        }
    }
    __syncthreads();

    if (cache_slots <= 0 || host_slots <= 0 || n_ent <= 0) return;

    const bool is_prefill = (n_ent >= 64);
    if (!is_prefill && (s_step & 1u) != 0u) {
        return;
    }

    if (tid == 0) {
        const int max_swaps = is_prefill ? min(20, min(cache_slots, host_slots)) : 1;
        int n_swaps = 0;

        for (int p = 0; p < max_swaps; ++p) {
            int best_miss = -1;
            uint32_t best_miss_cnt = 0u;
            if (is_prefill) {
                for (int e = 0; e < n_expert; ++e) {
                    const int se = slot_of_exp[e];
                    if (se < 0 && (-1 - se) < host_slots) {
                        const uint32_t c = hit_counts[e];
                        if (c > best_miss_cnt) {
                            best_miss_cnt = c;
                            best_miss = e;
                        }
                    }
                }
            } else {
                const int check_ent = min(n_ent, 24);
                for (int i = 0; i < check_ent; ++i) {
                    const uint32_t e = top_ids[i];
                    if (e < uint32_t(n_expert)) {
                        const int se = slot_of_exp[e];
                        if (se < 0 && (-1 - se) < host_slots) {
                            const uint32_t c = hit_counts[e];
                            if (c > best_miss_cnt) {
                                best_miss_cnt = c;
                                best_miss = int(e);
                            }
                        }
                    }
                }
            }
            if (best_miss < 0) break;

            int cold_slot = 0;
            uint32_t cold_cnt = 0xFFFFFFFFu;
            for (int s = 0; s < cache_slots; ++s) {
                const uint32_t ce = exp_of_vram_slot[s];
                const uint32_t c = (ce < uint32_t(n_expert)) ? hit_counts[ce] : 0u;
                if (c < cold_cnt) {
                    cold_cnt = c;
                    cold_slot = s;
                }
            }

            const uint32_t hyst = is_prefill ? 16u : 12u;
            if (best_miss_cnt < cold_cnt + hyst) break;

            const int s_h = -1 - slot_of_exp[best_miss];
            const uint32_t old_e = exp_of_vram_slot[cold_slot];
            if (s_h < 0 || s_h >= host_slots || old_e >= uint32_t(n_expert)) break;

            slot_of_exp[best_miss] = cold_slot;
            slot_of_exp[old_e] = -1 - s_h;
            exp_of_vram_slot[cold_slot] = uint32_t(best_miss);
            exp_of_host_slot[s_h] = old_e;
            // Prevent evicting or re-selecting swapped slots within the same prefill call (`0` aliasing!).
            hit_counts[best_miss] = max(best_miss_cnt, cold_cnt + 32u);
            hit_counts[old_e] = 0u;
            swap_cmd[2 * n_swaps] = s_h;
            swap_cmd[2 * n_swaps + 1] = cold_slot;
            ++n_swaps;
        }
    }
}

__device__ __forceinline__ void swap_expert_blob_full_duplex(
    uint8_t* h_base,
    uint8_t* v_base,
    int s_h,
    int s_v,
    size_t nbytes,
    size_t gtid,
    size_t stride
) {
    if (h_base == nullptr || v_base == nullptr || nbytes == 0) return;
    uint8_t* h = h_base + size_t(s_h) * nbytes;
    uint8_t* v = v_base + size_t(s_v) * nbytes;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(h) | reinterpret_cast<uintptr_t>(v);
    if ((align_mask & 15u) == 0u) {
        const size_t n_u128 = nbytes >> 4;
        uint4* h16 = reinterpret_cast<uint4*>(h);
        uint4* v16 = reinterpret_cast<uint4*>(v);
        for (size_t i = gtid; i < n_u128; i += stride) {
            const uint4 hv = h16[i];
            const uint4 vv = v16[i];
            v16[i] = hv;
            h16[i] = vv;
        }
        for (size_t b = (n_u128 << 4) + gtid; b < nbytes; b += stride) {
            const uint8_t hb = h[b];
            const uint8_t vb = v[b];
            v[b] = hb;
            h[b] = vb;
        }
    } else if ((align_mask & 3u) == 0u) {
        const size_t n_u32 = nbytes >> 2;
        uint32_t* h32 = reinterpret_cast<uint32_t*>(h);
        uint32_t* v32 = reinterpret_cast<uint32_t*>(v);
        for (size_t i = gtid; i < n_u32; i += stride) {
            const uint32_t hv = h32[i];
            const uint32_t vv = v32[i];
            v32[i] = hv;
            h32[i] = vv;
        }
        for (size_t b = (n_u32 << 2) + gtid; b < nbytes; b += stride) {
            const uint8_t hb = h[b];
            const uint8_t vb = v[b];
            v[b] = hb;
            h[b] = vb;
        }
    } else {
        for (size_t b = gtid; b < nbytes; b += stride) {
            const uint8_t hb = h[b];
            const uint8_t vb = v[b];
            v[b] = hb;
            h[b] = vb;
        }
    }
}

// Stage 2 (`Grid=(32,1,1), Block=(256,1,1)` = 8,192 threads across 32 SMs):
// Fast-exits in ~0.5 us when `swap_cmd[0] < 0`; otherwise swaps `host[s_h] <-> vram[s_v]`
// across full-duplex PCIe (`uint4` 16B H2D + D2H simultaneously, ~55 us for 3.15 MiB on PCIe Gen5 x16!).
__global__ void moe_cache_exec_swap(
    const int32_t* __restrict__ swap_cmd,
    uint8_t* __restrict__ host_g,
    uint8_t* __restrict__ vram_g,
    size_t g_exp_bytes,
    uint8_t* __restrict__ host_u,
    uint8_t* __restrict__ vram_u,
    size_t u_exp_bytes,
    uint8_t* __restrict__ host_d,
    uint8_t* __restrict__ vram_d,
    size_t d_exp_bytes
) {
    if (swap_cmd[0] < 0) return;
    const size_t gtid = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    const size_t stride = size_t(gridDim.x) * 256u;
    for (int p = 0; p < 32; ++p) {
        const int s_h = swap_cmd[2 * p];
        const int s_v = swap_cmd[2 * p + 1];
        if (s_h < 0 || s_v < 0) break;
        swap_expert_blob_full_duplex(host_g, vram_g, s_h, s_v, g_exp_bytes, gtid, stride);
        swap_expert_blob_full_duplex(host_u, vram_u, s_h, s_v, u_exp_bytes, gtid, stride);
        swap_expert_blob_full_duplex(host_d, vram_d, s_h, s_v, d_exp_bytes, gtid, stride);
    }
}

// `P0-2` + `ADR-044`: Deterministic on-GPU expert bucket builder (`n_expert <= 512`) with adaptive `tile_n` (`8` or `16`).
__device__ __forceinline__ void moe_build_expert_buckets_tiled_impl(
    const uint32_t* __restrict__ top_ids,
    uint32_t* __restrict__ exp_offs,
    uint32_t* __restrict__ tile_offs,
    uint32_t* __restrict__ sorted_ts,
    int n_ent,
    int n_expert,
    int tile_n
) {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t s_counts[513];
    __shared__ uint32_t s_cursor[512];

    for (int e = tid; e <= n_expert; e += 256) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < n_ent; i += 256) {
        const uint32_t e = top_ids[i];
        if (e < uint32_t(n_expert)) {
            atomicAdd(&s_counts[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t tn = uint32_t(max(tile_n, 1));
        uint32_t cur_off = 0u;
        uint32_t cur_tile = 0u;
        for (int e = 0; e < n_expert; ++e) {
            const uint32_t cnt = s_counts[e];
            exp_offs[e] = cur_off;
            tile_offs[e] = cur_tile;
            s_cursor[e] = cur_off;
            cur_off += cnt;
            cur_tile += (cnt + tn - 1u) / tn;
        }
        exp_offs[n_expert] = cur_off;
        tile_offs[n_expert] = cur_tile;

        for (int i = 0; i < n_ent; ++i) {
            const uint32_t e = top_ids[i];
            if (e < uint32_t(n_expert)) {
                sorted_ts[s_cursor[e]++] = uint32_t(i);
            }
        }
    }
}

// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void moe_build_expert_buckets_u32(
    const uint32_t* __restrict__ top_ids,
    uint32_t* __restrict__ exp_offs,
    uint32_t* __restrict__ tile_offs,
    uint32_t* __restrict__ sorted_ts,
    int n_ent,
    int n_expert
) {
    moe_build_expert_buckets_tiled_impl(top_ids, exp_offs, tile_offs, sorted_ts, n_ent, n_expert, 16);
}

// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void moe_build_expert_buckets_tiled_u32(
    const uint32_t* __restrict__ top_ids,
    uint32_t* __restrict__ exp_offs,
    uint32_t* __restrict__ tile_offs,
    uint32_t* __restrict__ sorted_ts,
    int n_ent,
    int n_expert,
    int tile_n
) {
    moe_build_expert_buckets_tiled_impl(top_ids, exp_offs, tile_offs, sorted_ts, n_ent, n_expert, tile_n);
}

// `ADR-032` (`P2`): Collects active cold experts (`exp_offs[e+1] > exp_offs[e]` and `slot_of_exp[e] < 0`)
// into `miss_exp_ids[0..*out_n_miss]` and records `stage_slot_of_exp[e] = rank` (`-1` otherwise)
// for 64-expert L2/VRAM wave-staged prefill (`0` host syncs, `0-ULP` bit-exact!).
// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void moe_build_active_miss_list(
    const uint32_t* __restrict__ exp_offs,
    const int32_t* __restrict__ opt_slot_of_exp,
    uint32_t* __restrict__ miss_exp_ids,
    int32_t* __restrict__ stage_slot_of_exp,
    uint32_t* __restrict__ out_n_miss,
    int n_expert
) {
    if (threadIdx.x == 0) {
        uint32_t n_miss = 0u;
        for (int e = 0; e < n_expert; ++e) {
            const bool active = exp_offs[e + 1] > exp_offs[e];
            const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[e] : (-1 - e);
            if (active && c_slot < 0) {
                stage_slot_of_exp[e] = int32_t(n_miss);
                miss_exp_ids[n_miss] = uint32_t(e);
                ++n_miss;
            } else {
                stage_slot_of_exp[e] = -1;
            }
        }
        *out_n_miss = n_miss;
    }
}

// `ADR-032` (`P2`) + `ADR-037`: Coalesced 16B `uint4` H2D wave staging of up to `wave_slots` active cold experts into VRAM/L2
// (`1.0x` PCIe bytes instead of `6x-8x` strided `wmma` TLP amplification!).
// Grid: (wave_slots, 4, 1), Block: (256, 1, 1)
__global__ void moe_stage_miss_wave(
    const uint8_t* __restrict__ host_exps,
    const int32_t* __restrict__ opt_slot_of_exp,
    const uint32_t* __restrict__ miss_exp_ids,
    const uint32_t* __restrict__ d_n_miss,
    uint8_t* __restrict__ stage_buf,
    size_t exp_bytes,
    int wave_id,
    int wave_slots
) {
    if (host_exps == nullptr || stage_buf == nullptr || exp_bytes == 0 || wave_slots <= 0) return;
    const uint32_t slot_in_wave = blockIdx.x;
    if (slot_in_wave >= uint32_t(wave_slots)) return;
    const uint32_t rank = uint32_t(wave_id) * uint32_t(wave_slots) + slot_in_wave;
    if (rank >= *d_n_miss) return;

    const uint32_t e = miss_exp_ids[rank];
    const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[e] : (-1 - int(e));
    if (c_slot >= 0) return;

    const uint8_t* src = host_exps + size_t(-1 - c_slot) * exp_bytes;
    uint8_t* dst = stage_buf + size_t(slot_in_wave) * exp_bytes;
    const size_t tid = size_t(blockIdx.y) * 256u + size_t(threadIdx.x);
    const size_t stride = 4u * 256u;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
    if ((align_mask & 15u) == 0u) {
        const size_t n_u128 = exp_bytes >> 4;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < n_u128; i += stride) {
            d16[i] = s16[i];
        }
        for (size_t b = (n_u128 << 4) + tid; b < exp_bytes; b += stride) {
            dst[b] = src[b];
        }
    } else if ((align_mask & 3u) == 0u) {
        const size_t n_u32 = exp_bytes >> 2;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        for (size_t i = tid; i < n_u32; i += stride) {
            d32[i] = s32[i];
        }
        for (size_t b = (n_u32 << 2) + tid; b < exp_bytes; b += stride) {
            dst[b] = src[b];
        }
    } else {
        for (size_t b = tid; b < exp_bytes; b += stride) {
            dst[b] = src[b];
        }
    }
}

// `P0-2` + `P0-A` + `P2` + `ADR-032` + `ADR-037`: Grouped MoE `wmma` 16x16x16 Tensor Core GEMM (`BM = 64 rows, BN = 16 token-slots, BK = 32 cols`)!
// `filter_mode`:
//   `0` = all active tiles (reads `opt_vram_cache[c_slot]` when `c_slot >= 0`, else `w_exps[-1 - c_slot]`);
//   `1` = VRAM hot-cache hits only (`c_slot >= 0`);
//   `2` = staged cold wave `wave_id` (`(opt_slot_of_exp[exp_id] / wave_slots) == wave_id`, reading `opt_vram_cache[rank % wave_slots]`).
// Grid: (ceil(rows / 64), max_tiles, 1), Block: (32, 4, 1)
__device__ __forceinline__ void wmma_moe_grouped_impl(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode,
    const uint32_t* __restrict__ opt_n_miss,
    int filter_mode,
    int wave_id,
    int wave_slots
) {
    if (filter_mode == 2 && (wave_slots <= 0 || (opt_n_miss != nullptr && uint32_t(wave_id) * uint32_t(wave_slots) >= *opt_n_miss))) return;
    const int tile_id = int(blockIdx.y);
    if (uint32_t(tile_id) >= tile_offs[n_expert]) return;

    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) half smem_x[16 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) float smem_c[4 * 256];
    __shared__ uint32_t s_ts[16];
    __shared__ uint32_t s_xrow[16];
    __shared__ int s_exp_id;
    __shared__ int s_valid_n;

    if (tid == 0) {
        int lo = 0, hi = n_expert - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_offs[mid]) <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        s_exp_id = lo;
        const uint32_t b_start = exp_offs[lo];
        const uint32_t b_end = exp_offs[lo + 1];
        const uint32_t t_base = b_start + uint32_t(tile_id - int(tile_offs[lo])) * 16u;
        const int vn = min(16, int(b_end - t_base));
        s_valid_n = vn;
        for (int m = 0; m < vn; ++m) {
            const uint32_t ts = sorted_ts[t_base + m];
            s_ts[m] = ts;
            s_xrow[m] = (x_mode == 0) ? (ts / uint32_t(slot_count)) : ts;
        }
    }
    __syncthreads();

    const int exp_id = s_exp_id;
    const int valid_n = s_valid_n;
    const uint8_t* exp_base = nullptr;
    if (filter_mode == 1) {
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : -1;
        if (c_slot < 0 || opt_vram_cache == nullptr) return;
        exp_base = opt_vram_cache + size_t(c_slot) * expert_stride_bytes;
    } else if (filter_mode == 2) {
        const int rank = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : -1;
        if (rank < 0 || (rank / wave_slots) != wave_id || opt_vram_cache == nullptr) return;
        exp_base = opt_vram_cache + size_t(rank % wave_slots) * expert_stride_bytes;
    } else {
        const int c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - exp_id);
        exp_base = (c_slot >= 0 && opt_vram_cache != nullptr)
            ? (opt_vram_cache + size_t(c_slot) * expert_stride_bytes)
            : (w_exps + size_t(-1 - c_slot) * expert_stride_bytes);
    }
    const uint8_t* w_bytes = exp_base + sub_offset_bytes;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        dequant_tile_64x32_to_smem_f16(smem_w, WMMA_SMEM_STRIDE, w_bytes, dtype, row_base, rows, k0, row_bytes, tid);

#pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int m = idx >> 5;
            const int c_local = idx & 31;
            const float val = (m < valid_n) ? x_f32[size_t(s_xrow[m]) * cols + k0 + c_local] : 0.0f;
            smem_x[m * WMMA_SMEM_STRIDE + c_local] = __float2half(val);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
            wmma::load_matrix_sync(frag_a, smem_w + (warp_id * 16) * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(frag_b, smem_x + kk, WMMA_SMEM_STRIDE);
            wmma::mma_sync(acc, frag_a, frag_b, acc);
        }
        __syncthreads();
    }

    float* warp_smem = smem_c + warp_id * 256;
    wmma::store_matrix_sync(warp_smem, acc, 16, wmma::mem_row_major);
    __syncwarp();
    const float e_sc = (exp_scales != nullptr) ? exp_scales[exp_id] : 1.0f;
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = row_base + warp_id * 16 + (idx >> 4);
        const int m = idx & 15;
        if (r < rows && m < valid_n) {
            const uint32_t ts_idx = s_ts[m];
            const float w_slot = (out_mode == 1) ? top_weights[ts_idx] : 1.0f;
            out[size_t(ts_idx) * rows + r] = warp_smem[idx] * e_sc * w_slot;
        }
    }
}

__global__ void __launch_bounds__(128) wmma_moe_grouped_f32(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode
) {
    wmma_moe_grouped_impl(
        w_exps, opt_vram_cache, opt_slot_of_exp, x_f32,
        exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
        dtype, rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
        n_expert, slot_count, x_mode, out_mode, nullptr, 0, 0, 64
    );
}

__global__ void __launch_bounds__(128) wmma_moe_grouped_filtered_f32(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode,
    const uint32_t* __restrict__ opt_n_miss,
    int filter_mode,
    int wave_id,
    int wave_slots
) {
    wmma_moe_grouped_impl(
        w_exps, opt_vram_cache, opt_slot_of_exp, x_f32,
        exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
        dtype, rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
        n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
    );
}

__global__ void __launch_bounds__(128, 4) mmq_moe_grouped_q8_0_q8_1_f32(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const BlockQ8_1* __restrict__ xq_in,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode,
    const uint32_t* __restrict__ opt_n_miss,
    int filter_mode,
    int wave_id,
    int wave_slots,
    int tile_n
) {
    __shared__ BlockQ8_1 smem_xq[16][8];
    __shared__ uint32_t s_ts[16];
    __shared__ uint32_t s_xrow[16];
    __shared__ int s_exp_id;
    __shared__ int s_valid_n;
    if (tile_n <= 8) {
        mmq_moe_grouped_q8_0_impl<8>(
            smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
            w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
            exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
            rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
            n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
        );
    } else {
        mmq_moe_grouped_q8_0_impl<16>(
            smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
            w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
            exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
            rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
            n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
        );
    }
}

__global__ void __launch_bounds__(128, 4) mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const BlockQ8_1* __restrict__ xq_in,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    BlockQ8_1* __restrict__ out_xq,
    int n_ff_exp,
    int cols,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_stride,
    size_t up_exp_stride,
    int n_expert,
    int slot_count,
    int tile_n
) {
#if __CUDA_ARCH__ >= 800
    __shared__ union {
        BlockQ8_1 xq[16][8];
        float act[16][64];
    } smem;
    BlockQ8_1 (*smem_xq)[8] = smem.xq;
    float (*smem_act)[64] = smem.act;
#else
    __shared__ BlockQ8_1 smem_xq[4][8];
    __shared__ float smem_act[16][64];
#endif
    __shared__ uint32_t s_ts[16];
    __shared__ uint32_t s_xrow[16];
    __shared__ int s_exp_id;
    __shared__ int s_valid_n;
    if (tile_n <= 8) {
        mmq_moe_grouped_dual_gu_swiglu_q8_0_impl<8>(
            smem_xq, smem_act, s_ts, s_xrow, s_exp_id, s_valid_n,
            w_gate_exps, w_up_exps, xq_in, exp_offs, tile_offs, sorted_ts,
            gate_scales, up_scales, out_xq, n_ff_exp, cols,
            gate_row_bytes, up_row_bytes, gate_exp_stride, up_exp_stride, n_expert, slot_count
        );
    } else {
        mmq_moe_grouped_dual_gu_swiglu_q8_0_impl<16>(
            smem_xq, smem_act, s_ts, s_xrow, s_exp_id, s_valid_n,
            w_gate_exps, w_up_exps, xq_in, exp_offs, tile_offs, sorted_ts,
            gate_scales, up_scales, out_xq, n_ff_exp, cols,
            gate_row_bytes, up_row_bytes, gate_exp_stride, up_exp_stride, n_expert, slot_count
        );
    }
}

__global__ void __launch_bounds__(128, 4) mmq_moe_grouped_kquant_q8_1_f32(
    const uint8_t* __restrict__ w_exps,
    const uint8_t* __restrict__ opt_vram_cache,
    const int32_t* __restrict__ opt_slot_of_exp,
    const BlockQ8_1* __restrict__ xq_in,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    const float* __restrict__ exp_scales,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    size_t sub_offset_bytes,
    int n_expert,
    int slot_count,
    int x_mode,
    int out_mode,
    const uint32_t* __restrict__ opt_n_miss,
    int filter_mode,
    int wave_id,
    int wave_slots,
    int tile_n
) {
    __shared__ BlockQ8_1 smem_xq[16][8];
    __shared__ uint32_t s_ts[16];
    __shared__ uint32_t s_xrow[16];
    __shared__ int s_exp_id;
    __shared__ int s_valid_n;
    if (tile_n <= 8) {
        if (dtype == DTYPE_Q4_K) {
            mmq_moe_grouped_kquant_impl<8, DTYPE_Q4_K>(
                smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
                w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
                exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
                rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
                n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
            );
        } else if (dtype == DTYPE_Q5_K) {
            mmq_moe_grouped_kquant_impl<8, DTYPE_Q5_K>(
                smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
                w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
                exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
                rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
                n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
            );
        } else if (dtype == DTYPE_Q6_K) {
            mmq_moe_grouped_kquant_impl<8, DTYPE_Q6_K>(
                smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
                w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
                exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
                rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
                n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
            );
        }
    } else {
        if (dtype == DTYPE_Q4_K) {
            mmq_moe_grouped_kquant_impl<16, DTYPE_Q4_K>(
                smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
                w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
                exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
                rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
                n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
            );
        } else if (dtype == DTYPE_Q5_K) {
            mmq_moe_grouped_kquant_impl<16, DTYPE_Q5_K>(
                smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
                w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
                exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
                rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
                n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
            );
        } else if (dtype == DTYPE_Q6_K) {
            mmq_moe_grouped_kquant_impl<16, DTYPE_Q6_K>(
                smem_xq, s_ts, s_xrow, s_exp_id, s_valid_n,
                w_exps, opt_vram_cache, opt_slot_of_exp, xq_in,
                exp_offs, tile_offs, sorted_ts, top_weights, exp_scales, out,
                rows, cols, row_bytes, expert_stride_bytes, sub_offset_bytes,
                n_expert, slot_count, x_mode, out_mode, opt_n_miss, filter_mode, wave_id, wave_slots
            );
        }
    }
}

// Deterministic ordered reduction of `[n_tok, slot_count, rows]` -> `[n_tok, rows]` (`0..slot_count` in order, zero atomicAdd!).
// Grid: (ceil(rows / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void moe_reduce_slots_f32(
    const float* __restrict__ slot_outs,
    float* __restrict__ out,
    int rows,
    int slot_count,
    int n_tok
) {
    const int r = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (r >= rows || t >= n_tok) return;
    const float* base = slot_outs + size_t(t) * slot_count * rows + r;
    float sum = 0.0f;
    for (int s = 0; s < slot_count; ++s) {
        sum += base[size_t(s) * rows];
    }
    out[size_t(t) * rows + r] = sum;
}

// `ADR-034`: Fused `moe_reduce_slots_f32` + gated `SharedExpert` residual add (`0-ULP` bit-exact
// with `moe_reduce_slots_f32` + `scale_rows_by_sigmoid_scalar_f32` + `add_scaled_inplace_f32(..., 1.0f)`!).
// Grid: (ceil(rows / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void moe_reduce_slots_shexp_add_f32(
    const float* __restrict__ slot_outs,
    const float* __restrict__ shexp_out,
    const float* __restrict__ opt_shexp_gate,
    float* __restrict__ out,
    int rows,
    int slot_count,
    int n_tok
) {
    const int r = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (r >= rows || t >= n_tok) return;
    const float* base = slot_outs + size_t(t) * slot_count * rows + r;
    float sum = 0.0f;
    for (int s = 0; s < slot_count; ++s) {
        sum += base[size_t(s) * rows];
    }
    float sh = shexp_out[size_t(t) * rows + r];
    if (opt_shexp_gate != nullptr) {
        const float g = opt_shexp_gate[t];
        const float sig = 1.0f / (1.0f + expf(-g));
        sh *= sig;
    }
    out[size_t(t) * rows + r] = sum + sh;
}

// `ADR-034` + `ADR-035` + `ADR-047`: Fused dual `Q8_0 x Q8_1` (`w_gate` + `w_up`) + SwiGLU for `SharedExpert`
// (`__launch_bounds__(128, 4)`, branchless `load_i32_2b`, `0-ULP` bit-exact across `n_tok = 1..4` via `blockIdx.y`!).
// Grid: (rows, n_tok, 1), Block: (32, 4, 1) (`cols >= 1024`, `cols % 32 == 0`)
__global__ void __launch_bounds__(128, 4) shexp_dual_q8_0_swiglu_step_f32(
    const BlockQ8_0* __restrict__ w_gate,
    const BlockQ8_0* __restrict__ w_up,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out_act,
    int rows,
    int cols
) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tok = int(blockIdx.y);
    const int n_blocks = cols >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int iqs = 2 * (tid & 3);

    const BlockQ8_0* wg_row = w_gate + size_t(row) * n_blocks;
    const BlockQ8_0* wu_row = w_up + size_t(row) * n_blocks;
    const BlockQ8_1* xq_tok = xq + size_t(tok) * n_blocks;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int kbx = tid >> 2; kbx < n_blocks; kbx += 32) {
        const BlockQ8_1& xb = xq_tok[kbx];
        const float d_x = __low2float(xb.ds);
        const int* xqs = reinterpret_cast<const int*>(xb.qs);
        const int x0 = xqs[iqs];
        const int x1 = xqs[iqs + 1];

        const BlockQ8_0& wgb = wg_row[kbx];
        int sum_g = dp4a_i8(load_i32_2b(wgb.qs + 4 * iqs), x0, 0);
        sum_g = dp4a_i8(load_i32_2b(wgb.qs + 4 * (iqs + 1)), x1, sum_g);
        acc_g += __half2float(wgb.d) * d_x * float(sum_g);

        const BlockQ8_0& wub = wu_row[kbx];
        int sum_u = dp4a_i8(load_i32_2b(wub.qs + 4 * iqs), x0, 0);
        sum_u = dp4a_i8(load_i32_2b(wub.qs + 4 * (iqs + 1)), x1, sum_u);
        acc_u += __half2float(wub.d) * d_x * float(sum_u);
    }

    __shared__ float partial_g[3][32];
    __shared__ float partial_u[3][32];
    if (warp_id > 0) {
        partial_g[warp_id - 1][lane] = acc_g;
        partial_u[warp_id - 1][lane] = acc_u;
    }
    __syncthreads();
    if (warp_id == 0) {
        acc_g += partial_g[0][lane] + partial_g[1][lane] + partial_g[2][lane];
        acc_u += partial_u[0][lane] + partial_u[1][lane] + partial_u[2][lane];
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
        if (lane == 0) {
            out_act[size_t(tok) * rows + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        }
    }
}

// Legacy single-slot scalar helper kept for direct unit tests:
// Grid: (ceil(rows / 4), 1, 1), Block: (32, 4, 1)
__global__ void moe_indexed_gemv_f32(
    const uint8_t* __restrict__ w_exps,
    const float* __restrict__ x,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    size_t expert_stride_bytes,
    int slot_idx,
    int accum_weighted
) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    const int lane = int(threadIdx.x);
    if (row >= rows) return;

    const uint32_t exp_id = top_ids[slot_idx];
    const uint8_t* w_row = w_exps + size_t(exp_id) * expert_stride_bytes + size_t(row) * row_bytes;

    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += dequant_elem(dtype, w_row, c) * x[c];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum_weighted) {
            out[row] += top_weights[slot_idx] * acc;
        } else {
            out[row] = acc;
        }
    }
}

// ============================================================================
// 9. Single-CTA Greedy Argmax (`vocab_size` floats -> 4-byte `uint32_t`)
// ============================================================================

// Grid: (1, n_rows, 1), Block: (256, 1, 1)
__global__ void argmax_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_id,
    int vocab_size
) {
    const int tid = int(threadIdx.x);
    const int row = int(blockIdx.y);
    const float* row_logits = logits + size_t(row) * vocab_size;
    float best_v = -CUDART_INF_F;
    uint32_t best_i = 0;

    for (int i = tid; i < vocab_size; i += 256) {
        const float v = row_logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = uint32_t(i);
        }
    }

    // Warp reduction
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset, 32);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float smem_v[8];
    __shared__ uint32_t smem_i[8];
    if ((tid & 31) == 0) {
        smem_v[tid >> 5] = best_v;
        smem_i[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid < 8) {
        float v = smem_v[tid];
        uint32_t idx = smem_i[tid];
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffu, v, offset, 8);
            const uint32_t oi = __shfl_xor_sync(0xffu, idx, offset, 8);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (tid == 0) {
            out_id[row] = idx;
        }
    }
}

// ============================================================================
// 10. Thinking Machines Lab `Inkling-2-Mini` (`inkling2_loop`) + `DSpark` (`dflash`)
// ============================================================================

// Unit RMSNorm (`no weight`): Grid (n_rows, 1, 1), Block (256, 1, 1)
__global__ void inkling2_rms_norm_unit_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int dim,
    float eps
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];
    const float* xr = x + size_t(row) * dim;
    float* yr = out + size_t(row) * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(dim) + eps);
    for (int i = tid; i < dim; i += 256) {
        yr[i] = xr[i] * inv;
    }
}

// Depth-residual attention `mix_depth_into`: Grid (n_queries, n_tok, 1), Block (256, 1, 1)
// `n_blocks <= 15` (`m = n_blocks + 1 <= 16`). When `replicate_count > 1` (SWA `n_queries == 1`),
// replicates output to `0..replicate_count` consecutive slots of `[n_embd]` for token `tok`.
__global__ void inkling2_mix_depth_f32(
    const float* __restrict__ blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int n_embd,
    int n_blocks,
    int blocks_tok_stride,
    int cur_tok_stride,
    int out_q_stride,
    int replicate_count
) {
    const int q_idx = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int m = n_blocks + 1;
    __shared__ float warp_sums[8];
    __shared__ float s_inv_rms[16];
    __shared__ float s_scores[16];

    const float* q_vec = queries + size_t(q_idx) * n_embd;
    const float* blk_base = blocks + size_t(tok) * blocks_tok_stride;
    const float* cur_base = cur + size_t(tok) * cur_tok_stride;
    const float scale = rsqrtf(float(n_embd));

    for (int r = 0; r < m; ++r) {
        const float* src = (r < n_blocks)
            ? (blk_base + size_t(n_blocks - 1 - r) * n_embd)
            : cur_base;
        float ss = 0.0f;
        for (int i = tid; i < n_embd; i += 256) {
            const float v = src[i];
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(n_embd) + 1.0e-6f);
        if (tid == 0) s_inv_rms[r] = inv;
        __syncthreads();

        float dq = 0.0f;
        for (int i = tid; i < n_embd; i += 256) {
            dq = fmaf(src[i] * inv, q_vec[i], dq);
        }
        const float sc = block256_reduce_sum(dq, tid, warp_sums) * scale;
        if (tid == 0) s_scores[r] = sc;
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -CUDART_INF_F;
        for (int r = 0; r < m; ++r) mx = fmaxf(mx, s_scores[r]);
        float den = 0.0f;
        for (int r = 0; r < m; ++r) {
            const float e = expf(s_scores[r] - mx);
            s_scores[r] = e;
            den += e;
        }
        const float inv_d = 1.0f / den;
        for (int r = 0; r < m; ++r) s_scores[r] *= inv_d;
    }
    __syncthreads();

    float* dst_tok = out + size_t(tok) * out_q_stride * n_embd;
    for (int i = tid; i < n_embd; i += 256) {
        float acc = 0.0f;
        for (int r = 0; r < n_blocks; ++r) {
            const float* sb = blk_base + size_t(n_blocks - 1 - r) * n_embd;
            acc = fmaf(s_scores[r], sb[i] * s_inv_rms[r], acc);
        }
        acc = fmaf(s_scores[n_blocks], cur_base[i] * s_inv_rms[n_blocks], acc);
        if (replicate_count > 1 && q_idx == 0) {
            for (int rep = 0; rep < replicate_count; ++rep) {
                dst_tok[size_t(rep) * n_embd + i] = acc;
            }
        } else {
            dst_tok[size_t(q_idx) * n_embd + i] = acc;
        }
    }
}

// Prepares `[rms_unit(cur); rms_unit(msg)]` into `ctrl_in[n_tok, 2 * n_embd]`:
// Grid: (2, n_tok, 1), Block: (256, 1, 1)
__global__ void inkling2_control_prep_f32(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    float* __restrict__ ctrl_in,
    int n_embd,
    int cur_tok_stride,
    int msg_tok_stride
) {
    const int part = int(blockIdx.x); // 0 = cur, 1 = msg
    const int tok = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];
    const float* src = (part == 0)
        ? (cur + size_t(tok) * cur_tok_stride)
        : (msg + size_t(tok) * msg_tok_stride);
    float* dst = ctrl_in + size_t(tok) * (2 * n_embd) + size_t(part) * n_embd;

    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(n_embd) + 1.0e-6f);
    for (int i = tid; i < n_embd; i += 256) {
        dst[i] = src[i] * inv;
    }
}

// Applies `(cur - tanh(forget)*cur) + tanh(gain)*msg`:
// Grid: (ceil(n_embd / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void inkling2_control_apply_f32(
    float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gain_raw,
    const float* __restrict__ forget_raw,
    int n_embd,
    int cur_tok_stride,
    int msg_tok_stride
) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int tok = int(blockIdx.y);
    if (c >= n_embd) return;
    float* cr = cur + size_t(tok) * cur_tok_stride;
    const float* mr = msg + size_t(tok) * msg_tok_stride;
    const size_t gi = size_t(tok) * n_embd + c;
    const float x = cr[c];
    const float g = accurate_tanh_f32(gain_raw[gi]);
    const float fg = accurate_tanh_f32(forget_raw[gi]);
    cr[c] = (x - fg * x) + g * mr[c];
}

// Multi-token causal ShortConv (`n_conv <= 9`) in registers with optional per-token post-step snapshot!
// Grid: (ceil(n_channels / 256), 1, 1), Block: (256, 1, 1)
__global__ void inkling2_shortconv_f32(
    float* __restrict__ cur,             // [n_tok, n_channels]
    const float* __restrict__ weight,    // [n_channels, n_conv]
    const float* __restrict__ dyn_taps,  // optional [n_tok, dyn_heads * n_conv]
    float* __restrict__ slot_hist,       // [total_slot_channels * hist_len]
    float* __restrict__ snap_out,        // optional [n_tok, snap_slot_floats] (post-step history for DSpark rollback)
    int n_channels,
    int n_conv,
    int chan_offset,
    int dyn_heads,
    int snap_base_floats,
    int snap_total_floats,
    int n_tok
) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= n_channels) return;
    const int hist_len = n_conv - 1;
    const size_t h_off = size_t(chan_offset + c) * hist_len;
    const size_t w_off = size_t(c) * n_conv;
    const int mult = (dyn_heads > 0 && dyn_taps != nullptr) ? 2 : 1;
    const float inv_scale = rsqrtf(float(mult * n_conv + 1));
    const int ch_per_head = (dyn_heads > 0) ? (n_channels / dyn_heads) : 1;
    const int h_idx = c / ch_per_head;
    const int dyn_tok_stride = dyn_heads * n_conv;

    float hist[8];
    float w_stat[9];
    for (int k = 0; k < hist_len; ++k) {
        hist[k] = slot_hist[h_off + k];
        w_stat[k] = weight[w_off + k];
    }
    w_stat[hist_len] = weight[w_off + hist_len];

    for (int tok = 0; tok < n_tok; ++tok) {
        const size_t idx = size_t(tok) * n_channels + c;
        const float cur_c = cur[idx];
        float acc = 0.0f;
        for (int k = 0; k < hist_len; ++k) {
            acc = fmaf(hist[k], w_stat[k], acc);
        }
        acc = fmaf(cur_c, w_stat[hist_len], acc);

        if (dyn_heads > 0 && dyn_taps != nullptr) {
            const float* tap = dyn_taps + size_t(tok) * dyn_tok_stride + size_t(h_idx) * n_conv;
            float dyn_acc = cur_c * tap[0];
            for (int lag = 1; lag < n_conv; ++lag) {
                dyn_acc = fmaf(hist[hist_len - lag], tap[lag], dyn_acc);
            }
            acc += dyn_acc;
        }

        for (int k = 0; k < hist_len - 1; ++k) {
            hist[k] = hist[k + 1];
        }
        if (hist_len > 0) {
            hist[hist_len - 1] = cur_c;
        }
        cur[idx] = (cur_c + acc) * inv_scale;

        if (snap_out != nullptr) {
            float* snap_dst = snap_out + size_t(tok) * snap_total_floats + snap_base_floats + h_off;
            for (int k = 0; k < hist_len; ++k) {
                snap_dst[k] = hist[k];
            }
        }
    }

    for (int k = 0; k < hist_len; ++k) {
        slot_hist[h_off + k] = hist[k];
    }
}

// Per-head L2 norm clip + optional scale + optional position-dependent `tau`:
// Grid: (n_heads, n_tok, 1), Block: (128, 1, 1)
__global__ void inkling2_clip_heads_f32(
    float* __restrict__ vec,
    const float* __restrict__ opt_scale,
    int n_heads,
    int dim,
    float thresh,
    int apply_tau,
    int log_floor,
    float log_alpha,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    float* head = vec + (size_t(tok) * n_heads + h) * dim;
    const float* sc = opt_scale ? (opt_scale + size_t(h) * dim) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 128) {
        float v = head[i];
        if (sc) {
            v *= sc[i];
            head[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float ws[4];
    if ((tid & 31) == 0) ws[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const float v = (tid < 4) ? ws[tid] : 0.0f;
        const float tot = warp_reduce_sum(v);
        if (tid == 0) ws[0] = tot;
    }
    __syncthreads();

    float tau = 1.0f;
    if (apply_tau) {
        const float ratio = fmaxf(1.0f, float(pos + 1) / float(max(log_floor, 1)));
        tau = 1.0f + log_alpha * logf(ratio);
    }
    const float norm = sqrtf(ws[0]) + 1.0e-6f;
    const float factor = fminf(fmaxf(thresh / norm, 0.0f), 1.0f) * tau;
    for (int i = tid; i < dim; i += 128) {
        head[i] *= factor;
    }
}

// Fused `[gate, up]` (`[n_rows, 2 * n_ff]`) -> `SiTU` GLU (`[n_rows, n_ff]`)
__global__ void inkling2_situ_glu_fused_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_ff,
    int n_rows,
    float beta,
    float lb
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_rows) * n_ff;
    if (idx >= total) return;
    const int r = int(idx / n_ff);
    const int c = int(idx % n_ff);
    const float* src = gate_up + size_t(r) * (2 * n_ff);
    const float g = src[c];
    const float u = src[n_ff + c];
    const float act_g = beta * accurate_tanh_f32(g / beta) / (1.0f + expf(-g));
    const float act_u = (lb > 0.0f) ? (lb * accurate_tanh_f32(u / lb)) : u;
    out[idx] = act_g * act_u;
}

// Fused `[gate, up]` -> `SiTU` GLU + `BlockQ8_1` quantization (`[n_rows, n_ff / 32]`):
// Grid: (ceil((n_ff/32) / 4), n_rows, 1), Block: (32, 4, 1)
__global__ void inkling2_situ_glu_fused_quantize_q8_1_f32(
    const float* __restrict__ gate_up,
    BlockQ8_1* __restrict__ out,
    int n_ff,
    int n_rows,
    float beta,
    float lb
) {
    const int n_blocks = n_ff >> 5;
    const int blk_idx = int(blockIdx.x) * 4 + int(threadIdx.y);
    const int row = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (blk_idx >= n_blocks || row >= n_rows) return;

    const float* src = gate_up + size_t(row) * (2 * n_ff);
    const int col = blk_idx * 32 + lane;
    const float g = src[col];
    const float u = src[n_ff + col];
    const float act_g = beta * accurate_tanh_f32(g / beta) / (1.0f + expf(-g));
    const float act_u = (lb > 0.0f) ? (lb * accurate_tanh_f32(u / lb)) : u;
    const float val = act_g * act_u;

    const float amax = warp_reduce_max(fabsf(val));
    const float sum_x = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const int8_t qs = int8_t(max(-127, min(127, q)));

    BlockQ8_1& dst = out[size_t(row) * n_blocks + blk_idx];
    dst.qs[lane] = qs;
    if (lane == 0) {
        dst.ds = __floats2half2_rn(d, sum_x);
    }
}

// Online-softmax GQA for `Inkling-2` with learned relative-position bias table + zero-logit sink!
// Grid: (n_head, n_tok, 1), Block: (32, 8, 1) (`head_dim <= 256`, `extent <= 1024` cached in smem!)
__global__ void __launch_bounds__(256, 2) inkling2_rel_attn_f16_kv(
    const float* __restrict__ q,
    const float* __restrict__ r_buf,
    const float* __restrict__ rel_bias,
    const float* __restrict__ sinks,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_rel,
    int extent,
    int n_swa,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int head = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int wid = int(threadIdx.y); // 0..7
    const int tid = wid * 32 + lane;
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int kv_start = (n_swa > 0 && (pos + 1) > n_swa) ? (pos + 1 - n_swa) : 0;
    const int kv_dim = n_head_kv * head_dim;
    const int kv_h = head / (n_head / n_head_kv);
    const float scale = rsqrtf(float(head_dim));
    const size_t head_idx = size_t(tok) * n_head + head;
    const float sink_h = sinks[head_idx];
    const float* r_h = r_buf + head_idx * n_rel;

    __shared__ float q_sh[256];
    __shared__ float rel_sh[1025];
    __shared__ float wg_m[8];
    __shared__ float wg_l[8];
    __shared__ float wg_o[8][256];

    const float* q_h = q + head_idx * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        q_sh[d] = q_h[d] * scale;
    }
    const int cache_lim = min(extent, 1024);
    for (int dist = tid; dist < cache_lim; dist += 256) {
        const float* br = rel_bias + size_t(dist) * n_rel;
        float acc = 0.0f;
        for (int r = 0; r < n_rel; ++r) acc = fmaf(r_h[r], br[r], acc);
        rel_sh[dist] = acc - sink_h;
    }
    if (tid == 0) rel_sh[cache_lim] = -sink_h;
    __syncthreads();

    float m_loc = -CUDART_INF_F;
    float l_loc = 0.0f;
    float o_reg[8] = {0.0f};

    for (int t = kv_start + wid; t <= pos; t += 8) {
        const half* kh = k_cache + size_t(t) * kv_dim + size_t(kv_h) * head_dim;
        const half* vh = v_cache + size_t(t) * kv_dim + size_t(kv_h) * head_dim;
        float dot_v = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot_v = fmaf(q_sh[d], __half2float(kh[d]), dot_v);
        }
        dot_v = warp_reduce_sum(dot_v);

        const int dist = pos - t;
        float rel_b;
        if (extent <= 1024) {
            rel_b = rel_sh[min(dist, extent)];
        } else if (dist >= extent) {
            rel_b = -sink_h;
        } else {
            const float* br = rel_bias + size_t(dist) * n_rel;
            float acc = 0.0f;
            for (int r = 0; r < n_rel; ++r) acc = fmaf(r_h[r], br[r], acc);
            rel_b = acc - sink_h;
        }
        const float s = dot_v + rel_b;
        const float m_new = fmaxf(m_loc, s);
        const float alpha = (l_loc == 0.0f) ? 0.0f : expf(m_loc - m_new);
        const float p = expf(s - m_new);
        l_loc = l_loc * alpha + p;
        m_loc = m_new;
        for (int d = lane; d < head_dim; d += 32) {
            const int c = d >> 5;
            o_reg[c] = o_reg[c] * alpha + p * __half2float(vh[d]);
        }
    }

    if (lane == 0) {
        wg_m[wid] = m_loc;
        wg_l[wid] = l_loc;
    }
    for (int d = lane; d < head_dim; d += 32) {
        wg_o[wid][d] = o_reg[d >> 5];
    }
    __syncthreads();

    // Zero attention sink (`m_all >= 0.0`, `denom = exp(-m_all) + sum`)
    float m_all = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (wg_l[w] > 0.0f) m_all = fmaxf(m_all, wg_m[w]);
    }
    float* out_h = out + head_idx * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float denom = expf(-m_all);
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (wg_l[w] > 0.0f) {
                const float wt = expf(wg_m[w] - m_all);
                denom += wg_l[w] * wt;
                acc += wg_o[w][d] * wt;
            }
        }
        out_h[d] = acc / denom;
    }
}

__global__ void softcap_inplace_f32(float* __restrict__ x, float cap, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n || cap <= 0.0f) return;
    x[idx] = cap * accurate_tanh_f32(x[idx] / cap);
}

// Fused softcap + argmax + optional softmax top-1 probability (`out_probs` may be null; `vocab_map` may be null):
// Grid: (1, n_rows, 1), Block: (256, 1, 1)
__global__ void softcap_argmax_f32(
    const float* __restrict__ logits,     // [n_rows, row_stride]
    const uint32_t* __restrict__ vocab_map,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int n_vocab,
    int row_stride,
    int out_slot_offset,
    float cap
) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const float* src = logits + size_t(row) * row_stride;

    float best_v = -CUDART_INF_F;
    uint32_t best_i = 0;
    float loc_s = 0.0f;
    for (int i = tid; i < n_vocab; i += 256) {
        const float raw = src[i];
        const float v = (cap > 0.0f) ? (cap * accurate_tanh_f32(raw / cap)) : raw;
        if (loc_s == 0.0f) {
            best_v = v;
            best_i = uint32_t(i);
            loc_s = 1.0f;
        } else if (v > best_v) {
            loc_s = fmaf(loc_s, expf(best_v - v), 1.0f);
            best_v = v;
            best_i = uint32_t(i);
        } else {
            if (v == best_v && uint32_t(i) < best_i) best_i = uint32_t(i);
            loc_s += expf(v - best_v);
        }
    }

    __shared__ float sh_v[256];
    __shared__ uint32_t sh_i[256];
    __shared__ float warp_sums[8];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float rv = sh_v[tid + stride];
            const uint32_t ri = sh_i[tid + stride];
            const float lv = sh_v[tid];
            const uint32_t li = sh_i[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                sh_v[tid] = rv;
                sh_i[tid] = ri;
            }
        }
        __syncthreads();
    }
    const uint32_t winner = sh_i[0];
    const float global_max = sh_v[0];
    if (out_probs != nullptr) {
        const float scaled_s = (loc_s > 0.0f) ? (loc_s * expf(best_v - global_max)) : 0.0f;
        const float total_s = block256_reduce_sum(scaled_s, tid, warp_sums);
        if (tid == 0) {
            out_ids[out_slot_offset + row] = vocab_map ? vocab_map[winner] : winner;
            out_probs[out_slot_offset + row] = 1.0f / fmaxf(total_s, 1.0f);
        }
    } else if (tid == 0) {
        out_ids[out_slot_offset + row] = vocab_map ? vocab_map[winner] : winner;
    }
}

// --- `DSpark` / `DFlash` auxiliary GPU kernels ---

// Fuses `n_taps` target visit vectors + weighted RMSNorm into linear or ring buffer:
// Grid: (1, count, 1), Block: (256, 1, 1)
__global__ void dflash_mix_rmsnorm_f32(
    const float* __restrict__ taps,
    const float* __restrict__ fuse_prob,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int n_embd,
    int n_taps,
    float eps,
    int start_pos,
    int tok_skip,
    int ring_cap
) {
    const int tok = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];
    const int src_tok = tok_skip + tok;
    const int out_row = (ring_cap > 0) ? ((start_pos + src_tok) % ring_cap) : tok;
    float* dst = out + size_t(out_row) * n_embd;

    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float m = 0.0f;
        for (int t = 0; t < n_taps; ++t) {
            m = fmaf(taps[(size_t(src_tok) * n_taps + t) * n_embd + i], fuse_prob[t], m);
        }
        dst[i] = m;
        ss = fmaf(m, m, ss);
    }
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(n_embd) + eps);
    for (int i = tid; i < n_embd; i += 256) {
        dst[i] *= inv * norm_w[i];
    }
}

// Per-KV-head RMSNorm + NeoX RoPE + F16 KV cache write (`inject_batch`):
// Grid: (n_head_kv, count, 1), Block: (128, 1, 1)
__global__ void dflash_k_ctx_norm_rope_kv_f16(
    float* __restrict__ inj_k,
    const float* __restrict__ inj_v,
    const float* __restrict__ norm_w,
    const float* __restrict__ inv_freqs,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    int start_pos,
    float eps
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int kv_dim = n_head_kv * head_dim;
    const int pos = start_pos + tok;
    const size_t base = size_t(tok) * kv_dim + size_t(h) * head_dim;

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
        const float v = inj_k[base + d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float ws[4];
    if ((tid & 31) == 0) ws[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const float s = (tid < 4) ? ws[tid] : 0.0f;
        const float tot = warp_reduce_sum(s);
        if (tid == 0) ws[0] = rsqrtf(tot / float(head_dim) + eps);
    }
    __syncthreads();
    const float inv = ws[0];
    for (int d = tid; d < head_dim; d += 128) {
        inj_k[base + d] *= inv * norm_w[d];
    }
    __syncthreads();

    const int half_rope = rope_dim >> 1;
    for (int i = tid; i < half_rope; i += 128) {
        const float theta = float(pos) * inv_freqs[i];
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = inj_k[base + i];
        const float x1 = inj_k[base + half_rope + i];
        inj_k[base + i] = x0 * c - x1 * s;
        inj_k[base + half_rope + i] = x0 * s + x1 * c;
    }
    __syncthreads();

    const size_t dst = size_t(pos) * kv_dim + size_t(h) * head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        k_cache[dst + d] = __float2half_rn(inj_k[base + d]);
        v_cache[dst + d] = __float2half_rn(inj_v[base + d]);
    }
}

// Initializes `[bs, n_embd]` block input (`row 0 = anchor_normed`, `rows 1..bs = mask_embd`) + zeroes `rnn_state`:
// Grid: (ceil(bs * n_embd / 256), 1, 1), Block: (256, 1, 1)
__global__ void dflash_init_block_f32(
    float* __restrict__ inp_l,
    const float* __restrict__ anchor_normed,
    const float* __restrict__ mask_embd,
    float* __restrict__ rnn_state,
    int n_embd,
    int bs,
    int rank
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(bs) * n_embd;
    if (idx < total) {
        const int r = int(idx / n_embd);
        const int c = int(idx % n_embd);
        inp_l[idx] = (r == 0) ? anchor_normed[c] : mask_embd[c];
    }
    if (idx < size_t(rank)) {
        rnn_state[idx] = 0.0f;
    }
}

// Per-head Q/K RMSNorm + NeoX RoPE + exact F16 round-trip on block K & V:
// Grid: (n_head + n_head_kv, bs, 1), Block: (128, 1, 1)
__global__ void dflash_qk_norm_rope_f16round_f32(
    float* __restrict__ q_blk,
    float* __restrict__ k_blk,
    float* __restrict__ v_blk,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freqs,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    int pos0,
    float eps
) {
    const int h_all = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = pos0 + r;
    const int half_rope = rope_dim >> 1;
    __shared__ float ws[4];

    if (h_all < n_head) {
        float* vec = q_blk + (size_t(r) * n_head + h_all) * head_dim;
        float ss = 0.0f;
        for (int d = tid; d < head_dim; d += 128) ss = fmaf(vec[d], vec[d], ss);
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) ws[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 4) ? ws[tid] : 0.0f);
            if (tid == 0) ws[0] = rsqrtf(tot / float(head_dim) + eps);
        }
        __syncthreads();
        const float inv = ws[0];
        for (int d = tid; d < head_dim; d += 128) vec[d] *= inv * q_norm[d];
        __syncthreads();
        for (int i = tid; i < half_rope; i += 128) {
            float s, c;
            sincosf(float(pos) * inv_freqs[i], &s, &c);
            const float x0 = vec[i], x1 = vec[half_rope + i];
            vec[i] = x0 * c - x1 * s;
            vec[half_rope + i] = x0 * s + x1 * c;
        }
    } else {
        const int kvh = h_all - n_head;
        float* kv = k_blk + (size_t(r) * n_head_kv + kvh) * head_dim;
        float* vv = v_blk + (size_t(r) * n_head_kv + kvh) * head_dim;
        float ss = 0.0f;
        for (int d = tid; d < head_dim; d += 128) ss = fmaf(kv[d], kv[d], ss);
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) ws[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 4) ? ws[tid] : 0.0f);
            if (tid == 0) ws[0] = rsqrtf(tot / float(head_dim) + eps);
        }
        __syncthreads();
        const float inv = ws[0];
        for (int d = tid; d < head_dim; d += 128) kv[d] *= inv * k_norm[d];
        __syncthreads();
        for (int i = tid; i < half_rope; i += 128) {
            float s, c;
            sincosf(float(pos) * inv_freqs[i], &s, &c);
            const float x0 = kv[i], x1 = kv[half_rope + i];
            kv[i] = __half2float(__float2half_rn(x0 * c - x1 * s));
            kv[half_rope + i] = __half2float(__float2half_rn(x0 * s + x1 * c));
        }
        for (int d = rope_dim + tid; d < head_dim; d += 128) {
            kv[d] = __half2float(__float2half_rn(kv[d]));
        }
        for (int d = tid; d < head_dim; d += 128) {
            vv[d] = __half2float(__float2half_rn(vv[d]));
        }
    }
}

// Non-causal block GQA over committed F16 KV `[ctx_start..pos0)` + all `bs` F32 block rows:
// Grid: (n_head, bs, 1), Block: (32, 8, 1)
__global__ void __launch_bounds__(256, 2) dflash_noncausal_attn_f32(
    const float* __restrict__ q_blk,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ out_blk,
    int n_head,
    int n_head_kv,
    int head_dim,
    int bs,
    int ctx_start,
    int pos0
) {
    const int head = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int wid = int(threadIdx.y);
    const int tid = wid * 32 + lane;
    const int kv_dim = n_head_kv * head_dim;
    const int kv_h = head / (n_head / n_head_kv);
    const float scale = rsqrtf(float(head_dim));
    const size_t q_idx = size_t(row) * n_head + head;

    __shared__ float q_sh[256];
    __shared__ float wg_m[8];
    __shared__ float wg_l[8];
    __shared__ float wg_o[8][256];

    const float* q_h = q_blk + q_idx * head_dim;
    for (int d = tid; d < head_dim; d += 256) q_sh[d] = q_h[d] * scale;
    __syncthreads();

    float m_loc = -CUDART_INF_F;
    float l_loc = 0.0f;
    float o_reg[8] = {0.0f};
    const int ctx_len = max(0, pos0 - ctx_start);
    const int total_kv = ctx_len + bs;

    for (int idx = wid; idx < total_kv; idx += 8) {
        float dot_v = 0.0f;
        if (idx < ctx_len) {
            const int t = ctx_start + idx;
            const half* kh = k_cache + size_t(t) * kv_dim + size_t(kv_h) * head_dim;
            const half* vh = v_cache + size_t(t) * kv_dim + size_t(kv_h) * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                dot_v = fmaf(q_sh[d], __half2float(kh[d]), dot_v);
            }
            dot_v = warp_reduce_sum(dot_v);
            const float m_new = fmaxf(m_loc, dot_v);
            const float alpha = (l_loc == 0.0f) ? 0.0f : expf(m_loc - m_new);
            const float p = expf(dot_v - m_new);
            l_loc = l_loc * alpha + p;
            m_loc = m_new;
            for (int d = lane; d < head_dim; d += 32) {
                const int c = d >> 5;
                o_reg[c] = o_reg[c] * alpha + p * __half2float(vh[d]);
            }
        } else {
            const int br = idx - ctx_len;
            const float* kh = k_blk + size_t(br) * kv_dim + size_t(kv_h) * head_dim;
            const float* vh = v_blk + size_t(br) * kv_dim + size_t(kv_h) * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                dot_v = fmaf(q_sh[d], kh[d], dot_v);
            }
            dot_v = warp_reduce_sum(dot_v);
            const float m_new = fmaxf(m_loc, dot_v);
            const float alpha = (l_loc == 0.0f) ? 0.0f : expf(m_loc - m_new);
            const float p = expf(dot_v - m_new);
            l_loc = l_loc * alpha + p;
            m_loc = m_new;
            for (int d = lane; d < head_dim; d += 32) {
                const int c = d >> 5;
                o_reg[c] = o_reg[c] * alpha + p * vh[d];
            }
        }
    }

    if (lane == 0) {
        wg_m[wid] = m_loc;
        wg_l[wid] = l_loc;
    }
    for (int d = lane; d < head_dim; d += 32) wg_o[wid][d] = o_reg[d >> 5];
    __syncthreads();

    float m_all = -CUDART_INF_F;
    for (int w = 0; w < 8; ++w) {
        if (wg_l[w] > 0.0f) m_all = fmaxf(m_all, wg_m[w]);
    }
    float* out_h = out_blk + q_idx * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float denom = 0.0f;
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (wg_l[w] > 0.0f) {
                const float wt = expf(wg_m[w] - m_all);
                denom += wg_l[w] * wt;
                acc += wg_o[w][d] * wt;
            }
        }
        out_h[d] = acc / denom;
    }
}

__global__ void dflash_markov_prep_f32(
    float* __restrict__ joint_in,
    const float* __restrict__ rnn_state,
    const uint16_t* __restrict__ markov_w1_bf16,
    const float* __restrict__ hidden_blk,
    const uint32_t* __restrict__ draft_toks,
    const float* __restrict__ ctx_feat_ring,
    int rank,
    int n_embd,
    int step_idx,
    int ctx_ring_off
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(2 * rank + 2 * n_embd);
    if (idx >= total) return;
    const uint32_t prev_tok = draft_toks[step_idx];
    const size_t hid_off = size_t(step_idx + 1) * n_embd;
    if (idx < size_t(rank)) {
        joint_in[idx] = rnn_state[idx];
    } else if (idx < size_t(2 * rank)) {
        const size_t j = idx - rank;
        joint_in[idx] = bf16_to_f32(markov_w1_bf16[size_t(prev_tok) * rank + j]);
    } else if (idx < size_t(2 * rank + n_embd)) {
        joint_in[idx] = hidden_blk[hid_off + (idx - 2 * rank)];
    } else {
        joint_in[idx] = ctx_feat_ring[size_t(ctx_ring_off) + (idx - 2 * rank - n_embd)];
    }
}

__global__ void dflash_markov_gate_latent_f32(
    const float* __restrict__ joint_out,
    const float* __restrict__ joint_bias,
    float* __restrict__ rnn_state,
    float* __restrict__ latent,
    int rank
) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= rank) return;
    const float g_raw = joint_out[i] + joint_bias[i];
    const float c_raw = joint_out[rank + i] + joint_bias[rank + i];
    const float l_raw = joint_out[2 * rank + i] + joint_bias[2 * rank + i];
    const float gate = 1.0f / (1.0f + expf(-g_raw));
    const float cand = accurate_tanh_f32(c_raw);
    const float st = rnn_state[i];
    rnn_state[i] = cand + gate * (st - cand);
    latent[i] = accurate_tanh_f32(l_raw);
}

__global__ void dflash_markov_corr_f32(
    float* __restrict__ corr_hidden,
    const float* __restrict__ hidden_blk,
    const float* __restrict__ correction,
    const float* __restrict__ hidden_out_b,
    int n_embd,
    int step_idx
) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n_embd) return;
    corr_hidden[i] = hidden_blk[size_t(step_idx + 1) * n_embd + i] + correction[i] + hidden_out_b[i];
}

// Pruned-vocabulary `Q8_0 x Q8_1` `__dp4a` LM-head GEMV (`vocab_map` -> `65536` rows):
// Grid: (ceil(n_pruned / 4), 1, 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 2) dflash_indexed_q8_0_q8_1_gemv(
    const BlockQ8_0* __restrict__ w,
    const BlockQ8_1* __restrict__ xq,
    const uint32_t* __restrict__ vocab_map,
    float* __restrict__ out_logits,
    int n_pruned,
    int cols
) {
    const int idx = int(blockIdx.x) * 4 + int(threadIdx.y);
    const int lane = int(threadIdx.x);
    if (idx >= n_pruned) return;
    const uint32_t row = vocab_map[idx];
    const int n_blocks = cols >> 5;
    const BlockQ8_0* w_row = w + size_t(row) * n_blocks;
    const int iqs = 2 * (lane & 3);
    float acc = 0.0f;
    for (int kbx = lane >> 2; kbx < n_blocks; kbx += 8) {
        const BlockQ8_0& wb = w_row[kbx];
        const BlockQ8_1& xb = xq[kbx];
        const int* xqs = reinterpret_cast<const int*>(xb.qs);
        int sumi = 0;
        sumi = dp4a_i8(load_i32_2b(wb.qs + 4 * iqs), xqs[iqs], sumi);
        sumi = dp4a_i8(load_i32_2b(wb.qs + 4 * (iqs + 1)), xqs[iqs + 1], sumi);
        acc += __half2float(wb.d) * __low2float(xb.ds) * float(sumi);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out_logits[idx] = acc;
}

// ============================================================================
// 11. `Qwen3.8-Flash-Next` (`qwen4exp`: HC + PLE + Sigmoid-GDN + QSA)
// ============================================================================

__global__ void qwen4exp_init_hc_f32(
    const float* __restrict__ x,
    float* __restrict__ res_hc,
    int n_embd,
    int hc,
    int n_tok
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_tok) * hc * n_embd;
    if (idx >= total) return;
    const int d = int(idx % n_embd);
    const int t = int(idx / (size_t(hc) * n_embd));
    res_hc[idx] = x[size_t(t) * n_embd + d];
}

// Per-stream `(c, tok)` RMSNorm: `xn[t, c, d] = rms(res_hc[t, c, :], eps) * w_norm[c, d]`
// Grid: (hc, n_tok, 1), Block: (256, 1, 1)
__global__ void qwen4exp_hc_rms_norm_f32(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    int n_embd,
    int hc,
    float eps
) {
    const int c = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];
    const size_t off = (size_t(t) * hc + c) * n_embd;
    const float* src = res_hc + off;
    const float* wn = w_norm + size_t(c) * n_embd;
    float* dst = xn + off;
    float ss = 0.0f;
    for (int d = tid; d < n_embd; d += 256) ss = fmaf(src[d], src[d], ss);
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) dst[d] = src[d] * inv * wn[d];
}

// `ADR-033`: Fused per-stream `(c, tok)` RMSNorm + `BlockQ8_1` quantization (`0-ULP` bit-exact
// with `qwen4exp_hc_rms_norm_f32` + `quantize_q8_1_f32`, eliminating `97` launches + global reads/tok!).
// Grid: (hc, n_tok, 1), Block: (256, 1, 1) (`n_embd` must be a multiple of 32)
__global__ void qwen4exp_hc_rms_norm_quant_q8_1_f32(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    BlockQ8_1* __restrict__ out_q8,
    int n_embd,
    int hc,
    float eps
) {
    const int c = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];
    const size_t stream_idx = size_t(t) * hc + c;
    const size_t off = stream_idx * n_embd;
    const float* src = res_hc + off;
    const float* wn = w_norm + size_t(c) * n_embd;
    float* dst = xn + off;

    float ss = 0.0f;
    for (int d = tid; d < n_embd; d += 256) ss = fmaf(src[d], src[d], ss);
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(n_embd) + eps);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = n_embd >> 5;
    BlockQ8_1* dst_q8 = out_q8 + stream_idx * n_blocks;

    for (int blk = warp_id; blk < n_blocks; blk += 8) {
        const int d_idx = blk * 32 + lane;
        const float val = src[d_idx] * inv * wn[d_idx];
        dst[d_idx] = val;

        const float amax = warp_reduce_max(fabsf(val));
        const float sum_x = warp_reduce_sum(val);
        const float d_q = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        dst_q8[blk].qs[lane] = int8_t(max(-127, min(127, q)));
        if (lane == 0) {
            dst_q8[blk].ds = __floats2half2_rn(
                fminf(d_q, 65504.0f),
                fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
            );
        }
    }
}

__global__ void qwen4exp_scale_silu_f32(float* __restrict__ x, float scale, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = x[idx] * scale;
    x[idx] = v / (1.0f + expf(-v));
}

// `ADR-033`: Fused `scale + SiLU + quantize_q8_1` (`0-ULP` bit-exact with `qwen4exp_scale_silu_f32`
// + `quantize_q8_1_f32`).
// Grid: (ceil((cols >> 5) / 4), n_tok, 1), Block: (32, 4, 1)
__global__ void qwen4exp_scale_silu_quant_q8_1_f32(
    float* __restrict__ x,
    BlockQ8_1* __restrict__ out_q8,
    float scale,
    int cols,
    int n_tok,
    int write_f32
) {
    const int n_blocks = cols >> 5;
    const int blk_idx = int(blockIdx.x) * 4 + int(threadIdx.y);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (blk_idx >= n_blocks || tok >= n_tok) return;

    const size_t idx = size_t(tok) * cols + blk_idx * 32 + lane;
    const float v = x[idx] * scale;
    const float val = v / (1.0f + expf(-v));
    if (write_f32) {
        x[idx] = val;
    }

    const float amax = warp_reduce_max(fabsf(val));
    const float sum_x = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);

    BlockQ8_1& dst = out_q8[size_t(tok) * n_blocks + blk_idx];
    dst.qs[lane] = int8_t(max(-127, min(127, q)));
    if (lane == 0) {
        dst.ds = __floats2half2_rn(
            fminf(d, 65504.0f),
            fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
        );
    }
}

// `ADR-047` (`B-P0-1b`): Fused split of packed `hc_down_inject` (`[n_tok, hc_lr + hc]`) into
// `inject_out [n_tok, hc]` + scaled SiLU + optional non-aliasing `lo_out [n_tok, hc_lr]` + optional `out_q8 [n_tok, hc_lr/32]`.
// Enables fused `hc_down_inject` for ALL `n_tok = 1..512` (`-80` GEMM launches per prefill/verify!).
// Grid: (ceil((hc_lr >> 5) / 4), n_tok, 1), Block: (32, 4, 1) (`hc_lr % 32 == 0`, `hc <= 32`)
__global__ void qwen4exp_split_lo_inject_silu_quant_q8_1_f32(
    const float* __restrict__ packed,      // [n_tok, hc_lr + hc]
    float* __restrict__ lo_out,            // optional [n_tok, hc_lr] (non-aliasing with `packed` when `n_tok > 1`)
    float* __restrict__ inject_out,        // optional [n_tok, hc]
    BlockQ8_1* __restrict__ out_q8,        // optional [n_tok, hc_lr / 32]
    float scale,
    int hc_lr,
    int hc,
    int n_tok
) {
    const int n_blocks = hc_lr >> 5;
    const int blk_idx = int(blockIdx.x) * 4 + int(threadIdx.y);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (tok >= n_tok) return;

    const size_t packed_stride = size_t(hc_lr + hc);
    const float* p_row = packed + size_t(tok) * packed_stride;
    if (blockIdx.x == 0 && threadIdx.y == 0 && inject_out != nullptr && lane < hc) {
        inject_out[size_t(tok) * hc + lane] = p_row[hc_lr + lane];
    }
    if (blk_idx >= n_blocks) return;

    const int d_idx = blk_idx * 32 + lane;
    const float v = p_row[d_idx] * scale;
    const float val = v / (1.0f + expf(-v));
    if (lo_out != nullptr) {
        lo_out[size_t(tok) * hc_lr + d_idx] = val;
    }
    if (out_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(val));
        const float sum_x = warp_reduce_sum(val);
        const float d = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        BlockQ8_1& dst = out_q8[size_t(tok) * n_blocks + blk_idx];
        dst.qs[lane] = int8_t(max(-127, min(127, q)));
        if (lane == 0) {
            dst.ds = __floats2half2_rn(
                fminf(d, 65504.0f),
                fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
            );
        }
    }
}

// `ADR-033`: Fused `hc_up (Q8_0 x Q8_1)` + `hc_mix_gate` across all `hc` streams (`0-ULP` bit-exact
// with `mmvq_q8_0_q8_1` (`cols < 1024`) + `qwen4exp_hc_mix_gate_f32`!).
// Grid: (ceil(n_embd / 4), n_tok, 1), Block: (32, 4, 1) (`hc_lr <= 512`, `hc_lr % 32 == 0`)
__global__ void __launch_bounds__(128, 4) qwen4exp_hc_up_q8_0_mix_gate_f32(
    const BlockQ8_0* __restrict__ w_up, // [hc * n_embd, hc_lr / 32]
    const BlockQ8_1* __restrict__ xq_lo, // [n_tok, hc_lr / 32]
    const float* __restrict__ xn,       // [n_tok, hc, n_embd]
    float* __restrict__ mixed,          // [n_tok, n_embd]
    int n_embd,
    int hc,
    int hc_lr
) {
    const int n_blocks = hc_lr >> 5;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tok = int(blockIdx.y);
    const int tid = warp_id * 32 + lane;

    __shared__ BlockQ8_1 s_lo[16];
    const BlockQ8_1* xq_tok = xq_lo + size_t(tok) * n_blocks;
    for (int i = tid; i < n_blocks; i += 128) {
        s_lo[i] = xq_tok[i];
    }
    __syncthreads();

    const int d = int(blockIdx.x) * 4 + warp_id;
    if (d >= n_embd) return;

    const int iqs = 2 * (lane & 3);
    const size_t xn_base = size_t(tok) * hc * n_embd;
    float mix_acc = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const BlockQ8_0* w_row = w_up + size_t(c * n_embd + d) * n_blocks;
        float g_acc = 0.0f;
        for (int kbx = lane >> 2; kbx < n_blocks; kbx += 8) {
            const BlockQ8_0& wb = w_row[kbx];
            const BlockQ8_1& xb = s_lo[kbx];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = 0;
            sumi = dp4a_i8(load_i32_2b(wb.qs + 4 * iqs), xqs[iqs], sumi);
            sumi = dp4a_i8(load_i32_2b(wb.qs + 4 * (iqs + 1)), xqs[iqs + 1], sumi);
            g_acc += __half2float(wb.d) * __low2float(xb.ds) * float(sumi);
        }
        g_acc = warp_reduce_sum(g_acc);
        if (lane == 0) {
            const float xn_val = xn[xn_base + size_t(c) * n_embd + d];
            mix_acc += xn_val * (1.0f / (1.0f + expf(-g_acc)));
        }
    }
    if (lane == 0) {
        mixed[size_t(tok) * n_embd + d] = mix_acc * (1.0f / float(hc));
    }
}

// `mixed[t, d] = (1 / hc) * sum_{c=0..hc-1} xn[t, c, d] * sigmoid(gate[t, c, d])`
// Grid: (ceil(n_embd / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void qwen4exp_hc_mix_gate_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    int n_embd,
    int hc
) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (d >= n_embd) return;
    const size_t base = size_t(t) * hc * n_embd;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + size_t(c) * n_embd + d;
        const float g = gate[idx];
        acc += xn[idx] * (1.0f / (1.0f + expf(-g)));
    }
    mixed[size_t(t) * n_embd + d] = acc * (1.0f / float(hc));
}

// `res_hc[t, c, d] += sub_out[t, d] * (2 * sigmoid(inject[t, c] / hc))`
// Grid: (ceil((hc * n_embd) / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void qwen4exp_hc_combine_f32(
    float* __restrict__ res_hc,
    const float* __restrict__ sub_out,
    const float* __restrict__ inject,
    int n_embd,
    int hc
) {
    const int cd = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (cd >= hc * n_embd) return;
    const int c = cd / n_embd;
    const int d = cd % n_embd;
    const float inj = inject[size_t(t) * hc + c] * (1.0f / float(hc));
    const float w = 2.0f / (1.0f + expf(-inj));
    res_hc[size_t(t) * hc * n_embd + cd] += sub_out[size_t(t) * n_embd + d] * w;
}

// `ADR-047` (`B-P2-1`): Fused `qwen4exp_hc_combine_f32` + next `qwen4exp_hc_rms_norm[_quant_q8_1]_f32`
// (`0-ULP` bit-exact! Eliminates `78-79` launches + `2.5 MiB` DRAM roundtrip per token!).
// Grid: (hc, n_tok, 1), Block: (256, 1, 1) (`n_embd % 32 == 0` when `out_q8 != nullptr`)
__global__ void qwen4exp_hc_combine_rms_norm_quant_q8_1_f32(
    float* __restrict__ res_hc,
    const float* __restrict__ sub_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    BlockQ8_1* __restrict__ out_q8,
    int n_embd,
    int hc,
    float eps
) {
    const int c = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];

    const size_t stream_idx = size_t(t) * hc + c;
    const size_t off = stream_idx * n_embd;
    float* r_ptr = res_hc + off;
    const float* s_ptr = sub_out + size_t(t) * n_embd;
    const float* wn = w_norm + size_t(c) * n_embd;
    float* dst = xn + off;

    const float inj = inject[stream_idx] * (1.0f / float(hc));
    const float w = 2.0f / (1.0f + expf(-inj));

    float ss = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float r_new = r_ptr[d] + s_ptr[d] * w;
        r_ptr[d] = r_new;
        ss = fmaf(r_new, r_new, ss);
    }
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(n_embd) + eps);

    if (out_q8 != nullptr) {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int n_blocks = n_embd >> 5;
        BlockQ8_1* dst_q8 = out_q8 + stream_idx * n_blocks;
        for (int blk = warp_id; blk < n_blocks; blk += 8) {
            const int d_idx = blk * 32 + lane;
            const float val = r_ptr[d_idx] * inv * wn[d_idx];
            dst[d_idx] = val;

            const float amax = warp_reduce_max(fabsf(val));
            const float sum_x = warp_reduce_sum(val);
            const float d_q = amax / 127.0f;
            const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            dst_q8[blk].qs[lane] = int8_t(max(-127, min(127, q)));
            if (lane == 0) {
                dst_q8[blk].ds = __floats2half2_rn(
                    fminf(d_q, 65504.0f),
                    fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
                );
            }
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            dst[d] = r_ptr[d] * inv * wn[d];
        }
    }
}

// PLE signed-sqrt Sigmoid gate + pre-conv RMSNorm per `(c, tok)`:
// Grid: (hc, n_tok, 1), Block: (256, 1, 1)
__global__ void qwen4exp_ple_gate_norm_f32(
    const float* __restrict__ res_hc,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const float* __restrict__ w_nk,
    const float* __restrict__ w_nq,
    const float* __restrict__ w_nc,
    float* __restrict__ gated_out,
    float* __restrict__ normed_out,
    int n_embd,
    int hc,
    float eps
) {
    const int c = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float warp_sums[8];
    const size_t off = (size_t(t) * hc + c) * n_embd;
    const float* qc_in = res_hc + off;
    const float* kc_in = key + off;
    const float* v_in = val + size_t(t) * n_embd;
    const float* nkc = w_nk + size_t(c) * n_embd;
    const float* nqc = w_nq + size_t(c) * n_embd;
    const float* ncc = w_nc + size_t(c) * n_embd;

    float sq_k = 0.0f, sq_q = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        sq_k = fmaf(kc_in[d], kc_in[d], sq_k);
        sq_q = fmaf(qc_in[d], qc_in[d], sq_q);
    }
    const float inv_k = rsqrtf(block256_reduce_sum(sq_k, tid, warp_sums) / float(n_embd) + eps);
    const float inv_q = rsqrtf(block256_reduce_sum(sq_q, tid, warp_sums) / float(n_embd) + eps);

    float dot_v = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        dot_v = fmaf((kc_in[d] * inv_k * nkc[d]), (qc_in[d] * inv_q * nqc[d]), dot_v);
    }
    const float s = block256_reduce_sum(dot_v, tid, warp_sums) * rsqrtf(float(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1.0e-6f));
    const float signed_mag = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
    const float gate = 1.0f / (1.0f + expf(-signed_mag));

    float sq_g = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = v_in[d] * gate;
        gated_out[off + d] = gv;
        sq_g = fmaf(gv, gv, sq_g);
    }
    const float inv_g = rsqrtf(block256_reduce_sum(sq_g, tid, warp_sums) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        normed_out[off + d] = gated_out[off + d] * inv_g * ncc[d];
    }
}

// Dilated causal depthwise conv (`hist_len = (kern - 1) * stride_ngram`, e.g. `3 * 4 = 12`) + SiLU + residual add:
// Grid: (ceil(hc_dim / 256), 1, 1), Block: (256, 1, 1)
__global__ void qwen4exp_ple_dilated_conv_add_f32(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ conv_w, // [hc_dim, kern]
    float* __restrict__ ple_hist,     // [hist_len, hc_dim]
    int hc_dim,
    int kern,
    int stride_ngram,
    int n_tok
) {
    const int ch = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (ch >= hc_dim) return;
    const float* w_ch = conv_w + size_t(ch) * kern;

    // `ADR-036`: Zero-spill register-resident fastpath for `Qwen3.8` (`kern == 4, stride_ngram == 3`, `hist_len == 9`),
    // eliminating the 64-byte `.local` stack frame (`__local_depot97`) while keeping 0-ULP exact FMA order!
    if (kern == 4 && stride_ngram == 3) {
        float h0 = ple_hist[0 * size_t(hc_dim) + ch];
        float h1 = ple_hist[1 * size_t(hc_dim) + ch];
        float h2 = ple_hist[2 * size_t(hc_dim) + ch];
        float h3 = ple_hist[3 * size_t(hc_dim) + ch];
        float h4 = ple_hist[4 * size_t(hc_dim) + ch];
        float h5 = ple_hist[5 * size_t(hc_dim) + ch];
        float h6 = ple_hist[6 * size_t(hc_dim) + ch];
        float h7 = ple_hist[7 * size_t(hc_dim) + ch];
        float h8 = ple_hist[8 * size_t(hc_dim) + ch];
        const float w0 = w_ch[0], w1 = w_ch[1], w2 = w_ch[2], w3 = w_ch[3];
        for (int t = 0; t < n_tok; ++t) {
            const size_t idx = size_t(t) * hc_dim + ch;
            const float cur = normed[idx];
            float acc = cur * w3;
            acc = fmaf(h0, w0, acc);
            acc = fmaf(h3, w1, acc);
            acc = fmaf(h6, w2, acc);
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = cur;
            const float conv_act = acc / (1.0f + expf(-acc));
            res_hc[idx] += gated[idx] + conv_act;
        }
        ple_hist[0 * size_t(hc_dim) + ch] = h0;
        ple_hist[1 * size_t(hc_dim) + ch] = h1;
        ple_hist[2 * size_t(hc_dim) + ch] = h2;
        ple_hist[3 * size_t(hc_dim) + ch] = h3;
        ple_hist[4 * size_t(hc_dim) + ch] = h4;
        ple_hist[5 * size_t(hc_dim) + ch] = h5;
        ple_hist[6 * size_t(hc_dim) + ch] = h6;
        ple_hist[7 * size_t(hc_dim) + ch] = h7;
        ple_hist[8 * size_t(hc_dim) + ch] = h8;
        return;
    }

    const int hist_len = (kern - 1) * stride_ngram; // <= 16
    float hist[16];
    for (int h = 0; h < hist_len; ++h) {
        hist[h] = ple_hist[size_t(h) * hc_dim + ch];
    }

    for (int t = 0; t < n_tok; ++t) {
        const size_t idx = size_t(t) * hc_dim + ch;
        const float cur = normed[idx];
        float acc = cur * w_ch[kern - 1];
        for (int k = 0; k < kern - 1; ++k) {
            const int lag = (kern - 1 - k) * stride_ngram; // hist_len - lag in 0..hist_len-1
            acc = fmaf(hist[hist_len - lag], w_ch[k], acc);
        }
        for (int h = 0; h < hist_len - 1; ++h) hist[h] = hist[h + 1];
        if (hist_len > 0) hist[hist_len - 1] = cur;
        const float conv_act = acc / (1.0f + expf(-acc));
        res_hc[idx] += gated[idx] + conv_act;
    }

    for (int h = 0; h < hist_len; ++h) {
        ple_hist[size_t(h) * hc_dim + ch] = hist[h];
    }
}

// `Qwen4Exp` GDN output gate uses `sigmoid(z)` instead of `silu(z)` (`qwen4exp.cpp:489`!)
// Grid: (h_v, 1, 1), Block: (32, 1, 1)
__global__ void gdn_rms_norm_gated_sigmoid_f32(
    float* __restrict__ out,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    int dv_dim,
    float eps
) {
    const int hv = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    float* y = out + size_t(hv) * dv_dim;
    const float* zh = z + size_t(hv) * dv_dim;

    float sq = 0.0f;
    for (int d = lane; d < dv_dim; d += 32) sq += y[d] * y[d];
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(sq / float(dv_dim) + eps);
    for (int d = lane; d < dv_dim; d += 32) {
        const float zv = zh[d];
        y[d] = y[d] * scale * norm_w[d] * (1.0f / (1.0f + expf(-zv)));
    }
}

// `ADR-035`: Fused `gdn_rms_norm_gated_sigmoid_f32` + `Q8_1` activation quantization (`dv_dim % 32 == 0`),
// `0-ULP` bit-exact with `gdn_rms_norm_gated_sigmoid_f32` + `quantize_q8_1_f32` while saving 36 launches
// and `v_buf` global roundtrip before `ssm_out`!
// Grid: (hv, 1, 1), Block: (32, 1, 1)
__global__ void gdn_rms_norm_gated_sigmoid_quant_q8_1_f32(
    const float* __restrict__ in_y,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    BlockQ8_1* __restrict__ out_xq,
    int dv_dim,
    float eps
) {
    const int hv = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const float* y = in_y + size_t(hv) * dv_dim;
    const float* zh = z + size_t(hv) * dv_dim;
    const int blk_per_h = dv_dim >> 5;

    float sq = 0.0f;
    for (int d = lane; d < dv_dim; d += 32) sq += y[d] * y[d];
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(sq / float(dv_dim) + eps);

    for (int b = 0; b < blk_per_h; ++b) {
        const int d_idx = b * 32 + lane;
        const float zv = zh[d_idx];
        const float val = y[d_idx] * scale * norm_w[d_idx] * (1.0f / (1.0f + expf(-zv)));
        const float amax = warp_reduce_max(fabsf(val));
        const float sum_x = warp_reduce_sum(val);
        const float d_q = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        const int8_t qs = int8_t(max(-127, min(127, q)));

        BlockQ8_1& dst = out_xq[hv * blk_per_h + b];
        dst.qs[lane] = qs;
        if (lane == 0) {
            dst.ds = __floats2half2_rn(
                fminf(d_q, 65504.0f),
                fminf(fmaxf(sum_x, -65504.0f), 65504.0f)
            );
        }
    }
}

// QSA indexer prep + block pooling (`idx_dim = 128`):
// `blockIdx.y = 0..n_idx_head-1`: RMSNorm + NeoX RoPE on `idx_q[t, h, :]`
// `blockIdx.y = n_idx_head`: store `idx_k_raw[t, :]` as F16 into `idx_k_cache[pos, :]`, and if `(pos + 1) % pool == 0`,
// mean-pool `pool` F16 raw keys, RMSNorm with `idx_k_norm`, NeoX-rotate to `pos - (pool - 1)`, store F16 into `idx_pooled[blk, :]`!
// Grid: (n_tok, n_idx_head + 1, 1), Block: (128, 1, 1)
__global__ void qwen4exp_qsa_idx_prep_pool_f32(
    float* __restrict__ idx_q,              // [n_tok, q_in_stride]
    const float* __restrict__ idx_k_raw,    // [n_tok, k_in_stride]
    const float* __restrict__ idx_q_norm,   // [idx_dim]
    const float* __restrict__ idx_k_norm,   // [idx_dim]
    const float* __restrict__ inv_freqs,    // [rope_dim / 2]
    half* __restrict__ idx_k_cache,         // [max_ctx, idx_dim]
    half* __restrict__ idx_pooled,          // [max_ctx / pool, idx_dim]
    int n_idx_head,
    int idx_dim,
    int rope_dim,
    int pool,
    float eps,
    int start_pos,
    const int* __restrict__ pos_dev,
    float* __restrict__ idx_q_out,          // optional non-aliasing [n_tok, n_idx_head * idx_dim] (null -> in-place `idx_q`)
    int packed_stride                       // 0 = contiguous separate inputs; >0 = packed `[n_tok, packed_stride]` stride
) {
    const int t = int(blockIdx.x);
    const int part = int(blockIdx.y);
    const int i = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int half_rope = rope_dim >> 1;
    const size_t q_in_stride = (packed_stride > 0) ? size_t(packed_stride) : size_t(n_idx_head * idx_dim);
    const size_t k_in_stride = (packed_stride > 0) ? size_t(packed_stride) : size_t(idx_dim);
    __shared__ float ws[4];
    __shared__ float buf[128];

    if (part < n_idx_head) {
        const float* qh_in = idx_q + size_t(t) * q_in_stride + size_t(part) * idx_dim;
        float* qh_dst = (idx_q_out ? idx_q_out : idx_q) + (size_t(t) * n_idx_head + part) * idx_dim;
        const float v = (i < idx_dim) ? qh_in[i] : 0.0f;
        float ss = warp_reduce_sum(v * v);
        if ((i & 31) == 0) ws[i >> 5] = ss;
        __syncthreads();
        if (i < 32) {
            const float tot = warp_reduce_sum((i < 4) ? ws[i] : 0.0f);
            if (i == 0) ws[0] = rsqrtf(tot / float(idx_dim) + eps);
        }
        __syncthreads();
        if (i < idx_dim) buf[i] = v * ws[0] * idx_q_norm[i];
        __syncthreads();
        if (i < idx_dim) {
            float out = buf[i];
            if (i < rope_dim) {
                const int k = i % half_rope;
                float s, c;
                sincosf(float(pos) * inv_freqs[k], &s, &c);
                const float x0 = buf[k], x1 = buf[k + half_rope];
                out = (i < half_rope) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            qh_dst[i] = out;
        }
    } else {
        if (i < idx_dim) {
            idx_k_cache[size_t(pos) * idx_dim + i] = __float2half_rn(idx_k_raw[size_t(t) * k_in_stride + i]);
        }
        if ((pos + 1) % pool != 0) return;
        float v = 0.0f;
        if (i < idx_dim) {
            const int p0 = pos - (pool - 1);
            for (int m = 0; m < pool; ++m) {
                const int pm = p0 + m;
                const half hv = (pm >= (pos - t))
                    ? __float2half_rn(idx_k_raw[size_t(pm - (pos - t)) * k_in_stride + i])
                    : idx_k_cache[size_t(pm) * idx_dim + i];
                v += __half2float(hv);
            }
            v *= 1.0f / float(pool);
        }
        float ss = warp_reduce_sum(v * v);
        if ((i & 31) == 0) ws[i >> 5] = ss;
        __syncthreads();
        if (i < 32) {
            const float tot = warp_reduce_sum((i < 4) ? ws[i] : 0.0f);
            if (i == 0) ws[0] = rsqrtf(tot / float(idx_dim) + eps);
        }
        __syncthreads();
        if (i < idx_dim) buf[i] = v * ws[0] * idx_k_norm[i];
        __syncthreads();
        if (i < idx_dim) {
            float out = buf[i];
            const int p_first = pos - (pool - 1);
            if (i < rope_dim) {
                const int k = i % half_rope;
                float s, c;
                sincosf(float(p_first) * inv_freqs[k], &s, &c);
                const float x0 = buf[k], x1 = buf[k + half_rope];
                out = (i < half_rope) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            const int blk_j = (pos + 1) / pool - 1;
            idx_pooled[size_t(blk_j) * idx_dim + i] = __float2half_rn(out);
        }
    }
}

// `ADR-036`: Fused `split_q_gate + q_rms_norm + k_rms_norm + NeoX_RoPE + write_kv_cache_f16` (`0-ULP` exact!):
// Collapses 5 sequential kernel launches per QSA layer (`60` launches/token across 12 QSA layers!) and
// 4 global-memory roundtrips of `Q`/`K` into a single 1-warp-per-head kernel (`head_dim <= 256`).
// Grid: (n_head + 2 * n_head_kv, n_tok, 1), Block: (32, 1, 1)
__global__ void qwen4exp_qsa_prep_qkv_f16_f32(
    const float* __restrict__ qg_in,        // [n_tok, qg_stride]
    const float* __restrict__ k_in,         // [n_tok, kv_stride]
    const float* __restrict__ v_in,         // [n_tok, kv_stride]
    const float* __restrict__ q_norm,       // [head_dim]
    const float* __restrict__ k_norm,       // [head_dim]
    const float* __restrict__ inv_freqs,    // [rope_dim / 2]
    float* __restrict__ q_out,              // [n_tok, n_head * head_dim]
    float* __restrict__ gate_out,           // [n_tok, n_head * head_dim]
    half* __restrict__ k_cache,             // [max_ctx, n_head_kv * head_dim]
    half* __restrict__ v_cache,             // [max_ctx, n_head_kv * head_dim]
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float eps,
    int start_pos,
    const int* __restrict__ pos_dev,
    int packed_stride                       // 0 = separate contiguous buffers; >0 = packed `[n_tok, packed_stride]`
) {
    const int role = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_head_kv * head_dim;
    const size_t qg_stride = (packed_stride > 0) ? size_t(packed_stride) : size_t(2 * q_dim);
    const size_t kv_stride = (packed_stride > 0) ? size_t(packed_stride) : size_t(kv_dim);
    const int half_rope = rope_dim >> 1;
    __shared__ float sh_vec[256];

    if (role < n_head) {
        const int h = role;
        const float* src = qg_in + size_t(tok) * qg_stride + size_t(h) * (2 * head_dim);
        float* g_dst = gate_out + (size_t(tok) * n_head + h) * head_dim;
        float* q_dst = q_out + (size_t(tok) * n_head + h) * head_dim;

        float sq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            const float v = src[i];
            g_dst[i] = src[head_dim + i];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        const float scale = rsqrtf(sq / float(head_dim) + eps);
        for (int i = lane; i < head_dim; i += 32) {
            sh_vec[i] = src[i] * (scale * q_norm[i]);
        }
        __syncwarp();
        if (rope_dim > 0) {
            for (int pair = lane; pair < half_rope; pair += 32) {
                const float angle = float(pos) * inv_freqs[pair];
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = sh_vec[pair];
                const float x1 = sh_vec[pair + half_rope];
                sh_vec[pair] = x0 * c - x1 * s;
                sh_vec[pair + half_rope] = x0 * s + x1 * c;
            }
            __syncwarp();
        }
        for (int i = lane; i < head_dim; i += 32) {
            q_dst[i] = sh_vec[i];
        }
    } else if (role < n_head + n_head_kv) {
        const int kh = role - n_head;
        const float* src = k_in + size_t(tok) * kv_stride + size_t(kh) * head_dim;
        half* k_dst = k_cache + size_t(pos) * kv_dim + size_t(kh) * head_dim;

        float sq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            const float v = src[i];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        const float scale = rsqrtf(sq / float(head_dim) + eps);
        for (int i = lane; i < head_dim; i += 32) {
            sh_vec[i] = src[i] * (scale * k_norm[i]);
        }
        __syncwarp();
        if (rope_dim > 0) {
            for (int pair = lane; pair < half_rope; pair += 32) {
                const float angle = float(pos) * inv_freqs[pair];
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = sh_vec[pair];
                const float x1 = sh_vec[pair + half_rope];
                sh_vec[pair] = x0 * c - x1 * s;
                sh_vec[pair + half_rope] = x0 * s + x1 * c;
            }
            __syncwarp();
        }
        for (int i = lane; i < head_dim; i += 32) {
            k_dst[i] = __float2half(sh_vec[i]);
        }
    } else if (role < n_head + 2 * n_head_kv) {
        const int vh = role - (n_head + n_head_kv);
        const float* src = v_in + size_t(tok) * kv_stride + size_t(vh) * head_dim;
        half* v_dst = v_cache + size_t(pos) * kv_dim + size_t(vh) * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            v_dst[i] = __float2half(src[i]);
        }
    }
}

// `ADR-046` (`P3-2`) + `ADR-047`: Fused `split_q_gate + q_rms_norm + k_rms_norm + NeoX_RoPE + write_kv_cache_q8_0` (`0-ULP` exact!):
// Collapses 5 sequential kernel launches per QSA layer (`-40` launches/token across 10 QSA layers!) into a single
// 1-warp-per-head kernel (`head_dim <= 256`, `head_dim % 32 == 0`) with identical `write_kv_cache_q8_0` rounding!
// Grid: (n_head + 2 * n_head_kv, n_tok, 1), Block: (32, 1, 1)
__global__ void qwen4exp_qsa_prep_qkv_q8_0_f32(
    const float* __restrict__ qg_in,        // [n_tok, qg_stride]
    const float* __restrict__ k_in,         // [n_tok, kv_stride]
    const float* __restrict__ v_in,         // [n_tok, kv_stride]
    const float* __restrict__ q_norm,       // [head_dim]
    const float* __restrict__ k_norm,       // [head_dim]
    const float* __restrict__ inv_freqs,    // [rope_dim / 2]
    float* __restrict__ q_out,              // [n_tok, n_head * head_dim]
    float* __restrict__ gate_out,           // [n_tok, n_head * head_dim]
    BlockQ8_0* __restrict__ k_cache,        // [max_ctx, (n_head_kv * head_dim) / 32]
    BlockQ8_0* __restrict__ v_cache,        // [max_ctx, (n_head_kv * head_dim) / 32]
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float eps,
    int start_pos,
    const int* __restrict__ pos_dev,
    int packed_stride                       // 0 = separate contiguous buffers; >0 = packed `[n_tok, packed_stride]`
) {
    const int role = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int q_dim = n_head * head_dim;
    const int kv_dim = n_head_kv * head_dim;
    const size_t qg_stride = (packed_stride > 0) ? size_t(packed_stride) : size_t(2 * q_dim);
    const size_t kv_stride = (packed_stride > 0) ? size_t(packed_stride) : size_t(kv_dim);
    const int head_blks = head_dim >> 5;
    const int kv_blks = kv_dim >> 5;
    const int half_rope = rope_dim >> 1;
    __shared__ float sh_vec[256];

    if (role < n_head) {
        const int h = role;
        const float* src = qg_in + size_t(tok) * qg_stride + size_t(h) * (2 * head_dim);
        float* g_dst = gate_out + (size_t(tok) * n_head + h) * head_dim;
        float* q_dst = q_out + (size_t(tok) * n_head + h) * head_dim;

        float sq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            const float v = src[i];
            g_dst[i] = src[head_dim + i];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        const float scale = rsqrtf(sq / float(head_dim) + eps);
        for (int i = lane; i < head_dim; i += 32) {
            sh_vec[i] = src[i] * (scale * q_norm[i]);
        }
        __syncwarp();
        if (rope_dim > 0) {
            for (int pair = lane; pair < half_rope; pair += 32) {
                const float angle = float(pos) * inv_freqs[pair];
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = sh_vec[pair];
                const float x1 = sh_vec[pair + half_rope];
                sh_vec[pair] = x0 * c - x1 * s;
                sh_vec[pair + half_rope] = x0 * s + x1 * c;
            }
            __syncwarp();
        }
        for (int i = lane; i < head_dim; i += 32) {
            q_dst[i] = sh_vec[i];
        }
    } else if (role < n_head + n_head_kv) {
        const int kh = role - n_head;
        const float* src = k_in + size_t(tok) * kv_stride + size_t(kh) * head_dim;
        BlockQ8_0* k_dst = k_cache + size_t(pos) * kv_blks + size_t(kh) * head_blks;

        float sq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            const float v = src[i];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        const float scale = rsqrtf(sq / float(head_dim) + eps);
        for (int i = lane; i < head_dim; i += 32) {
            sh_vec[i] = src[i] * (scale * k_norm[i]);
        }
        __syncwarp();
        if (rope_dim > 0) {
            for (int pair = lane; pair < half_rope; pair += 32) {
                const float angle = float(pos) * inv_freqs[pair];
                float s, c;
                sincosf(angle, &s, &c);
                const float x0 = sh_vec[pair];
                const float x1 = sh_vec[pair + half_rope];
                sh_vec[pair] = x0 * c - x1 * s;
                sh_vec[pair + half_rope] = x0 * s + x1 * c;
            }
            __syncwarp();
        }
        for (int b = 0; b < head_blks; ++b) {
            const float kv = sh_vec[b * 32 + lane];
            const float amax = warp_reduce_max(fabsf(kv));
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            k_dst[b].qs[lane] = int8_t(max(-127, min(127, int(roundf(kv * id)))));
            if (lane == 0) k_dst[b].d = __float2half(d);
        }
    } else if (role < n_head + 2 * n_head_kv) {
        const int vh = role - (n_head + n_head_kv);
        const float* src = v_in + size_t(tok) * kv_stride + size_t(vh) * head_dim;
        BlockQ8_0* v_dst = v_cache + size_t(pos) * kv_blks + size_t(vh) * head_blks;
        for (int b = 0; b < head_blks; ++b) {
            const float kv = src[b * 32 + lane];
            const float amax = warp_reduce_max(fabsf(kv));
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            v_dst[b].qs[lane] = int8_t(max(-127, min(127, int(roundf(kv * id)))));
            if (lane == 0) v_dst[b].d = __float2half(d);
        }
    }
}

// `ADR-036`: Multi-CTA parallel QSA block scorer (`Grid = (32, n_tok, 1), Block = (128, 1, 1)` = 128 warps
// instead of 4 warps on 1 SM!), `0-ULP` bit-exact with `qwen4exp_qsa_select_blocks_f32`!
__global__ void qwen4exp_qsa_score_blocks_f32(
    const float* __restrict__ idx_q,        // [n_tok, n_idx_head, idx_dim]
    const half* __restrict__ idx_pooled,    // [max_blocks, idx_dim]
    float* __restrict__ scores_buf,         // [n_tok, max_blocks]
    uint8_t* __restrict__ allowed_buf,      // [n_tok, max_blocks]
    int n_idx_head,
    int idx_dim,
    int pool,
    int top_blocks,
    int max_blocks,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    if (pool <= 0) return;
    const int t = int(blockIdx.y);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int n_vis = (pos + 1) / pool;
    if (n_vis <= top_blocks) return;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = int(blockIdx.x) * 4 + (tid >> 5);
    const int total_warps = int(gridDim.x) * 4;
    const int gtid = int(blockIdx.x) * 128 + tid;
    const int total_threads = int(gridDim.x) * 128;

    float* sc_row = scores_buf + size_t(t) * max_blocks;
    uint8_t* al_row = allowed_buf + size_t(t) * max_blocks;
    for (int b = gtid; b < n_vis; b += total_threads) {
        al_row[b] = 0;
    }

    const float idx_scale = rsqrtf(float(idx_dim));
    const float* qt = idx_q + size_t(t) * n_idx_head * idx_dim;
    for (int b = wid; b < n_vis; b += total_warps) {
        const half* pk = idx_pooled + size_t(b) * idx_dim;
        float sc = 0.0f;
        for (int h = 0; h < n_idx_head; ++h) {
            const float* qh = qt + size_t(h) * idx_dim;
            float dot = 0.0f;
            for (int j = lane; j < idx_dim; j += 32) {
                dot = fmaf(qh[j], __half2float(__ldg(&pk[j])), dot);
            }
            dot = warp_reduce_sum(dot);
            sc += fmaxf(dot, 0.0f) * idx_scale;
        }
        if (lane == 0) sc_row[b] = sc;
    }
}

// `ADR-036`: Parallel `O(1)`-barrier exact rank-count top-`top_blocks` selector (`Grid = (8, n_tok, 1), Block = (256, 1, 1)`).
// Replaces the 512-iteration serial barrier loop in `qwen4exp_qsa_select_blocks_f32` (`1,024` `__syncthreads()` on 1 SM!)
// while preserving the exact strict total order `(sc[j] > sc[b]) || (sc[j] == sc[b] && j < b)` (`0-ULP` bit-exact!).
__global__ void __launch_bounds__(256) qwen4exp_qsa_select_from_scores_f32(
    const float* __restrict__ scores_buf,   // [n_tok, max_blocks]
    uint8_t* __restrict__ allowed_buf,      // [n_tok, max_blocks]
    int pool,
    int top_blocks,
    int max_blocks,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    if (pool <= 0) return;
    const int t = int(blockIdx.y);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int n_vis = (pos + 1) / pool;
    if (n_vis <= top_blocks) return;

    const int tid = int(threadIdx.x);
    const int gtid = int(blockIdx.x) * 256 + tid;
    const int gstride = int(gridDim.x) * 256;
    const float* sc_row = scores_buf + size_t(t) * max_blocks;
    uint8_t* al_row = allowed_buf + size_t(t) * max_blocks;

    __shared__ float sh_sc[2048];
    for (int b_base = 0; b_base < n_vis; b_base += gstride) {
        const int b = b_base + gtid;
        const bool active = (b < n_vis);
        const float my_v = active ? __ldg(&sc_row[b]) : 0.0f;
        int better = 0;

        for (int tile = 0; tile < n_vis; tile += 2048) {
            const int tile_len = min(2048, n_vis - tile);
            for (int i = tid; i < tile_len; i += 256) {
                sh_sc[i] = __ldg(&sc_row[tile + i]);
            }
            __syncthreads();

            if (active) {
                for (int i = 0; i < tile_len; ++i) {
                    const float vj = sh_sc[i];
                    const int j = tile + i;
                    if (vj > my_v || (vj == my_v && j < b)) {
                        ++better;
                    }
                }
            }
            __syncthreads();
        }

        if (active) {
            al_row[b] = (better < top_blocks) ? uint8_t(1) : uint8_t(0);
        }
    }
}

// QSA sparse block selection (`n_vis_blocks > top_blocks` -> marks top-`top_blocks` blocks in `allowed[t, 0..n_vis_blocks]`):
// Grid: (n_tok, 1, 1), Block: (128, 1, 1)
__global__ void qwen4exp_qsa_select_blocks_f32(
    const float* __restrict__ idx_q,        // [n_tok, n_idx_head, idx_dim]
    const half* __restrict__ idx_pooled,    // [max_blocks, idx_dim]
    float* __restrict__ scores_buf,         // [n_tok, max_blocks]
    uint8_t* __restrict__ allowed_buf,      // [n_tok, max_blocks]
    int n_idx_head,
    int idx_dim,
    int pool,
    int top_blocks,
    int max_blocks,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    if (pool <= 0) return;
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5; // 0..3
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int n_vis = (pos + 1) / pool;
    if (n_vis <= top_blocks) return;

    float* sc_row = scores_buf + size_t(t) * max_blocks;
    uint8_t* al_row = allowed_buf + size_t(t) * max_blocks;
    for (int b = tid; b < n_vis; b += 128) {
        al_row[b] = 0;
    }
    __syncthreads();

    const float idx_scale = rsqrtf(float(idx_dim));
    const float* qt = idx_q + size_t(t) * n_idx_head * idx_dim;
    for (int b = wid; b < n_vis; b += 4) {
        const half* pk = idx_pooled + size_t(b) * idx_dim;
        float sc = 0.0f;
        for (int h = 0; h < n_idx_head; ++h) {
            const float* qh = qt + size_t(h) * idx_dim;
            float dot = 0.0f;
            for (int j = lane; j < idx_dim; j += 32) {
                dot = fmaf(qh[j], __half2float(pk[j]), dot);
            }
            dot = warp_reduce_sum(dot);
            sc += fmaxf(dot, 0.0f) * idx_scale;
        }
        if (lane == 0) sc_row[b] = sc;
    }
    __syncthreads();

    __shared__ float sh_v[4];
    __shared__ int sh_i[4];
    for (int k = 0; k < top_blocks; ++k) {
        float best_v = -CUDART_INF_F;
        int best_i = 0x7fffffff;
        for (int b = tid; b < n_vis; b += 128) {
            if (al_row[b] == 0) {
                const float v = sc_row[b];
                if (v > best_v || (v == best_v && b < best_i)) {
                    best_v = v;
                    best_i = b;
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sh_v[wid] = best_v;
            sh_i[wid] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float wv = sh_v[0];
            int wi = sh_i[0];
            for (int w = 1; w < 4; ++w) {
                if (sh_v[w] > wv || (sh_v[w] == wv && sh_i[w] < wi)) {
                    wv = sh_v[w];
                    wi = sh_i[w];
                }
            }
            if (wi < n_vis) al_row[wi] = 1;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128) qwen4exp_qsa_sparse_attn_f16_kv(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const uint8_t* __restrict__ allowed_buf,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pool,
    int top_blocks,
    int max_blocks,
    float attn_scale,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);

    const int kv_h = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * head_dim;
    const int cur_pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int n_vis = (pool > 0) ? ((cur_pos + 1) / pool) : 0;
    const bool use_mask = (pool > 0) && (n_vis > top_blocks);
    const uint8_t* al_row = allowed_buf + size_t(tok) * max_blocks;

    const float* q_vec = q + (size_t(tok) * n_head + h) * head_dim;
    float q_reg[8] = {0.0f};
    float o_reg[8] = {0.0f};
    const int elems_per_lane = (head_dim + 31) >> 5;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = e * 32 + lane;
        if (d < head_dim) q_reg[e] = q_vec[d];
    }

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;

    if (head_dim == 256) {
        for (int p = warp_id; p <= cur_pos; p += 4) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const half* kp = k_cache + size_t(p) * kv_dim + size_t(kv_h) * 256;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dot += q_reg[e] * __half2float(__ldg(&kp[e * 32 + lane]));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const half* vp = v_cache + size_t(p) * kv_dim + size_t(kv_h) * 256;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_reg[e] = o_reg[e] * alpha + weight * __half2float(__ldg(&vp[e * 32 + lane]));
            }
        }
    } else if (head_dim == 128) {
        for (int p = warp_id; p <= cur_pos; p += 4) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const half* kp = k_cache + size_t(p) * kv_dim + size_t(kv_h) * 128;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                dot += q_reg[e] * __half2float(__ldg(&kp[e * 32 + lane]));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const half* vp = v_cache + size_t(p) * kv_dim + size_t(kv_h) * 128;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o_reg[e] = o_reg[e] * alpha + weight * __half2float(__ldg(&vp[e * 32 + lane]));
            }
        }
    } else {
        for (int p = warp_id; p <= cur_pos; p += 4) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const half* kp = k_cache + size_t(p) * kv_dim + size_t(kv_h) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = e * 32 + lane;
                if (d < head_dim) dot += q_reg[e] * __half2float(__ldg(&kp[d]));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const half* vp = v_cache + size_t(p) * kv_dim + size_t(kv_h) * head_dim;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = e * 32 + lane;
                if (d < head_dim) o_reg[e] = o_reg[e] * alpha + weight * __half2float(__ldg(&vp[d]));
            }
        }
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4 * 256];
    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = e * 32 + lane;
        if (d < head_dim) smem_o[warp_id * 256 + d] = o_reg[e];
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_max = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float l_sum = 0.0f;
        float w_scale[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_scale[w] = (smem_l[w] > 0.0f) ? expf(smem_m[w] - m_max) : 0.0f;
            l_sum += smem_l[w] * w_scale[w];
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* out_vec = out + (size_t(tok) * n_head + h) * head_dim;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = e * 32 + lane;
            if (d < head_dim) {
                const float acc = smem_o[0 * 256 + d] * w_scale[0]
                                + smem_o[1 * 256 + d] * w_scale[1]
                                + smem_o[2 * 256 + d] * w_scale[2]
                                + smem_o[3 * 256 + d] * w_scale[3];
                out_vec[d] = acc * inv_l;
            }
        }
    }
}

__global__ void __launch_bounds__(128) qwen4exp_qsa_sparse_attn_q8_0_kv(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_cache,
    const BlockQ8_0* __restrict__ v_cache,
    const uint8_t* __restrict__ allowed_buf,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pool,
    int top_blocks,
    int max_blocks,
    float attn_scale,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);

    const int kv_h = h / (n_head / n_head_kv);
    const int kv_blks_per_tok = (n_head_kv * head_dim) >> 5;
    const int head_blks = head_dim >> 5;
    const int cur_pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int n_vis = (pool > 0) ? ((cur_pos + 1) / pool) : 0;
    const bool use_mask = (pool > 0) && (n_vis > top_blocks);
    const uint8_t* al_row = allowed_buf + size_t(tok) * max_blocks;

    const float* q_vec = q + (size_t(tok) * n_head + h) * head_dim;
    float q_reg[8] = {0.0f};
    float o_reg[8] = {0.0f};
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < head_blks) q_reg[b] = q_vec[b * 32 + lane];
    }

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;

    if (head_blks == 8) {
        for (int p = warp_id; p <= cur_pos; p += 4) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const BlockQ8_0* kp = k_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * 8;
            float dot = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                dot += q_reg[b] * (__half2float(kp[b].d) * float(kp[b].qs[lane]));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const BlockQ8_0* vp = v_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * 8;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                o_reg[b] = o_reg[b] * alpha + weight * (__half2float(vp[b].d) * float(vp[b].qs[lane]));
            }
        }
    } else {
        for (int p = warp_id; p <= cur_pos; p += 4) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const BlockQ8_0* kp = k_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * head_blks;
            float dot = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < head_blks) {
                    dot += q_reg[b] * (__half2float(kp[b].d) * float(kp[b].qs[lane]));
                }
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const BlockQ8_0* vp = v_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * head_blks;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < head_blks) {
                    o_reg[b] = o_reg[b] * alpha + weight * (__half2float(vp[b].d) * float(vp[b].qs[lane]));
                }
            }
        }
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4 * 256];
    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < head_blks) smem_o[warp_id * 256 + b * 32 + lane] = o_reg[b];
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_max = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float l_sum = 0.0f;
        float w_scale[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_scale[w] = (smem_l[w] > 0.0f) ? expf(smem_m[w] - m_max) : 0.0f;
            l_sum += smem_l[w] * w_scale[w];
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* out_vec = out + (size_t(tok) * n_head + h) * head_dim;
        for (int b = 0; b < head_blks; ++b) {
            const int d = b * 32 + lane;
            const float acc = smem_o[0 * 256 + d] * w_scale[0]
                            + smem_o[1 * 256 + d] * w_scale[1]
                            + smem_o[2 * 256 + d] * w_scale[2]
                            + smem_o[3 * 256 + d] * w_scale[3];
            out_vec[d] = acc * inv_l;
        }
    }
}

// `ADR-036`: Split-KV Flash-Decoding QSA Sparse Attention (`Grid = (n_head, n_tok, n_splits), Block = (32, 4, 1)`).
// Expands 24 single-head CTAs -> `24 * 8 = 192` CTAs across all 128 SMs on RTX 4090 (`32` warps per head!),
// with identical `n_splits = 8` for both `n_tok == 1` decode and `n_tok <= 16` speculative verification (`0-ULP` spec determinism!).
__global__ void __launch_bounds__(128) qwen4exp_qsa_sparse_attn_f16_split_kv(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const uint8_t* __restrict__ allowed_buf,
    float* __restrict__ part_out,           // [n_tok, n_head, n_splits, 2 + 256] (`m`, `l`, `o[0..head_dim]`)
    int n_head,
    int n_head_kv,
    int head_dim,
    int pool,
    int top_blocks,
    int max_blocks,
    float attn_scale,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int split_id = int(blockIdx.z);
    const int n_splits = int(gridDim.z);
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);

    const int kv_h = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * head_dim;
    const int cur_pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int n_vis = (pool > 0) ? ((cur_pos + 1) / pool) : 0;
    const bool use_mask = (pool > 0) && (n_vis > top_blocks);
    const uint8_t* al_row = allowed_buf + size_t(tok) * max_blocks;

    const float* q_vec = q + (size_t(tok) * n_head + h) * head_dim;
    float q_reg[8] = {0.0f};
    float o_reg[8] = {0.0f};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = e * 32 + lane;
        if (d < head_dim) q_reg[e] = q_vec[d];
    }

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;
    const int stream_id = split_id * 4 + warp_id;
    const int stream_stride = n_splits * 4;

    if (head_dim == 256) {
        for (int p = stream_id; p <= cur_pos; p += stream_stride) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const half* kp = k_cache + size_t(p) * kv_dim + size_t(kv_h) * 256;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dot += q_reg[e] * __half2float(__ldg(&kp[e * 32 + lane]));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const half* vp = v_cache + size_t(p) * kv_dim + size_t(kv_h) * 256;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_reg[e] = o_reg[e] * alpha + weight * __half2float(__ldg(&vp[e * 32 + lane]));
            }
        }
    } else {
        for (int p = stream_id; p <= cur_pos; p += stream_stride) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const half* kp = k_cache + size_t(p) * kv_dim + size_t(kv_h) * head_dim;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = e * 32 + lane;
                if (d < head_dim) dot += q_reg[e] * __half2float(__ldg(&kp[d]));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const half* vp = v_cache + size_t(p) * kv_dim + size_t(kv_h) * head_dim;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = e * 32 + lane;
                if (d < head_dim) o_reg[e] = o_reg[e] * alpha + weight * __half2float(__ldg(&vp[d]));
            }
        }
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4 * 256];
    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = e * 32 + lane;
        if (d < head_dim) smem_o[warp_id * 256 + d] = o_reg[e];
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_max = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float l_sum = 0.0f;
        float w_scale[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_scale[w] = (smem_l[w] > 0.0f) ? expf(smem_m[w] - m_max) : 0.0f;
            l_sum += smem_l[w] * w_scale[w];
        }
        float* dst_p = part_out + ((size_t(tok) * n_head + h) * n_splits + split_id) * 258;
        if (lane == 0) {
            dst_p[0] = (l_sum > 0.0f) ? m_max : -CUDART_INF_F;
            dst_p[1] = l_sum;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = e * 32 + lane;
            if (d < head_dim) {
                dst_p[2 + d] = smem_o[0 * 256 + d] * w_scale[0]
                             + smem_o[1 * 256 + d] * w_scale[1]
                             + smem_o[2 * 256 + d] * w_scale[2]
                             + smem_o[3 * 256 + d] * w_scale[3];
            }
        }
    }
}

// `ADR-046` (`P3-2`): Split-KV Flash-Decoding QSA Sparse Attention for `Q8_0` KV cache!
// Expands 16 single-head CTAs -> `16 * 8 = 128` CTAs saturating all 40 SMs on T4 (`+ __ldg`),
// writing `[n_tok, n_head, n_splits, 258]` merged deterministically by `qwen4exp_qsa_sparse_attn_merge_f32`!
__global__ void __launch_bounds__(128) qwen4exp_qsa_sparse_attn_q8_0_split_kv(
    const float* __restrict__ q,
    const BlockQ8_0* __restrict__ k_cache,
    const BlockQ8_0* __restrict__ v_cache,
    const uint8_t* __restrict__ allowed_buf,
    float* __restrict__ part_out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pool,
    int top_blocks,
    int max_blocks,
    float attn_scale,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int split_id = int(blockIdx.z);
    const int n_splits = int(gridDim.z);
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);

    const int kv_h = h / (n_head / n_head_kv);
    const int kv_blks_per_tok = (n_head_kv * head_dim) >> 5;
    const int head_blks = head_dim >> 5;
    const int cur_pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int n_vis = (pool > 0) ? ((cur_pos + 1) / pool) : 0;
    const bool use_mask = (pool > 0) && (n_vis > top_blocks);
    const uint8_t* al_row = allowed_buf + size_t(tok) * max_blocks;

    const float* q_vec = q + (size_t(tok) * n_head + h) * head_dim;
    float q_reg[8] = {0.0f};
    float o_reg[8] = {0.0f};
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < head_blks) q_reg[b] = q_vec[b * 32 + lane];
    }

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;
    const int stream_id = split_id * 4 + warp_id;
    const int stream_stride = n_splits * 4;

    if (head_blks == 8) {
        for (int p = stream_id; p <= cur_pos; p += stream_stride) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const BlockQ8_0* kp = k_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * 8;
            float dot = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                dot += q_reg[b] * (__half2float(__ldg(&kp[b].d)) * float(__ldg(&kp[b].qs[lane])));
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const BlockQ8_0* vp = v_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * 8;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                o_reg[b] = o_reg[b] * alpha + weight * (__half2float(__ldg(&vp[b].d)) * float(__ldg(&vp[b].qs[lane])));
            }
        }
    } else {
        for (int p = stream_id; p <= cur_pos; p += stream_stride) {
            if (use_mask) {
                const int blk = p / pool;
                if (blk < n_vis && al_row[blk] == 0) continue;
            }
            const BlockQ8_0* kp = k_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * head_blks;
            float dot = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < head_blks) {
                    dot += q_reg[b] * (__half2float(__ldg(&kp[b].d)) * float(__ldg(&kp[b].qs[lane])));
                }
            }
            dot = warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float weight = expf(dot - m_new);
            l_i = l_i * alpha + weight;
            m_i = m_new;

            const BlockQ8_0* vp = v_cache + size_t(p) * kv_blks_per_tok + size_t(kv_h) * head_blks;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < head_blks) {
                    o_reg[b] = o_reg[b] * alpha + weight * (__half2float(__ldg(&vp[b].d)) * float(__ldg(&vp[b].qs[lane])));
                }
            }
        }
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4 * 256];
    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < head_blks) smem_o[warp_id * 256 + b * 32 + lane] = o_reg[b];
    }
    __syncthreads();

    if (warp_id == 0) {
        const float m_max = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float l_sum = 0.0f;
        float w_scale[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_scale[w] = (smem_l[w] > 0.0f) ? expf(smem_m[w] - m_max) : 0.0f;
            l_sum += smem_l[w] * w_scale[w];
        }
        float* dst_p = part_out + ((size_t(tok) * n_head + h) * n_splits + split_id) * 258;
        if (lane == 0) {
            dst_p[0] = (l_sum > 0.0f) ? m_max : -CUDART_INF_F;
            dst_p[1] = l_sum;
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < head_blks) {
                const int d = b * 32 + lane;
                dst_p[2 + d] = smem_o[0 * 256 + d] * w_scale[0]
                             + smem_o[1 * 256 + d] * w_scale[1]
                             + smem_o[2 * 256 + d] * w_scale[2]
                             + smem_o[3 * 256 + d] * w_scale[3];
            }
        }
    }
}

// `ADR-036`: Deterministic 1-warp-per-head merge for `qwen4exp_qsa_sparse_attn_f16_split_kv` (`n_splits <= 16`).
// Grid: (n_head, n_tok, 1), Block: (32, 1, 1)
__global__ void __launch_bounds__(32) qwen4exp_qsa_sparse_attn_merge_f32(
    const float* __restrict__ part_out,     // [n_tok, n_head, n_splits, 258]
    float* __restrict__ out,                // [n_tok, n_head * head_dim]
    int n_head,
    int head_dim,
    int n_splits
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const float* base = part_out + (size_t(tok) * n_head + h) * n_splits * 258;

    float m_s[16];
    float l_s[16];
    float m_max = -CUDART_INF_F;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = base[s * 258 + 0];
        const float ls = base[s * 258 + 1];
        m_s[s] = ms;
        l_s[s] = ls;
        if (ls > 0.0f) m_max = fmaxf(m_max, ms);
    }
    float w_scale[16];
    float l_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = (l_s[s] > 0.0f) ? expf(m_s[s] - m_max) : 0.0f;
        w_scale[s] = ws;
        l_sum += l_s[s] * ws;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* out_vec = out + (size_t(tok) * n_head + h) * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            acc += base[s * 258 + 2 + d] * w_scale[s];
        }
        out_vec[d] = acc * inv_l;
    }
}

// ============================================================================
// 12. `Tencent Hy4-Flash` (`.strata` v1.0 `S_K` + `Q8_ROW` + `MLA` + `LatentMoE`)
// ============================================================================

struct BlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s; // d * sum(qs)
}; // 72 bytes
static_assert(sizeof(BlockQ8_1_G64) == 72, "BlockQ8_1_G64 size");

struct StrataExpertGpuEntry {
    uint16_t expert_id;
    uint8_t gu_code_id;
    uint8_t dn_code_id;
    uint16_t cluster_id;
    uint16_t flags;
    uint64_t body_offset;
    uint32_t body_bytes;
    uint32_t dn_offset;
    uint32_t aux0;
    uint32_t aux1;
}; // 32 bytes
static_assert(sizeof(StrataExpertGpuEntry) == 32, "StrataExpertGpuEntry size");

__constant__ int8_t c_s125_codebook[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};

__device__ __forceinline__ size_t sk_sb_bytes(int code) {
    switch (code) {
        case 0: return 48;  // S1.25
        case 1: return 58;  // S1.5
        case 2: return 70;  // S2_K
        case 3: return 102; // S3_K
        case 4: return 134; // S4_K
        case 5: return 166; // S5_K
        case 6: return 198; // S6_K
        case 8: return 262; // S8_K
        default: return 0;
    }
}

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
    const uint16_t bits = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

// Quantizes `x[n_rows, cols]` (`cols % 64 == 0`) into 64-element `BlockQ8_1_G64`:
// Grid: (ceil((cols / 64) / 2), n_rows, 1), Block: (32, 2, 1)
__global__ void quantize_q8_1_g64_f32(
    const float* __restrict__ x,
    BlockQ8_1_G64* __restrict__ out,
    int cols,
    int n_rows
) {
    const int n_b64 = cols >> 6;
    const int b64 = int(blockIdx.x) * 2 + int(threadIdx.y);
    const int row = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (b64 >= n_b64 || row >= n_rows) return;

    const float* src = x + size_t(row) * cols + b64 * 64;
    const float v0 = src[2 * lane];
    const float v1 = src[2 * lane + 1];
    const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * id)));
    const int q_sum = int(warp_reduce_sum(float(q0 + q1)));

    BlockQ8_1_G64& dst = out[size_t(row) * n_b64 + b64];
    dst.qs[2 * lane] = int8_t(q0);
    dst.qs[2 * lane + 1] = int8_t(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = d * float(q_sum);
    }
}

// Unpacks 8 weights (`g * 64 + sub * 8 + 0..7`, where `lane = g * 8 + sub`) of a 256-weight `S_K` superblock
// into two `int32` words (`q_lo4`, `q_hi4`) + `half_bias` (`0` for signed `S8_K`/`S1.5`/`S1.25`, `1.5..31.5` for `S2..S6`)!
__device__ __forceinline__ void unpack_sk_lane8(
    const uint8_t* __restrict__ sb_ptr,
    int sk_code,
    int lane,
    float& eff_scale,
    float& half_bias,
    int& q_lo4,
    int& q_hi4
) {
    const int g = lane >> 3;        // 0..3 (which 64-elem sub-group)
    const int sub = lane & 7;       // 0..7 (which 8-elem slice inside the 64-elem sub-group)
    const int elem0 = lane * 8;     // 0..248
    const float d_sb = load_f16_unaligned(sb_ptr);
    eff_scale = d_sb * (float(sb_ptr[2 + g]) * (1.0f / 255.0f));
    const uint8_t* pl = sb_ptr + 6;
    half_bias = 0.0f;

    int8_t w8[8];
    if (sk_code == 8) { // S8_K
#pragma unroll
        for (int j = 0; j < 8; ++j) w8[j] = int8_t(pl[elem0 + j]);
    } else if (sk_code == 4) { // S4_K
        half_bias = 7.5f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b = pl[(elem0 >> 1) + j];
            w8[2 * j + 0] = int8_t(b & 0x0Fu);
            w8[2 * j + 1] = int8_t(b >> 4);
        }
    } else if (sk_code == 5) { // S5_K
        half_bias = 15.5f;
        const uint8_t h = pl[128 + lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b = pl[(elem0 >> 1) + j];
            w8[2 * j + 0] = int8_t((b & 0x0Fu) | (((h >> (2 * j + 0)) & 1u) << 4));
            w8[2 * j + 1] = int8_t((b >> 4) | (((h >> (2 * j + 1)) & 1u) << 4));
        }
    } else if (sk_code == 6) { // S6_K
        half_bias = 31.5f;
        const uint8_t h0 = pl[128 + 2 * lane + 0];
        const uint8_t h1 = pl[128 + 2 * lane + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b = pl[(elem0 >> 1) + j];
            const uint8_t hi_pair = (j < 2) ? (h0 >> (4 * j)) : (h1 >> (4 * (j - 2)));
            w8[2 * j + 0] = int8_t((b & 0x0Fu) | ((hi_pair & 0x03u) << 4));
            w8[2 * j + 1] = int8_t((b >> 4) | (((hi_pair >> 2) & 0x03u) << 4));
        }
    } else if (sk_code == 2) { // S2_K
        half_bias = 1.5f;
        const uint8_t b0 = pl[2 * lane + 0];
        const uint8_t b1 = pl[2 * lane + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w8[j] = int8_t((b0 >> (2 * j)) & 0x03u);
            w8[4 + j] = int8_t((b1 >> (2 * j)) & 0x03u);
        }
    } else if (sk_code == 3) { // S3_K
        half_bias = 3.5f;
        const uint8_t b0 = pl[2 * lane + 0];
        const uint8_t b1 = pl[2 * lane + 1];
        const uint8_t h = pl[64 + lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w8[j] = int8_t(((b0 >> (2 * j)) & 0x03u) | (((h >> j) & 1u) << 2));
            w8[4 + j] = int8_t(((b1 >> (2 * j)) & 0x03u) | (((h >> (4 + j)) & 1u) << 2));
        }
    } else if (sk_code == 1) { // S1.5 (5 trits per byte)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = elem0 + j;
            int x = int(pl[idx / 5]);
            const int rem = idx % 5;
            for (int r = 0; r < rem; ++r) x /= 3;
            w8[j] = int8_t((x % 3) - 1);
        }
    } else { // S1.25 (`sk_code == 0`)
        const uint8_t fb = pl[40 + (g >> 1)];
        const uint8_t nib = (g & 1) ? (fb >> 4) : (fb & 0x0Fu);
        eff_scale *= (0.5f + float(nib) * (1.0f / 15.0f));
        // Each 8 elements = two 4-element codebook vectors (`vec_idx = 2 * lane + v`, `g40 = vec_idx >> 3`, `j5 = vec_idx & 7`)
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int vec_idx = 2 * lane + v;
            const int g40 = vec_idx >> 3;
            const int j5 = vec_idx & 7;
            const uint8_t* p5 = pl + g40 * 5;
            const uint64_t bits40 = uint64_t(p5[0]) | (uint64_t(p5[1]) << 8) | (uint64_t(p5[2]) << 16)
                                  | (uint64_t(p5[3]) << 24) | (uint64_t(p5[4]) << 32);
            const uint32_t cb_idx = uint32_t((bits40 >> (5 * j5)) & 0x1Fu);
            w8[4 * v + 0] = c_s125_codebook[cb_idx][0];
            w8[4 * v + 1] = c_s125_codebook[cb_idx][1];
            w8[4 * v + 2] = c_s125_codebook[cb_idx][2];
            w8[4 * v + 3] = c_s125_codebook[cb_idx][3];
        }
    }

    q_lo4 = int(uint8_t(w8[0])) | (int(uint8_t(w8[1])) << 8) | (int(uint8_t(w8[2])) << 16) | (int(uint8_t(w8[3])) << 24);
    q_hi4 = int(uint8_t(w8[4])) | (int(uint8_t(w8[5])) << 8) | (int(uint8_t(w8[6])) << 16) | (int(uint8_t(w8[7])) << 24);
    (void)sub;
}

// Trunk `S_K x BlockQ8_1_G64` `__dp4a` MMVQ (`n_tok = 1..8`):
// - `n_tok == 1 && rows >= 64`: `NR = 4` rows/warp (`16` rows/CTA, `Grid.x = ceil(rows / 16)`), reading `xq` ONCE per warp (`4x` activation reuse, zero `__syncthreads()`!)
// - `n_tok == 1 && rows < 64 && cols >= 1024`: 4-warp split-K (`Grid.x = rows`)
// - else: 1 row/warp (`Grid.x = ceil(rows / 4)`) across `1..n_tok` tokens
__global__ void __launch_bounds__(128, 4) mmvq_sk_q8_1_g64(
    const uint8_t* __restrict__ w,
    const BlockQ8_1_G64* __restrict__ xq,
    float* __restrict__ out,
    int sk_code,
    int rows,
    int cols,
    int n_tok
) {
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int n_sb = cols >> 8;
    const int n_b64 = cols >> 6;
    const size_t sb_bytes = sk_sb_bytes(sk_code);
    const size_t row_bytes = size_t(n_sb) * sb_bytes;
    const int g = lane >> 3;
    const int sub = lane & 7;

    if (n_tok == 1 && rows >= 64) {
        const int row0 = (int(blockIdx.x) * 4 + warp_id) * 4;
        if (row0 >= rows) return;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ8_1_G64& xb = xq[sb * 4 + g];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + 2 * sub;
            const int x0 = xqs[0], x1 = xqs[1];
            const float xd = xb.d, xs = xb.s;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rr = row0 + r;
                if (rr < rows) {
                    float eff_sc, half_bias;
                    int q0, q1;
                    unpack_sk_lane8(w + size_t(rr) * row_bytes + size_t(sb) * sb_bytes, sk_code, lane, eff_sc, half_bias, q0, q1);
                    int dot = dp4a_i8(q0, x0, 0);
                    dot = dp4a_i8(q1, x1, dot);
                    float term = eff_sc * xd * float(dot);
                    if (sub == 0 && half_bias != 0.0f) term -= eff_sc * half_bias * xs;
                    acc[r] += term;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sum = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < rows) out[row0 + r] = sum;
        }
        return;
    }

    if (n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)) {
        const int row = int(blockIdx.x);
        if (row >= rows) return;
        const uint8_t* w_row = w + size_t(row) * row_bytes;
        float acc = 0.0f;
        for (int sb = warp_id; sb < n_sb; sb += 4) {
            float eff_sc, half_bias;
            int q0, q1;
            unpack_sk_lane8(w_row + size_t(sb) * sb_bytes, sk_code, lane, eff_sc, half_bias, q0, q1);
            const BlockQ8_1_G64& xb = xq[sb * 4 + g];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + 2 * sub;
            int dot = dp4a_i8(q0, xqs[0], 0);
            dot = dp4a_i8(q1, xqs[1], dot);
            float term = eff_sc * xb.d * float(dot);
            if (sub == 0 && half_bias != 0.0f) {
                term -= eff_sc * half_bias * xb.s;
            }
            acc += term;
        }
        __shared__ float partial[3][32];
        if (warp_id > 0) partial[warp_id - 1][lane] = acc;
        __syncthreads();
        if (warp_id == 0) {
            acc += partial[0][lane] + partial[1][lane] + partial[2][lane];
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[row] = acc;
        }
        return;
    }

    const int row = int(blockIdx.x) * 4 + warp_id;
    if (row >= rows) return;
    const uint8_t* w_row = w + size_t(row) * row_bytes;
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int sb = 0; sb < n_sb; ++sb) {
        float eff_sc, half_bias;
        int q0, q1;
        unpack_sk_lane8(w_row + size_t(sb) * sb_bytes, sk_code, lane, eff_sc, half_bias, q0, q1);
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1_G64& xb = xq[size_t(t) * n_b64 + sb * 4 + g];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + 2 * sub;
            int dot = dp4a_i8(q0, xqs[0], 0);
            dot = dp4a_i8(q1, xqs[1], dot);
            float term = eff_sc * xb.d * float(dot);
            if (sub == 0 && half_bias != 0.0f) {
                term -= eff_sc * half_bias * xb.s;
            }
            acc[t] += term;
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

// Fused SwiGLU + `BlockQ8_1_G64` quantization (`cols % 64 == 0`), eliminating global `ff1` write+read on `Hy4` MLPs:
// Grid: (ceil((cols / 64) / 2), n_rows, 1), Block: (32, 2, 1)
__global__ void swiglu_quantize_g64_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_1_G64* __restrict__ out,
    int cols,
    int n_rows
) {
    const int n_b64 = cols >> 6;
    const int b64 = int(blockIdx.x) * 2 + int(threadIdx.y);
    const int row = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (b64 >= n_b64 || row >= n_rows) return;

    const size_t base = size_t(row) * cols + b64 * 64 + 2 * lane;
    const float g0 = gate[base], g1 = gate[base + 1];
    const float v0 = (g0 / (1.0f + expf(-g0))) * up[base];
    const float v1 = (g1 / (1.0f + expf(-g1))) * up[base + 1];
    const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * id)));
    const int q_sum = int(warp_reduce_sum(float(q0 + q1)));

    BlockQ8_1_G64& dst = out[size_t(row) * n_b64 + b64];
    dst.qs[2 * lane] = int8_t(q0);
    dst.qs[2 * lane + 1] = int8_t(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = d * float(q_sum);
    }
}

// Helper: unpacks `[64 rows x 32 cols]` of a `.strata` `S_K` (`0..=8`), `FMT_Q8ROW` (`100`), or `FMT_F32` (`101`) matrix
// at `k0` (`k0 % 32 == 0`) into `smem_w[64, WMMA_SMEM_STRIDE]`!
static __device__ __forceinline__ void dequant_hy4_tile_64x32_to_smem_f16(
    half* __restrict__ smem_w,
    const uint8_t* __restrict__ w_ptr,
    int sk_code,
    int row_base,
    int rows,
    int total_w_rows,
    int cols,
    int k0,
    int tid
) {
    const int r_local = tid >> 1;
    const int half_id = tid & 1;
    const int r = row_base + r_local;
    half* dst = smem_w + r_local * WMMA_SMEM_STRIDE + half_id * 16;

    if (r >= rows) {
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = __float2half(0.0f);
        return;
    }

    if (sk_code == 101) {
        const float* src = reinterpret_cast<const float*>(w_ptr) + size_t(r) * cols + k0 + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = __float2half(src[j]);
    } else if (sk_code == 100) {
        const float sc = reinterpret_cast<const float*>(w_ptr)[r];
        const int8_t* qr = reinterpret_cast<const int8_t*>(w_ptr + size_t(total_w_rows) * 4) + size_t(r) * cols + k0 + half_id * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = __float2half(sc * float(qr[j]));
    } else {
        const int n_sb = cols >> 8;
        const size_t sb_bytes = sk_sb_bytes(sk_code);
        const int sb = k0 >> 8;
        const int lane_base = ((k0 & 255) >> 3) + half_id * 2;
        const uint8_t* sb_ptr = w_ptr + (size_t(r) * n_sb + sb) * sb_bytes;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float eff_sc, half_bias;
            int q0, q1;
            unpack_sk_lane8(sb_ptr, sk_code, lane_base + m, eff_sc, half_bias, q0, q1);
            const int8_t* p0 = reinterpret_cast<const int8_t*>(&q0);
            const int8_t* p1 = reinterpret_cast<const int8_t*>(&q1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float r0 = (half_bias != 0.0f) ? float(uint8_t(p0[j])) : float(p0[j]);
                const float r1 = (half_bias != 0.0f) ? float(uint8_t(p1[j])) : float(p1[j]);
                dst[m * 8 + j] = __float2half((r0 - half_bias) * eff_sc);
                dst[m * 8 + 4 + j] = __float2half((r1 - half_bias) * eff_sc);
            }
        }
    }
}

// `P0-A`: `wmma` `64x32x32` FP16 Tensor Core GEMM for `.strata` `S_K` / `FMT_Q8ROW` / `FMT_F32` trunk projections!
// Grid: (ceil(rows / 64), ceil(n_tok / 32), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) wmma_hy4_sk_gemm_f32(
    const uint8_t* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    int sk_code,
    int rows,
    int cols,
    int n_tok
) {
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;
    const int tok_base = int(blockIdx.y) * 32;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) half smem_x[32 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) float smem_c[4 * 256];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        dequant_hy4_tile_64x32_to_smem_f16(smem_w, w_ptr, sk_code, row_base, rows, rows, cols, k0, tid);

#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int t_local = idx >> 5;
            const int c_local = idx & 31;
            const int t = tok_base + t_local;
            const float val = (t < n_tok) ? x[size_t(t) * cols + k0 + c_local] : 0.0f;
            smem_x[t_local * WMMA_SMEM_STRIDE + c_local] = __float2half(val);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b0, frag_b1;
            wmma::load_matrix_sync(frag_a, smem_w + (warp_id * 16) * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(frag_b0, smem_x + 0 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(frag_b1, smem_x + 16 * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::mma_sync(acc0, frag_a, frag_b0, acc0);
            wmma::mma_sync(acc1, frag_a, frag_b1, acc1);
        }
        __syncthreads();
    }

    float* warp_smem = smem_c + warp_id * 256;
    wmma::store_matrix_sync(warp_smem, acc0, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = row_base + warp_id * 16 + (idx >> 4);
        const int t = tok_base + (idx & 15);
        if (r < rows && t < n_tok) out[size_t(t) * rows + r] = warp_smem[idx];
    }
    __syncwarp();
    wmma::store_matrix_sync(warp_smem, acc1, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = row_base + warp_id * 16 + (idx >> 4);
        const int t = tok_base + 16 + (idx & 15);
        if (r < rows && t < n_tok) out[size_t(t) * rows + r] = warp_smem[idx];
    }
}

// `P0-A`: Grouped `LatentMoE` `wmma` `64x16x32` Tensor Core GEMM for `Hy4-Flash` prefill!
// Grid: (ceil(rows / 64), max_tiles, 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) wmma_hy4_latmoe_grouped_f32(
    const uint8_t* __restrict__ sec4_arena,
    const StrataExpertGpuEntry* __restrict__ layer_dir,
    const int32_t* __restrict__ rank_of_layer,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ exp_offs,
    const uint32_t* __restrict__ tile_offs,
    const uint32_t* __restrict__ sorted_ts,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    int is_down,
    int rows,
    int cols,
    int n_expert,
    int slot_count
) {
    const int tile_id = int(blockIdx.y);
    if (uint32_t(tile_id) >= tile_offs[n_expert]) return;

    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int tid = warp_id * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) half smem_x[16 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) float smem_c[4 * 256];
    __shared__ uint32_t s_ts[16];
    __shared__ uint32_t s_xrow[16];
    __shared__ int s_exp_id;
    __shared__ int s_valid_n;

    if (tid == 0) {
        int lo = 0, hi = n_expert - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_offs[mid]) <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        s_exp_id = lo;
        const uint32_t b_start = exp_offs[lo];
        const uint32_t b_end = exp_offs[lo + 1];
        const uint32_t t_base = b_start + uint32_t(tile_id - int(tile_offs[lo])) * 16u;
        const int vn = min(16, int(b_end - t_base));
        s_valid_n = vn;
        for (int m = 0; m < vn; ++m) {
            const uint32_t ts = sorted_ts[t_base + m];
            s_ts[m] = ts;
            s_xrow[m] = (is_down == 0) ? (ts / uint32_t(slot_count)) : ts;
        }
    }
    __syncthreads();

    const int exp_id = s_exp_id;
    const int valid_n = s_valid_n;
    const StrataExpertGpuEntry ent = layer_dir[rank_of_layer[exp_id]];
    const int sk_code = is_down ? int(ent.dn_code_id) : int(ent.gu_code_id);
    const size_t sub_off = is_down ? size_t(ent.dn_offset) : (size_t(cols) * 2ull);
    const uint8_t* w_ptr = sec4_arena + ent.body_offset + sub_off;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        dequant_hy4_tile_64x32_to_smem_f16(smem_w, w_ptr, sk_code, row_base, rows, rows, cols, k0, tid);

#pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int m = idx >> 5;
            const int c_local = idx & 31;
            const float val = (m < valid_n) ? x_f32[size_t(s_xrow[m]) * cols + k0 + c_local] : 0.0f;
            smem_x[m * WMMA_SMEM_STRIDE + c_local] = __float2half(val);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
            wmma::load_matrix_sync(frag_a, smem_w + (warp_id * 16) * WMMA_SMEM_STRIDE + kk, WMMA_SMEM_STRIDE);
            wmma::load_matrix_sync(frag_b, smem_x + kk, WMMA_SMEM_STRIDE);
            wmma::mma_sync(acc, frag_a, frag_b, acc);
        }
        __syncthreads();
    }

    float* warp_smem = smem_c + warp_id * 256;
    wmma::store_matrix_sync(warp_smem, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = row_base + warp_id * 16 + (idx >> 4);
        const int m = idx & 15;
        if (r < rows && m < valid_n) {
            const uint32_t ts_idx = s_ts[m];
            const float w_slot = is_down ? top_weights[ts_idx] : 1.0f;
            out[size_t(ts_idx) * rows + r] = warp_smem[idx] * w_slot;
        }
    }
}

// `Qwen4Exp` (`Qwen3.8-Flash-Next`) MTP stream residual fusion: `R[t, c, i] = h[t, c, i] + e[t, i]`
// Grid: (ceil(hc_dim / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void qwen4exp_mtp_add_streams_f32(
    float* __restrict__ r_out,       // [n_tok, hc_dim]
    const float* __restrict__ e_tok, // [n_tok, n_embd]
    int n_embd,
    int hc_dim
) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (j >= hc_dim) return;
    r_out[size_t(t) * hc_dim + j] += e_tok[size_t(t) * n_embd + (j % n_embd)];
}

// `Q8_ROW` (`float sc[rows]` at `W[0..4*rows]` + `int8 q[rows * cols]` at `W[4*rows..]`) `__dp4a` MMVQ (`n_tok = 1..8`):
// Grid: (ceil(rows / 4), 1, 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) mmvq_q8row_q8_1(
    const uint8_t* __restrict__ w_q8row,
    const BlockQ8_1* __restrict__ xq,
    float* __restrict__ out,
    int rows,
    int cols,
    int n_tok
) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    const int lane = int(threadIdx.x);
    if (row >= rows) return;

    const float row_sc = reinterpret_cast<const float*>(w_q8row)[row];
    const int8_t* q_row = reinterpret_cast<const int8_t*>(w_q8row + size_t(rows) * 4) + size_t(row) * cols;
    const int n_q8 = cols >> 5;
    const int iqs = 2 * (lane & 3);
    float acc[MMVQ_MAX_TOK] = {0.0f};

    for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
        const int w0 = reinterpret_cast<const int*>(q_row + kbx * 32)[iqs];
        const int w1 = reinterpret_cast<const int*>(q_row + kbx * 32)[iqs + 1];
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_1& xb = xq[size_t(t) * n_q8 + kbx];
            const int* xqs = reinterpret_cast<const int*>(xb.qs);
            int sumi = dp4a_i8(w0, xqs[iqs], 0);
            sumi = dp4a_i8(w1, xqs[iqs + 1], sumi);
            acc[t] += __low2float(xb.ds) * float(sumi);
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        const float sum = warp_reduce_sum(acc[t]) * row_sc;
        if (lane == 0) out[size_t(t) * rows + row] = sum;
    }
}

// Dequantizes `embed_tokens.weight` (`S_K` or `F32`/`Q8_ROW` `[vocab, H]`) for `token_ids[0..n_tok]` and replicates into `x_hc[n_tok, hc, H]`:
// Grid: (H / 256, n_tok, 1), Block: (32, 1, 1)
__global__ void hy4_embed_sk_f32(
    const uint8_t* __restrict__ emb_sk,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ x_hc,
    int sk_code,
    int hidden,
    int hc,
    int vocab_rows
) {
    const int sb = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..31 (each lane unpacks 8 elements = 256 elements per block)
    const uint32_t id = token_ids[tok];
    const int base_col = sb * 256 + lane * 8;

    float vals[8];
    if (sk_code == 101) { // F32
        const float* row = reinterpret_cast<const float*>(emb_sk) + size_t(id) * hidden + base_col;
        for (int j = 0; j < 8; ++j) vals[j] = row[j];
    } else if (sk_code == 100) { // Q8_ROW
        const float sc = reinterpret_cast<const float*>(emb_sk)[id];
        const int8_t* row = reinterpret_cast<const int8_t*>(emb_sk + size_t(vocab_rows) * 4) + size_t(id) * hidden + base_col;
        for (int j = 0; j < 8; ++j) vals[j] = float(row[j]) * sc;
    } else {
        const int n_sb = hidden >> 8;
        const size_t sb_bytes = sk_sb_bytes(sk_code);
        const uint8_t* sb_ptr = emb_sk + (size_t(id) * n_sb + sb) * sb_bytes;
        float eff_sc, half_bias;
        int q0, q1;
        unpack_sk_lane8(sb_ptr, sk_code, lane, eff_sc, half_bias, q0, q1);
        const int8_t* p0 = reinterpret_cast<const int8_t*>(&q0);
        const int8_t* p1 = reinterpret_cast<const int8_t*>(&q1);
        for (int j = 0; j < 4; ++j) {
            const float raw0 = (half_bias != 0.0f) ? float(uint8_t(p0[j])) : float(p0[j]);
            const float raw1 = (half_bias != 0.0f) ? float(uint8_t(p1[j])) : float(p1[j]);
            vals[j] = (raw0 - half_bias) * eff_sc;
            vals[4 + j] = (raw1 - half_bias) * eff_sc;
        }
    }

    for (int h = 0; h < hc; ++h) {
        float* dst = x_hc + (size_t(tok) * hc + h) * hidden + base_col;
        for (int j = 0; j < 8; ++j) dst[j] = vals[j];
    }
}

// Applies `Hy4` `hc_pre` (`cur = sum_h x[h] * pre[h]`, `post_out[h] = hc_mag * sig(...) + hc_eps`) or `hc_head` (`post_out == nullptr`):
// Grid: (ceil(hidden / 256), n_tok, 1), Block: (256, 1, 1)
__global__ void hy4_hc_apply_pre_f32(
    const float* __restrict__ x_hc,
    const float* __restrict__ mix, // [n_tok, mix_stride] (`8` for layer `hc_pre`, `4` for `hc_head`)
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ cur_out,
    float* __restrict__ post_out,  // optional [n_tok, hc]
    int hidden,
    int hc,
    int mix_stride,
    float hc_eps,
    float hc_mag
) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    const float* m = mix + size_t(t) * mix_stride;
    if (post_out != nullptr && blockIdx.x == 0 && int(threadIdx.x) < hc) {
        const int h = int(threadIdx.x);
        post_out[size_t(t) * hc + h] =
            hc_mag * (1.0f / (1.0f + expf(-(m[hc + h] * hc_scale[1] + hc_base[hc + h])))) + hc_eps;
    }
    if (d >= hidden) return;
    float acc = 0.0f;
    for (int h = 0; h < hc; ++h) {
        const float pre_h = (1.0f / (1.0f + expf(-(m[h] * hc_scale[0] + hc_base[h])))) + hc_eps;
        acc = fmaf(x_hc[(size_t(t) * hc + h) * hidden + d], pre_h, acc);
    }
    cur_out[size_t(t) * hidden + d] = acc;
}

// `x_hc[t, h, d] += sub[t, d] * post[t, h]`: Grid (ceil((hc * hidden) / 256), n_tok, 1), Block (256, 1, 1)
__global__ void hy4_hc_post_f32(
    float* __restrict__ x_hc,
    const float* __restrict__ sub,
    const float* __restrict__ post,
    int hidden,
    int hc
) {
    const int hd = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (hd >= hc * hidden) return;
    const int h = hd / hidden;
    const int d = hd % hidden;
    x_hc[size_t(t) * hc * hidden + hd] += sub[size_t(t) * hidden + d] * post[size_t(t) * hc + h];
}

// `Hy4` Engram signed-sqrt Sigmoid gate + stream residual update:
// `kv_proj` layout: `[n_tok, 5, hidden]` (`0..3` = keys, `4` = value)!
// Grid: (hc, n_tok, 1), Block: (256, 1, 1)
__global__ void hy4_engram_gate_add_f32(
    float* __restrict__ x_hc,
    const float* __restrict__ kv_proj,       // [n_tok, 5, hidden]
    const float* __restrict__ norm_key,      // [hc, hidden]
    const float* __restrict__ norm_query,    // [hc, hidden]
    const float* __restrict__ hc_scales,     // [hc, hidden]
    const float* __restrict__ pre_gamma,     // [hidden]
    const float* __restrict__ any_valid,     // [n_tok]
    int hidden,
    int hc
) {
    const int j = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const float any = any_valid[t];
    if (any <= 0.0f) return;

    __shared__ float warp_sums[8];
    const float eps = 1.1920929e-7f;
    float* xs = x_hc + (size_t(t) * hc + j) * hidden;
    const float* key = kv_proj + (size_t(t) * (hc + 1) + j) * hidden;
    const float* val = kv_proj + (size_t(t) * (hc + 1) + hc) * hidden;
    const float* nk = norm_key + size_t(j) * hidden;
    const float* nq = norm_query + size_t(j) * hidden;
    const float* hs = hc_scales + size_t(j) * hidden;

    float sv = 0.0f, sx = 0.0f, sk = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        sv = fmaf(val[d], val[d], sv);
        sx = fmaf(xs[d], xs[d], sx);
        sk = fmaf(key[d], key[d], sk);
    }
    const float vinv = rsqrtf(block256_reduce_sum(sv, tid, warp_sums) / float(hidden) + eps);
    const float xinv = rsqrtf(block256_reduce_sum(sx, tid, warp_sums) / float(hidden) + eps);
    const float kinv = rsqrtf(block256_reduce_sum(sk, tid, warp_sums) / float(hidden) + eps);

    float dot_v = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        dot_v = fmaf((xs[d] * xinv) * (key[d] * kinv), nk[d] * nq[d], dot_v);
    }
    const float dotf = block256_reduce_sum(dot_v, tid, warp_sums) * rsqrtf(float(hidden));
    const float mag = sqrtf(fmaxf(fabsf(dotf), 1.0e-6f));
    const float gate = 1.0f / (1.0f + expf(-(dotf < 0.0f ? -mag : mag)));
    for (int d = tid; d < hidden; d += 256) {
        xs[d] += (val[d] * vinv * pre_gamma[d]) * (gate + hs[d]) * any;
    }
}

// Applies interleaved `(2i, 2i+1)` RoPE to `q[n_tok, n_head, qk_head]` (slice `qk_nope..qk_head`)
// AND `kva[n_tok, kv_lora + qk_rope]` (`k_pe` at `kv_lora..kv_lora+qk_rope`), copying `kva[0..kv_lora]` into `kv_cmpr_in`!
// Grid: (n_head + 1, n_tok, 1), Block: (128, 1, 1)
__global__ void hy4_mla_prep_rope_f32(
    float* __restrict__ q,
    const float* __restrict__ kva,
    float* __restrict__ kv_cmpr_in,
    float* __restrict__ k_pe_out,
    const float* __restrict__ inv_freqs,
    int n_head,
    int qk_nope,
    int qk_rope,
    int kv_lora,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int qk_head = qk_nope + qk_rope;
    const int half_rope = qk_rope >> 1;

    if (h < n_head) {
        float* qp = q + (size_t(t) * n_head + h) * qk_head + qk_nope;
        if (tid < half_rope) {
            float s, c;
            sincosf(float(pos) * inv_freqs[tid], &s, &c);
            const float x0 = qp[2 * tid], x1 = qp[2 * tid + 1];
            qp[2 * tid] = x0 * c - x1 * s;
            qp[2 * tid + 1] = x0 * s + x1 * c;
        }
    } else {
        const float* kva_t = kva + size_t(t) * (kv_lora + qk_rope);
        float* cmpr_t = kv_cmpr_in + size_t(t) * kv_lora;
        for (int i = tid; i < kv_lora; i += 128) cmpr_t[i] = kva_t[i];
        if (tid < half_rope) {
            const float* src_pe = kva_t + kv_lora;
            float* dst_pe = k_pe_out + size_t(t) * qk_rope;
            float s, c;
            sincosf(float(pos) * inv_freqs[tid], &s, &c);
            const float x0 = src_pe[2 * tid], x1 = src_pe[2 * tid + 1];
            dst_pe[2 * tid] = x0 * c - x1 * s;
            dst_pe[2 * tid + 1] = x0 * s + x1 * c;
        }
    }
}

// Packs expanded `kvx[n_tok, n_head, qk_nope + v_head]` + `k_pe[n_tok, qk_rope]` into F16 `k_cache` & `v_cache`
// (`ring_cap > 0` wraps SWA layers in a fixed `window`-token ring buffer!):
// Grid: (n_head, n_tok, 1), Block: (256, 1, 1)
__global__ void hy4_pack_mla_kv_f16(
    const float* __restrict__ kvx,
    const float* __restrict__ k_pe,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int n_head,
    int qk_nope,
    int qk_rope,
    int v_head,
    int ring_cap,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    const int qk_head = qk_nope + qk_rope;
    const int ex = qk_nope + v_head;
    const float* src_ex = kvx + (size_t(t) * n_head + h) * ex;
    const float* src_pe = k_pe + size_t(t) * qk_rope;
    half* kc = k_cache + (size_t(slot) * n_head + h) * qk_head;
    half* vc = v_cache + (size_t(slot) * n_head + h) * v_head;

    if (tid < qk_nope) kc[tid] = __float2half_rn(src_ex[tid]);
    else if (tid < qk_head) kc[tid] = __float2half_rn(src_pe[tid - qk_nope]);
    if (tid < v_head) vc[tid] = __float2half_rn(src_ex[qk_nope + tid]);
}

// FlashDecoding MHA for `Hy4` with `learnable_sink_param[n_head]` (`denom = exp(sink[h] - m_all) + sum`)
// and separate `qk_head <= 320`, `v_head <= 256` + optional SWA `ring_cap`: Grid (n_head, n_tok, 1), Block (32, 8, 1)
__global__ void __launch_bounds__(256, 2) hy4_attn_f16_kv_with_sink(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    int n_head,
    int qk_head, // <= 320 (e.g. 256 or 320)
    int v_head,  // <= 256 (e.g. 256)
    int n_swa,
    int ring_cap,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int wid = int(threadIdx.y);
    const int tid = wid * 32 + lane;
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int kv_start = (n_swa > 0 && (pos + 1) > n_swa) ? (pos + 1 - n_swa) : 0;
    const float scale = rsqrtf(float(qk_head));
    const size_t q_idx = size_t(tok) * n_head + h;

    __shared__ float q_sh[320];
    __shared__ float wg_m[8];
    __shared__ float wg_l[8];
    __shared__ float wg_o[8][256];

    const float* q_h = q + q_idx * qk_head;
    for (int d = tid; d < qk_head; d += 256) q_sh[d] = q_h[d] * scale;
    __syncthreads();

    float m_loc = -CUDART_INF_F;
    float l_loc = 0.0f;
    float o_reg[8] = {0.0f};

    for (int t = kv_start + wid; t <= pos; t += 8) {
        const int slot = (ring_cap > 0) ? (t % ring_cap) : t;
        const half* kh = k_cache + (size_t(slot) * n_head + h) * qk_head;
        const half* vh = v_cache + (size_t(slot) * n_head + h) * v_head;
        float dot_v = 0.0f;
        for (int d = lane; d < qk_head; d += 32) {
            dot_v = fmaf(q_sh[d], __half2float(kh[d]), dot_v);
        }
        dot_v = warp_reduce_sum(dot_v);
        const float m_new = fmaxf(m_loc, dot_v);
        const float alpha = (l_loc == 0.0f) ? 0.0f : expf(m_loc - m_new);
        const float p = expf(dot_v - m_new);
        l_loc = l_loc * alpha + p;
        m_loc = m_new;
        for (int d = lane; d < v_head; d += 32) {
            const int c = d >> 5;
            o_reg[c] = o_reg[c] * alpha + p * __half2float(vh[d]);
        }
    }

    if (lane == 0) {
        wg_m[wid] = m_loc;
        wg_l[wid] = l_loc;
    }
    for (int d = lane; d < v_head; d += 32) wg_o[wid][d] = o_reg[d >> 5];
    __syncthreads();

    float m_all = sinks[h];
    for (int w = 0; w < 8; ++w) {
        if (wg_l[w] > 0.0f) m_all = fmaxf(m_all, wg_m[w]);
    }
    float* out_h = out + q_idx * v_head;
    for (int d = tid; d < v_head; d += 256) {
        float denom = expf(sinks[h] - m_all);
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (wg_l[w] > 0.0f) {
                const float wt = expf(wg_m[w] - m_all);
                denom += wg_l[w] * wt;
                acc += wg_o[w][d] * wt;
            }
        }
        out_h[d] = acc / denom;
    }
}

// Parallel multi-slot `__dp4a` `LatentMoE` `S_K` (`NR = 4` rows/warp = `16` rows/CTA for `4x` activation reuse!):
// Grid: (ceil(rows / 16), slot_count, n_tok), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) hy4_latmoe_indexed_sk_q8_1_g64(
    const uint8_t* __restrict__ sec4_arena,
    const StrataExpertGpuEntry* __restrict__ layer_dir,
    const int32_t* __restrict__ rank_of_layer,
    const BlockQ8_1_G64* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    int is_down,
    int rows,
    int cols,
    int slot_count
) {
    const int row0 = (int(blockIdx.x) * 4 + int(threadIdx.y)) * 4;
    const int slot = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const int lane = int(threadIdx.x);
    if (row0 >= rows) return;

    const size_t ts_idx = size_t(tok) * slot_count + slot;
    const uint32_t exp_id = top_ids[ts_idx];
    const int rank = rank_of_layer[exp_id];
    const StrataExpertGpuEntry ent = layer_dir[rank];
    const int sk_code = is_down ? int(ent.dn_code_id) : int(ent.gu_code_id);
    const size_t sub_off = is_down ? size_t(ent.dn_offset) : (size_t(cols) * 2ull);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (sk_code == 101) {
        const float* w_base = reinterpret_cast<const float*>(sec4_arena + ent.body_offset + sub_off);
        const float* xr = x_f32 + (is_down ? ts_idx : size_t(tok)) * cols;
        for (int c = lane; c < cols; c += 32) {
            const float xv = xr[c];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (row0 + r < rows) acc[r] = fmaf(w_base[size_t(row0 + r) * cols + c], xv, acc[r]);
            }
        }
    } else {
        const size_t sb_bytes = sk_sb_bytes(sk_code);
        const int n_sb = cols >> 8;
        const int n_b64 = cols >> 6;
        const size_t row_bytes = size_t(n_sb) * sb_bytes;
        const uint8_t* w_base = sec4_arena + ent.body_offset + sub_off;
        const BlockQ8_1_G64* xr = xq + (is_down ? ts_idx : size_t(tok)) * n_b64;

        const int g = lane >> 3;
        const int sub = lane & 7;
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ8_1_G64& xb = xr[sb * 4 + g];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + 2 * sub;
            const int x0 = xqs[0], x1 = xqs[1];
            const float xd = xb.d, xs = xb.s;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (row0 + r < rows) {
                    float eff_sc, half_bias;
                    int q0, q1;
                    unpack_sk_lane8(w_base + size_t(row0 + r) * row_bytes + size_t(sb) * sb_bytes, sk_code, lane, eff_sc, half_bias, q0, q1);
                    int dot = dp4a_i8(q0, x0, 0);
                    dot = dp4a_i8(q1, x1, dot);
                    float term = eff_sc * xd * float(dot);
                    if (sub == 0 && half_bias != 0.0f) term -= eff_sc * half_bias * xs;
                    acc[r] += term;
                }
            }
        }
    }

    const float w_slot = is_down ? top_weights[ts_idx] : 1.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) {
            out[ts_idx * rows + row0 + r] = w_slot * sum;
        }
    }
}

// Clipped SwiGLU + SmoothQuant `sq16` divide + `BlockQ8_1_G64` quantization (plus optional `out_f32` for F32/WMMA) across `n_tok * slot_count` rows:
// Grid: (ceil((L / 64) / 2), n_tok * slot_count, 1), Block: (32, 2, 1)
__global__ void hy4_latmoe_swiglu_sq_quantize_g64(
    const float* __restrict__ gu_all, // [n_rows, 2 * L]
    const uint8_t* __restrict__ sec4_arena,
    const StrataExpertGpuEntry* __restrict__ layer_dir,
    const int32_t* __restrict__ rank_of_layer,
    const uint32_t* __restrict__ top_ids,
    BlockQ8_1_G64* __restrict__ out_xq,
    float* __restrict__ out_f32,
    int lat_dim,
    int n_rows,
    float limit
) {
    const int n_b64 = lat_dim >> 6;
    const int b64 = int(blockIdx.x) * 2 + int(threadIdx.y);
    const int row = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (b64 >= n_b64 || row >= n_rows) return;

    const uint32_t exp_id = top_ids[row];
    const StrataExpertGpuEntry ent = layer_dir[rank_of_layer[exp_id]];
    const half* sq16 = reinterpret_cast<const half*>(sec4_arena + ent.body_offset);
    const float* gu = gu_all + size_t(row) * (2 * lat_dim);

    float vals[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int d = b64 * 64 + 2 * lane + m;
        const float g = gu[d];
        const float u = gu[lat_dim + d];
        const float s = fminf(g / (1.0f + expf(-g)), limit);
        const float uc = fminf(fmaxf(u, -limit), limit);
        vals[m] = (s * uc) / __half2float(sq16[d]);
        if (out_f32 != nullptr) {
            out_f32[size_t(row) * lat_dim + d] = vals[m];
        }
    }

    const float amax = warp_reduce_max(fmaxf(fabsf(vals[0]), fabsf(vals[1])));
    const float d_sc = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(vals[0] * id)));
    const int q1 = max(-127, min(127, __float2int_rn(vals[1] * id)));
    const int q_sum = int(warp_reduce_sum(float(q0 + q1)));

    BlockQ8_1_G64& dst = out_xq[size_t(row) * n_b64 + b64];
    dst.qs[2 * lane] = int8_t(q0);
    dst.qs[2 * lane + 1] = int8_t(q1);
    if (lane == 0) {
        dst.d = d_sc;
        dst.s = d_sc * float(q_sum);
    }
}

// `P0-3` + `P0-C`: Fused `NR = 2` dual `Gate + Up + clamped SwiGLU + SmoothQuant sq16` (`4` dot-products per warp, `8` rows/CTA)!
// Grid: (ceil(lat_dim / 8), slot_count, n_tok), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) hy4_latmoe_dual_gu_swiglu_sq_f32(
    const uint8_t* __restrict__ sec4_arena,
    const StrataExpertGpuEntry* __restrict__ layer_dir,
    const int32_t* __restrict__ rank_of_layer,
    const BlockQ8_1_G64* __restrict__ xq,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ top_ids,
    float* __restrict__ out_act,
    int lat_dim,
    int cols,
    int slot_count,
    float limit
) {
    const int row0 = (int(blockIdx.x) * 4 + int(threadIdx.y)) * 2;
    const int slot = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const int lane = int(threadIdx.x);
    if (row0 >= lat_dim) return;

    const size_t ts_idx = size_t(tok) * slot_count + slot;
    const uint32_t exp_id = top_ids[ts_idx];
    const StrataExpertGpuEntry ent = layer_dir[rank_of_layer[exp_id]];
    const int sk_code = int(ent.gu_code_id);
    const size_t sub_off = size_t(cols) * 2ull;

    float acc_g[2] = {0.0f, 0.0f};
    float acc_u[2] = {0.0f, 0.0f};

    if (sk_code == 101) {
        const float* wg_base = reinterpret_cast<const float*>(sec4_arena + ent.body_offset + sub_off);
        const float* wu_base = wg_base + size_t(lat_dim) * cols;
        const float* xr = x_f32 + size_t(tok) * cols;
        for (int c = lane; c < cols; c += 32) {
            const float xv = xr[c];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (row0 + r < lat_dim) {
                    acc_g[r] = fmaf(wg_base[size_t(row0 + r) * cols + c], xv, acc_g[r]);
                    acc_u[r] = fmaf(wu_base[size_t(row0 + r) * cols + c], xv, acc_u[r]);
                }
            }
        }
    } else {
        const size_t sb_bytes = sk_sb_bytes(sk_code);
        const int n_sb = cols >> 8;
        const int n_b64 = cols >> 6;
        const size_t row_bytes = size_t(n_sb) * sb_bytes;
        const uint8_t* wg_base = sec4_arena + ent.body_offset + sub_off;
        const uint8_t* wu_base = wg_base + size_t(lat_dim) * row_bytes;
        const BlockQ8_1_G64* xr = xq + size_t(tok) * n_b64;

        const int g = lane >> 3;
        const int sub = lane & 7;
        for (int sb = 0; sb < n_sb; ++sb) {
            const BlockQ8_1_G64& xb = xr[sb * 4 + g];
            const int* xqs = reinterpret_cast<const int*>(xb.qs) + 2 * sub;
            const int x0 = xqs[0], x1 = xqs[1];
            const float xd = xb.d, xs = xb.s;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (row0 + r < lat_dim) {
                    float sc_g, hb_g;
                    int g0, g1;
                    unpack_sk_lane8(wg_base + size_t(row0 + r) * row_bytes + size_t(sb) * sb_bytes, sk_code, lane, sc_g, hb_g, g0, g1);
                    int dg = dp4a_i8(g0, x0, 0);
                    dg = dp4a_i8(g1, x1, dg);
                    float tg = sc_g * xd * float(dg);
                    if (sub == 0 && hb_g != 0.0f) tg -= sc_g * hb_g * xs;
                    acc_g[r] += tg;

                    float sc_u, hb_u;
                    int u0, u1;
                    unpack_sk_lane8(wu_base + size_t(row0 + r) * row_bytes + size_t(sb) * sb_bytes, sk_code, lane, sc_u, hb_u, u0, u1);
                    int du = dp4a_i8(u0, x0, 0);
                    du = dp4a_i8(u1, x1, du);
                    float tu = sc_u * xd * float(du);
                    if (sub == 0 && hb_u != 0.0f) tu -= sc_u * hb_u * xs;
                    acc_u[r] += tu;
                }
            }
        }
    }

    const half* sq16 = reinterpret_cast<const half*>(sec4_arena + ent.body_offset);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float sg = warp_reduce_sum(acc_g[r]);
        const float su = warp_reduce_sum(acc_u[r]);
        if (lane == 0 && row0 + r < lat_dim) {
            const float s = fminf(sg / (1.0f + expf(-sg)), limit);
            const float uc = fminf(fmaxf(su, -limit), limit);
            out_act[ts_idx * lat_dim + row0 + r] = (s * uc) / __half2float(sq16[row0 + r]);
        }
    }
}

// ============================================================================
// 13. `P1-1` + `P0-C`: High-Occupancy Multi-Token Matrix-Absorbed MLA (`28x` smaller KV + `1.0x` `kv_b_proj` read!)
// ============================================================================

// Applies RoPE to `q[..., qk_nope..qk_head]` AND RMSNorm + RoPE to `kva[0..kv_lora | kv_lora..kv_lora+qk_rope]`,
// writing compressed `[kv_cmpr(kv_lora) | k_pe(qk_rope)]` directly into FP16 `latent_kv_cache[slot]`!
// Grid: (n_head + 1, n_tok, 1), Block: (256, 1, 1)
__global__ void hy4_mla_prep_latent_kv_f16(
    float* __restrict__ q,
    const float* __restrict__ kva,
    const float* __restrict__ kv_ln_w,
    const float* __restrict__ inv_freqs,
    half* __restrict__ latent_kv_cache,
    int n_head,
    int qk_nope,
    int qk_rope,
    int kv_lora,
    float rms_eps,
    int ring_cap,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + t;
    const int qk_head = qk_nope + qk_rope;
    const int kv_lat = kv_lora + qk_rope;
    const int half_rope = qk_rope >> 1;

    if (h < n_head) {
        if (tid < half_rope) {
            float* qp = q + (size_t(t) * n_head + h) * qk_head + qk_nope;
            float s, c;
            sincosf(float(pos) * inv_freqs[tid], &s, &c);
            const float x0 = qp[2 * tid], x1 = qp[2 * tid + 1];
            qp[2 * tid] = x0 * c - x1 * s;
            qp[2 * tid + 1] = x0 * s + x1 * c;
        }
        return;
    }

    __shared__ float warp_sums[8];
    const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    const float* kva_t = kva + size_t(t) * kv_lat;
    half* dst_lat = latent_kv_cache + size_t(slot) * kv_lat;

    float ss = 0.0f;
    for (int i = tid; i < kv_lora; i += 256) {
        const float v = kva_t[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block256_reduce_sum(ss, tid, warp_sums) / float(kv_lora) + rms_eps);
    for (int i = tid; i < kv_lora; i += 256) {
        dst_lat[i] = __float2half_rn(kva_t[i] * inv * kv_ln_w[i]);
    }
    if (tid < half_rope) {
        const float* src_pe = kva_t + kv_lora;
        half* dst_pe = dst_lat + kv_lora;
        float s, c;
        sincosf(float(pos) * inv_freqs[tid], &s, &c);
        const float x0 = src_pe[2 * tid], x1 = src_pe[2 * tid + 1];
        dst_pe[2 * tid] = __float2half_rn(x0 * c - x1 * s);
        dst_pe[2 * tid + 1] = __float2half_rn(x0 * s + x1 * c);
    }
}

// High-occupancy 64-col tiled `W_kb` absorption across up to `8` tokens per Z-tile (`1.0x` `W_kb` read in `DFly2`!):
// Each CTA covers `64` contiguous columns (`g64 = blockIdx.x`, `0..kv_lora/64-1` -> `8 * n_head = 512 CTAs`!),
// with `16` warps-worth of row parallelism (`4` warps x `4` sub-row groups inside each warp = `16` rows `i` per step!).
// Grid: (ceil(kv_lora / 64), n_head, ceil(n_tok / 8)), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) hy4_mla_absorb_q(
    const float* __restrict__ q,
    const uint8_t* __restrict__ w_kv_b,
    float* __restrict__ qa_out,
    int sk_code,
    int n_head,
    int qk_nope,
    int qk_rope,
    int v_head,
    int kv_lora,
    int n_tok
) {
    const int g64 = int(blockIdx.x); // 64-col tile (`sb = g64 >> 2`, `sub_g = g64 & 3`)
    const int h = int(blockIdx.y);
    const int tok_base = int(blockIdx.z) * 8;
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);

    const int sub_lane = lane & 7;   // 0..7 -> 8 lanes * 8 elems = 64 cols!
    const int row_sub = lane >> 3;   // 0..3 -> 4 rows per warp * 4 warps = 16 rows per step!
    const int worker = warp_id * 4 + row_sub; // 0..15

    const int qk_head = qk_nope + qk_rope;
    const int kv_lat = kv_lora + qk_rope;
    const int ex = qk_nope + v_head;
    const int total_w_rows = n_head * ex;
    const int base_col = g64 * 64 + sub_lane * 8;
    const int valid_t = min(8, n_tok - tok_base);

    float acc[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
    }

    const int n_sb = kv_lora >> 8;
    const int sb = g64 >> 2;
    const int sk_lane = (g64 & 3) * 8 + sub_lane;
    const size_t sb_bytes = sk_sb_bytes(sk_code);

    for (int i = worker; i < qk_nope; i += 16) {
        const int w_row_idx = h * ex + i;
        float w8[8];
        if (sk_code == 101) {
            const float* wr = reinterpret_cast<const float*>(w_kv_b) + size_t(w_row_idx) * kv_lora + base_col;
#pragma unroll
            for (int j = 0; j < 8; ++j) w8[j] = (base_col + j < kv_lora) ? wr[j] : 0.0f;
        } else if (sk_code == 100) {
            const float sc = reinterpret_cast<const float*>(w_kv_b)[w_row_idx];
            const int8_t* wr = reinterpret_cast<const int8_t*>(w_kv_b + size_t(total_w_rows) * 4)
                             + size_t(w_row_idx) * kv_lora + base_col;
#pragma unroll
            for (int j = 0; j < 8; ++j) w8[j] = (base_col + j < kv_lora) ? (float(wr[j]) * sc) : 0.0f;
        } else {
            const uint8_t* sb_ptr = w_kv_b + (size_t(w_row_idx) * n_sb + sb) * sb_bytes;
            float eff_sc, half_bias;
            int q0, q1;
            unpack_sk_lane8(sb_ptr, sk_code, sk_lane, eff_sc, half_bias, q0, q1);
            const int8_t* p0 = reinterpret_cast<const int8_t*>(&q0);
            const int8_t* p1 = reinterpret_cast<const int8_t*>(&q1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float r0 = (half_bias != 0.0f) ? float(uint8_t(p0[j])) : float(p0[j]);
                const float r1 = (half_bias != 0.0f) ? float(uint8_t(p1[j])) : float(p1[j]);
                w8[j] = (r0 - half_bias) * eff_sc;
                w8[4 + j] = (r1 - half_bias) * eff_sc;
            }
        }

        for (int t = 0; t < valid_t; ++t) {
            const float qv = q[(size_t(tok_base + t) * n_head + h) * qk_head + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[t][j] = fmaf(qv, w8[j], acc[t][j]);
            }
        }
    }

    // Intra-warp reduction across the 4 `row_sub` groups (`offset = 8, 16`), then 4-warp shared reduction!
    __shared__ float partial[3][64];
    for (int t = 0; t < valid_t; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[t][j];
            v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
            v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
            acc[t][j] = v;
        }
        if (warp_id > 0 && row_sub == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) partial[warp_id - 1][sub_lane * 8 + j] = acc[t][j];
        }
        __syncthreads();
        if (warp_id == 0) {
            float* dst = qa_out + (size_t(tok_base + t) * n_head + h) * kv_lat;
            if (row_sub == 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = base_col + j;
                    if (col < kv_lora) {
                        dst[col] = acc[t][j]
                                 + partial[0][sub_lane * 8 + j]
                                 + partial[1][sub_lane * 8 + j]
                                 + partial[2][sub_lane * 8 + j];
                    }
                }
            }
            if (g64 == 0) {
                const float* q_pe = q + (size_t(tok_base + t) * n_head + h) * qk_head + qk_nope;
                for (int r = lane; r < qk_rope; r += 32) {
                    dst[kv_lora + r] = q_pe[r];
                }
            }
        }
        __syncthreads();
    }
}

// FlashDecoding MQA over shared `latent_kv_cache` (`[cap, kv_lora + qk_rope]` FP16) with `learnable_sink_param[n_head]`!
// `kv_lora <= 512`, `qk_rope <= 128` (`kv_lat <= 640`):
// Grid: (n_head, n_tok, 1), Block: (32, 8, 1)
__global__ void __launch_bounds__(256, 2) hy4_mla_latent_attn_f16_with_sink(
    const float* __restrict__ qa,
    const half* __restrict__ latent_kv_cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx_out,
    int n_head,
    int kv_lora,
    int qk_rope,
    int qk_head,
    int n_swa,
    int ring_cap,
    int start_pos,
    const int* __restrict__ pos_dev
) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int wid = int(threadIdx.y);
    const int tid = wid * 32 + lane;
    const int pos = (pos_dev ? (*pos_dev) : start_pos) + tok;
    const int kv_start = (n_swa > 0 && (pos + 1) > n_swa) ? (pos + 1 - n_swa) : 0;
    const int kv_lat = kv_lora + qk_rope;
    const float scale = rsqrtf(float(qk_head));
    const size_t q_idx = size_t(tok) * n_head + h;

    __shared__ float q_sh[640];
    __shared__ float wg_m[8];
    __shared__ float wg_l[8];
    __shared__ float wg_o[8][512];

    const float* qa_h = qa + q_idx * kv_lat;
    for (int d = tid; d < kv_lat; d += 256) q_sh[d] = qa_h[d] * scale;
    __syncthreads();

    float m_loc = -CUDART_INF_F;
    float l_loc = 0.0f;
    float o_reg[16] = {0.0f};

    for (int s = kv_start + wid; s <= pos; s += 8) {
        const int slot = (ring_cap > 0) ? (s % ring_cap) : s;
        const half* lat_s = latent_kv_cache + size_t(slot) * kv_lat;
        float dot_v = 0.0f;
        for (int d = lane; d < kv_lat; d += 32) {
            dot_v = fmaf(q_sh[d], __half2float(lat_s[d]), dot_v);
        }
        dot_v = warp_reduce_sum(dot_v);
        const float m_new = fmaxf(m_loc, dot_v);
        const float alpha = (l_loc == 0.0f) ? 0.0f : expf(m_loc - m_new);
        const float p = expf(dot_v - m_new);
        l_loc = l_loc * alpha + p;
        m_loc = m_new;
        for (int d = lane; d < kv_lora; d += 32) {
            const int c = d >> 5;
            o_reg[c] = o_reg[c] * alpha + p * __half2float(lat_s[d]);
        }
    }

    if (lane == 0) {
        wg_m[wid] = m_loc;
        wg_l[wid] = l_loc;
    }
    for (int d = lane; d < kv_lora; d += 32) wg_o[wid][d] = o_reg[d >> 5];
    __syncthreads();

    float m_all = sinks[h];
    for (int w = 0; w < 8; ++w) {
        if (wg_l[w] > 0.0f) m_all = fmaxf(m_all, wg_m[w]);
    }
    float* out_h = ctx_out + q_idx * kv_lora;
    for (int d = tid; d < kv_lora; d += 256) {
        float denom = expf(sinks[h] - m_all);
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (wg_l[w] > 0.0f) {
                const float wt = expf(wg_m[w] - m_all);
                denom += wg_l[w] * wt;
                acc += wg_o[w][d] * wt;
            }
        }
        out_h[d] = acc / denom;
    }
}

// Multi-token (`1..8` tokens/tile) + `NR = 2` rows/warp `W_vb` up-projection + fused `sigmoid(gate)` multiply!
// Reuses unpacked `W_vb` weights across all `1..8` tokens in the verify/decode window (`1.0x` `W_vb` read instead of `5x`!).
// Grid: (ceil(v_head / 8), n_head, ceil(n_tok / 8)), Block: (32, 4, 1)
__global__ void __launch_bounds__(128, 4) hy4_mla_vup_gate(
    const uint8_t* __restrict__ w_kv_b,
    const BlockQ8_1_G64* __restrict__ ctx_g64,
    const BlockQ8_1* __restrict__ ctx_q8,
    const float* __restrict__ ctx_f32,
    const float* __restrict__ gate,
    float* __restrict__ attn_out,
    int sk_code,
    int n_head,
    int qk_nope,
    int v_head,
    int kv_lora,
    int n_tok
) {
    const int j0 = (int(blockIdx.x) * 4 + int(threadIdx.y)) * 2;
    const int h = int(blockIdx.y);
    const int tok_base = int(blockIdx.z) * 8;
    const int lane = int(threadIdx.x);
    if (j0 >= v_head) return;

    const int valid_t = min(8, n_tok - tok_base);
    const int ex = qk_nope + v_head;
    const int total_w_rows = n_head * ex;

    float acc[8][2];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
    }

    if (sk_code == 101) {
        for (int c = lane; c < kv_lora; c += 32) {
            const float w0 = reinterpret_cast<const float*>(w_kv_b)[size_t(h * ex + qk_nope + j0) * kv_lora + c];
            const float w1 = (j0 + 1 < v_head)
                ? reinterpret_cast<const float*>(w_kv_b)[size_t(h * ex + qk_nope + j0 + 1) * kv_lora + c]
                : 0.0f;
            for (int t = 0; t < valid_t; ++t) {
                const float xv = ctx_f32[(size_t(tok_base + t) * n_head + h) * kv_lora + c];
                acc[t][0] = fmaf(w0, xv, acc[t][0]);
                acc[t][1] = fmaf(w1, xv, acc[t][1]);
            }
        }
    } else if (sk_code == 100) {
        const int r0 = h * ex + qk_nope + j0;
        const int r1 = r0 + 1;
        const float sc0 = reinterpret_cast<const float*>(w_kv_b)[r0];
        const float sc1 = (j0 + 1 < v_head) ? reinterpret_cast<const float*>(w_kv_b)[r1] : 0.0f;
        const int8_t* q_base = reinterpret_cast<const int8_t*>(w_kv_b + size_t(total_w_rows) * 4);
        const int n_q8 = kv_lora >> 5;
        const int iqs = 2 * (lane & 3);
        for (int kbx = lane >> 2; kbx < n_q8; kbx += 8) {
            const int w0a = reinterpret_cast<const int*>(q_base + size_t(r0) * kv_lora + kbx * 32)[iqs];
            const int w0b = reinterpret_cast<const int*>(q_base + size_t(r0) * kv_lora + kbx * 32)[iqs + 1];
            const int w1a = (j0 + 1 < v_head) ? reinterpret_cast<const int*>(q_base + size_t(r1) * kv_lora + kbx * 32)[iqs] : 0;
            const int w1b = (j0 + 1 < v_head) ? reinterpret_cast<const int*>(q_base + size_t(r1) * kv_lora + kbx * 32)[iqs + 1] : 0;
            for (int t = 0; t < valid_t; ++t) {
                const BlockQ8_1& xb = ctx_q8[(size_t(tok_base + t) * n_head + h) * n_q8 + kbx];
                const int* xqs = reinterpret_cast<const int*>(xb.qs);
                const float xd = __low2float(xb.ds);
                int s0 = dp4a_i8(w0a, xqs[iqs], 0);
                s0 = dp4a_i8(w0b, xqs[iqs + 1], s0);
                acc[t][0] += xd * float(s0) * sc0;
                int s1 = dp4a_i8(w1a, xqs[iqs], 0);
                s1 = dp4a_i8(w1b, xqs[iqs + 1], s1);
                acc[t][1] += xd * float(s1) * sc1;
            }
        }
    } else {
        const int n_sb = kv_lora >> 8;
        const int n_b64 = kv_lora >> 6;
        const size_t sb_bytes = sk_sb_bytes(sk_code);
        const size_t row_bytes = size_t(n_sb) * sb_bytes;
        const int g = lane >> 3;
        const int sub = lane & 7;
        for (int sb = 0; sb < n_sb; ++sb) {
            float sc[2] = {0.0f, 0.0f}, hb[2] = {0.0f, 0.0f};
            int q0[2] = {0, 0}, q1[2] = {0, 0};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (j0 + r < v_head) {
                    const int w_row_idx = h * ex + qk_nope + j0 + r;
                    unpack_sk_lane8(w_kv_b + size_t(w_row_idx) * row_bytes + size_t(sb) * sb_bytes, sk_code, lane, sc[r], hb[r], q0[r], q1[r]);
                }
            }
            for (int t = 0; t < valid_t; ++t) {
                const BlockQ8_1_G64& xb = ctx_g64[(size_t(tok_base + t) * n_head + h) * n_b64 + sb * 4 + g];
                const int* xqs = reinterpret_cast<const int*>(xb.qs) + 2 * sub;
                const int x0 = xqs[0], x1 = xqs[1];
                const float xd = xb.d, xs = xb.s;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (j0 + r < v_head) {
                        int dot = dp4a_i8(q0[r], x0, 0);
                        dot = dp4a_i8(q1[r], x1, dot);
                        float term = sc[r] * xd * float(dot);
                        if (sub == 0 && hb[r] != 0.0f) term -= sc[r] * hb[r] * xs;
                        acc[t][r] += term;
                    }
                }
            }
        }
    }

    for (int t = 0; t < valid_t; ++t) {
        const size_t th_idx = size_t(tok_base + t) * n_head + h;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float sum = warp_reduce_sum(acc[t][r]);
            if (lane == 0 && j0 + r < v_head) {
                const size_t out_idx = th_idx * v_head + j0 + r;
                const float g_val = gate[out_idx];
                attn_out[out_idx] = sum * (1.0f / (1.0f + expf(-g_val)));
            }
        }
    }
}

// ============================================================================
// 9. QLoRA Training Transposed Backward GEMM (`dX = (accum ? dX : 0) + dY * W`)
// ============================================================================

// Computes an exact power-of-two scale per token row (`scale_t = 2^shift`, `inv_scale_t = 2^-shift`)
// so `max_r |dy[t, r] * inv_scale_t|` lies in `[64, 128)`, preventing FP16 underflow/overflow on
// tiny `1e-5..1e-35` backward gradients with zero mantissa rounding from scaling (`ADR-029`).
// Grid: (n_tok, 1, 1), Block: (256, 1, 1)
__global__ void __launch_bounds__(256) row_ldexp_scale_f32(
    const float* __restrict__ dy,
    float* __restrict__ scales,
    float* __restrict__ inv_scales,
    int rows,
    int n_tok
) {
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (t >= n_tok) return;

    const float* row = dy + size_t(t) * rows;
    float amax = 0.0f;
    for (int r = tid; r < rows; r += 256) {
        amax = fmaxf(amax, fabsf(row[r]));
    }
    amax = warp_reduce_max(amax);

    __shared__ float s_wmax[8];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    __syncthreads();

    if (tid < 32) {
        const float v = (tid < 8) ? s_wmax[tid] : 0.0f;
        const float tot = warp_reduce_max(v);
        if (tid == 0) {
            if (!(tot > 0.0f) || !isfinite(tot)) {
                scales[t] = 0.0f;
                inv_scales[t] = 0.0f;
            } else {
                int exp_val = 0;
                frexpf(tot, &exp_val);
                const int shift = max(-120, min(120, exp_val - 7));
                scales[t] = ldexpf(1.0f, shift);
                inv_scales[t] = ldexpf(1.0f, -shift);
            }
        }
    }
}

// Tensor Core `16x16x16` WMMA transposed quantized GEMM (`dX[n_tok, cols] = (accum ? dX : 0) + dY[n_tok, rows] * W[rows, cols]`).
// Reuses `dequant_tile_64x32_to_smem_f16` across all 15 quantized/float dtypes and loads `smem_w` in `wmma::col_major`
// for zero-transpose, bank-conflict-free `W^T` fragments (`ADR-029`). Requires `cols % 32 == 0`.
// Grid: (ceil(cols / 32), ceil(n_tok / 64), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) wmma_gemm_bwd_transposed_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ dy,
    const float* __restrict__ scales,
    const float* __restrict__ inv_scales,
    float* __restrict__ dx,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok,
    int accum
) {
    constexpr int DY_STRIDE = 72;
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp_id * 32 + lane;
    const int col_base = int(blockIdx.x) * 32;
    const int tok_base = int(blockIdx.y) * 64;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ __align__(16) half smem_dy[64 * DY_STRIDE];
    __shared__ __align__(16) float smem_c[4 * 16 * 16];
    __shared__ float s_scales[64];
    __shared__ float s_inv_scales[64];

    if (tid < 64) {
        const int t = tok_base + tid;
        s_scales[tid] = (t < n_tok) ? scales[t] : 0.0f;
        s_inv_scales[tid] = (t < n_tok) ? inv_scales[t] : 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int r0 = 0; r0 < rows; r0 += 64) {
        dequant_tile_64x32_to_smem_f16(smem_w, WMMA_SMEM_STRIDE, w_bytes, dtype, r0, rows, col_base, row_bytes, tid);

#pragma unroll
        for (int idx = tid; idx < 64 * 64; idx += 128) {
            const int t_local = idx >> 6;
            const int r_local = idx & 63;
            const int t = tok_base + t_local;
            const int r = r0 + r_local;
            const float v = (t < n_tok && r < rows) ? (dy[size_t(t) * rows + r] * s_inv_scales[t_local]) : 0.0f;
            smem_dy[t_local * DY_STRIDE + r_local] = __float2half(v);
        }
        __syncthreads();

#pragma unroll
        for (int rk = 0; rk < 64; rk += 16) {
            if (r0 + rk < rows) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a0, a1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a0, smem_w + rk * WMMA_SMEM_STRIDE + 0, WMMA_SMEM_STRIDE);
                wmma::load_matrix_sync(a1, smem_w + rk * WMMA_SMEM_STRIDE + 16, WMMA_SMEM_STRIDE);
                wmma::load_matrix_sync(b, smem_dy + (warp_id * 16) * DY_STRIDE + rk, DY_STRIDE);
                wmma::mma_sync(acc0, a0, b, acc0);
                wmma::mma_sync(acc1, a1, b, acc1);
            }
        }
        __syncthreads();
    }

    float* warp_smem = smem_c + warp_id * 256;
    const wmma::fragment<wmma::accumulator, 16, 16, 16, float>* accs[2] = {&acc0, &acc1};
#pragma unroll
    for (int c_sub = 0; c_sub < 2; ++c_sub) {
        wmma::store_matrix_sync(warp_smem, *accs[c_sub], 16, wmma::mem_col_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int n = idx >> 4;
            const int m = idx & 15;
            const int t_local = warp_id * 16 + n;
            const int t = tok_base + t_local;
            const int c = col_base + c_sub * 16 + m;
            if (t < n_tok && c < cols) {
                const float val = warp_smem[idx] * s_scales[t_local];
                const size_t dst_idx = size_t(t) * cols + c;
                dx[dst_idx] = (accum != 0) ? (dx[dst_idx] + val) : val;
            }
        }
        __syncwarp();
    }
}

// Exact FP32 shared-memory tiled transposed quantized GEMM (`dX[n_tok, cols] = (accum ? dX : 0) + dY[n_tok, rows] * W[rows, cols]`)
// for small token batches (`n_tok < 16`), arbitrary `cols`, or non-WMMA GPUs (`ADR-029`).
// Grid: (ceil(cols / 32), ceil(n_tok / 16), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) gemm_bwd_transposed_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok,
    int accum
) {
    const int lane = int(threadIdx.x);
    const int warp_id = int(threadIdx.y);
    const int col_base = int(blockIdx.x) * 32;
    const int tok_base = int(blockIdx.y) * 16;

    __shared__ float smem_w[32][33];
    __shared__ float smem_dy[16][33];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int r0 = 0; r0 < rows; r0 += 32) {
#pragma unroll
        for (int rr = warp_id; rr < 32; rr += 4) {
            const int r = r0 + rr;
            const int c = col_base + lane;
            float wv = 0.0f;
            if (r < rows && c < cols) {
                wv = dequant_elem(dtype, w_bytes + size_t(r) * row_bytes, c);
            }
            smem_w[rr][lane] = wv;
        }
#pragma unroll
        for (int tt = warp_id; tt < 16; tt += 4) {
            const int t = tok_base + tt;
            const int r = r0 + lane;
            smem_dy[tt][lane] = (t < n_tok && r < rows) ? dy[size_t(t) * rows + r] : 0.0f;
        }
        __syncthreads();

        const int t0 = warp_id * 4;
#pragma unroll
        for (int rr = 0; rr < 32; ++rr) {
            const float wv = smem_w[rr][lane];
            acc0 = fmaf(smem_dy[t0 + 0][rr], wv, acc0);
            acc1 = fmaf(smem_dy[t0 + 1][rr], wv, acc1);
            acc2 = fmaf(smem_dy[t0 + 2][rr], wv, acc2);
            acc3 = fmaf(smem_dy[t0 + 3][rr], wv, acc3);
        }
        __syncthreads();
    }

    const int c = col_base + lane;
    if (c < cols) {
        const float accs[4] = {acc0, acc1, acc2, acc3};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tok_base + warp_id * 4 + u;
            if (t < n_tok) {
                const size_t dst_idx = size_t(t) * cols + c;
                dx[dst_idx] = (accum != 0) ? (dx[dst_idx] + accs[u]) : accs[u];
            }
        }
    }
}

// Register-tiled FP32 FMA forward GEMM (`out[n_tok, rows] = x[n_tok, cols] * W[rows, cols]^T`)
// for Turing TU116/TU117 GPUs (`T1000`, `GTX 16xx`) that lack physical Tensor Cores (`3x-4x` faster than emulated `wmma`).
// Reuses `dequant_tile_64x32_to_smem_f16`; requires `cols % 32 == 0`.
// Grid: (ceil(rows / 64), ceil(n_tok / 64), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) gemm_fwd_reg64x64_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ out,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok
) {
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp_id * 32 + lane;
    const int ty = tid >> 4;   // 0..7 (`8` rows per thread -> 64 rows)
    const int tx = tid & 15;   // 0..15 (`4` tokens per thread -> 64 tokens)
    const int row_base = int(blockIdx.x) * 64;
    const int tok_base = int(blockIdx.y) * 64;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ float smem_x[32][65];

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[i][u] = 0.0f;
    }

    for (int k0 = 0; k0 < cols; k0 += 32) {
        dequant_tile_64x32_to_smem_f16(smem_w, WMMA_SMEM_STRIDE, w_bytes, dtype, row_base, rows, k0, row_bytes, tid);

#pragma unroll
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            const int t_local = idx >> 5;
            const int c_local = idx & 31;
            const int t = tok_base + t_local;
            smem_x[c_local][t_local] = (t < n_tok) ? x[size_t(t) * cols + k0 + c_local] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float wr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wr[i] = __half2float(smem_w[(ty * 8 + i) * WMMA_SMEM_STRIDE + kk]);
            }
            const float x0 = smem_x[kk][tx + 0];
            const float x1 = smem_x[kk][tx + 16];
            const float x2 = smem_x[kk][tx + 32];
            const float x3 = smem_x[kk][tx + 48];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] = fmaf(wr[i], x0, acc[i][0]);
                acc[i][1] = fmaf(wr[i], x1, acc[i][1]);
                acc[i][2] = fmaf(wr[i], x2, acc[i][2]);
                acc[i][3] = fmaf(wr[i], x3, acc[i][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int t = tok_base + tx + u * 16;
        if (t < n_tok) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = row_base + ty * 8 + i;
                if (r < rows) {
                    out[size_t(t) * rows + r] = acc[i][u];
                }
            }
        }
    }
}

// Register-tiled FP32 FMA transposed backward GEMM (`dX[n_tok, cols] = (accum ? dX : 0) + dY[n_tok, rows] * W[rows, cols]`)
// for Turing TU116/TU117 GPUs (`T1000`, `GTX 16xx`) without physical Tensor Cores.
// Reuses `dequant_tile_64x32_to_smem_f16`; requires `cols % 32 == 0`.
// Grid: (ceil(cols / 32), ceil(n_tok / 64), 1), Block: (32, 4, 1)
__global__ void __launch_bounds__(128) gemm_bwd_transposed_reg32x64_f32(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int dtype,
    int rows,
    int cols,
    size_t row_bytes,
    int n_tok,
    int accum
) {
    const int warp_id = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp_id * 32 + lane;
    const int col_base = int(blockIdx.x) * 32;
    const int tok_base = int(blockIdx.y) * 64;

    __shared__ __align__(16) half smem_w[64 * WMMA_SMEM_STRIDE];
    __shared__ float smem_dy[64][65];

    float acc[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) acc[u] = 0.0f;

    for (int r0 = 0; r0 < rows; r0 += 64) {
        dequant_tile_64x32_to_smem_f16(smem_w, WMMA_SMEM_STRIDE, w_bytes, dtype, r0, rows, col_base, row_bytes, tid);

#pragma unroll
        for (int idx = tid; idx < 64 * 64; idx += 128) {
            const int t_local = idx >> 6;
            const int r_local = idx & 63;
            const int t = tok_base + t_local;
            const int r = r0 + r_local;
            smem_dy[t_local][r_local] = (t < n_tok && r < rows) ? dy[size_t(t) * rows + r] : 0.0f;
        }
        __syncthreads();

        const int rk_lim = min(64, rows - r0);
        for (int rk = 0; rk < rk_lim; ++rk) {
            const float wv = __half2float(smem_w[rk * WMMA_SMEM_STRIDE + lane]);
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                acc[u] = fmaf(smem_dy[warp_id * 16 + u][rk], wv, acc[u]);
            }
        }
        __syncthreads();
    }

    const int c = col_base + lane;
    if (c < cols) {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int t = tok_base + warp_id * 16 + u;
            if (t < n_tok) {
                const size_t dst_idx = size_t(t) * cols + c;
                dx[dst_idx] = (accum != 0) ? (dx[dst_idx] + acc[u]) : acc[u];
            }
        }
    }
}

// ============================================================================
// ADR-050: Optional CPU Hybrid Miss Pool (`TM_CUDA_HYBRID_CPU_MISS`)
// Capture-safe (`CudaGraphExec`) zero-copy DEVICEMAP mailbox kernels.
// ============================================================================

struct MoeHybridHeader {
    // Cache line 0 (0..128): Host -> GPU control
    uint32_t armed;        // 0 = off, 1 = CudaGraphExec step mode, 2 = non-graph per-layer mode
    uint32_t gpu_miss_num; // GPU PCIe miss share numerator (e.g. 1)
    uint32_t gpu_miss_den; // GPU PCIe miss share denominator (e.g. 3 -> n_miss / 3)
    uint32_t max_slots;    // 32
    uint32_t pad0[28];

    // Cache lines 1..4 (128..640): GPU -> Host miss request
    uint32_t req_seq;
    uint32_t layer_idx;
    uint32_t n_tok;
    uint32_t n_cpu_miss;
    uint32_t ku;
    uint32_t d;
    uint32_t pad1[2];
    uint32_t miss_ts[32];
    uint32_t miss_hslot[32];
    float miss_weight[32];
    uint32_t pad1_tail[24];

    // Cache line 5 (640..768): Host -> GPU completion signal
    uint32_t done_seq;
    uint32_t pad2[31];

    // Cache line 6 (768..896): GPU -> Host full-step completion signal
    uint32_t step_done_seq;
    uint32_t pad3[31];

    // Cache line 7 (896..1024): Reserved / alignment padding to 1024 B
    uint32_t pad4[32];
};

static_assert(sizeof(MoeHybridHeader) == 1024, "MoeHybridHeader must be exactly 1024 bytes");

__device__ __forceinline__ uint32_t ld_gbl_cv_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_gbl_cv_f32(const float* p) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_gbl_cv_f32x4(const float4* p) {
    float4 v;
    asm volatile(
        "ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ void st_gbl_wt_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void moe_hybrid_dispatch_decode(
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ opt_slot_of_exp,
    const float* __restrict__ ffn_in_f32,
    uint32_t* __restrict__ out_gpu_top_ids,
    uint8_t* __restrict__ mb_raw,
    uint32_t* __restrict__ d_seq,
    uint32_t* __restrict__ d_active_seq,
    int layer_idx,
    int rows_slots,
    int n_tok,
    int ku,
    int d,
    int host_lim
) {
    MoeHybridHeader* hdr = reinterpret_cast<MoeHybridHeader*>(mb_raw);
    __shared__ uint32_t s_armed;
    __shared__ int s_n_cpu;
    if (threadIdx.x == 0) {
        s_armed = ld_gbl_cv_u32(&hdr->armed);
        s_n_cpu = 0;
    }
    __syncthreads();

    const uint32_t armed = s_armed;
    if (armed == 0u || rows_slots <= 0 || rows_slots > 32) {
        for (int i = int(threadIdx.x); i < rows_slots; i += 256) {
            out_gpu_top_ids[i] = top_ids[i];
        }
        if (threadIdx.x == 0) {
            *d_active_seq = 0u;
        }
        return;
    }

    if (threadIdx.x < 32u) {
        const int lane = int(threadIdx.x);
        uint32_t exp_id = 0xFFFFFFFFu;
        int c_slot = 0;
        if (lane < rows_slots) {
            exp_id = top_ids[lane];
            if (exp_id != 0xFFFFFFFFu) {
                c_slot = (opt_slot_of_exp != nullptr) ? opt_slot_of_exp[exp_id] : (-1 - int(exp_id));
            }
        }
        const bool is_host_miss = (lane < rows_slots)
            && (exp_id != 0xFFFFFFFFu)
            && (c_slot < 0)
            && (host_lim < 0 || (-1 - c_slot) < host_lim);
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_host_miss);
        const int n_miss = __popc(miss_mask);
        const int miss_rank = __popc(miss_mask & ((1u << lane) - 1u));
        const uint32_t g_num = ld_gbl_cv_u32(&hdr->gpu_miss_num);
        const uint32_t g_den = ld_gbl_cv_u32(&hdr->gpu_miss_den);
        int n_gpu_miss = (g_den > 0u) ? int((uint32_t(n_miss) * g_num) / g_den) : 0;
        if (n_gpu_miss > n_miss) n_gpu_miss = n_miss;
        const int n_cpu_miss = n_miss - n_gpu_miss;

        if (lane == 0) {
            s_n_cpu = n_cpu_miss;
        }
        if (lane < rows_slots) {
            if (is_host_miss && miss_rank >= n_gpu_miss) {
                const int m = miss_rank - n_gpu_miss;
                out_gpu_top_ids[lane] = 0xFFFFFFFFu;
                hdr->miss_ts[m] = uint32_t(lane);
                hdr->miss_hslot[m] = uint32_t(-1 - c_slot);
                hdr->miss_weight[m] = top_weights[lane];
            } else {
                out_gpu_top_ids[lane] = exp_id;
            }
        }
    }
    __syncthreads();

    const int n_cpu = s_n_cpu;
    if (n_cpu == 0) {
        if (threadIdx.x == 0) {
            *d_active_seq = 0u;
            if (armed == 2u) {
                const uint32_t seq = *d_seq + 1u;
                *d_seq = seq;
                hdr->layer_idx = uint32_t(layer_idx);
                hdr->n_tok = uint32_t(n_tok);
                hdr->n_cpu_miss = 0u;
                hdr->ku = uint32_t(ku);
                hdr->d = uint32_t(d);
                __threadfence_system();
                st_gbl_wt_u32(&hdr->req_seq, seq);
            }
        }
        return;
    }

    float* mb_x = reinterpret_cast<float*>(mb_raw + sizeof(MoeHybridHeader));
    const int total_f = n_tok * d;
    if ((d & 3) == 0) {
        const int total_v4 = total_f >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(ffn_in_f32);
        float4* dst4 = reinterpret_cast<float4*>(mb_x);
        for (int i = int(threadIdx.x); i < total_v4; i += 256) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = int(threadIdx.x); i < total_f; i += 256) {
            mb_x[i] = ffn_in_f32[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq + 1u;
        *d_seq = seq;
        *d_active_seq = seq;
        hdr->layer_idx = uint32_t(layer_idx);
        hdr->n_tok = uint32_t(n_tok);
        hdr->n_cpu_miss = uint32_t(n_cpu);
        hdr->ku = uint32_t(ku);
        hdr->d = uint32_t(d);
        __threadfence_system();
        st_gbl_wt_u32(&hdr->req_seq, seq);
    }
}

// Grid: (1, 1, 1), Block: (256, 1, 1)
__global__ void moe_hybrid_collect_slots_f32(
    const uint8_t* __restrict__ mb_raw,
    size_t cpu_out_off_bytes,
    uint32_t* __restrict__ d_active_seq,
    float* __restrict__ slot_outs,
    int d
) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_ncpu;
    __shared__ uint32_t s_ts[32];
    if (threadIdx.x == 0) {
        s_seq = *d_active_seq;
    }
    __syncthreads();

    const uint32_t expected_seq = s_seq;
    if (expected_seq == 0u) return;

    const MoeHybridHeader* hdr = reinterpret_cast<const MoeHybridHeader*>(mb_raw);
    if (threadIdx.x == 0) {
        while (ld_gbl_cv_u32(&hdr->done_seq) != expected_seq) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(64);
#endif
        }
        s_ncpu = ld_gbl_cv_u32(&hdr->n_cpu_miss);
        *d_active_seq = 0u;
    }
    __syncthreads();

    const uint32_t n_cpu = s_ncpu;
    if (threadIdx.x < n_cpu && threadIdx.x < 32u) {
        s_ts[threadIdx.x] = ld_gbl_cv_u32(&hdr->miss_ts[threadIdx.x]);
    }
    __syncthreads();

    const float* cpu_outs = reinterpret_cast<const float*>(mb_raw + cpu_out_off_bytes);
    if ((d & 3) == 0) {
        const int d4 = d >> 2;
        for (uint32_t m = 0u; m < n_cpu; ++m) {
            const float4* src4 = reinterpret_cast<const float4*>(cpu_outs + size_t(m) * d);
            float4* dst4 = reinterpret_cast<float4*>(slot_outs + size_t(s_ts[m]) * d);
            for (int i = int(threadIdx.x); i < d4; i += 256) {
                dst4[i] = ld_gbl_cv_f32x4(src4 + i);
            }
        }
    } else {
        for (uint32_t m = 0u; m < n_cpu; ++m) {
            const float* src = cpu_outs + size_t(m) * d;
            float* dst = slot_outs + size_t(s_ts[m]) * d;
            for (int i = int(threadIdx.x); i < d; i += 256) {
                dst[i] = ld_gbl_cv_f32(src + i);
            }
        }
    }
}

// Grid: (1, 1, 1), Block: (1, 1, 1)
__global__ void moe_hybrid_mark_step_done(
    uint8_t* __restrict__ mb_raw,
    uint32_t* __restrict__ d_step_seq
) {
    if (threadIdx.x == 0) {
        MoeHybridHeader* hdr = reinterpret_cast<MoeHybridHeader*>(mb_raw);
        if (ld_gbl_cv_u32(&hdr->armed) == 1u) {
            const uint32_t s = *d_step_seq + 1u;
            *d_step_seq = s;
            __threadfence_system();
            st_gbl_wt_u32(&hdr->step_done_seq, s);
        }
    }
}

} // extern "C"
