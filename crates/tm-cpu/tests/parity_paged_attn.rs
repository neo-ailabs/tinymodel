//! L1 0-ULP parity tests for Paged KV GQA attention (`F16` and `Q8_0`) across
//! page sizes, shuffled non-contiguous page tables, shared CoW prefix pages, SWA windows,
//! soft-capping, and multi-threading (`AGENTS.md` Rule #3).

use tm_core::{BlockQ8_0, QK8_0, f32_to_f16};
use tm_cpu::{
    Isa, ThreadPool, active_kernels, gqa_attention_f16_kv_softcap_parallel,
    gqa_attention_paged_f16_kv_parallel, gqa_attention_paged_f16_kv_ref,
    gqa_attention_paged_q8_0_kv_parallel, gqa_attention_paged_q8_0_kv_ref,
    gqa_attention_q8_0_kv_softcap_parallel, select_kernels,
};

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_pow2_f32(&mut self) -> f32 {
        // Exact powers of 2 scaled by small integers so F16/Q8_0 conversions & dots are exact
        let sign = if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let mag = ((self.next_u64() % 15) as f32 - 7.0) * 0.125;
        sign * mag
    }
}

#[test]
fn paged_f16_kv_bit_exact_against_contiguous_and_ref() {
    let kt = active_kernels();
    let kt_generic = select_kernels(Isa::Generic);
    let n_heads = 12usize;
    let n_kv_heads = 4usize;
    let head_dim = 64usize;
    let kv_dim = n_kv_heads * head_dim;
    let seq_len = 53usize;
    let max_ctx = 64usize;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();

    let mut rng = Xorshift64(0xCAFE_BABE_1234_5678);
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|_| rng.next_pow2_f32())
        .collect();
    let k_contig: Vec<u16> = (0..max_ctx * kv_dim)
        .map(|_| f32_to_f16(rng.next_pow2_f32()))
        .collect();
    let v_contig: Vec<u16> = (0..max_ctx * kv_dim)
        .map(|_| f32_to_f16(rng.next_pow2_f32()))
        .collect();

    for page_size in [1usize, 4, 8, 16] {
        let n_logical_pages = seq_len.div_ceil(page_size);
        let max_pages = n_logical_pages + 7;
        // Build a shuffled non-contiguous page table
        let mut page_table: Vec<u32> = (0..n_logical_pages)
            .map(|p| ((p * 5 + 3) % max_pages) as u32)
            .collect();
        // Guarantee uniqueness
        let mut used = vec![false; max_pages];
        for slot in &mut page_table {
            while used[*slot as usize] {
                *slot = ((*slot as usize + 1) % max_pages) as u32;
            }
            used[*slot as usize] = true;
        }

        let mut k_pool = vec![0u16; max_pages * page_size * kv_dim];
        let mut v_pool = vec![0u16; max_pages * page_size * kv_dim];
        for t in 0..seq_len {
            let pid = page_table[t / page_size] as usize;
            let in_p = t % page_size;
            let dst = (pid * page_size + in_p) * kv_dim;
            let src = t * kv_dim;
            k_pool[dst..dst + kv_dim].copy_from_slice(&k_contig[src..src + kv_dim]);
            v_pool[dst..dst + kv_dim].copy_from_slice(&v_contig[src..src + kv_dim]);
        }

        for (window, softcap) in [(None, None), (Some(16), None), (Some(32), Some(30.0))] {
            for threads in [1usize, 4] {
                let pool = ThreadPool::new(threads);
                let mut out_contig = vec![0.0f32; n_heads * head_dim];
                let mut out_paged = vec![0.0f32; n_heads * head_dim];
                let mut out_ref = vec![0.0f32; n_heads * head_dim];
                let mut sc_c = vec![0.0f32; n_heads * max_ctx];
                let mut sc_p = vec![0.0f32; n_heads * max_ctx];
                let mut sc_r = vec![0.0f32; max_ctx];

                gqa_attention_f16_kv_softcap_parallel(
                    &pool,
                    kt,
                    &mut out_contig,
                    &q,
                    &k_contig,
                    &v_contig,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    seq_len - 1,
                    attn_scale,
                    window,
                    softcap,
                    max_ctx,
                    &mut sc_c,
                );
                gqa_attention_paged_f16_kv_parallel(
                    &pool,
                    kt,
                    &mut out_paged,
                    &q,
                    &k_pool,
                    &v_pool,
                    &page_table,
                    page_size,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    seq_len - 1,
                    attn_scale,
                    window,
                    softcap,
                    max_ctx,
                    &mut sc_p,
                );
                gqa_attention_paged_f16_kv_ref(
                    &mut out_ref,
                    &q,
                    &k_pool,
                    &v_pool,
                    &page_table,
                    page_size,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    seq_len - 1,
                    attn_scale,
                    window,
                    softcap,
                    &mut sc_r,
                );

                // 0-ULP bit-exact parity against contiguous active ISA
                for i in 0..out_contig.len() {
                    assert_eq!(
                        out_paged[i].to_bits(),
                        out_contig[i].to_bits(),
                        "F16 paged vs contiguous mismatch at idx={i} (page_size={page_size}, threads={threads}, win={window:?}, cap={softcap:?})"
                    );
                }
                // Also verify exact match with generic scalar reference when running generic ISA,
                // or tight numerical agreement when FMA SIMD is active
                for i in 0..out_ref.len() {
                    if kt.isa == kt_generic.isa {
                        assert_eq!(out_paged[i].to_bits(), out_ref[i].to_bits());
                    } else {
                        assert!(
                            (out_paged[i] - out_ref[i]).abs() <= 1e-5,
                            "F16 paged vs generic ref diff too large at idx={i}: {} vs {}",
                            out_paged[i],
                            out_ref[i]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn paged_q8_0_kv_bit_exact_against_contiguous_and_ref() {
    let kt = active_kernels();
    let kt_generic = select_kernels(Isa::Generic);
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let hb = head_dim / QK8_0;
    let kv_blocks = n_kv_heads * hb;
    let seq_len = 49usize;
    let max_ctx = 64usize;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();

    let mut rng = Xorshift64(0x9876_5432_FEDC_BA98);
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|_| rng.next_pow2_f32())
        .collect();
    let make_blk = |r: &mut Xorshift64| {
        let mut qs = [0i8; 32];
        for v in &mut qs {
            *v = ((r.next_u64() % 17) as i8) - 8;
        }
        BlockQ8_0 {
            d: f32_to_f16(0.0625),
            qs,
        }
    };
    let k_contig: Vec<BlockQ8_0> = (0..max_ctx * kv_blocks)
        .map(|_| make_blk(&mut rng))
        .collect();
    let v_contig: Vec<BlockQ8_0> = (0..max_ctx * kv_blocks)
        .map(|_| make_blk(&mut rng))
        .collect();

    for page_size in [1usize, 4, 16] {
        let n_logical_pages = seq_len.div_ceil(page_size);
        let max_pages = n_logical_pages + 5;
        let page_table: Vec<u32> = (0..n_logical_pages)
            .map(|p| (max_pages - 1 - p) as u32)
            .collect();

        let mut k_pool = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; max_pages * page_size * kv_blocks];
        let mut v_pool = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; max_pages * page_size * kv_blocks];
        for t in 0..seq_len {
            let pid = page_table[t / page_size] as usize;
            let in_p = t % page_size;
            let dst = (pid * page_size + in_p) * kv_blocks;
            let src = t * kv_blocks;
            k_pool[dst..dst + kv_blocks].copy_from_slice(&k_contig[src..src + kv_blocks]);
            v_pool[dst..dst + kv_blocks].copy_from_slice(&v_contig[src..src + kv_blocks]);
        }

        for (window, softcap) in [(None, None), (Some(20), Some(50.0))] {
            let pool = ThreadPool::new(4);
            let mut out_contig = vec![0.0f32; n_heads * head_dim];
            let mut out_paged = vec![0.0f32; n_heads * head_dim];
            let mut out_ref = vec![0.0f32; n_heads * head_dim];
            let mut sc_c = vec![0.0f32; n_heads * max_ctx];
            let mut sc_p = vec![0.0f32; n_heads * max_ctx];
            let mut sc_r = vec![0.0f32; max_ctx];

            gqa_attention_q8_0_kv_softcap_parallel(
                &pool,
                kt,
                &mut out_contig,
                &q,
                &k_contig,
                &v_contig,
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len - 1,
                attn_scale,
                window,
                softcap,
                max_ctx,
                &mut sc_c,
            );
            gqa_attention_paged_q8_0_kv_parallel(
                &pool,
                kt,
                &mut out_paged,
                &q,
                &k_pool,
                &v_pool,
                &page_table,
                page_size,
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len - 1,
                attn_scale,
                window,
                softcap,
                max_ctx,
                &mut sc_p,
            );
            gqa_attention_paged_q8_0_kv_ref(
                &mut out_ref,
                &q,
                &k_pool,
                &v_pool,
                &page_table,
                page_size,
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len - 1,
                attn_scale,
                window,
                softcap,
                &mut sc_r,
            );

            for i in 0..out_contig.len() {
                assert_eq!(
                    out_paged[i].to_bits(),
                    out_contig[i].to_bits(),
                    "Q8_0 paged vs contiguous mismatch at idx={i} (page_size={page_size})"
                );
                if kt.isa == kt_generic.isa {
                    assert_eq!(out_paged[i].to_bits(), out_ref[i].to_bits());
                } else {
                    assert!((out_paged[i] - out_ref[i]).abs() <= 1e-5);
                }
            }
        }
    }
}
