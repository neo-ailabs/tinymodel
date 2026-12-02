use std::hint::black_box;
use std::time::Instant;

use tm_core::{DType, f32_to_f16};
use tm_cpu::{MatvecScratch, ThreadPool, active_kernels, matmul_f32, matvec_f32};
use tm_lora::{BoundLora, LoraScratch};
use tm_models::{
    ExpertGatingFunc, MoeScratch, PackedExperts, RawMatView, SharedExpertWeights, SparseMoeConfig,
    SparseMoeFfn, eval_sparse_moe_ffn,
};

fn make_q4k_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let n_sb = cols / 256;
    let mut out = Vec::with_capacity(rows * n_sb * 144);
    let d = f32_to_f16(0.03125).to_le_bytes();
    let dmin = f32_to_f16(0.015625).to_le_bytes();
    for i in 0..(rows * n_sb) {
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
        out.extend_from_slice(&[((i * 7 + 3) & 0x3F) as u8; 12]);
        out.extend_from_slice(&[((i * 13 + 0x5A) & 0xFF) as u8; 128]);
    }
    out
}

fn make_q51_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let mut out = Vec::with_capacity(rows * nb * 24);
    let d = f32_to_f16(0.03125).to_le_bytes();
    let m = f32_to_f16(-0.0625).to_le_bytes();
    for i in 0..(rows * nb) {
        out.extend_from_slice(&d);
        out.extend_from_slice(&m);
        out.extend_from_slice(&[((i * 11 + 0xA5) & 0xFF) as u8; 4]);
        out.extend_from_slice(&[((i * 17 + 0x3C) & 0xFF) as u8; 16]);
    }
    out
}

fn make_q20_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 64;
    let mut out = Vec::with_capacity(rows * nb * 18);
    let d = f32_to_f16(0.03125).to_le_bytes();
    for i in 0..(rows * nb) {
        out.extend_from_slice(&d);
        out.extend_from_slice(&[((i * 19 + 0x69) & 0xFF) as u8; 16]);
    }
    out
}

fn make_q5k_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let n_sb = cols / 256;
    let mut out = Vec::with_capacity(rows * n_sb * 176);
    let d = f32_to_f16(0.03125).to_le_bytes();
    let dmin = f32_to_f16(0.015625).to_le_bytes();
    for i in 0..(rows * n_sb) {
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
        out.extend_from_slice(&[((i * 5 + 1) & 0x3F) as u8; 12]);
        out.extend_from_slice(&[0x55u8; 32]);
        out.extend_from_slice(&[((i * 23 + 0x4B) & 0xFF) as u8; 128]);
    }
    out
}

fn main() {
    let pool = ThreadPool::new(8);
    let kt = active_kernels();
    println!("ISA={}, threads={}", kt.isa.name(), pool.num_threads());

    // 1. Q4_K matvec (2048 x 2048) & Q4_K / Q5_1 matmul (n_tok=32, 2048 x 2048)
    let rows = 2048usize;
    let cols = 2048usize;
    let w_q4k = make_q4k_bytes(rows, cols);
    let w_q51 = make_q51_bytes(rows, cols);
    let x1: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let x32: Vec<f32> = (0..32 * cols)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
        .collect();
    let mut scratch = MatvecScratch::new(cols);
    let mut out1 = vec![0.0f32; rows];
    let mut out32 = vec![0.0f32; 32 * rows];

    for _ in 0..10 {
        matvec_f32(
            &pool,
            kt,
            DType::Q4K,
            black_box(&w_q4k),
            black_box(&x1),
            &mut scratch,
            &mut out1,
            rows,
            cols,
        );
    }
    let iters_mv = 200usize;
    let t0 = Instant::now();
    for _ in 0..iters_mv {
        matvec_f32(
            &pool,
            kt,
            DType::Q4K,
            black_box(&w_q4k),
            black_box(&x1),
            &mut scratch,
            &mut out1,
            rows,
            cols,
        );
    }
    let ms_mv_q4k = t0.elapsed().as_secs_f64() * 1e3 / iters_mv as f64;
    let bw_mv_q4k = (w_q4k.len() as f64 / (ms_mv_q4k * 1e-3)) / 1e9;
    println!(
        "matvec Q4_K 2048x2048 (8T):   {:>7.3} ms | {:>6.2} GB/s | out[0]={:.4}",
        ms_mv_q4k, bw_mv_q4k, out1[0]
    );

    for _ in 0..5 {
        matmul_f32(
            &pool,
            kt,
            DType::Q4K,
            black_box(&w_q4k),
            black_box(&x32),
            &mut scratch,
            &mut out32,
            rows,
            cols,
            32,
        );
    }
    let iters_mm = 40usize;
    let t0 = Instant::now();
    for _ in 0..iters_mm {
        matmul_f32(
            &pool,
            kt,
            DType::Q4K,
            black_box(&w_q4k),
            black_box(&x32),
            &mut scratch,
            &mut out32,
            rows,
            cols,
            32,
        );
    }
    let ms_mm_q4k = t0.elapsed().as_secs_f64() * 1e3 / iters_mm as f64;
    println!(
        "matmul Q4_K 32x2048x2048 (8T):{:>7.3} ms | {:>6.1} GFLOP/s | out[0]={:.4}",
        ms_mm_q4k,
        (2.0 * 32.0 * (rows * cols) as f64 / (ms_mm_q4k * 1e-3)) / 1e9,
        out32[0]
    );

    for _ in 0..5 {
        matmul_f32(
            &pool,
            kt,
            DType::Q5_1,
            black_box(&w_q51),
            black_box(&x32),
            &mut scratch,
            &mut out32,
            rows,
            cols,
            32,
        );
    }
    let t0 = Instant::now();
    for _ in 0..iters_mm {
        matmul_f32(
            &pool,
            kt,
            DType::Q5_1,
            black_box(&w_q51),
            black_box(&x32),
            &mut scratch,
            &mut out32,
            rows,
            cols,
            32,
        );
    }
    let ms_mm_q51 = t0.elapsed().as_secs_f64() * 1e3 / iters_mm as f64;
    println!(
        "matmul Q5_1 32x2048x2048 (8T):{:>7.3} ms | {:>6.1} GFLOP/s | out[0]={:.4}",
        ms_mm_q51,
        (2.0 * 32.0 * (rows * cols) as f64 / (ms_mm_q51 * 1e-3)) / 1e9,
        out32[0]
    );

    // 2. Qwen3.8-Flash-Next UD-Q4_K_XL SparseMoeFfn layer (`d=2048, n_ff_exp=512, n_exp=64, top_k=10`)
    let d = 2048usize;
    let n_ff_exp = 512usize;
    let n_ff_sh = 512usize;
    let n_exp = 64usize;
    let top_k = 10usize;

    let router_f32: Vec<f32> = (0..n_exp * d)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.01)
        .collect();
    // SAFETY: `[f32]` is POD.
    let router_bytes: &[u8] =
        unsafe { core::slice::from_raw_parts(router_f32.as_ptr().cast(), router_f32.len() * 4) };
    let gate_exps = make_q4k_bytes(n_exp * n_ff_exp, d);
    let up_exps = make_q4k_bytes(n_exp * n_ff_exp, d);
    let down_exps = make_q51_bytes(n_exp * d, n_ff_exp);
    let sh_gate = make_q4k_bytes(n_ff_sh, d);
    let sh_up = make_q4k_bytes(n_ff_sh, d);
    let sh_down = make_q51_bytes(d, n_ff_sh);
    let sh_gi_f32 = vec![0.02f32; d];
    // SAFETY: `[f32]` is POD.
    let sh_gi_bytes: &[u8] =
        unsafe { core::slice::from_raw_parts(sh_gi_f32.as_ptr().cast(), sh_gi_f32.len() * 4) };

    let moe_ud = SparseMoeFfn {
        cfg: SparseMoeConfig {
            n_expert: n_exp,
            n_expert_used: top_k,
            n_ff_exp,
            n_ff_shexp: n_ff_sh,
            gating_func: ExpertGatingFunc::Softmax,
            norm_weights: true,
            norm_weights_eps: 0.0,
            weights_scale: 1.0,
        },
        gate_inp: RawMatView {
            name: "gate_inp",
            bytes: router_bytes,
            dtype: DType::F32,
            rows: n_exp,
            cols: d,
            row_offset: 0,
            is_sliced: false,
            lora_slot: None,
        },
        gate_inp_bias: None,
        exp_probs_b: None,
        experts: PackedExperts::Separate {
            gate_exps: Some(&gate_exps),
            gate_dtype: DType::Q4K,
            gate_exp_bytes: n_ff_exp * DType::Q4K.row_bytes(d),
            up_exps: &up_exps,
            up_dtype: DType::Q4K,
            up_exp_bytes: n_ff_exp * DType::Q4K.row_bytes(d),
            down_exps: &down_exps,
            down_dtype: DType::Q5_1,
            down_exp_bytes: d * DType::Q5_1.row_bytes(n_ff_exp),
        },
        shared_expert: Some(SharedExpertWeights {
            n_ff_shexp: n_ff_sh,
            w_gate: RawMatView {
                name: "sh_g",
                bytes: &sh_gate,
                dtype: DType::Q4K,
                rows: n_ff_sh,
                cols: d,
                row_offset: 0,
                is_sliced: false,
                lora_slot: None,
            },
            w_up: RawMatView {
                name: "sh_u",
                bytes: &sh_up,
                dtype: DType::Q4K,
                rows: n_ff_sh,
                cols: d,
                row_offset: 0,
                is_sliced: false,
                lora_slot: None,
            },
            w_down: RawMatView {
                name: "sh_d",
                bytes: &sh_down,
                dtype: DType::Q5_1,
                rows: d,
                cols: n_ff_sh,
                row_offset: 0,
                is_sliced: false,
                lora_slot: None,
            },
            w_gate_inp_shexp: Some(RawMatView {
                name: "sh_gi",
                bytes: sh_gi_bytes,
                dtype: DType::F32,
                rows: 1,
                cols: d,
                row_offset: 0,
                is_sliced: false,
                lora_slot: None,
            }),
        }),
        parallel_name: String::new(),
        parallel_lora_slot: None,
    };

    let lora = BoundLora::default();
    let mut lora_sc = LoraScratch::new(0);
    let mut moe_sc = MoeScratch::new(d, n_exp, top_k, n_ff_exp, n_ff_sh);
    let mut mv_sc = MatvecScratch::new(d);
    let mut moe_out = vec![0.0f32; 16 * d];

    for _ in 0..5 {
        eval_sparse_moe_ffn(
            &moe_ud,
            &lora,
            &pool,
            kt,
            black_box(&x1),
            &mut moe_out[..d],
            d,
            1,
            &mut mv_sc,
            &mut lora_sc,
            &mut moe_sc,
        );
    }
    let iters_moe = 60usize;
    let t0 = Instant::now();
    for _ in 0..iters_moe {
        eval_sparse_moe_ffn(
            &moe_ud,
            &lora,
            &pool,
            kt,
            black_box(&x1),
            &mut moe_out[..d],
            d,
            1,
            &mut mv_sc,
            &mut lora_sc,
            &mut moe_sc,
        );
    }
    let ms_moe_ud = t0.elapsed().as_secs_f64() * 1e3 / iters_moe as f64;
    let active_bytes_ud = (moe_ud.experts.active_bytes_per_token(top_k) as usize
        + sh_gate.len()
        + sh_up.len()
        + sh_down.len()) as f64;
    println!(
        "SparseMoe UD-Q4_K_XL (top10, n_tok=1, 8T): {:>7.3} ms | {:>6.2} GB/s | out[0]={:.4}",
        ms_moe_ud,
        (active_bytes_ud / (ms_moe_ud * 1e-3)) / 1e9,
        moe_out[0]
    );

    // 3. GSQ-RCO SparseMoeFfn (`Q2_0` gate+down + `Q5_K` up, `top_k=10`)
    let g_q20 = make_q20_bytes(n_exp * n_ff_exp, d);
    let u_q5k = make_q5k_bytes(n_exp * n_ff_exp, d);
    let d_q20 = make_q20_bytes(n_exp * d, n_ff_exp);
    let moe_gsq = SparseMoeFfn {
        cfg: moe_ud.cfg.clone(),
        gate_inp: RawMatView {
            name: "gate_inp",
            bytes: router_bytes,
            dtype: DType::F32,
            rows: n_exp,
            cols: d,
            row_offset: 0,
            is_sliced: false,
            lora_slot: None,
        },
        gate_inp_bias: None,
        exp_probs_b: None,
        experts: PackedExperts::Separate {
            gate_exps: Some(&g_q20),
            gate_dtype: DType::Q2_0,
            gate_exp_bytes: n_ff_exp * DType::Q2_0.row_bytes(d),
            up_exps: &u_q5k,
            up_dtype: DType::Q5K,
            up_exp_bytes: n_ff_exp * DType::Q5K.row_bytes(d),
            down_exps: &d_q20,
            down_dtype: DType::Q2_0,
            down_exp_bytes: d * DType::Q2_0.row_bytes(n_ff_exp),
        },
        shared_expert: None,
        parallel_name: String::new(),
        parallel_lora_slot: None,
    };
    for _ in 0..5 {
        eval_sparse_moe_ffn(
            &moe_gsq,
            &lora,
            &pool,
            kt,
            black_box(&x1),
            &mut moe_out[..d],
            d,
            1,
            &mut mv_sc,
            &mut lora_sc,
            &mut moe_sc,
        );
    }
    let t0 = Instant::now();
    for _ in 0..iters_moe {
        eval_sparse_moe_ffn(
            &moe_gsq,
            &lora,
            &pool,
            kt,
            black_box(&x1),
            &mut moe_out[..d],
            d,
            1,
            &mut mv_sc,
            &mut lora_sc,
            &mut moe_sc,
        );
    }
    let ms_moe_gsq = t0.elapsed().as_secs_f64() * 1e3 / iters_moe as f64;
    let active_bytes_gsq = moe_gsq.experts.active_bytes_per_token(top_k) as f64;
    println!(
        "SparseMoe GSQ-RCO   (top10, n_tok=1, 8T): {:>7.3} ms | {:>6.2} GB/s | out[0]={:.4}",
        ms_moe_gsq,
        (active_bytes_gsq / (ms_moe_gsq * 1e-3)) / 1e9,
        moe_out[0]
    );
}
