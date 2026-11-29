//! Microbenchmark for CUDA forward & transposed-backward quantized GEMMs (`ADR-029` `D0` triad).
//!
//! Run with:
//! `cargo run --release -p tm-cuda --example bench_cuda_bwd_gemm`

use std::sync::Arc;
use std::time::Instant;

use tm_core::{BlockNvFp4, BlockQ4_0, BlockQ5K, BlockQ8_0, DType, f32_to_f16};
use tm_cuda::{BLOCK_Q8_1_BYTES, CudaContext, CudaKernels, CudaMat};

fn make_weight_bytes(dtype: DType, rows: usize, cols: usize) -> (Vec<u8>, usize) {
    match dtype {
        DType::Q4_0 => {
            let nb = cols / 32;
            let rb = nb * core::mem::size_of::<BlockQ4_0>();
            let mut out = Vec::with_capacity(rows * rb);
            let d = f32_to_f16(0.03125);
            for r in 0..rows {
                for b in 0..nb {
                    out.extend_from_slice(&d.to_le_bytes());
                    for j in 0..16 {
                        let lo = ((r * 7 + b * 3 + j) & 15) as u8;
                        let hi = ((r * 11 + b * 5 + j + 3) & 15) as u8;
                        out.push(lo | (hi << 4));
                    }
                }
            }
            (out, rb)
        }
        DType::Q8_0 => {
            let nb = cols / 32;
            let rb = nb * core::mem::size_of::<BlockQ8_0>();
            let mut out = Vec::with_capacity(rows * rb);
            let d = f32_to_f16(0.015625);
            for r in 0..rows {
                for b in 0..nb {
                    out.extend_from_slice(&d.to_le_bytes());
                    for j in 0..32 {
                        out.push((((r * 13 + b * 7 + j) % 127) as i8 - 63) as u8);
                    }
                }
            }
            (out, rb)
        }
        DType::Q4K => {
            let nb = cols / 256;
            let rb = nb * 144;
            let mut out = vec![0u8; rows * rb];
            let d = f32_to_f16(0.015625);
            let dmin = f32_to_f16(0.0078125);
            for r in 0..rows {
                for b in 0..nb {
                    let base = (r * nb + b) * 144;
                    out[base..base + 2].copy_from_slice(&d.to_le_bytes());
                    out[base + 2..base + 4].copy_from_slice(&dmin.to_le_bytes());
                    for s in 0..12 {
                        out[base + 4 + s] = 0x11;
                    }
                    for j in 0..128 {
                        out[base + 16 + j] = ((r + b + j) & 0xFF) as u8;
                    }
                }
            }
            (out, rb)
        }
        DType::Q5K => {
            let nb = cols / 256;
            let rb = nb * core::mem::size_of::<BlockQ5K>();
            let mut out = vec![0u8; rows * rb];
            let d = f32_to_f16(0.015625);
            let dmin = f32_to_f16(0.0078125);
            for r in 0..rows {
                for b in 0..nb {
                    let base = (r * nb + b) * 176;
                    out[base..base + 2].copy_from_slice(&d.to_le_bytes());
                    out[base + 2..base + 4].copy_from_slice(&dmin.to_le_bytes());
                    for s in 0..12 {
                        out[base + 4 + s] = 0x22;
                    }
                    for j in 0..32 {
                        out[base + 16 + j] = ((r * 3 + j) & 0xFF) as u8;
                    }
                    for j in 0..128 {
                        out[base + 48 + j] = ((r + b + j) & 0xFF) as u8;
                    }
                }
            }
            (out, rb)
        }
        DType::NvFp4 => {
            let nb = cols / 64;
            let rb = nb * core::mem::size_of::<BlockNvFp4>();
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                for b in 0..nb {
                    let base = (r * nb + b) * 36;
                    out[base..base + 4].copy_from_slice(&[0x08, 0x08, 0x08, 0x08]);
                    for j in 0..32 {
                        out[base + 4 + j] = (((r + j) & 7) | ((((b + j) & 7) | 8) << 4)) as u8;
                    }
                }
            }
            (out, rb)
        }
        other => panic!("unsupported bench dtype {other:?}"),
    }
}

fn main() {
    let ctx = match CudaContext::new(None) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[skip bench_cuda_bwd_gemm: {e}]");
            return;
        }
    };
    let kernels = CudaKernels::load(&ctx).expect("load cuda_ops.ptx");
    println!(
        "CUDA Device: {} (sm_{}{}, {} SMs, peak BW {:.1} GB/s)",
        ctx.info().name,
        ctx.info().cc_major,
        ctx.info().cc_minor,
        ctx.info().sm_count,
        ctx.info().peak_mem_bw_gbps
    );
    println!(
        "{:<8} {:>6} {:>6} {:>6} | {:>11} {:>10} | {:>11} {:>10}",
        "DType", "Rows", "Cols", "n_tok", "Fwd TFLOP/s", "Fwd GB/s", "Bwd TFLOP/s", "Bwd GB/s"
    );
    println!("{}", "-".repeat(86));

    let cases = [
        (DType::Q4_0, 4096usize, 4096usize),
        (DType::Q4_0, 12288, 4096),
        (DType::Q4K, 4096, 4096),
        (DType::Q5K, 3584, 2048),
        (DType::NvFp4, 3584, 2048),
        (DType::Q8_0, 4096, 4096),
    ];

    for (dt, rows, cols) in cases {
        let (w_bytes, rb) = make_weight_bytes(dt, rows, cols);
        let w_len = w_bytes.len();
        let w_mat = CudaMat {
            buf: Arc::new(ctx.alloc_from_bytes(&w_bytes).expect("alloc W")),
            offset: 0,
            dtype: dt,
            rows,
            cols,
            row_bytes: rb,
        };

        for &n_tok in &[16usize, 128, 512] {
            let x_host = vec![0.01f32; n_tok * cols];
            let dy_host = vec![1e-6f32; n_tok * rows];
            let x_dev = ctx.alloc_from_f32(&x_host).unwrap();
            let y_dev = ctx.alloc_zeroed(n_tok * rows * 4).unwrap();
            let dy_dev = ctx.alloc_from_f32(&dy_host).unwrap();
            let dx_dev = ctx.alloc_zeroed(n_tok * cols * 4).unwrap();
            let xq_dev = ctx
                .alloc_zeroed(n_tok * (cols / 32) * BLOCK_Q8_1_BYTES)
                .unwrap();
            let sc_dev = ctx.alloc_zeroed(n_tok * 4).unwrap();
            let isc_dev = ctx.alloc_zeroed(n_tok * 4).unwrap();

            for _ in 0..3 {
                kernels
                    .launch_linear(
                        &ctx,
                        &w_mat,
                        x_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        false,
                        y_dev.device_ptr(),
                        n_tok,
                        false,
                    )
                    .unwrap();
                kernels
                    .launch_linear_bwd_transposed(
                        &ctx,
                        &w_mat,
                        dy_dev.device_ptr(),
                        dx_dev.device_ptr(),
                        sc_dev.device_ptr(),
                        isc_dev.device_ptr(),
                        n_tok,
                        false,
                        false,
                    )
                    .unwrap();
            }
            ctx.synchronize().unwrap();

            let iters = 20usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                kernels
                    .launch_linear(
                        &ctx,
                        &w_mat,
                        x_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        false,
                        y_dev.device_ptr(),
                        n_tok,
                        false,
                    )
                    .unwrap();
            }
            ctx.synchronize().unwrap();
            let fwd_s = t0.elapsed().as_secs_f64() / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                kernels
                    .launch_linear_bwd_transposed(
                        &ctx,
                        &w_mat,
                        dy_dev.device_ptr(),
                        dx_dev.device_ptr(),
                        sc_dev.device_ptr(),
                        isc_dev.device_ptr(),
                        n_tok,
                        false,
                        false,
                    )
                    .unwrap();
            }
            ctx.synchronize().unwrap();
            let bwd_s = t1.elapsed().as_secs_f64() / (iters as f64);

            let flops = 2.0 * (n_tok as f64) * (rows as f64) * (cols as f64);
            let fwd_bytes = (w_len + (n_tok * cols + n_tok * rows) * 4) as f64;
            let bwd_bytes = (w_len + (n_tok * rows + n_tok * cols) * 4) as f64;
            println!(
                "{:<8} {:>6} {:>6} {:>6} | {:>11.3} {:>10.1} | {:>11.3} {:>10.1}",
                format!("{dt:?}"),
                rows,
                cols,
                n_tok,
                flops / fwd_s / 1e12,
                fwd_bytes / fwd_s / 1e9,
                flops / bwd_s / 1e12,
                bwd_bytes / bwd_s / 1e9,
            );
        }
    }
}
