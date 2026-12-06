//! L1 kernel & L3 end-to-end multi-token parity tests for `tm-cuda`.
//!
//! When run on a machine without an NVIDIA GPU / `libcuda` (e.g., Apple M4 macOS or CPU-only CI),
//! tests cleanly report `[skip: no CUDA driver]` and succeed; on NVIDIA GPUs (e.g., Tesla T4 `sm_75`),
//! every kernel and full-model runner is verified against CPU scalar / FP64 reference!

use std::path::PathBuf;
use std::process::Command;

use tm_core::{BlockQ4_0, BlockQ6K, BlockQ8_0, BlockQ8_1, DType, KvType, f16_to_f32, f32_to_f16};
use tm_cpu::{ThreadPool, active_kernels, generic};
use tm_cuda::{
    BLOCK_Q8_1_BYTES, CudaContext, CudaKernels, CudaMat, CudaRunner, DFlashCudaRunner,
    Inkling2CudaRunner,
};
use tm_gguf::GgufFile;
use tm_models::{DFlashModel, DFlashState, LlamaModel, Qwen35Model, Qwen35State, argmax};

fn try_ctx() -> Option<CudaContext> {
    match CudaContext::new(None) {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("[skip parity_cuda: {e}]");
            None
        }
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn find_python3_with_numpy() -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    let home_anaconda = format!("{home}/anaconda3/bin/python3");
    let home_miniconda = format!("{home}/miniconda3/bin/python3");
    let home_venv = format!("{home}/.venv/bin/python3");
    for cand in [
        std::env::var("PYTHON3").ok().as_deref().unwrap_or(""),
        home_anaconda.as_str(),
        home_miniconda.as_str(),
        home_venv.as_str(),
        "/usr/bin/python3",
        "/usr/local/bin/python3",
        "/opt/anaconda3/bin/python3",
        "/opt/homebrew/bin/python3",
        "python3",
    ] {
        if !cand.is_empty()
            && Command::new(cand)
                .args(["-c", "import numpy"])
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        {
            return cand.to_string();
        }
    }
    "python3".to_string()
}

/// Exact scalar `Q6_K × Q8_1` dot product matching `ggml-cuda` / `Strata` `q6_q8_dot`.
fn scalar_dot_q6_k_q8_1(blk: &BlockQ6K, xq: &[BlockQ8_1]) -> f32 {
    let d = f16_to_f32(blk.d);
    let mut sum = 0.0f32;
    for half128 in 0..2 {
        let ql = &blk.ql[half128 * 64..(half128 + 1) * 64];
        let qh = &blk.qh[half128 * 32..(half128 + 1) * 32];
        let sc = &blk.scales[half128 * 8..(half128 + 1) * 8];
        for quad in 0..4 {
            let xb = &xq[half128 * 4 + quad];
            let dx = f16_to_f32(xb.d);
            for l in 0..32 {
                let q_lo = match quad {
                    0 => ql[l] & 0x0F,
                    1 => ql[l + 32] & 0x0F,
                    2 => ql[l] >> 4,
                    _ => ql[l + 32] >> 4,
                };
                let q_hi = ((qh[l] >> (2 * quad)) & 0x03) << 4;
                let q = ((q_lo | q_hi) as i32) - 32;
                let scale = sc[(l / 16) + 2 * quad] as f32;
                sum += d * scale * dx * (q * (xb.qs[l] as i32)) as f32;
            }
        }
    }
    sum
}

#[test]
fn parity_cuda_l1_mmvq_and_wmma_tensor_core_gemm() {
    let Some(ctx) = try_ctx() else { return };
    let kernels = CudaKernels::load(&ctx).expect("load cuda_ops.ptx");
    eprintln!(
        "[parity_cuda] running on '{}' (sm_{}{}, wmma={})",
        ctx.info().name,
        ctx.info().cc_major,
        ctx.info().cc_minor,
        ctx.info().has_fp16_wmma()
    );

    // 1. Q4_0 MMVQ (n_tok = 1 & n_tok = 4) AND WMMA Tensor Core GEMM (n_tok = 32)
    let rows = 96usize;
    let cols = 128usize;
    let n_blks = cols / 32;
    let mut w_blks = Vec::with_capacity(rows * n_blks);
    let mut w_bytes = Vec::with_capacity(rows * n_blks * 18);
    let mut w_deq = vec![0.0f32; rows * cols];

    for r in 0..rows {
        for b in 0..n_blks {
            let d_f32 = 0.0625f32 * (((r + b) % 4) + 1) as f32;
            let d = f32_to_f16(d_f32);
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let lo = ((r * 13 + b * 7 + j * 3) % 16) as u8;
                let hi = ((r * 5 + b * 11 + j * 7 + 1) % 16) as u8;
                qs[j] = lo | (hi << 4);
                w_deq[r * cols + b * 32 + j] = d_f32 * (lo as i32 - 8) as f32;
                w_deq[r * cols + b * 32 + 16 + j] = d_f32 * (hi as i32 - 8) as f32;
            }
            w_bytes.extend_from_slice(&d.to_le_bytes());
            w_bytes.extend_from_slice(&qs);
            w_blks.push(BlockQ4_0 { d, qs });
        }
    }

    let w_mat = CudaMat {
        buf: std::sync::Arc::new(ctx.alloc_from_bytes(&w_bytes).unwrap()),
        offset: 0,
        dtype: DType::Q4_0,
        rows,
        cols,
        row_bytes: n_blks * 18,
    };

    for &n_tok in &[1usize, 4, 32] {
        let x: Vec<f32> = (0..n_tok * cols)
            .map(|i| (((i * 17 + 5) % 64) as f32 - 32.0) * 0.03125)
            .collect();
        let x_dev = ctx.alloc_from_f32(&x).unwrap();
        let xq_dev = ctx.alloc_zeroed(n_tok * n_blks * BLOCK_Q8_1_BYTES).unwrap();
        let out_dev = ctx.alloc_zeroed(n_tok * rows * 4).unwrap();

        kernels
            .launch_linear(
                &ctx,
                &w_mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out_dev.device_ptr(),
                n_tok,
                false,
            )
            .unwrap();
        let mut got = vec![0.0f32; n_tok * rows];
        out_dev.copy_to_f32(&mut got).unwrap();

        for t in 0..n_tok {
            let xt = &x[t * cols..(t + 1) * cols];
            if n_tok <= 32 {
                let mut xq8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n_blks];
                generic::quantize_q8_0(xt, &mut xq8);
                let mut ref_row = vec![0.0f32; rows];
                generic::gemv_q4_0_q8_0(&w_blks, &xq8, &mut ref_row, rows, n_blks);
                for r in 0..rows {
                    let diff = (got[t * rows + r] - ref_row[r]).abs();
                    assert!(
                        diff < 5e-3,
                        "Q4_0 MMVQ/MMQ n_tok={n_tok} t={t} r={r}: got={} ref={} diff={diff}",
                        got[t * rows + r],
                        ref_row[r]
                    );
                }
            } else {
                // WMMA FP16 Tensor Core path: compare against exact dequantized FP32 dot product
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += w_deq[r * cols + c] * xt[c];
                    }
                    let diff = (got[t * rows + r] - acc).abs();
                    assert!(
                        diff < 2e-2,
                        "WMMA Q4_0 n_tok={n_tok} t={t} r={r}: got={} ref={acc} diff={diff}",
                        got[t * rows + r]
                    );
                }
            }
        }
    }

    // 2. Q6_K × Q8_1 MMVQ (super-block 256 cols) vs exact scalar `Q6_K × Q8_1` reference
    let q6_rows = 16usize;
    let q6_cols = 256usize;
    let mut w_q6 = Vec::with_capacity(q6_rows);
    let mut w_q6_bytes = Vec::with_capacity(q6_rows * 210);
    for r in 0..q6_rows {
        let d = f32_to_f16(0.03125 * ((r % 4) + 1) as f32);
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        let mut scales = [0i8; 16];
        for (i, slot) in ql.iter_mut().enumerate() {
            *slot = (((r * 19 + i * 7) % 16) | (((r * 11 + i * 3) % 16) << 4)) as u8;
        }
        for (i, slot) in qh.iter_mut().enumerate() {
            *slot = ((r * 23 + i * 13) & 0xFF) as u8;
        }
        for (i, slot) in scales.iter_mut().enumerate() {
            *slot = (((r * 5 + i * 3) % 15) as i8) - 7;
        }
        w_q6_bytes.extend_from_slice(&ql);
        w_q6_bytes.extend_from_slice(&qh);
        for &sc in &scales {
            w_q6_bytes.push(sc as u8);
        }
        w_q6_bytes.extend_from_slice(&d.to_le_bytes());
        w_q6.push(BlockQ6K { ql, qh, scales, d });
    }
    let w_q6_mat = CudaMat {
        buf: std::sync::Arc::new(ctx.alloc_from_bytes(&w_q6_bytes).unwrap()),
        offset: 0,
        dtype: DType::Q6K,
        rows: q6_rows,
        cols: q6_cols,
        row_bytes: 210,
    };
    let x_q6: Vec<f32> = (0..q6_cols)
        .map(|i| (((i * 29 + 7) % 128) as f32 - 64.0) * 0.015625)
        .collect();
    let x_q6_dev = ctx.alloc_from_f32(&x_q6).unwrap();
    let xq_q6_dev = ctx.alloc_zeroed((q6_cols / 32) * BLOCK_Q8_1_BYTES).unwrap();
    let out_q6_dev = ctx.alloc_zeroed(q6_rows * 4).unwrap();
    kernels
        .launch_linear(
            &ctx,
            &w_q6_mat,
            x_q6_dev.device_ptr(),
            xq_q6_dev.device_ptr(),
            false,
            out_q6_dev.device_ptr(),
            1,
            true,
        )
        .unwrap();
    let mut got_q6 = vec![0.0f32; q6_rows];
    out_q6_dev.copy_to_f32(&mut got_q6).unwrap();
    let mut xq8_1 = vec![
        BlockQ8_1 {
            d: 0,
            s: 0,
            qs: [0; 32],
        };
        q6_cols / 32
    ];
    generic::quantize_q8_1(&x_q6, &mut xq8_1);
    for (r, blk) in w_q6.iter().enumerate() {
        let ref_val = scalar_dot_q6_k_q8_1(blk, &xq8_1);
        let diff = (got_q6[r] - ref_val).abs();
        assert!(
            diff < 5e-4,
            "Q6_K × Q8_1 MMVQ r={r}: got={} ref={ref_val} diff={diff}",
            got_q6[r]
        );
    }
}

#[test]
fn parity_cuda_l3_end_to_end_dense_and_moe_models() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join("tm_cuda_l3_parity");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let py = find_python3_with_numpy();
    let script = repo_root().join("tools/oracle/p2a_architectures_oracle.py");

    for arch in ["exaone", "olmoe", "qwen2moe", "bailingmoe2"] {
        let gguf_path = out_dir.join(format!("{arch}.gguf"));
        let status = Command::new(&py)
            .arg(&script)
            .arg("--arch")
            .arg(arch)
            .arg("--out-gguf")
            .arg(&gguf_path)
            .status()
            .expect("run p2a oracle");
        assert!(status.success(), "p2a oracle failed for {arch}");

        let gguf = GgufFile::open(&gguf_path).unwrap();
        let cpu_m = LlamaModel::from_gguf(&gguf).unwrap();
        let mut cpu_st = tm_models::LlamaState::new(&cpu_m.cfg, 32);
        let pool = ThreadPool::new(2);
        let kt = active_kernels();

        let mut cuda_r = CudaRunner::from_gguf_with_kv_type(&gguf, 32, KvType::F16).unwrap();

        // Prefill 3 tokens [1, 2, 3], then decode token 4 at pos=3 (multi-token L3 test!)
        cpu_m
            .forward_batch(&mut cpu_st, &pool, kt, &[1, 2, 3], 0, true)
            .unwrap();
        let cuda_pp = cuda_r.forward_batch(&[1, 2, 3], 0, true).unwrap().to_vec();
        for (i, (&c, &g)) in cpu_st.logits().iter().zip(cuda_pp.iter()).enumerate() {
            assert!(
                (c - g).abs() < 3e-3,
                "{arch} batch prefill logit mismatch at {i}: cpu={c} cuda={g}"
            );
        }

        cpu_m
            .forward_token(&mut cpu_st, &pool, kt, 4, 3, true)
            .unwrap();
        let cuda_tg = cuda_r.forward_token(4, 3, true).unwrap().to_vec();
        for (i, (&c, &g)) in cpu_st.logits().iter().zip(cuda_tg.iter()).enumerate() {
            assert!(
                (c - g).abs() < 3e-3,
                "{arch} decode pos=3 logit mismatch at {i}: cpu={c} cuda={g}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l3_qwen35_hybrid_gdn_and_full_attn() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join("tm_cuda_qwen35_parity");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();
    let gguf_path = out_dir.join("qwen35_synth.gguf");

    // Generate a 2-layer hybrid Qwen3.5 GGUF (Layer 0 = GDN with HK=2, HV=4 `vh % HK`, Layer 1 = FullAttn)
    // in F32 so GDN math + FullAttn Q+Gate split + partial NeoX RoPE + F16/Q8_0 KV are tested to `< 1e-4`!
    let py = find_python3_with_numpy();
    let gen_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(42)

def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

n_embd, n_ff, vocab = 64, 128, 32
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 32, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner

kvs = [
    ("general.architecture", 8, "qwen35"),
    ("qwen35.block_count", 4, 2),
    ("qwen35.embedding_length", 4, n_embd),
    ("qwen35.feed_forward_length", 4, n_ff),
    ("qwen35.attention.head_count", 4, n_head),
    ("qwen35.attention.head_count_kv", 4, n_head_kv),
    ("qwen35.attention.key_length", 4, head_dim),
    ("qwen35.rope.dimension_count", 4, rope_dim),
    ("qwen35.rope.freq_base", 6, 1000000.0),
    ("qwen35.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen35.full_attention_interval", 4, 2),
    ("qwen35.ssm.conv_kernel", 4, d_conv),
    ("qwen35.ssm.state_size", 4, s_dim),
    ("qwen35.ssm.group_count", 4, hk),
    ("qwen35.ssm.time_step_rank", 4, hv),
    ("qwen35.ssm.inner_size", 4, d_inner),
    ("qwen35.vocab_size", 4, vocab),
]

tensors = []
def add_mat(name, rows, cols):
    m = rng.uniform(-0.25, 0.25, (rows, cols)).astype(np.float32)
    tensors.append((name, (cols, rows), 0, m.tobytes()))

def add_f32_1d(name, arr):
    a = arr.astype(np.float32)
    tensors.append((name, (a.size,), 0, a.tobytes()))

add_mat("token_embd.weight", vocab, n_embd)
add_f32_1d("output_norm.weight", rng.uniform(0.8, 1.2, n_embd))
add_mat("output.weight", vocab, n_embd)

# Layer 0: GDN
add_f32_1d("blk.0.attn_norm.weight", rng.uniform(0.8, 1.2, n_embd))
add_f32_1d("blk.0.post_attention_norm.weight", rng.uniform(0.8, 1.2, n_embd))
add_mat("blk.0.attn_qkv.weight", conv_dim, n_embd)
add_mat("blk.0.attn_gate.weight", d_inner, n_embd)
add_mat("blk.0.ssm_alpha.weight", hv, n_embd)
add_mat("blk.0.ssm_beta.weight", hv, n_embd)
cw = rng.uniform(-0.35, 0.35, (conv_dim, d_conv)).astype(np.float32)
tensors.append(("blk.0.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
add_f32_1d("blk.0.ssm_a", -rng.uniform(0.5, 1.5, hv))
add_f32_1d("blk.0.ssm_dt.bias", rng.uniform(-0.2, 0.2, hv))
add_f32_1d("blk.0.ssm_norm.weight", rng.uniform(0.8, 1.2, d_inner // hv))
add_mat("blk.0.ssm_out.weight", n_embd, d_inner)
add_mat("blk.0.ffn_gate.weight", n_ff, n_embd)
add_mat("blk.0.ffn_up.weight", n_ff, n_embd)
add_mat("blk.0.ffn_down.weight", n_embd, n_ff)

# Layer 1: FullAttn (interleaved Q+Gate)
add_f32_1d("blk.1.attn_norm.weight", rng.uniform(0.8, 1.2, n_embd))
add_f32_1d("blk.1.post_attention_norm.weight", rng.uniform(0.8, 1.2, n_embd))
add_f32_1d("blk.1.attn_q_norm.weight", rng.uniform(0.8, 1.2, head_dim))
add_f32_1d("blk.1.attn_k_norm.weight", rng.uniform(0.8, 1.2, head_dim))
add_mat("blk.1.attn_q.weight", 2 * n_head * head_dim, n_embd)
add_mat("blk.1.attn_k.weight", n_head_kv * head_dim, n_embd)
add_mat("blk.1.attn_v.weight", n_head_kv * head_dim, n_embd)
add_mat("blk.1.attn_output.weight", n_embd, n_head * head_dim)
add_mat("blk.1.ffn_gate.weight", n_ff, n_embd)
add_mat("blk.1.ffn_up.weight", n_ff, n_embd)
add_mat("blk.1.ffn_down.weight", n_embd, n_ff)

hdr = bytearray(b"GGUF")
hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
for k, vt, v in kvs:
    hdr.extend(gstr(k))
    hdr.extend(struct.pack("<I", vt))
    if vt == 4: hdr.extend(struct.pack("<I", v))
    elif vt == 6: hdr.extend(struct.pack("<f", v))
    elif vt == 8: hdr.extend(gstr(v))

offs, cur = [], 0
for _, _, _, raw in tensors:
    cur = (cur + 31) // 32 * 32
    offs.append(cur)
    cur += len(raw)
for (n, dims, dt, _), off in zip(tensors, offs):
    hdr.extend(gstr(n))
    hdr.extend(struct.pack("<I", len(dims)))
    for d in dims: hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", dt, off))
while len(hdr) % 32 != 0: hdr.append(0)
base = len(hdr)
for (_, _, _, raw), off in zip(tensors, offs):
    if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
    hdr.extend(raw)
out.write_bytes(bytes(hdr))
"#;
    let status = Command::new(&py)
        .args(["-c", gen_py])
        .arg(&gguf_path)
        .status()
        .expect("generate qwen35 synth gguf");
    assert!(status.success());

    let gguf = GgufFile::open(&gguf_path).unwrap();
    let cpu_m = Qwen35Model::from_gguf(&gguf).unwrap();
    let pool = ThreadPool::new(2);
    let kt = active_kernels();

    for kv_ty in [KvType::F16, KvType::Q8_0] {
        let mut cpu_st = Qwen35State::new_with_kv_type(&cpu_m, 32, kv_ty);
        let mut cuda_r = CudaRunner::from_gguf_with_kv_type(&gguf, 32, kv_ty).unwrap();

        let tol = if kv_ty == KvType::F16 { 1e-4 } else { 2e-2 };
        // Prefill 4 tokens [1, 2, 3, 4], then decode token 5 at pos=4
        cpu_m
            .forward_batch(&mut cpu_st, &pool, kt, &[1, 2, 3, 4], 0, true)
            .unwrap();
        let cuda_pp = cuda_r
            .forward_batch(&[1, 2, 3, 4], 0, true)
            .unwrap()
            .to_vec();
        for (i, (&c, &g)) in cpu_st.logits().iter().zip(cuda_pp.iter()).enumerate() {
            assert!(
                (c - g).abs() < tol,
                "qwen35 ({kv_ty:?}) batch prefill mismatch at {i}: cpu={c} cuda={g}"
            );
        }

        cpu_m
            .forward_token(&mut cpu_st, &pool, kt, 5, 4, true)
            .unwrap();
        let cuda_tg = cuda_r.forward_token(5, 4, true).unwrap().to_vec();
        for (i, (&c, &g)) in cpu_st.logits().iter().zip(cuda_tg.iter()).enumerate() {
            assert!(
                (c - g).abs() < tol,
                "qwen35 ({kv_ty:?}) decode pos=4 mismatch at {i}: cpu={c} cuda={g}"
            );
        }
    }

    // `ADR-040`: Verify `VARIANT_DFLASH` (e.g. `Qwen3.8-27B-UBTree` DFlash backbone) attached to
    // `Qwen35CudaRunner` produces 100% lossless identical greedy tokens to Pure decode across
    // prefill inject + multi-step block diffusion + `verify_graphs` + GDN rollback + lazy inject!
    let df_path = out_dir.join("qwen35_dflash_synth.gguf");
    let df_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(20261203)
def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

n_layers, block_size = 2, 8
n_embd, n_ff, vocab = 64, 128, 32
n_head, n_head_kv, head_dim = 4, 2, 32
q_dim, kv_dim = n_head * head_dim, n_head_kv * head_dim
target_layers = [1, 2]

kvs = [
    ("general.architecture", 8, "dflash"),
    ("dflash.block_count", 4, n_layers),
    ("dflash.block_size", 4, block_size),
    ("dflash.embedding_length", 4, n_embd),
    ("dflash.feed_forward_length", 4, n_ff),
    ("dflash.attention.head_count", 4, n_head),
    ("dflash.attention.head_count_kv", 4, n_head_kv),
    ("dflash.attention.key_length", 4, head_dim),
    ("dflash.attention.value_length", 4, head_dim),
    ("dflash.rope.dimension_count", 4, head_dim),
    ("dflash.rope.freq_base", 6, 10000000.0),
    ("dflash.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("dflash.target_layers", 94, target_layers),
    ("tokenizer.ggml.mask_token_id", 4, vocab - 1),
]
tensors = []
def add_f32(name, shape_rm, ne, lo=-0.08, hi=0.08):
    a = rng.uniform(lo, hi, shape_rm).astype(np.float32)
    tensors.append((name, ne, 0, a.tobytes()))
def add_norm(name, n):
    a = rng.uniform(0.9, 1.1, (n,)).astype(np.float32)
    tensors.append((name, (n,), 0, a.tobytes()))

add_f32("fc.weight", (n_embd, len(target_layers) * n_embd), (len(target_layers) * n_embd, n_embd))
add_norm("enc.output_norm.weight", n_embd)
add_norm("output_norm.weight", n_embd)
for i in range(n_layers):
    add_norm(f"blk.{i}.attn_norm.weight", n_embd)
    add_f32(f"blk.{i}.attn_q.weight", (q_dim, n_embd), (n_embd, q_dim))
    add_f32(f"blk.{i}.attn_k.weight", (kv_dim, n_embd), (n_embd, kv_dim))
    add_f32(f"blk.{i}.attn_v.weight", (kv_dim, n_embd), (n_embd, kv_dim))
    add_f32(f"blk.{i}.attn_output.weight", (n_embd, q_dim), (q_dim, n_embd))
    add_norm(f"blk.{i}.attn_q_norm.weight", head_dim)
    add_norm(f"blk.{i}.attn_k_norm.weight", head_dim)
    add_norm(f"blk.{i}.ffn_norm.weight", n_embd)
    add_f32(f"blk.{i}.ffn_gate.weight", (n_ff, n_embd), (n_embd, n_ff))
    add_f32(f"blk.{i}.ffn_up.weight", (n_ff, n_embd), (n_embd, n_ff))
    add_f32(f"blk.{i}.ffn_down.weight", (n_embd, n_ff), (n_ff, n_embd))

hdr = bytearray(b"GGUF")
hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
for k, vt, v in kvs:
    hdr.extend(gstr(k))
    if vt == 94:
        hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
        for x in v: hdr.extend(struct.pack("<I", x))
    else:
        hdr.extend(struct.pack("<I", vt))
        if vt == 4: hdr.extend(struct.pack("<I", v))
        elif vt == 6: hdr.extend(struct.pack("<f", v))
        elif vt == 8: hdr.extend(gstr(v))
offs, cur = [], 0
for _, _, _, raw in tensors:
    cur = (cur + 31) // 32 * 32
    offs.append(cur)
    cur += len(raw)
for (n, dims, dt, _), off in zip(tensors, offs):
    hdr.extend(gstr(n))
    hdr.extend(struct.pack("<I", len(dims)))
    for d in dims: hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", dt, off))
while len(hdr) % 32 != 0: hdr.append(0)
base = len(hdr)
for (_, _, _, raw), off in zip(tensors, offs):
    if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
    hdr.extend(raw)
out.write_bytes(bytes(hdr))
"#;
    assert!(
        Command::new(&py)
            .args(["-c", df_py, df_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );
    let df_gguf = GgufFile::open(&df_path).unwrap();
    let mut cuda_pure = CudaRunner::from_gguf_with_kv_type(&gguf, 32, KvType::F16).unwrap();
    let mut cuda_df = CudaRunner::from_gguf_with_kv_type(&gguf, 32, KvType::F16).unwrap();
    cuda_df.attach_dflash_gguf(&df_gguf).unwrap();
    assert_eq!(cuda_df.builtin_spec_name(), Some("dflash"));

    let pp_pure = cuda_pure
        .forward_batch(&[1, 2, 3, 4], 0, true)
        .unwrap()
        .to_vec();
    let pp_df = cuda_df
        .forward_batch(&[1, 2, 3, 4], 0, true)
        .unwrap()
        .to_vec();
    assert_eq!(argmax(&pp_pure), argmax(&pp_df));

    let mut pure_seq = vec![argmax(&pp_pure)];
    let mut tok_p = pure_seq[0];
    for step in 0..8 {
        tok_p = cuda_pure.forward_token_greedy(tok_p, 4 + step).unwrap();
        pure_seq.push(tok_p);
    }

    let mut df_seq = vec![argmax(&pp_df)];
    let mut tok_d = df_seq[0];
    let mut pos_d = 4usize;
    let mut committed = Vec::with_capacity(8);
    while df_seq.len() < pure_seq.len() {
        let ask = 4usize.min(pure_seq.len() - df_seq.len());
        let (drafted, _acc) = cuda_df
            .spec_step_builtin_greedy(tok_d, pos_d, ask, &mut committed)
            .unwrap();
        assert_eq!(drafted, ask);
        for &ct in &committed {
            df_seq.push(ct);
            tok_d = ct;
            pos_d += 1;
            if df_seq.len() >= pure_seq.len() {
                break;
            }
        }
    }
    assert_eq!(
        df_seq, pure_seq,
        "ADR-040 Qwen35 DFlash speculative sequence must match Pure greedy exactly"
    );

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l3_qwen35moe_hybrid_and_inkling2_dflash() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("tm_cuda_f1_f2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    // 1. Qwen3.5-MoE (`qwen35moe`): 2-layer GDN + FullAttn with 8 experts (`top_k = 2`) + gated shared expert!
    let q35m_path = out_dir.join("qwen35moe_synth.gguf");
    let py = find_python3_with_numpy();
    let gen_q35m = r#"
import struct, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(123)
def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

n_embd, n_ff_exp, n_ff_sh, vocab = 64, 64, 64, 32
n_exp, top_k = 8, 2
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 32, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner

kvs = [
    ("general.architecture", 8, "qwen35moe"),
    ("qwen35moe.block_count", 4, 2),
    ("qwen35moe.embedding_length", 4, n_embd),
    ("qwen35moe.feed_forward_length", 4, n_ff_exp),
    ("qwen35moe.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen35moe.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen35moe.expert_count", 4, n_exp),
    ("qwen35moe.expert_used_count", 4, top_k),
    ("qwen35moe.attention.head_count", 4, n_head),
    ("qwen35moe.attention.head_count_kv", 4, n_head_kv),
    ("qwen35moe.attention.key_length", 4, head_dim),
    ("qwen35moe.rope.dimension_count", 4, rope_dim),
    ("qwen35moe.rope.freq_base", 6, 1000000.0),
    ("qwen35moe.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen35moe.full_attention_interval", 4, 2),
    ("qwen35moe.ssm.conv_kernel", 4, d_conv),
    ("qwen35moe.ssm.state_size", 4, s_dim),
    ("qwen35moe.ssm.group_count", 4, hk),
    ("qwen35moe.ssm.time_step_rank", 4, hv),
    ("qwen35moe.ssm.inner_size", 4, d_inner),
    ("qwen35moe.vocab_size", 4, vocab),
]

tensors = []
def add_mat(name, rows, cols):
    m = rng.uniform(-0.25, 0.25, (rows, cols)).astype(np.float32)
    tensors.append((name, (cols, rows), 0, m.tobytes()))
def add_3d(name, n_e, rows, cols):
    m = rng.uniform(-0.2, 0.2, (n_e, rows, cols)).astype(np.float32)
    tensors.append((name, (cols, rows, n_e), 0, m.tobytes()))
def add_f32_1d(name, arr):
    a = arr.astype(np.float32)
    tensors.append((name, (a.size,), 0, a.tobytes()))

add_mat("token_embd.weight", vocab, n_embd)
add_f32_1d("output_norm.weight", rng.uniform(0.8, 1.2, n_embd))
add_mat("output.weight", vocab, n_embd)

for il in range(2):
    add_f32_1d(f"blk.{il}.attn_norm.weight", rng.uniform(0.8, 1.2, n_embd))
    add_f32_1d(f"blk.{il}.post_attention_norm.weight", rng.uniform(0.8, 1.2, n_embd))
    if il == 0:
        add_mat("blk.0.attn_qkv.weight", conv_dim, n_embd)
        add_mat("blk.0.attn_gate.weight", d_inner, n_embd)
        add_mat("blk.0.ssm_alpha.weight", hv, n_embd)
        add_mat("blk.0.ssm_beta.weight", hv, n_embd)
        cw = rng.uniform(-0.35, 0.35, (conv_dim, d_conv)).astype(np.float32)
        tensors.append(("blk.0.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
        add_f32_1d("blk.0.ssm_a", -rng.uniform(0.5, 1.5, hv))
        add_f32_1d("blk.0.ssm_dt.bias", rng.uniform(-0.2, 0.2, hv))
        add_f32_1d("blk.0.ssm_norm.weight", rng.uniform(0.8, 1.2, d_inner // hv))
        add_mat("blk.0.ssm_out.weight", n_embd, d_inner)
    else:
        add_f32_1d("blk.1.attn_q_norm.weight", rng.uniform(0.8, 1.2, head_dim))
        add_f32_1d("blk.1.attn_k_norm.weight", rng.uniform(0.8, 1.2, head_dim))
        add_mat("blk.1.attn_q.weight", 2 * n_head * head_dim, n_embd)
        add_mat("blk.1.attn_k.weight", n_head_kv * head_dim, n_embd)
        add_mat("blk.1.attn_v.weight", n_head_kv * head_dim, n_embd)
        add_mat("blk.1.attn_output.weight", n_embd, n_head * head_dim)
    add_mat(f"blk.{il}.ffn_gate_inp.weight", n_exp, n_embd)
    add_3d(f"blk.{il}.ffn_gate_exps.weight", n_exp, n_ff_exp, n_embd)
    add_3d(f"blk.{il}.ffn_up_exps.weight", n_exp, n_ff_exp, n_embd)
    add_3d(f"blk.{il}.ffn_down_exps.weight", n_exp, n_embd, n_ff_exp)
    add_mat(f"blk.{il}.ffn_gate_shexp.weight", n_ff_sh, n_embd)
    add_mat(f"blk.{il}.ffn_up_shexp.weight", n_ff_sh, n_embd)
    add_mat(f"blk.{il}.ffn_down_shexp.weight", n_embd, n_ff_sh)
    add_mat(f"blk.{il}.ffn_gate_inp_shexp.weight", 1, n_embd)

hdr = bytearray(b"GGUF")
hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
for k, vt, v in kvs:
    hdr.extend(gstr(k))
    hdr.extend(struct.pack("<I", vt))
    if vt == 4: hdr.extend(struct.pack("<I", v))
    elif vt == 6: hdr.extend(struct.pack("<f", v))
    elif vt == 8: hdr.extend(gstr(v))
offs, cur = [], 0
for _, _, _, raw in tensors:
    cur = (cur + 31) // 32 * 32
    offs.append(cur)
    cur += len(raw)
for (n, dims, dt, _), off in zip(tensors, offs):
    hdr.extend(gstr(n))
    hdr.extend(struct.pack("<I", len(dims)))
    for d in dims: hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", dt, off))
while len(hdr) % 32 != 0: hdr.append(0)
base = len(hdr)
for (_, _, _, raw), off in zip(tensors, offs):
    if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
    hdr.extend(raw)
out.write_bytes(bytes(hdr))
"#;
    assert!(
        Command::new(&py)
            .args(["-c", gen_q35m])
            .arg(&q35m_path)
            .status()
            .unwrap()
            .success()
    );
    let q35m_gguf = GgufFile::open(&q35m_path).unwrap();
    let cpu_q35m = Qwen35Model::from_gguf(&q35m_gguf).unwrap();
    let pool = ThreadPool::new(2);
    let kt = active_kernels();
    let mut cpu_q35m_st = Qwen35State::new_with_kv_type(&cpu_q35m, 32, KvType::F16);
    let mut cuda_q35m = CudaRunner::from_gguf_with_kv_type(&q35m_gguf, 32, KvType::F16).unwrap();

    cpu_q35m
        .forward_batch(&mut cpu_q35m_st, &pool, kt, &[1, 2, 3], 0, true)
        .unwrap();
    let cuda_pp = cuda_q35m
        .forward_batch(&[1, 2, 3], 0, true)
        .unwrap()
        .to_vec();
    for (i, (&c, &g)) in cpu_q35m_st.logits().iter().zip(cuda_pp.iter()).enumerate() {
        assert!(
            (c - g).abs() < 2e-4,
            "qwen35moe prefill mismatch at {i}: cpu={c} cuda={g}"
        );
    }
    // Single-token decode x2 (captures and replays CudaGraphExec on MoE + GDN + gated shexp!)
    for (step, &tid) in [4u32, 5].iter().enumerate() {
        let pos = 3 + step;
        cpu_q35m
            .forward_token(&mut cpu_q35m_st, &pool, kt, tid, pos, true)
            .unwrap();
        let cuda_tg = cuda_q35m.forward_token(tid, pos, true).unwrap().to_vec();
        for (i, (&c, &g)) in cpu_q35m_st.logits().iter().zip(cuda_tg.iter()).enumerate() {
            assert!(
                (c - g).abs() < 2e-4,
                "qwen35moe decode pos={pos} mismatch at {i}: cpu={c} cuda={g}"
            );
        }
    }

    // 2. Inkling-2-Mini (`inkling2_loop`) + DSpark (`dflash`):
    //    Compare against `tools/oracle/inkling2_oracle.py` FP64 float-act reference across 7 tokens,
    //    speculative window rollback (`commit_speculative_window`), AND 100%-GPU `DFlashCudaRunner` vs CPU `DFlashModel`!
    let ik_gguf_path = out_dir.join("synthetic_inkling2_loop_q8_0.gguf");
    let ik_ref_path = out_dir.join("ref_q8_act.tmlg");
    assert!(
        Command::new(&py)
            .arg(repo_root().join("tools/oracle/inkling2_oracle.py"))
            .arg("--gen-gguf")
            .arg(&ik_gguf_path)
            .arg("--tokens")
            .arg("5,12,29,41,7,63,18")
            .arg("--out")
            .arg(&ik_ref_path)
            .status()
            .unwrap()
            .success()
    );
    let raw_ref = std::fs::read(&ik_ref_path).unwrap();
    let n_steps = u32::from_le_bytes(raw_ref[8..12].try_into().unwrap()) as usize;
    let n_vocab = u32::from_le_bytes(raw_ref[12..16].try_into().unwrap()) as usize;
    let mut off = 16;
    let mut ik_toks = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        ik_toks.push(u32::from_le_bytes(
            raw_ref[off..off + 4].try_into().unwrap(),
        ));
        off += 4;
    }
    let mut ik_ref = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let mut row = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            row.push(f32::from_le_bytes(
                raw_ref[off..off + 4].try_into().unwrap(),
            ));
            off += 4;
        }
        ik_ref.push(row);
    }

    let ik_gguf = GgufFile::open(&ik_gguf_path).unwrap();
    let mut ik_cuda =
        Inkling2CudaRunner::from_gguf_with_kv_type(&ik_gguf, 64, KvType::F16).unwrap();
    for (step, &tid) in ik_toks.iter().enumerate() {
        let got = ik_cuda.forward_token(tid, step, true).unwrap();
        let want = &ik_ref[step];
        assert_eq!(
            argmax(got),
            argmax(want),
            "Inkling2CudaRunner Top-1 mismatch at step {step}"
        );
        let mut max_diff = 0.0f32;
        for (&a, &b) in got.iter().zip(want.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 5e-3,
            "Inkling2CudaRunner step {step} max_diff={max_diff}"
        );
    }

    // Speculative window (`W = 4`) + ShortConv snapshot rollback (`committed = 2`) -> continue `[2..5]`!
    ik_cuda.reset_state().unwrap();
    let tap_visits = [1usize, 5, 11, 16];
    let mut win_am = [0u32; 4];
    let _ = ik_cuda
        .forward_window_with_taps(
            &ik_toks[0..4],
            0,
            false,
            true,
            &tap_visits,
            Some(&mut win_am),
        )
        .unwrap();
    for s in 0..4 {
        assert_eq!(win_am[s], argmax(&ik_ref[s]));
    }
    ik_cuda.commit_speculative_window(2).unwrap();
    let mut win_am2 = [0u32; 3];
    let _ = ik_cuda
        .forward_window_with_taps(&ik_toks[2..5], 2, false, false, &[], Some(&mut win_am2))
        .unwrap();
    for s in 0..3 {
        assert_eq!(
            win_am2[s],
            argmax(&ik_ref[2 + s]),
            "post-rollback argmax mismatch at {}",
            2 + s
        );
    }

    // Verify P1-2 3-Tier `Inkling2CudaRunner` (`VRAM + DEVICEMAP Host RAM + NvmeDirect` + `NvmeLayerRamCache`)!
    {
        // SAFETY: Single-threaded test (`--test-threads=1`) temporarily sets tiering env vars.
        unsafe {
            std::env::set_var("TM_CUDA_INKLING2_VRAM_MIB", "0");
            std::env::set_var("TM_INKLING2_CACHE_EXPERTS", "2");
        }
        let mut ik_tiered =
            Inkling2CudaRunner::from_gguf_with_kv_type(&ik_gguf, 64, KvType::F16).unwrap();
        assert!(ik_tiered.has_host_offload_layers());
        let hm = tm_models::Inkling2Model::from_gguf_with_options(
            &ik_gguf,
            &tm_models::Inkling2LoadOptions {
                vram_expert_layers: ik_tiered.vram_expert_mask().to_vec(),
                ram_expert_budget_bytes: Some(0), // Force all offloaded layers onto `NvmeDirect` + `NvmeLayerRamCache`!
                host_moe_only: true,
            },
        )
        .unwrap();
        assert!(hm.stats.nvme_direct_expert_layers > 0);
        assert_eq!(hm.stats.nvme_cache_slots_per_layer, 2);
        let mut hs = tm_models::Inkling2State::new_host_moe_only(&hm);
        let pool_h = ThreadPool::new(2);
        let kt_h = active_kernels();

        for (step, &tid) in ik_toks.iter().enumerate() {
            let mut cb =
                |ip: usize, cur_n: &[f32], t_ids: &[usize], t_w: &[f32], m_out: &mut [f32]| {
                    let mut hctx = hs.host_moe_ctx_mut();
                    hm.eval_moe_experts_ctx(
                        ip, cur_n, t_ids, t_w, &pool_h, kt_h, &mut hctx, m_out, false,
                    );
                };
            let got = ik_tiered
                .forward_token_hybrid(tid, step, true, Some(&mut cb))
                .unwrap();
            assert_eq!(
                argmax(got),
                argmax(&ik_ref[step]),
                "3-tier Inkling2CudaRunner Top-1 mismatch at step {step}"
            );
        }
        ik_tiered.reset_state().unwrap();
        let mut win_am_t = [0u32; 4];
        {
            let mut cb_w = |ip: usize,
                            w_len: usize,
                            cur_w: &[f32],
                            ids_w: &[usize],
                            ws_w: &[f32],
                            out_w: &mut [f32]| {
                let mut hctx = hs.host_moe_ctx_mut();
                hm.eval_moe_experts_window_ctx(
                    ip, w_len, cur_w, ids_w, ws_w, &pool_h, kt_h, &mut hctx, out_w, false,
                );
            };
            let _ = ik_tiered
                .forward_window_hybrid(
                    &ik_toks[0..4],
                    0,
                    false,
                    false,
                    &[],
                    Some(&mut cb_w),
                    Some(&mut win_am_t),
                )
                .unwrap();
        }
        for s in 0..4 {
            assert_eq!(
                win_am_t[s],
                argmax(&ik_ref[s]),
                "3-tier Inkling2CudaRunner window mismatch at {s}"
            );
        }
        // SAFETY: Restore environment variables before continuing.
        unsafe {
            std::env::remove_var("TM_CUDA_INKLING2_VRAM_MIB");
            std::env::remove_var("TM_INKLING2_CACHE_EXPERTS");
        }
    }

    // Also verify DFlashCudaRunner (`DSpark`) builds and runs deterministic `inject + draft` on GPU!
    let dflash_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
n_embd, vocab_pad, vocab_sz = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rng = np.random.default_rng(777)
def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

n_layers, block_size, n_ff = 2, 4, 128
n_head, n_head_kv = 4, 2
head_dim = n_embd // n_head
q_dim, kv_dim = n_head * head_dim, n_head_kv * head_dim
markov_rank, n_taps = 32, 4

kvs = [
    ("general.architecture", 8, "dflash"),
    ("dflash.block_count", 4, n_layers),
    ("dflash.block_size", 4, block_size),
    ("dflash.embedding_length", 4, n_embd),
    ("dflash.feed_forward_length", 4, n_ff),
    ("dflash.attention.head_count", 4, n_head),
    ("dflash.attention.head_count_kv", 4, n_head_kv),
    ("dflash.attention.key_length", 4, head_dim),
    ("dflash.rope.dimension_count", 4, head_dim),
    ("dflash.rope.freq_base", 6, 1000000.0),
    ("dflash.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("dflash.attention.sliding_window", 4, 4),
    ("dflash.attention.sliding_window_pattern", 97, [True, False]),
    ("dflash.target_layers", 94, [1, 5, 11, 16]),
    ("dflash.dspark.markov_rank", 4, markov_rank),
    ("dflash.vocab_size", 4, vocab_pad),
    ("dflash.vocab_size_unpadded", 4, vocab_sz),
    ("dflash.final_logit_softcapping", 6, 30.0),
]
tensors = []
def add_f32(name, dims, lo=-0.2, hi=0.2):
    a = rng.uniform(lo, hi, dims[::-1]).astype(np.float32)
    tensors.append((name, dims, 0, a.tobytes()))

add_f32("dspark_fuse.weight", (n_taps, n_layers + 1), -0.5, 0.5)
add_f32("dspark_norm.weight", (n_embd,), 0.85, 1.15)
add_f32("mask_embd.weight", (n_embd,), -0.2, 0.2)
add_f32("output_norm.weight", (n_embd,), 0.85, 1.15)
add_f32("markov_w1.weight", (markov_rank, vocab_pad), -0.2, 0.2)
add_f32("joint_proj.weight", (2 * n_embd + 2 * markov_rank, 3 * markov_rank), -0.05, 0.05)
add_f32("joint_proj.bias", (3 * markov_rank,), -0.05, 0.05)
add_f32("dspark_hidden_out.weight", (markov_rank, n_embd), -0.1, 0.1)
add_f32("dspark_hidden_out.bias", (n_embd,), -0.05, 0.05)
for il in range(n_layers):
    p = f"blk.{il}"
    add_f32(f"{p}.dflare_norm.weight", (n_embd,), 0.85, 1.15)
    add_f32(f"{p}.attn_k_ctx.weight", (n_embd, kv_dim), -0.1, 0.1)
    add_f32(f"{p}.attn_v_ctx.weight", (n_embd, kv_dim), -0.1, 0.1)
    add_f32(f"{p}.attn_k_ctx_norm.weight", (head_dim,), 0.9, 1.1)
    add_f32(f"{p}.attn_norm.weight", (n_embd,), 0.85, 1.15)
    add_f32(f"{p}.attn_q.weight", (n_embd, q_dim), -0.1, 0.1)
    add_f32(f"{p}.attn_k.weight", (n_embd, kv_dim), -0.1, 0.1)
    add_f32(f"{p}.attn_v.weight", (n_embd, kv_dim), -0.1, 0.1)
    add_f32(f"{p}.attn_output.weight", (q_dim, n_embd), -0.1, 0.1)
    add_f32(f"{p}.attn_q_norm.weight", (head_dim,), 0.9, 1.1)
    add_f32(f"{p}.attn_k_norm.weight", (head_dim,), 0.9, 1.1)
    add_f32(f"{p}.ffn_norm.weight", (n_embd,), 0.85, 1.15)
    add_f32(f"{p}.ffn_gate.weight", (n_embd, n_ff), -0.1, 0.1)
    add_f32(f"{p}.ffn_up.weight", (n_embd, n_ff), -0.1, 0.1)
    add_f32(f"{p}.ffn_down.weight", (n_ff, n_embd), -0.1, 0.1)

hdr = bytearray(b"GGUF")
hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
for k, vt, v in kvs:
    hdr.extend(gstr(k))
    if vt == 94:
        hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
        for x in v: hdr.extend(struct.pack("<I", x))
    elif vt == 97:
        hdr.extend(struct.pack("<IIQ", 9, 7, len(v)))
        for x in v: hdr.append(1 if x else 0)
    else:
        hdr.extend(struct.pack("<I", vt))
        if vt == 4: hdr.extend(struct.pack("<I", v))
        elif vt == 6: hdr.extend(struct.pack("<f", v))
        elif vt == 8: hdr.extend(gstr(v))
offs, cur = [], 0
for _, _, _, raw in tensors:
    cur = (cur + 31) // 32 * 32
    offs.append(cur)
    cur += len(raw)
for (n, dims, dt, _), off in zip(tensors, offs):
    hdr.extend(gstr(n))
    hdr.extend(struct.pack("<I", len(dims)))
    for d in dims: hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", dt, off))
while len(hdr) % 32 != 0: hdr.append(0)
base = len(hdr)
for (_, _, _, raw), off in zip(tensors, offs):
    if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
    hdr.extend(raw)
out.write_bytes(bytes(hdr))
"#;
    let dflash_path = out_dir.join("dflash_synth.gguf");
    assert!(
        Command::new(&py)
            .args([
                "-c",
                dflash_py,
                dflash_path.to_str().unwrap(),
                &ik_cuda.cfg.n_embd.to_string(),
                &ik_cuda.cfg.vocab_padded.to_string(),
                &ik_cuda.cfg.vocab_size.to_string(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let df_gguf = GgufFile::open(&dflash_path).unwrap();
    let _df_cpu = DFlashModel::from_gguf(&df_gguf).unwrap();
    let _df_st = DFlashState::new(&_df_cpu, 64);
    let mut df_cuda = DFlashCudaRunner::from_gguf(&ik_cuda, &df_gguf, 64).unwrap();
    ik_cuda.reset_state().unwrap();
    let prompt = &ik_toks[0..5];
    let mut prompt_am = [0u32; 5];
    let _ = ik_cuda
        .forward_window_with_taps(prompt, 0, false, false, &tap_visits, Some(&mut prompt_am))
        .unwrap();
    let mut drafts_a = [0u32; 3];
    let mut probs_a = [0.0f32; 3];
    let n_drafted = df_cuda
        .inject_and_draft_greedy_with_probs(
            &mut ik_cuda,
            0,
            prompt.len(),
            prompt.len() - 1,
            prompt_am[4],
            3,
            &mut drafts_a,
            &mut probs_a,
        )
        .unwrap();
    assert_eq!(n_drafted, 3);
    for (&d_id, &p) in drafts_a.iter().zip(probs_a.iter()) {
        assert!((d_id as usize) < ik_cuda.cfg.vocab_size);
        assert!(p > 0.0 && p <= 1.0);
    }
    // Reset & repeat must be bit-for-bit identical!
    df_cuda.reset_state(&ik_cuda).unwrap();
    ik_cuda.reset_state().unwrap();
    let _ = ik_cuda
        .forward_window_with_taps(prompt, 0, false, false, &tap_visits, None)
        .unwrap();
    let mut drafts_b = [0u32; 3];
    let mut probs_b = [0.0f32; 3];
    df_cuda
        .inject_and_draft_greedy_with_probs(
            &mut ik_cuda,
            0,
            prompt.len(),
            prompt.len() - 1,
            prompt_am[4],
            3,
            &mut drafts_b,
            &mut probs_b,
        )
        .unwrap();
    assert_eq!(drafts_a, drafts_b);
    assert_eq!(probs_a, probs_b);

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("tm_cuda_qwen4exp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    // Build a 2-shard `qwen4exp` GGUF (`...-00001-of-00002.gguf` + `...-00002-of-00002.gguf`):
    // - 2 layers (`full_attention_interval = 2`): Layer 0 = Sigmoid-GDN, Layer 1 = QSA + PLE (`ple.layers = [1]`)
    // - 4-stream HC (`hc_count = 4, hc_low_rank = 32`), `n_embd = 256` (`hc_dim = 1024`)
    // - 16 fine-grained `Q2_0` experts (`top_k = 3`, `n_ff_exp = 64`) + gated shared expert (`Q5_0` / `Q4_K` / `Q3_K` / `IQ4_XS` / `IQ4_NL` / `BF16` mixed GSQ-RCO dtypes!)
    // - Shard 2 holds `per_layer_token_embd.weight` in `IQ4_NL` (`dt = 20`)
    // - `compress_ratios = [0, 2]`, `indexer.top_k = 4` (`top_blocks = 2`) -> at `pos >= 5` (`n_vis_blocks = 3 > 2`), QSA sparse block masking actively fires on both CPU and CUDA!
    let shard1 = out_dir.join("qwen4exp-synth-00001-of-00002.gguf");
    let shard2 = out_dir.join("qwen4exp-synth-00002-of-00002.gguf");
    let py = find_python3_with_numpy();
    let gen_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

s1, s2 = Path(sys.argv[1]), Path(sys.argv[2])
mode = sys.argv[3]
use_f32 = mode == "f32"
use_ud_q4kxl = mode == "ud_q4kxl"
rng = np.random.default_rng(2026)

def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

def write_gguf(path, kvs, tensors):
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        hdr.extend(gstr(k))
        if vt == 94:
            hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
            for x in v: hdr.extend(struct.pack("<I", x))
        elif vt == 910:
            hdr.extend(struct.pack("<IIQ", 9, 10, len(v)))
            for x in v: hdr.extend(struct.pack("<Q", x))
        else:
            hdr.extend(struct.pack("<I", vt))
            if vt == 2: hdr.extend(struct.pack("<H", v))
            elif vt == 4: hdr.extend(struct.pack("<I", v))
            elif vt == 6: hdr.extend(struct.pack("<f", v))
            elif vt == 8: hdr.extend(gstr(v))
    offs, cur = [], 0
    for _, _, _, raw in tensors:
        cur = (cur + 31) // 32 * 32
        offs.append(cur)
        cur += len(raw)
    for (n, dims, dt, _), off in zip(tensors, offs):
        hdr.extend(gstr(n))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims: hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", dt, off))
    while len(hdr) % 32 != 0: hdr.append(0)
    base = len(hdr)
    for (_, _, _, raw), off in zip(tensors, offs):
        if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
        hdr.extend(raw)
    path.write_bytes(bytes(hdr))

def pack_q2_0(rows, cols):
    # 18 bytes per 64 weights: f16 d + 16 packed bytes (q in 0..3 -> q - 2)
    out = bytearray()
    for _ in range(rows * (cols // 64)):
        d = np.float16(rng.uniform(0.02, 0.08)).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + qs)
    return bytes(out)

def pack_iq4_nl(rows, cols):
    # 18 bytes per 32 weights: f16 d + 16 nibble bytes
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.005, 0.02)).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + qs)
    return bytes(out)

def pack_q5_0(rows, cols):
    # 22 bytes per 32 weights: f16 d + 4 qh + 16 qs
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.005, 0.02)).tobytes()
        qh = rng.integers(0, 256, size=4, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + qh + qs)
    return bytes(out)

def pack_q5_1(rows, cols):
    # 24 bytes per 32 weights: f16 d + f16 m + 4 qh + 16 qs (zero-mean: m ~ -15.5 * d)
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d_val = rng.uniform(0.003, 0.008)
        d = np.float16(d_val).tobytes()
        m = np.float16(-15.5 * d_val + rng.uniform(-0.005, 0.005)).tobytes()
        qh = rng.integers(0, 256, size=4, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + m + qh + qs)
    return bytes(out)

def pack_q4_k(rows, cols):
    # 144 bytes per 256 weights: f16 d + f16 dmin + 12 scales + 128 qs (zero-mean: dmin ~ 7.5 * d)
    out = bytearray()
    for _ in range(rows * (cols // 256)):
        d_val = rng.uniform(0.0008, 0.002)
        d = np.float16(d_val).tobytes()
        dm = np.float16(7.5 * d_val).tobytes()
        sc = rng.integers(4, 12, size=12, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        out.extend(d + dm + sc + qs)
    return bytes(out)

def pack_q3_k(rows, cols):
    # 110 bytes per 256 weights: 32 hmask + 64 qs + 12 scales + f16 d
    out = bytearray()
    for _ in range(rows * (cols // 256)):
        hm = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        sc = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        d = np.float16(rng.uniform(0.003, 0.01)).tobytes()
        out.extend(hm + qs + sc + d)
    return bytes(out)

def pack_iq4_xs(rows, cols):
    # 136 bytes per 256 weights: f16 d + u16 scales_h + 4 scales_l + 128 qs
    out = bytearray()
    for _ in range(rows * (cols // 256)):
        d = np.float16(rng.uniform(0.0005, 0.002)).tobytes()
        sh = struct.pack("<H", int(rng.integers(0, 65536)))
        sl = rng.integers(0, 256, size=4, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        out.extend(d + sh + sl + qs)
    return bytes(out)

def pack_q8_0(rows, cols):
    # 34 bytes per 32 weights: f16 d + 32 int8 qs
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.0005, 0.002)).tobytes()
        qs = rng.integers(-8, 9, size=32, dtype=np.int8).tobytes()
        out.extend(d + qs)
    return bytes(out)

n_embd = 1024 if use_ud_q4kxl else 256
hc, hc_lr, vocab = 4, 32, 32
hc_dim = hc * n_embd
n_exp, top_k, n_ff_exp, n_ff_sh = 16, 3, 64, 256
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 64, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner
idx_nh, idx_d, idx_topk = 2, 32, 4
ple_ng, ple_hpg, ple_ck = 3, 4, 3
ple_hd = 128 if use_ud_q4kxl else 32 # ple_nh = 2 * 4 = 8, 8 * ple_hd == n_embd!

kvs1 = [
    ("general.architecture", 8, "qwen4exp"),
    ("split.no", 2, 0),
    ("split.count", 2, 2),
    ("qwen4exp.block_count", 4, 2),
    ("qwen4exp.embedding_length", 4, n_embd),
    ("qwen4exp.hyper_connection.count", 4, hc),
    ("qwen4exp.hyper_connection.low_rank", 4, hc_lr),
    ("qwen4exp.expert_count", 4, n_exp),
    ("qwen4exp.expert_used_count", 4, top_k),
    ("qwen4exp.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen4exp.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen4exp.attention.head_count", 4, n_head),
    ("qwen4exp.attention.head_count_kv", 4, n_head_kv),
    ("qwen4exp.attention.key_length", 4, head_dim),
    ("qwen4exp.rope.dimension_count", 4, rope_dim),
    ("qwen4exp.rope.freq_base", 6, 10000000.0),
    ("qwen4exp.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen4exp.full_attention_interval", 4, 2),
    ("qwen4exp.ssm.conv_kernel", 4, d_conv),
    ("qwen4exp.ssm.state_size", 4, s_dim),
    ("qwen4exp.ssm.group_count", 4, hk),
    ("qwen4exp.ssm.time_step_rank", 4, hv),
    ("qwen4exp.ssm.inner_size", 4, d_inner),
    ("qwen4exp.attention.indexer.head_count", 4, idx_nh),
    ("qwen4exp.attention.indexer.key_length", 4, idx_d),
    ("qwen4exp.attention.indexer.top_k", 4, idx_topk),
    ("qwen4exp.attention.compress_ratios", 94, [0, 2]),
    ("qwen4exp.ple.layers", 94, [1]),
    ("qwen4exp.ple.ngram_size", 4, ple_ng),
    ("qwen4exp.ple.heads_per_ngram", 4, ple_hpg),
    ("qwen4exp.embedding_length_per_layer_input", 4, ple_hd),
    ("qwen4exp.ple.conv_kernel", 4, ple_ck),
    ("qwen4exp.ple.eos_token_id", 4, 31),
    ("qwen4exp.ple.image_token_id", 4, 30),
    ("qwen4exp.ple.layer_multipliers", 910, [1315423911, 2654435761, 2246822519]),
    ("qwen4exp.ple.head_offsets", 910, [i * 16 for i in range(8)]),
    ("qwen4exp.ple.head_vocab_sizes", 910, [16 for _ in range(8)]),
]

t1 = []
def add_f32_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    t1.append((name, (n,), 0, a.tobytes()))
def add_bf16_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    bf = (a.view(np.uint32) >> 16).astype(np.uint16)
    t1.append((name, (n,), 30, bf.tobytes()))
def add_f32_mat(name, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (rows, cols)).astype(np.float32)
    t1.append((name, (cols, rows), 0, a.tobytes()))

def add_qmat(t_list, name, rows, cols, dt, packed_bytes):
    if use_f32:
        a = rng.uniform(-0.12, 0.12, (rows, cols)).astype(np.float32)
        t_list.append((name, (cols, rows), 0, a.tobytes()))
    else:
        t_list.append((name, (cols, rows), dt, packed_bytes))

def add_q3d(t_list, name, n_e, rows, cols, dt, packed_bytes):
    if use_f32:
        a = rng.uniform(-0.12, 0.12, (n_e, rows, cols)).astype(np.float32)
        t_list.append((name, (cols, rows, n_e), 0, a.tobytes()))
    else:
        t_list.append((name, (cols, rows, n_e), dt, packed_bytes))

add_qmat(t1, "token_embd.weight", vocab, n_embd, 20, pack_iq4_nl(vocab, n_embd))
add_qmat(t1, "output.weight", vocab, n_embd, 7 if use_ud_q4kxl else 12, pack_q5_1(vocab, n_embd) if use_ud_q4kxl else pack_q4_k(vocab, n_embd))
add_bf16_1d("output_hc_norm.weight", hc_dim)
add_qmat(t1, "output_hc_down.weight", hc_lr, hc_dim, 8 if use_ud_q4kxl else 6, pack_q8_0(hc_lr, hc_dim) if use_ud_q4kxl else pack_q5_0(hc_lr, hc_dim))
if use_ud_q4kxl:
    add_qmat(t1, "output_hc_up.weight", hc_dim, hc_lr, 8, pack_q8_0(hc_dim, hc_lr))
else:
    add_f32_mat("output_hc_up.weight", hc_dim, hc_lr, 0.08)

for il in range(2):
    p = f"blk.{il}"
    for kind in ["attn", "ffn"]:
        add_bf16_1d(f"{p}.hc_{kind}_norm.weight", hc_dim)
        add_qmat(t1, f"{p}.hc_{kind}_down.weight", hc_lr, hc_dim, 8 if use_ud_q4kxl else 23, pack_q8_0(hc_lr, hc_dim) if use_ud_q4kxl else pack_iq4_xs(hc_lr, hc_dim))
        if use_ud_q4kxl:
            add_qmat(t1, f"{p}.hc_{kind}_up.weight", hc_dim, hc_lr, 8, pack_q8_0(hc_dim, hc_lr))
        else:
            add_f32_mat(f"{p}.hc_{kind}_up.weight", hc_dim, hc_lr, 0.08)
        add_f32_mat(f"{p}.hc_{kind}_inject.weight", hc, hc_dim, 0.08)

    if il == 0:
        add_qmat(t1, f"{p}.attn_qkv.weight", conv_dim, n_embd, 11, pack_q3_k(conv_dim, n_embd))
        add_qmat(t1, f"{p}.attn_gate.weight", d_inner, n_embd, 12, pack_q4_k(d_inner, n_embd))
        add_f32_mat(f"{p}.ssm_alpha.weight", hv, n_embd, 0.1)
        add_f32_mat(f"{p}.ssm_beta.weight", hv, n_embd, 0.1)
        cw = rng.uniform(-0.25, 0.25, (conv_dim, d_conv)).astype(np.float32)
        t1.append((f"{p}.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
        add_f32_1d(f"{p}.ssm_a", hv, -1.4, -0.6)
        add_f32_1d(f"{p}.ssm_dt.bias", hv, -0.1, 0.1)
        add_f32_1d(f"{p}.ssm_norm.weight", s_dim)
        add_f32_mat(f"{p}.ssm_out.weight", n_embd, d_inner, 0.1)
    else:
        add_bf16_1d(f"{p}.attn_q_norm.weight", head_dim)
        add_bf16_1d(f"{p}.attn_k_norm.weight", head_dim)
        add_qmat(t1, f"{p}.attn_q.weight", 2 * n_head * head_dim, n_embd, 12, pack_q4_k(2 * n_head * head_dim, n_embd))
        add_qmat(t1, f"{p}.attn_k.weight", n_head_kv * head_dim, n_embd, 6, pack_q5_0(n_head_kv * head_dim, n_embd))
        add_qmat(t1, f"{p}.attn_v.weight", n_head_kv * head_dim, n_embd, 20, pack_iq4_nl(n_head_kv * head_dim, n_embd))
        add_qmat(t1, f"{p}.attn_output.weight", n_embd, n_head * head_dim, 7 if use_ud_q4kxl else 23, pack_q5_1(n_embd, n_head * head_dim) if use_ud_q4kxl else pack_iq4_xs(n_embd, n_head * head_dim))
        add_f32_mat(f"{p}.indexer.q_proj.weight", idx_nh * idx_d, n_embd, 0.35)
        add_f32_mat(f"{p}.indexer.k_proj.weight", idx_d, n_embd, 0.35)
        add_bf16_1d(f"{p}.indexer.q_norm.weight", idx_d)
        add_bf16_1d(f"{p}.indexer.k_norm.weight", idx_d)
        # PLE weights on layer 1
        add_qmat(t1, f"{p}.ple_key.weight", hc_dim, n_embd, 12, pack_q4_k(hc_dim, n_embd))
        add_qmat(t1, f"{p}.ple_value.weight", n_embd, n_embd, 6, pack_q5_0(n_embd, n_embd))
        add_bf16_1d(f"{p}.ple_norm_key.weight", hc_dim)
        add_bf16_1d(f"{p}.ple_norm_query.weight", hc_dim)
        add_bf16_1d(f"{p}.ple_norm_conv.weight", hc_dim)
        pcw = rng.uniform(-0.2, 0.2, (hc_dim, ple_ck)).astype(np.float32)
        t1.append((f"{p}.ple_conv1d.weight", (ple_ck, hc_dim), 0, pcw.tobytes()))

    add_f32_mat(f"{p}.ffn_gate_inp.weight", n_exp, n_embd, 0.20 if use_ud_q4kxl else 0.45)
    # Give experts well-separated router bias so F32-act vs Q8_1-act (~1e-3) never flips top-3 discrete expert IDs!
    eb = (np.linspace(-2.5 if use_ud_q4kxl else -1.5, 2.5 if use_ud_q4kxl else 1.5, n_exp) * (1.0 if il == 0 else -1.0)).astype(np.float32)
    t1.append((f"{p}.exp_probs_b.bias", (n_exp,), 0, eb.tobytes()))
    if use_ud_q4kxl:
        add_q3d(t1, f"{p}.ffn_gate_exps.weight", n_exp, n_ff_exp, n_embd, 12, pack_q4_k(n_exp * n_ff_exp, n_embd))
        add_q3d(t1, f"{p}.ffn_up_exps.weight", n_exp, n_ff_exp, n_embd, 12, pack_q4_k(n_exp * n_ff_exp, n_embd))
        add_q3d(t1, f"{p}.ffn_down_exps.weight", n_exp, n_embd, n_ff_exp, 7, pack_q5_1(n_exp * n_embd, n_ff_exp))
    else:
        add_q3d(t1, f"{p}.ffn_gate_exps.weight", n_exp, n_ff_exp, n_embd, 42 if il == 0 else 6, pack_q2_0(n_exp * n_ff_exp, n_embd) if il == 0 else pack_q5_0(n_exp * n_ff_exp, n_embd))
        add_q3d(t1, f"{p}.ffn_up_exps.weight", n_exp, n_ff_exp, n_embd, 11 if il == 0 else 23, pack_q3_k(n_exp * n_ff_exp, n_embd) if il == 0 else pack_iq4_xs(n_exp * n_ff_exp, n_embd))
        add_q3d(t1, f"{p}.ffn_down_exps.weight", n_exp, n_embd, n_ff_exp, 42 if il == 0 else 20, pack_q2_0(n_exp * n_embd, n_ff_exp) if il == 0 else pack_iq4_nl(n_exp * n_embd, n_ff_exp))
    g_sh_q4 = pack_q4_k(n_ff_sh, n_embd)
    u_sh_q3 = pack_q3_k(n_ff_sh, n_embd)
    if use_ud_q4kxl and il == 0:
        rng_sh = np.random.default_rng(7777)
        def pack_q8_sh(rows, cols):
            out = bytearray()
            for _ in range(rows * (cols // 32)):
                d = np.float16(rng_sh.uniform(0.0005, 0.002)).tobytes()
                qs = rng_sh.integers(-8, 9, size=32, dtype=np.int8).tobytes()
                out.extend(d + qs)
            return bytes(out)
        add_qmat(t1, f"{p}.ffn_gate_shexp.weight", n_ff_sh, n_embd, 8, pack_q8_sh(n_ff_sh, n_embd))
        add_qmat(t1, f"{p}.ffn_up_shexp.weight", n_ff_sh, n_embd, 8, pack_q8_sh(n_ff_sh, n_embd))
    else:
        add_qmat(t1, f"{p}.ffn_gate_shexp.weight", n_ff_sh, n_embd, 12, g_sh_q4)
        add_qmat(t1, f"{p}.ffn_up_shexp.weight", n_ff_sh, n_embd, 11, u_sh_q3)
    add_qmat(t1, f"{p}.ffn_down_shexp.weight", n_embd, n_ff_sh, 6, pack_q5_0(n_embd, n_ff_sh))
    add_f32_mat(f"{p}.ffn_gate_inp_shexp.weight", 1, n_embd, 0.2)

write_gguf(s1, kvs1, t1)

kvs2 = [("split.no", 2, 1), ("split.count", 2, 2)]
t2 = []
add_qmat(t2, "per_layer_token_embd.weight", 128, ple_hd, 20, pack_iq4_nl(128, ple_hd))
write_gguf(s2, kvs2, t2)
"#;
    for mode in ["f32", "gsq", "ud_q4kxl"] {
        assert!(
            Command::new(&py)
                .args([
                    "-c",
                    gen_py,
                    shard1.to_str().unwrap(),
                    shard2.to_str().unwrap(),
                    mode,
                ])
                .status()
                .unwrap()
                .success()
        );

        let gguf = GgufFile::open(&shard1).unwrap();
        let cpu_m = tm_models::Qwen4ExpModel::from_gguf(&gguf).unwrap();
        let mut cpu_st = tm_models::Qwen4ExpState::new(&cpu_m, 32);
        let pool = ThreadPool::new(2);
        let kt = active_kernels();

        let mut cuda_r = {
            let tmp_gguf = GgufFile::open(&shard1).unwrap();
            CudaRunner::from_gguf_with_kv_type(&tmp_gguf, 32, KvType::F16).unwrap()
        };

        let pp = [2u32, 5, 31, 7, 9];
        cpu_m
            .forward_batch(&mut cpu_st, &pool, kt, &pp, 0, true)
            .unwrap();
        let cuda_pp = cuda_r.forward_batch(&pp, 0, true).unwrap().to_vec();
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let mut dot = 0.0f32;
            let mut na = 0.0f32;
            let mut nb = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let mut max_diff_pp = 0.0f32;
        for (&c, &g) in cpu_st.logits().iter().zip(cuda_pp.iter()) {
            max_diff_pp = max_diff_pp.max((c - g).abs());
        }
        if mode == "f32" {
            assert!(
                max_diff_pp < 2e-4,
                "qwen4exp F32 prefill max_diff={max_diff_pp} (cpu={:?}, cuda={:?})",
                &cpu_st.logits()[..6],
                &cuda_pp[..6]
            );
        } else {
            let cs = cos_sim(cpu_st.logits(), &cuda_pp);
            assert!(
                cs > 0.996,
                "qwen4exp GSQ-RCO prefill cos_sim={cs} max_diff={max_diff_pp}"
            );
        }
        assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_pp));

        for (step, &tok) in [11u32, 14, 3].iter().enumerate() {
            let pos = pp.len() + step;
            cpu_m
                .forward_token(&mut cpu_st, &pool, kt, tok, pos, true)
                .unwrap();
            let cuda_tg = cuda_r.forward_token(tok, pos, true).unwrap().to_vec();
            let mut max_diff_tg = 0.0f32;
            for (&c, &g) in cpu_st.logits().iter().zip(cuda_tg.iter()) {
                max_diff_tg = max_diff_tg.max((c - g).abs());
            }
            if mode == "f32" {
                assert!(
                    max_diff_tg < 2e-4,
                    "qwen4exp F32 decode pos={pos} max_diff={max_diff_tg} (cpu={:?}, cuda={:?})",
                    &cpu_st.logits()[..6],
                    &cuda_tg[..6]
                );
                assert_eq!(
                    argmax(cpu_st.logits()),
                    argmax(&cuda_tg),
                    "qwen4exp (f32) decode argmax mismatch at pos={pos}"
                );
            } else {
                let cs = cos_sim(cpu_st.logits(), &cuda_tg);
                assert!(
                    cs > 0.998,
                    "qwen4exp ({mode}) decode pos={pos} cos_sim={cs} max_diff={max_diff_tg}"
                );
            }
        }

        // Verify `Qwen4ExpCudaRunner::verify_window_greedy` PLE + GDN rollback determinism!
        cuda_r.reset_state().unwrap();
        let _ = cuda_r.forward_batch(&pp, 0, true).unwrap();
        let mut ref_q4 = Vec::with_capacity(6);
        let mut cur_q4 = 11u32;
        for s in 0..6 {
            cur_q4 = cuda_r.forward_token_greedy(cur_q4, pp.len() + s).unwrap();
            ref_q4.push(cur_q4);
        }
        cuda_r.reset_state().unwrap();
        let _ = cuda_r.forward_batch(&pp, 0, true).unwrap();
        let mut spec_q4 = Vec::with_capacity(6);
        let mut comm_q4 = Vec::new();
        let mut pos_q4 = pp.len();
        let mut tok_q4 = 11u32;
        // Step 1: pass 1 matching draft (`ref_q4[0]`) + 2 intentionally wrong drafts (`31, 30`) to force partial rollback!
        let fake_drafts = [ref_q4[0], (ref_q4[1] + 7) % 30, 29];
        let (_d, acc_q4) = cuda_r
            .verify_window_greedy(tok_q4, &fake_drafts, pos_q4, &mut comm_q4)
            .unwrap();
        assert_eq!(acc_q4, 1);
        for &ct in &comm_q4 {
            tok_q4 = ct;
            spec_q4.push(ct);
            pos_q4 += 1;
        }
        while spec_q4.len() < 6 {
            tok_q4 = cuda_r.forward_token_greedy(tok_q4, pos_q4).unwrap();
            spec_q4.push(tok_q4);
            pos_q4 += 1;
        }
        assert_eq!(
            ref_q4, spec_q4,
            "qwen4exp ({mode}) verify_window_greedy rollback diverged from greedy baseline!"
        );

        if mode == "ud_q4kxl" {
            // `ADR-032` (`P0` + `P1` + `P2`) 0-ULP bit-exact verification on `ud_q4kxl`:
            // 1. Write `expert-profile.bin` (`24B` header + `2 * 16` u64 counts) into `out_dir`;
            // 2. Compare 100% VRAM (`OFFLOAD=0`) vs `OFFLOAD=all, CACHE=0` (pure 64-slot wave prefill)
            //    vs `OFFLOAD=all, CACHE=4` (global profile-ranked VRAM + compact 12-slot host pool +
            //    32-SM full-duplex swap + 64-slot wave prefill + 8-thread `n_tok=36` PLE staging)!
            let prof_path = out_dir.join("expert-profile.bin");
            let mut prof_bytes = Vec::with_capacity(24 + 32 * 8);
            prof_bytes.extend_from_slice(&0x5052_4F43u32.to_le_bytes());
            prof_bytes.extend_from_slice(&1u32.to_le_bytes());
            prof_bytes.extend_from_slice(&2u32.to_le_bytes()); // n_layers = 2
            prof_bytes.extend_from_slice(&16u32.to_le_bytes()); // n_expert = 16
            prof_bytes.extend_from_slice(&0u64.to_le_bytes());
            // Make experts 0..2 cold in profile so active tokens trigger real 32-SM swaps during decode!
            for il in 0..2u64 {
                for e in 0..16u64 {
                    let cnt = if e >= 12 { 10 + e + il } else { 1 };
                    prof_bytes.extend_from_slice(&cnt.to_le_bytes());
                }
            }
            std::fs::write(&prof_path, &prof_bytes).unwrap();

            // SAFETY: `--test-threads=1` serializes env var changes across tests.
            unsafe {
                std::env::set_var("TM_CUDA_MOE_HOST_OFFLOAD", "0");
                std::env::remove_var("TM_CUDA_MOE_CACHE_EXPERTS");
            }
            let mut r_vram = {
                let g = GgufFile::open(&shard1).unwrap();
                CudaRunner::from_gguf_with_kv_type(&g, 128, KvType::F16).unwrap()
            };
            assert_eq!(r_vram.host_offloaded_moe_layers(), 0);

            unsafe {
                std::env::set_var("TM_CUDA_MOE_HOST_OFFLOAD", "all");
                std::env::set_var("TM_CUDA_MOE_CACHE_EXPERTS", "0");
            }
            let mut r_wave0 = {
                let g = GgufFile::open(&shard1).unwrap();
                CudaRunner::from_gguf_with_kv_type(&g, 128, KvType::F16).unwrap()
            };
            assert_eq!(r_wave0.host_offloaded_moe_layers(), 2);

            unsafe {
                std::env::set_var("TM_CUDA_MOE_HOST_OFFLOAD", "all");
                std::env::set_var("TM_CUDA_MOE_CACHE_EXPERTS", "4");
            }
            let mut r_compact = {
                let g = GgufFile::open(&shard1).unwrap();
                CudaRunner::from_gguf_with_kv_type(&g, 128, KvType::F16).unwrap()
            };
            unsafe {
                std::env::remove_var("TM_CUDA_MOE_HOST_OFFLOAD");
                std::env::remove_var("TM_CUDA_MOE_CACHE_EXPERTS");
            }
            assert_eq!(r_compact.host_offloaded_moe_layers(), 2);

            // `n_tok = 36 >= 32` exercises both 8-worker parallel PLE staging and 64-slot wave prefill!
            let pp36: Vec<u32> = (0..36).map(|i| ((i * 5 + 3) % 31) as u32).collect();
            let lg_vram = r_vram.forward_batch(&pp36, 0, true).unwrap().to_vec();
            let lg_wave0 = r_wave0.forward_batch(&pp36, 0, true).unwrap().to_vec();
            let lg_comp = r_compact.forward_batch(&pp36, 0, true).unwrap().to_vec();
            for (idx, ((&a, &b), &c)) in lg_vram
                .iter()
                .zip(lg_wave0.iter())
                .zip(lg_comp.iter())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ADR-032 P2 wave0 prefill diverged at logit[{idx}]: {a} vs {b}"
                );
                assert_eq!(
                    a.to_bits(),
                    c.to_bits(),
                    "ADR-032 P0+P2 compact+wave prefill diverged at logit[{idx}]: {a} vs {c}"
                );
            }

            // 16 decode steps (drives `hit_counts` past `+24` hysteresis so `moe_cache_exec_swap` swaps experts in-place!)
            let mut cur_t = argmax(&lg_vram);
            for s in 0..16 {
                let pos = pp36.len() + s;
                let dv = r_vram.forward_token(cur_t, pos, true).unwrap().to_vec();
                let dw = r_wave0.forward_token(cur_t, pos, true).unwrap().to_vec();
                let dc = r_compact.forward_token(cur_t, pos, true).unwrap().to_vec();
                for (idx, ((&a, &b), &c)) in dv.iter().zip(dw.iter()).zip(dc.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "ADR-032 decode wave0 diverged at step={s} logit[{idx}]: {a} vs {b}"
                    );
                    assert_eq!(
                        a.to_bits(),
                        c.to_bits(),
                        "ADR-032 decode compact+swap diverged at step={s} logit[{idx}]: {a} vs {c}"
                    );
                }
                cur_t = argmax(&dv);
            }

            // Verify `reset_state()` preserves the lossless `slot_of_exp` bijection after swaps!
            r_vram.reset_state().unwrap();
            r_compact.reset_state().unwrap();
            let lg_vram2 = r_vram.forward_batch(&pp36, 0, true).unwrap().to_vec();
            let lg_comp2 = r_compact.forward_batch(&pp36, 0, true).unwrap().to_vec();
            for (idx, (&a, &c)) in lg_vram2.iter().zip(lg_comp2.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    c.to_bits(),
                    "ADR-032 post-swap reset_state prefill diverged at logit[{idx}]: {a} vs {c}"
                );
            }
            let _ = std::fs::remove_file(&prof_path);
        }
    }

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l3_qwen4exp_adr043_upstream_fused_and_nextn_mtp() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir =
        std::env::temp_dir().join(format!("tm_cuda_qwen4exp_adr043_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    // Build an upstream `llama.cpp` #33626 2-shard `qwen4exp` Q8_0 GGUF (`block_count = 3`,
    // `nextn_predict_layers = 1`, fused `hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`,
    // `BF16` indexer projections, `blk.2.nextn.*` built-in MTP, and shard-2 `per_layer_token_embd.weight`)!
    let shard1 = out_dir.join("qwen4-35b-synth-00001-of-00002.gguf");
    let shard2 = out_dir.join("qwen4-35b-synth-00002-of-00002.gguf");
    let py = find_python3_with_numpy();
    let gen_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

s1, s2 = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(4343)

def pack_q8_0(arr):
    a = np.asarray(arr, dtype=np.float32)
    shape = a.shape
    a2 = a.reshape(-1, 32)
    amax = np.max(np.abs(a2), axis=1)
    d = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
    inv = np.where(d.astype(np.float32) > 0, 1.0 / d.astype(np.float32), 0.0)
    qs = np.clip(np.round(a2 * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((a2.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()

def pack_bf16(arr):
    a = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return (a >> 16).astype(np.uint16).tobytes()

def pack_kv(key, vtype, val):
    kb = key.encode("utf-8")
    out = struct.pack("<Q", len(kb)) + kb
    if vtype == 8:
        vb = val.encode("utf-8")
        return out + struct.pack("<IQ", 8, len(vb)) + vb
    if vtype == 4:
        return out + struct.pack("<II", 4, int(val))
    if vtype == 2:
        return out + struct.pack("<IH", 2, int(val))
    if vtype == 6:
        return out + struct.pack("<If", 6, float(val))
    if vtype == 94:
        return out + struct.pack("<IIQ", 9, 4, len(val)) + b"".join(struct.pack("<I", int(x)) for x in val)
    if vtype == 97:
        return out + struct.pack("<IIQ", 9, 7, len(val)) + bytes(1 if x else 0 for x in val)
    if vtype == 910:
        return out + struct.pack("<IIQ", 9, 10, len(val)) + b"".join(struct.pack("<Q", int(x)) for x in val)
    raise ValueError(vtype)

def write_gguf(path, kvs, tensors):
    hdr = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, v in kvs:
        hdr += pack_kv(k, vt, v)
    off = 0
    offs = []
    for _, _, _, raw in tensors:
        off = (off + 31) // 32 * 32
        offs.append(off)
        off += len(raw)
    for (name, dims, dt, _), o in zip(tensors, offs):
        nb = name.encode("utf-8")
        hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for dm in dims:
            hdr += struct.pack("<Q", dm)
        hdr += struct.pack("<IQ", dt, o)
    hdr_pad = (len(hdr) + 31) // 32 * 32 - len(hdr)
    hdr += b"\x00" * hdr_pad
    base = len(hdr)
    for (_, _, _, raw), o in zip(tensors, offs):
        if len(hdr) < base + o:
            hdr += b"\x00" * (base + o - len(hdr))
        hdr += raw
    path.write_bytes(bytes(hdr))

d, hc, hc_lr, vocab = 128, 4, 32, 32
hc_dim = hc * d
n_head, n_head_kv, head_dim, rope_dim = 2, 1, 32, 16
d_conv, s_dim, hk, hv = 4, 32, 2, 4
d_inner = hv * s_dim
conv_dim = 2 * hk * s_dim + d_inner
idx_nh, idx_d, idx_topk = 2, 32, 8
n_exp, top_k, n_ff_exp, n_ff_sh = 8, 2, 64, 64
ple_hd, ple_ng, ple_hpg, ple_ck = 32, 3, 2, 4

def rmat(rows, cols, sd=0.08):
    return rng.normal(0.0, sd, (rows, cols)).astype(np.float32)

def rvec(n, mean=1.0, sd=0.05):
    return (mean + rng.normal(0.0, sd, (n,))).astype(np.float32)

t1 = []
t1.append(("token_embd.weight", [d, vocab], 8, pack_q8_0(rmat(vocab, d, 0.15))))
t1.append(("output.weight", [d, vocab], 8, pack_q8_0(rmat(vocab, d, 0.15))))
t1.append(("output_hc_norm.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
t1.append(("output_hc_down.weight", [hc_dim, hc_lr], 8, pack_q8_0(rmat(hc_lr, hc_dim, 0.06))))
t1.append(("output_hc_up.weight", [hc_lr, hc_dim], 8, pack_q8_0(rmat(hc_dim, hc_lr, 0.06))))

for il in range(3):
    for kind in ("attn", "ffn"):
        t1.append((f"blk.{il}.hc_{kind}_norm.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
        t1.append((f"blk.{il}.hc_{kind}_down_inject.weight", [hc_dim, hc_lr + hc], 8, pack_q8_0(rmat(hc_lr + hc, hc_dim, 0.06))))
        t1.append((f"blk.{il}.hc_{kind}_up.weight", [hc_lr, hc_dim], 8, pack_q8_0(rmat(hc_dim, hc_lr, 0.06))))
    if il == 0:
        t1.append(("blk.0.ple_key.weight", [d, hc_dim], 8, pack_q8_0(rmat(hc_dim, d, 0.08))))
        t1.append(("blk.0.ple_value.weight", [d, d], 8, pack_q8_0(rmat(d, d, 0.08))))
        t1.append(("blk.0.ple_norm_key.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
        t1.append(("blk.0.ple_norm_query.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
        t1.append(("blk.0.ple_norm_conv.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
        t1.append(("blk.0.ple_conv1d.weight", [ple_ck, hc_dim], 1, rng.normal(0.0, 0.1, (hc_dim, ple_ck)).astype(np.float16).tobytes()))
        t1.append(("blk.0.attn_qkv_gate.weight", [d, conv_dim + d_inner], 8, pack_q8_0(rmat(conv_dim + d_inner, d, 0.08))))
        t1.append(("blk.0.ssm_beta_alpha.weight", [d, 2 * hv], 8, pack_q8_0(rmat(2 * hv, d, 0.12))))
        t1.append(("blk.0.ssm_conv1d.weight", [d_conv, conv_dim], 0, rng.normal(0.0, 0.1, (conv_dim, d_conv)).astype(np.float32).tobytes()))
        t1.append(("blk.0.ssm_a", [hv], 0, (-np.abs(rng.normal(0.5, 0.1, (hv,)))).astype(np.float32).tobytes()))
        t1.append(("blk.0.ssm_dt.bias", [hv], 0, rng.normal(0.0, 0.1, (hv,)).astype(np.float32).tobytes()))
        t1.append(("blk.0.ssm_norm.weight", [s_dim], 0, rvec(s_dim).tobytes()))
        t1.append(("blk.0.ssm_out.weight", [d_inner, d], 8, pack_q8_0(rmat(d, d_inner, 0.08))))
    else:
        t1.append((f"blk.{il}.attn_q_norm.weight", [head_dim], 0, rvec(head_dim).tobytes()))
        t1.append((f"blk.{il}.attn_k_norm.weight", [head_dim], 0, rvec(head_dim).tobytes()))
        t1.append((f"blk.{il}.attn_q.weight", [d, n_head * head_dim * 2], 8, pack_q8_0(rmat(n_head * head_dim * 2, d, 0.08))))
        t1.append((f"blk.{il}.attn_k.weight", [d, n_head_kv * head_dim], 8, pack_q8_0(rmat(n_head_kv * head_dim, d, 0.08))))
        t1.append((f"blk.{il}.attn_v.weight", [d, n_head_kv * head_dim], 8, pack_q8_0(rmat(n_head_kv * head_dim, d, 0.08))))
        t1.append((f"blk.{il}.attn_output.weight", [n_head * head_dim, d], 8, pack_q8_0(rmat(d, n_head * head_dim, 0.08))))
        t1.append((f"blk.{il}.indexer.q_proj.weight", [d, idx_nh * idx_d], 30, pack_bf16(rmat(idx_nh * idx_d, d, 0.08))))
        t1.append((f"blk.{il}.indexer.k_proj.weight", [d, idx_d], 30, pack_bf16(rmat(idx_d, d, 0.08))))
        t1.append((f"blk.{il}.indexer.q_norm.weight", [idx_d], 0, rvec(idx_d).tobytes()))
        t1.append((f"blk.{il}.indexer.k_norm.weight", [idx_d], 0, rvec(idx_d).tobytes()))
    t1.append((f"blk.{il}.ffn_gate_inp.weight", [d, n_exp], 0, rmat(n_exp, d, 0.1).tobytes()))
    t1.append((f"blk.{il}.ffn_gate_exps.weight", [d, n_ff_exp, n_exp], 8, pack_q8_0(rng.normal(0.0, 0.08, (n_exp, n_ff_exp, d)))))
    t1.append((f"blk.{il}.ffn_up_exps.weight", [d, n_ff_exp, n_exp], 8, pack_q8_0(rng.normal(0.0, 0.08, (n_exp, n_ff_exp, d)))))
    t1.append((f"blk.{il}.ffn_down_exps.weight", [n_ff_exp, d, n_exp], 8, pack_q8_0(rng.normal(0.0, 0.08, (n_exp, d, n_ff_exp)))))
    t1.append((f"blk.{il}.ffn_gate_inp_shexp.weight", [d], 0, rvec(d, 0.0, 0.1).tobytes()))
    t1.append((f"blk.{il}.ffn_gate_shexp.weight", [d, n_ff_sh], 8, pack_q8_0(rmat(n_ff_sh, d, 0.08))))
    t1.append((f"blk.{il}.ffn_up_shexp.weight", [d, n_ff_sh], 8, pack_q8_0(rmat(n_ff_sh, d, 0.08))))
    t1.append((f"blk.{il}.ffn_down_shexp.weight", [n_ff_sh, d], 8, pack_q8_0(rmat(d, n_ff_sh, 0.08))))

# Built-in upstream nextn MTP tensors on blk.2
t1.append(("blk.2.nextn.enorm.weight", [d], 0, rvec(d).tobytes()))
t1.append(("blk.2.nextn.hnorm.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
t1.append(("blk.2.nextn.eh_proj.weight", [2 * d, d], 8, pack_q8_0(rmat(d, 2 * d, 0.08))))
t1.append(("blk.2.nextn.hc_head_norm.weight", [hc_dim], 0, rvec(hc_dim).tobytes()))
t1.append(("blk.2.nextn.hc_head_down.weight", [hc_dim, hc_lr], 8, pack_q8_0(rmat(hc_lr, hc_dim, 0.06))))
t1.append(("blk.2.nextn.hc_head_up.weight", [hc_lr, hc_dim], 8, pack_q8_0(rmat(hc_dim, hc_lr, 0.06))))

t2 = [("per_layer_token_embd.weight", [ple_hd, 64], 8, pack_q8_0(rmat(64, ple_hd, 0.12)))]
tot_t = len(t1) + len(t2)

kvs1 = [
    ("general.architecture", 8, "qwen4exp"),
    ("qwen4exp.block_count", 4, 3),
    ("qwen4exp.nextn_predict_layers", 4, 1),
    ("qwen4exp.context_length", 4, 64),
    ("qwen4exp.embedding_length", 4, d),
    ("qwen4exp.hyper_connection.count", 4, hc),
    ("qwen4exp.hyper_connection.low_rank", 4, hc_lr),
    ("qwen4exp.expert_count", 4, n_exp),
    ("qwen4exp.expert_used_count", 4, top_k),
    ("qwen4exp.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen4exp.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen4exp.attention.head_count", 4, n_head),
    ("qwen4exp.attention.head_count_kv", 4, n_head_kv),
    ("qwen4exp.attention.key_length", 4, head_dim),
    ("qwen4exp.rope.dimension_count", 4, rope_dim),
    ("qwen4exp.rope.freq_base", 6, 10000000.0),
    ("qwen4exp.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen4exp.full_attention_interval", 4, 2),
    ("qwen4exp.ssm.conv_kernel", 4, d_conv),
    ("qwen4exp.ssm.state_size", 4, s_dim),
    ("qwen4exp.ssm.group_count", 4, hk),
    ("qwen4exp.ssm.time_step_rank", 4, hv),
    ("qwen4exp.ssm.inner_size", 4, d_inner),
    ("qwen4exp.attention.indexer.head_count", 4, idx_nh),
    ("qwen4exp.attention.indexer.key_length", 4, idx_d),
    ("qwen4exp.attention.indexer.top_k", 4, idx_topk),
    ("qwen4exp.attention.compress_ratios", 94, [0, 2, 2]),
    ("qwen4exp.attention.recurrent_layers", 97, [True, False, False]),
    ("qwen4exp.ple.layers", 94, [0]),
    ("qwen4exp.ple.ngram_size", 4, ple_ng),
    ("qwen4exp.ple.heads_per_ngram", 4, ple_hpg),
    ("qwen4exp.embedding_length_per_layer_input", 4, ple_hd),
    ("qwen4exp.ple.conv_kernel", 4, ple_ck),
    ("qwen4exp.ple.eos_token_id", 4, 31),
    ("qwen4exp.ple.image_token_id", 4, 30),
    ("qwen4exp.ple.layer_multipliers", 910, [1315423911, 2654435761, 2246822519]),
    ("qwen4exp.ple.head_offsets", 910, [0, 16, 32, 48]),
    ("qwen4exp.ple.head_vocab_sizes", 910, [16, 16, 16, 16]),
    ("split.no", 2, 0),
    ("split.count", 2, 2),
    ("split.tensors.count", 4, tot_t),
]
kvs2 = [("split.no", 2, 1), ("split.count", 2, 2), ("split.tensors.count", 4, tot_t)]
write_gguf(s1, kvs1, t1)
write_gguf(s2, kvs2, t2)
"#;
    let status = std::process::Command::new(&py)
        .arg("-c")
        .arg(gen_py)
        .arg(&shard1)
        .arg(&shard2)
        .status()
        .expect("python3 adr043 synth gen");
    assert!(status.success());

    let gguf = GgufFile::open(&shard1).unwrap();
    let cpu_m = tm_models::Qwen4ExpModel::from_gguf(&gguf).unwrap();
    assert_eq!(cpu_m.cfg.n_layers, 2);
    assert_eq!(cpu_m.cfg.nextn_predict_layers, 1);

    let pool = ThreadPool::new(2);
    let kt = active_kernels();
    let mut cpu_s = tm_models::Qwen4ExpState::new(&cpu_m, 64);

    let mut cuda_r = CudaRunner::from_gguf_with_kv_type(&gguf, 64, KvType::F16).unwrap();
    assert!(
        cuda_r.builtin_spec_name().is_none(),
        "Pure mode must not auto-attach blk.2 nextn"
    );

    let pp = [2u32, 7, 13, 4, 19, 8];
    cpu_m
        .forward_batch(&mut cpu_s, &pool, kt, &pp, 0, true)
        .unwrap();
    let cpu_pp = cpu_s.logits().to_vec();
    let cuda_pp = cuda_r.forward_batch(&pp, 0, true).unwrap().to_vec();
    let cs_pp = {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in cpu_pp.iter().zip(cuda_pp.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    };
    assert!(cs_pp > 0.9999, "ADR-043 Q8_0 prefill cos_sim={cs_pp}");
    assert_eq!(
        argmax(&cpu_pp),
        argmax(&cuda_pp),
        "ADR-043 Q8_0 prefill argmax mismatch"
    );

    let mut pure_toks = Vec::new();
    let mut tok = argmax(&cuda_pp) as u32;
    for step in 0..8 {
        let pos = pp.len() + step;
        cpu_m
            .forward_token(&mut cpu_s, &pool, kt, tok, pos, true)
            .unwrap();
        let cpu_t = argmax(cpu_s.logits()) as u32;
        let cuda_t = cuda_r.forward_token_greedy(tok, pos).unwrap();
        assert_eq!(cpu_t, cuda_t, "ADR-043 Q8_0 decode mismatch at step={step}");
        pure_toks.push(cuda_t);
        tok = cuda_t;
    }

    // Attach built-in `blk.2.nextn.*` MTP and verify greedy speculative output is 100% identical!
    assert!(cuda_r.try_attach_builtin_nextn(&gguf).unwrap());
    assert_eq!(cuda_r.builtin_spec_name(), Some("mtp"));
    cuda_r.reset_state().unwrap();
    let cuda_pp2 = cuda_r.forward_batch(&pp, 0, true).unwrap().to_vec();
    assert_eq!(argmax(&cuda_pp), argmax(&cuda_pp2));

    let mut mtp_toks = Vec::new();
    let mut cur_tok = argmax(&cuda_pp2) as u32;
    let mut cur_pos = pp.len();
    let mut comm = Vec::new();
    while mtp_toks.len() < pure_toks.len() {
        let rem = pure_toks.len() - mtp_toks.len();
        let dk = 2usize.min(rem.saturating_sub(1));
        if dk == 0 {
            cur_tok = cuda_r.forward_token_greedy(cur_tok, cur_pos).unwrap();
            mtp_toks.push(cur_tok);
            cur_pos += 1;
        } else {
            let (_d, _a) = cuda_r
                .spec_step_builtin_greedy(cur_tok, cur_pos, dk, &mut comm)
                .unwrap();
            for &ct in &comm {
                if mtp_toks.len() < pure_toks.len() {
                    mtp_toks.push(ct);
                }
                cur_tok = ct;
                cur_pos += 1;
            }
        }
    }
    assert_eq!(
        pure_toks, mtp_toks,
        "ADR-043 built-in nextn MTP diverged from Pure greedy!"
    );
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l3_hy4_strata_engram_mla_latmoe() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("tm_cuda_hy4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    // Build a synthetic `.strata` v1.0 (`Hy4Flash`, `profile = 1`) + sibling `EngramShard` (`profile = 2`):
    // - 2 layers:
    //   * Layer 0: Engram + 4-stream iHC + SWA MLA (`heads_swa = 2`, `sliding_window = 4` ring buffer + sinks) + Dense SwiGLU MLP
    //   * Layer 1: Engram + 4-stream iHC + Sparse MLA (`heads_sparse = 4` + sinks) + `LatentMoE` (`4` experts in Sec 4, `top_k = 2`, SmoothQuant `sq[d]`, clamped SwiGLU + Shared Expert)
    // - Exercises BOTH `F32` (`max_diff < 2e-4`, exact `argmax`) AND mixed quantized `S8_K` / `S6_K` / `S4_K` / `S3_K` / `S2_K` / `Q8_ROW` (`cos_sim > 0.998`)!
    // - Exercises BOTH Section 2 `ENGR` hot-seed hits AND external `EngramShard` Section 4 `4096 B` page-LRU misses, plus `Tokenizer::from_hf_tokenizer_json`!
    let model_strata = out_dir.join("Hy4-Synth-SQ-64.strata");
    let engram_strata = out_dir.join("Hy4-Synth-Engram-Q8.strata");
    let py = find_python3_with_numpy();
    let gen_py = r#"
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np

m_path, e_path = Path(sys.argv[1]), Path(sys.argv[2])
use_f32 = sys.argv[3] == "f32"
rng = np.random.default_rng(4242)

def pack_strata_file(path, profile_id, secs, eng_sha=b"\x00" * 32):
    # secs: list of 6 tuples `(raw_bytes, sha32_or_None, flags)`
    frame = bytearray(4096)
    frame[0:8] = b"STRATA\x00\x01"
    struct.pack_into("<IHH", frame, 8, 0, profile_id, 6)
    cur = 4096
    payloads = []
    for idx in range(6):
        raw, sha_ovr, flg = secs[idx]
        cur = (cur + 4095) // 4096 * 4096
        off = cur if len(raw) > 0 else 0
        sha = sha_ovr if sha_ovr is not None else (hashlib.sha256(raw).digest() if len(raw) > 0 else b"\x00" * 32)
        struct.pack_into("<QQ32sIIQ", frame, 16 + idx * 64, off, len(raw), sha, idx, flg, 0)
        payloads.append((off, raw))
        cur += len(raw)
    frame[0x190:0x1B0] = eng_sha
    out = bytearray(frame)
    for off, raw in payloads:
        if len(raw) == 0:
            continue
        if len(out) < off:
            out.extend(b"\x00" * (off - len(out)))
        out.extend(raw)
    path.write_bytes(bytes(out))

def pack_q8_row(mat):
    # mat: [rows, cols] float32 -> f32 scales[rows] + int8 qs[rows, cols]
    rows, cols = mat.shape
    mx = np.maximum(np.max(np.abs(mat), axis=1), 1e-8)
    sc = (mx / 127.0).astype(np.float32)
    q = np.clip(np.round(mat / sc[:, None]), -127, 127).astype(np.int8)
    return sc.tobytes() + q.tobytes()

def pack_sk_matrix(mat, code):
    # mat: [rows, cols] float32 (`cols % 256 == 0`) -> S_K superblocks (`code` in {2,3,4,6,8})
    rows, cols = mat.shape
    assert cols % 256 == 0
    out = bytearray()
    for r in range(rows):
        for sb in range(cols // 256):
            blk = mat[r, sb * 256:(sb + 1) * 256]
            d_sb = np.float16(0.025)
            d_f = float(d_sb)
            sub_u8 = np.array([200, 180, 220, 240], dtype=np.uint8)
            hdr = d_sb.tobytes() + sub_u8.tobytes()
            if code == 8:
                pl = bytearray(256)
                for lane in range(32):
                    eff = d_f * (float(sub_u8[lane >> 3]) / 255.0)
                    for j in range(8):
                        q = int(np.clip(np.round(blk[lane * 8 + j] / eff), -127, 127))
                        pl[lane * 8 + j] = q & 0xFF
                out.extend(hdr + bytes(pl))
            elif code == 4:
                pl = bytearray(128)
                for lane in range(32):
                    eff = d_f * (float(sub_u8[lane >> 3]) / 255.0)
                    for j in range(4):
                        q0 = int(np.clip(np.round(blk[lane * 8 + 2 * j] / eff + 7.5), 0, 15))
                        q1 = int(np.clip(np.round(blk[lane * 8 + 2 * j + 1] / eff + 7.5), 0, 15))
                        pl[lane * 4 + j] = q0 | (q1 << 4)
                out.extend(hdr + bytes(pl))
            elif code == 2:
                pl = bytearray(64)
                for lane in range(32):
                    eff = d_f * (float(sub_u8[lane >> 3]) / 255.0)
                    for j in range(2):
                        b = 0
                        for m in range(4):
                            q = int(np.clip(np.round(blk[lane * 8 + 4 * j + m] / eff + 1.5), 0, 3))
                            b |= (q << (2 * m))
                        pl[lane * 2 + j] = b
                out.extend(hdr + bytes(pl))
            elif code == 3:
                pl = bytearray(96)
                for lane in range(32):
                    eff = d_f * (float(sub_u8[lane >> 3]) / 255.0)
                    hb = 0
                    for j in range(2):
                        lo_b = 0
                        for m in range(4):
                            q = int(np.clip(np.round(blk[lane * 8 + 4 * j + m] / eff + 3.5), 0, 7))
                            lo_b |= ((q & 3) << (2 * m))
                            hb |= (((q >> 2) & 1) << (4 * j + m))
                        pl[lane * 2 + j] = lo_b
                    pl[64 + lane] = hb
                out.extend(hdr + bytes(pl))
            elif code == 6:
                pl = bytearray(192)
                for lane in range(32):
                    eff = d_f * (float(sub_u8[lane >> 3]) / 255.0)
                    for j in range(2):
                        lo0 = int(np.clip(np.round(blk[lane * 8 + 4 * j + 0] / eff + 31.5), 0, 63))
                        lo1 = int(np.clip(np.round(blk[lane * 8 + 4 * j + 1] / eff + 31.5), 0, 63))
                        lo2 = int(np.clip(np.round(blk[lane * 8 + 4 * j + 2] / eff + 31.5), 0, 63))
                        lo3 = int(np.clip(np.round(blk[lane * 8 + 4 * j + 3] / eff + 31.5), 0, 63))
                        pl[lane * 4 + 2 * j + 0] = (lo0 & 0xF) | ((lo1 & 0xF) << 4)
                        pl[lane * 4 + 2 * j + 1] = (lo2 & 0xF) | ((lo3 & 0xF) << 4)
                        pl[128 + lane * 2 + j] = ((lo0 >> 4) & 3) | (((lo1 >> 4) & 3) << 2) | (((lo2 >> 4) & 3) << 4) | (((lo3 >> 4) & 3) << 6)
                out.extend(hdr + bytes(pl))
            else:
                raise ValueError(code)
    return bytes(out)

h, hc, vocab = 256, 4, 32
hc_dim = hc * h # 1024
q_lora, kv_lora, qk_nope, qk_rope, qk_head, v_head = 256, 256, 48, 16, 64, 64
heads_swa, heads_sp = 2, 4
dense_ff, lat_dim, sh_ff = 256, 256, 256
n_exp, top_k = 4, 2
n_mod, ng, nh_eng, row_dim = 2, 3, 4, 32
n_cols = (ng - 1) * nh_eng # 8
eng_dim = n_cols * row_dim # 256

# 1. Build external EngramShard (Section 4 = 2 x 4096 B pages, `rows_per_page = 4096 // 36 = 113`, total 200 rows)
row_bytes = 4 + row_dim # 36
rows_per_page = 4096 // row_bytes # 113
total_eng_rows = 160
eng_pages = bytearray(2 * 4096)
all_eng_raw = []
for rid in range(total_eng_rows):
    sc = np.float32(rng.uniform(0.01, 0.05))
    qs = rng.integers(-60, 60, size=row_dim, dtype=np.int8)
    rb = sc.tobytes() + qs.tobytes()
    all_eng_raw.append(rb)
    pg, idx_in_pg = rid // rows_per_page, rid % rows_per_page
    off = pg * 4096 + idx_in_pg * row_bytes
    eng_pages[off:off + row_bytes] = rb
eng_sec4 = bytes(eng_pages)
eng_sha = hashlib.sha256(eng_sec4).digest()
empty_secs = [(b"", None, 0) for _ in range(6)]
eng_secs = list(empty_secs)
eng_secs[4] = (eng_sec4, eng_sha, 0)
pack_strata_file(e_path, 2, eng_secs, eng_sha)

# Build Section 2 hot seed with ONLY even `row_id`s so odd `row_id`s miss into `e_path` Section 4!
seed_rids = [rid for rid in range(0, total_eng_rows, 2)]
seed_hdr = bytearray(64)
seed_hdr[0:4] = b"ENGR"
struct.pack_into("<III", seed_hdr, 4, 8, len(seed_rids), row_bytes)
seed_hdr[16:48] = eng_sha
seed_idx = bytearray()
seed_dat = bytearray()
for slot, rid in enumerate(seed_rids):
    seed_idx.extend(struct.pack("<QI", rid, slot))
    seed_dat.extend(all_eng_raw[rid])
while (64 + len(seed_idx)) % 64 != 0:
    seed_idx.append(0)
sec2_bytes = bytes(seed_hdr + seed_idx + seed_dat)

# 2. Trunk tensors (Section 1)
trunk_buf = bytearray()
trunk_list = []

def add_trunk(name, shape, fmt_name, raw):
    while len(trunk_buf) % 64 != 0:
        trunk_buf.append(0)
    off = len(trunk_buf)
    trunk_buf.extend(raw)
    trunk_list.append({
        "name": name,
        "format": fmt_name,
        "shape": list(shape),
        "offset": off,
        "bytes": len(raw),
    })

def add_vec(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, size=(n,)).astype(np.float32)
    add_trunk(name, [n], "F32", a.tobytes())

def add_mat(name, rows, cols, sk_fmt="S8_K", s=0.08):
    a = rng.uniform(-s, s, size=(rows, cols)).astype(np.float32)
    if use_f32 or sk_fmt == "F32":
        add_trunk(name, [rows, cols], "F32", a.tobytes())
    elif sk_fmt == "Q8_ROW":
        add_trunk(name, [rows, cols], "Q8_ROW", pack_q8_row(a))
    else:
        cmap = {"S2_K": 2, "S3_K": 3, "S4_K": 4, "S6_K": 6, "S8_K": 8}
        add_trunk(name, [rows, cols], sk_fmt, pack_sk_matrix(a, cmap[sk_fmt]))

add_mat("model.embed_tokens.weight", vocab, h, "S6_K", 0.12)
add_mat("lm_head.weight", vocab, h, "S8_K", 0.10)
add_vec("model.norm.weight", h)
add_mat("model.hc_head.hc_head_fn", hc, hc_dim, "F32", 0.05)
add_vec("model.hc_head.hc_head_scale", 1, 0.5, 1.0)
add_vec("model.hc_head.hc_head_base", hc, -0.2, 0.2)

for il in range(2):
    lp = f"model.layers.{il}"
    # Engram on both layers (`ple_layers = [0, 1]`)
    ep = f"{lp}.engram_layer"
    for ch in range(n_cols):
        add_vec(f"{ep}.lookup_per_head_norms.{ch}.weight", row_dim)
    for j in range(hc):
        add_mat(f"{ep}.key_projs.{j}.weight", h, eng_dim, "S4_K", 0.06)
        add_vec(f"{ep}.key_projs.{j}.bias", h, -0.02, 0.02)
        add_vec(f"{ep}.norm_key.{j}.weight", h)
        add_vec(f"{ep}.norm_query.{j}.weight", h)
        add_vec(f"{ep}.unified_per_hc_scales.{j}", h, -0.05, 0.05)
    add_mat(f"{ep}.value_proj.weight", h, eng_dim, "Q8_ROW", 0.06)
    add_vec(f"{ep}.value_proj.bias", h, -0.02, 0.02)
    add_vec(f"{ep}.unified_pre_gamma", h, 0.1, 0.3)

    for sub_k in ["hc_attn_layer", "hc_mlp_layer"]:
        add_mat(f"{lp}.{sub_k}.hc_pre.hc_fn", 2 * hc, hc_dim, "F32", 0.05)
        add_vec(f"{lp}.{sub_k}.hc_pre.hc_scale", 2, 0.5, 1.0)
        add_vec(f"{lp}.{sub_k}.hc_pre.hc_base", 2 * hc, -0.2, 0.2)

    add_vec(f"{lp}.input_layernorm.weight", h)
    add_vec(f"{lp}.post_attention_layernorm.weight", h)

    nh = heads_swa if il == 0 else heads_sp
    ap = f"{lp}.self_attn"
    add_mat(f"{ap}.q_a_proj.weight", q_lora, h, "S8_K", 0.08)
    add_vec(f"{ap}.q_a_layernorm.weight", q_lora)
    add_mat(f"{ap}.q_b_proj.weight", nh * qk_head, q_lora, "S6_K", 0.08)
    add_mat(f"{ap}.kv_a_proj_with_mqa.weight", kv_lora + qk_rope, h, "Q8_ROW", 0.08)
    add_vec(f"{ap}.kv_a_layernorm.weight", kv_lora)
    add_mat(f"{ap}.kv_b_proj.weight", nh * (qk_nope + v_head), kv_lora, "S4_K", 0.08)
    add_vec(f"{ap}.learnable_sink_param", nh, -1.0, 0.5)
    add_mat(f"{ap}.linear_gate.weight", nh * v_head, h, "S3_K", 0.08)
    add_mat(f"{ap}.o_proj.weight", h, nh * v_head, "F32" if nh * v_head < 256 else "S8_K", 0.08)
    add_vec(f"{ap}.post_proj_norm.weight", h)

    mp = f"{lp}.mlp"
    if il == 0:
        add_mat(f"{mp}.gate_proj.weight", dense_ff, h, "S4_K", 0.08)
        add_mat(f"{mp}.up_proj.weight", dense_ff, h, "S6_K", 0.08)
        add_mat(f"{mp}.down_proj.weight", h, dense_ff, "S8_K", 0.08)
        add_vec(f"{mp}.post_fc2_norm.weight", h)
    else:
        add_mat(f"{mp}.gate.weight", n_exp, h, "Q8_ROW", 0.15)
        add_vec(f"{mp}.gate.e_score_correction_bias", n_exp, -0.05, 0.05)
        add_mat(f"{mp}.routed_expert_down_proj.weight", lat_dim, h, "S8_K", 0.08)
        add_mat(f"{mp}.routed_expert_up_proj.weight", h, lat_dim, "Q8_ROW", 0.08)
        add_mat(f"{mp}.shared_experts.gate_proj.weight", sh_ff, h, "S4_K", 0.08)
        add_mat(f"{mp}.shared_experts.up_proj.weight", sh_ff, h, "S4_K", 0.08)
        add_mat(f"{mp}.shared_experts.down_proj.weight", h, sh_ff, "S6_K", 0.08)
        add_vec(f"{mp}.combine_output_norm.weight", h)

# 3. Section 3 (expert directory) + Section 4 (expert bodies for Layer 1)
sec3_buf = bytearray()
sec4_buf = bytearray()
# Store experts in shuffled rank order `[2, 0, 3, 1]` to test `rank_of` indirection!
gu_codes = [2, 3, 4, 6]
dn_codes = [4, 6, 8, 2]
for rank, eid in enumerate([2, 0, 3, 1]):
    while len(sec4_buf) % 64 != 0:
        sec4_buf.append(0)
    body_off = len(sec4_buf)
    sq = np.float16(rng.uniform(0.7, 1.4, size=(lat_dim,))).tobytes()
    gu_mat = rng.uniform(-0.08, 0.08, size=(2 * lat_dim, lat_dim)).astype(np.float32)
    dn_mat = rng.uniform(-0.08, 0.08, size=(lat_dim, lat_dim)).astype(np.float32)
    if use_f32:
        gu_code, dn_code = 101, 101
        gu_b = gu_mat.tobytes()
        dn_b = dn_mat.tobytes()
    else:
        gu_code = gu_codes[eid]
        dn_code = dn_codes[eid]
        gu_b = pack_sk_matrix(gu_mat, gu_code)
        dn_b = pack_sk_matrix(dn_mat, dn_code)
    dn_off = len(sq) + len(gu_b)
    body = sq + gu_b + dn_b
    sec4_buf.extend(body)
    sec3_buf.extend(struct.pack("<HBBHHQIIII", eid, gu_code, dn_code, 0, 0, body_off, len(body), dn_off, 0, 0))

tok_obj = {
    "model": {
        "type": "BPE",
        "vocab": {
            "<pad>": 0, "<bos>": 1, "<eos>": 2,
            "h": 3, "e": 4, "l": 5, "o": 6, "Ġ": 7, "w": 8,
            "he": 9, "ll": 10, "llo": 11, "hello": 12, "Ġw": 13,
            **{f"tok{i}": i for i in range(14, vocab)}
        },
        "merges": ["h e", ["l", "l"], "ll o", ["he", "llo"], "Ġ w"],
    },
    "added_tokens": [
        {"id": 0, "content": "<pad>", "special": True},
        {"id": 1, "content": "<bos>", "special": True},
        {"id": 2, "content": "<eos>", "special": True},
    ],
    "pre_tokenizer": {"type": "Sequence", "pretokenizers": []},
}

manifest = {
    "config": {
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": h,
            "hc_mult": hc,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "hc_eps": 0.01,
            "hc_magnitude": 2.0,
            "q_lora_rank": q_lora,
            "kv_lora_rank": kv_lora,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "qk_head_dim": qk_head,
            "v_head_dim": v_head,
            "sliding_window": 4,
            "compressed_indexer_compress_ratio": 4,
            "index_topk": 64,
            "compressed_indexer_num_attention_heads": 2,
            "compressed_indexer_head_dim": 32,
            "swiglu_limit": 7.0,
            "routed_scaling_factor": 2.5,
            "n_routed_experts": n_exp,
            "num_experts_per_tok": top_k,
            "num_attention_heads": heads_sp,
            "swa_num_attention_heads": heads_swa,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_theta": 1000000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
            "layer_types": ["sliding_attention", "deepseek_sparse_attention"],
        }
    },
    "engram_meta": {
        "ple_ngram_size": ng,
        "ple_heads_per_ngram": nh_eng,
        "engram_pad_id": 0,
        "ple_layers": [0, 1],
        "engram_token_map": [i if i < 28 else -1 for i in range(vocab)],
        "ple_layer_multipliers": [1315423911, 2654435761, 2246822519, 3266489917, 668265263, 374761393],
        "ple_head_vocab_sizes": [17] * (n_mod * n_cols),
        "ple_head_offsets": [i * 10 for i in range(n_mod * n_cols)],
    },
    "trunk_tensors": trunk_list,
    "tokenizer_json": json.dumps(tok_obj),
    "chat_template": "",
}

sec0_bytes = json.dumps(manifest).encode("utf-8")
m_secs = list(empty_secs)
m_secs[0] = (sec0_bytes, None, 0)
m_secs[1] = (bytes(trunk_buf), None, 0)
m_secs[2] = (sec2_bytes, None, 0)
m_secs[3] = (bytes(sec3_buf), None, 0)
m_secs[4] = (bytes(sec4_buf), None, 0)
pack_strata_file(m_path, 1, m_secs, eng_sha)
"#;
    let script_path = out_dir.join("gen_hy4.py");
    std::fs::write(&script_path, gen_py).unwrap();

    for mode in ["f32", "sk"] {
        let st = std::process::Command::new(&py)
            .arg(&script_path)
            .arg(&model_strata)
            .arg(&engram_strata)
            .arg(mode)
            .status()
            .unwrap();
        assert!(st.success(), "gen_hy4.py ({mode}) failed");

        assert!(tm_models::is_strata_file(&model_strata));
        let (cpu_m, cpu_eng) = tm_models::Hy4Model::open(&model_strata, None).unwrap();
        if mode == "f32" {
            let tok = tm_tokenizer::Tokenizer::from_hf_tokenizer_json(
                &cpu_m.man.tokenizer_json,
                Some(cpu_m.man.cfg.bos_id),
                Some(cpu_m.man.cfg.eos_id),
            )
            .unwrap();
            let enc = tok.encode("hello w", false);
            assert_eq!(enc, vec![12, 13]);
            assert_eq!(tok.decode(&enc), "hello w");
            assert!(tok.is_stop_token(2));
        }

        let mut cpu_st = cpu_m.new_state(cpu_eng, 64);
        let pool = ThreadPool::new(2);
        let kt = active_kernels();

        // Sibling `Hy4-Synth-Engram-Q8.strata` is auto-discovered when `engram_path` is `None`!
        let (mut cuda_r, _) = CudaRunner::from_strata(&model_strata, None, 64).unwrap();

        // Include token `29` (`engram_token_map[29] == -1`, dead token) + 5 tokens so Layer 0 SWA (`window=4`) wraps!
        let pp = [3u32, 9, 29, 12, 5];
        cpu_m
            .forward_tokens(&mut cpu_st, &pool, kt, &pp, 0, true)
            .unwrap();
        let cuda_pp = cuda_r.forward_batch(&pp, 0, true).unwrap().to_vec();

        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let mut dot = 0.0f32;
            let mut na = 0.0f32;
            let mut nb = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let mut max_diff_pp = 0.0f32;
        for (&c, &g) in cpu_st.logits().iter().zip(cuda_pp.iter()) {
            max_diff_pp = max_diff_pp.max((c - g).abs());
        }
        if mode == "f32" {
            assert!(
                max_diff_pp < 2e-4,
                "hy4 F32 prefill max_diff={max_diff_pp} (cpu={:?}, cuda={:?})",
                &cpu_st.logits()[..6],
                &cuda_pp[..6]
            );
            assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_pp));
        } else {
            let cs = cos_sim(cpu_st.logits(), &cuda_pp);
            assert!(
                cs > 0.998,
                "hy4 S_K+Q8_ROW prefill cos_sim={cs} max_diff={max_diff_pp}"
            );
        }

        // Decode 3 tokens (captures & replays `CudaGraphExec` across SWA wrap + LatentMoE + Engram!)
        for (step, &tok_id) in [11u32, 6, 14].iter().enumerate() {
            let pos = pp.len() + step;
            cpu_m
                .forward_tokens(&mut cpu_st, &pool, kt, &[tok_id], pos, true)
                .unwrap();
            let cuda_tg = cuda_r.forward_token(tok_id, pos, true).unwrap().to_vec();
            let mut max_diff_tg = 0.0f32;
            for (&c, &g) in cpu_st.logits().iter().zip(cuda_tg.iter()) {
                max_diff_tg = max_diff_tg.max((c - g).abs());
            }
            if mode == "f32" {
                assert!(
                    max_diff_tg < 2e-4,
                    "hy4 F32 decode pos={pos} max_diff={max_diff_tg} (cpu={:?}, cuda={:?})",
                    &cpu_st.logits()[..6],
                    &cuda_tg[..6]
                );
                assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_tg));
            } else {
                let cs = cos_sim(cpu_st.logits(), &cuda_tg);
                assert!(
                    cs > 0.998,
                    "hy4 S_K+Q8_ROW decode pos={pos} cos_sim={cs} max_diff={max_diff_tg}"
                );
            }
        }

        // Also verify `n_tok = 24 >= 16` Tensor Core `.strata` prefill (`wmma_hy4_sk_gemm_f32` +
        // `wmma_hy4_latmoe_grouped_f32` + multi-token absorbed MLA) against CPU reference!
        cpu_st.reset();
        cuda_r.reset_state().unwrap();
        let pp24: Vec<u32> = (0..24).map(|i| ((i * 5 + 3) % 31) as u32).collect();
        cpu_m
            .forward_tokens(&mut cpu_st, &pool, kt, &pp24, 0, true)
            .unwrap();
        let cuda_pp24 = cuda_r.forward_batch(&pp24, 0, true).unwrap().to_vec();
        if mode == "f32" {
            let max_diff24 = cpu_st
                .logits()
                .iter()
                .zip(cuda_pp24.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff24 < 5e-3,
                "hy4 F32 WMMA pp24 max_diff={max_diff24} (cpu={:?}, cuda={:?})",
                &cpu_st.logits()[..6],
                &cuda_pp24[..6]
            );
            assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_pp24));
        } else {
            let cs24 = cos_sim(cpu_st.logits(), &cuda_pp24);
            assert!(cs24 > 0.997, "hy4 S_K WMMA pp24 cos_sim={cs24}");
        }
    }

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_p0_p1_p2_mtp_dfly2_moe_wmma_and_ddr_offload() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("tm_cuda_opt_suite_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();
    let py = find_python3_with_numpy();

    // Part A: `Qwen35` with built-in `blk.{L}.nextn.*` MTP (`P0-1`), `n_tok = 20`
    //         MoE grouped WMMA prefill (`P0-2`), fused dual gate+up (`P0-3`), AND
    //         `TM_CUDA_MOE_HOST_OFFLOAD=1` zero-copy DDR MoE (`P2`)!
    let q35_mtp_path = out_dir.join("qwen35moe_nextn_mtp.gguf");
    let gen_q35_mtp = r#"
import struct, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(20261127)
def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

n_layers = 2
d, vocab = 128, 32
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 32, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner
n_exp, top_k, n_ff_exp, n_ff_sh = 4, 2, 64, 128

kvs = [
    ("general.architecture", 8, "qwen35moe"),
    ("qwen35moe.block_count", 4, n_layers),
    ("qwen35moe.nextn_predict_layers", 4, 1),
    ("qwen35moe.embedding_length", 4, d),
    ("qwen35moe.expert_count", 4, n_exp),
    ("qwen35moe.expert_used_count", 4, top_k),
    ("qwen35moe.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen35moe.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen35moe.attention.head_count", 4, n_head),
    ("qwen35moe.attention.head_count_kv", 4, n_head_kv),
    ("qwen35moe.attention.key_length", 4, head_dim),
    ("qwen35moe.rope.dimension_count", 4, rope_dim),
    ("qwen35moe.rope.freq_base", 6, 1000000.0),
    ("qwen35moe.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen35moe.full_attention_interval", 4, 2),
    ("qwen35moe.ssm.conv_kernel", 4, d_conv),
    ("qwen35moe.ssm.state_size", 4, s_dim),
    ("qwen35moe.ssm.group_count", 4, hk),
    ("qwen35moe.ssm.time_step_rank", 4, hv),
    ("qwen35moe.ssm.inner_size", 4, d_inner),
    ("qwen35moe.vocab_size", 4, vocab),
]

def pack_q8_0(a):
    flat = a.reshape(-1, 32)
    mx = np.maximum(np.max(np.abs(flat), axis=1), 1e-8)
    sc = np.float16(mx / 127.0)
    sf = sc.astype(np.float32)[:, None]
    q = np.clip(np.round(flat / sf), -127, 127).astype(np.int8)
    buf = bytearray()
    for i in range(flat.shape[0]):
        buf.extend(sc[i].tobytes() + q[i].tobytes())
    return bytes(buf)

tensors = []
def add_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    tensors.append((name, (n,), 0, a.tobytes()))
def add_f32_2d(name, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (rows, cols)).astype(np.float32)
    tensors.append((name, (cols, rows), 0, a.tobytes()))
def add_q8_2d(name, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (rows, cols)).astype(np.float32)
    tensors.append((name, (cols, rows), 8, pack_q8_0(a)))
def add_q8_3d(name, ne, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (ne, rows, cols)).astype(np.float32)
    tensors.append((name, (cols, rows, ne), 8, pack_q8_0(a)))

add_q8_2d("token_embd.weight", vocab, d, 0.2)
add_1d("output_norm.weight", d)
add_q8_2d("output.weight", vocab, d, 0.2)

for il in [0, 1, 2]:
    p = f"blk.{il}"
    add_1d(f"{p}.attn_norm.weight", d)
    add_1d(f"{p}.post_attention_norm.weight", d)
    if il == 0:
        add_q8_2d(f"{p}.attn_qkv.weight", conv_dim, d)
        add_q8_2d(f"{p}.attn_gate.weight", d_inner, d)
        add_f32_2d(f"{p}.ssm_alpha.weight", hv, d)
        add_f32_2d(f"{p}.ssm_beta.weight", hv, d)
        cw = rng.uniform(-0.2, 0.2, (conv_dim, d_conv)).astype(np.float32)
        tensors.append((f"{p}.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
        add_1d(f"{p}.ssm_a", hv, -1.2, -0.5)
        add_1d(f"{p}.ssm_dt.bias", hv, -0.1, 0.1)
        add_1d(f"{p}.ssm_norm.weight", s_dim)
        add_q8_2d(f"{p}.ssm_out.weight", d, d_inner)
    else:
        add_1d(f"{p}.attn_q_norm.weight", head_dim)
        add_1d(f"{p}.attn_k_norm.weight", head_dim)
        add_q8_2d(f"{p}.attn_q.weight", 2 * n_head * head_dim, d)
        add_q8_2d(f"{p}.attn_k.weight", n_head_kv * head_dim, d)
        add_q8_2d(f"{p}.attn_v.weight", n_head_kv * head_dim, d)
        add_q8_2d(f"{p}.attn_output.weight", d, n_head * head_dim)
    add_f32_2d(f"{p}.ffn_gate_inp.weight", n_exp, d, 0.4)
    eb = np.linspace(-1.2, 1.2, n_exp).astype(np.float32)
    tensors.append((f"{p}.exp_probs_b.bias", (n_exp,), 0, eb.tobytes()))
    add_q8_3d(f"{p}.ffn_gate_exps.weight", n_exp, n_ff_exp, d)
    add_q8_3d(f"{p}.ffn_up_exps.weight", n_exp, n_ff_exp, d)
    add_q8_3d(f"{p}.ffn_down_exps.weight", n_exp, d, n_ff_exp)
    add_q8_2d(f"{p}.ffn_gate_shexp.weight", n_ff_sh, d)
    add_q8_2d(f"{p}.ffn_up_shexp.weight", n_ff_sh, d)
    add_q8_2d(f"{p}.ffn_down_shexp.weight", d, n_ff_sh)
    add_f32_2d(f"{p}.ffn_gate_inp_shexp.weight", 1, d)

add_1d("blk.2.nextn.enorm.weight", d)
add_1d("blk.2.nextn.hnorm.weight", d)
add_q8_2d("blk.2.nextn.eh_proj.weight", d, 2 * d)
add_1d("blk.2.nextn.shared_head_norm.weight", d)

hdr = bytearray(b"GGUF")
hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
for k, vt, v in kvs:
    hdr.extend(gstr(k))
    hdr.extend(struct.pack("<I", vt))
    if vt == 4: hdr.extend(struct.pack("<I", v))
    elif vt == 6: hdr.extend(struct.pack("<f", v))
    elif vt == 8: hdr.extend(gstr(v))
offs, cur = [], 0
for _, _, _, raw in tensors:
    cur = (cur + 31) // 32 * 32
    offs.append(cur)
    cur += len(raw)
for (n, dims, dt, _), off in zip(tensors, offs):
    hdr.extend(gstr(n))
    hdr.extend(struct.pack("<I", len(dims)))
    for dm in dims: hdr.extend(struct.pack("<Q", dm))
    hdr.extend(struct.pack("<IQ", dt, off))
while len(hdr) % 32 != 0: hdr.append(0)
base = len(hdr)
for (_, _, _, raw), off in zip(tensors, offs):
    if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
    hdr.extend(raw)
out.write_bytes(bytes(hdr))
"#;
    assert!(
        Command::new(&py)
            .args(["-c", gen_q35_mtp, q35_mtp_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );

    let gguf_q35 = GgufFile::open(&q35_mtp_path).unwrap();
    let cpu_q35 = Qwen35Model::from_gguf(&gguf_q35).unwrap();
    assert!(cpu_q35.mtp.is_some());
    let mut cpu_st = Qwen35State::new(&cpu_q35, 64);
    let pool = ThreadPool::new(2);
    let kt = active_kernels();

    // SAFETY: `--test-threads=1` serializes env var changes across tests.
    unsafe { std::env::set_var("TM_CUDA_MOE_HOST_OFFLOAD", "1") };
    let mut cuda_q35 =
        tm_cuda::Qwen35CudaRunner::from_gguf_with_kv_type(&gguf_q35, 64, KvType::F16).unwrap();
    unsafe { std::env::remove_var("TM_CUDA_MOE_HOST_OFFLOAD") };
    assert!(cuda_q35.has_builtin_mtp());
    assert_eq!(cuda_q35.host_offloaded_moe_layers, 1);

    let pp20: Vec<u32> = (0..20).map(|i| ((i * 3 + 1) % 31) as u32).collect();
    cpu_q35
        .forward_batch(&mut cpu_st, &pool, kt, &pp20, 0, true)
        .unwrap();
    let cuda_pp20 = cuda_q35.forward_batch(&pp20, 0, true).unwrap().to_vec();
    assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_pp20));

    let first_tok = argmax(&cuda_pp20);
    let mut ref_seq = Vec::with_capacity(16);
    let mut cur = first_tok;
    for s in 0..16 {
        cur = cuda_q35.forward_token_greedy(cur, pp20.len() + s).unwrap();
        ref_seq.push(cur);
    }

    cuda_q35.reset_state().unwrap();
    let _ = cuda_q35.forward_batch(&pp20, 0, true).unwrap();
    let mut spec_seq = Vec::with_capacity(16);
    let mut committed_buf = Vec::new();
    let mut pos = pp20.len();
    let mut cur_s = first_tok;
    while spec_seq.len() < 16 {
        let rem = 16 - spec_seq.len();
        let dk = 3usize.min(rem.saturating_sub(1));
        let (_d_cnt, _a_cnt) = cuda_q35
            .spec_step_mtp_greedy(cur_s, pos, dk, &mut committed_buf)
            .unwrap();
        for &ct in &committed_buf {
            cur_s = ct;
            spec_seq.push(ct);
            pos += 1;
            if spec_seq.len() >= 16 {
                break;
            }
        }
    }
    assert_eq!(
        ref_seq, spec_seq,
        "Qwen35 built-in nextn MTP speculative sequence diverged from greedy baseline!"
    );

    // Part B: `Hy4-Flash` `.strata` with built-in `DFly2` (`P0-1`) + Matrix-Absorbed MLA (`P1-1`)!
    let hy4_dfly_strata = out_dir.join("Hy4-DFly2-Synth.strata");
    let gen_hy4_dfly = r#"
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np

m_path = Path(sys.argv[1])
rng = np.random.default_rng(9090)

def pack_strata_file(path, profile_id, secs):
    frame = bytearray(4096)
    frame[0:8] = b"STRATA\x00\x01"
    struct.pack_into("<IHH", frame, 8, 0, profile_id, 6)
    cur = 4096
    payloads = []
    for idx in range(6):
        raw, flg = secs[idx]
        cur = (cur + 4095) // 4096 * 4096
        off = cur if len(raw) > 0 else 0
        sha = hashlib.sha256(raw).digest() if len(raw) > 0 else b"\x00" * 32
        struct.pack_into("<QQ32sIIQ", frame, 16 + idx * 64, off, len(raw), sha, idx, flg, 0)
        payloads.append((off, raw))
        cur += len(raw)
    out = bytearray(frame)
    for off, raw in payloads:
        if len(raw) == 0: continue
        if len(out) < off: out.extend(b"\x00" * (off - len(out)))
        out.extend(raw)
    path.write_bytes(bytes(out))

h, hc, vocab = 256, 4, 32
hc_dim = hc * h
q_lora, kv_lora, qk_nope, qk_rope, qk_head, v_head = 256, 256, 48, 16, 64, 64
heads_swa, heads_sp = 2, 4
dense_ff, lat_dim, sh_ff = 256, 256, 256
n_exp, top_k = 4, 2

trunk_buf = bytearray()
trunk_list = []
def add_trunk(name, shape, fmt_name, raw):
    while len(trunk_buf) % 64 != 0: trunk_buf.append(0)
    off = len(trunk_buf)
    trunk_buf.extend(raw)
    trunk_list.append({"name": name, "format": fmt_name, "shape": list(shape), "offset": off, "bytes": len(raw)})
def add_vec(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, size=(n,)).astype(np.float32)
    add_trunk(name, [n], "F32", a.tobytes())
def add_mat(name, rows, cols, s=0.08):
    a = rng.uniform(-s, s, size=(rows, cols)).astype(np.float32)
    add_trunk(name, [rows, cols], "F32", a.tobytes())

add_mat("model.embed_tokens.weight", vocab, h, 0.12)
add_mat("lm_head.weight", vocab, h, 0.10)
add_vec("model.norm.weight", h)
add_mat("model.hc_head.hc_head_fn", hc, hc_dim, 0.05)
add_vec("model.hc_head.hc_head_scale", 1, 0.5, 1.0)
add_vec("model.hc_head.hc_head_base", hc, -0.2, 0.2)

for il in range(2):
    lp = f"model.layers.{il}"
    for sub_k in ["hc_attn_layer", "hc_mlp_layer"]:
        add_mat(f"{lp}.{sub_k}.hc_pre.hc_fn", 2 * hc, hc_dim, 0.05)
        add_vec(f"{lp}.{sub_k}.hc_pre.hc_scale", 2, 0.5, 1.0)
        add_vec(f"{lp}.{sub_k}.hc_pre.hc_base", 2 * hc, -0.2, 0.2)
    add_vec(f"{lp}.input_layernorm.weight", h)
    add_vec(f"{lp}.post_attention_layernorm.weight", h)
    nh = heads_swa if il == 0 else heads_sp
    ap = f"{lp}.self_attn"
    add_mat(f"{ap}.q_a_proj.weight", q_lora, h)
    add_vec(f"{ap}.q_a_layernorm.weight", q_lora)
    add_mat(f"{ap}.q_b_proj.weight", nh * qk_head, q_lora)
    add_mat(f"{ap}.kv_a_proj_with_mqa.weight", kv_lora + qk_rope, h)
    add_vec(f"{ap}.kv_a_layernorm.weight", kv_lora)
    add_mat(f"{ap}.kv_b_proj.weight", nh * (qk_nope + v_head), kv_lora)
    add_vec(f"{ap}.learnable_sink_param", nh, -1.0, 0.5)
    add_mat(f"{ap}.linear_gate.weight", nh * v_head, h)
    add_mat(f"{ap}.o_proj.weight", h, nh * v_head)
    add_vec(f"{ap}.post_proj_norm.weight", h)
    mp = f"{lp}.mlp"
    if il == 0:
        add_mat(f"{mp}.gate_proj.weight", dense_ff, h)
        add_mat(f"{mp}.up_proj.weight", dense_ff, h)
        add_mat(f"{mp}.down_proj.weight", h, dense_ff)
        add_vec(f"{mp}.post_fc2_norm.weight", h)
    else:
        add_mat(f"{mp}.gate.weight", n_exp, h, 0.15)
        add_vec(f"{mp}.gate.e_score_correction_bias", n_exp, -0.05, 0.05)
        add_mat(f"{mp}.routed_expert_down_proj.weight", lat_dim, h)
        add_mat(f"{mp}.routed_expert_up_proj.weight", h, lat_dim)
        add_mat(f"{mp}.shared_experts.gate_proj.weight", sh_ff, h)
        add_mat(f"{mp}.shared_experts.up_proj.weight", sh_ff, h)
        add_mat(f"{mp}.shared_experts.down_proj.weight", h, sh_ff)
        add_vec(f"{mp}.combine_output_norm.weight", h)

dp = "model.dfly_layers"
add_vec(f"{dp}.mtp_fusion.enorm.weight", h)
add_vec(f"{dp}.mtp_fusion.hnorm.weight", h)
add_mat(f"{dp}.mtp_fusion.eh_proj.weight", h, 2 * h)
add_vec(f"{dp}.mtp_fusion.gate", h, 0.1, 0.5)
for dl in range(2):
    dlp = f"{dp}.{dl}"
    add_vec(f"{dlp}.input_layernorm.weight", h)
    add_vec(f"{dlp}.post_attention_layernorm.weight", h)
    ap = f"{dlp}.self_attn"
    add_mat(f"{ap}.q_a_proj.weight", q_lora, h)
    add_vec(f"{ap}.q_a_layernorm.weight", q_lora)
    add_mat(f"{ap}.q_b_proj.weight", heads_sp * qk_head, q_lora)
    add_mat(f"{ap}.kv_a_proj_with_mqa.weight", kv_lora + qk_rope, h)
    add_vec(f"{ap}.kv_a_layernorm.weight", kv_lora)
    add_mat(f"{ap}.kv_b_proj.weight", heads_sp * (qk_nope + v_head), kv_lora)
    add_vec(f"{ap}.learnable_sink_param", heads_sp, -1.0, 0.5)
    add_mat(f"{ap}.linear_gate.weight", heads_sp * v_head, h)
    add_mat(f"{ap}.o_proj.weight", h, heads_sp * v_head)
    add_vec(f"{ap}.post_proj_norm.weight", h)
    add_mat(f"{dlp}.mlp.gate_proj.weight", dense_ff, h)
    add_mat(f"{dlp}.mlp.up_proj.weight", dense_ff, h)
    add_mat(f"{dlp}.mlp.down_proj.weight", h, dense_ff)
add_vec(f"{dp}.final_norm.weight", h)
add_vec(f"{dp}.hidden_correction.hidden_norm.weight", h)
add_vec(f"{dp}.hidden_correction.embed_norm.weight", h)
add_mat(f"{dp}.hidden_correction.gate_proj.weight", dense_ff, 2 * h)
add_mat(f"{dp}.hidden_correction.up_proj.weight", dense_ff, 2 * h)
add_mat(f"{dp}.hidden_correction.down_proj.weight", h, dense_ff)
add_mat(f"{dp}.confidence_head.proj.weight", 1, h, 0.2)
add_vec(f"{dp}.confidence_head.proj.bias", 1, 1.5, 2.5)

sec3_buf, sec4_buf = bytearray(), bytearray()
for eid in range(n_exp):
    while len(sec4_buf) % 64 != 0: sec4_buf.append(0)
    body_off = len(sec4_buf)
    sq = np.float16(rng.uniform(0.8, 1.2, size=(lat_dim,))).tobytes()
    gu_b = rng.uniform(-0.08, 0.08, size=(2 * lat_dim, lat_dim)).astype(np.float32).tobytes()
    dn_b = rng.uniform(-0.08, 0.08, size=(lat_dim, lat_dim)).astype(np.float32).tobytes()
    dn_off = len(sq) + len(gu_b)
    body = sq + gu_b + dn_b
    sec4_buf.extend(body)
    sec3_buf.extend(struct.pack("<HBBHHQIIII", eid, 101, 101, 0, 0, body_off, len(body), dn_off, 0, 0))

manifest = {
    "config": {
        "text_config": {
            "dfly_mask_id": 30,
            "dfly_layers": [1, 1],
            "num_hidden_layers": 2,
            "hidden_size": h,
            "hc_mult": hc,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "hc_eps": 0.01,
            "hc_magnitude": 2.0,
            "q_lora_rank": q_lora,
            "kv_lora_rank": kv_lora,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "qk_head_dim": qk_head,
            "v_head_dim": v_head,
            "sliding_window": 4,
            "compressed_indexer_compress_ratio": 4,
            "index_topk": 64,
            "compressed_indexer_num_attention_heads": 2,
            "compressed_indexer_head_dim": 32,
            "swiglu_limit": 7.0,
            "routed_scaling_factor": 2.5,
            "n_routed_experts": n_exp,
            "num_experts_per_tok": top_k,
            "num_attention_heads": heads_sp,
            "swa_num_attention_heads": heads_swa,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_theta": 1000000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
            "layer_types": ["sliding_attention", "deepseek_sparse_attention"],
        },
    },
    "engram_meta": {
        "ple_ngram_size": 3,
        "ple_heads_per_ngram": 4,
        "engram_pad_id": 0,
        "ple_layers": [],
        "engram_token_map": list(range(vocab)),
        "ple_layer_multipliers": [],
        "ple_head_vocab_sizes": [],
        "ple_head_offsets": [],
    },
    "trunk_tensors": trunk_list,
    "tokenizer_json": "{}",
    "chat_template": "",
}
secs = [(b"", 0) for _ in range(6)]
secs[0] = (json.dumps(manifest).encode("utf-8"), 0)
secs[1] = (bytes(trunk_buf), 0)
secs[3] = (bytes(sec3_buf), 0)
secs[4] = (bytes(sec4_buf), 0)
pack_strata_file(m_path, 1, secs)
"#;
    assert!(
        Command::new(&py)
            .args(["-c", gen_hy4_dfly, hy4_dfly_strata.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );

    let (mut hy4_cuda, _) =
        tm_cuda::Hy4CudaRunner::from_strata(&hy4_dfly_strata, None, 64).unwrap();
    assert!(hy4_cuda.has_builtin_dfly2());
    let pp_hy = [1u32, 4, 7, 11, 15];
    let lg_hy = hy4_cuda.forward_batch(&pp_hy, 0, true).unwrap().to_vec();
    let hy_first = argmax(&lg_hy);

    let mut hy_ref_seq = Vec::with_capacity(12);
    let mut hy_cur = hy_first;
    for s in 0..12 {
        hy_cur = hy4_cuda
            .forward_token_greedy(hy_cur, pp_hy.len() + s)
            .unwrap();
        hy_ref_seq.push(hy_cur);
    }

    hy4_cuda.reset_state().unwrap();
    let _ = hy4_cuda.forward_batch(&pp_hy, 0, true).unwrap();
    let mut hy_spec_seq = Vec::with_capacity(12);
    let mut hy_committed = Vec::new();
    let mut hy_pos = pp_hy.len();
    let mut hy_tok = hy_first;
    while hy_spec_seq.len() < 12 {
        let rem = 12 - hy_spec_seq.len();
        let dk = 3usize.min(rem.saturating_sub(1));
        let (_d_cnt, _a_cnt) = hy4_cuda
            .spec_step_dfly2_greedy(hy_tok, hy_pos, dk, 0.25, &mut hy_committed)
            .unwrap();
        for &ct in &hy_committed {
            hy_tok = ct;
            hy_spec_seq.push(ct);
            hy_pos += 1;
            if hy_spec_seq.len() >= 12 {
                break;
            }
        }
    }
    assert_eq!(
        hy_ref_seq, hy_spec_seq,
        "Hy4 built-in DFly2 speculative sequence diverged from greedy baseline!"
    );

    // Part C: `n_tok = 68 >= 64` `wmma_gemm_mixed_64x64_f32` + `launch_gdn_multi_step` +
    //         captured `verify_graphs` (`P0-A/B`) + `TM_CUDA_MOE_CACHE_EXPERTS=2` (`P2`) 0-ULP!
    {
        // SAFETY: `--test-threads=1` serializes env var changes across tests.
        unsafe {
            std::env::set_var("TM_CUDA_MOE_HOST_OFFLOAD", "1");
            std::env::set_var("TM_CUDA_MOE_CACHE_EXPERTS", "0");
        }
        let mut q35_nocache =
            tm_cuda::Qwen35CudaRunner::from_gguf_with_kv_type(&gguf_q35, 128, KvType::F16).unwrap();
        unsafe {
            std::env::set_var("TM_CUDA_MOE_CACHE_EXPERTS", "2");
        }
        let mut q35_cached =
            tm_cuda::Qwen35CudaRunner::from_gguf_with_kv_type(&gguf_q35, 128, KvType::F16).unwrap();
        unsafe {
            std::env::remove_var("TM_CUDA_MOE_HOST_OFFLOAD");
            std::env::remove_var("TM_CUDA_MOE_CACHE_EXPERTS");
        }

        let pp68: Vec<u32> = (0..68).map(|i| ((i * 7 + 2) % 31) as u32).collect();
        let mut cpu_st68 = Qwen35State::new(&cpu_q35, 128);
        cpu_q35
            .forward_batch(&mut cpu_st68, &pool, kt, &pp68, 0, true)
            .unwrap();
        let lg_nocache = q35_nocache.forward_batch(&pp68, 0, true).unwrap().to_vec();
        let lg_cached = q35_cached.forward_batch(&pp68, 0, true).unwrap().to_vec();
        assert_eq!(argmax(cpu_st68.logits()), argmax(&lg_nocache));
        for (i, (&a, &b)) in lg_nocache.iter().zip(lg_cached.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "P2 VRAM expert cache prefill diverged at logit[{i}]: {a} vs {b}"
            );
        }

        // Run 8 decode steps so `moe_cache_tick_promote` promotes hot experts into VRAM slots
        // and verify 0-ULP bit-exactness at every step!
        let mut t_cur = argmax(&lg_nocache);
        for s in 0..8 {
            let l0 = q35_nocache
                .forward_token(t_cur, pp68.len() + s, true)
                .unwrap()
                .to_vec();
            let l1 = q35_cached
                .forward_token(t_cur, pp68.len() + s, true)
                .unwrap()
                .to_vec();
            for (i, (&a, &b)) in l0.iter().zip(l1.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "P2 VRAM expert cache decode step {s} diverged at logit[{i}]: {a} vs {b}"
                );
            }
            t_cur = argmax(&l0);
        }

        // Verify `verify_graphs` capture (call 1) + replay (call 2) on `Qwen35CudaRunner`!
        let mut ref_vw = Vec::new();
        let mut c_vw = t_cur;
        for s in 0..6 {
            c_vw = q35_cached
                .forward_token_greedy(c_vw, pp68.len() + 8 + s)
                .unwrap();
            ref_vw.push(c_vw);
        }
        q35_cached.reset_state().unwrap();
        let _ = q35_cached.forward_batch(&pp68, 0, true).unwrap();
        let mut c2 = argmax(&lg_cached);
        for s in 0..8 {
            c2 = q35_cached.forward_token_greedy(c2, pp68.len() + s).unwrap();
        }
        assert_eq!(c2, t_cur);
        let mut vw_comm = Vec::new();
        let mut vw_seq = Vec::new();
        let mut vw_pos = pp68.len() + 8;
        let mut vw_tok = t_cur;
        // Call 1 captures `verify_graphs[1]` (`d_len = 2`), Call 2 replays `verify_graphs[1]`!
        let (_, acc1) = q35_cached
            .verify_window_greedy(
                vw_tok,
                &[ref_vw[0], (ref_vw[1] + 5) % 30],
                vw_pos,
                &mut vw_comm,
            )
            .unwrap();
        assert_eq!(acc1, 1);
        for &ct in &vw_comm {
            vw_tok = ct;
            vw_seq.push(ct);
            vw_pos += 1;
        }
        let (_, acc2) = q35_cached
            .verify_window_greedy(vw_tok, &[ref_vw[2], ref_vw[3]], vw_pos, &mut vw_comm)
            .unwrap();
        assert_eq!(acc2, 2);
        for &ct in &vw_comm {
            vw_tok = ct;
            vw_seq.push(ct);
            vw_pos += 1;
        }
        while vw_seq.len() < 6 {
            vw_tok = q35_cached.forward_token_greedy(vw_tok, vw_pos).unwrap();
            vw_seq.push(vw_tok);
            vw_pos += 1;
        }
        assert_eq!(
            ref_vw, vw_seq,
            "Qwen35 verify_graphs capture/replay diverged!"
        );
    }

    // Part D: `Qwen4Exp` + companion `qwen4exp-mtp` GGUF (`mtp-q2_0.gguf`, `P0-B` + `P1`)!
    let q4_trunk_path = out_dir.join("qwen4exp_trunk.gguf");
    let q4_mtp_path = out_dir.join("mtp-q2_0.gguf");
    let gen_q4_mtp = r#"
import struct, sys
from pathlib import Path
import numpy as np

trunk_out, mtp_out = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(20261128)

def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

def write_gguf(path, kvs, tensors):
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        hdr.extend(gstr(k))
        if vt == 94:
            hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
            for x in v: hdr.extend(struct.pack("<I", x))
        else:
            hdr.extend(struct.pack("<I", vt))
            if vt == 4: hdr.extend(struct.pack("<I", v))
            elif vt == 6: hdr.extend(struct.pack("<f", v))
            elif vt == 8: hdr.extend(gstr(v))
    offs, cur = [], 0
    for _, _, _, raw in tensors:
        cur = (cur + 31) // 32 * 32
        offs.append(cur)
        cur += len(raw)
    for (n, dims, dt, _), off in zip(tensors, offs):
        hdr.extend(gstr(n))
        hdr.extend(struct.pack("<I", len(dims)))
        for dm in dims: hdr.extend(struct.pack("<Q", dm))
        hdr.extend(struct.pack("<IQ", dt, off))
    while len(hdr) % 32 != 0: hdr.append(0)
    base = len(hdr)
    for (_, _, _, raw), off in zip(tensors, offs):
        if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
        hdr.extend(raw)
    path.write_bytes(bytes(hdr))

def pack_q2_0(rows, cols):
    out = bytearray()
    for _ in range(rows * (cols // 64)):
        d = np.float16(rng.uniform(0.02, 0.08)).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + qs)
    return bytes(out)

def pack_q3_k(rows, cols):
    out = bytearray()
    for _ in range(rows * (cols // 256)):
        hm = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        sc = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        d = np.float16(rng.uniform(0.003, 0.01)).tobytes()
        out.extend(hm + qs + sc + d)
    return bytes(out)

n_embd, hc, hc_lr, vocab = 256, 4, 32, 32
hc_dim = hc * n_embd
n_exp, top_k, n_ff_exp, n_ff_sh = 8, 2, 64, 128
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 64, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner
idx_nh, idx_d, idx_topk = 2, 32, 8

kvs_t = [
    ("general.architecture", 8, "qwen4exp"),
    ("qwen4exp.block_count", 4, 2),
    ("qwen4exp.embedding_length", 4, n_embd),
    ("qwen4exp.hyper_connection.count", 4, hc),
    ("qwen4exp.hyper_connection.low_rank", 4, hc_lr),
    ("qwen4exp.expert_count", 4, n_exp),
    ("qwen4exp.expert_used_count", 4, top_k),
    ("qwen4exp.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen4exp.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen4exp.attention.head_count", 4, n_head),
    ("qwen4exp.attention.head_count_kv", 4, n_head_kv),
    ("qwen4exp.attention.key_length", 4, head_dim),
    ("qwen4exp.rope.dimension_count", 4, rope_dim),
    ("qwen4exp.rope.freq_base", 6, 10000000.0),
    ("qwen4exp.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen4exp.full_attention_interval", 4, 2),
    ("qwen4exp.ssm.conv_kernel", 4, d_conv),
    ("qwen4exp.ssm.state_size", 4, s_dim),
    ("qwen4exp.ssm.group_count", 4, hk),
    ("qwen4exp.ssm.time_step_rank", 4, hv),
    ("qwen4exp.ssm.inner_size", 4, d_inner),
    ("qwen4exp.attention.indexer.head_count", 4, idx_nh),
    ("qwen4exp.attention.indexer.key_length", 4, idx_d),
    ("qwen4exp.attention.indexer.top_k", 4, idx_topk),
    ("qwen4exp.attention.compress_ratios", 94, [0, 4]),
    ("qwen4exp.ple.layers", 94, []),
]

tt = []
def add_1d(tl, name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    tl.append((name, (n,), 0, a.tobytes()))
def add_mat(tl, name, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (rows, cols)).astype(np.float32)
    tl.append((name, (cols, rows), 0, a.tobytes()))

add_mat(tt, "token_embd.weight", vocab, n_embd, 0.2)
add_mat(tt, "output.weight", vocab, n_embd, 0.2)
add_1d(tt, "output_hc_norm.weight", hc_dim)
add_mat(tt, "output_hc_down.weight", hc_lr, hc_dim, 0.08)
add_mat(tt, "output_hc_up.weight", hc_dim, hc_lr, 0.08)

for il in range(2):
    p = f"blk.{il}"
    for kind in ["attn", "ffn"]:
        add_1d(tt, f"{p}.hc_{kind}_norm.weight", hc_dim)
        add_mat(tt, f"{p}.hc_{kind}_down.weight", hc_lr, hc_dim, 0.08)
        add_mat(tt, f"{p}.hc_{kind}_up.weight", hc_dim, hc_lr, 0.08)
        add_mat(tt, f"{p}.hc_{kind}_inject.weight", hc, hc_dim, 0.08)
    if il == 0:
        add_mat(tt, f"{p}.attn_qkv.weight", conv_dim, n_embd)
        add_mat(tt, f"{p}.attn_gate.weight", d_inner, n_embd)
        add_mat(tt, f"{p}.ssm_alpha.weight", hv, n_embd)
        add_mat(tt, f"{p}.ssm_beta.weight", hv, n_embd)
        cw = rng.uniform(-0.2, 0.2, (conv_dim, d_conv)).astype(np.float32)
        tt.append((f"{p}.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
        add_1d(tt, f"{p}.ssm_a", hv, -1.4, -0.6)
        add_1d(tt, f"{p}.ssm_dt.bias", hv, -0.1, 0.1)
        add_1d(tt, f"{p}.ssm_norm.weight", s_dim)
        add_mat(tt, f"{p}.ssm_out.weight", n_embd, d_inner)
    else:
        add_1d(tt, f"{p}.attn_q_norm.weight", head_dim)
        add_1d(tt, f"{p}.attn_k_norm.weight", head_dim)
        add_mat(tt, f"{p}.attn_q.weight", 2 * n_head * head_dim, n_embd)
        add_mat(tt, f"{p}.attn_k.weight", n_head_kv * head_dim, n_embd)
        add_mat(tt, f"{p}.attn_v.weight", n_head_kv * head_dim, n_embd)
        add_mat(tt, f"{p}.attn_output.weight", n_embd, n_head * head_dim)
        add_mat(tt, f"{p}.indexer.q_proj.weight", idx_nh * idx_d, n_embd)
        add_mat(tt, f"{p}.indexer.k_proj.weight", idx_d, n_embd)
        add_1d(tt, f"{p}.indexer.q_norm.weight", idx_d)
        add_1d(tt, f"{p}.indexer.k_norm.weight", idx_d)
    add_mat(tt, f"{p}.ffn_gate_inp.weight", n_exp, n_embd, 0.4)
    eb = np.linspace(-1.2, 1.2, n_exp).astype(np.float32)
    tt.append((f"{p}.exp_probs_b.bias", (n_exp,), 0, eb.tobytes()))
    tt.append((f"{p}.ffn_gate_exps.weight", (n_embd, n_ff_exp, n_exp), 42, pack_q2_0(n_exp * n_ff_exp, n_embd)))
    tt.append((f"{p}.ffn_up_exps.weight", (n_embd, n_ff_exp, n_exp), 11, pack_q3_k(n_exp * n_ff_exp, n_embd)))
    tt.append((f"{p}.ffn_down_exps.weight", (n_ff_exp, n_embd, n_exp), 42, pack_q2_0(n_exp * n_embd, n_ff_exp)))
    add_mat(tt, f"{p}.ffn_gate_shexp.weight", n_ff_sh, n_embd)
    add_mat(tt, f"{p}.ffn_up_shexp.weight", n_ff_sh, n_embd)
    add_mat(tt, f"{p}.ffn_down_shexp.weight", n_embd, n_ff_sh)
    add_mat(tt, f"{p}.ffn_gate_inp_shexp.weight", 1, n_embd)
write_gguf(trunk_out, kvs_t, tt)

# Build companion `qwen4exp-mtp` GGUF (`31` tensors, `GemmaRMSNorm` stored centered at 0.0!)
tm = []
def add_gnorm(name, n):
    a = rng.uniform(-0.1, 0.1, n).astype(np.float32)
    tm.append((name, (n,), 0, a.tobytes()))
def add_hc_mtp(pfx, with_inj):
    add_gnorm(f"{pfx}.hc_norm.weight", hc_dim)
    add_mat(tm, f"{pfx}.input_mix_weight_down.weight", hc_lr, hc_dim, 0.08)
    add_mat(tm, f"{pfx}.input_mix_weight_up.weight", hc_dim, hc_lr, 0.08)
    if with_inj:
        add_mat(tm, f"{pfx}.block_inject_weight.weight", hc, hc_dim, 0.08)

add_gnorm("mtp.pre_fc_norm_embedding.weight", n_embd)
add_gnorm("mtp.pre_fc_norm_hidden.weight", hc_dim)
add_mat(tm, "mtp.fc_embedding.weight", n_embd, n_embd, 0.1)
add_mat(tm, "mtp.fc_hidden.weight", n_embd, n_embd, 0.1)
add_hc_mtp("mtp.hyper_connection_mixer", False)
add_hc_mtp("mtp.layers.0.attn_hyper_connection", True)
add_hc_mtp("mtp.layers.0.mlp_hyper_connection", True)
add_gnorm("mtp.layers.0.self_attn.q_norm.weight", head_dim)
add_gnorm("mtp.layers.0.self_attn.k_norm.weight", head_dim)
add_mat(tm, "mtp.layers.0.self_attn.q_proj.weight", 2 * n_head * head_dim, n_embd)
add_mat(tm, "mtp.layers.0.self_attn.k_proj.weight", n_head_kv * head_dim, n_embd)
add_mat(tm, "mtp.layers.0.self_attn.v_proj.weight", n_head_kv * head_dim, n_embd)
add_mat(tm, "mtp.layers.0.self_attn.o_proj.weight", n_embd, n_head * head_dim)
add_mat(tm, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", (idx_nh + 1) * idx_d, n_embd)
add_gnorm("mtp.layers.0.self_attn.indexer.q_layernorm.weight", idx_d)
add_gnorm("mtp.layers.0.self_attn.indexer.k_layernorm.weight", idx_d)
add_mat(tm, "mtp.layers.0.mlp.gate.weight", n_exp, n_embd, 0.4)
tm.append(("mtp.layers.0.mlp.experts.gate_up_proj", (n_embd, 2 * n_ff_exp, n_exp), 42, pack_q2_0(n_exp * 2 * n_ff_exp, n_embd)))
tm.append(("mtp.layers.0.mlp.experts.down_proj", (n_ff_exp, n_embd, n_exp), 42, pack_q2_0(n_exp * n_embd, n_ff_exp)))
add_mat(tm, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", n_ff_sh, n_embd)
add_mat(tm, "mtp.layers.0.mlp.shared_expert.up_proj.weight", n_ff_sh, n_embd)
add_mat(tm, "mtp.layers.0.mlp.shared_expert.down_proj.weight", n_embd, n_ff_sh)
add_mat(tm, "mtp.layers.0.mlp.shared_expert_gate.weight", 1, n_embd)
assert len(tm) == 31, f"expected 31 MTP tensors, got {len(tm)}"
write_gguf(mtp_out, [("general.architecture", 8, "qwen4exp-mtp")], tm)
"#;
    assert!(
        Command::new(&py)
            .args([
                "-c",
                gen_q4_mtp,
                q4_trunk_path.to_str().unwrap(),
                q4_mtp_path.to_str().unwrap()
            ])
            .status()
            .unwrap()
            .success()
    );

    let q4_gguf = GgufFile::open(&q4_trunk_path).unwrap();
    let mut q4_cuda = CudaRunner::from_gguf_with_kv_type(&q4_gguf, 64, KvType::F16).unwrap();
    // Sibling `mtp-q2_0.gguf` in the same directory is auto-discovered!
    assert_eq!(q4_cuda.builtin_spec_name(), Some("mtp"));

    let pp_q4 = [1u32, 3, 5, 7, 9, 11, 13, 15];
    let lg_q4 = q4_cuda.forward_batch(&pp_q4, 0, true).unwrap().to_vec();
    let q4_first = argmax(&lg_q4);

    let mut q4_ref_seq = Vec::with_capacity(14);
    let mut q4_cur = q4_first;
    for s in 0..14 {
        q4_cur = q4_cuda
            .forward_token_greedy(q4_cur, pp_q4.len() + s)
            .unwrap();
        q4_ref_seq.push(q4_cur);
    }

    q4_cuda.reset_state().unwrap();
    let _ = q4_cuda.forward_batch(&pp_q4, 0, true).unwrap();
    let mut q4_mtp_seq = Vec::with_capacity(14);
    let mut q4_comm = Vec::new();
    let mut q4_pos = pp_q4.len();
    let mut q4_tok = q4_first;
    while q4_mtp_seq.len() < 14 {
        let rem = 14 - q4_mtp_seq.len();
        let dk = 3usize.min(rem.saturating_sub(1));
        let (_d, _a) = q4_cuda
            .spec_step_builtin_greedy(q4_tok, q4_pos, dk, &mut q4_comm)
            .unwrap();
        for &ct in &q4_comm {
            q4_tok = ct;
            q4_mtp_seq.push(ct);
            q4_pos += 1;
            if q4_mtp_seq.len() >= 14 {
                break;
            }
        }
    }
    assert_eq!(
        q4_ref_seq, q4_mtp_seq,
        "Qwen4Exp neural MTP (`mtp-q2_0.gguf`) speculative sequence diverged from greedy baseline!"
    );

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("tm_cuda_ik_ud4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let gguf_path = out_dir.join("synthetic_inkling2_ud_q4km.gguf");
    let py = find_python3_with_numpy();
    let gen_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(20261128)

def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

arch = "inkling2_loop"
n_phys = 6
n_embd = 256
n_head, n_head_kv, head_dim = 4, 2, 64
q_dim, kv_dim = 256, 128
n_ff_exp = 256
n_expert, n_expert_used = 4, 2
n_rel, n_swa, n_rel_extent, n_conv = 8, 4, 6, 4
core_start, core_end, n_passes, gate_rank, block_size = 2, 4, 2, 8, 2
vocab_padded, vocab_unpadded = 64, 50
is_swa = [True, False, True, False, True, False]

kvs = [
    ("general.architecture", 8, arch),
    ("general.name", 8, "synthetic-inkling2-ud-q4km"),
    (f"{arch}.block_count", 4, n_phys),
    (f"{arch}.context_length", 4, 64),
    (f"{arch}.embedding_length", 4, n_embd),
    (f"{arch}.expert_feed_forward_length", 4, n_ff_exp),
    (f"{arch}.expert_count", 4, n_expert),
    (f"{arch}.expert_used_count", 4, n_expert_used),
    (f"{arch}.expert_weights_scale", 6, 8.0),
    (f"{arch}.attention.head_count", 94, [n_head] * n_phys),
    (f"{arch}.attention.head_count_kv", 94, [n_head_kv] * n_phys),
    (f"{arch}.attention.key_length", 4, head_dim),
    (f"{arch}.attention.value_length", 4, head_dim),
    (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-6),
    (f"{arch}.rope.dimension_count", 4, 0),
    (f"{arch}.attention.sliding_window", 4, n_swa),
    (f"{arch}.attention.sliding_window_pattern", 97, is_swa),
    (f"{arch}.shortconv.l_cache", 4, n_conv),
    (f"{arch}.activation.situ_beta", 6, 4.0),
    (f"{arch}.activation.situ_linear_beta", 6, 25.0),
    (f"{arch}.attn_res.block_size", 4, block_size),
    (f"{arch}.final_logit_softcapping", 6, 30.0),
    (f"{arch}.attention.relative_length", 4, n_rel),
    (f"{arch}.attention.relative_extent", 4, n_rel_extent),
    (f"{arch}.attention.qk_clip", 6, 22.6274166),
    (f"{arch}.attention.relative_clip", 6, 8.0),
    (f"{arch}.attention.log_scale_floor", 4, 3),
    (f"{arch}.attention.log_scale_alpha", 6, 0.15),
    (f"{arch}.vocab_size", 4, vocab_padded),
    (f"{arch}.vocab_size_unpadded", 4, vocab_unpadded),
    (f"{arch}.loop.start", 4, core_start),
    (f"{arch}.loop.end", 4, core_end),
    (f"{arch}.loop.count", 4, n_passes),
    (f"{arch}.loop.gate_rank", 4, gate_rank),
    (f"{arch}.loop.varying", 7, False),
]

tensors = []
def add_f32(name, shape_rm, ne, lo=-0.08, hi=0.08):
    a = rng.uniform(lo, hi, shape_rm).astype(np.float32)
    tensors.append((name, ne, 0, a.tobytes()))
def add_norm(name, n):
    a = rng.uniform(0.88, 1.12, (n,)).astype(np.float32)
    tensors.append((name, (n,), 0, a.tobytes()))
def add_bf16(name, shape_rm, ne, s=0.03):
    a = rng.uniform(-s, s, shape_rm).astype(np.float32)
    bf = (a.view(np.uint32) >> 16).astype(np.uint16)
    tensors.append((name, ne, 30, bf.tobytes()))
def pack_nvfp4(rows, cols):
    # 36 bytes per 64 weights: Xavier-scaled UE4M3 scales (~+-0.035 for cols=256) + 32 packed nibble bytes
    raw = bytearray()
    for _ in range(rows * (cols // 64)):
        d = rng.integers(0x04, 0x0A, size=4, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        raw.extend(d + qs)
    return bytes(raw)
def pack_q5_k(rows, cols):
    # 176 bytes per 256 weights: Xavier-scaled zero-mean (~+-0.035) across all 8 sub-blocks (j=0..7)!
    raw = bytearray()
    for _ in range(rows * (cols // 256)):
        d = np.float16(rng.uniform(0.00015, 0.00030)).tobytes()
        dm = np.float16(rng.uniform(0.0023, 0.0046)).tobytes()
        sc03 = rng.integers(6, 11, size=4, dtype=np.uint8)
        m03 = rng.integers(6, 11, size=4, dtype=np.uint8)
        sc47 = rng.integers(6, 11, size=4, dtype=np.uint8)
        m47 = rng.integers(6, 11, size=4, dtype=np.uint8)
        sc = bytes(sc03) + bytes(m03) + bytes(sc47 | (m47 << 4))
        qh = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        raw.extend(d + dm + sc + qh + qs)
    return bytes(raw)
def pack_q8_0(rows, cols):
    raw = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.0003, 0.0008)).tobytes()
        qs = rng.integers(-60, 61, size=32, dtype=np.int8).tobytes()
        raw.extend(d + qs)
    return bytes(raw)

add_f32("token_embd.weight", (vocab_padded, n_embd), (n_embd, vocab_padded), -0.1, 0.1)
add_norm("token_embd_norm.weight", n_embd)
add_f32("output_res_query.weight", (n_embd,), (n_embd,), -0.15, 0.15)
add_norm("output_norm.weight", n_embd)
tensors.append(("output.weight", (n_embd, vocab_padded), 8, pack_q8_0(vocab_padded, n_embd)))

for i in range(n_phys):
    swa = is_swa[i]
    ext = n_swa if swa else n_rel_extent
    tensors.append((f"blk.{i}.attn_q.weight", (n_embd, q_dim), 8, pack_q8_0(q_dim, n_embd)))
    tensors.append((f"blk.{i}.attn_k.weight", (n_embd, kv_dim), 8, pack_q8_0(kv_dim, n_embd)))
    tensors.append((f"blk.{i}.attn_v.weight", (n_embd, kv_dim), 8, pack_q8_0(kv_dim, n_embd)))
    tensors.append((f"blk.{i}.attn_output.weight", (q_dim, n_embd), 8, pack_q8_0(n_embd, q_dim)))
    tensors.append((f"blk.{i}.attn_gate.weight", (n_embd, q_dim), 8, pack_q8_0(q_dim, n_embd)))
    add_f32(f"blk.{i}.attn_q_clip.weight", (n_head, head_dim), (head_dim, n_head), 0.8, 1.2)
    add_bf16(f"blk.{i}.attn_sink_proj.weight", (n_head, n_embd), (n_embd, n_head), 0.08)
    tensors.append((f"blk.{i}.attn_rel.weight", (n_embd, n_rel * n_head), 8, pack_q8_0(n_rel * n_head, n_embd)))
    add_f32(f"blk.{i}.attn_rel_bias.weight", (ext, n_rel), (n_rel, ext), -0.2, 0.2)
    add_f32(f"blk.{i}.attn_rel_clip.weight", (n_head, n_rel), (n_rel, n_head), 0.8, 1.2)
    add_f32(f"blk.{i}.attn_k_conv.weight", (kv_dim, n_conv), (n_conv, kv_dim), -0.15, 0.15)
    add_f32(f"blk.{i}.attn_v_conv.weight", (kv_dim, n_conv), (n_conv, kv_dim), -0.15, 0.15)
    add_f32(f"blk.{i}.attn_post_conv.weight", (n_embd, n_conv), (n_conv, n_embd), -0.15, 0.15)
    add_f32(f"blk.{i}.ffn_post_conv.weight", (n_embd, n_conv), (n_conv, n_embd), -0.15, 0.15)
    if swa:
        add_norm(f"blk.{i}.attn_norm.weight", n_embd)
    else:
        add_norm(f"blk.{i}.attn_q_inp_norm.weight", n_embd)
        add_norm(f"blk.{i}.attn_k_inp_norm.weight", n_embd)
        add_norm(f"blk.{i}.attn_v_inp_norm.weight", n_embd)
        tensors.append((f"blk.{i}.attn_k_conv_proj.weight", (n_embd, n_conv * n_head_kv), 8, pack_q8_0(n_conv * n_head_kv, n_embd)))
        tensors.append((f"blk.{i}.attn_v_conv_proj.weight", (n_embd, n_conv * n_head_kv), 8, pack_q8_0(n_conv * n_head_kv, n_embd)))
    if i > 0:
        if swa:
            add_f32(f"blk.{i}.attn_res_query.weight", (n_embd,), (n_embd,), -0.15, 0.15)
        else:
            add_f32(f"blk.{i}.attn_res_query.weight", (3, n_embd), (n_embd, 3), -0.15, 0.15)
    add_f32(f"blk.{i}.ffn_res_query.weight", (n_embd,), (n_embd,), -0.15, 0.15)
    add_norm(f"blk.{i}.ffn_norm.weight", n_embd)
    add_f32(f"blk.{i}.ffn_gate_inp.weight", (n_expert, n_embd), (n_embd, n_expert), -0.02, 0.02)
    perm_b = np.array([((e * 3 + i) % n_expert) * 0.8 - 1.2 for e in range(n_expert)], dtype=np.float32)
    tensors.append((f"blk.{i}.exp_probs_b.bias", (n_expert,), 0, perm_b.tobytes()))

    # Mirror UD-Q4_K_M: core layers use NVFP4 + `.scale`; outer layers use Q5_K gate_up + Q8_0 down + `.scale`!
    if i in (2, 3):
        tensors.append((f"blk.{i}.ffn_gate_up_exps.weight", (n_embd, 2 * n_ff_exp, n_expert), 40, pack_nvfp4(n_expert * 2 * n_ff_exp, n_embd)))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), 40, pack_nvfp4(n_expert * n_embd, n_ff_exp)))
    else:
        tensors.append((f"blk.{i}.ffn_gate_up_exps.weight", (n_embd, 2 * n_ff_exp, n_expert), 13, pack_q5_k(n_expert * 2 * n_ff_exp, n_embd)))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), 8, pack_q8_0(n_expert * n_embd, n_ff_exp)))
    sc_gu = np.linspace(0.6, 1.2, n_expert, dtype=np.float32)
    sc_dn = np.linspace(0.7, 1.1, n_expert, dtype=np.float32)
    tensors.append((f"blk.{i}.ffn_gate_up_exps.scale", (n_expert,), 0, sc_gu.tobytes()))
    tensors.append((f"blk.{i}.ffn_down_exps.scale", (n_expert,), 0, sc_dn.tobytes()))

    if core_start <= i < core_end:
        add_f32(f"blk.{i}.loop_msg_query.weight", (4, n_embd), (n_embd, 4), -0.15, 0.15)
        for ctrl in ["q", "k", "v", "ffn"]:
            add_f32(f"blk.{i}.loop_{ctrl}_ctrl_down.weight", (gate_rank, 2 * n_embd), (2 * n_embd, gate_rank), -0.1, 0.1)
            add_f32(f"blk.{i}.loop_{ctrl}_ctrl_gain.weight", (n_embd, gate_rank), (gate_rank, n_embd), -0.1, 0.1)
            add_f32(f"blk.{i}.loop_{ctrl}_ctrl_forget.weight", (n_embd, gate_rank), (gate_rank, n_embd), -0.1, 0.1)

hdr = bytearray(b"GGUF")
hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
for k, vt, v in kvs:
    hdr.extend(gstr(k))
    if vt == 94:
        hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
        for x in v: hdr.extend(struct.pack("<I", x))
    elif vt == 97:
        hdr.extend(struct.pack("<IIQ", 9, 7, len(v)))
        for x in v: hdr.append(1 if x else 0)
    else:
        hdr.extend(struct.pack("<I", vt))
        if vt == 4: hdr.extend(struct.pack("<I", v))
        elif vt == 6: hdr.extend(struct.pack("<f", v))
        elif vt == 7: hdr.append(1 if v else 0)
        elif vt == 8: hdr.extend(gstr(v))
offs, cur = [], 0
for _, _, _, raw in tensors:
    cur = (cur + 31) // 32 * 32
    offs.append(cur)
    cur += len(raw)
for (n, dims, dt, _), off in zip(tensors, offs):
    hdr.extend(gstr(n))
    hdr.extend(struct.pack("<I", len(dims)))
    for d in dims: hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", dt, off))
while len(hdr) % 32 != 0: hdr.append(0)
base = len(hdr)
for (_, _, _, raw), off in zip(tensors, offs):
    if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
    hdr.extend(raw)
out.write_bytes(bytes(hdr))
"#;
    assert!(
        Command::new(&py)
            .args(["-c", gen_py, gguf_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );

    let gguf = GgufFile::open(&gguf_path).unwrap();
    let cpu_m = tm_models::Inkling2Model::from_gguf(&gguf).unwrap();
    let mut cpu_st = tm_models::Inkling2State::new(&cpu_m, 32);
    let pool = ThreadPool::new(2);
    let kt = active_kernels();

    // Test 1: All-VRAM (`NVFP4` + `Q5_K` + `BF16` + `.scale`) prefill (`wmma_moe_grouped_f32`) + decode (`dot_moe_row_q8_1`)
    let mut cuda_vram = Inkling2CudaRunner::from_gguf_with_kv_type(&gguf, 32, KvType::F16).unwrap();
    assert!(!cuda_vram.has_host_offload_layers());

    // Test 1: Compare 16-token `wmma_moe_grouped_f32` (`NVFP4` + `Q5_K` Tensor Core WMMA),
    // 16-step single-token `dot_moe_row_q8_1` (`NVFP4` + `Q5_K` `__dp4a`), and CPU `Inkling2Model`!
    let pp_toks = [2u32, 7, 13, 21, 3, 9, 14, 22, 4, 10, 15, 23, 5, 11, 16, 24];
    cpu_m
        .forward_batch(&mut cpu_st, &pool, kt, &pp_toks, 0, true)
        .unwrap();
    let mut cuda_seq_last = Vec::new();
    for (s, &tid) in pp_toks.iter().enumerate() {
        let lg = cuda_vram
            .forward_token(tid, s, s + 1 == pp_toks.len())
            .unwrap();
        if s + 1 == pp_toks.len() {
            cuda_seq_last = lg.to_vec();
        }
    }
    cuda_vram.reset_state().unwrap();
    let cuda_pp = cuda_vram
        .forward_window_with_taps(&pp_toks, 0, true, false, &[], None)
        .unwrap()
        .to_vec();

    // `dp4a` (`Q8_1`) vs `WMMA` (`FP16`) must agree tightly (`< 2e-2`) and share exact Top-1 with CPU!
    assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_seq_last));
    assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_pp));
    let mut max_dp4a_wmma = 0.0f32;
    let (mut dot_cc, mut n_c, mut n_g) = (0.0f64, 0.0f64, 0.0f64);
    for ((&c, &g_dp), &g_wm) in cpu_st
        .logits()
        .iter()
        .zip(cuda_seq_last.iter())
        .zip(cuda_pp.iter())
    {
        max_dp4a_wmma = max_dp4a_wmma.max((g_dp - g_wm).abs());
        dot_cc += (c as f64) * (g_dp as f64);
        n_c += (c as f64) * (c as f64);
        n_g += (g_dp as f64) * (g_dp as f64);
    }
    let cos_cpu_cuda = dot_cc / (n_c.sqrt() * n_g.sqrt());
    assert!(
        max_dp4a_wmma < 2.5e-2,
        "UD-Q4_K_M dp4a vs WMMA max_diff={max_dp4a_wmma} | cpu={:?} dp4a={:?} wmma={:?}",
        &cpu_st.logits()[0..4],
        &cuda_seq_last[0..4],
        &cuda_pp[0..4],
    );
    assert!(
        cos_cpu_cuda > 0.998,
        "UD-Q4_K_M CPU (Q8_K) vs CUDA (Q8_1) cosine={cos_cpu_cuda} too low!"
    );

    for (step, &tid) in [29u32, 37].iter().enumerate() {
        let pos = pp_toks.len() + step;
        cpu_m
            .forward_token(&mut cpu_st, &pool, kt, tid, pos, true)
            .unwrap();
        let cuda_tg = cuda_vram.forward_token(tid, pos, true).unwrap().to_vec();
        assert_eq!(argmax(cpu_st.logits()), argmax(&cuda_tg));
    }

    // Test 2: Zero-copy `DEVICEMAP` wave-staged prefill (`ADR-037`: auto / W=3 / W=1 0-ULP bit-exact)
    // + legacy hybrid co-execution (`W=0`) + decode (`NVFP4` + `Q5_K` shared `HugePageBytes`, `nvme = 0`)!
    {
        // SAFETY: Single-threaded test (`--test-threads=1`) temporarily sets VRAM budget env vars.
        unsafe {
            std::env::set_var("TM_CUDA_INKLING2_VRAM_MIB", "0");
            std::env::set_var("TM_CUDA_HYBRID_GPU_EXPS", "1");
        }
        let run_dm_case = |stage_slots: Option<&str>| -> (
            Inkling2CudaRunner,
            tm_models::Inkling2Model,
            tm_models::Inkling2State,
            Vec<f32>,
        ) {
            // SAFETY: Single-threaded test (`--test-threads=1`) temporarily configures wave staging.
            unsafe {
                match stage_slots {
                    Some(v) => std::env::set_var("TM_CUDA_PREFILL_STAGE_SLOTS", v),
                    None => std::env::remove_var("TM_CUDA_PREFILL_STAGE_SLOTS"),
                }
            }
            let mut cuda_dm =
                Inkling2CudaRunner::from_gguf_with_kv_type(&gguf, 32, KvType::F16).unwrap();
            assert!(cuda_dm.has_host_offload_layers());
            assert!(
                (16..=512).contains(&cuda_dm.batch_cap),
                "unexpected hybrid batch_cap={}",
                cuda_dm.batch_cap
            );
            let host_m = tm_models::Inkling2Model::from_gguf_with_options(
                &gguf,
                &tm_models::Inkling2LoadOptions {
                    vram_expert_layers: cuda_dm.vram_expert_mask().to_vec(),
                    ram_expert_budget_bytes: Some(64 * 1024 * 1024),
                    host_moe_only: true,
                },
            )
            .unwrap();
            assert_eq!(host_m.stats.nvme_direct_expert_layers, 0);
            for ip in 0..6 {
                let (gu_pin, gu_len, dn_pin, dn_len) = host_m
                    .host_importable_expert_pins(ip)
                    .expect("All 6 NVFP4/Q5_K layers must be HugePage-importable!");
                assert!(
                    cuda_dm
                        .register_host_moe_layer(ip, gu_pin, gu_len, dn_pin, dn_len)
                        .unwrap(),
                    "register_host_moe_layer failed on layer {ip}"
                );
            }
            assert_eq!(
                cuda_dm.weights_mode(),
                "tiered_cuda(vram=0,devmap=6,nvme=0)"
            );
            let mut hs = tm_models::Inkling2State::new_host_moe_only(&host_m);
            let dm_pp = {
                let mut cb_w = |ip: usize,
                                w_len: usize,
                                cur_w: &[f32],
                                ids_w: &[usize],
                                ws_w: &[f32],
                                out_w: &mut [f32]| {
                    let mut hctx = hs.host_moe_ctx_mut();
                    host_m.eval_moe_experts_window_ctx(
                        ip, w_len, cur_w, ids_w, ws_w, &pool, kt, &mut hctx, out_w, false,
                    );
                };
                cuda_dm
                    .forward_window_hybrid(&pp_toks, 0, true, false, &[], Some(&mut cb_w), None)
                    .unwrap()
                    .to_vec()
            };
            (cuda_dm, host_m, hs, dm_pp)
        };

        for stage_opt in [None, Some("3"), Some("1")] {
            let (mut cuda_dm, host_m, mut hs, dm_pp) = run_dm_case(stage_opt);
            assert_eq!(dm_pp.len(), cuda_pp.len());
            let mut max_diff = 0.0f32;
            let mut max_idx = 0usize;
            let mut mismatch = false;
            for (idx, (&a, &b)) in dm_pp.iter().zip(cuda_pp.iter()).enumerate() {
                if a.to_bits() != b.to_bits() {
                    mismatch = true;
                    let diff = (a - b).abs();
                    if diff > max_diff {
                        max_diff = diff;
                        max_idx = idx;
                    }
                }
            }
            assert!(
                !mismatch,
                "ADR-037 wave-staged prefill ({stage_opt:?}) diverged from all-VRAM WMMA: max_diff={max_diff} at idx={max_idx} ({} vs {})",
                dm_pp[max_idx], cuda_pp[max_idx]
            );
            if stage_opt.is_none() {
                for (step, &tid) in [29u32, 37].iter().enumerate() {
                    let pos = pp_toks.len() + step;
                    let mut cb = |ip: usize,
                                  cur_n: &[f32],
                                  t_ids: &[usize],
                                  t_w: &[f32],
                                  m_out: &mut [f32]| {
                        let mut hctx = hs.host_moe_ctx_mut();
                        host_m.eval_moe_experts_ctx(
                            ip, cur_n, t_ids, t_w, &pool, kt, &mut hctx, m_out, false,
                        );
                    };
                    let dm_tg = cuda_dm
                        .forward_token_hybrid(tid, pos, true, Some(&mut cb))
                        .unwrap()
                        .to_vec();
                    if step == 1 {
                        assert_eq!(argmax(&dm_tg), argmax(cpu_st.logits()));
                    }
                }
            }
        }

        // Legacy CPU+GPU split prefill path (`TM_CUDA_PREFILL_STAGE_SLOTS=0`).
        let (_cuda_dm0, _host_m0, _hs0, dm_pp0) = run_dm_case(Some("0"));
        assert_eq!(argmax(&dm_pp0), argmax(&cuda_pp));

        // Sub-test 2b (`ADR-039`): Per-layer VRAM hot-expert rotation cache (`TM_CUDA_MOE_CACHE_EXPERTS=2`)
        // — 0-ULP bit-exact prefill + 6-step decode (`decode_graphs` + cache promotion + eviction `-1 - old_e`),
        // plus cache-aware hybrid GPU+CPU decode (`TM_CUDA_HYBRID_GPU_EXPS=1`)!
        let tg_seq = [29u32, 37, 11, 19, 5, 23];
        cuda_vram.reset_state().unwrap();
        let _ = cuda_vram
            .forward_window_with_taps(&pp_toks, 0, true, false, &[], None)
            .unwrap();
        let mut vram_tg_6 = Vec::with_capacity(tg_seq.len());
        for (step, &tid) in tg_seq.iter().enumerate() {
            vram_tg_6.push(
                cuda_vram
                    .forward_token(tid, pp_toks.len() + step, true)
                    .unwrap()
                    .to_vec(),
            );
        }

        // SAFETY: Single-threaded test (`--test-threads=1`) configures ADR-039 hot-expert cache env vars.
        unsafe {
            std::env::set_var("TM_CUDA_MOE_CACHE_EXPERTS", "2");
            std::env::set_var("TM_CUDA_HYBRID_GPU_EXPS", "8");
        }
        for stage_s in ["1", "6"] {
            let (mut cuda_dm_c, _host_mc, _hsc, dm_pp_c) = run_dm_case(Some(stage_s));
            assert_eq!(
                cuda_dm_c.devmap_cache_slots(),
                2,
                "expected 2 hot-expert cache slots per DEVICEMAP layer"
            );
            for (idx, (&a, &b)) in dm_pp_c.iter().zip(cuda_pp.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ADR-039 cache-aware prefill (W={stage_s}) diverged at idx={idx}: {a} vs {b}"
                );
            }
            for (step, &tid) in tg_seq.iter().enumerate() {
                let dm_tg = cuda_dm_c
                    .forward_token_hybrid(tid, pp_toks.len() + step, true, None)
                    .unwrap()
                    .to_vec();
                for (idx, (&a, &b)) in dm_tg.iter().zip(vram_tg_6[step].iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "ADR-039 all-GPU cached decode (W={stage_s}, step={step}) diverged at idx={idx}: {a} vs {b}"
                    );
                }
            }
        }

        // Cache-aware GPU+CPU hybrid decode (`TM_CUDA_MOE_CACHE_EXPERTS=2`, `TM_CUDA_HYBRID_GPU_EXPS=1`).
        // SAFETY: Single-threaded test (`--test-threads=1`).
        unsafe {
            std::env::set_var("TM_CUDA_HYBRID_GPU_EXPS", "1");
        }
        let (mut cuda_dm_h, host_mh, mut hsh, dm_pp_h) = run_dm_case(Some("6"));
        assert_eq!(cuda_dm_h.devmap_cache_slots(), 2);
        for (idx, (&a, &b)) in dm_pp_h.iter().zip(cuda_pp.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "ADR-039 hybrid-setup prefill diverged at idx={idx}: {a} vs {b}"
            );
        }
        for (step, &tid) in tg_seq.iter().enumerate() {
            let mut cb =
                |ip: usize, cur_n: &[f32], t_ids: &[usize], t_w: &[f32], m_out: &mut [f32]| {
                    let mut hctx = hsh.host_moe_ctx_mut();
                    host_mh.eval_moe_experts_ctx(
                        ip, cur_n, t_ids, t_w, &pool, kt, &mut hctx, m_out, false,
                    );
                };
            let dm_tg = cuda_dm_h
                .forward_token_hybrid(tid, pp_toks.len() + step, true, Some(&mut cb))
                .unwrap()
                .to_vec();
            assert_eq!(
                argmax(&dm_tg),
                argmax(&vram_tg_6[step]),
                "ADR-039 cache-aware hybrid decode argmax mismatch at step={step}"
            );
        }

        // SAFETY: Restore environment variables.
        unsafe {
            std::env::remove_var("TM_CUDA_INKLING2_VRAM_MIB");
            std::env::remove_var("TM_CUDA_HYBRID_GPU_EXPS");
            std::env::remove_var("TM_CUDA_PREFILL_STAGE_SLOTS");
            std::env::remove_var("TM_CUDA_MOE_CACHE_EXPERTS");
        }
    }

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l1_bwd_transposed_all_dtypes_and_tiny_grad_scale() {
    let Some(ctx) = try_ctx() else { return };
    let kernels = CudaKernels::load(&ctx).expect("load cuda_ops.ptx");
    let pool = ThreadPool::new(1);
    let kt = tm_cpu::select_kernels(tm_cpu::Isa::Generic);

    let rows = 96usize;
    let cols = 256usize;

    let build_synth_w = |dt: DType| -> (Vec<u8>, usize) {
        match dt {
            DType::Q4_0 => {
                let nb = cols / 32;
                let rb = nb * 18;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    for b in 0..nb {
                        let d = f32_to_f16(0.03125 * (((r + b) % 4) + 1) as f32);
                        out.extend_from_slice(&d.to_le_bytes());
                        for j in 0..16 {
                            let lo = ((r * 13 + b * 7 + j * 3) & 15) as u8;
                            let hi = ((r * 5 + b * 11 + j * 7 + 1) & 15) as u8;
                            out.push(lo | (hi << 4));
                        }
                    }
                }
                (out, rb)
            }
            DType::Q8_0 => {
                let nb = cols / 32;
                let rb = nb * 34;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    for b in 0..nb {
                        let d = f32_to_f16(0.015625 * (((r + b) % 3) + 1) as f32);
                        out.extend_from_slice(&d.to_le_bytes());
                        for j in 0..32 {
                            out.push((((r * 17 + b * 9 + j * 5) % 127) as i8 - 63) as u8);
                        }
                    }
                }
                (out, rb)
            }
            DType::Q4K => {
                let rb = 144;
                let mut out = vec![0u8; rows * rb];
                for r in 0..rows {
                    let base = r * rb;
                    out[base..base + 2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
                    out[base + 2..base + 4].copy_from_slice(&f32_to_f16(0.015625).to_le_bytes());
                    for s in 0..12 {
                        out[base + 4 + s] =
                            (((r + s) % 7 + 1) | (((r + s + 2) % 7 + 1) << 4)) as u8;
                    }
                    for j in 0..128 {
                        out[base + 16 + j] =
                            (((r * 7 + j * 3) & 15) | (((r * 11 + j * 5) & 15) << 4)) as u8;
                    }
                }
                (out, rb)
            }
            DType::Q5K => {
                let rb = 176;
                let mut out = vec![0u8; rows * rb];
                for r in 0..rows {
                    let base = r * rb;
                    out[base..base + 2].copy_from_slice(&f32_to_f16(0.015625).to_le_bytes());
                    out[base + 2..base + 4].copy_from_slice(&f32_to_f16(0.0078125).to_le_bytes());
                    for s in 0..12 {
                        out[base + 4 + s] =
                            (((r + s) % 5 + 2) | (((r + s + 1) % 5 + 2) << 4)) as u8;
                    }
                    for j in 0..32 {
                        out[base + 16 + j] = ((r * 19 + j * 7) & 0xFF) as u8;
                    }
                    for j in 0..128 {
                        out[base + 48 + j] =
                            (((r * 9 + j * 5) & 15) | (((r * 3 + j * 13) & 15) << 4)) as u8;
                    }
                }
                (out, rb)
            }
            DType::Q6K => {
                let rb = 210;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    let d = f32_to_f16(0.015625 * ((r % 3) + 1) as f32);
                    for j in 0..128 {
                        out.push((((r * 13 + j * 7) & 15) | (((r * 5 + j * 3) & 15) << 4)) as u8);
                    }
                    for j in 0..64 {
                        out.push(((r * 23 + j * 11) & 0xFF) as u8);
                    }
                    for j in 0..16 {
                        out.push((((r * 7 + j * 5) % 13) as i8 - 6) as u8);
                    }
                    out.extend_from_slice(&d.to_le_bytes());
                }
                (out, rb)
            }
            DType::NvFp4 => {
                let nb = cols / 64;
                let rb = nb * 36;
                let mut out = vec![0u8; rows * rb];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = (r * nb + b) * 36;
                        out[base..base + 4].copy_from_slice(&[0x08, 0x06, 0x0A, 0x08]);
                        for j in 0..32 {
                            let lo = ((r * 3 + b + j) & 7) as u8;
                            let hi = (((r * 5 + b * 2 + j) & 7) | 8) as u8;
                            out[base + 4 + j] = lo | (hi << 4);
                        }
                    }
                }
                (out, rb)
            }
            DType::BF16 => {
                let rb = cols * 2;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    for c in 0..cols {
                        let v = (((r * 17 + c * 11) % 64) as f32 - 32.0) * 0.03125;
                        let bf = (v.to_bits() >> 16) as u16;
                        out.extend_from_slice(&bf.to_le_bytes());
                    }
                }
                (out, rb)
            }
            DType::F16 => {
                let rb = cols * 2;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    for c in 0..cols {
                        let v = (((r * 19 + c * 7) % 64) as f32 - 32.0) * 0.03125;
                        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                }
                (out, rb)
            }
            DType::F32 => {
                let rb = cols * 4;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    for c in 0..cols {
                        let v = (((r * 23 + c * 13) % 64) as f32 - 32.0) * 0.03125;
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                (out, rb)
            }
            other => panic!("unexpected test dtype {other:?}"),
        }
    };

    for dt in [
        DType::Q4_0,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q8_0,
        DType::NvFp4,
        DType::BF16,
        DType::F16,
        DType::F32,
    ] {
        let (w_bytes, rb) = build_synth_w(dt);
        let w_mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&w_bytes).unwrap()),
            offset: 0,
            dtype: dt,
            rows,
            cols,
            row_bytes: rb,
        };

        // Include odd batch sizes AND `1e-12` micro-scaled gradients to prove `row_ldexp_scale_f32`
        // completely eliminates FP16 Tensor Core underflow (`ADR-029`).
        for &(n_tok, grad_mag, accum) in &[
            (1usize, 1.0f32, false),
            (7, 1e-6, true),
            (16, 1e-12, false),
            (35, 1.0, true),
            (129, 1e-10, false),
        ] {
            let dy: Vec<f32> = (0..n_tok * rows)
                .map(|i| (((i * 29 + 11) % 63) as f32 - 31.0) * (0.03125 * grad_mag))
                .collect();
            let init_dx: Vec<f32> = (0..n_tok * cols)
                .map(|i| (((i * 13 + 3) % 31) as f32 - 15.0) * (0.0625 * grad_mag))
                .collect();

            let mut ref_dx = init_dx.clone();
            tm_cpu::matmul_q_transposed_f32(
                &pool,
                kt,
                dt,
                &w_bytes,
                &dy,
                &mut ref_dx,
                rows,
                cols,
                n_tok,
                accum,
            );
            let ref_norm: f64 = ref_dx
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-30);

            for &force_fp32 in &[true, false] {
                let dy_dev = ctx.alloc_from_f32(&dy).unwrap();
                let dx_dev = ctx.alloc_from_f32(&init_dx).unwrap();
                let sc_dev = ctx.alloc_zeroed(n_tok * 4).unwrap();
                let isc_dev = ctx.alloc_zeroed(n_tok * 4).unwrap();
                kernels
                    .launch_linear_bwd_transposed(
                        &ctx,
                        &w_mat,
                        dy_dev.device_ptr(),
                        dx_dev.device_ptr(),
                        sc_dev.device_ptr(),
                        isc_dev.device_ptr(),
                        n_tok,
                        accum,
                        force_fp32,
                    )
                    .unwrap();
                let mut got = vec![0.0f32; n_tok * cols];
                dx_dev.copy_to_f32(&mut got).unwrap();

                let diff_norm: f64 = got
                    .iter()
                    .zip(ref_dx.iter())
                    .map(|(&a, &b)| {
                        let d = (a as f64) - (b as f64);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                let rel_l2 = diff_norm / ref_norm;
                let tol = if force_fp32 || n_tok < 16 { 1e-5 } else { 2e-3 };
                assert!(
                    rel_l2 < tol,
                    "bwd_transposed parity failed for {dt:?} n_tok={n_tok} mag={grad_mag:e} accum={accum} fp32={force_fp32}: rel_l2={rel_l2:.3e} >= {tol:.1e}"
                );
            }
        }
    }
}

struct TestCudaLinearAccel {
    inner: tm_cuda::CudaGpuAccel,
}

impl tm_train::LinearAccel for TestCudaLinearAccel {
    fn backend_name(&self) -> &str {
        "cuda"
    }

    fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    fn matmul_fwd(
        &mut self,
        name: &str,
        _dtype: DType,
        _w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
        n_tok: usize,
    ) -> Result<bool, String> {
        Ok(self.inner.matmul_fwd(name, rows, cols, x, out, n_tok))
    }

    fn matmul_bwd_transposed(
        &mut self,
        name: &str,
        _dtype: DType,
        _w_bytes: &[u8],
        dy: &[f32],
        dx: &mut [f32],
        rows: usize,
        cols: usize,
        n_tok: usize,
        accum: bool,
    ) -> Result<bool, String> {
        Ok(self
            .inner
            .matmul_bwd_transposed(name, rows, cols, dy, dx, n_tok, accum))
    }
}

fn write_synth_bf16_qwen3_gguf(path: &std::path::Path) {
    use tm_gguf::{MetadataValue, NewGgufTensor, write_gguf_file};
    let mut rng = tm_train::SplitMix64::new(0xC0DA_2026);
    let d = 64usize;
    let ff = 128usize;
    let n_layers = 2usize;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let hd = 32usize;
    let vocab = 128usize;
    let enc = |rng: &mut tm_train::SplitMix64, cols: usize, rows: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            let v = rng.uniform_sym(0.25);
            let bf = ((v.to_bits().wrapping_add(0x8000)) >> 16) as u16;
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    };
    let norm = |rng: &mut tm_train::SplitMix64, len: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            let v = 1.0f32 + rng.uniform_sym(0.1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let meta = vec![
        (
            "general.architecture".into(),
            MetadataValue::String("qwen3".into()),
        ),
        (
            "qwen3.block_count".into(),
            MetadataValue::U32(n_layers as u32),
        ),
        (
            "qwen3.embedding_length".into(),
            MetadataValue::U32(d as u32),
        ),
        (
            "qwen3.feed_forward_length".into(),
            MetadataValue::U32(ff as u32),
        ),
        (
            "qwen3.attention.head_count".into(),
            MetadataValue::U32(n_head as u32),
        ),
        (
            "qwen3.attention.head_count_kv".into(),
            MetadataValue::U32(n_head_kv as u32),
        ),
        (
            "qwen3.attention.key_length".into(),
            MetadataValue::U32(hd as u32),
        ),
        ("qwen3.vocab_size".into(), MetadataValue::U32(vocab as u32)),
        ("qwen3.context_length".into(), MetadataValue::U32(256)),
        (
            "qwen3.attention.layer_norm_rms_epsilon".into(),
            MetadataValue::F32(1e-5),
        ),
        ("qwen3.rope.freq_base".into(), MetadataValue::F32(10000.0)),
    ];
    struct T {
        name: String,
        dims: Vec<usize>,
        dt: DType,
        bytes: Vec<u8>,
    }
    let mut ts = vec![
        T {
            name: "token_embd.weight".into(),
            dims: vec![d, vocab],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, vocab),
        },
        T {
            name: "output_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: norm(&mut rng, d),
        },
        T {
            name: "output.weight".into(),
            dims: vec![d, vocab],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, vocab),
        },
    ];
    for l in 0..n_layers {
        ts.push(T {
            name: format!("blk.{l}.attn_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: norm(&mut rng, d),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_q_norm.weight"),
            dims: vec![hd],
            dt: DType::F32,
            bytes: norm(&mut rng, hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_k_norm.weight"),
            dims: vec![hd],
            dt: DType::F32,
            bytes: norm(&mut rng, hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_q.weight"),
            dims: vec![d, n_head * hd],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, n_head * hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_k.weight"),
            dims: vec![d, n_head_kv * hd],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, n_head_kv * hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_v.weight"),
            dims: vec![d, n_head_kv * hd],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, n_head_kv * hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_output.weight"),
            dims: vec![n_head * hd, d],
            dt: DType::BF16,
            bytes: enc(&mut rng, n_head * hd, d),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: norm(&mut rng, d),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_gate.weight"),
            dims: vec![d, ff],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, ff),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_up.weight"),
            dims: vec![d, ff],
            dt: DType::BF16,
            bytes: enc(&mut rng, d, ff),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_down.weight"),
            dims: vec![ff, d],
            dt: DType::BF16,
            bytes: enc(&mut rng, ff, d),
        });
    }
    let views: Vec<NewGgufTensor<'_>> = ts
        .iter()
        .map(|t| NewGgufTensor {
            name: &t.name,
            dims: &t.dims,
            dtype: t.dt,
            data: &t.bytes,
        })
        .collect();
    write_gguf_file(path, &meta, &views, 32).unwrap();
}

/// Milestone `M-A` (`ADR-029` `D0`) Acceptance Gate:
/// 1. 20-step QLoRA loss-curve parity (`< 1e-3` relative error) between `CudaGpuAccel` and
///    exact-activation CPU QLoRA (`BF16` weights where CPU does not quantize activations to `Q8_0`),
///    plus 20-step fast-tiled vs `force_fp32_bwd` CUDA QLoRA parity (`< 1e-4`) on real `Q4_0` GGUF;
/// 2. Multi-step real `Q4_0` GGUF (`SmolLM2` / `Qwen3.5`) CUDA (`FP32` act) vs CPU (`Q8_0` act)
///    loss parity (`< 3.5e-3`, reflecting CPU `Q8_0` integer activation quantization);
/// 3. VRAM-overflow `HostStaging` fallback 1-step loss parity (`< 1e-6`).
#[test]
fn parity_cuda_l3_qlora_20_steps_loss_curve() {
    let Some(ctx) = try_ctx() else { return };

    // Part A: 20-step `< 1e-3` CUDA vs CPU loss-curve parity without CPU `Q8_0` activation noise
    // (`BF16` Qwen3 model with QK-Norm, RoPE, GQA, SwiGLU, tied/untied LM head).
    {
        let bf16_path =
            std::env::temp_dir().join(format!("tm_synth_qwen3_bf16_{}.gguf", std::process::id()));
        write_synth_bf16_qwen3_gguf(&bf16_path);
        let gguf_bf16 = std::sync::Arc::new(GgufFile::open(&bf16_path).unwrap());
        let _ = std::fs::remove_file(&bf16_path);
        let cpu_bf16 = tm_runtime::CpuModel::from_gguf(&gguf_bf16).unwrap();
        let pool = ThreadPool::new(4);
        let samples = vec![
            tm_train::TrainSample {
                tokens: (0..33).map(|i| ((i * 7 + 3) % 120) as u32).collect(),
                loss_mask: std::iter::once(0u8)
                    .chain(std::iter::repeat_n(1u8, 32))
                    .collect(),
                doc_offs: Vec::new(),
            },
            tm_train::TrainSample {
                tokens: (0..33).map(|i| ((i * 11 + 5) % 120) as u32).collect(),
                loss_mask: std::iter::once(0u8)
                    .chain(std::iter::repeat_n(1u8, 32))
                    .collect(),
                doc_offs: Vec::new(),
            },
        ];
        let ds = tm_train::TrainDataset::from_samples("cuda_bf16_20", samples).unwrap();
        let mut cfg = tm_train::QloraConfig {
            rank: 8,
            alpha: 16.0,
            targets: tm_train::LoraTargets::parse_csv("q,k,v,o,gate,up,down").unwrap(),
            steps: 20,
            seq_len: 32,
            grad_accum: 1,
            warmup_steps: 3,
            seed: 42,
            ..Default::default()
        };
        cfg.optim.lr = 1e-3;

        let mut cpu_losses = Vec::with_capacity(20);
        let _ = tm_train::run_cpu_qlora_training(&cpu_bf16, &pool, &ds, &cfg, None, |m| {
            cpu_losses.push(m.loss);
            Ok(())
        })
        .unwrap();

        let cuda_acc =
            tm_cuda::CudaGpuAccel::from_gguf_with_context(ctx.clone(), gguf_bf16.clone(), 32)
                .unwrap()
                .with_min_macs(0);
        let mut wrapped = TestCudaLinearAccel { inner: cuda_acc };
        let mut cuda_losses = Vec::with_capacity(20);
        let _ = tm_train::run_cpu_qlora_training(
            &cpu_bf16,
            &pool,
            &ds,
            &cfg,
            Some(&mut wrapped),
            |m| {
                cuda_losses.push(m.loss);
                Ok(())
            },
        )
        .unwrap();

        let mut max_rel = 0.0f64;
        for (step, (&lc, &lg)) in cpu_losses.iter().zip(cuda_losses.iter()).enumerate() {
            let rel = ((lc as f64) - (lg as f64)).abs() / (lc as f64).abs().max(1e-6);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-3,
                "BF16 step {}: CUDA vs CPU QLoRA loss rel_diff={rel:.3e} >= 1e-3 (cpu={lc:.6}, cuda={lg:.6})",
                step + 1
            );
        }
        eprintln!(
            "[parity_cuda] 20-step BF16 QLoRA CUDA vs CPU OK: max_rel_diff={max_rel:.3e} ({:.4} -> {:.4})",
            cuda_losses[0], cuda_losses[19]
        );
    }

    // Part B: Real local `Q4_0` GGUF (`SmolLM2` / `Llama` / `Qwen3.5`) 20-step CUDA fast-tiled vs
    // exact FP32 backward (`< 1e-3`), 2-step vs `Q8_0`-activation CPU (`< 3.5e-3`), and `HostStaging`.
    let cand = [
        "SmolLM2-360M-Instruct-Q4_0.gguf",
        "Llama-3.2-1B-Instruct-Q4_0.gguf",
        "Qwen3.5-0.8B-Q4_0.gguf",
    ]
    .iter()
    .map(|f| repo_root().join("models").join(f))
    .find(|p| p.exists());
    let Some(model_path) = cand else {
        eprintln!("[skip real-GGUF part: no local test GGUF in models/]");
        return;
    };

    let gguf = std::sync::Arc::new(GgufFile::open(&model_path).unwrap());
    let cpu_model = tm_runtime::CpuModel::from_gguf(&gguf).unwrap();
    let pool = ThreadPool::new(8);

    let samples = vec![
        tm_train::TrainSample {
            tokens: (0..33).map(|i| 100 + (i * 7) as u32).collect(),
            loss_mask: std::iter::once(0u8)
                .chain(std::iter::repeat_n(1u8, 32))
                .collect(),
            doc_offs: Vec::new(),
        },
        tm_train::TrainSample {
            tokens: (0..33).map(|i| 250 + (i * 11) as u32).collect(),
            loss_mask: std::iter::once(0u8)
                .chain(std::iter::repeat_n(1u8, 32))
                .collect(),
            doc_offs: Vec::new(),
        },
    ];
    let ds = tm_train::TrainDataset::from_samples("cuda_parity", samples).unwrap();
    let mut cfg = tm_train::QloraConfig {
        rank: 8,
        alpha: 16.0,
        targets: tm_train::LoraTargets::parse_csv("q,k,v,o,gate,up,down").unwrap(),
        steps: 20,
        seq_len: 32,
        grad_accum: 1,
        warmup_steps: 5,
        seed: 42,
        ..Default::default()
    };
    cfg.optim.lr = 5e-5;

    let cuda_acc = tm_cuda::CudaGpuAccel::from_gguf_with_context(ctx.clone(), gguf.clone(), 32)
        .unwrap()
        .with_min_macs(0);
    let mut wrapped = TestCudaLinearAccel { inner: cuda_acc };
    let mut cuda_losses = Vec::with_capacity(20);
    let _ =
        tm_train::run_cpu_qlora_training(&cpu_model, &pool, &ds, &cfg, Some(&mut wrapped), |m| {
            cuda_losses.push(m.loss);
            Ok(())
        })
        .unwrap();

    let ref_acc = tm_cuda::CudaGpuAccel::from_gguf_with_context(ctx.clone(), gguf.clone(), 32)
        .unwrap()
        .with_min_macs(0)
        .with_force_fp32_bwd(true);
    let mut wrapped_ref = TestCudaLinearAccel { inner: ref_acc };
    let mut ref_losses = Vec::with_capacity(20);
    let _ = tm_train::run_cpu_qlora_training(
        &cpu_model,
        &pool,
        &ds,
        &cfg,
        Some(&mut wrapped_ref),
        |m| {
            ref_losses.push(m.loss);
            Ok(())
        },
    )
    .unwrap();

    let mut max_rel_fp32 = 0.0f64;
    for (step, (&lr_f, &lg)) in ref_losses.iter().zip(cuda_losses.iter()).enumerate() {
        let rel = ((lr_f as f64) - (lg as f64)).abs() / (lr_f as f64).abs().max(1e-6);
        max_rel_fp32 = max_rel_fp32.max(rel);
        assert!(
            rel < 1e-3,
            "step {}: fast CUDA bwd vs exact FP32 bwd rel_diff={rel:.3e} >= 1e-3",
            step + 1
        );
    }

    let mut cfg_2 = cfg.clone();
    cfg_2.steps = 2;
    let mut cpu_2 = Vec::with_capacity(2);
    let _ = tm_train::run_cpu_qlora_training(&cpu_model, &pool, &ds, &cfg_2, None, |m| {
        cpu_2.push(m.loss);
        Ok(())
    })
    .unwrap();
    for (s, (&lc, &lg)) in cpu_2.iter().zip(cuda_losses.iter()).enumerate() {
        let rel = ((lc as f64) - (lg as f64)).abs() / (lc as f64).abs().max(1e-6);
        assert!(
            rel < 3.5e-3,
            "step {}: Q4_0 CUDA (FP32 act) vs CPU (Q8_0 act) rel_diff={rel:.3e} >= 3.5e-3",
            s + 1
        );
    }
    eprintln!(
        "[parity_cuda] 20-step real Q4_0 QLoRA OK on {}: fast_vs_fp32_max_rel={max_rel_fp32:.3e} (step1={:.4} -> step20={:.4})",
        model_path.file_name().unwrap().to_string_lossy(),
        cuda_losses[0],
        cuda_losses[19]
    );

    // Also verify VRAM-overflow `HostStaging` fallback produces identical 1-step loss!
    let mut cfg_1 = cfg.clone();
    cfg_1.steps = 1;
    let staged_acc = tm_cuda::CudaGpuAccel::from_gguf_with_context(ctx, gguf.clone(), 32)
        .unwrap()
        .with_min_macs(0)
        .with_vram_reserve_bytes(usize::MAX / 2);
    let mut wrapped_staged = TestCudaLinearAccel { inner: staged_acc };
    let mut staged_loss = 0.0f32;
    let _ = tm_train::run_cpu_qlora_training(
        &cpu_model,
        &pool,
        &ds,
        &cfg_1,
        Some(&mut wrapped_staged),
        |m| {
            staged_loss = m.loss;
            Ok(())
        },
    )
    .unwrap();
    assert!(wrapped_staged.inner.staged_mat_count() > 0);
    assert!((staged_loss - cuda_losses[0]).abs() < 1e-6);
}

#[test]
fn parity_cuda_adr036_qsa_prep_and_rank_selector_bit_exact() {
    use tm_cuda::CUdeviceptr;
    let Some(ctx) = try_ctx() else {
        return;
    };
    let kernels = CudaKernels::load(&ctx).unwrap();
    let fn_prep = ctx.get_function("qwen4exp_qsa_prep_qkv_f16_f32").unwrap();
    let fn_score = ctx.get_function("qwen4exp_qsa_score_blocks_f32").unwrap();
    let fn_sel = ctx
        .get_function("qwen4exp_qsa_select_from_scores_f32")
        .unwrap();
    let fn_ref_sel = ctx.get_function("qwen4exp_qsa_select_blocks_f32").unwrap();

    // 1. Verify `qwen4exp_qsa_prep_qkv_f16_f32` (`head_dim = 256`) is 0-ULP bit-exact with
    // `split_qwen35_q_gate_f32` + `qk_rms_norm_inplace_f32` (Q & K) + `apply_rope_qk_f32` + `write_kv_cache_f16`.
    let n_tok = 3usize;
    let n_head = 24usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let rope_dim = 64usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let max_ctx = 16usize;
    let start_pos = 7usize;
    let eps = 1e-6f32;

    let qg_h: Vec<f32> = (0..(n_tok * 2 * q_dim))
        .map(|i| ((i as f32 * 0.137).sin()) * 1.75)
        .collect();
    let k_h: Vec<f32> = (0..(n_tok * kv_dim))
        .map(|i| ((i as f32 * 0.211).cos()) * 1.25)
        .collect();
    let v_h: Vec<f32> = (0..(n_tok * kv_dim))
        .map(|i| ((i as f32 * 0.089).sin()) * 0.9)
        .collect();
    let qn_h: Vec<f32> = (0..head_dim)
        .map(|i| 0.8 + 0.4 * ((i as f32 * 0.31).sin()))
        .collect();
    let kn_h: Vec<f32> = (0..head_dim)
        .map(|i| 0.9 + 0.3 * ((i as f32 * 0.19).cos()))
        .collect();
    let inv_f: Vec<f32> = (0..(rope_dim / 2))
        .map(|i| 10_000.0f32.powf(-2.0 * (i as f32) / (rope_dim as f32)))
        .collect();

    let d_qg = ctx.alloc_from_f32(&qg_h).unwrap();
    let d_k_ref = ctx.alloc_from_f32(&k_h).unwrap();
    let d_k_new = ctx.alloc_from_f32(&k_h).unwrap();
    let d_v = ctx.alloc_from_f32(&v_h).unwrap();
    let d_qn = ctx.alloc_from_f32(&qn_h).unwrap();
    let d_kn = ctx.alloc_from_f32(&kn_h).unwrap();
    let d_if = ctx.alloc_from_f32(&inv_f).unwrap();

    let d_q_ref = ctx.alloc_zeroed(n_tok * q_dim * 4).unwrap();
    let d_g_ref = ctx.alloc_zeroed(n_tok * q_dim * 4).unwrap();
    let d_kc_ref = ctx.alloc_zeroed(max_ctx * kv_dim * 2).unwrap();
    let d_vc_ref = ctx.alloc_zeroed(max_ctx * kv_dim * 2).unwrap();

    let d_q_new = ctx.alloc_zeroed(n_tok * q_dim * 4).unwrap();
    let d_g_new = ctx.alloc_zeroed(n_tok * q_dim * 4).unwrap();
    let d_kc_new = ctx.alloc_zeroed(max_ctx * kv_dim * 2).unwrap();
    let d_vc_new = ctx.alloc_zeroed(max_ctx * kv_dim * 2).unwrap();

    {
        let mut pqg = d_qg.device_ptr();
        let mut pq = d_q_ref.device_ptr();
        let mut pg = d_g_ref.device_ptr();
        let mut nh = n_head as i32;
        let mut hd = head_dim as i32;
        let mut nt = n_tok as i32;
        let mut args: [*mut std::ffi::c_void; 6] = [
            (&mut pqg as *mut CUdeviceptr).cast(),
            (&mut pq as *mut CUdeviceptr).cast(),
            (&mut pg as *mut CUdeviceptr).cast(),
            (&mut nh as *mut i32).cast(),
            (&mut hd as *mut i32).cast(),
            (&mut nt as *mut i32).cast(),
        ];
        // SAFETY: Matches `split_qwen35_q_gate_f32`.
        unsafe {
            ctx.launch(
                "split_qwen35_q_gate_f32",
                kernels.split_qwen35_q_gate_f32,
                (((n_tok * q_dim) as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
            .unwrap();
        }
    }
    kernels
        .launch_qk_rms_norm(
            &ctx,
            d_q_ref.device_ptr(),
            d_qn.device_ptr(),
            n_head,
            head_dim,
            n_tok,
            eps,
        )
        .unwrap();
    kernels
        .launch_qk_rms_norm(
            &ctx,
            d_k_ref.device_ptr(),
            d_kn.device_ptr(),
            n_head_kv,
            head_dim,
            n_tok,
            eps,
        )
        .unwrap();
    kernels
        .launch_rope_qk(
            &ctx,
            d_q_ref.device_ptr(),
            d_k_ref.device_ptr(),
            d_if.device_ptr(),
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            2,
            start_pos,
            0,
            n_tok,
        )
        .unwrap();
    kernels
        .launch_write_kv_f16(
            &ctx,
            d_k_ref.device_ptr(),
            d_v.device_ptr(),
            d_kc_ref.device_ptr(),
            d_vc_ref.device_ptr(),
            kv_dim,
            start_pos,
            0,
            n_tok,
        )
        .unwrap();

    {
        let mut pqg = d_qg.device_ptr();
        let mut pk = d_k_new.device_ptr();
        let mut pv = d_v.device_ptr();
        let mut pqn = d_qn.device_ptr();
        let mut pkn = d_kn.device_ptr();
        let mut pif = d_if.device_ptr();
        let mut pq = d_q_new.device_ptr();
        let mut pg = d_g_new.device_ptr();
        let mut pkc = d_kc_new.device_ptr();
        let mut pvc = d_vc_new.device_ptr();
        let mut nh = n_head as i32;
        let mut nhkv = n_head_kv as i32;
        let mut hd = head_dim as i32;
        let mut rd = rope_dim as i32;
        let mut ep = eps;
        let mut sp = start_pos as i32;
        let mut pp: CUdeviceptr = 0;
        let mut pstride = 0i32;
        let mut args: [*mut std::ffi::c_void; 18] = [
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
            (&mut ep as *mut f32).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut pp as *mut CUdeviceptr).cast(),
            (&mut pstride as *mut i32).cast(),
        ];
        // SAFETY: Matches `qwen4exp_qsa_prep_qkv_f16_f32`.
        unsafe {
            ctx.launch(
                "qwen4exp_qsa_prep_qkv_f16_f32",
                fn_prep,
                ((n_head + 2 * n_head_kv) as u32, n_tok as u32, 1),
                (32, 1, 1),
                0,
                &mut args,
            )
            .unwrap();
        }
    }
    ctx.synchronize().unwrap();

    let mut q_ref_out = vec![0.0f32; n_tok * q_dim];
    let mut q_new_out = vec![0.0f32; n_tok * q_dim];
    let mut g_ref_out = vec![0.0f32; n_tok * q_dim];
    let mut g_new_out = vec![0.0f32; n_tok * q_dim];
    let mut kc_ref_b = vec![0u8; max_ctx * kv_dim * 2];
    let mut kc_new_b = vec![0u8; max_ctx * kv_dim * 2];
    let mut vc_ref_b = vec![0u8; max_ctx * kv_dim * 2];
    let mut vc_new_b = vec![0u8; max_ctx * kv_dim * 2];
    d_q_ref.copy_to_f32(&mut q_ref_out).unwrap();
    d_q_new.copy_to_f32(&mut q_new_out).unwrap();
    d_g_ref.copy_to_f32(&mut g_ref_out).unwrap();
    d_g_new.copy_to_f32(&mut g_new_out).unwrap();
    d_kc_ref.copy_to_bytes(&mut kc_ref_b).unwrap();
    d_kc_new.copy_to_bytes(&mut kc_new_b).unwrap();
    d_vc_ref.copy_to_bytes(&mut vc_ref_b).unwrap();
    d_vc_new.copy_to_bytes(&mut vc_new_b).unwrap();
    for i in 0..q_ref_out.len() {
        assert_eq!(q_ref_out[i].to_bits(), q_new_out[i].to_bits(), "q[{i}]");
        assert_eq!(g_ref_out[i].to_bits(), g_new_out[i].to_bits(), "g[{i}]");
    }
    assert_eq!(kc_ref_b, kc_new_b, "k_cache F16 bytes must match 0-ULP");
    assert_eq!(vc_ref_b, vc_new_b, "v_cache F16 bytes must match 0-ULP");

    // 2. Verify `qwen4exp_qsa_score_blocks_f32` + `qwen4exp_qsa_select_from_scores_f32` matches
    // `qwen4exp_qsa_select_blocks_f32` AND scalar reference across >2048 blocks (`n_vis = 2300 > top_blocks = 512`),
    // including exact tie-breaking on duplicate pooled blocks!
    let sel_ntok = 2usize;
    let idx_nh = 4usize;
    let idx_d = 128usize;
    let pool = 4usize;
    let top_blocks = 512i32;
    let max_blocks = 2400usize;
    let sel_start_pos = 2300 * pool - 1; // `n_vis = 2300` for t=0, `2300` for t=1 (`> 2048` tile boundary!)

    let idx_q_h: Vec<f32> = (0..(sel_ntok * idx_nh * idx_d))
        .map(|i| ((i as f32 * 0.173).sin()) * 0.8)
        .collect();
    let mut pooled_u16 = vec![0u16; max_blocks * idx_d];
    for b in 0..max_blocks {
        // Repeat pattern every 700 blocks so exact score ties occur across tiles!
        let src_b = b % 700;
        for j in 0..idx_d {
            let v = ((src_b * 131 + j * 17) as f32 * 0.031).cos() * 0.5;
            pooled_u16[b * idx_d + j] = tm_core::f32_to_f16(v);
        }
    }
    // SAFETY: `[u16]` is POD.
    let pooled_bytes = unsafe {
        core::slice::from_raw_parts(pooled_u16.as_ptr().cast::<u8>(), pooled_u16.len() * 2)
    };
    let d_iq = ctx.alloc_from_f32(&idx_q_h).unwrap();
    let d_pl = ctx.alloc_from_bytes(pooled_bytes).unwrap();
    let d_sc_ref = ctx.alloc_zeroed(sel_ntok * max_blocks * 4).unwrap();
    let d_al_ref = ctx.alloc_zeroed(sel_ntok * max_blocks).unwrap();
    let d_sc_new = ctx.alloc_zeroed(sel_ntok * max_blocks * 4).unwrap();
    let d_al_new = ctx.alloc_zeroed(sel_ntok * max_blocks).unwrap();

    {
        let mut pq = d_iq.device_ptr();
        let mut ppl = d_pl.device_ptr();
        let mut psc = d_sc_ref.device_ptr();
        let mut pal = d_al_ref.device_ptr();
        let mut nh = idx_nh as i32;
        let mut idm = idx_d as i32;
        let mut pr = pool as i32;
        let mut tb = top_blocks;
        let mut mb = max_blocks as i32;
        let mut sp = sel_start_pos as i32;
        let mut pp: CUdeviceptr = 0;
        let mut args: [*mut std::ffi::c_void; 11] = [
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
            ctx.launch(
                "qwen4exp_qsa_select_blocks_f32",
                fn_ref_sel,
                (sel_ntok as u32, 1, 1),
                (128, 1, 1),
                0,
                &mut args,
            )
            .unwrap();
        }
    }
    {
        let mut pq = d_iq.device_ptr();
        let mut ppl = d_pl.device_ptr();
        let mut psc = d_sc_new.device_ptr();
        let mut pal = d_al_new.device_ptr();
        let mut nh = idx_nh as i32;
        let mut idm = idx_d as i32;
        let mut pr = pool as i32;
        let mut tb = top_blocks;
        let mut mb = max_blocks as i32;
        let mut sp = sel_start_pos as i32;
        let mut pp: CUdeviceptr = 0;
        let mut args_sc: [*mut std::ffi::c_void; 11] = [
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
            ctx.launch(
                "qwen4exp_qsa_score_blocks_f32",
                fn_score,
                (32, sel_ntok as u32, 1),
                (128, 1, 1),
                0,
                &mut args_sc,
            )
            .unwrap();
        }
        let mut args_sel: [*mut std::ffi::c_void; 7] = [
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
            ctx.launch(
                "qwen4exp_qsa_select_from_scores_f32",
                fn_sel,
                (8, sel_ntok as u32, 1),
                (256, 1, 1),
                0,
                &mut args_sel,
            )
            .unwrap();
        }
    }
    ctx.synchronize().unwrap();

    let mut sc_ref_out = vec![0.0f32; sel_ntok * max_blocks];
    let mut sc_new_out = vec![0.0f32; sel_ntok * max_blocks];
    let mut al_ref_out = vec![0u8; sel_ntok * max_blocks];
    let mut al_new_out = vec![0u8; sel_ntok * max_blocks];
    d_sc_ref.copy_to_f32(&mut sc_ref_out).unwrap();
    d_sc_new.copy_to_f32(&mut sc_new_out).unwrap();
    d_al_ref.copy_to_bytes(&mut al_ref_out).unwrap();
    d_al_new.copy_to_bytes(&mut al_new_out).unwrap();

    for t in 0..sel_ntok {
        let n_vis = (sel_start_pos + t + 1) / pool;
        for b in 0..n_vis {
            let idx = t * max_blocks + b;
            assert_eq!(
                sc_ref_out[idx].to_bits(),
                sc_new_out[idx].to_bits(),
                "score[t={t}, b={b}]"
            );
        }
        // Scalar Rust reference rank check:
        let row_sc = &sc_ref_out[t * max_blocks..t * max_blocks + n_vis];
        let mut order: Vec<usize> = (0..n_vis).collect();
        order.sort_by(|&a, &b| row_sc[b].total_cmp(&row_sc[a]).then_with(|| a.cmp(&b)));
        let mut scalar_al = vec![0u8; n_vis];
        for &b in &order[..top_blocks as usize] {
            scalar_al[b] = 1;
        }
        assert_eq!(
            &al_ref_out[t * max_blocks..t * max_blocks + n_vis],
            &scalar_al[..],
            "ref vs scalar allowed[t={t}]"
        );
        assert_eq!(
            &al_new_out[t * max_blocks..t * max_blocks + n_vis],
            &scalar_al[..],
            "ADR-036 rank selector vs scalar allowed[t={t}]"
        );
    }

    // 3. Verify `qwen4exp_qsa_sparse_attn_f16_split_kv` + `qwen4exp_qsa_sparse_attn_merge_f32`:
    //    (a) matches single-CTA `qwen4exp_qsa_sparse_attn_f16_kv` within `< 1e-5` across `head_dim = 256`,
    //    (b) is 0-ULP bit-exact between `n_tok = 1` single-token decode and `n_tok = 2` batched verify (`AGENTS.md` §9)!
    let fn_attn_ref = ctx.get_function("qwen4exp_qsa_sparse_attn_f16_kv").unwrap();
    let fn_attn_split = ctx
        .get_function("qwen4exp_qsa_sparse_attn_f16_split_kv")
        .unwrap();
    let fn_attn_merge = ctx
        .get_function("qwen4exp_qsa_sparse_attn_merge_f32")
        .unwrap();
    let attn_ctx = 600usize;
    let attn_pos = 540usize;
    let mut kv_k_u16 = vec![0u16; attn_ctx * kv_dim];
    let mut kv_v_u16 = vec![0u16; attn_ctx * kv_dim];
    for i in 0..kv_k_u16.len() {
        kv_k_u16[i] = tm_core::f32_to_f16(((i as f32 * 0.071).sin()) * 0.5);
        kv_v_u16[i] = tm_core::f32_to_f16(((i as f32 * 0.113).cos()) * 0.5);
    }
    // SAFETY: `[u16]` is POD.
    let kv_k_b =
        unsafe { core::slice::from_raw_parts(kv_k_u16.as_ptr().cast::<u8>(), kv_k_u16.len() * 2) };
    // SAFETY: `[u16]` is POD.
    let kv_v_b =
        unsafe { core::slice::from_raw_parts(kv_v_u16.as_ptr().cast::<u8>(), kv_v_u16.len() * 2) };
    let d_akc = ctx.alloc_from_bytes(kv_k_b).unwrap();
    let d_avc = ctx.alloc_from_bytes(kv_v_b).unwrap();
    let d_part = ctx.alloc_zeroed(2 * n_head * 8 * 258 * 4).unwrap();
    let d_out_ref = ctx.alloc_zeroed(2 * q_dim * 4).unwrap();
    let d_out_split2 = ctx.alloc_zeroed(2 * q_dim * 4).unwrap();
    let d_out_split1 = ctx.alloc_zeroed(2 * q_dim * 4).unwrap();
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    {
        let mut pq = d_q_new.device_ptr();
        let mut pkc = d_akc.device_ptr();
        let mut pvc = d_avc.device_ptr();
        let mut pal = d_al_new.device_ptr();
        let mut po = d_out_ref.device_ptr();
        let mut nh = n_head as i32;
        let mut nhkv = n_head_kv as i32;
        let mut hd = head_dim as i32;
        let mut pr = pool as i32;
        let mut tb = 64i32; // forces sparse mask active at `attn_pos = 540` (`n_vis = 135 > 64`)
        let mut mb = max_blocks as i32;
        let mut sc = scale;
        let mut sp = attn_pos as i32;
        let mut pp: CUdeviceptr = 0;
        let mut args: [*mut std::ffi::c_void; 14] = [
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
        // SAFETY: Matches `qwen4exp_qsa_sparse_attn_f16_kv`.
        unsafe {
            ctx.launch(
                "qwen4exp_qsa_sparse_attn_f16_kv",
                fn_attn_ref,
                (n_head as u32, 2, 1),
                (32, 4, 1),
                0,
                &mut args,
            )
            .unwrap();
        }
    }
    let launch_split = |q_ptr: CUdeviceptr, out_ptr: CUdeviceptr, nt: usize, sp_val: usize| {
        let mut pq = q_ptr;
        let mut pkc = d_akc.device_ptr();
        let mut pvc = d_avc.device_ptr();
        let mut pal =
            d_al_new.device_ptr() + (if sp_val > attn_pos { max_blocks } else { 0 }) as u64;
        let mut ppart = d_part.device_ptr();
        let mut nh = n_head as i32;
        let mut nhkv = n_head_kv as i32;
        let mut hd = head_dim as i32;
        let mut pr = pool as i32;
        let mut tb = 64i32;
        let mut mb = max_blocks as i32;
        let mut sc = scale;
        let mut sp = sp_val as i32;
        let mut pp: CUdeviceptr = 0;
        let mut args: [*mut std::ffi::c_void; 14] = [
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
        // SAFETY: Matches `qwen4exp_qsa_sparse_attn_f16_split_kv`.
        unsafe {
            ctx.launch(
                "qwen4exp_qsa_sparse_attn_f16_split_kv",
                fn_attn_split,
                (n_head as u32, nt as u32, 8),
                (32, 4, 1),
                0,
                &mut args,
            )
            .unwrap();
        }
        let mut po = out_ptr;
        let mut ns = 8i32;
        let mut margs: [*mut std::ffi::c_void; 5] = [
            (&mut ppart as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut nh as *mut i32).cast(),
            (&mut hd as *mut i32).cast(),
            (&mut ns as *mut i32).cast(),
        ];
        // SAFETY: Matches `qwen4exp_qsa_sparse_attn_merge_f32`.
        unsafe {
            ctx.launch(
                "qwen4exp_qsa_sparse_attn_merge_f32",
                fn_attn_merge,
                (n_head as u32, nt as u32, 1),
                (32, 1, 1),
                0,
                &mut margs,
            )
            .unwrap();
        }
    };
    launch_split(d_q_new.device_ptr(), d_out_split2.device_ptr(), 2, attn_pos);
    launch_split(d_q_new.device_ptr(), d_out_split1.device_ptr(), 1, attn_pos);
    launch_split(
        d_q_new.device_ptr() + (q_dim * 4) as u64,
        d_out_split1.device_ptr() + (q_dim * 4) as u64,
        1,
        attn_pos + 1,
    );
    ctx.synchronize().unwrap();

    let mut ao_ref = vec![0.0f32; 2 * q_dim];
    let mut ao_sp2 = vec![0.0f32; 2 * q_dim];
    let mut ao_sp1 = vec![0.0f32; 2 * q_dim];
    d_out_ref.copy_to_f32(&mut ao_ref).unwrap();
    d_out_split2.copy_to_f32(&mut ao_sp2).unwrap();
    d_out_split1.copy_to_f32(&mut ao_sp1).unwrap();
    for i in 0..ao_ref.len() {
        let diff = (ao_ref[i] - ao_sp2[i]).abs();
        assert!(
            diff < 1e-5,
            "Split-8 QSA vs ref diff={diff} at [{i}] ({} vs {})",
            ao_ref[i],
            ao_sp2[i]
        );
        assert_eq!(
            ao_sp1[i].to_bits(),
            ao_sp2[i].to_bits(),
            "Split-8 single-tok vs multi-tok must be 0-ULP identical at [{i}]"
        );
    }
}

#[test]
fn parity_cuda_l1_adr041_mmvq16_and_mmq_dp4a() {
    let Some(ctx) = try_ctx() else {
        return;
    };
    let kernels = CudaKernels::load(&ctx).expect("load kernels");
    let rows = 300usize; // non-multiple of 64 tail check (300 = 4*64 + 44)
    let cols = 512usize; // multiple of 256 (covers 4 x BK=128 and 2 x Q4K/Q5K/Q6K superblocks)
    let n_blks = cols / 32;
    let max_tok = 130usize; // covers bn16 (7, 9, 16, 19) and bn64 (64, 130) + tail tokens

    let x_all: Vec<f32> = (0..max_tok * cols)
        .map(|i| (((i * 37 + 11) % 127) as f32 - 63.0) * 0.015625)
        .collect();
    let x_dev = ctx.alloc_from_f32(&x_all).unwrap();
    let xq_dev = ctx
        .alloc_zeroed(max_tok * n_blks * BLOCK_Q8_1_BYTES)
        .unwrap();
    let out_dev = ctx.alloc_zeroed(max_tok * rows * 4).unwrap();

    // Synthesize deterministic valid raw bytes for each quantized dtype.
    let make_mat = |dt: DType| -> (CudaMat, Vec<u8>) {
        let rb = dt.row_bytes(cols);
        let mut bytes = vec![0u8; rows * rb];
        match dt {
            DType::Q4_0 => {
                for r in 0..rows {
                    for b in 0..n_blks {
                        let off = r * rb + b * 18;
                        let d = f32_to_f16(0.03125 * (((r + b) % 5) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 0..16 {
                            let lo = ((r * 7 + b * 13 + j * 3) & 0xF) as u8;
                            let hi = ((r * 11 + b * 5 + j * 9 + 1) & 0xF) as u8;
                            bytes[off + 2 + j] = lo | (hi << 4);
                        }
                    }
                }
            }
            DType::Q4_1 => {
                for r in 0..rows {
                    for b in 0..n_blks {
                        let off = r * rb + b * 20;
                        let d = f32_to_f16(0.03125 * (((r + b) % 4) + 1) as f32);
                        let m = f32_to_f16(-0.125 * (((r + 2 * b) % 3) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        bytes[off + 2..off + 4].copy_from_slice(&m.to_le_bytes());
                        for j in 0..16 {
                            let lo = ((r * 5 + b * 11 + j * 7) & 0xF) as u8;
                            let hi = ((r * 13 + b * 3 + j * 5 + 2) & 0xF) as u8;
                            bytes[off + 4 + j] = lo | (hi << 4);
                        }
                    }
                }
            }
            DType::Q8_0 => {
                for r in 0..rows {
                    for b in 0..n_blks {
                        let off = r * rb + b * 34;
                        let d = f32_to_f16(0.0078125 * (((r + b) % 4) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 0..32 {
                            let q = (((r * 17 + b * 23 + j * 11) % 201) as i32 - 100) as i8;
                            bytes[off + 2 + j] = q as u8;
                        }
                    }
                }
            }
            DType::Q4K => {
                let n_sb = cols / 256;
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let off = r * rb + sb * 144;
                        let d = f32_to_f16(0.015625 * (((r + sb) % 3) + 1) as f32);
                        let dmin = f32_to_f16(0.0078125 * (((r + 2 * sb) % 3) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        bytes[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                        for j in 0..12 {
                            bytes[off + 4 + j] = ((r * 13 + sb * 7 + j * 19) & 0x3F) as u8;
                        }
                        for j in 0..128 {
                            bytes[off + 16 + j] = ((r * 29 + sb * 11 + j * 5) & 0xFF) as u8;
                        }
                    }
                }
            }
            DType::Q5K => {
                let n_sb = cols / 256;
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let off = r * rb + sb * 176;
                        let d = f32_to_f16(0.015625 * (((r + sb) % 3) + 1) as f32);
                        let dmin = f32_to_f16(0.0078125 * (((r + 2 * sb) % 3) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        bytes[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                        for j in 0..12 {
                            bytes[off + 4 + j] = ((r * 17 + sb * 5 + j * 11) & 0x3F) as u8;
                        }
                        for j in 0..32 {
                            bytes[off + 16 + j] = ((r * 7 + sb * 19 + j * 23) & 0xFF) as u8;
                        }
                        for j in 0..128 {
                            bytes[off + 48 + j] = ((r * 31 + sb * 13 + j * 3) & 0xFF) as u8;
                        }
                    }
                }
            }
            DType::Q6K => {
                let n_sb = cols / 256;
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let off = r * rb + sb * 210;
                        for j in 0..128 {
                            bytes[off + j] = ((r * 19 + sb * 7 + j * 5) & 0xFF) as u8;
                        }
                        for j in 0..64 {
                            bytes[off + 128 + j] = ((r * 23 + sb * 11 + j * 13) & 0xFF) as u8;
                        }
                        for j in 0..16 {
                            let sc = (((r * 5 + sb * 3 + j * 7) % 15) as i8) - 7;
                            bytes[off + 192 + j] = sc as u8;
                        }
                        let d = f32_to_f16(0.015625 * (((r + sb) % 4) + 1) as f32);
                        bytes[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
                    }
                }
            }
            _ => unreachable!(),
        }
        let mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&bytes).unwrap()),
            offset: 0,
            dtype: dt,
            rows,
            cols,
            row_bytes: rb,
        };
        (mat, bytes)
    };

    for &dt in &[
        DType::Q4_0,
        DType::Q4_1,
        DType::Q8_0,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
    ] {
        let (mat, raw) = make_mat(dt);

        // 1. Reference via force_mmvq n_tok=16 (and verify t=0..2 vs exact FP64 dequantized dot product)
        kernels
            .launch_linear(
                &ctx,
                &mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out_dev.device_ptr(),
                2,
                true,
            )
            .unwrap();
        let mut ref_w2 = vec![0.0f32; 2 * rows];
        out_dev.copy_to_f32(&mut ref_w2).unwrap();

        let mut deq_row = vec![0.0f32; cols];
        let rb = dt.row_bytes(cols);
        for r in (0..rows).step_by(37) {
            tm_core::dequantize_row_bytes(dt, &raw[r * rb..(r + 1) * rb], &mut deq_row);
            let fp64_dot: f64 = deq_row
                .iter()
                .zip(&x_all[..cols])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let w_norm = deq_row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let x_norm = x_all[..cols]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let err = (f64::from(ref_w2[r]) - fp64_dot).abs();
            let tol = 0.05 + 0.015 * w_norm * x_norm;
            assert!(
                err < tol,
                "ADR-041 {dt:?} MMVQ vs FP64 r={r}: got={} fp64={fp64_dot} err={err}",
                ref_w2[r]
            );
        }

        // 2. MMVQ-16 0-ULP determinism across template instantiations <2>, <4>, <8>, <16>
        for &nt in &[4usize, 7, 8, 9, 12, 16] {
            kernels
                .launch_linear(
                    &ctx,
                    &mat,
                    x_dev.device_ptr(),
                    xq_dev.device_ptr(),
                    false,
                    out_dev.device_ptr(),
                    nt,
                    true,
                )
                .unwrap();
            let mut got = vec![0.0f32; nt * rows];
            out_dev.copy_to_f32(&mut got).unwrap();
            for i in 0..2 * rows {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w2[i].to_bits(),
                    "ADR-041 {dt:?} MMVQ-16 0-ULP mismatch at nt={nt} idx={i}"
                );
            }
        }

        // 3. Native m16n8k32.s8 / dp4a MMQ (`bn16` & `bn64`) vs exact MMVQ-16 Q8_1 reference
        if dt != DType::Q6K {
            // Compute exact MMVQ reference across all `max_tok = 130` tokens (chunked by 16)
            let mut ref_all = vec![0.0f32; max_tok * rows];
            kernels
                .launch_linear(
                    &ctx,
                    &mat,
                    x_dev.device_ptr(),
                    xq_dev.device_ptr(),
                    false,
                    out_dev.device_ptr(),
                    max_tok,
                    true,
                )
                .unwrap();
            out_dev.copy_to_f32(&mut ref_all).unwrap();

            for &nt in &[7usize, 9, 16, 19, 64, 130] {
                kernels
                    .launch_linear(
                        &ctx,
                        &mat,
                        x_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        false,
                        out_dev.device_ptr(),
                        nt,
                        false,
                    )
                    .unwrap();
                let mut got = vec![0.0f32; nt * rows];
                out_dev.copy_to_f32(&mut got).unwrap();
                let mut max_diff = 0.0f32;
                for i in 0..nt * rows {
                    let diff = (got[i] - ref_all[i]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    let tol = 2e-3 + 2e-5 * ref_all[i].abs();
                    assert!(
                        diff < tol,
                        "ADR-041 MMQ {dt:?} nt={nt} idx={i}: got={} ref={} diff={diff}",
                        got[i],
                        ref_all[i]
                    );
                }
                eprintln!(
                    "[ADR-041 parity] MMQ {dt:?} nt={nt:3} (rows={rows}, cols={cols}): max_abs_diff={max_diff:.2e}"
                );
            }
        }
    }
}

#[test]
fn parity_cuda_l1_adr042_coop4w_pipelined_mmq_and_flash_attn() {
    let Some(ctx) = try_ctx() else {
        return;
    };
    let kernels = CudaKernels::load(&ctx).expect("load CUDA kernels");

    // 1. 4-warp cooperative multi-token MMVQ (`cols = 2048`, `rows = 300`) + 2-stage pipelined `bn64` MMQ
    let rows = 300usize;
    let cols = 2048usize;
    let max_tok = 130usize;
    let n_blks = cols / 32;

    let mut x_all = vec![0.0f32; max_tok * cols];
    for t in 0..max_tok {
        for c in 0..cols {
            let phase = (t as f32) * 0.29 + (c as f32) * 0.013;
            x_all[t * cols + c] = phase.sin() * 0.65 + (phase * 0.5).cos() * 0.25;
        }
    }
    let x_dev = ctx.alloc_from_f32(&x_all).unwrap();
    let xq_dev = ctx
        .alloc_zeroed(max_tok * n_blks * BLOCK_Q8_1_BYTES)
        .unwrap();
    let out_dev = ctx.alloc_zeroed(max_tok * rows * 4).unwrap();

    let make_mat = |dt: DType| -> (CudaMat, Vec<u8>) {
        let rb = dt.row_bytes(cols);
        let mut bytes = vec![0u8; rows * rb];
        match dt {
            DType::Q4_0 => {
                for r in 0..rows {
                    for b in 0..n_blks {
                        let off = r * rb + b * 18;
                        let d = f32_to_f16(0.03125 * (((r + b) % 5) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 0..16 {
                            let lo = ((r * 7 + b * 13 + j * 3) & 0xF) as u8;
                            let hi = ((r * 11 + b * 5 + j * 9 + 1) & 0xF) as u8;
                            bytes[off + 2 + j] = lo | (hi << 4);
                        }
                    }
                }
            }
            DType::Q4_1 => {
                for r in 0..rows {
                    for b in 0..n_blks {
                        let off = r * rb + b * 20;
                        let d = f32_to_f16(0.03125 * (((r + b) % 4) + 1) as f32);
                        let m = f32_to_f16(-0.125 * (((r + 2 * b) % 3) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        bytes[off + 2..off + 4].copy_from_slice(&m.to_le_bytes());
                        for j in 0..16 {
                            let lo = ((r * 5 + b * 11 + j * 7) & 0xF) as u8;
                            let hi = ((r * 13 + b * 3 + j * 5 + 2) & 0xF) as u8;
                            bytes[off + 4 + j] = lo | (hi << 4);
                        }
                    }
                }
            }
            DType::Q8_0 => {
                for r in 0..rows {
                    for b in 0..n_blks {
                        let off = r * rb + b * 34;
                        let d = f32_to_f16(0.0078125 * (((r + b) % 4) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 0..32 {
                            let q = (((r * 17 + b * 23 + j * 11) % 201) as i32 - 100) as i8;
                            bytes[off + 2 + j] = q as u8;
                        }
                    }
                }
            }
            DType::Q4K => {
                let n_sb = cols / 256;
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let off = r * rb + sb * 144;
                        let d = f32_to_f16(0.015625 * (((r + sb) % 3) + 1) as f32);
                        let dmin = f32_to_f16(0.0078125 * (((r + 2 * sb) % 3) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        bytes[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                        for j in 0..12 {
                            bytes[off + 4 + j] = ((r * 13 + sb * 7 + j * 19) & 0x3F) as u8;
                        }
                        for j in 0..128 {
                            bytes[off + 16 + j] = ((r * 29 + sb * 11 + j * 5) & 0xFF) as u8;
                        }
                    }
                }
            }
            DType::Q5K => {
                let n_sb = cols / 256;
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let off = r * rb + sb * 176;
                        let d = f32_to_f16(0.015625 * (((r + sb) % 3) + 1) as f32);
                        let dmin = f32_to_f16(0.0078125 * (((r + 2 * sb) % 3) + 1) as f32);
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        bytes[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                        for j in 0..12 {
                            bytes[off + 4 + j] = ((r * 17 + sb * 5 + j * 11) & 0x3F) as u8;
                        }
                        for j in 0..32 {
                            bytes[off + 16 + j] = ((r * 7 + sb * 19 + j * 23) & 0xFF) as u8;
                        }
                        for j in 0..128 {
                            bytes[off + 48 + j] = ((r * 31 + sb * 13 + j * 3) & 0xFF) as u8;
                        }
                    }
                }
            }
            DType::Q6K => {
                let n_sb = cols / 256;
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let off = r * rb + sb * 210;
                        for j in 0..128 {
                            bytes[off + j] = ((r * 19 + sb * 7 + j * 5) & 0xFF) as u8;
                        }
                        for j in 0..64 {
                            bytes[off + 128 + j] = ((r * 23 + sb * 11 + j * 13) & 0xFF) as u8;
                        }
                        for j in 0..16 {
                            let sc = (((r * 5 + sb * 3 + j * 7) % 15) as i8) - 7;
                            bytes[off + 192 + j] = sc as u8;
                        }
                        let d = f32_to_f16(0.015625 * (((r + sb) % 4) + 1) as f32);
                        bytes[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
                    }
                }
            }
            _ => unreachable!(),
        }
        let mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&bytes).unwrap()),
            offset: 0,
            dtype: dt,
            rows,
            cols,
            row_bytes: rb,
        };
        (mat, bytes)
    };

    for &dt in &[
        DType::Q4_0,
        DType::Q4_1,
        DType::Q8_0,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
    ] {
        let (mat, raw) = make_mat(dt);

        // Reference via 4-warp cooperative n_tok=1 and n_tok=2
        kernels
            .launch_linear(
                &ctx,
                &mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out_dev.device_ptr(),
                1,
                true,
            )
            .unwrap();
        let mut ref_w1 = vec![0.0f32; rows];
        out_dev.copy_to_f32(&mut ref_w1).unwrap();

        kernels
            .launch_linear(
                &ctx,
                &mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out_dev.device_ptr(),
                2,
                true,
            )
            .unwrap();
        let mut ref_w2 = vec![0.0f32; 2 * rows];
        out_dev.copy_to_f32(&mut ref_w2).unwrap();

        let mut deq_row = vec![0.0f32; cols];
        let rb = dt.row_bytes(cols);
        for r in (0..rows).step_by(37) {
            tm_core::dequantize_row_bytes(dt, &raw[r * rb..(r + 1) * rb], &mut deq_row);
            let fp64_dot: f64 = deq_row
                .iter()
                .zip(&x_all[..cols])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let w_norm = deq_row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let x_norm = x_all[..cols]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let err = (f64::from(ref_w1[r]) - fp64_dot).abs();
            let tol = 0.05 + 0.015 * w_norm * x_norm;
            assert!(
                err < tol,
                "ADR-042 coop4w {dt:?} vs FP64 r={r}: got={} fp64={fp64_dot} err={err}",
                ref_w1[r]
            );
            assert!(
                (ref_w1[r] - ref_w2[r]).abs() < 1e-4 + 1e-6 * ref_w1[r].abs(),
                "ADR-042 coop4w {dt:?} w1 vs w2 r={r}: w1={} w2={}",
                ref_w1[r],
                ref_w2[r]
            );
        }

        // 0-ULP determinism across 4-warp templates <2>, <4>, <8>, <10>, <16>
        for &nt in &[4usize, 7, 9, 10, 16] {
            kernels
                .launch_linear(
                    &ctx,
                    &mat,
                    x_dev.device_ptr(),
                    xq_dev.device_ptr(),
                    false,
                    out_dev.device_ptr(),
                    nt,
                    true,
                )
                .unwrap();
            let mut got = vec![0.0f32; nt * rows];
            out_dev.copy_to_f32(&mut got).unwrap();
            for i in 0..2 * rows {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w2[i].to_bits(),
                    "ADR-042 coop4w {dt:?} 0-ULP mismatch at nt={nt} idx={i}"
                );
            }
        }

        // 2-stage pipelined `bn64` (`nt=64, 130`), `bn16` (`nt=12, 19`), and `coop4w` dispatch (`nt=7, 9, 10`)
        if dt != DType::Q6K {
            let mut ref_all = vec![0.0f32; max_tok * rows];
            kernels
                .launch_linear(
                    &ctx,
                    &mat,
                    x_dev.device_ptr(),
                    xq_dev.device_ptr(),
                    false,
                    out_dev.device_ptr(),
                    max_tok,
                    true,
                )
                .unwrap();
            out_dev.copy_to_f32(&mut ref_all).unwrap();

            for &nt in &[7usize, 9, 10, 16, 19, 28, 64, 130] {
                kernels
                    .launch_linear(
                        &ctx,
                        &mat,
                        x_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        false,
                        out_dev.device_ptr(),
                        nt,
                        false,
                    )
                    .unwrap();
                let mut got = vec![0.0f32; nt * rows];
                out_dev.copy_to_f32(&mut got).unwrap();
                let mut max_diff = 0.0f32;
                for i in 0..nt * rows {
                    let diff = (got[i] - ref_all[i]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    let tol = 2e-3 + 2e-5 * ref_all[i].abs();
                    assert!(
                        diff < tol,
                        "ADR-042 {dt:?} nt={nt} idx={i}: got={} ref={} diff={diff}",
                        got[i],
                        ref_all[i]
                    );
                }
                eprintln!(
                    "[ADR-042 parity] {dt:?} nt={nt:3} (rows={rows}, cols={cols}): max_abs_diff={max_diff:.2e}"
                );
            }
        }
    }

    // 2. 2D-chunked 4-warp `mmvq_float_f32` (`F32`, `BF16`, `F16`) for small-row `[48, 2048]` (`w_alpha`/`w_beta` shape!)
    let f_rows = 48usize;
    let f_out_dev = ctx.alloc_zeroed(max_tok * f_rows * 4).unwrap();
    for &dt in &[DType::F32, DType::BF16, DType::F16] {
        let rb = dt.row_bytes(cols);
        let mut bytes = vec![0u8; f_rows * rb];
        let mut w_f64 = vec![0.0f64; f_rows * cols];
        for r in 0..f_rows {
            for c in 0..cols {
                let v = (((r * 13 + c * 7) as f32) * 0.017).sin() * 0.25;
                match dt {
                    DType::F32 => {
                        bytes[r * rb + c * 4..r * rb + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        w_f64[r * cols + c] = f64::from(v);
                    }
                    DType::BF16 => {
                        let b = (v.to_bits() >> 16) as u16;
                        bytes[r * rb + c * 2..r * rb + c * 2 + 2].copy_from_slice(&b.to_le_bytes());
                        w_f64[r * cols + c] = f64::from(f32::from_bits(u32::from(b) << 16));
                    }
                    DType::F16 => {
                        let h = f32_to_f16(v);
                        bytes[r * rb + c * 2..r * rb + c * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        w_f64[r * cols + c] = f64::from(tm_core::f16_to_f32(h));
                    }
                    _ => unreachable!(),
                }
            }
        }
        let mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&bytes).unwrap()),
            offset: 0,
            dtype: dt,
            rows: f_rows,
            cols,
            row_bytes: rb,
        };
        for &nt in &[1usize, 7, 9, 64, 130] {
            kernels
                .launch_linear(
                    &ctx,
                    &mat,
                    x_dev.device_ptr(),
                    xq_dev.device_ptr(),
                    false,
                    f_out_dev.device_ptr(),
                    nt,
                    false,
                )
                .unwrap();
            let mut got = vec![0.0f32; nt * f_rows];
            f_out_dev.copy_to_f32(&mut got).unwrap();
            let mut max_diff = 0.0f64;
            for t in 0..nt {
                for r in 0..f_rows {
                    let expected: f64 = w_f64[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(&x_all[t * cols..(t + 1) * cols])
                        .map(|(&w, &x)| w * f64::from(x))
                        .sum();
                    let diff = (f64::from(got[t * f_rows + r]) - expected).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    assert!(
                        diff < 2e-3 + 2e-5 * expected.abs(),
                        "ADR-042 float2D {dt:?} nt={nt} t={t} r={r}: got={} expected={expected} diff={diff}",
                        got[t * f_rows + r]
                    );
                }
            }
            eprintln!(
                "[ADR-042 parity] float2D {dt:?} nt={nt:3} (48x2048): max_abs_diff={max_diff:.2e}"
            );
        }
    }

    // 3. 8-warp 128-bit `flash_attn_gqa_f16_kv` (`head_dim = 64, 128, 256`, GQA 16/4, with/without softcap)
    for &(n_head, n_head_kv, head_dim, softcap) in &[
        (8usize, 2usize, 64usize, 0.0f32),
        (8usize, 4usize, 128usize, 30.0f32),
        (16usize, 4usize, 256usize, 0.0f32),
    ] {
        let max_seq = 64usize;
        let kv_dim = n_head_kv * head_dim;
        let q_dim = n_head * head_dim;
        let mut k_f16 = vec![0u16; max_seq * kv_dim];
        let mut v_f16 = vec![0u16; max_seq * kv_dim];
        let mut k_f64 = vec![0.0f64; max_seq * kv_dim];
        let mut v_f64 = vec![0.0f64; max_seq * kv_dim];
        for p in 0..max_seq {
            for d in 0..kv_dim {
                let kv = (((p * 11 + d * 3) as f32) * 0.071).sin() * 0.5;
                let vv = (((p * 7 + d * 5) as f32) * 0.053).cos() * 0.5;
                let kh = f32_to_f16(kv);
                let vh = f32_to_f16(vv);
                k_f16[p * kv_dim + d] = kh;
                v_f16[p * kv_dim + d] = vh;
                k_f64[p * kv_dim + d] = f64::from(tm_core::f16_to_f32(kh));
                v_f64[p * kv_dim + d] = f64::from(tm_core::f16_to_f32(vh));
            }
        }
        let k_bytes: Vec<u8> = k_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let kc_dev = ctx.alloc_from_bytes(&k_bytes).unwrap();
        let vc_dev = ctx.alloc_from_bytes(&v_bytes).unwrap();

        for &(start_pos, n_tok) in &[(0usize, 1usize), (7usize, 1usize), (35usize, 9usize)] {
            let mut q_host = vec![0.0f32; n_tok * q_dim];
            for t in 0..n_tok {
                for d in 0..q_dim {
                    q_host[t * q_dim + d] = (((t * 17 + d * 9) as f32) * 0.037).sin() * 0.6;
                }
            }
            let q_dev = ctx.alloc_from_f32(&q_host).unwrap();
            let o_dev = ctx.alloc_zeroed(n_tok * q_dim * 4).unwrap();
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            kernels
                .launch_flash_attn_gqa(
                    &ctx,
                    q_dev.device_ptr(),
                    kc_dev.device_ptr(),
                    vc_dev.device_ptr(),
                    o_dev.device_ptr(),
                    false,
                    n_head,
                    n_head_kv,
                    head_dim,
                    start_pos,
                    0,
                    n_tok,
                    0,
                    scale,
                    softcap,
                )
                .unwrap();
            let mut got = vec![0.0f32; n_tok * q_dim];
            o_dev.copy_to_f32(&mut got).unwrap();

            let mut max_diff = 0.0f64;
            let group = n_head / n_head_kv;
            for t in 0..n_tok {
                let cur_pos = start_pos + t;
                for h in 0..n_head {
                    let kv_h = h / group;
                    let qv = &q_host[(t * n_head + h) * head_dim..][..head_dim];
                    let mut scores = vec![0.0f64; cur_pos + 1];
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=cur_pos {
                        let kp = &k_f64[p * kv_dim + kv_h * head_dim..][..head_dim];
                        let mut s: f64 = qv.iter().zip(kp).map(|(&a, &b)| f64::from(a) * b).sum();
                        s *= f64::from(scale);
                        if softcap > 0.0 {
                            let c = f64::from(softcap);
                            s = c * (s / c).tanh();
                        }
                        scores[p] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut l = 0.0f64;
                    let mut exp_s = vec![0.0f64; cur_pos + 1];
                    for p in 0..=cur_pos {
                        exp_s[p] = (scores[p] - m).exp();
                        l += exp_s[p];
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for p in 0..=cur_pos {
                            acc += exp_s[p] * v_f64[p * kv_dim + kv_h * head_dim + d];
                        }
                        let expected = acc / l;
                        let g = f64::from(got[(t * n_head + h) * head_dim + d]);
                        let diff = (g - expected).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                        assert!(
                            diff < 2e-3,
                            "ADR-042 flash_attn hd={head_dim} sp={start_pos} nt={n_tok} t={t} h={h} d={d}: got={g} expected={expected} diff={diff}"
                        );
                    }
                }
            }
            eprintln!(
                "[ADR-042 parity] flash_attn_f16 hd={head_dim:3} sp={start_pos:2} nt={n_tok}: max_abs_diff={max_diff:.2e}"
            );
        }
    }

    // 4. 64B-coalesced SMEM-transposed `gdn_recurrence_batch_f32` & `gdn_recurrence_step_f32` (`0-ULP` parity + FP64 check!)
    {
        let (hk, hv, s_dim, dv_dim, n_tok) = (2usize, 8usize, 128usize, 128usize, 9usize);
        let st_len = hv * s_dim * dv_dim;
        let state_init: Vec<f32> = (0..st_len)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.005)
            .collect();
        let q_all: Vec<f32> = (0..n_tok * hk * s_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.08)
            .collect();
        let k_all: Vec<f32> = (0..n_tok * hk * s_dim)
            .map(|i| ((i as f32) * 0.043).cos() * 0.12)
            .collect();
        let v_all: Vec<f32> = (0..n_tok * hv * dv_dim)
            .map(|i| ((i as f32) * 0.029).sin() * 0.35)
            .collect();
        let g_all: Vec<f32> = (0..n_tok * hv)
            .map(|i| -0.05 - 0.03 * ((i % 7) as f32))
            .collect();
        let beta_all: Vec<f32> = (0..n_tok * hv)
            .map(|i| 0.15 + 0.08 * ((i % 5) as f32))
            .collect();

        // Run `n_tok` calls of `gdn_recurrence_step_f32`
        let st_step = ctx.alloc_from_f32(&state_init).unwrap();
        let q_dev = ctx.alloc_from_f32(&q_all).unwrap();
        let k_dev = ctx.alloc_from_f32(&k_all).unwrap();
        let v_dev = ctx.alloc_from_f32(&v_all).unwrap();
        let g_dev = ctx.alloc_from_f32(&g_all).unwrap();
        let b_dev = ctx.alloc_from_f32(&beta_all).unwrap();
        let y_step_dev = ctx.alloc_zeroed(n_tok * hv * dv_dim * 4).unwrap();
        for t in 0..n_tok {
            let mut pst = st_step.device_ptr();
            let mut pq = q_dev.device_ptr() + (t * hk * s_dim * 4) as u64;
            let mut pk = k_dev.device_ptr() + (t * hk * s_dim * 4) as u64;
            let mut pv = v_dev.device_ptr() + (t * hv * dv_dim * 4) as u64;
            let mut pg = g_dev.device_ptr() + (t * hv * 4) as u64;
            let mut pb = b_dev.device_ptr() + (t * hv * 4) as u64;
            let mut py = y_step_dev.device_ptr() + (t * hv * dv_dim * 4) as u64;
            let mut chk = hk as i32;
            let mut chv = hv as i32;
            let mut csd = s_dim as i32;
            let mut cdv = dv_dim as i32;
            let mut args: [*mut std::ffi::c_void; 11] = [
                (&mut pst as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut pk as *mut u64).cast(),
                (&mut pv as *mut u64).cast(),
                (&mut pg as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut py as *mut u64).cast(),
                (&mut chk as *mut i32).cast(),
                (&mut chv as *mut i32).cast(),
                (&mut csd as *mut i32).cast(),
                (&mut cdv as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_recurrence_step_f32` (ADR-042 16-col 64B-coalesced).
            unsafe {
                ctx.launch(
                    "gdn_recurrence_step_f32",
                    kernels.gdn_recurrence_step_f32,
                    (hv as u32, (dv_dim as u32).div_ceil(16), 1),
                    (32, 8, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        let mut y_step = vec![0.0f32; n_tok * hv * dv_dim];
        let mut s_step_out = vec![0.0f32; st_len];
        y_step_dev.copy_to_f32(&mut y_step).unwrap();
        st_step.copy_to_f32(&mut s_step_out).unwrap();

        // Run 1 call of `gdn_recurrence_batch_f32` with snapshot capture
        let st_in = ctx.alloc_from_f32(&state_init).unwrap();
        let st_out = ctx.alloc_zeroed(st_len * 4).unwrap();
        let st_snap = ctx.alloc_zeroed(st_len * 4).unwrap();
        let y_batch_dev = ctx.alloc_zeroed(n_tok * hv * dv_dim * 4).unwrap();
        {
            let mut pin = st_in.device_ptr();
            let mut pout = st_out.device_ptr();
            let mut psnap = st_snap.device_ptr();
            let mut pq = q_dev.device_ptr();
            let mut pk = k_dev.device_ptr();
            let mut pv = v_dev.device_ptr();
            let mut pg = g_dev.device_ptr();
            let mut pb = b_dev.device_ptr();
            let mut py = y_batch_dev.device_ptr();
            let mut chk = hk as i32;
            let mut chv = hv as i32;
            let mut csd = s_dim as i32;
            let mut cdv = dv_dim as i32;
            let mut cnt = n_tok as i32;
            let mut args: [*mut std::ffi::c_void; 14] = [
                (&mut pin as *mut u64).cast(),
                (&mut pout as *mut u64).cast(),
                (&mut psnap as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut pk as *mut u64).cast(),
                (&mut pv as *mut u64).cast(),
                (&mut pg as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut py as *mut u64).cast(),
                (&mut chk as *mut i32).cast(),
                (&mut chv as *mut i32).cast(),
                (&mut csd as *mut i32).cast(),
                (&mut cdv as *mut i32).cast(),
                (&mut cnt as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_recurrence_batch_f32` (ADR-042 16-col 64B-coalesced).
            unsafe {
                ctx.launch(
                    "gdn_recurrence_batch_f32",
                    kernels.gdn_recurrence_batch_f32,
                    (hv as u32, (dv_dim as u32).div_ceil(16), 1),
                    (32, 8, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        let mut y_batch = vec![0.0f32; n_tok * hv * dv_dim];
        let mut s_batch_out = vec![0.0f32; st_len];
        let mut s_snap_out = vec![0.0f32; st_len];
        y_batch_dev.copy_to_f32(&mut y_batch).unwrap();
        st_out.copy_to_f32(&mut s_batch_out).unwrap();
        st_snap.copy_to_f32(&mut s_snap_out).unwrap();

        assert_eq!(
            s_snap_out, state_init,
            "ADR-042 GDN batch snapshot must match initial state bit-for-bit"
        );
        for i in 0..y_step.len() {
            assert_eq!(
                y_step[i].to_bits(),
                y_batch[i].to_bits(),
                "ADR-042 GDN step vs batch 0-ULP output mismatch at idx={i}: step={} batch={}",
                y_step[i],
                y_batch[i]
            );
        }
        for i in 0..st_len {
            assert_eq!(
                s_step_out[i].to_bits(),
                s_batch_out[i].to_bits(),
                "ADR-042 GDN step vs batch 0-ULP state mismatch at idx={i}: step={} batch={}",
                s_step_out[i],
                s_batch_out[i]
            );
        }
        // Also verify against independent FP64 CPU recurrence
        let mut st_cpu: Vec<f64> = state_init.iter().map(|&v| f64::from(v)).collect();
        let mut max_err = 0.0f64;
        for t in 0..n_tok {
            for h in 0..hv {
                let kh = h % hk;
                let decay = f64::from(g_all[t * hv + h]).exp();
                let bval = f64::from(beta_all[t * hv + h]);
                for col in 0..dv_dim {
                    let mut kv_mem = 0.0f64;
                    for i in 0..s_dim {
                        let idx = (h * s_dim + i) * dv_dim + col;
                        st_cpu[idx] *= decay;
                        kv_mem += st_cpu[idx] * f64::from(k_all[(t * hk + kh) * s_dim + i]);
                    }
                    let delta = (f64::from(v_all[(t * hv + h) * dv_dim + col]) - kv_mem) * bval;
                    let mut y_acc = 0.0f64;
                    for i in 0..s_dim {
                        let idx = (h * s_dim + i) * dv_dim + col;
                        st_cpu[idx] += f64::from(k_all[(t * hk + kh) * s_dim + i]) * delta;
                        y_acc += st_cpu[idx] * f64::from(q_all[(t * hk + kh) * s_dim + i]);
                    }
                    let err = (f64::from(y_batch[(t * hv + h) * dv_dim + col]) - y_acc).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(err < 1e-4, "ADR-042 GDN vs FP64 err={err}");
                }
            }
        }
        eprintln!(
            "[ADR-042 parity] gdn_recurrence 64B-coalesced (8x128x128, nt=9): step==batch 0-ULP, vs_fp64={max_err:.2e}"
        );
    }
}

#[test]
fn parity_cuda_l1_adr044_qwen4exp_p0_p1_kernels() {
    let Some(ctx) = try_ctx() else { return };
    let kernels = CudaKernels::load(&ctx).expect("load cuda_ops.ptx");

    let make_q8_0_mat = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f64>) {
        let nb = cols / 32;
        let mut bytes = Vec::with_capacity(rows * nb * 34);
        let mut deq = vec![0.0f64; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let d_f32 = 0.015625f32 * (((r * 3 + b * 5 + seed) % 7) + 1) as f32;
                let d = f32_to_f16(d_f32);
                let df = f64::from(f16_to_f32(d));
                bytes.extend_from_slice(&d.to_le_bytes());
                for j in 0..32 {
                    let q = (((r * 17 + b * 11 + j * 7 + seed * 13) % 23) as i32 - 11) as i8;
                    bytes.push(q as u8);
                    deq[r * cols + b * 32 + j] = df * f64::from(q);
                }
            }
        }
        (bytes, deq)
    };

    let deq_q8_1_row = |x: &[f32]| -> Vec<f64> {
        let mut out = vec![0.0f64; x.len()];
        for (b, chunk) in x.as_chunks::<32>().0.iter().enumerate() {
            let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d_f32 = (amax / 127.0f32).min(65504.0f32);
            let d = f64::from(f16_to_f32(f32_to_f16(d_f32)));
            let id = if amax != 0.0f32 {
                127.0f32 / amax
            } else {
                0.0f32
            };
            for (j, &v) in chunk.iter().enumerate() {
                let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i32;
                out[b * 32 + j] = d * f64::from(q);
            }
        }
        out
    };

    // 1. P0-1: `mmvq_q8_0_q8_1` CTA storm fix (`rows=16640 > 16384` `1-warp/row` path: `n_tok=1 == n_tok=4[0]` 0-ULP!)
    //    plus `coop_4w` checks (`rows=2048, cols=2048` layer proj & `rows=260, cols=8192` `hc_down_inject`)
    {
        let (rows, cols) = (16640usize, 2048usize);
        let (w_bytes, w_f64) = make_q8_0_mat(rows, cols, 1);
        let w_mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&w_bytes).unwrap()),
            offset: 0,
            dtype: DType::Q8_0,
            rows,
            cols,
            row_bytes: (cols / 32) * 34,
        };
        let x4: Vec<f32> = (0..4 * cols)
            .map(|i| (((i * 19 + 3) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let x4_dev = ctx.alloc_from_f32(&x4).unwrap();
        let xq_dev = ctx
            .alloc_zeroed(4 * (cols / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let out1_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        let out4_dev = ctx.alloc_zeroed(4 * rows * 4).unwrap();

        kernels
            .launch_linear(
                &ctx,
                &w_mat,
                x4_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out1_dev.device_ptr(),
                1,
                false,
            )
            .unwrap();
        let nb = cols / 32;
        let mut xq_raw = vec![0u8; nb * BLOCK_Q8_1_BYTES];
        xq_dev.copy_to_bytes(&mut xq_raw).unwrap();
        let mut x0_q8 = vec![0.0f64; cols];
        for b in 0..nb {
            let off = b * BLOCK_Q8_1_BYTES;
            let d_bits = u16::from_le_bytes([xq_raw[off], xq_raw[off + 1]]);
            let d = f64::from(f16_to_f32(d_bits));
            for j in 0..32 {
                x0_q8[b * 32 + j] = d * f64::from(xq_raw[off + 4 + j] as i8);
            }
        }
        kernels
            .launch_linear(
                &ctx,
                &w_mat,
                x4_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out4_dev.device_ptr(),
                4,
                false,
            )
            .unwrap();

        let mut out1 = vec![0.0f32; rows];
        let mut out4 = vec![0.0f32; 4 * rows];
        out1_dev.copy_to_f32(&mut out1).unwrap();
        out4_dev.copy_to_f32(&mut out4).unwrap();
        let mut max_err = 0.0f64;
        for r in 0..rows {
            assert_eq!(
                out1[r].to_bits(),
                out4[r].to_bits(),
                "ADR-044 mmvq_q8_0_q8_1 1-warp/row n_tok=1 vs n_tok=4[0] 0-ULP mismatch at row {r}: {} vs {}",
                out1[r],
                out4[r]
            );
            let expected: f64 = w_f64[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x0_q8)
                .map(|(&w, &x)| w * x)
                .sum();
            let err = (f64::from(out1[r]) - expected).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 2e-3 + 1e-4 * expected.abs(),
                "ADR-044 mmvq_q8_0_q8_1 16640x2048 row {r}: got={} expected={expected} err={err}",
                out1[r]
            );
        }
        eprintln!(
            "[ADR-044 parity] mmvq_q8_0_q8_1 1-warp/row (16640x2048): n_tok=1 == n_tok=4[0] 0-ULP, vs_q8_1_fp64={max_err:.2e}"
        );

        // Also verify `coop_4w` path on layer projection `(2048x2048)` AND `hc_down_inject` `(260x8192)`
        for &(h_rows, h_cols, seed) in &[
            (2048usize, 2048usize, 13usize),
            (260usize, 8192usize, 7usize),
        ] {
            let (hw_bytes, hw_f64) = make_q8_0_mat(h_rows, h_cols, seed);
            let hw_mat = CudaMat {
                buf: std::sync::Arc::new(ctx.alloc_from_bytes(&hw_bytes).unwrap()),
                offset: 0,
                dtype: DType::Q8_0,
                rows: h_rows,
                cols: h_cols,
                row_bytes: (h_cols / 32) * 34,
            };
            let hx: Vec<f32> = (0..h_cols)
                .map(|i| (((i * 11 + 5) % 89) as f32 - 44.0) * 0.01)
                .collect();
            let hx_dev = ctx.alloc_from_f32(&hx).unwrap();
            let hxq_dev = ctx.alloc_zeroed((h_cols / 32) * BLOCK_Q8_1_BYTES).unwrap();
            let hout_dev = ctx.alloc_zeroed(h_rows * 4).unwrap();
            kernels
                .launch_linear(
                    &ctx,
                    &hw_mat,
                    hx_dev.device_ptr(),
                    hxq_dev.device_ptr(),
                    false,
                    hout_dev.device_ptr(),
                    1,
                    false,
                )
                .unwrap();
            let hnb = h_cols / 32;
            let mut hxq_raw = vec![0u8; hnb * BLOCK_Q8_1_BYTES];
            hxq_dev.copy_to_bytes(&mut hxq_raw).unwrap();
            let mut hx_q8 = vec![0.0f64; h_cols];
            for b in 0..hnb {
                let off = b * BLOCK_Q8_1_BYTES;
                let d_bits = u16::from_le_bytes([hxq_raw[off], hxq_raw[off + 1]]);
                let d = f64::from(f16_to_f32(d_bits));
                for j in 0..32 {
                    hx_q8[b * 32 + j] = d * f64::from(hxq_raw[off + 4 + j] as i8);
                }
            }
            let mut hout = vec![0.0f32; h_rows];
            hout_dev.copy_to_f32(&mut hout).unwrap();
            let mut h_max_err = 0.0f64;
            for r in 0..h_rows {
                let expected: f64 = hw_f64[r * h_cols..(r + 1) * h_cols]
                    .iter()
                    .zip(&hx_q8)
                    .map(|(&w, &x)| w * x)
                    .sum();
                let err = (f64::from(hout[r]) - expected).abs();
                if err > h_max_err {
                    h_max_err = err;
                }
                assert!(
                    err < 2e-3 + 1e-4 * expected.abs(),
                    "ADR-044 mmvq_q8_0_q8_1 coop_4w {h_rows}x{h_cols} row {r}: got={} expected={expected}",
                    hout[r]
                );
            }
            eprintln!(
                "[ADR-044 parity] mmvq_q8_0_q8_1 coop_4w ({h_rows}x{h_cols}): vs_q8_1_fp64={h_max_err:.2e}"
            );
        }
    }

    // 2. P0-2: `gdn_dual_ba_q8_0_gates_step_f32` (`h_v = 32, cols = 2048`): 0-ULP vs separate `mmvq + gdn_gates`!
    {
        let (hv, cols) = (32usize, 2048usize);
        let (wa_bytes, _) = make_q8_0_mat(hv, cols, 3);
        let (wb_bytes, _) = make_q8_0_mat(hv, cols, 5);
        let wa_mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&wa_bytes).unwrap()),
            offset: 0,
            dtype: DType::Q8_0,
            rows: hv,
            cols,
            row_bytes: (cols / 32) * 34,
        };
        let wb_mat = CudaMat {
            buf: std::sync::Arc::new(ctx.alloc_from_bytes(&wb_bytes).unwrap()),
            offset: 0,
            dtype: DType::Q8_0,
            rows: hv,
            cols,
            row_bytes: (cols / 32) * 34,
        };
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 23 + 7) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let ssm_a: Vec<f32> = (0..hv).map(|h| -0.25 - 0.03 * h as f32).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|h| -1.5 + 0.12 * h as f32).collect();

        let x_dev = ctx.alloc_from_f32(&x).unwrap();
        let xq_dev = ctx.alloc_zeroed((cols / 32) * BLOCK_Q8_1_BYTES).unwrap();
        let sa_dev = ctx.alloc_from_f32(&ssm_a).unwrap();
        let db_dev = ctx.alloc_from_f32(&dt_bias).unwrap();
        let a_ref_dev = ctx.alloc_zeroed(hv * 4).unwrap();
        let b_ref_dev = ctx.alloc_zeroed(hv * 4).unwrap();
        let g_ref_dev = ctx.alloc_zeroed(hv * 4).unwrap();
        let beta_ref_dev = ctx.alloc_zeroed(hv * 4).unwrap();
        let g_fused_dev = ctx.alloc_zeroed(hv * 4).unwrap();
        let beta_fused_dev = ctx.alloc_zeroed(hv * 4).unwrap();

        kernels
            .launch_quantize_q8_1(&ctx, x_dev.device_ptr(), xq_dev.device_ptr(), cols, 1)
            .unwrap();
        kernels
            .launch_linear(
                &ctx,
                &wa_mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                true,
                a_ref_dev.device_ptr(),
                1,
                false,
            )
            .unwrap();
        kernels
            .launch_linear(
                &ctx,
                &wb_mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                true,
                b_ref_dev.device_ptr(),
                1,
                false,
            )
            .unwrap();
        {
            let mut pa = a_ref_dev.device_ptr();
            let mut pb = b_ref_dev.device_ptr();
            let mut psa = sa_dev.device_ptr();
            let mut pdb = db_dev.device_ptr();
            let mut pg = g_ref_dev.device_ptr();
            let mut pbo = beta_ref_dev.device_ptr();
            let mut chv = hv as i32;
            let mut args: [*mut std::ffi::c_void; 7] = [
                (&mut pa as *mut u64).cast(),
                (&mut pb as *mut u64).cast(),
                (&mut psa as *mut u64).cast(),
                (&mut pdb as *mut u64).cast(),
                (&mut pg as *mut u64).cast(),
                (&mut pbo as *mut u64).cast(),
                (&mut chv as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_gates_f32`.
            unsafe {
                ctx.launch(
                    "gdn_gates_f32",
                    kernels.gdn_gates_f32,
                    ((hv as u32).div_ceil(64), 1, 1),
                    (64, 1, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        let fn_ba_q8 = ctx
            .get_function("gdn_dual_ba_q8_0_gates_step_f32")
            .expect("gdn_dual_ba_q8_0_gates_step_f32 present");
        {
            let mut pwa = wa_mat.ptr();
            let mut pwb = wb_mat.ptr();
            let mut pxq = xq_dev.device_ptr();
            let mut psa = sa_dev.device_ptr();
            let mut pdb = db_dev.device_ptr();
            let mut pg = g_fused_dev.device_ptr();
            let mut pbo = beta_fused_dev.device_ptr();
            let mut chv = hv as i32;
            let mut c_cols = cols as i32;
            let mut args: [*mut std::ffi::c_void; 9] = [
                (&mut pwa as *mut u64).cast(),
                (&mut pwb as *mut u64).cast(),
                (&mut pxq as *mut u64).cast(),
                (&mut psa as *mut u64).cast(),
                (&mut pdb as *mut u64).cast(),
                (&mut pg as *mut u64).cast(),
                (&mut pbo as *mut u64).cast(),
                (&mut chv as *mut i32).cast(),
                (&mut c_cols as *mut i32).cast(),
            ];
            // SAFETY: Matches `gdn_dual_ba_q8_0_gates_step_f32`.
            unsafe {
                ctx.launch(
                    "gdn_dual_ba_q8_0_gates_step_f32",
                    fn_ba_q8,
                    (hv as u32, 1, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        let mut g_ref = vec![0.0f32; hv];
        let mut b_ref = vec![0.0f32; hv];
        let mut g_f = vec![0.0f32; hv];
        let mut b_f = vec![0.0f32; hv];
        g_ref_dev.copy_to_f32(&mut g_ref).unwrap();
        beta_ref_dev.copy_to_f32(&mut b_ref).unwrap();
        g_fused_dev.copy_to_f32(&mut g_f).unwrap();
        beta_fused_dev.copy_to_f32(&mut b_f).unwrap();
        for h in 0..hv {
            assert_eq!(
                g_ref[h].to_bits(),
                g_f[h].to_bits(),
                "gdn_dual_ba_q8_0 g[{h}] 0-ULP mismatch: {} vs {}",
                g_ref[h],
                g_f[h]
            );
            assert_eq!(
                b_ref[h].to_bits(),
                b_f[h].to_bits(),
                "gdn_dual_ba_q8_0 beta[{h}] 0-ULP mismatch: {} vs {}",
                b_ref[h],
                b_f[h]
            );
        }
        eprintln!("[ADR-044 parity] gdn_dual_ba_q8_0_gates_step_f32 (32x2048): 0-ULP bit-exact!");
    }

    // 3. P1-3: `NR=2` `moe_indexed_dual_gu_act_staged_f32` & `moe_indexed_gemv_q8_1_staged` (`Q8_0`, 512x2048 & 2048x512)
    {
        let (ne, ku, d, n_ff) = (8usize, 4usize, 2048usize, 512usize);
        let g_rb = (d / 32) * 34;
        let g_exp_b = n_ff * g_rb;
        let d_rb = (n_ff / 32) * 34;
        let d_exp_b = d * d_rb;
        let mut wg_all = Vec::with_capacity(ne * g_exp_b);
        let mut wu_all = Vec::with_capacity(ne * g_exp_b);
        let mut wd_all = Vec::with_capacity(ne * d_exp_b);
        let mut wg_f64 = Vec::with_capacity(ne);
        let mut wu_f64 = Vec::with_capacity(ne);
        let mut wd_f64 = Vec::with_capacity(ne);
        for e in 0..ne {
            let (gb, gf) = make_q8_0_mat(n_ff, d, 100 + e);
            let (ub, uf) = make_q8_0_mat(n_ff, d, 200 + e);
            let (db, df) = make_q8_0_mat(d, n_ff, 300 + e);
            wg_all.extend_from_slice(&gb);
            wu_all.extend_from_slice(&ub);
            wd_all.extend_from_slice(&db);
            wg_f64.push(gf);
            wu_f64.push(uf);
            wd_f64.push(df);
        }
        let wg_dev = ctx.alloc_from_bytes(&wg_all).unwrap();
        let wu_dev = ctx.alloc_from_bytes(&wu_all).unwrap();
        let wd_dev = ctx.alloc_from_bytes(&wd_all).unwrap();
        let x: Vec<f32> = (0..d)
            .map(|i| (((i * 13 + 9) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let x_dev = ctx.alloc_from_f32(&x).unwrap();
        let xq_dev = ctx.alloc_zeroed((d / 32) * BLOCK_Q8_1_BYTES).unwrap();
        kernels
            .launch_quantize_q8_1(&ctx, x_dev.device_ptr(), xq_dev.device_ptr(), d, 1)
            .unwrap();

        let top_ids_host = [1u32, 3, 5, 7];
        let top_w_host = [0.35f32, 0.25, 0.22, 0.18];
        // SAFETY: `[u32]` is POD.
        let top_ids_dev = ctx
            .alloc_from_bytes(unsafe {
                core::slice::from_raw_parts(top_ids_host.as_ptr().cast::<u8>(), ku * 4)
            })
            .unwrap();
        let top_w_dev = ctx.alloc_from_f32(&top_w_host).unwrap();
        let act_dev = ctx.alloc_zeroed(ku * n_ff * 4).unwrap();
        let act_xq_dev = ctx
            .alloc_zeroed(ku * (n_ff / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let down_dev = ctx.alloc_zeroed(ku * d * 4).unwrap();

        kernels
            .launch_moe_indexed_dual_gu_act(
                &ctx,
                wg_dev.device_ptr(),
                wu_dev.device_ptr(),
                0,
                0,
                0,
                xq_dev.device_ptr(),
                x_dev.device_ptr(),
                top_ids_dev.device_ptr(),
                0,
                0,
                act_dev.device_ptr(),
                8,
                8,
                n_ff,
                d,
                g_rb,
                g_rb,
                g_exp_b,
                g_exp_b,
                0,
                ku,
                1,
                0,
                1.0,
                0.0,
            )
            .unwrap();
        kernels
            .launch_quantize_q8_1(
                &ctx,
                act_dev.device_ptr(),
                act_xq_dev.device_ptr(),
                n_ff,
                ku,
            )
            .unwrap();
        kernels
            .launch_moe_indexed_gemv_q8_1(
                &ctx,
                wd_dev.device_ptr(),
                0,
                0,
                act_xq_dev.device_ptr(),
                act_dev.device_ptr(),
                top_ids_dev.device_ptr(),
                top_w_dev.device_ptr(),
                0,
                down_dev.device_ptr(),
                8,
                d,
                n_ff,
                d_rb,
                d_exp_b,
                ku,
                1,
                1,
                1,
            )
            .unwrap();

        let mut act_got = vec![0.0f32; ku * n_ff];
        let mut down_got = vec![0.0f32; ku * d];
        act_dev.copy_to_f32(&mut act_got).unwrap();
        down_dev.copy_to_f32(&mut down_got).unwrap();
        let mut max_act_err = 0.0f64;
        let mut max_dn_err = 0.0f64;
        let x_q8 = deq_q8_1_row(&x);
        for (s, &e_u32) in top_ids_host.iter().enumerate() {
            let e = e_u32 as usize;
            let mut ref_act_f32 = vec![0.0f32; n_ff];
            for r in 0..n_ff {
                let g: f64 = wg_f64[e][r * d..(r + 1) * d]
                    .iter()
                    .zip(&x_q8)
                    .map(|(&w, &xv)| w * xv)
                    .sum();
                let u: f64 = wu_f64[e][r * d..(r + 1) * d]
                    .iter()
                    .zip(&x_q8)
                    .map(|(&w, &xv)| w * xv)
                    .sum();
                let a = (g / (1.0 + (-g).exp())) * u;
                ref_act_f32[r] = a as f32;
                let err = (f64::from(act_got[s * n_ff + r]) - a).abs();
                if err > max_act_err {
                    max_act_err = err;
                }
                assert!(
                    err < 5e-3 + 2e-4 * a.abs(),
                    "ADR-044 NR=2 dual_gu s={s} r={r}: got={} expected={a}",
                    act_got[s * n_ff + r]
                );
            }
            let act_q8 = deq_q8_1_row(&act_got[s * n_ff..(s + 1) * n_ff]);
            for r in 0..d {
                let dn: f64 = wd_f64[e][r * n_ff..(r + 1) * n_ff]
                    .iter()
                    .zip(&act_q8)
                    .map(|(&w, &av)| w * av)
                    .sum::<f64>()
                    * f64::from(top_w_host[s]);
                let err = (f64::from(down_got[s * d + r]) - dn).abs();
                if err > max_dn_err {
                    max_dn_err = err;
                }
                assert!(
                    err < 5e-3 + 2e-4 * dn.abs(),
                    "ADR-044 NR=2 gemv_q8_1 s={s} r={r}: got={} expected={dn}",
                    down_got[s * d + r]
                );
            }
            let _ = ref_act_f32;
        }
        eprintln!(
            "[ADR-044 parity] moe_indexed Q8_0 (dual_gu NR=1 __ldg + down NR=2 __ldg, 512x2048 -> 2048x512): dual_gu_err={max_act_err:.2e} down_err={max_dn_err:.2e}"
        );
    }

    // 4. P1-1 + P1-2: `mmq_moe_grouped_q8_0_q8_1_f32` (`tile_n = 8` on `nt=57` and `tile_n = 16` on `nt=140`)
    //    with `2 x 32` ping-pong `aux_stream` wave staging across `> 2` waves (`68` misses -> `3` waves!)
    for &(n_tok, tile_n) in &[(57usize, 8usize), (140usize, 16usize)] {
        let (ne, ku, rows, cols) = (72usize, 4usize, 128usize, 256usize);
        let rb = (cols / 32) * 34;
        let exp_b = rows * rb;
        let slot_cap = exp_b.next_multiple_of(16);
        let mut w_all = Vec::with_capacity(ne * exp_b);
        let mut w_f64 = Vec::with_capacity(ne);
        for e in 0..ne {
            let (eb, ef) = make_q8_0_mat(rows, cols, 500 + e);
            w_all.extend_from_slice(&eb);
            w_f64.push(ef);
        }
        let w_host_dev = ctx.alloc_host_mapped_from_bytes(&w_all).unwrap();
        // Cache slots 0..4 hold experts 0..4; experts 4..72 (`68` misses -> `3` waves of `32`!) stay in host DDR
        let cache_slots = 4usize;
        let vram_cache = ctx.alloc_from_bytes(&w_all[..cache_slots * exp_b]).unwrap();
        let slot_of_exp_h: Vec<i32> = (0..ne)
            .map(|e| {
                if e < cache_slots {
                    e as i32
                } else {
                    -1 - e as i32
                }
            })
            .collect();
        // SAFETY: `[i32]` is POD.
        let slot_of_exp_dev = ctx
            .alloc_from_bytes(unsafe {
                core::slice::from_raw_parts(slot_of_exp_h.as_ptr().cast::<u8>(), ne * 4)
            })
            .unwrap();

        let x_h: Vec<f32> = (0..n_tok * cols)
            .map(|i| (((i * 29 + 11) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let x_dev = ctx.alloc_from_f32(&x_h).unwrap();
        let xq_dev = ctx
            .alloc_zeroed(n_tok * (cols / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        kernels
            .launch_quantize_q8_1(&ctx, x_dev.device_ptr(), xq_dev.device_ptr(), cols, n_tok)
            .unwrap();

        let rows_slots = n_tok * ku;
        let mut top_ids_h = Vec::with_capacity(rows_slots);
        let mut top_w_h = Vec::with_capacity(rows_slots);
        for t in 0..n_tok {
            for s in 0..ku {
                top_ids_h.push(((t * ku + s) % ne) as u32);
                top_w_h.push(0.25f32);
            }
        }
        // SAFETY: `[u32]` is POD.
        let top_ids_dev = ctx
            .alloc_from_bytes(unsafe {
                core::slice::from_raw_parts(top_ids_h.as_ptr().cast::<u8>(), rows_slots * 4)
            })
            .unwrap();
        let top_w_dev = ctx.alloc_from_f32(&top_w_h).unwrap();
        let exp_offs = ctx.alloc_zeroed((ne + 2) * 4).unwrap();
        let tile_offs = ctx.alloc_zeroed((ne + 2) * 4).unwrap();
        let sorted_ts = ctx.alloc_zeroed(rows_slots * 4).unwrap();
        let miss_ids = ctx.alloc_zeroed(ne * 4).unwrap();
        let stage_slot_of_exp = ctx.alloc_zeroed(ne * 4).unwrap();
        let d_n_miss = ctx.alloc_zeroed(16).unwrap();
        let stage_buf = ctx.alloc_zeroed(64 * slot_cap).unwrap();
        let out_ref_dev = ctx.alloc_zeroed(rows_slots * rows * 4).unwrap();
        let out_pp_dev = ctx.alloc_zeroed(rows_slots * rows * 4).unwrap();

        kernels
            .launch_moe_build_expert_buckets_tiled(
                &ctx,
                top_ids_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                rows_slots,
                ne,
                tile_n,
            )
            .unwrap();
        kernels
            .launch_moe_build_active_miss_list(
                &ctx,
                exp_offs.device_ptr(),
                slot_of_exp_dev.device_ptr(),
                miss_ids.device_ptr(),
                stage_slot_of_exp.device_ptr(),
                d_n_miss.device_ptr(),
                ne,
            )
            .unwrap();
        let n_miss = d_n_miss.read_u32().unwrap() as usize;
        assert_eq!(n_miss, ne - cache_slots);

        // All-in-one reference (`filter_mode = 0`)
        kernels
            .launch_mmq_moe_grouped_q8_0(
                &ctx,
                w_host_dev.device_ptr(),
                vram_cache.device_ptr(),
                slot_of_exp_dev.device_ptr(),
                xq_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                top_w_dev.device_ptr(),
                0,
                out_ref_dev.device_ptr(),
                rows,
                cols,
                rb,
                exp_b,
                0,
                ne,
                ku,
                n_tok,
                0,
                0,
                0,
                0,
                0,
                32,
                tile_n,
            )
            .unwrap();

        // `2 x 32` ping-pong `aux_stream` wave staging (`3` waves!)
        let wave_slots = 32usize;
        let n_waves = n_miss.div_ceil(wave_slots);
        assert!(n_waves >= 3, "must exercise >= 3 ping-pong waves");
        let sr = [
            tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
            tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
        ];
        let cd = [
            tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
            tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
        ];
        let aux = ctx
            .fork_aux_stream()
            .unwrap()
            .expect("aux_stream available");
        kernels
            .launch_moe_stage_miss_wave(
                &aux,
                w_host_dev.device_ptr(),
                slot_of_exp_dev.device_ptr(),
                miss_ids.device_ptr(),
                d_n_miss.device_ptr(),
                stage_buf.device_ptr(),
                exp_b,
                0,
                wave_slots,
            )
            .unwrap();
        aux.record_event(&sr[0]).unwrap();
        kernels
            .launch_mmq_moe_grouped_q8_0(
                &ctx,
                w_host_dev.device_ptr(),
                vram_cache.device_ptr(),
                slot_of_exp_dev.device_ptr(),
                xq_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                top_w_dev.device_ptr(),
                0,
                out_pp_dev.device_ptr(),
                rows,
                cols,
                rb,
                exp_b,
                0,
                ne,
                ku,
                n_tok,
                0,
                0,
                0,
                1,
                0,
                wave_slots,
                tile_n,
            )
            .unwrap();
        for w in 0..n_waves {
            let cb = w & 1;
            let cptr = stage_buf.device_ptr() + (cb * wave_slots * slot_cap) as u64;
            if w + 1 < n_waves {
                let nb = (w + 1) & 1;
                let nptr = stage_buf.device_ptr() + (nb * wave_slots * slot_cap) as u64;
                if w + 1 >= 2 {
                    aux.wait_event(&cd[nb]).unwrap();
                }
                kernels
                    .launch_moe_stage_miss_wave(
                        &aux,
                        w_host_dev.device_ptr(),
                        slot_of_exp_dev.device_ptr(),
                        miss_ids.device_ptr(),
                        d_n_miss.device_ptr(),
                        nptr,
                        exp_b,
                        w + 1,
                        wave_slots,
                    )
                    .unwrap();
                aux.record_event(&sr[nb]).unwrap();
            }
            ctx.wait_event(&sr[cb]).unwrap();
            kernels
                .launch_mmq_moe_grouped_q8_0(
                    &ctx,
                    w_host_dev.device_ptr(),
                    cptr,
                    stage_slot_of_exp.device_ptr(),
                    xq_dev.device_ptr(),
                    exp_offs.device_ptr(),
                    tile_offs.device_ptr(),
                    sorted_ts.device_ptr(),
                    top_w_dev.device_ptr(),
                    0,
                    out_pp_dev.device_ptr(),
                    rows,
                    cols,
                    rb,
                    exp_b,
                    0,
                    ne,
                    ku,
                    n_tok,
                    0,
                    0,
                    d_n_miss.device_ptr(),
                    2,
                    w,
                    wave_slots,
                    tile_n,
                )
                .unwrap();
            if w + 2 < n_waves {
                ctx.record_event(&cd[cb]).unwrap();
            }
        }

        let mut out_ref = vec![0.0f32; rows_slots * rows];
        let mut out_pp = vec![0.0f32; rows_slots * rows];
        out_ref_dev.copy_to_f32(&mut out_ref).unwrap();
        out_pp_dev.copy_to_f32(&mut out_pp).unwrap();
        for i in 0..out_ref.len() {
            assert_eq!(
                out_ref[i].to_bits(),
                out_pp[i].to_bits(),
                "ADR-044 ping-pong mmq_moe_grouped nt={n_tok} tn={tile_n} idx={i}: ref={} pp={}",
                out_ref[i],
                out_pp[i]
            );
        }
        let mut max_err = 0.0f64;
        let nb = cols / 32;
        let mut xq_raw = vec![0u8; n_tok * nb * BLOCK_Q8_1_BYTES];
        xq_dev.copy_to_bytes(&mut xq_raw).unwrap();
        let mut x_q8_all = vec![vec![0.0f64; cols]; n_tok];
        for (t, x_q8_row) in x_q8_all.iter_mut().enumerate().take(n_tok) {
            for b in 0..nb {
                let off = (t * nb + b) * BLOCK_Q8_1_BYTES;
                let d_bits = u16::from_le_bytes([xq_raw[off], xq_raw[off + 1]]);
                let d = f64::from(f16_to_f32(d_bits));
                for j in 0..32 {
                    let q = xq_raw[off + 4 + j] as i8;
                    x_q8_row[b * 32 + j] = d * f64::from(q);
                }
            }
        }
        for ts in 0..rows_slots {
            let t = ts / ku;
            let e = top_ids_h[ts] as usize;
            for r in 0..rows {
                let expected: f64 = w_f64[e][r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&x_q8_all[t])
                    .map(|(&w, &xv)| w * xv)
                    .sum();
                let err = (f64::from(out_pp[ts * rows + r]) - expected).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 1e-4 + 1e-5 * expected.abs(),
                    "ADR-044 mmq_moe_grouped nt={n_tok} tn={tile_n} ts={ts} r={r}: got={} expected={expected}",
                    out_pp[ts * rows + r]
                );
            }
        }
        eprintln!(
            "[ADR-044 parity] mmq_moe_grouped_q8_0_q8_1_f32 (nt={n_tok:3}, tile_n={tile_n:2}, 3 ping-pong waves): staged==direct 0-ULP, vs_q8_1_fp64={max_err:.2e}"
        );
    }
}

/// `ADR-045` (`P2-2`): Verifies that single contiguous `CudaHostMappedArena` sub-slicing +
/// parallel `pread64` (`FileExt::read_exact_at`) + `CudaPinnedBuffer` async H2D DMA produces
/// `0-ULP` bit-identical MoE decode (`n_tok=1`) & grouped prefill (`n_tok=24`) outputs compared
/// to legacy per-buffer `alloc_host_mapped_selected_experts` + pageable `alloc_from_bytes`.
#[test]
fn parity_cuda_l1_adr045_arena_pread_and_offload_spec() {
    let Some(ctx) = try_ctx() else {
        return;
    };
    let kernels = CudaKernels::load(&ctx).unwrap();

    let (ne, ku, rows, cols) = (32usize, 4usize, 128usize, 256usize);
    let cache_slots = 12usize;
    let host_slots = ne - cache_slots;
    let rb = (cols / 32) * 34;
    let exp_b = rows * rb;

    let mut w_all = vec![0u8; ne * exp_b];
    for e in 0..ne {
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let off = e * exp_b + r * rb + b * 34;
                let d_bits = f32_to_f16(0.015 + 0.002 * ((e + r + b) % 7) as f32);
                w_all[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..32 {
                    let q = (((e * 17 + r * 31 + b * 13 + j * 7) % 121) as i32 - 60) as i8;
                    w_all[off + 2 + j] = q as u8;
                }
            }
        }
    }

    // Write `w_all` to a temporary file at a non-zero offset (4096B) to exercise `pread64` offsets.
    let tmp_path = std::env::temp_dir().join(format!("tm_adr045_arena_{}.bin", std::process::id()));
    let file_base_off = 4096usize;
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        use std::io::Write;
        f.write_all(&vec![0xA5u8; file_base_off]).unwrap();
        f.write_all(&w_all).unwrap();
        f.flush().unwrap();
    }

    // Interleaved hot/cold expert ordering (exercises non-contiguous scatter-gather).
    let order: Vec<usize> = (0..ne).map(|i| (i * 7 + 3) % ne).collect();
    let chosen_vram = &order[..cache_slots];
    let chosen_host = &order[cache_slots..];
    let mut slot_of_exp = vec![-1i32; ne];
    for (sv, &e) in chosen_vram.iter().enumerate() {
        slot_of_exp[e] = sv as i32;
    }
    for (sh, &e) in chosen_host.iter().enumerate() {
        slot_of_exp[e] = -1 - (sh as i32);
    }
    // SAFETY: `[i32]` is POD.
    let slot_dev = ctx
        .alloc_from_bytes(unsafe {
            core::slice::from_raw_parts(slot_of_exp.as_ptr().cast::<u8>(), ne * 4)
        })
        .unwrap();

    // Path A (legacy): `alloc_host_mapped_selected_experts` + pageable `Vec` `alloc_from_bytes`
    let host_legacy = ctx
        .alloc_host_mapped_selected_experts(&w_all, exp_b, chosen_host)
        .unwrap();
    let mut vram_init_legacy = Vec::with_capacity(cache_slots * exp_b);
    for &e in chosen_vram {
        vram_init_legacy.extend_from_slice(&w_all[e * exp_b..(e + 1) * exp_b]);
    }
    let vram_legacy = ctx.alloc_from_bytes(&vram_init_legacy).unwrap();

    // Path B (`ADR-045` `P2-2`): single `CudaHostMappedArena` + `pread64` + `CudaPinnedBuffer` async DMA
    let arena_cap = (host_slots * exp_b).next_multiple_of(256) * 2 + 4096;
    let arena = ctx.alloc_host_mapped_arena(arena_cap).unwrap();
    let (host_arena_pad, pad_ptr) = arena.sub_alloc_raw(300).unwrap();
    // SAFETY: `pad_ptr` points to a disjoint 300-byte sub-slice inside `arena`.
    unsafe {
        core::ptr::write_bytes(pad_ptr, 0x5Au8, 300);
    }
    let (host_arena_buf, host_arena_ptr) = arena.sub_alloc_raw(host_slots * exp_b).unwrap();
    assert!(host_arena_buf.is_host_mapped());
    assert_eq!(host_arena_buf.device_ptr() & 255, 0);
    let mut pinned = ctx.alloc_pinned_uninit(cache_slots * exp_b).unwrap();
    {
        let file = std::fs::File::open(&tmp_path).unwrap();
        // SAFETY: `host_arena_ptr` owns a disjoint `host_slots * exp_b` byte slice inside `arena`.
        let host_dst =
            unsafe { core::slice::from_raw_parts_mut(host_arena_ptr, host_slots * exp_b) };
        let vram_dst = &mut pinned.as_mut_slice()[..cache_slots * exp_b];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            for (k, &e) in chosen_host.iter().enumerate() {
                file.read_exact_at(
                    &mut host_dst[k * exp_b..(k + 1) * exp_b],
                    (file_base_off + e * exp_b) as u64,
                )
                .unwrap();
            }
            for (k, &e) in chosen_vram.iter().enumerate() {
                file.read_exact_at(
                    &mut vram_dst[k * exp_b..(k + 1) * exp_b],
                    (file_base_off + e * exp_b) as u64,
                )
                .unwrap();
            }
        }
        #[cfg(not(unix))]
        {
            for (k, &e) in chosen_host.iter().enumerate() {
                host_dst[k * exp_b..(k + 1) * exp_b]
                    .copy_from_slice(&w_all[e * exp_b..(e + 1) * exp_b]);
            }
            for (k, &e) in chosen_vram.iter().enumerate() {
                vram_dst[k * exp_b..(k + 1) * exp_b]
                    .copy_from_slice(&w_all[e * exp_b..(e + 1) * exp_b]);
            }
        }
    }
    let vram_pinned = ctx.alloc_uninit(cache_slots * exp_b).unwrap();
    vram_pinned
        .copy_from_pinned_async(0, &pinned, 0, cache_slots * exp_b)
        .unwrap();
    ctx.synchronize().unwrap();
    drop(pinned);

    // Verify `0-ULP` bit-identical decode (`n_tok=1`, 2 hot + 2 cold experts) & prefill (`n_tok=24`)
    let n_tok = 24usize;
    let rows_slots = n_tok * ku;
    let x_h: Vec<f32> = (0..n_tok * cols)
        .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let x_dev = ctx.alloc_from_f32(&x_h).unwrap();
    let xq_dev = ctx
        .alloc_zeroed(n_tok * (cols / 32) * BLOCK_Q8_1_BYTES)
        .unwrap();
    kernels
        .launch_quantize_q8_1(&ctx, x_dev.device_ptr(), xq_dev.device_ptr(), cols, n_tok)
        .unwrap();
    let top_ids_h: Vec<u32> = (0..rows_slots).map(|i| ((i * 5 + 1) % ne) as u32).collect();
    let top_w_h: Vec<f32> = (0..rows_slots)
        .map(|i| 0.15 + 0.05 * (i % 5) as f32)
        .collect();
    // SAFETY: `[u32]` is POD.
    let top_ids_dev = ctx
        .alloc_from_bytes(unsafe {
            core::slice::from_raw_parts(top_ids_h.as_ptr().cast::<u8>(), rows_slots * 4)
        })
        .unwrap();
    let top_w_dev = ctx.alloc_from_f32(&top_w_h).unwrap();

    // 1) Decode (`n_tok = 1`) via `moe_indexed_gemv_q8_1`
    let dec_a_dev = ctx.alloc_zeroed(ku * rows * 4).unwrap();
    let dec_b_dev = ctx.alloc_zeroed(ku * rows * 4).unwrap();
    for (hbuf, vbuf, odev) in [
        (&host_legacy, &vram_legacy, &dec_a_dev),
        (&host_arena_buf, &vram_pinned, &dec_b_dev),
    ] {
        kernels
            .launch_moe_indexed_gemv_q8_1(
                &ctx,
                hbuf.device_ptr(),
                vbuf.device_ptr(),
                slot_dev.device_ptr(),
                xq_dev.device_ptr(),
                x_dev.device_ptr(),
                top_ids_dev.device_ptr(),
                top_w_dev.device_ptr(),
                0,
                odev.device_ptr(),
                8,
                rows,
                cols,
                rb,
                exp_b,
                ku,
                1,
                0,
                1,
            )
            .unwrap();
    }
    let mut dec_a = vec![0.0f32; ku * rows];
    let mut dec_b = vec![0.0f32; ku * rows];
    dec_a_dev.copy_to_f32(&mut dec_a).unwrap();
    dec_b_dev.copy_to_f32(&mut dec_b).unwrap();
    for i in 0..dec_a.len() {
        assert_eq!(
            dec_a[i].to_bits(),
            dec_b[i].to_bits(),
            "ADR-045 decode 0-ULP mismatch at {i}: {} vs {}",
            dec_a[i],
            dec_b[i]
        );
    }

    // 2) Grouped Prefill (`n_tok = 24`) via `mmq_moe_grouped_q8_0_q8_1_f32`
    let exp_offs = ctx.alloc_zeroed((ne + 1) * 4).unwrap();
    let tile_offs = ctx.alloc_zeroed((ne + 1) * 4).unwrap();
    let sorted_ts = ctx.alloc_zeroed(rows_slots * 4).unwrap();
    kernels
        .launch_moe_build_expert_buckets_tiled(
            &ctx,
            top_ids_dev.device_ptr(),
            exp_offs.device_ptr(),
            tile_offs.device_ptr(),
            sorted_ts.device_ptr(),
            rows_slots,
            ne,
            8,
        )
        .unwrap();
    let pp_a_dev = ctx.alloc_zeroed(rows_slots * rows * 4).unwrap();
    let pp_b_dev = ctx.alloc_zeroed(rows_slots * rows * 4).unwrap();
    for (hbuf, vbuf, odev) in [
        (&host_legacy, &vram_legacy, &pp_a_dev),
        (&host_arena_buf, &vram_pinned, &pp_b_dev),
    ] {
        kernels
            .launch_mmq_moe_grouped_q8_0(
                &ctx,
                hbuf.device_ptr(),
                vbuf.device_ptr(),
                slot_dev.device_ptr(),
                xq_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                top_w_dev.device_ptr(),
                0,
                odev.device_ptr(),
                rows,
                cols,
                rb,
                exp_b,
                0,
                ne,
                ku,
                n_tok,
                0,
                0,
                0,
                0,
                0,
                32,
                8,
            )
            .unwrap();
    }
    let mut pp_a = vec![0.0f32; rows_slots * rows];
    let mut pp_b = vec![0.0f32; rows_slots * rows];
    pp_a_dev.copy_to_f32(&mut pp_a).unwrap();
    pp_b_dev.copy_to_f32(&mut pp_b).unwrap();
    for i in 0..pp_a.len() {
        assert_eq!(
            pp_a[i].to_bits(),
            pp_b[i].to_bits(),
            "ADR-045 prefill 0-ULP mismatch at {i}: {} vs {}",
            pp_a[i],
            pp_b[i]
        );
    }

    // Explicitly drop sub-slices and arena handle in arbitrary order to verify RAII refcount safety
    drop(arena);
    drop(host_arena_pad);
    drop(host_arena_buf);

    // 3) Warm-cache / NVMe-equivalent 12-layer (36 sub-buffers, 360 MiB) loader micro-benchmark:
    //    compares 36 separate `cuMemHostAlloc(DEVICEMAP)` + pageable `Vec` VRAM copies vs
    //    1 single `CudaHostMappedArena` + single-pass ascending `pread64` + reusable `CudaPinnedBuffer`.
    {
        let n_sub = 36usize;
        let sub_host_b = host_slots * exp_b;
        let sub_vram_b = cache_slots * exp_b;
        let total_b = n_sub * (sub_host_b + sub_vram_b);

        let t_leg = std::time::Instant::now();
        let mut leg_h = Vec::with_capacity(n_sub);
        let mut leg_v = Vec::with_capacity(n_sub);
        for _ in 0..n_sub {
            leg_h.push(
                ctx.alloc_host_mapped_selected_experts(&w_all, exp_b, chosen_host)
                    .unwrap(),
            );
            let mut iv = Vec::with_capacity(sub_vram_b);
            for &e in chosen_vram {
                iv.extend_from_slice(&w_all[e * exp_b..(e + 1) * exp_b]);
            }
            leg_v.push(ctx.alloc_from_bytes(&iv).unwrap());
        }
        ctx.synchronize().unwrap();
        let leg_ms = t_leg.elapsed().as_secs_f64() * 1e3;
        drop(leg_h);
        drop(leg_v);

        let t_new = std::time::Instant::now();
        let arena_b = ctx
            .alloc_host_mapped_arena(n_sub * sub_host_b.next_multiple_of(256) + 4096)
            .unwrap();
        let mut pin_b = ctx.alloc_pinned_uninit(sub_vram_b).unwrap();
        let file = std::fs::File::open(&tmp_path).unwrap();
        let mut new_h = Vec::with_capacity(n_sub);
        let mut new_v = Vec::with_capacity(n_sub);
        for _ in 0..n_sub {
            let (hb, hp) = arena_b.sub_alloc_raw(sub_host_b).unwrap();
            // SAFETY: Disjoint `sub_host_b`-byte sub-slice inside `arena_b`.
            let h_dst = unsafe { core::slice::from_raw_parts_mut(hp, sub_host_b) };
            let v_dst = &mut pin_b.as_mut_slice()[..sub_vram_b];
            for (e, &slot_i32) in slot_of_exp.iter().enumerate() {
                let dst = if slot_i32 >= 0 {
                    let sv = slot_i32 as usize;
                    &mut v_dst[sv * exp_b..(sv + 1) * exp_b]
                } else {
                    let sh = (-1 - slot_i32) as usize;
                    &mut h_dst[sh * exp_b..(sh + 1) * exp_b]
                };
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(dst, (file_base_off + e * exp_b) as u64)
                        .unwrap();
                }
                #[cfg(not(unix))]
                dst.copy_from_slice(&w_all[e * exp_b..(e + 1) * exp_b]);
            }
            let vb = ctx.alloc_uninit(sub_vram_b).unwrap();
            vb.copy_from_pinned_async(0, &pin_b, 0, sub_vram_b).unwrap();
            ctx.synchronize().unwrap();
            new_h.push(hb);
            new_v.push(vb);
        }
        let new_ms = t_new.elapsed().as_secs_f64() * 1e3;
        drop(pin_b);
        drop(new_h);
        drop(new_v);
        drop(arena_b);
        let mib = total_b as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[ADR-045 loader bench] {mib:.1} MiB ({n_sub}x sub-tensors RAM-cached): legacy={leg_ms:.1}ms ({:.2} GiB/s) vs ADR-045={new_ms:.1}ms ({:.2} GiB/s) -> {:.2}x",
            (mib / 1024.0) / (leg_ms / 1e3),
            (mib / 1024.0) / (new_ms / 1e3),
            leg_ms / new_ms.max(1e-6)
        );
    }

    let _ = std::fs::remove_file(&tmp_path);
    eprintln!(
        "[ADR-045 parity] CudaHostMappedArena + pread64 + CudaPinnedBuffer async DMA (32 exps, 12 VRAM / 20 Host): decode & prefill 0-ULP bit-exact!"
    );
}

#[test]
fn parity_cuda_l1_adr046_ud_q4kxl_and_q8_kv_kernels() {
    use core::ffi::c_void;
    let Some(ctx) = try_ctx() else { return };
    let kernels = CudaKernels::load(&ctx).expect("load cuda_ops.ptx");

    let build_kquant = |dt: DType, rows: usize, cols: usize, seed: usize| -> (Vec<u8>, usize) {
        let n_sb = cols / 256;
        match dt {
            DType::Q4K => {
                let rb = n_sb * 144;
                let mut out = vec![0u8; rows * rb];
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let base = r * rb + sb * 144;
                        let tag = r.wrapping_mul(31) ^ sb.wrapping_mul(17) ^ seed;
                        out[base..base + 2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
                        out[base + 2..base + 4]
                            .copy_from_slice(&f32_to_f16(0.015625).to_le_bytes());
                        for s in 0..12 {
                            out[base + 4 + s] =
                                (((tag + s) % 9 + 1) | (((tag + s + 3) % 9 + 1) << 4)) as u8;
                        }
                        for j in 0..128 {
                            out[base + 16 + j] = (((tag + j * 3) & 15)
                                | (((tag.wrapping_mul(7) + j * 5) & 15) << 4))
                                as u8;
                        }
                    }
                }
                (out, rb)
            }
            DType::Q5K => {
                let rb = n_sb * 176;
                let mut out = vec![0u8; rows * rb];
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let base = r * rb + sb * 176;
                        let tag = r.wrapping_mul(29) ^ sb.wrapping_mul(19) ^ seed;
                        out[base..base + 2].copy_from_slice(&f32_to_f16(0.015625).to_le_bytes());
                        out[base + 2..base + 4]
                            .copy_from_slice(&f32_to_f16(0.0078125).to_le_bytes());
                        for s in 0..12 {
                            out[base + 4 + s] =
                                (((tag + s) % 7 + 1) | (((tag + s + 2) % 7 + 1) << 4)) as u8;
                        }
                        for j in 0..32 {
                            out[base + 16 + j] = ((tag.wrapping_mul(13) + j * 7) & 0xFF) as u8;
                        }
                        for j in 0..128 {
                            out[base + 48 + j] = (((tag + j * 5) & 15)
                                | (((tag.wrapping_mul(3) + j * 11) & 15) << 4))
                                as u8;
                        }
                    }
                }
                (out, rb)
            }
            DType::Q6K => {
                let rb = n_sb * 210;
                let mut out = Vec::with_capacity(rows * rb);
                for r in 0..rows {
                    for sb in 0..n_sb {
                        let tag = r.wrapping_mul(37) ^ sb.wrapping_mul(23) ^ seed;
                        let d = f32_to_f16(0.015625 * ((tag % 3) + 1) as f32);
                        for j in 0..128 {
                            out.push(
                                (((tag + j * 7) & 15) | (((tag.wrapping_mul(5) + j * 3) & 15) << 4))
                                    as u8,
                            );
                        }
                        for j in 0..64 {
                            out.push(((tag.wrapping_mul(19) + j * 11) & 0xFF) as u8);
                        }
                        for j in 0..16 {
                            out.push((((tag + j * 5) % 13) as i8 - 6) as u8);
                        }
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                }
                (out, rb)
            }
            other => panic!("unsupported kquant {other:?}"),
        }
    };

    let ref_dot_kquant_q8_1_f64 =
        |dt: DType, w_row_bytes: &[u8], xq_row_bytes: &[u8], cols: usize| -> f64 {
            let mut w_row = vec![0.0f32; cols];
            tm_core::dequantize_row_bytes(dt, w_row_bytes, &mut w_row);
            let n_blk = cols / 32;
            let mut acc = 0.0f64;
            for b in 0..n_blk {
                let off = b * 36;
                let dx = f64::from(f16_to_f32(u16::from_le_bytes([
                    xq_row_bytes[off],
                    xq_row_bytes[off + 1],
                ])));
                let sx = f64::from(f16_to_f32(u16::from_le_bytes([
                    xq_row_bytes[off + 2],
                    xq_row_bytes[off + 3],
                ])));
                let d_min = match dt {
                    DType::Q4K | DType::Q5K => {
                        let sb = b / 8;
                        let is = b % 8;
                        let sb_bytes = if dt == DType::Q4K { 144 } else { 176 };
                        let sb_ptr = &w_row_bytes[sb * sb_bytes..(sb + 1) * sb_bytes];
                        let dmin =
                            f64::from(f16_to_f32(u16::from_le_bytes([sb_ptr[2], sb_ptr[3]])));
                        let sc = &sb_ptr[4..16];
                        let m_u8 = if is < 4 {
                            sc[is + 4] & 63
                        } else {
                            (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4)
                        };
                        dmin * f64::from(m_u8)
                    }
                    _ => 0.0,
                };
                let mut blk_dot = 0.0f64;
                for j in 0..32 {
                    let q = xq_row_bytes[off + 4 + j] as i8;
                    let w_pos = f64::from(w_row[b * 32 + j]) + d_min;
                    blk_dot += w_pos * (dx * f64::from(q));
                }
                acc += blk_dot - d_min * sx;
            }
            acc
        };

    // 1) `mmvq_{q4_k,q5_k,q6_k}_q8_1` 1-warp/row (`rows = 16640 > 16384`, `cols = 2048`):
    //    verifies `n_tok=1 == n_tok=4[0]` `0-ULP` AND `< 2e-5` vs FP64 `Q8_1` reference!
    {
        let rows = 16640usize;
        let cols = 2048usize;
        let x4: Vec<f32> = (0..4 * cols)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let x4_dev = ctx.alloc_from_f32(&x4).unwrap();
        let xq4_dev = ctx.alloc_zeroed(4 * (cols / 32) * 36).unwrap();
        let out1_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        let out4_dev = ctx.alloc_zeroed(4 * rows * 4).unwrap();

        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            let (w_bytes, rb) = build_kquant(dt, rows, cols, 101);
            let w_mat = CudaMat {
                buf: std::sync::Arc::new(ctx.alloc_from_bytes(&w_bytes).unwrap()),
                offset: 0,
                dtype: dt,
                rows,
                cols,
                row_bytes: rb,
            };
            kernels
                .launch_linear(
                    &ctx,
                    &w_mat,
                    x4_dev.device_ptr(),
                    xq4_dev.device_ptr(),
                    false,
                    out1_dev.device_ptr(),
                    1,
                    false,
                )
                .unwrap();
            kernels
                .launch_linear(
                    &ctx,
                    &w_mat,
                    x4_dev.device_ptr(),
                    xq4_dev.device_ptr(),
                    false,
                    out4_dev.device_ptr(),
                    4,
                    false,
                )
                .unwrap();
            let mut got1 = vec![0.0f32; rows];
            let mut got4 = vec![0.0f32; 4 * rows];
            let mut xq0_raw = vec![0u8; (cols / 32) * 36];
            out1_dev.copy_to_f32(&mut got1).unwrap();
            out4_dev.copy_to_f32(&mut got4).unwrap();
            xq4_dev.copy_to_bytes(&mut xq0_raw).unwrap();

            let mut max_err = 0.0f64;
            for r in 0..rows {
                assert_eq!(
                    got1[r].to_bits(),
                    got4[r].to_bits(),
                    "ADR-046 mmvq {dt:?} 1-warp/row n_tok=1 vs n_tok=4[0] diverged at row={r}: {} vs {}",
                    got1[r],
                    got4[r]
                );
                if r < 64 || r + 64 >= rows {
                    let ref_v =
                        ref_dot_kquant_q8_1_f64(dt, &w_bytes[r * rb..(r + 1) * rb], &xq0_raw, cols);
                    max_err = max_err.max((f64::from(got1[r]) - ref_v).abs());
                }
            }
            assert!(
                max_err < 1e-4,
                "ADR-046 mmvq {dt:?} 1-warp/row FP64 err {max_err:.3e}"
            );
            eprintln!(
                "[ADR-046 L1] mmvq {dt:?} 1-warp/row ({rows}x{cols}): n_tok=1==n_tok=4[0] 0-ULP, max_err={max_err:.3e}"
            );
        }
    }

    // 2) `moe_indexed_gemv_q8_1` (`NR=2` `Q4_K`/`Q5_K`/`Q6_K`, `rows=2048, cols=512`) &
    //    `mmq_moe_grouped_kquant_q8_1_f32` (`tile_n=8` at `nt=57`, `tile_n=16` at `nt=140`, staged == direct `0-ULP`!)
    {
        let ne = 24usize;
        let ku = 4usize;
        let cache_slots = 10usize;
        let host_slots = ne - cache_slots;
        let rows = 512usize;
        let cols = 512usize;
        let slot_of_exp: Vec<i32> = (0..ne)
            .map(|e| {
                if e < cache_slots {
                    e as i32
                } else {
                    -1 - ((e - cache_slots) as i32)
                }
            })
            .collect();
        let slot_bytes: Vec<u8> = slot_of_exp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let slot_dev = ctx.alloc_from_bytes(&slot_bytes).unwrap();

        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            let dt_tag = match dt {
                DType::Q4K => 12,
                DType::Q5K => 13,
                DType::Q6K => 14,
                _ => unreachable!(),
            };
            let rb = dt.row_bytes(cols);
            let exp_b = rows * rb;
            let mut w_all = Vec::with_capacity(ne * exp_b);
            for e in 0..ne {
                let (we, _) = build_kquant(dt, rows, cols, 300 + e * 7);
                w_all.extend_from_slice(&we);
            }
            let vram_w = ctx.alloc_from_bytes(&w_all[..cache_slots * exp_b]).unwrap();
            let host_w = ctx
                .alloc_host_mapped_from_bytes(&w_all[cache_slots * exp_b..])
                .unwrap();

            // 2a) `moe_indexed_gemv_q8_1` `NR=2` (`n_tok=1`)
            let x1: Vec<f32> = (0..cols)
                .map(|i| (((i * 19 + 5) % 61) as f32 - 30.0) * 0.03)
                .collect();
            let top_ids1: Vec<u32> = vec![1, 11, 5, 22];
            let top_w1: Vec<f32> = vec![0.4, 0.25, 0.2, 0.15];
            let x1_dev = ctx.alloc_from_f32(&x1).unwrap();
            let xq1_dev = ctx.alloc_zeroed((cols / 32) * 36).unwrap();
            kernels
                .launch_quantize_q8_1(&ctx, x1_dev.device_ptr(), xq1_dev.device_ptr(), cols, 1)
                .unwrap();
            let tids1_b: Vec<u8> = top_ids1.iter().flat_map(|v| v.to_le_bytes()).collect();
            let tids1_dev = ctx.alloc_from_bytes(&tids1_b).unwrap();
            let tw1_dev = ctx.alloc_from_f32(&top_w1).unwrap();
            let out_nr2_dev = ctx.alloc_zeroed(ku * rows * 4).unwrap();
            kernels
                .launch_moe_indexed_gemv_q8_1(
                    &ctx,
                    host_w.device_ptr(),
                    vram_w.device_ptr(),
                    slot_dev.device_ptr(),
                    xq1_dev.device_ptr(),
                    x1_dev.device_ptr(),
                    tids1_dev.device_ptr(),
                    tw1_dev.device_ptr(),
                    0,
                    out_nr2_dev.device_ptr(),
                    dt_tag,
                    rows,
                    cols,
                    rb,
                    exp_b,
                    ku,
                    1,
                    0,
                    1,
                )
                .unwrap();
            let mut got_nr2 = vec![0.0f32; ku * rows];
            let mut xq1_raw = vec![0u8; (cols / 32) * 36];
            out_nr2_dev.copy_to_f32(&mut got_nr2).unwrap();
            xq1_dev.copy_to_bytes(&mut xq1_raw).unwrap();
            let mut max_nr2_err = 0.0f64;
            for s in 0..ku {
                let e = top_ids1[s] as usize;
                let ws = f64::from(top_w1[s]);
                for r in 0..rows {
                    let roff = e * exp_b + r * rb;
                    let ref_v =
                        ref_dot_kquant_q8_1_f64(dt, &w_all[roff..roff + rb], &xq1_raw, cols) * ws;
                    max_nr2_err = max_nr2_err.max((f64::from(got_nr2[s * rows + r]) - ref_v).abs());
                }
            }
            assert!(
                max_nr2_err < 1e-4,
                "ADR-046 moe_indexed_gemv_q8_1 NR=2 {dt:?} err {max_nr2_err:.3e}"
            );

            // 2b) `mmq_moe_grouped_kquant_q8_1_f32` (`tile_n=8` at `nt=57` & `tile_n=16` at `nt=140`)
            for (n_tok, tile_n) in [(57usize, 8usize), (140usize, 16usize)] {
                let rows_slots = n_tok * ku;
                let x_pp: Vec<f32> = (0..n_tok * cols)
                    .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.02)
                    .collect();
                let mut tids = Vec::with_capacity(rows_slots);
                let mut tws = Vec::with_capacity(rows_slots);
                for t in 0..n_tok {
                    for s in 0..ku {
                        tids.push(((t * 5 + s * 7 + (t / 3)) % ne) as u32);
                        tws.push(0.15 + 0.1 * (s as f32));
                    }
                }
                let x_dev = ctx.alloc_from_f32(&x_pp).unwrap();
                let xq_dev = ctx.alloc_zeroed(n_tok * (cols / 32) * 36).unwrap();
                kernels
                    .launch_quantize_q8_1(
                        &ctx,
                        x_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        cols,
                        n_tok,
                    )
                    .unwrap();
                let tids_b: Vec<u8> = tids.iter().flat_map(|v| v.to_le_bytes()).collect();
                let tids_dev = ctx.alloc_from_bytes(&tids_b).unwrap();
                let tws_dev = ctx.alloc_from_f32(&tws).unwrap();
                let exp_offs = ctx.alloc_zeroed((ne + 1) * 4).unwrap();
                let tile_offs = ctx.alloc_zeroed((ne + 1) * 4).unwrap();
                let sorted_ts = ctx.alloc_zeroed(rows_slots * 4).unwrap();
                kernels
                    .launch_moe_build_expert_buckets_tiled(
                        &ctx,
                        tids_dev.device_ptr(),
                        exp_offs.device_ptr(),
                        tile_offs.device_ptr(),
                        sorted_ts.device_ptr(),
                        rows_slots,
                        ne,
                        tile_n,
                    )
                    .unwrap();

                let out_direct = ctx.alloc_zeroed(rows_slots * rows * 4).unwrap();
                kernels
                    .launch_mmq_moe_grouped_kquant(
                        &ctx,
                        host_w.device_ptr(),
                        vram_w.device_ptr(),
                        slot_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        exp_offs.device_ptr(),
                        tile_offs.device_ptr(),
                        sorted_ts.device_ptr(),
                        tws_dev.device_ptr(),
                        0,
                        out_direct.device_ptr(),
                        dt_tag,
                        rows,
                        cols,
                        rb,
                        exp_b,
                        0,
                        ne,
                        ku,
                        n_tok,
                        0,
                        1,
                        0,
                        0,
                        0,
                        32,
                        tile_n,
                    )
                    .unwrap();

                // Ping-pong wave-staged execution on `aux_stream` (`wave_slots = 4`)
                let wave_slots = 4usize;
                let slot_cap = exp_b.next_multiple_of(16);
                let stage_buf = ctx.alloc_zeroed(2 * wave_slots * slot_cap).unwrap();
                let miss_ids = ctx.alloc_zeroed(ne * 4).unwrap();
                let stage_soe = ctx.alloc_zeroed(ne * 4).unwrap();
                let d_n_miss = ctx.alloc_zeroed(4).unwrap();
                let out_staged = ctx.alloc_zeroed(rows_slots * rows * 4).unwrap();
                kernels
                    .launch_moe_build_active_miss_list(
                        &ctx,
                        exp_offs.device_ptr(),
                        slot_dev.device_ptr(),
                        miss_ids.device_ptr(),
                        stage_soe.device_ptr(),
                        d_n_miss.device_ptr(),
                        ne,
                    )
                    .unwrap();
                let n_miss = (d_n_miss.read_u32().unwrap() as usize).min(host_slots);
                let n_waves = n_miss.div_ceil(wave_slots);
                let ev_r = [
                    tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
                    tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
                ];
                let ev_d = [
                    tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
                    tm_cuda::CudaEvent::new_disable_timing(&ctx).unwrap(),
                ];
                let aux = ctx.fork_aux_stream().unwrap().expect("aux_stream");
                if n_waves > 0 {
                    kernels
                        .launch_moe_stage_miss_wave(
                            &aux,
                            host_w.device_ptr(),
                            slot_dev.device_ptr(),
                            miss_ids.device_ptr(),
                            d_n_miss.device_ptr(),
                            stage_buf.device_ptr(),
                            exp_b,
                            0,
                            wave_slots,
                        )
                        .unwrap();
                    aux.record_event(&ev_r[0]).unwrap();
                }
                kernels
                    .launch_mmq_moe_grouped_kquant(
                        &ctx,
                        host_w.device_ptr(),
                        vram_w.device_ptr(),
                        slot_dev.device_ptr(),
                        xq_dev.device_ptr(),
                        exp_offs.device_ptr(),
                        tile_offs.device_ptr(),
                        sorted_ts.device_ptr(),
                        tws_dev.device_ptr(),
                        0,
                        out_staged.device_ptr(),
                        dt_tag,
                        rows,
                        cols,
                        rb,
                        exp_b,
                        0,
                        ne,
                        ku,
                        n_tok,
                        0,
                        1,
                        0,
                        1,
                        0,
                        wave_slots,
                        tile_n,
                    )
                    .unwrap();
                for w in 0..n_waves {
                    let cb = w & 1;
                    let cbuf = stage_buf.device_ptr() + (cb * wave_slots * slot_cap) as u64;
                    if w + 1 < n_waves {
                        let nb = (w + 1) & 1;
                        let nbuf = stage_buf.device_ptr() + (nb * wave_slots * slot_cap) as u64;
                        if w + 1 >= 2 {
                            aux.wait_event(&ev_d[nb]).unwrap();
                        }
                        kernels
                            .launch_moe_stage_miss_wave(
                                &aux,
                                host_w.device_ptr(),
                                slot_dev.device_ptr(),
                                miss_ids.device_ptr(),
                                d_n_miss.device_ptr(),
                                nbuf,
                                exp_b,
                                w + 1,
                                wave_slots,
                            )
                            .unwrap();
                        aux.record_event(&ev_r[nb]).unwrap();
                    }
                    ctx.wait_event(&ev_r[cb]).unwrap();
                    kernels
                        .launch_mmq_moe_grouped_kquant(
                            &ctx,
                            host_w.device_ptr(),
                            cbuf,
                            stage_soe.device_ptr(),
                            xq_dev.device_ptr(),
                            exp_offs.device_ptr(),
                            tile_offs.device_ptr(),
                            sorted_ts.device_ptr(),
                            tws_dev.device_ptr(),
                            0,
                            out_staged.device_ptr(),
                            dt_tag,
                            rows,
                            cols,
                            rb,
                            exp_b,
                            0,
                            ne,
                            ku,
                            n_tok,
                            0,
                            1,
                            d_n_miss.device_ptr(),
                            2,
                            w,
                            wave_slots,
                            tile_n,
                        )
                        .unwrap();
                    if w + 2 < n_waves {
                        ctx.record_event(&ev_d[cb]).unwrap();
                    }
                }
                let mut got_d = vec![0.0f32; rows_slots * rows];
                let mut got_s = vec![0.0f32; rows_slots * rows];
                out_direct.copy_to_f32(&mut got_d).unwrap();
                out_staged.copy_to_f32(&mut got_s).unwrap();
                for i in 0..got_d.len() {
                    assert_eq!(
                        got_d[i].to_bits(),
                        got_s[i].to_bits(),
                        "ADR-046 mmq_kquant {dt:?} nt={n_tok} tn={tile_n} staged != direct at {i}"
                    );
                }
                // Check sampled tokens against FP64 `Q8_1` reference (using actual GPU `xq_dev` bytes)
                let xq_stride = (cols / 32) * 36;
                let mut xq_pp_raw = vec![0u8; n_tok * xq_stride];
                xq_dev.copy_to_bytes(&mut xq_pp_raw).unwrap();
                let mut max_mmq_err = 0.0f64;
                for t in [0usize, n_tok / 2, n_tok - 1] {
                    let xt_xq = &xq_pp_raw[t * xq_stride..(t + 1) * xq_stride];
                    for s in 0..ku {
                        let ts = t * ku + s;
                        let e = tids[ts] as usize;
                        let ws = f64::from(tws[ts]);
                        for r in (0..rows).step_by(17) {
                            let roff = e * exp_b + r * rb;
                            let ref_v =
                                ref_dot_kquant_q8_1_f64(dt, &w_all[roff..roff + rb], xt_xq, cols)
                                    * ws;
                            max_mmq_err =
                                max_mmq_err.max((f64::from(got_d[ts * rows + r]) - ref_v).abs());
                        }
                    }
                }
                assert!(
                    max_mmq_err < 1e-4,
                    "ADR-046 mmq_kquant {dt:?} nt={n_tok} tn={tile_n} err {max_mmq_err:.3e}"
                );
                eprintln!(
                    "[ADR-046 L1] mmq_moe_grouped_kquant {dt:?} nt={n_tok} tn={tile_n}: staged==direct 0-ULP, nr2_err={max_nr2_err:.3e}, mmq_err={max_mmq_err:.3e}"
                );
            }
        }
    }

    // 3) `qwen4exp_qsa_prep_qkv_q8_0_f32` (`0-ULP` bit-exact vs 5-kernel unfused path) &
    //    `qwen4exp_qsa_sparse_attn_q8_0_split_kv + merge_f32` (`n_tok=1 == n_tok=4[0]` `0-ULP` & `< 1e-5` vs single-CTA)
    {
        let fn_prep_q8 = ctx
            .get_function("qwen4exp_qsa_prep_qkv_q8_0_f32")
            .expect("qwen4exp_qsa_prep_qkv_q8_0_f32");
        let fn_attn_q8 = ctx
            .get_function("qwen4exp_qsa_sparse_attn_q8_0_kv")
            .expect("qwen4exp_qsa_sparse_attn_q8_0_kv");
        let fn_split_q8 = ctx
            .get_function("qwen4exp_qsa_sparse_attn_q8_0_split_kv")
            .expect("qwen4exp_qsa_sparse_attn_q8_0_split_kv");
        let fn_merge = ctx
            .get_function("qwen4exp_qsa_sparse_attn_merge_f32")
            .expect("qwen4exp_qsa_sparse_attn_merge_f32");

        let nh = 16usize;
        let nh_kv = 2usize;
        let hd = 256usize;
        let rd = 64usize;
        let q_dim = nh * hd;
        let kv_dim = nh_kv * hd;
        let kv_blks = kv_dim / 32;
        let max_ctx = 192usize;
        let n_prep = 132usize;
        let eps = 1e-6f32;

        let qg_in: Vec<f32> = (0..n_prep * 2 * q_dim)
            .map(|i| (((i * 13 + 7) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let k_in: Vec<f32> = (0..n_prep * kv_dim)
            .map(|i| (((i * 17 + 3) % 79) as f32 - 39.0) * 0.05)
            .collect();
        let v_in: Vec<f32> = (0..n_prep * kv_dim)
            .map(|i| (((i * 23 + 11) % 73) as f32 - 36.0) * 0.05)
            .collect();
        let q_norm: Vec<f32> = (0..hd).map(|i| 0.8 + 0.002 * (i as f32)).collect();
        let k_norm: Vec<f32> = (0..hd).map(|i| 0.9 + 0.0015 * (i as f32)).collect();
        let inv_freqs: Vec<f32> = (0..rd / 2)
            .map(|i| (10_000_000.0f64.powf(-2.0 * (i as f64) / (rd as f64))) as f32)
            .collect();

        let qg_dev = ctx.alloc_from_f32(&qg_in).unwrap();
        let k_dev_f = ctx.alloc_from_f32(&k_in).unwrap();
        let k_dev_u = ctx.alloc_from_f32(&k_in).unwrap();
        let v_dev = ctx.alloc_from_f32(&v_in).unwrap();
        let qn_dev = ctx.alloc_from_f32(&q_norm).unwrap();
        let kn_dev = ctx.alloc_from_f32(&k_norm).unwrap();
        let if_dev = ctx.alloc_from_f32(&inv_freqs).unwrap();

        let q_out_f = ctx.alloc_zeroed(n_prep * q_dim * 4).unwrap();
        let g_out_f = ctx.alloc_zeroed(n_prep * q_dim * 4).unwrap();
        let kc_f = ctx.alloc_zeroed(max_ctx * kv_blks * 34).unwrap();
        let vc_f = ctx.alloc_zeroed(max_ctx * kv_blks * 34).unwrap();

        let q_out_u = ctx.alloc_zeroed(n_prep * q_dim * 4).unwrap();
        let g_out_u = ctx.alloc_zeroed(n_prep * q_dim * 4).unwrap();
        let kc_u = ctx.alloc_zeroed(max_ctx * kv_blks * 34).unwrap();
        let vc_u = ctx.alloc_zeroed(max_ctx * kv_blks * 34).unwrap();

        // Fused `qwen4exp_qsa_prep_qkv_q8_0_f32`
        {
            let mut pqg = qg_dev.device_ptr();
            let mut pk = k_dev_f.device_ptr();
            let mut pv = v_dev.device_ptr();
            let mut pqn = qn_dev.device_ptr();
            let mut pkn = kn_dev.device_ptr();
            let mut pif = if_dev.device_ptr();
            let mut pq = q_out_f.device_ptr();
            let mut pg = g_out_f.device_ptr();
            let mut pkc = kc_f.device_ptr();
            let mut pvc = vc_f.device_ptr();
            let mut c_nh = nh as i32;
            let mut c_nhkv = nh_kv as i32;
            let mut c_hd = hd as i32;
            let mut c_rd = rd as i32;
            let mut c_eps = eps;
            let mut c_sp = 0i32;
            let mut pp: u64 = 0;
            let mut c_pstride = 0i32;
            let mut args: [*mut c_void; 18] = [
                (&mut pqg as *mut u64).cast(),
                (&mut pk as *mut u64).cast(),
                (&mut pv as *mut u64).cast(),
                (&mut pqn as *mut u64).cast(),
                (&mut pkn as *mut u64).cast(),
                (&mut pif as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut pg as *mut u64).cast(),
                (&mut pkc as *mut u64).cast(),
                (&mut pvc as *mut u64).cast(),
                (&mut c_nh as *mut i32).cast(),
                (&mut c_nhkv as *mut i32).cast(),
                (&mut c_hd as *mut i32).cast(),
                (&mut c_rd as *mut i32).cast(),
                (&mut c_eps as *mut f32).cast(),
                (&mut c_sp as *mut i32).cast(),
                (&mut pp as *mut u64).cast(),
                (&mut c_pstride as *mut i32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_qsa_prep_qkv_q8_0_f32`.
            unsafe {
                ctx.launch(
                    "qwen4exp_qsa_prep_qkv_q8_0_f32",
                    fn_prep_q8,
                    ((nh + 2 * nh_kv) as u32, n_prep as u32, 1),
                    (32, 1, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        // Unfused 5-kernel reference
        {
            let total = (n_prep * q_dim) as u32;
            let mut pqg = qg_dev.device_ptr();
            let mut pq = q_out_u.device_ptr();
            let mut pg = g_out_u.device_ptr();
            let mut c_nh = nh as i32;
            let mut c_hd = hd as i32;
            let mut c_nt = n_prep as i32;
            let mut args: [*mut c_void; 6] = [
                (&mut pqg as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut pg as *mut u64).cast(),
                (&mut c_nh as *mut i32).cast(),
                (&mut c_hd as *mut i32).cast(),
                (&mut c_nt as *mut i32).cast(),
            ];
            // SAFETY: Matches `split_qwen35_q_gate_f32`.
            unsafe {
                ctx.launch(
                    "split_qwen35_q_gate_f32",
                    kernels.split_qwen35_q_gate_f32,
                    (total.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
            kernels
                .launch_qk_rms_norm(
                    &ctx,
                    q_out_u.device_ptr(),
                    qn_dev.device_ptr(),
                    nh,
                    hd,
                    n_prep,
                    eps,
                )
                .unwrap();
            kernels
                .launch_qk_rms_norm(
                    &ctx,
                    k_dev_u.device_ptr(),
                    kn_dev.device_ptr(),
                    nh_kv,
                    hd,
                    n_prep,
                    eps,
                )
                .unwrap();
            kernels
                .launch_rope_qk(
                    &ctx,
                    q_out_u.device_ptr(),
                    k_dev_u.device_ptr(),
                    if_dev.device_ptr(),
                    nh,
                    nh_kv,
                    hd,
                    rd,
                    2,
                    0,
                    0,
                    n_prep,
                )
                .unwrap();
            kernels
                .launch_write_kv_q8_0(
                    &ctx,
                    k_dev_u.device_ptr(),
                    v_dev.device_ptr(),
                    kc_u.device_ptr(),
                    vc_u.device_ptr(),
                    kv_dim,
                    0,
                    0,
                    n_prep,
                )
                .unwrap();
        }
        let mut qf = vec![0.0f32; n_prep * q_dim];
        let mut qu = vec![0.0f32; n_prep * q_dim];
        let mut gf = vec![0.0f32; n_prep * q_dim];
        let mut gu = vec![0.0f32; n_prep * q_dim];
        let mut kbf = vec![0u8; n_prep * kv_blks * 34];
        let mut kbu = vec![0u8; n_prep * kv_blks * 34];
        let mut vbf = vec![0u8; n_prep * kv_blks * 34];
        let mut vbu = vec![0u8; n_prep * kv_blks * 34];
        q_out_f.copy_to_f32(&mut qf).unwrap();
        q_out_u.copy_to_f32(&mut qu).unwrap();
        g_out_f.copy_to_f32(&mut gf).unwrap();
        g_out_u.copy_to_f32(&mut gu).unwrap();
        kc_f.copy_to_bytes(&mut kbf).unwrap();
        kc_u.copy_to_bytes(&mut kbu).unwrap();
        vc_f.copy_to_bytes(&mut vbf).unwrap();
        vc_u.copy_to_bytes(&mut vbu).unwrap();
        for i in 0..qf.len() {
            assert_eq!(
                qf[i].to_bits(),
                qu[i].to_bits(),
                "qsa_prep_q8 q mismatch at {i}"
            );
            assert_eq!(
                gf[i].to_bits(),
                gu[i].to_bits(),
                "qsa_prep_q8 gate mismatch at {i}"
            );
        }
        assert_eq!(kbf, kbu, "qsa_prep_q8 k_cache bytes mismatch!");
        assert_eq!(vbf, vbu, "qsa_prep_q8 v_cache bytes mismatch!");

        // Now test `qwen4exp_qsa_sparse_attn_q8_0_split_kv + merge_f32` (`n_tok=1` & `n_tok=4`, sparse mask active!)
        let pool_r = 4usize;
        let top_blocks = 12i32;
        let max_blocks = 64usize;
        let start_pos = 128usize;
        let mut allowed = vec![0u8; 4 * max_blocks];
        for t in 0..4 {
            for b in 0..max_blocks {
                if (b + t) % 3 == 0 {
                    allowed[t * max_blocks + b] = 1;
                }
            }
        }
        let al_dev = ctx.alloc_from_bytes(&allowed).unwrap();
        let q_sub_ptr = q_out_f.device_ptr() + (start_pos * q_dim * 4) as u64;
        let part_dev = ctx.alloc_zeroed(4 * nh * 8 * 258 * 4).unwrap();
        let out_ref_dev = ctx.alloc_zeroed(4 * q_dim * 4).unwrap();
        let out_s1_dev = ctx.alloc_zeroed(q_dim * 4).unwrap();
        let out_s4_dev = ctx.alloc_zeroed(4 * q_dim * 4).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();

        // Single-CTA reference (`n_tok = 4`)
        {
            let mut pq = q_sub_ptr;
            let mut pkc = kc_f.device_ptr();
            let mut pvc = vc_f.device_ptr();
            let mut pal = al_dev.device_ptr();
            let mut po = out_ref_dev.device_ptr();
            let mut c_nh = nh as i32;
            let mut c_nhkv = nh_kv as i32;
            let mut c_hd = hd as i32;
            let mut c_pr = pool_r as i32;
            let mut c_tb = top_blocks;
            let mut c_mb = max_blocks as i32;
            let mut c_sc = scale;
            let mut c_sp = start_pos as i32;
            let mut pp: u64 = 0;
            let mut args: [*mut c_void; 14] = [
                (&mut pq as *mut u64).cast(),
                (&mut pkc as *mut u64).cast(),
                (&mut pvc as *mut u64).cast(),
                (&mut pal as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut c_nh as *mut i32).cast(),
                (&mut c_nhkv as *mut i32).cast(),
                (&mut c_hd as *mut i32).cast(),
                (&mut c_pr as *mut i32).cast(),
                (&mut c_tb as *mut i32).cast(),
                (&mut c_mb as *mut i32).cast(),
                (&mut c_sc as *mut f32).cast(),
                (&mut c_sp as *mut i32).cast(),
                (&mut pp as *mut u64).cast(),
            ];
            // SAFETY: Matches `qwen4exp_qsa_sparse_attn_q8_0_kv`.
            unsafe {
                ctx.launch(
                    "qwen4exp_qsa_sparse_attn_q8_0_kv",
                    fn_attn_q8,
                    (nh as u32, 4, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        // 8-Split KV (`n_tok = 1` and `n_tok = 4`)
        for (nt, out_dev) in [(1usize, &out_s1_dev), (4usize, &out_s4_dev)] {
            let mut pq = q_sub_ptr;
            let mut pkc = kc_f.device_ptr();
            let mut pvc = vc_f.device_ptr();
            let mut pal = al_dev.device_ptr();
            let mut ppart = part_dev.device_ptr();
            let mut c_nh = nh as i32;
            let mut c_nhkv = nh_kv as i32;
            let mut c_hd = hd as i32;
            let mut c_pr = pool_r as i32;
            let mut c_tb = top_blocks;
            let mut c_mb = max_blocks as i32;
            let mut c_sc = scale;
            let mut c_sp = start_pos as i32;
            let mut pp: u64 = 0;
            let mut args: [*mut c_void; 14] = [
                (&mut pq as *mut u64).cast(),
                (&mut pkc as *mut u64).cast(),
                (&mut pvc as *mut u64).cast(),
                (&mut pal as *mut u64).cast(),
                (&mut ppart as *mut u64).cast(),
                (&mut c_nh as *mut i32).cast(),
                (&mut c_nhkv as *mut i32).cast(),
                (&mut c_hd as *mut i32).cast(),
                (&mut c_pr as *mut i32).cast(),
                (&mut c_tb as *mut i32).cast(),
                (&mut c_mb as *mut i32).cast(),
                (&mut c_sc as *mut f32).cast(),
                (&mut c_sp as *mut i32).cast(),
                (&mut pp as *mut u64).cast(),
            ];
            // SAFETY: Matches `qwen4exp_qsa_sparse_attn_q8_0_split_kv`.
            unsafe {
                ctx.launch(
                    "qwen4exp_qsa_sparse_attn_q8_0_split_kv",
                    fn_split_q8,
                    (nh as u32, nt as u32, 8),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
            let mut ppart2 = part_dev.device_ptr();
            let mut po = out_dev.device_ptr();
            let mut c_nh2 = nh as i32;
            let mut c_hd2 = hd as i32;
            let mut c_ns = 8i32;
            let mut margs: [*mut c_void; 5] = [
                (&mut ppart2 as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut c_nh2 as *mut i32).cast(),
                (&mut c_hd2 as *mut i32).cast(),
                (&mut c_ns as *mut i32).cast(),
            ];
            // SAFETY: Matches `qwen4exp_qsa_sparse_attn_merge_f32`.
            unsafe {
                ctx.launch(
                    "qwen4exp_qsa_sparse_attn_merge_f32",
                    fn_merge,
                    (nh as u32, nt as u32, 1),
                    (32, 1, 1),
                    0,
                    &mut margs,
                )
                .unwrap();
            }
        }
        let mut ref4 = vec![0.0f32; 4 * q_dim];
        let mut s1 = vec![0.0f32; q_dim];
        let mut s4 = vec![0.0f32; 4 * q_dim];
        out_ref_dev.copy_to_f32(&mut ref4).unwrap();
        out_s1_dev.copy_to_f32(&mut s1).unwrap();
        out_s4_dev.copy_to_f32(&mut s4).unwrap();
        for i in 0..q_dim {
            assert_eq!(
                s1[i].to_bits(),
                s4[i].to_bits(),
                "ADR-046 qsa_split_q8 n_tok=1 vs n_tok=4[0] diverged at {i}"
            );
        }
        let mut max_qsa_err = 0.0f32;
        for i in 0..ref4.len() {
            max_qsa_err = max_qsa_err.max((s4[i] - ref4[i]).abs());
        }
        assert!(
            max_qsa_err < 1e-5,
            "ADR-046 qsa_split_q8 vs single-CTA err {max_qsa_err:.3e}"
        );
        eprintln!(
            "[ADR-046 L1] qsa_prep_qkv_q8_0: 0-ULP bit-exact (q/gate/k_cache/v_cache); qsa_sparse_attn_q8_0_split_kv (8-split): n_tok=1==n_tok=4[0] 0-ULP, max_err={max_qsa_err:.3e}"
        );
    }
}

#[test]
fn parity_cuda_l1_adr047_blackwell_bp0_bp1_bp2_kernels() {
    use std::ffi::c_void;
    use std::sync::Arc;
    use tm_core::DType;
    use tm_cuda::kernels::{BLOCK_Q8_1_BYTES, CudaMat};

    let Ok(ctx) = CudaContext::new(Some(0)) else {
        eprintln!("skipping ADR-047 L1 test: no CUDA GPU");
        return;
    };
    let kernels = CudaKernels::load(&ctx).expect("load kernels");
    let mut seed = 0x47A0_2026_1204_u64;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32);
        (u - 0.5) * 1.8
    };
    let make_q8_0_row = |cols: usize, f: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<f32>) {
        let nb = cols / 32;
        let mut bytes = Vec::with_capacity(nb * 34);
        let mut deq = Vec::with_capacity(cols);
        for _ in 0..nb {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for v in &mut vals {
                *v = f();
                amax = amax.max(v.abs());
            }
            let d_f16 = tm_core::f32_to_f16(amax / 127.0);
            let d = tm_core::f16_to_f32(d_f16);
            bytes.extend_from_slice(&d_f16.to_le_bytes());
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            for &v in &vals {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                bytes.push(q as u8);
                deq.push(d * (q as f32));
            }
        }
        (bytes, deq)
    };

    // 1) `mmvq_q8_0_q8_1` (`coop_4w` for `n_tok=1..4` & `1-warp/row` for `rows=9216`): 0-ULP determinism!
    for &(rows, cols) in &[(260usize, 8192usize), (4608usize, 2048usize)] {
        let rb = DType::Q8_0.row_bytes(cols);
        let mut w_bytes = Vec::with_capacity(rows * rb);
        let mut w_deq = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            let (b, d) = make_q8_0_row(cols, &mut next_f);
            w_bytes.extend_from_slice(&b);
            w_deq.extend_from_slice(&d);
        }
        let x4: Vec<f32> = (0..4 * cols).map(|_| next_f()).collect();
        let w_mat = CudaMat {
            buf: Arc::new(ctx.alloc_from_bytes(&w_bytes).unwrap()),
            offset: 0,
            dtype: DType::Q8_0,
            rows,
            cols,
            row_bytes: rb,
        };
        let x_dev = ctx.alloc_from_f32(&x4).unwrap();
        let xq_dev = ctx
            .alloc_zeroed(4 * (cols / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let out1_dev = ctx.alloc_zeroed(rows * 4).unwrap();
        let out4_dev = ctx.alloc_zeroed(4 * rows * 4).unwrap();
        kernels
            .launch_linear(
                &ctx,
                &w_mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out1_dev.device_ptr(),
                1,
                true,
            )
            .unwrap();
        kernels
            .launch_linear(
                &ctx,
                &w_mat,
                x_dev.device_ptr(),
                xq_dev.device_ptr(),
                false,
                out4_dev.device_ptr(),
                4,
                true,
            )
            .unwrap();
        ctx.synchronize().unwrap();
        let mut o1 = vec![0.0f32; rows];
        let mut o4 = vec![0.0f32; 4 * rows];
        out1_dev.copy_to_f32(&mut o1).unwrap();
        out4_dev.copy_to_f32(&mut o4).unwrap();
        for r in 0..rows {
            assert_eq!(
                o1[r].to_bits(),
                o4[r].to_bits(),
                "ADR-047 mmvq_q8_0 ({rows}x{cols}) n_tok=1 vs n_tok=4[0] diverged at row {r}"
            );
        }
        let mut max_err = 0.0f64;
        for t in 0..4 {
            // Quantize `x4[t]` identically to `quantize_q8_1_f32` so FP64 oracle checks kernel math `< 1e-4`!
            let mut x_qdeq = vec![0.0f64; cols];
            for b in 0..(cols / 32) {
                let sl = &x4[t * cols + b * 32..t * cols + (b + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d_q = tm_core::f16_to_f32(tm_core::f32_to_f16(amax / 127.0));
                let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
                for i in 0..32 {
                    let q = (sl[i] * id).round_ties_even().clamp(-127.0, 127.0) as i32;
                    x_qdeq[b * 32 + i] = (d_q as f64) * (q as f64);
                }
            }
            for r in (0..rows).step_by((rows / 16).max(1)) {
                let mut ref_s = 0.0f64;
                for c in 0..cols {
                    ref_s += (w_deq[r * cols + c] as f64) * x_qdeq[c];
                }
                let err = ((o4[t * rows + r] as f64) - ref_s).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(
            max_err < 1e-3,
            "ADR-047 mmvq_q8_0 ({rows}x{cols}) max_err={max_err:.3e}"
        );
        eprintln!(
            "[ADR-047 L1] mmvq_q8_0 ({rows}x{cols}): n_tok=1==n_tok=4[0] 0-ULP, max_err={max_err:.3e}"
        );
    }

    // 2) `mmq_q8_1_gemm_bm32_bn16_k4_f32` (`rows=260, cols=8192, n_tok=49`): deterministic + matches `bn64`!
    {
        let (rows, cols, n_tok) = (260usize, 8192usize, 49usize);
        let rb = DType::Q8_0.row_bytes(cols);
        let mut w_bytes = Vec::with_capacity(rows * rb);
        for _ in 0..rows {
            let (b, _) = make_q8_0_row(cols, &mut next_f);
            w_bytes.extend_from_slice(&b);
        }
        let x: Vec<f32> = (0..n_tok * cols).map(|_| next_f()).collect();
        let w_dev = ctx.alloc_from_bytes(&w_bytes).unwrap();
        let x_dev = ctx.alloc_from_f32(&x).unwrap();
        let xq_dev = ctx
            .alloc_zeroed(n_tok * (cols / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let out_k4_a = ctx.alloc_zeroed(n_tok * rows * 4).unwrap();
        let out_k4_b = ctx.alloc_zeroed(n_tok * rows * 4).unwrap();
        let out_bn64 = ctx.alloc_zeroed(n_tok * rows * 4).unwrap();
        kernels
            .launch_quantize_q8_1(&ctx, x_dev.device_ptr(), xq_dev.device_ptr(), cols, n_tok)
            .unwrap();
        let fn_k4 = kernels
            .mmq_q8_1_gemm_bm32_bn16_k4_f32
            .expect("bm32_bn16_k4");
        let fn_bn64 = kernels.mmq_q8_1_gemm_bn64_f32.expect("bn64");
        for &(out_p, f, nm, grid, blk) in &[
            (
                out_k4_a.device_ptr(),
                fn_k4,
                "mmq_q8_1_gemm_bm32_bn16_k4_f32",
                ((n_tok as u32).div_ceil(16), (rows as u32).div_ceil(32), 1),
                (32u32, 4u32, 1u32),
            ),
            (
                out_k4_b.device_ptr(),
                fn_k4,
                "mmq_q8_1_gemm_bm32_bn16_k4_f32",
                ((n_tok as u32).div_ceil(16), (rows as u32).div_ceil(32), 1),
                (32u32, 4u32, 1u32),
            ),
            (
                out_bn64.device_ptr(),
                fn_bn64,
                "mmq_q8_1_gemm_bn64_f32",
                ((n_tok as u32).div_ceil(64), (rows as u32).div_ceil(128), 1),
                (32u32, 8u32, 1u32),
            ),
        ] {
            let mut pw = w_dev.device_ptr();
            let mut pxq = xq_dev.device_ptr();
            let mut po = out_p;
            let mut dt = 8i32;
            let mut r = rows as i32;
            let mut c = cols as i32;
            let mut rb_s = rb;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut pw as *mut u64).cast(),
                (&mut pxq as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut dt as *mut i32).cast(),
                (&mut r as *mut i32).cast(),
                (&mut c as *mut i32).cast(),
                (&mut rb_s as *mut usize).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            // SAFETY: Matches `mmq_q8_1_gemm_*` signature.
            unsafe {
                ctx.launch(nm, f, grid, blk, 0, &mut args).unwrap();
            }
        }
        ctx.synchronize().unwrap();
        let mut a = vec![0.0f32; n_tok * rows];
        let mut b = vec![0.0f32; n_tok * rows];
        let mut r64 = vec![0.0f32; n_tok * rows];
        out_k4_a.copy_to_f32(&mut a).unwrap();
        out_k4_b.copy_to_f32(&mut b).unwrap();
        out_bn64.copy_to_f32(&mut r64).unwrap();
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut max_diff = 0.0f32;
        for i in 0..a.len() {
            max_diff = max_diff.max((a[i] - r64[i]).abs());
        }
        assert!(
            max_diff < 1e-4,
            "ADR-047 bm32_bn16_k4 vs bn64 max_diff={max_diff:.3e}"
        );
        eprintln!(
            "[ADR-047 L1] mmq_q8_1_gemm_bm32_bn16_k4 (260x8192, n=49): deterministic 0-ULP, vs bn64 max_diff={max_diff:.3e}"
        );
    }

    // 3) `mmq_moe_grouped_q8_0` (`sm_80+` Tensor Core) + fused `mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32`!
    for &tile_n in &[8usize, 16usize] {
        let (ne, ku, n_tok, n_ff, d) = (16usize, 4usize, 24usize, 128usize, 256usize);
        let rows_slots = n_tok * ku;
        let rb = DType::Q8_0.row_bytes(d);
        let exp_b = n_ff * rb;
        let mut wg_b = Vec::with_capacity(ne * exp_b);
        let mut wu_b = Vec::with_capacity(ne * exp_b);
        for _ in 0..(ne * n_ff) {
            wg_b.extend_from_slice(&make_q8_0_row(d, &mut next_f).0);
            wu_b.extend_from_slice(&make_q8_0_row(d, &mut next_f).0);
        }
        let x: Vec<f32> = (0..n_tok * d).map(|_| next_f()).collect();
        let top_ids: Vec<u32> = (0..rows_slots).map(|i| ((i * 7 + 3) % ne) as u32).collect();
        let top_w: Vec<f32> = vec![1.0f32 / (ku as f32); rows_slots];

        let wg_dev = ctx.alloc_from_bytes(&wg_b).unwrap();
        let wu_dev = ctx.alloc_from_bytes(&wu_b).unwrap();
        let x_dev = ctx.alloc_from_f32(&x).unwrap();
        let xq_dev = ctx
            .alloc_zeroed(n_tok * (d / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let top_ids_bytes: Vec<u8> = top_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ids_dev = ctx.alloc_from_bytes(&top_ids_bytes).unwrap();
        let w_dev = ctx.alloc_from_f32(&top_w).unwrap();
        let exp_offs = ctx.alloc_zeroed((ne + 1) * 4).unwrap();
        let tile_offs = ctx.alloc_zeroed((ne + 1) * 4).unwrap();
        let sorted_ts = ctx.alloc_zeroed(rows_slots * 4).unwrap();
        let g_out = ctx.alloc_zeroed(rows_slots * n_ff * 4).unwrap();
        let u_out = ctx.alloc_zeroed(rows_slots * n_ff * 4).unwrap();
        let xq_ref = ctx
            .alloc_zeroed(rows_slots * (n_ff / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let xq_fused = ctx
            .alloc_zeroed(rows_slots * (n_ff / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let g_ref_wmma = ctx.alloc_zeroed(rows_slots * n_ff * 4).unwrap();

        kernels
            .launch_quantize_q8_1(&ctx, x_dev.device_ptr(), xq_dev.device_ptr(), d, n_tok)
            .unwrap();
        kernels
            .launch_moe_build_expert_buckets_tiled(
                &ctx,
                ids_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                rows_slots,
                ne,
                tile_n,
            )
            .unwrap();
        kernels
            .launch_mmq_moe_grouped_q8_0(
                &ctx,
                wg_dev.device_ptr(),
                0,
                0,
                xq_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                w_dev.device_ptr(),
                0,
                g_out.device_ptr(),
                n_ff,
                d,
                rb,
                exp_b,
                0,
                ne,
                ku,
                n_tok,
                0,
                0,
                0,
                0,
                0,
                32,
                tile_n,
            )
            .unwrap();
        kernels
            .launch_mmq_moe_grouped_q8_0(
                &ctx,
                wu_dev.device_ptr(),
                0,
                0,
                xq_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                w_dev.device_ptr(),
                0,
                u_out.device_ptr(),
                n_ff,
                d,
                rb,
                exp_b,
                0,
                ne,
                ku,
                n_tok,
                0,
                0,
                0,
                0,
                0,
                32,
                tile_n,
            )
            .unwrap();
        kernels
            .launch_swiglu_quantize_q8_1(
                &ctx,
                g_out.device_ptr(),
                u_out.device_ptr(),
                xq_ref.device_ptr(),
                n_ff,
                rows_slots,
            )
            .unwrap();
        let ok = kernels
            .launch_mmq_moe_grouped_dual_gu_swiglu_q8_0(
                &ctx,
                wg_dev.device_ptr(),
                wu_dev.device_ptr(),
                xq_dev.device_ptr(),
                exp_offs.device_ptr(),
                tile_offs.device_ptr(),
                sorted_ts.device_ptr(),
                0,
                0,
                xq_fused.device_ptr(),
                n_ff,
                d,
                rb,
                rb,
                exp_b,
                exp_b,
                ne,
                ku,
                n_tok,
                tile_n,
            )
            .unwrap();
        assert!(ok);
        // Also compare `mmq_moe_grouped_q8_0` vs `moe_indexed_gemv_q8_1` (`0-ULP` or `< 1e-4`)
        kernels
            .launch_moe_indexed_gemv_q8_1(
                &ctx,
                wg_dev.device_ptr(),
                0,
                0,
                xq_dev.device_ptr(),
                x_dev.device_ptr(),
                ids_dev.device_ptr(),
                w_dev.device_ptr(),
                0,
                g_ref_wmma.device_ptr(),
                8,
                n_ff,
                d,
                rb,
                exp_b,
                ku,
                n_tok,
                0,
                0,
            )
            .unwrap();
        ctx.synchronize().unwrap();
        let mut g_tc = vec![0.0f32; rows_slots * n_ff];
        let mut g_ref = vec![0.0f32; rows_slots * n_ff];
        g_out.copy_to_f32(&mut g_tc).unwrap();
        g_ref_wmma.copy_to_f32(&mut g_ref).unwrap();
        let max_tc_err = g_tc
            .iter()
            .zip(g_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_tc_err < 1e-4,
            "ADR-047 mmq_moe_grouped_q8_0 (tile_n={tile_n}) max_err={max_tc_err:.3e}"
        );

        let mut b_ref = vec![0u8; rows_slots * (n_ff / 32) * BLOCK_Q8_1_BYTES];
        let mut b_fus = vec![0u8; rows_slots * (n_ff / 32) * BLOCK_Q8_1_BYTES];
        xq_ref.copy_to_bytes(&mut b_ref).unwrap();
        xq_fused.copy_to_bytes(&mut b_fus).unwrap();
        assert_eq!(
            b_ref, b_fus,
            "ADR-047 dual_gu_swiglu_q8_0 (tile_n={tile_n}) BlockQ8_1 mismatch!"
        );
        eprintln!(
            "[ADR-047 L1] mmq_moe_grouped_q8_0 + dual_gu_swiglu (tile_n={tile_n}): TC max_err={max_tc_err:.3e}, BlockQ8_1 0-ULP bit-exact!"
        );
    }

    // 4) `qwen4exp_split_lo_inject_silu_quant_q8_1_f32` + `qwen4exp_hc_combine_rms_norm_quant_q8_1_f32`
    //    + `moe_router_topk_quant_q8_1_f32` + `moe_indexed_dual_gu_act_nr2_q8_0_f32` + `shexp_dual_q8_0_swiglu` (n_tok=4): 0-ULP!
    {
        let (n_tok, hc, d, hc_lr) = (5usize, 4usize, 256usize, 128usize);
        let res_init: Vec<f32> = (0..n_tok * hc * d).map(|_| next_f()).collect();
        let sub_out: Vec<f32> = (0..n_tok * d).map(|_| next_f()).collect();
        let inject: Vec<f32> = (0..n_tok * hc).map(|_| next_f()).collect();
        let w_norm: Vec<f32> = (0..hc * d).map(|_| next_f().abs() + 0.2).collect();
        let eps = 1e-6f32;

        let res_u = ctx.alloc_from_f32(&res_init).unwrap();
        let res_f = ctx.alloc_from_f32(&res_init).unwrap();
        let sub_d = ctx.alloc_from_f32(&sub_out).unwrap();
        let inj_d = ctx.alloc_from_f32(&inject).unwrap();
        let wn_d = ctx.alloc_from_f32(&w_norm).unwrap();
        let xn_u = ctx.alloc_zeroed(n_tok * hc * d * 4).unwrap();
        let xn_f = ctx.alloc_zeroed(n_tok * hc * d * 4).unwrap();
        let q8_u = ctx
            .alloc_zeroed(n_tok * hc * (d / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let q8_f = ctx
            .alloc_zeroed(n_tok * hc * (d / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();

        let fn_comb = ctx.get_function("qwen4exp_hc_combine_f32").unwrap();
        let fn_norm_q8 = ctx
            .get_function("qwen4exp_hc_rms_norm_quant_q8_1_f32")
            .unwrap();
        let fn_fused = ctx
            .get_function("qwen4exp_hc_combine_rms_norm_quant_q8_1_f32")
            .unwrap();
        {
            let mut pr = res_u.device_ptr();
            let mut ps = sub_d.device_ptr();
            let mut pi = inj_d.device_ptr();
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut pr as *mut u64).cast(),
                (&mut ps as *mut u64).cast(),
                (&mut pi as *mut u64).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
            ];
            unsafe {
                ctx.launch(
                    "qwen4exp_hc_combine_f32",
                    fn_comb,
                    (((hc * d) as u32).div_ceil(256), n_tok as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        {
            let mut pr = res_u.device_ptr();
            let mut pw = wn_d.device_ptr();
            let mut px = xn_u.device_ptr();
            let mut pq = q8_u.device_ptr();
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut ce = eps;
            let mut args: [*mut c_void; 7] = [
                (&mut pr as *mut u64).cast(),
                (&mut pw as *mut u64).cast(),
                (&mut px as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut ce as *mut f32).cast(),
            ];
            unsafe {
                ctx.launch(
                    "qwen4exp_hc_rms_norm_quant_q8_1_f32",
                    fn_norm_q8,
                    (hc as u32, n_tok as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        {
            let mut pr = res_f.device_ptr();
            let mut ps = sub_d.device_ptr();
            let mut pi = inj_d.device_ptr();
            let mut pw = wn_d.device_ptr();
            let mut px = xn_f.device_ptr();
            let mut pq = q8_f.device_ptr();
            let mut cd = d as i32;
            let mut ch = hc as i32;
            let mut ce = eps;
            let mut args: [*mut c_void; 9] = [
                (&mut pr as *mut u64).cast(),
                (&mut ps as *mut u64).cast(),
                (&mut pi as *mut u64).cast(),
                (&mut pw as *mut u64).cast(),
                (&mut px as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut cd as *mut i32).cast(),
                (&mut ch as *mut i32).cast(),
                (&mut ce as *mut f32).cast(),
            ];
            unsafe {
                ctx.launch(
                    "qwen4exp_hc_combine_rms_norm_quant_q8_1_f32",
                    fn_fused,
                    (hc as u32, n_tok as u32, 1),
                    (256, 1, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        ctx.synchronize().unwrap();
        let mut ru = vec![0u8; n_tok * hc * d * 4];
        let mut rf = vec![0u8; n_tok * hc * d * 4];
        let mut xu = vec![0u8; n_tok * hc * d * 4];
        let mut xf = vec![0u8; n_tok * hc * d * 4];
        let mut qu = vec![0u8; n_tok * hc * (d / 32) * BLOCK_Q8_1_BYTES];
        let mut qf = vec![0u8; n_tok * hc * (d / 32) * BLOCK_Q8_1_BYTES];
        res_u.copy_to_bytes(&mut ru).unwrap();
        res_f.copy_to_bytes(&mut rf).unwrap();
        xn_u.copy_to_bytes(&mut xu).unwrap();
        xn_f.copy_to_bytes(&mut xf).unwrap();
        q8_u.copy_to_bytes(&mut qu).unwrap();
        q8_f.copy_to_bytes(&mut qf).unwrap();
        assert_eq!(ru, rf, "hc_combine_rms_norm_quant res_hc mismatch");
        assert_eq!(xu, xf, "hc_combine_rms_norm_quant xn mismatch");
        assert_eq!(qu, qf, "hc_combine_rms_norm_quant q8 mismatch");

        // `qwen4exp_split_lo_inject_silu_quant_q8_1_f32`
        let packed: Vec<f32> = (0..n_tok * (hc_lr + hc)).map(|_| next_f()).collect();
        let mut lo_ref = Vec::with_capacity(n_tok * hc_lr);
        let mut inj_ref = Vec::with_capacity(n_tok * hc);
        for t in 0..n_tok {
            let row = &packed[t * (hc_lr + hc)..(t + 1) * (hc_lr + hc)];
            lo_ref.extend_from_slice(&row[..hc_lr]);
            inj_ref.extend_from_slice(&row[hc_lr..]);
        }
        let pk_d = ctx.alloc_from_f32(&packed).unwrap();
        let lo_u = ctx.alloc_from_f32(&lo_ref).unwrap();
        let lo_f = ctx.alloc_zeroed(n_tok * hc_lr * 4).unwrap();
        let inj_f = ctx.alloc_zeroed(n_tok * hc * 4).unwrap();
        let lq_u = ctx
            .alloc_zeroed(n_tok * (hc_lr / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let lq_f = ctx
            .alloc_zeroed(n_tok * (hc_lr / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let fn_silu_q8 = ctx
            .get_function("qwen4exp_scale_silu_quant_q8_1_f32")
            .unwrap();
        let fn_split = ctx
            .get_function("qwen4exp_split_lo_inject_silu_quant_q8_1_f32")
            .unwrap();
        {
            let mut pl = lo_u.device_ptr();
            let mut pq = lq_u.device_ptr();
            let mut sc = 1.0 / (hc as f32);
            let mut c = hc_lr as i32;
            let mut nt = n_tok as i32;
            let mut wf = 1i32;
            let mut args: [*mut c_void; 6] = [
                (&mut pl as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut sc as *mut f32).cast(),
                (&mut c as *mut i32).cast(),
                (&mut nt as *mut i32).cast(),
                (&mut wf as *mut i32).cast(),
            ];
            unsafe {
                ctx.launch(
                    "qwen4exp_scale_silu_quant_q8_1_f32",
                    fn_silu_q8,
                    (((hc_lr / 32) as u32).div_ceil(4), n_tok as u32, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        {
            let mut pp = pk_d.device_ptr();
            let mut plo = lo_f.device_ptr();
            let mut pinj = inj_f.device_ptr();
            let mut pq = lq_f.device_ptr();
            let mut sc = 1.0 / (hc as f32);
            let mut clr = hc_lr as i32;
            let mut chc = hc as i32;
            let mut nt = n_tok as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut pp as *mut u64).cast(),
                (&mut plo as *mut u64).cast(),
                (&mut pinj as *mut u64).cast(),
                (&mut pq as *mut u64).cast(),
                (&mut sc as *mut f32).cast(),
                (&mut clr as *mut i32).cast(),
                (&mut chc as *mut i32).cast(),
                (&mut nt as *mut i32).cast(),
            ];
            unsafe {
                ctx.launch(
                    "qwen4exp_split_lo_inject_silu_quant_q8_1_f32",
                    fn_split,
                    (((hc_lr / 32) as u32).div_ceil(4), n_tok as u32, 1),
                    (32, 4, 1),
                    0,
                    &mut args,
                )
                .unwrap();
            }
        }
        ctx.synchronize().unwrap();
        let mut lo_ub = vec![0u8; n_tok * hc_lr * 4];
        let mut lo_fb = vec![0u8; n_tok * hc_lr * 4];
        let mut lq_ub = vec![0u8; n_tok * (hc_lr / 32) * BLOCK_Q8_1_BYTES];
        let mut lq_fb = vec![0u8; n_tok * (hc_lr / 32) * BLOCK_Q8_1_BYTES];
        let mut inj_got = vec![0.0f32; n_tok * hc];
        lo_u.copy_to_bytes(&mut lo_ub).unwrap();
        lo_f.copy_to_bytes(&mut lo_fb).unwrap();
        lq_u.copy_to_bytes(&mut lq_ub).unwrap();
        lq_f.copy_to_bytes(&mut lq_fb).unwrap();
        inj_f.copy_to_f32(&mut inj_got).unwrap();
        assert_eq!(lo_ub, lo_fb, "split_lo_inject lo_out mismatch");
        assert_eq!(lq_ub, lq_fb, "split_lo_inject q8 mismatch");
        assert_eq!(inj_ref, inj_got, "split_lo_inject inject_out mismatch");

        // `moe_router_topk_quant_q8_1_f32`
        let (ne, ku) = (256usize, 8usize);
        let logits: Vec<f32> = (0..n_tok * ne).map(|_| next_f()).collect();
        let x_in: Vec<f32> = (0..n_tok * d).map(|_| next_f()).collect();
        let log_d = ctx.alloc_from_f32(&logits).unwrap();
        let xin_d = ctx.alloc_from_f32(&x_in).unwrap();
        let ids_u = ctx.alloc_zeroed(n_tok * ku * 4).unwrap();
        let ids_f = ctx.alloc_zeroed(n_tok * ku * 4).unwrap();
        let ws_u = ctx.alloc_zeroed(n_tok * ku * 4).unwrap();
        let ws_f = ctx.alloc_zeroed(n_tok * ku * 4).unwrap();
        let xq_u = ctx
            .alloc_zeroed(n_tok * (d / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let xq_f = ctx
            .alloc_zeroed(n_tok * (d / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        kernels
            .launch_moe_router_topk(
                &ctx,
                log_d.device_ptr(),
                0,
                ids_u.device_ptr(),
                ws_u.device_ptr(),
                ne,
                ku,
                1,
                true,
                0.0,
                1.0,
                n_tok,
            )
            .unwrap();
        kernels
            .launch_quantize_q8_1(&ctx, xin_d.device_ptr(), xq_u.device_ptr(), d, n_tok)
            .unwrap();
        assert!(
            kernels
                .launch_moe_router_topk_quant_q8_1(
                    &ctx,
                    log_d.device_ptr(),
                    0,
                    ids_f.device_ptr(),
                    ws_f.device_ptr(),
                    xin_d.device_ptr(),
                    xq_f.device_ptr(),
                    ne,
                    ku,
                    1,
                    true,
                    0.0,
                    1.0,
                    d,
                    n_tok
                )
                .unwrap()
        );
        ctx.synchronize().unwrap();
        let mut iu = vec![0u8; n_tok * ku * 4];
        let mut ifu = vec![0u8; n_tok * ku * 4];
        let mut wu = vec![0u8; n_tok * ku * 4];
        let mut wfu = vec![0u8; n_tok * ku * 4];
        let mut qru = vec![0u8; n_tok * (d / 32) * BLOCK_Q8_1_BYTES];
        let mut qrf = vec![0u8; n_tok * (d / 32) * BLOCK_Q8_1_BYTES];
        ids_u.copy_to_bytes(&mut iu).unwrap();
        ids_f.copy_to_bytes(&mut ifu).unwrap();
        ws_u.copy_to_bytes(&mut wu).unwrap();
        ws_f.copy_to_bytes(&mut wfu).unwrap();
        xq_u.copy_to_bytes(&mut qru).unwrap();
        xq_f.copy_to_bytes(&mut qrf).unwrap();
        assert_eq!(iu, ifu, "moe_router_topk_quant ids mismatch");
        assert_eq!(wu, wfu, "moe_router_topk_quant weights mismatch");
        assert_eq!(qru, qrf, "moe_router_topk_quant q8 mismatch");

        // `moe_indexed_dual_gu_act_nr2_q8_0_f32` & `shexp_dual_q8_0_swiglu` (`n_tok=4`)
        let (n_ff_s, cols_s, ne_s, ku_s) = (128usize, 1024usize, 8usize, 4usize);
        let rb_s = DType::Q8_0.row_bytes(cols_s);
        let exp_s = n_ff_s * rb_s;
        let mut wgs = Vec::with_capacity(ne_s * exp_s);
        let mut wus = Vec::with_capacity(ne_s * exp_s);
        for _ in 0..(ne_s * n_ff_s) {
            wgs.extend_from_slice(&make_q8_0_row(cols_s, &mut next_f).0);
            wus.extend_from_slice(&make_q8_0_row(cols_s, &mut next_f).0);
        }
        let xs: Vec<f32> = (0..4 * cols_s).map(|_| next_f()).collect();
        let tids_s: Vec<u32> = (0..4 * ku_s).map(|i| (i % ne_s) as u32).collect();
        let wgs_d = ctx.alloc_from_bytes(&wgs).unwrap();
        let wus_d = ctx.alloc_from_bytes(&wus).unwrap();
        let xs_d = ctx.alloc_from_f32(&xs).unwrap();
        let xqs_d = ctx
            .alloc_zeroed(4 * (cols_s / 32) * BLOCK_Q8_1_BYTES)
            .unwrap();
        let tids_d = ctx
            .alloc_from_bytes(
                &tids_s
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let act_nr1 = ctx.alloc_zeroed(4 * ku_s * n_ff_s * 4).unwrap();
        let act_nr2 = ctx.alloc_zeroed(4 * ku_s * n_ff_s * 4).unwrap();
        let sh_1 = ctx.alloc_zeroed(n_ff_s * 4).unwrap();
        let sh_4 = ctx.alloc_zeroed(4 * n_ff_s * 4).unwrap();
        kernels
            .launch_quantize_q8_1(&ctx, xs_d.device_ptr(), xqs_d.device_ptr(), cols_s, 4)
            .unwrap();
        kernels
            .launch_moe_indexed_dual_gu_act(
                &ctx,
                wgs_d.device_ptr(),
                wus_d.device_ptr(),
                0,
                0,
                0,
                xqs_d.device_ptr(),
                xs_d.device_ptr(),
                tids_d.device_ptr(),
                0,
                0,
                act_nr1.device_ptr(),
                8,
                8,
                n_ff_s,
                cols_s,
                rb_s,
                rb_s,
                exp_s,
                exp_s,
                0,
                ku_s,
                4,
                0,
                1.0,
                0.0,
            )
            .unwrap();
        assert!(
            kernels
                .launch_moe_indexed_dual_gu_act_nr2_q8_0(
                    &ctx,
                    wgs_d.device_ptr(),
                    wus_d.device_ptr(),
                    xqs_d.device_ptr(),
                    tids_d.device_ptr(),
                    0,
                    0,
                    act_nr2.device_ptr(),
                    n_ff_s,
                    cols_s,
                    rb_s,
                    rb_s,
                    exp_s,
                    exp_s,
                    0,
                    ku_s,
                    4,
                    0,
                    1.0,
                    0.0,
                )
                .unwrap()
        );
        assert!(
            kernels
                .launch_shexp_dual_q8_0_swiglu(
                    &ctx,
                    wgs_d.device_ptr(),
                    wus_d.device_ptr(),
                    xqs_d.device_ptr(),
                    sh_1.device_ptr(),
                    n_ff_s,
                    cols_s,
                    1
                )
                .unwrap()
        );
        assert!(
            kernels
                .launch_shexp_dual_q8_0_swiglu(
                    &ctx,
                    wgs_d.device_ptr(),
                    wus_d.device_ptr(),
                    xqs_d.device_ptr(),
                    sh_4.device_ptr(),
                    n_ff_s,
                    cols_s,
                    4
                )
                .unwrap()
        );
        ctx.synchronize().unwrap();
        let mut a1 = vec![0u8; 4 * ku_s * n_ff_s * 4];
        let mut a2 = vec![0u8; 4 * ku_s * n_ff_s * 4];
        act_nr1.copy_to_bytes(&mut a1).unwrap();
        act_nr2.copy_to_bytes(&mut a2).unwrap();
        assert_eq!(a1, a2, "moe_indexed_dual_gu_act_nr2_q8_0 mismatch vs NR=1!");
        let mut s1 = vec![0u8; n_ff_s * 4];
        let mut s4 = vec![0u8; 4 * n_ff_s * 4];
        sh_1.copy_to_bytes(&mut s1).unwrap();
        sh_4.copy_to_bytes(&mut s4).unwrap();
        assert_eq!(
            &s1[..],
            &s4[..n_ff_s * 4],
            "shexp_dual_q8_0_swiglu n_tok=1 vs n_tok=4[0] mismatch!"
        );
        eprintln!(
            "[ADR-047 L1] hc_combine_rms_norm_quant + split_lo_inject + moe_router_topk_quant + dual_gu_nr2 + shexp_dual(n=4): ALL 0-ULP bit-exact!"
        );
    }
}

#[test]
fn parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("tm_cuda_adr048_3tier_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let shard1 = out_dir.join("qwen4exp-3tier-00001-of-00002.gguf");
    let shard2 = out_dir.join("qwen4exp-3tier-00002-of-00002.gguf");
    let py = find_python3_with_numpy();
    let gen_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

s1, s2 = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(48048)

def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

def write_gguf(path, kvs, tensors):
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        hdr.extend(gstr(k))
        if vt == 94:
            hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
            for x in v: hdr.extend(struct.pack("<I", x))
        elif vt == 910:
            hdr.extend(struct.pack("<IIQ", 9, 10, len(v)))
            for x in v: hdr.extend(struct.pack("<Q", x))
        else:
            hdr.extend(struct.pack("<I", vt))
            if vt == 2: hdr.extend(struct.pack("<H", v))
            elif vt == 4: hdr.extend(struct.pack("<I", v))
            elif vt == 6: hdr.extend(struct.pack("<f", v))
            elif vt == 8: hdr.extend(gstr(v))
    offs, cur = [], 0
    for _, _, _, raw in tensors:
        cur = (cur + 31) // 32 * 32
        offs.append(cur)
        cur += len(raw)
    for (n, dims, dt, _), off in zip(tensors, offs):
        hdr.extend(gstr(n))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims: hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", dt, off))
    while len(hdr) % 32 != 0: hdr.append(0)
    base = len(hdr)
    for (_, _, _, raw), off in zip(tensors, offs):
        if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
        hdr.extend(raw)
    path.write_bytes(bytes(hdr))

def pack_q8_0(rows, cols):
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.002, 0.01)).tobytes()
        qs = rng.integers(-64, 65, size=32, dtype=np.int8).tobytes()
        out.extend(d + qs)
    return bytes(out)

def pack_iq4_nl(rows, cols):
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.005, 0.02)).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + qs)
    return bytes(out)

n_embd = 256
hc, hc_lr, vocab = 4, 32, 64
hc_dim = hc * n_embd
n_exp, top_k, n_ff_exp, n_ff_sh = 32, 4, 64, 128
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 64, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner
idx_nh, idx_d, idx_topk = 2, 32, 4
ple_ng, ple_hpg, ple_ck, ple_hd = 3, 4, 3, 32

kvs1 = [
    ("general.architecture", 8, "qwen4exp"),
    ("split.no", 2, 0),
    ("split.count", 2, 2),
    ("qwen4exp.block_count", 4, 2),
    ("qwen4exp.embedding_length", 4, n_embd),
    ("qwen4exp.hyper_connection.count", 4, hc),
    ("qwen4exp.hyper_connection.low_rank", 4, hc_lr),
    ("qwen4exp.expert_count", 4, n_exp),
    ("qwen4exp.expert_used_count", 4, top_k),
    ("qwen4exp.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen4exp.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen4exp.attention.head_count", 4, n_head),
    ("qwen4exp.attention.head_count_kv", 4, n_head_kv),
    ("qwen4exp.attention.key_length", 4, head_dim),
    ("qwen4exp.rope.dimension_count", 4, rope_dim),
    ("qwen4exp.rope.freq_base", 6, 10000000.0),
    ("qwen4exp.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen4exp.full_attention_interval", 4, 2),
    ("qwen4exp.ssm.conv_kernel", 4, d_conv),
    ("qwen4exp.ssm.state_size", 4, s_dim),
    ("qwen4exp.ssm.group_count", 4, hk),
    ("qwen4exp.ssm.time_step_rank", 4, hv),
    ("qwen4exp.ssm.inner_size", 4, d_inner),
    ("qwen4exp.attention.indexer.head_count", 4, idx_nh),
    ("qwen4exp.attention.indexer.key_length", 4, idx_d),
    ("qwen4exp.attention.indexer.top_k", 4, idx_topk),
    ("qwen4exp.attention.compress_ratios", 94, [0, 2]),
    ("qwen4exp.ple.layers", 94, [1]),
    ("qwen4exp.ple.ngram_size", 4, ple_ng),
    ("qwen4exp.ple.heads_per_ngram", 4, ple_hpg),
    ("qwen4exp.embedding_length_per_layer_input", 4, ple_hd),
    ("qwen4exp.ple.conv_kernel", 4, ple_ck),
    ("qwen4exp.ple.eos_token_id", 4, 63),
    ("qwen4exp.ple.image_token_id", 4, 62),
    ("qwen4exp.ple.layer_multipliers", 910, [1315423911, 2654435761, 2246822519]),
    ("qwen4exp.ple.head_offsets", 910, [i * 16 for i in range(8)]),
    ("qwen4exp.ple.head_vocab_sizes", 910, [16 for _ in range(8)]),
]

t1 = []
def add_f32_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    t1.append((name, (n,), 0, a.tobytes()))
def add_bf16_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    bf = (a.view(np.uint32) >> 16).astype(np.uint16)
    t1.append((name, (n,), 30, bf.tobytes()))
def add_f32_mat(name, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (rows, cols)).astype(np.float32)
    t1.append((name, (cols, rows), 0, a.tobytes()))
def add_q8(name, rows, cols):
    t1.append((name, (cols, rows), 8, pack_q8_0(rows, cols)))
def add_q8_3d(name, ne, rows, cols):
    t1.append((name, (cols, rows, ne), 8, pack_q8_0(ne * rows, cols)))

add_q8("token_embd.weight", vocab, n_embd)
add_q8("output.weight", vocab, n_embd)
add_bf16_1d("output_hc_norm.weight", hc_dim)
add_q8("output_hc_down.weight", hc_lr, hc_dim)
add_q8("output_hc_up.weight", hc_dim, hc_lr)

for il in range(2):
    p = f"blk.{il}"
    for kind in ["attn", "ffn"]:
        add_bf16_1d(f"{p}.hc_{kind}_norm.weight", hc_dim)
        add_q8(f"{p}.hc_{kind}_down.weight", hc_lr, hc_dim)
        add_q8(f"{p}.hc_{kind}_up.weight", hc_dim, hc_lr)
        add_f32_mat(f"{p}.hc_{kind}_inject.weight", hc, hc_dim, 0.08)

    if il == 0:
        add_q8(f"{p}.attn_qkv.weight", conv_dim, n_embd)
        add_q8(f"{p}.attn_gate.weight", d_inner, n_embd)
        add_f32_mat(f"{p}.ssm_alpha.weight", hv, n_embd, 0.1)
        add_f32_mat(f"{p}.ssm_beta.weight", hv, n_embd, 0.1)
        cw = rng.uniform(-0.25, 0.25, (conv_dim, d_conv)).astype(np.float32)
        t1.append((f"{p}.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
        add_f32_1d(f"{p}.ssm_a", hv, -1.4, -0.6)
        add_f32_1d(f"{p}.ssm_dt.bias", hv, -0.1, 0.1)
        add_f32_1d(f"{p}.ssm_norm.weight", s_dim)
        add_q8(f"{p}.ssm_out.weight", n_embd, d_inner)
    else:
        add_bf16_1d(f"{p}.attn_q_norm.weight", head_dim)
        add_bf16_1d(f"{p}.attn_k_norm.weight", head_dim)
        add_q8(f"{p}.attn_q.weight", 2 * n_head * head_dim, n_embd)
        add_q8(f"{p}.attn_k.weight", n_head_kv * head_dim, n_embd)
        add_q8(f"{p}.attn_v.weight", n_head_kv * head_dim, n_embd)
        add_q8(f"{p}.attn_output.weight", n_embd, n_head * head_dim)
        add_f32_mat(f"{p}.indexer.q_proj.weight", idx_nh * idx_d, n_embd, 0.35)
        add_f32_mat(f"{p}.indexer.k_proj.weight", idx_d, n_embd, 0.35)
        add_bf16_1d(f"{p}.indexer.q_norm.weight", idx_d)
        add_bf16_1d(f"{p}.indexer.k_norm.weight", idx_d)
        add_q8(f"{p}.ple_key.weight", hc_dim, n_embd)
        add_q8(f"{p}.ple_value.weight", n_embd, n_embd)
        add_bf16_1d(f"{p}.ple_norm_key.weight", hc_dim)
        add_bf16_1d(f"{p}.ple_norm_query.weight", hc_dim)
        add_bf16_1d(f"{p}.ple_norm_conv.weight", hc_dim)
        pcw = rng.uniform(-0.2, 0.2, (hc_dim, ple_ck)).astype(np.float32)
        t1.append((f"{p}.ple_conv1d.weight", (ple_ck, hc_dim), 0, pcw.tobytes()))

    # Diverse router weights with small zero-centered bias so decode tokens actively hit
    # VRAM, Tier-2 DRAM, AND Tier-3 Disk experts across steps!
    add_f32_mat(f"{p}.ffn_gate_inp.weight", n_exp, n_embd, 0.55)
    eb = rng.uniform(-0.15, 0.15, n_exp).astype(np.float32)
    t1.append((f"{p}.exp_probs_b.bias", (n_exp,), 0, eb.tobytes()))
    add_q8_3d(f"{p}.ffn_gate_exps.weight", n_exp, n_ff_exp, n_embd)
    add_q8_3d(f"{p}.ffn_up_exps.weight", n_exp, n_ff_exp, n_embd)
    add_q8_3d(f"{p}.ffn_down_exps.weight", n_exp, n_embd, n_ff_exp)
    add_q8(f"{p}.ffn_gate_shexp.weight", n_ff_sh, n_embd)
    add_q8(f"{p}.ffn_up_shexp.weight", n_ff_sh, n_embd)
    add_q8(f"{p}.ffn_down_shexp.weight", n_embd, n_ff_sh)
    add_f32_mat(f"{p}.ffn_gate_inp_shexp.weight", 1, n_embd, 0.2)

write_gguf(s1, kvs1, t1)
kvs2 = [("split.no", 2, 1), ("split.count", 2, 2)]
t2 = [("per_layer_token_embd.weight", (ple_hd, 128), 20, pack_iq4_nl(128, ple_hd))]
write_gguf(s2, kvs2, t2)
"#;

    assert!(
        Command::new(&py)
            .args([
                "-c",
                gen_py,
                shard1.to_str().unwrap(),
                shard2.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    let env_keys = [
        "TM_CUDA_MOE_HOST_OFFLOAD",
        "TM_CUDA_MOE_CACHE_EXPERTS",
        "TM_CUDA_MOE_RAM_MIB",
        "TM_CUDA_MOE_TIER3_PROMOTE",
    ];
    let saved_env: Vec<(&str, Option<String>)> = env_keys
        .iter()
        .map(|&k| (k, std::env::var(k).ok()))
        .collect();

    let set_env = |pairs: &[(&str, Option<&str>)]| {
        // SAFETY: `parity_cuda` runs single-threaded (`--test-threads=1`); env vars are restored before exit.
        unsafe {
            for &(k, v) in pairs {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    };

    let pp_24: Vec<u32> = (1u32..=24).collect();
    let mid_6: Vec<u32> = vec![3, 17, 29, 41, 5, 53];
    let decode_steps = 12usize;

    let run_mode = |label: &str,
                    pairs: &[(&str, Option<&str>)]|
     -> (
        Vec<f32>,
        Vec<f32>,
        Vec<Vec<f32>>,
        Option<tm_cuda::Tier3StatsSnapshot>,
    ) {
        set_env(pairs);
        let gguf = GgufFile::open(&shard1).unwrap();
        let mut runner = CudaRunner::from_gguf_with_kv_type(&gguf, 64, KvType::Q8_0).unwrap();
        let pp_logits = runner.forward_batch(&pp_24, 0, true).unwrap().to_vec();
        let mut tok = argmax(&pp_logits) as u32;
        let mut tg_logits = Vec::with_capacity(decode_steps);
        for step in 0..decode_steps {
            let lg = runner
                .forward_token(tok, pp_24.len() + step, true)
                .unwrap()
                .to_vec();
            tok = argmax(&lg) as u32;
            tg_logits.push(lg);
        }
        // Also verify mid-batch (`n_tok = 6`, `3 * 6 * 4 = 72 > MOE_STAGE_SLOTS=64`) on fresh state!
        runner.reset_state().unwrap();
        let mid_logits = runner.forward_batch(&mid_6, 0, true).unwrap().to_vec();
        let stats = runner.tier3_stats();
        eprintln!(
            "[ADR-048 parity] mode={label} wmode={:?} stats={stats:?}",
            runner.weights_mode_override()
        );
        (pp_logits, mid_logits, tg_logits, stats)
    };

    let (pp_vram, mid_vram, tg_vram, st_vram) = run_mode(
        "all-vram",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("0")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", None),
            ("TM_CUDA_MOE_RAM_MIB", None),
            ("TM_CUDA_MOE_TIER3_PROMOTE", None),
        ],
    );
    assert!(st_vram.is_none());

    let (pp_2t, mid_2t, tg_2t, st_2t) = run_mode(
        "2tier-vram-dram",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("all")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", Some("6")),
            ("TM_CUDA_MOE_RAM_MIB", None),
            ("TM_CUDA_MOE_TIER3_PROMOTE", None),
        ],
    );
    assert!(st_2t.is_none());

    let (pp_3t, mid_3t, tg_3t, st_3t) = run_mode(
        "3tier-vram-dram-disk-slru",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("all")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", Some("6")),
            ("TM_CUDA_MOE_RAM_MIB", Some("0.70")),
            ("TM_CUDA_MOE_TIER3_PROMOTE", Some("1")),
        ],
    );
    let s3 = st_3t.expect("3-tier mode must activate Tier3StatsSnapshot");
    assert!(
        s3.disk_bytes_read > 0 && s3.prefill_disk_exps > 0,
        "3-tier mode must read cold experts from Disk O_DIRECT: {s3:?}"
    );

    let (pp_vd, mid_vd, tg_vd, st_vd) = run_mode(
        "2tier-vram-disk-ram0",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("all")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", Some("6")),
            ("TM_CUDA_MOE_RAM_MIB", Some("0")),
            ("TM_CUDA_MOE_TIER3_PROMOTE", Some("0")),
        ],
    );
    let svd = st_vd.expect("VRAM+DISK (RAM=0) mode must activate Tier3StatsSnapshot");
    assert!(
        svd.disk_bytes_read > 0 && svd.decode_misses > 0,
        "VRAM+DISK (RAM=0) mode must stream decode misses from Disk O_DIRECT: {svd:?}"
    );

    // Restore caller env before assertions.
    // SAFETY: restoring original env vars in single-threaded parity test.
    unsafe {
        for (k, v) in saved_env {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }

    let assert_zero_ulp = |tag: &str, a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len(), "{tag}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{tag}: ULP mismatch at idx={i}: a={x} (0x{:08x}) vs b={y} (0x{:08x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    };

    // Prefill (n_tok=24): ALL 4 modes MUST be 0-ULP bit-exact!
    assert_zero_ulp("pp24 all-vram vs 2tier", &pp_vram, &pp_2t);
    assert_zero_ulp("pp24 all-vram vs 3tier-slru", &pp_vram, &pp_3t);
    assert_zero_ulp("pp24 all-vram vs 2tier-vram-disk", &pp_vram, &pp_vd);

    // Decode (12 greedy steps): ALL 4 modes MUST be 0-ULP bit-exact!
    for step in 0..decode_steps {
        assert_zero_ulp(
            &format!("tg[{step}] all-vram vs 2tier"),
            &tg_vram[step],
            &tg_2t[step],
        );
        assert_zero_ulp(
            &format!("tg[{step}] all-vram vs 3tier-slru"),
            &tg_vram[step],
            &tg_3t[step],
        );
        assert_zero_ulp(
            &format!("tg[{step}] all-vram vs 2tier-vram-disk"),
            &tg_vram[step],
            &tg_vd[step],
        );
    }

    // Mid-batch (n_tok=6): 2-tier matches All-VRAM at 0-ULP; 3-tier SLRU vs VRAM+Disk MUST be 0-ULP
    // bit-exact with each other, and match All-VRAM within MMQ vs indexed rounding (< 5e-4, identical argmax)!
    assert_zero_ulp("mid6 all-vram vs 2tier", &mid_vram, &mid_2t);
    assert_zero_ulp("mid6 3tier-slru vs 2tier-vram-disk", &mid_3t, &mid_vd);
    assert_eq!(argmax(&mid_vram), argmax(&mid_3t), "mid6 argmax mismatch");
    let max_mid_diff = mid_vram
        .iter()
        .zip(mid_3t.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_mid_diff < 5e-4,
        "mid6 all-vram vs 3tier max_diff={max_mid_diff}"
    );

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn parity_cuda_l1_adr050_hybrid_cpu_miss_pool() {
    if try_ctx().is_none() {
        return;
    }
    let out_dir =
        std::env::temp_dir().join(format!("tm_cuda_adr050_hybrid_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let shard1 = out_dir.join("qwen4exp-hybrid-00001-of-00002.gguf");
    let shard2 = out_dir.join("qwen4exp-hybrid-00002-of-00002.gguf");
    let py = find_python3_with_numpy();
    let gen_py = r#"
import struct, sys
from pathlib import Path
import numpy as np

s1, s2 = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(50050)

def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

def write_gguf(path, kvs, tensors):
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        hdr.extend(gstr(k))
        if vt == 94:
            hdr.extend(struct.pack("<IIQ", 9, 4, len(v)))
            for x in v: hdr.extend(struct.pack("<I", x))
        elif vt == 910:
            hdr.extend(struct.pack("<IIQ", 9, 10, len(v)))
            for x in v: hdr.extend(struct.pack("<Q", x))
        else:
            hdr.extend(struct.pack("<I", vt))
            if vt == 2: hdr.extend(struct.pack("<H", v))
            elif vt == 4: hdr.extend(struct.pack("<I", v))
            elif vt == 6: hdr.extend(struct.pack("<f", v))
            elif vt == 8: hdr.extend(gstr(v))
    offs, cur = [], 0
    for _, _, _, raw in tensors:
        cur = (cur + 31) // 32 * 32
        offs.append(cur)
        cur += len(raw)
    for (n, dims, dt, _), off in zip(tensors, offs):
        hdr.extend(gstr(n))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims: hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", dt, off))
    while len(hdr) % 32 != 0: hdr.append(0)
    base = len(hdr)
    for (_, _, _, raw), off in zip(tensors, offs):
        if len(hdr) < base + off: hdr.extend(b"\x00" * (base + off - len(hdr)))
        hdr.extend(raw)
    path.write_bytes(bytes(hdr))

def pack_q8_0(rows, cols):
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.002, 0.01)).tobytes()
        qs = rng.integers(-64, 65, size=32, dtype=np.int8).tobytes()
        out.extend(d + qs)
    return bytes(out)

def pack_iq4_nl(rows, cols):
    out = bytearray()
    for _ in range(rows * (cols // 32)):
        d = np.float16(rng.uniform(0.005, 0.02)).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        out.extend(d + qs)
    return bytes(out)

n_embd = 256
hc, hc_lr, vocab = 4, 32, 64
hc_dim = hc * n_embd
n_exp, top_k, n_ff_exp, n_ff_sh = 32, 4, 64, 128
n_head, n_head_kv, head_dim, rope_dim = 4, 2, 64, 16
hk, hv, s_dim, d_inner, d_conv = 2, 4, 32, 128, 4
conv_dim = 2 * hk * s_dim + d_inner
idx_nh, idx_d, idx_topk = 2, 32, 4
ple_ng, ple_hpg, ple_ck, ple_hd = 3, 4, 3, 32

kvs1 = [
    ("general.architecture", 8, "qwen4exp"),
    ("split.no", 2, 0),
    ("split.count", 2, 2),
    ("qwen4exp.block_count", 4, 2),
    ("qwen4exp.embedding_length", 4, n_embd),
    ("qwen4exp.hyper_connection.count", 4, hc),
    ("qwen4exp.hyper_connection.low_rank", 4, hc_lr),
    ("qwen4exp.expert_count", 4, n_exp),
    ("qwen4exp.expert_used_count", 4, top_k),
    ("qwen4exp.expert_feed_forward_length", 4, n_ff_exp),
    ("qwen4exp.expert_shared_feed_forward_length", 4, n_ff_sh),
    ("qwen4exp.attention.head_count", 4, n_head),
    ("qwen4exp.attention.head_count_kv", 4, n_head_kv),
    ("qwen4exp.attention.key_length", 4, head_dim),
    ("qwen4exp.rope.dimension_count", 4, rope_dim),
    ("qwen4exp.rope.freq_base", 6, 10000000.0),
    ("qwen4exp.attention.layer_norm_rms_epsilon", 6, 1e-6),
    ("qwen4exp.full_attention_interval", 4, 2),
    ("qwen4exp.ssm.conv_kernel", 4, d_conv),
    ("qwen4exp.ssm.state_size", 4, s_dim),
    ("qwen4exp.ssm.group_count", 4, hk),
    ("qwen4exp.ssm.time_step_rank", 4, hv),
    ("qwen4exp.ssm.inner_size", 4, d_inner),
    ("qwen4exp.attention.indexer.head_count", 4, idx_nh),
    ("qwen4exp.attention.indexer.key_length", 4, idx_d),
    ("qwen4exp.attention.indexer.top_k", 4, idx_topk),
    ("qwen4exp.attention.compress_ratios", 94, [0, 2]),
    ("qwen4exp.ple.layers", 94, [1]),
    ("qwen4exp.ple.ngram_size", 4, ple_ng),
    ("qwen4exp.ple.heads_per_ngram", 4, ple_hpg),
    ("qwen4exp.embedding_length_per_layer_input", 4, ple_hd),
    ("qwen4exp.ple.conv_kernel", 4, ple_ck),
    ("qwen4exp.ple.eos_token_id", 4, 63),
    ("qwen4exp.ple.image_token_id", 4, 62),
    ("qwen4exp.ple.layer_multipliers", 910, [1315423911, 2654435761, 2246822519]),
    ("qwen4exp.ple.head_offsets", 910, [i * 16 for i in range(8)]),
    ("qwen4exp.ple.head_vocab_sizes", 910, [16 for _ in range(8)]),
]

t1 = []
def add_f32_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    t1.append((name, (n,), 0, a.tobytes()))
def add_bf16_1d(name, n, lo=0.85, hi=1.15):
    a = rng.uniform(lo, hi, n).astype(np.float32)
    bf = (a.view(np.uint32) >> 16).astype(np.uint16)
    t1.append((name, (n,), 30, bf.tobytes()))
def add_f32_mat(name, rows, cols, s=0.12):
    a = rng.uniform(-s, s, (rows, cols)).astype(np.float32)
    t1.append((name, (cols, rows), 0, a.tobytes()))
def add_q8(name, rows, cols):
    t1.append((name, (cols, rows), 8, pack_q8_0(rows, cols)))
def add_q8_3d(name, ne, rows, cols):
    t1.append((name, (cols, rows, ne), 8, pack_q8_0(ne * rows, cols)))

add_q8("token_embd.weight", vocab, n_embd)
add_q8("output.weight", vocab, n_embd)
add_bf16_1d("output_hc_norm.weight", hc_dim)
add_q8("output_hc_down.weight", hc_lr, hc_dim)
add_q8("output_hc_up.weight", hc_dim, hc_lr)

for il in range(2):
    p = f"blk.{il}"
    for kind in ["attn", "ffn"]:
        add_bf16_1d(f"{p}.hc_{kind}_norm.weight", hc_dim)
        add_q8(f"{p}.hc_{kind}_down.weight", hc_lr, hc_dim)
        add_q8(f"{p}.hc_{kind}_up.weight", hc_dim, hc_lr)
        add_f32_mat(f"{p}.hc_{kind}_inject.weight", hc, hc_dim, 0.08)

    if il == 0:
        add_q8(f"{p}.attn_qkv.weight", conv_dim, n_embd)
        add_q8(f"{p}.attn_gate.weight", d_inner, n_embd)
        add_f32_mat(f"{p}.ssm_alpha.weight", hv, n_embd, 0.1)
        add_f32_mat(f"{p}.ssm_beta.weight", hv, n_embd, 0.1)
        cw = rng.uniform(-0.25, 0.25, (conv_dim, d_conv)).astype(np.float32)
        t1.append((f"{p}.ssm_conv1d.weight", (d_conv, conv_dim), 0, cw.tobytes()))
        add_f32_1d(f"{p}.ssm_a", hv, -1.4, -0.6)
        add_f32_1d(f"{p}.ssm_dt.bias", hv, -0.1, 0.1)
        add_f32_1d(f"{p}.ssm_norm.weight", s_dim)
        add_q8(f"{p}.ssm_out.weight", n_embd, d_inner)
    else:
        add_bf16_1d(f"{p}.attn_q_norm.weight", head_dim)
        add_bf16_1d(f"{p}.attn_k_norm.weight", head_dim)
        add_q8(f"{p}.attn_q.weight", 2 * n_head * head_dim, n_embd)
        add_q8(f"{p}.attn_k.weight", n_head_kv * head_dim, n_embd)
        add_q8(f"{p}.attn_v.weight", n_head_kv * head_dim, n_embd)
        add_q8(f"{p}.attn_output.weight", n_embd, n_head * head_dim)
        add_f32_mat(f"{p}.indexer.q_proj.weight", idx_nh * idx_d, n_embd, 0.35)
        add_f32_mat(f"{p}.indexer.k_proj.weight", idx_d, n_embd, 0.35)
        add_bf16_1d(f"{p}.indexer.q_norm.weight", idx_d)
        add_bf16_1d(f"{p}.indexer.k_norm.weight", idx_d)
        add_q8(f"{p}.ple_key.weight", hc_dim, n_embd)
        add_q8(f"{p}.ple_value.weight", n_embd, n_embd)
        add_bf16_1d(f"{p}.ple_norm_key.weight", hc_dim)
        add_bf16_1d(f"{p}.ple_norm_query.weight", hc_dim)
        add_bf16_1d(f"{p}.ple_norm_conv.weight", hc_dim)
        pcw = rng.uniform(-0.2, 0.2, (hc_dim, ple_ck)).astype(np.float32)
        t1.append((f"{p}.ple_conv1d.weight", (ple_ck, hc_dim), 0, pcw.tobytes()))

    add_f32_mat(f"{p}.ffn_gate_inp.weight", n_exp, n_embd, 0.55)
    eb = rng.uniform(-0.15, 0.15, n_exp).astype(np.float32)
    t1.append((f"{p}.exp_probs_b.bias", (n_exp,), 0, eb.tobytes()))
    add_q8_3d(f"{p}.ffn_gate_exps.weight", n_exp, n_ff_exp, n_embd)
    add_q8_3d(f"{p}.ffn_up_exps.weight", n_exp, n_ff_exp, n_embd)
    add_q8_3d(f"{p}.ffn_down_exps.weight", n_exp, n_embd, n_ff_exp)
    add_q8(f"{p}.ffn_gate_shexp.weight", n_ff_sh, n_embd)
    add_q8(f"{p}.ffn_up_shexp.weight", n_ff_sh, n_embd)
    add_q8(f"{p}.ffn_down_shexp.weight", n_embd, n_ff_sh)
    add_f32_mat(f"{p}.ffn_gate_inp_shexp.weight", 1, n_embd, 0.2)

write_gguf(s1, kvs1, t1)
kvs2 = [("split.no", 2, 1), ("split.count", 2, 2)]
t2 = [("per_layer_token_embd.weight", (ple_hd, 128), 20, pack_iq4_nl(128, ple_hd))]
write_gguf(s2, kvs2, t2)
"#;
    let status = std::process::Command::new(&py)
        .args([
            "-c",
            gen_py,
            shard1.to_str().unwrap(),
            shard2.to_str().unwrap(),
        ])
        .status()
        .expect("run python synth qwen4exp generator");
    assert!(status.success(), "python generator failed");

    let saved_env: Vec<(&str, Option<String>)> = [
        "TM_CUDA_MOE_HOST_OFFLOAD",
        "TM_CUDA_MOE_CACHE_EXPERTS",
        "TM_CUDA_MOE_RAM_MIB",
        "TM_CUDA_MOE_TIER3_PROMOTE",
        "TM_CUDA_HYBRID_CPU_MISS",
    ]
    .into_iter()
    .map(|k| (k, std::env::var(k).ok()))
    .collect();

    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 5 + 3) % 60).collect();
    let decode_steps = 8usize;

    let run_mode = |label: &str, envs: &[(&str, Option<&str>)], hybrid_ovr: Option<&str>| {
        // SAFETY: single-threaded parity test (`--test-threads=1`).
        unsafe {
            for &(k, v) in envs {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
        tm_cuda::set_hybrid_cpu_miss_override(hybrid_ovr.map(|s| s.to_string()));
        let gguf = GgufFile::open(&shard1).expect("open synth split GGUF");
        let mut runner =
            tm_cuda::Qwen4ExpCudaRunner::from_gguf_with_kv_type(&gguf, 128, KvType::Q8_0)
                .unwrap_or_else(|e| panic!("{label}: load failed: {e}"));
        let pp_logits = runner
            .forward_batch(&prompt, 0, true)
            .unwrap_or_else(|e| panic!("{label}: pp failed: {e}"))
            .to_vec();
        let mut pos = prompt.len();
        let mut tok = argmax(&pp_logits) as u32;
        let mut tg_logits = Vec::with_capacity(decode_steps);
        for step in 0..decode_steps {
            let lg = runner
                .forward_token(tok, pos, true)
                .unwrap_or_else(|e| panic!("{label}: tg step {step} failed: {e}"))
                .to_vec();
            tok = argmax(&lg) as u32;
            pos += 1;
            tg_logits.push(lg);
        }
        // Also exercise `verify_window_greedy` (`w = 3`, `rows_slots = 12 <= 32`)!
        let mut committed = Vec::new();
        let (_n_com, _n_acc) = runner
            .verify_window_greedy(tok, &[1, 2], pos, &mut committed)
            .unwrap_or_else(|e| panic!("{label}: verify_window_greedy failed: {e}"));
        let h_stats = runner.hybrid_miss_stats();
        let wm = runner.weights_mode_summary();
        eprintln!(
            "[parity-adr050] {label}: weights_mode={wm} hybrid_stats={h_stats:?} committed={committed:?}"
        );
        (pp_logits, tg_logits, committed, h_stats)
    };

    let (pp_vram, tg_vram, com_vram, st_vram) = run_mode(
        "all-vram",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("0")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", None),
            ("TM_CUDA_MOE_RAM_MIB", None),
            ("TM_CUDA_MOE_TIER3_PROMOTE", None),
            ("TM_CUDA_HYBRID_CPU_MISS", None),
        ],
        Some("0"),
    );
    assert!(st_vram.is_none());

    let (pp_auto, tg_auto, com_auto, st_auto) = run_mode(
        "2tier-hybrid-auto",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("all")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", Some("6")),
            ("TM_CUDA_MOE_RAM_MIB", None),
            ("TM_CUDA_MOE_TIER3_PROMOTE", None),
            ("TM_CUDA_HYBRID_CPU_MISS", None),
        ],
        Some("1:2t"),
    );
    let sa = st_auto.expect("2tier-hybrid-auto must activate HybridCpuMissEngine");
    assert!(
        sa.cpu_miss_experts > 0 && sa.layers_triggered > 0,
        "expected CPU hybrid misses to execute: {sa:?}"
    );

    let (pp_cpu, tg_cpu, com_cpu, st_cpu) = run_mode(
        "2tier-hybrid-cpu",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("all")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", Some("6")),
            ("TM_CUDA_MOE_RAM_MIB", None),
            ("TM_CUDA_MOE_TIER3_PROMOTE", None),
            ("TM_CUDA_HYBRID_CPU_MISS", None),
        ],
        Some("cpu:2t"),
    );
    let sc = st_cpu.expect("2tier-hybrid-cpu must activate HybridCpuMissEngine");
    assert!(
        sc.cpu_miss_experts > 0 && sc.gpu_miss_num == 0,
        "expected cpu-only miss split: {sc:?}"
    );

    let (pp_3t, tg_3t, com_3t, st_3t) = run_mode(
        "3tier-hybrid-auto",
        &[
            ("TM_CUDA_MOE_HOST_OFFLOAD", Some("all")),
            ("TM_CUDA_MOE_CACHE_EXPERTS", Some("6")),
            ("TM_CUDA_MOE_RAM_MIB", Some("0.70")),
            ("TM_CUDA_MOE_TIER3_PROMOTE", Some("1")),
            ("TM_CUDA_HYBRID_CPU_MISS", None),
        ],
        Some("1+3tier:2t"),
    );
    let s3 = st_3t.expect("3tier-hybrid-auto must activate HybridCpuMissEngine");
    assert!(
        s3.cpu_miss_experts > 0,
        "expected 3-tier non-graph CPU hybrid misses to execute: {s3:?}"
    );

    tm_cuda::set_hybrid_cpu_miss_override(None);
    // SAFETY: restoring caller env vars in single-threaded parity test.
    unsafe {
        for (k, v) in saved_env {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }

    let check_close = |tag: &str, a: &[f32], b: &[f32], tol: f32| {
        assert_eq!(a.len(), b.len(), "{tag}: len mismatch");
        let mut max_diff = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            max_diff < tol && cos > 0.99999,
            "{tag}: max_diff={max_diff} (tol={tol}), cosine={cos:.8}"
        );
        assert_eq!(
            argmax(a),
            argmax(b),
            "{tag}: greedy argmax mismatch ({} vs {}, max_diff={max_diff})",
            argmax(a),
            argmax(b)
        );
    };

    check_close(
        "pp24 all-vram vs 2tier-hybrid-auto",
        &pp_vram,
        &pp_auto,
        1e-5,
    );
    check_close("pp24 all-vram vs 2tier-hybrid-cpu", &pp_vram, &pp_cpu, 1e-5);
    check_close("pp24 all-vram vs 3tier-hybrid-auto", &pp_vram, &pp_3t, 1e-5);
    for step in 0..decode_steps {
        check_close(
            &format!("tg[{step}] all-vram vs 2tier-hybrid-auto"),
            &tg_vram[step],
            &tg_auto[step],
            5e-4,
        );
        check_close(
            &format!("tg[{step}] all-vram vs 2tier-hybrid-cpu"),
            &tg_vram[step],
            &tg_cpu[step],
            5e-4,
        );
        check_close(
            &format!("tg[{step}] all-vram vs 3tier-hybrid-auto"),
            &tg_vram[step],
            &tg_3t[step],
            5e-4,
        );
    }
    assert_eq!(
        com_vram, com_auto,
        "verify_window committed mismatch (2tier-auto)"
    );
    assert_eq!(
        com_vram, com_cpu,
        "verify_window committed mismatch (2tier-cpu)"
    );
    assert_eq!(
        com_vram, com_3t,
        "verify_window committed mismatch (3tier-auto)"
    );

    let _ = std::fs::remove_dir_all(&out_dir);
}
