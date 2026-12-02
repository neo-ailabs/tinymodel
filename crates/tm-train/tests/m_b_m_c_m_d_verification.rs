//! Verification suite for Milestones `M-B` (`D2`), `M-C` (`D3`), and `M-D` (`D4`) (`ADR-029`):
//! 1. `M-B`: `run_data_augment` rephrasing + MinHash dedup + grounded QA anti-hallucination filter;
//! 2. `M-C`: Looped `Inkling-2` (`inkling2_loop`, `n_passes = 3`) 0-ULP zero-adapter forward gate,
//!    packed-sequence 0-ULP boundary isolation, and `f64` finite-difference Jacobian verification
//!    (`< 1e-3`) across Attention LoRA + Parallel Domain Expert + Hot-Expert LoRA;
//! 3. `M-D`: `Qwen3.6` (`qwen35moe` = GDN + FullAttn + Routed MoE + Shared Expert + Parallel Expert)
//!    0-ULP zero-adapter forward gate and `f64` finite-difference Jacobian verification (`< 1e-3`).

use std::path::{Path, PathBuf};

use tm_core::{DType, quantize_row_to_bytes};
use tm_cpu::{ThreadPool, active_kernels};
use tm_gguf::{GgufFile, MetadataValue, NewGgufTensor, write_gguf_file};
use tm_lora::LoraSet;
use tm_models::{Inkling2Model, Inkling2State, Qwen35Model, Qwen35State};
use tm_tokenizer::Tokenizer;
use tm_train::{
    CheckpointMode, DataAugmentConfig, Inkling2Trainer, LoraGradStore, LoraTargets,
    MoeAdapterConfig, Qwen35Trainer, SplitMix64, TrainDataset, TrainSample,
    init_lora_adapter_inkling2, init_lora_adapter_qwen35_moe, is_qa_grounded_in_chunk,
    parse_generated_qa_pairs, run_data_augment,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "tm_mb_mc_md_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).expect("mkdir temp");
        Self { path: p }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn enc_mat(rng: &mut SplitMix64, cols: usize, rows: usize, dtype: DType, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..rows * cols).map(|_| rng.uniform_sym(scale)).collect();
    let rb = dtype.row_bytes(cols);
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        quantize_row_to_bytes(
            dtype,
            &vals[r * cols..(r + 1) * cols],
            &mut out[r * rb..(r + 1) * rb],
        );
    }
    out
}

fn enc_3d(
    rng: &mut SplitMix64,
    cols: usize,
    rows: usize,
    n_exp: usize,
    dtype: DType,
    scale: f32,
) -> Vec<u8> {
    let rb = dtype.row_bytes(cols);
    let mut out = vec![0u8; n_exp * rows * rb];
    for e in 0..n_exp {
        let vals: Vec<f32> = (0..rows * cols).map(|_| rng.uniform_sym(scale)).collect();
        for r in 0..rows {
            let off = (e * rows + r) * rb;
            quantize_row_to_bytes(
                dtype,
                &vals[r * cols..(r + 1) * cols],
                &mut out[off..off + rb],
            );
        }
    }
    out
}

fn enc_f32_vec(rng: &mut SplitMix64, len: usize, base: f32, amp: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        let v = base + rng.uniform_sym(amp);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Builds a synthetic looped `inkling2_loop` GGUF (`n_layers_phys = 4`, `core = 1..3`, `n_passes = 3`
/// -> `8` logical visits, mixed `SWA` + `FullAttn`, `4` routed `SiTU` experts choosing `2`, `softcap = 30.0`).
fn write_synth_inkling2_loop_gguf(path: &Path, dtype: DType, seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let n_phys = 4usize;
    let d = 32usize;
    let n_ff = 32usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let nh = 2usize;
    let nh_kv = 1usize;
    let hd = 16usize;
    let n_rel = 4usize;
    let n_ext = 8usize;
    let n_swa = 4usize;
    let l_cache = 3usize;
    let blk_sz = 1usize;
    let cs = 1usize;
    let ce = 3usize;
    let n_passes = 3usize;
    let gate_rank = 4usize;
    let vocab_pad = 32usize;
    let vocab_unpad = 28usize;

    let tokens: Vec<MetadataValue> = (0..vocab_pad)
        .map(|i| match i {
            0 => MetadataValue::String("<bos>".into()),
            1 => MetadataValue::String("<eos>".into()),
            2 => MetadataValue::String(" ".into()),
            _ => MetadataValue::String(format!("tok{i}")),
        })
        .collect();
    let types = vec![MetadataValue::I32(1); vocab_pad];

    let meta = vec![
        (
            "general.architecture".into(),
            MetadataValue::String("inkling2_loop".into()),
        ),
        (
            "inkling2_loop.block_count".into(),
            MetadataValue::U32(n_phys as u32),
        ),
        (
            "inkling2_loop.context_length".into(),
            MetadataValue::U32(128),
        ),
        (
            "inkling2_loop.embedding_length".into(),
            MetadataValue::U32(d as u32),
        ),
        (
            "inkling2_loop.expert_feed_forward_length".into(),
            MetadataValue::U32(n_ff as u32),
        ),
        (
            "inkling2_loop.expert_count".into(),
            MetadataValue::U32(n_exp as u32),
        ),
        (
            "inkling2_loop.expert_used_count".into(),
            MetadataValue::U32(n_used as u32),
        ),
        (
            "inkling2_loop.expert_weights_scale".into(),
            MetadataValue::F32(1.25),
        ),
        (
            "inkling2_loop.attention.head_count".into(),
            MetadataValue::U32(nh as u32),
        ),
        (
            "inkling2_loop.attention.head_count_kv".into(),
            MetadataValue::U32(nh_kv as u32),
        ),
        (
            "inkling2_loop.attention.key_length".into(),
            MetadataValue::U32(hd as u32),
        ),
        (
            "inkling2_loop.attention.layer_norm_rms_epsilon".into(),
            MetadataValue::F32(1e-5),
        ),
        (
            "inkling2_loop.attention.sliding_window".into(),
            MetadataValue::U32(n_swa as u32),
        ),
        (
            "inkling2_loop.attention.sliding_window_pattern".into(),
            MetadataValue::Array(vec![
                MetadataValue::Bool(true),
                MetadataValue::Bool(false),
                MetadataValue::Bool(true),
                MetadataValue::Bool(false),
            ]),
        ),
        (
            "inkling2_loop.shortconv.l_cache".into(),
            MetadataValue::U32(l_cache as u32),
        ),
        (
            "inkling2_loop.activation.situ_beta".into(),
            MetadataValue::F32(1.5),
        ),
        (
            "inkling2_loop.activation.situ_linear_beta".into(),
            MetadataValue::F32(2.0),
        ),
        (
            "inkling2_loop.attn_res.block_size".into(),
            MetadataValue::U32(blk_sz as u32),
        ),
        (
            "inkling2_loop.final_logit_softcapping".into(),
            MetadataValue::F32(30.0),
        ),
        (
            "inkling2_loop.attention.relative_length".into(),
            MetadataValue::U32(n_rel as u32),
        ),
        (
            "inkling2_loop.attention.relative_extent".into(),
            MetadataValue::U32(n_ext as u32),
        ),
        (
            "inkling2_loop.attention.qk_clip".into(),
            MetadataValue::F32(0.8),
        ),
        (
            "inkling2_loop.attention.relative_clip".into(),
            MetadataValue::F32(0.8),
        ),
        (
            "inkling2_loop.attention.log_scale_floor".into(),
            MetadataValue::U32(2),
        ),
        (
            "inkling2_loop.attention.log_scale_alpha".into(),
            MetadataValue::F32(0.25),
        ),
        (
            "inkling2_loop.vocab_size".into(),
            MetadataValue::U32(vocab_pad as u32),
        ),
        (
            "inkling2_loop.vocab_size_unpadded".into(),
            MetadataValue::U32(vocab_unpad as u32),
        ),
        (
            "inkling2_loop.loop.start".into(),
            MetadataValue::U32(cs as u32),
        ),
        (
            "inkling2_loop.loop.end".into(),
            MetadataValue::U32(ce as u32),
        ),
        (
            "inkling2_loop.loop.count".into(),
            MetadataValue::U32(n_passes as u32),
        ),
        (
            "inkling2_loop.loop.gate_rank".into(),
            MetadataValue::U32(gate_rank as u32),
        ),
        (
            "inkling2_loop.loop.varying".into(),
            MetadataValue::Bool(false),
        ),
        (
            "tokenizer.ggml.model".into(),
            MetadataValue::String("gpt2".into()),
        ),
        ("tokenizer.ggml.tokens".into(), MetadataValue::Array(tokens)),
        (
            "tokenizer.ggml.token_type".into(),
            MetadataValue::Array(types),
        ),
        ("tokenizer.ggml.bos_token_id".into(), MetadataValue::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), MetadataValue::U32(1)),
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
            dims: vec![d, vocab_pad],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, vocab_pad, dtype, 0.4),
        },
        T {
            name: "token_embd_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
        },
        T {
            name: "output_res_query.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 0.0, 0.3),
        },
        T {
            name: "output_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
        },
        T {
            name: "output.weight".into(),
            dims: vec![d, vocab_pad],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, vocab_pad, dtype, 0.35),
        },
    ];

    let is_swa_arr = [true, false, true, false];
    for (ip, &swa) in is_swa_arr.iter().enumerate() {
        let q_dim = nh * hd;
        let kv_dim = nh_kv * hd;
        let ext = if swa { n_swa } else { n_ext };

        ts.push(T {
            name: format!("blk.{ip}.attn_q.weight"),
            dims: vec![d, q_dim],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, q_dim, dtype, 0.4),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_k.weight"),
            dims: vec![d, kv_dim],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, kv_dim, dtype, 0.4),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_v.weight"),
            dims: vec![d, kv_dim],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, kv_dim, dtype, 0.4),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_output.weight"),
            dims: vec![q_dim, d],
            dt: dtype,
            bytes: enc_mat(&mut rng, q_dim, d, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_gate.weight"),
            dims: vec![d, q_dim],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, q_dim, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_q_clip.weight"),
            dims: vec![hd, nh],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, q_dim, 1.0, 0.2),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_sink_proj.weight"),
            dims: vec![d, nh],
            dt: DType::F32,
            bytes: enc_mat(&mut rng, d, nh, DType::F32, 0.25),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_rel.weight"),
            dims: vec![d, nh * n_rel],
            dt: DType::F32,
            bytes: enc_mat(&mut rng, d, nh * n_rel, DType::F32, 0.35),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_rel_bias.weight"),
            dims: vec![n_rel, ext],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, ext * n_rel, 0.0, 0.25),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_rel_clip.weight"),
            dims: vec![n_rel, nh],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, nh * n_rel, 1.0, 0.2),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_k_conv.weight"),
            dims: vec![l_cache, kv_dim],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, kv_dim * l_cache, 0.0, 0.25),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_v_conv.weight"),
            dims: vec![l_cache, kv_dim],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, kv_dim * l_cache, 0.0, 0.25),
        });
        ts.push(T {
            name: format!("blk.{ip}.attn_post_conv.weight"),
            dims: vec![l_cache, d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d * l_cache, 0.0, 0.25),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_post_conv.weight"),
            dims: vec![l_cache, d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d * l_cache, 0.0, 0.25),
        });

        if swa {
            ts.push(T {
                name: format!("blk.{ip}.attn_norm.weight"),
                dims: vec![d],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
            });
        } else {
            for tag in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"] {
                ts.push(T {
                    name: format!("blk.{ip}.{tag}.weight"),
                    dims: vec![d],
                    dt: DType::F32,
                    bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
                });
            }
            for tag in ["attn_k_conv_proj", "attn_v_conv_proj"] {
                ts.push(T {
                    name: format!("blk.{ip}.{tag}.weight"),
                    dims: vec![d, l_cache * nh_kv],
                    dt: DType::F32,
                    bytes: enc_mat(&mut rng, d, l_cache * nh_kv, DType::F32, 0.25),
                });
            }
        }
        if ip > 0 {
            let rq_dims = if swa { vec![d] } else { vec![d, 3] };
            let rq_len = if swa { d } else { 3 * d };
            ts.push(T {
                name: format!("blk.{ip}.attn_res_query.weight"),
                dims: rq_dims,
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, rq_len, 0.0, 0.3),
            });
        }
        ts.push(T {
            name: format!("blk.{ip}.ffn_res_query.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 0.0, 0.3),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_gate_inp.weight"),
            dims: vec![d, n_exp],
            dt: DType::F32,
            bytes: enc_mat(&mut rng, d, n_exp, DType::F32, 0.35),
        });
        ts.push(T {
            name: format!("blk.{ip}.exp_probs_b.bias"),
            dims: vec![n_exp],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, n_exp, 0.0, 0.05),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_gate_up_exps.weight"),
            dims: vec![d, 2 * n_ff, n_exp],
            dt: dtype,
            bytes: enc_3d(&mut rng, d, 2 * n_ff, n_exp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_down_exps.weight"),
            dims: vec![n_ff, d, n_exp],
            dt: dtype,
            bytes: enc_3d(&mut rng, n_ff, d, n_exp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_gate_up_exps.scale"),
            dims: vec![n_exp],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, n_exp, 0.9, 0.1),
        });
        ts.push(T {
            name: format!("blk.{ip}.ffn_down_exps.scale"),
            dims: vec![n_exp],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, n_exp, 0.85, 0.1),
        });
    }

    for ip in cs..ce {
        ts.push(T {
            name: format!("blk.{ip}.loop_msg_query.weight"),
            dims: vec![d, 4],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, 4 * d, 0.0, 0.3),
        });
        for cname in ["q", "k", "v", "ffn"] {
            ts.push(T {
                name: format!("blk.{ip}.loop_{cname}_ctrl_down.weight"),
                dims: vec![2 * d, gate_rank],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, gate_rank * 2 * d, 0.0, 0.25),
            });
            ts.push(T {
                name: format!("blk.{ip}.loop_{cname}_ctrl_gain.weight"),
                dims: vec![gate_rank, d],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, d * gate_rank, 0.0, 0.25),
            });
            ts.push(T {
                name: format!("blk.{ip}.loop_{cname}_ctrl_forget.weight"),
                dims: vec![gate_rank, d],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, d * gate_rank, 0.0, 0.25),
            });
        }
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
    write_gguf_file(path, &meta, &views, 32).expect("write inkling2_loop gguf");
}

/// Builds a synthetic `qwen35moe` (`Qwen3.6-35B-A3B` structure: `GDN` + `Gated FullAttn` +
/// `4-choose-2` Routed MoE + Sigmoid-gated Shared Expert) GGUF.
fn write_synth_qwen35moe_gguf(path: &Path, dtype: DType, seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let d = 32usize;
    let n_layers = 2usize; // layer 0 = GDN + MoE, layer 1 = FullAttn + MoE
    let n_exp = 4usize;
    let n_used = 2usize;
    let ff_exp = 32usize;
    let ff_shexp = 32usize;
    let nh = 2usize;
    let nh_kv = 1usize;
    let hd = 16usize;
    let rope_dim = 8usize;
    let hk = 2usize;
    let hv = 2usize;
    let s_dim = 16usize;
    let d_inner = hv * s_dim;
    let conv_dim = 2 * hk * s_dim + d_inner;
    let conv_k = 4usize;
    let vocab = 32usize;

    let meta = vec![
        (
            "general.architecture".into(),
            MetadataValue::String("qwen35moe".into()),
        ),
        (
            "qwen35moe.block_count".into(),
            MetadataValue::U32(n_layers as u32),
        ),
        (
            "qwen35moe.embedding_length".into(),
            MetadataValue::U32(d as u32),
        ),
        (
            "qwen35moe.feed_forward_length".into(),
            MetadataValue::U32(ff_exp as u32),
        ),
        (
            "qwen35moe.expert_count".into(),
            MetadataValue::U32(n_exp as u32),
        ),
        (
            "qwen35moe.expert_used_count".into(),
            MetadataValue::U32(n_used as u32),
        ),
        (
            "qwen35moe.expert_feed_forward_length".into(),
            MetadataValue::U32(ff_exp as u32),
        ),
        (
            "qwen35moe.expert_shared_feed_forward_length".into(),
            MetadataValue::U32(ff_shexp as u32),
        ),
        (
            "qwen35moe.attention.head_count".into(),
            MetadataValue::U32(nh as u32),
        ),
        (
            "qwen35moe.attention.head_count_kv".into(),
            MetadataValue::U32(nh_kv as u32),
        ),
        (
            "qwen35moe.attention.key_length".into(),
            MetadataValue::U32(hd as u32),
        ),
        (
            "qwen35moe.rope.dimension_count".into(),
            MetadataValue::U32(rope_dim as u32),
        ),
        (
            "qwen35moe.rope.freq_base".into(),
            MetadataValue::F32(10000.0),
        ),
        (
            "qwen35moe.attention.layer_norm_rms_epsilon".into(),
            MetadataValue::F32(1e-5),
        ),
        (
            "qwen35moe.full_attention_interval".into(),
            MetadataValue::U32(2),
        ),
        (
            "qwen35moe.ssm.conv_kernel".into(),
            MetadataValue::U32(conv_k as u32),
        ),
        (
            "qwen35moe.ssm.state_size".into(),
            MetadataValue::U32(s_dim as u32),
        ),
        (
            "qwen35moe.ssm.group_count".into(),
            MetadataValue::U32(hk as u32),
        ),
        (
            "qwen35moe.ssm.time_step_rank".into(),
            MetadataValue::U32(hv as u32),
        ),
        (
            "qwen35moe.ssm.inner_size".into(),
            MetadataValue::U32(d_inner as u32),
        ),
        (
            "qwen35moe.vocab_size".into(),
            MetadataValue::U32(vocab as u32),
        ),
        ("qwen35moe.context_length".into(), MetadataValue::U32(128)),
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
            dt: dtype,
            bytes: enc_mat(&mut rng, d, vocab, dtype, 0.35),
        },
        T {
            name: "output_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
        },
        T {
            name: "output.weight".into(),
            dims: vec![d, vocab],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, vocab, dtype, 0.35),
        },
    ];

    for l in 0..n_layers {
        ts.push(T {
            name: format!("blk.{l}.attn_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
        });
        ts.push(T {
            name: format!("blk.{l}.post_attention_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 1.0, 0.15),
        });
        if l == 0 {
            ts.push(T {
                name: format!("blk.{l}.attn_qkv.weight"),
                dims: vec![d, conv_dim],
                dt: dtype,
                bytes: enc_mat(&mut rng, d, conv_dim, dtype, 0.35),
            });
            ts.push(T {
                name: format!("blk.{l}.attn_gate.weight"),
                dims: vec![d, d_inner],
                dt: dtype,
                bytes: enc_mat(&mut rng, d, d_inner, dtype, 0.35),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_alpha.weight"),
                dims: vec![d, hv],
                dt: DType::F32,
                bytes: enc_mat(&mut rng, d, hv, DType::F32, 0.2),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_beta.weight"),
                dims: vec![d, hv],
                dt: DType::F32,
                bytes: enc_mat(&mut rng, d, hv, DType::F32, 0.2),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_conv1d.weight"),
                dims: vec![conv_k, conv_dim],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, conv_dim * conv_k, 0.0, 0.25),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_a"),
                dims: vec![hv],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, hv, -0.5, 0.2),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_dt.bias"),
                dims: vec![hv],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, hv, 0.1, 0.05),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_norm.weight"),
                dims: vec![s_dim],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, s_dim, 1.0, 0.15),
            });
            ts.push(T {
                name: format!("blk.{l}.ssm_out.weight"),
                dims: vec![d_inner, d],
                dt: dtype,
                bytes: enc_mat(&mut rng, d_inner, d, dtype, 0.35),
            });
        } else {
            ts.push(T {
                name: format!("blk.{l}.attn_q_norm.weight"),
                dims: vec![hd],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, hd, 1.0, 0.15),
            });
            ts.push(T {
                name: format!("blk.{l}.attn_k_norm.weight"),
                dims: vec![hd],
                dt: DType::F32,
                bytes: enc_f32_vec(&mut rng, hd, 1.0, 0.15),
            });
            ts.push(T {
                name: format!("blk.{l}.attn_q.weight"),
                dims: vec![d, nh * hd * 2],
                dt: dtype,
                bytes: enc_mat(&mut rng, d, nh * hd * 2, dtype, 0.35),
            });
            ts.push(T {
                name: format!("blk.{l}.attn_k.weight"),
                dims: vec![d, nh_kv * hd],
                dt: dtype,
                bytes: enc_mat(&mut rng, d, nh_kv * hd, dtype, 0.35),
            });
            ts.push(T {
                name: format!("blk.{l}.attn_v.weight"),
                dims: vec![d, nh_kv * hd],
                dt: dtype,
                bytes: enc_mat(&mut rng, d, nh_kv * hd, dtype, 0.35),
            });
            ts.push(T {
                name: format!("blk.{l}.attn_output.weight"),
                dims: vec![nh * hd, d],
                dt: dtype,
                bytes: enc_mat(&mut rng, nh * hd, d, dtype, 0.35),
            });
        }

        // Routed MoE + Sigmoid-gated Shared Expert
        ts.push(T {
            name: format!("blk.{l}.ffn_gate_inp.weight"),
            dims: vec![d, n_exp],
            dt: DType::F32,
            bytes: enc_mat(&mut rng, d, n_exp, DType::F32, 0.35),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_gate_exps.weight"),
            dims: vec![d, ff_exp, n_exp],
            dt: dtype,
            bytes: enc_3d(&mut rng, d, ff_exp, n_exp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_up_exps.weight"),
            dims: vec![d, ff_exp, n_exp],
            dt: dtype,
            bytes: enc_3d(&mut rng, d, ff_exp, n_exp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_down_exps.weight"),
            dims: vec![ff_exp, d, n_exp],
            dt: dtype,
            bytes: enc_3d(&mut rng, ff_exp, d, n_exp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: enc_f32_vec(&mut rng, d, 0.0, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_gate_shexp.weight"),
            dims: vec![d, ff_shexp],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, ff_shexp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_up_shexp.weight"),
            dims: vec![d, ff_shexp],
            dt: dtype,
            bytes: enc_mat(&mut rng, d, ff_shexp, dtype, 0.35),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_down_shexp.weight"),
            dims: vec![ff_shexp, d],
            dt: dtype,
            bytes: enc_mat(&mut rng, ff_shexp, d, dtype, 0.35),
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
    write_gguf_file(path, &meta, &views, 32).expect("write qwen35moe gguf");
}

fn write_ascii_tokenizer_gguf(path: &Path) {
    let mut tokens = Vec::with_capacity(128);
    tokens.push(MetadataValue::String("<bos>".into()));
    tokens.push(MetadataValue::String("<eos>".into()));
    tokens.push(MetadataValue::String("\n".into()));
    for b in 32u8..=126u8 {
        tokens.push(MetadataValue::String((b as char).to_string()));
    }
    while tokens.len() < 128 {
        let idx = tokens.len();
        tokens.push(MetadataValue::String(format!("tok{idx}")));
    }
    let types = vec![MetadataValue::I32(1); 128];
    let meta = vec![
        (
            "general.architecture".into(),
            MetadataValue::String("llama".into()),
        ),
        (
            "tokenizer.ggml.model".into(),
            MetadataValue::String("gpt2".into()),
        ),
        ("tokenizer.ggml.tokens".into(), MetadataValue::Array(tokens)),
        (
            "tokenizer.ggml.token_type".into(),
            MetadataValue::Array(types),
        ),
        ("tokenizer.ggml.bos_token_id".into(), MetadataValue::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), MetadataValue::U32(1)),
    ];
    let dummy = [0u8; 16];
    let views = [NewGgufTensor {
        name: "dummy.weight",
        dims: &[4],
        dtype: DType::F32,
        data: &dummy,
    }];
    write_gguf_file(path, &meta, &views, 32).expect("write ascii tok gguf");
}

#[test]
fn milestone_mb_data_augment_grounded_qa_and_dedup() {
    let dir = TempDir::new("mb_aug");
    let src_file = dir.path.join("helios.txt");
    std::fs::write(
        &src_file,
        "HeliosBus v4.7 codenamed Vespera-9 runs at 38.4 MBaud across 44 subscriber nodes and uses emergency multicast address 0x7F.\n\nCryoTrim-16 sweeps termination resistance every 2.56 seconds in 0.75 Ohm steps below 36.0 Kelvin.",
    )
    .unwrap();

    let gguf_path = dir.path.join("tok_host.gguf");
    write_ascii_tokenizer_gguf(&gguf_path);
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();

    assert!(is_qa_grounded_in_chunk(
        "HeliosBus v4.7 codenamed Vespera-9 runs at 38.4 MBaud across 44 subscriber nodes.",
        "What is the codename of HeliosBus v4.7?",
        "Vespera-9"
    ));
    // Hallucinated number `99.9 MBaud` MUST be rejected!
    assert!(!is_qa_grounded_in_chunk(
        "HeliosBus v4.7 codenamed Vespera-9 runs at 38.4 MBaud across 44 subscriber nodes.",
        "What symbol rate does HeliosBus v4.7 use?",
        "99.9 MBaud"
    ));

    let parsed = parse_generated_qa_pairs(
        "1. Q: What is the codename?\nA: Vespera-9\n2. Question: What address is multicast?\nAnswer: 0x7F",
    );
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].1, "Vespera-9");
    assert_eq!(parsed[1].1, "0x7F");

    let out_dir = dir.path.join("aug_out");
    let cfg = DataAugmentConfig {
        input_path: src_file,
        out_dir: out_dir.clone(),
        rephrase_per_chunk: 2,
        qa_per_chunk: 3,
        max_new_tokens: 128,
        temperature: 0.6,
        dedup_jaccard: 0.85,
        max_chunks: 0,
        max_seq_tokens: 256,
        seed: 42,
    };

    let mut rephrase_call = 0usize;
    let rep = run_data_augment(&cfg, &tok, |prompt, _max_new, _temp, _seed| {
        if prompt.contains("Q&A pairs") {
            if prompt.contains("CryoTrim-16") {
                Ok(" What step size does CryoTrim-16 use?\nA: 0.75 Ohm\nQ: Below what temperature does CryoTrim-16 operate?\nA: 36.0 Kelvin\nQ: What fabricated current does it draw?\nA: 888 Amps".to_string())
            } else {
                Ok(" What is the codename of HeliosBus v4.7?\nA: Vespera-9\nQ: How many subscriber nodes are supported?\nA: 44\nQ: What fabricated voltage does it use?\nA: 999 Volts".to_string())
            }
        } else {
            rephrase_call += 1;
            if rephrase_call == 1 {
                // Exact duplicate of original chunk 0 -> MUST be dropped by MinHash!
                Ok("HeliosBus v4.7 codenamed Vespera-9 runs at 38.4 MBaud across 44 subscriber nodes and uses emergency multicast address 0x7F.".to_string())
            } else {
                Ok(format!(
                    "Technical note #{rephrase_call}: Vespera-9 signaling operates at 38.4 MBaud over 44 nodes with 0x7F emergency halt and 0.75 Ohm steps."
                ))
            }
        }
    })
    .unwrap();

    assert_eq!(rep.source_chunks, 2);
    assert_eq!(rep.raw_rephrasings, 4);
    assert!(rep.dedup_dropped_rephrasings >= 1);
    assert_eq!(rep.hallucination_filtered_qa, 2);
    assert_eq!(rep.kept_qa, 4);
    assert!(rep.qa_filter_rate > 0.0 && rep.qa_filter_rate < 1.0);
    assert!(out_dir.join("cpt.tmsft").exists());
    assert!(out_dir.join("sft.jsonl").exists());
    assert!(out_dir.join("qa.jsonl").exists());
}

#[test]
fn milestone_mc_inkling2_loop_0ulp_and_finite_diff_jacobian() {
    let dir = TempDir::new("mc_ink2");
    let pool = ThreadPool::new(2);
    let kt = active_kernels();

    // 1. 0-ULP Zero-Adapter Forward Parity (`Q8_0` quantized weights + `F16` KV + `3×` loop core!)
    let q8_path = dir.path.join("ink2_q8.gguf");
    write_synth_inkling2_loop_gguf(&q8_path, DType::Q8_0, 0x1234_5678);
    let gguf_q8 = GgufFile::open(&q8_path).unwrap();
    let m_q8 = Inkling2Model::from_gguf(&gguf_q8).unwrap();
    let toks = [3u32, 7, 11, 5, 19, 14];

    let mut st = Inkling2State::new(&m_q8, 32);
    for (pos, &tid) in toks.iter().enumerate() {
        m_q8.forward_token(&mut st, &pool, kt, tid, pos, pos + 1 == toks.len())
            .unwrap();
    }
    let mut tr_q8 = Inkling2Trainer::new(&m_q8, 32, 16);
    let mut tr_logits = vec![0.0f32; m_q8.cfg.vocab_size];
    tr_q8.forward_last_logits(&pool, None, &toks, &mut tr_logits);
    for (v, (&a, &b)) in st.logits().iter().zip(tr_logits.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Inkling-2 0-ULP forward mismatch at vocab {v}: inf={a} vs train={b}"
        );
    }

    // 2. Packed-sequence 0-ULP loss & gradient isolation across `doc_offs`
    let moe_cfg = MoeAdapterConfig {
        attn_lora: true,
        parallel_expert: true,
        parallel_rank: 6,
        parallel_alpha: 12.0,
        hot_experts: 2,
        hot_rank: 4,
    };
    let ds_prof = TrainDataset::from_samples(
        "prof",
        vec![TrainSample {
            tokens: toks.to_vec(),
            loss_mask: vec![0, 1, 1, 1, 1, 1],
            doc_offs: Vec::new(),
        }],
    )
    .unwrap();
    let mut ad_pack =
        init_lora_adapter_inkling2(&m_q8, &pool, 4, 8.0, &moe_cfg, Some(&ds_prof), 99).unwrap();
    let mut rng_b = SplitMix64::new(555);
    for name in &ad_pack.pair_order {
        let p = ad_pack.pairs.get_mut(name).unwrap();
        for v in &mut p.b {
            *v = rng_b.uniform_sym(0.08);
        }
    }

    let doc_a = TrainSample {
        tokens: vec![3, 7, 11, 5],
        loss_mask: vec![0, 1, 1, 1],
        doc_offs: Vec::new(),
    };
    let doc_b = TrainSample {
        tokens: vec![19, 14, 8, 22, 6],
        loss_mask: vec![0, 1, 1, 1, 1],
        doc_offs: Vec::new(),
    };
    let packed = TrainSample {
        tokens: vec![3, 7, 11, 5, 19, 14, 8, 22, 6],
        loss_mask: vec![0, 1, 1, 1, 0, 1, 1, 1, 1],
        doc_offs: vec![0, 4],
    };
    let mut ls_pack = LoraSet::new();
    ls_pack.push(ad_pack.clone(), 1.0);

    // Non-zero Attention + Parallel Expert + Hot-Expert LoRA 0-ULP inference parity vs `Inkling2Model::bind_lora`!
    let mut m_q8_lora = Inkling2Model::from_gguf(&gguf_q8).unwrap();
    m_q8_lora.bind_lora(&ls_pack);
    let mut st_lora = Inkling2State::new(&m_q8_lora, 32);
    for (pos, &tid) in toks.iter().enumerate() {
        m_q8_lora
            .forward_token(&mut st_lora, &pool, kt, tid, pos, pos + 1 == toks.len())
            .unwrap();
    }
    tr_q8.set_doc_offs(&[]);
    tr_q8.forward_last_logits(&pool, Some(&ad_pack), &toks, &mut tr_logits);
    for (v, (&a, &b)) in st_lora.logits().iter().zip(tr_logits.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Inkling-2 non-zero MoE LoRA 0-ULP mismatch at vocab {v}: inf={a} vs train={b}"
        );
    }
    tr_q8.set_doc_offs(&[]);
    let (la, na) = tr_q8.forward_loss_sum_with_accel(
        &pool,
        Some(&ls_pack),
        &doc_a.tokens,
        &doc_a.loss_mask,
        None,
    );
    let (lb, nb) = tr_q8.forward_loss_sum_with_accel(
        &pool,
        Some(&ls_pack),
        &doc_b.tokens,
        &doc_b.loss_mask,
        None,
    );
    tr_q8.set_doc_offs(&packed.doc_offs);
    let mask_only_a = [0u8, 1, 1, 1, 0, 0, 0, 0, 0];
    let mask_only_b = [0u8, 0, 0, 0, 0, 1, 1, 1, 1];
    let (lp_a, np_a) = tr_q8.forward_loss_sum_with_accel(
        &pool,
        Some(&ls_pack),
        &packed.tokens,
        &mask_only_a,
        None,
    );
    let (lp_b, np_b) = tr_q8.forward_loss_sum_with_accel(
        &pool,
        Some(&ls_pack),
        &packed.tokens,
        &mask_only_b,
        None,
    );
    let (lp, np) = tr_q8.forward_loss_sum_with_accel(
        &pool,
        Some(&ls_pack),
        &packed.tokens,
        &packed.loss_mask,
        None,
    );
    assert_eq!(na, np_a);
    assert_eq!(nb, np_b);
    assert_eq!(na + nb, np);
    assert_eq!(
        la.to_bits(),
        lp_a.to_bits(),
        "Inkling-2 packed doc_a 0-ULP f64 loss mismatch"
    );
    assert_eq!(
        lb.to_bits(),
        lp_b.to_bits(),
        "Inkling-2 packed doc_b 0-ULP f64 loss mismatch"
    );
    assert!(
        (la + lb).to_bits().abs_diff(lp.to_bits()) <= 1,
        "Inkling-2 packed combined f64 sum exceeded 1-ULP reassociation: {} vs {}",
        (la + lb).to_bits(),
        lp.to_bits()
    );

    // 3. `f64` Central Finite-Difference Jacobian Check (`< 1e-3`) across ALL 3 MoE adapter types
    //    (Attention LoRA + Parallel Domain Expert + Hot-Expert LoRA) on `F32` `inkling2_loop`!
    let f32_path = dir.path.join("ink2_f32.gguf");
    write_synth_inkling2_loop_gguf(&f32_path, DType::F32, 0xFACE_CAFE);
    let gguf_f32 = GgufFile::open(&f32_path).unwrap();
    let m_f32 = Inkling2Model::from_gguf(&gguf_f32).unwrap();
    let mut tr_f32 = Inkling2Trainer::new(&m_f32, 16, 16);
    tr_f32.exact_f32_kv_gradcheck = true;

    let mut ad =
        init_lora_adapter_inkling2(&m_f32, &pool, 4, 8.0, &moe_cfg, Some(&ds_prof), 123).unwrap();
    for name in &ad.pair_order {
        let p = ad.pairs.get_mut(name).unwrap();
        for v in &mut p.b {
            *v = rng_b.uniform_sym(0.12);
        }
    }

    let seq_toks = [4u32, 9, 13, 6, 17];
    let seq_mask = [0u8, 1, 1, 1, 1];
    let mut grads = LoraGradStore::from_adapter(&ad);
    grads.zero_grad();
    let _ = tr_f32
        .forward_backward_accum_with_accel(&pool, &ad, &mut grads, &seq_toks, &seq_mask, 1.0, None)
        .unwrap();

    // Verify analytical vs numerical gradients on prelude (`blk.0`), looped core (`blk.1`), and coda (`blk.3`)
    // across `attn_q`, `attn_output`, `ffn_parallel`, and hot experts `ffn_gate_up_exps.*` / `ffn_down_exps.*`!
    let eps = 1e-3f32;
    let mut checked = 0usize;
    let mut max_rel = 0.0f64;

    for pair_name in ad.pair_order.clone() {
        let check_this = pair_name.contains("blk.0.attn_q.")
            || pair_name.contains("blk.1.attn_output.")
            || pair_name.contains("blk.1.attn_gate.")
            || pair_name.contains("ffn_parallel")
            || pair_name.contains("ffn_gate_up_exps")
            || pair_name.contains("ffn_down_exps");
        if !check_this {
            continue;
        }
        for is_b in [false, true] {
            for elem_idx in [0usize, 3] {
                let anal = {
                    let g = &grads.grads[&pair_name];
                    let arr = if is_b { &g.db } else { &g.da };
                    if elem_idx >= arr.len() {
                        continue;
                    }
                    arr[elem_idx] as f64
                };
                if anal.abs() < 1e-5 {
                    continue;
                }
                let orig = {
                    let p = ad.pairs.get_mut(&pair_name).unwrap();
                    let arr = if is_b { &mut p.b } else { &mut p.a };
                    let o = arr[elem_idx];
                    arr[elem_idx] = o + eps;
                    o
                };
                let mut ls_p = LoraSet::new();
                ls_p.push(ad.clone(), 1.0);
                let (lp_sum, nv) = tr_f32.forward_loss_sum_with_accel(
                    &pool,
                    Some(&ls_p),
                    &seq_toks,
                    &seq_mask,
                    None,
                );
                let ids_p = tr_f32.visit_top_ids().to_vec();

                {
                    let p = ad.pairs.get_mut(&pair_name).unwrap();
                    let arr = if is_b { &mut p.b } else { &mut p.a };
                    arr[elem_idx] = orig - eps;
                }
                let mut ls_m = LoraSet::new();
                ls_m.push(ad.clone(), 1.0);
                let (lm_sum, _) = tr_f32.forward_loss_sum_with_accel(
                    &pool,
                    Some(&ls_m),
                    &seq_toks,
                    &seq_mask,
                    None,
                );
                let ids_m = tr_f32.visit_top_ids().to_vec();

                {
                    let p = ad.pairs.get_mut(&pair_name).unwrap();
                    let arr = if is_b { &mut p.b } else { &mut p.a };
                    arr[elem_idx] = orig;
                }

                if ids_p != ids_m {
                    // Discrete top-k argmax router kink crossed between +eps and -eps; skip non-differentiable point
                    continue;
                }

                let num = ((lp_sum - lm_sum) / (nv as f64)) / (2.0 * (eps as f64));
                let rel = (anal - num).abs() / anal.abs().max(num.abs()).max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 1e-3,
                    "Inkling-2 grad mismatch on {pair_name} (is_b={is_b}, idx={elem_idx}): anal={anal:.6e} vs num={num:.6e} (rel={rel:.3e})"
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 16,
        "expected >= 16 checked parameters, got {checked}"
    );
    eprintln!(
        "[M-C] Inkling-2 looped MoE Jacobian OK ({checked} params checked, max_rel={max_rel:.3e})"
    );
}

#[test]
fn milestone_md_qwen35moe_0ulp_and_finite_diff_jacobian() {
    let dir = TempDir::new("md_q35moe");
    let pool = ThreadPool::new(2);
    let kt = active_kernels();

    // 1. 0-ULP Zero-Adapter Forward Parity (`Q4_0` `qwen35moe`: GDN + FullAttn + Routed MoE + Shared Expert)
    let q4_path = dir.path.join("q35moe_q4.gguf");
    write_synth_qwen35moe_gguf(&q4_path, DType::Q4_0, 0x2026_3536);
    let gguf_q4 = GgufFile::open(&q4_path).unwrap();
    let m_q4 = Qwen35Model::from_gguf(&gguf_q4).unwrap();
    let toks = [2u32, 6, 11, 15, 9, 4];

    let mut st = Qwen35State::new(&m_q4, 32);
    m_q4.forward_batch(&mut st, &pool, kt, &toks, 0, true)
        .unwrap();
    let mut tr_q4 = Qwen35Trainer::new(&m_q4, 32, 16, CheckpointMode::Fp32);
    let mut tr_logits = vec![0.0f32; m_q4.cfg.vocab_size];
    tr_q4.forward_last_logits(&pool, None, &toks, &mut tr_logits);
    for (v, (&a, &b)) in st.logits().iter().zip(tr_logits.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "qwen35moe 0-ULP forward mismatch at vocab {v}: inf={a} vs train={b}"
        );
    }

    // 2. `f64` Finite-Difference Jacobian Check (`< 1e-3`) on `F32` `qwen35moe` with
    //    GDN LoRA + FullAttn LoRA + Shared-Expert LoRA + Parallel Domain Expert!
    let f32_path = dir.path.join("q35moe_f32.gguf");
    write_synth_qwen35moe_gguf(&f32_path, DType::F32, 0x8888_9999);
    let gguf_f32 = GgufFile::open(&f32_path).unwrap();
    let m_f32 = Qwen35Model::from_gguf(&gguf_f32).unwrap();
    let mut tr_f32 = Qwen35Trainer::new(&m_f32, 16, 16, CheckpointMode::Fp32);
    tr_f32.exact_f32_kv_gradcheck = true;

    let targets = LoraTargets::parse_csv("q,k,v,o,gate,up,down").unwrap();
    let moe_cfg = MoeAdapterConfig {
        attn_lora: true,
        parallel_expert: true,
        parallel_rank: 6,
        parallel_alpha: 12.0,
        hot_experts: 0,
        hot_rank: 0,
    };
    let mut ad = init_lora_adapter_qwen35_moe(&m_f32, 4, 8.0, &targets, &moe_cfg, 777).unwrap();
    let mut rng_b = SplitMix64::new(321);
    for name in &ad.pair_order {
        let p = ad.pairs.get_mut(name).unwrap();
        for v in &mut p.b {
            *v = rng_b.uniform_sym(0.12);
        }
    }

    let seq_toks = [3u32, 8, 12, 5, 14];
    let seq_mask = [0u8, 1, 1, 1, 1];
    let mut grads = LoraGradStore::from_adapter(&ad);
    grads.zero_grad();
    let _ = tr_f32
        .forward_backward_accum_with_accel(&pool, &ad, &mut grads, &seq_toks, &seq_mask, 1.0, None)
        .unwrap();

    let eps = 1e-3f32;
    let mut checked = 0usize;
    let mut max_rel = 0.0f64;
    for pair_name in ad.pair_order.clone() {
        for is_b in [false, true] {
            for elem_idx in [0usize, 2] {
                let anal = {
                    let g = &grads.grads[&pair_name];
                    let arr = if is_b { &g.db } else { &g.da };
                    if elem_idx >= arr.len() {
                        continue;
                    }
                    arr[elem_idx] as f64
                };
                if anal.abs() < 1e-5 {
                    continue;
                }
                let orig = {
                    let p = ad.pairs.get_mut(&pair_name).unwrap();
                    let arr = if is_b { &mut p.b } else { &mut p.a };
                    let o = arr[elem_idx];
                    arr[elem_idx] = o + eps;
                    o
                };
                let mut ls_p = LoraSet::new();
                ls_p.push(ad.clone(), 1.0);
                let (lp_sum, nv) = tr_f32.forward_loss_sum_with_accel(
                    None,
                    &pool,
                    Some(&ls_p),
                    &seq_toks,
                    &seq_mask,
                );
                {
                    let p = ad.pairs.get_mut(&pair_name).unwrap();
                    let arr = if is_b { &mut p.b } else { &mut p.a };
                    arr[elem_idx] = orig - eps;
                }
                let mut ls_m = LoraSet::new();
                ls_m.push(ad.clone(), 1.0);
                let (lm_sum, _) = tr_f32.forward_loss_sum_with_accel(
                    None,
                    &pool,
                    Some(&ls_m),
                    &seq_toks,
                    &seq_mask,
                );
                {
                    let p = ad.pairs.get_mut(&pair_name).unwrap();
                    let arr = if is_b { &mut p.b } else { &mut p.a };
                    arr[elem_idx] = orig;
                }
                let num = ((lp_sum - lm_sum) / (nv as f64)) / (2.0 * (eps as f64));
                // Combined relative (`5e-4`) + `f32` forward rounding floor, matching `p2a_qlora_verification.rs:307`
                let rel = (anal - num).abs() / anal.abs().max(num.abs()).max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 5e-4,
                    "qwen35moe grad mismatch on {pair_name} (is_b={is_b}, idx={elem_idx}): anal={anal:.6e} vs num={num:.6e} (rel={rel:.3e})"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 12);
    eprintln!("[M-D] qwen35moe Jacobian OK ({checked} params checked, max_rel={max_rel:.3e})");
}
