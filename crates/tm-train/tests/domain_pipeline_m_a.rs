//! Milestone `M-A` (`ADR-029` `D1`) Domain Pipeline, 0-ULP Sequence Packing,
//! Bit-Exact Seed Reproducibility, and Evaluation Verification Suite.

use std::path::{Path, PathBuf};

use tm_core::{DType, quantize_row_to_bytes};
use tm_cpu::ThreadPool;
use tm_gguf::{GgufFile, MetadataValue, NewGgufTensor, write_gguf_file};
use tm_lora::LoraSet;
use tm_models::{LlamaModel, Qwen35Model};
use tm_runtime::CpuModel;
use tm_tokenizer::Tokenizer;
use tm_train::{
    CheckpointMode, DataPrepareConfig, LlamaTrainer, LoraGradStore, LoraTargets, QloraConfig,
    Qwen35Trainer, SplitMix64, TrainDataset, TrainSample, eval_dataset_ppl,
    evaluate_closed_book_qa, init_lora_adapter, init_lora_adapter_qwen35, load_qa_jsonl,
    run_cpu_qlora_training_ext, run_data_prepare,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "tm_domain_ma_{tag}_{}_{}",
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

fn encode_tensor(
    rng: &mut SplitMix64,
    cols: usize,
    rows: usize,
    dtype: DType,
    scale: f32,
) -> Vec<u8> {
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

fn encode_norm_f32(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        let v = 1.0f32 + rng.uniform_sym(0.15);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_synth_qwen3_gguf(path: &Path, dtype: DType, seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let d = 32usize;
    let ff = 64usize;
    let n_layers = 2usize;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let hd = 16usize;
    let q_dim = n_head * hd;
    let kv_dim = n_head_kv * hd;
    let vocab = 32usize;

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
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, vocab, dtype, 0.3),
        },
        T {
            name: "output_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        },
        T {
            name: "output.weight".into(),
            dims: vec![d, vocab],
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, vocab, dtype, 0.3),
        },
    ];
    for l in 0..n_layers {
        ts.push(T {
            name: format!("blk.{l}.attn_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_q_norm.weight"),
            dims: vec![hd],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_k_norm.weight"),
            dims: vec![hd],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, hd),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_q.weight"),
            dims: vec![d, q_dim],
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, q_dim, dtype, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_k.weight"),
            dims: vec![d, kv_dim],
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, kv_dim, dtype, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_v.weight"),
            dims: vec![d, kv_dim],
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, kv_dim, dtype, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.attn_output.weight"),
            dims: vec![q_dim, d],
            dt: dtype,
            bytes: encode_tensor(&mut rng, q_dim, d, dtype, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_norm.weight"),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_gate.weight"),
            dims: vec![d, ff],
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, ff, dtype, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_up.weight"),
            dims: vec![d, ff],
            dt: dtype,
            bytes: encode_tensor(&mut rng, d, ff, dtype, 0.25),
        });
        ts.push(T {
            name: format!("blk.{l}.ffn_down.weight"),
            dims: vec![ff, d],
            dt: dtype,
            bytes: encode_tensor(&mut rng, ff, d, dtype, 0.25),
        });
    }

    let refs: Vec<NewGgufTensor<'_>> = ts
        .iter()
        .map(|t| NewGgufTensor {
            name: &t.name,
            dims: &t.dims,
            dtype: t.dt,
            data: &t.bytes,
        })
        .collect();
    write_gguf_file(path, &meta, &refs, 32).expect("write synth qwen3 gguf");
}

fn write_synth_qwen35_gguf(path: &Path, mat_dtype: DType, seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let d = 32usize;
    let ff = 64usize;
    let n_layers = 2usize; // blk.0 = GDN, blk.1 = FullAttn
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let hd = 16usize;
    let rope_dim = 8usize;
    let q_dim = n_head * hd;
    let qg_dim = q_dim * 2;
    let kv_dim = n_head_kv * hd;
    let d_conv = 4usize;
    let hk = 2usize;
    let hv = 4usize;
    let s_dim = 32usize;
    let d_inner = hv * s_dim;
    let conv_dim = 2 * hk * s_dim + d_inner;
    let vocab = 32usize;

    let meta = vec![
        (
            "general.architecture".into(),
            MetadataValue::String("qwen35".into()),
        ),
        (
            "qwen35.block_count".into(),
            MetadataValue::U32(n_layers as u32),
        ),
        (
            "qwen35.embedding_length".into(),
            MetadataValue::U32(d as u32),
        ),
        (
            "qwen35.feed_forward_length".into(),
            MetadataValue::U32(ff as u32),
        ),
        (
            "qwen35.attention.head_count".into(),
            MetadataValue::U32(n_head as u32),
        ),
        (
            "qwen35.attention.head_count_kv".into(),
            MetadataValue::U32(n_head_kv as u32),
        ),
        (
            "qwen35.attention.key_length".into(),
            MetadataValue::U32(hd as u32),
        ),
        (
            "qwen35.rope.dimension_count".into(),
            MetadataValue::U32(rope_dim as u32),
        ),
        ("qwen35.rope.freq_base".into(), MetadataValue::F32(10000.0)),
        (
            "qwen35.attention.layer_norm_rms_epsilon".into(),
            MetadataValue::F32(1e-5),
        ),
        (
            "qwen35.full_attention_interval".into(),
            MetadataValue::U32(2),
        ),
        (
            "qwen35.ssm.conv_kernel".into(),
            MetadataValue::U32(d_conv as u32),
        ),
        (
            "qwen35.ssm.state_size".into(),
            MetadataValue::U32(s_dim as u32),
        ),
        (
            "qwen35.ssm.group_count".into(),
            MetadataValue::U32(hk as u32),
        ),
        (
            "qwen35.ssm.time_step_rank".into(),
            MetadataValue::U32(hv as u32),
        ),
        (
            "qwen35.ssm.inner_size".into(),
            MetadataValue::U32(d_inner as u32),
        ),
        ("qwen35.vocab_size".into(), MetadataValue::U32(vocab as u32)),
        ("qwen35.context_length".into(), MetadataValue::U32(256)),
    ];

    struct T {
        name: String,
        dims: Vec<usize>,
        dt: DType,
        bytes: Vec<u8>,
    }
    let mut ssm_a_bytes = Vec::new();
    for _ in 0..hv {
        let v = -0.35f32 - rng.uniform_sym(0.15).abs();
        ssm_a_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let ts = vec![
        T {
            name: "token_embd.weight".into(),
            dims: vec![d, vocab],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, vocab, mat_dtype, 0.3),
        },
        T {
            name: "output_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        },
        T {
            name: "output.weight".into(),
            dims: vec![d, vocab],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, vocab, mat_dtype, 0.3),
        },
        T {
            name: "blk.0.attn_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        },
        T {
            name: "blk.0.post_attention_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        },
        T {
            name: "blk.0.attn_qkv.weight".into(),
            dims: vec![d, conv_dim],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, conv_dim, mat_dtype, 0.25),
        },
        T {
            name: "blk.0.attn_gate.weight".into(),
            dims: vec![d, d_inner],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, d_inner, mat_dtype, 0.25),
        },
        T {
            name: "blk.0.ssm_alpha.weight".into(),
            dims: vec![d, hv],
            dt: DType::F32,
            bytes: encode_tensor(&mut rng, d, hv, DType::F32, 0.25),
        },
        T {
            name: "blk.0.ssm_beta.weight".into(),
            dims: vec![d, hv],
            dt: DType::F32,
            bytes: encode_tensor(&mut rng, d, hv, DType::F32, 0.25),
        },
        T {
            name: "blk.0.ssm_conv1d.weight".into(),
            dims: vec![d_conv, conv_dim],
            dt: DType::F32,
            bytes: encode_tensor(&mut rng, d_conv, conv_dim, DType::F32, 0.35),
        },
        T {
            name: "blk.0.ssm_a".into(),
            dims: vec![hv],
            dt: DType::F32,
            bytes: ssm_a_bytes,
        },
        T {
            name: "blk.0.ssm_dt.bias".into(),
            dims: vec![hv],
            dt: DType::F32,
            bytes: encode_tensor(&mut rng, hv, 1, DType::F32, 0.3),
        },
        T {
            name: "blk.0.ssm_norm.weight".into(),
            dims: vec![s_dim],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, s_dim),
        },
        T {
            name: "blk.0.ssm_out.weight".into(),
            dims: vec![d_inner, d],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d_inner, d, mat_dtype, 0.25),
        },
        T {
            name: "blk.0.ffn_gate.weight".into(),
            dims: vec![d, ff],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, ff, mat_dtype, 0.25),
        },
        T {
            name: "blk.0.ffn_up.weight".into(),
            dims: vec![d, ff],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, ff, mat_dtype, 0.25),
        },
        T {
            name: "blk.0.ffn_down.weight".into(),
            dims: vec![ff, d],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, ff, d, mat_dtype, 0.25),
        },
        T {
            name: "blk.1.attn_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        },
        T {
            name: "blk.1.post_attention_norm.weight".into(),
            dims: vec![d],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, d),
        },
        T {
            name: "blk.1.attn_q_norm.weight".into(),
            dims: vec![hd],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, hd),
        },
        T {
            name: "blk.1.attn_k_norm.weight".into(),
            dims: vec![hd],
            dt: DType::F32,
            bytes: encode_norm_f32(&mut rng, hd),
        },
        T {
            name: "blk.1.attn_q.weight".into(),
            dims: vec![d, qg_dim],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, qg_dim, mat_dtype, 0.25),
        },
        T {
            name: "blk.1.attn_k.weight".into(),
            dims: vec![d, kv_dim],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, kv_dim, mat_dtype, 0.25),
        },
        T {
            name: "blk.1.attn_v.weight".into(),
            dims: vec![d, kv_dim],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, kv_dim, mat_dtype, 0.25),
        },
        T {
            name: "blk.1.attn_output.weight".into(),
            dims: vec![q_dim, d],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, q_dim, d, mat_dtype, 0.25),
        },
        T {
            name: "blk.1.ffn_gate.weight".into(),
            dims: vec![d, ff],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, d, ff, mat_dtype, 0.25),
        },
        T {
            name: "blk.1.ffn_up.weight".into(),
            dims: vec![d, ff],
            dt: DType::Q4_0,
            bytes: encode_tensor(&mut rng, d, ff, DType::Q4_0, 0.25),
        },
        T {
            name: "blk.1.ffn_down.weight".into(),
            dims: vec![ff, d],
            dt: mat_dtype,
            bytes: encode_tensor(&mut rng, ff, d, mat_dtype, 0.25),
        },
    ];
    let refs: Vec<NewGgufTensor<'_>> = ts
        .iter()
        .map(|t| NewGgufTensor {
            name: &t.name,
            dims: &t.dims,
            dtype: t.dt,
            data: &t.bytes,
        })
        .collect();
    write_gguf_file(path, &meta, &refs, 32).expect("write synth qwen35 gguf");
}

/// Hard Gate 1 (`ADR-029` `D1`): 0-ULP per-document loss & gradient equivalence under `--pack`
/// across BOTH `Qwen3` (`LlamaTrainer`) AND `Qwen3.5` (`GDN` conv1d + recurrence + `FullAttn`, crossing `GDN_STATE_CKPT_STRIDE = 8`)!
#[test]
fn sequence_packing_0ulp_loss_and_gradient_isolation() {
    let tmp = TempDir::new("pack_0ulp");
    let pool = ThreadPool::new(2);
    let targets = LoraTargets::parse_csv("all").unwrap();

    // Three documents of varying lengths (total = 7 + 11 + 9 = 27 tokens, crossing `GDN_STATE_CKPT_STRIDE = 8` at non-aligned offsets 7 and 18!)
    let doc_a = TrainSample {
        tokens: vec![1, 5, 9, 13, 17, 21, 25],
        loss_mask: vec![0, 1, 1, 1, 1, 1, 1],
        doc_offs: Vec::new(),
    };
    let doc_b = TrainSample {
        tokens: vec![2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11],
        loss_mask: vec![0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        doc_offs: Vec::new(),
    };
    let doc_c = TrainSample {
        tokens: vec![4, 8, 12, 16, 20, 24, 28, 15, 19],
        loss_mask: vec![0, 1, 1, 1, 1, 1, 1, 1, 1],
        doc_offs: Vec::new(),
    };

    let raw_ds =
        TrainDataset::from_samples("raw3", vec![doc_a.clone(), doc_b.clone(), doc_c.clone()])
            .unwrap();
    let packed_ds = raw_ds.pack_sequences(64, 42, false).unwrap();
    assert_eq!(packed_ds.samples.len(), 1);
    let packed = &packed_ds.samples[0];
    assert_eq!(packed.doc_offs, vec![0, 7, 18]);
    assert_eq!(packed.supervised_count(), raw_ds.supervised_tokens);

    // 1. Qwen3 (`LlamaTrainer`): 0-ULP per-document loss + backward gradient equivalence
    let p_q3 = tmp.path.join("qwen3_pack.gguf");
    write_synth_qwen3_gguf(&p_q3, DType::Q4_0, 0x1234);
    let g_q3 = GgufFile::open(&p_q3).unwrap();
    let m_q3 = LlamaModel::from_gguf(&g_q3).unwrap();
    let mut ad_q3 = init_lora_adapter(&m_q3, 4, 8.0, &targets, 99).unwrap();
    // Make `B` non-zero so active LoRA side-branches also participate in 0-ULP check!
    for pair in ad_q3.pairs.values_mut() {
        for (i, b) in pair.b.iter_mut().enumerate() {
            *b = ((i as f32 * 0.17).sin()) * 0.05;
        }
    }
    let mut lset_q3 = LoraSet::new();
    lset_q3.push(ad_q3.clone(), 1.0);

    let mut tr_q3 = LlamaTrainer::new(&m_q3, 64, 4, CheckpointMode::Fp32);
    for (seg_idx, standalone) in [&doc_a, &doc_b, &doc_c].iter().enumerate() {
        tr_q3.set_doc_offs(&[]);
        let (solo_sum, solo_cnt) = tr_q3.forward_loss_sum_with_accel(
            None,
            &pool,
            Some(&lset_q3),
            &standalone.tokens,
            &standalone.loss_mask,
        );

        // Mask ONLY `seg_idx` inside the packed sample!
        let seg_start = packed.doc_offs[seg_idx];
        let seg_end = packed
            .doc_offs
            .get(seg_idx + 1)
            .copied()
            .unwrap_or(packed.tokens.len());
        let mut isolated_mask = vec![0u8; packed.loss_mask.len()];
        isolated_mask[seg_start..seg_end].copy_from_slice(&packed.loss_mask[seg_start..seg_end]);

        tr_q3.set_doc_offs(&packed.doc_offs);
        let (pack_sum, pack_cnt) = tr_q3.forward_loss_sum_with_accel(
            None,
            &pool,
            Some(&lset_q3),
            &packed.tokens,
            &isolated_mask,
        );
        assert_eq!(solo_cnt, pack_cnt);
        assert_eq!(
            (solo_sum as f32).to_bits(),
            (pack_sum as f32).to_bits(),
            "Qwen3 packed doc {seg_idx} loss NOT 0-ULP: solo={solo_sum} packed={pack_sum}"
        );
    }

    // Backward gradient parity on Qwen3 (`grads_packed` vs weighted sum of standalone `grads`)
    let tot_sup = packed.supervised_count() as f32;
    let mut grads_sum_q3 = LoraGradStore::from_adapter(&ad_q3);
    grads_sum_q3.zero_grad();
    tr_q3.set_doc_offs(&[]);
    for standalone in [&doc_a, &doc_b, &doc_c] {
        let w = (standalone.supervised_count() as f32) / tot_sup;
        tr_q3.forward_backward_microbatch(
            &pool,
            &ad_q3,
            &mut grads_sum_q3,
            &standalone.tokens,
            &standalone.loss_mask,
            w,
        );
    }
    let mut grads_pack_q3 = LoraGradStore::from_adapter(&ad_q3);
    grads_pack_q3.zero_grad();
    tr_q3.set_doc_offs(&packed.doc_offs);
    tr_q3.forward_backward_microbatch(
        &pool,
        &ad_q3,
        &mut grads_pack_q3,
        &packed.tokens,
        &packed.loss_mask,
        1.0,
    );
    for (name, gp) in &grads_pack_q3.grads {
        let gs = &grads_sum_q3.grads[name];
        for (a, b) in gp.da.iter().zip(gs.da.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "Qwen3 packed da mismatch on {name}: {a} vs {b}"
            );
        }
        for (a, b) in gp.db.iter().zip(gs.db.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "Qwen3 packed db mismatch on {name}: {a} vs {b}"
            );
        }
    }

    // 2. Qwen3.5 (`GDN + FullAttn`): 0-ULP per-document loss + backward gradient equivalence
    let p_q35 = tmp.path.join("qwen35_pack.gguf");
    write_synth_qwen35_gguf(&p_q35, DType::Q4_0, 0x5678);
    let g_q35 = GgufFile::open(&p_q35).unwrap();
    let m_q35 = Qwen35Model::from_gguf(&g_q35).unwrap();
    let mut ad_q35 = init_lora_adapter_qwen35(&m_q35, 4, 8.0, &targets, 101).unwrap();
    for pair in ad_q35.pairs.values_mut() {
        for (i, b) in pair.b.iter_mut().enumerate() {
            *b = ((i as f32 * 0.13).cos()) * 0.05;
        }
    }
    let mut lset_q35 = LoraSet::new();
    lset_q35.push(ad_q35.clone(), 1.0);

    let mut tr_q35 = Qwen35Trainer::new(&m_q35, 64, 4, CheckpointMode::Fp32);
    for (seg_idx, standalone) in [&doc_a, &doc_b, &doc_c].iter().enumerate() {
        tr_q35.set_doc_offs(&[]);
        let (solo_sum, solo_cnt) = tr_q35.forward_loss_sum_with_accel(
            None,
            &pool,
            Some(&lset_q35),
            &standalone.tokens,
            &standalone.loss_mask,
        );
        let seg_start = packed.doc_offs[seg_idx];
        let seg_end = packed
            .doc_offs
            .get(seg_idx + 1)
            .copied()
            .unwrap_or(packed.tokens.len());
        let mut isolated_mask = vec![0u8; packed.loss_mask.len()];
        isolated_mask[seg_start..seg_end].copy_from_slice(&packed.loss_mask[seg_start..seg_end]);

        tr_q35.set_doc_offs(&packed.doc_offs);
        let (pack_sum, pack_cnt) = tr_q35.forward_loss_sum_with_accel(
            None,
            &pool,
            Some(&lset_q35),
            &packed.tokens,
            &isolated_mask,
        );
        assert_eq!(solo_cnt, pack_cnt);
        assert_eq!(
            (solo_sum as f32).to_bits(),
            (pack_sum as f32).to_bits(),
            "Qwen3.5 GDN+FullAttn packed doc {seg_idx} loss NOT 0-ULP: solo={solo_sum} packed={pack_sum}"
        );
    }

    let mut grads_sum_q35 = LoraGradStore::from_adapter(&ad_q35);
    grads_sum_q35.zero_grad();
    tr_q35.set_doc_offs(&[]);
    for standalone in [&doc_a, &doc_b, &doc_c] {
        let w = (standalone.supervised_count() as f32) / tot_sup;
        tr_q35.forward_backward_microbatch(
            None,
            &pool,
            &ad_q35,
            &mut grads_sum_q35,
            &standalone.tokens,
            &standalone.loss_mask,
            w,
        );
    }
    let mut grads_pack_q35 = LoraGradStore::from_adapter(&ad_q35);
    grads_pack_q35.zero_grad();
    tr_q35.set_doc_offs(&packed.doc_offs);
    tr_q35.forward_backward_microbatch(
        None,
        &pool,
        &ad_q35,
        &mut grads_pack_q35,
        &packed.tokens,
        &packed.loss_mask,
        1.0,
    );
    for (name, gp) in &grads_pack_q35.grads {
        let gs = &grads_sum_q35.grads[name];
        for (a, b) in gp.da.iter().zip(gs.da.iter()) {
            assert!(
                (a - b).abs() < 2e-5,
                "Qwen3.5 GDN packed da mismatch on {name}: {a} vs {b}"
            );
        }
        for (a, b) in gp.db.iter().zip(gs.db.iter()) {
            assert!(
                (a - b).abs() < 2e-5,
                "Qwen3.5 GDN packed db mismatch on {name}: {a} vs {b}"
            );
        }
    }
}

/// Hard Gate 2 (`ADR-029` `D1`): Bit-exact deterministic loss curve across repeated multi-epoch
/// shuffled runs (`--epochs 2 --shuffle --val-data`) + validation PPL drop + QA & data-prepare checks.
#[test]
fn deterministic_epochs_shuffle_val_ppl_and_data_prepare() {
    let tmp = TempDir::new("det_epochs");
    let p_q35 = tmp.path.join("qwen35_det.gguf");
    write_synth_qwen35_gguf(&p_q35, DType::Q4_0, 0xABCD);
    let gguf = GgufFile::open(&p_q35).unwrap();
    let cpu_model = CpuModel::from_gguf(&gguf).unwrap();
    let pool = ThreadPool::new(2);

    let samples = vec![
        TrainSample {
            tokens: vec![1, 4, 8, 12, 16, 20, 24, 28],
            loss_mask: vec![0, 1, 1, 1, 1, 1, 1, 1],
            doc_offs: Vec::new(),
        },
        TrainSample {
            tokens: vec![2, 5, 9, 13, 17, 21, 25, 29],
            loss_mask: vec![0, 1, 1, 1, 1, 1, 1, 1],
            doc_offs: Vec::new(),
        },
        TrainSample {
            tokens: vec![3, 7, 11, 15, 19, 23, 27, 31],
            loss_mask: vec![0, 1, 1, 1, 1, 1, 1, 1],
            doc_offs: Vec::new(),
        },
        TrainSample {
            tokens: vec![6, 10, 14, 18, 22, 26, 30, 2],
            loss_mask: vec![0, 1, 1, 1, 1, 1, 1, 1],
            doc_offs: Vec::new(),
        },
    ];
    let train_ds = TrainDataset::from_samples("train", samples.clone()).unwrap();
    let val_ds =
        TrainDataset::from_samples("val", vec![samples[0].clone(), samples[2].clone()]).unwrap();
    let replay_ds = TrainDataset::from_samples(
        "replay",
        vec![TrainSample {
            tokens: vec![5, 6, 7, 8, 9, 10, 11, 12],
            loss_mask: vec![0, 1, 1, 1, 1, 1, 1, 1],
            doc_offs: Vec::new(),
        }],
    )
    .unwrap();
    let mixed_ds = train_ds.mix_replay(&replay_ds, 0.20, 123).unwrap();
    assert_eq!(mixed_ds.samples.len(), 5);

    let mut cfg = QloraConfig {
        rank: 8,
        alpha: 16.0,
        targets: LoraTargets::parse_csv("q,k,v,o,gate,up,down").unwrap(),
        epochs: Some(3),
        shuffle: true,
        seq_len: 32,
        grad_accum: 2,
        warmup_steps: 1,
        eval_every: 2,
        seed: 20261128,
        ..Default::default()
    };
    cfg.optim.lr = 3e-3;

    let mut curve_1 = Vec::new();
    let (ad1, rep1) = run_cpu_qlora_training_ext(
        &cpu_model,
        &pool,
        &mixed_ds,
        Some(&val_ds),
        &cfg,
        None,
        |m| {
            curve_1.push(m.loss.to_bits());
            Ok(())
        },
        |_, _| {},
    )
    .unwrap();

    let mut curve_2 = Vec::new();
    let (_ad2, rep2) = run_cpu_qlora_training_ext(
        &cpu_model,
        &pool,
        &mixed_ds,
        Some(&val_ds),
        &cfg,
        None,
        |m| {
            curve_2.push(m.loss.to_bits());
            Ok(())
        },
        |_, _| {},
    )
    .unwrap();

    assert_eq!(
        curve_1, curve_2,
        "Same-seed shuffled multi-epoch loss curve MUST be bit-exact!"
    );
    assert_eq!(rep1.best_val_ppl, rep2.best_val_ppl);
    assert!(
        rep1.best_val_ppl.unwrap() < rep1.init_val_ppl.unwrap(),
        "Validation PPL did not improve: {:?} -> {:?}",
        rep1.init_val_ppl,
        rep1.best_val_ppl
    );

    // Verify `eval_dataset_ppl` matches `rep1.best_val_ppl`
    let mut lset = LoraSet::new();
    lset.push(ad1, 1.0);
    let eval_rep =
        eval_dataset_ppl("val", &cpu_model, &pool, &val_ds, Some(&lset), 32, None).unwrap();
    assert!((eval_rep.perplexity - rep1.best_val_ppl.unwrap()).abs() < 1e-6);

    // Verify `load_qa_jsonl` + `evaluate_closed_book_qa`
    let qa_file = tmp.path.join("qa.jsonl");
    std::fs::write(
        &qa_file,
        "{\"question\": \"What port does NebulaBus use?\", \"answer\": \"port 9471|9471\"}\n\
         {\"prompt\": \"Who designed ZephyrCache?\", \"completion\": \"Clara Vance\"}\n",
    )
    .unwrap();
    let qa_items = load_qa_jsonl(&qa_file).unwrap();
    assert_eq!(qa_items.len(), 2);
    let qa_rep = evaluate_closed_book_qa("qa_test", &qa_items, |q| {
        if q.contains("NebulaBus") {
            Ok("NebulaBus listens on TCP port 9471 by default.".to_string())
        } else {
            Ok("Unknown".to_string())
        }
    })
    .unwrap();
    assert_eq!(qa_rep.contain_correct, 1);
    assert!((qa_rep.contain_acc - 0.5).abs() < 1e-9);

    // Verify `run_data_prepare` when a real tokenizer GGUF is present in `../../models/`
    let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let cand_model = [
        "Qwen3.5-0.8B-Q4_0.gguf",
        "SmolLM2-360M-Instruct-Q4_0.gguf",
        "Llama-3.2-1B-Instruct-Q4_0.gguf",
    ]
    .iter()
    .map(|f| repo_models.join(f))
    .find(|p| p.exists());

    if let Some(mpath) = cand_model {
        let mgguf = GgufFile::open(&mpath).unwrap();
        let tok = Tokenizer::from_gguf(&mgguf).unwrap();
        let docs_dir = tmp.path.join("docs");
        std::fs::create_dir_all(&docs_dir).unwrap();
        for idx in 0..5 {
            let content = format!(
                "# Chapter {idx}: Helios Protocol Specification\n\n\
                 Helios node {idx} synchronizes state frames every {} milliseconds over QUIC.\n\n\
                 Each frame carries a 64-bit monotonic epoch counter and CRC32C trailer.",
                (idx + 1) * 25
            );
            std::fs::write(docs_dir.join(format!("doc_{idx}.md")), &content).unwrap();
        }
        // Add an exact/near-duplicate file to verify MinHash deduplication drops it!
        std::fs::write(
            docs_dir.join("doc_dup.txt"),
            "# Chapter 0: Helios Protocol Specification\n\n\
             Helios node 0 synchronizes state frames every 25 milliseconds over QUIC.\n\n\
             Each frame carries a 64-bit monotonic epoch counter and CRC32C trailer.",
        )
        .unwrap();

        let out_tr = tmp.path.join("prepared/domain.tmsft");
        let out_va = tmp.path.join("prepared/domain.val.tmsft");
        let prep_rep = run_data_prepare(
            &DataPrepareConfig {
                input_path: docs_dir,
                out_train: out_tr.clone(),
                out_val: Some(out_va.clone()),
                chunk_tokens: 64,
                val_split: 0.20,
                dedup_jaccard: 0.85,
                seed: 42,
            },
            &tok,
        )
        .unwrap();
        assert_eq!(prep_rep.total_docs, 6);
        assert!(
            prep_rep.dedup_dropped_chunks >= 1,
            "Expected MinHash dedup to drop duplicate doc, got {prep_rep:?}"
        );
        assert!(out_tr.exists() && out_va.exists());
    }
}
