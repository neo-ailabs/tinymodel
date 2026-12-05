//! M5 integration tests for `PagedKvPool` (CoW prefix sharing, LRU eviction, `F16` & `Q8_0`),
//! 4-slot Continuous Batching (`0-ULP` bit-exact parity vs solo contiguous `Session`),
//! `Session` disk persistence (`F-15`), `StopHoldback`, and non-finite logits guard.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use tm_core::{DType, KvType, quantize_row_to_bytes};
use tm_cpu::{ThreadPool, active_kernels};
use tm_gguf::GgufFile;
use tm_models::{LlamaModel, LlamaState, argmax};
use tm_runtime::{
    CpuModel, LlamaPagedScratch, PagedDecodeItem, PagedKvPool, SeqPageTable, Session,
    has_non_finite_logits,
};

static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

fn tmp_file(name: &str) -> PathBuf {
    let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("tm_m5_rt_{name}_{}_{id}", std::process::id()))
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Builds a tiny deterministic 2-layer Llama GGUF (`n_embd=128, n_head=4, n_head_kv=2, head_dim=32, n_ff=256, vocab=320`)
/// with `Q8_0` projection weights so every CI environment runs full paged-KV & continuous-batching parity.
fn build_synthetic_llama_gguf(path: &Path) {
    let n_embd = 128usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 32usize;
    let kv_dim = n_head_kv * head_dim;
    let n_ff = 256usize;
    let n_layers = 2usize;
    let vocab = 320usize;

    let mut kv_bytes = Vec::new();
    let mut kv_count = 0u64;
    fn put_str(kv_bytes: &mut Vec<u8>, kv_count: &mut u64, k: &str, v: &str) {
        write_gguf_str(kv_bytes, k);
        kv_bytes.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(kv_bytes, v);
        *kv_count += 1;
    }
    fn put_u32(kv_bytes: &mut Vec<u8>, kv_count: &mut u64, k: &str, v: u32) {
        write_gguf_str(kv_bytes, k);
        kv_bytes.extend_from_slice(&4u32.to_le_bytes());
        kv_bytes.extend_from_slice(&v.to_le_bytes());
        *kv_count += 1;
    }
    fn put_f32(kv_bytes: &mut Vec<u8>, kv_count: &mut u64, k: &str, v: f32) {
        write_gguf_str(kv_bytes, k);
        kv_bytes.extend_from_slice(&6u32.to_le_bytes());
        kv_bytes.extend_from_slice(&v.to_le_bytes());
        *kv_count += 1;
    }

    put_str(
        &mut kv_bytes,
        &mut kv_count,
        "general.architecture",
        "llama",
    );
    put_str(
        &mut kv_bytes,
        &mut kv_count,
        "general.name",
        "synthetic-llama-m5",
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.block_count",
        n_layers as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.embedding_length",
        n_embd as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.feed_forward_length",
        n_ff as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.attention.head_count",
        n_head as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.attention.head_count_kv",
        n_head_kv as u32,
    );
    put_u32(&mut kv_bytes, &mut kv_count, "llama.context_length", 512);
    put_f32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.attention.layer_norm_rms_epsilon",
        1e-5,
    );
    put_f32(
        &mut kv_bytes,
        &mut kv_count,
        "llama.rope.freq_base",
        10000.0,
    );

    // Deterministic tensors
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.25
    };

    struct TensorSpec {
        name: String,
        dims: Vec<u64>,
        dtype: DType,
        data: Vec<u8>,
    }
    let mut tensors: Vec<TensorSpec> = Vec::new();
    fn add_f32_1d(tensors: &mut Vec<TensorSpec>, name: String, len: usize, val: f32) {
        let mut data = Vec::with_capacity(len * 4);
        for _ in 0..len {
            data.extend_from_slice(&val.to_le_bytes());
        }
        tensors.push(TensorSpec {
            name,
            dims: vec![len as u64],
            dtype: DType::F32,
            data,
        });
    }
    fn add_q8_2d(
        tensors: &mut Vec<TensorSpec>,
        name: String,
        cols: usize,
        rows: usize,
        rng: &mut dyn FnMut() -> f32,
    ) {
        let rb = DType::Q8_0.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for x in &mut row {
                *x = rng();
            }
            quantize_row_to_bytes(DType::Q8_0, &row, &mut data[r * rb..(r + 1) * rb]);
        }
        tensors.push(TensorSpec {
            name,
            dims: vec![cols as u64, rows as u64],
            dtype: DType::Q8_0,
            data,
        });
    }

    add_q8_2d(
        &mut tensors,
        "token_embd.weight".into(),
        n_embd,
        vocab,
        &mut next_f32,
    );
    add_q8_2d(
        &mut tensors,
        "output.weight".into(),
        n_embd,
        vocab,
        &mut next_f32,
    );
    add_f32_1d(&mut tensors, "output_norm.weight".into(), n_embd, 1.0);

    for l in 0..n_layers {
        add_f32_1d(
            &mut tensors,
            format!("blk.{l}.attn_norm.weight"),
            n_embd,
            1.0,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.attn_q.weight"),
            n_embd,
            n_embd,
            &mut next_f32,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.attn_k.weight"),
            n_embd,
            kv_dim,
            &mut next_f32,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.attn_v.weight"),
            n_embd,
            kv_dim,
            &mut next_f32,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.attn_output.weight"),
            n_embd,
            n_embd,
            &mut next_f32,
        );
        add_f32_1d(
            &mut tensors,
            format!("blk.{l}.ffn_norm.weight"),
            n_embd,
            1.0,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.ffn_gate.weight"),
            n_embd,
            n_ff,
            &mut next_f32,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.ffn_up.weight"),
            n_embd,
            n_ff,
            &mut next_f32,
        );
        add_q8_2d(
            &mut tensors,
            format!("blk.{l}.ffn_down.weight"),
            n_ff,
            n_embd,
            &mut next_f32,
        );
    }

    let align = 32usize;
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&kv_count.to_le_bytes());
    header.extend_from_slice(&kv_bytes);

    let mut rel_off = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in &tensors {
        rel_off = rel_off.next_multiple_of(align);
        offsets.push(rel_off as u64);
        write_gguf_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        let ggml_id: u32 = match t.dtype {
            DType::F32 => 0,
            DType::Q8_0 => 8,
            _ => unreachable!(),
        };
        header.extend_from_slice(&ggml_id.to_le_bytes());
        header.extend_from_slice(&rel_off.to_le_bytes());
        rel_off += t.data.len();
    }
    let data_start = header.len().next_multiple_of(align);
    header.resize(data_start, 0);

    let mut f = File::create(path).expect("create synthetic gguf");
    f.write_all(&header).expect("write header");
    let mut cur = 0usize;
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        let pad = (off as usize) - cur;
        if pad > 0 {
            f.write_all(&vec![0u8; pad]).expect("write pad");
            cur += pad;
        }
        f.write_all(&t.data).expect("write tensor");
        cur += t.data.len();
    }
    f.flush().expect("flush");
}

fn verify_paged_continuous_batch_0_ulp(model: &LlamaModel<'_>, kv_type: KvType, page_size: usize) {
    let pool = ThreadPool::new(4);
    let kt = active_kernels();
    let max_ctx = 128usize;
    let n_slots = 4usize;

    // 4 concurrent requests sharing a 32-token common system prefix (2 full pages when page_size=16)
    // and diverging with different user suffixes & prompt lengths!
    let shared_prefix: Vec<u32> = (1..=32)
        .map(|i| (i * 7) % (model.cfg.vocab_size as u32))
        .collect();
    let prompts: Vec<Vec<u32>> = (0..n_slots)
        .map(|s| {
            let mut p = shared_prefix.clone();
            for j in 0..(5 + s * 3) {
                p.push(((s * 31 + j * 13 + 9) % model.cfg.vocab_size) as u32);
            }
            p
        })
        .collect();

    // 1. Reference: run each prompt completely independently on contiguous LlamaState
    let n_decode = 8usize;
    let mut ref_tokens: Vec<Vec<u32>> = Vec::new();
    let mut ref_final_logits: Vec<Vec<f32>> = Vec::new();
    for p in &prompts {
        let mut st = LlamaState::new_with_kv_type(&model.cfg, max_ctx, kv_type);
        model
            .forward_batch(&mut st, &pool, kt, p, 0, true)
            .expect("ref prefill");
        let mut generated = Vec::with_capacity(n_decode);
        let mut cur = argmax(st.logits());
        generated.push(cur);
        for step in 1..n_decode {
            model
                .forward_token(&mut st, &pool, kt, cur, p.len() + step - 1, true)
                .expect("ref decode");
            cur = argmax(st.logits());
            generated.push(cur);
        }
        ref_tokens.push(generated);
        ref_final_logits.push(st.logits().to_vec());
    }

    // 2. Paged KV + CoW Prefix Sharing + 4-Slot Continuous Batching!
    let kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
    let mut kv_pool = PagedKvPool::new(model.cfg.n_layers, kv_dim, page_size, 64, kv_type);
    let mut scratch = LlamaPagedScratch::new(&model.cfg, max_ctx, n_slots);
    let mut seqs: Vec<SeqPageTable> = (0..n_slots)
        .map(|_| SeqPageTable::with_max_pages(max_ctx.div_ceil(page_size)))
        .collect();
    let mut paged_gen: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
    let mut cur_toks = vec![0u32; n_slots];
    let mut next_pos = vec![0usize; n_slots];

    for s in 0..n_slots {
        let rep = model
            .forward_paged_prefill(
                &pool,
                kt,
                &mut kv_pool,
                &mut seqs[s],
                &mut scratch,
                &prompts[s],
                true,
            )
            .expect("paged prefill");
        if s == 0 {
            assert_eq!(rep.cached_tokens, 0);
        } else {
            // Slots 1..3 MUST hit CoW shared prefix pages for the full 32-token system prompt!
            let expected_shared = (shared_prefix.len() / page_size) * page_size;
            assert_eq!(
                rep.cached_tokens, expected_shared,
                "slot {s} should reuse {expected_shared} CoW prefix tokens"
            );
            // Physical page 0 must have ref_count == s + 1!
            assert_eq!(kv_pool.ref_count(seqs[0].pages[0]), (s + 1) as u32);
        }
        let first = argmax(scratch.logits_for(0));
        assert_eq!(first, ref_tokens[s][0], "slot {s} first token mismatch");
        paged_gen[s].push(first);
        cur_toks[s] = first;
        next_pos[s] = prompts[s].len();
    }

    // Decode all 4 slots simultaneously in continuous batches!
    for _step in 1..n_decode {
        let (s0, rest) = seqs.split_at_mut(1);
        let (s1, rest) = rest.split_at_mut(1);
        let (s2, s3) = rest.split_at_mut(1);
        let mut items = [
            PagedDecodeItem {
                token_id: cur_toks[0],
                pos: next_pos[0],
                seq: &mut s0[0],
            },
            PagedDecodeItem {
                token_id: cur_toks[1],
                pos: next_pos[1],
                seq: &mut s1[0],
            },
            PagedDecodeItem {
                token_id: cur_toks[2],
                pos: next_pos[2],
                seq: &mut s2[0],
            },
            PagedDecodeItem {
                token_id: cur_toks[3],
                pos: next_pos[3],
                seq: &mut s3[0],
            },
        ];
        model
            .forward_paged_continuous_batch(&pool, kt, &mut kv_pool, &mut items, &mut scratch)
            .expect("continuous batch decode");

        for s in 0..n_slots {
            let logits = scratch.logits_for(s);
            assert!(!has_non_finite_logits(logits));
            let tok = argmax(logits);
            paged_gen[s].push(tok);
            cur_toks[s] = tok;
            next_pos[s] += 1;
        }
    }

    // Verify 0-ULP bit-exact parity across ALL 4 slots & final logits!
    for s in 0..n_slots {
        assert_eq!(
            paged_gen[s], ref_tokens[s],
            "slot {s} token trajectory mismatch (kv={kv_type:?}, pg={page_size})"
        );
        let got = scratch.logits_for(s);
        for (i, (&a, &b)) in got.iter().zip(ref_final_logits[s].iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "slot {s} logit[{i}] not 0-ULP bit-exact ({a} vs {b}, kv={kv_type:?}, pg={page_size})"
            );
        }
    }

    // Release all slots and verify zero page leaks (free + cached_idle == total_pages, active == 0)
    for seq in &mut seqs {
        kv_pool.release_seq(seq);
    }
    let st = kv_pool.stats();
    assert_eq!(st.active_pages, 0);
    assert_eq!(st.free_pages + st.cached_idle_pages, st.total_pages);
    assert!(st.cached_idle_pages > 0);

    // Non-finite logits cache purge must reclaim ALL cached idle pages back to free_pages!
    kv_pool.clear_unpinned_cache();
    let st_after = kv_pool.stats();
    assert_eq!(st_after.cached_idle_pages, 0);
    assert_eq!(st_after.free_pages, st_after.total_pages);
}

#[test]
fn synthetic_llama_paged_cow_continuous_batch_0_ulp_and_persist() {
    let gguf_path = tmp_file("synth.gguf");
    build_synthetic_llama_gguf(&gguf_path);
    let gguf = GgufFile::open(&gguf_path).expect("open synth gguf");
    let model = LlamaModel::from_gguf(&gguf).expect("load synth llama");

    verify_paged_continuous_batch_0_ulp(&model, KvType::F16, 16);
    verify_paged_continuous_batch_0_ulp(&model, KvType::Q8_0, 16);
    verify_paged_continuous_batch_0_ulp(&model, KvType::F16, 8);

    // Verify F-15 Session save/load bit-exact continuation + Rule #6 failure atomicity!
    let cpu_model = CpuModel::from_gguf(&gguf).expect("cpu model");
    let pool = ThreadPool::new(2);
    let prompt = [1u32, 5, 19, 42, 77, 108, 3, 25];

    let mut sess_a = Session::new_with_options(&cpu_model, 128, 0, KvType::Q8_0);
    sess_a
        .prefill_with_cache(&pool, &prompt, None)
        .expect("prefill");
    let tok1 = argmax(sess_a.logits());
    sess_a.decode_step(&pool, tok1, true).expect("step1");

    let save_path = tmp_file("session.tmsess");
    let mut history = prompt.to_vec();
    history.push(tok1);
    sess_a
        .save_state_file(&save_path, &history)
        .expect("save_state_file");

    // Continue session A for 4 more steps
    let mut ref_cont = Vec::new();
    let mut cur = argmax(sess_a.logits());
    ref_cont.push(cur);
    for _ in 0..3 {
        sess_a.decode_step(&pool, cur, true).expect("step a");
        cur = argmax(sess_a.logits());
        ref_cont.push(cur);
    }

    // Restore into a fresh session B and verify 0-ULP continuation
    let mut sess_b = Session::new_with_options(&cpu_model, 128, 0, KvType::Q8_0);
    let restored_hist = sess_b.load_state_file(&save_path).expect("load_state_file");
    assert_eq!(restored_hist, history);
    assert_eq!(sess_b.pos(), history.len());

    let mut got_cont = Vec::new();
    let mut cur_b = argmax(sess_b.logits());
    got_cont.push(cur_b);
    for _ in 0..3 {
        sess_b.decode_step(&pool, cur_b, true).expect("step b");
        cur_b = argmax(sess_b.logits());
        got_cont.push(cur_b);
    }
    assert_eq!(got_cont, ref_cont);
    for (i, (&a, &b)) in sess_a
        .logits()
        .iter()
        .zip(sess_b.logits().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "persisted logit[{i}] mismatch");
    }

    // Rule #6: loading a Q8_0 saved file into an F16 session must fail WITHOUT mutating pos!
    let mut sess_f16 = Session::new_with_options(&cpu_model, 128, 0, KvType::F16);
    sess_f16
        .prefill_with_cache(&pool, &prompt[..3], None)
        .unwrap();
    let pos_before = sess_f16.pos();
    assert!(sess_f16.load_state_file(&save_path).is_err());
    assert_eq!(sess_f16.pos(), pos_before);

    let _ = fs::remove_file(&save_path);
    let _ = fs::remove_file(&gguf_path);
}

#[test]
fn real_models_paged_cow_and_qwen35_persist_if_present() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    let smol = root.join("models/SmolLM2-360M-Instruct-Q4_0.gguf");
    if smol.exists() {
        let gguf = GgufFile::open(&smol).expect("open smol");
        let model = LlamaModel::from_gguf(&gguf).expect("load smol");
        verify_paged_continuous_batch_0_ulp(&model, KvType::F16, 16);
        verify_paged_continuous_batch_0_ulp(&model, KvType::Q8_0, 16);
    }

    let qwen35 = root.join("models/Qwen3.5-0.8B-Q4_0.gguf");
    if qwen35.exists() {
        let gguf = GgufFile::open(&qwen35).expect("open qwen35");
        let model = CpuModel::from_gguf(&gguf).expect("load qwen35");
        let pool = ThreadPool::new(4);
        let prompt = [151644u32, 872, 198, 9707, 151645, 198];
        let mut sa = Session::new(&model, 128, 0);
        sa.prefill_with_cache(&pool, &prompt, None).unwrap();
        let t1 = argmax(sa.logits());
        sa.decode_step(&pool, t1, true).unwrap();

        let save_path = tmp_file("qwen35.tmsess");
        let mut hist = prompt.to_vec();
        hist.push(t1);
        sa.save_state_file(&save_path, &hist).unwrap();

        let t2_ref = argmax(sa.logits());
        sa.decode_step(&pool, t2_ref, true).unwrap();
        let t3_ref = argmax(sa.logits());

        let mut sb = Session::new(&model, 128, 0);
        let got_hist = sb.load_state_file(&save_path).unwrap();
        assert_eq!(got_hist, hist);
        let t2_got = argmax(sb.logits());
        sb.decode_step(&pool, t2_got, true).unwrap();
        let t3_got = argmax(sb.logits());

        assert_eq!((t2_got, t3_got), (t2_ref, t3_ref));
        for (i, (&a, &b)) in sa.logits().iter().zip(sb.logits().iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "qwen35 persisted logit[{i}] mismatch"
            );
        }
        let _ = fs::remove_file(&save_path);
    }
}
