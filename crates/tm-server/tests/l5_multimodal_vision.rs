//! L5 End-to-End Multimodal Vision HTTP Server Tests (`ADR-051`):
//! - Rejects `image_url` requests with HTTP `400` (`vision_not_enabled`) when started without `--mmproj`.
//! - Rejects mismatched `mmproj` (`d_proj != n_embd`) fail-fast at startup (`AGENTS.md` Rule #6).
//! - End-to-end `/health`, `/v1/models`, and `/v1/chat/completions` (non-streaming PNG + SSE streaming JPEG)
//!   with Qwen4-style `<|vision_start|><|image_pad|><|vision_end|>` Jinja2 template and synthetic `qwen3vl_merger`
//!   `mmproj.gguf`, verifying prompt token accounting (`text + visual_tokens`), remote URL rejection (`400`),
//!   and follow-up text-only turns on both CPU and (when available) CUDA!
//! - Live smoke test against real `/home/zhangpf/Qwen4-35B-A3B-UD-Q8_K_XL/mmproj-BF16.gguf` when present on disk.

use std::fs::{self, File};
use std::io::{Cursor, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use serde_json::{Value, json};
use tm_core::{DType, KvType, quantize_row_to_bytes};
use tm_server::{EngineConfig, ServerEngine, serve_listener};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

fn tmp_file(name: &str) -> PathBuf {
    let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("tm_m5_vis_{name}_{}_{id}", std::process::id()))
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_str(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str) {
    write_gguf_str(kv, k);
    kv.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(kv, v);
    *cnt += 1;
}

fn put_u32(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32) {
    write_gguf_str(kv, k);
    kv.extend_from_slice(&4u32.to_le_bytes());
    kv.extend_from_slice(&v.to_le_bytes());
    *cnt += 1;
}

fn put_f32(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: f32) {
    write_gguf_str(kv, k);
    kv.extend_from_slice(&6u32.to_le_bytes());
    kv.extend_from_slice(&v.to_le_bytes());
    *cnt += 1;
}

fn put_bool(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: bool) {
    write_gguf_str(kv, k);
    kv.extend_from_slice(&7u32.to_le_bytes());
    kv.push(u8::from(v));
    *cnt += 1;
}

fn put_str_arr(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, arr: &[String]) {
    write_gguf_str(kv, k);
    kv.extend_from_slice(&9u32.to_le_bytes());
    kv.extend_from_slice(&8u32.to_le_bytes());
    kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    for s in arr {
        write_gguf_str(kv, s);
    }
    *cnt += 1;
}

fn put_i32_arr(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, arr: &[i32]) {
    write_gguf_str(kv, k);
    kv.extend_from_slice(&9u32.to_le_bytes());
    kv.extend_from_slice(&5u32.to_le_bytes());
    kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    for &v in arr {
        kv.extend_from_slice(&v.to_le_bytes());
    }
    *cnt += 1;
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ggml_id: u32,
    data: Vec<u8>,
}

fn write_gguf_file(path: &Path, kv_count: u64, kv_bytes: &[u8], tensors: &[TensorSpec]) {
    let align = 32usize;
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&kv_count.to_le_bytes());
    header.extend_from_slice(kv_bytes);

    let mut rel_off = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        rel_off = rel_off.next_multiple_of(align);
        offsets.push(rel_off as u64);
        write_gguf_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_id.to_le_bytes());
        header.extend_from_slice(&rel_off.to_le_bytes());
        rel_off += t.data.len();
    }
    let data_start = header.len().next_multiple_of(align);
    header.resize(data_start, 0);

    let mut f = File::create(path).expect("create synthetic gguf");
    f.write_all(&header).unwrap();
    let mut cur = 0usize;
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        let pad = (off as usize) - cur;
        if pad > 0 {
            f.write_all(&vec![0u8; pad]).unwrap();
            cur += pad;
        }
        f.write_all(&t.data).unwrap();
        cur += t.data.len();
    }
    f.flush().unwrap();
}

/// Builds a tiny valid Llama GGUF (`n_embd = 128`) with a Qwen4-style multimodal chat template
/// emitting `<|vision_start|><|image_pad|><|vision_end|>`.
fn build_synthetic_vlm_llm_gguf(path: &Path) {
    let n_embd = 128usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 32usize;
    let kv_dim = n_head_kv * head_dim;
    let n_ff = 256usize;
    let n_layers = 2usize;

    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_str = vec![String::new(); 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        byte_to_str[b as usize] = char::from_u32(c).unwrap().to_string();
    }
    let mut tokens: Vec<String> = (0..256).map(|b| byte_to_str[b].clone()).collect();
    tokens.push("<|im_start|>".into()); // 256
    tokens.push("<|im_end|>".into()); // 257
    tokens.push("<|bos|>".into()); // 258
    tokens.push("<|eos|>".into()); // 259
    tokens.push("<|vision_start|>".into()); // 260
    tokens.push("<|image_pad|>".into()); // 261
    tokens.push("<|vision_end|>".into()); // 262
    let vocab = tokens.len();

    let mut kv_bytes = Vec::new();
    let mut kv_count = 0u64;
    put_str(
        &mut kv_bytes,
        &mut kv_count,
        "general.architecture",
        "llama",
    );
    put_str(&mut kv_bytes, &mut kv_count, "general.name", "synth-vlm");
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
    put_str(&mut kv_bytes, &mut kv_count, "tokenizer.ggml.model", "gpt2");
    put_str_arr(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.ggml.tokens",
        &tokens,
    );
    let mut ttypes = vec![1i32; vocab];
    for t in &mut ttypes[256..vocab] {
        *t = 3;
    }
    put_i32_arr(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.ggml.token_type",
        &ttypes,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.ggml.bos_token_id",
        258,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.ggml.eos_token_id",
        259,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.ggml.eot_token_id",
        257,
    );
    let qwen_vlm_tmpl = "{%- for m in messages %}<|im_start|>{{ m.role }}\n\
        {%- if m.content is string %}{{ m.content }}\
        {%- else %}{%- for item in m.content %}\
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>\
            {%- elif 'text' in item %}{{ item.text }}{%- endif %}\
        {%- endfor %}{%- endif %}<|im_end|>\n{%- endfor %}\
        {%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}";
    put_str(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.chat_template",
        qwen_vlm_tmpl,
    );

    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.2
    };

    let mut tensors = Vec::new();
    let add_f32_1d = |tensors: &mut Vec<TensorSpec>, name: String, len: usize, val: f32| {
        let mut data = Vec::with_capacity(len * 4);
        for _ in 0..len {
            data.extend_from_slice(&val.to_le_bytes());
        }
        tensors.push(TensorSpec {
            name,
            dims: vec![len as u64],
            ggml_id: 0,
            data,
        });
    };
    let add_q8 = |tensors: &mut Vec<TensorSpec>,
                  name: String,
                  cols: usize,
                  rows: usize,
                  rng: &mut dyn FnMut() -> f32| {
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
            ggml_id: 8,
            data,
        });
    };

    add_q8(
        &mut tensors,
        "token_embd.weight".into(),
        n_embd,
        vocab,
        &mut next_f32,
    );
    add_q8(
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
        add_q8(
            &mut tensors,
            format!("blk.{l}.attn_q.weight"),
            n_embd,
            n_embd,
            &mut next_f32,
        );
        add_q8(
            &mut tensors,
            format!("blk.{l}.attn_k.weight"),
            n_embd,
            kv_dim,
            &mut next_f32,
        );
        add_q8(
            &mut tensors,
            format!("blk.{l}.attn_v.weight"),
            n_embd,
            kv_dim,
            &mut next_f32,
        );
        add_q8(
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
        add_q8(
            &mut tensors,
            format!("blk.{l}.ffn_gate.weight"),
            n_embd,
            n_ff,
            &mut next_f32,
        );
        add_q8(
            &mut tensors,
            format!("blk.{l}.ffn_up.weight"),
            n_embd,
            n_ff,
            &mut next_f32,
        );
        add_q8(
            &mut tensors,
            format!("blk.{l}.ffn_down.weight"),
            n_ff,
            n_embd,
            &mut next_f32,
        );
    }
    write_gguf_file(path, kv_count, &kv_bytes, &tensors);
}

/// Builds a tiny valid `qwen3vl_merger` `mmproj` GGUF (`16x16` image, `patch=4`, `merge=2` -> `2x2 = 4`
/// projected visual tokens of dimension `d_proj`).
fn build_synthetic_qwen3vl_mmproj_gguf(path: &Path, d_proj: usize) {
    let image_size = 16usize;
    let patch_size = 4usize;
    let merge_size = 2usize;
    let d_vit = 32usize;
    let d_ff = 64usize;
    let n_layers = 1usize;
    let n_heads = 4usize;
    let merged_dim = d_vit * merge_size * merge_size; // 128

    let mut kv_bytes = Vec::new();
    let mut kv_count = 0u64;
    put_str(&mut kv_bytes, &mut kv_count, "general.architecture", "clip");
    put_str(
        &mut kv_bytes,
        &mut kv_count,
        "clip.projector_type",
        "qwen3vl_merger",
    );
    put_bool(&mut kv_bytes, &mut kv_count, "clip.use_gelu", true);
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.image_size",
        image_size as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.patch_size",
        patch_size as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.embedding_length",
        d_vit as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.feed_forward_length",
        d_ff as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.projection_dim",
        d_proj as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.block_count",
        n_layers as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.attention.head_count",
        n_heads as u32,
    );
    put_u32(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.spatial_merge_size",
        merge_size as u32,
    );
    put_bool(
        &mut kv_bytes,
        &mut kv_count,
        "clip.vision.dynamic_resolution",
        false,
    );

    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.15
    };

    let mut tensors = Vec::new();
    let add_f32_tensor = |tensors: &mut Vec<TensorSpec>,
                          name: String,
                          dims: Vec<u64>,
                          rng: &mut dyn FnMut() -> f32| {
        let count: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            data.extend_from_slice(&rng().to_le_bytes());
        }
        tensors.push(TensorSpec {
            name,
            dims,
            ggml_id: 0,
            data,
        });
    };
    let add_f32_const = |tensors: &mut Vec<TensorSpec>, name: String, len: usize, val: f32| {
        let mut data = Vec::with_capacity(len * 4);
        for _ in 0..len {
            data.extend_from_slice(&val.to_le_bytes());
        }
        tensors.push(TensorSpec {
            name,
            dims: vec![len as u64],
            ggml_id: 0,
            data,
        });
    };

    // 3D temporal conv weights (two identical spatial conv frames, matching Qwen3-VL / Qwen4 mmproj)
    add_f32_tensor(
        &mut tensors,
        "v.patch_embd.weight".into(),
        vec![patch_size as u64, patch_size as u64, 3, d_vit as u64],
        &mut next_f32,
    );
    add_f32_tensor(
        &mut tensors,
        "v.patch_embd.weight.1".into(),
        vec![patch_size as u64, patch_size as u64, 3, d_vit as u64],
        &mut next_f32,
    );
    add_f32_const(&mut tensors, "v.patch_embd.bias".into(), d_vit, 0.0);
    let n_pos = (image_size / patch_size) * (image_size / patch_size); // 16
    add_f32_tensor(
        &mut tensors,
        "v.position_embd.weight".into(),
        vec![d_vit as u64, n_pos as u64],
        &mut next_f32,
    );

    for l in 0..n_layers {
        add_f32_const(&mut tensors, format!("v.blk.{l}.ln1.weight"), d_vit, 1.0);
        add_f32_const(&mut tensors, format!("v.blk.{l}.ln1.bias"), d_vit, 0.0);
        add_f32_tensor(
            &mut tensors,
            format!("v.blk.{l}.attn_qkv.weight"),
            vec![d_vit as u64, (3 * d_vit) as u64],
            &mut next_f32,
        );
        add_f32_const(
            &mut tensors,
            format!("v.blk.{l}.attn_qkv.bias"),
            3 * d_vit,
            0.0,
        );
        add_f32_tensor(
            &mut tensors,
            format!("v.blk.{l}.attn_out.weight"),
            vec![d_vit as u64, d_vit as u64],
            &mut next_f32,
        );
        add_f32_const(&mut tensors, format!("v.blk.{l}.attn_out.bias"), d_vit, 0.0);
        add_f32_const(&mut tensors, format!("v.blk.{l}.ln2.weight"), d_vit, 1.0);
        add_f32_const(&mut tensors, format!("v.blk.{l}.ln2.bias"), d_vit, 0.0);
        add_f32_tensor(
            &mut tensors,
            format!("v.blk.{l}.ffn_up.weight"),
            vec![d_vit as u64, d_ff as u64],
            &mut next_f32,
        );
        add_f32_const(&mut tensors, format!("v.blk.{l}.ffn_up.bias"), d_ff, 0.0);
        add_f32_tensor(
            &mut tensors,
            format!("v.blk.{l}.ffn_down.weight"),
            vec![d_ff as u64, d_vit as u64],
            &mut next_f32,
        );
        add_f32_const(&mut tensors, format!("v.blk.{l}.ffn_down.bias"), d_vit, 0.0);
    }

    add_f32_const(&mut tensors, "v.post_ln.weight".into(), d_vit, 1.0);
    add_f32_const(&mut tensors, "v.post_ln.bias".into(), d_vit, 0.0);
    add_f32_tensor(
        &mut tensors,
        "mm.0.weight".into(),
        vec![merged_dim as u64, merged_dim as u64],
        &mut next_f32,
    );
    add_f32_const(&mut tensors, "mm.0.bias".into(), merged_dim, 0.0);
    add_f32_tensor(
        &mut tensors,
        "mm.2.weight".into(),
        vec![merged_dim as u64, d_proj as u64],
        &mut next_f32,
    );
    add_f32_const(&mut tensors, "mm.2.bias".into(), d_proj, 0.0);

    write_gguf_file(path, kv_count, &kv_bytes, &tensors);
}

fn make_data_uri(fmt: image::ImageFormat, mime: &str, w: u32, h: u32, seed: u8) -> String {
    let mut img = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.put_pixel(
                x,
                y,
                image::Rgb([
                    seed.wrapping_add((x * 13) as u8),
                    seed.wrapping_add((y * 29) as u8),
                    120,
                ]),
            );
        }
    }
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, fmt)
        .expect("encode image");
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    format!("data:{mime};base64,{b64}")
}

fn decode_chunked(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((sz_line, tail)) = rest.split_once("\r\n") {
        let sz_hex = sz_line.split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(sz_hex, 16) else {
            break;
        };
        if sz == 0 {
            break;
        }
        if tail.len() < sz {
            out.push_str(tail);
            break;
        }
        out.push_str(&tail[..sz]);
        rest = tail.get(sz + 2..).unwrap_or("");
    }
    out
}

async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.unwrap();
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, raw_body) = text.split_once("\r\n\r\n").expect("http response split");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let is_chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let decoded_body = if is_chunked {
        decode_chunked(raw_body)
    } else {
        raw_body.to_string()
    };
    (status, decoded_body)
}

#[tokio::test]
async fn http_rejects_image_url_with_400_when_started_without_mmproj() {
    let model_path = tmp_file("no_mmproj_llm.gguf");
    build_synthetic_vlm_llm_gguf(&model_path);

    let mut cfg = EngineConfig::new(&model_path);
    cfg.threads = 2;
    cfg.max_ctx = 256;
    let engine = ServerEngine::spawn(cfg).expect("spawn server without mmproj");
    assert!(!engine.handle().info().vision);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = engine.handle();
    let srv = tokio::spawn(async move {
        let _ = serve_listener(listener, handle, None).await;
    });

    let (st_h, body_h) = http_request(addr, "GET", "/health", None).await;
    assert_eq!(st_h, 200);
    let health: Value = serde_json::from_str(&body_h).unwrap();
    assert_eq!(health["vision"], Value::Bool(false));

    let png_uri = make_data_uri(image::ImageFormat::Png, "image/png", 16, 16, 11);
    let payload = json!({
        "model": "synth-vlm",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_uri}},
                {"type": "text", "text": "what is this?"}
            ]
        }],
        "max_tokens": 8
    })
    .to_string();
    let (st, body) = http_request(addr, "POST", "/v1/chat/completions", Some(&payload)).await;
    assert_eq!(st, 400, "expected 400 without --mmproj, got {st}: {body}");
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["code"], "vision_not_enabled");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("--mmproj")
    );

    srv.abort();
    engine.shutdown();
    let _ = fs::remove_file(&model_path);
}

#[test]
fn startup_rejects_mismatched_mmproj_projection_dim() {
    let model_path = tmp_file("mismatch_llm.gguf");
    let mmproj_path = tmp_file("mismatch_mmproj.gguf");
    build_synthetic_vlm_llm_gguf(&model_path); // n_embd = 128
    build_synthetic_qwen3vl_mmproj_gguf(&mmproj_path, 64); // mismatched d_proj = 64

    let mut cfg = EngineConfig::new(&model_path);
    cfg.threads = 2;
    cfg.max_ctx = 256;
    cfg.mmproj_path = Some(mmproj_path.clone());
    let err = match ServerEngine::spawn(cfg) {
        Ok(_) => panic!("mismatched d_proj must fail fast at startup"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("projection_dim") && err.contains("64") && err.contains("128"),
        "unexpected error: {err}"
    );

    let _ = fs::remove_file(&model_path);
    let _ = fs::remove_file(&mmproj_path);
}

async fn run_multimodal_http_suite(use_cuda: bool) {
    let tag = if use_cuda { "cuda" } else { "cpu" };
    let model_path = tmp_file(&format!("vlm_{tag}_llm.gguf"));
    let mmproj_path = tmp_file(&format!("vlm_{tag}_mmproj.gguf"));
    build_synthetic_vlm_llm_gguf(&model_path);
    build_synthetic_qwen3vl_mmproj_gguf(&mmproj_path, 128);

    let mut cfg = EngineConfig::new(&model_path);
    cfg.threads = 2;
    cfg.max_ctx = 256;
    cfg.kv_type = KvType::Q8_0;
    cfg.use_cuda = use_cuda;
    cfg.mmproj_path = Some(mmproj_path.clone());

    let engine = match ServerEngine::spawn(cfg) {
        Ok(e) => e,
        Err(e) if use_cuda => {
            eprintln!("skipping CUDA multimodal HTTP test (no CUDA device / init err: {e})");
            let _ = fs::remove_file(&model_path);
            let _ = fs::remove_file(&mmproj_path);
            return;
        }
        Err(e) => panic!("CPU multimodal ServerEngine::spawn failed: {e}"),
    };
    assert!(engine.handle().info().vision);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = engine.handle();
    let srv = tokio::spawn(async move {
        let _ = serve_listener(listener, handle, None).await;
    });

    // 1. /health and /v1/models advertise vision = true
    let (st_h, body_h) = http_request(addr, "GET", "/health", None).await;
    assert_eq!(st_h, 200);
    let health: Value = serde_json::from_str(&body_h).unwrap();
    assert_eq!(health["vision"], Value::Bool(true));

    let (st_m, body_m) = http_request(addr, "GET", "/v1/models", None).await;
    assert_eq!(st_m, 200);
    let models: Value = serde_json::from_str(&body_m).unwrap();
    assert_eq!(models["data"][0]["vision"], Value::Bool(true));

    // 2. Baseline text-only request to measure exact text prompt token count
    let text_req = json!({
        "model": "synth-vlm",
        "messages": [{"role": "user", "content": "describe"}],
        "max_tokens": 6,
        "temperature": 0.0
    })
    .to_string();
    let (st_t, body_t) = http_request(addr, "POST", "/v1/chat/completions", Some(&text_req)).await;
    assert_eq!(st_t, 200, "{tag} text baseline failed: {body_t}");
    let text_resp: Value = serde_json::from_str(&body_t).unwrap();
    let text_prompt_tokens = text_resp["usage"]["prompt_tokens"].as_u64().unwrap();

    // 3. Non-streaming Base64 PNG multimodal chat completion
    let png_uri = make_data_uri(image::ImageFormat::Png, "image/png", 16, 16, 42);
    let mm_png_req = json!({
        "model": "synth-vlm",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_uri}},
                {"type": "text", "text": "describe"}
            ]
        }],
        "max_tokens": 6,
        "temperature": 0.0
    })
    .to_string();
    let (st_p, body_p) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&mm_png_req)).await;
    assert_eq!(st_p, 200, "{tag} PNG multimodal failed: {body_p}");
    let png_resp: Value = serde_json::from_str(&body_p).unwrap();
    let mm_prompt_tokens = png_resp["usage"]["prompt_tokens"].as_u64().unwrap();
    // Qwen4 template wraps the image with `<|vision_start|>` (+1) and `<|vision_end|>` (+1),
    // and replaces `<|image_pad|>` with 4 visual embeddings -> exact delta = +6 tokens!
    assert_eq!(
        mm_prompt_tokens,
        text_prompt_tokens + 6,
        "{tag}: expected text({text_prompt_tokens}) + <|vision_start|> + 4 visual + <|vision_end|>"
    );
    assert_eq!(png_resp["usage"]["completion_tokens"].as_u64().unwrap(), 6);

    // 4. Streaming SSE Base64 JPEG multimodal chat completion
    let jpg_uri = make_data_uri(image::ImageFormat::Jpeg, "image/jpeg", 20, 20, 99);
    let mm_jpg_req = json!({
        "model": "synth-vlm",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": jpg_uri}},
                {"type": "text", "text": "describe"}
            ]
        }],
        "max_tokens": 5,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st_j, body_j) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&mm_jpg_req)).await;
    assert_eq!(st_j, 200, "{tag} JPEG streaming failed: {body_j}");
    assert!(body_j.contains("data: [DONE]"), "{tag} missing SSE [DONE]");
    assert!(
        body_j.contains("chat.completion.chunk"),
        "{tag} missing chunk object"
    );

    // 5. Remote http(s) URL is cleanly rejected with HTTP 400
    let bad_url_req = json!({
        "model": "synth-vlm",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "text", "text": "hi"}
            ]
        }],
        "max_tokens": 4
    })
    .to_string();
    let (st_bad, body_bad) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&bad_url_req)).await;
    assert_eq!(st_bad, 400, "{tag} expected 400 for remote URL: {body_bad}");

    // 6. Follow-up text-only turn after multimodal turns stays 100% deterministic & identical!
    let (st_t2, body_t2) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&text_req)).await;
    assert_eq!(st_t2, 200, "{tag} follow-up text turn failed: {body_t2}");
    let text_resp2: Value = serde_json::from_str(&body_t2).unwrap();
    assert_eq!(
        text_resp["choices"][0]["message"]["content"],
        text_resp2["choices"][0]["message"]["content"],
        "{tag}: follow-up text turn diverged after multimodal turns (cache/state leak)"
    );

    srv.abort();
    engine.shutdown();
    let _ = fs::remove_file(&model_path);
    let _ = fs::remove_file(&mmproj_path);
}

#[tokio::test]
async fn http_multimodal_png_and_jpeg_base64_chat_completions_e2e_cpu() {
    run_multimodal_http_suite(false).await;
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn http_multimodal_png_and_jpeg_base64_chat_completions_e2e_cuda() {
    run_multimodal_http_suite(true).await;
}

#[test]
fn live_qwen4_mmproj_bf16_encodes_base64_png_to_2048d_embeddings() {
    let mmproj_path = Path::new("/home/zhangpf/Qwen4-35B-A3B-UD-Q8_K_XL/mmproj-BF16.gguf");
    if !mmproj_path.exists() {
        eprintln!("skipping live Qwen4 mmproj test (file not present)");
        return;
    }
    let gguf = tm_gguf::GgufFile::open(mmproj_path).expect("open real Qwen4 mmproj-BF16.gguf");
    let vision = tm_runtime::VisionModel::from_gguf(&gguf).expect("load VisionModel");
    assert_eq!(vision.cfg.d_proj, 2048);

    // Decode a small PNG via tm_server::decode_image_source and encode with real Qwen4 mmproj!
    let png_uri = make_data_uri(image::ImageFormat::Png, "image/png", 64, 64, 77);
    let rgb = tm_server::decode_image_source(&png_uri).expect("decode png base64");
    let pre = rgb.preprocess(&vision.cfg);
    let pool = tm_cpu::ThreadPool::new(0);
    let kt = tm_cpu::active_kernels();
    let emb = vision
        .encode(&pre, &pool, kt)
        .expect("encode with real Qwen4 mmproj-BF16.gguf");
    assert_eq!(emb.d_llm, 2048);
    assert!(emb.n_tokens > 0, "expected >= 1 projected visual tokens");
    assert!(
        emb.embeddings.iter().all(|v| v.is_finite()),
        "real Qwen4 mmproj produced non-finite embeddings"
    );
    eprintln!(
        "[live Qwen4 mmproj-BF16] encoded 64x64 PNG -> pre {}x{} -> {} tokens ({}x{}, d={})",
        pre.width, pre.height, emb.n_tokens, emb.grid_h, emb.grid_w, emb.d_llm
    );
}
