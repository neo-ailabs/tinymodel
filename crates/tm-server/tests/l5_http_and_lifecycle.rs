//! L5 End-to-End HTTP Server, Concurrency (4 parallel requests + CoW Paged KV),
//! SSE Streaming, Stop Holdback, Bearer Auth, and Client Disconnect Cancellation Tests.

use std::fs::{self, File};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::Value;
use tm_core::{DType, KvType, quantize_row_to_bytes};
use tm_server::{EngineConfig, ServerEngine, serve_listener};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

fn tmp_file(name: &str) -> PathBuf {
    let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("tm_m5_srv_{name}_{}_{id}", std::process::id()))
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Builds a tiny valid Llama GGUF WITH a GPT-2 byte-level vocabulary + ChatML template
/// so `tm-server` can run full end-to-end HTTP tests in milliseconds without external models!
fn build_synthetic_server_gguf(path: &Path) {
    let n_embd = 128usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 32usize;
    let kv_dim = n_head_kv * head_dim;
    let n_ff = 256usize;
    let n_layers = 2usize;

    // Build complete 256-byte GPT-2 byte-level BPE alphabet + 4 special tokens = 260 vocab tokens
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
    let vocab = tokens.len();

    let mut kv_bytes = Vec::new();
    let mut kv_count = 0u64;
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
    fn put_str_arr(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, arr: &[String]) {
        write_gguf_str(kv, k);
        kv.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        kv.extend_from_slice(&8u32.to_le_bytes()); // STRING elem
        kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
        for s in arr {
            write_gguf_str(kv, s);
        }
        *cnt += 1;
    }
    fn put_i32_arr(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, arr: &[i32]) {
        write_gguf_str(kv, k);
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&5u32.to_le_bytes()); // I32 elem
        kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
        for &v in arr {
            kv.extend_from_slice(&v.to_le_bytes());
        }
        *cnt += 1;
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
        "synthetic-http-m5",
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
    put_str(&mut kv_bytes, &mut kv_count, "tokenizer.ggml.model", "gpt2");
    put_str_arr(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.ggml.tokens",
        &tokens,
    );
    let mut ttypes = vec![1i32; vocab];
    ttypes[256] = 3;
    ttypes[257] = 3;
    ttypes[258] = 3;
    ttypes[259] = 3;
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
    put_str(
        &mut kv_bytes,
        &mut kv_count,
        "tokenizer.chat_template",
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}",
    );

    let mut seed: u64 = 0xDEAD_BEEF_1357_2468;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (((seed & 0xFFFF) as f32) / 65535.0 - 0.5) * 0.2
    };

    struct TensorSpec {
        name: String,
        dims: Vec<u64>,
        ggml_id: u32,
        data: Vec<u8>,
    }
    let mut tensors = Vec::new();
    fn add_f32(tensors: &mut Vec<TensorSpec>, name: String, len: usize, val: f32) {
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
    }
    fn add_q8(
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
            ggml_id: 8,
            data,
        });
    }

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
    add_f32(&mut tensors, "output_norm.weight".into(), n_embd, 1.0);
    for l in 0..n_layers {
        add_f32(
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
        add_f32(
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
        header.extend_from_slice(&t.ggml_id.to_le_bytes());
        header.extend_from_slice(&rel_off.to_le_bytes());
        rel_off += t.data.len();
    }
    let data_start = header.len().next_multiple_of(align);
    header.resize(data_start, 0);

    let mut f = File::create(path).expect("create synth server gguf");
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

/// Minimal HTTP/1.1 client helper over `tokio::net::TcpStream` (zero extra crate dependencies).
async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    auth_bearer: Option<&str>,
    body: Option<&str>,
) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if let Some(tok) = auth_bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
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

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((sz_line, rest)) = s.split_once("\r\n") {
        let sz_hex = sz_line.split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(sz_hex, 16) else {
            break;
        };
        if sz == 0 {
            break;
        }
        if rest.len() < sz {
            out.push_str(rest);
            break;
        }
        out.push_str(&rest[..sz]);
        s = rest[sz..].strip_prefix("\r\n").unwrap_or(&rest[sz..]);
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn l5_http_concurrent_paged_kv_sse_auth_and_cancel() {
    let gguf_path = tmp_file("http_synth.gguf");
    build_synthetic_server_gguf(&gguf_path);

    let mut cfg = EngineConfig::new(&gguf_path);
    cfg.threads = 2;
    cfg.max_ctx = 256;
    cfg.max_slots = 4;
    cfg.page_size = 16;
    cfg.max_kv_pages = Some(64);
    cfg.kv_type = KvType::Q8_0;
    cfg.model_id = Some("synth-m5".into());

    let engine = ServerEngine::spawn(cfg).expect("spawn server engine");
    let handle = engine.handle();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_handle = handle.clone();
    let server_task = tokio::spawn(async move {
        let _ = serve_listener(listener, srv_handle, Some("secret-m5-key".into())).await;
    });

    // 1. `/health` works without auth
    let (st, body) = http_request(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(h["status"], "ok");
    assert_eq!(h["paged_kv"], true);
    assert_eq!(h["max_slots"], 4);

    // 2. `/v1/models` enforces Bearer auth
    let (st_unauth, _) = http_request(addr, "GET", "/v1/models", None, None).await;
    assert_eq!(st_unauth, 401);
    let (st_ok, body) = http_request(addr, "GET", "/v1/models", Some("secret-m5-key"), None).await;
    assert_eq!(st_ok, 200);
    let m: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(m["data"][0]["id"], "synth-m5");

    // 3. Fire 4 CONCURRENT `/v1/chat/completions` requests sharing a >32-byte system prompt!
    let shared_sys =
        "You are tinymodel M5 concurrent paged-KV test assistant with shared system prefix.";
    let mut futs = Vec::new();
    for i in 0..4usize {
        let payload = serde_json::json!({
            "model": "synth-m5",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": format!("Request number {i} hello!")}
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "seed": 42
        })
        .to_string();
        futs.push(tokio::spawn(async move {
            http_request(
                addr,
                "POST",
                "/v1/chat/completions",
                Some("secret-m5-key"),
                Some(&payload),
            )
            .await
        }));
    }
    let mut cached_hits = 0usize;
    for fut in futs {
        let (st, body) = fut.await.unwrap();
        assert_eq!(st, 200, "concurrent chat failed: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert!(v["usage"]["completion_tokens"].as_u64().unwrap() > 0);
        assert!(v["timings"]["predicted_n"].as_u64().unwrap() > 0);
        if v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
        {
            cached_hits += 1;
        }
    }
    // Follow-up request with same system prompt MUST hit the CoW cached pages!
    let follow_payload = serde_json::json!({
        "model": "synth-m5",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Follow up after warm cache!"}
        ],
        "max_tokens": 6,
        "temperature": 0.0
    })
    .to_string();
    let (st_f, body_f) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some("secret-m5-key"),
        Some(&follow_payload),
    )
    .await;
    assert_eq!(st_f, 200);
    let vf: Value = serde_json::from_str(&body_f).unwrap();
    let follow_cached = vf["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        cached_hits > 0 || follow_cached >= 16,
        "expected paged KV prefix cache reuse (concurrent={cached_hits}, follow={follow_cached})"
    );

    // 4. Streaming SSE `/v1/chat/completions` with `include_usage: true`
    let sse_payload = serde_json::json!({
        "model": "synth-m5",
        "messages": [{"role": "user", "content": "Stream test"}],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st_s, sse_body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some("secret-m5-key"),
        Some(&sse_payload),
    )
    .await;
    assert_eq!(st_s, 200);
    assert!(sse_body.contains("chat.completion.chunk"));
    assert!(sse_body.contains("data: [DONE]"));
    assert!(sse_body.contains("\"usage\""));

    // 5. Raw `/v1/completions`
    let comp_payload = serde_json::json!({
        "model": "synth-m5",
        "prompt": "Hello world",
        "max_tokens": 5,
        "temperature": 0.0
    })
    .to_string();
    let (st_c, comp_body) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some("secret-m5-key"),
        Some(&comp_payload),
    )
    .await;
    assert_eq!(st_c, 200);
    let vc: Value = serde_json::from_str(&comp_body).unwrap();
    assert_eq!(vc["object"], "text_completion");

    // 6. Mid-stream client disconnect cancellation: drop TCP stream immediately after receiving first bytes
    {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let cancel_payload = serde_json::json!({
            "model": "synth-m5",
            "messages": [{"role": "user", "content": "Generate many tokens then disconnect"}],
            "max_tokens": 200,
            "temperature": 0.0,
            "stream": true
        })
        .to_string();
        let raw_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer secret-m5-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            cancel_payload.len(),
            cancel_payload
        );
        s.write_all(raw_req.as_bytes()).await.unwrap();
        let mut buf = [0u8; 64];
        let _ = s.read(&mut buf).await;
        drop(s); // Client disconnects mid-stream!
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    let h_after = handle.health();
    assert_eq!(
        h_after.active_requests, 0,
        "cancelled slot must be reclaimed"
    );
    assert_eq!(
        h_after.paged_kv_free_pages + h_after.paged_kv_cached_pages,
        h_after.paged_kv_total_pages,
        "zero leaked KV pages after mid-stream cancellation"
    );

    server_task.abort();
    engine.shutdown();
    let _ = fs::remove_file(&gguf_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn l5_real_smollm2_and_qwen35_http_smoke_if_present() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    for rel in [
        "models/SmolLM2-360M-Instruct-Q4_0.gguf",
        "models/Qwen3.5-0.8B-Q4_0.gguf",
    ] {
        let path = root.join(rel);
        if !path.exists() {
            continue;
        }
        let mut cfg = EngineConfig::new(&path);
        cfg.threads = 4;
        cfg.max_ctx = 512;
        cfg.max_slots = 2;
        cfg.kv_type = KvType::F16;
        let engine = ServerEngine::spawn(cfg).expect("spawn real model");
        let handle = engine.handle();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_handle = handle.clone();
        let task = tokio::spawn(async move {
            let _ = serve_listener(listener, srv_handle, None).await;
        });

        let payload = serde_json::json!({
            "messages": [{"role": "user", "content": "Say hello in 3 words."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "enable_thinking": false
        })
        .to_string();
        let (st, body) =
            http_request(addr, "POST", "/v1/chat/completions", None, Some(&payload)).await;
        assert_eq!(st, 200, "real model {rel} failed: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
        assert!(!content.is_empty(), "empty response from {rel}: {body}");

        task.abort();
        engine.shutdown();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn l5_cuda_serve_startup_path_is_panic_free() {
    let dir = std::env::temp_dir().join(format!("tm_server_cuda_check_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("tiny_cuda_check.gguf");
    build_synthetic_server_gguf(&model_path);

    let mut cfg = EngineConfig::new(&model_path);
    cfg.use_cuda = true;
    cfg.max_ctx = 64;
    cfg.kv_type = KvType::Q8_0;
    match ServerEngine::spawn(cfg) {
        Ok(engine) => {
            let h = engine.handle().health();
            assert_eq!(h.backend, "cuda");
            assert!(h.device.is_some());
            engine.shutdown();
        }
        Err(tm_server::EngineError::ModelLoad(msg)) => {
            assert!(
                msg.contains("CUDA") || msg.contains("libcuda") || msg.contains("device"),
                "unexpected CUDA startup error: {msg}"
            );
        }
        Err(other) => panic!("unexpected error variant on CUDA startup: {other}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}
