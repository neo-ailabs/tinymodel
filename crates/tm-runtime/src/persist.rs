//! Deterministic binary persistence for `Session` state (`F-15`).
//!
//! File format (`TMSESS01`):
//! - 8B magic `b"TMSESS01"`
//! - `u32` arch length + UTF-8 arch string
//! - `u32` vocab_size, `u32` n_layers, `u32` pos, `u32` max_ctx, `u8` kv_type (`0=F16, 1=Q8_0`)
//! - `u32` history token count + `[u32; n_tokens]`
//! - `logits` (`vocab_size` f32s) + `last_hidden` (`n_embd` f32s)
//! - Layer payloads (`0 = LlamaKv`, `1 = LayerState::Kv`, `2 = SharedKv`, `3 = DeltaNet`, `4 = Ssm`, `5 = ShortConv`)
//! - Optional `u32` extra `idx_k_caches` count (for `Qwen4Exp`) + `u16` arrays.
//!
//! Strictly validates the entire file header AND payload sizes BEFORE mutating `Session` (`AGENTS.md` Rule #6).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use thiserror::Error;
use tm_core::{BlockQ8_0, KvType, QK8_0};
use tm_models::LayerState;

use crate::{CpuState, Session};

const MAGIC: &[u8; 8] = b"TMSESS01";

#[derive(Debug, Error)]
pub enum SessionPersistError {
    #[error("session I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid session file magic (expected TMSESS01)")]
    InvalidMagic,
    #[error("corrupted session file: {0}")]
    Corrupted(String),
    #[error("session model mismatch: {0}")]
    Mismatch(String),
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), SessionPersistError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, SessionPersistError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<(), SessionPersistError> {
    write_u32(w, data.len() as u32)?;
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(
    r: &mut R,
    expected: Option<usize>,
) -> Result<Vec<f32>, SessionPersistError> {
    let n = read_u32(r)? as usize;
    if let Some(exp) = expected
        && n != exp
    {
        return Err(SessionPersistError::Mismatch(format!(
            "f32 payload len {n} != expected {exp}"
        )));
    }
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*ch));
    }
    Ok(out)
}

fn write_u16_slice<W: Write>(w: &mut W, data: &[u16]) -> Result<(), SessionPersistError> {
    write_u32(w, data.len() as u32)?;
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_u16_vec<R: Read>(r: &mut R) -> Result<Vec<u16>, SessionPersistError> {
    let n = read_u32(r)? as usize;
    let mut raw = vec![0u8; n * 2];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(*ch));
    }
    Ok(out)
}

fn write_q8_slice<W: Write>(w: &mut W, data: &[BlockQ8_0]) -> Result<(), SessionPersistError> {
    write_u32(w, data.len() as u32)?;
    for blk in data {
        w.write_all(&blk.d.to_le_bytes())?;
        let mut u = [0u8; 32];
        for (dst, &src) in u.iter_mut().zip(blk.qs.iter()) {
            *dst = src as u8;
        }
        w.write_all(&u)?;
    }
    Ok(())
}

fn read_q8_vec<R: Read>(r: &mut R) -> Result<Vec<BlockQ8_0>, SessionPersistError> {
    let n = read_u32(r)? as usize;
    let mut raw = vec![0u8; n * 34];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.as_chunks::<34>().0 {
        let d = u16::from_le_bytes([ch[0], ch[1]]);
        let mut qs = [0i8; 32];
        for (dst, &src) in qs.iter_mut().zip(ch[2..].iter()) {
            *dst = src as i8;
        }
        out.push(BlockQ8_0 { d, qs });
    }
    Ok(out)
}

fn state_kv_type(state: &CpuState) -> KvType {
    match state {
        CpuState::Llama(s) => s.kv_type,
        other => {
            if let Some(layers) = other.layers_slice() {
                for l in layers {
                    if let LayerState::Kv { kv_type, .. } = l {
                        return *kv_type;
                    }
                }
            }
            KvType::F16
        }
    }
}

enum DecodedLayer {
    KvF16 {
        kv_dim: usize,
        k: Vec<u16>,
        v: Vec<u16>,
    },
    KvQ8 {
        kv_dim: usize,
        k: Vec<BlockQ8_0>,
        v: Vec<BlockQ8_0>,
    },
    SharedKv,
    DeltaNet {
        state: Vec<f32>,
        conv_hist: Vec<f32>,
    },
    Ssm {
        state: Vec<f32>,
        conv_hist: Vec<f32>,
    },
    ShortConv {
        conv_hist: Vec<f32>,
    },
}

/// Saves `session` state (up to `session.pos()`) and `history_tokens` to `path`.
pub fn save_session_file(
    session: &Session<'_>,
    path: &Path,
    history_tokens: &[u32],
) -> Result<(), SessionPersistError> {
    save_raw_state(
        session.model,
        &session.state,
        session.pos(),
        path,
        history_tokens,
    )
}

/// Saves raw `(model, state, pos)` and `history_tokens` to `path` (`F-15`).
pub fn save_raw_state(
    model: &crate::CpuModel<'_>,
    state: &CpuState,
    pos: usize,
    path: &Path,
    history_tokens: &[u32],
) -> Result<(), SessionPersistError> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(MAGIC)?;

    let arch_bytes = model.arch().as_bytes();
    write_u32(&mut w, arch_bytes.len() as u32)?;
    w.write_all(arch_bytes)?;
    write_u32(&mut w, model.vocab_size() as u32)?;
    write_u32(&mut w, model.n_layers() as u32)?;
    write_u32(&mut w, pos as u32)?;
    write_u32(&mut w, state.max_ctx() as u32)?;
    let kv_tag: u8 = match state_kv_type(state) {
        KvType::F16 => 0,
        KvType::Q8_0 => 1,
    };
    w.write_all(&[kv_tag])?;

    write_u32(&mut w, history_tokens.len() as u32)?;
    for &tid in history_tokens {
        write_u32(&mut w, tid)?;
    }

    write_f32_slice(&mut w, state.logits())?;
    write_f32_slice(&mut w, state.last_hidden())?;

    match state {
        CpuState::Llama(s) => {
            let n_l = match s.kv_type {
                KvType::F16 => s.k_cache.len(),
                KvType::Q8_0 => s.k_q8.len(),
            };
            write_u32(&mut w, n_l as u32)?;
            for il in 0..n_l {
                match s.kv_type {
                    KvType::F16 => {
                        w.write_all(&[0u8])?;
                        write_u32(&mut w, s.kv_dim as u32)?;
                        let elems = pos * s.kv_dim;
                        write_u16_slice(&mut w, &s.k_cache[il][..elems])?;
                        write_u16_slice(&mut w, &s.v_cache[il][..elems])?;
                    }
                    KvType::Q8_0 => {
                        w.write_all(&[1u8])?;
                        write_u32(&mut w, s.kv_dim as u32)?;
                        let blks = pos * (s.kv_dim / QK8_0);
                        write_q8_slice(&mut w, &s.k_q8[il][..blks])?;
                        write_q8_slice(&mut w, &s.v_q8[il][..blks])?;
                    }
                }
            }
            write_u32(&mut w, 0)?; // 0 extra idx_k caches
        }
        other => {
            let layers = other.layers_slice().unwrap_or(&[]);
            write_u32(&mut w, layers.len() as u32)?;
            for ls in layers {
                match ls {
                    LayerState::Kv {
                        kv_type,
                        k_cache,
                        v_cache,
                        k_q8,
                        v_q8,
                        kv_dim,
                        ..
                    } => match kv_type {
                        KvType::F16 => {
                            w.write_all(&[0u8])?;
                            write_u32(&mut w, *kv_dim as u32)?;
                            let elems = pos * *kv_dim;
                            write_u16_slice(&mut w, &k_cache[..elems])?;
                            write_u16_slice(&mut w, &v_cache[..elems])?;
                        }
                        KvType::Q8_0 => {
                            w.write_all(&[1u8])?;
                            write_u32(&mut w, *kv_dim as u32)?;
                            let blks = pos * (*kv_dim / QK8_0);
                            write_q8_slice(&mut w, &k_q8[..blks])?;
                            write_q8_slice(&mut w, &v_q8[..blks])?;
                        }
                    },
                    LayerState::SharedKv { .. } => {
                        w.write_all(&[2u8])?;
                    }
                    LayerState::DeltaNet { state, conv_hist } => {
                        w.write_all(&[3u8])?;
                        write_f32_slice(&mut w, state)?;
                        write_f32_slice(&mut w, conv_hist)?;
                    }
                    LayerState::Ssm { state, conv_hist } => {
                        w.write_all(&[4u8])?;
                        write_f32_slice(&mut w, state)?;
                        write_f32_slice(&mut w, conv_hist)?;
                    }
                    LayerState::ShortConv { conv_hist } => {
                        w.write_all(&[5u8])?;
                        write_f32_slice(&mut w, conv_hist)?;
                    }
                }
            }
            if let CpuState::Qwen4Exp(s) = other {
                write_u32(&mut w, s.idx_k_caches.len() as u32)?;
                for cache in &s.idx_k_caches {
                    let row_stride = cache.len() / s.max_ctx.max(1);
                    let elems = (pos * row_stride).min(cache.len());
                    write_u16_slice(&mut w, &cache[..elems])?;
                }
            } else {
                write_u32(&mut w, 0)?;
            }
        }
    }

    w.flush()?;
    Ok(())
}

/// Validates and restores a saved `TMSESS01` state file into `session`, returning the saved
/// `history_tokens`. Never mutates `session` if validation fails (`AGENTS.md` Rule #6).
pub fn load_session_file(
    session: &mut Session<'_>,
    path: &Path,
) -> Result<Vec<u32>, SessionPersistError> {
    let (history_tokens, pos) = load_raw_state(session.model, &mut session.state, path)?;
    session.set_pos(pos);
    Ok(history_tokens)
}

/// Validates and restores a saved `TMSESS01` state file into `state`, returning `(history_tokens, pos)`.
/// Never mutates `state` if validation fails (`AGENTS.md` Rule #6).
pub fn load_raw_state(
    model: &crate::CpuModel<'_>,
    state: &mut CpuState,
    path: &Path,
) -> Result<(Vec<u32>, usize), SessionPersistError> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(SessionPersistError::InvalidMagic);
    }

    let arch_len = read_u32(&mut r)? as usize;
    if arch_len > 256 {
        return Err(SessionPersistError::Corrupted("arch name too long".into()));
    }
    let mut arch_buf = vec![0u8; arch_len];
    r.read_exact(&mut arch_buf)?;
    let arch = String::from_utf8(arch_buf)
        .map_err(|_| SessionPersistError::Corrupted("invalid UTF-8 arch".into()))?;
    if arch != model.arch() {
        return Err(SessionPersistError::Mismatch(format!(
            "saved arch '{arch}' != loaded arch '{}'",
            model.arch()
        )));
    }

    let vocab = read_u32(&mut r)? as usize;
    let n_layers = read_u32(&mut r)? as usize;
    let pos = read_u32(&mut r)? as usize;
    let _saved_max_ctx = read_u32(&mut r)? as usize;
    let mut kv_tag = [0u8; 1];
    r.read_exact(&mut kv_tag)?;
    let saved_kv_type = match kv_tag[0] {
        0 => KvType::F16,
        1 => KvType::Q8_0,
        other => {
            return Err(SessionPersistError::Corrupted(format!(
                "unknown kv_type tag {other}"
            )));
        }
    };

    if vocab != model.vocab_size() {
        return Err(SessionPersistError::Mismatch(format!(
            "saved vocab {vocab} != model vocab {}",
            model.vocab_size()
        )));
    }
    if n_layers != model.n_layers() {
        return Err(SessionPersistError::Mismatch(format!(
            "saved n_layers {n_layers} != model n_layers {}",
            model.n_layers()
        )));
    }
    if pos > state.max_ctx() {
        return Err(SessionPersistError::Mismatch(format!(
            "saved pos {pos} exceeds session max_ctx {}",
            state.max_ctx()
        )));
    }
    if saved_kv_type != state_kv_type(state) {
        return Err(SessionPersistError::Mismatch(format!(
            "saved kv_type {saved_kv_type:?} != session kv_type {:?}",
            state_kv_type(state)
        )));
    }

    let tok_len = read_u32(&mut r)? as usize;
    let mut history_tokens = Vec::with_capacity(tok_len);
    for _ in 0..tok_len {
        history_tokens.push(read_u32(&mut r)?);
    }

    let logits = read_f32_vec(&mut r, Some(state.logits().len()))?;
    let last_hidden = read_f32_vec(&mut r, Some(state.last_hidden().len()))?;

    let saved_layer_cnt = read_u32(&mut r)? as usize;
    let mut decoded_layers = Vec::with_capacity(saved_layer_cnt);
    for _ in 0..saved_layer_cnt {
        let mut tag = [0u8; 1];
        r.read_exact(&mut tag)?;
        match tag[0] {
            0 => {
                let kv_dim = read_u32(&mut r)? as usize;
                let k = read_u16_vec(&mut r)?;
                let v = read_u16_vec(&mut r)?;
                if k.len() != pos * kv_dim || v.len() != pos * kv_dim {
                    return Err(SessionPersistError::Corrupted(
                        "F16 KV payload length mismatch".into(),
                    ));
                }
                decoded_layers.push(DecodedLayer::KvF16 { kv_dim, k, v });
            }
            1 => {
                let kv_dim = read_u32(&mut r)? as usize;
                let k = read_q8_vec(&mut r)?;
                let v = read_q8_vec(&mut r)?;
                let exp = pos * (kv_dim / QK8_0);
                if k.len() != exp || v.len() != exp {
                    return Err(SessionPersistError::Corrupted(
                        "Q8_0 KV payload length mismatch".into(),
                    ));
                }
                decoded_layers.push(DecodedLayer::KvQ8 { kv_dim, k, v });
            }
            2 => decoded_layers.push(DecodedLayer::SharedKv),
            3 => {
                let state = read_f32_vec(&mut r, None)?;
                let conv_hist = read_f32_vec(&mut r, None)?;
                decoded_layers.push(DecodedLayer::DeltaNet { state, conv_hist });
            }
            4 => {
                let state = read_f32_vec(&mut r, None)?;
                let conv_hist = read_f32_vec(&mut r, None)?;
                decoded_layers.push(DecodedLayer::Ssm { state, conv_hist });
            }
            5 => {
                let conv_hist = read_f32_vec(&mut r, None)?;
                decoded_layers.push(DecodedLayer::ShortConv { conv_hist });
            }
            other => {
                return Err(SessionPersistError::Corrupted(format!(
                    "unknown layer tag {other}"
                )));
            }
        }
    }

    let extra_cnt = read_u32(&mut r)? as usize;
    let mut extra_idx_k = Vec::with_capacity(extra_cnt);
    for _ in 0..extra_cnt {
        extra_idx_k.push(read_u16_vec(&mut r)?);
    }

    // Validate layer layout against target state BEFORE mutating anything!
    match &*state {
        CpuState::Llama(s) => {
            let expected_l = match s.kv_type {
                KvType::F16 => s.k_cache.len(),
                KvType::Q8_0 => s.k_q8.len(),
            };
            if decoded_layers.len() != expected_l {
                return Err(SessionPersistError::Mismatch(format!(
                    "layer count {} != {expected_l}",
                    decoded_layers.len()
                )));
            }
            for dl in &decoded_layers {
                match (s.kv_type, dl) {
                    (KvType::F16, DecodedLayer::KvF16 { kv_dim, .. }) if *kv_dim == s.kv_dim => {}
                    (KvType::Q8_0, DecodedLayer::KvQ8 { kv_dim, .. }) if *kv_dim == s.kv_dim => {}
                    _ => {
                        return Err(SessionPersistError::Mismatch(
                            "Llama layer KV type/dim mismatch".into(),
                        ));
                    }
                }
            }
        }
        other => {
            let layers = other.layers_slice().unwrap_or(&[]);
            if decoded_layers.len() != layers.len() {
                return Err(SessionPersistError::Mismatch(format!(
                    "layer count {} != {}",
                    decoded_layers.len(),
                    layers.len()
                )));
            }
            for (dst, src) in layers.iter().zip(decoded_layers.iter()) {
                match (dst, src) {
                    (
                        LayerState::Kv {
                            kv_type: KvType::F16,
                            kv_dim: d,
                            ..
                        },
                        DecodedLayer::KvF16 { kv_dim: s_d, .. },
                    ) if *d == *s_d => {}
                    (
                        LayerState::Kv {
                            kv_type: KvType::Q8_0,
                            kv_dim: d,
                            ..
                        },
                        DecodedLayer::KvQ8 { kv_dim: s_d, .. },
                    ) if *d == *s_d => {}
                    (LayerState::SharedKv { .. }, DecodedLayer::SharedKv) => {}
                    (
                        LayerState::DeltaNet {
                            state: ds,
                            conv_hist: dc,
                        },
                        DecodedLayer::DeltaNet {
                            state: ss,
                            conv_hist: sc,
                        },
                    ) if ds.len() == ss.len() && dc.len() == sc.len() => {}
                    (
                        LayerState::Ssm {
                            state: ds,
                            conv_hist: dc,
                        },
                        DecodedLayer::Ssm {
                            state: ss,
                            conv_hist: sc,
                        },
                    ) if ds.len() == ss.len() && dc.len() == sc.len() => {}
                    (
                        LayerState::ShortConv { conv_hist: dc },
                        DecodedLayer::ShortConv { conv_hist: sc },
                    ) if dc.len() == sc.len() => {}
                    _ => {
                        return Err(SessionPersistError::Mismatch(
                            "heterogeneous layer state shape mismatch".into(),
                        ));
                    }
                }
            }
            if let CpuState::Qwen4Exp(s) = other
                && extra_idx_k.len() != s.idx_k_caches.len()
            {
                return Err(SessionPersistError::Mismatch(
                    "Qwen4Exp idx_k_caches count mismatch".into(),
                ));
            }
        }
    }

    // All validations succeeded — apply atomically to `state`.
    state.reset();
    match state {
        CpuState::Llama(s) => {
            for (il, dl) in decoded_layers.into_iter().enumerate() {
                match dl {
                    DecodedLayer::KvF16 { k, v, .. } => {
                        s.k_cache[il][..k.len()].copy_from_slice(&k);
                        s.v_cache[il][..v.len()].copy_from_slice(&v);
                    }
                    DecodedLayer::KvQ8 { k, v, .. } => {
                        s.k_q8[il][..k.len()].copy_from_slice(&k);
                        s.v_q8[il][..v.len()].copy_from_slice(&v);
                    }
                    _ => {}
                }
            }
            s.logits_mut().copy_from_slice(&logits);
            s.last_hidden_mut().copy_from_slice(&last_hidden);
        }
        other => {
            if let Some(layers) = other.layers_mut() {
                for (dst, dl) in layers.iter_mut().zip(decoded_layers) {
                    match (dst, dl) {
                        (
                            LayerState::Kv {
                                k_cache, v_cache, ..
                            },
                            DecodedLayer::KvF16 { k, v, .. },
                        ) => {
                            k_cache[..k.len()].copy_from_slice(&k);
                            v_cache[..v.len()].copy_from_slice(&v);
                        }
                        (LayerState::Kv { k_q8, v_q8, .. }, DecodedLayer::KvQ8 { k, v, .. }) => {
                            k_q8[..k.len()].copy_from_slice(&k);
                            v_q8[..v.len()].copy_from_slice(&v);
                        }
                        (
                            LayerState::DeltaNet { state, conv_hist },
                            DecodedLayer::DeltaNet {
                                state: ss,
                                conv_hist: sc,
                            },
                        ) => {
                            state.copy_from_slice(&ss);
                            conv_hist.copy_from_slice(&sc);
                        }
                        (
                            LayerState::Ssm { state, conv_hist },
                            DecodedLayer::Ssm {
                                state: ss,
                                conv_hist: sc,
                            },
                        ) => {
                            state.copy_from_slice(&ss);
                            conv_hist.copy_from_slice(&sc);
                        }
                        (
                            LayerState::ShortConv { conv_hist },
                            DecodedLayer::ShortConv { conv_hist: sc },
                        ) => {
                            conv_hist.copy_from_slice(&sc);
                        }
                        _ => {}
                    }
                }
            }
            match other {
                CpuState::Qwen35(s) => {
                    s.logits_mut().copy_from_slice(&logits);
                    s.last_hidden.copy_from_slice(&last_hidden);
                }
                CpuState::Qwen4Exp(s) => {
                    s.logits_mut().copy_from_slice(&logits);
                    s.last_hidden.copy_from_slice(&last_hidden);
                    for (dst, src) in s.idx_k_caches.iter_mut().zip(extra_idx_k) {
                        dst[..src.len()].copy_from_slice(&src);
                    }
                }
                CpuState::Gemma4(s) => {
                    s.logits_mut().copy_from_slice(&logits);
                    s.last_hidden.copy_from_slice(&last_hidden);
                }
                CpuState::Lfm2(s) => {
                    s.logits_mut().copy_from_slice(&logits);
                    s.last_hidden.copy_from_slice(&last_hidden);
                }
                CpuState::Mamba2(s) => {
                    s.logits_mut().copy_from_slice(&logits);
                    s.last_hidden.copy_from_slice(&last_hidden);
                }
                CpuState::Inkling2(s) => {
                    s.logits_mut().copy_from_slice(&logits);
                    s.last_hidden.copy_from_slice(&last_hidden);
                }
                CpuState::Llama(_) => unreachable!(),
            }
        }
    }
    Ok((history_tokens, pos))
}
