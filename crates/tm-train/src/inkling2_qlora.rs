//! Milestone `M-C` (`ADR-029` `D3`): `Inkling-2` / `Inkling-2-Mini` (`inkling2` & `inkling2_loop`)
//! 26B Looped Sparse Mixture-of-Experts QLoRA Trainer (`100% #![forbid(unsafe_code)]`).
//!
//! Supports three composable MoE adapter modes (`--moe-adapter attn,parallel[,hot]`):
//! 1. **Attention LoRA (`attn`)**: Standard LoRA on `blk.{ip}.attn_{q,k,v,output,qkv_gate}.weight`
//!    across all `24` physical layers (gradients accumulate across all `3` loop passes of the
//!    `12` core layers `core_start..core_end`).
//! 2. **Parallel Domain Expert (`parallel`, `--parallel-rank r_p`)**: Per physical MoE layer
//!    `blk.{ip}.ffn_parallel.weight.{lora_a,lora_b}` (`y_moe += scale * B * silu(A * x_ffn_norm)`),
//!    stored natively in `LoraAdapter` GGUF v3 with zero-initialized `B` (**0-ULP** at step 0).
//! 3. **Optional Hot-Expert LoRA (`hot`, `--hot-experts K_hot`)**: Profiles router selections on
//!    the domain dataset and attaches LoRA pairs (`blk.{ip}.ffn_{gate_up,down}_exps.{e}.weight`)
//!    to the top-`K_hot` most frequently selected experts per physical layer.
//!
//! Guarantees:
//! - **0-ULP Zero-Adapter Forward Gate** against `Inkling2Model::forward_token`.
//! - **Deterministic Router Replay**: Records `(top_ids, top_weights)` across all `48` logical
//!   layer visits during forward so backward recomputation reuses identical routing (`0` drift).
//! - **Full DAG Analytical Backward**: Exact gradients through `3×` loop pass resets (`prelude`,
//!   `bank_out`, `bank_blocks`), `mix_depth`, `control_inplace`, static & dynamic causal `ShortConv`
//!   (isolated at packed `doc_offs`), `clip_heads`, relative-bias + zero-sink GQA attention,
//!   `SiTU` GLU + frozen `NVFP4/Q5_K/Q8_0` experts, router sigmoid-topk normalization, and
//!   `final_logit_softcapping`.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use tm_core::{DType, f16_to_f32};
use tm_cpu::{
    KernelTable, MAX_CPU_BATCH, MatvecScratch, ThreadPool, active_kernels, matmul_f32,
    matmul_q_transposed_f32, matvec_f32, rms_norm, rms_norm_bwd_f32, rms_norm_unit_inplace,
    softcap_inplace_parallel,
};
use tm_lora::{BoundLora, LoraAdapter, LoraScratch, LoraSet, LoraWeightPair};
use tm_models::{
    ExpertLayerStore, Inkling2LoopWeights, Inkling2Model, LOOP_CTRL_COUNT, LOOP_CTRL_FFN,
    OwnedOrBorrowedMat, RawMatView, apply_situ_glu, clip_heads_inplace, control_inplace,
    decode_embedding_row, mix_depth_into,
};

use crate::TrainError;
use crate::accel::{
    LinearAccel, embed_lora_backward, linear_bwd_with_accel, linear_fwd_with_accel,
};
use crate::dataset::{TrainDataset, doc_start_for};
use crate::optim::{LoraGradStore, SplitMix64};
use crate::qlora::CE_CHUNK_TOKENS;

/// Composable MoE adapter configuration (`ADR-029` `D3` & `D4`).
#[derive(Debug, Clone)]
pub struct MoeAdapterConfig {
    /// Attach LoRA to attention projections (`q, k, v, o, qkv_gate`).
    pub attn_lora: bool,
    /// Attach an always-on Parallel Domain Expert (`scale * B * silu(A * x)`) alongside MoE FFN.
    pub parallel_expert: bool,
    /// Bottleneck hidden dimension `r_p` of the Parallel Domain Expert (default `128`).
    pub parallel_rank: usize,
    /// Scaling `alpha_p` for Parallel Domain Expert (`0.0` defaults to `2 * parallel_rank`).
    pub parallel_alpha: f32,
    /// Number of router-profiled hot experts per layer to attach LoRA (`0` = disabled).
    pub hot_experts: usize,
    /// Bottleneck rank `r_hot` for Hot-Expert LoRA (default `8`).
    pub hot_rank: usize,
}

impl Default for MoeAdapterConfig {
    fn default() -> Self {
        Self {
            attn_lora: true,
            parallel_expert: true,
            parallel_rank: 128,
            parallel_alpha: 0.0,
            hot_experts: 0,
            hot_rank: 8,
        }
    }
}

impl MoeAdapterConfig {
    /// Parses `--moe-adapter attn,parallel[,hot]` CSV string.
    pub fn parse_csv(spec: &str) -> Result<Self, TrainError> {
        let mut cfg = Self {
            attn_lora: false,
            parallel_expert: false,
            ..Self::default()
        };
        for raw in spec.split(',') {
            let t = raw.trim().to_ascii_lowercase();
            if t.is_empty() {
                continue;
            }
            match t.as_str() {
                "attn" | "attention" => cfg.attn_lora = true,
                "parallel" | "par" | "domain_expert" => cfg.parallel_expert = true,
                "hot" | "hot_experts" => {
                    if cfg.hot_experts == 0 {
                        cfg.hot_experts = 16;
                    }
                }
                "all" => {
                    cfg.attn_lora = true;
                    cfg.parallel_expert = true;
                    if cfg.hot_experts == 0 {
                        cfg.hot_experts = 16;
                    }
                }
                other => {
                    return Err(TrainError::InvalidConfig(format!(
                        "unknown --moe-adapter component '{other}' (expected attn,parallel,hot)"
                    )));
                }
            }
        }
        if !cfg.attn_lora && !cfg.parallel_expert && cfg.hot_experts == 0 {
            return Err(TrainError::InvalidConfig(
                "--moe-adapter must enable at least one of: attn, parallel, hot".to_string(),
            ));
        }
        Ok(cfg)
    }
}

/// Returns the canonical GGUF base-tensor name for physical layer `ip`'s Parallel Domain Expert.
#[inline]
pub fn parallel_expert_tensor_name(ip: usize) -> String {
    format!("blk.{ip}.ffn_parallel.weight")
}

/// Returns canonical GGUF base-tensor names `(gate_up_name, down_name)` for Hot-Expert `e_id` on layer `ip`.
#[inline]
pub fn hot_expert_tensor_names(ip: usize, e_id: usize) -> (String, String) {
    (
        format!("blk.{ip}.ffn_gate_up_exps.{e_id}.weight"),
        format!("blk.{ip}.ffn_down_exps.{e_id}.weight"),
    )
}

/// Evaluates Parallel Domain Expert `y += scale * B * silu(A * x)` for `n_tok` rows (`[n_tok, d]`).
pub fn apply_parallel_expert_fwd(
    pair: &LoraWeightPair,
    alpha: f32,
    user_scale: f32,
    pool: &ThreadPool,
    kt: &KernelTable,
    x: &[f32],
    y: &mut [f32],
    n_tok: usize,
) {
    let r = pair.rank;
    let d = pair.d_in;
    debug_assert_eq!(pair.d_out, d);
    debug_assert_eq!(x.len(), n_tok * d);
    debug_assert_eq!(y.len(), n_tok * d);
    let scale = pair.effective_scale(alpha, user_scale);
    if scale == 0.0 || n_tok == 0 || r == 0 {
        return;
    }

    // Transpose `B [d, r]` -> `b_t [r, d]` when small or compute per-token row-parallel
    let mut b_t = vec![0.0f32; r * d];
    for o in 0..d {
        let row = &pair.b[o * r..(o + 1) * r];
        for (ri, &v) in row.iter().enumerate() {
            b_t[ri * d + o] = v;
        }
    }

    pool.parallel_chunks_mut(y, d, |t, yt| {
        let xt = &x[t * d..(t + 1) * d];
        for ri in 0..r {
            let ar = &pair.a[ri * d..(ri + 1) * d];
            let mut h = 0.0f32;
            for (&ai, &xi) in ar.iter().zip(xt.iter()) {
                h = ai.mul_add(xi, h);
            }
            let z = h / (1.0 + (-h).exp());
            let wz = z * scale;
            if wz != 0.0 {
                (kt.axpy_f32)(yt, wz, &b_t[ri * d..(ri + 1) * d]);
            }
        }
    });
}

/// Analytical backward for Parallel Domain Expert `y += scale * B * silu(A * x)`:
/// Accumulates `(dA, dB)` into `grads` and adds `dX` into `dx` (`[n_tok, d]`).
#[allow(clippy::too_many_arguments)]
pub fn backward_parallel_expert(
    pair_name: &str,
    adapter: &LoraAdapter,
    grads: &mut LoraGradStore,
    pool: &ThreadPool,
    kt: &KernelTable,
    x: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    n_tok: usize,
    h_buf: &mut [f32],
    z_buf: &mut [f32],
    dh_buf: &mut [f32],
    bt_buf: &mut [f32],
) {
    let Some(pair) = adapter.pairs.get(pair_name) else {
        return;
    };
    let scale = pair.effective_scale(adapter.alpha, 1.0);
    if scale == 0.0 || n_tok == 0 || pair.rank == 0 {
        return;
    }
    let r = pair.rank;
    let d = pair.d_in;
    debug_assert_eq!(pair.d_out, d);
    let h = &mut h_buf[..n_tok * r];
    let z = &mut z_buf[..n_tok * r];
    let dh = &mut dh_buf[..n_tok * r];
    let b_t = &mut bt_buf[..r * d];

    for o in 0..d {
        let src = &pair.b[o * r..(o + 1) * r];
        for (ri, &v) in src.iter().enumerate() {
            b_t[ri * d + o] = v;
        }
    }

    let a_ref = &pair.a[..r * d];
    let bt_ref: &[f32] = b_t;
    pool.parallel_chunks_mut(h, r, |t, ht| {
        let xt = &x[t * d..(t + 1) * d];
        for (ri, hd) in ht.iter_mut().enumerate() {
            let ar = &a_ref[ri * d..(ri + 1) * d];
            let mut s = 0.0f64;
            for (&ai, &xi) in ar.iter().zip(xt.iter()) {
                s += (ai as f64) * (xi as f64);
            }
            *hd = s as f32;
        }
    });
    for (zi, &hi) in z.iter_mut().zip(h.iter()) {
        *zi = hi / (1.0 + (-hi).exp());
    }

    let h_ref: &[f32] = h;
    let z_ref: &[f32] = z;
    pool.parallel_chunks_mut(dh, r, |t, dht| {
        let dyt = &dy[t * d..(t + 1) * d];
        let ht = &h_ref[t * r..(t + 1) * r];
        for (ri, dhd) in dht.iter_mut().enumerate() {
            let btr = &bt_ref[ri * d..(ri + 1) * d];
            let mut dz = 0.0f64;
            for (&dyo, &bo) in dyt.iter().zip(btr.iter()) {
                dz += (dyo as f64) * (bo as f64);
            }
            dz *= scale as f64;
            let hv = ht[ri] as f64;
            let sig = 1.0 / (1.0 + (-hv).exp());
            let dsilu = sig * (1.0 + hv * (1.0 - sig));
            *dhd = (dz * dsilu) as f32;
        }
    });

    let dh_ref: &[f32] = dh;
    let g = grads.grads.get_mut(pair_name).expect("parallel grad slot");

    pool.parallel_chunks_mut(&mut g.db[..d * r], r, |o, db_row| {
        for t in 0..n_tok {
            let dyo = dy[t * d + o];
            if dyo == 0.0 {
                continue;
            }
            let s_dyo = dyo * scale;
            let zt = &z_ref[t * r..(t + 1) * r];
            for (db_v, &zv) in db_row.iter_mut().zip(zt.iter()) {
                *db_v = s_dyo.mul_add(zv, *db_v);
            }
        }
    });

    pool.parallel_chunks_mut(&mut g.da[..r * d], d, |ri, da_row| {
        for t in 0..n_tok {
            let dhr = dh_ref[t * r + ri];
            if dhr != 0.0 {
                let xt = &x[t * d..(t + 1) * d];
                (kt.axpy_f32)(da_row, dhr, xt);
            }
        }
    });

    pool.parallel_chunks_mut(&mut dx[..n_tok * d], d, |t, dxt| {
        let dht = &dh_ref[t * r..(t + 1) * r];
        for (ri, &dhr) in dht.iter().enumerate() {
            if dhr != 0.0 {
                let ar = &a_ref[ri * d..(ri + 1) * d];
                (kt.axpy_f32)(dxt, dhr, ar);
            }
        }
    });
}

#[inline]
fn view_mat<'a>(name: &'a str, m: &'a OwnedOrBorrowedMat<'a>) -> RawMatView<'a> {
    RawMatView {
        name,
        bytes: m.bytes(),
        dtype: m.dtype,
        rows: m.rows,
        cols: m.cols,
        row_offset: 0,
        is_sliced: false,
        lora_slot: None,
    }
}

fn rms_norm_unit_bwd(x: &[f32], dy: &[f32], eps: f32, dx: &mut [f32]) {
    let n = x.len();
    let mut sq = 0.0f64;
    for &v in x {
        sq += (v as f64) * (v as f64);
    }
    let inv_rms = 1.0 / (sq / (n as f64) + (eps as f64)).sqrt();
    let mut dot_ydy = 0.0f64;
    for (&xi, &dyi) in x.iter().zip(dy.iter()) {
        let yi = (xi as f64) * inv_rms;
        dot_ydy += yi * (dyi as f64);
    }
    let mean_ydy = dot_ydy / (n as f64);
    for ((dxi, &xi), &dyi) in dx.iter_mut().zip(x.iter()).zip(dy.iter()) {
        let yi = (xi as f64) * inv_rms;
        *dxi = (inv_rms * ((dyi as f64) - yi * mean_ydy)) as f32;
    }
}

/// Analytical backward of `mix_depth_into` (`inkling2.rs:6595`), accumulating into `d_blocks_flat` and `d_cur`.
#[allow(clippy::too_many_arguments)]
fn mix_depth_bwd_accum(
    blocks_flat: &[f32],
    n_blocks: usize,
    cur: &[f32],
    queries: &[f32],
    n_queries: usize,
    n_embd: usize,
    d_out: &[f32],
    d_blocks_flat: &mut [f32],
    d_cur: &mut [f32],
    states_hat: &mut [f32],
    d_states_hat: &mut [f32],
    scores: &mut [f32],
    tmp_vec: &mut [f32],
) {
    let m = n_blocks + 1;
    for r in 0..n_blocks {
        let src_blk = n_blocks - 1 - r;
        let dst = &mut states_hat[r * n_embd..(r + 1) * n_embd];
        dst.copy_from_slice(&blocks_flat[src_blk * n_embd..(src_blk + 1) * n_embd]);
        rms_norm_unit_inplace(dst, 1e-6);
    }
    {
        let dst = &mut states_hat[n_blocks * n_embd..m * n_embd];
        dst.copy_from_slice(cur);
        rms_norm_unit_inplace(dst, 1e-6);
    }

    d_states_hat[..m * n_embd].fill(0.0);
    let scale = 1.0 / (n_embd as f64).sqrt();

    for q_idx in 0..n_queries {
        let q = &queries[q_idx * n_embd..(q_idx + 1) * n_embd];
        let do_q = &d_out[q_idx * n_embd..(q_idx + 1) * n_embd];
        let sc = &mut scores[..m];
        let mut max_s = f32::NEG_INFINITY;
        for (r, sc_r) in sc.iter_mut().enumerate() {
            let st = &states_hat[r * n_embd..(r + 1) * n_embd];
            let mut dot = 0.0f32;
            for c in 0..n_embd {
                dot = st[c].mul_add(q[c], dot);
            }
            let s = dot * (scale as f32);
            *sc_r = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0f64;
        for sc_r in sc.iter_mut() {
            let e = ((*sc_r - max_s) as f64).exp();
            *sc_r = e as f32;
            denom += e;
        }
        let inv_d = 1.0 / denom;

        let mut sum_pdp = 0.0f64;
        let mut dp_arr = [0.0f64; 32];
        assert!(m <= dp_arr.len());
        for r in 0..m {
            let p = (sc[r] as f64) * inv_d;
            let st = &states_hat[r * n_embd..(r + 1) * n_embd];
            let dst_st = &mut d_states_hat[r * n_embd..(r + 1) * n_embd];
            let mut dp = 0.0f64;
            for c in 0..n_embd {
                dp += (do_q[c] as f64) * (st[c] as f64);
                dst_st[c] += (p * (do_q[c] as f64)) as f32;
            }
            dp_arr[r] = dp;
            sum_pdp += p * dp;
        }
        for r in 0..m {
            let p = (sc[r] as f64) * inv_d;
            let ds = p * (dp_arr[r] - sum_pdp) * scale;
            let dst_st = &mut d_states_hat[r * n_embd..(r + 1) * n_embd];
            for c in 0..n_embd {
                dst_st[c] += (ds * (q[c] as f64)) as f32;
            }
        }
    }

    for r in 0..n_blocks {
        let src_blk = n_blocks - 1 - r;
        rms_norm_unit_bwd(
            &blocks_flat[src_blk * n_embd..(src_blk + 1) * n_embd],
            &d_states_hat[r * n_embd..(r + 1) * n_embd],
            1e-6,
            tmp_vec,
        );
        let dst = &mut d_blocks_flat[src_blk * n_embd..(src_blk + 1) * n_embd];
        for (a, &b) in dst.iter_mut().zip(tmp_vec.iter()) {
            *a += b;
        }
    }
    rms_norm_unit_bwd(
        cur,
        &d_states_hat[n_blocks * n_embd..m * n_embd],
        1e-6,
        tmp_vec,
    );
    for (a, &b) in d_cur.iter_mut().zip(tmp_vec.iter()) {
        *a += b;
    }
}

/// Analytical backward of `control_inplace` (`inkling2.rs:6659`), writing `d_x_in` and accumulating `d_msg`.
#[allow(clippy::too_many_arguments)]
fn control_bwd(
    x_in: &[f32],
    msg: &[f32],
    loop_w: &Inkling2LoopWeights,
    ctrl: usize,
    n_embd: usize,
    rank: usize,
    d_out: &[f32],
    d_x_in: &mut [f32],
    d_msg: &mut [f32],
    ctrl_in: &mut [f32],
    ctrl_g: &mut [f32],
    ctrl_gain: &mut [f32],
    ctrl_forget: &mut [f32],
    d_ctrl_in: &mut [f32],
    tmp_vec: &mut [f32],
) {
    ctrl_in[..n_embd].copy_from_slice(x_in);
    rms_norm_unit_inplace(&mut ctrl_in[..n_embd], 1e-6);
    ctrl_in[n_embd..2 * n_embd].copy_from_slice(msg);
    rms_norm_unit_inplace(&mut ctrl_in[n_embd..2 * n_embd], 1e-6);

    let w_down = &loop_w.ctrl_down[ctrl];
    let in_dim = 2 * n_embd;
    for r in 0..rank {
        let row = &w_down[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for c in 0..in_dim {
            acc = row[c].mul_add(ctrl_in[c], acc);
        }
        ctrl_g[r] = acc;
    }

    let w_gain = &loop_w.ctrl_gain[ctrl];
    let w_forget = &loop_w.ctrl_forget[ctrl];
    for c in 0..n_embd {
        let rg = &w_gain[c * rank..(c + 1) * rank];
        let rf = &w_forget[c * rank..(c + 1) * rank];
        let mut g_acc = 0.0f32;
        let mut f_acc = 0.0f32;
        for r in 0..rank {
            g_acc = rg[r].mul_add(ctrl_g[r], g_acc);
            f_acc = rf[r].mul_add(ctrl_g[r], f_acc);
        }
        ctrl_gain[c] = g_acc.tanh();
        ctrl_forget[c] = f_acc.tanh();
    }

    let mut dg = vec![0.0f64; rank];
    for c in 0..n_embd {
        let dy = d_out[c] as f64;
        let fg = ctrl_forget[c] as f64;
        let gn = ctrl_gain[c] as f64;
        d_x_in[c] = ((1.0 - fg) * dy) as f32;
        d_msg[c] += (gn * dy) as f32;

        let d_fg_pre = -(x_in[c] as f64) * dy * (1.0 - fg * fg);
        let d_gn_pre = (msg[c] as f64) * dy * (1.0 - gn * gn);
        let rg = &w_gain[c * rank..(c + 1) * rank];
        let rf = &w_forget[c * rank..(c + 1) * rank];
        for r in 0..rank {
            dg[r] += (rg[r] as f64) * d_gn_pre + (rf[r] as f64) * d_fg_pre;
        }
    }

    d_ctrl_in[..in_dim].fill(0.0);
    for r in 0..rank {
        let dgr = dg[r];
        let row = &w_down[r * in_dim..(r + 1) * in_dim];
        for c in 0..in_dim {
            d_ctrl_in[c] += (dgr * (row[c] as f64)) as f32;
        }
    }

    rms_norm_unit_bwd(x_in, &d_ctrl_in[..n_embd], 1e-6, tmp_vec);
    for (a, &b) in d_x_in.iter_mut().zip(tmp_vec.iter()) {
        *a += b;
    }
    rms_norm_unit_bwd(msg, &d_ctrl_in[n_embd..2 * n_embd], 1e-6, tmp_vec);
    for (a, &b) in d_msg.iter_mut().zip(tmp_vec.iter()) {
        *a += b;
    }
}

/// Sequence-level causal `ShortConv` forward (`0-ULP` bit-exact with `convolve_inplace` across packed `doc_offs`).
fn shortconv_seq_fwd(
    x_raw: &[f32],
    y_out: &mut [f32],
    weight: &[f32],
    dyn_taps: Option<(&[f32], usize)>,
    n_channels: usize,
    n_conv: usize,
    seq_len: usize,
    doc_offs: &[usize],
) {
    let hist_len = n_conv - 1;
    let mult = if dyn_taps.is_some() { 2 } else { 1 };
    let inv_scale = 1.0 / ((mult * n_conv + 1) as f32).sqrt();

    for t in 0..seq_len {
        let doc_s = doc_start_for(doc_offs, t);
        let xt = &x_raw[t * n_channels..(t + 1) * n_channels];
        let yt = &mut y_out[t * n_channels..(t + 1) * n_channels];
        for c in 0..n_channels {
            let w_off = c * n_conv;
            let mut acc = 0.0f32;
            for k in 0..hist_len {
                let lag = hist_len - k;
                let hist_v = if t >= lag && t - lag >= doc_s {
                    x_raw[(t - lag) * n_channels + c]
                } else {
                    0.0
                };
                acc = hist_v.mul_add(weight[w_off + k], acc);
            }
            acc = xt[c].mul_add(weight[w_off + hist_len], acc);
            yt[c] = acc;
        }
        if let Some((dt_all, n_heads)) = dyn_taps {
            let dt_t = &dt_all[t * n_heads * n_conv..(t + 1) * n_heads * n_conv];
            let ch_per_head = n_channels / n_heads;
            for h in 0..n_heads {
                let tap_h = &dt_t[h * n_conv..(h + 1) * n_conv];
                let c0 = h * ch_per_head;
                for c in c0..c0 + ch_per_head {
                    let mut dyn_acc = xt[c] * tap_h[0];
                    for lag in 1..n_conv {
                        let hist_v = if t >= lag && t - lag >= doc_s {
                            x_raw[(t - lag) * n_channels + c]
                        } else {
                            0.0
                        };
                        dyn_acc = hist_v.mul_add(tap_h[lag], dyn_acc);
                    }
                    yt[c] += dyn_acc;
                }
            }
        }
        for c in 0..n_channels {
            yt[c] = (xt[c] + yt[c]) * inv_scale;
        }
    }
}

/// Exact analytical backward of `shortconv_seq_fwd`.
#[allow(clippy::too_many_arguments)]
fn shortconv_seq_bwd(
    x_raw: &[f32],
    dy: &[f32],
    dx_raw: &mut [f32],
    weight: &[f32],
    mut dyn_taps_and_grad: Option<(&[f32], &mut [f32], usize)>,
    n_channels: usize,
    n_conv: usize,
    seq_len: usize,
    doc_offs: &[usize],
) {
    let hist_len = n_conv - 1;
    let mult = if dyn_taps_and_grad.is_some() { 2 } else { 1 };
    let inv_scale = 1.0 / ((mult * n_conv + 1) as f32).sqrt();
    dx_raw[..seq_len * n_channels].fill(0.0);
    if let Some((_, ref mut d_dt, nh)) = dyn_taps_and_grad {
        d_dt[..seq_len * nh * n_conv].fill(0.0);
    }

    for t in 0..seq_len {
        let doc_s = doc_start_for(doc_offs, t);
        let dyt = &dy[t * n_channels..(t + 1) * n_channels];
        for c in 0..n_channels {
            let ds = dyt[c] * inv_scale;
            dx_raw[t * n_channels + c] += ds * (1.0 + weight[c * n_conv + hist_len]);
            for k in 0..hist_len {
                let lag = hist_len - k;
                if t >= lag && t - lag >= doc_s {
                    dx_raw[(t - lag) * n_channels + c] += ds * weight[c * n_conv + k];
                }
            }
        }
        if let Some((dt_all, ref mut d_dt_all, n_heads)) = dyn_taps_and_grad {
            let dt_t = &dt_all[t * n_heads * n_conv..(t + 1) * n_heads * n_conv];
            let d_dt_t = &mut d_dt_all[t * n_heads * n_conv..(t + 1) * n_heads * n_conv];
            let ch_per_head = n_channels / n_heads;
            for h in 0..n_heads {
                let tap_h = &dt_t[h * n_conv..(h + 1) * n_conv];
                let d_tap_h = &mut d_dt_t[h * n_conv..(h + 1) * n_conv];
                let c0 = h * ch_per_head;
                for c in c0..c0 + ch_per_head {
                    let ds = dyt[c] * inv_scale;
                    dx_raw[t * n_channels + c] += ds * tap_h[0];
                    d_tap_h[0] += ds * x_raw[t * n_channels + c];
                    for lag in 1..n_conv {
                        if t >= lag && t - lag >= doc_s {
                            let xv = x_raw[(t - lag) * n_channels + c];
                            dx_raw[(t - lag) * n_channels + c] += ds * tap_h[lag];
                            d_tap_h[lag] += ds * xv;
                        }
                    }
                }
            }
        }
    }
}

/// Analytical backward of `clip_heads_inplace` (`inkling2.rs:6709`).
fn clip_heads_bwd(
    u_pre: &[f32],
    dy: &[f32],
    du: &mut [f32],
    n_heads: usize,
    dim: usize,
    opt_scale: Option<&[f32]>,
    threshold: f32,
) {
    for h in 0..n_heads {
        let base = h * dim;
        let mut sq = 0.0f64;
        for i in 0..dim {
            let s = opt_scale.map_or(1.0, |sc| sc[base + i]);
            let x = (u_pre[base + i] * s) as f64;
            sq += x * x;
        }
        let sqrt_sq = sq.sqrt();
        let norm = sqrt_sq + 1e-6;
        let factor = ((threshold as f64) / norm).clamp(0.0, 1.0);
        if factor >= 1.0 || sqrt_sq == 0.0 {
            for i in 0..dim {
                let s = opt_scale.map_or(1.0, |sc| sc[base + i]);
                du[base + i] = dy[base + i] * s;
            }
        } else {
            let mut dot_xdy = 0.0f64;
            for i in 0..dim {
                let s = opt_scale.map_or(1.0, |sc| sc[base + i]);
                let x = (u_pre[base + i] * s) as f64;
                dot_xdy += x * (dy[base + i] as f64);
            }
            let coeff = (factor / (norm * sqrt_sq)) * dot_xdy;
            for i in 0..dim {
                let s = opt_scale.map_or(1.0, |sc| sc[base + i]);
                let x = (u_pre[base + i] * s) as f64;
                let dx = factor * (dy[base + i] as f64) - coeff * x;
                du[base + i] = (dx * (s as f64)) as f32;
            }
        }
    }
}

/// Analytical backward of `apply_situ_glu` (`inkling2.rs:6574`).
fn situ_glu_bwd(
    gate: &[f32],
    up: &[f32],
    d_hid: &[f32],
    d_gate: &mut [f32],
    d_up: &mut [f32],
    beta: f32,
    lb: f32,
) {
    let b = beta as f64;
    let inv_b = 1.0 / b;
    let lb_f = lb as f64;
    let inv_lb = if lb > 0.0 { 1.0 / lb_f } else { 0.0 };
    for i in 0..gate.len() {
        let g = gate[i] as f64;
        let u = up[i] as f64;
        let dh = d_hid[i] as f64;
        let tg = (g * inv_b).tanh();
        let sig = 1.0 / (1.0 + (-g).exp());
        let act_g = b * tg * sig;
        let (act_u, d_act_u_du) = if lb > 0.0 {
            let tu = (u * inv_lb).tanh();
            (lb_f * tu, 1.0 - tu * tu)
        } else {
            (u, 1.0)
        };
        let d_act_g_dg = (1.0 - tg * tg) * sig + b * tg * sig * (1.0 - sig);
        d_gate[i] = (dh * act_u * d_act_g_dg) as f32;
        d_up[i] = (dh * act_g * d_act_u_du) as f32;
    }
}

#[derive(Clone, Copy)]
struct VisitMeta {
    #[allow(dead_code)]
    il: usize,
    ip: usize,
    pass: usize,
    has_messages: bool,
    blocks_len_in: usize,
}

/// Initializes a `LoraAdapter` for `Inkling-2` according to [`MoeAdapterConfig`].
///
/// When `moe_cfg.hot_experts > 0`, runs a fast forward pass on up to 8 samples of `profile_ds`
/// to identify the top-`hot_experts` most frequently selected experts per physical layer.
pub fn init_lora_adapter_inkling2(
    model: &Inkling2Model<'_>,
    pool: &ThreadPool,
    attn_rank: usize,
    alpha: f32,
    moe_cfg: &MoeAdapterConfig,
    profile_ds: Option<&TrainDataset>,
    seed: u64,
) -> Result<LoraAdapter, TrainError> {
    let c = &model.cfg;
    let d = c.n_embd;
    let mut rng = SplitMix64::new(seed);
    let mut pairs = std::collections::HashMap::new();
    let mut order = Vec::new();

    let mut add_pair = |name: String, d_in: usize, d_out: usize, r: usize| {
        let bound = (1.0 / (d_in as f64).sqrt()) as f32;
        let a: Vec<f32> = (0..r * d_in).map(|_| rng.uniform_sym(bound)).collect();
        let b = vec![0.0f32; d_out * r];
        order.push(name.clone());
        pairs.insert(
            name.clone(),
            LoraWeightPair {
                base_name: name,
                is_token_embd: false,
                rank: r,
                d_in,
                d_out,
                a,
                b,
            },
        );
    };

    if moe_cfg.attn_lora && attn_rank > 0 {
        for ip in 0..c.n_layers_phys {
            let q_dim = c.q_dim(ip);
            let kv_dim = c.kv_dim(ip);
            add_pair(format!("blk.{ip}.attn_q.weight"), d, q_dim, attn_rank);
            add_pair(format!("blk.{ip}.attn_k.weight"), d, kv_dim, attn_rank);
            add_pair(format!("blk.{ip}.attn_v.weight"), d, kv_dim, attn_rank);
            add_pair(format!("blk.{ip}.attn_output.weight"), q_dim, d, attn_rank);
            add_pair(format!("blk.{ip}.attn_gate.weight"), d, q_dim, attn_rank);
        }
    }

    if moe_cfg.parallel_expert && moe_cfg.parallel_rank > 0 {
        for ip in 0..c.n_layers_phys {
            add_pair(parallel_expert_tensor_name(ip), d, d, moe_cfg.parallel_rank);
        }
    }

    if moe_cfg.hot_experts > 0 && moe_cfg.hot_rank > 0 {
        let k_hot = moe_cfg.hot_experts.min(c.n_expert);
        let hot_ids_per_layer = profile_hot_experts(model, pool, profile_ds, k_hot);
        for (ip, hot_ids) in hot_ids_per_layer.into_iter().enumerate() {
            for e_id in hot_ids {
                let (gu_name, dn_name) = hot_expert_tensor_names(ip, e_id);
                add_pair(gu_name, d, 2 * c.n_ff_exp, moe_cfg.hot_rank);
                add_pair(dn_name, c.n_ff_exp, d, moe_cfg.hot_rank);
            }
        }
    }

    if pairs.is_empty() {
        return Err(TrainError::InvalidConfig(
            "Inkling-2 MoE adapter produced 0 trainable parameter pairs".to_string(),
        ));
    }

    Ok(LoraAdapter {
        arch: c.arch.clone(),
        alpha,
        name: Some("tinymodel-inkling2-moe".to_string()),
        pairs,
        pair_order: order,
    })
}

fn profile_hot_experts(
    model: &Inkling2Model<'_>,
    pool: &ThreadPool,
    profile_ds: Option<&TrainDataset>,
    k_hot: usize,
) -> Vec<Vec<usize>> {
    let c = &model.cfg;
    let mut counts = vec![vec![0u64; c.n_expert]; c.n_layers_phys];
    if let Some(ds) = profile_ds
        && !ds.samples.is_empty()
    {
        let max_ctx = ds
            .samples
            .iter()
            .take(8)
            .map(|s| s.tokens.len().min(64))
            .max()
            .unwrap_or(16)
            .max(16);
        let mut tr = Inkling2Trainer::new(model, max_ctx, 1);
        for s in ds.samples.iter().take(8) {
            let n = s.tokens.len().min(64);
            if n < 2 {
                continue;
            }
            tr.set_doc_offs(&s.doc_offs);
            let mut dummy = vec![0.0f32; c.vocab_size];
            tr.forward_last_logits(pool, None, &s.tokens[..n], &mut dummy);
            for (v_idx, vm) in tr.visit_schedule.iter().enumerate() {
                let base = v_idx * tr.max_seq * c.n_expert_used;
                for t in 0..n {
                    for slot in 0..c.n_expert_used {
                        let e_id = tr.visit_top_ids[base + t * c.n_expert_used + slot] as usize;
                        if e_id < c.n_expert {
                            counts[vm.ip][e_id] += 1;
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(c.n_layers_phys);
    for layer_counts in &counts {
        let mut idx: Vec<usize> = (0..c.n_expert).collect();
        idx.sort_by(|&a, &b| {
            layer_counts[b]
                .cmp(&layer_counts[a])
                .then_with(|| a.cmp(&b))
        });
        idx.truncate(k_hot);
        idx.sort_unstable();
        out.push(idx);
    }
    out
}

/// Looped Sparse-MoE QLoRA trainer for `Inkling-2` / `Inkling-2-Mini` (`#![forbid(unsafe_code)]`).
pub struct Inkling2Trainer<'a> {
    pub model: &'a Inkling2Model<'a>,
    /// When `true`, skips `f32 -> f16` KV cache quantization so `f64` finite-difference gradient
    /// checks (`eps ~ 1e-3`) do not cross discontinuous `f16` quantization steps.
    pub exact_f32_kv_gradcheck: bool,
    max_seq: usize,
    bound_lora: BoundLora,
    active_adapter: Option<LoraAdapter>,
    doc_offs: Vec<usize>,

    visit_schedule: Vec<VisitMeta>,
    /// Per-visit input `cur` checkpoints (`[n_visits, max_seq, n_embd]`).
    visit_cur_ckpts: Vec<f32>,
    /// Per-visit input `blocks` checkpoints (`[n_visits, max_seq, max_blocks, n_embd]`).
    visit_blocks_ckpts: Vec<f32>,
    /// Per-pass `bank_out` (`[n_passes, max_seq, n_embd]`) and `bank_blocks` (`[n_passes, max_seq, max_blocks, n_embd]`).
    pass_bank_out: Vec<f32>,
    pass_bank_blocks: Vec<f32>,
    pass_bank_len: Vec<usize>,
    prelude_cur: Vec<f32>,
    prelude_blocks: Vec<f32>,
    prelude_blocks_len: usize,
    /// Deterministic router cache (`[n_visits, max_seq, top_k]`) recorded in forward and replayed in backward.
    visit_top_ids: Vec<u16>,
    visit_top_weights: Vec<f32>,

    // Working buffers for one visit across `max_seq` tokens
    x_cur: Vec<f32>,
    blocks_cur: Vec<f32>,
    messages_seq: Vec<f32>,
    d_messages_seq: Vec<f32>,
    d_cur: Vec<f32>,
    d_blocks: Vec<f32>,
    d_prelude_cur: Vec<f32>,
    d_prelude_blocks: Vec<f32>,
    d_bank_out: Vec<f32>,
    d_bank_blocks: Vec<f32>,

    // Single-visit recomputation & backward buffers
    inp_sa_seq: Vec<f32>,
    mix_qkv_pre_ctrl: Vec<f32>,
    q_in_pre_norm: Vec<f32>,
    k_in_pre_norm: Vec<f32>,
    v_in_pre_norm: Vec<f32>,
    q_in_norm: Vec<f32>,
    k_in_norm: Vec<f32>,
    v_in_norm: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    r_raw: Vec<f32>,
    sinks_seq: Vec<f32>,
    gate_seq: Vec<f32>,
    k_dyn_seq: Vec<f32>,
    v_dyn_seq: Vec<f32>,
    k_conv_out: Vec<f32>,
    v_conv_out: Vec<f32>,
    q_clipped: Vec<f32>,
    k_clipped: Vec<f32>,
    v_normed: Vec<f32>,
    r_clipped: Vec<f32>,
    k_f16: Vec<u16>,
    v_f16: Vec<u16>,
    attn_un_gated: Vec<f32>,
    attn_gated: Vec<f32>,
    wo_raw: Vec<f32>,
    wo_conv_out: Vec<f32>,
    ffn_inp_seq: Vec<f32>,
    ffn_mix_pre_ctrl: Vec<f32>,
    ffn_pre_norm: Vec<f32>,
    ffn_norm_seq: Vec<f32>,
    moe_raw_seq: Vec<f32>,
    moe_conv_out: Vec<f32>,

    // Per-layer gradient buffers
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    dr: Vec<f32>,
    dsinks: Vec<f32>,
    dgate: Vec<f32>,
    dk_dyn: Vec<f32>,
    dv_dyn: Vec<f32>,
    d_attn_gated: Vec<f32>,
    d_attn_un_gated: Vec<f32>,
    d_wo_raw: Vec<f32>,
    d_q_in: Vec<f32>,
    d_k_in: Vec<f32>,
    d_v_in: Vec<f32>,
    d_moe_raw: Vec<f32>,
    d_ffn_norm: Vec<f32>,
    d_ffn_pre_norm: Vec<f32>,
    d_router_logits: Vec<f32>,

    // MoE expert scratch + NVMe O_DIRECT slot
    router_logits_seq: Vec<f32>,
    router_probs: Vec<f32>,
    router_sel: Vec<f32>,
    io_gu_slot: tm_gguf::PageAlignedSlot,
    io_dn_slot: tm_gguf::PageAlignedSlot,
    nvme_stage_ip: usize,
    nvme_stage_loaded: Vec<bool>,
    nvme_stage_gu: Vec<u8>,
    nvme_stage_dn: Vec<u8>,

    // Small helper scratch
    mix_states_hat: Vec<f32>,
    d_mix_states_hat: Vec<f32>,
    mix_scores: Vec<f32>,
    ctrl_in: Vec<f32>,
    d_ctrl_in: Vec<f32>,
    ctrl_g: Vec<f32>,
    ctrl_gain: Vec<f32>,
    ctrl_forget: Vec<f32>,
    tmp_embd: Vec<f32>,
    tmp_embd2: Vec<f32>,
    rel_table: Vec<f32>,
    d_rel_table: Vec<f32>,
    attn_scores: Vec<f32>,

    // Chunked CE & LoRA scratch
    ce_pos: Vec<(usize, u32)>,
    ce_x_sub: Vec<f32>,
    ce_x_norm: Vec<f32>,
    ce_logits_pad: Vec<f32>,
    ce_dx_norm: Vec<f32>,
    mv_scratch: MatvecScratch,
    lora_scratch: LoraScratch,
    lora_h: Vec<f32>,
    lora_z: Vec<f32>,
    lora_dh: Vec<f32>,
    lora_bt: Vec<f32>,
}

impl<'a> Inkling2Trainer<'a> {
    pub fn new(model: &'a Inkling2Model<'a>, max_seq: usize, max_rank: usize) -> Self {
        let c = &model.cfg;
        let d = c.n_embd;
        let n_visits = c.n_layers;
        let max_blocks = c.max_depth_blocks();
        let max_nh = c.max_n_head();
        let max_nh_kv = c.max_n_head_kv();
        let max_q = max_nh * c.head_dim;
        let max_kv = max_nh_kv * c.head_dim;
        let max_r = max_nh * c.n_relative;
        let max_ext = c.max_rel_extent();
        let n_conv = c.shortconv_l_cache;
        let n_passes = c.n_passes.max(1);
        let r_cap = max_rank.max(128);
        let max_d_out = d.max(max_q).max(2 * c.n_ff_exp).max(c.vocab_padded);
        let max_cols = max_d_out.max(c.n_ff_exp);

        let mut any_nvme_direct = false;
        let mut max_gu_eb = 4096usize;
        let mut max_dn_eb = 4096usize;
        for lw in &model.layers {
            if let ExpertLayerStore::NvmeDirect {
                gate_up_expert_bytes,
                down_expert_bytes,
                ..
            } = lw.experts
            {
                any_nvme_direct = true;
                max_gu_eb = max_gu_eb.max(gate_up_expert_bytes);
                max_dn_eb = max_dn_eb.max(down_expert_bytes);
            }
        }

        let visit_schedule = Self::build_visit_schedule(c);

        Self {
            model,
            exact_f32_kv_gradcheck: false,
            max_seq,
            bound_lora: BoundLora::default(),
            active_adapter: None,
            doc_offs: Vec::new(),
            visit_schedule,
            visit_cur_ckpts: vec![0.0; n_visits * max_seq * d],
            visit_blocks_ckpts: vec![0.0; n_visits * max_seq * max_blocks * d],
            pass_bank_out: vec![0.0; n_passes * max_seq * d],
            pass_bank_blocks: vec![0.0; n_passes * max_seq * max_blocks * d],
            pass_bank_len: vec![0; n_passes],
            prelude_cur: vec![0.0; max_seq * d],
            prelude_blocks: vec![0.0; max_seq * max_blocks * d],
            prelude_blocks_len: 0,
            visit_top_ids: vec![0u16; n_visits * max_seq * c.n_expert_used],
            visit_top_weights: vec![0.0; n_visits * max_seq * c.n_expert_used],
            x_cur: vec![0.0; max_seq * d],
            blocks_cur: vec![0.0; max_seq * max_blocks * d],
            messages_seq: vec![0.0; max_seq * LOOP_CTRL_COUNT * d],
            d_messages_seq: vec![0.0; max_seq * LOOP_CTRL_COUNT * d],
            d_cur: vec![0.0; max_seq * d],
            d_blocks: vec![0.0; max_seq * max_blocks * d],
            d_prelude_cur: vec![0.0; max_seq * d],
            d_prelude_blocks: vec![0.0; max_seq * max_blocks * d],
            d_bank_out: vec![0.0; max_seq * d],
            d_bank_blocks: vec![0.0; max_seq * max_blocks * d],
            inp_sa_seq: vec![0.0; max_seq * d],
            mix_qkv_pre_ctrl: vec![0.0; max_seq * 3 * d],
            q_in_pre_norm: vec![0.0; max_seq * d],
            k_in_pre_norm: vec![0.0; max_seq * d],
            v_in_pre_norm: vec![0.0; max_seq * d],
            q_in_norm: vec![0.0; max_seq * d],
            k_in_norm: vec![0.0; max_seq * d],
            v_in_norm: vec![0.0; max_seq * d],
            q_raw: vec![0.0; max_seq * max_q],
            k_raw: vec![0.0; max_seq * max_kv],
            v_raw: vec![0.0; max_seq * max_kv],
            r_raw: vec![0.0; max_seq * max_r],
            sinks_seq: vec![0.0; max_seq * max_nh],
            gate_seq: vec![0.0; max_seq * max_q],
            k_dyn_seq: vec![0.0; max_seq * n_conv * max_nh_kv],
            v_dyn_seq: vec![0.0; max_seq * n_conv * max_nh_kv],
            k_conv_out: vec![0.0; max_seq * max_kv],
            v_conv_out: vec![0.0; max_seq * max_kv],
            q_clipped: vec![0.0; max_seq * max_q],
            k_clipped: vec![0.0; max_seq * max_kv],
            v_normed: vec![0.0; max_seq * max_kv],
            r_clipped: vec![0.0; max_seq * max_r],
            k_f16: vec![0u16; max_seq * max_kv],
            v_f16: vec![0u16; max_seq * max_kv],
            attn_un_gated: vec![0.0; max_seq * max_q],
            attn_gated: vec![0.0; max_seq * max_q],
            wo_raw: vec![0.0; max_seq * d],
            wo_conv_out: vec![0.0; max_seq * d],
            ffn_inp_seq: vec![0.0; max_seq * d],
            ffn_mix_pre_ctrl: vec![0.0; max_seq * d],
            ffn_pre_norm: vec![0.0; max_seq * d],
            ffn_norm_seq: vec![0.0; max_seq * d],
            moe_raw_seq: vec![0.0; max_seq * d],
            moe_conv_out: vec![0.0; max_seq * d],
            dq: vec![0.0; max_seq * max_q],
            dk: vec![0.0; max_seq * max_kv],
            dv: vec![0.0; max_seq * max_kv],
            dr: vec![0.0; max_seq * max_r],
            dsinks: vec![0.0; max_seq * max_nh],
            dgate: vec![0.0; max_seq * max_q],
            dk_dyn: vec![0.0; max_seq * n_conv * max_nh_kv],
            dv_dyn: vec![0.0; max_seq * n_conv * max_nh_kv],
            d_attn_gated: vec![0.0; max_seq * max_q],
            d_attn_un_gated: vec![0.0; max_seq * max_q],
            d_wo_raw: vec![0.0; max_seq * d],
            d_q_in: vec![0.0; max_seq * d],
            d_k_in: vec![0.0; max_seq * d],
            d_v_in: vec![0.0; max_seq * d],
            d_moe_raw: vec![0.0; max_seq * d],
            d_ffn_norm: vec![0.0; max_seq * d],
            d_ffn_pre_norm: vec![0.0; max_seq * d],
            d_router_logits: vec![0.0; max_seq * c.n_expert],
            router_logits_seq: vec![0.0; max_seq * c.n_expert],
            router_probs: vec![0.0; c.n_expert],
            router_sel: vec![0.0; c.n_expert],
            io_gu_slot: tm_gguf::PageAlignedSlot::new(max_gu_eb + 8192),
            io_dn_slot: tm_gguf::PageAlignedSlot::new(max_dn_eb + 8192),
            nvme_stage_ip: usize::MAX,
            nvme_stage_loaded: if any_nvme_direct {
                vec![false; c.n_expert]
            } else {
                Vec::new()
            },
            nvme_stage_gu: if any_nvme_direct {
                vec![0u8; c.n_expert * max_gu_eb]
            } else {
                Vec::new()
            },
            nvme_stage_dn: if any_nvme_direct {
                vec![0u8; c.n_expert * max_dn_eb]
            } else {
                Vec::new()
            },
            mix_states_hat: vec![0.0; (max_blocks + 1) * d],
            d_mix_states_hat: vec![0.0; (max_blocks + 1) * d],
            mix_scores: vec![0.0; max_blocks + 1],
            ctrl_in: vec![0.0; 2 * d],
            d_ctrl_in: vec![0.0; 2 * d],
            ctrl_g: vec![0.0; c.gate_rank.max(1)],
            ctrl_gain: vec![0.0; d],
            ctrl_forget: vec![0.0; d],
            tmp_embd: vec![0.0; d.max(max_q)],
            tmp_embd2: vec![0.0; d.max(max_q)],
            rel_table: vec![0.0; max_nh * (max_ext + 1)],
            d_rel_table: vec![0.0; max_nh * (max_ext + 1)],
            attn_scores: vec![0.0; max_seq],
            ce_pos: Vec::with_capacity(max_seq),
            ce_x_sub: vec![0.0; CE_CHUNK_TOKENS * d],
            ce_x_norm: vec![0.0; CE_CHUNK_TOKENS * d],
            ce_logits_pad: vec![0.0; CE_CHUNK_TOKENS * c.vocab_padded],
            ce_dx_norm: vec![0.0; CE_CHUNK_TOKENS * d],
            mv_scratch: MatvecScratch::new(max_cols),
            lora_scratch: LoraScratch::new(r_cap),
            lora_h: vec![0.0; max_seq * r_cap],
            lora_z: vec![0.0; max_seq * r_cap],
            lora_dh: vec![0.0; max_seq * r_cap],
            lora_bt: vec![0.0; r_cap * max_d_out],
        }
    }

    fn build_visit_schedule(c: &tm_models::Inkling2Config) -> Vec<VisitMeta> {
        let mut sched = Vec::with_capacity(c.n_layers);
        let mut blks = 0usize;
        if !c.is_looped() {
            for ip in 0..c.n_layers_phys {
                sched.push(VisitMeta {
                    il: ip,
                    ip,
                    pass: 0,
                    has_messages: false,
                    blocks_len_in: blks,
                });
                if ip.is_multiple_of(c.attn_res_block_size) {
                    blks += 1;
                }
            }
            return sched;
        }
        let cs = c.core_start;
        let ce = c.core_end;
        for ip in 0..cs {
            sched.push(VisitMeta {
                il: ip,
                ip,
                pass: 0,
                has_messages: false,
                blocks_len_in: blks,
            });
            if ip.is_multiple_of(c.attn_res_block_size) {
                blks += 1;
            }
        }
        let prelude_blks = blks;
        for pass in 0..c.n_passes {
            blks = prelude_blks;
            for ip in cs..ce {
                let il = if pass == 0 {
                    ip
                } else {
                    c.n_layers_phys + (pass - 1) * (ce - cs) + (ip - cs)
                };
                sched.push(VisitMeta {
                    il,
                    ip,
                    pass,
                    has_messages: pass > 0,
                    blocks_len_in: blks,
                });
                if ip.is_multiple_of(c.attn_res_block_size) {
                    blks += 1;
                }
            }
        }
        for ip in ce..c.n_layers_phys {
            sched.push(VisitMeta {
                il: ip,
                ip,
                pass: c.n_passes.saturating_sub(1),
                has_messages: false,
                blocks_len_in: blks,
            });
            if ip.is_multiple_of(c.attn_res_block_size) {
                blks += 1;
            }
        }
        sched
    }

    pub fn set_doc_offs(&mut self, doc_offs: &[usize]) {
        self.doc_offs.clear();
        self.doc_offs.extend_from_slice(doc_offs);
    }

    /// Returns recorded per-visit top-k expert selections from the most recent forward pass.
    pub fn visit_top_ids(&self) -> &[u16] {
        &self.visit_top_ids
    }

    fn sync_adapter(&mut self, adapter: Option<&LoraAdapter>) {
        if let Some(ad) = adapter {
            let mut set = LoraSet::new();
            set.push(ad.clone(), 1.0);
            self.bound_lora = BoundLora::from_lora_set(&set);
            self.lora_scratch
                .ensure_rank(self.bound_lora.max_rank.max(1));
            self.active_adapter = Some(ad.clone());
        } else {
            self.bound_lora = BoundLora::default();
            self.active_adapter = None;
        }
    }

    fn sync_lora_set(&mut self, loras: Option<&LoraSet>) {
        if let Some(ls) = loras
            && !ls.is_empty()
        {
            self.bound_lora = BoundLora::from_lora_set(ls);
            self.lora_scratch
                .ensure_rank(self.bound_lora.max_rank.max(1));
            self.active_adapter = ls.adapters.first().map(|(a, _)| a.clone());
        } else {
            self.bound_lora = BoundLora::default();
            self.active_adapter = None;
        }
    }

    #[inline]
    fn tau_for_pos(&self, local_pos: usize) -> f32 {
        let ratio = ((local_pos + 1) as f32) / (self.model.cfg.log_scale_floor as f32);
        1.0 + self.model.cfg.log_scale_alpha * ratio.max(1.0).ln()
    }

    #[allow(clippy::too_many_arguments)]
    fn project_linear(
        accel: Option<&mut (dyn LinearAccel + '_)>,
        pool: &ThreadPool,
        kt: &KernelTable,
        name: &str,
        mat: &OwnedOrBorrowedMat<'_>,
        bound: &BoundLora,
        x: &[f32],
        out: &mut [f32],
        seq_len: usize,
        single_tok: bool,
        mv_scratch: &mut MatvecScratch,
        lora_scratch: &mut LoraScratch,
    ) {
        let slot = bound.slot_for(name);
        let mut accel_mut = accel;
        let mut offset = 0usize;
        while offset < seq_len {
            let b = if single_tok {
                1
            } else {
                (seq_len - offset).min(MAX_CPU_BATCH)
            };
            let v = view_mat(name, mat);
            linear_fwd_with_accel(
                accel_mut.as_deref_mut(),
                pool,
                kt,
                &v,
                bound,
                slot,
                &x[offset * mat.cols..(offset + b) * mat.cols],
                &mut out[offset * mat.rows..(offset + b) * mat.rows],
                b,
                single_tok,
                mv_scratch,
                lora_scratch,
            );
            offset += b;
        }
    }

    /// Runs forward pass for a single `visit_idx` over `0..seq_len`.
    /// When `recompute == true`, reads `(top_ids, top_weights)` from `self.visit_top_*` instead of re-selecting!
    #[allow(clippy::too_many_arguments)]
    fn run_visit_forward(
        &mut self,
        mut accel: Option<&mut (dyn LinearAccel + '_)>,
        pool: &ThreadPool,
        kt: &KernelTable,
        visit_idx: usize,
        seq_len: usize,
        single_tok: bool,
        recompute: bool,
    ) {
        let vm = self.visit_schedule[visit_idx];
        let ip = vm.ip;
        let c = &self.model.cfg;
        let d = c.n_embd;
        let max_blocks = c.max_depth_blocks();
        let blk_stride = max_blocks * d;
        let swa = c.is_swa[ip];
        let nh = c.n_head(ip);
        let nh_kv = c.n_head_kv(ip);
        let hd = c.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nh_kv * hd;
        let n_rel = c.n_relative;
        let n_conv = c.shortconv_l_cache;
        let extent = c.rel_extent_for(ip);
        let top_k = c.n_expert_used;
        let n_ff = c.n_ff_exp;
        let layer = &self.model.layers[ip];

        // 0. If `has_messages`, compute `messages_seq[t, 0..4*d]` from `pass_bank_*[vm.pass]`
        if vm.has_messages {
            let bank_len = self.pass_bank_len[vm.pass];
            let loop_w = &self.model.loop_layers[ip - c.core_start];
            let p_bo_off = vm.pass * self.max_seq * d;
            let p_bb_off = vm.pass * self.max_seq * blk_stride;
            for t in 0..seq_len {
                mix_depth_into(
                    &self.pass_bank_blocks
                        [p_bb_off + t * blk_stride..p_bb_off + t * blk_stride + bank_len * d],
                    bank_len,
                    &self.pass_bank_out[p_bo_off + t * d..p_bo_off + (t + 1) * d],
                    &loop_w.msg_query,
                    LOOP_CTRL_COUNT,
                    d,
                    &mut self.mix_states_hat,
                    &mut self.mix_scores,
                    &mut self.messages_seq[t * LOOP_CTRL_COUNT * d..(t + 1) * LOOP_CTRL_COUNT * d],
                );
            }
        }

        self.inp_sa_seq[..seq_len * d].copy_from_slice(&self.x_cur[..seq_len * d]);

        // 1. Attention depth mix + optional cross-pass controller (`Q, K, V`) + RMSNorm
        for t in 0..seq_len {
            let cur_t = &self.x_cur[t * d..(t + 1) * d];
            let blks_t = &self.blocks_cur[t * blk_stride..t * blk_stride + vm.blocks_len_in * d];
            let mix_dst = &mut self.mix_qkv_pre_ctrl[t * 3 * d..(t + 1) * 3 * d];
            if let Some(ref rq) = layer.attn_res_query {
                if swa {
                    mix_depth_into(
                        blks_t,
                        vm.blocks_len_in,
                        cur_t,
                        rq,
                        1,
                        d,
                        &mut self.mix_states_hat,
                        &mut self.mix_scores,
                        &mut mix_dst[..d],
                    );
                    let (first, rest) = mix_dst.split_at_mut(d);
                    rest[..d].copy_from_slice(first);
                    rest[d..2 * d].copy_from_slice(first);
                } else {
                    mix_depth_into(
                        blks_t,
                        vm.blocks_len_in,
                        cur_t,
                        rq,
                        3,
                        d,
                        &mut self.mix_states_hat,
                        &mut self.mix_scores,
                        mix_dst,
                    );
                }
            } else {
                for j in 0..3 {
                    mix_dst[j * d..(j + 1) * d].copy_from_slice(cur_t);
                }
            }

            let mut work_q = mix_dst[..d].to_vec();
            let mut work_k = mix_dst[d..2 * d].to_vec();
            let mut work_v = mix_dst[2 * d..3 * d].to_vec();
            if vm.has_messages {
                let loop_w = &self.model.loop_layers[ip - c.core_start];
                let msg_t =
                    &self.messages_seq[t * LOOP_CTRL_COUNT * d..(t + 1) * LOOP_CTRL_COUNT * d];
                control_inplace(
                    &mut work_q,
                    &msg_t[..d],
                    loop_w,
                    0,
                    d,
                    c.gate_rank,
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                );
                control_inplace(
                    &mut work_k,
                    &msg_t[d..2 * d],
                    loop_w,
                    1,
                    d,
                    c.gate_rank,
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                );
                control_inplace(
                    &mut work_v,
                    &msg_t[2 * d..3 * d],
                    loop_w,
                    2,
                    d,
                    c.gate_rank,
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                );
            }
            self.q_in_pre_norm[t * d..(t + 1) * d].copy_from_slice(&work_q);
            self.k_in_pre_norm[t * d..(t + 1) * d].copy_from_slice(&work_k);
            self.v_in_pre_norm[t * d..(t + 1) * d].copy_from_slice(&work_v);

            if swa {
                let an = layer.attn_norm.as_ref().expect("SWA attn_norm");
                rms_norm(
                    &mut self.q_in_norm[t * d..(t + 1) * d],
                    &work_q,
                    an,
                    c.rms_eps,
                );
                if vm.has_messages {
                    rms_norm(
                        &mut self.k_in_norm[t * d..(t + 1) * d],
                        &work_k,
                        an,
                        c.rms_eps,
                    );
                    rms_norm(
                        &mut self.v_in_norm[t * d..(t + 1) * d],
                        &work_v,
                        an,
                        c.rms_eps,
                    );
                } else {
                    self.k_in_norm[t * d..(t + 1) * d]
                        .copy_from_slice(&self.q_in_norm[t * d..(t + 1) * d]);
                    self.v_in_norm[t * d..(t + 1) * d]
                        .copy_from_slice(&self.q_in_norm[t * d..(t + 1) * d]);
                }
            } else {
                rms_norm(
                    &mut self.q_in_norm[t * d..(t + 1) * d],
                    &work_q,
                    layer.attn_q_inp_norm.as_ref().expect("q_inp_norm"),
                    c.rms_eps,
                );
                rms_norm(
                    &mut self.k_in_norm[t * d..(t + 1) * d],
                    &work_k,
                    layer.attn_k_inp_norm.as_ref().expect("k_inp_norm"),
                    c.rms_eps,
                );
                rms_norm(
                    &mut self.v_in_norm[t * d..(t + 1) * d],
                    &work_v,
                    layer.attn_v_inp_norm.as_ref().expect("v_inp_norm"),
                    c.rms_eps,
                );
            }
        }

        // 2. Self-Attention linear projections
        let q_name = format!("blk.{ip}.attn_q.weight");
        let k_name = format!("blk.{ip}.attn_k.weight");
        let v_name = format!("blk.{ip}.attn_v.weight");
        let r_name = format!("blk.{ip}.attn_rel.weight");
        let s_name = format!("blk.{ip}.attn_sink_proj.weight");
        let g_name = format!("blk.{ip}.attn_gate.weight");
        let o_name = format!("blk.{ip}.attn_output.weight");

        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &q_name,
            &layer.wq,
            &self.bound_lora,
            &self.q_in_norm[..seq_len * d],
            &mut self.q_raw[..seq_len * q_dim],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );
        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &k_name,
            &layer.wk,
            &self.bound_lora,
            &self.k_in_norm[..seq_len * d],
            &mut self.k_raw[..seq_len * kv_dim],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );
        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &v_name,
            &layer.wv,
            &self.bound_lora,
            &self.v_in_norm[..seq_len * d],
            &mut self.v_raw[..seq_len * kv_dim],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );
        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &r_name,
            &layer.attn_rel,
            &self.bound_lora,
            &self.q_in_norm[..seq_len * d],
            &mut self.r_raw[..seq_len * nh * n_rel],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );
        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &s_name,
            &layer.attn_sink_proj,
            &self.bound_lora,
            &self.q_in_norm[..seq_len * d],
            &mut self.sinks_seq[..seq_len * nh],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );
        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &g_name,
            &layer.wqkv_gate,
            &self.bound_lora,
            &self.q_in_norm[..seq_len * d],
            &mut self.gate_seq[..seq_len * q_dim],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );

        if !swa {
            let kp = layer.attn_k_conv_proj.as_ref().expect("k_conv_proj");
            let vp = layer.attn_v_conv_proj.as_ref().expect("v_conv_proj");
            let kp_name = format!("blk.{ip}.attn_k_conv_proj.weight");
            let vp_name = format!("blk.{ip}.attn_v_conv_proj.weight");
            Self::project_linear(
                accel.as_deref_mut(),
                pool,
                kt,
                &kp_name,
                kp,
                &self.bound_lora,
                &self.k_in_norm[..seq_len * d],
                &mut self.k_dyn_seq[..seq_len * n_conv * nh_kv],
                seq_len,
                single_tok,
                &mut self.mv_scratch,
                &mut self.lora_scratch,
            );
            Self::project_linear(
                accel.as_deref_mut(),
                pool,
                kt,
                &vp_name,
                vp,
                &self.bound_lora,
                &self.v_in_norm[..seq_len * d],
                &mut self.v_dyn_seq[..seq_len * n_conv * nh_kv],
                seq_len,
                single_tok,
                &mut self.mv_scratch,
                &mut self.lora_scratch,
            );
        }

        // 3. K & V causal ShortConvs
        shortconv_seq_fwd(
            &self.k_raw[..seq_len * kv_dim],
            &mut self.k_conv_out[..seq_len * kv_dim],
            &layer.attn_k_conv,
            if swa {
                None
            } else {
                Some((&self.k_dyn_seq[..seq_len * n_conv * nh_kv], nh_kv))
            },
            kv_dim,
            n_conv,
            seq_len,
            &self.doc_offs,
        );
        shortconv_seq_fwd(
            &self.v_raw[..seq_len * kv_dim],
            &mut self.v_conv_out[..seq_len * kv_dim],
            &layer.attn_v_conv,
            if swa {
                None
            } else {
                Some((&self.v_dyn_seq[..seq_len * n_conv * nh_kv], nh_kv))
            },
            kv_dim,
            n_conv,
            seq_len,
            &self.doc_offs,
        );

        // 4. Clipping + V unit RMSNorm + tau scaling + F16 KV store
        self.q_clipped[..seq_len * q_dim].copy_from_slice(&self.q_raw[..seq_len * q_dim]);
        self.k_clipped[..seq_len * kv_dim].copy_from_slice(&self.k_conv_out[..seq_len * kv_dim]);
        self.v_normed[..seq_len * kv_dim].copy_from_slice(&self.v_conv_out[..seq_len * kv_dim]);
        self.r_clipped[..seq_len * nh * n_rel].copy_from_slice(&self.r_raw[..seq_len * nh * n_rel]);

        for t in 0..seq_len {
            let local_pos = t - doc_start_for(&self.doc_offs, t);
            let tau = self.tau_for_pos(local_pos);
            let qt = &mut self.q_clipped[t * q_dim..(t + 1) * q_dim];
            let kt_v = &mut self.k_clipped[t * kv_dim..(t + 1) * kv_dim];
            let vt_v = &mut self.v_normed[t * kv_dim..(t + 1) * kv_dim];
            let rt_v = &mut self.r_clipped[t * nh * n_rel..(t + 1) * nh * n_rel];

            clip_heads_inplace(qt, nh, hd, Some(&layer.attn_q_clip), c.qk_clip);
            clip_heads_inplace(kt_v, nh_kv, hd, None, c.qk_clip);
            for h in 0..nh_kv {
                rms_norm_unit_inplace(&mut vt_v[h * hd..(h + 1) * hd], c.rms_eps);
            }
            clip_heads_inplace(rt_v, nh, n_rel, Some(&layer.attn_rel_clip), c.relative_clip);
            if !swa {
                for v in qt.iter_mut() {
                    *v *= tau;
                }
                for v in rt_v.iter_mut() {
                    *v *= tau;
                }
            }
            if !self.exact_f32_kv_gradcheck {
                (kt.f32_to_f16_slice)(kt_v, &mut self.k_f16[t * kv_dim..(t + 1) * kv_dim]);
                (kt.f32_to_f16_slice)(vt_v, &mut self.v_f16[t * kv_dim..(t + 1) * kv_dim]);
            }
        }

        // 5. Relative-bias + zero-sink GQA attention + sigmoid output gate
        let tbl_cols = extent + 1;
        let gqa_ratio = nh / nh_kv;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        self.attn_un_gated[..seq_len * q_dim].fill(0.0);

        for t in 0..seq_len {
            let doc_s = doc_start_for(&self.doc_offs, t);
            let kv_start = if swa {
                (t + 1).saturating_sub(c.n_swa).max(doc_s)
            } else {
                doc_s
            };
            let kv_len = t + 1 - kv_start;
            for h in 0..nh {
                let r_h = &self.r_clipped[(t * nh + h) * n_rel..(t * nh + h + 1) * n_rel];
                let sink_h = self.sinks_seq[t * nh + h];
                let row_out = &mut self.rel_table[h * tbl_cols..(h + 1) * tbl_cols];
                for (dist_d, dst_d) in row_out[..extent].iter_mut().enumerate() {
                    let b_row = &layer.attn_rel_bias[dist_d * n_rel..(dist_d + 1) * n_rel];
                    let mut acc = 0.0f32;
                    for ri in 0..n_rel {
                        acc = r_h[ri].mul_add(b_row[ri], acc);
                    }
                    *dst_d = acc - sink_h;
                }
                row_out[extent] = -sink_h;

                let kvh = h / gqa_ratio;
                let q_h = &self.q_clipped[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                let sc_h = &mut self.attn_scores[..kv_len];
                let mut max_s = 0.0f32;
                for (idx, kv_pos) in (kv_start..=t).enumerate() {
                    let k_off = kv_pos * kv_dim + kvh * hd;
                    let dot = if self.exact_f32_kv_gradcheck {
                        let kc = &self.k_clipped[k_off..k_off + hd];
                        let mut sum = 0.0f32;
                        for (&qi, &ki) in q_h.iter().zip(kc.iter()) {
                            sum = qi.mul_add(ki, sum);
                        }
                        sum
                    } else {
                        (kt.dot_f32_f16)(q_h, &self.k_f16[k_off..k_off + hd])
                    };
                    let rel_b = row_out[(t - kv_pos).min(extent)];
                    let s = dot.mul_add(attn_scale, rel_b);
                    sc_h[idx] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = (-max_s).exp();
                for s in sc_h.iter_mut() {
                    let e = (*s - max_s).exp();
                    *s = e;
                    denom += e;
                }
                let inv_denom = 1.0 / denom;
                let out_h = &mut self.attn_un_gated[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                for (idx, kv_pos) in (kv_start..=t).enumerate() {
                    let p = sc_h[idx] * inv_denom;
                    let v_off = kv_pos * kv_dim + kvh * hd;
                    if self.exact_f32_kv_gradcheck {
                        (kt.axpy_f32)(out_h, p, &self.v_normed[v_off..v_off + hd]);
                    } else {
                        (kt.axpy_f32_f16)(out_h, p, &self.v_f16[v_off..v_off + hd]);
                    }
                }
            }
        }

        for i in 0..(seq_len * q_dim) {
            let sig = 1.0 / (1.0 + (-self.gate_seq[i]).exp());
            self.attn_gated[i] = self.attn_un_gated[i] * sig;
        }

        Self::project_linear(
            accel.as_deref_mut(),
            pool,
            kt,
            &o_name,
            &layer.wo,
            &self.bound_lora,
            &self.attn_gated[..seq_len * q_dim],
            &mut self.wo_raw[..seq_len * d],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );

        shortconv_seq_fwd(
            &self.wo_raw[..seq_len * d],
            &mut self.wo_conv_out[..seq_len * d],
            &layer.attn_post_conv,
            None,
            d,
            n_conv,
            seq_len,
            &self.doc_offs,
        );

        // 6. Block residual stream boundary (`ip % attn_res_block_size == 0`)
        let blocks_after_attn = if ip.is_multiple_of(c.attn_res_block_size) {
            let b_idx = vm.blocks_len_in;
            for t in 0..seq_len {
                let dst = &mut self.blocks_cur
                    [t * blk_stride + b_idx * d..t * blk_stride + (b_idx + 1) * d];
                dst.copy_from_slice(&self.inp_sa_seq[t * d..(t + 1) * d]);
            }
            self.x_cur[..seq_len * d].copy_from_slice(&self.wo_conv_out[..seq_len * d]);
            vm.blocks_len_in + 1
        } else {
            for i in 0..(seq_len * d) {
                self.x_cur[i] = self.inp_sa_seq[i] + self.wo_conv_out[i];
            }
            vm.blocks_len_in
        };
        self.ffn_inp_seq[..seq_len * d].copy_from_slice(&self.x_cur[..seq_len * d]);

        // 7. MoE FFN depth mix + optional `control(FFN)` + `ffn_norm`
        for t in 0..seq_len {
            let blks_t = &self.blocks_cur[t * blk_stride..t * blk_stride + blocks_after_attn * d];
            let cur_t = &self.x_cur[t * d..(t + 1) * d];
            let mix_dst = &mut self.ffn_mix_pre_ctrl[t * d..(t + 1) * d];
            mix_depth_into(
                blks_t,
                blocks_after_attn,
                cur_t,
                &layer.ffn_res_query,
                1,
                d,
                &mut self.mix_states_hat,
                &mut self.mix_scores,
                mix_dst,
            );
            let mut work_f = mix_dst.to_vec();
            if vm.has_messages {
                let loop_w = &self.model.loop_layers[ip - c.core_start];
                let msg_f = &self.messages_seq[(t * LOOP_CTRL_COUNT + LOOP_CTRL_FFN) * d
                    ..(t * LOOP_CTRL_COUNT + LOOP_CTRL_FFN + 1) * d];
                control_inplace(
                    &mut work_f,
                    msg_f,
                    loop_w,
                    LOOP_CTRL_FFN,
                    d,
                    c.gate_rank,
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                );
            }
            self.ffn_pre_norm[t * d..(t + 1) * d].copy_from_slice(&work_f);
            rms_norm(
                &mut self.ffn_norm_seq[t * d..(t + 1) * d],
                &work_f,
                &layer.ffn_norm,
                c.rms_eps,
            );
        }

        // 8. Router + `128-choose-8` `SiTU` Experts + optional Hot-Expert LoRA + Parallel Domain Expert
        let router_name = format!("blk.{ip}.ffn_gate_inp.weight");
        Self::project_linear(
            accel,
            pool,
            kt,
            &router_name,
            &layer.ffn_gate_inp,
            &self.bound_lora,
            &self.ffn_norm_seq[..seq_len * d],
            &mut self.router_logits_seq[..seq_len * c.n_expert],
            seq_len,
            single_tok,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );

        let r_cache_base = visit_idx * self.max_seq * top_k;
        self.moe_raw_seq[..seq_len * d].fill(0.0);
        let gu_scales = layer.ffn_gate_up_exps_scale.as_deref();
        let dn_scales = layer.ffn_down_exps_scale.as_deref();

        for t in 0..seq_len {
            let c_off = r_cache_base + t * top_k;
            if !recompute {
                let rl = &self.router_logits_seq[t * c.n_expert..(t + 1) * c.n_expert];
                for e in 0..c.n_expert {
                    let p = 1.0 / (1.0 + (-rl[e]).exp());
                    self.router_probs[e] = p;
                    self.router_sel[e] = p + layer.exp_probs_b.as_ref().map_or(0.0, |b| b[e]);
                }
                let mut used = [false; 512];
                let mut sum_w = 0.0f32;
                for slot in 0..top_k {
                    let mut best_e = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    for e in 0..c.n_expert {
                        if !used[e] && self.router_sel[e] > best_v {
                            best_v = self.router_sel[e];
                            best_e = e;
                        }
                    }
                    used[best_e] = true;
                    self.visit_top_ids[c_off + slot] = best_e as u16;
                    self.visit_top_weights[c_off + slot] = self.router_probs[best_e];
                    sum_w += self.router_probs[best_e];
                }
                let inv_sum = c.expert_weights_scale / (sum_w + 1e-20);
                for slot in 0..top_k {
                    self.visit_top_weights[c_off + slot] *= inv_sum;
                }
            }
        }

        // Batched expert evaluation grouped by `e_id`, then deterministic `0..top_k` reduction (`0-ULP`!)
        let mut exp_buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c.n_expert];
        for t in 0..seq_len {
            let c_off = r_cache_base + t * top_k;
            for slot in 0..top_k {
                let e_id = self.visit_top_ids[c_off + slot] as usize;
                if e_id < c.n_expert {
                    exp_buckets[e_id].push((t, slot));
                }
            }
        }
        let mut all_slot_outs = vec![0.0f32; seq_len * top_k * d];
        let mut bx = vec![0.0f32; MAX_CPU_BATCH * d];
        let mut bgu = vec![0.0f32; MAX_CPU_BATCH * 2 * n_ff];
        let mut bhid = vec![0.0f32; MAX_CPU_BATCH * n_ff];
        let mut bout = vec![0.0f32; MAX_CPU_BATCH * d];

        for (e_id, pairs) in exp_buckets.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let (gu_name, dn_name) = hot_expert_tensor_names(ip, e_id);
            let s_gu = gu_scales.map_or(1.0, |sc| sc[e_id]);
            let s_dn = dn_scales.map_or(1.0, |sc| sc[e_id]);
            let (gu_dt, gu_bytes, dn_dt, dn_bytes): (DType, &[u8], DType, &[u8]) = match &layer
                .experts
            {
                ExpertLayerStore::InMemory {
                    gate_up,
                    gate_up_dtype,
                    gate_up_expert_bytes,
                    down,
                    down_dtype,
                    down_expert_bytes,
                } => (
                    *gate_up_dtype,
                    &gate_up.as_slice()
                        [e_id * gate_up_expert_bytes..(e_id + 1) * gate_up_expert_bytes],
                    *down_dtype,
                    &down.as_slice()[e_id * down_expert_bytes..(e_id + 1) * down_expert_bytes],
                ),
                ExpertLayerStore::NvmeDirect {
                    gate_up_offset,
                    gate_up_dtype,
                    gate_up_expert_bytes,
                    down_offset,
                    down_dtype,
                    down_expert_bytes,
                } => {
                    let g_eb = *gate_up_expert_bytes;
                    let d_eb = *down_expert_bytes;
                    if self.nvme_stage_ip != ip {
                        self.nvme_stage_ip = ip;
                        self.nvme_stage_loaded.fill(false);
                    }
                    if !self.nvme_stage_loaded[e_id] {
                        let rdr = self
                            .model
                            .direct_reader_ref()
                            .expect("DirectTensorReader required for NvmeDirect training");
                        let gu_raw = rdr
                            .read_into_slot(
                                *gate_up_offset + (e_id * g_eb) as u64,
                                g_eb,
                                &mut self.io_gu_slot,
                            )
                            .expect("O_DIRECT gate_up read failed");
                        self.nvme_stage_gu[e_id * g_eb..(e_id + 1) * g_eb].copy_from_slice(gu_raw);
                        let dn_raw = rdr
                            .read_into_slot(
                                *down_offset + (e_id * d_eb) as u64,
                                d_eb,
                                &mut self.io_dn_slot,
                            )
                            .expect("O_DIRECT down read failed");
                        self.nvme_stage_dn[e_id * d_eb..(e_id + 1) * d_eb].copy_from_slice(dn_raw);
                        self.nvme_stage_loaded[e_id] = true;
                    }
                    (
                        *gate_up_dtype,
                        &self.nvme_stage_gu[e_id * g_eb..(e_id + 1) * g_eb],
                        *down_dtype,
                        &self.nvme_stage_dn[e_id * d_eb..(e_id + 1) * d_eb],
                    )
                }
                ExpertLayerStore::DeviceVram => {
                    panic!("Inkling2Trainer requires host-accessible expert slices")
                }
            };

            let mut off = 0usize;
            while off < pairs.len() {
                let nb = (pairs.len() - off).min(MAX_CPU_BATCH);
                for (bi, &(t, _slot)) in pairs[off..off + nb].iter().enumerate() {
                    bx[bi * d..(bi + 1) * d]
                        .copy_from_slice(&self.ffn_norm_seq[t * d..(t + 1) * d]);
                }
                if nb == 1 {
                    matvec_f32(
                        pool,
                        kt,
                        gu_dt,
                        gu_bytes,
                        &bx[..d],
                        &mut self.mv_scratch,
                        &mut bgu[..2 * n_ff],
                        2 * n_ff,
                        d,
                    );
                } else {
                    matmul_f32(
                        pool,
                        kt,
                        gu_dt,
                        gu_bytes,
                        &bx[..nb * d],
                        &mut self.mv_scratch,
                        &mut bgu[..nb * 2 * n_ff],
                        2 * n_ff,
                        d,
                        nb,
                    );
                }
                if gu_scales.is_some() {
                    for v in &mut bgu[..nb * 2 * n_ff] {
                        *v *= s_gu;
                    }
                }
                self.bound_lora.apply_linear(
                    self.bound_lora.slot_for(&gu_name),
                    pool,
                    kt,
                    &bx[..nb * d],
                    &mut bgu[..nb * 2 * n_ff],
                    nb,
                    &mut self.lora_scratch,
                );
                for bi in 0..nb {
                    let gu_row = &bgu[bi * 2 * n_ff..(bi + 1) * 2 * n_ff];
                    apply_situ_glu(
                        &gu_row[..n_ff],
                        &gu_row[n_ff..2 * n_ff],
                        &mut bhid[bi * n_ff..(bi + 1) * n_ff],
                        c.situ_beta,
                        c.situ_linear_beta,
                    );
                }
                if nb == 1 {
                    matvec_f32(
                        pool,
                        kt,
                        dn_dt,
                        dn_bytes,
                        &bhid[..n_ff],
                        &mut self.mv_scratch,
                        &mut bout[..d],
                        d,
                        n_ff,
                    );
                } else {
                    matmul_f32(
                        pool,
                        kt,
                        dn_dt,
                        dn_bytes,
                        &bhid[..nb * n_ff],
                        &mut self.mv_scratch,
                        &mut bout[..nb * d],
                        d,
                        n_ff,
                        nb,
                    );
                }
                if dn_scales.is_some() {
                    for v in &mut bout[..nb * d] {
                        *v *= s_dn;
                    }
                }
                self.bound_lora.apply_linear(
                    self.bound_lora.slot_for(&dn_name),
                    pool,
                    kt,
                    &bhid[..nb * n_ff],
                    &mut bout[..nb * d],
                    nb,
                    &mut self.lora_scratch,
                );
                for (bi, &(t, slot)) in pairs[off..off + nb].iter().enumerate() {
                    let dst_off = (t * top_k + slot) * d;
                    all_slot_outs[dst_off..dst_off + d]
                        .copy_from_slice(&bout[bi * d..(bi + 1) * d]);
                }
                off += nb;
            }
        }

        for t in 0..seq_len {
            let c_off = r_cache_base + t * top_k;
            let out_t = &mut self.moe_raw_seq[t * d..(t + 1) * d];
            for slot in 0..top_k {
                let w_e = self.visit_top_weights[c_off + slot];
                let src_off = (t * top_k + slot) * d;
                for (m, &o) in out_t.iter_mut().zip(&all_slot_outs[src_off..src_off + d]) {
                    *m += w_e * o;
                }
            }
        }

        // Parallel Domain Expert (`blk.{ip}.ffn_parallel.weight`), if present in active adapter
        let par_name = parallel_expert_tensor_name(ip);
        if let Some(ref ad) = self.active_adapter
            && let Some(par_pair) = ad.pairs.get(&par_name)
        {
            apply_parallel_expert_fwd(
                par_pair,
                ad.alpha,
                1.0,
                pool,
                kt,
                &self.ffn_norm_seq[..seq_len * d],
                &mut self.moe_raw_seq[..seq_len * d],
                seq_len,
            );
        }

        shortconv_seq_fwd(
            &self.moe_raw_seq[..seq_len * d],
            &mut self.moe_conv_out[..seq_len * d],
            &layer.ffn_post_conv,
            None,
            d,
            n_conv,
            seq_len,
            &self.doc_offs,
        );

        for i in 0..(seq_len * d) {
            self.x_cur[i] = self.ffn_inp_seq[i] + self.moe_conv_out[i];
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    fn eval_single_expert_fwd(
        model: &Inkling2Model<'_>,
        ip: usize,
        e_id: usize,
        xt: &[f32],
        pool: &ThreadPool,
        kt: &KernelTable,
        bound_lora: &BoundLora,
        mv_scratch: &mut MatvecScratch,
        lora_scratch: &mut LoraScratch,
        io_gu_slot: &mut tm_gguf::PageAlignedSlot,
        io_dn_slot: &mut tm_gguf::PageAlignedSlot,
        nvme_stage_ip: &mut usize,
        nvme_stage_loaded: &mut [bool],
        nvme_stage_gu: &mut [u8],
        nvme_stage_dn: &mut [u8],
        gu_out: &mut [f32],
        hid_out: &mut [f32],
        dn_out: &mut [f32],
        gu_scales: Option<&[f32]>,
        dn_scales: Option<&[f32]>,
        beta: f32,
        lb: f32,
    ) -> (DType, DType) {
        let d = model.cfg.n_embd;
        let n_ff = model.cfg.n_ff_exp;
        let (gu_dt, dn_dt) = match &model.layers[ip].experts {
            ExpertLayerStore::InMemory {
                gate_up,
                gate_up_dtype,
                gate_up_expert_bytes,
                down,
                down_dtype,
                down_expert_bytes,
            } => {
                let gu_s = &gate_up.as_slice()
                    [e_id * gate_up_expert_bytes..(e_id + 1) * gate_up_expert_bytes];
                let dn_s =
                    &down.as_slice()[e_id * down_expert_bytes..(e_id + 1) * down_expert_bytes];
                matvec_f32(
                    pool,
                    kt,
                    *gate_up_dtype,
                    gu_s,
                    xt,
                    mv_scratch,
                    gu_out,
                    2 * n_ff,
                    d,
                );
                if let Some(sc) = gu_scales {
                    let s_e = sc[e_id];
                    for v in gu_out.iter_mut() {
                        *v *= s_e;
                    }
                }
                let (gu_name, dn_name) = hot_expert_tensor_names(ip, e_id);
                bound_lora.apply_linear(
                    bound_lora.slot_for(&gu_name),
                    pool,
                    kt,
                    xt,
                    gu_out,
                    1,
                    lora_scratch,
                );
                apply_situ_glu(&gu_out[..n_ff], &gu_out[n_ff..2 * n_ff], hid_out, beta, lb);
                matvec_f32(
                    pool,
                    kt,
                    *down_dtype,
                    dn_s,
                    hid_out,
                    mv_scratch,
                    dn_out,
                    d,
                    n_ff,
                );
                if let Some(sc) = dn_scales {
                    let s_e = sc[e_id];
                    for v in dn_out.iter_mut() {
                        *v *= s_e;
                    }
                }
                bound_lora.apply_linear(
                    bound_lora.slot_for(&dn_name),
                    pool,
                    kt,
                    hid_out,
                    dn_out,
                    1,
                    lora_scratch,
                );
                (*gate_up_dtype, *down_dtype)
            }
            ExpertLayerStore::NvmeDirect {
                gate_up_offset,
                gate_up_dtype,
                gate_up_expert_bytes,
                down_offset,
                down_dtype,
                down_expert_bytes,
            } => {
                let g_eb = *gate_up_expert_bytes;
                let d_eb = *down_expert_bytes;
                if *nvme_stage_ip != ip {
                    *nvme_stage_ip = ip;
                    nvme_stage_loaded.fill(false);
                }
                if !nvme_stage_loaded[e_id] {
                    let rdr = model
                        .direct_reader_ref()
                        .expect("DirectTensorReader required for NvmeDirect training");
                    let gu_off = *gate_up_offset + (e_id * g_eb) as u64;
                    let gu_raw = rdr
                        .read_into_slot(gu_off, g_eb, io_gu_slot)
                        .expect("O_DIRECT gate_up read failed");
                    nvme_stage_gu[e_id * g_eb..(e_id + 1) * g_eb].copy_from_slice(gu_raw);
                    let dn_off = *down_offset + (e_id * d_eb) as u64;
                    let dn_raw = rdr
                        .read_into_slot(dn_off, d_eb, io_dn_slot)
                        .expect("O_DIRECT down read failed");
                    nvme_stage_dn[e_id * d_eb..(e_id + 1) * d_eb].copy_from_slice(dn_raw);
                    nvme_stage_loaded[e_id] = true;
                }
                let gu_b = &nvme_stage_gu[e_id * g_eb..(e_id + 1) * g_eb];
                let dn_b = &nvme_stage_dn[e_id * d_eb..(e_id + 1) * d_eb];
                matvec_f32(
                    pool,
                    kt,
                    *gate_up_dtype,
                    gu_b,
                    xt,
                    mv_scratch,
                    gu_out,
                    2 * n_ff,
                    d,
                );
                if let Some(sc) = gu_scales {
                    let s_e = sc[e_id];
                    for v in gu_out.iter_mut() {
                        *v *= s_e;
                    }
                }
                let (gu_name, dn_name) = hot_expert_tensor_names(ip, e_id);
                bound_lora.apply_linear(
                    bound_lora.slot_for(&gu_name),
                    pool,
                    kt,
                    xt,
                    gu_out,
                    1,
                    lora_scratch,
                );
                apply_situ_glu(&gu_out[..n_ff], &gu_out[n_ff..2 * n_ff], hid_out, beta, lb);
                matvec_f32(
                    pool,
                    kt,
                    *down_dtype,
                    dn_b,
                    hid_out,
                    mv_scratch,
                    dn_out,
                    d,
                    n_ff,
                );
                if let Some(sc) = dn_scales {
                    let s_e = sc[e_id];
                    for v in dn_out.iter_mut() {
                        *v *= s_e;
                    }
                }
                bound_lora.apply_linear(
                    bound_lora.slot_for(&dn_name),
                    pool,
                    kt,
                    hid_out,
                    dn_out,
                    1,
                    lora_scratch,
                );
                (*gate_up_dtype, *down_dtype)
            }
            ExpertLayerStore::DeviceVram => {
                panic!("Inkling2Trainer requires host-accessible expert slices")
            }
        };
        (gu_dt, dn_dt)
    }

    fn run_full_forward(
        &mut self,
        mut accel: Option<&mut (dyn LinearAccel + '_)>,
        pool: &ThreadPool,
        kt: &KernelTable,
        token_ids: &[u32],
        single_tok: bool,
    ) {
        let c = &self.model.cfg;
        let d = c.n_embd;
        let seq_len = token_ids.len();
        let max_blocks = c.max_depth_blocks();
        let blk_stride = max_blocks * d;

        let slot_emb = self.bound_lora.slot_for("token_embd.weight");
        for (t, &tok) in token_ids.iter().enumerate() {
            decode_embedding_row(
                self.model.token_embd.dtype,
                self.model.token_embd.bytes(),
                d,
                tok as usize,
                &mut self.tmp_embd[..d],
            );
            self.bound_lora
                .apply_embed_row(slot_emb, kt, tok as usize, &mut self.tmp_embd[..d]);
            rms_norm(
                &mut self.x_cur[t * d..(t + 1) * d],
                &self.tmp_embd[..d],
                &self.model.token_embd_norm,
                c.rms_eps,
            );
        }
        self.blocks_cur[..seq_len * blk_stride].fill(0.0);

        let save_visit_ckpt = |this: &mut Self, v_idx: usize| {
            let c_off = v_idx * this.max_seq * d;
            this.visit_cur_ckpts[c_off..c_off + seq_len * d]
                .copy_from_slice(&this.x_cur[..seq_len * d]);
            let b_off = v_idx * this.max_seq * blk_stride;
            this.visit_blocks_ckpts[b_off..b_off + seq_len * blk_stride]
                .copy_from_slice(&this.blocks_cur[..seq_len * blk_stride]);
        };

        if !c.is_looped() {
            for v_idx in 0..c.n_layers_phys {
                save_visit_ckpt(self, v_idx);
                self.run_visit_forward(
                    accel.as_deref_mut(),
                    pool,
                    kt,
                    v_idx,
                    seq_len,
                    single_tok,
                    false,
                );
            }
            return;
        }

        let cs = c.core_start;
        let ce = c.core_end;
        let mut v_idx = 0usize;
        for _ip in 0..cs {
            save_visit_ckpt(self, v_idx);
            self.run_visit_forward(
                accel.as_deref_mut(),
                pool,
                kt,
                v_idx,
                seq_len,
                single_tok,
                false,
            );
            v_idx += 1;
        }

        let p_blks = self.visit_schedule[v_idx].blocks_len_in;
        self.prelude_blocks_len = p_blks;
        self.prelude_cur[..seq_len * d].copy_from_slice(&self.x_cur[..seq_len * d]);
        self.prelude_blocks[..seq_len * blk_stride]
            .copy_from_slice(&self.blocks_cur[..seq_len * blk_stride]);

        let mut end_blocks_len = p_blks;
        for pass in 0..c.n_passes {
            if pass > 0 {
                let bank_start = p_blks + 1;
                let bank_len = end_blocks_len.saturating_sub(bank_start);
                self.pass_bank_len[pass] = bank_len;
                let bo_off = pass * self.max_seq * d;
                self.pass_bank_out[bo_off..bo_off + seq_len * d]
                    .copy_from_slice(&self.x_cur[..seq_len * d]);
                let bb_off = pass * self.max_seq * blk_stride;
                for t in 0..seq_len {
                    if bank_len > 0 {
                        let src = &self.blocks_cur[t * blk_stride + bank_start * d
                            ..t * blk_stride + (bank_start + bank_len) * d];
                        self.pass_bank_blocks
                            [bb_off + t * blk_stride..bb_off + t * blk_stride + bank_len * d]
                            .copy_from_slice(src);
                    }
                }
                self.x_cur[..seq_len * d].copy_from_slice(&self.prelude_cur[..seq_len * d]);
                self.blocks_cur[..seq_len * blk_stride]
                    .copy_from_slice(&self.prelude_blocks[..seq_len * blk_stride]);
            }

            let mut cur_blks = p_blks;
            for ip in cs..ce {
                save_visit_ckpt(self, v_idx);
                self.run_visit_forward(
                    accel.as_deref_mut(),
                    pool,
                    kt,
                    v_idx,
                    seq_len,
                    single_tok,
                    false,
                );
                if ip.is_multiple_of(c.attn_res_block_size) {
                    cur_blks += 1;
                }
                v_idx += 1;
            }
            end_blocks_len = cur_blks;
        }

        for _ip in ce..c.n_layers_phys {
            save_visit_ckpt(self, v_idx);
            self.run_visit_forward(
                accel.as_deref_mut(),
                pool,
                kt,
                v_idx,
                seq_len,
                single_tok,
                false,
            );
            v_idx += 1;
        }
        debug_assert_eq!(v_idx, c.n_layers);
    }

    fn total_final_blocks_len(&self) -> usize {
        let c = &self.model.cfg;
        if let Some(last) = self.visit_schedule.last() {
            last.blocks_len_in + usize::from(last.ip.is_multiple_of(c.attn_res_block_size))
        } else {
            0
        }
    }

    /// **0-ULP Bit-Exact Training Forward Gate**: evaluates `token_ids` and writes final-token logits.
    pub fn forward_last_logits(
        &mut self,
        pool: &ThreadPool,
        adapter: Option<&LoraAdapter>,
        token_ids: &[u32],
        out_last_logits: &mut [f32],
    ) {
        let c = &self.model.cfg;
        assert!(!token_ids.is_empty() && token_ids.len() <= self.max_seq);
        assert_eq!(out_last_logits.len(), c.vocab_size);
        self.sync_adapter(adapter);
        let kt = active_kernels();
        let d = c.n_embd;
        let n_tok = token_ids.len();
        let single_tok = n_tok == 1;
        self.run_full_forward(None, pool, kt, token_ids, single_tok);

        let final_blks = self.total_final_blocks_len();
        let blk_stride = c.max_depth_blocks() * d;
        let last = n_tok - 1;
        mix_depth_into(
            &self.blocks_cur[last * blk_stride..last * blk_stride + final_blks * d],
            final_blks,
            &self.x_cur[last * d..(last + 1) * d],
            &self.model.output_res_query,
            1,
            d,
            &mut self.mix_states_hat,
            &mut self.mix_scores,
            &mut self.tmp_embd[..d],
        );
        rms_norm(
            &mut self.tmp_embd2[..d],
            &self.tmp_embd[..d],
            &self.model.output_norm,
            c.rms_eps,
        );
        let out_v = view_mat("output.weight", &self.model.output);
        linear_fwd_with_accel(
            None,
            pool,
            kt,
            &out_v,
            &self.bound_lora,
            self.bound_lora.slot_for("output.weight"),
            &self.tmp_embd2[..d],
            &mut self.ce_logits_pad[..c.vocab_padded],
            1,
            true,
            &mut self.mv_scratch,
            &mut self.lora_scratch,
        );
        out_last_logits.copy_from_slice(&self.ce_logits_pad[..c.vocab_size]);
        if let Some(cap) = c.final_logit_softcapping {
            softcap_inplace_parallel(pool, out_last_logits, cap);
        }
    }

    /// Evaluates `(loss_sum_f64, supervised_tokens)` without gradient computation (`tinymodel eval`).
    pub fn forward_loss_sum_with_accel(
        &mut self,
        pool: &ThreadPool,
        loras: Option<&LoraSet>,
        token_ids: &[u32],
        loss_mask: &[u8],
        mut accel: Option<&mut (dyn LinearAccel + '_)>,
    ) -> (f64, usize) {
        let c = &self.model.cfg;
        let d = c.n_embd;
        let vp = c.vocab_padded;
        let vu = c.vocab_size;
        assert_eq!(token_ids.len(), loss_mask.len());
        if token_ids.len() < 2 {
            return (0.0, 0);
        }
        let seq_len = token_ids.len() - 1;
        self.ce_pos.clear();
        for t in 0..seq_len {
            if loss_mask[t + 1] != 0 {
                self.ce_pos.push((t, token_ids[t + 1]));
            }
        }
        let n_valid = self.ce_pos.len();
        if n_valid == 0 {
            return (0.0, 0);
        }
        self.sync_lora_set(loras);
        let kt = active_kernels();
        self.run_full_forward(accel.as_deref_mut(), pool, kt, &token_ids[..seq_len], false);

        let final_blks = self.total_final_blocks_len();
        let blk_stride = c.max_depth_blocks() * d;
        let out_v = view_mat("output.weight", &self.model.output);
        let slot_out = self.bound_lora.slot_for("output.weight");
        let mut loss_sum = 0.0f64;

        let mut c0 = 0usize;
        while c0 < n_valid {
            let b = (n_valid - c0).min(CE_CHUNK_TOKENS);
            for k in 0..b {
                let t = self.ce_pos[c0 + k].0;
                mix_depth_into(
                    &self.blocks_cur[t * blk_stride..t * blk_stride + final_blks * d],
                    final_blks,
                    &self.x_cur[t * d..(t + 1) * d],
                    &self.model.output_res_query,
                    1,
                    d,
                    &mut self.mix_states_hat,
                    &mut self.mix_scores,
                    &mut self.ce_x_sub[k * d..(k + 1) * d],
                );
                rms_norm(
                    &mut self.ce_x_norm[k * d..(k + 1) * d],
                    &self.ce_x_sub[k * d..(k + 1) * d],
                    &self.model.output_norm,
                    c.rms_eps,
                );
            }
            linear_fwd_with_accel(
                accel.as_deref_mut(),
                pool,
                kt,
                &out_v,
                &self.bound_lora,
                slot_out,
                &self.ce_x_norm[..b * d],
                &mut self.ce_logits_pad[..b * vp],
                b,
                false,
                &mut self.mv_scratch,
                &mut self.lora_scratch,
            );
            for k in 0..b {
                let target = self.ce_pos[c0 + k].1 as usize;
                let row = &mut self.ce_logits_pad[k * vp..k * vp + vu];
                if let Some(cap) = c.final_logit_softcapping {
                    softcap_inplace_parallel(pool, row, cap);
                }
                let mut max_l = f32::NEG_INFINITY;
                for &lv in row.iter() {
                    if lv > max_l {
                        max_l = lv;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &lv in row.iter() {
                    sum_exp += ((lv - max_l) as f64).exp();
                }
                let log_z = (max_l as f64) + sum_exp.ln();
                loss_sum += log_z - (row[target] as f64);
            }
            c0 += b;
        }
        (loss_sum, n_valid)
    }

    /// Runs one forward + exact checkpointed reverse-mode backward microbatch step,
    /// accumulating parameter gradients into `grads` and returning mean supervised token loss.
    pub fn forward_backward_accum_with_accel(
        &mut self,
        pool: &ThreadPool,
        adapter: &LoraAdapter,
        grads: &mut LoraGradStore,
        token_ids: &[u32],
        loss_mask: &[u8],
        grad_scale: f32,
        mut accel: Option<&mut (dyn LinearAccel + '_)>,
    ) -> Result<(f32, usize), TrainError> {
        let c = &self.model.cfg;
        let d = c.n_embd;
        let vp = c.vocab_padded;
        let vu = c.vocab_size;
        let max_blocks = c.max_depth_blocks();
        let blk_stride = max_blocks * d;

        if token_ids.len() != loss_mask.len() || token_ids.len() < 2 {
            return Ok((0.0, 0));
        }
        let seq_len = token_ids.len() - 1;
        if seq_len > self.max_seq {
            return Err(TrainError::InvalidConfig(format!(
                "sequence length {seq_len} exceeds Inkling2Trainer max_seq {}",
                self.max_seq
            )));
        }
        self.ce_pos.clear();
        for t in 0..seq_len {
            if loss_mask[t + 1] != 0 {
                self.ce_pos.push((t, token_ids[t + 1]));
            }
        }
        let n_valid = self.ce_pos.len();
        if n_valid == 0 {
            return Ok((0.0, 0));
        }

        self.sync_adapter(Some(adapter));
        let kt = active_kernels();

        // 1. Checkpointed forward pass (`0..n_layers` visits)
        self.run_full_forward(accel.as_deref_mut(), pool, kt, &token_ids[..seq_len], false);

        // 2. Masked Chunked Cross-Entropy + `output_norm` + `output_res_query` depth-mix backward
        self.d_cur[..seq_len * d].fill(0.0);
        self.d_blocks[..seq_len * blk_stride].fill(0.0);
        let final_blks = self.total_final_blocks_len();
        let out_v = view_mat("output.weight", &self.model.output);
        let slot_out = self.bound_lora.slot_for("output.weight");
        let inv_valid = (grad_scale as f64) / (n_valid as f64);
        let mut loss_sum = 0.0f64;

        let mut c0 = 0usize;
        while c0 < n_valid {
            let b = (n_valid - c0).min(CE_CHUNK_TOKENS);
            for k in 0..b {
                let t = self.ce_pos[c0 + k].0;
                mix_depth_into(
                    &self.blocks_cur[t * blk_stride..t * blk_stride + final_blks * d],
                    final_blks,
                    &self.x_cur[t * d..(t + 1) * d],
                    &self.model.output_res_query,
                    1,
                    d,
                    &mut self.mix_states_hat,
                    &mut self.mix_scores,
                    &mut self.ce_x_sub[k * d..(k + 1) * d],
                );
                rms_norm(
                    &mut self.ce_x_norm[k * d..(k + 1) * d],
                    &self.ce_x_sub[k * d..(k + 1) * d],
                    &self.model.output_norm,
                    c.rms_eps,
                );
            }

            linear_fwd_with_accel(
                accel.as_deref_mut(),
                pool,
                kt,
                &out_v,
                &self.bound_lora,
                slot_out,
                &self.ce_x_norm[..b * d],
                &mut self.ce_logits_pad[..b * vp],
                b,
                false,
                &mut self.mv_scratch,
                &mut self.lora_scratch,
            );

            for k in 0..b {
                let target = self.ce_pos[c0 + k].1 as usize;
                let full_row = &mut self.ce_logits_pad[k * vp..(k + 1) * vp];
                if let Some(cap) = c.final_logit_softcapping {
                    softcap_inplace_parallel(pool, &mut full_row[..vu], cap);
                }
                let mut max_l = f32::NEG_INFINITY;
                for &lv in full_row[..vu].iter() {
                    if lv > max_l {
                        max_l = lv;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &lv in full_row[..vu].iter() {
                    sum_exp += ((lv - max_l) as f64).exp();
                }
                let log_z = (max_l as f64) + sum_exp.ln();
                loss_sum += log_z - (full_row[target] as f64);

                if let Some(cap) = c.final_logit_softcapping {
                    let inv_cap = 1.0 / (cap as f64);
                    for (vi, lv) in full_row[..vu].iter_mut().enumerate() {
                        let capped = *lv as f64;
                        let p = (capped - log_z).exp();
                        let dl = (p - if vi == target { 1.0 } else { 0.0 }) * inv_valid;
                        let tv = capped * inv_cap;
                        *lv = (dl * (1.0 - tv * tv)) as f32;
                    }
                } else {
                    for (vi, lv) in full_row[..vu].iter_mut().enumerate() {
                        let p = ((*lv as f64) - log_z).exp();
                        let dl = (p - if vi == target { 1.0 } else { 0.0 }) * inv_valid;
                        *lv = dl as f32;
                    }
                }
                full_row[vu..vp].fill(0.0);
            }

            linear_bwd_with_accel(
                accel.as_deref_mut(),
                pool,
                kt,
                &out_v,
                adapter,
                grads,
                &self.ce_x_norm[..b * d],
                &self.ce_logits_pad[..b * vp],
                &mut self.ce_dx_norm[..b * d],
                b,
                false,
                &mut self.lora_h,
                &mut self.lora_dh,
                &mut self.lora_bt,
            );

            for k in 0..b {
                let t = self.ce_pos[c0 + k].0;
                rms_norm_bwd_f32(
                    &mut self.tmp_embd[..d],
                    None,
                    &self.ce_x_sub[k * d..(k + 1) * d],
                    &self.model.output_norm,
                    &self.ce_dx_norm[k * d..(k + 1) * d],
                    c.rms_eps,
                );
                mix_depth_bwd_accum(
                    &self.blocks_cur[t * blk_stride..t * blk_stride + final_blks * d],
                    final_blks,
                    &self.x_cur[t * d..(t + 1) * d],
                    &self.model.output_res_query,
                    1,
                    d,
                    &self.tmp_embd[..d],
                    &mut self.d_blocks[t * blk_stride..t * blk_stride + final_blks * d],
                    &mut self.d_cur[t * d..(t + 1) * d],
                    &mut self.mix_states_hat,
                    &mut self.d_mix_states_hat,
                    &mut self.mix_scores,
                    &mut self.tmp_embd2[..d],
                );
            }
            c0 += b;
        }

        // 3. Reverse DAG traversal across visits (`c.n_layers - 1 ..= 0`)
        if !c.is_looped() {
            for v_idx in (0..c.n_layers_phys).rev() {
                self.backward_single_visit(
                    accel.as_deref_mut(),
                    pool,
                    kt,
                    adapter,
                    grads,
                    v_idx,
                    seq_len,
                );
            }
        } else {
            let cs = c.core_start;
            let ce = c.core_end;
            let core_len = ce - cs;
            let coda_start_visit = cs + c.n_passes * core_len;

            // 3a. Coda (`ce .. n_layers_phys`)
            for v_idx in (coda_start_visit..c.n_layers).rev() {
                self.backward_single_visit(
                    accel.as_deref_mut(),
                    pool,
                    kt,
                    adapter,
                    grads,
                    v_idx,
                    seq_len,
                );
            }

            // 3b. Looped core passes (`pass = n_passes - 1 ..= 0`)
            self.d_prelude_cur[..seq_len * d].fill(0.0);
            self.d_prelude_blocks[..seq_len * blk_stride].fill(0.0);
            let p_blks = self.prelude_blocks_len;

            for pass in (0..c.n_passes).rev() {
                self.d_bank_out[..seq_len * d].fill(0.0);
                self.d_bank_blocks[..seq_len * blk_stride].fill(0.0);

                let pass_v_start = cs + pass * core_len;
                let pass_v_end = pass_v_start + core_len;
                for v_idx in (pass_v_start..pass_v_end).rev() {
                    self.backward_single_visit(
                        accel.as_deref_mut(),
                        pool,
                        kt,
                        adapter,
                        grads,
                        v_idx,
                        seq_len,
                    );
                }

                // At start of `pass`, `cur` was reset to `prelude_cur` and `blocks[0..p_blks]` to `prelude_blocks`!
                for i in 0..(seq_len * d) {
                    self.d_prelude_cur[i] += self.d_cur[i];
                }
                for t in 0..seq_len {
                    let dst =
                        &mut self.d_prelude_blocks[t * blk_stride..t * blk_stride + p_blks * d];
                    let src = &self.d_blocks[t * blk_stride..t * blk_stride + p_blks * d];
                    for (a, &b) in dst.iter_mut().zip(src.iter()) {
                        *a += b;
                    }
                }

                // If `pass > 0`, the end state of `pass - 1` ONLY fed `bank_out[pass]` and `bank_blocks[pass]`!
                if pass > 0 {
                    let bank_len = self.pass_bank_len[pass];
                    let bank_start = p_blks + 1;
                    self.d_cur[..seq_len * d].copy_from_slice(&self.d_bank_out[..seq_len * d]);
                    self.d_blocks[..seq_len * blk_stride].fill(0.0);
                    if bank_len > 0 {
                        for t in 0..seq_len {
                            let dst = &mut self.d_blocks[t * blk_stride + bank_start * d
                                ..t * blk_stride + (bank_start + bank_len) * d];
                            let src =
                                &self.d_bank_blocks[t * blk_stride..t * blk_stride + bank_len * d];
                            dst.copy_from_slice(src);
                        }
                    }
                }
            }

            // Restore accumulated prelude gradients before traversing prelude `0..cs`
            self.d_cur[..seq_len * d].copy_from_slice(&self.d_prelude_cur[..seq_len * d]);
            self.d_blocks[..seq_len * blk_stride]
                .copy_from_slice(&self.d_prelude_blocks[..seq_len * blk_stride]);

            for v_idx in (0..cs).rev() {
                self.backward_single_visit(
                    accel.as_deref_mut(),
                    pool,
                    kt,
                    adapter,
                    grads,
                    v_idx,
                    seq_len,
                );
            }
        }

        // 4. Optional `token_embd.weight` LoRA backward through `token_embd_norm`
        if adapter.pairs.contains_key("token_embd.weight") {
            let slot_emb = self.bound_lora.slot_for("token_embd.weight");
            for (t, &tok) in token_ids[..seq_len].iter().enumerate() {
                decode_embedding_row(
                    self.model.token_embd.dtype,
                    self.model.token_embd.bytes(),
                    d,
                    tok as usize,
                    &mut self.tmp_embd[..d],
                );
                self.bound_lora.apply_embed_row(
                    slot_emb,
                    kt,
                    tok as usize,
                    &mut self.tmp_embd[..d],
                );
                rms_norm_bwd_f32(
                    &mut self.tmp_embd2[..d],
                    None,
                    &self.tmp_embd[..d],
                    &self.model.token_embd_norm,
                    &self.d_cur[t * d..(t + 1) * d],
                    c.rms_eps,
                );
                self.d_cur[t * d..(t + 1) * d].copy_from_slice(&self.tmp_embd2[..d]);
            }
            embed_lora_backward(
                "token_embd.weight",
                adapter,
                grads,
                &token_ids[..seq_len],
                &self.d_cur[..seq_len * d],
                d,
                1.0,
            );
        }

        Ok(((loss_sum / (n_valid as f64)) as f32, n_valid))
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_single_visit(
        &mut self,
        mut accel: Option<&mut (dyn LinearAccel + '_)>,
        pool: &ThreadPool,
        kt: &KernelTable,
        adapter: &LoraAdapter,
        grads: &mut LoraGradStore,
        visit_idx: usize,
        seq_len: usize,
    ) {
        let vm = self.visit_schedule[visit_idx];
        let ip = vm.ip;
        let c = &self.model.cfg;
        let d = c.n_embd;
        let max_blocks = c.max_depth_blocks();
        let blk_stride = max_blocks * d;
        let swa = c.is_swa[ip];
        let nh = c.n_head(ip);
        let nh_kv = c.n_head_kv(ip);
        let hd = c.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nh_kv * hd;
        let n_rel = c.n_relative;
        let n_conv = c.shortconv_l_cache;
        let extent = c.rel_extent_for(ip);
        let top_k = c.n_expert_used;
        let n_ff = c.n_ff_exp;

        // 1. Load visit checkpoint (`x_cur`, `blocks_cur`) and deterministically recompute visit forward
        let c_off = visit_idx * self.max_seq * d;
        self.x_cur[..seq_len * d]
            .copy_from_slice(&self.visit_cur_ckpts[c_off..c_off + seq_len * d]);
        let b_off = visit_idx * self.max_seq * blk_stride;
        self.blocks_cur[..seq_len * blk_stride]
            .copy_from_slice(&self.visit_blocks_ckpts[b_off..b_off + seq_len * blk_stride]);

        self.run_visit_forward(
            accel.as_deref_mut(),
            pool,
            kt,
            visit_idx,
            seq_len,
            false,
            true,
        );

        let layer = &self.model.layers[ip];
        if vm.has_messages {
            self.d_messages_seq[..seq_len * LOOP_CTRL_COUNT * d].fill(0.0);
        }

        // 2. MoE FFN post-conv backward (`cur = ffn_inp + moe_conv_out`)
        shortconv_seq_bwd(
            &self.moe_raw_seq[..seq_len * d],
            &self.d_cur[..seq_len * d],
            &mut self.d_moe_raw[..seq_len * d],
            &layer.ffn_post_conv,
            None,
            d,
            n_conv,
            seq_len,
            &self.doc_offs,
        );
        // `d_cur` already carries `d_ffn_inp` from residual `ffn_inp + moe_conv_out`!

        // 3. Parallel Domain Expert + Hot/Frozen Routed Experts + Router backward -> `d_ffn_norm`
        self.d_ffn_norm[..seq_len * d].fill(0.0);
        let par_name = parallel_expert_tensor_name(ip);
        if adapter.pairs.contains_key(&par_name) {
            backward_parallel_expert(
                &par_name,
                adapter,
                grads,
                pool,
                kt,
                &self.ffn_norm_seq[..seq_len * d],
                &self.d_moe_raw[..seq_len * d],
                &mut self.d_ffn_norm[..seq_len * d],
                seq_len,
                &mut self.lora_h,
                &mut self.lora_z,
                &mut self.lora_dh,
                &mut self.lora_bt,
            );
        }

        self.d_router_logits[..seq_len * c.n_expert].fill(0.0);
        let r_cache_base = visit_idx * self.max_seq * top_k;
        let gu_scales = layer.ffn_gate_up_exps_scale.as_deref();
        let dn_scales = layer.ffn_down_exps_scale.as_deref();

        // Group `(token, slot)` pairs by expert `e_id` so each expert matrix is dequantized
        // AT MOST ONCE per `MAX_CPU_BATCH` chunk instead of `seq_len * top_k` separate times!
        let mut exp_buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c.n_expert];
        for t in 0..seq_len {
            let c_off = r_cache_base + t * top_k;
            for slot in 0..top_k {
                let e_id = self.visit_top_ids[c_off + slot] as usize;
                if e_id < c.n_expert {
                    exp_buckets[e_id].push((t, slot));
                }
            }
        }

        let mut d_top_w_all = vec![0.0f64; seq_len * top_k];
        let mut bx = vec![0.0f32; MAX_CPU_BATCH * d];
        let mut bgu = vec![0.0f32; MAX_CPU_BATCH * 2 * n_ff];
        let mut bhid = vec![0.0f32; MAX_CPU_BATCH * n_ff];
        let mut bout = vec![0.0f32; MAX_CPU_BATCH * d];
        let mut bdy = vec![0.0f32; MAX_CPU_BATCH * d];
        let mut bdy_sc = vec![0.0f32; MAX_CPU_BATCH * d];
        let mut bd_hid = vec![0.0f32; MAX_CPU_BATCH * n_ff];
        let mut bd_gate = vec![0.0f32; MAX_CPU_BATCH * n_ff];
        let mut bd_up = vec![0.0f32; MAX_CPU_BATCH * n_ff];
        let mut bd_gu = vec![0.0f32; MAX_CPU_BATCH * 2 * n_ff];
        let mut bdx = vec![0.0f32; MAX_CPU_BATCH * d];

        for (e_id, pairs) in exp_buckets.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let (gu_name, dn_name) = hot_expert_tensor_names(ip, e_id);
            let s_gu = gu_scales.map_or(1.0, |sc| sc[e_id]);
            let s_dn = dn_scales.map_or(1.0, |sc| sc[e_id]);

            let (gu_dt, gu_bytes, dn_dt, dn_bytes): (DType, &[u8], DType, &[u8]) = match &layer
                .experts
            {
                ExpertLayerStore::InMemory {
                    gate_up,
                    gate_up_dtype,
                    gate_up_expert_bytes,
                    down,
                    down_dtype,
                    down_expert_bytes,
                } => (
                    *gate_up_dtype,
                    &gate_up.as_slice()
                        [e_id * gate_up_expert_bytes..(e_id + 1) * gate_up_expert_bytes],
                    *down_dtype,
                    &down.as_slice()[e_id * down_expert_bytes..(e_id + 1) * down_expert_bytes],
                ),
                ExpertLayerStore::NvmeDirect {
                    gate_up_offset,
                    gate_up_dtype,
                    gate_up_expert_bytes,
                    down_offset,
                    down_dtype,
                    down_expert_bytes,
                } => {
                    let g_eb = *gate_up_expert_bytes;
                    let d_eb = *down_expert_bytes;
                    if self.nvme_stage_ip != ip {
                        self.nvme_stage_ip = ip;
                        self.nvme_stage_loaded.fill(false);
                    }
                    if !self.nvme_stage_loaded[e_id] {
                        let rdr = self
                            .model
                            .direct_reader_ref()
                            .expect("DirectTensorReader required");
                        let gu_raw = rdr
                            .read_into_slot(
                                *gate_up_offset + (e_id * g_eb) as u64,
                                g_eb,
                                &mut self.io_gu_slot,
                            )
                            .expect("O_DIRECT gate_up bwd stage");
                        self.nvme_stage_gu[e_id * g_eb..(e_id + 1) * g_eb].copy_from_slice(gu_raw);
                        let dn_raw = rdr
                            .read_into_slot(
                                *down_offset + (e_id * d_eb) as u64,
                                d_eb,
                                &mut self.io_dn_slot,
                            )
                            .expect("O_DIRECT down bwd stage");
                        self.nvme_stage_dn[e_id * d_eb..(e_id + 1) * d_eb].copy_from_slice(dn_raw);
                        self.nvme_stage_loaded[e_id] = true;
                    }
                    (
                        *gate_up_dtype,
                        &self.nvme_stage_gu[e_id * g_eb..(e_id + 1) * g_eb],
                        *down_dtype,
                        &self.nvme_stage_dn[e_id * d_eb..(e_id + 1) * d_eb],
                    )
                }
                ExpertLayerStore::DeviceVram => unreachable!(),
            };

            let mut off = 0usize;
            while off < pairs.len() {
                let nb = (pairs.len() - off).min(MAX_CPU_BATCH);
                for (bi, &(t, slot)) in pairs[off..off + nb].iter().enumerate() {
                    bx[bi * d..(bi + 1) * d]
                        .copy_from_slice(&self.ffn_norm_seq[t * d..(t + 1) * d]);
                    let w_e = self.visit_top_weights[r_cache_base + t * top_k + slot];
                    let dy_moe = &self.d_moe_raw[t * d..(t + 1) * d];
                    for i in 0..d {
                        let v = w_e * dy_moe[i];
                        bdy[bi * d + i] = v;
                        bdy_sc[bi * d + i] = v * s_dn;
                    }
                }

                // 1. Batched expert recompute (`bx [nb, d] -> bgu [nb, 2*n_ff] -> bhid [nb, n_ff] -> bout [nb, d]`)
                if nb == 1 {
                    matvec_f32(
                        pool,
                        kt,
                        gu_dt,
                        gu_bytes,
                        &bx[..d],
                        &mut self.mv_scratch,
                        &mut bgu[..2 * n_ff],
                        2 * n_ff,
                        d,
                    );
                } else {
                    matmul_f32(
                        pool,
                        kt,
                        gu_dt,
                        gu_bytes,
                        &bx[..nb * d],
                        &mut self.mv_scratch,
                        &mut bgu[..nb * 2 * n_ff],
                        2 * n_ff,
                        d,
                        nb,
                    );
                }
                if (s_gu - 1.0).abs() > 1e-12 {
                    for v in &mut bgu[..nb * 2 * n_ff] {
                        *v *= s_gu;
                    }
                }
                self.bound_lora.apply_linear(
                    self.bound_lora.slot_for(&gu_name),
                    pool,
                    kt,
                    &bx[..nb * d],
                    &mut bgu[..nb * 2 * n_ff],
                    nb,
                    &mut self.lora_scratch,
                );
                for bi in 0..nb {
                    let gu_row = &bgu[bi * 2 * n_ff..(bi + 1) * 2 * n_ff];
                    apply_situ_glu(
                        &gu_row[..n_ff],
                        &gu_row[n_ff..2 * n_ff],
                        &mut bhid[bi * n_ff..(bi + 1) * n_ff],
                        c.situ_beta,
                        c.situ_linear_beta,
                    );
                }
                if nb == 1 {
                    matvec_f32(
                        pool,
                        kt,
                        dn_dt,
                        dn_bytes,
                        &bhid[..n_ff],
                        &mut self.mv_scratch,
                        &mut bout[..d],
                        d,
                        n_ff,
                    );
                } else {
                    matmul_f32(
                        pool,
                        kt,
                        dn_dt,
                        dn_bytes,
                        &bhid[..nb * n_ff],
                        &mut self.mv_scratch,
                        &mut bout[..nb * d],
                        d,
                        n_ff,
                        nb,
                    );
                }
                if (s_dn - 1.0).abs() > 1e-12 {
                    for v in &mut bout[..nb * d] {
                        *v *= s_dn;
                    }
                }
                self.bound_lora.apply_linear(
                    self.bound_lora.slot_for(&dn_name),
                    pool,
                    kt,
                    &bhid[..nb * n_ff],
                    &mut bout[..nb * d],
                    nb,
                    &mut self.lora_scratch,
                );

                for (bi, &(t, slot)) in pairs[off..off + nb].iter().enumerate() {
                    let dy_moe = &self.d_moe_raw[t * d..(t + 1) * d];
                    let out_row = &bout[bi * d..(bi + 1) * d];
                    let mut dw = 0.0f64;
                    for i in 0..d {
                        dw += (dy_moe[i] as f64) * (out_row[i] as f64);
                    }
                    d_top_w_all[t * top_k + slot] = dw;
                }

                // 2. Batched expert backward (`nb` tokens simultaneously through `down^T` & `gate_up^T`!)
                matmul_q_transposed_f32(
                    pool,
                    kt,
                    dn_dt,
                    dn_bytes,
                    &bdy_sc[..nb * d],
                    &mut bd_hid[..nb * n_ff],
                    d,
                    n_ff,
                    nb,
                    false,
                );
                if adapter.pairs.contains_key(&dn_name) {
                    backward_lora_only(
                        &dn_name,
                        adapter,
                        grads,
                        pool,
                        kt,
                        &bhid[..nb * n_ff],
                        &bdy[..nb * d],
                        &mut bd_hid[..nb * n_ff],
                        nb,
                        &mut self.lora_h,
                        &mut self.lora_dh,
                        &mut self.lora_bt,
                    );
                }
                for bi in 0..nb {
                    let gu_row = &bgu[bi * 2 * n_ff..(bi + 1) * 2 * n_ff];
                    situ_glu_bwd(
                        &gu_row[..n_ff],
                        &gu_row[n_ff..2 * n_ff],
                        &bd_hid[bi * n_ff..(bi + 1) * n_ff],
                        &mut bd_gate[..n_ff],
                        &mut bd_up[..n_ff],
                        c.situ_beta,
                        c.situ_linear_beta,
                    );
                    bd_gu[bi * 2 * n_ff..bi * 2 * n_ff + n_ff].copy_from_slice(&bd_gate[..n_ff]);
                    bd_gu[bi * 2 * n_ff + n_ff..(bi + 1) * 2 * n_ff]
                        .copy_from_slice(&bd_up[..n_ff]);
                }
                bdx[..nb * d].fill(0.0);
                if adapter.pairs.contains_key(&gu_name) {
                    backward_lora_only(
                        &gu_name,
                        adapter,
                        grads,
                        pool,
                        kt,
                        &bx[..nb * d],
                        &bd_gu[..nb * 2 * n_ff],
                        &mut bdx[..nb * d],
                        nb,
                        &mut self.lora_h,
                        &mut self.lora_dh,
                        &mut self.lora_bt,
                    );
                }
                if (s_gu - 1.0).abs() > 1e-12 {
                    for v in &mut bd_gu[..nb * 2 * n_ff] {
                        *v *= s_gu;
                    }
                }
                matmul_q_transposed_f32(
                    pool,
                    kt,
                    gu_dt,
                    gu_bytes,
                    &bd_gu[..nb * 2 * n_ff],
                    &mut bdx[..nb * d],
                    2 * n_ff,
                    d,
                    nb,
                    true,
                );
                for (bi, &(t, _slot)) in pairs[off..off + nb].iter().enumerate() {
                    (kt.axpy_f32)(
                        &mut self.d_ffn_norm[t * d..(t + 1) * d],
                        1.0,
                        &bdx[bi * d..(bi + 1) * d],
                    );
                }
                off += nb;
            }
        }

        // Router normalization + sigmoid Jacobian -> `d_router_logits`
        for t in 0..seq_len {
            let c_off = r_cache_base + t * top_k;
            let rl = &self.router_logits_seq[t * c.n_expert..(t + 1) * c.n_expert];
            let mut p_sel = [0.0f64; 32];
            let mut sum_p = 0.0f64;
            for slot in 0..top_k {
                let e_id = self.visit_top_ids[c_off + slot] as usize;
                let p = 1.0 / (1.0 + (-rl[e_id] as f64).exp());
                p_sel[slot] = p;
                sum_p += p;
            }
            let denom = sum_p + 1e-20;
            let mut sum_p_dw = 0.0f64;
            for slot in 0..top_k {
                sum_p_dw += p_sel[slot] * d_top_w_all[t * top_k + slot];
            }
            let w_scale = c.expert_weights_scale as f64;
            for slot in 0..top_k {
                let e_id = self.visit_top_ids[c_off + slot] as usize;
                let p = p_sel[slot];
                let dp =
                    w_scale * (d_top_w_all[t * top_k + slot] * denom - sum_p_dw) / (denom * denom);
                self.d_router_logits[t * c.n_expert + e_id] = (dp * p * (1.0 - p)) as f32;
            }
        }

        let router_name = format!("blk.{ip}.ffn_gate_inp.weight");
        let router_v = view_mat(&router_name, &layer.ffn_gate_inp);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &router_v,
            adapter,
            grads,
            &self.ffn_norm_seq[..seq_len * d],
            &self.d_router_logits[..seq_len * c.n_expert],
            &mut self.d_ffn_norm[..seq_len * d],
            seq_len,
            true,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );

        // 4. `ffn_norm` + optional `control(FFN)` + `ffn_res_query` depth-mix backward
        let blocks_after_attn =
            vm.blocks_len_in + usize::from(ip.is_multiple_of(c.attn_res_block_size));
        for t in 0..seq_len {
            rms_norm_bwd_f32(
                &mut self.d_ffn_pre_norm[t * d..(t + 1) * d],
                None,
                &self.ffn_pre_norm[t * d..(t + 1) * d],
                &layer.ffn_norm,
                &self.d_ffn_norm[t * d..(t + 1) * d],
                c.rms_eps,
            );
            let mut d_mix_f = self.d_ffn_pre_norm[t * d..(t + 1) * d].to_vec();
            if vm.has_messages {
                let loop_w = &self.model.loop_layers[ip - c.core_start];
                let msg_f = &self.messages_seq[(t * LOOP_CTRL_COUNT + LOOP_CTRL_FFN) * d
                    ..(t * LOOP_CTRL_COUNT + LOOP_CTRL_FFN + 1) * d];
                let mut d_x_ctrl = vec![0.0f32; d];
                control_bwd(
                    &self.ffn_mix_pre_ctrl[t * d..(t + 1) * d],
                    msg_f,
                    loop_w,
                    LOOP_CTRL_FFN,
                    d,
                    c.gate_rank,
                    &d_mix_f,
                    &mut d_x_ctrl,
                    &mut self.d_messages_seq[(t * LOOP_CTRL_COUNT + LOOP_CTRL_FFN) * d
                        ..(t * LOOP_CTRL_COUNT + LOOP_CTRL_FFN + 1) * d],
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                    &mut self.d_ctrl_in,
                    &mut self.tmp_embd[..d],
                );
                d_mix_f = d_x_ctrl;
            }
            mix_depth_bwd_accum(
                &self.blocks_cur[t * blk_stride..t * blk_stride + blocks_after_attn * d],
                blocks_after_attn,
                &self.ffn_inp_seq[t * d..(t + 1) * d],
                &layer.ffn_res_query,
                1,
                d,
                &d_mix_f,
                &mut self.d_blocks[t * blk_stride..t * blk_stride + blocks_after_attn * d],
                &mut self.d_cur[t * d..(t + 1) * d],
                &mut self.mix_states_hat,
                &mut self.d_mix_states_hat,
                &mut self.mix_scores,
                &mut self.tmp_embd2[..d],
            );
        }

        // 5. Block residual stream boundary (`ip % attn_res_block_size == 0`)
        // Forward:
        //   if boundary: blocks[b_idx] = inp_sa, cur_after_attn = wo_conv_out
        //   else:        cur_after_attn = inp_sa + wo_conv_out
        let mut d_inp_sa = vec![0.0f32; seq_len * d];
        let mut d_wo_conv = vec![0.0f32; seq_len * d];
        if ip.is_multiple_of(c.attn_res_block_size) {
            let b_idx = vm.blocks_len_in;
            d_wo_conv.copy_from_slice(&self.d_cur[..seq_len * d]);
            for t in 0..seq_len {
                let b_slice = &mut self.d_blocks
                    [t * blk_stride + b_idx * d..t * blk_stride + (b_idx + 1) * d];
                d_inp_sa[t * d..(t + 1) * d].copy_from_slice(b_slice);
                b_slice.fill(0.0);
            }
        } else {
            d_wo_conv.copy_from_slice(&self.d_cur[..seq_len * d]);
            d_inp_sa.copy_from_slice(&self.d_cur[..seq_len * d]);
        }

        // 6. `attn_post_conv` + `wo` + sigmoid gate + Relative-bias zero-sink GQA attention backward
        shortconv_seq_bwd(
            &self.wo_raw[..seq_len * d],
            &d_wo_conv,
            &mut self.d_wo_raw[..seq_len * d],
            &layer.attn_post_conv,
            None,
            d,
            n_conv,
            seq_len,
            &self.doc_offs,
        );

        let o_name = format!("blk.{ip}.attn_output.weight");
        let wo_v = view_mat(&o_name, &layer.wo);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &wo_v,
            adapter,
            grads,
            &self.attn_gated[..seq_len * q_dim],
            &self.d_wo_raw[..seq_len * d],
            &mut self.d_attn_gated[..seq_len * q_dim],
            seq_len,
            false,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );

        for i in 0..(seq_len * q_dim) {
            let g = self.gate_seq[i] as f64;
            let sig = 1.0 / (1.0 + (-g).exp());
            let dag = self.d_attn_gated[i] as f64;
            self.d_attn_un_gated[i] = (dag * sig) as f32;
            self.dgate[i] = (dag * (self.attn_un_gated[i] as f64) * sig * (1.0 - sig)) as f32;
        }

        self.dq[..seq_len * q_dim].fill(0.0);
        self.dk[..seq_len * kv_dim].fill(0.0);
        self.dv[..seq_len * kv_dim].fill(0.0);
        self.dr[..seq_len * nh * n_rel].fill(0.0);
        self.dsinks[..seq_len * nh].fill(0.0);

        let tbl_cols = extent + 1;
        let gqa_ratio = nh / nh_kv;
        let attn_scale = 1.0 / (hd as f64).sqrt();

        for t in 0..seq_len {
            let doc_s = doc_start_for(&self.doc_offs, t);
            let kv_start = if swa {
                (t + 1).saturating_sub(c.n_swa).max(doc_s)
            } else {
                doc_s
            };
            let kv_len = t + 1 - kv_start;
            for h in 0..nh {
                let r_h = &self.r_clipped[(t * nh + h) * n_rel..(t * nh + h + 1) * n_rel];
                let sink_h = self.sinks_seq[t * nh + h];
                let row_out = &mut self.rel_table[h * tbl_cols..(h + 1) * tbl_cols];
                for (dist_d, dst_d) in row_out[..extent].iter_mut().enumerate() {
                    let b_row = &layer.attn_rel_bias[dist_d * n_rel..(dist_d + 1) * n_rel];
                    let mut acc = 0.0f32;
                    for ri in 0..n_rel {
                        acc = r_h[ri].mul_add(b_row[ri], acc);
                    }
                    *dst_d = acc - sink_h;
                }
                row_out[extent] = -sink_h;

                let kvh = h / gqa_ratio;
                let q_h = &self.q_clipped[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                let do_h = &self.d_attn_un_gated[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                let sc_h = &mut self.attn_scores[..kv_len];
                let mut max_s = 0.0f32;
                for (idx, kv_pos) in (kv_start..=t).enumerate() {
                    let k_off = kv_pos * kv_dim + kvh * hd;
                    let dot = if self.exact_f32_kv_gradcheck {
                        let kc = &self.k_clipped[k_off..k_off + hd];
                        let mut sum = 0.0f32;
                        for (&qi, &ki) in q_h.iter().zip(kc.iter()) {
                            sum = qi.mul_add(ki, sum);
                        }
                        sum
                    } else {
                        (kt.dot_f32_f16)(q_h, &self.k_f16[k_off..k_off + hd])
                    };
                    let rel_b = row_out[(t - kv_pos).min(extent)];
                    let s = dot.mul_add(attn_scale as f32, rel_b);
                    sc_h[idx] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = (-max_s as f64).exp();
                for s in sc_h.iter_mut() {
                    let e = ((*s - max_s) as f64).exp();
                    *s = e as f32;
                    denom += e;
                }
                let inv_d = 1.0 / denom;

                let mut sum_pdp = 0.0f64;
                let mut dp_vec = vec![0.0f64; kv_len];
                for (idx, kv_pos) in (kv_start..=t).enumerate() {
                    let p = (sc_h[idx] as f64) * inv_d;
                    let v_off = kv_pos * kv_dim + kvh * hd;
                    let mut dp = 0.0f64;
                    if self.exact_f32_kv_gradcheck {
                        for j in 0..hd {
                            dp += (do_h[j] as f64) * (self.v_normed[v_off + j] as f64);
                            self.dv[v_off + j] += (p * (do_h[j] as f64)) as f32;
                        }
                    } else {
                        for j in 0..hd {
                            let vj = f16_to_f32(self.v_f16[v_off + j]) as f64;
                            dp += (do_h[j] as f64) * vj;
                            self.dv[v_off + j] += (p * (do_h[j] as f64)) as f32;
                        }
                    }
                    dp_vec[idx] = dp;
                    sum_pdp += p * dp;
                }

                let d_rel_row = &mut self.d_rel_table[..tbl_cols];
                d_rel_row.fill(0.0);
                for (idx, kv_pos) in (kv_start..=t).enumerate() {
                    let p = (sc_h[idx] as f64) * inv_d;
                    let ds = p * (dp_vec[idx] - sum_pdp);
                    let ds_scaled = ds * attn_scale;
                    let k_off = kv_pos * kv_dim + kvh * hd;
                    let dq_h = &mut self.dq[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                    let dk_h = &mut self.dk[k_off..k_off + hd];
                    if self.exact_f32_kv_gradcheck {
                        for j in 0..hd {
                            let kj = self.k_clipped[k_off + j] as f64;
                            let qj = self.q_clipped[t * q_dim + h * hd + j] as f64;
                            dq_h[j] += (ds_scaled * kj) as f32;
                            dk_h[j] += (ds_scaled * qj) as f32;
                        }
                    } else {
                        for j in 0..hd {
                            let kj = f16_to_f32(self.k_f16[k_off + j]) as f64;
                            let qj = self.q_clipped[t * q_dim + h * hd + j] as f64;
                            dq_h[j] += (ds_scaled * kj) as f32;
                            dk_h[j] += (ds_scaled * qj) as f32;
                        }
                    }
                    d_rel_row[(t - kv_pos).min(extent)] += ds as f32;
                }

                let mut dsink_acc = 0.0f32;
                for &drv in d_rel_row.iter() {
                    dsink_acc -= drv;
                }
                self.dsinks[t * nh + h] += dsink_acc;
                let dr_h = &mut self.dr[(t * nh + h) * n_rel..(t * nh + h + 1) * n_rel];
                for (dist_d, &drv) in d_rel_row[..extent].iter().enumerate() {
                    if drv != 0.0 {
                        let b_row = &layer.attn_rel_bias[dist_d * n_rel..(dist_d + 1) * n_rel];
                        for ri in 0..n_rel {
                            dr_h[ri] = drv.mul_add(b_row[ri], dr_h[ri]);
                        }
                    }
                }
            }
        }

        // 7. Tau scaling + Q/K/R clipping + V unit RMSNorm + K/V ShortConv backward
        for t in 0..seq_len {
            let local_pos = t - doc_start_for(&self.doc_offs, t);
            let tau = self.tau_for_pos(local_pos);
            let dq_t = &mut self.dq[t * q_dim..(t + 1) * q_dim];
            let dk_t = &mut self.dk[t * kv_dim..(t + 1) * kv_dim];
            let dv_t = &mut self.dv[t * kv_dim..(t + 1) * kv_dim];
            let dr_t = &mut self.dr[t * nh * n_rel..(t + 1) * nh * n_rel];
            if !swa {
                for v in dq_t.iter_mut() {
                    *v *= tau;
                }
                for v in dr_t.iter_mut() {
                    *v *= tau;
                }
            }
            let tmp_q = dq_t.to_vec();
            clip_heads_bwd(
                &self.q_raw[t * q_dim..(t + 1) * q_dim],
                &tmp_q,
                dq_t,
                nh,
                hd,
                Some(&layer.attn_q_clip),
                c.qk_clip,
            );
            let tmp_k = dk_t.to_vec();
            clip_heads_bwd(
                &self.k_conv_out[t * kv_dim..(t + 1) * kv_dim],
                &tmp_k,
                dk_t,
                nh_kv,
                hd,
                None,
                c.qk_clip,
            );
            for h in 0..nh_kv {
                let s = h * hd;
                let e = s + hd;
                let tmp_vh = dv_t[s..e].to_vec();
                rms_norm_unit_bwd(
                    &self.v_conv_out[t * kv_dim + s..t * kv_dim + e],
                    &tmp_vh,
                    c.rms_eps,
                    &mut dv_t[s..e],
                );
            }
            let tmp_r = dr_t.to_vec();
            clip_heads_bwd(
                &self.r_raw[t * nh * n_rel..(t + 1) * nh * n_rel],
                &tmp_r,
                dr_t,
                nh,
                n_rel,
                Some(&layer.attn_rel_clip),
                c.relative_clip,
            );
        }

        let dk_conv_out = self.dk[..seq_len * kv_dim].to_vec();
        shortconv_seq_bwd(
            &self.k_raw[..seq_len * kv_dim],
            &dk_conv_out,
            &mut self.dk[..seq_len * kv_dim],
            &layer.attn_k_conv,
            if swa {
                None
            } else {
                Some((
                    &self.k_dyn_seq[..seq_len * n_conv * nh_kv],
                    &mut self.dk_dyn[..seq_len * n_conv * nh_kv],
                    nh_kv,
                ))
            },
            kv_dim,
            n_conv,
            seq_len,
            &self.doc_offs,
        );
        let dv_conv_out = self.dv[..seq_len * kv_dim].to_vec();
        shortconv_seq_bwd(
            &self.v_raw[..seq_len * kv_dim],
            &dv_conv_out,
            &mut self.dv[..seq_len * kv_dim],
            &layer.attn_v_conv,
            if swa {
                None
            } else {
                Some((
                    &self.v_dyn_seq[..seq_len * n_conv * nh_kv],
                    &mut self.dv_dyn[..seq_len * n_conv * nh_kv],
                    nh_kv,
                ))
            },
            kv_dim,
            n_conv,
            seq_len,
            &self.doc_offs,
        );

        // 8. Linear projections backward (`wq`, `attn_rel`, `attn_sink_proj`, `wqkv_gate` -> `d_q_in`;
        //    `wk`, `attn_k_conv_proj` -> `d_k_in`; `wv`, `attn_v_conv_proj` -> `d_v_in`)
        let q_name = format!("blk.{ip}.attn_q.weight");
        let k_name = format!("blk.{ip}.attn_k.weight");
        let v_name = format!("blk.{ip}.attn_v.weight");
        let r_name = format!("blk.{ip}.attn_rel.weight");
        let s_name = format!("blk.{ip}.attn_sink_proj.weight");
        let g_name = format!("blk.{ip}.attn_gate.weight");

        let wq_v = view_mat(&q_name, &layer.wq);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &wq_v,
            adapter,
            grads,
            &self.q_in_norm[..seq_len * d],
            &self.dq[..seq_len * q_dim],
            &mut self.d_q_in[..seq_len * d],
            seq_len,
            false,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );
        let wr_v = view_mat(&r_name, &layer.attn_rel);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &wr_v,
            adapter,
            grads,
            &self.q_in_norm[..seq_len * d],
            &self.dr[..seq_len * nh * n_rel],
            &mut self.d_q_in[..seq_len * d],
            seq_len,
            true,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );
        let ws_v = view_mat(&s_name, &layer.attn_sink_proj);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &ws_v,
            adapter,
            grads,
            &self.q_in_norm[..seq_len * d],
            &self.dsinks[..seq_len * nh],
            &mut self.d_q_in[..seq_len * d],
            seq_len,
            true,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );
        let wg_v = view_mat(&g_name, &layer.wqkv_gate);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &wg_v,
            adapter,
            grads,
            &self.q_in_norm[..seq_len * d],
            &self.dgate[..seq_len * q_dim],
            &mut self.d_q_in[..seq_len * d],
            seq_len,
            true,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );

        let wk_v = view_mat(&k_name, &layer.wk);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &wk_v,
            adapter,
            grads,
            &self.k_in_norm[..seq_len * d],
            &self.dk[..seq_len * kv_dim],
            &mut self.d_k_in[..seq_len * d],
            seq_len,
            false,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );
        let wv_v = view_mat(&v_name, &layer.wv);
        linear_bwd_with_accel(
            accel.as_deref_mut(),
            pool,
            kt,
            &wv_v,
            adapter,
            grads,
            &self.v_in_norm[..seq_len * d],
            &self.dv[..seq_len * kv_dim],
            &mut self.d_v_in[..seq_len * d],
            seq_len,
            false,
            &mut self.lora_h,
            &mut self.lora_dh,
            &mut self.lora_bt,
        );

        if !swa {
            let kp = layer.attn_k_conv_proj.as_ref().expect("k_conv_proj");
            let vp = layer.attn_v_conv_proj.as_ref().expect("v_conv_proj");
            let kp_name = format!("blk.{ip}.attn_k_conv_proj.weight");
            let vp_name = format!("blk.{ip}.attn_v_conv_proj.weight");
            let kp_v = view_mat(&kp_name, kp);
            let vp_v = view_mat(&vp_name, vp);
            linear_bwd_with_accel(
                accel.as_deref_mut(),
                pool,
                kt,
                &kp_v,
                adapter,
                grads,
                &self.k_in_norm[..seq_len * d],
                &self.dk_dyn[..seq_len * n_conv * nh_kv],
                &mut self.d_k_in[..seq_len * d],
                seq_len,
                true,
                &mut self.lora_h,
                &mut self.lora_dh,
                &mut self.lora_bt,
            );
            linear_bwd_with_accel(
                accel,
                pool,
                kt,
                &vp_v,
                adapter,
                grads,
                &self.v_in_norm[..seq_len * d],
                &self.dv_dyn[..seq_len * n_conv * nh_kv],
                &mut self.d_v_in[..seq_len * d],
                seq_len,
                true,
                &mut self.lora_h,
                &mut self.lora_dh,
                &mut self.lora_bt,
            );
        }

        // 9. Input RMSNorms + optional `control(Q, K, V)` + `attn_res_query` depth-mix + `d_messages` -> `d_bank`
        self.d_cur[..seq_len * d].copy_from_slice(&d_inp_sa);
        for t in 0..seq_len {
            let mut dq_pre = vec![0.0f32; d];
            let mut dk_pre = vec![0.0f32; d];
            let mut dv_pre = vec![0.0f32; d];
            if swa && !vm.has_messages {
                let an = layer.attn_norm.as_ref().expect("SWA attn_norm");
                let mut sum_norm_grad = vec![0.0f32; d];
                for i in 0..d {
                    sum_norm_grad[i] =
                        self.d_q_in[t * d + i] + self.d_k_in[t * d + i] + self.d_v_in[t * d + i];
                }
                rms_norm_bwd_f32(
                    &mut dq_pre,
                    None,
                    &self.q_in_pre_norm[t * d..(t + 1) * d],
                    an,
                    &sum_norm_grad,
                    c.rms_eps,
                );
            } else if swa {
                let an = layer.attn_norm.as_ref().expect("SWA attn_norm");
                rms_norm_bwd_f32(
                    &mut dq_pre,
                    None,
                    &self.q_in_pre_norm[t * d..(t + 1) * d],
                    an,
                    &self.d_q_in[t * d..(t + 1) * d],
                    c.rms_eps,
                );
                rms_norm_bwd_f32(
                    &mut dk_pre,
                    None,
                    &self.k_in_pre_norm[t * d..(t + 1) * d],
                    an,
                    &self.d_k_in[t * d..(t + 1) * d],
                    c.rms_eps,
                );
                rms_norm_bwd_f32(
                    &mut dv_pre,
                    None,
                    &self.v_in_pre_norm[t * d..(t + 1) * d],
                    an,
                    &self.d_v_in[t * d..(t + 1) * d],
                    c.rms_eps,
                );
            } else {
                rms_norm_bwd_f32(
                    &mut dq_pre,
                    None,
                    &self.q_in_pre_norm[t * d..(t + 1) * d],
                    layer.attn_q_inp_norm.as_ref().expect("q_inp_norm"),
                    &self.d_q_in[t * d..(t + 1) * d],
                    c.rms_eps,
                );
                rms_norm_bwd_f32(
                    &mut dk_pre,
                    None,
                    &self.k_in_pre_norm[t * d..(t + 1) * d],
                    layer.attn_k_inp_norm.as_ref().expect("k_inp_norm"),
                    &self.d_k_in[t * d..(t + 1) * d],
                    c.rms_eps,
                );
                rms_norm_bwd_f32(
                    &mut dv_pre,
                    None,
                    &self.v_in_pre_norm[t * d..(t + 1) * d],
                    layer.attn_v_inp_norm.as_ref().expect("v_inp_norm"),
                    &self.d_v_in[t * d..(t + 1) * d],
                    c.rms_eps,
                );
            }

            let mut d_mix_qkv = vec![0.0f32; 3 * d];
            if vm.has_messages {
                let loop_w = &self.model.loop_layers[ip - c.core_start];
                let mix_in = &self.mix_qkv_pre_ctrl[t * 3 * d..(t + 1) * 3 * d];
                control_bwd(
                    &mix_in[..d],
                    &self.messages_seq[t * LOOP_CTRL_COUNT * d..t * LOOP_CTRL_COUNT * d + d],
                    loop_w,
                    0,
                    d,
                    c.gate_rank,
                    &dq_pre,
                    &mut d_mix_qkv[..d],
                    &mut self.d_messages_seq[t * LOOP_CTRL_COUNT * d..t * LOOP_CTRL_COUNT * d + d],
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                    &mut self.d_ctrl_in,
                    &mut self.tmp_embd[..d],
                );
                control_bwd(
                    &mix_in[d..2 * d],
                    &self.messages_seq
                        [t * LOOP_CTRL_COUNT * d + d..t * LOOP_CTRL_COUNT * d + 2 * d],
                    loop_w,
                    1,
                    d,
                    c.gate_rank,
                    &dk_pre,
                    &mut d_mix_qkv[d..2 * d],
                    &mut self.d_messages_seq
                        [t * LOOP_CTRL_COUNT * d + d..t * LOOP_CTRL_COUNT * d + 2 * d],
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                    &mut self.d_ctrl_in,
                    &mut self.tmp_embd[..d],
                );
                control_bwd(
                    &mix_in[2 * d..3 * d],
                    &self.messages_seq
                        [t * LOOP_CTRL_COUNT * d + 2 * d..t * LOOP_CTRL_COUNT * d + 3 * d],
                    loop_w,
                    2,
                    d,
                    c.gate_rank,
                    &dv_pre,
                    &mut d_mix_qkv[2 * d..3 * d],
                    &mut self.d_messages_seq
                        [t * LOOP_CTRL_COUNT * d + 2 * d..t * LOOP_CTRL_COUNT * d + 3 * d],
                    &mut self.ctrl_in,
                    &mut self.ctrl_g,
                    &mut self.ctrl_gain,
                    &mut self.ctrl_forget,
                    &mut self.d_ctrl_in,
                    &mut self.tmp_embd[..d],
                );
            } else {
                d_mix_qkv[..d].copy_from_slice(&dq_pre);
                d_mix_qkv[d..2 * d].copy_from_slice(&dk_pre);
                d_mix_qkv[2 * d..3 * d].copy_from_slice(&dv_pre);
            }

            if let Some(ref rq) = layer.attn_res_query {
                if swa {
                    let mut d_mix_1 = vec![0.0f32; d];
                    for i in 0..d {
                        d_mix_1[i] = d_mix_qkv[i] + d_mix_qkv[d + i] + d_mix_qkv[2 * d + i];
                    }
                    mix_depth_bwd_accum(
                        &self.visit_blocks_ckpts
                            [b_off + t * blk_stride..b_off + t * blk_stride + vm.blocks_len_in * d],
                        vm.blocks_len_in,
                        &self.inp_sa_seq[t * d..(t + 1) * d],
                        rq,
                        1,
                        d,
                        &d_mix_1,
                        &mut self.d_blocks[t * blk_stride..t * blk_stride + vm.blocks_len_in * d],
                        &mut self.d_cur[t * d..(t + 1) * d],
                        &mut self.mix_states_hat,
                        &mut self.d_mix_states_hat,
                        &mut self.mix_scores,
                        &mut self.tmp_embd2[..d],
                    );
                } else {
                    mix_depth_bwd_accum(
                        &self.visit_blocks_ckpts
                            [b_off + t * blk_stride..b_off + t * blk_stride + vm.blocks_len_in * d],
                        vm.blocks_len_in,
                        &self.inp_sa_seq[t * d..(t + 1) * d],
                        rq,
                        3,
                        d,
                        &d_mix_qkv,
                        &mut self.d_blocks[t * blk_stride..t * blk_stride + vm.blocks_len_in * d],
                        &mut self.d_cur[t * d..(t + 1) * d],
                        &mut self.mix_states_hat,
                        &mut self.d_mix_states_hat,
                        &mut self.mix_scores,
                        &mut self.tmp_embd2[..d],
                    );
                }
            } else {
                for i in 0..d {
                    self.d_cur[t * d + i] += d_mix_qkv[i] + d_mix_qkv[d + i] + d_mix_qkv[2 * d + i];
                }
            }

            // Backprop `d_messages_seq` into `d_bank_blocks` and `d_bank_out` (`vm.has_messages`)
            if vm.has_messages {
                let bank_len = self.pass_bank_len[vm.pass];
                let loop_w = &self.model.loop_layers[ip - c.core_start];
                let p_bo_off = vm.pass * self.max_seq * d;
                let p_bb_off = vm.pass * self.max_seq * blk_stride;
                mix_depth_bwd_accum(
                    &self.pass_bank_blocks
                        [p_bb_off + t * blk_stride..p_bb_off + t * blk_stride + bank_len * d],
                    bank_len,
                    &self.pass_bank_out[p_bo_off + t * d..p_bo_off + (t + 1) * d],
                    &loop_w.msg_query,
                    LOOP_CTRL_COUNT,
                    d,
                    &self.d_messages_seq[t * LOOP_CTRL_COUNT * d..(t + 1) * LOOP_CTRL_COUNT * d],
                    &mut self.d_bank_blocks[t * blk_stride..t * blk_stride + bank_len * d],
                    &mut self.d_bank_out[t * d..(t + 1) * d],
                    &mut self.mix_states_hat,
                    &mut self.d_mix_states_hat,
                    &mut self.mix_scores,
                    &mut self.tmp_embd2[..d],
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn backward_lora_only(
    pair_name: &str,
    adapter: &LoraAdapter,
    grads: &mut LoraGradStore,
    pool: &ThreadPool,
    kt: &KernelTable,
    x: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    n_tok: usize,
    lora_h: &mut [f32],
    lora_dh: &mut [f32],
    lora_bt: &mut [f32],
) {
    let Some(pair) = adapter.pairs.get(pair_name) else {
        return;
    };
    let scale = pair.effective_scale(adapter.alpha, 1.0);
    if scale == 0.0 || n_tok == 0 || pair.rank == 0 {
        return;
    }
    let r = pair.rank;
    let d_in = pair.d_in;
    let d_out = pair.d_out;
    let h = &mut lora_h[..n_tok * r];
    let dh = &mut lora_dh[..n_tok * r];
    let b_t = &mut lora_bt[..r * d_out];

    for o in 0..d_out {
        let src = &pair.b[o * r..(o + 1) * r];
        for (ri, &v) in src.iter().enumerate() {
            b_t[ri * d_out + o] = v;
        }
    }
    let a_ref = &pair.a[..r * d_in];
    let bt_ref: &[f32] = b_t;
    pool.parallel_chunks_mut(h, r, |t, ht| {
        let xt = &x[t * d_in..(t + 1) * d_in];
        for (ri, hd) in ht.iter_mut().enumerate() {
            let ar = &a_ref[ri * d_in..(ri + 1) * d_in];
            let mut s = 0.0f64;
            for (&ai, &xi) in ar.iter().zip(xt.iter()) {
                s += (ai as f64) * (xi as f64);
            }
            *hd = s as f32;
        }
    });
    pool.parallel_chunks_mut(dh, r, |t, dht| {
        let dyt = &dy[t * d_out..(t + 1) * d_out];
        for (ri, dhd) in dht.iter_mut().enumerate() {
            let btr = &bt_ref[ri * d_out..(ri + 1) * d_out];
            let mut s = 0.0f64;
            for (&dyo, &bo) in dyt.iter().zip(btr.iter()) {
                s += (dyo as f64) * (bo as f64);
            }
            *dhd = (s * (scale as f64)) as f32;
        }
    });
    let h_ref: &[f32] = h;
    let dh_ref: &[f32] = dh;
    let g = grads.grads.get_mut(pair_name).expect("hot lora grad slot");
    pool.parallel_chunks_mut(&mut g.db[..d_out * r], r, |o, db_row| {
        for t in 0..n_tok {
            let dyo = dy[t * d_out + o];
            if dyo != 0.0 {
                let s_dyo = dyo * scale;
                let ht = &h_ref[t * r..(t + 1) * r];
                for (dbv, &hv) in db_row.iter_mut().zip(ht.iter()) {
                    *dbv = s_dyo.mul_add(hv, *dbv);
                }
            }
        }
    });
    pool.parallel_chunks_mut(&mut g.da[..r * d_in], d_in, |ri, da_row| {
        for t in 0..n_tok {
            let dhr = dh_ref[t * r + ri];
            if dhr != 0.0 {
                (kt.axpy_f32)(da_row, dhr, &x[t * d_in..(t + 1) * d_in]);
            }
        }
    });
    pool.parallel_chunks_mut(&mut dx[..n_tok * d_in], d_in, |t, dxt| {
        let dht = &dh_ref[t * r..(t + 1) * r];
        for (ri, &dhr) in dht.iter().enumerate() {
            if dhr != 0.0 {
                (kt.axpy_f32)(dxt, dhr, &a_ref[ri * d_in..(ri + 1) * d_in]);
            }
        }
    });
}
