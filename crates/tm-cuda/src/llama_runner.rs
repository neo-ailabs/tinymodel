//! CUDA GPU runner for all `LlamaModel` dense & fine-grained MoE architectures:
//! `llama`, `qwen2`, `qwen3`, `smollm3`, `phi3`, `mistral`, `mistral3`, `olmo2`, `olmo3`,
//! `granite`, `exaone`, `olmoe`, `granitemoe`, `qwen2moe`, `qwen3moe`, `bailingmoe2`.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

use tm_core::{DType, KvType, dequantize_q4_0x4_single_row, dequantize_row_bytes, f32_to_f16};
use tm_cpu::{
    KernelTable, MatvecScratch, MoeExpertSlot, RopeType, ThreadPool, eval_moe_slots_parallel,
};
use tm_gguf::{DirectTensorReader, GgufFile, PageAlignedSlot};
use tm_models::{
    ExpertGatingFunc, LlamaConfig, LlamaModel, MAX_SPEC_WINDOW, PackedExperts, RawMatView,
    SharedExpertWeights, SparseMoeConfig, SparseMoeFfn,
};

use crate::CudaError;
use crate::driver::{
    CUdeviceptr, CudaBuffer, CudaContext, CudaEvent, CudaGraphExec, CudaPinnedBuffer,
};
use crate::kernels::{BLOCK_Q8_1_BYTES, CudaKernels, CudaMat, dtype_cuda_tag};

/// Maximum batch chunk processed in a single prefill pass on GPU (`512` tokens).
pub const MAX_CUDA_BATCH: usize = 512;

#[derive(Debug, Clone)]
pub struct CudaStageStat {
    pub name: &'static str,
    pub ms_per_tok: f64,
    pub pct: f64,
}

#[derive(Debug, Clone)]
pub struct CudaProfileReport {
    pub device_name: String,
    pub arch: String,
    pub total_ms_per_tok: f64,
    pub tok_per_sec: f64,
    pub model_weight_bytes: usize,
    pub effective_bw_gbps: f64,
    pub peak_bw_gbps: f64,
    pub bw_utilization_pct: f64,
    pub stages: Vec<CudaStageStat>,
}

/// Uploads a `RawMatView` into CUDA device memory, converting `Q4_0x4` or exotic low-bit types
/// cleanly into `F16` if not directly supported by `cuda_ops.ptx`.
pub(crate) fn upload_mat(ctx: &CudaContext, m: &RawMatView<'_>) -> Result<CudaMat, CudaError> {
    if dtype_cuda_tag(m.dtype).is_ok() {
        let rb = m.dtype.row_bytes(m.cols);
        let buf = Arc::new(ctx.alloc_from_bytes(m.bytes)?);
        return Ok(CudaMat {
            buf,
            offset: 0,
            dtype: m.dtype,
            rows: m.rows,
            cols: m.cols,
            row_bytes: rb,
        });
    }

    // Fallback load-time conversion to F16 (e.g. `Q4_0x4` or `IQ2_XXS`/`TQ2_0`)
    let mut f16_bytes = vec![0u8; m.rows * m.cols * 2];
    let mut row_f32 = vec![0.0f32; m.cols];
    for r in 0..m.rows {
        if m.dtype == DType::Q4_0x4 {
            dequantize_q4_0x4_single_row(m.bytes, m.cols, r, &mut row_f32);
        } else {
            let rb = m.dtype.row_bytes(m.cols);
            dequantize_row_bytes(m.dtype, &m.bytes[r * rb..(r + 1) * rb], &mut row_f32);
        }
        let dst_row = &mut f16_bytes[r * m.cols * 2..(r + 1) * m.cols * 2];
        for (c, &v) in row_f32.iter().enumerate() {
            let h = f32_to_f16(v);
            dst_row[2 * c..2 * c + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    let buf = Arc::new(ctx.alloc_from_bytes(&f16_bytes)?);
    Ok(CudaMat {
        buf,
        offset: 0,
        dtype: DType::F16,
        rows: m.rows,
        cols: m.cols,
        row_bytes: m.cols * 2,
    })
}

/// Uploads a read-only `RawMatView` into zero-copy device-mapped pinned host RAM when supported
/// natively by `cuda_ops.ptx` (e.g. untied `644 MiB` `token_embd.weight` on VRAM-constrained GPUs,
/// where decode only gathers `1` row = `2.7 KiB/tok` over UVA while freeing `+644 MiB` VRAM for
/// hot MoE expert slots!).
pub(crate) fn upload_mat_host_mapped(
    ctx: &CudaContext,
    m: &RawMatView<'_>,
) -> Result<CudaMat, CudaError> {
    if dtype_cuda_tag(m.dtype).is_ok() {
        let rb = m.dtype.row_bytes(m.cols);
        let buf = Arc::new(ctx.alloc_host_mapped_from_bytes(m.bytes)?);
        return Ok(CudaMat {
            buf,
            offset: 0,
            dtype: m.dtype,
            rows: m.rows,
            cols: m.cols,
            row_bytes: rb,
        });
    }
    upload_mat(ctx, m)
}

/// Uploads multiple same-dtype, same-width matrices concatenated along rows into a single
/// contiguous `Arc<CudaBuffer>`, returning `(fused_mat, per_input_slices)` with `0 B` extra VRAM!
pub(crate) fn upload_mat_concat(
    ctx: &CudaContext,
    mats: &[&RawMatView<'_>],
) -> Result<Option<(CudaMat, Vec<CudaMat>)>, CudaError> {
    let Some(first) = mats.first() else {
        return Ok(None);
    };
    let dtype = first.dtype;
    let cols = first.cols;
    if dtype_cuda_tag(dtype).is_err() || cols == 0 {
        return Ok(None);
    }
    let rb = dtype.row_bytes(cols);
    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    for m in mats {
        let expected_bytes = m.rows.saturating_mul(rb);
        if m.dtype != dtype || m.cols != cols || m.bytes.len() != expected_bytes {
            return Ok(None);
        }
        total_rows = total_rows.saturating_add(m.rows);
        total_bytes = total_bytes.saturating_add(expected_bytes);
    }
    let mut combined = Vec::with_capacity(total_bytes);
    for m in mats {
        combined.extend_from_slice(m.bytes);
    }
    let buf = Arc::new(ctx.alloc_from_bytes(&combined)?);
    let fused = CudaMat {
        buf: Arc::clone(&buf),
        offset: 0,
        dtype,
        rows: total_rows,
        cols,
        row_bytes: rb,
    };
    let mut slices = Vec::with_capacity(mats.len());
    let mut off = 0usize;
    for m in mats {
        slices.push(CudaMat {
            buf: Arc::clone(&buf),
            offset: off,
            dtype,
            rows: m.rows,
            cols,
            row_bytes: rb,
        });
        off += m.rows * rb;
    }
    Ok(Some((fused, slices)))
}

pub(crate) struct CudaSharedExpert {
    pub n_ff_shexp: usize,
    pub w_gate: CudaMat,
    pub w_up: CudaMat,
    pub w_down: CudaMat,
    pub w_gate_inp_shexp: Option<CudaMat>,
}

pub(crate) enum CudaPackedExperts {
    Separate {
        gate_exps: Option<CudaBuffer>,
        gate_dtype: i32,
        gate_row_bytes: usize,
        gate_exp_bytes: usize,
        up_exps: CudaBuffer,
        up_dtype: i32,
        up_row_bytes: usize,
        up_exp_bytes: usize,
        down_exps: CudaBuffer,
        down_dtype: i32,
        down_row_bytes: usize,
        down_exp_bytes: usize,
    },
    FusedGateUp {
        gate_up_exps: CudaBuffer,
        gate_up_dtype: i32,
        gate_up_row_bytes: usize,
        gate_up_exp_bytes: usize,
        #[allow(dead_code)]
        half_exp_bytes: usize,
        down_exps: CudaBuffer,
        down_dtype: i32,
        down_row_bytes: usize,
        down_exp_bytes: usize,
    },
}

pub(crate) const MOE_STAGE_SLOTS: usize = 64;

pub(crate) struct CudaMoeVramCache {
    pub cache_slots: usize,
    pub host_slots: usize,
    pub compact_host: bool,
    pub vram_gate_cache: Option<CudaBuffer>,
    pub vram_up_cache: CudaBuffer,
    pub vram_down_cache: CudaBuffer,
    pub slot_of_exp: CudaBuffer,
    pub exp_of_slot: CudaBuffer,
    pub exp_of_host_slot: Option<CudaBuffer>,
    pub swap_cmd: Option<CudaBuffer>,
    pub hit_counts: CudaBuffer,
}

pub(crate) struct CudaMoePrefillStage {
    pub slot_cap_bytes: usize,
    pub stage_buf: CudaBuffer,
    pub miss_exp_ids: CudaBuffer,
    pub stage_slot_of_exp: CudaBuffer,
    pub d_n_miss: CudaBuffer,
    pub stage_ready: [CudaEvent; 2],
    pub compute_done: [CudaEvent; 2],
}

/// Snapshot of 3-Tier (`VRAM + DRAM DEVICEMAP + DISK O_DIRECT`) MoE runtime counters (`ADR-048`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Tier3StatsSnapshot {
    pub decode_steps: u64,
    pub decode_disk_miss_layers: u64,
    pub decode_misses: u64,
    pub decode_promotes: u64,
    pub prefill_disk_exps: u64,
    pub disk_bytes_read: u64,
}

/// Shared zero-allocation Tier-3 (`DISK O_DIRECT`) I/O engine (`ADR-048`) owned once per runner
/// and shared across all MoE layers (`~60 MiB` total host footprint, `0` token-path heap allocs).
pub(crate) struct Tier3SharedIo {
    pub io_pool: tm_cpu::ThreadPool,
    pub io_slots: Mutex<Vec<PageAlignedSlot>>,
    pub pinned_top_ids: Mutex<CudaPinnedBuffer>,
    pub pinned_wave: Mutex<CudaPinnedBuffer>,
    pub wave_slot_cap: usize,
    pub ev_router: CudaEvent,
    pub promote_enabled: bool,
    pub decode_steps: AtomicU64,
    pub decode_disk_miss_layers: AtomicU64,
    pub decode_misses: AtomicU64,
    pub decode_promotes: AtomicU64,
    pub prefill_disk_exps: AtomicU64,
    pub disk_bytes_read: AtomicU64,
}

impl Tier3SharedIo {
    pub(crate) fn new(
        ctx: &CudaContext,
        max_sub_exp_bytes: usize,
        max_ku: usize,
    ) -> Result<Arc<Self>, CudaError> {
        let io_threads = 6usize;
        let slot_cap = max_sub_exp_bytes.max(4096).next_multiple_of(4096);
        let io_slots = (0..io_threads)
            .map(|_| PageAlignedSlot::new(slot_cap + 8192))
            .collect();
        let pinned_top_ids = ctx.alloc_pinned((MAX_CUDA_BATCH * max_ku.max(16) * 4).max(4096))?;
        let wave_slots = MOE_STAGE_SLOTS / 2;
        let pinned_wave = ctx.alloc_pinned(wave_slots * slot_cap)?;
        let ev_router = CudaEvent::new_disable_timing(ctx)?;
        let promote_enabled = std::env::var("TM_CUDA_MOE_TIER3_PROMOTE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "no"
                )
            })
            .unwrap_or(true);
        Ok(Arc::new(Self {
            io_pool: tm_cpu::ThreadPool::new(io_threads),
            io_slots: Mutex::new(io_slots),
            pinned_top_ids: Mutex::new(pinned_top_ids),
            pinned_wave: Mutex::new(pinned_wave),
            wave_slot_cap: slot_cap,
            ev_router,
            promote_enabled,
            decode_steps: AtomicU64::new(0),
            decode_disk_miss_layers: AtomicU64::new(0),
            decode_misses: AtomicU64::new(0),
            decode_promotes: AtomicU64::new(0),
            prefill_disk_exps: AtomicU64::new(0),
            disk_bytes_read: AtomicU64::new(0),
        }))
    }

    pub(crate) fn snapshot(&self) -> Tier3StatsSnapshot {
        Tier3StatsSnapshot {
            decode_steps: self.decode_steps.load(Ordering::Relaxed),
            decode_disk_miss_layers: self.decode_disk_miss_layers.load(Ordering::Relaxed),
            decode_misses: self.decode_misses.load(Ordering::Relaxed),
            decode_promotes: self.decode_promotes.load(Ordering::Relaxed),
            prefill_disk_exps: self.prefill_disk_exps.load(Ordering::Relaxed),
            disk_bytes_read: self.disk_bytes_read.load(Ordering::Relaxed),
        }
    }

    /// Reads `(exp_id, dst_addr)` pairs concurrently (`QD <= 6`) via `O_DIRECT` (`DirectTensorReader`),
    /// coalescing contiguous `(exp_id, dst_addr)` runs up to 4 MiB per syscall (`0` OS page cache!).
    ///
    /// # Safety
    /// Caller guarantees every `(exp_id, dst_addr)` has a valid writable, pairwise-disjoint
    /// `exp_bytes`-byte destination buffer live for the duration of this call.
    pub(crate) unsafe fn read_experts_direct(
        &self,
        reader: &DirectTensorReader,
        base_off: usize,
        exp_bytes: usize,
        jobs: &[(usize, usize)],
    ) -> Result<(), CudaError> {
        if jobs.is_empty() || exp_bytes == 0 {
            return Ok(());
        }
        let mut slots_guard = self
            .io_slots
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 io_slots lock poisoned".into()))?;
        let n_slots = slots_guard.len();
        let n_workers = jobs.len().min(n_slots).clamp(1, 8);
        let jobs_per_w = jobs.len().div_ceil(n_workers);
        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        let max_coalesce_exps = (4 * 1024 * 1024usize / exp_bytes).clamp(1, 4);

        let mut slot_ptrs = [0usize; 8];
        for (dst, s) in slot_ptrs
            .iter_mut()
            .zip(slots_guard.iter_mut().take(n_workers))
        {
            *dst = (s as *mut PageAlignedSlot) as usize;
        }

        self.io_pool.parallel_for(n_workers, 1, |w_start, w_end| {
            for (w, &slot_ptr) in slot_ptrs.iter().enumerate().take(w_end).skip(w_start) {
                let j0 = w * jobs_per_w;
                let j1 = (j0 + jobs_per_w).min(jobs.len());
                if j0 >= j1 {
                    continue;
                }
                // SAFETY: Each `w` in `0..n_workers` exclusively owns `slot_ptr` inside `slots_guard`.
                let slot = unsafe { &mut *(slot_ptr as *mut PageAlignedSlot) };
                let mut i = j0;
                while i < j1 {
                    let (e0, d0) = jobs[i];
                    let mut run = 1usize;
                    while i + run < j1
                        && run < max_coalesce_exps
                        && jobs[i + run].0 == e0 + run
                        && jobs[i + run].1 == d0 + run * exp_bytes
                    {
                        run += 1;
                    }
                    let total_len = run * exp_bytes;
                    let f_off = (base_off + e0 * exp_bytes) as u64;
                    // SAFETY: Caller guarantees `[d0 .. d0 + total_len)` is valid, writable, and disjoint.
                    let dst = unsafe { core::slice::from_raw_parts_mut(d0 as *mut u8, total_len) };
                    if let Err(io_err) = reader.read_exact_uncached(f_off, dst, slot) {
                        if let Ok(mut g) = err_slot.lock()
                            && g.is_none()
                        {
                            *g = Some(format!(
                                "tier3 O_DIRECT read expert {e0}..{} at {f_off} ({total_len} B) failed: {io_err}",
                                e0 + run
                            ));
                        }
                        return;
                    }
                    i += run;
                }
            }
        });

        drop(slots_guard);
        if let Ok(mut g) = err_slot.lock()
            && let Some(msg) = g.take()
        {
            return Err(CudaError::InvalidDimensions(msg));
        }
        self.disk_bytes_read
            .fetch_add((jobs.len() * exp_bytes) as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Reads `(reader_ref, base_off, exp_bytes, dst_addr)` heterogeneous sub-tensor jobs in parallel
    /// (`QD <= 6`) so a decode miss fetches `gate`, `up`, and `down` concurrently in one disk round-trip!
    ///
    /// # Safety
    /// Caller guarantees every destination `[dst_addr .. dst_addr + exp_bytes)` is valid, writable,
    /// and pairwise disjoint for the duration of this call.
    pub(crate) unsafe fn read_subtensors_parallel(
        &self,
        jobs: &[(&DirectTensorReader, usize, usize, usize)],
    ) -> Result<(), CudaError> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut slots_guard = self
            .io_slots
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 io_slots lock poisoned".into()))?;
        let n_slots = slots_guard.len();
        let n_workers = jobs.len().min(n_slots).clamp(1, 8);
        let jobs_per_w = jobs.len().div_ceil(n_workers);
        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        let mut slot_ptrs = [0usize; 8];
        for (dst, s) in slot_ptrs
            .iter_mut()
            .zip(slots_guard.iter_mut().take(n_workers))
        {
            *dst = (s as *mut PageAlignedSlot) as usize;
        }

        let mut total_bytes = 0usize;
        for j in jobs {
            total_bytes += j.2;
        }

        self.io_pool.parallel_for(n_workers, 1, |w_start, w_end| {
            for (w, &slot_ptr) in slot_ptrs.iter().enumerate().take(w_end).skip(w_start) {
                let j0 = w * jobs_per_w;
                let j1 = (j0 + jobs_per_w).min(jobs.len());
                if j0 >= j1 {
                    continue;
                }
                // SAFETY: Each worker `w` has exclusive access to `slot_ptr` inside `slots_guard`.
                let slot = unsafe { &mut *(slot_ptr as *mut PageAlignedSlot) };
                for &(reader, f_off, len, dst_addr) in &jobs[j0..j1] {
                    if len == 0 {
                        continue;
                    }
                    // SAFETY: Caller guarantees pairwise-disjoint writable destination buffers.
                    let dst = unsafe { core::slice::from_raw_parts_mut(dst_addr as *mut u8, len) };
                    if let Err(io_err) = reader.read_exact_uncached(f_off as u64, dst, slot) {
                        if let Ok(mut g) = err_slot.lock()
                            && g.is_none()
                        {
                            *g = Some(format!(
                                "tier3 parallel O_DIRECT read at {f_off} ({len} B) failed: {io_err}"
                            ));
                        }
                        return;
                    }
                }
            }
        });

        drop(slots_guard);
        if let Ok(mut g) = err_slot.lock()
            && let Some(msg) = g.take()
        {
            return Err(CudaError::InvalidDimensions(msg));
        }
        self.disk_bytes_read
            .fetch_add(total_bytes as u64, Ordering::Relaxed);
        Ok(())
    }
}

pub(crate) struct Tier3LayerState {
    pub in_tier3: Vec<bool>,
    pub probation_hand: usize,
    pub host_slot_of_exp: Vec<i32>,
    pub host_exp_of_host: Vec<u32>,
    pub host_hit_counts: Vec<u32>,
    pub host_exp_offs: Vec<u32>,
    pub tier2_miss_ids: Vec<u32>,
    pub tier3_miss_ids: Vec<u32>,
    pub t2_stage_slot: Vec<i32>,
    pub stage_slot_scratch: Vec<i32>,
    pub active_mask: Vec<bool>,
}

pub(crate) struct Tier3LayerStore {
    pub shared: Arc<Tier3SharedIo>,
    pub host_slots: usize,
    #[allow(dead_code)]
    pub disk_slots_init: usize,
    pub gate_src: Option<(Arc<DirectTensorReader>, usize)>,
    pub up_src: (Arc<DirectTensorReader>, usize),
    pub down_src: (Arc<DirectTensorReader>, usize),
    pub state: Mutex<Tier3LayerState>,
}

/// Optional `DirectTensorReader` (`O_DIRECT`) file sources for zero-page-cache 3-tier loading & runtime (`ADR-048`).
#[derive(Clone)]
pub(crate) struct MoeDirectFileSrc {
    pub gate: Option<(Arc<DirectTensorReader>, usize)>,
    pub up: Option<(Arc<DirectTensorReader>, usize)>,
    pub down: Option<(Arc<DirectTensorReader>, usize)>,
}

pub(crate) struct CudaMoeLayer {
    pub cfg: SparseMoeConfig,
    pub host_mapped: bool,
    pub gate_inp: CudaMat,
    pub gate_inp_shexp: Option<CudaMat>,
    pub gate_inp_bias: Option<CudaBuffer>,
    pub exp_probs_b: Option<CudaBuffer>,
    pub experts: CudaPackedExperts,
    pub vram_cache: Option<CudaMoeVramCache>,
    pub shared_expert: Option<CudaSharedExpert>,
    pub tier3: Option<Tier3LayerStore>,
    pub hybrid_layer_id: Option<usize>,
}

// ============================================================================
// ADR-050: Optional CPU Hybrid Miss Pool (`TM_CUDA_HYBRID_CPU_MISS`)
// ============================================================================

pub(crate) const HYBRID_MAX_SLOTS: usize = 32;

/// Snapshot of optional CPU hybrid miss pool runtime counters (`ADR-050`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HybridMissStatsSnapshot {
    pub threads: usize,
    pub gpu_miss_num: u32,
    pub gpu_miss_den: u32,
    pub registered_layers: usize,
    pub layers_triggered: u64,
    pub cpu_miss_experts: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HybridCpuMissConfig {
    pub threads: usize,
    pub gpu_miss_num: u32,
    pub gpu_miss_den: u32,
    pub allow_3tier: bool,
}

static HYBRID_CPU_MISS_OVERRIDE: Mutex<Option<String>> = Mutex::new(None);

/// Sets an explicit process-wide `TM_CUDA_HYBRID_CPU_MISS` override from safe Rust (`tm-cli`
/// `--hybrid-cpu-miss` flag) without calling `unsafe std::env::set_var` (`AGENTS.md` Rule #2).
pub fn set_hybrid_cpu_miss_override(mode: Option<String>) {
    if let Ok(mut g) = HYBRID_CPU_MISS_OVERRIDE.lock() {
        *g = mode;
    }
}

impl HybridCpuMissConfig {
    /// Parses `TM_CUDA_HYBRID_CPU_MISS` (or explicit CLI override via `set_hybrid_cpu_miss_override`).
    /// Default (unset / `0` / `off`): `None` (preserves 100% `0-ULP` pure-GPU determinism).
    /// Supported forms: `1` / `auto` (`gpu = n_miss / 3`), `cpu` / `all` / `gpu0` (`0/1`),
    /// `half` (`1/2`), `quarter` (`1/4`), or `A/B`, with optional `+3tier` suffix (auto-skipped
    /// on 3-tier SSD mode unless `+3tier` is specified) and optional `:Nt` thread suffix (e.g. `cpu:3t`, `1+3tier:2t`).
    pub(crate) fn from_env() -> Option<Self> {
        let ovr = HYBRID_CPU_MISS_OVERRIDE.lock().ok().and_then(|g| g.clone());
        let raw = ovr.or_else(|| std::env::var("TM_CUDA_HYBRID_CPU_MISS").ok())?;
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() || matches!(s.as_str(), "0" | "off" | "false" | "no") {
            return None;
        }
        let mut threads_ovr: Option<usize> = None;
        let mode_raw = if let Some((left, right)) = s.split_once(':') {
            let r = right.trim().trim_end_matches('t');
            if let Ok(t) = r.parse::<usize>()
                && t >= 1
            {
                threads_ovr = Some(t.clamp(1, 32));
            }
            left.trim()
        } else {
            s.as_str()
        };
        let (mode_str, allow_3tier) = if let Some(stripped) = mode_raw.strip_suffix("+3tier") {
            (stripped.trim(), true)
        } else {
            (mode_raw, false)
        };
        let (gpu_miss_num, gpu_miss_den) = match mode_str {
            "1" | "on" | "true" | "auto" => (1u32, 3u32),
            "cpu" | "all" | "gpu0" => (0u32, 1u32),
            "half" => (1u32, 2u32),
            "quarter" => (1u32, 4u32),
            other => {
                if let Some((a, b)) = other.split_once('/')
                    && let (Ok(num), Ok(den)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
                    && den >= 1
                {
                    (num.min(den), den)
                } else {
                    (1u32, 3u32)
                }
            }
        };
        let threads = threads_ovr.unwrap_or_else(|| tm_cpu::recommended_threads().clamp(1, 16));
        Some(Self {
            threads,
            gpu_miss_num,
            gpu_miss_den,
            allow_3tier,
        })
    }
}

#[repr(C, align(128))]
struct MoeHybridHeader {
    // Cache line 0 (0..128): Host -> GPU control
    armed: AtomicU32,
    gpu_miss_num: u32,
    gpu_miss_den: u32,
    max_slots: u32,
    _pad0: [u32; 28],

    // Cache lines 1..4 (128..640): GPU -> Host miss request
    req_seq: AtomicU32,
    layer_idx: u32,
    n_tok: u32,
    n_cpu_miss: u32,
    ku: u32,
    d: u32,
    _pad1: [u32; 2],
    miss_ts: [u32; HYBRID_MAX_SLOTS],
    miss_hslot: [u32; HYBRID_MAX_SLOTS],
    miss_weight: [f32; HYBRID_MAX_SLOTS],
    _pad1_tail: [u32; 24],

    // Cache line 5 (640..768): Host -> GPU completion signal
    done_seq: AtomicU32,
    _pad2: [u32; 31],

    // Cache line 6 (768..896): GPU -> Host full-step completion signal
    step_done_seq: AtomicU32,
    _pad3: [u32; 31],

    // Cache line 7 (896..1024): Reserved / alignment padding to 1024 B
    _pad4: [u32; 32],
}

const _: () = assert!(core::mem::size_of::<MoeHybridHeader>() == 1024);

fn cuda_tag_to_cpu_dtype(tag: i32) -> Option<DType> {
    match tag {
        0 => Some(DType::F32),
        1 => Some(DType::F16),
        2 => Some(DType::Q4_0),
        3 => Some(DType::Q4_1),
        7 => Some(DType::Q5_1),
        8 => Some(DType::Q8_0),
        12 => Some(DType::Q4K),
        13 => Some(DType::Q5K),
        14 => Some(DType::Q6K),
        20 => Some(DType::Iq4Nl),
        30 => Some(DType::BF16),
        40 => Some(DType::NvFp4),
        42 => Some(DType::Q2_0),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct HybridLayerDesc {
    n_embd: usize,
    n_ff_exp: usize,
    gate_ptr: usize,
    gate_bytes: usize,
    gate_exp_bytes: usize,
    gate_dtype: Option<DType>,
    up_ptr: usize,
    up_bytes: usize,
    up_exp_bytes: usize,
    up_sub_off: usize,
    up_dtype: DType,
    down_ptr: usize,
    down_bytes: usize,
    down_exp_bytes: usize,
    down_dtype: DType,
}

struct HybridWorkerScratch {
    mv_scratch: MatvecScratch,
    exp_gate_all: Vec<f32>,
    exp_up_all: Vec<f32>,
    exp_out_all: Vec<f32>,
    last_req_seq: u32,
    host_step_seq: u32,
}

/// Zero-allocation, `CudaGraphExec`-compatible CPU hybrid miss pool (`ADR-050`).
pub(crate) struct HybridCpuMissEngine {
    pub cfg: HybridCpuMissConfig,
    pub mailbox: CudaBuffer,
    pub cpu_out_off_bytes: usize,
    pub gpu_top_ids: CudaBuffer,
    pub d_seq: CudaBuffer,
    pub d_active_seq: CudaBuffer,
    pub d_step_seq: CudaBuffer,
    layers: Vec<HybridLayerDesc>,
    pool: ThreadPool,
    kt: &'static KernelTable,
    scratch: Mutex<HybridWorkerScratch>,
    layers_triggered: AtomicU64,
    cpu_miss_experts: AtomicU64,
}

impl HybridCpuMissEngine {
    pub(crate) fn try_new(
        ctx: &CudaContext,
        kernels: &CudaKernels,
        n_embd: usize,
        max_n_ff_exp: usize,
        max_ku: usize,
        layers: &mut [&mut CudaMoeLayer],
    ) -> Result<Option<Self>, CudaError> {
        let Some(cfg) = HybridCpuMissConfig::from_env() else {
            return Ok(None);
        };
        if !kernels.has_hybrid_cpu_miss() || n_embd == 0 || max_n_ff_exp == 0 {
            return Ok(None);
        }
        let has_3tier_disk = layers.iter().any(|l| l.tier3.is_some());
        if has_3tier_disk && !cfg.allow_3tier {
            eprintln!(
                "[tm-cuda] hybrid CPU miss pool auto-skipped on 3-tier SSD mode (use +3tier suffix to force)"
            );
            return Ok(None);
        }

        let mut descs = Vec::new();
        for layer in layers.iter_mut() {
            if !layer.host_mapped {
                continue;
            }
            let n_ff = layer.cfg.n_ff_exp;
            let desc = match &layer.experts {
                CudaPackedExperts::Separate {
                    gate_exps,
                    gate_dtype,
                    gate_exp_bytes,
                    up_exps,
                    up_dtype,
                    up_exp_bytes,
                    down_exps,
                    down_dtype,
                    down_exp_bytes,
                    ..
                } => {
                    let Some(u_dt) = cuda_tag_to_cpu_dtype(*up_dtype) else {
                        continue;
                    };
                    let Some(d_dt) = cuda_tag_to_cpu_dtype(*down_dtype) else {
                        continue;
                    };
                    let (g_ptr, g_bytes, g_dt) = match gate_exps {
                        Some(ge) => {
                            let (Some(gp), Some(gdt)) =
                                (ge.host_mapped_ptr(), cuda_tag_to_cpu_dtype(*gate_dtype))
                            else {
                                continue;
                            };
                            (gp as usize, ge.byte_len(), Some(gdt))
                        }
                        None => (0usize, 0usize, None),
                    };
                    let (Some(up_p), Some(dn_p)) =
                        (up_exps.host_mapped_ptr(), down_exps.host_mapped_ptr())
                    else {
                        continue;
                    };
                    HybridLayerDesc {
                        n_embd,
                        n_ff_exp: n_ff,
                        gate_ptr: g_ptr,
                        gate_bytes: g_bytes,
                        gate_exp_bytes: *gate_exp_bytes,
                        gate_dtype: g_dt,
                        up_ptr: up_p as usize,
                        up_bytes: up_exps.byte_len(),
                        up_exp_bytes: *up_exp_bytes,
                        up_sub_off: 0,
                        up_dtype: u_dt,
                        down_ptr: dn_p as usize,
                        down_bytes: down_exps.byte_len(),
                        down_exp_bytes: *down_exp_bytes,
                        down_dtype: d_dt,
                    }
                }
                CudaPackedExperts::FusedGateUp {
                    gate_up_exps,
                    gate_up_dtype,
                    gate_up_exp_bytes,
                    half_exp_bytes,
                    down_exps,
                    down_dtype,
                    down_exp_bytes,
                    ..
                } => {
                    let (Some(gu_dt), Some(d_dt)) = (
                        cuda_tag_to_cpu_dtype(*gate_up_dtype),
                        cuda_tag_to_cpu_dtype(*down_dtype),
                    ) else {
                        continue;
                    };
                    let (Some(gu_p), Some(dn_p)) =
                        (gate_up_exps.host_mapped_ptr(), down_exps.host_mapped_ptr())
                    else {
                        continue;
                    };
                    HybridLayerDesc {
                        n_embd,
                        n_ff_exp: n_ff,
                        gate_ptr: gu_p as usize,
                        gate_bytes: gate_up_exps.byte_len(),
                        gate_exp_bytes: *gate_up_exp_bytes,
                        gate_dtype: Some(gu_dt),
                        up_ptr: gu_p as usize,
                        up_bytes: gate_up_exps.byte_len(),
                        up_exp_bytes: *gate_up_exp_bytes,
                        up_sub_off: *half_exp_bytes,
                        up_dtype: gu_dt,
                        down_ptr: dn_p as usize,
                        down_bytes: down_exps.byte_len(),
                        down_exp_bytes: *down_exp_bytes,
                        down_dtype: d_dt,
                    }
                }
            };
            let lid = descs.len();
            descs.push(desc);
            layer.hybrid_layer_id = Some(lid);
        }

        if descs.is_empty() {
            return Ok(None);
        }

        let max_tok_x = (MAX_SPEC_WINDOW + 1).max(4);
        let x_bytes = (max_tok_x * n_embd * 4).next_multiple_of(256);
        let cpu_out_off_bytes = core::mem::size_of::<MoeHybridHeader>() + x_bytes;
        let cpu_out_bytes = (HYBRID_MAX_SLOTS * n_embd * 4).next_multiple_of(256);
        let total_mb_bytes = cpu_out_off_bytes + cpu_out_bytes;

        let mailbox = ctx.alloc_host_mapped_zeroed(total_mb_bytes)?;
        let gpu_top_ids = ctx.alloc_zeroed((MAX_CUDA_BATCH * max_ku.max(16) * 4).max(256))?;
        let d_seq = ctx.alloc_zeroed(16)?;
        let d_active_seq = ctx.alloc_zeroed(16)?;
        let d_step_seq = ctx.alloc_zeroed(16)?;

        // Initialize mailbox control fields.
        if let Some(hp) = mailbox.host_mapped_ptr() {
            // SAFETY: `mailbox` is 4096-byte aligned and zeroed, >= 1024 bytes (`MoeHybridHeader`).
            let hdr = unsafe { &mut *hp.cast::<MoeHybridHeader>() };
            hdr.armed.store(0, Ordering::Relaxed);
            hdr.gpu_miss_num = cfg.gpu_miss_num;
            hdr.gpu_miss_den = cfg.gpu_miss_den;
            hdr.max_slots = HYBRID_MAX_SLOTS as u32;
        }

        let kt = tm_cpu::active_kernels();
        let pool = ThreadPool::new_pinned_per_core(cfg.threads);
        // `MatvecScratch` needs capacity for `n_embd` input + `HYBRID_MAX_SLOTS * max_n_ff_exp` intermediate.
        let mv_cols = n_embd.max(max_n_ff_exp) * (HYBRID_MAX_SLOTS + 1);
        let scratch = Mutex::new(HybridWorkerScratch {
            mv_scratch: MatvecScratch::new(mv_cols),
            exp_gate_all: vec![0.0f32; HYBRID_MAX_SLOTS * max_n_ff_exp],
            exp_up_all: vec![0.0f32; HYBRID_MAX_SLOTS * max_n_ff_exp],
            exp_out_all: vec![0.0f32; HYBRID_MAX_SLOTS * n_embd],
            last_req_seq: 0,
            host_step_seq: 0,
        });

        eprintln!(
            "[tm-cuda] hybrid CPU miss pool enabled: threads={} ({}), gpu_miss_ratio={}/{}, layers={}",
            cfg.threads,
            tm_cpu::effective_isa().name(),
            cfg.gpu_miss_num,
            cfg.gpu_miss_den,
            descs.len()
        );

        Ok(Some(Self {
            cfg,
            mailbox,
            cpu_out_off_bytes,
            gpu_top_ids,
            d_seq,
            d_active_seq,
            d_step_seq,
            layers: descs,
            pool,
            kt,
            scratch,
            layers_triggered: AtomicU64::new(0),
            cpu_miss_experts: AtomicU64::new(0),
        }))
    }

    #[inline]
    fn header(&self) -> &MoeHybridHeader {
        let hp = self
            .mailbox
            .host_mapped_ptr()
            .expect("hybrid mailbox is host-mapped");
        // SAFETY: `mailbox` is 4096-byte aligned and >= `sizeof(MoeHybridHeader)` for the lifetime of `self`.
        unsafe { &*hp.cast::<MoeHybridHeader>() }
    }

    #[inline]
    pub(crate) fn is_non_graph_armed(&self) -> bool {
        self.header().armed.load(Ordering::Relaxed) == 2
    }

    /// Arms mailbox for a `CudaGraphExec` step and returns the expected `step_done_seq`.
    pub(crate) fn arm_graph_step(&self) -> Result<u32, CudaError> {
        let mut ws = self
            .scratch
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("hybrid scratch lock poisoned".into()))?;
        ws.host_step_seq = ws.host_step_seq.wrapping_add(1);
        let expected = ws.host_step_seq;
        self.header().armed.store(1, Ordering::Release);
        Ok(expected)
    }

    /// Arms mailbox for non-graph per-layer servicing (`ADR-048` 3-Tier path).
    pub(crate) fn arm_non_graph(&self) {
        self.header().armed.store(2, Ordering::Release);
    }

    #[inline]
    pub(crate) fn disarm(&self) {
        self.header().armed.store(0, Ordering::Release);
    }

    pub(crate) fn snapshot(&self) -> HybridMissStatsSnapshot {
        HybridMissStatsSnapshot {
            threads: self.cfg.threads,
            gpu_miss_num: self.cfg.gpu_miss_num,
            gpu_miss_den: self.cfg.gpu_miss_den,
            registered_layers: self.layers.len(),
            layers_triggered: self.layers_triggered.load(Ordering::Relaxed),
            cpu_miss_experts: self.cpu_miss_experts.load(Ordering::Relaxed),
        }
    }

    fn eval_request_locked(&self, req_seq: u32, ws: &mut HybridWorkerScratch) {
        let hp = self
            .mailbox
            .host_mapped_ptr()
            .expect("hybrid mailbox is host-mapped");
        let hdr = self.header();
        let layer_idx = hdr.layer_idx as usize;
        let n_tok = hdr.n_tok as usize;
        let n_cpu = (hdr.n_cpu_miss as usize).min(HYBRID_MAX_SLOTS);
        let ku = (hdr.ku as usize).max(1);
        let d = hdr.d as usize;

        if n_cpu == 0 || layer_idx >= self.layers.len() || n_tok == 0 {
            hdr.done_seq.store(req_seq, Ordering::Release);
            return;
        }
        let desc = self.layers[layer_idx];
        debug_assert_eq!(d, desc.n_embd);
        let n_ff = desc.n_ff_exp;

        // SAFETY: `mailbox` payload starts at offset `1024` (`x_f32`) and `cpu_out_off_bytes` (`cpu_slot_outs`);
        // GPU published `req_seq` with `__threadfence_system()` and waits on `done_seq` before reading `cpu_slot_outs`.
        let (x_all, out_all_mb) = unsafe {
            let x_ptr = hp
                .add(core::mem::size_of::<MoeHybridHeader>())
                .cast::<f32>();
            let out_ptr = hp.add(self.cpu_out_off_bytes).cast::<f32>();
            (
                core::slice::from_raw_parts(x_ptr, n_tok * d),
                core::slice::from_raw_parts_mut(out_ptr, n_cpu * d),
            )
        };

        // Stack arrays (`0` heap allocations on token path!) for grouping by `tok` (`1..=4`).
        let mut tok_m_indices = [0usize; HYBRID_MAX_SLOTS];
        let mut slots_buf: [MoeExpertSlot<'_>; HYBRID_MAX_SLOTS] = [MoeExpertSlot {
            gate: None,
            up: (DType::F32, &[]),
            down: (DType::F32, &[]),
        }; HYBRID_MAX_SLOTS];

        for tok in 0..n_tok {
            let mut cnt = 0usize;
            for m in 0..n_cpu {
                let ts = hdr.miss_ts[m] as usize;
                if ts / ku != tok {
                    continue;
                }
                let hslot = hdr.miss_hslot[m] as usize;
                let u_off = hslot.saturating_mul(desc.up_exp_bytes) + desc.up_sub_off;
                let u_len = n_ff * desc.up_dtype.row_bytes(d);
                let d_off = hslot.saturating_mul(desc.down_exp_bytes);
                let d_len = d * desc.down_dtype.row_bytes(n_ff);
                if u_off + u_len > desc.up_bytes || d_off + d_len > desc.down_bytes {
                    continue;
                }
                let gate_opt = if let Some(g_dt) = desc.gate_dtype {
                    let g_off = hslot.saturating_mul(desc.gate_exp_bytes);
                    let g_len = n_ff * g_dt.row_bytes(d);
                    if g_off + g_len > desc.gate_bytes {
                        continue;
                    }
                    // SAFETY: `gate_ptr` points into pinned `DEVICEMAP` `CudaBuffer` live for the runner's lifetime;
                    // bounds verified above and GPU finished any prior swap before `__threadfence_system()`.
                    let g_slice = unsafe {
                        core::slice::from_raw_parts((desc.gate_ptr as *const u8).add(g_off), g_len)
                    };
                    Some((g_dt, g_slice))
                } else {
                    None
                };
                // SAFETY: `up_ptr` and `down_ptr` point into pinned `DEVICEMAP` `CudaBuffer`s; bounds verified above.
                let (u_slice, d_slice) = unsafe {
                    (
                        core::slice::from_raw_parts((desc.up_ptr as *const u8).add(u_off), u_len),
                        core::slice::from_raw_parts((desc.down_ptr as *const u8).add(d_off), d_len),
                    )
                };
                tok_m_indices[cnt] = m;
                slots_buf[cnt] = MoeExpertSlot {
                    gate: gate_opt,
                    up: (desc.up_dtype, u_slice),
                    down: (desc.down_dtype, d_slice),
                };
                cnt += 1;
            }
            if cnt == 0 {
                continue;
            }
            let xt = &x_all[tok * d..(tok + 1) * d];
            let ok = eval_moe_slots_parallel(
                &self.pool,
                self.kt,
                &slots_buf[..cnt],
                xt,
                d,
                n_ff,
                &mut ws.mv_scratch,
                &mut ws.exp_gate_all[..cnt * n_ff],
                &mut ws.exp_up_all[..cnt * n_ff],
                &mut ws.exp_out_all[..cnt * d],
            );
            for (j, &m) in tok_m_indices[..cnt].iter().enumerate() {
                let dst = &mut out_all_mb[m * d..(m + 1) * d];
                if ok {
                    let w = hdr.miss_weight[m];
                    let src = &ws.exp_out_all[j * d..(j + 1) * d];
                    for (o, &v) in dst.iter_mut().zip(src.iter()) {
                        *o = v * w;
                    }
                } else {
                    dst.fill(0.0);
                }
            }
        }

        self.layers_triggered.fetch_add(1, Ordering::Relaxed);
        self.cpu_miss_experts
            .fetch_add(n_cpu as u64, Ordering::Relaxed);
        hdr.done_seq.store(req_seq, Ordering::Release);
    }

    /// Services all layer miss requests emitted by a launched `CudaGraphExec` until
    /// `moe_hybrid_mark_step_done` publishes `expected_step_seq` (or stream finishes/errors).
    pub(crate) fn drain_until_step_done(
        &self,
        expected_step_seq: u32,
        ctx: &CudaContext,
    ) -> Result<(), CudaError> {
        struct DisarmGuard<'a>(&'a HybridCpuMissEngine);
        impl Drop for DisarmGuard<'_> {
            fn drop(&mut self) {
                self.0.pool.set_spin_hold(false);
                self.0.disarm();
            }
        }
        let _guard = DisarmGuard(self);
        tm_cpu::affinity::pin_current_thread_to_perf_slot(0, self.cfg.threads);
        self.pool.set_spin_hold(true);

        let mut ws = self
            .scratch
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("hybrid scratch lock poisoned".into()))?;
        let hdr = self.header();
        let mut spins = 0u32;
        loop {
            let req = hdr.req_seq.load(Ordering::Acquire);
            if req != ws.last_req_seq {
                ws.last_req_seq = req;
                self.eval_request_locked(req, &mut ws);
                spins = 0;
                continue;
            }
            if hdr.step_done_seq.load(Ordering::Acquire) == expected_step_seq {
                break;
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 0x3F_FFFF) == 0 && ctx.query_stream_ready()? {
                let req2 = hdr.req_seq.load(Ordering::Acquire);
                if req2 != ws.last_req_seq {
                    ws.last_req_seq = req2;
                    self.eval_request_locked(req2, &mut ws);
                }
                break;
            }
        }
        Ok(())
    }

    /// Services one layer's miss request on the non-graph (`ADR-048` 3-Tier) decode path.
    pub(crate) fn service_non_graph_layer(&self, ctx: &CudaContext) -> Result<(), CudaError> {
        let mut ws = self
            .scratch
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("hybrid scratch lock poisoned".into()))?;
        let hdr = self.header();
        let mut spins = 0u32;
        loop {
            let req = hdr.req_seq.load(Ordering::Acquire);
            if req != ws.last_req_seq {
                ws.last_req_seq = req;
                if hdr.n_cpu_miss > 0 {
                    self.eval_request_locked(req, &mut ws);
                }
                return Ok(());
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 0x3F_FFFF) == 0 && ctx.query_stream_ready()? {
                let req2 = hdr.req_seq.load(Ordering::Acquire);
                if req2 != ws.last_req_seq {
                    ws.last_req_seq = req2;
                    if hdr.n_cpu_miss > 0 {
                        self.eval_request_locked(req2, &mut ws);
                    }
                }
                return Ok(());
            }
        }
    }
}

pub(crate) struct CudaMoeScratch {
    pub logits: CudaBuffer,
    pub top_ids: CudaBuffer,
    pub top_weights: CudaBuffer,
    pub exp_offs: CudaBuffer,
    pub tile_offs: CudaBuffer,
    pub sorted_ts: CudaBuffer,
    pub exp_gate: CudaBuffer,
    pub exp_up: CudaBuffer,
    pub slot_outs: CudaBuffer,
    pub exp_xq: CudaBuffer,
    pub shexp_xq: CudaBuffer,
    pub shexp_gate: CudaBuffer,
    pub prefill_stage: Option<CudaMoePrefillStage>,
    pub hybrid_cpu_miss: Option<HybridCpuMissEngine>,
}

impl CudaMoeScratch {
    #[allow(dead_code)]
    pub(crate) fn alloc(
        ctx: &CudaContext,
        n_embd: usize,
        n_expert: usize,
        n_expert_used: usize,
        max_n_ff_exp: usize,
    ) -> Result<Self, CudaError> {
        Self::alloc_with_stage(ctx, n_embd, n_expert, n_expert_used, max_n_ff_exp, 0)
    }

    pub(crate) fn alloc_with_stage(
        ctx: &CudaContext,
        n_embd: usize,
        n_expert: usize,
        n_expert_used: usize,
        max_n_ff_exp: usize,
        max_offloaded_sub_exp_bytes: usize,
    ) -> Result<Self, CudaError> {
        Self::alloc_with_stage_opts(
            ctx,
            n_embd,
            n_expert,
            n_expert_used,
            max_n_ff_exp,
            max_offloaded_sub_exp_bytes,
            true,
        )
    }

    pub(crate) fn alloc_with_stage_opts(
        ctx: &CudaContext,
        n_embd: usize,
        n_expert: usize,
        n_expert_used: usize,
        max_n_ff_exp: usize,
        max_offloaded_sub_exp_bytes: usize,
        has_fused_gate_up: bool,
    ) -> Result<Self, CudaError> {
        let ne = n_expert.max(1);
        let ku = n_expert_used.max(1);
        let n_ff_exp = max_n_ff_exp.max(1);
        let max_q_cols = n_embd.max(n_ff_exp).next_multiple_of(32);
        let shexp_q_cols = max_q_cols.max(4 * n_ff_exp).next_multiple_of(32);
        let rows_slots = MAX_CUDA_BATCH * ku;
        let gate_mul = if has_fused_gate_up { 2usize } else { 1usize };
        let prefill_stage = if max_offloaded_sub_exp_bytes > 0 {
            let slot_cap_bytes = max_offloaded_sub_exp_bytes.next_multiple_of(16);
            let stage_buf = ctx.alloc_zeroed(MOE_STAGE_SLOTS * slot_cap_bytes)?;
            // Pin the 64-slot prefill wave buffer (`~72 MiB`) in L2 persisting cache on large-L2
            // Ada/Blackwell GPUs (`max_persisting_l2 >= 48 MiB`), preserving full streaming L2 on 40 MiB A100.
            if ctx.info().max_persisting_l2_bytes >= 48 * 1024 * 1024 {
                ctx.pin_l2_persisting(stage_buf.device_ptr(), stage_buf.byte_len());
            }
            Some(CudaMoePrefillStage {
                slot_cap_bytes,
                stage_buf,
                miss_exp_ids: ctx.alloc_zeroed(ne.max(512) * 4)?,
                stage_slot_of_exp: ctx.alloc_zeroed(ne.max(512) * 4)?,
                d_n_miss: ctx.alloc_zeroed(16)?,
                stage_ready: [
                    CudaEvent::new_disable_timing(ctx)?,
                    CudaEvent::new_disable_timing(ctx)?,
                ],
                compute_done: [
                    CudaEvent::new_disable_timing(ctx)?,
                    CudaEvent::new_disable_timing(ctx)?,
                ],
            })
        } else {
            None
        };
        Ok(Self {
            logits: ctx.alloc_zeroed(MAX_CUDA_BATCH * (ne + 1) * 4)?,
            top_ids: ctx.alloc_zeroed(rows_slots * 4)?,
            top_weights: ctx.alloc_zeroed(rows_slots * 4)?,
            exp_offs: ctx.alloc_zeroed((ne + 2) * 4)?,
            tile_offs: ctx.alloc_zeroed((ne + 2) * 4)?,
            sorted_ts: ctx.alloc_zeroed(rows_slots * 4)?,
            exp_gate: ctx.alloc_zeroed(rows_slots * gate_mul * n_ff_exp * 4)?,
            exp_up: ctx.alloc_zeroed(rows_slots * n_ff_exp * 4)?,
            slot_outs: ctx.alloc_zeroed(rows_slots * n_embd.max(1) * 4)?,
            exp_xq: ctx.alloc_zeroed(rows_slots * (max_q_cols / 32) * BLOCK_Q8_1_BYTES)?,
            shexp_xq: ctx.alloc_zeroed(MAX_CUDA_BATCH * (shexp_q_cols / 32) * BLOCK_Q8_1_BYTES)?,
            shexp_gate: ctx.alloc_zeroed(MAX_CUDA_BATCH * 4)?,
            prefill_stage,
            hybrid_cpu_miss: None,
        })
    }
}

#[inline]
pub(crate) fn is_q8_1_moe_dtype(dtype_tag: i32, cols: usize) -> bool {
    match dtype_tag {
        2 | 3 | 6 | 7 | 8 | 20 => cols.is_multiple_of(32),
        40 | 42 => cols.is_multiple_of(64),
        11..=14 | 23 => cols.is_multiple_of(256),
        _ => false,
    }
}

pub(crate) fn moe_weight_bytes(moe: &SparseMoeFfn<'_>) -> usize {
    let mut bytes = moe.gate_inp.bytes.len();
    match &moe.experts {
        PackedExperts::Separate {
            gate_exps,
            up_exps,
            down_exps,
            ..
        } => {
            bytes += gate_exps.map_or(0, |b| b.len()) + up_exps.len() + down_exps.len();
        }
        PackedExperts::FusedGateUp {
            gate_up_exps,
            down_exps,
            ..
        } => {
            bytes += gate_up_exps.len() + down_exps.len();
        }
    }
    if let Some(ref sh) = moe.shared_expert {
        bytes += sh.w_gate.bytes.len() + sh.w_up.bytes.len() + sh.w_down.bytes.len();
        if let Some(ref wgi) = sh.w_gate_inp_shexp {
            bytes += wgi.bytes.len();
        }
    }
    bytes
}

pub(crate) fn moe_expert_only_bytes(moe: &SparseMoeFfn<'_>) -> usize {
    match &moe.experts {
        PackedExperts::Separate {
            gate_exps,
            up_exps,
            down_exps,
            ..
        } => gate_exps.map_or(0, |b| b.len()) + up_exps.len() + down_exps.len(),
        PackedExperts::FusedGateUp {
            gate_up_exps,
            down_exps,
            ..
        } => gate_up_exps.len() + down_exps.len(),
    }
}

/// Decides how many trailing MoE layers (`0..=moe_exp_sizes.len()`) should place their expert
/// weight matrices in zero-copy device-mapped pinned DDR (`P2`: `TM_CUDA_MOE_HOST_OFFLOAD` or
/// automatic fallback when `needed_bytes > free_vram`).
#[allow(dead_code)]
pub(crate) fn plan_moe_host_offload_count(
    free_vram: usize,
    needed_bytes: usize,
    moe_exp_sizes: &[usize],
) -> usize {
    if moe_exp_sizes.is_empty() {
        return 0;
    }
    if let Ok(raw) = std::env::var("TM_CUDA_MOE_HOST_OFFLOAD") {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "true" | "all" | "yes") {
            return moe_exp_sizes.len();
        }
        if let Ok(n) = s.parse::<usize>() {
            return n.min(moe_exp_sizes.len());
        }
    }
    if needed_bytes <= free_vram {
        return 0;
    }
    moe_exp_sizes.len()
}

/// Plans `(host_mapped, vram_cache_slots)` for every MoE layer (`0..moe_exp_sizes.len()`).
///
/// Returns `None` if even offloading all eligible MoE experts cannot fit `needed_bytes` into
/// `free_vram` (allowing the caller to return `CudaError::OutOfDeviceMemory` before allocating!).
///
#[derive(Debug, Clone)]
pub(crate) enum ExpertProfile {
    /// `STRP` v1 (`Strata/tools/make_profile.py`) ranked `(layer, expert)` pairs (`0` = globally
    /// hottest across the entire model) plus per-`(layer, expert)` descending priority scores.
    RankedPairs {
        ranked: Vec<(u16, u16)>,
        scores: Vec<u64>,
    },
    /// Legacy `[n_layers * n_expert]` raw `u64` activation counts.
    Counts(Vec<u64>),
}

impl ExpertProfile {
    #[inline]
    pub(crate) fn layer_scores(&self, layer: usize, n_expert: usize) -> Option<&[u64]> {
        let s = match self {
            Self::RankedPairs { scores, .. } | Self::Counts(scores) => scores,
        };
        s.get(layer * n_expert..(layer + 1) * n_expert)
    }
}

/// Plans `(host_mapped, vram_cache_slots)` for every MoE layer (`0..moe_exp_sizes.len()`).
///
/// Returns `None` if even offloading all eligible MoE experts cannot fit `needed_bytes` into
/// `free_vram` (allowing the caller to return `CudaError::OutOfDeviceMemory` before allocating!).
///
/// When `needed_bytes > free_vram` (`ADR-032` / `ADR-033`), distributes the remaining VRAM budget
/// across **all** MoE layers in exact `STRP` v1 global rank order (or `profile_count / per_exp_bytes`
/// for raw count profiles), keeping an 8-slot per-layer floor.
pub(crate) fn plan_moe_layer_placement(
    free_vram: usize,
    needed_bytes: usize,
    moe_exp_sizes: &[usize],
    n_expert: usize,
    expert_profile: Option<&ExpertProfile>,
) -> Option<Vec<(bool, Option<usize>)>> {
    let m_layers = moe_exp_sizes.len();
    if m_layers == 0 || n_expert == 0 {
        return if needed_bytes <= free_vram {
            Some(Vec::new())
        } else {
            None
        };
    }

    let mut force_keep_host_mapped = false;
    let offload_start = if let Ok(raw) = std::env::var("TM_CUDA_MOE_HOST_OFFLOAD") {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "true" | "all" | "yes") {
            force_keep_host_mapped = true;
            0
        } else if let Ok(n) = s.parse::<usize>() {
            let k = n.min(m_layers);
            if k == 0 {
                return if needed_bytes <= free_vram {
                    Some(vec![(false, None); m_layers])
                } else {
                    None
                };
            }
            force_keep_host_mapped = true;
            m_layers - k
        } else if needed_bytes <= free_vram {
            return Some(vec![(false, None); m_layers]);
        } else {
            0
        }
    } else if needed_bytes <= free_vram {
        return Some(vec![(false, None); m_layers]);
    } else {
        0
    };

    let offloaded_max: usize = moe_exp_sizes[offload_start..].iter().sum();
    let min_vram_needed = needed_bytes.saturating_sub(offloaded_max);
    if min_vram_needed > free_vram {
        return None;
    }

    let raw_rem = free_vram.saturating_sub(min_vram_needed);
    let safety = (raw_rem / 64)
        .clamp(96 * 1024 * 1024, 192 * 1024 * 1024)
        .min(raw_rem);
    let rem_vram = raw_rem.saturating_sub(safety);
    let per_exp: Vec<usize> = moe_exp_sizes
        .iter()
        .map(|&sz| (sz / n_expert.max(1)).max(1))
        .collect();

    let mut out = vec![(false, None); m_layers];
    if let Ok(raw) = std::env::var("TM_CUDA_MOE_CACHE_EXPERTS") {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "0" | "off" | "false" | "no") {
            for item in &mut out[offload_start..] {
                *item = (true, Some(0));
            }
            return Some(out);
        }
        if let Ok(req_slots) = s.parse::<usize>() {
            let cap = if force_keep_host_mapped && n_expert > 1 {
                req_slots.min(n_expert - 1)
            } else {
                req_slots.min(n_expert)
            };
            let mut used = 0usize;
            for m in offload_start..m_layers {
                let avail_slots = (rem_vram.saturating_sub(used) / per_exp[m]).min(cap);
                used = used.saturating_add(avail_slots * per_exp[m]);
                if avail_slots >= n_expert && !force_keep_host_mapped {
                    out[m] = (false, None);
                } else {
                    out[m] = (true, Some(avail_slots));
                }
            }
            return Some(out);
        }
    }

    let max_slots_per_layer = if force_keep_host_mapped && needed_bytes <= free_vram {
        (n_expert / 2).clamp(1, 64).min(n_expert.saturating_sub(1))
    } else if force_keep_host_mapped {
        n_expert.saturating_sub(1)
    } else {
        n_expert
    };

    let mut slots = vec![0usize; m_layers];
    let mut used_vram = 0usize;
    let floor = 8usize.min(max_slots_per_layer);
    for _ in 0..floor {
        for m in offload_start..m_layers {
            if slots[m] < max_slots_per_layer && used_vram + per_exp[m] <= rem_vram {
                slots[m] += 1;
                used_vram += per_exp[m];
            }
        }
    }

    match expert_profile {
        Some(ExpertProfile::RankedPairs { ranked, .. }) => {
            let mut seen_in_layer = vec![0usize; m_layers];
            for &(l_u16, e_u16) in ranked {
                let m = l_u16 as usize;
                if m < offload_start || m >= m_layers || (e_u16 as usize) >= n_expert {
                    continue;
                }
                seen_in_layer[m] += 1;
                if seen_in_layer[m] <= slots[m] {
                    continue;
                }
                if slots[m] < max_slots_per_layer && used_vram + per_exp[m] <= rem_vram {
                    slots[m] += 1;
                    used_vram += per_exp[m];
                }
            }
            // Top up any leftover VRAM (e.g. if a partial profile ranked fewer pairs than fit).
            loop {
                let mut progressed = false;
                for m in offload_start..m_layers {
                    if slots[m] < max_slots_per_layer && used_vram + per_exp[m] <= rem_vram {
                        slots[m] += 1;
                        used_vram += per_exp[m];
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }
        }
        Some(ExpertProfile::Counts(prof)) if prof.len() >= m_layers * n_expert => {
            let mut cands: Vec<(f64, usize)> =
                Vec::with_capacity((m_layers - offload_start) * max_slots_per_layer);
            for m in offload_start..m_layers {
                let mut row_counts: Vec<u64> = prof[m * n_expert..(m + 1) * n_expert].to_vec();
                row_counts.sort_unstable_by(|a, b| b.cmp(a));
                let inv_bytes = 1.0 / (per_exp[m] as f64);
                for &cnt in row_counts
                    .iter()
                    .take(max_slots_per_layer)
                    .skip(slots[m].min(max_slots_per_layer))
                {
                    cands.push(((cnt as f64) * inv_bytes, m));
                }
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_score, m) in cands {
                if slots[m] < max_slots_per_layer && used_vram + per_exp[m] <= rem_vram {
                    slots[m] += 1;
                    used_vram += per_exp[m];
                }
            }
        }
        _ => loop {
            let mut progressed = false;
            for m in offload_start..m_layers {
                if slots[m] < max_slots_per_layer && used_vram + per_exp[m] <= rem_vram {
                    slots[m] += 1;
                    used_vram += per_exp[m];
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        },
    }

    for m in offload_start..m_layers {
        if slots[m] >= n_expert && !force_keep_host_mapped {
            out[m] = (false, None);
        } else {
            out[m] = (true, Some(slots[m]));
        }
    }
    Some(out)
}

/// `ADR-048`: Plans Tier-2 (`DEVICEMAP` pinned DRAM) expert slot counts per offloaded MoE layer
/// within the safe physical host RAM budget (`TM_CUDA_MOE_RAM_MIB` or automatic probe with
/// `>= 1.5–2.5 GiB` free DRAM safety cushion so Linux never touches swap or triggers OOM).
///
/// Returns `(host_slots_per_layer, disk_offloaded_layer_count)` where any remaining
/// `n_expert - vram_slots[m] - host_slots[m]` experts stay on Tier-3 (`DISK O_DIRECT`).
pub(crate) fn plan_moe_host_dram_slots(
    moe_placement: &[(bool, Option<usize>)],
    moe_exp_sizes: &[usize],
    n_expert: usize,
    expert_profile: Option<&ExpertProfile>,
    extra_ram_reserve_bytes: usize,
) -> (Vec<usize>, usize) {
    let m_layers = moe_exp_sizes.len();
    let mut host_slots = vec![0usize; m_layers];
    if m_layers == 0 || n_expert == 0 {
        return (host_slots, 0);
    }

    let mut vram_slots = vec![n_expert; m_layers];
    let mut needed_host_bytes = 0usize;
    let mut per_exp = vec![1usize; m_layers];
    for m in 0..m_layers {
        per_exp[m] = (moe_exp_sizes[m] / n_expert.max(1)).max(1);
        let (hm, ovr) = moe_placement.get(m).copied().unwrap_or((false, None));
        if hm {
            let s = ovr.unwrap_or(0).min(n_expert);
            vram_slots[m] = s;
            let rem = n_expert.saturating_sub(s);
            host_slots[m] = rem;
            needed_host_bytes = needed_host_bytes
                .saturating_add(rem.saturating_mul(per_exp[m]))
                .saturating_add(3 * 4096);
        }
    }
    if needed_host_bytes == 0 {
        return (host_slots, 0);
    }

    let sys_mem = tm_core::probe_system_memory().ok();
    let explicit_budget: Option<usize> =
        std::env::var("TM_CUDA_MOE_RAM_MIB").ok().and_then(|raw| {
            let s = raw.trim().to_ascii_lowercase();
            if matches!(s.as_str(), "0" | "off" | "false" | "no") {
                Some(0)
            } else if s == "auto" {
                None
            } else {
                s.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|mib| (mib * 1024.0 * 1024.0) as usize)
            }
        });

    let auto_budget = match sys_mem {
        Some(mem) => {
            let total = mem.total_bytes as usize;
            let avail = mem.available_bytes as usize;
            let safety_floor = (total / 6)
                .clamp(1536 * 1024 * 1024, 2560 * 1024 * 1024)
                .saturating_add(extra_ram_reserve_bytes);
            avail.saturating_sub(safety_floor)
        }
        None => usize::MAX,
    };

    if explicit_budget.is_none() && needed_host_bytes <= auto_budget {
        return (host_slots, 0);
    }

    let dram_budget = match explicit_budget {
        Some(req) => {
            if let Some(mem) = sys_mem {
                let hard_cap = (mem.available_bytes as usize).saturating_sub(
                    (1024 * 1024 * 1024usize).saturating_add(extra_ram_reserve_bytes),
                );
                req.min(hard_cap)
            } else {
                req
            }
        }
        None => auto_budget,
    };

    host_slots.fill(0);
    let mut used = 0usize;
    let align_pad = 3 * 4096usize;
    let mut cap_rem = vec![0usize; m_layers];
    for m in 0..m_layers {
        let (hm, _) = moe_placement.get(m).copied().unwrap_or((false, None));
        if hm {
            cap_rem[m] = n_expert.saturating_sub(vram_slots[m]);
        }
    }

    match expert_profile {
        Some(ExpertProfile::RankedPairs { ranked, .. }) => {
            let mut seen_in_layer = vec![0usize; m_layers];
            for &(l_u16, e_u16) in ranked {
                let m = l_u16 as usize;
                if m >= m_layers || (e_u16 as usize) >= n_expert || cap_rem[m] == 0 {
                    continue;
                }
                seen_in_layer[m] += 1;
                if seen_in_layer[m] <= vram_slots[m] {
                    continue;
                }
                if host_slots[m] < cap_rem[m] {
                    let add_b = per_exp[m] + if host_slots[m] == 0 { align_pad } else { 0 };
                    if used.saturating_add(add_b) <= dram_budget {
                        host_slots[m] += 1;
                        used = used.saturating_add(add_b);
                    }
                }
            }
            loop {
                let mut progressed = false;
                for m in 0..m_layers {
                    if host_slots[m] < cap_rem[m] {
                        let add_b = per_exp[m] + if host_slots[m] == 0 { align_pad } else { 0 };
                        if used.saturating_add(add_b) <= dram_budget {
                            host_slots[m] += 1;
                            used = used.saturating_add(add_b);
                            progressed = true;
                        }
                    }
                }
                if !progressed {
                    break;
                }
            }
        }
        _ => loop {
            let mut progressed = false;
            for m in 0..m_layers {
                if host_slots[m] < cap_rem[m] {
                    let add_b = per_exp[m] + if host_slots[m] == 0 { align_pad } else { 0 };
                    if used.saturating_add(add_b) <= dram_budget {
                        host_slots[m] += 1;
                        used = used.saturating_add(add_b);
                        progressed = true;
                    }
                }
            }
            if !progressed {
                break;
            }
        },
    }

    let mut disk_layers = 0usize;
    for m in 0..m_layers {
        let (hm, _) = moe_placement.get(m).copied().unwrap_or((false, None));
        if hm && vram_slots[m] + host_slots[m] < n_expert {
            disk_layers += 1;
        }
    }
    (host_slots, disk_layers)
}

fn alloc_expert_buf(
    ctx: &CudaContext,
    bytes: &[u8],
    host_mapped: bool,
) -> Result<CudaBuffer, CudaError> {
    if host_mapped {
        ctx.alloc_host_mapped_from_bytes(bytes)
    } else {
        ctx.alloc_from_bytes(bytes)
    }
}

fn plan_moe_vram_cache_slots(
    ctx: &CudaContext,
    moe: &SparseMoeFfn<'_>,
    host_mapped: bool,
) -> usize {
    if !host_mapped || moe.cfg.n_expert == 0 {
        return 0;
    }
    if let Ok(raw) = std::env::var("TM_CUDA_MOE_CACHE_EXPERTS") {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "0" | "off" | "false" | "no") {
            return 0;
        }
        if let Ok(n) = s.parse::<usize>() {
            return n.min(moe.cfg.n_expert);
        }
    }
    let exp_total = moe_expert_only_bytes(moe);
    let per_exp = (exp_total / moe.cfg.n_expert.max(1)).max(1);
    let default_slots = (moe.cfg.n_expert / 4).clamp(4, 64).min(moe.cfg.n_expert);
    if let Ok((free_vram, _)) = ctx.mem_info() {
        let reserve = 256 * 1024 * 1024usize;
        if free_vram > reserve {
            let max_fit = (free_vram - reserve) / (per_exp * 4).max(1);
            return default_slots.min(max_fit);
        }
    }
    0
}

fn rank_moe_experts(moe: &SparseMoeFfn<'_>, profile_row: Option<&[u64]>) -> Vec<usize> {
    let ne = moe.cfg.n_expert;
    let mut order: Vec<usize> = (0..ne).collect();
    if let Some(prof) = profile_row
        && prof.len() >= ne
    {
        order.sort_by(|&a, &c| prof[c].cmp(&prof[a]).then_with(|| a.cmp(&c)));
    } else if let Some(ref b) = moe.exp_probs_b
        && b.len() >= ne
    {
        order.sort_by(|&a, &c| b[c].total_cmp(&b[a]).then_with(|| a.cmp(&c)));
    } else if moe.gate_inp.rows >= ne && moe.gate_inp.cols > 0 {
        // `ADR-044` (`P0-3`): Static router-row L2 norm seeding when no external `STRP` profile
        // is present, placing high-variance/high-activation experts into VRAM from step 0!
        let cols = moe.gate_inp.cols;
        let rb = moe.gate_inp.dtype.row_bytes(cols);
        if moe.gate_inp.bytes.len() >= ne.saturating_mul(rb) {
            let mut row_f32 = vec![0.0f32; cols];
            let mut norms = vec![0.0f64; ne];
            for (e, slot) in norms.iter_mut().enumerate() {
                let raw = &moe.gate_inp.bytes[e * rb..(e + 1) * rb];
                dequantize_row_bytes(moe.gate_inp.dtype, raw, &mut row_f32);
                *slot = row_f32
                    .iter()
                    .map(|&v| {
                        let vf = f64::from(v);
                        vf * vf
                    })
                    .sum();
            }
            order.sort_by(|&a, &c| norms[c].total_cmp(&norms[a]).then_with(|| a.cmp(&c)));
        }
    }
    order
}

/// Optional `(open_shard_file, tensor_file_offset_bytes)` descriptors for zero-fault parallel
/// `pread64` (`FileExt::read_at`) expert loading (`ADR-045` `P2-2`).
#[derive(Clone, Copy, Default)]
pub(crate) struct MoeTensorFileSrc<'a> {
    pub gate: Option<(&'a std::fs::File, usize)>,
    pub up: Option<(&'a std::fs::File, usize)>,
    pub down: Option<(&'a std::fs::File, usize)>,
}

/// Reusable multi-layer MoE loading accelerator (`ADR-045` `P2-2`):
/// - `arena`: single contiguous `CU_MEMHOSTALLOC_DEVICEMAP` slab shared across all offloaded layers;
/// - `pinned_stage`: reusable page-locked host staging buffer for zero-heap-alloc async H2D DMA;
/// - `pool`: persistent worker thread pool for parallel `pread64` / scatter-gather across all layers.
pub(crate) struct MoeLoadAccel {
    pub arena: Option<std::sync::Arc<crate::driver::CudaHostMappedArena>>,
    pub pinned_stage: Option<crate::driver::CudaPinnedBuffer>,
    pub pool: tm_cpu::ThreadPool,
}

fn scatter_gather_experts_into(
    dst: &mut [u8],
    src: &[u8],
    file_src: Option<(&std::fs::File, usize)>,
    exp_bytes: usize,
    indices: &[usize],
    pool: &tm_cpu::ThreadPool,
) -> Result<(), CudaError> {
    let total_bytes = indices.len().saturating_mul(exp_bytes);
    if total_bytes == 0 || exp_bytes == 0 {
        return Ok(());
    }
    debug_assert_eq!(dst.len(), total_bytes);
    let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let exps_per_chunk = indices.len().div_ceil(pool.num_threads() * 2).max(1);
    let step_bytes = exps_per_chunk * exp_bytes;
    pool.parallel_chunks_mut(dst, step_bytes, |chunk_idx, dst_chunk| {
        let i_start = chunk_idx * exps_per_chunk;
        let i_end = (i_start + exps_per_chunk).min(indices.len());
        let sub_idx = &indices[i_start..i_end];
        #[cfg(unix)]
        if let Some((file, base_off)) = file_src {
            use std::os::unix::fs::FileExt;
            for (k, &e) in sub_idx.iter().enumerate() {
                let d_off = k * exp_bytes;
                let f_off = (base_off + e * exp_bytes) as u64;
                if let Err(io_err) =
                    file.read_exact_at(&mut dst_chunk[d_off..d_off + exp_bytes], f_off)
                {
                    if let Ok(mut g) = err_slot.lock()
                        && g.is_none()
                    {
                        *g = Some(format!(
                            "pread64 expert {e} at offset {f_off} ({exp_bytes} B) failed: {io_err}"
                        ));
                    }
                    return;
                }
            }
            return;
        }
        let _ = file_src;
        for (k, &e) in sub_idx.iter().enumerate() {
            let s_off = e * exp_bytes;
            let d_off = k * exp_bytes;
            dst_chunk[d_off..d_off + exp_bytes].copy_from_slice(&src[s_off..s_off + exp_bytes]);
        }
    });
    if let Ok(mut g) = err_slot.lock()
        && let Some(msg) = g.take()
    {
        return Err(CudaError::InvalidDimensions(msg));
    }
    Ok(())
}

fn copy_vram_expert_slots_with_accel(
    ctx: &CudaContext,
    src: &[u8],
    file_src: Option<(&std::fs::File, usize)>,
    exp_bytes: usize,
    chosen: &[usize],
    accel: Option<&mut MoeLoadAccel>,
) -> Result<CudaBuffer, CudaError> {
    let total_bytes = chosen.len().saturating_mul(exp_bytes);
    if total_bytes == 0 {
        return ctx.alloc_zeroed(16);
    }
    if let Some(ac) = accel {
        if let Some(ref mut pinned) = ac.pinned_stage
            && pinned.byte_len() >= total_bytes
        {
            scatter_gather_experts_into(
                &mut pinned.as_mut_slice()[..total_bytes],
                src,
                file_src,
                exp_bytes,
                chosen,
                &ac.pool,
            )?;
            let dev = ctx.alloc_uninit(total_bytes)?;
            dev.copy_from_pinned_async(0, pinned, 0, total_bytes)?;
            ctx.synchronize()?;
            return Ok(dev);
        }
        let mut init = vec![0u8; total_bytes];
        scatter_gather_experts_into(&mut init, src, file_src, exp_bytes, chosen, &ac.pool)?;
        return ctx.alloc_from_bytes(&init);
    }
    let mut init = Vec::with_capacity(total_bytes);
    for &e in chosen {
        init.extend_from_slice(&src[e * exp_bytes..(e + 1) * exp_bytes]);
    }
    ctx.alloc_from_bytes(&init)
}

/// `ADR-045` v2 (`P2-2`): Single-pass sequential ascending-offset (`e = 0..ne`) scatter-route
/// loader that reads every expert once in contiguous ascending file order (`n_stripes <= 4`),
/// routing hot experts directly into `pinned_stage` (`vram_slot = slot_of_exp[e] >= 0`) and cold
/// experts directly into the single contiguous `CudaHostMappedArena` (`host_slot = -1 - slot`),
/// then uploading the hot VRAM cache via true async pinned DMA (`0` random seeks, `0` second pass,
/// `0` intermediate `Vec<u8>`, `0` user `mmap` page faults!).
#[allow(clippy::too_many_arguments)]
fn load_compact_moe_proj_single_pass(
    ctx: &CudaContext,
    src: &[u8],
    file_src: Option<(&std::fs::File, usize)>,
    direct_src: Option<(&DirectTensorReader, usize)>,
    exp_bytes: usize,
    ne: usize,
    slots: usize,
    host_slots: usize,
    slot_of_exp: &[i32],
    ac: &mut MoeLoadAccel,
) -> Result<(CudaBuffer, CudaBuffer), CudaError> {
    let host_total = host_slots.saturating_mul(exp_bytes);
    let vram_total = slots.saturating_mul(exp_bytes);
    let (host_buf, host_base_addr) = if host_total > 0 {
        let arena = ac
            .arena
            .as_ref()
            .ok_or_else(|| CudaError::InvalidDimensions("missing arena".into()))?;
        let (buf, sub_ptr) = arena.sub_alloc_raw(host_total)?;
        (buf, sub_ptr as usize)
    } else {
        (ctx.alloc_zeroed(16)?, 0usize)
    };

    let use_pinned = ac
        .pinned_stage
        .as_ref()
        .is_some_and(|p| p.byte_len() >= vram_total);
    let mut fallback_vram: Vec<u8> = if use_pinned {
        Vec::new()
    } else {
        vec![0u8; vram_total]
    };
    let vram_base_addr = if use_pinned {
        ac.pinned_stage
            .as_mut()
            .expect("checked Some")
            .as_mut_slice()
            .as_mut_ptr() as usize
    } else {
        fallback_vram.as_mut_ptr() as usize
    };

    let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let n_stripes = ac.pool.num_threads().clamp(1, 4).min(ne.max(1));
    let exps_per_stripe = ne.div_ceil(n_stripes).max(1);
    ac.pool.parallel_for(n_stripes, 1, |s_start, s_end| {
        let mut o_direct_slot = if direct_src.is_some() {
            Some(PageAlignedSlot::new(exp_bytes.max(4096) + 8192))
        } else {
            None
        };
        for stripe in s_start..s_end {
            let e_start = stripe * exps_per_stripe;
            let e_end = (e_start + exps_per_stripe).min(ne);
            for (e, &slot_i32) in slot_of_exp
                .iter()
                .enumerate()
                .take(e_end)
                .skip(e_start)
            {
                let (dst_addr, dst_ok) = if slot_i32 >= 0 {
                    let sv = slot_i32 as usize;
                    (vram_base_addr + sv * exp_bytes, sv < slots)
                } else {
                    let sh = (-1 - slot_i32) as usize;
                    (host_base_addr + sh * exp_bytes, sh < host_slots && host_base_addr != 0)
                };
                if !dst_ok {
                    continue;
                }
                // SAFETY: `slot_of_exp` maps active resident experts bijectively onto `0..slots` (VRAM)
                // and `0..host_slots` (Host), so every `e` writes to a pairwise-disjoint `exp_bytes`
                // slice inside `vram_base_addr` or `host_base_addr` with no aliasing across workers.
                let dst = unsafe { core::slice::from_raw_parts_mut(dst_addr as *mut u8, exp_bytes) };
                if let (Some((rdr, base_off)), Some(io_sl)) = (direct_src, o_direct_slot.as_mut()) {
                    let f_off = (base_off + e * exp_bytes) as u64;
                    if let Err(io_err) = rdr.read_exact_uncached(f_off, dst, io_sl) {
                        if let Ok(mut g) = err_slot.lock()
                            && g.is_none()
                        {
                            *g = Some(format!(
                                "single-pass O_DIRECT expert {e} at {f_off} ({exp_bytes} B) failed: {io_err}"
                            ));
                        }
                        return;
                    }
                    continue;
                }
                #[cfg(unix)]
                if let Some((file, base_off)) = file_src {
                    use std::os::unix::fs::FileExt;
                    let f_off = (base_off + e * exp_bytes) as u64;
                    if let Err(io_err) = file.read_exact_at(dst, f_off) {
                        if let Ok(mut g) = err_slot.lock()
                            && g.is_none()
                        {
                            *g = Some(format!(
                                "single-pass pread64 expert {e} at {f_off} ({exp_bytes} B) failed: {io_err}"
                            ));
                        }
                        return;
                    }
                    continue;
                }
                let _ = file_src;
                dst.copy_from_slice(&src[e * exp_bytes..(e + 1) * exp_bytes]);
            }
        }
    });
    if let Ok(mut g) = err_slot.lock()
        && let Some(msg) = g.take()
    {
        return Err(CudaError::InvalidDimensions(msg));
    }

    let vram_buf = if vram_total == 0 {
        ctx.alloc_zeroed(16)?
    } else if use_pinned {
        let pinned = ac.pinned_stage.as_ref().expect("checked Some");
        let dev = ctx.alloc_uninit(vram_total)?;
        dev.copy_from_pinned_async(0, pinned, 0, vram_total)?;
        ctx.synchronize()?;
        dev
    } else {
        ctx.alloc_from_bytes(&fallback_vram)?
    };
    Ok((host_buf, vram_buf))
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn upload_moe_experts_and_cache(
    ctx: &CudaContext,
    moe: &SparseMoeFfn<'_>,
    n_embd: usize,
    host_mapped_req: bool,
    cache_slots_override: Option<usize>,
    host_slots_override: Option<usize>,
    profile_row: Option<&[u64]>,
    mut accel: Option<&mut MoeLoadAccel>,
    file_srcs: Option<MoeTensorFileSrc<'_>>,
    direct_srcs: Option<&MoeDirectFileSrc>,
    tier3_shared: Option<&Arc<Tier3SharedIo>>,
) -> Result<
    (
        bool,
        CudaPackedExperts,
        Option<CudaMoeVramCache>,
        Option<Tier3LayerStore>,
    ),
    CudaError,
> {
    let ne = moe.cfg.n_expert;
    let n_ff_exp = moe.cfg.n_ff_exp;
    let slots = if host_mapped_req {
        match cache_slots_override {
            Some(s) => s.min(ne),
            None => plan_moe_vram_cache_slots(ctx, moe, true),
        }
    } else {
        ne
    };
    let host_mapped = host_mapped_req && slots < ne;
    let max_non_vram = ne.saturating_sub(slots);
    let planned_host_slots = if host_mapped {
        host_slots_override
            .map(|h| h.min(max_non_vram))
            .unwrap_or(max_non_vram)
    } else {
        0
    };
    let disk_slots = if host_mapped {
        max_non_vram.saturating_sub(planned_host_slots)
    } else {
        0
    };
    let has_tier3 = disk_slots > 0 && tier3_shared.is_some() && direct_srcs.is_some();
    let can_compact_host = host_mapped
        && slots > 0
        && slots < ne
        && (planned_host_slots > 0 || has_tier3)
        && ctx.get_function("moe_cache_tick_decide").is_ok()
        && ctx.get_function("moe_cache_exec_swap").is_ok();

    let order = if host_mapped && (slots > 0 || has_tier3) && slots < ne {
        rank_moe_experts(moe, profile_row)
    } else {
        Vec::new()
    };
    let all_indices: Vec<usize> = if host_mapped && !can_compact_host && !has_tier3 {
        (0..ne).collect()
    } else {
        Vec::new()
    };
    let f_gate = file_srcs.and_then(|f| f.gate);
    let f_up = file_srcs.and_then(|f| f.up);
    let f_down = file_srcs.and_then(|f| f.down);
    let d_gate = direct_srcs
        .and_then(|d| d.gate.as_ref())
        .map(|(r, o)| (r.as_ref(), *o));
    let d_up = direct_srcs
        .and_then(|d| d.up.as_ref())
        .map(|(r, o)| (r.as_ref(), *o));
    let d_down = direct_srcs
        .and_then(|d| d.down.as_ref())
        .map(|(r, o)| (r.as_ref(), *o));

    // Pre-build Tier-1 (VRAM), Tier-2 (DRAM), and Tier-3 (DISK) routing tables before disk I/O
    // so `load_compact_moe_proj_single_pass` streams ONLY Tier-1 + Tier-2 in ascending file order!
    let mut slot_of_exp_host = Vec::new();
    let mut exp_of_slot_host = Vec::new();
    let mut exp_of_host_slot_host = Vec::new();
    let mut hit_counts_host = Vec::new();
    let mut in_tier3_host = vec![false; ne];
    let mut host_slots = 0usize;
    if host_mapped && (slots > 0 || has_tier3) && slots < ne {
        let chosen_vram = &order[..slots];
        let chosen_host = &order[slots..slots + planned_host_slots];
        let chosen_disk = &order[slots + planned_host_slots..ne];
        host_slots = chosen_host.len();
        slot_of_exp_host = vec![-1i32; ne];
        exp_of_slot_host = vec![0u32; slots.max(1)];
        exp_of_host_slot_host = vec![0u32; host_slots.max(1)];
        hit_counts_host = vec![0u32; ne + 1];

        let core_slots = (slots * 88) / 100;
        let tail_span = slots.saturating_sub(core_slots).max(1);
        for (s_v, &e) in chosen_vram.iter().enumerate() {
            slot_of_exp_host[e] = s_v as i32;
            exp_of_slot_host[s_v] = e as u32;
            if profile_row.is_some() {
                let bonus = if s_v < core_slots {
                    (64u32 + ((core_slots - s_v) * 128 / core_slots.max(1)) as u32) | 0x40000000u32
                } else {
                    4u32 + ((slots.saturating_sub(s_v)) * 10 / tail_span) as u32
                };
                hit_counts_host[e] = bonus;
            } else {
                hit_counts_host[e] = if s_v < (slots * 3) / 4 { 2u32 } else { 0u32 };
            }
        }
        for (s_h, &e) in chosen_host.iter().enumerate() {
            slot_of_exp_host[e] = if can_compact_host || has_tier3 {
                -1 - (s_h as i32)
            } else {
                -1 - (e as i32)
            };
            exp_of_host_slot_host[s_h] = e as u32;
        }
        for &e in chosen_disk {
            slot_of_exp_host[e] = -1 - (host_slots as i32) - (e as i32);
            in_tier3_host[e] = true;
        }
    }

    let use_single_pass = (can_compact_host || has_tier3)
        && accel
            .as_ref()
            .is_some_and(|ac| ac.arena.is_some() || host_slots == 0);

    let (experts, vram_caches) = if use_single_pass {
        let ac = accel.as_deref_mut().expect("checked Some");
        match &moe.experts {
            PackedExperts::Separate {
                gate_exps,
                gate_dtype,
                gate_exp_bytes,
                up_exps,
                up_dtype,
                up_exp_bytes,
                down_exps,
                down_dtype,
                down_exp_bytes,
            } => {
                let (hg, vg) = match gate_exps {
                    Some(b) => {
                        let (h, v) = load_compact_moe_proj_single_pass(
                            ctx,
                            b,
                            f_gate,
                            d_gate,
                            *gate_exp_bytes,
                            ne,
                            slots,
                            host_slots,
                            &slot_of_exp_host,
                            ac,
                        )?;
                        (Some(h), Some(v))
                    }
                    None => (None, None),
                };
                let (hu, vu) = load_compact_moe_proj_single_pass(
                    ctx,
                    up_exps,
                    f_up,
                    d_up,
                    *up_exp_bytes,
                    ne,
                    slots,
                    host_slots,
                    &slot_of_exp_host,
                    ac,
                )?;
                let (hd, vd) = load_compact_moe_proj_single_pass(
                    ctx,
                    down_exps,
                    f_down,
                    d_down,
                    *down_exp_bytes,
                    ne,
                    slots,
                    host_slots,
                    &slot_of_exp_host,
                    ac,
                )?;
                (
                    CudaPackedExperts::Separate {
                        gate_exps: hg,
                        gate_dtype: dtype_cuda_tag(*gate_dtype)?,
                        gate_row_bytes: gate_dtype.row_bytes(n_embd),
                        gate_exp_bytes: *gate_exp_bytes,
                        up_exps: hu,
                        up_dtype: dtype_cuda_tag(*up_dtype)?,
                        up_row_bytes: up_dtype.row_bytes(n_embd),
                        up_exp_bytes: *up_exp_bytes,
                        down_exps: hd,
                        down_dtype: dtype_cuda_tag(*down_dtype)?,
                        down_row_bytes: down_dtype.row_bytes(n_ff_exp),
                        down_exp_bytes: *down_exp_bytes,
                    },
                    Some((vg, vu, vd)),
                )
            }
            PackedExperts::FusedGateUp {
                gate_up_exps,
                gate_up_dtype,
                gate_up_exp_bytes,
                half_exp_bytes,
                down_exps,
                down_dtype,
                down_exp_bytes,
            } => {
                let (hgu, vgu) = load_compact_moe_proj_single_pass(
                    ctx,
                    gate_up_exps,
                    f_up,
                    d_up,
                    *gate_up_exp_bytes,
                    ne,
                    slots,
                    host_slots,
                    &slot_of_exp_host,
                    ac,
                )?;
                let (hd, vd) = load_compact_moe_proj_single_pass(
                    ctx,
                    down_exps,
                    f_down,
                    d_down,
                    *down_exp_bytes,
                    ne,
                    slots,
                    host_slots,
                    &slot_of_exp_host,
                    ac,
                )?;
                (
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps: hgu,
                        gate_up_dtype: dtype_cuda_tag(*gate_up_dtype)?,
                        gate_up_row_bytes: gate_up_dtype.row_bytes(n_embd),
                        gate_up_exp_bytes: *gate_up_exp_bytes,
                        half_exp_bytes: *half_exp_bytes,
                        down_exps: hd,
                        down_dtype: dtype_cuda_tag(*down_dtype)?,
                        down_row_bytes: down_dtype.row_bytes(n_ff_exp),
                        down_exp_bytes: *down_exp_bytes,
                    },
                    Some((None, vgu, vd)),
                )
            }
        }
    } else {
        let mut alloc_host_proj = |src: &[u8],
                                   file_src: Option<(&std::fs::File, usize)>,
                                   exp_bytes: usize|
         -> Result<CudaBuffer, CudaError> {
            let sel: &[usize] = if can_compact_host || has_tier3 {
                &order[slots..slots + host_slots]
            } else if host_mapped {
                &all_indices
            } else {
                &[]
            };
            if host_mapped && sel.is_empty() && has_tier3 {
                return ctx.alloc_zeroed(16);
            }
            if host_mapped
                && let Some(ref mut ac) = accel
                && let Some(ref arena) = ac.arena
            {
                let total_b = sel.len().saturating_mul(exp_bytes);
                if let Ok((buf, sub_ptr)) = arena.sub_alloc_raw(total_b) {
                    if total_b > 0 {
                        // SAFETY: `sub_alloc_raw` handed out an exclusive disjoint `total_b`-byte
                        // region inside `arena`, kept alive by `buf` until GPU work completes.
                        let dst_slice =
                            unsafe { core::slice::from_raw_parts_mut(sub_ptr, total_b) };
                        scatter_gather_experts_into(
                            dst_slice, src, file_src, exp_bytes, sel, &ac.pool,
                        )?;
                    }
                    return Ok(buf);
                }
            }
            if can_compact_host || has_tier3 {
                ctx.alloc_host_mapped_selected_experts(src, exp_bytes, sel)
            } else {
                alloc_expert_buf(ctx, src, host_mapped)
            }
        };

        let exps = match &moe.experts {
            PackedExperts::Separate {
                gate_exps,
                gate_dtype,
                gate_exp_bytes,
                up_exps,
                up_dtype,
                up_exp_bytes,
                down_exps,
                down_dtype,
                down_exp_bytes,
            } => CudaPackedExperts::Separate {
                gate_exps: match gate_exps {
                    Some(b) => Some(alloc_host_proj(b, f_gate, *gate_exp_bytes)?),
                    None => None,
                },
                gate_dtype: dtype_cuda_tag(*gate_dtype)?,
                gate_row_bytes: gate_dtype.row_bytes(n_embd),
                gate_exp_bytes: *gate_exp_bytes,
                up_exps: alloc_host_proj(up_exps, f_up, *up_exp_bytes)?,
                up_dtype: dtype_cuda_tag(*up_dtype)?,
                up_row_bytes: up_dtype.row_bytes(n_embd),
                up_exp_bytes: *up_exp_bytes,
                down_exps: alloc_host_proj(down_exps, f_down, *down_exp_bytes)?,
                down_dtype: dtype_cuda_tag(*down_dtype)?,
                down_row_bytes: down_dtype.row_bytes(n_ff_exp),
                down_exp_bytes: *down_exp_bytes,
            },
            PackedExperts::FusedGateUp {
                gate_up_exps,
                gate_up_dtype,
                gate_up_exp_bytes,
                half_exp_bytes,
                down_exps,
                down_dtype,
                down_exp_bytes,
            } => CudaPackedExperts::FusedGateUp {
                gate_up_exps: alloc_host_proj(gate_up_exps, f_up, *gate_up_exp_bytes)?,
                gate_up_dtype: dtype_cuda_tag(*gate_up_dtype)?,
                gate_up_row_bytes: gate_up_dtype.row_bytes(n_embd),
                gate_up_exp_bytes: *gate_up_exp_bytes,
                half_exp_bytes: *half_exp_bytes,
                down_exps: alloc_host_proj(down_exps, f_down, *down_exp_bytes)?,
                down_dtype: dtype_cuda_tag(*down_dtype)?,
                down_row_bytes: down_dtype.row_bytes(n_ff_exp),
                down_exp_bytes: *down_exp_bytes,
            },
        };
        (exps, None)
    };

    if !host_mapped || (slots == 0 && !has_tier3) || slots >= ne {
        return Ok((host_mapped, experts, None, None));
    }

    let chosen_vram = &order[..slots];
    let (vram_gate_cache, vram_up_cache, vram_down_cache) = match vram_caches {
        Some(triple) => triple,
        None => match &moe.experts {
            PackedExperts::Separate {
                gate_exps,
                gate_exp_bytes,
                up_exps,
                up_exp_bytes,
                down_exps,
                down_exp_bytes,
                ..
            } => {
                let vg = match gate_exps {
                    Some(ge) => Some(copy_vram_expert_slots_with_accel(
                        ctx,
                        ge,
                        f_gate,
                        *gate_exp_bytes,
                        chosen_vram,
                        accel.as_deref_mut(),
                    )?),
                    None => None,
                };
                let vu = copy_vram_expert_slots_with_accel(
                    ctx,
                    up_exps,
                    f_up,
                    *up_exp_bytes,
                    chosen_vram,
                    accel.as_deref_mut(),
                )?;
                let vd = copy_vram_expert_slots_with_accel(
                    ctx,
                    down_exps,
                    f_down,
                    *down_exp_bytes,
                    chosen_vram,
                    accel.as_deref_mut(),
                )?;
                (vg, vu, vd)
            }
            PackedExperts::FusedGateUp {
                gate_up_exps,
                gate_up_exp_bytes,
                down_exps,
                down_exp_bytes,
                ..
            } => {
                let vgu = copy_vram_expert_slots_with_accel(
                    ctx,
                    gate_up_exps,
                    f_up,
                    *gate_up_exp_bytes,
                    chosen_vram,
                    accel.as_deref_mut(),
                )?;
                let vd = copy_vram_expert_slots_with_accel(
                    ctx,
                    down_exps,
                    f_down,
                    *down_exp_bytes,
                    chosen_vram,
                    accel,
                )?;
                (None, vgu, vd)
            }
        },
    };

    // SAFETY: `[i32]` is POD.
    let slot_bytes = unsafe {
        core::slice::from_raw_parts(
            slot_of_exp_host.as_ptr().cast::<u8>(),
            slot_of_exp_host.len() * 4,
        )
    };
    let slot_of_exp = ctx.alloc_from_bytes(slot_bytes)?;
    // SAFETY: `[u32]` is POD.
    let exp_bytes = unsafe {
        core::slice::from_raw_parts(
            exp_of_slot_host.as_ptr().cast::<u8>(),
            exp_of_slot_host.len() * 4,
        )
    };
    let exp_of_slot = ctx.alloc_from_bytes(exp_bytes)?;
    // SAFETY: `[u32]` is POD.
    let hc_bytes = unsafe {
        core::slice::from_raw_parts(
            hit_counts_host.as_ptr().cast::<u8>(),
            hit_counts_host.len() * 4,
        )
    };
    let hit_counts = ctx.alloc_from_bytes(hc_bytes)?;

    let compact_swap_active = can_compact_host && host_slots > 0;
    let (exp_of_host_slot, swap_cmd) = if compact_swap_active {
        // SAFETY: `[u32]` is POD.
        let eh_bytes = unsafe {
            core::slice::from_raw_parts(
                exp_of_host_slot_host.as_ptr().cast::<u8>(),
                exp_of_host_slot_host.len() * 4,
            )
        };
        let init_cmd = [-1i32; 64];
        // SAFETY: `[i32; 64]` is POD (`32` `{host_slot, vram_slot}` pairs for full-prefill warm-start).
        let cmd_bytes =
            unsafe { core::slice::from_raw_parts(init_cmd.as_ptr().cast::<u8>(), 64 * 4) };
        (
            Some(ctx.alloc_from_bytes(eh_bytes)?),
            Some(ctx.alloc_from_bytes(cmd_bytes)?),
        )
    } else {
        (None, None)
    };

    let tier3 = if has_tier3
        && let (Some(sh), Some(dsrc)) = (tier3_shared, direct_srcs)
        && let (Some(up_s), Some(dn_s)) = (dsrc.up.clone(), dsrc.down.clone())
    {
        Some(Tier3LayerStore {
            shared: Arc::clone(sh),
            host_slots,
            disk_slots_init: disk_slots,
            gate_src: dsrc.gate.clone(),
            up_src: up_s,
            down_src: dn_s,
            state: Mutex::new(Tier3LayerState {
                in_tier3: in_tier3_host,
                probation_hand: 0,
                host_slot_of_exp: slot_of_exp_host,
                host_exp_of_host: exp_of_host_slot_host,
                host_hit_counts: hit_counts_host,
                host_exp_offs: vec![0u32; ne + 1],
                tier2_miss_ids: Vec::with_capacity(ne),
                tier3_miss_ids: Vec::with_capacity(ne),
                t2_stage_slot: vec![-1i32; ne],
                stage_slot_scratch: vec![-1i32; ne],
                active_mask: vec![false; ne],
            }),
        })
    } else {
        None
    };

    Ok((
        host_mapped,
        experts,
        Some(CudaMoeVramCache {
            cache_slots: slots,
            host_slots,
            compact_host: compact_swap_active,
            vram_gate_cache,
            vram_up_cache,
            vram_down_cache,
            slot_of_exp,
            exp_of_slot,
            exp_of_host_slot,
            swap_cmd,
            hit_counts,
        }),
        tier3,
    ))
}

/// Parses an `expert-profile.bin` byte slice in either `STRP` v1 ranked `(layer, expert)` format
/// (`Strata/tools/make_profile.py`: `b"STRP"`, `ver=1`, `nl`, `ne`, `slots`, `n_ranked`, followed
/// by `n_ranked * (u16, u16)` pairs) or legacy raw `u64` activation count format (`PROC`/`CORP`).
pub(crate) fn parse_expert_profile_bytes(
    raw: &[u8],
    n_layers: usize,
    n_expert: usize,
) -> Option<ExpertProfile> {
    if raw.len() < 24 {
        return None;
    }
    let ver = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let nl = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let ne = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    if ver != 1 || nl != n_layers || ne != n_expert {
        return None;
    }
    let total_elems = n_layers.checked_mul(n_expert)?;

    if &raw[0..4] == b"STRP" {
        let n_ranked = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;
        let pairs_end = 24usize.checked_add(n_ranked.checked_mul(4)?)?;
        if raw.len() < pairs_end {
            return None;
        }
        let max_score = (total_elems.max(n_ranked) as u64).saturating_add(1);
        let mut ranked = Vec::with_capacity(n_ranked.min(total_elems));
        let mut scores = vec![0u64; total_elems];
        for (idx, chunk) in raw[24..pairs_end].as_chunks::<4>().0.iter().enumerate() {
            let l = u16::from_le_bytes([chunk[0], chunk[1]]) as usize;
            let e = u16::from_le_bytes([chunk[2], chunk[3]]) as usize;
            if l < n_layers && e < n_expert {
                let flat = l * n_expert + e;
                if scores[flat] == 0 {
                    scores[flat] = max_score.saturating_sub(idx as u64).max(1);
                    ranked.push((l as u16, e as u16));
                }
            }
        }
        return Some(ExpertProfile::RankedPairs { ranked, scores });
    }

    let expected_count_bytes = 24usize.checked_add(total_elems.checked_mul(8)?)?;
    if raw.len() == expected_count_bytes {
        let mut counts = Vec::with_capacity(total_elems);
        for chunk in raw[24..].as_chunks::<8>().0 {
            counts.push(u64::from_le_bytes(*chunk));
        }
        return Some(ExpertProfile::Counts(counts));
    }
    None
}

/// Auto-discovers an `expert-profile.bin` (`STRP` v1 ranked pairs or `u64` activation counts)
/// from the model directory or sibling directories so VRAM hot-expert caches start warm from step 0.
pub(crate) fn try_load_expert_profile(
    model_path: &std::path::Path,
    n_layers: usize,
    n_expert: usize,
) -> Option<ExpertProfile> {
    let mut candidates = Vec::new();
    if model_path.is_dir() {
        candidates.push(model_path.join("expert-profile.bin"));
    }
    if let Some(parent) = model_path.parent() {
        candidates.push(parent.join("expert-profile.bin"));
        candidates.push(parent.join("Strata/data/expert-profile.bin"));
        if let Some(gp) = parent.parent() {
            candidates.push(gp.join("expert-profile.bin"));
            candidates.push(gp.join("Strata/data/expert-profile.bin"));
        }
    }
    candidates.push(std::path::PathBuf::from("Strata/data/expert-profile.bin"));
    candidates.push(std::path::PathBuf::from(
        "/root/autodl-tmp/Strata/data/expert-profile.bin",
    ));
    for cand in candidates {
        let Ok(raw) = std::fs::read(&cand) else {
            continue;
        };
        if let Some(prof) = parse_expert_profile_bytes(&raw, n_layers, n_expert) {
            return Some(prof);
        }
    }
    None
}

impl CudaMoeLayer {
    #[allow(dead_code)]
    pub(crate) fn upload(
        ctx: &CudaContext,
        moe: &SparseMoeFfn<'_>,
        n_embd: usize,
    ) -> Result<Self, CudaError> {
        Self::upload_with_offload(ctx, moe, n_embd, false)
    }

    pub(crate) fn upload_with_offload(
        ctx: &CudaContext,
        moe: &SparseMoeFfn<'_>,
        n_embd: usize,
        host_mapped: bool,
    ) -> Result<Self, CudaError> {
        Self::upload_with_offload_and_cache(ctx, moe, n_embd, host_mapped, None, None)
    }

    pub(crate) fn upload_with_offload_and_cache(
        ctx: &CudaContext,
        moe: &SparseMoeFfn<'_>,
        n_embd: usize,
        host_mapped: bool,
        cache_slots_override: Option<usize>,
        profile_row: Option<&[u64]>,
    ) -> Result<Self, CudaError> {
        Self::upload_with_offload_cache_and_accel(
            ctx,
            moe,
            n_embd,
            host_mapped,
            cache_slots_override,
            profile_row,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_with_offload_cache_and_accel(
        ctx: &CudaContext,
        moe: &SparseMoeFfn<'_>,
        n_embd: usize,
        host_mapped: bool,
        cache_slots_override: Option<usize>,
        profile_row: Option<&[u64]>,
        accel: Option<&mut MoeLoadAccel>,
        file_srcs: Option<MoeTensorFileSrc<'_>>,
    ) -> Result<Self, CudaError> {
        Self::upload_with_3tier(
            ctx,
            moe,
            n_embd,
            host_mapped,
            cache_slots_override,
            None,
            profile_row,
            accel,
            file_srcs,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_with_3tier(
        ctx: &CudaContext,
        moe: &SparseMoeFfn<'_>,
        n_embd: usize,
        host_mapped: bool,
        cache_slots_override: Option<usize>,
        host_slots_override: Option<usize>,
        profile_row: Option<&[u64]>,
        accel: Option<&mut MoeLoadAccel>,
        file_srcs: Option<MoeTensorFileSrc<'_>>,
        direct_srcs: Option<&MoeDirectFileSrc>,
        tier3_shared: Option<&Arc<Tier3SharedIo>>,
    ) -> Result<Self, CudaError> {
        let (gate_inp, gate_inp_shexp, shared_w_gi_fused) = if let Some(ref sh) = moe.shared_expert
            && let Some(ref w_gi) = sh.w_gate_inp_shexp
            && w_gi.rows == 1
            && let Some((fused, mut slices)) = upload_mat_concat(ctx, &[&moe.gate_inp, w_gi])?
        {
            let w_gi_mat = slices.pop().expect("2 slices");
            let gate_mat = slices.pop().expect("2 slices");
            (gate_mat, Some(fused), Some(w_gi_mat))
        } else {
            (upload_mat(ctx, &moe.gate_inp)?, None, None)
        };
        let gate_inp_bias = match &moe.gate_inp_bias {
            Some(b) => Some(ctx.alloc_from_f32(b)?),
            None => None,
        };
        let exp_probs_b = match &moe.exp_probs_b {
            Some(b) => Some(ctx.alloc_from_f32(b)?),
            None => None,
        };
        let (actual_host_mapped, experts, vram_cache, tier3) = upload_moe_experts_and_cache(
            ctx,
            moe,
            n_embd,
            host_mapped,
            cache_slots_override,
            host_slots_override,
            profile_row,
            accel,
            file_srcs,
            direct_srcs,
            tier3_shared,
        )?;
        let shared_expert = match &moe.shared_expert {
            Some(SharedExpertWeights {
                n_ff_shexp,
                w_gate,
                w_up,
                w_down,
                w_gate_inp_shexp,
            }) => Some(CudaSharedExpert {
                n_ff_shexp: *n_ff_shexp,
                w_gate: upload_mat(ctx, w_gate)?,
                w_up: upload_mat(ctx, w_up)?,
                w_down: upload_mat(ctx, w_down)?,
                w_gate_inp_shexp: match shared_w_gi_fused {
                    Some(m) => Some(m),
                    None => match w_gate_inp_shexp {
                        Some(w) => Some(upload_mat(ctx, w)?),
                        None => None,
                    },
                },
            }),
            None => None,
        };
        Ok(Self {
            cfg: moe.cfg.clone(),
            host_mapped: actual_host_mapped,
            gate_inp,
            gate_inp_shexp,
            gate_inp_bias,
            exp_probs_b,
            experts,
            vram_cache,
            shared_expert,
            tier3,
            hybrid_layer_id: None,
        })
    }

    #[inline]
    pub(crate) fn has_disk_tier(&self) -> bool {
        self.tier3.is_some()
    }

    /// `ADR-048`: Handles Tier-3 (`DISK O_DIRECT`) misses on the decode / small-window path
    /// (`3 * rows_slots <= MOE_STAGE_SLOTS`) with SLRU promotion into Tier-2 `DEVICEMAP` DRAM
    /// (zero writeback!) or direct staging into `stage_buf` when `host_slots == 0`.
    fn handle_tier3_decode_misses(
        &self,
        ctx: &CudaContext,
        scratch: &CudaMoeScratch,
        rows_slots: usize,
    ) -> Result<(), CudaError> {
        let Some(ref t3) = self.tier3 else {
            return Ok(());
        };
        let Some(ref vc) = self.vram_cache else {
            return Ok(());
        };
        let ne = self.cfg.n_expert;
        let lim = rows_slots.min(21);
        t3.shared.decode_steps.fetch_add(1, Ordering::Relaxed);

        let mut top_ids_local = [0xFFFF_FFFFu32; 24];
        {
            let mut pin_ids = t3.shared.pinned_top_ids.lock().map_err(|_| {
                CudaError::InvalidDimensions("tier3 pinned_top_ids poisoned".into())
            })?;
            scratch
                .top_ids
                .copy_to_pinned_async(0, &mut pin_ids, 0, lim * 4)?;
            ctx.record_event(&t3.shared.ev_router)?;
            t3.shared.ev_router.synchronize()?;
            let raw = pin_ids.as_slice();
            for i in 0..lim {
                top_ids_local[i] = u32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
        }

        let mut st = t3
            .state
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 layer state poisoned".into()))?;

        let mut missed = [0usize; 24];
        let mut n_missed = 0usize;
        for &eid in &top_ids_local[..lim] {
            let e = eid as usize;
            if e < ne && st.in_tier3[e] && !missed[..n_missed].contains(&e) {
                missed[n_missed] = e;
                n_missed += 1;
            }
        }
        if n_missed == 0 {
            return Ok(());
        }

        t3.shared
            .decode_disk_miss_layers
            .fetch_add(1, Ordering::Relaxed);
        t3.shared
            .decode_misses
            .fetch_add(n_missed as u64, Ordering::Relaxed);

        let host_slots = t3.host_slots;
        let mut unpromoted = [0usize; 24];
        let mut n_unpromoted = 0usize;

        if host_slots > 0 && t3.shared.promote_enabled {
            // Pull authoritative GPU slot tables (`~2.3 KiB`) only on actual Tier-3 disk miss.
            // SAFETY: `[i32]` / `[u32]` are POD.
            unsafe {
                let sb = core::slice::from_raw_parts_mut(
                    st.host_slot_of_exp.as_mut_ptr().cast::<u8>(),
                    ne * 4,
                );
                vc.slot_of_exp.copy_to_bytes(sb)?;
                if let Some(ref eh_buf) = vc.exp_of_host_slot {
                    let eb = core::slice::from_raw_parts_mut(
                        st.host_exp_of_host.as_mut_ptr().cast::<u8>(),
                        host_slots * 4,
                    );
                    eh_buf.copy_to_bytes(eb)?;
                }
                let hb = core::slice::from_raw_parts_mut(
                    st.host_hit_counts.as_mut_ptr().cast::<u8>(),
                    (ne + 1) * 4,
                );
                vc.hit_counts.copy_to_bytes(hb)?;
            }

            st.active_mask.fill(false);
            for &eid in &top_ids_local[..lim] {
                let e = eid as usize;
                if e < ne {
                    st.active_mask[e] = true;
                }
            }

            let mut victims = [(0usize, 0usize, 0usize); 24]; // (e_disk, s_h, old_e)
            let mut n_victims = 0usize;
            let mut used_sh = [usize::MAX; 24];
            let prob_len = (host_slots / 8).clamp(1, 16).min(host_slots);

            for &e_disk in &missed[..n_missed] {
                let mut best_sh: Option<usize> = None;
                let mut best_hc = u32::MAX;
                // Pass 1: SLRU probation ring starting at `probation_hand`.
                for step in 0..prob_len {
                    let s_h = (st.probation_hand + step) % host_slots;
                    if used_sh[..n_victims].contains(&s_h) {
                        continue;
                    }
                    let old_e = st.host_exp_of_host[s_h] as usize;
                    if old_e >= ne || st.active_mask[old_e] {
                        continue;
                    }
                    let hc = st.host_hit_counts[old_e];
                    if (hc & 0x4000_0000) == 0 && hc < best_hc {
                        best_hc = hc;
                        best_sh = Some(s_h);
                        if hc == 0 {
                            break;
                        }
                    }
                }
                // Pass 2: fallback across all non-active `0..host_slots`.
                if best_sh.is_none() {
                    for s_h in 0..host_slots {
                        if used_sh[..n_victims].contains(&s_h) {
                            continue;
                        }
                        let old_e = st.host_exp_of_host[s_h] as usize;
                        if old_e >= ne || st.active_mask[old_e] {
                            continue;
                        }
                        let hc = st.host_hit_counts[old_e];
                        if hc < best_hc {
                            best_hc = hc;
                            best_sh = Some(s_h);
                        }
                    }
                }
                if let Some(s_h) = best_sh {
                    let old_e = st.host_exp_of_host[s_h] as usize;
                    used_sh[n_victims] = s_h;
                    victims[n_victims] = (e_disk, s_h, old_e);
                    n_victims += 1;
                    st.probation_hand = (s_h + 1) % host_slots;
                } else {
                    unpromoted[n_unpromoted] = e_disk;
                    n_unpromoted += 1;
                }
            }

            if n_victims > 0 {
                // Issue parallel `QD <= 6` `O_DIRECT` reads for `(gate, up, down)` straight into
                // 4096B-aligned Tier-2 `DEVICEMAP` host pointers (`0` bounce copy when aligned,
                // `0` heap allocation on decode!).
                let mut io_jobs: [(&DirectTensorReader, usize, usize, usize); 72] =
                    [(t3.up_src.0.as_ref(), 0, 0, 0); 72];
                let mut n_io_jobs = 0usize;
                match &self.experts {
                    CudaPackedExperts::Separate {
                        gate_exps,
                        gate_exp_bytes,
                        up_exps,
                        up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => {
                        let hp_g = gate_exps
                            .as_ref()
                            .and_then(|b| b.host_mapped_ptr())
                            .map(|p| p as usize);
                        let hp_u =
                            up_exps
                                .host_mapped_ptr()
                                .map(|p| p as usize)
                                .ok_or_else(|| {
                                    CudaError::InvalidDimensions(
                                        "tier3 up_exps not host_mapped".into(),
                                    )
                                })?;
                        let hp_d =
                            down_exps
                                .host_mapped_ptr()
                                .map(|p| p as usize)
                                .ok_or_else(|| {
                                    CudaError::InvalidDimensions(
                                        "tier3 down_exps not host_mapped".into(),
                                    )
                                })?;
                        for &(e_disk, s_h, _) in &victims[..n_victims] {
                            if let (Some(hg), Some((gr, go))) = (hp_g, &t3.gate_src) {
                                io_jobs[n_io_jobs] = (
                                    gr.as_ref(),
                                    *go + e_disk * *gate_exp_bytes,
                                    *gate_exp_bytes,
                                    hg + s_h * *gate_exp_bytes,
                                );
                                n_io_jobs += 1;
                            }
                            io_jobs[n_io_jobs] = (
                                t3.up_src.0.as_ref(),
                                t3.up_src.1 + e_disk * *up_exp_bytes,
                                *up_exp_bytes,
                                hp_u + s_h * *up_exp_bytes,
                            );
                            n_io_jobs += 1;
                            io_jobs[n_io_jobs] = (
                                t3.down_src.0.as_ref(),
                                t3.down_src.1 + e_disk * *down_exp_bytes,
                                *down_exp_bytes,
                                hp_d + s_h * *down_exp_bytes,
                            );
                            n_io_jobs += 1;
                        }
                    }
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps,
                        gate_up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => {
                        let hp_gu = gate_up_exps
                            .host_mapped_ptr()
                            .map(|p| p as usize)
                            .ok_or_else(|| {
                                CudaError::InvalidDimensions("tier3 gu not host_mapped".into())
                            })?;
                        let hp_d =
                            down_exps
                                .host_mapped_ptr()
                                .map(|p| p as usize)
                                .ok_or_else(|| {
                                    CudaError::InvalidDimensions(
                                        "tier3 down not host_mapped".into(),
                                    )
                                })?;
                        for &(e_disk, s_h, _) in &victims[..n_victims] {
                            io_jobs[n_io_jobs] = (
                                t3.up_src.0.as_ref(),
                                t3.up_src.1 + e_disk * *gate_up_exp_bytes,
                                *gate_up_exp_bytes,
                                hp_gu + s_h * *gate_up_exp_bytes,
                            );
                            n_io_jobs += 1;
                            io_jobs[n_io_jobs] = (
                                t3.down_src.0.as_ref(),
                                t3.down_src.1 + e_disk * *down_exp_bytes,
                                *down_exp_bytes,
                                hp_d + s_h * *down_exp_bytes,
                            );
                            n_io_jobs += 1;
                        }
                    }
                }
                // SAFETY: Every `s_h` in `victims` is unique, non-active on the GPU (`ev_router` synced),
                // and points to a valid `exp_bytes` slot inside `CudaHostMappedArena`.
                unsafe {
                    t3.shared.read_subtensors_parallel(&io_jobs[..n_io_jobs])?;
                }

                for &(e_disk, s_h, old_e) in &victims[..n_victims] {
                    st.host_slot_of_exp[old_e] = -1 - (host_slots as i32) - (old_e as i32);
                    st.host_slot_of_exp[e_disk] = -1 - (s_h as i32);
                    st.host_exp_of_host[s_h] = e_disk as u32;
                    st.host_hit_counts[e_disk] = st.host_hit_counts[e_disk].saturating_add(8);
                    st.in_tier3[old_e] = true;
                    st.in_tier3[e_disk] = false;
                }
                // SAFETY: `[i32]` / `[u32]` are POD; async H2D on `main_stream` orders before GPU kernels.
                unsafe {
                    let sb = core::slice::from_raw_parts(
                        st.host_slot_of_exp.as_ptr().cast::<u8>(),
                        ne * 4,
                    );
                    vc.slot_of_exp.copy_from_bytes(sb)?;
                    if let Some(ref eh_buf) = vc.exp_of_host_slot {
                        let eb = core::slice::from_raw_parts(
                            st.host_exp_of_host.as_ptr().cast::<u8>(),
                            host_slots * 4,
                        );
                        eh_buf.copy_from_bytes(eb)?;
                    }
                    let hb = core::slice::from_raw_parts(
                        st.host_hit_counts.as_ptr().cast::<u8>(),
                        (ne + 1) * 4,
                    );
                    vc.hit_counts.copy_from_bytes(hb)?;
                }
                t3.shared
                    .decode_promotes
                    .fetch_add(n_victims as u64, Ordering::Relaxed);
            }
        } else {
            unpromoted[..n_missed].copy_from_slice(&missed[..n_missed]);
            n_unpromoted = n_missed;
        }

        // Stream any unpromoted Tier-3 experts (`host_slots == 0` or `promote_enabled == false`)
        // via `pinned_wave` straight into `st.stage_buf[(3 * ts_idx + sub) * slot_cap_bytes]`!
        if n_unpromoted > 0
            && let Some(ref pst) = scratch.prefill_stage
        {
            let mut pin_wave =
                t3.shared.pinned_wave.lock().map_err(|_| {
                    CudaError::InvalidDimensions("tier3 pinned_wave poisoned".into())
                })?;
            let wave_base = pin_wave.as_mut_slice().as_mut_ptr() as usize;
            let wave_stride = t3.shared.wave_slot_cap;
            let stage_proj = |rdr: &DirectTensorReader,
                              base_off: usize,
                              exp_bytes: usize,
                              sub_slot: usize|
             -> Result<(), CudaError> {
                if exp_bytes == 0 {
                    return Ok(());
                }
                let mut jobs: [(usize, usize); 24] = [(0, 0); 24];
                for i in 0..n_unpromoted {
                    jobs[i] = (unpromoted[i], wave_base + i * wave_stride);
                }
                // SAFETY: `pin_wave` has `32 >= n_unpromoted` disjoint `wave_stride`-byte slots.
                unsafe {
                    t3.shared.read_experts_direct(
                        rdr,
                        base_off,
                        exp_bytes,
                        &jobs[..n_unpromoted],
                    )?;
                }
                for (ts_idx, &eid) in top_ids_local[..lim].iter().enumerate() {
                    let e = eid as usize;
                    if let Some(pos) = unpromoted[..n_unpromoted].iter().position(|&x| x == e) {
                        pst.stage_buf.copy_from_pinned_async(
                            (3 * ts_idx + sub_slot) * pst.slot_cap_bytes,
                            &pin_wave,
                            pos * wave_stride,
                            exp_bytes,
                        )?;
                    }
                }
                // Ensure DMA from `pin_wave` completes before overwriting `pin_wave` with next sub-proj.
                ctx.synchronize()?;
                Ok(())
            };

            match &self.experts {
                CudaPackedExperts::Separate {
                    gate_exps,
                    gate_exp_bytes,
                    up_exp_bytes,
                    down_exp_bytes,
                    ..
                } => {
                    if gate_exps.is_some()
                        && let Some((ref gr, go)) = t3.gate_src
                    {
                        stage_proj(gr.as_ref(), go, *gate_exp_bytes, 0)?;
                    }
                    stage_proj(t3.up_src.0.as_ref(), t3.up_src.1, *up_exp_bytes, 1)?;
                    stage_proj(t3.down_src.0.as_ref(), t3.down_src.1, *down_exp_bytes, 2)?;
                }
                CudaPackedExperts::FusedGateUp {
                    gate_up_exp_bytes,
                    down_exp_bytes,
                    ..
                } => {
                    stage_proj(t3.up_src.0.as_ref(), t3.up_src.1, *gate_up_exp_bytes, 1)?;
                    stage_proj(t3.down_src.0.as_ref(), t3.down_src.1, *down_exp_bytes, 2)?;
                }
            }
        }
        Ok(())
    }

    /// `ADR-048`: Prepares Tier-2 (`DRAM`) and Tier-3 (`DISK`) miss lists for grouped prefill,
    /// performing frequency-gated warm-up of multi-hit prompt experts from Disk into Tier-2 DRAM.
    fn prepare_tier3_prefill(
        &self,
        scratch: &CudaMoeScratch,
        wave_slots: usize,
    ) -> Result<(usize, usize), CudaError> {
        let Some(ref t3) = self.tier3 else {
            return Ok((0, 0));
        };
        let Some(ref vc) = self.vram_cache else {
            return Ok((0, 0));
        };
        let Some(ref pst) = scratch.prefill_stage else {
            return Ok((0, 0));
        };
        let ne = self.cfg.n_expert;
        let host_slots = t3.host_slots;
        let mut st = t3
            .state
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 layer state poisoned".into()))?;
        let st = &mut *st;
        unsafe {
            let ob = core::slice::from_raw_parts_mut(
                st.host_exp_offs.as_mut_ptr().cast::<u8>(),
                (ne + 1) * 4,
            );
            scratch.exp_offs.copy_to_bytes(ob)?;
            let sb = core::slice::from_raw_parts_mut(
                st.host_slot_of_exp.as_mut_ptr().cast::<u8>(),
                ne * 4,
            );
            vc.slot_of_exp.copy_to_bytes(sb)?;
            if host_slots > 0
                && let Some(ref eh_buf) = vc.exp_of_host_slot
            {
                let eb = core::slice::from_raw_parts_mut(
                    st.host_exp_of_host.as_mut_ptr().cast::<u8>(),
                    host_slots * 4,
                );
                eh_buf.copy_to_bytes(eb)?;
            }
            let hb = core::slice::from_raw_parts_mut(
                st.host_hit_counts.as_mut_ptr().cast::<u8>(),
                (ne + 1) * 4,
            );
            vc.hit_counts.copy_to_bytes(hb)?;
        }

        st.tier2_miss_ids.clear();
        st.tier3_miss_ids.clear();
        st.active_mask.fill(false);

        for e in 0..ne {
            let cnt = st.host_exp_offs[e + 1].saturating_sub(st.host_exp_offs[e]);
            if cnt == 0 {
                continue;
            }
            st.active_mask[e] = true;
            let se = st.host_slot_of_exp[e];
            if se >= 0 {
                continue;
            }
            let sh = (-1 - se) as usize;
            if sh < host_slots {
                st.tier2_miss_ids.push(e as u32);
            } else {
                st.tier3_miss_ids.push(e as u32);
            }
        }

        // Frequency-gated prompt warm-up: promote top multi-hit Tier-3 experts into non-active
        // Tier-2 DRAM slots so subsequent decode steps start hot with zero disk I/O!
        if host_slots > 0 && t3.shared.promote_enabled && !st.tier3_miss_ids.is_empty() {
            let mut cands: Vec<(u32, usize)> = st
                .tier3_miss_ids
                .iter()
                .map(|&e_u32| {
                    let e = e_u32 as usize;
                    let cnt = st.host_exp_offs[e + 1].saturating_sub(st.host_exp_offs[e]);
                    let new_hc = st.host_hit_counts[e].saturating_add(cnt.saturating_mul(4));
                    (new_hc, e)
                })
                .collect();
            cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let max_prom = (host_slots / 2).clamp(1, 32).min(cands.len());
            let mut victims: Vec<(usize, usize, usize, u32)> = Vec::new();
            let mut used_sh: Vec<bool> = vec![false; host_slots];
            for (cand_hc, e_disk) in cands.into_iter().take(max_prom) {
                let mut best_sh: Option<usize> = None;
                let mut best_hc = u32::MAX;
                for (s_h, &is_used) in used_sh.iter().enumerate().take(host_slots) {
                    if is_used {
                        continue;
                    }
                    let old_e = st.host_exp_of_host[s_h] as usize;
                    if old_e >= ne || st.active_mask[old_e] {
                        continue;
                    }
                    let hc = st.host_hit_counts[old_e];
                    if (hc & 0x4000_0000) == 0 && hc < best_hc {
                        best_hc = hc;
                        best_sh = Some(s_h);
                    }
                }
                if let Some(s_h) = best_sh
                    && cand_hc >= best_hc.saturating_add(8)
                {
                    let old_e = st.host_exp_of_host[s_h] as usize;
                    used_sh[s_h] = true;
                    victims.push((e_disk, s_h, old_e, cand_hc));
                } else {
                    break;
                }
            }

            if !victims.is_empty() {
                // Sort ascending by `e_disk` for sequential `O_DIRECT` reads per projection!
                victims.sort_unstable_by_key(|v| v.0);
                let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(victims.len());
                match &self.experts {
                    CudaPackedExperts::Separate {
                        gate_exps,
                        gate_exp_bytes,
                        up_exps,
                        up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => {
                        if let (Some(gbuf), Some((gr, go))) = (gate_exps, &t3.gate_src)
                            && let Some(hg) = gbuf.host_mapped_ptr()
                        {
                            jobs.clear();
                            for &(e_disk, s_h, _, _) in &victims {
                                jobs.push((e_disk, (hg as usize) + s_h * *gate_exp_bytes));
                            }
                            // SAFETY: Disjoint `s_h` slots inside `CudaHostMappedArena`.
                            unsafe {
                                t3.shared.read_experts_direct(
                                    gr.as_ref(),
                                    *go,
                                    *gate_exp_bytes,
                                    &jobs,
                                )?;
                            }
                        }
                        if let Some(hu) = up_exps.host_mapped_ptr() {
                            jobs.clear();
                            for &(e_disk, s_h, _, _) in &victims {
                                jobs.push((e_disk, (hu as usize) + s_h * *up_exp_bytes));
                            }
                            // SAFETY: Disjoint `s_h` slots inside `CudaHostMappedArena`.
                            unsafe {
                                t3.shared.read_experts_direct(
                                    t3.up_src.0.as_ref(),
                                    t3.up_src.1,
                                    *up_exp_bytes,
                                    &jobs,
                                )?;
                            }
                        }
                        if let Some(hd) = down_exps.host_mapped_ptr() {
                            jobs.clear();
                            for &(e_disk, s_h, _, _) in &victims {
                                jobs.push((e_disk, (hd as usize) + s_h * *down_exp_bytes));
                            }
                            // SAFETY: Disjoint `s_h` slots inside `CudaHostMappedArena`.
                            unsafe {
                                t3.shared.read_experts_direct(
                                    t3.down_src.0.as_ref(),
                                    t3.down_src.1,
                                    *down_exp_bytes,
                                    &jobs,
                                )?;
                            }
                        }
                    }
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps,
                        gate_up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => {
                        if let Some(hgu) = gate_up_exps.host_mapped_ptr() {
                            jobs.clear();
                            for &(e_disk, s_h, _, _) in &victims {
                                jobs.push((e_disk, (hgu as usize) + s_h * *gate_up_exp_bytes));
                            }
                            // SAFETY: Disjoint `s_h` slots inside `CudaHostMappedArena`.
                            unsafe {
                                t3.shared.read_experts_direct(
                                    t3.up_src.0.as_ref(),
                                    t3.up_src.1,
                                    *gate_up_exp_bytes,
                                    &jobs,
                                )?;
                            }
                        }
                        if let Some(hd) = down_exps.host_mapped_ptr() {
                            jobs.clear();
                            for &(e_disk, s_h, _, _) in &victims {
                                jobs.push((e_disk, (hd as usize) + s_h * *down_exp_bytes));
                            }
                            // SAFETY: Disjoint `s_h` slots inside `CudaHostMappedArena`.
                            unsafe {
                                t3.shared.read_experts_direct(
                                    t3.down_src.0.as_ref(),
                                    t3.down_src.1,
                                    *down_exp_bytes,
                                    &jobs,
                                )?;
                            }
                        }
                    }
                }

                for &(e_disk, s_h, old_e, new_hc) in &victims {
                    st.host_slot_of_exp[old_e] = -1 - (host_slots as i32) - (old_e as i32);
                    st.host_slot_of_exp[e_disk] = -1 - (s_h as i32);
                    st.host_exp_of_host[s_h] = e_disk as u32;
                    st.host_hit_counts[e_disk] = new_hc;
                    st.in_tier3[old_e] = true;
                    st.in_tier3[e_disk] = false;
                    st.tier2_miss_ids.push(e_disk as u32);
                }
                st.tier3_miss_ids
                    .retain(|&e_u32| st.in_tier3[e_u32 as usize]);
                st.tier2_miss_ids.sort_unstable();
                // SAFETY: `[i32]` / `[u32]` are POD.
                unsafe {
                    let sb = core::slice::from_raw_parts(
                        st.host_slot_of_exp.as_ptr().cast::<u8>(),
                        ne * 4,
                    );
                    vc.slot_of_exp.copy_from_bytes(sb)?;
                    if let Some(ref eh_buf) = vc.exp_of_host_slot {
                        let eb = core::slice::from_raw_parts(
                            st.host_exp_of_host.as_ptr().cast::<u8>(),
                            host_slots * 4,
                        );
                        eh_buf.copy_from_bytes(eb)?;
                    }
                    let hb = core::slice::from_raw_parts(
                        st.host_hit_counts.as_ptr().cast::<u8>(),
                        (ne + 1) * 4,
                    );
                    vc.hit_counts.copy_from_bytes(hb)?;
                }
                t3.shared
                    .decode_promotes
                    .fetch_add(victims.len() as u64, Ordering::Relaxed);
            }
        }

        // Build `t2_stage_slot` (`-1` except `t2_stage_slot[e] = rank`) and upload Tier-2 miss list.
        st.t2_stage_slot.fill(-1i32);
        let t2_n = st.tier2_miss_ids.len();
        for (rank, &e_u32) in st.tier2_miss_ids.iter().enumerate() {
            st.t2_stage_slot[e_u32 as usize] = rank as i32;
        }
        if t2_n > 0 {
            pst.miss_exp_ids.copy_from_u32(&st.tier2_miss_ids)?;
        }
        // SAFETY: `[i32]` is POD.
        unsafe {
            let b = core::slice::from_raw_parts(st.t2_stage_slot.as_ptr().cast::<u8>(), ne * 4);
            pst.stage_slot_of_exp.copy_from_bytes(b)?;
        }
        pst.d_n_miss.copy_from_u32(&[t2_n as u32])?;

        let t3_n = st.tier3_miss_ids.len();
        if t3_n > 0 {
            t3.shared
                .prefill_disk_exps
                .fetch_add(t3_n as u64, Ordering::Relaxed);
        }
        let t2_waves = t2_n.div_ceil(wave_slots.max(1));
        Ok((t2_waves, t3_n))
    }

    /// Restores Tier-2 `stage_slot_of_exp` & `d_n_miss` before a subsequent prefill projection
    /// (`gate` or `down`) after a prior projection's Tier-3 waves overwrote them.
    fn restore_tier2_prefill_tables(&self, scratch: &CudaMoeScratch) -> Result<(), CudaError> {
        let Some(ref t3) = self.tier3 else {
            return Ok(());
        };
        let Some(ref pst) = scratch.prefill_stage else {
            return Ok(());
        };
        let ne = self.cfg.n_expert;
        let st = t3
            .state
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 layer state poisoned".into()))?;
        let t2_n = st.tier2_miss_ids.len();
        if t2_n > 0 {
            // SAFETY: `[i32]` is POD.
            unsafe {
                let b = core::slice::from_raw_parts(st.t2_stage_slot.as_ptr().cast::<u8>(), ne * 4);
                pst.stage_slot_of_exp.copy_from_bytes(b)?;
            }
            pst.d_n_miss.copy_from_u32(&[t2_n as u32])?;
        }
        Ok(())
    }

    /// `ADR-048`: Streams remaining cold Tier-3 (`DISK O_DIRECT`) prefill experts in `<= 32`-expert
    /// ascending-offset waves overlapped with prior GPU Tier-1 + Tier-2 `MMQ`/`WMMA` execution!
    #[allow(clippy::too_many_arguments)]
    fn launch_tier3_prefill_waves(
        &self,
        ctx: &CudaContext,
        kernels: &CudaKernels,
        scratch: &CudaMoeScratch,
        rdr: &DirectTensorReader,
        base_off: usize,
        host_w_ptr: CUdeviceptr,
        x_in_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_bytes: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        use_mmq_q8: bool,
        tile_n: usize,
    ) -> Result<(), CudaError> {
        let Some(ref t3) = self.tier3 else {
            return Ok(());
        };
        let Some(ref pst) = scratch.prefill_stage else {
            return Ok(());
        };
        let ne = self.cfg.n_expert;
        let ku = self.cfg.n_expert_used;
        let wave_cap = MOE_STAGE_SLOTS / 2;
        let mut st = t3
            .state
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 layer state poisoned".into()))?;
        let st = &mut *st;
        let t3_n = st.tier3_miss_ids.len();
        if t3_n == 0 {
            return Ok(());
        }

        let mut pin_wave = t3
            .shared
            .pinned_wave
            .lock()
            .map_err(|_| CudaError::InvalidDimensions("tier3 pinned_wave poisoned".into()))?;
        let wave_base = pin_wave.as_mut_slice().as_mut_ptr() as usize;
        let mut jobs = [(0usize, 0usize); MOE_STAGE_SLOTS / 2];

        let n_waves = t3_n.div_ceil(wave_cap);
        for w in 0..n_waves {
            let start = w * wave_cap;
            let end = (start + wave_cap).min(t3_n);
            let cnt = end - start;

            // Read wave `w` from Disk via `QD=6` coalesced `O_DIRECT` into `pin_wave` while GPU
            // finishes Tier-1 + Tier-2 (for `w == 0`)!
            for (local_i, &e_u32) in st.tier3_miss_ids[start..end].iter().enumerate() {
                jobs[local_i] = (e_u32 as usize, wave_base + local_i * exp_bytes);
            }
            // SAFETY: `cnt * exp_bytes <= pin_wave.byte_len()` and all `local_i` slots are disjoint.
            unsafe {
                t3.shared
                    .read_experts_direct(rdr, base_off, exp_bytes, &jobs[..cnt])?;
            }

            st.stage_slot_scratch.fill(-1i32);
            for (local_i, &e_u32) in st.tier3_miss_ids[start..end].iter().enumerate() {
                st.stage_slot_scratch[e_u32 as usize] = local_i as i32;
            }
            // SAFETY: `[i32]` is POD.
            unsafe {
                let b = core::slice::from_raw_parts(
                    st.stage_slot_scratch.as_ptr().cast::<u8>(),
                    ne * 4,
                );
                pst.stage_slot_of_exp.copy_from_bytes(b)?;
            }
            pst.d_n_miss.copy_from_u32(&[cnt as u32])?;

            let buf_idx = w & 1;
            let dst_off = buf_idx * wave_cap * pst.slot_cap_bytes;
            let cur_stage_ptr = pst.stage_buf.device_ptr() + dst_off as u64;
            pst.stage_buf
                .copy_from_pinned_async(dst_off, &pin_wave, 0, cnt * exp_bytes)?;

            if use_mmq_q8 {
                Self::launch_grouped_mmq_q8_dispatch(
                    kernels,
                    ctx,
                    host_w_ptr,
                    cur_stage_ptr,
                    pst.stage_slot_of_exp.device_ptr(),
                    x_in_ptr,
                    scratch,
                    out_ptr,
                    dtype,
                    rows,
                    cols,
                    row_bytes,
                    exp_bytes,
                    ne,
                    ku,
                    n_tok,
                    x_mode,
                    out_mode,
                    pst.d_n_miss.device_ptr(),
                    2,
                    0,
                    wave_cap,
                    tile_n,
                )?;
            } else {
                kernels.launch_wmma_moe_grouped_filtered(
                    ctx,
                    host_w_ptr,
                    cur_stage_ptr,
                    pst.stage_slot_of_exp.device_ptr(),
                    x_in_ptr,
                    scratch.exp_offs.device_ptr(),
                    scratch.tile_offs.device_ptr(),
                    scratch.sorted_ts.device_ptr(),
                    scratch.top_weights.device_ptr(),
                    0,
                    out_ptr,
                    dtype,
                    rows,
                    cols,
                    row_bytes,
                    exp_bytes,
                    0,
                    ne,
                    ku,
                    n_tok,
                    x_mode,
                    out_mode,
                    pst.d_n_miss.device_ptr(),
                    2,
                    0,
                    wave_cap,
                )?;
            }
            // Ensure H2D DMA from `pin_wave` & `stage_slot_of_exp` completed before refilling or next proj.
            ctx.synchronize()?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn max_single_sub_exp_bytes(&self) -> usize {
        if !self.host_mapped {
            return 0;
        }
        match &self.experts {
            CudaPackedExperts::Separate {
                gate_exps,
                gate_exp_bytes,
                up_exp_bytes,
                down_exp_bytes,
                ..
            } => {
                let gb = if gate_exps.is_some() {
                    *gate_exp_bytes
                } else {
                    0
                };
                gb.max(*up_exp_bytes).max(*down_exp_bytes)
            }
            CudaPackedExperts::FusedGateUp {
                gate_up_exp_bytes,
                down_exp_bytes,
                ..
            } => (*gate_up_exp_bytes).max(*down_exp_bytes),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_wmma_proj(
        &self,
        ctx: &CudaContext,
        kernels: &CudaKernels,
        scratch: &CudaMoeScratch,
        host_w_ptr: CUdeviceptr,
        vram_w_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        x_in_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_bytes: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        use_wave_stage: bool,
        active_miss_waves: usize,
        wave_slots: usize,
    ) -> Result<(), CudaError> {
        let ne = self.cfg.n_expert;
        let ku = self.cfg.n_expert_used;
        if use_wave_stage && let Some(ref st) = scratch.prefill_stage {
            let ping_pong_aux = if active_miss_waves > 0 && wave_slots <= MOE_STAGE_SLOTS / 2 {
                ctx.fork_aux_stream()?
            } else {
                None
            };
            if let Some(ref aux_ctx) = ping_pong_aux {
                // `ADR-044` (`P1-1`): `2 x 32` ping-pong `aux_stream` staging overlapped with VRAM-hit & prior-wave compute!
                let buf0 = st.stage_buf.device_ptr();
                kernels.launch_moe_stage_miss_wave(
                    aux_ctx,
                    host_w_ptr,
                    slot_of_exp_ptr,
                    st.miss_exp_ids.device_ptr(),
                    st.d_n_miss.device_ptr(),
                    buf0,
                    exp_bytes,
                    0,
                    wave_slots,
                )?;
                aux_ctx.record_event(&st.stage_ready[0])?;

                if self.vram_cache.is_some() && vram_w_ptr != 0 && slot_of_exp_ptr != 0 {
                    kernels.launch_wmma_moe_grouped_filtered(
                        ctx,
                        host_w_ptr,
                        vram_w_ptr,
                        slot_of_exp_ptr,
                        x_in_ptr,
                        scratch.exp_offs.device_ptr(),
                        scratch.tile_offs.device_ptr(),
                        scratch.sorted_ts.device_ptr(),
                        scratch.top_weights.device_ptr(),
                        0,
                        out_ptr,
                        dtype,
                        rows,
                        cols,
                        row_bytes,
                        exp_bytes,
                        0,
                        ne,
                        ku,
                        n_tok,
                        x_mode,
                        out_mode,
                        0,
                        1,
                        0,
                        wave_slots,
                    )?;
                }

                for wave in 0..active_miss_waves {
                    let cur_b = wave & 1;
                    let cur_buf =
                        st.stage_buf.device_ptr() + (cur_b * wave_slots * st.slot_cap_bytes) as u64;
                    if wave + 1 < active_miss_waves {
                        let next_b = (wave + 1) & 1;
                        let next_buf = st.stage_buf.device_ptr()
                            + (next_b * wave_slots * st.slot_cap_bytes) as u64;
                        if wave + 1 >= 2 {
                            aux_ctx.wait_event(&st.compute_done[next_b])?;
                        }
                        kernels.launch_moe_stage_miss_wave(
                            aux_ctx,
                            host_w_ptr,
                            slot_of_exp_ptr,
                            st.miss_exp_ids.device_ptr(),
                            st.d_n_miss.device_ptr(),
                            next_buf,
                            exp_bytes,
                            wave + 1,
                            wave_slots,
                        )?;
                        aux_ctx.record_event(&st.stage_ready[next_b])?;
                    }
                    ctx.wait_event(&st.stage_ready[cur_b])?;
                    kernels.launch_wmma_moe_grouped_filtered(
                        ctx,
                        host_w_ptr,
                        cur_buf,
                        st.stage_slot_of_exp.device_ptr(),
                        x_in_ptr,
                        scratch.exp_offs.device_ptr(),
                        scratch.tile_offs.device_ptr(),
                        scratch.sorted_ts.device_ptr(),
                        scratch.top_weights.device_ptr(),
                        0,
                        out_ptr,
                        dtype,
                        rows,
                        cols,
                        row_bytes,
                        exp_bytes,
                        0,
                        ne,
                        ku,
                        n_tok,
                        x_mode,
                        out_mode,
                        st.d_n_miss.device_ptr(),
                        2,
                        wave,
                        wave_slots,
                    )?;
                    if wave + 2 < active_miss_waves {
                        ctx.record_event(&st.compute_done[cur_b])?;
                    }
                }
                return Ok(());
            }

            if self.vram_cache.is_some() && vram_w_ptr != 0 && slot_of_exp_ptr != 0 {
                kernels.launch_wmma_moe_grouped_filtered(
                    ctx,
                    host_w_ptr,
                    vram_w_ptr,
                    slot_of_exp_ptr,
                    x_in_ptr,
                    scratch.exp_offs.device_ptr(),
                    scratch.tile_offs.device_ptr(),
                    scratch.sorted_ts.device_ptr(),
                    scratch.top_weights.device_ptr(),
                    0,
                    out_ptr,
                    dtype,
                    rows,
                    cols,
                    row_bytes,
                    exp_bytes,
                    0,
                    ne,
                    ku,
                    n_tok,
                    x_mode,
                    out_mode,
                    0,
                    1,
                    0,
                    wave_slots,
                )?;
            }
            for wave in 0..active_miss_waves {
                kernels.launch_moe_stage_miss_wave(
                    ctx,
                    host_w_ptr,
                    slot_of_exp_ptr,
                    st.miss_exp_ids.device_ptr(),
                    st.d_n_miss.device_ptr(),
                    st.stage_buf.device_ptr(),
                    exp_bytes,
                    wave,
                    wave_slots,
                )?;
                kernels.launch_wmma_moe_grouped_filtered(
                    ctx,
                    host_w_ptr,
                    st.stage_buf.device_ptr(),
                    st.stage_slot_of_exp.device_ptr(),
                    x_in_ptr,
                    scratch.exp_offs.device_ptr(),
                    scratch.tile_offs.device_ptr(),
                    scratch.sorted_ts.device_ptr(),
                    scratch.top_weights.device_ptr(),
                    0,
                    out_ptr,
                    dtype,
                    rows,
                    cols,
                    row_bytes,
                    exp_bytes,
                    0,
                    ne,
                    ku,
                    n_tok,
                    x_mode,
                    out_mode,
                    st.d_n_miss.device_ptr(),
                    2,
                    wave,
                    wave_slots,
                )?;
            }
            return Ok(());
        }

        kernels.launch_wmma_moe_grouped(
            ctx,
            host_w_ptr,
            vram_w_ptr,
            slot_of_exp_ptr,
            x_in_ptr,
            scratch.exp_offs.device_ptr(),
            scratch.tile_offs.device_ptr(),
            scratch.sorted_ts.device_ptr(),
            scratch.top_weights.device_ptr(),
            0,
            out_ptr,
            dtype,
            rows,
            cols,
            row_bytes,
            exp_bytes,
            0,
            ne,
            ku,
            n_tok,
            x_mode,
            out_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_mmq_q8_dispatch(
        kernels: &CudaKernels,
        ctx: &CudaContext,
        host_w_ptr: CUdeviceptr,
        vram_w_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        xq_in_ptr: CUdeviceptr,
        scratch: &CudaMoeScratch,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_bytes: usize,
        ne: usize,
        ku: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        opt_n_miss_ptr: CUdeviceptr,
        filter_mode: i32,
        wave_id: usize,
        wave_slots: usize,
        tile_n: usize,
    ) -> Result<(), CudaError> {
        if dtype == 8 {
            kernels.launch_mmq_moe_grouped_q8_0(
                ctx,
                host_w_ptr,
                vram_w_ptr,
                slot_of_exp_ptr,
                xq_in_ptr,
                scratch.exp_offs.device_ptr(),
                scratch.tile_offs.device_ptr(),
                scratch.sorted_ts.device_ptr(),
                scratch.top_weights.device_ptr(),
                0,
                out_ptr,
                rows,
                cols,
                row_bytes,
                exp_bytes,
                0,
                ne,
                ku,
                n_tok,
                x_mode,
                out_mode,
                opt_n_miss_ptr,
                filter_mode,
                wave_id,
                wave_slots,
                tile_n,
            )
        } else {
            kernels.launch_mmq_moe_grouped_kquant(
                ctx,
                host_w_ptr,
                vram_w_ptr,
                slot_of_exp_ptr,
                xq_in_ptr,
                scratch.exp_offs.device_ptr(),
                scratch.tile_offs.device_ptr(),
                scratch.sorted_ts.device_ptr(),
                scratch.top_weights.device_ptr(),
                0,
                out_ptr,
                dtype,
                rows,
                cols,
                row_bytes,
                exp_bytes,
                0,
                ne,
                ku,
                n_tok,
                x_mode,
                out_mode,
                opt_n_miss_ptr,
                filter_mode,
                wave_id,
                wave_slots,
                tile_n,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_mmq_q8_proj(
        &self,
        ctx: &CudaContext,
        kernels: &CudaKernels,
        scratch: &CudaMoeScratch,
        host_w_ptr: CUdeviceptr,
        vram_w_ptr: CUdeviceptr,
        slot_of_exp_ptr: CUdeviceptr,
        xq_in_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        dtype: i32,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        exp_bytes: usize,
        n_tok: usize,
        x_mode: i32,
        out_mode: i32,
        use_wave_stage: bool,
        active_miss_waves: usize,
        wave_slots: usize,
        tile_n: usize,
    ) -> Result<(), CudaError> {
        let ne = self.cfg.n_expert;
        let ku = self.cfg.n_expert_used;
        if use_wave_stage && let Some(ref st) = scratch.prefill_stage {
            let ping_pong_aux = if active_miss_waves > 0 && wave_slots <= MOE_STAGE_SLOTS / 2 {
                ctx.fork_aux_stream()?
            } else {
                None
            };
            if let Some(ref aux_ctx) = ping_pong_aux {
                let buf0 = st.stage_buf.device_ptr();
                kernels.launch_moe_stage_miss_wave(
                    aux_ctx,
                    host_w_ptr,
                    slot_of_exp_ptr,
                    st.miss_exp_ids.device_ptr(),
                    st.d_n_miss.device_ptr(),
                    buf0,
                    exp_bytes,
                    0,
                    wave_slots,
                )?;
                aux_ctx.record_event(&st.stage_ready[0])?;

                if self.vram_cache.is_some() && vram_w_ptr != 0 && slot_of_exp_ptr != 0 {
                    Self::launch_grouped_mmq_q8_dispatch(
                        kernels,
                        ctx,
                        host_w_ptr,
                        vram_w_ptr,
                        slot_of_exp_ptr,
                        xq_in_ptr,
                        scratch,
                        out_ptr,
                        dtype,
                        rows,
                        cols,
                        row_bytes,
                        exp_bytes,
                        ne,
                        ku,
                        n_tok,
                        x_mode,
                        out_mode,
                        0,
                        1,
                        0,
                        wave_slots,
                        tile_n,
                    )?;
                }

                for wave in 0..active_miss_waves {
                    let cur_b = wave & 1;
                    let cur_buf =
                        st.stage_buf.device_ptr() + (cur_b * wave_slots * st.slot_cap_bytes) as u64;
                    if wave + 1 < active_miss_waves {
                        let next_b = (wave + 1) & 1;
                        let next_buf = st.stage_buf.device_ptr()
                            + (next_b * wave_slots * st.slot_cap_bytes) as u64;
                        if wave + 1 >= 2 {
                            aux_ctx.wait_event(&st.compute_done[next_b])?;
                        }
                        kernels.launch_moe_stage_miss_wave(
                            aux_ctx,
                            host_w_ptr,
                            slot_of_exp_ptr,
                            st.miss_exp_ids.device_ptr(),
                            st.d_n_miss.device_ptr(),
                            next_buf,
                            exp_bytes,
                            wave + 1,
                            wave_slots,
                        )?;
                        aux_ctx.record_event(&st.stage_ready[next_b])?;
                    }
                    ctx.wait_event(&st.stage_ready[cur_b])?;
                    Self::launch_grouped_mmq_q8_dispatch(
                        kernels,
                        ctx,
                        host_w_ptr,
                        cur_buf,
                        st.stage_slot_of_exp.device_ptr(),
                        xq_in_ptr,
                        scratch,
                        out_ptr,
                        dtype,
                        rows,
                        cols,
                        row_bytes,
                        exp_bytes,
                        ne,
                        ku,
                        n_tok,
                        x_mode,
                        out_mode,
                        st.d_n_miss.device_ptr(),
                        2,
                        wave,
                        wave_slots,
                        tile_n,
                    )?;
                    if wave + 2 < active_miss_waves {
                        ctx.record_event(&st.compute_done[cur_b])?;
                    }
                }
                return Ok(());
            }

            if self.vram_cache.is_some() && vram_w_ptr != 0 && slot_of_exp_ptr != 0 {
                Self::launch_grouped_mmq_q8_dispatch(
                    kernels,
                    ctx,
                    host_w_ptr,
                    vram_w_ptr,
                    slot_of_exp_ptr,
                    xq_in_ptr,
                    scratch,
                    out_ptr,
                    dtype,
                    rows,
                    cols,
                    row_bytes,
                    exp_bytes,
                    ne,
                    ku,
                    n_tok,
                    x_mode,
                    out_mode,
                    0,
                    1,
                    0,
                    wave_slots,
                    tile_n,
                )?;
            }
            for wave in 0..active_miss_waves {
                kernels.launch_moe_stage_miss_wave(
                    ctx,
                    host_w_ptr,
                    slot_of_exp_ptr,
                    st.miss_exp_ids.device_ptr(),
                    st.d_n_miss.device_ptr(),
                    st.stage_buf.device_ptr(),
                    exp_bytes,
                    wave,
                    wave_slots,
                )?;
                Self::launch_grouped_mmq_q8_dispatch(
                    kernels,
                    ctx,
                    host_w_ptr,
                    st.stage_buf.device_ptr(),
                    st.stage_slot_of_exp.device_ptr(),
                    xq_in_ptr,
                    scratch,
                    out_ptr,
                    dtype,
                    rows,
                    cols,
                    row_bytes,
                    exp_bytes,
                    ne,
                    ku,
                    n_tok,
                    x_mode,
                    out_mode,
                    st.d_n_miss.device_ptr(),
                    2,
                    wave,
                    wave_slots,
                    tile_n,
                )?;
            }
            return Ok(());
        }

        Self::launch_grouped_mmq_q8_dispatch(
            kernels,
            ctx,
            host_w_ptr,
            vram_w_ptr,
            slot_of_exp_ptr,
            xq_in_ptr,
            scratch,
            out_ptr,
            dtype,
            rows,
            cols,
            row_bytes,
            exp_bytes,
            ne,
            ku,
            n_tok,
            x_mode,
            out_mode,
            0,
            0,
            0,
            MOE_STAGE_SLOTS,
            tile_n,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shared_expert_compute(
        sh: &CudaSharedExpert,
        sh_ctx: &CudaContext,
        kernels: &CudaKernels,
        scratch: &CudaMoeScratch,
        xq_scratch_ptr: CUdeviceptr,
        hb_ptr: CUdeviceptr,
        hb2_ptr: CUdeviceptr,
        ffn_in_ptr: CUdeviceptr,
        d: usize,
        n_tok: usize,
        ffn_xq_ready: bool,
        on_aux_stream: bool,
        skip_shexp_gate: bool,
    ) -> Result<(), CudaError> {
        let can_share_xq = d.is_multiple_of(32);
        let sh_uses_q8 = crate::kernels::is_q8_1_mmvq_dtype(sh.w_gate.dtype);
        let up_uses_q8 = crate::kernels::is_q8_1_mmvq_dtype(sh.w_up.dtype);
        let gi_uses_q8 = sh
            .w_gate_inp_shexp
            .as_ref()
            .is_some_and(|w| crate::kernels::is_q8_1_mmvq_dtype(w.dtype));
        let (sh_in_xq_ptr, sh_xq_ready) = if ffn_xq_ready {
            (xq_scratch_ptr, true)
        } else if can_share_xq
            && (sh_uses_q8 || up_uses_q8 || gi_uses_q8)
            && scratch.shexp_xq.byte_len() >= n_tok * (d / 32) * BLOCK_Q8_1_BYTES
        {
            kernels.launch_quantize_q8_1(
                sh_ctx,
                ffn_in_ptr,
                scratch.shexp_xq.device_ptr(),
                d,
                n_tok,
            )?;
            (scratch.shexp_xq.device_ptr(), true)
        } else {
            (scratch.shexp_xq.device_ptr(), false)
        };

        let fused_gu_done = if n_tok <= 4
            && sh_xq_ready
            && sh.w_gate.dtype == DType::Q8_0
            && sh.w_up.dtype == DType::Q8_0
            && d >= 1024
            && d.is_multiple_of(32)
        {
            kernels.launch_shexp_dual_q8_0_swiglu(
                sh_ctx,
                sh.w_gate.ptr(),
                sh.w_up.ptr(),
                sh_in_xq_ptr,
                hb_ptr,
                sh.n_ff_shexp,
                d,
                n_tok,
            )?
        } else {
            false
        };

        if !fused_gu_done {
            kernels.launch_linear(
                sh_ctx,
                &sh.w_gate,
                ffn_in_ptr,
                sh_in_xq_ptr,
                sh_xq_ready && sh_uses_q8,
                hb_ptr,
                n_tok,
                false,
            )?;
            kernels.launch_linear(
                sh_ctx,
                &sh.w_up,
                ffn_in_ptr,
                sh_in_xq_ptr,
                sh_xq_ready && up_uses_q8,
                hb2_ptr,
                n_tok,
                false,
            )?;
        }
        if !skip_shexp_gate && let Some(ref w_gi) = sh.w_gate_inp_shexp {
            kernels.launch_linear(
                sh_ctx,
                w_gi,
                ffn_in_ptr,
                sh_in_xq_ptr,
                sh_xq_ready && gi_uses_q8,
                scratch.shexp_gate.device_ptr(),
                n_tok,
                true,
            )?;
        }
        let down_uses_q8 = crate::kernels::is_q8_1_mmvq_dtype(sh.w_down.dtype);
        let shexp_down_xq_bytes = n_tok * (sh.n_ff_shexp / 32) * BLOCK_Q8_1_BYTES;
        let down_xq_buf_ptr = if scratch.shexp_xq.byte_len() >= shexp_down_xq_bytes {
            scratch.shexp_xq.device_ptr()
        } else {
            xq_scratch_ptr
        };
        if n_tok <= crate::kernels::MMVQ_MAX_TOK
            && down_uses_q8
            && sh.n_ff_shexp.is_multiple_of(32)
            && (!on_aux_stream || scratch.shexp_xq.byte_len() >= shexp_down_xq_bytes)
        {
            if fused_gu_done {
                kernels.launch_quantize_q8_1(
                    sh_ctx,
                    hb_ptr,
                    down_xq_buf_ptr,
                    sh.n_ff_shexp,
                    n_tok,
                )?;
            } else {
                kernels.launch_swiglu_quantize_q8_1(
                    sh_ctx,
                    hb_ptr,
                    hb2_ptr,
                    down_xq_buf_ptr,
                    sh.n_ff_shexp,
                    n_tok,
                )?;
            }
            kernels.launch_linear(
                sh_ctx,
                &sh.w_down,
                hb_ptr,
                down_xq_buf_ptr,
                true,
                hb2_ptr,
                n_tok,
                false,
            )?;
        } else {
            if !fused_gu_done {
                kernels.launch_swiglu(sh_ctx, hb_ptr, hb2_ptr, n_tok * sh.n_ff_shexp)?;
            }
            kernels.launch_linear(
                sh_ctx,
                &sh.w_down,
                hb_ptr,
                down_xq_buf_ptr,
                false,
                hb2_ptr,
                n_tok,
                false,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        ctx: &CudaContext,
        kernels: &CudaKernels,
        scratch: &CudaMoeScratch,
        xq_scratch_ptr: CUdeviceptr,
        hb_ptr: CUdeviceptr,
        hb2_ptr: CUdeviceptr,
        ffn_in_ptr: CUdeviceptr,
        ffn_out_ptr: CUdeviceptr,
        d: usize,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let ne = self.cfg.n_expert;
        let ku = self.cfg.n_expert_used;
        let n_ff_exp = self.cfg.n_ff_exp;
        let rows_slots = n_tok * ku;

        // Share a single `ffn_in -> xq_scratch_ptr` `Q8_1` quantization across Router (`gate_inp`),
        // Sparse Experts (`Step 3b`), AND Shared Expert (`Step 4`) when `n_tok <= MMVQ_MAX_TOK`!
        let can_share_ffn_xq =
            n_tok <= crate::kernels::MMVQ_MAX_TOK && d.is_multiple_of(32) && xq_scratch_ptr != 0;
        let router_uses_q8 = crate::kernels::is_q8_1_mmvq_dtype(self.gate_inp.dtype);
        let exp_in_uses_q8 = match &self.experts {
            CudaPackedExperts::Separate {
                gate_exps,
                gate_dtype,
                up_dtype,
                ..
            } => {
                is_q8_1_moe_dtype(*up_dtype, d)
                    || (gate_exps.is_some() && is_q8_1_moe_dtype(*gate_dtype, d))
            }
            CudaPackedExperts::FusedGateUp { gate_up_dtype, .. } => {
                is_q8_1_moe_dtype(*gate_up_dtype, d)
            }
        };
        let sh_in_uses_q8 = self.shared_expert.as_ref().is_some_and(|sh| {
            crate::kernels::is_q8_1_mmvq_dtype(sh.w_gate.dtype)
                || crate::kernels::is_q8_1_mmvq_dtype(sh.w_up.dtype)
                || sh
                    .w_gate_inp_shexp
                    .as_ref()
                    .is_some_and(|w| crate::kernels::is_q8_1_mmvq_dtype(w.dtype))
        });
        let want_ffn_xq = d.is_multiple_of(32)
            && xq_scratch_ptr != 0
            && (router_uses_q8 || exp_in_uses_q8 || sh_in_uses_q8);
        let fuse_topk_quant = n_tok >= 16
            && !self.host_mapped
            && !router_uses_q8
            && want_ffn_xq
            && kernels.moe_router_topk_quant_q8_1_f32.is_some();
        let mut ffn_xq_ready = !fuse_topk_quant
            && can_share_ffn_xq
            && (router_uses_q8 || exp_in_uses_q8 || sh_in_uses_q8);
        if ffn_xq_ready {
            kernels.launch_quantize_q8_1(ctx, ffn_in_ptr, xq_scratch_ptr, d, n_tok)?;
        }

        let use_grouped_wmma = (n_tok >= 16
            || (self.tier3.is_some() && 3 * rows_slots > MOE_STAGE_SLOTS))
            && ne <= 512
            && ctx.info().has_fp16_wmma()
            && d.is_multiple_of(32)
            && n_ff_exp.is_multiple_of(32);

        let fuse_router_shexp_gate = n_tok == 1 && self.gate_inp_shexp.is_some();

        // `ADR-034` + `ADR-035`: When `shared_expert` is present on the decode/verify path (`!use_grouped_wmma`),
        // fork `aux_stream` right after `ffn_in` quantization (for `host_mapped` / `router_uses_q8`, before router;
        // for `ADR-047` fused `moe_router_topk_quant_q8_1`, right after router+quant so `xq_scratch` is ready!).
        let mut shexp_queued_early = false;
        let mut aux_joined = false;
        let mut aux_shexp_ctx =
            if !use_grouped_wmma && !fuse_topk_quant && self.shared_expert.is_some() {
                ctx.fork_aux_stream()?
            } else {
                None
            };
        if !use_grouped_wmma
            && !fuse_topk_quant
            && let Some(ref sh) = self.shared_expert
        {
            let sh_ctx = aux_shexp_ctx.as_ref().unwrap_or(ctx);
            Self::encode_shared_expert_compute(
                sh,
                sh_ctx,
                kernels,
                scratch,
                xq_scratch_ptr,
                hb_ptr,
                hb2_ptr,
                ffn_in_ptr,
                d,
                n_tok,
                ffn_xq_ready,
                aux_shexp_ctx.is_some(),
                fuse_router_shexp_gate,
            )?;
            shexp_queued_early = true;
        }

        // 1. Router logits `[n_tok, n_expert]` (fused with 1-row `shexp_gate` on `n_tok == 1` when same dtype!)
        let router_mat = if fuse_router_shexp_gate {
            self.gate_inp_shexp.as_ref().expect("checked Some")
        } else {
            &self.gate_inp
        };
        kernels.launch_linear(
            ctx,
            router_mat,
            ffn_in_ptr,
            xq_scratch_ptr,
            ffn_xq_ready && router_uses_q8,
            scratch.logits.device_ptr(),
            n_tok,
            false,
        )?;
        if let Some(ref b) = self.gate_inp_bias {
            kernels.launch_add_bias(ctx, scratch.logits.device_ptr(), b.device_ptr(), ne, n_tok)?;
        }

        // 2. Parallel 64-thread Top-K routing on GPU (`n_expert <= 512`) — fused with `quantize_q8_1(ffn_in)` (`ADR-047`)!
        let gating_code = match self.cfg.gating_func {
            ExpertGatingFunc::Softmax => 1i32,
            ExpertGatingFunc::Sigmoid => 2i32,
            ExpertGatingFunc::SoftmaxWeight => 3i32,
            ExpertGatingFunc::SqrtSoftplus => 4i32,
        };
        if fuse_topk_quant
            && kernels.launch_moe_router_topk_quant_q8_1(
                ctx,
                scratch.logits.device_ptr(),
                self.exp_probs_b.as_ref().map_or(0, |b| b.device_ptr()),
                scratch.top_ids.device_ptr(),
                scratch.top_weights.device_ptr(),
                ffn_in_ptr,
                xq_scratch_ptr,
                ne,
                ku,
                gating_code,
                self.cfg.norm_weights,
                self.cfg.norm_weights_eps,
                self.cfg.weights_scale,
                d,
                n_tok,
            )?
        {
            ffn_xq_ready = true;
            if !use_grouped_wmma && let Some(ref sh) = self.shared_expert {
                aux_shexp_ctx = ctx.fork_aux_stream()?;
                let sh_ctx = aux_shexp_ctx.as_ref().unwrap_or(ctx);
                Self::encode_shared_expert_compute(
                    sh,
                    sh_ctx,
                    kernels,
                    scratch,
                    xq_scratch_ptr,
                    hb_ptr,
                    hb2_ptr,
                    ffn_in_ptr,
                    d,
                    n_tok,
                    true,
                    aux_shexp_ctx.is_some(),
                    fuse_router_shexp_gate,
                )?;
                shexp_queued_early = true;
            }
        } else {
            kernels.launch_moe_router_topk(
                ctx,
                scratch.logits.device_ptr(),
                self.exp_probs_b.as_ref().map_or(0, |b| b.device_ptr()),
                scratch.top_ids.device_ptr(),
                scratch.top_weights.device_ptr(),
                ne,
                ku,
                gating_code,
                self.cfg.norm_weights,
                self.cfg.norm_weights_eps,
                self.cfg.weights_scale,
                n_tok,
            )?;
        }

        // `ADR-048`: On 3-tier decode (`!use_grouped_wmma`), check `top_ids` against `in_tier3`
        // while `SharedExpert` executes concurrently on `aux_stream`, promoting missed Disk experts
        // into Tier-2 `DEVICEMAP` DRAM (or staging directly into `stage_buf` when `host_slots == 0`).
        if !use_grouped_wmma && self.tier3.is_some() {
            self.handle_tier3_decode_misses(ctx, scratch, rows_slots)?;
        }

        // `P2` + `ADR-034`: Capture-safe on-GPU frequency-aged hot-expert VRAM cache promotion!
        let (vram_g_ptr, vram_u_ptr, vram_d_ptr, slot_of_exp_ptr) =
            if let Some(ref vc) = self.vram_cache {
                let vg = vc.vram_gate_cache.as_ref().map_or(0, |b| b.device_ptr());
                let vu = vc.vram_up_cache.device_ptr();
                let vd = vc.vram_down_cache.device_ptr();
                let soe = vc.slot_of_exp.device_ptr();
                let (hg, gb, hu, ub, hd, db) = match &self.experts {
                    CudaPackedExperts::Separate {
                        gate_exps,
                        gate_exp_bytes,
                        up_exps,
                        up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => (
                        gate_exps.as_ref().map_or(0, |b| b.device_ptr()),
                        if gate_exps.is_some() {
                            *gate_exp_bytes
                        } else {
                            0
                        },
                        up_exps.device_ptr(),
                        *up_exp_bytes,
                        down_exps.device_ptr(),
                        *down_exp_bytes,
                    ),
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps,
                        gate_up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => (
                        0,
                        0,
                        gate_up_exps.device_ptr(),
                        *gate_up_exp_bytes,
                        down_exps.device_ptr(),
                        *down_exp_bytes,
                    ),
                };
                if vc.compact_host
                    && vc.host_slots > 0
                    && kernels.has_compact_moe_swap()
                    && let (Some(eh_buf), Some(cmd_buf)) = (&vc.exp_of_host_slot, &vc.swap_cmd)
                {
                    kernels.launch_moe_cache_tick_swap(
                        ctx,
                        scratch.top_ids.device_ptr(),
                        vc.hit_counts.device_ptr(),
                        soe,
                        vc.exp_of_slot.device_ptr(),
                        eh_buf.device_ptr(),
                        cmd_buf.device_ptr(),
                        hg,
                        vg,
                        gb,
                        hu,
                        vu,
                        ub,
                        hd,
                        vd,
                        db,
                        rows_slots,
                        ne,
                        vc.cache_slots,
                        vc.host_slots,
                    )?;
                } else if self.tier3.is_none() {
                    kernels.launch_moe_cache_tick_promote(
                        ctx,
                        scratch.top_ids.device_ptr(),
                        vc.hit_counts.device_ptr(),
                        soe,
                        vc.exp_of_slot.device_ptr(),
                        hg,
                        vg,
                        gb,
                        hu,
                        vu,
                        ub,
                        hd,
                        vd,
                        db,
                        rows_slots,
                        ne,
                        vc.cache_slots,
                    )?;
                }
                (vg, vu, vd, soe)
            } else {
                (0, 0, 0, 0)
            };

        // 3a. `P0-A` + `ADR-032` + `ADR-034` + `ADR-044`: Grouped MoE prefill (`n_tok >= 16`)
        //     with native INT8 `dp4a` (`Q8_0 x Q8_1`, adaptive `tile_n = 8 / 16`) + `2 x 32` ping-pong
        //     `aux_stream` wave staging overlapping PCIe H2D with compute!
        let mut hybrid_dispatched = false;
        if use_grouped_wmma {
            let mmq_dtype_ok = |dt: i32, cols: usize| -> bool {
                (dt == 8
                    && cols.is_multiple_of(32)
                    && kernels.mmq_moe_grouped_q8_0_q8_1_f32.is_some())
                    || (matches!(dt, 12..=14)
                        && cols.is_multiple_of(256)
                        && kernels.mmq_moe_grouped_kquant_q8_1_f32.is_some())
            };
            let all_mmq_supported = match &self.experts {
                CudaPackedExperts::Separate {
                    gate_exps,
                    gate_dtype,
                    up_dtype,
                    down_dtype,
                    ..
                } => {
                    mmq_dtype_ok(*up_dtype, d)
                        && mmq_dtype_ok(*down_dtype, n_ff_exp)
                        && (gate_exps.is_none() || mmq_dtype_ok(*gate_dtype, d))
                }
                CudaPackedExperts::FusedGateUp {
                    gate_up_dtype,
                    down_dtype,
                    ..
                } => mmq_dtype_ok(*gate_up_dtype, d) && mmq_dtype_ok(*down_dtype, n_ff_exp),
            };
            let use_mmq_q8 = all_mmq_supported
                && xq_scratch_ptr != 0
                && scratch.exp_xq.byte_len() >= rows_slots * (n_ff_exp / 32) * BLOCK_Q8_1_BYTES;
            let tile_n = if use_mmq_q8
                && n_tok < 128
                && kernels.moe_build_expert_buckets_tiled_u32.is_some()
            {
                8usize
            } else {
                16usize
            };
            kernels.launch_moe_build_expert_buckets_tiled(
                ctx,
                scratch.top_ids.device_ptr(),
                scratch.exp_offs.device_ptr(),
                scratch.tile_offs.device_ptr(),
                scratch.sorted_ts.device_ptr(),
                rows_slots,
                ne,
                tile_n,
            )?;
            let req_sub_bytes = self.max_single_sub_exp_bytes();
            let use_wave_stage = self.host_mapped
                && req_sub_bytes > 0
                && kernels.has_prefill_wave_staging()
                && scratch
                    .prefill_stage
                    .as_ref()
                    .is_some_and(|st| req_sub_bytes <= st.slot_cap_bytes);
            let wave_slots = if use_wave_stage {
                MOE_STAGE_SLOTS / 2
            } else {
                MOE_STAGE_SLOTS
            };
            let mut active_miss_waves = 0usize;
            let mut tier3_miss_count = 0usize;
            if use_wave_stage && let Some(ref st) = scratch.prefill_stage {
                if self.tier3.is_some() {
                    let (t2_w, t3_n) = self.prepare_tier3_prefill(scratch, wave_slots)?;
                    active_miss_waves = t2_w;
                    tier3_miss_count = t3_n;
                } else {
                    kernels.launch_moe_build_active_miss_list(
                        ctx,
                        scratch.exp_offs.device_ptr(),
                        slot_of_exp_ptr,
                        st.miss_exp_ids.device_ptr(),
                        st.stage_slot_of_exp.device_ptr(),
                        st.d_n_miss.device_ptr(),
                        ne,
                    )?;
                    let host_slots = self.vram_cache.as_ref().map_or(ne, |vc| vc.host_slots);
                    let max_waves = host_slots.min(rows_slots).div_ceil(wave_slots);
                    let n_miss = (st.d_n_miss.read_u32()? as usize).min(host_slots.min(rows_slots));
                    active_miss_waves = n_miss.div_ceil(wave_slots).min(max_waves);
                }
            }
            if use_mmq_q8 {
                if !ffn_xq_ready {
                    kernels.launch_quantize_q8_1(ctx, ffn_in_ptr, xq_scratch_ptr, d, n_tok)?;
                }
                match &self.experts {
                    CudaPackedExperts::Separate {
                        gate_exps,
                        gate_dtype,
                        gate_row_bytes,
                        gate_exp_bytes,
                        up_exps,
                        up_dtype,
                        up_row_bytes,
                        up_exp_bytes,
                        down_exps,
                        down_dtype,
                        down_row_bytes,
                        down_exp_bytes,
                    } => {
                        let fused_dual_gu_done = if !self.host_mapped
                            && self.vram_cache.is_none()
                            && *gate_dtype == 8
                            && *up_dtype == 8
                            && n_ff_exp.is_multiple_of(32)
                            && let Some(ge) = gate_exps
                        {
                            kernels.launch_mmq_moe_grouped_dual_gu_swiglu_q8_0(
                                ctx,
                                ge.device_ptr(),
                                up_exps.device_ptr(),
                                xq_scratch_ptr,
                                scratch.exp_offs.device_ptr(),
                                scratch.tile_offs.device_ptr(),
                                scratch.sorted_ts.device_ptr(),
                                0,
                                0,
                                scratch.exp_xq.device_ptr(),
                                n_ff_exp,
                                d,
                                *gate_row_bytes,
                                *up_row_bytes,
                                *gate_exp_bytes,
                                *up_exp_bytes,
                                ne,
                                ku,
                                n_tok,
                                tile_n,
                            )?
                        } else {
                            false
                        };
                        if !fused_dual_gu_done {
                            self.launch_grouped_mmq_q8_proj(
                                ctx,
                                kernels,
                                scratch,
                                up_exps.device_ptr(),
                                vram_u_ptr,
                                slot_of_exp_ptr,
                                xq_scratch_ptr,
                                scratch.exp_up.device_ptr(),
                                *up_dtype,
                                n_ff_exp,
                                d,
                                *up_row_bytes,
                                *up_exp_bytes,
                                n_tok,
                                0,
                                0,
                                use_wave_stage,
                                active_miss_waves,
                                wave_slots,
                                tile_n,
                            )?;
                            if tier3_miss_count > 0
                                && let Some(ref t3) = self.tier3
                            {
                                self.launch_tier3_prefill_waves(
                                    ctx,
                                    kernels,
                                    scratch,
                                    t3.up_src.0.as_ref(),
                                    t3.up_src.1,
                                    up_exps.device_ptr(),
                                    xq_scratch_ptr,
                                    scratch.exp_up.device_ptr(),
                                    *up_dtype,
                                    n_ff_exp,
                                    d,
                                    *up_row_bytes,
                                    *up_exp_bytes,
                                    n_tok,
                                    0,
                                    0,
                                    true,
                                    tile_n,
                                )?;
                            }
                            if let Some(ge) = gate_exps {
                                if tier3_miss_count > 0 {
                                    self.restore_tier2_prefill_tables(scratch)?;
                                }
                                self.launch_grouped_mmq_q8_proj(
                                    ctx,
                                    kernels,
                                    scratch,
                                    ge.device_ptr(),
                                    vram_g_ptr,
                                    slot_of_exp_ptr,
                                    xq_scratch_ptr,
                                    scratch.exp_gate.device_ptr(),
                                    *gate_dtype,
                                    n_ff_exp,
                                    d,
                                    *gate_row_bytes,
                                    *gate_exp_bytes,
                                    n_tok,
                                    0,
                                    0,
                                    use_wave_stage,
                                    active_miss_waves,
                                    wave_slots,
                                    tile_n,
                                )?;
                                if tier3_miss_count > 0
                                    && let Some(ref t3) = self.tier3
                                    && let Some((ref gr, go)) = t3.gate_src
                                {
                                    self.launch_tier3_prefill_waves(
                                        ctx,
                                        kernels,
                                        scratch,
                                        gr.as_ref(),
                                        go,
                                        ge.device_ptr(),
                                        xq_scratch_ptr,
                                        scratch.exp_gate.device_ptr(),
                                        *gate_dtype,
                                        n_ff_exp,
                                        d,
                                        *gate_row_bytes,
                                        *gate_exp_bytes,
                                        n_tok,
                                        0,
                                        0,
                                        true,
                                        tile_n,
                                    )?;
                                }
                                kernels.launch_swiglu_quantize_q8_1(
                                    ctx,
                                    scratch.exp_gate.device_ptr(),
                                    scratch.exp_up.device_ptr(),
                                    scratch.exp_xq.device_ptr(),
                                    n_ff_exp,
                                    rows_slots,
                                )?;
                            } else {
                                kernels.launch_quantize_q8_1(
                                    ctx,
                                    scratch.exp_up.device_ptr(),
                                    scratch.exp_xq.device_ptr(),
                                    n_ff_exp,
                                    rows_slots,
                                )?;
                            }
                        }
                        if tier3_miss_count > 0 {
                            self.restore_tier2_prefill_tables(scratch)?;
                        }
                        self.launch_grouped_mmq_q8_proj(
                            ctx,
                            kernels,
                            scratch,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            scratch.exp_xq.device_ptr(),
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            n_tok,
                            1,
                            1,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                            tile_n,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.down_src.0.as_ref(),
                                t3.down_src.1,
                                down_exps.device_ptr(),
                                scratch.exp_xq.device_ptr(),
                                scratch.slot_outs.device_ptr(),
                                *down_dtype,
                                d,
                                n_ff_exp,
                                *down_row_bytes,
                                *down_exp_bytes,
                                n_tok,
                                1,
                                1,
                                true,
                                tile_n,
                            )?;
                        }
                    }
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps,
                        gate_up_dtype,
                        gate_up_row_bytes,
                        gate_up_exp_bytes,
                        down_exps,
                        down_dtype,
                        down_row_bytes,
                        down_exp_bytes,
                        ..
                    } => {
                        self.launch_grouped_mmq_q8_proj(
                            ctx,
                            kernels,
                            scratch,
                            gate_up_exps.device_ptr(),
                            vram_u_ptr,
                            slot_of_exp_ptr,
                            xq_scratch_ptr,
                            scratch.exp_gate.device_ptr(),
                            *gate_up_dtype,
                            2 * n_ff_exp,
                            d,
                            *gate_up_row_bytes,
                            *gate_up_exp_bytes,
                            n_tok,
                            0,
                            0,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                            tile_n,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.up_src.0.as_ref(),
                                t3.up_src.1,
                                gate_up_exps.device_ptr(),
                                xq_scratch_ptr,
                                scratch.exp_gate.device_ptr(),
                                *gate_up_dtype,
                                2 * n_ff_exp,
                                d,
                                *gate_up_row_bytes,
                                *gate_up_exp_bytes,
                                n_tok,
                                0,
                                0,
                                true,
                                tile_n,
                            )?;
                        }
                        kernels.launch_swiglu_fused_quantize_q8_1(
                            ctx,
                            scratch.exp_gate.device_ptr(),
                            scratch.exp_xq.device_ptr(),
                            n_ff_exp,
                            rows_slots,
                        )?;
                        if tier3_miss_count > 0 {
                            self.restore_tier2_prefill_tables(scratch)?;
                        }
                        self.launch_grouped_mmq_q8_proj(
                            ctx,
                            kernels,
                            scratch,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            scratch.exp_xq.device_ptr(),
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            n_tok,
                            1,
                            1,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                            tile_n,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.down_src.0.as_ref(),
                                t3.down_src.1,
                                down_exps.device_ptr(),
                                scratch.exp_xq.device_ptr(),
                                scratch.slot_outs.device_ptr(),
                                *down_dtype,
                                d,
                                n_ff_exp,
                                *down_row_bytes,
                                *down_exp_bytes,
                                n_tok,
                                1,
                                1,
                                true,
                                tile_n,
                            )?;
                        }
                    }
                }
            } else {
                match &self.experts {
                    CudaPackedExperts::Separate {
                        gate_exps,
                        gate_dtype,
                        gate_row_bytes,
                        gate_exp_bytes,
                        up_exps,
                        up_dtype,
                        up_row_bytes,
                        up_exp_bytes,
                        down_exps,
                        down_dtype,
                        down_row_bytes,
                        down_exp_bytes,
                    } => {
                        self.launch_grouped_wmma_proj(
                            ctx,
                            kernels,
                            scratch,
                            up_exps.device_ptr(),
                            vram_u_ptr,
                            slot_of_exp_ptr,
                            ffn_in_ptr,
                            scratch.exp_up.device_ptr(),
                            *up_dtype,
                            n_ff_exp,
                            d,
                            *up_row_bytes,
                            *up_exp_bytes,
                            n_tok,
                            0,
                            0,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.up_src.0.as_ref(),
                                t3.up_src.1,
                                up_exps.device_ptr(),
                                ffn_in_ptr,
                                scratch.exp_up.device_ptr(),
                                *up_dtype,
                                n_ff_exp,
                                d,
                                *up_row_bytes,
                                *up_exp_bytes,
                                n_tok,
                                0,
                                0,
                                false,
                                tile_n,
                            )?;
                        }
                        let down_f32_ptr = if let Some(ge) = gate_exps {
                            if tier3_miss_count > 0 {
                                self.restore_tier2_prefill_tables(scratch)?;
                            }
                            self.launch_grouped_wmma_proj(
                                ctx,
                                kernels,
                                scratch,
                                ge.device_ptr(),
                                vram_g_ptr,
                                slot_of_exp_ptr,
                                ffn_in_ptr,
                                scratch.exp_gate.device_ptr(),
                                *gate_dtype,
                                n_ff_exp,
                                d,
                                *gate_row_bytes,
                                *gate_exp_bytes,
                                n_tok,
                                0,
                                0,
                                use_wave_stage,
                                active_miss_waves,
                                wave_slots,
                            )?;
                            if tier3_miss_count > 0
                                && let Some(ref t3) = self.tier3
                                && let Some((ref gr, go)) = t3.gate_src
                            {
                                self.launch_tier3_prefill_waves(
                                    ctx,
                                    kernels,
                                    scratch,
                                    gr.as_ref(),
                                    go,
                                    ge.device_ptr(),
                                    ffn_in_ptr,
                                    scratch.exp_gate.device_ptr(),
                                    *gate_dtype,
                                    n_ff_exp,
                                    d,
                                    *gate_row_bytes,
                                    *gate_exp_bytes,
                                    n_tok,
                                    0,
                                    0,
                                    false,
                                    tile_n,
                                )?;
                            }
                            kernels.launch_swiglu(
                                ctx,
                                scratch.exp_gate.device_ptr(),
                                scratch.exp_up.device_ptr(),
                                rows_slots * n_ff_exp,
                            )?;
                            scratch.exp_gate.device_ptr()
                        } else {
                            scratch.exp_up.device_ptr()
                        };
                        if tier3_miss_count > 0 {
                            self.restore_tier2_prefill_tables(scratch)?;
                        }
                        self.launch_grouped_wmma_proj(
                            ctx,
                            kernels,
                            scratch,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            down_f32_ptr,
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            n_tok,
                            1,
                            1,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.down_src.0.as_ref(),
                                t3.down_src.1,
                                down_exps.device_ptr(),
                                down_f32_ptr,
                                scratch.slot_outs.device_ptr(),
                                *down_dtype,
                                d,
                                n_ff_exp,
                                *down_row_bytes,
                                *down_exp_bytes,
                                n_tok,
                                1,
                                1,
                                false,
                                tile_n,
                            )?;
                        }
                    }
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps,
                        gate_up_dtype,
                        gate_up_row_bytes,
                        gate_up_exp_bytes,
                        down_exps,
                        down_dtype,
                        down_row_bytes,
                        down_exp_bytes,
                        ..
                    } => {
                        self.launch_grouped_wmma_proj(
                            ctx,
                            kernels,
                            scratch,
                            gate_up_exps.device_ptr(),
                            vram_u_ptr,
                            slot_of_exp_ptr,
                            ffn_in_ptr,
                            scratch.exp_gate.device_ptr(),
                            *gate_up_dtype,
                            2 * n_ff_exp,
                            d,
                            *gate_up_row_bytes,
                            *gate_up_exp_bytes,
                            n_tok,
                            0,
                            0,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.up_src.0.as_ref(),
                                t3.up_src.1,
                                gate_up_exps.device_ptr(),
                                ffn_in_ptr,
                                scratch.exp_gate.device_ptr(),
                                *gate_up_dtype,
                                2 * n_ff_exp,
                                d,
                                *gate_up_row_bytes,
                                *gate_up_exp_bytes,
                                n_tok,
                                0,
                                0,
                                false,
                                tile_n,
                            )?;
                        }
                        kernels.launch_swiglu_fused(
                            ctx,
                            scratch.exp_gate.device_ptr(),
                            scratch.exp_up.device_ptr(),
                            n_ff_exp,
                            rows_slots,
                        )?;
                        if tier3_miss_count > 0 {
                            self.restore_tier2_prefill_tables(scratch)?;
                        }
                        self.launch_grouped_wmma_proj(
                            ctx,
                            kernels,
                            scratch,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            scratch.exp_up.device_ptr(),
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            n_tok,
                            1,
                            1,
                            use_wave_stage,
                            active_miss_waves,
                            wave_slots,
                        )?;
                        if tier3_miss_count > 0
                            && let Some(ref t3) = self.tier3
                        {
                            self.launch_tier3_prefill_waves(
                                ctx,
                                kernels,
                                scratch,
                                t3.down_src.0.as_ref(),
                                t3.down_src.1,
                                down_exps.device_ptr(),
                                scratch.exp_up.device_ptr(),
                                scratch.slot_outs.device_ptr(),
                                *down_dtype,
                                d,
                                n_ff_exp,
                                *down_row_bytes,
                                *down_exp_bytes,
                                n_tok,
                                1,
                                1,
                                false,
                                tile_n,
                            )?;
                        }
                    }
                }
            }
        } else {
            // 3b. `P0-3` + `P1` + `ADR-034` + `ADR-035` + `ADR-050`: Fused dual `Gate + Up + SwiGLU` `__dp4a`
            // decode/verify path with optional CPU hybrid miss dispatch (`TM_CUDA_HYBRID_CPU_MISS`) and
            // full-SM `__ballot_sync` split PCIe staging (`part_mask = 1` on `main_stream`, `part_mask = 2`
            // `down_exps` overlapped on `aux_stream` behind `moe_indexed_dual_gu_act_staged`!):
            let decode_top_ids_ptr = if let (Some(h_lid), Some(hyb)) =
                (self.hybrid_layer_id, &scratch.hybrid_cpu_miss)
                && rows_slots <= HYBRID_MAX_SLOTS
                && kernels.has_hybrid_cpu_miss()
            {
                let host_lim: i32 = match self.tier3 {
                    Some(ref t3) => t3.host_slots as i32,
                    None => -1,
                };
                kernels.launch_moe_hybrid_dispatch_decode(
                    ctx,
                    scratch.top_ids.device_ptr(),
                    scratch.top_weights.device_ptr(),
                    slot_of_exp_ptr,
                    ffn_in_ptr,
                    hyb.gpu_top_ids.device_ptr(),
                    hyb.mailbox.device_ptr(),
                    hyb.d_seq.device_ptr(),
                    hyb.d_active_seq.device_ptr(),
                    h_lid,
                    rows_slots,
                    n_tok,
                    ku,
                    d,
                    host_lim,
                )?;
                hybrid_dispatched = true;
                hyb.gpu_top_ids.device_ptr()
            } else {
                scratch.top_ids.device_ptr()
            };

            let req_sub_bytes = self.max_single_sub_exp_bytes();
            let mut down_staged_on_aux = false;
            let (decode_stage_ptr, decode_stage_cap) = if self.host_mapped
                && slot_of_exp_ptr != 0
                && 3 * rows_slots <= MOE_STAGE_SLOTS
                && req_sub_bytes > 0
                && kernels.has_decode_miss_staging()
                && let Some(ref st) = scratch.prefill_stage
                && req_sub_bytes <= st.slot_cap_bytes
            {
                let (hg, gb, hu, ub, hd, db) = match &self.experts {
                    CudaPackedExperts::Separate {
                        gate_exps,
                        gate_exp_bytes,
                        up_exps,
                        up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => (
                        gate_exps.as_ref().map_or(0, |b| b.device_ptr()),
                        if gate_exps.is_some() {
                            *gate_exp_bytes
                        } else {
                            0
                        },
                        up_exps.device_ptr(),
                        *up_exp_bytes,
                        down_exps.device_ptr(),
                        *down_exp_bytes,
                    ),
                    CudaPackedExperts::FusedGateUp {
                        gate_up_exps,
                        gate_up_exp_bytes,
                        down_exps,
                        down_exp_bytes,
                        ..
                    } => (
                        0,
                        0,
                        gate_up_exps.device_ptr(),
                        *gate_up_exp_bytes,
                        down_exps.device_ptr(),
                        *down_exp_bytes,
                    ),
                };
                let host_lim_tag = match self.tier3 {
                    Some(ref t3) => ((t3.host_slots + 1) as i32) << 8,
                    None => 0i32,
                };
                let skip_host_stage = self.tier3.as_ref().is_some_and(|t3| t3.host_slots == 0);
                if !skip_host_stage {
                    kernels.launch_moe_stage_decode_misses(
                        ctx,
                        decode_top_ids_ptr,
                        slot_of_exp_ptr,
                        hg,
                        gb,
                        hu,
                        ub,
                        hd,
                        db,
                        st.stage_buf.device_ptr(),
                        st.slot_cap_bytes,
                        rows_slots,
                        1 | host_lim_tag,
                    )?;
                    if let Some(aux_down_ctx) = ctx.fork_aux_stream()? {
                        kernels.launch_moe_stage_decode_misses(
                            &aux_down_ctx,
                            decode_top_ids_ptr,
                            slot_of_exp_ptr,
                            hg,
                            gb,
                            hu,
                            ub,
                            hd,
                            db,
                            st.stage_buf.device_ptr(),
                            st.slot_cap_bytes,
                            rows_slots,
                            2 | host_lim_tag,
                        )?;
                        down_staged_on_aux = true;
                    } else {
                        kernels.launch_moe_stage_decode_misses(
                            ctx,
                            decode_top_ids_ptr,
                            slot_of_exp_ptr,
                            hg,
                            gb,
                            hu,
                            ub,
                            hd,
                            db,
                            st.stage_buf.device_ptr(),
                            st.slot_cap_bytes,
                            rows_slots,
                            2 | host_lim_tag,
                        )?;
                    }
                }
                (st.stage_buf.device_ptr(), st.slot_cap_bytes)
            } else {
                (0, 0)
            };

            let in_xq_ptr = if exp_in_uses_q8 {
                if ffn_xq_ready {
                    xq_scratch_ptr
                } else {
                    kernels.launch_quantize_q8_1(
                        ctx,
                        ffn_in_ptr,
                        scratch.exp_xq.device_ptr(),
                        d,
                        n_tok,
                    )?;
                    scratch.exp_xq.device_ptr()
                }
            } else {
                0
            };

            match &self.experts {
                CudaPackedExperts::Separate {
                    gate_exps,
                    gate_dtype,
                    gate_row_bytes,
                    gate_exp_bytes,
                    up_exps,
                    up_dtype,
                    up_row_bytes,
                    up_exp_bytes,
                    down_exps,
                    down_dtype,
                    down_row_bytes,
                    down_exp_bytes,
                } => {
                    let down_uses_q8 = is_q8_1_moe_dtype(*down_dtype, n_ff_exp);
                    let (down_xq_ptr, down_f32_ptr) = if let Some(ge) = gate_exps {
                        if decode_stage_ptr != 0 {
                            kernels.launch_moe_indexed_dual_gu_act_staged(
                                ctx,
                                ge.device_ptr(),
                                up_exps.device_ptr(),
                                vram_g_ptr,
                                vram_u_ptr,
                                slot_of_exp_ptr,
                                decode_stage_ptr,
                                decode_stage_cap,
                                in_xq_ptr,
                                ffn_in_ptr,
                                decode_top_ids_ptr,
                                0,
                                0,
                                scratch.exp_up.device_ptr(),
                                *gate_dtype,
                                *up_dtype,
                                n_ff_exp,
                                d,
                                *gate_row_bytes,
                                *up_row_bytes,
                                *gate_exp_bytes,
                                *up_exp_bytes,
                                0,
                                ku,
                                n_tok,
                                0,
                                1.0,
                                0.0,
                            )?;
                        } else if !self.host_mapped
                            && self.vram_cache.is_none()
                            && ctx.info().sm_count >= 80
                            && (n_ff_exp.div_ceil(8) * rows_slots)
                                >= (ctx.info().sm_count as usize) * 4
                            && *gate_dtype == 8
                            && *up_dtype == 8
                            && in_xq_ptr != 0
                            && d.is_multiple_of(32)
                            && kernels.launch_moe_indexed_dual_gu_act_nr2_q8_0(
                                ctx,
                                ge.device_ptr(),
                                up_exps.device_ptr(),
                                in_xq_ptr,
                                decode_top_ids_ptr,
                                0,
                                0,
                                scratch.exp_up.device_ptr(),
                                n_ff_exp,
                                d,
                                *gate_row_bytes,
                                *up_row_bytes,
                                *gate_exp_bytes,
                                *up_exp_bytes,
                                0,
                                ku,
                                n_tok,
                                0,
                                1.0,
                                0.0,
                            )?
                        {
                            // `ADR-047` (`B-P2-3`): High-SM all-VRAM `NR=2` `Q8_0` dual Gate+Up+SwiGLU!
                        } else {
                            kernels.launch_moe_indexed_dual_gu_act(
                                ctx,
                                ge.device_ptr(),
                                up_exps.device_ptr(),
                                vram_g_ptr,
                                vram_u_ptr,
                                slot_of_exp_ptr,
                                in_xq_ptr,
                                ffn_in_ptr,
                                decode_top_ids_ptr,
                                0,
                                0,
                                scratch.exp_up.device_ptr(),
                                *gate_dtype,
                                *up_dtype,
                                n_ff_exp,
                                d,
                                *gate_row_bytes,
                                *up_row_bytes,
                                *gate_exp_bytes,
                                *up_exp_bytes,
                                0,
                                ku,
                                n_tok,
                                0,
                                1.0,
                                0.0,
                            )?;
                        }
                        if down_uses_q8 {
                            kernels.launch_quantize_q8_1(
                                ctx,
                                scratch.exp_up.device_ptr(),
                                scratch.exp_xq.device_ptr(),
                                n_ff_exp,
                                rows_slots,
                            )?;
                            (scratch.exp_xq.device_ptr(), scratch.exp_up.device_ptr())
                        } else {
                            (0, scratch.exp_up.device_ptr())
                        }
                    } else {
                        if decode_stage_ptr != 0 {
                            kernels.launch_moe_indexed_gemv_q8_1_staged(
                                ctx,
                                up_exps.device_ptr(),
                                vram_u_ptr,
                                slot_of_exp_ptr,
                                decode_stage_ptr,
                                decode_stage_cap,
                                in_xq_ptr,
                                ffn_in_ptr,
                                decode_top_ids_ptr,
                                scratch.top_weights.device_ptr(),
                                0,
                                scratch.exp_up.device_ptr(),
                                *up_dtype,
                                n_ff_exp,
                                d,
                                *up_row_bytes,
                                *up_exp_bytes,
                                ku,
                                n_tok,
                                0,
                                0,
                            )?;
                        } else {
                            kernels.launch_moe_indexed_gemv_q8_1(
                                ctx,
                                up_exps.device_ptr(),
                                vram_u_ptr,
                                slot_of_exp_ptr,
                                in_xq_ptr,
                                ffn_in_ptr,
                                decode_top_ids_ptr,
                                scratch.top_weights.device_ptr(),
                                0,
                                scratch.exp_up.device_ptr(),
                                *up_dtype,
                                n_ff_exp,
                                d,
                                *up_row_bytes,
                                *up_exp_bytes,
                                ku,
                                n_tok,
                                0,
                                0,
                            )?;
                        }
                        if down_uses_q8 {
                            kernels.launch_quantize_q8_1(
                                ctx,
                                scratch.exp_up.device_ptr(),
                                scratch.exp_xq.device_ptr(),
                                n_ff_exp,
                                rows_slots,
                            )?;
                            (scratch.exp_xq.device_ptr(), scratch.exp_up.device_ptr())
                        } else {
                            (0, scratch.exp_up.device_ptr())
                        }
                    };
                    if down_staged_on_aux {
                        ctx.join_aux_stream()?;
                        aux_joined = true;
                    }
                    if decode_stage_ptr != 0 {
                        kernels.launch_moe_indexed_gemv_q8_1_staged(
                            ctx,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            decode_stage_ptr,
                            decode_stage_cap,
                            down_xq_ptr,
                            down_f32_ptr,
                            decode_top_ids_ptr,
                            scratch.top_weights.device_ptr(),
                            0,
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            ku,
                            n_tok,
                            1,
                            1,
                        )?;
                    } else {
                        kernels.launch_moe_indexed_gemv_q8_1(
                            ctx,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            down_xq_ptr,
                            down_f32_ptr,
                            decode_top_ids_ptr,
                            scratch.top_weights.device_ptr(),
                            0,
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            ku,
                            n_tok,
                            1,
                            1,
                        )?;
                    }
                }
                CudaPackedExperts::FusedGateUp {
                    gate_up_exps,
                    gate_up_dtype,
                    gate_up_row_bytes,
                    gate_up_exp_bytes,
                    half_exp_bytes,
                    down_exps,
                    down_dtype,
                    down_row_bytes,
                    down_exp_bytes,
                } => {
                    if decode_stage_ptr != 0 {
                        kernels.launch_moe_indexed_dual_gu_act_staged(
                            ctx,
                            gate_up_exps.device_ptr(),
                            gate_up_exps.device_ptr(),
                            vram_u_ptr,
                            vram_u_ptr,
                            slot_of_exp_ptr,
                            decode_stage_ptr,
                            decode_stage_cap,
                            in_xq_ptr,
                            ffn_in_ptr,
                            decode_top_ids_ptr,
                            0,
                            0,
                            scratch.exp_up.device_ptr(),
                            *gate_up_dtype,
                            *gate_up_dtype,
                            n_ff_exp,
                            d,
                            *gate_up_row_bytes,
                            *gate_up_row_bytes,
                            *gate_up_exp_bytes,
                            *gate_up_exp_bytes,
                            *half_exp_bytes,
                            ku,
                            n_tok,
                            0,
                            1.0,
                            0.0,
                        )?;
                    } else if !self.host_mapped
                        && self.vram_cache.is_none()
                        && ctx.info().sm_count >= 80
                        && (n_ff_exp.div_ceil(8) * rows_slots) >= (ctx.info().sm_count as usize) * 4
                        && *gate_up_dtype == 8
                        && in_xq_ptr != 0
                        && d.is_multiple_of(32)
                        && kernels.launch_moe_indexed_dual_gu_act_nr2_q8_0(
                            ctx,
                            gate_up_exps.device_ptr(),
                            gate_up_exps.device_ptr(),
                            in_xq_ptr,
                            decode_top_ids_ptr,
                            0,
                            0,
                            scratch.exp_up.device_ptr(),
                            n_ff_exp,
                            d,
                            *gate_up_row_bytes,
                            *gate_up_row_bytes,
                            *gate_up_exp_bytes,
                            *gate_up_exp_bytes,
                            *half_exp_bytes,
                            ku,
                            n_tok,
                            0,
                            1.0,
                            0.0,
                        )?
                    {
                        // `ADR-047` (`B-P2-3`): High-SM all-VRAM `NR=2` `Q8_0` FusedGateUp!
                    } else {
                        kernels.launch_moe_indexed_dual_gu_act(
                            ctx,
                            gate_up_exps.device_ptr(),
                            gate_up_exps.device_ptr(),
                            vram_u_ptr,
                            vram_u_ptr,
                            slot_of_exp_ptr,
                            in_xq_ptr,
                            ffn_in_ptr,
                            decode_top_ids_ptr,
                            0,
                            0,
                            scratch.exp_up.device_ptr(),
                            *gate_up_dtype,
                            *gate_up_dtype,
                            n_ff_exp,
                            d,
                            *gate_up_row_bytes,
                            *gate_up_row_bytes,
                            *gate_up_exp_bytes,
                            *gate_up_exp_bytes,
                            *half_exp_bytes,
                            ku,
                            n_tok,
                            0,
                            1.0,
                            0.0,
                        )?;
                    }
                    let down_uses_q8 = is_q8_1_moe_dtype(*down_dtype, n_ff_exp);
                    let down_xq_ptr = if down_uses_q8 {
                        kernels.launch_quantize_q8_1(
                            ctx,
                            scratch.exp_up.device_ptr(),
                            scratch.exp_xq.device_ptr(),
                            n_ff_exp,
                            rows_slots,
                        )?;
                        scratch.exp_xq.device_ptr()
                    } else {
                        0
                    };
                    if down_staged_on_aux {
                        ctx.join_aux_stream()?;
                        aux_joined = true;
                    }
                    if decode_stage_ptr != 0 {
                        kernels.launch_moe_indexed_gemv_q8_1_staged(
                            ctx,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            decode_stage_ptr,
                            decode_stage_cap,
                            down_xq_ptr,
                            scratch.exp_up.device_ptr(),
                            decode_top_ids_ptr,
                            scratch.top_weights.device_ptr(),
                            0,
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            ku,
                            n_tok,
                            1,
                            1,
                        )?;
                    } else {
                        kernels.launch_moe_indexed_gemv_q8_1(
                            ctx,
                            down_exps.device_ptr(),
                            vram_d_ptr,
                            slot_of_exp_ptr,
                            down_xq_ptr,
                            scratch.exp_up.device_ptr(),
                            decode_top_ids_ptr,
                            scratch.top_weights.device_ptr(),
                            0,
                            scratch.slot_outs.device_ptr(),
                            *down_dtype,
                            d,
                            n_ff_exp,
                            *down_row_bytes,
                            *down_exp_bytes,
                            ku,
                            n_tok,
                            1,
                            1,
                        )?;
                    }
                }
            }
        }

        // 4. Optional shared expert (already queued early onto `aux_shexp_ctx` when `!use_grouped_wmma`,
        //    then joins into `0-ULP` fused `moe_reduce_slots_shexp_add_f32` — 100% CUDA-Graph capturable!)
        if let Some(ref sh) = self.shared_expert {
            if !shexp_queued_early {
                let sh_ctx = aux_shexp_ctx.as_ref().unwrap_or(ctx);
                Self::encode_shared_expert_compute(
                    sh,
                    sh_ctx,
                    kernels,
                    scratch,
                    xq_scratch_ptr,
                    hb_ptr,
                    hb2_ptr,
                    ffn_in_ptr,
                    d,
                    n_tok,
                    ffn_xq_ready,
                    aux_shexp_ctx.is_some(),
                    fuse_router_shexp_gate,
                )?;
            }

            if aux_shexp_ctx.is_some() && !aux_joined {
                ctx.join_aux_stream()?;
            }

            // `ADR-050`: Collect CPU-computed missed expert slots into `scratch.slot_outs` BEFORE
            // deterministic `0..ku` reduction so GPU + CPU + SharedExpert execute maximally overlapped!
            if hybrid_dispatched && let Some(ref hyb) = scratch.hybrid_cpu_miss {
                kernels.launch_moe_hybrid_collect_slots(
                    ctx,
                    hyb.mailbox.device_ptr(),
                    hyb.cpu_out_off_bytes,
                    hyb.d_active_seq.device_ptr(),
                    scratch.slot_outs.device_ptr(),
                    d,
                )?;
            }

            let opt_gate_ptr = if fuse_router_shexp_gate {
                scratch.logits.device_ptr() + (ne * 4) as u64
            } else if sh.w_gate_inp_shexp.is_some() {
                scratch.shexp_gate.device_ptr()
            } else {
                0
            };
            if !kernels.launch_moe_reduce_slots_shexp_add(
                ctx,
                scratch.slot_outs.device_ptr(),
                hb2_ptr,
                opt_gate_ptr,
                ffn_out_ptr,
                d,
                ku,
                n_tok,
            )? {
                kernels.launch_moe_reduce_slots(
                    ctx,
                    scratch.slot_outs.device_ptr(),
                    ffn_out_ptr,
                    d,
                    ku,
                    n_tok,
                )?;
                if sh.w_gate_inp_shexp.is_some() {
                    kernels.launch_scale_rows_by_sigmoid_scalar(
                        ctx,
                        hb2_ptr,
                        scratch.shexp_gate.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                kernels.launch_add_scaled(ctx, ffn_out_ptr, hb2_ptr, 1.0, n_tok * d)?;
            }
        } else {
            if hybrid_dispatched && let Some(ref hyb) = scratch.hybrid_cpu_miss {
                kernels.launch_moe_hybrid_collect_slots(
                    ctx,
                    hyb.mailbox.device_ptr(),
                    hyb.cpu_out_off_bytes,
                    hyb.d_active_seq.device_ptr(),
                    scratch.slot_outs.device_ptr(),
                    d,
                )?;
            }
            // Deterministic `0..ku` slot reduction (`[n_tok, ku, d] -> [n_tok, d]`, zero atomicAdd!)
            kernels.launch_moe_reduce_slots(
                ctx,
                scratch.slot_outs.device_ptr(),
                ffn_out_ptr,
                d,
                ku,
                n_tok,
            )?;
        }

        if hybrid_dispatched
            && let Some(ref hyb) = scratch.hybrid_cpu_miss
            && hyb.is_non_graph_armed()
        {
            hyb.service_non_graph_layer(ctx)?;
        }

        Ok(())
    }
}

struct CudaLlamaLayer {
    attn_norm: Option<CudaBuffer>,
    ffn_norm: Option<CudaBuffer>,
    post_attn_norm: Option<CudaBuffer>,
    post_ffn_norm: Option<CudaBuffer>,
    q_norm: Option<(CudaBuffer, usize, usize)>, // (buf, n_heads_for_norm, norm_dim)
    k_norm: Option<(CudaBuffer, usize, usize)>,
    bq: Option<CudaBuffer>,
    bk: Option<CudaBuffer>,
    bv: Option<CudaBuffer>,
    bo: Option<CudaBuffer>,
    b_gate: Option<CudaBuffer>,
    b_up: Option<CudaBuffer>,
    b_down: Option<CudaBuffer>,
    wq: CudaMat,
    wk: CudaMat,
    wv: CudaMat,
    wo: CudaMat,
    w_gate: Option<CudaMat>,
    w_up: Option<CudaMat>,
    w_down: Option<CudaMat>,
    moe: Option<CudaMoeLayer>,
    k_cache: CudaBuffer,
    v_cache: CudaBuffer,
}

/// High-throughput CUDA runner for dense & sparse-MoE `LlamaModel` families.
pub struct LlamaCudaRunner {
    pub ctx: CudaContext,
    pub kernels: CudaKernels,
    pub cfg: LlamaConfig,
    pub max_ctx: usize,
    pub kv_type: KvType,
    pub vram_bytes: usize,
    pub model_weight_bytes: usize,

    token_embd: CudaMat,
    output_norm: CudaBuffer,
    output: CudaMat,
    output_bias: Option<CudaBuffer>,
    rope_inv_freqs: CudaBuffer,
    rope_inv_freqs_swa: CudaBuffer,
    layers: Vec<CudaLlamaLayer>,

    // Pre-allocated Arena scratch on GPU (zero allocations on forward/decode!)
    pinned_ids: CudaPinnedBuffer,
    pinned_pos: CudaPinnedBuffer,
    token_ids_buf: CudaBuffer,
    pos_buf: CudaBuffer,
    decode_graphs: [Option<CudaGraphExec>; 3], // [no_logits, logits, greedy]
    x: CudaBuffer,
    xb: CudaBuffer,
    xb2: CudaBuffer,
    q: CudaBuffer,
    k: CudaBuffer,
    v: CudaBuffer,
    hb: CudaBuffer,
    hb2: CudaBuffer,
    xq_scratch: CudaBuffer,
    moe_scratch: Option<CudaMoeScratch>,
    logits_dev: CudaBuffer,
    argmax_dev: CudaBuffer,
    logits_host: Vec<f32>,
    pub host_offloaded_moe_layers: usize,
}

impl LlamaCudaRunner {
    pub fn from_gguf(gguf: &GgufFile, max_ctx: usize) -> Result<Self, CudaError> {
        Self::from_gguf_with_kv_type(gguf, max_ctx, KvType::F16)
    }

    pub fn from_gguf_with_kv_type(
        gguf: &GgufFile,
        max_ctx: usize,
        kv_type: KvType,
    ) -> Result<Self, CudaError> {
        let cpu_m = LlamaModel::from_gguf(gguf)?;
        let cfg = cpu_m.cfg.clone();
        let ctx = CudaContext::new(None)?;
        let kernels = CudaKernels::load(&ctx)?;

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        if kv_type == KvType::Q8_0 && !kv_dim.is_multiple_of(32) {
            return Err(CudaError::InvalidDimensions(format!(
                "Q8_0 KV cache requires kv_dim ({kv_dim}) divisible by 32"
            )));
        }

        let kv_layer_bytes = match kv_type {
            KvType::F16 => max_ctx * kv_dim * 2,
            KvType::Q8_0 => max_ctx * (kv_dim / 32) * 34,
        };
        let total_kv_bytes = cfg.n_layers * 2 * kv_layer_bytes;

        // Estimate weight + KV + scratch VRAM BEFORE allocating (`AGENTS.md` Rule #6)
        let tied_output =
            std::ptr::eq(cpu_m.token_embd.bytes.as_ptr(), cpu_m.output.bytes.as_ptr());
        let mut weight_bytes = cpu_m.token_embd.bytes.len()
            + if tied_output {
                0
            } else {
                cpu_m.output.bytes.len()
            };
        let mut moe_exp_sizes = Vec::new();
        for l in &cpu_m.layers {
            weight_bytes +=
                l.wq.bytes.len() + l.wk.bytes.len() + l.wv.bytes.len() + l.wo.bytes.len();
            weight_bytes += l.w_gate.bytes.len() + l.w_up.bytes.len() + l.w_down.bytes.len();
            if let Some(ref moe) = l.moe {
                weight_bytes += moe_weight_bytes(moe);
                moe_exp_sizes.push(moe_expert_only_bytes(moe));
            }
        }
        let (free_vram, _) = ctx.mem_info()?;
        let reserve = if moe_exp_sizes.is_empty() {
            64 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        };
        let needed_bytes = weight_bytes + total_kv_bytes + reserve;
        let expert_profile = if moe_exp_sizes.is_empty() {
            None
        } else {
            try_load_expert_profile(gguf.path(), moe_exp_sizes.len(), cfg.n_expert)
        };
        let Some(moe_placement) = plan_moe_layer_placement(
            free_vram,
            needed_bytes,
            &moe_exp_sizes,
            cfg.n_expert,
            expert_profile.as_ref(),
        ) else {
            return Err(CudaError::OutOfDeviceMemory {
                needed_mib: needed_bytes as f64 / (1024.0 * 1024.0),
                free_mib: free_vram as f64 / (1024.0 * 1024.0),
                max_ctx,
                device: ctx.info().name.clone(),
            });
        };

        let token_embd = upload_mat(&ctx, &cpu_m.token_embd)?;
        let output_norm = ctx.alloc_from_f32(&cpu_m.output_norm)?;
        let output = if tied_output {
            token_embd.clone()
        } else {
            upload_mat(&ctx, &cpu_m.output)?
        };
        let output_bias = match &cpu_m.output_bias {
            Some(b) => Some(ctx.alloc_from_f32(b)?),
            None => None,
        };

        let inv_f32: Vec<f32> = if max_ctx > cfg.rope_orig_ctx {
            cpu_m
                .rope_inv_freqs_long
                .as_ref()
                .unwrap_or(&cpu_m.rope_inv_freqs)
                .iter()
                .map(|&v| v as f32)
                .collect()
        } else {
            cpu_m.rope_inv_freqs.iter().map(|&v| v as f32).collect()
        };
        let inv_swa_f32: Vec<f32> = cpu_m.rope_inv_freqs_swa.iter().map(|&v| v as f32).collect();
        let rope_inv_freqs = ctx.alloc_from_f32(&inv_f32)?;
        let rope_inv_freqs_swa = ctx.alloc_from_f32(&inv_swa_f32)?;

        let opt_f32 = |v: &Option<Vec<f32>>| -> Result<Option<CudaBuffer>, CudaError> {
            match v {
                Some(s) => Ok(Some(ctx.alloc_from_f32(s)?)),
                None => Ok(None),
            }
        };

        let mut moe_seen = 0usize;
        let mut offload_moe_count = 0usize;
        let mut max_offloaded_sub_exp_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (il, l) in cpu_m.layers.iter().enumerate() {
            let q_norm = match &l.q_norm {
                Some(qn) => {
                    let (nh, nd) = if qn.len() == q_dim {
                        (1, q_dim)
                    } else {
                        (cfg.n_head, cfg.head_dim)
                    };
                    Some((ctx.alloc_from_f32(qn)?, nh, nd))
                }
                None => None,
            };
            let k_norm = match &l.k_norm {
                Some(kn) => {
                    let (nh, nd) = if kn.len() == kv_dim {
                        (1, kv_dim)
                    } else {
                        (cfg.n_head_kv, cfg.head_dim)
                    };
                    Some((ctx.alloc_from_f32(kn)?, nh, nd))
                }
                None => None,
            };

            let has_dense_ffn = l.w_up.rows > 0;
            let moe = match &l.moe {
                Some(m) => {
                    let (host_map, slot_ovr) = moe_placement
                        .get(moe_seen)
                        .copied()
                        .unwrap_or((false, None));
                    let prof_row = expert_profile
                        .as_ref()
                        .and_then(|p| p.layer_scores(moe_seen, cfg.n_expert));
                    moe_seen += 1;
                    let uploaded = CudaMoeLayer::upload_with_offload_and_cache(
                        &ctx, m, cfg.n_embd, host_map, slot_ovr, prof_row,
                    )?;
                    if uploaded.host_mapped {
                        offload_moe_count += 1;
                        max_offloaded_sub_exp_bytes =
                            max_offloaded_sub_exp_bytes.max(uploaded.max_single_sub_exp_bytes());
                    }
                    if gguf.shard_count() > 1 {
                        gguf.drop_tensor_page_cache(&format!("blk.{il}.ffn_gate_exps.weight"));
                        gguf.drop_tensor_page_cache(&format!("blk.{il}.ffn_up_exps.weight"));
                        gguf.drop_tensor_page_cache(&format!("blk.{il}.ffn_down_exps.weight"));
                    }
                    Some(uploaded)
                }
                None => None,
            };

            layers.push(CudaLlamaLayer {
                attn_norm: opt_f32(&l.attn_norm)?,
                ffn_norm: opt_f32(&l.ffn_norm)?,
                post_attn_norm: opt_f32(&l.post_attn_norm)?,
                post_ffn_norm: opt_f32(&l.post_ffn_norm)?,
                q_norm,
                k_norm,
                bq: opt_f32(&l.bq)?,
                bk: opt_f32(&l.bk)?,
                bv: opt_f32(&l.bv)?,
                bo: opt_f32(&l.bo)?,
                b_gate: opt_f32(&l.b_gate)?,
                b_up: opt_f32(&l.b_up)?,
                b_down: opt_f32(&l.b_down)?,
                wq: upload_mat(&ctx, &l.wq)?,
                wk: upload_mat(&ctx, &l.wk)?,
                wv: upload_mat(&ctx, &l.wv)?,
                wo: upload_mat(&ctx, &l.wo)?,
                w_gate: if has_dense_ffn {
                    Some(upload_mat(&ctx, &l.w_gate)?)
                } else {
                    None
                },
                w_up: if has_dense_ffn {
                    Some(upload_mat(&ctx, &l.w_up)?)
                } else {
                    None
                },
                w_down: if has_dense_ffn {
                    Some(upload_mat(&ctx, &l.w_down)?)
                } else {
                    None
                },
                moe,
                k_cache: ctx.alloc_zeroed(kv_layer_bytes)?,
                v_cache: ctx.alloc_zeroed(kv_layer_bytes)?,
            });
        }

        let ff_max = cfg
            .n_ff
            .max(cfg.max_n_ff_exp)
            .max(cfg.max_n_ff_shexp)
            .max(cfg.n_embd);
        let max_cols = cfg.n_embd.max(ff_max).max(q_dim).next_multiple_of(32);

        let pinned_ids = ctx.alloc_pinned(MAX_CUDA_BATCH * 4)?;
        let pinned_pos = ctx.alloc_pinned(4)?;
        let token_ids_buf = ctx.alloc_zeroed(MAX_CUDA_BATCH * 4)?;
        let pos_buf = ctx.alloc_zeroed(4)?;
        let x = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd * 4)?;
        let xb = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd.max(q_dim) * 4)?;
        let xb2 = ctx.alloc_zeroed(MAX_CUDA_BATCH * cfg.n_embd * 4)?;
        let q = ctx.alloc_zeroed(MAX_CUDA_BATCH * q_dim * 4)?;
        let k = ctx.alloc_zeroed(MAX_CUDA_BATCH * kv_dim * 4)?;
        let v = ctx.alloc_zeroed(MAX_CUDA_BATCH * kv_dim * 4)?;
        let hb = ctx.alloc_zeroed(MAX_CUDA_BATCH * ff_max.max(1) * 4)?;
        let hb2 = ctx.alloc_zeroed(MAX_CUDA_BATCH * ff_max.max(1) * 4)?;
        let xq_scratch = ctx.alloc_zeroed(MAX_CUDA_BATCH * (max_cols / 32) * BLOCK_Q8_1_BYTES)?;

        let mut moe_scratch = if cfg.n_expert > 0 {
            Some(CudaMoeScratch::alloc_with_stage(
                &ctx,
                cfg.n_embd,
                cfg.n_expert,
                cfg.n_expert_used,
                cfg.max_n_ff_exp,
                max_offloaded_sub_exp_bytes,
            )?)
        } else {
            None
        };
        if let Some(ref mut ms) = moe_scratch
            && offload_moe_count > 0
        {
            let mut moe_refs: Vec<&mut CudaMoeLayer> =
                layers.iter_mut().filter_map(|l| l.moe.as_mut()).collect();
            ms.hybrid_cpu_miss = HybridCpuMissEngine::try_new(
                &ctx,
                &kernels,
                cfg.n_embd,
                cfg.max_n_ff_exp,
                cfg.n_expert_used,
                &mut moe_refs,
            )?;
        }

        let spec_rows = MAX_SPEC_WINDOW + 1;
        let logits_dev = ctx.alloc_zeroed(spec_rows * cfg.vocab_size * 4)?;
        let argmax_dev = ctx.alloc_zeroed(spec_rows * 4)?;
        ctx.synchronize()?;

        let (free_after, _) = ctx.mem_info()?;
        let vram_bytes = free_vram.saturating_sub(free_after);

        Ok(Self {
            ctx,
            kernels,
            cfg: cfg.clone(),
            max_ctx,
            kv_type,
            vram_bytes,
            model_weight_bytes: weight_bytes,
            token_embd,
            output_norm,
            output,
            output_bias,
            rope_inv_freqs,
            rope_inv_freqs_swa,
            layers,
            pinned_ids,
            pinned_pos,
            token_ids_buf,
            pos_buf,
            decode_graphs: [None, None, None],
            x,
            xb,
            xb2,
            q,
            k,
            v,
            hb,
            hb2,
            xq_scratch,
            moe_scratch,
            logits_dev,
            argmax_dev,
            logits_host: vec![0.0f32; cfg.vocab_size],
            host_offloaded_moe_layers: offload_moe_count,
        })
    }

    pub fn reset_state(&mut self) -> Result<(), CudaError> {
        for l in &self.layers {
            l.k_cache.zero()?;
            l.v_cache.zero()?;
        }
        self.ctx.synchronize()
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits_host
    }

    #[inline]
    fn rope_type_int(&self, layer_idx: usize) -> i32 {
        if !self.cfg.layer_uses_rope(layer_idx) {
            -1
        } else {
            match self.cfg.rope_type {
                RopeType::Norm => 0,
                RopeType::Neox => 2,
            }
        }
    }

    fn encode_chunk(
        &self,
        n_tok: usize,
        start_pos: usize,
        pos_dev_ptr: CUdeviceptr,
        preloaded_embed: bool,
        compute_last_logits: bool,
        compute_argmax: bool,
    ) -> Result<(), CudaError> {
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let is_q8_kv = self.kv_type == KvType::Q8_0;
        let can_share_xq = n_tok <= crate::kernels::MMVQ_MAX_TOK && d.is_multiple_of(32);

        // 1. Embedding lookup
        if !preloaded_embed {
            self.kernels.launch_embed(
                &self.ctx,
                &self.token_embd,
                self.token_ids_buf.device_ptr(),
                self.x.device_ptr(),
                n_tok,
                self.cfg.embedding_scale,
            )?;
        }

        // 2. Transformer blocks
        for (il, layer) in self.layers.iter().enumerate() {
            let attn_in_ptr = if let Some(ref an) = layer.attn_norm {
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    self.x.device_ptr(),
                    an.device_ptr(),
                    self.xb.device_ptr(),
                    d,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
                self.xb.device_ptr()
            } else {
                self.x.device_ptr()
            };

            // Pre-quantize `attn_in` once for Q, K, V if using MMVQ (`n_tok <= 8`)!
            let qkv_uses_q8 = matches!(
                layer.wq.dtype,
                DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
            );
            if can_share_xq && qkv_uses_q8 {
                self.kernels.launch_quantize_q8_1(
                    &self.ctx,
                    attn_in_ptr,
                    self.xq_scratch.device_ptr(),
                    d,
                    n_tok,
                )?;
            }

            self.kernels.launch_linear(
                &self.ctx,
                &layer.wq,
                attn_in_ptr,
                self.xq_scratch.device_ptr(),
                can_share_xq && qkv_uses_q8,
                self.q.device_ptr(),
                n_tok,
                false,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &layer.wk,
                attn_in_ptr,
                self.xq_scratch.device_ptr(),
                can_share_xq && qkv_uses_q8,
                self.k.device_ptr(),
                n_tok,
                false,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &layer.wv,
                attn_in_ptr,
                self.xq_scratch.device_ptr(),
                can_share_xq && qkv_uses_q8,
                self.v.device_ptr(),
                n_tok,
                false,
            )?;

            if let Some(ref bq) = layer.bq {
                self.kernels.launch_add_bias(
                    &self.ctx,
                    self.q.device_ptr(),
                    bq.device_ptr(),
                    q_dim,
                    n_tok,
                )?;
            }
            if let Some(ref bk) = layer.bk {
                self.kernels.launch_add_bias(
                    &self.ctx,
                    self.k.device_ptr(),
                    bk.device_ptr(),
                    kv_dim,
                    n_tok,
                )?;
            }
            if let Some(ref bv) = layer.bv {
                self.kernels.launch_add_bias(
                    &self.ctx,
                    self.v.device_ptr(),
                    bv.device_ptr(),
                    kv_dim,
                    n_tok,
                )?;
            }

            if let Some((ref qn, nh, nd)) = layer.q_norm {
                self.kernels.launch_qk_rms_norm(
                    &self.ctx,
                    self.q.device_ptr(),
                    qn.device_ptr(),
                    nh,
                    nd,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some((ref kn, nh, nd)) = layer.k_norm {
                self.kernels.launch_qk_rms_norm(
                    &self.ctx,
                    self.k.device_ptr(),
                    kn.device_ptr(),
                    nh,
                    nd,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
            }

            let rope_buf = if self.cfg.has_dual_rope_swa() && self.cfg.layer_window(il).is_some() {
                &self.rope_inv_freqs_swa
            } else {
                &self.rope_inv_freqs
            };
            self.kernels.launch_rope_qk(
                &self.ctx,
                self.q.device_ptr(),
                self.k.device_ptr(),
                rope_buf.device_ptr(),
                self.cfg.n_head,
                self.cfg.n_head_kv,
                self.cfg.head_dim,
                self.cfg.rope_dim,
                self.rope_type_int(il),
                start_pos,
                pos_dev_ptr,
                n_tok,
            )?;

            if is_q8_kv {
                self.kernels.launch_write_kv_q8_0(
                    &self.ctx,
                    self.k.device_ptr(),
                    self.v.device_ptr(),
                    layer.k_cache.device_ptr(),
                    layer.v_cache.device_ptr(),
                    kv_dim,
                    start_pos,
                    pos_dev_ptr,
                    n_tok,
                )?;
            } else {
                self.kernels.launch_write_kv_f16(
                    &self.ctx,
                    self.k.device_ptr(),
                    self.v.device_ptr(),
                    layer.k_cache.device_ptr(),
                    layer.v_cache.device_ptr(),
                    kv_dim,
                    start_pos,
                    pos_dev_ptr,
                    n_tok,
                )?;
            }

            let swa_win = self.cfg.layer_window(il).unwrap_or(0);
            self.kernels.launch_flash_attn_gqa(
                &self.ctx,
                self.q.device_ptr(),
                layer.k_cache.device_ptr(),
                layer.v_cache.device_ptr(),
                self.xb.device_ptr(),
                is_q8_kv,
                self.cfg.n_head,
                self.cfg.n_head_kv,
                self.cfg.head_dim,
                start_pos,
                pos_dev_ptr,
                n_tok,
                swa_win,
                self.cfg.attn_scale,
                0.0,
            )?;

            self.kernels.launch_linear(
                &self.ctx,
                &layer.wo,
                self.xb.device_ptr(),
                self.xq_scratch.device_ptr(),
                false,
                self.xb2.device_ptr(),
                n_tok,
                false,
            )?;
            if let Some(ref bo) = layer.bo {
                self.kernels.launch_add_bias(
                    &self.ctx,
                    self.xb2.device_ptr(),
                    bo.device_ptr(),
                    d,
                    n_tok,
                )?;
            }
            if let Some(ref pan) = layer.post_attn_norm {
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    self.xb2.device_ptr(),
                    pan.device_ptr(),
                    self.xb.device_ptr(),
                    d,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
                self.kernels.launch_add_scaled(
                    &self.ctx,
                    self.x.device_ptr(),
                    self.xb.device_ptr(),
                    self.cfg.residual_scale,
                    n_tok * d,
                )?;
            } else {
                self.kernels.launch_add_scaled(
                    &self.ctx,
                    self.x.device_ptr(),
                    self.xb2.device_ptr(),
                    self.cfg.residual_scale,
                    n_tok * d,
                )?;
            }

            // FFN (Dense SwiGLU or Sparse MoE)
            let ffn_in_ptr = if let Some(ref fn_norm) = layer.ffn_norm {
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    self.x.device_ptr(),
                    fn_norm.device_ptr(),
                    self.xb.device_ptr(),
                    d,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
                self.xb.device_ptr()
            } else {
                self.x.device_ptr()
            };

            if let Some(ref moe) = layer.moe {
                self.encode_moe_ffn(moe, ffn_in_ptr, self.xb2.device_ptr(), n_tok)?;
            } else {
                let wg = layer.w_gate.as_ref().expect("dense w_gate");
                let wu = layer.w_up.as_ref().expect("dense w_up");
                let wd = layer.w_down.as_ref().expect("dense w_down");
                let ffn_uses_q8 = matches!(
                    wg.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if can_share_xq && ffn_uses_q8 {
                    self.kernels.launch_quantize_q8_1(
                        &self.ctx,
                        ffn_in_ptr,
                        self.xq_scratch.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
                self.kernels.launch_linear(
                    &self.ctx,
                    wg,
                    ffn_in_ptr,
                    self.xq_scratch.device_ptr(),
                    can_share_xq && ffn_uses_q8,
                    self.hb.device_ptr(),
                    n_tok,
                    false,
                )?;
                self.kernels.launch_linear(
                    &self.ctx,
                    wu,
                    ffn_in_ptr,
                    self.xq_scratch.device_ptr(),
                    can_share_xq && ffn_uses_q8,
                    self.hb2.device_ptr(),
                    n_tok,
                    false,
                )?;
                if let Some(ref bg) = layer.b_gate {
                    self.kernels.launch_add_bias(
                        &self.ctx,
                        self.hb.device_ptr(),
                        bg.device_ptr(),
                        self.cfg.n_ff,
                        n_tok,
                    )?;
                }
                if let Some(ref bu) = layer.b_up {
                    self.kernels.launch_add_bias(
                        &self.ctx,
                        self.hb2.device_ptr(),
                        bu.device_ptr(),
                        self.cfg.n_ff,
                        n_tok,
                    )?;
                }
                let down_uses_q8 = matches!(
                    wd.dtype,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q5K | DType::Q6K
                );
                if n_tok <= crate::kernels::MMVQ_MAX_TOK
                    && down_uses_q8
                    && self.cfg.n_ff.is_multiple_of(32)
                {
                    self.kernels.launch_swiglu_quantize_q8_1(
                        &self.ctx,
                        self.hb.device_ptr(),
                        self.hb2.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        self.cfg.n_ff,
                        n_tok,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        wd,
                        self.hb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        true,
                        self.xb2.device_ptr(),
                        n_tok,
                        false,
                    )?;
                } else {
                    self.kernels.launch_swiglu(
                        &self.ctx,
                        self.hb.device_ptr(),
                        self.hb2.device_ptr(),
                        n_tok * self.cfg.n_ff,
                    )?;
                    self.kernels.launch_linear(
                        &self.ctx,
                        wd,
                        self.hb.device_ptr(),
                        self.xq_scratch.device_ptr(),
                        false,
                        self.xb2.device_ptr(),
                        n_tok,
                        false,
                    )?;
                }
                if let Some(ref bd) = layer.b_down {
                    self.kernels.launch_add_bias(
                        &self.ctx,
                        self.xb2.device_ptr(),
                        bd.device_ptr(),
                        d,
                        n_tok,
                    )?;
                }
            }

            if let Some(ref pfn) = layer.post_ffn_norm {
                self.kernels.launch_rms_norm(
                    &self.ctx,
                    self.xb2.device_ptr(),
                    pfn.device_ptr(),
                    self.xb.device_ptr(),
                    d,
                    n_tok,
                    self.cfg.rms_eps,
                )?;
                self.kernels.launch_add_scaled(
                    &self.ctx,
                    self.x.device_ptr(),
                    self.xb.device_ptr(),
                    self.cfg.residual_scale,
                    n_tok * d,
                )?;
            } else {
                self.kernels.launch_add_scaled(
                    &self.ctx,
                    self.x.device_ptr(),
                    self.xb2.device_ptr(),
                    self.cfg.residual_scale,
                    n_tok * d,
                )?;
            }
        }

        // 3. Final RMSNorm + LM Head on the final token if requested
        if compute_last_logits {
            let last_x = self.x.device_ptr() + ((n_tok - 1) * d * 4) as u64;
            self.kernels.launch_rms_norm(
                &self.ctx,
                last_x,
                self.output_norm.device_ptr(),
                self.xb.device_ptr(),
                d,
                1,
                self.cfg.rms_eps,
            )?;
            self.kernels.launch_linear(
                &self.ctx,
                &self.output,
                self.xb.device_ptr(),
                self.xq_scratch.device_ptr(),
                false,
                self.logits_dev.device_ptr(),
                1,
                false,
            )?;
            if let Some(ref ob) = self.output_bias {
                self.kernels.launch_add_bias(
                    &self.ctx,
                    self.logits_dev.device_ptr(),
                    ob.device_ptr(),
                    self.cfg.vocab_size,
                    1,
                )?;
            }
            self.kernels.launch_scale_inplace(
                &self.ctx,
                self.logits_dev.device_ptr(),
                self.cfg.inv_logit_scale,
                self.cfg.vocab_size,
            )?;
            if compute_argmax {
                self.kernels.launch_argmax(
                    &self.ctx,
                    self.logits_dev.device_ptr(),
                    self.argmax_dev.device_ptr(),
                    self.cfg.vocab_size,
                )?;
            }
        }
        if let Some(ref ms) = self.moe_scratch
            && let Some(ref hyb) = ms.hybrid_cpu_miss
        {
            self.kernels.launch_moe_hybrid_mark_step_done(
                &self.ctx,
                hyb.mailbox.device_ptr(),
                hyb.d_step_seq.device_ptr(),
            )?;
        }
        Ok(())
    }

    fn encode_moe_ffn(
        &self,
        moe: &CudaMoeLayer,
        ffn_in_ptr: CUdeviceptr,
        ffn_out_ptr: CUdeviceptr,
        n_tok: usize,
    ) -> Result<(), CudaError> {
        let scratch = self.moe_scratch.as_ref().ok_or_else(|| {
            CudaError::InvalidDimensions("MoE layer present without CudaMoeScratch".to_string())
        })?;
        moe.encode(
            &self.ctx,
            &self.kernels,
            scratch,
            self.xq_scratch.device_ptr(),
            self.hb.device_ptr(),
            self.hb2.device_ptr(),
            ffn_in_ptr,
            ffn_out_ptr,
            self.cfg.n_embd,
            n_tok,
        )
    }

    fn can_use_decode_graph(&self) -> bool {
        true
    }

    fn run_decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
        compute_argmax: bool,
    ) -> Result<(), CudaError> {
        self.pinned_ids.write_u32_at(0, &[token_id]);
        self.token_ids_buf
            .copy_from_pinned_async(0, &self.pinned_ids, 0, 4)?;
        if self.can_use_decode_graph() {
            self.pinned_pos.write_u32_at(0, &[pos as u32]);
            self.pos_buf
                .copy_from_pinned_async(0, &self.pinned_pos, 0, 4)?;
            let slot = if !compute_logits {
                0
            } else if !compute_argmax {
                1
            } else {
                2
            };
            if self.decode_graphs[slot].is_none() {
                let pos_ptr = self.pos_buf.device_ptr();
                let ctx = self.ctx.clone();
                let g = CudaGraphExec::capture(&ctx, || {
                    self.encode_chunk(1, 0, pos_ptr, false, compute_logits, compute_argmax)
                })?;
                self.decode_graphs[slot] = Some(g);
            }
            let hybrid_step = if let Some(ref ms) = self.moe_scratch
                && let Some(ref hyb) = ms.hybrid_cpu_miss
            {
                Some(hyb.arm_graph_step()?)
            } else {
                None
            };
            self.decode_graphs[slot]
                .as_ref()
                .expect("captured decode graph")
                .launch()?;
            if let (Some(expected_step), Some(ms)) = (hybrid_step, &self.moe_scratch)
                && let Some(ref hyb) = ms.hybrid_cpu_miss
            {
                hyb.drain_until_step_done(expected_step, &self.ctx)?;
            }
            Ok(())
        } else {
            self.encode_chunk(1, pos, 0, false, compute_logits, compute_argmax)
        }
    }

    /// Evaluates `[x_tok, drafts...]` (`w = 1 + drafts.len() <= MAX_SPEC_WINDOW + 1`) in one pass
    /// and returns `(committed_count, accepted_drafts)` with committed greedy picks in `out_committed`.
    pub fn verify_window_greedy(
        &mut self,
        x_tok: u32,
        drafts: &[u32],
        pos: usize,
        out_committed: &mut Vec<u32>,
    ) -> Result<(usize, usize), CudaError> {
        if drafts.is_empty() {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((1, 0));
        }
        let d_len = drafts.len().min(MAX_SPEC_WINDOW);
        let w = 1 + d_len;
        if pos + w > self.max_ctx {
            let next = self.forward_token_greedy(x_tok, pos)?;
            out_committed.clear();
            out_committed.push(next);
            return Ok((1, 0));
        }
        let mut win = [0u32; MAX_SPEC_WINDOW + 1];
        win[0] = x_tok;
        win[1..w].copy_from_slice(&drafts[..d_len]);
        self.pinned_ids.write_u32_at(0, &win[..w]);
        self.token_ids_buf
            .copy_from_pinned_async(0, &self.pinned_ids, 0, w * 4)?;
        self.encode_chunk(w, pos, 0, false, false, false)?;

        let d = self.cfg.n_embd;
        self.kernels.launch_rms_norm(
            &self.ctx,
            self.x.device_ptr(),
            self.output_norm.device_ptr(),
            self.xb.device_ptr(),
            d,
            w,
            self.cfg.rms_eps,
        )?;
        self.kernels.launch_linear(
            &self.ctx,
            &self.output,
            self.xb.device_ptr(),
            self.xq_scratch.device_ptr(),
            false,
            self.logits_dev.device_ptr(),
            w,
            false,
        )?;
        if let Some(ref ob) = self.output_bias {
            self.kernels.launch_add_bias(
                &self.ctx,
                self.logits_dev.device_ptr(),
                ob.device_ptr(),
                self.cfg.vocab_size,
                w,
            )?;
        }
        self.kernels.launch_scale_inplace(
            &self.ctx,
            self.logits_dev.device_ptr(),
            self.cfg.inv_logit_scale,
            w * self.cfg.vocab_size,
        )?;
        self.kernels.launch_argmax_rows(
            &self.ctx,
            self.logits_dev.device_ptr(),
            self.argmax_dev.device_ptr(),
            self.cfg.vocab_size,
            w,
        )?;
        let mut picks = [0u32; MAX_SPEC_WINDOW + 1];
        // SAFETY: `[u32]` is POD; `w <= MAX_SPEC_WINDOW + 1`.
        let pick_bytes =
            unsafe { core::slice::from_raw_parts_mut(picks.as_mut_ptr().cast::<u8>(), w * 4) };
        self.argmax_dev.copy_to_bytes(pick_bytes)?;

        let mut accepted = 0usize;
        while accepted < d_len && picks[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let committed = accepted + 1;
        out_committed.clear();
        out_committed.extend_from_slice(&picks[..committed]);
        Ok((committed, accepted))
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if pos >= self.max_ctx {
            return Err(CudaError::InvalidDimensions(format!(
                "pos {pos} >= max_ctx {}",
                self.max_ctx
            )));
        }
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(CudaError::InvalidDimensions(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        self.run_decode_step(token_id, pos, compute_logits, false)?;
        if compute_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    /// Runs a full single-token decode step AND greedy argmax on the GPU, reading back ONLY
    /// 4 bytes (`u32` token ID) over PCIe instead of `vocab_size * 4` bytes!
    pub fn forward_token_greedy(&mut self, token_id: u32, pos: usize) -> Result<u32, CudaError> {
        if pos >= self.max_ctx || (token_id as usize) >= self.cfg.vocab_size {
            return Err(CudaError::InvalidDimensions(format!(
                "invalid token_id={token_id} or pos={pos}"
            )));
        }
        self.run_decode_step(token_id, pos, true, true)?;
        self.argmax_dev.read_u32()
    }

    pub fn forward_batch(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if token_ids.is_empty() {
            return Ok(&self.logits_host);
        }
        let end_pos = start_pos + token_ids.len() - 1;
        if end_pos >= self.max_ctx {
            return Err(CudaError::InvalidDimensions(format!(
                "end_pos {end_pos} >= max_ctx {}",
                self.max_ctx
            )));
        }
        for &tid in token_ids {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(CudaError::InvalidDimensions(format!(
                    "token_id {tid} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
        }

        let mut off = 0usize;
        while off < token_ids.len() {
            let b = (token_ids.len() - off).min(MAX_CUDA_BATCH);
            let is_last = off + b == token_ids.len();
            self.pinned_ids.write_u32_at(0, &token_ids[off..off + b]);
            self.token_ids_buf
                .copy_from_pinned_async(0, &self.pinned_ids, 0, b * 4)?;
            self.encode_chunk(
                b,
                start_pos + off,
                0,
                false,
                is_last && compute_last_logits,
                false,
            )?;
            off += b;
        }
        if compute_last_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    pub fn forward_embed(
        &mut self,
        embed: &[f32],
        pos: usize,
        compute_logits: bool,
    ) -> Result<&[f32], CudaError> {
        if pos >= self.max_ctx {
            return Err(CudaError::InvalidDimensions(format!(
                "pos {pos} >= max_ctx {}",
                self.max_ctx
            )));
        }
        if embed.len() != self.cfg.n_embd {
            return Err(CudaError::InvalidDimensions(format!(
                "forward_embed length {} != n_embd {}",
                embed.len(),
                self.cfg.n_embd
            )));
        }
        self.x.copy_from_f32(embed)?;
        self.encode_chunk(1, pos, 0, true, compute_logits, false)?;
        if compute_logits {
            self.logits_dev.copy_to_f32(&mut self.logits_host)?;
        } else {
            self.ctx.synchronize()?;
        }
        Ok(&self.logits_host)
    }

    pub fn profile(
        &mut self,
        n_runs: usize,
        ctx_pos: usize,
    ) -> Result<CudaProfileReport, CudaError> {
        let runs = n_runs.max(1);
        let pos = ctx_pos.min(self.max_ctx.saturating_sub(1));
        let _ = self.forward_token_greedy(1, pos)?;

        let ev0 = CudaEvent::new(&self.ctx)?;
        let ev1 = CudaEvent::new(&self.ctx)?;
        self.token_ids_buf.copy_from_u32(&[1])?;
        self.pos_buf.copy_from_u32(&[pos as u32])?;
        ev0.record()?;
        if let Some(ref g) = self.decode_graphs[2] {
            for _ in 0..runs {
                g.launch()?;
            }
        } else {
            for _ in 0..runs {
                self.encode_chunk(1, pos, 0, false, true, true)?;
            }
        }
        ev1.record()?;
        ev1.synchronize()?;
        let total_ms = ev1.elapsed_ms(&ev0)? as f64 / runs as f64;
        let tps = 1000.0 / total_ms.max(1e-9);
        let eff_bw = (self.model_weight_bytes as f64 / 1e9) / (total_ms / 1e3).max(1e-12);
        let peak_bw = self.ctx.info().peak_mem_bw_gbps.max(1.0);

        Ok(CudaProfileReport {
            device_name: self.ctx.info().name.clone(),
            arch: self.cfg.arch.clone(),
            total_ms_per_tok: total_ms,
            tok_per_sec: tps,
            model_weight_bytes: self.model_weight_bytes,
            effective_bw_gbps: eff_bw,
            peak_bw_gbps: peak_bw,
            bw_utilization_pct: 100.0 * eff_bw / peak_bw,
            stages: vec![CudaStageStat {
                name: "full_decode_step_gpu",
                ms_per_tok: total_ms,
                pct: 100.0,
            }],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{ExpertProfile, parse_expert_profile_bytes, plan_moe_layer_placement};

    #[test]
    fn global_moe_vram_planner_packs_hot_experts_across_all_layers() {
        // Simulate 48-layer x 512-expert `Qwen3.8-Flash-Next` (`~77.3 GiB` experts + `~7.2 GiB` non-expert/state/reserve)
        // on a `32 GiB` GPU (`free_vram = 32 GiB`, `needed_bytes = 84.5 GiB`).
        let n_layers = 48usize;
        let n_exp = 512usize;
        let exp_layer_bytes = 512 * 3_300_000usize; // ~1.61 GiB/layer -> ~77.3 GiB total
        let moe_sizes = vec![exp_layer_bytes; n_layers];
        let non_moe_bytes = 7_500 * 1024 * 1024usize;
        let needed_bytes = non_moe_bytes + moe_sizes.iter().sum::<usize>();
        let free_vram = 32 * 1024 * 1024 * 1024usize;

        // Build skewed profile where Layer 47 has 10x higher activation counts than Layer 0:
        let mut prof = vec![0u64; n_layers * n_exp];
        for il in 0..n_layers {
            for e in 0..n_exp {
                let weight = (il as u64 + 1) * (n_exp.saturating_sub(e) as u64);
                prof[il * n_exp + e] = weight;
            }
        }
        let counts_prof = ExpertProfile::Counts(prof);

        let placement = plan_moe_layer_placement(
            free_vram,
            needed_bytes,
            &moe_sizes,
            n_exp,
            Some(&counts_prof),
        )
        .expect("should fit on 32 GiB GPU with compact host+VRAM split");
        assert_eq!(placement.len(), n_layers);

        let mut total_vram_slots = 0usize;
        for (il, &(host_mapped, slots_opt)) in placement.iter().enumerate() {
            let s = if host_mapped {
                slots_opt.unwrap_or(0)
            } else {
                n_exp
            };
            assert!(
                s >= 8,
                "layer {il} got {s} < 8 floor slots in global planner"
            );
            total_vram_slots += s;
        }
        // ~24.0 GiB / 3.15 MiB -> ~7,500+ hot experts in VRAM (vs old 16 whole layers + 32*33)!
        assert!(
            (7_000..=8_500).contains(&total_vram_slots),
            "unexpected total VRAM slots: {total_vram_slots}"
        );
        // Layer 47 (hotter in profile) receives strictly more VRAM slots than Layer 0!
        let s0 = placement[0].1.unwrap_or(n_exp);
        let s47 = placement[47].1.unwrap_or(n_exp);
        assert!(
            s47 > s0,
            "expected hotter layer 47 ({s47}) > layer 0 ({s0})"
        );

        // Verify OutOfDeviceMemory (`None`) when even non-MoE bytes exceed `free_vram`:
        assert!(
            plan_moe_layer_placement(
                4 * 1024 * 1024 * 1024,
                needed_bytes,
                &moe_sizes,
                n_exp,
                None
            )
            .is_none()
        );
    }

    #[test]
    fn strp_v1_profile_parser_preserves_exact_global_rank_order() {
        let nl = 4usize;
        let ne = 8usize;
        let ranked_in: [(u16, u16); 6] = [(3, 7), (3, 2), (1, 5), (3, 1), (0, 4), (2, 6)];
        let mut blob = Vec::new();
        blob.extend_from_slice(b"STRP");
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&(nl as u32).to_le_bytes());
        blob.extend_from_slice(&(ne as u32).to_le_bytes());
        blob.extend_from_slice(&(ranked_in.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(ranked_in.len() as u32).to_le_bytes());
        for &(l, e) in &ranked_in {
            blob.extend_from_slice(&l.to_le_bytes());
            blob.extend_from_slice(&e.to_le_bytes());
        }
        // Append trailing `table[nl][ne]` i32 lookup section just like `make_profile.py`
        blob.resize(blob.len() + nl * ne * 4, 0xFF);

        let parsed = parse_expert_profile_bytes(&blob, nl, ne).expect("STRP v1 must parse");
        match &parsed {
            ExpertProfile::RankedPairs { ranked, scores } => {
                assert_eq!(ranked.as_slice(), &ranked_in);
                assert!(scores[3 * ne + 7] > scores[3 * ne + 2]);
                assert!(scores[3 * ne + 2] > scores[ne + 5]);
                assert!(scores[ne + 5] > scores[3 * ne + 1]);
                assert_eq!(scores[0], 0);
            }
            ExpertProfile::Counts(_) => panic!("expected RankedPairs"),
        }

        // Also verify real `Strata/data/expert-profile.bin` (`48 x 512 = 24,576` pairs) if present:
        let real_p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../Strata/data/expert-profile.bin");
        if let Ok(raw) = std::fs::read(&real_p) {
            let prof = parse_expert_profile_bytes(&raw, 48, 512)
                .expect("shipped Strata expert-profile.bin must parse as STRP v1");
            if let ExpertProfile::RankedPairs { ranked, scores } = prof {
                assert_eq!(ranked.len(), 24_576);
                let (l0, e0) = ranked[0];
                let (l_last, e_last) = ranked[24_575];
                assert!(
                    scores[l0 as usize * 512 + e0 as usize]
                        > scores[l_last as usize * 512 + e_last as usize]
                );
            } else {
                panic!("expected STRP v1 RankedPairs");
            }
        }
    }
}
