//! Flat-batch epoch-guarded spin-then-park thread pool for layer barriers.
//!
//! Design inspired by Strata `src/kernels/cpu/pool.cpp` (MIT License,
//! Copyright (c) 2026 Niko1221 and the Strata contributors):
//! - Each transformer/GDN layer is a natural barrier, so a flat batch dispatch
//!   avoids lock-free ring overhead.
//! - Monotonic `epoch` prevents late-waking workers from claiming work from a
//!   subsequent batch.
//! - Fast path is 100% lock-free when workers are spinning (`parked_workers == 0`),
//!   eliminating per-op mutex/condvar syscalls during active token generation.
//! - Calling thread participates directly (`n_threads == 1` has zero sync cost).

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type Trampoline = unsafe fn(*const (), usize, usize);

struct Shared {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    spin_hold: AtomicBool,
    total: AtomicUsize,
    chunk: AtomicUsize,
    next_idx: AtomicUsize,
    done_workers: AtomicUsize,
    parked_workers: AtomicUsize,
    work_fn: AtomicPtr<()>,
    work_ctx: AtomicPtr<()>,
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
}

/// Reusable thread pool sized to physical performance cores.
pub struct ThreadPool {
    n_threads: usize,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    /// Creates a pool with `n_threads` total execution threads (including the caller).
    /// Passing `0` automatically selects `crate::affinity::recommended_threads()` (all physical
    /// performance cores, excluding SMT sibling threads and heterogeneous LITTLE cores).
    /// On heterogeneous Linux/Android SoCs (e.g. Pixel 8, RK3588), automatically pins
    /// caller and worker threads to performance cores unless already pinned via `taskset`.
    pub fn new(n_threads: usize) -> Self {
        Self::build(n_threads, false)
    }

    /// Creates a pool with `n_threads` threads where the caller (slot `0`) and each worker
    /// (slot `1..n_threads`) are pinned 1-to-1 to distinct physical performance cores via
    /// [`crate::affinity::pin_current_thread_to_perf_slot`], eliminating x86 SMT sibling
    /// collisions and cross-core thread migration (`AGENTS.md` §9, `ADR-050`).
    pub fn new_pinned_per_core(n_threads: usize) -> Self {
        Self::build(n_threads, true)
    }

    fn build(n_threads: usize, pin_per_core: bool) -> Self {
        let n_threads = if n_threads == 0 {
            crate::affinity::recommended_threads()
        } else {
            n_threads
        }
        .max(1);
        if pin_per_core {
            crate::affinity::pin_current_thread_to_perf_slot(0, n_threads);
        } else {
            crate::affinity::apply_pool_thread_affinity(n_threads);
        }
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            spin_hold: AtomicBool::new(false),
            total: AtomicUsize::new(0),
            chunk: AtomicUsize::new(1),
            next_idx: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            work_fn: AtomicPtr::new(core::ptr::null_mut()),
            work_ctx: AtomicPtr::new(core::ptr::null_mut()),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n_threads - 1);
        for slot_idx in 1..n_threads {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                if pin_per_core {
                    crate::affinity::pin_current_thread_to_perf_slot(slot_idx, n_threads);
                } else {
                    crate::affinity::apply_pool_thread_affinity(n_threads);
                }
                worker_loop(s);
            }));
        }

        Self {
            n_threads,
            shared,
            workers,
        }
    }

    /// Arms or disarms token-scoped spin-hold on background workers (`ADR-050`).
    /// While `hold == true`, workers never enter `Condvar::wait` between consecutive epochs
    /// (preventing kernel futex wakeups across multi-millisecond GPU VRAM-hit stretches).
    /// Callers MUST reset `set_spin_hold(false)` when the token step completes so idle CPU drops to 0%.
    pub fn set_spin_hold(&self, hold: bool) {
        self.shared.spin_hold.store(hold, Ordering::SeqCst);
        if hold && self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Executes `f(start, end)` in parallel across `[0, total)` with chunk size `chunk`.
    /// Blocks until all chunks and all workers have completed the current epoch.
    pub fn parallel_for<F>(&self, total: usize, chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let chunk = chunk.max(1);
        if self.n_threads == 1 || total <= chunk {
            f(0, total);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            // SAFETY: `ctx` points to the caller's stack-allocated `F` which remains
            // alive and immutable for the entire duration of `parallel_for` (we join
            // via `done_workers == n_workers` before returning).
            let func = unsafe { &*(ctx as *const F) };
            func(start, end);
        }

        let fn_ptr: Trampoline = trampoline::<F>;
        let ctx_ptr = (&f as *const F) as *mut ();

        let s = &self.shared;
        s.work_fn.store(fn_ptr as *mut (), Ordering::Relaxed);
        s.work_ctx.store(ctx_ptr, Ordering::Relaxed);
        s.total.store(total, Ordering::Relaxed);
        s.chunk.store(chunk, Ordering::Relaxed);
        s.next_idx.store(0, Ordering::Relaxed);
        s.done_workers.store(0, Ordering::Relaxed);

        let next_epoch = s.epoch.load(Ordering::Relaxed) + 1;
        // Publish work lock-free with SeqCst so it pairs cleanly with `parked_workers`.
        s.epoch.store(next_epoch, Ordering::SeqCst);

        // Only take the mutex + condvar syscall if at least one worker actually parked.
        if s.parked_workers.load(Ordering::SeqCst) > 0 {
            let mut guard = s.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            *guard = next_epoch;
            s.wake_cv.notify_all();
        }

        // Caller thread also claims chunks.
        loop {
            let start = s.next_idx.fetch_add(chunk, Ordering::AcqRel);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            f(start, end);
        }

        // Wait until all background workers have exited this epoch.
        let n_workers = self.workers.len();
        while s.done_workers.load(Ordering::Acquire) < n_workers {
            core::hint::spin_loop();
        }
    }

    /// Executes `f(idx, &mut items[idx])` in parallel across disjoint mutable elements of `items`
    /// with chunk size `1`, allowing `#![forbid(unsafe_code)]` callers (such as parallel MoE
    /// `O_DIRECT` slot readers + per-expert GEMV workers) to process independent work items
    /// concurrently with zero heap allocations.
    pub fn parallel_for_each_mut<T, F>(&self, items: &mut [T], f: F)
    where
        T: Send,
        F: Fn(usize, &mut T) + Sync,
    {
        let total = items.len();
        if total == 0 {
            return;
        }
        if self.n_threads == 1 || total == 1 {
            for (idx, item) in items.iter_mut().enumerate() {
                f(idx, item);
            }
            return;
        }
        let base_ptr = items.as_mut_ptr() as usize;
        self.parallel_for(total, 1, |start, end| {
            for idx in start..end {
                // SAFETY: `parallel_for` partitions `0..total` into pairwise disjoint ranges
                // via atomic `fetch_add`, so each `idx` is claimed by exactly one thread for
                // the duration of this epoch, and `items` outlives `parallel_for`.
                let elem = unsafe { &mut *(base_ptr as *mut T).add(idx) };
                f(idx, elem);
            }
        });
    }

    /// Splits `slice` into contiguous mutable sub-slices of `chunk_elems` elements (last sub-slice
    /// may be shorter) and executes `f(chunk_idx, sub_slice)` in parallel across this pool.
    /// Zero heap allocations; enables `#![forbid(unsafe_code)]` callers (`tm-lora`, `tm-train`)
    /// to parallelize per-token / per-row LoRA forward & backward with **0-ULP** determinism.
    pub fn parallel_chunks_mut<T, F>(&self, slice: &mut [T], chunk_elems: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let len = slice.len();
        let step = chunk_elems.max(1);
        if len == 0 {
            return;
        }
        let n_chunks = len.div_ceil(step);
        if self.n_threads == 1 || n_chunks == 1 {
            for (ci, sub) in slice.chunks_mut(step).enumerate() {
                f(ci, sub);
            }
            return;
        }
        let base_ptr = slice.as_mut_ptr() as usize;
        let grain = n_chunks.div_ceil(self.n_threads * 4).max(1);
        self.parallel_for(n_chunks, grain, |c_start, c_end| {
            for ci in c_start..c_end {
                let off = ci * step;
                let sub_len = (len - off).min(step);
                // SAFETY: `[ci * step .. ci * step + sub_len)` ranges are pairwise disjoint across
                // `ci in 0..n_chunks`, each `ci` is claimed by exactly one worker via atomic
                // `fetch_add` in `parallel_for`, and `slice` outlives `parallel_for`.
                let sub = unsafe {
                    core::slice::from_raw_parts_mut((base_ptr as *mut T).add(off), sub_len)
                };
                f(ci, sub);
            }
        });
    }

    /// Executes two independent closures `fa` and `fb` concurrently on this pool (`n_threads >= 2`),
    /// allowing safe callers (`#![forbid(unsafe_code)]`) to overlap NVMe `O_DIRECT` I/O with
    /// multi-threaded CPU SIMD compute over disjoint mutable borrows with zero heap allocations.
    pub fn join_pair<FA, FB>(&self, fa: FA, fb: FB)
    where
        FA: FnOnce() + Send,
        FB: FnOnce() + Send,
    {
        if self.n_threads <= 1 {
            fa();
            fb();
            return;
        }
        let slot_a = core::cell::UnsafeCell::new(Some(fa));
        let slot_b = core::cell::UnsafeCell::new(Some(fb));
        let ptr_a = slot_a.get() as usize;
        let ptr_b = slot_b.get() as usize;
        self.parallel_for(2, 1, |start, end| {
            for idx in start..end {
                if idx == 0 {
                    // SAFETY: `idx == 0` is claimed by at most one thread via atomic `fetch_add`
                    // in `parallel_for`, and `slot_a` lives on the stack until `parallel_for` joins.
                    if let Some(f) = unsafe { (*{ ptr_a as *mut Option<FA> }).take() } {
                        f();
                    }
                } else {
                    // SAFETY: `idx == 1` is claimed by at most one thread via atomic `fetch_add`
                    // in `parallel_for`, and `slot_b` lives on the stack until `parallel_for` joins.
                    if let Some(f) = unsafe { (*{ ptr_b as *mut Option<FB> }).take() } {
                        f();
                    }
                }
            }
        });
    }
}

fn worker_loop(s: Arc<Shared>) {
    let mut seen_epoch = 0u64;

    loop {
        // Spin across consecutive layer ops (~0.5ms) or stay spinning while `spin_hold` is armed,
        // so active decode stays 100% lock-free with zero futex wakeups.
        let mut cur_epoch = s.epoch.load(Ordering::Acquire);
        if cur_epoch == seen_epoch {
            let mut spins = 0u32;
            while cur_epoch == seen_epoch {
                if s.shutdown.load(Ordering::Acquire) {
                    return;
                }
                cur_epoch = s.epoch.load(Ordering::Acquire);
                if cur_epoch != seen_epoch {
                    break;
                }
                if !s.spin_hold.load(Ordering::Acquire) {
                    spins += 1;
                    if spins >= 80_000 {
                        break;
                    }
                } else {
                    spins = 0;
                }
                core::hint::spin_loop();
            }
        }

        if cur_epoch == seen_epoch {
            // Announce parking with SeqCst before re-checking `epoch` and `spin_hold`
            // to prevent lost wakeups.
            s.parked_workers.fetch_add(1, Ordering::SeqCst);
            cur_epoch = s.epoch.load(Ordering::SeqCst);
            if cur_epoch == seen_epoch
                && !s.spin_hold.load(Ordering::SeqCst)
                && !s.shutdown.load(Ordering::Acquire)
            {
                let mut guard = s.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                while s.epoch.load(Ordering::Acquire) == seen_epoch
                    && !s.spin_hold.load(Ordering::Acquire)
                    && !s.shutdown.load(Ordering::Acquire)
                {
                    guard = s.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            }
            s.parked_workers.fetch_sub(1, Ordering::SeqCst);
            if s.shutdown.load(Ordering::Acquire) {
                return;
            }
            cur_epoch = s.epoch.load(Ordering::Acquire);
            if cur_epoch == seen_epoch {
                // Woken by `set_spin_hold(true)` before next epoch was published:
                // return to hot spin loop without running stale work.
                continue;
            }
        }

        if s.shutdown.load(Ordering::Acquire) {
            return;
        }

        seen_epoch = cur_epoch;

        let total = s.total.load(Ordering::Relaxed);
        let chunk = s.chunk.load(Ordering::Relaxed);
        let fn_raw = s.work_fn.load(Ordering::Relaxed);
        let ctx = s.work_ctx.load(Ordering::Relaxed) as *const ();

        // SAFETY: `fn_raw` was stored by `parallel_for` as a valid `Trampoline`
        // before the SeqCst store to `epoch` that we just observed with Acquire.
        let func: Trampoline = unsafe { core::mem::transmute(fn_raw) };

        loop {
            let start = s.next_idx.fetch_add(chunk, Ordering::AcqRel);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            // SAFETY: `ctx` is valid until we increment `done_workers` below.
            unsafe {
                func(ctx, start, end);
            }
        }

        s.done_workers.fetch_add(1, Ordering::AcqRel);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_per_core_and_spin_hold_roundtrip() {
        let pool = ThreadPool::new_pinned_per_core(2);
        let mut buf = vec![0usize; 64];
        // Exercise waking from parked state via `set_spin_hold(true)` before publishing work.
        std::thread::sleep(std::time::Duration::from_millis(5));
        pool.set_spin_hold(true);
        pool.parallel_for_each_mut(&mut buf, |i, slot| {
            *slot = i * 3 + 1;
        });
        pool.set_spin_hold(false);
        for (i, &v) in buf.iter().enumerate() {
            assert_eq!(v, i * 3 + 1);
        }
    }

    #[test]
    fn thread_pool_zero_uses_recommended_threads() {
        let expected = crate::affinity::recommended_threads().max(1);
        let auto_pool = ThreadPool::new(0);
        assert_eq!(auto_pool.num_threads(), expected);

        let single_pool = ThreadPool::new(1);
        assert_eq!(single_pool.num_threads(), 1);
    }
}
