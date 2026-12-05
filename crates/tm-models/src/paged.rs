//! Paged KV Cache pool with Copy-on-Write (CoW) prefix block sharing and LRU eviction (`F-14`, `F-16`).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`), pre-allocated once at startup with zero heap
//! allocations on steady-state token generation. Supports both `KvType::F16` and `KvType::Q8_0`.

use std::collections::HashMap;

use tm_core::{BlockQ8_0, KvType, QK8_0};
use tm_cpu::{
    KernelTable, ThreadPool, gqa_attention_paged_f16_kv_parallel,
    gqa_attention_paged_q8_0_kv_parallel,
};

/// Default number of tokens stored per physical KV page.
pub const DEFAULT_KV_PAGE_SIZE: usize = 16;

/// Rolling FNV-1a chain hash over `(parent_hash, page_tokens)`.
#[inline]
fn hash_page_chain(parent_hash: u64, tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ parent_hash.rotate_left(13);
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Prefix metadata attached to a full cached physical KV page (`page_size` tokens).
#[derive(Clone, Debug)]
struct PagePrefixMeta {
    chain_hash: u64,
    parent_hash: u64,
    tokens: Vec<u32>,
    last_used_tick: u64,
}

/// Per-sequence logical-to-physical page mapping (pre-reserved capacity; zero decode heap alloc).
#[derive(Clone, Debug)]
pub struct SeqPageTable {
    pub pages: Vec<u32>,
    pub seq_len: usize,
    pub max_pages_per_seq: usize,
}

impl SeqPageTable {
    pub fn with_max_pages(max_pages_per_seq: usize) -> Self {
        Self {
            pages: Vec::with_capacity(max_pages_per_seq),
            seq_len: 0,
            max_pages_per_seq,
        }
    }

    #[inline]
    pub fn clear_local(&mut self) {
        self.pages.clear();
        self.seq_len = 0;
    }
}

/// Statistics returned by `LlamaModel::forward_paged_prefill`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedPrefillReport {
    pub total_tokens: usize,
    pub cached_tokens: usize,
    pub evaluated_tokens: usize,
}

/// Snapshot of pool occupancy for `/health` telemetry and testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvStats {
    pub page_size: usize,
    pub total_pages: usize,
    pub free_pages: usize,
    pub active_pages: usize,
    pub cached_idle_pages: usize,
}

/// Pre-allocated physical KV block pool shared across 2–8 concurrent request slots.
pub struct PagedKvPool {
    page_size: usize,
    max_pages: usize,
    n_layers: usize,
    kv_dim: usize,
    kv_type: KvType,
    k_f16: Vec<Vec<u16>>,
    v_f16: Vec<Vec<u16>>,
    k_q8: Vec<Vec<BlockQ8_0>>,
    v_q8: Vec<Vec<BlockQ8_0>>,
    free_pages: Vec<u32>,
    ref_counts: Vec<u32>,
    page_meta: Vec<Option<PagePrefixMeta>>,
    /// `chain_hash -> candidate physical page IDs` (exact `tokens` + `parent_hash` checked on match).
    prefix_index: HashMap<u64, Vec<u32>>,
    tick: u64,
}

impl PagedKvPool {
    /// Allocates a physical KV pool of `max_pages` blocks (`max_pages * page_size` total token slots).
    pub fn new(
        n_layers: usize,
        kv_dim: usize,
        page_size: usize,
        max_pages: usize,
        kv_type: KvType,
    ) -> Self {
        assert!(page_size > 0, "page_size must be > 0");
        assert!(max_pages > 0, "max_pages must be > 0");
        let total_rows = max_pages * page_size;
        let (k_f16, v_f16, k_q8, v_q8) = match kv_type {
            KvType::F16 => (
                (0..n_layers)
                    .map(|_| vec![0u16; total_rows * kv_dim])
                    .collect(),
                (0..n_layers)
                    .map(|_| vec![0u16; total_rows * kv_dim])
                    .collect(),
                Vec::new(),
                Vec::new(),
            ),
            KvType::Q8_0 => {
                assert_eq!(kv_dim % QK8_0, 0, "Q8_0 KV pool requires kv_dim % 32 == 0");
                let kv_blks = kv_dim / QK8_0;
                (
                    Vec::new(),
                    Vec::new(),
                    (0..n_layers)
                        .map(|_| vec![BlockQ8_0 { d: 0, qs: [0; 32] }; total_rows * kv_blks])
                        .collect(),
                    (0..n_layers)
                        .map(|_| vec![BlockQ8_0 { d: 0, qs: [0; 32] }; total_rows * kv_blks])
                        .collect(),
                )
            }
        };
        // Pop from the back so page 0 is allocated first.
        let free_pages: Vec<u32> = (0..max_pages as u32).rev().collect();
        Self {
            page_size,
            max_pages,
            n_layers,
            kv_dim,
            kv_type,
            k_f16,
            v_f16,
            k_q8,
            v_q8,
            free_pages,
            ref_counts: vec![0u32; max_pages],
            page_meta: vec![None; max_pages],
            prefix_index: HashMap::with_capacity(max_pages),
            tick: 0,
        }
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    #[inline]
    pub fn max_pages(&self) -> usize {
        self.max_pages
    }

    #[inline]
    pub fn kv_type(&self) -> KvType {
        self.kv_type
    }

    #[inline]
    pub fn ref_count(&self, page_id: u32) -> u32 {
        self.ref_counts.get(page_id as usize).copied().unwrap_or(0)
    }

    /// Computes live pool occupancy counters.
    pub fn stats(&self) -> PagedKvStats {
        let mut active_pages = 0usize;
        let mut cached_idle_pages = 0usize;
        for pid in 0..self.max_pages {
            if self.ref_counts[pid] > 0 {
                active_pages += 1;
            } else if self.page_meta[pid].is_some() {
                cached_idle_pages += 1;
            }
        }
        PagedKvStats {
            page_size: self.page_size,
            total_pages: self.max_pages,
            free_pages: self.free_pages.len(),
            active_pages,
            cached_idle_pages,
        }
    }

    /// Number of pages that can be allocated right now (truly free + evictable idle cached pages).
    pub fn available_pages(&self) -> usize {
        let idle = (0..self.max_pages)
            .filter(|&pid| self.ref_counts[pid] == 0 && self.page_meta[pid].is_some())
            .count();
        self.free_pages.len() + idle
    }

    fn detach_prefix_meta(&mut self, pid: u32) {
        if let Some(meta) = self.page_meta[pid as usize].take()
            && let Some(bucket) = self.prefix_index.get_mut(&meta.chain_hash)
        {
            bucket.retain(|&p| p != pid);
            if bucket.is_empty() {
                self.prefix_index.remove(&meta.chain_hash);
            }
        }
    }

    /// Allocates one exclusive physical page (`ref_count = 1`), evicting the LRU idle cached
    /// page if `free_pages` is empty. Returns `None` if all pages are actively pinned.
    pub fn alloc_page(&mut self) -> Option<u32> {
        if let Some(pid) = self.free_pages.pop() {
            debug_assert_eq!(self.ref_counts[pid as usize], 0);
            debug_assert!(self.page_meta[pid as usize].is_none());
            self.ref_counts[pid as usize] = 1;
            return Some(pid);
        }
        // Evict LRU cached page with `ref_count == 0`.
        let mut victim: Option<(usize, u64)> = None;
        for pid in 0..self.max_pages {
            if self.ref_counts[pid] == 0
                && let Some(ref meta) = self.page_meta[pid]
                && victim.is_none_or(|(_, best_tick)| meta.last_used_tick < best_tick)
            {
                victim = Some((pid, meta.last_used_tick));
            }
        }
        let (vpid, _) = victim?;
        let pid = vpid as u32;
        self.detach_prefix_meta(pid);
        self.ref_counts[vpid] = 1;
        Some(pid)
    }

    /// Decrements a page's reference count; unindexed pages return immediately to `free_pages`,
    /// while indexed full prefix pages remain cached for reuse until evicted by LRU.
    pub fn release_page(&mut self, pid: u32) {
        let idx = pid as usize;
        debug_assert!(self.ref_counts[idx] > 0);
        self.ref_counts[idx] -= 1;
        if self.ref_counts[idx] == 0 {
            if let Some(ref mut meta) = self.page_meta[idx] {
                self.tick += 1;
                meta.last_used_tick = self.tick;
            } else {
                self.free_pages.push(pid);
            }
        }
    }

    /// Releases all physical pages referenced by `seq` and clears its logical page table.
    pub fn release_seq(&mut self, seq: &mut SeqPageTable) {
        for &pid in &seq.pages {
            self.release_page(pid);
        }
        seq.clear_local();
    }

    /// Purges all unpinned cached prefix pages (`ARCHITECTURE.md` §6: called on non-finite logits!).
    /// Actively running healthy sequences keep their pinned pages intact while cached prefixes are wiped.
    pub fn clear_unpinned_cache(&mut self) {
        for pid in 0..self.max_pages {
            if self.ref_counts[pid] == 0 && self.page_meta[pid].is_some() {
                self.detach_prefix_meta(pid as u32);
                self.free_pages.push(pid as u32);
            }
        }
        // Also detach prefix metadata from currently pinned pages so no future request reuses them.
        for pid in 0..self.max_pages {
            if self.page_meta[pid].is_some() {
                self.detach_prefix_meta(pid as u32);
            }
        }
    }

    /// Matches the longest chain of full `page_size` prefix blocks (`<= max_matched_tokens`,
    /// leaving at least 1 token to evaluate so logits are produced), pins them via `ref_counts += 1`,
    /// and populates `seq`. Returns the number of cached prompt tokens (`multiple of page_size`).
    pub fn match_prefix_pages(&mut self, prompt_tokens: &[u32], seq: &mut SeqPageTable) -> usize {
        self.release_seq(seq);
        let max_cached = prompt_tokens.len().saturating_sub(1);
        let n_full = max_cached / self.page_size;
        if n_full == 0 {
            return 0;
        }
        let mut parent_hash = 0u64;
        let mut matched_pages = 0usize;
        for blk in 0..n_full {
            let slice = &prompt_tokens[blk * self.page_size..(blk + 1) * self.page_size];
            let h = hash_page_chain(parent_hash, slice);
            let found = self.prefix_index.get(&h).and_then(|cands| {
                cands.iter().copied().find(|&pid| {
                    self.page_meta[pid as usize]
                        .as_ref()
                        .is_some_and(|m| m.parent_hash == parent_hash && m.tokens == slice)
                })
            });
            let Some(pid) = found else {
                break;
            };
            self.ref_counts[pid as usize] += 1;
            self.tick += 1;
            if let Some(ref mut meta) = self.page_meta[pid as usize] {
                meta.last_used_tick = self.tick;
            }
            seq.pages.push(pid);
            parent_hash = h;
            matched_pages += 1;
        }
        let matched_tokens = matched_pages * self.page_size;
        seq.seq_len = matched_tokens;
        matched_tokens
    }

    /// Registers all full `page_size` blocks in `seq` (covering `full_tokens`) into the prefix index
    /// so future and concurrent requests can share them zero-copy (CoW).
    pub fn register_completed_pages(&mut self, full_tokens: &[u32], seq: &SeqPageTable) {
        let n_full = (full_tokens.len() / self.page_size).min(seq.pages.len());
        let mut parent_hash = 0u64;
        for blk in 0..n_full {
            let pid = seq.pages[blk];
            let slice = &full_tokens[blk * self.page_size..(blk + 1) * self.page_size];
            let h = hash_page_chain(parent_hash, slice);
            if self.page_meta[pid as usize].is_none() {
                let already_indexed = self.prefix_index.get(&h).is_some_and(|cands| {
                    cands.iter().any(|&other| {
                        self.page_meta[other as usize]
                            .as_ref()
                            .is_some_and(|m| m.parent_hash == parent_hash && m.tokens == slice)
                    })
                });
                if !already_indexed {
                    self.tick += 1;
                    self.page_meta[pid as usize] = Some(PagePrefixMeta {
                        chain_hash: h,
                        parent_hash,
                        tokens: slice.to_vec(),
                        last_used_tick: self.tick,
                    });
                    self.prefix_index.entry(h).or_default().push(pid);
                }
            }
            parent_hash = h;
        }
    }

    /// Copies the first `valid_rows` (`<= page_size`) of `src_pid` into `dst_pid` across all layers.
    fn copy_page_prefix(&mut self, src_pid: u32, dst_pid: u32, valid_rows: usize) {
        if valid_rows == 0 {
            return;
        }
        let src_row0 = (src_pid as usize) * self.page_size;
        let dst_row0 = (dst_pid as usize) * self.page_size;
        match self.kv_type {
            KvType::F16 => {
                let elems = valid_rows * self.kv_dim;
                let s0 = src_row0 * self.kv_dim;
                let d0 = dst_row0 * self.kv_dim;
                for l in 0..self.n_layers {
                    self.k_f16[l].copy_within(s0..s0 + elems, d0);
                    self.v_f16[l].copy_within(s0..s0 + elems, d0);
                }
            }
            KvType::Q8_0 => {
                let blks = valid_rows * (self.kv_dim / QK8_0);
                let s0 = src_row0 * (self.kv_dim / QK8_0);
                let d0 = dst_row0 * (self.kv_dim / QK8_0);
                for l in 0..self.n_layers {
                    self.k_q8[l].copy_within(s0..s0 + blks, d0);
                    self.v_q8[l].copy_within(s0..s0 + blks, d0);
                }
            }
        }
    }

    /// Ensures `seq` has an exclusively writable (`ref_count == 1`, unindexed) page covering `pos`.
    /// Performs Copy-on-Write if the target page is currently shared (`ref_count > 1`) or indexed.
    /// Returns `false` without mutating `seq` if no physical pages are available.
    pub fn ensure_writable_for_pos(&mut self, seq: &mut SeqPageTable, pos: usize) -> bool {
        let blk = pos / self.page_size;
        let in_page = pos % self.page_size;
        if blk < seq.pages.len() {
            let pid = seq.pages[blk];
            let needs_cow =
                self.ref_counts[pid as usize] > 1 || self.page_meta[pid as usize].is_some();
            if needs_cow {
                let Some(new_pid) = self.alloc_page() else {
                    return false;
                };
                self.copy_page_prefix(pid, new_pid, in_page);
                self.release_page(pid);
                seq.pages[blk] = new_pid;
            }
            return true;
        }
        // Need to append `(blk + 1) - seq.pages.len()` new pages; check availability up front!
        let needed = (blk + 1) - seq.pages.len();
        if self.available_pages() < needed {
            return false;
        }
        for _ in 0..needed {
            let Some(pid) = self.alloc_page() else {
                return false;
            };
            seq.pages.push(pid);
        }
        true
    }

    /// Writes `k_vec` and `v_vec` (`[kv_dim]` floats) into `layer` at logical position `pos`.
    /// Caller must have ensured a writable page for `pos` via `ensure_writable_for_pos`.
    #[inline]
    pub fn write_kv_at(
        &mut self,
        kt: &KernelTable,
        layer: usize,
        seq: &SeqPageTable,
        pos: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) {
        let pid = seq.pages[pos / self.page_size] as usize;
        let phys_row = pid * self.page_size + (pos % self.page_size);
        match self.kv_type {
            KvType::F16 => {
                let off = phys_row * self.kv_dim;
                (kt.f32_to_f16_slice)(k_vec, &mut self.k_f16[layer][off..off + self.kv_dim]);
                (kt.f32_to_f16_slice)(v_vec, &mut self.v_f16[layer][off..off + self.kv_dim]);
            }
            KvType::Q8_0 => {
                let kv_blks = self.kv_dim / QK8_0;
                let off = phys_row * kv_blks;
                (kt.quantize_q8_0)(k_vec, &mut self.k_q8[layer][off..off + kv_blks]);
                (kt.quantize_q8_0)(v_vec, &mut self.v_q8[layer][off..off + kv_blks]);
            }
        }
    }

    /// Runs 0-ULP bit-exact paged GQA attention for one sequence at `pos` on `layer`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_layer_single(
        &self,
        pool: &ThreadPool,
        kt: &KernelTable,
        layer: usize,
        seq: &SeqPageTable,
        out: &mut [f32],
        q: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        pos: usize,
        attn_scale: f32,
        window: Option<usize>,
        attn_softcap: Option<f32>,
        max_ctx: usize,
        scores: &mut [f32],
    ) {
        match self.kv_type {
            KvType::F16 => {
                gqa_attention_paged_f16_kv_parallel(
                    pool,
                    kt,
                    out,
                    q,
                    &self.k_f16[layer],
                    &self.v_f16[layer],
                    &seq.pages,
                    self.page_size,
                    n_head,
                    n_head_kv,
                    head_dim,
                    pos,
                    attn_scale,
                    window,
                    attn_softcap,
                    max_ctx,
                    scores,
                );
            }
            KvType::Q8_0 => {
                gqa_attention_paged_q8_0_kv_parallel(
                    pool,
                    kt,
                    out,
                    q,
                    &self.k_q8[layer],
                    &self.v_q8[layer],
                    &seq.pages,
                    self.page_size,
                    n_head,
                    n_head_kv,
                    head_dim,
                    pos,
                    attn_scale,
                    window,
                    attn_softcap,
                    max_ctx,
                    scores,
                );
            }
        }
    }
}
