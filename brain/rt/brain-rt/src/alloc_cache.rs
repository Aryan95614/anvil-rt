//! Bounded LRU byte-budgeted CUDA block cache for Jetson Orin Nano (#553, parent #544).
//!
//! Root cause of the 80,662 `NvMap error 12` warnings, 3.9 GB swap, and 2.0 s p99 stalls observed
//! in the 600-case AnvilBench-Dev run:
//! `brain/rt/jetson-sync-alloc.sh` previously kept an UNBOUNDED exact-size `free` map for `pool == 0`.
//! Whenever task prompt lengths changed across episodes, dead buffers from old prefix shapes stayed
//! cached forever until `cuMemAlloc_v2` hit Tegra kernel OOM (`NvMap error 12` + swap reclaim stall).
//!
//! This module implements and unit-tests the exact bounded-LRU policy mirrored in `jetson-sync-alloc.sh`:
//! - Ordinary (`pool == 0`) cached free bytes are capped at `max_ordinary_bytes` (`CUDARC_CACHE_MAX_MB`):
//!   - unset / empty: default `256` MiB bounded LRU (evicts stale prompt-length blocks oldest-first *before* OOM).
//!   - `0`: disable pool-0 caching (immediate `cuMemFree_v2` on release; pool != 0 CUDA-graph scratch still kept).
//!   - `-1` / `unbounded` / `unlimited` / `inf`: `usize::MAX` (legacy unbounded cache; never proactively evicts,
//!     only flushes on `cuMemAlloc_v2` error — lets A/B harnesses benchmark legacy unbounded vs bounded LRU).
//!   - `<N>`: bounded LRU byte budget of `N` MiB.
//! - Oversized blocks (`num_bytes > max_ordinary_bytes`) bypass the cache and free immediately so one
//!   huge buffer cannot wipe out the steady-state working set.
//! - CUDA-graph pools (`pool != 0`) are never evicted or flushed, preserving captured graph scratch.

use std::collections::HashMap;
use std::hash::Hash;

pub const DEFAULT_CACHE_MAX_MB: usize = 256;

/// Parse `CUDARC_CACHE_MAX_MB` into an ordinary-pool (`pool == 0`) byte budget:
/// - `""` -> default (`DEFAULT_CACHE_MAX_MB` = 256 MiB)
/// - `"0"` -> `0` (no pool-0 cache; free ordinary blocks immediately)
/// - `"-1"` | `"unbounded"` | `"unlimited"` | `"inf"` -> `usize::MAX` (legacy unbounded cache)
/// - `<N>` -> `N * 1024 * 1024` (saturating)
/// - Anything else -> emits a loud warning to stderr and falls back to `DEFAULT_CACHE_MAX_MB`.
pub fn parse_cache_max_bytes(raw: &str) -> usize {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" => DEFAULT_CACHE_MAX_MB * 1024 * 1024,
        "-1" | "unbounded" | "unlimited" | "inf" => usize::MAX,
        _ => match s.parse::<usize>() {
            Ok(mb) => mb.saturating_mul(1024 * 1024),
            Err(_) => {
                eprintln!(
                    "brain-rt WARNING: invalid CUDARC_CACHE_MAX_MB={raw:?}; expected integer MiB, \
                     0 (no cache), or -1/unbounded — falling back to {DEFAULT_CACHE_MAX_MB} MiB"
                );
                DEFAULT_CACHE_MAX_MB * 1024 * 1024
            }
        },
    }
}

#[derive(Debug)]
pub struct BoundedBlockCache<P: Copy + Eq + Hash> {
    live: HashMap<P, (u32, usize)>,
    free: HashMap<(u32, usize), Vec<(P, u64)>>,
    free_ordinary_bytes: usize,
    max_ordinary_bytes: usize,
    seq: u64,
    hits: u64,
    evictions: u64,
}

impl<P: Copy + Eq + Hash> BoundedBlockCache<P> {
    pub fn new(max_ordinary_bytes: usize) -> Self {
        Self {
            live: HashMap::new(),
            free: HashMap::new(),
            free_ordinary_bytes: 0,
            max_ordinary_bytes,
            seq: 0,
            hits: 0,
            evictions: 0,
        }
    }

    pub fn from_env() -> Self {
        let max_bytes = match std::env::var("CUDARC_CACHE_MAX_MB") {
            Ok(v) => parse_cache_max_bytes(&v),
            Err(_) => DEFAULT_CACHE_MAX_MB * 1024 * 1024,
        };
        Self::new(max_bytes)
    }

    pub fn max_ordinary_bytes(&self) -> usize {
        self.max_ordinary_bytes
    }

    pub fn is_unbounded(&self) -> bool {
        self.max_ordinary_bytes == usize::MAX
    }

    pub fn free_ordinary_bytes(&self) -> usize {
        self.free_ordinary_bytes
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Try to reuse a cached block of exact `(pool, num_bytes)` (MRU for L2/TLB locality).
    pub fn take(&mut self, pool: u32, num_bytes: usize) -> Option<P> {
        if num_bytes == 0 {
            return None;
        }
        let ptr = {
            let v = self.free.get_mut(&(pool, num_bytes))?;
            let (p, _) = v.pop()?;
            if v.is_empty() {
                self.free.remove(&(pool, num_bytes));
            }
            p
        };
        if pool == 0 {
            self.free_ordinary_bytes = self.free_ordinary_bytes.saturating_sub(num_bytes);
        }
        self.live.insert(ptr, (pool, num_bytes));
        self.hits += 1;
        Some(ptr)
    }

    /// Record a freshly allocated block from `cuMemAlloc_v2`.
    pub fn record_alloc(&mut self, ptr: P, pool: u32, num_bytes: usize) {
        if num_bytes > 0 {
            self.live.insert(ptr, (pool, num_bytes));
        }
    }

    /// Release a block. Returns any pointers that must be freed via `cuMemFree_v2` immediately
    /// (either untracked pointers, oversized pool-0 blocks, or LRU-evicted pool-0 blocks).
    pub fn release(&mut self, ptr: P) -> Vec<P> {
        let Some((pool, num_bytes)) = self.live.remove(&ptr) else {
            return vec![ptr];
        };
        if pool != 0 {
            self.seq += 1;
            self.free.entry((pool, num_bytes)).or_default().push((ptr, self.seq));
            return Vec::new();
        }
        // Single block larger than entire budget: free immediately without wiping steady-state working set.
        if num_bytes > self.max_ordinary_bytes {
            return vec![ptr];
        }
        self.seq += 1;
        self.free.entry((0, num_bytes)).or_default().push((ptr, self.seq));
        self.free_ordinary_bytes = self.free_ordinary_bytes.saturating_add(num_bytes);

        let mut to_free = Vec::new();
        while self.free_ordinary_bytes > self.max_ordinary_bytes {
            let oldest = self
                .free
                .iter()
                .filter(|(&(p, _), v)| p == 0 && !v.is_empty())
                .min_by_key(|(_, v)| v[0].1)
                .map(|(&k, _)| k);
            let Some(key) = oldest else { break };
            let evict_ptr = {
                let v = self.free.get_mut(&key).unwrap();
                let (ep, _) = v.remove(0); // FIFO within size bucket = oldest seq
                if v.is_empty() {
                    self.free.remove(&key);
                }
                ep
            };
            self.free_ordinary_bytes = self.free_ordinary_bytes.saturating_sub(key.1);
            self.evictions += 1;
            to_free.push(evict_ptr);
        }
        to_free
    }

    /// Emergency fallback on actual `cuMemAlloc_v2` error: flush only ordinary (`pool == 0`) blocks.
    pub fn flush_ordinary(&mut self) -> Vec<P> {
        let keys: Vec<_> = self.free.keys().filter(|(pool, _)| *pool == 0).copied().collect();
        let mut out = Vec::new();
        for k in keys {
            if let Some(v) = self.free.remove(&k) {
                out.extend(v.into_iter().map(|(p, _)| p));
            }
        }
        self.free_ordinary_bytes = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_state_same_shape_has_100_percent_reuse_and_zero_evictions() {
        let mut cache: BoundedBlockCache<u64> = BoundedBlockCache::new(64 * 1024 * 1024);
        let shapes = [4 * 1024 * 1024usize, 8 * 1024 * 1024, 16 * 1024 * 1024];
        let mut next_ptr = 1u64;

        // Warmup chunk allocates 3 buffers and frees them
        let mut held = Vec::new();
        for &sz in &shapes {
            let p = next_ptr;
            next_ptr += 1;
            cache.record_alloc(p, 0, sz);
            held.push(p);
        }
        for p in held {
            assert!(cache.release(p).is_empty());
        }

        // Next 50 chunks with identical shapes: 100% cache hits, 0 evictions
        for _ in 0..50 {
            let mut batch = Vec::new();
            for &sz in &shapes {
                let p = cache.take(0, sz).expect("steady-state cache hit");
                batch.push(p);
            }
            for p in batch {
                assert!(cache.release(p).is_empty());
            }
        }
        assert_eq!(cache.hits(), 150);
        assert_eq!(cache.evictions(), 0);
        assert_eq!(cache.free_ordinary_bytes(), 28 * 1024 * 1024);
    }

    #[test]
    fn multitask_prompt_churn_stays_strictly_within_byte_budget() {
        let cap = 16 * 1024 * 1024; // 16 MiB cap
        let mut cache: BoundedBlockCache<u64> = BoundedBlockCache::new(cap);
        let mut next_ptr = 100u64;
        let mut total_freed = 0usize;

        // Simulate 40 tasks with distinct prefix buffer sizes (2..6 MiB each)
        for task in 0..40usize {
            let sz = (2 + (task % 5)) * 1024 * 1024 + task * 4096;
            let p = match cache.take(0, sz) {
                Some(p) => p,
                None => {
                    let p = next_ptr;
                    next_ptr += 1;
                    cache.record_alloc(p, 0, sz);
                    p
                }
            };
            let freed = cache.release(p);
            total_freed += freed.len();
            assert!(
                cache.free_ordinary_bytes() <= cap,
                "cache exceeded cap: {} > {}",
                cache.free_ordinary_bytes(),
                cap
            );
        }
        assert!(total_freed > 0, "stale prompt shapes must be proactively evicted");
        assert!(cache.evictions() > 0);
    }

    #[test]
    fn cuda_graph_pool_is_never_evicted_or_flushed() {
        let cap = 4 * 1024 * 1024;
        let mut cache: BoundedBlockCache<u64> = BoundedBlockCache::new(cap);

        // Pool 1 (CUDA graph scratch): 10 MiB (> ordinary cap!)
        cache.record_alloc(999, 1, 10 * 1024 * 1024);
        assert!(cache.release(999).is_empty());
        assert_eq!(cache.free_ordinary_bytes(), 0);

        // Heavy pool 0 churn + emergency flush must never evict ptr 999
        for i in 1..10u64 {
            cache.record_alloc(i, 0, 2 * 1024 * 1024);
            let evicted = cache.release(i);
            assert!(!evicted.contains(&999));
        }
        let flushed = cache.flush_ordinary();
        assert!(!flushed.contains(&999));
        assert_eq!(cache.take(1, 10 * 1024 * 1024), Some(999));
    }

    #[test]
    fn oversized_block_frees_immediately_without_wiping_working_set() {
        let cap = 8 * 1024 * 1024;
        let mut cache: BoundedBlockCache<u64> = BoundedBlockCache::new(cap);

        cache.record_alloc(1, 0, 4 * 1024 * 1024);
        assert!(cache.release(1).is_empty());

        // Single 12 MiB block (> 8 MiB cap) frees immediately; 4 MiB working set stays cached
        cache.record_alloc(2, 0, 12 * 1024 * 1024);
        assert_eq!(cache.release(2), vec![2]);
        assert_eq!(cache.free_ordinary_bytes(), 4 * 1024 * 1024);
        assert_eq!(cache.take(0, 4 * 1024 * 1024), Some(1));
    }

    #[test]
    fn parse_cache_max_bytes_handles_default_zero_bounded_unbounded_and_invalid() {
        assert_eq!(parse_cache_max_bytes(""), DEFAULT_CACHE_MAX_MB * 1024 * 1024);
        assert_eq!(parse_cache_max_bytes("0"), 0);
        assert_eq!(parse_cache_max_bytes("128"), 128 * 1024 * 1024);
        assert_eq!(parse_cache_max_bytes(" 512 "), 512 * 1024 * 1024);
        assert_eq!(parse_cache_max_bytes("-1"), usize::MAX);
        assert_eq!(parse_cache_max_bytes("unbounded"), usize::MAX);
        assert_eq!(parse_cache_max_bytes(" UNBOUNDED "), usize::MAX);
        assert_eq!(parse_cache_max_bytes("unlimited"), usize::MAX);
        assert_eq!(parse_cache_max_bytes("inf"), usize::MAX);
        // Invalid value warns and falls back to default 256 MiB.
        assert_eq!(parse_cache_max_bytes("256mb"), DEFAULT_CACHE_MAX_MB * 1024 * 1024);
    }

    #[test]
    fn unbounded_legacy_mode_never_proactively_evicts_and_flushes_on_oom() {
        let mut cache: BoundedBlockCache<u64> = BoundedBlockCache::new(parse_cache_max_bytes("-1"));
        assert!(cache.is_unbounded());
        assert_eq!(cache.max_ordinary_bytes(), usize::MAX);

        // 50 distinct 64 MiB blocks = 3.2 GiB total: zero proactive evictions in legacy unbounded mode.
        let block_sz = 64 * 1024 * 1024usize;
        for i in 0..50u64 {
            let sz = block_sz + (i as usize) * 4096;
            cache.record_alloc(i + 1, 0, sz);
            assert!(cache.release(i + 1).is_empty(), "unbounded mode must not proactively evict");
        }
        assert_eq!(cache.evictions(), 0);
        assert!(cache.free_ordinary_bytes() >= 50 * block_sz);

        // Emergency OOM flush still reclaims all 50 ordinary blocks.
        let flushed = cache.flush_ordinary();
        assert_eq!(flushed.len(), 50);
        assert_eq!(cache.free_ordinary_bytes(), 0);
    }

    #[test]
    fn zero_budget_frees_ordinary_immediately_but_keeps_graph_pool() {
        let mut cache: BoundedBlockCache<u64> = BoundedBlockCache::new(parse_cache_max_bytes("0"));
        assert!(!cache.is_unbounded());
        assert_eq!(cache.max_ordinary_bytes(), 0);

        // Pool 0: immediately returned for cuMemFree_v2, never cached.
        cache.record_alloc(10, 0, 4096);
        assert_eq!(cache.release(10), vec![10]);
        assert_eq!(cache.free_ordinary_bytes(), 0);
        assert_eq!(cache.take(0, 4096), None);

        // Pool 1 (CUDA graph scratch): still preserved despite 0 ordinary budget.
        cache.record_alloc(20, 1, 8 * 1024 * 1024);
        assert!(cache.release(20).is_empty());
        assert_eq!(cache.take(1, 8 * 1024 * 1024), Some(20));
    }
}
