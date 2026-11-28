#!/usr/bin/env bash
# Jetson only. Two measured problems with cudarc 0.19 (candle's CUDA layer) on the Orin Nano:
#  1. CUDA's pooled async allocator is capped near 2.5 GB whatever the pool settings, while plain cuMemAlloc reaches the
#     board's free memory (6.4 GB) -> pooled allocation is made opt-in (CUDARC_ASYNC_ALLOC=1).
#  2. Plain cuMemAlloc/cuMemFree on every op makes kernels 2-5x slower -> freed blocks are kept by exact size and reused
#     (inference repeats the same shapes); the cache is flushed and the allocation retried if the board runs out.
#  3. In that mode cudarc also synchronizes the stream on every free. candle uses one stream per device, so a cached
#     block reused on it is only written after earlier work on it finishes -> that per-free sync is removed.
#  4. CUDA Graphs: blocks allocated while a graph is captured keep their own pool (cudarc::driver::result::
#     set_block_pool), so ordinary tensors can never land in a graph's scratch memory between replays.
#  5. Bounded LRU cache (#553): ordinary (pool 0) cached free bytes are capped at CUDARC_CACHE_MAX_MB (default 256 MiB)
#     and evicted oldest-first *before* cuMemAlloc_v2 hits Tegra OOM (fixes 80k NvMap error 12 / 3.9 GB swap / 2s p99).
# Copies cudarc into $HOME, patches it, and points this build at it. Run from brain/rt on the Jetson, then build with
# --features brain-rt/cuda. The Mac build is unaffected.
set -euo pipefail
SRC=$(ls -d "$HOME"/.cargo/registry/src/*/cudarc-0.19.9 | head -1)
DST="$HOME/cudarc-0.19.9-sync-alloc"
rm -rf "$DST" && cp -r "$SRC" "$DST" && chmod -R u+w "$DST"
sed -i 's/memory_pools_supported > 0$/memory_pools_supported > 0 \&\& std::env::var_os("CUDARC_ASYNC_ALLOC").is_some()/' \
  "$DST/src/driver/safe/core.rs"
python3 - "$DST/src/driver/result.rs" <<'PY'
import sys
p = sys.argv[1]; t = open(p).read()
old_m = """pub unsafe fn malloc_sync(num_bytes: usize) -> Result<sys::CUdeviceptr, DriverError> {
    let mut dev_ptr = MaybeUninit::uninit();
    sys::cuMemAlloc_v2(dev_ptr.as_mut_ptr(), num_bytes).result()?;
    Ok(dev_ptr.assume_init())
}"""
new_m = """pub unsafe fn malloc_sync(num_bytes: usize) -> Result<sys::CUdeviceptr, DriverError> {
    // brain-rt Jetson patch (#553): bounded-LRU size-keyed block cache (see brain/rt/jetson-sync-alloc.sh).
    let pool = BLOCK_POOL.load(std::sync::atomic::Ordering::Relaxed);
    if num_bytes > 0 {
        let mut c = block_cache().lock().unwrap();
        let hit = c.free.get_mut(&(pool, num_bytes)).and_then(|v| v.pop()).map(|(p, _)| p);
        if let Some(p) = hit {
            if c.free.get(&(pool, num_bytes)).is_some_and(|v| v.is_empty()) {
                c.free.remove(&(pool, num_bytes));
            }
            if pool == 0 {
                c.free_ordinary_bytes = c.free_ordinary_bytes.saturating_sub(num_bytes);
            }
            c.live.insert(p, (pool, num_bytes));
            return Ok(p);
        }
    }
    let mut dev_ptr = MaybeUninit::uninit();
    if let Err(e) = sys::cuMemAlloc_v2(dev_ptr.as_mut_ptr(), num_bytes).result() {
        flush_block_cache();
        sys::cuMemAlloc_v2(dev_ptr.as_mut_ptr(), num_bytes).result().map_err(|_| e)?;
    }
    let p = dev_ptr.assume_init();
    if num_bytes > 0 {
        block_cache().lock().unwrap().live.insert(p, (pool, num_bytes));
    }
    Ok(p)
}

static BLOCK_POOL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// brain-rt Jetson patch: blocks allocated from now on belong to `pool` and are only ever reused by allocations made
/// while that pool is active (0 = ordinary). A CUDA graph captured under its own pool keeps its scratch memory.
pub fn set_block_pool(pool: u32) {
    BLOCK_POOL.store(pool, std::sync::atomic::Ordering::Relaxed);
}

struct BlockCache {
    live: std::collections::HashMap<sys::CUdeviceptr, (u32, usize)>,
    free: std::collections::HashMap<(u32, usize), Vec<(sys::CUdeviceptr, u64)>>,
    free_ordinary_bytes: usize,
    max_ordinary_bytes: usize,
    seq: u64,
}

impl BlockCache {
    fn from_env() -> Self {
        let mb = std::env::var("CUDARC_CACHE_MAX_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(256);
        Self {
            live: std::collections::HashMap::new(),
            free: std::collections::HashMap::new(),
            free_ordinary_bytes: 0,
            max_ordinary_bytes: mb.saturating_mul(1024 * 1024),
            seq: 0,
        }
    }
}

fn block_cache() -> &'static std::sync::Mutex<BlockCache> {
    static C: std::sync::OnceLock<std::sync::Mutex<BlockCache>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(BlockCache::from_env()))
}

unsafe fn flush_block_cache() {
    // Only ordinary blocks: a graph's pool must keep its scratch memory.
    let blocks: Vec<_> = {
        let mut c = block_cache().lock().unwrap();
        let keys: Vec<_> = c.free.keys().filter(|(pool, _)| *pool == 0).cloned().collect();
        c.free_ordinary_bytes = 0;
        keys.into_iter().flat_map(|k| c.free.remove(&k).unwrap_or_default().into_iter().map(|(p, _)| p)).collect()
    };
    for p in blocks {
        let _ = sys::cuMemFree_v2(p);
    }
}"""
old_f = """pub unsafe fn free_sync(dptr: sys::CUdeviceptr) -> Result<(), DriverError> {
    sys::cuMemFree_v2(dptr).result()
}"""
new_f = """pub unsafe fn free_sync(dptr: sys::CUdeviceptr) -> Result<(), DriverError> {
    let to_free: Vec<sys::CUdeviceptr> = {
        let mut c = block_cache().lock().unwrap();
        let Some((pool, num_bytes)) = c.live.remove(&dptr) else {
            drop(c);
            return sys::cuMemFree_v2(dptr).result();
        };
        if pool != 0 {
            c.seq += 1;
            let seq = c.seq;
            c.free.entry((pool, num_bytes)).or_default().push((dptr, seq));
            return Ok(());
        }
        if num_bytes > c.max_ordinary_bytes {
            vec![dptr]
        } else {
            c.seq += 1;
            let seq = c.seq;
            c.free.entry((0, num_bytes)).or_default().push((dptr, seq));
            c.free_ordinary_bytes += num_bytes;
            let mut evict = Vec::new();
            while c.free_ordinary_bytes > c.max_ordinary_bytes {
                let oldest = c.free.iter().filter(|(&(p, _), v)| p == 0 && !v.is_empty()).min_by_key(|(_, v)| v[0].1).map(|(&k, _)| k);
                let Some(key) = oldest else { break };
                let ep = {
                    let v = c.free.get_mut(&key).unwrap();
                    let (p, _) = v.remove(0);
                    if v.is_empty() {
                        c.free.remove(&key);
                    }
                    p
                };
                c.free_ordinary_bytes = c.free_ordinary_bytes.saturating_sub(key.1);
                evict.push(ep);
            }
            evict
        }
    };
    for p in to_free {
        let _ = sys::cuMemFree_v2(p);
    }
    Ok(())
}"""
assert old_m in t and old_f in t, "cudarc result.rs changed; update the patch"
open(p, "w").write(t.replace(old_m, new_m).replace(old_f, new_f))
print("patched malloc_sync/free_sync with a size-keyed block cache")
PY
python3 - "$DST/src/driver/safe/core.rs" <<'PY'
import sys
p = sys.argv[1]; t = open(p).read()
old = """            ctx.record_err(self.stream.synchronize());
            ctx.record_err(unsafe { result::free_sync(self.cu_device_ptr) });"""
new = """            // brain-rt Jetson patch: blocks go back to a same-stream cache, so no stream sync is needed here.
            ctx.record_err(unsafe { result::free_sync(self.cu_device_ptr) });"""
assert t.count(old) == 1, "cudarc core.rs changed; update the patch"
open(p, "w").write(t.replace(old, new))
print("removed the per-free stream sync")
PY
n=$(grep -c 'CUDARC_ASYNC_ALLOC' "$DST/src/driver/safe/core.rs")
echo "patched $n allocation switches in $DST"
mkdir -p .cargo
printf '[patch.crates-io]\ncudarc = { path = "%s" }\n' "$DST" > .cargo/config.toml
