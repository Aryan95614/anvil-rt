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
#  5. Bounded LRU cache (#553): ordinary (pool 0) cached free bytes are capped at CUDARC_CACHE_MAX_MB (default 256 MiB;
#     0 = immediate free / no pool-0 cache; -1 or "unbounded" = legacy unbounded cache for A/B benchmarking) and evicted
#     oldest-first *before* cuMemAlloc_v2 hits Tegra OOM (fixes 80k NvMap error 12 / 3.9 GB swap / 2s p99).
# Copies cudarc into $HOME, patches it, and points this build at it. Run from brain/rt on the Jetson, then build with
# --features brain-rt/cuda. The Mac build is unaffected.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
cargo fetch --locked --manifest-path Cargo.toml
SRC=$(cargo metadata --format-version 1 --locked --manifest-path Cargo.toml \
  | python3 -c 'import sys,json,os; m=json.load(sys.stdin); print(next((os.path.dirname(p["manifest_path"]) for p in m["packages"] if p["name"]=="cudarc" and p["version"]=="0.19.10"), ""))')
[ -d "$SRC" ] || { echo "jetson-sync-alloc.sh: cudarc 0.19.10 not found; run '\''cargo fetch --locked'\'' in brain/rt (CARGO_HOME=${CARGO_HOME:-$HOME/.cargo})" >&2; exit 1; }
DST="${CUDARC_PATCH_DST:-$HOME/cudarc-0.19.10-sync-alloc}"
rm -rf "$DST" && cp -r "$SRC" "$DST" && chmod -R u+w "$DST"
sed -i 's/memory_pools_supported > 0$/memory_pools_supported > 0 \&\& std::env::var_os("CUDARC_ASYNC_ALLOC").is_some()/' \
  "$DST/src/driver/safe/core.rs"
python3 - "$DST/src/driver/result.rs" <<'PY'
import sys
p = sys.argv[1]
with open(p) as fh:
    t = fh.read()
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
        let max_ordinary_bytes = match std::env::var("CUDARC_CACHE_MAX_MB") {
            Ok(raw) => {
                let s = raw.trim().to_ascii_lowercase();
                match s.as_str() {
                    "" => 256usize * 1024 * 1024,
                    "-1" | "unbounded" | "unlimited" | "inf" => usize::MAX,
                    _ => match s.parse::<usize>() {
                        Ok(mb) => mb.saturating_mul(1024 * 1024),
                        Err(_) => {
                            eprintln!(
                                "cudarc WARNING: invalid CUDARC_CACHE_MAX_MB={raw:?}; expected integer MiB, \
                                 0 (no cache), or -1/unbounded — falling back to 256 MiB"
                            );
                            256usize * 1024 * 1024
                        }
                    },
                }
            }
            Err(_) => 256usize * 1024 * 1024,
        };
        Self {
            live: std::collections::HashMap::new(),
            free: std::collections::HashMap::new(),
            free_ordinary_bytes: 0,
            max_ordinary_bytes,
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
        if let Err(err) = sys::cuMemFree_v2(p).result() {
            eprintln!("cudarc WARNING: cuMemFree_v2 failed during flush_block_cache: {err:?}");
        }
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
            c.free_ordinary_bytes = c.free_ordinary_bytes.saturating_add(num_bytes);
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
        if let Err(err) = sys::cuMemFree_v2(p).result() {
            eprintln!("cudarc WARNING: cuMemFree_v2 failed during LRU eviction: {err:?}");
        }
    }
    Ok(())
}"""
if t.count(old_m) != 1:
    raise SystemExit(f"cudarc result.rs changed; expected 1 malloc_sync match, found {t.count(old_m)}")
if t.count(old_f) != 1:
    raise SystemExit(f"cudarc result.rs changed; expected 1 free_sync match, found {t.count(old_f)}")
patched = t.replace(old_m, new_m, 1).replace(old_f, new_f, 1)
with open(p, "w") as fh:
    fh.write(patched)
print("patched malloc_sync/free_sync with a bounded-LRU block cache")
PY
python3 - "$DST/src/driver/safe/core.rs" <<'PY'
import sys
p = sys.argv[1]
with open(p) as fh:
    t = fh.read()
old = """            ctx.record_err(self.stream.synchronize());
            ctx.record_err(unsafe { result::free_sync(self.cu_device_ptr) });"""
new = """            // brain-rt Jetson patch: blocks go back to a same-stream cache, so no stream sync is needed here.
            ctx.record_err(unsafe { result::free_sync(self.cu_device_ptr) });"""
if t.count(old) != 1:
    raise SystemExit(f"cudarc core.rs changed; expected 1 per-free sync match, found {t.count(old)}")
patched = t.replace(old, new, 1)
with open(p, "w") as fh:
    fh.write(patched)
print("removed the per-free stream sync")
PY
n=$(grep -c 'CUDARC_ASYNC_ALLOC' "$DST/src/driver/safe/core.rs")
echo "patched $n allocation switches in $DST"
mkdir -p .cargo
printf '[patch.crates-io]\ncudarc = { path = "%s" }\n' "$DST" > .cargo/config.toml
