#!/usr/bin/env bash
# Jetson only. Two measured problems with cudarc 0.19 (candle's CUDA layer) on the Orin Nano:
#  1. CUDA's pooled async allocator is capped near 2.5 GB whatever the pool settings, while plain cuMemAlloc reaches the
#     board's free memory (6.4 GB) -> pooled allocation is made opt-in (CUDARC_ASYNC_ALLOC=1).
#  2. Plain cuMemAlloc/cuMemFree on every op makes kernels 2-5x slower -> freed blocks are kept by exact size and reused
#     (inference repeats the same shapes); the cache is flushed and the allocation retried if the board runs out.
#  3. In that mode cudarc also synchronizes the stream on every free. candle uses one stream per device, so a cached
#     block reused on it is only written after earlier work on it finishes -> that per-free sync is removed.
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
    // brain-rt Jetson patch: reuse freed blocks of the same size (see brain/rt/jetson-sync-alloc.sh).
    if num_bytes > 0 {
        let mut c = block_cache().lock().unwrap();
        if let Some(p) = c.free.get_mut(&num_bytes).and_then(|v| v.pop()) {
            c.live.insert(p, num_bytes);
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
        block_cache().lock().unwrap().live.insert(p, num_bytes);
    }
    Ok(p)
}

#[derive(Default)]
struct BlockCache {
    live: std::collections::HashMap<sys::CUdeviceptr, usize>,
    free: std::collections::HashMap<usize, Vec<sys::CUdeviceptr>>,
}

fn block_cache() -> &'static std::sync::Mutex<BlockCache> {
    static C: std::sync::OnceLock<std::sync::Mutex<BlockCache>> = std::sync::OnceLock::new();
    C.get_or_init(Default::default)
}

unsafe fn flush_block_cache() {
    let blocks: Vec<_> = block_cache().lock().unwrap().free.drain().flat_map(|(_, v)| v).collect();
    for p in blocks {
        let _ = sys::cuMemFree_v2(p);
    }
}"""
old_f = """pub unsafe fn free_sync(dptr: sys::CUdeviceptr) -> Result<(), DriverError> {
    sys::cuMemFree_v2(dptr).result()
}"""
new_f = """pub unsafe fn free_sync(dptr: sys::CUdeviceptr) -> Result<(), DriverError> {
    let mut c = block_cache().lock().unwrap();
    if let Some(n) = c.live.remove(&dptr) {
        c.free.entry(n).or_default().push(dptr);
        return Ok(());
    }
    drop(c);
    sys::cuMemFree_v2(dptr).result()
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
