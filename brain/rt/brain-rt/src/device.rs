//! Device selection. Note: on the Jetson Orin Nano, CUDA's pooled (async) allocator is capped near 2.5 GB whatever the
//! pool settings (default pool 2,560 MB, custom pool with maxSize 6 GB 1,920 MB; `examples/alloc_probe.rs`), so the
//! Jetson build uses plain cuMemAlloc via `jetson-sync-alloc.sh`.

use candle_core::{Device, Result};

pub fn cuda(ordinal: usize) -> Result<Device> {
    Device::new_cuda(ordinal)
}
