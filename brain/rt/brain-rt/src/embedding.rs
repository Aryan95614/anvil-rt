//! Token embedding rows read straight from the mmapped checkpoint: the 257,152 x 2048 table (1 GB in bf16) is never
//! loaded, only the pages holding the prompt's rows are touched.

use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use memmap2::Mmap;

pub struct EmbeddingRows {
    mmap: Mmap,
    start: usize,
    rows: usize,
    width: usize,
    dtype: DType,
}

impl EmbeddingRows {
    pub fn open(file: &Path, name: &str) -> Result<Self> {
        let f = std::fs::File::open(file)?;
        // SAFETY: the checkpoint is a read-only file nobody writes while the runtime runs.
        let mmap = unsafe { Mmap::map(&f)? };
        let (n, st) = safetensors::SafeTensors::read_metadata(&mmap).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let info = st.tensors().get(name).cloned().ok_or_else(|| candle_core::Error::Msg(format!("{name} not in {}", file.display())))?;
        let dtype = match info.dtype {
            safetensors::Dtype::F32 => DType::F32,
            safetensors::Dtype::BF16 => DType::BF16,
            safetensors::Dtype::F16 => DType::F16,
            d => candle_core::bail!("{name}: unsupported embedding dtype {d:?}"),
        };
        let [rows, width] = info.shape[..] else { candle_core::bail!("{name}: expected 2D, got {:?}", info.shape) };
        Ok(Self { start: 8 + n + info.data_offsets.0, rows, width, dtype, mmap })
    }

    /// ids (L,) u32 -> (L, width) in the stored dtype, on the CPU.
    pub fn gather(&self, ids: &Tensor) -> Result<Tensor> {
        let row_bytes = self.width * self.dtype.size_in_bytes();
        let ids = ids.flatten_all()?.to_dtype(DType::U32)?.to_vec1::<u32>()?;
        let mut buf = Vec::with_capacity(ids.len() * row_bytes);
        for &id in &ids {
            let id = id as usize;
            if id >= self.rows {
                candle_core::bail!("token id {id} out of range (vocabulary {})", self.rows);
            }
            let at = self.start + id * row_bytes;
            buf.extend_from_slice(&self.mmap[at..at + row_bytes]);
        }
        Tensor::from_raw_buffer(&buf, self.dtype, &[ids.len(), self.width], &Device::Cpu)
    }
}
