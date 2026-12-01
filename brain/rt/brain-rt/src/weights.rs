//! The pi0.5 checkpoint on disk: its header (names, shapes, dtypes) and an mmapped VarBuilder.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::VarBuilder;
use serde::Deserialize;

pub const CHECKPOINT_FILE: &str = "model.safetensors";

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TensorInfo {
    pub shape: Vec<usize>,
    pub dtype: String,
    /// Byte range inside the data section (checkpoint headers only; absent in the inventory JSON).
    #[serde(default)]
    pub data_offsets: Option<[usize; 2]>,
}

#[derive(Debug, Deserialize)]
pub struct Inventory {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub total_params: u64,
}

impl Inventory {
    pub fn load(path: &Path) -> anyhow_like::Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}

pub struct Weights {
    pub file: PathBuf,
    pub header: BTreeMap<String, TensorInfo>,
    /// Byte offset where tensor data starts (8 + header length).
    pub data_start: usize,
    /// Total file size on disk in bytes (bounds-checked before tensor buffer allocation).
    pub file_len: u64,
}

impl Weights {
    /// Reads only the safetensors header; tensors stay on disk until `var_builder`.
    pub fn open(dir: &Path) -> anyhow_like::Result<Self> {
        let file = dir.join(CHECKPOINT_FILE);
        let mut f = std::fs::File::open(&file)?;
        let file_len = f.metadata()?.len();
        let mut len = [0u8; 8];
        f.read_exact(&mut len)?;
        let header_len = u64::from_le_bytes(len);
        // safetensors caps headers at 100 MB; anything larger or exceeding file length is not a safetensors file.
        if header_len > 100_000_000 || 8u64.checked_add(header_len).is_none_or(|end| end > file_len) {
            return Err(format!("{} is not a safetensors file (header length {header_len})", file.display()).into());
        }
        let mut buf = vec![0u8; header_len as usize];
        f.read_exact(&mut buf)?;
        let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&buf)
            .map_err(|e| format!("{} is not a safetensors file ({e})", file.display()))?;
        let header = raw
            .into_iter()
            .filter(|(k, _)| k != "__metadata__")
            .map(|(k, v)| Ok((k, serde_json::from_value(v)?)))
            .collect::<Result<_, serde_json::Error>>()?;
        Ok(Self { file, header, data_start: 8 + header_len as usize, file_len })
    }

    /// Every inventory entry that is missing or differs (shape, dtype) in this checkpoint.
    pub fn check(&self, inv: &Inventory) -> Vec<String> {
        inv.tensors
            .iter()
            .filter_map(|(name, want)| match self.header.get(name) {
                None => Some(format!("{name}: missing")),
                Some(got) if got.shape != want.shape => {
                    Some(format!("{name}: shape {:?} != inventory {:?}", got.shape, want.shape))
                }
                Some(got) if got.dtype != want.dtype => {
                    Some(format!("{name}: dtype {} != inventory {}", got.dtype, want.dtype))
                }
                Some(_) => None,
            })
            .collect()
    }

    pub fn total_params(&self) -> u64 {
        self.header.values().map(|t| t.shape.iter().product::<usize>() as u64).sum()
    }

    /// A VarBuilder that reads each tensor once with plain reads and then asks the kernel to drop those file pages.
    /// Not mmap: on the Jetson the CUDA allocator does not evict page cache, so a mapped 4 GB checkpoint starves it.
    pub fn var_builder(&self, dtype: DType, device: &Device) -> candle_core::Result<VarBuilder<'static>> {
        let file = std::fs::File::open(&self.file)?;
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(self.file_len);
        let backend = ReadBackend {
            file,
            header: self.header.clone(),
            data_start: self.data_start,
            file_len,
        };
        Ok(VarBuilder::from_backend(Box::new(backend), dtype, device.clone()))
    }
}

struct ReadBackend {
    file: std::fs::File,
    header: BTreeMap<String, TensorInfo>,
    data_start: usize,
    file_len: u64,
}

impl ReadBackend {
    fn read(&self, name: &str) -> candle_core::Result<Tensor> {
        let info = self.header.get(name).ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.to_string() })?;
        let [from, to] = info.data_offsets.ok_or_else(|| candle_core::Error::Msg(format!("{name}: no data offsets")))?;
        if from > to {
            candle_core::bail!("{name}: invalid data_offsets [{from}, {to}] (from > to)");
        }
        let start = (self.data_start as u64)
            .checked_add(from as u64)
            .ok_or_else(|| candle_core::Error::Msg(format!("{name}: data_offsets [{from}, {to}] overflow")))?;
        let end = (self.data_start as u64)
            .checked_add(to as u64)
            .ok_or_else(|| candle_core::Error::Msg(format!("{name}: data_offsets [{from}, {to}] overflow")))?;
        if end > self.file_len {
            candle_core::bail!(
                "{name}: data_offsets [{from}, {to}] exceed file length ({end} > {})",
                self.file_len
            );
        }
        let dtype = match info.dtype.as_str() {
            "F32" => DType::F32,
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "U8" => DType::U8,
            d => candle_core::bail!("{name}: unsupported dtype {d}"),
        };
        let byte_len = to - from;
        let mut buf = vec![0u8; byte_len];
        read_exact_at_portable(&self.file, &mut buf, start)?;
        drop_pages(&self.file, start as usize, byte_len);
        Tensor::from_raw_buffer(&buf, dtype, &info.shape, &Device::Cpu)
    }
}

#[cfg(unix)]
fn read_exact_at_portable(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at_portable(file: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "failed to fill whole buffer")),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at_portable(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut clone = file.try_clone()?;
    clone.seek(SeekFrom::Start(offset))?;
    clone.read_exact(buf)
}

#[cfg(target_os = "linux")]
fn drop_pages(file: &std::fs::File, offset: usize, len: usize) {
    use std::os::fd::AsRawFd;
    // SAFETY: plain advisory syscall on an open fd.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, libc::POSIX_FADV_DONTNEED) };
}

#[cfg(not(target_os = "linux"))]
fn drop_pages(_: &std::fs::File, _: usize, _: usize) {}

impl candle_nn::var_builder::SimpleBackend for ReadBackend {
    fn get(&self, s: Shape, name: &str, _: candle_nn::Init, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        let t = self.read(name)?;
        if t.shape() != &s {
            candle_core::bail!("shape mismatch for {name}, expected: {:?}, got: {:?}", s.dims(), t.dims());
        }
        t.to_dtype(dtype)?.to_device(dev)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        self.read(name)?.to_dtype(dtype)?.to_device(dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.header.contains_key(name)
    }
}

/// Resolve home directory with platform-native precedence (`%USERPROFILE%` before `$HOME` on Windows,
/// `$HOME` before `%USERPROFILE%` on Unix/macOS so MSYS/Git-Bash `$HOME` never shadows native Windows caches).
pub fn resolve_home_dir(
    is_windows: bool,
    home: Option<&std::ffi::OsStr>,
    userprofile: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    let non_empty = |v: Option<&std::ffi::OsStr>| v.filter(|s| !s.is_empty()).map(PathBuf::from);
    if is_windows {
        non_empty(userprofile).or_else(|| non_empty(home))
    } else {
        non_empty(home).or_else(|| non_empty(userprofile))
    }
}

/// Cross-platform user home directory (`%USERPROFILE%` first on Windows, `$HOME` first on Unix/macOS).
pub fn user_home_dir() -> Option<PathBuf> {
    resolve_home_dir(
        cfg!(windows),
        std::env::var_os("HOME").as_deref(),
        std::env::var_os("USERPROFILE").as_deref(),
    )
}

/// `$BRAIN_PI05_DIR`, else the Hugging Face cache snapshot of lerobot/pi05_base, if it holds the checkpoint.
pub fn default_checkpoint_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("BRAIN_PI05_DIR") {
        return Some(PathBuf::from(dir));
    }
    let snaps = user_home_dir()?
        .join(".cache/huggingface/hub/models--lerobot--pi05_base/snapshots");
    std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| p.join(CHECKPOINT_FILE).exists())
}

/// Boxed error for loading code paths that mix io and json errors.
pub mod anyhow_like {
    pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
}
