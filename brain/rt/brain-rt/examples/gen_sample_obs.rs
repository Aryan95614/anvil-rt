//! Deterministically generates `assets/sample_obs.safetensors` (~611 KB, zero Python dependencies).
use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};

fn main() -> candle_core::Result<()> {
    let out = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../assets/sample_obs.safetensors")));
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let dev = Device::Cpu;
    let hw = 224usize;
    let mut img0 = Vec::with_capacity(3 * hw * hw);
    let mut img1 = Vec::with_capacity(3 * hw * hw);
    for c in 0..3usize {
        for y in 0..hw {
            let fy = (y as f32 / (hw - 1) as f32) * 2.0 - 1.0;
            for x in 0..hw {
                let fx = (x as f32 / (hw - 1) as f32) * 2.0 - 1.0;
                let bias = (c as f32 - 1.0) * 0.15;
                img0.push((0.5 * fx + 0.35 * fy + bias).clamp(-1.0, 1.0));
                img1.push((0.5 * fy - 0.35 * fx - bias).clamp(-1.0, 1.0));
            }
        }
    }

    let mut ids = vec![0u32; 200];
    let mut id_mask = vec![0f32; 200];
    for i in 0..48usize {
        ids[i] = 10 + i as u32;
        id_mask[i] = 1.0;
    }

    // Deterministic Box-Muller-free bounded pseudo-Gaussian values in [-1.5, 1.5].
    let mut state_u64 = 0x9E37_79B9_7F4A_7C15u64;
    let noise: Vec<f32> = (0..50 * 32)
        .map(|_| {
            let mut acc = 0f32;
            for _ in 0..4 {
                state_u64 ^= state_u64 >> 12;
                state_u64 ^= state_u64 << 25;
                state_u64 ^= state_u64 >> 27;
                let u = ((state_u64.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
                acc += u - 0.5;
            }
            (acc * 0.75).clamp(-1.5, 1.5)
        })
        .collect();

    let mut tensors: HashMap<&str, Tensor> = HashMap::new();
    tensors.insert("image_0", Tensor::from_vec(img0, (1, 3, hw, hw), &dev)?.to_dtype(DType::BF16)?);
    tensors.insert("image_1", Tensor::from_vec(img1, (1, 3, hw, hw), &dev)?.to_dtype(DType::BF16)?);
    tensors.insert("image_mask", Tensor::from_vec(vec![1.0f32, 1.0f32], 2, &dev)?);
    tensors.insert("ids", Tensor::from_vec(ids, (1, 200), &dev)?);
    tensors.insert("id_mask", Tensor::from_vec(id_mask, (1, 200), &dev)?);
    tensors.insert("noise", Tensor::from_vec(noise, (1, 50, 32), &dev)?);
    tensors.insert("state", Tensor::zeros(8, DType::F32, &dev)?);
    tensors.insert("state_q01", Tensor::full(-1.0f32, 8, &dev)?);
    tensors.insert("state_q99", Tensor::full(1.0f32, 8, &dev)?);

    candle_core::safetensors::save(&tensors, &out)?;
    println!("wrote {} ({} bytes)", out.display(), std::fs::metadata(&out)?.len());
    Ok(())
}
