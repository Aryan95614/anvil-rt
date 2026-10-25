//! How much GPU memory can candle allocate on this board? `cargo run --release --features cuda --example alloc_probe`
use candle_core::{DType, Device, Tensor};

fn main() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let mut held = Vec::new();
    for i in 0..64 {
        match Tensor::zeros(160 << 20, DType::U8, &dev) {
            Ok(t) => held.push(t),
            Err(e) => {
                println!("candle zeros stopped at {} MB: {e}", i * 160);
                break;
            }
        }
    }
    println!("zeros held {} MB", held.len() * 160);
    drop(held);
    let mut held = Vec::new();
    let host = vec![1u8; 160 << 20];
    for i in 0..64 {
        match Tensor::from_slice(&host, 160 << 20, &Device::Cpu).and_then(|t| t.to_device(&dev)) {
            Ok(t) => held.push(t),
            Err(e) => {
                println!("candle host->device stopped at {} MB: {e}", i * 160);
                break;
            }
        }
    }
    println!("host->device held {} MB", held.len() * 160);
}
