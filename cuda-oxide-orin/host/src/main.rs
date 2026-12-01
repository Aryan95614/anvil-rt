//! cudarc host for PTX files (nvcc C and cuda-oxide Rust). Modes:
//!   vecadd <ptx> <fn>
//!   w8t   <label>=<ptx>=<fn>=<c|rust> ...
//!   axpy  <label>=<ptx>=<fn>=<c|rust> ...
//! cuda-oxide passes each slice as (pointer, length); C kernels take bare pointers.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::time::Instant;

fn bf16_rn(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn stats(mut t: Vec<f64>) -> String {
    let mut t = t.split_off(5);
    t.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = t.len();
    format!("median {:.3} ms, min {:.3}, max {:.3} (n={n})", (t[n / 2 - 1] + t[n / 2]) / 2.0, t[0], t[n - 1])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    match a[1].as_str() {
        "vecadd" => {
            let n = 1024usize;
            let ah: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let bh: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
            let (ad, bd) = (stream.memcpy_stod(&ah)?, stream.memcpy_stod(&bh)?);
            let mut cd = stream.alloc_zeros::<f32>(n)?;
            let module = ctx.load_module(Ptx::from_file(&a[2]))?;
            let f = module.load_function(&a[3])?;
            let len = n as u64;
            let mut b = stream.launch_builder(&f);
            b.arg(&ad); b.arg(&len); b.arg(&bd); b.arg(&len); b.arg(&mut cd); b.arg(&len);
            unsafe { b.launch(LaunchConfig { grid_dim: (4, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
            stream.synchronize()?;
            let ch = stream.memcpy_dtov(&cd)?;
            let bad = (0..n).filter(|&i| ch[i] != ah[i] + bh[i]).count();
            println!("vecadd: loaded {}, ran on GPU, c[0..5] = {:?}, wrong elements: {bad} of {n}", a[2], &ch[..5]);
        }
        "w8t" => {
            let (rows, cols, group) = (2048u32, 16384u32, 128u32);
            let n = rows as usize * cols as usize;
            let qh: Vec<u8> = (0..n).map(|_| (next() >> 24) as u8).collect();
            let sh: Vec<f32> = (0..(rows / group) as usize * cols as usize).map(|_| 1e-4 + (next() >> 40) as f32 * (1e-2 / 16777216.0)).collect();
            let cpu: Vec<u16> = (0..n).map(|i| { let (r, c) = (i / cols as usize, i % cols as usize); bf16_rn((qh[i] as f32 - 128.0) * sh[(r / group as usize) * cols as usize + c]) }).collect();
            let q = stream.memcpy_stod(&qh)?;
            let s = stream.memcpy_stod(&sh)?;
            let (qlen, slen, olen) = (qh.len() as u64, sh.len() as u64, n as u64);
            let cfg = LaunchConfig { grid_dim: ((cols / 8).div_ceil(256), rows, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut ks = vec![];
            for spec in &a[2..] {
                let p: Vec<String> = spec.split('=').map(String::from).collect();
                let module = ctx.load_module(Ptx::from_file(&p[1]))?;
                let f = module.load_function(&p[2])?;
                ks.push((p[0].clone(), p[3] == "rust", f, stream.alloc_zeros::<u16>(n)?, vec![]));
            }
            // Interleaved: every round launches each kernel once, so GPU clock scaling hits all of them alike.
            for round in 0..350 {
                for (_, slices, f, out, t) in ks.iter_mut() {
                    let slices = *slices;
                    let t0 = Instant::now();
                    let mut b = stream.launch_builder(f);
                    b.arg(&q); if slices { b.arg(&qlen); } b.arg(&s); if slices { b.arg(&slen); } b.arg(out); if slices { b.arg(&olen); } b.arg(&rows); b.arg(&cols); b.arg(&group);
                    unsafe { b.launch(cfg) }?;
                    stream.synchronize()?;
                    if round >= 295 { t.push(t0.elapsed().as_secs_f64() * 1e3); }
                }
            }
            for (label, _, _, out, t) in ks {
                let host = stream.memcpy_dtov(&out)?;
                let bad = host.iter().zip(&cpu).filter(|(x, y)| x != y).count();
                println!("{label:22} {}; differs from CPU reference in {bad} of {n}", stats(t));
            }
        }
        "axpy" => {
            let (n, chunk, sc) = (1usize << 25, 64u32, 1.25f32);
            let ah: Vec<f32> = (0..n).map(|_| (next() >> 40) as f32 / 16777216.0).collect();
            let bh: Vec<f32> = (0..n).map(|_| (next() >> 40) as f32 / 16777216.0).collect();
            let cpu: Vec<f32> = (0..n).map(|i| ah[i].mul_add(sc, bh[i])).collect();
            let (ad, bd) = (stream.memcpy_stod(&ah)?, stream.memcpy_stod(&bh)?);
            let len = n as u64;
            let cfg = LaunchConfig { grid_dim: ((n as u32 / chunk).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut ks = vec![];
            for spec in &a[2..] {
                let p: Vec<String> = spec.split('=').map(String::from).collect();
                let module = ctx.load_module(Ptx::from_file(&p[1]))?;
                let f = module.load_function(&p[2])?;
                ks.push((p[0].clone(), p[3] == "rust", f, stream.alloc_zeros::<f32>(n)?, vec![]));
            }
            // Interleaved: every round launches each kernel once, so GPU clock scaling hits all of them alike.
            for round in 0..350 {
                for (_, slices, f, out, t) in ks.iter_mut() {
                    let slices = *slices;
                    let t0 = Instant::now();
                    let mut b = stream.launch_builder(f);
                    b.arg(&ad); if slices { b.arg(&len); } b.arg(&bd); if slices { b.arg(&len); } b.arg(out); if slices { b.arg(&len); } b.arg(&sc); b.arg(&chunk); if !slices { b.arg(&len); }
                    unsafe { b.launch(cfg) }?;
                    stream.synchronize()?;
                    if round >= 295 { t.push(t0.elapsed().as_secs_f64() * 1e3); }
                }
            }
            for (label, _, _, out, t) in ks {
                let host = stream.memcpy_dtov(&out)?;
                let bad = host.iter().zip(&cpu).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                println!("{label:22} {}; differs from CPU reference in {bad} of {n}", stats(t));
            }
        }
        _ => panic!("mode"),
    }
    Ok(())
}
