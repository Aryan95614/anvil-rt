//! Aliasing micro-test: out[i] = a[i] * s + b[i], `chunk` consecutive elements per thread in a plain loop.
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn axpy(a: &[f32], b: &[f32], mut out: DisjointSlice<f32>, s: f32, chunk: u32) {
        let t = thread::index_1d().get();
        let base = t * chunk as usize;
        if base + chunk as usize > a.len() {
            return;
        }
        let mut k = 0usize;
        while k < chunk as usize {
            // SAFETY: each thread owns `chunk` consecutive outputs.
            unsafe { *out.get_unchecked_mut(base + k) = a[base + k].mul_add(s, b[base + k]) };
            k += 1;
        }
    }
}

fn main() {}

