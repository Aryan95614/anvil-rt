//! Ports of brain-rt kernels/w8_dequant.cu `w8t_dequant_bf16` to cuda-oxide #[kernel]s.
//! out[i, o] = (qt[i, o] - 128) * st[i / group, o], rounded to nearest-even bf16. 8 weights per thread.
//! Launch: grid (ceil(cols / 8 / 256), rows), block (256, 1).
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

#[cuda_module]
mod kernels {
    use super::*;

    #[inline(always)]
    fn bf16_rn(x: f32) -> u16 {
        let b = x.to_bits();
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }

    /// Naive: byte-at-a-time loads and stores (last night's port, unchanged).
    #[kernel]
    pub fn w8t_dequant_bf16(qt: &[u8], st: &[f32], mut out: DisjointSlice<u16>, rows: u32, cols: u32, group: u32) {
        let r = thread::index_2d_row() as u32;
        let c8 = thread::index_2d_col() as u32;
        if r >= rows || c8 * 8 >= cols {
            return;
        }
        let base = (r as usize) * (cols as usize) + (c8 as usize) * 8;
        let sbase = ((r / group) as usize) * (cols as usize) + (c8 as usize) * 8;
        let mut k = 0usize;
        while k < 8 {
            let x = (qt[base + k] as f32 - 128.0) * st[sbase + k];
            // SAFETY: each thread owns the 8 consecutive outputs at `base`.
            unsafe { *out.get_unchecked_mut(base + k) = bf16_rn(x) };
            k += 1;
        }
    }

    /// Wide: one 8-byte weight load, two 16-byte scale loads, one 16-byte store, like the C kernel.
    #[kernel]
    pub fn w8t_dequant_bf16_wide(qt: &[u8], st: &[f32], mut out: DisjointSlice<u16>, rows: u32, cols: u32, group: u32) {
        let r = thread::index_2d_row() as u32;
        let c8 = thread::index_2d_col() as u32;
        if r >= rows || c8 * 8 >= cols {
            return;
        }
        let base = (r as usize) * (cols as usize) + (c8 as usize) * 8;
        let sbase = ((r / group) as usize) * (cols as usize) + (c8 as usize) * 8;
        // SAFETY: the host passes rows*cols weights, (rows/group)*cols scales, rows*cols outputs; cols % 8 == 0, so
        // base is a multiple of 8 (8-byte aligned weights, 16-byte aligned outputs and scales). Each thread owns
        // its 8 outputs.
        unsafe {
            let b = core::ptr::read(qt.as_ptr().add(base).cast::<u64>());
            let s = core::ptr::read(st.as_ptr().add(sbase).cast::<[f32; 8]>());
            let mut lo = 0u64;
            let mut hi = 0u64;
            let mut k = 0u32;
            while k < 4 {
                let x0 = (((b >> (8 * k)) & 0xff) as u32 as f32 - 128.0) * s[k as usize];
                let x1 = (((b >> (8 * k + 32)) & 0xff) as u32 as f32 - 128.0) * s[k as usize + 4];
                lo |= (bf16_rn(x0) as u64) << (16 * k);
                hi |= (bf16_rn(x1) as u64) << (16 * k);
                k += 1;
            }
            core::ptr::write(out.as_mut_ptr().add(base).cast::<[u64; 2]>(), [lo, hi]);
        }
    }

    /// Wide, 32-bit words: the same word sizes nvcc uses (2 x u32 load, 4 x u32 store).
    #[kernel]
    pub fn w8t_dequant_bf16_wide32(qt: &[u8], st: &[f32], mut out: DisjointSlice<u16>, rows: u32, cols: u32, group: u32) {
        let r = thread::index_2d_row() as u32;
        let c8 = thread::index_2d_col() as u32;
        if r >= rows || c8 * 8 >= cols {
            return;
        }
        let base = (r as usize) * (cols as usize) + (c8 as usize) * 8;
        let sbase = ((r / group) as usize) * (cols as usize) + (c8 as usize) * 8;
        // SAFETY: as above.
        unsafe {
            let b = core::ptr::read(qt.as_ptr().add(base).cast::<[u32; 2]>());
            let s = core::ptr::read(st.as_ptr().add(sbase).cast::<[f32; 8]>());
            let mut o = [0u32; 4];
            let mut j = 0usize;
            while j < 4 {
                let w = b[j / 2] >> (16 * (j as u32 & 1));
                let x0 = ((w & 0xff) as f32 - 128.0) * s[2 * j];
                let x1 = (((w >> 8) & 0xff) as f32 - 128.0) * s[2 * j + 1];
                o[j] = bf16_rn(x0) as u32 | ((bf16_rn(x1) as u32) << 16);
                j += 1;
            }
            core::ptr::write(out.as_mut_ptr().add(base).cast::<[u32; 4]>(), o);
        }
    }

    /// CUDA float4 / uint4 / uint2 equivalents: size and alignment are what let the backend emit ld/st.global.v4.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub struct F4([f32; 4]);
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub struct U4([u32; 4]);
    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    pub struct U2([u32; 2]);

    #[inline(always)]
    fn pair(w: u32, s0: f32, s1: f32) -> u32 {
        let x0 = ((w & 0xff) as f32 - 128.0) * s0;
        let x1 = (((w >> 8) & 0xff) as f32 - 128.0) * s1;
        bf16_rn(x0) as u32 | ((bf16_rn(x1) as u32) << 16)
    }

    /// Wide, aligned vector types: the C kernel's exact load/store shapes (uint2 load, 2 x float4 load, uint4 store).
    #[kernel]
    pub fn w8t_dequant_bf16_vec(qt: &[u8], st: &[f32], mut out: DisjointSlice<u16>, rows: u32, cols: u32, group: u32) {
        let r = thread::index_2d_row() as u32;
        let c8 = thread::index_2d_col() as u32;
        if r >= rows || c8 * 8 >= cols {
            return;
        }
        let base = (r as usize) * (cols as usize) + (c8 as usize) * 8;
        let sbase = ((r / group) as usize) * (cols as usize) + (c8 as usize) * 8;
        // SAFETY: as in `w8t_dequant_bf16_wide`; cudarc device allocations are at least 256-byte aligned.
        unsafe {
            let b = core::ptr::read(qt.as_ptr().add(base).cast::<U2>());
            let s0 = core::ptr::read(st.as_ptr().add(sbase).cast::<F4>());
            let s1 = core::ptr::read(st.as_ptr().add(sbase + 4).cast::<F4>());
            let o = U4([
                pair(b.0[0], s0.0[0], s0.0[1]),
                pair(b.0[0] >> 16, s0.0[2], s0.0[3]),
                pair(b.0[1], s1.0[0], s1.0[1]),
                pair(b.0[1] >> 16, s1.0[2], s1.0[3]),
            ]);
            core::ptr::write(out.as_mut_ptr().add(base).cast::<U4>(), o);
        }
    }
}

fn main() {
    println!("w8t_port: device-only example; load the PTX from the cudarc host");
}

