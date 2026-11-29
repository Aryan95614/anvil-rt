//! Rust (cuda-oxide) twins of c/mma_loop.cu: the int8 tensor-core instruction brain-rt's W8A8 GEMM is built on
//! (mma.sync m16n8k32 s8, `kernels/w8a8.cu`). Question: does the Rust path tie nvcc C on the Orin?
//!   peak_s8: register-only, 8 independent accumulators (port of kernels/mma_peak.cu `peak_s8`).
//!   loop_s8: the GEMM inner-loop shape: per k-step 2 A fragments (16-byte loads) and 4 B fragments (8-byte loads)
//!            from shared memory, then 2 x 4 = 8 mma into 8 accumulators; 4 k-steps per stage.
//! Both write one checksum per thread so the host can compare C and Rust bit for bit.
//! Launch: grid (blocks, 1), block (256, 1).
use cuda_device::wmma::mma_m16n8k32_s32_s8;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};

#[cuda_module]
mod kernels {
    use super::*;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub struct U4([u32; 4]);
    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    pub struct U2([u32; 2]);

    #[inline(always)]
    fn mix(i: u32) -> u32 {
        (i.wrapping_mul(2654435761)) ^ (i >> 3) ^ 0x5bd1e995
    }

    #[kernel]
    pub fn peak_s8(mut out: DisjointSlice<i32>, iters: u32) {
        let tid = thread::threadIdx_x();
        let gid = (thread::blockIdx_x() * thread::blockDim_x() + tid) as usize;
        let a = [tid, 2u32, 3u32, 4u32];
        let b = [5u32, tid];
        let mut d = [[0i32; 4]; 8];
        let mut i = 0u32;
        while i < iters {
            let mut j = 0usize;
            while j < 8 {
                // SAFETY: all 32 lanes of every warp run this loop with the same trip counts.
                d[j] = unsafe { mma_m16n8k32_s32_s8(d[j], a, b) };
                j += 1;
            }
            i += 1;
        }
        let mut s = 0i32;
        let mut j = 0usize;
        while j < 8 {
            s = s.wrapping_add(d[j][0]).wrapping_add(d[j][1]).wrapping_add(d[j][2]).wrapping_add(d[j][3]);
            j += 1;
        }
        // SAFETY: one output per thread.
        unsafe { *out.get_unchecked_mut(gid) = s };
    }

    #[kernel]
    pub fn loop_s8(mut out: DisjointSlice<i32>, iters: u32) {
        // 4 k-steps x 2 A fragments x 32 lanes x 4 words; 4 k-steps x 4 B fragments x 32 lanes x 2 words.
        static mut SA: SharedArray<u32, 1024, 16> = SharedArray::UNINIT;
        static mut SB: SharedArray<u32, 1024, 16> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let lane = tid & 31;
        let gid = (thread::blockIdx_x() * thread::blockDim_x() + tid) as usize;
        // SAFETY: warp 0 fills both arrays (one slot per lane) before the barrier; after it they are read-only.
        // Offsets stay inside the 1024 words; (slot * 32 + lane) * 4 words is 16-byte aligned, * 2 words 8-byte.
        unsafe {
            let sa = SharedArray::<u32, 1024, 16>::as_raw_mut_ptr(&raw mut SA);
            let sb = SharedArray::<u32, 1024, 16>::as_raw_mut_ptr(&raw mut SB);
            if tid < 32 {
                let mut s = 0u32;
                while s < 8 {
                    let o = (s * 32 + lane) * 4;
                    let mut q = 0u32;
                    while q < 4 {
                        *sa.add((o + q) as usize) = mix(o + q);
                        q += 1;
                    }
                    s += 1;
                }
                let mut s = 0u32;
                while s < 16 {
                    let o = (s * 32 + lane) * 2;
                    let mut q = 0u32;
                    while q < 2 {
                        *sb.add((o + q) as usize) = mix(o + q + 4096);
                        q += 1;
                    }
                    s += 1;
                }
            }
            thread::sync_threads();
            let mut acc = [[[0i32; 4]; 4]; 2];
            let mut it = 0u32;
            while it < iters {
                let mut k = 0u32;
                while k < 4 {
                    let a0 = core::ptr::read(sa.add((((k * 2) * 32 + lane) * 4) as usize).cast::<U4>());
                    let a1 = core::ptr::read(sa.add((((k * 2 + 1) * 32 + lane) * 4) as usize).cast::<U4>());
                    let a = [a0.0, a1.0];
                    let mut b = [[0u32; 2]; 4];
                    let mut j = 0u32;
                    while j < 4 {
                        b[j as usize] = core::ptr::read(sb.add((((k * 4 + j) * 32 + lane) * 2) as usize).cast::<U2>()).0;
                        j += 1;
                    }
                    let mut i = 0usize;
                    while i < 2 {
                        let mut j = 0usize;
                        while j < 4 {
                            acc[i][j] = mma_m16n8k32_s32_s8(acc[i][j], a[i], b[j]);
                            j += 1;
                        }
                        i += 1;
                    }
                    k += 1;
                }
                it += 1;
            }
            let mut s = 0i32;
            let mut i = 0usize;
            while i < 2 {
                let mut j = 0usize;
                while j < 4 {
                    let d = acc[i][j];
                    s = s.wrapping_add(d[0]).wrapping_add(d[1]).wrapping_add(d[2]).wrapping_add(d[3]);
                    j += 1;
                }
                i += 1;
            }
            *out.get_unchecked_mut(gid) = s;
        }
    }
}

fn main() {
    println!("mma_port: device-only example; load the PTX from the cudarc host");
}

