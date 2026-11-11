//! `BRAIN_FUSE_GLUE=1` (`brain_rt::glue`): the fused gated residual + adaptive RMSNorm. CPU tests run without a GPU:
//! hand-worked values, the op against the unfused pair (`fused::gated_residual_bf16` -> `fused::ada_rms_norm_bf16`,
//! separate code) as raw bf16 bits, and what it must decline. The CUDA test runs the same checks on the device.

use brain_rt::{fused, glue};
use candle_core::{DType, Device, Tensor};

fn rand(shape: &[usize], scale: f64, dev: &Device) -> Tensor {
    (Tensor::randn(0f32, 1f32, shape, &Device::Cpu).unwrap() * scale).unwrap().to_dtype(DType::BF16).unwrap().to_device(dev).unwrap()
}

fn bf(v: &[f32], shape: &[usize], dev: &Device) -> Tensor {
    Tensor::from_vec(v.to_vec(), shape, dev).unwrap().to_dtype(DType::BF16).unwrap()
}

fn bits(t: &Tensor) -> Vec<u16> {
    t.flatten_all().unwrap().to_device(&Device::Cpu).unwrap().to_vec1::<half::bf16>().unwrap().iter().map(|v| v.to_bits()).collect()
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec1().unwrap()
}

/// (B, T, W) shapes for the comparison against the unfused pair.
const SHAPES: [(usize, usize, usize); 4] = [
    (1, 50, 1024), // the action expert: 50 action tokens, W = 1024
    (2, 3, 64),    // B > 1 and T > 1: gate and m must be picked per batch (row / T), not per row
    (3, 1, 258),   // W not a multiple of 256: the GPU kernel's last column pass is partly filled
    (1, 7, 2048),  // W = 2048, the largest width taken: every register slot of the GPU kernel in use
];

/// Hand-worked case, B = 2, T = 2, W = 2, eps = 9, values exact in bf16. sum = x + y * gate per batch; then each row
/// has mean(sum^2) + eps = 25, 9, 49, 49 -> rms 5, 3, 7, 7, and out = sum / rms * (1 + scale) + shift.
struct Kat {
    x: [f32; 8],
    y: [f32; 8],
    gate: [f32; 4],
    m: [f32; 12],
}

const KAT: Kat = Kat {
    x: [3., -2., 1., 3., 2., 3., -6., -9.],
    y: [2., 2., -2., 3., 3., 4., 1., 4.],
    gate: [0.5, -1., 2., 0.25],
    // per batch [scale | shift | next gate]; the next gate is not read by the op
    m: [0.25, 1.5, 1., -0.5, 9., 9., -0.125, 0.75, 0., 0.5, 9., 9.],
};
const KAT_EPS: f32 = 9.0;
// rows: [3 + 2*0.5, -2 + 2*-1] = [4, -4]; [1 - 1, 3 - 3] = [0, 0]; [2 + 6, 3 + 1] = [8, 4]; [-6 + 2, -9 + 1] = [-4, -8]
const KAT_SUM: [f32; 8] = [4., -4., 0., 0., 8., 4., -4., -8.];
// [4/5*1.25 + 1, -4/5*2.5 - 0.5]; all-zero row -> shift; [8/7*0.875, 4/7*1.75 + 0.5]; [-4/7*0.875, -8/7*1.75 + 0.5]
const KAT_OUT: [f32; 8] = [2., -2.5, 1., -0.5, 1., 1.5, -0.5, -1.5];

fn kat_inputs(dev: &Device) -> (Tensor, Tensor, Tensor, Tensor) {
    (bf(&KAT.x, &[2, 2, 2], dev), bf(&KAT.y, &[2, 2, 2], dev), bf(&KAT.gate, &[2, 1, 2], dev), bf(&KAT.m, &[2, 6], dev))
}

fn check_kat(dev: &Device) {
    let (x, y, gate, m) = kat_inputs(dev);
    let (sum, out) = glue::gated_residual_ada_rms_norm_bf16(&x, &y, &gate, &m, KAT_EPS).unwrap();
    assert_eq!((sum.dims(), out.dims()), (&[2, 2, 2][..], &[2, 2, 2][..]));
    assert_eq!(f32s(&sum), KAT_SUM);
    assert_eq!(f32s(&out), KAT_OUT);
}

/// The KAT inputs as views: x, gate, m narrowed out of larger tensors (start offset > 0, junk before them), y strided.
fn check_views(dev: &Device) {
    let (x, y, gate, m) = kat_inputs(dev);
    let junk = |t: &Tensor| Tensor::cat(&[&(t.narrow(0, 0, 1).unwrap() + 100.).unwrap(), t], 0).unwrap().narrow(0, 1, 2).unwrap();
    let (xv, gv, mv) = (junk(&x), junk(&gate), junk(&m));
    let yv = y.transpose(1, 2).unwrap().contiguous().unwrap().transpose(1, 2).unwrap();
    assert!(!yv.is_contiguous());
    let (sum, out) = glue::gated_residual_ada_rms_norm_bf16(&xv, &yv, &gv, &mv, KAT_EPS).unwrap();
    assert_eq!(f32s(&sum), KAT_SUM);
    assert_eq!(f32s(&out), KAT_OUT);
}

/// The op against the unfused pair `fused::gated_residual_bf16` -> `fused::ada_rms_norm_bf16`, raw bf16 bits.
fn compare_op(b: usize, t: usize, w: usize, dev: &Device) {
    let (x, y, gate, m) = (rand(&[b, t, w], 2.0, dev), rand(&[b, t, w], 1.0, dev), rand(&[b, 1, w], 0.7, dev), rand(&[b, 3 * w], 0.5, dev));
    let sum = fused::gated_residual_bf16(&x, &y, &gate).unwrap();
    let normed = fused::ada_rms_norm_bf16(&sum, &m, 1e-6).unwrap();
    let (fsum, fnormed) = glue::gated_residual_ada_rms_norm_bf16(&x, &y, &gate, &m, 1e-6).unwrap();
    assert_eq!(fsum.dims(), sum.dims());
    assert_eq!(fnormed.dims(), normed.dims());
    assert_eq!(bits(&fsum), bits(&sum), "sum ({b},{t},{w})");
    assert_eq!(bits(&fnormed), bits(&normed), "normed ({b},{t},{w})");
}

/// An adaptive norm of width w with bf16 weights on `dev`.
fn ada(w: usize, dev: &Device) -> brain_rt::gemma::AdaRmsNorm {
    let mut ts = std::collections::HashMap::new();
    ts.insert("dense.weight".to_string(), rand(&[3 * w, w], 0.05, dev));
    ts.insert("dense.bias".to_string(), rand(&[3 * w], 0.5, dev));
    brain_rt::gemma::AdaRmsNorm::new(w, w, 1e-6, candle_nn::VarBuilder::from_tensors(ts, DType::BF16, dev)).unwrap()
}

/// The layer hook `AdaRmsNorm::forward_residual` against `gated_residual` -> `AdaRmsNorm::forward` (bf16 dense
/// matmul: CUDA only, candle's CPU matmul has no bf16).
#[cfg(feature = "cuda")]
fn compare_layer(b: usize, t: usize, w: usize, dev: &Device) {
    use brain_rt::gemma::gated_residual;
    let norm = ada(w, dev);
    let (x, y, cond, gate) = (rand(&[b, t, w], 2.0, dev), rand(&[b, t, w], 1.0, dev), rand(&[b, w], 1.0, dev), rand(&[b, 1, w], 0.7, dev));
    let sum = gated_residual(&x, &y, Some(&gate)).unwrap();
    let (normed, next_gate) = norm.forward(&sum, &cond).unwrap();
    let (fsum, fnormed, fgate) = norm.forward_residual(&x, &y, &gate, &cond).unwrap().expect("fused path applies");
    assert_eq!(bits(&fsum), bits(&sum), "sum ({b},{t},{w})");
    assert_eq!(bits(&fnormed), bits(&normed), "normed ({b},{t},{w})");
    assert_eq!(bits(&fgate), bits(&next_gate), "next gate ({b},{t},{w})");
}

// Catches wrong arithmetic in the CPU twin that the unfused-pair comparison would share if both were wrong the same
// way: eps outside the sqrt, 1 + scale vs scale, scale/shift swapped, gate or m read per row instead of per batch,
// and the all-zero row (rms = sqrt(eps), out = shift).
#[test]
fn fused_glue_cpu_matches_hand_worked_values() {
    check_kat(&Device::Cpu);
}

// Catches reading inputs from offset 0 of their storage or as if contiguous (narrowed x / gate / m, transposed y).
#[test]
fn fused_glue_cpu_reads_offset_and_strided_inputs() {
    check_views(&Device::Cpu);
}

// Catches any rounding or ordering difference from the unfused pair (independent code in `fused.rs`) on random data.
#[test]
fn fused_glue_cpu_is_byte_identical_to_unfused_pair() {
    for (b, t, w) in SHAPES {
        compare_op(b, t, w, &Device::Cpu);
    }
}

// Catches `fits` taking a shape the kernel cannot do (it would then run instead of the unfused pair), or refusing
// the two widths at the ends of what it can do (2 and 2048).
#[test]
fn fused_glue_fits_exactly_what_the_kernel_covers() {
    let dev = Device::Cpu;
    let r = |s: &[usize]| rand(s, 1.0, &dev);
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    let (x, y, g) = (r(&[1, 4, 64]), r(&[1, 4, 64]), r(&[1, 1, 64]));
    assert!(glue::fits(&x, &y, &g));
    assert!(glue::fits(&r(&[2, 1, 2]), &r(&[2, 1, 2]), &r(&[2, 1, 2])), "W = 2");
    assert!(glue::fits(&r(&[1, 1, 2048]), &r(&[1, 1, 2048]), &r(&[1, 1, 2048])), "W = 2048");
    assert!(!glue::fits(&r(&[4, 64]), &r(&[4, 64]), &r(&[1, 64])), "x not (B,T,W)");
    assert!(!glue::fits(&x, &r(&[1, 3, 64]), &g), "y shape != x shape");
    assert!(!glue::fits(&x, &y, &r(&[1, 4, 64])), "per-token gate (real-time chunking)");
    assert!(!glue::fits(&x, &y, &r(&[2, 1, 64])), "gate batch != x batch");
    assert!(!glue::fits(&f(&x), &f(&y), &f(&g)), "f32");
    assert!(!glue::fits(&x, &y, &f(&g)), "f32 gate only");
    assert!(!glue::fits(&x, &f(&y), &g), "f32 y only");
    assert!(!glue::fits(&r(&[1, 2, 63]), &r(&[1, 2, 63]), &r(&[1, 1, 63])), "odd W");
    assert!(!glue::fits(&r(&[1, 1, 2050]), &r(&[1, 1, 2050]), &r(&[1, 1, 2050])), "W > 2048");
    assert!(!glue::fits(&r(&[1, 0, 64]), &r(&[1, 0, 64]), &r(&[1, 1, 64])), "no rows");
    assert!(!glue::fits(&r(&[1, 4, 0]), &r(&[1, 4, 0]), &r(&[1, 1, 0])), "W = 0");
}

// Catches a panic (e.g. `chunks(0)` for W = 0, an out-of-bounds slice for a short m) or a silent wrong result where
// the op must return an error.
#[test]
fn fused_glue_rejects_bad_input_with_an_error() {
    let dev = Device::Cpu;
    let (x, y, g, m) = kat_inputs(&dev);
    let op = |x: &Tensor, y: &Tensor, g: &Tensor, m: &Tensor| glue::gated_residual_ada_rms_norm_bf16(x, y, g, m, 1e-6);
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    assert!(op(&f(&x), &f(&y), &f(&g), &m).is_err(), "f32 x, y, gate");
    assert!(op(&x, &y, &g, &f(&m)).is_err(), "f32 m");
    assert!(op(&x, &y, &g, &m.narrow(1, 0, 4).unwrap()).is_err(), "m (B, 2W)");
    assert!(op(&x, &y, &g, &m.narrow(0, 0, 1).unwrap()).is_err(), "m for one batch of two");
    let e = |s: &[usize]| Tensor::zeros(s, DType::BF16, &dev).unwrap();
    assert!(op(&e(&[1, 4, 0]), &e(&[1, 4, 0]), &e(&[1, 1, 0]), &e(&[1, 0])).is_err(), "W = 0");
    assert!(op(&e(&[1, 0, 2]), &e(&[1, 0, 2]), &e(&[1, 1, 2]), &e(&[1, 6])).is_err(), "no rows");
}

// Catches `forward_residual` going on to the fused kernel for inputs it does not cover: a per-token cond (real-time
// chunking) or non-bf16 activations must give None (the unfused pair runs). On the CPU, going on would reach the
// bf16 dense matmul and return an error instead.
#[test]
fn forward_residual_declines_what_the_fused_kernel_does_not_cover() {
    let dev = Device::Cpu;
    let norm = ada(64, &dev);
    let (x, y, g) = (rand(&[1, 4, 64], 1.0, &dev), rand(&[1, 4, 64], 1.0, &dev), rand(&[1, 1, 64], 1.0, &dev));
    assert!(norm.forward_residual(&x, &y, &g, &rand(&[1, 4, 64], 1.0, &dev)).unwrap().is_none(), "per-token cond");
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    assert!(norm.forward_residual(&f(&x), &f(&y), &f(&g), &rand(&[1, 64], 1.0, &dev)).unwrap().is_none(), "f32");
}

// Catches the GPU kernel diverging from the hand-worked values, from the unfused pair (same device), or from its
// own launch bounds (offset/strided inputs, W = 258 and 2048); and a CPU tensor slipping into the CUDA launch.
#[cfg(feature = "cuda")]
#[test]
fn fused_glue_cuda_matches_hand_worked_values_and_the_unfused_pair() {
    let dev = Device::new_cuda(0).unwrap();
    check_kat(&dev);
    check_views(&dev);
    for (b, t, w) in SHAPES {
        compare_op(b, t, w, &dev);
        compare_layer(b, t, w, &dev);
    }
    let (x, y, g, m) = kat_inputs(&dev);
    assert!(!glue::fits(&x, &y, &g.to_device(&Device::Cpu).unwrap()), "gate on the CPU");
    assert!(glue::gated_residual_ada_rms_norm_bf16(&x, &y, &g, &m.to_device(&Device::Cpu).unwrap(), 1e-6).is_err(), "m on the CPU");
}
