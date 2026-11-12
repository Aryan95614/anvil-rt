//! `BRAIN_FUSE_GLUE=1` (`brain_rt::glue`): the fused gated residual + adaptive RMSNorm.
//!
//! What runs where:
//! - CPU (no GPU): hand-worked values (one with exact arithmetic, one where the order of the sum of squares shows,
//!   one where the fused multiply-add shows), offset/strided inputs, the op against the CPU twins of the unfused pair
//!   (`fused.rs`, separate code: the sum's bits, the norm within the bound of their different summation order), what
//!   `fits` / the op / `forward_residual` must decline, and `GemmaDecoderLayer::finish_with` with the glue on for
//!   inputs it declines (f32).
//! - CUDA (`--features cuda`, not run yet): the kernel against the unfused GPU pair, raw bits (the claim), including
//!   a whole expert layer's `finish` with the glue on vs off; and the kernel against its CPU twin, raw bits.

use std::collections::HashMap;

use brain_rt::config::GemmaConfig;
use brain_rt::gemma::GemmaDecoderLayer;
use brain_rt::{fused, glue};
use candle_core::{DType, Device, Tensor};

fn randt(shape: &[usize], scale: f64, dtype: DType, dev: &Device) -> Tensor {
    (Tensor::randn(0f32, 1f32, shape, &Device::Cpu).unwrap() * scale).unwrap().to_dtype(dtype).unwrap().to_device(dev).unwrap()
}

fn rand(shape: &[usize], scale: f64, dev: &Device) -> Tensor {
    randt(shape, scale, DType::BF16, dev)
}

fn bf(v: &[f32], shape: &[usize], dev: &Device) -> Tensor {
    Tensor::from_vec(v.to_vec(), shape, dev).unwrap().to_dtype(DType::BF16).unwrap()
}

/// Raw bits, any float dtype (bf16 -> f32 is exact, so equal f32 bits = equal bf16 bits).
fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).iter().map(|v| v.to_bits()).collect()
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec1().unwrap()
}

const EPS: f32 = 1e-6;

/// (B, T, W) shapes for the comparisons on random data.
const SHAPES: [(usize, usize, usize); 4] = [
    (1, 50, 1024), // the action expert: 50 action tokens, W = 1024
    (2, 3, 64),    // B > 1 and T > 1: gate and m must be picked per batch (row / T), not per row
    (3, 1, 258),   // W not a multiple of 256: the GPU kernel's last column pass is partly filled
    (1, 7, 2048),  // W = 2048, the largest width taken: every register slot of the GPU kernel in use
];

/// A hand-worked case: inputs, shape (B, T, W), eps and the expected sum and norm.
struct Case {
    x: Vec<f32>,
    y: Vec<f32>,
    gate: Vec<f32>,
    m: Vec<f32>,
    btw: (usize, usize, usize),
    eps: f32,
    sum: Vec<f32>,
    out: Vec<f32>,
}

impl Case {
    fn inputs(&self, dev: &Device) -> (Tensor, Tensor, Tensor, Tensor) {
        let (b, t, w) = self.btw;
        (bf(&self.x, &[b, t, w], dev), bf(&self.y, &[b, t, w], dev), bf(&self.gate, &[b, 1, w], dev), bf(&self.m, &[b, 3 * w], dev))
    }
}

/// B = 2, T = 2, W = 2, eps = 9, values exact in bf16 and every step exact, so any order or rounding gives these.
/// sum = x + y * gate per batch; then each row has mean(sum^2) + eps = 25, 9, 49, 49 -> rms 5, 3, 7, 7, and
/// out = sum / rms * (1 + scale) + shift.
fn kat() -> Case {
    Case {
        x: vec![3., -2., 1., 3., 2., 3., -6., -9.],
        y: vec![2., 2., -2., 3., 3., 4., 1., 4.],
        gate: vec![0.5, -1., 2., 0.25],
        // per batch [scale | shift | next gate]; the next gate is not read by the op
        m: vec![0.25, 1.5, 1., -0.5, 9., 9., -0.125, 0.75, 0., 0.5, 9., 9.],
        btw: (2, 2, 2),
        eps: 9.0,
        // rows: [3 + 2*0.5, -2 + 2*-1] = [4, -4]; [1 - 1, 3 - 3] = [0, 0]; [2 + 6, 3 + 1] = [8, 4]; [-6 + 2, -9 + 1] = [-4, -8]
        sum: vec![4., -4., 0., 0., 8., 4., -4., -8.],
        // [4/5*1.25 + 1, -4/5*2.5 - 0.5]; all-zero row -> shift; [8/7*0.875, 4/7*1.75 + 0.5]; [-4/7*0.875, -8/7*1.75 + 0.5]
        out: vec![2., -2.5, 1., -0.5, 1., 1.5, -0.5, -1.5],
    }
}

/// W = 1024 (the expert's width), one row where the order of the sum of squares shows in the output. x = 4096 in
/// column 0, 2 in column 256, 1 elsewhere; y = 0 so sum = x; scale 0; shift -32 in column 0, else 0; eps 0.
/// Kernel order (thread i adds columns i, i + 256, ...; xor-shuffle trees): sum of squares 2^24 + 1024 (worked in
/// `glue::tests::row_sum_sq_follows_the_kernel_order`), mean 16385, rms = sqrt(16385) rounded to f32 = 128 + 2^-8,
/// 4096 / rms rounded = 32 - 2^-10, so out[0] = -2^-10. Left to right (the CPU twin of the unfused pair) the sum is
/// 2^24 + 4, rms 128 + 2^-16 and out[0] = -2^-18. Every other column: x / rms rounded to bf16 = x / 128.
fn kat_order() -> Case {
    let w = 1024;
    let mut x = vec![1f32; w];
    x[0] = 4096.;
    x[256] = 2.;
    let mut m = vec![0f32; 3 * w];
    m[w] = -32.;
    let mut out: Vec<f32> = x.iter().map(|v| v / 128.).collect();
    out[0] = -(2f32.powi(-10));
    Case { y: vec![0.; w], gate: vec![1.; w], m, btw: (1, 1, w), eps: 0., sum: x.clone(), out, x }
}

/// W = 2, one row where the fused multiply-add shows. x = [1, 1], y = 0, eps 8 -> rms = sqrt(1 + 8) = 3; scale 2,
/// shift -1. 1 / 3 rounded to f32 is (2^25 + 1) / (3 * 2^25), so (1 / 3) * 3 = 1 + 2^-25 exactly: one fused
/// multiply-add gives out = 2^-25; a rounded multiply (1 + 2^-25 -> 1.0) then the add would give 0.
fn kat_fma() -> Case {
    Case {
        x: vec![1., 1.],
        y: vec![0., 0.],
        gate: vec![1., 1.],
        m: vec![2., 2., -1., -1., 0., 0.],
        btw: (1, 1, 2),
        eps: 8.,
        sum: vec![1., 1.],
        out: vec![2f32.powi(-25); 2],
    }
}

type Op = fn(&Tensor, &Tensor, &Tensor, &Tensor, f32) -> (Tensor, Tensor);

fn glue_op(x: &Tensor, y: &Tensor, g: &Tensor, m: &Tensor, eps: f32) -> (Tensor, Tensor) {
    glue::gated_residual_ada_rms_norm_bf16(x, y, g, m, eps).unwrap()
}

/// The unfused pair: `fused::gated_residual_bf16` then `fused::ada_rms_norm_bf16`.
#[cfg(feature = "cuda")]
fn pair_op(x: &Tensor, y: &Tensor, g: &Tensor, m: &Tensor, eps: f32) -> (Tensor, Tensor) {
    let sum = fused::gated_residual_bf16(x, y, g).unwrap();
    let out = fused::ada_rms_norm_bf16(&sum, m, eps).unwrap();
    (sum, out)
}

fn check(c: &Case, op: Op, dev: &Device, what: &str) {
    let (x, y, gate, m) = c.inputs(dev);
    let (sum, out) = op(&x, &y, &gate, &m, c.eps);
    assert_eq!((sum.dims(), out.dims()), (x.dims(), x.dims()), "{what}");
    assert_eq!(f32s(&sum), c.sum, "{what}: sum");
    assert_eq!(f32s(&out), c.out, "{what}: out");
}

/// The exact KAT's inputs as views: x, gate, m narrowed out of larger tensors (start offset > 0, junk before them),
/// y strided.
fn check_views(dev: &Device) {
    let c = kat();
    let (x, y, gate, m) = c.inputs(dev);
    let junk = |t: &Tensor| Tensor::cat(&[&(t.narrow(0, 0, 1).unwrap() + 100.).unwrap(), t], 0).unwrap().narrow(0, 1, 2).unwrap();
    let (xv, gv, mv) = (junk(&x), junk(&gate), junk(&m));
    let yv = y.transpose(1, 2).unwrap().contiguous().unwrap().transpose(1, 2).unwrap();
    assert!(!yv.is_contiguous());
    let (sum, out) = glue_op(&xv, &yv, &gv, &mv, c.eps);
    assert_eq!(f32s(&sum), c.sum);
    assert_eq!(f32s(&out), c.out);
}

/// bf16 step at |v|: the gap to the next bf16 away from zero (2^(exponent - 7)), at least that of the smallest normal.
fn bf16_step(v: f32) -> f32 {
    2f32.powi(v.abs().max(f32::MIN_POSITIVE).log2().floor() as i32 - 7)
}

/// The op against the unfused pair on random data. Sum: raw bits on both devices (same two roundings). Norm: raw bits
/// on the GPU (same order and expression in both kernels). On the CPU the pair's twins sum the squares left to right
/// and round the multiply before the add, the op's twin follows the kernel; each f32 sum of W <= 2048 squares is
/// within (W - 1) * 2^-24 < 2^-13 of the exact one, so s / rms * (1 + scale) moves by under 2^-12 of its size and bf16
/// rounding adds one step: |op - pair| <= one bf16 step + 2^-11 * |s / rms * (1 + scale)| (2^-11 leaves room for the
/// few single roundings around it).
fn compare_op(b: usize, t: usize, w: usize, dev: &Device) {
    let (x, y, gate, m) = (rand(&[b, t, w], 2.0, dev), rand(&[b, t, w], 1.0, dev), rand(&[b, 1, w], 0.7, dev), rand(&[b, 3 * w], 0.5, dev));
    let sum = fused::gated_residual_bf16(&x, &y, &gate).unwrap();
    let normed = fused::ada_rms_norm_bf16(&sum, &m, EPS).unwrap();
    let (fsum, fnormed) = glue_op(&x, &y, &gate, &m, EPS);
    assert_eq!((fsum.dims(), fnormed.dims()), (sum.dims(), normed.dims()));
    assert_eq!(bits(&fsum), bits(&sum), "sum ({b},{t},{w})");
    if dev.is_cuda() {
        assert_eq!(bits(&fnormed), bits(&normed), "normed ({b},{t},{w})");
        return;
    }
    let (s, mm, a, p) = (f32s(&sum), f32s(&m), f32s(&fnormed), f32s(&normed));
    let mut differ = 0;
    for (r, row) in s.chunks(w).enumerate() {
        let rms = (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w as f64 + EPS as f64).sqrt();
        for c in 0..w {
            let (e, scale) = (r * w + c, mm[(r / t) * 3 * w + c] as f64);
            let tol = bf16_step(a[e].abs().max(p[e].abs())) + 2f32.powi(-11) * (row[c] as f64 / rms * (1.0 + scale)).abs() as f32;
            assert!((a[e] - p[e]).abs() <= tol, "normed ({b},{t},{w}) row {r} col {c}: op {} pair {} tol {tol}", a[e], p[e]);
            differ += (a[e].to_bits() != p[e].to_bits()) as usize;
        }
    }
    eprintln!("({b},{t},{w}): CPU op vs CPU pair, {differ} of {} norm outputs differ in bits", s.len());
}

/// An adaptive-norm (action expert) layer with random weights in `dtype` on `dev`.
fn ada_layer(c: &GemmaConfig, dtype: DType, dev: &Device) -> GemmaDecoderLayer {
    let (w, q, kv) = (c.width, c.heads * c.head_dim, c.kv_heads * c.head_dim);
    let mut ts = HashMap::new();
    for n in ["input_layernorm", "post_attention_layernorm"] {
        ts.insert(format!("{n}.dense.weight"), randt(&[3 * w, w], 0.05, dtype, dev));
        ts.insert(format!("{n}.dense.bias"), randt(&[3 * w], 0.5, dtype, dev));
    }
    for (name, shape) in [
        ("self_attn.q_proj", [q, w]),
        ("self_attn.k_proj", [kv, w]),
        ("self_attn.v_proj", [kv, w]),
        ("self_attn.o_proj", [w, q]),
        ("mlp.gate_proj", [c.mlp, w]),
        ("mlp.up_proj", [c.mlp, w]),
        ("mlp.down_proj", [w, c.mlp]),
    ] {
        ts.insert(format!("{name}.weight"), randt(&shape, 0.05, dtype, dev));
    }
    GemmaDecoderLayer::new(c, candle_nn::VarBuilder::from_tensors(ts, dtype, dev)).unwrap()
}

/// `finish_with` glue on vs off, raw bits, for a per-batch cond (the fused branch where it applies) and a per-token
/// cond (real-time chunking: declined, so the unfused pair either way); and `finish` (the flag) = one of them.
fn compare_finish(c: &GemmaConfig, b: usize, t: usize, dtype: DType, dev: &Device) {
    let layer = ada_layer(c, dtype, dev);
    let w = c.width;
    let r = |s: &[usize], k: f64| randt(s, k, dtype, dev);
    let (x, att) = (r(&[b, t, w], 1.0), r(&[b, t, c.heads * c.head_dim], 1.0));
    for (gate, cond, what) in [(r(&[b, 1, w], 0.7), r(&[b, w], 1.0), "per-batch cond"), (r(&[b, t, w], 0.7), r(&[b, t, w], 1.0), "per-token cond")] {
        let on = layer.finish_with(&x, &att, Some(&gate), Some(&cond), true).unwrap();
        let off = layer.finish_with(&x, &att, Some(&gate), Some(&cond), false).unwrap();
        assert_eq!(on.dims(), x.dims());
        assert_eq!(bits(&on), bits(&off), "{what} ({b},{t},{w}) {dtype:?}");
        assert_eq!(bits(&layer.finish(&x, &att, Some(&gate), Some(&cond)).unwrap()), bits(&off), "finish, {what}");
    }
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

/// An adaptive norm of width w with bf16 weights on `dev`.
fn ada(w: usize, dev: &Device) -> brain_rt::gemma::AdaRmsNorm {
    let mut ts = HashMap::new();
    ts.insert("dense.weight".to_string(), rand(&[3 * w, w], 0.05, dev));
    ts.insert("dense.bias".to_string(), rand(&[3 * w], 0.5, dev));
    brain_rt::gemma::AdaRmsNorm::new(w, w, 1e-6, candle_nn::VarBuilder::from_tensors(ts, DType::BF16, dev)).unwrap()
}

// Catches wrong arithmetic in the op that a comparison with the unfused pair would share if both were wrong the same
// way: eps outside the sqrt, 1 + scale vs scale, scale/shift swapped, gate or m read per row instead of per batch,
// and the all-zero row (rms = sqrt(eps), out = shift).
#[test]
fn fused_glue_cpu_matches_hand_worked_values() {
    check(&kat(), glue_op, &Device::Cpu, "exact KAT");
}

// Catches the CPU twin no longer computing what the kernel computes: a left-to-right sum of squares (out[0] = -2^-18
// instead of -2^-10), or a rounded multiply before the add (out = 0 instead of 2^-25). The same cases run on the GPU.
#[test]
fn fused_glue_cpu_twin_follows_the_kernel_order_and_fma() {
    check(&kat_order(), glue_op, &Device::Cpu, "order KAT");
    check(&kat_fma(), glue_op, &Device::Cpu, "fma KAT");
}

// Catches reading inputs from offset 0 of their storage or as if contiguous (narrowed x / gate / m, transposed y).
#[test]
fn fused_glue_cpu_reads_offset_and_strided_inputs() {
    check_views(&Device::Cpu);
}

// Catches indexing bugs on real sizes (gate / m per batch with B, T > 1, W = 258 and 2048) against separate code (the
// CPU twins of the unfused pair in `fused.rs`): the sum must match bit for bit, the norm within the bound of the two
// summation orders.
#[test]
fn fused_glue_cpu_matches_unfused_pair_twins() {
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
// the op must return an error, including an m with the right element count but not (B, 3W).
#[test]
fn fused_glue_rejects_bad_input_with_an_error() {
    let dev = Device::Cpu;
    let (x, y, g, m) = kat().inputs(&dev);
    let op = |x: &Tensor, y: &Tensor, g: &Tensor, m: &Tensor| glue::gated_residual_ada_rms_norm_bf16(x, y, g, m, 1e-6);
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    assert!(op(&f(&x), &f(&y), &f(&g), &m).is_err(), "f32 x, y, gate");
    assert!(op(&x, &y, &g, &f(&m)).is_err(), "f32 m");
    assert!(op(&x, &y, &g, &m.narrow(1, 0, 4).unwrap()).is_err(), "m (B, 2W)");
    assert!(op(&x, &y, &g, &m.narrow(0, 0, 1).unwrap()).is_err(), "m for one batch of two");
    assert!(op(&x, &y, &g, &m.reshape((1, 12)).unwrap()).is_err(), "m (1, 6W): right count, wrong shape");
    let e = |s: &[usize]| Tensor::zeros(s, DType::BF16, &dev).unwrap();
    assert!(op(&e(&[1, 4, 0]), &e(&[1, 4, 0]), &e(&[1, 1, 0]), &e(&[1, 0])).is_err(), "W = 0");
    assert!(op(&e(&[1, 0, 2]), &e(&[1, 0, 2]), &e(&[1, 1, 2]), &e(&[1, 6])).is_err(), "no rows");
}

// Catches `forward_residual` going on to the fused kernel for inputs it does not cover: a per-token cond (real-time
// chunking), non-bf16 activations, or a cond whose batch is not x's must give None (the unfused pair runs, and does
// whatever it does with them). On the CPU, going on would reach the bf16 dense matmul and return an error instead.
#[test]
fn forward_residual_declines_what_the_fused_kernel_does_not_cover() {
    let dev = Device::Cpu;
    let norm = ada(64, &dev);
    let (x, y, g) = (rand(&[1, 4, 64], 1.0, &dev), rand(&[1, 4, 64], 1.0, &dev), rand(&[1, 1, 64], 1.0, &dev));
    assert!(norm.forward_residual(&x, &y, &g, &rand(&[1, 4, 64], 1.0, &dev)).unwrap().is_none(), "per-token cond");
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    assert!(norm.forward_residual(&f(&x), &f(&y), &f(&g), &rand(&[1, 64], 1.0, &dev)).unwrap().is_none(), "f32");
    assert!(norm.forward_residual(&x, &y, &g, &rand(&[2, 64], 1.0, &dev)).unwrap().is_none(), "cond batch 2, x batch 1");
}

// Catches the glue branch of `finish_with` taking (and failing on, or changing) inputs it must leave to the unfused
// path: f32 activations with a per-batch or per-token cond must give the same bits with the glue on as off.
#[test]
fn finish_with_glue_on_leaves_what_it_declines_unchanged() {
    let c = GemmaConfig { width: 64, depth: 1, mlp: 128, heads: 2, kv_heads: 1, head_dim: 32, adarms: true, dequant_once: true };
    compare_finish(&c, 2, 3, DType::F32, &Device::Cpu);
}

// Catches the GPU kernel diverging from the hand-worked values, from the unfused pair (same device, raw bits), or from
// its own launch bounds (offset/strided inputs, W = 258 and 2048); `forward_residual` diverging from the norm it
// replaces; the fused branch of `finish` (MLP fed from the fused norm, last residual with the next gate) diverging
// from the unfused one in a whole expert layer; and a CPU tensor slipping into the CUDA launch.
#[cfg(feature = "cuda")]
#[test]
fn fused_glue_cuda_matches_hand_worked_values_and_the_unfused_pair() {
    let dev = Device::new_cuda(0).unwrap();
    check(&kat(), glue_op, &dev, "exact KAT");
    check_views(&dev);
    for (b, t, w) in SHAPES {
        compare_op(b, t, w, &dev);
        compare_layer(b, t, w, &dev);
    }
    let expert = brain_rt::config::Pi05Config::base().expert;
    for (b, t) in [(1, 50), (2, 3)] {
        compare_finish(&expert, b, t, DType::BF16, &dev);
    }
    let (x, y, g, m) = kat().inputs(&dev);
    assert!(!glue::fits(&x, &y, &g.to_device(&Device::Cpu).unwrap()), "gate on the CPU");
    assert!(glue::gated_residual_ada_rms_norm_bf16(&x, &y, &g, &m.to_device(&Device::Cpu).unwrap(), 1e-6).is_err(), "m on the CPU");
}

// Catches the CPU twin not being the kernel's arithmetic (then the CPU tests above say less about the kernel): the
// order and FMA cases on the GPU, for the kernel and for the unfused pair it must equal; and the op on the GPU vs the
// op on the CPU, raw bits. If only this test fails, the kernel can still equal the pair: fix the twin.
#[cfg(feature = "cuda")]
#[test]
fn fused_glue_cuda_is_bit_for_bit_its_cpu_twin() {
    let dev = Device::new_cuda(0).unwrap();
    for (c, what) in [(kat_order(), "order KAT"), (kat_fma(), "fma KAT")] {
        check(&c, glue_op, &dev, what);
        check(&c, pair_op, &dev, what);
    }
    for (b, t, w) in SHAPES {
        let (x, y, g, m) = (rand(&[b, t, w], 2.0, &dev), rand(&[b, t, w], 1.0, &dev), rand(&[b, 1, w], 0.7, &dev), rand(&[b, 3 * w], 0.5, &dev));
        let cpu = |t: &Tensor| t.to_device(&Device::Cpu).unwrap();
        let (gsum, gout) = glue_op(&x, &y, &g, &m, EPS);
        let (csum, cout) = glue_op(&cpu(&x), &cpu(&y), &cpu(&g), &cpu(&m), EPS);
        assert_eq!(bits(&gsum), bits(&csum), "sum ({b},{t},{w})");
        assert_eq!(bits(&gout), bits(&cout), "normed ({b},{t},{w})");
    }
}
