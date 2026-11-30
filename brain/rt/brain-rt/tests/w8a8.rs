//! W8A8 (int8 activations x int8 weights): the CPU twins against the study's fake quantization and a dense matmul, the
//! rotated requantization, and (with `cuda`) the kernels against the twins.
use brain_rt::golden::assert_close_rel;
use brain_rt::qlinear;
use brain_rt::w8a8;
use candle_core::{DType, Device, Tensor};

/// A random W8T weight: qt (K, N) u8 in 1..=255, st (K / 128, N) f32.
fn random_w8t(k: usize, n: usize, dev: &Device) -> (Tensor, Tensor) {
    let qt = (Tensor::rand(1f32, 255.99, (k, n), &Device::Cpu).unwrap()).to_dtype(DType::U8).unwrap().to_device(dev).unwrap();
    let st = Tensor::rand(1e-3f32, 2e-2, (k / 128, n), &Device::Cpu).unwrap().to_device(dev).unwrap();
    (qt, st)
}

/// W^T (K, N) f32 of a W8T weight.
fn dequant_f32(qt: &Tensor, st: &Tensor) -> Tensor {
    let (k, n) = qt.dims2().unwrap();
    let g = k / 128;
    (qt.to_dtype(DType::F32).unwrap() - 128.0).unwrap().reshape((g, 128, n)).unwrap().broadcast_mul(&st.unsqueeze(1).unwrap()).unwrap().reshape((k, n)).unwrap()
}

/// What the packed input stands for, as (M, K) f32: code x scale.
fn dequant_packed(packed: &Tensor, m: usize, k: usize) -> Tensor {
    let codes = w8a8::unpack_codes(packed, m, k).unwrap().reshape((m, k / 128, 128)).unwrap();
    let scales = w8a8::unpack_scales(packed, m, k).unwrap().unsqueeze(2).unwrap();
    codes.broadcast_mul(&scales).unwrap().reshape((m, k)).unwrap()
}

#[test]
fn cpu_quant_matches_the_study_fake_quant() {
    let x = Tensor::randn(0f32, 1f32, (5, 256), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    for rot in [false, true] {
        let packed = w8a8::quant(&x, rot).unwrap();
        let got = dequant_packed(&packed, 5, 256);
        // The study path: rotate (bf16 out), then fake-quantize per 128 (f32 in, bf16 out).
        let xr = if rot { qlinear::rotate(&x, &qlinear::hadamard(128, &Device::Cpu).unwrap()).unwrap() } else { x.clone() };
        let want = qlinear::fake_quant(&xr, 128).unwrap().to_dtype(DType::F32).unwrap();
        // The twin keeps the rotated value in f32 (the study rounds it to bf16 first): within bf16 rounding.
        assert_close_rel(&got, &want, 2e-2).unwrap();
    }
}

#[test]
fn fwht_is_the_hadamard_matrix() {
    let h = qlinear::hadamard(128, &Device::Cpu).unwrap();
    let x: Vec<f32> = (0..128).map(|i| ((i * 37) % 11) as f32 - 5.0).collect();
    let want: Vec<f32> = Tensor::from_vec(x.clone(), (1, 128), &Device::Cpu).unwrap().matmul(&h).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let mut v = [0f32; 128];
    v.copy_from_slice(&x);
    w8a8::fwht128(&mut v);
    for i in 0..128 {
        assert!((v[i] - want[i]).abs() < 1e-4, "{i}: {} vs {}", v[i], want[i]);
    }
}

#[test]
fn cpu_gemm_matches_dense_matmul() {
    let (qt, st) = random_w8t(256, 128, &Device::Cpu);
    let (w, sw) = w8a8::prepare(&qt, &st, false).unwrap();
    assert_eq!(w.dims(), [128, 256]);
    assert_eq!(sw.dims(), [128, 2]);
    let x = Tensor::randn(0f32, 1f32, (5, 256), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    let packed = w8a8::quant(&x, false).unwrap();
    let y = w8a8::gemm(&packed, &w, &sw).unwrap().to_dtype(DType::F32).unwrap();
    let want = dequant_packed(&packed, 5, 256).matmul(&dequant_f32(&qt, &st)).unwrap();
    assert_close_rel(&y, &want, 1e-2).unwrap(); // bf16 output rounding
}

#[test]
fn prepare_rotated_is_w_times_h_within_quantization_error() {
    let (qt, st) = random_w8t(256, 128, &Device::Cpu);
    let (w, sw) = w8a8::prepare(&qt, &st, true).unwrap();
    // Back to (K, N) f32 from the kernel layout.
    let codes = Tensor::from_vec(w.to_vec2::<u8>().unwrap().concat().iter().map(|&b| b as i8 as f32).collect::<Vec<_>>(), (128, 256), &Device::Cpu).unwrap();
    let got = codes.reshape((128, 2, 128)).unwrap().broadcast_mul(&sw.unsqueeze(2).unwrap()).unwrap().reshape((128, 256)).unwrap().t().unwrap();
    let h = qlinear::hadamard(128, &Device::Cpu).unwrap();
    let want = h.broadcast_matmul(&dequant_f32(&qt, &st).reshape((2, 128, 128)).unwrap()).unwrap().reshape((256, 128)).unwrap();
    let scale: f32 = want.abs().unwrap().max_all().unwrap().to_scalar().unwrap();
    let err: f32 = (got - &want).unwrap().abs().unwrap().max_all().unwrap().to_scalar().unwrap();
    assert!(err < scale / 127.0 * 1.01, "requantization error {err} vs step {}", scale / 127.0);
}

#[cfg(feature = "cuda")]
#[test]
fn kernels_match_the_cpu_twins() {
    let orig_99k = std::env::var("BRAIN_RTX_99K").ok();
    std::env::set_var("BRAIN_GEMM_V4", "1");
    let dev = brain_rt::device::cuda(0).unwrap();
    // 200 rows (not a multiple of 128), K 1024, N 384.
    let (qt, st) = random_w8t(1024, 384, &Device::Cpu);
    let (w, sw) = w8a8::prepare(&qt, &st, true).unwrap();
    let (wg, swg) = w8a8::prepare(&qt.to_device(&dev).unwrap(), &st.to_device(&dev).unwrap(), true).unwrap();
    // Weights: the GPU requantization uses the same candle ops, so codes agree except at exact ties.
    let (wc, wgc): (Vec<u8>, Vec<u8>) = (w.flatten_all().unwrap().to_vec1().unwrap(), wg.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap());
    let wdiff = wc.iter().zip(&wgc).filter(|(a, b)| a != b).count();
    assert!(wdiff < wc.len() / 1000, "weight codes differ at {wdiff} of {}", wc.len());
    assert_close_rel(&sw, &swg.to_device(&Device::Cpu).unwrap(), 1e-5).unwrap();

    let x = Tensor::randn(0f32, 1f32, (200, 1024), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    for rot in [false, true] {
        let pc = w8a8::quant(&x, rot).unwrap();
        let pg = w8a8::quant(&x.to_device(&dev).unwrap(), rot).unwrap();
        assert_close_rel(&w8a8::unpack_scales(&pc, 200, 1024).unwrap(), &w8a8::unpack_scales(&pg, 200, 1024).unwrap(), 1e-5).unwrap();
        let (cc, cg): (Vec<f32>, Vec<f32>) = (
            w8a8::unpack_codes(&pc, 200, 1024).unwrap().flatten_all().unwrap().to_vec1().unwrap(),
            w8a8::unpack_codes(&pg, 200, 1024).unwrap().flatten_all().unwrap().to_vec1().unwrap(),
        );
        let off = cc.iter().zip(&cg).filter(|(a, b)| a != b).count();
        assert!(cc.iter().zip(&cg).all(|(a, b)| (a - b).abs() <= 1.0), "codes differ by more than 1");
        assert!(off < cc.len() / 500, "codes differ at {off} of {} (rot {rot})", cc.len());

        let yc = w8a8::gemm(&pc, &w, &sw).unwrap().to_dtype(DType::F32).unwrap();
        std::env::set_var("BRAIN_RTX_99K", "0");
        let yg_s3 = w8a8::gemm(&pg, &wg, &swg).unwrap().to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap();
        assert_close_rel(&yg_s3, &yc, 2e-2).unwrap();
        std::env::set_var("BRAIN_RTX_99K", "1");
        let yg_s2 = w8a8::gemm(&pg, &wg, &swg).unwrap().to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap();
        assert_close_rel(&yg_s2, &yc, 2e-2).unwrap();
        assert_eq!(yg_s2.to_vec2::<f32>().unwrap(), yg_s3.to_vec2::<f32>().unwrap(), "2-stage (74 KB) and 3-stage (111 KB) v4 GEMM must be bit-identical");
    }
    match orig_99k {
        Some(v) => std::env::set_var("BRAIN_RTX_99K", v),
        None => std::env::remove_var("BRAIN_RTX_99K"),
    }
}

/// The packers fused into the norm and the GELU: what they stand for vs plain f32 candle math (within the int8
/// step), and the kernels vs their CPU twins.
#[test]
fn fused_packers_match_f32_math_within_the_int8_step() {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 1f32, (3, 256), &dev).unwrap().to_dtype(DType::BF16).unwrap();
    let w = Tensor::randn(0f32, 0.1f32, 256, &dev).unwrap().to_dtype(DType::BF16).unwrap();
    let check = |packed: &Tensor, want: &Tensor| {
        let got = dequant_packed(packed, 3, 256);
        let step: f32 = (want.abs().unwrap().max_keepdim(1).unwrap() / 127.0).unwrap().max_all().unwrap().to_scalar().unwrap();
        let err: f32 = (got - want).unwrap().abs().unwrap().max_all().unwrap().to_scalar().unwrap();
        assert!(err <= step * 0.51 + 1e-6, "err {err} vs half step {}", step * 0.5);
    };
    // RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), f32.
    let xf = x.to_dtype(DType::F32).unwrap();
    let rms = (xf.sqr().unwrap().mean_keepdim(1).unwrap() + 1e-6).unwrap().sqrt().unwrap();
    let normed = xf.broadcast_div(&rms).unwrap().broadcast_mul(&(w.to_dtype(DType::F32).unwrap() + 1.0).unwrap()).unwrap();
    check(&w8a8::rms_norm_quant(&x, &w, 1e-6, false).unwrap(), &normed);
    // gelu_tanh(gate) * up, two buffers and the fused [gate | up] layout.
    let gate = Tensor::randn(0f32, 1f32, (3, 256), &dev).unwrap().to_dtype(DType::BF16).unwrap();
    let up = Tensor::randn(0f32, 1f32, (3, 256), &dev).unwrap().to_dtype(DType::BF16).unwrap();
    let want = (gate.to_dtype(DType::F32).unwrap().gelu().unwrap() * up.to_dtype(DType::F32).unwrap()).unwrap();
    check(&w8a8::geglu_quant(&gate, &up, false).unwrap(), &want);
    let y = Tensor::cat(&[&gate, &up], 1).unwrap();
    check(&w8a8::geglu_split_quant(&y, false).unwrap(), &want);
}

#[cfg(feature = "cuda")]
#[test]
fn fused_packer_kernels_match_the_cpu_twins() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let g = |t: &Tensor| t.to_device(&dev).unwrap();
    let x = Tensor::randn(0f32, 1f32, (7, 2048), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    let w = Tensor::randn(0f32, 0.1f32, 2048, &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    let gate = Tensor::randn(0f32, 1f32, (7, 1024), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    let up = Tensor::randn(0f32, 1f32, (7, 1024), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    let y = Tensor::cat(&[&gate, &up], 1).unwrap();
    let same = |pc: &Tensor, pg: &Tensor, m: usize, k: usize, what: &str| {
        assert_close_rel(&w8a8::unpack_scales(pc, m, k).unwrap(), &w8a8::unpack_scales(pg, m, k).unwrap(), 1e-5).unwrap();
        let (cc, cg): (Vec<f32>, Vec<f32>) = (
            w8a8::unpack_codes(pc, m, k).unwrap().flatten_all().unwrap().to_vec1().unwrap(),
            w8a8::unpack_codes(pg, m, k).unwrap().flatten_all().unwrap().to_vec1().unwrap(),
        );
        assert!(cc.iter().zip(&cg).all(|(a, b)| (a - b).abs() <= 1.0), "{what}: codes differ by more than 1");
        let off = cc.iter().zip(&cg).filter(|(a, b)| a != b).count();
        assert!(off < cc.len() / 200, "{what}: codes differ at {off} of {}", cc.len());
    };
    for rot in [false, true] {
        same(&w8a8::rms_norm_quant(&x, &w, 1e-6, rot).unwrap(), &w8a8::rms_norm_quant(&g(&x), &g(&w), 1e-6, rot).unwrap(), 7, 2048, "rmsnorm");
        same(&w8a8::geglu_quant(&gate, &up, rot).unwrap(), &w8a8::geglu_quant(&g(&gate), &g(&up), rot).unwrap(), 7, 1024, "geglu");
        same(&w8a8::geglu_split_quant(&y, rot).unwrap(), &w8a8::geglu_split_quant(&g(&y), rot).unwrap(), 7, 1024, "geglu split");
    }
}
