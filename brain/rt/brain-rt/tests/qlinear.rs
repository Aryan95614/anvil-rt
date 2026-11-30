use std::path::PathBuf;

use brain_rt::golden::{assert_close_rel, load_golden};
use brain_rt::qlinear::QLinear;
use candle_core::{DType, Device};
use candle_nn::{Module, VarBuilder};

#[test]
fn w8_linear_matches_pytorch() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let g = load_golden(&path).unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let lin = QLinear::load(256, 96, false, vb, false).unwrap();

    assert!(lin.is_w8());
    let diff = assert_close_rel(&lin.forward(&g.tensors["input"]).unwrap(), &g.tensors["output"], 1e-5).unwrap();
    println!("w8 linear max abs diff {diff:e}");
}

#[test]
fn dequant_once_gives_the_same_answer() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let g = load_golden(&path).unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let lin = QLinear::load(256, 96, false, vb, true).unwrap();

    assert_close_rel(&lin.forward(&g.tensors["input"]).unwrap(), &g.tensors["output"], 1e-5).unwrap();
}

#[test]
fn load_rejects_wrong_format() {
    // A dense (f32) model asked to load as W8 where the shapes disagree must error, not panic.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let err = QLinear::load(128, 96, false, vb, false).err().expect("in=128 must not match a 96x256 weight").to_string();

    assert!(err.contains("96") && err.contains("256"), "{err}");
}

fn random_w8(device: &Device) -> (candle_core::Tensor, candle_core::Tensor) {
    let q = (candle_core::Tensor::rand(0f32, 255.99, (96, 256), &Device::Cpu).unwrap()).to_dtype(DType::U8).unwrap();
    let scale = candle_core::Tensor::rand(1e-4f32, 1e-2, (96, 2), &Device::Cpu).unwrap();
    (q.to_device(device).unwrap(), scale.to_device(device).unwrap())
}

/// The reference: (q - 128) * scale per group of 128 inputs, in f32, rounded to bf16.
fn reference_bf16(q: &candle_core::Tensor, scale: &candle_core::Tensor) -> Vec<f32> {
    let w = ((q.to_dtype(DType::F32).unwrap() - 128.0).unwrap().reshape((96, 2, 128)).unwrap()
        .broadcast_mul(&scale.unsqueeze(2).unwrap()).unwrap())
    .reshape((96, 256)).unwrap();
    w.to_dtype(DType::BF16).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

#[test]
fn fused_dequant_matches_reference_cpu() {
    let (q, scale) = random_w8(&Device::Cpu);

    let w = brain_rt::qlinear::dequant_bf16(&q, &scale).unwrap();

    assert_eq!(w.dtype(), DType::BF16);
    assert_eq!(w.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap(), reference_bf16(&q, &scale));
}

#[cfg(feature = "cuda")]
#[test]
fn fused_dequant_kernel_matches_cpu() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let (q, scale) = random_w8(&Device::Cpu);

    let w = brain_rt::qlinear::dequant_bf16(&q.to_device(&dev).unwrap(), &scale.to_device(&dev).unwrap()).unwrap();

    let got: Vec<f32> = w.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(got, reference_bf16(&q, &scale), "kernel must be bit-identical to the CPU path");
}

fn transposed(v: Vec<f32>, rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|i| v[(i % rows) * cols + i / rows]).collect()
}

#[test]
fn fused_dequant_t_matches_reference_cpu() {
    let (q, scale) = random_w8(&Device::Cpu);

    let wt = brain_rt::qlinear::dequant_bf16_t(&q, &scale).unwrap();

    assert_eq!(wt.dims(), &[256, 96]);
    let got: Vec<f32> = wt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(got, transposed(reference_bf16(&q, &scale), 96, 256));
}

#[cfg(feature = "cuda")]
#[test]
fn fused_dequant_t_kernel_matches_cpu() {
    let dev = brain_rt::device::cuda(0).unwrap();
    // Odd sizes on purpose: tiles must handle edges. 100 rows x 4304 cols uses one scale per row.
    let q = (candle_core::Tensor::rand(0f32, 255.99, (100, 4304), &Device::Cpu).unwrap()).to_dtype(DType::U8).unwrap();
    let scale = candle_core::Tensor::rand(1e-4f32, 1e-2, (100, 1), &Device::Cpu).unwrap();

    let gpu = brain_rt::qlinear::dequant_bf16_t(&q.to_device(&dev).unwrap(), &scale.to_device(&dev).unwrap()).unwrap();
    let cpu = brain_rt::qlinear::dequant_bf16_t(&q, &scale).unwrap();

    let a: Vec<f32> = gpu.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let b: Vec<f32> = cpu.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(a, b);
}

/// Old layout (q (out, in), scale (out, groups)) -> pre-transposed (qt (in, out), st (groups, out)).
fn to_t(q: &candle_core::Tensor, scale: &candle_core::Tensor) -> (candle_core::Tensor, candle_core::Tensor) {
    (q.t().unwrap().contiguous().unwrap(), scale.t().unwrap().contiguous().unwrap())
}

fn bits(t: &candle_core::Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

#[test]
fn pre_transposed_dequant_is_bit_identical_cpu() {
    let (q, scale) = random_w8(&Device::Cpu);
    let rq = (candle_core::Tensor::rand(0f32, 255.99, (104, 4304), &Device::Cpu).unwrap()).to_dtype(DType::U8).unwrap();
    let rs = candle_core::Tensor::rand(1e-4f32, 1e-2, (104, 1), &Device::Cpu).unwrap(); // per-row: 128 does not divide 4304

    for (q, s) in [(q, scale), (rq, rs)] {
        let (qt, st) = to_t(&q, &s);
        assert_eq!(bits(&brain_rt::qlinear::dequant_t_bf16(&qt, &st).unwrap()), bits(&brain_rt::qlinear::dequant_bf16_t(&q, &s).unwrap()));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn pre_transposed_dequant_kernel_is_bit_identical() {
    let dev = brain_rt::device::cuda(0).unwrap();
    let q = (candle_core::Tensor::rand(0f32, 255.99, (2048, 4304), &Device::Cpu).unwrap()).to_dtype(DType::U8).unwrap();
    let s = candle_core::Tensor::rand(1e-4f32, 1e-2, (2048, 1), &Device::Cpu).unwrap();
    let (gq, gs) = random_w8(&Device::Cpu);

    for (q, s) in [(q, s), (gq, gs)] {
        let (qt, st) = to_t(&q, &s);
        let gpu = brain_rt::qlinear::dequant_t_bf16(&qt.to_device(&dev).unwrap(), &st.to_device(&dev).unwrap()).unwrap();
        assert_eq!(bits(&gpu), bits(&brain_rt::qlinear::dequant_bf16_t(&q, &s).unwrap()));
    }
}

#[test]
fn pre_transposed_layout_loads_and_matches() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/w8_linear.safetensors");
    let mut tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    let g = load_golden(&path).unwrap();
    let (qt, st) = to_t(&tensors["weight.q"], &tensors["weight.scale"]);
    tensors.retain(|k, _| !k.starts_with("weight"));
    tensors.insert("weight.qt".into(), qt);
    tensors.insert("weight.scale_t".into(), st);
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);

    let lin = QLinear::load(256, 96, false, vb, false).unwrap();

    assert!(lin.is_w8());
    assert_close_rel(&lin.forward(&g.tensors["input"]).unwrap(), &g.tensors["output"], 1e-5).unwrap();
}

#[test]
fn hadamard_rotation_is_exact_in_f32() {
    use brain_rt::qlinear::{hadamard, rot_block, rotate};
    let dev = Device::Cpu;
    assert_eq!([2048, 16384, 1152, 4304].map(rot_block), [128, 128, 128, 16]);
    let h = hadamard(128, &dev).unwrap();
    let eye = candle_core::Tensor::eye(128, DType::F32, &dev).unwrap();
    assert_close_rel(&h.matmul(&h).unwrap(), &eye, 1e-6).unwrap();
    let w = candle_core::Tensor::randn(0f32, 1f32, (96, 256), &dev).unwrap();
    let x = candle_core::Tensor::randn(0f32, 1f32, (5, 256), &dev).unwrap();

    // W·H per 128-block of inputs, as brain_ref.w8.rotate_input stores it; rotate(x)·(W·H)ᵀ must equal x·Wᵀ.
    let wr = w.reshape((96 * 2, 128)).unwrap().matmul(&h).unwrap().reshape((96, 256)).unwrap();
    let y = rotate(&x, &h).unwrap().matmul(&wr.t().unwrap()).unwrap();

    assert_close_rel(&y, &x.matmul(&w.t().unwrap()).unwrap(), 1e-5).unwrap();
}

#[test]
fn w8_gemm_cpu_matches_dequant_matmul() {
    let (q, scale) = random_w8(&Device::Cpu); // (96, 256): out 96, in 256
    let (qt, st) = to_t(&q, &scale);
    let x = candle_core::Tensor::randn(0f32, 1f32, (5, 256), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();

    let y = brain_rt::qlinear::w8_gemm_bf16(&x, &qt, &st).unwrap();

    let wt = brain_rt::qlinear::dequant_t_bf16(&qt, &st).unwrap().to_dtype(DType::F32).unwrap();
    let want = x.to_dtype(DType::F32).unwrap().matmul(&wt).unwrap();
    assert_close_rel(&y.to_dtype(DType::F32).unwrap(), &want, 1e-2).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn w8_gemm_kernel_matches_cpu() {
    let dev = brain_rt::device::cuda(0).unwrap();
    // 200 rows (not a multiple of 128), K 1024, N 384, group 128.
    let q = (candle_core::Tensor::rand(0f32, 255.99, (384, 1024), &Device::Cpu).unwrap()).to_dtype(DType::U8).unwrap();
    let s = candle_core::Tensor::rand(1e-3f32, 2e-2, (384, 8), &Device::Cpu).unwrap();
    let (qt, st) = to_t(&q, &s);
    let x = candle_core::Tensor::randn(0f32, 1f32, (200, 1024), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
    let g = |t: &candle_core::Tensor| t.to_device(&dev).unwrap();

    let gpu = brain_rt::qlinear::w8_gemm_bf16(&g(&x), &g(&qt), &g(&st)).unwrap();
    let cpu = brain_rt::qlinear::w8_gemm_bf16(&x, &qt, &st).unwrap();

    assert_close_rel(&gpu.to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap(), &cpu.to_dtype(DType::F32).unwrap(), 1e-2).unwrap();
}

/// A random 4-bit weight in the 8-bit pre-transposed layout (qt = 128 + q, q in -7..7) and its packed form.
fn random_w4(rows: usize, cols: usize) -> (candle_core::Tensor, candle_core::Tensor, candle_core::Tensor) {
    let q: Vec<u8> = (0..rows * cols).map(|i| (121 + (i * 7919 + i / cols * 31) % 15) as u8).collect();
    let packed: Vec<u8> = (0..rows / 2 * cols)
        .map(|i| {
            let (p, c) = (i / cols, i % cols);
            (q[2 * p * cols + c] - 120) | ((q[(2 * p + 1) * cols + c] - 120) << 4)
        })
        .collect();
    let st = candle_core::Tensor::rand(1e-4f32, 1e-2, (rows / 128, cols), &Device::Cpu).unwrap();
    (
        candle_core::Tensor::from_vec(q, (rows, cols), &Device::Cpu).unwrap(),
        candle_core::Tensor::from_vec(packed, (rows / 2, cols), &Device::Cpu).unwrap(),
        st,
    )
}

#[test]
fn packed_4bit_unpacks_to_the_8bit_layout() {
    let (qt, q4t, _) = random_w4(256, 96);
    assert_eq!(brain_rt::qlinear::unpack_w4t(&q4t).unwrap().to_vec2::<u8>().unwrap(), qt.to_vec2::<u8>().unwrap());
}

#[test]
fn packed_4bit_layer_matches_8bit_storage() {
    let (qt, q4t, st) = random_w4(256, 96);
    let x = candle_core::Tensor::randn(0f32, 1., (2, 5, 256), &Device::Cpu).unwrap();
    let w8 = std::collections::HashMap::from([("weight.qt".to_string(), qt), ("weight.scale_t".to_string(), st.clone())]);
    let w4 = std::collections::HashMap::from([("weight.q4t".to_string(), q4t), ("weight.scale_t".to_string(), st)]);
    for dtype in [DType::F32] {  // CPU candle has no bf16 matmul; bf16 is covered on CUDA below
        let a = QLinear::load(256, 96, false, VarBuilder::from_tensors(w8.clone(), dtype, &Device::Cpu), false).unwrap();
        let b = QLinear::load(256, 96, false, VarBuilder::from_tensors(w4.clone(), dtype, &Device::Cpu), false).unwrap();
        assert!(b.is_w4());
        let x = x.to_dtype(dtype).unwrap();
        assert_eq!(bits(&a.forward(&x).unwrap()), bits(&b.forward(&x).unwrap()));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn packed_4bit_kernel_is_bit_identical() {
    let dev = brain_rt::device::cuda(0).unwrap();
    for (rows, cols) in [(2048, 2048), (16384, 2048), (2048, 32768)] {
        let (qt, q4t, st) = random_w4(rows, cols);
        let (gq4t, gst) = (q4t.to_device(&dev).unwrap(), st.to_device(&dev).unwrap());
        let want = brain_rt::qlinear::dequant_t_bf16(&qt, &st).unwrap();
        assert_eq!(bits(&brain_rt::qlinear::dequant_w4t_bf16(&gq4t, &gst).unwrap()), bits(&want));
        let want16 = brain_rt::qlinear::dequant_t_f16(&qt.to_device(&dev).unwrap(), &gst).unwrap();
        assert_eq!(bits(&brain_rt::qlinear::dequant_w4t_f16(&gq4t, &gst).unwrap()), bits(&want16));
    }
}

#[test]
fn rotated_w8t_cat_and_packed_cpu_match_dequant_once() {
    let dev = Device::Cpu;
    let x = candle_core::Tensor::randn(0f32, 1.0, (2, 7, 256), &dev).unwrap();
    let mk_part = |out_dim: usize| {
        let rqt = candle_core::Tensor::rand(0f32, 255.99, (256, out_dim), &dev).unwrap().to_dtype(DType::U8).unwrap();
        let rst = candle_core::Tensor::rand(1e-4f32, 1e-2, (2, out_dim), &dev).unwrap();
        std::collections::HashMap::from([("weight.rqt".to_string(), rqt), ("weight.rscale_t".to_string(), rst)])
    };
    let (m_q, m_k, m_v) = (mk_part(128), mk_part(64), mk_part(64));

    let q_packed = QLinear::load(256, 128, false, VarBuilder::from_tensors(m_q.clone(), DType::F32, &dev), false).unwrap();
    let k_packed = QLinear::load(256, 64, false, VarBuilder::from_tensors(m_k.clone(), DType::F32, &dev), false).unwrap();
    let v_packed = QLinear::load(256, 64, false, VarBuilder::from_tensors(m_v.clone(), DType::F32, &dev), false).unwrap();

    let q_dense = QLinear::load(256, 128, false, VarBuilder::from_tensors(m_q, DType::F32, &dev), true).unwrap();
    let k_dense = QLinear::load(256, 64, false, VarBuilder::from_tensors(m_k, DType::F32, &dev), true).unwrap();
    let v_dense = QLinear::load(256, 64, false, VarBuilder::from_tensors(m_v, DType::F32, &dev), true).unwrap();

    // Packed W8T (per-call single-pass f32 dequant) is bit-identical to dequant_once Dense
    assert_eq!(bits(&q_packed.forward(&x).unwrap()), bits(&q_dense.forward(&x).unwrap()));

    // QLinear::cat on rotated W8T and rotated Dense matches individual projections
    let fused_w8t = QLinear::cat(&[&q_packed, &k_packed, &v_packed]).unwrap().expect("rotated W8T cat must succeed");
    let fused_dense = QLinear::cat(&[&q_dense, &k_dense, &v_dense]).unwrap().expect("rotated Dense cat must succeed");
    let expected = candle_core::Tensor::cat(&[&q_dense.forward(&x).unwrap(), &k_dense.forward(&x).unwrap(), &v_dense.forward(&x).unwrap()], 2).unwrap();

    assert_close_rel(&fused_w8t.forward(&x).unwrap(), &expected, 1e-5).unwrap();
    assert_close_rel(&fused_dense.forward(&x).unwrap(), &expected, 1e-5).unwrap();
}
