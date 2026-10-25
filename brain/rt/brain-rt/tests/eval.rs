use brain_rt::eval::compare;
use candle_core::{Device, Tensor};

fn t(v: f32) -> Tensor {
    Tensor::full(v, (1, 50, 32), &Device::Cpu).unwrap()
}

#[test]
fn compare_reports_errors_and_bars() {
    // Stock f32 for 3 seeds: 0, 1, 3 -> pairwise spread |0-1|, |0-3|, |1-3| = 1, 3, 2 -> mean 2, max 3.
    let stock = [t(0.0), t(1.0), t(3.0)];
    let ours = [t(0.01), t(1.0), t(3.02)];
    let bf16 = [t(0.1), t(1.1), t(3.1)];

    let c = compare(&ours, &stock, Some(&bf16), 7).unwrap();

    assert!((c.ours_mean - 0.01).abs() < 1e-6, "{}", c.ours_mean); // mean over seeds of per-seed mean |ours-stock|
    assert!((c.ours_max - 0.02).abs() < 1e-6);
    assert!((c.bf16_mean.unwrap() - 0.1).abs() < 1e-6);
    assert!((c.spread_mean - 2.0).abs() < 1e-6 && (c.spread_max - 3.0).abs() < 1e-6);
}

#[test]
fn compare_uses_only_the_first_action_dims() {
    let stock = [t(0.0), t(0.0)];
    let mut v = vec![0f32; 50 * 32];
    v[31] = 5.0; // a padded dimension beyond the 7 real ones
    let ours = [Tensor::from_vec(v.clone(), (1, 50, 32), &Device::Cpu).unwrap(), Tensor::from_vec(v, (1, 50, 32), &Device::Cpu).unwrap()];

    assert_eq!(compare(&ours, &stock, None, 7).unwrap().ours_max, 0.0);
}
