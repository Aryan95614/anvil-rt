use std::collections::HashMap;

use brain_rt::embedding::EmbeddingRows;
use candle_core::{DType, Device, Tensor};

#[test]
fn gathers_rows_without_loading_the_table() {
    let dir = std::env::temp_dir().join(format!("brain-rt-emb-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let table = Tensor::arange(0f32, 24., &Device::Cpu).unwrap().reshape((6, 4)).unwrap();
    for (name, dtype) in [("f32.safetensors", DType::F32), ("bf16.safetensors", DType::BF16)] {
        let tensors: HashMap<String, Tensor> =
            [("emb.weight".to_string(), table.to_dtype(dtype).unwrap()), ("other".to_string(), table.clone())].into();
        candle_core::safetensors::save(&tensors, dir.join(name)).unwrap();
        let rows = EmbeddingRows::open(&dir.join(name), "emb.weight").unwrap();
        let ids = Tensor::new(&[5u32, 0, 5, 2], &Device::Cpu).unwrap();

        let got = rows.gather(&ids).unwrap();

        let want = table.index_select(&ids, 0).unwrap();
        assert_eq!(got.dims(), &[4, 4]);
        assert_eq!(got.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap(), want.to_vec2::<f32>().unwrap(), "{name}");
        assert!(rows.gather(&Tensor::new(&[6u32], &Device::Cpu).unwrap()).is_err(), "out-of-range id must error");
    }
    std::fs::remove_dir_all(&dir).ok();
}
