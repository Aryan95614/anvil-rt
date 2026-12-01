use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use brain_rt::config::Pi05Config;
use brain_rt::weights::{default_checkpoint_dir, resolve_home_dir, Inventory, Weights};
use candle_core::{DType, Device, Tensor};

fn inventory_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/pi05_inventory.json")
}

#[test]
fn base_config_is_pi05() {
    let c = Pi05Config::base();
    assert_eq!((c.vlm.width, c.vlm.depth, c.vlm.mlp, c.vlm.heads, c.vlm.kv_heads, c.vlm.head_dim), (2048, 18, 16384, 8, 1, 256));
    assert_eq!((c.expert.width, c.expert.depth, c.expert.mlp, c.expert.heads, c.expert.kv_heads, c.expert.head_dim), (1024, 18, 4096, 8, 1, 256));
    assert!(!c.vlm.adarms && c.expert.adarms);
    assert_eq!((c.chunk, c.max_state_dim, c.max_action_dim, c.steps, c.image_size, c.max_tokens), (50, 32, 32, 10, 224, 200));
}

#[test]
fn inventory_matches_checkpoint() {
    let Some(dir) = default_checkpoint_dir() else {
        eprintln!("skipped: lerobot/pi05_base not downloaded");
        return;
    };
    let inv = Inventory::load(&inventory_path()).unwrap();

    let problems = Weights::open(&dir).unwrap().check(&inv);

    assert!(problems.is_empty(), "{problems:?}");
}

fn tiny_checkpoint(dir: &std::path::Path) {
    let t = |s: &[usize]| Tensor::zeros(s, DType::F32, &Device::Cpu).unwrap();
    let tensors: HashMap<String, Tensor> =
        [("a.weight".to_string(), t(&[2, 3])), ("b.weight".to_string(), t(&[4]))].into_iter().collect();
    candle_core::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
    std::fs::write(
        dir.join("inventory.json"),
        r#"{"tensors": {"a.weight": {"shape": [2, 3], "dtype": "F32"},
                        "b.weight": {"shape": [5], "dtype": "F32"},
                        "c.weight": {"shape": [1], "dtype": "F32"}},
            "total_params": 12}"#,
    )
    .unwrap();
}

#[test]
fn inventory_reports_missing() {
    let dir = std::env::temp_dir().join(format!("brain-rt-inv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    tiny_checkpoint(&dir);
    let inv = Inventory::load(&dir.join("inventory.json")).unwrap();

    let mut problems = Weights::open(&dir).unwrap().check(&inv);
    problems.sort();

    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems[0].contains("b.weight") && problems[0].contains("[5]") && problems[0].contains("[4]"));
    assert!(problems[1].contains("c.weight") && problems[1].contains("missing"));

    let out = Command::new(env!("CARGO_BIN_EXE_brain-rt"))
        .args(["inspect", dir.to_str().unwrap(), "--inventory", dir.join("inventory.json").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).contains("c.weight"));
}

#[test]
fn open_rejects_non_safetensors_without_panicking() {
    let dir = std::env::temp_dir().join(format!("brain-rt-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = u64::MAX.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"not json at all");
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();

    let err = Weights::open(&dir).err().expect("garbage must be an error").to_string();

    assert!(err.contains("not a safetensors file"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn read_backend_loads_like_mmap_and_checks_shapes() {
    let dir = std::env::temp_dir().join(format!("brain-rt-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = Tensor::arange(0f32, 6., &Device::Cpu).unwrap().reshape((2, 3)).unwrap();
    let q = Tensor::new(&[1u8, 128, 255], &Device::Cpu).unwrap();
    let tensors: HashMap<String, Tensor> = [("a.weight".to_string(), a.clone()), ("a.weight.q".to_string(), q.clone())].into();
    candle_core::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
    let vb = Weights::open(&dir).unwrap().var_builder(DType::F32, &Device::Cpu).unwrap();

    let got = vb.pp("a").get((2, 3), "weight").unwrap();
    let got_q = vb.pp("a").get_with_hints_dtype(3, "weight.q", candle_nn::Init::Const(0.), DType::U8).unwrap();

    assert_eq!(got.to_vec2::<f32>().unwrap(), a.to_vec2::<f32>().unwrap());
    assert_eq!(got_q.to_vec1::<u8>().unwrap(), vec![1, 128, 255]);
    assert!(vb.contains_tensor("a.weight") && !vb.contains_tensor("b.weight"));
    let err = vb.pp("a").get((3, 2), "weight").err().unwrap().to_string();
    assert!(err.contains("[2, 3]") && err.contains("[3, 2]"), "{err}");
    assert!(vb.pp("b").get(1, "weight").is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn read_backend_rejects_inverted_and_out_of_bounds_safetensors_offsets_without_oom() {
    let dir = std::env::temp_dir().join(format!("brain-rt-bounds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let header = br#"{"inv":{"dtype":"F32","shape":[1],"data_offsets":[16,4]},"oob":{"dtype":"F32","shape":[1],"data_offsets":[0,999999999]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0u8; 32]);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();

    let vb = Weights::open(&dir).unwrap().var_builder(DType::F32, &Device::Cpu).unwrap();
    let err_inv = vb.get(1, "inv").err().expect("from > to must error").to_string();
    assert!(err_inv.contains("from > to"), "got: {err_inv}");

    let err_oob = vb.get(1, "oob").err().expect("to > file_len must error").to_string();
    assert!(err_oob.contains("exceed file length"), "got: {err_oob}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn windows_prefers_userprofile_while_unix_prefers_home() {
    use std::ffi::OsStr;
    assert_eq!(
        resolve_home_dir(true, Some(OsStr::new("/msys/home")), Some(OsStr::new("C:\\Users\\demo"))),
        Some(PathBuf::from("C:\\Users\\demo"))
    );
    assert_eq!(
        resolve_home_dir(false, Some(OsStr::new("/home/demo")), Some(OsStr::new("C:\\Users\\demo"))),
        Some(PathBuf::from("/home/demo"))
    );
    assert_eq!(resolve_home_dir(true, Some(OsStr::new("C:\\Fallback")), Some(OsStr::new(""))), Some(PathBuf::from("C:\\Fallback")));
}
