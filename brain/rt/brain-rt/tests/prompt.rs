use std::path::PathBuf;

use brain_rt::prompt::{build_prompt, discretize_state, normalize_state, PromptTokenizer, MAX_TOKENS};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    task: String,
    state: Vec<f64>,
    q01: Vec<f64>,
    q99: Vec<f64>,
    bins: Vec<i32>,
    prompt: String,
    ids: Vec<u32>,
    mask: Vec<bool>,
}

fn cases() -> Vec<Case> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contract/prompt_cases.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn bins_and_prompt_match_python() {
    for c in cases() {
        let bins = discretize_state(&normalize_state(&c.state, &c.q01, &c.q99));

        assert_eq!(bins, c.bins, "{}", c.name);
        assert_eq!(build_prompt(&c.task, &bins), c.prompt, "{}", c.name);
    }
}

#[test]
fn token_ids_match_python() {
    let Some(tok) = PromptTokenizer::from_default_dir().ok() else {
        eprintln!("skipped: run `make tokenizer`");
        return;
    };
    for c in cases() {
        let (ids, mask) = tok.encode(&c.prompt).unwrap();

        assert_eq!((ids.len(), mask.len()), (MAX_TOKENS, MAX_TOKENS), "{}", c.name);
        assert_eq!(ids, c.ids, "{}", c.name);
        assert_eq!(mask, c.mask, "{}", c.name);
    }
}

#[test]
fn missing_tokenizer_is_an_error() {
    assert!(PromptTokenizer::from_file(std::path::Path::new("/nonexistent/tokenizer.json")).is_err());
}

#[test]
fn prompt_tensors_build_model_inputs() {
    let Some(tok) = PromptTokenizer::from_default_dir().ok() else {
        eprintln!("skipped: run `make tokenizer`");
        return;
    };
    let c = cases().into_iter().find(|c| c.name == "basic").unwrap();

    let (ids, mask) = brain_rt::prompt::prompt_tensors(&tok, &c.task, &c.state, &c.q01, &c.q99).unwrap();

    assert_eq!(ids.dims(), &[1, MAX_TOKENS]);
    assert_eq!(ids.flatten_all().unwrap().to_vec1::<u32>().unwrap(), c.ids);
    let m: Vec<bool> = mask.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(|v| v > 0.5).collect();
    assert_eq!(m, c.mask);
}
