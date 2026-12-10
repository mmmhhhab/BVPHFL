#![cfg(feature = "onnx_support")]

use halo2_proofs::dev::MockProver;
use halo2curves::bn256::Fr as Fp;
use proxyzk::{
    circuits::proofs::inference_enhanced::{poseidon_hash_outputs, InferenceEnhancedCircuit},
    fixtures::inference::{generate_simple_fixture, InferenceFixtureArtifacts},
    utils::{
        inference_witness::{InferenceWitness, StageChunk, MODEL_INPUT_ANCHOR},
        lookup::SoftmaxTable,
    },
};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn create_fixture_dir(tag: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "proxyzk_inference_fixture_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn generate_fixture(tag: &str) -> InferenceFixtureArtifacts {
    let dir = create_fixture_dir(tag);
    generate_simple_fixture(&dir).expect("generate fixture")
}

#[test]
fn inference_witness_parses_fixture() {
    // Keep fixture scale consistent with circuit constants for this test binary.
    std::env::set_var("PROXYZK_QUANT_SCALE", "1");
    let artifacts = generate_fixture("parse");
    let (witness, proxy_layers) = InferenceWitness::from_paths(
        artifacts.model.as_path(),
        artifacts.witness.as_path(),
        None,
        Some(artifacts.lookup_meta.clone()),
    )
    .expect("parse witness");

    assert_eq!(proxy_layers.len(), 2);
    assert_eq!(witness.linear_layers.len(), 1);
    assert_eq!(witness.softmax_layers.len(), 1);
    assert!(witness.relu_layers.is_empty());
    assert_eq!(
        witness.linear_layers[0].source_layer.as_deref(),
        Some(MODEL_INPUT_ANCHOR)
    );
    assert_eq!(
        witness.softmax_layers[0].source_layer.as_deref(),
        Some("fc1")
    );
}

#[test]
fn inference_mock_prover_runs_on_fixture() {
    // Keep fixture scale consistent with circuit constants for this test binary.
    std::env::set_var("PROXYZK_QUANT_SCALE", "1");
    let artifacts = generate_fixture("mock");
    let (witness, _) = InferenceWitness::from_paths(
        artifacts.model.as_path(),
        artifacts.witness.as_path(),
        None,
        Some(artifacts.lookup_meta.clone()),
    )
    .expect("parse witness");

    let softmax_table =
        SoftmaxTable::from_file(&artifacts.softmax_table).expect("load softmax table");
    let stage_chunk = StageChunk {
        stage_index: 0,
        layer_start: 0,
        layer_end: witness.layers.len(),
        patch_index: None,
        patch_row: None,
        patch_col: None,
        patch_region: None,
        witness_name: None,
        tile: None,
        tile_plan: None,
    };
    let stage_witness = witness
        .build_stage_witness(&stage_chunk)
        .expect("build stage witness");
    let circuit = InferenceEnhancedCircuit::new(stage_witness.clone(), None, Some(softmax_table));
    let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
    let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);
    let public_inputs = vec![
        stage_witness.model_output.clone(),
        vec![stage_output_hash],
        vec![stage_output_hash],
        vec![stage_input_hash],
    ];

    let prover = MockProver::run(9, &circuit, public_inputs).expect("mock prover");
    assert_eq!(prover.verify(), Ok(()));
}
