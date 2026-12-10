#![cfg(feature = "onnx_support")]

use halo2_proofs::dev::MockProver;
use halo2curves::bn256::Fr as Fp;
use proxyzk::{
    circuits::proofs::inference_enhanced::{poseidon_hash_outputs, InferenceEnhancedCircuit},
    utils::{
        forward::{ConvLayerData, LayerStateData},
        inference_witness::{InferenceWitness, StageChunk, MODEL_INPUT_ANCHOR},
    },
};
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::HashMap;

fn fp_vec(values: &[u64]) -> Vec<Fp> {
    values.iter().map(|&v| Fp::from(v)).collect()
}

#[test]
fn inference_conv_fast_path_mock_prover_runs() {
    std::env::set_var("PROXYZK_CONV_FAST_PATH", "1");
    std::env::set_var("PROXYZK_CONV_INTEGER_MODE", "1");
    std::env::set_var("PROXYZK_CONV_QUANT_SCALE", "1");
    std::env::set_var("PROXYZK_QUANT_SCALE", "1");

    let layer_name = "conv1".to_string();
    let input_shape = vec![1, 1, 2, 2];
    let output_shape = vec![1, 1, 2, 2];
    let input_fp = fp_vec(&[1, 2, 3, 4]);
    let output_fp = fp_vec(&[10, 11, 12, 13]);

    let mut layer_state = LayerStateData::new(
        layer_name.clone(),
        "Conv2d".into(),
        input_shape.clone(),
        output_shape.clone(),
        input_fp.clone(),
        output_fp.clone(),
        vec![1i64, 2, 3, 4],
        vec![10i64, 11, 12, 13],
        JsonMap::<String, JsonValue>::new(),
        HashMap::new(),
        Vec::new(),
    );

    let conv_layer = ConvLayerData {
        name: layer_name.clone(),
        raw_input: vec![1i64, 2, 3, 4],
        raw_output: vec![10i64, 11, 12, 13],
        input_fp: input_fp.clone(),
        output_fp: output_fp.clone(),
        // No dot/im2col payload: fast path must not require them.
        dot_fp: Vec::new(),
        dot_raw: Vec::new(),
        poseidon_inputs: None,
        weights: vec![Fp::from(1)],
        bias: vec![Fp::zero()],
        in_channels: 1,
        out_channels: 1,
        groups: 1,
        kernel: (1, 1),
        stride: (1, 1),
        padding: (0, 0, 0, 0),
        input_shape: input_shape.clone(),
        output_shape: output_shape.clone(),
        source_layer: Some(MODEL_INPUT_ANCHOR.to_string()),
        tile_row_offset: None,
        tile_col_offset: None,
        tile_row_range: None,
        tile_col_range: None,
        tile_input_shape: None,
        tile_input_row_offset: None,
        tile_input_col_offset: None,
        tile_im2col: None,
        conv_dot_only: false,
    };

    let mut witness = InferenceWitness::empty();
    witness.layers = vec![layer_state];
    witness.model_input = input_fp.clone();
    witness.model_output = output_fp.clone();
    witness.conv_layers = vec![conv_layer];
    witness.quant_scale = 1;

    let chunk = StageChunk {
        stage_index: 0,
        layer_start: 0,
        layer_end: 1,
        patch_index: None,
        patch_row: None,
        patch_col: None,
        patch_region: None,
        witness_name: None,
        tile: None,
        tile_plan: None,
    };

    let stage_witness = witness
        .build_stage_witness(&chunk)
        .expect("stage witness build");
    let circuit = InferenceEnhancedCircuit::new(stage_witness.clone(), None, None);
    let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
    let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);
    let public_inputs = vec![
        stage_witness.model_output.clone(),
        vec![stage_output_hash],
        vec![stage_output_hash],
        vec![stage_input_hash],
    ];

    let prover = MockProver::run(10, &circuit, public_inputs).expect("mock prover");
    assert_eq!(prover.verify(), Ok(()));
}
