#![cfg(feature = "onnx_support")]

use halo2curves::bn256::Fr as Fp;
use proxyzk::utils::{
    forward::{ConvLayerData, LayerStateData, LayerTileData},
    inference_witness::{InferenceWitness, StageChunk, StageTileBinding, MODEL_INPUT_ANCHOR},
};
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::HashMap;

fn fp_vec(values: &[u64]) -> Vec<Fp> {
    values.iter().map(|&v| Fp::from(v)).collect()
}

#[test]
fn stage_witness_tile_dot_metadata_survives_binding() {
    let layer_name = "conv1".to_string();
    let input_shape = vec![1, 1, 2, 2];
    let output_shape = vec![1, 1, 2, 2];
    let input_fp = fp_vec(&[1, 2, 3, 4]);
    let output_fp = fp_vec(&[10, 11, 12, 13]);
    let dot_fp = fp_vec(&[101, 102, 103, 104]);
    let dot_raw = vec![101i64, 102, 103, 104];
    let poseidon_inputs = fp_vec(&[777, 888]);

    let tile = LayerTileData {
        tile_id: Some("conv1_tile".into()),
        tile_index: Some(0),
        grid_row: Some(0),
        grid_col: Some(0),
        row_range: Some([0, 2]),
        col_range: Some([0, 2]),
        tile_shape: output_shape.clone(),
        tile_input_shape: Some(input_shape.clone()),
        input_row_offset: Some(0),
        input_col_offset: Some(0),
        output_fp: output_fp.clone(),
        raw_input: vec![1i64, 2, 3, 4],
        raw_output: vec![10i64, 11, 12, 13],
        dot_fp: dot_fp.clone(),
        dot_raw: dot_raw.clone(),
        poseidon_inputs: Some(poseidon_inputs.clone()),
        selected_indices: Vec::new(),
        slice: None,
        im2col: None,
    };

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
    layer_state.tile_outputs = vec![tile.clone()];

    let conv_layer = ConvLayerData {
        name: layer_name.clone(),
        raw_input: vec![1i64, 2, 3, 4],
        raw_output: vec![10i64, 11, 12, 13],
        input_fp: input_fp.clone(),
        output_fp: output_fp.clone(),
        dot_fp: tile.dot_fp.clone(),
        dot_raw: tile.dot_raw.clone(),
        poseidon_inputs: tile.poseidon_inputs.clone(),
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
        conv_dot_only: true,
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
        tile: Some(StageTileBinding {
            layer_name: Some(layer_name.clone()),
            row_slice: Some([0, 1]),
            col_slice: Some([1, 2]),
            ..StageTileBinding::default()
        }),
        tile_plan: None,
    };

    let stage_witness = witness
        .build_stage_witness(&chunk)
        .expect("stage witness build");

    assert_eq!(stage_witness.conv_layers.len(), 1);
    let conv = &stage_witness.conv_layers[0];
    assert_eq!(conv.dot_fp.len(), 1);
    assert_eq!(conv.dot_fp[0], dot_fp[1]);
    assert_eq!(conv.dot_raw, vec![dot_raw[1]]);
    assert_eq!(conv.poseidon_inputs.as_ref(), Some(&poseidon_inputs));

    let stage_layer = &stage_witness.layers[0];
    assert_eq!(stage_layer.tile_outputs.len(), 1);
    assert_eq!(stage_layer.tile_outputs[0].dot_fp.len(), 1);
    assert_eq!(stage_layer.tile_outputs[0].dot_fp[0], dot_fp[1]);
}
