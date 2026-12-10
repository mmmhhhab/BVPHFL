//! Data structures for JSON witness files produced by `trainer.py`.
//! These structs provide a typed view for Halo2 circuits / loaders.

use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};

#[derive(Debug, Deserialize, Default, Clone)]
pub struct WitnessTileSlice {
    #[serde(default)]
    pub batch: Vec<usize>,
    #[serde(default)]
    pub channel: Vec<usize>,
    #[serde(default)]
    pub row: Vec<usize>,
    #[serde(default)]
    pub col: Vec<usize>,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct WitnessTileOutput {
    #[serde(default)]
    pub tile_index: Option<usize>,
    #[serde(default)]
    pub tile_id: Option<String>,
    #[serde(default)]
    pub grid_row: Option<usize>,
    #[serde(default)]
    pub grid_col: Option<usize>,
    #[serde(default)]
    pub row_range: Vec<usize>,
    #[serde(default)]
    pub col_range: Vec<usize>,
    #[serde(default)]
    pub tile_shape: Vec<usize>,
    #[serde(default)]
    pub output: Vec<i64>,
    #[serde(default)]
    pub raw_output: Vec<f64>,
    #[serde(default)]
    pub selected_indices: Vec<usize>,
    #[serde(default)]
    pub slice: Option<WitnessTileSlice>,
}

/// Quantised training witness (round_{r}_client_{k}_training_witness.json).
#[derive(Debug, Deserialize)]
pub struct TrainingWitness {
    pub version: u32,
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
    pub precision_bits: u32,
    pub weights_before: Vec<i64>,
    pub weights_after: Vec<i64>,
    pub gradients: Vec<i64>,
    pub learning_rate: i64,
    #[serde(default)]
    pub layer_params: Vec<LayerParam>,
    #[serde(default)]
    pub activations_final: Vec<i64>,
    #[serde(default)]
    pub softmax_outputs: SoftmaxOutputs,
    #[serde(default)]
    pub labels: LabelInfo,
    #[serde(default)]
    pub mse_loss: LossInfo,
    #[serde(default)]
    pub kl_loss: LossInfo,
    #[serde(default)]
    pub ce_loss: CrossEntropyLossInfo,
    #[serde(default)]
    pub scales: WitnessScales,
    #[serde(default)]
    pub layer_states: Vec<LayerState>,
    #[serde(default)]
    pub backward: Option<BackwardWitness>,
    #[serde(default)]
    pub round_trace: Option<RoundTraceWitness>,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct BatchMetaWitness {
    #[serde(default)]
    pub batch_id: u64,
    #[serde(default)]
    pub sample_count: Option<u64>,
    #[serde(default)]
    pub data_digest_hex: Option<String>,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct TrainingStepWitness {
    #[serde(default)]
    pub step_idx: u64,
    #[serde(default)]
    pub batch: Option<BatchMetaWitness>,
    #[serde(default)]
    pub weights_before_digest_hex: String,
    #[serde(default)]
    pub gradients_digest_hex: String,
    #[serde(default)]
    pub optimizer_state_digest_hex: Option<String>,
    #[serde(default)]
    pub optimizer_kind: Option<String>,
    #[serde(default)]
    pub momentum_prev_digest_hex: Option<String>,
    #[serde(default)]
    pub momentum_next_digest_hex: Option<String>,
    #[serde(default)]
    pub variance_prev_digest_hex: Option<String>,
    #[serde(default)]
    pub variance_next_digest_hex: Option<String>,
    #[serde(default)]
    pub grad_norm: Option<f64>,
    #[serde(default)]
    pub clipped_grad_norm: Option<f64>,
    #[serde(default)]
    pub noise_norm: Option<f64>,
    #[serde(default)]
    pub noisy_grad_norm: Option<f64>,
    #[serde(default)]
    pub clip_bound: Option<f64>,
    #[serde(default)]
    pub epsilon_step: Option<f64>,
    #[serde(default)]
    pub delta_step: Option<f64>,
    #[serde(default)]
    pub epsilon_accum: Option<f64>,
    #[serde(default)]
    pub delta_accum: Option<f64>,
    #[serde(default)]
    pub weights_after_digest_hex: String,
    #[serde(default)]
    pub transition_commitment_hex: Option<String>,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct RoundTraceWitness {
    #[serde(default)]
    pub round_idx: Option<u64>,
    #[serde(default)]
    pub source_round: Option<u64>,
    #[serde(default)]
    pub freshness_timestamp_unix: Option<u64>,
    #[serde(default)]
    pub freshness_ttl_secs: Option<u64>,
    #[serde(default)]
    pub max_staleness_rounds: Option<u64>,
    #[serde(default)]
    pub epsilon_total: Option<f64>,
    #[serde(default)]
    pub delta_total: Option<f64>,
    #[serde(default)]
    pub steps: Vec<TrainingStepWitness>,
    #[serde(default)]
    pub root_commitment_hex: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
pub struct SoftmaxOutputs {
    #[serde(default)]
    pub student: Vec<i64>,
    #[serde(default)]
    pub teacher: Vec<i64>,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default)]
    pub log_student: Vec<i64>,
    #[serde(default)]
    pub log_teacher: Vec<i64>,
    #[serde(default)]
    pub log_scale: Option<i64>,
    #[serde(default)]
    pub batch_size: Option<usize>,
    #[serde(default)]
    pub num_classes: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
pub struct LabelInfo {
    #[serde(default)]
    pub raw: Vec<i64>,
    #[serde(default)]
    pub quantized: Vec<i64>,
}

#[derive(Debug, Deserialize, Default)]
pub struct LossInfo {
    #[serde(default)]
    pub scaled: i64,
    #[serde(default)]
    pub float: f64,
}

#[derive(Debug, Deserialize, Default)]
pub struct CrossEntropyLogProbInfo {
    #[serde(default)]
    pub float: f64,
    #[serde(default)]
    pub scaled: i64,
}

#[derive(Debug, Deserialize, Default)]
pub struct CrossEntropyLossInfo {
    #[serde(default)]
    pub scaled: i64,
    #[serde(default)]
    pub float: f64,
    #[serde(default)]
    pub label_index: i64,
    #[serde(default)]
    pub log_prob_at_label: CrossEntropyLogProbInfo,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct BackwardWitness {
    #[serde(default = "default_backward_version")]
    pub version: u32,
    #[serde(default = "default_backward_loss")]
    pub loss: String,
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
    #[serde(default)]
    pub output_student: Vec<i64>,
    #[serde(default)]
    pub output_teacher: Vec<i64>,
    #[serde(default)]
    pub delta_output: Vec<i64>,
    #[serde(default)]
    pub layers: Vec<BackwardLayer>,
    #[serde(default)]
    pub grad_layout: Vec<GradientLayoutEntry>,
    #[serde(default)]
    pub bind_to_flat_gradients: bool,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct BackwardLayer {
    #[serde(default)]
    pub name: String,
    #[serde(rename = "type", default)]
    pub layer_type: String,
    #[serde(default)]
    pub in_dim: usize,
    #[serde(default)]
    pub out_dim: usize,
    #[serde(default)]
    pub a_prev: Vec<i64>,
    #[serde(default)]
    pub delta_out: Vec<i64>,
    #[serde(default)]
    pub grad_w: Vec<i64>,
    #[serde(default)]
    pub grad_b: Vec<i64>,
    #[serde(default)]
    pub delta_prev: Vec<i64>,
    #[serde(default)]
    pub relu_mask: Vec<i64>,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct GradientLayoutEntry {
    #[serde(default)]
    pub param: String,
    #[serde(default)]
    pub start: usize,
    #[serde(default)]
    pub len: usize,
}

#[derive(Debug, Deserialize, Default)]
pub struct WitnessScales {
    #[serde(default)]
    pub weights: i64,
    #[serde(default)]
    pub activations: i64,
    #[serde(default)]
    pub softmax: i64,
    #[serde(default)]
    pub loss: i64,
    #[serde(default)]
    pub log: i64,
}

#[derive(Debug, Deserialize, Default)]
pub struct LayerState {
    pub name: String,
    #[serde(rename = "type")]
    pub layer_type: String,
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
    #[serde(default)]
    pub input_shape: Vec<usize>,
    #[serde(default)]
    pub output_shape: Vec<usize>,
    #[serde(default)]
    pub input: Vec<i64>,
    #[serde(default)]
    pub output: Vec<i64>,
    #[serde(default)]
    pub raw_input: Vec<i64>,
    #[serde(default)]
    pub raw_output: Vec<i64>,
    #[serde(default)]
    pub selected_indices: Vec<usize>,
    #[serde(default)]
    pub attrs: JsonMap<String, JsonValue>,
    #[serde(default)]
    pub tile_outputs: Vec<WitnessTileOutput>,
}

#[derive(Debug, Deserialize)]
pub struct LayerParam {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<i64>,
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
}

/// Quantisation metadata (round_{r}_client_{k}_quant_meta.json).
#[derive(Debug, Deserialize)]
pub struct QuantMeta {
    pub version: u32,
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
    pub scales: std::collections::HashMap<String, QuantScale>,
    pub tensors: std::collections::HashMap<String, QuantTensorMeta>,
}

#[derive(Debug, Deserialize)]
pub struct QuantScale {
    pub scale: i64,
    pub range: [i64; 2],
    #[serde(default)]
    pub precision_bits: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct QuantTensorMeta {
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
    pub length: usize,
    #[serde(default)]
    pub min: Option<i64>,
    #[serde(default)]
    pub max: Option<i64>,
    #[serde(default)]
    pub saturated: Option<i64>,
}

/// ReLU/Softmax lookup metadata (round_{r}_client_{k}_relu_table.json).
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct LookupTableMeta {
    pub version: u32,
    pub scale: i64,
    pub min_input: i64,
    pub max_input: i64,
    #[serde(default)]
    pub softmax_lookup: Option<SoftmaxLookupMeta>,
    #[serde(default)]
    pub log_lookup: Option<LogLookupMeta>,
    #[serde(default)]
    pub relu_lut: Option<String>,
    #[serde(default)]
    pub softmax_lut: Option<String>,
    #[serde(default)]
    pub log_lut: Option<String>,
    #[serde(default)]
    pub lut_sources: Option<std::collections::HashMap<String, String>>,
    #[serde(default)]
    pub relu_layer_ranges: Option<Vec<ReluLayerRangeMeta>>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct SoftmaxLookupMeta {
    pub input_scale: i64,
    pub exp_scale: i64,
    pub precision_bits: u32,
    pub range: [i64; 2],
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ReluLayerRangeMeta {
    pub layer: String,
    pub min: i64,
    pub max: i64,
    pub range_count: usize,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct LogLookupMeta {
    pub min_input: i64,
    pub max_input: i64,
    pub input_scale: i64,
    pub log_scale: i64,
}

fn default_scale_tag() -> String {
    "default".to_owned()
}

fn default_temperature() -> f64 {
    1.0
}

fn default_backward_version() -> u32 {
    1
}

fn default_backward_loss() -> String {
    "mse_logits".to_owned()
}
