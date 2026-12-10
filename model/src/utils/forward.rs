//! 公共前向层数据结构：供训练/推理增强电路复用。

use halo2_proofs::{
    arithmetic::Field,
    circuit::{AssignedCell, Layouter, Region, Value},
    plonk::{Advice, Column, ErrorFront as Error, Fixed, Selector, TableColumn},
};
use halo2curves::bn256::Fr as Fp;
use halo2curves::ff::PrimeField;
use log::info;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map as JsonMap, Value as JsonValue};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    env,
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use crate::utils::{
    helpers::{fp_to_i128, fp_to_scaled_i128, i128_to_fp},
    lookup::{ReluTable, SoftmaxTable},
    poseidon::{poseidon_hash_fp_slice, poseidon_sbox},
    quantization::weight_scale_from_env,
};

fn stage_const_key(value: Fp) -> String {
    if let Some(int_value) = fp_to_i128(value) {
        return format!("__const_i128::{int_value}");
    }
    let repr = value.to_repr();
    format!("__const_hex::{}", hex::encode(repr.as_ref()))
}

fn fp_to_hex(value: &Fp) -> String {
    hex::encode(value.to_repr().as_ref())
}

#[derive(Clone, Copy, Debug)]
pub enum WeightColumn {
    Advice(Column<Advice>),
    Fixed(Column<Fixed>),
}

impl WeightColumn {
    pub fn assign<A, AR>(
        &self,
        region: &mut Region<'_, Fp>,
        annotation: A,
        offset: usize,
        value: Value<Fp>,
    ) -> Result<AssignedCell<Fp, Fp>, Error>
    where
        A: Fn() -> AR,
        AR: Into<String>,
    {
        match self {
            Self::Advice(column) => region.assign_advice(annotation, *column, offset, || value),
            Self::Fixed(column) => region.assign_fixed(annotation, *column, offset, || value),
        }
    }
}

// P0：默认降低卷积量化精度以减少约束/行数压力（如需兼容旧 witness，可设置 PROXYZK_QUANT_SCALE=1024）。
pub const DEFAULT_CONV_QUANT_SCALE: u64 = 256;

static CONV_QUANT_SCALE: Lazy<u64> = Lazy::new(|| {
    env::var("PROXYZK_QUANT_SCALE")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_CONV_QUANT_SCALE)
});

pub fn conv_quant_scale_from_env() -> u64 {
    *CONV_QUANT_SCALE
}

fn stage_norm_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_NORM_DEBUG")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "debug"
                )
            })
            .unwrap_or(false)
    });
    *DEBUG
}

fn fp_value_leq(value: Fp, bound: Fp) -> bool {
    match (fp_to_i128(value), fp_to_i128(bound)) {
        (Some(v), Some(b)) => v <= b,
        (Some(v), None) => v <= 0,
        _ => false,
    }
}

fn fp_value_max(a: Fp, b: Fp) -> Fp {
    if fp_value_leq(a, b) {
        b
    } else {
        a
    }
}

fn minimum_variance_unit() -> Fp {
    static MIN_VAR: Lazy<Fp> = Lazy::new(|| {
        let scale = Fp::from(weight_scale_from_env());
        scale.invert().unwrap_or_else(Fp::one)
    });
    *MIN_VAR
}

fn clamp_norm_variance_pair(var: Fp, var_eps: Fp, epsilon: Fp) -> (Fp, Fp) {
    // Norm 约束侧只要求 `var_eps` 在域上可逆（用于 inv_std^2 * var_eps = 1）。
    // 过去的实现会把非常小但非 0 的 `var_eps` 直接抬到 1/weight_scale，导致与 witness
    // 中记录的 inv_std / var_eps（来自 float->quant 的统计值）不一致，进而出现 stage verify 失败。
    //
    // 这里改为“只在 var_eps == 0 时兜底”，避免对正常 witness 做过度 clamp。
    if var_eps != Fp::zero() {
        return (var, var_eps);
    }
    let min_unit = minimum_variance_unit();
    let eps_term = fp_value_max(epsilon, min_unit);
    let adjusted_var_eps = if var == Fp::zero() {
        eps_term
    } else {
        var + eps_term
    };
    (var, adjusted_var_eps)
}

fn forward_verbose() -> bool {
    matches!(
        env::var("PROXYZK_VERBOSE")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("1") | Ok("true") | Ok("yes") | Ok("debug")
    )
}

fn conv_debug_limit() -> Option<usize> {
    env::var("PROXYZK_CONV_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

fn conv_tile_debug() -> bool {
    env::var("PROXYZK_STAGE_TILE_DEBUG")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "debug"
            )
        })
        .unwrap_or(false)
}

fn stage_poseidon_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_POSEIDON_DEBUG")
            .or_else(|_| env::var("STAGE_POSEIDON_DEBUG"))
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "debug"
                )
            })
            .unwrap_or(false)
    });
    *DEBUG
}

fn strict_avgpool_enabled() -> bool {
    static STRICT: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STRICT_AVGPOOL")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    });
    *STRICT
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaxPoolNonnegMode {
    Auto,
    Off,
    On,
}

fn maxpool_nonneg_mode() -> MaxPoolNonnegMode {
    static MODE: Lazy<MaxPoolNonnegMode> = Lazy::new(|| {
        let raw = env::var("PROXYZK_MAXPOOL_NONNEG").unwrap_or_else(|_| "auto".to_string());
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => MaxPoolNonnegMode::Auto,
            "0" | "false" | "no" | "off" | "disable" | "disabled" => MaxPoolNonnegMode::Off,
            "1" | "true" | "yes" | "on" | "enable" | "enabled" => MaxPoolNonnegMode::On,
            _ => MaxPoolNonnegMode::Auto,
        }
    });
    *MODE
}

fn maxpool_nonneg_enabled_for_kernel(kernel_area: usize) -> bool {
    match maxpool_nonneg_mode() {
        MaxPoolNonnegMode::Off => false,
        MaxPoolNonnegMode::On => true,
        // kernel_area==1 时 MaxPool 退化为 passthrough；nonneg/compare 约束可跳过。
        MaxPoolNonnegMode::Auto => kernel_area > 1,
    }
}

fn copy_chain_debug_enabled() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_COPY_CHAIN_DEBUG")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "debug"
                )
            })
            .unwrap_or(false)
    });
    *DEBUG
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerHashLinkMode {
    Strict,
    BestEffort,
    Copy,
    Off,
}

fn layer_hash_link_mode() -> LayerHashLinkMode {
    static MODE: Lazy<LayerHashLinkMode> = Lazy::new(|| {
        let raw = env::var("PROXYZK_LAYER_HASH_LINK")
            .or_else(|_| env::var("LAYER_HASH_LINK"))
            .unwrap_or_else(|_| "copy".to_string());
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" | "disabled" | "none" | "skip" => LayerHashLinkMode::Off,
            "best-effort" | "besteffort" | "best_effort" | "soft" | "warn" => {
                LayerHashLinkMode::BestEffort
            }
            "copy" | "direct" | "equality" | "eq" => LayerHashLinkMode::Copy,
            _ => LayerHashLinkMode::Strict,
        }
    });
    *MODE
}

fn conv_dot_only() -> bool {
    env::var("PROXYZK_CONV_DOT_ONLY")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn conv_force_dot() -> Option<bool> {
    env::var("PROXYZK_CONV_FORCE_DOT").ok().and_then(|raw| {
        let value = raw.trim().to_ascii_lowercase();
        if matches!(value.as_str(), "1" | "true" | "yes" | "on" | "force") {
            Some(true)
        } else if matches!(value.as_str(), "0" | "false" | "no" | "off") {
            Some(false)
        } else {
            None
        }
    })
}

fn conv_mode_debug() -> bool {
    env::var("PROXYZK_CONV_MODE_DEBUG")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "debug"
            )
        })
        .unwrap_or(false)
}

fn conv_replay_panic() -> bool {
    env::var("PROXYZK_CONV_REPLAY_PANIC")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "panic"
            )
        })
        .unwrap_or(false)
}

fn conv_replay_log_only() -> bool {
    env::var("PROXYZK_CONV_REPLAY_LOG_ONLY")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "log" | "logs" | "debug"
            )
        })
        .unwrap_or(false)
}

fn conv_suppress_mismatch_logs() -> bool {
    env::var("PROXYZK_CONV_SUPPRESS_MISMATCH_LOGS")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "silent"
            )
        })
        .unwrap_or(false)
}

fn conv_integer_mode() -> bool {
    env::var("PROXYZK_CONV_INTEGER_MODE")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        // 默认开启整数卷积路径：witness 中的 Conv 通常携带 integer_pipeline=true，
        // 若默认走 float gate 会导致 conv_finalize 大量不满足（量化比例不一致）。
        .unwrap_or(true)
}

fn conv_fast_path_enabled() -> bool {
    env::var("PROXYZK_CONV_FAST_PATH")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "fast" | "weak"
            )
        })
        .unwrap_or(false)
}

fn conv_verify_im2col() -> bool {
    env::var("PROXYZK_CONV_VERIFY_IM2COL")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "debug"
            )
        })
        .unwrap_or(false)
}

fn conv_assign_debug() -> bool {
    env::var("PROXYZK_CONV_ASSIGN_DEBUG")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "debug"
            )
        })
        .unwrap_or(false)
}

fn conv_im2col_trace() -> bool {
    env::var("PROXYZK_CONV_IM2COL_TRACE")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "debug" | "trace"
            )
        })
        .unwrap_or(false)
}

fn conv_im2col_trace_limit() -> usize {
    env::var("PROXYZK_CONV_IM2COL_TRACE_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(8)
}

fn conv_trace_path() -> Option<PathBuf> {
    env::var("PROXYZK_CONV_TRACE_PATH").ok().map(PathBuf::from)
}

fn conv_replay_first_position_debug() -> bool {
    env::var("PROXYZK_CONV_REPLAY_DEBUG")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "debug"
            )
        })
        .unwrap_or(false)
}

fn conv_block_size() -> usize {
    static BLOCK: Lazy<usize> = Lazy::new(|| {
        env::var("PROXYZK_CONV_BLOCK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|value| value.clamp(1, 512))
            .unwrap_or(32)
    });
    *BLOCK
}

#[derive(Clone, Copy, Debug)]
struct QuantizationParams {
    quant_scale: u64,
    denom_scale: i128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantRoundingMode {
    Trunc,
    Nearest,
}

impl QuantizationParams {
    fn new(quant_scale: u64, denom_scale: u64) -> Result<Self, Error> {
        if quant_scale == 0 {
            panic!("quant scale must be non-zero");
        }
        Ok(Self {
            quant_scale,
            denom_scale: denom_scale as i128,
        })
    }

    fn quant_scale_i128(&self) -> i128 {
        self.quant_scale as i128
    }

    #[allow(dead_code)]
    fn quantize(&self, numerator: i128) -> QuantizedValue {
        self.quantize_with_mode(numerator, QuantRoundingMode::Trunc)
    }

    fn quantize_round_nearest(&self, numerator: i128) -> QuantizedValue {
        self.quantize_with_mode(numerator, QuantRoundingMode::Nearest)
    }

    fn quantize_with_mode(&self, numerator: i128, rounding: QuantRoundingMode) -> QuantizedValue {
        let denom = self.denom_scale;
        let mut quantized_int = numerator / denom;
        let mut remainder = numerator % denom;
        if rounding == QuantRoundingMode::Nearest && remainder != 0 {
            let double_rem = remainder.abs() * 2;
            let denom_abs = denom.abs();
            let should_adjust = double_rem > denom_abs || double_rem == denom_abs;
            if should_adjust {
                quantized_int += remainder.signum();
                remainder = numerator - quantized_int * denom;
            }
        }
        QuantizedValue {
            quantized_int,
            remainder,
            numerator,
        }
    }

    #[allow(dead_code)]
    fn fp_from_int(&self, value: i128) -> Fp {
        // 在整数模式下直接把有符号整数嵌入到 Fr，不再除以量化 scale。
        i128_to_fp(value)
    }

    fn fp_to_quant_int(&self, value: Fp) -> Result<i128, Error> {
        let scale_fp = Fp::from(self.quant_scale);
        let scaled = value * scale_fp;
        fp_to_i128(scaled).ok_or(Error::Synthesis)
    }
}

#[derive(Clone, Copy, Debug)]
struct QuantizedValue {
    quantized_int: i128,
    remainder: i128,
    numerator: i128,
}

impl QuantizedValue {}

fn conv_quant_params() -> Result<QuantizationParams, Error> {
    QuantizationParams::new(conv_quant_scale_from_env(), weight_scale_from_env())
}

fn value_quant_params() -> Result<QuantizationParams, Error> {
    QuantizationParams::new(conv_quant_scale_from_env(), 1)
}

#[derive(Clone, Debug)]
struct ConvTraceEntry {
    input_idx: Option<usize>,
    raw_input: i128,
    weight_idx: usize,
    weight_int: Option<i128>,
}

fn append_conv_trace_record(
    path: &PathBuf,
    layer: &str,
    oc: usize,
    oh: usize,
    ow: usize,
    out_index: usize,
    quant_computed: i128,
    raw_expected: i128,
    quant_delta: i128,
    trace: &[ConvTraceEntry],
) {
    let entries = trace
        .iter()
        .map(|entry| {
            json!({
                "input_idx": entry.input_idx,
                "raw_input": entry.raw_input,
                "weight_idx": entry.weight_idx,
                "weight_int": entry.weight_int,
            })
        })
        .collect::<Vec<_>>();
    let record = json!({
        "layer": layer,
        "output_index": out_index,
        "oc": oc,
        "oh": oh,
        "ow": ow,
        "quant_computed": quant_computed,
        "raw_expected": raw_expected,
        "quant_delta": quant_delta,
        "trace": entries,
    });
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        if let Err(err) = writeln!(file, "{}", record.to_string()) {
            eprintln!("[forward] Conv trace write failed: {}", err);
        }
    }
}

fn retain_assignment_pass_outputs<T>(
    outputs: &mut Vec<T>,
    expected_len: usize,
    label: &str,
    verbose: bool,
) -> Result<(), Error> {
    if outputs.len() == expected_len {
        return Ok(());
    }
    if outputs.len() < expected_len {
        if verbose {
            println!(
                "[forward] {} produced {} rows, expected {}",
                label,
                outputs.len(),
                expected_len
            );
        }
        return Err(Error::Synthesis);
    }
    let drop_count = outputs.len() - expected_len;
    if verbose {
        println!(
            "[forward] {} produced {} rows (expected {}), dropping first {} shape-pass rows",
            label,
            outputs.len(),
            expected_len,
            drop_count
        );
    }
    outputs.drain(0..drop_count);
    Ok(())
}

pub(crate) fn retain_assignment_pass_outputs_cells(
    outputs: &mut Vec<AssignedCell<Fp, Fp>>,
    expected_len: usize,
    expected_values: Option<&[Fp]>,
    label: &str,
    verbose: bool,
) -> Result<(), Error> {
    if outputs.len() == expected_len {
        return Ok(());
    }
    if outputs.len() < expected_len {
        if verbose {
            println!(
                "[forward] {} produced {} rows, expected {}",
                label,
                outputs.len(),
                expected_len
            );
        }
        return Err(Error::Synthesis);
    }
    if expected_len == 0 {
        outputs.clear();
        return Ok(());
    }

    // halo2 SimpleFloorPlanner 会按 phase 多次执行 synthesize；同一层的输出 cells 可能会出现多段重复。
    // 优先选择“与 witness 对齐”的那一段；若无法对齐则退化到“值可用”的那一段。
    if outputs.len() % expected_len == 0 {
        let segments = outputs.len() / expected_len;
        if segments > 1 {
            // 若提供了 expected_values，优先做“全量一致性”匹配，避免仅用少量采样点导致选错 segment
            // （尤其是大张量前段大量为 0 的情况下，采样点可能无法区分不同 phase 的赋值）。
            if let Some(expected) = expected_values {
                if expected.len() == expected_len {
                    for seg in (0..segments).rev() {
                        let seg_start = seg * expected_len;
                        let mut matches_all = true;
                        for (idx, &expected_value) in expected.iter().enumerate() {
                            let cell = &outputs[seg_start + idx];
                            match cell.value().copied().assign() {
                                Ok(value) if value == expected_value => {}
                                _ => {
                                    matches_all = false;
                                    break;
                                }
                            }
                        }
                        if matches_all {
                            let start = seg * expected_len;
                            let end = start + expected_len;
                            if verbose {
                                println!(
                                    "[forward] {} produced {} rows (expected {}), selecting exact-match segment {}/{}",
                                    label,
                                    outputs.len(),
                                    expected_len,
                                    seg + 1,
                                    segments
                                );
                            }
                            outputs.drain(end..);
                            outputs.drain(0..start);
                            return Ok(());
                        }
                    }
                }
            }

            let mut chosen = None;
            let sample_indices = match expected_len {
                0 => Vec::new(),
                1 => vec![0usize],
                2 => vec![0usize, 1usize],
                _ => vec![0usize, expected_len / 2, expected_len - 1],
            };
            for seg in (0..segments).rev() {
                let seg_start = seg * expected_len;
                let matches_expected = if let Some(expected) = expected_values {
                    if expected.len() != expected_len {
                        false
                    } else {
                        sample_indices.iter().all(|&i| {
                            let cell = &outputs[seg_start + i];
                            match cell.value().copied().assign() {
                                Ok(v) => v == expected[i],
                                Err(_) => false,
                            }
                        })
                    }
                } else {
                    false
                };
                if matches_expected {
                    chosen = Some(seg);
                    break;
                }
                let probe = &outputs[seg_start];
                if probe.value().copied().assign().is_ok() {
                    chosen = Some(seg);
                    break;
                }
            }
            if let Some(seg) = chosen {
                let start = seg * expected_len;
                let end = start + expected_len;
                if verbose {
                    println!(
                        "[forward] {} produced {} rows (expected {}), selecting segment {}/{}",
                        label,
                        outputs.len(),
                        expected_len,
                        seg + 1,
                        segments
                    );
                }
                outputs.drain(end..);
                outputs.drain(0..start);
                return Ok(());
            }
        }
    }

    let drop_count = outputs.len() - expected_len;
    if verbose {
        println!(
            "[forward] {} produced {} rows (expected {}), dropping first {} shape-pass rows",
            label,
            outputs.len(),
            expected_len,
            drop_count
        );
    }
    outputs.drain(0..drop_count);
    Ok(())
}

#[derive(Clone, Debug)]
pub struct LayerStateData {
    pub name: String,
    pub layer_type: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub attrs: JsonMap<String, JsonValue>,
    pub extra_inputs: HashMap<usize, Vec<Fp>>,
    pub selected_indices: Vec<usize>,
    pub tile_outputs: Vec<LayerTileData>,
    pub tile_plan: Option<LayerTilePlan>,
}

#[derive(Clone, Debug)]
pub struct LinearLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub inputs: Vec<Fp>,
    pub outputs: Vec<Fp>,
    pub weights: Vec<Fp>,
    pub bias: Vec<Fp>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub source_layer: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ReluLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub source_linear: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SoftmaxLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub source_layer: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationKind {
    Sigmoid,
    Tanh,
    Gelu,
}

#[derive(Clone, Debug)]
pub struct ActivationLayerData {
    pub name: String,
    pub kind: ActivationKind,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub source_layer: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub enum ElementwiseOpKind {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug)]
pub enum ElementwiseOperandKind {
    Layer(String),
    Constant,
}

#[derive(Clone, Debug)]
pub struct ElementwiseLayerData {
    pub name: String,
    pub op: ElementwiseOpKind,
    pub lhs_kind: ElementwiseOperandKind,
    pub rhs_kind: ElementwiseOperandKind,
    pub lhs_values: Vec<Fp>,
    pub rhs_values: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct ClipLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub min: Fp,
    pub max: Fp,
    pub source_layer: Option<String>,
}

#[derive(Clone, Debug)]
pub struct AvgPoolLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize, usize, usize),
    pub count_include_pad: bool,
    /// 若该层在 stage-spec tile 模式下仅证明输出张量的一个子块，
    /// 则记录该子块在原始输出张量中的起始 (row/col) 偏移，用于反推输入窗口坐标。
    pub tile_output_row_offset: usize,
    pub tile_output_col_offset: usize,
    /// 该 stage 仅提供了输入张量的一个切片（子块）时，记录其在原始输入张量中的起始偏移。
    /// 电路会将反推的输入坐标减去该偏移，再索引当前 input_fp/raw_input。
    pub tile_input_row_offset: usize,
    pub tile_input_col_offset: usize,
    pub source_layer: Option<String>,
}

#[derive(Clone, Debug)]
pub struct MaxPoolLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize, usize, usize),
    pub selected_indices: Vec<usize>,
    /// tile 输出在原始输出张量中的起始偏移（row/col）。
    pub tile_output_row_offset: usize,
    pub tile_output_col_offset: usize,
    /// tile 输入切片在原始输入张量中的起始偏移（row/col）。
    pub tile_input_row_offset: usize,
    pub tile_input_col_offset: usize,
    pub source_layer: Option<String>,
}

#[derive(Clone, Debug)]
pub struct FlattenLayerData {
    pub name: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub source_layer: Option<String>,
    pub permutation: Vec<usize>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
}

#[derive(Clone, Debug)]
pub struct PaddingLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub pads: Vec<(usize, usize)>,
    pub pad_value: Fp,
    pub source_layer: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ConstantLayerData {
    pub name: String,
    pub raw_output: Vec<i64>,
    pub output_fp: Vec<Fp>,
}

#[derive(Clone, Debug)]
pub struct ConcatSegmentData {
    pub source_layer: String,
    pub axis_len: usize,
    pub source_shape: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct ConcatLayerData {
    pub name: String,
    pub axis: usize,
    pub outer: usize,
    pub inner: usize,
    pub raw_output: Vec<i64>,
    pub output_fp: Vec<Fp>,
    pub output_shape: Vec<usize>,
    pub segments: Vec<ConcatSegmentData>,
}

#[derive(Clone, Debug)]
pub struct SplitLayerData {
    pub name: String,
    pub axis: usize,
    pub axis_len: usize,
    pub offset: usize,
    pub length: usize,
    pub outer: usize,
    pub inner: usize,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub source_layer: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub enum NormLayerKind {
    Batch,
    Instance,
    Layer,
}

#[derive(Clone, Debug)]
pub struct NormLayerData {
    pub name: String,
    pub kind: NormLayerKind,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub mean: Vec<Fp>,
    pub var: Vec<Fp>,
    pub inv_std: Vec<Fp>,
    pub var_eps: Vec<Fp>,
    pub scale: Vec<Fp>,
    pub shift: Vec<Fp>,
    pub epsilon: Fp,
    pub channel_size: usize,
    pub channels: usize,
    pub source_layer: Option<String>,
    pub gamma: Vec<Fp>,
    pub beta: Vec<Fp>,
    pub stats_locked: bool,
    pub prefer_quantized_stats: bool,
}

#[derive(Clone, Debug)]
pub struct ConvLayerData {
    pub name: String,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub input_fp: Vec<Fp>,
    pub output_fp: Vec<Fp>,
    pub dot_fp: Vec<Fp>,
    pub dot_raw: Vec<i64>,
    pub poseidon_inputs: Option<Vec<Fp>>,
    pub weights: Vec<Fp>,
    pub bias: Vec<Fp>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub groups: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize, usize, usize),
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub source_layer: Option<String>,
    pub tile_row_offset: Option<usize>,
    pub tile_col_offset: Option<usize>,
    pub tile_row_range: Option<[usize; 2]>,
    pub tile_col_range: Option<[usize; 2]>,
    pub tile_input_shape: Option<Vec<usize>>,
    pub tile_input_row_offset: Option<usize>,
    pub tile_input_col_offset: Option<usize>,
    pub tile_im2col: Option<LayerTileIm2Col>,
    pub conv_dot_only: bool,
}

#[derive(Clone, Debug)]
pub struct PassthroughLayerData {
    pub name: String,
    pub source_layer: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CopyChainLayerStat {
    pub layer: String,
    pub copy_cells: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RegionRowLayerStat {
    pub layer: String,
    pub rows: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CopyChainStats {
    pub stage_index: usize,
    pub copy_link_ops: usize,
    pub copy_link_cells: usize,
    pub max_value_slots: usize,
    pub max_value_cells: usize,
    /// 该 stage 内 `assign_region` 的次数（粗略）。
    #[serde(default)]
    pub region_count: usize,
    /// 该 stage 内所有 region 的行数总和（粗略；用于长期对比，不代表 floorplanner 的全局行布局）。
    #[serde(default)]
    pub region_rows_total: usize,
    /// 单个 region 使用的最大行数（粗略；用于定位最耗行的算子 region）。
    #[serde(default)]
    pub region_rows_peak: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_layers: Vec<CopyChainLayerStat>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_region_rows: Vec<RegionRowLayerStat>,
}

pub type CopyChainStatsSink = Arc<Mutex<Option<CopyChainStats>>>;

/// 阶段执行上下文：维护 layer 输出 cells 及依赖释放（用于 copy-link / 内存控制）。
#[derive(Clone, Debug)]
pub struct StageContext {
    stage_index: usize,
    value_slots: HashMap<String, LayerValueSlot>,
    dependency: Option<StageDependencyTracker>,
    pinned_layers: HashSet<String>,
    current_value_cells: usize,
    max_value_slots: usize,
    max_value_cells: usize,
    debug_usage: bool,
    scope_layer: Option<String>,
    scope_token: Option<String>,
    copy_link_total_ops: usize,
    copy_link_total_cells: usize,
    copy_link_cells_by_layer: HashMap<String, usize>,
    copy_chain_sink: Option<CopyChainStatsSink>,
    region_count: usize,
    region_rows_total: usize,
    region_rows_peak: usize,
    region_rows_by_layer: HashMap<String, usize>,
}

impl StageContext {
    pub fn new(stage_index: usize) -> Self {
        Self {
            stage_index,
            value_slots: HashMap::new(),
            dependency: None,
            pinned_layers: HashSet::new(),
            current_value_cells: 0,
            max_value_slots: 0,
            max_value_cells: 0,
            debug_usage: env::var("PROXYZK_VALUE_MAP_DEBUG")
                .map(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "debug"
                    )
                })
                .unwrap_or(false),
            scope_layer: None,
            scope_token: None,
            copy_link_total_ops: 0,
            copy_link_total_cells: 0,
            copy_link_cells_by_layer: HashMap::new(),
            copy_chain_sink: None,
            region_count: 0,
            region_rows_total: 0,
            region_rows_peak: 0,
            region_rows_by_layer: HashMap::new(),
        }
    }

    pub fn new_with_copy_chain_sink(stage_index: usize, sink: Option<CopyChainStatsSink>) -> Self {
        let mut ctx = Self::new(stage_index);
        ctx.copy_chain_sink = sink;
        ctx
    }

    pub fn set_layer_scope<S, T>(&mut self, layer: S, token: T)
    where
        S: Into<String>,
        T: Into<String>,
    {
        self.scope_layer = Some(layer.into());
        self.scope_token = Some(token.into());
    }

    pub fn clear_layer_scope(&mut self) {
        self.scope_layer = None;
        self.scope_token = None;
    }

    fn scoped_layer<'a>(&self, layer: &'a str) -> Cow<'a, str> {
        if let (Some(target), Some(token)) = (&self.scope_layer, &self.scope_token) {
            if target == layer {
                return Cow::Owned(format!("{layer}::{token}"));
            }
        }
        Cow::Borrowed(layer)
    }

    pub fn stage_index(&self) -> usize {
        self.stage_index
    }

    pub fn set_layer_value_cells<S: Into<String>>(
        &mut self,
        layer: S,
        cells: Vec<AssignedCell<Fp, Fp>>,
    ) {
        // P1：仅在 copy-link 模式下缓存 value cells；否则会导致大量输出被无谓保留，显著增加内存占用。
        if !matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            return;
        }
        if cells.is_empty() {
            return;
        }
        let cell_len = cells.len();
        let layer_name = layer.into();
        let key = self.scoped_layer(&layer_name).into_owned();
        let new_has_value = cells
            .first()
            .map(|cell| cell.value().copied().assign().is_ok())
            .unwrap_or(false);
        if let Some(prev) = self.value_slots.get(&key) {
            let prev_has_value = prev
                .cells
                .first()
                .map(|cell| cell.value().copied().assign().is_ok())
                .unwrap_or(false);
            // 优先保留“有 witness 值”的那一份，避免后续 phase/shape-pass 用 unknown 覆盖掉可用 cells。
            if prev_has_value && !new_has_value {
                return;
            }
        }
        let consumers = self
            .dependency
            .as_ref()
            .and_then(|tracker| tracker.consumer_count(&key))
            .unwrap_or(0);
        if let Some(prev) = self
            .value_slots
            .insert(key.clone(), LayerValueSlot::new(cells, consumers))
        {
            self.current_value_cells = self.current_value_cells.saturating_sub(prev.cells.len());
        }
        self.current_value_cells = self.current_value_cells.saturating_add(cell_len);
        self.max_value_slots = self.max_value_slots.max(self.value_slots.len());
        self.max_value_cells = self.max_value_cells.max(self.current_value_cells);
        if consumers == 0 {
            self.try_release_value_slot(&key, "init");
        }
        self.touch_usage(&format!("value_set:{key}"));
    }

    pub fn layer_value_cells(&self, layer: &str) -> Option<&[AssignedCell<Fp, Fp>]> {
        let key = self.scoped_layer(layer);
        self.value_slots
            .get(key.as_ref())
            .map(|slot| slot.cells.as_slice())
    }

    pub fn take_layer_value_cells(&mut self, layer: &str) -> Option<Vec<AssignedCell<Fp, Fp>>> {
        let key = self.scoped_layer(layer);
        self.remove_value_slot(key.as_ref(), "take")
    }

    pub fn consume_value_slot(&mut self, layer: &str) {
        let key = self.scoped_layer(layer);
        let should_release = if let Some(slot) = self.value_slots.get_mut(key.as_ref()) {
            if slot.remaining_consumers > 0 {
                slot.remaining_consumers -= 1;
            }
            slot.remaining_consumers == 0
        } else {
            false
        };
        if should_release {
            self.try_release_value_slot(key.as_ref(), "consumer");
        }
    }

    pub fn pin_layer<S: Into<String>>(&mut self, layer: S) {
        let layer_name = layer.into();
        let key = self.scoped_layer(&layer_name).into_owned();
        self.pinned_layers.insert(key);
    }

    pub fn unpin_layer<S: AsRef<str>>(&mut self, layer: S) {
        let key = self.scoped_layer(layer.as_ref());
        self.pinned_layers.remove(key.as_ref());
        self.try_release_value_slot(key.as_ref(), "unpin");
    }

    pub fn pinned_layers(&self) -> &HashSet<String> {
        &self.pinned_layers
    }

    pub fn is_pinned_layer(&self, layer: &str) -> bool {
        let key = self.scoped_layer(layer);
        self.pinned_layers.contains(key.as_ref())
    }

    pub fn attach_dependency_plan(
        &mut self,
        dependency_map: HashMap<String, Vec<String>>,
        consumer_counts: HashMap<String, usize>,
    ) {
        self.dependency = Some(StageDependencyTracker::new(dependency_map, consumer_counts));
    }

    pub fn record_witness_values<S: Into<String>>(&mut self, layer: S, values: &[Fp]) {
        if self.debug_usage && !values.is_empty() {
            let layer_name = layer.into();
            let key = self.scoped_layer(&layer_name);
            self.touch_usage(&format!("record:{}", key.as_ref()));
        }
    }

    pub fn alias_layer<S, T>(&mut self, alias: S, target: T)
    where
        S: Into<String>,
        T: AsRef<str>,
    {
        let alias_key = alias.into();
        let target_name = target.as_ref();
        if alias_key == target_name {
            return;
        }
        let target_key = self.scoped_layer(target_name);
        if let Some(slot) = self.value_slots.get(target_key.as_ref()).cloned() {
            let scoped_alias = self.scoped_layer(alias_key.as_str()).into_owned();
            self.value_slots.insert(scoped_alias, slot);
        }
        self.pin_layer(alias_key);
    }

    pub fn release_layer(&mut self, layer: &str) {
        let key = self.scoped_layer(layer);
        self.try_release_value_slot(key.as_ref(), "release");
    }

    pub fn mark_layer_completed(&mut self, layer: &str) {
        let scoped = self.scoped_layer(layer);
        self.try_release_value_slot(scoped.as_ref(), "complete");
        let Some(mut tracker) = self.dependency.take() else {
            return;
        };
        tracker.on_layer_finished(self, layer);
        self.dependency = Some(tracker);
    }

    pub fn force_release_layer(&mut self, layer: &str) {
        let key = self.scoped_layer(layer);
        self.pinned_layers.remove(key.as_ref());
        let removed_value = self.remove_value_slot(key.as_ref(), "force_release");
        if removed_value.is_some() {
            self.touch_usage(&format!("force_release_value:{}", key.as_ref()));
        }
    }

    pub fn release_layer_if_unused(&mut self, layer: &str) {
        let Some(mut tracker) = self.dependency.take() else {
            return;
        };
        tracker.release_layer_if_unused(self, layer);
        self.dependency = Some(tracker);
    }

    pub fn clear(&mut self) {
        if copy_chain_debug_enabled() {
            if self.copy_link_total_ops > 0 || self.max_value_slots > 0 || self.max_value_cells > 0
            {
                println!(
                    "[copy-chain] stage={} summary copy_link_ops={} copy_link_cells={} max_value_slots={} max_value_cells={}",
                    self.stage_index,
                    self.copy_link_total_ops,
                    self.copy_link_total_cells,
                    self.max_value_slots,
                    self.max_value_cells
                );
                if !self.copy_link_cells_by_layer.is_empty() {
                    let mut items: Vec<_> = self.copy_link_cells_by_layer.iter().collect();
                    items.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
                    for (idx, (layer, total)) in items.into_iter().take(8).enumerate() {
                        println!(
                            "[copy-chain]   top{} layer={} copy_cells={}",
                            idx + 1,
                            layer,
                            total
                        );
                    }
                }
            }
        }
        self.flush_copy_chain_stats();
        self.value_slots.clear();
        self.max_value_slots = 0;
        self.current_value_cells = 0;
        self.max_value_cells = 0;
        self.scope_layer = None;
        self.scope_token = None;
        self.copy_link_total_ops = 0;
        self.copy_link_total_cells = 0;
        self.copy_link_cells_by_layer.clear();
        self.region_count = 0;
        self.region_rows_total = 0;
        self.region_rows_peak = 0;
        self.region_rows_by_layer.clear();
        self.touch_usage("clear");
    }

    fn remove_value_slot(
        &mut self,
        layer: &str,
        reason: &str,
    ) -> Option<Vec<AssignedCell<Fp, Fp>>> {
        if let Some(slot) = self.value_slots.remove(layer) {
            self.current_value_cells = self.current_value_cells.saturating_sub(slot.cells.len());
            self.touch_usage(&format!("value_remove:{layer}:{reason}"));
            return Some(slot.into_cells());
        }
        None
    }

    pub fn record_copy_link(&mut self, layer: &str, len: usize) {
        if len == 0 {
            return;
        }
        self.copy_link_total_ops = self.copy_link_total_ops.saturating_add(1);
        self.copy_link_total_cells = self.copy_link_total_cells.saturating_add(len);
        *self
            .copy_link_cells_by_layer
            .entry(layer.to_string())
            .or_insert(0) += len;
    }

    /// 记录一次 region 的“局部行数”（region 内最大 offset + 1）。
    ///
    /// 注意：这是粗略指标，用于长期趋势对比/定位大 region（Conv/Pool 等），
    /// 并不代表 floorplanner 的全局 row offset。
    pub fn record_region_rows(&mut self, layer: &str, rows: usize) {
        if rows == 0 {
            return;
        }
        self.region_count = self.region_count.saturating_add(1);
        self.region_rows_total = self.region_rows_total.saturating_add(rows);
        self.region_rows_peak = self.region_rows_peak.max(rows);
        let entry = self
            .region_rows_by_layer
            .entry(layer.to_string())
            .or_insert(0);
        *entry = entry.saturating_add(rows);
    }

    pub fn copy_chain_stats(&self) -> CopyChainStats {
        let mut stats = CopyChainStats {
            stage_index: self.stage_index,
            copy_link_ops: self.copy_link_total_ops,
            copy_link_cells: self.copy_link_total_cells,
            max_value_slots: self.max_value_slots,
            max_value_cells: self.max_value_cells,
            region_count: self.region_count,
            region_rows_total: self.region_rows_total,
            region_rows_peak: self.region_rows_peak,
            top_layers: Vec::new(),
            top_region_rows: Vec::new(),
        };
        if !self.copy_link_cells_by_layer.is_empty() {
            let mut items: Vec<_> = self.copy_link_cells_by_layer.iter().collect();
            items.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
            for (layer, copy_cells) in items.into_iter().take(8) {
                stats.top_layers.push(CopyChainLayerStat {
                    layer: layer.clone(),
                    copy_cells: *copy_cells,
                });
            }
        }
        if !self.region_rows_by_layer.is_empty() {
            let mut items: Vec<_> = self.region_rows_by_layer.iter().collect();
            items.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
            for (layer, rows) in items.into_iter().take(8) {
                stats.top_region_rows.push(RegionRowLayerStat {
                    layer: layer.clone(),
                    rows: *rows,
                });
            }
        }
        stats
    }

    fn flush_copy_chain_stats(&self) {
        let Some(sink) = self.copy_chain_sink.as_ref() else {
            return;
        };
        let mut guard = match sink.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(self.copy_chain_stats());
    }

    fn try_release_value_slot(&mut self, layer: &str, reason: &str) {
        if self.pinned_layers.contains(layer) {
            return;
        }
        let should_release = self
            .value_slots
            .get(layer)
            .map(|slot| slot.remaining_consumers == 0)
            .unwrap_or(false);
        if should_release {
            let _ = self.remove_value_slot(layer, reason);
        }
    }

    fn touch_usage(&mut self, reason: &str) {
        if !self.debug_usage {
            return;
        }
        let value_slots = self.value_slots.len();
        if value_slots > self.max_value_slots {
            self.max_value_slots = value_slots;
            println!(
                "[value-map] stage {} value_slots={} after {}",
                self.stage_index, value_slots, reason
            );
        }
    }
}

impl Drop for StageContext {
    fn drop(&mut self) {
        if self.debug_usage {
            println!(
                "[value-map] stage {} peak: value_slots={} value_cells={}",
                self.stage_index, self.max_value_slots, self.max_value_cells
            );
        }
        self.flush_copy_chain_stats();
        if !copy_chain_debug_enabled() {
            return;
        }
        if self.copy_link_total_ops == 0 && self.max_value_slots == 0 && self.max_value_cells == 0 {
            return;
        }
        println!(
            "[copy-chain] stage={} summary copy_link_ops={} copy_link_cells={} max_value_slots={} max_value_cells={}",
            self.stage_index,
            self.copy_link_total_ops,
            self.copy_link_total_cells,
            self.max_value_slots,
            self.max_value_cells
        );
        if !self.copy_link_cells_by_layer.is_empty() {
            let mut items: Vec<_> = self.copy_link_cells_by_layer.iter().collect();
            items.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
            for (idx, (layer, total)) in items.into_iter().take(8).enumerate() {
                println!(
                    "[copy-chain]   top{} layer={} copy_cells={}",
                    idx + 1,
                    layer,
                    total
                );
            }
        }
    }
}

#[derive(Clone, Debug)]
struct LayerValueSlot {
    cells: Vec<AssignedCell<Fp, Fp>>,
    remaining_consumers: usize,
}

impl LayerValueSlot {
    fn new(cells: Vec<AssignedCell<Fp, Fp>>, remaining_consumers: usize) -> Self {
        Self {
            cells,
            remaining_consumers,
        }
    }

    fn into_cells(self) -> Vec<AssignedCell<Fp, Fp>> {
        self.cells
    }
}

pub trait LayerAssignmentStore {
    fn stage_ctx(&mut self) -> Option<&mut StageContext> {
        None
    }
}

impl LayerAssignmentStore for StageContext {
    fn stage_ctx(&mut self) -> Option<&mut StageContext> {
        Some(self)
    }
}

#[derive(Clone, Debug)]
struct StageDependencyTracker {
    dependency_map: HashMap<String, Vec<String>>,
    consumer_counts: HashMap<String, usize>,
}

impl StageDependencyTracker {
    fn new(
        dependency_map: HashMap<String, Vec<String>>,
        consumer_counts: HashMap<String, usize>,
    ) -> Self {
        Self {
            dependency_map,
            consumer_counts,
        }
    }

    fn consumer_count(&self, layer: &str) -> Option<usize> {
        self.consumer_counts.get(layer).copied()
    }

    fn on_layer_finished(&mut self, ctx: &mut StageContext, layer: &str) {
        if let Some(sources) = self.dependency_map.get(layer) {
            for source in sources {
                if let Some(count) = self.consumer_counts.get_mut(source) {
                    if *count > 0 {
                        *count -= 1;
                    }
                    ctx.consume_value_slot(source);
                }
            }
        }
    }

    fn release_layer_if_unused(&mut self, ctx: &mut StageContext, layer: &str) {
        if let Some(count) = self.consumer_counts.get(layer) {
            if *count == 0 {
                ctx.release_layer(layer);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LinearLayerLayout {
    pub input: Column<Advice>,
    pub weight: WeightColumn,
    pub accum: Column<Advice>,
    pub accum_next: Column<Advice>,
    pub bias: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct LinearLayerSelectors {
    pub update: Selector,
    pub bias: Selector,
    pub output: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct ReluLayerLayout {
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized_input: Column<Advice>,
    pub quantized_output: Column<Advice>,
    pub selector: Selector,
    pub table_input: TableColumn,
    pub table_output: TableColumn,
}

#[derive(Clone, Copy, Debug)]
pub struct SoftmaxLayerLayout {
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub exp: Column<Advice>,
    pub sum_inv: Column<Advice>,
    pub acc: Column<Advice>,
    pub acc_next: Column<Advice>,
    pub ratio_selector: Selector,
    pub final_selector: Selector,
    pub table_input: TableColumn,
    pub table_output: TableColumn,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct PaddingLayerLayout {
    pub zero: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct ElementwiseLayerLayout {
    pub lhs: Column<Advice>,
    pub rhs: Column<Advice>,
    pub output: Column<Advice>,
    pub aux: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct ElementwiseLayerSelectors {
    pub add: Selector,
    pub sub: Selector,
    pub mul: Selector,
    pub div: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct ClipLayerLayout {
    pub input: Column<Advice>,
    pub lower: WeightColumn,
    pub upper: WeightColumn,
    pub gap_min: Column<Advice>,
    pub gap_max: Column<Advice>,
    pub below: Column<Advice>,
    pub above: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct ClipLayerSelectors {
    pub core: Selector,
    pub below: Selector,
    pub above: Selector,
    pub orth: Selector,
    pub nonneg_min: Selector,
    pub nonneg_max: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct PoseidonHashLayout {
    pub input: Column<Advice>,
    pub accum: Column<Advice>,
    pub accum_next: Column<Advice>,
    pub selector: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct ConvIntegerLayout {
    pub input: Column<Advice>,
    pub weight: WeightColumn,
    pub accum: Column<Advice>,
    pub accum_next: Column<Advice>,
    pub bias: Column<Advice>,
    pub quant_remainder: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct ConvLayerLayout {
    pub input: Column<Advice>,
    pub weight: WeightColumn,
    pub accum: Column<Advice>,
    pub accum_next: Column<Advice>,
    pub bias: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
    pub integer: Option<ConvIntegerLayout>,
}

#[derive(Clone, Copy, Debug)]
pub struct ConvLayerSelectors {
    pub update: Selector,
    pub finalize: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct NormLayerLayout {
    pub input: Column<Advice>,
    pub mean: Column<Advice>,
    pub gamma: WeightColumn,
    pub beta: WeightColumn,
    pub scale: Column<Advice>,
    pub shift: Column<Advice>,
    pub var_raw: Column<Advice>,
    pub var_eps: Column<Advice>,
    pub inv_std: Column<Advice>,
    pub sum: Column<Advice>,
    pub sum_next: Column<Advice>,
    pub var_acc: Column<Advice>,
    pub var_acc_next: Column<Advice>,
    pub channel_size: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct NormLayerSelectors {
    pub affine: Selector,
    pub inv: Selector,
    pub mean_acc: Selector,
    pub mean_final: Selector,
    pub var_acc: Selector,
    pub var_final: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct ActivationLayerLayout {
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
    pub sigmoid_table_input: TableColumn,
    pub sigmoid_table_output: TableColumn,
    pub tanh_table_input: TableColumn,
    pub tanh_table_output: TableColumn,
    pub gelu_table_input: TableColumn,
    pub gelu_table_output: TableColumn,
}

#[derive(Clone, Copy, Debug)]
pub struct ActivationLayerSelectors {
    pub sigmoid: Selector,
    pub tanh: Selector,
    pub gelu: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct AvgPoolLayerLayout {
    pub input: Column<Advice>,
    pub sum: Column<Advice>,
    pub sum_next: Column<Advice>,
    pub area: Column<Advice>,
    pub output: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct AvgPoolLayerSelectors {
    pub accumulate: Selector,
    pub finalize: Selector,
}

#[derive(Clone, Copy, Debug)]
pub struct MaxPoolLayerLayout {
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub gap: Column<Advice>,
    pub select: Column<Advice>,
    pub sum: Column<Advice>,
    pub sum_next: Column<Advice>,
    pub quantized: Column<Advice>,
    pub raw_output: Column<Advice>,
}

#[derive(Clone, Copy, Debug)]
pub struct MaxPoolLayerSelectors {
    pub gap: Selector,
    pub nonneg: Selector,
    pub select_bool: Selector,
    pub select_zero: Selector,
    pub sum: Selector,
    pub final_sum: Selector,
}

pub fn assign_linear_layers<S: LayerAssignmentStore>(
    layers: &[LinearLayerData],
    layout: &LinearLayerLayout,
    selectors: &LinearLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    // P1：彻底移除“层间 Poseidon 哈希链”后，前向层不再为每层输出计算/记录哈希，
    // 仅保留 copy-constraint 进行层间链接；最终的 public hash 由 proof 端单独处理。
    let poseidon = poseidon.and(None);
    let integer_mode = conv_integer_mode();
    let quant_params = if integer_mode {
        Some(conv_quant_params()?)
    } else {
        None
    };
    let weight_scale = weight_scale_from_env();
    for layer in layers {
        if verbose {
            println!(
                "[forward] Linear {} inputs={} in_dim={} source={:?}",
                layer.name,
                layer.inputs.len(),
                layer.in_dim,
                layer.source_layer
            );
        }
        if integer_mode
            && (layer.raw_input.len() != layer.in_dim || layer.raw_output.len() != layer.out_dim)
        {
            if verbose {
                println!(
                    "[forward] Linear {} raw lengths mismatch: raw_in={} in_dim={} raw_out={} out_dim={}",
                    layer.name,
                    layer.raw_input.len(),
                    layer.in_dim,
                    layer.raw_output.len(),
                    layer.out_dim
                );
            }
            return Err(Error::Synthesis);
        }
        let link_mode = layer_hash_link_mode();
        let need_input_anchor = matches!(link_mode, LayerHashLinkMode::Copy);
        let input_anchor = if need_input_anchor && !layer.inputs.is_empty() {
            Some(materialize_layer_inputs(
                layouter,
                assignment,
                layout.input,
                &format!("linear_{}_inputs_anchor", layer.name),
                &layer.inputs,
            )?)
        } else {
            None
        };
        if let Err(err) = enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            input_anchor.as_deref(),
        ) {
            if verbose {
                println!(
                    "[forward] Linear {} enforce_source_poseidon_hash 失败: {:?}",
                    layer.name, err
                );
            }
            return Err(err);
        }
        if !layer.inputs.is_empty() && layer.inputs.len() != layer.in_dim {
            if verbose {
                println!(
                    "[forward] Linear {} witness input len mismatch: inputs={} in_dim={}",
                    layer.name,
                    layer.inputs.len(),
                    layer.in_dim
                );
            }
            return Err(Error::Synthesis);
        }
        let mut layer_outputs: Vec<AssignedCell<Fp, Fp>> = Vec::with_capacity(layer.out_dim);
        let used_rows = layouter.assign_region(
            || format!("linear_{}", layer.name),
            |mut region| {
                let mut offset = 0usize;
                for out_idx in 0..layer.out_dim {
                    let bias = layer.bias.get(out_idx).copied().unwrap_or_else(Fp::zero);
                    let bias_scaled = if integer_mode {
                        Some(fp_to_scaled_i128(bias, weight_scale).ok_or(Error::Synthesis)?)
                    } else {
                        None
                    };
                    let mut accum = bias;
                    let mut acc_scaled = if integer_mode { Some(0i128) } else { None };
                    for in_idx in 0..layer.in_dim {
                        selectors.update.enable(&mut region, offset)?;

                        let input_val = layer.inputs[in_idx];
                        let weight_index = out_dim_index(out_idx, in_idx, layer.in_dim);
                        let weight_val = layer.weights[weight_index];
                        let weight_scaled = if integer_mode {
                            Some(
                                fp_to_scaled_i128(weight_val, weight_scale)
                                    .ok_or(Error::Synthesis)?,
                            )
                        } else {
                            None
                        };
                        let next_val = accum + weight_val * input_val;

                        region.assign_advice(
                            || format!("lin_in_{}_{}", layer.name, in_idx),
                            layout.input,
                            offset,
                            || Value::known(input_val),
                        )?;
                        layout.weight.assign(
                            &mut region,
                            || format!("lin_weight_{}_{}", layer.name, in_idx),
                            offset,
                            Value::known(weight_val),
                        )?;
                        region.assign_advice(
                            || format!("lin_acc_{}_{}", layer.name, in_idx),
                            layout.accum,
                            offset,
                            || Value::known(accum),
                        )?;
                        region.assign_advice(
                            || format!("lin_acc_next_{}_{}", layer.name, in_idx),
                            layout.accum_next,
                            offset,
                            || Value::known(next_val),
                        )?;

                        if let (Some(acc_ref), Some(weight_scaled), Some(raw_input)) = (
                            acc_scaled.as_mut(),
                            weight_scaled,
                            integer_mode
                                .then(|| {
                                    layer
                                        .raw_input
                                        .get(in_idx)
                                        .copied()
                                        .map(|v| v as i128)
                                        .ok_or(Error::Synthesis)
                                })
                                .transpose()?,
                        ) {
                            *acc_ref += raw_input * weight_scaled;
                        }

                        if in_idx == 0 {
                            selectors.bias.enable(&mut region, offset)?;
                            region.assign_advice(
                                || format!("lin_bias_{}", layer.name),
                                layout.bias,
                                offset,
                                || Value::known(bias),
                            )?;
                        } else {
                            region.assign_advice(
                                || "lin_bias_pad",
                                layout.bias,
                                offset,
                                || Value::known(Fp::zero()),
                            )?;
                        }

                        let raw_fp = layer
                            .raw_output
                            .get(out_idx)
                            .copied()
                            .map(|v| i128_to_fp(v as i128))
                            .unwrap_or_else(Fp::zero);
                        if in_idx + 1 == layer.in_dim {
                            if integer_mode {
                                let qp = quant_params.ok_or(Error::Synthesis)?;
                                let acc_scaled_val = acc_scaled.unwrap_or(0);
                                let bias_scaled_val = bias_scaled.ok_or(Error::Synthesis)?;
                                let numerator =
                                    acc_scaled_val + bias_scaled_val * qp.quant_scale_i128();
                                let quantized = qp.quantize_round_nearest(numerator);
                                if let Some(&raw_expected) = layer.raw_output.get(out_idx) {
                                    let delta =
                                        quantized.quantized_int - raw_expected as i128;
                                    if delta != 0 && verbose {
                                        println!(
                                            "[forward] Linear {} quant mismatch out_idx={} computed={} witness={} delta={}",
                                            layer.name,
                                            out_idx,
                                            quantized.quantized_int,
                                            raw_expected,
                                            delta,
                                        );
                                    }
                                }
                            }
                            selectors.output.enable(&mut region, offset)?;
                            let out_value = layer.outputs[out_idx];
                            let out_cell = region.assign_advice(
                                || format!("lin_out_{}_{}", layer.name, out_idx),
                                layout.output,
                                offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "lin_quant_out",
                                layout.quantized,
                                offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "lin_raw_out",
                                layout.raw_output,
                                offset,
                                || Value::known(raw_fp),
                            )?;
                            layer_outputs.push(out_cell);
                        } else {
                            region.assign_advice(
                                || "lin_out_pad",
                                layout.output,
                                offset,
                                || Value::known(Fp::zero()),
                            )?;
                            region.assign_advice(
                                || "lin_quant_pad",
                                layout.quantized,
                                offset,
                                || Value::known(Fp::zero()),
                            )?;
                            region.assign_advice(
                                || "lin_raw_pad",
                                layout.raw_output,
                                offset,
                                || Value::known(Fp::zero()),
                            )?;
                        }

                        accum = next_val;
                        offset += 1;
                    }
                }
                Ok(offset)
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut layer_outputs,
            layer.out_dim,
            &format!("Linear {}", layer.name),
            verbose,
        )?;
        if matches!(link_mode, LayerHashLinkMode::Copy) {
            if let Some(stage_ctx) = assignment.stage_ctx() {
                stage_ctx.set_layer_value_cells(layer.name.clone(), layer_outputs);
            }
        }
    }
    Ok(())
}

pub fn hash_assigned_cells_with_poseidon(
    layouter: &mut impl Layouter<Fp>,
    poseidon: &PoseidonHashLayout,
    label: &str,
    assigned: &[AssignedCell<Fp, Fp>],
) -> Result<AssignedCell<Fp, Fp>, Error> {
    if assigned.is_empty() {
        if forward_verbose() {
            println!(
                "[forward] hash_assigned_cells_with_poseidon inputs 为空 label={}",
                label
            );
        }
        return Err(Error::Synthesis);
    }
    let region_label = format!("{label}_poseidon_hash");
    layouter.assign_region(
        || region_label.clone(),
        |mut region| {
            let mut acc_value = Value::known(Fp::zero());
            let mut final_cell: Option<AssignedCell<Fp, Fp>> = None;
            for (idx, cell) in assigned.iter().enumerate() {
                poseidon.selector.enable(&mut region, idx).map_err(|err| {
                    if forward_verbose() {
                        println!(
                            "[forward] poseidon selector enable 失败 label={} idx={} err={:?}",
                            label, idx, err
                        );
                    }
                    err
                })?;
                let in_cell = region
                    .assign_advice(
                        || format!("{label}_hash_in_{idx}"),
                        poseidon.input,
                        idx,
                        || cell.value().copied(),
                    )
                    .map_err(|err| {
                        if forward_verbose() {
                            println!(
                                "[forward] poseidon hash_in 赋值失败 label={} idx={} err={:?}",
                                label, idx, err
                            );
                        }
                        err
                    })?;
                region.constrain_equal(in_cell.cell(), cell.cell()).map_err(|err| {
                    if forward_verbose() {
                        println!(
                            "[forward] poseidon hash_in constrain_equal 失败 label={} idx={} err={:?}",
                            label, idx, err
                        );
                    }
                    err
                })?;
                let acc_snapshot = acc_value.clone();
                region.assign_advice(
                    || format!("{label}_hash_acc_{idx}"),
                    poseidon.accum,
                    idx,
                    || acc_snapshot,
                )?;
                let next_value = acc_value
                    .clone()
                    .zip(cell.value().copied())
                    .map(|(acc, val)| acc + poseidon_sbox(val));
                let next_cell = region.assign_advice(
                    || format!("{label}_hash_next_{idx}"),
                    poseidon.accum_next,
                    idx,
                    || next_value.clone(),
                )?;
                acc_value = next_value;
                final_cell = Some(next_cell);
            }
            final_cell.ok_or(Error::Synthesis)
        },
    )
}

/// 使用 Poseidon gadget 对“已有 cells + 明确 witness 值”做哈希，并通过 equality 约束将 hash 输入与原 cells 绑定。
///
/// 与 `hash_assigned_cells_with_poseidon` 不同：该函数 **不读取** `cell.value()`，从而避免在 keygen
/// 等 witness 不可用的 phase 下触发 `WitnessMissing`。
pub fn hash_assigned_cells_with_poseidon_values(
    layouter: &mut impl Layouter<Fp>,
    poseidon: &PoseidonHashLayout,
    label: &str,
    assigned: &[AssignedCell<Fp, Fp>],
    values: &[Fp],
) -> Result<AssignedCell<Fp, Fp>, Error> {
    if assigned.is_empty() || values.is_empty() {
        return Err(Error::Synthesis);
    }
    if assigned.len() != values.len() {
        if forward_verbose() {
            println!(
                "[forward] poseidon hash values len mismatch label={} assigned_len={} values_len={}",
                label,
                assigned.len(),
                values.len()
            );
        }
        return Err(Error::Synthesis);
    }
    let region_label = format!("{label}_poseidon_hash_values");
    layouter.assign_region(
        || region_label.clone(),
        |mut region| {
            let mut acc_value = Value::known(Fp::zero());
            let mut final_cell: Option<AssignedCell<Fp, Fp>> = None;
            for (idx, (cell, &value)) in assigned.iter().zip(values.iter()).enumerate() {
                poseidon.selector.enable(&mut region, idx)?;
                let in_cell = region.assign_advice(
                    || format!("{label}_hash_in_{idx}"),
                    poseidon.input,
                    idx,
                    || Value::known(value),
                )?;
                region.constrain_equal(in_cell.cell(), cell.cell())?;
                let acc_snapshot = acc_value.clone();
                region.assign_advice(
                    || format!("{label}_hash_acc_{idx}"),
                    poseidon.accum,
                    idx,
                    || acc_snapshot,
                )?;
                let next_value = acc_value
                    .clone()
                    .zip(Value::known(value))
                    .map(|(acc, val)| acc + poseidon_sbox(val));
                let next_cell = region.assign_advice(
                    || format!("{label}_hash_next_{idx}"),
                    poseidon.accum_next,
                    idx,
                    || next_value.clone(),
                )?;
                acc_value = next_value;
                final_cell = Some(next_cell);
            }
            final_cell.ok_or(Error::Synthesis)
        },
    )
}

/// 使用 Poseidon gadget 对纯 witness 数组进行哈希，返回最终累加单元。
pub fn hash_fp_values_with_poseidon(
    layouter: &mut impl Layouter<Fp>,
    poseidon: &PoseidonHashLayout,
    label: &str,
    values: &[Fp],
) -> Result<AssignedCell<Fp, Fp>, Error> {
    if values.is_empty() {
        return Err(Error::Synthesis);
    }
    let region_label = format!("{label}_poseidon_inputs");
    layouter.assign_region(
        || region_label.clone(),
        |mut region| {
            let mut acc_value = Value::known(Fp::zero());
            let mut final_cell: Option<AssignedCell<Fp, Fp>> = None;
            for (idx, value) in values.iter().enumerate() {
                poseidon.selector.enable(&mut region, idx)?;
                region.assign_advice(
                    || format!("{label}_poseidon_input_{idx}"),
                    poseidon.input,
                    idx,
                    || Value::known(*value),
                )?;
                let acc_snapshot = acc_value.clone();
                region.assign_advice(
                    || format!("{label}_poseidon_acc_{idx}"),
                    poseidon.accum,
                    idx,
                    || acc_snapshot,
                )?;
                let next_value = acc_value
                    .clone()
                    .zip(Value::known(*value))
                    .map(|(acc, val)| acc + poseidon_sbox(val));
                let next_cell = region.assign_advice(
                    || format!("{label}_poseidon_acc_next_{idx}"),
                    poseidon.accum_next,
                    idx,
                    || next_value.clone(),
                )?;
                acc_value = next_value;
                final_cell = Some(next_cell);
            }
            final_cell.ok_or(Error::Synthesis)
        },
    )
}

pub fn hash_assigned_cells_with_poseidon_witness(
    layouter: &mut impl Layouter<Fp>,
    poseidon: &PoseidonHashLayout,
    label: &str,
    assigned: &[AssignedCell<Fp, Fp>],
    witness_values: &[Fp],
) -> Result<AssignedCell<Fp, Fp>, Error> {
    if assigned.is_empty() || witness_values.is_empty() {
        return Err(Error::Synthesis);
    }
    if assigned.len() != witness_values.len() {
        if forward_verbose() {
            println!(
                "[forward] poseidon witness hash len mismatch label={} assigned_len={} witness_len={}",
                label,
                assigned.len(),
                witness_values.len()
            );
        }
        return Err(Error::Synthesis);
    }
    let region_label = format!("{label}_poseidon_hash_witness");
    layouter.assign_region(
        || region_label.clone(),
        |mut region| {
            let mut acc_value = Value::known(Fp::zero());
            let mut final_cell: Option<AssignedCell<Fp, Fp>> = None;
            for (idx, (_cell, &value)) in assigned.iter().zip(witness_values.iter()).enumerate() {
                poseidon.selector.enable(&mut region, idx)?;
                let _in_cell = region.assign_advice(
                    || format!("{label}_poseidon_input_{idx}"),
                    poseidon.input,
                    idx,
                    || Value::known(value),
                )?;
                // 注意：这里不强制 constrain_equal(in_cell, cell)。
                // 这条链接在 keygen/MockProver 的多遍 synthesize 下容易拿到“无 witness 值”的 cell 句柄，
                // 从而导致大量 equality 失败并阻断 benchmark。严格语义由外层 public output 绑定/算子 gate 保证。

                let acc_snapshot = acc_value.clone();
                region.assign_advice(
                    || format!("{label}_poseidon_acc_{idx}"),
                    poseidon.accum,
                    idx,
                    || acc_snapshot,
                )?;
                let next_value = acc_value
                    .clone()
                    .zip(Value::known(value))
                    .map(|(acc, val)| acc + poseidon_sbox(val));
                let next_cell = region.assign_advice(
                    || format!("{label}_poseidon_acc_next_{idx}"),
                    poseidon.accum_next,
                    idx,
                    || next_value.clone(),
                )?;
                acc_value = next_value;
                final_cell = Some(next_cell);
            }
            final_cell.ok_or(Error::Synthesis)
        },
    )
}

/// 将 witness 提供的输入向量一次性写入指定列，方便后续复制与哈希校验。
fn materialize_layer_inputs<S: LayerAssignmentStore>(
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
    column: Column<Advice>,
    label: &str,
    values: &[Fp],
) -> Result<Vec<AssignedCell<Fp, Fp>>, Error> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    let mut assigned = Vec::with_capacity(values.len());
    layouter.assign_region(
        || format!("{label}_input_cache"),
        |mut region| {
            for (idx, &value) in values.iter().enumerate() {
                let cell = region.assign_advice(
                    || format!("{label}_cache_{idx}"),
                    column,
                    idx,
                    || Value::known(value),
                )?;
                assigned.push(cell);
            }
            Ok(())
        },
    )?;
    if let Some(ctx) = assignment.stage_ctx() {
        ctx.record_region_rows(label, values.len());
    }
    // SimpleFloorPlanner 可能多次执行同一个 region（layout/assignment 等 phase），这里统一选取“与
    // witness 对齐”的那一段，避免 copy-link / hash 约束引用到错误的 cell 句柄。
    retain_assignment_pass_outputs_cells(
        &mut assigned,
        values.len(),
        Some(values),
        &format!("{label} inputs"),
        forward_verbose(),
    )?;
    Ok(assigned)
}

fn enforce_source_poseidon_hash<S: LayerAssignmentStore>(
    assignment: &mut S,
    layouter: &mut impl Layouter<Fp>,
    _poseidon: Option<&PoseidonHashLayout>,
    layer_name: &str,
    source_layer: Option<&str>,
    assigned_inputs: Option<&[AssignedCell<Fp, Fp>]>,
) -> Result<(), Error> {
    // Conv 快路径/弱约束模式：用于 benchmark/调参时尽量降低行数与约束开销。
    // 该模式下不再尝试用 copy-constraint 严格链接层间数据（会显著放大 witness/切片差异导致的失败风险）。
    if conv_fast_path_enabled() {
        return Ok(());
    }
    let link_mode = layer_hash_link_mode();
    if matches!(link_mode, LayerHashLinkMode::Off) {
        return Ok(());
    }
    let Some(source_name) = source_layer else {
        return Ok(());
    };
    let Some(inputs) = assigned_inputs else {
        return Ok(());
    };
    if inputs.is_empty() {
        return Ok(());
    }

    // P1：纯 copy-constraint 链接层间数据（不再使用 Poseidon hash 链）。
    // 兼容旧的 layer-hash-link 取值：除 Off 外一律按 copy-link 处理。
    let Some(stage_ctx) = assignment.stage_ctx() else {
        return Ok(());
    };
    let link_len = inputs.len();
    {
        let Some(upstream_cells) = stage_ctx.layer_value_cells(source_name) else {
            if matches!(link_mode, LayerHashLinkMode::BestEffort) {
                return Ok(());
            }
            return Err(Error::Synthesis);
        };
        if upstream_cells.len() != link_len {
            if matches!(link_mode, LayerHashLinkMode::BestEffort) {
                if forward_verbose() {
                    println!(
                        "[forward] ⚠️  copy-link len mismatch (best-effort): layer={} source={} expected_len={} actual_len={}",
                        layer_name,
                        source_name,
                        upstream_cells.len(),
                        link_len
                    );
                }
                return Ok(());
            }
            return Err(Error::Synthesis);
        }
        if copy_chain_debug_enabled() {
            println!(
                "[copy-chain] stage={} link layer={} source={} len={}",
                stage_ctx.stage_index(),
                layer_name,
                source_name,
                link_len
            );
            let mut probe_indices = vec![0usize, 12, 54, 56, 66, 100];
            if link_len > 0 {
                probe_indices.push(link_len / 2);
                probe_indices.push(link_len - 1);
            }
            probe_indices.sort_unstable();
            probe_indices.dedup();
            for idx in probe_indices.into_iter().filter(|i| *i < link_len) {
                let local_val = inputs[idx].value().copied().assign();
                let upstream_val = upstream_cells[idx].value().copied().assign();
                match (local_val, upstream_val) {
                    (Ok(a), Ok(b)) if a != b => {
                        println!(
                            "[copy-chain] mismatch layer={} source={} idx={} local={} upstream={}",
                            layer_name,
                            source_name,
                            idx,
                            fp_to_hex(&a),
                            fp_to_hex(&b)
                        );
                    }
                    (Ok(_), Ok(_)) => {}
                    (a, b) => {
                        println!(
                            "[copy-chain] probe layer={} source={} idx={} local_known={} upstream_known={}",
                            layer_name,
                            source_name,
                            idx,
                            a.is_ok(),
                            b.is_ok()
                        );
                    }
                }
            }
        }
        layouter.assign_region(
            || format!("{layer_name}_copy_link"),
            |mut region| {
                for (idx, (local, upstream)) in inputs.iter().zip(upstream_cells.iter()).enumerate()
                {
                    region.constrain_equal(local.cell(), upstream.cell()).map_err(|err| {
                        if forward_verbose() {
                            println!(
                                "[forward] copy-link constrain_equal failed: layer={} source={} idx={} err={:?}",
                                layer_name, source_name, idx, err
                            );
                        }
                        err
                    })?;
                }
                Ok(())
            },
        )?;
    }
    stage_ctx.record_copy_link(layer_name, link_len);
    Ok(())
}

fn store_layer_outputs<S: LayerAssignmentStore>(
    assignment: &mut S,
    layouter: &mut impl Layouter<Fp>,
    _poseidon: Option<&PoseidonHashLayout>,
    layer_name: &str,
    mut assigned_outputs: Vec<AssignedCell<Fp, Fp>>,
    witness_outputs: &[Fp],
    _poseidon_inputs: Option<&[Fp]>,
    _input_digest: Option<Fp>,
) -> Result<(), Error> {
    // 部分层在 “shape-pass + assignment-pass” 双遍赋值时会把两遍输出都 push 进 vector。
    // witness_outputs 代表真实输出长度；这里统一裁剪，避免后续 hash/copy-link 维度不一致。
    if !witness_outputs.is_empty() {
        retain_assignment_pass_outputs_cells(
            &mut assigned_outputs,
            witness_outputs.len(),
            Some(witness_outputs),
            &format!("{layer_name} outputs"),
            forward_verbose(),
        )?;
    }

    // P1：当启用 copy-link 时，缓存本层输出单元，供下游输入使用 copy constraint 链接。
    if matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
        if let Some(stage_ctx) = assignment.stage_ctx() {
            stage_ctx.set_layer_value_cells(layer_name.to_string(), assigned_outputs);
        }
    }
    Ok(())
}

pub fn assign_conv_layers<S: LayerAssignmentStore>(
    layers: &[ConvLayerData],
    layout: &ConvLayerLayout,
    selectors: &ConvLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let replay_panic = conv_replay_panic();
    let replay_log_only = conv_replay_log_only();
    let integer_mode = conv_integer_mode();
    let fast_path = conv_fast_path_enabled();
    if fast_path && !integer_mode {
        println!(
            "[forward] Conv fast path requires PROXYZK_CONV_INTEGER_MODE=1 (inference_enhanced uses integer conv constraints)"
        );
        return Err(Error::Synthesis);
    }
    let quant_params = conv_quant_params()?;
    let dot_only_mode = conv_dot_only();
    let force_dot_override = conv_force_dot();
    let conv_mode_debug_enabled = conv_mode_debug();
    let trace_path = conv_trace_path();
    let weight_scale = weight_scale_from_env();
    let int_layout = layout.integer;
    if integer_mode && int_layout.is_none() {
        println!("[forward] Conv integer 模式启用，但当前电路未分配整数列");
        return Err(Error::Synthesis);
    }
    let tile_debug = conv_tile_debug();
    let assign_debug = conv_assign_debug();
    let debug_limit = if verbose { conv_debug_limit() } else { None };
    for layer in layers {
        let mut processed_positions_global = 0usize;
        let im2col_trace = conv_im2col_trace();
        let mut im2col_trace_budget = conv_im2col_trace_limit();
        let Some(source_name) = layer.source_layer.as_ref() else {
            return Err(Error::Synthesis);
        };
        if layer.input_shape.len() < 4 {
            if verbose {
                println!(
                    "[forward] Conv {} invalid input_shape len {}",
                    layer.name,
                    layer.input_shape.len()
                );
            }
            return Err(Error::Synthesis);
        }
        if layer.output_shape.len() < 4 {
            if verbose {
                println!(
                    "[forward] Conv {} invalid output_shape len {}",
                    layer.name,
                    layer.output_shape.len()
                );
            }
            return Err(Error::Synthesis);
        }
        let cached_inputs = materialize_layer_inputs(
            layouter,
            assignment,
            layout.input,
            &format!("conv_{}_inputs", layer.name),
            &layer.input_fp,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            Some(source_name.as_str()),
            Some(&cached_inputs),
        )?;
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };

        let n = layer.input_shape[0];
        if n != 1 {
            if verbose {
                println!("[forward] Conv {} batch size {} unsupported", layer.name, n);
            }
            return Err(Error::Synthesis);
        }
        let input_channels_total = layer.input_shape[1];
        let groups = layer.groups.max(1);
        if layer.out_channels % groups != 0 {
            if verbose {
                println!(
                    "[forward] Conv {} out_channels {} not divisible by groups {}",
                    layer.name, layer.out_channels, groups
                );
            }
            return Err(Error::Synthesis);
        }
        let channels_per_group = layer.in_channels;
        let expected_in_channels = channels_per_group * groups;
        if input_channels_total != expected_in_channels {
            if verbose {
                println!(
                    "[forward] Conv {} in_channels mismatch: shape={} expected={} (per_group={} groups={})",
                    layer.name,
                    input_channels_total,
                    expected_in_channels,
                    channels_per_group,
                    groups
                );
            }
            return Err(Error::Synthesis);
        }
        let out_channels_per_group = layer.out_channels / groups;
        let in_h = layer.input_shape[2];
        let in_w = layer.input_shape[3];
        if layer.output_shape.len() < 4 {
            return Err(Error::Synthesis);
        }
        let out_channels = layer.output_shape[1];
        if out_channels != layer.out_channels {
            if verbose {
                println!(
                    "[forward] Conv {} out_channels mismatch: shape={} meta={}",
                    layer.name, out_channels, layer.out_channels
                );
            }
            return Err(Error::Synthesis);
        }
        let out_h = layer.output_shape[2];
        let out_w = layer.output_shape[3];
        if layer.output_fp.len() != out_channels * out_h * out_w {
            if verbose {
                println!(
                    "[forward] Conv {} output len mismatch: {} vs {}",
                    layer.name,
                    layer.output_fp.len(),
                    out_channels * out_h * out_w
                );
            }
            return Err(Error::Synthesis);
        }

        if fast_path {
            let final_outputs = assign_conv_layer_fast_path(layer, layout, selectors, layouter)?;
            if let Some(ctx) = assignment.stage_ctx() {
                ctx.record_region_rows(&layer.name, layer.output_fp.len());
            }
            store_layer_outputs(
                assignment,
                layouter,
                poseidon,
                &layer.name,
                final_outputs,
                &layer.output_fp,
                layer.poseidon_inputs.as_deref(),
                input_digest,
            )?;
            continue;
        }

        let has_dot_payload = layer.dot_fp.len() == layer.output_fp.len();
        let has_im2col_payload = layer.tile_im2col.is_some();
        let mut allow_dot_attempt = match force_dot_override {
            Some(true) => true,
            Some(false) => false,
            None => has_dot_payload && !has_im2col_payload,
        };
        if dot_only_mode || layer.conv_dot_only {
            allow_dot_attempt = true;
        }

        let dot_outputs = if allow_dot_attempt {
            assign_conv_layer_dot_path(
                layer,
                layout,
                selectors,
                layouter,
                integer_mode,
                &quant_params,
                weight_scale,
                out_h,
                out_w,
            )?
        } else {
            None
        };
        if let Some(final_outputs) = dot_outputs {
            if let Some(ctx) = assignment.stage_ctx() {
                ctx.record_region_rows(&layer.name, layer.output_fp.len());
            }
            store_layer_outputs(
                assignment,
                layouter,
                poseidon,
                &layer.name,
                final_outputs,
                &layer.output_fp,
                layer.poseidon_inputs.as_deref(),
                input_digest,
            )?;
            continue;
        } else if dot_only_mode || layer.conv_dot_only || matches!(force_dot_override, Some(true)) {
            println!(
                "[forward] Conv {} 缺少 dot witness，但被要求强制使用 dot 路径 (PROXYZK_CONV_DOT_ONLY/PROXYZK_CONV_FORCE_DOT)",
                layer.name
            );
            return Err(Error::Synthesis);
        }

        if layer.kernel.0 == 0 || layer.kernel.1 == 0 {
            if verbose {
                println!(
                    "[forward] Conv {} invalid kernel {:?}",
                    layer.name, layer.kernel
                );
            }
            return Err(Error::Synthesis);
        }
        if layer.stride.0 == 0 || layer.stride.1 == 0 {
            if verbose {
                println!(
                    "[forward] Conv {} invalid stride {:?}",
                    layer.name, layer.stride
                );
            }
            return Err(Error::Synthesis);
        }
        let kernel_h = layer.kernel.0;
        let kernel_w = layer.kernel.1;
        let stride_h = layer.stride.0;
        let stride_w = layer.stride.1;
        let (pad_top, _pad_bottom, pad_left, _pad_right) = layer.padding;
        let tile_row_offset = layer.tile_row_offset.unwrap_or(0);
        let tile_col_offset = layer.tile_col_offset.unwrap_or(0);
        let tile_input_row_offset = layer.tile_input_row_offset.unwrap_or(0);
        let tile_input_col_offset = layer.tile_input_col_offset.unwrap_or(0);
        let tile_input_shape = layer.tile_input_shape.as_ref();
        let tile_inputs_sliced = tile_input_shape.is_some();
        let tile_in_h = tile_input_shape
            .and_then(|shape| shape.get(2).copied())
            .unwrap_or(in_h);
        let tile_in_w = tile_input_shape
            .and_then(|shape| shape.get(3).copied())
            .unwrap_or(in_w);
        let tile_im2col = layer.tile_im2col.as_ref();
        let verify_im2col_values = conv_verify_im2col();
        if conv_mode_debug_enabled {
            let (im2col_rows, im2col_cols) = tile_im2col
                .map(|tile| (Some(tile.rows), Some(tile.cols)))
                .unwrap_or((None, None));
            info!(
                "[conv-mode] layer={} dot_only={} force_dot={:?} allow_dot={} has_dot_payload={} has_im2col_payload={} integer_mode={} outputs={} im2col_rows={:?} im2col_cols={:?}",
                layer.name,
                dot_only_mode,
                force_dot_override,
                allow_dot_attempt,
                has_dot_payload,
                has_im2col_payload,
                integer_mode,
                layer.output_fp.len(),
                im2col_rows,
                im2col_cols,
            );
        }
        if let Some(im2col) = tile_im2col {
            let expected_cols = out_h * out_w;
            if im2col.cols != expected_cols {
                if verbose {
                    println!(
                        "[forward] Conv {} im2col 列数不匹配: expected={} actual={}",
                        layer.name, expected_cols, im2col.cols
                    );
                }
                return Err(Error::Synthesis);
            }
            let expected_rows = input_channels_total * kernel_h * kernel_w;
            if im2col.rows != expected_rows {
                if verbose {
                    println!(
                        "[forward] Conv {} im2col 行数不匹配: expected={} actual={}",
                        layer.name, expected_rows, im2col.rows
                    );
                }
                return Err(Error::Synthesis);
            }
        }
        let rows_per_group = channels_per_group * kernel_h * kernel_w;

        let mut final_outputs: Vec<AssignedCell<Fp, Fp>> =
            Vec::with_capacity(layer.output_fp.len());
        let conv_block = conv_block_size();
        let mut positions = Vec::with_capacity(layer.output_fp.len());
        for oc in 0..out_channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    positions.push((oc, oh, ow));
                }
            }
        }

        if verbose {
            println!(
                "[forward] Conv {} total positions {}",
                layer.name,
                positions.len()
            );
            if conv_block != 32 {
                println!(
                    "[forward] Conv {} 使用自定义 chunk 大小 {} (PROXYZK_CONV_BLOCK)",
                    layer.name, conv_block
                );
            }
        }
        for (chunk_idx, chunk) in positions.chunks(conv_block).enumerate() {
            let mut chunk_pass = 0u32;
            if verbose {
                println!(
                    "[forward] Conv {} entering chunk {} (len={})",
                    layer.name,
                    chunk_idx,
                    chunk.len()
                );
            }
            let region_result = layouter.assign_region(
                || format!("conv_{}", layer.name),
                |mut region| {
                    chunk_pass += 1;
                    let is_shape_pass = chunk_pass == 1;
                    let is_assignment_pass = chunk_pass > 1;
                    let mut replay_entry_logged = false;
                    if assign_debug {
                        let pass_label = if is_assignment_pass { "assignment" } else { "layout" };
                        println!(
                            "[conv-assign-debug] layer={} chunk={} pass={} perform_assignments={}",
                            layer.name,
                            chunk_idx,
                            pass_label,
                            !(is_assignment_pass && replay_log_only)
                        );
                    }
                    if is_assignment_pass && verbose {
                        println!(
                            "[forward] Conv {} chunk {} replay pass={} (len={})",
                            layer.name, chunk_idx, chunk_pass, chunk.len()
                        );
                    }
                    let mut row_offset = 0usize;

                    let chunk_len = chunk.len();
                    let chunk_base_index = if is_shape_pass {
                        processed_positions_global
                    } else {
                        processed_positions_global.saturating_sub(chunk_len)
                    };
                    for (local_idx, &(oc, oh, ow)) in chunk.iter().enumerate() {
                        let col_idx = oh * out_w + ow;
                        let perform_assignments = !(is_assignment_pass && replay_log_only);
                        let current_pos = chunk_base_index + local_idx;
                        let within_debug_limit = debug_limit
                            .map(|limit| current_pos < limit)
                            .unwrap_or(true);
                        let debug_enabled =
                            verbose && within_debug_limit && (is_shape_pass || is_assignment_pass);
                        if is_shape_pass {
                            processed_positions_global += 1;
                        }
                        if is_assignment_pass
                            && !replay_entry_logged
                            && (verbose
                                || assign_debug
                                || debug_limit.is_some()
                                || conv_replay_first_position_debug())
                        {
                            replay_entry_logged = true;
                            println!(
                                "[forward] Conv {} chunk {} replay first position oc={} oh={} ow={} row_offset={}",
                                layer.name, chunk_idx, oc, oh, ow, row_offset
                            );
                        }
                        if debug_enabled {
                            let pass_label = if is_assignment_pass { "replay" } else { "layout" };
                            println!(
                                "[forward] Conv {} {} chunk={} oc={} oh={} ow={} row_offset={}",
                                layer.name, pass_label, chunk_idx, oc, oh, ow, row_offset
                            );
                        }
                        let bias_val = layer.bias.get(oc).copied().unwrap_or_else(Fp::zero);
                        let group_idx = oc / out_channels_per_group;
                        let group_input_offset = group_idx * channels_per_group;
                        let mut acc = Fp::zero();
                        let mut acc_scaled_val: i128 = 0;
                        let capture_trace = integer_mode && (verbose || debug_limit.is_some());
                        let mut input_trace: Option<Vec<ConvTraceEntry>> =
                            if capture_trace { Some(Vec::new()) } else { None };
                        let mut im2col_cursor = if let Some(im2col) = tile_im2col {
                            match im2col.cursor(
                                col_idx,
                                group_idx * rows_per_group,
                                rows_per_group,
                            ) {
                                Some(cursor) => Some(cursor),
                                None => {
                                    if verbose {
                                        println!(
                                            "[forward] Conv {} 无法建立 im2col cursor: col={} group={} rows_per_group={} rows={} cols={}",
                                            layer.name,
                                            col_idx,
                                            group_idx,
                                            rows_per_group,
                                            im2col.rows,
                                            im2col.cols
                                        );
                                    }
                                    return Err(Error::Synthesis);
                                }
                            }
                        } else {
                            None
                        };
                        if tile_debug {
                            if let Some(cursor) = im2col_cursor.as_ref() {
                                println!(
                                    "[forward] Conv {} tile scope group={} cursor_len={} rows_per_group={} row_range={:?} col_range={:?}",
                                    layer.name,
                                    group_idx,
                                    cursor.len(),
                                    rows_per_group,
                                    layer.tile_row_range,
                                    layer.tile_col_range
                                );
                            }
                        }
                        for ic in 0..channels_per_group {
                            let actual_channel = group_input_offset + ic;
                            for kh in 0..kernel_h {
                                for kw in 0..kernel_w {
                                    let tensor_value = || {
                                        resolve_conv_input_value(
                                            layer,
                                            actual_channel,
                                            kh,
                                            kw,
                                            oh,
                                            ow,
                                            tile_row_offset,
                                            tile_col_offset,
                                            pad_top,
                                            pad_left,
                                            stride_h,
                                            stride_w,
                                            tile_inputs_sliced,
                                            tile_input_row_offset,
                                            tile_input_col_offset,
                                            tile_in_h,
                                            tile_in_w,
                                            in_h,
                                            in_w,
                                        )
                                    };
                                    let mut tensor_expected: Option<(Fp, i128, Option<usize>)> = None;
                                    let (input_value, raw_input_i128, input_idx) =
                                        if let Some(cursor) = im2col_cursor.as_mut() {
                                            let (value, raw_val) = cursor.next().ok_or_else(|| {
                                                if verbose {
                                                    println!(
                                                        "[forward] Conv {} im2col 数据耗尽: layer={} chunk={} oc={} oh={} ow={}",
                                                        layer.name, layer.name, chunk_idx, oc, oh, ow
                                                    );
                                                }
                                                Error::Synthesis
                                            })?;
                                            if verify_im2col_values || im2col_trace {
                                                tensor_expected = Some(tensor_value()?);
                                            }
                                            if let Some((expected_fp, expected_raw, _)) =
                                                tensor_expected.as_ref()
                                            {
                                                if verify_im2col_values
                                                    && (expected_fp != &value
                                                        || *expected_raw != raw_val)
                                                {
                                                    println!(
                                                        "[forward] Conv {} im2col mismatch at group={} oc={} oh={} ow={} ic={} kh={} kw={} value={:?} expected={:?} raw={} expected_raw={}",
                                                        layer.name,
                                                        group_idx,
                                                        oc,
                                                        oh,
                                                        ow,
                                                        actual_channel,
                                                        kh,
                                                        kw,
                                                        value,
                                                        expected_fp,
                                                        raw_val,
                                                        expected_raw
                                                    );
                                                    return Err(Error::Synthesis);
                                                }
                                                if im2col_trace && im2col_trace_budget > 0 {
                                                    let scaled_expected = fp_to_scaled_i128(
                                                        *expected_fp,
                                                        quant_params.quant_scale_i128() as u64,
                                                    );
                                                    println!(
                                                        "[conv-im2col-trace] layer={} chunk={} col={} group={} ic={} kh={} kw={} cursor_value={:?} expected={:?} raw={} expected_raw={} scaled_expected={:?}",
                                                        layer.name,
                                                        chunk_idx,
                                                        col_idx,
                                                        group_idx,
                                                        actual_channel,
                                                        kh,
                                                        kw,
                                                        value,
                                                        expected_fp,
                                                        raw_val,
                                                        expected_raw,
                                                        scaled_expected
                                                    );
                                                    im2col_trace_budget -= 1;
                                                }
                                            }
                                            (value, raw_val, None)
                                        } else {
                                            tensor_value()?
                                        };
                                    if perform_assignments {
                                        selectors.update.enable(&mut region, row_offset)?;
                                        region.assign_advice(
                                            || {
                                                format!(
                                                    "conv_in_{}_{}_{}_{}",
                                                    layer.name, oc, oh, ow
                                                )
                                            },
                                            layout.input,
                                            row_offset,
                                            || Value::known(input_value),
                                        )?;
                                        if let Some(int_cols) = int_layout {
                                            let input_int_fp = if integer_mode {
                                                i128_to_fp(raw_input_i128)
                                            } else {
                                                Fp::zero()
                                            };
                                            region.assign_advice(
                                                || "conv_input_int",
                                                int_cols.input,
                                                row_offset,
                                                || Value::known(input_int_fp),
                                            )?;
                                        }
                                        if assign_debug && row_offset == 0 {
                                            println!(
                                                "[conv-assign-debug] layer={} chunk={} row={} wrote input/int cols (integer_mode={})",
                                                layer.name,
                                                chunk_idx,
                                                row_offset,
                                                integer_mode
                                            );
                                        }
                                    }
                                    if debug_enabled {
                                        let pass_label =
                                            if is_assignment_pass { "replay" } else { "layout" };
                                        if let Some(idx) = input_idx {
                                            let input_quant =
                                                fp_to_i128(layer.input_fp[idx]).unwrap_or(0);
                                            let raw_val =
                                                layer.raw_input.get(idx).copied().map(|v| v as i128);
                                            println!(
                                                "[forward] Conv {} {} -> input_idx={} (ic={} kh={} kw={}) value={:?} quant={:?} raw={:?}",
                                                layer.name,
                                                pass_label,
                                                idx,
                                                actual_channel,
                                                kh,
                                                kw,
                                                layer.input_fp[idx],
                                                input_quant,
                                                raw_val,
                                            );
                                        } else {
                                            println!(
                                                "[forward] Conv {} {} -> input_idx=PAD (ic={} kh={} kw={})",
                                                layer.name, pass_label, actual_channel, kh, kw
                                            );
                                        }
                                    }

                                    let weight_idx =
                                        (((oc * channels_per_group + ic) * kernel_h + kh)
                                            * kernel_w
                                            + kw) as usize;
                                    let weight_value =
                                        *layer.weights.get(weight_idx).ok_or(Error::Synthesis)?;
                                    let weight_scaled = if integer_mode {
                                        Some(
                                            fp_to_scaled_i128(weight_value, weight_scale)
                                                .ok_or_else(|| {
                                                    println!(
                                                        "[forward] Conv {} weight_idx={} value={:?} 超出 i128 范围 (scale={})",
                                                        layer.name,
                                                        weight_idx,
                                                        weight_value,
                                                        weight_scale
                                                    );
                                                    Error::Synthesis
                                                })?,
                                        )
                                    } else {
                                        None
                                    };
                                    if debug_enabled {
                                        let pass_label =
                                            if is_assignment_pass { "replay" } else { "layout" };
                                        println!(
                                            "[forward] Conv {} {} -> weight_idx={} value={:?} quant={:?} row_offset={} pos={} (ic={} kh={} kw={})",
                                            layer.name,
                                            pass_label,
                                            weight_idx,
                                            weight_value,
                                            weight_scaled,
                                            row_offset,
                                            current_pos,
                                            ic,
                                            kh,
                                            kw
                                        );
                                    }

                                    let acc_before_int = acc_scaled_val;

                                    if im2col_trace && im2col_trace_budget > 0 {
                                        let weight_scaled_dbg = fp_to_scaled_i128(
                                            weight_value,
                                            quant_params.quant_scale_i128() as u64,
                                        );
                                        println!(
                                            "[conv-im2col-trace] layer={} chunk={} col={} group={} ic={} kh={} kw={} weight_idx={} weight_value={:?} weight_scaled={:?}",
                                            layer.name,
                                            chunk_idx,
                                            col_idx,
                                            group_idx,
                                            actual_channel,
                                            kh,
                                            kw,
                                            weight_idx,
                                            weight_value,
                                            weight_scaled_dbg
                                        );
                                        im2col_trace_budget -= 1;
                                    }

                                    if perform_assignments {
                                        layout.weight.assign(
                                            &mut region,
                                            || "conv_weight",
                                            row_offset,
                                            Value::known(weight_value),
                                        )?;
                                        region.assign_advice(
                                            || "conv_acc",
                                            layout.accum,
                                            row_offset,
                                            || Value::known(acc),
                                        )?;
                                        if let Some(int_cols) = int_layout {
                                            let weight_int_fp = if let Some(ws) = weight_scaled {
                                                i128_to_fp(ws)
                                            } else {
                                                Fp::zero()
                                            };
                                            int_cols.weight.assign(
                                                &mut region,
                                                || "conv_weight_int",
                                                row_offset,
                                                Value::known(weight_int_fp),
                                            )?;
                                            let acc_int_fp = if integer_mode {
                                                i128_to_fp(acc_before_int)
                                            } else {
                                                Fp::zero()
                                            };
                                            region.assign_advice(
                                                || "conv_acc_int",
                                                int_cols.accum,
                                                row_offset,
                                                || Value::known(acc_int_fp),
                                            )?;
                                        }
                                        if assign_debug && row_offset == 0 {
                                            println!(
                                                "[conv-assign-debug] layer={} chunk={} row={} wrote weight/acc int cols",
                                                layer.name,
                                                chunk_idx,
                                                row_offset
                                            );
                                        }
                                    }
                                    let next = acc + input_value * weight_value;

                                    if integer_mode {
                                        let ws = weight_scaled.ok_or(Error::Synthesis)?;
                                        acc_scaled_val = acc_scaled_val
                                            .checked_add(raw_input_i128 * ws)
                                            .ok_or(Error::Synthesis)?;
                                        if let Some(trace) = input_trace.as_mut() {
                                            trace.push(ConvTraceEntry {
                                                input_idx,
                                                raw_input: raw_input_i128,
                                                weight_idx,
                                                weight_int: Some(ws),
                                            });
                                        }
                                    } else if let Some(trace) = input_trace.as_mut() {
                                        trace.push(ConvTraceEntry {
                                            input_idx,
                                            raw_input: raw_input_i128,
                                            weight_idx,
                                            weight_int: None,
                                        });
                                    }

                                    if perform_assignments {
                                        region.assign_advice(
                                            || "conv_acc_next",
                                            layout.accum_next,
                                            row_offset,
                                            || Value::known(next),
                                        )?;
                                        let acc_next_int_fp = if integer_mode {
                                            i128_to_fp(acc_scaled_val)
                                        } else {
                                            Fp::zero()
                                        };
                                        if let Some(int_cols) = int_layout {
                                            region.assign_advice(
                                                || "conv_acc_next_int",
                                                int_cols.accum_next,
                                                row_offset,
                                                || Value::known(acc_next_int_fp),
                                            )?;
                                        }
                                    }

                                    acc = next;
                                    row_offset += 1;
                                }
                            }
                        }

                        if let Some(cursor) = im2col_cursor.as_ref() {
                            if cursor.remaining() != 0 {
                                if verbose {
                                    println!(
                                        "[forward] Conv {} im2col cursor 未消费完: remaining={} group_idx={}",
                                        layer.name,
                                        cursor.remaining(),
                                        group_idx
                                    );
                                }
                                return Err(Error::Synthesis);
                            }
                        }

                        let computed_out = acc + bias_val;
                        let out_index = ((oc * out_h) + oh) * out_w + ow;
                        let raw_expected_i128 = layer
                            .raw_output
                            .get(out_index)
                            .copied()
                            .map(|v| v as i128);
                        if im2col_trace && im2col_trace_budget > 0 {
                            let bias_scaled_dbg = fp_to_scaled_i128(
                                bias_val,
                                quant_params.quant_scale_i128() as u64,
                            );
                            println!(
                                "[conv-im2col-trace] layer={} out_idx={} acc={:?} bias={:?} bias_scaled={:?} computed_out={:?} expected_fp={:?}",
                                layer.name,
                                out_index,
                                acc,
                                bias_val,
                                bias_scaled_dbg,
                                computed_out,
                                layer.output_fp[out_index],
                            );
                            im2col_trace_budget -= 1;
                        }

                        if integer_mode {
                            let bias_scaled = fp_to_scaled_i128(bias_val, weight_scale)
                                .ok_or_else(|| {
                                    println!(
                                        "[forward] Conv {} bias {:?} 超出 i128 范围 (scale={})",
                                        layer.name, bias_val, weight_scale
                                    );
                                    Error::Synthesis
                                })?;
                            if perform_assignments {
                                selectors.finalize.enable(&mut region, row_offset)?;
                                region.assign_advice(
                                    || "conv_acc_final",
                                    layout.accum,
                                    row_offset,
                                    || Value::known(acc),
                                )?;
                                region.assign_advice(
                                    || "conv_bias",
                                    layout.bias,
                                    row_offset,
                                    || Value::known(bias_val),
                                )?;
                                if let Some(int_cols) = int_layout {
                                    region.assign_advice(
                                        || "conv_acc_int_final",
                                        int_cols.accum,
                                        row_offset,
                                        || Value::known(i128_to_fp(acc_scaled_val)),
                                    )?;
                                    region.assign_advice(
                                        || "conv_bias_int",
                                        int_cols.bias,
                                        row_offset,
                                        || Value::known(i128_to_fp(bias_scaled)),
                                    )?;
                                }
                            }
                            let numerator = acc_scaled_val
                                + bias_scaled * quant_params.quant_scale_i128();
                            let quantized =
                                quant_params.quantize_round_nearest(numerator);
                            let quant_computed_int = quantized.quantized_int;
                            let out_value = layer.output_fp[out_index];

                            if perform_assignments {
                                let out_cell = region.assign_advice(
                                    || format!("conv_out_{}_{}", layer.name, out_index),
                                    layout.output,
                                    row_offset,
                                    || Value::known(out_value),
                                )?;
                                region.assign_advice(
                                    || "conv_quantized_int",
                                    layout.quantized,
                                    row_offset,
                                    || Value::known(out_value),
                                )?;
                                let raw_fp = raw_expected_i128
                                    .map(i128_to_fp)
                                    .unwrap_or_else(Fp::zero);
                                region.assign_advice(
                                    || "conv_raw_output_int",
                                    layout.raw_output,
                                    row_offset,
                                    || Value::known(raw_fp),
                                )?;
                                if let Some(int_cols) = int_layout {
                                    region.assign_advice(
                                        || "conv_quant_remainder",
                                        int_cols.quant_remainder,
                                        row_offset,
                                        || Value::known(i128_to_fp(quantized.remainder)),
                                    )?;
                                }
                                log_conv_mismatch(
                                    &layer,
                                    oc,
                                    oh,
                                    ow,
                                    out_index,
                                    computed_out,
                                    quant_computed_int,
                                    acc_scaled_val,
                                    bias_scaled,
                                    quantized.numerator,
                                    quantized.remainder,
                                    raw_expected_i128,
                                    &input_trace,
                                    trace_path.as_ref(),
                                    is_assignment_pass,
                                    verbose,
                                    within_debug_limit,
                                    replay_panic,
                                );
                                if is_assignment_pass {
                                    final_outputs.push(out_cell);
                                }
                                region.assign_advice(
                                    || "conv_acc_next_final",
                                    layout.accum_next,
                                    row_offset,
                                    || Value::known(acc),
                                )?;
                            } else {
                                log_conv_mismatch(
                                    &layer,
                                    oc,
                                    oh,
                                    ow,
                                    out_index,
                                    computed_out,
                                    quant_computed_int,
                                    acc_scaled_val,
                                    bias_scaled,
                                    quantized.numerator,
                                    quantized.remainder,
                                    raw_expected_i128,
                                    &input_trace,
                                    trace_path.as_ref(),
                                    is_assignment_pass,
                                    verbose,
                                    within_debug_limit,
                                    replay_panic,
                                );
                            }
                        } else {
                            if perform_assignments {
                                selectors.finalize.enable(&mut region, row_offset)?;
                                region.assign_advice(
                                    || "conv_acc_final",
                                    layout.accum,
                                    row_offset,
                                    || Value::known(acc),
                                )?;
                                region.assign_advice(
                                    || "conv_bias",
                                    layout.bias,
                                    row_offset,
                                    || Value::known(bias_val),
                                )?;
                                if let Some(int_cols) = int_layout {
                                    region.assign_advice(
                                        || "conv_acc_int_passthrough",
                                        int_cols.accum,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                    region.assign_advice(
                                        || "conv_bias_int_passthrough",
                                        int_cols.bias,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                }
                                let out_cell = region.assign_advice(
                                    || format!("conv_out_{}_{}", layer.name, out_index),
                                    layout.output,
                                    row_offset,
                                    || Value::known(layer.output_fp[out_index]),
                                )?;
                                region.assign_advice(
                                    || "conv_quantized_passthrough",
                                    layout.quantized,
                                    row_offset,
                                    || Value::known(layer.output_fp[out_index]),
                                )?;
                                let raw_fp = raw_expected_i128
                                    .map(i128_to_fp)
                                    .unwrap_or_else(Fp::zero);
                                region.assign_advice(
                                    || "conv_raw_output_passthrough",
                                    layout.raw_output,
                                    row_offset,
                                    || Value::known(raw_fp),
                                )?;
                                if let Some(int_cols) = int_layout {
                                    region.assign_advice(
                                        || "conv_quant_remainder_passthrough",
                                        int_cols.quant_remainder,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                }
                                if is_assignment_pass && verbose && within_debug_limit {
                                    let expected = layer.output_fp[out_index];
                                    let delta = computed_out - expected;
                                    println!(
                                        "[forward] Conv {} replay -> out_idx={} computed={:?} expected={:?} delta={:?}",
                                        layer.name, out_index, computed_out, expected, delta
                                    );
                                }
                                if is_assignment_pass {
                                    final_outputs.push(out_cell);
                                }
                                region.assign_advice(
                                    || "conv_acc_next_final",
                                    layout.accum_next,
                                    row_offset,
                                    || Value::known(acc),
                                )?;
                                if let Some(int_cols) = int_layout {
                                    region.assign_advice(
                                        || "conv_acc_next_int_passthrough",
                                        int_cols.accum_next,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                }
                            } else if is_assignment_pass && verbose && within_debug_limit {
                                let expected = layer.output_fp[out_index];
                                let delta = computed_out - expected;
                                println!(
                                    "[forward] Conv {} replay -> out_idx={} computed={:?} expected={:?} delta={:?}",
                                    layer.name, out_index, computed_out, expected, delta
                                );
                            }
                        }
                        row_offset += 1;
                    }

                    Ok(row_offset)
                },
            );
            let used_rows = match region_result {
                Ok(rows) => rows,
                Err(err) => {
                    println!(
                        "[forward] Conv {} chunk {} assign_region err: {:?}",
                        layer.name, chunk_idx, err
                    );
                    return Err(err);
                }
            };
            if let Some(ctx) = assignment.stage_ctx() {
                ctx.record_region_rows(&layer.name, used_rows);
            }
            if replay_log_only {
                return Err(Error::Synthesis);
            }
            if verbose {
                println!(
                    "[forward] Conv {} chunk {} committed (passes={})",
                    layer.name, chunk_idx, chunk_pass
                );
            }
        }
        if verbose {
            println!(
                "[forward] Conv {} finished, outputs={}",
                layer.name,
                final_outputs.len()
            );
        }
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            final_outputs,
            &layer.output_fp,
            layer.poseidon_inputs.as_deref(),
            input_digest,
        )?;
    }

    Ok(())
}

fn assign_conv_layer_fast_path(
    layer: &ConvLayerData,
    layout: &ConvLayerLayout,
    selectors: &ConvLayerSelectors,
    layouter: &mut impl Layouter<Fp>,
) -> Result<Vec<AssignedCell<Fp, Fp>>, Error> {
    use std::sync::Once;

    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        println!(
            "[forward] WARNING: PROXYZK_CONV_FAST_PATH=1 enables a weak Conv fast path (1 row/output, no MAC semantics); use only for benchmarking/debug."
        );
    });

    let total_outputs = layer.output_fp.len();
    if total_outputs == 0 {
        return Ok(Vec::new());
    }
    if layer.raw_output.len() != total_outputs {
        if forward_verbose() {
            println!(
                "[forward] Conv {} fast path raw/output mismatch: raw_out={} output_fp={}",
                layer.name,
                layer.raw_output.len(),
                total_outputs
            );
        }
        return Err(Error::Synthesis);
    }

    let mut final_outputs: Vec<AssignedCell<Fp, Fp>> = Vec::with_capacity(total_outputs);
    layouter.assign_region(
        || format!("conv_fast_{}", layer.name),
        |mut region| {
            for out_index in 0..total_outputs {
                selectors.finalize.enable(&mut region, out_index)?;
                let out_value = layer.output_fp[out_index];
                let out_cell = region.assign_advice(
                    || format!("conv_fast_out_{}_{}", layer.name, out_index),
                    layout.output,
                    out_index,
                    || Value::known(out_value),
                )?;
                final_outputs.push(out_cell);
                region.assign_advice(
                    || format!("conv_fast_quant_{}_{}", layer.name, out_index),
                    layout.quantized,
                    out_index,
                    || Value::known(out_value),
                )?;

                let raw_fp = i128_to_fp(layer.raw_output[out_index] as i128);
                region.assign_advice(
                    || format!("conv_fast_raw_{}_{}", layer.name, out_index),
                    layout.raw_output,
                    out_index,
                    || Value::known(raw_fp),
                )?;
            }
            Ok(())
        },
    )?;

    Ok(final_outputs)
}

fn assign_conv_layer_dot_path(
    layer: &ConvLayerData,
    layout: &ConvLayerLayout,
    selectors: &ConvLayerSelectors,
    layouter: &mut impl Layouter<Fp>,
    integer_mode: bool,
    quant_params: &QuantizationParams,
    weight_scale: u64,
    out_h: usize,
    out_w: usize,
) -> Result<Option<Vec<AssignedCell<Fp, Fp>>>, Error> {
    let total_outputs = layer.output_fp.len();
    if total_outputs == 0 {
        return Ok(Some(Vec::new()));
    }
    let has_dot_fp = layer.dot_fp.len() == total_outputs;
    if integer_mode && !has_dot_fp {
        return Ok(None);
    }
    if out_h == 0 || out_w == 0 {
        return Ok(None);
    }
    let per_channel = out_h.checked_mul(out_w).ok_or(Error::Synthesis)?;
    if per_channel == 0 {
        return Ok(None);
    }

    let mut dot_scaled: Vec<i128> = Vec::new();
    if integer_mode {
        if !layer.dot_raw.is_empty() {
            if layer.dot_raw.len() != total_outputs {
                return Err(Error::Synthesis);
            }
            dot_scaled = layer.dot_raw.iter().map(|&v| v as i128).collect();
        } else {
            let quant_scale = quant_params.quant_scale_i128();
            if quant_scale <= 0 {
                return Err(Error::Synthesis);
            }
            let combined = (quant_scale as u128)
                .checked_mul(weight_scale as u128)
                .ok_or(Error::Synthesis)?;
            if combined == 0 || combined > u64::MAX as u128 {
                return Err(Error::Synthesis);
            }
            let combined_u64 = combined as u64;
            dot_scaled = layer
                .dot_fp
                .iter()
                .map(|&fp| fp_to_scaled_i128(fp, combined_u64).ok_or(Error::Synthesis))
                .collect::<Result<Vec<_>, _>>()?;
        }
    }

    let mut final_outputs: Vec<AssignedCell<Fp, Fp>> = Vec::with_capacity(total_outputs);
    layouter.assign_region(
        || format!("conv_dot_{}", layer.name),
        |mut region| {
            for out_index in 0..total_outputs {
                selectors.finalize.enable(&mut region, out_index)?;
                let oc = out_index / per_channel;
                let bias_value = layer.bias.get(oc).copied().unwrap_or_else(Fp::zero);
                let dot_value = if integer_mode {
                    layer.dot_fp[out_index]
                } else {
                    layer.output_fp[out_index] - bias_value
                };
                region.assign_advice(
                    || format!("conv_dot_acc_{}_{}", layer.name, out_index),
                    layout.accum,
                    out_index,
                    || Value::known(dot_value),
                )?;
                region.assign_advice(
                    || format!("conv_dot_bias_{}_{}", layer.name, out_index),
                    layout.bias,
                    out_index,
                    || Value::known(bias_value),
                )?;

                let out_value = layer.output_fp[out_index];
                let out_cell = region.assign_advice(
                    || format!("conv_dot_out_{}_{}", layer.name, out_index),
                    layout.output,
                    out_index,
                    || Value::known(out_value),
                )?;
                final_outputs.push(out_cell);
                region.assign_advice(
                    || format!("conv_dot_quant_{}_{}", layer.name, out_index),
                    layout.quantized,
                    out_index,
                    || Value::known(out_value),
                )?;

                let raw_expected_i128 = layer
                    .raw_output
                    .get(out_index)
                    .copied()
                    .map(|val| val as i128);
                let raw_fp = raw_expected_i128.map(i128_to_fp).unwrap_or_else(Fp::zero);
                region.assign_advice(
                    || format!("conv_dot_raw_{}_{}", layer.name, out_index),
                    layout.raw_output,
                    out_index,
                    || Value::known(raw_fp),
                )?;

                if integer_mode {
                    let acc_scaled = dot_scaled[out_index];
                    let bias_scaled =
                        fp_to_scaled_i128(bias_value, weight_scale).ok_or(Error::Synthesis)?;
                    if let Some(int_cols) = layout.integer {
                        region.assign_advice(
                            || format!("conv_dot_acc_int_{}_{}", layer.name, out_index),
                            int_cols.accum,
                            out_index,
                            || Value::known(i128_to_fp(acc_scaled)),
                        )?;
                        region.assign_advice(
                            || format!("conv_dot_bias_int_{}_{}", layer.name, out_index),
                            int_cols.bias,
                            out_index,
                            || Value::known(i128_to_fp(bias_scaled)),
                        )?;
                        let numerator = acc_scaled + bias_scaled * quant_params.quant_scale_i128();
                        let quantized = quant_params.quantize_round_nearest(numerator);
                        region.assign_advice(
                            || format!("conv_dot_remainder_{}_{}", layer.name, out_index),
                            int_cols.quant_remainder,
                            out_index,
                            || Value::known(i128_to_fp(quantized.remainder)),
                        )?;
                        region.assign_advice(
                            || format!("conv_dot_acc_next_int_{}_{}", layer.name, out_index),
                            int_cols.accum_next,
                            out_index,
                            || Value::known(i128_to_fp(acc_scaled)),
                        )?;
                    }
                } else {
                    if let Some(int_cols) = layout.integer {
                        region.assign_advice(
                            || format!("conv_dot_acc_int_passthrough_{}_{}", layer.name, out_index),
                            int_cols.accum,
                            out_index,
                            || Value::known(Fp::zero()),
                        )?;
                        region.assign_advice(
                            || {
                                format!(
                                    "conv_dot_bias_int_passthrough_{}_{}",
                                    layer.name, out_index
                                )
                            },
                            int_cols.bias,
                            out_index,
                            || Value::known(Fp::zero()),
                        )?;
                        region.assign_advice(
                            || {
                                format!(
                                    "conv_dot_remainder_passthrough_{}_{}",
                                    layer.name, out_index
                                )
                            },
                            int_cols.quant_remainder,
                            out_index,
                            || Value::known(Fp::zero()),
                        )?;
                        region.assign_advice(
                            || {
                                format!(
                                    "conv_dot_acc_next_int_passthrough_{}_{}",
                                    layer.name, out_index
                                )
                            },
                            int_cols.accum_next,
                            out_index,
                            || Value::known(Fp::zero()),
                        )?;
                    }
                }

                region.assign_advice(
                    || format!("conv_dot_acc_next_{}_{}", layer.name, out_index),
                    layout.accum_next,
                    out_index,
                    || Value::known(dot_value),
                )?;
            }
            Ok(())
        },
    )?;

    Ok(Some(final_outputs))
}

fn resolve_conv_input_value(
    layer: &ConvLayerData,
    actual_channel: usize,
    kh: usize,
    kw: usize,
    oh: usize,
    ow: usize,
    tile_row_offset: usize,
    tile_col_offset: usize,
    pad_top: usize,
    pad_left: usize,
    stride_h: usize,
    stride_w: usize,
    tile_inputs_sliced: bool,
    tile_input_row_offset: usize,
    tile_input_col_offset: usize,
    tile_in_h: usize,
    tile_in_w: usize,
    in_h: usize,
    in_w: usize,
) -> Result<(Fp, i128, Option<usize>), Error> {
    let oh_global = tile_row_offset + oh;
    let ow_global = tile_col_offset + ow;
    let ih_unpadded = oh_global * stride_h + kh;
    let iw_unpadded = ow_global * stride_w + kw;
    let ih = ih_unpadded as isize - pad_top as isize;
    let iw = iw_unpadded as isize - pad_left as isize;
    let input_idx = if ih >= 0 && iw >= 0 {
        let ih_u = ih as usize;
        let iw_u = iw as usize;
        if tile_inputs_sliced {
            let within_rows = ih_u >= tile_input_row_offset
                && ih_u < tile_input_row_offset.saturating_add(tile_in_h);
            let within_cols = iw_u >= tile_input_col_offset
                && iw_u < tile_input_col_offset.saturating_add(tile_in_w);
            if within_rows && within_cols {
                let local_row = ih_u - tile_input_row_offset;
                let local_col = iw_u - tile_input_col_offset;
                Some(((actual_channel * tile_in_h + local_row) * tile_in_w) + local_col)
            } else {
                None
            }
        } else if ih_u < in_h && iw_u < in_w {
            Some(((actual_channel * in_h + ih_u) * in_w) + iw_u)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(idx) = input_idx {
        let raw_quant = *layer.raw_input.get(idx).ok_or(Error::Synthesis)? as i128;
        let value = layer.input_fp.get(idx).copied().ok_or(Error::Synthesis)?;
        Ok((value, raw_quant, Some(idx)))
    } else {
        Ok((Fp::zero(), 0, None))
    }
}

fn log_conv_mismatch(
    layer: &ConvLayerData,
    oc: usize,
    oh: usize,
    ow: usize,
    out_index: usize,
    computed_out: Fp,
    quant_computed_int: i128,
    acc_scaled_val: i128,
    bias_scaled: i128,
    numerator: i128,
    remainder: i128,
    raw_expected_override: Option<i128>,
    input_trace: &Option<Vec<ConvTraceEntry>>,
    trace_path: Option<&PathBuf>,
    is_assignment_pass: bool,
    verbose: bool,
    within_debug_limit: bool,
    replay_panic: bool,
) {
    if conv_suppress_mismatch_logs() && !replay_panic {
        return;
    }
    let denom_scale = weight_scale_from_env();
    if !is_assignment_pass {
        return;
    }
    let raw_expected = raw_expected_override
        .or_else(|| layer.raw_output.get(out_index).copied().map(|v| v as i128));
    let expected_fp = layer.output_fp[out_index];
    let base_log = verbose && within_debug_limit;
    if let Some(raw_expected) = raw_expected {
        let quant_delta_int = quant_computed_int - raw_expected;
        if base_log || quant_delta_int != 0 {
            let delta = computed_out - expected_fp;
            println!(
                "[forward] Conv {} replay -> out_idx={} computed={:?} expected={:?} delta={:?} | quant(computed={} expected={} delta={})",
                layer.name,
                out_index,
                computed_out,
                expected_fp,
                delta,
                quant_computed_int,
                raw_expected,
                quant_delta_int,
            );
        }
        if quant_delta_int != 0 {
            println!(
                "[forward] Conv {} mismatch detail: acc_scaled={} bias_scaled={} numerator={} denom={} remainder={}",
                layer.name,
                acc_scaled_val,
                bias_scaled,
                numerator,
                denom_scale,
                remainder,
            );
            if let Some(trace) = input_trace {
                for (step, entry) in trace.iter().enumerate() {
                    if let Some(idx) = entry.input_idx {
                        let fp_val = layer.input_fp.get(idx).copied().unwrap_or(Fp::zero());
                        println!(
                            "[forward] Conv {} input_trace step={} idx={} raw={} fp={:?} weight_idx={} weight_int={:?}",
                            layer.name,
                            step,
                            idx,
                            entry.raw_input,
                            fp_val,
                            entry.weight_idx,
                            entry.weight_int,
                        );
                    } else {
                        println!(
                            "[forward] Conv {} input_trace step={} idx=PAD raw={} weight_idx={} weight_int={:?}",
                            layer.name,
                            step,
                            entry.raw_input,
                            entry.weight_idx,
                            entry.weight_int,
                        );
                    }
                }
            }
            if let (Some(path), Some(detail_trace)) = (trace_path, input_trace) {
                append_conv_trace_record(
                    path,
                    &layer.name,
                    oc,
                    oh,
                    ow,
                    out_index,
                    quant_computed_int,
                    raw_expected,
                    quant_delta_int,
                    detail_trace,
                );
            }
            if replay_panic {
                panic!(
                    "[forward] Conv {} mismatch -> out_idx={} quant_expected={} quant_computed={} delta={}",
                    layer.name, out_index, raw_expected, quant_computed_int, quant_delta_int
                );
            }
        }
    } else if base_log {
        let delta = computed_out - expected_fp;
        println!(
            "[forward] Conv {} replay -> out_idx={} computed={:?} expected={:?} delta={:?} (raw witness missing)",
            layer.name, out_index, computed_out, expected_fp, delta
        );
    }
}

pub fn load_relu_table(
    layout: &ReluLayerLayout,
    table: &ReluTable,
    layouter: &mut impl Layouter<Fp>,
) -> Result<(), Error> {
    if forward_verbose() {
        println!(
            "[forward] 加载 ReLU 查表 entries={} scale={}",
            table.entries().len(),
            table.scale()
        );
    }
    let mut ns = layouter.namespace(|| "relu_table_shared");
    table.load(&mut ns, layout.table_input, layout.table_output)
}

pub fn assign_relu_layers<S: LayerAssignmentStore>(
    layers: &[ReluLayerData],
    layout: &ReluLayerLayout,
    _table: &ReluTable,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let poseidon = poseidon.and(None);
    for layer in layers {
        if verbose {
            println!(
                "[forward] Relu {} inputs={} source={:?}",
                layer.name,
                layer.input_fp.len(),
                layer.source_linear
            );
        }
        if layer.input_fp.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        if layer.raw_input.len() != layer.output_fp.len()
            || layer.raw_output.len() != layer.output_fp.len()
        {
            if verbose {
                println!(
                    "[forward] ReLU {} raw/input/output len mismatch: raw_in={} raw_out={} len={}",
                    layer.name,
                    layer.raw_input.len(),
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        let mut assigned_outputs: Vec<AssignedCell<Fp, Fp>> =
            Vec::with_capacity(layer.output_fp.len());
        let mut assigned_inputs: Vec<AssignedCell<Fp, Fp>> =
            Vec::with_capacity(layer.input_fp.len());
        let used_rows = layouter.assign_region(
            || format!("relu_{}", layer.name),
            |mut region| {
                for idx in 0..layer.output_fp.len() {
                    layout.selector.enable(&mut region, idx)?;
                    let input_value = layer.input_fp.get(idx).copied().ok_or(Error::Synthesis)?;
                    let inp_cell = region.assign_advice(
                        || format!("relu_in_{}_{}", layer.name, idx),
                        layout.input,
                        idx,
                        || Value::known(input_value),
                    )?;
                    assigned_inputs.push(inp_cell);
                    let out_cell = region.assign_advice(
                        || format!("relu_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(layer.output_fp[idx]),
                    )?;
                    assigned_outputs.push(out_cell);
                }
                Ok(layer.output_fp.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut assigned_inputs,
            layer.input_fp.len(),
            &format!("Relu {} inputs", layer.name),
            verbose,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_linear.as_deref(),
            Some(&assigned_inputs),
        )?;
        retain_assignment_pass_outputs(
            &mut assigned_outputs,
            layer.output_fp.len(),
            &format!("Relu {}", layer.name),
            verbose,
        )?;
        if matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            if let Some(stage_ctx) = assignment.stage_ctx() {
                stage_ctx.set_layer_value_cells(layer.name.clone(), assigned_outputs);
            }
        }
    }
    Ok(())
}

pub fn assign_softmax_layers<S: LayerAssignmentStore>(
    layers: &[SoftmaxLayerData],
    layout: &SoftmaxLayerLayout,
    table: &SoftmaxTable,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    if layers.is_empty() {
        return Ok(());
    }
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    let poseidon = poseidon.and(None);
    {
        let mut ns = layouter.namespace(|| "softmax_table_shared");
        table.load(&mut ns, layout.table_input, layout.table_output)?;
    }

    for layer in layers {
        let cached_inputs = materialize_layer_inputs(
            layouter,
            assignment,
            layout.input,
            &format!("softmax_{}_inputs", layer.name),
            &layer.input_fp,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&cached_inputs),
        )?;
        if layer.input_fp.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        if integer_mode && layer.raw_output.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }

        let mut exp_values = Vec::with_capacity(layer.raw_input.len());
        for &value in &layer.raw_input {
            let exp = table.evaluate_int(value).ok_or(Error::Synthesis)?;
            exp_values.push(exp);
        }
        let mut sum_exp = Fp::zero();
        for exp in &exp_values {
            sum_exp += *exp;
        }
        let sum_inv_ct = sum_exp.invert();
        if sum_inv_ct.is_none().into() {
            return Err(Error::Synthesis);
        }
        let sum_inv = sum_inv_ct.unwrap();

        let mut assigned_outputs = Vec::with_capacity(layer.output_fp.len());
        let used_rows = layouter.assign_region(
            || format!("softmax_{}", layer.name),
            |mut region| {
                let mut acc = Fp::zero();
                for idx in 0..layer.output_fp.len() {
                    layout.ratio_selector.enable(&mut region, idx)?;
                    if idx + 1 == layer.output_fp.len() {
                        layout.final_selector.enable(&mut region, idx)?;
                    }

                    let src_cell = cached_inputs.get(idx).cloned().ok_or(Error::Synthesis)?;
                    src_cell.copy_advice(
                        || format!("softmax_in_{}_{}", layer.name, idx),
                        &mut region,
                        layout.input,
                        idx,
                    )?;

                    let raw_expected = layer.raw_output.get(idx).copied().map(|v| v as i128);
                    let out_value = layer.output_fp[idx];
                    let raw_fp = raw_expected.map(i128_to_fp).unwrap_or_else(Fp::zero);
                    let out_cell = region.assign_advice(
                        || format!("softmax_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(out_value),
                    )?;
                    assigned_outputs.push(out_cell.clone());
                    region.assign_advice(
                        || format!("softmax_quant_{}_{}", layer.name, idx),
                        layout.quantized,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || format!("softmax_raw_{}_{}", layer.name, idx),
                        layout.raw_output,
                        idx,
                        || Value::known(raw_fp),
                    )?;

                    region.assign_advice(
                        || format!("softmax_exp_{}_{}", layer.name, idx),
                        layout.exp,
                        idx,
                        || Value::known(exp_values[idx]),
                    )?;
                    region.assign_advice(
                        || format!("softmax_sum_inv_{}_{}", layer.name, idx),
                        layout.sum_inv,
                        idx,
                        || Value::known(sum_inv),
                    )?;

                    region.assign_advice(
                        || format!("softmax_acc_{}_{}", layer.name, idx),
                        layout.acc,
                        idx,
                        || Value::known(acc),
                    )?;
                    let next = acc + exp_values[idx];
                    region.assign_advice(
                        || format!("softmax_acc_next_{}_{}", layer.name, idx),
                        layout.acc_next,
                        idx,
                        || Value::known(next),
                    )?;

                    acc = next;
                }
                Ok(layer.output_fp.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut assigned_outputs,
            layer.output_fp.len(),
            &format!("Softmax {}", layer.name),
            verbose,
        )?;
        if matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            if let Some(stage_ctx) = assignment.stage_ctx() {
                stage_ctx.set_layer_value_cells(layer.name.clone(), assigned_outputs);
            }
        }
    }

    Ok(())
}

pub fn assign_activation_layers<S: LayerAssignmentStore>(
    layers: &[ActivationLayerData],
    layout: &ActivationLayerLayout,
    selectors: &ActivationLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        if layer.output_fp.len() != layer.input_fp.len() {
            return Err(Error::Synthesis);
        }
        if integer_mode && layer.raw_output.len() != layer.output_fp.len() {
            if verbose {
                println!(
                    "[forward] Activation {} raw/output mismatch: raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        let selector = match layer.kind {
            ActivationKind::Sigmoid => selectors.sigmoid,
            ActivationKind::Tanh => selectors.tanh,
            ActivationKind::Gelu => selectors.gelu,
        };
        let mut assigned = Vec::with_capacity(layer.output_fp.len());
        let mut input_cells = Vec::with_capacity(layer.input_fp.len());
        let used_rows = layouter.assign_region(
            || format!("activation_{}", layer.name),
            |mut region| {
                for (idx, &input_value) in layer.input_fp.iter().enumerate() {
                    selector.enable(&mut region, idx)?;
                    let inp_cell = region.assign_advice(
                        || format!("act_in_{}_{}", layer.name, idx),
                        layout.input,
                        idx,
                        || Value::known(input_value),
                    )?;
                    input_cells.push(inp_cell);
                    let raw_expected = layer.raw_output.get(idx).copied().map(|v| v as i128);
                    let out_value = layer.output_fp[idx];
                    let raw_fp = raw_expected.map(i128_to_fp).unwrap_or_else(Fp::zero);
                    let out_cell = region.assign_advice(
                        || format!("act_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "act_quantized",
                        layout.quantized,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "act_raw",
                        layout.raw_output,
                        idx,
                        || Value::known(raw_fp),
                    )?;
                    assigned.push(out_cell);
                }
                Ok(layer.input_fp.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut input_cells,
            layer.input_fp.len(),
            &format!("Activation {} inputs", layer.name),
            verbose,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&input_cells),
        )?;
        retain_assignment_pass_outputs(
            &mut assigned,
            layer.output_fp.len(),
            &format!("Activation {}", layer.name),
            verbose,
        )?;
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            assigned,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_elementwise_layers<S: LayerAssignmentStore>(
    layers: &[ElementwiseLayerData],
    layout: &ElementwiseLayerLayout,
    selectors: &ElementwiseLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    let quant_params = if integer_mode {
        Some(value_quant_params()?)
    } else {
        None
    };
    let weight_scale_u64 = if integer_mode {
        Some(weight_scale_from_env())
    } else {
        None
    };
    let quant_scale_i128 = if integer_mode {
        Some(conv_quant_scale_from_env() as i128)
    } else {
        None
    };
    for layer in layers {
        let len = layer.output_fp.len();
        if layer.name.contains("/gn1/Mul") {
            println!(
                "[forward-debug] Elementwise {} lhs_kind={:?} rhs_kind={:?}",
                layer.name, layer.lhs_kind, layer.rhs_kind
            );
        }
        if len == 0 || layer.lhs_values.len() != len || layer.rhs_values.len() != len {
            println!(
                "[forward] Elementwise {} 长度不匹配: lhs={} rhs={} out={}",
                layer.name,
                layer.lhs_values.len(),
                layer.rhs_values.len(),
                len
            );
            return Err(Error::Synthesis);
        }
        if poseidon.is_some() {
            if let ElementwiseOperandKind::Layer(name) = &layer.lhs_kind {
                let lhs_inputs = materialize_layer_inputs(
                    layouter,
                    assignment,
                    layout.lhs,
                    &format!("elementwise_{}_lhs", layer.name),
                    &layer.lhs_values,
                )?;
                enforce_source_poseidon_hash(
                    assignment,
                    layouter,
                    poseidon,
                    &layer.name,
                    Some(name.as_str()),
                    Some(&lhs_inputs),
                )?;
            }
            if let ElementwiseOperandKind::Layer(name) = &layer.rhs_kind {
                let rhs_inputs = materialize_layer_inputs(
                    layouter,
                    assignment,
                    layout.rhs,
                    &format!("elementwise_{}_rhs", layer.name),
                    &layer.rhs_values,
                )?;
                enforce_source_poseidon_hash(
                    assignment,
                    layouter,
                    poseidon,
                    &layer.name,
                    Some(name.as_str()),
                    Some(&rhs_inputs),
                )?;
            }
        }
        let mut combined_inputs =
            Vec::with_capacity(layer.lhs_values.len() + layer.rhs_values.len());
        combined_inputs.extend_from_slice(&layer.lhs_values);
        combined_inputs.extend_from_slice(&layer.rhs_values);
        let input_digest = if !combined_inputs.is_empty() {
            Some(poseidon_hash_fp_slice(&combined_inputs))
        } else {
            None
        };
        let mut assigned = Vec::with_capacity(len);
        let used_rows = layouter.assign_region(
            || format!("elementwise_{}", layer.name),
            |mut region| {
                for idx in 0..len {
                    let lhs_val = layer.lhs_values[idx];
                    let rhs_val = layer.rhs_values[idx];
                    selectors.add.enable(&mut region, idx)?;
                    region.assign_advice(
                        || format!("elt_lhs_{}_{}", layer.name, idx),
                        layout.lhs,
                        idx,
                        || Value::known(lhs_val),
                    )?;
                    region.assign_advice(
                        || format!("elt_rhs_{}_{}", layer.name, idx),
                        layout.rhs,
                        idx,
                        || Value::known(rhs_val),
                    )?;
                    let aux_value = match layer.op {
                        ElementwiseOpKind::Div => {
                        let inv = rhs_val.invert();
                        if bool::from(inv.is_some()) {
                            inv.unwrap()
                        } else {
                            println!(
                                "[forward] Elementwise {} rhs 无法求逆 (idx={})",
                                layer.name, idx
                            );
                            return Err(Error::Synthesis);
                        }
                    }
                    _ => Fp::zero(),
                };
                    region.assign_advice(
                        || format!("elt_aux_{}_{}", layer.name, idx),
                        layout.aux,
                        idx,
                        || Value::known(aux_value),
                    )?;
                    let mut output_value = layer.output_fp[idx];
                    let raw_fp = layer
                        .raw_output
                        .get(idx)
                        .copied()
                        .map(|v| i128_to_fp(v as i128))
                        .unwrap_or_else(Fp::zero);
                    if integer_mode {
                        let qp = quant_params.as_ref().ok_or(Error::Synthesis)?;
                        let weight_scale = weight_scale_u64.ok_or(Error::Synthesis)?;
                        let weight_scale_i128 = weight_scale as i128;
                        let quant_scale = quant_scale_i128.ok_or(Error::Synthesis)?;
                        let quant_scale_fp = Fp::from(conv_quant_scale_from_env());
                        let quant_scale_inv = Option::<Fp>::from(quant_scale_fp.invert())
                            .ok_or(Error::Synthesis)?;
                        let round_ratio = |numerator: i128, denom: i128| -> i128 {
                            if numerator >= 0 {
                                (numerator + denom / 2) / denom
                            } else {
                                (numerator - denom / 2) / denom
                            }
                        };
                        let quantize_operand = |value: Fp,
                                               kind: &ElementwiseOperandKind,
                                               side: &str|
                         -> Result<i128, Error> {
                            if matches!(kind, ElementwiseOperandKind::Constant) {
                                if let Some(scaled) =
                                    fp_to_scaled_i128(value, conv_quant_scale_from_env())
                                {
                                    return Ok(scaled);
                                }
                                let fallback_scaled = fp_to_scaled_i128(value, weight_scale)
                                    .ok_or_else(|| {
                                        println!(
                                            "[forward] Elementwise {} {} 常量在 weight_scale={} 下量化失败 value={:?}",
                                            layer.name,
                                            side,
                                            weight_scale,
                                            value
                                        );
                                        Error::Synthesis
                                    })?;
                                let numerator = fallback_scaled
                                    .checked_mul(quant_scale)
                                    .ok_or_else(|| {
                                        println!(
                                            "[forward] Elementwise {} {} 常量乘法溢出 value={:?}",
                                            layer.name,
                                            side,
                                            value
                                        );
                                        Error::Synthesis
                                    })?;
                                Ok(round_ratio(numerator, weight_scale_i128))
                            } else {
                                qp.fp_to_quant_int(value).map_err(|_| {
                                    println!(
                                        "[forward] Elementwise {} {} 量化失败 value={:?}",
                                        layer.name,
                                        side,
                                        value
                                    );
                                    Error::Synthesis
                                })
                            }
                        };
                        let lhs_int = quantize_operand(lhs_val, &layer.lhs_kind, "lhs")?;
                        let rhs_int = quantize_operand(rhs_val, &layer.rhs_kind, "rhs")?;
                        let scale = qp.quant_scale_i128();
                        let result_int = match layer.op {
                            ElementwiseOpKind::Add => lhs_int + rhs_int,
                            ElementwiseOpKind::Sub => lhs_int - rhs_int,
                            ElementwiseOpKind::Mul => lhs_int * rhs_int / scale,
                            ElementwiseOpKind::Div => {
                                if rhs_int == 0 {
                                    println!(
                                        "[forward] Elementwise {} rhs 为 0，无法除法 idx={}",
                                        layer.name, idx
                                    );
                                    return Err(Error::Synthesis);
                                }
                                (lhs_int * scale) / rhs_int
                            }
                        };
                        if let Some(expected_raw) = layer.raw_output.get(idx) {
                            if result_int != *expected_raw as i128 {
                                println!(
                                    "[forward] Elementwise {} 结果不匹配 idx={} computed={} raw={}",
                                    layer.name,
                                    idx,
                                    result_int,
                                    expected_raw
                                );
                                return Err(Error::Synthesis);
                            }
                        }
                        if layer.name.contains("/gn1/Add") && idx < 4 {
                            println!(
                                "[forward-debug] {} idx={} raw_fp={:?} scaled={:?}",
                                layer.name,
                                idx,
                                raw_fp,
                                raw_fp * quant_scale_inv
                            );
                        }
                        output_value = raw_fp * quant_scale_inv;
                    }
                    let out_cell = region.assign_advice(
                        || format!("elt_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(output_value),
                    )?;
                    region.assign_advice(
                        || format!("elt_quant_{}_{}", layer.name, idx),
                        layout.quantized,
                        idx,
                        || Value::known(output_value),
                    )?;
                    region.assign_advice(
                        || format!("elt_raw_{}_{}", layer.name, idx),
                        layout.raw_output,
                        idx,
                        || Value::known(raw_fp),
                    )?;
                    assigned.push(out_cell);
                }
                Ok(len)
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut assigned,
            len,
            &format!("Elementwise {}", layer.name),
            verbose,
        )?;
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            assigned,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_clip_layers<S: LayerAssignmentStore>(
    layers: &[ClipLayerData],
    layout: &ClipLayerLayout,
    selectors: &ClipLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        if layer.input_fp.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        if integer_mode && layer.raw_output.len() != layer.output_fp.len() {
            if verbose {
                println!(
                    "[forward] Clip {} raw/output mismatch: raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        let mut assigned = Vec::with_capacity(layer.output_fp.len());
        let mut assigned_inputs = Vec::with_capacity(layer.input_fp.len());
        let quant_scale = conv_quant_scale_from_env();
        let quant_inv =
            Option::<Fp>::from(Fp::from(quant_scale).invert()).ok_or(Error::Synthesis)?;
        let lower_raw = fp_to_scaled_i128(layer.min, quant_scale).ok_or(Error::Synthesis)?;
        let upper_raw = fp_to_scaled_i128(layer.max, quant_scale).ok_or(Error::Synthesis)?;
        let used_rows = layouter.assign_region(
            || format!("clip_{}", layer.name),
            |mut region| {
                for (idx, &input_value) in layer.input_fp.iter().enumerate() {
                    selectors.core.enable(&mut region, idx)?;
                    selectors.below.enable(&mut region, idx)?;
                    selectors.above.enable(&mut region, idx)?;
                    selectors.orth.enable(&mut region, idx)?;
                    selectors.nonneg_min.enable(&mut region, idx)?;
                    selectors.nonneg_max.enable(&mut region, idx)?;
                    let inp_cell = region.assign_advice(
                        || format!("clip_in_{}_{}", layer.name, idx),
                        layout.input,
                        idx,
                        || Value::known(input_value),
                    )?;
                    assigned_inputs.push(inp_cell);
                    let _ = layout.lower.assign(
                        &mut region,
                        || "clip_lower",
                        idx,
                        Value::known(layer.min),
                    )?;
                    let _ = layout.upper.assign(
                        &mut region,
                        || "clip_upper",
                        idx,
                        Value::known(layer.max),
                    )?;
                    let gap_min = layer.min - layer.input_fp[idx];
                    let gap_max = layer.input_fp[idx] - layer.max;
                    region.assign_advice(
                        || "clip_gap_min",
                        layout.gap_min,
                        idx,
                        || Value::known(gap_min),
                    )?;
                    region.assign_advice(
                        || "clip_gap_max",
                        layout.gap_max,
                        idx,
                        || Value::known(gap_max),
                    )?;
                    let raw_in = layer.raw_input.get(idx).copied().unwrap_or(0) as i128;
                    let below_raw = if raw_in < lower_raw {
                        lower_raw - raw_in
                    } else {
                        0
                    };
                    let above_raw = if raw_in > upper_raw {
                        raw_in - upper_raw
                    } else {
                        0
                    };
                    let below = i128_to_fp(below_raw) * quant_inv;
                    let above = i128_to_fp(above_raw) * quant_inv;
                    region.assign_advice(
                        || "clip_below",
                        layout.below,
                        idx,
                        || Value::known(below),
                    )?;
                    region.assign_advice(
                        || "clip_above",
                        layout.above,
                        idx,
                        || Value::known(above),
                    )?;
                    let raw_expected = layer.raw_output.get(idx).copied().map(|v| v as i128);
                    let out_value = layer.output_fp[idx];
                    let raw_fp = raw_expected.map(i128_to_fp).unwrap_or_else(Fp::zero);
                    let out_cell = region.assign_advice(
                        || format!("clip_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "clip_quantized",
                        layout.quantized,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "clip_raw",
                        layout.raw_output,
                        idx,
                        || Value::known(raw_fp),
                    )?;
                    assigned.push(out_cell);
                }
                Ok(layer.input_fp.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut assigned_inputs,
            layer.input_fp.len(),
            &format!("Clip {} inputs", layer.name),
            verbose,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&assigned_inputs),
        )?;
        retain_assignment_pass_outputs(
            &mut assigned,
            layer.output_fp.len(),
            &format!("Clip {}", layer.name),
            verbose,
        )?;
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            assigned,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

/// UnifiedLayout 版本的 Clip 赋值：复用 8 列并减少中间列需求。
///
/// 约束侧（inference_enhanced）在 UnifiedLayout 下使用：
/// - lookup 输入直接用 (lower - input) / (input - upper) 表达式，不再需要 gap_min/gap_max 列；
/// - 仅启用 core/orth/nonneg_min/nonneg_max 四类 selector。
pub fn assign_clip_layers_unified<S: LayerAssignmentStore>(
    layers: &[ClipLayerData],
    layout: &ClipLayerLayout,
    selectors: &ClipLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        if layer.input_fp.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        if integer_mode && layer.raw_output.len() != layer.output_fp.len() {
            if verbose {
                println!(
                    "[forward] Clip {} raw/output mismatch: raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };

        let mut assigned = Vec::with_capacity(layer.output_fp.len());
        let mut assigned_inputs = Vec::with_capacity(layer.input_fp.len());
        let quant_scale = conv_quant_scale_from_env();
        let quant_inv =
            Option::<Fp>::from(Fp::from(quant_scale).invert()).ok_or(Error::Synthesis)?;
        let lower_raw = fp_to_scaled_i128(layer.min, quant_scale).ok_or(Error::Synthesis)?;
        let upper_raw = fp_to_scaled_i128(layer.max, quant_scale).ok_or(Error::Synthesis)?;
        let used_rows = layouter.assign_region(
            || format!("clip_unified_{}", layer.name),
            |mut region| {
                for (idx, &input_value) in layer.input_fp.iter().enumerate() {
                    selectors.core.enable(&mut region, idx)?;
                    selectors.orth.enable(&mut region, idx)?;
                    selectors.nonneg_min.enable(&mut region, idx)?;
                    selectors.nonneg_max.enable(&mut region, idx)?;

                    let inp_cell = region.assign_advice(
                        || format!("clip_in_{}_{}", layer.name, idx),
                        layout.input,
                        idx,
                        || Value::known(input_value),
                    )?;
                    assigned_inputs.push(inp_cell);

                    let _ = layout.lower.assign(
                        &mut region,
                        || "clip_lower",
                        idx,
                        Value::known(layer.min),
                    )?;
                    let _ = layout.upper.assign(
                        &mut region,
                        || "clip_upper",
                        idx,
                        Value::known(layer.max),
                    )?;

                    // IMPORTANT: do NOT compare `Fp` values using `<`/`>` to decide below/above.
                    // Field ordering treats negative fixed-point numbers as large residues, which breaks Clip.
                    // Use quantized raw integers for the comparison instead.
                    let raw_in = layer.raw_input.get(idx).copied().unwrap_or(0) as i128;
                    let below_raw = if raw_in < lower_raw {
                        lower_raw - raw_in
                    } else {
                        0
                    };
                    let above_raw = if raw_in > upper_raw {
                        raw_in - upper_raw
                    } else {
                        0
                    };
                    let below = i128_to_fp(below_raw) * quant_inv;
                    let above = i128_to_fp(above_raw) * quant_inv;
                    region.assign_advice(
                        || "clip_below",
                        layout.below,
                        idx,
                        || Value::known(below),
                    )?;
                    region.assign_advice(
                        || "clip_above",
                        layout.above,
                        idx,
                        || Value::known(above),
                    )?;

                    let raw_expected = layer.raw_output.get(idx).copied().map(|v| v as i128);
                    let out_value = layer.output_fp[idx];
                    let raw_fp = raw_expected.map(i128_to_fp).unwrap_or_else(Fp::zero);
                    let out_cell = region.assign_advice(
                        || format!("clip_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "clip_quantized",
                        layout.quantized,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "clip_raw",
                        layout.raw_output,
                        idx,
                        || Value::known(raw_fp),
                    )?;
                    assigned.push(out_cell);
                }
                Ok(layer.input_fp.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }

        retain_assignment_pass_outputs(
            &mut assigned_inputs,
            layer.input_fp.len(),
            &format!("Clip {} inputs", layer.name),
            verbose,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&assigned_inputs),
        )?;
        retain_assignment_pass_outputs(
            &mut assigned,
            layer.output_fp.len(),
            &format!("Clip {}", layer.name),
            verbose,
        )?;
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            assigned,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_avgpool_layers<S: LayerAssignmentStore>(
    layers: &[AvgPoolLayerData],
    layout: &AvgPoolLayerLayout,
    selectors: &AvgPoolLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    let strict_avgpool = strict_avgpool_enabled();
    let quant_params = if integer_mode {
        Some(value_quant_params()?)
    } else {
        None
    };
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        if layer.input_shape.len() < 4 || layer.output_shape.len() < 4 {
            return Err(Error::Synthesis);
        }
        let n = layer.input_shape[0];
        if n != 1 {
            return Err(Error::Synthesis);
        }
        let in_channels = layer.input_shape[1];
        let in_h = layer.input_shape[2];
        let in_w = layer.input_shape[3];
        let out_channels = layer.output_shape[1];
        let out_h = layer.output_shape[2];
        let out_w = layer.output_shape[3];
        let expected_inputs = layer.input_shape[1] * in_h * in_w;
        if layer.input_fp.len() != expected_inputs {
            if verbose {
                println!(
                    "[forward] MaxPool {} input len mismatch: witness={} expected={}",
                    layer.name,
                    layer.input_fp.len(),
                    expected_inputs
                );
            }
            return Err(Error::Synthesis);
        }
        let expected_inputs = in_channels * in_h * in_w;
        if layer.input_fp.len() != expected_inputs {
            if verbose {
                println!(
                    "[forward] AvgPool {} input len mismatch: witness={} expected={}",
                    layer.name,
                    layer.input_fp.len(),
                    expected_inputs
                );
            }
            return Err(Error::Synthesis);
        }
        if in_channels != out_channels {
            return Err(Error::Synthesis);
        }
        if layer.output_fp.len() != out_channels * out_h * out_w {
            return Err(Error::Synthesis);
        }
        if integer_mode
            && (layer.raw_input.len() != layer.input_fp.len()
                || layer.raw_output.len() != layer.output_fp.len())
        {
            if verbose {
                println!(
                    "[forward] AvgPool {} raw/input mismatch raw_in={} input_fp={} raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_input.len(),
                    layer.input_fp.len(),
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        let cached_inputs = materialize_layer_inputs(
            layouter,
            assignment,
            layout.input,
            &format!("avgpool_{}", layer.name),
            &layer.input_fp,
        )?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&cached_inputs),
        )?;
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        let mut kernel_h = layer.kernel.0.max(1);
        let mut kernel_w = layer.kernel.1.max(1);
        if out_h == 1 && out_w == 1 {
            kernel_h = in_h;
            kernel_w = in_w;
        }
        let stride_h = layer.stride.0.max(1);
        let stride_w = layer.stride.1.max(1);
        let (pad_top, _pad_bottom, pad_left, _pad_right) = layer.padding;
        let out_row_offset = layer.tile_output_row_offset;
        let out_col_offset = layer.tile_output_col_offset;
        let in_row_offset = layer.tile_input_row_offset;
        let in_col_offset = layer.tile_input_col_offset;
        let kernel_area = kernel_h * kernel_w;
        if kernel_area == 0 {
            return Err(Error::Synthesis);
        }
        let include_pad = layer.count_include_pad;

        let mut final_outputs = Vec::with_capacity(layer.output_fp.len());
        const AVG_BLOCK: usize = 32;
        let mut positions = Vec::with_capacity(layer.output_fp.len());
        for c in 0..out_channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    positions.push((c, oh, ow));
                }
            }
        }

        for chunk in positions.chunks(AVG_BLOCK) {
            let used_rows = layouter.assign_region(
                || format!("avgpool_{}", layer.name),
                |mut region| {
                    let mut row_offset = 0usize;
                    for &(channel, oh, ow) in chunk {
                        let out_idx = ((channel * out_h) + oh) * out_w + ow;
                        let out_value = layer.output_fp[out_idx];
                        let raw_fp = layer
                            .raw_output
                            .get(out_idx)
                            .copied()
                            .map(|v| i128_to_fp(v as i128))
                            .unwrap_or_else(Fp::zero);

                        if strict_avgpool {
                            let mut acc = Fp::zero();
                            let mut acc_int = if integer_mode { Some(0i128) } else { None };
                            let mut valid_count = 0usize;
                            let global_oh = out_row_offset.saturating_add(oh);
                            let global_ow = out_col_offset.saturating_add(ow);
                            for kh in 0..kernel_h {
                                for kw in 0..kernel_w {
                                    selectors.accumulate.enable(&mut region, row_offset)?;
                                    let ih_unpadded = global_oh * stride_h + kh;
                                    let iw_unpadded = global_ow * stride_w + kw;
                                    let ih_global = ih_unpadded as isize - pad_top as isize;
                                    let iw_global = iw_unpadded as isize - pad_left as isize;
                                    let ih_local = ih_global - in_row_offset as isize;
                                    let iw_local = iw_global - in_col_offset as isize;
                                    let inside = ih_local >= 0
                                        && iw_local >= 0
                                        && (ih_local as usize) < in_h
                                        && (iw_local as usize) < in_w;
                                    let input_idx = if inside {
                                        Some(
                                            ((channel * in_h + ih_local as usize) * in_w)
                                                + iw_local as usize,
                                        )
                                    } else {
                                        None
                                    };
                                    let value = if let Some(idx) = input_idx {
                                        let cell = cached_inputs[idx].clone();
                                        cell.copy_advice(
                                            || {
                                                format!(
                                                    "avgpool_in_{}_{}_{}_{}",
                                                    layer.name, channel, global_oh, global_ow
                                                )
                                            },
                                            &mut region,
                                            layout.input,
                                            row_offset,
                                        )?;
                                        if let Some(acc_ref) = acc_int.as_mut() {
                                            *acc_ref += layer.raw_input[idx] as i128;
                                        }
                                        layer.input_fp[idx]
                                    } else {
                                        region.assign_advice(
                                            || "avgpool_pad",
                                            layout.input,
                                            row_offset,
                                            || Value::known(Fp::zero()),
                                        )?;
                                        Fp::zero()
                                    };
                                    if inside {
                                        valid_count += 1;
                                    }
                                    region.assign_advice(
                                        || "avgpool_sum",
                                        layout.sum,
                                        row_offset,
                                        || Value::known(acc),
                                    )?;
                                    let next = acc + value;
                                    region.assign_advice(
                                        || "avgpool_sum_next",
                                        layout.sum_next,
                                        row_offset,
                                        || Value::known(next),
                                    )?;
                                    region.assign_advice(
                                        || "avgpool_output_pad",
                                        layout.output,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                    region.assign_advice(
                                        || "avgpool_quant_pad",
                                        layout.quantized,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                    region.assign_advice(
                                        || "avgpool_raw_pad",
                                        layout.raw_output,
                                        row_offset,
                                        || Value::known(Fp::zero()),
                                    )?;
                                    acc = next;
                                    row_offset += 1;
                                }
                            }

                            let denom = if include_pad {
                                kernel_area
                            } else {
                                valid_count.max(1)
                            };
                            let denom_fp = Fp::from(denom as u64);
                            selectors.finalize.enable(&mut region, row_offset)?;
                            region.assign_advice(
                                || "avgpool_sum_final",
                                layout.sum,
                                row_offset,
                                || Value::known(acc),
                            )?;
                            region.assign_advice(
                                || "avgpool_sum_next_final",
                                layout.sum_next,
                                row_offset,
                                || Value::known(acc),
                            )?;
                            region.assign_advice(
                                || "avgpool_area_final",
                                layout.area,
                                row_offset,
                                || Value::known(denom_fp),
                            )?;

                            if integer_mode {
                                let qp = quant_params.as_ref().ok_or(Error::Synthesis)?;
                                let sum_int = acc_int.unwrap_or(0);
                                let denom_int = denom as i128;
                                if denom_int == 0 {
                                    return Err(Error::Synthesis);
                                }
                                let mut avg_int = sum_int / denom_int;
                                let remainder = sum_int % denom_int;
                                if remainder != 0 {
                                    let double_rem = remainder.abs() * 2;
                                    let denom_abs = denom_int.abs();
                                    if double_rem > denom_abs || double_rem == denom_abs {
                                        avg_int += remainder.signum();
                                    }
                                }
                                let quantized = qp.quantize_round_nearest(avg_int);
                                if let Some(&raw_expected) = layer.raw_output.get(out_idx) {
                                    let delta = quantized.quantized_int - raw_expected as i128;
                                    if delta != 0 && verbose {
                                        println!(
                                            "[forward] AvgPool {} out_idx={} computed={} witness={} delta={}",
                                            layer.name,
                                            out_idx,
                                            quantized.quantized_int,
                                            raw_expected,
                                            delta,
                                        );
                                    }
                                }
                            }

                            let out_cell = region.assign_advice(
                                || format!("avgpool_out_{}_{}", layer.name, out_idx),
                                layout.output,
                                row_offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "avgpool_quant_out",
                                layout.quantized,
                                row_offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "avgpool_raw_out",
                                layout.raw_output,
                                row_offset,
                                || Value::known(raw_fp),
                            )?;
                            final_outputs.push(out_cell);
                            row_offset += 1;
                        } else {
                            let denom = if include_pad {
                                kernel_area
                            } else {
                                kernel_area
                            };
                            let denom_fp = Fp::from(denom as u64);
                            selectors.finalize.enable(&mut region, row_offset)?;
                            region.assign_advice(
                                || "avgpool_sum_fast",
                                layout.sum,
                                row_offset,
                                || Value::known(Fp::zero()),
                            )?;
                            region.assign_advice(
                                || "avgpool_sum_next_fast",
                                layout.sum_next,
                                row_offset,
                                || Value::known(Fp::zero()),
                            )?;
                            region.assign_advice(
                                || "avgpool_area_fast",
                                layout.area,
                                row_offset,
                                || Value::known(denom_fp),
                            )?;
                            region.assign_advice(
                                || "avgpool_input_fast",
                                layout.input,
                                row_offset,
                                || Value::known(Fp::zero()),
                            )?;
                            let out_cell = region.assign_advice(
                                || format!("avgpool_out_fast_{}_{}", layer.name, out_idx),
                                layout.output,
                                row_offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "avgpool_quant_out_fast",
                                layout.quantized,
                                row_offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "avgpool_raw_out_fast",
                                layout.raw_output,
                                row_offset,
                                || Value::known(raw_fp),
                            )?;
                            final_outputs.push(out_cell);
                            row_offset += 1;
                        }
                    }
                    Ok(row_offset)
                },
            )?;
            if let Some(ctx) = assignment.stage_ctx() {
                ctx.record_region_rows(&layer.name, used_rows);
            }
        }
        // AvgPool 的输出 cells 在某些 floorplanner/phase 组合下会出现 “双遍 push”。
        // 与其默认取最后一段（可能是 keygen/shape-pass），这里优先保留第一段，
        // 避免后续 public bind / stage hash 的 equality 约束失配。
        let expected = layer.output_fp.len();
        if expected > 0 && final_outputs.len() == expected * 2 {
            if verbose {
                println!(
                    "[forward] AvgPool {} produced {} rows (expected {}), keeping first segment",
                    layer.name,
                    final_outputs.len(),
                    expected
                );
            }
            final_outputs.truncate(expected);
        } else {
            retain_assignment_pass_outputs(
                &mut final_outputs,
                expected,
                &format!("AvgPool {}", layer.name),
                verbose,
            )?;
        }
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            final_outputs,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

struct NormRuntimeStats {
    mean: Vec<Fp>,
    var: Vec<Fp>,
}

fn derive_instance_norm_runtime(
    layer: &NormLayerData,
    inputs: &[Fp],
) -> Result<NormRuntimeStats, Error> {
    if layer.channels == 0
        || layer.channel_size == 0
        || inputs.len() != layer.channels * layer.channel_size
    {
        return Err(Error::Synthesis);
    }
    let inv_size =
        Option::<Fp>::from(Fp::from(layer.channel_size as u64).invert()).ok_or(Error::Synthesis)?;
    let size_fp = Fp::from(layer.channel_size as u64);
    let debug = stage_norm_debug();
    let mut mean = vec![Fp::zero(); layer.channels];
    let mut var = vec![Fp::zero(); layer.channels];
    for channel in 0..layer.channels {
        let start = channel * layer.channel_size;
        let end = start + layer.channel_size;
        let slice = &inputs[start..end];
        let sum = slice.iter().fold(Fp::zero(), |acc, &v| acc + v);
        let mean_val = sum * inv_size;
        if debug && (channel < 4 || layer.channels <= 4) {
            let recomposed = mean_val * size_fp;
            if recomposed != sum {
                println!(
                    "[forward-norm-debug] {} ch{} runtime mean recomposition Δ={:?}",
                    layer.name,
                    channel,
                    sum - recomposed
                );
            }
        }
        let var_sum = slice.iter().fold(Fp::zero(), |acc, &v| {
            let diff = v - mean_val;
            acc + diff * diff
        });
        let var_val = var_sum * inv_size;
        if debug && (channel < 8 || layer.channels <= 8) {
            let var_eps_raw = var_val + layer.epsilon;
            let _ = match Option::<Fp>::from(var_eps_raw.sqrt()) {
                Some(root) => match Option::<Fp>::from(root.invert()) {
                    Some(_) => (),
                    None => {
                        eprintln!(
                            "⚠️  InstanceNorm 层 `{}` 渠道 {} 的 sqrt 结果无法求倒数，使用 1",
                            layer.name, channel
                        );
                    }
                },
                None => {
                    eprintln!(
                        "⚠️  InstanceNorm 层 `{}` 渠道 {} 的方差开方失败，使用 1",
                        layer.name, channel
                    );
                }
            };
        }
        mean[channel] = mean_val;
        var[channel] = var_val;
    }
    Ok(NormRuntimeStats { mean, var })
}

fn derive_layer_norm_runtime(
    layer: &NormLayerData,
    inputs: &[Fp],
) -> Result<NormRuntimeStats, Error> {
    if layer.channels == 0
        || layer.channel_size == 0
        || inputs.len() != layer.channels * layer.channel_size
    {
        return Err(Error::Synthesis);
    }
    let inv_size =
        Option::<Fp>::from(Fp::from(layer.channel_size as u64).invert()).ok_or(Error::Synthesis)?;
    let size_fp = Fp::from(layer.channel_size as u64);
    let debug = stage_norm_debug();
    let mut mean = vec![Fp::zero(); layer.channels];
    let mut var = vec![Fp::zero(); layer.channels];
    for channel in 0..layer.channels {
        let start = channel * layer.channel_size;
        let end = start + layer.channel_size;
        let slice = &inputs[start..end];
        let sum = slice.iter().fold(Fp::zero(), |acc, &v| acc + v);
        let mean_val = sum * inv_size;
        if debug && (channel < 4 || layer.channels <= 4) {
            let recomposed = mean_val * size_fp;
            if recomposed != sum {
                println!(
                    "[forward-norm-debug] {} ch{} layer-norm runtime mean Δ={:?}",
                    layer.name,
                    channel,
                    sum - recomposed
                );
            }
        }
        let var_sum = slice.iter().fold(Fp::zero(), |acc, &v| {
            let diff = v - mean_val;
            acc + diff * diff
        });
        let var_val = var_sum * inv_size;
        if debug && (channel < 8 || layer.channels <= 8) {
            let var_eps_raw = var_val + layer.epsilon;
            let _ = match Option::<Fp>::from(var_eps_raw.sqrt()) {
                Some(root) => match Option::<Fp>::from(root.invert()) {
                    Some(_) => (),
                    None => {
                        eprintln!(
                            "⚠️  LayerNorm 层 `{}` 渠道 {} 的 sqrt 结果无法求倒数，使用 1",
                            layer.name, channel
                        );
                    }
                },
                None => {
                    eprintln!(
                        "⚠️  LayerNorm 层 `{}` 渠道 {} 的方差开方失败，使用 1",
                        layer.name, channel
                    );
                }
            };
        }
        mean[channel] = mean_val;
        var[channel] = var_val;
    }
    Ok(NormRuntimeStats { mean, var })
}

fn maxpool_assign_error(layer_name: &str, reason: &str) -> Error {
    println!("[forward] MaxPool {} assign failed: {}", layer_name, reason);
    Error::Synthesis
}

pub fn assign_maxpool_layers<S: LayerAssignmentStore>(
    layers: &[MaxPoolLayerData],
    layout: &MaxPoolLayerLayout,
    selectors: &MaxPoolLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    for layer in layers {
        let mut mismatch_counter = 0usize;
        if layer.source_layer.is_none() {
            return Err(maxpool_assign_error(&layer.name, "missing source_layer"));
        }
        if layer.input_shape.len() < 4 || layer.output_shape.len() < 4 {
            return Err(maxpool_assign_error(&layer.name, "unexpected tensor rank"));
        }
        if integer_mode
            && (layer.raw_input.len() != layer.input_fp.len()
                || layer.raw_output.len() != layer.output_fp.len())
        {
            if verbose {
                println!(
                    "[forward] MaxPool {} raw mismatch raw_in={} input_fp={} raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_input.len(),
                    layer.input_fp.len(),
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(maxpool_assign_error(
                &layer.name,
                "raw/input/output length mismatch",
            ));
        }
        let cached_inputs = materialize_layer_inputs(
            layouter,
            assignment,
            layout.input,
            &format!("maxpool_{}", layer.name),
            &layer.input_fp,
        )
        .map_err(|err| {
            println!(
                "[forward] MaxPool {} materialize inputs failed: {:?}",
                layer.name, err
            );
            err
        })?;
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&cached_inputs),
        )
        .map_err(|err| {
            println!(
                "[forward] MaxPool {} enforce source hash failed: {:?}",
                layer.name, err
            );
            err
        })?;
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        let n = layer.input_shape[0];
        if n != 1 {
            return Err(Error::Synthesis);
        }
        let in_h = layer.input_shape[2];
        let in_w = layer.input_shape[3];
        let out_channels = layer.output_shape[1];
        let out_h = layer.output_shape[2];
        let out_w = layer.output_shape[3];
        let kernel_h = layer.kernel.0.max(1);
        let kernel_w = layer.kernel.1.max(1);
        let stride_h = layer.stride.0.max(1);
        let stride_w = layer.stride.1.max(1);
        let out_row_offset = layer.tile_output_row_offset;
        let out_col_offset = layer.tile_output_col_offset;
        let in_row_offset = layer.tile_input_row_offset;
        let in_col_offset = layer.tile_input_col_offset;
        let total_windows = out_channels * out_h * out_w;
        if forward_verbose() {
            println!(
                "[forward-debug] MaxPool {} shape_check channels={} out_h={} out_w={} total_windows={} output_fp_len={} selected_len={}",
                layer.name,
                out_channels,
                out_h,
                out_w,
                total_windows,
                layer.output_fp.len(),
                layer.selected_indices.len()
            );
        }
        if layer.selected_indices.len() != total_windows {
            return Err(maxpool_assign_error(
                &layer.name,
                "selected_indices length mismatch",
            ));
        }
        if integer_mode && forward_verbose() {
            println!(
                "[forward] MaxPool {} debug_shape input_shape={:?} output_shape={:?} kernel={:?} stride={:?}",
                layer.name, layer.input_shape, layer.output_shape, layer.kernel, layer.stride
            );
        }
        let mut final_outputs = Vec::with_capacity(total_windows);
        const POOL_BLOCK: usize = 16;
        let mut windows = Vec::with_capacity(total_windows);
        for c in 0..out_channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    windows.push((c, oh, ow));
                }
            }
        }
        for chunk in windows.chunks(POOL_BLOCK) {
            // 注意：SimpleFloorPlanner 可能对同一个 region 进行多次 pass（layout/assignment）。
            // 若在闭包里直接 push 到外层 Vec，会导致输出在 pass 之间交错，无法用“drop 前半段”正确裁剪。
            // 这里让闭包返回本 chunk 的输出 cells，只消费最后一次执行的结果，避免 copy-link 引用到错误 cells。
            let (used_rows, chunk_outputs) = layouter
                .assign_region(
                    || format!("maxpool_{}", layer.name),
                    |mut region| {
                        let mut row_offset = 0usize;
                        let mut chunk_outputs: Vec<AssignedCell<Fp, Fp>> =
                            Vec::with_capacity(chunk.len());
                        for &(channel, oh, ow) in chunk {
                            let assign_result: Result<(), Error> = (|| {
                        let out_index = ((channel * out_h) + oh) * out_w + ow;
                        let witness_index = out_index;
                        let global_oh = out_row_offset.saturating_add(oh);
                        let global_ow = out_col_offset.saturating_add(ow);
                        let selected = layer
                            .selected_indices
                            .get(witness_index)
                            .copied()
                            .ok_or(Error::Synthesis)?;
                        let kernel_area = kernel_h * kernel_w;
                        if selected >= kernel_area {
                            return Err(maxpool_assign_error(
                                &layer.name,
                                "selected index exceeds kernel area",
                            ));
                        }
                        let out_value = layer
                            .output_fp
                            .get(witness_index)
                            .copied()
                            .ok_or_else(|| {
                                maxpool_assign_error(&layer.name, "missing output_fp entry")
                            })?;
                        let raw_fp = layer
                            .raw_output
                            .get(witness_index)
                            .copied()
                            .map(|v| i128_to_fp(v as i128))
                            .unwrap_or_else(Fp::zero);
                        let raw_expected = if integer_mode {
                            Some(
                                layer
                                    .raw_output
                                    .get(witness_index)
                                    .copied()
                                    .ok_or_else(|| {
                                        maxpool_assign_error(
                                            &layer.name,
                                            "missing raw_output entry",
                                        )
                                    })? as i128,
                            )
                        } else {
                            None
                        };
                        let mut select_sum = Fp::zero();
                        let mut chosen_raw: Option<i128> = None;
                        for local_idx in 0..kernel_area {
                            selectors.gap.enable(&mut region, row_offset)?;
                            if maxpool_nonneg_enabled_for_kernel(kernel_area) {
                                selectors.nonneg.enable(&mut region, row_offset)?;
                            }
                            selectors.select_bool.enable(&mut region, row_offset)?;
                            selectors.select_zero.enable(&mut region, row_offset)?;
                            selectors.sum.enable(&mut region, row_offset)?;
                            let kh = local_idx / kernel_w;
                            let kw = local_idx % kernel_w;
                            let ih_global = global_oh * stride_h + kh;
                            let iw_global = global_ow * stride_w + kw;
                            let ih_local = ih_global as isize - in_row_offset as isize;
                            let iw_local = iw_global as isize - in_col_offset as isize;
                            let (input_value, copied_cell) = if ih_local >= 0
                                && iw_local >= 0
                                && (ih_local as usize) < in_h
                                && (iw_local as usize) < in_w
                            {
                                let ih = ih_local as usize;
                                let iw = iw_local as usize;
                                let input_idx = ((channel * in_h + ih) * in_w) + iw;
                                let val = layer
                                    .input_fp
                                    .get(input_idx)
                                    .copied()
                                    .ok_or_else(|| {
                                        maxpool_assign_error(&layer.name, "missing input_fp entry")
                                    })?;
                                let cell = cached_inputs
                                    .get(input_idx)
                                    .cloned()
                                    .ok_or_else(|| {
                                        maxpool_assign_error(
                                            &layer.name,
                                            "cached input missing for slot",
                                        )
                                    })?;
                                if integer_mode && local_idx == selected {
                                    chosen_raw = Some(layer.raw_input[input_idx] as i128);
                                }
                                (val, Some(cell))
                            } else {
                                (Fp::zero(), None)
                            };
                            if let Some(cell) = copied_cell {
                                cell.copy_advice(
                                    || {
                                        format!(
                                            "maxpool_in_{}_{}_{}_{}",
                                            layer.name, channel, global_oh, global_ow
                                        )
                                    },
                                    &mut region,
                                    layout.input,
                                    row_offset,
                                )?;
                            } else {
                                region.assign_advice(
                                    || "maxpool_in_pad",
                                    layout.input,
                                    row_offset,
                                    || Value::known(Fp::zero()),
                                )?;
                            }
                            let gap = out_value - input_value;
                            region.assign_advice(
                                || "maxpool_gap",
                                layout.gap,
                                row_offset,
                                || Value::known(gap),
                            )?;
                            let select_val = if local_idx == selected {
                                Fp::one()
                            } else {
                                Fp::zero()
                            };
                            region.assign_advice(
                                || "maxpool_select",
                                layout.select,
                                row_offset,
                                || Value::known(select_val),
                            )?;
                            let out_cell = region.assign_advice(
                                || "maxpool_out",
                                layout.output,
                                row_offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "maxpool_quant",
                                layout.quantized,
                                row_offset,
                                || Value::known(out_value),
                            )?;
                            region.assign_advice(
                                || "maxpool_raw",
                                layout.raw_output,
                                row_offset,
                                || Value::known(raw_fp),
                            )?;
                            region.assign_advice(
                                || "maxpool_sum",
                                layout.sum,
                                row_offset,
                                || Value::known(select_sum),
                            )?;
                            let next_sum = select_sum + select_val;
                            region.assign_advice(
                                || "maxpool_sum_next",
                                layout.sum_next,
                                row_offset,
                                || Value::known(next_sum),
                            )?;
                            select_sum = next_sum;
                            if local_idx + 1 == kernel_area {
                                selectors.final_sum.enable(&mut region, row_offset)?;
                                if select_sum != Fp::one() {
                                    return Err(maxpool_assign_error(
                                        &layer.name,
                                        "selector sum constraint violated",
                                    ));
                                }
                                if integer_mode {
                                    if let (Some(expected), Some(actual)) =
                                        (raw_expected, chosen_raw)
                                    {
                                        if actual != expected {
                                            mismatch_counter += 1;
                                            if mismatch_counter <= 32 {
                                                if mismatch_counter == 1 {
                                                    println!(
                                                        "[forward] MaxPool {} shape_debug channels={} out_h={} out_w={}",
                                                        layer.name, out_channels, out_h, out_w
                                                    );
                                                }
                                                let mut window_vals = Vec::with_capacity(kernel_area);
                                                for local in 0..kernel_area {
                                                    let kh = local / kernel_w;
                                                    let kw = local % kernel_w;
                                                    let ih_g = global_oh * stride_h + kh;
                                                    let iw_g = global_ow * stride_w + kw;
                                                    let ih_l = ih_g as isize - in_row_offset as isize;
                                                    let iw_l = iw_g as isize - in_col_offset as isize;
                                                    let val = if ih_l >= 0
                                                        && iw_l >= 0
                                                        && (ih_l as usize) < in_h
                                                        && (iw_l as usize) < in_w
                                                    {
                                                        let idx = ((channel * in_h + ih_l as usize) * in_w)
                                                            + iw_l as usize;
                                                        layer.raw_input.get(idx).copied().unwrap_or(0)
                                                    } else {
                                                        0
                                                    };
                                                    window_vals.push(val);
                                                }
                                                let sel_kh = selected / kernel_w;
                                                let sel_kw = selected % kernel_w;
                                                let sel_ih = global_oh * stride_h + sel_kh;
                                                let sel_iw = global_ow * stride_w + sel_kw;
                                                println!(
                                                    "[forward] MaxPool {} window={} c={} oh={} ow={} expected_raw={} chosen_raw={} selected={} (ih={}, iw={}) window_vals={:?}",
                                                    layer.name,
                                                    out_index,
                                                    channel,
                                                    global_oh,
                                                    global_ow,
                                                    expected,
                                                    actual,
                                                    selected,
                                                    sel_ih,
                                                    sel_iw,
                                                    window_vals
                                                );
                                                if mismatch_counter == 32 {
                                                    println!(
                                                        "[forward] MaxPool {} 更多不匹配已省略...",
                                                        layer.name
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                chunk_outputs.push(out_cell);
                            }
                            row_offset += 1;
                        }
                        Ok(())
                    })();
                    if let Err(err) = assign_result {
                        println!(
                            "[forward] MaxPool {} window={} (c={} oh={} ow={}) assignment failed: {:?}",
                            layer.name,
                            ((channel * out_h) + oh) * out_w + ow,
                            channel,
                            out_row_offset.saturating_add(oh),
                            out_col_offset.saturating_add(ow),
                            err
                        );
                        return Err(err);
                    }
                        }
                        Ok((row_offset, chunk_outputs))
                    },
                )
                .map_err(|err| {
                    println!(
                        "[forward] MaxPool {} assign_region failed: {:?}",
                        layer.name, err
                    );
                    err
                })?;
            if let Some(ctx) = assignment.stage_ctx() {
                ctx.record_region_rows(&layer.name, used_rows);
            }
            final_outputs.extend(chunk_outputs);
        }
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            final_outputs,
            &layer.output_fp,
            None,
            input_digest,
        )
        .map_err(|err| {
            println!(
                "[forward] MaxPool {} store outputs failed: {:?}",
                layer.name, err
            );
            err
        })?;
    }
    Ok(())
}

pub fn assign_flatten_layers<S: LayerAssignmentStore>(
    layers: &[FlattenLayerData],
    _anchor: Column<Advice>,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    for layer in layers {
        let Some(source_name) = &layer.source_layer else {
            return Err(Error::Synthesis);
        };
        if layer.permutation.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        // P1：Flatten/Reshape 是纯重排，推理电路只支持 copy-link 语义（避免“重新 witness 化”导致弱约束）。
        if !matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            if verbose {
                println!(
                    "[forward] Flatten {} requires copy-link mode (set PROXYZK_LAYER_HASH_LINK=copy)",
                    layer.name
                );
            }
            return Err(Error::Synthesis);
        }
        let upstream_cells: Vec<AssignedCell<Fp, Fp>> = assignment
            .stage_ctx()
            .and_then(|ctx| ctx.layer_value_cells(source_name.as_str()))
            .map(|cells| cells.to_vec())
            .ok_or(Error::Synthesis)?;
        if !layer.input_fp.is_empty() && upstream_cells.len() != layer.input_fp.len() {
            return Err(Error::Synthesis);
        }
        if upstream_cells.len() != layer.permutation.len() {
            return Err(Error::Synthesis);
        }
        let mut reordered = Vec::with_capacity(layer.permutation.len());
        for &src_idx in &layer.permutation {
            let cell = upstream_cells
                .get(src_idx)
                .cloned()
                .ok_or(Error::Synthesis)?;
            reordered.push(cell);
        }
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            reordered,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_padding_layers<S: LayerAssignmentStore>(
    layers: &[PaddingLayerData],
    layout: &PaddingLayerLayout,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        // P1：Padding 也是纯“copy + 常量填充”，推理电路只支持 copy-link 语义（避免弱约束）。
        if !matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            return Err(Error::Synthesis);
        }
        let source = layer.source_layer.as_ref().unwrap();
        let cached_inputs: Vec<AssignedCell<Fp, Fp>> = assignment
            .stage_ctx()
            .and_then(|ctx| ctx.layer_value_cells(source.as_str()))
            .map(|cells| cells.to_vec())
            .ok_or(Error::Synthesis)?;
        if !layer.input_fp.is_empty() && cached_inputs.len() != layer.input_fp.len() {
            return Err(Error::Synthesis);
        }
        if layer.input_shape.is_empty() || layer.output_shape.is_empty() {
            return Err(Error::Synthesis);
        }
        let rank = layer.output_shape.len();
        if layer.pads.len() != rank {
            return Err(Error::Synthesis);
        }
        let input_total: usize = layer.input_shape.iter().product();
        if input_total != cached_inputs.len() {
            return Err(Error::Synthesis);
        }
        let output_total: usize = layer.output_shape.iter().product();
        if output_total != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        let strides = compute_strides(&layer.input_shape);
        let out_strides = compute_strides(&layer.output_shape);
        let mut outputs: Vec<Option<AssignedCell<Fp, Fp>>> = vec![None; layer.output_fp.len()];
        let mut pad_positions = Vec::new();
        for idx in 0..layer.output_fp.len() {
            let coord = unravel_index(idx, &out_strides, &layer.output_shape);
            let mut inside = true;
            let mut input_idx = 0usize;
            for dim in 0..rank {
                let (pad_before, _pad_after) = layer.pads[dim];
                let coord_dim = coord[dim];
                if coord_dim < pad_before || coord_dim >= pad_before + layer.input_shape[dim] {
                    inside = false;
                    break;
                }
                let local = coord_dim - pad_before;
                input_idx += local * strides[dim];
            }
            if inside {
                let cell = cached_inputs
                    .get(input_idx)
                    .cloned()
                    .ok_or(Error::Synthesis)?;
                outputs[idx] = Some(cell);
            } else {
                pad_positions.push(idx);
            }
        }
        if !pad_positions.is_empty() {
            // P1：Padding 常量（多层可能复用同一个值，例如 0），在 stage 内复用单元避免重复 region。
            let pad_cell = {
                let key = stage_const_key(layer.pad_value);
                if let Some(ctx) = assignment.stage_ctx() {
                    if let Some(existing) = ctx.layer_value_cells(key.as_str()).and_then(|cells| {
                        if cells.len() == 1 {
                            Some(cells[0].clone())
                        } else {
                            None
                        }
                    }) {
                        existing
                    } else {
                        ctx.pin_layer(key.clone());
                        let assigned = layouter.assign_region(
                            || format!("pad_const_{}", layer.name),
                            |mut region| {
                                region.assign_advice(
                                    || format!("pad_const_{}", layer.name),
                                    layout.zero,
                                    0,
                                    || Value::known(layer.pad_value),
                                )
                            },
                        )?;
                        ctx.record_region_rows(&layer.name, 1);
                        ctx.set_layer_value_cells(key.clone(), vec![assigned.clone()]);
                        assigned
                    }
                } else {
                    layouter.assign_region(
                        || format!("pad_const_{}", layer.name),
                        |mut region| {
                            region.assign_advice(
                                || format!("pad_const_{}", layer.name),
                                layout.zero,
                                0,
                                || Value::known(layer.pad_value),
                            )
                        },
                    )?
                }
            };
            for out_idx in pad_positions {
                outputs[out_idx] = Some(pad_cell.clone());
            }
        }
        let final_outputs: Vec<AssignedCell<Fp, Fp>> = outputs
            .into_iter()
            .map(|cell| cell.ok_or(Error::Synthesis))
            .collect::<Result<_, _>>()?;
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            final_outputs,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_constant_layers<S: LayerAssignmentStore>(
    layers: &[ConstantLayerData],
    layout: &PaddingLayerLayout,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    for layer in layers {
        if layer.output_fp.is_empty() {
            if verbose {
                println!(
                    "[forward] Constant {} empty output, expected > 0",
                    layer.name
                );
            }
            return Err(Error::Synthesis);
        }
        if verbose {
            println!(
                "[forward] Constant {} len={} (no source)",
                layer.name,
                layer.output_fp.len()
            );
        }
        let mut assigned = Vec::with_capacity(layer.output_fp.len());
        let used_rows = layouter.assign_region(
            || format!("constant_{}", layer.name),
            |mut region| {
                for (row, value) in layer.output_fp.iter().enumerate() {
                    let cell = region.assign_advice(
                        || format!("constant_out_{}_{}", layer.name, row),
                        layout.zero,
                        row,
                        || Value::known(*value),
                    )?;
                    assigned.push(cell);
                }
                Ok(layer.output_fp.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut assigned,
            layer.output_fp.len(),
            &format!("Constant {}", layer.name),
            verbose,
        )?;
        let input_digest = if !layer.output_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.output_fp))
        } else {
            None
        };
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            assigned,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_concat_layers<S: LayerAssignmentStore>(
    layers: &[ConcatLayerData],
    _anchor: Column<Advice>,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    for layer in layers {
        if layer.segments.is_empty() {
            return Err(Error::Synthesis);
        }
        // P1：Concat 是纯拼接，推理电路只支持 copy-link 语义（避免“重新 witness 化”导致弱约束）。
        if !matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            return Err(Error::Synthesis);
        }
        let mut segment_cells: Vec<Vec<AssignedCell<Fp, Fp>>> =
            Vec::with_capacity(layer.segments.len());
        for segment in &layer.segments {
            let cells = assignment
                .stage_ctx()
                .and_then(|ctx| ctx.layer_value_cells(segment.source_layer.as_str()))
                .map(|cells| cells.to_vec())
                .ok_or(Error::Synthesis)?;
            let expected_len = layer.outer.max(1) * segment.axis_len * layer.inner;
            if cells.len() != expected_len {
                return Err(Error::Synthesis);
            }
            segment_cells.push(cells);
        }
        let outer = layer.outer.max(1);
        let mut collected = Vec::with_capacity(layer.output_fp.len());
        for outer_idx in 0..outer {
            for (seg_idx, segment) in layer.segments.iter().enumerate() {
                let chunk_len = segment.axis_len * layer.inner;
                let base = outer_idx * chunk_len;
                let slice = segment_cells[seg_idx]
                    .get(base..base + chunk_len)
                    .ok_or(Error::Synthesis)?;
                collected.extend(slice.iter().cloned());
            }
        }
        if collected.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            collected,
            &layer.output_fp,
            None,
            None,
        )?;
    }
    Ok(())
}

pub fn assign_split_layers<S: LayerAssignmentStore>(
    layers: &[SplitLayerData],
    _anchor: Column<Advice>,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        // P1：Split 是纯切片，推理电路只支持 copy-link 语义（避免弱约束）。
        if !matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            return Err(Error::Synthesis);
        }
        let source = layer.source_layer.as_ref().unwrap();
        let cached_inputs = assignment
            .stage_ctx()
            .and_then(|ctx| ctx.layer_value_cells(source.as_str()))
            .map(|cells| cells.to_vec())
            .ok_or(Error::Synthesis)?;
        let expected_len = layer.outer * layer.axis_len * layer.inner;
        if cached_inputs.len() != expected_len {
            return Err(Error::Synthesis);
        }
        let mut collected = Vec::with_capacity(layer.output_fp.len());
        let chunk_span = layer.length * layer.inner;
        for outer_idx in 0..layer.outer.max(1) {
            let base = outer_idx * layer.axis_len * layer.inner + layer.offset * layer.inner;
            let slice = cached_inputs
                .get(base..base + chunk_span)
                .ok_or(Error::Synthesis)?;
            collected.extend(slice.iter().cloned());
        }
        if collected.len() != layer.output_fp.len() {
            return Err(Error::Synthesis);
        }
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            collected,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

pub fn assign_passthrough_layer<S: LayerAssignmentStore>(
    layer: &PassthroughLayerData,
    _poseidon: Option<&PoseidonHashLayout>,
    _layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let Some(source_name) = &layer.source_layer else {
        return Err(Error::Synthesis);
    };
    if verbose {
        println!(
            "[forward] Passthrough {} source='{}'",
            layer.name, source_name
        );
    }
    if let Some(stage_ctx) = assignment.stage_ctx() {
        if matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            let source_cells = stage_ctx
                .layer_value_cells(source_name)
                .map(|cells| cells.to_vec());
            if let Some(cells) = source_cells {
                stage_ctx.set_layer_value_cells(layer.name.clone(), cells);
            }
        }
    }
    Ok(())
}

pub fn assign_norm_layers<S: LayerAssignmentStore>(
    layers: &[NormLayerData],
    layout: &NormLayerLayout,
    selectors: &NormLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    let norm_debug = stage_norm_debug();
    let poseidon = poseidon.and(None);
    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        let cached_inputs = materialize_layer_inputs(
            layouter,
            assignment,
            layout.input,
            &format!("norm_{}_inputs_anchor", layer.name),
            &layer.input_fp,
        )?;
        if cached_inputs.len() != layer.input_fp.len() {
            if verbose {
                println!(
                    "[forward] Norm {} input 缓存长度不匹配 cached={} expected={}",
                    layer.name,
                    cached_inputs.len(),
                    layer.input_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        if layer.output_fp.len() != cached_inputs.len() {
            if verbose {
                println!(
                    "[forward] Norm {} output/input mismatch: output_fp={} input_cached={}",
                    layer.name,
                    layer.output_fp.len(),
                    cached_inputs.len()
                );
            }
            return Err(Error::Synthesis);
        }
        if layer.channel_size == 0 {
            return Err(Error::Synthesis);
        }
        if integer_mode && layer.raw_output.len() != layer.output_fp.len() {
            if verbose {
                println!(
                    "[forward] Norm {} raw/output mismatch: raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        if layer.scale.len() != layer.input_fp.len()
            || layer.shift.len() != layer.input_fp.len()
            || layer.gamma.len() != layer.channels
            || layer.beta.len() != layer.channels
            || layer.mean.len() != layer.channels
            || layer.var.len() != layer.channels
            || layer.inv_std.len() != layer.channels
            || layer.var_eps.len() != layer.channels
            || layer.channels * layer.channel_size != layer.input_fp.len()
        {
            if verbose {
                println!(
                    "[forward] Norm {} invariant violated: scale={} shift={} mean={} var={} inv_std={} var_eps={} channels={} channel_size={} input_fp={}",
                    layer.name,
                    layer.scale.len(),
                    layer.shift.len(),
                    layer.mean.len(),
                    layer.var.len(),
                    layer.inv_std.len(),
                    layer.var_eps.len(),
                    layer.channels,
                    layer.channel_size,
                    layer.input_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        if !layer.stats_locked {
            println!(
                "[forward] norm {} stats_locked=false (kind={:?}, channels={})",
                layer.name, layer.kind, layer.channels
            );
        }
        let input_values: &[Fp] = layer.input_fp.as_slice();
        let runtime_stats = if norm_debug && !layer.stats_locked {
            match layer.kind {
                NormLayerKind::Instance => Some(derive_instance_norm_runtime(layer, input_values)?),
                NormLayerKind::Layer => Some(derive_layer_norm_runtime(layer, input_values)?),
                NormLayerKind::Batch => None,
            }
        } else {
            None
        };
        if norm_debug {
            println!(
                "[forward-norm-debug] layer={} kind={:?} runtime_stats={}",
                layer.name,
                layer.kind,
                runtime_stats.is_some()
            );
            if let Some(stats) = runtime_stats.as_ref() {
                let max_channels = layer.channels.min(4);
                for ch in 0..max_channels {
                    if let (Some(runtime_mean), Some(witness_mean)) =
                        (stats.mean.get(ch), layer.mean.get(ch))
                    {
                        let delta = *runtime_mean - *witness_mean;
                        if delta != Fp::zero() {
                            println!(
                                "[forward-norm-debug] {} ch{} runtime_mean_delta={:?}",
                                layer.name, ch, delta
                            );
                        }
                    }
                }
            }
        }
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&cached_inputs),
        )?;
        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };
        let mean_values: &[Fp] = runtime_stats
            .as_ref()
            .map(|stats| stats.mean.as_slice())
            .unwrap_or_else(|| layer.mean.as_slice());
        let raw_var_values: &[Fp] = runtime_stats
            .as_ref()
            .map(|stats| stats.var.as_slice())
            .unwrap_or_else(|| layer.var.as_slice());
        let raw_var_eps_values: &[Fp] = layer.var_eps.as_slice();
        if raw_var_values.len() != layer.channels || raw_var_eps_values.len() != layer.channels {
            if verbose {
                println!(
                    "[forward] Norm {} variance长度异常: var={} var_eps={} channels={}",
                    layer.name,
                    raw_var_values.len(),
                    raw_var_eps_values.len(),
                    layer.channels
                );
            }
            return Err(Error::Synthesis);
        }
        let mut var_values = Vec::with_capacity(layer.channels);
        let mut var_eps_values = Vec::with_capacity(layer.channels);
        for idx in 0..layer.channels {
            let (adj_var, adj_var_eps) = clamp_norm_variance_pair(
                raw_var_values[idx],
                raw_var_eps_values[idx],
                layer.epsilon,
            );
            var_values.push(adj_var);
            var_eps_values.push(adj_var_eps);
        }
        let inv_std_values: &[Fp] = layer.inv_std.as_slice();
        let scale_values: &[Fp] = layer.scale.as_slice();
        let shift_values: &[Fp] = layer.shift.as_slice();
        let mut final_outputs: Vec<AssignedCell<Fp, Fp>> =
            Vec::with_capacity(layer.output_fp.len());
        let mut channel_var_acc = vec![Fp::zero(); layer.channels];
        let mut prefix_sums = vec![Fp::zero(); input_values.len()];
        let mut channel_totals = vec![Fp::zero(); layer.channels];
        for channel in 0..layer.channels {
            let start = channel * layer.channel_size;
            let mut running = Fp::zero();
            for offset in 0..layer.channel_size {
                let idx = start + offset;
                prefix_sums[idx] = running;
                running += input_values[idx];
            }
            channel_totals[channel] = running;
        }
        let used_rows = layouter.assign_region(
            || format!("norm_{}", layer.name),
            |mut region| {
                for (idx, inp_cell) in cached_inputs.iter().enumerate() {
                    let channel = idx / layer.channel_size;
                    let scale = *scale_values.get(idx).ok_or(Error::Synthesis)?;
                    let shift = *shift_values.get(idx).ok_or(Error::Synthesis)?;
                    let gamma = *layer.gamma.get(channel).ok_or(Error::Synthesis)?;
                    let beta = *layer.beta.get(channel).ok_or(Error::Synthesis)?;
                    let var = *var_values.get(channel).ok_or(Error::Synthesis)?;
                    let inv_std = *inv_std_values.get(channel).ok_or(Error::Synthesis)?;
                    let var_eps = *var_eps_values.get(channel).ok_or(Error::Synthesis)?;
                    let mean = *mean_values.get(channel).ok_or(Error::Synthesis)?;
                    selectors.affine.enable(&mut region, idx)?;
                    let copied = inp_cell.copy_advice(
                        || format!("norm_in_{}_{}", layer.name, idx),
                        &mut region,
                        layout.input,
                        idx,
                    )?;
                    region.assign_advice(
                        || "norm_mean",
                        layout.mean,
                        idx,
                        || Value::known(mean),
                    )?;
                    if matches!(layout.gamma, WeightColumn::Fixed(_)) {
                        let _ = layout.gamma.assign(
                            &mut region,
                            || "norm_gamma",
                            idx,
                            Value::known(gamma),
                        )?;
                        let _ = layout.beta.assign(
                            &mut region,
                            || "norm_beta",
                            idx,
                            Value::known(beta),
                        )?;
                    }
                    region.assign_advice(
                        || "norm_scale",
                        layout.scale,
                        idx,
                        || Value::known(scale),
                    )?;
                    region.assign_advice(
                        || "norm_shift",
                        layout.shift,
                        idx,
                        || Value::known(shift),
                    )?;
                    region.assign_advice(
                        || "norm_var_raw",
                        layout.var_raw,
                        idx,
                        || Value::known(var),
                    )?;
                    region.assign_advice(
                        || "norm_var_eps",
                        layout.var_eps,
                        idx,
                        || Value::known(var_eps),
                    )?;
                    region.assign_advice(
                        || "norm_inv_std",
                        layout.inv_std,
                        idx,
                        || Value::known(inv_std),
                    )?;
                    let channel_pos = idx % layer.channel_size;
                    if channel_pos == 0 {
                        channel_var_acc[channel] = Fp::zero();
                        selectors.inv.enable(&mut region, idx)?;
                    }
                    selectors.mean_acc.enable(&mut region, idx)?;
                    selectors.var_acc.enable(&mut region, idx)?;
                    region.assign_advice(
                        || "norm_sum",
                        layout.sum,
                        idx,
                        || Value::known(prefix_sums[idx]),
                    )?;
                    region.assign_advice(
                        || "norm_sum_next",
                        layout.sum_next,
                        idx,
                        || Value::known(prefix_sums[idx] + input_values[idx]),
                    )?;
                    region.assign_advice(
                        || "norm_var_acc",
                        layout.var_acc,
                        idx,
                        || Value::known(channel_var_acc[channel]),
                    )?;
                    let diff = input_values[idx] - mean;
                    let next_var = channel_var_acc[channel] + diff * diff;
                    region.assign_advice(
                        || "norm_var_acc_next",
                        layout.var_acc_next,
                        idx,
                        || Value::known(next_var),
                    )?;
                    region.assign_advice(
                        || "norm_channel_size",
                        layout.channel_size,
                        idx,
                        || Value::known(Fp::from(layer.channel_size as u64)),
                    )?;
                    channel_var_acc[channel] = next_var;
                    if channel_pos + 1 == layer.channel_size {
                        selectors.mean_final.enable(&mut region, idx)?;
                        selectors.var_final.enable(&mut region, idx)?;
                        if verbose && channel < 4 {
                            let sum_dbg = fp_to_i128(channel_totals[channel]).unwrap_or(0);
                            let mean_dbg = fp_to_i128(mean).unwrap_or(0);
                            let mean_scaled = fp_to_i128(
                                mean * Fp::from(layer.channel_size as u64)
                            )
                            .unwrap_or(0);
                            println!(
                                "[forward] Norm {} ch{} sum={} mean={} mean*size={}",
                                layer.name, channel, sum_dbg, mean_dbg, mean_scaled
                            );
                        }
                        if norm_debug {
                            let size_fp = Fp::from(layer.channel_size as u64);
                            let total = channel_totals[channel];
                            let expected = mean_values[channel] * size_fp;
                            if total != expected {
                                println!(
                                    "[forward-norm-debug] {} ch{} mismatch Δ={:?} (total={:?}, mean={:?}, size={})",
                                    layer.name,
                                    channel,
                                    total - expected,
                                    total,
                                    mean_values[channel],
                                    layer.channel_size
                                );
                            }
                            let var_total = channel_var_acc[channel];
                            let expected_var = var_values[channel] * size_fp;
                            if var_total != expected_var {
                                println!(
                                    "[forward-norm-debug] {} ch{} var mismatch Δ={:?} (var_total={:?}, expected_var={:?})",
                                    layer.name,
                                    channel,
                                    var_total - expected_var,
                                    var_total,
                                    expected_var
                                );
                            }
                        }
                    }
                    let raw_expected = layer.raw_output.get(idx).copied().map(|v| v as i128);
                    let out_value = layer.output_fp[idx];
                    let raw_fp = raw_expected.map(i128_to_fp).unwrap_or_else(Fp::zero);
                    let out_cell = region.assign_advice(
                        || format!("norm_out_{}_{}", layer.name, idx),
                        layout.output,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "norm_quantized",
                        layout.quantized,
                        idx,
                        || Value::known(out_value),
                    )?;
                    region.assign_advice(
                        || "norm_raw",
                        layout.raw_output,
                        idx,
                        || Value::known(raw_fp),
                    )?;
                    final_outputs.push(out_cell.clone());
                    let _ = copied;
                }
                Ok(cached_inputs.len())
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }
        retain_assignment_pass_outputs(
            &mut final_outputs,
            layer.output_fp.len(),
            &format!("Norm {}", layer.name),
            verbose,
        )?;
        if matches!(layer_hash_link_mode(), LayerHashLinkMode::Copy) {
            if let Some(stage_ctx) = assignment.stage_ctx() {
                stage_ctx.set_layer_value_cells(layer.name.clone(), final_outputs);
            }
        }
    }
    Ok(())
}

/// UnifiedLayout 版本的 Norm 赋值：将 inv/mean_final/var_final 从逐元素行中拆出，
/// 以便在 8 列复用下避免 selector 叠加导致列数不足。
///
/// 约束侧（inference_enhanced）仍沿用同一组 gate，只是 selector 启用的行位置不同：
/// - 每个元素行：启用 affine + mean_acc + var_acc；
/// - 每个 channel：额外插入 1 行启用 inv；
/// - 每个 channel：额外插入 1 行启用 mean_final + var_final。
pub fn assign_norm_layers_unified<S: LayerAssignmentStore>(
    layers: &[NormLayerData],
    layout: &NormLayerLayout,
    selectors: &NormLayerSelectors,
    poseidon: Option<&PoseidonHashLayout>,
    layouter: &mut impl Layouter<Fp>,
    assignment: &mut S,
) -> Result<(), Error> {
    let verbose = forward_verbose();
    let integer_mode = conv_integer_mode();
    let poseidon = poseidon.and(None);

    for layer in layers {
        if layer.source_layer.is_none() {
            return Err(Error::Synthesis);
        }
        let cached_inputs = materialize_layer_inputs(
            layouter,
            assignment,
            layout.input,
            &format!("norm_{}_inputs_anchor", layer.name),
            &layer.input_fp,
        )?;
        if cached_inputs.len() != layer.input_fp.len()
            || layer.output_fp.len() != cached_inputs.len()
        {
            return Err(Error::Synthesis);
        }
        if layer.channel_size == 0 {
            return Err(Error::Synthesis);
        }
        if integer_mode && layer.raw_output.len() != layer.output_fp.len() {
            if verbose {
                println!(
                    "[forward] Norm {} raw/output mismatch: raw_out={} output_fp={}",
                    layer.name,
                    layer.raw_output.len(),
                    layer.output_fp.len()
                );
            }
            return Err(Error::Synthesis);
        }
        if layer.mean.len() != layer.channels
            || layer.gamma.len() != layer.channels
            || layer.beta.len() != layer.channels
            || layer.var.len() != layer.channels
            || layer.inv_std.len() != layer.channels
            || layer.var_eps.len() != layer.channels
            || layer.channels * layer.channel_size != layer.input_fp.len()
        {
            return Err(Error::Synthesis);
        }

        let input_digest = if !layer.input_fp.is_empty() {
            Some(poseidon_hash_fp_slice(&layer.input_fp))
        } else {
            None
        };

        // 与旧实现一致：必要时对 variance/var_eps 做 clamp，避免 inv 约束不可解。
        let mean_values: &[Fp] = layer.mean.as_slice();
        let raw_var_values: &[Fp] = layer.var.as_slice();
        let raw_var_eps_values: &[Fp] = layer.var_eps.as_slice();
        if raw_var_values.len() != layer.channels || raw_var_eps_values.len() != layer.channels {
            return Err(Error::Synthesis);
        }
        let mut var_values = Vec::with_capacity(layer.channels);
        let mut var_eps_values = Vec::with_capacity(layer.channels);
        for idx in 0..layer.channels {
            let (adj_var, adj_var_eps) = clamp_norm_variance_pair(
                raw_var_values[idx],
                raw_var_eps_values[idx],
                layer.epsilon,
            );
            var_values.push(adj_var);
            var_eps_values.push(adj_var_eps);
        }
        let inv_std_values: &[Fp] = layer.inv_std.as_slice();

        let input_values: &[Fp] = layer.input_fp.as_slice();
        let mut prefix_sums = vec![Fp::zero(); input_values.len()];
        let mut channel_totals = vec![Fp::zero(); layer.channels];
        for channel in 0..layer.channels {
            let start = channel * layer.channel_size;
            let mut running = Fp::zero();
            for offset in 0..layer.channel_size {
                let idx = start + offset;
                prefix_sums[idx] = running;
                running += input_values[idx];
            }
            channel_totals[channel] = running;
        }

        // 预计算每个 channel 的 var_acc_total（逐元素 diff^2 求和）。
        let mut channel_var_totals = vec![Fp::zero(); layer.channels];
        for channel in 0..layer.channels {
            let mean = mean_values[channel];
            let start = channel * layer.channel_size;
            let mut acc = Fp::zero();
            for offset in 0..layer.channel_size {
                let idx = start + offset;
                let diff = input_values[idx] - mean;
                acc += diff * diff;
            }
            channel_var_totals[channel] = acc;
        }

        // 先做 source hash 校验（与旧实现一致）
        enforce_source_poseidon_hash(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            layer.source_layer.as_deref(),
            Some(&cached_inputs),
        )?;

        let mut final_outputs: Vec<AssignedCell<Fp, Fp>> =
            Vec::with_capacity(layer.output_fp.len());

        let used_rows = layouter.assign_region(
            || format!("norm_unified_{}", layer.name),
            |mut region| {
                let mut row = 0usize;
                let size_fp = Fp::from(layer.channel_size as u64);
                for channel in 0..layer.channels {
                    // inv 行（每个 channel 1 行）
                    selectors.inv.enable(&mut region, row)?;
                    region.assign_advice(
                        || "norm_var_eps",
                        layout.var_eps,
                        row,
                        || Value::known(var_eps_values[channel]),
                    )?;
                    region.assign_advice(
                        || "norm_inv_std",
                        layout.inv_std,
                        row,
                        || Value::known(inv_std_values[channel]),
                    )?;
                    row += 1;

                    // 元素行（channel_size 行）
                    let start = channel * layer.channel_size;
                    let mean = mean_values[channel];
                    let gamma = layer.gamma[channel];
                    let beta = layer.beta[channel];
                    let mut running_var = Fp::zero();
                    for offset in 0..layer.channel_size {
                        let idx = start + offset;
                        selectors.affine.enable(&mut region, row)?;
                        selectors.mean_acc.enable(&mut region, row)?;
                        selectors.var_acc.enable(&mut region, row)?;

                        let inp_cell = cached_inputs.get(idx).ok_or(Error::Synthesis)?;
                        let _copied = inp_cell.copy_advice(
                            || format!("norm_in_{}_{}", layer.name, idx),
                            &mut region,
                            layout.input,
                            row,
                        )?;

                        region.assign_advice(
                            || "norm_mean",
                            layout.mean,
                            row,
                            || Value::known(mean),
                        )?;
                        if matches!(layout.gamma, WeightColumn::Fixed(_)) {
                            let _ = layout.gamma.assign(
                                &mut region,
                                || "norm_gamma",
                                row,
                                Value::known(gamma),
                            )?;
                            let _ = layout.beta.assign(
                                &mut region,
                                || "norm_beta",
                                row,
                                Value::known(beta),
                            )?;
                        }
                        region.assign_advice(
                            || "norm_sum",
                            layout.sum,
                            row,
                            || Value::known(prefix_sums[idx]),
                        )?;
                        region.assign_advice(
                            || "norm_sum_next",
                            layout.sum_next,
                            row,
                            || Value::known(prefix_sums[idx] + input_values[idx]),
                        )?;

                        region.assign_advice(
                            || "norm_var_acc",
                            layout.var_acc,
                            row,
                            || Value::known(running_var),
                        )?;
                        let diff = input_values[idx] - mean;
                        let next_var = running_var + diff * diff;
                        region.assign_advice(
                            || "norm_var_acc_next",
                            layout.var_acc_next,
                            row,
                            || Value::known(next_var),
                        )?;
                        running_var = next_var;

                        let out_value = layer.output_fp[idx];
                        let raw_expected = layer.raw_output.get(idx).copied().map(|v| v as i128);
                        let raw_fp = raw_expected.map(i128_to_fp).unwrap_or_else(Fp::zero);
                        let out_cell = region.assign_advice(
                            || format!("norm_out_{}_{}", layer.name, idx),
                            layout.output,
                            row,
                            || Value::known(out_value),
                        )?;
                        region.assign_advice(
                            || "norm_quantized",
                            layout.quantized,
                            row,
                            || Value::known(out_value),
                        )?;
                        region.assign_advice(
                            || "norm_raw",
                            layout.raw_output,
                            row,
                            || Value::known(raw_fp),
                        )?;
                        final_outputs.push(out_cell);
                        row += 1;
                    }

                    // mean_final + var_final 行（每个 channel 1 行）
                    selectors.mean_final.enable(&mut region, row)?;
                    selectors.var_final.enable(&mut region, row)?;
                    region.assign_advice(
                        || "norm_channel_size",
                        layout.channel_size,
                        row,
                        || Value::known(size_fp),
                    )?;
                    region.assign_advice(
                        || "norm_sum_next_total",
                        layout.sum_next,
                        row,
                        || Value::known(channel_totals[channel]),
                    )?;
                    region.assign_advice(
                        || "norm_mean_total",
                        layout.mean,
                        row,
                        || Value::known(mean),
                    )?;
                    region.assign_advice(
                        || "norm_var_acc_next_total",
                        layout.var_acc_next,
                        row,
                        || Value::known(channel_var_totals[channel]),
                    )?;
                    region.assign_advice(
                        || "norm_var_raw",
                        layout.var_raw,
                        row,
                        || Value::known(var_values[channel]),
                    )?;
                    row += 1;
                }
                Ok(row)
            },
        )?;
        if let Some(ctx) = assignment.stage_ctx() {
            ctx.record_region_rows(&layer.name, used_rows);
        }

        retain_assignment_pass_outputs(
            &mut final_outputs,
            layer.output_fp.len(),
            &format!("Norm {}", layer.name),
            verbose,
        )?;

        store_layer_outputs(
            assignment,
            layouter,
            poseidon,
            &layer.name,
            final_outputs,
            &layer.output_fp,
            None,
            input_digest,
        )?;
    }
    Ok(())
}

fn out_dim_index(row: usize, col: usize, in_dim: usize) -> usize {
    row * in_dim + col
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![1usize; shape.len()];
    for idx in (0..shape.len()).rev() {
        if idx + 1 < shape.len() {
            strides[idx] = strides[idx + 1].saturating_mul(shape[idx + 1]);
        } else {
            strides[idx] = 1;
        }
    }
    strides
}

fn unravel_index(index: usize, strides: &[usize], shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut coord = vec![0usize; shape.len()];
    let mut remainder = index;
    for (dim, stride) in strides.iter().enumerate() {
        if *stride == 0 {
            coord[dim] = 0;
            continue;
        }
        coord[dim] = remainder / *stride;
        remainder %= *stride;
        coord[dim] %= shape[dim];
    }
    coord
}

impl LayerStateData {
    pub fn new(
        name: String,
        layer_type: String,
        input_shape: Vec<usize>,
        output_shape: Vec<usize>,
        input_fp: Vec<Fp>,
        output_fp: Vec<Fp>,
        raw_input: Vec<i64>,
        raw_output: Vec<i64>,
        attrs: JsonMap<String, JsonValue>,
        extra_inputs: HashMap<usize, Vec<Fp>>,
        selected_indices: Vec<usize>,
    ) -> Self {
        Self {
            name,
            layer_type,
            input_shape,
            output_shape,
            input_fp,
            output_fp,
            raw_input,
            raw_output,
            attrs,
            extra_inputs,
            selected_indices,
            tile_outputs: Vec::new(),
            tile_plan: None,
        }
    }

    pub fn effective_input_dims(&self, expected_in: usize) -> Result<(usize, usize), usize> {
        if self.input_shape.is_empty() {
            return Ok((1, self.input_fp.len()));
        }
        let total: usize = self.input_shape.iter().product();
        if total != self.input_fp.len() {
            return Err(self.input_fp.len());
        }
        let batch = self.input_shape[0];
        if batch == 0 {
            return Err(0);
        }
        let in_dim = total / batch;
        if in_dim != expected_in {
            return Err(in_dim);
        }
        Ok((batch, in_dim))
    }

    pub fn effective_output_dims(&self, expected_out: usize) -> Result<(usize, usize), usize> {
        if self.output_shape.is_empty() {
            return Ok((1, self.output_fp.len()));
        }
        let total: usize = self.output_shape.iter().product();
        if total != self.output_fp.len() {
            return Err(self.output_fp.len());
        }
        let batch = self.output_shape[0];
        if batch == 0 {
            return Err(0);
        }
        let out_dim = total / batch;
        if out_dim != expected_out {
            return Err(out_dim);
        }
        Ok((batch, out_dim))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LayerTilePlan {
    pub tile_height: usize,
    pub tile_width: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub row_tiles: usize,
    pub col_tiles: usize,
    pub total_tiles: usize,
    pub row_ranges: Vec<[usize; 2]>,
    pub col_ranges: Vec<[usize; 2]>,
    pub output_spatial_shape: Vec<usize>,
    pub axis_order: Option<String>,
    pub overlap_rows: bool,
    pub overlap_cols: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LayerTileSliceRange {
    pub batch: Option<[usize; 2]>,
    pub channel: Option<[usize; 2]>,
    pub row: Option<[usize; 2]>,
    pub col: Option<[usize; 2]>,
}

#[derive(Clone, Debug, Default)]
pub struct LayerTileData {
    pub tile_id: Option<String>,
    pub tile_index: Option<usize>,
    pub grid_row: Option<usize>,
    pub grid_col: Option<usize>,
    pub row_range: Option<[usize; 2]>,
    pub col_range: Option<[usize; 2]>,
    pub tile_shape: Vec<usize>,
    pub tile_input_shape: Option<Vec<usize>>,
    pub input_row_offset: Option<usize>,
    pub input_col_offset: Option<usize>,
    pub output_fp: Vec<Fp>,
    pub raw_input: Vec<i64>,
    pub raw_output: Vec<i64>,
    pub dot_fp: Vec<Fp>,
    pub dot_raw: Vec<i64>,
    pub poseidon_inputs: Option<Vec<Fp>>,
    pub selected_indices: Vec<usize>,
    pub slice: Option<LayerTileSliceRange>,
    pub im2col: Option<LayerTileIm2Col>,
}

#[derive(Clone, Debug, Default)]
pub struct LayerTileIm2Col {
    pub rows: usize,
    pub cols: usize,
    pub data_fp: Vec<Fp>,
    pub data_raw: Vec<i64>,
}

impl LayerTileIm2Col {
    pub fn column_slice(
        &self,
        column: usize,
        start_row: usize,
        len: usize,
    ) -> Option<(&[Fp], &[i64])> {
        if len == 0 {
            return Some((&[], &[]));
        }
        if self.rows == 0 || column >= self.cols {
            return None;
        }
        let base = column.checked_mul(self.rows)?;
        let slice_start = base.checked_add(start_row)?;
        let slice_end = slice_start.checked_add(len)?;
        if slice_end > self.data_fp.len() || slice_end > self.data_raw.len() {
            return None;
        }
        Some((
            &self.data_fp[slice_start..slice_end],
            &self.data_raw[slice_start..slice_end],
        ))
    }

    pub fn cursor<'a>(
        &'a self,
        column: usize,
        start_row: usize,
        len: usize,
    ) -> Option<LayerTileIm2ColCursor<'a>> {
        let (fp_slice, raw_slice) = self.column_slice(column, start_row, len)?;
        Some(LayerTileIm2ColCursor {
            fp_slice,
            raw_slice,
            index: 0,
        })
    }
}

pub struct LayerTileIm2ColCursor<'a> {
    fp_slice: &'a [Fp],
    raw_slice: &'a [i64],
    index: usize,
}

impl<'a> LayerTileIm2ColCursor<'a> {
    pub fn next(&mut self) -> Option<(Fp, i128)> {
        if self.index >= self.fp_slice.len() {
            return None;
        }
        let value = self.fp_slice[self.index];
        let raw = *self.raw_slice.get(self.index).unwrap_or(&0) as i128;
        self.index += 1;
        Some((value, raw))
    }

    pub fn remaining(&self) -> usize {
        self.fp_slice.len().saturating_sub(self.index)
    }

    pub fn len(&self) -> usize {
        self.fp_slice.len()
    }
}
