//! 将 ONNX 层序列映射到 Halo2 子电路配置、witness 与查表数据。

#![cfg(feature = "onnx_support")]
use crate::{
    circuits::ml_ops::{
        activation::{ReluChip, ReluConfig},
        linear::{LinearLayerChip, LinearLayerConfig},
        multilayer::{ElementOperand, LayerType},
        onnx::{load_onnx_model, OnnxParseError},
        softmax::{SoftmaxChip, SoftmaxConfig},
    },
    utils::lookup::{
        LogLutEntry, LogLutFile, LogTable, ReluLutEntry, ReluLutFile, ReluTable, SoftmaxLutEntry,
        SoftmaxLutFile, SoftmaxTable,
    },
};
use halo2_proofs::plonk::ConstraintSystem;
use halo2curves::bn256::Fr as Fp;
use halo2curves::ff::PrimeField;
use serde::Serialize;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// 量化配置及查表信息导出结构。
#[derive(Clone, Debug, Serialize)]
pub struct LookupArtifacts {
    pub relu: Option<LookupTableInfo>,
    pub softmax: Option<SoftmaxTableInfo>,
    pub log: Option<LogTableInfo>,
    pub relu_lut: Option<String>,
    pub softmax_lut: Option<String>,
    pub log_lut: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LookupTableInfo {
    pub min: i64,
    pub max: i64,
    pub scale: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SoftmaxTableInfo {
    pub min: i64,
    pub max: i64,
    pub input_scale: u32,
    pub exp_scale: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct LogTableInfo {
    pub min: i64,
    pub max: i64,
    pub input_scale: u32,
    pub log_scale: u32,
}

/// 解析 ONNX 模型，生成层序列与查表信息。
pub fn compile_onnx_model<P: AsRef<Path>>(
    path: P,
) -> Result<
    (
        Vec<LayerType>,
        LookupArtifacts,
        ReluTable,
        SoftmaxTable,
        LogTable,
    ),
    OnnxParseError,
> {
    let parsed = load_onnx_model(path)?;
    let importer = crate::circuits::ml_ops::onnx::OnnxImporter::new(parsed);
    let layers = importer.to_proxyzk_layers()?;

    // 临时：按需求创建默认 ReLU / Softmax 查表元数据。
    let relu_table = ReluTable::new(-256..=256, 1024);
    let softmax_table = SoftmaxTable::new(-256..=256, 1024, 4096);
    let log_table = LogTable::new(1..=softmax_table.max(), 1024, 4096);

    let artifacts = LookupArtifacts {
        relu: Some(LookupTableInfo {
            min: relu_table.min(),
            max: relu_table.max(),
            scale: relu_table.scale(),
        }),
        softmax: Some(SoftmaxTableInfo {
            min: softmax_table.min(),
            max: softmax_table.max(),
            input_scale: softmax_table.input_scale(),
            exp_scale: softmax_table.exp_scale(),
        }),
        log: Some(LogTableInfo {
            min: log_table.min(),
            max: log_table.max(),
            input_scale: log_table.input_scale(),
            log_scale: log_table.log_scale(),
        }),
        relu_lut: None,
        softmax_lut: None,
        log_lut: None,
    };

    Ok((layers, artifacts, relu_table, softmax_table, log_table))
}

/// 将层序列编排进 ConstraintSystem，返回芯片集合。
pub fn configure_from_layers(
    layers: &[LayerType],
    meta: &mut ConstraintSystem<Fp>,
) -> (
    Vec<LinearLayerConfig>,
    ReluConfig,
    SoftmaxConfig,
    ReluTable,
    SoftmaxTable,
) {
    let relu_table = ReluTable::new(-256..=256, 1024);
    let softmax_table = SoftmaxTable::new(-256..=256, 1024, 4096);

    let relu_cols = ReluTable::configure(meta);
    let relu_cfg = ReluConfig::configure(meta, &relu_cols);

    let softmax_cols = SoftmaxTable::configure(meta);
    let softmax_cfg = SoftmaxConfig::configure(meta, &softmax_cols);

    let mut linear_cfgs = Vec::new();
    for layer in layers {
        if matches!(layer, LayerType::Linear { .. }) {
            linear_cfgs.push(LinearLayerConfig::configure(meta));
        }
    }

    (
        linear_cfgs,
        relu_cfg,
        softmax_cfg,
        relu_table,
        softmax_table,
    )
}

/// 根据配置构造芯片对象。
pub fn instantiate_chips(
    linear_cfgs: Vec<LinearLayerConfig>,
    relu_cfg: ReluConfig,
    softmax_cfg: SoftmaxConfig,
    relu_table: ReluTable,
    softmax_table: SoftmaxTable,
) -> (Vec<LinearLayerChip>, ReluChip, SoftmaxChip) {
    let linear_chips = linear_cfgs.into_iter().map(LinearLayerChip::new).collect();
    let relu_chip = ReluChip::new(relu_cfg, relu_table);
    let softmax_chip = SoftmaxChip::new(softmax_cfg, softmax_table);
    (linear_chips, relu_chip, softmax_chip)
}

#[derive(Clone, Debug, Serialize)]
pub struct SerializableLayer {
    pub kind: String,
    pub params: serde_json::Value,
}

#[derive(Clone, Debug, Serialize)]
pub struct PipelineOutput {
    pub layers: Vec<SerializableLayer>,
    pub lookup: LookupArtifacts,
}

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error(transparent)]
    Onnx(#[from] OnnxParseError),
    #[error("写入文件失败: {path:?}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

pub fn export_pipeline_artifacts<P: AsRef<Path>, Q: AsRef<Path>>(
    onnx_path: P,
    output_dir: Q,
) -> Result<PathBuf, PipelineError> {
    let (layers, mut lookup, relu_table, softmax_table, log_table) =
        compile_onnx_model(&onnx_path)?;
    let descriptors: Vec<SerializableLayer> = layers.iter().map(describe_layer).collect();
    let dir = output_dir.as_ref();
    std::fs::create_dir_all(dir).map_err(|source| PipelineError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let path = dir.join("model_pipeline.json");

    let relu_lut_path = dir.join("relu_table.lut");
    write_relu_lut(
        &relu_lut_path,
        relu_table.min(),
        relu_table.max(),
        relu_table.scale(),
    )
    .map_err(|source| PipelineError::Io {
        path: relu_lut_path.clone(),
        source,
    })?;
    let softmax_lut_path = dir.join("softmax_table.lut");
    write_softmax_lut(
        &softmax_lut_path,
        softmax_table.min(),
        softmax_table.max(),
        softmax_table.input_scale(),
        softmax_table.exp_scale(),
    )
    .map_err(|source| PipelineError::Io {
        path: softmax_lut_path.clone(),
        source,
    })?;
    let log_lut_path = dir.join("log_table.lut");
    write_log_lut(
        &log_lut_path,
        log_table.min(),
        log_table.max(),
        log_table.input_scale(),
        log_table.log_scale(),
    )
    .map_err(|source| PipelineError::Io {
        path: log_lut_path.clone(),
        source,
    })?;

    lookup.relu_lut = Some(relu_lut_path.to_string_lossy().into_owned());
    lookup.softmax_lut = Some(softmax_lut_path.to_string_lossy().into_owned());
    lookup.log_lut = Some(log_lut_path.to_string_lossy().into_owned());

    let final_output = PipelineOutput {
        layers: descriptors,
        lookup,
    };
    let final_data = serde_json::to_vec_pretty(&final_output).expect("serialize pipeline output");
    std::fs::write(&path, final_data).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    Ok(path)
}

fn write_relu_lut<P: AsRef<Path>>(path: P, min: i64, max: i64, scale: u32) -> std::io::Result<()> {
    let entries: Vec<ReluLutEntry> = (min..=max)
        .map(|input| ReluLutEntry {
            input,
            output: if input >= 0 { input } else { 0 },
        })
        .collect();
    let payload = ReluLutFile {
        min,
        max,
        scale,
        entries,
        ranges: Vec::new(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(path, bytes)
}

fn write_softmax_lut<P: AsRef<Path>>(
    path: P,
    min: i64,
    max: i64,
    input_scale: u32,
    exp_scale: u32,
) -> std::io::Result<()> {
    let entries: Vec<SoftmaxLutEntry> = (min..=max)
        .map(|input| {
            let exp_val = ((input as f64) / (input_scale as f64)).exp();
            let scaled = (exp_val * exp_scale as f64).round();
            let exp_int = scaled.clamp(i64::MIN as f64, i64::MAX as f64).round() as i64;
            SoftmaxLutEntry {
                input,
                exp: exp_int,
            }
        })
        .collect();
    let payload = SoftmaxLutFile {
        min,
        max,
        input_scale,
        exp_scale,
        entries,
        ranges: Vec::new(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(path, bytes)
}

fn write_log_lut<P: AsRef<Path>>(
    path: P,
    min: i64,
    max: i64,
    input_scale: u32,
    log_scale: u32,
) -> std::io::Result<()> {
    let start = min.max(1);
    let entries: Vec<LogLutEntry> = if start > max {
        Vec::new()
    } else {
        (start..=max)
            .map(|input| {
                let val = ((input as f64) / (input_scale as f64)).ln();
                let scaled = (val * log_scale as f64).round();
                let log_int = scaled.clamp(i64::MIN as f64, i64::MAX as f64).round() as i64;
                LogLutEntry {
                    input,
                    log: log_int,
                }
            })
            .collect()
    };
    let payload = LogLutFile {
        min,
        max,
        input_scale,
        log_scale,
        entries,
        ranges: Vec::new(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(path, bytes)
}

fn describe_layer(layer: &LayerType) -> SerializableLayer {
    use LayerType::*;
    match layer {
        Linear {
            input_size,
            output_size,
            ..
        } => SerializableLayer {
            kind: "linear".into(),
            params: serde_json::json!({"input_size": input_size, "output_size": output_size }),
        },
        Conv2d {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            ..
        } => SerializableLayer {
            kind: "conv2d".into(),
            params: serde_json::json!({
                "in_channels": in_channels,
                "out_channels": out_channels,
                "kernel": kernel_size,
                "stride": stride,
                "padding": padding
            }),
        },
        ReLU => SerializableLayer {
            kind: "relu".into(),
            params: serde_json::json!({}),
        },
        Softmax => SerializableLayer {
            kind: "softmax".into(),
            params: serde_json::json!({}),
        },
        Sigmoid => SerializableLayer {
            kind: "sigmoid".into(),
            params: serde_json::json!({}),
        },
        Tanh => SerializableLayer {
            kind: "tanh".into(),
            params: serde_json::json!({}),
        },
        BatchNorm {
            gamma,
            beta,
            running_mean,
            running_var,
            epsilon,
        } => SerializableLayer {
            kind: "batch_norm".into(),
            params: serde_json::json!({
                "gamma": gamma.iter().map(fp_to_hex).collect::<Vec<_>>(),
                "beta": beta.iter().map(fp_to_hex).collect::<Vec<_>>(),
                "running_mean": running_mean.iter().map(fp_to_hex).collect::<Vec<_>>(),
                "running_var": running_var.iter().map(fp_to_hex).collect::<Vec<_>>(),
                "epsilon": epsilon
            }),
        },
        MaxPool {
            kernel_size,
            stride,
        } => SerializableLayer {
            kind: "max_pool".into(),
            params: serde_json::json!({"kernel": kernel_size, "stride": stride}),
        },
        AvgPool {
            kernel_size,
            stride,
            padding,
        } => SerializableLayer {
            kind: "avg_pool".into(),
            params: serde_json::json!({
                "kernel": kernel_size,
                "stride": stride,
                "padding": padding,
            }),
        },
        Dropout { p } => SerializableLayer {
            kind: "dropout".into(),
            params: serde_json::json!({"p": p}),
        },
        Flatten => SerializableLayer {
            kind: "flatten".into(),
            params: serde_json::json!({}),
        },
        Reshape { shape } => SerializableLayer {
            kind: "reshape".into(),
            params: serde_json::json!({"shape": shape}),
        },
        LayerNorm {
            gamma,
            beta,
            epsilon,
        } => SerializableLayer {
            kind: "layer_norm".into(),
            params: serde_json::json!({
                "gamma": gamma.iter().map(fp_to_hex).collect::<Vec<_>>(),
                "beta": beta.iter().map(fp_to_hex).collect::<Vec<_>>(),
                "epsilon": epsilon
            }),
        },
        GELU => SerializableLayer {
            kind: "gelu".into(),
            params: serde_json::json!({}),
        },
        Add { lhs, rhs } => SerializableLayer {
            kind: "add".into(),
            params: serde_json::json!({
                "lhs": describe_operand(lhs),
                "rhs": describe_operand(rhs)
            }),
        },
        Sub { lhs, rhs } => SerializableLayer {
            kind: "sub".into(),
            params: serde_json::json!({
                "lhs": describe_operand(lhs),
                "rhs": describe_operand(rhs)
            }),
        },
        Mul { lhs, rhs } => SerializableLayer {
            kind: "mul".into(),
            params: serde_json::json!({
                "lhs": describe_operand(lhs),
                "rhs": describe_operand(rhs)
            }),
        },
        Div { lhs, rhs } => SerializableLayer {
            kind: "div".into(),
            params: serde_json::json!({
                "lhs": describe_operand(lhs),
                "rhs": describe_operand(rhs)
            }),
        },
        _ => SerializableLayer {
            kind: "unsupported".into(),
            params: serde_json::json!({}),
        },
    }
}

fn fp_to_hex(value: &Fp) -> String {
    let repr = value.to_repr();
    hex::encode(repr.as_ref())
}

fn describe_operand(op: &ElementOperand) -> serde_json::Value {
    match op {
        ElementOperand::Current => serde_json::json!({ "type": "current" }),
        ElementOperand::Input => serde_json::json!({ "type": "input" }),
        ElementOperand::LayerOutput(idx) => serde_json::json!({
            "type": "layer_output",
            "index": idx
        }),
        ElementOperand::Constant(values) => serde_json::json!({
            "type": "constant",
            "len": values.len(),
            "preview": values
                .iter()
                .take(4)
                .map(|v| fp_to_hex(v))
                .collect::<Vec<_>>()
        }),
    }
}
