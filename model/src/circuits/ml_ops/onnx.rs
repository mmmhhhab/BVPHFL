//! ONNX 解析与 Halo2 子电路映射。
//!
//! 主要职责：
//! 1. 读取 Python 侧导出的标准 ONNX 文件（protobuf / `.onnx`）。
//! 2. 将模型图拆分为我们支持的算子序列（线性层、ReLU、Softmax、池化等）。
//! 3. 结合量化策略，将 initializer 转换为有限域元素，供后续 Halo2 电路使用。

use crate::circuits::ml_ops::multilayer::{ElementOperand, LayerType};
use crate::utils::json_utils::f64_to_fp;
use crate::utils::quantization::weight_scale_from_env;
use halo2_proofs::arithmetic::Field;
use halo2curves::bn256::Fr as Fp;
use onnx::onnx::{
    AttributeProto, AttributeProto_AttributeType as AttributeType, ModelProto, TensorProto,
    TensorProto_DataType as DataType, ValueInfoProto,
};
use protobuf::{Message, ProtobufEnum};
use std::{
    cell::RefCell,
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};
use thiserror::Error;

/// ONNX 节点描述
#[derive(Clone, Debug)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<(String, OnnxAttribute)>,
}

/// ONNX 属性
#[derive(Clone, Debug)]
pub enum OnnxAttribute {
    Int(i64),
    Float(f64),
    String(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Tensor(OnnxTensor), // 新增：支持TENSOR属性
}

/// ONNX Tensor initializer 描述
#[derive(Clone, Debug)]
pub struct OnnxTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// 解析后的 ONNX 模型
#[derive(Clone, Debug)]
pub struct OnnxModel {
    pub nodes: Vec<OnnxNode>,
    pub initializers: Vec<OnnxTensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// ProxyZK 推理层
#[derive(Clone, Debug)]
pub struct ProxyLayer {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub layer_type: LayerType,
    pub source_layers: Vec<String>,
}

/// ONNX 解析错误
#[derive(Debug, Error)]
pub enum OnnxParseError {
    #[error("读取 ONNX 文件失败: {path:?}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("解析 ONNX protobuf 失败")]
    Decode(#[from] protobuf::ProtobufError),
    #[error("ONNX 模型缺少 graph")]
    MissingGraph,
    #[error("Initializer `{0}` 数据类型暂不支持")]
    UnsupportedTensorType(String),
    #[error("模型中缺少必要的 initializer: {0}")]
    MissingInitializer(String),
    #[error("不支持的属性类型: {0:?}")]
    UnsupportedAttribute(AttributeType),
    #[error("转换节点失败: {0}")]
    Convert(String),
}

/// ONNX → ProxyZK 层导入器
pub struct OnnxImporter {
    model: OnnxModel,
    constant_values: RefCell<HashMap<String, Vec<Fp>>>,
    constant_tensors: HashMap<String, OnnxTensor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueSource {
    Input,
    Layer(usize),
}

impl OnnxImporter {
    pub fn new(model: OnnxModel) -> Self {
        let (constant_values, constant_tensors) = Self::collect_constant_data(&model);
        Self {
            model,
            constant_values: RefCell::new(constant_values),
            constant_tensors,
        }
    }

    fn collect_constant_data(
        model: &OnnxModel,
    ) -> (HashMap<String, Vec<Fp>>, HashMap<String, OnnxTensor>) {
        let mut fp_map = HashMap::new();
        let mut tensor_map = HashMap::new();
        for node in &model.nodes {
            if node.op_type != "Constant" {
                continue;
            }
            for output in &node.outputs {
                if output.is_empty() {
                    continue;
                }
                match Self::parse_constant_tensor(node, output) {
                    Some(tensor) => {
                        fp_map.insert(
                            output.clone(),
                            tensor.data.iter().map(|&v| Self::float_to_fp(v)).collect(),
                        );
                        tensor_map.insert(output.clone(), tensor);
                    }
                    None => {
                        eprintln!(
                            "⚠️  Constant 节点 `{}` 缺少可解析的 value 属性，已忽略",
                            node.name
                        );
                    }
                }
            }
        }
        (fp_map, tensor_map)
    }

    fn parse_constant_tensor(node: &OnnxNode, output: &str) -> Option<OnnxTensor> {
        for (attr_name, attr_value) in &node.attributes {
            match (attr_name.as_str(), attr_value) {
                ("value", OnnxAttribute::Tensor(tensor)) => {
                    let mut tensor = tensor.clone();
                    tensor.name = output.to_string();
                    return Some(tensor);
                }
                ("value_float", OnnxAttribute::Float(v)) => {
                    return Some(OnnxTensor {
                        name: output.to_string(),
                        shape: vec![1],
                        data: vec![*v],
                    });
                }
                ("value_floats", OnnxAttribute::Floats(values)) => {
                    return Some(OnnxTensor {
                        name: output.to_string(),
                        shape: vec![values.len()],
                        data: values.clone(),
                    });
                }
                ("value_int", OnnxAttribute::Int(v)) => {
                    return Some(OnnxTensor {
                        name: output.to_string(),
                        shape: vec![1],
                        data: vec![*v as f64],
                    });
                }
                ("value_ints", OnnxAttribute::Ints(values)) => {
                    return Some(OnnxTensor {
                        name: output.to_string(),
                        shape: vec![values.len()],
                        data: values.iter().map(|&x| x as f64).collect(),
                    });
                }
                _ => continue,
            }
        }
        None
    }

    /// 将 ONNX 模型转换为 ProxyLayer 序列（包含层名/输入/输出）
    pub fn to_proxy_layers(&self) -> Result<Vec<ProxyLayer>, OnnxParseError> {
        let mut proxy_layers: Vec<ProxyLayer> = Vec::with_capacity(self.model.nodes.len());
        let mut layer_types: Vec<LayerType> = Vec::with_capacity(self.model.nodes.len());
        let mut value_sources: HashMap<String, ValueSource> = HashMap::new();

        for input in &self.model.inputs {
            value_sources.insert(input.clone(), ValueSource::Input);
        }

        for node in &self.model.nodes {
            if let Some(layer) = self.convert_node(node, &layer_types, &value_sources)? {
                let layer_index = proxy_layers.len();
                let mut source_layers = Vec::new();
                for input in &node.inputs {
                    if let Some(ValueSource::Layer(idx)) = value_sources.get(input) {
                        if let Some(layer) = proxy_layers.get(*idx) {
                            if !matches!(layer.layer_type, LayerType::Constant) {
                                source_layers.push(layer.name.clone());
                            }
                        }
                    }
                }
                proxy_layers.push(ProxyLayer {
                    name: node.name.clone(),
                    inputs: node.inputs.clone(),
                    outputs: node.outputs.clone(),
                    layer_type: layer.clone(),
                    source_layers,
                });
                layer_types.push(layer);
                for output in &node.outputs {
                    value_sources.insert(output.clone(), ValueSource::Layer(layer_index));
                }
            } else {
                self.propagate_skipped_node_outputs(node, &mut value_sources);
            }
        }

        Ok(proxy_layers)
    }

    fn propagate_skipped_node_outputs(
        &self,
        node: &OnnxNode,
        value_sources: &mut HashMap<String, ValueSource>,
    ) {
        let Some(first_input) = node.inputs.first().filter(|s| !s.is_empty()) else {
            return;
        };

        for output in &node.outputs {
            if output.is_empty() {
                continue;
            }

            // If the skipped node is a pure pass-through over a constant (initializer or Constant op),
            // we must materialize the output constant; otherwise downstream nodes will reference
            // missing tensors and ONNX import will fail.
            if let Some(values) = self.constant_values.borrow().get(first_input).cloned() {
                self.constant_values
                    .borrow_mut()
                    .insert(output.clone(), values);
                continue;
            }
            if let Some(initializer) = self.get_initializer_opt(first_input) {
                self.constant_values
                    .borrow_mut()
                    .insert(output.clone(), Self::tensor_to_fp_vec(initializer));
                continue;
            }

            if let Some(source) = value_sources.get(first_input).copied() {
                value_sources.insert(output.clone(), source);
            }
        }
    }

    /// 将 ONNX 节点映射为 ProxyZK 中使用的 LayerType 序列。
    pub fn to_proxyzk_layers(&self) -> Result<Vec<LayerType>, OnnxParseError> {
        let proxy_layers = self.to_proxy_layers()?;
        Ok(proxy_layers
            .into_iter()
            .map(|layer| layer.layer_type)
            .collect())
    }

    fn convert_node(
        &self,
        node: &OnnxNode,
        layers: &[LayerType],
        value_sources: &HashMap<String, ValueSource>,
    ) -> Result<Option<LayerType>, OnnxParseError> {
        match node.op_type.as_str() {
            "Gemm" | "MatMul" => self.convert_linear(node).map(Some),
            "Relu" => Ok(Some(LayerType::ReLU)),
            "Softmax" => Ok(Some(LayerType::Softmax)),
            "Sigmoid" => Ok(Some(LayerType::Sigmoid)),
            "Tanh" => Ok(Some(LayerType::Tanh)),
            "Conv" => self.convert_conv(node).map(Some),
            "BatchNormalization" => self.convert_batchnorm(node).map(Some),
            "InstanceNormalization" => self.convert_instancenorm(node).map(Some),
            "LayerNormalization" => self.convert_layernorm(node).map(Some),
            "Flatten" => Ok(Some(LayerType::Flatten)),
            "Reshape" => self.convert_reshape(node).map(Some),
            "Dropout" => self.convert_dropout(node).map(Some),
            "MaxPool" => self.convert_maxpool(node).map(Some),
            "AveragePool" => self.convert_avgpool(node).map(Some),
            "GlobalAveragePool" => self.convert_global_avgpool(node).map(Some),
            "Add" => self.convert_elementwise_binary(
                node,
                ElementwiseBinaryKind::Add,
                layers,
                value_sources,
            ),
            "Sub" => self.convert_elementwise_binary(
                node,
                ElementwiseBinaryKind::Sub,
                layers,
                value_sources,
            ),
            "Mul" => self.convert_elementwise_binary(
                node,
                ElementwiseBinaryKind::Mul,
                layers,
                value_sources,
            ),
            "Div" => self.convert_elementwise_binary(
                node,
                ElementwiseBinaryKind::Div,
                layers,
                value_sources,
            ),
            "Pad" => self.convert_pad(node).map(Some),
            "Clip" => {
                // ✅ Clip作为独立层类型，保留min/max信息
                let min_val = self.get_float_attr(node, "min").unwrap_or(0.0);
                let max_val = self.get_float_attr(node, "max").unwrap_or(6.0);
                Ok(Some(LayerType::Clip {
                    min: min_val,
                    max: max_val,
                }))
            }
            "ReduceMean" => {
                // ReduceMean用于全局平均池化
                self.convert_reduce_mean(node).map(Some)
            }
            "Concat" => Ok(Some(LayerType::Concat)),
            "Split" | "Chunk" => Ok(Some(LayerType::Split)),
            "Transpose" => self.convert_transpose(node).map(Some),
            "Squeeze" => self.convert_squeeze(node).map(Some),
            "Unsqueeze" => self.convert_unsqueeze(node).map(Some),
            "Constant" => Ok(Some(LayerType::Constant)),
            "Shape" => Ok(Some(LayerType::Constant)),
            other => {
                println!("[ONNX] 未支持的算子，跳过: {}", other);
                Ok(None)
            }
        }
    }

    fn convert_pad(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let mode = node
            .attributes
            .iter()
            .find(|(name, _)| name == "mode")
            .and_then(|(_, attr)| match attr {
                OnnxAttribute::String(s) => Some(s.to_ascii_lowercase()),
                _ => None,
            })
            .unwrap_or_else(|| "constant".to_string());
        if mode != "constant" {
            return Err(OnnxParseError::Convert(format!(
                "Pad 节点 {} 模式 `{}` 暂不支持",
                node.name, mode
            )));
        }

        let mut pads: Vec<i64> = self.get_int_attr(node, "pads").unwrap_or_default();
        if pads.is_empty() && node.inputs.len() > 1 {
            if let Some(init) = self.get_initializer_opt(&node.inputs[1]) {
                pads = init.data.iter().map(|&v| v.round() as i64).collect();
            }
        }
        if pads.is_empty() {
            return Err(OnnxParseError::Convert(format!(
                "Pad 节点 {} 缺少 pads 属性",
                node.name
            )));
        }
        if pads.len() % 2 != 0 {
            return Err(OnnxParseError::Convert(format!(
                "Pad 节点 {} pads 长度非偶数: {}",
                node.name,
                pads.len()
            )));
        }
        if pads.iter().any(|&v| v < 0) {
            return Err(OnnxParseError::Convert(format!(
                "Pad 节点 {} 含有负 padding，暂不支持",
                node.name
            )));
        }
        let pads_usize: Vec<usize> = pads.iter().map(|&v| v as usize).collect();

        let pad_value = if let Some(value) = self.get_float_attr(node, "value") {
            Self::float_to_fp(value)
        } else if node.inputs.len() > 2 {
            if let Some(const_tensor) = self.get_initializer_opt(&node.inputs[2]) {
                let val = const_tensor.data.first().copied().unwrap_or(0.0);
                Self::float_to_fp(val)
            } else {
                Fp::zero()
            }
        } else {
            Fp::zero()
        };

        Ok(LayerType::Pad {
            pads: pads_usize,
            pad_value,
        })
    }

    fn convert_linear(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        if node.inputs.len() < 2 {
            return Err(OnnxParseError::Convert(format!(
                "线性层 {} 缺少权重输入",
                node.name
            )));
        }

        let weight = self.find_initializer(&node.inputs[1])?;
        let bias_fp = if node.inputs.len() > 2 {
            let bias = self.find_initializer(&node.inputs[2])?;
            bias.data.iter().map(|&v| Self::float_to_fp(v)).collect()
        } else {
            vec![Fp::zero(); weight.shape.first().copied().unwrap_or(1)]
        };

        let input_size = if weight.shape.len() >= 2 {
            weight.shape[1]
        } else {
            weight.shape[0]
        };
        let output_size = weight.shape.first().copied().unwrap_or(1);

        let weight_fp: Vec<Fp> = weight.data.iter().map(|&v| Self::float_to_fp(v)).collect();

        Ok(LayerType::Linear {
            weight: weight_fp,
            bias: bias_fp,
            input_size,
            output_size,
        })
    }

    fn convert_conv(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        if node.inputs.len() < 2 {
            return Err(OnnxParseError::Convert(format!(
                "卷积层 {} 缺少权重",
                node.name
            )));
        }
        let weight = self.find_initializer(&node.inputs[1])?;
        let bias_tensor = if node.inputs.len() > 2 {
            Some(self.find_initializer(&node.inputs[2])?)
        } else {
            None
        };

        let kernel = self
            .get_int_attr(node, "kernel_shape")
            .unwrap_or_else(|| vec![1, 1]);
        let strides = self
            .get_int_attr(node, "strides")
            .unwrap_or_else(|| vec![1, 1]);
        let pads = self
            .get_int_attr(node, "pads")
            .unwrap_or_else(|| vec![0, 0, 0, 0]);
        let pad_top = pads.get(0).copied().unwrap_or(0);
        let pad_left = pads.get(1).copied().unwrap_or(0);
        let pad_bottom = pads.get(2).copied().unwrap_or(0);
        let pad_right = pads.get(3).copied().unwrap_or(0);

        let groups = self
            .get_int_attr(node, "group")
            .and_then(|v| v.first().copied())
            .unwrap_or(1);
        let in_channels = weight.shape.get(1).copied().unwrap_or(1);
        let out_channels = weight.shape.get(0).copied().unwrap_or(1);
        let weight_fp: Vec<Fp> = weight.data.iter().map(|&v| Self::float_to_fp(v)).collect();
        let bias_fp: Vec<Fp> = if let Some(tensor) = bias_tensor {
            if tensor.data.is_empty() {
                vec![Fp::zero(); out_channels]
            } else {
                tensor.data.iter().map(|&v| Self::float_to_fp(v)).collect()
            }
        } else {
            vec![Fp::zero(); out_channels]
        };

        Ok(LayerType::Conv2d {
            weight: weight_fp,
            bias: bias_fp,
            in_channels,
            out_channels,
            groups: groups as usize,
            kernel_size: (
                kernel[0] as usize,
                kernel.get(1).copied().unwrap_or(kernel[0]) as usize,
            ),
            stride: (
                strides[0] as usize,
                strides.get(1).copied().unwrap_or(strides[0]) as usize,
            ),
            padding: (
                pad_top as usize,
                pad_bottom as usize,
                pad_left as usize,
                pad_right as usize,
            ),
        })
    }

    fn convert_batchnorm(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        if node.inputs.len() < 5 {
            return Err(OnnxParseError::Convert(format!(
                "BatchNorm {} 输入不足",
                node.name
            )));
        }
        let gamma = self.find_initializer(&node.inputs[1])?;
        let beta = self.find_initializer(&node.inputs[2])?;
        let mean = self.find_initializer(&node.inputs[3])?;
        let var = self.find_initializer(&node.inputs[4])?;
        let eps = self.get_float_attr(node, "epsilon").unwrap_or(1e-5);

        Ok(LayerType::BatchNorm {
            gamma: gamma.data.iter().map(|&v| Self::float_to_fp(v)).collect(),
            beta: beta.data.iter().map(|&v| Self::float_to_fp(v)).collect(),
            running_mean: mean.data.iter().map(|&v| Self::float_to_fp(v)).collect(),
            running_var: var.data.iter().map(|&v| Self::float_to_fp(v)).collect(),
            epsilon: eps,
        })
    }

    fn convert_dropout(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let ratio = self.get_float_attr(node, "ratio").unwrap_or(0.5);
        Ok(LayerType::Dropout { p: ratio })
    }

    fn convert_maxpool(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let kernel = self
            .get_int_attr(node, "kernel_shape")
            .unwrap_or_else(|| vec![2, 2]);
        let stride = self
            .get_int_attr(node, "strides")
            .unwrap_or_else(|| kernel.clone());
        Ok(LayerType::MaxPool {
            kernel_size: (
                kernel[0] as usize,
                kernel.get(1).copied().unwrap_or(kernel[0]) as usize,
            ),
            stride: (
                stride[0] as usize,
                stride.get(1).copied().unwrap_or(stride[0]) as usize,
            ),
        })
    }

    fn convert_avgpool(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let kernel = self
            .get_int_attr(node, "kernel_shape")
            .unwrap_or_else(|| vec![2, 2]);
        let stride = self
            .get_int_attr(node, "strides")
            .unwrap_or_else(|| kernel.clone());
        let pads = self
            .get_int_attr(node, "pads")
            .unwrap_or_else(|| vec![0, 0, 0, 0]);
        let pad_top = pads.get(0).copied().unwrap_or(0) as usize;
        let pad_left = pads.get(1).copied().unwrap_or(0) as usize;
        let pad_bottom = pads.get(2).copied().unwrap_or(0) as usize;
        let pad_right = pads.get(3).copied().unwrap_or(0) as usize;
        Ok(LayerType::AvgPool {
            kernel_size: (
                kernel[0] as usize,
                kernel.get(1).copied().unwrap_or(kernel[0]) as usize,
            ),
            stride: (
                stride[0] as usize,
                stride.get(1).copied().unwrap_or(stride[0]) as usize,
            ),
            padding: (pad_top, pad_bottom, pad_left, pad_right),
        })
    }

    fn convert_reduce_mean(&self, _node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        // ReduceMean一般用于全局平均池化，转换为AvgPool
        Ok(LayerType::AvgPool {
            kernel_size: (7, 7), // 全局池化，实际会根据输入自适应
            stride: (1, 1),
            padding: (0, 0, 0, 0),
        })
    }

    fn convert_global_avgpool(&self, _node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        // GlobalAveragePool: 全局平均池化
        Ok(LayerType::AvgPool {
            kernel_size: (7, 7), // 占位值，实际执行时会全局池化
            stride: (1, 1),
            padding: (0, 0, 0, 0),
        })
    }

    fn convert_reshape(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        if node.inputs.len() >= 2 {
            if let Some(shape) = self.get_initializer_opt(&node.inputs[1]) {
                let target: Vec<usize> = shape.data.iter().map(|&v| v as usize).collect();
                return Ok(LayerType::Reshape { shape: target });
            }
        }
        Ok(LayerType::Reshape { shape: Vec::new() })
    }

    fn convert_instancenorm(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let eps = self.get_float_attr(node, "epsilon").unwrap_or(1e-5);
        if node.inputs.len() < 3 {
            return Err(OnnxParseError::Convert(format!(
                "InstanceNorm 节点 {} 缺少 Scale/Bias",
                node.name
            )));
        }

        // 某些导出图会把参数通过 Identity/Constant 节点转发，导致不在 initializer 列表中。
        // 这里优先从 initializer 读取，否则回退到已收集的 constant_values。
        let gamma = self
            .resolve_fp_values(&node.inputs[1])
            .ok_or_else(|| OnnxParseError::MissingInitializer(node.inputs[1].clone()))?;
        let beta = self
            .resolve_fp_values(&node.inputs[2])
            .ok_or_else(|| OnnxParseError::MissingInitializer(node.inputs[2].clone()))?;

        Ok(LayerType::InstanceNorm { gamma, beta, eps })
    }

    fn convert_transpose(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let perm_attr = self.get_int_attr(node, "perm").unwrap_or_default();
        let perm: Vec<usize> = if perm_attr.is_empty() {
            Vec::new()
        } else {
            perm_attr.iter().map(|&v| v as usize).collect()
        };
        Ok(LayerType::Transpose { perm })
    }

    fn convert_squeeze(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let axes = self.get_int_attr(node, "axes").unwrap_or_default();
        Ok(LayerType::Squeeze { axes })
    }

    fn convert_unsqueeze(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        let axes = self.get_int_attr(node, "axes").unwrap_or_default();
        Ok(LayerType::Unsqueeze { axes })
    }

    fn convert_layernorm(&self, node: &OnnxNode) -> Result<LayerType, OnnxParseError> {
        if node.inputs.len() < 3 {
            return Err(OnnxParseError::Convert(format!(
                "LayerNorm 节点 {} 缺少 Scale/Bias",
                node.name
            )));
        }
        let gamma_tensor = self.find_initializer(&node.inputs[1])?;
        let beta_tensor = self.find_initializer(&node.inputs[2])?;
        if gamma_tensor.data.len() != beta_tensor.data.len() {
            return Err(OnnxParseError::Convert(format!(
                "LayerNorm 节点 {} Scale/Bias 长度不一致",
                node.name
            )));
        }
        let gamma: Result<Vec<_>, _> = gamma_tensor.data.iter().map(|&x| f64_to_fp(x)).collect();
        let beta: Result<Vec<_>, _> = beta_tensor.data.iter().map(|&x| f64_to_fp(x)).collect();
        let epsilon = self.get_float_attr(node, "epsilon").unwrap_or(1e-5);
        Ok(LayerType::LayerNorm {
            gamma: gamma.map_err(|e| OnnxParseError::Convert(e.to_string()))?,
            beta: beta.map_err(|e| OnnxParseError::Convert(e.to_string()))?,
            epsilon,
        })
    }

    fn convert_elementwise_binary(
        &self,
        node: &OnnxNode,
        kind: ElementwiseBinaryKind,
        layers: &[LayerType],
        value_sources: &HashMap<String, ValueSource>,
    ) -> Result<Option<LayerType>, OnnxParseError> {
        if node.inputs.len() != 2 {
            println!(
                "[ONNX] {} 目前仅支持 2 个输入，节点 `{}` 被跳过",
                node.op_type, node.name
            );
            return Ok(None);
        }

        let lhs_operand = self.resolve_operand(&node.inputs[0], layers, value_sources)?;
        let rhs_operand = self.resolve_operand(&node.inputs[1], layers, value_sources)?;

        if let (ElementOperand::Constant(lhs), ElementOperand::Constant(rhs)) =
            (&lhs_operand, &rhs_operand)
        {
            // Some models contain constant-only elementwise nodes (e.g. scalar factors).
            // If we "skip" them without materializing their output, downstream nodes will
            // reference missing tensors and parsing fails. So we eagerly fold them here.
            let len_l = lhs.len();
            let len_r = rhs.len();
            let out_len = if len_l == len_r {
                len_l
            } else if len_l == 1 {
                len_r
            } else if len_r == 1 {
                len_l
            } else {
                // Cannot broadcast safely; keep the layer so outputs are registered in value_sources.
                let layer = match kind {
                    ElementwiseBinaryKind::Add => LayerType::Add {
                        lhs: lhs_operand,
                        rhs: rhs_operand,
                    },
                    ElementwiseBinaryKind::Sub => LayerType::Sub {
                        lhs: lhs_operand,
                        rhs: rhs_operand,
                    },
                    ElementwiseBinaryKind::Mul => LayerType::Mul {
                        lhs: lhs_operand,
                        rhs: rhs_operand,
                    },
                    ElementwiseBinaryKind::Div => LayerType::Div {
                        lhs: lhs_operand,
                        rhs: rhs_operand,
                    },
                };
                return Ok(Some(layer));
            };
            if out_len == 0 {
                println!(
                    "[ONNX] {} 节点 `{}` 常量输出为空，跳过",
                    node.op_type, node.name
                );
                return Ok(None);
            }
            let mut folded = Vec::with_capacity(out_len);
            for idx in 0..out_len {
                let a = if len_l == 1 { lhs[0] } else { lhs[idx] };
                let b = if len_r == 1 { rhs[0] } else { rhs[idx] };
                let v = match kind {
                    ElementwiseBinaryKind::Add => a + b,
                    ElementwiseBinaryKind::Sub => a - b,
                    ElementwiseBinaryKind::Mul => a * b,
                    ElementwiseBinaryKind::Div => {
                        let inv = Option::<Fp>::from(b.invert()).ok_or_else(|| {
                            OnnxParseError::Convert(format!(
                                "常量除法 `{}` 发生除零 (idx={})",
                                node.name, idx
                            ))
                        })?;
                        a * inv
                    }
                };
                folded.push(v);
            }
            for output in &node.outputs {
                self.constant_values
                    .borrow_mut()
                    .insert(output.clone(), folded.clone());
            }
            return Ok(None);
        }

        let layer = match kind {
            ElementwiseBinaryKind::Add => LayerType::Add {
                lhs: lhs_operand,
                rhs: rhs_operand,
            },
            ElementwiseBinaryKind::Sub => LayerType::Sub {
                lhs: lhs_operand,
                rhs: rhs_operand,
            },
            ElementwiseBinaryKind::Mul => LayerType::Mul {
                lhs: lhs_operand,
                rhs: rhs_operand,
            },
            ElementwiseBinaryKind::Div => LayerType::Div {
                lhs: lhs_operand,
                rhs: rhs_operand,
            },
        };

        Ok(Some(layer))
    }

    fn resolve_operand(
        &self,
        name: &str,
        layers: &[LayerType],
        value_sources: &HashMap<String, ValueSource>,
    ) -> Result<ElementOperand, OnnxParseError> {
        if let Some(values) = self.constant_values.borrow().get(name) {
            return Ok(ElementOperand::Constant(values.clone()));
        }
        if let Some(initializer) = self.get_initializer_opt(name) {
            return Ok(ElementOperand::Constant(Self::tensor_to_fp_vec(
                initializer,
            )));
        }

        let source = value_sources.get(name).ok_or_else(|| {
            OnnxParseError::Convert(format!("节点引用的张量 `{}` 未找到对应的来源", name))
        })?;

        match source {
            ValueSource::Input => {
                if layers.is_empty() {
                    Ok(ElementOperand::Current)
                } else {
                    Ok(ElementOperand::Input)
                }
            }
            ValueSource::Layer(idx) => {
                if layers.is_empty() {
                    return Ok(ElementOperand::LayerOutput(*idx));
                }
                let current_idx = layers.len().saturating_sub(1);
                if *idx == current_idx {
                    Ok(ElementOperand::Current)
                } else {
                    Ok(ElementOperand::LayerOutput(*idx))
                }
            }
        }
    }

    fn find_initializer(&self, name: &str) -> Result<&OnnxTensor, OnnxParseError> {
        self.get_initializer_opt(name)
            .ok_or_else(|| OnnxParseError::MissingInitializer(name.to_string()))
    }

    fn get_int_attr(&self, node: &OnnxNode, name: &str) -> Option<Vec<i64>> {
        node.attributes
            .iter()
            .find(|(attr_name, _)| attr_name == name)
            .and_then(|(_, value)| match value {
                OnnxAttribute::Ints(v) => Some(v.clone()),
                OnnxAttribute::Int(v) => Some(vec![*v]),
                _ => None,
            })
    }

    fn get_float_attr(&self, node: &OnnxNode, name: &str) -> Option<f64> {
        node.attributes
            .iter()
            .find(|(attr_name, _)| attr_name == name)
            .and_then(|(_, value)| match value {
                OnnxAttribute::Float(v) => Some(*v),
                OnnxAttribute::Floats(v) => v.first().copied(),
                _ => None,
            })
    }

    fn get_initializer_opt(&self, name: &str) -> Option<&OnnxTensor> {
        self.model
            .initializers
            .iter()
            .find(|t| t.name == name)
            .or_else(|| self.constant_tensors.get(name))
    }

    fn resolve_fp_values(&self, name: &str) -> Option<Vec<Fp>> {
        if let Some(tensor) = self.get_initializer_opt(name) {
            return Some(Self::tensor_to_fp_vec(tensor));
        }
        self.constant_values.borrow().get(name).cloned()
    }

    fn tensor_to_fp_vec(tensor: &OnnxTensor) -> Vec<Fp> {
        tensor.data.iter().map(|&v| Self::float_to_fp(v)).collect()
    }

    fn float_to_fp(value: f64) -> Fp {
        let weight_scale = weight_scale_from_env();
        // Keep consistent with `onnx_witness_generator.py::_round_away_from_zero`:
        // round half away from zero (NOT bankers rounding).
        let scaled_f = value * weight_scale as f64;
        let scaled = if scaled_f.is_nan() {
            0i128
        } else if scaled_f >= 0.0 {
            (scaled_f + 0.5).floor() as i128
        } else {
            (scaled_f - 0.5).ceil() as i128
        };
        let mut fp = if scaled >= 0 {
            Fp::from(scaled as u64)
        } else {
            -Fp::from((-scaled) as u64)
        };
        let inv = Fp::from(weight_scale).invert().expect("scale invertible");
        fp *= inv;
        fp
    }
}

#[derive(Clone, Copy, Debug)]
enum ElementwiseBinaryKind {
    Add,
    Sub,
    Mul,
    Div,
}

/// 解析 ONNX 文件 → 内部模型描述
pub fn load_onnx_model<P: AsRef<Path>>(path: P) -> Result<OnnxModel, OnnxParseError> {
    let path_ref = path.as_ref();
    let bytes = fs::read(path_ref).map_err(|source| OnnxParseError::Io {
        path: path_ref.to_path_buf(),
        source,
    })?;
    let mut model = ModelProto::new();
    model.merge_from_bytes(&bytes)?;
    if !model.has_graph() {
        return Err(OnnxParseError::MissingGraph);
    }
    let mut graph = model.take_graph();

    let nodes_proto = graph.take_node().into_vec();
    let mut nodes = Vec::with_capacity(nodes_proto.len());
    for node in nodes_proto {
        let attrs = node
            .get_attribute()
            .iter()
            .map(|attr| convert_attribute(attr))
            .collect::<Result<Vec<_>, _>>()?;

        nodes.push(OnnxNode {
            op_type: node.get_op_type().to_string(),
            name: node.get_name().to_string(),
            inputs: node.get_input().to_vec(),
            outputs: node.get_output().to_vec(),
            attributes: attrs,
        });
    }

    let inits_proto = graph.take_initializer().into_vec();
    let mut initializers = Vec::with_capacity(inits_proto.len());
    for tensor in inits_proto {
        initializers.push(convert_tensor(&tensor)?);
    }

    let inputs = graph
        .take_input()
        .into_vec()
        .into_iter()
        .map(|mut v: ValueInfoProto| v.take_name())
        .collect::<Vec<_>>();
    let outputs = graph
        .take_output()
        .into_vec()
        .into_iter()
        .map(|mut v: ValueInfoProto| v.take_name())
        .collect::<Vec<_>>();

    Ok(OnnxModel {
        nodes,
        initializers,
        inputs,
        outputs,
    })
}

/// ONNX → ProxyZK 层序列（顶层 API）
pub fn load_onnx_to_proxyzk<P: AsRef<Path>>(path: P) -> Result<Vec<LayerType>, OnnxParseError> {
    let model = load_onnx_model(path)?;
    let importer = OnnxImporter::new(model);
    importer.to_proxyzk_layers()
}

/// 读取 ONNX 文件并返回 ProxyLayer 序列
pub fn load_onnx_proxy_layers<P: AsRef<Path>>(path: P) -> Result<Vec<ProxyLayer>, OnnxParseError> {
    let model = load_onnx_model(path)?;
    let importer = OnnxImporter::new(model);
    importer.to_proxy_layers()
}

fn convert_attribute(attr: &AttributeProto) -> Result<(String, OnnxAttribute), OnnxParseError> {
    let name = attr.get_name().to_string();
    let value = match attr.get_field_type() {
        AttributeType::INT => OnnxAttribute::Int(attr.get_i()),
        AttributeType::FLOAT => OnnxAttribute::Float(attr.get_f() as f64),
        AttributeType::STRING => {
            let s = String::from_utf8_lossy(attr.get_s()).into_owned();
            OnnxAttribute::String(s)
        }
        AttributeType::INTS => OnnxAttribute::Ints(attr.get_ints().to_vec()),
        AttributeType::FLOATS => {
            OnnxAttribute::Floats(attr.get_floats().iter().map(|&v| v as f64).collect())
        }
        // 处理TENSOR类型属性（如Reshape的shape）
        AttributeType::TENSOR => {
            if attr.has_t() {
                let tensor_proto = attr.get_t();
                match convert_tensor(tensor_proto) {
                    Ok(tensor) => OnnxAttribute::Tensor(tensor),
                    Err(_) => {
                        // 转换失败，使用空tensor
                        OnnxAttribute::Tensor(OnnxTensor {
                            name: name.clone(),
                            shape: vec![],
                            data: vec![],
                        })
                    }
                }
            } else {
                // 无tensor数据，返回空tensor
                OnnxAttribute::Tensor(OnnxTensor {
                    name: name.clone(),
                    shape: vec![],
                    data: vec![],
                })
            }
        }
        // 其他不支持的类型：返回默认值而不报错
        AttributeType::UNDEFINED
        | AttributeType::GRAPH
        | AttributeType::STRINGS
        | AttributeType::TENSORS
        | AttributeType::GRAPHS => OnnxAttribute::Int(0),
    };
    Ok((name, value))
}

fn convert_tensor(tensor: &TensorProto) -> Result<OnnxTensor, OnnxParseError> {
    let name = tensor.get_name().to_string();
    let shape: Vec<usize> = tensor.get_dims().iter().map(|&d| d as usize).collect();
    let data = if !tensor.get_float_data().is_empty() {
        tensor.get_float_data().iter().map(|&v| v as f64).collect()
    } else if !tensor.get_double_data().is_empty() {
        tensor.get_double_data().to_vec()
    } else if !tensor.get_int64_data().is_empty() {
        tensor.get_int64_data().iter().map(|&v| v as f64).collect()
    } else if !tensor.get_int32_data().is_empty() {
        tensor.get_int32_data().iter().map(|&v| v as f64).collect()
    } else if !tensor.get_raw_data().is_empty() {
        let dtype = tensor.get_data_type() as i32;
        match DataType::from_i32(dtype).unwrap_or(DataType::UNDEFINED) {
            DataType::FLOAT => read_f32_raw(tensor.get_raw_data()),
            DataType::DOUBLE => read_f64_raw(tensor.get_raw_data()),
            DataType::INT8 => read_i8_raw(tensor.get_raw_data()),
            DataType::INT16 => read_i16_raw(tensor.get_raw_data()),
            DataType::INT32 => read_i32_raw(tensor.get_raw_data()),
            DataType::INT64 => read_i64_raw(tensor.get_raw_data()),
            DataType::UINT8 => read_u8_raw(tensor.get_raw_data()),
            DataType::UINT16 => read_u16_raw(tensor.get_raw_data()),
            DataType::UINT32 => read_u32_raw(tensor.get_raw_data()),
            DataType::UINT64 => read_u64_raw(tensor.get_raw_data()),
            DataType::FLOAT16 => read_f16_raw(tensor.get_raw_data()),
            DataType::BOOL => read_bool_raw(tensor.get_raw_data()),
            other => {
                // 不支持的类型返回空数组而不报错
                eprintln!(
                    "警告: 不支持的tensor类型 {} ({}), 使用空数组",
                    name, other as i32
                );
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    Ok(OnnxTensor { name, shape, data })
}

fn read_f32_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(4)
        .map(|chunk| {
            let arr: [u8; 4] = chunk.try_into().expect("f32 chunk");
            f32::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_f64_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            let arr: [u8; 8] = chunk.try_into().expect("f64 chunk");
            f64::from_le_bytes(arr)
        })
        .collect()
}

fn read_i8_raw(bytes: &[u8]) -> Vec<f64> {
    bytes.iter().map(|&b| b as i8 as f64).collect()
}

fn read_i16_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(2)
        .map(|chunk| {
            let arr: [u8; 2] = chunk.try_into().expect("i16 chunk");
            i16::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_i32_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(4)
        .map(|chunk| {
            let arr: [u8; 4] = chunk.try_into().expect("i32 chunk");
            i32::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_i64_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            let arr: [u8; 8] = chunk.try_into().expect("i64 chunk");
            i64::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_u8_raw(bytes: &[u8]) -> Vec<f64> {
    bytes.iter().map(|&b| b as f64).collect()
}

fn read_u16_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(2)
        .map(|chunk| {
            let arr: [u8; 2] = chunk.try_into().expect("u16 chunk");
            u16::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_u32_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(4)
        .map(|chunk| {
            let arr: [u8; 4] = chunk.try_into().expect("u32 chunk");
            u32::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_u64_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            let arr: [u8; 8] = chunk.try_into().expect("u64 chunk");
            u64::from_le_bytes(arr) as f64
        })
        .collect()
}

fn read_f16_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(2)
        .map(|chunk| {
            let arr: [u8; 2] = chunk.try_into().expect("f16 chunk");
            let bits = u16::from_le_bytes(arr);
            // 简化的f16转换（实际应该用half库）
            half::f16::from_bits(bits).to_f64()
        })
        .collect()
}

fn read_bool_raw(bytes: &[u8]) -> Vec<f64> {
    bytes
        .iter()
        .map(|&b| if b != 0 { 1.0 } else { 0.0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_attribute() {
        let mut attr = AttributeProto::new();
        attr.set_name("axis".to_string());
        attr.set_field_type(AttributeType::INT);
        attr.set_i(1);
        let converted = convert_attribute(&attr).unwrap();
        assert_eq!(converted.0, "axis");
        assert!(matches!(converted.1, OnnxAttribute::Int(1)));
    }

    #[test]
    fn test_importer_linear() {
        let tensor = OnnxTensor {
            name: "weight".into(),
            shape: vec![2, 4],
            data: vec![0.5; 8],
        };
        let model = OnnxModel {
            nodes: vec![OnnxNode {
                op_type: "Gemm".into(),
                name: "dense".into(),
                inputs: vec!["input".into(), "weight".into()],
                outputs: vec!["out".into()],
                attributes: vec![],
            }],
            initializers: vec![tensor],
            inputs: vec!["input".into()],
            outputs: vec!["out".into()],
        };
        let importer = OnnxImporter::new(model);
        let proxy_layers = importer.to_proxy_layers().unwrap();
        assert_eq!(proxy_layers[0].name, "dense");
        assert_eq!(
            proxy_layers[0].inputs,
            vec!["input".to_string(), "weight".to_string()]
        );
        assert_eq!(proxy_layers[0].outputs, vec!["out".to_string()]);
        let layers = importer.to_proxyzk_layers().unwrap();
        assert_eq!(layers.len(), 1);
        assert!(matches!(layers[0], LayerType::Linear { .. }));
    }

    #[test]
    fn test_importer_add() {
        let bias = OnnxTensor {
            name: "bias".into(),
            shape: vec![1],
            data: vec![1.0],
        };
        let model = OnnxModel {
            nodes: vec![OnnxNode {
                op_type: "Add".into(),
                name: "add".into(),
                inputs: vec!["input".into(), "bias".into()],
                outputs: vec!["out".into()],
                attributes: vec![],
            }],
            initializers: vec![bias],
            inputs: vec!["input".into()],
            outputs: vec!["out".into()],
        };

        let importer = OnnxImporter::new(model);
        let layers = importer.to_proxyzk_layers().unwrap();
        assert_eq!(layers.len(), 1);
        match &layers[0] {
            LayerType::Add { lhs, rhs } => {
                assert!(matches!(lhs, ElementOperand::Current));
                match rhs {
                    ElementOperand::Constant(values) => assert_eq!(values.len(), 1),
                    other => panic!("unexpected rhs operand: {:?}", other),
                }
            }
            other => panic!("unexpected layer: {:?}", other),
        }
    }

    #[test]
    fn test_importer_sub_constant_first_supported() {
        let const_tensor = OnnxTensor {
            name: "const".into(),
            shape: vec![1],
            data: vec![5.0],
        };
        let model = OnnxModel {
            nodes: vec![OnnxNode {
                op_type: "Sub".into(),
                name: "sub".into(),
                inputs: vec!["const".into(), "input".into()],
                outputs: vec!["out".into()],
                attributes: vec![],
            }],
            initializers: vec![const_tensor],
            inputs: vec!["input".into()],
            outputs: vec!["out".into()],
        };

        let importer = OnnxImporter::new(model);
        let layers = importer.to_proxyzk_layers().unwrap();
        assert_eq!(layers.len(), 1);
        match &layers[0] {
            LayerType::Sub { lhs, rhs } => {
                assert!(matches!(lhs, ElementOperand::Constant(_)));
                assert!(matches!(rhs, ElementOperand::Current));
            }
            other => panic!("unexpected layer: {:?}", other),
        }
    }

    #[test]
    fn test_importer_div_constant_first_supported() {
        let const_tensor = OnnxTensor {
            name: "const".into(),
            shape: vec![1],
            data: vec![2.0],
        };
        let model = OnnxModel {
            nodes: vec![OnnxNode {
                op_type: "Div".into(),
                name: "div".into(),
                inputs: vec!["const".into(), "input".into()],
                outputs: vec!["out".into()],
                attributes: vec![],
            }],
            initializers: vec![const_tensor],
            inputs: vec!["input".into()],
            outputs: vec!["out".into()],
        };

        let importer = OnnxImporter::new(model);
        let layers = importer.to_proxyzk_layers().unwrap();
        assert_eq!(layers.len(), 1);
        match &layers[0] {
            LayerType::Div { lhs, rhs } => {
                assert!(matches!(lhs, ElementOperand::Constant(_)));
                assert!(matches!(rhs, ElementOperand::Current));
            }
            other => panic!("unexpected layer: {:?}", other),
        }
    }

    #[test]
    fn test_importer_add_non_current_operands() {
        let bias1 = OnnxTensor {
            name: "bias1".into(),
            shape: vec![1],
            data: vec![1.0],
        };
        let bias2 = OnnxTensor {
            name: "bias2".into(),
            shape: vec![1],
            data: vec![2.0],
        };
        let model = OnnxModel {
            nodes: vec![
                OnnxNode {
                    op_type: "Add".into(),
                    name: "add1".into(),
                    inputs: vec!["input".into(), "bias1".into()],
                    outputs: vec!["mid1".into()],
                    attributes: vec![],
                },
                OnnxNode {
                    op_type: "Add".into(),
                    name: "add2".into(),
                    inputs: vec!["mid1".into(), "bias2".into()],
                    outputs: vec!["mid2".into()],
                    attributes: vec![],
                },
                OnnxNode {
                    op_type: "Add".into(),
                    name: "add3".into(),
                    inputs: vec!["mid1".into(), "input".into()],
                    outputs: vec!["out".into()],
                    attributes: vec![],
                },
            ],
            initializers: vec![bias1, bias2],
            inputs: vec!["input".into()],
            outputs: vec!["out".into()],
        };

        let importer = OnnxImporter::new(model);
        let layers = importer.to_proxyzk_layers().unwrap();
        assert_eq!(layers.len(), 3);
        match &layers[2] {
            LayerType::Add { lhs, rhs } => {
                match lhs {
                    ElementOperand::LayerOutput(idx) => assert_eq!(*idx, 0),
                    other => panic!("lhs unexpected: {:?}", other),
                }
                assert!(matches!(rhs, ElementOperand::Input));
            }
            other => panic!("unexpected layer: {:?}", other),
        }
    }
}
