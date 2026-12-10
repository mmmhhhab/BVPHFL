use anyhow::{Context, Result};
use onnx::onnx::{
    AttributeProto, AttributeProto_AttributeType as AttributeType, GraphProto, ModelProto,
    NodeProto, OperatorSetIdProto, TensorProto, TensorProto_DataType as DataType, ValueInfoProto,
};
use protobuf::Message;
use serde_json::json;
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

/// 生成的推理样例文件路径
#[derive(Debug, Clone)]
pub struct InferenceFixtureArtifacts {
    pub model: PathBuf,
    pub witness: PathBuf,
    pub lookup_meta: PathBuf,
    pub softmax_table: PathBuf,
}

/// 写入一个最小 MLP (Linear + Softmax) 的 ONNX + witness + meta
pub fn generate_simple_fixture(out_dir: &Path) -> Result<InferenceFixtureArtifacts> {
    fs::create_dir_all(out_dir).with_context(|| format!("创建示例目录 {:?} 失败", out_dir))?;

    let model_path = out_dir.join("model.onnx");
    let witness_path = out_dir.join("inference_witness.json");
    let lookup_meta_path = out_dir.join("softmax_meta.json");
    let softmax_table_path = out_dir.join("softmax_table.json");

    write_simple_onnx(&model_path)?;
    write_softmax_table(&softmax_table_path)?;
    write_lookup_meta(&lookup_meta_path)?;
    write_witness(&witness_path)?;

    Ok(InferenceFixtureArtifacts {
        model: model_path,
        witness: witness_path,
        lookup_meta: lookup_meta_path,
        softmax_table: softmax_table_path,
    })
}

fn write_simple_onnx(path: &Path) -> Result<()> {
    let mut model = ModelProto::new();
    model.set_ir_version(7);
    let mut opset = OperatorSetIdProto::new();
    opset.set_version(13);
    model.mut_opset_import().push(opset);

    let mut graph = GraphProto::new();
    graph.set_name("inference_fixture".into());

    let mut input = ValueInfoProto::new();
    input.set_name("input".into());
    graph.mut_input().push(input);

    let mut output = ValueInfoProto::new();
    output.set_name("prob".into());
    graph.mut_output().push(output);

    let mut weight = TensorProto::new();
    weight.set_name("fc1.weight".into());
    weight.set_data_type(DataType::FLOAT);
    weight.mut_dims().extend_from_slice(&[2, 2]);
    weight
        .mut_float_data()
        .extend_from_slice(&[1.0f32, 0.0, 0.0, 1.0]);

    let mut bias = TensorProto::new();
    bias.set_name("fc1.bias".into());
    bias.set_data_type(DataType::FLOAT);
    bias.mut_dims().push(2);
    bias.mut_float_data().extend_from_slice(&[0.0, 0.0]);

    graph.mut_initializer().push(weight);
    graph.mut_initializer().push(bias);

    let mut gemm = NodeProto::new();
    gemm.set_name("fc1".into());
    gemm.set_op_type("Gemm".into());
    for name in ["input", "fc1.weight", "fc1.bias"] {
        gemm.mut_input().push(name.to_string());
    }
    gemm.mut_output().push("fc1_out".into());
    graph.mut_node().push(gemm);

    let mut softmax = NodeProto::new();
    softmax.set_name("prob".into());
    softmax.set_op_type("Softmax".into());
    softmax.mut_input().push("fc1_out".into());
    softmax.mut_output().push("prob".into());
    let mut axis_attr = AttributeProto::new();
    axis_attr.set_name("axis".into());
    axis_attr.set_field_type(AttributeType::INT);
    axis_attr.set_i(-1);
    softmax.mut_attribute().push(axis_attr);
    graph.mut_node().push(softmax);

    model.set_graph(graph);

    let mut bytes = Vec::new();
    model
        .write_to_vec(&mut bytes)
        .context("序列化示例 ONNX 失败")?;
    fs::write(path, bytes).with_context(|| format!("写入 {:?} 失败", path))?;
    Ok(())
}

fn write_softmax_table(path: &Path) -> Result<()> {
    let table = json!({
        "min": 0,
        "max": 1,
        "input_scale": 1,
        "exp_scale": 1,
        "entries": [
            {"input": 0, "exp": 0},
            {"input": 1, "exp": 1}
        ]
    });
    write_json(path, &table)
}

fn write_lookup_meta(path: &Path) -> Result<()> {
    let meta = json!({
        "version": 1,
        "scale": 1,
        "min_input": 0,
        "max_input": 1,
        "softmax_lut": "softmax_table.json",
        "softmax_lookup": {
            "input_scale": 1,
            "exp_scale": 1,
            "precision_bits": 8,
            "range": [0, 1]
        },
        "relu_layer_ranges": []
    });
    write_json(path, &meta)
}

fn write_witness(path: &Path) -> Result<()> {
    let witness = json!({
        "version": 1,
        "scale_tag": "default",
        "precision_bits": 16,
        "layers": [
            {
                "name": "fc1",
                "type": "Linear",
                "input_shape": [1, 2],
                "output_shape": [1, 2],
                "input": [1, 0],
                "output": [1, 0]
            },
            {
                "name": "prob",
                "type": "Softmax",
                "input_shape": [1, 2],
                "output_shape": [1, 2],
                "input": [1, 0],
                "output": [1, 0]
            }
        ],
        "model_input": {
            "shape": [1, 2],
            "quantized": [1, 0]
        },
        "model_output": {
            "shape": [1, 2],
            "quantized": [1, 0]
        },
        "lookup_meta": "softmax_meta.json"
    });
    write_json(path, &witness)
}

fn write_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    let mut file = File::create(path).with_context(|| format!("创建 {:?} 失败", path))?;
    file.write_all(serde_json::to_string_pretty(value)?.as_bytes())
        .with_context(|| format!("写入 {:?} 失败", path))?;
    file.flush().ok();
    Ok(())
}
