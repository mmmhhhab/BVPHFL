//! Quantization helper stubs.

use anyhow::{Context, Result};
use halo2curves::bn256::Fr;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::env;
use std::fs;
use std::path::Path;

use super::witness::TrainingWitness;

#[derive(Clone, Debug)]
pub struct QuantMetadata {
    pub scale: u32,
    pub range: (i64, i64),
}

impl Default for QuantMetadata {
    fn default() -> Self {
        Self {
            scale: 1024,
            // P0：默认压缩量化范围，减少查表与约束开销（需要更大范围可通过 lookup_meta/显式参数覆盖）。
            range: (-4096, 4095),
        }
    }
}

pub fn to_field(value: i64, _meta: &QuantMetadata) -> Fr {
    if value >= 0 {
        Fr::from(value as u64)
    } else {
        -Fr::from((-value) as u64)
    }
}

// P0：默认降低权重量化精度以提速（训练/互学习/DP 建议通过 PROXYZK_WEIGHT_SCALE 显式保持 10000）。
pub const DEFAULT_WEIGHT_SCALE: u64 = 1024;

static WEIGHT_SCALE: Lazy<u64> = Lazy::new(|| {
    env::var("PROXYZK_WEIGHT_SCALE")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_WEIGHT_SCALE)
});

pub fn weight_scale_from_env() -> u64 {
    *WEIGHT_SCALE
}

/// 运行时量化/LUT 配置（可由 `proxyzk calibrate --write` 落盘生成，并在 prove 时自动注入 env）。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuantConfig {
    pub version: u32,
    pub quant_scale: u64,
    pub weight_scale: u64,
    pub relu_lut_half_range: i64,
    pub activation_lut_half_range: i64,
    #[serde(default)]
    pub unified_layout: bool,
    #[serde(default)]
    pub disable_softmax: bool,
    #[serde(default)]
    pub disable_activations: bool,
    #[serde(default)]
    pub disable_norm: bool,
    #[serde(default)]
    pub disable_clip: bool,
}

impl QuantConfig {
    fn next_pow2_i64(mut n: i64) -> i64 {
        if n <= 0 {
            return 1;
        }
        n -= 1;
        n |= n >> 1;
        n |= n >> 2;
        n |= n >> 4;
        n |= n >> 8;
        n |= n >> 16;
        n |= n >> 32;
        n + 1
    }

    fn max_abs_i64(values: &[i64]) -> i64 {
        values.iter().map(|v| v.abs()).max().unwrap_or(0)
    }

    fn derive_half_range(max_abs: i64) -> i64 {
        if max_abs > 0 {
            Self::next_pow2_i64(max_abs.saturating_add(1)).clamp(1, 32768)
        } else {
            4096
        }
    }

    /// 从 inference witness JSON（`onnx_witness_generator.py` 输出）推导量化/LUT 配置。
    pub fn calibrate_from_inference_witness_json(value: &Value) -> Self {
        let quant_scale = value
            .get("quant_scale")
            .and_then(|v| v.as_u64())
            .unwrap_or(1024);
        let weight_scale = value
            .get("weight_scale")
            .and_then(|v| v.as_u64())
            .unwrap_or(1024);

        let layers = value
            .get("layers")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut relu_max = 0i64;
        let mut act_max = 0i64;
        let mut has_softmax = false;
        let mut has_activations = false;
        let mut has_norm = false;
        let mut has_clip = false;

        for layer in &layers {
            let layer_type = layer.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let lower = layer_type.to_ascii_lowercase();

            let raw_in: Vec<i64> = layer
                .get("raw_input")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default();
            let raw_out: Vec<i64> = layer
                .get("raw_output")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default();
            let layer_max = Self::max_abs_i64(&raw_in).max(Self::max_abs_i64(&raw_out));

            if lower == "relu" {
                relu_max = relu_max.max(layer_max);
            }
            if matches!(lower.as_str(), "sigmoid" | "tanh" | "gelu") {
                has_activations = true;
                act_max = act_max.max(layer_max);
            }
            if lower == "softmax" {
                has_softmax = true;
            }
            if matches!(layer_type, "BatchNorm" | "InstanceNorm") || lower.contains("norm") {
                has_norm = true;
            }
            if lower == "clip" {
                has_clip = true;
            }
        }

        let relu_half = Self::derive_half_range(relu_max);
        let act_half = Self::derive_half_range(act_max);
        Self {
            version: 1,
            quant_scale,
            weight_scale,
            relu_lut_half_range: relu_half,
            activation_lut_half_range: act_half,
            unified_layout: true,
            disable_softmax: !has_softmax,
            disable_activations: !has_activations,
            disable_norm: !has_norm,
            disable_clip: !has_clip,
        }
    }

    /// 从训练 witness（`trainer.py` 输出）推导量化/LUT 配置。
    pub fn calibrate_from_training_witness(witness: &TrainingWitness) -> Self {
        let quant_scale = witness.scales.activations.abs().max(1) as u64;
        let weight_scale = witness.scales.weights.abs().max(1) as u64;

        let mut relu_max = 0i64;
        let mut act_max = 0i64;
        let mut has_softmax = !witness.softmax_outputs.student.is_empty();
        let mut has_activations = false;
        let mut has_norm = false;
        let mut has_clip = false;

        for layer in &witness.layer_states {
            let lower = layer.layer_type.to_ascii_lowercase();
            let layer_max =
                Self::max_abs_i64(&layer.raw_input).max(Self::max_abs_i64(&layer.raw_output));
            if lower == "relu" {
                relu_max = relu_max.max(layer_max);
            }
            if matches!(lower.as_str(), "sigmoid" | "tanh" | "gelu") {
                has_activations = true;
                act_max = act_max.max(layer_max);
            }
            if lower == "softmax" {
                has_softmax = true;
            }
            if matches!(layer.layer_type.as_str(), "BatchNorm" | "InstanceNorm")
                || lower.contains("norm")
            {
                has_norm = true;
            }
            if lower == "clip" {
                has_clip = true;
            }
        }

        let relu_half = Self::derive_half_range(relu_max);
        let act_half = Self::derive_half_range(act_max);
        Self {
            version: 1,
            quant_scale,
            weight_scale,
            relu_lut_half_range: relu_half,
            activation_lut_half_range: act_half,
            unified_layout: true,
            disable_softmax: !has_softmax,
            disable_activations: !has_activations,
            disable_norm: !has_norm,
            disable_clip: !has_clip,
        }
    }

    /// 自动识别 witness 类型并生成 `QuantConfig`（P2: QuantConfig::calibrate())。
    ///
    /// - inference witness：包含 `layers` 字段
    /// - training witness：包含 `weights_before` / `layer_states` 字段
    pub fn calibrate(witness_path: &Path) -> Result<Self> {
        let text = fs::read_to_string(witness_path)
            .with_context(|| format!("读取 witness {:?} 失败", witness_path))?;
        let value: Value = serde_json::from_str(&text)
            .with_context(|| format!("解析 witness {:?} 失败", witness_path))?;

        if value.get("layers").and_then(|v| v.as_array()).is_some() {
            return Ok(Self::calibrate_from_inference_witness_json(&value));
        }
        if value.get("weights_before").is_some() || value.get("layer_states").is_some() {
            let witness: TrainingWitness = serde_json::from_value(value)
                .with_context(|| format!("解析 training witness {:?} 失败", witness_path))?;
            return Ok(Self::calibrate_from_training_witness(&witness));
        }
        Err(anyhow::anyhow!(
            "无法自动识别 witness {:?} 类型：缺少 layers/weights_before/layer_states 字段",
            witness_path
        ))
    }

    pub fn apply_env(&self) {
        // Respect user/witness-provided env when already set (important for legacy quant_meta files
        // that may only describe activation quant_scale, not weight_scale).
        if env::var_os("PROXYZK_QUANT_SCALE").is_none() {
            env::set_var("PROXYZK_QUANT_SCALE", self.quant_scale.to_string());
        }
        if env::var_os("PROXYZK_WEIGHT_SCALE").is_none() {
            env::set_var("PROXYZK_WEIGHT_SCALE", self.weight_scale.to_string());
        }
        env::set_var(
            "PROXYZK_RELU_LUT_HALF_RANGE",
            self.relu_lut_half_range.to_string(),
        );
        env::set_var(
            "PROXYZK_ACTIVATION_LUT_HALF_RANGE",
            self.activation_lut_half_range.to_string(),
        );
        if self.unified_layout {
            env::set_var("PROXYZK_UNIFIED_LAYOUT", "1");
        }
        if self.disable_softmax {
            env::set_var("PROXYZK_DISABLE_SOFTMAX", "1");
        }
        if self.disable_activations {
            env::set_var("PROXYZK_DISABLE_ACTIVATIONS", "1");
        }
        if self.disable_norm {
            env::set_var("PROXYZK_DISABLE_NORM", "1");
        }
        if self.disable_clip {
            env::set_var("PROXYZK_DISABLE_CLIP", "1");
        }
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("读取 quant_meta {:?} 失败", path))?;
        match serde_json::from_str::<Self>(&text) {
            Ok(cfg) => Ok(cfg),
            Err(primary_err) => {
                let value: Value = serde_json::from_str(&text)
                    .with_context(|| format!("解析 quant_meta {:?} 失败", path))?;
                if let Some(cfg) = Self::from_legacy_quant_meta_value(&value) {
                    return Ok(cfg);
                }
                Err(primary_err).with_context(|| format!("解析 quant_meta {:?} 失败", path))
            }
        }
    }

    pub fn write(path: &Path, cfg: &Self) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("创建 quant_meta 输出目录 {:?} 失败", parent))?;
            }
        }
        let text = serde_json::to_string_pretty(cfg)?;
        fs::write(path, text).with_context(|| format!("写入 quant_meta {:?} 失败", path))?;
        Ok(())
    }

    fn from_legacy_quant_meta_value(value: &Value) -> Option<Self> {
        // Legacy schema (trainer.py export):
        // {
        //   "version": 1,
        //   "scale_tag": "default",
        //   "scales": {"default": {"scale": 1024, "range": [-32768, 32767], ...}},
        //   "tensors": {"layer_state::...": {"min": -2037, "max": 1982, ...}, ...}
        // }
        let scales = value.get("scales")?.as_object()?;
        let scale_tag = value
            .get("scale_tag")
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let selected_scale = scales
            .get(scale_tag)
            .or_else(|| scales.get("default"))
            .and_then(|v| v.get("scale"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1024);

        let mut max_abs: i64 = 0;
        if let Some(tensors) = value.get("tensors").and_then(|v| v.as_object()) {
            for entry in tensors.values() {
                let min_v = entry.get("min").and_then(|v| v.as_i64()).unwrap_or(0);
                let max_v = entry.get("max").and_then(|v| v.as_i64()).unwrap_or(0);
                max_abs = max_abs.max(min_v.abs()).max(max_v.abs());
            }
        }
        if max_abs == 0 {
            if let Some(range) = scales
                .get(scale_tag)
                .or_else(|| scales.get("default"))
                .and_then(|v| v.get("range"))
                .and_then(|v| v.as_array())
            {
                let min_v = range.get(0).and_then(|v| v.as_i64()).unwrap_or(0);
                let max_v = range.get(1).and_then(|v| v.as_i64()).unwrap_or(0);
                max_abs = max_abs.max(min_v.abs()).max(max_v.abs());
            }
        }

        let half = Self::derive_half_range(max_abs);
        Some(Self {
            version: value.get("version").and_then(|v| v.as_u64()).unwrap_or(1) as u32,
            quant_scale: selected_scale,
            weight_scale: selected_scale,
            relu_lut_half_range: half,
            activation_lut_half_range: half,
            unified_layout: true,
            disable_softmax: false,
            disable_activations: false,
            disable_norm: false,
            disable_clip: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::QuantConfig;
    use std::fs;

    #[test]
    fn quant_config_reads_legacy_quant_meta_schema() {
        let payload = r#"{
  "version": 1,
  "scale_tag": "default",
  "scales": { "default": { "scale": 1024, "range": [-4096, 4095], "precision_bits": 13 } },
  "tensors": {
    "a": { "scale_tag": "default", "length": 3, "min": -2000, "max": 1234, "saturated": 0 }
  }
}"#;
        let path = std::env::temp_dir().join(format!(
            "proxyzk_quant_meta_legacy_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::write(&path, payload).unwrap();
        let cfg = QuantConfig::read(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(cfg.quant_scale, 1024);
        assert_eq!(cfg.weight_scale, 1024);
        assert!(cfg.relu_lut_half_range >= 2048);
        assert!(cfg.unified_layout);
    }
}
