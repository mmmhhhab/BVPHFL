use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use halo2_proofs::arithmetic::Field;
use halo2curves::bn256::Fr as Fp;
use halo2curves::ff::PrimeField;
use once_cell::sync::Lazy;
use serde::{Deserialize, Deserializer};
use serde_json::{Map as JsonMap, Value as JsonValue};
use thiserror::Error;

use crate::circuits::ml_ops::multilayer::{ElementOperand, LayerType};
use crate::circuits::ml_ops::onnx::{load_onnx_model, OnnxImporter, ProxyLayer};
use crate::utils::forward::{
    ActivationKind, ActivationLayerData, AvgPoolLayerData, ClipLayerData, ConcatLayerData,
    ConcatSegmentData, ConstantLayerData, ConvLayerData, ElementwiseLayerData, ElementwiseOpKind,
    ElementwiseOperandKind, FlattenLayerData, LayerStateData, LayerTileData, LayerTileIm2Col,
    LayerTilePlan, LayerTileSliceRange, LinearLayerData, MaxPoolLayerData, NormLayerData,
    NormLayerKind, PaddingLayerData, PassthroughLayerData, ReluLayerData, SoftmaxLayerData,
    SplitLayerData,
};
use crate::utils::helpers::fp_to_scaled_i128;
use crate::utils::quantization::weight_scale_from_env;

pub const MODEL_INPUT_ANCHOR: &str = "__model_input__";

fn fp_to_hex(value: &Fp) -> String {
    hex::encode(value.to_repr().as_ref())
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

fn stage_relu_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_RELU_DEBUG")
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

fn stage_pool_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_POOL_DEBUG")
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

fn stage_align_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_ALIGN_DEBUG")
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

fn pool_tile_row_limit() -> usize {
    static LIMIT: Lazy<usize> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_POOL_TILE_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(4)
    });
    *LIMIT
}

fn stage_tile_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_TILE_DEBUG")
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

fn stage_chain_debug() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_STAGE_CHAIN_DEBUG")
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

fn witness_verbose() -> bool {
    static DEBUG: Lazy<bool> = Lazy::new(|| {
        env::var("PROXYZK_VERBOSE")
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

/// 描述一个阶段/Chunk 覆盖的层范围以及关联的 patch 元信息。
#[derive(Clone, Debug)]
pub struct StageChunk {
    pub stage_index: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub patch_index: Option<usize>,
    pub patch_row: Option<usize>,
    pub patch_col: Option<usize>,
    pub patch_region: Option<String>,
    pub witness_name: Option<String>,
    pub tile: Option<StageTileBinding>,
    pub tile_plan: Option<LayerTilePlan>,
}

#[derive(Clone, Debug, Default)]
pub struct StageTileBinding {
    pub layer_name: Option<String>,
    pub tile_id: Option<String>,
    pub tile_index: Option<usize>,
    pub grid_row: Option<usize>,
    pub grid_col: Option<usize>,
    pub row_range: Option<[usize; 2]>,
    pub col_range: Option<[usize; 2]>,
    pub row_slice: Option<[usize; 2]>,
    pub col_slice: Option<[usize; 2]>,
}

impl StageChunk {
    pub fn layer_count(&self) -> usize {
        self.layer_end.saturating_sub(self.layer_start)
    }

    pub fn clamp_to(&self, total_layers: usize) -> StageChunk {
        let mut cloned = self.clone();
        cloned.layer_start = cloned.layer_start.min(total_layers);
        cloned.layer_end = cloned.layer_end.min(total_layers);
        if cloned.layer_end < cloned.layer_start {
            cloned.layer_end = cloned.layer_start;
        }
        cloned
    }

    pub fn stage_label(&self) -> String {
        if let Some(name) = &self.witness_name {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        if let (Some(row), Some(col)) = (self.patch_row, self.patch_col) {
            return format!("patch_r{row:03}_c{col:03}");
        }
        format!("stage_{:03}", self.stage_index)
    }

    pub fn scope_token(&self) -> Option<String> {
        self.tile.as_ref().and_then(StageTileBinding::scope_token)
    }
}

impl StageTileBinding {
    pub fn scope_token(&self) -> Option<String> {
        if let Some(id) = &self.tile_id {
            if !id.is_empty() {
                return Some(id.clone());
            }
        }
        if let Some(idx) = self.tile_index {
            return Some(format!("tile{idx:03}"));
        }
        if let (Some(row), Some(col)) = (self.grid_row, self.grid_col) {
            return Some(format!("r{row:03}_c{col:03}"));
        }
        if let (Some(rows), Some(cols)) = (self.row_range, self.col_range) {
            return Some(format!(
                "r{start:03}_{end:03}_c{c0:03}_{c1:03}",
                start = rows[0],
                end = rows[1],
                c0 = cols[0],
                c1 = cols[1]
            ));
        }
        if let (Some(rows), Some(cols)) = (self.row_slice, self.col_slice) {
            return Some(format!(
                "sub_r{start:03}_{end:03}_c{c0:03}_{c1:03}",
                start = rows[0],
                end = rows[1],
                c0 = cols[0],
                c1 = cols[1]
            ));
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct StageSpec {
    pub total_layers: usize,
    pub chunks: Vec<StageChunk>,
    pub kind: Option<String>,
}

impl StageSpec {
    pub fn single_stage(total_layers: usize) -> Self {
        Self {
            total_layers,
            chunks: vec![StageChunk {
                stage_index: 0,
                layer_start: 0,
                layer_end: total_layers,
                patch_index: None,
                patch_row: None,
                patch_col: None,
                patch_region: None,
                witness_name: None,
                tile: None,
                tile_plan: None,
            }],
            kind: None,
        }
    }

    pub fn from_patch_index<P: AsRef<Path>>(
        path: P,
        total_layers: usize,
        split_per_layer: bool,
    ) -> Result<Self, InferenceWitnessError> {
        let path_ref = path.as_ref();
        let text =
            fs::read_to_string(path_ref).map_err(|source| InferenceWitnessError::PatchIndexIo {
                path: path_ref.to_path_buf(),
                source,
            })?;
        if text.trim().is_empty() {
            return Ok(Self::single_stage(total_layers));
        }
        let parsed: PatchIndexFile =
            serde_json::from_str(&text).map_err(|err| InferenceWitnessError::PatchIndexParse {
                path: path_ref.to_path_buf(),
                reason: err.to_string(),
            })?;
        if parsed.patches.is_empty() {
            return Err(InferenceWitnessError::PatchIndexEmpty {
                path: path_ref.to_path_buf(),
            });
        }

        let mut chunks = Vec::new();
        let mut cursor = 0usize;
        let total_patches = parsed.patches.len();
        for (idx, entry) in parsed.patches.into_iter().enumerate() {
            let resolved = entry
                .resolve_layer_range(total_layers)
                .map(|range| (range.start, range.end));
            let (start, end) = if let Some((start, end)) = resolved {
                (start, end)
            } else {
                let remaining_slots = total_patches - idx;
                let remaining_layers = total_layers.saturating_sub(cursor);
                if remaining_layers == 0 {
                    (total_layers, total_layers)
                } else {
                    let slot = remaining_slots.max(1);
                    let chunk_len = std::cmp::max(1, (remaining_layers + slot - 1) / slot);
                    let start = cursor;
                    let end = (cursor + chunk_len).min(total_layers);
                    cursor = end;
                    (start, end)
                }
            };
            if start >= end {
                continue;
            }
            if split_per_layer {
                for layer_idx in start..end {
                    if layer_idx >= total_layers {
                        break;
                    }
                    let chunk = StageChunk {
                        stage_index: chunks.len(),
                        layer_start: layer_idx,
                        layer_end: (layer_idx + 1).min(total_layers),
                        patch_index: entry.index,
                        patch_row: entry.row,
                        patch_col: entry.col,
                        patch_region: entry.region.clone(),
                        witness_name: entry.witness.clone(),
                        tile: None,
                        tile_plan: None,
                    };
                    chunks.push(chunk);
                }
            } else {
                let chunk = StageChunk {
                    stage_index: chunks.len(),
                    layer_start: start,
                    layer_end: end,
                    patch_index: entry.index,
                    patch_row: entry.row,
                    patch_col: entry.col,
                    patch_region: entry.region.clone(),
                    witness_name: entry.witness.clone(),
                    tile: None,
                    tile_plan: None,
                };
                chunks.push(chunk);
            }
        }

        if chunks.is_empty() {
            return Ok(Self::single_stage(total_layers));
        }
        Ok(Self {
            total_layers,
            chunks,
            kind: None,
        })
    }

    pub fn chunks(&self) -> &[StageChunk] {
        &self.chunks
    }

    pub fn chunk(&self, idx: usize) -> Option<&StageChunk> {
        self.chunks.get(idx)
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_single_stage(&self) -> bool {
        self.len() <= 1
    }

    pub fn from_chunk_size(total_layers: usize, chunk_size: usize) -> Self {
        let chunk = chunk_size.max(1);
        if chunk == 0 || total_layers == 0 {
            return Self::single_stage(total_layers);
        }
        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut idx = 0usize;
        while start < total_layers {
            let end = (start + chunk).min(total_layers);
            chunks.push(StageChunk {
                stage_index: idx,
                layer_start: start,
                layer_end: end,
                patch_index: None,
                patch_row: None,
                patch_col: None,
                patch_region: None,
                witness_name: None,
                tile: None,
                tile_plan: None,
            });
            idx += 1;
            start = end;
        }
        Self {
            total_layers,
            chunks,
            kind: None,
        }
    }
}

pub fn infer_patch_index_from_witness(witness_path: &Path) -> Option<PathBuf> {
    let stem = witness_path.file_stem()?.to_string_lossy();
    let mut client = None;
    let mut round = None;
    for token in stem.split('_') {
        if let Some(value) = token.strip_prefix("client") {
            if let Ok(parsed) = value.parse::<u32>() {
                client = Some(parsed);
            }
        }
        if let Some(value) = token.strip_prefix("round") {
            if let Ok(parsed) = value.parse::<u32>() {
                round = Some(parsed);
            }
        }
    }
    let (Some(client_id), Some(round_id)) = (client, round) else {
        return None;
    };
    let dir = witness_path.parent()?;
    let candidate = dir.join(format!(
        "patch_index_client{client_id}_round{round_id}.json"
    ));
    Some(candidate)
}

impl NormLayerData {
    fn refresh_dynamic_stats(&mut self) -> Result<(), InferenceWitnessError> {
        if matches!(self.kind, NormLayerKind::Instance) && self.prefer_quantized_stats {
            // 强制使用阶段输入重新计算统计量，避免引用浮点 witness 导致的偏差
            self.stats_locked = false;
        }
        if self.stats_locked {
            return Ok(());
        }
        if matches!(self.kind, NormLayerKind::Instance)
            && !self.prefer_quantized_stats
            && self.mean.len() == self.channels
            && self.var.len() == self.channels
            && self.inv_std.len() == self.channels
            && self.var_eps.len() == self.channels
        {
            if stage_norm_debug() {
                println!(
                    "[stage] norm {} 使用 witness 提供的 InstanceNorm 统计，跳过重算",
                    self.name
                );
            }
            self.stats_locked = true;
            return Ok(());
        }
        match self.kind {
            NormLayerKind::Batch => Ok(()),
            NormLayerKind::Instance => {
                self.recompute_instance_norm_stats()?;
                self.stats_locked = true;
                self.prefer_quantized_stats = false;
                Ok(())
            }
            NormLayerKind::Layer => self.recompute_layer_norm_stats(),
        }
    }

    fn recompute_instance_norm_stats(&mut self) -> Result<(), InferenceWitnessError> {
        if self.channels == 0
            || self.channel_size == 0
            || self.input_fp.len() != self.channels * self.channel_size
        {
            return Err(InferenceWitnessError::NormChannelMismatch {
                layer: self.name.clone(),
            });
        }
        let inv_size =
            Option::<Fp>::from(Fp::from(self.channel_size as u64).invert()).ok_or_else(|| {
                InferenceWitnessError::NormNonInvertible {
                    layer: self.name.clone(),
                }
            })?;
        for channel in 0..self.channels {
            let start = channel * self.channel_size;
            let end = start + self.channel_size;
            let slice = &self.input_fp[start..end];
            let sum = slice.iter().fold(Fp::zero(), |acc, &v| acc + v);
            let mean = sum * inv_size;
            let var_sum = slice.iter().fold(Fp::zero(), |acc, &v| {
                let diff = v - mean;
                acc + diff * diff
            });
            let var = var_sum * inv_size;
            let var_eps_raw = var + self.epsilon;
            let (inv_std, stored_var_eps) = match Option::<Fp>::from(var_eps_raw.sqrt()) {
                Some(root) => match Option::<Fp>::from(root.invert()) {
                    Some(inv_root) => (inv_root, var_eps_raw),
                    None => {
                        eprintln!(
                            "⚠️  InstanceNorm 层 `{}` 渠道 {} 的 sqrt 结果无法求倒数，使用 1",
                            self.name, channel
                        );
                        (Fp::one(), Fp::one())
                    }
                },
                None => {
                    eprintln!(
                        "⚠️  InstanceNorm 层 `{}` 渠道 {} 的方差开方失败，使用 1",
                        self.name, channel
                    );
                    (Fp::one(), Fp::one())
                }
            };
            self.mean[channel] = mean;
            self.var[channel] = var;
            self.inv_std[channel] = inv_std;
            self.var_eps[channel] = stored_var_eps;

            let gamma_val = *self.gamma.get(channel).ok_or_else(|| {
                InferenceWitnessError::NormChannelMismatch {
                    layer: self.name.clone(),
                }
            })?;
            let beta_val = *self.beta.get(channel).ok_or_else(|| {
                InferenceWitnessError::NormChannelMismatch {
                    layer: self.name.clone(),
                }
            })?;
            let scale_val = gamma_val * inv_std;
            let shift_val = beta_val - mean * scale_val;
            for offset in 0..self.channel_size {
                let idx = start + offset;
                self.scale[idx] = scale_val;
                self.shift[idx] = shift_val;
            }
        }
        Ok(())
    }

    fn recompute_layer_norm_stats(&mut self) -> Result<(), InferenceWitnessError> {
        if self.channels == 0
            || self.channel_size == 0
            || self.input_fp.len() != self.channels * self.channel_size
        {
            return Err(InferenceWitnessError::NormChannelMismatch {
                layer: self.name.clone(),
            });
        }
        let inv_size =
            Option::<Fp>::from(Fp::from(self.channel_size as u64).invert()).ok_or_else(|| {
                InferenceWitnessError::NormNonInvertible {
                    layer: self.name.clone(),
                }
            })?;
        for channel in 0..self.channels {
            let start = channel * self.channel_size;
            let end = start + self.channel_size;
            let slice = &self.input_fp[start..end];
            let sum = slice.iter().fold(Fp::zero(), |acc, &v| acc + v);
            let mean = sum * inv_size;
            let var_sum = slice.iter().fold(Fp::zero(), |acc, &v| {
                let diff = v - mean;
                acc + diff * diff
            });
            let var = var_sum * inv_size;
            let var_eps_raw = var + self.epsilon;
            let (inv_std, stored_var_eps) = match Option::<Fp>::from(var_eps_raw.sqrt()) {
                Some(root) => match Option::<Fp>::from(root.invert()) {
                    Some(inv_root) => (inv_root, var_eps_raw),
                    None => {
                        eprintln!(
                            "⚠️  LayerNorm 层 `{}` 渠道 {} 的 sqrt 结果无法求倒数，使用 1",
                            self.name, channel
                        );
                        (Fp::one(), Fp::one())
                    }
                },
                None => {
                    eprintln!(
                        "⚠️  LayerNorm 层 `{}` 渠道 {} 的方差开方失败，使用 1",
                        self.name, channel
                    );
                    (Fp::one(), Fp::one())
                }
            };
            self.mean[channel] = mean;
            self.var[channel] = var;
            self.inv_std[channel] = inv_std;
            self.var_eps[channel] = stored_var_eps;
            for offset in 0..self.channel_size {
                let idx = start + offset;
                let gamma_val = *self.gamma.get(offset).ok_or_else(|| {
                    InferenceWitnessError::NormChannelMismatch {
                        layer: self.name.clone(),
                    }
                })?;
                let beta_val = *self.beta.get(offset).ok_or_else(|| {
                    InferenceWitnessError::NormChannelMismatch {
                        layer: self.name.clone(),
                    }
                })?;
                let scale = gamma_val * inv_std;
                let shift = beta_val - mean * scale;
                self.scale[idx] = scale;
                self.shift[idx] = shift;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct PatchIndexFile {
    #[serde(default)]
    patches: Vec<PatchIndexEntry>,
}

#[derive(Debug, Deserialize)]
struct PatchIndexEntry {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    row: Option<usize>,
    #[serde(default)]
    col: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_region_field")]
    region: Option<String>,
    #[serde(default)]
    witness: Option<String>,
    #[serde(default)]
    layers: Option<StageLayerHint>,
    #[serde(default, rename = "layer_range")]
    layer_range: Option<StageLayerHint>,
    #[serde(default, rename = "stage_layers")]
    stage_layers: Option<StageLayerHint>,
    #[serde(default, rename = "chunk_layers")]
    chunk_layers: Option<StageLayerHint>,
}

impl PatchIndexEntry {
    fn resolve_layer_range(&self, total_layers: usize) -> Option<Range<usize>> {
        let hints = [
            self.layers.as_ref(),
            self.layer_range.as_ref(),
            self.stage_layers.as_ref(),
            self.chunk_layers.as_ref(),
        ];
        for hint in hints.into_iter().flatten() {
            if let Some(range) = hint.resolve(total_layers) {
                return Some(range);
            }
        }
        None
    }
}

fn deserialize_region_field<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<JsonValue>::deserialize(deserializer)?;
    Ok(value.map(|val| match val {
        JsonValue::String(s) => s,
        other => other.to_string(),
    }))
}

#[derive(Clone, Debug, Deserialize)]
struct StageLayerHint {
    #[serde(default)]
    start: Option<usize>,
    #[serde(default)]
    end: Option<usize>,
    #[serde(default)]
    len: Option<usize>,
    #[serde(default)]
    range: Option<[usize; 2]>,
}

impl StageLayerHint {
    fn resolve(&self, total_layers: usize) -> Option<Range<usize>> {
        if let (Some(start), Some(end)) = (self.start, self.end) {
            let s = start.min(total_layers);
            let e = end.min(total_layers);
            return Some(s..e);
        }
        if let Some(range) = self.range {
            let s = range[0].min(total_layers);
            let e = range[1].min(total_layers);
            return Some(s..e);
        }
        if let (Some(start), Some(len)) = (self.start, self.len) {
            let s = start.min(total_layers);
            let e = (s + len).min(total_layers);
            return Some(s..e);
        }
        None
    }
}

#[derive(Debug)]
pub struct StageSlice<'a> {
    pub chunk: StageChunk,
    pub layers: &'a [LayerStateData],
}

impl<'a> StageSlice<'a> {
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct StageWitness {
    pub chunk: StageChunk,
    pub layers: Vec<LayerStateData>,
    pub model_input: Vec<Fp>,
    pub model_output: Vec<Fp>,
    pub quant_scale: u64,
    pub is_terminal: bool,
    pub boundary_layers: Vec<BoundaryLayerData>,
    pub linear_layers: Vec<LinearLayerData>,
    pub conv_layers: Vec<ConvLayerData>,
    pub norm_layers: Vec<NormLayerData>,
    pub relu_layers: Vec<ReluLayerData>,
    pub softmax_layers: Vec<SoftmaxLayerData>,
    pub elementwise_layers: Vec<ElementwiseLayerData>,
    pub clip_layers: Vec<ClipLayerData>,
    pub maxpool_layers: Vec<MaxPoolLayerData>,
    pub avgpool_layers: Vec<AvgPoolLayerData>,
    pub flatten_layers: Vec<FlattenLayerData>,
    pub padding_layers: Vec<PaddingLayerData>,
    pub concat_layers: Vec<ConcatLayerData>,
    pub split_layers: Vec<SplitLayerData>,
    pub constant_layers: Vec<ConstantLayerData>,
    pub activation_layers: Vec<ActivationLayerData>,
    pub passthrough_layers: Vec<PassthroughLayerData>,
    pub alias_links: HashMap<String, String>,
}

#[derive(Clone, Debug)]
struct PatchLayerOverlay {
    raw_input: Vec<i64>,
    raw_output: Vec<i64>,
    selected_indices: Vec<usize>,
}

#[derive(Clone, Debug)]
struct PatchWitnessData {
    layers: HashMap<String, PatchLayerOverlay>,
}

#[derive(Clone, Debug)]
pub struct BoundaryLayerData {
    pub name: String,
    pub output_fp: Vec<Fp>,
    pub pinned: bool,
}

#[derive(Clone, Debug)]
pub struct ChunkAliasData {
    pub base_name: String,
    pub alias_name: String,
    pub output_fp: Vec<Fp>,
    pub raw_output: Vec<i64>,
}

const CHUNK_ALIAS_SUFFIX: &str = "::chunk_map";

fn chunk_alias_name(base: &str) -> String {
    format!("{base}{CHUNK_ALIAS_SUFFIX}")
}

fn chunk_alias_base_from_alias(name: &str) -> Option<&str> {
    name.strip_suffix(CHUNK_ALIAS_SUFFIX)
}

fn parse_chunk_entry(name: &str) -> Option<(String, usize)> {
    let (base, suffix) = name.rsplit_once("_chunk")?;
    let idx = suffix.parse().ok()?;
    Some((base.to_string(), idx))
}

impl StageWitness {
    pub fn empty() -> Self {
        Self {
            chunk: StageChunk {
                stage_index: 0,
                layer_start: 0,
                layer_end: 0,
                patch_index: None,
                patch_row: None,
                patch_col: None,
                patch_region: None,
                witness_name: None,
                tile: None,
                tile_plan: None,
            },
            layers: Vec::new(),
            model_input: Vec::new(),
            model_output: Vec::new(),
            quant_scale: 1,
            is_terminal: false,
            boundary_layers: Vec::new(),
            linear_layers: Vec::new(),
            conv_layers: Vec::new(),
            norm_layers: Vec::new(),
            relu_layers: Vec::new(),
            softmax_layers: Vec::new(),
            elementwise_layers: Vec::new(),
            clip_layers: Vec::new(),
            maxpool_layers: Vec::new(),
            avgpool_layers: Vec::new(),
            flatten_layers: Vec::new(),
            padding_layers: Vec::new(),
            concat_layers: Vec::new(),
            split_layers: Vec::new(),
            constant_layers: Vec::new(),
            activation_layers: Vec::new(),
            passthrough_layers: Vec::new(),
            alias_links: HashMap::new(),
        }
    }

    pub fn scoped_layer_descriptor(&self) -> Option<(String, String)> {
        self.chunk.tile.as_ref().and_then(|binding| {
            let layer = binding.layer_name.clone()?;
            let token = binding.scope_token()?;
            Some((layer, token))
        })
    }

    fn synthesize_tile_output(
        layer: &LayerStateData,
        binding: &StageTileBinding,
    ) -> Option<LayerTileData> {
        use std::cmp::min;

        // 解析卷积参数（缺省 stride=1, pad=0, kernel=1）
        let attrs: &serde_json::Map<String, serde_json::Value> = &layer.attrs;
        let kernel = attrs
            .get("kernel_shape")
            .and_then(|v: &serde_json::Value| v.as_array())
            .and_then(|arr: &Vec<serde_json::Value>| {
                if arr.len() >= 2 {
                    Some((
                        arr[0].as_u64().unwrap_or(1) as usize,
                        arr[1].as_u64().unwrap_or(1) as usize,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or((1, 1));
        let stride = attrs
            .get("strides")
            .and_then(|v: &serde_json::Value| v.as_array())
            .and_then(|arr: &Vec<serde_json::Value>| {
                if arr.len() >= 2 {
                    Some((
                        arr[0].as_u64().unwrap_or(1) as usize,
                        arr[1].as_u64().unwrap_or(1) as usize,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or((1, 1));
        let pads = attrs
            .get("pads")
            .and_then(|v: &serde_json::Value| v.as_array())
            .and_then(|arr: &Vec<serde_json::Value>| {
                if arr.len() >= 4 {
                    Some((
                        arr[0].as_u64().unwrap_or(0) as isize, // top
                        arr[1].as_u64().unwrap_or(0) as isize, // left
                        arr[2].as_u64().unwrap_or(0) as isize, // bottom
                        arr[3].as_u64().unwrap_or(0) as isize, // right
                    ))
                } else {
                    None
                }
            })
            .unwrap_or((0, 0, 0, 0));

        // 读取输出/输入形状，默认视为 NCHW
        let out_shape = &layer.output_shape;
        let (out_n, out_c, out_h, out_w) = match out_shape.as_slice() {
            [n, c, h, w] => (*n, *c, *h, *w),
            [c, h, w] => (1usize, *c, *h, *w),
            _ => return None,
        };
        if out_h == 0 || out_w == 0 || out_c == 0 || out_n == 0 {
            return None;
        }
        let in_shape = &layer.input_shape;
        let (in_n, in_c, in_h, in_w) = match in_shape.as_slice() {
            [n, c, h, w] => (*n, *c, *h, *w),
            [c, h, w] => (1usize, *c, *h, *w),
            _ => (out_n, out_c, 0usize, 0usize),
        };
        let row_range = binding.row_range.unwrap_or([0, out_h]);
        let col_range = binding.col_range.unwrap_or([0, out_w]);
        let r0 = min(row_range[0], out_h);
        let r1 = min(row_range[1], out_h);
        let c0 = min(col_range[0], out_w);
        let c1 = min(col_range[1], out_w);
        if r0 >= r1 || c0 >= c1 {
            return None;
        }

        // 估算对应的输入切片范围（根据 stride/pad/kernel 反推感受野）
        let (stride_h, stride_w) = stride;
        let (pad_top, pad_left, pad_bottom, pad_right) = pads;
        let (ker_h, ker_w) = kernel;
        let mut in_r0: isize = (r0 as isize * stride_h as isize) - pad_top;
        let mut in_r1: isize =
            ((r1 - 1) as isize * stride_h as isize) + ker_h as isize - pad_bottom;
        let mut in_c0: isize = (c0 as isize * stride_w as isize) - pad_left;
        let mut in_c1: isize = ((c1 - 1) as isize * stride_w as isize) + ker_w as isize - pad_right;
        in_r0 = in_r0.max(0);
        in_c0 = in_c0.max(0);
        in_r1 = in_r1.min(in_h as isize);
        in_c1 = in_c1.min(in_w as isize);
        if in_r0 >= in_r1 || in_c0 >= in_c1 {
            return None;
        }

        // 目标输入尺寸：根据输出 tile 尺寸与卷积参数反推感受野大小
        let target_h = (r1 - r0).saturating_sub(1) * stride_h + ker_h;
        let target_w = (c1 - c0).saturating_sub(1) * stride_w + ker_w;

        // 校验/修正输入范围长度，若与期望不符则强制使用反推的感受野尺寸
        let mut in_r0_u = in_r0 as usize;
        let mut in_r1_u = in_r1 as usize;
        let mut in_c0_u = in_c0 as usize;
        let mut in_c1_u = in_c1 as usize;
        let mut expected_len = in_n * in_c * (in_r1_u - in_r0_u) * (in_c1_u - in_c0_u);
        let target_len = in_n * in_c * target_h * target_w;
        if expected_len != target_len {
            in_r1_u = (in_r0_u + target_h).min(in_h);
            in_c1_u = (in_c0_u + target_w).min(in_w);
            expected_len = in_n * in_c * (in_r1_u - in_r0_u) * (in_c1_u - in_c0_u);
        }

        // 切出 FP 与 RAW 输出
        let mut out_fp = Vec::with_capacity(out_n * out_c * (r1 - r0) * (c1 - c0));
        let mut out_raw = Vec::with_capacity(out_n * out_c * (r1 - r0) * (c1 - c0));
        for b in 0..out_n {
            for ch in 0..out_c {
                for r in r0..r1 {
                    for col in c0..c1 {
                        let idx = (((b * out_c + ch) * out_h + r) * out_w + col) as usize;
                        if let Some(fp) = layer.output_fp.get(idx) {
                            out_fp.push(*fp);
                        }
                        if let Some(raw) = layer.raw_output.get(idx) {
                            out_raw.push(*raw);
                        }
                    }
                }
            }
        }

        // 切出对应的输入片段（若原始输入为空则保持为空）
        let mut in_fp = Vec::with_capacity(expected_len);
        let mut in_raw = Vec::with_capacity(expected_len);
        if !layer.input_fp.is_empty() {
            for b in 0..in_n {
                for ch in 0..in_c {
                    for r in in_r0_u..in_r1_u {
                        for col in in_c0_u..in_c1_u {
                            let idx = (((b * in_c + ch) * in_h + r) * in_w + col) as usize;
                            if let Some(fp) = layer.input_fp.get(idx) {
                                in_fp.push(*fp);
                            }
                            if let Some(raw) = layer.raw_input.get(idx) {
                                in_raw.push(*raw);
                            }
                        }
                    }
                }
            }
            // 长度仍不足则返回 None，避免生成不一致电路
            if in_fp.len() != expected_len {
                return None;
            }
        }

        Some(LayerTileData {
            tile_id: binding.tile_id.clone(),
            tile_index: binding.tile_index,
            grid_row: binding.grid_row,
            grid_col: binding.grid_col,
            row_range: Some([r0, r1]),
            col_range: Some([c0, c1]),
            tile_shape: vec![out_n, out_c, r1 - r0, c1 - c0],
            tile_input_shape: if in_fp.is_empty() && in_raw.is_empty() {
                None
            } else {
                Some(vec![in_n, in_c, in_r1_u - in_r0_u, in_c1_u - in_c0_u])
            },
            input_row_offset: if in_fp.is_empty() && in_raw.is_empty() {
                None
            } else {
                Some(in_r0_u)
            },
            input_col_offset: if in_fp.is_empty() && in_raw.is_empty() {
                None
            } else {
                Some(in_c0_u)
            },
            output_fp: out_fp,
            raw_input: in_raw,
            raw_output: out_raw,
            dot_fp: Vec::new(),
            dot_raw: Vec::new(),
            poseidon_inputs: None,
            selected_indices: Vec::new(),
            slice: None,
            im2col: None,
        })
    }

    fn apply_tile_binding(&mut self) -> Result<(), InferenceWitnessError> {
        let Some(binding) = self.chunk.tile.clone() else {
            return Ok(());
        };
        let stage_index = self.chunk.stage_index;
        let layer_name = binding.layer_name.clone().ok_or_else(|| {
            InferenceWitnessError::TileBindingMissing {
                stage: stage_index,
                layer: "<unknown>".to_string(),
                reason: "StageSpec tile 缺少 layer_name".to_string(),
            }
        })?;
        let layer_index = self
            .layers
            .iter()
            .position(|layer| layer.name == layer_name)
            .ok_or_else(|| InferenceWitnessError::TileBindingMissing {
                stage: stage_index,
                layer: layer_name.clone(),
                reason: "阶段切片中未包含该层".to_string(),
            })?;
        let stage_tile = {
            let layer_state = self
                .layers
                .get_mut(layer_index)
                .expect("layer index out of range");
            if layer_state.tile_outputs.is_empty() {
                // witness 没有 tile_outputs，尝试从整层输出合成一个 tile；失败则降级为整层
                if let Some(synth) = Self::synthesize_tile_output(layer_state, &binding) {
                    layer_state.tile_outputs.push(synth);
                } else {
                    self.chunk.tile = None;
                    return Ok(());
                }
            }
            let tile_selected = select_tile_for_binding(&layer_state.tile_outputs, &binding)
                .cloned()
                .ok_or_else(|| InferenceWitnessError::TileBindingMissing {
                    stage: stage_index,
                    layer: layer_name.clone(),
                    reason: format!("无法匹配 tile ({})", describe_tile_binding(&binding)),
                })?;
            // verify-proof 的 public witness 会保留 tile 元信息但清空 output/raw/dot（避免泄露中间张量）。
            // 这种情况下仍需补齐“正确长度”的 tile 输出，以便 keygen_vk 编译电路形态。
            let tile_full =
                if tile_selected.output_fp.is_empty() && tile_selected.raw_output.is_empty() {
                    Self::fill_tile_payload_from_layer_state(layer_state, &tile_selected)
                } else {
                    tile_selected
                };
            let sliced = slice_layer_tile_for_binding(&tile_full, &binding);
            apply_tile_to_layer_state(layer_state, &sliced);
            sliced
        };
        if stage_tile_debug() {
            let scope = binding
                .scope_token()
                .unwrap_or_else(|| "<tile>".to_string());
            let layer_state = self
                .layers
                .get(layer_index)
                .expect("layer index out of range");
            println!(
                "[stage-tile-debug] stage={} layer={} scope={} row_range={:?} col_range={:?} input_fp_len={} raw_input_len={} output_len={} raw_output_len={}",
                stage_index,
                layer_name,
                scope,
                stage_tile.row_range,
                stage_tile.col_range,
                layer_state.input_fp.len(),
                layer_state.raw_input.len(),
                layer_state.output_fp.len(),
                layer_state.raw_output.len()
            );
        }
        self.apply_tile_to_specialized_layers(layer_index, &stage_tile);
        Ok(())
    }

    fn fill_tile_payload_from_layer_state(
        layer: &LayerStateData,
        tile: &LayerTileData,
    ) -> LayerTileData {
        let mut cloned = tile.clone();

        // 1) 补齐 tile 输出（output_fp/raw_output/selected_indices）到 tile_shape 对应长度
        let (batch, channels, tile_h, tile_w, out_len) = if cloned.tile_shape.len() >= 4 {
            let b = cloned.tile_shape[0].max(1);
            let c = cloned.tile_shape[1].max(1);
            let h = cloned.tile_shape[2];
            let w = cloned.tile_shape[3];
            let len = b.saturating_mul(c).saturating_mul(h).saturating_mul(w);
            (b, c, h, w, len)
        } else {
            (1usize, 1usize, 0usize, 0usize, 0usize)
        };

        if out_len > 0 {
            let (full_b, full_c, full_h, full_w) = match layer.output_shape.as_slice() {
                [b, c, h, w] => (*b.max(&1), *c.max(&1), *h, *w),
                [c, h, w] => (1usize, *c.max(&1), *h, *w),
                _ => (1usize, channels, 0usize, 0usize),
            };

            let (r0, c0) = (
                cloned.row_range.map(|r| r[0]).unwrap_or(0).min(full_h),
                cloned.col_range.map(|c| c[0]).unwrap_or(0).min(full_w),
            );
            let r1 = r0.saturating_add(tile_h).min(full_h);
            let c1 = c0.saturating_add(tile_w).min(full_w);

            let expected = batch
                .saturating_mul(channels)
                .saturating_mul(tile_h)
                .saturating_mul(tile_w);
            let mut out_fp = Vec::with_capacity(expected);
            let mut out_raw = Vec::with_capacity(expected);

            if full_h > 0 && full_w > 0 && !layer.output_fp.is_empty() {
                for b in 0..batch.min(full_b) {
                    for ch in 0..channels.min(full_c) {
                        for r in r0..r1 {
                            for col in c0..c1 {
                                let idx =
                                    (((b * full_c + ch) * full_h + r) * full_w + col) as usize;
                                out_fp.push(*layer.output_fp.get(idx).unwrap_or(&Fp::zero()));
                                out_raw.push(*layer.raw_output.get(idx).unwrap_or(&0));
                            }
                        }
                    }
                }
            }

            // 若没有可切片的整层输出，则用 0 补齐到固定长度
            if out_fp.len() != expected {
                out_fp.resize(expected, Fp::zero());
            }
            if out_raw.len() != expected {
                out_raw.resize(expected, 0);
            }

            cloned.output_fp = out_fp;
            cloned.raw_output = out_raw;
            if cloned.selected_indices.len() != expected {
                if cloned.selected_indices.is_empty() {
                    cloned.selected_indices = vec![0; expected];
                } else {
                    cloned.selected_indices.resize(expected, 0);
                }
            }
        }

        // 2) 尽量补齐 tile 输入 raw_input（避免后续派生切片时长度为 0）
        if let Some(t_shape) = cloned.tile_input_shape.as_ref().filter(|s| s.len() >= 4) {
            let b = t_shape[0].max(1);
            let c = t_shape[1].max(1);
            let h = t_shape[2];
            let w = t_shape[3];
            let expected = b.saturating_mul(c).saturating_mul(h).saturating_mul(w);
            if expected > 0 && cloned.raw_input.len() != expected {
                let mut filled: Vec<i64> = Vec::new();
                if layer.input_shape.len() >= 4 && !layer.raw_input.is_empty() {
                    let full_b = layer.input_shape[0].max(1);
                    let full_c = layer.input_shape[1].max(1);
                    let full_h = layer.input_shape[2];
                    let full_w = layer.input_shape[3];
                    let row_off = cloned.input_row_offset.unwrap_or(0).min(full_h);
                    let col_off = cloned.input_col_offset.unwrap_or(0).min(full_w);
                    let row_end = row_off.saturating_add(h).min(full_h);
                    let col_end = col_off.saturating_add(w).min(full_w);
                    if row_end > row_off && col_end > col_off && full_h > 0 && full_w > 0 {
                        filled = slice_nchw_i64(
                            &layer.raw_input,
                            b.min(full_b),
                            c.min(full_c),
                            full_h,
                            full_w,
                            [row_off, row_end],
                            [col_off, col_end],
                        );
                    }
                }
                if filled.len() != expected {
                    filled.resize(expected, 0);
                }
                cloned.raw_input = filled;
            }
        }

        cloned
    }

    fn apply_tile_to_specialized_layers(&mut self, layer_index: usize, tile: &LayerTileData) {
        let Some(layer_state) = self.layers.get_mut(layer_index) else {
            return;
        };
        if let Some(conv_layer) = self
            .conv_layers
            .iter_mut()
            .find(|layer| layer.name == layer_state.name)
        {
            // Tile stages operate on a sliced input tensor. The sliced values are carried via the
            // stage `model_input` anchor; the original upstream `source_layer` (e.g. previous
            // MaxPool output) remains a full tensor and will fail strict copy-link length checks.
            //
            // For tile Conv stages, re-link the Conv's source to the model input anchor.
            conv_layer.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());

            // tile 已经通过 apply_tile_to_layer_state 更新了 layer_state 的 input_fp/raw_input/input_shape，
            // 这里直接同步到 conv_layer，避免按全局 offset 再次切片导致二次裁剪（会破坏 dot/im2col witness）。
            conv_layer.input_fp = layer_state.input_fp.clone();
            conv_layer.raw_input = layer_state.raw_input.clone();
            conv_layer.input_shape = layer_state.input_shape.clone();

            let has_explicit_input_tile = tile.input_row_offset.is_some()
                && tile.input_col_offset.is_some()
                && tile
                    .tile_input_shape
                    .as_ref()
                    .map(|shape| shape.len() >= 4)
                    .unwrap_or(false);
            if has_explicit_input_tile {
                conv_layer.tile_input_row_offset = tile.input_row_offset;
                conv_layer.tile_input_col_offset = tile.input_col_offset;
                conv_layer.tile_input_shape = tile.tile_input_shape.clone();
            }
            if stage_tile_debug() {
                println!(
                "[stage-tile-debug] layer={} incoming tile_input_shape={:?} row_range={:?} col_range={:?}",
                conv_layer.name, tile.tile_input_shape, tile.row_range, tile.col_range
            );
            }
            if !tile.output_fp.is_empty() {
                conv_layer.output_fp = tile.output_fp.clone();
            }
            if !tile.raw_output.is_empty() {
                conv_layer.raw_output = tile.raw_output.clone();
            }
            if tile.dot_fp.is_empty() {
                conv_layer.dot_fp.clear();
            } else {
                conv_layer.dot_fp = tile.dot_fp.clone();
            }
            // dot witness 只是可选加速路径；不要因为存在 dot_fp 就强制走 dot-only。
            // 默认优先使用 im2col（更稳），仅在显式环境变量要求时才走 dot-only。
            conv_layer.conv_dot_only = false;
            if tile.dot_raw.is_empty() {
                conv_layer.dot_raw.clear();
            } else {
                conv_layer.dot_raw = tile.dot_raw.clone();
            }
            conv_layer.poseidon_inputs = tile.poseidon_inputs.as_ref().and_then(|values| {
                if values.is_empty() {
                    None
                } else {
                    Some(values.clone())
                }
            });
            if !tile.tile_shape.is_empty() {
                conv_layer.output_shape = tile.tile_shape.clone();
            }
            conv_layer.tile_row_offset = tile.row_range.map(|range| range[0]);
            conv_layer.tile_col_offset = tile.col_range.map(|range| range[0]);
            conv_layer.tile_row_range = tile.row_range;
            conv_layer.tile_col_range = tile.col_range;
            // 若 StageSpec/witness 已明确提供 tile 输入切片，则不再额外反推并二次切片输入。
            if !has_explicit_input_tile {
                if let Some((input_rows, input_cols)) =
                    derive_conv_tile_input_ranges(conv_layer, tile)
                {
                    let channels = conv_layer.input_shape.get(1).copied().unwrap_or(0);
                    let in_h = conv_layer.input_shape.get(2).copied().unwrap_or(0);
                    let in_w = conv_layer.input_shape.get(3).copied().unwrap_or(0);
                    if channels > 0 && in_h > 0 && in_w > 0 {
                        let tile_h = input_rows[1].saturating_sub(input_rows[0]);
                        let tile_w = input_cols[1].saturating_sub(input_cols[0]);
                        if tile_h > 0 && tile_w > 0 {
                            let original_fp = std::mem::take(&mut layer_state.input_fp);
                            let original_raw = if tile.raw_input.is_empty() {
                                std::mem::take(&mut layer_state.raw_input)
                            } else {
                                Vec::new()
                            };
                            let sliced_fp = slice_conv_tensor_fp(
                                original_fp,
                                channels,
                                in_h,
                                in_w,
                                input_rows,
                                input_cols,
                            );
                            let sliced_raw = if !tile.raw_input.is_empty() {
                                tile.raw_input.clone()
                            } else {
                                slice_conv_tensor_raw(
                                    original_raw,
                                    channels,
                                    in_h,
                                    in_w,
                                    input_rows,
                                    input_cols,
                                )
                            };
                            layer_state.input_fp = sliced_fp.clone();
                            layer_state.raw_input = sliced_raw.clone();
                            if layer_state.input_shape.len() >= 4 {
                                layer_state.input_shape[2] = tile_h;
                                layer_state.input_shape[3] = tile_w;
                            }
                            conv_layer.input_fp = sliced_fp;
                            conv_layer.raw_input = sliced_raw;
                            conv_layer.tile_input_row_offset = Some(input_rows[0]);
                            conv_layer.tile_input_col_offset = Some(input_cols[0]);
                            conv_layer.tile_input_shape =
                                Some(tile.tile_input_shape.clone().unwrap_or_else(|| {
                                    vec![
                                        conv_layer.input_shape.get(0).copied().unwrap_or(1),
                                        channels,
                                        tile_h,
                                        tile_w,
                                    ]
                                }));
                            if let Some(shape) = conv_layer.tile_input_shape.as_ref() {
                                if shape.len() >= 4 {
                                    let expected =
                                        shape[1].saturating_mul(shape[2]).saturating_mul(shape[3]);
                                    if expected != conv_layer.input_fp.len() {
                                        println!(
                                        "[stage-tile-debug] 输入切片长度不匹配 layer={} expected={} actual={} shape={:?}",
                                        conv_layer.name, expected, conv_layer.input_fp.len(), shape
                                    );
                                    }
                                    debug_assert_eq!(
                                        expected,
                                        conv_layer.input_fp.len(),
                                        "tile input slice length mismatch for {}",
                                        conv_layer.name
                                    );
                                    if stage_tile_debug() {
                                        let preview_raw: Vec<_> =
                                            conv_layer.raw_input.iter().take(8).copied().collect();
                                        println!(
                                        "[stage-tile-debug] layer={} tile_input_shape={:?} row_offset={} col_offset={} fp_len={} raw_len={} raw_preview={:?}",
                                        conv_layer.name,
                                        shape,
                                        conv_layer.tile_input_row_offset.unwrap_or(0),
                                        conv_layer.tile_input_col_offset.unwrap_or(0),
                                        conv_layer.input_fp.len(),
                                        conv_layer.raw_input.len(),
                                        preview_raw,
                                    );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(im2col) = tile.im2col.as_ref() {
                let tile_out_h = conv_layer.output_shape.get(2).copied().unwrap_or(0);
                let tile_out_w = conv_layer.output_shape.get(3).copied().unwrap_or(0);
                let expected_cols = tile_out_h.saturating_mul(tile_out_w);
                let expected_rows = conv_layer
                    .input_shape
                    .get(1)
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(conv_layer.kernel.0)
                    .saturating_mul(conv_layer.kernel.1);
                let rows_match = expected_rows == im2col.rows;
                let cols_match = expected_cols == im2col.cols;
                if !rows_match || !cols_match {
                    println!(
                        "[stage-tile-debug] layer={} tile={} im2col 尺寸不匹配 rows expected={} actual={} cols expected={} actual={}",
                        conv_layer.name,
                        tile.tile_id.as_deref().unwrap_or("<unnamed>"),
                        expected_rows,
                        im2col.rows,
                        expected_cols,
                        im2col.cols
                    );
                    conv_layer.tile_im2col = None;
                } else {
                    conv_layer.tile_im2col = Some(im2col.clone());
                    if stage_tile_debug() {
                        println!(
                            "[stage-tile-debug] layer={} tile={} im2col rows={} cols={} (out_h={} out_w={})",
                            conv_layer.name,
                            tile.tile_id.as_deref().unwrap_or("<unnamed>"),
                            im2col.rows,
                            im2col.cols,
                            tile_out_h,
                            tile_out_w
                        );
                    }
                }
            } else {
                conv_layer.tile_im2col = None;
            }
        }

        if let Some(maxpool_layer) = self
            .maxpool_layers
            .iter_mut()
            .find(|layer| layer.name == layer_state.name)
        {
            // Tile stages operate on sliced inputs carried via stage `model_input`. The upstream
            // `source_layer` refers to a full tensor and will fail copy-link length checks.
            maxpool_layer.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());

            // 与 LayerState 保持一致（LayerState 已在 apply_tile_to_layer_state 中完成 input/output 裁剪）
            maxpool_layer.input_fp = layer_state.input_fp.clone();
            maxpool_layer.raw_input = layer_state.raw_input.clone();
            maxpool_layer.input_shape = layer_state.input_shape.clone();
            maxpool_layer.output_fp = layer_state.output_fp.clone();
            maxpool_layer.raw_output = layer_state.raw_output.clone();
            maxpool_layer.output_shape = layer_state.output_shape.clone();
            if !layer_state.selected_indices.is_empty() {
                maxpool_layer.selected_indices = layer_state.selected_indices.clone();
            }
            maxpool_layer.tile_output_row_offset = tile.row_range.map(|r| r[0]).unwrap_or(0);
            maxpool_layer.tile_output_col_offset = tile.col_range.map(|c| c[0]).unwrap_or(0);
            maxpool_layer.tile_input_row_offset = tile.input_row_offset.unwrap_or(0);
            maxpool_layer.tile_input_col_offset = tile.input_col_offset.unwrap_or(0);

            // tile 模式下，selected_indices 必须确保指向 output 对应的最大输入（使 select*gap=0 成立）。
            // witness 中的 selected_indices/输出切片可能来自旧数据或仅做了简单裁剪，这里强制重算以保证约束满足。
            let scale = self.quant_scale.max(1) as u64;
            let scale_fp = Fp::from(scale);
            let scale_inv = scale_fp
                .invert()
                .expect("quant_scale must be invertible in field");
            let quant_inputs = if !maxpool_layer.input_fp.is_empty() {
                quantize_fp_slice(&maxpool_layer.input_fp, scale)
            } else {
                maxpool_layer.raw_input.clone()
            };
            if let Some(recomputed) = recompute_maxpool_outputs(maxpool_layer, &quant_inputs) {
                maxpool_layer.raw_input = quant_inputs.clone();
                maxpool_layer.raw_output = recomputed.clone();
                maxpool_layer.input_fp = quant_inputs
                    .iter()
                    .map(|&value| int_to_fp(value) * scale_inv)
                    .collect();
                maxpool_layer.output_fp = recomputed
                    .iter()
                    .map(|&value| int_to_fp(value) * scale_inv)
                    .collect();
                if let Some(indices) = Self::recompute_maxpool_indices(maxpool_layer) {
                    maxpool_layer.selected_indices = indices;
                }
                layer_state.raw_input = maxpool_layer.raw_input.clone();
                layer_state.raw_output = maxpool_layer.raw_output.clone();
                layer_state.input_fp = maxpool_layer.input_fp.clone();
                layer_state.output_fp = maxpool_layer.output_fp.clone();
                layer_state.selected_indices = maxpool_layer.selected_indices.clone();
            }
        }

        if let Some(avgpool_layer) = self
            .avgpool_layers
            .iter_mut()
            .find(|layer| layer.name == layer_state.name)
        {
            // Same as MaxPool: tile inputs are slices, so link to model input anchor.
            avgpool_layer.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());

            avgpool_layer.input_fp = layer_state.input_fp.clone();
            avgpool_layer.raw_input = layer_state.raw_input.clone();
            avgpool_layer.input_shape = layer_state.input_shape.clone();
            avgpool_layer.output_fp = layer_state.output_fp.clone();
            avgpool_layer.raw_output = layer_state.raw_output.clone();
            avgpool_layer.output_shape = layer_state.output_shape.clone();
            avgpool_layer.tile_output_row_offset = tile.row_range.map(|r| r[0]).unwrap_or(0);
            avgpool_layer.tile_output_col_offset = tile.col_range.map(|c| c[0]).unwrap_or(0);
            avgpool_layer.tile_input_row_offset = tile.input_row_offset.unwrap_or(0);
            avgpool_layer.tile_input_col_offset = tile.input_col_offset.unwrap_or(0);

            // AvgPool tile 也强制按量化输入重算输出，确保后续量化/查表约束不受旧数据影响。
            let scale = self.quant_scale.max(1) as u64;
            let scale_fp = Fp::from(scale);
            let scale_inv = scale_fp
                .invert()
                .expect("quant_scale must be invertible in field");
            let quant_inputs = if !avgpool_layer.input_fp.is_empty() {
                quantize_fp_slice(&avgpool_layer.input_fp, scale)
            } else {
                avgpool_layer.raw_input.clone()
            };
            if let Some(recomputed) = recompute_avgpool_outputs(avgpool_layer, &quant_inputs) {
                avgpool_layer.raw_input = quant_inputs.clone();
                avgpool_layer.raw_output = recomputed.clone();
                avgpool_layer.input_fp = quant_inputs
                    .iter()
                    .map(|&value| int_to_fp(value) * scale_inv)
                    .collect();
                avgpool_layer.output_fp = recomputed
                    .iter()
                    .map(|&value| int_to_fp(value) * scale_inv)
                    .collect();
                layer_state.raw_input = avgpool_layer.raw_input.clone();
                layer_state.raw_output = avgpool_layer.raw_output.clone();
                layer_state.input_fp = avgpool_layer.input_fp.clone();
                layer_state.output_fp = avgpool_layer.output_fp.clone();
            }
        }
    }

    fn apply_patch_overlays(&mut self, overlays: &HashMap<String, PatchLayerOverlay>) {
        if overlays.is_empty() {
            return;
        }
        let quant_scale_inv = if self.quant_scale == 0 {
            None
        } else {
            Option::<Fp>::from(Fp::from(self.quant_scale).invert())
        };
        let convert_raw_to_fp = |raw: &[i64]| -> Option<Vec<Fp>> {
            quant_scale_inv.map(|inv| raw.iter().map(|&value| int_to_fp(value) * inv).collect())
        };

        for layer in &mut self.layers {
            if let Some(data) = overlays.get(&layer.name) {
                if !data.raw_input.is_empty() {
                    layer.raw_input.clone_from(&data.raw_input);
                    if let Some(values) = convert_raw_to_fp(&data.raw_input) {
                        layer.input_fp = values;
                    }
                }
                if !data.raw_output.is_empty() {
                    layer.raw_output.clone_from(&data.raw_output);
                    if let Some(values) = convert_raw_to_fp(&data.raw_output) {
                        layer.output_fp = values;
                    }
                }
                if !data.selected_indices.is_empty() {
                    layer.selected_indices.clone_from(&data.selected_indices);
                }
            }
        }

        for layer in &mut self.relu_layers {
            if let Some(data) = overlays.get(&layer.name) {
                if !data.raw_input.is_empty() {
                    layer.raw_input.clone_from(&data.raw_input);
                    if let Some(values) = convert_raw_to_fp(&data.raw_input) {
                        layer.input_fp = values;
                    }
                }
                if !data.raw_output.is_empty() {
                    layer.raw_output.clone_from(&data.raw_output);
                    if let Some(values) = convert_raw_to_fp(&data.raw_output) {
                        layer.output_fp = values;
                    }
                }
            }
        }

        for layer in &mut self.maxpool_layers {
            if let Some(data) = overlays.get(&layer.name) {
                if !data.raw_input.is_empty() {
                    layer.raw_input.clone_from(&data.raw_input);
                    if let Some(values) = convert_raw_to_fp(&data.raw_input) {
                        layer.input_fp = values;
                    }
                }
                if !data.raw_output.is_empty() {
                    layer.raw_output.clone_from(&data.raw_output);
                    if let Some(values) = convert_raw_to_fp(&data.raw_output) {
                        layer.output_fp = values;
                    }
                }
                if !data.selected_indices.is_empty() {
                    layer.selected_indices.clone_from(&data.selected_indices);
                }
            }
        }

        for layer in &mut self.avgpool_layers {
            if let Some(data) = overlays.get(&layer.name) {
                if !data.raw_input.is_empty() {
                    layer.raw_input.clone_from(&data.raw_input);
                    if let Some(values) = convert_raw_to_fp(&data.raw_input) {
                        layer.input_fp = values;
                    }
                }
                if !data.raw_output.is_empty() {
                    layer.raw_output.clone_from(&data.raw_output);
                    if let Some(values) = convert_raw_to_fp(&data.raw_output) {
                        layer.output_fp = values;
                    }
                }
            }
        }

        for boundary in &mut self.boundary_layers {
            if let Some(data) = overlays.get(&boundary.name) {
                if !data.raw_output.is_empty() {
                    boundary.output_fp = convert_raw_to_fp(&data.raw_output)
                        .unwrap_or_else(|| boundary.output_fp.clone());
                }
            }
        }
    }

    pub fn build_dependency_plan(&self) -> (HashMap<String, Vec<String>>, HashMap<String, usize>) {
        let graph = self.compute_dependency_graph();
        let mut consumer_counts: HashMap<String, usize> = HashMap::new();
        for name in graph.keys() {
            consumer_counts.entry(name.clone()).or_insert(0);
        }
        for deps in graph.values() {
            for dep in deps {
                *consumer_counts.entry(dep.clone()).or_insert(0) += 1;
            }
        }
        (graph, consumer_counts)
    }

    fn reconcile_layer_inputs(&mut self) -> Result<(), InferenceWitnessError> {
        let mut cache: HashMap<String, Vec<Fp>> = HashMap::new();
        cache.insert(MODEL_INPUT_ANCHOR.to_string(), self.model_input.clone());
        for boundary in &self.boundary_layers {
            cache.insert(boundary.name.clone(), boundary.output_fp.clone());
        }
        for layer in &self.layers {
            cache.insert(layer.name.clone(), layer.output_fp.clone());
        }
        // chunk_aliases 可能把 source_layer 映射为 alias 名称；这里把 base→alias 的值同步到 cache，
        // 确保后续 align_vec 能命中 alias key（避免“上游已刷新但下游仍使用旧 input_fp”）。
        if !self.alias_links.is_empty() {
            for (base, alias) in &self.alias_links {
                if let Some(values) = cache.get(base).cloned() {
                    cache.insert(alias.clone(), values);
                }
            }
        }

        // Stage-splitting safety: if the first layer in this stage depends on an upstream layer that
        // is not present in the current stage (and thus won't have cached AssignedCells for copy-link),
        // link it to MODEL_INPUT_ANCHOR instead. The stage-level hash chain is responsible for ensuring
        // that `model_input` matches the previous stage output when applicable.
        //
        // Without this, `enforce_source_poseidon_hash` may error with `Error::Synthesis` when a stage
        // starts at ReLU/Pool/Flatten/etc and its `source_layer` points outside of this stage.
        if let Some(first) = self.layers.first() {
            let first_name = first.name.clone();
            let first_type = first.layer_type.clone();
            let missing = |source: &Option<String>| -> bool {
                source
                    .as_ref()
                    .map(|name| !cache.contains_key(name.as_str()))
                    .unwrap_or(true)
            };
            match first_type.as_str() {
                "ReLU" => {
                    if let Some(data) = self.relu_layers.iter_mut().find(|l| l.name == first_name) {
                        if missing(&data.source_linear) {
                            data.source_linear = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "MaxPool" => {
                    if let Some(data) = self
                        .maxpool_layers
                        .iter_mut()
                        .find(|l| l.name == first_name)
                    {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "AvgPool" => {
                    if let Some(data) = self
                        .avgpool_layers
                        .iter_mut()
                        .find(|l| l.name == first_name)
                    {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "Flatten" | "Reshape" => {
                    if let Some(data) = self
                        .flatten_layers
                        .iter_mut()
                        .find(|l| l.name == first_name)
                    {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "Pad" => {
                    if let Some(data) = self
                        .padding_layers
                        .iter_mut()
                        .find(|l| l.name == first_name)
                    {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "Clip" => {
                    if let Some(data) = self.clip_layers.iter_mut().find(|l| l.name == first_name) {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "Softmax" => {
                    if let Some(data) = self
                        .softmax_layers
                        .iter_mut()
                        .find(|l| l.name == first_name)
                    {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                "Sigmoid" | "Tanh" | "GELU" => {
                    if let Some(data) = self
                        .activation_layers
                        .iter_mut()
                        .find(|l| l.name == first_name)
                    {
                        if missing(&data.source_layer) {
                            data.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        let debug_norm = stage_norm_debug();
        let stage_index = self.chunk.stage_index;
        if stage_pool_debug() && !self.maxpool_layers.is_empty() {
            println!(
                "[stage-pool-debug] stage={} entering reconcile maxpool_layers={} cache_keys={}",
                stage_index,
                self.maxpool_layers.len(),
                cache.len()
            );
        }
        let align_vec = |source: &Option<String>, target: &mut Vec<Fp>| {
            if let Some(name) = source {
                if let Some(values) = cache.get(name) {
                    if values.len() == target.len() {
                        target.clone_from(values);
                    }
                }
            }
        };

        for layer in &mut self.linear_layers {
            align_vec(&layer.source_layer, &mut layer.inputs);
        }
        for layer in &mut self.conv_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.norm_layers {
            if debug_norm && matches!(layer.kind, NormLayerKind::Instance) {
                println!(
                    "[stage-norm-debug] stage={} layer={} pre-refresh stats_locked={} prefer_quantized_stats={} mean_len={} var_len={} inv_std_len={} var_eps_len={} channels={} channel_size={} input_fp_len={}",
                    stage_index,
                    layer.name,
                    layer.stats_locked,
                    layer.prefer_quantized_stats,
                    layer.mean.len(),
                    layer.var.len(),
                    layer.inv_std.len(),
                    layer.var_eps.len(),
                    layer.channels,
                    layer.channel_size,
                    layer.input_fp.len()
                );
            }
            align_vec(&layer.source_layer, &mut layer.input_fp);
            let before_locked = layer.stats_locked;
            layer.refresh_dynamic_stats()?;
            if debug_norm && matches!(layer.kind, NormLayerKind::Instance) {
                println!(
                    "[stage-norm-debug] stage={} layer={} post-refresh stats_locked={} recomputed={} prefer_quantized_stats={} mean_len={} var_len={} inv_std_len={} var_eps_len={}",
                    stage_index,
                    layer.name,
                    layer.stats_locked,
                    (!before_locked && layer.stats_locked),
                    layer.prefer_quantized_stats,
                    layer.mean.len(),
                    layer.var.len(),
                    layer.inv_std.len(),
                    layer.var_eps.len()
                );
            }
            if debug_norm && matches!(layer.kind, NormLayerKind::Instance) && !layer.stats_locked {
                println!(
                    "[stage] norm {} 仍未锁定统计数据，阶段内将重新计算",
                    layer.name
                );
            }
            if debug_norm && layer.channel_size > 0 {
                let size_fp = Fp::from(layer.channel_size as u64);
                for channel in 0..layer.channels.min(4) {
                    let start = channel * layer.channel_size;
                    let end = start + layer.channel_size;
                    if end > layer.input_fp.len() || channel >= layer.mean.len() {
                        break;
                    }
                    let sum: Fp = layer.input_fp[start..end]
                        .iter()
                        .fold(Fp::zero(), |acc, &v| acc + v);
                    let expected = layer.mean[channel] * size_fp;
                    if sum != expected {
                        println!(
                            "[stage] norm {} ch{} sum!=mean*size (diff={:?})",
                            layer.name,
                            channel,
                            sum - expected
                        );
                        break;
                    }
                }
            }
        }
        for layer in &mut self.relu_layers {
            align_vec(&layer.source_linear, &mut layer.input_fp);
        }
        for layer in &mut self.softmax_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.clip_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.avgpool_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.maxpool_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.padding_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.split_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.activation_layers {
            align_vec(&layer.source_layer, &mut layer.input_fp);
        }
        for layer in &mut self.elementwise_layers {
            if let ElementwiseOperandKind::Layer(name) = &layer.lhs_kind {
                if let Some(values) = cache.get(name) {
                    if values.len() == layer.lhs_values.len() {
                        layer.lhs_values.clone_from(values);
                    }
                }
            }
            if let ElementwiseOperandKind::Layer(name) = &layer.rhs_kind {
                if let Some(values) = cache.get(name) {
                    if values.len() == layer.rhs_values.len() {
                        layer.rhs_values.clone_from(values);
                    }
                }
            }
        }
        if !self.relu_layers.is_empty() {
            self.refresh_relu_quantized_io();
        }
        // ReLU 量化同步会更新其 output_fp（并同步回 self.layers 中的 ReLU 状态），
        // 需要用更新后的输出再次对齐下游依赖该输出的层（Linear/Pool 等），
        // 否则会出现“上游 ReLU 输出已更新但下游仍使用旧 input_fp”导致 copy/permutation 失败。
        if !self.relu_layers.is_empty() {
            let mut refreshed_cache: HashMap<String, Vec<Fp>> = HashMap::new();
            refreshed_cache.insert(MODEL_INPUT_ANCHOR.to_string(), self.model_input.clone());
            for boundary in &self.boundary_layers {
                refreshed_cache.insert(boundary.name.clone(), boundary.output_fp.clone());
            }
            for layer in &self.layers {
                refreshed_cache.insert(layer.name.clone(), layer.output_fp.clone());
            }
            if !self.alias_links.is_empty() {
                for (base, alias) in &self.alias_links {
                    if let Some(values) = refreshed_cache.get(base).cloned() {
                        refreshed_cache.insert(alias.clone(), values);
                    }
                }
            }
            let align_after_relu = |source: &Option<String>, target: &mut Vec<Fp>| {
                if let Some(name) = source {
                    if let Some(values) = refreshed_cache.get(name) {
                        if values.len() == target.len() {
                            target.clone_from(values);
                        }
                    }
                }
            };
            for layer in &mut self.linear_layers {
                align_after_relu(&layer.source_layer, &mut layer.inputs);
            }
            for layer in &mut self.conv_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.softmax_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.clip_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.avgpool_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.maxpool_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.padding_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.split_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.activation_layers {
                align_after_relu(&layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.elementwise_layers {
                if let ElementwiseOperandKind::Layer(name) = &layer.lhs_kind {
                    if let Some(values) = refreshed_cache.get(name) {
                        if values.len() == layer.lhs_values.len() {
                            layer.lhs_values.clone_from(values);
                        }
                    }
                }
                if let ElementwiseOperandKind::Layer(name) = &layer.rhs_kind {
                    if let Some(values) = refreshed_cache.get(name) {
                        if values.len() == layer.rhs_values.len() {
                            layer.rhs_values.clone_from(values);
                        }
                    }
                }
            }
        }

        if !self.avgpool_layers.is_empty() {
            self.refresh_avgpool_quantized_io();
        }
        if !self.maxpool_layers.is_empty() {
            self.refresh_maxpool_quantized_io();
        }
        // AvgPool/MaxPool 的量化同步会更新其 output_fp，并同步回 self.layers。
        // 若阶段内存在依赖 Pool 输出的后续层（Conv/Linear/...），需要再次对齐它们的 input_fp，
        // 否则会出现“Pool 输出已刷新，但下游仍使用旧 input_fp”导致 copy/permutation 失败。
        if !self.avgpool_layers.is_empty() || !self.maxpool_layers.is_empty() {
            let mut refreshed_cache: HashMap<String, Vec<Fp>> = HashMap::new();
            refreshed_cache.insert(MODEL_INPUT_ANCHOR.to_string(), self.model_input.clone());
            for boundary in &self.boundary_layers {
                refreshed_cache.insert(boundary.name.clone(), boundary.output_fp.clone());
            }
            for layer in &self.layers {
                refreshed_cache.insert(layer.name.clone(), layer.output_fp.clone());
            }
            if !self.alias_links.is_empty() {
                for (base, alias) in &self.alias_links {
                    if let Some(values) = refreshed_cache.get(base).cloned() {
                        refreshed_cache.insert(alias.clone(), values);
                    }
                }
            }
            let align_after_pool = |cache: &HashMap<String, Vec<Fp>>,
                                    source: &Option<String>,
                                    target: &mut Vec<Fp>| {
                if let Some(name) = source {
                    if let Some(values) = cache.get(name) {
                        if values.len() == target.len() {
                            target.clone_from(values);
                        }
                    }
                }
            };
            for layer in &mut self.conv_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.norm_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.softmax_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.clip_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.avgpool_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.maxpool_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.padding_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.split_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.activation_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.input_fp);
            }
            for layer in &mut self.elementwise_layers {
                if let ElementwiseOperandKind::Layer(name) = &layer.lhs_kind {
                    if let Some(values) = refreshed_cache.get(name) {
                        if values.len() == layer.lhs_values.len() {
                            layer.lhs_values.clone_from(values);
                        }
                    }
                }
                if let ElementwiseOperandKind::Layer(name) = &layer.rhs_kind {
                    if let Some(values) = refreshed_cache.get(name) {
                        if values.len() == layer.rhs_values.len() {
                            layer.rhs_values.clone_from(values);
                        }
                    }
                }
            }
            // P1：Pool 输出刷新后，Flatten/Padding/Split/Concat 等“纯 copy/重排”层的输出也必须跟着刷新，
            // 否则下游 Linear 等会继续读取旧 flatten 输出，导致 copy/equality 失败（常见于 stage 合并时）。
            if !self.flatten_layers.is_empty() {
                for flatten in &mut self.flatten_layers {
                    let Some(source) = flatten.source_layer.as_ref() else {
                        continue;
                    };
                    let Some(source_values) = refreshed_cache.get(source).cloned() else {
                        continue;
                    };
                    if source_values.len() != flatten.input_fp.len()
                        || flatten.permutation.len() != flatten.input_fp.len()
                    {
                        continue;
                    }
                    flatten.input_fp = source_values;
                    let mut output_fp = Vec::with_capacity(flatten.permutation.len());
                    for &idx in &flatten.permutation {
                        let Some(v) = flatten.input_fp.get(idx) else {
                            return Err(InferenceWitnessError::InvalidLayerFormat {
                                layer: flatten.name.clone(),
                                reason: format!(
                                    "Flatten permutation index out of range: idx={} input_len={}",
                                    idx,
                                    flatten.input_fp.len()
                                ),
                            });
                        };
                        output_fp.push(*v);
                    }
                    flatten.output_fp = output_fp;

                    // 同步到对齐后的 LayerStateData（用于后续 cache 读取/阶段哈希/产物记录）。
                    if let Some(state) = self.layers.iter_mut().find(|l| l.name == flatten.name) {
                        state.input_fp.clone_from(&flatten.input_fp);
                        state.output_fp.clone_from(&flatten.output_fp);
                    }
                    refreshed_cache.insert(flatten.name.clone(), flatten.output_fp.clone());
                    if let Some(alias) = self.alias_links.get(&flatten.name).cloned() {
                        refreshed_cache.insert(alias, flatten.output_fp.clone());
                    }
                }
            }
            // 依赖于 Flatten/Padding/Split/Concat 输出的 Linear 输入需要在刷新后再对齐一次。
            for layer in &mut self.linear_layers {
                align_after_pool(&refreshed_cache, &layer.source_layer, &mut layer.inputs);
            }
            if stage_align_debug() {
                for layer in &self.maxpool_layers {
                    let sample: Vec<String> =
                        layer.output_fp.iter().take(8).map(fp_to_hex).collect();
                    println!(
                        "[stage-align-debug] stage={} maxpool={} out_len={} out_fp(sample8)={:?}",
                        self.chunk.stage_index,
                        layer.name,
                        layer.output_fp.len(),
                        sample
                    );
                }
                for layer in &self.conv_layers {
                    let Some(source) = layer.source_layer.as_ref() else {
                        continue;
                    };
                    let Some(source_values) = refreshed_cache.get(source) else {
                        println!(
                            "[stage-align-debug] stage={} conv={} source={} cache_miss input_len={}",
                            self.chunk.stage_index,
                            layer.name,
                            source,
                            layer.input_fp.len()
                        );
                        continue;
                    };
                    if source_values.len() != layer.input_fp.len() {
                        println!(
                            "[stage-align-debug] stage={} conv={} source={} len_mismatch input_len={} source_len={}",
                            self.chunk.stage_index,
                            layer.name,
                            source,
                            layer.input_fp.len(),
                            source_values.len()
                        );
                        continue;
                    }
                    let mismatches = layer
                        .input_fp
                        .iter()
                        .zip(source_values.iter())
                        .filter(|(a, b)| *a != *b)
                        .count();
                    let input_sample: Vec<String> =
                        layer.input_fp.iter().take(8).map(fp_to_hex).collect();
                    let source_sample: Vec<String> =
                        source_values.iter().take(8).map(fp_to_hex).collect();
                    println!(
                        "[stage-align-debug] stage={} conv={} source={} mismatches={}/{} input(sample8)={:?} source(sample8)={:?}",
                        self.chunk.stage_index,
                        layer.name,
                        source,
                        mismatches,
                        layer.input_fp.len(),
                        input_sample,
                        source_sample
                    );
                }
            }
        }
        Ok(())
    }

    fn refresh_relu_quantized_io(&mut self) {
        let scale = self.quant_scale.max(1) as u64;
        let scale_fp = Fp::from(scale);
        let scale_inv = scale_fp
            .invert()
            .expect("quant_scale must be invertible in field");
        let debug = stage_relu_debug();
        let stage_idx = self.chunk.stage_index;
        let mut relu_quant_map: HashMap<String, (Vec<i64>, Vec<i64>, Vec<Fp>)> = HashMap::new();
        for layer in &mut self.relu_layers {
            if layer.input_fp.len() != layer.output_fp.len()
                || layer.raw_input.len() != layer.input_fp.len()
                || layer.raw_output.len() != layer.output_fp.len()
            {
                if debug {
                    println!(
                        "[stage-relu-debug] stage={} layer={} 长度不一致: input_fp={} raw_input={} output_fp={} raw_output={}",
                        stage_idx,
                        layer.name,
                        layer.input_fp.len(),
                        layer.raw_input.len(),
                        layer.output_fp.len(),
                        layer.raw_output.len()
                    );
                }
            }
            let quant_inputs = quantize_fp_slice(&layer.input_fp, scale);
            let quant_outputs: Vec<i64> = quant_inputs
                .iter()
                .copied()
                .map(|value| value.max(0))
                .collect();
            let adjusted_output_fp: Vec<Fp> = quant_outputs
                .iter()
                .map(|&value| int_to_fp(value) * scale_inv)
                .collect();
            let changed = layer.raw_input != quant_inputs
                || layer.raw_output != quant_outputs
                || layer.output_fp != adjusted_output_fp;
            layer.raw_input = quant_inputs.clone();
            layer.raw_output = quant_outputs.clone();
            layer.output_fp = adjusted_output_fp.clone();
            if debug && changed {
                println!(
                    "[stage-relu-debug] stage={} layer={} 重新同步量化输入/输出 (len={})",
                    stage_idx,
                    layer.name,
                    layer.output_fp.len()
                );
            }
            relu_quant_map.insert(
                layer.name.clone(),
                (quant_inputs, quant_outputs, adjusted_output_fp),
            );
        }

        if relu_quant_map.is_empty() {
            return;
        }
        for state in &mut self.layers {
            if state.layer_type == "ReLU" {
                if let Some((inputs, outputs, outputs_fp)) = relu_quant_map.get(&state.name) {
                    state.raw_input = inputs.clone();
                    state.raw_output = outputs.clone();
                    state.output_fp = outputs_fp.clone();
                }
            }
        }
    }

    fn refresh_avgpool_quantized_io(&mut self) {
        let scale = self.quant_scale.max(1) as u64;
        let scale_fp = Fp::from(scale);
        let scale_inv = scale_fp
            .invert()
            .expect("quant_scale must be invertible in field");
        let debug = stage_pool_debug();
        let stage_idx = self.chunk.stage_index;
        let mut pool_sync_map: HashMap<String, (Vec<Fp>, Vec<Fp>, Vec<i64>, Vec<i64>)> =
            HashMap::new();
        for layer in &mut self.avgpool_layers {
            // 始终以 input_fp 为准（来自 source_layer 对齐后的值），再反推量化整数；
            // 避免 tile/patch 情况下 raw_input 与 input_fp 不一致导致 AvgPool/后续约束失败。
            let quant_inputs = if !layer.input_fp.is_empty() {
                quantize_fp_slice(&layer.input_fp, scale)
            } else {
                layer.raw_input.clone()
            };
            let quant_outputs = recompute_avgpool_outputs(layer, &quant_inputs)
                .unwrap_or_else(|| quantize_fp_slice(&layer.output_fp, scale));
            if debug {
                println!(
                    "[stage-pool-debug] stage={} AvgPool {} refresh io in_len={} out_len={}",
                    stage_idx,
                    layer.name,
                    quant_inputs.len(),
                    quant_outputs.len()
                );
            }
            layer.raw_input = quant_inputs.clone();
            layer.raw_output = quant_outputs.clone();
            layer.input_fp = quant_inputs
                .iter()
                .map(|&value| int_to_fp(value) * scale_inv)
                .collect();
            layer.output_fp = quant_outputs
                .iter()
                .map(|&value| int_to_fp(value) * scale_inv)
                .collect();
            pool_sync_map.insert(
                layer.name.clone(),
                (
                    layer.input_fp.clone(),
                    layer.output_fp.clone(),
                    layer.raw_input.clone(),
                    layer.raw_output.clone(),
                ),
            );
        }
        if pool_sync_map.is_empty() {
            return;
        }
        for state in &mut self.layers {
            if state.layer_type == "AvgPool" {
                if let Some((input_fp, output_fp, raw_input, raw_output)) =
                    pool_sync_map.get(&state.name)
                {
                    state.input_fp = input_fp.clone();
                    state.output_fp = output_fp.clone();
                    state.raw_input = raw_input.clone();
                    state.raw_output = raw_output.clone();
                }
            }
        }
    }

    fn refresh_maxpool_quantized_io(&mut self) {
        let scale = self.quant_scale.max(1) as u64;
        let scale_fp = Fp::from(scale);
        let scale_inv = scale_fp
            .invert()
            .expect("quant_scale must be invertible in field");
        let debug = stage_pool_debug();
        let stage_idx = self.chunk.stage_index;
        let mut pool_sync_map: HashMap<String, (Vec<Fp>, Vec<Fp>, Vec<i64>, Vec<i64>, Vec<usize>)> =
            HashMap::new();
        let prefer_patch_io = self.chunk.tile.is_some()
            || self.chunk.patch_index.is_some()
            || self.chunk.patch_row.is_some()
            || self.chunk.patch_col.is_some()
            || self
                .chunk
                .witness_name
                .as_deref()
                .map(|name| name.contains("patch"))
                .unwrap_or(false);
        if debug {
            println!(
                "[stage-pool-debug] stage={} prefer_patch_io={} tile={} patch_index={:?} patch_rc=({:?},{:?}) witness_name={:?} boundary_layers={:?}",
                stage_idx,
                prefer_patch_io,
                self.chunk.tile.as_ref().and_then(|tile| tile.layer_name.clone()).unwrap_or_default(),
                self.chunk.patch_index,
                self.chunk.patch_row,
                self.chunk.patch_col,
                self.chunk.witness_name,
                self.boundary_layers.iter().map(|b| b.name.clone()).collect::<Vec<_>>()
            );
        }
        for layer in &mut self.maxpool_layers {
            if debug {
                println!(
                    "[stage-pool-debug] stage={} layer={} refresh start input_fp_len={} output_fp_len={} windows={}",
                    stage_idx,
                    layer.name,
                    layer.input_fp.len(),
                    layer.output_fp.len(),
                    layer.selected_indices.len()
                );
            }
            let input_sample_len = layer.raw_input.len().min(8);
            let output_sample_len = layer.raw_output.len().min(8);
            let index_sample_len = layer.selected_indices.len().min(8);
            let (old_input_sample, old_output_sample, old_index_sample) = if debug {
                (
                    layer
                        .raw_input
                        .iter()
                        .take(input_sample_len)
                        .copied()
                        .collect::<Vec<_>>(),
                    layer
                        .raw_output
                        .iter()
                        .take(output_sample_len)
                        .copied()
                        .collect::<Vec<_>>(),
                    layer
                        .selected_indices
                        .iter()
                        .take(index_sample_len)
                        .copied()
                        .collect::<Vec<_>>(),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            // 即便处于 tile/patch stage，也优先用已对齐的 input_fp 反推整数输入；
            // raw_input 可能来自旧 witness/overlay，与 input_fp 不一致会导致 gap>=0 lookup 失败。
            let quant_inputs = if !layer.input_fp.is_empty() {
                quantize_fp_slice(&layer.input_fp, scale)
            } else {
                layer.raw_input.clone()
            };
            let quant_outputs = recompute_maxpool_outputs(layer, &quant_inputs)
                .unwrap_or_else(|| quantize_fp_slice(&layer.output_fp, scale));
            let inputs_changed =
                layer.raw_input.len() != quant_inputs.len() || layer.raw_input != quant_inputs;
            let outputs_changed =
                layer.raw_output.len() != quant_outputs.len() || layer.raw_output != quant_outputs;
            if debug && inputs_changed {
                println!(
                    "[stage-pool-debug] stage={} layer={} raw_input 重新量化 (len_in={} raw_in={})",
                    stage_idx,
                    layer.name,
                    layer.input_fp.len(),
                    layer.raw_input.len()
                );
            }
            if debug && outputs_changed {
                println!(
                    "[stage-pool-debug] stage={} layer={} raw_output 重新量化 (len_out={} raw_out={})",
                    stage_idx,
                    layer.name,
                    layer.output_fp.len(),
                    layer.raw_output.len()
                );
            }
            layer.raw_input = quant_inputs.clone();
            layer.raw_output = quant_outputs.clone();
            let adjusted_input_fp: Vec<Fp> = quant_inputs
                .iter()
                .map(|&value| int_to_fp(value) * scale_inv)
                .collect();
            let adjusted_output_fp: Vec<Fp> = quant_outputs
                .iter()
                .map(|&value| int_to_fp(value) * scale_inv)
                .collect();
            layer.input_fp = adjusted_input_fp;
            layer.output_fp = adjusted_output_fp;
            if debug {
                let new_input_sample = quant_inputs
                    .iter()
                    .take(input_sample_len)
                    .copied()
                    .collect::<Vec<_>>();
                let new_output_sample = quant_outputs
                    .iter()
                    .take(output_sample_len)
                    .copied()
                    .collect::<Vec<_>>();
                println!(
                    "[stage-pool-debug] stage={} layer={} raw_input sample before={:?} after={:?}",
                    stage_idx, layer.name, old_input_sample, new_input_sample
                );
                println!(
                    "[stage-pool-debug] stage={} layer={} raw_output sample before={:?} after={:?}",
                    stage_idx, layer.name, old_output_sample, new_output_sample
                );
            }
            if let Some(indices) = Self::recompute_maxpool_indices(layer) {
                if debug {
                    println!(
                        "[stage-pool-debug] stage={} layer={} recomputed selected_indices (sample {:?})",
                        stage_idx,
                        layer.name,
                        &indices[..indices.len().min(8)]
                    );
                    let new_index_sample = indices
                        .iter()
                        .take(index_sample_len)
                        .copied()
                        .collect::<Vec<_>>();
                    println!(
                        "[stage-pool-debug] stage={} layer={} selected_indices sample before={:?} after={:?}",
                        stage_idx,
                        layer.name,
                        old_index_sample,
                        new_index_sample
                    );
                }
                layer.selected_indices = indices.clone();
            } else {
                if debug {
                    println!(
                        "[stage-pool-debug] stage={} layer={} selected_indices 未重新计算，沿用现值",
                        stage_idx, layer.name
                    );
                }
            }
            pool_sync_map.insert(
                layer.name.clone(),
                (
                    layer.input_fp.clone(),
                    layer.output_fp.clone(),
                    layer.raw_input.clone(),
                    layer.raw_output.clone(),
                    layer.selected_indices.clone(),
                ),
            );
        }

        if pool_sync_map.is_empty() {
            return;
        }
        for state in &mut self.layers {
            if state.layer_type == "MaxPool" {
                if let Some((input_fp, output_fp, raw_input, raw_output, indices)) =
                    pool_sync_map.get(&state.name)
                {
                    state.input_fp = input_fp.clone();
                    state.output_fp = output_fp.clone();
                    state.raw_input = raw_input.clone();
                    state.raw_output = raw_output.clone();
                    state.selected_indices = indices.clone();
                    // MaxPool 在加载 witness 时会预生成 tile_outputs；这里同步重算，避免 tile stage 仍使用旧的 raw_output/indices。
                    state.tile_outputs = synthesize_maxpool_tiles(&state, pool_tile_row_limit());
                    if debug {
                        println!(
                            "[stage-pool-debug] stage={} layer_state={} 同步完成 raw_input_len={} raw_output_len={} indices_len={}",
                            stage_idx,
                            state.name,
                            state.raw_input.len(),
                            state.raw_output.len(),
                            state.selected_indices.len()
                        );
                    }
                }
            }
        }
    }

    fn recompute_maxpool_indices(layer: &MaxPoolLayerData) -> Option<Vec<usize>> {
        if layer.input_shape.len() < 4 || layer.output_shape.len() < 4 {
            return None;
        }
        let in_h = *layer.input_shape.get(2)?;
        let in_w = *layer.input_shape.get(3)?;
        let out_channels = *layer.output_shape.get(1)?;
        let out_h = *layer.output_shape.get(2)?;
        let out_w = *layer.output_shape.get(3)?;
        let kernel_h = layer.kernel.0.max(1);
        let kernel_w = layer.kernel.1.max(1);
        let stride_h = layer.stride.0.max(1);
        let stride_w = layer.stride.1.max(1);
        let out_row_offset = layer.tile_output_row_offset;
        let out_col_offset = layer.tile_output_col_offset;
        let in_row_offset = layer.tile_input_row_offset;
        let in_col_offset = layer.tile_input_col_offset;
        let mut indices = Vec::with_capacity(out_channels * out_h * out_w);
        for c in 0..out_channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let out_index = ((c * out_h) + oh) * out_w + ow;
                    let expected_raw = layer.raw_output.get(out_index).copied().unwrap_or(0);
                    let mut best_idx = 0usize;
                    let mut best_val = i64::MIN;
                    let mut candidate_idx: Option<usize> = None;
                    let global_oh = out_row_offset.saturating_add(oh);
                    let global_ow = out_col_offset.saturating_add(ow);
                    for local_idx in 0..(kernel_h * kernel_w) {
                        let kh = local_idx / kernel_w;
                        let kw = local_idx % kernel_w;
                        let ih_global = global_oh.saturating_mul(stride_h).saturating_add(kh);
                        let iw_global = global_ow.saturating_mul(stride_w).saturating_add(kw);
                        let ih_local = ih_global as isize - in_row_offset as isize;
                        let iw_local = iw_global as isize - in_col_offset as isize;
                        let raw_val = if ih_local >= 0
                            && iw_local >= 0
                            && (ih_local as usize) < in_h
                            && (iw_local as usize) < in_w
                        {
                            let input_idx =
                                ((c * in_h + ih_local as usize) * in_w) + iw_local as usize;
                            layer.raw_input.get(input_idx).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        if raw_val > best_val {
                            best_val = raw_val;
                            best_idx = local_idx;
                        }
                        if candidate_idx.is_none() && raw_val == expected_raw {
                            candidate_idx = Some(local_idx);
                        }
                    }
                    let chosen = candidate_idx.unwrap_or(best_idx);
                    indices.push(chosen);
                }
            }
        }
        Some(indices)
    }

    pub fn override_stage_input(
        &mut self,
        previous_output: &[Fp],
    ) -> Result<bool, InferenceWitnessError> {
        if self.layers.is_empty() {
            return Ok(false);
        }
        // StageSpec 可能会让某些“无输入”的节点（例如 Constant）出现在阶段开头。
        // 这时应当覆盖该阶段里第一个真正消费上游输出的层（即 input_fp 非空的层），
        // 否则 stage chaining 会使用空输入导致哈希不一致。
        let (target_idx, expected_len) = self
            .layers
            .iter()
            .enumerate()
            .find_map(|(idx, layer)| {
                if layer.input_fp.is_empty() {
                    None
                } else {
                    Some((idx, layer.input_fp.len()))
                }
            })
            .unwrap_or((0usize, 0usize));
        let first = self
            .layers
            .get_mut(target_idx)
            .expect("target_idx within bounds");
        println!(
            "[stage-chain-debug] stage={} attempting override (len={})",
            self.chunk.stage_index,
            previous_output.len()
        );
        if expected_len != previous_output.len() || previous_output.is_empty() {
            if stage_chain_debug() {
                println!(
                    "[stage-chain-debug] stage={} override skipped (expected_len={} actual_len={})",
                    self.chunk.stage_index,
                    expected_len,
                    previous_output.len()
                );
            }
            return Ok(false);
        }
        // 已经一致则无需覆盖；避免无意义地改写 raw_input/output 导致后续阶段约束失败。
        if first.input_fp == previous_output {
            if stage_chain_debug() {
                println!(
                    "[stage-chain-debug] stage={} override skipped (inputs already match)",
                    self.chunk.stage_index
                );
            }
            return Ok(false);
        }
        let scale = self.quant_scale.max(1) as u64;
        let quantized = quantize_fp_slice(previous_output, scale);
        first.input_fp = previous_output.to_vec();
        first.raw_input = quantized.clone();
        self.model_input = previous_output.to_vec();

        // 若阶段以 Linear/Conv 等“强 copy-link”层开头，上游通常来自 boundary（上一阶段末尾）。
        // 在 stage chaining 覆盖输入后，必须让该层从 MODEL_INPUT_ANCHOR 取值，
        // 否则 reconcile 可能会把输入再次对齐回 boundary 的旧值，导致覆盖无效/哈希链不一致。
        match first.layer_type.as_str() {
            "Linear" => {
                if let Some(linear) = self.linear_layers.iter_mut().find(|l| l.name == first.name) {
                    linear.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    linear.inputs = first.input_fp.clone();
                    linear.raw_input = first.raw_input.clone();
                }
            }
            "Conv2d" => {
                if let Some(conv) = self.conv_layers.iter_mut().find(|l| l.name == first.name) {
                    conv.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    conv.input_fp = first.input_fp.clone();
                    conv.raw_input = first.raw_input.clone();
                }
            }
            "ReLU" => {
                if let Some(relu) = self.relu_layers.iter_mut().find(|l| l.name == first.name) {
                    relu.source_linear = Some(MODEL_INPUT_ANCHOR.to_string());
                    relu.input_fp = first.input_fp.clone();
                    relu.raw_input = first.raw_input.clone();
                }
            }
            "MaxPool" => {
                if let Some(pool) = self
                    .maxpool_layers
                    .iter_mut()
                    .find(|l| l.name == first.name)
                {
                    pool.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    pool.input_fp = first.input_fp.clone();
                    pool.raw_input = first.raw_input.clone();
                }
            }
            "AvgPool" => {
                if let Some(pool) = self
                    .avgpool_layers
                    .iter_mut()
                    .find(|l| l.name == first.name)
                {
                    pool.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    pool.input_fp = first.input_fp.clone();
                    pool.raw_input = first.raw_input.clone();
                }
            }
            "Flatten" | "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" => {
                if let Some(flatten) = self
                    .flatten_layers
                    .iter_mut()
                    .find(|l| l.name == first.name)
                {
                    flatten.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    flatten.input_fp = first.input_fp.clone();
                }
            }
            "Pad" => {
                if let Some(pad) = self
                    .padding_layers
                    .iter_mut()
                    .find(|l| l.name == first.name)
                {
                    pad.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    pad.input_fp = first.input_fp.clone();
                }
            }
            "Clip" => {
                if let Some(clip) = self.clip_layers.iter_mut().find(|l| l.name == first.name) {
                    clip.source_layer = Some(MODEL_INPUT_ANCHOR.to_string());
                    clip.input_fp = first.input_fp.clone();
                    clip.raw_input = first.raw_input.clone();
                }
            }
            _ => {}
        }

        // Flatten/Reshape 在部分 witness 中是量化 passthrough（fp 即整数）；若 stage 输入被覆盖，
        // 需要同步更新 flatten 的输出，否则下游 Linear/Activation 的约束会基于旧输出失败。
        if matches!(first.layer_type.as_str(), "Flatten" | "Reshape") {
            if let Some(flatten) = self
                .flatten_layers
                .iter_mut()
                .find(|layer| layer.name == first.name)
            {
                flatten.input_fp = first.input_fp.clone();
                let mut out_fp = Vec::with_capacity(flatten.permutation.len());
                for &src_idx in &flatten.permutation {
                    out_fp.push(*flatten.input_fp.get(src_idx).unwrap_or(&Fp::zero()));
                }
                flatten.output_fp = out_fp.clone();
                first.output_fp = out_fp;

                let mut out_raw = Vec::with_capacity(flatten.permutation.len());
                for &src_idx in &flatten.permutation {
                    out_raw.push(*quantized.get(src_idx).unwrap_or(&0));
                }
                first.raw_output = out_raw;
            } else {
                // 缺少 FlattenLayerData 时的保守兜底：按 identity 更新（多数 flatten permutation 为 0..N）
                first.output_fp = first.input_fp.clone();
                first.raw_output = quantized.clone();
            }
        }
        self.reconcile_layer_inputs()?;
        self.refresh_stage_io_from_layers();
        if stage_chain_debug() {
            println!(
                "[stage-chain-debug] stage={} override applied (len={})",
                self.chunk.stage_index,
                self.model_input.len()
            );
        }
        Ok(true)
    }

    pub fn recompute_sequential_io_after_input_override(
        &mut self,
    ) -> Result<(), InferenceWitnessError> {
        if self.layers.is_empty() {
            return Ok(());
        }
        let quant_scale = self.quant_scale.max(1) as u64;
        let scale_fp = Fp::from(quant_scale);
        let scale_inv = Option::<Fp>::from(scale_fp.invert()).ok_or_else(|| {
            InferenceWitnessError::InvalidLayerFormat {
                layer: "__quant_scale__".to_string(),
                reason: format!("quant_scale 不可逆: {quant_scale}"),
            }
        })?;
        let weight_scale = weight_scale_from_env().max(1) as u64;
        let denom = weight_scale as i128;
        let denom_abs = denom.abs().max(1);
        let quant_scale_i128 = quant_scale as i128;

        let conv_integer_mode = env::var("PROXYZK_CONV_INTEGER_MODE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(true);

        let mut current_fp = self.model_input.clone();
        let mut current_raw = quantize_fp_slice(&current_fp, quant_scale);

        for idx in 0..self.layers.len() {
            let layer_name = self.layers[idx].name.clone();
            let layer_type = self.layers[idx].layer_type.clone();

            if !self.layers[idx].input_fp.is_empty()
                && self.layers[idx].input_fp.len() == current_fp.len()
            {
                self.layers[idx].input_fp.clone_from(&current_fp);
                self.layers[idx].raw_input.clone_from(&current_raw);
            }

            match layer_type.as_str() {
                "Linear" => {
                    let Some(linear) = self.linear_layers.iter_mut().find(|l| l.name == layer_name)
                    else {
                        return Err(InferenceWitnessError::InvalidLayerFormat {
                            layer: layer_name,
                            reason: "缺少 LinearLayerData".to_string(),
                        });
                    };
                    if current_fp.len() != linear.in_dim {
                        return Err(InferenceWitnessError::DimMismatch {
                            name: format!("{}::linear_inputs", linear.name),
                            expected: linear.in_dim,
                            actual: current_fp.len(),
                        });
                    }
                    linear.inputs.clone_from(&current_fp);
                    linear.raw_input.clone_from(&current_raw);

                    let mut raw_out = vec![0i64; linear.out_dim];
                    let mut out_fp = vec![Fp::zero(); linear.out_dim];
                    if conv_integer_mode {
                        for out_idx in 0..linear.out_dim {
                            let bias_val =
                                linear.bias.get(out_idx).copied().unwrap_or_else(Fp::zero);
                            let bias_scaled = fp_to_scaled_i128(bias_val, weight_scale)
                                .ok_or_else(|| InferenceWitnessError::InvalidLayerFormat {
                                    layer: linear.name.clone(),
                                    reason: "bias 超出 i128 范围".to_string(),
                                })?;
                            let mut acc_scaled: i128 = 0;
                            for in_idx in 0..linear.in_dim {
                                let weight_index =
                                    out_idx.saturating_mul(linear.in_dim).saturating_add(in_idx);
                                let w = linear
                                    .weights
                                    .get(weight_index)
                                    .copied()
                                    .unwrap_or_else(Fp::zero);
                                let w_scaled =
                                    fp_to_scaled_i128(w, weight_scale).ok_or_else(|| {
                                        InferenceWitnessError::InvalidLayerFormat {
                                            layer: linear.name.clone(),
                                            reason: "weight 超出 i128 范围".to_string(),
                                        }
                                    })?;
                                acc_scaled += current_raw[in_idx] as i128 * w_scaled;
                            }
                            let numerator = acc_scaled + bias_scaled * quant_scale_i128;
                            let mut q = numerator / denom;
                            let rem = numerator % denom;
                            if rem != 0 {
                                let double_rem = rem.abs() * 2;
                                if double_rem >= denom_abs {
                                    q += rem.signum();
                                }
                            }
                            let q_i64 = clamp_i128_to_i64(q);
                            raw_out[out_idx] = q_i64;
                            out_fp[out_idx] = int_to_fp(q_i64) * scale_inv;
                        }
                    } else {
                        // float mode：保持 witness（避免额外近似误差）。
                        raw_out.clone_from(&linear.raw_output);
                        out_fp.clone_from(&linear.outputs);
                    }

                    linear.raw_output.clone_from(&raw_out);
                    linear.outputs.clone_from(&out_fp);
                    self.layers[idx].raw_output.clone_from(&raw_out);
                    self.layers[idx].output_fp.clone_from(&out_fp);
                    current_raw = raw_out;
                    current_fp = out_fp;
                }
                "ReLU" => {
                    let Some(relu) = self.relu_layers.iter_mut().find(|l| l.name == layer_name)
                    else {
                        return Err(InferenceWitnessError::InvalidLayerFormat {
                            layer: layer_name,
                            reason: "缺少 ReluLayerData".to_string(),
                        });
                    };
                    relu.input_fp.clone_from(&current_fp);
                    relu.raw_input.clone_from(&current_raw);
                    let raw_out: Vec<i64> = current_raw.iter().copied().map(|v| v.max(0)).collect();
                    let out_fp: Vec<Fp> =
                        raw_out.iter().map(|&v| int_to_fp(v) * scale_inv).collect();
                    relu.raw_output.clone_from(&raw_out);
                    relu.output_fp.clone_from(&out_fp);
                    self.layers[idx].raw_output.clone_from(&raw_out);
                    self.layers[idx].output_fp.clone_from(&out_fp);
                    current_raw = raw_out;
                    current_fp = out_fp;
                }
                "Flatten" | "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" => {
                    let Some(flatten) = self
                        .flatten_layers
                        .iter_mut()
                        .find(|l| l.name == layer_name)
                    else {
                        return Err(InferenceWitnessError::InvalidLayerFormat {
                            layer: layer_name,
                            reason: "缺少 FlattenLayerData".to_string(),
                        });
                    };
                    if flatten.permutation.len() != current_fp.len() {
                        return Err(InferenceWitnessError::InvalidLayerFormat {
                            layer: flatten.name.clone(),
                            reason: format!(
                                "Flatten permutation 长度不匹配: perm={} input={}",
                                flatten.permutation.len(),
                                current_fp.len()
                            ),
                        });
                    }
                    flatten.input_fp.clone_from(&current_fp);
                    let mut out_fp = Vec::with_capacity(flatten.permutation.len());
                    let mut out_raw = Vec::with_capacity(flatten.permutation.len());
                    for &src_idx in &flatten.permutation {
                        let Some(v) = current_fp.get(src_idx).copied() else {
                            return Err(InferenceWitnessError::InvalidLayerFormat {
                                layer: flatten.name.clone(),
                                reason: format!("Flatten permutation index 越界: idx={src_idx}"),
                            });
                        };
                        out_fp.push(v);
                        out_raw.push(*current_raw.get(src_idx).unwrap_or(&0));
                    }
                    flatten.output_fp.clone_from(&out_fp);
                    self.layers[idx].raw_output.clone_from(&out_raw);
                    self.layers[idx].output_fp.clone_from(&out_fp);
                    current_raw = out_raw;
                    current_fp = out_fp;
                }
                other => {
                    return Err(InferenceWitnessError::InvalidLayerFormat {
                        layer: layer_name,
                        reason: format!(
                            "阶段输入覆盖后需要重算，但暂不支持顺序重算该层类型: {other}"
                        ),
                    });
                }
            }
        }

        self.model_output = current_fp;
        self.refresh_stage_io_from_layers();
        Ok(())
    }

    fn refresh_stage_io_from_layers(&mut self) {
        let typed_input = |this: &StageWitness, name: &str, layer_type: &str| -> Option<Vec<Fp>> {
            match layer_type {
                "Linear" => this
                    .linear_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.inputs.clone()),
                "Conv2d" => this
                    .conv_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Norm" => this
                    .norm_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "ReLU" => this
                    .relu_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Softmax" => this
                    .softmax_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Clip" => this
                    .clip_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "AvgPool" => this
                    .avgpool_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "MaxPool" => this
                    .maxpool_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Flatten" | "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" => this
                    .flatten_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Pad" => this
                    .padding_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Split" => this
                    .split_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                "Sigmoid" | "Tanh" | "GELU" => this
                    .activation_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.input_fp.clone()),
                _ => None,
            }
        };

        let typed_output = |this: &StageWitness, name: &str, layer_type: &str| -> Option<Vec<Fp>> {
            match layer_type {
                "Linear" => this
                    .linear_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.outputs.clone()),
                "Conv2d" => this
                    .conv_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Norm" => this
                    .norm_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "ReLU" => this
                    .relu_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Softmax" => this
                    .softmax_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Clip" => this
                    .clip_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "AvgPool" => this
                    .avgpool_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "MaxPool" => this
                    .maxpool_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Flatten" | "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" => this
                    .flatten_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Pad" => this
                    .padding_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Split" => this
                    .split_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Concat" => this
                    .concat_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Constant" => this
                    .constant_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                "Sigmoid" | "Tanh" | "GELU" => this
                    .activation_layers
                    .iter()
                    .find(|l| l.name == name)
                    .map(|l| l.output_fp.clone()),
                _ => None,
            }
        };

        // model_input：跳过 Constant 之类“与前一阶段无关”的输入（避免 staged chaining 误绑定到 shape 常量）。
        let mut fallback_input: Option<Vec<Fp>> = None;
        for state in &self.layers {
            let is_constant = state.layer_type.eq_ignore_ascii_case("Constant");
            let candidate = if !state.input_fp.is_empty() {
                Some(state.input_fp.clone())
            } else {
                typed_input(self, &state.name, &state.layer_type).filter(|v| !v.is_empty())
            };
            let Some(values) = candidate else { continue };
            if is_constant {
                if fallback_input.is_none() {
                    fallback_input = Some(values);
                }
                continue;
            }
            self.model_input = values;
            fallback_input = None;
            break;
        }
        if self.model_input.is_empty() {
            if let Some(values) = fallback_input {
                self.model_input = values;
            }
        }

        // model_output：优先选择非 Constant 输出（否则 StageSpec 切在 Constant 上会导致输出哈希链断裂）。
        let mut fallback_output: Option<Vec<Fp>> = None;
        for state in self.layers.iter().rev() {
            let is_constant = state.layer_type.eq_ignore_ascii_case("Constant");
            let candidate = if !state.output_fp.is_empty() {
                Some(state.output_fp.clone())
            } else {
                typed_output(self, &state.name, &state.layer_type).filter(|v| !v.is_empty())
            };
            let Some(values) = candidate else { continue };
            if is_constant {
                if fallback_output.is_none() {
                    fallback_output = Some(values);
                }
                continue;
            }
            self.model_output = values;
            fallback_output = None;
            break;
        }
        if self.model_output.is_empty() {
            if let Some(values) = fallback_output {
                self.model_output = values;
            }
        }
    }

    fn compute_dependency_graph(&self) -> HashMap<String, Vec<String>> {
        let mut graph: HashMap<String, Vec<String>> = HashMap::new();
        graph.insert(MODEL_INPUT_ANCHOR.to_string(), Vec::new());
        let linear_index = build_name_index(&self.linear_layers, |layer| layer.name.as_str());
        let conv_index = build_name_index(&self.conv_layers, |layer| layer.name.as_str());
        let norm_index = build_name_index(&self.norm_layers, |layer| layer.name.as_str());
        let relu_index = build_name_index(&self.relu_layers, |layer| layer.name.as_str());
        let softmax_index = build_name_index(&self.softmax_layers, |layer| layer.name.as_str());
        let elementwise_index =
            build_name_index(&self.elementwise_layers, |layer| layer.name.as_str());
        let maxpool_index = build_name_index(&self.maxpool_layers, |layer| layer.name.as_str());
        let avgpool_index = build_name_index(&self.avgpool_layers, |layer| layer.name.as_str());
        let clip_index = build_name_index(&self.clip_layers, |layer| layer.name.as_str());
        let padding_index = build_name_index(&self.padding_layers, |layer| layer.name.as_str());
        let flatten_index = build_name_index(&self.flatten_layers, |layer| layer.name.as_str());
        let concat_index = build_name_index(&self.concat_layers, |layer| layer.name.as_str());
        let split_index = build_name_index(&self.split_layers, |layer| layer.name.as_str());
        let activation_index =
            build_name_index(&self.activation_layers, |layer| layer.name.as_str());
        let constant_index = build_name_index(&self.constant_layers, |layer| layer.name.as_str());
        let passthrough_index =
            build_name_index(&self.passthrough_layers, |layer| layer.name.as_str());

        for layer in &self.layers {
            let deps = match layer.layer_type.as_str() {
                "Linear" => single_source(&linear_index, &self.linear_layers, &layer.name, |l| {
                    l.source_layer.clone()
                }),
                "Conv2d" => single_source(&conv_index, &self.conv_layers, &layer.name, |l| {
                    l.source_layer.clone()
                }),
                "BatchNorm" | "InstanceNorm" => {
                    single_source(&norm_index, &self.norm_layers, &layer.name, |l| {
                        l.source_layer.clone()
                    })
                }
                "ReLU" => single_source(&relu_index, &self.relu_layers, &layer.name, |l| {
                    l.source_linear.clone()
                }),
                "Softmax" => {
                    single_source(&softmax_index, &self.softmax_layers, &layer.name, |l| {
                        l.source_layer.clone()
                    })
                }
                "Add" | "Sub" | "Mul" | "Div" => {
                    if let Some(idx) = elementwise_index.get(&layer.name) {
                        if let Some(data) = self.elementwise_layers.get(*idx) {
                            let mut deps = Vec::new();
                            if let ElementwiseOperandKind::Layer(lhs) = &data.lhs_kind {
                                deps.push(lhs.clone());
                            }
                            if let ElementwiseOperandKind::Layer(rhs) = &data.rhs_kind {
                                deps.push(rhs.clone());
                            }
                            deps
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    }
                }
                "MaxPool" => {
                    single_source(&maxpool_index, &self.maxpool_layers, &layer.name, |l| {
                        l.source_layer.clone()
                    })
                }
                "Clip" => single_source(&clip_index, &self.clip_layers, &layer.name, |l| {
                    l.source_layer.clone()
                }),
                "Sigmoid" | "Tanh" | "GELU" => single_source(
                    &activation_index,
                    &self.activation_layers,
                    &layer.name,
                    |l| l.source_layer.clone(),
                ),
                "AvgPool" => {
                    single_source(&avgpool_index, &self.avgpool_layers, &layer.name, |l| {
                        l.source_layer.clone()
                    })
                }
                "Flatten" | "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" => {
                    single_source(&flatten_index, &self.flatten_layers, &layer.name, |l| {
                        l.source_layer.clone()
                    })
                }
                "Pad" => single_source(&padding_index, &self.padding_layers, &layer.name, |l| {
                    l.source_layer.clone()
                }),
                "Concat" => {
                    multi_source(&concat_index, &self.concat_layers, &layer.name, |layer| {
                        layer
                            .segments
                            .iter()
                            .map(|segment| segment.source_layer.clone())
                            .collect()
                    })
                }
                "Split" => single_source(&split_index, &self.split_layers, &layer.name, |l| {
                    l.source_layer.clone()
                }),
                "Constant" => {
                    if constant_index.contains_key(&layer.name) {
                        Vec::new()
                    } else {
                        Vec::new()
                    }
                }
                _ => single_source(
                    &passthrough_index,
                    &self.passthrough_layers,
                    &layer.name,
                    |l| l.source_layer.clone(),
                ),
            };
            graph.insert(layer.name.clone(), deps);
        }

        let mut extra_nodes: HashSet<String> = HashSet::new();
        for deps in graph.values() {
            for dep in deps {
                if dep == MODEL_INPUT_ANCHOR {
                    continue;
                }
                if !graph.contains_key(dep) {
                    extra_nodes.insert(dep.clone());
                }
            }
        }
        for node in extra_nodes {
            graph.entry(node).or_insert_with(Vec::new);
        }

        graph
    }
}

fn apply_tile_to_layer_state(layer: &mut LayerStateData, tile: &LayerTileData) {
    // 若提供了 tile 输入切片信息，则同步裁剪 input_fp 与 input_shape
    if let (Some(row_off), Some(col_off), Some(t_shape)) = (
        tile.input_row_offset,
        tile.input_col_offset,
        tile.tile_input_shape.as_ref(),
    ) {
        if t_shape.len() >= 4 && !layer.input_fp.is_empty() && layer.input_shape.len() >= 4 {
            let batch = t_shape[0].max(1);
            let channels = t_shape[1].max(1);
            let tile_h = t_shape[2];
            let tile_w = t_shape[3];
            if tile_h > 0 && tile_w > 0 {
                // 输入张量原始尺寸
                let in_h = layer.input_shape.get(2).copied().unwrap_or(0);
                let in_w = layer.input_shape.get(3).copied().unwrap_or(0);
                // 目标切片范围（行/列均已在 synthesize_tile_output 中裁剪过）
                let row_slice = [row_off, (row_off + tile_h).min(in_h)];
                let col_slice = [col_off, (col_off + tile_w).min(in_w)];
                // 更新 input_fp
                layer.input_fp = slice_nchw_fp(
                    &layer.input_fp,
                    batch,
                    channels,
                    in_h,
                    in_w,
                    row_slice,
                    col_slice,
                );
                // 更新 input_shape 与 output_shape 以反映当前 tile 大小
                layer.input_shape = vec![batch, channels, tile_h, tile_w];
                if layer.output_shape.len() >= 4 {
                    layer.output_shape[0] = batch;
                    layer.output_shape[1] = channels;
                }
            }
        }
    }

    if !tile.output_fp.is_empty() {
        layer.output_fp = tile.output_fp.clone();
    }
    if !tile.raw_output.is_empty() {
        layer.raw_output = tile.raw_output.clone();
    }
    if !tile.raw_input.is_empty() {
        layer.raw_input = tile.raw_input.clone();
    }
    if !tile.selected_indices.is_empty() {
        layer.selected_indices = tile.selected_indices.clone();
    }
    if !tile.tile_shape.is_empty() {
        layer.output_shape = tile.tile_shape.clone();
    } else if let (Some(rows), Some(cols)) = (tile.row_range, tile.col_range) {
        if layer.output_shape.len() >= 4 {
            let mut shape = layer.output_shape.clone();
            shape[2] = rows[1].saturating_sub(rows[0]);
            shape[3] = cols[1].saturating_sub(cols[0]);
            layer.output_shape = shape;
        }
    }
    layer.tile_outputs = vec![tile.clone()];
}

fn clamp_slice_range(mut slice: [usize; 2], limit: usize) -> Option<[usize; 2]> {
    if limit == 0 {
        return None;
    }
    if slice[0] >= limit {
        slice[0] = limit - 1;
    }
    slice[1] = slice[1].min(limit);
    slice[0] = slice[0].min(slice[1]);
    if slice[0] >= slice[1] {
        return None;
    }
    Some(slice)
}

fn slice_nchw_fp(
    values: &[Fp],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    row_slice: [usize; 2],
    col_slice: [usize; 2],
) -> Vec<Fp> {
    if values.is_empty() {
        return Vec::new();
    }
    let row_len = row_slice[1].saturating_sub(row_slice[0]);
    let col_len = col_slice[1].saturating_sub(col_slice[0]);
    if row_len == 0 || col_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(batch * channels * row_len * col_len);
    for b in 0..batch {
        for c in 0..channels {
            for r in row_slice[0]..row_slice[1] {
                for cc in col_slice[0]..col_slice[1] {
                    let idx = (((b * channels + c) * height + r) * width).saturating_add(cc);
                    if let Some(value) = values.get(idx) {
                        out.push(*value);
                    }
                }
            }
        }
    }
    out
}

fn slice_nchw_i64(
    values: &[i64],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    row_slice: [usize; 2],
    col_slice: [usize; 2],
) -> Vec<i64> {
    if values.is_empty() {
        return Vec::new();
    }
    let row_len = row_slice[1].saturating_sub(row_slice[0]);
    let col_len = col_slice[1].saturating_sub(col_slice[0]);
    if row_len == 0 || col_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(batch * channels * row_len * col_len);
    for b in 0..batch {
        for c in 0..channels {
            for r in row_slice[0]..row_slice[1] {
                for cc in col_slice[0]..col_slice[1] {
                    let idx = (((b * channels + c) * height + r) * width).saturating_add(cc);
                    if let Some(value) = values.get(idx) {
                        out.push(*value);
                    }
                }
            }
        }
    }
    out
}

fn slice_nchw_usize(
    values: &[usize],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    row_slice: [usize; 2],
    col_slice: [usize; 2],
) -> Vec<usize> {
    if values.is_empty() {
        return Vec::new();
    }
    let row_len = row_slice[1].saturating_sub(row_slice[0]);
    let col_len = col_slice[1].saturating_sub(col_slice[0]);
    if row_len == 0 || col_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(batch * channels * row_len * col_len);
    for b in 0..batch {
        for c in 0..channels {
            for r in row_slice[0]..row_slice[1] {
                for cc in col_slice[0]..col_slice[1] {
                    let idx = (((b * channels + c) * height + r) * width).saturating_add(cc);
                    if let Some(value) = values.get(idx) {
                        out.push(*value);
                    }
                }
            }
        }
    }
    out
}

fn synthesize_maxpool_tiles(state: &LayerStateData, rows_per_tile: usize) -> Vec<LayerTileData> {
    if rows_per_tile == 0 {
        return Vec::new();
    }
    if state.output_shape.len() < 4 {
        return Vec::new();
    }
    let batch = state.output_shape[0].max(1);
    let channels = state.output_shape[1].max(1);
    let height = state.output_shape[2];
    let width = state.output_shape[3];
    if height == 0 || width == 0 {
        return Vec::new();
    }

    if state.input_shape.len() < 4 {
        return Vec::new();
    }
    let in_h = state.input_shape[2];
    let in_w = state.input_shape[3];
    if in_h == 0 || in_w == 0 {
        return Vec::new();
    }

    // 解析池化参数（缺省 stride=1, pad=0, kernel=2）
    let attrs: &serde_json::Map<String, serde_json::Value> = &state.attrs;
    let kernel = attrs
        .get("kernel_shape")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() >= 2 {
                Some((
                    arr[0].as_u64().unwrap_or(2) as usize,
                    arr[1].as_u64().unwrap_or(2) as usize,
                ))
            } else {
                None
            }
        })
        .unwrap_or((2, 2));
    let stride = attrs
        .get("strides")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() >= 2 {
                Some((
                    arr[0].as_u64().unwrap_or(1) as usize,
                    arr[1].as_u64().unwrap_or(1) as usize,
                ))
            } else {
                None
            }
        })
        .unwrap_or((1, 1));
    let pads = attrs
        .get("pads")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() >= 4 {
                Some((
                    arr[0].as_u64().unwrap_or(0) as isize, // top
                    arr[1].as_u64().unwrap_or(0) as isize, // left
                    arr[2].as_u64().unwrap_or(0) as isize, // bottom
                    arr[3].as_u64().unwrap_or(0) as isize, // right
                ))
            } else {
                None
            }
        })
        .unwrap_or((0, 0, 0, 0));
    let (stride_h, stride_w) = stride;
    let (pad_top, pad_left, pad_bottom, pad_right) = pads;
    let (ker_h, ker_w) = kernel;
    let mut tiles = Vec::new();
    let mut index = 0usize;
    let mut row_start = 0usize;
    while row_start < height {
        let row_end = (row_start + rows_per_tile).min(height);
        let row_range = [row_start, row_end];
        let col_range = [0usize, width];
        let output_fp = slice_nchw_fp(
            &state.output_fp,
            batch,
            channels,
            height,
            width,
            row_range,
            col_range,
        );
        let raw_output = slice_nchw_i64(
            &state.raw_output,
            batch,
            channels,
            height,
            width,
            row_range,
            col_range,
        );

        let selected_indices = if state.selected_indices.len() == batch * channels * height * width
        {
            slice_nchw_usize(
                &state.selected_indices,
                batch,
                channels,
                height,
                width,
                row_range,
                col_range,
            )
        } else {
            Vec::new()
        };

        // 反推输入切片（覆盖该输出 tile 的感受野）
        let r0 = row_start;
        let r1 = row_end;
        let c0 = 0usize;
        let c1 = width;
        let mut in_r0: isize = (r0 as isize * stride_h as isize) - pad_top;
        let mut in_r1: isize =
            ((r1.saturating_sub(1)) as isize * stride_h as isize) + ker_h as isize - pad_bottom;
        let mut in_c0: isize = (c0 as isize * stride_w as isize) - pad_left;
        let mut in_c1: isize =
            ((c1.saturating_sub(1)) as isize * stride_w as isize) + ker_w as isize - pad_right;
        in_r0 = in_r0.max(0);
        in_c0 = in_c0.max(0);
        in_r1 = in_r1.min(in_h as isize);
        in_c1 = in_c1.min(in_w as isize);
        if in_r0 >= in_r1 || in_c0 >= in_c1 {
            break;
        }
        let target_h = (r1 - r0).saturating_sub(1) * stride_h + ker_h;
        let target_w = (c1 - c0).saturating_sub(1) * stride_w + ker_w;
        let mut in_r0_u = in_r0 as usize;
        let mut in_r1_u = in_r1 as usize;
        let mut in_c0_u = in_c0 as usize;
        let mut in_c1_u = in_c1 as usize;
        let mut expected_in_len =
            channels * (in_r1_u.saturating_sub(in_r0_u)) * (in_c1_u.saturating_sub(in_c0_u));
        let target_in_len = channels * target_h * target_w;
        if expected_in_len != target_in_len {
            in_r1_u = (in_r0_u + target_h).min(in_h);
            in_c1_u = (in_c0_u + target_w).min(in_w);
            expected_in_len =
                channels * (in_r1_u.saturating_sub(in_r0_u)) * (in_c1_u.saturating_sub(in_c0_u));
        }
        let raw_input = slice_nchw_i64(
            &state.raw_input,
            batch,
            channels,
            in_h,
            in_w,
            [in_r0_u, in_r1_u],
            [in_c0_u, in_c1_u],
        );
        let tile_shape = vec![batch, channels, row_end.saturating_sub(row_start), width];
        let tile = LayerTileData {
            tile_id: Some(format!("{}_r{:03}_{:03}", state.name, row_start, row_end)),
            tile_index: Some(index),
            grid_row: Some(index),
            grid_col: Some(0),
            row_range: Some(row_range),
            col_range: Some(col_range),
            tile_shape,
            tile_input_shape: if raw_input.is_empty() {
                None
            } else {
                Some(vec![
                    batch,
                    channels,
                    in_r1_u.saturating_sub(in_r0_u),
                    in_c1_u.saturating_sub(in_c0_u),
                ])
            },
            input_row_offset: if raw_input.is_empty() {
                None
            } else {
                Some(in_r0_u)
            },
            input_col_offset: if raw_input.is_empty() {
                None
            } else {
                Some(in_c0_u)
            },
            output_fp,
            raw_input,
            raw_output,
            dot_fp: Vec::new(),
            dot_raw: Vec::new(),
            poseidon_inputs: None,
            selected_indices,
            slice: None,
            im2col: None,
        };
        tiles.push(tile);
        index += 1;
        if row_end == height {
            break;
        }
        row_start = row_end;
    }
    tiles
}

fn slice_tile_im2col_data(
    im2col: &LayerTileIm2Col,
    tile_width: usize,
    row_slice: [usize; 2],
    col_slice: [usize; 2],
) -> Option<LayerTileIm2Col> {
    if tile_width == 0 || im2col.rows == 0 {
        return None;
    }
    let row_len = row_slice[1].saturating_sub(row_slice[0]);
    let col_len = col_slice[1].saturating_sub(col_slice[0]);
    if row_len == 0 || col_len == 0 {
        return None;
    }
    let new_cols = row_len * col_len;
    let mut data_fp = Vec::with_capacity(im2col.rows * new_cols);
    let mut data_raw = Vec::with_capacity(im2col.rows * new_cols);
    for r in row_slice[0]..row_slice[1] {
        for cc in col_slice[0]..col_slice[1] {
            let col_idx = r.checked_mul(tile_width)?.checked_add(cc)?;
            let start = col_idx.checked_mul(im2col.rows)?;
            let end = start.checked_add(im2col.rows)?;
            if end > im2col.data_fp.len() || end > im2col.data_raw.len() {
                return None;
            }
            data_fp.extend_from_slice(&im2col.data_fp[start..end]);
            data_raw.extend_from_slice(&im2col.data_raw[start..end]);
        }
    }
    Some(LayerTileIm2Col {
        rows: im2col.rows,
        cols: new_cols,
        data_fp,
        data_raw,
    })
}

fn slice_layer_tile_for_binding(tile: &LayerTileData, binding: &StageTileBinding) -> LayerTileData {
    let need_row = binding.row_slice.is_some();
    let need_col = binding.col_slice.is_some();
    if !need_row && !need_col {
        return tile.clone();
    }
    let mut cloned = tile.clone();
    if cloned.tile_shape.len() < 4 {
        return cloned;
    }
    let batch = cloned.tile_shape[0].max(1);
    let channels = cloned.tile_shape[1].max(1);
    let tile_h = cloned.tile_shape[2];
    let tile_w = cloned.tile_shape[3];
    if tile_h == 0 || tile_w == 0 {
        return cloned;
    }
    let row_slice = binding
        .row_slice
        .and_then(|slice| clamp_slice_range(slice, tile_h))
        .unwrap_or([0, tile_h]);
    let col_slice = binding
        .col_slice
        .and_then(|slice| clamp_slice_range(slice, tile_w))
        .unwrap_or([0, tile_w]);
    if row_slice == [0, tile_h] && col_slice == [0, tile_w] {
        return cloned;
    }
    cloned.output_fp = slice_nchw_fp(
        &tile.output_fp,
        batch,
        channels,
        tile_h,
        tile_w,
        row_slice,
        col_slice,
    );
    cloned.raw_output = slice_nchw_i64(
        &tile.raw_output,
        batch,
        channels,
        tile_h,
        tile_w,
        row_slice,
        col_slice,
    );
    cloned.dot_fp = slice_nchw_fp(
        &tile.dot_fp,
        batch,
        channels,
        tile_h,
        tile_w,
        row_slice,
        col_slice,
    );
    cloned.dot_raw = slice_nchw_i64(
        &tile.dot_raw,
        batch,
        channels,
        tile_h,
        tile_w,
        row_slice,
        col_slice,
    );
    cloned.selected_indices = slice_nchw_usize(
        &tile.selected_indices,
        batch,
        channels,
        tile_h,
        tile_w,
        row_slice,
        col_slice,
    );
    let row_len = row_slice[1].saturating_sub(row_slice[0]);
    let col_len = col_slice[1].saturating_sub(col_slice[0]);
    if cloned.tile_shape.len() >= 4 {
        cloned.tile_shape[2] = row_len;
        cloned.tile_shape[3] = col_len;
    }
    let base_row = tile.row_range.unwrap_or([0, tile_h]);
    let new_row_start = base_row[0].saturating_add(row_slice[0]);
    let new_row_end = base_row[0]
        .saturating_add(row_slice[1].min(tile_h))
        .min(base_row[1]);
    cloned.row_range = Some([new_row_start, new_row_end]);
    let base_col = tile.col_range.unwrap_or([0, tile_w]);
    let new_col_start = base_col[0].saturating_add(col_slice[0]);
    let new_col_end = base_col[0]
        .saturating_add(col_slice[1].min(tile_w))
        .min(base_col[1]);
    cloned.col_range = Some([new_col_start, new_col_end]);
    if let Some(im2col) = tile.im2col.as_ref() {
        cloned.im2col = slice_tile_im2col_data(im2col, tile_w, row_slice, col_slice);
    }
    cloned.raw_input.clear();
    cloned.tile_input_shape = None;
    cloned.input_row_offset = None;
    cloned.input_col_offset = None;
    cloned
}

fn select_tile_for_binding<'a>(
    tiles: &'a [LayerTileData],
    binding: &StageTileBinding,
) -> Option<&'a LayerTileData> {
    if tiles.is_empty() {
        return None;
    }
    if let Some(id) = binding.tile_id.as_ref() {
        if let Some(tile) = tiles.iter().find(|tile| {
            tile.tile_id
                .as_ref()
                .map(|value| value == id)
                .unwrap_or(false)
        }) {
            return Some(tile);
        }
    }
    if let Some(index) = binding.tile_index {
        if let Some(tile) = tiles.iter().find(|tile| tile.tile_index == Some(index)) {
            return Some(tile);
        }
    }
    if binding.row_range.is_some() || binding.col_range.is_some() {
        if let Some(tile) = tiles.iter().find(|tile| {
            let row_match = match (binding.row_range, tile.row_range) {
                (Some(lhs), Some(rhs)) => lhs == rhs,
                (None, _) => true,
                _ => false,
            };
            let col_match = match (binding.col_range, tile.col_range) {
                (Some(lhs), Some(rhs)) => lhs == rhs,
                (None, _) => true,
                _ => false,
            };
            row_match && col_match
        }) {
            return Some(tile);
        }
    }
    if binding.grid_row.is_some() || binding.grid_col.is_some() {
        if let Some(tile) = tiles.iter().find(|tile| {
            let row_match = match (binding.grid_row, tile.grid_row) {
                (Some(lhs), Some(rhs)) => lhs == rhs,
                (None, _) => true,
                _ => false,
            };
            let col_match = match (binding.grid_col, tile.grid_col) {
                (Some(lhs), Some(rhs)) => lhs == rhs,
                (None, _) => true,
                _ => false,
            };
            row_match && col_match
        }) {
            return Some(tile);
        }
    }
    tiles.first()
}

fn describe_tile_binding(binding: &StageTileBinding) -> String {
    let mut parts = Vec::new();
    if let Some(id) = &binding.tile_id {
        parts.push(format!("id={}", id));
    }
    if let Some(idx) = binding.tile_index {
        parts.push(format!("index={}", idx));
    }
    if let Some(row) = &binding.row_range {
        parts.push(format!("row={}..{}", row[0], row[1]));
    }
    if let Some(col) = &binding.col_range {
        parts.push(format!("col={}..{}", col[0], col[1]));
    }
    if let Some(slice) = &binding.row_slice {
        parts.push(format!("row_slice={}..{}", slice[0], slice[1]));
    }
    if let Some(slice) = &binding.col_slice {
        parts.push(format!("col_slice={}..{}", slice[0], slice[1]));
    }
    if parts.is_empty() {
        "unspecified".to_string()
    } else {
        parts.join(",")
    }
}

fn derive_conv_tile_input_ranges(
    conv_layer: &ConvLayerData,
    tile: &LayerTileData,
) -> Option<([usize; 2], [usize; 2])> {
    if let Some(shape) = tile
        .tile_input_shape
        .as_ref()
        .filter(|shape| shape.len() >= 4)
    {
        let tile_h = shape[2];
        let tile_w = shape[3];
        if tile_h > 0 && tile_w > 0 {
            let in_h = conv_layer.input_shape.get(2).copied().unwrap_or(0);
            let in_w = conv_layer.input_shape.get(3).copied().unwrap_or(0);
            let row_offset = tile.input_row_offset.unwrap_or(0).min(in_h);
            let col_offset = tile.input_col_offset.unwrap_or(0).min(in_w);
            let row_end = (row_offset + tile_h).min(in_h);
            let col_end = (col_offset + tile_w).min(in_w);
            if row_end > row_offset && col_end > col_offset {
                return Some(([row_offset, row_end], [col_offset, col_end]));
            }
        }
    }
    if conv_layer.input_shape.len() < 4 || conv_layer.output_shape.len() < 4 {
        return None;
    }
    let out_rows = conv_layer.output_shape[2];
    let out_cols = conv_layer.output_shape[3];
    if out_rows == 0 || out_cols == 0 {
        return None;
    }
    let row_range = tile
        .row_range
        .unwrap_or([0, out_rows.min(conv_layer.output_shape[2])]);
    let col_range = tile
        .col_range
        .unwrap_or([0, out_cols.min(conv_layer.output_shape[3])]);
    let row_slice = derive_conv_input_span(
        row_range,
        out_rows,
        conv_layer.input_shape[2],
        conv_layer.stride.0,
        conv_layer.kernel.0,
        conv_layer.padding.0,
    );
    let col_slice = derive_conv_input_span(
        col_range,
        out_cols,
        conv_layer.input_shape[3],
        conv_layer.stride.1,
        conv_layer.kernel.1,
        conv_layer.padding.2,
    );
    if row_slice[0] >= row_slice[1] || col_slice[0] >= col_slice[1] {
        None
    } else {
        Some((row_slice, col_slice))
    }
}

fn derive_conv_input_span(
    output_span: [usize; 2],
    output_limit: usize,
    input_limit: usize,
    stride: usize,
    kernel: usize,
    pad: usize,
) -> [usize; 2] {
    if output_span[0] >= output_span[1] || output_limit == 0 || input_limit == 0 {
        return [0, 0];
    }
    let start_out = output_span[0].min(output_limit);
    let end_out = output_span[1].min(output_limit);
    if start_out >= end_out {
        return [0, 0];
    }
    let raw_start = start_out.saturating_mul(stride);
    let last_out = end_out - 1;
    let raw_end = last_out.saturating_mul(stride).saturating_add(kernel);
    let start = raw_start.saturating_sub(pad).min(input_limit);
    let mut end = raw_end.saturating_sub(pad);
    if end > input_limit {
        end = input_limit;
    }
    [start, end]
}

fn slice_conv_tensor_fp(
    original: Vec<Fp>,
    channels: usize,
    in_h: usize,
    in_w: usize,
    row_range: [usize; 2],
    col_range: [usize; 2],
) -> Vec<Fp> {
    let tile_h = row_range[1].saturating_sub(row_range[0]);
    let tile_w = col_range[1].saturating_sub(col_range[0]);
    let mut result = Vec::with_capacity(channels * tile_h * tile_w);
    for channel in 0..channels {
        for row in row_range[0]..row_range[1] {
            for col in col_range[0]..col_range[1] {
                let idx = ((channel * in_h + row) * in_w) + col;
                let value = original.get(idx).copied().unwrap_or_else(Fp::zero);
                result.push(value);
            }
        }
    }
    result
}

fn slice_conv_tensor_raw(
    original: Vec<i64>,
    channels: usize,
    in_h: usize,
    in_w: usize,
    row_range: [usize; 2],
    col_range: [usize; 2],
) -> Vec<i64> {
    let tile_h = row_range[1].saturating_sub(row_range[0]);
    let tile_w = col_range[1].saturating_sub(col_range[0]);
    let mut result = Vec::with_capacity(channels * tile_h * tile_w);
    for channel in 0..channels {
        for row in row_range[0]..row_range[1] {
            for col in col_range[0]..col_range[1] {
                let idx = ((channel * in_h + row) * in_w) + col;
                let value = original.get(idx).copied().unwrap_or(0);
                result.push(value);
            }
        }
    }
    result
}

fn recompute_maxpool_outputs(layer: &MaxPoolLayerData, quant_inputs: &[i64]) -> Option<Vec<i64>> {
    if layer.input_shape.len() < 4 || layer.output_shape.len() < 4 {
        return None;
    }
    let in_h = *layer.input_shape.get(2)?;
    let in_w = *layer.input_shape.get(3)?;
    let out_channels = *layer.output_shape.get(1)?;
    let out_h = *layer.output_shape.get(2)?;
    let out_w = *layer.output_shape.get(3)?;
    let kernel_h = layer.kernel.0.max(1);
    let kernel_w = layer.kernel.1.max(1);
    let stride_h = layer.stride.0.max(1);
    let stride_w = layer.stride.1.max(1);
    let out_row_offset = layer.tile_output_row_offset;
    let out_col_offset = layer.tile_output_col_offset;
    let in_row_offset = layer.tile_input_row_offset;
    let in_col_offset = layer.tile_input_col_offset;
    let mut outputs = Vec::with_capacity(out_channels * out_h * out_w);
    for c in 0..out_channels {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut best = i64::MIN;
                let global_oh = out_row_offset.saturating_add(oh);
                let global_ow = out_col_offset.saturating_add(ow);
                for local_idx in 0..(kernel_h * kernel_w) {
                    let kh = local_idx / kernel_w;
                    let kw = local_idx % kernel_w;
                    let ih_global = global_oh.saturating_mul(stride_h).saturating_add(kh);
                    let iw_global = global_ow.saturating_mul(stride_w).saturating_add(kw);
                    let ih_local = ih_global as isize - in_row_offset as isize;
                    let iw_local = iw_global as isize - in_col_offset as isize;
                    let val = if ih_local >= 0
                        && iw_local >= 0
                        && (ih_local as usize) < in_h
                        && (iw_local as usize) < in_w
                    {
                        let idx = ((c * in_h + ih_local as usize) * in_w) + iw_local as usize;
                        quant_inputs.get(idx).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    if val > best {
                        best = val;
                    }
                }
                outputs.push(if best == i64::MIN { 0 } else { best });
            }
        }
    }
    Some(outputs)
}

fn recompute_avgpool_outputs(layer: &AvgPoolLayerData, quant_inputs: &[i64]) -> Option<Vec<i64>> {
    if layer.input_shape.len() < 4 || layer.output_shape.len() < 4 {
        return None;
    }
    let in_h = *layer.input_shape.get(2)?;
    let in_w = *layer.input_shape.get(3)?;
    let out_channels = *layer.output_shape.get(1)?;
    let out_h = *layer.output_shape.get(2)?;
    let out_w = *layer.output_shape.get(3)?;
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
    let include_pad = layer.count_include_pad;
    let kernel_area = kernel_h.saturating_mul(kernel_w).max(1);
    let mut outputs = Vec::with_capacity(out_channels * out_h * out_w);
    for c in 0..out_channels {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let global_oh = out_row_offset.saturating_add(oh);
                let global_ow = out_col_offset.saturating_add(ow);
                let mut sum_int: i128 = 0;
                let mut valid = 0usize;
                for kh in 0..kernel_h {
                    for kw in 0..kernel_w {
                        let ih_unpadded = global_oh.saturating_mul(stride_h).saturating_add(kh);
                        let iw_unpadded = global_ow.saturating_mul(stride_w).saturating_add(kw);
                        let ih_global = ih_unpadded as isize - pad_top as isize;
                        let iw_global = iw_unpadded as isize - pad_left as isize;
                        let ih_local = ih_global - in_row_offset as isize;
                        let iw_local = iw_global - in_col_offset as isize;
                        let inside = ih_local >= 0
                            && iw_local >= 0
                            && (ih_local as usize) < in_h
                            && (iw_local as usize) < in_w;
                        if inside {
                            let idx = ((c * in_h + ih_local as usize) * in_w) + iw_local as usize;
                            sum_int += quant_inputs.get(idx).copied().unwrap_or(0) as i128;
                            valid += 1;
                        }
                    }
                }
                let denom = if include_pad {
                    kernel_area
                } else {
                    valid.max(1)
                } as i128;
                if denom == 0 {
                    outputs.push(0);
                    continue;
                }
                let mut avg = sum_int / denom;
                let remainder = sum_int % denom;
                if remainder != 0 {
                    let double_rem = remainder.abs() * 2;
                    let denom_abs = denom.abs();
                    if double_rem > denom_abs || double_rem == denom_abs {
                        avg += remainder.signum();
                    }
                }
                outputs.push(clamp_i128_to_i64(avg));
            }
        }
    }
    Some(outputs)
}

#[derive(Hash, PartialEq, Eq, Clone, Debug)]
struct InferenceCacheKey {
    model: PathBuf,
    witness: PathBuf,
    quant_meta: Option<PathBuf>,
    lookup_meta: Option<PathBuf>,
}

impl InferenceCacheKey {
    fn new(
        model: &Path,
        witness: &Path,
        quant_meta: Option<&PathBuf>,
        lookup_meta: Option<&PathBuf>,
    ) -> Self {
        Self {
            model: normalize_path(model),
            witness: normalize_path(witness),
            quant_meta: quant_meta.map(|p| normalize_path(p)),
            lookup_meta: lookup_meta.map(|p| normalize_path(p)),
        }
    }
}

#[derive(Clone, Debug)]
struct CachedInferenceEntry {
    witness: InferenceWitness,
    proxy_layers: Vec<ProxyLayer>,
}

static INFERENCE_CACHE: Lazy<Mutex<HashMap<InferenceCacheKey, Arc<CachedInferenceEntry>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

fn normalize_path(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

#[derive(Debug, Deserialize, Clone)]
pub struct InferenceWitnessLayer {
    pub name: String,
    #[serde(rename = "type")]
    pub layer_type: String,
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
    pub tile_outputs: Vec<InferenceTileOutputRaw>,
}

#[derive(Debug, Deserialize, Clone, Default)]
pub struct InferenceTileSliceRaw {
    #[serde(default)]
    pub batch: Vec<usize>,
    #[serde(default)]
    pub channel: Vec<usize>,
    #[serde(default)]
    pub row: Vec<usize>,
    #[serde(default)]
    pub col: Vec<usize>,
}

#[derive(Debug, Deserialize, Clone, Default)]
pub struct InferenceTileOutputRaw {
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
    pub tile_input_shape: Vec<usize>,
    #[serde(default)]
    pub input_row_offset: Option<usize>,
    #[serde(default)]
    pub input_col_offset: Option<usize>,
    #[serde(default)]
    pub output: Vec<i64>,
    #[serde(default)]
    pub raw_input: Vec<i64>,
    #[serde(default)]
    pub raw_output: Vec<f64>,
    #[serde(default)]
    pub dot_quantized: Vec<i64>,
    #[serde(default)]
    pub dot_fp: Vec<f64>,
    #[serde(default)]
    pub poseidon_inputs: Option<Vec<f64>>,
    #[serde(default)]
    pub selected_indices: Vec<usize>,
    #[serde(default)]
    pub slice: Option<InferenceTileSliceRaw>,
    #[serde(default)]
    pub im2col: Option<InferenceTileIm2ColRaw>,
}

#[derive(Debug, Deserialize, Clone, Default)]
pub struct InferenceTileIm2ColRaw {
    #[serde(default)]
    pub rows: usize,
    #[serde(default)]
    pub cols: usize,
    #[serde(default)]
    pub data: Vec<i64>,
}

fn vec_to_pair(range: &[usize]) -> Option<[usize; 2]> {
    if range.len() < 2 {
        return None;
    }
    Some([range[0], range[1]])
}

fn parse_layer_tile_plan(attrs: &JsonMap<String, JsonValue>) -> Option<LayerTilePlan> {
    let value = attrs.get("tile_plan")?;
    serde_json::from_value(value.clone()).ok()
}

fn convert_tile_slice(raw: &InferenceTileSliceRaw) -> LayerTileSliceRange {
    LayerTileSliceRange {
        batch: vec_to_pair(&raw.batch),
        channel: vec_to_pair(&raw.channel),
        row: vec_to_pair(&raw.row),
        col: vec_to_pair(&raw.col),
    }
}

fn convert_tile_dot_fp(values: &[f64], quant_scale: u32, quant_scale_inv: Fp) -> Vec<Fp> {
    if values.is_empty() {
        return Vec::new();
    }
    let scale = quant_scale.max(1) as f64;
    values
        .iter()
        .map(|&value| {
            let quantized = (value * scale).round() as i64;
            int_to_fp(quantized) * quant_scale_inv
        })
        .collect()
}

fn convert_poseidon_inputs(raw: &Option<Vec<f64>>) -> Option<Vec<Fp>> {
    let entries = raw.as_ref()?;
    if entries.is_empty() {
        return None;
    }
    Some(
        entries
            .iter()
            .map(|&value| float_to_fp_local(value))
            .collect(),
    )
}

fn build_layer_tile_data(
    raw: &InferenceTileOutputRaw,
    quant_scale_inv: Fp,
    quant_scale: u32,
) -> LayerTileData {
    let output_fp: Vec<Fp> = raw
        .output
        .iter()
        .map(|&value| int_to_fp(value) * quant_scale_inv)
        .collect();
    let raw_input = raw.raw_input.clone();
    let raw_output = if raw.raw_output.is_empty() {
        Vec::new()
    } else {
        raw.raw_output
            .iter()
            .map(|value| value.round() as i64)
            .collect()
    };
    let im2col = convert_tile_im2col(&raw.im2col, quant_scale_inv);
    let dot_fp = convert_tile_dot_fp(&raw.dot_fp, quant_scale, quant_scale_inv);
    let dot_raw = raw.dot_quantized.clone();
    let poseidon_inputs = convert_poseidon_inputs(&raw.poseidon_inputs);

    LayerTileData {
        tile_id: raw.tile_id.clone(),
        tile_index: raw.tile_index,
        grid_row: raw.grid_row,
        grid_col: raw.grid_col,
        row_range: vec_to_pair(&raw.row_range),
        col_range: vec_to_pair(&raw.col_range),
        tile_shape: raw.tile_shape.clone(),
        tile_input_shape: if raw.tile_input_shape.is_empty() {
            None
        } else {
            Some(raw.tile_input_shape.clone())
        },
        input_row_offset: raw.input_row_offset,
        input_col_offset: raw.input_col_offset,
        output_fp,
        raw_input,
        raw_output,
        dot_fp,
        dot_raw,
        poseidon_inputs,
        selected_indices: raw.selected_indices.clone(),
        slice: raw.slice.as_ref().map(convert_tile_slice),
        im2col,
    }
}

fn convert_tile_im2col(
    raw: &Option<InferenceTileIm2ColRaw>,
    quant_scale_inv: Fp,
) -> Option<LayerTileIm2Col> {
    let info = raw.as_ref()?;
    if info.rows == 0 || info.cols == 0 {
        return None;
    }
    if info.data.len() != info.rows * info.cols {
        return None;
    }
    let mut data_fp = Vec::with_capacity(info.data.len());
    for &value in &info.data {
        data_fp.push(int_to_fp(value) * quant_scale_inv);
    }
    Some(LayerTileIm2Col {
        rows: info.rows,
        cols: info.cols,
        data_fp,
        data_raw: info.data.clone(),
    })
}

fn convert_tile_outputs(
    raw_tiles: &[InferenceTileOutputRaw],
    quant_scale_inv: Fp,
    quant_scale: u32,
) -> Vec<LayerTileData> {
    raw_tiles
        .iter()
        .map(|tile| build_layer_tile_data(tile, quant_scale_inv, quant_scale))
        .collect()
}

#[derive(Debug, Deserialize)]
pub struct InferenceWitnessIO {
    pub shape: Vec<usize>,
    #[serde(default)]
    pub float: Vec<f64>,
    #[serde(default)]
    pub quantized: Vec<i64>,
}

#[derive(Debug, Deserialize)]
pub struct InferenceWitnessRaw {
    pub version: u32,
    #[serde(default = "default_scale_tag")]
    pub scale_tag: String,
    pub precision_bits: u32,
    #[serde(default)]
    pub layers: Vec<InferenceWitnessLayer>,
    pub model_input: InferenceWitnessIO,
    pub model_output: InferenceWitnessIO,
    #[serde(default)]
    pub lookup_meta: Option<String>,
    #[serde(default)]
    pub quant_meta: Option<String>,
    #[serde(default = "default_quant_scale")]
    pub quant_scale: u32,
}

fn default_scale_tag() -> String {
    "default".to_owned()
}

fn default_quant_scale() -> u32 {
    1
}

#[derive(Clone, Debug)]
pub struct InferenceWitness {
    pub layers: Vec<LayerStateData>,
    pub model_input: Vec<Fp>,
    pub model_output: Vec<Fp>,
    pub lookup_meta: Option<PathBuf>,
    pub quant_meta: Option<PathBuf>,
    pub quant_scale: u32,
    pub linear_layers: Vec<LinearLayerData>,
    pub conv_layers: Vec<ConvLayerData>,
    pub norm_layers: Vec<NormLayerData>,
    pub relu_layers: Vec<ReluLayerData>,
    pub softmax_layers: Vec<SoftmaxLayerData>,
    pub elementwise_layers: Vec<ElementwiseLayerData>,
    pub clip_layers: Vec<ClipLayerData>,
    pub maxpool_layers: Vec<MaxPoolLayerData>,
    pub avgpool_layers: Vec<AvgPoolLayerData>,
    pub flatten_layers: Vec<FlattenLayerData>,
    pub padding_layers: Vec<PaddingLayerData>,
    pub concat_layers: Vec<ConcatLayerData>,
    pub split_layers: Vec<SplitLayerData>,
    pub constant_layers: Vec<ConstantLayerData>,
    pub activation_layers: Vec<ActivationLayerData>,
    pub passthrough_layers: Vec<PassthroughLayerData>,
    pub chunk_aliases: HashMap<String, ChunkAliasData>,
    witness_dir: Option<PathBuf>,
    patch_overlay_cache: Arc<Mutex<HashMap<String, Arc<PatchWitnessData>>>>,
}

#[derive(Debug, Error)]
pub enum InferenceWitnessError {
    #[error("读取 inference witness 失败: {0}")]
    Io(#[from] std::io::Error),
    #[error("解析 inference witness JSON 失败: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("ONNX 解析失败: {0}")]
    Onnx(#[from] crate::circuits::ml_ops::onnx::OnnxParseError),
    #[error("层数量不匹配: witness={witness_layers}, onnx={onnx_layers}")]
    LayerCount {
        witness_layers: usize,
        onnx_layers: usize,
    },
    #[error("层名称或类型不匹配: witness={witness:?}, onnx={onnx:?}")]
    LayerMismatch { witness: String, onnx: String },
    #[error("模型输入长度不匹配: witness={witness}, expected={expected}")]
    ModelInputLength { witness: usize, expected: usize },
    #[error("模型输出长度不匹配: witness={witness}, expected={expected}")]
    ModelOutputLength { witness: usize, expected: usize },
    #[error("层 {layer} 暂不支持多输入: {sources:?}")]
    UnsupportedFanIn { layer: String, sources: Vec<String> },
    #[error("层 {layer} 缺少上游引用")]
    MissingSource { layer: String },
    #[error("阶段 {stage} 缺少依赖层: {layer}")]
    StageDependencyMissing { stage: usize, layer: String },
    #[error("暂不支持 batch>1: layer={layer}, batch={batch}")]
    UnsupportedBatch { layer: String, batch: usize },
    #[error("层 {name} 维度不匹配: expected={expected}, actual={actual}")]
    DimMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("卷积核尺寸不合法: layer={layer}, kernel={kernel:?}")]
    UnsupportedKernel {
        layer: String,
        kernel: (usize, usize),
    },
    #[error("卷积步长不合法: layer={layer}, stride={stride:?}")]
    UnsupportedStride {
        layer: String,
        stride: (usize, usize),
    },
    #[error("归一化层 {layer} 通道大小不匹配")]
    NormChannelMismatch { layer: String },
    #[error("归一化层 {layer} 反元素不存在")]
    NormNonInvertible { layer: String },
    #[error("归一化层 {layer} 无法开平方")]
    NormSqrt { layer: String },
    #[error("线性层 {name} 权重长度不匹配: expected={expected}, actual={actual}")]
    WeightLength {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("层 {name} Bias 长度不匹配: expected={expected}, actual={actual}")]
    BiasLength {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("Split 层 {layer} 缺少 axis/index 元信息")]
    SplitMissingMeta { layer: String },
    #[error("Split 层 {layer} 形状不一致: {reason}")]
    SplitShapeMismatch { layer: String, reason: String },
    #[error("暂不支持的层类型: {layer_type}")]
    UnsupportedLayer { layer_type: String },
    #[error("Concat 层 {layer} 缺少 axis/dim 属性")]
    ConcatMissingAxis { layer: String },
    #[error("Concat 层 {layer} 形状不匹配: {reason}")]
    ConcatShapeMismatch { layer: String, reason: String },
    #[error("层 {layer} 数据格式不合法: {reason}")]
    InvalidLayerFormat { layer: String, reason: String },
    #[error("缺少量化/查表文件: {path:?}")]
    MissingMeta { path: PathBuf },
    #[error("Softmax 层 {layer} 缺少上游引用")]
    SoftmaxMissingSource { layer: String },
    #[error("元素级算子 {layer} 操作数长度与输出不匹配")]
    ElementwiseOperandLength { layer: String },
    #[error("层 {layer} extra_inputs 解析失败: {reason}")]
    ExtraInputFormat { layer: String, reason: String },
    #[error("读取 patch 索引 {path:?} 失败: {source}")]
    PatchIndexIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("解析 patch 索引 {path:?} 失败: {reason}")]
    PatchIndexParse { path: PathBuf, reason: String },
    #[error("patch 索引 {path:?} 中缺少 patches 数组")]
    PatchIndexEmpty { path: PathBuf },
    #[error("阶段 {stage} 的 tile 无法匹配层 {layer}: {reason}")]
    TileBindingMissing {
        stage: usize,
        layer: String,
        reason: String,
    },
    #[error(
        "GroupNorm 层当前不支持用于零知识推理证明: {layer}\n\
         建议：导出/训练代理模型时设置 PROXYZK_DISABLE_NORM=1（默认）以禁用归一化；\n\
         或将模型中的 GroupNorm 替换为 InstanceNorm2d（model.py: USE_INSTANCE_NORM=True）。\n\
         若你明确要“跳过/不证明” GroupNorm，可设置 PROXYZK_ALLOW_UNPROVEN_GROUPNORM=1（将该层降级为 witness-only Constant）。"
    )]
    GroupNormUnsupported { layer: String },
}

impl InferenceWitness {
    fn allow_missing_values() -> bool {
        std::env::var("PROXYZK_WITNESS_ALLOW_EMPTY_VALUES")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on" | "allow"
                )
            })
            .unwrap_or(false)
    }

    fn shape_numel(shape: &[usize]) -> Result<usize, InferenceWitnessError> {
        let mut acc: usize = 1;
        for &dim in shape {
            acc =
                acc.checked_mul(dim)
                    .ok_or_else(|| InferenceWitnessError::InvalidLayerFormat {
                        layer: "<shape>".to_string(),
                        reason: format!("shape numel overflow: {:?}", shape),
                    })?;
        }
        Ok(acc)
    }

    pub fn empty() -> Self {
        Self {
            layers: Vec::new(),
            model_input: Vec::new(),
            model_output: Vec::new(),
            lookup_meta: None,
            quant_meta: None,
            quant_scale: 1,
            linear_layers: Vec::new(),
            conv_layers: Vec::new(),
            norm_layers: Vec::new(),
            relu_layers: Vec::new(),
            softmax_layers: Vec::new(),
            elementwise_layers: Vec::new(),
            clip_layers: Vec::new(),
            maxpool_layers: Vec::new(),
            avgpool_layers: Vec::new(),
            flatten_layers: Vec::new(),
            padding_layers: Vec::new(),
            concat_layers: Vec::new(),
            split_layers: Vec::new(),
            constant_layers: Vec::new(),
            activation_layers: Vec::new(),
            passthrough_layers: Vec::new(),
            chunk_aliases: HashMap::new(),
            witness_dir: None,
            patch_overlay_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn from_paths(
        model_path: &Path,
        witness_path: &Path,
        quant_meta: Option<PathBuf>,
        lookup_meta: Option<PathBuf>,
    ) -> Result<(Self, Vec<ProxyLayer>), InferenceWitnessError> {
        let cache_key = InferenceCacheKey::new(
            model_path,
            witness_path,
            quant_meta.as_ref(),
            lookup_meta.as_ref(),
        );
        if let Some(entry) = INFERENCE_CACHE.lock().unwrap().get(&cache_key) {
            let cached = entry.as_ref();
            return Ok((cached.witness.clone(), cached.proxy_layers.clone()));
        }

        let text = fs::read_to_string(witness_path)?;
        let raw: InferenceWitnessRaw = serde_json::from_str(&text)?;
        let allow_missing_values = Self::allow_missing_values();

        let witness_dir = witness_path.parent();

        let (witness_layers, witness_skipped) = filter_supported_witness_layers(&raw.layers);
        if !witness_skipped.is_empty() {
            eprintln!(
                "⚠️  已忽略 {} 个不受支持的 witness 层: {}",
                witness_skipped.len(),
                witness_skipped.join(", ")
            );
        }

        if witness_layers.is_empty() {
            return Err(InferenceWitnessError::LayerMismatch {
                witness: "无受支持层".into(),
                onnx: "全部节点不受支持".into(),
            });
        }

        let mut allowed_types: HashSet<String> = HashSet::new();
        for layer in &witness_layers {
            let ty_lower = layer.layer_type.to_ascii_lowercase();
            allowed_types.insert(ty_lower.clone());
            allowed_types.insert(canonical_layer_type(&layer.layer_type));
        }

        let onnx_model = load_onnx_model(model_path)?;
        let importer = OnnxImporter::new(onnx_model);
        let proxy_layers_all = importer.to_proxy_layers()?;
        let (mut proxy_layers, proxy_skipped) =
            filter_supported_proxy_layers(&proxy_layers_all, &allowed_types)?;
        if !proxy_skipped.is_empty() {
            eprintln!(
                "⚠️  自动跳过 {} 个不受支持的 ONNX 节点: {}",
                proxy_skipped.len(),
                proxy_skipped.join(", ")
            );
        }

        if proxy_layers.is_empty() {
            return Err(InferenceWitnessError::LayerMismatch {
                witness: "缺少匹配节点".into(),
                onnx: "无可用节点".into(),
            });
        }

        // ✅ 智能匹配：按类型和名称相似度匹配
        let (mut aligned_layers, warnings) =
            smart_align_witness_to_onnx(&witness_layers, &proxy_layers)?;

        // 打印所有警告
        for warning in &warnings {
            eprintln!("⚠️  智能匹配: {}", warning);
        }

        if allow_unproven_groupnorm() {
            for (w, p) in aligned_layers.iter_mut().zip(proxy_layers.iter_mut()) {
                if layer_type_is_groupnorm(&w.layer_type) {
                    eprintln!(
                        "⚠️  GroupNorm 将以 witness-only 形式跳过（不加约束）: {}::{}",
                        w.layer_type, w.name
                    );
                    w.layer_type = "Constant".to_string();
                    p.layer_type = LayerType::Constant;
                }
            }
        }

        let quant_scale = raw.quant_scale.max(1);
        let quant_scale_fp = Fp::from(quant_scale as u64);
        let quant_scale_inv = quant_scale_fp
            .invert()
            .expect("quantization scale must be invertible in the field");
        let chunk_aliases = collect_chunk_aliases(&raw.layers, quant_scale_inv);

        let mut layers = aligned_layers
            .iter()
            .zip(proxy_layers.iter())
            .map(|(layer_raw, proxy_layer)| {
                let proxy_kind = circuit_layer_type_tag(&proxy_layer.layer_type.kind_name());
                let witness_kind_norm = canonical_layer_type(&layer_raw.layer_type);
                let proxy_kind_norm = canonical_layer_type(&proxy_kind);

                // 智能匹配后，名称可能不完全相同，只在差异很大时警告
                if !is_name_reasonably_similar(&layer_raw.name, &proxy_layer.name) {
                    eprintln!(
                        "⚠️  注意: 层名称差异较大: witness='{}', onnx='{}'",
                        layer_raw.name, proxy_layer.name
                    );
                }
                if witness_kind_norm != proxy_kind_norm {
                    return Err(InferenceWitnessError::LayerMismatch {
                        witness: layer_raw.layer_type.clone(),
                        onnx: proxy_kind,
                    });
                }

                let mut input_shape = layer_raw.input_shape.clone();
                let mut output_shape = layer_raw.output_shape.clone();

                // public witness 可能会把 Constant 的 output_shape 留空（但 attrs.value 仍可用来复现常量长度）
                let inferred_constant_raw: Option<Vec<i64>> = if allow_missing_values
                    && canonical_layer_type(&layer_raw.layer_type) == "constant"
                    && output_shape.is_empty()
                    && layer_raw.output.is_empty()
                {
                    layer_raw.attrs.get("value").and_then(|val| {
                        let scale_u64 = quant_scale as u64;
                        fn quantize_number(v: &JsonValue, scale: u64) -> Option<i64> {
                            match v {
                                JsonValue::Number(num) => {
                                    num.as_f64().map(|f| (f * scale as f64).round() as i64)
                                }
                                JsonValue::Bool(b) => Some(if *b { scale as i64 } else { 0 }),
                                JsonValue::String(s) => s
                                    .trim()
                                    .parse::<f64>()
                                    .ok()
                                    .map(|f| (f * scale as f64).round() as i64),
                                _ => None,
                            }
                        }

                        match val {
                            JsonValue::Array(arr) => {
                                let mut out = Vec::with_capacity(arr.len());
                                for item in arr {
                                    out.push(quantize_number(item, scale_u64)?);
                                }
                                Some(out)
                            }
                            _ => Some(vec![quantize_number(val, scale_u64)?]),
                        }
                    })
                } else {
                    None
                };

                let input_len = if !layer_raw.input.is_empty() {
                    layer_raw.input.len()
                } else if allow_missing_values && !layer_raw.input_shape.is_empty() {
                    Self::shape_numel(&layer_raw.input_shape)?
                } else {
                    0
                };
                let output_len = if !layer_raw.output.is_empty() {
                    layer_raw.output.len()
                } else if let Some(raw_vals) =
                    inferred_constant_raw.as_ref().filter(|v| !v.is_empty())
                {
                    raw_vals.len()
                } else if allow_missing_values && !output_shape.is_empty() {
                    Self::shape_numel(&output_shape)?
                } else {
                    0
                };

                let input_fp: Vec<Fp> = if !layer_raw.input.is_empty() {
                    layer_raw
                        .input
                        .iter()
                        .map(|&v| int_to_fp(v) * quant_scale_inv)
                        .collect()
                } else if input_len > 0 {
                    vec![Fp::zero(); input_len]
                } else {
                    Vec::new()
                };
                let output_fp: Vec<Fp> = if !layer_raw.output.is_empty() {
                    layer_raw
                        .output
                        .iter()
                        .map(|&v| int_to_fp(v) * quant_scale_inv)
                        .collect()
                } else if let Some(raw_vals) =
                    inferred_constant_raw.as_ref().filter(|v| !v.is_empty())
                {
                    raw_vals
                        .iter()
                        .map(|&v| int_to_fp(v) * quant_scale_inv)
                        .collect()
                } else if output_len > 0 {
                    vec![Fp::zero(); output_len]
                } else {
                    Vec::new()
                };

                let raw_input = if !layer_raw.raw_input.is_empty() {
                    layer_raw.raw_input.clone()
                } else if !layer_raw.input.is_empty() {
                    layer_raw.input.clone()
                } else if input_len > 0 {
                    vec![0i64; input_len]
                } else {
                    Vec::new()
                };
                let raw_output = if !layer_raw.raw_output.is_empty() {
                    layer_raw.raw_output.clone()
                } else if !layer_raw.output.is_empty() {
                    layer_raw.output.clone()
                } else if let Some(raw_vals) =
                    inferred_constant_raw.as_ref().filter(|v| !v.is_empty())
                {
                    raw_vals.clone()
                } else if output_len > 0 {
                    vec![0i64; output_len]
                } else {
                    Vec::new()
                };

                let extra_inputs = parse_extra_inputs_from_attrs(
                    &layer_raw.name,
                    &layer_raw.attrs,
                    quant_scale_inv,
                )?;
                let mut state = LayerStateData::new(
                    layer_raw.name.clone(),
                    proxy_kind,
                    input_shape,
                    output_shape,
                    input_fp,
                    output_fp,
                    raw_input,
                    raw_output,
                    layer_raw.attrs.clone(),
                    extra_inputs,
                    layer_raw.selected_indices.clone(),
                );
                if !layer_raw.tile_outputs.is_empty() {
                    state.tile_outputs =
                        convert_tile_outputs(&layer_raw.tile_outputs, quant_scale_inv, quant_scale);
                } else if layer_raw.layer_type == "MaxPool" {
                    state.tile_outputs = synthesize_maxpool_tiles(&state, pool_tile_row_limit());
                }
                state.tile_plan = parse_layer_tile_plan(&layer_raw.attrs);
                Ok(state)
            })
            .collect::<Result<Vec<_>, _>>()?;
        apply_chunk_alias_overrides(&mut layers, &chunk_aliases);

        let (
            linear_layers,
            conv_layers,
            norm_layers,
            relu_layers,
            softmax_layers,
            elementwise_layers,
            clip_layers,
            maxpool_layers,
            avgpool_layers,
            flatten_layers,
            padding_layers,
            concat_layers,
            split_layers,
            activation_layers,
            constant_layers,
            passthrough_layers,
        ) = build_forward_layers(&layers, &proxy_layers, raw.quant_scale, &chunk_aliases)?;

        let model_input_fp: Vec<Fp> = if !raw.model_input.quantized.is_empty() {
            raw.model_input
                .quantized
                .iter()
                .map(|&v| int_to_fp(v) * quant_scale_inv)
                .collect()
        } else if allow_missing_values && !raw.model_input.shape.is_empty() {
            let len = Self::shape_numel(&raw.model_input.shape)?;
            vec![Fp::zero(); len]
        } else {
            Vec::new()
        };
        let model_output_fp: Vec<Fp> = if !raw.model_output.quantized.is_empty() {
            raw.model_output
                .quantized
                .iter()
                .map(|&v| int_to_fp(v) * quant_scale_inv)
                .collect()
        } else if allow_missing_values && !raw.model_output.shape.is_empty() {
            let len = Self::shape_numel(&raw.model_output.shape)?;
            vec![Fp::zero(); len]
        } else {
            Vec::new()
        };

        // 注意：部分 ONNX graph 会以 Constant/shape 等“无输入”的节点开头，
        // 若直接用 layers.first().input_len 做一致性校验会得到 expected=0（例如 MLP+Reshape）。
        // 因此这里用“第一个非空输入层 / 最后一个非空输出层”来与 model_input/model_output 对齐。
        if !model_input_fp.is_empty() {
            if let Some(expected) = layers
                .iter()
                .map(|l| l.input_fp.len())
                .find(|&len| len != 0)
            {
                if expected != model_input_fp.len() {
                    return Err(InferenceWitnessError::ModelInputLength {
                        witness: model_input_fp.len(),
                        expected,
                    });
                }
            }
        }

        if !model_output_fp.is_empty() {
            if let Some(expected) = layers
                .iter()
                .rev()
                .map(|l| l.output_fp.len())
                .find(|&len| len != 0)
            {
                if expected != model_output_fp.len() {
                    return Err(InferenceWitnessError::ModelOutputLength {
                        witness: model_output_fp.len(),
                        expected,
                    });
                }
            }
        }

        let lookup_meta = resolve_meta_path(lookup_meta, raw.lookup_meta, witness_dir)?;
        let quant_meta = resolve_meta_path(quant_meta, raw.quant_meta, witness_dir)?;

        let witness = Self {
            layers,
            model_input: model_input_fp,
            model_output: model_output_fp,
            lookup_meta,
            quant_meta,
            quant_scale: raw.quant_scale,
            linear_layers,
            conv_layers,
            norm_layers,
            relu_layers,
            softmax_layers,
            elementwise_layers,
            clip_layers,
            maxpool_layers,
            avgpool_layers,
            flatten_layers,
            padding_layers,
            concat_layers,
            split_layers,
            activation_layers,
            constant_layers,
            passthrough_layers,
            chunk_aliases,
            witness_dir: witness_path.parent().map(|dir| dir.to_path_buf()),
            patch_overlay_cache: Arc::new(Mutex::new(HashMap::new())),
        };
        let entry = CachedInferenceEntry {
            witness: witness.clone(),
            proxy_layers: proxy_layers.clone(),
        };
        let mut cache = INFERENCE_CACHE.lock().unwrap();
        cache.insert(cache_key, Arc::new(entry));

        Ok((witness, proxy_layers))
    }

    pub fn split_into_stage<'a>(&'a self, chunk: &StageChunk) -> StageSlice<'a> {
        let clamped = chunk.clamp_to(self.layers.len());
        let start = clamped.layer_start.min(self.layers.len());
        let end = clamped.layer_end.min(self.layers.len());
        let slice = if start <= end {
            &self.layers[start..end]
        } else {
            &self.layers[0..0]
        };
        StageSlice {
            chunk: clamped,
            layers: slice,
        }
    }

    pub fn build_stage_witness(
        &self,
        chunk: &StageChunk,
    ) -> Result<StageWitness, InferenceWitnessError> {
        let StageSlice { chunk, layers } = self.split_into_stage(chunk);
        let stage_index = chunk.stage_index;
        let is_terminal = chunk.layer_end >= self.layers.len();
        let layers_vec = layers.to_vec();
        let stage_input = layers
            .first()
            .map(|layer| layer.input_fp.clone())
            .unwrap_or_else(Vec::new);
        let stage_output = layers
            .last()
            .map(|layer| layer.output_fp.clone())
            .unwrap_or_else(Vec::new);
        let name_set: HashSet<String> = layers.iter().map(|layer| layer.name.clone()).collect();

        let mut witness = StageWitness {
            chunk: chunk.clone(),
            layers: layers_vec,
            model_input: stage_input,
            model_output: stage_output,
            quant_scale: self.quant_scale as u64,
            is_terminal,
            linear_layers: filter_layers(&self.linear_layers, &name_set, |layer| &layer.name),
            conv_layers: filter_layers(&self.conv_layers, &name_set, |layer| &layer.name),
            norm_layers: filter_layers(&self.norm_layers, &name_set, |layer| &layer.name),
            relu_layers: filter_layers(&self.relu_layers, &name_set, |layer| &layer.name),
            softmax_layers: filter_layers(&self.softmax_layers, &name_set, |layer| &layer.name),
            elementwise_layers: filter_layers(&self.elementwise_layers, &name_set, |layer| {
                &layer.name
            }),
            clip_layers: filter_layers(&self.clip_layers, &name_set, |layer| &layer.name),
            maxpool_layers: filter_layers(&self.maxpool_layers, &name_set, |layer| &layer.name),
            avgpool_layers: filter_layers(&self.avgpool_layers, &name_set, |layer| &layer.name),
            flatten_layers: filter_layers(&self.flatten_layers, &name_set, |layer| &layer.name),
            padding_layers: filter_layers(&self.padding_layers, &name_set, |layer| &layer.name),
            concat_layers: filter_layers(&self.concat_layers, &name_set, |layer| &layer.name),
            split_layers: filter_layers(&self.split_layers, &name_set, |layer| &layer.name),
            constant_layers: filter_layers(&self.constant_layers, &name_set, |layer| &layer.name),
            activation_layers: filter_layers(&self.activation_layers, &name_set, |layer| {
                &layer.name
            }),
            passthrough_layers: filter_layers(&self.passthrough_layers, &name_set, |layer| {
                &layer.name
            }),
            boundary_layers: Vec::new(),
            alias_links: HashMap::new(),
        };
        if stage_pool_debug() && !witness.maxpool_layers.is_empty() {
            println!(
                "[stage-pool-debug] stage={} build_stage maxpool_layers={} layer_count={}",
                stage_index,
                witness.maxpool_layers.len(),
                witness.layers.len()
            );
        }
        let patch_overlay_needed = chunk.tile.is_some()
            || chunk.patch_index.is_some()
            || chunk.patch_row.is_some()
            || chunk
                .witness_name
                .as_deref()
                .map(|name| name.contains("patch"))
                .unwrap_or(false);
        if patch_overlay_needed {
            if let Some(patch_name) = chunk.witness_name.as_ref() {
                match self.load_patch_overlay(patch_name.as_str(), Some(&name_set))? {
                    Some(patch_data) => {
                        if stage_pool_debug() {
                            println!(
                                "[stage-pool-debug] stage={} 应用 patch witness {} 覆盖 {} 层",
                                stage_index,
                                patch_name,
                                patch_data.layers.len()
                            );
                        }
                        witness.apply_patch_overlays(&patch_data.layers);
                    }
                    None => {
                        if stage_pool_debug() {
                            println!(
                                "[stage-pool-debug] stage={} 未找到 patch witness {}, 使用原始数据",
                                stage_index, patch_name
                            );
                        }
                    }
                }
            }
        }

        witness.alias_links = self
            .chunk_aliases
            .iter()
            .filter_map(|(base, alias)| {
                if name_set.contains(base) {
                    Some((base.clone(), alias.alias_name.clone()))
                } else {
                    None
                }
            })
            .collect();
        witness.boundary_layers = self.collect_boundary_layers(&witness, stage_index)?;
        witness.reconcile_layer_inputs()?;
        witness.apply_tile_binding()?;
        witness.refresh_stage_io_from_layers();
        Ok(witness)
    }

    pub fn merge_stage_layers(&mut self, stage: &StageWitness) {
        if stage.layers.is_empty() {
            return;
        }
        Self::merge_named_layers(&mut self.layers, &stage.layers, |layer| layer.name.as_str());
        Self::merge_named_layers(&mut self.linear_layers, &stage.linear_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.conv_layers, &stage.conv_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.norm_layers, &stage.norm_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.relu_layers, &stage.relu_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.softmax_layers, &stage.softmax_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(
            &mut self.elementwise_layers,
            &stage.elementwise_layers,
            |layer| layer.name.as_str(),
        );
        Self::merge_named_layers(&mut self.clip_layers, &stage.clip_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.maxpool_layers, &stage.maxpool_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.avgpool_layers, &stage.avgpool_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.flatten_layers, &stage.flatten_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.padding_layers, &stage.padding_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.concat_layers, &stage.concat_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.split_layers, &stage.split_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(&mut self.constant_layers, &stage.constant_layers, |layer| {
            layer.name.as_str()
        });
        Self::merge_named_layers(
            &mut self.activation_layers,
            &stage.activation_layers,
            |layer| layer.name.as_str(),
        );
        Self::merge_named_layers(
            &mut self.passthrough_layers,
            &stage.passthrough_layers,
            |layer| layer.name.as_str(),
        );
    }

    fn merge_named_layers<T, F>(target: &mut Vec<T>, updated: &[T], key: F)
    where
        T: Clone,
        F: Fn(&T) -> &str,
    {
        if updated.is_empty() {
            return;
        }
        for item in updated {
            let name = key(item);
            if let Some(index) = target.iter().position(|candidate| key(candidate) == name) {
                target[index] = item.clone();
            }
        }
    }

    fn collect_boundary_layers(
        &self,
        stage_witness: &StageWitness,
        stage_index: usize,
    ) -> Result<Vec<BoundaryLayerData>, InferenceWitnessError> {
        let stage_name_set: HashSet<String> = stage_witness
            .layers
            .iter()
            .map(|layer| layer.name.clone())
            .collect();
        let graph = stage_witness.compute_dependency_graph();
        let mut required: HashSet<String> = HashSet::new();
        for deps in graph.values() {
            for dep in deps {
                if dep == MODEL_INPUT_ANCHOR {
                    continue;
                }
                if stage_name_set.contains(dep) {
                    continue;
                }
                required.insert(dep.clone());
            }
        }
        if required.is_empty() {
            return Ok(Vec::new());
        }
        let lookup: HashMap<&str, &LayerStateData> = self
            .layers
            .iter()
            .map(|layer| (layer.name.as_str(), layer))
            .collect();
        let mut boundaries = Vec::with_capacity(required.len());
        for name in required {
            if let Some(layer) = lookup.get(name.as_str()) {
                boundaries.push(BoundaryLayerData {
                    name: name.clone(),
                    output_fp: layer.output_fp.clone(),
                    pinned: false,
                });
            } else if let Some(base) = chunk_alias_base_from_alias(&name) {
                if let Some(alias) = self.chunk_aliases.get(base) {
                    boundaries.push(BoundaryLayerData {
                        name: alias.alias_name.clone(),
                        output_fp: alias.output_fp.clone(),
                        pinned: true,
                    });
                } else {
                    return Err(InferenceWitnessError::StageDependencyMissing {
                        stage: stage_index,
                        layer: name,
                    });
                }
            } else {
                return Err(InferenceWitnessError::StageDependencyMissing {
                    stage: stage_index,
                    layer: name,
                });
            }
        }
        boundaries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(boundaries)
    }

    fn load_patch_overlay(
        &self,
        witness_name: &str,
        filter_names: Option<&HashSet<String>>,
    ) -> Result<Option<Arc<PatchWitnessData>>, InferenceWitnessError> {
        let use_cache = filter_names.is_none();
        if use_cache {
            if let Some(entry) = {
                let cache = self
                    .patch_overlay_cache
                    .lock()
                    .expect("patch overlay cache poisoned");
                cache.get(witness_name).cloned()
            } {
                return Ok(Some(entry));
            }
        }

        let dir = match &self.witness_dir {
            Some(dir) => dir,
            None => return Ok(None),
        };
        let path = dir.join(witness_name);
        if !path.exists() {
            return Ok(None);
        }
        let text = fs::read_to_string(&path)?;
        let raw: InferenceWitnessRaw = serde_json::from_str(&text)?;
        let mut layers = HashMap::new();
        for layer in raw.layers {
            if let Some(filter) = filter_names {
                if !filter.contains(&layer.name) {
                    continue;
                }
            }
            let mut raw_input = if layer.raw_input.is_empty() {
                layer.input
            } else {
                layer.raw_input
            };
            let mut raw_output = if layer.raw_output.is_empty() {
                layer.output
            } else {
                layer.raw_output
            };
            raw_input.shrink_to_fit();
            raw_output.shrink_to_fit();
            layers.insert(
                layer.name.clone(),
                PatchLayerOverlay {
                    raw_input,
                    raw_output,
                    selected_indices: layer.selected_indices,
                },
            );
        }
        let data = Arc::new(PatchWitnessData { layers });
        if use_cache {
            let mut cache = self
                .patch_overlay_cache
                .lock()
                .expect("patch overlay cache poisoned");
            cache.insert(witness_name.to_string(), data.clone());
            let capacity = patch_overlay_cache_capacity();
            if capacity > 0 && cache.len() > capacity {
                if let Some(evict_key) = cache.keys().next().cloned() {
                    cache.remove(&evict_key);
                }
            }
        }
        Ok(Some(data))
    }
}

fn patch_overlay_cache_capacity() -> usize {
    std::env::var("PROXYZK_PATCH_CACHE_CAP")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(2)
}

fn build_name_index<T, F>(items: &[T], mut get_name: F) -> HashMap<String, usize>
where
    F: FnMut(&T) -> &str,
{
    let mut map = HashMap::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        map.insert(get_name(item).to_string(), idx);
    }
    map
}

fn single_source<T, F>(
    index: &HashMap<String, usize>,
    list: &[T],
    name: &str,
    mut getter: F,
) -> Vec<String>
where
    F: FnMut(&T) -> Option<String>,
{
    index
        .get(name)
        .and_then(|pos| list.get(*pos))
        .and_then(|layer| getter(layer))
        .map(|source| vec![source])
        .unwrap_or_default()
}

fn multi_source<T, F>(
    index: &HashMap<String, usize>,
    list: &[T],
    name: &str,
    mut getter: F,
) -> Vec<String>
where
    F: FnMut(&T) -> Vec<String>,
{
    index
        .get(name)
        .and_then(|pos| list.get(*pos))
        .map(|layer| getter(layer))
        .unwrap_or_default()
}

fn filter_layers<T, F>(layers: &[T], names: &HashSet<String>, name_fn: F) -> Vec<T>
where
    T: Clone,
    F: Fn(&T) -> &str,
{
    layers
        .iter()
        .filter(|layer| names.contains(name_fn(layer)))
        .cloned()
        .collect()
}

fn resolve_meta_path(
    cli_path: Option<PathBuf>,
    embedded: Option<String>,
    base_dir: Option<&Path>,
) -> Result<Option<PathBuf>, InferenceWitnessError> {
    if let Some(path) = cli_path {
        validate_path(path)
    } else if let Some(relative) = embedded {
        let candidate = PathBuf::from(relative);
        let resolved = if candidate.is_absolute() {
            candidate
        } else if let Some(dir) = base_dir {
            dir.join(candidate)
        } else {
            candidate
        };
        validate_path(resolved)
    } else {
        Ok(None)
    }
}

fn validate_path(path: PathBuf) -> Result<Option<PathBuf>, InferenceWitnessError> {
    if path.exists() {
        Ok(Some(path))
    } else {
        Err(InferenceWitnessError::MissingMeta { path })
    }
}

fn json_array_to_fp_vec_with_scale(value: &JsonValue, int_scale: Option<Fp>) -> Option<Vec<Fp>> {
    match value {
        JsonValue::Array(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for entry in entries {
                if let Some(v) = entry.as_i64() {
                    let mut fp = int_to_fp(v);
                    if let Some(scale) = int_scale {
                        fp *= scale;
                    }
                    out.push(fp);
                } else if let Some(v) = entry.as_f64() {
                    out.push(float_to_fp_local(v));
                } else {
                    return None;
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn quantize_float_to_fp(value: f64, quant_scale: u32) -> Fp {
    let scale = quant_scale.max(1) as i128;
    // Keep consistent with `onnx_witness_generator.py::_round_away_from_zero`:
    // round half away from zero (NOT bankers rounding).
    let scaled_f = value * scale as f64;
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
    let inv = Fp::from(scale as u64)
        .invert()
        .expect("quant_scale must be invertible");
    fp *= inv;
    fp
}

fn quantize_json_value(value: &JsonValue, quant_scale: u32) -> Option<Fp> {
    if let Some(int_val) = value.as_i64() {
        let fp = int_to_fp(int_val);
        let inv = Fp::from(quant_scale.max(1) as u64)
            .invert()
            .expect("quant_scale invertible");
        Some(fp * inv)
    } else if let Some(float_val) = value.as_f64() {
        Some(quantize_float_to_fp(float_val, quant_scale))
    } else {
        None
    }
}

fn parse_attr_quantized_vec(
    attrs: &JsonMap<String, JsonValue>,
    key: &str,
    quant_scale: u32,
) -> Option<Vec<Fp>> {
    let array = attrs.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(array.len());
    for entry in array {
        if let Some(val) = quantize_json_value(entry, quant_scale) {
            out.push(val);
        } else {
            return None;
        }
    }
    Some(out)
}

fn parse_attr_f64(attrs: &JsonMap<String, JsonValue>, key: &str) -> Option<f64> {
    attrs.get(key).and_then(|v| v.as_f64())
}

fn parse_attr_i64_vec(attrs: &JsonMap<String, JsonValue>, key: &str) -> Option<Vec<i64>> {
    let array = attrs.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(array.len());
    for entry in array {
        if let Some(value) = entry.as_i64() {
            out.push(value);
        } else if let Some(value) = entry.as_f64() {
            out.push(value.round() as i64);
        } else {
            return None;
        }
    }
    Some(out)
}

fn parse_extra_inputs_from_attrs(
    layer_name: &str,
    attrs: &JsonMap<String, JsonValue>,
    quant_scale_inv: Fp,
) -> Result<HashMap<usize, Vec<Fp>>, InferenceWitnessError> {
    let mut extra_inputs = HashMap::new();
    let Some(raw_extra) = attrs.get("extra_inputs") else {
        return Ok(extra_inputs);
    };
    let entries = raw_extra
        .as_array()
        .ok_or_else(|| InferenceWitnessError::ExtraInputFormat {
            layer: layer_name.to_string(),
            reason: "extra_inputs 不是数组".into(),
        })?;
    for entry in entries {
        let idx = entry.get("index").and_then(|v| v.as_u64()).ok_or_else(|| {
            InferenceWitnessError::ExtraInputFormat {
                layer: layer_name.to_string(),
                reason: "缺少 index".into(),
            }
        })? as usize;
        let values = if let Some(floats) = entry.get("float") {
            json_array_to_fp_vec_with_scale(floats, None)
        } else if let Some(q) = entry.get("quantized") {
            json_array_to_fp_vec_with_scale(q, Some(quant_scale_inv))
        } else {
            None
        }
        .ok_or_else(|| InferenceWitnessError::ExtraInputFormat {
            layer: layer_name.to_string(),
            reason: format!("extra_inputs[{idx}] 缺少数值列表"),
        })?;
        extra_inputs.insert(idx, values);
    }
    Ok(extra_inputs)
}

fn expand_operand_values(
    values: &[Fp],
    target: usize,
    layer: &str,
) -> Result<Vec<Fp>, InferenceWitnessError> {
    if target == 0 || values.is_empty() {
        return Err(InferenceWitnessError::ElementwiseOperandLength {
            layer: layer.to_string(),
        });
    }
    match values.len() {
        len if len == target => Ok(values.to_vec()),
        1 => Ok(vec![values[0]; target]),
        len if target % len == 0 => {
            let repeat = target / len;
            let mut expanded = Vec::with_capacity(target);
            for &value in values {
                for _ in 0..repeat {
                    expanded.push(value);
                }
            }
            Ok(expanded)
        }
        _ => Err(InferenceWitnessError::ElementwiseOperandLength {
            layer: layer.to_string(),
        }),
    }
}

fn operand_values_from_element(
    operand: &ElementOperand,
    layer_idx: usize,
    layer_states: &[LayerStateData],
    model_input: &[Fp],
) -> Result<Vec<Fp>, InferenceWitnessError> {
    match operand {
        ElementOperand::Constant(values) => Ok(values.clone()),
        ElementOperand::Input => Ok(model_input.to_vec()),
        ElementOperand::Current => {
            if layer_idx == 0 {
                Ok(model_input.to_vec())
            } else {
                layer_states
                    .get(layer_idx - 1)
                    .map(|state| state.output_fp.clone())
                    .ok_or_else(|| InferenceWitnessError::MissingSource {
                        layer: format!("layer_index_{layer_idx}"),
                    })
            }
        }
        ElementOperand::LayerOutput(idx) => layer_states
            .get(*idx)
            .map(|state| state.output_fp.clone())
            .ok_or_else(|| InferenceWitnessError::MissingSource {
                layer: format!("layer_index_{idx}"),
            }),
    }
}

fn operand_kind_from_element(
    operand: &ElementOperand,
    layer_idx: usize,
    proxy_layers: &[ProxyLayer],
) -> Result<ElementwiseOperandKind, InferenceWitnessError> {
    match operand {
        ElementOperand::Constant(_) => Ok(ElementwiseOperandKind::Constant),
        ElementOperand::Input => Ok(ElementwiseOperandKind::Layer(
            MODEL_INPUT_ANCHOR.to_string(),
        )),
        ElementOperand::Current => {
            if layer_idx == 0 {
                Ok(ElementwiseOperandKind::Layer(
                    MODEL_INPUT_ANCHOR.to_string(),
                ))
            } else {
                proxy_layers
                    .get(layer_idx - 1)
                    .map(|layer| ElementwiseOperandKind::Layer(layer.name.clone()))
                    .ok_or_else(|| InferenceWitnessError::MissingSource {
                        layer: format!("layer_index_{layer_idx}"),
                    })
            }
        }
        ElementOperand::LayerOutput(idx) => proxy_layers
            .get(*idx)
            .map(|layer| ElementwiseOperandKind::Layer(layer.name.clone()))
            .ok_or_else(|| InferenceWitnessError::MissingSource {
                layer: format!("layer_index_{idx}"),
            }),
    }
}

fn resolve_operand_values_with_extras(
    operand: &ElementOperand,
    operand_index: usize,
    layer_idx: usize,
    state: &LayerStateData,
    layer_states: &[LayerStateData],
    model_input: &[Fp],
) -> Result<Vec<Fp>, InferenceWitnessError> {
    if let Some(values) = state.extra_inputs.get(&operand_index) {
        return Ok(values.clone());
    }
    operand_values_from_element(operand, layer_idx, layer_states, model_input)
}

fn remap_source_name(source: String, chunk_aliases: &HashMap<String, ChunkAliasData>) -> String {
    chunk_aliases
        .get(&source)
        .map(|alias| alias.alias_name.clone())
        .unwrap_or(source)
}

fn pick_primary_tensor_source(proxy_layers: &[ProxyLayer], sources: &[String]) -> Option<String> {
    if sources.is_empty() {
        return None;
    }
    // 对于 Reshape 等多输入节点，source_layers 里经常包含 Constant(shape)；
    // staged chaining 的“输入覆盖”必须绑定到真正的 data tensor 源，而不是 shape 常量。
    for src in sources {
        let is_constant = proxy_layers
            .iter()
            .find(|layer| layer.name == *src)
            .is_some_and(|layer| matches!(layer.layer_type, LayerType::Constant));
        if !is_constant {
            return Some(src.clone());
        }
    }
    Some(sources[0].clone())
}

fn build_forward_layers(
    layer_states: &[LayerStateData],
    proxy_layers: &[ProxyLayer],
    quant_scale: u32,
    chunk_aliases: &HashMap<String, ChunkAliasData>,
) -> Result<
    (
        Vec<LinearLayerData>,
        Vec<ConvLayerData>,
        Vec<NormLayerData>,
        Vec<ReluLayerData>,
        Vec<SoftmaxLayerData>,
        Vec<ElementwiseLayerData>,
        Vec<ClipLayerData>,
        Vec<MaxPoolLayerData>,
        Vec<AvgPoolLayerData>,
        Vec<FlattenLayerData>,
        Vec<PaddingLayerData>,
        Vec<ConcatLayerData>,
        Vec<SplitLayerData>,
        Vec<ActivationLayerData>,
        Vec<ConstantLayerData>,
        Vec<PassthroughLayerData>,
    ),
    InferenceWitnessError,
> {
    let mut linear_layers = Vec::new();
    let mut conv_layers = Vec::new();
    let mut norm_layers = Vec::new();
    let mut relu_layers = Vec::new();
    let mut softmax_layers = Vec::new();
    let mut elementwise_layers = Vec::new();
    let mut clip_layers = Vec::new();
    let mut maxpool_layers = Vec::new();
    let mut avgpool_layers = Vec::new();
    let mut flatten_layers = Vec::new();
    let mut padding_layers = Vec::new();
    let mut concat_layers = Vec::new();
    let mut split_layers = Vec::new();
    let mut activation_layers = Vec::new();
    let mut constant_layers = Vec::new();
    let passthrough_layers = Vec::new();

    let quant_scale = quant_scale.max(1);

    let model_input_fp = layer_states
        .first()
        .map(|state| state.input_fp.clone())
        .unwrap_or_default();

    let mut layer_lookup: HashMap<String, usize> = HashMap::new();
    for (idx, proxy) in proxy_layers.iter().enumerate() {
        layer_lookup.insert(proxy.name.clone(), idx);
    }

    for (idx, (state, proxy)) in layer_states.iter().zip(proxy_layers.iter()).enumerate() {
        #[allow(unreachable_patterns)]
        match &proxy.layer_type {
            LayerType::Linear {
                weight,
                bias,
                input_size,
                output_size,
            } => {
                let input_size = *input_size;
                let output_size = *output_size;
                let (batch_in, in_dim) =
                    state.effective_input_dims(input_size).map_err(|actual| {
                        InferenceWitnessError::DimMismatch {
                            name: format!("{}::input", state.name),
                            expected: input_size,
                            actual,
                        }
                    })?;
                if batch_in != 1 {
                    return Err(InferenceWitnessError::UnsupportedBatch {
                        layer: state.name.clone(),
                        batch: batch_in,
                    });
                }

                let (batch_out, out_dim) =
                    state.effective_output_dims(output_size).map_err(|actual| {
                        InferenceWitnessError::DimMismatch {
                            name: format!("{}::output", state.name),
                            expected: output_size,
                            actual,
                        }
                    })?;
                if batch_out != 1 {
                    return Err(InferenceWitnessError::UnsupportedBatch {
                        layer: state.name.clone(),
                        batch: batch_out,
                    });
                }

                let expected_weights = out_dim * in_dim;
                if weight.len() != expected_weights {
                    return Err(InferenceWitnessError::WeightLength {
                        name: state.name.clone(),
                        expected: expected_weights,
                        actual: weight.len(),
                    });
                }

                let source = remap_source_name(
                    match proxy.source_layers.len() {
                        0 => MODEL_INPUT_ANCHOR.to_string(),
                        1 => proxy.source_layers[0].clone(),
                        _ => {
                            return Err(InferenceWitnessError::UnsupportedFanIn {
                                layer: state.name.clone(),
                                sources: proxy.source_layers.clone(),
                            })
                        }
                    },
                    chunk_aliases,
                );

                linear_layers.push(LinearLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    inputs: state.input_fp.clone(),
                    outputs: state.output_fp.clone(),
                    weights: weight.clone(),
                    bias: bias.clone(),
                    in_dim,
                    out_dim,
                    source_layer: Some(source),
                });
            }
            LayerType::Conv2d {
                weight,
                bias,
                in_channels,
                out_channels,
                groups,
                kernel_size,
                stride,
                padding,
            } => {
                if state.input_shape.len() < 4 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::input_shape", state.name),
                        expected: 4,
                        actual: state.input_shape.len(),
                    });
                }
                if state.output_shape.len() < 4 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::output_shape", state.name),
                        expected: 4,
                        actual: state.output_shape.len(),
                    });
                }

                let (pad_top, pad_bottom, pad_left, pad_right) = *padding;
                if kernel_size.0 == 0 || kernel_size.1 == 0 {
                    return Err(InferenceWitnessError::UnsupportedKernel {
                        layer: state.name.clone(),
                        kernel: (kernel_size.0, kernel_size.1),
                    });
                }
                if stride.0 == 0 || stride.1 == 0 {
                    return Err(InferenceWitnessError::UnsupportedStride {
                        layer: state.name.clone(),
                        stride: (stride.0, stride.1),
                    });
                }

                let kernel_elems = kernel_size.0 * kernel_size.1;
                let expected_weights = out_channels * in_channels * kernel_elems;
                if weight.len() != expected_weights {
                    return Err(InferenceWitnessError::WeightLength {
                        name: state.name.clone(),
                        expected: expected_weights,
                        actual: weight.len(),
                    });
                }

                let bias_vec = if bias.is_empty() {
                    vec![Fp::zero(); *out_channels]
                } else if bias.len() == *out_channels {
                    bias.clone()
                } else if bias.len() == 1 {
                    vec![bias[0]; *out_channels]
                } else {
                    return Err(InferenceWitnessError::BiasLength {
                        name: state.name.clone(),
                        expected: *out_channels,
                        actual: bias.len(),
                    });
                };

                let in_h = state.input_shape[2];
                let in_w = state.input_shape[3];
                let out_h = state.output_shape[2];
                let out_w = state.output_shape[3];

                let numerator_h = pad_top + pad_bottom + in_h;
                if numerator_h < kernel_size.0 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::out_height", state.name),
                        expected: kernel_size.0,
                        actual: numerator_h,
                    });
                }
                let numerator_w = pad_left + pad_right + in_w;
                if numerator_w < kernel_size.1 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::out_width", state.name),
                        expected: kernel_size.1,
                        actual: numerator_w,
                    });
                }
                let expected_out_h = (numerator_h - kernel_size.0) / stride.0 + 1;
                if expected_out_h != out_h {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::out_height", state.name),
                        expected: expected_out_h,
                        actual: out_h,
                    });
                }
                let expected_out_w = (numerator_w - kernel_size.1) / stride.1 + 1;
                if expected_out_w != out_w {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::out_width", state.name),
                        expected: expected_out_w,
                        actual: out_w,
                    });
                }

                let source = remap_source_name(
                    match proxy.source_layers.len() {
                        0 => MODEL_INPUT_ANCHOR.to_string(),
                        1 => proxy.source_layers[0].clone(),
                        _ => {
                            return Err(InferenceWitnessError::UnsupportedFanIn {
                                layer: state.name.clone(),
                                sources: proxy.source_layers.clone(),
                            })
                        }
                    },
                    chunk_aliases,
                );

                let mut weights_fp = weight.clone();
                if let Some(extra) = state.extra_inputs.get(&1) {
                    if extra.len() == weight.len() {
                        weights_fp = extra.clone();
                    } else if witness_verbose() {
                        println!(
                            "[witness] Conv {} extra_inputs[1] 长度不匹配: expected={} actual={}",
                            state.name,
                            weight.len(),
                            extra.len()
                        );
                    }
                }
                let mut bias_override = bias_vec.clone();
                if let Some(extra) = state.extra_inputs.get(&2) {
                    if extra.len() == bias_vec.len() {
                        bias_override = extra.clone();
                    } else if witness_verbose() {
                        println!(
                            "[witness] Conv {} extra_inputs[2] 长度不匹配: expected={} actual={}",
                            state.name,
                            bias_vec.len(),
                            extra.len()
                        );
                    }
                }

                conv_layers.push(ConvLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    dot_fp: Vec::new(),
                    dot_raw: Vec::new(),
                    poseidon_inputs: None,
                    weights: weights_fp,
                    bias: bias_override,
                    in_channels: *in_channels,
                    out_channels: *out_channels,
                    groups: *groups,
                    kernel: *kernel_size,
                    stride: *stride,
                    padding: *padding,
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    tile_row_offset: None,
                    tile_col_offset: None,
                    tile_row_range: None,
                    tile_col_range: None,
                    tile_input_shape: None,
                    tile_input_row_offset: None,
                    tile_input_col_offset: None,
                    tile_im2col: None,
                    conv_dot_only: false,
                });
            }
            LayerType::BatchNorm {
                gamma,
                beta,
                running_mean,
                running_var,
                epsilon,
            } => {
                let channels = running_mean.len();
                if channels == 0
                    || gamma.len() != channels
                    || beta.len() != channels
                    || running_var.len() != channels
                {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                if state.output_fp.len() % channels != 0 || state.output_fp.is_empty() {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                let channel_size = state.output_fp.len() / channels;
                if channel_size == 0 {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                let eps_fp = float_to_fp_local(*epsilon);
                let mut inv_std_vals = Vec::with_capacity(channels);
                let mut var_eps_vals = Vec::with_capacity(channels);
                let mut scale_entries = Vec::with_capacity(state.output_fp.len());
                let mut shift_entries = Vec::with_capacity(state.output_fp.len());
                for c in 0..channels {
                    let var_eps = running_var[c] + eps_fp;
                    var_eps_vals.push(var_eps);
                    let std = Option::<Fp>::from(var_eps.sqrt()).ok_or_else(|| {
                        InferenceWitnessError::NormSqrt {
                            layer: state.name.clone(),
                        }
                    })?;
                    let inv = Option::<Fp>::from(std.invert()).ok_or_else(|| {
                        InferenceWitnessError::NormNonInvertible {
                            layer: state.name.clone(),
                        }
                    })?;
                    inv_std_vals.push(inv);
                    let scale_val = gamma[c] * inv;
                    let shift_val = beta[c] - running_mean[c] * scale_val;
                    for _ in 0..channel_size {
                        scale_entries.push(scale_val);
                        shift_entries.push(shift_val);
                    }
                }
                let source = remap_source_name(
                    match proxy.source_layers.len() {
                        0 => MODEL_INPUT_ANCHOR.to_string(),
                        1 => proxy.source_layers[0].clone(),
                        _ => {
                            return Err(InferenceWitnessError::UnsupportedFanIn {
                                layer: state.name.clone(),
                                sources: proxy.source_layers.clone(),
                            })
                        }
                    },
                    chunk_aliases,
                );
                norm_layers.push(NormLayerData {
                    name: state.name.clone(),
                    kind: NormLayerKind::Batch,
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    mean: running_mean.clone(),
                    var: running_var.clone(),
                    inv_std: inv_std_vals,
                    var_eps: var_eps_vals,
                    scale: scale_entries,
                    shift: shift_entries,
                    epsilon: eps_fp,
                    channel_size,
                    channels,
                    source_layer: Some(source),
                    gamma: gamma.clone(),
                    beta: beta.clone(),
                    stats_locked: true,
                    prefer_quantized_stats: false,
                });
            }
            LayerType::InstanceNorm { gamma, beta, eps } => {
                let gamma_params = state
                    .extra_inputs
                    .get(&1)
                    .cloned()
                    .or_else(|| parse_attr_quantized_vec(&state.attrs, "gamma", quant_scale))
                    .unwrap_or_else(|| gamma.clone());
                let beta_params = state
                    .extra_inputs
                    .get(&2)
                    .cloned()
                    .or_else(|| parse_attr_quantized_vec(&state.attrs, "beta", quant_scale))
                    .unwrap_or_else(|| beta.clone());
                let channels = gamma_params.len();
                if channels == 0 || beta_params.len() != channels {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                if state.output_fp.len() % channels != 0 || state.output_fp.is_empty() {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                let channel_size = state.output_fp.len() / channels;
                if channel_size == 0 {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                let eps_value = parse_attr_f64(&state.attrs, "epsilon")
                    .or_else(|| parse_attr_f64(&state.attrs, "eps"))
                    .unwrap_or(*eps);
                let eps_fp = float_to_fp_local(eps_value);
                let active_input = state.input_fp.clone();

                let channel_sum_quantized =
                    parse_attr_i64_vec(&state.attrs, "channel_sum_quantized");
                let channel_sum_sq_quantized =
                    parse_attr_i64_vec(&state.attrs, "channel_sum_sq_quantized");
                let prefer_quantized_stats = channel_sum_quantized
                    .as_ref()
                    .map(|vals| vals.len() == channels)
                    .unwrap_or(false)
                    && channel_sum_sq_quantized
                        .as_ref()
                        .map(|vals| vals.len() == channels)
                        .unwrap_or(false);

                let recorded_mean = if prefer_quantized_stats {
                    None
                } else {
                    parse_attr_quantized_vec(&state.attrs, "running_mean", quant_scale)
                        .or_else(|| {
                            parse_attr_quantized_vec(&state.attrs, "channel_mean", quant_scale)
                        })
                        .or_else(|| state.extra_inputs.get(&3).cloned())
                };
                let recorded_var = if prefer_quantized_stats {
                    None
                } else {
                    parse_attr_quantized_vec(&state.attrs, "running_var", quant_scale)
                        .or_else(|| {
                            parse_attr_quantized_vec(&state.attrs, "channel_var", quant_scale)
                        })
                        .or_else(|| state.extra_inputs.get(&4).cloned())
                };
                // 对 InstanceNorm：即使存在“量化统计”，也仍然优先读取 witness 给出的 inv_std/var_eps 等，
                // 用于满足电路中的逐元素约束；避免进入阶段重算路径（会走 sqrt/invert，可能失败并导致 synthesis 失败）。
                let mut recorded_var_eps =
                    parse_attr_quantized_vec(&state.attrs, "channel_var_eps", quant_scale);
                let mut recorded_sqrt_var_eps =
                    parse_attr_quantized_vec(&state.attrs, "channel_sqrt_var_eps", quant_scale);
                let mut recorded_inv_std =
                    parse_attr_quantized_vec(&state.attrs, "channel_inv_std", quant_scale)
                        .or_else(|| parse_attr_quantized_vec(&state.attrs, "inv_std", quant_scale));
                let recorded_scale =
                    parse_attr_quantized_vec(&state.attrs, "channel_scale", quant_scale);
                let recorded_shift =
                    parse_attr_quantized_vec(&state.attrs, "channel_shift", quant_scale);
                let inv_size = Option::<Fp>::from(Fp::from(channel_size as u64).invert())
                    .ok_or_else(|| InferenceWitnessError::NormNonInvertible {
                        layer: state.name.clone(),
                    })?;
                let mut computed_mean = Vec::with_capacity(channels);
                let mut computed_var = Vec::with_capacity(channels);
                for c in 0..channels {
                    let start = c * channel_size;
                    let end = start + channel_size;
                    let slice = &active_input[start..end];
                    let sum = slice.iter().fold(Fp::zero(), |acc, &v| acc + v);
                    let mean = sum * inv_size;
                    computed_mean.push(mean);
                    let var_sum = slice.iter().fold(Fp::zero(), |acc, &v| {
                        let diff = v - mean;
                        acc + diff * diff
                    });
                    computed_var.push(var_sum * inv_size);
                }

                // InstanceNormalization 的约束会在域内累加 mean/var（norm_final / var_acc），
                // 因此这里强制采用由 `input_fp` 计算出的统计值，避免引入 float 侧记录的 running_* 导致不一致。
                let mean_vals = computed_mean.clone();
                let var_vals = computed_var.clone();

                let mut inv_std_locked = recorded_inv_std
                    .as_ref()
                    .map(|vals| vals.len() == channels)
                    .unwrap_or(false);
                let mut sqrt_locked = recorded_sqrt_var_eps
                    .as_ref()
                    .map(|vals| vals.len() == channels)
                    .unwrap_or(false);
                let mut var_eps_locked = recorded_var_eps
                    .as_ref()
                    .map(|vals| vals.len() == channels)
                    .unwrap_or(false);
                if prefer_quantized_stats {
                    inv_std_locked = false;
                    sqrt_locked = false;
                    var_eps_locked = false;
                }
                let mut stats_locked = false;
                // 注：电路只约束 `var_raw`（由 input/mean 累加得到）以及 `inv_std^2 * var_eps = 1`，
                // 不约束 `var_eps == var_raw + eps`。因此这里优先使用 witness 侧给出的 `channel_inv_std`
                // 来保证 `out = (inp-mean)*inv_std*gamma + beta` 能通过；`var_eps` 则从 `inv_std` 反推以满足约束。
                //
                // 这样可以避免在域内对 `var_raw + eps` 求 sqrt 失败导致 `inv_std` 退化为 1，从而触发 synthesis 失败。
                let (mut inv_std_vals, mut var_eps_vals) = if let Some(inv_list) =
                    recorded_inv_std.take()
                {
                    if inv_list.len() != channels {
                        return Err(InferenceWitnessError::NormChannelMismatch {
                            layer: state.name.clone(),
                        });
                    }
                    let mut var_eps_vals = Vec::with_capacity(channels);
                    for inv in &inv_list {
                        let inv_sq = *inv * *inv;
                        let var_eps = Option::<Fp>::from(inv_sq.invert()).unwrap_or_else(|| {
                            eprintln!(
                                "⚠️  InstanceNorm 层 `{}` 无法根据 inv_std 反推 var_eps，使用 1",
                                state.name
                            );
                            Fp::one()
                        });
                        var_eps_vals.push(var_eps);
                    }
                    stats_locked = inv_std_locked || sqrt_locked || var_eps_locked;
                    (inv_list, var_eps_vals)
                } else if let Some(sqrt_vals) = recorded_sqrt_var_eps.take() {
                    if sqrt_vals.len() == channels {
                        let mut inv_vals = Vec::with_capacity(channels);
                        let mut var_eps_vals = Vec::with_capacity(channels);
                        for value in &sqrt_vals {
                            let inv = Option::<Fp>::from(value.invert()).unwrap_or_else(|| {
                                eprintln!(
                                    "⚠️  InstanceNorm 层 `{}` 的 channel_sqrt_var_eps 含不可逆元素，使用 1",
                                    state.name
                                );
                                Fp::one()
                            });
                            inv_vals.push(inv);
                            // var_eps = (sqrt_var_eps)^2
                            var_eps_vals.push(*value * *value);
                        }
                        stats_locked = sqrt_locked;
                        (inv_vals, var_eps_vals)
                    } else {
                        (Vec::new(), Vec::new())
                    }
                } else if let Some(var_eps) = recorded_var_eps.take() {
                    if var_eps.len() != channels {
                        (Vec::new(), Vec::new())
                    } else {
                        let mut inv_vals = Vec::with_capacity(channels);
                        let mut var_eps_vals = Vec::with_capacity(channels);
                        for value in var_eps {
                            let inv = Option::<Fp>::from(value.sqrt())
                                .and_then(|root| Option::<Fp>::from(root.invert()))
                                .unwrap_or_else(|| {
                                    eprintln!(
                                        "⚠️  InstanceNorm 层 `{}` 的 channel_var_eps 无法求平方根，使用 1",
                                        state.name
                                    );
                                    Fp::one()
                                });
                            inv_vals.push(inv);
                            var_eps_vals.push(value);
                        }
                        stats_locked = var_eps_locked;
                        (inv_vals, var_eps_vals)
                    }
                } else {
                    let mut inv_vals = Vec::with_capacity(channels);
                    let mut var_eps_vals = Vec::with_capacity(channels);
                    for c in 0..channels {
                        let var_eps_raw = var_vals[c] + eps_fp;
                        let (inv_std, stored_var_eps) = match Option::<Fp>::from(var_eps_raw.sqrt())
                        {
                            Some(root) => match Option::<Fp>::from(root.invert()) {
                                Some(inv_root) => (inv_root, var_eps_raw),
                                None => (Fp::one(), Fp::one()),
                            },
                            None => (Fp::one(), Fp::one()),
                        };
                        inv_vals.push(inv_std);
                        var_eps_vals.push(stored_var_eps);
                    }
                    stats_locked = false;
                    (inv_vals, var_eps_vals)
                };

                if inv_std_vals.len() != channels || var_eps_vals.len() != channels {
                    inv_std_vals.clear();
                    var_eps_vals.clear();
                    for c in 0..channels {
                        let var_eps_raw = var_vals[c] + eps_fp;
                        let (inv_std, stored_var_eps) = match Option::<Fp>::from(var_eps_raw.sqrt())
                        {
                            Some(root) => match Option::<Fp>::from(root.invert()) {
                                Some(inv_root) => (inv_root, var_eps_raw),
                                None => (Fp::one(), Fp::one()),
                            },
                            None => (Fp::one(), Fp::one()),
                        };
                        inv_std_vals.push(inv_std);
                        var_eps_vals.push(stored_var_eps);
                    }
                    stats_locked = false;
                }

                let mut scale_entries = if let Some(recorded) = recorded_scale {
                    recorded
                } else {
                    Vec::with_capacity(state.output_fp.len())
                };
                let mut shift_entries = if let Some(recorded) = recorded_shift {
                    recorded
                } else {
                    Vec::with_capacity(state.output_fp.len())
                };
                // 为避免 recorded scale/shift 与 (mean, inv_std, gamma, beta) 不一致，这里总是重算。
                scale_entries.clear();
                shift_entries.clear();
                for c in 0..channels {
                    let scale_val = gamma_params[c] * inv_std_vals[c];
                    let shift_val = beta_params[c] - mean_vals[c] * scale_val;
                    for _ in 0..channel_size {
                        scale_entries.push(scale_val);
                        shift_entries.push(shift_val);
                    }
                }
                let source = remap_source_name(
                    match proxy.source_layers.len() {
                        0 => MODEL_INPUT_ANCHOR.to_string(),
                        1 => proxy.source_layers[0].clone(),
                        _ => {
                            return Err(InferenceWitnessError::UnsupportedFanIn {
                                layer: state.name.clone(),
                                sources: proxy.source_layers.clone(),
                            })
                        }
                    },
                    chunk_aliases,
                );
                let layer_entry = NormLayerData {
                    name: state.name.clone(),
                    kind: NormLayerKind::Instance,
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: active_input,
                    output_fp: state.output_fp.clone(),
                    mean: mean_vals,
                    var: var_vals,
                    inv_std: inv_std_vals,
                    var_eps: var_eps_vals,
                    scale: scale_entries,
                    shift: shift_entries,
                    epsilon: eps_fp,
                    channel_size,
                    channels,
                    source_layer: Some(source),
                    gamma: gamma_params.clone(),
                    beta: beta_params.clone(),
                    stats_locked,
                    prefer_quantized_stats,
                };
                if stage_norm_debug() && !stats_locked {
                    println!(
                        "[witness] norm {} stats_locked=false (inv_std_locked={}, sqrt_locked={}, var_eps_locked={})",
                        layer_entry.name, inv_std_locked, sqrt_locked, var_eps_locked
                    );
                }
                norm_layers.push(layer_entry);
            }
            LayerType::LayerNorm {
                gamma,
                beta,
                epsilon,
            } => {
                if gamma.len() != beta.len() || gamma.is_empty() {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                let channel_size = gamma.len();
                if channel_size == 0 || state.output_fp.len() % channel_size != 0 {
                    return Err(InferenceWitnessError::NormChannelMismatch {
                        layer: state.name.clone(),
                    });
                }
                let channels = state.output_fp.len() / channel_size;
                let eps_fp = float_to_fp_local(*epsilon);
                let active_input = state.input_fp.clone();
                let inv_size = Option::<Fp>::from(Fp::from(channel_size as u64).invert())
                    .ok_or_else(|| InferenceWitnessError::NormNonInvertible {
                        layer: state.name.clone(),
                    })?;
                let mut mean_vals = Vec::with_capacity(channels);
                let mut var_vals = Vec::with_capacity(channels);
                let mut inv_std_vals = Vec::with_capacity(channels);
                let mut var_eps_vals = Vec::with_capacity(channels);
                let mut scale_entries = Vec::with_capacity(state.output_fp.len());
                let mut shift_entries = Vec::with_capacity(state.output_fp.len());
                for c in 0..channels {
                    let start = c * channel_size;
                    let end = start + channel_size;
                    let slice = &active_input[start..end];
                    let sum = slice.iter().fold(Fp::zero(), |acc, &v| acc + v);
                    let mean = sum * inv_size;
                    mean_vals.push(mean);
                    let var_sum = slice.iter().fold(Fp::zero(), |acc, &v| {
                        let diff = v - mean;
                        acc + diff * diff
                    });
                    let var = var_sum * inv_size;
                    var_vals.push(var);
                    let var_eps = var + eps_fp;
                    var_eps_vals.push(var_eps);
                    let std = var_eps.sqrt().unwrap_or_else(|| {
                        eprintln!(
                            "⚠️  LayerNorm 层 `{}` 计算 sqrt 失败，使用 1 作为近似",
                            state.name
                        );
                        Fp::one()
                    });
                    let inv = std.invert().unwrap_or_else(|| {
                        eprintln!(
                            "⚠️  LayerNorm 层 `{}` 计算倒数失败，使用 1 作为近似",
                            state.name
                        );
                        Fp::one()
                    });
                    inv_std_vals.push(inv);
                    for offset in 0..channel_size {
                        let gamma_val = gamma[offset];
                        let beta_val = beta[offset];
                        let scale_val = gamma_val * inv;
                        let shift_val = beta_val - mean * scale_val;
                        scale_entries.push(scale_val);
                        shift_entries.push(shift_val);
                    }
                }
                let source = remap_source_name(
                    match proxy.source_layers.len() {
                        0 => MODEL_INPUT_ANCHOR.to_string(),
                        1 => proxy.source_layers[0].clone(),
                        _ => {
                            return Err(InferenceWitnessError::UnsupportedFanIn {
                                layer: state.name.clone(),
                                sources: proxy.source_layers.clone(),
                            })
                        }
                    },
                    chunk_aliases,
                );
                norm_layers.push(NormLayerData {
                    name: state.name.clone(),
                    kind: NormLayerKind::Layer,
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: active_input,
                    output_fp: state.output_fp.clone(),
                    mean: mean_vals,
                    var: var_vals,
                    inv_std: inv_std_vals,
                    var_eps: var_eps_vals,
                    scale: scale_entries,
                    shift: shift_entries,
                    epsilon: eps_fp,
                    channel_size,
                    channels,
                    source_layer: Some(source),
                    gamma: gamma.clone(),
                    beta: beta.clone(),
                    stats_locked: false,
                    prefer_quantized_stats: false,
                });
            }
            LayerType::ReLU => {
                let source = remap_source_name(
                    proxy.source_layers.get(0).cloned().ok_or_else(|| {
                        InferenceWitnessError::MissingSource {
                            layer: state.name.clone(),
                        }
                    })?,
                    chunk_aliases,
                );
                if proxy.source_layers.len() > 1 {
                    return Err(InferenceWitnessError::UnsupportedFanIn {
                        layer: state.name.clone(),
                        sources: proxy.source_layers.clone(),
                    });
                }
                relu_layers.push(ReluLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    source_linear: Some(source),
                });
            }
            LayerType::Softmax => {
                let source = remap_source_name(
                    proxy.source_layers.get(0).cloned().ok_or_else(|| {
                        InferenceWitnessError::SoftmaxMissingSource {
                            layer: state.name.clone(),
                        }
                    })?,
                    chunk_aliases,
                );
                if proxy.source_layers.len() > 1 {
                    return Err(InferenceWitnessError::UnsupportedFanIn {
                        layer: state.name.clone(),
                        sources: proxy.source_layers.clone(),
                    });
                }
                softmax_layers.push(SoftmaxLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    source_layer: Some(source),
                });
            }
            LayerType::Add { lhs, rhs } => {
                let lhs_kind = operand_kind_from_element(lhs, idx, proxy_layers)?;
                let rhs_kind = operand_kind_from_element(rhs, idx, proxy_layers)?;
                let lhs_base = resolve_operand_values_with_extras(
                    lhs,
                    0,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let rhs_base = resolve_operand_values_with_extras(
                    rhs,
                    1,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let lhs_values =
                    expand_operand_values(&lhs_base, state.output_fp.len(), &state.name)?;
                let rhs_values =
                    expand_operand_values(&rhs_base, state.output_fp.len(), &state.name)?;
                elementwise_layers.push(ElementwiseLayerData {
                    name: state.name.clone(),
                    op: ElementwiseOpKind::Add,
                    lhs_kind,
                    rhs_kind,
                    lhs_values,
                    rhs_values,
                    output_fp: state.output_fp.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                });
            }
            LayerType::Sub { lhs, rhs } => {
                let lhs_kind = operand_kind_from_element(lhs, idx, proxy_layers)?;
                let rhs_kind = operand_kind_from_element(rhs, idx, proxy_layers)?;
                let lhs_base = resolve_operand_values_with_extras(
                    lhs,
                    0,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let rhs_base = resolve_operand_values_with_extras(
                    rhs,
                    1,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let lhs_values =
                    expand_operand_values(&lhs_base, state.output_fp.len(), &state.name)?;
                let rhs_values =
                    expand_operand_values(&rhs_base, state.output_fp.len(), &state.name)?;
                elementwise_layers.push(ElementwiseLayerData {
                    name: state.name.clone(),
                    op: ElementwiseOpKind::Sub,
                    lhs_kind,
                    rhs_kind,
                    lhs_values,
                    rhs_values,
                    output_fp: state.output_fp.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                });
            }
            LayerType::Mul { lhs, rhs } => {
                let lhs_kind = operand_kind_from_element(lhs, idx, proxy_layers)?;
                let rhs_kind = operand_kind_from_element(rhs, idx, proxy_layers)?;
                let lhs_base = resolve_operand_values_with_extras(
                    lhs,
                    0,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let rhs_base = resolve_operand_values_with_extras(
                    rhs,
                    1,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let lhs_values =
                    expand_operand_values(&lhs_base, state.output_fp.len(), &state.name)?;
                let rhs_values =
                    expand_operand_values(&rhs_base, state.output_fp.len(), &state.name)?;
                elementwise_layers.push(ElementwiseLayerData {
                    name: state.name.clone(),
                    op: ElementwiseOpKind::Mul,
                    lhs_kind,
                    rhs_kind,
                    lhs_values,
                    rhs_values,
                    output_fp: state.output_fp.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                });
            }
            LayerType::Div { lhs, rhs } => {
                let lhs_kind = operand_kind_from_element(lhs, idx, proxy_layers)?;
                let rhs_kind = operand_kind_from_element(rhs, idx, proxy_layers)?;
                let lhs_base = resolve_operand_values_with_extras(
                    lhs,
                    0,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let rhs_base = resolve_operand_values_with_extras(
                    rhs,
                    1,
                    idx,
                    state,
                    layer_states,
                    &model_input_fp,
                )?;
                let lhs_values =
                    expand_operand_values(&lhs_base, state.output_fp.len(), &state.name)?;
                let rhs_values =
                    expand_operand_values(&rhs_base, state.output_fp.len(), &state.name)?;
                elementwise_layers.push(ElementwiseLayerData {
                    name: state.name.clone(),
                    op: ElementwiseOpKind::Div,
                    lhs_kind,
                    rhs_kind,
                    lhs_values,
                    rhs_values,
                    output_fp: state.output_fp.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                });
            }
            LayerType::MaxPool {
                kernel_size,
                stride,
            } => {
                if state.input_shape.len() < 4 || state.output_shape.len() < 4 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: state.name.clone(),
                        expected: 4,
                        actual: state.input_shape.len(),
                    });
                }
                let in_h = state.input_shape[2];
                let in_w = state.input_shape[3];
                if state.output_shape.len() < 4 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: state.name.clone(),
                        expected: 4,
                        actual: state.output_shape.len(),
                    });
                }
                let out_channels = state.output_shape[1];
                let out_h = state.output_shape[2];
                let out_w = state.output_shape[3];
                if state.output_fp.len() != out_channels * out_h * out_w {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::maxpool_output", state.name),
                        expected: out_channels * out_h * out_w,
                        actual: state.output_fp.len(),
                    });
                }
                let kernel_h = kernel_size.0.max(1);
                let kernel_w = kernel_size.1.max(1);
                let stride_h = stride.0.max(1);
                let stride_w = stride.1.max(1);
                let total_windows = out_channels * out_h * out_w;
                let mut selected: Vec<usize> = Vec::with_capacity(total_windows);
                for c in 0..out_channels {
                    for oh in 0..out_h {
                        for ow in 0..out_w {
                            let out_index = ((c * out_h) + oh) * out_w + ow;
                            let expected_raw =
                                state.raw_output.get(out_index).copied().unwrap_or(0);
                            let out_val = state.output_fp[out_index];
                            let mut chosen = 0usize;
                            let mut found = false;
                            for kh in 0..kernel_h {
                                for kw in 0..kernel_w {
                                    let ih = oh * stride_h + kh;
                                    let iw = ow * stride_w + kw;
                                    let mut raw_val = 0i64;
                                    let mut fp_val = Fp::zero();
                                    if ih < in_h && iw < in_w {
                                        let input_idx = ((c * in_h + ih) * in_w) + iw;
                                        raw_val =
                                            state.raw_input.get(input_idx).copied().unwrap_or(0);
                                        fp_val =
                                            state.input_fp.get(input_idx).copied().ok_or_else(
                                                || InferenceWitnessError::DimMismatch {
                                                    name: state.name.clone(),
                                                    expected: state.input_fp.len(),
                                                    actual: input_idx + 1,
                                                },
                                            )?;
                                    }
                                    if raw_val == expected_raw {
                                        chosen = kh * kernel_w + kw;
                                        found = true;
                                        break;
                                    }
                                    if !found && fp_val == out_val {
                                        chosen = kh * kernel_w + kw;
                                        found = true;
                                    }
                                }
                                if found {
                                    break;
                                }
                            }
                            if !found {
                                chosen = 0;
                            }
                            selected.push(chosen);
                        }
                    }
                }
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                if stage_pool_debug() {
                    println!(
                        "[stage-pool-debug] maxpool layer={} source_layer={}",
                        state.name, source
                    );
                }
                maxpool_layers.push(MaxPoolLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    kernel: *kernel_size,
                    stride: *stride,
                    padding: (0, 0, 0, 0),
                    selected_indices: selected,
                    tile_output_row_offset: 0,
                    tile_output_col_offset: 0,
                    tile_input_row_offset: 0,
                    tile_input_col_offset: 0,
                    source_layer: Some(source),
                });
            }
            LayerType::Clip { min, max } => {
                let source = remap_source_name(
                    pick_primary_tensor_source(proxy_layers, &proxy.source_layers)
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                clip_layers.push(ClipLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    min: float_to_fp_local(*min),
                    max: float_to_fp_local(*max),
                    source_layer: Some(source),
                });
            }
            LayerType::Sigmoid | LayerType::Tanh | LayerType::GELU => {
                if state.input_fp.len() != state.output_fp.len() {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::activation_len", state.name),
                        expected: state.input_fp.len(),
                        actual: state.output_fp.len(),
                    });
                }
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                let kind = match proxy.layer_type {
                    LayerType::Sigmoid => ActivationKind::Sigmoid,
                    LayerType::Tanh => ActivationKind::Tanh,
                    LayerType::GELU => ActivationKind::Gelu,
                    _ => unreachable!(),
                };
                activation_layers.push(ActivationLayerData {
                    name: state.name.clone(),
                    kind,
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    source_layer: Some(source),
                });
            }
            LayerType::Dropout { .. } => {
                if state.input_fp.len() != state.output_fp.len() {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::dropout", state.name),
                        expected: state.input_fp.len(),
                        actual: state.output_fp.len(),
                    });
                }
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                flatten_layers.push(FlattenLayerData {
                    name: state.name.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    permutation: build_identity_permutation(state.input_fp.len()),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::Transpose { perm } => {
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                let permutation = build_transpose_permutation(
                    &state.input_shape,
                    &state.output_shape,
                    perm,
                    &state.name,
                )?;
                flatten_layers.push(FlattenLayerData {
                    name: state.name.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    permutation,
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::Squeeze { axes } => {
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                let permutation = build_squeeze_permutation(
                    &state.input_shape,
                    &state.output_shape,
                    axes,
                    &state.name,
                )?;
                flatten_layers.push(FlattenLayerData {
                    name: state.name.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    permutation,
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::Unsqueeze { axes } => {
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                let permutation = build_unsqueeze_permutation(
                    &state.input_shape,
                    &state.output_shape,
                    axes,
                    &state.name,
                )?;
                flatten_layers.push(FlattenLayerData {
                    name: state.name.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    permutation,
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::Constant => {
                constant_layers.push(ConstantLayerData {
                    name: state.name.clone(),
                    raw_output: state.raw_output.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::AvgPool {
                kernel_size,
                stride,
                padding,
            } => {
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                let mut kernel = *kernel_size;
                let mut stride_val = *stride;
                let mut padding_val = *padding;
                if state
                    .attrs
                    .get("output_size")
                    .and_then(JsonValue::as_array)
                    .is_some()
                {
                    if state.input_shape.len() >= 4 && state.output_shape.len() >= 4 {
                        let in_h = state.input_shape[2];
                        let in_w = state.input_shape[3];
                        let out_h = state.output_shape[2];
                        let out_w = state.output_shape[3];
                        if out_h == 0 || out_w == 0 {
                            return Err(InferenceWitnessError::DimMismatch {
                                name: format!("{}::adaptive_out", state.name),
                                expected: 1,
                                actual: 0,
                            });
                        }
                        if in_h % out_h != 0 || in_w % out_w != 0 {
                            return Err(InferenceWitnessError::DimMismatch {
                                name: format!("{}::adaptive_kernel", state.name),
                                expected: in_h,
                                actual: out_h,
                            });
                        }
                        kernel = (in_h / out_h, in_w / out_w);
                        stride_val = kernel;
                        padding_val = (0, 0, 0, 0);
                    }
                }
                let count_include_pad = state
                    .attrs
                    .get("count_include_pad")
                    .and_then(JsonValue::as_i64)
                    .map(|v| v != 0)
                    .unwrap_or(false);
                avgpool_layers.push(AvgPoolLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    kernel,
                    stride: stride_val,
                    padding: padding_val,
                    count_include_pad,
                    tile_output_row_offset: 0,
                    tile_output_col_offset: 0,
                    tile_input_row_offset: 0,
                    tile_input_col_offset: 0,
                    source_layer: Some(source),
                });
            }
            LayerType::Split => {
                let rank = state.input_shape.len();
                if rank == 0 || state.output_shape.len() != rank {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::split_rank", state.name),
                        expected: state.input_shape.len(),
                        actual: state.output_shape.len(),
                    });
                }
                let axis_raw = state
                    .attrs
                    .get("axis")
                    .or_else(|| state.attrs.get("dim"))
                    .and_then(JsonValue::as_i64)
                    .ok_or_else(|| InferenceWitnessError::SplitMissingMeta {
                        layer: state.name.clone(),
                    })?;
                let axis = if axis_raw < 0 {
                    let adj = rank as i64 + axis_raw;
                    if adj < 0 {
                        return Err(InferenceWitnessError::SplitShapeMismatch {
                            layer: state.name.clone(),
                            reason: format!("axis {axis_raw} 越界"),
                        });
                    }
                    adj as usize
                } else {
                    axis_raw as usize
                };
                if axis >= rank {
                    return Err(InferenceWitnessError::SplitShapeMismatch {
                        layer: state.name.clone(),
                        reason: format!("axis {axis} 超出 rank {rank}"),
                    });
                }
                let axis_len = *state.input_shape.get(axis).ok_or_else(|| {
                    InferenceWitnessError::SplitShapeMismatch {
                        layer: state.name.clone(),
                        reason: "缺少输入维度".into(),
                    }
                })?;
                let chunk = *state.output_shape.get(axis).ok_or_else(|| {
                    InferenceWitnessError::SplitShapeMismatch {
                        layer: state.name.clone(),
                        reason: "缺少输出维度".into(),
                    }
                })?;
                if chunk == 0 || chunk > axis_len {
                    return Err(InferenceWitnessError::SplitShapeMismatch {
                        layer: state.name.clone(),
                        reason: format!("输出维度 {} 不合法", chunk),
                    });
                }
                let chunks = state
                    .attrs
                    .get("chunks")
                    .and_then(JsonValue::as_i64)
                    .map(|v| v.max(1) as usize)
                    .unwrap_or_else(|| axis_len / chunk);
                if chunks == 0 || chunks * chunk != axis_len {
                    return Err(InferenceWitnessError::SplitShapeMismatch {
                        layer: state.name.clone(),
                        reason: format!("分块数量 {} 无法覆盖轴长度 {}", chunks, axis_len),
                    });
                }
                let offset = if let Some(idx) = state.attrs.get("index").and_then(JsonValue::as_i64)
                {
                    let index_usize = idx.max(0) as usize;
                    index_usize * chunk
                } else if let Some(start) = state.attrs.get("start").and_then(JsonValue::as_i64) {
                    start.max(0) as usize
                } else {
                    return Err(InferenceWitnessError::SplitMissingMeta {
                        layer: state.name.clone(),
                    });
                };
                if offset + chunk > axis_len {
                    return Err(InferenceWitnessError::SplitShapeMismatch {
                        layer: state.name.clone(),
                        reason: format!(
                            "offset {} + chunk {} 超出轴长度 {}",
                            offset, chunk, axis_len
                        ),
                    });
                }
                let outer = if axis == 0 {
                    1
                } else {
                    state.output_shape[..axis].iter().product()
                };
                let inner = if axis + 1 >= rank {
                    1
                } else {
                    state.output_shape[axis + 1..].iter().product()
                };
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );

                split_layers.push(SplitLayerData {
                    name: state.name.clone(),
                    axis,
                    axis_len,
                    offset,
                    length: chunk,
                    outer,
                    inner,
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                });
            }
            LayerType::Flatten => {
                let len_in = state.input_fp.len();
                let len_out = state.output_fp.len();
                if len_in != len_out {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::flatten_len", state.name),
                        expected: len_in,
                        actual: len_out,
                    });
                }
                let source = remap_source_name(
                    proxy
                        .source_layers
                        .get(0)
                        .cloned()
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                flatten_layers.push(FlattenLayerData {
                    name: state.name.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    permutation: (0..len_out).collect(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::Reshape { .. } => {
                let len_in = state.input_fp.len();
                let len_out = state.output_fp.len();
                if len_in != len_out {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::reshape_len", state.name),
                        expected: len_in,
                        actual: len_out,
                    });
                }
                let source = remap_source_name(
                    pick_primary_tensor_source(proxy_layers, &proxy.source_layers)
                        .unwrap_or_else(|| MODEL_INPUT_ANCHOR.to_string()),
                    chunk_aliases,
                );
                flatten_layers.push(FlattenLayerData {
                    name: state.name.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    source_layer: Some(source),
                    permutation: (0..len_out).collect(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                });
            }
            LayerType::Concat => {
                if state.output_shape.is_empty() {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::output_shape", state.name),
                        expected: 1,
                        actual: 0,
                    });
                }
                let axis_attr = state
                    .attrs
                    .get("axis")
                    .or_else(|| state.attrs.get("dim"))
                    .and_then(|v| v.as_i64());
                let Some(axis_raw) = axis_attr else {
                    return Err(InferenceWitnessError::ConcatMissingAxis {
                        layer: state.name.clone(),
                    });
                };
                let rank = state.output_shape.len();
                let axis = if axis_raw < 0 {
                    let adj = rank as i64 + axis_raw;
                    if adj < 0 {
                        return Err(InferenceWitnessError::ConcatShapeMismatch {
                            layer: state.name.clone(),
                            reason: format!("axis {axis_raw} 越界"),
                        });
                    }
                    adj as usize
                } else {
                    axis_raw as usize
                };
                if axis >= rank {
                    return Err(InferenceWitnessError::ConcatShapeMismatch {
                        layer: state.name.clone(),
                        reason: format!("axis {axis} 超出 rank {rank}"),
                    });
                }
                let inner = if axis + 1 >= rank {
                    1
                } else {
                    state.output_shape[axis + 1..].iter().product()
                };
                let outer = if axis == 0 {
                    1
                } else {
                    state.output_shape[..axis].iter().product()
                };
                if proxy.source_layers.is_empty() {
                    return Err(InferenceWitnessError::UnsupportedFanIn {
                        layer: state.name.clone(),
                        sources: Vec::new(),
                    });
                }
                let mut segments = Vec::with_capacity(proxy.source_layers.len());
                let mut axis_sum = 0usize;
                for source in &proxy.source_layers {
                    let Some(src_idx) = layer_lookup.get(source) else {
                        return Err(InferenceWitnessError::MissingSource {
                            layer: source.clone(),
                        });
                    };
                    let Some(src_state) = layer_states.get(*src_idx) else {
                        return Err(InferenceWitnessError::MissingSource {
                            layer: source.clone(),
                        });
                    };
                    if src_state.output_shape.len() != rank {
                        return Err(InferenceWitnessError::DimMismatch {
                            name: format!("{}::concat_rank", state.name),
                            expected: rank,
                            actual: src_state.output_shape.len(),
                        });
                    }
                    for (dim_idx, (expected, actual)) in state
                        .output_shape
                        .iter()
                        .zip(src_state.output_shape.iter())
                        .enumerate()
                    {
                        if dim_idx == axis {
                            continue;
                        }
                        if expected != actual {
                            return Err(InferenceWitnessError::ConcatShapeMismatch {
                                layer: state.name.clone(),
                                reason: format!(
                                    "维度 {} 不一致 ({} vs {})",
                                    dim_idx, expected, actual
                                ),
                            });
                        }
                    }
                    let axis_len = src_state.output_shape[axis];
                    axis_sum += axis_len;
                    let expected_len = outer * axis_len * inner;
                    if src_state.output_fp.len() != expected_len {
                        return Err(InferenceWitnessError::DimMismatch {
                            name: format!("{}::concat_input", state.name),
                            expected: expected_len,
                            actual: src_state.output_fp.len(),
                        });
                    }
                    let mapped_source = remap_source_name(source.clone(), chunk_aliases);
                    segments.push(ConcatSegmentData {
                        source_layer: mapped_source,
                        axis_len,
                        source_shape: src_state.output_shape.clone(),
                    });
                }
                if axis_sum != state.output_shape[axis] {
                    return Err(InferenceWitnessError::ConcatShapeMismatch {
                        layer: state.name.clone(),
                        reason: format!(
                            "axis 维度求和 {} != 输出维度 {}",
                            axis_sum, state.output_shape[axis]
                        ),
                    });
                }
                concat_layers.push(ConcatLayerData {
                    name: state.name.clone(),
                    axis,
                    outer,
                    inner,
                    raw_output: state.raw_output.clone(),
                    output_fp: state.output_fp.clone(),
                    output_shape: state.output_shape.clone(),
                    segments,
                });
            }
            LayerType::Pad { pads, pad_value } => {
                if state.input_shape.is_empty() || state.output_shape.is_empty() {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: state.name.clone(),
                        expected: 1,
                        actual: 0,
                    });
                }
                let rank = state.input_shape.len();
                if state.output_shape.len() != rank {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::pad_rank", state.name),
                        expected: rank,
                        actual: state.output_shape.len(),
                    });
                }
                if pads.len() != rank * 2 {
                    return Err(InferenceWitnessError::DimMismatch {
                        name: format!("{}::pads", state.name),
                        expected: rank * 2,
                        actual: pads.len(),
                    });
                }
                let mut pad_pairs = Vec::with_capacity(rank);
                for dim in 0..rank {
                    let before = pads[dim];
                    let after = pads[dim + rank];
                    let expected = state.input_shape[dim] + before + after;
                    if expected != state.output_shape[dim] {
                        return Err(InferenceWitnessError::DimMismatch {
                            name: format!("{}::pad_dim_{}", state.name, dim),
                            expected,
                            actual: state.output_shape[dim],
                        });
                    }
                    pad_pairs.push((before, after));
                }
                let source = remap_source_name(
                    match proxy.source_layers.len() {
                        0 => MODEL_INPUT_ANCHOR.to_string(),
                        1 => proxy.source_layers[0].clone(),
                        _ => {
                            return Err(InferenceWitnessError::UnsupportedFanIn {
                                layer: state.name.clone(),
                                sources: proxy.source_layers.clone(),
                            })
                        }
                    },
                    chunk_aliases,
                );
                padding_layers.push(PaddingLayerData {
                    name: state.name.clone(),
                    raw_input: state.raw_input.clone(),
                    raw_output: state.raw_output.clone(),
                    input_fp: state.input_fp.clone(),
                    output_fp: state.output_fp.clone(),
                    input_shape: state.input_shape.clone(),
                    output_shape: state.output_shape.clone(),
                    pads: pad_pairs,
                    pad_value: *pad_value,
                    source_layer: Some(source),
                });
            }
            other => {
                return Err(InferenceWitnessError::UnsupportedLayer {
                    layer_type: other.kind_name(),
                })
            }
        }
    }

    Ok((
        linear_layers,
        conv_layers,
        norm_layers,
        relu_layers,
        softmax_layers,
        elementwise_layers,
        clip_layers,
        maxpool_layers,
        avgpool_layers,
        flatten_layers,
        padding_layers,
        concat_layers,
        split_layers,
        activation_layers,
        constant_layers,
        passthrough_layers,
    ))
}

fn build_identity_permutation(len: usize) -> Vec<usize> {
    (0..len).collect()
}

fn build_transpose_permutation(
    input_shape: &[usize],
    output_shape: &[usize],
    perm: &[usize],
    layer: &str,
) -> Result<Vec<usize>, InferenceWitnessError> {
    let rank = input_shape.len();
    if rank == 0 || output_shape.len() != rank {
        return Err(InferenceWitnessError::DimMismatch {
            name: format!("{}::transpose_rank", layer),
            expected: rank,
            actual: output_shape.len(),
        });
    }
    let perm_use = if perm.is_empty() {
        (0..rank).rev().collect::<Vec<_>>()
    } else {
        perm.to_vec()
    };
    if perm_use.len() != rank {
        return Err(InferenceWitnessError::DimMismatch {
            name: format!("{}::transpose_perm", layer),
            expected: rank,
            actual: perm_use.len(),
        });
    }
    let mut seen = vec![false; rank];
    for &axis in &perm_use {
        if axis >= rank || seen[axis] {
            return Err(InferenceWitnessError::DimMismatch {
                name: format!("{}::transpose_perm", layer),
                expected: rank,
                actual: axis,
            });
        }
        seen[axis] = true;
    }
    for (out_dim, &axis) in output_shape.iter().zip(perm_use.iter()) {
        if input_shape[axis] != *out_dim {
            return Err(InferenceWitnessError::DimMismatch {
                name: format!("{}::transpose_dim", layer),
                expected: input_shape[axis],
                actual: *out_dim,
            });
        }
    }
    let mut inv_perm = vec![0usize; rank];
    for (idx, &axis) in perm_use.iter().enumerate() {
        inv_perm[axis] = idx;
    }
    let in_strides = compute_strides_local(input_shape);
    let out_strides = compute_strides_local(output_shape);
    let total: usize = output_shape.iter().product();
    let mut permutation = Vec::with_capacity(total);
    for idx in 0..total {
        let coord_out = unravel_index_local(idx, &out_strides, output_shape);
        let mut coord_in = vec![0usize; rank];
        for axis in 0..rank {
            coord_in[axis] = coord_out[inv_perm[axis]];
        }
        let src_idx = ravel_index_local(&coord_in, &in_strides);
        permutation.push(src_idx);
    }
    Ok(permutation)
}

fn build_squeeze_permutation(
    input_shape: &[usize],
    output_shape: &[usize],
    axes: &[i64],
    layer: &str,
) -> Result<Vec<usize>, InferenceWitnessError> {
    let rank_in = input_shape.len();
    let normalized = normalize_axes(axes, rank_in, layer)?;
    if rank_in.saturating_sub(normalized.len()) != output_shape.len() {
        return Err(InferenceWitnessError::DimMismatch {
            name: format!("{}::squeeze_rank", layer),
            expected: rank_in - normalized.len(),
            actual: output_shape.len(),
        });
    }
    let axis_set: HashSet<usize> = normalized.into_iter().collect();
    for &axis in &axis_set {
        if input_shape.get(axis).copied().unwrap_or(0) != 1 {
            return Err(InferenceWitnessError::DimMismatch {
                name: format!("{}::squeeze_axis", layer),
                expected: 1,
                actual: input_shape.get(axis).copied().unwrap_or(0),
            });
        }
    }
    let in_strides = compute_strides_local(input_shape);
    let out_strides = compute_strides_local(output_shape);
    let total: usize = output_shape.iter().product();
    let mut permutation = Vec::with_capacity(total);
    for idx in 0..total {
        let coord_out = unravel_index_local(idx, &out_strides, output_shape);
        let mut coord_in = Vec::with_capacity(rank_in);
        let mut out_pos = 0usize;
        for axis in 0..rank_in {
            if axis_set.contains(&axis) {
                coord_in.push(0);
            } else {
                coord_in.push(coord_out[out_pos]);
                out_pos += 1;
            }
        }
        let src_idx = ravel_index_local(&coord_in, &in_strides);
        permutation.push(src_idx);
    }
    Ok(permutation)
}

fn build_unsqueeze_permutation(
    input_shape: &[usize],
    output_shape: &[usize],
    axes: &[i64],
    layer: &str,
) -> Result<Vec<usize>, InferenceWitnessError> {
    let rank_out = output_shape.len();
    let normalized = normalize_axes(axes, rank_out, layer)?;
    if input_shape.len() + normalized.len() != rank_out {
        return Err(InferenceWitnessError::DimMismatch {
            name: format!("{}::unsqueeze_rank", layer),
            expected: input_shape.len() + normalized.len(),
            actual: rank_out,
        });
    }
    let axis_set: HashSet<usize> = normalized.into_iter().collect();
    for &axis in &axis_set {
        if output_shape.get(axis).copied().unwrap_or(0) != 1 {
            return Err(InferenceWitnessError::DimMismatch {
                name: format!("{}::unsqueeze_axis", layer),
                expected: 1,
                actual: output_shape.get(axis).copied().unwrap_or(0),
            });
        }
    }
    let in_strides = compute_strides_local(input_shape);
    let out_strides = compute_strides_local(output_shape);
    let total: usize = output_shape.iter().product();
    let mut permutation = Vec::with_capacity(total);
    for idx in 0..total {
        let coord_out = unravel_index_local(idx, &out_strides, output_shape);
        let mut coord_in = Vec::with_capacity(input_shape.len());
        for axis in 0..rank_out {
            if axis_set.contains(&axis) {
                continue;
            }
            coord_in.push(coord_out[axis]);
        }
        let src_idx = ravel_index_local(&coord_in, &in_strides);
        permutation.push(src_idx);
    }
    Ok(permutation)
}

fn normalize_axes(
    axes: &[i64],
    rank: usize,
    layer: &str,
) -> Result<Vec<usize>, InferenceWitnessError> {
    if axes.is_empty() {
        return Ok(Vec::new());
    }
    let rank_i64 = rank as i64;
    let mut normalized = Vec::with_capacity(axes.len());
    for &axis in axes {
        let idx = if axis < 0 { rank_i64 + axis } else { axis };
        if idx < 0 || idx >= rank_i64 {
            return Err(InferenceWitnessError::DimMismatch {
                name: format!("{}::axes", layer),
                expected: rank,
                actual: idx.max(0) as usize,
            });
        }
        normalized.push(idx as usize);
    }
    Ok(normalized)
}

fn compute_strides_local(shape: &[usize]) -> Vec<usize> {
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

fn unravel_index_local(index: usize, strides: &[usize], shape: &[usize]) -> Vec<usize> {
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

fn ravel_index_local(coord: &[usize], strides: &[usize]) -> usize {
    coord
        .iter()
        .zip(strides.iter())
        .fold(0usize, |acc, (c, stride)| acc + c * stride)
}

fn int_to_fp(value: i64) -> Fp {
    if value >= 0 {
        Fp::from(value as u64)
    } else {
        -Fp::from((-value) as u64)
    }
}

fn float_to_fp_local(value: f64) -> Fp {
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

fn quantize_fp_slice(values: &[Fp], scale: u64) -> Vec<i64> {
    values
        .iter()
        .map(|&fp| quantize_fp_value(fp, scale))
        .collect()
}

fn quantize_fp_value(value: Fp, scale: u64) -> i64 {
    if scale == 0 {
        return 0;
    }
    match fp_to_scaled_i128(value, scale) {
        Some(val) => clamp_i128_to_i64(val),
        None => 0,
    }
}

fn clamp_i128_to_i64(value: i128) -> i64 {
    if value > i64::MAX as i128 {
        i64::MAX
    } else if value < i64::MIN as i128 {
        i64::MIN
    } else {
        value as i64
    }
}

fn groupnorm_disallowed() -> bool {
    env::var("PROXYZK_DISALLOW_GROUPNORM")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "1" | "true" | "yes" | "on" | "disallow" | "disable" | "disabled"
            )
        })
        .unwrap_or(true)
}

fn allow_unproven_groupnorm() -> bool {
    // 允许“跳过/不证明” GroupNorm：将该层降级为 Constant witness（仅提供输出，不加约束）。
    // 这会降低证明语义强度，默认关闭；论文/实验需显式声明该设置。
    env::var("PROXYZK_ALLOW_UNPROVEN_GROUPNORM")
        .or_else(|_| env::var("PROXYZK_ALLOW_GROUPNORM_UNPROVEN"))
        .or_else(|_| env::var("PROXYZK_ALLOW_UNPROVEN_NORM"))
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "allow" | "enabled" | "enable"
            )
        })
        .unwrap_or(false)
}

fn layer_type_is_groupnorm(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let base = lower
        .split("::")
        .next()
        .unwrap_or(lower.as_str())
        .split('/')
        .next()
        .unwrap_or(lower.as_str());
    base == "groupnorm" || base == "groupnormalization"
}

/// 智能匹配witness和ONNX层
///
/// 策略：
/// 1. 遍历每个ONNX层
/// 2. 在witness中查找类型匹配且未被使用的层
/// 3. 优先查找名称相似且位置相近的层
/// 4. 返回匹配后的witness层列表（长度=ONNX层数）
fn smart_align_witness_to_onnx(
    witness_layers: &[InferenceWitnessLayer],
    proxy_layers: &[ProxyLayer],
) -> Result<(Vec<InferenceWitnessLayer>, Vec<String>), InferenceWitnessError> {
    if groupnorm_disallowed() && !allow_unproven_groupnorm() {
        if let Some(layer) = witness_layers
            .iter()
            .find(|l| layer_type_is_groupnorm(&l.layer_type))
        {
            return Err(InferenceWitnessError::GroupNormUnsupported {
                layer: format!("{}::{}", layer.layer_type, layer.name),
            });
        }
        // onnx/proxy 侧也检查一遍（通常 GroupNorm 会体现在 witness.layer_type 中；这里做兜底）。
        if let Some(layer) = proxy_layers
            .iter()
            .find(|l| layer_type_is_groupnorm(&l.layer_type.kind_name()))
        {
            return Err(InferenceWitnessError::GroupNormUnsupported {
                layer: format!("{}::{}", layer.layer_type.kind_name(), layer.name),
            });
        }
    }

    let witness_count = witness_layers.len();
    let onnx_count = proxy_layers.len();

    if witness_count == onnx_count && layers_already_aligned(witness_layers, proxy_layers) {
        // 完全匹配，直接复用
        return Ok((witness_layers.to_vec(), Vec::new()));
    }

    let mut aligned = Vec::with_capacity(onnx_count);
    let mut warnings = Vec::new();
    let mut used_indices = HashSet::new();

    for (onnx_idx, proxy_layer) in proxy_layers.iter().enumerate() {
        let onnx_type = proxy_layer.layer_type.kind_name();

        // 在witness中查找匹配的层
        let matched_idx = find_matching_witness_layer(
            witness_layers,
            &used_indices,
            &onnx_type,
            &proxy_layer.name,
            onnx_idx,
        );

        if let Some(idx) = matched_idx {
            aligned.push(witness_layers[idx].clone());
            used_indices.insert(idx);
        } else if is_virtual_layer_kind(&proxy_layer.layer_type) {
            let placeholder = synthesize_virtual_layer(proxy_layer, aligned.last());
            warnings.push(format!(
                "witness 缺少 {onnx_type} 层，已基于 ONNX 节点 `{}` 插入占位层",
                proxy_layer.name
            ));
            aligned.push(placeholder);
        } else {
            return Err(InferenceWitnessError::LayerMismatch {
                witness: format!("找不到匹配的{}层", onnx_type),
                onnx: proxy_layer.name.clone(),
            });
        }
    }

    // 统计跳过的多余层
    let skipped_layers: Vec<_> = (0..witness_count)
        .filter(|i| !used_indices.contains(i))
        .map(|i| witness_layers[i].name.clone())
        .collect();

    if !skipped_layers.is_empty() {
        warnings.push(format!(
            "witness层数({})与ONNX层数({})不一致，已跳过{}个多余层: {}",
            witness_count,
            onnx_count,
            skipped_layers.len(),
            if skipped_layers.len() > 5 {
                format!(
                    "{}... 等{}个层",
                    skipped_layers[..5].join(", "),
                    skipped_layers.len()
                )
            } else {
                skipped_layers.join(", ")
            }
        ));
    }

    Ok((aligned, warnings))
}

/// 查找匹配的witness层
fn find_matching_witness_layer(
    witness_layers: &[InferenceWitnessLayer],
    used_indices: &HashSet<usize>,
    target_type: &str,
    target_name: &str,
    onnx_idx: usize,
) -> Option<usize> {
    let target_type_norm = canonical_layer_type(target_type);
    // 策略1: 在附近范围内查找类型和名称都匹配的层
    let search_start = onnx_idx.saturating_sub(10);
    let search_end = (onnx_idx + 20).min(witness_layers.len());

    for idx in search_start..search_end {
        if used_indices.contains(&idx) {
            continue;
        }

        let witness_layer = &witness_layers[idx];

        // 检查层类型
        let witness_type_norm = canonical_layer_type(&witness_layer.layer_type);
        if witness_type_norm != target_type_norm {
            continue;
        }

        // 检查名称相似度
        if is_name_similar(&witness_layer.name, target_name) {
            return Some(idx);
        }
    }

    // 策略2: 扩大搜索范围，只匹配类型
    for (idx, witness_layer) in witness_layers.iter().enumerate() {
        if used_indices.contains(&idx) {
            continue;
        }

        if canonical_layer_type(&witness_layer.layer_type) == target_type_norm {
            return Some(idx);
        }
    }

    None
}

/// 检查两个层名称是否相似
fn is_name_similar(witness_name: &str, onnx_name: &str) -> bool {
    let witness_lower = witness_name.to_lowercase();
    let onnx_lower = onnx_name.to_lowercase();

    // 策略1: 包含关系
    if witness_lower.contains(&onnx_lower) || onnx_lower.contains(&witness_lower) {
        return true;
    }

    // 策略2: 提取最后一段比较
    let witness_parts: Vec<&str> = witness_name.split('.').collect();
    let onnx_parts: Vec<&str> = onnx_name.split('/').collect();

    if let (Some(&w_last), Some(&o_last)) = (witness_parts.last(), onnx_parts.last()) {
        if w_last.eq_ignore_ascii_case(o_last) {
            return true;
        }
    }

    // 策略3: 提取数字序列比较
    let witness_nums = extract_numbers(witness_name);
    let onnx_nums = extract_numbers(onnx_name);

    if !witness_nums.is_empty() && witness_nums == onnx_nums {
        return true;
    }

    false
}

/// 检查两个名称是否合理相似（更宽松）
fn is_name_reasonably_similar(witness_name: &str, onnx_name: &str) -> bool {
    let witness_lower = witness_name.to_lowercase();
    let onnx_lower = onnx_name.to_lowercase();

    // 只要有部分匹配就认为合理
    if witness_lower.contains(&onnx_lower) || onnx_lower.contains(&witness_lower) {
        return true;
    }

    // 或者数字序列相同
    let witness_nums = extract_numbers(witness_name);
    let onnx_nums = extract_numbers(onnx_name);

    if !witness_nums.is_empty() && witness_nums == onnx_nums {
        return true;
    }

    // 或者类型关键词相同（如都包含conv, relu等）
    let keywords = ["conv", "linear", "relu", "pool", "norm", "softmax"];
    for keyword in &keywords {
        if witness_lower.contains(keyword) && onnx_lower.contains(keyword) {
            return true;
        }
    }

    false
}

/// 从字符串中提取数字序列
fn extract_numbers(s: &str) -> Vec<u32> {
    let mut numbers = Vec::new();
    let mut current_num = String::new();

    for ch in s.chars() {
        if ch.is_numeric() {
            current_num.push(ch);
        } else if !current_num.is_empty() {
            if let Ok(num) = current_num.parse() {
                numbers.push(num);
            }
            current_num.clear();
        }
    }

    if !current_num.is_empty() {
        if let Ok(num) = current_num.parse() {
            numbers.push(num);
        }
    }

    numbers
}

fn layers_already_aligned(
    witness_layers: &[InferenceWitnessLayer],
    proxy_layers: &[ProxyLayer],
) -> bool {
    witness_layers
        .iter()
        .zip(proxy_layers.iter())
        .all(|(w, p)| {
            canonical_layer_type(&w.layer_type) == canonical_layer_type(&p.layer_type.kind_name())
        })
}

fn canonical_layer_type(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    let base = lower
        .split("::")
        .next()
        .unwrap_or(lower.as_str())
        .split('/')
        .next()
        .unwrap_or(lower.as_str());
    match base {
        "concatlayer" => "concat".into(),
        "channelsplittake" => "split".into(),
        "zeropad2d" | "constantpad2d" | "paddingnode" => "pad".into(),
        "adaptiveavgpool2d" | "avgpool2d" | "averagepool" | "averagepool2d"
        | "globalaveragepool" => "avgpool".into(),
        "groupnorm" => "instancenorm".into(),
        "instancenorm" | "instancenormalization" => "instancenorm".into(),
        "batchnorm1d" | "batchnorm2d" | "batchnorm3d" => "batchnorm".into(),
        "relu6" | "hardtanh" => "clip".into(),
        "conv" | "convolution" | "conv1d" | "conv2d" | "conv3d" => "conv2d".into(),
        "gemm" | "matmul" => "linear".into(),
        "shape" => "constant".into(),
        "flatten" => "reshape".into(),
        other => other.to_string(),
    }
}

fn circuit_layer_type_tag(name: &str) -> String {
    match canonical_layer_type(name).as_str() {
        "conv2d" => "Conv2d".into(),
        "linear" => "Linear".into(),
        "relu" => "ReLU".into(),
        "softmax" => "Softmax".into(),
        "batchnorm" => "BatchNorm".into(),
        "instancenorm" => "InstanceNorm".into(),
        "layernorm" => "LayerNorm".into(),
        "clip" => "Clip".into(),
        "add" => "Add".into(),
        "sub" => "Sub".into(),
        "mul" => "Mul".into(),
        "div" => "Div".into(),
        "maxpool" => "MaxPool".into(),
        "avgpool" => "AvgPool".into(),
        "reshape" => "Reshape".into(),
        "pad" => "Pad".into(),
        "concat" => "Concat".into(),
        "split" => "Split".into(),
        "constant" => "Constant".into(),
        "sigmoid" => "Sigmoid".into(),
        "tanh" => "Tanh".into(),
        "gelu" => "GELU".into(),
        _ => name.to_string(),
    }
}

fn is_virtual_layer_kind(layer_type: &LayerType) -> bool {
    matches!(
        layer_type,
        LayerType::Flatten
            | LayerType::Reshape { .. }
            | LayerType::InstanceNorm { .. }
            | LayerType::LayerNorm { .. }
            | LayerType::BatchNorm { .. }
            | LayerType::Clip { .. }
            | LayerType::Add { .. }
            | LayerType::Sub { .. }
            | LayerType::Mul { .. }
            | LayerType::Div { .. }
            | LayerType::MaxPool { .. }
            | LayerType::AvgPool { .. }
            | LayerType::Split
    )
}

fn synthesize_virtual_layer(
    proxy_layer: &ProxyLayer,
    fallback: Option<&InferenceWitnessLayer>,
) -> InferenceWitnessLayer {
    let sanitized_name = sanitize_layer_name(&proxy_layer.name);
    let layer_type = circuit_layer_type_tag(&proxy_layer.layer_type.kind_name());
    if let Some(prev) = fallback {
        InferenceWitnessLayer {
            name: sanitized_name,
            layer_type: layer_type.clone(),
            input_shape: prev.output_shape.clone(),
            output_shape: prev.output_shape.clone(),
            input: prev.output.clone(),
            output: prev.output.clone(),
            raw_input: prev.output.clone(),
            raw_output: prev.output.clone(),
            selected_indices: Vec::new(),
            attrs: JsonMap::new(),
            tile_outputs: Vec::new(),
        }
    } else {
        InferenceWitnessLayer {
            name: sanitized_name,
            layer_type,
            input_shape: Vec::new(),
            output_shape: Vec::new(),
            input: Vec::new(),
            output: Vec::new(),
            raw_input: Vec::new(),
            raw_output: Vec::new(),
            selected_indices: Vec::new(),
            attrs: JsonMap::new(),
            tile_outputs: Vec::new(),
        }
    }
}

fn sanitize_layer_name(name: &str) -> String {
    let trimmed = name.trim_start_matches('/');
    if trimmed.is_empty() {
        "__virtual_layer__".into()
    } else {
        trimmed.replace('/', ".")
    }
}

fn filter_supported_witness_layers(
    layers: &[InferenceWitnessLayer],
) -> (Vec<InferenceWitnessLayer>, Vec<String>) {
    let mut filtered = Vec::with_capacity(layers.len());
    let mut skipped = Vec::new();
    for layer in layers {
        let canonical = canonical_layer_type(&layer.layer_type);
        if is_supported_layer_type(&canonical) {
            filtered.push(layer.clone());
        } else {
            skipped.push(format!("{}::{}", layer.layer_type, layer.name));
        }
    }
    (filtered, skipped)
}

fn filter_supported_proxy_layers(
    layers: &[ProxyLayer],
    allowed_types: &HashSet<String>,
) -> Result<(Vec<ProxyLayer>, Vec<String>), InferenceWitnessError> {
    fn remap_operand(
        operand: &mut ElementOperand,
        mapping: &[Option<usize>],
        layer_name: &str,
    ) -> Result<(), InferenceWitnessError> {
        let ElementOperand::LayerOutput(old_idx) = operand else {
            return Ok(());
        };
        let new_idx = mapping.get(*old_idx).copied().flatten().ok_or_else(|| {
            InferenceWitnessError::MissingSource {
                layer: format!("{layer_name}::layer_index_{old_idx}"),
            }
        })?;
        *operand = ElementOperand::LayerOutput(new_idx);
        Ok(())
    }

    fn remap_layer_type(
        layer_type: &mut LayerType,
        mapping: &[Option<usize>],
        layer_name: &str,
    ) -> Result<(), InferenceWitnessError> {
        match layer_type {
            LayerType::Add { lhs, rhs }
            | LayerType::Sub { lhs, rhs }
            | LayerType::Mul { lhs, rhs }
            | LayerType::Div { lhs, rhs } => {
                remap_operand(lhs, mapping, layer_name)?;
                remap_operand(rhs, mapping, layer_name)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    let mut mapping: Vec<Option<usize>> = vec![None; layers.len()];
    let mut filtered: Vec<ProxyLayer> = Vec::with_capacity(layers.len());
    let mut skipped = Vec::new();

    for (old_idx, layer) in layers.iter().enumerate() {
        let raw = layer.layer_type.kind_name().to_ascii_lowercase();
        let canonical = canonical_layer_type(&raw);
        if is_supported_proxy_layer(&layer.layer_type)
            && (allowed_types.contains(&raw) || allowed_types.contains(&canonical))
        {
            let new_idx = filtered.len();
            mapping[old_idx] = Some(new_idx);
            filtered.push(layer.clone());
        } else {
            skipped.push(format!(
                "{}::{}",
                layer.layer_type.kind_name(),
                layer.name.clone()
            ));
        }
    }

    for layer in &mut filtered {
        remap_layer_type(&mut layer.layer_type, &mapping, &layer.name)?;
    }

    Ok((filtered, skipped))
}

fn collect_chunk_aliases(
    layers: &[InferenceWitnessLayer],
    quant_scale_inv: Fp,
) -> HashMap<String, ChunkAliasData> {
    let mut groups: HashMap<String, Vec<(usize, Vec<i64>, Vec<i64>)>> = HashMap::new();
    for layer in layers {
        if let Some((base, idx)) = parse_chunk_entry(&layer.name) {
            let quantized = if layer.output.is_empty() {
                layer.raw_output.clone()
            } else {
                layer.output.clone()
            };
            let raw = if layer.raw_output.is_empty() {
                layer.output.clone()
            } else {
                layer.raw_output.clone()
            };
            groups.entry(base).or_default().push((idx, quantized, raw));
        }
    }
    let mut aliases = HashMap::new();
    for (base, mut segments) in groups {
        if segments.is_empty() {
            continue;
        }
        segments.sort_by_key(|(idx, _, _)| *idx);
        let mut quant_concat = Vec::new();
        let mut raw_concat = Vec::new();
        for (_idx, mut quant, mut raw) in segments {
            quant_concat.append(&mut quant);
            raw_concat.append(&mut raw);
        }
        if quant_concat.is_empty() {
            continue;
        }
        let output_fp: Vec<Fp> = quant_concat
            .iter()
            .map(|&value| int_to_fp(value) * quant_scale_inv)
            .collect();
        let alias_name = chunk_alias_name(&base);
        aliases.insert(
            base.clone(),
            ChunkAliasData {
                base_name: base,
                alias_name,
                output_fp,
                raw_output: raw_concat,
            },
        );
    }
    aliases
}

fn apply_chunk_alias_overrides(
    layers: &mut [LayerStateData],
    chunk_aliases: &HashMap<String, ChunkAliasData>,
) {
    for layer in layers {
        let alias_entry = chunk_aliases.get(&layer.name).or_else(|| {
            parse_chunk_entry(&layer.name).and_then(|(base, _)| chunk_aliases.get(&base))
        });
        if let Some(alias) = alias_entry {
            layer.output_fp = alias.output_fp.clone();
            layer.raw_output = alias.raw_output.clone();
        }
    }
}

fn is_supported_layer_type(layer_type: &str) -> bool {
    let canonical = canonical_layer_type(layer_type);
    matches!(
        canonical.as_str(),
        "linear"
            | "relu"
            | "softmax"
            | "conv2d"
            | "flatten"
            | "reshape"
            | "dropout"
            | "instancenorm"
            | "layernorm"
            | "batchnorm"
            | "constant"
            | "sigmoid"
            | "tanh"
            | "gelu"
            | "clip"
            | "pad"
            | "transpose"
            | "squeeze"
            | "unsqueeze"
            | "concat"
            | "split"
            | "add"
            | "sub"
            | "mul"
            | "div"
            | "maxpool"
            | "avgpool"
    )
}

fn is_supported_proxy_layer(layer_type: &LayerType) -> bool {
    matches!(
        layer_type,
        LayerType::Linear { .. }
            | LayerType::ReLU
            | LayerType::Softmax
            | LayerType::Conv2d { .. }
            | LayerType::Flatten
            | LayerType::Reshape { .. }
            | LayerType::Dropout { .. }
            | LayerType::InstanceNorm { .. }
            | LayerType::LayerNorm { .. }
            | LayerType::BatchNorm { .. }
            | LayerType::Constant
            | LayerType::Sigmoid
            | LayerType::Tanh
            | LayerType::GELU
            | LayerType::Clip { .. }
            | LayerType::Pad { .. }
            | LayerType::Transpose { .. }
            | LayerType::Squeeze { .. }
            | LayerType::Unsqueeze { .. }
            | LayerType::Concat
            | LayerType::Split
            | LayerType::Add { .. }
            | LayerType::Sub { .. }
            | LayerType::Mul { .. }
            | LayerType::Div { .. }
            | LayerType::MaxPool { .. }
            | LayerType::AvgPool { .. }
    )
}
