//! Lookup table helpers（包含 ReLU / Softmax / Log 查表）。
use std::{collections::BTreeSet, f64::consts::PI, fs, ops::RangeInclusive, path::Path};

use halo2_proofs::arithmetic::Field;
use halo2_proofs::{
    circuit::{Layouter, Value},
    plonk::{ConstraintSystem, ErrorFront as Error, TableColumn},
};
use halo2curves::bn256::Fr as Fp;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use std::env;

static ACTIVATION_LUT_HALF_RANGE: Lazy<i64> =
    Lazy::new(|| ActivationLookupTable::read_half_range_from_env());

/// Helper structure holding a quantised ReLU lookup table.
///
/// Values are assumed to be fixed-point integers（scaled by `scale`）and already mapped into the finite field.
#[derive(Clone, Debug)]
pub struct ReluTable {
    entries: Vec<(Fp, Fp)>,
    min: i64,
    max: i64,
    scale: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum ActivationFunction {
    Sigmoid,
    Tanh,
    Gelu,
}

#[derive(Clone, Debug)]
pub struct ActivationLookupTable {
    entries: Vec<(Fp, Fp)>,
    min: i64,
    max: i64,
}

impl ActivationLookupTable {
    pub const DEFAULT_HALF_RANGE: i64 = 4096;
    pub const MAX_HALF_RANGE: i64 = 32768;

    fn read_half_range_from_env() -> i64 {
        env::var("PROXYZK_ACTIVATION_LUT_HALF_RANGE")
            .ok()
            .and_then(|raw| raw.trim().parse::<i64>().ok())
            .filter(|value| *value > 0)
            .map(|value| value.min(Self::MAX_HALF_RANGE))
            .unwrap_or(Self::DEFAULT_HALF_RANGE)
    }

    pub fn half_range_from_env() -> i64 {
        *ACTIVATION_LUT_HALF_RANGE
    }

    pub fn new(func: ActivationFunction, quant_scale: u32) -> Self {
        let half = Self::half_range_from_env();
        let min = -half;
        let max = half - 1;
        Self::new_with_range(func, quant_scale, min..=max)
    }

    pub fn new_with_range(
        func: ActivationFunction,
        quant_scale: u32,
        range: RangeInclusive<i64>,
    ) -> Self {
        let min = *range.start();
        let max = *range.end();
        let mut entries = Vec::with_capacity((max - min + 1).max(0) as usize);
        let scale_f = quant_scale.max(1) as f64;
        for value in range {
            let x = (value as f64) / scale_f;
            let y = match func {
                ActivationFunction::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                ActivationFunction::Tanh => x.tanh(),
                ActivationFunction::Gelu => {
                    let inner = (2.0 / PI).sqrt() * (x + 0.044_715 * x.powi(3));
                    0.5 * x * (1.0 + inner.tanh())
                }
            };
            let y_clamped = y.max(-1.0).min(1.0);
            let quantized = (y_clamped * scale_f).round().clamp(min as f64, max as f64);
            entries.push((int_to_fp_raw(value), int_to_fp_raw(quantized as i64)));
        }
        Self { entries, min, max }
    }

    pub fn load<L: Layouter<Fp>>(
        &self,
        layouter: &mut L,
        input: TableColumn,
        output: TableColumn,
    ) -> Result<(), Error> {
        layouter.assign_table(
            || "activation_lookup",
            |mut table| {
                for (row, (inp, out)) in self.entries.iter().enumerate() {
                    table.assign_cell(|| "act_input", input, row, || Value::known(*inp))?;
                    table.assign_cell(|| "act_output", output, row, || Value::known(*out))?;
                }
                Ok(())
            },
        )
    }

    pub fn min(&self) -> i64 {
        self.min
    }

    pub fn max(&self) -> i64 {
        self.max
    }
}

fn int_to_fp_raw(value: i64) -> Fp {
    if value >= 0 {
        Fp::from(value as u64)
    } else {
        -Fp::from((-value) as u64)
    }
}

fn fp_scale_inv(scale: u32) -> Fp {
    Fp::from(scale as u64)
        .invert()
        .expect("scale should be invertible in field")
}

impl ReluTable {
    /// Constructs a lookup table for ReLU over a symmetric integer range.
    ///
    /// * `range` - 输入整数范围。
    /// * `scale` - 定点缩放因子，ReLU 对输出同样使用该缩放。
    pub fn new(range: RangeInclusive<i64>, scale: u32) -> Self {
        let min = *range.start();
        let max = *range.end();
        let entries = range
            .clone()
            .map(|x| {
                let input = Self::int_to_fp(x, scale);
                let relu = if x >= 0 { x } else { 0 };
                let output = Self::int_to_fp(relu, scale);
                (input, output)
            })
            .collect();

        Self {
            entries,
            min,
            max,
            scale,
        }
    }

    /// Returns iterator over entries (input, output).
    pub fn entries(&self) -> &[(Fp, Fp)] {
        &self.entries
    }

    /// Minimum integer covered by the table.
    pub fn min(&self) -> i64 {
        self.min
    }

    /// Maximum integer covered by the table.
    pub fn max(&self) -> i64 {
        self.max
    }

    /// Scale factor used by the table.
    pub fn scale(&self) -> u32 {
        self.scale
    }

    /// Looks up the output for a quantised integer (before scaling).
    pub fn evaluate_int(&self, input: i64) -> Option<Fp> {
        if input < self.min || input > self.max {
            return None;
        }
        let idx = (input - self.min) as usize;
        self.entries.get(idx).map(|(_, out)| *out)
    }

    /// Configures lookup table columns (input/output).
    pub fn configure(cs: &mut ConstraintSystem<Fp>) -> (TableColumn, TableColumn) {
        let input = cs.lookup_table_column();
        let output = cs.lookup_table_column();
        (input, output)
    }

    /// Loads table values into Halo2 layouter (input/output columns)。
    pub fn load<L: Layouter<Fp>>(
        &self,
        layouter: &mut L,
        input: TableColumn,
        output: TableColumn,
    ) -> Result<(), Error> {
        layouter.assign_table(
            || "relu_table",
            |mut table| {
                for (row, (inp, out)) in self.entries.iter().enumerate() {
                    table.assign_cell(|| "relu_input", input, row, || Value::known(*inp))?;
                    table.assign_cell(|| "relu_output", output, row, || Value::known(*out))?;
                }
                Ok(())
            },
        )
    }

    pub fn from_lut(lut: ReluLutFile) -> Self {
        let mut entries = Vec::new();
        if !lut.entries.is_empty() {
            for entry in &lut.entries {
                let input = Self::int_to_fp(entry.input, lut.scale);
                let output = Self::int_to_fp(entry.output, lut.scale);
                entries.push((input, output));
            }
        } else if !lut.ranges.is_empty() {
            entries.extend(Self::entries_from_ranges(&lut.ranges, lut.scale));
        } else {
            for value in lut.min..=lut.max {
                let input = Self::int_to_fp(value, lut.scale);
                let relu = if value >= 0 { value } else { 0 };
                let output = Self::int_to_fp(relu, lut.scale);
                entries.push((input, output));
            }
        }
        Self {
            entries,
            min: lut.min,
            max: lut.max,
            scale: lut.scale,
        }
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let data = fs::read_to_string(path)?;
        let lut: ReluLutFile = serde_json::from_str(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(Self::from_lut(lut))
    }

    pub fn from_range_specs(specs: &[RangeSpec], scale: u32) -> Option<Self> {
        if specs.is_empty() {
            return None;
        }
        let entries = Self::entries_from_ranges(specs, scale);
        if entries.is_empty() {
            return None;
        }
        let min = specs.iter().map(|r| r.start).min().unwrap_or_default();
        let max = specs.iter().map(|r| r.end).max().unwrap_or_default();
        Some(Self {
            entries,
            min,
            max,
            scale,
        })
    }

    fn entries_from_ranges(specs: &[RangeSpec], scale: u32) -> Vec<(Fp, Fp)> {
        let mut entries = Vec::new();
        for range in specs {
            for value in range.start..=range.end {
                let input = Self::int_to_fp(value, scale);
                let relu = if value >= 0 { value } else { 0 };
                let output = Self::int_to_fp(relu, scale);
                entries.push((input, output));
            }
        }
        entries
    }

    pub(crate) fn int_to_fp(value: i64, scale: u32) -> Fp {
        let scaled = (value as i128) * (scale as i128);
        if scaled >= 0 {
            Fp::from(scaled as u64)
        } else {
            -Fp::from((-scaled) as u64)
        }
    }
}

/// Softmax 指数查找表：将量化输入映射到指数值（同样量化）。
#[derive(Clone, Debug)]
pub struct SoftmaxTable {
    entries: Vec<(Fp, Fp)>,
    index: std::collections::BTreeMap<i64, Fp>,
    min: i64,
    max: i64,
    input_scale: u32,
    exp_scale: u32,
}

impl SoftmaxTable {
    pub fn new(range: RangeInclusive<i64>, input_scale: u32, exp_scale: u32) -> Self {
        let min = *range.start();
        let max = *range.end();
        let mut entries = Vec::new();
        let mut index = std::collections::BTreeMap::new();
        for x in range.clone() {
            let input_fp = ReluTable::int_to_fp(x, input_scale);
            let float_val = (x as f64) / (input_scale as f64);
            let exp_val = float_val.exp();
            let exp_fp = Self::float_to_fp(exp_val, exp_scale);
            index.insert(x, exp_fp);
            entries.push((input_fp, exp_fp));
        }
        Self {
            entries,
            index,
            min,
            max,
            input_scale,
            exp_scale,
        }
    }

    pub fn from_inputs(
        inputs: impl IntoIterator<Item = i64>,
        input_scale: u32,
        exp_scale: u32,
    ) -> Self {
        let input_scale = input_scale.max(1);
        let exp_scale = exp_scale.max(1);
        let mut uniq = std::collections::BTreeSet::<i64>::new();
        for v in inputs {
            uniq.insert(v);
        }
        let min = uniq.iter().next().copied().unwrap_or(0);
        let max = uniq.iter().next_back().copied().unwrap_or(0);
        let mut entries = Vec::with_capacity(uniq.len());
        let mut index = std::collections::BTreeMap::new();
        for &x in &uniq {
            let input_fp = ReluTable::int_to_fp(x, input_scale);
            let float_val = (x as f64) / (input_scale as f64);
            let exp_val = float_val.exp();
            let exp_fp = Self::float_to_fp(exp_val, exp_scale);
            index.insert(x, exp_fp);
            entries.push((input_fp, exp_fp));
        }
        Self {
            entries,
            index,
            min,
            max,
            input_scale,
            exp_scale,
        }
    }

    pub fn entries(&self) -> &[(Fp, Fp)] {
        &self.entries
    }

    pub fn min(&self) -> i64 {
        self.min
    }

    pub fn max(&self) -> i64 {
        self.max
    }

    pub fn input_scale(&self) -> u32 {
        self.input_scale
    }

    pub fn exp_scale(&self) -> u32 {
        self.exp_scale
    }

    pub fn evaluate_int(&self, input: i64) -> Option<Fp> {
        self.index.get(&input).copied()
    }

    pub fn configure(cs: &mut ConstraintSystem<Fp>) -> (TableColumn, TableColumn) {
        let input = cs.lookup_table_column();
        let output = cs.lookup_table_column();
        (input, output)
    }

    pub fn load<L: Layouter<Fp>>(
        &self,
        layouter: &mut L,
        input: TableColumn,
        output: TableColumn,
    ) -> Result<(), Error> {
        layouter.assign_table(
            || "softmax_table",
            |mut table| {
                for (row, (inp, out)) in self.entries.iter().enumerate() {
                    table.assign_cell(|| "softmax_input", input, row, || Value::known(*inp))?;
                    table.assign_cell(|| "softmax_exp", output, row, || Value::known(*out))?;
                }
                Ok(())
            },
        )
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let data = fs::read_to_string(path)?;
        let lut: SoftmaxLutFile = serde_json::from_str(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        let table = if !lut.entries.is_empty() {
            let mut index = std::collections::BTreeMap::new();
            let mut entries = Vec::with_capacity(lut.entries.len());
            for entry in &lut.entries {
                let input_fp = ReluTable::int_to_fp(entry.input, lut.input_scale);
                let exp_fp = ReluTable::int_to_fp(entry.exp, lut.exp_scale);
                index.insert(entry.input, exp_fp);
                entries.push((input_fp, exp_fp));
            }
            SoftmaxTable {
                entries,
                index,
                min: lut.min,
                max: lut.max,
                input_scale: lut.input_scale,
                exp_scale: lut.exp_scale,
            }
        } else if !lut.ranges.is_empty() {
            // 旧格式：按 range 生成 dense 表。为避免 OOM，限制最大条目数。
            let total: i64 = lut
                .ranges
                .iter()
                .map(|r| (r.end - r.start).saturating_add(1))
                .sum();
            const DEFAULT_MAX: i64 = 200_000;
            let cap = std::env::var("PROXYZK_SOFTMAX_LUT_MAX_ENTRIES")
                .ok()
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(DEFAULT_MAX);
            if total > cap {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "softmax lut too large: entries={} cap={} (set PROXYZK_SOFTMAX_LUT_MAX_ENTRIES to override)",
                        total, cap
                    ),
                ));
            }
            let mut values = Vec::new();
            for range in &lut.ranges {
                for value in range.start..=range.end {
                    values.push(value);
                }
            }
            SoftmaxTable::from_inputs(values, lut.input_scale, lut.exp_scale)
        } else {
            let span = (lut.max - lut.min).saturating_add(1);
            const DEFAULT_MAX: i64 = 200_000;
            let cap = std::env::var("PROXYZK_SOFTMAX_LUT_MAX_ENTRIES")
                .ok()
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(DEFAULT_MAX);
            if span > cap {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "softmax lut too large: entries={} cap={} (set PROXYZK_SOFTMAX_LUT_MAX_ENTRIES to override)",
                        span, cap
                    ),
                ));
            }
            SoftmaxTable::new(lut.min..=lut.max, lut.input_scale, lut.exp_scale)
        };
        Ok(table)
    }

    fn float_to_fp(value: f64, scale: u32) -> Fp {
        let scaled = (value * (scale as f64)).round() as i128;
        if scaled >= 0 {
            Fp::from(scaled as u64)
        } else {
            -Fp::from((-scaled) as u64)
        }
    }
}

/// 对数查找表：输入为量化概率（>0），输出为 ln(prob) 的量化值。
#[derive(Clone, Debug)]
pub struct LogTable {
    entries: Vec<(Fp, Fp)>,
    min: i64,
    max: i64,
    input_scale: u32,
    log_scale: u32,
}

impl LogTable {
    pub fn new(range: RangeInclusive<i64>, input_scale: u32, log_scale: u32) -> Self {
        let min = *range.start();
        let max = *range.end();
        let input_scale = input_scale.max(1);
        let log_scale = log_scale.max(1);
        let input_scale_inv = fp_scale_inv(input_scale);
        let log_scale_inv = fp_scale_inv(log_scale);
        let mut dedup = BTreeSet::new();
        let mut entries = Vec::new();
        for x in range.clone().filter(|&x| x > 0) {
            let input_fp = int_to_fp_raw(x) * input_scale_inv;
            let float_val = (x as f64) / (input_scale as f64);
            let log_val = float_val.ln();
            let quantized_log = (log_val * (log_scale as f64)).round() as i64;
            if dedup.insert((x, quantized_log)) {
                let log_fp = int_to_fp_raw(quantized_log) * log_scale_inv;
                entries.push((input_fp, log_fp));
            }
        }
        Self {
            entries,
            min,
            max,
            input_scale,
            log_scale,
        }
    }

    pub fn from_pairs(pairs: &[(i64, i64)], input_scale: u32, log_scale: u32) -> Option<Self> {
        let input_scale = input_scale.max(1);
        let log_scale = log_scale.max(1);
        let input_scale_inv = fp_scale_inv(input_scale);
        let log_scale_inv = fp_scale_inv(log_scale);
        let mut dedup = BTreeSet::new();
        let mut entries = Vec::new();
        let mut min: i64 = i64::MAX;
        let mut max: i64 = 0;
        for &(prob, log_val) in pairs {
            if prob <= 0 {
                continue;
            }
            if dedup.insert((prob, log_val)) {
                let input_fp = int_to_fp_raw(prob) * input_scale_inv;
                let output_fp = int_to_fp_raw(log_val) * log_scale_inv;
                entries.push((input_fp, output_fp));
            }
            min = min.min(prob);
            max = max.max(prob);
        }
        if entries.is_empty() {
            return None;
        }
        Some(Self {
            entries,
            min: min.max(1),
            max: max.max(1),
            input_scale,
            log_scale,
        })
    }

    pub fn min(&self) -> i64 {
        self.min
    }

    pub fn max(&self) -> i64 {
        self.max
    }

    pub fn input_scale(&self) -> u32 {
        self.input_scale
    }

    pub fn log_scale(&self) -> u32 {
        self.log_scale
    }

    pub fn configure(cs: &mut ConstraintSystem<Fp>) -> (TableColumn, TableColumn) {
        let input = cs.lookup_table_column();
        let output = cs.lookup_table_column();
        (input, output)
    }

    pub fn load<L: Layouter<Fp>>(
        &self,
        layouter: &mut L,
        input: TableColumn,
        output: TableColumn,
    ) -> Result<(), Error> {
        layouter.assign_table(
            || "log_table",
            |mut table| {
                table.assign_cell(|| "log_input_zero", input, 0, || Value::known(Fp::zero()))?;
                table.assign_cell(|| "log_output_zero", output, 0, || Value::known(Fp::zero()))?;
                for (row, (inp, out)) in self.entries.iter().enumerate() {
                    let table_row = row + 1;
                    table.assign_cell(|| "log_input", input, table_row, || Value::known(*inp))?;
                    table.assign_cell(|| "log_output", output, table_row, || Value::known(*out))?;
                }
                Ok(())
            },
        )
    }

    fn float_to_fp(value: f64, scale: u32) -> Fp {
        let quantized = (value * (scale as f64)).round() as i64;
        int_to_fp_raw(quantized) * fp_scale_inv(scale)
    }

    pub fn from_lut(lut: LogLutFile) -> Self {
        let input_scale = lut.input_scale.max(1);
        let log_scale = lut.log_scale.max(1);
        let mut pairs = Vec::new();
        if !lut.entries.is_empty() {
            for entry in &lut.entries {
                pairs.push((entry.input, entry.log));
            }
        } else if !lut.ranges.is_empty() {
            for range in &lut.ranges {
                for value in range.start..=range.end {
                    if value <= 0 {
                        continue;
                    }
                    let prob = (value as f64) / (input_scale as f64);
                    let log_val = prob.ln();
                    let quantized_log = (log_val * (log_scale as f64)).round() as i64;
                    pairs.push((value, quantized_log));
                }
            }
        } else {
            for value in lut.min..=lut.max {
                if value <= 0 {
                    continue;
                }
                let prob = (value as f64) / (input_scale as f64);
                let log_val = prob.ln();
                let quantized_log = (log_val * (log_scale as f64)).round() as i64;
                pairs.push((value, quantized_log));
            }
        }
        LogTable::from_pairs(&pairs, input_scale, log_scale)
            .unwrap_or_else(|| LogTable::new(1..=1, input_scale, log_scale))
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let data = fs::read_to_string(path)?;
        let lut: LogLutFile = serde_json::from_str(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(Self::from_lut(lut))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct RangeSpec {
    pub start: i64,
    pub end: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReluLutEntry {
    pub input: i64,
    pub output: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReluLutFile {
    pub min: i64,
    pub max: i64,
    pub scale: u32,
    #[serde(default)]
    pub entries: Vec<ReluLutEntry>,
    #[serde(default)]
    pub ranges: Vec<RangeSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoftmaxLutEntry {
    pub input: i64,
    pub exp: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoftmaxLutFile {
    pub min: i64,
    pub max: i64,
    pub input_scale: u32,
    pub exp_scale: u32,
    #[serde(default)]
    pub entries: Vec<SoftmaxLutEntry>,
    #[serde(default)]
    pub ranges: Vec<RangeSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LogLutEntry {
    pub input: i64,
    pub log: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LogLutFile {
    pub min: i64,
    pub max: i64,
    pub input_scale: u32,
    pub log_scale: u32,
    #[serde(default)]
    pub entries: Vec<LogLutEntry>,
    #[serde(default)]
    pub ranges: Vec<RangeSpec>,
}
