//! 可配置线性层 Halo2 子电路封装。

use halo2_proofs::{
    circuit::{AssignedCell, Layouter, Region, Value},
    plonk::{Advice, Column, ConstraintSystem, ErrorFront as Error, Selector},
    poly::Rotation,
};
use halo2curves::bn256::Fr as Fp;

/// 线性层配置：支持任意输入/输出维度。
#[derive(Clone, Debug)]
pub struct LinearLayerConfig {
    pub q_bias: Selector,
    pub q_dot: Selector,
    pub q_out: Selector,
    pub input: Column<Advice>,
    pub weight: Column<Advice>,
    pub accum: Column<Advice>,
    pub accum_next: Column<Advice>,
    pub bias: Column<Advice>,
    pub output: Column<Advice>,
}

impl LinearLayerConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let input = meta.advice_column();
        let weight = meta.advice_column();
        let accum = meta.advice_column();
        let accum_next = meta.advice_column();
        let bias = meta.advice_column();
        let output = meta.advice_column();

        meta.enable_equality(input);
        meta.enable_equality(accum);
        meta.enable_equality(accum_next);
        meta.enable_equality(output);

        let q_bias = meta.selector();
        let q_dot = meta.selector();
        let q_out = meta.selector();

        // 第一行：partial = bias
        meta.create_gate("linear_bias", |meta| {
            let q = meta.query_selector(q_bias);
            let partial = meta.query_advice(accum, Rotation::cur());
            let bias = meta.query_advice(bias, Rotation::cur());
            vec![q * (partial - bias)]
        });

        // 累积：next = partial + weight * input
        meta.create_gate("linear_dot", |meta| {
            let q = meta.query_selector(q_dot);
            let inp = meta.query_advice(input, Rotation::cur());
            let w = meta.query_advice(weight, Rotation::cur());
            let partial = meta.query_advice(accum, Rotation::cur());
            let next_partial = meta.query_advice(accum_next, Rotation::cur());
            vec![q * (next_partial - (partial + inp * w))]
        });

        // 最后一行：输出 = next_partial
        meta.create_gate("linear_out", |meta| {
            let q = meta.query_selector(q_out);
            let next_partial = meta.query_advice(accum_next, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());
            vec![q * (out - next_partial)]
        });

        Self {
            q_bias,
            q_dot,
            q_out,
            input,
            weight,
            accum,
            accum_next,
            bias,
            output,
        }
    }
}

/// 分配线性层的帮助器。
#[derive(Clone, Debug)]
pub struct LinearLayerChip {
    config: LinearLayerConfig,
}

impl LinearLayerChip {
    pub fn new(config: LinearLayerConfig) -> Self {
        Self { config }
    }

    /// 根据输入 / 权重 / 偏置分配线性层，返回输出单元。
    pub fn assign(
        &self,
        layouter: &mut impl Layouter<Fp>,
        inputs: &[Fp],
        weights: &[Vec<Fp>],
        biases: Option<&[Fp]>,
        expected_outputs: Option<&[Fp]>,
    ) -> Result<Vec<AssignedCell<Fp, Fp>>, Error> {
        if weights.is_empty() {
            return Ok(Vec::new());
        }
        let cols = inputs.len();
        for row in weights {
            if row.len() != cols {
                panic!("linear assign: weight row length mismatch");
            }
        }
        if let Some(biases) = biases {
            if biases.len() != weights.len() {
                panic!("linear assign: bias length mismatch");
            }
        }
        if let Some(outputs) = expected_outputs {
            if outputs.len() != weights.len() {
                panic!("linear assign: output length mismatch");
            }
        }

        let mut outputs = Vec::with_capacity(weights.len());

        for (out_idx, weight_row) in weights.iter().enumerate() {
            let bias_val = biases
                .and_then(|b| b.get(out_idx))
                .copied()
                .unwrap_or_else(Fp::zero);
            let expected_out = expected_outputs
                .and_then(|v| v.get(out_idx))
                .copied()
                .unwrap_or_else(Fp::zero);
            let mut prev_next: Option<AssignedCell<Fp, Fp>> = None;
            let mut partial_value = bias_val;

            let mut output_cell_opt: Option<AssignedCell<Fp, Fp>> = None;

            layouter.assign_region(
                || format!("linear_row_{}", out_idx),
                |mut region: Region<'_, Fp>| {
                    for (col_idx, weight_val) in weight_row.iter().enumerate() {
                        self.config.q_dot.enable(&mut region, col_idx)?;

                        // 输入
                        region.assign_advice(
                            || format!("inp_{}_{}", out_idx, col_idx),
                            self.config.input,
                            col_idx,
                            || Value::known(inputs[col_idx]),
                        )?;

                        // 权重
                        region.assign_advice(
                            || format!("w_{}_{}", out_idx, col_idx),
                            self.config.weight,
                            col_idx,
                            || Value::known(*weight_val),
                        )?;

                        let partial_cell = region.assign_advice(
                            || format!("partial_{}_{}", out_idx, col_idx),
                            self.config.accum,
                            col_idx,
                            || Value::known(partial_value),
                        )?;

                        if let Some(prev) = prev_next.take() {
                            region.constrain_equal(prev.cell(), partial_cell.cell())?;
                        }

                        if col_idx == 0 {
                            self.config.q_bias.enable(&mut region, col_idx)?;
                            region.assign_advice(
                                || format!("bias_{}", out_idx),
                                self.config.bias,
                                col_idx,
                                || Value::known(bias_val),
                            )?;
                        } else {
                            region.assign_advice(
                                || format!("bias_pad_{}_{}", out_idx, col_idx),
                                self.config.bias,
                                col_idx,
                                || Value::known(Fp::zero()),
                            )?;
                        }

                        let next_val = partial_value + *weight_val * inputs[col_idx];
                        let next_cell = region.assign_advice(
                            || format!("partial_next_{}_{}", out_idx, col_idx),
                            self.config.accum_next,
                            col_idx,
                            || Value::known(next_val),
                        )?;

                        if col_idx == weight_row.len() - 1 {
                            self.config.q_out.enable(&mut region, col_idx)?;
                            let out_cell = region.assign_advice(
                                || format!("out_{}", out_idx),
                                self.config.output,
                                col_idx,
                                || Value::known(expected_out),
                            )?;
                            output_cell_opt = Some(out_cell);
                        } else {
                            region.assign_advice(
                                || format!("out_pad_{}_{}", out_idx, col_idx),
                                self.config.output,
                                col_idx,
                                || Value::known(Fp::zero()),
                            )?;
                        }

                        prev_next = Some(next_cell);
                        partial_value = next_val;
                    }
                    Ok(())
                },
            )?;

            outputs.push(output_cell_opt.expect("输出单元应存在"));
        }

        Ok(outputs)
    }
}
