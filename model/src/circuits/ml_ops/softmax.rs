//! Softmax 层 Halo2 子电路封装。

use crate::utils::lookup::SoftmaxTable;
use halo2_proofs::{
    circuit::{AssignedCell, Layouter, Region, Value},
    plonk::{Advice, Column, ConstraintSystem, ErrorFront as Error, Selector, TableColumn},
    poly::Rotation,
};
use halo2curves::bn256::Fr as Fp;

#[derive(Clone, Debug)]
pub struct SoftmaxConfig {
    pub q_lookup: Selector,
    pub q_norm: Selector,
    pub q_sum: Selector,
    pub q_sum_init: Selector,
    pub q_sum_last: Selector,
    pub input: Column<Advice>,
    pub exp: Column<Advice>,
    pub output: Column<Advice>,
    pub sum_running: Column<Advice>,
    pub sum_next: Column<Advice>,
    pub sum_inv: Column<Advice>,
    pub table_input: TableColumn,
    pub table_exp: TableColumn,
}

impl SoftmaxConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>, table: &(TableColumn, TableColumn)) -> Self {
        let input = meta.advice_column();
        let exp = meta.advice_column();
        let output = meta.advice_column();
        let sum_running = meta.advice_column();
        let sum_next = meta.advice_column();
        let sum_inv = meta.advice_column();

        meta.enable_equality(input);
        meta.enable_equality(output);
        meta.enable_equality(exp);
        meta.enable_equality(sum_running);
        meta.enable_equality(sum_next);
        meta.enable_equality(sum_inv);

        let (table_input, table_exp) = *table;

        let q_lookup = meta.complex_selector();
        meta.lookup("softmax_lookup", |meta| {
            let q = meta.query_selector(q_lookup);
            let inp = meta.query_advice(input, Rotation::cur());
            let ex = meta.query_advice(exp, Rotation::cur());
            vec![(q.clone() * inp, table_input), (q * ex, table_exp)]
        });

        let q_norm = meta.selector();
        meta.create_gate("softmax_normalize", |meta| {
            let q = meta.query_selector(q_norm);
            let ex = meta.query_advice(exp, Rotation::cur());
            let inv = meta.query_advice(sum_inv, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());
            vec![q * (out - ex * inv)]
        });

        let q_sum = meta.selector();
        meta.create_gate("softmax_running_sum", |meta| {
            let q = meta.query_selector(q_sum);
            let run = meta.query_advice(sum_running, Rotation::cur());
            let nxt = meta.query_advice(sum_next, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());
            vec![q * (nxt - (run + out))]
        });

        let q_sum_init = meta.selector();
        meta.create_gate("softmax_sum_init", |meta| {
            let q = meta.query_selector(q_sum_init);
            let run = meta.query_advice(sum_running, Rotation::cur());
            vec![q * run]
        });

        let q_sum_last = meta.selector();
        meta.create_gate("softmax_sum_last", |meta| {
            let q = meta.query_selector(q_sum_last);
            let nxt = meta.query_advice(sum_next, Rotation::cur());
            vec![q * (nxt - halo2_proofs::plonk::Expression::Constant(Fp::one()))]
        });

        Self {
            q_lookup,
            q_norm,
            q_sum,
            q_sum_init,
            q_sum_last,
            input,
            exp,
            output,
            sum_running,
            sum_next,
            sum_inv,
            table_input,
            table_exp,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SoftmaxChip {
    pub config: SoftmaxConfig,
    pub table: SoftmaxTable,
}

impl SoftmaxChip {
    pub fn new(config: SoftmaxConfig, table: SoftmaxTable) -> Self {
        Self { config, table }
    }

    pub fn load(&self, layouter: &mut impl Layouter<Fp>) -> Result<(), Error> {
        self.table
            .load(layouter, self.config.table_input, self.config.table_exp)
    }

    /// `exp_values` 应为 `exp(logits)` 且已按查表 scale 量化；`outputs` 为归一化 softmax 结果。
    pub fn assign(
        &self,
        layouter: &mut impl Layouter<Fp>,
        logits: &[AssignedCell<Fp, Fp>],
        exp_values: &[Fp],
        outputs: &[Fp],
        sum_inv: Fp,
    ) -> Result<Vec<AssignedCell<Fp, Fp>>, Error> {
        let len = logits.len();
        if exp_values.len() != len || outputs.len() != len {
            panic!("softmax assign: length mismatch");
        }

        let mut assigned_outputs = Vec::with_capacity(len);

        layouter.assign_region(
            || "softmax_layer",
            |mut region: Region<'_, Fp>| {
                let mut prev_sum_next: Option<AssignedCell<Fp, Fp>> = None;
                let mut sum_inv_cell: Option<AssignedCell<Fp, Fp>> = None;
                let mut cumulative = Fp::zero();

                for idx in 0..len {
                    self.config.q_lookup.enable(&mut region, idx)?;
                    self.config.q_norm.enable(&mut region, idx)?;
                    self.config.q_sum.enable(&mut region, idx)?;

                    let copied_logit = logits[idx].copy_advice(
                        || format!("softmax_input_{}", idx),
                        &mut region,
                        self.config.input,
                        idx,
                    )?;
                    let _ = copied_logit;

                    region.assign_advice(
                        || format!("softmax_exp_{}", idx),
                        self.config.exp,
                        idx,
                        || Value::known(exp_values[idx]),
                    )?;

                    let sum_inv_cell_row = region.assign_advice(
                        || format!("softmax_sum_inv_{}", idx),
                        self.config.sum_inv,
                        idx,
                        || Value::known(sum_inv),
                    )?;

                    if let Some(first_inv) = &sum_inv_cell {
                        region.constrain_equal(first_inv.cell(), sum_inv_cell_row.cell())?;
                    } else {
                        sum_inv_cell = Some(sum_inv_cell_row.clone());
                    }

                    let run_cell = region.assign_advice(
                        || format!("softmax_sum_run_{}", idx),
                        self.config.sum_running,
                        idx,
                        || Value::known(cumulative),
                    )?;

                    if idx == 0 {
                        self.config.q_sum_init.enable(&mut region, idx)?;
                    } else if let Some(prev) = prev_sum_next.take() {
                        region.constrain_equal(prev.cell(), run_cell.cell())?;
                    }

                    let next_val = cumulative + outputs[idx];
                    let next_cell = region.assign_advice(
                        || format!("softmax_sum_next_{}", idx),
                        self.config.sum_next,
                        idx,
                        || Value::known(next_val),
                    )?;

                    if idx == len - 1 {
                        self.config.q_sum_last.enable(&mut region, idx)?;
                    }

                    let out_cell = region.assign_advice(
                        || format!("softmax_output_{}", idx),
                        self.config.output,
                        idx,
                        || Value::known(outputs[idx]),
                    )?;
                    assigned_outputs.push(out_cell);

                    cumulative = next_val;
                    prev_sum_next = Some(next_cell);
                }
                Ok(())
            },
        )?;

        Ok(assigned_outputs)
    }
}
