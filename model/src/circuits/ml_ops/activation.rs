//! ReLU 激活层 Halo2 子电路，使用查找表约束非线性。

use crate::utils::lookup::ReluTable;
use halo2_proofs::{
    circuit::{AssignedCell, Layouter},
    plonk::{Advice, Column, ConstraintSystem, ErrorFront as Error, Selector, TableColumn},
};
use halo2curves::bn256::Fr as Fp;

#[derive(Clone, Debug)]
pub struct ReluConfig {
    pub q_lookup: Selector,
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub table_input: TableColumn,
    pub table_output: TableColumn,
}

impl ReluConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>, table: &(TableColumn, TableColumn)) -> Self {
        let input = meta.advice_column();
        let output = meta.advice_column();

        meta.enable_equality(input);
        meta.enable_equality(output);

        let q_lookup = meta.complex_selector();
        let (table_input, table_output) = *table;

        meta.lookup("relu_lookup", |meta| {
            let q = meta.query_selector(q_lookup);
            let inp = meta.query_advice(input, halo2_proofs::poly::Rotation::cur());
            let out = meta.query_advice(output, halo2_proofs::poly::Rotation::cur());
            vec![(q.clone() * inp, table_input), (q * out, table_output)]
        });

        Self {
            q_lookup,
            input,
            output,
            table_input,
            table_output,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReluChip {
    pub config: ReluConfig,
    pub table: ReluTable,
}

impl ReluChip {
    pub fn new(config: ReluConfig, table: ReluTable) -> Self {
        Self { config, table }
    }

    pub fn load(&self, layouter: &mut impl Layouter<Fp>) -> Result<(), Error> {
        self.table
            .load(layouter, self.config.table_input, self.config.table_output)
    }

    pub fn assign(
        &self,
        layouter: &mut impl Layouter<Fp>,
        inputs: &[AssignedCell<Fp, Fp>],
    ) -> Result<Vec<AssignedCell<Fp, Fp>>, Error> {
        let mut outputs = Vec::with_capacity(inputs.len());

        layouter.assign_region(
            || "relu_layer",
            |mut region| {
                for (row, input_cell) in inputs.iter().enumerate() {
                    self.config.q_lookup.enable(&mut region, row)?;
                    let copied_input = input_cell.copy_advice(
                        || format!("relu_input_{}", row),
                        &mut region,
                        self.config.input,
                        row,
                    )?;

                    let witness_output =
                        input_cell
                            .value()
                            .map(|v| if *v >= Fp::zero() { *v } else { Fp::zero() });

                    let out_cell = region.assign_advice(
                        || format!("relu_output_{}", row),
                        self.config.output,
                        row,
                        || witness_output,
                    )?;

                    outputs.push(out_cell);

                    // 确保输入副本保留供后续层使用
                    let _ = copied_input;
                }
                Ok(())
            },
        )?;

        Ok(outputs)
    }
}
