use halo2_proofs::{
    circuit::{AssignedCell, Layouter, Value},
    plonk::{Advice, Column, ConstraintSystem, ErrorFront as Error, Expression, Fixed, Selector},
};
use halo2curves::bn256::Fr as Fp;

use super::poseidon_params::{poseidon_default_capacity, poseidon_round_plan, POSEIDON_T};

#[derive(Clone, Debug)]
pub struct PoseidonHashOneConfig {
    pub input: Column<Advice>,
    pub state: [Column<Advice>; POSEIDON_T],
    pub next: [Column<Advice>; POSEIDON_T],
    pub rc: [Column<Fixed>; POSEIDON_T],
    pub matrix: [[Column<Fixed>; POSEIDON_T]; POSEIDON_T],
    pub init_selector: Selector,
    pub full_selector: Selector,
    pub partial_selector: Selector,
}

impl PoseidonHashOneConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let input = meta.advice_column();
        let state = std::array::from_fn(|_| meta.advice_column());
        let next = std::array::from_fn(|_| meta.advice_column());
        let rc = std::array::from_fn(|_| meta.fixed_column());
        let matrix = std::array::from_fn(|_| std::array::from_fn(|_| meta.fixed_column()));
        let init_selector = meta.selector();
        let full_selector = meta.selector();
        let partial_selector = meta.selector();

        meta.enable_equality(input);
        for col in state.iter().chain(next.iter()) {
            meta.enable_equality(*col);
        }

        let start = poseidon_round_plan().start_constants;
        let cap_with_start = poseidon_default_capacity() + start[0];
        let one_with_start = Fp::one() + start[2];

        meta.create_gate("poseidon_hash_one_init", |meta| {
            let s = meta.query_selector(init_selector);
            let inp = meta.query_advice(input, halo2_proofs::poly::Rotation::cur());
            let st = state.map(|c| meta.query_advice(c, halo2_proofs::poly::Rotation::cur()));
            vec![
                s.clone() * (st[0].clone() - Expression::Constant(cap_with_start)),
                s.clone() * (st[1].clone() - (inp + Expression::Constant(start[1]))),
                s.clone() * (st[2].clone() - Expression::Constant(one_with_start)),
                s.clone() * (st[3].clone() - Expression::Constant(start[3])),
                s * (st[4].clone() - Expression::Constant(start[4])),
            ]
        });

        meta.create_gate("poseidon_hash_one_full_round", |meta| {
            let s = meta.query_selector(full_selector);
            round_transition_constraints(meta, &state, &next, &rc, &matrix, true)
                .into_iter()
                .map(|expr| s.clone() * expr)
                .collect::<Vec<_>>()
        });

        meta.create_gate("poseidon_hash_one_partial_round", |meta| {
            let s = meta.query_selector(partial_selector);
            round_transition_constraints(meta, &state, &next, &rc, &matrix, false)
                .into_iter()
                .map(|expr| s.clone() * expr)
                .collect::<Vec<_>>()
        });

        Self {
            input,
            state,
            next,
            rc,
            matrix,
            init_selector,
            full_selector,
            partial_selector,
        }
    }

    pub fn assign_hash_one_from_cell(
        &self,
        layouter: &mut impl Layouter<Fp>,
        input_cell: &AssignedCell<Fp, Fp>,
    ) -> Result<AssignedCell<Fp, Fp>, Error> {
        self.assign_hash_one_from_cell_with_value(layouter, input_cell, input_cell.value().copied())
    }

    pub fn assign_hash_one_from_cell_with_value(
        &self,
        layouter: &mut impl Layouter<Fp>,
        input_cell: &AssignedCell<Fp, Fp>,
        input_value: Value<Fp>,
    ) -> Result<AssignedCell<Fp, Fp>, Error> {
        let plan = poseidon_round_plan();
        let mut output_cell: Option<AssignedCell<Fp, Fp>> = None;
        let mut copied_input_cell: Option<AssignedCell<Fp, Fp>> = None;
        layouter.assign_region(
            || "poseidon_hash_one",
            |mut region| {
                let mut current: [Value<Fp>; POSEIDON_T] = [
                    Value::known(poseidon_default_capacity() + plan.start_constants[0]),
                    input_value.map(|v| v + plan.start_constants[1]),
                    Value::known(Fp::one() + plan.start_constants[2]),
                    Value::known(plan.start_constants[3]),
                    Value::known(plan.start_constants[4]),
                ];

                let mut previous_next_cells: Option<[AssignedCell<Fp, Fp>; POSEIDON_T]> = None;
                for (row, round) in plan.rounds.iter().enumerate() {
                    if row == 0 {
                        self.init_selector.enable(&mut region, row)?;
                        let assigned_input = region.assign_advice(
                            || "poseidon_hash_input",
                            self.input,
                            row,
                            || input_value,
                        )?;
                        copied_input_cell = Some(assigned_input);
                    }

                    if round.partial_round {
                        self.partial_selector.enable(&mut region, row)?;
                    } else {
                        self.full_selector.enable(&mut region, row)?;
                    }

                    for idx in 0..POSEIDON_T {
                        let cell = region.assign_advice(
                            || format!("poseidon_state_{}_{}", row, idx),
                            self.state[idx],
                            row,
                            || current[idx],
                        )?;
                        if let Some(prev) = &previous_next_cells {
                            region.constrain_equal(prev[idx].cell(), cell.cell())?;
                        }

                        region.assign_fixed(
                            || format!("poseidon_rc_{}_{}", row, idx),
                            self.rc[idx],
                            row,
                            || Value::known(round.constants[idx]),
                        )?;
                        for j in 0..POSEIDON_T {
                            region.assign_fixed(
                                || format!("poseidon_m_{}_{}_{}", row, idx, j),
                                self.matrix[idx][j],
                                row,
                                || Value::known(round.matrix[idx][j]),
                            )?;
                        }
                    }

                    let mut transformed: [Value<Fp>; POSEIDON_T] =
                        std::array::from_fn(|_| Value::known(Fp::zero()));
                    for idx in 0..POSEIDON_T {
                        let added = current[idx].map(|v| v + round.constants[idx]);
                        transformed[idx] = if round.partial_round && idx > 0 {
                            added
                        } else {
                            added.map(pow5)
                        };
                    }
                    let mut next_vals: [Value<Fp>; POSEIDON_T] =
                        std::array::from_fn(|_| Value::known(Fp::zero()));
                    for i in 0..POSEIDON_T {
                        let mut acc = Value::known(Fp::zero());
                        for (j, value) in transformed.iter().enumerate() {
                            let coeff = round.matrix[i][j];
                            acc = acc.zip(*value).map(|(a, v)| a + coeff * v);
                        }
                        next_vals[i] = acc;
                    }

                    let mut next_cells_vec = Vec::with_capacity(POSEIDON_T);
                    for idx in 0..POSEIDON_T {
                        let cell = region.assign_advice(
                            || format!("poseidon_next_{}_{}", row, idx),
                            self.next[idx],
                            row,
                            || next_vals[idx],
                        )?;
                        next_cells_vec.push(cell);
                    }
                    let next_cells: [AssignedCell<Fp, Fp>; POSEIDON_T] =
                        next_cells_vec.try_into().expect("exact next cell count");
                    output_cell = Some(next_cells[1].clone());
                    previous_next_cells = Some(next_cells);
                    current = next_vals;
                }
                Ok(())
            },
        )?;
        if let Some(link_cell) = copied_input_cell {
            layouter.assign_region(
                || "poseidon_hash_input_link",
                |mut region| region.constrain_equal(link_cell.cell(), input_cell.cell()),
            )?;
        }
        output_cell.ok_or(Error::Synthesis)
    }

    pub fn assign_hash_one(
        &self,
        layouter: &mut impl Layouter<Fp>,
        input: Fp,
    ) -> Result<AssignedCell<Fp, Fp>, Error> {
        let input_cell = layouter.assign_region(
            || "poseidon_hash_input_cell",
            |mut region| {
                region.assign_advice(
                    || "poseidon_hash_input",
                    self.input,
                    0,
                    || Value::known(input),
                )
            },
        )?;
        self.assign_hash_one_from_cell(layouter, &input_cell)
    }
}

fn round_transition_constraints(
    meta: &mut halo2_proofs::plonk::VirtualCells<'_, Fp>,
    state_cols: &[Column<Advice>; POSEIDON_T],
    next_cols: &[Column<Advice>; POSEIDON_T],
    rc_cols: &[Column<Fixed>; POSEIDON_T],
    matrix_cols: &[[Column<Fixed>; POSEIDON_T]; POSEIDON_T],
    full_round: bool,
) -> Vec<Expression<Fp>> {
    let state = state_cols.map(|c| meta.query_advice(c, halo2_proofs::poly::Rotation::cur()));
    let next = next_cols.map(|c| meta.query_advice(c, halo2_proofs::poly::Rotation::cur()));
    let rc = rc_cols.map(|c| meta.query_fixed(c, halo2_proofs::poly::Rotation::cur()));
    let matrix = matrix_cols
        .map(|row| row.map(|c| meta.query_fixed(c, halo2_proofs::poly::Rotation::cur())));

    let mut transformed = Vec::with_capacity(POSEIDON_T);
    for idx in 0..POSEIDON_T {
        let added = state[idx].clone() + rc[idx].clone();
        let val = if full_round || idx == 0 {
            pow5_expr(added)
        } else {
            added
        };
        transformed.push(val);
    }

    let mut constraints = Vec::with_capacity(POSEIDON_T);
    for i in 0..POSEIDON_T {
        let mut expected = Expression::Constant(Fp::zero());
        for (j, value) in transformed.iter().enumerate() {
            expected = expected + matrix[i][j].clone() * value.clone();
        }
        constraints.push(next[i].clone() - expected);
    }
    constraints
}

fn pow5_expr(expr: Expression<Fp>) -> Expression<Fp> {
    let sq = expr.clone() * expr.clone();
    let quad = sq.clone() * sq;
    quad * expr
}

fn pow5(value: Fp) -> Fp {
    let sq = value * value;
    let quad = sq * sq;
    quad * value
}
