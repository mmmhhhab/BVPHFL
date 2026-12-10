//! 卷积层电路（简化版）

use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, ErrorFront as Error, Fixed, Selector},
    poly::Rotation,
};
use halo2curves::bn256::Fr as Fp;

#[derive(Clone, Debug)]
pub struct Conv2dConfig {
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub intermediate: Column<Advice>,
    pub weight: Column<Fixed>,
    pub bias: Column<Fixed>,
    pub selector: Selector,
}

impl Conv2dConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let input = meta.advice_column();
        let output = meta.advice_column();
        let intermediate = meta.advice_column();
        let weight = meta.fixed_column();
        let bias = meta.fixed_column();
        let selector = meta.selector();

        meta.enable_equality(input);
        meta.enable_equality(output);
        meta.enable_equality(intermediate);

        meta.create_gate("conv2d", |meta| {
            let s = meta.query_selector(selector);
            let inp = meta.query_advice(input, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());
            let inter = meta.query_advice(intermediate, Rotation::cur());
            let w = meta.query_fixed(weight, Rotation::cur());
            let b = meta.query_fixed(bias, Rotation::cur());

            vec![
                s.clone() * (inter.clone() - inp * w),
                s * (out - (inter + b)),
            ]
        });

        Self {
            input,
            output,
            intermediate,
            weight,
            bias,
            selector,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Conv2dCircuit {
    pub input: Vec<Fp>,
    pub weights: Vec<Fp>,
    pub bias: Fp,
    pub output: Vec<Fp>,
}

impl Conv2dCircuit {
    pub fn new(input: Vec<Fp>, weights: Vec<Fp>, bias: Fp) -> Self {
        let output = Self::compute_conv(&input, &weights, bias);
        Self {
            input,
            weights,
            bias,
            output,
        }
    }

    fn compute_conv(input: &[Fp], weights: &[Fp], bias: Fp) -> Vec<Fp> {
        let output_size = input.len().min(weights.len());
        let mut output = Vec::with_capacity(output_size);

        for i in 0..output_size {
            output.push(input[i] * weights[i] + bias);
        }

        output
    }
}

impl Circuit<Fp> for Conv2dCircuit {
    type Config = Conv2dConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            input: vec![Fp::zero(); self.input.len()],
            weights: vec![Fp::zero(); self.weights.len()],
            bias: Fp::zero(),
            output: vec![Fp::zero(); self.output.len()],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        Conv2dConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        layouter.assign_region(
            || "conv2d",
            |mut region| {
                for i in 0..self.input.len().min(100) {
                    config.selector.enable(&mut region, i)?;

                    region.assign_advice(
                        || "input",
                        config.input,
                        i,
                        || Value::known(self.input[i]),
                    )?;

                    let inter = self.input[i] * self.weights[i];
                    region.assign_advice(
                        || "intermediate",
                        config.intermediate,
                        i,
                        || Value::known(inter),
                    )?;

                    region.assign_advice(
                        || "output",
                        config.output,
                        i,
                        || Value::known(self.output[i]),
                    )?;

                    region.assign_fixed(
                        || "weight",
                        config.weight,
                        i,
                        || Value::known(self.weights[i]),
                    )?;

                    region.assign_fixed(|| "bias", config.bias, i, || Value::known(self.bias))?;
                }
                Ok(())
            },
        )
    }
}
