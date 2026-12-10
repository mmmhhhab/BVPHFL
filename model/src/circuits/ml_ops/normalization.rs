//! 归一化层电路
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, ErrorFront as Error, Fixed, Selector},
};
use halo2curves::bn256::Fr as Fp;

#[derive(Clone, Debug)]
pub struct BatchNormConfig {
    pub input: Column<Advice>,
    pub output: Column<Advice>,
    pub gamma: Column<Fixed>,
    pub beta: Column<Fixed>,
    pub selector: Selector,
}

impl BatchNormConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let input = meta.advice_column();
        let output = meta.advice_column();
        let gamma = meta.fixed_column();
        let beta = meta.fixed_column();
        let selector = meta.selector();

        meta.enable_equality(input);
        meta.enable_equality(output);

        Self {
            input,
            output,
            gamma,
            beta,
            selector,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BatchNormCircuit {
    pub input: Vec<Fp>,
    pub gamma: Fp,
    pub beta: Fp,
    pub output: Vec<Fp>,
}

impl BatchNormCircuit {
    pub fn new(input: Vec<Fp>, gamma: Fp, beta: Fp) -> Self {
        let output = input.iter().map(|&x| gamma * x + beta).collect();
        Self {
            input,
            gamma,
            beta,
            output,
        }
    }
}

impl Circuit<Fp> for BatchNormCircuit {
    type Config = BatchNormConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            input: vec![Fp::zero(); self.input.len()],
            gamma: Fp::zero(),
            beta: Fp::zero(),
            output: vec![Fp::zero(); self.output.len()],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        BatchNormConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        layouter.assign_region(
            || "batchnorm",
            |mut region| {
                for i in 0..self.input.len().min(100) {
                    config.selector.enable(&mut region, i)?;

                    region.assign_advice(
                        || "input",
                        config.input,
                        i,
                        || Value::known(self.input[i]),
                    )?;

                    region.assign_advice(
                        || "output",
                        config.output,
                        i,
                        || Value::known(self.output[i]),
                    )?;
                }
                Ok(())
            },
        )
    }
}
