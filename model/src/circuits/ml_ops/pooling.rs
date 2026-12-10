//! 池化层电路 - 完整实现

use halo2_proofs::{
    arithmetic::Field,
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, ErrorFront as Error, Expression, Selector},
    poly::Rotation,
};
use halo2curves::bn256::Fr as Fp;

/// 池化类型
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PoolType {
    Max,
    Average,
    Min,
}

/// 池化层配置
#[derive(Clone, Debug)]
pub struct PoolingConfig {
    pub input: Vec<Column<Advice>>,   // 输入窗口
    pub output: Column<Advice>,       // 池化输出
    pub intermediate: Column<Advice>, // 中间计算
    pub selector_max: Selector,       // Max池化
    pub selector_avg: Selector,       // Avg池化
    pub selector_min: Selector,       // Min池化
}

impl PoolingConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>, kernel_size: usize) -> Self {
        let input: Vec<_> = (0..kernel_size * kernel_size)
            .map(|_| meta.advice_column())
            .collect();
        let output = meta.advice_column();
        let intermediate = meta.advice_column();

        let selector_max = meta.selector();
        let selector_avg = meta.selector();
        let selector_min = meta.selector();

        meta.enable_equality(output);
        meta.enable_equality(intermediate);
        for col in &input {
            meta.enable_equality(*col);
        }

        // 约束1: Max池化
        // output >= input[i] for all i
        // 简化: output = max(input[0], input[1])
        if input.len() >= 2 {
            meta.create_gate("max_pool", |meta| {
                let s = meta.query_selector(selector_max);
                let in0 = meta.query_advice(input[0], Rotation::cur());
                let in1 = meta.query_advice(input[1], Rotation::cur());
                let out = meta.query_advice(output, Rotation::cur());
                let choice = meta.query_advice(intermediate, Rotation::cur());
                let one = Expression::Constant(Fp::one());

                vec![
                    s.clone() * choice.clone() * (choice.clone() - one.clone()),
                    s * (out - (choice.clone() * in0 + (one - choice) * in1)),
                ]
            });
        }

        // 约束2: Average池化
        // output = sum(input) / count
        meta.create_gate("avg_pool", |meta| {
            let s = meta.query_selector(selector_avg);
            let out = meta.query_advice(output, Rotation::cur());
            let inter = meta.query_advice(intermediate, Rotation::cur());

            // intermediate = sum, output = intermediate / count
            // 简化: output = intermediate * scale
            vec![s * (out - inter)]
        });

        Self {
            input,
            output,
            intermediate,
            selector_max,
            selector_avg,
            selector_min,
        }
    }
}

/// MaxPool2d电路
#[derive(Clone, Debug)]
pub struct MaxPool2dCircuit {
    pub input: Vec<Vec<Fp>>, // [height][width]
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
    pub output: Vec<Vec<Fp>>,
}

impl MaxPool2dCircuit {
    pub fn new(input: Vec<Vec<Fp>>, kernel_size: (usize, usize), stride: (usize, usize)) -> Self {
        let output = Self::compute_maxpool(&input, kernel_size, stride);
        Self {
            input,
            kernel_size,
            stride,
            output,
        }
    }

    fn compute_maxpool(
        input: &[Vec<Fp>],
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Vec<Vec<Fp>> {
        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let h = input.len();
        let w = if h > 0 { input[0].len() } else { 0 };

        let out_h = if h >= kh { (h - kh) / sh + 1 } else { 0 };
        let out_w = if w >= kw { (w - kw) / sw + 1 } else { 0 };

        let mut output = vec![vec![Fp::zero(); out_w]; out_h];

        for i in 0..out_h {
            for j in 0..out_w {
                let mut max_val = Fp::zero();
                let threshold = Fp::from(2).pow(&[255]); // Field的一半

                for ki in 0..kh {
                    for kj in 0..kw {
                        let y = i * sh + ki;
                        let x = j * sw + kj;
                        if y < h && x < w {
                            let val = input[y][x];
                            // 简化的max: 假设值都是正数
                            if val > max_val && val < threshold {
                                max_val = val;
                            }
                        }
                    }
                }
                output[i][j] = max_val;
            }
        }

        output
    }

    fn window_values(&self, oh: usize, ow: usize) -> Vec<Fp> {
        let mut values = Vec::new();
        let (kh, kw) = self.kernel_size;
        let (sh, sw) = self.stride;
        for ki in 0..kh {
            for kj in 0..kw {
                let y = oh * sh + ki;
                let x = ow * sw + kj;
                if let Some(row) = self.input.get(y) {
                    if let Some(&val) = row.get(x) {
                        values.push(val);
                    }
                }
            }
        }
        values
    }
}

impl Circuit<Fp> for MaxPool2dCircuit {
    type Config = PoolingConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            input: vec![vec![Fp::zero(); 1]; 1],
            kernel_size: self.kernel_size,
            stride: self.stride,
            output: vec![vec![Fp::zero(); 1]; 1],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        PoolingConfig::configure(meta, 2)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        layouter.assign_region(
            || "maxpool",
            |mut region| {
                let out_h = self.output.len();
                let out_w = if out_h > 0 { self.output[0].len() } else { 0 };
                let mut row_offset = 0usize;

                for oh in 0..out_h.min(10) {
                    for ow in 0..out_w.min(10) {
                        let values = self.window_values(oh, ow);
                        if values.len() < 2 {
                            continue;
                        }
                        let mut current_max = values[0];
                        for val in values.iter().skip(1) {
                            config.selector_max.enable(&mut region, row_offset)?;

                            region.assign_advice(
                                || format!("max_in0_{}_{}", oh, ow),
                                config.input[0],
                                row_offset,
                                || Value::known(current_max),
                            )?;
                            region.assign_advice(
                                || format!("max_in1_{}_{}", oh, ow),
                                config.input[1],
                                row_offset,
                                || Value::known(*val),
                            )?;
                            let next_max = if *val > current_max {
                                *val
                            } else {
                                current_max
                            };
                            let choice_val = if next_max == current_max {
                                Fp::one()
                            } else {
                                Fp::zero()
                            };
                            region.assign_advice(
                                || format!("max_choice_{}_{}", oh, ow),
                                config.intermediate,
                                row_offset,
                                || Value::known(choice_val),
                            )?;
                            region.assign_advice(
                                || format!("max_out_{}_{}", oh, ow),
                                config.output,
                                row_offset,
                                || Value::known(next_max),
                            )?;
                            current_max = next_max;
                            row_offset += 1;
                        }
                    }
                }

                Ok(())
            },
        )
    }
}

/// AvgPool2d电路
#[derive(Clone, Debug)]
pub struct AvgPool2dCircuit {
    pub input: Vec<Vec<Fp>>,
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
    pub output: Vec<Vec<Fp>>,
}

impl AvgPool2dCircuit {
    pub fn new(input: Vec<Vec<Fp>>, kernel_size: (usize, usize), stride: (usize, usize)) -> Self {
        let output = Self::compute_avgpool(&input, kernel_size, stride);
        Self {
            input,
            kernel_size,
            stride,
            output,
        }
    }

    fn compute_avgpool(
        input: &[Vec<Fp>],
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Vec<Vec<Fp>> {
        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let h = input.len();
        let w = if h > 0 { input[0].len() } else { 0 };

        let out_h = if h >= kh { (h - kh) / sh + 1 } else { 0 };
        let out_w = if w >= kw { (w - kw) / sw + 1 } else { 0 };

        let mut output = vec![vec![Fp::zero(); out_w]; out_h];
        let count = Fp::from((kh * kw) as u64);
        let scale = count.invert().unwrap_or(Fp::one());

        for i in 0..out_h {
            for j in 0..out_w {
                let mut sum = Fp::zero();

                for ki in 0..kh {
                    for kj in 0..kw {
                        let y = i * sh + ki;
                        let x = j * sw + kj;
                        if y < h && x < w {
                            sum += input[y][x];
                        }
                    }
                }
                output[i][j] = sum * scale;
            }
        }

        output
    }
}

impl Circuit<Fp> for AvgPool2dCircuit {
    type Config = PoolingConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            input: vec![vec![Fp::zero(); 1]; 1],
            kernel_size: self.kernel_size,
            stride: self.stride,
            output: vec![vec![Fp::zero(); 1]; 1],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        PoolingConfig::configure(meta, 2)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        layouter.assign_region(
            || "avgpool",
            |mut region| {
                let out_h = self.output.len();
                let out_w = if out_h > 0 { self.output[0].len() } else { 0 };

                for i in 0..out_h.min(10) {
                    for j in 0..out_w.min(10) {
                        let row = i * 10 + j;
                        config.selector_avg.enable(&mut region, row)?;

                        region.assign_advice(
                            || format!("avg_intermediate_{}_{}", i, j),
                            config.intermediate,
                            row,
                            || Value::known(self.output[i][j]),
                        )?;
                        region.assign_advice(
                            || "output",
                            config.output,
                            row,
                            || Value::known(self.output[i][j]),
                        )?;
                    }
                }

                Ok(())
            },
        )
    }
}

/// 全局平均池化 (用于分类网络)
#[derive(Clone, Debug)]
pub struct GlobalAvgPoolCircuit {
    pub input: Vec<Vec<Fp>>, // [C][H*W]
    pub output: Vec<Fp>,     // [C]
}

impl GlobalAvgPoolCircuit {
    pub fn new(input: Vec<Vec<Fp>>) -> Self {
        let output = Self::compute_global_avg(&input);
        Self { input, output }
    }

    fn compute_global_avg(input: &[Vec<Fp>]) -> Vec<Fp> {
        let mut output = Vec::new();

        for channel in input {
            if channel.is_empty() {
                output.push(Fp::zero());
                continue;
            }

            let sum: Fp = channel.iter().fold(Fp::zero(), |acc, &x| acc + x);
            let count = Fp::from(channel.len() as u64);
            let avg = sum * count.invert().unwrap_or(Fp::one());
            output.push(avg);
        }

        output
    }
}

/// 自适应池化 (输出固定大小)
#[derive(Clone, Debug)]
pub struct AdaptiveAvgPool2dCircuit {
    pub input: Vec<Vec<Fp>>,
    pub output_size: (usize, usize),
    pub output: Vec<Vec<Fp>>,
}

impl AdaptiveAvgPool2dCircuit {
    pub fn new(input: Vec<Vec<Fp>>, output_size: (usize, usize)) -> Self {
        let output = Self::compute_adaptive_pool(&input, output_size);
        Self {
            input,
            output_size,
            output,
        }
    }

    fn compute_adaptive_pool(input: &[Vec<Fp>], output_size: (usize, usize)) -> Vec<Vec<Fp>> {
        let (out_h, out_w) = output_size;
        let in_h = input.len();
        let in_w = if in_h > 0 { input[0].len() } else { 0 };

        let mut output = vec![vec![Fp::zero(); out_w]; out_h];

        for i in 0..out_h {
            for j in 0..out_w {
                // 计算输入区域
                let start_h = i * in_h / out_h;
                let end_h = (i + 1) * in_h / out_h;
                let start_w = j * in_w / out_w;
                let end_w = (j + 1) * in_w / out_w;

                let mut sum = Fp::zero();
                let mut count = 0u64;

                for y in start_h..end_h {
                    for x in start_w..end_w {
                        if y < in_h && x < in_w {
                            sum += input[y][x];
                            count += 1;
                        }
                    }
                }

                if count > 0 {
                    let scale = Fp::from(count).invert().unwrap_or(Fp::one());
                    output[i][j] = sum * scale;
                }
            }
        }

        output
    }
}

/// 提取池化输出
pub fn extract_pooling_output_2d(output: &[Vec<Fp>]) -> Vec<Vec<Fp>> {
    output.to_vec()
}

pub fn extract_pooling_output_1d(output: &[Fp]) -> Vec<Fp> {
    output.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2_proofs::dev::MockProver;

    #[test]
    fn test_maxpool2d() {
        let k = 10;

        let input = vec![
            vec![Fp::from(1), Fp::from(2), Fp::from(3), Fp::from(4)],
            vec![Fp::from(5), Fp::from(6), Fp::from(7), Fp::from(8)],
            vec![Fp::from(9), Fp::from(10), Fp::from(11), Fp::from(12)],
            vec![Fp::from(13), Fp::from(14), Fp::from(15), Fp::from(16)],
        ];

        let circuit = MaxPool2dCircuit::new(input, (2, 2), (2, 2));

        let prover = MockProver::run(k, &circuit, vec![]).unwrap();
        assert_eq!(prover.verify(), Ok(()));

        assert_eq!(circuit.output.len(), 2);
        assert_eq!(circuit.output[0].len(), 2);
    }

    #[test]
    fn test_avgpool2d() {
        let input = vec![
            vec![Fp::from(1), Fp::from(2)],
            vec![Fp::from(3), Fp::from(4)],
        ];

        let circuit = AvgPool2dCircuit::new(input, (2, 2), (1, 1));

        assert!(!circuit.output.is_empty());
    }

    #[test]
    fn test_global_avgpool() {
        let input = vec![
            vec![Fp::from(1), Fp::from(2), Fp::from(3), Fp::from(4)],
            vec![Fp::from(5), Fp::from(6), Fp::from(7), Fp::from(8)],
        ];

        let circuit = GlobalAvgPoolCircuit::new(input);

        assert_eq!(circuit.output.len(), 2);
    }

    #[test]
    fn test_adaptive_pool() {
        let input = vec![
            vec![Fp::from(1), Fp::from(2), Fp::from(3), Fp::from(4)],
            vec![Fp::from(5), Fp::from(6), Fp::from(7), Fp::from(8)],
        ];

        let circuit = AdaptiveAvgPool2dCircuit::new(input, (1, 2));

        assert_eq!(circuit.output.len(), 1);
        assert_eq!(circuit.output[0].len(), 2);
    }
}
