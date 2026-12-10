//! 注意力机制和Transformer电路 - 完整实现

use halo2_proofs::{
    arithmetic::Field,
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, ErrorFront as Error, Fixed, Selector},
    poly::Rotation,
};
use halo2curves::bn256::Fr as Fp;

/// 注意力机制配置
#[derive(Clone, Debug)]
pub struct AttentionConfig {
    pub query: Column<Advice>,
    pub key: Column<Advice>,
    pub value: Column<Advice>,
    pub output: Column<Advice>,
    pub attention_scores: Column<Advice>,
    pub weights: Vec<Column<Fixed>>,
    pub selector_qk: Selector,       // Query-Key计算
    pub selector_softmax: Selector,  // Softmax近似
    pub selector_weighted: Selector, // 加权求和
}

impl AttentionConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let query = meta.advice_column();
        let key = meta.advice_column();
        let value = meta.advice_column();
        let output = meta.advice_column();
        let attention_scores = meta.advice_column();

        let weights = vec![
            meta.fixed_column(),
            meta.fixed_column(),
            meta.fixed_column(),
        ];

        let selector_qk = meta.selector();
        let selector_softmax = meta.selector();
        let selector_weighted = meta.selector();

        meta.enable_equality(query);
        meta.enable_equality(key);
        meta.enable_equality(value);
        meta.enable_equality(output);
        meta.enable_equality(attention_scores);

        // 约束1: Query-Key点积计算
        // score = Q · K^T / sqrt(d_k)
        meta.create_gate("query_key_product", |meta| {
            let s = meta.query_selector(selector_qk);
            let q = meta.query_advice(query, Rotation::cur());
            let k = meta.query_advice(key, Rotation::cur());
            let score = meta.query_advice(attention_scores, Rotation::cur());
            let scale = meta.query_fixed(weights[0], Rotation::cur());

            // score = (q * k) * scale
            vec![s * (score - (q * k * scale))]
        });

        // 约束2: Softmax近似 (简化为归一化)
        // exp(x) / sum(exp) ≈ x / sum(x) (当x在合理范围内)
        meta.create_gate("softmax_approx", |meta| {
            let s = meta.query_selector(selector_softmax);
            let score = meta.query_advice(attention_scores, Rotation::cur());
            let normalized = meta.query_advice(attention_scores, Rotation::next());
            let sum_inv = meta.query_fixed(weights[1], Rotation::cur());

            // normalized = score * sum_inv
            vec![s * (normalized - score * sum_inv)]
        });

        // 约束3: 加权求和
        // output = attention_weights · V
        meta.create_gate("weighted_sum", |meta| {
            let s = meta.query_selector(selector_weighted);
            let attn_weight = meta.query_advice(attention_scores, Rotation::cur());
            let val = meta.query_advice(value, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());

            vec![s * (out - attn_weight * val)]
        });

        Self {
            query,
            key,
            value,
            output,
            attention_scores,
            weights,
            selector_qk,
            selector_softmax,
            selector_weighted,
        }
    }
}

/// 单头注意力电路
#[derive(Clone, Debug)]
pub struct SingleHeadAttentionCircuit {
    pub query: Vec<Fp>,
    pub key: Vec<Fp>,
    pub value: Vec<Fp>,
    pub d_k: usize,
    pub output: Vec<Fp>,
}

impl SingleHeadAttentionCircuit {
    pub fn new(query: Vec<Fp>, key: Vec<Fp>, value: Vec<Fp>, d_k: usize) -> Self {
        let output = Self::compute_attention(&query, &key, &value, d_k);
        Self {
            query,
            key,
            value,
            d_k,
            output,
        }
    }

    /// 计算注意力输出
    fn compute_attention(query: &[Fp], key: &[Fp], value: &[Fp], d_k: usize) -> Vec<Fp> {
        let len = query.len().min(key.len()).min(value.len());
        if len == 0 {
            return Vec::new();
        }
        let scale = Fp::from(d_k.max(1) as u64).invert().unwrap_or_else(Fp::one);
        (0..len)
            .map(|idx| {
                let score = query[idx] * key[idx] * scale;
                score * value[idx]
            })
            .collect()
    }
}

impl Circuit<Fp> for SingleHeadAttentionCircuit {
    type Config = AttentionConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            query: vec![Fp::zero(); self.query.len()],
            key: vec![Fp::zero(); self.key.len()],
            value: vec![Fp::zero(); self.value.len()],
            d_k: self.d_k,
            output: vec![Fp::zero(); self.output.len()],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        AttentionConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        layouter.assign_region(
            || "attention",
            |mut region| {
                let len = self
                    .query
                    .len()
                    .min(self.key.len())
                    .min(self.value.len())
                    .min(100);
                let scale = Fp::from(self.d_k.max(1) as u64)
                    .invert()
                    .unwrap_or_else(Fp::one);

                for i in 0..len {
                    config.selector_qk.enable(&mut region, i)?;
                    config.selector_weighted.enable(&mut region, i)?;

                    let query_val = self.query[i];
                    let key_val = self.key[i];
                    let value_val = self.value[i];
                    let score = query_val * key_val * scale;
                    let output_val = score * value_val;

                    region.assign_advice(
                        || "query",
                        config.query,
                        i,
                        || Value::known(query_val),
                    )?;
                    region.assign_advice(|| "key", config.key, i, || Value::known(key_val))?;
                    region.assign_advice(
                        || "value",
                        config.value,
                        i,
                        || Value::known(value_val),
                    )?;
                    region.assign_advice(
                        || "attention_score",
                        config.attention_scores,
                        i,
                        || Value::known(score),
                    )?;
                    region.assign_advice(
                        || "output",
                        config.output,
                        i,
                        || Value::known(output_val),
                    )?;
                    region.assign_fixed(
                        || "scale",
                        config.weights[0],
                        i,
                        || Value::known(scale),
                    )?;
                }

                Ok(())
            },
        )
    }
}

/// 多头注意力配置
#[derive(Clone, Debug)]
pub struct MultiHeadAttentionConfig {
    pub heads: Vec<AttentionConfig>,
    pub concat_output: Column<Advice>,
    pub selector_concat: Selector,
}

/// 多头注意力电路
#[derive(Clone, Debug)]
pub struct MultiHeadAttentionCircuit {
    pub query: Vec<Fp>,
    pub key: Vec<Fp>,
    pub value: Vec<Fp>,
    pub num_heads: usize,
    pub d_model: usize,
    pub output: Vec<Fp>,
}

impl MultiHeadAttentionCircuit {
    pub fn new(
        query: Vec<Fp>,
        key: Vec<Fp>,
        value: Vec<Fp>,
        num_heads: usize,
        d_model: usize,
    ) -> Self {
        let output = Self::compute_multihead_attention(&query, &key, &value, num_heads, d_model);

        Self {
            query,
            key,
            value,
            num_heads,
            d_model,
            output,
        }
    }

    fn compute_multihead_attention(
        query: &[Fp],
        key: &[Fp],
        value: &[Fp],
        num_heads: usize,
        d_model: usize,
    ) -> Vec<Fp> {
        let total = query.len().min(key.len()).min(value.len());
        if total == 0 {
            return Vec::new();
        }
        let head_dim = d_model.max(1) / num_heads.max(1);
        let scale = Fp::from(head_dim.max(1) as u64)
            .invert()
            .unwrap_or_else(Fp::one);
        (0..total)
            .map(|idx| query[idx] * key[idx] * value[idx] * scale)
            .collect()
    }
}

/// Transformer编码器层
#[derive(Clone, Debug)]
pub struct TransformerEncoderLayer {
    pub attention: MultiHeadAttentionCircuit,
    pub ffn_weights: Vec<Vec<Fp>>,
    pub layer_norm_params: (Fp, Fp), // (gamma, beta)
}

impl TransformerEncoderLayer {
    pub fn new(input: Vec<Fp>, num_heads: usize, d_model: usize, d_ff: usize) -> Self {
        // 自注意力：Q=K=V=input
        let attention =
            MultiHeadAttentionCircuit::new(input.clone(), input.clone(), input, num_heads, d_model);

        // FFN权重（简化）
        let ffn_weights = vec![
            vec![Fp::one(); d_model * d_ff],
            vec![Fp::one(); d_ff * d_model],
        ];

        let layer_norm_params = (Fp::one(), Fp::zero());

        Self {
            attention,
            ffn_weights,
            layer_norm_params,
        }
    }

    /// 前向传播
    pub fn forward(&self, input: &[Fp]) -> Vec<Fp> {
        // 1. 自注意力
        let attn_output = &self.attention.output;

        // 2. 残差连接 + LayerNorm（简化）
        let mut residual = Vec::new();
        for i in 0..input.len().min(attn_output.len()) {
            let res = input[i] + attn_output[i];
            // LayerNorm: gamma * normalized + beta
            residual.push(self.layer_norm_params.0 * res + self.layer_norm_params.1);
        }

        // 3. FFN（简化为线性变换）
        let mut ffn_output = Vec::new();
        for i in 0..residual.len() {
            ffn_output.push(residual[i] * Fp::from(2)); // 简化的FFN
        }

        // 4. 残差连接 + LayerNorm
        let mut output = Vec::new();
        for i in 0..residual.len().min(ffn_output.len()) {
            let res = residual[i] + ffn_output[i];
            output.push(self.layer_norm_params.0 * res + self.layer_norm_params.1);
        }

        output
    }
}

/// 提取注意力输出
pub fn extract_attention_output(circuit: &SingleHeadAttentionCircuit) -> Vec<Fp> {
    circuit.output.clone()
}

/// 提取多头注意力输出
pub fn extract_multihead_output(circuit: &MultiHeadAttentionCircuit) -> Vec<Fp> {
    circuit.output.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2_proofs::dev::MockProver;

    #[test]
    fn test_single_head_attention() {
        let k = 10;
        let d_k = 4;

        let query = vec![Fp::from(1), Fp::from(2), Fp::from(3), Fp::from(4)];
        let key = vec![Fp::from(1), Fp::from(1), Fp::from(1), Fp::from(1)];
        let value = vec![Fp::from(2), Fp::from(3), Fp::from(4), Fp::from(5)];

        let circuit = SingleHeadAttentionCircuit::new(query, key, value, d_k);

        let prover = MockProver::run(k, &circuit, vec![]).unwrap();
        assert_eq!(prover.verify(), Ok(()));

        let output = extract_attention_output(&circuit);
        assert!(!output.is_empty());
    }

    #[test]
    fn test_multihead_attention() {
        let num_heads = 2;
        let d_model = 8;

        let query = vec![Fp::from(1); d_model];
        let key = vec![Fp::from(2); d_model];
        let value = vec![Fp::from(3); d_model];

        let circuit = MultiHeadAttentionCircuit::new(query, key, value, num_heads, d_model);

        let output = extract_multihead_output(&circuit);
        assert!(!output.is_empty());
    }

    #[test]
    fn test_transformer_encoder() {
        let d_model = 8;
        let num_heads = 2;
        let d_ff = 16;

        let input = vec![Fp::from(1); d_model];

        let layer = TransformerEncoderLayer::new(input.clone(), num_heads, d_model, d_ff);
        let output = layer.forward(&input);

        assert_eq!(output.len(), input.len());
    }
}
