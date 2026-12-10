#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
use base64::Engine as _;
use sha2::Digest;

use serde::Deserialize;
use serde_json::Value as JsonValue;

use halo2_proofs::{
    circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value as HaloValue},
    plonk::{
        keygen_vk, verify_proof_multi, vk_read, Advice, Circuit, Column, ConstraintSystem,
        ErrorFront, Expression, Fixed, Instance, Selector, VerifyingKey,
    },
    poly::{
        commitment::Params,
        kzg::{
            commitment::{KZGCommitmentScheme, ParamsKZG},
            multiopen::VerifierSHPLONK,
            strategy::SingleStrategy,
        },
        Rotation,
    },
    transcript::{Blake2bRead, Challenge255, TranscriptReadBuffer},
    SerdeFormat,
};
use halo2curves::bn256::{Bn256, Fr as Fp, G1Affine};
use halo2curves::ff::PrimeField;

#[derive(Deserialize)]
struct AggregationRootProofArtifact {
    #[serde(default)]
    params_k: u32,
    leaves: usize,
    root_hex: String,
    proof_hex: String,
    #[serde(default)]
    public_inputs_hex: Vec<String>,
    #[serde(default)]
    aggregate_artifact_json: Option<String>,
    #[serde(default)]
    aggregate_artifact_b64: Option<String>,
    #[serde(default)]
    aggregate_artifact_sha256_hex: Option<String>,
}

#[derive(Deserialize)]
struct ProofVkBundleV1 {
    #[serde(default)]
    version: u32,
    proof_type: String,
    vk_format: String,
    vk_bytes_b64: String,
    #[serde(default)]
    compress_selectors: bool,
    proof: JsonValue,
}

fn serde_format_from_str(raw: &str) -> Result<SerdeFormat, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "processed" | "compress" | "compressed" | "" => Ok(SerdeFormat::Processed),
        "raw" | "rawbytes" => Ok(SerdeFormat::RawBytes),
        "unchecked" | "rawbytesunchecked" => Ok(SerdeFormat::RawBytesUnchecked),
        other => Err(format!("unsupported vk_format: {other}")),
    }
}

fn read_vk_from_bundle<C: Circuit<Fp>>(
    params_k: u32,
    circuit: &C,
    vk_bytes: &[u8],
    format: SerdeFormat,
    compress_selectors: bool,
) -> Result<VerifyingKey<G1Affine>, String> {
    let mut cursor = std::io::Cursor::new(vk_bytes);
    vk_read::<G1Affine, _, C>(&mut cursor, format, params_k, circuit, compress_selectors)
        .map_err(|e| format!("vk_read failed: {e}"))
}

#[derive(serde::Deserialize)]
struct DPProofArtifact {
    #[serde(default)]
    params_k: u32,
    #[serde(default)]
    sample_len: usize,
    proof_hex: String,
    public_inputs_hex: Vec<String>,
}

#[derive(serde::Deserialize)]
struct SimpleProofArtifactLite {
    #[serde(default)]
    params_k: u32,
    #[serde(default)]
    sample_len: usize,
    #[serde(default)]
    circuit_variant: String,
    proof_hex: String,
    #[serde(default)]
    public_inputs_hex: Vec<String>,
}

#[derive(Deserialize)]
struct AggregatedProofArtifact {
    #[serde(default)]
    k: u32,
    leaves: Vec<AggregatedLeafRecord>,
    layers: Vec<AggregationLayerRecord>,
    root_hex: String,
}

#[derive(Deserialize)]
struct AggregatedLeafRecord {
    #[serde(rename = "leaf_commitment_hex", alias = "value_hex", default)]
    leaf_commitment_hex: String,
}

#[derive(Deserialize)]
struct AggregationLayerRecord {
    left_index: usize,
    right_index: usize,
    aggregated_hex: String,
    #[serde(default)]
    node_type: String,
}

// --- DP leaf verification (copied/simplified from model/src/circuits/proofs/dp.rs) ---

const DP_PRF_MODULUS: i64 = 7;
const DP_PRF_ALPHA: i64 = 3;
const DP_PRF_BETA: i64 = 1;
const DP_PRF_SHIFT: i64 = 3;

#[derive(Clone, Debug)]
struct DPConfig {
    original: Column<Advice>,
    noise: Column<Advice>,
    noisy: Column<Advice>,
    selector: Selector,
    noise_bound_selector: Selector,
    noise_bound: Column<Fixed>,
    noise_slack: Column<Advice>,
    epsilon_selector: Selector,
    epsilon_accum: Column<Advice>,
    epsilon_bound: Column<Advice>,
    delta_selector: Selector,
    delta_accum: Column<Advice>,
    delta_bound: Column<Advice>,
    hash_input: Column<Advice>,
    hash_acc: Column<Advice>,
    hash_acc_next: Column<Advice>,
    hash_selector: Selector,
    prf_state: Column<Advice>,
    prf_state_next: Column<Advice>,
    prf_quot: Column<Advice>,
    prf_selector: Selector,
    prf_noise_selector: Selector,
    noise_seed_col: Column<Advice>,
    seed_selector: Selector,
    seed_hash_col: Column<Advice>,
    public_epsilon: Column<Instance>,
    public_delta: Column<Instance>,
    public_noise_hash: Column<Instance>,
    public_seed_hash: Column<Instance>,
}

impl DPConfig {
    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        // Keep the same default as Rust side: UnifiedLayout enabled by default.
        let unified_layout = true;

        let original: Column<Advice>;
        let noise: Column<Advice>;
        let noisy: Column<Advice>;
        let selector = meta.selector();

        let noise_bound_selector = meta.selector();
        let noise_bound = meta.fixed_column();
        let noise_slack: Column<Advice>;

        let epsilon_selector = meta.selector();
        let epsilon_accum: Column<Advice>;
        let epsilon_bound: Column<Advice>;
        let delta_selector = meta.selector();
        let delta_accum: Column<Advice>;
        let delta_bound: Column<Advice>;
        let hash_input: Column<Advice>;
        let hash_acc: Column<Advice>;
        let hash_acc_next: Column<Advice>;
        let hash_selector = meta.selector();
        let prf_state: Column<Advice>;
        let prf_state_next: Column<Advice>;
        let prf_quot: Column<Advice>;
        let prf_selector = meta.selector();
        let prf_noise_selector = meta.selector();
        let noise_seed_col: Column<Advice>;
        let seed_selector = meta.selector();
        let seed_hash_col: Column<Advice>;
        let public_epsilon = meta.instance_column();
        let public_delta = meta.instance_column();
        let public_noise_hash = meta.instance_column();
        let public_seed_hash = meta.instance_column();

        if unified_layout {
            let u0 = meta.advice_column();
            let u1 = meta.advice_column();
            let u2 = meta.advice_column();
            let u3 = meta.advice_column();
            let u4 = meta.advice_column();
            let u5 = meta.advice_column();
            let u6 = meta.advice_column();
            let _u7 = meta.advice_column();

            original = u0;
            noise = u1;
            noisy = u2;
            noise_slack = u3;

            prf_state = u4;
            prf_state_next = u5;
            prf_quot = u6;

            noise_seed_col = u0;
            seed_hash_col = u1;
            epsilon_accum = u0;
            epsilon_bound = u1;
            delta_accum = u0;
            delta_bound = u1;
            hash_input = u0;
            hash_acc = u1;
            hash_acc_next = u2;
        } else {
            original = meta.advice_column();
            noise = meta.advice_column();
            noisy = meta.advice_column();
            noise_slack = meta.advice_column();
            epsilon_accum = meta.advice_column();
            epsilon_bound = meta.advice_column();
            delta_accum = meta.advice_column();
            delta_bound = meta.advice_column();
            hash_input = meta.advice_column();
            hash_acc = meta.advice_column();
            hash_acc_next = meta.advice_column();
            prf_state = meta.advice_column();
            prf_state_next = meta.advice_column();
            prf_quot = meta.advice_column();
            noise_seed_col = meta.advice_column();
            seed_hash_col = meta.advice_column();
        }

        for col in [
            original,
            noise,
            noisy,
            noise_slack,
            epsilon_accum,
            epsilon_bound,
            delta_accum,
            delta_bound,
            hash_input,
            hash_acc,
            hash_acc_next,
            prf_state,
            prf_state_next,
            prf_quot,
            noise_seed_col,
            seed_hash_col,
        ] {
            meta.enable_equality(col);
        }
        meta.enable_equality(public_epsilon);
        meta.enable_equality(public_delta);
        meta.enable_equality(public_noise_hash);
        meta.enable_equality(public_seed_hash);

        meta.create_gate("noisy_equals_original_plus_noise", |meta| {
            let s = meta.query_selector(selector);
            let orig = meta.query_advice(original, Rotation::cur());
            let n = meta.query_advice(noise, Rotation::cur());
            let noisy_val = meta.query_advice(noisy, Rotation::cur());
            vec![s * (noisy_val - (orig + n))]
        });

        meta.create_gate("noise_within_bound", |meta| {
            let s = meta.query_selector(noise_bound_selector);
            let n = meta.query_advice(noise, Rotation::cur());
            let bound = meta.query_fixed(noise_bound, Rotation::cur());
            let slack = meta.query_advice(noise_slack, Rotation::cur());
            let bound_sq = bound.clone() * bound;
            let noise_sq = n.clone() * n;
            vec![s * (bound_sq - noise_sq - slack)]
        });

        meta.create_gate("epsilon_leq_bound", |meta| {
            let s = meta.query_selector(epsilon_selector);
            let accum = meta.query_advice(epsilon_accum, Rotation::cur());
            let bound = meta.query_advice(epsilon_bound, Rotation::cur());
            vec![s * (bound - accum)]
        });

        meta.create_gate("delta_leq_bound", |meta| {
            let s = meta.query_selector(delta_selector);
            let accum = meta.query_advice(delta_accum, Rotation::cur());
            let bound = meta.query_advice(delta_bound, Rotation::cur());
            vec![s * (bound - accum)]
        });

        meta.create_gate("noise_poseidon_hash", |meta| {
            let s = meta.query_selector(hash_selector);
            let acc = meta.query_advice(hash_acc, Rotation::cur());
            let next = meta.query_advice(hash_acc_next, Rotation::cur());
            let input = meta.query_advice(hash_input, Rotation::cur());
            let input2 = input.clone() * input.clone();
            let input4 = input2.clone() * input2;
            let input5 = input4 * input;
            vec![s * (next - (acc + input5))]
        });

        meta.create_gate("prf_transition", |meta| {
            let s = meta.query_selector(prf_selector);
            let state = meta.query_advice(prf_state, Rotation::cur());
            let next = meta.query_advice(prf_state_next, Rotation::cur());
            let quot = meta.query_advice(prf_quot, Rotation::cur());
            let alpha = Expression::Constant(Fp::from(DP_PRF_ALPHA as u64));
            let beta = Expression::Constant(dp_int_to_fp(DP_PRF_BETA));
            let modulus = Expression::Constant(Fp::from(DP_PRF_MODULUS as u64));
            vec![s * (next + quot * modulus - (state * alpha + beta))]
        });

        meta.create_gate("prf_noise_link", |meta| {
            let s = meta.query_selector(prf_noise_selector);
            let state = meta.query_advice(prf_state, Rotation::cur());
            let noise_val = meta.query_advice(noise, Rotation::cur());
            let shift = Expression::Constant(dp_int_to_fp(DP_PRF_SHIFT));
            vec![s * (noise_val - (state - shift))]
        });

        meta.create_gate("seed_hash_gate", |meta| {
            let s = meta.query_selector(seed_selector);
            let seed = meta.query_advice(noise_seed_col, Rotation::cur());
            let hash_cell = meta.query_advice(seed_hash_col, Rotation::cur());
            let seed_sq = seed.clone() * seed.clone();
            let seed_pow4 = seed_sq.clone() * seed_sq;
            let seed_pow5 = seed_pow4 * seed.clone();
            vec![
                s.clone() * (hash_cell - seed_pow5),
                s * (seed - meta.query_advice(prf_state, Rotation::cur())),
            ]
        });

        Self {
            original,
            noise,
            noisy,
            selector,
            noise_bound_selector,
            noise_bound,
            noise_slack,
            epsilon_selector,
            epsilon_accum,
            epsilon_bound,
            delta_selector,
            delta_accum,
            delta_bound,
            hash_input,
            hash_acc,
            hash_acc_next,
            hash_selector,
            prf_state,
            prf_state_next,
            prf_quot,
            prf_selector,
            prf_noise_selector,
            noise_seed_col,
            seed_selector,
            seed_hash_col,
            public_epsilon,
            public_delta,
            public_noise_hash,
            public_seed_hash,
        }
    }
}

#[derive(Clone, Debug)]
struct DPCircuit {
    original_len: usize,
    noise_seed_raw: i64,
}

impl DPCircuit {
    fn empty(len: usize) -> Self {
        Self {
            original_len: len,
            noise_seed_raw: 0,
        }
    }

    fn prf_next_value(&self, state: i64) -> Fp {
        dp_int_to_fp(self.next_state_int(state))
    }

    fn prf_quot_value(&self, state: i64) -> Fp {
        let raw_next = state * DP_PRF_ALPHA + DP_PRF_BETA;
        let q = raw_next.div_euclid(DP_PRF_MODULUS);
        dp_int_to_fp(q)
    }

    fn next_state_int(&self, state: i64) -> i64 {
        let raw_next = state * DP_PRF_ALPHA + DP_PRF_BETA;
        raw_next.rem_euclid(DP_PRF_MODULUS)
    }

    fn assign_noise_hash(
        &self,
        config: &DPConfig,
        layouter: &mut impl Layouter<Fp>,
        noise_cells: &[AssignedCell<Fp, Fp>],
    ) -> Result<AssignedCell<Fp, Fp>, ErrorFront> {
        let mut final_cell: Option<AssignedCell<Fp, Fp>> = None;
        layouter.assign_region(
            || "dp_noise_hash_region",
            |mut region| {
                let mut acc = Fp::zero();
                for (idx, cell) in noise_cells.iter().enumerate() {
                    config.hash_selector.enable(&mut region, idx)?;
                    // Match Rust circuit: copy the original noise cell into this region.
                    cell.copy_advice(|| "noise_hash_input", &mut region, config.hash_input, idx)?;
                    region.assign_advice(|| "noise_hash_acc", config.hash_acc, idx, || {
                        HaloValue::known(acc)
                    })?;
                    // Values are irrelevant for keygen; keep deterministic.
                    let next = acc;
                    let next_cell = region.assign_advice(
                        || "noise_hash_acc_next",
                        config.hash_acc_next,
                        idx,
                        || HaloValue::known(next),
                    )?;
                    acc = next;
                    final_cell = Some(next_cell);
                }
                Ok(())
            },
        )?;
        final_cell.ok_or(ErrorFront::Synthesis)
    }
}

impl Circuit<Fp> for DPCircuit {
    type Config = DPConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        self.clone()
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        DPConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), ErrorFront> {
        let len = self.original_len;
        let original = vec![Fp::zero(); len];
        let noise = vec![Fp::zero(); len];
        let noise_slack = vec![Fp::zero(); len];
        let noise_bound = Fp::zero();
        let epsilon = Fp::zero();
        let epsilon_bound = Fp::zero();
        let delta = Fp::zero();
        let delta_bound = Fp::zero();

        let mut noise_cells: Vec<AssignedCell<Fp, Fp>> = Vec::with_capacity(len);
        let mut prev_next_state: Option<AssignedCell<Fp, Fp>> = None;
        let mut first_state_cell: Option<AssignedCell<Fp, Fp>> = None;

        layouter.assign_region(
            || "dp_noise_region",
            |mut region| {
                noise_cells.clear();
                prev_next_state = None;
                first_state_cell = None;
                let mut state_int =
                    ((self.noise_seed_raw % DP_PRF_MODULUS) + DP_PRF_MODULUS) % DP_PRF_MODULUS;
                for (i, (orig, n)) in original.iter().zip(&noise).enumerate() {
                    config.selector.enable(&mut region, i)?;
                    region.assign_advice(|| "original", config.original, i, || HaloValue::known(*orig))?;
                    let noise_cell =
                        region.assign_advice(|| "noise", config.noise, i, || HaloValue::known(*n))?;
                    noise_cells.push(noise_cell);
                    region.assign_advice(|| "noisy", config.noisy, i, || HaloValue::known(*orig + *n))?;

                    config.noise_bound_selector.enable(&mut region, i)?;
                    region.assign_fixed(|| "noise_bound", config.noise_bound, i, || HaloValue::known(noise_bound))?;
                    region.assign_advice(|| "noise_slack", config.noise_slack, i, || HaloValue::known(noise_slack[i]))?;

                    let state_val = dp_int_to_fp(state_int);
                    let state_cell = region.assign_advice(
                        || "prf_state",
                        config.prf_state,
                        i,
                        || HaloValue::known(state_val),
                    )?;
                    if i == 0 {
                        first_state_cell = Some(state_cell.clone());
                    }
                    let next_state_val = self.prf_next_value(state_int);
                    let next_cell = region.assign_advice(
                        || "prf_state_next",
                        config.prf_state_next,
                        i,
                        || HaloValue::known(next_state_val),
                    )?;
                    region.assign_advice(
                        || "prf_quot",
                        config.prf_quot,
                        i,
                        || HaloValue::known(self.prf_quot_value(state_int)),
                    )?;
                    if let Some(prev) = prev_next_state.take() {
                        region.constrain_equal(prev.cell(), state_cell.cell())?;
                    }
                    prev_next_state = Some(next_cell.clone());
                    config.prf_noise_selector.enable(&mut region, i)?;
                    if i < len.saturating_sub(1) {
                        config.prf_selector.enable(&mut region, i)?;
                    }
                    state_int = self.next_state_int(state_int);
                }
                Ok(())
            },
        )?;

        let noise_hash_cell = self.assign_noise_hash(&config, &mut layouter, &noise_cells)?;
        layouter.constrain_instance(noise_hash_cell.cell(), config.public_noise_hash, 0)?;

        let first_state_cell = first_state_cell.ok_or(ErrorFront::Synthesis)?;
        let noise_seed = dp_int_to_fp(0);
        let noise_seed_hash = poseidon_hash(noise_seed);
        let mut seed_hash_public_cell: Option<AssignedCell<Fp, Fp>> = None;
        let first_state_clone = first_state_cell.clone();
        layouter.assign_region(
            || "dp_seed_region",
            |mut region| {
                config.seed_selector.enable(&mut region, 0)?;
                let seed_cell = region.assign_advice(
                    || "noise_seed",
                    config.noise_seed_col,
                    0,
                    || HaloValue::known(noise_seed),
                )?;
                let seed_hash_cell = region.assign_advice(
                    || "seed_hash",
                    config.seed_hash_col,
                    0,
                    || HaloValue::known(noise_seed_hash),
                )?;
                seed_hash_public_cell = Some(seed_hash_cell.clone());
                let state_cell = region.assign_advice(
                    || "seed_prf_state",
                    config.prf_state,
                    0,
                    || HaloValue::known(noise_seed),
                )?;
                region.constrain_equal(state_cell.cell(), first_state_clone.cell())?;
                region.constrain_equal(seed_cell.cell(), state_cell.cell())?;
                Ok(())
            },
        )?;
        let seed_hash_cell = seed_hash_public_cell.ok_or(ErrorFront::Synthesis)?;
        layouter.constrain_instance(seed_hash_cell.cell(), config.public_seed_hash, 0)?;

        let mut epsilon_cell: Option<AssignedCell<Fp, Fp>> = None;
        layouter.assign_region(
            || "epsilon_region",
            |mut region| {
                config.epsilon_selector.enable(&mut region, 0)?;
                let cell = region.assign_advice(
                    || "epsilon_accum",
                    config.epsilon_accum,
                    0,
                    || HaloValue::known(epsilon),
                )?;
                epsilon_cell = Some(cell);
                region.assign_advice(
                    || "epsilon_bound",
                    config.epsilon_bound,
                    0,
                    || HaloValue::known(epsilon_bound),
                )?;
                Ok(())
            },
        )?;
        let epsilon_cell = epsilon_cell.ok_or(ErrorFront::Synthesis)?;
        layouter.constrain_instance(epsilon_cell.cell(), config.public_epsilon, 0)?;

        let mut delta_cell: Option<AssignedCell<Fp, Fp>> = None;
        layouter.assign_region(
            || "delta_region",
            |mut region| {
                config.delta_selector.enable(&mut region, 0)?;
                let cell = region.assign_advice(
                    || "delta_accum",
                    config.delta_accum,
                    0,
                    || HaloValue::known(delta),
                )?;
                delta_cell = Some(cell);
                region.assign_advice(
                    || "delta_bound",
                    config.delta_bound,
                    0,
                    || HaloValue::known(delta_bound),
                )?;
                Ok(())
            },
        )?;
        let delta_cell = delta_cell.ok_or(ErrorFront::Synthesis)?;
        layouter.constrain_instance(delta_cell.cell(), config.public_delta, 0)?;

        Ok(())
    }
}

fn dp_int_to_fp(value: i64) -> Fp {
    if value >= 0 {
        Fp::from(value as u64)
    } else {
        -Fp::from((-value) as u64)
    }
}

fn fp_from_hex(value: &str) -> Result<Fp, String> {
    let trimmed = value.trim();
    let hex_str = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let bytes = hex::decode(hex_str).map_err(|e| format!("hex decode failed: {e}"))?;
    let mut repr = <Fp as PrimeField>::Repr::default();
    if bytes.len() != repr.as_ref().len() {
        return Err(format!(
            "field hex length mismatch: got={} expected={}",
            bytes.len(),
            repr.as_ref().len()
        ));
    }
    repr.as_mut().copy_from_slice(&bytes);
    Option::<Fp>::from(Fp::from_repr(repr)).ok_or_else(|| "field element invalid".to_string())
}

// Keep consistent with `model/src/circuits/commitment/poseidon.rs` (simplified Poseidon: x^5).
fn poseidon_hash(input: Fp) -> Fp {
    let x2 = input * input;
    let x4 = x2 * x2;
    x4 * input
}

fn parent_beta() -> Fp {
    Fp::from(7u64)
}

fn parent_domain() -> Fp {
    Fp::from(2u64)
}

fn parent_mix(left: Fp, right: Fp) -> Fp {
    left + parent_beta() * right + parent_domain()
}

fn poseidon_parent_value(left: &Fp, right: &Fp) -> Fp {
    poseidon_hash(parent_mix(*left, *right))
}

fn verify_aggregated_artifact_internal(artifact_json: &str) -> Result<Fp, String> {
    let artifact: AggregatedProofArtifact =
        serde_json::from_str(artifact_json).map_err(|e| format!("parse aggregated json failed: {e}"))?;
    if artifact.leaves.len() < 2 {
        return Err("aggregated artifact requires leaves >= 2".to_string());
    }

    let mut nodes: Vec<Fp> = Vec::with_capacity(artifact.leaves.len() + artifact.layers.len());
    for (idx, leaf) in artifact.leaves.iter().enumerate() {
        if leaf.leaf_commitment_hex.trim().is_empty() {
            return Err(format!("leaf[{idx}] missing leaf_commitment_hex"));
        }
        nodes.push(fp_from_hex(&leaf.leaf_commitment_hex)?);
    }

    let mut current_indices: Vec<usize> = (0..nodes.len()).collect();
    let mut next_index = nodes.len();
    let mut layer_pos = 0usize;

    while current_indices.len() > 1 {
        let mut next_level: Vec<usize> = Vec::with_capacity((current_indices.len() + 1) / 2);
        for chunk in current_indices.chunks(2) {
            if chunk.len() == 2 {
                let left_idx = chunk[0];
                let right_idx = chunk[1];
                let layer = artifact
                    .layers
                    .get(layer_pos)
                    .ok_or_else(|| format!("layers truncated at pos={layer_pos}"))?;
                layer_pos += 1;
                if layer.node_type.as_str() != "parent" && !layer.node_type.is_empty() {
                    return Err(format!(
                        "unsupported node_type='{}' (expected 'parent')",
                        layer.node_type
                    ));
                }
                if layer.left_index != left_idx || layer.right_index != right_idx {
                    return Err(format!(
                        "layer index mismatch at pos={}: expected ({},{}), got ({},{})",
                        layer_pos - 1,
                        left_idx,
                        right_idx,
                        layer.left_index,
                        layer.right_index
                    ));
                }

                let left = *nodes.get(left_idx).ok_or_else(|| "left index OOB".to_string())?;
                let right = *nodes.get(right_idx).ok_or_else(|| "right index OOB".to_string())?;
                let aggregated = poseidon_parent_value(&left, &right);
                let expected = fp_from_hex(&layer.aggregated_hex)?;
                if aggregated != expected {
                    return Err(format!("aggregated_hex mismatch at pos={}", layer_pos - 1));
                }

                nodes.push(aggregated);
                next_level.push(next_index);
                next_index += 1;
            } else {
                next_level.push(chunk[0]);
            }
        }
        current_indices = next_level;
    }

    if layer_pos != artifact.layers.len() {
        return Err(format!(
            "unused layer records: used={} total={}",
            layer_pos,
            artifact.layers.len()
        ));
    }

    let root_idx = *current_indices
        .first()
        .ok_or_else(|| "missing root index".to_string())?;
    let root = *nodes.get(root_idx).ok_or_else(|| "root index OOB".to_string())?;
    let expected_root = fp_from_hex(&artifact.root_hex)?;
    if root != expected_root {
        return Err("root_hex mismatch".to_string());
    }
    Ok(root)
}

#[derive(Clone, Debug)]
struct RecursiveAggregationConfig {
    left: Column<Advice>,
    right: Column<Advice>,
    mix: Column<Advice>,
    output: Column<Advice>,
    instance: Column<Instance>,
    selector: Selector,
}

impl RecursiveAggregationConfig {
    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let left = meta.advice_column();
        let right = meta.advice_column();
        let mix = meta.advice_column();
        let output = meta.advice_column();
        let instance = meta.instance_column();
        let selector = meta.selector();

        meta.enable_equality(left);
        meta.enable_equality(right);
        meta.enable_equality(mix);
        meta.enable_equality(output);
        meta.enable_equality(instance);

        let beta_const = parent_beta();
        let domain_const = parent_domain();

        meta.create_gate("poseidon_parent", |meta| {
            let s = meta.query_selector(selector);
            let l = meta.query_advice(left, Rotation::cur());
            let r = meta.query_advice(right, Rotation::cur());
            let mix_val = meta.query_advice(mix, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());

            let beta = Expression::Constant(beta_const);
            let domain = Expression::Constant(domain_const);

            let mix_expected = l + beta * r + domain;
            let mix_sq = mix_val.clone() * mix_val.clone();
            let mix_4 = mix_sq.clone() * mix_sq;
            let mix_5 = mix_4 * mix_val.clone();

            vec![s.clone() * (mix_val - mix_expected), s * (out - mix_5)]
        });

        Self {
            left,
            right,
            mix,
            output,
            instance,
            selector,
        }
    }
}

#[derive(Clone, Debug)]
struct AggregationRootCircuit {
    leaves: Vec<Fp>,
}

impl AggregationRootCircuit {
    fn empty(leaves: usize) -> Self {
        let len = leaves.max(2);
        Self {
            leaves: vec![Fp::zero(); len],
        }
    }
}

impl Circuit<Fp> for AggregationRootCircuit {
    type Config = RecursiveAggregationConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self::empty(self.leaves.len())
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        RecursiveAggregationConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), ErrorFront> {
        let leaves = self.leaves.clone();
        let mut root_cell = None;
        layouter.assign_region(
            || "aggregation_root",
            |mut region| {
                let mut row = 0usize;
                let mut level = leaves.clone();
                while level.len() > 1 {
                    let mut next_level = Vec::new();
                    for chunk in level.chunks(2) {
                        if chunk.len() == 2 {
                            let left_val = chunk[0];
                            let right_val = chunk[1];
                            config.selector.enable(&mut region, row)?;
                            region.assign_advice(
                                || format!("left_{row}"),
                                config.left,
                                row,
                                || HaloValue::known(left_val),
                            )?;
                            region.assign_advice(
                                || format!("right_{row}"),
                                config.right,
                                row,
                                || HaloValue::known(right_val),
                            )?;
                            let mix_val = parent_mix(left_val, right_val);
                            region.assign_advice(
                                || format!("mix_{row}"),
                                config.mix,
                                row,
                                || HaloValue::known(mix_val),
                            )?;
                            let out_val = poseidon_parent_value(&left_val, &right_val);
                            let out_cell = region.assign_advice(
                                || format!("out_{row}"),
                                config.output,
                                row,
                                || HaloValue::known(out_val),
                            )?;
                            root_cell = Some(out_cell.clone());
                            next_level.push(out_val);
                            row += 1;
                        } else {
                            next_level.push(chunk[0]);
                        }
                    }
                    level = next_level;
                }
                Ok(())
            },
        )?;

        let assigned_root = root_cell.ok_or(ErrorFront::Synthesis)?;
        layouter.constrain_instance(assigned_root.cell(), config.instance, 0)?;
        Ok(())
    }
}

fn verify_aggregation_root_internal(proof_json: &str, params_bytes: &[u8]) -> Result<bool, String> {
    let artifact: AggregationRootProofArtifact =
        serde_json::from_str(proof_json).map_err(|e| format!("parse proof json failed: {e}"))?;
    if artifact.leaves < 2 {
        return Err("aggregation root proof requires leaves >= 2".to_string());
    }

    let proof_bytes =
        hex::decode(artifact.proof_hex.trim()).map_err(|e| format!("decode proof_hex failed: {e}"))?;

    let mut cursor = std::io::Cursor::new(params_bytes);
    let params = ParamsKZG::<Bn256>::read(&mut cursor)
        .map_err(|e| format!("read params failed: {e}"))?;
    if artifact.params_k != 0 && params.k() != artifact.params_k {
        return Err(format!(
            "params_k mismatch: proof={} params={}",
            artifact.params_k,
            params.k()
        ));
    }

    let root_fp = if let Some(first) = artifact.public_inputs_hex.first() {
        fp_from_hex(first)?
    } else {
        fp_from_hex(&artifact.root_hex)?
    };
    let instances = vec![vec![vec![root_fp]]];

    let circuit = AggregationRootCircuit::empty(artifact.leaves);
    let vk = keygen_vk(&params, &circuit).map_err(|e| format!("keygen_vk failed: {e:?}"))?;

    let verifier_params = params.verifier_params();
    let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof_bytes[..]);
    let ok = verify_proof_multi::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<Bn256>,
        _,
        _,
        SingleStrategy<Bn256>,
    >(&verifier_params, &vk, &instances, &mut transcript);
    Ok(ok)
}

fn verify_dp_proof_internal(proof_json: &str, params_bytes: &[u8]) -> Result<bool, String> {
    let artifact: DPProofArtifact =
        serde_json::from_str(proof_json).map_err(|e| format!("parse dp proof json failed: {e}"))?;
    if artifact.sample_len == 0 {
        return Err("dp proof missing sample_len".to_string());
    }
    if artifact.public_inputs_hex.len() != 4 {
        return Err(format!(
            "dp public_inputs_hex length mismatch: expected=4 got={}",
            artifact.public_inputs_hex.len()
        ));
    }

    let proof_bytes =
        hex::decode(artifact.proof_hex.trim()).map_err(|e| format!("decode proof_hex failed: {e}"))?;

    let mut cursor = std::io::Cursor::new(params_bytes);
    let params = ParamsKZG::<Bn256>::read(&mut cursor)
        .map_err(|e| format!("read params failed: {e}"))?;
    if artifact.params_k != 0 && params.k() != artifact.params_k {
        return Err(format!(
            "params_k mismatch: proof={} params={}",
            artifact.params_k,
            params.k()
        ));
    }

    let epsilon = fp_from_hex(&artifact.public_inputs_hex[0])?;
    let delta = fp_from_hex(&artifact.public_inputs_hex[1])?;
    let noise_hash = fp_from_hex(&artifact.public_inputs_hex[2])?;
    let seed_hash = fp_from_hex(&artifact.public_inputs_hex[3])?;
    let instances = vec![vec![vec![epsilon], vec![delta], vec![noise_hash], vec![seed_hash]]];

    let circuit = DPCircuit::empty(artifact.sample_len);
    let vk = keygen_vk(&params, &circuit).map_err(|e| format!("keygen_vk failed: {e:?}"))?;
    let verifier_params = params.verifier_params();
    let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof_bytes[..]);
    let ok = verify_proof_multi::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<Bn256>,
        _,
        _,
        SingleStrategy<Bn256>,
    >(&verifier_params, &vk, &instances, &mut transcript);
    Ok(ok)
}

// --- inference_basic leaf verifier ---

#[derive(Clone, Debug)]
struct InferenceConfig {
    input: Column<Advice>,
    output: Column<Advice>,
    selector: Selector,
}

impl InferenceConfig {
    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let input = meta.advice_column();
        let output = meta.advice_column();
        let selector = meta.selector();
        meta.enable_equality(input);
        meta.enable_equality(output);
        meta.create_gate("inference", |meta| {
            let s = meta.query_selector(selector);
            let inp = meta.query_advice(input, Rotation::cur());
            let out = meta.query_advice(output, Rotation::cur());
            vec![s * (out - inp)]
        });
        Self {
            input,
            output,
            selector,
        }
    }
}

#[derive(Clone, Debug)]
struct InferenceCircuit {
    inputs: Vec<Fp>,
    outputs: Vec<Fp>,
}

impl InferenceCircuit {
    fn empty(len: usize) -> Self {
        let inputs = vec![Fp::zero(); len];
        Self {
            outputs: inputs.clone(),
            inputs,
        }
    }
}

impl Circuit<Fp> for InferenceCircuit {
    type Config = InferenceConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self::empty(self.inputs.len())
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        InferenceConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), ErrorFront> {
        layouter.assign_region(
            || "inference",
            |mut region| {
                for (i, (inp, out)) in self.inputs.iter().zip(&self.outputs).enumerate() {
                    config.selector.enable(&mut region, i)?;
                    region.assign_advice(
                        || "input",
                        config.input,
                        i,
                        || HaloValue::known(*inp),
                    )?;
                    region.assign_advice(
                        || "output",
                        config.output,
                        i,
                        || HaloValue::known(*out),
                    )?;
                }
                Ok(())
            },
        )
    }
}

fn verify_inference_basic_proof_internal(proof_json: &str, params_bytes: &[u8]) -> Result<bool, String> {
    let artifact: SimpleProofArtifactLite = serde_json::from_str(proof_json)
        .map_err(|e| format!("parse proof json failed: {e}"))?;
    if artifact.circuit_variant != "inference_basic" {
        return Err("not an inference_basic proof".to_string());
    }

    let proof_bytes =
        hex::decode(artifact.proof_hex.trim()).map_err(|e| format!("decode proof_hex failed: {e}"))?;
    let mut cursor = std::io::Cursor::new(params_bytes);
    let params = ParamsKZG::<Bn256>::read(&mut cursor)
        .map_err(|e| format!("read params failed: {e}"))?;
    if artifact.params_k != 0 && params.k() != artifact.params_k {
        return Err(format!(
            "params_k mismatch: proof={} params={}",
            artifact.params_k,
            params.k()
        ));
    }
    if artifact.sample_len == 0 {
        return Err("inference_basic missing sample_len".to_string());
    }

    // inference_basic has no public instance columns.
    if !artifact.public_inputs_hex.is_empty() {
        return Err("inference_basic expects empty public_inputs_hex".to_string());
    }
    let instances: Vec<Vec<Vec<Fp>>> = vec![vec![]];

    let circuit = InferenceCircuit::empty(artifact.sample_len);
    let vk = keygen_vk(&params, &circuit).map_err(|e| format!("keygen_vk failed: {e:?}"))?;
    let verifier_params = params.verifier_params();
    let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof_bytes[..]);
    let ok = verify_proof_multi::<
        KZGCommitmentScheme<Bn256>,
        VerifierSHPLONK<Bn256>,
        _,
        _,
        SingleStrategy<Bn256>,
    >(&verifier_params, &vk, &instances, &mut transcript);
    Ok(ok)
}

fn verify_proof_bundle_internal(bundle_json: &str, params_bytes: &[u8]) -> Result<bool, String> {
    let bundle: ProofVkBundleV1 =
        serde_json::from_str(bundle_json).map_err(|e| format!("parse bundle json failed: {e}"))?;
    if bundle.version != 0 && bundle.version != 1 {
        return Err(format!("unsupported bundle version: {}", bundle.version));
    }

    let vk_bytes = base64::engine::general_purpose::STANDARD
        .decode(bundle.vk_bytes_b64.trim())
        .map_err(|e| format!("decode vk_bytes_b64 failed: {e}"))?;
    let vk_format = serde_format_from_str(&bundle.vk_format)?;

    let mut cursor = std::io::Cursor::new(params_bytes);
    let params = ParamsKZG::<Bn256>::read(&mut cursor).map_err(|e| format!("read params failed: {e}"))?;

    match bundle.proof_type.trim().to_ascii_lowercase().as_str() {
        "aggregation_root" | "aggregation-root" | "aggregate_root" | "aggregate-root" => {
            let artifact: AggregationRootProofArtifact = serde_json::from_value(bundle.proof)
                .map_err(|e| format!("parse aggregation_root proof failed: {e}"))?;
            if artifact.leaves < 2 {
                return Err("aggregation root proof requires leaves >= 2".to_string());
            }
            if artifact.params_k != 0 && params.k() != artifact.params_k {
                return Err(format!(
                    "params_k mismatch: proof={} params={}",
                    artifact.params_k,
                    params.k()
                ));
            }
            let root_fp = if let Some(first) = artifact.public_inputs_hex.first() {
                fp_from_hex(first)?
            } else {
                fp_from_hex(&artifact.root_hex)?
            };
            let instances = vec![vec![vec![root_fp]]];
            let circuit = AggregationRootCircuit::empty(artifact.leaves);
            let vk = read_vk_from_bundle(params.k(), &circuit, &vk_bytes, vk_format, bundle.compress_selectors)?;
            let verifier_params = params.verifier_params();
            let proof_bytes = hex::decode(artifact.proof_hex.trim())
                .map_err(|e| format!("decode proof_hex failed: {e}"))?;
            let mut transcript =
                Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof_bytes[..]);
            Ok(verify_proof_multi::<
                KZGCommitmentScheme<Bn256>,
                VerifierSHPLONK<Bn256>,
                _,
                _,
                SingleStrategy<Bn256>,
            >(&verifier_params, &vk, &instances, &mut transcript))
        }
        "dp" => {
            let artifact: DPProofArtifact = serde_json::from_value(bundle.proof)
                .map_err(|e| format!("parse dp proof failed: {e}"))?;
            if artifact.sample_len == 0 {
                return Err("dp proof missing sample_len".to_string());
            }
            if artifact.params_k != 0 && params.k() != artifact.params_k {
                return Err(format!(
                    "params_k mismatch: proof={} params={}",
                    artifact.params_k,
                    params.k()
                ));
            }
            if artifact.public_inputs_hex.len() != 4 {
                return Err(format!(
                    "dp public_inputs_hex length mismatch: expected=4 got={}",
                    artifact.public_inputs_hex.len()
                ));
            }
            let public_inputs: Vec<Fp> = artifact
                .public_inputs_hex
                .iter()
                .map(|v| fp_from_hex(v))
                .collect::<Result<Vec<_>, _>>()?;
            let instances = vec![vec![public_inputs]];
            let circuit = DPCircuit::empty(artifact.sample_len);
            let vk = read_vk_from_bundle(params.k(), &circuit, &vk_bytes, vk_format, bundle.compress_selectors)?;
            let verifier_params = params.verifier_params();
            let proof_bytes = hex::decode(artifact.proof_hex.trim())
                .map_err(|e| format!("decode proof_hex failed: {e}"))?;
            let mut transcript =
                Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof_bytes[..]);
            Ok(verify_proof_multi::<
                KZGCommitmentScheme<Bn256>,
                VerifierSHPLONK<Bn256>,
                _,
                _,
                SingleStrategy<Bn256>,
            >(&verifier_params, &vk, &instances, &mut transcript))
        }
        "inference_basic" | "inference-basic" => {
            let artifact: SimpleProofArtifactLite = serde_json::from_value(bundle.proof)
                .map_err(|e| format!("parse inference_basic proof failed: {e}"))?;
            if artifact.circuit_variant != "inference_basic" {
                return Err("not an inference_basic proof".to_string());
            }
            if artifact.sample_len == 0 {
                return Err("inference_basic missing sample_len".to_string());
            }
            if artifact.params_k != 0 && params.k() != artifact.params_k {
                return Err(format!(
                    "params_k mismatch: proof={} params={}",
                    artifact.params_k,
                    params.k()
                ));
            }
            if !artifact.public_inputs_hex.is_empty() {
                return Err("inference_basic expects empty public_inputs_hex".to_string());
            }
            let instances: Vec<Vec<Vec<Fp>>> = vec![vec![]];
            let circuit = InferenceCircuit::empty(artifact.sample_len);
            let vk = read_vk_from_bundle(params.k(), &circuit, &vk_bytes, vk_format, bundle.compress_selectors)?;
            let verifier_params = params.verifier_params();
            let proof_bytes = hex::decode(artifact.proof_hex.trim())
                .map_err(|e| format!("decode proof_hex failed: {e}"))?;
            let mut transcript =
                Blake2bRead::<_, G1Affine, Challenge255<G1Affine>>::init(&proof_bytes[..]);
            Ok(verify_proof_multi::<
                KZGCommitmentScheme<Bn256>,
                VerifierSHPLONK<Bn256>,
                _,
                _,
                SingleStrategy<Bn256>,
            >(&verifier_params, &vk, &instances, &mut transcript))
        }
        other => Err(format!("unsupported proof_type in bundle: {other}")),
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn version() -> String {
    format!("proxyzk_wasm_verifier/{}", env!("CARGO_PKG_VERSION"))
}

/// Verify a proof bundle JSON that includes serialized VK bytes.
///
/// Supported `proof_type` in bundle:
/// - `aggregation_root`
/// - `dp`
/// - `inference_basic`
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_proof_bundle_json_bytes(bundle_json: &str, params_bytes: &[u8]) -> Result<bool, JsValue> {
    verify_proof_bundle_internal(bundle_json, params_bytes).map_err(|e| JsValue::from_str(&e))
}

fn try_verify_embedded_aggregate(artifact: &AggregationRootProofArtifact) -> Result<Option<Fp>, String> {
    let raw = if let Some(text) = artifact.aggregate_artifact_json.as_deref() {
        Some(text.as_bytes().to_vec())
    } else if let Some(b64) = artifact.aggregate_artifact_b64.as_deref() {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|e| format!("decode aggregate_artifact_b64 failed: {e}"))?;
        Some(bytes)
    } else {
        None
    };
    let Some(raw) = raw else {
        return Ok(None);
    };

    if let Some(expected_hex) = artifact.aggregate_artifact_sha256_hex.as_deref() {
        let mut hasher = sha2::Sha256::new();
        hasher.update(&raw);
        let actual = format!("0x{}", hex::encode(hasher.finalize()));
        let expected = expected_hex.trim().to_ascii_lowercase();
        if !expected.is_empty() && expected != actual {
            return Err("aggregate_artifact_sha256_hex mismatch".to_string());
        }
    }

    let json = String::from_utf8(raw).map_err(|_| "aggregate artifact is not utf8 json".to_string())?;
    let root = verify_aggregated_artifact_internal(&json)?;
    Ok(Some(root))
}

/// Verify an `*.aggregate.json` (the non-Halo2 aggregation artifact).
///
/// This checks leaf commitments + layer transitions and returns `true` on success.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_aggregated_proof_artifact_json(aggregate_json: &str) -> Result<bool, JsValue> {
    verify_aggregated_artifact_internal(aggregate_json)
        .map(|_| true)
        .map_err(|e| JsValue::from_str(&e))
}

/// Verify `*.aggregate.json` + `*.root.proof.json` together.
///
/// This checks:
/// - aggregate artifact consistency + derived root
/// - root proof's public input matches aggregate root
/// - Halo2 root proof verifies under provided `params_bytes`
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_aggregation_bundle_json_bytes(
    aggregate_json: &str,
    root_proof_json: &str,
    params_bytes: &[u8],
) -> Result<bool, JsValue> {
    let root = verify_aggregated_artifact_internal(aggregate_json)
        .map_err(|e| JsValue::from_str(&e))?;
    let artifact: AggregationRootProofArtifact = serde_json::from_str(root_proof_json)
        .map_err(|e| JsValue::from_str(&format!("parse root proof json failed: {e}")))?;
    let root_fp = if let Some(first) = artifact.public_inputs_hex.first() {
        fp_from_hex(first).map_err(|e| JsValue::from_str(&e))?
    } else {
        fp_from_hex(&artifact.root_hex).map_err(|e| JsValue::from_str(&e))?
    };
    if root_fp != root {
        return Err(JsValue::from_str("bundle root mismatch"));
    }
    verify_aggregation_root_internal(root_proof_json, params_bytes)
        .map_err(|e| JsValue::from_str(&e))
}

/// Verify a `*.root.proof.json` that *embeds* the corresponding `*.aggregate.json`.
///
/// This is the preferred "single file" verification mode for browsers.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_aggregation_root_proof_embedded_json_bytes(
    root_proof_json: &str,
    params_bytes: &[u8],
) -> Result<bool, JsValue> {
    let artifact: AggregationRootProofArtifact = serde_json::from_str(root_proof_json)
        .map_err(|e| JsValue::from_str(&format!("parse root proof json failed: {e}")))?;
    let Some(embedded_root) = try_verify_embedded_aggregate(&artifact)
        .map_err(|e| JsValue::from_str(&e))? else {
        return Err(JsValue::from_str("missing embedded aggregate_artifact_json/b64"));
    };
    let root_fp = if let Some(first) = artifact.public_inputs_hex.first() {
        fp_from_hex(first).map_err(|e| JsValue::from_str(&e))?
    } else {
        fp_from_hex(&artifact.root_hex).map_err(|e| JsValue::from_str(&e))?
    };
    if embedded_root != root_fp {
        return Err(JsValue::from_str("embedded aggregate root mismatch"));
    }
    verify_aggregation_root_internal(root_proof_json, params_bytes)
        .map_err(|e| JsValue::from_str(&e))
}

/// Verify an `*.root.proof.json` generated by `proxyzk aggregate --prove`.
///
/// `params_bytes` should be the raw bytes of `params/trusted_setup.bin` loaded by the host (JS).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_aggregation_root_proof_json_bytes(
    proof_json: &str,
    params_bytes: &[u8],
) -> Result<bool, JsValue> {
    verify_aggregation_root_internal(proof_json, params_bytes)
        .map_err(|e| JsValue::from_str(&e))
}

/// Same as `verify_aggregation_root_proof_json_bytes`, but accepts Base64-encoded params.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_aggregation_root_proof_json_b64(
    proof_json: &str,
    params_b64: &str,
) -> Result<bool, JsValue> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(params_b64.trim())
        .map_err(|e| JsValue::from_str(&format!("decode params_b64 failed: {e}")))?;
    verify_aggregation_root_internal(proof_json, &bytes).map_err(|e| JsValue::from_str(&e))
}

/// Verify a `dp` leaf proof JSON (generated by `proxyzk dp`).
///
/// `params_bytes` should be the raw bytes of `params/trusted_setup.bin`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_dp_proof_json_bytes(proof_json: &str, params_bytes: &[u8]) -> Result<bool, JsValue> {
    verify_dp_proof_internal(proof_json, params_bytes).map_err(|e| JsValue::from_str(&e))
}

/// Verify an `inference_basic` leaf proof JSON (generated by `proxyzk inference --basic`).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn verify_inference_basic_proof_json_bytes(
    proof_json: &str,
    params_bytes: &[u8],
) -> Result<bool, JsValue> {
    verify_inference_basic_proof_internal(proof_json, params_bytes).map_err(|e| JsValue::from_str(&e))
}


#[cfg(not(target_arch = "wasm32"))]
pub fn version() -> String {
    format!(
        "proxyzk_wasm_verifier/{} (build with --target wasm32-unknown-unknown)",
        env!("CARGO_PKG_VERSION")
    )
}
