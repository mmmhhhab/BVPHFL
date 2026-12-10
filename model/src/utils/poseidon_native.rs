use halo2curves::bn256::Fr as Fp;
use poseidon::Poseidon;

use super::poseidon_params::{
    poseidon_default_capacity, poseidon_round_plan, PoseidonDomain, POSEIDON_RATE, POSEIDON_R_F,
    POSEIDON_R_P, POSEIDON_T,
};

pub fn poseidon_hash(values: &[Fp]) -> Fp {
    let mut hasher = Poseidon::<Fp, POSEIDON_T, POSEIDON_RATE>::new(POSEIDON_R_F, POSEIDON_R_P);
    hasher.update(values);
    hasher.squeeze()
}

pub fn poseidon_hash_with_domain(domain: PoseidonDomain, values: &[Fp]) -> Fp {
    let mut input = Vec::with_capacity(values.len() + 1);
    input.push(domain.as_field());
    input.extend_from_slice(values);
    poseidon_hash(&input)
}

pub fn poseidon_hash_scalar_with_domain(domain: PoseidonDomain, value: Fp) -> Fp {
    poseidon_hash_with_domain(domain, &[value])
}

pub fn poseidon_hash_pair_with_domain(domain: PoseidonDomain, left: Fp, right: Fp) -> Fp {
    poseidon_hash_with_domain(domain, &[left, right])
}

/// 与 `PoseidonHashOneConfig` 电路约束完全一致的单输入 Poseidon（输出 state[1]）。
///
/// 注意：该函数不会额外注入 domain；调用方需要自行将 domain 混入输入（若需要）。
pub fn poseidon_hash_one_compatible(input: Fp) -> Fp {
    let plan = poseidon_round_plan();
    let mut state = [
        poseidon_default_capacity() + plan.start_constants[0],
        input + plan.start_constants[1],
        Fp::one() + plan.start_constants[2],
        plan.start_constants[3],
        plan.start_constants[4],
    ];

    for round in &plan.rounds {
        let mut transformed = [Fp::zero(); POSEIDON_T];
        for idx in 0..POSEIDON_T {
            let added = state[idx] + round.constants[idx];
            transformed[idx] = if round.partial_round && idx > 0 {
                added
            } else {
                pow5(added)
            };
        }

        let mut next = [Fp::zero(); POSEIDON_T];
        for i in 0..POSEIDON_T {
            let mut acc = Fp::zero();
            for (j, value) in transformed.iter().enumerate() {
                acc += round.matrix[i][j] * *value;
            }
            next[i] = acc;
        }
        state = next;
    }

    state[1]
}

fn pow5(value: Fp) -> Fp {
    let sq = value * value;
    let quad = sq * sq;
    quad * value
}
