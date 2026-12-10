use halo2curves::bn256::Fr as Fp;

use crate::utils::poseidon_native::poseidon_hash_with_domain;
use crate::utils::poseidon_params::PoseidonDomain;

pub fn poseidon_sbox(value: Fp) -> Fp {
    let v2 = value * value;
    let v4 = v2 * v2;
    v4 * value
}

/// Lightweight Poseidon-like accumulator hash used across the codebase.
///
/// Note: this is **not** a full Poseidon permutation; it's the same S-box folding
/// that the circuits use for their "output_hash" gate.
pub fn poseidon_hash_fp_slice(values: &[Fp]) -> Fp {
    if std::env::var("PROXYZK_POSEIDON_LEGACY")
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
    {
        return values
            .iter()
            .fold(Fp::zero(), |acc, value| acc + poseidon_sbox(*value));
    }
    poseidon_hash_with_domain(PoseidonDomain::WitnessHash, values)
}
