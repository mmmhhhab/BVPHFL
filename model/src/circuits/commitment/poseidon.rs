// Poseidon 承诺实现（标准 Poseidon 参数，原生实现 + 电路 gadget）
use halo2_proofs::plonk::ConstraintSystem;
use halo2curves::bn256::Fr as Fp;

use crate::utils::{
    poseidon_gadget::PoseidonHashOneConfig, poseidon_native::poseidon_hash_scalar_with_domain,
    poseidon_params::PoseidonDomain,
};

#[derive(Clone, Debug)]
pub struct PoseidonConfig {
    pub hash_one: PoseidonHashOneConfig,
}

impl PoseidonConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        Self {
            hash_one: PoseidonHashOneConfig::configure(meta),
        }
    }
}

/// Poseidon 承诺
pub struct PoseidonCommitment {
    pub value: Fp,
    pub commitment: Fp,
    pub randomness: Fp,
}

impl PoseidonCommitment {
    pub fn new(value: Fp, randomness: Fp) -> Self {
        // commitment = Poseidon(domain=metadata_hash, value) + randomness
        let commitment = Self::poseidon_hash(value) + randomness;
        Self {
            value,
            commitment,
            randomness,
        }
    }

    /// 标准 Poseidon 哈希（带域分离标签）。
    pub fn poseidon_hash(input: Fp) -> Fp {
        poseidon_hash_scalar_with_domain(PoseidonDomain::MetadataHash, input)
    }

    /// 验证承诺
    pub fn verify(&self) -> bool {
        let expected = Self::poseidon_hash(self.value) + self.randomness;
        self.commitment == expected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_poseidon_commitment() {
        let value = Fp::from(42);
        let randomness = Fp::from(123);

        let commitment = PoseidonCommitment::new(value, randomness);
        assert!(commitment.verify());
    }
}
