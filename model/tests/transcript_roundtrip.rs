use anyhow::Result;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, ErrorFront, Instance},
};
use halo2curves::bn256::Fr as Fp;
use once_cell::sync::Lazy;
use proxyzk::circuits::proofs::prover::ProofGenerator;
use std::{path::Path, sync::Mutex};
use tempfile::tempdir;

static ENV_LOCK: Lazy<Mutex<()>> = Lazy::new(|| Mutex::new(()));

#[derive(Clone, Debug)]
struct TinyCircuit {
    a: Value<Fp>,
}

#[derive(Clone, Debug)]
struct TinyConfig {
    advice: Column<Advice>,
    instance: Column<Instance>,
}

impl Circuit<Fp> for TinyCircuit {
    type Config = TinyConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            a: Value::unknown(),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        let advice = meta.advice_column();
        let instance = meta.instance_column();

        meta.enable_equality(advice);
        meta.enable_equality(instance);

        TinyConfig { advice, instance }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> std::result::Result<(), ErrorFront> {
        let cell = layouter.assign_region(
            || "row0",
            |mut region| {
                let cell = region.assign_advice(|| "a", config.advice, 0, || self.a)?;
                Ok(cell)
            },
        )?;
        layouter.constrain_instance(cell.cell(), config.instance, 0)?;
        Ok(())
    }
}

struct ScopedEnvVar {
    key: &'static str,
    prev: Option<String>,
}

impl ScopedEnvVar {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::set_var(key, value);
        Self { key, prev }
    }
}

impl Drop for ScopedEnvVar {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            std::env::set_var(self.key, prev);
        } else {
            std::env::remove_var(self.key);
        }
    }
}

fn setup_params(path: &Path, k: u32) -> Result<ProofGenerator<TinyCircuit>> {
    let mut gen: ProofGenerator<TinyCircuit> = ProofGenerator::new(k);
    gen.trusted_setup(path)?;
    Ok(gen)
}

#[test]
fn transcript_roundtrip_and_mismatch() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();

    let tmp = tempdir()?;
    let params_path = tmp.path().join("params.bin");

    let k = 6;
    let generator = setup_params(&params_path, k)?;

    let a = Fp::from(7);
    let public_inputs = vec![vec![a]];
    let keypair = generator.prepare_keypair(&TinyCircuit { a: Value::known(a) })?;

    // Roundtrip: prove+verify under each enabled transcript.
    let transcripts = {
        #[allow(unused_mut)]
        let mut v = vec!["blake2b"];
        #[cfg(feature = "poseidon_transcript")]
        {
            v.push("poseidon");
        }
        #[cfg(feature = "keccak_transcript")]
        {
            v.push("keccak");
        }
        v
    };

    for t in transcripts {
        let _t_guard = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", t);
        let proof =
            generator.create_proof(&keypair, TinyCircuit { a: Value::known(a) }, &public_inputs)?;
        generator.verify_with_vk(&keypair, &proof, &public_inputs)?;
    }

    // Cross-transcript verification must fail (proof encoding mismatch).
    #[cfg(feature = "poseidon_transcript")]
    {
        let _poseidon = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "poseidon");
        let proof_poseidon =
            generator.create_proof(&keypair, TinyCircuit { a: Value::known(a) }, &public_inputs)?;
        drop(_poseidon);

        let _blake = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "blake2b");
        assert!(generator
            .verify_with_vk(&keypair, &proof_poseidon, &public_inputs)
            .is_err());
    }

    #[cfg(feature = "keccak_transcript")]
    {
        let _keccak = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "keccak");
        let proof_keccak =
            generator.create_proof(&keypair, TinyCircuit { a: Value::known(a) }, &public_inputs)?;
        drop(_keccak);

        let _blake = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "blake2b");
        assert!(generator
            .verify_with_vk(&keypair, &proof_keccak, &public_inputs)
            .is_err());
    }

    #[cfg(all(feature = "poseidon_transcript", feature = "keccak_transcript"))]
    {
        let _poseidon = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "poseidon");
        let proof_poseidon =
            generator.create_proof(&keypair, TinyCircuit { a: Value::known(a) }, &public_inputs)?;
        drop(_poseidon);

        let _keccak = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "keccak");
        assert!(generator
            .verify_with_vk(&keypair, &proof_poseidon, &public_inputs)
            .is_err());
    }

    Ok(())
}
