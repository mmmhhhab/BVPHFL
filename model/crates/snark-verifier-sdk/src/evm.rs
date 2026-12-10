use crate::{GWC, SHPLONK};

use super::{CircuitExt, PlonkSuccinctVerifier, PlonkVerifier};
#[cfg(feature = "display")]
use ark_std::{end_timer, start_timer};
use halo2_proofs::{
    halo2curves::bn256::{Bn256, Fq, Fr, G1Affine, G2Affine},
    plonk::{create_proof, Circuit, ProvingKey, VerifyingKey},
    poly::{
        commitment::{ParamsProver, Prover, Verifier},
        VerificationStrategy,
        kzg::{
            commitment::{KZGCommitmentScheme, ParamsKZG},
            msm::DualMSM,
            multiopen::{ProverGWC, ProverSHPLONK, VerifierGWC, VerifierSHPLONK},
            strategy::{GuardKZG, SingleStrategy},
        },
    },
};
use halo2_backend::plonk::verifier::verify_proof_with_strategy;
use halo2_middleware::zal::impls::H2cEngine;
use rand::{rngs::StdRng, SeedableRng};
pub use snark_verifier::loader::evm::encode_calldata;
use snark_verifier::{
    loader::evm::{compile_solidity, deploy_and_call, EvmLoader},
    loader::native::NativeLoader,
    pcs::{
        kzg::{KzgAccumulator, KzgAsVerifyingKey, KzgDecidingKey, KzgSuccinctVerifyingKey},
        AccumulationDecider, AccumulationScheme, PolynomialCommitmentScheme,
    },
    system::halo2::{compile, transcript::evm::EvmTranscript, Config},
    verifier::SnarkVerifier,
};
use std::{fs, io, path::Path, rc::Rc};

/// Generates a proof for evm verification using either SHPLONK or GWC proving method. Uses Keccak for Fiat-Shamir.
pub fn gen_evm_proof<'params, C, P, V>(
    params: &'params ParamsKZG<Bn256>,
    pk: &'params ProvingKey<G1Affine>,
    circuit: C,
    instances: Vec<Vec<Fr>>,
) -> Vec<u8>
where
    C: Circuit<Fr>,
    P: Prover<'params, KZGCommitmentScheme<Bn256>>,
    V: for<'p> Verifier<
        'p,
        KZGCommitmentScheme<Bn256>,
        Guard = GuardKZG<Bn256>,
        MSMAccumulator = DualMSM<Bn256>,
    >,
{
    let instances = vec![instances];

    #[cfg(feature = "display")]
    let proof_time = start_timer!(|| "Create EVM proof");
    let rng = StdRng::from_entropy();
    let proof = {
        let mut transcript =
            EvmTranscript::<G1Affine, NativeLoader, _, Vec<u8>>::new(Vec::new());
        create_proof::<KZGCommitmentScheme<Bn256>, P, _, _, EvmTranscript<_, _, _, _>, _>(
            params,
            pk,
            &[circuit],
            &instances,
            rng,
            &mut transcript,
        )
        .unwrap();
        transcript.finalize()
    };
    #[cfg(feature = "display")]
    end_timer!(proof_time);

    // Self-check: use halo2_backend verifier path for a detailed result.
    //
    // NOTE: in split-halo2 stacks, `halo2_proofs::plonk::verify_proof_multi` returning `false`
    // can be a false-negative while `halo2_backend` succeeds. Prefer the backend verifier.
    let mut transcript = EvmTranscript::<G1Affine, NativeLoader, _, Vec<u8>>::new(proof.as_slice());
    let verifier_params = params.verifier_params();
    let expected_cols = pk.get_vk().cs().num_instance_columns();
    let provided_cols = instances
        .get(0)
        .map(|cols| cols.len())
        .unwrap_or_default();

    let strategy = SingleStrategy::<Bn256>::new(&verifier_params);
    let detail = verify_proof_with_strategy::<
        KZGCommitmentScheme<Bn256>,
        V,
        _,
        _,
        SingleStrategy<Bn256>,
    >(
        &verifier_params,
        pk.get_vk(),
        strategy,
        &instances,
        &mut transcript,
    );
    let accum_diag = std::env::var("SNARK_VERIFIER_SDK_ACCUM_DIAG")
        .ok()
        .as_deref()
        == Some("1");
    match detail {
        Ok(strategy) => {
            if accum_diag {
                let engine = H2cEngine::new();
                let (left, right) = strategy.msm().eval_points(&engine);
                eprintln!("halo2_backend(self_check) dual_msm: left={left:?} right={right:?}",);

                // Mirror `DualMSM::check()` to make the pairing equation explicit in logs:
                //   e(left, s_g2) · e(right, -g2) == 1
                use halo2_proofs::halo2curves::pairing::MultiMillerLoop;
                use halo2_proofs::halo2curves::pairing::MillerLoopResult;
                use halo2_proofs::halo2curves::group::Group;
                let s_g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(params.s_g2());
                let minus_g2: G2Affine = (-G2Affine::generator()).into();
                let minus_g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(minus_g2);
                let ok_backend_dual_msm = bool::from(
                    Bn256::multi_miller_loop(&[(&left, &s_g2_p), (&right, &minus_g2_p)])
                        .final_exponentiation()
                        .is_identity(),
                );
                eprintln!(
                    "halo2_backend(self_check) pairing_check: e(left,s_g2)·e(right,-g2)==1 => {ok_backend_dual_msm}",
                );

                // Sanity-check that the loaded SRS is internally consistent:
                // if g[1] = s·g[0] and s_g2 = s·g2, then e(g[1], g2) == e(g[0], s_g2).
                let g = params.get_g();
                if g.len() >= 2 {
                    let g0 = g[0];
                    let g1 = g[1];
                    let minus_g0: G1Affine = (-g0).into();

                    let g2_gen = G2Affine::generator();
                    let g2_params = params.g2();
                    let g2_gen_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(g2_gen);
                    let g2_params_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(g2_params);
                    let s_g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(params.s_g2());

                    let ok_srs_gen = bool::from(
                        Bn256::multi_miller_loop(&[(&g1, &g2_gen_p), (&minus_g0, &s_g2_p)])
                            .final_exponentiation()
                            .is_identity(),
                    );
                    let ok_srs_params_g2 = bool::from(
                        Bn256::multi_miller_loop(&[(&g1, &g2_params_p), (&minus_g0, &s_g2_p)])
                            .final_exponentiation()
                            .is_identity(),
                    );
                    eprintln!(
                        "halo2_backend(self_check) srs_consistency: g2==gen?={} e(g1,g2_gen)=e(g0,s_g2)?={} e(g1,g2_params)=e(g0,s_g2)?={}",
                        g2_params == g2_gen,
                        ok_srs_gen,
                        ok_srs_params_g2
                    );
                }
            }

            // IMPORTANT: `verify_proof_with_strategy` does not call `finalize()`.
            // Without `finalize()`, we might silently skip the final pairing check.
            let ok =
                <SingleStrategy<Bn256> as VerificationStrategy<
                    '_,
                    KZGCommitmentScheme<Bn256>,
                    V,
                >>::finalize(strategy);
            if !ok {
                let msg = format!(
                    "EVM proof self-check failed (halo2_backend verifier finalize() returned false)\n\
                     - num_instance_columns: expected={} provided={}",
                    expected_cols, provided_cols
                );
                if std::env::var("SNARK_VERIFIER_SDK_SKIP_HALO2_SELF_CHECK").is_ok() {
                    eprintln!("⚠️  {msg}");
                } else {
                    panic!("{msg}");
                }
            }
        }
        Err(err) => {
            let msg = format!(
                "EVM proof self-check failed (halo2_backend verifier returned error)\n\
                 - num_instance_columns: expected={} provided={}\n\
                 - detailed_verify: {:?}",
                expected_cols, provided_cols, err
            );
            if std::env::var("SNARK_VERIFIER_SDK_SKIP_HALO2_SELF_CHECK").is_ok() {
                eprintln!("⚠️  {msg}");
            } else {
                panic!("{msg}");
            }
        }
    }

    proof
}

pub fn gen_evm_proof_gwc<'params, C: Circuit<Fr>>(
    params: &'params ParamsKZG<Bn256>,
    pk: &'params ProvingKey<G1Affine>,
    circuit: C,
    instances: Vec<Vec<Fr>>,
) -> Vec<u8> {
    gen_evm_proof::<C, ProverGWC<_>, VerifierGWC<_>>(params, pk, circuit, instances)
}

pub fn gen_evm_proof_shplonk<'params, C: Circuit<Fr>>(
    params: &'params ParamsKZG<Bn256>,
    pk: &'params ProvingKey<G1Affine>,
    circuit: C,
    instances: Vec<Vec<Fr>>,
) -> Vec<u8> {
    gen_evm_proof::<C, ProverSHPLONK<_>, VerifierSHPLONK<_>>(params, pk, circuit, instances)
}

pub fn gen_evm_verifier<C, AS>(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    num_instance: Vec<usize>,
    path: Option<&Path>,
) -> Vec<u8>
where
    C: CircuitExt<Fr>,
    AS: PolynomialCommitmentScheme<
            G1Affine,
            Rc<EvmLoader>,
            VerifyingKey = KzgSuccinctVerifyingKey<G1Affine>,
            Output = KzgAccumulator<G1Affine, Rc<EvmLoader>>,
        > + AccumulationScheme<
            G1Affine,
            Rc<EvmLoader>,
            VerifyingKey = KzgAsVerifyingKey,
            Accumulator = KzgAccumulator<G1Affine, Rc<EvmLoader>>,
        > + AccumulationDecider<G1Affine, Rc<EvmLoader>, DecidingKey = KzgDecidingKey<Bn256>>,
{
    let protocol = compile(
        params,
        vk,
        Config::kzg()
            .with_num_instance(num_instance.clone())
            .with_accumulator_indices(C::accumulator_indices()),
    );
    // deciding key
    // `halo2_backend`'s final pairing check uses the canonical `G2` generator rather than
    // reading `g2` from params; keep the deciding key consistent with that assumption.
    let dk: KzgDecidingKey<Bn256> =
        (params.get_g()[0], G2Affine::generator(), params.s_g2()).into();

    let loader = EvmLoader::new::<Fq, Fr>();
    let protocol = protocol.loaded(&loader);
    let mut transcript = EvmTranscript::<_, Rc<EvmLoader>, _, _>::new(&loader);

    let instances = transcript.load_instances(num_instance);
    let proof =
        PlonkVerifier::<AS>::read_proof(&dk, &protocol, &instances, &mut transcript).unwrap();
    PlonkVerifier::<AS>::verify(&dk, &protocol, &instances, &proof).unwrap();

    let sol_code = loader.solidity_code();
    if let Some(path) = path {
        path.parent()
            .and_then(|dir| fs::create_dir_all(dir).ok())
            .unwrap();
        fs::write(path, &sol_code).unwrap();
    }
    let should_compile = path.is_none()
        || std::env::var("SNARK_VERIFIER_SDK_COMPILE_SOLIDITY")
            .ok()
            .as_deref()
            == Some("1");
    let byte_code = if should_compile {
        compile_solidity(&sol_code)
    } else {
        Vec::new()
    };
    byte_code
}

pub fn gen_evm_verifier_gwc<C: CircuitExt<Fr>>(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    num_instance: Vec<usize>,
    path: Option<&Path>,
) -> Vec<u8> {
    gen_evm_verifier::<C, GWC>(params, vk, num_instance, path)
}

pub fn gen_evm_verifier_shplonk<C: CircuitExt<Fr>>(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    num_instance: Vec<usize>,
    path: Option<&Path>,
) -> Vec<u8> {
    gen_evm_verifier::<C, SHPLONK>(params, vk, num_instance, path)
}

pub fn evm_verify(deployment_code: Vec<u8>, instances: Vec<Vec<Fr>>, proof: Vec<u8>) -> u64 {
    evm_verify_result(deployment_code, instances, proof).unwrap()
}

/// Same as [`evm_verify`], but returns the underlying `revm` error instead of panicking.
pub fn evm_verify_result(
    deployment_code: Vec<u8>,
    instances: Vec<Vec<Fr>>,
    proof: Vec<u8>,
) -> Result<u64, String> {
    let calldata = encode_calldata(&instances, &proof);
    deploy_and_call(deployment_code, calldata)
}

pub fn write_calldata(instances: &[Vec<Fr>], proof: &[u8], path: &Path) -> io::Result<String> {
    let calldata = encode_calldata(instances, proof);
    let calldata = hex::encode(calldata);
    fs::write(path, &calldata)?;
    Ok(calldata)
}

/// Verify an EVM-transcript halo2 proof using snark-verifier's native loader.
///
/// This is a useful diagnostic to distinguish:
/// - proof generation / transcript issues,
/// - snark-verifier <-> split-halo2 incompatibility,
/// - vs. EVM execution issues (revm / calldata / solidity).
pub fn native_verify_evm_proof<C, AS>(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    num_instance: Vec<usize>,
    instances: Vec<Vec<Fr>>,
    proof: &[u8],
) -> Result<(), snark_verifier::Error>
where
    C: CircuitExt<Fr>,
    AS: PolynomialCommitmentScheme<
            G1Affine,
            NativeLoader,
            VerifyingKey = KzgSuccinctVerifyingKey<G1Affine>,
            Output = KzgAccumulator<G1Affine, NativeLoader>,
        > + AccumulationScheme<
            G1Affine,
            NativeLoader,
            VerifyingKey = KzgAsVerifyingKey,
            Accumulator = KzgAccumulator<G1Affine, NativeLoader>,
        > + AccumulationDecider<G1Affine, NativeLoader, DecidingKey = KzgDecidingKey<Bn256>>,
{
    let protocol = compile(
        params,
        vk,
        Config::kzg()
            .with_num_instance(num_instance)
            .with_accumulator_indices(C::accumulator_indices()),
    );
    if std::env::var("SNARK_VERIFIER_SDK_NATIVE_VERIFY_DIAG")
        .ok()
        .as_deref()
        == Some("1")
    {
        eprintln!(
            "snark-verifier(native_verify) protocol: preprocessed={} num_instance={} num_witness={:?} num_challenge={:?} evaluations={} queries={} quotient_chunks={}",
            protocol.preprocessed.len(),
            protocol.num_instance.len(),
            protocol.num_witness,
            protocol.num_challenge,
            protocol.evaluations.len(),
            protocol.queries.len(),
            protocol.quotient.num_chunk(),
        );
    }
    // Keep deciding key consistent with `halo2_backend` (see above).
    let dk: KzgDecidingKey<Bn256> =
        (params.get_g()[0], G2Affine::generator(), params.s_g2()).into();

    let mut transcript = EvmTranscript::<G1Affine, NativeLoader, _, Vec<u8>>::new(proof);
    // Optional: dump the accumulator produced by snark-verifier's succinct verifier,
    // to compare with `halo2_backend`'s DualMSM accumulation.
    if std::env::var("SNARK_VERIFIER_SDK_ACCUM_DIAG")
        .ok()
        .as_deref()
        == Some("1")
    {
        let mut transcript2 = EvmTranscript::<G1Affine, NativeLoader, _, Vec<u8>>::new(proof);
        let proof2 =
            PlonkSuccinctVerifier::<AS>::read_proof(dk.as_ref(), &protocol, &instances, &mut transcript2)?;
        let accs =
            PlonkSuccinctVerifier::<AS>::verify(dk.as_ref(), &protocol, &instances, &proof2)?;
        for (idx, acc) in accs.iter().enumerate() {
            let lhs = &acc.lhs;
            let rhs = &acc.rhs;
            eprintln!(
                "snark-verifier(succinct) acc[{idx}]: lhs={lhs:?} rhs={rhs:?}",
            );
        }
        if let Some(acc0) = accs.first() {
            use halo2_proofs::halo2curves::group::Group;
            use halo2_proofs::halo2curves::pairing::MultiMillerLoop;
            use halo2_proofs::halo2curves::pairing::MillerLoopResult;

            let minus_g2: G2Affine = (-dk.g2).into();
            let minus_s_g2: G2Affine = (-dk.s_g2).into();

            let s_g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(dk.s_g2);
            let minus_g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(minus_g2);
            let g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(dk.g2);
            let minus_s_g2_p = <Bn256 as MultiMillerLoop>::G2Prepared::from(minus_s_g2);

            // `halo2_backend` / split-halo2 final check:
            //   e(left, s_g2) · e(right, -g2) == 1
            // In snark-verifier's accumulator naming, this is typically:
            //   e(rhs, s_g2) · e(lhs, -g2) == 1
            let ok_rhs_sg2_lhs_minusg2 = bool::from(
                Bn256::multi_miller_loop(&[(&acc0.rhs, &s_g2_p), (&acc0.lhs, &minus_g2_p)])
                    .final_exponentiation()
                    .is_identity(),
            );
            let ok_lhs_sg2_rhs_minusg2 = bool::from(
                Bn256::multi_miller_loop(&[(&acc0.lhs, &s_g2_p), (&acc0.rhs, &minus_g2_p)])
                    .final_exponentiation()
                    .is_identity(),
            );
            // Alternate equivalent form (seen in other KZG decider conventions):
            //   e(lhs, g2) · e(rhs, -s_g2) == 1
            let ok_lhs_g2_rhs_minussg2 = bool::from(
                Bn256::multi_miller_loop(&[(&acc0.lhs, &g2_p), (&acc0.rhs, &minus_s_g2_p)])
                    .final_exponentiation()
                    .is_identity(),
            );
            let ok_rhs_g2_lhs_minussg2 = bool::from(
                Bn256::multi_miller_loop(&[(&acc0.rhs, &g2_p), (&acc0.lhs, &minus_s_g2_p)])
                    .final_exponentiation()
                    .is_identity(),
            );
            eprintln!(
                "pairing_check(diag): rhs_sg2+lhs_-g2={} lhs_sg2+rhs_-g2={} lhs_g2+rhs_-sg2={} rhs_g2+lhs_-sg2={}",
                ok_rhs_sg2_lhs_minusg2,
                ok_lhs_sg2_rhs_minusg2,
                ok_lhs_g2_rhs_minussg2,
                ok_rhs_g2_lhs_minussg2
            );
        }
    }

    let proof = PlonkVerifier::<AS>::read_proof(&dk, &protocol, &instances, &mut transcript)?;
    PlonkVerifier::<AS>::verify(&dk, &protocol, &instances, &proof)?;
    Ok(())
}

pub fn native_verify_evm_proof_gwc<C: CircuitExt<Fr>>(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    num_instance: Vec<usize>,
    instances: Vec<Vec<Fr>>,
    proof: &[u8],
) -> Result<(), snark_verifier::Error> {
    native_verify_evm_proof::<C, GWC>(params, vk, num_instance, instances, proof)
}

pub fn native_verify_evm_proof_shplonk<C: CircuitExt<Fr>>(
    params: &ParamsKZG<Bn256>,
    vk: &VerifyingKey<G1Affine>,
    num_instance: Vec<usize>,
    instances: Vec<Vec<Fr>>,
    proof: &[u8],
) -> Result<(), snark_verifier::Error> {
    native_verify_evm_proof::<C, SHPLONK>(params, vk, num_instance, instances, proof)
}
