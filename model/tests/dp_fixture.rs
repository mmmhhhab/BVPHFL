use halo2_proofs::dev::MockProver;
use halo2curves::bn256::Fr as Fp;
use proxyzk::circuits::proofs::dp::{
    dp_int_to_fp, dp_prf_trace_from_seed, DPCircuit, DP_PRF_SHIFT,
};

fn fp(val: i64) -> Fp {
    if val >= 0 {
        Fp::from(val as u64)
    } else {
        -Fp::from((-val) as u64)
    }
}

#[test]
fn dp_circuit_public_inputs_and_bounds() {
    let original = vec![fp(3), fp(5)];
    let noise_seed = 2i64;
    let len = original.len();
    let (states, _, _) = dp_prf_trace_from_seed(noise_seed, len);
    let noise: Vec<Fp> = states
        .iter()
        .map(|s| dp_int_to_fp(*s - DP_PRF_SHIFT))
        .collect();
    let epsilon_int: u64 = 7;
    let epsilon_bound_int: u64 = 7;
    let delta_int: u64 = 2;
    let delta_bound_int: u64 = 2;
    let noise_bound = fp(10);
    let bound_sq = noise_bound * noise_bound;
    let noise_slack = noise
        .iter()
        .map(|n| bound_sq - (*n * *n))
        .collect::<Vec<_>>();

    let circuit = DPCircuit::new(
        original.clone(),
        noise.clone(),
        epsilon_int,
        epsilon_bound_int,
        delta_int,
        delta_bound_int,
        noise_bound,
        noise_slack,
        noise_seed,
    );

    let public_inputs = circuit.public_inputs();
    assert_eq!(public_inputs.len(), 6);
    assert_eq!(public_inputs[0][0], Fp::from(epsilon_int));
    assert_eq!(public_inputs[1][0], Fp::from(epsilon_bound_int));
    assert_eq!(public_inputs[2][0], Fp::from(delta_int));
    assert_eq!(public_inputs[3][0], Fp::from(delta_bound_int));

    let prover = MockProver::run(9, &circuit, public_inputs).unwrap();
    assert_eq!(prover.verify(), Ok(()));
}
