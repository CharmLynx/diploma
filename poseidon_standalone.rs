mod poseidon_air;
use poseidon_air::{
    build_trace, compute_output, validate_trace,
    Felt, PoseidonAir, PoseidonProver, PoseidonPub,
    PoseidonProofHasher, PoseidonProofVC, PoseidonProofCoin,
    N_ROUNDS,
};
use winterfell::{
    math::{FieldElement, StarkField},
    AcceptableOptions, BatchingMethod, FieldExtension, ProofOptions, Prover,
};

fn main() {
    let x: [Felt; 4] = [Felt::new(1), Felt::new(2), Felt::new(3), Felt::new(4)];
    let full_output = compute_output(x);
    println!("Output: {:?}", full_output.map(|v| v.as_int()));

    let opts = ProofOptions::new(
        32, 8, 16, FieldExtension::None, 4, 127,
        BatchingMethod::Linear, BatchingMethod::Linear,
    );

    let trace = build_trace(x);
    let trace_ok = validate_trace(&trace);
    if !trace_ok { panic!("Trace invalid!"); }
    println!("Trace: all constraints = 0");

    let pub_in = PoseidonPub {
        initial: std::array::from_fn(|i| trace.get(i, 0)),
        output:  std::array::from_fn(|i| trace.get(i, N_ROUNDS)),
    };

    let proof = PoseidonProver::new(opts.clone()).prove(trace).expect("Prover failed");

    winterfell::verify::<PoseidonAir, PoseidonProofHasher, PoseidonProofCoin, PoseidonProofVC>(
        proof, pub_in, &AcceptableOptions::OptionSet(vec![opts]),
    ).expect("Verification failed");

    println!("Success");
}
