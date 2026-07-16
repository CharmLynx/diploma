mod poseidon_air;
mod gradient_air;

use std::time::Instant;

use poseidon_air::{
    bytes32_to_felt4, build_trace as poseidon_build_trace, validate_trace as poseidon_validate,
    Felt, PoseidonAir, PoseidonDigest, PoseidonHasher, PoseidonProver, PoseidonPub,
    PoseidonProofHasher, PoseidonProofVC, PoseidonProofCoin,
};

use gradient_air::{
    GradientAir, GradientProver, GradientPub,
    build_gradient_trace, dataset_merkle_root, load_dataset,
    GRAD_TW, GRAD_NC,
};
use winter_crypto::{DefaultRandomCoin, Digest, ElementHasher, MerkleTree};
use winterfell::{
    math::{FieldElement, StarkField, ToElements},
    matrix::ColMatrix,
    Air, AirContext, Assertion, AuxRandElements, BatchingMethod, CompositionPoly,
    CompositionPolyTrace, ConstraintCompositionCoefficients, DefaultConstraintCommitment,
    DefaultConstraintEvaluator, DefaultTraceLde, EvaluationFrame, FieldExtension,
    AcceptableOptions, PartitionOptions, ProofOptions, Prover, StarkDomain, TraceInfo,
    TracePolyTable, TraceTable, TransitionConstraintDegree,
};

pub const W1: [[i64; 4]; 8] = [
    [  8, -10,   7,   7],
    [ 10,   9, -15,  15],
    [  0,   0,   0,   0],
    [  9,   9,   7, -16],
    [  1,   0,  13, -15],
    [-12,  -9,  14,  14],
    [-12,  17,   2,   4],
    [ 15, -13,   1,   1],
];
pub const B1: [i64; 8] = [-326, 106, -1, 42, -26, 196, 13, -36];
pub const W2: [[i64; 8]; 2] = [
    [-2991,  4494,    0,  3862,  3590, -4437, -3908, -3499],
    [ 3008, -4523,    0, -3841, -3598,  4455,  3908,  3506],
];
pub const B2: [i64; 2] = [-450, 453];

const TW: usize = 26;
const TN: usize = 8;
const NC: usize = 26;
const NA: usize = 4;

pub fn f(x: i64) -> Felt {
    if x >= 0 { Felt::new(x as u64) }
    else       { Felt::new(0) - Felt::new((-x) as u64) }
}

pub fn compute_h_theta() -> PoseidonDigest {
    let mut elems: Vec<Felt> = Vec::new();
    for row in &W1 { for &w in row { elems.push(f(w)); } }
    for &b in &B1 { elems.push(f(b)); }
    for row in &W2 { for &w in row { elems.push(f(w)); } }
    for &b in &B2 { elems.push(f(b)); }
    PoseidonHasher::hash_elements(&elems)
}

pub fn felt_to_i64(v: Felt) -> i64 {
    let u = v.as_int();
    if u <= Felt::MODULUS / 2 { u as i64 } else { -((Felt::MODULUS - u) as i64) }
}

struct Mlp { z1: [Felt; 8], bs1: [Felt; 8], h1: [Felt; 8], out: [Felt; 2] }

fn forward(x: [Felt; 4]) -> Mlp {
    let xi: [i64; 4] = std::array::from_fn(|j| x[j].as_int() as i64);
    let z1i: [i64; 8] = std::array::from_fn(|i|
        (0..4).map(|j| W1[i][j] * xi[j]).sum::<i64>() + B1[i]);
    let bs1: [Felt; 8] = std::array::from_fn(|i|
        if z1i[i] >= 0 { Felt::ONE } else { Felt::ZERO });
    let z1: [Felt; 8] = std::array::from_fn(|i| f(z1i[i]));
    let h1: [Felt; 8] = std::array::from_fn(|i| bs1[i] * z1[i]);
    let hi: [i64; 8]  = std::array::from_fn(|i| felt_to_i64(h1[i]));
    let oi: [i64; 2]  = std::array::from_fn(|j|
        (0..8).map(|i| W2[j][i] * hi[i]).sum::<i64>() + B2[j]);
    let out: [Felt; 2] = std::array::from_fn(|j| f(oi[j]));
    Mlp { z1, bs1, h1, out }
}

fn build_mlp_trace(x: [Felt; 4]) -> TraceTable<Felt> {
    let r = forward(x);
    let mut t = TraceTable::new(TW, TN);
    t.fill(
        |row| { for i in 0..4 { row[i] = x[i]; } },
        |step, row| {
            for i in 0..TW { row[i] = Felt::ZERO; }
            match step {
                0 => {
                    for i in 0..8 {
                        row[i]      = r.h1[i];
                        row[8 + i]  = r.z1[i];
                        row[16 + i] = r.bs1[i];
                    }
                    row[24] = Felt::ONE;
                }
                1 => {
                    row[0] = r.out[0];
                    row[1] = r.out[1];
                    row[25] = Felt::ONE;
                }
                _ => {}
            }
        },
    );
    t
}

#[derive(Clone)]
pub struct MlpPub {
    out:     [Felt; 2],
    hx:      PoseidonDigest,
    h_theta: PoseidonDigest,
}

impl ToElements<Felt> for MlpPub {
    fn to_elements(&self) -> Vec<Felt> {
        let mut v: Vec<Felt> = self.out.iter().copied().collect();
        for digest in [&self.hx, &self.h_theta] {
            for chunk in digest.as_bytes().chunks(8) {
                let mut b = [0u8; 8]; b[..chunk.len()].copy_from_slice(chunk);
                v.push(Felt::new(u64::from_le_bytes(b)));
            }
        }
        v
    }
}

pub struct MlpAir { ctx: AirContext<Felt>, inp: MlpPub }

impl Air for MlpAir {
    type BaseField    = Felt;
    type PublicInputs = MlpPub;

    fn new(info: TraceInfo, p: MlpPub, opts: ProofOptions) -> Self {
        let mut deg: Vec<TransitionConstraintDegree> = Vec::with_capacity(NC);
        for _ in 0..8 {
            deg.push(TransitionConstraintDegree::new(2));
            deg.push(TransitionConstraintDegree::new(3));
            deg.push(TransitionConstraintDegree::new(3));
        }
        for _ in 0..2 { deg.push(TransitionConstraintDegree::new(2)); }
        debug_assert_eq!(deg.len(), NC);
        MlpAir {
            ctx: AirContext::new(info, deg, NA, opts),
            inp: p,
        }
    }

    fn context(&self) -> &AirContext<Felt> { &self.ctx }

    fn evaluate_transition<E: FieldElement + From<Felt>>(
        &self, frame: &EvaluationFrame<E>, _: &[E], res: &mut [E],
    ) {
        let (cur, next) = (frame.current(), frame.next());
        let (sl1, sl2) = (next[24], next[25]);
        let mut c = 0;

        for i in 0..8 {
            let (nz, nbs, nh) = (next[8 + i], next[16 + i], next[i]);
            let ez: E = (0..4)
                .map(|j| E::from(f(W1[i][j])) * cur[j])
                .fold(E::ZERO, |a, b| a + b) + E::from(f(B1[i]));
            res[c] = sl1 * (nz - ez);              c += 1;
            res[c] = sl1 * (nbs * (E::ONE - nbs)); c += 1;
            res[c] = sl1 * (nh - nbs * nz);        c += 1;
        }
        for j in 0..2 {
            let eo: E = (0..8)
                .map(|i| E::from(f(W2[j][i])) * cur[i])
                .fold(E::ZERO, |a, b| a + b) + E::from(f(B2[j]));
            res[c] = sl2 * (next[j] - eo);        c += 1;
        }
    }

    fn get_assertions(&self) -> Vec<Assertion<Felt>> {
        vec![
            Assertion::single(0,  2, self.inp.out[0]),
            Assertion::single(1,  2, self.inp.out[1]),
            Assertion::single(24, 1, Felt::ONE),
            Assertion::single(25, 2, Felt::ONE),
        ]
    }
}

struct MlpProver { opts: ProofOptions }
impl MlpProver { fn new(o: ProofOptions) -> Self { Self { opts: o } } }

impl Prover for MlpProver {
    type BaseField  = Felt;
    type Air        = MlpAir;
    type Trace      = TraceTable<Felt>;
    type HashFn     = PoseidonHasher;
    type VC         = MerkleTree<PoseidonHasher>;
    type RandomCoin = DefaultRandomCoin<PoseidonHasher>;
    type TraceLde<E: FieldElement<BaseField = Felt>> =
        DefaultTraceLde<E, PoseidonHasher, MerkleTree<PoseidonHasher>>;
    type ConstraintCommitment<E: FieldElement<BaseField = Felt>> =
        DefaultConstraintCommitment<E, PoseidonHasher, MerkleTree<PoseidonHasher>>;
    type ConstraintEvaluator<'a, E: FieldElement<BaseField = Felt>> =
        DefaultConstraintEvaluator<'a, Self::Air, E>;

    fn get_pub_inputs(&self, t: &Self::Trace) -> MlpPub {
        let x:   [Felt; 4] = std::array::from_fn(|i| t.get(i, 0));
        let out: [Felt; 2] = std::array::from_fn(|j| t.get(j, 2));
        let hx      = PoseidonHasher::hash_elements(&x);
        let h_theta = compute_h_theta();
        MlpPub { out, hx, h_theta }
    }

    fn options(&self) -> &ProofOptions { &self.opts }

    fn new_trace_lde<E: FieldElement<BaseField = Felt>>(
        &self, i: &TraceInfo, m: &ColMatrix<Felt>,
        d: &StarkDomain<Felt>, p: PartitionOptions,
    ) -> (Self::TraceLde<E>, TracePolyTable<E>) {
        DefaultTraceLde::new(i, m, d, p)
    }

    fn build_constraint_commitment<E: FieldElement<BaseField = Felt>>(
        &self, p: CompositionPolyTrace<E>, n: usize,
        d: &StarkDomain<Felt>, po: PartitionOptions,
    ) -> (Self::ConstraintCommitment<E>, CompositionPoly<E>) {
        DefaultConstraintCommitment::new(p, n, d, po)
    }

    fn new_evaluator<'a, E: FieldElement<BaseField = Felt>>(
        &self, a: &'a Self::Air,
        aux: Option<AuxRandElements<E>>,
        c: ConstraintCompositionCoefficients<E>,
    ) -> Self::ConstraintEvaluator<'a, E> {
        DefaultConstraintEvaluator::new(a, aux, c)
    }
}

fn main() {
    let x: [Felt; 4] = [Felt::new(92), Felt::new(213), Felt::new(170), Felt::new(66)];
    let mlp = forward(x);
    let pred = if felt_to_i64(mlp.out[0]) > felt_to_i64(mlp.out[1]) { 0 } else { 1 };
    let hx_display: PoseidonDigest = PoseidonHasher::hash_elements(&x);

    let opts = ProofOptions::new(
        32, 8, 16, FieldExtension::None, 4, 127,
        BatchingMethod::Linear, BatchingMethod::Linear,
    );

    let mlp_trace = build_mlp_trace(x);
    let mlp_hx: PoseidonDigest = PoseidonHasher::hash_elements(&x);
    let mlp_h_theta = compute_h_theta();
    let mlp_pub = MlpPub { out: mlp.out, hx: mlp_hx, h_theta: mlp_h_theta };
    let t1 = Instant::now();
    let mlp_proof = MlpProver::new(opts.clone()).prove(mlp_trace)
        .expect("MLP prover failed");
    let mlp_pt = t1.elapsed();
    let mlp_proof_size = mlp_proof.to_bytes().len();
    let t1v = Instant::now();
    winterfell::verify::<MlpAir, PoseidonHasher, DefaultRandomCoin<PoseidonHasher>, MerkleTree<PoseidonHasher>>(
        mlp_proof, mlp_pub, &AcceptableOptions::OptionSet(vec![opts.clone()]),
    ).expect("MLP verification failed");
    let mlp_vt = t1v.elapsed();

    let pos_trace = poseidon_build_trace(x);
    poseidon_validate(&pos_trace);
    let pos_pub = PoseidonPub {
        initial: std::array::from_fn(|i| pos_trace.get(poseidon_air::COL_STATE + i, 0)),
        output:  std::array::from_fn(|i| pos_trace.get(poseidon_air::COL_STATE + i, poseidon_air::N_ROUNDS)),
    };
    let hx_from_trace: [Felt; 4] = std::array::from_fn(|i| pos_pub.output[i]);
    let t2 = Instant::now();
    let pos_proof = PoseidonProver::new(opts.clone()).prove(pos_trace)
        .expect("Poseidon prover failed");
    let pos_pt = t2.elapsed();
    let pos_proof_size = pos_proof.to_bytes().len();
    let t3 = Instant::now();
    winterfell::verify::<PoseidonAir, PoseidonProofHasher, PoseidonProofCoin, PoseidonProofVC>(
        pos_proof, pos_pub, &AcceptableOptions::OptionSet(vec![opts.clone()]),
    ).expect("Poseidon verification failed");
    let pos_vt = t3.elapsed();

    let mlp_hx_felts: [Felt; 4] = bytes32_to_felt4(mlp_hx.as_bytes());
    let hx_matches = mlp_hx_felts == hx_from_trace;

    let dataset_path = "dataset.csv";
    let examples = load_dataset(dataset_path);
    let n_examples = examples.len();
    let dataset_root = dataset_merkle_root(&examples);
    let (grad_trace, g_w1_final, g_w2_final) = build_gradient_trace(&examples);
    let grad_h_theta = compute_h_theta();
    let grad_pub = GradientPub {
        dataset_root,
        h_theta: grad_h_theta,
        g_w1_final,
        g_w2_final,
        n_examples,
    };
    let t4 = Instant::now();
    let grad_proof = GradientProver::new(opts.clone(), n_examples, dataset_root)
        .prove(grad_trace)
        .expect("Gradient prover failed");
    let grad_pt = t4.elapsed();
    let grad_proof_size = grad_proof.to_bytes().len();
    let t5 = Instant::now();
    winterfell::verify::<GradientAir, PoseidonHasher, DefaultRandomCoin<PoseidonHasher>, MerkleTree<PoseidonHasher>>(
        grad_proof, grad_pub, &AcceptableOptions::OptionSet(vec![opts]),
    ).expect("Gradient verification failed");
    let grad_vt = t5.elapsed();

    let max_gw1 = g_w1_final.iter().flat_map(|r| r.iter()).map(|&v| v.abs()).max().unwrap_or(0);
    let max_gw2 = g_w2_final.iter().flat_map(|r| r.iter()).map(|&v| v.abs()).max().unwrap_or(0);
    let theta_ok = mlp_h_theta.as_bytes() == grad_h_theta.as_bytes();

    if !hx_matches || !theta_ok { std::process::exit(1); }
}
