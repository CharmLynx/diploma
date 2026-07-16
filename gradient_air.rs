use winter_crypto::{Digest, ElementHasher, MerkleTree};
use winterfell::{
    math::{FieldElement, ToElements},
    matrix::ColMatrix,
    Air, AirContext, Assertion, AuxRandElements, BatchingMethod, CompositionPoly,
    CompositionPolyTrace, ConstraintCompositionCoefficients, DefaultConstraintCommitment,
    DefaultConstraintEvaluator, DefaultTraceLde, EvaluationFrame, FieldExtension,
    AcceptableOptions, PartitionOptions, ProofOptions, Prover, StarkDomain, TraceInfo,
    TracePolyTable, TraceTable, TransitionConstraintDegree,
};
use winter_crypto::DefaultRandomCoin;

use crate::poseidon_air::{PoseidonDigest, PoseidonHasher};
use crate::{compute_h_theta, f, felt_to_i64, Felt, W1, B1, W2, B2};

pub const COL_X:      usize = 0;
pub const COL_Y:      usize = 4;
pub const COL_Z1:     usize = 6;
pub const COL_BS1:    usize = 14;
pub const COL_H1:     usize = 22;
pub const COL_OUT:    usize = 30;
pub const COL_DELTA2: usize = 32;
pub const COL_DELTA1: usize = 34;
pub const COL_GW2:    usize = 42;
pub const COL_GW1:    usize = 58;
pub const COL_SEL:    usize = 90;

pub const GRAD_TW: usize = 91;
pub const GRAD_NC: usize = 84;
pub const GRAD_NA: usize = 96;

pub fn load_dataset(path: &str) -> Vec<([i64; 4], i64)> {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Cannot read {path}: {e}"));
    content.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let v: Vec<i64> = line.split(',')
                .map(|s| s.trim().parse::<i64>().expect("bad CSV value"))
                .collect();
            assert_eq!(v.len(), 5, "CSV row must have 5 values: x0,x1,x2,x3,y");
            ([v[0], v[1], v[2], v[3]], v[4])
        })
        .collect()
}

pub fn dataset_merkle_root(examples: &[([i64; 4], i64)]) -> PoseidonDigest {
    let n_leaves = examples.len().next_power_of_two();
    let zero_leaf = PoseidonHasher::hash_elements(&[Felt::ZERO; 5]);
    let mut leaves: Vec<PoseidonDigest> = examples.iter()
        .map(|(x, y)| {
            let elems = [f(x[0]), f(x[1]), f(x[2]), f(x[3]), f(*y)];
            PoseidonHasher::hash_elements(&elems)
        })
        .collect();
    leaves.resize(n_leaves, zero_leaf);
    let tree = MerkleTree::<PoseidonHasher>::new(leaves)
        .expect("MerkleTree build failed");
    *tree.root()
}

pub fn build_gradient_trace(
    examples: &[([i64; 4], i64)],
) -> (TraceTable<Felt>, [[i64; 4]; 8], [[i64; 8]; 2]) {
    let n = examples.len();
    let trace_len = (n + 1).next_power_of_two().max(8);

    let mut rows: Vec<[Felt; GRAD_TW]> = Vec::with_capacity(trace_len);

    let mut g_w2 = [[0i64; 8]; 2];
    let mut g_w1 = [[0i64; 4]; 8];

    for (x, y) in examples.iter() {
        let row = compute_row(x, *y, &g_w2, &g_w1);

        let (z1i, bs1i, h1i) = forward_ints(x);
        let outi: [i64; 2] = std::array::from_fn(|j|
            (0..8).map(|i| W2[j][i] * h1i[i]).sum::<i64>() + B2[j]);
        let y_oh = [if *y == 0 { 1i64 } else { 0 }, if *y == 1 { 1i64 } else { 0 }];
        let delta2: [i64; 2] = [outi[0] - y_oh[0], outi[1] - y_oh[1]];
        let delta1: [i64; 8] = std::array::from_fn(|i|
            (0..2).map(|k| W2[k][i] * delta2[k]).sum::<i64>() * bs1i[i]);

        for k in 0..2 { for i in 0..8 { g_w2[k][i] += delta2[k] * h1i[i]; } }
        for i in 0..8 { for j in 0..4 { g_w1[i][j] += delta1[i] * x[j]; } }

        let _ = (z1i, outi);
        rows.push(row);
    }

    let padding_row = make_grad_row(&g_w2, &g_w1, false);
    while rows.len() < trace_len {
        rows.push(padding_row);
    }

    let g_w1_final = g_w1;
    let g_w2_final = g_w2;

    let mut t = TraceTable::new(GRAD_TW, trace_len);
    {
        let row0 = rows[0];
        t.fill(
            move |row| { row.copy_from_slice(&row0); },
            |step, row| { row.copy_from_slice(&rows[step + 1]); },
        );
    }

    (t, g_w1_final, g_w2_final)
}

fn forward_ints(x: &[i64; 4]) -> ([i64; 8], [i64; 8], [i64; 8]) {
    let z1i: [i64; 8] = std::array::from_fn(|i|
        (0..4).map(|j| W1[i][j] * x[j]).sum::<i64>() + B1[i]);
    let bs1i: [i64; 8] = std::array::from_fn(|i| if z1i[i] >= 0 { 1 } else { 0 });
    let h1i:  [i64; 8] = std::array::from_fn(|i| bs1i[i] * z1i[i]);
    (z1i, bs1i, h1i)
}

fn compute_row(x: &[i64; 4], y: i64, g_w2: &[[i64; 8]; 2], g_w1: &[[i64; 4]; 8]) -> [Felt; GRAD_TW] {
    let (z1i, bs1i, h1i) = forward_ints(x);
    let outi: [i64; 2] = std::array::from_fn(|j|
        (0..8).map(|i| W2[j][i] * h1i[i]).sum::<i64>() + B2[j]);
    let y_oh = [if y == 0 { 1i64 } else { 0 }, if y == 1 { 1i64 } else { 0 }];
    let delta2: [i64; 2] = [outi[0] - y_oh[0], outi[1] - y_oh[1]];
    let delta1: [i64; 8] = std::array::from_fn(|i|
        (0..2).map(|k| W2[k][i] * delta2[k]).sum::<i64>() * bs1i[i]);

    let mut row = [Felt::ZERO; GRAD_TW];
    for j in 0..4  { row[COL_X + j]      = f(x[j]); }
    row[COL_Y]     = f(y_oh[0]);
    row[COL_Y + 1] = f(y_oh[1]);
    for i in 0..8  { row[COL_Z1   + i]   = f(z1i[i]); }
    for i in 0..8  { row[COL_BS1  + i]   = Felt::new(bs1i[i] as u64); }
    for i in 0..8  { row[COL_H1   + i]   = f(h1i[i]); }
    for j in 0..2  { row[COL_OUT  + j]   = f(outi[j]); }
    for k in 0..2  { row[COL_DELTA2 + k] = f(delta2[k]); }
    for i in 0..8  { row[COL_DELTA1 + i] = f(delta1[i]); }
    for k in 0..2 { for i in 0..8 { row[COL_GW2 + k*8 + i] = f(g_w2[k][i]); } }
    for i in 0..8 { for j in 0..4 { row[COL_GW1 + i*4 + j] = f(g_w1[i][j]); } }
    row[COL_SEL] = Felt::ONE;
    row
}

fn make_grad_row(g_w2: &[[i64; 8]; 2], g_w1: &[[i64; 4]; 8], sel: bool) -> [Felt; GRAD_TW] {
    let mut row = [Felt::ZERO; GRAD_TW];
    for k in 0..2 { for i in 0..8 { row[COL_GW2 + k*8 + i] = f(g_w2[k][i]); } }
    for i in 0..8 { for j in 0..4 { row[COL_GW1 + i*4 + j] = f(g_w1[i][j]); } }
    if sel { row[COL_SEL] = Felt::ONE; }
    row
}

#[derive(Clone)]
pub struct GradientPub {
    pub dataset_root: PoseidonDigest,
    pub h_theta:      PoseidonDigest,
    pub g_w1_final:   [[i64; 4]; 8],
    pub g_w2_final:   [[i64; 8]; 2],
    pub n_examples:   usize,
}

impl ToElements<Felt> for GradientPub {
    fn to_elements(&self) -> Vec<Felt> {
        let mut v: Vec<Felt> = Vec::new();
        for digest in [&self.dataset_root, &self.h_theta] {
            for chunk in digest.as_bytes().chunks(8) {
                let mut b = [0u8; 8]; b[..chunk.len()].copy_from_slice(chunk);
                v.push(Felt::new(u64::from_le_bytes(b)));
            }
        }
        for row in &self.g_w1_final { for &val in row { v.push(f(val)); } }
        for row in &self.g_w2_final { for &val in row { v.push(f(val)); } }
        v.push(Felt::new(self.n_examples as u64));
        v
    }
}

pub struct GradientAir { ctx: AirContext<Felt>, inp: GradientPub }

impl Air for GradientAir {
    type BaseField    = Felt;
    type PublicInputs = GradientPub;

    fn new(info: TraceInfo, p: GradientPub, opts: ProofOptions) -> Self {
        let mut deg: Vec<TransitionConstraintDegree> = Vec::with_capacity(GRAD_NC);
        for _ in 0..8  { deg.push(TransitionConstraintDegree::new(2)); }
        for _ in 0..8  { deg.push(TransitionConstraintDegree::new(3)); }
        for _ in 0..8  { deg.push(TransitionConstraintDegree::new(3)); }
        for _ in 0..2  { deg.push(TransitionConstraintDegree::new(2)); }
        for _ in 0..2  { deg.push(TransitionConstraintDegree::new(2)); }
        for _ in 0..8  { deg.push(TransitionConstraintDegree::new(3)); }
        for _ in 0..16 { deg.push(TransitionConstraintDegree::new(3)); }
        for _ in 0..32 { deg.push(TransitionConstraintDegree::new(3)); }
        debug_assert_eq!(deg.len(), GRAD_NC);
        GradientAir { ctx: AirContext::new(info, deg, GRAD_NA, opts), inp: p }
    }

    fn context(&self) -> &AirContext<Felt> { &self.ctx }

    fn evaluate_transition<E: FieldElement + From<Felt>>(
        &self, frame: &EvaluationFrame<E>, _: &[E], res: &mut [E],
    ) {
        let (cur, next) = (frame.current(), frame.next());
        let sel = cur[COL_SEL];
        let mut c = 0;

        for i in 0..8 {
            let ez: E = (0..4)
                .map(|j| E::from(f(W1[i][j])) * cur[COL_X + j])
                .fold(E::ZERO, |a, b| a + b) + E::from(f(B1[i]));
            res[c] = sel * (cur[COL_Z1 + i] - ez);
            c += 1;
        }
        for i in 0..8 {
            let bs = cur[COL_BS1 + i];
            res[c] = sel * bs * (E::ONE - bs);
            c += 1;
        }
        for i in 0..8 {
            res[c] = sel * (cur[COL_H1 + i] - cur[COL_BS1 + i] * cur[COL_Z1 + i]);
            c += 1;
        }
        for j in 0..2 {
            let eo: E = (0..8)
                .map(|i| E::from(f(W2[j][i])) * cur[COL_H1 + i])
                .fold(E::ZERO, |a, b| a + b) + E::from(f(B2[j]));
            res[c] = sel * (cur[COL_OUT + j] - eo);
            c += 1;
        }
        for k in 0..2 {
            res[c] = sel * (cur[COL_DELTA2 + k] - cur[COL_OUT + k] + cur[COL_Y + k]);
            c += 1;
        }
        for i in 0..8 {
            let ed: E = (0..2)
                .map(|k| E::from(f(W2[k][i])) * cur[COL_DELTA2 + k])
                .fold(E::ZERO, |a, b| a + b);
            res[c] = sel * (cur[COL_DELTA1 + i] - cur[COL_BS1 + i] * ed);
            c += 1;
        }
        for k in 0..2 {
            for ii in 0..8 {
                res[c] = next[COL_GW2 + k*8 + ii]
                    - cur[COL_GW2 + k*8 + ii]
                    - sel * cur[COL_DELTA2 + k] * cur[COL_H1 + ii];
                c += 1;
            }
        }
        for i in 0..8 {
            for j in 0..4 {
                res[c] = next[COL_GW1 + i*4 + j]
                    - cur[COL_GW1 + i*4 + j]
                    - sel * cur[COL_DELTA1 + i] * cur[COL_X + j];
                c += 1;
            }
        }
        debug_assert_eq!(c, GRAD_NC);
    }

    fn get_assertions(&self) -> Vec<Assertion<Felt>> {
        let mut v: Vec<Assertion<Felt>> = Vec::with_capacity(GRAD_NA);
        let n = self.inp.n_examples;

        for col in COL_GW2..(COL_GW2 + 16) { v.push(Assertion::single(col, 0, Felt::ZERO)); }
        for col in COL_GW1..(COL_GW1 + 32) { v.push(Assertion::single(col, 0, Felt::ZERO)); }

        for k in 0..2 {
            for i in 0..8 {
                v.push(Assertion::single(COL_GW2 + k*8 + i, n, f(self.inp.g_w2_final[k][i])));
            }
        }
        for i in 0..8 {
            for j in 0..4 {
                v.push(Assertion::single(COL_GW1 + i*4 + j, n, f(self.inp.g_w1_final[i][j])));
            }
        }

        debug_assert_eq!(v.len(), GRAD_NA);
        v
    }
}

pub struct GradientProver {
    opts:         ProofOptions,
    n_examples:   usize,
    dataset_root: PoseidonDigest,
}

impl GradientProver {
    pub fn new(opts: ProofOptions, n_examples: usize, dataset_root: PoseidonDigest) -> Self {
        Self { opts, n_examples, dataset_root }
    }
}

impl Prover for GradientProver {
    type BaseField  = Felt;
    type Air        = GradientAir;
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

    fn get_pub_inputs(&self, t: &Self::Trace) -> GradientPub {
        let n = self.n_examples;
        let g_w2_final: [[i64; 8]; 2] = std::array::from_fn(|k|
            std::array::from_fn(|i| felt_to_i64(t.get(COL_GW2 + k*8 + i, n))));
        let g_w1_final: [[i64; 4]; 8] = std::array::from_fn(|i|
            std::array::from_fn(|j| felt_to_i64(t.get(COL_GW1 + i*4 + j, n))));
        GradientPub {
            dataset_root: self.dataset_root,
            h_theta:      compute_h_theta(),
            g_w1_final,
            g_w2_final,
            n_examples: n,
        }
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
