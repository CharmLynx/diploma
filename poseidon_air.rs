use winter_crypto::{
    hashers::Blake3_256, DefaultRandomCoin as BlakeRandomCoin,
    Digest, ElementHasher, Hasher,
    MerkleTree as BlakeMerkle,
};
use winter_utils::{ByteReader, ByteWriter, Deserializable, DeserializationError, Serializable};
use winterfell::{
    math::{fields::f64::BaseElement, FieldElement, StarkField, ToElements},
    matrix::ColMatrix,
    Air, AirContext, Assertion, AuxRandElements, CompositionPoly,
    CompositionPolyTrace, ConstraintCompositionCoefficients, DefaultConstraintCommitment,
    DefaultConstraintEvaluator, DefaultTraceLde, EvaluationFrame,
    PartitionOptions, ProofOptions, Prover, StarkDomain, TraceInfo, TracePolyTable,
    TraceTable, TransitionConstraintDegree,
};

pub type Felt = BaseElement;

pub const T: usize = 8;
const RF_HALF: usize = 4;
const RP: usize = 22;
pub const N_ROUNDS: usize = 2 * RF_HALF + RP;
const TRACE_LEN: usize = 32;

pub const COL_STATE: usize = 0;
const     COL_H1:    usize = T;
const     COL_H2:    usize = 2 * T;
const     COL_H3:    usize = 3 * T;
const     COL_SBOX:  usize = 4 * T;
const     WIDTH:     usize = 5 * T;

pub const COL_X2: usize = COL_H1;
pub const COL_X4: usize = COL_H2;
pub const COL_X6: usize = COL_H3;
pub const COL_X7: usize = COL_SBOX;

pub const N_CONSTRAINTS: usize = 4 + 5 * (T - 1) + T;
const N_ASSERTIONS: usize = 2 * T;

pub fn round_constants() -> [[u64; T]; N_ROUNDS] {
    let mut rc = [[0u64; T]; N_ROUNDS];
    for r in 0..N_ROUNDS {
        for i in 0..T { rc[r][i] = ((r * T + i + 1) as u64) * 1_000_003; }
    }
    rc
}

pub fn mds_matrix() -> [[Felt; T]; T] {
    let mut m = [[Felt::ZERO; T]; T];
    for i in 0..T { for j in 0..T { m[i][j] = Felt::new((i + j + 8) as u64).inv(); } }
    m
}

pub fn is_full_round(r: usize) -> bool { r < RF_HALF || r >= N_ROUNDS - RF_HALF }

#[inline(always)]
fn exp7(x: Felt) -> Felt { let x2 = x * x; let x4 = x2 * x2; x4 * x2 * x }

pub fn permute(state: &mut [Felt; T]) {
    let rc  = round_constants();
    let mds = mds_matrix();
    for r in 0..N_ROUNDS {
        let sbox: [Felt; T] = std::array::from_fn(|i| {
            let pre = state[i] + Felt::new(rc[r][i]);
            if is_full_round(r) || i == 0 { exp7(pre) } else { pre }
        });
        *state = std::array::from_fn(|j|
            (0..T).fold(Felt::ZERO, |acc, i| acc + mds[j][i] * sbox[i])
        );
    }
}

fn poseidon_sponge(inputs: &[Felt]) -> [Felt; 4] {
    let mut state = [Felt::ZERO; T];
    let mut idx = 0;
    while idx < inputs.len() {
        for j in 0..4 { if idx + j < inputs.len() { state[j] += inputs[idx + j]; } }
        permute(&mut state);
        idx += 4;
    }
    [state[0], state[1], state[2], state[3]]
}

pub fn felt4_to_bytes(arr: [Felt; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, v) in arr.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.as_int().to_le_bytes());
    }
    out
}

pub fn bytes32_to_felt4(b: [u8; 32]) -> [Felt; 4] {
    std::array::from_fn(|i| {
        let mut c = [0u8; 8];
        c.copy_from_slice(&b[i * 8..(i + 1) * 8]);
        Felt::new(u64::from_le_bytes(c))
    })
}

fn bytes_to_felts(bytes: &[u8]) -> Vec<Felt> {
    bytes.chunks(8).map(|c| {
        let mut b = [0u8; 8];
        b[..c.len()].copy_from_slice(c);
        Felt::new(u64::from_le_bytes(b) % Felt::MODULUS)
    }).collect()
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct PoseidonDigest(pub [u8; 32]);

impl Digest for PoseidonDigest { fn as_bytes(&self) -> [u8; 32] { self.0 } }
impl Serializable for PoseidonDigest {
    fn write_into<W: ByteWriter>(&self, w: &mut W) { w.write_bytes(&self.0); }
}
impl Deserializable for PoseidonDigest {
    fn read_from<R: ByteReader>(r: &mut R) -> Result<Self, DeserializationError> {
        Ok(PoseidonDigest(r.read_array::<32>()?))
    }
}
unsafe impl Send for PoseidonDigest {}
unsafe impl Sync for PoseidonDigest {}

pub struct PoseidonHasher;
impl Hasher for PoseidonHasher {
    type Digest = PoseidonDigest;
    const COLLISION_RESISTANCE: u32 = 128;
    fn hash(bytes: &[u8]) -> Self::Digest {
        PoseidonDigest(felt4_to_bytes(poseidon_sponge(&bytes_to_felts(bytes))))
    }
    fn merge(v: &[Self::Digest; 2]) -> Self::Digest {
        let mut inp = [Felt::ZERO; 8];
        let (l, r) = (bytes32_to_felt4(v[0].as_bytes()), bytes32_to_felt4(v[1].as_bytes()));
        for i in 0..4 { inp[i] = l[i]; inp[4 + i] = r[i]; }
        let mut st = inp; permute(&mut st);
        PoseidonDigest(felt4_to_bytes([st[0], st[1], st[2], st[3]]))
    }
    fn merge_many(vals: &[Self::Digest]) -> Self::Digest {
        let elems: Vec<Felt> = vals.iter().flat_map(|d| bytes32_to_felt4(d.as_bytes())).collect();
        PoseidonDigest(felt4_to_bytes(poseidon_sponge(&elems)))
    }
    fn merge_with_int(seed: Self::Digest, value: u64) -> Self::Digest {
        let mut inp: Vec<Felt> = bytes32_to_felt4(seed.as_bytes()).to_vec();
        inp.push(Felt::new(value));
        PoseidonDigest(felt4_to_bytes(poseidon_sponge(&inp)))
    }
}

impl ElementHasher for PoseidonHasher {
    type BaseField = Felt;
    fn hash_elements<E: FieldElement<BaseField = Felt>>(elements: &[E]) -> Self::Digest {
        let raw = E::elements_as_bytes(elements);
        let felts: Vec<Felt> = raw.chunks(core::mem::size_of::<u64>())
            .map(|c| {
                let mut b = [0u8; 8];
                b[..c.len()].copy_from_slice(c);
                Felt::from_mont(u64::from_le_bytes(b))
            })
            .collect();
        PoseidonDigest(felt4_to_bytes(poseidon_sponge(&felts)))
    }
}

fn fill_helpers(row: &mut [Felt], r: usize, rc: &[[u64; T]; N_ROUNDS]) {
    for i in 0..T {
        let pre = row[COL_STATE + i] + Felt::new(rc[r][i]);
        if is_full_round(r) || i == 0 {
            let h1 = pre * pre;
            let h2 = h1 * h1;
            let h3 = h2 * h1;
            row[COL_H1   + i] = h1;
            row[COL_H2   + i] = h2;
            row[COL_H3   + i] = h3;
            row[COL_SBOX + i] = h3 * pre;
        } else {
            row[COL_H1   + i] = Felt::ZERO;
            row[COL_H2   + i] = Felt::ZERO;
            row[COL_H3   + i] = Felt::ZERO;
            row[COL_SBOX + i] = pre;
        }
    }
}

pub fn build_trace(x: [Felt; 4]) -> TraceTable<Felt> {
    let rc  = round_constants();
    let mds = mds_matrix();
    let init: [Felt; T] = std::array::from_fn(|i| if i < 4 { x[i] } else { Felt::ZERO });

    let mut trace = TraceTable::new(WIDTH, TRACE_LEN);
    trace.fill(
        |row| {
            for i in 0..T { row[COL_STATE + i] = init[i]; }
            fill_helpers(row, 0, &rc);
        },
        |step, row| {
            let sbox: [Felt; T] = std::array::from_fn(|i| row[COL_SBOX + i]);
            let ns: [Felt; T] = std::array::from_fn(|j|
                (0..T).fold(Felt::ZERO, |acc, i| acc + mds[j][i] * sbox[i])
            );
            for i in 0..T { row[COL_STATE + i] = ns[i]; }

            if step + 1 < N_ROUNDS {
                fill_helpers(row, step + 1, &rc);
            } else {
                let h1_0 = ns[0] * ns[0];
                let h2_0 = h1_0 * h1_0;
                let h3_0 = h2_0 * h1_0;
                row[COL_H1   + 0] = h1_0;
                row[COL_H2   + 0] = h2_0;
                row[COL_H3   + 0] = h3_0;
                row[COL_SBOX + 0] = h3_0 * ns[0];
                for i in 1..T {
                    row[COL_H1   + i] = Felt::ZERO;
                    row[COL_H2   + i] = Felt::ZERO;
                    row[COL_H3   + i] = Felt::ZERO;
                    row[COL_SBOX + i] = ns[i];
                }
            }
        },
    );
    trace
}

#[derive(Clone)]
pub struct PoseidonPub {
    pub initial: [Felt; T],
    pub output:  [Felt; T],
}

impl PoseidonPub {
    pub fn from_parts(x: [Felt; 4], hx: [Felt; 4], output_cap: [Felt; 4]) -> Self {
        let initial = std::array::from_fn(|i| if i < 4 { x[i] } else { Felt::ZERO });
        let output  = std::array::from_fn(|i| if i < 4 { hx[i] } else { output_cap[i - 4] });
        Self { initial, output }
    }
    pub fn x(&self)  -> [Felt; 4] { std::array::from_fn(|i| self.initial[i]) }
    pub fn hx(&self) -> [Felt; 4] { std::array::from_fn(|i| self.output[i]) }
}

impl ToElements<Felt> for PoseidonPub {
    fn to_elements(&self) -> Vec<Felt> {
        self.initial.iter().chain(self.output.iter()).copied().collect()
    }
}

pub struct PoseidonAir {
    ctx:    AirContext<Felt>,
    inputs: PoseidonPub,
    mds:    [[Felt; T]; T],
}

impl Air for PoseidonAir {
    type BaseField    = Felt;
    type PublicInputs = PoseidonPub;

    fn new(info: TraceInfo, pub_in: PoseidonPub, opts: ProofOptions) -> Self {
        assert_eq!(WIDTH, info.width(), "Trace width must be {WIDTH}");
        let mut degrees: Vec<TransitionConstraintDegree> = Vec::with_capacity(N_CONSTRAINTS);
        for _ in 0..4  { degrees.push(TransitionConstraintDegree::new(2)); }
        for _ in 1..T {
            for _ in 0..4 { degrees.push(TransitionConstraintDegree::new(3)); }
            degrees.push(   TransitionConstraintDegree::new(2));
        }
        for _ in 0..T  { degrees.push(TransitionConstraintDegree::new(1)); }
        debug_assert_eq!(degrees.len(), N_CONSTRAINTS);
        PoseidonAir {
            ctx:    AirContext::new(info, degrees, N_ASSERTIONS, opts),
            inputs: pub_in,
            mds:    mds_matrix(),
        }
    }

    fn context(&self) -> &AirContext<Felt> { &self.ctx }

    fn get_periodic_column_values(&self) -> Vec<Vec<Felt>> {
        let rc = round_constants();
        let mut cols: Vec<Vec<Felt>> = Vec::new();
        let mut is_full = vec![Felt::ZERO; TRACE_LEN];
        for r in 0..N_ROUNDS { if is_full_round(r) { is_full[r] = Felt::ONE; } }
        cols.push(is_full);
        for i in 0..T {
            let mut col = vec![Felt::ZERO; TRACE_LEN];
            for r in 0..N_ROUNDS { col[r] = Felt::new(rc[r][i]); }
            cols.push(col);
        }
        cols
    }

    fn evaluate_transition<E: FieldElement + From<Felt>>(
        &self,
        frame: &EvaluationFrame<E>,
        periodic: &[E],
        result: &mut [E],
    ) {
        let cur  = frame.current();
        let next = frame.next();
        let is_full = periodic[0];
        let is_part = E::ONE - is_full;

        let s:    Vec<E> = (0..T).map(|i| cur[COL_STATE + i]).collect();
        let h1:   Vec<E> = (0..T).map(|i| cur[COL_H1    + i]).collect();
        let h2:   Vec<E> = (0..T).map(|i| cur[COL_H2    + i]).collect();
        let h3:   Vec<E> = (0..T).map(|i| cur[COL_H3    + i]).collect();
        let sbox: Vec<E> = (0..T).map(|i| cur[COL_SBOX  + i]).collect();
        let rc:   Vec<E> = (0..T).map(|i| periodic[1 + i]).collect();
        let pre:  Vec<E> = (0..T).map(|i| s[i] + rc[i]).collect();
        let mut c = 0usize;

        result[c] = h1[0]   - pre[0]  * pre[0];  c += 1;
        result[c] = h2[0]   - h1[0]   * h1[0];   c += 1;
        result[c] = h3[0]   - h2[0]   * h1[0];   c += 1;
        result[c] = sbox[0] - h3[0]   * pre[0];  c += 1;

        for i in 1..T {
            result[c] = is_full * (h1[i]   - pre[i]  * pre[i]);  c += 1;
            result[c] = is_full * (h2[i]   - h1[i]   * h1[i]);   c += 1;
            result[c] = is_full * (h3[i]   - h2[i]   * h1[i]);   c += 1;
            result[c] = is_full * (sbox[i] - h3[i]   * pre[i]);  c += 1;
            result[c] = is_part * (sbox[i] - pre[i]);             c += 1;
        }

        for j in 0..T {
            let expected: E = (0..T)
                .map(|i| E::from(self.mds[j][i]) * sbox[i])
                .fold(E::ZERO, |acc, v| acc + v);
            result[c] = next[COL_STATE + j] - expected;
            c += 1;
        }
        debug_assert_eq!(c, N_CONSTRAINTS);
    }

    fn get_assertions(&self) -> Vec<Assertion<Felt>> {
        let mut a: Vec<Assertion<Felt>> = Vec::new();
        for i in 0..T {
            a.push(Assertion::single(COL_STATE + i, 0,        self.inputs.initial[i]));
            a.push(Assertion::single(COL_STATE + i, N_ROUNDS, self.inputs.output[i]));
        }
        debug_assert_eq!(a.len(), N_ASSERTIONS);
        a
    }
}

pub fn compute_output(x: [Felt; 4]) -> [Felt; T] {
    let mut state: [Felt; T] = std::array::from_fn(|i| if i < 4 { x[i] } else { Felt::ZERO });
    permute(&mut state);
    state
}

pub fn validate_trace(trace: &TraceTable<Felt>) -> bool {
    let mds = mds_matrix();
    let rc  = round_constants();
    let mut is_full_col = vec![Felt::ZERO; TRACE_LEN];
    for r in 0..N_ROUNDS { if is_full_round(r) { is_full_col[r] = Felt::ONE; } }
    let mut rc_cols: Vec<Vec<Felt>> = (0..T).map(|_| vec![Felt::ZERO; TRACE_LEN]).collect();
    for i in 0..T { for r in 0..N_ROUNDS { rc_cols[i][r] = Felt::new(rc[r][i]); } }

    let mut ok = true;
    for step in 0..TRACE_LEN - 1 {
        let cur:  Vec<Felt> = (0..WIDTH).map(|i| trace.get(i, step    )).collect();
        let next: Vec<Felt> = (0..WIDTH).map(|i| trace.get(i, step + 1)).collect();
        let is_full = is_full_col[step];
        let is_part = Felt::ONE - is_full;
        let s:    Vec<Felt> = (0..T).map(|i| cur[COL_STATE + i]).collect();
        let h1:   Vec<Felt> = (0..T).map(|i| cur[COL_H1    + i]).collect();
        let h2:   Vec<Felt> = (0..T).map(|i| cur[COL_H2    + i]).collect();
        let h3:   Vec<Felt> = (0..T).map(|i| cur[COL_H3    + i]).collect();
        let sbox: Vec<Felt> = (0..T).map(|i| cur[COL_SBOX  + i]).collect();
        let rc_p: Vec<Felt> = (0..T).map(|i| rc_cols[i][step]).collect();
        let pre:  Vec<Felt> = (0..T).map(|i| s[i] + rc_p[i]).collect();
        let mut c = 0usize;
        macro_rules! chk { ($v:expr) => {{ let v: Felt = $v;
            if v != Felt::ZERO { eprintln!("  C{c}@step{step}={}", v.as_int()); ok=false; }
            c += 1; }}; }
        chk!(h1[0]   - pre[0]  * pre[0]);
        chk!(h2[0]   - h1[0]   * h1[0]);
        chk!(h3[0]   - h2[0]   * h1[0]);
        chk!(sbox[0] - h3[0]   * pre[0]);
        for i in 1..T {
            chk!(is_full * (h1[i]   - pre[i]  * pre[i]));
            chk!(is_full * (h2[i]   - h1[i]   * h1[i]));
            chk!(is_full * (h3[i]   - h2[i]   * h1[i]));
            chk!(is_full * (sbox[i] - h3[i]   * pre[i]));
            chk!(is_part * (sbox[i] - pre[i]));
        }
        for j in 0..T {
            let exp: Felt = (0..T).map(|i| mds[j][i]*sbox[i]).fold(Felt::ZERO,|a,b|a+b);
            chk!(next[COL_STATE + j] - exp);
        }
    }
    ok
}

pub struct PoseidonProver { opts: ProofOptions }
impl PoseidonProver { pub fn new(opts: ProofOptions) -> Self { Self { opts } } }

pub type PoseidonProofHasher = Blake3_256<Felt>;
pub type PoseidonProofVC     = BlakeMerkle<Blake3_256<Felt>>;
pub type PoseidonProofCoin   = BlakeRandomCoin<Blake3_256<Felt>>;

impl Prover for PoseidonProver {
    type BaseField  = Felt;
    type Air        = PoseidonAir;
    type Trace      = TraceTable<Felt>;
    type HashFn     = Blake3_256<Felt>;
    type VC         = BlakeMerkle<Blake3_256<Felt>>;
    type RandomCoin = BlakeRandomCoin<Blake3_256<Felt>>;
    type TraceLde<E: FieldElement<BaseField = Felt>> =
        DefaultTraceLde<E, Blake3_256<Felt>, BlakeMerkle<Blake3_256<Felt>>>;
    type ConstraintCommitment<E: FieldElement<BaseField = Felt>> =
        DefaultConstraintCommitment<E, Blake3_256<Felt>, BlakeMerkle<Blake3_256<Felt>>>;
    type ConstraintEvaluator<'a, E: FieldElement<BaseField = Felt>> =
        DefaultConstraintEvaluator<'a, Self::Air, E>;

    fn get_pub_inputs(&self, trace: &Self::Trace) -> PoseidonPub {
        PoseidonPub {
            initial: std::array::from_fn(|i| trace.get(COL_STATE + i, 0)),
            output:  std::array::from_fn(|i| trace.get(COL_STATE + i, N_ROUNDS)),
        }
    }
    fn options(&self) -> &ProofOptions { &self.opts }

    fn new_trace_lde<E: FieldElement<BaseField = Felt>>(
        &self, info: &TraceInfo, main: &ColMatrix<Felt>,
        domain: &StarkDomain<Felt>, part: PartitionOptions,
    ) -> (Self::TraceLde<E>, TracePolyTable<E>) {
        DefaultTraceLde::new(info, main, domain, part)
    }
    fn build_constraint_commitment<E: FieldElement<BaseField = Felt>>(
        &self, poly: CompositionPolyTrace<E>, n: usize,
        domain: &StarkDomain<Felt>, part: PartitionOptions,
    ) -> (Self::ConstraintCommitment<E>, CompositionPoly<E>) {
        DefaultConstraintCommitment::new(poly, n, domain, part)
    }
    fn new_evaluator<'a, E: FieldElement<BaseField = Felt>>(
        &self, air: &'a Self::Air,
        aux: Option<AuxRandElements<E>>,
        coeff: ConstraintCompositionCoefficients<E>,
    ) -> Self::ConstraintEvaluator<'a, E> {
        DefaultConstraintEvaluator::new(air, aux, coeff)
    }
}
