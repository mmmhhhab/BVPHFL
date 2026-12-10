use halo2curves::bn256::Fr as Fp;
use once_cell::sync::Lazy;
use poseidon::Spec;

pub const POSEIDON_T: usize = 5;
pub const POSEIDON_RATE: usize = 4;
pub const POSEIDON_R_F: usize = 8;
pub const POSEIDON_R_P: usize = 60;

#[derive(Clone, Copy, Debug)]
pub enum PoseidonDomain {
    WitnessHash,
    MetadataHash,
    ProofLeafHash,
    AggregationNodeHash,
    TrainingStepHash,
    TrainingRoundHash,
    DpNoiseHash,
    DpAccountantHash,
}

impl PoseidonDomain {
    pub fn as_field(self) -> Fp {
        match self {
            Self::WitnessHash => Fp::from(0x1001),
            Self::MetadataHash => Fp::from(0x1002),
            Self::ProofLeafHash => Fp::from(0x1003),
            Self::AggregationNodeHash => Fp::from(0x1004),
            Self::TrainingStepHash => Fp::from(0x1005),
            Self::TrainingRoundHash => Fp::from(0x1006),
            Self::DpNoiseHash => Fp::from(0x1007),
            Self::DpAccountantHash => Fp::from(0x1008),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PoseidonRound {
    pub constants: [Fp; POSEIDON_T],
    pub matrix: [[Fp; POSEIDON_T]; POSEIDON_T],
    pub partial_round: bool,
}

#[derive(Clone, Debug)]
pub struct PoseidonRoundPlan {
    pub start_constants: [Fp; POSEIDON_T],
    pub rounds: Vec<PoseidonRound>,
}

pub static POSEIDON_SPEC: Lazy<Spec<Fp, POSEIDON_T, POSEIDON_RATE>> =
    Lazy::new(|| Spec::new(POSEIDON_R_F, POSEIDON_R_P));

pub static POSEIDON_ROUND_PLAN: Lazy<PoseidonRoundPlan> = Lazy::new(build_round_plan);

pub fn poseidon_round_plan() -> &'static PoseidonRoundPlan {
    &POSEIDON_ROUND_PLAN
}

pub fn poseidon_default_capacity() -> Fp {
    Fp::from(1u64 << 32) * Fp::from(1u64 << 32)
}

fn build_round_plan() -> PoseidonRoundPlan {
    let spec = &*POSEIDON_SPEC;
    let r_f_half = spec.r_f() / 2;
    let constants = spec.constants();
    let matrices = spec.mds_matrices();

    let mut rounds = Vec::<PoseidonRound>::new();

    // first half full rounds (skip start[0], which is pre-added)
    for round_constants in constants.start().iter().skip(1).take(r_f_half - 1) {
        rounds.push(PoseidonRound {
            constants: *round_constants,
            matrix: matrices.mds().rows(),
            partial_round: false,
        });
    }
    // transition full round with pre-sparse matrix
    rounds.push(PoseidonRound {
        constants: *constants
            .start()
            .last()
            .expect("poseidon start constants should not be empty"),
        matrix: matrices.pre_sparse_mds().rows(),
        partial_round: false,
    });

    // partial rounds with sparse matrices
    for (constant, sparse) in constants
        .partial()
        .iter()
        .zip(matrices.sparse_matrices().iter())
    {
        rounds.push(PoseidonRound {
            constants: [*constant, Fp::zero(), Fp::zero(), Fp::zero(), Fp::zero()],
            matrix: sparse_to_dense(sparse.row(), sparse.col_hat()),
            partial_round: true,
        });
    }

    // second half full rounds with end constants
    for round_constants in constants.end().iter() {
        rounds.push(PoseidonRound {
            constants: *round_constants,
            matrix: matrices.mds().rows(),
            partial_round: false,
        });
    }

    // final full round: no extra constants, only S-Box + mds
    rounds.push(PoseidonRound {
        constants: [Fp::zero(); POSEIDON_T],
        matrix: matrices.mds().rows(),
        partial_round: false,
    });

    PoseidonRoundPlan {
        start_constants: constants.start()[0],
        rounds,
    }
}

fn sparse_to_dense(
    row: &[Fp; POSEIDON_T],
    col_hat: &[Fp; POSEIDON_RATE],
) -> [[Fp; POSEIDON_T]; POSEIDON_T] {
    let mut matrix = [[Fp::zero(); POSEIDON_T]; POSEIDON_T];
    matrix[0] = *row;
    for i in 1..POSEIDON_T {
        matrix[i][0] = col_hat[i - 1];
        matrix[i][i] = Fp::one();
    }
    matrix
}
