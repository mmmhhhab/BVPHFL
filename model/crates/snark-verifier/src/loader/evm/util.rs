use crate::{
    cost::Cost,
    util::{arithmetic::PrimeField, Itertools},
};
use std::{
    io::{self, Write},
    iter,
    process::{Command, Stdio},
};

pub use executor::deploy_and_call;
pub use revm::primitives::ruint::aliases::{B160 as Address, B256, U256, U512};

pub(crate) mod executor;

fn repr_to_le_bytes32<F: PrimeField>(repr: F::Repr) -> [u8; 32]
where
    F::Repr: AsRef<[u8]>,
{
    let bytes = repr.as_ref();
    assert_eq!(
        bytes.len(),
        32,
        "EVM loader expects 32-byte field repr"
    );
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    out
}

fn bytes32_to_repr<F: PrimeField>(bytes: [u8; 32]) -> F::Repr
where
    F::Repr: Default + AsMut<[u8]>,
{
    let mut repr = F::Repr::default();
    let dst = repr.as_mut();
    assert_eq!(
        dst.len(),
        32,
        "EVM loader expects 32-byte field repr"
    );
    dst.copy_from_slice(&bytes);
    repr
}

/// Memory chunk in EVM.
#[derive(Debug)]
pub struct MemoryChunk {
    ptr: usize,
    len: usize,
}

impl MemoryChunk {
    pub(crate) fn new(ptr: usize) -> Self {
        Self { ptr, len: 0 }
    }

    pub(crate) fn ptr(&self) -> usize {
        self.ptr
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn end(&self) -> usize {
        self.ptr + self.len
    }

    pub(crate) fn reset(&mut self, ptr: usize) {
        self.ptr = ptr;
        self.len = 0;
    }

    pub(crate) fn extend(&mut self, size: usize) {
        self.len += size;
    }
}

/// Convert a [`PrimeField`] into a [`U256`].
/// Assuming fields that implement traits in crate `ff` always have
/// little-endian representation.
pub fn fe_to_u256<F>(f: F) -> U256
where
    F: PrimeField,
    F::Repr: AsRef<[u8]>,
{
    U256::from_le_bytes(repr_to_le_bytes32::<F>(f.to_repr()))
}

/// Convert a [`U256`] into a [`PrimeField`].
pub fn u256_to_fe<F>(value: U256) -> F
where
    F: PrimeField,
    F::Repr: Default + AsMut<[u8]>,
{
    let value = value % modulus::<F>();
    Option::<F>::from(F::from_repr(bytes32_to_repr::<F>(value.to_le_bytes::<32>())))
        .expect("u256_to_fe: reduced value should be a valid field element")
}

/// Returns modulus of [`PrimeField`] as [`U256`].
pub fn modulus<F>() -> U256
where
    F: PrimeField,
    F::Repr: AsRef<[u8]>,
{
    U256::from_le_bytes(repr_to_le_bytes32::<F>((-F::ONE).to_repr())) + U256::from(1)
}

/// Encode instances and proof into calldata.
pub fn encode_calldata<F>(instances: &[Vec<F>], proof: &[u8]) -> Vec<u8>
where
    F: PrimeField,
    F::Repr: AsRef<[u8]>,
{
    iter::empty()
        .chain(
            instances
                .iter()
                .flatten()
                .flat_map(|value| {
                    repr_to_le_bytes32::<F>(value.to_repr())
                        .into_iter()
                        .rev()
                        .collect_vec()
                }),
        )
        .chain(proof.iter().cloned())
        .collect()
}

/// Estimate gas cost with given [`Cost`].
pub fn estimate_gas(cost: Cost) -> usize {
    let proof_size = cost.num_commitment * 64 + (cost.num_evaluation + cost.num_instance) * 32;

    let intrinsic_cost = 21000;
    let calldata_cost = (proof_size as f64 * 15.25).ceil() as usize;
    let ec_operation_cost = (45100 + cost.num_pairing * 34000) + (cost.num_msm - 2) * 6350;

    intrinsic_cost + calldata_cost + ec_operation_cost
}

/// Compile given Solidity `code` into deployment bytecode.
pub fn compile_solidity(code: &str) -> Vec<u8> {
    let solc = std::env::var("SNARK_VERIFIER_SOLC").unwrap_or_else(|_| "solc".to_string());
    let mut cmd = match Command::new(&solc)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .arg("--bin")
        .arg("-")
        .spawn()
    {
        Ok(cmd) => cmd,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            panic!("Solidity compiler not found: tried `{solc}` (set SNARK_VERIFIER_SOLC to override)");
        }
        Err(err) => {
            panic!("Failed to spawn Solidity compiler `{solc}`:\n{err}");
        }
    };

    cmd.stdin
        .take()
        .unwrap()
        .write_all(code.as_bytes())
        .unwrap();
    let output = cmd.wait_with_output().unwrap();
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "Solidity compilation failed (compiler `{}`)\n--- stdout ---\n{}\n--- stderr ---\n{}\n",
            solc, stdout, stderr
        );
    }

    let tokens = split_by_ascii_whitespace(&output.stdout);
    let hex_token = tokens
        .into_iter()
        .rev()
        .find(|tok| tok.iter().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| {
            let stdout = String::from_utf8_lossy(&output.stdout);
            panic!("Unexpected solc output (no hex bytecode found)\n--- stdout ---\n{stdout}\n");
        });
    hex::decode(hex_token).unwrap_or_else(|err| {
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!(
            "Failed to decode solc bytecode hex: {err}\n--- stdout ---\n{stdout}\n"
        )
    })
}

fn split_by_ascii_whitespace(bytes: &[u8]) -> Vec<&[u8]> {
    let mut split = Vec::new();
    let mut start = None;
    for (idx, byte) in bytes.iter().enumerate() {
        if byte.is_ascii_whitespace() {
            if let Some(start) = start.take() {
                split.push(&bytes[start..idx]);
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    split
}
