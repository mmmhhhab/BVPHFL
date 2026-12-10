use revm::{
    primitives::{CreateScheme, ExecutionResult, Output, TransactTo, TxEnv},
    InMemoryDB, EVM,
};

fn decode_revert_output(output: &[u8]) -> String {
    // ABI: Error(string)
    const ERROR_SELECTOR: [u8; 4] = [0x08, 0xc3, 0x79, 0xa0];
    // ABI: Panic(uint256)
    const PANIC_SELECTOR: [u8; 4] = [0x4e, 0x48, 0x7b, 0x71];

    if output.len() == 32 {
        let mut be = [0u8; 32];
        be.copy_from_slice(output);
        // Print as u256-ish hex; this is used by `SNARK_VERIFIER_EVM_DEBUG_REVERT`.
        return format!("failure_code=0x{}", hex::encode(be));
    }

    if output.starts_with(&ERROR_SELECTOR) {
        // Standard ABI encoding:
        // 0x00..0x03 selector
        // 0x04..0x23 offset
        // 0x24..0x43 len
        // 0x44.. string bytes
        if output.len() >= 4 + 32 + 32 {
            let len = {
                let mut len_be = [0u8; 32];
                len_be.copy_from_slice(&output[4 + 32..4 + 64]);
                // take last 8 bytes for usize
                u64::from_be_bytes(len_be[24..32].try_into().unwrap()) as usize
            };
            let start: usize = 4 + 64;
            let end = start.saturating_add(len).min(output.len());
            if start <= end {
                if let Ok(s) = std::str::from_utf8(&output[start..end]) {
                    return format!("revert_reason={s:?}");
                }
            }
        }
        return "revert_reason=<malformed Error(string)>".to_string();
    }

    if output.starts_with(&PANIC_SELECTOR) {
        if output.len() >= 4 + 32 {
            let mut code_be = [0u8; 32];
            code_be.copy_from_slice(&output[4..4 + 32]);
            return format!("panic_code=0x{}", hex::encode(code_be));
        }
        return "panic_code=<malformed>".to_string();
    }

    format!("revert_data=0x{}", hex::encode(output))
}

/// Deploy contract and then call with calldata.
/// Returns gas_used of call to deployed contract if both transactions are successful.
pub fn deploy_and_call(deployment_code: Vec<u8>, calldata: Vec<u8>) -> Result<u64, String> {
    let mut evm = EVM {
        env: Default::default(),
        db: Some(InMemoryDB::default()),
    };

    evm.env.tx = TxEnv {
        gas_limit: u64::MAX,
        transact_to: TransactTo::Create(CreateScheme::Create),
        data: deployment_code.into(),
        ..Default::default()
    };

    let result = evm.transact_commit().unwrap();
    let contract = match result {
        ExecutionResult::Success {
            output: Output::Create(_, Some(contract)),
            ..
        } => contract,
        ExecutionResult::Revert { gas_used, output } => {
            return Err(format!(
                "Contract deployment transaction reverts with gas_used {gas_used} and output {:#x} ({})",
                output,
                decode_revert_output(output.as_ref())
            ))
        }
        ExecutionResult::Halt { reason, gas_used } => return Err(format!(
                "Contract deployment transaction halts unexpectedly with gas_used {gas_used} and reason {:?}",
                reason
            )),
        _ => unreachable!(),
    };

    evm.env.tx = TxEnv {
        gas_limit: u64::MAX,
        transact_to: TransactTo::Call(contract),
        data: calldata.into(),
        ..Default::default()
    };

    let result = evm.transact_commit().unwrap();
    match result {
        ExecutionResult::Success { gas_used, .. } => Ok(gas_used),
        ExecutionResult::Revert { gas_used, output } => Err(format!(
            "Contract call transaction reverts with gas_used {gas_used} and output {:#x} ({})",
            output,
            decode_revert_output(output.as_ref())
        )),
        ExecutionResult::Halt { reason, gas_used } => Err(format!(
            "Contract call transaction halts unexpectedly with gas_used {gas_used} and reason {:?}",
            reason
        )),
    }
}
