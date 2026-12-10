const fs = require("fs");
const path = require("path");

function getArg(name, defaultValue) {
  const idx = process.argv.indexOf(name);
  if (idx === -1) return defaultValue;
  const val = process.argv[idx + 1];
  if (!val || val.startsWith("--")) return defaultValue;
  return val;
}

function getEnvOrArg(name, envKey, defaultValue) {
  const argVal = getArg(name, undefined);
  if (argVal !== undefined) return argVal;
  const envVal = process.env[envKey];
  return envVal && String(envVal).trim() ? String(envVal).trim() : defaultValue;
}

async function main() {
  require("dotenv").config({ path: path.join(__dirname, "..", ".env") });
  const { ethers } = require("ethers");

  const repoRoot = path.resolve(__dirname, "..", "..");
  const bundlePath = getEnvOrArg("--bundle", "ONCHAIN_BUNDLE_PATH", "");
  const bytecodeJsonPath = getEnvOrArg(
    "--bytecode-json",
    "ONCHAIN_BYTECODE_JSON",
    ""
  );
  const outJsonPath = getEnvOrArg("--out-json", "ONCHAIN_VERIFY_RESULT_JSON", "");
  const verifyMode = getEnvOrArg("--mode", "ONCHAIN_VERIFY_MODE", "both");
  const gasLimit = BigInt(
    getEnvOrArg("--gas-limit", "ONCHAIN_VERIFY_GAS_LIMIT", "12000000")
  );
  const rpcUrl = process.env.RPC_URL;
  const privateKey = process.env.PRIVATE_KEY;

  if (!bundlePath || !bytecodeJsonPath) {
    throw new Error("需要同时提供 --bundle 和 --bytecode-json");
  }
  if (!rpcUrl || !privateKey) {
    throw new Error("blockchain/.env 缺少 RPC_URL 或 PRIVATE_KEY");
  }

  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
  const bytecodeInfo = JSON.parse(fs.readFileSync(bytecodeJsonPath, "utf8"));
  const bytecode = String(bytecodeInfo.bytecode || "").replace(/^0x/i, "");
  if (!bytecode) {
    throw new Error("bytecode_json 中缺少 bytecode");
  }
  const calldataHex = String(bundle.calldata_hex || "").replace(/^0x/i, "");
  if (!calldataHex) {
    throw new Error("bundle.calldata_hex 缺失");
  }

  const provider = new ethers.JsonRpcProvider(rpcUrl);
  const signer = new ethers.Wallet(privateKey, provider);
  const network = await provider.getNetwork();

  const deployStart = Date.now();
  const deployTx = await signer.sendTransaction({
    data: `0x${bytecode}`,
    gasLimit,
  });
  const deployReceipt = await deployTx.wait();
  const deployMs = Date.now() - deployStart;
  const addr = deployReceipt.contractAddress;
  if (!addr) {
    throw new Error("部署结果缺少 contractAddress");
  }

  const data = `0x${calldataHex}`;
  const callStart = Date.now();
  await provider.call({ to: addr, data, gasLimit });
  const staticCallMs = Date.now() - callStart;

  let txHash = null;
  let gasUsed = null;
  let effectiveGasPriceWei = null;
  let feeWei = null;
  let verifyTxMs = null;
  let status = 1;
  if (verifyMode !== "call") {
    const verifyStart = Date.now();
    const tx = await signer.sendTransaction({ to: addr, data, gasLimit });
    const receipt = await tx.wait();
    verifyTxMs = Date.now() - verifyStart;
    txHash = tx.hash;
    gasUsed = receipt.gasUsed?.toString?.() ?? null;
    effectiveGasPriceWei = (
      receipt.gasPrice ?? receipt.effectiveGasPrice ?? null
    )?.toString?.() ?? null;
    feeWei =
      receipt.gasUsed &&
      (receipt.gasPrice ?? receipt.effectiveGasPrice ?? null)
        ? (
            receipt.gasUsed *
            (receipt.gasPrice ?? receipt.effectiveGasPrice)
          ).toString()
        : null;
    status = Number(receipt.status);
    if (status !== 1) {
      throw new Error("链上验证交易失败（status != 1）");
    }
  }

  const deployGasUsed = deployReceipt.gasUsed?.toString?.() ?? null;
  const deployGasPrice = (
    deployReceipt.gasPrice ?? deployReceipt.effectiveGasPrice ?? null
  )?.toString?.() ?? null;
  const deployFeeWei =
    deployReceipt.gasUsed &&
    (deployReceipt.gasPrice ?? deployReceipt.effectiveGasPrice ?? null)
      ? (
          deployReceipt.gasUsed *
          (deployReceipt.gasPrice ?? deployReceipt.effectiveGasPrice)
        ).toString()
      : null;

  const result = {
    ok: true,
    bundle: path.resolve(repoRoot, bundlePath),
    bytecode_json: path.resolve(repoRoot, bytecodeJsonPath),
    verifier_address: addr,
    network_name: "sepolia",
    chain_id: Number(network.chainId),
    verify_mode: verifyMode,
    calldata_bytes: data.length > 2 ? (data.length - 2) / 2 : 0,
    deploy_gas_used: deployGasUsed,
    deploy_gas_price_wei: deployGasPrice,
    deploy_fee_wei: deployFeeWei,
    deploy_ms: deployMs,
    static_call_ms: staticCallMs,
    tx_hash: txHash,
    gas_used: gasUsed,
    effective_gas_price_wei: effectiveGasPriceWei,
    fee_wei: feeWei,
    verify_tx_ms: verifyTxMs,
    status,
  };

  if (outJsonPath) {
    fs.mkdirSync(path.dirname(outJsonPath), { recursive: true });
    fs.writeFileSync(outJsonPath, JSON.stringify(result, null, 2));
  }
  console.log(JSON.stringify(result, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
