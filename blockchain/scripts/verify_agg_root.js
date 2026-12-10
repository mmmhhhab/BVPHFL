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
  const hre = require("hardhat");
  const { ethers } = hre;
  const repoRoot = path.resolve(__dirname, "..", "..");

  const bundlePath = getEnvOrArg(
    "--bundle",
    "ONCHAIN_BUNDLE_PATH",
    path.join(__dirname, "..", "contracts", "onchain_bundle.json")
  );
  const outJsonPath = getEnvOrArg("--out-json", "ONCHAIN_VERIFY_RESULT_JSON", "");
  const verifyMode = getEnvOrArg("--mode", "ONCHAIN_VERIFY_MODE", "both");
  const gasLimit = BigInt(
    getEnvOrArg("--gas-limit", "ONCHAIN_VERIFY_GAS_LIMIT", "12000000")
  );
  const bundleRaw = fs.readFileSync(bundlePath, "utf8");
  const bundle = JSON.parse(bundleRaw);

  const verifierSolPathRaw = bundle.verifier_sol;
  if (!verifierSolPathRaw) {
    throw new Error("bundle.verifier_sol 缺失");
  }
  const verifierSolCandidates = [
    verifierSolPathRaw,
    path.resolve(process.cwd(), verifierSolPathRaw),
    path.resolve(path.dirname(bundlePath), verifierSolPathRaw),
    path.resolve(repoRoot, verifierSolPathRaw),
  ];
  const verifierSolPath = verifierSolCandidates.find((p) => fs.existsSync(p));
  if (!verifierSolPath) {
    throw new Error(
      `找不到 verifier_sol: ${verifierSolPathRaw} (tried: ${verifierSolCandidates.join(
        ", "
      )})`
    );
  }

  const contractsDir = path.join(__dirname, "..", "contracts");
  const dstSol = path.join(contractsDir, path.basename(verifierSolPath));
  if (path.resolve(verifierSolPath) !== path.resolve(dstSol)) {
    fs.copyFileSync(verifierSolPath, dstSol);
    console.log(`📄 已拷贝 verifier 合约到 contracts/: ${dstSol}`);
  }

  console.log("🔨 hardhat compile ...");
  await hre.run("compile");

  const contractName = bundle.contract_name || "Halo2Verifier";
  const [signer] = await ethers.getSigners();
  const network = await ethers.provider.getNetwork();

  console.log(`🚀 Deploy ${contractName} ...`);
  const deployStart = Date.now();
  const Factory = await ethers.getContractFactory(contractName, signer);
  const verifier = await Factory.deploy();
  const deployReceipt = await verifier.deploymentTransaction().wait();
  await verifier.waitForDeployment();
  const deployMs = Date.now() - deployStart;
  const addr = await verifier.getAddress();
  console.log(`✅ Deployed: ${addr}`);
  const deployGasUsed = deployReceipt?.gasUsed ?? null;
  const deployGasPrice =
    deployReceipt?.gasPrice ?? deployReceipt?.effectiveGasPrice ?? null;
  const deployFeeWei =
    deployGasUsed && deployGasPrice ? (deployGasUsed * deployGasPrice).toString() : null;

  const calldataHex = bundle.calldata_hex;
  if (!calldataHex) {
    throw new Error("bundle.calldata_hex 缺失");
  }
  const data = "0x" + calldataHex.replace(/^0x/i, "");

  console.log("📨 Static call verifier fallback ...");
  const callStart = Date.now();
  await ethers.provider.call({
    to: addr,
    data,
    gasLimit,
  });
  const staticCallMs = Date.now() - callStart;
  console.log("✅ 静态调用验证通过");

  let txHash = "";
  let gasUsed = "";
  let effectiveGasPriceWei = null;
  let feeWei = null;
  let status = 1;
  let verifyTxMs = null;
  if (verifyMode !== "call") {
    console.log("📨 Send verifier tx (expect no revert) ...");
    const verifyStart = Date.now();
    const tx = await signer.sendTransaction({
      to: addr,
      data,
      gasLimit,
    });
    const receipt = await tx.wait();
    verifyTxMs = Date.now() - verifyStart;
    txHash = tx.hash;
    gasUsed = receipt.gasUsed.toString();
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
    console.log(`⛽ gasUsed=${gasUsed} status=${status}`);

    if (receipt.status !== 1n && receipt.status !== 1) {
      throw new Error("链上验证交易失败（revert 或 status!=1）");
    }
  }

  const result = {
    ok: true,
    bundle: bundlePath,
    contract_name: contractName,
    verifier_address: addr,
    network_name: hre.network.name,
    chain_id: Number(network.chainId),
    verify_mode: verifyMode,
    calldata_bytes: (data.length - 2) / 2,
    deploy_gas_used: deployGasUsed?.toString?.() ?? null,
    deploy_gas_price_wei: deployGasPrice?.toString?.() ?? null,
    deploy_fee_wei: deployFeeWei,
    deploy_ms: deployMs,
    static_call_ms: staticCallMs,
    tx_hash: txHash || null,
    gas_used: gasUsed || null,
    effective_gas_price_wei: effectiveGasPriceWei,
    fee_wei: feeWei,
    verify_tx_ms: verifyTxMs,
    status,
  };
  if (outJsonPath) {
    fs.mkdirSync(path.dirname(outJsonPath), { recursive: true });
    fs.writeFileSync(outJsonPath, JSON.stringify(result, null, 2));
  }
  console.log("✅ 链上验证成功（未 revert）");
  console.log(JSON.stringify(result, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
