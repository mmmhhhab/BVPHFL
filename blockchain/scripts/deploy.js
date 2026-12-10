const hre = require("hardhat");
const fs = require("fs");
const path = require("path");

async function main() {
  const FLMailbox = await hre.ethers.getContractFactory("FLMailbox");
  const mailbox = await FLMailbox.deploy();
  const deployTx = mailbox.deploymentTransaction();
  let deployReceipt = null;
  if (deployTx) {
    deployReceipt = await deployTx.wait();
  }
  await mailbox.waitForDeployment();
  const address = await mailbox.getAddress();

  const gasUsed = deployReceipt?.gasUsed ?? 0n;
  const gasPrice =
    deployReceipt?.gasPrice ??
    deployReceipt?.effectiveGasPrice ??
    deployTx?.gasPrice ??
    0n;
  const feeWei = gasUsed * gasPrice;

  console.log(
    JSON.stringify(
      {
        status: "ok",
        address,
        txHash: deployTx?.hash || "",
        blockNumber: Number(deployReceipt?.blockNumber || 0),
        gasUsed: gasUsed.toString(),
        gasPriceWei: gasPrice.toString(),
        feeWei: feeWei.toString(),
        feeEth: hre.ethers.formatEther(feeWei),
      },
      null,
      2
    )
  );

  const outDir = path.join(__dirname, "..", "deployments");
  fs.mkdirSync(outDir, { recursive: true });
  const network = hre.network.name;
  fs.writeFileSync(
    path.join(outDir, `${network}.json`),
    JSON.stringify({ network, address, ts: Date.now() }, null, 2)
  );
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
