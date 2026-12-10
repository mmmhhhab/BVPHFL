const hre = require("hardhat");

function getArg(name, defaultValue = "") {
  const idx = process.argv.indexOf(name);
  if (idx === -1) return defaultValue;
  const val = process.argv[idx + 1];
  if (!val || val.startsWith("--")) return defaultValue;
  return val;
}

function getArgOrEnv(name, envName, defaultValue = "") {
  const fromArg = getArg(name, "");
  if (fromArg) return fromArg;
  const fromEnv = process.env[envName] || "";
  if (fromEnv) return fromEnv;
  return defaultValue;
}

async function main() {
  const { ethers } = hre;

  const address =
    getArgOrEnv("--address", "FL_MAILBOX_ADDRESS", "") ||
    process.env.MAILBOX_ADDRESS ||
    "";
  if (!address) {
    throw new Error("missing --address (or FL_MAILBOX_ADDRESS env)");
  }

  const roundRaw = getArgOrEnv("--round", "FL_ROUND_ID", "0");
  const fromRaw = getArgOrEnv("--from", "FL_FROM_ID", "0");
  const toRaw = getArgOrEnv("--to", "FL_TO_ID", "0");
  const digest = getArgOrEnv("--digest", "FL_DIGEST", "");
  const uri = getArgOrEnv("--uri", "FL_URI", "");

  if (!/^0x[0-9a-fA-F]{64}$/.test(digest)) {
    throw new Error(`invalid --digest bytes32: ${digest}`);
  }

  const roundId = BigInt(roundRaw);
  const fromId = BigInt(fromRaw);
  const toId = BigInt(toRaw);

  const [sender] = await ethers.getSigners();
  const senderAddr = await sender.getAddress();
  const mailbox = await ethers.getContractAt("FLMailbox", address, sender);

  const tx = await mailbox.postUpdate(roundId, fromId, toId, digest, uri);
  const receipt = await tx.wait();
  const gasUsed = receipt.gasUsed ?? 0n;
  const gasPrice =
    receipt.gasPrice ?? receipt.effectiveGasPrice ?? tx.gasPrice ?? 0n;
  const feeWei = gasUsed * gasPrice;

  console.log(
    JSON.stringify(
      {
        status: "ok",
        sender: senderAddr,
        mailbox: address,
        txHash: tx.hash,
        blockNumber: Number(receipt.blockNumber || 0),
        round: roundRaw,
        from: fromRaw,
        to: toRaw,
        digest,
        uri,
        gasUsed: gasUsed.toString(),
        gasPriceWei: gasPrice.toString(),
        feeWei: feeWei.toString(),
        feeEth: ethers.formatEther(feeWei),
      },
      null,
      2
    )
  );
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
