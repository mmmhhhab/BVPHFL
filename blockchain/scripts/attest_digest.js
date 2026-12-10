const fs = require("fs");
const path = require("path");
const hre = require("hardhat");

async function main() {
  const { ethers } = hre;
  const contractAddr = process.env.ATTEST_CONTRACT;
  const attestPath =
    process.env.ATTEST_JSON || path.join(__dirname, "..", "contracts", "attestation.json");
  const uriOverride = process.env.ATTEST_URI;

  if (!contractAddr) throw new Error("missing env ATTEST_CONTRACT=0x...");
  const raw = fs.readFileSync(attestPath, "utf8");
  const att = JSON.parse(raw);

  const digest = att.digest_sha256_bytes32;
  const sig = att.signature_hex;
  if (!digest || !sig) throw new Error("attestation.json 缺少 digest/signature");

  const uri = uriOverride ?? att.uri ?? "";
  const signatureBytes = "0x" + sig.replace(/^0x/i, "");

  const [sender] = await ethers.getSigners();
  console.log(`sender=${await sender.getAddress()}`);
  console.log(`contract=${contractAddr}`);
  console.log(`digest=${digest}`);
  console.log(`uri=${uri}`);

  const c = await ethers.getContractAt("ProxyZKProofAttestor", contractAddr, sender);
  const tx = await c.attestDigest(digest, signatureBytes, uri);
  const receipt = await tx.wait();
  console.log(`tx=${tx.hash} status=${receipt.status}`);
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
