const fs = require("fs");
const path = require("path");
const hre = require("hardhat");

async function main() {
  const { ethers } = hre;
  const attestPath =
    process.env.ATTEST_JSON || path.join(__dirname, "..", "contracts", "attestation.json");
  const raw = fs.readFileSync(attestPath, "utf8");
  const att = JSON.parse(raw);

  const signerAddr = att.signer_address;
  const digest = att.digest_sha256_bytes32;
  const sig = att.signature_bytes || ("0x" + (att.signature_hex || "").replace(/^0x/i, ""));
  const uri = att.uri || "";
  if (!signerAddr || !digest || !sig) throw new Error("attestation.json 缺少 signer/digest/signature");

  const [sender] = await ethers.getSigners();
  console.log(`sender=${await sender.getAddress()}`);
  console.log(`verifierSigner=${signerAddr}`);

  const Factory = await ethers.getContractFactory("ProxyZKProofAttestor", sender);
  const c = await Factory.deploy(signerAddr);
  await c.waitForDeployment();
  const addr = await c.getAddress();
  console.log(`ProxyZKProofAttestor=${addr}`);

  const tx = await c.attestDigest(digest, sig, uri);
  const receipt = await tx.wait();
  console.log(`tx=${tx.hash} status=${receipt.status}`);

  const ok = await c.attested(digest);
  console.log(`attested=${ok}`);
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
