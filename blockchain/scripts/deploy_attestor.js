const hre = require("hardhat");

async function main() {
  const { ethers } = hre;
  const signerAddr = process.env.VERIFIER_SIGNER;
  if (!signerAddr) {
    throw new Error("missing env VERIFIER_SIGNER=0x... (verifier signer address)");
  }

  const [deployer] = await ethers.getSigners();
  console.log(`deployer=${await deployer.getAddress()}`);
  console.log(`verifierSigner=${signerAddr}`);

  const Factory = await ethers.getContractFactory("ProxyZKProofAttestor", deployer);
  const c = await Factory.deploy(signerAddr);
  await c.waitForDeployment();
  console.log(`ProxyZKProofAttestor=${await c.getAddress()}`);
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
