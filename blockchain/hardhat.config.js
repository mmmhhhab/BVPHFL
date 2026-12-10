require("@nomicfoundation/hardhat-toolbox");
require("dotenv").config();

const { RPC_URL, PRIVATE_KEY, ETHERSCAN_API_KEY } = process.env;
const SAFE_HALO2_VERIFIER = process.env.HALO2_EVM_SAFE_VERIFIER === "1";

const solidityConfig = SAFE_HALO2_VERIFIER
  ? "0.8.26"
  : {
      version: "0.8.20",
      settings: {
        optimizer: {
          enabled: true,
          runs: 1,
        },
        viaIR: true,
        metadata: {
          bytecodeHash: "none",
        },
      },
    };

/** @type import('hardhat/config').HardhatUserConfig */
module.exports = {
  solidity: solidityConfig,
  defaultNetwork: "hardhat",
  networks: {
    hardhat: SAFE_HALO2_VERIFIER
      ? {
          allowUnlimitedContractSize: true,
          blockGasLimit: 1_000_000_000,
        }
      : {},
    localhost: { url: "http://127.0.0.1:8545" },
    anvil: { url: RPC_URL || "http://127.0.0.1:8545", accounts: PRIVATE_KEY ? [PRIVATE_KEY] : undefined },
    sepolia: { url: RPC_URL, accounts: PRIVATE_KEY ? [PRIVATE_KEY] : undefined },
  },
  etherscan: {
    apiKey: ETHERSCAN_API_KEY || "",
  },
};
// hardhat.config.js
