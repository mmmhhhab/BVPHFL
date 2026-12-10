// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title ProxyZKProofAttestor
 * @notice Minimal on-chain “verification” (attestation) for ProxyZK artifacts.
 *
 * This contract does NOT verify Halo2 proofs on-chain.
 * Instead, it verifies an ECDSA signature from an authorized signer over:
 *   msgHash = keccak256("PROXYZK:" || sha256(file_bytes))
 *
 * If you need true SNARK on-chain verification, you must generate a Halo2 EVM verifier
 * (snark-verifier style) and verify the proof inside EVM.
 */
contract ProxyZKProofAttestor {
    address public owner;
    address public verifierSigner;

    // digest_sha256 -> (attested?, uri)
    mapping(bytes32 => bool) public attested;
    mapping(bytes32 => string) public uriOf;

    event SignerUpdated(address indexed oldSigner, address indexed newSigner);
    event Attested(bytes32 indexed digestSha256, address indexed signer, bytes32 msgHash, string uri);

    modifier onlyOwner() {
        require(msg.sender == owner, "onlyOwner");
        _;
    }

    constructor(address signer) {
        owner = msg.sender;
        verifierSigner = signer;
    }

    function setVerifierSigner(address signer) external onlyOwner {
        address old = verifierSigner;
        verifierSigner = signer;
        emit SignerUpdated(old, signer);
    }

    /// @param digestSha256 sha256(file_bytes)
    /// @param signature 65-byte: r(32) || s(32) || v(1) where v is 27 or 28
    /// @param uri Off-chain location (IPFS/http/local path)
    function attestDigest(bytes32 digestSha256, bytes calldata signature, string calldata uri) external {
        require(!attested[digestSha256], "already attested");
        require(signature.length == 65, "invalid signature length");

        bytes32 msgHash = keccak256(abi.encodePacked("PROXYZK:", digestSha256));

        bytes32 r;
        bytes32 s;
        uint8 v;
        // solhint-disable-next-line no-inline-assembly
        assembly {
            r := calldataload(signature.offset)
            s := calldataload(add(signature.offset, 32))
            v := byte(0, calldataload(add(signature.offset, 64)))
        }
        require(v == 27 || v == 28, "invalid v");

        address recovered = ecrecover(msgHash, v, r, s);
        require(recovered != address(0), "ecrecover failed");
        require(recovered == verifierSigner, "bad signer");

        attested[digestSha256] = true;
        uriOf[digestSha256] = uri;
        emit Attested(digestSha256, recovered, msgHash, uri);
    }
}

