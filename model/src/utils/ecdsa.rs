use anyhow::{anyhow, Result};
use base64::{engine::general_purpose, Engine as _};
use k256::ecdsa::{
    signature::hazmat::{PrehashSigner, PrehashVerifier},
    RecoveryId, Signature, SigningKey, VerifyingKey,
};
use sha3::{Digest, Keccak256};

fn decode_bytes(input: &str, force_encoding: Option<&str>) -> Result<Vec<u8>> {
    match force_encoding.unwrap_or("") {
        "hex" => Ok(hex::decode(input)?),
        "base64" => Ok(general_purpose::STANDARD.decode(input)?),
        _ => {
            // auto-detect: try hex then base64
            if let Ok(b) = hex::decode(input) {
                return Ok(b);
            }
            if let Ok(b) = general_purpose::STANDARD.decode(input) {
                return Ok(b);
            }
            Err(anyhow!("invalid hex/base64 encoding"))
        }
    }
}

pub fn verify_secp256k1_prehash(
    msg_hash_enc: &str,
    sig_enc: &str,
    pubkey_enc: &str,
    encoding: Option<&str>,
) -> Result<bool> {
    let msg_hash = decode_bytes(msg_hash_enc, encoding)?;
    if msg_hash.len() != 32 {
        return Err(anyhow!("invalid msg-hash length: expect 32 bytes"));
    }

    let sig_bytes = decode_bytes(sig_enc, encoding)?;
    if sig_bytes.len() != 64 {
        return Err(anyhow!("invalid signature length: expect 64 bytes (r||s)"));
    }
    let sig = Signature::from_slice(&sig_bytes)
        .map_err(|_| anyhow!("invalid signature encoding: expect raw 64-byte r||s"))?;

    let pubkey_bytes = decode_bytes(pubkey_enc, encoding)?;
    if pubkey_bytes.len() != 64 {
        return Err(anyhow!("invalid pubkey length: expect 64 bytes (x||y)"));
    }
    let mut uncompressed = Vec::with_capacity(65);
    uncompressed.push(0x04);
    uncompressed.extend_from_slice(&pubkey_bytes);
    let vk = VerifyingKey::from_sec1_bytes(&uncompressed)?;

    vk.verify_prehash(&msg_hash, &sig)
        .map(|_| true)
        .map_err(|_| anyhow!("signature verification failed"))
}

pub fn keccak256(bytes: &[u8]) -> [u8; 32] {
    let digest = Keccak256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest[..32]);
    out
}

pub fn eth_address_from_pubkey_uncompressed(uncompressed_sec1: &[u8]) -> Result<[u8; 20]> {
    // sec1 uncompressed: 0x04 || X(32) || Y(32)
    if uncompressed_sec1.len() != 65 || uncompressed_sec1[0] != 0x04 {
        return Err(anyhow!(
            "invalid uncompressed secp256k1 pubkey: expect 65 bytes starting with 0x04"
        ));
    }
    let digest = Keccak256::digest(&uncompressed_sec1[1..]);
    let mut addr = [0u8; 20];
    addr.copy_from_slice(&digest[12..32]);
    Ok(addr)
}

pub fn sign_secp256k1_prehash_recoverable(
    privkey_32: &[u8; 32],
    msg_hash_32: &[u8; 32],
) -> Result<([u8; 65], [u8; 20])> {
    let signing_key = SigningKey::from_bytes(privkey_32.as_slice().into())
        .map_err(|_| anyhow!("invalid secp256k1 private key"))?;
    let (sig, recid) = signing_key
        .sign_prehash_recoverable(msg_hash_32)
        .map_err(|_| anyhow!("sign prehash failed"))?;

    let mut sig65 = [0u8; 65];
    sig65[..64].copy_from_slice(sig.to_bytes().as_slice());
    let v: u8 = 27 + u8::from(recid);
    sig65[64] = v;

    let vk: &VerifyingKey = signing_key.verifying_key();
    let ep = vk.to_encoded_point(false);
    let addr20 = eth_address_from_pubkey_uncompressed(ep.as_bytes())?;
    Ok((sig65, addr20))
}
