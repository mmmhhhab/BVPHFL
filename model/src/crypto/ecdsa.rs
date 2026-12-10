// ECDSA 签名实现
use anyhow::Result;
use k256::{
    ecdsa::{signature::Signer, signature::Verifier, Signature, SigningKey, VerifyingKey},
    SecretKey,
};
use rand::rngs::OsRng;
use sha2::{Digest, Sha256};

/// ECDSA 签名器
pub struct ECDSASigner {
    signing_key: SigningKey,
}

impl ECDSASigner {
    /// 生成新的签名密钥
    pub fn new() -> Self {
        let secret_key = SecretKey::random(&mut OsRng);
        let signing_key = SigningKey::from(secret_key);
        Self { signing_key }
    }

    /// 从字节加载
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let secret_key = SecretKey::from_slice(bytes)?;
        let signing_key = SigningKey::from(secret_key);
        Ok(Self { signing_key })
    }

    /// 获取公钥
    pub fn verifying_key(&self) -> VerifyingKey {
        *self.signing_key.verifying_key()
    }

    /// 签名数据
    pub fn sign(&self, data: &[u8]) -> Signature {
        // 先哈希
        let mut hasher = Sha256::new();
        hasher.update(data);
        let hash = hasher.finalize();

        // 签名
        self.signing_key.sign(&hash)
    }

    /// 签名证明
    pub fn sign_proof(&self, proof: &[u8]) -> Signature {
        self.sign(proof)
    }
}

/// ECDSA 验证器
pub struct ECDSAVerifier {
    verifying_key: VerifyingKey,
}

impl ECDSAVerifier {
    pub fn new(verifying_key: VerifyingKey) -> Self {
        Self { verifying_key }
    }

    /// 验证签名
    pub fn verify(&self, data: &[u8], signature: &Signature) -> bool {
        // 哈希数据
        let mut hasher = Sha256::new();
        hasher.update(data);
        let hash = hasher.finalize();

        // 验证
        self.verifying_key.verify(&hash, signature).is_ok()
    }

    /// 验证证明签名
    pub fn verify_proof(&self, proof: &[u8], signature: &Signature) -> bool {
        self.verify(proof, signature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ecdsa_sign_verify() {
        let signer = ECDSASigner::new();
        let data = b"test data";

        let signature = signer.sign(data);
        let verifier = ECDSAVerifier::new(signer.verifying_key());

        assert!(verifier.verify(data, &signature));
    }
}
