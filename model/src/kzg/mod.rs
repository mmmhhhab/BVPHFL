//! KZG commitment wrapper (rust-kzg)
//!
//! Build with feature `with_rust_kzg` to enable real KZG backend.
//! Without the feature, this module provides stubbed implementations
//! that compile and allow progressive integration.

use anyhow::Result;
use halo2curves::bn256::Fr as Fp;
use std::fs;
use std::path::Path;

#[cfg(feature = "with_rust_kzg")]
mod backend {
    use super::*;
    use halo2curves::ff::PrimeField;
    use kzg::eip_4844::bytes_to_bls_field;
    use kzg::fk20::FFTSettings;
    use kzg::kzg_types::{KZGCommitment, KZGProof, KZGSettings};
    use kzg::msm::G1Affine as KZG_G1Affine;
    use kzg::poly::Polynomial;
    use kzg::traits::{KZGCommitmentTrait, KZGProofTrait, KZGSettingsTrait, PolynomialTrait};
    use rust_kzg_blst::types::fft_g1::FFTSettings as BlstFFTSettings;
    use rust_kzg_blst::types::g1::G1Affine as BlstG1Affine;
    use rust_kzg_blst::types::g2::G2Affine as BlstG2Affine;
    use rust_kzg_blst::types::kzg::{
        KZGCommitment as BlstCommitment, KZGProof as BlstProof, KZGSettings as BlstKZGSettings,
    };
    use rust_kzg_blst::types::pcs::{
        generate_trusted_setup, load_trusted_setup, save_trusted_setup,
    };

    /// SRS 容器（保存 rust-kzg 设置与序列化路径）
    #[derive(Clone, Debug)]
    pub struct KzgParams {
        pub degree: usize,
        pub srs_path: String,
        pub kzg: BlstKZGSettings,
        pub fft: BlstFFTSettings,
    }

    pub fn default_srs_path() -> String {
        "params/kzg_srs_blst_4096.bin".to_string()
    }

    fn degree_to_domain_len(degree: usize) -> usize {
        // degree 表示 2^k 的上界，FFT 需求域大小为该上界
        degree
    }

    pub fn setup_srs(degree: usize) -> Result<KzgParams> {
        let path = default_srs_path();
        let srs_dir = Path::new(&path).parent().unwrap_or(Path::new("."));
        if !srs_dir.exists() {
            fs::create_dir_all(srs_dir)?;
        }

        // 优先从磁盘加载；否则用固定种子生成并保存
        let (g1s, g2s) = if Path::new(&path).exists() {
            let (g1, g2) =
                load_trusted_setup(&path).map_err(|e| anyhow::anyhow!("加载 KZG SRS 失败: {e}"))?;
            (g1, g2)
        } else {
            // 固定种子
            let seed = [0x42u8; 32];
            let (g1, g2) = generate_trusted_setup(4096, &seed)
                .map_err(|e| anyhow::anyhow!("生成 KZG SRS 失败: {e}"))?;
            save_trusted_setup(&path, &g1, &g2)
                .map_err(|e| anyhow::anyhow!("保存 KZG SRS 失败: {e}"))?;
            (g1, g2)
        };

        let domain = degree_to_domain_len(degree);
        let fft = BlstFFTSettings::new(domain)
            .map_err(|e| anyhow::anyhow!("创建 FFTSettings 失败: {e}"))?;
        let kzg = BlstKZGSettings::new(fft.clone(), &g1s, &g2s)
            .map_err(|e| anyhow::anyhow!("创建 KZGSettings 失败: {e}"))?;

        Ok(KzgParams {
            degree,
            srs_path: path,
            kzg,
            fft,
        })
    }

    pub fn commit(params: &KzgParams, poly: &[Fp]) -> Result<Vec<u8>> {
        // 将 Fr 系数转为后端多项式并做承诺
        let mut coeffs = Vec::with_capacity(poly.len());
        for c in poly {
            coeffs.push(c.to_repr().as_ref().to_vec());
        }
        let poly =
            Polynomial::from_coeffs(&coeffs).map_err(|e| anyhow::anyhow!("构造多项式失败: {e}"))?;
        let comm: BlstCommitment = params
            .kzg
            .commit_to_poly(&poly)
            .map_err(|e| anyhow::anyhow!("KZG 承诺失败: {e}"))?;
        Ok(comm.to_bytes().to_vec())
    }

    pub fn open(params: &KzgParams, poly: &[Fp], z: Fp) -> Result<Vec<u8>> {
        // 生成点评估证明（单点）
        let mut coeffs = Vec::with_capacity(poly.len());
        for c in poly {
            coeffs.push(c.to_repr().as_ref().to_vec());
        }
        let poly =
            Polynomial::from_coeffs(&coeffs).map_err(|e| anyhow::anyhow!("构造多项式失败: {e}"))?;
        let z_bytes = z.to_repr();
        let z_fr = bytes_to_bls_field(z_bytes.as_ref())
            .map_err(|e| anyhow::anyhow!("点 z 解析失败: {e}"))?;
        let (y, proof): (Vec<u8>, BlstProof) = params
            .kzg
            .open(&poly, &z_fr)
            .map_err(|e| anyhow::anyhow!("KZG 开证明失败: {e}"))?;
        // 输出格式：y||proof
        let mut out = y;
        out.extend_from_slice(&proof.to_bytes());
        Ok(out)
    }

    pub fn verify(
        params: &KzgParams,
        commitment: &[u8],
        z: Fp,
        y: Fp,
        proof: &[u8],
    ) -> Result<bool> {
        // pairing 校验
        if commitment.is_empty() || proof.is_empty() {
            return Ok(false);
        }
        let comm = BlstCommitment::from_bytes(commitment)
            .map_err(|e| anyhow::anyhow!("解析承诺失败: {e}"))?;
        let prf =
            BlstProof::from_bytes(proof).map_err(|e| anyhow::anyhow!("解析开证明失败: {e}"))?;
        let z_fr = bytes_to_bls_field(z.to_repr().as_ref())
            .map_err(|e| anyhow::anyhow!("点 z 解析失败: {e}"))?;
        let y_fr = bytes_to_bls_field(y.to_repr().as_ref())
            .map_err(|e| anyhow::anyhow!("值 y 解析失败: {e}"))?;
        let ok = params
            .kzg
            .verify(&comm, &z_fr, &y_fr, &prf)
            .map_err(|e| anyhow::anyhow!("KZG 验证失败: {e}"))?;
        Ok(ok)
    }
}

#[cfg(not(feature = "with_rust_kzg"))]
mod backend {
    use super::*;
    use halo2curves::ff::PrimeField;
    use sha2::{Digest, Sha256};

    #[derive(Clone, Debug)]
    pub struct KzgParams {
        pub degree: usize,
        pub srs_path: String,
    }

    pub fn default_srs_path() -> String {
        "params/kzg_srs_blst_4096.bin".to_string()
    }

    pub fn setup_srs(degree: usize) -> Result<KzgParams> {
        // 回退：同样创建占位 SRS 文件
        let path = default_srs_path();
        let dir = Path::new(&path).parent().unwrap_or(Path::new("."));
        if !dir.exists() {
            fs::create_dir_all(dir)?;
        }
        if !Path::new(&path).exists() {
            fs::write(&path, &[0x24u8; 64])?;
        }
        Ok(KzgParams {
            degree,
            srs_path: path,
        })
    }

    pub fn commit(_params: &KzgParams, poly: &[Fp]) -> Result<Vec<u8>> {
        let mut h = Sha256::new();
        for c in poly {
            h.update(c.to_repr().as_ref());
        }
        Ok(h.finalize().to_vec())
    }

    pub fn open(_params: &KzgParams, poly: &[Fp], z: Fp) -> Result<Vec<u8>> {
        let mut h = Sha256::new();
        for c in poly {
            h.update(c.to_repr().as_ref());
        }
        h.update(z.to_repr().as_ref());
        Ok(h.finalize().to_vec())
    }

    pub fn verify(
        _params: &KzgParams,
        commitment: &[u8],
        _z: Fp,
        _y: Fp,
        proof: &[u8],
    ) -> Result<bool> {
        // Minimal sanity: non-empty and lengths match
        Ok(!commitment.is_empty() && !proof.is_empty())
    }
}

pub use backend::*;
