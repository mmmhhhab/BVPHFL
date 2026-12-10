#[cfg(feature = "recursive_snark")]
mod recursive_full_tests {
    use anyhow::{Context, Result};
    use std::env;
    use std::fs;
    use std::path::PathBuf;

    use proxyzk::verification::recursive_snark::{
        aggregate_recursive_snark_inference_basic, verify_recursive_snark_artifact_by_replay,
    };
    use serde_json::Value;

    #[test]
    fn full_recursive_rejects_non_poseidon_leaf() {
        let params = PathBuf::from("params/trusted_setup_k18.bin");
        let proof_a = PathBuf::from("proofs_inference/inference_client0_round0_stage00.proof");
        let proof_b = PathBuf::from("proofs_inference/inference_client0_round0_stage01.proof");
        if !params.exists() || !proof_a.exists() || !proof_b.exists() {
            // fixture not present in current checkout/runtime env, skip.
            return;
        }

        let out = std::env::temp_dir().join("proxyzk_recursive_non_poseidon_should_fail.json");
        let err =
            aggregate_recursive_snark_inference_basic(params, vec![proof_a, proof_b], out, 18)
                .expect_err("non-poseidon leaf should be rejected in full-recursive mode");
        let msg = format!("{err:#}");
        assert!(msg.contains("transcript=poseidon"));
    }

    /// 端到端 correctness（需要提供 poseidon leaf fixtures）。
    ///
    /// 运行方式示例：
    /// PROXYZK_E2E_PARAMS=... PROXYZK_E2E_PROOFS="a.proof,b.proof" \
    ///   cargo test --features recursive_snark recursive_full_end_to_end_roundtrip -- --ignored
    #[test]
    #[ignore]
    fn recursive_full_end_to_end_roundtrip() -> Result<()> {
        let params = env::var("PROXYZK_E2E_PARAMS")
            .context("missing PROXYZK_E2E_PARAMS")
            .map(PathBuf::from)?;
        let proofs_raw = env::var("PROXYZK_E2E_PROOFS").context("missing PROXYZK_E2E_PROOFS")?;
        let proofs: Vec<PathBuf> = proofs_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
        if proofs.len() < 2 {
            anyhow::bail!("PROXYZK_E2E_PROOFS 需要至少两个 proof");
        }

        let artifact = std::env::temp_dir().join("proxyzk_recursive_e2e_artifact.json");
        aggregate_recursive_snark_inference_basic(
            params.clone(),
            proofs.clone(),
            artifact.clone(),
            18,
        )?;
        verify_recursive_snark_artifact_by_replay(params, proofs, artifact, 18)?;
        Ok(())
    }

    /// 失败用例：篡改 root_snark_b64 后，replay verify 必须失败。
    #[test]
    #[ignore]
    fn recursive_full_replay_fails_on_tampered_root_snark() -> Result<()> {
        let params = env::var("PROXYZK_E2E_PARAMS")
            .context("missing PROXYZK_E2E_PARAMS")
            .map(PathBuf::from)?;
        let proofs_raw = env::var("PROXYZK_E2E_PROOFS").context("missing PROXYZK_E2E_PROOFS")?;
        let proofs: Vec<PathBuf> = proofs_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
        if proofs.len() < 2 {
            anyhow::bail!("PROXYZK_E2E_PROOFS 需要至少两个 proof");
        }

        let artifact = std::env::temp_dir().join("proxyzk_recursive_e2e_tamper_artifact.json");
        aggregate_recursive_snark_inference_basic(
            params.clone(),
            proofs.clone(),
            artifact.clone(),
            18,
        )?;

        let mut raw: Value = serde_json::from_str(&fs::read_to_string(&artifact)?)?;
        let tampered = raw
            .get("root_snark_b64")
            .and_then(|v| v.as_str())
            .map(|s| format!("{s}AA"))
            .ok_or_else(|| anyhow::anyhow!("artifact 缺少 root_snark_b64"))?;
        raw["root_snark_b64"] = Value::String(tampered);
        fs::write(&artifact, serde_json::to_string_pretty(&raw)?)?;

        let err = verify_recursive_snark_artifact_by_replay(params, proofs, artifact, 18)
            .expect_err("tampered root snark should fail replay verification");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("反序列化 root snark 失败")
                || msg.contains("root snark 验证失败")
                || msg.contains("解析 root_snark_b64 失败")
        );
        Ok(())
    }
}
