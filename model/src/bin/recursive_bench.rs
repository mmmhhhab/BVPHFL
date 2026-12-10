#[cfg(feature = "recursive_snark")]
use anyhow::Context;
use anyhow::Result;
use clap::Parser;
#[cfg(feature = "recursive_snark")]
use serde::Serialize;
#[cfg(feature = "recursive_snark")]
use serde_json::Value;
#[cfg(feature = "recursive_snark")]
use std::fs;
use std::path::PathBuf;
#[cfg(feature = "recursive_snark")]
use std::time::Instant;

#[cfg(feature = "recursive_snark")]
use proxyzk::verification::recursive_snark::{
    aggregate_recursive_snark_inference_basic,
    verify_recursive_snark_artifact_by_replay_with_metrics,
};

#[derive(Parser, Debug)]
#[command(name = "recursive-bench")]
struct Cli {
    #[arg(long, value_name = "FILE")]
    params: PathBuf,
    #[arg(long, value_name = "FILE")]
    artifact: PathBuf,
    #[arg(long, value_name = "FILE")]
    benchmark_output: PathBuf,
    #[arg(long, value_name = "FILE", num_args = 2.., required = true)]
    proof: Vec<PathBuf>,
    #[arg(long, default_value_t = 17)]
    k: u32,
}

#[cfg(feature = "recursive_snark")]
#[derive(Serialize)]
struct RecursiveBenchMetrics {
    params: String,
    leaves: usize,
    prove_time_ms: u128,
    verify_time_ms: u128,
    leaf_replay_time_ms: u128,
    tree_replay_time_ms: u128,
    root_verify_time_ms: u128,
    levels: usize,
    tree_nodes_total: usize,
    root_proof_size_bytes: usize,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    #[cfg(not(feature = "recursive_snark"))]
    {
        eprintln!(
            "recursive-bench 需要 --features recursive_snark\n例如: cargo run --features recursive_snark --bin recursive_bench -- ..."
        );
        let _ = cli; // keep argument parsing behavior consistent
        return Ok(());
    }

    #[cfg(feature = "recursive_snark")]
    {
        let prove_start = Instant::now();
        aggregate_recursive_snark_inference_basic(
            cli.params.clone(),
            cli.proof.clone(),
            cli.artifact.clone(),
            cli.k,
        )?;
        let prove_time_ms = prove_start.elapsed().as_millis();

        let artifact_text = fs::read_to_string(&cli.artifact)
            .with_context(|| format!("读取聚合产物 {:?} 失败", cli.artifact))?;
        let artifact_json: Value = serde_json::from_str(&artifact_text)
            .with_context(|| format!("解析聚合产物 {:?} 失败", cli.artifact))?;
        let root_proof_size_bytes = artifact_json
            .get("root_proof_hex")
            .and_then(|v| v.as_str())
            .map(|s| s.len() / 2)
            .unwrap_or(0);

        let verify_start = Instant::now();
        let replay_metrics = verify_recursive_snark_artifact_by_replay_with_metrics(
            cli.params.clone(),
            cli.proof.clone(),
            cli.artifact.clone(),
            cli.k,
        )?;
        let verify_time_ms = verify_start.elapsed().as_millis();
        let (levels, tree_nodes_total) = artifact_json
            .get("levels")
            .and_then(|v| v.as_array())
            .map(|arr| {
                let nodes = arr
                    .iter()
                    .filter_map(|item| item.get("output_nodes").and_then(|v| v.as_u64()))
                    .sum::<u64>() as usize;
                (arr.len(), nodes)
            })
            .unwrap_or((0, 0));

        let metrics = RecursiveBenchMetrics {
            params: cli.params.to_string_lossy().into_owned(),
            leaves: cli.proof.len(),
            prove_time_ms,
            verify_time_ms,
            leaf_replay_time_ms: replay_metrics.leaf_replay_time_ms,
            tree_replay_time_ms: replay_metrics.tree_replay_time_ms,
            root_verify_time_ms: replay_metrics.root_verify_time_ms,
            levels,
            tree_nodes_total,
            root_proof_size_bytes,
        };

        if let Some(parent) = cli.benchmark_output.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("创建 benchmark 输出目录 {:?} 失败", parent))?;
            }
        }
        fs::write(
            &cli.benchmark_output,
            serde_json::to_string_pretty(&metrics).context("序列化 benchmark metrics 失败")?,
        )
        .with_context(|| format!("写入 benchmark 输出 {:?} 失败", cli.benchmark_output))?;

        println!(
            "✅ recursive bench done: prove={}ms verify={}ms proof_size={} bytes",
            metrics.prove_time_ms, metrics.verify_time_ms, metrics.root_proof_size_bytes
        );
        return Ok(());
    }
}
