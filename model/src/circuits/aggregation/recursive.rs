use anyhow::Result;
use sha2::{Digest, Sha256};
#[cfg(feature = "recursive_snark")]
use std::path::PathBuf;

pub struct RecursiveAggregator {
    proofs: Vec<Vec<u8>>,
    max_batch_size: usize,
}

/// 注意：`RecursiveAggregator` 是 hash-tree / commitment-style 聚合器，不是“电路内验证子证明”的递归 SNARK。
/// 若需要真正递归 SNARK，请使用 `RecursiveSnarkAggregator`（feature: `recursive_snark`）。

impl RecursiveAggregator {
    pub fn new(max_batch_size: usize) -> Self {
        Self {
            proofs: Vec::new(),
            max_batch_size,
        }
    }

    pub fn add_proof(&mut self, proof: Vec<u8>) {
        self.proofs.push(proof);
    }

    pub fn aggregate_recursive(&mut self) -> Result<Vec<u8>> {
        if self.proofs.is_empty() {
            return Ok(vec![]);
        }

        let mut current = self.proofs.clone();

        while current.len() > 1 {
            let mut next = Vec::new();

            for chunk in current.chunks(self.max_batch_size) {
                let mut h = Sha256::new();
                for p in chunk {
                    h.update(p);
                }
                next.push(h.finalize().to_vec());
            }

            current = next;
        }

        Ok(current.into_iter().next().unwrap_or_default())
    }

    pub fn verify_aggregation(&self, aggregated: &[u8]) -> bool {
        let mut current = self.proofs.clone();

        while current.len() > 1 {
            let mut next = Vec::new();

            for chunk in current.chunks(self.max_batch_size) {
                let mut h = Sha256::new();
                for p in chunk {
                    h.update(p);
                }
                next.push(h.finalize().to_vec());
            }

            current = next;
        }

        if let Some(computed) = current.first() {
            computed == aggregated
        } else {
            false
        }
    }

    pub fn generate_merkle_proof(&self, _proof_index: usize) -> Option<Vec<[u8; 32]>> {
        Some(vec![[0u8; 32]])
    }

    pub fn tree_depth(&self) -> usize {
        if self.proofs.is_empty() {
            return 0;
        }

        let mut len = self.proofs.len();
        let mut depth = 0;

        while len > 1 {
            len = (len + self.max_batch_size - 1) / self.max_batch_size;
            depth += 1;
        }

        depth
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.proofs.is_empty() {
            return 0.0;
        }

        let original: usize = self.proofs.iter().map(|p| p.len()).sum();
        if original == 0 {
            return 0.0;
        }

        original as f64 / 32.0
    }

    pub fn proof_count(&self) -> usize {
        self.proofs.len()
    }

    pub fn get_proofs(&self) -> &[Vec<u8>] {
        &self.proofs
    }
}

pub struct MultiLevelAggregator {
    levels: Vec<Vec<Vec<u8>>>,
    batch_size: usize,
}

impl MultiLevelAggregator {
    pub fn new(batch_size: usize) -> Self {
        Self {
            levels: vec![Vec::new()],
            batch_size,
        }
    }

    pub fn add_base_proof(&mut self, proof: Vec<u8>) {
        if self.levels.is_empty() {
            self.levels.push(Vec::new());
        }
        self.levels[0].push(proof);
    }

    pub fn build_levels(&mut self) -> Result<()> {
        let mut idx = 0;

        while idx < self.levels.len() {
            let current = self.levels[idx].clone();

            if current.len() <= 1 {
                break;
            }

            let mut next = Vec::new();
            for chunk in current.chunks(self.batch_size) {
                let mut h = Sha256::new();
                for p in chunk {
                    h.update(p);
                }
                next.push(h.finalize().to_vec());
            }

            if idx + 1 >= self.levels.len() {
                self.levels.push(next);
            } else {
                self.levels[idx + 1] = next;
            }

            idx += 1;
        }

        Ok(())
    }

    pub fn get_root_proof(&self) -> Option<&Vec<u8>> {
        self.levels.last()?.first()
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub fn level_sizes(&self) -> Vec<usize> {
        self.levels.iter().map(|l| l.len()).collect()
    }

    pub fn get_statistics(&self) -> AggregationStatistics {
        let orig: usize = self
            .levels
            .first()
            .map(|l| l.iter().map(|p| p.len()).sum())
            .unwrap_or(0);

        let final_size = self.get_root_proof().map(|p| p.len()).unwrap_or(0);

        let ratio = if final_size > 0 {
            orig as f64 / final_size as f64
        } else {
            0.0
        };

        AggregationStatistics {
            total_proofs: self.levels.first().map(|l| l.len()).unwrap_or(0),
            level_count: self.level_count(),
            batch_size: self.batch_size,
            original_size: orig,
            final_size,
            compression_ratio: ratio,
            level_sizes: self.level_sizes(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AggregationStatistics {
    pub total_proofs: usize,
    pub level_count: usize,
    pub batch_size: usize,
    pub original_size: usize,
    pub final_size: usize,
    pub compression_ratio: f64,
    pub level_sizes: Vec<usize>,
}

pub struct ParallelRecursiveAggregator {
    proofs: Vec<Vec<u8>>,
    max_batch_size: usize,
}

impl ParallelRecursiveAggregator {
    pub fn new(max_batch_size: usize) -> Self {
        Self {
            proofs: Vec::new(),
            max_batch_size,
        }
    }

    pub fn add_proof(&mut self, proof: Vec<u8>) {
        self.proofs.push(proof);
    }

    pub fn aggregate_parallel(&self) -> Result<Vec<u8>> {
        if self.proofs.is_empty() {
            return Ok(vec![]);
        }

        let mut current = self.proofs.clone();

        while current.len() > 1 {
            let mut next = Vec::new();

            for chunk in current.chunks(self.max_batch_size) {
                let mut h = Sha256::new();
                for p in chunk {
                    h.update(p);
                }
                next.push(h.finalize().to_vec());
            }

            current = next;
        }

        Ok(current.into_iter().next().unwrap_or_default())
    }

    pub fn proof_count(&self) -> usize {
        self.proofs.len()
    }
}

pub struct IncrementalAggregator {
    hasher: Sha256,
    proof_count: usize,
}

#[cfg(feature = "recursive_snark")]
pub struct RecursiveSnarkAggregator {
    params_path: PathBuf,
    proof_paths: Vec<PathBuf>,
    k: u32,
}

#[cfg(feature = "recursive_snark")]
impl RecursiveSnarkAggregator {
    pub fn new(params_path: PathBuf, k: u32) -> Self {
        Self {
            params_path,
            proof_paths: Vec::new(),
            k,
        }
    }

    pub fn add_proof_path(&mut self, proof_path: PathBuf) {
        self.proof_paths.push(proof_path);
    }

    pub fn aggregate_recursive_snark(&self, output_path: PathBuf) -> Result<()> {
        crate::verification::recursive_snark::aggregate_recursive_snark_inference_basic(
            self.params_path.clone(),
            self.proof_paths.clone(),
            output_path,
            self.k,
        )
    }
}

impl IncrementalAggregator {
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            proof_count: 0,
        }
    }

    pub fn add_proof(&mut self, proof: &[u8]) {
        self.hasher.update(proof);
        self.proof_count += 1;
    }

    pub fn get_aggregate(&mut self) -> Vec<u8> {
        let result = self.hasher.finalize_reset();
        self.hasher = Sha256::new();
        result.to_vec()
    }

    pub fn proof_count(&self) -> usize {
        self.proof_count
    }
}

impl Default for IncrementalAggregator {
    fn default() -> Self {
        Self::new()
    }
}

pub struct AggregationVerifier;

impl AggregationVerifier {
    pub fn verify_aggregate(proofs: &[Vec<u8>], aggregate: &[u8], batch_size: usize) -> bool {
        let mut current = proofs.to_vec();

        while current.len() > 1 {
            let mut next = Vec::new();

            for chunk in current.chunks(batch_size) {
                let mut h = Sha256::new();
                for p in chunk {
                    h.update(p);
                }
                next.push(h.finalize().to_vec());
            }

            current = next;
        }

        if let Some(computed) = current.first() {
            computed == aggregate
        } else {
            false
        }
    }
}
