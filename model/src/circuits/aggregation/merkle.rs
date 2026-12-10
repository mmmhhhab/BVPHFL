// 默克尔树递归聚合证明
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, ErrorFront as Error, Selector},
    poly::Rotation,
};
use halo2curves::bn256::Fr as Fp;

#[derive(Clone, Debug)]
pub struct MerkleConfig {
    pub leaf: Column<Advice>,
    pub sibling: Column<Advice>,
    pub parent: Column<Advice>,
    pub selector: Selector,
}

impl MerkleConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let leaf = meta.advice_column();
        let sibling = meta.advice_column();
        let parent = meta.advice_column();
        let selector = meta.selector();

        meta.enable_equality(leaf);
        meta.enable_equality(parent);

        // 约束: parent = hash(leaf, sibling)
        meta.create_gate("merkle_hash", |meta| {
            let s = meta.query_selector(selector);
            let leaf_val = meta.query_advice(leaf, Rotation::cur());
            let sibling_val = meta.query_advice(sibling, Rotation::cur());
            let parent_val = meta.query_advice(parent, Rotation::cur());

            // 简化: parent = leaf + sibling
            vec![s * (parent_val - (leaf_val + sibling_val))]
        });

        Self {
            leaf,
            sibling,
            parent,
            selector,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MerkleCircuit {
    pub leaves: Vec<Fp>,
    pub siblings: Vec<Fp>,
}

impl MerkleCircuit {
    pub fn new(leaves: Vec<Fp>, siblings: Vec<Fp>) -> Self {
        Self { leaves, siblings }
    }

    /// 计算 Merkle 根
    pub fn compute_root(&self) -> Fp {
        let mut level = self.leaves.clone();
        let mut sibling_idx = 0;

        while level.len() > 1 {
            let mut next_level = Vec::new();
            for i in (0..level.len()).step_by(2) {
                if i + 1 < level.len() {
                    next_level.push(level[i] + level[i + 1]);
                } else if sibling_idx < self.siblings.len() {
                    next_level.push(level[i] + self.siblings[sibling_idx]);
                    sibling_idx += 1;
                } else {
                    next_level.push(level[i]);
                }
            }
            level = next_level;
        }

        level[0]
    }
}

impl Circuit<Fp> for MerkleCircuit {
    type Config = MerkleConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            leaves: vec![Fp::zero(); self.leaves.len()],
            siblings: vec![Fp::zero(); self.siblings.len()],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        MerkleConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        layouter.assign_region(
            || "merkle_tree",
            |mut region| {
                for (i, (leaf, sibling)) in self.leaves.iter().zip(&self.siblings).enumerate() {
                    config.selector.enable(&mut region, i)?;
                    region.assign_advice(|| "leaf", config.leaf, i, || Value::known(*leaf))?;
                    region.assign_advice(
                        || "sibling",
                        config.sibling,
                        i,
                        || Value::known(*sibling),
                    )?;

                    let parent = *leaf + *sibling;
                    region.assign_advice(|| "parent", config.parent, i, || Value::known(parent))?;
                }
                Ok(())
            },
        )
    }
}

/// 递归聚合多个证明
pub struct RecursiveAggregator {
    pub proofs: Vec<Vec<u8>>,
}

impl RecursiveAggregator {
    pub fn new() -> Self {
        Self { proofs: Vec::new() }
    }

    pub fn add_proof(&mut self, proof: Vec<u8>) {
        self.proofs.push(proof);
    }

    /// 聚合所有证明
    pub fn aggregate(&self) -> Vec<u8> {
        // 简化实现: 连接所有证明
        self.proofs.concat()
    }
}
