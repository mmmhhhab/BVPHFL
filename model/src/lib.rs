pub mod circuits {
    pub mod proofs {
        pub mod dp;
        pub mod inference;
        pub mod inference_enhanced;
        pub mod loss_computation;
        pub mod mutual_learning;
        pub mod prover;
        pub mod training_enhanced; // 添加此行声明 prover 模块
    }

    pub mod aggregation {
        pub mod merkle;
        pub mod recursive; // 添加此行声明 recursive 模块
        pub mod recursive_zk; // 真正的递归零知识证明聚合
    }

    pub mod commitment {
        pub mod poseidon;
    }

    pub mod ml_ops {
        pub mod activation;
        pub mod attention;
        pub mod conv;
        pub mod linear;
        pub mod multilayer;
        pub mod normalization;
        #[cfg(feature = "onnx_support")]
        pub mod onnx;
        pub mod pooling;
        pub mod softmax;
    }
}

pub mod crypto {
    pub mod ecdsa;
}

#[cfg(feature = "with_rust_kzg")]
pub mod kzg;

pub mod utils {
    pub mod ecdsa;
    pub mod fixed_weights;
    pub mod forward;
    pub mod gpu;
    pub mod helpers;
    pub mod inference_witness;
    pub mod json_utils;
    pub mod lookup;
    pub mod poseidon;
    pub mod poseidon_gadget;
    pub mod poseidon_native;
    pub mod poseidon_params;
    pub mod quantization;
    pub mod witness;
}

pub mod fixtures;
pub mod pipeline;
pub mod verification;

pub use halo2_proofs;
pub use halo2curves;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
