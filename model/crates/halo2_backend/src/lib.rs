pub mod arithmetic;
pub(crate) mod fft;
pub mod helpers;
pub mod plonk;
pub mod poly;
pub mod transcript;

// Internal re-exports
pub use halo2_middleware::multicore;

/// Preflight helper for icicle NTT/FFT on bn254::Fr (used by the proxyzk binary to avoid hard aborts).
#[cfg(feature = "icicle_fft")]
pub fn icicle_fft_preflight_bn254_fr(log_n: u32) -> bool {
    fft::icicle_fft_preflight_bn254_fr(log_n)
}
