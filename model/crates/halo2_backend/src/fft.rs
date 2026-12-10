use ff::Field;
use halo2curves::fft::{best_fft as cpu_best_fft, FftGroup};

pub(crate) fn best_fft<Scalar: Field, G: FftGroup<Scalar>>(a: &mut [G], omega: Scalar, log_n: u32) {
    #[cfg(feature = "icicle_fft")]
    {
        if icicle_fft::try_best_fft_bn254_fr(a, omega, log_n) {
            return;
        }
    }

    cpu_best_fft(a, omega, log_n)
}

#[cfg(feature = "icicle_fft")]
	mod icicle_fft {
	    use super::*;
	    use ff::PrimeField;
	    use halo2curves::bn256::Fr;
	    use icicle_bn254::curve::ScalarField as IcicleScalarField;
    use icicle_core::bignum::BigNum;
    use icicle_core::ntt::{
        initialize_domain, ntt_inplace, NTTConfig, NTTDir, NTTInitDomainConfig, CUDA_NTT_ALGORITHM,
        CUDA_NTT_FAST_TWIDDLES_MODE, NttAlgorithm, Ordering,
    };
    use icicle_runtime::memory::{DeviceVec, IntoIcicleSliceMut};
    use icicle_runtime::runtime::get_active_device;
    use once_cell::sync::OnceCell;
    use once_cell::sync::Lazy;
    use std::any::TypeId;
    use std::env;
    use std::sync::Mutex;

    // NOTE: Some icicle NTT/FFT backends appear to be not fully thread-safe when called concurrently
    // from multiple rayon threads, and may abort the process via a foreign C++ exception.
    // Serialize kernel launches to keep the prover stable; parallelism still happens in CPU-side
    // conversion and other parts of the pipeline.
    static NTT_MUTEX: Lazy<Mutex<()>> = Lazy::new(|| Mutex::new(()));

    fn env_bool(name: &str, default: bool) -> bool {
        env::var(name)
            .ok()
            .map(|raw| {
                !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off" | "disable" | "disabled"
                )
            })
            .unwrap_or(default)
    }

	    fn env_u32(name: &str, default: u32, min: u32, max: u32) -> u32 {
	        env::var(name)
	            .ok()
	            .and_then(|raw| raw.trim().parse::<u32>().ok())
	            .map(|v| v.clamp(min, max))
	            .unwrap_or(default)
	    }

	    fn require_cuda_ntt() -> bool {
	        env_bool("PROXYZK_REQUIRE_CUDA_NTT", false)
	    }

	    fn env_ntt_algorithm() -> Option<NttAlgorithm> {
	        let raw = env::var("PROXYZK_ICICLE_NTT_ALGORITHM").ok()?;
	        let raw = raw.trim().to_ascii_lowercase();
	        match raw.as_str() {
            "" | "auto" => Some(NttAlgorithm::Auto),
            "radix2" | "radix_2" | "radix-2" => Some(NttAlgorithm::Radix2),
            "mixed" | "mixedradix" | "mixed_radix" | "mixed-radix" => Some(NttAlgorithm::MixedRadix),
            _ => None,
        }
    }

    fn env_ntt_ordering() -> Option<Ordering> {
        let raw = env::var("PROXYZK_ICICLE_NTT_ORDERING").ok()?;
        let raw = raw.trim().to_ascii_lowercase();
        match raw.as_str() {
            "" | "nn" => Some(Ordering::kNN),
            "nr" => Some(Ordering::kNR),
            "rn" => Some(Ordering::kRN),
            "rr" => Some(Ordering::kRR),
            "nm" => Some(Ordering::kNM),
            "mn" => Some(Ordering::kMN),
            _ => None,
        }
    }

    fn selected_gpu_backend() -> String {
        env::var("PROXYZK_GPU_BACKEND")
            .unwrap_or_else(|_| "cpu".to_string())
            .trim()
            .to_ascii_lowercase()
    }

    fn icicle_fft_enabled() -> bool {
        if selected_gpu_backend() != "icicle" {
            return false;
        }
        env_bool("PROXYZK_ICICLE_NTT", false)
    }

	    fn init_icicle_runtime_and_domain() -> Result<(), String> {
	        static INIT: OnceCell<Result<(), String>> = OnceCell::new();
	        INIT.get_or_init(|| {
	            icicle_runtime::runtime::ensure_initialized_from_env_or_default()
                .map_err(|e| format!("icicle ensure_initialized_from_env_or_default failed: {e}"))?;

            match get_active_device() {
                Ok(dev) if dev.get_device_type().trim().eq_ignore_ascii_case("cpu") => {
                    return Err("icicle active device is CPU; skip GPU NTT".to_string());
                }
                Ok(_) => {}
                Err(err) => return Err(format!("icicle get_active_device failed: {err:?}")),
            }

            let max_log2 = env_u32("PROXYZK_ICICLE_NTT_MAX_LOG2", 20, 10, 26);
            let mut cfg = NTTInitDomainConfig::default();
            cfg.ext.set_bool(
                CUDA_NTT_FAST_TWIDDLES_MODE,
                env_bool("PROXYZK_ICICLE_NTT_FAST_TWIDDLES", false),
            );
            if let Some(alg) = env_ntt_algorithm() {
                cfg.ext.set_int(CUDA_NTT_ALGORITHM, alg as i32);
            }
            // Use Halo2's root-of-unity for the given field to ensure the NTT matches
            // `halo2curves::fft::best_fft` semantics exactly. Some icicle backends may ship
            // a different primitive root, which would still be valid mathematically but would
            // not match Halo2's convention and would yield invalid proofs.
            let rou = to_icicle_scalar(&expected_omega(max_log2));
            initialize_domain(rou, &cfg)
                .map_err(|e| format!("icicle initialize_domain failed: {e}"))?;

	            // Self-test: ensure CUDA NTT agrees with halo2curves CPU FFT for at least one size.
	            // If it doesn't, fall back to CPU FFT to avoid producing invalid proofs.
	            if env_bool("PROXYZK_ICICLE_NTT_SELFTEST", true) {
	                let requested = env_u32("PROXYZK_ICICLE_NTT_SELFTEST_LOG2", 20, 10, 22);
	                let log_n = requested.min(max_log2);
	                if log_n >= env_u32("PROXYZK_ICICLE_NTT_MIN_LOG2", 16, 10, 26) {
	                    if let Err(err) = icicle_ntt_selftest(log_n) {
	                        if require_cuda_ntt() {
	                            return Err(format!(
	                                "icicle NTT selftest failed at log2={log_n}: {err}"
	                            ));
	                        }
	                        eprintln!(
	                            "[WARNING] icicle NTT selftest failed at log2={log_n}: {err}\n\
	                             Disabling PROXYZK_ICICLE_NTT and falling back to CPU FFT to keep proofs correct."
	                        );
	                        std::env::set_var("PROXYZK_ICICLE_NTT", "0");
	                    }
	                }
	            }
	            Ok(())
	        })
	        .clone()
	    }

    fn expected_omega(log_n: u32) -> Fr {
        let mut omega = Fr::ROOT_OF_UNITY;
        for _ in log_n..Fr::S {
            omega = omega.square();
        }
        omega
    }

    fn bitreverse_permute_fr(values: &mut [Fr], log_n: u32) {
        let n = values.len();
        if n == 0 || (1usize << log_n) != n {
            return;
        }
        for i in 0..n {
            let j = (i as u32).reverse_bits().wrapping_shr(32 - log_n) as usize;
            if j > i {
                values.swap(i, j);
            }
        }
    }

    fn to_icicle_scalar(fr: &Fr) -> IcicleScalarField {
        let bytes = fr.to_repr();
        IcicleScalarField::from_bytes_le(bytes.as_ref())
    }

    fn from_icicle_scalar(s: &IcicleScalarField) -> Fr {
        let bytes = s.to_bytes_le();
        let mut repr = <Fr as PrimeField>::Repr::default();
        let n = repr.as_ref().len().min(bytes.len());
        repr.as_mut()[..n].copy_from_slice(&bytes[..n]);
        Fr::from_repr(repr).unwrap_or(Fr::ZERO)
    }

    fn icicle_ntt_fr_inplace(a_fr: &mut [Fr], is_inverse: bool, log_n: u32) -> Result<(), String> {
        let mut buf_host: Vec<IcicleScalarField> = a_fr.iter().map(to_icicle_scalar).collect();
        // NOTE: `Vec<T>` is always treated as a host buffer by icicle-runtime. To ensure the CUDA backend is used
        // (and to avoid CPU-domain assertions / foreign exceptions), explicitly move the buffer to device memory.
        let mut buf_dev = DeviceVec::<IcicleScalarField>::from_host_slice(&buf_host);

        let mut cfg = NTTConfig::<IcicleScalarField>::default();
        cfg.ordering = env_ntt_ordering().unwrap_or(Ordering::kNN);
        let needs_bitreverse_fixup = matches!(cfg.ordering, Ordering::kNR);
        if !matches!(cfg.ordering, Ordering::kNN | Ordering::kNR) {
            return Err(format!("unsupported icicle NTT ordering {:?}", cfg.ordering));
        }
        if let Some(alg) = env_ntt_algorithm() {
            cfg.ext.set_int(CUDA_NTT_ALGORITHM, alg as i32);
        }

        let dir = if is_inverse { NTTDir::kInverse } else { NTTDir::kForward };
        let _ntt_guard = NTT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        ntt_inplace(buf_dev.as_mut_slice(), dir, &cfg).map_err(|e| format!("icicle ntt_inplace failed: {e}"))?;

        buf_dev
            .copy_to_host(buf_host.into_slice_mut())
            .map_err(|e| format!("icicle copy_to_host failed: {e}"))?;

        let mut n = 1u64;
        if let Some(v) = n.checked_shl(log_n) {
            n = v;
        } else {
            return Err("invalid log_n for size".to_string());
        }
        let n_fr = Fr::from(n);
        for (dst, src) in a_fr.iter_mut().zip(buf_host.iter()) {
            *dst = from_icicle_scalar(src);
            if is_inverse {
                // ICICLE's inverse NTT returns the *true* inverse (includes 1/n).
                // `halo2curves::fft::best_fft` expects the unscaled inverse, with 1/n applied by the caller.
                *dst *= n_fr;
            }
        }
        if needs_bitreverse_fixup {
            bitreverse_permute_fr(a_fr, log_n);
        }
        Ok(())
    }

    fn icicle_ntt_selftest(log_n: u32) -> Result<(), String> {
        use ff::PrimeField;

        if log_n > Fr::S {
            return Err("log_n exceeds 2-adicity".to_string());
        }
        let n = 1usize << log_n;
        let omega = expected_omega(log_n);
        let omega_inv = omega
            .invert()
            .into_option()
            .ok_or_else(|| "omega invert failed".to_string())?;

        let original: Vec<Fr> = (0..n as u64).map(|i| Fr::from(i.wrapping_mul(17).wrapping_add(3))).collect();

        // Forward
        let mut cpu = original.clone();
        let mut gpu = original.clone();
        cpu_best_fft(&mut cpu, omega, log_n);
        icicle_ntt_fr_inplace(&mut gpu, false, log_n)?;
        if cpu != gpu {
            return Err("forward FFT mismatch vs CPU".to_string());
        }

        // Inverse (unscaled)
        cpu_best_fft(&mut cpu, omega_inv, log_n);
        icicle_ntt_fr_inplace(&mut gpu, true, log_n)?;
        if cpu != gpu {
            return Err("inverse FFT mismatch vs CPU".to_string());
        }

        Ok(())
    }

	    pub(super) fn try_best_fft_bn254_fr<Scalar: Field, G: FftGroup<Scalar>>(
	        a: &mut [G],
	        omega: Scalar,
	        log_n: u32,
	    ) -> bool {
        if TypeId::of::<G>() != TypeId::of::<Fr>() || TypeId::of::<Scalar>() != TypeId::of::<Fr>() {
            return false;
        }
        if !icicle_fft_enabled() {
            return false;
        }
        let min_log2 = env_u32("PROXYZK_ICICLE_NTT_MIN_LOG2", 16, 10, 26);
        if log_n < min_log2 {
            return false;
        }

        // SAFETY: We just checked `Scalar == Fr`, so this read is sound for this instantiation.
        let omega_fr: Fr = unsafe { *(&omega as *const Scalar as *const Fr) };
        let expected = expected_omega(log_n);
        let expected_inv = expected.invert().unwrap_or(Fr::ZERO);
        let is_forward = omega_fr == expected;
        let is_inverse = omega_fr == expected_inv;
	        if !(is_forward || is_inverse) {
	            return false;
	        }

	        if let Err(err) = init_icicle_runtime_and_domain() {
	            if require_cuda_ntt() {
	                panic!(
	                    "PROXYZK_REQUIRE_CUDA_NTT=1 but icicle runtime/domain init failed: {err}"
	                );
	            }
	            return false;
	        }

	        // SAFETY: `G` is `Fr` so the layout matches.
	        let a_fr: &mut [Fr] = unsafe { std::slice::from_raw_parts_mut(a.as_mut_ptr() as *mut Fr, a.len()) };
	        match icicle_ntt_fr_inplace(a_fr, is_inverse, log_n) {
	            Ok(()) => true,
	            Err(err) => {
	                if require_cuda_ntt() {
	                    panic!("PROXYZK_REQUIRE_CUDA_NTT=1 but icicle ntt_inplace failed: {err}");
	                }
	                false
	            }
	        }
	    }
	}

/// Preflight helper for the proxyzk binary: tries to run the icicle NTT/FFT path once on bn254::Fr.
///
/// Returns `true` if the icicle FFT path is usable (i.e. it was selected and completed successfully),
/// otherwise `false` (including when PROXYZK_ICICLE_NTT is disabled or the active device is CPU).
#[cfg(feature = "icicle_fft")]
pub fn icicle_fft_preflight_bn254_fr(log_n: u32) -> bool {
    use ff::PrimeField;
    use halo2curves::bn256::Fr;

    fn omega_for_log_n(log_n: u32) -> Fr {
        let mut omega = Fr::ROOT_OF_UNITY;
        for _ in log_n..Fr::S {
            omega = omega.square();
        }
        omega
    }

    // Be intentionally a bit stricter than a single call:
    // - run forward+inverse multiple times,
    // - and also try a neighboring size (log_n+1) if valid.
    let mut sizes = vec![log_n];
    if log_n + 1 <= Fr::S {
        sizes.push(log_n + 1);
    }

    for log_n in sizes {
        if log_n > Fr::S {
            return false;
        }
        let n = 1usize << log_n;
        let omega = omega_for_log_n(log_n);
        let omega_inv = omega.invert().unwrap_or(Fr::ZERO);

        // Deterministic, non-trivial input.
        let mut a: Vec<Fr> = (0..n as u64).map(Fr::from).collect();
        for _ in 0..3 {
            if !icicle_fft::try_best_fft_bn254_fr(&mut a, omega, log_n) {
                return false;
            }
            if !icicle_fft::try_best_fft_bn254_fr(&mut a, omega_inv, log_n) {
                return false;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use ff::PrimeField;
    use halo2curves::bn256::Fr;

    fn omega_for_log_n(log_n: u32) -> Fr {
        let mut omega = Fr::ROOT_OF_UNITY;
        for _ in log_n..Fr::S {
            omega = omega.square();
        }
        omega
    }

    #[test]
    fn best_fft_matches_cpu_forward_and_inverse() {
        let log_n = 4u32;
        let n = 1usize << log_n;
        let omega = omega_for_log_n(log_n);

        let mut cpu: Vec<Fr> = (0..n as u64).map(Fr::from).collect();
        let mut wrapper = cpu.clone();

        cpu_best_fft(&mut cpu, omega, log_n);
        best_fft(&mut wrapper, omega, log_n);
        assert_eq!(cpu, wrapper);

        let inv = omega.invert().unwrap();
        cpu_best_fft(&mut cpu, inv, log_n);
        best_fft(&mut wrapper, inv, log_n);
        assert_eq!(cpu, wrapper);
    }

    #[test]
    fn best_fft_matches_cpu_multiple_sizes() {
        for log_n in 1u32..=10u32 {
            let n = 1usize << log_n;
            let omega = omega_for_log_n(log_n);

            let mut cpu: Vec<Fr> = (0..n as u64).map(Fr::from).collect();
            let mut wrapper = cpu.clone();

            cpu_best_fft(&mut cpu, omega, log_n);
            best_fft(&mut wrapper, omega, log_n);
            assert_eq!(cpu, wrapper, "forward mismatch at log_n={log_n}");

            let inv = omega.invert().unwrap();
            cpu_best_fft(&mut cpu, inv, log_n);
            best_fft(&mut wrapper, inv, log_n);
            assert_eq!(cpu, wrapper, "inverse mismatch at log_n={log_n}");
        }
    }

    #[test]
    fn unscaled_inverse_property_holds() {
        // `halo2curves::fft::best_fft` uses the unscaled inverse:
        // forward(omega) followed by inverse(omega^-1) yields `a * n`.
        for log_n in 1u32..=10u32 {
            let n = 1usize << log_n;
            let omega = omega_for_log_n(log_n);
            let inv = omega.invert().unwrap();

            let original: Vec<Fr> = (0..n as u64).map(|i| Fr::from(i * 17 + 3)).collect();
            let mut buf = original.clone();

            best_fft(&mut buf, omega, log_n);
            best_fft(&mut buf, inv, log_n);

            let n_fr = Fr::from(n as u64);
            for (i, (got, expected)) in buf.iter().zip(original.iter()).enumerate() {
                assert_eq!(*got, *expected * n_fr, "i={i} log_n={log_n}");
            }
        }
    }

    #[cfg(feature = "icicle_fft")]
    mod icicle_gpu_tests {
        use super::*;
        use std::sync::{Mutex, OnceLock};

        static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

        struct ScopedEnv {
            key: &'static str,
            prev: Option<String>,
        }

        impl ScopedEnv {
            fn set(key: &'static str, value: impl AsRef<str>) -> Self {
                let prev = std::env::var(key).ok();
                std::env::set_var(key, value.as_ref());
                Self { key, prev }
            }
        }

        impl Drop for ScopedEnv {
            fn drop(&mut self) {
                if let Some(prev) = self.prev.take() {
                    std::env::set_var(self.key, prev);
                } else {
                    std::env::remove_var(self.key);
                }
            }
        }

        fn should_run() -> bool {
            std::env::var("PROXYZK_TEST_ICICLE").ok().as_deref() == Some("1")
        }

        #[test]
        fn icicle_fft_matches_cpu_forward_and_inverse() {
            if !should_run() {
                // This test requires:
                // - icicle frontend libraries installed (ICICLE_FRONTEND_INSTALL_DIR),
                // - a non-CPU icicle device available,
                // - and an icicle backend loadable by `icicle_runtime::load_backend_from_env_or_default()`.
                return;
            }

            let _lock = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();

            // Enable GPU path and allow small sizes for this test.
            let _b = ScopedEnv::set("PROXYZK_GPU_BACKEND", "icicle");
            let _e = ScopedEnv::set("PROXYZK_ICICLE_NTT", "1");
            let _min = ScopedEnv::set("PROXYZK_ICICLE_NTT_MIN_LOG2", "4");
            let _max = ScopedEnv::set("PROXYZK_ICICLE_NTT_MAX_LOG2", "20");

            // Keep the test runtime reasonable; this still exercises "real" NTT sizes.
            // `log_n=18` covers the common "extended domain" sizes used by Halo2 PLONK (n * 4).
            for log_n in [4u32, 8u32, 12u32, 16u32, 18u32] {
                let n = 1usize << log_n;
                let omega = omega_for_log_n(log_n);
                let inv = omega.invert().unwrap();

                let original: Vec<Fr> = (0..n as u64).map(|i| Fr::from(i * 17 + 3)).collect();

                // Forward
                let mut cpu = original.clone();
                let mut gpu = original.clone();
                cpu_best_fft(&mut cpu, omega, log_n);
                let ok = super::super::icicle_fft::try_best_fft_bn254_fr(&mut gpu, omega, log_n);
                assert!(
                    ok,
                    "icicle FFT path unavailable (check icicle frontend/backend install and non-CPU device)"
                );
                assert_eq!(cpu, gpu, "forward mismatch at log_n={log_n}");

                // Inverse (unscaled)
                cpu_best_fft(&mut cpu, inv, log_n);
                let ok = super::super::icicle_fft::try_best_fft_bn254_fr(&mut gpu, inv, log_n);
                assert!(
                    ok,
                    "icicle FFT path unavailable (check icicle frontend/backend install and non-CPU device)"
                );
                assert_eq!(cpu, gpu, "inverse mismatch at log_n={log_n}");

                // Property: forward then inverse yields `a * n` (unscaled inverse semantics).
                let mut roundtrip = original.clone();
                let ok = super::super::icicle_fft::try_best_fft_bn254_fr(&mut roundtrip, omega, log_n);
                assert!(ok);
                let ok = super::super::icicle_fft::try_best_fft_bn254_fr(&mut roundtrip, inv, log_n);
                assert!(ok);

                let n_fr = Fr::from(n as u64);
                for (i, (got, expected)) in roundtrip.iter().zip(original.iter()).enumerate() {
                    assert_eq!(*got, *expected * n_fr, "i={i} log_n={log_n}");
                }
            }
        }
    }
}
