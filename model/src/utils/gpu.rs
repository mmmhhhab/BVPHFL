use std::env;

pub fn selected_gpu_backend() -> String {
    env::var("PROXYZK_GPU_BACKEND")
        .unwrap_or_else(|_| "cpu".to_string())
        .trim()
        .to_ascii_lowercase()
}

pub fn gpu_enabled() -> bool {
    let backend = selected_gpu_backend();
    backend != "cpu" && backend != "none" && !backend.is_empty()
}

/// ICICLE/GPU 运行提示（仅影响 prover 加速，不改变电路语义）：
///
/// - `PROXYZK_GPU_BACKEND=icicle`：启用 ICICLE prover engine（若无 GPU/驱动会自动回退 CPU）。
/// - `PROXYZK_ICICLE_DEVICE` / `PROXYZK_ICICLE_DEVICE_ID`：选择设备（默认优先非 CPU）。
/// - `PROXYZK_ICICLE_BASE_CACHE=1`：缓存 params 基点/拉格朗日基点的设备拷贝，减少重复传输（默认开启）。
/// - `PROXYZK_ICICLE_BASE_CACHE_CAP=4`：缓存条目上限（默认 4）。
/// - `PROXYZK_ICICLE_MSM_PRECOMPUTE_FACTOR=1|2|4|8...`：对常用 bases 做预计算以加速 MSM（默认 1，不预计算）。
/// - `PROXYZK_ICICLE_NTT=1`：启用 ICICLE NTT/FFT（需要编译启用 `--features gpu_icicle_fft`；默认关闭）。
/// - `PROXYZK_REQUIRE_CUDA_NTT=1`：严格模式：当显式请求 CUDA NTT/FFT 时，若 preflight 失败/回退将直接报错退出。
/// - `PROXYZK_ICICLE_PREFLIGHT_RETRIES=3` / `PROXYZK_ICICLE_PREFLIGHT_BACKOFF_MS=300`：license 抖动时的 preflight 重试次数与退避。
/// - `PROXYZK_ICICLE_PREFLIGHT_VERBOSE=1`：打印 preflight 子进程 stdout/stderr（默认静默）。
/// - 如缺少 `ICICLE_FRONTEND_INSTALL_DIR`：可运行 `bash model/scripts/install_icicle_frontend.sh` 下载预编译 frontend 库（无需 sudo）。
///
/// 注意：更深层 NTT/FFT 加速仍需要对 halo2 后端做更大范围改造；当前实现的重点是 MSM/base 传输开销。
pub fn _gpu_runtime_notes() {}

#[cfg(feature = "gpu_icicle")]
pub mod icicle {
    use super::selected_gpu_backend;
    use halo2_middleware::zal::impls::PlonkEngineConfig;
    use halo2_middleware::zal::traits::MsmAccel;
    use halo2curves::bn256::{Fq, G1Affine, G1};
    use halo2curves::ff::PrimeField;
    use halo2curves::group::prime::PrimeCurveAffine;
    use halo2curves::group::Group;
    use halo2curves::CurveAffine;
    use once_cell::sync::OnceCell;
    use sha2::{Digest, Sha256};
    use std::env;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use icicle_bn254::curve::{BaseField, G1Affine as IcicleG1Affine, G1Projective, ScalarField};
    use icicle_core::affine::Affine;
    use icicle_core::bignum::BigNum;
    use icicle_core::msm::{msm as icicle_msm, MSMConfig};
    use icicle_core::projective::Projective;
    use icicle_runtime::memory::{DeviceVec, HostOrDeviceSlice, HostSlice};
    use icicle_runtime::runtime::get_active_device;

    fn icicle_preflight_verbose() -> bool {
        env::var("PROXYZK_ICICLE_PREFLIGHT_VERBOSE")
            .ok()
            .map(|raw| {
                !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off" | "disable" | "disabled"
                )
            })
            .unwrap_or(false)
    }

    fn icicle_preflight_retries() -> usize {
        env::var("PROXYZK_ICICLE_PREFLIGHT_RETRIES")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map(|v| v.clamp(1, 50))
            .unwrap_or(3)
    }

    fn icicle_preflight_backoff_ms() -> u64 {
        env::var("PROXYZK_ICICLE_PREFLIGHT_BACKOFF_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(|v| v.clamp(0, 30_000))
            .unwrap_or(300)
    }

    fn maybe_preflight_cuda_or_fallback_to_cpu() {
        if env::var_os("PROXYZK_ICICLE_PROBE_CHILD").is_some() {
            return;
        }
        if env::var_os("PROXYZK_ICICLE_PREFLIGHT_DONE").is_some() {
            return;
        }
        let requested = env::var("PROXYZK_ICICLE_DEVICE")
            .ok()
            .unwrap_or_default()
            .trim()
            .to_string();
        let require_cuda_ntt = env::var("PROXYZK_REQUIRE_CUDA_NTT")
            .ok()
            .map(|raw| {
                !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off" | "disable" | "disabled"
                )
            })
            .unwrap_or(false);
        if requested.is_empty() {
            return;
        }
        if !requested.to_ascii_lowercase().starts_with("cuda") {
            return;
        }

        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(err) => {
                if require_cuda_ntt {
                    panic!(
	                        "PROXYZK_REQUIRE_CUDA_NTT=1: cannot locate current executable for icicle CUDA preflight ({err})"
	                    );
                }
                eprintln!(
	                    "⚠️  PROXYZK_ICICLE_DEVICE={requested} 已请求 CUDA，但无法定位当前可执行文件用于 CUDA preflight（{err}）；将回退 CPU 以避免进程 abort。"
	                );
                env::set_var("PROXYZK_ICICLE_DEVICE", "CPU");
                env::remove_var("PROXYZK_ICICLE_DEVICE_ID");
                return;
            }
        };

        let retries = icicle_preflight_retries();
        let mut status = None;
        for attempt in 1..=retries {
            let s = std::process::Command::new(&exe)
                .arg("__icicle_probe")
                .env("PROXYZK_ICICLE_PROBE_CHILD", "1")
                .stdout(if icicle_preflight_verbose() {
                    std::process::Stdio::inherit()
                } else {
                    std::process::Stdio::null()
                })
                .stderr(if icicle_preflight_verbose() {
                    std::process::Stdio::inherit()
                } else {
                    std::process::Stdio::null()
                })
                .status();
            match s {
                Ok(exit) if exit.success() => {
                    status = Some(Ok(exit));
                    break;
                }
                other => {
                    status = Some(other);
                    if attempt < retries {
                        std::thread::sleep(std::time::Duration::from_millis(
                            icicle_preflight_backoff_ms().saturating_mul(attempt as u64),
                        ));
                    }
                }
            }
        }
        let status = status.expect("icicle probe status set");

        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                if require_cuda_ntt {
                    panic!(
	                        "PROXYZK_REQUIRE_CUDA_NTT=1: icicle CUDA preflight failed (exit={s}). This usually indicates ICICLE_LICENSE checkout failure or a broken CUDA backend."
	                    );
                }
                eprintln!(
	                    "⚠️  icicle CUDA preflight 失败（exit={s}）。这通常表示 ICICLE_LICENSE 无权限/checkout 失败或 CUDA backend 环境异常。\n\
	                     将忽略 PROXYZK_ICICLE_DEVICE={requested} 并回退到 CPU（避免 foreign exception 导致进程 abort）。"
	                );
                env::set_var("PROXYZK_ICICLE_DEVICE", "CPU");
                env::remove_var("PROXYZK_ICICLE_DEVICE_ID");
            }
            Err(err) => {
                if require_cuda_ntt {
                    panic!(
	                        "PROXYZK_REQUIRE_CUDA_NTT=1: icicle CUDA preflight could not execute ({err})"
	                    );
                }
                eprintln!(
	                    "⚠️  icicle CUDA preflight 无法执行（{err}）。将忽略 PROXYZK_ICICLE_DEVICE={requested} 并回退到 CPU（避免进程 abort）。"
	                );
                env::set_var("PROXYZK_ICICLE_DEVICE", "CPU");
                env::remove_var("PROXYZK_ICICLE_DEVICE_ID");
            }
        }
    }

    fn init_icicle_runtime() -> Result<(), String> {
        static INIT: OnceCell<Result<(), String>> = OnceCell::new();
        INIT.get_or_init(|| {
	            maybe_preflight_cuda_or_fallback_to_cpu();
	            icicle_runtime::runtime::ensure_initialized_from_env_or_default()
	                .map_err(|e| format!("icicle ensure_initialized_from_env_or_default failed: {e}"))?;

	            let devices = icicle_runtime::get_registered_devices()
	                .map_err(|e| format!("icicle get_registered_devices failed: {e:?}"))?;

	            static PRINTED: AtomicBool = AtomicBool::new(false);
	            if !PRINTED.swap(true, Ordering::Relaxed) {
	                let backend_dir = env::var("ICICLE_BACKEND_INSTALL_DIR").unwrap_or_else(|_| "<unset>".to_string());
	                let active = get_active_device().ok();
	                let (active_type, active_id) = active
	                    .as_ref()
	                    .map(|d| (d.get_device_type(), d.id))
	                    .unwrap_or_else(|| ("<unknown>".to_string(), -1));
	                let requested = env::var("PROXYZK_ICICLE_DEVICE")
	                    .ok()
	                    .unwrap_or_default()
	                    .trim()
	                    .to_string();
	                let require_cuda_ntt = env::var("PROXYZK_REQUIRE_CUDA_NTT")
	                    .ok()
	                    .map(|raw| {
	                        !matches!(
	                            raw.trim().to_ascii_lowercase().as_str(),
	                            "0" | "false" | "no" | "off" | "disable" | "disabled"
	                        )
	                    })
	                    .unwrap_or(false);
	                if require_cuda_ntt
	                    && requested.to_ascii_lowercase().starts_with("cuda")
	                    && active_type.trim().eq_ignore_ascii_case("cpu")
	                {
	                    return Err(format!(
	                        "PROXYZK_REQUIRE_CUDA_NTT=1: requested {requested} but icicle active device is CPU:{active_id}"
	                    ));
	                }
	                let dev_count = icicle_runtime::get_device_count().ok();
	                let requested_id = env::var("PROXYZK_ICICLE_DEVICE_ID").ok().map(|v| v.trim().to_string()).unwrap_or_default();
	                let requested_note = if requested.is_empty() && requested_id.is_empty() {
	                    "requested=<auto>".to_string()
	                } else if requested_id.is_empty() {
	                    format!("requested={requested}")
                } else if requested.is_empty() {
                    format!("requested=<auto>:{requested_id}")
                } else {
                    format!("requested={requested}:{requested_id}")
                };
                eprintln!(
                    "⚡ icicle init OK: {requested_note}, active={active_type}:{active_id}, devices={devices:?}, count={dev_count:?}, backend_dir={backend_dir}"
                );
            }
            Ok(())
        })
        .clone()
    }

    fn icicle_precompute_factor() -> usize {
        env::var("PROXYZK_ICICLE_MSM_PRECOMPUTE_FACTOR")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|v| *v >= 1)
            .map(|v| v.min(16))
            .unwrap_or(1)
    }

    fn icicle_base_cache_capacity() -> usize {
        env::var("PROXYZK_ICICLE_BASE_CACHE_CAP")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|v| *v >= 1)
            .map(|v| v.min(64))
            .unwrap_or(4)
    }

    fn icicle_base_cache_enabled() -> bool {
        env::var("PROXYZK_ICICLE_BASE_CACHE")
            .ok()
            .map(|raw| {
                !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off" | "disable" | "disabled"
                )
            })
            .unwrap_or(true)
    }

    fn is_cpu_device() -> bool {
        match get_active_device() {
            Ok(dev) => dev.get_device_type().trim().eq_ignore_ascii_case("cpu"),
            Err(_) => false,
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct BaseKey {
        len: usize,
        fingerprint: [u8; 32],
        precompute_factor: usize,
    }

    #[derive(Clone)]
    struct CachedBases {
        points_device: Arc<DeviceVec<IcicleG1Affine>>,
    }

    static BASE_CACHE: OnceCell<Mutex<std::collections::HashMap<BaseKey, Arc<CachedBases>>>> =
        OnceCell::new();

    fn base_cache() -> &'static Mutex<std::collections::HashMap<BaseKey, Arc<CachedBases>>> {
        BASE_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
    }

    fn fingerprint_bases(points: &[G1Affine]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update((points.len() as u64).to_le_bytes());
        let head = points.len().min(2);
        for i in 0..head {
            let p = &points[i];
            if bool::from(p.is_identity()) {
                hasher.update([0u8]);
                continue;
            }
            let coords = p.coordinates().expect("non-identity has coords");
            hasher.update(coords.x().to_bytes());
            hasher.update(coords.y().to_bytes());
        }
        let tail = points.len().min(2);
        for i in 0..tail {
            let p = &points[points.len() - 1 - i];
            if bool::from(p.is_identity()) {
                hasher.update([0u8]);
                continue;
            }
            let coords = p.coordinates().expect("non-identity has coords");
            hasher.update(coords.x().to_bytes());
            hasher.update(coords.y().to_bytes());
        }
        hasher.finalize().into()
    }

    fn fq_from_le_bytes(bytes: &[u8; 32]) -> Result<Fq, String> {
        let maybe = Fq::from_bytes(bytes);
        if bool::from(maybe.is_some()) {
            Ok(maybe.unwrap())
        } else {
            Err("invalid Fq bytes".to_string())
        }
    }

    fn g1_from_icicle_affine(aff: &IcicleG1Affine) -> Result<G1, String> {
        if aff.x == BaseField::zero() && aff.y == BaseField::zero() {
            return Ok(G1::identity());
        }
        let x_bytes = aff.x.to_bytes_le();
        let y_bytes = aff.y.to_bytes_le();
        let mut x_arr = [0u8; 32];
        let mut y_arr = [0u8; 32];
        x_arr.copy_from_slice(&x_bytes[..32]);
        y_arr.copy_from_slice(&y_bytes[..32]);
        let x = fq_from_le_bytes(&x_arr)?;
        let y = fq_from_le_bytes(&y_arr)?;
        let maybe = G1Affine::from_xy(x, y);
        if bool::from(maybe.is_some()) {
            Ok(maybe.unwrap().to_curve())
        } else {
            Err("invalid affine point".to_string())
        }
    }

    fn to_icicle_scalar(fr: &<G1Affine as PrimeCurveAffine>::Scalar) -> ScalarField {
        // halo2curves bn256 is little-endian; icicle expects little-endian limbs.
        let bytes = fr.to_repr();
        ScalarField::from_bytes_le(bytes.as_ref())
    }

    fn to_icicle_affine(point: &G1Affine) -> IcicleG1Affine {
        if bool::from(point.is_identity()) {
            return IcicleG1Affine::zero();
        }
        let coords = point.coordinates().expect("non-identity has coords");
        let x_bytes = coords.x().to_bytes();
        let y_bytes = coords.y().to_bytes();
        let x = BaseField::from_bytes_le(&x_bytes);
        let y = BaseField::from_bytes_le(&y_bytes);
        IcicleG1Affine { x, y }
    }

    #[derive(Clone, Default)]
    pub struct IcicleBn254MsmAccel;

    impl MsmAccel<G1Affine> for IcicleBn254MsmAccel {
        fn msm(&self, coeffs: &[<G1Affine as PrimeCurveAffine>::Scalar], base: &[G1Affine]) -> G1 {
            if coeffs.is_empty() || base.is_empty() {
                return G1::identity();
            }
            if selected_gpu_backend() != "icicle" {
                return halo2curves::msm::msm_best(coeffs, base);
            }
            if let Err(err) = init_icicle_runtime() {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    eprintln!("⚠️  icicle init failed; falling back to CPU msm: {err}");
                }
                return halo2curves::msm::msm_best(coeffs, base);
            }
            if is_cpu_device() {
                return halo2curves::msm::msm_best(coeffs, base);
            }

            let scalars: Vec<ScalarField> = coeffs.iter().map(to_icicle_scalar).collect();
            let precompute_factor = icicle_precompute_factor();
            let key = BaseKey {
                len: base.len(),
                fingerprint: fingerprint_bases(base),
                precompute_factor,
            };
            let points_device = if icicle_base_cache_enabled() {
                if let Ok(mut cache) = base_cache().lock() {
                    if let Some(found) = cache.get(&key) {
                        found.points_device.clone()
                    } else {
                        let host_points: Vec<IcicleG1Affine> =
                            base.iter().map(to_icicle_affine).collect();
                        let mut device_points =
                            DeviceVec::<IcicleG1Affine>::from_host_slice(&host_points);
                        if precompute_factor > 1 {
                            let mut cfg = MSMConfig::default();
                            cfg.precompute_factor = precompute_factor as i32;
                            cfg.are_scalars_montgomery_form = false;
                            cfg.are_bases_montgomery_form = false;
                            cfg.is_async = false;
                            let mut precomputed = DeviceVec::<IcicleG1Affine>::malloc(
                                host_points.len() * precompute_factor,
                            );
                            if icicle_core::msm::precompute_bases::<G1Projective>(
                                &device_points,
                                &cfg,
                                precomputed.as_mut_slice(),
                            )
                            .is_ok()
                            {
                                device_points = precomputed;
                            } else {
                                // fallback: keep non-precomputed bases
                                // (still cached, but cfg.precompute_factor below will be set to 1)
                            }
                        }
                        let device_points = Arc::new(device_points);
                        let cached = Arc::new(CachedBases {
                            points_device: device_points.clone(),
                        });
                        cache.insert(key.clone(), cached);
                        let cap = icicle_base_cache_capacity();
                        if cache.len() > cap {
                            if let Some(evict) = cache.keys().next().cloned() {
                                cache.remove(&evict);
                            }
                        }
                        device_points
                    }
                } else {
                    let host_points: Vec<IcicleG1Affine> =
                        base.iter().map(to_icicle_affine).collect();
                    Arc::new(DeviceVec::<IcicleG1Affine>::from_host_slice(&host_points))
                }
            } else {
                let host_points: Vec<IcicleG1Affine> = base.iter().map(to_icicle_affine).collect();
                Arc::new(DeviceVec::<IcicleG1Affine>::from_host_slice(&host_points))
            };

            let mut results = vec![G1Projective::zero(); 1];
            let mut cfg = MSMConfig::default();
            // Only enable precompute mode if we actually have precomputed points in cache.
            cfg.precompute_factor =
                if precompute_factor > 1 && points_device.len() == base.len() * precompute_factor {
                    precompute_factor as i32
                } else {
                    1
                };
            cfg.are_scalars_montgomery_form = false;
            cfg.are_bases_montgomery_form = false;
            cfg.is_async = false;

            let scalars_h = HostSlice::from_slice(&scalars);
            let results_h = HostSlice::from_mut_slice(&mut results);

            if let Err(err) =
                icicle_msm::<G1Projective>(scalars_h, &*points_device, &cfg, results_h)
            {
                eprintln!("⚠️  icicle msm failed; falling back to CPU msm: {err:?}");
                return halo2curves::msm::msm_best(coeffs, base);
            }
            let aff: IcicleG1Affine = results[0].to_affine();
            g1_from_icicle_affine(&aff).unwrap_or_else(|err| {
                eprintln!("⚠️  icicle result conversion failed; falling back to identity: {err}");
                G1::identity()
            })
        }

        type CoeffsDescriptor<'c> = &'c [<G1Affine as PrimeCurveAffine>::Scalar];
        type BaseDescriptor<'b> = &'b [G1Affine];

        fn get_coeffs_descriptor<'c>(
            &self,
            coeffs: &'c [<G1Affine as PrimeCurveAffine>::Scalar],
        ) -> Self::CoeffsDescriptor<'c> {
            coeffs
        }

        fn get_base_descriptor<'b>(&self, base: &'b [G1Affine]) -> Self::BaseDescriptor<'b> {
            base
        }

        fn msm_with_cached_scalars(
            &self,
            coeffs: &Self::CoeffsDescriptor<'_>,
            base: &[G1Affine],
        ) -> G1 {
            self.msm(coeffs, base)
        }

        fn msm_with_cached_base(
            &self,
            coeffs: &[<G1Affine as PrimeCurveAffine>::Scalar],
            base: &Self::BaseDescriptor<'_>,
        ) -> G1 {
            self.msm(coeffs, base)
        }

        fn msm_with_cached_inputs(
            &self,
            coeffs: &Self::CoeffsDescriptor<'_>,
            base: &Self::BaseDescriptor<'_>,
        ) -> G1 {
            self.msm(coeffs, base)
        }
    }

    pub fn build_plonk_engine_bn256(
    ) -> halo2_middleware::zal::impls::PlonkEngine<G1Affine, IcicleBn254MsmAccel> {
        PlonkEngineConfig::new()
            .set_curve::<G1Affine>()
            .set_msm(IcicleBn254MsmAccel::default())
            .build()
    }
}

#[cfg(not(feature = "gpu_icicle"))]
pub mod icicle {
    use halo2curves::bn256::G1Affine;
    pub fn build_plonk_engine_bn256() -> Option<()> {
        let _ = std::marker::PhantomData::<G1Affine>;
        None
    }
}
