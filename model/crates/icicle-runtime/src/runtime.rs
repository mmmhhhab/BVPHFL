use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::Path;

use crate::device::{Device, DeviceProperties};
use crate::errors::{eIcicleError, IcicleError};
use crate::stream::IcicleStream;
use once_cell::sync::OnceCell;

pub type IcicleStreamHandle = *mut c_void;

extern "C" {
    fn icicle_load_backend(path: *const c_char, is_recursive: bool) -> eIcicleError;
    fn icicle_load_backend_from_env_or_default() -> eIcicleError;
    fn icicle_set_device(device: &Device) -> eIcicleError;
    fn icicle_set_default_device(device: &Device) -> eIcicleError;
    fn icicle_get_active_device(device: &mut Device) -> eIcicleError;
    fn icicle_is_host_memory(ptr: *const c_void) -> eIcicleError;
    fn icicle_is_active_device_memory(ptr: *const c_void) -> eIcicleError;
    fn icicle_get_device_count(device_count: &mut i32) -> eIcicleError;
    fn icicle_is_device_available(device: &Device) -> eIcicleError;
    pub fn icicle_malloc(ptr: *mut *mut c_void, size: usize) -> eIcicleError;
    pub fn icicle_malloc_async(ptr: *mut *mut c_void, size: usize, stream: IcicleStreamHandle) -> eIcicleError;
    pub fn icicle_free(ptr: *mut c_void) -> eIcicleError;
    pub fn icicle_free_async(ptr: *mut c_void, stream: IcicleStreamHandle) -> eIcicleError;
    fn icicle_get_available_memory(total: *mut usize, free: *mut usize) -> eIcicleError;
    pub fn icicle_copy_to_host(dst: *mut c_void, src: *const c_void, size: usize) -> eIcicleError;
    pub fn icicle_copy_to_host_async(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        stream: IcicleStreamHandle,
    ) -> eIcicleError;
    pub fn icicle_copy_to_device(dst: *mut c_void, src: *const c_void, size: usize) -> eIcicleError;
    pub fn icicle_copy_to_device_async(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        stream: IcicleStreamHandle,
    ) -> eIcicleError;
    pub fn icicle_copy(dst: *mut c_void, src: *const c_void, size: usize) -> eIcicleError;
    pub fn icicle_copy_async(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        stream: IcicleStreamHandle,
    ) -> eIcicleError;
    pub fn icicle_create_stream(stream: *mut IcicleStreamHandle) -> eIcicleError;
    pub fn icicle_destroy_stream(stream: IcicleStreamHandle) -> eIcicleError;
    pub fn icicle_stream_synchronize(stream: IcicleStreamHandle) -> eIcicleError;
    fn icicle_device_synchronize() -> eIcicleError;
    fn icicle_get_device_properties(properties: *mut DeviceProperties) -> eIcicleError;
    fn icicle_get_registered_devices(output: *mut c_char, output_size: usize) -> eIcicleError;
    fn icicle_memset(ptr: *mut c_void, value: i32, size: usize) -> eIcicleError;
    fn icicle_memset_async(ptr: *mut c_void, value: i32, size: usize, stream: IcicleStreamHandle) -> eIcicleError;
}

fn maybe_set_backend_install_dir_from_env() {
    if std::env::var_os("ICICLE_BACKEND_INSTALL_DIR").is_some() {
        return;
    }

    fn try_set_backend_dir(dir: &Path) -> bool {
        if dir.as_os_str().is_empty() {
            return false;
        }
        // If the path already points to ".../backend", accept it.
        if dir.is_dir()
            && dir
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("backend"))
                .unwrap_or(false)
        {
            std::env::set_var("ICICLE_BACKEND_INSTALL_DIR", dir);
            return true;
        }
        // Otherwise treat it as a "lib dir" and look for "<lib>/backend".
        let backend = dir.join("backend");
        if backend.is_dir() {
            std::env::set_var("ICICLE_BACKEND_INSTALL_DIR", backend);
            return true;
        }
        false
    }

    // 1) Prefer explicit frontend env vars (printed by install script).
    for key in ["PROXYZK_ICICLE_FRONTEND_INSTALL_DIR", "ICICLE_FRONTEND_INSTALL_DIR"] {
        if let Ok(raw) = std::env::var(key) {
            let raw = raw.trim();
            if raw.is_empty() {
                continue;
            }
            let dir = Path::new(raw);
            if try_set_backend_dir(dir) {
                return;
            }
        }
    }

    // 2) Fall back to searching LD_LIBRARY_PATH for a lib dir that has "backend/" next to it.
    // This covers the common case where users only export LD_LIBRARY_PATH for dynamic linking.
    if let Ok(raw) = std::env::var("LD_LIBRARY_PATH") {
        for entry in raw.split(':') {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let dir = Path::new(entry);
            // Heuristic: prefer dirs that actually look like an icicle lib dir.
            let looks_like_icicle_lib_dir =
                dir.join("libicicle_device.so").is_file() || dir.join("libicicle_hash.so").is_file();
            if looks_like_icicle_lib_dir && try_set_backend_dir(dir) {
                return;
            }
            // Otherwise, still allow "<dir>/backend" if present.
            if try_set_backend_dir(dir) {
                return;
            }
        }
    }
}

pub fn load_backend_from_env_or_default() -> Result<(), IcicleError> {
    maybe_set_backend_install_dir_from_env();
    let hint = if std::env::var_os("ICICLE_BACKEND_INSTALL_DIR").is_none() {
        "Failed to load icicle backend: ICICLE_BACKEND_INSTALL_DIR is not set. \
Set ICICLE_BACKEND_INSTALL_DIR=<ICICLE_FRONTEND_INSTALL_DIR>/backend (e.g. ~/.cache/proxyzk/icicle/.../icicle/lib/backend), \
or export ICICLE_FRONTEND_INSTALL_DIR/PROXYZK_ICICLE_FRONTEND_INSTALL_DIR so it can be auto-derived."
            .to_string()
    } else {
        "Failed to load icicle backend from env/default backend dirs.".to_string()
    };
    unsafe { icicle_load_backend_from_env_or_default().wrap_err_msg(hint) }
}

fn normalize_device_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("cpu") {
        return "CPU".to_string();
    }
    if trimmed.eq_ignore_ascii_case("cuda") || trimmed.eq_ignore_ascii_case("gpu") {
        return "CUDA".to_string();
    }
    trimmed.to_string()
}

fn desired_device_from_env(registered_devices: &[String]) -> (String, i32) {
    let mut desired_type: Option<String> = None;
    let mut desired_id: Option<i32> = None;

    if let Ok(raw) = std::env::var("PROXYZK_ICICLE_DEVICE") {
        let raw = raw.trim();
        if !raw.is_empty() {
            if let Some((t, id)) = raw.split_once(':') {
                desired_type = Some(normalize_device_type(t));
                desired_id = id.trim().parse::<i32>().ok();
            } else {
                desired_type = Some(normalize_device_type(raw));
            }
        }
    }
    if desired_id.is_none() {
        desired_id = std::env::var("PROXYZK_ICICLE_DEVICE_ID")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok());
    }

    let chosen_type = if let Some(t) = desired_type {
        t
    } else {
        // Auto-selection heuristic:
        // - If CUDA is available but no explicit license hint is configured, prefer CPU to avoid
        //   triggering a CUDA license checkout that may abort the process (foreign C++ exception).
        let has_cuda = registered_devices.iter().any(|d| d.as_str() == "CUDA");
        let license_hint = std::env::var("ICICLE_LICENSE")
            .ok()
            .map(|v| v.trim().to_string())
            .unwrap_or_default();
        let license_hint_set = !license_hint.is_empty();
        if has_cuda && !license_hint_set {
            "CPU".to_string()
        } else {
        registered_devices
            .iter()
            .find(|name| name.as_str() != "CPU")
            .cloned()
            .unwrap_or_else(|| "CPU".to_string())
        }
    };
    let chosen_id = desired_id.unwrap_or(0);
    (chosen_type, chosen_id)
}

/// Load icicle backend (from env/default) and set the active device once per process.
///
/// This is intentionally centralized to avoid multiple crates racing on backend initialization
/// (which can trigger foreign-exception aborts if the underlying C++ throws across FFI).
pub fn ensure_initialized_from_env_or_default() -> Result<(), IcicleError> {
    static INIT: OnceCell<Result<(), IcicleError>> = OnceCell::new();
    INIT.get_or_init(|| {
        load_backend_from_env_or_default()?;
        let devices = get_registered_devices()?;
        let (device_type, device_id) = desired_device_from_env(&devices);
        if device_type.as_str() == "CPU"
            && devices.iter().any(|d| d.as_str() == "CUDA")
            && std::env::var("PROXYZK_ICICLE_DEVICE")
                .ok()
                .map(|v| v.trim().is_empty())
                .unwrap_or(true)
            && std::env::var("ICICLE_LICENSE")
                .ok()
                .map(|v| v.trim().is_empty())
                .unwrap_or(true)
        {
            eprintln!(
                "[WARNING] ICICLE_LICENSE 未设置：检测到 CUDA 设备但将自动选择 CPU 以避免 CUDA license checkout 导致进程 abort。\n\
                 如需启用 CUDA，请设置 ICICLE_LICENSE=<你的 license server/配置> 并显式指定 PROXYZK_ICICLE_DEVICE=CUDA。"
            );
        }
        let device = Device::new(&device_type, device_id);
        // `icicle_set_device` is thread-local; ensure new worker threads (rayon etc.) inherit
        // the same default device to avoid mixed CPU/CUDA execution and hard aborts.
        set_default_device(&device)?;
        set_device(&device)?;
        Ok(())
    })
    .clone()
}

pub fn load_backend(path: &str) -> Result<(), IcicleError> {
    let c_path = CString::new(path).unwrap();
    unsafe { icicle_load_backend(c_path.as_ptr(), true).wrap() }
}

pub fn load_backend_non_recursive(path: &str) -> Result<(), IcicleError> {
    let c_path = CString::new(path).unwrap();
    unsafe { icicle_load_backend(c_path.as_ptr(), false).wrap() }
}

pub fn set_device(device: &Device) -> Result<(), IcicleError> {
    unsafe { icicle_set_device(device).wrap() }
}

pub fn set_default_device(device: &Device) -> Result<(), IcicleError> {
    unsafe { icicle_set_default_device(device).wrap() }
}

pub fn get_active_device() -> Result<Device, IcicleError> {
    let mut device: Device = Device::new("invalid", -1);
    unsafe { icicle_get_active_device(&mut device).wrap_value(device) }
}

pub fn is_host_memory(ptr: *const c_void) -> bool {
    unsafe { eIcicleError::Success == icicle_is_host_memory(ptr) }
}

pub fn is_active_device_memory(ptr: *const c_void) -> bool {
    unsafe { eIcicleError::Success == icicle_is_active_device_memory(ptr) }
}

pub fn get_device_count() -> Result<i32, IcicleError> {
    let mut device_count = 0;
    unsafe { icicle_get_device_count(&mut device_count).wrap_value(device_count) }
}

pub fn is_device_available(device: &Device) -> bool {
    let err = unsafe { icicle_is_device_available(device) };
    err == eIcicleError::Success
}

pub fn get_available_memory() -> Result<(usize, usize), IcicleError> {
    let mut total: usize = 0;
    let mut free: usize = 0;
    unsafe { icicle_get_available_memory(&mut total, &mut free).wrap_value((total, free)) }
}

pub fn device_synchronize() -> Result<(), IcicleError> {
    unsafe { icicle_device_synchronize().wrap() }
}

pub fn get_device_properties() -> Result<DeviceProperties, IcicleError> {
    let mut properties = DeviceProperties {
        using_host_memory: false,
        num_memory_regions: 0,
        supports_pinned_memory: false,
    };
    unsafe { icicle_get_device_properties(&mut properties).wrap_value(properties) }
}

pub fn get_registered_devices() -> Result<Vec<String>, IcicleError> {
    const BUFFER_SIZE: usize = 256;
    let mut buffer = vec![0 as c_char; BUFFER_SIZE];

    unsafe {
        let result = icicle_get_registered_devices(buffer.as_mut_ptr(), BUFFER_SIZE);
        result.wrap()?;

        let c_str = CStr::from_ptr(buffer.as_ptr());
        let str_slice: &str = c_str
            .to_str()
            .unwrap();
        let devices: Vec<String> = str_slice
            .split(',')
            .map(|s| s.to_string())
            .collect();
        Ok(devices)
    }
}

// This function pre-allocates default memory pool and warms the GPU up
// so that subsequent memory allocations and other calls are not slowed down
pub fn warmup(stream: &IcicleStream) -> Result<(), IcicleError> {
    let mut device_ptr: *mut c_void = std::ptr::null_mut();
    let free_memory: usize = 1 << 28;
    unsafe {
        icicle_malloc_async(&mut device_ptr, free_memory >> 1, stream.handle).wrap()?;
        icicle_free_async(device_ptr, stream.handle).wrap()
    }
}

pub fn memset(ptr: *mut c_void, value: i32, size: usize) -> Result<(), IcicleError> {
    unsafe { icicle_memset(ptr, value, size).wrap() }
}

pub fn memset_async(ptr: *mut c_void, value: i32, size: usize, stream: *mut c_void) -> Result<(), IcicleError> {
    unsafe { icicle_memset_async(ptr, value, size, stream).wrap() }
}
