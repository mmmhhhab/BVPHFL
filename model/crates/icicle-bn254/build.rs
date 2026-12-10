use std::{env, path::PathBuf};

fn dir_has_all(dir: &PathBuf, files: &[&str]) -> bool {
    files.iter().all(|name| dir.join(name).exists())
}

fn discover_install_dir() -> Option<String> {
    let required = ["libicicle_field_bn254.so", "libicicle_curve_bn254.so"];
    for key in ["PROXYZK_ICICLE_FRONTEND_INSTALL_DIR", "ICICLE_FRONTEND_INSTALL_DIR"] {
        if let Ok(path) = env::var(key) {
            let trimmed = path.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            let dir = PathBuf::from(trimmed);
            if dir_has_all(&dir, &required) {
                return Some(dir.to_string_lossy().into_owned());
            }
        }
    }

    if let Ok(raw) = env::var("LD_LIBRARY_PATH") {
        for entry in raw.split(':') {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let dir = PathBuf::from(entry);
            if dir_has_all(&dir, &required) {
                return Some(dir.to_string_lossy().into_owned());
            }
        }
    }

    let home = env::var("HOME").ok().map(PathBuf::from)?;
    let candidates = [
        home.join(".cache/proxyzk/icicle/lib"),
        home.join(".cache/proxyzk/icicle/frontend/lib"),
        home.join(".local/icicle/lib"),
        home.join(".local/icicle/frontend/lib"),
    ];
    for dir in candidates {
        if dir_has_all(&dir, &required) {
            return Some(dir.to_string_lossy().into_owned());
        }
    }

    let versioned_root = home.join(".cache/proxyzk/icicle");
    if let Ok(entries) = std::fs::read_dir(&versioned_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let dir = path.join("icicle/lib");
            if dir_has_all(&dir, &required) {
                return Some(dir.to_string_lossy().into_owned());
            }
        }
    }

    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=ICICLE_FRONTEND_INSTALL_DIR");
    println!("cargo:rerun-if-env-changed=PROXYZK_ICICLE_FRONTEND_INSTALL_DIR");
    println!("cargo:rerun-if-env-changed=LD_LIBRARY_PATH");
    let Some(path) = discover_install_dir() else {
        panic!(
            "Vendored icicle wrapper crates: building icicle from source is disabled.\n\
             Please install icicle frontend libraries and set ICICLE_FRONTEND_INSTALL_DIR (or PROXYZK_ICICLE_FRONTEND_INSTALL_DIR)\n\
             to the directory that contains libicicle_field_bn254.so / libicicle_curve_bn254.so.\n\
             Tip: run `bash model/scripts/install_icicle_frontend.sh` to download a prebuilt release into ~/.cache/proxyzk/icicle/."
        );
    };

    println!("cargo:rustc-link-search={}", path);
    println!("cargo:rustc-link-lib=icicle_field_bn254");
    println!("cargo:rustc-link-lib=icicle_curve_bn254");
    println!("cargo:rustc-link-lib=icicle_hash");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path);
}
