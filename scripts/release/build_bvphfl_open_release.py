#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
RELEASE_STEM = "BVPHFL_open_release"
OPEN_DATASETS = [
    "fed_maternal_health_4c",
    "fed_maternal_health_8c",
    "fed_maternal_health_16c",
    "fed_maternal_health_32c",
    "fed_maternal_health_50c",
]
MANIFEST_ONLY_DATASETS = [
    "fed_ctu_uhb_ctg_4c",
    "fed_ctu_uhb_ctg_8c",
    "fed_ctu_uhb_ctg_16c",
    "fed_ninfea_4c",
    "fed_ninfea_8c",
    "fed_ninfea_16c",
    "fed_ppg_dalia_female_4c",
    "fed_ppg_dalia_female_8c",
    "fed_ppg_dalia_female_16c",
    "fed_wesad_female_3c",
]
TOP_LEVEL_FILES = [
    "run_exp.py",
    "trainer.py",
    "client.py",
    "model.py",
    "utils.py",
    "chain_comm.py",
    "privacy_utils.py",
    "onnx_export_utils.py",
    "onnx_witness_generator.py",
    "stage_spec_utils.py",
    "run_chain_agg_verify.sh",
    "run_exp.sh",
    "run_patch_proofs.sh",
    "run_staged_inference.sh",
    "HAM10000.sh",
    "download_data.sh",
    "download_ham10000.sh",
]
TOP_LEVEL_DIRS = [
    "docs",
    "examples",
    "paper_configs",
    "scripts",
]
MODEL_EXCLUDE_DIRS = {
    "target",
    ".cargo_target",
    ".local_build",
    ".local_target",
    ".rustc_tmp",
    ".tmp",
    ".tmp_build",
    "params",
    "key_cache",
    "key_cache_test",
    "key_cache_test2",
    "logs",
    "model",
    "proof",
    "proofs",
    "tmp",
    "__pycache__",
    "...",
    "…",
}
MODEL_ROOT_EXCLUDE_PREFIXES = ("proof",)
GENERIC_EXCLUDE_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".idea",
    ".vscode",
    ".git",
    ".agents",
}
GENERIC_EXCLUDE_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".zip",
    ".proof",
    ".bin",
}
GENERIC_EXCLUDE_NAMES = {
    ".DS_Store",
}
GENERIC_EXCLUDE_PATTERNS = (
    "trainer.py.bak",
    "*.backup",
    "*.bak",
    "seed_*_client_*.txt",
    "_tmp_snark-verifier-solc-*",
)
RAW_SOURCE_LISTS = [
    ("datasets/CTU_UHB_CTG_raw/ctu_urls.txt", "datasets/rebuild_sources/ctu_urls.txt"),
    ("datasets/NInFEA_raw/ninfea_urls.txt", "datasets/rebuild_sources/ninfea_urls.txt"),
]


@dataclass
class ReleaseSummary:
    release_dir: Path
    zip_path: Path
    file_count: int


def should_skip_name(name: str) -> bool:
    path = Path(name)
    if name in GENERIC_EXCLUDE_NAMES:
        return True
    if path.suffix in GENERIC_EXCLUDE_SUFFIXES:
        return True
    for pattern in GENERIC_EXCLUDE_PATTERNS:
        if path.match(pattern):
            return True
    return False


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path) -> None:
    if src.is_symlink() or not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path, *, exclude_dirs: set[str] | None = None) -> None:
    exclude_dirs = exclude_dirs or set()
    for root, dirs, files in os.walk(src):
        root_path = Path(root)
        rel_root = root_path.relative_to(src)
        dirs[:] = [d for d in dirs if d not in exclude_dirs and d not in GENERIC_EXCLUDE_DIRS]
        if src == ROOT / "model" and rel_root == Path("."):
            dirs[:] = [d for d in dirs if not d.startswith(MODEL_ROOT_EXCLUDE_PREFIXES)]
        out_root = dst / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            if should_skip_name(file_name):
                continue
            src_file = root_path / file_name
            if src_file.is_symlink() or not src_file.exists():
                continue
            rel_file = src_file.relative_to(src)
            copy_file(src_file, dst / rel_file)


def sanitize_manifest(src: Path, dst: Path, *, include_data: bool) -> None:
    obj = json.loads(src.read_text(encoding="utf-8"))
    for client in obj.get("clients", []):
        client.pop("subject_names", None)
    source = obj.get("source")
    if isinstance(source, dict):
        source.pop("raw_root", None)
        source.pop("raw_csv", None)
        source["release_note"] = (
            "This manifest was sanitized for open-source release. "
            "Raw subject-level data is not redistributed in this package."
        )
        if not include_data:
            source["redistributed_samples"] = False
    obj["release_redaction"] = {
        "subject_names_removed": True,
        "local_paths_removed": True,
        "dataset_payload_included": bool(include_data),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def copy_open_dataset(dataset_name: str, release_root: Path) -> None:
    src_root = ROOT / "datasets" / dataset_name
    dst_root = release_root / "datasets" / dataset_name
    if not src_root.exists():
        raise FileNotFoundError(f"missing dataset: {src_root}")
    ensure_clean_dir(dst_root)
    for root, dirs, files in os.walk(src_root):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_root)
        out_root = dst_root / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        dirs[:] = [d for d in dirs if d not in GENERIC_EXCLUDE_DIRS]
        for file_name in files:
            if should_skip_name(file_name):
                continue
            src_file = root_path / file_name
            if src_file.is_symlink() or not src_file.exists():
                continue
            rel_file = src_file.relative_to(src_root)
            if rel_file.as_posix() == "manifest.json":
                sanitize_manifest(src_file, dst_root / rel_file, include_data=True)
            else:
                copy_file(src_file, dst_root / rel_file)


def copy_manifest_only_dataset(dataset_name: str, release_root: Path) -> None:
    src_manifest = ROOT / "datasets" / dataset_name / "manifest.json"
    if not src_manifest.exists():
        raise FileNotFoundError(f"missing manifest: {src_manifest}")
    dst_manifest = release_root / "datasets" / "manifests_only" / dataset_name / "manifest.json"
    sanitize_manifest(src_manifest, dst_manifest, include_data=False)


def write_requirements(release_root: Path) -> None:
    text = """# Core Python dependencies
numpy
pandas
torch
torchvision
mpi4py
scikit-learn
Pillow
onnx
onnxruntime
wfdb
requests

# Optional for privacy / chain / proof-adjacent workflows
opacus
cryptography
ecdsa
ipfshttpclient
pyarrow
"""
    (release_root / "requirements-open-source.txt").write_text(text, encoding="utf-8")


def write_blockchain_env_example(release_root: Path) -> None:
    text = """RPC_URL=
PRIVATE_KEY=
ETHERSCAN_API_KEY=
HALO2_EVM_SAFE_VERIFIER=1
"""
    path = release_root / "blockchain" / ".env.example"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_dataset_readme(release_root: Path) -> None:
    text = """# Dataset Packaging Policy

This release includes directly usable processed maternal-health datasets under `datasets/fed_maternal_health_*`.

Human physiological datasets are kept as sanitized manifests only under `datasets/manifests_only/`. Rebuild them locally with the preparation scripts in `scripts/federated_datasets/`.
"""
    path = release_root / "datasets" / "README.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def rewrite_local_paths(release_root: Path) -> None:
    root_str = str(ROOT)
    home_str = str(ROOT.parent.parent.parent)
    text_suffixes = {
        ".md",
        ".py",
        ".sh",
        ".json",
        ".toml",
        ".lock",
        ".rs",
        ".txt",
        ".yml",
        ".yaml",
        ".js",
        ".sol",
    }
    for path in release_root.rglob("*"):
        if not path.is_file() or path.suffix not in text_suffixes:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        new_text = text.replace(root_str, "${REPO_ROOT}")
        new_text = new_text.replace(home_str, "${HOME}")
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")


def create_release_manifest(release_root: Path, zip_path: Path) -> None:
    files = sorted(
        str(path.relative_to(release_root))
        for path in release_root.rglob("*")
        if path.is_file()
    )
    manifest = {
        "release_name": release_root.name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "zip_name": zip_path.name,
        "included_open_datasets": OPEN_DATASETS,
        "included_manifest_only_datasets": MANIFEST_ONLY_DATASETS,
        "excluded_categories": [
            "results",
            "chain_payloads",
            "keys",
            "local env files",
            "node_modules",
            "trusted setup params",
            "proof artifacts",
            "raw human-subject data",
            "build caches",
        ],
        "files": files,
    }
    (release_root / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def zip_release(release_root: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(release_root.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=f"{release_root.name}/{path.relative_to(release_root)}")


def count_files(paths: Iterable[Path]) -> int:
    return sum(1 for path in paths if path.is_file())


def build_release(output_root: Path, tag: str) -> ReleaseSummary:
    release_dir = output_root / f"{RELEASE_STEM}_{tag}"
    zip_path = output_root / f"{RELEASE_STEM}_{tag}.zip"
    ensure_clean_dir(release_dir)

    for rel_file in TOP_LEVEL_FILES:
        src = ROOT / rel_file
        if src.exists():
            copy_file(src, release_dir / rel_file)

    for rel_dir in TOP_LEVEL_DIRS:
        src = ROOT / rel_dir
        if src.exists():
            copy_tree(src, release_dir / rel_dir)

    model_root = ROOT / "model"
    if model_root.exists():
        copy_tree(model_root, release_dir / "model", exclude_dirs=MODEL_EXCLUDE_DIRS)

    blockchain_root = ROOT / "blockchain"
    if blockchain_root.exists():
        for rel_file in ("package.json", "hardhat.config.js"):
            src = blockchain_root / rel_file
            if src.exists():
                copy_file(src, release_dir / "blockchain" / rel_file)
        for rel_dir in ("contracts", "scripts"):
            src = blockchain_root / rel_dir
            if src.exists():
                copy_tree(src, release_dir / "blockchain" / rel_dir)

    for dataset_name in OPEN_DATASETS:
        copy_open_dataset(dataset_name, release_dir)

    for dataset_name in MANIFEST_ONLY_DATASETS:
        copy_manifest_only_dataset(dataset_name, release_dir)

    for src_rel, dst_rel in RAW_SOURCE_LISTS:
        src = ROOT / src_rel
        if src.exists():
            copy_file(src, release_dir / dst_rel)

    release_doc = ROOT / "docs" / "OPEN_SOURCE_RELEASE.md"
    if release_doc.exists():
        copy_file(release_doc, release_dir / "README_OPEN_SOURCE.md")

    write_requirements(release_dir)
    write_blockchain_env_example(release_dir)
    write_dataset_readme(release_dir)
    rewrite_local_paths(release_dir)
    create_release_manifest(release_dir, zip_path)
    zip_release(release_dir, zip_path)

    return ReleaseSummary(
        release_dir=release_dir,
        zip_path=zip_path,
        file_count=count_files(release_dir.rglob("*")),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a sanitized BVPHFL open-source release bundle.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "release_artifacts")
    parser.add_argument("--tag", type=str, default=datetime.now().strftime("%Y%m%d"))
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = build_release(args.output_root.resolve(), args.tag)
    print(json.dumps({
        "release_dir": str(summary.release_dir),
        "zip_path": str(summary.zip_path),
        "file_count": summary.file_count,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
