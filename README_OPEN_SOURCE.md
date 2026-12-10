# BVPHFL Open-Source Release Guide

This repository contains paper code, local experiment outputs, generated proofs, blockchain deployment state, and processed datasets. For an open-source paper release, these materials should not be distributed as-is.

This guide defines the release policy used by `scripts/release/build_bvphfl_open_release.py`.

## Release goals

- Keep the code needed to reproduce the paper workflow.
- Keep directly usable data only when it is low-risk and straightforward to redistribute.
- Exclude local secrets, private experiment state, raw subject data, and large generated artifacts.
- Produce a deterministic release directory and a zip archive from the working tree.

## Included in the release

- Core Python training and orchestration code.
- Rust proving system source under `model/` with source files and docs only.
- Blockchain contracts and helper scripts without local `.env`, deployments, caches, or `node_modules`.
- Paper configs, docs, and example witness assets.
- Public low-risk processed datasets:
  - `datasets/fed_maternal_health_4c`
  - `datasets/fed_maternal_health_8c`
  - `datasets/fed_maternal_health_16c`
  - `datasets/fed_maternal_health_32c`
  - `datasets/fed_maternal_health_50c`

## Kept as manifest-only metadata

The following datasets are represented only by sanitized manifests or rebuild instructions, not by redistributed processed samples:

- `fed_ctu_uhb_ctg_*`
- `fed_ninfea_*`
- `fed_ppg_dalia_female_*`
- `fed_wesad_female_*`

Reason: these datasets are physiological or subject-level human data. Even when the source is public, the release should avoid redistributing local processed windows and subject assignments by default.

## Explicitly excluded

- `results/`
- `chain_payloads/`
- `keys/`
- `blockchain/.env*`
- `blockchain/node_modules/`
- `blockchain/artifacts/`, `blockchain/cache/`, `blockchain/deployments/`
- `model/target/`, `model/.local_*`, `model/.tmp*`, `model/logs/`
- `model/params/`, `model/key_cache*`, `model/proofs*`
- raw dataset directories such as `datasets/*_raw`
- local IDE and cache directories
- zip files, proof dumps, seed logs, and backup files

## Build the release

From the repository root:

```bash
python scripts/release/build_bvphfl_open_release.py
```

The script writes:

- a release directory under `release_artifacts/`
- a zip archive under `release_artifacts/`
- a machine-readable `release_manifest.json`

## Rebuilding the non-redistributed datasets

Use the preparation scripts in `scripts/federated_datasets/`. Typical examples:

```bash
python scripts/federated_datasets/prepare_fed_maternal_health.py --out-name fed_maternal_health_8c --n-clients 8 --seed 0 --clean
python scripts/federated_datasets/prepare_fed_ctu_uhb_ctg.py --out-name fed_ctu_uhb_ctg_8c --n-clients 8 --seed 0 --clean
python scripts/federated_datasets/prepare_fed_ninfea.py --out-name fed_ninfea_8c --n-clients 8 --seed 0 --clean
python scripts/federated_datasets/prepare_fed_ppg_dalia.py --out-name fed_ppg_dalia_female_8c --n-clients 8 --seed 0 --female-only --clean
python scripts/federated_datasets/prepare_fed_wesad.py --out-name fed_wesad_female_3c --n-clients 3 --seed 0 --female-only --clean
```

## Recommended checks before sharing

- Inspect `release_manifest.json`.
- Confirm the zip does not contain `.env`, `.key`, `results`, `chain_payloads`, `node_modules`, `target`, `params`, or `proofs`.
- Confirm sanitized manifests no longer contain `subject_names` or local absolute paths.
