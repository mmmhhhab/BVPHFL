#!/usr/bin/env python3
"""Compute patch-level Poseidon hashes and aggregate them."""
import argparse
import json
import os
from pathlib import Path
from typing import List

FP_MODULUS = 21888242871839275222246405745257275088548364400416034343698204186575808495617


def _to_fp(value: int) -> int:
    return value % FP_MODULUS


def poseidon_sbox(value: int) -> int:
    sq = (value * value) % FP_MODULUS
    quad = (sq * sq) % FP_MODULUS
    return (quad * value) % FP_MODULUS


def poseidon_hash(values: List[int]) -> int:
    acc = 0
    for v in values:
        acc = (acc + poseidon_sbox(_to_fp(v))) % FP_MODULUS
    return acc


def load_patch_index(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_patch_hash(base_dir: Path, witness_name: str) -> int:
    witness_path = base_dir / witness_name
    with witness_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    model_output = payload.get("model_output") or {}
    quantized = model_output.get("quantized") or []
    if not quantized:
        raise ValueError(f"witness {witness_name} 缺少 model_output.quantized")
    return poseidon_hash([int(v) for v in quantized])


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate patch Poseidon hashes")
    parser.add_argument("index", type=Path, help="patch_index_client*_round*.json")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="可选：覆盖 witness 所在目录，默认取索引文件所在目录",
    )
    parser.add_argument("--output", type=Path, default=None, help="聚合结果输出文件（JSON）")
    args = parser.parse_args()

    data = load_patch_index(args.index)
    base_dir = args.base_dir or args.index.parent
    patches = data.get("patches") or []
    if not patches:
        raise SystemExit("patch 索引中没有 entries")

    patch_hashes = []
    rows = []
    for entry in patches:
        witness_name = entry.get("witness")
        if not witness_name:
            continue
        poseidon = load_patch_hash(base_dir, witness_name)
        patch_hashes.append(poseidon)
        rows.append(
            {
                "index": entry.get("index"),
                "row": entry.get("row"),
                "col": entry.get("col"),
                "region": entry.get("region"),
                "witness": witness_name,
                "poseidon_hash": f"0x{poseidon:064x}",
            }
        )

    aggregate = poseidon_hash(patch_hashes)
    result = {
        "client": data.get("client"),
        "round": data.get("round"),
        "patch_size": data.get("patch_size"),
        "stride": data.get("stride"),
        "patch_hashes": rows,
        "aggregate_poseidon": f"0x{aggregate:064x}",
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"聚合结果已写入 {args.output}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
