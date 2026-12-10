#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_getprop(path: Path):
    props = {}
    if not path.exists():
        return props
    for line in path.read_text(errors='ignore').splitlines():
        m = re.match(r'\[(.*?)\]: \[(.*)\]$', line.strip())
        if m:
            props[m.group(1)] = m.group(2)
    return props


def parse_mem_gb(path: Path):
    if not path.exists():
        return None
    for line in path.read_text(errors='ignore').splitlines():
        if line.startswith('MemTotal:'):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kb = int(parts[1])
                return kb / 1024 / 1024
    return None


def load_json(path: Path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env-dir', required=True)
    ap.add_argument('--profile-json', required=False)
    args = ap.parse_args()

    env_dir = Path(args.env_dir)
    props = parse_getprop(env_dir / 'getprop.txt')
    mem_gb = parse_mem_gb(env_dir / 'meminfo.txt')
    termux = load_json(env_dir / 'termux_runtime_env.json')
    profile = load_json(Path(args.profile_json)) if args.profile_json else {}

    brand = props.get('ro.product.brand') or props.get('ro.product.system.brand') or ''
    manufacturer = props.get('ro.product.manufacturer') or ''
    model = props.get('ro.product.model') or props.get('ro.product.system.model') or ''
    device = props.get('ro.product.device') or ''
    android_version = props.get('ro.build.version.release') or ''
    sdk = props.get('ro.build.version.sdk') or ''
    soc_model = props.get('ro.soc.model') or props.get('ro.board.platform') or props.get('ro.hardware') or 'N/A'
    build_fingerprint = props.get('ro.build.fingerprint') or ''

    md = env_dir / 'android_env_summary.md'
    lines = [
        '# Android experiment environment summary',
        '',
        '| Item | Value |',
        '|---|---|',
        f'| Phone model | {manufacturer} {model} |',
        f'| Brand | {brand} |',
        f'| Device codename | {device} |',
        f'| SoC / platform | {soc_model} |',
        f'| RAM (GB) | {mem_gb:.2f} |' if mem_gb is not None else '| RAM (GB) |  |',
        f'| Android version | {android_version} |',
        f'| Android SDK | {sdk} |',
        f'| Build fingerprint | {build_fingerprint} |',
        f'| Python version | {termux.get("python_version", "") } |',
        f'| NumPy version | {termux.get("numpy_version", "") } |',
        f'| Implementation language | Python + NumPy (Termux) |',
        f'| Repeated runs | 1 |',
        f'| Airplane mode | manual report required |',
        f'| Battery saver | manual report required |',
        f'| Performance mode | manual report required |',
    ]
    if profile:
        lines += [
            '',
            '## Coupled runtime result',
            '',
            '| Metric | Value |',
            '|---|---:|',
            f"| local update generation time (s) | {profile.get('local_update_generation_s', '')} |",
            f"| witness construction time (s) | {profile.get('witness_construction_s', '')} |",
            f"| commitment/hash time (ms) | {profile.get('commitment_hash_ms', '')} |",
            f"| peak memory (MB) | {profile.get('peak_memory_mb', '')} |",
            f"| total wall time (s) | {profile.get('total_wall_s', '')} |",
        ]
    md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
