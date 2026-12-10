#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

METRICS = [
    ('local_update_generation_s', 'Local update generation (s)'),
    ('witness_construction_s', 'Witness construction (s)'),
    ('commitment_hash_ms', 'Commitment/hash (ms)'),
    ('peak_memory_mb', 'Peak memory (MB)'),
    ('total_wall_s', 'Total wall time (s)'),
    ('files_kb.training_witness_kb', 'Training witness (KB)'),
    ('files_kb.witness_bundle_kb', 'Witness bundle (KB)'),
    ('files_kb.update_bundle_kb', 'Update bundle (KB)'),
]


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding='utf-8'))


def get_nested(d: Dict, dotted: str) -> Optional[float]:
    cur = d
    for part in dotted.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    try:
        return float(cur)
    except Exception:
        return None


def mean(vals: List[float]) -> float:
    return sum(vals) / len(vals)


def std(vals: List[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def fmt(v: Optional[float], digits: int = 4) -> str:
    if v is None:
        return ''
    return f'{v:.{digits}f}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile-dir', required=True, help='results/android_phone_profile_xxx/android_edge_output')
    args = ap.parse_args()

    profile_dir = Path(args.profile_dir).resolve()
    run_files = sorted(profile_dir.glob('run_*/android_edge_profile_summary.json'))
    if not run_files and (profile_dir / 'android_edge_profile_summary.json').exists():
        run_files = [profile_dir / 'android_edge_profile_summary.json']
    if not run_files:
        raise SystemExit(f'No android_edge_profile_summary.json found under {profile_dir}')

    runs = [load_json(p) for p in run_files]
    first = runs[0]
    out_md = profile_dir.parent / 'android_phone_profile_multirun_summary.md'
    out_json = profile_dir.parent / 'android_phone_profile_multirun_summary.json'

    summary = {
        'platform': first.get('platform'),
        'device_role': first.get('device_role'),
        'dataset': first.get('dataset'),
        'model_name': first.get('model_name'),
        'batch_size': first.get('batch_size'),
        'n_runs': len(runs),
        'metrics': {},
    }
    for key, label in METRICS:
        vals = [get_nested(r, key) for r in runs]
        vals = [v for v in vals if v is not None]
        summary['metrics'][key] = {
            'label': label,
            'mean': mean(vals) if vals else None,
            'std': std(vals) if vals else None,
            'min': min(vals) if vals else None,
            'max': max(vals) if vals else None,
        }

    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    lines = [
        '# Android smartphone multi-run profile summary',
        '',
        f"- platform: `{first.get('platform', '')}`",
        f"- device role: `{first.get('device_role', '')}`",
        f"- dataset: `{first.get('dataset', '')}`",
        f"- model: `{first.get('model_name', '')}`",
        f"- batch size: `{first.get('batch_size', '')}`",
        f"- repeated runs: `{len(runs)}`",
        '',
        '| Metric | Mean | Std | Min | Max |',
        '|---|---:|---:|---:|---:|',
    ]
    for key, label in METRICS:
        item = summary['metrics'][key]
        lines.append(
            f"| {label} | {fmt(item['mean'])} | {fmt(item['std'])} | {fmt(item['min'])} | {fmt(item['max'])} |"
        )
    lines += [
        '',
        '> Values are reported as mean ± standard deviation over repeated real-phone runs.',
    ]
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(out_md)


if __name__ == '__main__':
    main()
