#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

VDD_IN_RE = re.compile(r'VDD_IN\s+(\d+)(?:mW)?', re.IGNORECASE)
POM_RE = re.compile(r'POM_5V_IN\s+(\d+)(?:/(\d+))?', re.IGNORECASE)


def parse_tegrastats_power_mw(path: Path) -> Dict[str, Optional[float]]:
    vals = []
    if not path.exists():
        return {'avg_power_w': None, 'samples': 0}
    for line in path.read_text(errors='ignore').splitlines():
        m = VDD_IN_RE.search(line)
        if m:
            vals.append(float(m.group(1)) / 1000.0)
            continue
        m = POM_RE.search(line)
        if m:
            vals.append(float(m.group(1)) / 1000.0)
            continue
    if not vals:
        return {'avg_power_w': None, 'samples': 0}
    return {'avg_power_w': sum(vals) / len(vals), 'samples': len(vals)}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, str]], fields: List[str]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def fmt(v):
    if v in (None, ''):
        return ''
    try:
        fv = float(v)
        return f'{fv:.4f}' if abs(fv) < 10 else f'{fv:.2f}'
    except Exception:
        return str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite-dir', required=True)
    ap.add_argument('--power-log', default='tegrastats.log')
    ap.add_argument('--device-kind', default='jetson')
    args = ap.parse_args()

    suite_dir = Path(args.suite_dir).resolve()
    src_csv = suite_dir / 'real_edge_profile_summary.csv'
    rows = read_csv(src_csv)
    out_rows: List[Dict[str, str]] = []

    for row in rows:
        case_dir = Path(row['case_dir']) if row.get('case_dir') else None
        power_log = case_dir / args.power_log if case_dir else None
        power = parse_tegrastats_power_mw(power_log) if power_log else {'avg_power_w': None, 'samples': 0}
        host_wall = float(row['host_wall_time_s']) if row.get('host_wall_time_s') else None
        if power['avg_power_w'] is not None and host_wall is not None:
            measured_energy_j = power['avg_power_w'] * host_wall
        else:
            measured_energy_j = None
        new_row = dict(row)
        new_row['measured_device_kind'] = args.device_kind
        new_row['measured_avg_power_w'] = '' if power['avg_power_w'] is None else f"{power['avg_power_w']:.6f}"
        new_row['measured_energy_j'] = '' if measured_energy_j is None else f"{measured_energy_j:.6f}"
        new_row['power_samples'] = str(power['samples'])
        out_rows.append(new_row)

    fields = list(out_rows[0].keys()) if out_rows else []
    out_csv = suite_dir / 'real_edge_profile_summary_measured_power.csv'
    write_csv(out_csv, out_rows, fields)

    md = suite_dir / 'real_edge_profile_summary_measured_power.md'
    lines = [
        '# Real edge-device profile summary (measured power)',
        '',
        f'- device kind: `{args.device_kind}`',
        f'- power log: `{args.power_log}`',
        '',
        '| dataset | avg_local_update_s | avg_witness_construction_s | avg_commitment_hash_ms | host_wall_time_s | measured_avg_power_w | measured_energy_j | avg_witness_bundle_kb | final_proxy_acc |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in out_rows:
        lines.append(
            '| ' + ' | '.join([
                row.get('dataset', ''),
                fmt(row.get('avg_local_update_s')),
                fmt(row.get('avg_witness_construction_s')),
                fmt(row.get('avg_commitment_hash_ms')),
                fmt(row.get('host_wall_time_s')),
                fmt(row.get('measured_avg_power_w')),
                fmt(row.get('measured_energy_j')),
                fmt(row.get('avg_witness_bundle_kb')),
                fmt(row.get('final_proxy_acc')),
            ]) + ' |'
        )
    md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
