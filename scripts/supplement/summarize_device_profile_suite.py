#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

JOB_RE = re.compile(r'\[chain-agg\] JOB_ID=(.+)')
GAS_RE = re.compile(r'"gas_used":\s*"?(\d+)"?')
CALLDATA_RE = re.compile(r'"calldata_bytes":\s*(\d+)')
VERIFY_TX_RE = re.compile(r'"verify_tx_ms":\s*(\d+)')
PROVE_RE = re.compile(r'ProxyZK train \(client=(\d+), round=(\d+)\).*?耗时:\s*([0-9]+) ms')
ROUND_ROOT_RE = re.compile(r'"round_root_proof":\s*"([^"]+)"')

DISPLAY = {
    'fed_ninfea_8c': 'NInFEA',
    'fed_ctu_uhb_ctg_8c': 'CTU-UHB Intrapartum CTG',
    'fed_ppg_dalia_female_8c': 'PPG-DaLiA (female-only)',
    'fed_maternal_health_4c': 'Maternal Health Risk Dataset',
}


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text()) if path.exists() else {}


def parse_chain_metrics(stdout_log: Path) -> Dict[str, Optional[float]]:
    text = stdout_log.read_text(errors='ignore') if stdout_log.exists() else ''
    job = None
    for line in text.splitlines():
        m = JOB_RE.search(line)
        if m:
            job = m.group(1).strip()
            break
    prove_ms = [int(m.group(3)) for m in PROVE_RE.finditer(text)]
    gas = int(GAS_RE.findall(text)[-1]) if GAS_RE.findall(text) else None
    calldata = int(CALLDATA_RE.findall(text)[-1]) if CALLDATA_RE.findall(text) else None
    verify_tx = int(VERIFY_TX_RE.findall(text)[-1]) if VERIFY_TX_RE.findall(text) else None
    proof_size_kb = None
    round_root_proof = None
    if job:
        summary_path = Path(f'results/chain_agg_verify/{job}/chain_agg_verify_summary.json')
        if summary_path.exists():
            data = load_json(summary_path)
            rounds = data.get('rounds') or []
            if rounds:
                round_root_proof = rounds[0].get('round_root_proof')
                if round_root_proof and Path(round_root_proof).exists():
                    proof_size_kb = Path(round_root_proof).stat().st_size / 1024.0
    return {
        'job_id': job,
        'recursive_total_prove_s': sum(prove_ms) / 1000.0 if prove_ms else None,
        'recursive_avg_prove_per_client_s': (sum(prove_ms) / len(prove_ms) / 1000.0) if prove_ms else None,
        'recursive_gas': gas,
        'recursive_calldata_bytes': calldata,
        'recursive_verify_tx_ms': verify_tx,
        'recursive_proof_size_kb': proof_size_kb,
        'round_root_proof': round_root_proof,
    }


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.2f}'
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite-dir', required=True)
    args = ap.parse_args()

    suite_dir = Path(args.suite_dir)
    manifest = read_manifest(suite_dir / 'manifest.csv')

    rows_out = []
    for row in manifest:
        case_dir = Path(row['out_case_dir'])
        summary = load_json(case_dir / 'summary.json')
        enriched = {
            'name': row['name'],
            'category': row['category'],
            'dataset': DISPLAY.get(row['dataset'], row['dataset']),
            'n_clients': row['n_clients'],
            'n_rounds': row['n_rounds'],
            'returncode': row['returncode'],
            'wall_time_s': summary.get('wall_time_s'),
            'peak_rss_mb': summary.get('peak_rss_mb'),
            'avg_rss_mb': summary.get('avg_rss_mb'),
            'peak_vms_mb': summary.get('peak_vms_mb'),
            'avg_cpu_percent': summary.get('avg_cpu_percent'),
            'peak_cpu_percent': summary.get('peak_cpu_percent'),
            'energy_j': summary.get('energy_j'),
            'energy_source': summary.get('energy_source'),
        }
        if row['category'] == 'chain_proof':
            enriched.update(parse_chain_metrics(case_dir / 'stdout.log'))
        else:
            enriched.update({
                'job_id': None,
                'recursive_total_prove_s': None,
                'recursive_avg_prove_per_client_s': None,
                'recursive_gas': None,
                'recursive_calldata_bytes': None,
                'recursive_verify_tx_ms': None,
                'recursive_proof_size_kb': None,
                'round_root_proof': None,
            })
        rows_out.append(enriched)

    csv_path = suite_dir / 'device_profile_summary.csv'
    md_path = suite_dir / 'device_profile_summary.md'
    fields = [
        'name','category','dataset','n_clients','n_rounds','returncode',
        'wall_time_s','peak_rss_mb','avg_rss_mb','peak_vms_mb','avg_cpu_percent','peak_cpu_percent','energy_j',
        'recursive_total_prove_s','recursive_avg_prove_per_client_s','recursive_proof_size_kb','recursive_calldata_bytes','recursive_gas','recursive_verify_tx_ms','job_id'
    ]

    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k) for k in fields})

    lines = [
        '# Device profile summary',
        '',
        '说明：本表为 **host-side / workstation profiling**，可用于补运行时间、内存、CPU、proof/gas 等数据；若需手机功耗/能耗，仍需真实设备复测。',
        '',
        '| ' + ' | '.join(fields) + ' |',
        '|' + '|'.join(['---'] * len(fields)) + '|',
    ]
    for r in rows_out:
        lines.append('| ' + ' | '.join(fmt(r.get(k)) for k in fields) + ' |')

    lines += [
        '',
        '## Interpretation guide',
        '',
        '- `file_train`: 代表本地训练/ProxyFL baseline 的主机侧开销。',
        '- `chain_proof`: 代表 1 轮链上证明+递归根证明+EVM verifier 调用的主机侧开销。',
        '- `wall_time_s` 是整个命令的总耗时；`recursive_total_prove_s` 只统计 Rust 证明耗时总和。',
        '- 若 `energy_j` 为空，表示当前主机未暴露 Intel RAPL 或等效能耗接口。',
        '',
        f'CSV: `{csv_path}`',
    ]
    md_path.write_text('\n'.join(lines) + '\n')
    print(md_path)


if __name__ == '__main__':
    main()
