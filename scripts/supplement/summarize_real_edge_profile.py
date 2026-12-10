#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

DISPLAY = {
    'fed_ninfea_8c': 'NInFEA',
    'fed_ctu_uhb_ctg_8c': 'CTU-UHB Intrapartum CTG',
    'fed_ppg_dalia_female_8c': 'PPG-DaLiA (female-only)',
    'fed_maternal_health_4c': 'Maternal Health Risk Dataset',
}


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def read_manifest(path: Path) -> List[Dict[str, str]]:
    return read_csv(path)


def to_float(v: Any) -> Optional[float]:
    if v in (None, '', 'None'):
        return None
    try:
        return float(v)
    except Exception:
        return None


def avg(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [to_float(r.get(key)) for r in rows]
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def maxv(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [to_float(r.get(key)) for r in rows]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def parse_accuracy(summary_csv: Path) -> Dict[str, Optional[float]]:
    target_path = summary_csv
    if not target_path.exists():
        matches = sorted(summary_csv.parent.glob('summary_seed_*_client_0.csv'))
        target_path = matches[0] if matches else summary_csv
    rows = read_csv(target_path)
    if not rows:
        return {'final_private_acc': None, 'final_proxy_acc': None, 'best_private_acc': None, 'best_proxy_acc': None}
    target = None
    for row in rows:
        if str(row.get('client', '')).upper() == 'ALL':
            target = row
            break
    if target is None:
        target = rows[-1]
    return {
        'final_private_acc': to_float(target.get('final_private_acc')),
        'final_proxy_acc': to_float(target.get('final_proxy_acc')),
        'best_private_acc': to_float(target.get('best_private_acc')),
        'best_proxy_acc': to_float(target.get('best_proxy_acc')),
    }


def fmt(v: Any) -> str:
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.4f}' if abs(v) < 10 else f'{v:.2f}'
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite-dir', required=True)
    ap.add_argument('--device-label', default='edge_gateway_sim')
    ap.add_argument('--sim-active-power-w', type=float, default=4.0)
    ap.add_argument('--sim-battery-wh', type=float, default=15.0)
    args = ap.parse_args()

    suite_dir = Path(args.suite_dir).resolve()
    manifest = read_manifest(suite_dir / 'manifest.csv')
    out_rows: List[Dict[str, Any]] = []

    for row in manifest:
        case_dir = Path(row['out_case_dir']).resolve()
        proof_dir = Path(row['proof_dir']).resolve()
        host_summary = load_json(case_dir / 'summary.json')
        edge_profiles = []
        for p in sorted(proof_dir.glob('round_0_client_*_edge_profile.json')):
            payload = load_json(p)
            if payload:
                edge_profiles.append(payload)
        acc = parse_accuracy(case_dir / 'summary_seed_0_client_0.csv')

        avg_update = avg(edge_profiles, 'local_update_generation_s')
        avg_witness = avg(edge_profiles, 'witness_construction_s')
        avg_hash = avg(edge_profiles, 'commitment_hash_s')
        active_s = None
        if avg_update is not None or avg_witness is not None or avg_hash is not None:
            active_s = (avg_update or 0.0) + (avg_witness or 0.0) + (avg_hash or 0.0)

        sim_energy_j = None if active_s is None else active_s * float(args.sim_active_power_w)
        sim_battery_pct = None
        if sim_energy_j is not None and args.sim_battery_wh > 0:
            sim_battery_pct = sim_energy_j / (args.sim_battery_wh * 3600.0) * 100.0

        out_rows.append({
            'case_key': row['case_key'],
            'dataset': DISPLAY.get(row['dataset'], row['dataset']),
            'n_clients': row['n_clients'],
            'private_model': row['private_model'],
            'proxy_model': row['proxy_model'],
            'optimizer': row['optimizer'],
            'lr': row['lr'],
            'batch_size': row['batch_size'],
            'use_private_SGD': row['use_private_SGD'],
            'noise_multiplier': row['noise_multiplier'],
            'l2_norm_clip': row['l2_norm_clip'],
            'class_balance_mode': row['class_balance_mode'],
            'returncode': row['returncode'],
            'clients_profiled': len(edge_profiles),
            'avg_local_update_s': avg_update,
            'avg_witness_construction_s': avg_witness,
            'avg_commitment_hash_ms': None if avg_hash is None else avg_hash * 1000.0,
            'avg_training_witness_kb': avg(edge_profiles, 'training_witness_size_kb'),
            'avg_witness_bundle_kb': avg(edge_profiles, 'witness_bundle_size_kb'),
            'avg_update_bundle_kb': avg(edge_profiles, 'update_bundle_size_kb'),
            'avg_process_max_rss_mb': avg(edge_profiles, 'process_max_rss_mb'),
            'max_process_max_rss_mb': maxv(edge_profiles, 'process_max_rss_mb'),
            'host_wall_time_s': to_float(host_summary.get('wall_time_s')),
            'host_peak_rss_mb': to_float(host_summary.get('peak_rss_mb')),
            'host_energy_j': to_float(host_summary.get('energy_j')),
            'final_private_acc': acc['final_private_acc'],
            'final_proxy_acc': acc['final_proxy_acc'],
            'best_private_acc': acc['best_private_acc'],
            'best_proxy_acc': acc['best_proxy_acc'],
            'device_label': args.device_label,
            'sim_active_power_w': float(args.sim_active_power_w),
            'sim_battery_wh': float(args.sim_battery_wh),
            'sim_energy_j': sim_energy_j,
            'sim_battery_pct': sim_battery_pct,
            'proof_dir': str(proof_dir),
            'case_dir': str(case_dir),
        })

    fields = [
        'case_key','dataset','n_clients','private_model','proxy_model','optimizer','lr','batch_size',
        'use_private_SGD','noise_multiplier','l2_norm_clip','class_balance_mode','returncode','clients_profiled',
        'avg_local_update_s','avg_witness_construction_s','avg_commitment_hash_ms',
        'avg_training_witness_kb','avg_witness_bundle_kb','avg_update_bundle_kb',
        'avg_process_max_rss_mb','max_process_max_rss_mb','host_wall_time_s','host_peak_rss_mb','host_energy_j',
        'final_private_acc','final_proxy_acc','best_private_acc','best_proxy_acc',
        'device_label','sim_active_power_w','sim_battery_wh','sim_energy_j','sim_battery_pct',
        'proof_dir','case_dir'
    ]
    csv_path = suite_dir / 'real_edge_profile_summary.csv'
    md_path = suite_dir / 'real_edge_profile_summary.md'

    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in out_rows:
            w.writerow({k: row.get(k) for k in fields})

    lines = [
        '# Real edge-device profile summary',
        '',
        '> 说明：该表统计的是 **consumer-side / edge-side** 的本地更新生成、witness 构造、commitment/hash 生成与内存占用。',
        '> `host_*` 为当前主机整条命令的总开销；`sim_*` 为按给定 active power / battery 假设换算的边缘设备能耗估计。',
        '',
        '## Experiment parameters',
        '',
        f'- device label: `{args.device_label}`',
        f'- simulated active power: `{args.sim_active_power_w:.2f} W`',
        f'- simulated battery: `{args.sim_battery_wh:.2f} Wh`',
        '',
        '## Result table',
        '',
        '| ' + ' | '.join(fields[:-2]) + ' |',
        '|' + '|'.join(['---'] * (len(fields) - 2)) + '|',
    ]
    for row in out_rows:
        lines.append('| ' + ' | '.join(fmt(row.get(k)) for k in fields[:-2]) + ' |')

    lines += [
        '',
        '## Notes',
        '',
        '- `avg_local_update_s`: 平均每客户端本地 private/proxy update 生成耗时。',
        '- `avg_witness_construction_s`: 平均每客户端 training witness + quant meta + lookup meta 构造耗时。',
        '- `avg_commitment_hash_ms`: 平均每客户端对 witness/update 进行 hash/commitment 绑定的耗时。',
        '- `avg_training_witness_kb` 与 `avg_witness_bundle_kb`: 分别表示 training witness 本体大小与 witness bundle 大小。',
        '- `sim_energy_j` / `sim_battery_pct` 为设备侧近似估计，不是 RAPL/真机电量计实测。',
        '',
        f'CSV: `{csv_path}`',
    ]
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(md_path)


if __name__ == '__main__':
    main()
