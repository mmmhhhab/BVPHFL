#!/usr/bin/env python3
import argparse, csv, json, math, statistics as st
from pathlib import Path

from client import init_model

DISPLAY = {
    'fed_ninfea_8c': 'NInFEA',
    'fed_ctu_uhb_ctg_8c': 'CTU-UHB Intrapartum CTG',
    'fed_ppg_dalia_female_8c': 'PPG-DaLiA (female-only)',
    'fed_maternal_health_4c': 'Maternal Health Risk Dataset',
}

DATASET_META = {
    'fed_ninfea_8c': {'in_channel':1,'n_class':2},
    'fed_ctu_uhb_ctg_8c': {'in_channel':1,'n_class':2},
    'fed_ppg_dalia_female_8c': {'in_channel':1,'n_class':4},
    'fed_maternal_health_4c': {'in_channel':1,'n_class':3},
}


def count_params(model_type, dataset):
    meta = DATASET_META[dataset]
    m = init_model(model_type, meta['in_channel'], meta['n_class'])
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite-dir', required=True)
    ap.add_argument('--battery-mah', type=float, default=300.0)
    ap.add_argument('--battery-v', type=float, default=3.85)
    ap.add_argument('--power-idle-w', type=float, default=0.25)
    ap.add_argument('--power-max-w', type=float, default=1.20)
    args = ap.parse_args()

    suite_dir = Path(args.suite_dir)
    manifest = list(csv.DictReader((suite_dir/'manifest.csv').open()))
    by_case = {}
    for row in manifest:
        by_case.setdefault(row['case_key'], []).append(row)

    battery_wh = args.battery_mah / 1000.0 * args.battery_v
    battery_j = battery_wh * 3600.0

    out_rows = []
    for case_key, rows in by_case.items():
        rows = sorted(rows, key=lambda r: int(r['repeat_idx']))
        dataset = rows[0]['dataset']
        priv = rows[0]['private_model']
        proxy = rows[0]['proxy_model']
        n_clients = int(rows[0]['n_clients'])
        n_rounds = int(rows[0]['n_rounds'])
        batch = int(rows[0]['batch_size'])
        lr = float(rows[0]['lr'])
        dpsgd = int(rows[0]['use_private_SGD'])
        noise = float(rows[0]['noise_multiplier'])
        clip = float(rows[0]['l2_norm_clip'])
        wall, peak_rss, avg_rss, avg_cpu, peak_cpu, peak_vms, rc = [], [], [], [], [], [], []
        host_cpu_logical = None
        for r in rows:
            summary = json.loads((Path(r['out_case_dir'])/'summary.json').read_text())
            wall.append(float(summary.get('wall_time_s', 0.0)))
            peak_rss.append(float(summary.get('peak_rss_mb', 0.0)))
            avg_rss.append(float(summary.get('avg_rss_mb', 0.0)))
            avg_cpu.append(float(summary.get('avg_cpu_percent', 0.0)))
            peak_cpu.append(float(summary.get('peak_cpu_percent', 0.0)))
            peak_vms.append(float(summary.get('peak_vms_mb', 0.0)))
            rc.append(int(summary.get('returncode', -999)))
            host_cpu_logical = int(summary.get('cpu_count_logical', 1) or 1)
        util_frac = min(1.0, max(0.0, (st.mean(avg_cpu) / (100.0 * max(1, host_cpu_logical)))))
        est_power_w = args.power_idle_w + util_frac * (args.power_max_w - args.power_idle_w)
        energy_j = st.mean(wall) * est_power_w
        battery_pct = energy_j / battery_j * 100.0 if battery_j > 0 else math.nan
        rounds_per_charge = battery_j / energy_j if energy_j > 0 else math.inf
        out_rows.append({
            'dataset': DISPLAY.get(dataset, dataset),
            'dataset_key': dataset,
            'private_model': priv,
            'proxy_model': proxy,
            'private_params': count_params(priv, dataset),
            'proxy_params': count_params(proxy, dataset),
            'n_clients': n_clients,
            'n_rounds': n_rounds,
            'batch_size': batch,
            'lr': lr,
            'dp_sgd': dpsgd,
            'noise_multiplier': noise,
            'l2_norm_clip': clip,
            'repeats': len(rows),
            'host_cpu_logical': host_cpu_logical,
            'mean_wall_s': st.mean(wall),
            'std_wall_s': st.pstdev(wall) if len(wall) > 1 else 0.0,
            'mean_peak_rss_mb': st.mean(peak_rss),
            'mean_avg_rss_mb': st.mean(avg_rss),
            'mean_peak_vms_mb': st.mean(peak_vms),
            'mean_avg_cpu_percent': st.mean(avg_cpu),
            'mean_peak_cpu_percent': st.mean(peak_cpu),
            'sim_util_frac': util_frac,
            'sim_power_w': est_power_w,
            'sim_energy_j_per_round': energy_j,
            'sim_battery_pct_per_round': battery_pct,
            'sim_rounds_per_charge': rounds_per_charge,
            'all_returncodes_zero': int(all(x == 0 for x in rc)),
        })

    out_rows.sort(key=lambda r: r['dataset'])
    csv_path = suite_dir/'wearable_energy_summary.csv'
    md_path = suite_dir/'wearable_energy_summary.md'
    fields = list(out_rows[0].keys()) if out_rows else []
    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    def fmt(v):
        if isinstance(v, float):
            return f'{v:.4f}' if abs(v) < 10 else f'{v:.2f}'
        return str(v)

    lines = [
        '# Wearable-side energy simulation summary',
        '',
        '说明：这是 **可穿戴设备侧模拟**，不是手机实测。',
        '方法：先测 1 轮本地训练 wall time / CPU / 内存，再在统一参考可穿戴平台上估算能耗。',
        f'- 参考电池：{args.battery_mah:.0f} mAh × {args.battery_v:.2f} V = {battery_wh:.3f} Wh ({battery_j:.1f} J)',
        f'- 功耗模型：P = {args.power_idle_w:.2f}W + util_frac × ({args.power_max_w:.2f}W - {args.power_idle_w:.2f}W)',
        '- util_frac = avg_cpu_percent / (100 × logical_cpu_count)，并截断到 [0,1]。',
        '- 这里只统计**设备端训练**能耗；委托证明的 Rust proving / recursive proving 不计入 wearable 端电量。',
        '',
        '| ' + ' | '.join(fields) + ' |',
        '|' + '|'.join(['---']*len(fields)) + '|',
    ]
    for r in out_rows:
        lines.append('| ' + ' | '.join(fmt(r[k]) for k in fields) + ' |')
    lines += [
        '',
        '## 结论口径',
        '',
        '- 若用于论文，请表述为“wearable-side simulated energy under a fixed reference battery/power envelope”。',
        '- 若后续拿到真实手表/边缘板，再把这里的 simulated energy 替换成 measured energy 即可。',
        '',
        f'CSV: `{csv_path}`',
    ]
    md_path.write_text('\n'.join(lines) + '\n')
    print(md_path)

if __name__ == '__main__':
    main()
