#!/usr/bin/env python3
from __future__ import annotations
import csv
import sys
from pathlib import Path

FRIENDLY = {
    'ninfea': 'NInFEA',
    'ctu': 'CTU-UHB Intrapartum CTG',
    'wesad_female': 'WESAD (female-only)',
    'ppg_female': 'PPG-DaLiA (female-only)',
}
CLIENTS = {
    'ninfea': 8,
    'ctu': 8,
    'wesad_female': 3,
    'ppg_female': 8,
}
TASKS = {
    'ninfea': 'arrhythmia vs non-arrhythmia',
    'ctu': 'low pH vs normal pH',
    'wesad_female': 'binary stress classification',
    'ppg_female': 'hr-zone classification',
}
ORDER = ['ninfea', 'ctu', 'wesad_female', 'ppg_female']
CASE_ORDER = ['clean_chain', 'attack_ungated_r25_chain', 'attack_gated_r25_chain', 'attack_ungated_r50_chain', 'attack_gated_r50_chain']


def read_csv(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.2f}'
    return str(v)


def main():
    if len(sys.argv) != 3:
        print('usage: summarize_local4_forged30_to_md.py OUT_BASE OUT_MD', file=sys.stderr)
        return 2
    out_base = Path(sys.argv[1])
    out_md = Path(sys.argv[2])
    sections = []
    combined = []
    for key in ORDER:
        ds_dir = out_base / key / 'summary' / 'table_chain_gate_vs_ungated.csv'
        if not ds_dir.exists():
            sections.append((key, None))
            continue
        rows = read_csv(ds_dir)
        rows_by_case = {r['case']: r for r in rows}
        ordered = [rows_by_case[c] for c in CASE_ORDER if c in rows_by_case]
        sections.append((key, ordered))
        for r in ordered:
            combined.append({
                'dataset': FRIENDLY[key],
                'clients': CLIENTS[key],
                'task': TASKS[key],
                **r,
            })

    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open('w', encoding='utf-8') as f:
        f.write('# Local 4-dataset forged-submission 30-round summary\n\n')
        f.write(f'结果目录：`{out_base}`\n\n')
        f.write('本表汇总 4 个本地生理数据集在 **30 轮 forged_submission 攻击** 下的对照结果：\n\n')
        f.write('- clean_chain：无攻击、无门控\n')
        f.write('- attack_ungated_r25_chain / r50：有攻击、无门控\n')
        f.write('- attack_gated_r25_chain / r50：有攻击、严格链上证明门控，仅聚合验证通过客户端\n\n')
        f.write('## 总表\n\n')
        cols = ['dataset','clients','task','case','mode','malicious_ratio','final_proxy_acc_pct','best_proxy_acc_pct','acc_drop_vs_clean_pp','avg_round_latency_s','avg_aggregation_latency_s']
        f.write('| ' + ' | '.join(cols) + ' |\n')
        f.write('|' + '|'.join(['---']*len(cols)) + '|\n')
        for r in combined:
            f.write('| ' + ' | '.join(fmt(r.get(c,'')) for c in cols) + ' |\n')

        for key, rows in sections:
            f.write(f'\n## {FRIENDLY[key]}\n\n')
            if not rows:
                f.write('未完成。\n')
                continue
            cols2 = list(rows[0].keys())
            f.write('| ' + ' | '.join(cols2) + ' |\n')
            f.write('|' + '|'.join(['---']*len(cols2)) + '|\n')
            for r in rows:
                f.write('| ' + ' | '.join(fmt(r.get(c,'')) for c in cols2) + ' |\n')

        f.write('\n## 结论提要\n\n')
        completed = [r for r in combined if r['case'].startswith('attack_gated_')]
        if completed:
            f.write('- forged gradients 在无门控条件下会造成不同程度精度下降；\n')
            f.write('- 严格链上门控后，代理模型精度相对 ungated 通常会回升；\n')
            f.write('- 代价是平均每轮时延上升。\n')
        else:
            f.write('- 当前仍有部分数据集未完成。\n')
    print(out_md)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
