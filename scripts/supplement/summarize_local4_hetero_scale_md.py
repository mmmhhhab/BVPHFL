#!/usr/bin/env python3
from __future__ import annotations
import csv, json, re, sys, statistics
from pathlib import Path
from collections import defaultdict

ROOT = Path('${REPO_ROOT}')
FRIENDLY = {
    'fed_ninfea_8c':'NInFEA','fed_ctu_uhb_ctg_8c':'CTU-UHB Intrapartum CTG','fed_wesad_female_3c':'WESAD (female-only)','fed_ppg_dalia_female_8c':'PPG-DaLiA (female-only)',
    'fed_ninfea_4c':'NInFEA','fed_ninfea_16c':'NInFEA','fed_ctu_uhb_ctg_4c':'CTU-UHB Intrapartum CTG','fed_ctu_uhb_ctg_16c':'CTU-UHB Intrapartum CTG','fed_ppg_dalia_female_4c':'PPG-DaLiA (female-only)',
}
TASKS = {
    'fed_ninfea_8c':'arrhythmia vs non-arrhythmia','fed_ctu_uhb_ctg_8c':'low pH vs normal pH','fed_wesad_female_3c':'binary stress classification','fed_ppg_dalia_female_8c':'hr-zone classification',
    'fed_ninfea_4c':'arrhythmia vs non-arrhythmia','fed_ninfea_16c':'arrhythmia vs non-arrhythmia','fed_ctu_uhb_ctg_4c':'low pH vs normal pH','fed_ctu_uhb_ctg_16c':'low pH vs normal pH','fed_ppg_dalia_female_4c':'hr-zone classification',
}

ROUND_PROXY_RE = re.compile(r'\[Round (\d+)\] 代理模型准确率: [0-9.]+ \(([0-9.]+)%\)')
ROUND_TIME_RE = re.compile(r'\[Round (\d+)\] 完成，耗时: ([0-9.]+)s')
PROVE_SEC_RE = re.compile(r'ProxyZK train \(client=(\d+), round=(\d+)\) 结束: .*?status=(\d+), 耗时: ([0-9]+) ms(?: \(([0-9.]+) 秒\))?')
JSON_BLOCK_RE = re.compile(r'\{\s*"ok": true.*?\n\}', re.S)


def read_csv(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def parse_file_case_metrics(result_dir: Path):
    seed0 = next(result_dir.glob('**/seed_0'), None)
    if not seed0:
        return None
    per_round = defaultdict(list)
    round_times = []
    for log in seed0.glob('client_*.log'):
        txt = log.read_text(encoding='utf-8', errors='ignore')
        for r, acc in ROUND_PROXY_RE.findall(txt):
            per_round[int(r)].append(float(acc))
        seen_time = set()
        for r, t in ROUND_TIME_RE.findall(txt):
            key = (int(r), log.name)
            if key not in seen_time:
                seen_time.add(key)
                round_times.append(float(t))
    if not per_round:
        return None
    avg_curve = [(r, sum(v)/len(v)) for r,v in sorted(per_round.items()) if v]
    final_acc = avg_curve[-1][1]
    best_acc = max(v for _,v in avg_curve)
    avg_round_time = sum(round_times)/len(round_times) if round_times else None
    return {'final_proxy_acc_pct': round(final_acc,2), 'best_proxy_acc_pct': round(best_acc,2), 'avg_round_time_s': round(avg_round_time,2) if avg_round_time else None}


def parse_recursive_metrics(chain_log: Path, chain_dir: Path):
    txt = chain_log.read_text(encoding='utf-8', errors='ignore') if chain_log.exists() else ''
    root_json = chain_dir / 'rust_proofs' / 'round_0000_recursive_root.aggregate.json.root.proof.json'
    if not root_json.exists():
        return None
    obj = json.loads(root_json.read_text())
    proof_size = len(obj.get('proof_hex','')) // 2
    stage_count = len(list((chain_dir/'rust_proofs').glob('round_0_client_*_stage*.proof')))
    gas = None; calldata = None; verify_ms = None
    m = re.findall(r'"calldata_bytes":\s*(\d+).*?"gas_used":\s*"?(\d+)"?.*?"verify_tx_ms":\s*(\d+)', txt, re.S)
    if m:
        calldata, gas, verify_ms = map(int, m[-1])
    prove_secs=[]
    for mm in PROVE_SEC_RE.finditer(txt):
        if int(mm.group(3))==0:
            prove_secs.append(int(mm.group(4))/1000.0)
    avg_prove = statistics.mean(prove_secs) if prove_secs else None
    return {'recursive_proof_size_kb': round(proof_size/1024,2), 'recursive_calldata_bytes': calldata, 'recursive_gas': gas, 'recursive_verify_tx_ms': verify_ms, 'avg_prove_per_client_s': round(avg_prove,2) if avg_prove else None, 'stage_proof_count': stage_count}


def parse_nonrec_metrics(export_log: Path, chain_dir: Path):
    if not export_log.exists():
        return None
    txt = export_log.read_text(encoding='utf-8', errors='ignore')
    blocks = []
    for block in JSON_BLOCK_RE.findall(txt):
        try:
            blocks.append(json.loads(block))
        except Exception:
            pass
    if not blocks:
        return None
    gas = sum(int(b.get('gas_used',0)) for b in blocks)
    calldata = sum(int(b.get('calldata_bytes',0)) for b in blocks)
    verify_ms = sum(int(b.get('verify_tx_ms',0)) for b in blocks)
    stage_files = list((chain_dir/'rust_proofs').glob('round_0_client_*_stage*.proof'))
    total_size = sum(p.stat().st_size for p in stage_files)
    return {'nonrec_proof_count': len(stage_files), 'nonrec_total_proof_size_kb': round(total_size/1024,2), 'nonrec_total_calldata_bytes': calldata, 'nonrec_total_gas': gas, 'nonrec_total_verify_tx_ms': verify_ms}


def latest_success_rerun(dataset: str):
    cands = sorted((ROOT/'results/chain_agg_verify').glob(f'hetero_s3_chain_{dataset}_rerun_*'))
    for p in reversed(cands):
        if (p/'rust_proofs'/'round_0000_recursive_root.aggregate.json.root.proof.json').exists():
            return p
    return None


def write_tables(md_path: Path, suite_dir: Path):
    file_cases = read_csv(suite_dir/'manifests/file_cases.csv')
    chain_cases = read_csv(suite_dir/'manifests/chain_cases.csv')
    base_combined = (ROOT/'results/wearable_experiment_summary_local4_combined_20260514.md').read_text(encoding='utf-8')

    hetero_rows=[]
    for row in file_cases:
        if not row['name'].startswith('hetero_'):
            continue
        metrics = parse_file_case_metrics(ROOT/row['result_dir'])
        if not metrics:
            continue
        sc = row['name'].split('_')[1]
        chain = next(r for r in chain_cases if r['name'].replace('chain','file')==row['name'].replace('file','file')) if False else None
        cname = row['name'].replace('_file_','_chain_')
        crow = next((r for r in chain_cases if r['name']==cname), None)
        chain_status = 'failed'
        rec = non = None
        note = ''
        chain_dir = None
        if crow and crow['rc']=='0':
            chain_status = 'ok'
            chain_dir = ROOT/'results/chain_agg_verify'/crow['job_id']
        elif sc=='s3':
            rerun = latest_success_rerun(row['dataset'])
            if rerun:
                chain_status = 'ok(rerun_k20+)'
                chain_dir = rerun
            else:
                note = 'k=18 rows不足'
        if chain_dir:
            log_path = suite_dir/'logs'/f"{cname}.log"
            rec = parse_recursive_metrics(log_path if log_path.exists() else chain_dir/'train_stderr.log', chain_dir)
            export_log = suite_dir/'logs'/f"{cname}_nonrec_export.log"
            if not export_log.exists() and 'rerun' in chain_dir.name:
                export_log = chain_dir/'onchain_nonrec_export.log'
            non = parse_nonrec_metrics(export_log, chain_dir)
        hetero_rows.append({
            'dataset': FRIENDLY[row['dataset']], 'scenario': sc.upper(), 'private_model': row['private_model'], 'proxy_model': row['proxy_model'],
            'final_proxy_acc_pct': metrics['final_proxy_acc_pct'], 'best_proxy_acc_pct': metrics['best_proxy_acc_pct'], 'avg_round_time_s': metrics['avg_round_time_s'],
            'chain_status': chain_status,
            'recursive_gas': rec['recursive_gas'] if rec else '', 'recursive_calldata_bytes': rec['recursive_calldata_bytes'] if rec else '', 'recursive_verify_tx_ms': rec['recursive_verify_tx_ms'] if rec else '',
            'nonrec_total_gas': non['nonrec_total_gas'] if non else '', 'gas_ratio_vs_recursive': round(non['nonrec_total_gas']/rec['recursive_gas'],2) if rec and non and rec['recursive_gas'] else '',
            'note': note,
        })

    scale_rows=[]
    for row in file_cases:
        if not row['name'].startswith('scale_'):
            continue
        metrics = parse_file_case_metrics(ROOT/row['result_dir'])
        cname = row['name'].replace('_file','_chain')
        crow = next((r for r in chain_cases if r['name']==cname), None)
        chain_dir = ROOT/'results/chain_agg_verify'/crow['job_id'] if crow and crow['rc']=='0' else None
        rec = parse_recursive_metrics(suite_dir/'logs'/f'{cname}.log', chain_dir) if chain_dir else None
        non = parse_nonrec_metrics(suite_dir/'logs'/f'{cname}_nonrec_export.log', chain_dir) if chain_dir else None
        scale_rows.append({
            'dataset': FRIENDLY[row['dataset']], 'clients': row['n_clients'], 'final_proxy_acc_pct': metrics['final_proxy_acc_pct'] if metrics else '', 'best_proxy_acc_pct': metrics['best_proxy_acc_pct'] if metrics else '', 'avg_round_time_s': metrics['avg_round_time_s'] if metrics else '',
            'recursive_gas': rec['recursive_gas'] if rec else '', 'recursive_calldata_bytes': rec['recursive_calldata_bytes'] if rec else '', 'recursive_verify_tx_ms': rec['recursive_verify_tx_ms'] if rec else '', 'avg_prove_per_client_s': rec['avg_prove_per_client_s'] if rec else '',
            'nonrec_total_gas': non['nonrec_total_gas'] if non else '', 'gas_ratio_vs_recursive': round(non['nonrec_total_gas']/rec['recursive_gas'],2) if rec and non and rec['recursive_gas'] else '',
        })

    def write_md_table(f, rows):
        if not rows:
            f.write('无数据。\n')
            return
        cols=list(rows[0].keys())
        f.write('| ' + ' | '.join(cols) + ' |\n')
        f.write('|' + '|'.join(['---']*len(cols)) + '|\n')
        for r in rows:
            f.write('| ' + ' | '.join(str(r.get(c,'')) for c in cols) + ' |\n')

    out = ROOT/'results/wearable_experiment_summary_local4_combined_20260514.md'
    with out.open('w', encoding='utf-8') as f:
        f.write(base_combined)
        f.write('\n\n---\n\n# 3. Model Heterogeneity (new completed suite)\n\n')
        write_md_table(f, hetero_rows)
        f.write('\n\n# 4. Scalability (new completed suite)\n\n')
        write_md_table(f, scale_rows)
        f.write('\n\n## Notes\n\n')
        f.write('- 原始 `hetero_s3_chain` 失败原因为 `k=18` 时 `Frontend(NotEnoughRowsAvailable)`；\n')
        f.write('- 若已检测到 `rerun_k20+` 成功结果，则上表已自动替换为补跑结果。\n')
    print(out)

if __name__ == '__main__':
    suite = ROOT/'results/local4_hetero_scale_suite_20260514_123323'
    write_tables(ROOT/'results/wearable_experiment_summary_local4_combined_20260514.md', suite)
