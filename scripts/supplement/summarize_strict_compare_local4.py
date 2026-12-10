#!/usr/bin/env python3
import argparse, csv, json, re
from pathlib import Path
from statistics import mean

DISPLAY = {
    'fed_ninfea_8c': 'NInFEA',
    'fed_ctu_uhb_ctg_8c': 'CTU-UHB Intrapartum CTG',
    'fed_ppg_dalia_female_8c': 'PPG-DaLiA (female-only)',
    'fed_maternal_health_4c': 'Maternal Health Risk Dataset',
}

ROUND_RE = re.compile(r'\[Round\s+(\d+)\]\s+完成，耗时:\s*([0-9.]+)s')
PROVE_RE = re.compile(r'ProxyZK train \(client=(\d+), round=(\d+)\).*?耗时:\s*([0-9]+) ms')
JOB_RE = re.compile(r'\[chain-agg\] JOB_ID=(.+)')
GAS_RE = re.compile(r'"gas_used":\s*"?(\d+)"?')
CALLDATA_RE = re.compile(r'"calldata_bytes":\s*(\d+)')
VERIFY_TX_RE = re.compile(r'"verify_tx_ms":\s*(\d+)')


def read_manifest(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def find_client0_log(result_dir: Path):
    hits = list(result_dir.rglob('client_0.log'))
    return hits[0] if hits else None


def parse_summary(result_dir: Path):
    s = result_dir / 'summary.csv'
    if not s.exists():
        hits = list(result_dir.rglob('summary.csv'))
        if hits:
            s = hits[0]
        else:
            health_hits = list(result_dir.rglob('health_metrics_summary.csv'))
            if not health_hits:
                return {}
            s = health_hits[0]
            with s.open(newline='') as f:
                rows = list(csv.DictReader(f))
            all_row = next((r for r in rows if r.get('client') == 'ALL'), rows[-1] if rows else None)
            if not all_row:
                return {}
            return {
                'final_proxy_acc_pct': float(all_row['proxy_accuracy']) * 100.0,
                'best_proxy_acc_pct': float(all_row['proxy_accuracy']) * 100.0,
                'final_private_acc_pct': float(all_row['private_accuracy']) * 100.0,
                'best_private_acc_pct': float(all_row['private_accuracy']) * 100.0,
            }
    with s.open(newline='') as f:
        rows = list(csv.DictReader(f))
    all_row = next((r for r in rows if r.get('client') == 'ALL'), rows[-1] if rows else None)
    if not all_row:
        return {}
    return {
        'final_proxy_acc_pct': float(all_row['final_proxy_acc']) * 100.0,
        'best_proxy_acc_pct': float(all_row['best_proxy_acc']) * 100.0,
        'final_private_acc_pct': float(all_row['final_private_acc']) * 100.0,
        'best_private_acc_pct': float(all_row['best_private_acc']) * 100.0,
    }


def parse_avg_round_s(client0_log: Path):
    vals = []
    if not client0_log or not client0_log.exists():
        return None
    for line in client0_log.read_text(errors='ignore').splitlines():
        m = ROUND_RE.search(line)
        if m:
            vals.append(float(m.group(2)))
    return mean(vals) if vals else None


def parse_proof(log_file: Path):
    text = log_file.read_text(errors='ignore') if log_file.exists() else ''
    job_id = None
    for line in text.splitlines():
        m = JOB_RE.search(line)
        if m:
            job_id = m.group(1).strip()
            break
    prove_ms = [int(m.group(3)) for m in PROVE_RE.finditer(text)]
    gas = int(GAS_RE.findall(text)[-1]) if GAS_RE.findall(text) else None
    calldata = int(CALLDATA_RE.findall(text)[-1]) if CALLDATA_RE.findall(text) else None
    verify_tx = int(VERIFY_TX_RE.findall(text)[-1]) if VERIFY_TX_RE.findall(text) else None
    proof_kb = None
    if job_id:
        summary_json = Path(f'results/chain_agg_verify/{job_id}/chain_agg_verify_summary.json')
        if summary_json.exists():
            try:
                data = json.loads(summary_json.read_text())
                rounds = data.get('rounds') or []
                if rounds and rounds[0].get('round_root_proof'):
                    rp = Path(rounds[0]['round_root_proof'])
                    if rp.exists():
                        proof_kb = rp.stat().st_size / 1024.0
            except Exception:
                pass
    return {
        'recursive_proof_size_kb': proof_kb,
        'recursive_total_prove_s': sum(prove_ms) / 1000.0 if prove_ms else None,
        'recursive_avg_prove_per_client_s': (sum(prove_ms) / len(prove_ms) / 1000.0) if prove_ms else None,
        'recursive_verify_tx_ms': verify_tx,
        'recursive_calldata_bytes': calldata,
        'recursive_gas': gas,
        'job_id': job_id,
    }


def fmt(x, nd=2):
    if x is None:
        return ''
    return f'{x:.{nd}f}' if isinstance(x, float) else str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite-dir', required=True)
    args = ap.parse_args()
    suite_dir = Path(args.suite_dir)
    rows = read_manifest(suite_dir / 'manifest.csv')
    by_dataset = {}
    for row in rows:
        ds = row['dataset']
        by_dataset.setdefault(ds, {})[row['mode']] = row

    csv_out = suite_dir / 'strict_compare_table.csv'
    md_out = suite_dir / 'strict_compare_table.md'

    header = [
        'dataset','clients','proxyfl_final_proxy_acc_pct','proxyfl_best_proxy_acc_pct','proxyfl_avg_round_s',
        'zkproxy_final_proxy_acc_pct','zkproxy_best_proxy_acc_pct','zkproxy_avg_round_s','acc_delta_pp',
        'recursive_proof_size_kb','recursive_calldata_bytes','recursive_gas','recursive_verify_tx_ms',
        'recursive_total_prove_s','recursive_avg_prove_per_client_s'
    ]

    table_rows = []
    for ds, group in by_dataset.items():
        row = {'dataset': DISPLAY.get(ds, ds)}
        file_case = group.get('file')
        chain_case = group.get('chain_utility')
        proof_case = group.get('chain_proof')
        if file_case:
            row['clients'] = file_case['n_clients']
            rdir = Path(file_case['result_dir'])
            row.update({f'proxyfl_{k}':v for k,v in parse_summary(rdir).items() if 'proxy' in k})
            row['proxyfl_avg_round_s'] = parse_avg_round_s(find_client0_log(rdir))
        if chain_case:
            rdir = Path(chain_case['result_dir'])
            row.update({f'zkproxy_{k}':v for k,v in parse_summary(rdir).items() if 'proxy' in k})
            row['zkproxy_avg_round_s'] = parse_avg_round_s(find_client0_log(rdir))
        if row.get('zkproxy_final_proxy_acc_pct') is not None and row.get('proxyfl_final_proxy_acc_pct') is not None:
            row['acc_delta_pp'] = row['zkproxy_final_proxy_acc_pct'] - row['proxyfl_final_proxy_acc_pct']
        if proof_case:
            row.update(parse_proof(Path(proof_case['log_file'])))
        table_rows.append(row)

    order = ['NInFEA','CTU-UHB Intrapartum CTG','PPG-DaLiA (female-only)','Maternal Health Risk Dataset']
    table_rows.sort(key=lambda r: order.index(r['dataset']) if r['dataset'] in order else 999)

    with csv_out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in table_rows:
            w.writerow({k:r.get(k) for k in header})

    lines = ['# Strict comparison table (fresh rerun)', '',
             '口径：同一数据集、同一轮数、同一 DP-SGD / 模型 / 优化器配置；只改变聚合后端（ProxyFL file/MPI vs ZKProxy chain）。', '',
             '| ' + ' | '.join(header) + ' |',
             '|'+ '|'.join(['---']*len(header)) + '|']
    for r in table_rows:
        vals = []
        for k in header:
            v = r.get(k)
            if isinstance(v, float):
                vals.append(fmt(v, 2))
            else:
                vals.append(str(v) if v is not None else '')
        lines.append('| ' + ' | '.join(vals) + ' |')
    md_out.write_text('\n'.join(lines) + '\n')

if __name__ == '__main__':
    main()
