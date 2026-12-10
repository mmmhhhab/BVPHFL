#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional


def to_int(v: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        return int(v)
    except Exception:
        return default


def to_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return default


def read_manifest(path: Path, fields: List[str]) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    rows: List[Dict[str, str]] = []
    with path.open('r', encoding='utf-8', newline='') as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            has_header = csv.Sniffer().has_header(sample)
        except Exception:
            has_header = False

        if has_header:
            for raw in csv.DictReader(f):
                if not raw:
                    continue
                row = {k: (raw.get(k, '') or '') for k in fields}
                # 兼容新增字段
                for k, v in raw.items():
                    if k not in row and k is not None:
                        row[k] = v or ''
                rows.append(row)
        else:
            for raw in csv.reader(f):
                if not raw:
                    continue
                rows.append({fields[i]: (raw[i] if i < len(raw) else '') for i in range(len(fields))})
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    cols = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                cols.append(k)
                seen.add(k)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def fmt(v: Any, d: int = 2) -> str:
    if v is None:
        return ''
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return str(v)
    return f'{float(v):.{d}f}'


def parse_file_case_metrics(result_dir: Path) -> Dict[str, Optional[float]]:
    logs = sorted(result_dir.glob('**/seed_0/client_0.log'))
    if not logs:
        return {}
    txt = logs[0].read_text(encoding='utf-8', errors='ignore')
    def last(pattern: str) -> Optional[float]:
        m = re.findall(pattern, txt)
        return float(m[-1]) if m else None
    return {
        'final_private_acc_pct': last(r'最终私有模型平均准确率: [0-9.]+ \(([0-9.]+)%\)'),
        'final_proxy_acc_pct': last(r'最终代理模型平均准确率: [0-9.]+ \(([0-9.]+)%\)'),
        'best_private_acc_pct': last(r'全局最佳私有模型准确率: [0-9.]+ \(([0-9.]+)%\)'),
        'best_proxy_acc_pct': last(r'全局最佳代理模型准确率: [0-9.]+ \(([0-9.]+)%\)'),
        'avg_round_s': last(r'平均每轮: ([0-9.]+)s'),
        'total_time_s': last(r'总耗时: ([0-9.]+)s'),
        'epsilon_final': last(r'总隐私预算: ε=([0-9.]+)'),
    }


def parse_verify_json(path: Path) -> Dict[str, Optional[float]]:
    if not path.exists():
        return {}
    obj = json.loads(path.read_text(encoding='utf-8'))
    return {
        'gas_used': to_float(obj.get('gas_used')),
        'calldata_bytes': to_float(obj.get('calldata_bytes')),
        'verify_tx_ms': to_float(obj.get('verify_tx_ms')),
        'proof_ok': 1.0 if obj.get('ok') else 0.0,
    }


def parse_chain_case_metrics(job_id: str, suite_dir: Path) -> Dict[str, Any]:
    root = Path('results/chain_agg_verify') / job_id
    rust_dir = root / 'rust_proofs'
    out: Dict[str, Any] = {'job_id': job_id, 'chain_result_dir': str(root)}
    if not root.exists():
        out['exists'] = 0
        return out
    out['exists'] = 1

    manifests = sorted((rust_dir / 'stage_hash_records').glob('training_client*_round0/manifest.json'))
    stage_counts = []
    prove_ms = []
    stage_bytes = []
    for mf in manifests:
        obj = json.loads(mf.read_text(encoding='utf-8'))
        stages = obj.get('stages', []) or []
        stage_counts.append(to_int(obj.get('stage_count'), 0) or 0)
        prove_ms.append(sum(to_float(s.get('elapsed_ms'), 0.0) or 0.0 for s in stages))
        stage_bytes.append(sum(to_int(s.get('proof_size_bytes'), 0) or 0 for s in stages))
    if stage_counts:
        out['client_manifest_count'] = len(stage_counts)
        out['avg_stage_count_per_client'] = mean(stage_counts)
        out['total_nonrec_proof_count_round'] = sum(stage_counts)
        out['avg_prove_time_client_s'] = mean(prove_ms) / 1000.0
        out['avg_nonrec_proof_bytes_client'] = mean(stage_bytes)

    root_json = rust_dir / 'round_0000_recursive_root.aggregate.json.root.proof.json'
    if root_json.exists():
        obj = json.loads(root_json.read_text(encoding='utf-8'))
        out['recursive_proof_bytes'] = len(obj.get('proof_hex', '')) // 2

    rec = parse_verify_json(root / 'onchain_verify' / 'round_0000' / 'verify_result.json')
    out.update({f'recursive_{k}': v for k, v in rec.items()})

    nonrec_summary = root / 'onchain_verify_nonrec' / 'nonrecursive_summary.json'
    if nonrec_summary.exists():
        obj = json.loads(nonrec_summary.read_text(encoding='utf-8'))
        out['nonrec_proof_count'] = obj.get('proof_count')
        out['nonrec_gas_sum'] = obj.get('gas_used_sum')
        out['nonrec_calldata_sum_bytes'] = obj.get('calldata_bytes_sum')
        out['nonrec_verify_tx_sum_ms'] = obj.get('verify_tx_ms_sum')
        out['nonrec_proof_bytes_sum'] = obj.get('proof_bytes_sum')

    gradinv = list((suite_dir / 'privacy').glob(f'*{job_id}*_c0_r0/metrics.json'))
    if gradinv:
        obj = json.loads(gradinv[0].read_text(encoding='utf-8'))
        out['gradinv_cos'] = to_float(obj.get('grad_cos'))
        out['gradinv_psnr'] = to_float(obj.get('nearest_psnr'))
        out['gradinv_mse'] = to_float(obj.get('nearest_mse'))

    train_log = root / 'train_stderr.log'
    if train_log.exists():
        txt = train_log.read_text(encoding='utf-8', errors='ignore')
        r = re.findall(r'最终代理模型平均准确率: [0-9.]+ \(([0-9.]+)%\)', txt)
        if r:
            out['chain_final_proxy_acc_pct'] = float(r[-1])
        r = re.findall(r'最终私有模型平均准确率: [0-9.]+ \(([0-9.]+)%\)', txt)
        if r:
            out['chain_final_private_acc_pct'] = float(r[-1])
    return out


def parse_attack_receipts(job_id: str, malicious_clients_text: str) -> Dict[str, Any]:
    payload_root = Path('chain_payloads') / job_id
    receipts = payload_root / f'verify_receipts_{job_id}.json'
    out: Dict[str, Any] = {}
    if not receipts.exists():
        return out
    try:
        mal = {int(x) for x in json.loads(malicious_clients_text or '[]')}
    except Exception:
        mal = set()
    obj = json.loads(receipts.read_text(encoding='utf-8'))
    rounds = obj.get('rounds', {})
    total_updates = total_mal = total_benign = rejected_mal = accepted_mal = rejected_benign = 0
    if isinstance(rounds, dict):
        for _, row in rounds.items():
            if not isinstance(row, dict):
                continue
            for cid_raw, info in row.items():
                try:
                    cid = int(cid_raw)
                except Exception:
                    continue
                verified = bool(info.get('verified', False)) if isinstance(info, dict) else bool(info)
                total_updates += 1
                if cid in mal:
                    total_mal += 1
                    if verified:
                        accepted_mal += 1
                    else:
                        rejected_mal += 1
                else:
                    total_benign += 1
                    if not verified:
                        rejected_benign += 1
    out.update({
        'total_updates': total_updates,
        'total_malicious_updates': total_mal,
        'rejected_malicious_updates': rejected_mal,
        'accepted_malicious_updates': accepted_mal,
        'rejected_benign_updates': rejected_benign,
        'false_accept_rate_pct': (100.0 * accepted_mal / total_mal) if total_mal else None,
        'false_reject_rate_pct': (100.0 * rejected_benign / total_benign) if total_benign else None,
    })
    return out


def render_md(title: str, rows: List[Dict[str, Any]], cols: List[str]) -> str:
    lines = [f'## {title}', '', '| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for r in rows:
        lines.append('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |')
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('suite_dir')
    args = ap.parse_args()
    suite_dir = Path(args.suite_dir)
    out_dir = suite_dir / 'summary'
    out_dir.mkdir(parents=True, exist_ok=True)

    file_rows = []
    for row in read_manifest(suite_dir / 'manifests' / 'file_cases.csv', ['name','mode','dataset','n_clients','private_model','proxy_model','dp_flag','noise','n_rounds','n_epochs','file_gradient_aggregation','malicious_clients','malicious_mode','malicious_strength','rc','result_dir','log_file']):
        metrics = parse_file_case_metrics(Path(row['result_dir'])) if to_int(row['rc']) == 0 else {}
        file_rows.append({**row, **metrics})

    chain_rows = []
    for row in read_manifest(suite_dir / 'manifests' / 'chain_cases.csv', ['name','mode','dataset','n_clients','private_model','proxy_model','dp_flag','noise','n_rounds','malicious_clients','malicious_mode','malicious_strength','root_onchain','reject_round_on_error','delegate_strict','aggregate_verified_only','min_verified_clients','rc','job_id','log_file']):
        metrics = parse_chain_case_metrics(row['job_id'], suite_dir) if to_int(row['rc']) == 0 else {}
        attack_metrics = parse_attack_receipts(row['job_id'], row.get('malicious_clients', '[]')) if to_int(row['rc']) == 0 else {}
        chain_rows.append({**row, **metrics, **attack_metrics})

    write_csv(out_dir / 'file_cases_summary.csv', file_rows)
    write_csv(out_dir / 'chain_cases_summary.csv', chain_rows)

    utility_rows = []
    for name in ['clean_file_nodp_8c30r', 'clean_file_dp_8c30r']:
        r = next((x for x in file_rows if x['name'] == name), None)
        if r:
            utility_rows.append({
                'case': name,
                'private_model': r.get('private_model',''),
                'proxy_model': r.get('proxy_model',''),
                'final_proxy_acc_pct': fmt(r.get('final_proxy_acc_pct')),
                'best_proxy_acc_pct': fmt(r.get('best_proxy_acc_pct')),
                'final_private_acc_pct': fmt(r.get('final_private_acc_pct')),
                'avg_round_s': fmt(r.get('avg_round_s')),
                'epsilon_final': fmt(r.get('epsilon_final'), 4),
            })

    chain_table_rows = []
    for r in chain_rows:
        chain_table_rows.append({
            'case': r.get('name',''),
            'recursive_verify_count': 1 if r.get('recursive_gas_used') else '',
            'nonrec_verify_count': r.get('nonrec_proof_count',''),
            'recursive_proof_kb': fmt((r.get('recursive_proof_bytes') or 0)/1024.0 if r.get('recursive_proof_bytes') else None),
            'nonrec_proof_kb_sum': fmt((r.get('nonrec_proof_bytes_sum') or 0)/1024.0 if r.get('nonrec_proof_bytes_sum') else None),
            'recursive_calldata_bytes': fmt(r.get('recursive_calldata_bytes'),0),
            'nonrec_calldata_bytes_sum': fmt(r.get('nonrec_calldata_sum_bytes'),0),
            'recursive_gas': fmt(r.get('recursive_gas_used'),0),
            'nonrec_gas_sum': fmt(r.get('nonrec_gas_sum'),0),
            'recursive_verify_ms': fmt(r.get('recursive_verify_tx_ms'),0),
            'nonrec_verify_ms_sum': fmt(r.get('nonrec_verify_tx_sum_ms'),0),
            'prove_time_client_s': fmt(r.get('avg_prove_time_client_s')),
            'avg_stage_count_client': fmt(r.get('avg_stage_count_per_client')),
            'gradinv_cos': fmt(r.get('gradinv_cos'),4),
            'gradinv_psnr': fmt(r.get('gradinv_psnr'),2),
        })

    attack_rows = []
    ungated_idx = {r['name']: r for r in file_rows if 'attack_' in r.get('name', '')}
    gated_idx = {r['name']: r for r in chain_rows if 'attack_' in r.get('name', '')}
    for name, fr in sorted(ungated_idx.items()):
        gate_name = name.replace('_nogate_', '_gate_').replace('_file_', '_chain_')
        gr = gated_idx.get(gate_name, {})
        attack_rows.append({
            'case': name.replace('attack_', '').replace('_file_dp_4c30r', ''),
            'ungated_final_proxy_acc_pct': fmt(fr.get('final_proxy_acc_pct')),
            'ungated_best_proxy_acc_pct': fmt(fr.get('best_proxy_acc_pct')),
            'ungated_avg_round_s': fmt(fr.get('avg_round_s')),
            'gated_final_proxy_acc_pct': fmt(gr.get('chain_final_proxy_acc_pct')),
            'gated_rejected_malicious_updates': (
                f"{int(gr.get('rejected_malicious_updates', 0))}/{int(gr.get('total_malicious_updates', 0))}"
                if gr.get('total_malicious_updates') is not None else ''
            ),
            'gated_false_accept_rate_pct': fmt(gr.get('false_accept_rate_pct')),
            'gated_false_reject_rate_pct': fmt(gr.get('false_reject_rate_pct')),
            'gated_recursive_gas': fmt(gr.get('recursive_gas_used'), 0),
            'gated_recursive_verify_ms': fmt(gr.get('recursive_verify_tx_ms'), 0),
            'gated_prove_time_client_s': fmt(gr.get('avg_prove_time_client_s')),
        })

    scale_rows = []
    for clients in ('4', '8'):
        fr = next((x for x in file_rows if x.get('name') == f'scale_clean_file_dp_{clients}c30r'), None)
        cr = next((x for x in chain_rows if x.get('name') == f'scale_clean_chain_dp_{clients}c1r'), None)
        if fr or cr:
            scale_rows.append({
                'clients': clients,
                'file_final_proxy_acc_pct': fmt((fr or {}).get('final_proxy_acc_pct')),
                'file_best_proxy_acc_pct': fmt((fr or {}).get('best_proxy_acc_pct')),
                'file_avg_round_s': fmt((fr or {}).get('avg_round_s')),
                'file_epsilon_final': fmt((fr or {}).get('epsilon_final'), 4),
                'chain_recursive_proof_kb': fmt((((cr or {}).get('recursive_proof_bytes') or 0) / 1024.0) if (cr or {}).get('recursive_proof_bytes') else None),
                'chain_recursive_gas': fmt((cr or {}).get('recursive_gas_used'), 0),
                'chain_recursive_verify_ms': fmt((cr or {}).get('recursive_verify_tx_ms'), 0),
                'chain_prove_time_client_s': fmt((cr or {}).get('avg_prove_time_client_s')),
                'chain_avg_stage_count_client': fmt((cr or {}).get('avg_stage_count_per_client')),
            })

    md_parts = []
    if utility_rows:
        md_parts.append(render_md('Utility / DP', utility_rows, ['case','private_model','proxy_model','final_proxy_acc_pct','best_proxy_acc_pct','final_private_acc_pct','avg_round_s','epsilon_final']))
    if chain_table_rows:
        md_parts.append(render_md('Chain / Recursive vs Non-recursive / Privacy Risk', chain_table_rows, ['case','recursive_verify_count','nonrec_verify_count','recursive_proof_kb','nonrec_proof_kb_sum','recursive_calldata_bytes','nonrec_calldata_bytes_sum','recursive_gas','nonrec_gas_sum','recursive_verify_ms','nonrec_verify_ms_sum','prove_time_client_s','avg_stage_count_client','gradinv_cos','gradinv_psnr']))
    if attack_rows:
        md_parts.append(render_md('Forged Submission: Ungated vs Gated', attack_rows, ['case','ungated_final_proxy_acc_pct','ungated_best_proxy_acc_pct','ungated_avg_round_s','gated_final_proxy_acc_pct','gated_rejected_malicious_updates','gated_false_accept_rate_pct','gated_false_reject_rate_pct','gated_recursive_gas','gated_recursive_verify_ms','gated_prove_time_client_s']))
    if scale_rows:
        md_parts.append(render_md('Scalability (4c vs 8c)', scale_rows, ['clients','file_final_proxy_acc_pct','file_best_proxy_acc_pct','file_avg_round_s','file_epsilon_final','chain_recursive_proof_kb','chain_recursive_gas','chain_recursive_verify_ms','chain_prove_time_client_s','chain_avg_stage_count_client']))
    (out_dir / 'tables.md').write_text('\n\n'.join(md_parts) + ('\n' if md_parts else ''), encoding='utf-8')
    print(out_dir / 'tables.md')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
