#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from client import init_model
from utils import evaluate_model_detailed
from scripts.federated_datasets.prepare_fed_maternal_health import ensure_csv, LABEL_MAP, stratified_split
from scripts.federated_datasets.prepare_fed_ctu_uhb_ctg import _stratified_record_split, _read_ph_from_header, _load_record, _window_signal
from scripts.federated_datasets.common_fed_windowed import encode_to_image28


def infer_model_type_from_path(path: Path, which: str = 'proxy') -> str:
    text = str(path)
    key = 'xm_' if which == 'proxy' else 'pm_'
    if key in text:
        seg = text.split(key, 1)[1]
        return seg.split('_bs_', 1)[0]
    if 'HeartMLP' in text:
        return 'HeartMLP'
    return 'cnn1'


def load_model(ckpt: Path, model_type: str, in_channel: int, n_class: int):
    model = init_model(model_type, in_channel, n_class)
    state = torch.load(str(ckpt), map_location='cpu')
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def maternal_test_with_groups(dataset_dir: Path) -> Tuple[Tuple[np.ndarray, np.ndarray], Dict[str, np.ndarray]]:
    manifest = json.loads((dataset_dir / 'manifest.json').read_text())
    split = manifest['split']
    raw_root = Path('datasets/Maternal_Health_Risk_raw')
    csv_path = ensure_csv(raw_root, no_download=True)
    df = pd.read_csv(csv_path)
    x_raw = df[["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]].copy()
    x_num = x_raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x_num = x_num.fillna(x_num.median(numeric_only=True)).astype(np.float32).values
    y = df['RiskLevel'].astype(str).str.strip().str.lower().map(LABEL_MAP).astype(np.int64).values
    train_idx, test_idx = stratified_split(y, float(split['test_ratio']), int(split['seed']))
    x_train_raw = x_num[train_idx]
    x_test_raw = x_num[test_idx]
    y_test = y[test_idx]
    mean = x_train_raw.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_train_raw.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    x_test_std = ((x_test_raw - mean) / std).astype(np.float32)
    X = np.zeros((x_test_std.shape[0], 13), dtype=np.float32)
    X[:, :x_test_std.shape[1]] = x_test_std
    X = X.reshape(x_test_std.shape[0], 1, 1, 13)
    age = x_test_raw[:, 0]
    sbp = x_test_raw[:, 1]
    dbp = x_test_raw[:, 2]
    bs = x_test_raw[:, 3]
    groups = {
        'age_lt25': age < 25,
        'age_25_34': (age >= 25) & (age < 35),
        'age_ge35': age >= 35,
        'high_bp': (sbp >= 140) | (dbp >= 90),
        'high_bs': bs >= 8.0,
    }
    return (X, y_test), groups


def ctu_test_with_groups(dataset_dir: Path) -> Tuple[Tuple[np.ndarray, np.ndarray], Dict[str, np.ndarray]]:
    manifest = json.loads((dataset_dir / 'manifest.json').read_text())
    split = manifest['split']
    src = manifest['source']
    raw_root = Path(src['raw_root'])
    record_names = [p.stem for p in sorted(raw_root.glob('*.hea')) if p.stem.isdigit()]
    record_items = []
    record_ph = {}
    threshold = 7.15
    for rec in record_names:
        ph = _read_ph_from_header(raw_root / f'{rec}.hea')
        record_items.append((rec, 1 if ph < threshold else 0))
        record_ph[rec] = ph
    train_records, test_records = _stratified_record_split(record_items, float(split['test_ratio']), int(split['seed']))
    Xs, Ys = [], []
    severe_mask, borderline_mask, normal_mask = [], [], []
    for rec, label in test_records:
        sig = _load_record(raw_root / rec)
        xw, yw = _window_signal(sig, label, int(src['window_size']), int(src['window_step']))
        ximg = encode_to_image28(xw)
        Xs.append(ximg)
        Ys.append(yw)
        ph = record_ph[rec]
        n = int(yw.shape[0])
        severe_mask.extend([ph < 7.05] * n)
        borderline_mask.extend([(ph >= 7.05) and (ph < 7.15)] * n)
        normal_mask.extend([ph >= 7.15] * n)
    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)
    groups = {
        'severe_acidosis': np.asarray(severe_mask, dtype=bool),
        'borderline_acidosis': np.asarray(borderline_mask, dtype=bool),
        'normal_ph': np.asarray(normal_mask, dtype=bool),
    }
    return (X, Y), groups


def subgroup_metrics(model, data, dataset_name: str, groups: Dict[str, np.ndarray]):
    X, y = data
    rows = []
    for gname, mask in groups.items():
        if int(mask.sum()) <= 0:
            continue
        args = SimpleNamespace(dataset=dataset_name)
        m = evaluate_model_detailed(model, (X[mask], y[mask]), args)
        rows.append({
            'group': gname,
            'n': int(mask.sum()),
            'accuracy': m.get('accuracy'),
            'macro_f1': m.get('macro_f1'),
            'auc': m.get('auc'),
            'sensitivity': m.get('sensitivity'),
            'specificity': m.get('specificity'),
            'low_ph_recall': m.get('low_ph_recall'),
            'high_risk_recall': m.get('high_risk_recall'),
        })
    return rows


def summarize_gap(rows: List[Dict], key: str):
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    if not vals:
        return None, None
    return float(min(vals)), float(max(vals) - min(vals))


def default_ckpts() -> Dict[str, Dict[str, List[Path]]]:
    base = Path('results')
    return {
        'maternal': {
            'ProxyFL': [
                base / 'strict_compare_local4_20260525_190607/maternal_proxyfl_file_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_0/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_1/maternal_proxyfl_file_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_1/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_2/maternal_proxyfl_file_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_2/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_3/maternal_proxyfl_file_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_3/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_4/maternal_proxyfl_file_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_4/final_proxy_model_client0.pt',
            ],
            'ZKHFL': [
                base / 'strict_compare_local4_20260525_190607/maternal_zkproxy_chain_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_0/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_1/maternal_zkproxy_chain_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_1/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_2/maternal_zkproxy_chain_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_2/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_3/maternal_zkproxy_chain_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_3/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_4/maternal_zkproxy_chain_30r/fed_maternal_health_4c/algo_ProxyFL_clients_4_part_class_data_205_pm_HeartMLP_xm_HeartMLP_bs_32_ep_1_lr_0.05_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_4/final_proxy_model_client0.pt',
            ],
        },
        'ctu': {
            'ProxyFL': [
                base / 'strict_compare_local4_20260525_190607/ctu_proxyfl_file_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_0/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_1/ctu_proxyfl_file_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_1/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_2/ctu_proxyfl_file_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_2/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_3/ctu_proxyfl_file_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_3/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_4/ctu_proxyfl_file_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_4/final_proxy_model_client0.pt',
            ],
            'ZKHFL': [
                base / 'strict_compare_local4_20260525_190607/ctu_zkproxy_chain_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_0/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_1/ctu_zkproxy_chain_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_1/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_142432/seed_2/ctu_zkproxy_chain_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_2/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_3/ctu_zkproxy_chain_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_3/final_proxy_model_client0.pt',
                base / 'strict_compare_local4_multiseed_20260526_151420/seed_4/ctu_zkproxy_chain_30r/fed_ctu_uhb_ctg_8c/algo_ProxyFL_clients_8_part_class_data_4914_pm_cnn1_xm_cnn1_bs_128_ep_1_lr_0.01_mom_0.9_dpsgd_1_noise_1.0_clip_1.0/seed_4/final_proxy_model_client0.pt',
            ],
        }
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='results/womencentric_subgroup_eval_20260601')
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    maternal_data, maternal_groups = maternal_test_with_groups(Path('datasets/fed_maternal_health_4c'))
    ctu_data, ctu_groups = ctu_test_with_groups(Path('datasets/fed_ctu_uhb_ctg_8c'))

    registry = default_ckpts()
    rows = []
    for dataset_key, modes in registry.items():
        data = maternal_data if dataset_key == 'maternal' else ctu_data
        groups = maternal_groups if dataset_key == 'maternal' else ctu_groups
        dataset_name = 'fed_maternal_health_4c' if dataset_key == 'maternal' else 'fed_ctu_uhb_ctg_8c'
        for mode, ckpts in modes.items():
            all_group_rows = []
            for ckpt in ckpts:
                if not ckpt.exists():
                    continue
                model_type = infer_model_type_from_path(ckpt, 'proxy')
                in_channel = 1
                n_class = 3 if dataset_key == 'maternal' else 2
                model = load_model(ckpt, model_type, in_channel, n_class)
                group_rows = subgroup_metrics(model, data, dataset_name, groups)
                seed = int(ckpt.parent.name.split('_')[-1]) if ckpt.parent.name.startswith('seed_') else 0
                for r in group_rows:
                    r.update({'dataset': dataset_key, 'mode': mode, 'seed': seed})
                    rows.append(r)
                    all_group_rows.append(r)
            # summary gap across selected subgroups
            if all_group_rows:
                key = 'high_risk_recall' if dataset_key == 'maternal' else 'low_ph_recall'
                by_group = {}
                for r in all_group_rows:
                    by_group.setdefault(r['group'], []).append(r)
                grp_means = []
                for g, items in by_group.items():
                    vals = [x[key] for x in items if x.get(key) is not None]
                    if vals:
                        grp_means.append((g, float(np.mean(vals))))
                if grp_means:
                    worst = min(v for _, v in grp_means)
                    best = max(v for _, v in grp_means)
                    rows.append({'dataset': dataset_key, 'mode': mode, 'seed': 'ALL', 'group': 'SUMMARY', 'n': len(grp_means), 'accuracy': None, 'macro_f1': None, 'auc': None, 'sensitivity': None, 'specificity': None, 'low_ph_recall': worst if dataset_key!='maternal' else None, 'high_risk_recall': worst if dataset_key=='maternal' else None, 'gap': best - worst})

    csv_path = out_dir / 'subgroup_eval.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        fields = ['dataset','mode','seed','group','n','accuracy','macro_f1','auc','sensitivity','specificity','low_ph_recall','high_risk_recall','gap']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # markdown summary
    lines = ['# Women-centric subgroup fairness / safety summary', '']
    for dataset_key in ['maternal','ctu']:
        lines.append(f'## {dataset_key}')
        lines.append('')
        lines.append('| mode | group | accuracy | macro_f1 | sensitivity | specificity | risk_recall | gap |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|')
        for mode in ['ProxyFL','ZKHFL']:
            dataset_rows = [r for r in rows if r['dataset']==dataset_key and r['mode']==mode and r['group']!='SUMMARY']
            grouped = {}
            for r in dataset_rows:
                grouped.setdefault(r['group'], []).append(r)
            summary = next((r for r in rows if r['dataset']==dataset_key and r['mode']==mode and r['group']=='SUMMARY'), None)
            for g, items in grouped.items():
                mean = lambda k: float(np.mean([x[k] for x in items if x.get(k) is not None])) if any(x.get(k) is not None for x in items) else None
                risk_key = 'high_risk_recall' if dataset_key=='maternal' else 'low_ph_recall'
                lines.append(f"| {mode} | {g} | {mean('accuracy'):.4f} | {mean('macro_f1'):.4f} | {mean('sensitivity'):.4f} | {mean('specificity'):.4f} | {mean(risk_key):.4f} |  |")
            if summary:
                risk_key = 'high_risk_recall' if dataset_key=='maternal' else 'low_ph_recall'
                worst = summary[risk_key]
                gap = summary['gap']
                lines.append(f"| {mode} | worst-group summary |  |  |  |  | {worst:.4f} | {gap:.4f} |")
        lines.append('')
    (out_dir / 'subgroup_eval.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(out_dir / 'subgroup_eval.md')


if __name__ == '__main__':
    main()
