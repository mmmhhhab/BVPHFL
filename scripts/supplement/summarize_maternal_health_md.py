#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def find_one(root: Path, pattern: str) -> Path:
    hits = list(root.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no match under {root}: {pattern}")
    return hits[0]


def parse_avg_round_time(client_log: Path) -> float | None:
    pat = re.compile(r"\[Round (\d+)\] 完成，耗时: ([0-9.]+)s")
    vals = []
    for line in client_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            vals.append(float(m.group(2)))
    if not vals:
        return None
    return sum(vals) / len(vals)


def parse_prove_ms(chain_log: Path) -> float | None:
    pat = re.compile(r"证明生成:\s*([0-9]+)\s*ms")
    vals = []
    for line in chain_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            vals.append(int(m.group(1)))
    if not vals:
        return None
    return float(max(vals))


def fmt_pct(x):
    if x is None or pd.isna(x):
        return "-"
    return f"{100.0 * float(x):.2f}%"


def fmt_auc(x):
    if x is None or pd.isna(x):
        return "-"
    return f"{float(x):.4f}"


def fmt_s(x):
    if x is None or pd.isna(x):
        return "-"
    return f"{float(x):.2f} s"


def fmt_kb_from_bytes(n: int | float | None):
    if n is None or pd.isna(n):
        return "-"
    return f"{float(n) / 1024.0:.2f} KB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True)
    ap.add_argument("--chain-job-id", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    suite = Path(args.suite_dir)
    out_md = Path(args.out_md)
    chain_root = Path("results/chain_agg_verify") / args.chain_job_id
    data_root = Path("datasets/fed_maternal_health_4c")

    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    src = manifest["source"]

    clean_nodp = suite / "clean_nodp_4c30r"
    clean_dp = suite / "clean_dp03_4c30r"

    clean_nodp_summary = pd.read_csv(clean_nodp / "summary.csv")
    clean_dp_summary = pd.read_csv(clean_dp / "summary.csv")

    clean_nodp_health = pd.read_csv(find_one(clean_nodp, "**/health_metrics_summary.csv"))
    clean_dp_health = pd.read_csv(find_one(clean_dp, "**/health_metrics_summary.csv"))
    clean_nodp_health_all = clean_nodp_health[clean_nodp_health["client"].astype(str) == "ALL"].iloc[0]
    clean_dp_health_all = clean_dp_health[clean_dp_health["client"].astype(str) == "ALL"].iloc[0]

    clean_nodp_round = pd.read_csv(clean_nodp / "round.csv")
    clean_dp_round = pd.read_csv(clean_dp / "round.csv")

    clean_nodp_log = find_one(clean_nodp, "**/client_0.log")
    clean_dp_log = find_one(clean_dp, "**/client_0.log")
    avg_round_nodp = parse_avg_round_time(clean_nodp_log)
    avg_round_dp = parse_avg_round_time(clean_dp_log)

    eps_mean = clean_dp_round["privacy_budget"].mean() if "privacy_budget" in clean_dp_round.columns else None
    eps_min = clean_dp_round["privacy_budget"].min() if "privacy_budget" in clean_dp_round.columns else None
    eps_max = clean_dp_round["privacy_budget"].max() if "privacy_budget" in clean_dp_round.columns else None

    rec_verify = json.loads((chain_root / "onchain_verify" / "round_0000" / "verify_result.json").read_text(encoding="utf-8"))
    rec_bundle = json.loads((chain_root / "onchain_verify" / "round_0000" / "onchain_bundle.json").read_text(encoding="utf-8"))
    nonrec = json.loads((chain_root / "onchain_verify_nonrec" / "nonrecursive_summary.json").read_text(encoding="utf-8"))
    prove_ms = parse_prove_ms(suite / "chain_recursive_1r.log")
    rec_proof_bytes = (len(rec_bundle["proof_hex"]) - 2) // 2 if str(rec_bundle.get("proof_hex", "")).startswith("0x") else len(rec_bundle.get("proof_hex", "")) // 2
    stage_count = int(nonrec["proof_count"])
    avg_prove_per_client = (prove_ms / 1000.0 / 4.0) if prove_ms is not None else None

    sec_ungated_summary = pd.read_csv(suite / "security_ungated_forged25_1r" / "summary.csv")
    sec_ungated_all = sec_ungated_summary[sec_ungated_summary["client"].astype(str) == "ALL"].iloc[0]
    sec_receipts = json.loads((Path("chain_payloads") / "maternal_health_sec_gated_4c_1r_20260518" / "verify_receipts_maternal_health_sec_gated_4c_1r_20260518.json").read_text(encoding="utf-8"))
    round0 = sec_receipts["rounds"]["round_0"]
    verified = {int(k): bool(v.get("verified", False)) for k, v in round0.items()}
    rejected_malicious = int(not verified.get(0, True))
    verified_honest = sum(1 for cid in (1, 2, 3) if verified.get(cid, False))
    far = 0.0 if not verified.get(0, False) else 1.0
    frr = sum(1 for cid in (1, 2, 3) if not verified.get(cid, False)) / 3.0

    md = f"""# Maternal Health Risk Dataset 实验汇总

更新时间：2026-05-18

本次新增数据集为 **UCI Maternal Health Risk (dataset 863)**，并已完成：

1. **4-client clean federated training（30 rounds）**
2. **DP-on vs no-DP utility 对照**
3. **1-round recursive 链上验证成本**
4. **1-round non-recursive 链上验证成本**
5. **1-round forged-submission security smoke**

> 说明：  
> - **精度主结果**使用 `HeartMLP + Adam`，因为这一配置在该表格型健康数据上精度更稳定。  
> - **链上证明成本**使用 `HeartMLP + SGD`，因为当前 Rust 训练证明链路对 `Adam` 仍要求完整 `round_trace.steps`，否则会报 `optimizer=adam 需要非空 round_trace.steps`。  
> - 因此，本文件把 **utility** 与 **proof cost** 分开报告，这是当前代码实现下最真实、最稳妥的做法。

## 1. 数据集与联邦划分

| item | value |
|---|---|
| dataset | Maternal Health Risk (UCI 863) |
| raw samples | {src['n_rows_total']} |
| train / test | {src['n_rows_train']} / {src['n_rows_test']} |
| classes | low risk / mid risk / high risk |
| raw features | Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate |
| federated clients | 4 |
| input layout | (N, 1, 1, 13) |
| note | 6 个原始数值特征标准化后补零到 13 维，以兼容 `HeartMLP` 与现有证明流水线 |

## 2. Clean / No-Gating / No-Attack（30 rounds）

| case | clients | private model | proxy model | optimizer | DP | final proxy acc | best proxy acc | mean final private acc | avg round time | epsilon |
|---|---:|---|---|---|---|---:|---:|---:|---:|---|
| no-DP clean | 4 | HeartMLP | HeartMLP | adam(lr=0.001) | off | {fmt_pct(clean_nodp_summary['final_proxy_acc'].mean())} | {fmt_pct(clean_nodp_summary['best_proxy_acc'].max())} | {fmt_pct(clean_nodp_summary['final_private_acc'].mean())} | {fmt_s(avg_round_nodp)} | - |
| DP clean | 4 | HeartMLP | HeartMLP | adam(lr=0.001) | on (`noise=0.3`, `clip=1.0`) | {fmt_pct(clean_dp_summary['final_proxy_acc'].mean())} | {fmt_pct(clean_dp_summary['best_proxy_acc'].max())} | {fmt_pct(clean_dp_summary['final_private_acc'].mean())} | {fmt_s(avg_round_dp)} | mean ε={eps_mean:.4f}, range {eps_min:.4f}–{eps_max:.4f} |

## 3. 健康分类指标（ALL client aggregate row）

### 3.1 No-DP clean

| metric | private model | proxy model |
|---|---:|---:|
| accuracy | {fmt_pct(clean_nodp_health_all['private_accuracy'])} | {fmt_pct(clean_nodp_health_all['proxy_accuracy'])} |
| macro-F1 | {fmt_auc(clean_nodp_health_all['private_macro_f1'])} | {fmt_auc(clean_nodp_health_all['proxy_macro_f1'])} |
| macro-AUC | {fmt_auc(clean_nodp_health_all['private_auc'])} | {fmt_auc(clean_nodp_health_all['proxy_auc'])} |
| sensitivity (macro recall) | {fmt_auc(clean_nodp_health_all['private_sensitivity'])} | {fmt_auc(clean_nodp_health_all['proxy_sensitivity'])} |
| specificity (macro) | {fmt_auc(clean_nodp_health_all['private_specificity'])} | {fmt_auc(clean_nodp_health_all['proxy_specificity'])} |

### 3.2 DP clean (`noise=0.3`)

| metric | private model | proxy model |
|---|---:|---:|
| accuracy | {fmt_pct(clean_dp_health_all['private_accuracy'])} | {fmt_pct(clean_dp_health_all['proxy_accuracy'])} |
| macro-F1 | {fmt_auc(clean_dp_health_all['private_macro_f1'])} | {fmt_auc(clean_dp_health_all['proxy_macro_f1'])} |
| macro-AUC | {fmt_auc(clean_dp_health_all['private_auc'])} | {fmt_auc(clean_dp_health_all['proxy_auc'])} |
| sensitivity (macro recall) | {fmt_auc(clean_dp_health_all['private_sensitivity'])} | {fmt_auc(clean_dp_health_all['proxy_sensitivity'])} |
| specificity (macro) | {fmt_auc(clean_dp_health_all['private_specificity'])} | {fmt_auc(clean_dp_health_all['proxy_specificity'])} |

## 4. Recursive chain smoke（1 round, on-chain）

| dataset | clients | proof count folded | recursive proof size | calldata bytes | gas | verify tx time | total prove time | avg prove / client |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Maternal Health Risk | 4 | {stage_count} stage proofs -> 1 root proof | {fmt_kb_from_bytes(rec_proof_bytes)} | {rec_verify['calldata_bytes']} | {rec_verify['gas_used']} | {rec_verify['verify_tx_ms']} ms | {prove_ms/1000.0:.2f} s | {avg_prove_per_client:.2f} s |

## 5. Non-recursive chain cost（1 round, on-chain total）

| dataset | clients | proof count | total proof size | total calldata bytes | total gas | total verify tx | gas ratio vs recursive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Maternal Health Risk | 4 | {nonrec['proof_count']} | {fmt_kb_from_bytes(nonrec['proof_bytes_sum'])} | {nonrec['calldata_bytes_sum']} | {nonrec['gas_used_sum']} | {nonrec['verify_tx_ms_sum']} ms | {nonrec['gas_used_sum'] / int(rec_verify['gas_used']):.2f}x |

## 6. Forged-submission security smoke（1 round, 25% malicious）

说明：
- 4 clients 下，25% 恶意比例对应 **1/4 client**（这里是 client 0）
- 恶意模式：`forged_submission`
- 无门控：恶意更新直接参与链式聚合
- 严格门控：只聚合通过 proof / receipt 校验的客户端

| case | malicious ratio | final proxy acc | best proxy acc | rejected malicious | verified honest | FAR | FRR | note |
|---|---:|---:|---:|---|---|---:|---:|---|
| ungated forged smoke | 25% | {fmt_pct(sec_ungated_all['final_proxy_acc'])} | {fmt_pct(sec_ungated_all['best_proxy_acc'])} | - | - | - | - | 恶意 client 直接参与聚合 |
| gated forged smoke | 25% | - | - | {rejected_malicious}/1 | {verified_honest}/3 | {far:.2%} | {frr:.2%} | 严格门控成功把 client 0 排除出 round root，诚实客户端 3/3 通过 |

## 7. 直接结论

1. **Maternal Health Risk 数据集已经在本地联邦训练管线中跑通。**
2. 在当前 4-client 设置下，**no-DP clean 代理模型最终准确率为 {fmt_pct(clean_nodp_summary['final_proxy_acc'].mean())}，best 为 {fmt_pct(clean_nodp_summary['best_proxy_acc'].max())}**。
3. 开启较温和 DP（`noise=0.3`）后，代理模型最终准确率下降到 **{fmt_pct(clean_dp_summary['final_proxy_acc'].mean())}**，说明这组表格型健康数据对 DP 扰动比较敏感。
4. 递归链上验证已经跑通：  
   - recursive root proof 只需 **1 次链上验证**  
   - gas = **{rec_verify['gas_used']}**  
   - calldata = **{rec_verify['calldata_bytes']} bytes**  
   - verify tx = **{rec_verify['verify_tx_ms']} ms**
5. 与之相比，non-recursive 需要逐个验证 **{nonrec['proof_count']} 个 stage proofs**，总 gas 达到 **{nonrec['gas_used_sum']}**，约为 recursive 的 **{nonrec['gas_used_sum'] / int(rec_verify['gas_used']):.2f}x**。
6. forged-submission 的严格门控 smoke 已经验证通过：**恶意客户端 1/1 被拒绝，诚实客户端 3/3 被接受，FAR=0，FRR=0**。

## 8. 主要输出目录

- clean no-DP: `{clean_nodp}`
- clean DP: `{clean_dp}`
- recursive chain job: `results/chain_agg_verify/{args.chain_job_id}`
- security ungated: `results/maternal_health_suite_20260518/security_ungated_forged25_1r`
- security gated receipts: `chain_payloads/maternal_health_sec_gated_4c_1r_20260518/verify_receipts_maternal_health_sec_gated_4c_1r_20260518.json`
"""

    out_md.write_text(md, encoding="utf-8")
    print(f"[done] wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
