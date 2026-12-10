#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional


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


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def read_manifest_rows(path: Path, fields: List[str]) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        has_header = bool(sample.splitlines() and sample.splitlines()[0].split(",")[:len(fields)] == fields)
        if has_header:
            return list(csv.DictReader(f))
        rd = csv.reader(f)
        for raw in rd:
            if not raw:
                continue
            row = {fields[i]: (raw[i] if i < len(raw) else "") for i in range(len(fields))}
            rows.append(row)
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return str(v)
    return f"{float(v):.{digits}f}"


def parse_file_case_metrics(result_dir: Path) -> Dict[str, Optional[float]]:
    logs = sorted(result_dir.glob("**/seed_0/client_0.log"))
    if not logs:
        return {}
    txt = logs[0].read_text(encoding="utf-8", errors="ignore")

    def last_float(pattern: str) -> Optional[float]:
        ms = re.findall(pattern, txt)
        return float(ms[-1]) if ms else None

    out = {
        "final_private_acc_pct": last_float(r"最终私有模型平均准确率: [0-9.]+ \(([0-9.]+)%\)"),
        "final_proxy_acc_pct": last_float(r"最终代理模型平均准确率: [0-9.]+ \(([0-9.]+)%\)"),
        "best_private_acc_pct": last_float(r"全局最佳私有模型准确率: [0-9.]+ \(([0-9.]+)%\)"),
        "best_proxy_acc_pct": last_float(r"全局最佳代理模型准确率: [0-9.]+ \(([0-9.]+)%\)"),
        "total_time_s": last_float(r"总耗时: ([0-9.]+)s"),
        "avg_round_s": last_float(r"平均每轮: ([0-9.]+)s"),
        "epsilon_final": last_float(r"总隐私预算: ε=([0-9.]+)"),
    }
    return out


def parse_verify_json(path: Path) -> Dict[str, Optional[float]]:
    if not path.exists():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    return {
        "gas_used": to_float(obj.get("gas_used")),
        "calldata_bytes": to_float(obj.get("calldata_bytes")),
        "verify_tx_ms": to_float(obj.get("verify_tx_ms")),
        "static_call_ms": to_float(obj.get("static_call_ms")),
        "deploy_gas_used": to_float(obj.get("deploy_gas_used")),
        "fee_wei": to_float(obj.get("fee_wei")),
        "ok": 1.0 if obj.get("ok") else 0.0,
    }


def parse_chain_case_metrics(job_id: str) -> Dict[str, Any]:
    root = Path("results/chain_agg_verify") / job_id
    rust_dir = root / "rust_proofs"
    out: Dict[str, Any] = {"job_id": job_id, "chain_result_dir": str(root)}
    if not root.exists():
        out["exists"] = 0
        return out
    out["exists"] = 1

    manifests = sorted((rust_dir / "stage_hash_records").glob("training_client*_round0/manifest.json"))
    stage_counts: List[int] = []
    prove_ms_per_client: List[float] = []
    raw_proof_bytes_per_client: List[int] = []
    artifact_bytes_per_client: List[int] = []
    for mf in manifests:
        obj = json.loads(mf.read_text(encoding="utf-8"))
        stages = obj.get("stages", []) or []
        stage_counts.append(to_int(obj.get("stage_count"), 0) or 0)
        prove_ms_per_client.append(sum(to_float(s.get("elapsed_ms"), 0.0) or 0.0 for s in stages))
        raw_proof_bytes_per_client.append(sum(to_int(s.get("proof_size_bytes"), 0) or 0 for s in stages))
        artifact_bytes_per_client.append(sum((Path(s.get("proof_path")).stat().st_size if s.get("proof_path") and Path(s.get("proof_path")).exists() else 0) for s in stages))

    out.update({
        "client_manifest_count": len(manifests),
        "avg_stage_count_per_client": mean(stage_counts) if stage_counts else None,
        "total_nonrec_proof_count_round": sum(stage_counts) if stage_counts else None,
        "avg_prove_time_client_ms": mean(prove_ms_per_client) if prove_ms_per_client else None,
        "avg_prove_time_client_s": (mean(prove_ms_per_client) / 1000.0) if prove_ms_per_client else None,
        "avg_nonrec_raw_proof_bytes_client": mean(raw_proof_bytes_per_client) if raw_proof_bytes_per_client else None,
        "avg_nonrec_artifact_bytes_client": mean(artifact_bytes_per_client) if artifact_bytes_per_client else None,
    })

    root_json = rust_dir / "round_0000_recursive_root.aggregate.json.root.proof.json"
    if root_json.exists():
        obj = json.loads(root_json.read_text(encoding="utf-8"))
        out["recursive_raw_proof_bytes"] = len(obj.get("proof_hex", "")) // 2
        out["recursive_artifact_bytes"] = root_json.stat().st_size
        out["recursive_public_inputs_bytes"] = len(obj.get("public_inputs_hex", "")) // 2
        out["recursive_leaf_count"] = to_int(obj.get("leaves"))
        out["recursive_params_k"] = to_int(obj.get("params_k"))

    agg_json = rust_dir / "round_0000_recursive_root.aggregate.json"
    if agg_json.exists():
        out["recursive_aggregate_artifact_bytes"] = agg_json.stat().st_size

    rec_verify = parse_verify_json(root / "onchain_verify" / "round_0000" / "verify_result.json")
    out.update({f"recursive_{k}": v for k, v in rec_verify.items()})

    nonrec_verify_files = sorted((root / "onchain_verify_nonrec").glob("round_0_client_0_training_witness_stage*/verify_result.json"))
    if not nonrec_verify_files:
        nonrec_verify_files = sorted((root / "onchain_verify_nonrec").glob("client0_stage*/verify_result.json"))
    nr = [parse_verify_json(p) for p in nonrec_verify_files]
    if nr:
        gas_vals = [x["gas_used"] for x in nr if x.get("gas_used") is not None]
        calldata_vals = [x["calldata_bytes"] for x in nr if x.get("calldata_bytes") is not None]
        verify_ms_vals = [x["verify_tx_ms"] for x in nr if x.get("verify_tx_ms") is not None]
        out["nonrec_stage_verify_count_client0"] = len(nr)
        out["nonrec_gas_client0_sum"] = sum(gas_vals) if gas_vals else None
        out["nonrec_calldata_client0_sum_bytes"] = sum(calldata_vals) if calldata_vals else None
        out["nonrec_verify_tx_client0_sum_ms"] = sum(verify_ms_vals) if verify_ms_vals else None
        n_clients = len(manifests) if manifests else None
        if n_clients:
            out["nonrec_gas_round_sum"] = (out["nonrec_gas_client0_sum"] * n_clients) if out.get("nonrec_gas_client0_sum") is not None else None
            out["nonrec_calldata_round_sum_bytes"] = (out["nonrec_calldata_client0_sum_bytes"] * n_clients) if out.get("nonrec_calldata_client0_sum_bytes") is not None else None
            out["nonrec_verify_tx_round_sum_ms"] = (out["nonrec_verify_tx_client0_sum_ms"] * n_clients) if out.get("nonrec_verify_tx_client0_sum_ms") is not None else None

    train_log = root / "train_stderr.log"
    if train_log.exists():
        txt = train_log.read_text(encoding="utf-8", errors="ignore")
        r = re.findall(r"最终代理模型平均准确率: [0-9.]+ \(([0-9.]+)%\)", txt)
        if r:
            out["chain_final_proxy_acc_pct"] = float(r[-1])
        r = re.findall(r"最终私有模型平均准确率: [0-9.]+ \(([0-9.]+)%\)", txt)
        if r:
            out["chain_final_private_acc_pct"] = float(r[-1])
    return out


def parse_attack_metrics(job_id: str, malicious_clients_text: str) -> Dict[str, Any]:
    chain_root = Path("results/chain_agg_verify") / job_id
    payload_root = Path("chain_payloads") / job_id
    out: Dict[str, Any] = {}
    mal = json.loads(malicious_clients_text)
    mal_set = {int(x) for x in mal}

    receipts = payload_root / f"verify_receipts_{job_id}.json"
    total_updates = total_mal = total_benign = rej_mal = acc_mal = rej_benign = 0
    if receipts.exists():
        obj = json.loads(receipts.read_text(encoding="utf-8"))
        rounds = obj.get("rounds", {})
        if isinstance(rounds, dict):
            for _, row in rounds.items():
                if not isinstance(row, dict):
                    continue
                for cid_raw, info in row.items():
                    cid = to_int(cid_raw)
                    if cid is None:
                        continue
                    verified = bool(info.get("verified", False)) if isinstance(info, dict) else bool(info)
                    total_updates += 1
                    if cid in mal_set:
                        total_mal += 1
                        if verified:
                            acc_mal += 1
                        else:
                            rej_mal += 1
                    else:
                        total_benign += 1
                        if not verified:
                            rej_benign += 1
    out.update({
        "total_updates": total_updates,
        "total_malicious_updates": total_mal,
        "rejected_malicious_updates": rej_mal,
        "accepted_malicious_updates": acc_mal,
        "rejected_benign_updates": rej_benign,
        "malicious_reject_rate": (rej_mal / total_mal) if total_mal else None,
        "false_accept_rate": (acc_mal / total_mal) if total_mal else None,
        "false_reject_rate": (rej_benign / total_benign) if total_benign else None,
    })

    train_stderr = chain_root / "train_stderr.log"
    if train_stderr.exists():
        txt = train_stderr.read_text(encoding="utf-8", errors="ignore")
        r = re.findall(r"最终代理模型平均准确率: [0-9.]+ \(([0-9.]+)%\)", txt)
        if r:
            out["final_proxy_acc_pct"] = float(r[-1])
        round_times = [float(x) for x in re.findall(r"\[Round \d+\] 完成，耗时: ([0-9.]+)s", txt)]
        if round_times:
            out["avg_round_latency_s"] = sum(round_times) / len(round_times)

    comm_csvs = sorted(chain_root.glob("**/metrics/comm_metrics_seed_0_client_0.csv"))
    if comm_csvs:
        vals = []
        with comm_csvs[0].open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                v = to_float(row.get("comm_time_sec"))
                if v is not None:
                    vals.append(v)
        if vals:
            out["avg_aggregation_latency_s"] = sum(vals) / len(vals)
    return out


def render_markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    if not rows:
        return ""
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join(["---"] * len(columns)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def summarize_suite(suite_dir: Path) -> Dict[str, Any]:
    manifests_dir = suite_dir / "manifests"
    file_cases = read_manifest_rows(manifests_dir / "file_cases.csv", ["name","mode","dataset","n_clients","private_model","proxy_model","rc","result_dir","log_file"])
    chain_cases = read_manifest_rows(manifests_dir / "chain_cases.csv", ["name","mode","dataset","n_clients","private_model","proxy_model","rust_k","root_k","malicious_clients","malicious_mode","malicious_strength","rc","job_id","log_file"])
    attack_file_cases = read_manifest_rows(manifests_dir / "attack_file_cases.csv", ["name","mode","malicious_clients","malicious_mode","malicious_strength","rc","result_dir","log_file"])
    attack_chain_cases = read_manifest_rows(manifests_dir / "attack_chain_cases.csv", ["name","mode","malicious_clients","malicious_mode","malicious_strength","rc","job_id","log_file"])

    file_rows: List[Dict[str, Any]] = []
    for row in file_cases:
        rc = to_int(row.get("rc"))
        result_dir = Path(row.get("result_dir", ""))
        metrics = parse_file_case_metrics(result_dir) if rc == 0 else {}
        file_rows.append({**row, **metrics})

    chain_rows: List[Dict[str, Any]] = []
    for row in chain_cases:
        rc = to_int(row.get("rc"))
        metrics = parse_chain_case_metrics(row.get("job_id", "")) if rc == 0 else {}
        chain_rows.append({**row, **metrics})

    attack_file_rows: List[Dict[str, Any]] = []
    for row in attack_file_cases:
        rc = to_int(row.get("rc"))
        metrics = parse_file_case_metrics(Path(row.get("result_dir", ""))) if rc == 0 else {}
        attack_file_rows.append({**row, **metrics})

    attack_chain_rows: List[Dict[str, Any]] = []
    for row in attack_chain_cases:
        rc = to_int(row.get("rc"))
        metrics = parse_attack_metrics(row.get("job_id", ""), row.get("malicious_clients", "[]")) if rc == 0 else {}
        chain_metrics = parse_chain_case_metrics(row.get("job_id", "")) if rc == 0 else {}
        attack_chain_rows.append({**row, **metrics, **{f"chain_{k}": v for k, v in chain_metrics.items()}})

    # Heterogeneity table
    scenario_map = {
        "hetero_s1": ("S1", "cnn1", "cnn1"),
        "hetero_s2": ("S2", "mlp", "cnn1"),
        "hetero_s3": ("S3", "mlp", "ImprovedTinyResNet"),
    }
    hetero_rows: List[Dict[str, Any]] = []
    file_idx = {r["name"]: r for r in file_rows}
    chain_idx = {r["name"]: r for r in chain_rows}
    for prefix, (scenario, priv, proxy) in scenario_map.items():
        fr = file_idx.get(f"{prefix}_file_dp_8c30r", {})
        cr = chain_idx.get(f"{prefix}_chain_dp_8c1r", {})
        hetero_rows.append({
            "scenario": scenario,
            "private_model": priv,
            "proxy_model": proxy,
            "final_proxy_acc_pct": fmt(fr.get("final_proxy_acc_pct")),
            "best_proxy_acc_pct": fmt(fr.get("best_proxy_acc_pct")),
            "avg_round_s": fmt(fr.get("avg_round_s")),
            "epsilon_final": fmt(fr.get("epsilon_final"), 4),
            "prove_time_client_s": fmt(cr.get("avg_prove_time_client_s")),
            "stage_count_client": fmt(cr.get("avg_stage_count_per_client"), 0),
            "nonrec_verify_count_round": fmt(cr.get("total_nonrec_proof_count_round"), 0),
            "recursive_proof_kb": fmt((cr.get("recursive_raw_proof_bytes") or 0) / 1024 if cr.get("recursive_raw_proof_bytes") is not None else None),
            "nonrec_proof_kb_client": fmt((cr.get("avg_nonrec_raw_proof_bytes_client") or 0) / 1024 if cr.get("avg_nonrec_raw_proof_bytes_client") is not None else None),
            "recursive_gas": fmt(cr.get("recursive_gas_used"), 0),
            "recursive_verify_ms": fmt(cr.get("recursive_verify_tx_ms"), 0),
            "nonrec_gas_client": fmt(cr.get("nonrec_gas_client0_sum"), 0),
            "nonrec_gas_round": fmt(cr.get("nonrec_gas_round_sum"), 0),
        })

    # Scalability table
    scale_rows: List[Dict[str, Any]] = []
    fr4 = file_idx.get("scale_4c_file_dp_30r", {})
    fr8 = file_idx.get("scale_8c_file_dp_30r", {})
    cr4 = chain_idx.get("scale_4c_chain_dp_1r", {})
    cr8 = chain_idx.get("scale_8c_chain_dp_1r", {})
    base_round = fr4.get("avg_round_s") if fr4 else None
    for n, fr, cr in [(4, fr4, cr4), (8, fr8, cr8)]:
        avg_round = fr.get("avg_round_s")
        scale_rows.append({
            "clients": n,
            "final_proxy_acc_pct": fmt(fr.get("final_proxy_acc_pct")),
            "best_proxy_acc_pct": fmt(fr.get("best_proxy_acc_pct")),
            "avg_round_s": fmt(avg_round),
            "round_ratio_vs_4c": fmt((avg_round / base_round) if (avg_round is not None and base_round) else None),
            "prove_time_client_s": fmt(cr.get("avg_prove_time_client_s")),
            "recursive_proof_kb": fmt((cr.get("recursive_raw_proof_bytes") or 0) / 1024 if cr.get("recursive_raw_proof_bytes") is not None else None),
            "recursive_gas": fmt(cr.get("recursive_gas_used"), 0),
            "nonrec_gas_round": fmt(cr.get("nonrec_gas_round_sum"), 0),
            "epsilon_final": fmt(fr.get("epsilon_final"), 4),
        })

    # Attack table
    clean_file = next((r for r in attack_file_rows if r.get("name") == "attack_clean_file_dp_4c30r"), {})
    clean_acc = clean_file.get("final_proxy_acc_pct")
    attack_rows: List[Dict[str, Any]] = []
    nogate_by_name = {r.get("name"): r for r in attack_file_rows}
    gate_by_name = {r.get("name"): r for r in attack_chain_rows}
    for ratio, nogate_name, gate_name in [
        ("25%", "attack_forged_nogate_r25_file_dp_4c30r", "attack_forged_gate_r25_chain_dp_4c30r"),
        ("50%", "attack_forged_nogate_r50_file_dp_4c30r", "attack_forged_gate_r50_chain_dp_4c30r"),
        ("75%", "attack_forged_nogate_r75_file_dp_4c30r", "attack_forged_gate_r75_chain_dp_4c30r"),
    ]:
        nr = nogate_by_name.get(nogate_name, {})
        gr = gate_by_name.get(gate_name, {})
        attack_rows.append({
            "malicious_ratio": ratio,
            "clean_final_proxy_acc_pct": fmt(clean_acc),
            "nogate_final_proxy_acc_pct": fmt(nr.get("final_proxy_acc_pct")),
            "nogate_acc_drop_pp": fmt((clean_acc - nr.get("final_proxy_acc_pct")) if (clean_acc is not None and nr.get("final_proxy_acc_pct") is not None) else None),
            "gate_final_proxy_acc_pct": fmt(gr.get("final_proxy_acc_pct")),
            "gate_acc_drop_pp": fmt((clean_acc - gr.get("final_proxy_acc_pct")) if (clean_acc is not None and gr.get("final_proxy_acc_pct") is not None) else None),
            "rejected_malicious": f"{to_int(gr.get('rejected_malicious_updates'), 0)}/{to_int(gr.get('total_malicious_updates'), 0)}" if gr else "",
            "false_accept_rate_pct": fmt((gr.get("false_accept_rate") or 0) * 100 if gr.get("false_accept_rate") is not None else None),
            "false_reject_rate_pct": fmt((gr.get("false_reject_rate") or 0) * 100 if gr.get("false_reject_rate") is not None else None),
            "avg_round_latency_s": fmt(gr.get("avg_round_latency_s")),
            "avg_agg_latency_s": fmt(gr.get("avg_aggregation_latency_s")),
        })

    # Recursive vs non-recursive comparison per hetero scenario
    rec_rows: List[Dict[str, Any]] = []
    for prefix, (scenario, _, _) in scenario_map.items():
        cr = chain_idx.get(f"{prefix}_chain_dp_8c1r", {})
        rec_rows.append({
            "scenario": scenario,
            "recursive_verify_count_round": 1 if cr else "",
            "nonrec_verify_count_round": fmt(cr.get("total_nonrec_proof_count_round"), 0),
            "recursive_proof_kb": fmt((cr.get("recursive_raw_proof_bytes") or 0) / 1024 if cr.get("recursive_raw_proof_bytes") is not None else None),
            "nonrec_proof_kb_client": fmt((cr.get("avg_nonrec_raw_proof_bytes_client") or 0) / 1024 if cr.get("avg_nonrec_raw_proof_bytes_client") is not None else None),
            "recursive_calldata_bytes": fmt(cr.get("recursive_calldata_bytes"), 0),
            "nonrec_calldata_round_bytes": fmt(cr.get("nonrec_calldata_round_sum_bytes"), 0),
            "recursive_gas": fmt(cr.get("recursive_gas_used"), 0),
            "nonrec_gas_round": fmt(cr.get("nonrec_gas_round_sum"), 0),
            "recursive_verify_ms": fmt(cr.get("recursive_verify_tx_ms"), 0),
            "nonrec_verify_ms_round": fmt(cr.get("nonrec_verify_tx_round_sum_ms"), 0),
        })

    return {
        "file_rows": file_rows,
        "chain_rows": chain_rows,
        "attack_file_rows": attack_file_rows,
        "attack_chain_rows": attack_chain_rows,
        "heterogeneity": hetero_rows,
        "scalability": scale_rows,
        "attack": attack_rows,
        "recursive_vs_nonrecursive": rec_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True)
    args = ap.parse_args()
    suite_dir = Path(args.suite_dir)
    out = summarize_suite(suite_dir)

    summary_dir = suite_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_dir / "file_cases_summary.csv", out["file_rows"])
    write_csv(summary_dir / "chain_cases_summary.csv", out["chain_rows"])
    write_csv(summary_dir / "attack_file_cases_summary.csv", out["attack_file_rows"])
    write_csv(summary_dir / "attack_chain_cases_summary.csv", out["attack_chain_rows"])
    write_csv(summary_dir / "table_pamap2_heterogeneity.csv", out["heterogeneity"])
    write_csv(summary_dir / "table_pamap2_scalability.csv", out["scalability"])
    write_csv(summary_dir / "table_pamap2_forged_attack.csv", out["attack"])
    write_csv(summary_dir / "table_pamap2_recursive_vs_nonrecursive.csv", out["recursive_vs_nonrecursive"])
    (summary_dir / "suite_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md_parts = []
    for title, key in [
        ("PAMAP2 Heterogeneity", "heterogeneity"),
        ("PAMAP2 Scalability", "scalability"),
        ("PAMAP2 Forged Attack", "attack"),
        ("PAMAP2 Recursive vs Non-recursive", "recursive_vs_nonrecursive"),
    ]:
        rows = out[key]
        if not rows:
            continue
        md_parts.append(f"## {title}\n")
        md_parts.append(render_markdown_table(rows, list(rows[0].keys())))
        md_parts.append("")
    (summary_dir / "tables.md").write_text("\n".join(md_parts), encoding="utf-8")
    print(summary_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
