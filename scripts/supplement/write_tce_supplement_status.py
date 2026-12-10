#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    out = ROOT / "results" / "tce_supplement_status_20260526.md"
    text = """# IEEE TCE supplement status (2026-05-26)

## 1. Real-device / edge-device measurement status

### What is already available

- **Desktop CPU measured prover reference**: available in
  `results/device_profile_suite_20260525_202408/device_profile_summary.md`
  - delegated proof generation time: **21.97–23.04 s / client**
  - recursive verify tx latency: **20–25 ms**
  - recursive gas: **763,748–770,114**
- **Specific-device simulation**: available in
  `results/schemeb_device_health_summary_20260526.md`
  - Apple Watch Series 8 (45mm)
  - Galaxy Watch5 (44mm)
  - Pixel Watch 2
  - Pixel 7

### What is **not** yet available

- No attached Android device was detected locally.
- No Raspberry Pi / Jetson / edge gateway host was connected for direct profiling.
- Therefore, **true smartphone / edge measured energy** is **not available yet** in this repository state.

### Correct claim wording

Use:

- **host-side measured prover cost**
- **specific-device simulated wearable/mobile energy**

Do **not** use:

- “measured on Pixel 7 / Apple Watch / Galaxy Watch”  
- “measured on Raspberry Pi / Jetson”

---

## 2. Replay attack supplement

### Old smoke-test limitation

The previous 1-round replay smoke-test was not a valid replay evaluation, because:

- at **round 0**, `replay_attack` has **no previous-round update to replay**
- therefore the attack path was skipped

### New strict replay result

New run:

- directory: `results/replay_attack_strict_2r_20260526_141207/`
- dataset: `fed_maternal_health_4c`
- mode: **strict gated chain verification**
- rounds: **2**
- malicious client: **client 0**

Observed behavior:

- round 0:
  - `replay_attack: round=0 has no previous update; skip`
- round 1:
  - `replay_attack active: replaced current submission with previous-round payload(client=0, round=1)`
  - ProxyZK immediately failed for malicious client 0:
    - `Error: 梯度文件与权重差不一致 ... 严格模式拒绝证明`
  - result:
    - malicious proof generation failed
    - only **3/4** proofs were produced for round 1
    - chain runner rejected the round because required proofs were insufficient

### Replay-attack conclusion

For **replay old update** under the current strict proof-gated path:

- **tampered object**: uploaded gradient/update payload
- **detection condition**: gradient file no longer matches current round weight delta
- **observed outcome**: malicious client proof fails before aggregation
- **observed rejection**: **1/1 malicious client rejected in the 2-round strict smoke**

### Important scope note

This validated only:

- **replay old update**

It did **not** yet separately benchmark:

- replay old proof metadata
- replay old update but freshly rewritten metadata

Those two can be added later with dedicated attack harnesses.

---

## 3. Proof-valid poisoning boundary

Current evidence from:

- `results/security_five_attacks_ctu_smoke1r_20260525_214607/security_smoke_table.md`

shows:

- `label_flip`: **not rejected**
- `backdoor`: **not rejected**
- `model_poisoning` (`gaussian_update` in the old implementation): **not rejected**
- `free_rider`: **not rejected**

Interpretation:

- the current proof-gated path is strong against **inconsistency / replay / forged-upload style** attacks
- but it does **not** automatically defend **proof-valid malicious training**
  - label flipping
  - semantic model poisoning
  - backdoor training

### Robust aggregation status

At the moment, this codebase does **not** contain a completed benchmarked implementation of:

- Median
- Trimmed Mean
- Krum

Therefore, the paper should **not yet claim**:

- “ZKHFL + robust aggregation” quantitative results

unless those baselines are newly implemented and rerun.

---

## 4. Multi-seed statistics status

The new health-metric summary:

- `results/schemeb_device_health_summary_20260526.md`

already gives:

- accuracy
- macro-F1
- AUC
- sensitivity
- specificity
- CTU `low_pH recall`
- Maternal `high_risk recall`

However, the current strict-compare numbers are still effectively:

- **seed = 0**

Therefore:

- **mean ± std has not been established yet**
- a proper TCE-ready statistical table still needs multi-seed reruns

Recommended target:

- seeds: **0 / 1 / 2** at minimum
- report: **mean ± std**

---

## 5. Proof size vs calldata wording (must keep consistent)

Latest measured recursive root proof artifacts are approximately:

- **NInFEA**: 97.03 KB
- **CTU-UHB**: 96.93 KB
- **PPG-DaLiA**: 96.93 KB
- **Maternal Health**: 52.12 KB

while on-chain verifier inputs remain compact:

- calldata: **4512–4768 bytes**
- verify tx latency: **20–25 ms**
- gas: **763,748–770,114**

Recommended wording:

> The off-chain recursive proof artifact is 52.12–97.03 KB, whereas the on-chain verifier consumes only compact public inputs and proof-bound digests. Therefore, proof artifact size, calldata size, and public-input digest size are reported separately.

This avoids the apparent contradiction between:

- “proof file size ≈ 97 KB”
- “on-chain calldata ≈ 4–5 KB”

---

## 6. What is ready vs what still requires new experiments

### Ready now

- specific-device simulated energy table
- host-side measured prover table
- CTU low-pH recall
- Maternal high-risk recall
- strict replay old-update rejection evidence
- proof-size vs calldata wording fix

### Still requires new experiments / hardware

- true smartphone measurement (Pixel / Android)
- true edge gateway measurement (Raspberry Pi / Jetson / mini PC)
- multi-seed mean ± std tables
- robust aggregation baseline under proof-valid poisoning
"""
    out.write_text(text, encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
