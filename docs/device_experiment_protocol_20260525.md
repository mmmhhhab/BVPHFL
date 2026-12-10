# Device-side profiling protocol (local / mobile / edge) — 2026-05-25

## 1. What can be reported now on this workstation

Without a real phone / Jetson / Raspberry Pi, the following metrics can be measured rigorously on the current host:

- local training wall-clock time
- proof generation wall-clock time
- recursive folding / root-proof wall-clock time
- peak RSS memory
- average RSS memory
- CPU utilization
- proof size / calldata bytes / gas / on-chain verify latency
- optional CPU package energy if Intel RAPL is available

These numbers should be described as:

> workstation / CPU-only host measurements

not as mobile-phone measurements.

---

## 2. What requires real mobile / edge hardware

The following should only be claimed after running on the target device:

- phone runtime
- phone peak memory
- phone power / battery drain / energy
- Jetson / Raspberry Pi power draw

---

## 3. Recommended reporting language for the paper

Safe wording:

- “On a CPU-only host, per-client proof generation takes about tens of seconds, which is suitable for periodic FL rounds rather than high-frequency per-step synchronization.”
- “On-chain verification cost is dominated by proof verification gas, while the main latency bottleneck remains off-chain proof generation.”

Avoid unless you have real device runs:

- “This proof takes 42 s on a mobile phone.”
- “Battery overhead on Android is X%.”

---

## 4. Mobile / edge data collection conditions

### 4.1 Android phone
Record at least:

- device model / SoC / RAM / Android version
- battery level before each run
- plugged / unplugged state
- performance mode / thermal mode
- airplane mode or network state
- repeat count (recommend >=3)
- cold run or warm run

Recommended metrics:

- training time: app log timestamps or adb logcat timestamps
- proof time: app log timestamps
- memory: `adb shell dumpsys meminfo <package>` or Android Studio profiler
- battery/energy: Battery Historian / Batterystats / vendor profiler / Trepn (if available)

Suggested controls:

- keep battery > 70%
- keep ambient temperature stable
- close background apps
- disable automatic updates / sync
- run one warm-up before 3 measured runs

### 4.2 Jetson / Raspberry Pi / edge board
Record at least:

- board model
- CPU/GPU mode
- RAM size
- power mode / clocks mode
- cooling condition

Recommended metrics:

- wall time: script log timestamps
- memory: `/usr/bin/time -v` or psutil sampling
- power:
  - Jetson: `tegrastats`
  - Raspberry Pi: external USB power meter preferred
  - x86 edge: Intel RAPL if available

---

## 5. Current script usage

Local profiling wrapper:

```bash
python ${REPO_ROOT}/scripts/device_profile.py \
  --name ctu_chain_proof_1r \
  --out-dir ${REPO_ROOT}/results/device_profile/ctu_chain_proof_1r \
  --sample-interval 0.5 \
  -- bash ${REPO_ROOT}/run_chain_agg_verify.sh
```

Outputs:

- `summary.json`: headline metrics
- `samples.csv`: time series of RSS / CPU / process count
- `stdout.log`
- `stderr.log`

---

## 6. Minimal table columns recommended for the paper

### Table: device-side overhead

- device
- dataset / task
- local train time per round (s)
- proof generation time per client (s)
- recursive root proof time (s)
- peak memory (MB)
- proof size (KB)
- on-chain verify latency (ms)
- gas
- energy (J) [only if truly measured]

---

## 7. Suggested comparison statement

If only workstation data is available now, write:

> We report host-side runtime and memory overhead on a CPU-only workstation, and reserve mobile battery measurements for future deployment tests.

This is much safer than over-claiming phone-side efficiency.
