# Real Edge Device Measurement Guide

## 目标
补一组 **真实边缘设备** 数据，而不是纯主机模拟：
- local update generation time
- witness construction time
- commitment/hash time
- memory usage
- communication payload size
- optional measured power / energy

## 最推荐设备
### 1. Jetson Orin Nano / Jetson Nano（最推荐）
原因：
- ARM 边缘设备，论文说服力强；
- `tegrastats` 可直接导出板载功耗日志；
- 最容易拿到 **真实 power / energy**。

### 2. Raspberry Pi 5
原因：
- 真实低功耗 ARM 边缘设备；
- 时间 / 内存 / 通信负载很好测；
- 但 **真实功耗** 通常需要 USB 功率计或外部电源表。

### 3. Android smartphone
原因：
- 消费电子属性最强；
- 但 Python + PyTorch + MPI 环境搭建最麻烦；
- 建议只做 lightweight consumer-side update/witness，不做完整证明。

## 现成脚本
### 本机/设备本地跑
```bash
bash scripts/supplement/run_real_edge_profile.sh
```

### 通过 SSH 在真实边缘设备上跑并自动回传
```bash
REMOTE_HOST=jetson.local \
REMOTE_USER=nvidia \
REMOTE_PROJECT_DIR=~/proxyzk_work/代码 \
REMOTE_LABEL=jetson_orin_nano \
REMOTE_DEVICE_KIND=jetson_orin_nano \
PROFILE_SCOPE=quick2 \
bash scripts/supplement/run_real_edge_remote_profile.sh
```

如果远端还没有同步代码：
```bash
REMOTE_HOST=jetson.local \
REMOTE_USER=nvidia \
REMOTE_PROJECT_DIR=~/proxyzk_work/代码 \
REMOTE_LABEL=jetson_orin_nano \
REMOTE_DEVICE_KIND=jetson_orin_nano \
PROFILE_SCOPE=quick2 \
ENABLE_SYNC=1 \
bash scripts/supplement/run_real_edge_remote_profile.sh
```

## 输出文件
远端实验目录内：
- `real_edge_profile_summary.md`
- `real_edge_profile_summary.csv`
- `tegrastats.log`（Jetson）
- `real_edge_profile_summary_measured_power.md`（若成功解析功耗）

本地回传目录：
- `results/remote_edge_collect_*/...`

## 论文建议口径
### 如果是 Jetson
可以写：
- real ARM edge device measurement
- measured board power from tegrastats
- energy estimated as average board power × runtime

### 如果是 Raspberry Pi
建议写：
- real ARM edge device runtime / memory / communication measurement
- power/energy not available from onboard telemetry; reported separately only when an external power meter is used

### 如果是 Android
建议写：
- real smartphone consumer-side update and witness generation measurement
- proving is delegated and therefore excluded from on-device timing/energy claims

## 推荐最小正式补充实验
建议至少补 1 台真实设备，优先：
1. **Jetson Orin Nano** 或 **Raspberry Pi 5**
2. 跑 `PROFILE_SCOPE=quick2`：
   - PPG-DaLiA-F
   - Maternal Health Risk
3. 表格列：
   - runtime
   - peak memory
   - witness size
   - update bundle size
   - communication payload
   - measured power / energy（Jetson）
