#!/usr/bin/env python3
"""Profile wall time / CPU / memory / optional RAPL energy for a command.

Example:
  python scripts/device_profile.py \
    --name pamap2_chain_proof_client0 \
    --out-dir results/device_profile/pamap2_client0 \
    --sample-interval 0.5 \
    -- python run_exp.py --dataset ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import psutil


@dataclass
class Sample:
    ts_s: float
    rss_bytes: int
    vms_bytes: int
    cpu_percent: float
    proc_count: int
    system_mem_used_bytes: int
    system_mem_avail_bytes: int


@dataclass
class Summary:
    name: str
    command: List[str]
    returncode: int
    wall_time_s: float
    peak_rss_mb: float
    avg_rss_mb: float
    peak_vms_mb: float
    avg_cpu_percent: float
    peak_cpu_percent: float
    avg_proc_count: float
    peak_proc_count: int
    energy_j: Optional[float]
    energy_source: Optional[str]
    sample_interval_s: float
    started_at_epoch_s: float
    finished_at_epoch_s: float
    hostname: str
    platform: str
    python: str
    cpu_count_logical: int
    cpu_count_physical: Optional[int]
    total_memory_gb: float
    stdout_file: str
    stderr_file: str
    samples_csv: str


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--sample-interval', type=float, default=0.5)
    ap.add_argument('--grace-kill-s', type=float, default=5.0)
    ap.add_argument('--shell', action='store_true', help='run command through shell')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    ns = ap.parse_args()
    if ns.cmd and ns.cmd[0] == '--':
        ns.cmd = ns.cmd[1:]
    if not ns.cmd:
        ap.error('missing command after --')
    return ns


def iter_rapl_energy_files() -> Iterable[Path]:
    base = Path('/sys/class/powercap')
    if not base.exists():
        return []
    hits = []
    for p in base.glob('intel-rapl*/energy_uj'):
        hits.append(p)
    for p in base.glob('intel-rapl:*/*/energy_uj'):
        hits.append(p)
    return sorted(set(hits))


def read_energy_uj() -> tuple[Optional[int], Optional[str]]:
    files = list(iter_rapl_energy_files())
    if not files:
        return None, None
    total = 0
    used = []
    for f in files:
        try:
            total += int(f.read_text().strip())
            used.append(str(f))
        except Exception:
            continue
    if not used:
        return None, None
    return total, ';'.join(used)


def descendants_including(proc: psutil.Process) -> List[psutil.Process]:
    try:
        return [proc] + proc.children(recursive=True)
    except Exception:
        return [proc]


def aggregate_sample(root: psutil.Process, now0: float) -> Sample:
    procs = descendants_including(root)
    rss = 0
    vms = 0
    cpu = 0.0
    alive = 0
    for p in procs:
        try:
            mi = p.memory_info()
            rss += mi.rss
            vms += mi.vms
            cpu += p.cpu_percent(interval=None)
            alive += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            continue
    vm = psutil.virtual_memory()
    return Sample(
        ts_s=time.time() - now0,
        rss_bytes=rss,
        vms_bytes=vms,
        cpu_percent=cpu,
        proc_count=alive,
        system_mem_used_bytes=int(vm.used),
        system_mem_avail_bytes=int(vm.available),
    )


def terminate_tree(proc: psutil.Process, grace_s: float) -> None:
    try:
        kids = proc.children(recursive=True)
    except Exception:
        kids = []
    for p in kids[::-1]:
        try:
            p.terminate()
        except Exception:
            pass
    try:
        proc.terminate()
    except Exception:
        pass
    gone, alive = psutil.wait_procs([proc] + kids, timeout=grace_s)
    for p in alive:
        try:
            p.kill()
        except Exception:
            pass


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout_file = out_dir / 'stdout.log'
    stderr_file = out_dir / 'stderr.log'
    samples_csv = out_dir / 'samples.csv'
    summary_json = out_dir / 'summary.json'

    cmd = args.cmd if not args.shell else ' '.join(shlex.quote(x) for x in args.cmd)

    with stdout_file.open('w') as so, stderr_file.open('w') as se:
        start_energy, energy_source = read_energy_uj()
        t0 = time.time()
        proc = subprocess.Popen(
            cmd,
            stdout=so,
            stderr=se,
            shell=args.shell,
            start_new_session=True,
            text=False,
        )
        root = psutil.Process(proc.pid)

        # warm up cpu_percent baselines
        for p in descendants_including(root):
            try:
                p.cpu_percent(interval=None)
            except Exception:
                pass

        samples: List[Sample] = []
        try:
            while True:
                rc = proc.poll()
                samples.append(aggregate_sample(root, t0))
                if rc is not None:
                    break
                time.sleep(args.sample_interval)
        except KeyboardInterrupt:
            terminate_tree(root, args.grace_kill_s)
            raise

    end_energy, _ = read_energy_uj()
    t1 = time.time()
    returncode = proc.returncode if proc.returncode is not None else -999

    # final sample after output streams closed
    if not samples:
        vm = psutil.virtual_memory()
        samples = [Sample(0.0, 0, 0, 0.0, 0, int(vm.used), int(vm.available))]

    energy_j = None
    if start_energy is not None and end_energy is not None:
        # handle simple wraparound conservatively: if negative, skip
        diff = end_energy - start_energy
        if diff >= 0:
            energy_j = diff / 1_000_000.0

    peak_rss = max(s.rss_bytes for s in samples)
    avg_rss = sum(s.rss_bytes for s in samples) / len(samples)
    peak_vms = max(s.vms_bytes for s in samples)
    avg_cpu = sum(s.cpu_percent for s in samples) / len(samples)
    peak_cpu = max(s.cpu_percent for s in samples)
    avg_pc = sum(s.proc_count for s in samples) / len(samples)
    peak_pc = max(s.proc_count for s in samples)
    vm_total = psutil.virtual_memory().total

    summary = Summary(
        name=args.name,
        command=args.cmd,
        returncode=returncode,
        wall_time_s=t1 - t0,
        peak_rss_mb=peak_rss / (1024 * 1024),
        avg_rss_mb=avg_rss / (1024 * 1024),
        peak_vms_mb=peak_vms / (1024 * 1024),
        avg_cpu_percent=avg_cpu,
        peak_cpu_percent=peak_cpu,
        avg_proc_count=avg_pc,
        peak_proc_count=peak_pc,
        energy_j=energy_j,
        energy_source=energy_source,
        sample_interval_s=args.sample_interval,
        started_at_epoch_s=t0,
        finished_at_epoch_s=t1,
        hostname=platform.node(),
        platform=platform.platform(),
        python=sys.version.split()[0],
        cpu_count_logical=psutil.cpu_count(logical=True) or 0,
        cpu_count_physical=psutil.cpu_count(logical=False),
        total_memory_gb=vm_total / (1024 ** 3),
        stdout_file=str(stdout_file),
        stderr_file=str(stderr_file),
        samples_csv=str(samples_csv),
    )

    with samples_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(samples[0]).keys()))
        w.writeheader()
        for s in samples:
            w.writerow(asdict(s))

    summary_json.write_text(json.dumps(asdict(summary), indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    return returncode


if __name__ == '__main__':
    raise SystemExit(main())
