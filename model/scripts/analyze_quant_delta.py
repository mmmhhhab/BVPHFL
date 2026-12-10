#!/usr/bin/env python3
"""统计 PROXYZK_CONV_TRACE_PATH 生成的量化残差文件"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="统计 conv mismatch 的 quant_delta 分布")
    parser.add_argument("trace_file", type=Path, help="PROXYZK_CONV_TRACE_PATH 指向的 jsonl 文件")
    parser.add_argument("--top", type=int, default=10, help="展示出现次数最多的 delta 数量")
    args = parser.parse_args()

    if not args.trace_file.exists():
        raise SystemExit(f"trace 文件不存在: {args.trace_file}")

    delta_counter: Counter[int] = Counter()
    layer_counter: defaultdict[str, Counter[int]] = defaultdict(Counter)
    total = 0
    with args.trace_file.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            delta = int(record.get("quant_delta", 0))
            layer = str(record.get("layer", "unknown"))
            delta_counter[delta] += 1
            layer_counter[layer][delta] += 1
            total += 1

    if total == 0:
        print("未在日志中发现 quant_delta 记录")
        return

    print(f"总 mismatch 记录: {total}")
    print("Top delta:")
    for delta, count in delta_counter.most_common(args.top):
        print(f"  delta={delta:>4} -> {count}")

    print("\n按层统计 (仅显示前 5 个 delta):")
    for layer, counter in sorted(layer_counter.items(), key=lambda kv: sum(kv[1].values()), reverse=True):
        layer_total = sum(counter.values())
        top_entries = ", ".join(
            f"{delta}:{count}" for delta, count in counter.most_common(5)
        )
        print(f"  {layer}: {layer_total} ({top_entries})")


if __name__ == "__main__":
    main()
