#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
privacy_utils.py - 差分隐私工具与证明支持

提供：
1. 隐私预算计算与轨迹记录
2. DP 参数导出
3. 噪声参数计算
"""

import math
from typing import Dict, List, Tuple

# 兼容新旧版本的 Opacus
try:
    # Opacus >= 1.4
    from opacus.accountants.analysis import compute_rdp, get_privacy_spent
except Exception:
    # 旧版本
    from opacus.privacy_analysis import compute_rdp, get_privacy_spent


def check_privacy(args):
    """
    用 RDP 估算 (ε, δ) - 简化版本

    约定：
      - 采样假设为 Poisson（Opacus 常用设定）
      - δ 默认取全局规模 delta = 1 / (n_clients * n_client_data)

    需要的 args 字段：
      - n_clients, n_client_data, batch_size, n_rounds, n_epochs, noise_multiplier

    返回：
      - (epsilon, alpha)
    """
    # RDP 阶
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))

    # δ：按全局样本数取 1/N_total
    N_total = max(1, int(getattr(args, "n_clients", 1) * getattr(args, "n_client_data", 1)))
    delta = 1.0 / N_total

    # 采样率（Poisson 假设）
    n_client_data = max(1, int(getattr(args, "n_client_data", 1)))
    batch_size = max(1, int(getattr(args, "batch_size", 1)))
    sample_rate = min(1.0, batch_size / n_client_data)

    # 训练步数
    n_epochs = max(1, int(getattr(args, "n_epochs", 1)))
    n_rounds = max(1, int(getattr(args, "n_rounds", 1)))
    steps_per_round = math.ceil(n_client_data / batch_size) * n_epochs
    steps = n_rounds * steps_per_round

    # 噪声系数
    noise_multiplier = float(getattr(args, "noise_multiplier", 1.0))

    # 计算 RDP 与 (ε, δ)
    rdps = compute_rdp(q=sample_rate, noise_multiplier=noise_multiplier, steps=steps, orders=orders)
    epsilon, alpha = get_privacy_spent(orders, rdps, delta)

    return float(epsilon), float(alpha)


def check_privacy_with_trace(args) -> Tuple[float, float, Dict]:
    """
    增强版隐私检查，导出 ZK 证明所需的所有数据

    返回：
    - epsilon: 总隐私预算
    - alpha: RDP 最优阶
    - privacy_trace: 详细的隐私计算轨迹
    """
    # RDP 阶
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))

    # 参数
    N_total = max(1, int(getattr(args, "n_clients", 1) * getattr(args, "n_client_data", 1)))
    delta = 1.0 / N_total
    n_client_data = max(1, int(getattr(args, "n_client_data", 1)))
    batch_size = max(1, int(getattr(args, "batch_size", 1)))
    sample_rate = min(1.0, batch_size / n_client_data)

    # 计算步数
    n_epochs = max(1, int(getattr(args, "n_epochs", 1)))
    n_rounds = max(1, int(getattr(args, "n_rounds", 1)))
    steps_per_round = math.ceil(n_client_data / batch_size) * n_epochs
    steps = n_rounds * steps_per_round

    noise_multiplier = float(getattr(args, "noise_multiplier", 1.0))
    max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))

    # 计算 RDP
    rdps = compute_rdp(q=sample_rate, noise_multiplier=noise_multiplier, steps=steps, orders=orders)
    epsilon, alpha = get_privacy_spent(orders, rdps, delta)

    # ✅ 构建隐私计算轨迹（用于 ZK 证明）
    privacy_trace = {
        "version": "1.0",
        "parameters": {
            "n_clients": int(getattr(args, "n_clients", 1)),
            "n_client_data": n_client_data,
            "batch_size": batch_size,
            "sample_rate": float(sample_rate),
            "noise_multiplier": float(noise_multiplier),
            "max_grad_norm": float(max_grad_norm),
            "n_epochs": n_epochs,
            "n_rounds": n_rounds,
            "steps_per_round": steps_per_round,
            "total_steps": steps,
            "delta": float(delta),
            "N_total": N_total,
        },
        "rdp_analysis": {
            "orders": [float(o) for o in orders],
            "rdp_values": [float(r) for r in rdps],
            "optimal_alpha": float(alpha),
        },
        "result": {
            "epsilon": float(epsilon),
            "delta": float(delta),
            "mechanism": "gaussian",
        },
        # ✅ 每轮累积隐私预算（用于证明增量性）
        "per_round_budget": []
    }

    # ✅ 计算每轮的隐私预算
    for round_idx in range(n_rounds):
        round_steps = (round_idx + 1) * steps_per_round
        round_rdps = compute_rdp(
            q=sample_rate,
            noise_multiplier=noise_multiplier,
            steps=round_steps,
            orders=orders
        )
        round_epsilon, _ = get_privacy_spent(orders, round_rdps, delta)
        privacy_trace["per_round_budget"].append({
            "round": round_idx,
            "epsilon": float(round_epsilon),
            "delta": float(delta),
            "steps": round_steps,
        })

    return float(epsilon), float(alpha), privacy_trace


def compute_noise_parameters(args) -> Dict:
    """
    计算 DP 噪声的详细参数

    返回：
    - noise_params: 噪声分布参数
    """
    noise_multiplier = float(getattr(args, "noise_multiplier", 1.0))
    max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))

    # 噪声标准差 σ = noise_multiplier × sensitivity
    # 在 DP-SGD 中，sensitivity = max_grad_norm
    sigma = noise_multiplier * max_grad_norm

    # 6σ 原则：99.7% 的噪声落在 [-6σ, 6σ]
    noise_bound_6sigma = 6 * sigma

    # 3σ 原则：99.73% 的噪声落在 [-3σ, 3σ]
    noise_bound_3sigma = 3 * sigma

    noise_params = {
        "mechanism": "gaussian",
        "noise_multiplier": noise_multiplier,
        "max_grad_norm": max_grad_norm,
        "sigma": sigma,
        "distribution": {
            "type": "normal",
            "mean": 0.0,
            "std": sigma,
            "variance": sigma ** 2,
        },
        "bounds": {
            "6sigma": {
                "lower": -noise_bound_6sigma,
                "upper": noise_bound_6sigma,
                "coverage": 0.997,
            },
            "3sigma": {
                "lower": -noise_bound_3sigma,
                "upper": noise_bound_3sigma,
                "coverage": 0.9973,
            },
        },
    }

    return noise_params


def export_privacy_trace(privacy_trace: Dict, output_path: str):
    """
    导出隐私轨迹到 JSON 文件

    Args:
        privacy_trace: 隐私计算轨迹
        output_path: 输出文件路径
    """
    import json
    with open(output_path, 'w') as f:
        json.dump(privacy_trace, f, indent=2)


def load_privacy_trace(input_path: str) -> Dict:
    """
    从 JSON 文件加载隐私轨迹

    Args:
        input_path: 输入文件路径

    Returns:
        privacy_trace: 隐私计算轨迹
    """
    import json
    with open(input_path, 'r') as f:
        return json.load(f)


def verify_privacy_budget(
        expected_epsilon: float,
        expected_delta: float,
        privacy_trace: Dict,
        tolerance: float = 1e-6
) -> bool:
    """
    验证隐私预算计算的正确性

    Args:
        expected_epsilon: 预期的 epsilon
        expected_delta: 预期的 delta
        privacy_trace: 隐私计算轨迹
        tolerance: 容忍误差

    Returns:
        is_valid: 是否通过验证
    """
    computed_epsilon = privacy_trace["result"]["epsilon"]
    computed_delta = privacy_trace["result"]["delta"]

    epsilon_match = abs(computed_epsilon - expected_epsilon) < tolerance
    delta_match = abs(computed_delta - expected_delta) < tolerance

    return epsilon_match and delta_match


def compute_composition_privacy(
        individual_epsilons: List[float],
        individual_deltas: List[float],
        method: str = "advanced_composition"
) -> Tuple[float, float]:
    """
    计算组合隐私（用于多轮训练）

    Args:
        individual_epsilons: 每轮的 epsilon
        individual_deltas: 每轮的 delta
        method: 组合方法 ("basic" 或 "advanced_composition")

    Returns:
        total_epsilon: 总的 epsilon
        total_delta: 总的 delta
    """
    n = len(individual_epsilons)

    if method == "basic":
        # 基础组合：ε_total = Σ ε_i, δ_total = Σ δ_i
        total_epsilon = sum(individual_epsilons)
        total_delta = sum(individual_deltas)

    elif method == "advanced_composition":
        # 高级组合：ε_total = √(2n ln(1/δ')) ε + nε(e^ε - 1)
        # 简化版本
        base_epsilon = individual_epsilons[0] if individual_epsilons else 0
        base_delta = individual_deltas[0] if individual_deltas else 0

        import math
        if base_delta > 0:
            total_epsilon = math.sqrt(2 * n * math.log(1 / base_delta)) * base_epsilon
        else:
            total_epsilon = base_epsilon * n

        total_delta = n * base_delta

    else:
        raise ValueError(f"Unknown composition method: {method}")

    return float(total_epsilon), float(total_delta)


# ===== 生成测试数据 =====

def generate_test_privacy_data():
    """
    生成测试用的隐私数据（用于开发和测试）
    """
    import argparse

    # 创建测试参数
    args = argparse.Namespace(
        n_clients=4,
        n_client_data=1000,
        batch_size=32,
        n_rounds=10,
        n_epochs=1,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
    )

    # 计算隐私预算
    epsilon, alpha, privacy_trace = check_privacy_with_trace(args)
    noise_params = compute_noise_parameters(args)

    return {
        "epsilon": epsilon,
        "alpha": alpha,
        "privacy_trace": privacy_trace,
        "noise_params": noise_params,
    }


if __name__ == "__main__":
    # 测试代码
    print("=== 隐私工具测试 ===")

    test_data = generate_test_privacy_data()

    print(f"\n总隐私预算:")
    print(f"  Epsilon: {test_data['epsilon']:.4f}")
    print(f"  Alpha (最优RDP阶): {test_data['alpha']:.2f}")

    print(f"\n噪声参数:")
    print(f"  Sigma: {test_data['noise_params']['sigma']:.4f}")
    print(f"  6σ 范围: [{test_data['noise_params']['bounds']['6sigma']['lower']:.2f}, "
          f"{test_data['noise_params']['bounds']['6sigma']['upper']:.2f}]")

    print(f"\n每轮隐私预算:")
    for round_budget in test_data['privacy_trace']['per_round_budget'][:3]:
        print(f"  Round {round_budget['round']}: ε={round_budget['epsilon']:.4f}, "
              f"δ={round_budget['delta']:.2e}")

    # 导出测试
    export_privacy_trace(test_data['privacy_trace'], "test_privacy_trace.json")
    print("\n✅ 隐私轨迹已导出到 test_privacy_trace.json")