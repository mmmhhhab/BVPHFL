#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_exp.py - 实验主启动脚本（增强版 v2.0）
- 支持完整的 ZK 证明功能：训练证明、DP 证明、签名验证
- 支持 file/chain 两种通信后端
- 集成隐私预算计算和轨迹导出
- 训练完成后提示所有 ZK 产物位置
"""
import os
import argparse
import ast
import json
import time
from pathlib import Path
import numpy as np
import torch
from mpi4py import MPI

import utils
from client import Client
from trainer import Trainer

# ✅ 新增：导入隐私工具（可选）
try:
    from privacy_utils import (
        check_privacy,
        check_privacy_with_trace,
        compute_noise_parameters,
        export_privacy_trace,
    )

    PRIVACY_UTILS_AVAILABLE = True
except ImportError:
    PRIVACY_UTILS_AVAILABLE = False
    print("警告: privacy_utils 不可用，DP 高级功能将受限")

# ================= 参数 =================
parser = argparse.ArgumentParser(description="联邦学习实验启动器（ZK 增强版）")

# 通信后端
parser.add_argument("--comm_backend", type=str, choices=["file", "chain"], default="file",
                    help="file=纯MPI；chain=MPI+IPFS/账本归档")
parser.add_argument("--job_id", type=str, default=None,
                    help="作业标识，用于账本/缓存命名。默认 {dataset}_{seed}")

# 数据集和算法
parser.add_argument(
    "--dataset",
    type=str,
    default="mnist",
    help=(
        "数据集名称。内置示例: mnist/fashion-mnist/cifar10/cifar100/ham10000/"
        "fed_isic2019/fed_heart_disease。"
        "若使用自定义联邦数据集，请命名为 fed_* 并提供 datasets/<name>/manifest.json。"
    ),
)
parser.add_argument("--algorithm", type=str,
                    choices=['Regular', 'Joint', 'FedAvg', 'AvgPush', 'FML', 'ProxyFL'],
                    default="ProxyFL")
parser.add_argument("--partition_type", type=str,
                    choices=['iid', 'class', 'class-rep'], default="class")

# 模型类型
MODEL_CHOICES = [
    # ZK友好/微型
    'ZKFriendlyCNN', 'UltraLightCNN', 'EnhancedZKFriendlyCNN',
    'TinyResNet', 'ImprovedTinyResNet', 'EffNetMicro','MobileNetV2_Small',

    # 轻量化
    'MobileNetV1_Lite', 'ShuffleNetV2_Lite', 'Xception_Lite',
    'DenseNet_Micro', 'ResNet18_Micro','cnn2',

    # 中等参数量（适合32GB）
    'MobileNetV2_Small',  # 1.5M
    'DenseNet_Small',  # 2M
    'EfficientNet_Lite',  # 3M
    'ResNet_Medium',  # 5M
    'ResNet18',
    'cnn1',
    'lenet5',
    'mlp',# 11M
    # tabular (fed_heart_disease)
    'HeartMLP',
    'HeartMLPWide',
]
parser.add_argument("--private_model_type", type=str, choices=MODEL_CHOICES, default="MLP",
                    help="客户端私有模型")
parser.add_argument("--private_model_map", type=str, default="",
                    help="按客户端指定私有模型映射；支持 '0:cnn1,1:mlp' 或 JSON 字符串 '{\"0\":\"cnn1\",\"1\":\"mlp\"}'")
parser.add_argument("--proxy_model_type", type=str, choices=MODEL_CHOICES, default="MLP",
                    help="用于交换的代理模型")

# 路径和客户端配置
parser.add_argument("--result_path", type=str, default="./results")
parser.add_argument("--data_path", type=str, default="./datasets")
parser.add_argument("--n_clients", type=int, default=1)
parser.add_argument("--n_client_data", type=int, default=1000)

# 训练参数
# 推荐的修改：
# 为 --optimizer 参数添加 choices 和 help，使其更清晰
parser.add_argument(
    "--optimizer",
    type=str,
    default='adam',
    choices=['sgd', 'adam'],  # 明确列出您的 init_optimizer 函数支持的选项
    help="训练时使用的优化器 (sgd 或 adam)"
)

# 保留您的 --optimizer_type 定义（如果它用于 ZK 证明等其他目的）
parser.add_argument(
    "--optimizer_type",
    type=str,
    default='adam',
    help="优化器类型（用于 ZK 证明）"
)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--momentum", type=float, default=0.9)
parser.add_argument("--n_epochs", type=int, default=1)
parser.add_argument("--n_rounds", type=int, default=1)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--dml_weight", type=float, default=0.5)
parser.add_argument("--major_percent", type=float, default=0.8)

# ✅ DP 相关（增强）
parser.add_argument("--use_private_SGD", type=int, default=0,
                    help="是否使用差分隐私 SGD")
parser.add_argument("--noise_multiplier", type=float, default=1.0,
                    help="DP 噪声倍数")
parser.add_argument("--l2_norm_clip", type=float, default=1.0,
                    help="梯度裁剪阈值")
parser.add_argument("--max_grad_norm", type=float, default=1.0,
                    help="最大梯度范数（用于 DP）")
parser.add_argument("--dp_budget_scale", type=int, default=1000000,
                    help="DP ε/δ 固定点缩放（用于 ZK 预算不等式约束）")
parser.add_argument(
    "--class_balance_mode",
    type=str,
    default="auto",
    choices=["auto", "off", "oversample", "weighted_loss", "both"],
    help="类别不平衡处理：auto=对内置失衡数据集自动启用；oversample=重采样；weighted_loss=类别加权CE；both=两者都开",
)
parser.add_argument(
    "--class_balance_power",
    type=float,
    default=0.5,
    help="类别平衡强度，按 1/count^power 构造采样/损失权重；0=关闭平衡，1=完全按频次倒数",
)

# ✅ 新增：ZK 证明相关
parser.add_argument("--enable_signatures", action="store_true",
                    help="启用 ECDSA 签名（用于通信完整性证明）")
parser.add_argument("--enable_privacy_trace", action="store_true",
                    help="导出完整的隐私预算轨迹（用于 DP 证明）")
parser.add_argument("--zk_proof_dir", type=str, default="model/proof",
                    help="ZK 证明产物导出目录")

# 恶意节点（可选）
parser.add_argument("--malicious_clients", type=str, default="[]")
parser.add_argument(
    "--malicious_mode",
    type=str,
    default="none",
    help="恶意客户端模式（实验用）：none|label_flip|backdoor|sign_flip|scale_update|gaussian_update|zero_update|free_rider|forged_submission|stale_update|replay_attack|malformed_update|tampered_update|poisoned_update",
)
parser.add_argument("--malicious_strength", type=float, default=0.5)
parser.add_argument("--label_flip_prob", type=float, default=0.0)
parser.add_argument("--num_classes", type=int, default=10)
parser.add_argument("--malicious_rounds_mode", type=str, default="all")
parser.add_argument("--malicious_rounds_ratio", type=float, default=0.5)
parser.add_argument("--backdoor_target", type=int, default=0,
                    help="backdoor 攻击的目标标签（仅 malicious_mode=backdoor 生效）")
parser.add_argument("--backdoor_trigger_size", type=int, default=3,
                    help="backdoor trigger 的边长（默认右下角方块）")
parser.add_argument("--backdoor_trigger_value", type=float, default=1.0,
                    help="backdoor trigger 的像素值（建议接近归一化后的最大值）")
parser.add_argument("--track_backdoor_asr", type=int, default=0,
                    help="是否记录 backdoor ASR（0/1；仅用于实验评测）")

# ✅ 新增：互学习损失函数配置参数
parser.add_argument("--ce_weight_priv", type=float, default=0.0,
                    help="私有模型的交叉熵损失权重")
parser.add_argument("--kl_weight_priv", type=float, default=1.0,
                    help="私有模型的KL散度损失权重")
parser.add_argument("--mse_weight_priv", type=float, default=0.0,
                    help="私有模型的MSE损失权重")
parser.add_argument("--ce_weight_proxy", type=float, default=0.2,
                    help="代理模型的交叉熵损失权重")
parser.add_argument("--kl_weight_proxy", type=float, default=0.4,
                    help="代理模型的KL散度损失权重")
parser.add_argument("--mse_weight_proxy", type=float, default=0.4,
                    help="代理模型的MSE损失权重")
parser.add_argument("--temperature", type=float, default=2.0,
                    help="知识蒸馏的温度参数（T>0）")
parser.add_argument("--loss_config_file", type=str, default=None,
                    help="从JSON文件加载损失函数配置（优先于命令行参数）")

# 其他
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--verbose", type=int, default=0)

# 链式通信参数
parser.add_argument("--payload_dir", type=str, default="chain_payloads")
parser.add_argument("--ipfs_host", type=str, default="127.0.0.1")
parser.add_argument("--ipfs_port", type=int, default=5001)
parser.add_argument("--encrypt_payloads", type=int, default=1)
parser.add_argument("--chain_use_ipfs", type=int, default=1,
                    help="链式通信是否使用 IPFS 存储产物（1=启用，0=仅本地文件存储）")
parser.add_argument("--chain_require_zk_verify", type=int, default=1,
                    help="链式梯度聚合前是否强制等待链上 ZK 验真回执（1=是，0=否）")
parser.add_argument("--chain_verify_receipts", type=str, default="",
                    help="链上验真回执 JSON 路径；为空则默认 payload_dir/verify_receipts_{job_id}.json")
parser.add_argument("--chain_gradient_timeout", type=float, default=180.0,
                    help="链式梯度广播/验真/平均等待超时（秒）")
parser.add_argument("--chain_gradient_poll_interval", type=float, default=0.5,
                    help="链式梯度广播/验真轮询间隔（秒）")
parser.add_argument("--chain_min_verified_clients", type=int, default=0,
                    help="每轮最少通过链上验真的客户端数（0 表示要求全部客户端）")
parser.add_argument("--reject_round_on_error", type=int, default=0,
                    help="链式/委托模式下，导出/委托/验真链路报错时是否立即失败退出（1=是，0=否）")
parser.add_argument("--chain_signing_key", type=str, default="",
                    help="客户端签名私钥路径（支持 {rank} 占位符）；用于委托证明请求签名")
parser.add_argument("--chain_require_signature", type=int, default=0,
                    help="是否强制每个客户端提交签名后的委托证明请求（1=是，0=否）")
parser.add_argument("--file_gradient_aggregation", type=int, default=0,
                    help="file/MPI 后端是否改用“提交梯度”作为真实聚合输入（1=是，0=保留原权重平均）")

args = parser.parse_args()
assert 0.0 <= args.dml_weight <= 1.0

# ============ 基本准备 ============
mpi_comm = MPI.COMM_WORLD
rank = mpi_comm.Get_rank()
size = mpi_comm.Get_size()
args.rank = rank

if args.job_id is None:
    args.job_id = f"{args.dataset}_{args.seed}"

try:
    args.malicious_clients = ast.literal_eval(args.malicious_clients)
except Exception:
    args.malicious_clients = []

# 设备选择
if torch.cuda.is_available():
    gpu_count = torch.cuda.device_count()
    if gpu_count >= size:
        device_idx = rank % gpu_count
        args.device = torch.device(f"cuda:{device_idx}")
    else:
        args.device = torch.device("cuda:0")
else:
    args.device = torch.device("cpu")

# in_channel 初值（fed_* 会在读取本地 client 数据后自动覆写）
args.in_channel = 3 if (args.dataset.startswith('cifar') or args.dataset in ('ham10000', 'fed_isic2019')) else 1

# 结果目录
exp_details = (
    f"algo_{args.algorithm}_clients_{args.n_clients}_part_{args.partition_type}_data_{args.n_client_data}_"
    f"pm_{args.private_model_type}_xm_{args.proxy_model_type}_"
    f"bs_{args.batch_size}_ep_{args.n_epochs}_lr_{args.lr}_mom_{args.momentum}_"
    f"dpsgd_{args.use_private_SGD}_noise_{args.noise_multiplier}_clip_{args.l2_norm_clip}"
)
result_path = os.path.join(args.result_path, args.dataset, exp_details, f"seed_{args.seed}")
if rank == 0 and not os.path.exists(result_path):
    os.makedirs(result_path, exist_ok=True)
args.exp_result_dir = result_path

mpi_comm.Barrier()

# 随机种子
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# ============ 数据 ============
if args.dataset.startswith("fed_"):
    # 预切分的联邦数据集：每个 rank 直接读取自己的 client 数据（按患者分组切分）
    client_data, test_data, meta = utils.get_federated_client_data(args, rank)
    try:
        # 对自定义 fed_* 数据集自动从 NCHW 推断通道数，避免手动维护白名单
        args.in_channel = int(client_data[0].shape[1])
    except Exception:
        pass
    # n_class / n_clients 以 manifest 为准（避免仅从本 rank 推断导致错误）
    args.n_class = int(meta.get("num_classes", args.num_classes))
    args.num_classes = args.n_class
    args.n_clients = int(meta.get("n_clients", args.n_clients))
    # DP/sample_rate 等需要真实本地样本数（每个进程=一个 client）
    try:
        args.n_client_data = int(client_data[0].shape[0])
    except Exception:
        pass
else:
    train_X, train_y, test_X, test_y = utils.get_data(args)
    test_data = (test_X, test_y)
    args.n_class = int(len(np.unique(train_y)))
    client_data_list = utils.partition_data(train_X, train_y, args)
    client_data = client_data_list[rank]

# MPI size sanity check
if size != int(args.n_clients):
    if rank == 0:
        print(f"❌ MPI 进程数(size={size}) 必须等于 n_clients={args.n_clients}（每个进程=1个客户端）")
        print("   请用 mpirun -np <n_clients> 重新运行，或调整数据集划分的 n_clients。")
    raise SystemExit(2)

# 日志
logger = utils.get_logger(os.path.join(result_path, f"client_{rank}.log"))

# ✅ 新增：隐私预算计算和轨迹导出
privacy_payload = {
    "trace": None,
    "epsilon": None,
    "alpha": None,
    "delta": None,
    "noise_params": None,
}

if rank == 0 and args.use_private_SGD and PRIVACY_UTILS_AVAILABLE:
    try:
        if args.enable_privacy_trace:
            logger.info("=" * 60)
            logger.info("计算完整的隐私预算轨迹...")
            epsilon, alpha, privacy_trace = check_privacy_with_trace(args)

            # 保存轨迹到 args 中供 trainer 使用
            args.privacy_trace = privacy_trace
            args.total_epsilon = epsilon
            args.total_alpha = alpha
            args.total_delta = float(privacy_trace["parameters"]["delta"])
            noise_params = compute_noise_parameters(args)
            args.noise_params = noise_params

            # 导出到文件
            proof_dir = Path(args.zk_proof_dir)
            proof_dir.mkdir(parents=True, exist_ok=True)
            trace_path = proof_dir / "privacy_trace_full.json"
            export_privacy_trace(privacy_trace, str(trace_path))
            privacy_params_path = proof_dir / "privacy_params_full.json"
            privacy_params_path.write_text(
                json.dumps(
                    {
                        "version": "1.0",
                        "epsilon": epsilon,
                        "alpha": alpha,
                        "delta": args.total_delta,
                        "noise_params": noise_params,
                        "trace_file": str(trace_path),
                        "timestamp": time.time(),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            args.privacy_trace_file = str(trace_path)
            args.privacy_params_file = str(privacy_params_path)
            logger.info(f"隐私参数已保存: {privacy_params_path}")

            logger.info(f"总隐私预算: ε={epsilon:.4f}, α={alpha:.2f}")
            logger.info(f"隐私轨迹已保存: {trace_path}")
            logger.info("=" * 60)
        else:
            # 简单估算
            epsilon, alpha = check_privacy(args)
            args.total_epsilon = epsilon
            args.total_alpha = alpha
            args.total_delta = 1.0 / max(1, int(args.n_clients * args.n_client_data))
            args.noise_params = compute_noise_parameters(args)
            logger.info(f"DP-SGD 隐私预算估算: ε≈{epsilon:.2f} @ δ={1 / args.n_client_data:.0e} (α={alpha})")
    except Exception as e:
        logger.warning(f"隐私预算计算失败: {e}")
        args.privacy_trace = None
        args.noise_params = None
        args.privacy_trace_file = None
        args.privacy_params_file = None
else:
    args.privacy_trace = None
    args.noise_params = None
    args.privacy_trace_file = None
    args.privacy_params_file = None

if args.use_private_SGD and PRIVACY_UTILS_AVAILABLE:
    payload = {
        "trace": getattr(args, "privacy_trace", None),
        "epsilon": getattr(args, "total_epsilon", None),
        "alpha": getattr(args, "total_alpha", None),
        "delta": getattr(args, "total_delta", None),
        "noise_params": getattr(args, "noise_params", None),
        "privacy_trace_file": getattr(args, "privacy_trace_file", None),
        "privacy_params_file": getattr(args, "privacy_params_file", None),
    }
    payload = mpi_comm.bcast(payload, root=0)
    args.privacy_trace = payload.get("trace")
    args.total_epsilon = payload.get("epsilon")
    args.total_alpha = payload.get("alpha")
    args.total_delta = payload.get("delta")
    args.noise_params = payload.get("noise_params")
    args.privacy_trace_file = payload.get("privacy_trace_file")
    args.privacy_params_file = payload.get("privacy_params_file")
if rank == 0:
    logger.info(f"实验参数: {vars(args)}")
    logger.info(f"MPI 进程数: {size}")
    logger.info(f"设备: {args.device}")
    logger.info(f"ZK 证明导出目录: {args.zk_proof_dir}")
    if args.enable_signatures:
        logger.info("✅ ECDSA 签名已启用")
    if args.enable_privacy_trace:
        logger.info("✅ 隐私轨迹导出已启用")

# ============ 训练 ============
logger.info(f"[Client {rank}] 开始训练...")
client = Client(client_data, args)
trainer = Trainer(args)
result = trainer.train(client, test_data, mpi_comm, logger, args)

# ============ 收尾：详细的产物提示 ============
mpi_comm.Barrier()
if rank == 0:
    logger.info("=" * 60)
    logger.info(">>> 训练完成！")
    logger.info("=" * 60)

    proof_dir = Path(args.zk_proof_dir)
    if proof_dir.exists():
        # 统计导出的文件
        onnx_files = list(proof_dir.glob("*.onnx"))
        gradient_files = list(proof_dir.glob("*_gradients.json"))
        weight_old_files = list(proof_dir.glob("*_weights_old.json"))
        weight_new_files = list(proof_dir.glob("*_weights_new.json"))
        message_files = list(proof_dir.glob("*_message.json"))
        privacy_budget_files = list(proof_dir.glob("*_privacy_budget.json"))
        dp_params_files = list(proof_dir.glob("*_dp_params.json"))
        signature_files = list(proof_dir.glob("*_signature.json"))

        logger.info("\n📁 ZK 证明产物统计:")
        logger.info(f"   ONNX 模型: {len(onnx_files)} 个")
        logger.info(f"   梯度文件: {len(gradient_files)} 个")
        logger.info(f"   训练前权重: {len(weight_old_files)} 个")
        logger.info(f"   训练后权重: {len(weight_new_files)} 个")
        logger.info(f"   MPI 消息: {len(message_files)} 个")

        if args.use_private_SGD:
            logger.info(f"   隐私预算: {len(privacy_budget_files)} 个")
            logger.info(f"   DP 参数: {len(dp_params_files)} 个")

        if args.enable_signatures:
            logger.info(f"   ECDSA 签名: {len(signature_files)} 个")

        # 显示示例文件（第一个客户端的第一轮）
        if onnx_files:
            logger.info("\n📝 示例文件（Client 0, Round 0）:")
            base_name = f"round_0_client_0"

            # 基础文件
            logger.info("   基础证明文件:")
            logger.info(f"     • {proof_dir / 'model_client0_round0.onnx'}")
            logger.info(f"     • {proof_dir / 'input_client0_round0.json'}")
            logger.info(f"     • {proof_dir / 'calibration_client0_round0.json'}")

            # 训练证明
            logger.info("   训练证明文件:")
            logger.info(f"     • {proof_dir / f'{base_name}_gradients.json'}")
            logger.info(f"     • {proof_dir / f'{base_name}_weights_old.json'}")
            logger.info(f"     • {proof_dir / f'{base_name}_weights_new.json'}")
            logger.info(f"     • {proof_dir / f'{base_name}_message.json'}")

            # DP 证明
            if args.use_private_SGD:
                logger.info("   DP 证明文件:")
                logger.info(f"     • {proof_dir / f'{base_name}_privacy_budget.json'}")
                logger.info(f"     • {proof_dir / f'{base_name}_dp_params.json'}")
                logger.info(f"     • {proof_dir / 'privacy_trace_full.json'}")

            # ECDSA 签名
            if args.enable_signatures:
                logger.info("   签名文件:")
                logger.info(f"     • {proof_dir / f'{base_name}_signature.json'}")

            logger.info("\n🚀 下一步: 使用 Rust 工具生成零知识证明")
            logger.info("\n   # 1. 生成训练证明")
            logger.info(f"   proxyzk prove-training \\")
            logger.info(f"       --onnx {proof_dir}/model_client0_round0.onnx \\")
            logger.info(f"       --weights-old {proof_dir}/round_0_client_0_weights_old.json \\")
            logger.info(f"       --gradients {proof_dir}/round_0_client_0_gradients.json \\")
            logger.info(f"       --weights-new {proof_dir}/round_0_client_0_weights_new.json \\")
            logger.info(f"       --optimizer {args.optimizer_type} \\")
            logger.info(f"       --use-poseidon \\")  # ✅ Poseidon
            logger.info(f"       --k 17 \\")
            logger.info(f"       --out proof_training_r0_c0.bin")

            if args.use_private_SGD:
                logger.info("\n   # 2. 生成 DP 证明")
                logger.info(f"   proxyzk prove-dp \\")
                logger.info(f"       --privacy-budget {proof_dir}/round_0_client_0_privacy_budget.json \\")
                logger.info(f"       --dp-params {proof_dir}/round_0_client_0_dp_params.json \\")
                logger.info(f"       --gradients {proof_dir}/round_0_client_0_gradients.json \\")
                logger.info(f"       --use-poseidon \\")  # ✅ Poseidon
                logger.info(f"       --k 17 \\")
                logger.info(f"       --out proof_dp_r0_c0.bin")

            if args.enable_signatures:
                logger.info("\n   # 3. 生成通信证明（含 ECDSA 验证）")
                logger.info(f"   proxyzk prove-communication \\")
                logger.info(f"       --message {proof_dir}/round_0_client_0_message.json \\")
                logger.info(f"       --signature {proof_dir}/round_0_client_0_signature.json \\")  # ✅ ECDSA
                logger.info(f"       --topology ring \\")
                logger.info(f"       --n-nodes {args.n_clients} \\")
                logger.info(f"       --verify-ecdsa \\")  # ✅ ECDSA
                logger.info(f"       --k 17 \\")
                logger.info(f"       --out proof_comm_r0_c0.bin")

            logger.info("\n   # 4. 聚合所有证明（递归聚合）")  # ✅ 递归聚合
            logger.info(f"   proxyzk aggregate \\")
            logger.info(f"       --proof-dir {proof_dir} \\")
            logger.info(f"       --output final_proof.bin \\")
            logger.info(f"       --strategy hierarchical \\")  # ✅ 分层聚合
            logger.info(f"       --k 19")

            logger.info("\n   # 5. 验证聚合证明")
            logger.info(f"   proxyzk verify \\")
            logger.info(f"       --proof final_proof.bin \\")
            logger.info(f"       --k 19")

        else:
            logger.info(f"\n⚠️  未发现 ONNX 文件，请确认训练是否正确执行")
            logger.info(f"   目录: {proof_dir.resolve()}")
    else:
        logger.warning(f"\n❌ 未找到 ZK 产物目录: {proof_dir}")
        logger.warning("   请确认 trainer.py 是否正确配置")

    logger.info("\n" + "=" * 60)
    logger.info("实验结束！")
    logger.info("=" * 60)

# 最后的同步
mpi_comm.Barrier()
