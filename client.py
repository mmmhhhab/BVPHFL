# client.py (增强版 - 添加调试信息)
import torch
import torch.nn as nn
import json

# ---- 可选：更稳妥的 opacus 导入（未安装时给出清晰提示） ----
try:
    from opacus import PrivacyEngine

    _HAS_OPACUS = True
except Exception as _e:
    PrivacyEngine = None  # type: ignore
    _HAS_OPACUS = False

# ---- 与 model.py 对齐的模型导入 ----
from model import (
    # 经典/基础
    LeNet5, MLP, HeartMLP, HeartMLPWide, CNN1, CNN2,
    # 轻量 / Micro / Lite
    MobileNetV1_Lite, ShuffleNetV2_Lite, Xception_Lite, DenseNet_Micro, ResNet18_Micro,
    # ZK 友好与微型网络
    EnhancedZKFriendlyCNN, ImprovedTinyResNet, TinyResNet, EffNetMicro, UltraLightCNN, ZKFriendlyCNN,
    # 中等参数量模型 (1M-5M)
    ResNet18, MobileNetV2_Small, EfficientNet_Lite, DenseNet_Small, ResNet_Medium
)

def _resolve_private_model_type(args) -> str:
    """支持按 rank 指定私有模型，未命中则回退 private_model_type。"""
    default_model = str(getattr(args, "private_model_type", "MLP"))
    raw = str(getattr(args, "private_model_map", "") or "").strip()
    if not raw:
        return default_model

    rank = int(getattr(args, "rank", 0) or 0)
    mapping = {}
    try:
        if raw.startswith("{"):
            obj = json.loads(raw)
            if isinstance(obj, dict):
                mapping = {int(k): str(v) for k, v in obj.items()}
        else:
            for part in raw.split(","):
                part = part.strip()
                if not part or ":" not in part:
                    continue
                k, v = part.split(":", 1)
                mapping[int(k.strip())] = v.strip().strip("'\"")
    except Exception:
        # 映射字符串异常时保持兼容：直接回退默认模型
        return default_model

    chosen = mapping.get(rank)
    return str(chosen) if chosen else default_model


# -----------------------------
# 模型初始化
# -----------------------------
def init_model(model_type, in_channel, n_class):
    """
    初始化模型：根据 model_type 返回实例。
    - 大小写不敏感
    - '-' 与 '_' 等价
    """
    key = str(model_type).lower().replace("-", "_").strip().strip("'\"")

    # 仅注册 model.py 中真实存在的模型
    MODEL_FACTORY = {
        # ZK 友好 / 微型网络（推荐）
        "zkfriendlycnn": lambda: ZKFriendlyCNN(in_channel, n_class),
        "ultralightcnn": lambda: UltraLightCNN(in_channel, n_class),
        "enhancedzkfriendlycnn": lambda: EnhancedZKFriendlyCNN(in_channel, n_class),
        "tinyresnet": lambda: TinyResNet(in_channel, n_class),
        "improvedtinyresnet": lambda: ImprovedTinyResNet(in_channel, n_class),
        "effnetmicro": lambda: EffNetMicro(in_channel, n_class),

        # 经典模型（已修复）
        "lenet5": lambda: LeNet5(in_channel, n_class),
        "mlp": lambda: MLP(n_class),
        "heartmlp": lambda: HeartMLP(n_class),
        "heartmlpwide": lambda: HeartMLPWide(n_class),
        "cnn1": lambda: CNN1(in_channel, n_class),
        "cnn2": lambda: CNN2(in_channel, n_class),

        # 轻量化 / Micro
        "mobilenetv1_lite": lambda: MobileNetV1_Lite(in_channel, n_class),
        "shufflenetv2_lite": lambda: ShuffleNetV2_Lite(in_channel, n_class),
        "xception_lite": lambda: Xception_Lite(in_channel, n_class),
        "densenet_micro": lambda: DenseNet_Micro(in_channel, n_class),
        "resnet18_micro": lambda: ResNet18_Micro(in_channel, n_class),

        # 中等参数量模型 (1M-5M)
        "resnet18": lambda: ResNet18(in_channel, n_class),
        "mobilenetv2_small": lambda: MobileNetV2_Small(in_channel, n_class),
        "efficientnet_lite": lambda: EfficientNet_Lite(in_channel, n_class),
        "densenet_small": lambda: DenseNet_Small(in_channel, n_class),
        "resnet_medium": lambda: ResNet_Medium(in_channel, n_class),
    }

    if key not in MODEL_FACTORY:
        supported = ", ".join(sorted(MODEL_FACTORY.keys()))
        raise ValueError(f"未知的模型类型: '{model_type}'. 可用类型: {supported}")

    return MODEL_FACTORY[key]()


# -----------------------------
# 优化器
# -----------------------------
def init_optimizer(model, args):
    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=5e-4,
        )
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-4,
        )
    else:
        raise ValueError("Unknown optimizer")
    return optimizer


def init_dp_optimizer(model, data_size, args):
    """
    基于 Opacus 的 DP-SGD 包装。
    说明：
    - sample_rate = batch_size / data_size
    - 噪声系数与裁剪阈值来自 args.noise_multiplier / args.l2_norm_clip
    """
    if not _HAS_OPACUS:
        raise RuntimeError(
            "Opacus 未安装，无法使用差分隐私优化器。请先安装：pip install opacus"
        )

    if data_size <= 0:
        raise ValueError(f"data_size 必须为正数，当前为 {data_size}")

    opt = init_optimizer(model, args)
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
    privacy_engine = PrivacyEngine(
        model,
        sample_rate=args.batch_size / data_size,
        alphas=orders,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.l2_norm_clip,
    )
    privacy_engine.attach(opt)
    return opt


# -----------------------------
# Client
# -----------------------------
class Client(nn.Module):
    def __init__(self, data, args):
        super(Client, self).__init__()

        self.private_data = data  # 训练用本地数据（用于计算 sample_rate 等）
        self.private_model_type = _resolve_private_model_type(args)

        # 构建私有模型与代理模型
        self.private_model = init_model(self.private_model_type, args.in_channel, args.n_class).to(args.device)
        self.proxy_model = init_model(args.proxy_model_type, args.in_channel, args.n_class).to(args.device)

        # ✅ 新增：统计模型参数数量
        private_params = sum(p.numel() for p in self.private_model.parameters() if p.requires_grad)
        proxy_params = sum(p.numel() for p in self.proxy_model.parameters() if p.requires_grad)

        print(f"\n[Client Init] 模型参数统计:")
        print(f"  私有模型 ({self.private_model_type}): {private_params:,} 个可训练参数")
        print(f"  代理模型 ({args.proxy_model_type}): {proxy_params:,} 个可训练参数")

        # 代理模型的优化器：可选 DP
        if getattr(args, "use_private_SGD", False):
            # 使用差分隐私优化代理模型；私有模型不使用 DP
            data_size = self.private_data[0].shape[0] if isinstance(self.private_data, (list, tuple)) else len(
                self.private_data)
            self.proxy_opt = init_dp_optimizer(self.proxy_model, data_size, args)
            print(f"  代理模型优化器: DP-{args.optimizer.upper()} (lr={args.lr}, noise={args.noise_multiplier})")
        else:
            self.proxy_opt = init_optimizer(self.proxy_model, args)
            print(f"  代理模型优化器: {args.optimizer.upper()} (lr={args.lr})")

        # 私有模型始终不使用 DP
        self.private_opt = init_optimizer(self.private_model, args)
        print(f"  私有模型优化器: {args.optimizer.upper()} (lr={args.lr})")

        # ✅ 新增：验证优化器状态
        proxy_lr = self.proxy_opt.param_groups[0]['lr']
        private_lr = self.private_opt.param_groups[0]['lr']

        if proxy_lr == 0:
            print(f"  ⚠️  警告: 代理模型学习率为0，模型将不会更新！")
        if private_lr == 0:
            print(f"  ⚠️  警告: 私有模型学习率为0，模型将不会更新！")

        print(f"  ✅ 优化器初始化完成\n")

        self.device = args.device
        self.tot_epochs = 0
        self.privacy_budget = 0.0

        # 追踪私有模型的验证准确率（可选）
        self.private_accuracy = 0.0

        # ✅ 新增：保存初始参数用于验证更新
        self._initial_proxy_param = None
        self._last_proxy_param = None
        with torch.no_grad():
            for param in self.proxy_model.parameters():
                if param.requires_grad:
                    self._initial_proxy_param = param.clone().detach()
                    self._last_proxy_param = param.clone().detach()
                    break

    def check_proxy_updated(self):
        """检查代理模型参数是否被更新（用于调试）"""
        if self._last_proxy_param is None:
            return False

        with torch.no_grad():
            for param in self.proxy_model.parameters():
                if param.requires_grad:
                    current = param.clone().detach()
                    changed = not torch.equal(current, self._last_proxy_param)
                    max_diff = (current - self._last_proxy_param).abs().max().item()

                    if changed:
                        self._last_proxy_param = current.clone()
                        return True, max_diff
                    break
        return False, 0.0

    # 简单评估：输入一个 (inputs, targets) 元组
    def evaluate_private_model(self, eval_data):
        """
        评估私有模型在验证数据上的准确率。
        eval_data: Tuple[Tensor, Tensor] - (inputs, targets)
        """
        self.private_model.eval()
        with torch.no_grad():
            inputs, targets = eval_data
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self.private_model(inputs)
            _, predicted = torch.max(outputs, dim=1)
            correct = (predicted == targets).sum().item()
            total = targets.size(0)
            self.private_accuracy = correct / total if total > 0 else 0.0
        return self.private_accuracy
