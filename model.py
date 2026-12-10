import os
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class ConcatLayer(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, *inputs):
        return torch.cat(inputs, dim=self.dim)


class ChannelSplitTake(nn.Module):
    def __init__(self, chunks=2, index=0, dim=1):
        super().__init__()
        self.chunks = chunks
        self.index = index
        self.dim = dim

    def forward(self, x):
        parts = torch.chunk(x, self.chunks, dim=self.dim)
        return parts[self.index]


class ChannelShuffleLayer(nn.Module):
    def __init__(self, groups: int):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        batch_size, num_channels, height, width = x.size()
        channels_per_group = num_channels // self.groups
        x = x.view(batch_size, self.groups, channels_per_group, height, width)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
        return x

# ===================================================================
# 归一化层配置
# ===================================================================
USE_INSTANCE_NORM = True  # 兼容旧开关：ProxyZK 推理证明不支持 GroupNorm，统一使用 InstanceNorm2d

def get_num_groups(num_channels, max_groups=32):
    """动态计算 GroupNorm 组数（仅 USE_INSTANCE_NORM=False 时会用到）。"""
    for g in [32, 16, 8, 4, 2, 1]:
        if num_channels % g == 0 and g <= max_groups:
            return g
    return 1


def norm2d(num_channels: int) -> nn.Module:
    """
    推理证明友好的归一化层：
    - 默认禁用（返回 Identity），避免 Norm 相关电路/导出差异导致证明失败
    - 统一用 InstanceNorm2d（ONNX 侧落到 InstanceNormalization，更容易被 Rust 端支持）
    - GroupNorm / GroupNormalization 目前 Rust 端不做“有约束证明”，因此这里不再返回 nn.GroupNorm
    """
    disable_norm = os.getenv("PROXYZK_DISABLE_NORM", "1").strip().lower()
    if disable_norm in {"1", "true", "yes", "on", "disable", "disabled"}:
        return nn.Identity()
    # NOTE: 保留 USE_INSTANCE_NORM 变量仅为兼容旧代码；即使外部设置为 False 也不会回退到 GroupNorm。
    return nn.InstanceNorm2d(num_channels, affine=True, track_running_stats=False)


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value


def _get_proxy_width_multiplier(default: float = 0.1) -> float:
    """
    宽度缩放系数，默认值调低到 0.1 以便生成更小的代理模型，
    让推理电路在较小 k 下也能放得下。
    环境变量 PROXYZK_PROXY_WIDTH_MULT 仍可覆盖；为了支持更小模型，
    下限放宽到 0.05。
    """
    value = _get_env_float("PROXYZK_PROXY_WIDTH_MULT", default)
    return max(0.05, min(1.0, value))


def _get_proxy_stage_repeats(default: int = 1) -> int:
    value = _get_env_int("PROXYZK_PROXY_STAGE_REPEATS", default)
    return max(1, value)


def _get_proxy_depth_multiplier(default: float = 0.5) -> float:
    """
    深度缩放系数，默认调低到 0.5，进一步减少 stage/block 重复次数，
    以压缩电路行数。可通过 PROXYZK_PROXY_DEPTH_MULT 重新配置。
    """
    value = _get_env_float("PROXYZK_PROXY_DEPTH_MULT", default)
    return max(0.25, min(2.0, value))


def _scaled_repeats(base: int, multiplier: float) -> int:
    scaled = int(round(base * multiplier))
    return max(1, scaled)


def _get_initial_stride(default: int = 2) -> int:
    """统一控制首层 stride，默认 2，便于快速降低空间尺寸。"""
    value = _get_env_int("PROXYZK_PROXY_INIT_STRIDE", default)
    return 1 if value <= 1 else 2


def _scaled_channels(base: int, multiplier: float, min_channels: int = 8, align: int = 2) -> int:
    scaled = int(base * multiplier)
    scaled = max(min_channels, scaled)
    if align > 1:
        scaled = max(align, (scaled // align) * align)
    return scaled


# ===================================================================
# Part 1: 经典模型 (保留定义以供参考)
# ===================================================================

class LeNet5(nn.Module):
    """LeNet5 不包含 BatchNorm，无需修改"""

    def __init__(self, in_channel, n_class):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc_shape = 16 * 4 * 4  # 假设输入是 28x28
        self.fc1 = nn.Linear(self.fc_shape, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, n_class)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class MLP(nn.Module):
    """MLP 不包含 BatchNorm，无需修改"""

    def __init__(self, n_class):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(784, 200)  # 假设输入是 28x28
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, n_class)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x


class HeartMLP(nn.Module):
    """Fed-Heart-Disease 专用的轻量 MLP（输入 13 维特征）。

    约定输入 shape 为 (N, 1, 1, 13) 或 (N, 13)；forward 内统一 flatten。
    """

    def __init__(self, n_class: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(13, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, n_class)
        # 使用独立 ReLU，避免导出/见证阶段按层名绑定时发生重名歧义
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        # 避免在 tracing/fx 中使用基于张量形状的 Python 控制流。
        # 统一裁剪到前 13 维，兼容 (N, 1, 1, 13) / (N, 13) 输入。
        x = x[:, :13]
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x


class HeartMLPWide(nn.Module):
    """Maternal/heart tabular task 的较大版 MLP（输入 13 维）。

    仍只使用 Linear + ReLU，保持对当前 witness / proof 流水线友好。
    """

    def __init__(self, n_class: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(13, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, n_class)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = x[:, :13]
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.relu3(self.fc3(x))
        x = self.fc4(x)
        return x


# ===================================================================
# Part 1.5: 其他原始CNN模型（已修复）
# ===================================================================

class CNN1(nn.Module):

    def __init__(self, in_channel, n_class):
        super(CNN1, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 6, 3)
        self.conv2 = nn.Conv2d(6, 16, 3)
        # reshape for both MNIST and CIFAR based on # of channels
        self.fc_shape = 16 * int(4.5 + in_channel * 0.5) * int(4.5 + in_channel * 0.5)
        self.fc1 = nn.Linear(self.fc_shape, 64)
        self.fc2 = nn.Linear(64, n_class)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.pool(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x


class CNN2(nn.Module):
    """
    修复后的 CNN2 - 使用自适应池化
    ✅ 修复：去除错误的 fc_shape 计算公式
    """

    def __init__(self, in_channel, n_class):
        super(CNN2, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, 128, 3, padding=1)
        self.conv2 = nn.Conv2d(128, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # ✅ 使用自适应池化到固定大小
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(128 * 4 * 4, n_class)

        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.pool(self.relu2(self.conv2(x)))
        # ✅ 自适应池化
        x = self.adaptive_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


# ===================================================================
# Part 2: 核心构建模块
# ===================================================================

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                                   padding=1, groups=in_channels, bias=False)
        self.gn1 = norm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1,
                                   padding=0, bias=False)
        self.gn2 = norm2d(out_channels)
        self.act1 = nn.ReLU()
        self.act2 = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.act1(self.gn1(x))
        x = self.pointwise(x)
        x = self.act2(self.gn2(x))
        return x


def channel_shuffle(x, groups):
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x


class ShuffleNetV2_Block(nn.Module):
    def __init__(self, inp, oup, stride):
        super(ShuffleNetV2_Block, self).__init__()
        if not (1 <= stride <= 3):
            raise ValueError('illegal stride value')
        self.stride = stride
        branch_features = oup // 2
        assert (self.stride != 1) or (inp == branch_features << 1)
        if self.stride > 1:
            self.branch1 = nn.Sequential(
                nn.Conv2d(inp, inp, kernel_size=3, stride=self.stride, padding=1, groups=inp, bias=False),
                norm2d(inp),
                nn.Conv2d(inp, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                norm2d(branch_features),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential()
        self.branch2 = nn.Sequential(
            nn.Conv2d(inp if (self.stride > 1) else branch_features,
                      branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            norm2d(branch_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_features, branch_features, kernel_size=3, stride=self.stride, padding=1,
                      groups=branch_features, bias=False),
            norm2d(branch_features),
            nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            norm2d(branch_features),
            nn.ReLU(inplace=True),
        )
        self.concat = ConcatLayer(dim=1)
        self.split_first = ChannelSplitTake(chunks=2, index=0, dim=1)
        self.split_second = ChannelSplitTake(chunks=2, index=1, dim=1)
        self.shuffle = ChannelShuffleLayer(groups=2)

    def forward(self, x):
        if self.stride == 1:
            x1 = self.split_first(x)
            x2 = self.split_second(x)
            out = self.concat(x1, self.branch2(x2))
        else:
            out = self.concat(self.branch1(x), self.branch2(x))
        out = self.shuffle(out)
        return out


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(norm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            norm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            norm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = norm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = norm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                norm2d(planes)
            )
        self.relu1 = nn.ReLU()
        self.relu_out = nn.ReLU()

    def forward(self, x):
        out = self.relu1(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu_out(out)
        return out


class Bottleneck(nn.Module):
    """ResNet Bottleneck Block - 用于 ResNet50/101/152"""
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.gn1 = norm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn2 = norm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.gn3 = norm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                norm2d(self.expansion * planes)
            )
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu_out = nn.ReLU()

    def forward(self, x):
        out = self.relu1(self.gn1(self.conv1(x)))
        out = self.relu2(self.gn2(self.conv2(out)))
        out = self.gn3(self.conv3(out))
        out += self.shortcut(x)
        out = self.relu_out(out)
        return out


class _DenseLayer(nn.Module):
    def __init__(self, num_input_features, growth_rate, bn_size):
        super(_DenseLayer, self).__init__()
        self.gn1 = norm2d(num_input_features)
        self.conv1 = nn.Conv2d(num_input_features, bn_size * growth_rate, kernel_size=1, stride=1, bias=False)
        self.gn2 = norm2d(bn_size * growth_rate)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)
        self.concat = ConcatLayer(dim=1)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, prev_features):
        merged = self.concat(*prev_features)
        new_features = self.conv1(self.relu1(self.gn1(merged)))
        new_features = self.conv2(self.relu2(self.gn2(new_features)))
        return new_features


class _DenseBlock(nn.Module):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate):
        super(_DenseBlock, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = _DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size)
            self.layers.append(layer)
        self.concat = ConcatLayer(dim=1)

    def forward(self, init_features):
        features = [init_features]
        for layer in self.layers:
            new_features = layer(features)
            features.append(new_features)
        return self.concat(*features)


class _Transition(nn.Module):
    def __init__(self, num_input_features, num_output_features):
        super(_Transition, self).__init__()
        self.gn = norm2d(num_input_features)
        self.conv = nn.Conv2d(num_input_features, num_output_features, kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.conv(self.relu(self.gn(x))))
        return x


# ===================================================================
# Part 3: 轻量级模型 (Lite & Micro)
# ===================================================================

class MobileNetV1_Lite(nn.Module):
    def __init__(self, in_channels, n_class):
        super(MobileNetV1_Lite, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(16, width_mult)
        c2 = _scaled_channels(32, width_mult)
        c3 = _scaled_channels(64, width_mult)
        c4 = _scaled_channels(128, width_mult)
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = norm2d(c1)
        self.layers = nn.Sequential(
            DepthwiseSeparableConv(c1, c2, stride=2),
            DepthwiseSeparableConv(c2, c3, stride=2),
            DepthwiseSeparableConv(c3, c4, stride=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c4, n_class)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.relu(self.gn1(self.conv1(x)))
        x = self.layers(x)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


class ShuffleNetV2_Lite(nn.Module):
    """更小的 ShuffleNetV2 代理网络，可通过环境变量调节宽度/重复次数。

    环境变量:
        PROXYZK_PROXY_WIDTH_MULT   控制通道缩放 (默认 0.5，对应原版一半宽度)
        PROXYZK_PROXY_STAGE_REPEATS 控制每个 stage 的额外重复次数 (默认 1)
    """

    def __init__(self, in_channels, n_class, width_mult: Optional[float] = None, stage_repeats: Optional[int] = None):
        super(ShuffleNetV2_Lite, self).__init__()
        width_mult = _get_proxy_width_multiplier() if width_mult is None else width_mult
        stage_repeats = _get_proxy_stage_repeats() if stage_repeats is None else max(1, stage_repeats)

        stem_out = _scaled_channels(16, width_mult)
        stage2_c1 = _scaled_channels(32, width_mult)
        stage2_c2 = _scaled_channels(48, width_mult)
        final_c = _scaled_channels(64, width_mult)

        self.conv1 = nn.Conv2d(in_channels, stem_out, 3, stride=2, padding=1, bias=False)
        self.gn1 = norm2d(stem_out)
        self.relu = nn.ReLU(inplace=True)

        stage_blocks = []
        stage_blocks.extend(self._make_stage(stem_out, stage2_c1, stride=2, repeats=stage_repeats))
        stage_blocks.extend(self._make_stage(stage2_c1, stage2_c2, stride=2, repeats=stage_repeats))
        self.stage2 = nn.Sequential(*stage_blocks)

        self.conv_last = nn.Conv2d(stage2_c2, final_c, 1, 1, 0, bias=False)
        self.gn_last = norm2d(final_c)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(final_c, n_class)

    @staticmethod
    def _make_stage(inp_channels: int, out_channels: int, stride: int, repeats: int):
        blocks = [ShuffleNetV2_Block(inp_channels, out_channels, stride=stride)]
        for _ in range(max(0, repeats - 1)):
            blocks.append(ShuffleNetV2_Block(out_channels, out_channels, stride=1))
        return blocks

    def forward(self, x):
        x = self.relu(self.gn1(self.conv1(x)))
        x = self.stage2(x)
        x = self.relu(self.gn_last(self.conv_last(x)))
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class Xception_Lite(nn.Module):
    def __init__(self, in_channels, n_class):
        super(Xception_Lite, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(16, width_mult)
        c2 = _scaled_channels(32, width_mult)
        c3 = _scaled_channels(64, width_mult)
        c4 = _scaled_channels(128, width_mult)
        self.conv1 = nn.Conv2d(in_channels, c1, 3, 2, 1, bias=False)
        self.gn1 = norm2d(c1)
        self.block1 = DepthwiseSeparableConv(c1, c2)
        self.block2 = DepthwiseSeparableConv(c2, c3, stride=2)
        self.block3 = DepthwiseSeparableConv(c3, c4, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c4, n_class)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.relu(self.gn1(self.conv1(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


class ResNet18_Micro(nn.Module):
    def __init__(self, in_channels, n_class):
        super(ResNet18_Micro, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        stage_channels = [
            _scaled_channels(8, width_mult, min_channels=8),
            _scaled_channels(16, width_mult, min_channels=8),
            _scaled_channels(32, width_mult, min_channels=16),
        ]
        self.in_planes = stage_channels[0]
        self.conv1 = nn.Conv2d(
            in_channels,
            stage_channels[0],
            kernel_size=3,
            stride=_get_initial_stride(2),
            padding=1,
            bias=False,
        )
        self.gn1 = norm2d(stage_channels[0])
        self.layer1 = self._make_layer(stage_channels[0], _scaled_repeats(2, depth_mult), stride=1)
        self.layer2 = self._make_layer(stage_channels[1], _scaled_repeats(2, depth_mult), stride=2)
        self.layer3 = self._make_layer(stage_channels[2], _scaled_repeats(2, depth_mult), stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(stage_channels[-1], n_class)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten(1)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.gn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = self.flatten(out)
        out = self.linear(out)
        return out


class DenseNet_Micro(nn.Module):
    def __init__(self, in_channels, n_class, growth_rate=8, block_config=(3, 3, 3), bn_size=4):
        super(DenseNet_Micro, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        growth_rate = max(4, int(growth_rate * width_mult))
        num_init_features = _scaled_channels(2 * growth_rate, width_mult, min_channels=8)
        self.features = nn.Sequential(OrderedDict([
            ('conv0', nn.Conv2d(in_channels, num_init_features, kernel_size=3, stride=2, padding=1, bias=False)),
        ]))
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            scaled_layers = _scaled_repeats(num_layers, depth_mult)
            block = _DenseBlock(num_layers=scaled_layers, num_input_features=num_features,
                                bn_size=bn_size, growth_rate=growth_rate)
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + scaled_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _Transition(num_input_features=num_features, num_output_features=num_features // 2)
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = num_features // 2
        self.features.add_module('norm_final', norm2d(num_features))
        self.classifier = nn.Linear(num_features, n_class)
        self.final_relu = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)
        self.final_relu = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        features = self.features(x)
        out = self.final_relu(features)
        out = self.global_pool(out)
        out = self.flatten(out)
        out = self.classifier(out)
        return out


# ===================================================================
# Part 4: ZK 友好模型（推荐使用）
# ===================================================================

class ZKFriendlyCNN(nn.Module):
    """
    针对 EZKL 优化的超轻量 CNN
    ⚡⚡⚡⚡⚡ 最快的证明时间
    推荐用作代理模型
    """

    def __init__(self, in_channels, n_class):
        super(ZKFriendlyCNN, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(16, width_mult)
        c2 = _scaled_channels(32, width_mult)
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = norm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn2 = norm2d(c2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c2, n_class)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, x):
        x = self.relu1(self.gn1(self.conv1(x)))
        x = self.relu2(self.gn2(self.conv2(x)))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class UltraLightCNN(nn.Module):
    """
    极简版本 - 最快的证明时间
    ⚡⚡⚡⚡⚡ 适用于快速测试
    """

    def __init__(self, in_channels, n_class):
        super(UltraLightCNN, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(16, width_mult)
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=5, stride=2, padding=2, bias=False)
        self.gn1 = norm2d(c1)
        self.avgpool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Linear(c1 * 4 * 4, n_class)
        self.relu1 = nn.ReLU()

    def forward(self, x):
        x = self.relu1(self.gn1(self.conv1(x)))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class EnhancedZKFriendlyCNN(nn.Module):
    """
    在保持 EZKL 友好的前提下，提升准确率
    ⚡⚡⚡⚡ 平衡准确率和证明速度
    """

    def __init__(self, in_channels, n_class, dropout=0.3):
        super(EnhancedZKFriendlyCNN, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(32, width_mult)
        c2 = _scaled_channels(64, width_mult)
        c3 = _scaled_channels(128, width_mult)
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = norm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn2 = norm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn3 = norm2d(c3)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c3, n_class)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()

    def forward(self, x):
        x = self.relu1(self.gn1(self.conv1(x)))
        x = self.relu2(self.gn2(self.conv2(x)))
        x = self.relu3(self.gn3(self.conv3(x)))
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


class TinyResNet(nn.Module):
    """
    微型残差网络
    ⚡⚡⚡ 平衡准确率和速度
    """

    def __init__(self, in_channels, n_class):
        super(TinyResNet, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(16, width_mult)
        c2 = _scaled_channels(32, width_mult)
        self.conv1 = nn.Conv2d(in_channels, c1, 3, stride=2, padding=1, bias=False)
        self.gn1 = norm2d(c1)
        self.block = BasicBlock(c1, c2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c2, n_class)
        self.relu1 = nn.ReLU()

    def forward(self, x):
        x = self.relu1(self.gn1(self.conv1(x)))
        x = self.block(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class ImprovedTinyResNet(nn.Module):
    """
    改进的微型 ResNet
    ⚡⚡⚡ 更高准确率，仍然保持 EZKL 友好
    推荐用作私有模型
    """

    def __init__(self, in_channels, n_class):
        super(ImprovedTinyResNet, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        stage_channels = [
            _scaled_channels(32, width_mult, min_channels=16),
            _scaled_channels(64, width_mult, min_channels=32),
            _scaled_channels(128, width_mult, min_channels=32),
        ]
        self.in_planes = stage_channels[0]
        self.conv1 = nn.Conv2d(in_channels, stage_channels[0], 3, stride=_get_initial_stride(2), padding=1, bias=False)
        self.gn1 = norm2d(stage_channels[0])
        self.relu1 = nn.ReLU()
        self.layer1 = self._make_layer(stage_channels[0], _scaled_repeats(1, depth_mult), stride=1)
        self.layer2 = self._make_layer(stage_channels[1], _scaled_repeats(1, depth_mult), stride=2)
        self.layer3 = self._make_layer(stage_channels[2], _scaled_repeats(1, depth_mult), stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(stage_channels[-1], n_class)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu1(self.gn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class EffNetMicro(nn.Module):
    """
    受MobileNet启发的超高效微型网络
    ⚡⚡⚡ 轻量高效
    """

    def __init__(self, in_channels, n_class):
        super(EffNetMicro, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        c1 = _scaled_channels(16, width_mult)
        c2 = _scaled_channels(24, width_mult)
        c3 = _scaled_channels(48, width_mult)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
            norm2d(c1),
            nn.ReLU(inplace=True)
        )
        self.blocks = nn.Sequential(
            DepthwiseSeparableConv(c1, c2, stride=2),
            DepthwiseSeparableConv(c2, c3, stride=2)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c3, n_class)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ===================================================================
# ===================================================================
# Part 4.5: 中等参数量模型 (1M-5M，适合32GB内存)
# ===================================================================

class ResNet18(nn.Module):
    """
    ResNet-18 - 标准残差网络
    参数量: ~11M, 平衡性能与内存
    """

    def __init__(self, in_channels, n_class):
        super(ResNet18, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        stage_channels = [
            _scaled_channels(64, width_mult, min_channels=32, align=8),
            _scaled_channels(128, width_mult, min_channels=32, align=8),
            _scaled_channels(256, width_mult, min_channels=32, align=8),
            _scaled_channels(512, width_mult, min_channels=64, align=8),
        ]
        self.in_planes = stage_channels[0]

        self.conv1 = nn.Conv2d(in_channels, stage_channels[0], kernel_size=3, stride=_get_initial_stride(2), padding=1, bias=False)
        self.gn1 = norm2d(stage_channels[0])

        self.layer1 = self._make_layer(BasicBlock, stage_channels[0], _scaled_repeats(2, depth_mult), stride=1)
        self.layer2 = self._make_layer(BasicBlock, stage_channels[1], _scaled_repeats(2, depth_mult), stride=2)
        self.layer3 = self._make_layer(BasicBlock, stage_channels[2], _scaled_repeats(2, depth_mult), stride=2)
        self.layer4 = self._make_layer(BasicBlock, stage_channels[3], _scaled_repeats(2, depth_mult), stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage_channels[-1], n_class)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten(1)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten(1)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.gn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


class MobileNetV2_Small(nn.Module):
    """
    MobileNetV2 缩小版 - 轻量高效
    参数量: ~1.5M, 移动端优化
    """

    def __init__(self, in_channels, n_class, width_mult=0.75):
        super(MobileNetV2_Small, self).__init__()
        block = InvertedResidual
        width_mult = max(0.25, width_mult * _get_proxy_width_multiplier())
        depth_mult = _get_proxy_depth_multiplier()
        input_channel = _scaled_channels(32, width_mult, min_channels=16, align=4)
        last_channel = _scaled_channels(960, width_mult, min_channels=64, align=8)

        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 2, 2],
            [6, 64, 2, 2],
            [6, 96, 2, 1],
        ]

        self.last_channel = last_channel

        features = [nn.Sequential(
            nn.Conv2d(in_channels, input_channel, 3, _get_initial_stride(2), 1, bias=False),
            norm2d(input_channel),
            nn.ReLU6(inplace=True)
        )]

        for t, c, n, s in inverted_residual_setting:
            output_channel = _scaled_channels(c, width_mult, min_channels=16, align=4)
            repeats = _scaled_repeats(n, depth_mult)
            for i in range(repeats):
                stride = s if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel

        features.append(nn.Sequential(
            nn.Conv2d(input_channel, self.last_channel, 1, 1, 0, bias=False),
            norm2d(self.last_channel),
            nn.ReLU6(inplace=True)
        ))

        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, n_class),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


class EfficientNet_Lite(nn.Module):
    """
    EfficientNet Lite - 高效卷积网络
    参数量: ~3M, 准确率高
    """

    def __init__(self, in_channels, n_class):
        super(EfficientNet_Lite, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        stem_channels = _scaled_channels(32, width_mult, min_channels=16, align=4)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, 3, stride=_get_initial_stride(2), padding=1, bias=False),
            norm2d(stem_channels),
            nn.ReLU(inplace=True)
        )

        stage_config = [
            (16, 1, 1, 1),
            (24, 2, 6, 2),
            (40, 2, 6, 2),
            (80, 2, 6, 3),
            (112, 1, 6, 2),
            (192, 2, 6, 2),
        ]
        blocks = []
        current_channels = stem_channels
        for out_base, stride, expand_ratio, repeats in stage_config:
            out_channels = _scaled_channels(out_base, width_mult, min_channels=16, align=4)
            scaled_repeats = _scaled_repeats(repeats, depth_mult)
            for i in range(scaled_repeats):
                stride_val = stride if i == 0 else 1
                blocks.append(InvertedResidual(current_channels, out_channels, stride_val, expand_ratio))
                current_channels = out_channels
        self.blocks = nn.Sequential(*blocks)

        head_channels = _scaled_channels(960, width_mult, min_channels=64, align=8)
        self.head = nn.Sequential(
            nn.Conv2d(current_channels, head_channels, 1, bias=False),
            norm2d(head_channels),
            nn.ReLU(inplace=True)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(head_channels, n_class)
        )
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


class DenseNet_Small(nn.Module):
    """
    DenseNet Small - 密集连接网络
    参数量: ~2M, 参数效率高
    """

    def __init__(self, in_channels, n_class, growth_rate=16, block_config=(4, 8, 12, 8)):
        super(DenseNet_Small, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        growth_rate = max(8, int(growth_rate * width_mult))
        num_init_features = _scaled_channels(32, width_mult, min_channels=16, align=4)

        self.features = nn.Sequential(OrderedDict([
            ('conv0', nn.Conv2d(in_channels, num_init_features, kernel_size=3, stride=_get_initial_stride(2), padding=1, bias=False)),
            ('norm0', norm2d(num_init_features)),
            ('relu0', nn.ReLU(inplace=True)),
        ]))

        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            scaled_layers = _scaled_repeats(num_layers, depth_mult)
            block = _DenseBlock(num_layers=scaled_layers, num_input_features=num_features,
                                bn_size=4, growth_rate=growth_rate)
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + scaled_layers * growth_rate

            if i != len(block_config) - 1:
                trans = _Transition(num_input_features=num_features,
                                    num_output_features=num_features // 2)
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = num_features // 2

        self.features.add_module('norm_final', norm2d(num_features))
        self.classifier = nn.Linear(num_features, n_class)
        self.final_relu = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)

    def forward(self, x):
        features = self.features(x)
        out = self.final_relu(features)
        out = self.global_pool(out)
        out = self.flatten(out)
        out = self.classifier(out)
        return out


class ResNet_Medium(nn.Module):
    """
    ResNet Medium - 中等深度残差网络
    参数量: ~5M, 层数介于ResNet18和34之间
    """

    def __init__(self, in_channels, n_class):
        super(ResNet_Medium, self).__init__()
        width_mult = _get_proxy_width_multiplier()
        depth_mult = _get_proxy_depth_multiplier()
        stage_channels = [
            _scaled_channels(64, width_mult, min_channels=32, align=8),
            _scaled_channels(128, width_mult, min_channels=32, align=8),
            _scaled_channels(256, width_mult, min_channels=32, align=8),
            _scaled_channels(512, width_mult, min_channels=64, align=8),
        ]
        base_blocks = [2, 3, 3, 2]

        self.in_planes = stage_channels[0]

        self.conv1 = nn.Conv2d(in_channels, stage_channels[0], kernel_size=3, stride=_get_initial_stride(2), padding=1, bias=False)
        self.gn1 = norm2d(stage_channels[0])

        self.layer1 = self._make_layer(BasicBlock, stage_channels[0], _scaled_repeats(base_blocks[0], depth_mult), stride=1)
        self.layer2 = self._make_layer(BasicBlock, stage_channels[1], _scaled_repeats(base_blocks[1], depth_mult), stride=2)
        self.layer3 = self._make_layer(BasicBlock, stage_channels[2], _scaled_repeats(base_blocks[2], depth_mult), stride=2)
        self.layer4 = self._make_layer(BasicBlock, stage_channels[3], _scaled_repeats(base_blocks[3], depth_mult), stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage_channels[-1], n_class)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.gn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


# Part 5: 工具函数 - 模型兼容性
# ===================================================================

def make_model_compatible(model):
    """将现有模型转换为 Opacus 兼容版本"""
    try:
        from opacus.validators import ModuleValidator
        fixed_model = ModuleValidator.fix(model)
        return fixed_model
    except ImportError:
        print("Opacus is not installed. Please install it with 'pip install opacus'")
        return model


def replace_batchnorm_manual(module):
    """手动递归替换模型中的所有 BatchNorm 层为 InstanceNorm（推理证明更友好）。"""
    for name, child in module.named_children():
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            num_features = child.num_features
            if isinstance(child, nn.BatchNorm1d):
                setattr(
                    module,
                    name,
                    nn.InstanceNorm1d(num_features, affine=True, track_running_stats=False),
                )
            elif isinstance(child, nn.BatchNorm2d):
                setattr(
                    module,
                    name,
                    nn.InstanceNorm2d(num_features, affine=True, track_running_stats=False),
                )
            elif isinstance(child, nn.BatchNorm3d):
                setattr(
                    module,
                    name,
                    nn.InstanceNorm3d(num_features, affine=True, track_running_stats=False),
                )
        else:
            replace_batchnorm_manual(child)
    return module
