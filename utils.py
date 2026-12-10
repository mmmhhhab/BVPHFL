import sys
import logging
import numpy as np
import torch
import torchvision
import os
import gc
import json
import pandas as pd
from sklearn.model_selection import train_test_split
try:
    from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
except Exception:
    confusion_matrix = None
    f1_score = None
    recall_score = None
    roc_auc_score = None
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image

# CIFAR10 规范化参数（全局变量，避免重新计算）
CIFAR10_TRAIN_MEAN = np.array((0.4914, 0.4822, 0.4465))[None, :, None, None].astype(np.float32)
CIFAR10_TRAIN_STD = np.array((0.2470, 0.2435, 0.2616))[None, :, None, None].astype(np.float32)

# CIFAR100 规范化参数
CIFAR100_TRAIN_MEAN = np.array((0.5071, 0.4865, 0.4409))[None, :, None, None].astype(np.float32)
CIFAR100_TRAIN_STD = np.array((0.2673, 0.2564, 0.2762))[None, :, None, None].astype(np.float32)


_AUTO_CLASS_BALANCE_DATASETS = {
    "fed_ctu_uhb_ctg_8c",
    "fed_wesad_female_3c",
    "fed_ppg_dalia_female_8c",
    "fed_maternal_health_4c",
}


def _needs_class_balanced_training(dataset: str, mode: str = "auto") -> bool:
    key = str(dataset or "").strip().lower()
    mode = str(mode or "auto").strip().lower()
    if mode in {"off", "none", "0", "false"}:
        return False
    if mode in {"oversample", "weighted_loss", "both"}:
        return True
    return key in _AUTO_CLASS_BALANCE_DATASETS


def _class_balance_power(dataset: str, fallback: float = 0.5) -> float:
    key = str(dataset or "").strip().lower()
    env_map = {
        "fed_ctu_uhb_ctg_8c": os.environ.get("CLASS_BALANCE_POWER_CTU"),
        "fed_wesad_female_3c": os.environ.get("CLASS_BALANCE_POWER_WESAD"),
        "fed_ppg_dalia_female_8c": os.environ.get("CLASS_BALANCE_POWER_PPG"),
        "fed_maternal_health_4c": os.environ.get("CLASS_BALANCE_POWER_MATERNAL"),
    }
    if key in env_map and env_map[key]:
        try:
            return float(env_map[key])
        except Exception:
            pass
    return float(fallback)


def get_logger(filename):
    """
    初始化并返回日志记录器。
    清除现有的处理程序，以防止多次运行时输出重复日志。
    """
    logger = logging.getLogger()
    if logger.hasHandlers():
        logger.handlers.clear()

    log_formatter = logging.Formatter(
        fmt='%(asctime)s [%(levelname)-5.5s] %(message)s',
        datefmt='%Y-%b-%d %H:%M'
    )
    logger.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(filename, mode='w')
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    std_handler = logging.StreamHandler(sys.stdout)
    std_handler.setFormatter(log_formatter)
    logger.addHandler(std_handler)
    return logger


def load_ham10000_data_optimized(csv_file, img_dir, args):
    """
    优化的HAM10000数据加载，直接返回numpy数组以减少内存使用
    """
    print(f"Loading HAM10000 from: {csv_file}")

    # 读取CSV文件
    df = pd.read_csv(csv_file)
    total_samples = len(df)
    print(f"Total samples in dataset: {total_samples}")

    # 计算需要的样本数
    needed_train = args.n_clients * args.n_client_data
    needed_total = int(needed_train * 1.25)  # 留25%作为测试集

    # 如果数据集太大，进行采样
    if total_samples > needed_total:
        print(f"Sampling {needed_total} from {total_samples} samples to save memory")
        df = df.sample(n=needed_total, random_state=42)

    # 分割训练集和测试集的索引
    train_idx, test_idx = train_test_split(
        range(len(df)),
        test_size=0.2,
        random_state=42
    )

    n_train = len(train_idx)
    n_test = len(test_idx)
    print(f"Will load {n_train} training and {n_test} test samples")

    # 预分配数组（使用float32）
    train_X = np.zeros((n_train, 3, 128, 128), dtype=np.float32)
    train_y = np.zeros(n_train, dtype=np.int64)
    test_X = np.zeros((n_test, 3, 128, 128), dtype=np.float32)
    test_y = np.zeros(n_test, dtype=np.int64)

    # ImageNet标准化参数
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    # 加载训练数据
    print("Loading training data...")
    for i, idx in enumerate(train_idx):
        if i % 100 == 0:
            gc.collect()  # 定期清理内存
            if i > 0 and i % 500 == 0:
                print(f"  Progress: {i}/{n_train}")

        row = df.iloc[idx]

        # 获取图像路径
        img_name = str(row['image']) if 'image' in df.columns else str(row.iloc[0])
        img_path = os.path.join(img_dir, img_name)

        # 添加扩展名
        if not os.path.exists(img_path) and not img_path.endswith('.jpg'):
            img_path = img_path + '.jpg'

        try:
            # 加载图像
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # 调整大小
            img = img.resize((128, 128), Image.LANCZOS)

            # 转换为numpy数组
            img_array = np.array(img, dtype=np.float32) / 255.0

            # 转换为CHW格式
            img_array = img_array.transpose(2, 0, 1)

            # 存储
            train_X[i] = img_array
            train_y[i] = int(row['label']) if 'label' in df.columns else int(row.iloc[1])

        except Exception as e:
            print(f"Warning: Could not load {img_path}: {e}")
            # 使用随机数据填充
            train_X[i] = np.random.rand(3, 128, 128).astype(np.float32)
            train_y[i] = 0

    # 加载测试数据
    print("Loading test data...")
    for i, idx in enumerate(test_idx):
        if i % 100 == 0:
            gc.collect()

        row = df.iloc[idx]

        img_name = str(row['image']) if 'image' in df.columns else str(row.iloc[0])
        img_path = os.path.join(img_dir, img_name)

        if not os.path.exists(img_path) and not img_path.endswith('.jpg'):
            img_path = img_path + '.jpg'

        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')

            img = img.resize((128, 128), Image.LANCZOS)
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = img_array.transpose(2, 0, 1)

            test_X[i] = img_array
            test_y[i] = int(row['label']) if 'label' in df.columns else int(row.iloc[1])

        except Exception as e:
            print(f"Warning: Could not load {img_path}: {e}")
            test_X[i] = np.random.rand(3, 128, 128).astype(np.float32)
            test_y[i] = 0

    # 应用标准化
    train_X = (train_X - mean) / std
    test_X = (test_X - mean) / std

    print(f"Data loading complete: train={train_X.shape}, test={test_X.shape}")

    # 最终内存清理
    gc.collect()

    return train_X, train_y, test_X, test_y


def get_data(args):
    """
    加载和预处理数据集（在 CPU 上）。
    通过使用 float32 来优化内存效率，并在 CPU 端进行转换。
    """
    if args.dataset in ['mnist', 'fashion-mnist']:
        data_file = f"{args.data_path}/{args.dataset}.npz"
        dataset = np.load(data_file)
        train_X = dataset['x_train'].astype(np.float32)
        test_X = dataset['x_test'].astype(np.float32)
        train_y = dataset['y_train'].astype(np.int64)
        test_y = dataset['y_test'].astype(np.int64)

        if train_X.ndim == 3:
            train_X = np.expand_dims(train_X, 1)
            test_X = np.expand_dims(test_X, 1)
        elif train_X.ndim == 4 and train_X.shape[1] != 1:
            train_X = train_X.transpose(0, 3, 1, 2)
            test_X = test_X.transpose(0, 3, 1, 2)

    elif args.dataset == 'cifar10' or args.dataset == 'cifar100':
        if args.dataset == 'cifar100':
            mean = CIFAR100_TRAIN_MEAN[0, :, 0, 0]
            std = CIFAR100_TRAIN_STD[0, :, 0, 0]
        else:
            mean = CIFAR10_TRAIN_MEAN[0, :, 0, 0]
            std = CIFAR10_TRAIN_STD[0, :, 0, 0]

        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=mean, std=std)
        ])
        dataset_class = torchvision.datasets.CIFAR100 if args.dataset == 'cifar100' else torchvision.datasets.CIFAR10

        trainset = dataset_class(
            root=f"{args.data_path}/{args.dataset}/",
            train=True,
            download=True,
            transform=transform
        )
        testset = dataset_class(
            root=f"{args.data_path}/{args.dataset}/",
            train=False,
            download=True,
            transform=transform
        )

        # ✅ 内存优化：分批加载，避免一次性加载所有数据
        print(f"Loading {args.dataset} dataset (memory-optimized)...")

        # 训练集
        train_X_list = []
        train_y_list = []
        for i, (x, y) in enumerate(trainset):
            train_X_list.append(x.cpu().numpy())
            train_y_list.append(y)
            if (i + 1) % 5000 == 0:
                gc.collect()  # 定期清理
                print(f"  Loaded {i + 1}/{len(trainset)} training samples")

        train_X = np.stack(train_X_list, axis=0).astype(np.float32)
        train_y = np.array(train_y_list, dtype=np.int64)
        del train_X_list, train_y_list
        gc.collect()

        # 测试集
        test_X_list = []
        test_y_list = []
        for i, (x, y) in enumerate(testset):
            test_X_list.append(x.cpu().numpy())
            test_y_list.append(y)
            if (i + 1) % 2000 == 0:
                gc.collect()

        test_X = np.stack(test_X_list, axis=0).astype(np.float32)
        test_y = np.array(test_y_list, dtype=np.int64)
        del test_X_list, test_y_list
        gc.collect()

        print(f"Dataset loaded: train={train_X.shape}, test={test_X.shape}")

    elif args.dataset == 'ham10000':
        # 定义数据路径
        csv_file = os.path.join(args.data_path, 'HAM10000', 'HAM10000_metadata.csv')
        img_dir = os.path.join(args.data_path, 'HAM10000', 'images')

        # 尝试多个可能的路径
        possible_paths = [
            (csv_file, img_dir),
            ('./datasets/HAM10000_metadata.csv', './datasets/HAM10000/'),
            ('./datasets/HAM10000/HAM10000_metadata.csv', './datasets/HAM10000/images/'),
            ('./datasets/HAM10000/HAM10000_metadata.csv', './datasets/HAM10000/'),
        ]

        csv_found = False
        for csv_path, img_path in possible_paths:
            if os.path.exists(csv_path):
                csv_file = csv_path
                img_dir = img_path
                csv_found = True
                break

        if not csv_found:
            raise FileNotFoundError(
                f"HAM10000 dataset not found. Tried paths:\n" +
                "\n".join([f"  {p[0]}" for p in possible_paths]) +
                f"\nPlease download from: https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000"
            )

        # 如果图像目录不存在，尝试寻找
        if not os.path.exists(img_dir):
            # 尝试在CSV文件同目录下找
            base_dir = os.path.dirname(csv_file)
            for possible_img_dir in ['images', 'HAM10000_images', 'HAM10000', '']:
                test_dir = os.path.join(base_dir, possible_img_dir)
                if os.path.exists(test_dir):
                    # 检查是否有jpg文件
                    files = os.listdir(test_dir)
                    if any(f.endswith('.jpg') for f in files):
                        img_dir = test_dir
                        break

        if not os.path.exists(img_dir):
            print(f"Warning: Image directory not found at: {img_dir}")
            print("Will attempt to load images anyway...")

        # 使用优化的加载函数
        train_X, train_y, test_X, test_y = load_ham10000_data_optimized(csv_file, img_dir, args)

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # 验证数据维度
    assert train_X.ndim == 4, f"训练数据的维度不正确：预期为 4，实际为 {train_X.ndim}"
    assert test_X.ndim == 4, f"测试数据的维度不正确：预期为 4，实际为 {test_X.ndim}"

    print(f"Dataset loaded successfully: train shape={train_X.shape}, test shape={test_X.shape}")

    return train_X, train_y, test_X, test_y


def get_federated_client_data(args, rank: int):
    """
    读取预先切分好的联邦数据集（按中心/患者分组切 client）。

    期望目录结构：
      {args.data_path}/{args.dataset}/manifest.json
      {args.data_path}/{args.dataset}/clients/client_00000/train.npz
      {args.data_path}/{args.dataset}/global/test.npz

    返回：
      client_data = (train_X, train_y)
      test_data   = (test_X, test_y)  # 全局测试集
      meta        = manifest dict
    """
    dataset = str(getattr(args, "dataset", "")).strip()
    root = os.path.join(str(getattr(args, "data_path", "./datasets")), dataset)
    manifest_path = os.path.join(root, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Federated manifest not found: {manifest_path}\n"
            f"请先运行 scripts/federated_datasets 下的 prepare 脚本生成数据划分。"
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    n_clients = int(meta.get("n_clients", 0) or 0)
    if n_clients <= 0:
        raise ValueError(f"manifest.n_clients 非法: {n_clients}")
    if rank < 0 or rank >= n_clients:
        raise ValueError(f"rank={rank} 超出 manifest.n_clients={n_clients}")

    clients = meta.get("clients", [])
    if not isinstance(clients, list) or len(clients) != n_clients:
        raise ValueError(f"manifest.clients 长度不匹配: {len(clients)} vs n_clients={n_clients}")

    rec = clients[rank]
    train_rel = rec.get("train_npz")
    if not train_rel:
        raise ValueError(f"client[{rank}].train_npz 缺失")
    train_path = os.path.join(root, train_rel)
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"client train npz not found: {train_path}")
    train_npz = np.load(train_path, allow_pickle=False)
    train_X = train_npz["x"].astype(np.float32)
    train_y = train_npz["y"].astype(np.int64)

    test_rel = meta.get("global_test_npz") or os.path.join("global", "test.npz")
    test_path = os.path.join(root, test_rel)
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"global test npz not found: {test_path}")
    test_npz = np.load(test_path, allow_pickle=False)
    test_X = test_npz["x"].astype(np.float32)
    test_y = test_npz["y"].astype(np.int64)

    # 与现有训练管线对齐：都用 NCHW 4D
    assert train_X.ndim == 4, f"训练数据维度不正确：预期4，实际{train_X.ndim}"
    assert test_X.ndim == 4, f"测试数据维度不正确：预期4，实际{test_X.ndim}"

    return (train_X, train_y), (test_X, test_y), meta


def data_loader(
    dataset,
    inputs,
    targets,
    batch_size,
    is_train=True,
    class_balance_mode="auto",
    class_balance_power=0.5,
):
    """
    数据生成器，用于按批次加载数据。
    跳过归一化，因为已经在 get_data() 中进行了。
    在 CPU 上执行数据洗牌操作。
    """

    def no_norm(x):
        return x  # 归一化函数，这里不进行任何操作，因为归一化已经在 get_data 中完成

    norm_func = no_norm
    assert inputs.shape[0] == targets.shape[0], "输入和目标的数量不匹配"
    assert inputs.ndim == 4, f"输入数据的维度不正确：预期为 4，实际为 {inputs.ndim}"

    n_examples = inputs.shape[0]
    num_blocks = n_examples // batch_size
    remaining = n_examples % batch_size

    if is_train:
        if _needs_class_balanced_training(dataset, class_balance_mode) and str(class_balance_mode).lower() in {"auto", "oversample", "both"}:
            classes, counts = np.unique(targets, return_counts=True)
            if len(classes) > 1 and np.all(counts > 0):
                power = _class_balance_power(dataset, fallback=class_balance_power)
                class_weight = {int(c): (1.0 / float(cnt)) ** power for c, cnt in zip(classes, counts)}
                sample_weights = np.asarray([class_weight[int(t)] for t in targets], dtype=np.float64)
                sample_weights = sample_weights / sample_weights.sum()
                sampled_idx = np.random.choice(n_examples, size=n_examples, replace=True, p=sample_weights)
                inputs = inputs[sampled_idx]
                targets = targets[sampled_idx]
            else:
                shuffle_idx = np.random.permutation(n_examples)
                inputs = inputs[shuffle_idx]
                targets = targets[shuffle_idx]
        else:
            shuffle_idx = np.random.permutation(n_examples)
            inputs = inputs[shuffle_idx]
            targets = targets[shuffle_idx]

    for i in range(num_blocks):
        start = i * batch_size
        end = start + batch_size
        batch_x = inputs[start:end]
        batch_y = targets[start:end]
        yield (norm_func(batch_x), batch_y)

    if remaining > 0 and not is_train:
        batch_x = inputs[-remaining:]
        batch_y = targets[-remaining:]
        yield (norm_func(batch_x), batch_y)


def partition_data(train_X, train_y, args):
    """
    根据指定的分区方式，将训练数据分配给不同的客户端。
    """
    n_train = len(train_X)
    idx = np.arange(n_train)
    np.random.shuffle(idx)
    client_data_list = []

    if args.partition_type == 'class':
        avail_idx = np.arange(n_train)
        for client_i in range(args.n_clients):
            # 确保有足够的数据
            if len(avail_idx) < args.n_client_data:
                print(f"Warning: Not enough data for client {client_i}. "
                      f"Available: {len(avail_idx)}, Needed: {args.n_client_data}")
                # 使用所有剩余数据
                client_data = (train_X[avail_idx], train_y[avail_idx])
                client_data_list.append(client_data)
                break

            client_major_class = np.random.randint(args.n_class)
            avail_labels = train_y[avail_idx]

            # 获取主类和次类的索引
            major_mask = avail_labels == client_major_class
            major_indices = np.where(major_mask)[0]
            minor_indices = np.where(~major_mask)[0]

            # 计算需要的样本数
            n_major = int(args.n_client_data * args.major_percent)
            n_minor = args.n_client_data - n_major

            # 确保有足够的样本
            n_major = min(n_major, len(major_indices))
            n_minor = min(n_minor, len(minor_indices))

            # 如果主类样本不足，从次类补充
            if n_major < int(args.n_client_data * args.major_percent):
                n_minor = min(args.n_client_data - n_major, len(minor_indices))

            # 随机选择样本
            if n_major > 0:
                major_idx = np.random.choice(major_indices, n_major, replace=False)
            else:
                major_idx = np.array([], dtype=int)

            if n_minor > 0:
                minor_idx = np.random.choice(minor_indices, n_minor, replace=False)
            else:
                minor_idx = np.array([], dtype=int)

            # 合并索引
            client_data_idx = avail_idx[np.concatenate([major_idx, minor_idx])]
            np.random.shuffle(client_data_idx)

            client_data = (train_X[client_data_idx], train_y[client_data_idx])
            client_data_list.append(client_data)

            # 更新可用索引
            avail_idx = np.setdiff1d(avail_idx, client_data_idx)

    elif args.partition_type == 'iid':
        for i in range(args.n_clients):
            start = i * args.n_client_data
            end = min(start + args.n_client_data, n_train)
            client_data_idx = idx[start:end]
            client_data = (train_X[client_data_idx], train_y[client_data_idx])
            client_data_list.append(client_data)

    else:
        raise ValueError(f"Unknown partition type: {args.partition_type}")

    return client_data_list


def evaluate_model(model, data, args):
    """
    在给定数据上评估模型。

    ✅ 修复: 使用 argmax 代替 max(...)[1].squeeze()
    ✅ 内存优化: 添加显存清理
    """
    model.eval()
    x, y = data
    loader = data_loader(args.dataset, x, y, batch_size=64, is_train=False)
    acc = 0.0
    total = 0.0
    device = next(model.parameters()).device

    with torch.no_grad():
        for xt, yt in loader:
            xt = torch.tensor(xt, dtype=torch.float32, device=device)
            yt = torch.tensor(yt, dtype=torch.int64, device=device)
            pred = model(xt)
            # ✅ 修复: 使用 argmax
            pred_labels = torch.argmax(pred, dim=1)
            acc += (pred_labels == yt).sum().item()
            total += yt.size(0)

            # ✅ 内存优化: 立即释放张量
            del xt, yt, pred, pred_labels
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    return acc / total if total > 0 else 0.0


def evaluate_model_detailed(model, data, args):
    """
    评估更完整的分类指标，供论文补充实验使用。
    返回:
      accuracy / macro_f1 / auc / sensitivity / specificity
      以及数据集相关的风险类召回率（如 CTU low_pH recall、Maternal high_risk recall）
    """
    model.eval()
    x, y = data
    loader = data_loader(args.dataset, x, y, batch_size=64, is_train=False)
    device = next(model.parameters()).device

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for xt, yt in loader:
            xt = torch.tensor(xt, dtype=torch.float32, device=device)
            yt = torch.tensor(yt, dtype=torch.int64, device=device)
            logits = model(xt)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend(yt.detach().cpu().numpy().tolist())
            y_pred.extend(preds.detach().cpu().numpy().tolist())
            y_prob.extend(probs.detach().cpu().numpy().tolist())

            del xt, yt, logits, probs, preds
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    if not y_true:
        return {
            "accuracy": 0.0,
            "macro_f1": None,
            "auc": None,
            "sensitivity": None,
            "specificity": None,
            "num_classes": 0,
            "num_samples": 0,
        }

    y_true_np = np.asarray(y_true, dtype=np.int64)
    y_pred_np = np.asarray(y_pred, dtype=np.int64)
    y_prob_np = np.asarray(y_prob, dtype=np.float32)
    num_classes = int(y_prob_np.shape[1]) if y_prob_np.ndim == 2 else int(len(np.unique(y_true_np)))

    accuracy = float(np.mean(y_true_np == y_pred_np))
    macro_f1 = None
    auc = None
    sensitivity = None
    specificity = None
    per_class_recall = {}
    focus_recall_name = None
    focus_recall_value = None
    low_ph_recall = None
    high_risk_recall = None

    if f1_score is not None:
        try:
            macro_f1 = float(f1_score(y_true_np, y_pred_np, average='macro'))
        except Exception:
            macro_f1 = None

    labels = list(range(num_classes))
    if confusion_matrix is not None:
        try:
            cm = confusion_matrix(y_true_np, y_pred_np, labels=labels)
            for c in labels:
                tp = float(cm[c, c])
                fn = float(cm[c, :].sum() - tp)
                per_class_recall[str(c)] = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        except Exception:
            per_class_recall = {}

    dataset_key = str(getattr(args, "dataset", "") or "").lower()
    if "ctu_uhb" in dataset_key:
        focus_recall_name = "low_pH_recall"
        focus_recall_value = per_class_recall.get("1")
        low_ph_recall = focus_recall_value
    elif "maternal_health" in dataset_key:
        focus_recall_name = "high_risk_recall"
        focus_recall_value = per_class_recall.get("2")
        high_risk_recall = focus_recall_value

    if num_classes == 2:
        if confusion_matrix is not None:
            try:
                cm = confusion_matrix(y_true_np, y_pred_np, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None
                specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
            except Exception:
                sensitivity = None
                specificity = None
        if roc_auc_score is not None and y_prob_np.ndim == 2 and y_prob_np.shape[1] >= 2:
            try:
                auc = float(roc_auc_score(y_true_np, y_prob_np[:, 1]))
            except Exception:
                auc = None
    else:
        if recall_score is not None:
            try:
                sensitivity = float(recall_score(y_true_np, y_pred_np, average='macro', zero_division=0))
            except Exception:
                try:
                    sensitivity = float(recall_score(y_true_np, y_pred_np, average='macro'))
                except Exception:
                    sensitivity = None
        if confusion_matrix is not None:
            try:
                cm = confusion_matrix(y_true_np, y_pred_np, labels=list(range(num_classes)))
                specs = []
                total = float(cm.sum())
                for c in range(num_classes):
                    tp = float(cm[c, c])
                    fn = float(cm[c, :].sum() - tp)
                    fp = float(cm[:, c].sum() - tp)
                    tn = total - tp - fn - fp
                    if (tn + fp) > 0:
                        specs.append(tn / (tn + fp))
                specificity = float(np.mean(specs)) if specs else None
            except Exception:
                specificity = None
        if roc_auc_score is not None and y_prob_np.ndim == 2:
            try:
                auc = float(roc_auc_score(y_true_np, y_prob_np, multi_class='ovr', average='macro'))
            except Exception:
                try:
                    # 兼容旧版 sklearn：没有 multi_class 参数时，手动做 one-vs-rest macro AUC
                    auc_list = []
                    for c in range(num_classes):
                        y_bin = (y_true_np == c).astype(np.int64)
                        # 至少需要正负两类同时存在
                        if len(np.unique(y_bin)) < 2:
                            continue
                        auc_c = float(roc_auc_score(y_bin, y_prob_np[:, c]))
                        auc_list.append(auc_c)
                    auc = float(np.mean(auc_list)) if auc_list else None
                except Exception:
                    auc = None

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "focus_recall_name": focus_recall_name,
        "focus_recall_value": focus_recall_value,
        "low_ph_recall": low_ph_recall,
        "high_risk_recall": high_risk_recall,
        "per_class_recall": per_class_recall,
        "num_classes": num_classes,
        "num_samples": int(len(y_true_np)),
    }


def apply_backdoor_trigger(
    inputs: np.ndarray,
    *,
    trigger_size: int = 3,
    trigger_value: float = 1.0,
) -> np.ndarray:
    """在右下角打一个方块 trigger（用于 backdoor 实验评测）。"""
    x = np.asarray(inputs).copy()
    if x.ndim != 4:
        return x
    t = max(1, int(trigger_size))
    x[:, :, -t:, -t:] = float(trigger_value)
    return x


def evaluate_backdoor_asr(model, data, args, *, target_label: int = 0, trigger_size: int = 3, trigger_value: float = 1.0):
    """
    Backdoor Attack Success Rate (ASR):
    对 eval_data 的所有样本打 trigger，统计预测为 target_label 的比例。
    """
    model.eval()
    x, y = data
    x_triggered = apply_backdoor_trigger(x, trigger_size=trigger_size, trigger_value=trigger_value)
    loader = data_loader(args.dataset, x_triggered, y, batch_size=64, is_train=False)
    hit = 0.0
    total = 0.0
    device = next(model.parameters()).device
    tgt = int(target_label)

    with torch.no_grad():
        for xt, yt in loader:
            xt = torch.tensor(xt, dtype=torch.float32, device=device)
            pred = model(xt)
            pred_labels = torch.argmax(pred, dim=1)
            hit += (pred_labels == tgt).sum().item()
            total += pred_labels.size(0)
            del xt, pred, pred_labels, yt
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    return hit / total if total > 0 else 0.0


# ===================================================================
# 权重提取和转换函数（用于 MPI 通信）
# ===================================================================

def extract_numpy_weights(model):
    """
    提取模型的权重，并将其作为 NumPy 数组的字典。
    用于 MPI 通信时的权重交换。

    Args:
        model: PyTorch 模型

    Returns:
        dict: {参数名: numpy数组} 的字典
    """
    # 如果模型在 GPU 上，先移到 CPU
    if next(model.parameters()).is_cuda:
        model = model.to('cpu')

    tensor_weights = model.state_dict()
    numpy_weights = {k: v.detach().cpu().numpy() for k, v in tensor_weights.items()}

    return numpy_weights


def convert_np_weights_to_tensor(weights):
    """
    将 NumPy 数组权重字典转换为 CPU 张量字典。
    用于从 MPI 接收到的权重转换回 PyTorch 模型。

    Args:
        weights: {参数名: numpy数组} 的字典

    Returns:
        dict: {参数名: torch.Tensor} 的字典（在 CPU 上）
    """
    tensor_weights = {k: torch.from_numpy(v).cpu() for k, v in weights.items()}
    return tensor_weights
