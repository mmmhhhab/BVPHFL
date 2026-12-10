# chain_comm.py — 混合通信模块 (修正版，修正缩进与 ABI 处理)
#
# 功能:
# 1) 基于 IPFS 和 区块链/本地账本 的发布记录
# 2) 公开通道: post_file (如 ONNX)
# 3) 私有通道: post_encrypted_file (Fernet 对称加密后再上链/上 IPFS)
# 4) P2P 权重交换: sendrecv (走底层 mpi4py 通信器)

from __future__ import annotations

import json
import time
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import threading

import numpy as np

# === 可选依赖 ===
try:
    import ipfshttpclient
except ImportError:
    ipfshttpclient = None

try:
    from web3 import Web3
    from web3.middleware import geth_poa_middleware
except ImportError:
    Web3 = None

try:
    from cryptography.fernet import Fernet
except ImportError:
    Fernet = None

try:
    import fcntl
except ImportError:
    fcntl = None


# ==================== 通用工具 ====================

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def encrypt_file(key: bytes, in_path: Path, out_path: Path):
    if Fernet is None:
        raise ImportError("加密需要 `cryptography` 库：pip install cryptography")
    f = Fernet(key)
    with open(in_path, "rb") as fi, open(out_path, "wb") as fo:
        fo.write(f.encrypt(fi.read()))


def load_contract_abi(abi_obj_or_path: Any) -> list:
    """
    接受:
      - 已经是 list 的 ABI
      - 或者是 hardhat/foundry 产物 JSON(dict)，字段里包含 'abi'
      - 或者是 JSON 文件路径 (str | Path)
    返回:
      - ABI 列表(list)
    """
    if abi_obj_or_path is None:
        raise ValueError("未提供合约 ABI。")
    # 直接 list
    if isinstance(abi_obj_or_path, list):
        return abi_obj_or_path
    # dict（hardhat/foundry 产物）
    if isinstance(abi_obj_or_path, dict):
        if "abi" in abi_obj_or_path:
            return abi_obj_or_path["abi"]
        # 兜底：有些产物结构不同
        for k in ("ABI", "contract", "output"):
            if k in abi_obj_or_path and isinstance(abi_obj_or_path[k], list):
                return abi_obj_or_path[k]
        raise ValueError("提供的合约 JSON 未找到 'abi' 字段。")
    # 文件路径
    p = Path(str(abi_obj_or_path))
    if not p.exists():
        raise FileNotFoundError(f"ABI 文件不存在: {p}")
    data = json.loads(p.read_text())
    return load_contract_abi(data)


# ==================== IPFS 处理器 ====================

class IPFSHandler:
    def __init__(self, ipfs_host: str = "127.0.0.1", ipfs_port: int = 5001):
        if ipfshttpclient is None:
            raise ImportError("IPFS 功能需要 `ipfshttpclient`：pip install ipfshttpclient==0.8.0a2")
        try:
            # 默认从本地环境自动发现端点；如需指定可用: ipfshttpclient.connect(f"/ip4/{ipfs_host}/tcp/{ipfs_port}/http")
            self.client = ipfshttpclient.connect()
            v = self.client.version()["Version"]
            print(f"[IPFS] 已连接, API 版本: {v}")
        except Exception as e:
            raise ConnectionError(
                f"无法连接到 IPFS (host={ipfs_host}, port={ipfs_port})，请确认已运行 `ipfs daemon`。原始错误: {e}"
            )

    def upload_file(self, file_path: Path) -> str:
        res = self.client.add(str(file_path), pin=True)
        return res["Hash"]


# ==================== 区块链账本 ====================

class BlockchainMailbox:
    def __init__(self, web3_provider: str, contract_address: str, contract_abi: Any, private_key: str):
        if Web3 is None:
            raise ImportError("区块链功能需要 `web3`：pip install web3")
        self.w3 = Web3(Web3.HTTPProvider(web3_provider))
        # 兼容 PoA 链(如 hardhat/ganache 一些配置)
        self.w3.middleware_onion.inject(geth_poa_middleware, layer=0)
        if not self.w3.is_connected():
            raise ConnectionError(f"无法连接到链节点: {web3_provider}")
        self.account = self.w3.eth.account.from_key(private_key)

        abi = load_contract_abi(contract_abi)
        self.contract = self.w3.eth.contract(address=contract_address, abi=abi)

    def post_update(self, round_id: int, from_id: int, to_id: int, uri: str, digest: str):
        # 合约 postUpdate(uint256 roundId, uint256 fromId, uint256 toId, bytes32 digest, string uri)
        digest_bytes = bytes.fromhex(digest.split(":")[-1])
        nonce = self.w3.eth.get_transaction_count(self.account.address)
        txn = self.contract.functions.postUpdate(
            round_id, from_id, to_id, digest_bytes, uri
        ).build_transaction({
            "chainId": self.w3.eth.chain_id,
            "gas": 500000,
            "gasPrice": self.w3.eth.gas_price,
            "nonce": nonce,
        })
        signed = self.w3.eth.account.sign_transaction(txn, private_key=self.account.key)
        tx_hash = self.w3.eth.send_raw_transaction(signed.rawTransaction)
        self.w3.eth.wait_for_transaction_receipt(tx_hash)


# ==================== 本地文件账本 ====================

class FileMailbox:
    def __init__(self, payload_dir: Path, job_id: str):
        self._lock = threading.Lock()
        self.ledger_file = payload_dir / f"ledger_{job_id}.json"
        self.lock_file = payload_dir / f"ledger_{job_id}.lock"
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file.touch(exist_ok=True)
        if not self.ledger_file.exists():
            with self._lock:
                self._atomic_write_json({})

    def _read_db(self) -> Dict[str, Any]:
        text = self.ledger_file.read_text().strip() if self.ledger_file.exists() else ""
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            time.sleep(0.01)
            text = self.ledger_file.read_text().strip() if self.ledger_file.exists() else ""
            return json.loads(text) if text else {}

    def _atomic_write_json(self, data: Dict[str, Any]) -> None:
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f"{self.ledger_file.name}.", suffix=".tmp", dir=str(self.ledger_file.parent)
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.ledger_file)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @staticmethod
    def _key(round_id: int, from_id: int, to_id: int) -> str:
        return f"r{round_id}_from{from_id}_to{to_id}"

    def post_update(self, round_id: int, from_id: int, to_id: int, uri: str, digest: str):
        with self._lock:
            with open(self.lock_file, "a+", encoding="utf-8") as lock_f:
                if fcntl is not None:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    db = self._read_db()
                    key = self._key(round_id, from_id, to_id)
                    db[key] = {
                        "timestamp": time.time(),
                        "from": from_id,
                        "to": to_id,
                        "uri": uri,
                        "digest": digest,
                    }
                    self._atomic_write_json(db)
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


# ==================== 混合通信器 ====================

class HybridChainComm:
    """
    混合通信器：既可用 IPFS + (链/本地账本) 记录公开/私有工件，
    又可将底层 mpi4py 通信器暴露出来做高速 P2P 交换。
    """

    def __init__(
        self,
        mpi_comm,
        job_id: str = "default_job",
        payload_dir: str | Path = "chain_payloads",
        use_ipfs: bool = True,
        ipfs_host: str = "127.0.0.1",
        ipfs_port: int = 5001,
        use_chain: bool = False,
        contract_address: Optional[str] = None,
        contract_abi: Optional[Any] = None,
        web3_provider: Optional[str] = None,
        private_key: Optional[str] = None,
        encryption_key: Optional[bytes] = None,
    ):
        # 透传底层通信器
        self._mpi = mpi_comm
        self.rank = mpi_comm.Get_rank()
        self.size = mpi_comm.Get_Size() if hasattr(mpi_comm, "Get_Size") else mpi_comm.Get_size()

        # 工件目录
        self.payload_dir = Path(payload_dir)
        self.payload_dir.mkdir(parents=True, exist_ok=True)

        # IPFS
        self.use_ipfs = use_ipfs
        self._ipfs = IPFSHandler(ipfs_host, ipfs_port) if use_ipfs else None

        # 账本：优先用链，失败则本地文件
        if use_chain and contract_address and contract_abi and web3_provider and private_key:
            try:
                self._ledger = BlockchainMailbox(web3_provider, contract_address, contract_abi, private_key)
                print("[Ledger] 使用链上合约记录。")
            except Exception as e:
                print(f"[Ledger] 初始化链上账本失败，改用本地文件账本。原因: {e}")
                self._ledger = FileMailbox(self.payload_dir, job_id)
        else:
            self._ledger = FileMailbox(self.payload_dir, job_id)
            print("[Ledger] 使用本地文件账本。")

        # 加密密钥
        self._enc_key: Optional[bytes] = encryption_key
        if self._enc_key and Fernet is None:
            raise ImportError("检测到需加密，但未安装 `cryptography`。请先: pip install cryptography")

    # --- 与 MPI 接口一致的小封装 ---
    def Barrier(self):
        return self._mpi.Barrier()

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    # --- 公开通道：直接发布文件 ---
    def post_file(self, file_path: Path, round_id: int, to_id: int = -1) -> Tuple[str, str]:
        if not self._ipfs:
            raise RuntimeError("post_file 需要启用 IPFS。")
        digest = sha256_file(file_path)
        cid = self._ipfs.upload_file(file_path)
        uri = f"ipfs://{cid}"
        self._ledger.post_update(round_id, from_id=self.rank, to_id=to_id, uri=uri, digest=digest)
        return uri, digest

    # --- 私有通道：加密后再发布 ---
    def post_encrypted_file(self, file_path: Path, round_id: int, to_id: int = -1) -> Tuple[str, str]:
        if not self._ipfs:
            raise RuntimeError("post_encrypted_file 需要启用 IPFS。")
        if not self._enc_key:
            raise ValueError("未提供 encryption_key，无法执行加密上传。")

        with tempfile.TemporaryDirectory() as tmp:
            enc_path = Path(tmp) / (file_path.name + ".encrypted")
            encrypt_file(self._enc_key, file_path, enc_path)
            print(f"[Encrypt] {file_path.name} -> {enc_path.name}")
            return self.post_file(enc_path, round_id, to_id)

    # --- 高速权重交换：沿用底层 mpi4py sendrecv ---
    def sendrecv(
        self,
        sendobj: Dict[str, np.ndarray],
        dest: int,
        source: int,
        tag: int = 0,
    ) -> Dict[str, np.ndarray]:
        """
        直接透传到底层 mpi4py 的 sendrecv；对象需可被 pickle（numpy array OK）
        """
        return self._mpi.sendrecv(sendobj=sendobj, dest=dest, source=source, tag=tag)
