#!/usr/bin/env python3
"""
ProxyZK Python集成示例
演示如何从Python训练脚本调用ProxyZK生成证明
"""

import os
import json
import subprocess
from pathlib import Path
from typing import Dict, List

class ProxyZKIntegration:
    """ProxyZK与Python训练的集成类"""
    
    def __init__(self, 
                 proof_dir: str = "model/proof",
                 output_dir: str = "proofs",
                 zk_script: str = "./zk_run.sh"):
        self.proof_dir = Path(proof_dir)
        self.output_dir = Path(output_dir)
        self.zk_script = Path(zk_script)
        
        # 确保目录存在
        self.proof_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def check_training_outputs(self, client: int, round_idx: int) -> Dict[str, bool]:
        """检查Python训练是否生成了所有必需的文件"""
        files = {
            'onnx': self.proof_dir / f"model_client{client}_round{round_idx}.onnx",
            'input': self.proof_dir / f"input_client{client}_round{round_idx}.json",
            'calibration': self.proof_dir / f"calibration_client{client}_round{round_idx}.json",
            'weights_old': self.proof_dir / f"round_{round_idx}_client_{client}_weights_old.json",
            'gradients': self.proof_dir / f"round_{round_idx}_client_{client}_gradients.json",
            'weights_new': self.proof_dir / f"round_{round_idx}_client_{client}_weights_new.json",
            'teacher_logits': self.proof_dir / f"teacher_logits_client{client}_round{round_idx}.json",
            'dp_noise': self.proof_dir / f"dp_noise_client{client}_round{round_idx}.json",
            'noisy_logits': self.proof_dir / f"noisy_logits_client{client}_round{round_idx}.json",
            'message': self.proof_dir / f"round_{round_idx}_client_{client}_message.json",
            'inference_witness': self.proof_dir / f"inference_client{client}_round{round_idx}.json",
            'mutual_witness': self.proof_dir / f"mutual_client{client}_round{round_idx}.json",
            'dp_witness': self.proof_dir / f"dp_client{client}_round{round_idx}.json",
        }
        
        status = {name: path.exists() for name, path in files.items()}
        return status
    
    def generate_proof(self, 
                      proof_type: str = "training",
                      n_clients: int = 4,
                      n_rounds: int = 2) -> bool:
        """调用zk_run.sh生成证明"""
        
        if not self.zk_script.exists():
            print(f"❌ 错误: ZK脚本不存在: {self.zk_script}")
            return False
        
        # 构建命令
        cmd = [
            'bash', str(self.zk_script),
            f'ACTION=prove',
            f'PROOF_TYPE={proof_type}',
            f'PROOF_DIR={self.proof_dir}',
            f'OUTPUT_DIR={self.output_dir}',
            f'N_CLIENTS={n_clients}',
            f'N_ROUNDS={n_rounds}',
        ]
        
        print(f"🚀 生成证明: {proof_type}")
        print(f"   命令: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(result.stdout)
            print(f"✅ 证明生成成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 证明生成失败:")
            print(e.stdout)
            print(e.stderr)
            return False
    
    def verify_proofs(self) -> bool:
        """验证生成的证明"""
        
        cmd = [
            'bash', str(self.zk_script),
            f'ACTION=verify',
            f'OUTPUT_DIR={self.output_dir}',
        ]
        
        print(f"🔍 验证证明...")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(result.stdout)
            print(f"✅ 验证完成")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 验证失败:")
            print(e.stdout)
            print(e.stderr)
            return False
    
    def list_available_files(self):
        """列出所有可用的训练输出文件"""
        
        cmd = [
            'bash', str(self.zk_script),
            f'ACTION=list',
            f'PROOF_DIR={self.proof_dir}',
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(result.stdout)
        except subprocess.CalledProcessError as e:
            print(f"❌ 列出文件失败:")
            print(e.stderr)
    
    def get_proof_summary(self) -> Dict:
        """获取证明生成的摘要信息"""
        
        if not self.output_dir.exists():
            return {"total": 0, "proofs": []}
        
        proof_files = list(self.output_dir.glob("*.proof"))
        
        proofs = []
        for pf in proof_files:
            try:
                with open(pf, 'r') as f:
                    data = json.load(f)
                    proofs.append({
                        "file": pf.name,
                        "type": data.get("proof_type", "unknown"),
                        "client": data.get("client", -1),
                        "round": data.get("round", -1),
                        "status": data.get("status", "unknown"),
                    })
            except Exception as e:
                print(f"⚠️  无法读取证明文件 {pf}: {e}")
        
        return {
            "total": len(proofs),
            "proofs": proofs
        }


def example_usage():
    """示例：如何在Python训练脚本中集成ProxyZK"""
    
    # 初始化集成
    zk = ProxyZKIntegration(
        proof_dir="model/proof",
        output_dir="proofs",
        zk_script="./zk_run.sh"
    )
    
    # 1. 列出训练输出的文件
    print("\n" + "="*60)
    print("步骤1: 检查训练输出文件")
    print("="*60)
    zk.list_available_files()
    
    # 2. 检查特定客户端的文件
    print("\n" + "="*60)
    print("步骤2: 检查Client 0, Round 0的文件状态")
    print("="*60)
    status = zk.check_training_outputs(client=0, round_idx=0)
    for name, exists in status.items():
        symbol = "✅" if exists else "❌"
        print(f"  {symbol} {name}: {exists}")
    
    # 3. 生成训练证明
    print("\n" + "="*60)
    print("步骤3: 生成训练证明")
    print("="*60)
    success = zk.generate_proof(
        proof_type="training",
        n_clients=4,
        n_rounds=2
    )
    
    if not success:
        print("⚠️  训练证明生成失败，继续其他类型...")
    
    # 4. 生成其他类型证明
    print("\n" + "="*60)
    print("步骤4: 生成所有类型证明")
    print("="*60)
    
    for proof_type in ["dp", "inference", "mutual"]:
        print(f"\n--- 生成 {proof_type} 证明 ---")
        zk.generate_proof(
            proof_type=proof_type,
            n_clients=4,
            n_rounds=2
        )
    
    # 5. 验证所有证明
    print("\n" + "="*60)
    print("步骤5: 验证所有证明")
    print("="*60)
    zk.verify_proofs()
    
    # 6. 获取摘要
    print("\n" + "="*60)
    print("步骤6: 证明生成摘要")
    print("="*60)
    summary = zk.get_proof_summary()
    print(f"总计生成证明: {summary['total']}")
    print("\n证明详情:")
    for proof in summary['proofs']:
        print(f"  - {proof['file']}: {proof['type']}, "
              f"Client={proof['client']}, Round={proof['round']}, "
              f"Status={proof['status']}")


def integrate_with_training():
    """演示如何在训练循环中集成证明生成"""
    
    print("\n" + "="*60)
    print("训练循环集成示例")
    print("="*60)
    
    # 模拟训练参数
    n_clients = 4
    n_rounds = 2
    
    zk = ProxyZKIntegration()
    
    # 模拟训练循环
    for round_idx in range(n_rounds):
        print(f"\n📍 Round {round_idx}")
        
        # 模拟每个客户端的训练
        for client in range(n_clients):
            print(f"  Client {client}: 训练中...")
            
            # 这里是实际的训练代码
            # ... (DML训练, 导出ONNX等)
            
            # 训练完成后，立即生成证明
            print(f"  Client {client}: 生成证明...")
            
            # 实际中可以在这里调用证明生成
            # 或者在所有轮次结束后批量生成
    
    # 所有轮次完成后，批量生成证明
    print("\n📍 训练完成，开始批量生成证明...")
    
    zk.generate_proof(
        proof_type="all",  # 生成所有类型
        n_clients=n_clients,
        n_rounds=n_rounds
    )
    
    # 验证
    zk.verify_proofs()
    
    # 摘要
    summary = zk.get_proof_summary()
    print(f"\n✅ 完成! 共生成 {summary['total']} 个证明")


if __name__ == "__main__":
    print("🚀 ProxyZK Python集成示例\n")
    
    # 运行示例
    example_usage()
    
    # 运行训练集成示例
    integrate_with_training()
    
    print("\n" + "="*60)
    print("✅ 示例完成!")
    print("="*60)
