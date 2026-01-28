"""
随机种子设置模块
确保实验可复现性
"""
import random
import numpy as np
import torch


def set_seed(seed: int = 406):
    """
    设置所有随机种子以确保可复现性
    
    Args:
        seed: 随机种子值，默认406（学号后三位）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 确保 CUDA 操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"[Seed] Random seed set to {seed}")
