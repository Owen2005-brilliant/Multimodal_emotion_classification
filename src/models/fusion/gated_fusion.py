"""
Gated Fusion（门控融合）
通过学习的门控机制动态决定信任文本还是图像
"""
import torch
import torch.nn as nn
from typing import Tuple, Optional


class GatedFusion(nn.Module):
    """
    Gated Fusion - 门控融合
    
    学习一个门控向量来动态加权文本和图像特征
    直觉：当文本很"情绪化"但图像信息弱时更依赖文本；反之亦然
    优点：小数据更稳、可解释性强
    """
    
    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.3
    ):
        """
        Args:
            text_dim: 文本特征维度
            img_dim: 图像特征维度
            hidden_dim: 隐藏层维度
            num_classes: 类别数
            dropout: Dropout 率
        """
        super().__init__()
        
        # 特征投影到相同维度
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # 门控网络
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )
        
        # 分类头
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(
        self,
        text_emb: torch.Tensor,
        img_emb: torch.Tensor,
        return_gate_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        
        Args:
            text_emb: 文本特征 [batch, text_dim]
            img_emb: 图像特征 [batch, img_dim]
            return_gate_weights: 是否返回门控权重（用于可解释性分析）
            
        Returns:
            logits: [batch, num_classes]
            gate_weights: [batch, 2]（如果 return_gate_weights=True）
        """
        # 投影到相同维度
        t = self.text_proj(text_emb)  # [batch, hidden_dim]
        v = self.img_proj(img_emb)    # [batch, hidden_dim]
        
        # 计算门控权重
        gate_input = torch.cat([t, v], dim=-1)  # [batch, hidden_dim * 2]
        gate_weights = self.gate(gate_input)     # [batch, 2]
        
        # 加权融合
        fused = gate_weights[:, 0:1] * t + gate_weights[:, 1:2] * v  # [batch, hidden_dim]
        
        # 分类
        fused = self.dropout(fused)
        logits = self.classifier(fused)
        
        if return_gate_weights:
            return logits, gate_weights
        else:
            return logits


class SelfGatedFusion(nn.Module):
    """
    Self-Gated Fusion - 自门控融合
    
    每个模态自己生成门控信号，更加细粒度的控制
    """
    
    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # 特征投影
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # 自门控
        self.text_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.Sigmoid()
        )
        self.img_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # 跨模态门控
        self.cross_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )
        
        # 分类头
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(
        self,
        text_emb: torch.Tensor,
        img_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        """
        # 投影
        t = self.text_proj(text_emb)
        v = self.img_proj(img_emb)
        
        # 自门控
        t = t * self.text_gate(t)
        v = v * self.img_gate(v)
        
        # 跨模态门控
        gate_input = torch.cat([t, v], dim=-1)
        cross_weights = self.cross_gate(gate_input)
        
        # 加权融合
        fused = cross_weights[:, 0:1] * t + cross_weights[:, 1:2] * v
        
        # 分类
        fused = self.dropout(fused)
        logits = self.classifier(fused)
        
        return logits
