"""
Late Fusion（基线融合方法）
简单拼接文本和图像特征后通过 MLP 分类
"""
import torch
import torch.nn as nn


class LateFusion(nn.Module):
    """
    Late Fusion - 基线融合方法
    
    将文本和图像特征拼接后通过 MLP 进行分类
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
        
        self.text_dim = text_dim
        self.img_dim = img_dim
        
        # MLP 分类器
        self.classifier = nn.Sequential(
            nn.Linear(text_dim + img_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(
        self,
        text_emb: torch.Tensor,
        img_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            text_emb: 文本特征 [batch, text_dim]
            img_emb: 图像特征 [batch, img_dim]
            
        Returns:
            logits: [batch, num_classes]
        """
        # 拼接特征
        fused = torch.cat([text_emb, img_emb], dim=-1)  # [batch, text_dim + img_dim]
        
        # 分类
        logits = self.classifier(fused)
        
        return logits
