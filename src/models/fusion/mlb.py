"""
MLB (Multi-modal Low-rank Bilinear Pooling) 和 MFB
显式建模文本和图像的二阶交互
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLB(nn.Module):
    """
    Multi-modal Low-rank Bilinear Pooling (经典实现)
    
    参考论文: https://arxiv.org/abs/1610.04325
    
    核心思想: 用 Hadamard 积（逐元素乘法）近似双线性交互
    公式: z = tanh(U^T * text) ⊙ tanh(V^T * img)
    """
    
    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        hidden_dim: int = 1024,
        num_classes: int = 3,
        dropout: float = 0.1
    ):
        """
        Args:
            text_dim: 文本特征维度
            img_dim: 图像特征维度
            hidden_dim: 低秩投影维度
            num_classes: 类别数
            dropout: Dropout 率
        """
        super().__init__()
        
        # 低秩投影矩阵
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # 输出投影 + 分类
        self.output_proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)
    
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
        # 1. 低秩投影 + 非线性激活
        t = torch.tanh(self.text_proj(text_emb))  # [batch, hidden_dim]
        v = torch.tanh(self.img_proj(img_emb))    # [batch, hidden_dim]
        
        # 2. Hadamard 积（逐元素乘法）—— MLB 的核心操作
        z = t * v  # [batch, hidden_dim]
        
        # 3. 输出投影 + Dropout
        z = self.dropout(z)
        z = torch.tanh(self.output_proj(z))  # [batch, hidden_dim // 2]
        
        # 4. 分类
        logits = self.classifier(z)
        
        return logits


class MFB(nn.Module):
    """
    Multi-modal Factorized Bilinear Pooling (MFB) - MLB 的增强版
    
    参考论文: https://arxiv.org/abs/1708.01471
    
    增加了 sum pooling 和多因子，表达能力更强
    """
    
    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        hidden_dim: int = 1024,
        num_classes: int = 3,
        num_factors: int = 5,
        dropout: float = 0.1
    ):
        """
        Args:
            text_dim: 文本特征维度
            img_dim: 图像特征维度
            hidden_dim: 输出维度
            num_classes: 类别数
            num_factors: 因子数量
            dropout: Dropout 率
        """
        super().__init__()
        
        self.num_factors = num_factors
        self.hidden_dim = hidden_dim
        
        # 多组投影（num_factors 组）
        self.text_proj = nn.Linear(text_dim, hidden_dim * num_factors)
        self.img_proj = nn.Linear(img_dim, hidden_dim * num_factors)
        
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AvgPool1d(kernel_size=num_factors, stride=num_factors)
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(
        self,
        text_emb: torch.Tensor,
        img_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        """
        # 1. 投影到高维空间
        t = self.text_proj(text_emb)  # [batch, hidden_dim * num_factors]
        v = self.img_proj(img_emb)
        
        # 2. Hadamard 积
        z = t * v
        z = self.dropout(z)
        
        # 3. Sum pooling (每 num_factors 个元素求平均)
        z = z.view(z.size(0), 1, -1)  # [batch, 1, hidden_dim * num_factors]
        z = self.pool(z).squeeze(1)    # [batch, hidden_dim]
        
        # 4. Power normalization + L2 normalization
        z = torch.sqrt(F.relu(z)) - torch.sqrt(F.relu(-z))  # signed sqrt
        z = F.normalize(z, p=2, dim=-1)  # L2 normalize
        
        # 5. 分类
        logits = self.classifier(z)
        
        return logits


class MCB(nn.Module):
    """
    Multi-modal Compact Bilinear Pooling (MCB)
    
    使用 Count Sketch 和 FFT 实现高效的双线性池化
    参考: https://arxiv.org/abs/1606.01847
    
    注意: 这是一个简化版本，完整版本需要 compact bilinear pooling
    """
    
    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        output_dim: int = 8000,
        num_classes: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.text_dim = text_dim
        self.img_dim = img_dim
        self.output_dim = output_dim
        
        # 使用随机投影近似
        self.text_proj = nn.Linear(text_dim, output_dim)
        self.img_proj = nn.Linear(img_dim, output_dim)
        
        # 输出层
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim // 4, num_classes)
        )
    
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
        
        # Element-wise product (简化版 MCB)
        z = t * v
        
        # Signed square root + L2 norm
        z = torch.sqrt(F.relu(z)) - torch.sqrt(F.relu(-z))
        z = F.normalize(z, p=2, dim=-1)
        
        # 分类
        logits = self.fc(z)
        
        return logits
