"""
FiLM (Feature-wise Linear Modulation)
用文本特征调制图像特征
"""
import torch
import torch.nn as nn


class FiLM(nn.Module):
    """
    FiLM - Feature-wise Linear Modulation
    
    用文本生成调制参数 (γ, β) 来调制图像特征
    v' = γ(t) ⊙ v + β(t)
    
    优点：比 cross-attention 更不容易过拟合，对测试集更友好
    参考：https://arxiv.org/abs/1709.07871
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
        
        # 文本投影
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 图像投影
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # 生成调制参数 γ 和 β
        self.gamma_generator = nn.Linear(hidden_dim, hidden_dim)
        self.beta_generator = nn.Linear(hidden_dim, hidden_dim)
        
        # 分类头
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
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
        # 投影
        t = self.text_proj(text_emb)  # [batch, hidden_dim]
        v = self.img_proj(img_emb)    # [batch, hidden_dim]
        
        # 生成调制参数
        gamma = self.gamma_generator(t)  # [batch, hidden_dim]
        beta = self.beta_generator(t)    # [batch, hidden_dim]
        
        # 调制图像特征
        modulated = gamma * v + beta  # [batch, hidden_dim]
        
        # 分类
        modulated = self.dropout(modulated)
        logits = self.classifier(modulated)
        
        return logits


class BidirectionalFiLM(nn.Module):
    """
    双向 FiLM - 同时用文本调制图像和图像调制文本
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
        
        # 投影层
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # 文本 → 图像调制
        self.t2i_gamma = nn.Linear(hidden_dim, hidden_dim)
        self.t2i_beta = nn.Linear(hidden_dim, hidden_dim)
        
        # 图像 → 文本调制
        self.i2t_gamma = nn.Linear(hidden_dim, hidden_dim)
        self.i2t_beta = nn.Linear(hidden_dim, hidden_dim)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 分类头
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
        
        # 文本调制图像
        t2i_gamma = self.t2i_gamma(t)
        t2i_beta = self.t2i_beta(t)
        v_modulated = t2i_gamma * v + t2i_beta
        
        # 图像调制文本
        i2t_gamma = self.i2t_gamma(v)
        i2t_beta = self.i2t_beta(v)
        t_modulated = i2t_gamma * t + i2t_beta
        
        # 拼接融合
        fused = torch.cat([t_modulated, v_modulated], dim=-1)
        fused = self.fusion(fused)
        
        # 分类
        logits = self.classifier(fused)
        
        return logits
