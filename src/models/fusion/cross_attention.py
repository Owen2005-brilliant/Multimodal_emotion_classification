"""
Cross-Attention 融合模块
Token/Patch 级别的细粒度对齐
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CrossModalAttention(nn.Module):
    """
    Token-level Cross-Modal Attention
    
    让文本 tokens 与图像 patches 做细粒度对齐
    需要使用编码器的 token-level 输出，而非 [CLS] pooled 向量
    """
    
    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_classes: int = 3,
        dropout: float = 0.1
    ):
        """
        Args:
            text_dim: 文本特征维度
            img_dim: 图像特征维度
            hidden_dim: 隐藏层维度
            num_heads: 注意力头数
            num_classes: 类别数
            dropout: Dropout 率
        """
        super().__init__()
        
        # 投影到相同维度
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # Cross-Attention 层
        self.text_cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.img_cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # LayerNorm
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 分类头
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(
        self,
        text_tokens: torch.Tensor,
        img_patches: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        img_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ):
        """
        前向传播
        
        Args:
            text_tokens: [batch, text_len, text_dim] 文本 token 序列
            img_patches: [batch, num_patches, img_dim] 图像 patch 序列
            text_mask: [batch, text_len], True 表示 padding
            img_mask: [batch, num_patches], True 表示 padding
            return_attention: 是否返回注意力权重
            
        Returns:
            logits: [batch, num_classes]
            attention_weights: (attn_t2i, attn_i2t) 如果 return_attention=True
        """
        # 1. 投影到相同维度
        text_feat = self.text_proj(text_tokens)  # [batch, text_len, hidden]
        img_feat = self.img_proj(img_patches)    # [batch, num_patches, hidden]
        
        # 2. Text attend to Image (Q=text, K=V=img)
        text_attended, attn_t2i = self.text_cross_attn(
            query=text_feat,
            key=img_feat,
            value=img_feat,
            key_padding_mask=img_mask
        )
        text_attended = self.norm1(text_feat + text_attended)
        
        # 3. Image attend to Text (Q=img, K=V=text)
        img_attended, attn_i2t = self.img_cross_attn(
            query=img_feat,
            key=text_feat,
            value=text_feat,
            key_padding_mask=text_mask
        )
        img_attended = self.norm2(img_feat + img_attended)
        
        # 4. Global pooling
        text_global = text_attended[:, 0, :]  # [batch, hidden] 取第一个 token ([CLS])
        img_global = img_attended.mean(dim=1)  # [batch, hidden] mean pooling
        
        # 5. FFN + 分类
        fused = torch.cat([text_global, img_global], dim=-1)
        fused = self.ffn(fused)
        logits = self.classifier(fused)
        
        if return_attention:
            return logits, (attn_t2i, attn_i2t)
        else:
            return logits


class SimpleCrossAttention(nn.Module):
    """
    简化版 Cross-Attention（适用于只有 [CLS] pooled 向量的情况）
    
    如果编码器只输出 pooled 向量，可以用这个作为 baseline
    实际上是一个注意力加权融合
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
        
        # 投影层
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.img_proj = nn.Linear(img_dim, hidden_dim)
        
        # 注意力权重计算
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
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
        return_attention: bool = False
    ):
        """
        前向传播
        
        Args:
            text_emb: 文本特征 [batch, text_dim]
            img_emb: 图像特征 [batch, img_dim]
            return_attention: 是否返回注意力权重
            
        Returns:
            logits: [batch, num_classes]
            attention_weights: [batch, 2] 如果 return_attention=True
        """
        # 投影
        t = self.text_proj(text_emb)  # [batch, hidden_dim]
        v = self.img_proj(img_emb)    # [batch, hidden_dim]
        
        # 计算注意力权重
        combined = torch.cat([t, v], dim=-1)  # [batch, hidden_dim * 2]
        weights = self.attention(combined)     # [batch, 2]
        
        # 加权融合
        fused = weights[:, 0:1] * t + weights[:, 1:2] * v  # [batch, hidden_dim]
        
        # 分类
        fused = self.dropout(fused)
        logits = self.classifier(fused)
        
        if return_attention:
            return logits, weights
        else:
            return logits


class CoAttention(nn.Module):
    """
    Co-Attention 模块
    
    同时计算文本到图像和图像到文本的注意力
    参考: https://arxiv.org/abs/1606.00061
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
        
        # Affinity matrix 参数
        self.W_b = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.01)
        
        # 注意力投影
        self.W_t = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.w_t = nn.Linear(hidden_dim, 1)
        self.w_v = nn.Linear(hidden_dim, 1)
        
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
        T = self.text_proj(text_emb).unsqueeze(1)  # [batch, 1, hidden]
        V = self.img_proj(img_emb).unsqueeze(1)    # [batch, 1, hidden]
        
        # Affinity matrix
        C = torch.tanh(torch.bmm(T, self.W_b.unsqueeze(0).expand(T.size(0), -1, -1)))
        C = torch.bmm(C, V.transpose(1, 2))  # [batch, 1, 1]
        
        # 注意力权重
        H_t = torch.tanh(self.W_t(T) + self.W_v(V) * C.transpose(1, 2))
        H_v = torch.tanh(self.W_v(V) + self.W_t(T) * C)
        
        a_t = F.softmax(self.w_t(H_t), dim=1)
        a_v = F.softmax(self.w_v(H_v), dim=1)
        
        # 加权特征
        t_att = (a_t * T).sum(dim=1)
        v_att = (a_v * V).sum(dim=1)
        
        # 融合
        fused = torch.cat([t_att, v_att], dim=-1)
        fused = self.fusion(fused)
        
        # 分类
        logits = self.classifier(fused)
        
        return logits
