"""
多模态分类器主模型
整合文本编码器、图像编码器和融合模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Any
import random

from .text_encoder import TextEncoder, get_text_encoder
from .image_encoder import ImageEncoder, get_image_encoder
from .fusion import get_fusion_module


class ModalityDropout(nn.Module):
    """模态 Dropout - 训练时随机丢弃一个模态的特征"""
    
    def __init__(self, p: float = 0.1):
        """
        Args:
            p: 丢弃概率
        """
        super().__init__()
        self.p = p
    
    def forward(
        self,
        text_emb: torch.Tensor,
        img_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            text_emb: 文本特征
            img_emb: 图像特征
            
        Returns:
            (处理后的文本特征, 处理后的图像特征)
        """
        if self.training and self.p > 0:
            if random.random() < self.p:
                text_emb = torch.zeros_like(text_emb)
            if random.random() < self.p:
                img_emb = torch.zeros_like(img_emb)
        return text_emb, img_emb


class MissingModalityHandler(nn.Module):
    """缺失模态处理模块 - 使用可学习的占位向量"""
    
    def __init__(self, text_dim: int, img_dim: int):
        """
        Args:
            text_dim: 文本特征维度
            img_dim: 图像特征维度
        """
        super().__init__()
        
        # 可学习的缺失占位向量
        self.text_missing_emb = nn.Parameter(torch.zeros(text_dim))
        self.img_missing_emb = nn.Parameter(torch.zeros(img_dim))
        
        # 初始化
        nn.init.normal_(self.text_missing_emb, std=0.02)
        nn.init.normal_(self.img_missing_emb, std=0.02)
    
    def forward(
        self,
        text_emb: torch.Tensor,
        img_emb: torch.Tensor,
        text_missing: torch.Tensor,
        img_missing: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        处理缺失模态
        
        Args:
            text_emb: 文本特征 [batch, text_dim]
            img_emb: 图像特征 [batch, img_dim]
            text_missing: 文本缺失标记 [batch], True 表示缺失
            img_missing: 图像缺失标记 [batch], True 表示缺失
            
        Returns:
            (处理后的文本特征, 处理后的图像特征)
        """
        if text_missing.any():
            text_emb = text_emb.clone()
            text_emb[text_missing] = self.text_missing_emb
        
        if img_missing.any():
            img_emb = img_emb.clone()
            img_emb[img_missing] = self.img_missing_emb
        
        return text_emb, img_emb


class MultimodalClassifier(nn.Module):
    """
    多模态情感分类器
    
    整合文本编码器、图像编码器和融合模块，支持多种融合策略
    """
    
    def __init__(
        self,
        text_encoder_name: str = 'vinai/bertweet-base',
        image_encoder_name: str = 'google/vit-base-patch16-224',
        fusion_method: str = 'gated',
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.3,
        modality_dropout: float = 0.0,
        freeze_encoders: bool = False
    ):
        """
        Args:
            text_encoder_name: 文本编码器名称
            image_encoder_name: 图像编码器名称
            fusion_method: 融合方法 ('late', 'gated', 'film', 'mlb', 'mfb', 'cross_attention')
            hidden_dim: 隐藏层维度
            num_classes: 类别数
            dropout: Dropout 率
            modality_dropout: 模态 Dropout 率
            freeze_encoders: 是否冻结编码器
        """
        super().__init__()
        
        self.fusion_method = fusion_method
        
        # 文本编码器
        self.text_encoder = get_text_encoder(
            text_encoder_name,
            output_dim=hidden_dim if hidden_dim else None,
            freeze=freeze_encoders
        )
        
        # 图像编码器
        self.image_encoder = get_image_encoder(
            image_encoder_name,
            output_dim=hidden_dim if hidden_dim else None,
            freeze=freeze_encoders
        )
        
        # 获取编码器输出维度
        text_dim = self.text_encoder.get_output_dim()
        img_dim = self.image_encoder.get_output_dim()
        
        # 融合模块
        self.fusion = get_fusion_module(
            fusion_type=fusion_method,
            text_dim=text_dim,
            img_dim=img_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )
        
        # 模态 Dropout
        self.modality_dropout = ModalityDropout(modality_dropout)
        
        # 缺失模态处理
        self.missing_handler = MissingModalityHandler(text_dim, img_dim)
    
    def freeze_encoders(self):
        """冻结编码器参数"""
        self.text_encoder.freeze()
        self.image_encoder.freeze()
    
    def unfreeze_encoders(self):
        """解冻编码器参数"""
        self.text_encoder.unfreeze()
        self.image_encoder.unfreeze()
    
    def get_param_groups(
        self,
        encoder_lr: float = 1e-5,
        fusion_lr: float = 5e-5,
        head_lr: float = 1e-4
    ) -> list:
        """
        获取分层学习率的参数组
        
        Args:
            encoder_lr: 编码器学习率
            fusion_lr: 融合模块学习率
            head_lr: 分类头学习率
            
        Returns:
            参数组列表
        """
        param_groups = [
            {'params': self.text_encoder.parameters(), 'lr': encoder_lr},
            {'params': self.image_encoder.parameters(), 'lr': encoder_lr},
            {'params': self.fusion.parameters(), 'lr': fusion_lr},
            {'params': self.missing_handler.parameters(), 'lr': head_lr},
        ]
        return param_groups
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        text_missing: Optional[torch.Tensor] = None,
        image_missing: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            input_ids: 文本 token ids [batch, seq_len]
            attention_mask: 注意力掩码 [batch, seq_len]
            images: 图像 tensor [batch, 3, H, W]
            text_missing: 文本缺失标记 [batch]
            image_missing: 图像缺失标记 [batch]
            return_features: 是否返回中间特征
            
        Returns:
            包含以下键的字典:
            - logits: [batch, num_classes]
            - text_features: [batch, text_dim] (如果 return_features=True)
            - image_features: [batch, img_dim] (如果 return_features=True)
        """
        # 编码
        text_emb = self.text_encoder(input_ids, attention_mask)
        img_emb = self.image_encoder(images)
        
        # 处理缺失模态
        if text_missing is not None and image_missing is not None:
            text_emb, img_emb = self.missing_handler(
                text_emb, img_emb, text_missing, image_missing
            )
        
        # 模态 Dropout
        text_emb, img_emb = self.modality_dropout(text_emb, img_emb)
        
        # 融合
        logits = self.fusion(text_emb, img_emb)
        
        # 构建输出
        output = {'logits': logits}
        
        if return_features:
            output['text_features'] = text_emb
            output['image_features'] = img_emb
        
        return output
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """
        预测类别
        
        Returns:
            预测的类别索引 [batch]
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(input_ids, attention_mask, images, **kwargs)
            predictions = output['logits'].argmax(dim=-1)
        return predictions


def contrastive_align_loss(
    text_emb: torch.Tensor,
    img_emb: torch.Tensor,
    temperature: float = 0.07
) -> torch.Tensor:
    """
    对比对齐损失 - 让同一样本的图文 embedding 更接近
    
    Args:
        text_emb: 文本特征 [batch, dim]
        img_emb: 图像特征 [batch, dim]
        temperature: 温度参数
        
    Returns:
        对比损失
    """
    # L2 归一化
    text_emb = F.normalize(text_emb, dim=-1)
    img_emb = F.normalize(img_emb, dim=-1)
    
    # 计算相似度矩阵
    logits = text_emb @ img_emb.T / temperature
    
    # 目标：对角线上的相似度最大
    labels = torch.arange(len(text_emb), device=logits.device)
    
    # 双向对比损失
    loss_t2i = F.cross_entropy(logits, labels)
    loss_i2t = F.cross_entropy(logits.T, labels)
    
    return (loss_t2i + loss_i2t) / 2


class FocalLoss(nn.Module):
    """Focal Loss - 用于处理类别不平衡"""
    
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        """
        Args:
            gamma: focusing 参数
            alpha: 类别权重
            reduction: 'none', 'mean', 'sum'
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            inputs: logits [batch, num_classes]
            targets: 标签 [batch]
            
        Returns:
            Focal Loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            focal_loss = alpha[targets] * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_model(config) -> MultimodalClassifier:
    """
    根据配置创建模型
    
    Args:
        config: 配置对象
        
    Returns:
        MultimodalClassifier 实例
    """
    model = MultimodalClassifier(
        text_encoder_name=config.model.text_encoder,
        image_encoder_name=config.model.image_encoder,
        fusion_method=config.model.fusion_method,
        hidden_dim=config.model.hidden_dim,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout,
        modality_dropout=config.train.modality_dropout,
        freeze_encoders=False
    )
    return model
