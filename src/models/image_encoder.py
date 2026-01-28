"""
图像编码器模块
支持多种预训练模型
"""
import os
import torch
import torch.nn as nn
from typing import Optional, Tuple
import timm
from transformers import AutoModel, AutoConfig, ViTModel


# 支持的图像编码器
SUPPORTED_IMAGE_ENCODERS = {
    'vit': 'google/vit-base-patch16-224',
    'swin': 'microsoft/swin-tiny-patch4-window7-224',
    'resnet50': 'resnet50',
    'resnet101': 'resnet101',
    'efficientnet': 'efficientnet_b0',
}


class ImageEncoder(nn.Module):
    """图像编码器"""
    
    def __init__(
        self,
        model_name: str = 'google/vit-base-patch16-224',
        output_dim: Optional[int] = None,
        pretrained: bool = True,
        freeze: bool = False
    ):
        """
        Args:
            model_name: 预训练模型名称或路径
            output_dim: 输出维度（None 表示使用原始维度）
            pretrained: 是否使用预训练权重
            freeze: 是否冻结参数
        """
        super().__init__()
        
        self.model_name = model_name
        self.use_transformers = 'vit' in model_name.lower() or 'swin' in model_name.lower()

        # -----------------------------
        # Offline-friendly local loading
        #
        # Support:
        # 1) HuggingFace local dir path (contains config.json): model_name="./pretrained_models/google_vit-base-patch16-224"
        # 2) timm local weights file: model_name="./pretrained_models/resnet50.pth"
        # 3) timm "arch@weights": model_name="resnet50@./pretrained_models/resnet50.pth"
        # -----------------------------

        # timm local weights file / arch@weights
        arch_name: Optional[str] = None
        weight_path: Optional[str] = None
        if '@' in model_name:
            maybe_arch, maybe_path = model_name.split('@', 1)
            if maybe_arch and maybe_path and os.path.isfile(maybe_path):
                arch_name = maybe_arch
                weight_path = maybe_path
        elif os.path.isfile(model_name) and os.path.splitext(model_name)[1].lower() in {'.pt', '.pth'}:
            weight_path = model_name
            # infer arch from filename stem (e.g., resnet50.pth -> resnet50)
            arch_name = os.path.splitext(os.path.basename(model_name))[0]

        if weight_path is not None and arch_name is not None:
            # Load timm model from local checkpoint (no network)
            self.encoder = timm.create_model(
                arch_name,
                pretrained=False,
                num_classes=0  # remove classifier head
            )
            ckpt = torch.load(weight_path, map_location='cpu')
            if isinstance(ckpt, dict):
                state_dict = ckpt.get('state_dict', ckpt.get('model', ckpt))
            else:
                state_dict = ckpt
            # strip possible prefixes
            if isinstance(state_dict, dict):
                cleaned = {}
                for k, v in state_dict.items():
                    nk = k
                    if nk.startswith('module.'):
                        nk = nk[len('module.'):]
                    cleaned[nk] = v
                state_dict = cleaned
            self.encoder.load_state_dict(state_dict, strict=False)
            self.hidden_size = self.encoder.num_features
            # treat as timm branch in forward
            self.use_transformers = False
            self.model_name = arch_name
        elif self.use_transformers and ('/' in model_name or os.path.isdir(model_name)):
            # HuggingFace model name or local directory
            self.encoder = AutoModel.from_pretrained(model_name)
            self.hidden_size = self.encoder.config.hidden_size
        else:
            # timm model (will require network if pretrained=True and weights not cached)
            self.encoder = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0  # 移除分类头
            )
            # 获取特征维度
            self.hidden_size = self.encoder.num_features
        
        # 输出投影层
        if output_dim is not None and output_dim != self.hidden_size:
            self.proj = nn.Linear(self.hidden_size, output_dim)
            self.output_dim = output_dim
        else:
            self.proj = None
            self.output_dim = self.hidden_size
        
        # 是否冻结
        if freeze:
            self.freeze()
    
    def freeze(self):
        """冻结编码器参数"""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze(self):
        """解冻编码器参数"""
        for param in self.encoder.parameters():
            param.requires_grad = True
    
    def forward(
        self,
        images: torch.Tensor,
        return_sequence: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            images: [batch, 3, H, W]
            return_sequence: 是否返回完整序列（用于 patch-level cross-attention）
            
        Returns:
            如果 return_sequence=False: [batch, hidden_size] 或 [batch, output_dim]
            如果 return_sequence=True: ([batch, num_patches, hidden_size], [batch, hidden_size])
        """
        if self.use_transformers and '/' in self.model_name:
            outputs = self.encoder(images, return_dict=True)
            
            if hasattr(outputs, 'last_hidden_state'):
                last_hidden_state = outputs.last_hidden_state  # [batch, num_patches+1, hidden]
                pooled = last_hidden_state[:, 0, :]  # [CLS] token
            else:
                pooled = outputs.pooler_output
                last_hidden_state = None
        else:
            # timm 模型
            pooled = self.encoder(images)  # [batch, hidden]
            last_hidden_state = None
        
        # 投影
        if self.proj is not None:
            pooled = self.proj(pooled)
            if return_sequence and last_hidden_state is not None:
                last_hidden_state = self.proj(last_hidden_state)
        
        if return_sequence and last_hidden_state is not None:
            return last_hidden_state, pooled
        else:
            return pooled
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self.output_dim


class ImageOnlyClassifier(nn.Module):
    """仅图像分类器（用于单模态基线）"""
    
    def __init__(
        self,
        model_name: str = 'google/vit-base-patch16-224',
        num_classes: int = 3,
        dropout: float = 0.3,
        pretrained: bool = True
    ):
        """
        Args:
            model_name: 预训练模型名称
            num_classes: 类别数
            dropout: Dropout 率
            pretrained: 是否使用预训练权重
        """
        super().__init__()
        
        self.encoder = ImageEncoder(model_name, pretrained=pretrained)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.output_dim, num_classes)
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            images: [batch, 3, H, W]
            
        Returns:
            logits: [batch, num_classes]
        """
        features = self.encoder(images)
        features = self.dropout(features)
        logits = self.classifier(features)
        return logits


def get_image_encoder(
    model_name: str = 'vit',
    output_dim: Optional[int] = None,
    **kwargs
) -> ImageEncoder:
    """
    获取图像编码器
    
    Args:
        model_name: 模型名称（简称或完整路径）
        output_dim: 输出维度
        **kwargs: 其他参数
        
    Returns:
        ImageEncoder 实例
    """
    # 如果是简称，转换为完整路径
    if model_name in SUPPORTED_IMAGE_ENCODERS:
        model_name = SUPPORTED_IMAGE_ENCODERS[model_name]
    
    return ImageEncoder(model_name, output_dim=output_dim, **kwargs)
