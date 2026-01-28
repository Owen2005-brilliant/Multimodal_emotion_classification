"""
CLIP-Based 多模态分类器
使用预训练的 CLIP 模型进行特征提取
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Any

try:
    import open_clip
    HAS_OPEN_CLIP = True
except ImportError:
    HAS_OPEN_CLIP = False
    print("[Warning] open_clip not installed. CLIP models will not be available.")

from .fusion.gated_fusion import GatedFusion
from .fusion.late_fusion import LateFusion


def _load_openclip_model_and_transforms(clip_model: str, pretrained: str):
    """
    Offline-friendly loader for OpenCLIP.

    Supports:
    - pretrained="openai" (normal online/cached behavior)
    - pretrained="/path/to/model.pt" (local checkpoint)
    """
    if os.path.exists(pretrained):
        # Try: OpenCLIP may accept local paths directly
        try:
            return open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)
        except Exception:
            # Fallback: create model without weights, then load state_dict manually
            model, _, preprocess = open_clip.create_model_and_transforms(clip_model, pretrained=None)
            ckpt = torch.load(pretrained, map_location='cpu')
            if isinstance(ckpt, dict):
                state_dict = ckpt.get('state_dict', ckpt.get('model', ckpt))
            else:
                state_dict = ckpt
            if isinstance(state_dict, dict):
                cleaned = {}
                for k, v in state_dict.items():
                    nk = k
                    if nk.startswith('module.'):
                        nk = nk[len('module.'):]
                    cleaned[nk] = v
                state_dict = cleaned
            model.load_state_dict(state_dict, strict=False)
            return model, None, preprocess
    return open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)


class CLIPClassifier(nn.Module):
    """
    CLIP-Based 分类器
    
    使用 OpenCLIP 提取图文特征，然后通过融合模块进行分类
    """
    
    def __init__(
        self,
        clip_model: str = 'ViT-B-32',
        pretrained: str = 'openai',
        fusion_method: str = 'gated',
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.3,
        freeze_clip: bool = True
    ):
        """
        Args:
            clip_model: CLIP 模型名称
            pretrained: 预训练权重来源
            fusion_method: 融合方法 ('late', 'gated')
            hidden_dim: 隐藏层维度
            num_classes: 类别数
            dropout: Dropout 率
            freeze_clip: 是否冻结 CLIP 参数
        """
        super().__init__()
        
        if not HAS_OPEN_CLIP:
            raise ImportError("open_clip is required for CLIPClassifier. Install with: pip install open-clip-torch")
        
        self.clip_model_name = clip_model
        self.freeze_clip = freeze_clip
        
        # 加载 CLIP 模型
        self.clip, _, self.preprocess = _load_openclip_model_and_transforms(
            clip_model, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_model)
        
        # 获取 CLIP 特征维度
        self.clip_dim = self.clip.visual.output_dim
        
        # 冻结 CLIP
        if freeze_clip:
            for param in self.clip.parameters():
                param.requires_grad = False
        
        # 融合模块
        if fusion_method == 'gated':
            self.fusion = GatedFusion(
                self.clip_dim, self.clip_dim, hidden_dim, num_classes, dropout
            )
        elif fusion_method == 'late':
            self.fusion = LateFusion(
                self.clip_dim, self.clip_dim, hidden_dim, num_classes, dropout
            )
        else:
            # 简单 MLP
            self.fusion = nn.Sequential(
                nn.Linear(self.clip_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes)
            )
        
        self.fusion_method = fusion_method
    
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        编码文本
        
        Args:
            texts: 文本列表
            
        Returns:
            文本特征 [batch, clip_dim]
        """
        tokens = self.tokenizer(texts)
        if torch.cuda.is_available():
            tokens = tokens.cuda()
        
        with torch.no_grad() if self.freeze_clip else torch.enable_grad():
            text_features = self.clip.encode_text(tokens)
        
        return text_features
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        编码图像
        
        Args:
            images: 图像 tensor [batch, 3, H, W]
            
        Returns:
            图像特征 [batch, clip_dim]
        """
        with torch.no_grad() if self.freeze_clip else torch.enable_grad():
            image_features = self.clip.encode_image(images)
        
        return image_features
    
    def forward(
        self,
        images: torch.Tensor,
        texts: Optional[List[str]] = None,
        text_features: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            images: 图像 tensor [batch, 3, H, W]
            texts: 文本列表（与 text_features 二选一）
            text_features: 预计算的文本特征（与 texts 二选一）
            return_features: 是否返回中间特征
            
        Returns:
            包含以下键的字典:
            - logits: [batch, num_classes]
            - text_features: [batch, clip_dim] (如果 return_features=True)
            - image_features: [batch, clip_dim] (如果 return_features=True)
        """
        # 编码图像
        img_features = self.encode_image(images)
        
        # 编码文本（如果没有预计算）
        if text_features is None:
            if texts is None:
                raise ValueError("Either texts or text_features must be provided")
            text_features = self.encode_text(texts)
        
        # 归一化（CLIP 标准做法）
        img_features = F.normalize(img_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # 融合
        if self.fusion_method in ['gated', 'late']:
            logits = self.fusion(text_features, img_features)
        else:
            combined = torch.cat([text_features, img_features], dim=-1)
            logits = self.fusion(combined)
        
        # 构建输出
        output = {'logits': logits}
        
        if return_features:
            output['text_features'] = text_features
            output['image_features'] = img_features
        
        return output


class CLIPZeroShot(nn.Module):
    """
    CLIP Zero-shot 分类器
    
    使用预定义的情感 prompt 进行零样本分类
    """
    
    def __init__(
        self,
        clip_model: str = 'ViT-B-32',
        pretrained: str = 'openai',
        prompts: Optional[List[str]] = None
    ):
        """
        Args:
            clip_model: CLIP 模型名称
            pretrained: 预训练权重来源
            prompts: 情感 prompt 列表（按 negative, neutral, positive 顺序）
        """
        super().__init__()
        
        if not HAS_OPEN_CLIP:
            raise ImportError("open_clip is required for CLIPZeroShot")
        
        # 加载 CLIP 模型
        self.clip, _, self.preprocess = _load_openclip_model_and_transforms(
            clip_model, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_model)
        
        # 冻结参数
        for param in self.clip.parameters():
            param.requires_grad = False
        
        # 默认情感 prompt
        if prompts is None:
            prompts = [
                "a photo expressing negative sentiment, sadness, anger, or disappointment",
                "a photo expressing neutral sentiment, no strong emotion",
                "a photo expressing positive sentiment, happiness, joy, or excitement"
            ]
        
        self.prompts = prompts
        
        # 预计算 prompt 特征
        self.register_buffer('prompt_features', self._encode_prompts(prompts))
    
    def _encode_prompts(self, prompts: List[str]) -> torch.Tensor:
        """编码 prompt"""
        tokens = self.tokenizer(prompts)
        with torch.no_grad():
            features = self.clip.encode_text(tokens)
            features = F.normalize(features, dim=-1)
        return features
    
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            images: 图像 tensor [batch, 3, H, W]
            
        Returns:
            包含以下键的字典:
            - logits: [batch, num_classes] 相似度分数
            - predictions: [batch] 预测类别
        """
        # 编码图像
        with torch.no_grad():
            img_features = self.clip.encode_image(images)
            img_features = F.normalize(img_features, dim=-1)
        
        # 计算与 prompt 的相似度
        similarity = img_features @ self.prompt_features.T  # [batch, num_classes]
        
        return {
            'logits': similarity * 100,  # 缩放到更大范围
            'predictions': similarity.argmax(dim=-1)
        }


class CLIPWithAdapter(nn.Module):
    """
    CLIP + Adapter 微调
    
    在冻结的 CLIP 上添加轻量级 Adapter 进行微调
    """
    
    def __init__(
        self,
        clip_model: str = 'ViT-B-32',
        pretrained: str = 'openai',
        adapter_dim: int = 64,
        num_classes: int = 3,
        dropout: float = 0.1
    ):
        """
        Args:
            clip_model: CLIP 模型名称
            pretrained: 预训练权重来源
            adapter_dim: Adapter 中间维度
            num_classes: 类别数
            dropout: Dropout 率
        """
        super().__init__()
        
        if not HAS_OPEN_CLIP:
            raise ImportError("open_clip is required for CLIPWithAdapter")
        
        # 加载 CLIP 模型
        self.clip, _, self.preprocess = _load_openclip_model_and_transforms(
            clip_model, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_model)
        
        # 冻结 CLIP
        for param in self.clip.parameters():
            param.requires_grad = False
        
        clip_dim = self.clip.visual.output_dim
        
        # Text Adapter
        self.text_adapter = nn.Sequential(
            nn.Linear(clip_dim, adapter_dim),
            nn.ReLU(),
            nn.Linear(adapter_dim, clip_dim)
        )
        
        # Image Adapter
        self.image_adapter = nn.Sequential(
            nn.Linear(clip_dim, adapter_dim),
            nn.ReLU(),
            nn.Linear(adapter_dim, clip_dim)
        )
        
        # 融合 + 分类
        self.fusion = nn.Sequential(
            nn.Linear(clip_dim * 2, clip_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(clip_dim, num_classes)
        )
        
        # 初始化 Adapter（接近恒等映射）
        for adapter in [self.text_adapter, self.image_adapter]:
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
    
    def forward(
        self,
        images: torch.Tensor,
        texts: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        """
        # CLIP 编码
        with torch.no_grad():
            tokens = self.tokenizer(texts)
            if images.is_cuda:
                tokens = tokens.cuda()
            
            text_features = self.clip.encode_text(tokens)
            img_features = self.clip.encode_image(images)
        
        # Adapter（残差连接）
        text_features = text_features + self.text_adapter(text_features)
        img_features = img_features + self.image_adapter(img_features)
        
        # 归一化
        text_features = F.normalize(text_features, dim=-1)
        img_features = F.normalize(img_features, dim=-1)
        
        # 融合 + 分类
        combined = torch.cat([text_features, img_features], dim=-1)
        logits = self.fusion(combined)
        
        return {'logits': logits}
