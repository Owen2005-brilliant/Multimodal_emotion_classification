from .late_fusion import LateFusion
from .gated_fusion import GatedFusion
from .film import FiLM
from .mlb import MLB, MFB
from .cross_attention import CrossModalAttention, SimpleCrossAttention

__all__ = [
    'LateFusion',
    'GatedFusion',
    'FiLM',
    'MLB',
    'MFB',
    'CrossModalAttention',
    'SimpleCrossAttention'
]


def get_fusion_module(
    fusion_type: str,
    text_dim: int,
    img_dim: int,
    hidden_dim: int = 512,
    num_classes: int = 3,
    dropout: float = 0.3,
    **kwargs
):
    """
    获取融合模块
    
    Args:
        fusion_type: 融合类型 ('late', 'gated', 'film', 'mlb', 'mfb', 'cross_attention')
        text_dim: 文本特征维度
        img_dim: 图像特征维度
        hidden_dim: 隐藏层维度
        num_classes: 类别数
        dropout: Dropout 率
        
    Returns:
        融合模块实例
    """
    fusion_type = fusion_type.lower()
    
    if fusion_type == 'late':
        return LateFusion(text_dim, img_dim, hidden_dim, num_classes, dropout)
    elif fusion_type == 'gated':
        return GatedFusion(text_dim, img_dim, hidden_dim, num_classes, dropout)
    elif fusion_type == 'film':
        return FiLM(text_dim, img_dim, hidden_dim, num_classes, dropout)
    elif fusion_type == 'mlb':
        return MLB(text_dim, img_dim, hidden_dim, num_classes, dropout)
    elif fusion_type == 'mfb':
        return MFB(text_dim, img_dim, hidden_dim, num_classes, dropout=dropout, **kwargs)
    elif fusion_type == 'cross_attention':
        return SimpleCrossAttention(text_dim, img_dim, hidden_dim, num_classes, dropout)
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}. Choose from: late, gated, film, mlb, mfb, cross_attention")
