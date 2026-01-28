"""
文本编码器模块
支持多种预训练模型
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple
from transformers import AutoModel, AutoConfig


# 支持的文本编码器
SUPPORTED_TEXT_ENCODERS = {
    'bertweet': 'vinai/bertweet-base',
    'twitter-roberta': 'cardiffnlp/twitter-roberta-base-sentiment',
    'roberta': 'roberta-base',
    'deberta': 'microsoft/deberta-v3-base',
    'bert': 'bert-base-uncased',
}


class TextEncoder(nn.Module):
    """文本编码器"""
    
    def __init__(
        self,
        model_name: str = 'vinai/bertweet-base',
        output_dim: Optional[int] = None,
        pooling: str = 'cls',  # 'cls', 'mean', 'max'
        freeze: bool = False
    ):
        """
        Args:
            model_name: 预训练模型名称或路径
            output_dim: 输出维度（None 表示使用原始维度）
            pooling: 池化方式
            freeze: 是否冻结参数
        """
        super().__init__()
        
        self.model_name = model_name
        self.pooling = pooling
        
        # 加载预训练模型
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        
        self.hidden_size = self.config.hidden_size
        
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
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_sequence: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            return_sequence: 是否返回完整序列（用于 token-level cross-attention）
            
        Returns:
            如果 return_sequence=False: [batch, hidden_size] 或 [batch, output_dim]
            如果 return_sequence=True: ([batch, seq_len, hidden_size], [batch, hidden_size])
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        last_hidden_state = outputs.last_hidden_state  # [batch, seq_len, hidden]
        
        # 池化
        if self.pooling == 'cls':
            pooled = last_hidden_state[:, 0, :]  # [batch, hidden]
        elif self.pooling == 'mean':
            # 只对非 padding 的 token 做平均
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        elif self.pooling == 'max':
            # 只对非 padding 的 token 做 max
            mask = attention_mask.unsqueeze(-1).float()
            last_hidden_state = last_hidden_state.masked_fill(mask == 0, -1e9)
            pooled = last_hidden_state.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
        
        # 投影
        if self.proj is not None:
            pooled = self.proj(pooled)
            if return_sequence:
                # 也需要投影序列输出
                last_hidden_state = self.proj(last_hidden_state)
        
        if return_sequence:
            return last_hidden_state, pooled
        else:
            return pooled
    
    def get_output_dim(self) -> int:
        """获取输出维度"""
        return self.output_dim


class TextOnlyClassifier(nn.Module):
    """仅文本分类器（用于单模态基线）"""
    
    def __init__(
        self,
        model_name: str = 'vinai/bertweet-base',
        num_classes: int = 3,
        dropout: float = 0.3
    ):
        """
        Args:
            model_name: 预训练模型名称
            num_classes: 类别数
            dropout: Dropout 率
        """
        super().__init__()
        
        self.encoder = TextEncoder(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.output_dim, num_classes)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            
        Returns:
            logits: [batch, num_classes]
        """
        features = self.encoder(input_ids, attention_mask)
        features = self.dropout(features)
        logits = self.classifier(features)
        return logits


def get_text_encoder(
    model_name: str = 'bertweet',
    output_dim: Optional[int] = None,
    **kwargs
) -> TextEncoder:
    """
    获取文本编码器
    
    Args:
        model_name: 模型名称（简称或完整路径）
        output_dim: 输出维度
        **kwargs: 其他参数
        
    Returns:
        TextEncoder 实例
    """
    # 如果是简称，转换为完整路径
    if model_name in SUPPORTED_TEXT_ENCODERS:
        model_name = SUPPORTED_TEXT_ENCODERS[model_name]
    
    return TextEncoder(model_name, output_dim=output_dim, **kwargs)
