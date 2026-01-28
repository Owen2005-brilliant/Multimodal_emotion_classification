"""
配置文件管理模块
"""
import yaml
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    """数据相关配置"""
    data_dir: str = "data"
    train_file: str = "train.txt"
    test_file: str = "test_without_label.txt"
    val_ratio: float = 0.15
    max_text_length: int = 128
    image_size: int = 224
    text_preprocess: str = "t1"  # t0, t1, t2
    image_augment: str = "basic"  # basic, strong
    
    # BLIP Caption 增强
    use_caption: bool = False  # 是否使用 BLIP 生成的 caption
    caption_file: str = "captions.json"  # caption 文件路径


@dataclass 
class ModelConfig:
    """模型相关配置"""
    model_type: str = "multimodal"  # multimodal, clip, clip_adapter
    text_encoder: str = "vinai/bertweet-base"
    image_encoder: str = "google/vit-base-patch16-224"
    fusion_method: str = "gated"  # late, gated, film, mlb, cross_attention
    hidden_dim: int = 512
    num_classes: int = 3
    dropout: float = 0.3
    freeze_encoder_epochs: int = 1
    
    # CLIP 模型配置 (仅当 model_type 为 clip/clip_adapter 时使用)
    clip_model: str = "ViT-B-32"  # CLIP 模型名称
    clip_pretrained: str = "openai"  # 预训练权重来源
    freeze_clip: bool = True  # 是否冻结 CLIP 编码器
    adapter_dim: int = 64  # Adapter 中间维度 (仅 clip_adapter)


@dataclass
class TrainConfig:
    """训练相关配置"""
    seed: int = 406
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 2e-5
    encoder_lr: float = 1e-5
    fusion_lr: float = 5e-5
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 5
    num_workers: int = 4
    
    # Loss 相关
    loss_type: str = "ce"  # ce, weighted_ce, focal
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    
    # 对齐 Loss
    use_align_loss: bool = False
    align_lambda: float = 0.05
    
    # Modality Dropout
    modality_dropout: float = 0.0


@dataclass
class Config:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    
    # 输出相关
    output_dir: str = "outputs"
    experiment_name: str = "default"
    save_checkpoint: bool = True
    log_steps: int = 50


def load_config(config_path: str) -> Config:
    """
    从 YAML 文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Config 对象
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    config = Config()
    
    # 更新 data 配置
    if 'data' in config_dict:
        for key, value in config_dict['data'].items():
            if hasattr(config.data, key):
                setattr(config.data, key, value)
    
    # 更新 model 配置
    if 'model' in config_dict:
        for key, value in config_dict['model'].items():
            if hasattr(config.model, key):
                setattr(config.model, key, value)
    
    # 更新 train 配置
    if 'train' in config_dict:
        for key, value in config_dict['train'].items():
            if hasattr(config.train, key):
                setattr(config.train, key, value)
    
    # 更新顶层配置
    for key in ['output_dir', 'experiment_name', 'save_checkpoint', 'log_steps']:
        if key in config_dict:
            setattr(config, key, config_dict[key])
    
    return config


def save_config(config: Config, save_path: str):
    """
    保存配置到 YAML 文件
    
    Args:
        config: Config 对象
        save_path: 保存路径
    """
    config_dict = {
        'data': {
            'data_dir': config.data.data_dir,
            'train_file': config.data.train_file,
            'test_file': config.data.test_file,
            'val_ratio': config.data.val_ratio,
            'max_text_length': config.data.max_text_length,
            'image_size': config.data.image_size,
            'text_preprocess': config.data.text_preprocess,
            'image_augment': config.data.image_augment,
            'use_caption': config.data.use_caption,
            'caption_file': config.data.caption_file,
        },
        'model': {
            'model_type': config.model.model_type,
            'text_encoder': config.model.text_encoder,
            'image_encoder': config.model.image_encoder,
            'fusion_method': config.model.fusion_method,
            'hidden_dim': config.model.hidden_dim,
            'num_classes': config.model.num_classes,
            'dropout': config.model.dropout,
            'freeze_encoder_epochs': config.model.freeze_encoder_epochs,
            'clip_model': config.model.clip_model,
            'clip_pretrained': config.model.clip_pretrained,
            'freeze_clip': config.model.freeze_clip,
            'adapter_dim': config.model.adapter_dim,
        },
        'train': {
            'seed': config.train.seed,
            'batch_size': config.train.batch_size,
            'num_epochs': config.train.num_epochs,
            'learning_rate': config.train.learning_rate,
            'encoder_lr': config.train.encoder_lr,
            'fusion_lr': config.train.fusion_lr,
            'head_lr': config.train.head_lr,
            'weight_decay': config.train.weight_decay,
            'warmup_ratio': config.train.warmup_ratio,
            'max_grad_norm': config.train.max_grad_norm,
            'early_stopping_patience': config.train.early_stopping_patience,
            'num_workers': config.train.num_workers,
            'loss_type': config.train.loss_type,
            'focal_gamma': config.train.focal_gamma,
            'label_smoothing': config.train.label_smoothing,
            'use_align_loss': config.train.use_align_loss,
            'align_lambda': config.train.align_lambda,
            'modality_dropout': config.train.modality_dropout,
        },
        'output_dir': config.output_dir,
        'experiment_name': config.experiment_name,
        'save_checkpoint': config.save_checkpoint,
        'log_steps': config.log_steps,
    }
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)


def get_default_config() -> Config:
    """获取默认配置"""
    return Config()
