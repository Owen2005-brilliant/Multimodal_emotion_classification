"""
训练脚本
支持多种模型配置和训练策略
"""
import os
import sys
import argparse
import json
from datetime import datetime
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.seed import set_seed
from src.utils.config import load_config, save_config, Config, get_default_config
from src.utils.metrics import compute_metrics, get_classification_report, EarlyStopping
from src.utils.logger import TrainingLogger
from src.data.dataset import (
    create_dataloaders, 
    create_kfold_dataloaders,
    load_data_from_file,
    get_class_weights,
    load_captions
)
from src.models.multimodal import MultimodalClassifier, FocalLoss, contrastive_align_loss
from src.models.text_encoder import TextOnlyClassifier
from src.models.image_encoder import ImageOnlyClassifier
from src.models.clip_model import CLIPClassifier, CLIPWithAdapter


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    criterion: nn.Module,
    device: torch.device,
    config: Config,
    epoch: int,
    is_clip_model: bool = False,
    is_text_only: bool = False,
    is_image_only: bool = False
) -> Tuple[float, Dict]:
    """
    训练一个 epoch
    
    Args:
        model: 模型
        dataloader: 数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        criterion: 损失函数
        device: 设备
        config: 配置
        epoch: 当前 epoch
        is_clip_model: 是否为 CLIP 模型
        is_text_only: 是否为仅文本模型
        is_image_only: 是否为仅图像模型
        
    Returns:
        (平均损失, 指标字典)
    """
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        labels = batch['label'].to(device)
        
        # 前向传播
        optimizer.zero_grad()
        
        if is_text_only:
            # Text-Only 模型
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        elif is_image_only:
            # Image-Only 模型
            images = batch['image'].to(device)
            logits = model(images)
        elif is_clip_model:
            # CLIP 模型使用原始文本
            images = batch['image'].to(device)
            raw_texts = batch['raw_text']  # List[str]
            output = model(images=images, texts=raw_texts)
            logits = output['logits']
        else:
            # 标准多模态模型使用 token ids
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            text_missing = batch['text_missing'].to(device)
            image_missing = batch['image_missing'].to(device)
            
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images,
                text_missing=text_missing,
                image_missing=image_missing,
                return_features=config.train.use_align_loss
            )
            logits = output['logits']
        
        # 计算损失
        cls_loss = criterion(logits, labels)
        loss = cls_loss
        
        # 添加对齐损失（如果启用，仅对标准多模态模型）
        if not is_clip_model and not is_text_only and not is_image_only:
            if config.train.use_align_loss and 'text_features' in output:
                align_loss = contrastive_align_loss(
                    output['text_features'],
                    output['image_features']
                )
                loss = loss + config.train.align_lambda * align_loss
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if config.train.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        # 记录
        total_loss += loss.item()
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
        })
    
    # 计算指标
    avg_loss = total_loss / len(dataloader)
    metrics = compute_metrics(all_preds, all_labels)
    
    return avg_loss, metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    is_clip_model: bool = False,
    is_text_only: bool = False,
    is_image_only: bool = False
) -> Tuple[float, Dict]:
    """
    评估模型
    
    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        device: 设备
        is_clip_model: 是否为 CLIP 模型
        is_text_only: 是否为仅文本模型
        is_image_only: 是否为仅图像模型
        
    Returns:
        (平均损失, 指标字典)
    """
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        labels = batch['label'].to(device)
        
        if is_text_only:
            # Text-Only 模型
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        elif is_image_only:
            # Image-Only 模型
            images = batch['image'].to(device)
            logits = model(images)
        elif is_clip_model:
            # CLIP 模型使用原始文本
            images = batch['image'].to(device)
            raw_texts = batch['raw_text']
            output = model(images=images, texts=raw_texts)
            logits = output['logits']
        else:
            # 标准多模态模型
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            text_missing = batch['text_missing'].to(device)
            image_missing = batch['image_missing'].to(device)
            
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images,
                text_missing=text_missing,
                image_missing=image_missing
            )
            logits = output['logits']
        
        loss = criterion(logits, labels)
        
        # 记录
        total_loss += loss.item()
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    avg_loss = total_loss / len(dataloader)
    metrics = compute_metrics(all_preds, all_labels)
    
    return avg_loss, metrics


def train(config: Config):
    """
    完整训练流程
    
    Args:
        config: 配置对象
    """
    # 设置随机种子
    set_seed(config.train.seed)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建输出目录
    output_dir = os.path.join(config.output_dir, config.experiment_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化日志
    logger = TrainingLogger(config.output_dir, config.experiment_name)
    logger.info(f"Config: {config}")
    
    # 保存配置
    save_config(config, os.path.join(output_dir, 'config.yaml'))
    
    # 检测是否为 CLIP 模型
    is_clip_model = config.model.model_type in ['clip', 'clip_adapter']
    
    # 加载分词器（CLIP 模型使用自带的 tokenizer，这里仍然加载一个用于数据预处理）
    logger.info(f"Loading tokenizer: {config.model.text_encoder}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model.text_encoder)
    except Exception as e:
        logger.warning(f"Failed to load tokenizer from local path: {e}")
        logger.info("Trying to load from HuggingFace model name...")
        # 尝试从原始模型名加载（如果是本地路径，提取模型名）
        model_name = config.model.text_encoder
        if '/' in model_name and not os.path.isdir(model_name):
            # 可能是本地路径，尝试提取模型名
            parts = model_name.replace('\\', '/').split('/')
            if 'pretrained_models' in parts:
                # 提取模型名：pretrained_models/microsoft_deberta-v3-base -> microsoft/deberta-v3-base
                model_name = parts[-1].replace('_', '/')
                if 'microsoft' in model_name and 'deberta' in model_name:
                    model_name = 'microsoft/deberta-v3-base'
                elif 'vinai' in model_name and 'bertweet' in model_name:
                    model_name = 'vinai/bertweet-base'
                elif 'cardiffnlp' in model_name:
                    model_name = 'cardiffnlp/twitter-roberta-base-sentiment'
                elif 'roberta' in model_name and 'base' in model_name:
                    model_name = 'roberta-base'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 创建数据加载器
    logger.info("Creating dataloaders...")
    logger.info(f"  - Use caption: {config.data.use_caption}")
    logger.info(f"  - Return raw text (for CLIP): {is_clip_model}")
    
    train_loader, val_loader, data_info = create_dataloaders(
        data_dir=config.data.data_dir,
        train_file=config.data.train_file,
        tokenizer=tokenizer,
        text_preprocess_mode=config.data.text_preprocess,
        image_augment_type=config.data.image_augment,
        max_length=config.data.max_text_length,
        image_size=config.data.image_size,
        batch_size=config.train.batch_size,
        val_ratio=config.data.val_ratio,
        seed=config.train.seed,
        num_workers=config.train.num_workers,
        use_caption=config.data.use_caption,
        caption_file=config.data.caption_file if config.data.use_caption else None,
        return_raw_text=is_clip_model
    )
    
    logger.info(f"Train size: {data_info['train_size']}, Val size: {data_info['val_size']}")
    logger.info(f"Train label distribution: {data_info['train_label_dist']}")
    
    # 创建模型
    logger.info(f"Creating model: type={config.model.model_type}")
    
    # 判断是否为单模态模型
    is_text_only = config.model.model_type == 'text_only'
    is_image_only = config.model.model_type == 'image_only'
    is_single_modal = is_text_only or is_image_only
    
    if config.model.model_type == 'text_only':
        # Text-Only 分类器
        logger.info(f"  - Text encoder: {config.model.text_encoder}")
        model = TextOnlyClassifier(
            model_name=config.model.text_encoder,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout
        )
    elif config.model.model_type == 'image_only':
        # Image-Only 分类器
        logger.info(f"  - Image encoder: {config.model.image_encoder}")
        model = ImageOnlyClassifier(
            model_name=config.model.image_encoder,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout
        )
    elif config.model.model_type == 'clip':
        # CLIP 分类器
        logger.info(f"  - CLIP model: {config.model.clip_model}")
        logger.info(f"  - CLIP pretrained: {config.model.clip_pretrained}")
        logger.info(f"  - Freeze CLIP: {config.model.freeze_clip}")
        model = CLIPClassifier(
            clip_model=config.model.clip_model,
            pretrained=config.model.clip_pretrained,
            fusion_method=config.model.fusion_method,
            hidden_dim=config.model.hidden_dim,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout,
            freeze_clip=config.model.freeze_clip
        )
    elif config.model.model_type == 'clip_adapter':
        # CLIP + Adapter
        logger.info(f"  - CLIP model: {config.model.clip_model}")
        logger.info(f"  - Adapter dim: {config.model.adapter_dim}")
        model = CLIPWithAdapter(
            clip_model=config.model.clip_model,
            pretrained=config.model.clip_pretrained,
            adapter_dim=config.model.adapter_dim,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout
        )
    else:
        # 标准多模态模型
        logger.info(f"  - Fusion method: {config.model.fusion_method}")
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
    
    model = model.to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # 创建损失函数
    if config.train.loss_type == 'weighted_ce':
        # 加载数据获取类别权重
        train_data = load_data_from_file(config.data.train_file)
        class_weights = get_class_weights(train_data).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.train.label_smoothing)
        logger.info(f"Using Weighted CE Loss with weights: {class_weights}")
    elif config.train.loss_type == 'focal':
        train_data = load_data_from_file(config.data.train_file)
        class_weights = get_class_weights(train_data).to(device)
        criterion = FocalLoss(gamma=config.train.focal_gamma, alpha=class_weights)
        logger.info(f"Using Focal Loss with gamma={config.train.focal_gamma}")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)
        logger.info("Using standard Cross Entropy Loss")
    
    # 创建优化器
    if is_clip_model or is_single_modal:
        # CLIP 模型和单模态模型使用简单的参数分组
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.train.encoder_lr if is_single_modal else config.train.fusion_lr,
            weight_decay=config.train.weight_decay
        )
    else:
        # 标准多模态模型使用分层学习率
        param_groups = model.get_param_groups(
            encoder_lr=config.train.encoder_lr,
            fusion_lr=config.train.fusion_lr,
            head_lr=config.train.head_lr
        )
        optimizer = AdamW(param_groups, weight_decay=config.train.weight_decay)
    
    # 创建学习率调度器
    total_steps = len(train_loader) * config.train.num_epochs
    warmup_steps = int(total_steps * config.train.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # 早停
    early_stopping = EarlyStopping(
        patience=config.train.early_stopping_patience,
        mode='max'
    )
    
    # 训练循环
    best_val_f1 = 0
    training_history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_macro_f1": [],
        "val_macro_f1": [],
        "val_accuracy": [],
    }
    
    for epoch in range(1, config.train.num_epochs + 1):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch}/{config.train.num_epochs}")
        logger.info(f"{'='*50}")
        
        # 冻结/解冻编码器（仅对标准多模态模型）
        if not is_clip_model and not is_single_modal:
            if epoch <= config.model.freeze_encoder_epochs:
                model.freeze_encoders()
                logger.info("Encoders frozen")
            else:
                model.unfreeze_encoders()
                logger.info("Encoders unfrozen")
        
        # 训练
        train_loss, train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, config, epoch,
            is_clip_model=is_clip_model,
            is_text_only=is_text_only,
            is_image_only=is_image_only
        )
        
        # 验证
        val_loss, val_metrics = evaluate(
            model, val_loader, criterion, device, 
            is_clip_model=is_clip_model,
            is_text_only=is_text_only,
            is_image_only=is_image_only
        )
        
        # 记录
        logger.log_epoch(epoch, train_loss, train_metrics, val_loss, val_metrics)
        # 记录训练历史（用于后续绘图）
        training_history["epochs"].append(epoch)
        training_history["train_loss"].append(float(train_loss))
        training_history["val_loss"].append(float(val_loss))
        training_history["train_macro_f1"].append(float(train_metrics.get("macro_f1", 0.0)))
        training_history["val_macro_f1"].append(float(val_metrics.get("macro_f1", 0.0)))
        training_history["val_accuracy"].append(float(val_metrics.get("accuracy", 0.0)))
        
        # 保存最佳模型
        if val_metrics['macro_f1'] > best_val_f1:
            best_val_f1 = val_metrics['macro_f1']
            if config.save_checkpoint:
                checkpoint_path = os.path.join(output_dir, 'best_model.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_f1': best_val_f1,
                    'val_acc': val_metrics['accuracy'],
                    'config': config
                }, checkpoint_path)
                logger.info(f"Saved best model with F1={best_val_f1:.4f}")
        
        # 早停检查
        if early_stopping(val_metrics['macro_f1'], model):
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
    
    # 加载最佳模型
    if config.save_checkpoint:
        checkpoint = torch.load(os.path.join(output_dir, 'best_model.pt'))
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    # 最终评估
    logger.info("\nFinal Evaluation:")
    val_loss, val_metrics = evaluate(
        model, val_loader, criterion, device, 
        is_clip_model=is_clip_model,
        is_text_only=is_text_only,
        is_image_only=is_image_only
    )
    logger.info(f"Val Loss: {val_loss:.4f}")
    logger.info(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
    logger.info(f"Val Macro-F1: {val_metrics['macro_f1']:.4f}")
    

    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in val_loader:
            labels = batch['label']
            
            if is_text_only:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
            elif is_image_only:
                images = batch['image'].to(device)
                logits = model(images)
            elif is_clip_model:
                images = batch['image'].to(device)
                raw_texts = batch['raw_text']
                output = model(images=images, texts=raw_texts)
                logits = output['logits']
            else:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                output = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
                logits = output['logits']
            
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    report = get_classification_report(all_preds, all_labels)
    logger.info(f"\nClassification Report:\n{report}")
    
    # 保存最终结果
    results = {
        'best_val_f1': best_val_f1,
        'final_val_metrics': val_metrics,
        'training_history': training_history,
        'config': {
            'text_encoder': config.model.text_encoder,
            'image_encoder': config.model.image_encoder,
            'fusion_method': config.model.fusion_method,
            'model_type': config.model.model_type,
            'text_preprocess': config.data.text_preprocess,
            'image_augment': config.data.image_augment,
            'loss_type': config.train.loss_type,
            'modality_dropout': config.train.modality_dropout,
            'use_align_loss': config.train.use_align_loss,
            'align_lambda': config.train.align_lambda,
        }
    }
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.close()
    
    return model, val_metrics


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Train multimodal sentiment classifier')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name')
    
    # 可覆盖的参数
    parser.add_argument('--model_type', type=str, default=None, 
                        choices=['multimodal', 'text_only', 'image_only', 'clip', 'clip_adapter'],
                        help='Model type: multimodal, text_only, image_only, clip, or clip_adapter')
    parser.add_argument('--text_encoder', type=str, default=None)
    parser.add_argument('--image_encoder', type=str, default=None)
    parser.add_argument('--fusion_method', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--text_preprocess', type=str, default=None)
    parser.add_argument('--image_augment', type=str, default=None)
    parser.add_argument('--loss_type', type=str, default=None)
    parser.add_argument('--modality_dropout', type=float, default=None)
    parser.add_argument('--use_align_loss', action='store_true')
    parser.add_argument('--align_lambda', type=float, default=None, help='Alignment loss weight (0.05 or 0.1)')
    parser.add_argument('--early_stopping_patience', type=int, default=None, help='Early stopping patience (default: 5)')
    parser.add_argument('--seed', type=int, default=None)
    
    # BLIP Caption 相关
    parser.add_argument('--use_caption', action='store_true', help='Use BLIP generated captions')
    parser.add_argument('--caption_file', type=str, default=None, help='Path to captions.json')
    
    # CLIP 相关
    parser.add_argument('--clip_model', type=str, default=None, help='CLIP model name')
    parser.add_argument('--clip_pretrained', type=str, default=None, help='CLIP pretrained weights')
    parser.add_argument('--freeze_clip', action='store_true', help='Freeze CLIP encoders')
    parser.add_argument('--no_freeze_clip', action='store_true', help='Unfreeze CLIP encoders')
    
    args = parser.parse_args()
    
    # 加载配置
    if args.config:
        config = load_config(args.config)
    else:
        config = get_default_config()
    
    # 覆盖参数
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    if args.model_type:
        config.model.model_type = args.model_type
    if args.text_encoder:
        config.model.text_encoder = args.text_encoder
    if args.image_encoder:
        config.model.image_encoder = args.image_encoder
    if args.fusion_method:
        config.model.fusion_method = args.fusion_method
    if args.batch_size:
        config.train.batch_size = args.batch_size
    if args.num_epochs:
        config.train.num_epochs = args.num_epochs
    if args.learning_rate:
        config.train.learning_rate = args.learning_rate
    if args.text_preprocess:
        config.data.text_preprocess = args.text_preprocess
    if args.image_augment:
        config.data.image_augment = args.image_augment
    if args.loss_type:
        config.train.loss_type = args.loss_type
    if args.modality_dropout is not None:
        config.train.modality_dropout = args.modality_dropout
    if args.use_align_loss:
        config.train.use_align_loss = True
    if args.align_lambda is not None:
        config.train.align_lambda = args.align_lambda
    if args.early_stopping_patience is not None:
        config.train.early_stopping_patience = args.early_stopping_patience
    if args.seed:
        config.train.seed = args.seed
    
    # BLIP Caption 相关
    if args.use_caption:
        config.data.use_caption = True
    if args.caption_file:
        config.data.caption_file = args.caption_file
    
    # CLIP 相关
    if args.clip_model:
        config.model.clip_model = args.clip_model
    if args.clip_pretrained:
        config.model.clip_pretrained = args.clip_pretrained
    if args.freeze_clip:
        config.model.freeze_clip = True
    if args.no_freeze_clip:
        config.model.freeze_clip = False
    
    if config.experiment_name == 'default':
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if config.model.model_type in ['clip', 'clip_adapter']:
            config.experiment_name = f"{config.model.model_type}_{timestamp}"
        else:
            config.experiment_name = f"{config.model.fusion_method}_{timestamp}"
    
    # 开始训练
    train(config)


if __name__ == '__main__':
    main()
