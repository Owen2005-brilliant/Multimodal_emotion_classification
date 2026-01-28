"""
预测脚本
对测试集生成预测结果
"""
import os
import sys
import argparse
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
from typing import Union, Tuple, List

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.seed import set_seed
from src.utils.config import load_config
from src.data.dataset import create_test_dataloader
from src.data.augment import get_tta_transforms, get_val_transform
from src.models.multimodal import MultimodalClassifier
from src.models.clip_model import CLIPClassifier, CLIPWithAdapter


# 标签映射
LABEL_MAP = {0: 'negative', 1: 'neutral', 2: 'positive'}


def load_model(checkpoint_path: str, device: torch.device) -> Tuple[nn.Module, any, bool]:
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 检查点路径
        device: 设备
        
    Returns:
        (model, config, is_clip_model)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # 检测模型类型
    model_type = getattr(config.model, 'model_type', 'multimodal')
    is_clip_model = model_type in ['clip', 'clip_adapter']
    
    if model_type == 'clip':
        model = CLIPClassifier(
            clip_model=config.model.clip_model,
            pretrained=config.model.clip_pretrained,
            fusion_method=config.model.fusion_method,
            hidden_dim=config.model.hidden_dim,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout,
            freeze_clip=True  # 预测时始终冻结
        )
    elif model_type == 'clip_adapter':
        model = CLIPWithAdapter(
            clip_model=config.model.clip_model,
            pretrained=config.model.clip_pretrained,
            adapter_dim=config.model.adapter_dim,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout
        )
    else:
        model = MultimodalClassifier(
            text_encoder_name=config.model.text_encoder,
            image_encoder_name=config.model.image_encoder,
            fusion_method=config.model.fusion_method,
            hidden_dim=config.model.hidden_dim,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout,
            modality_dropout=0.0,  # 预测时不使用
            freeze_encoders=False
        )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"  Model type: {model_type}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val F1: {checkpoint['val_f1']:.4f}")
    print(f"  Val Acc: {checkpoint['val_acc']:.4f}")
    
    return model, config, is_clip_model


@torch.no_grad()
def predict_single_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    is_clip_model: bool = False
) -> tuple:
    """
    单模型预测
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
        is_clip_model: 是否为 CLIP 模型
        
    Returns:
        (guids, predictions, probabilities)
    """
    model.eval()
    all_guids = []
    all_probs = []
    
    for batch in tqdm(dataloader, desc="Predicting"):
        images = batch['image'].to(device)
        guids = batch['guid']
        
        if is_clip_model:
            raw_texts = batch['raw_text']
            output = model(images=images, texts=raw_texts)
        else:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images
            )
        
        probs = F.softmax(output['logits'], dim=-1)
        
        all_guids.extend(guids)
        all_probs.append(probs.cpu())
    
    all_probs = torch.cat(all_probs, dim=0)
    predictions = all_probs.argmax(dim=-1).numpy()
    
    return all_guids, predictions, all_probs.numpy()


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    n_tta: int = 5,
    is_clip_model: bool = False
) -> tuple:
    """
    使用 TTA (Test-Time Augmentation) 的预测
    
    Args:
        model: 模型
        dataloader: 数据加载器（需要原始图像）
        device: 设备
        n_tta: TTA 次数
        is_clip_model: 是否为 CLIP 模型
        
    Returns:
        (guids, predictions, probabilities)
    """
    model.eval()
    all_guids = []
    all_probs = []
    
    tta_transforms = get_tta_transforms(224, n_tta)
    
    for batch in tqdm(dataloader, desc=f"Predicting with TTA (n={n_tta})"):
        images = batch['image'].to(device)
        guids = batch['guid']
        
        # 对每个 TTA 变换进行预测
        batch_probs = []
        
        # 原始预测
        if is_clip_model:
            raw_texts = batch['raw_text']
            output = model(images=images, texts=raw_texts)
        else:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images
            )
        batch_probs.append(F.softmax(output['logits'], dim=-1))
        
        # TTA 暂时跳过（需要原始图像），这里用原始预测
        # 实际使用时需要修改 dataloader 返回原始图像
        
        # 平均概率
        avg_probs = torch.stack(batch_probs).mean(dim=0)
        
        all_guids.extend(guids)
        all_probs.append(avg_probs.cpu())
    
    all_probs = torch.cat(all_probs, dim=0)
    predictions = all_probs.argmax(dim=-1).numpy()
    
    return all_guids, predictions, all_probs.numpy()


def predict_ensemble(
    models: list,
    dataloader: DataLoader,
    device: torch.device,
    is_clip_models: List[bool] = None
) -> tuple:
    """
    多模型集成预测
    
    Args:
        models: 模型列表
        dataloader: 数据加载器
        device: 设备
        is_clip_models: 每个模型是否为 CLIP 模型的列表
        
    Returns:
        (guids, predictions, probabilities)
    """
    if is_clip_models is None:
        is_clip_models = [False] * len(models)
    
    all_guids = None
    all_probs_sum = None
    
    for i, (model, is_clip) in enumerate(zip(models, is_clip_models)):
        guids, _, probs = predict_single_model(model, dataloader, device, is_clip_model=is_clip)
        
        if all_guids is None:
            all_guids = guids
            all_probs_sum = probs
        else:
            all_probs_sum += probs
    
    # 平均
    all_probs = all_probs_sum / len(models)
    predictions = all_probs.argmax(axis=-1)
    
    return all_guids, predictions, all_probs


def save_predictions(
    guids: list,
    predictions: list,
    output_path: str
):
    """
    保存预测结果
    
    Args:
        guids: GUID 列表
        predictions: 预测标签索引
        output_path: 输出路径
    """
    # 转换为标签字符串
    labels = [LABEL_MAP[p] for p in predictions]
    
    # 创建 DataFrame
    df = pd.DataFrame({
        'guid': guids,
        'tag': labels
    })
    
    # 保存
    df.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")
    
    # 打印分布
    print(f"Prediction distribution:")
    print(df['tag'].value_counts())


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Predict with trained model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--test_file', type=str, default='test_without_label.txt', help='Test file path')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--output', type=str, default='predictions.txt', help='Output file path')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--use_tta', action='store_true', help='Use Test-Time Augmentation')
    parser.add_argument('--n_tta', type=int, default=5, help='Number of TTA augmentations')
    parser.add_argument('--ensemble', type=str, nargs='+', help='Paths to multiple checkpoints for ensemble')
    
    # BLIP Caption 相关
    parser.add_argument('--use_caption', action='store_true', help='Use BLIP generated captions')
    parser.add_argument('--caption_file', type=str, default='captions.json', help='Path to captions.json')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载模型
    if args.ensemble:
        # 集成预测
        models = []
        is_clip_models = []
        config = None
        for ckpt_path in args.ensemble:
            model, cfg, is_clip = load_model(ckpt_path, device)
            models.append(model)
            is_clip_models.append(is_clip)
            if config is None:
                config = cfg
        print(f"Loaded {len(models)} models for ensemble")
        # 对于集成，检查是否有任何 CLIP 模型
        has_clip_model = any(is_clip_models)
    else:
        # 单模型预测
        model, config, is_clip_model = load_model(args.checkpoint, device)
        models = [model]
        is_clip_models = [is_clip_model]
        has_clip_model = is_clip_model
    
    # 判断是否需要返回原始文本
    return_raw_text = has_clip_model
    
    # 判断是否使用 caption
    use_caption = args.use_caption or getattr(config.data, 'use_caption', False)
    caption_file = args.caption_file if args.use_caption else getattr(config.data, 'caption_file', None)
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(config.model.text_encoder)
    
    # 创建测试数据加载器
    test_loader = create_test_dataloader(
        data_dir=args.data_dir,
        test_file=args.test_file,
        tokenizer=tokenizer,
        text_preprocess_mode=config.data.text_preprocess,
        max_length=config.data.max_text_length,
        image_size=config.data.image_size,
        batch_size=args.batch_size,
        num_workers=4,
        use_caption=use_caption,
        caption_file=caption_file,
        return_raw_text=return_raw_text
    )
    
    # 预测
    if len(models) > 1:
        guids, predictions, probs = predict_ensemble(models, test_loader, device, is_clip_models)
    elif args.use_tta:
        guids, predictions, probs = predict_with_tta(
            models[0], test_loader, device, args.n_tta, is_clip_model=is_clip_models[0]
        )
    else:
        guids, predictions, probs = predict_single_model(
            models[0], test_loader, device, is_clip_model=is_clip_models[0]
        )
    
    # 保存结果
    save_predictions(guids, predictions, args.output)


if __name__ == '__main__':
    main()
