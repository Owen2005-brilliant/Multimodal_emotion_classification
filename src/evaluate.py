"""
评估脚本
对验证集进行详细评估和分析
"""
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.seed import set_seed
from src.utils.config import load_config
from src.utils.metrics import (
    compute_metrics, 
    get_classification_report, 
    get_confusion_matrix,
    LABEL_MAP
)
from src.data.dataset import create_dataloaders, load_data_from_file
from src.models.multimodal import MultimodalClassifier


def load_model(checkpoint_path: str, device: torch.device):
    """加载模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    model = MultimodalClassifier(
        text_encoder_name=config.model.text_encoder,
        image_encoder_name=config.model.image_encoder,
        fusion_method=config.model.fusion_method,
        hidden_dim=config.model.hidden_dim,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout,
        modality_dropout=0.0,
        freeze_encoders=False
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, config


@torch.no_grad()
def evaluate_detailed(
    model: MultimodalClassifier,
    dataloader: DataLoader,
    device: torch.device
) -> dict:
    """
    详细评估
    
    Returns:
        包含详细结果的字典
    """
    model.eval()
    
    all_guids = []
    all_preds = []
    all_labels = []
    all_probs = []
    all_correct = []
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        images = batch['image'].to(device)
        labels = batch['label'].numpy()
        guids = batch['guid']
        
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=images
        )
        
        probs = F.softmax(output['logits'], dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        
        all_guids.extend(guids)
        all_preds.extend(preds)
        all_labels.extend(labels)
        all_probs.extend(probs)
        all_correct.extend(preds == labels)
    
    # 计算指标
    metrics = compute_metrics(all_preds, all_labels)
    report = get_classification_report(all_preds, all_labels, output_dict=True)
    cm = get_confusion_matrix(all_preds, all_labels)
    
    return {
        'guids': all_guids,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': np.array(all_probs),
        'correct': all_correct,
        'metrics': metrics,
        'classification_report': report,
        'confusion_matrix': cm
    }


def analyze_errors(results: dict, data_dir: str, output_dir: str, n_samples: int = 20):
    """
    分析错误样本
    
    Args:
        results: 评估结果
        data_dir: 数据目录
        output_dir: 输出目录
        n_samples: 分析的样本数
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 找出错误样本
    error_indices = [i for i, c in enumerate(results['correct']) if not c]
    
    if len(error_indices) == 0:
        print("No errors found!")
        return
    
    # 按置信度排序（找出高置信度错误）
    error_confidences = []
    for i in error_indices:
        pred = results['predictions'][i]
        conf = results['probabilities'][i][pred]
        error_confidences.append((i, conf))
    
    # 按置信度降序排序
    error_confidences.sort(key=lambda x: x[1], reverse=True)
    
    # 分析错误模式
    error_analysis = []
    for idx, conf in error_confidences[:n_samples]:
        guid = results['guids'][idx]
        true_label = LABEL_MAP[results['labels'][idx]]
        pred_label = LABEL_MAP[results['predictions'][idx]]
        
        # 读取文本
        text_path = os.path.join(data_dir, f"{guid}.txt")
        try:
            with open(text_path, 'r', encoding='utf-8', errors='replace') as f:
                text = f.read().strip()[:200]  # 截断
        except:
            text = "[读取失败]"
        
        error_analysis.append({
            'guid': guid,
            'text': text,
            'true_label': true_label,
            'pred_label': pred_label,
            'confidence': conf,
            'probs': {
                'negative': results['probabilities'][idx][0],
                'neutral': results['probabilities'][idx][1],
                'positive': results['probabilities'][idx][2]
            }
        })
    
    # 保存错误分析
    with open(os.path.join(output_dir, 'error_analysis.json'), 'w', encoding='utf-8') as f:
        json.dump(error_analysis, f, ensure_ascii=False, indent=2)
    
    print(f"\nError Analysis (Top {n_samples} high-confidence errors):")
    print("-" * 80)
    for item in error_analysis[:10]:
        print(f"GUID: {item['guid']}")
        print(f"Text: {item['text'][:100]}...")
        print(f"True: {item['true_label']}, Pred: {item['pred_label']}, Conf: {item['confidence']:.3f}")
        print("-" * 40)
    
    # 统计错误模式
    error_patterns = {}
    for idx in error_indices:
        true_label = LABEL_MAP[results['labels'][idx]]
        pred_label = LABEL_MAP[results['predictions'][idx]]
        pattern = f"{true_label} -> {pred_label}"
        error_patterns[pattern] = error_patterns.get(pattern, 0) + 1
    
    print("\nError Patterns:")
    for pattern, count in sorted(error_patterns.items(), key=lambda x: x[1], reverse=True):
        print(f"  {pattern}: {count}")
    
    return error_analysis


def plot_confusion_matrix(cm: np.ndarray, output_path: str):
    """绘制混淆矩阵"""
    plt.figure(figsize=(8, 6))
    
    labels = ['negative', 'neutral', 'positive']
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels
    )
    
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"Saved confusion matrix to {output_path}")


def plot_confidence_distribution(results: dict, output_path: str):
    """绘制置信度分布"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 正确预测的置信度
    correct_confs = [
        results['probabilities'][i][results['predictions'][i]]
        for i, c in enumerate(results['correct']) if c
    ]
    
    # 错误预测的置信度
    wrong_confs = [
        results['probabilities'][i][results['predictions'][i]]
        for i, c in enumerate(results['correct']) if not c
    ]
    
    axes[0].hist(correct_confs, bins=30, alpha=0.7, label='Correct', color='green')
    axes[0].hist(wrong_confs, bins=30, alpha=0.7, label='Wrong', color='red')
    axes[0].set_xlabel('Confidence')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Confidence Distribution')
    axes[0].legend()
    
    # 每类的置信度分布
    for label_idx, label_name in LABEL_MAP.items():
        confs = [
            results['probabilities'][i][results['predictions'][i]]
            for i in range(len(results['predictions']))
            if results['labels'][i] == label_idx
        ]
        axes[1].hist(confs, bins=20, alpha=0.5, label=label_name)
    
    axes[1].set_xlabel('Confidence')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Confidence by True Label')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"Saved confidence distribution to {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Evaluate multimodal model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--train_file', type=str, default='train.txt', help='Train file for val split')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=406)
    parser.add_argument('--analyze_errors', action='store_true', help='Analyze error samples')
    parser.add_argument('--n_error_samples', type=int, default=20)
    
    args = parser.parse_args()
    
    # 设置
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载模型
    print(f"Loading model from {args.checkpoint}")
    model, config = load_model(args.checkpoint, device)
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(config.model.text_encoder)
    
    # 创建数据加载器
    print("Creating dataloaders...")
    _, val_loader, data_info = create_dataloaders(
        data_dir=args.data_dir,
        train_file=args.train_file,
        tokenizer=tokenizer,
        text_preprocess_mode=config.data.text_preprocess,
        image_augment_type='basic',  # 评估时用基础变换
        max_length=config.data.max_text_length,
        image_size=config.data.image_size,
        batch_size=args.batch_size,
        val_ratio=config.data.val_ratio,
        seed=args.seed,
        num_workers=4
    )
    
    # 评估
    print("Evaluating...")
    results = evaluate_detailed(model, val_loader, device)
    
    # 打印结果
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"Macro-F1: {results['metrics']['macro_f1']:.4f}")
    print(f"Weighted-F1: {results['metrics']['weighted_f1']:.4f}")
    
    print("\nPer-class F1:")
    for label_name in ['negative', 'neutral', 'positive']:
        f1_key = f'f1_{label_name}'
        if f1_key in results['metrics']:
            print(f"  {label_name}: {results['metrics'][f1_key]:.4f}")
    
    print("\nClassification Report:")
    print(get_classification_report(results['predictions'], results['labels']))
    
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    # 保存结果
    results_to_save = {
        'metrics': results['metrics'],
        'confusion_matrix': results['confusion_matrix'].tolist(),
        'num_samples': len(results['labels']),
        'num_correct': sum(results['correct']),
        'num_errors': len(results['labels']) - sum(results['correct'])
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results_to_save, f, indent=2)
    
    # 绘制混淆矩阵
    plot_confusion_matrix(
        results['confusion_matrix'],
        os.path.join(args.output_dir, 'confusion_matrix.png')
    )
    
    # 绘制置信度分布
    plot_confidence_distribution(
        results,
        os.path.join(args.output_dir, 'confidence_distribution.png')
    )
    
    # 分析错误
    if args.analyze_errors:
        print("\nAnalyzing errors...")
        analyze_errors(
            results, 
            args.data_dir, 
            args.output_dir,
            args.n_error_samples
        )
    
    print(f"\nResults saved to {args.output_dir}")


if __name__ == '__main__':
    main()
