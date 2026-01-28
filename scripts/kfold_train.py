"""
K-Fold 交叉验证训练脚本
"""
import os
import sys
import argparse
import json
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.seed import set_seed
from src.utils.config import load_config, save_config
from src.utils.logger import setup_logger
from src.data.dataset import load_data_from_file, MultimodalDataset
from src.models.multimodal import MultimodalClassifier
from src.train import Trainer

from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Subset


def train_kfold(config, n_splits=5, save_dir='outputs/kfold'):
    """
    K-Fold 交叉验证训练
    
    Args:
        config: 配置对象
        n_splits: 折数
        save_dir: 保存目录
    """
    # 设置
    set_seed(config.train.seed)
    os.makedirs(save_dir, exist_ok=True)
    logger = setup_logger('kfold', os.path.join(save_dir, 'kfold.log'))
    
    logger.info(f"Starting {n_splits}-Fold Cross Validation")
    logger.info(f"Config: {config}")
    
    # 加载数据
    data, labels = load_data_from_file(
        os.path.join(config.data.data_dir, '..', config.data.train_file)
    )
    
    logger.info(f"Loaded {len(data)} samples")
    
    # K-Fold 划分
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.train.seed)
    
    fold_results = []
    fold_models = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(data['guid'], labels)):
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{n_splits}")
        logger.info(f"Train: {len(train_idx)}, Val: {len(val_idx)}")
        logger.info(f"{'='*60}")
        
        # 创建当前折的输出目录
        fold_dir = os.path.join(save_dir, f'fold_{fold_idx + 1}')
        os.makedirs(fold_dir, exist_ok=True)
        
        # 准备数据
        train_data = {
            'guid': [data['guid'][i] for i in train_idx],
            'label': [labels[i] for i in train_idx]
        }
        val_data = {
            'guid': [data['guid'][i] for i in val_idx],
            'label': [labels[i] for i in val_idx]
        }
        
        # 创建分词器
        tokenizer = AutoTokenizer.from_pretrained(config.model.text_encoder)
        
        # 创建数据集
        train_dataset = MultimodalDataset(
            guids=train_data['guid'],
            labels=train_data['label'],
            data_dir=config.data.data_dir,
            tokenizer=tokenizer,
            text_preprocess_mode=config.data.text_preprocess,
            transform_type='train',
            augment_type=config.data.image_augment,
            max_length=config.data.max_text_length,
            image_size=config.data.image_size
        )
        
        val_dataset = MultimodalDataset(
            guids=val_data['guid'],
            labels=val_data['label'],
            data_dir=config.data.data_dir,
            tokenizer=tokenizer,
            text_preprocess_mode=config.data.text_preprocess,
            transform_type='val',
            augment_type='basic',
            max_length=config.data.max_text_length,
            image_size=config.data.image_size
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=config.train.batch_size,
            shuffle=True, num_workers=config.data.num_workers
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config.train.batch_size,
            shuffle=False, num_workers=config.data.num_workers
        )
        
        # 创建模型
        model = MultimodalClassifier(
            text_encoder_name=config.model.text_encoder,
            image_encoder_name=config.model.image_encoder,
            fusion_method=config.model.fusion_method,
            hidden_dim=config.model.hidden_dim,
            num_classes=config.model.num_classes,
            dropout=config.model.dropout,
            modality_dropout=config.model.modality_dropout,
            freeze_encoders=config.model.get('freeze_text_encoder', False)
        )
        
        # 计算类别权重
        from collections import Counter
        label_counts = Counter(train_data['label'])
        class_weights = torch.tensor([
            1.0 / label_counts.get(i, 1) for i in range(config.model.num_classes)
        ])
        class_weights = class_weights / class_weights.sum() * config.model.num_classes
        
        # 创建训练器
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            output_dir=fold_dir,
            class_weights=class_weights.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        )
        
        # 训练
        best_metrics = trainer.train()
        
        fold_results.append({
            'fold': fold_idx + 1,
            'best_val_f1': best_metrics['best_val_f1'],
            'final_val_acc': best_metrics.get('final_val_metrics', {}).get('accuracy', 0),
            'final_val_f1': best_metrics.get('final_val_metrics', {}).get('macro_f1', 0)
        })
        
        # 保存最佳模型路径
        fold_models.append(os.path.join(fold_dir, 'best_model.pt'))
        
        logger.info(f"Fold {fold_idx + 1} - Best Val F1: {best_metrics['best_val_f1']:.4f}")
    
    # 汇总结果
    avg_f1 = np.mean([r['best_val_f1'] for r in fold_results])
    std_f1 = np.std([r['best_val_f1'] for r in fold_results])
    
    logger.info(f"\n{'='*60}")
    logger.info(f"K-Fold Cross Validation Results")
    logger.info(f"{'='*60}")
    for r in fold_results:
        logger.info(f"Fold {r['fold']}: F1 = {r['best_val_f1']:.4f}")
    logger.info(f"Average F1: {avg_f1:.4f} ± {std_f1:.4f}")
    
    # 保存结果
    results = {
        'n_splits': n_splits,
        'fold_results': fold_results,
        'avg_f1': avg_f1,
        'std_f1': std_f1,
        'fold_models': fold_models
    }
    
    with open(os.path.join(save_dir, 'kfold_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='K-Fold Cross Validation Training')
    parser.add_argument('--config', type=str, default='configs/gated_fusion.yaml')
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default='outputs/kfold')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 运行 K-Fold
    results = train_kfold(config, args.n_splits, args.output_dir)
    
    print(f"\nK-Fold Results: F1 = {results['avg_f1']:.4f} ± {results['std_f1']:.4f}")


if __name__ == '__main__':
    main()
