"""
评估指标模块
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)


LABEL_MAP = {0: 'negative', 1: 'neutral', 2: 'positive'}
LABEL_MAP_INV = {'negative': 0, 'neutral': 1, 'positive': 2}


def compute_metrics(
    predictions: List[int],
    labels: List[int],
    average: str = 'macro'
) -> Dict[str, float]:
    """
    计算分类指标
    
    Args:
        predictions: 预测标签列表
        labels: 真实标签列表
        average: 平均方式，'macro', 'micro', 'weighted'
        
    Returns:
        包含各种指标的字典
    """
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    metrics = {
        'accuracy': accuracy_score(labels, predictions),
        'macro_f1': f1_score(labels, predictions, average='macro'),
        'micro_f1': f1_score(labels, predictions, average='micro'),
        'weighted_f1': f1_score(labels, predictions, average='weighted'),
        'macro_precision': precision_score(labels, predictions, average='macro'),
        'macro_recall': recall_score(labels, predictions, average='macro'),
    }
    
    # 每类的 F1
    per_class_f1 = f1_score(labels, predictions, average=None)
    for i, label_name in LABEL_MAP.items():
        if i < len(per_class_f1):
            metrics[f'f1_{label_name}'] = per_class_f1[i]
    
    return metrics


def get_classification_report(
    predictions: List[int],
    labels: List[int],
    output_dict: bool = False
) -> str:
    """
    获取完整的分类报告
    
    Args:
        predictions: 预测标签列表
        labels: 真实标签列表
        output_dict: 是否返回字典格式
        
    Returns:
        分类报告字符串或字典
    """
    target_names = [LABEL_MAP[i] for i in sorted(LABEL_MAP.keys())]
    return classification_report(
        labels, 
        predictions, 
        target_names=target_names,
        output_dict=output_dict,
        zero_division=0
    )


def get_confusion_matrix(
    predictions: List[int],
    labels: List[int]
) -> np.ndarray:
    """
    获取混淆矩阵
    
    Args:
        predictions: 预测标签列表
        labels: 真实标签列表
        
    Returns:
        混淆矩阵
    """
    return confusion_matrix(labels, predictions)


def format_metrics(metrics: Dict[str, float], prefix: str = '') -> str:
    """
    格式化指标为可打印字符串
    
    Args:
        metrics: 指标字典
        prefix: 前缀
        
    Returns:
        格式化的字符串
    """
    lines = []
    for key, value in metrics.items():
        lines.append(f"{prefix}{key}: {value:.4f}")
    return '\n'.join(lines)


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience: int = 5, mode: str = 'max', delta: float = 0.0):
        """
        Args:
            patience: 容忍的 epoch 数
            mode: 'max' 或 'min'，监控指标的优化方向
            delta: 最小改进阈值
        """
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
    
    def __call__(self, score: float, model=None) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前指标值
            model: 模型对象（用于保存最佳状态）
            
        Returns:
            是否需要早停
        """
        if self.mode == 'max':
            score = score
        else:
            score = -score
        
        if self.best_score is None:
            self.best_score = score
            if model is not None:
                self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            if model is not None:
                self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        
        return self.early_stop
    
    def load_best_model(self, model):
        """加载最佳模型状态"""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
