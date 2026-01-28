"""
日志管理模块
"""
import os
import sys
import logging
from datetime import datetime
from typing import Optional
from torch.utils.tensorboard import SummaryWriter


def setup_logger(
    name: str = 'multimodal',
    log_dir: Optional[str] = None,
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    设置日志器
    
    Args:
        name: 日志器名称
        log_dir: 日志目录
        log_file: 日志文件名
        level: 日志级别
        
    Returns:
        配置好的 Logger 对象
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除已有的 handlers
    logger.handlers = []
    
    # 格式器
    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台 Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件 Handler
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        if log_file is None:
            log_file = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_path = os.path.join(log_dir, log_file)
        file_handler = logging.FileHandler(file_path, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class TensorBoardLogger:
    """TensorBoard 日志器封装"""
    
    def __init__(self, log_dir: str):
        """
        Args:
            log_dir: TensorBoard 日志目录
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
    
    def log_scalar(self, tag: str, value: float, step: int):
        """记录标量"""
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """记录多个标量"""
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_histogram(self, tag: str, values, step: int):
        """记录直方图"""
        self.writer.add_histogram(tag, values, step)
    
    def log_text(self, tag: str, text: str, step: int):
        """记录文本"""
        self.writer.add_text(tag, text, step)
    
    def log_hparams(self, hparam_dict: dict, metric_dict: dict):
        """记录超参数"""
        self.writer.add_hparams(hparam_dict, metric_dict)
    
    def close(self):
        """关闭 writer"""
        self.writer.close()


class TrainingLogger:
    """训练日志记录器"""
    
    def __init__(
        self, 
        log_dir: str,
        experiment_name: str,
        use_tensorboard: bool = True
    ):
        """
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
            use_tensorboard: 是否使用 TensorBoard
        """
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 文本日志
        self.logger = setup_logger(
            name=experiment_name,
            log_dir=self.log_dir,
            log_file='train.log'
        )
        
        # TensorBoard
        self.tb_logger = None
        if use_tensorboard:
            tb_dir = os.path.join(self.log_dir, 'tensorboard')
            self.tb_logger = TensorBoardLogger(tb_dir)
        
        # 记录最佳指标
        self.best_metrics = {}
    
    def info(self, message: str):
        """记录信息"""
        self.logger.info(message)
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_metrics: dict,
        val_loss: float,
        val_metrics: dict
    ):
        """记录一个 epoch 的结果"""
        # 文本日志
        self.logger.info(f"Epoch {epoch}:")
        self.logger.info(f"  Train Loss: {train_loss:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['macro_f1']:.4f}")
        self.logger.info(f"  Val Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['macro_f1']:.4f}")
        
        # TensorBoard
        if self.tb_logger:
            self.tb_logger.log_scalar('Loss/train', train_loss, epoch)
            self.tb_logger.log_scalar('Loss/val', val_loss, epoch)
            self.tb_logger.log_scalar('Accuracy/train', train_metrics['accuracy'], epoch)
            self.tb_logger.log_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
            self.tb_logger.log_scalar('F1/train', train_metrics['macro_f1'], epoch)
            self.tb_logger.log_scalar('F1/val', val_metrics['macro_f1'], epoch)
        
        # 更新最佳指标
        for key, value in val_metrics.items():
            if key not in self.best_metrics or value > self.best_metrics[key]:
                self.best_metrics[key] = value
    
    def log_best_metrics(self):
        """记录最佳指标"""
        self.logger.info("Best Validation Metrics:")
        for key, value in self.best_metrics.items():
            self.logger.info(f"  {key}: {value:.4f}")
    
    def close(self):
        """关闭日志器"""
        if self.tb_logger:
            self.tb_logger.close()
