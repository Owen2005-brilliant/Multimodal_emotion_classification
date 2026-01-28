"""
绘制训练曲线脚本
从 results.json 中读取训练历史，绘制 loss 和 F1 曲线
"""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: dict, title: str, out_path: Path):
    """绘制训练曲线（Loss + F1）"""
    if not history or not history.get('epochs'):
        print(f"  ⚠ No training history found, skipping plot")
        return
    
    epochs = history['epochs']
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])
    train_f1 = history.get('train_f1', [])
    val_f1 = history.get('val_f1', [])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 左图：Loss 曲线
    if train_loss and val_loss:
        ax1.plot(epochs, train_loss, marker='o', linewidth=2, markersize=6, 
                label='Train Loss', color='#2E86AB')
        ax1.plot(epochs, val_loss, marker='s', linewidth=2, markersize=6, 
                label='Val Loss', color='#A23B72')
        ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
        ax1.set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
    
    # 右图：F1 曲线
    if train_f1 and val_f1:
        ax2.plot(epochs, train_f1, marker='o', linewidth=2, markersize=6, 
                label='Train Macro-F1', color='#2E86AB')
        ax2.plot(epochs, val_f1, marker='s', linewidth=2, markersize=6, 
                label='Val Macro-F1', color='#A23B72')
        ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Macro-F1', fontsize=12, fontweight='bold')
        ax2.set_title('Training & Validation Macro-F1', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')
    
    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Plot training curves from experiment results')
    parser.add_argument('--experiment', type=str, required=True, help='Experiment name (e.g., 05_fusion_gated)')
    parser.add_argument('--outputs_dir', type=str, default='outputs', help='Outputs directory')
    parser.add_argument('--out_dir', type=str, default='report/figures/training_curves', help='Output directory')
    args = parser.parse_args()
    
    # 读取实验结果
    exp_dir = Path(args.outputs_dir) / args.experiment
    results_file = exp_dir / 'results.json'
    
    if not results_file.exists():
        print(f"❌ Error: {results_file} not found")
        return
    
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    history = results.get('training_history', {})
    
    if not history or not history.get('epochs'):
        print(f"⚠ Warning: No training history found in {results_file}")
        print(f"  Make sure the experiment was run after the training script was updated to record history.")
        return
    
    # 绘制训练曲线
    out_dir = Path(args.out_dir)
    out_path = out_dir / f"{args.experiment}_training_curves.png"
    
    plot_training_curves(
        history,
        title=f"Training Curves: {args.experiment}",
        out_path=out_path
    )
    
    print(f"\n✅ Training curves saved")


if __name__ == '__main__':
    main()
