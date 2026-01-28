"""
绘制损失函数对比图（左边：loss 曲线，右边：最终指标柱状图）

读取: outputs/<exp>/results.json
默认实验: outputs/06_loss_*

左边：验证 loss 曲线（多条折线，横轴 epoch）
右边：最终 Macro-F1 和 Accuracy（柱状图）

用法:
  python scripts/plot_loss_functions.py --outputs_dir outputs --out report/figures/loss_functions_comparison.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


LOSS_ORDER = ["ce", "weighted_ce", "focal"]
LOSS_LABELS = {
    "ce": "CE",
    "weighted_ce": "Weighted CE",
    "focal": "Focal Loss",
}


def _read_json(path: Path) -> Optional[Dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def collect_loss_experiments(outputs_dir: Path, prefix: str) -> List[Dict]:
    """收集所有损失函数实验的结果"""
    rows: List[Dict] = []
    
    for d in outputs_dir.iterdir():
        if not d.is_dir():
            continue
        if not d.name.startswith(prefix):
            continue
        
        fp = d / "results.json"
        if not fp.exists():
            continue
        
        data = _read_json(fp)
        if not data:
            continue
        
        # 从 config 中提取 loss_type
        cfg = data.get("config", {}) or {}
        loss_type = cfg.get("loss_type", "")
        
        # 如果没有，尝试从实验名提取
        if not loss_type:
            # outputs/06_loss_ce -> ce
            if prefix in d.name:
                loss_type = d.name[len(prefix):]
        
        if not loss_type:
            continue
        
        metrics = data.get("final_val_metrics", {}) or {}
        best_val_f1 = data.get("best_val_f1", metrics.get("macro_f1"))
        
        # 提取训练历史
        history = data.get("training_history", {}) or {}
        epochs = history.get("epochs", [])
        val_loss = history.get("val_loss", [])
        train_loss = history.get("train_loss", [])
        
        rows.append({
            "experiment": d.name,
            "loss_type": loss_type.lower(),
            "macro_f1": float(best_val_f1) if best_val_f1 is not None else float("nan"),
            "accuracy": float(metrics.get("accuracy", float("nan"))),
            "epochs": epochs,
            "val_loss": val_loss,
            "train_loss": train_loss,
        })
    
    return rows


def plot_loss_comparison(rows: List[Dict], out_path: Path, title: str):
    """绘制损失函数对比图"""
    if not rows:
        raise RuntimeError("No loss function results found. Did you run 06_loss_* experiments?")
    
    # 去重：每个 loss_type 只保留最好的
    best_by_loss: Dict[str, Dict] = {}
    for r in rows:
        lt = r["loss_type"]
        if lt not in best_by_loss or r["macro_f1"] > best_by_loss[lt]["macro_f1"]:
            best_by_loss[lt] = r
    
    # 按顺序排列
    ordered = []
    for loss_type in LOSS_ORDER:
        if loss_type in best_by_loss:
            ordered.append(best_by_loss[loss_type])
    
    # 添加其他损失函数
    for loss_type, row in best_by_loss.items():
        if loss_type not in LOSS_ORDER:
            ordered.append(row)
    
    if not ordered:
        raise RuntimeError("No valid loss function results found")
    
    # 设置中文字体
    plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    # 创建子图：左边 loss 曲线，右边柱状图
    fig = plt.figure(figsize=(16, 6))
    
    # ========== 左图：Loss 曲线 ==========
    ax_left = plt.subplot(1, 2, 1)
    
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E"]
    
    for i, row in enumerate(ordered):
        loss_type = row["loss_type"]
        epochs = row["epochs"]
        val_loss = row["val_loss"]
        
        if not epochs or not val_loss:
            continue
        
        label = LOSS_LABELS.get(loss_type, loss_type.upper())
        color = colors[i % len(colors)]
        
        ax_left.plot(
            epochs, val_loss,
            marker="o", markersize=4, linewidth=2,
            label=f"{label} (Val Loss)",
            color=color,
            alpha=0.8
        )
    
    ax_left.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax_left.set_ylabel("Validation Loss", fontsize=12, fontweight="bold")
    ax_left.set_title("Training Convergence (Validation Loss)", fontsize=13, fontweight="bold")
    ax_left.legend(fontsize=10, loc="best")
    ax_left.grid(True, alpha=0.3, linestyle="--")
    
    # ========== 右图：最终指标柱状图 ==========
    ax_right = plt.subplot(1, 2, 2)
    
    x_labels = [LOSS_LABELS.get(r["loss_type"], r["loss_type"].upper()) for r in ordered]
    macro_f1 = [r["macro_f1"] for r in ordered]
    accuracy = [r["accuracy"] for r in ordered]
    
    x = np.arange(len(x_labels))
    width = 0.35
    
    # 绘制柱状图
    bars1 = ax_right.bar(x - width/2, macro_f1, width, label="Macro-F1", 
                         color="#2E86AB", alpha=0.8)
    bars2 = ax_right.bar(x + width/2, accuracy, width, label="Accuracy", 
                         color="#A23B72", alpha=0.8)
    
    # 标注数值
    for i, (f1, acc) in enumerate(zip(macro_f1, accuracy)):
        ax_right.text(i - width/2, f1, f"{f1:.4f}", 
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax_right.text(i + width/2, acc, f"{acc:.4f}", 
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    
    ax_right.set_xlabel("Loss Function", fontsize=12, fontweight="bold")
    ax_right.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax_right.set_title("Final Performance Metrics", fontsize=13, fontweight="bold")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(x_labels)
    ax_right.legend(fontsize=10)
    ax_right.grid(True, alpha=0.3, linestyle="--", axis="y")
    
    # 设置 y 轴范围
    all_values = macro_f1 + accuracy
    if all_values:
        y_min = min(all_values) * 0.95
        y_max = max(all_values) * 1.05
        ax_right.set_ylim([y_min, y_max])
    
    # 整体标题
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    
    # 打印结果摘要
    print("\n" + "="*60)
    print("Loss Function Comparison Results:")
    print("="*60)
    print(f"{'Loss Function':<20} {'Macro-F1':<12} {'Accuracy':<12}")
    print("-"*60)
    for row in ordered:
        loss_label = LOSS_LABELS.get(row["loss_type"], row["loss_type"].upper())
        print(f"{loss_label:<20} {row['macro_f1']:<12.4f} {row['accuracy']:<12.4f}")
    print("="*60)
    
    # 找出最佳损失函数
    best = max(ordered, key=lambda x: x["macro_f1"])
    best_label = LOSS_LABELS.get(best["loss_type"], best["loss_type"].upper())
    print(f"\n🏆 Best Loss Function: {best_label}")
    print(f"   Macro-F1: {best['macro_f1']:.4f}")
    print(f"   Accuracy: {best['accuracy']:.4f}")


def main():
    ap = argparse.ArgumentParser(description="Plot loss function comparison")
    ap.add_argument("--outputs_dir", type=str, default="outputs", 
                   help="Outputs directory")
    ap.add_argument("--prefix", type=str, default="06_loss_",
                   help="Experiment name prefix (default: 06_loss_)")
    ap.add_argument("--out", type=str, 
                   default="report/figures/loss_functions_comparison.png",
                   help="Output figure path")
    ap.add_argument("--title", type=str,
                   default="Loss Function Ablation Study",
                   help="Figure title")
    args = ap.parse_args()
    
    outputs_dir = Path(args.outputs_dir)
    rows = collect_loss_experiments(outputs_dir, prefix=args.prefix)
    out_path = Path(args.out)
    
    plot_loss_comparison(rows, out_path=out_path, title=args.title)
    print(f"\n✅ Figure saved: {out_path}")


if __name__ == "__main__":
    main()
