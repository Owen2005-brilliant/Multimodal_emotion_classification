"""
绘制 BLIP Caption 对比图（左边：loss 曲线，右边：最终指标柱状图）

读取: outputs/<exp>/results.json
默认实验: outputs/09_blip_*

左边：验证 loss 曲线（两条折线：Baseline vs With Caption）
右边：最终 Macro-F1 和 Accuracy（柱状图）

用法:
  python scripts/plot_blip_caption.py --outputs_dir outputs --out report/figures/blip_caption_comparison.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def _read_json(path: Path) -> Optional[Dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def collect_blip_experiments(outputs_dir: Path, prefix: str) -> List[Dict]:
    """收集所有 BLIP Caption 实验的结果"""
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
        
        # 从 config 中提取 use_caption
        cfg = data.get("config", {}) or {}
        use_caption = cfg.get("use_caption", False)
        
        # 如果没有，尝试从实验名提取
        if not use_caption:
            # outputs/09_blip_baseline -> False
            # outputs/09_blip_with_caption -> True
            if "baseline" in d.name.lower() or "no_caption" in d.name.lower():
                use_caption = False
            elif "caption" in d.name.lower() or "with_caption" in d.name.lower():
                use_caption = True
        
        metrics = data.get("final_val_metrics", {}) or {}
        best_val_f1 = data.get("best_val_f1", metrics.get("macro_f1"))
        
        # 提取训练历史
        history = data.get("training_history", {}) or {}
        epochs = history.get("epochs", [])
        val_loss = history.get("val_loss", [])
        train_loss = history.get("train_loss", [])
        
        rows.append({
            "experiment": d.name,
            "use_caption": use_caption,
            "macro_f1": float(best_val_f1) if best_val_f1 is not None else float("nan"),
            "accuracy": float(metrics.get("accuracy", float("nan"))),
            "epochs": epochs,
            "val_loss": val_loss,
            "train_loss": train_loss,
        })
    
    return rows


def plot_blip_comparison(rows: List[Dict], out_path: Path, title: str):
    """绘制 BLIP Caption 对比图"""
    if not rows:
        raise RuntimeError("No BLIP caption results found. Did you run 09_blip_* experiments?")
    
    # 分离 baseline 和 with_caption
    baseline = None
    with_caption = None
    
    for r in rows:
        if not r["use_caption"]:
            if baseline is None or r["macro_f1"] > baseline["macro_f1"]:
                baseline = r
        else:
            if with_caption is None or r["macro_f1"] > with_caption["macro_f1"]:
                with_caption = r
    
    if baseline is None:
        raise RuntimeError("No baseline (without caption) experiment found")
    if with_caption is None:
        raise RuntimeError("No with_caption experiment found")
    
    ordered = [baseline, with_caption]
    
    # 设置中文字体
    plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    # 创建子图：左边 loss 曲线，右边柱状图
    fig = plt.figure(figsize=(16, 6))
    
    # ========== 左图：Loss 曲线 ==========
    ax_left = plt.subplot(1, 2, 1)
    
    colors = ["#2E86AB", "#A23B72"]
    labels = ["Baseline (No Caption)", "With BLIP Caption"]
    
    for i, row in enumerate(ordered):
        epochs = row["epochs"]
        val_loss = row["val_loss"]
        
        if not epochs or not val_loss:
            continue
        
        ax_left.plot(
            epochs, val_loss,
            marker="o", markersize=4, linewidth=2,
            label=labels[i],
            color=colors[i],
            alpha=0.8
        )
    
    ax_left.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax_left.set_ylabel("Validation Loss", fontsize=12, fontweight="bold")
    ax_left.set_title("Training Convergence (Validation Loss)", fontsize=13, fontweight="bold")
    ax_left.legend(fontsize=10, loc="best")
    ax_left.grid(True, alpha=0.3, linestyle="--")
    
    # ========== 右图：最终指标柱状图 ==========
    ax_right = plt.subplot(1, 2, 2)
    
    x_labels = ["Baseline\n(No Caption)", "With BLIP\nCaption"]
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
    
    ax_right.set_xlabel("Configuration", fontsize=12, fontweight="bold")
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
    print("BLIP Caption Comparison Results:")
    print("="*60)
    print(f"{'Configuration':<25} {'Macro-F1':<12} {'Accuracy':<12}")
    print("-"*60)
    for i, row in enumerate(ordered):
        config_label = labels[i]
        print(f"{config_label:<25} {row['macro_f1']:<12.4f} {row['accuracy']:<12.4f}")
    print("="*60)
    
    # 分析改进
    improvement_f1 = with_caption["macro_f1"] - baseline["macro_f1"]
    improvement_acc = with_caption["accuracy"] - baseline["accuracy"]
    
    print(f"\n📊 Performance Improvement:")
    print(f"   Macro-F1: {improvement_f1:+.4f} ({improvement_f1/baseline['macro_f1']*100:+.2f}%)")
    print(f"   Accuracy:  {improvement_acc:+.4f} ({improvement_acc/baseline['accuracy']*100:+.2f}%)")
    
    if improvement_f1 > 0.001:
        print(f"\n✅ BLIP Caption 提升了性能！建议在最终模型中使用。")
    elif improvement_f1 < -0.001:
        print(f"\n⚠️  BLIP Caption 降低了性能。建议保持 Baseline 配置。")
    else:
        print(f"\n💡 BLIP Caption 与 Baseline 性能相近。可以保持 Baseline，或使用 Caption 以增加文本信息。")
    
    # 找出最佳配置
    best = max(ordered, key=lambda x: x["macro_f1"])
    best_label = labels[ordered.index(best)]
    print(f"\n🏆 Best Configuration: {best_label}")
    print(f"   Macro-F1: {best['macro_f1']:.4f}")
    print(f"   Accuracy: {best['accuracy']:.4f}")


def main():
    ap = argparse.ArgumentParser(description="Plot BLIP caption comparison")
    ap.add_argument("--outputs_dir", type=str, default="outputs", 
                   help="Outputs directory")
    ap.add_argument("--prefix", type=str, default="09_blip_",
                   help="Experiment name prefix (default: 09_blip_)")
    ap.add_argument("--out", type=str, 
                   default="report/figures/blip_caption_comparison.png",
                   help="Output figure path")
    ap.add_argument("--title", type=str,
                   default="BLIP Caption Ablation Study",
                   help="Figure title")
    args = ap.parse_args()
    
    outputs_dir = Path(args.outputs_dir)
    rows = collect_blip_experiments(outputs_dir, prefix=args.prefix)
    out_path = Path(args.out)
    
    plot_blip_comparison(rows, out_path=out_path, title=args.title)
    print(f"\n✅ Figure saved: {out_path}")


if __name__ == "__main__":
    main()
