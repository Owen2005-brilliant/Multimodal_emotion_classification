"""
绘制对齐损失（Alignment Loss）对比图（左边：loss 曲线，右边：最终指标柱状图）

读取: outputs/<exp>/results.json
默认实验: outputs/08_align_*

左边：验证 loss 曲线（多条折线，横轴 epoch，不同 align_lambda 值）
右边：最终 Macro-F1 和 Accuracy（柱状图）

用法:
  python scripts/plot_alignment_loss.py --outputs_dir outputs --out report/figures/alignment_loss_comparison.png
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


def collect_alignment_experiments(outputs_dir: Path, prefix: str) -> List[Dict]:
    """收集所有对齐损失实验的结果"""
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
        
        # 从 config 中提取 align_lambda 和 use_align_loss
        cfg = data.get("config", {}) or {}
        use_align = cfg.get("use_align_loss", False)
        align_lambda = cfg.get("align_lambda", 0.0)
        
        # 如果没有启用对齐损失，lambda 设为 0.0
        if not use_align:
            align_lambda = 0.0
        
        # 如果没有，尝试从实验名提取
        if align_lambda == 0.0 and use_align == False:
            # outputs/08_align_0p05 -> 0.05
            if prefix in d.name:
                suffix = d.name[len(prefix):]
                # 处理 0p05, 0p10 等格式
                if suffix.startswith("0p"):
                    try:
                        align_lambda = float("0." + suffix[2:])
                        use_align = True
                    except:
                        align_lambda = 0.0
                elif suffix == "0" or suffix == "0p0":
                    align_lambda = 0.0
                    use_align = False
        
        metrics = data.get("final_val_metrics", {}) or {}
        best_val_f1 = data.get("best_val_f1", metrics.get("macro_f1"))
        
        # 提取训练历史
        history = data.get("training_history", {}) or {}
        epochs = history.get("epochs", [])
        val_loss = history.get("val_loss", [])
        train_loss = history.get("train_loss", [])
        
        rows.append({
            "experiment": d.name,
            "align_lambda": float(align_lambda),
            "use_align": use_align,
            "macro_f1": float(best_val_f1) if best_val_f1 is not None else float("nan"),
            "accuracy": float(metrics.get("accuracy", float("nan"))),
            "epochs": epochs,
            "val_loss": val_loss,
            "train_loss": train_loss,
        })
    
    return rows


def plot_alignment_comparison(rows: List[Dict], out_path: Path, title: str):
    """绘制对齐损失对比图"""
    if not rows:
        raise RuntimeError("No alignment loss results found. Did you run 08_align_* experiments?")
    
    # 去重：每个 align_lambda 只保留最好的
    best_by_lambda: Dict[float, Dict] = {}
    for r in rows:
        lam = r["align_lambda"]
        if lam not in best_by_lambda or r["macro_f1"] > best_by_lambda[lam]["macro_f1"]:
            best_by_lambda[lam] = r
    
    # 按 lambda 值排序
    ordered = sorted(best_by_lambda.values(), key=lambda x: x["align_lambda"])
    
    if not ordered:
        raise RuntimeError("No valid alignment loss results found")
    
    # 设置中文字体
    plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    # 创建子图：左边 loss 曲线，右边柱状图
    fig = plt.figure(figsize=(16, 6))
    
    # ========== 左图：Loss 曲线 ==========
    ax_left = plt.subplot(1, 2, 1)
    
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E", "#8B5A3C"]
    
    for i, row in enumerate(ordered):
        align_lambda = row["align_lambda"]
        epochs = row["epochs"]
        val_loss = row["val_loss"]
        
        if not epochs or not val_loss:
            continue
        
        # 标签：0.0 -> "0.0 (No Alignment)", 0.05 -> "0.05", 0.10 -> "0.10"
        if align_lambda == 0.0:
            label = "0.0 (Baseline)"
        else:
            label = f"{align_lambda:.2f}"
        
        color = colors[i % len(colors)]
        
        ax_left.plot(
            epochs, val_loss,
            marker="o", markersize=4, linewidth=2,
            label=f"λ={label}",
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
    
    # X 轴标签
    x_labels = []
    for row in ordered:
        lam = row["align_lambda"]
        if lam == 0.0:
            x_labels.append("0.0\n(Baseline)")
        else:
            x_labels.append(f"{lam:.2f}")
    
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
    
    ax_right.set_xlabel("Alignment Loss Weight (λ)", fontsize=12, fontweight="bold")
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
    print("Alignment Loss Comparison Results:")
    print("="*60)
    print(f"{'Align Lambda (λ)':<20} {'Macro-F1':<12} {'Accuracy':<12}")
    print("-"*60)
    for row in ordered:
        lam = row["align_lambda"]
        label = "0.0 (Baseline)" if lam == 0.0 else f"{lam:.2f}"
        print(f"{label:<20} {row['macro_f1']:<12.4f} {row['accuracy']:<12.4f}")
    print("="*60)
    
    # 找出最佳 lambda 值
    best = max(ordered, key=lambda x: x["macro_f1"])
    best_lambda = best["align_lambda"]
    best_label = "0.0 (Baseline)" if best_lambda == 0.0 else f"{best_lambda:.2f}"
    print(f"\n🏆 Best Alignment Loss Weight: λ={best_label}")
    print(f"   Macro-F1: {best['macro_f1']:.4f}")
    print(f"   Accuracy: {best['accuracy']:.4f}")
    
    # 分析建议
    baseline = next((r for r in ordered if r["align_lambda"] == 0.0), None)
    if baseline:
        improvement = best["macro_f1"] - baseline["macro_f1"]
        if improvement > 0.001:
            print(f"\n💡 Alignment Loss (λ={best_lambda:.2f}) 相比 Baseline 提升了 {improvement:.4f} Macro-F1")
            print(f"   建议：使用 λ={best_lambda:.2f} 作为最终模型配置")
        elif improvement < -0.001:
            print(f"\n⚠️  Alignment Loss (λ={best_lambda:.2f}) 相比 Baseline 下降了 {abs(improvement):.4f} Macro-F1")
            print(f"   建议：如果提升不明显，可以保持 Baseline (不使用对齐损失)")
        else:
            print(f"\n💡 Alignment Loss (λ={best_lambda:.2f}) 与 Baseline 性能相近")
            print(f"   建议：可以保持 Baseline，或使用 λ={best_lambda:.2f} 以提升鲁棒性")


def main():
    ap = argparse.ArgumentParser(description="Plot alignment loss comparison")
    ap.add_argument("--outputs_dir", type=str, default="outputs", 
                   help="Outputs directory")
    ap.add_argument("--prefix", type=str, default="08_align_",
                   help="Experiment name prefix (default: 08_align_)")
    ap.add_argument("--out", type=str, 
                   default="report/figures/alignment_loss_comparison.png",
                   help="Output figure path")
    ap.add_argument("--title", type=str,
                   default="Alignment Loss Ablation Study",
                   help="Figure title")
    args = ap.parse_args()
    
    outputs_dir = Path(args.outputs_dir)
    rows = collect_alignment_experiments(outputs_dir, prefix=args.prefix)
    out_path = Path(args.out)
    
    plot_alignment_comparison(rows, out_path=out_path, title=args.title)
    print(f"\n✅ Figure saved: {out_path}")


if __name__ == "__main__":
    main()
