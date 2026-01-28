# scripts/summarize_results.py
import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_results(outputs_dir: Path) -> pd.DataFrame:
    rows = []
    for exp_dir in sorted(outputs_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        fp = exp_dir / "results.json"
        if not fp.exists():
            continue

        with fp.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # 优先使用 best_val_f1，如果没有则使用 final_val_metrics
        best_f1 = data.get("best_val_f1", None)
        metrics = data.get("final_val_metrics", {})
        cfg = data.get("config", {})

        # 如果 best_val_f1 存在，使用它；否则从 final_val_metrics 获取
        macro_f1 = best_f1 if best_f1 is not None else metrics.get("macro_f1", float("nan"))

        rows.append(
            {
                "experiment": exp_dir.name,
                "macro_f1": float(macro_f1),
                "accuracy": float(metrics.get("accuracy", float("nan"))),
                "weighted_f1": float(metrics.get("weighted_f1", float("nan"))),
                "micro_f1": float(metrics.get("micro_f1", float("nan"))),
                "f1_negative": float(metrics.get("f1_negative", float("nan"))),
                "f1_neutral": float(metrics.get("f1_neutral", float("nan"))),
                "f1_positive": float(metrics.get("f1_positive", float("nan"))),
                # 下面这些字段可选：方便你在表格里显示实验配置
                "fusion_method": cfg.get("fusion_method", ""),
                "text_encoder": cfg.get("text_encoder", ""),
                "image_encoder": cfg.get("image_encoder", ""),
                "text_preprocess": cfg.get("text_preprocess", ""),
                "image_augment": cfg.get("image_augment", ""),
                "loss_type": cfg.get("loss_type", ""),
                "modality_dropout": cfg.get("modality_dropout", ""),
                "use_align_loss": cfg.get("use_align_loss", ""),
                "align_lambda": cfg.get("align_lambda", ""),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No results.json found under: {outputs_dir}")
    return df


def plot_line_left_bar_right(
    df: pd.DataFrame,
    x_col: str,
    title: str,
    out_path: Path,
    line_col: str = "macro_f1",
    bar_col: str = "accuracy",
    line_label: str = "Macro-F1",
    bar_label: str = "Accuracy",
):
    x = df[x_col].tolist()
    line_y = df[line_col].astype(float).tolist()
    bar_y = df[bar_col].astype(float).tolist()

    fig, ax_line = plt.subplots(figsize=(8, 5))
    
    # 设置中文字体（如果需要）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 左轴：折线（Macro-F1）
    line1 = ax_line.plot(x, line_y, marker="o", linewidth=2.5, markersize=8, 
                         color='#2E86AB', label=line_label, zorder=3)
    ax_line.set_xlabel("Setting", fontsize=12, fontweight='bold')
    ax_line.set_ylabel(line_label, fontsize=12, fontweight='bold', color='#2E86AB')
    ax_line.tick_params(axis='y', labelcolor='#2E86AB')
    ax_line.grid(True, alpha=0.3, linestyle='--')
    ax_line.set_ylim([min(line_y) * 0.98, max(line_y) * 1.02])

    # 在折线点上标注数值
    for xi, yi in zip(x, line_y):
        ax_line.text(xi, yi, f"{yi:.4f}", ha="center", va="bottom", 
                    fontsize=9, fontweight='bold', color='#2E86AB')

    # 右轴：柱状（Accuracy）
    ax_bar = ax_line.twinx()
    bars = ax_bar.bar(x, bar_y, alpha=0.6, color='#A23B72', width=0.5, 
                      label=bar_label, zorder=2)
    ax_bar.set_ylabel(bar_label, fontsize=12, fontweight='bold', color='#A23B72')
    ax_bar.tick_params(axis='y', labelcolor='#A23B72')
    ax_bar.set_ylim([min(bar_y) * 0.98, max(bar_y) * 1.02])

    # 在柱状图上标注数值
    for i, (xi, yi) in enumerate(zip(x, bar_y)):
        ax_bar.text(xi, yi, f"{yi:.4f}", ha="center", va="bottom", 
                   fontsize=9, fontweight='bold', color='#A23B72')

    ax_line.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # 添加图例
    lines1, labels1 = ax_line.get_legend_handles_labels()
    lines2, labels2 = ax_bar.get_legend_handles_labels()
    ax_line.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {out_path}")


def plot_encoder_comparison(
    df: pd.DataFrame,
    title: str,
    out_path: Path,
    encoder_col: str = "encoder_name",
):
    """绘制编码器对比图（柱状图 + 折线图）"""
    fig, ax_bar = plt.subplots(figsize=(10, 6))
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    x = df[encoder_col].tolist()
    f1_scores = df["macro_f1"].astype(float).tolist()
    acc_scores = df["accuracy"].astype(float).tolist()
    
    # 左轴：柱状图（Macro-F1）
    bars = ax_bar.bar(x, f1_scores, alpha=0.7, color='#2E86AB', width=0.6, 
                      label='Macro-F1', zorder=2)
    ax_bar.set_xlabel("Encoder", fontsize=12, fontweight='bold')
    ax_bar.set_ylabel("Macro-F1", fontsize=12, fontweight='bold', color='#2E86AB')
    ax_bar.tick_params(axis='y', labelcolor='#2E86AB')
    # 旋转 x 轴标签
    plt.setp(ax_bar.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax_bar.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 在柱状图上标注 F1 值
    for i, (xi, yi) in enumerate(zip(x, f1_scores)):
        ax_bar.text(i, yi, f"{yi:.4f}", ha="center", va="bottom", 
                   fontsize=9, fontweight='bold', color='#2E86AB')
    
    # 右轴：折线图（Accuracy）
    ax_line = ax_bar.twinx()
    line = ax_line.plot(x, acc_scores, marker="o", linewidth=2.5, markersize=10, 
                       color='#A23B72', label='Accuracy', zorder=3)
    ax_line.set_ylabel("Accuracy", fontsize=12, fontweight='bold', color='#A23B72')
    ax_line.tick_params(axis='y', labelcolor='#A23B72')
    
    # 在折线点上标注 Accuracy 值
    for i, (xi, yi) in enumerate(zip(x, acc_scores)):
        ax_line.text(i, yi, f"{yi:.4f}", ha="center", va="bottom", 
                    fontsize=9, fontweight='bold', color='#A23B72')
    
    ax_bar.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # 添加图例
    lines1, labels1 = ax_bar.get_legend_handles_labels()
    lines2, labels2 = ax_line.get_legend_handles_labels()
    ax_bar.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {out_path}")


def extract_text_encoder_name(exp_name: str, text_encoder_path: str = "") -> str:
    """从实验名或路径中提取文本编码器名称"""
    exp_lower = exp_name.lower()
    
    # 从实验名提取
    if "bertweet" in exp_lower:
        return "BERTweet"
    elif "twitter" in exp_lower and "roberta" in exp_lower:
        return "Twitter-RoBERTa"
    elif "roberta" in exp_lower and "twitter" not in exp_lower:
        return "RoBERTa"
    elif "deberta" in exp_lower:
        return "DeBERTa-v3"
    
    # 从路径提取
    if text_encoder_path:
        path_lower = text_encoder_path.lower()
        if "bertweet" in path_lower:
            return "BERTweet"
        elif "twitter" in path_lower and "roberta" in path_lower:
            return "Twitter-RoBERTa"
        elif "roberta" in path_lower and "twitter" not in path_lower:
            return "RoBERTa"
        elif "deberta" in path_lower:
            return "DeBERTa-v3"
    
    return exp_name


def extract_image_encoder_name(exp_name: str, image_encoder_path: str = "") -> str:
    """从实验名或路径中提取图像编码器名称"""
    exp_lower = exp_name.lower()
    
    # 从实验名提取
    if "vit" in exp_lower and "swin" not in exp_lower:
        return "ViT-Base"
    elif "swin" in exp_lower:
        return "Swin-Tiny"
    elif "resnet" in exp_lower:
        return "ResNet50"
    
    # 从路径提取
    if image_encoder_path:
        path_lower = image_encoder_path.lower()
        if "vit" in path_lower and "swin" not in path_lower:
            return "ViT-Base"
        elif "swin" in path_lower:
            return "Swin-Tiny"
        elif "resnet" in path_lower:
            return "ResNet50"
    
    return exp_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", type=str, default="outputs")
    ap.add_argument("--out_dir", type=str, default="report/figures")
    args = ap.parse_args()

    outputs_dir = Path(args.outputs_dir)
    out_dir = Path(args.out_dir)

    df = load_results(outputs_dir)

    # 总表：方便你做报告里的主结果/消融表
    out_dir.mkdir(parents=True, exist_ok=True)
    df.sort_values(by="macro_f1", ascending=False).to_csv(out_dir / "all_results.csv", index=False)
    
    # 初始化变量
    text_only_exps = pd.DataFrame()
    image_only_exps = pd.DataFrame()
    best_text = None
    best_image = None
    
    # ========== Text-Only 实验对比 ==========
    text_only_exps = df[df["experiment"].str.contains("text_only", case=False, na=False)].copy()
    # 排除空的 deberta 实验
    text_only_exps = text_only_exps[~text_only_exps["experiment"].str.contains("deberta", case=False, na=False)]
    
    if not text_only_exps.empty:
        # 提取编码器名称
        text_only_exps["encoder_name"] = text_only_exps.apply(
            lambda row: extract_text_encoder_name(row["experiment"], row.get("text_encoder", "")), 
            axis=1
        )
        text_only_exps = text_only_exps.sort_values("macro_f1", ascending=False)
        
        # 去重：如果同一个编码器有多个实验，只保留最好的
        text_only_exps = text_only_exps.drop_duplicates(subset=['encoder_name'], keep='first')
        text_only_exps.to_csv(out_dir / "text_only_results.csv", index=False)
        
        print(f"\n{'='*60}")
        print(f"📊 Text-Only Experiments Comparison")
        print(f"{'='*60}")
        print(text_only_exps[["encoder_name", "macro_f1", "accuracy", "weighted_f1"]].to_string(index=False))
        
        # 找出最佳文本编码器
        if len(text_only_exps) > 0:
            best_text = text_only_exps.iloc[0]
            print(f"\n🏆 Best Text Encoder: {best_text['encoder_name']} (Macro-F1: {best_text['macro_f1']:.4f})")
        
        # 绘制对比图
        plot_encoder_comparison(
            text_only_exps,
            title="Text-Only Encoder Comparison\n(Bar: Macro-F1, Line: Accuracy)",
            out_path=out_dir / "text_only_comparison.png",
        )
    
    # ========== Image-Only 实验对比 ==========
    image_only_exps = df[df["experiment"].str.contains("image_only", case=False, na=False)].copy()
    
    if not image_only_exps.empty:
        # 提取编码器名称
        image_only_exps["encoder_name"] = image_only_exps.apply(
            lambda row: extract_image_encoder_name(row["experiment"], row.get("image_encoder", "")), 
            axis=1
        )
        image_only_exps = image_only_exps.sort_values("macro_f1", ascending=False)
        
        # 去重：如果同一个编码器有多个实验，只保留最好的
        image_only_exps = image_only_exps.drop_duplicates(subset=['encoder_name'], keep='first')
        image_only_exps.to_csv(out_dir / "image_only_results.csv", index=False)
        
        print(f"\n{'='*60}")
        print(f"📊 Image-Only Experiments Comparison")
        print(f"{'='*60}")
        print(image_only_exps[["encoder_name", "macro_f1", "accuracy", "weighted_f1"]].to_string(index=False))
        
        # 找出最佳图像编码器
        if len(image_only_exps) > 0:
            best_image = image_only_exps.iloc[0]
            print(f"\n🏆 Best Image Encoder: {best_image['encoder_name']} (Macro-F1: {best_image['macro_f1']:.4f})")
        
        # 绘制对比图
        plot_encoder_comparison(
            image_only_exps,
            title="Image-Only Encoder Comparison\n(Bar: Macro-F1, Line: Accuracy)",
            out_path=out_dir / "image_only_comparison.png",
        )
    
    # ========== 推荐的最佳组合 ==========
    if best_text is not None and best_image is not None:
        print(f"\n{'='*60}")
        print(f"💡 Recommended Best Combination for Fusion Experiments:")
        print(f"{'='*60}")
        print(f"  Text Encoder: {best_text['encoder_name']}")
        print(f"    - Macro-F1: {best_text['macro_f1']:.4f}")
        print(f"    - Accuracy: {best_text['accuracy']:.4f}")
        print(f"    - Path: {best_text.get('text_encoder', 'N/A')}")
        print(f"")
        print(f"  Image Encoder: {best_image['encoder_name']}")
        print(f"    - Macro-F1: {best_image['macro_f1']:.4f}")
        print(f"    - Accuracy: {best_image['accuracy']:.4f}")
        print(f"    - Path: {best_image.get('image_encoder', 'N/A')}")
        print(f"{'='*60}")

    # ========== 图 1：文本预处理对比（01_text_t0/t1/t2）==========
    # 支持多种命名格式
    text_experiments = df[df["experiment"].str.contains("text_t", case=False, na=False)].copy()
    if not text_experiments.empty:
        # 提取预处理类型
        def extract_text_setting(exp_name):
            if "t0" in exp_name.lower() or "text_t0" in exp_name.lower():
                return "T0 (Raw)"
            elif "t1" in exp_name.lower() or "text_t1" in exp_name.lower():
                return "T1 (Light)"
            elif "t2" in exp_name.lower() or "text_t2" in exp_name.lower():
                return "T2 (Strong)"
            return exp_name
        
        text_experiments["setting"] = text_experiments["experiment"].apply(extract_text_setting)
        # 如果只有标准的 01_text_t0/t1/t2，使用更简洁的标签
        if len(text_experiments) == 3 and all("01_text_t" in exp for exp in text_experiments["experiment"]):
            text_experiments["setting"] = text_experiments["experiment"].str.replace("01_text_", "").str.upper()
        
        text_experiments = text_experiments.sort_values("setting")
        text_experiments.to_csv(out_dir / "text_preprocess_results.csv", index=False)
        
        print(f"\n📊 Text Preprocessing Results:")
        print(text_experiments[["setting", "macro_f1", "accuracy"]].to_string(index=False))
        
        plot_line_left_bar_right(
            text_experiments,
            x_col="setting",
            title="Text Preprocessing Ablation Study\n(Line: Macro-F1, Bar: Accuracy)",
            out_path=out_dir / "text_preprocess_line_bar.png",
        )

    # ========== 图 2：图像增强对比（02_img_basic/strong）==========
    img_experiments = df[df["experiment"].str.contains("img_", case=False, na=False)].copy()
    if not img_experiments.empty:
        # 提取增强类型
        def extract_img_setting(exp_name):
            if "basic" in exp_name.lower():
                return "Basic"
            elif "strong" in exp_name.lower():
                return "Strong"
            return exp_name
        
        img_experiments["setting"] = img_experiments["experiment"].apply(extract_img_setting)
        img_experiments = img_experiments.sort_values("setting")
        img_experiments.to_csv(out_dir / "image_augment_results.csv", index=False)
        
        print(f"\n📊 Image Augmentation Results:")
        print(img_experiments[["setting", "macro_f1", "accuracy"]].to_string(index=False))
        
        plot_line_left_bar_right(
            img_experiments,
            x_col="setting",
            title="Image Augmentation Ablation Study\n(Line: Macro-F1, Bar: Accuracy)",
            out_path=out_dir / "image_augment_line_bar.png",
        )

    print(f"\n✅ Summary saved to: {out_dir/'all_results.csv'}")
    if not text_experiments.empty:
        print(f"✅ Text preprocessing chart: {out_dir/'text_preprocess_line_bar.png'}")
    if not img_experiments.empty:
        print(f"✅ Image augmentation chart: {out_dir/'image_augment_line_bar.png'}")
    if not text_only_exps.empty:
        print(f"✅ Text-Only comparison: {out_dir/'text_only_comparison.png'}")
    if not image_only_exps.empty:
        print(f"✅ Image-Only comparison: {out_dir/'image_only_comparison.png'}")


if __name__ == "__main__":
    main()
