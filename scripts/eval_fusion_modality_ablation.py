"""
在同一个“已训练好的融合模型”上做模态消融评估（验证集）：

- both: 文本 + 图像（正常）
- text_only: 仅文本（强制 image_missing=True）
- image_only: 仅图像（强制 text_missing=True）

特点：
- 不重新训练，只加载 best_model.pt
- 使用训练时同样的 val split（由 checkpoint 里的 config.data.val_ratio + config.train.seed 决定）

用法：
  python scripts/eval_fusion_modality_ablation.py --checkpoint outputs/<exp>/best_model.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import create_dataloaders, load_data_from_file, get_class_weights
from src.models.multimodal import MultimodalClassifier, FocalLoss
from src.utils.metrics import compute_metrics


def _load_tokenizer(text_encoder: str):
    """
    复用 train.py 的“本地路径失败则回退到 HF 名称”的逻辑（简化版）。
    """
    try:
        return AutoTokenizer.from_pretrained(text_encoder)
    except Exception:
        model_name = text_encoder
        if "/" in model_name and not os.path.isdir(model_name):
            parts = model_name.replace("\\", "/").split("/")
            if "pretrained_models" in parts:
                model_name = parts[-1].replace("_", "/")
                if "microsoft" in model_name and "deberta" in model_name:
                    model_name = "microsoft/deberta-v3-base"
                elif "vinai" in model_name and "bertweet" in model_name:
                    model_name = "vinai/bertweet-base"
                elif "cardiffnlp" in model_name:
                    model_name = "cardiffnlp/twitter-roberta-base-sentiment"
                elif "roberta" in model_name and "base" in model_name:
                    model_name = "roberta-base"
        return AutoTokenizer.from_pretrained(model_name)


def _build_criterion(config, device: torch.device) -> nn.Module:
    if config.train.loss_type == "weighted_ce":
        train_data = load_data_from_file(config.data.train_file)
        class_weights = get_class_weights(train_data).to(device)
        return nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=getattr(config.train, "label_smoothing", 0.0)
        )
    if config.train.loss_type == "focal":
        train_data = load_data_from_file(config.data.train_file)
        class_weights = get_class_weights(train_data).to(device)
        return FocalLoss(gamma=config.train.focal_gamma, alpha=class_weights)
    return nn.CrossEntropyLoss(label_smoothing=getattr(config.train, "label_smoothing", 0.0))


def _load_fusion_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]

    model = MultimodalClassifier(
        text_encoder_name=config.model.text_encoder,
        image_encoder_name=config.model.image_encoder,
        fusion_method=config.model.fusion_method,
        hidden_dim=config.model.hidden_dim,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout,
        modality_dropout=0.0,  # 推理时关闭
        freeze_encoders=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def eval_one_mode(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    mode: str,
    tokenizer,
) -> Tuple[float, Dict[str, float]]:
    """
    mode: both | text_only | image_only
    """
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in tqdm(val_loader, desc=f"Eval ({mode})"):
        labels = batch["label"].to(device)

        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # 原始缺失标记（数据层面）
        text_missing = batch["text_missing"].to(device)
        image_missing = batch["image_missing"].to(device)

        if mode == "text_only":
            # 强制“图像缺失”
            image_missing = torch.ones_like(image_missing, dtype=torch.bool)
            # 可选：把图像置零，避免“真实图像信息”被编码器利用（但仍会跑一次 encoder）
            images = torch.zeros_like(images)
        elif mode == "image_only":
            # 强制“文本缺失”
            text_missing = torch.ones_like(text_missing, dtype=torch.bool)
            # 可选：把文本置为全 PAD（即使计算了 text encoder，也不会携带有效信息）
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            input_ids = torch.full_like(input_ids, pad_id)
            attention_mask = torch.zeros_like(attention_mask)
        elif mode == "both":
            pass
        else:
            raise ValueError(f"Unknown mode: {mode}")

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=images,
            text_missing=text_missing,
            image_missing=image_missing,
        )
        logits = output["logits"]

        loss = criterion(logits, labels)
        total_loss += float(loss.item())

        preds = logits.argmax(dim=-1).detach().cpu().numpy().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(val_loader))
    metrics = compute_metrics(all_preds, all_labels)
    return avg_loss, metrics


def main():
    ap = argparse.ArgumentParser(description="Evaluate fusion model with modality ablations on validation set")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    ap.add_argument(
        "--modes",
        type=str,
        default="both,text_only,image_only",
        help="Comma-separated modes: both,text_only,image_only",
    )
    ap.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model, config = _load_fusion_model(args.checkpoint, device=device)

    tokenizer = _load_tokenizer(config.model.text_encoder)

    # 创建与训练一致的 val split
    _, val_loader, _ = create_dataloaders(
        data_dir=config.data.data_dir,
        train_file=config.data.train_file,
        tokenizer=tokenizer,
        text_preprocess_mode=config.data.text_preprocess,
        image_augment_type=config.data.image_augment,
        max_length=config.data.max_text_length,
        image_size=config.data.image_size,
        batch_size=config.train.batch_size,
        val_ratio=config.data.val_ratio,
        seed=config.train.seed,
        num_workers=config.train.num_workers,
        use_caption=config.data.use_caption,
        caption_file=config.data.caption_file if config.data.use_caption else None,
        return_raw_text=False,
    )

    criterion = _build_criterion(config, device=device)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    print("\n" + "=" * 72)
    print("Fusion model modality ablation on VAL (same trained checkpoint)")
    print("=" * 72)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Fusion: {config.model.fusion_method} | Text: {config.model.text_encoder} | Image: {config.model.image_encoder}")
    print(f"Preprocess: {config.data.text_preprocess} | Aug: {config.data.image_augment} | Loss: {config.train.loss_type}")
    print("-" * 72)
    print(f"{'Mode':<12} {'ValLoss':<10} {'Macro-F1':<10} {'Accuracy':<10}")
    print("-" * 72)

    for mode in modes:
        val_loss, metrics = eval_one_mode(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            mode=mode,
            tokenizer=tokenizer,
        )
        print(f"{mode:<12} {val_loss:<10.4f} {metrics.get('macro_f1', 0.0):<10.4f} {metrics.get('accuracy', 0.0):<10.4f}")

    print("=" * 72)


if __name__ == "__main__":
    main()

