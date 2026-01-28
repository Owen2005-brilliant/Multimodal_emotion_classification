#!/usr/bin/env bash
# 一键顺序运行：融合方法对比实验
# 适用于：RoBERTa + ViT-Base + t1 + strong（你当前选择）
#
# 用法：
#   bash scripts/run_fusion_experiments.sh
#
# 可选覆盖（环境变量）：
#   TEXT_ENCODER=... IMAGE_ENCODER=... TEXT_PREPROCESS=... IMAGE_AUGMENT=...
#   NUM_EPOCHS=... EARLY_STOPPING=...
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TEXT_ENCODER="${TEXT_ENCODER:-./pretrained_models/roberta-base}"
IMAGE_ENCODER="${IMAGE_ENCODER:-./pretrained_models/google_vit-base-patch16-224}"
TEXT_PREPROCESS="${TEXT_PREPROCESS:-t1}"
IMAGE_AUGMENT="${IMAGE_AUGMENT:-strong}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
EARLY_STOPPING="${EARLY_STOPPING:-7}"

# 你代码里支持的融合方法（按你之前的指令顺序）
FUSION_METHODS=(late gated film mlb mfb cross_attention)

echo "=========================================="
echo "Fusion experiments (sequential)"
echo "ROOT_DIR=$ROOT_DIR"
echo "TEXT_ENCODER=$TEXT_ENCODER"
echo "IMAGE_ENCODER=$IMAGE_ENCODER"
echo "TEXT_PREPROCESS=$TEXT_PREPROCESS"
echo "IMAGE_AUGMENT=$IMAGE_AUGMENT"
echo "NUM_EPOCHS=$NUM_EPOCHS"
echo "EARLY_STOPPING=$EARLY_STOPPING"
echo "FUSION_METHODS=${FUSION_METHODS[*]}"
echo "=========================================="

total="${#FUSION_METHODS[@]}"
i=0

for method in "${FUSION_METHODS[@]}"; do
  i=$((i+1))
  exp="05_fusion_${method}"
  out_dir="outputs/${exp}"
  mkdir -p "$out_dir"
  console_log="${out_dir}/console.log"

  echo ""
  echo "[$i/$total] Running: $exp"
  echo "  -> logging to: $console_log"

  # 让每个实验都能连续跑，不需要你手动干预
  python src/train.py \
    --fusion_method "$method" \
    --text_encoder "$TEXT_ENCODER" \
    --image_encoder "$IMAGE_ENCODER" \
    --text_preprocess "$TEXT_PREPROCESS" \
    --image_augment "$IMAGE_AUGMENT" \
    --experiment_name "$exp" \
    --num_epochs "$NUM_EPOCHS" \
    --early_stopping_patience "$EARLY_STOPPING" \
    2>&1 | tee "$console_log"

  echo "✅ Done: $exp"
done

echo ""
echo "🎉 All fusion experiments finished."
echo "Next:"
echo "  python scripts/plot_fusion_methods.py --outputs_dir outputs --out report/figures/fusion_methods_line_bar.png"

