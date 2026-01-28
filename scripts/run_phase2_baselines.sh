#!/bin/bash
# Phase 2: 单模态基线实验

echo "=========================================="
echo "Phase 2: 单模态基线（确定 Backbone）"
echo "=========================================="

# 使用 Phase 1 确定的最优预处理配置（假设为 t1 和 basic）
TEXT_PREPROCESS="t1"
IMAGE_AUGMENT="basic"

# 2.1 文本编码器对比
echo "Running: Text Encoder Comparison"

python -m src.train \
    --config configs/base.yaml \
    --experiment_name text_only_bertweet \
    --model_type text_only \
    --text_encoder vinai/bertweet-base \
    --text_preprocess $TEXT_PREPROCESS

python -m src.train \
    --config configs/base.yaml \
    --experiment_name text_only_twitter_roberta \
    --model_type text_only \
    --text_encoder cardiffnlp/twitter-roberta-base-sentiment \
    --text_preprocess $TEXT_PREPROCESS

python -m src.train \
    --config configs/base.yaml \
    --experiment_name text_only_roberta \
    --model_type text_only \
    --text_encoder roberta-base \
    --text_preprocess $TEXT_PREPROCESS

# 2.2 图像编码器对比
echo "Running: Image Encoder Comparison"

python -m src.train \
    --config configs/base.yaml \
    --experiment_name image_only_vit \
    --model_type image_only \
    --image_encoder google/vit-base-patch16-224 \
    --image_augment $IMAGE_AUGMENT

python -m src.train \
    --config configs/base.yaml \
    --experiment_name image_only_swin \
    --model_type image_only \
    --image_encoder microsoft/swin-tiny-patch4-window7-224 \
    --image_augment $IMAGE_AUGMENT

python -m src.train \
    --config configs/base.yaml \
    --experiment_name image_only_resnet \
    --model_type image_only \
    --image_encoder resnet50 \
    --image_augment $IMAGE_AUGMENT

echo "=========================================="
echo "Phase 2 Complete!"
echo "Please check results and determine best text_encoder and image_encoder"
echo "=========================================="
