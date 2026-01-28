#!/bin/bash
# 训练脚本

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0

# 基础训练
echo "Training base model..."
python src/train.py \
    --config configs/base.yaml \
    --experiment_name base_experiment

# Gated Fusion 训练
echo "Training Gated Fusion model..."
python src/train.py \
    --config configs/gated_fusion.yaml \
    --experiment_name gated_fusion_experiment

# 不同融合方法对比
for fusion in late gated film mlb; do
    echo "Training ${fusion} fusion..."
    python src/train.py \
        --fusion_method $fusion \
        --experiment_name ${fusion}_fusion \
        --batch_size 32 \
        --num_epochs 20
done

# 不同预处理对比
for preprocess in t0 t1 t2; do
    echo "Training with ${preprocess} preprocessing..."
    python src/train.py \
        --text_preprocess $preprocess \
        --experiment_name preprocess_${preprocess} \
        --batch_size 32
done

# 不同 Loss 对比
for loss in ce weighted_ce focal; do
    echo "Training with ${loss} loss..."
    python src/train.py \
        --loss_type $loss \
        --experiment_name loss_${loss} \
        --batch_size 32
done

echo "All experiments completed!"
