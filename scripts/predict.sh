#!/bin/bash
# 预测脚本

# 单模型预测
echo "Single model prediction..."
python src/predict.py \
    --checkpoint outputs/best_model.pt \
    --test_file test_without_label.txt \
    --data_dir data \
    --output predictions.txt

# 使用 TTA 预测
echo "Prediction with TTA..."
python src/predict.py \
    --checkpoint outputs/best_model.pt \
    --test_file test_without_label.txt \
    --data_dir data \
    --output predictions_tta.txt \
    --use_tta \
    --n_tta 5

# K-Fold Ensemble 预测 (需要先完成 K-Fold 训练)
# python src/predict.py \
#     --ensemble outputs/kfold/fold_1/best_model.pt \
#               outputs/kfold/fold_2/best_model.pt \
#               outputs/kfold/fold_3/best_model.pt \
#               outputs/kfold/fold_4/best_model.pt \
#               outputs/kfold/fold_5/best_model.pt \
#     --test_file test_without_label.txt \
#     --output predictions_ensemble.txt

echo "Prediction completed!"
