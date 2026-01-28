#!/bin/bash
# 评估脚本

# 评估最佳模型
echo "Evaluating best model..."
python src/evaluate.py \
    --checkpoint outputs/best_model.pt \
    --data_dir data \
    --output_dir evaluation_results \
    --analyze_errors

echo "Evaluation completed!"
