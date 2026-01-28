# 多模态情感分类 (Multimodal Sentiment Classification)

> 张辰阳 人工智能期末大作业  
> 学号后三位：406 | 随机种子：406

## 📋 任务描述

给定配对的文本（.txt）+ 图片（.jpg），预测情感标签：
- **positive** - 积极情感
- **neutral** - 中性情感  
- **negative** - 消极情感

**评估指标**：以 **Macro-F1** 为主，**Accuracy**辅助判断

---

## 🔧 环境配置

### 1. 创建虚拟环境

```bash
# 使用 conda (推荐)
conda create -n multimodal python=3.9
conda activate multimodal
# 或使用 venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 下载预训练模型（离线环境）

如果服务器无法直接访问 HuggingFace，需要先下载模型：

```bash
# 下载所有需要的预训练模型
python download.py
```
模型将保存在 `pretrained_models/` 目录下。
> 注意这个目录要放在根目录下

---

## 📁 项目文件结构

```
project5/
├── data/                              # 原始数据目录
│   ├── {guid}.jpg                     # 图片文件
│   └── {guid}.txt                     # 文本文件
├── pretrained_models/                  # 预训练模型目录（需下载）
│   ├── vinai_bertweet-base/
│   ├── roberta-base/
│   ├── google_vit-base-patch16-224/
│   └── ...
├── src/                                # 源代码目录
│   ├── data/                          # 数据处理模块
│   │   ├── __init__.py
│   │   ├── dataset.py                 # Dataset 类和 DataLoader 创建
│   │   ├── preprocess.py              # 文本预处理（T0/T1/T2）
│   │   └── augment.py                # 图像增强（Basic/Strong）
│   ├── models/                         # 模型定义
│   │   ├── __init__.py
│   │   ├── text_encoder.py            # 文本编码器
│   │   ├── image_encoder.py           # 图像编码器
│   │   ├── multimodal.py             # 多模态分类器主模型
│   │   ├── clip_model.py             # CLIP 模型
│   │   └── fusion/                    # 融合模块
│   │       ├── __init__.py
│   │       ├── late_fusion.py         # Late Fusion（基线）
│   │       ├── gated_fusion.py        # Gated Fusion（门控融合）
│   │       ├── film.py                # FiLM（特征调制）
│   │       ├── mlb.py                 # MLB/MFB（低秩双线性池化）
│   │       └── cross_attention.py     # Cross-Attention（跨模态注意力）
│   ├── utils/                         # 工具模块
│   │   ├── __init__.py
│   │   ├── config.py                  # 配置管理（DataConfig, ModelConfig, TrainConfig）
│   │   ├── metrics.py                 # 评估指标（Macro-F1, Accuracy 等）
│   │   ├── logger.py                  # 日志记录
│   │   └── seed.py                    # 随机种子设置
│   ├── train.py                       # 训练脚本
│   ├── evaluate.py                    # 评估脚本
│   └── predict.py                     # 预测脚本（生成测试集结果）
├── scripts/                           # 辅助脚本
│   ├── download.py                    # 下载预训练模型
│   ├── generate_caption.py            # 生成 BLIP Caption
│   ├── eval_fusion_modality_ablation.py  # 模态消融评估（同一模型）
│   ├── summarize_results.py           # 汇总所有实验结果
│   ├── plot_*.py                      # 可视化脚本
│   │   ├── plot_fusion_methods.py     # 融合方法对比图
│   │   ├── plot_loss_functions.py     # 损失函数对比图
│   │   ├── plot_modality_dropout.py   # Modality Dropout 对比图
│   │   ├── plot_alignment_loss.py     # Alignment Loss 对比图
│   │   ├── plot_blip_caption.py       # BLIP Caption 对比图
│   │   └── plot_training_curves.py    # 训练曲线图
│   └── run_*.sh                       # 批量实验脚本
├── notebooks/                         # Jupyter 笔记本
│   └── 01_eda.ipynb                   # 数据探索性分析
├── train.txt                          # 训练集（格式：guid,tag）
├── test_without_label.txt             # 测试集（格式：guid,null）
├── requirements.txt                   # Python 依赖
├── download.py                        # 模型下载脚本
├── .gitignore                        # Git 忽略文件
└── README.md                          # 本文件
```

---

## 🚀 完整执行流程

### 步骤 1: 环境准备

```bash
# 1. 创建并激活虚拟环境
conda create -n multimodal python=3.9
conda activate multimodal

# 2. 安装依赖
pip install -r requirements.txt

# 3. 下载预训练模型（如果服务器无法访问 HuggingFace）
python download.py
```

### 步骤 2: 数据准备

确保数据目录结构如下：
```
project5/
├── data/
│   ├── 0.jpg, 0.txt
│   ├── 1.jpg, 1.txt
│   └── ...
├── train.txt
└── test_without_label.txt
```

### 步骤 3: 训练模型

```bash
python src/train.py \
    --model_type multimodal \                                         可选text-only/image-only/multimodal
    --fusion_method film \                                            可选六种候选融合模型
    --text_encoder ./pretrained_models/roberta-base \                 可选三种候选模型：BERTweet、RoBERTa、Twitter-RoBERTa
    --image_encoder ./pretrained_models/google_vit-base-patch16-224 \ 可选三种候选模型：Swin-Tiny、ViT-Base、ResNet50
    --text_preprocess t1 \                                            可选t0/t1/t2三种策略
    --image_augment strong \                                          可选basic/strong两种处理策略
    --loss_type weighted_ce \                                         可选三种损失函数：CE、Weighted CE、Focal Loss
    --modality_dropout 0.10 \
    --experiment_name 11_final_model \                                指定输出目录名字
    --num_epochs 50 \
    --early_stopping_patience 7 \
```

### 步骤 4: 结果可视化

```bash
# 汇总所有实验结果
python scripts/summarize_results.py \
    --outputs_dir outputs \
    --out_dir report/figures

# 融合方法对比
python scripts/plot_fusion_methods.py \
    --outputs_dir outputs \
    --out report/figures/fusion_methods_comparison.png

# 损失函数对比
python scripts/plot_loss_functions.py \
    --outputs_dir outputs \
    --out report/figures/loss_functions_comparison.png

# Modality Dropout 对比
python scripts/plot_modality_dropout.py \
    --outputs_dir outputs \
    --out report/figures/modality_dropout_comparison.png

# BLIP Caption 对比
python scripts/plot_blip_caption.py \
    --outputs_dir outputs \
    --out report/figures/blip_caption_comparison.png
```

### 步骤 5: 模态消融评估（同一模型）

在已训练好的融合模型上评估不同输入模式：

```bash
python scripts/eval_fusion_modality_ablation.py \
    --checkpoint outputs/11_final_model/best_model.pt
```

这将输出：
- **both**: 文本+图像（正常）
- **text_only**: 仅文本（强制图像缺失）
- **image_only**: 仅图像（强制文本缺失）

### 步骤 6: 生成测试集预测

```bash
python src/predict.py \
    --checkpoint outputs/11_final_model/best_model.pt \
    --test_file test_without_label.txt \
    --data_dir data \
    --output predictions.txt
```

输出文件格式：
```
guid,tag
0,positive
1,negative
2,neutral
...
```
---

## 📚 参考文献与参考实现

### 核心论文

1. **FiLM (Feature-wise Linear Modulation)**
   - Perez, E., et al. (2018). "FiLM: Visual Reasoning with a General Conditioning Layer." *AAAI 2018*.
   - arXiv: [1709.07871](https://arxiv.org/abs/1709.07871)
   - 实现位置: `src/models/fusion/film.py`

2. **MLB/MFB (Multi-modal Low-rank Bilinear Pooling)**
   - Kim, J. H., et al. (2017). "Hadamard Product for Low-rank Bilinear Pooling." *ICLR 2017*.
   - arXiv: [1610.04325](https://arxiv.org/abs/1610.04325)
   - 实现位置: `src/models/fusion/mlb.py`

3. **CLIP (Contrastive Language-Image Pre-training)**
   - Radford, A., et al. (2021). "Learning Transferable Visual Models From Natural Language Supervision." *ICML 2021*.
   - arXiv: [2103.00020](https://arxiv.org/abs/2103.00020)
   - 实现位置: `src/models/clip_model.py`
   - 参考仓库: [OpenCLIP](https://github.com/mlfoundations/open_clip)

4. **Gated Fusion**
   - Arevalo, J., et al. (2017). "Gated Multimodal Units for Information Fusion." *ICLR 2017 Workshop*.
   - arXiv: [1702.01992](https://arxiv.org/abs/1702.01992)
   - 实现位置: `src/models/fusion/gated_fusion.py`

5. **Cross-Modal Attention**
   - Lu, J., et al. (2019). "ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks." *NeurIPS 2019*.
   - arXiv: [1908.02265](https://arxiv.org/abs/1908.02265)
   - 实现位置: `src/models/fusion/cross_attention.py`

6. **BLIP (Bootstrapping Language-Image Pre-training)**
   - Li, J., et al. (2022). "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation." *ICML 2022*.
   - arXiv: [2201.12086](https://arxiv.org/abs/2201.12086)
   - 参考仓库: [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)

### 数据增强与预处理

- **RandAugment**: Cubuk, E. D., et al. (2020). "RandAugment: Practical automated data augmentation with a reduced search space." *CVPR 2020*.
- **文本清理策略**: 参考了 Twitter 情感分析的最佳实践

---

## 📝 输出文件说明

### 训练输出 (`outputs/{experiment_name}/`)

- `best_model.pt`: 最佳模型权重（基于验证集 Macro-F1）
- `config.yaml`: 实验配置（完整参数）
- `results.json`: 实验结果（包含训练历史、最终指标）
- `train.log`: 训练日志
- `tensorboard/`: TensorBoard 日志（可用 `tensorboard --logdir outputs/` 查看）

### 预测输出

- `predictions.txt`: CSV 格式，包含 `guid,tag` 两列

---

## 📧 联系方式

如有问题，请通过 GitHub Issues 反馈。
