# 多模态情感分类 (Multimodal Sentiment Classification)

> 华东师范大学 人工智能期末大作业

## 📋 任务描述

给定配对的文本（.txt）+ 图片（.jpg），预测情感标签：
- **positive** - 积极情感
- **neutral** - 中性情感  
- **negative** - 消极情感

## 🏗️ 项目结构

```
project5/
├── data/                           # 原始数据
│   ├── {guid}.jpg                  # 图片文件
│   └── {guid}.txt                  # 文本文件
├── src/
│   ├── data/
│   │   ├── dataset.py              # Dataset 类
│   │   ├── preprocess.py           # 文本预处理 T0/T1/T2
│   │   └── augment.py              # 图像增强
│   ├── models/
│   │   ├── text_encoder.py         # 文本编码器
│   │   ├── image_encoder.py        # 图像编码器
│   │   ├── fusion/                 # 融合模块
│   │   │   ├── late_fusion.py      # Late Fusion
│   │   │   ├── gated_fusion.py     # Gated Fusion
│   │   │   ├── film.py             # FiLM
│   │   │   ├── mlb.py              # MLB/MFB
│   │   │   └── cross_attention.py  # Cross-Attention
│   │   ├── multimodal.py           # 主模型
│   │   └── clip_model.py           # CLIP 模型
│   ├── utils/
│   │   ├── config.py               # 配置管理
│   │   ├── metrics.py              # 评估指标
│   │   ├── logger.py               # 日志
│   │   └── seed.py                 # 随机种子
│   ├── train.py                    # 训练脚本
│   ├── evaluate.py                 # 评估脚本
│   └── predict.py                  # 预测脚本
├── configs/                        # 配置文件
├── scripts/                        # 运行脚本
├── notebooks/                      # Jupyter 笔记本
├── outputs/                        # 输出目录
├── requirements.txt
└── README.md
```

## 🔧 环境配置

### 1. 创建虚拟环境
```bash
conda create -n multimodal python=3.9
conda activate multimodal
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 主要依赖版本
- Python >= 3.9
- PyTorch >= 2.0.0
- Transformers >= 4.30.0
- open-clip-torch >= 2.20.0

## 🚀 快速开始

### 1. 训练模型

```bash
# 使用默认配置训练
python src/train.py --config configs/base.yaml

# 指定参数训练
python src/train.py \
    --config configs/gated_fusion.yaml \
    --experiment_name my_experiment \
    --batch_size 32 \
    --num_epochs 20

# 训练 Gated Fusion 模型
python src/train.py \
    --fusion_method gated \
    --text_encoder vinai/bertweet-base \
    --image_encoder google/vit-base-patch16-224
```

### 2. 评估模型

```bash
python src/evaluate.py \
    --checkpoint outputs/best_model.pt \
    --data_dir data
```

### 3. 生成预测

```bash
# 单模型预测
python src/predict.py \
    --checkpoint outputs/best_model.pt \
    --test_file test_without_label.txt \
    --output predictions.txt
```

## 📊 模型架构

### 支持的文本编码器
| 模型 | 说明 |
|------|------|
| `vinai/bertweet-base` | Twitter 专用预训练（推荐） |
| `cardiffnlp/twitter-roberta-base-sentiment` | 情感任务微调 |
| `roberta-base` | 通用强模型 |
| `microsoft/deberta-v3-base` | SOTA 级别 |

### 支持的图像编码器
| 模型 | 说明 |
|------|------|
| `google/vit-base-patch16-224` | Vision Transformer |
| `microsoft/swin-tiny-patch4-window7-224` | Swin Transformer |
| `resnet50` | CNN 基线 |

### 支持的融合方法
| 方法 | 说明 |
|------|------|
| `late` | Late Fusion（基线） |
| `gated` | Gated Fusion（推荐） |
| `film` | FiLM 调制 |
| `mlb` | 低秩双线性池化 |
| `cross_attention` | Cross-Attention |
| `clip` | CLIP 特征 |

## 📝 配置文件

配置文件位于 `configs/` 目录：

```yaml
# configs/base.yaml
data:
  text_preprocess: "t1"      # t0, t1, t2
  image_augment: "basic"     # basic, strong

model:
  fusion_method: "gated"
  hidden_dim: 512
  dropout: 0.3

train:
  batch_size: 32
  num_epochs: 20
  learning_rate: 2e-5
  loss_type: "weighted_ce"   # ce, weighted_ce, focal
```

## 🧪 实验设计

### 消融实验
1. **单模态基线**：Text-only, Image-only
2. **融合方法对比**：Late vs Gated vs FiLM vs MLB vs Cross-Attention
3. **预处理对比**：T0 vs T1 vs T2
4. **增强对比**：基础增强 vs 强增强

### 创新探索
- CLIP 路线
- BLIP Caption 增强
- Modality Dropout
- 对齐约束 Loss
- K-Fold 交叉验证
- TTA + Ensemble

## 📈 实验结果

| 模型 | Val Acc | Val Macro-F1 |
|------|---------|--------------|
| Text-only | - | - |
| Image-only | - | - |
| Late Fusion | - | - |
| Gated Fusion | - | - |
| CLIP + Gate | - | - |

## 📁 输出文件格式

预测结果文件格式：
```
guid,tag
8,positive
1576,negative
2320,neutral
...
```

## 👤 作者

- 学号后三位：406
- 随机种子：406

## 📚 参考文献

1. [Hadamard Product for Low-rank Bilinear Pooling (ICLR 2017)](https://arxiv.org/abs/1610.04325)
2. [FiLM: Visual Reasoning with a General Conditioning Layer (AAAI 2018)](https://arxiv.org/abs/1709.07871)
3. [CLIP: Learning Transferable Visual Models (ICML 2021)](https://arxiv.org/abs/2103.00020)
4. [BERTweet: A Pre-trained Language Model for English Tweets (EMNLP 2020)](https://arxiv.org/abs/2005.10200)

## 📜 License

MIT License
