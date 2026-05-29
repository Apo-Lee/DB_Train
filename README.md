# DB1404 手写汉字分类

基于 PyTorch 的 DB1404 手写汉字分类项目，支持 ResNet34、VGG16 和 AlexNet 三种模型架构。项目针对单通道灰度图进行定制，内置在线数据增强、Dropout、标签平滑和 AdamW 正则化。

---

## 项目结构

```
DB1404/
├── src/
│   ├── dataset.py      # 数据加载、在线增强、clean_ratio 控制
│   ├── model.py        # ResNet34 / VGG16 / AlexNet 模型定义
│   ├── train.py        # 训练循环、CSV 日志、最佳模型保存
│   ├── metrics.py      # Top-1 / Top-5 / Macro F1 评估
│   ├── inference.py    # 单张图片推理
│   └── main.py         # 训练入口脚本
├── DB1404/DB1404/      # 数据集目录
├── results/            # 训练输出目录
├── pyproject.toml      # 项目依赖
└── README.md           # 本文档
```

---

## 环境准备

```powershell
# 激活虚拟环境
.venv\Scripts\Activate.ps1
```

依赖通过 `pyproject.toml` 管理，主要包含：
- torch
- torchvision
- numpy
- scikit-learn
- tqdm
- Pillow

---

## 数据集说明

- 数据集目录：`DB1404/DB1404`
- 类别数：1,404
- 图像尺寸：64×64
- 图像通道：灰度图 1ch

---

## 主要实验命令

```powershell
# ========== 实验 1: ResNet34 无增强（正则化加强） ==========
uv run python src/main.py \
    --model resnet34 --epochs 30 --batch-size 64 --lr 1e-3 \
    --no-augment \
    --dropout 0.6 --label-smoothing 0.15 --weight-decay 5e-4 \
    --save-dir results/exp1_resnet34_no_aug

# ========== 实验 2: ResNet34 + 增强 ==========
uv run python src/main.py \
    --model resnet34 --epochs 30 --batch-size 64 --lr 1e-3 \
    --clean-ratio 0.5 \
    --dropout 0.5 --label-smoothing 0.1 --weight-decay 1e-4 \
    --save-dir results/exp2_resnet34_aug05

# ========== 实验 3: AlexNet + 增强 ==========
uv run python src/main.py \
    --model alexnet --epochs 30 --batch-size 64 --lr 1e-3 \
    --clean-ratio 0.5 \
    --dropout 0.5 --label-smoothing 0.1 --weight-decay 1e-4 \
    --save-dir results/exp3_alexnet_aug05

# ========== 实验 4: VGG16 + 增强 ==========
uv run python src/main.py \
    --model vgg16 --epochs 30 --batch-size 64 --lr 1e-3 \
    --clean-ratio 0.5 \
    --dropout 0.5 --label-smoothing 0.1 --weight-decay 1e-4 \
    --save-dir results/exp4_vgg16_aug05
```

---

## 训练入口与配置

运行训练：

```powershell
python src/main.py --model resnet34 --batch-size 64 --epochs 30 --lr 1e-3
```

核心参数：

- `--model`: `resnet34` / `vgg16` / `alexnet`
- `--data-root`: 数据集根目录，默认 `DB1404/DB1404`
- `--batch-size`: 批次大小
- `--epochs`: 训练轮数
- `--lr`: 初始学习率
- `--img-size`: 输入尺寸，默认 `64`
- `--num-workers`: 数据加载线程数
- `--val-ratio`: 验证集比例，默认 `0.2`
- `--no-augment`: 关闭增强
- `--clean-ratio`: 保留原始图像比例，默认 `0.2`
- `--no-pretrained`: 从头训练（当前单通道模型不使用 ImageNet 预训练）
- `--save-dir`: 保存目录，默认 `results`
- `--device`: `auto` / `cpu` / `cuda`
- `--dropout`: Dropout 概率
- `--label-smoothing`: 标签平滑系数
- `--weight-decay`: AdamW 正则化系数

---

## 数据增强设计

训练时默认启用增强。增强流程为：

- 以 `clean_ratio` 概率直接返回干净图像
- 否则应用随机增强

增强操作包括：

- `RandomRotation(±15°)`
- `RandomAffine` 平移 `(0.1, 0.1)`
- `RandomZoom` 放大裁剪（1.0~1.3）
- `RandomGridDistortion` 网格畸变
- `RandomResizedCrop` 缩放 0.8~1.0
- `ColorJitter(brightness=0.5~1.0)`
- `GaussianBlur`
- `AddBlackNoise`

验证阶段仅做 Resize、ToTensor、Normalize，不做增强。

---

## 模型结构说明

- `ResNet34`：基于 torchvision ResNet34 改造，第一层改为 1 通道输入，最后分类层前加入 Dropout
- `VGG16`：自定义单通道 VGG16，包含 BatchNorm 和 Dropout
- `AlexNet`：自定义单通道 AlexNet，包含 BatchNorm 和 Dropout

---

## 输出与日志

训练结果会保存到 `--save-dir` 指定目录，主要包含：

- `best_model.pth`：验证集最佳模型权重
- `training_log.csv`：每个 epoch 的训练/验证损失、Acc、F1、Top-5 Acc、LR、耗时

默认保存目录为 `results/`，建议使用 `results/exp*` 进行实验管理。

---

## 推理示例

`src/inference.py` 支持单张图片推理，默认使用 `resnet34` 模型结构。

```powershell
python src/inference.py --image DB1404/DB1404/0001/0001+1.jpg --checkpoint results/exp1_resnet34_no_aug/best_model.pth --num-classes 1404 --top-k 5
```

---

## 训练日志字段

CSV 文件字段：

`epoch,train_loss,train_acc,train_f1,train_top5_acc,val_loss,val_acc,val_f1,val_top5_acc,lr,time_sec`

---

## 备注

- `--no-augment` 可以完整关闭数据增强
- `--clean-ratio` 控制“保留干净图像”的概率
- 当前 `src/inference.py` 仅加载 `ResNet34`，若要使用其它结构请扩展脚本
