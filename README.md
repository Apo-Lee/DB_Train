# DB1404 手写汉字分类

基于 PyTorch 的 DB1404 手写汉字数据集分类项目，支持 ResNet34、VGG16、AlexNet 三种模型架构，内置在线数据增强和详细的训练指标记录。

---

## 项目结构

```
DB1404/
├── src/
│   ├── dataset.py      # 数据加载与在线增强
│   ├── model.py        # ResNet34 / VGG16 / AlexNet 模型定义
│   ├── train.py        # 训练循环与 CSV 日志输出
│   ├── metrics.py      # 评估指标计算 (Acc / F1 / Top5)
│   ├── inference.py    # 单张图片推理
│   └── main.py         # 训练入口脚本
├── DB1404/DB1404/      # 数据集目录 (1,404 类手写汉字)
├── results/            # 训练输出目录
│   ├── best_model.pth  # 最佳模型权重
│   └── training_log.csv # 训练日志 (每 epoch 自动更新)
├── pyproject.toml      # 项目依赖
└── README.md           # 本文档
```

---

## 环境准备

```powershell
# 激活虚拟环境
.venv\Scripts\Activate.ps1

# 依赖已包含在 pyproject.toml 中：
# torch, torchvision, numpy, scikit-learn, tqdm, Pillow
```

---

## 数据集

- **名称**: DB1404
- **类别数**: 1,404 类
- **每类样本**: ~440 张
- **总样本数**: ~445,000 张
- **图像尺寸**: 64 × 64 像素
- **通道**: 单通道灰度图 (1ch)

目录结构：
```
DB1404/DB1404/
├── 0001/
│   ├── 0001+1.jpg
│   ├── 0001+2.jpg
│   └── ...
├── 0002/
│   ├── 0002+1.jpg
│   └── ...
└── ...
```

---

## 快速开始

### 1. 训练 ResNet34（推荐）

```powershell
python src/main.py --model resnet34 --batch-size 128 --epochs 30 --lr 1e-3 --no-pretrained
```

### 2. 训练 VGG16

```powershell
python src/main.py --model vgg16 --batch-size 64 --epochs 30 --lr 1e-3 --no-pretrained
```

### 3. 训练 AlexNet

```powershell
python src/main.py --model alexnet --batch-size 128 --epochs 30 --lr 1e-3 --no-pretrained
```

---

## 完整参数说明

### 模型选择

| 参数 | 可选值 | 默认值 | 说明 |
|------|--------|--------|------|
| `--model` | `resnet34` / `vgg16` / `alexnet` | `resnet34` | 选择模型架构 |

### 数据参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data-root` | `DB1404/DB1404` | 数据集根目录 |
| `--batch-size` | `128` | 批次大小 |
| `--img-size` | `64` | 输入图像尺寸 |
| `--num-workers` | `4` | 数据加载线程数 |
| `--val-ratio` | `0.2` | 验证集比例 (0~1) |

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | `30` | 训练轮数 |
| `--lr` | `1e-3` | 初始学习率 |
| `--no-pretrained` | `False` | 不使用 ImageNet 预训练权重 |
| `--save-dir` | `results` | 模型和日志保存目录 |
| `--device` | `auto` | 计算设备 (`auto` / `cpu` / `cuda`) |

### 数据增强参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--no-augment` | `False` | 禁用数据增强 |
| `--clean-ratio` | `0.2` | 保留原始干净图像的比例 (0~1) |

> `--clean-ratio 0.2` 表示：20% 概率返回干净图像，80% 概率应用增强

---

## 数据增强操作

训练时自动应用的增强（随机组合）：

| 增强操作 | 概率 | 参数 |
|----------|------|------|
| 随机旋转 | 100% | ±15° |
| 随机平移 | 100% | 10% |
| 随机缩放 | 50% | 1.0x ~ 1.3x |
| 网格畸变 | 30% | 6×6 网格, magnitude=3 |
| 随机裁剪 | 30% | scale=0.8~1.0 |
| 亮度调整 | 50% | brightness=0.5~1.0 |
| 高斯模糊 | 30% | radius=1.0 |
| 黑色噪点 | 50% | density=0.02 |

---

## 训练日志

每完成一个 epoch，自动记录到 `results/training_log.csv`：

```csv
epoch,train_loss,train_acc,train_f1,train_top5_acc,val_loss,val_acc,val_f1,val_top5_acc,lr,time_sec
1,5.234100,12.3400,10.5600,28.9000,4.876500,15.6700,13.2100,32.4500,0.001000,125.3
2,4.123400,18.5600,16.7800,35.2000,3.987600,20.3400,18.4500,38.1000,0.001000,123.1
...
```

| 字段 | 说明 |
|------|------|
| `epoch` | 训练轮次 |
| `train_loss` | 训练集平均损失 |
| `train_acc` | 训练集 Top-1 准确率 (%) |
| `train_f1` | 训练集 Macro F1 Score (%) |
| `train_top5_acc` | 训练集 Top-5 准确率 (%) |
| `val_loss` | 验证集平均损失 |
| `val_acc` | 验证集 Top-1 准确率 (%) |
| `val_f1` | 验证集 Macro F1 Score (%) |
| `val_top5_acc` | 验证集 Top-5 准确率 (%) |
| `lr` | 当前学习率 |
| `time_sec` | 该 epoch 耗时 (秒) |

---

## 常用命令示例

### 基础训练

```powershell
# ResNet34，默认配置
python src/main.py --model resnet34

# VGG16，较小 batch（显存不足时）
python src/main.py --model vgg16 --batch-size 64

# AlexNet，快速试验
python src/main.py --model alexnet --epochs 10
```

### 调整数据增强

```powershell
# 保留 30% 干净图像，70% 增强
python src/main.py --model resnet34 --clean-ratio 0.3

# 保留 10% 干净图像，更激进的增强
python src/main.py --model resnet34 --clean-ratio 0.1

# 完全禁用增强
python src/main.py --model resnet34 --no-augment
```

### 调整训练超参

```powershell
# 更多轮数，更小学习率
python src/main.py --model resnet34 --epochs 50 --lr 5e-4

# 更大 batch，更多线程
python src/main.py --model resnet34 --batch-size 256 --num-workers 8
```

### 指定设备

```powershell
# 强制使用 CPU
python src/main.py --model resnet34 --device cpu

# 强制使用 GPU
python src/main.py --model resnet34 --device cuda
```

### 自定义保存路径

```powershell
# 保存到指定目录
python src/main.py --model resnet34 --save-dir experiments/exp1
```

---

## 模型推理

训练完成后，使用最佳模型进行单张图片预测：

```powershell
python src/inference.py \
  --image DB1404/DB1404/0001/0001+1.jpg \
  --checkpoint results/best_model.pth \
  --num-classes 1404 \
  --top-k 5
```

输出示例：
```
预测结果: DB1404/DB1404/0001/0001+1.jpg
------------------------------
  Top-1: 类别 0001  |  置信度: 95.32%
  Top-2: 类别 0010  |  置信度: 2.15%
  Top-3: 类别 0100  |  置信度: 1.08%
  Top-4: 类别 0050  |  置信度: 0.67%
  Top-5: 类别 0200  |  置信度: 0.33%
```

---

## 模型对比

| 模型 | 参数量 | 特点 | 推荐 batch-size |
|------|--------|------|-----------------|
| ResNet34 | ~2,200万 | 残差连接，训练稳定 | 128 |
| VGG16 | ~4,560万 | 深层卷积，特征丰富 | 64 |
| AlexNet | ~2,600万 | 经典结构，计算快 | 128 |

---

## 注意事项

1. **预训练权重**：当前数据集为单通道灰度图，与 ImageNet 预训练模型（3通道）不兼容，建议使用 `--no-pretrained` 从头训练
2. **CPU 训练**：CPU 上训练速度较慢（约 5~10 秒/batch），建议使用 GPU 加速
3. **VGG16 显存**：VGG16 参数量较大，若显存不足请减小 `--batch-size`
4. **CSV 日志**：训练过程中 `results/training_log.csv` 实时追加，可随时查看
