# 猫狗图像二分类 CNN（PyTorch）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

基于 PyTorch 构建的轻量级卷积神经网络，用于对 `PetImages` 数据集中的猫（`Cat`）和狗（`Dog`）图片进行二分类训练与单张图片推理。

## 目录结构

```text
shen_jin_wang_luo/
├── 1.py               # 数据校验、数据集划分、CNN 定义、训练与验证主脚本
├── predict.py         # 加载权重文件对单张图片进行预测的推理脚本
├── pyproject.toml     # 项目配置与 Python 版本要求 (>=3.13)
├── cat_dog_cnn.pth    # 训练后自动保存的最佳模型权重（运行 1.py 后生成）
└── PetImages/         # 数据集目录
    ├── Cat/           # 猫图片 (标签 0)
    └── Dog/           # 狗图片 (标签 1)
```

## 环境准备

项目依赖以下 3 个第三方库：

- `torch`
- `torchvision`
- `pillow`

推荐使用 `uv` 安装依赖：

```powershell
uv add torch torchvision pillow
```

或者使用 `pip`：

```powershell
pip install torch torchvision pillow
```

> **GPU 加速提示**：如有较新的 NVIDIA 显卡与驱动，可前往 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取对应 CUDA 版本的安装命令；若未配置 GPU 环境，代码会自动回退至 CPU 运行。

安装后可执行以下命令检查环境：

```powershell
uv run python -c "import torch, torchvision, PIL; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

## 模型结构概述

`CNNModel` 采用全卷积 + 全局平均池化结构（无传统全连接层，参数量小且适配任意尺寸输入）：

1. **4 组卷积下采样块**：`Conv2d(3→16→32→64→128, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2, 2)`
2. **1×1 卷积降维**：`Conv2d(128→1, kernel_size=1)` 将 128 通道压缩为 1 个分类通道
3. **全局平均池化**：`AdaptiveAvgPool2d((1, 1))` 将空间特征图压缩为 `1×1`
4. **输出层**：`Flatten()` + `Sigmoid()` 输出样本为 `Dog`（标签 `1`）的概率

## 使用方法

### 1. 训练模型

在项目根目录下运行：

```powershell
uv run python 1.py
```

训练流程说明：

- 启动时通过 `verify_images` 自动过滤损坏或无法打开的图片文件；
- 使用固定随机种子 `42` 按 **80% 训练集 / 20% 验证集** 划分数据；
- 默认参数：`IMG_SIZE = 128`、`BATCH_SIZE = 64`、`EPOCHS = 10`、`LR = 0.001`，损失函数为 `BCELoss`，优化器为 `Adam`；
- 每轮验证结束后，若当前验证集准确率（`Validation Accuracy`）创新高，会自动将权重保存到 `./cat_dog_cnn.pth`。

### 2. 单张图片推理

训练生成 `cat_dog_cnn.pth` 后，可通过 `predict.py` 对任意猫/狗图片进行预测。

方式一：命令行直接传入图片路径：

```powershell
uv run python predict.py ./PetImages/Cat/1.jpg
```

方式二：直接运行脚本后按提示输入（或拖入）图片路径：

```powershell
uv run python predict.py
```

可选参数 `--weights` 用于指定其他权重文件路径：

```powershell
uv run python predict.py ./test.jpg --weights ./cat_dog_cnn.pth
```

输出示例：

```text
图片: ./PetImages/Cat/1.jpg
预测类别: Cat (置信度: 93.45%)
模型原始输出 P(Dog): 0.0655
```
