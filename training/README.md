# 病虫害识别模型训练

## 数据集来源

| 数据集 | 图像数 | 类别 | 来源 |
|--------|--------|------|------|
| New Plant Diseases Dataset | 87,848 | 38 | Kaggle (PlantVillage 增强版，印度/全球) |
| PlantDoc Dataset | 2,569 | 30 | GitHub (IIT团队，真实田间图像) |
| Paddy Doctor | 16,225 | 13 | Kaggle (水稻专项) |
| Rice Leaf Diseases | ~120 | 3 | Kaggle |
| Cassava Leaf Disease | 21,367 | 5 | Kaggle |
| **合计** | **~128,000** | **~70+** | |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 Kaggle API

```bash
# 到 https://www.kaggle.com/settings -> API -> Create New Token
# 下载 kaggle.json 放到:
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. 下载数据集

```bash
chmod +x download_datasets.sh
./download_datasets.sh
```

### 4. 合并和分割数据

```bash
python prepare_data.py
# 生成 data/splits.json 和 data/class_stats.csv
```

### 5. 开始训练

```bash
# 默认配置 (EfficientNet-B3, 50 epochs)
python train.py --config config.yaml

# 断点续训
python train.py --config config.yaml --resume checkpoints/epoch_20.pth

# 使用 CPU (调试用)
python train.py --device cpu
```

### 6. 推理

```bash
python inference.py --image path/to/leaf.jpg --checkpoint checkpoints/best.pth
```

## 训练监控

```bash
tensorboard --logdir ./logs
# 浏览器打开 http://localhost:6006
```

## 模型选择建议

| 场景 | 推荐骨干 | 准确率预期 | 速度 |
|------|----------|-----------|------|
| 服务器部署 | efficientnet_b3 | ~97% | 快 |
| 高精度 | efficientnet_b5 / convnext_base | ~98%+ | 中 |
| 移动端/边缘 | efficientnet_b0 / mobilenetv3 | ~94% | 最快 |

## Google Colab 免费 GPU 训练

```python
# 在 Colab 中运行:
!git clone https://github.com/xiulizhang123/ai-identification-website
%cd ai-identification-website/training
!pip install -r requirements.txt
!./download_datasets.sh   # 需配置 Kaggle
!python prepare_data.py
!python train.py
```

## 导出说明

训练完成后自动导出:
- `checkpoints/best.pth` - PyTorch 格式（完整训练状态）
- `checkpoints/model.onnx` - ONNX 格式（部署用）
- `checkpoints/model.pt` - TorchScript 格式（生产环境）
- `checkpoints/label_map.json` - 类别标签映射
