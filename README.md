# 动态门控多模态融合：钢材屈服强度预测

用合金成分与工艺参数（表格）加金相图片（图像）预测钢材屈服强度：两条支路各自编码到 256 维，由注意力门控逐样本分配权重后拼接，再经 MLP 回归。

## 目录结构

```
.
├── extract_features.py   特征抽取入口
├── train_model.py        训练与评估入口
├── train.csv             训练集（334 行 × 31 列）
├── test.csv              测试集（66 行 × 31 列）
└── src/
    ├── config.py         路径、模型名与抽取参数
    ├── images.py         合金牌号 → 图片文件夹映射
    ├── models.py         TableCNN 与 OpenCLIPEncoder
    ├── dataset.py        特征抽取 Dataset
    └── fusion.py         动态门控融合模型与训练/评估函数
```

## 环境

Python ≥ 3.9，依赖见 `requirements.txt`。另外需要：

- CLIP 权重 `open_clip_model.safetensors`（OpenCLIP ViT-B-16）
- 金相图片目录，按合金牌号分文件夹存放

## 数据

`train.csv` / `test.csv` 各 31 列：`Alloy`（牌号）、`Alloy ID`、温度、抗拉延伸率、断面收缩率、24 个合金元素含量，以及两个标签列 `Yield Stress, [MPa]` 和 `Ultimate Tensile Stress, [MPa]`。低于检测限的元素含量写作 `<0.010`。

## 运行

```bash
pip install -r requirements.txt

python extract_features.py
python train_model.py
```

图片目录与 CLIP 权重会按 `src/config.py` 中的候选列表自动查找，也可以用环境变量 `IMG_ROOT`、`CLIP_PATH` 显式指定。

## 输出

| 文件 | 说明 |
| --- | --- |
| `features_openclip_7images_normalized_fixed.pt` | 表格特征、图像特征、目标值与牌号 |
| `models/scaler_X.pkl`、`models/scaler_y.pkl` | 特征与标签的归一化器 |
| `best_model_with_val.pth` | 验证集上最优的模型权重 |
| `test_predictions_with_val.csv` | 测试集逐样本预测值与残差 |
| `figure1_predictions_with_val.png` 等 | 预测散点图、残差图、残差直方图、训练曲线 |

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `IMG_ROOT` | 自动查找 | 金相图片根目录 |
| `CLIP_PATH` | 自动查找 | CLIP 权重文件 |
| `DATA_DIR` | 仓库根目录 | `train.csv` / `test.csv` 所在目录 |
| `MODELS_DIR` | `models/` | 归一化器保存目录 |
| `IMAGES_PER_ROW` | `7` | 训练集每行采样几张图 |
| `EXCLUDE_MISSING` | `0` | 设为 `1` 时丢弃没有图片的行 |
| `STRICT_IMAGE_ERRORS` | `1` | 设为 `1` 时任何一张图编码失败即终止 |
| `OUT_PATH` | 自动生成 | 特征 `.pt` 的输出路径 |
