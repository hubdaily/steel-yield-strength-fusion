# -*- coding: utf-8 -*-
"""
钢种表格 + 金相图特征抽取。

读取 train.csv / test.csv，对每个牌号的金相图片编码一次（OpenCLIP ViT-B-16），
再把表格特征、图像特征、目标值打包保存成一个 .pt 文件，供 train_model.py 使用。

运行环境变量（都有默认值，一般不用设）：
  IMG_ROOT            指定图片根目录
  CLIP_PATH           指定 open_clip_model.safetensors 路径
  DATA_DIR            指定 train.csv / test.csv 所在目录
  MODELS_DIR          指定归一化器保存目录
  IMAGES_PER_ROW      训练集每行采样几张图（默认 7）
  EXCLUDE_MISSING     1 = 丢弃没有图片的行（默认 0）
  STRICT_IMAGE_ERRORS 1 = 任何一张图读取/编码失败就终止（默认 1）
  OUT_PATH            输出 .pt 路径
"""

import os
import sys
import glob
import random

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
import joblib
from sklearn.preprocessing import MinMaxScaler

from src.config import (DATA_DIR, MODELS_DIR, MODEL_NAME, IMAGES_PER_ROW,
                        EXCLUDE_MISSING, _env, locate_resources)
from src.images import build_index, find_folder
from src.models import TableCNN, OpenCLIPEncoder
from src.dataset import SteelFeatureDataset, gather

IMG_ROOT, LOCAL_MODEL_PATH = locate_resources()

# ==================== 第1步：数据加载 ====================
print("\n" + "=" * 66)
print("第1步：数据加载和预处理")
print("=" * 66)

train_data = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
test_data = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

STRING_COLUMNS = ['Alloy ID', 'Alloy']
NUMERIC_COLUMNS = [c for c in train_data.columns if c not in STRING_COLUMNS]


def clean_table(df, name):
    df = df.copy()
    # 字符串列保持原样，只把数值列里的 '<0.010' 替换成 0.005 并转数值
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = df[col].replace('<0.010', '0.005', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    # 只对数值列填空，绝不动 Alloy 名称列
    n_nan = int(df[NUMERIC_COLUMNS].isna().sum().sum())
    if n_nan:
        print(f"  {name}: 数值缺失 {n_nan} 个，用该列中位数填充")
        df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(df[NUMERIC_COLUMNS].median())
        df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(0.0)
    # Alloy 名称缺失时明确标记，而不是变成 "0"
    if df['Alloy'].isna().any():
        n_bad = int(df['Alloy'].isna().sum())
        print(f"  [WARN] {name}: {n_bad} 行的 Alloy 为空，标记为 UNKNOWN（该行不会有图片特征）")
        df['Alloy'] = df['Alloy'].fillna('UNKNOWN')
    df['Alloy'] = df['Alloy'].astype(str).str.strip()
    return df


train_df = clean_table(train_data, 'train')
test_df = clean_table(test_data, 'test')

x_train = train_df.drop(columns=['Yield Stress, [MPa]', 'Ultimate Tensile Stress, [MPa]'])
y_train = train_df['Yield Stress, [MPa]']
x_test = test_df.drop(columns=['Yield Stress, [MPa]', 'Ultimate Tensile Stress, [MPa]'])
y_test = test_df['Yield Stress, [MPa]']

print(f"训练集样本数: {len(x_train)}")
print(f"测试集样本数: {len(x_test)}")

# ==================== 第2步：保存Alloy信息 ====================
print("\n" + "=" * 66)
print("第2步：提取Alloy信息")
print("=" * 66)

train_alloy = [str(a).strip() for a in x_train['Alloy'].values]
test_alloy = [str(a).strip() for a in x_test['Alloy'].values]

x_train_numeric_df = x_train.drop(columns=['Alloy'])
x_test_numeric_df = x_test.drop(columns=['Alloy'])

print(f"训练集合金种类数: {len(set(train_alloy))}")
print(f"数值特征维度: {x_train_numeric_df.shape[1]}")

# ==================== 第2.5步：数据归一化 ====================
print("\n" + "=" * 66)
print("第2.5步：数据归一化")
print("=" * 66)

print(f"  归一化前 表格特征范围: {x_train_numeric_df.min().min():.6f} ~ {x_train_numeric_df.max().max():.2f}")
print(f"  归一化前 目标值范围: {y_train.min():.2f} ~ {y_train.max():.2f} MPa")

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

x_train_numeric_scaled = scaler_X.fit_transform(x_train_numeric_df)
x_test_numeric_scaled = scaler_X.transform(x_test_numeric_df)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

x_train_numeric = pd.DataFrame(x_train_numeric_scaled,
                               columns=x_train_numeric_df.columns, index=x_train_numeric_df.index)
x_test_numeric = pd.DataFrame(x_test_numeric_scaled,
                              columns=x_test_numeric_df.columns, index=x_test_numeric_df.index)

print(f"  归一化后 表格特征范围: {x_train_numeric.min().min():.4f} ~ {x_train_numeric.max().max():.4f}")

os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(scaler_X, os.path.join(MODELS_DIR, 'scaler_X.pkl'))
joblib.dump(scaler_y, os.path.join(MODELS_DIR, 'scaler_y.pkl'))
print(f"  归一化器已保存到: {os.path.join(MODELS_DIR, 'scaler_X.pkl')}, "
      f"{os.path.join(MODELS_DIR, 'scaler_y.pkl')}")

# ==================== 第3步：建立合金名称 -> 图片文件夹映射 ====================
print("\n" + "=" * 66)
print("第3步：建立合金名称到图片文件夹的映射")
print("=" * 66)

build_index(IMG_ROOT)

# ==================== 第4步：设备 ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n使用设备: {device}")

# ==================== 第5步：模型 ====================
print("\n" + "=" * 66)
print("第5步：定义特征提取模型（OpenCLIP ViT-B-16）")
print("=" * 66)

table_cnn = TableCNN(input_dim=x_train_numeric.shape[1]).to(device)
openclip_encoder = OpenCLIPEncoder(model_name=MODEL_NAME, local_model_path=LOCAL_MODEL_PATH).to(device)
IMAGE_FEAT_DIM = openclip_encoder.feature_dim

print(f"  表格特征: {x_train_numeric.shape[1]} -> 128")
print(f"  图片特征: {IMAGE_FEAT_DIM}")

# ==================== 第6步：Dataset ====================
print("\n" + "=" * 66)
print("第6步：创建特征提取 Dataset")
print("=" * 66)

# ==================== 第7步：过滤（可选）+ 建数据集 ====================
print("\n" + "=" * 66)
print("第7步：创建特征数据集")
print("=" * 66)

if EXCLUDE_MISSING:
    keep_tr = np.array([find_folder(a) is not None for a in train_alloy])
    keep_te = np.array([find_folder(a) is not None for a in test_alloy])
    print(f"  EXCLUDE_MISSING=1：训练保留 {keep_tr.sum()}/{len(keep_tr)} 行，"
          f"测试保留 {keep_te.sum()}/{len(keep_te)} 行")
    x_train_numeric = x_train_numeric.loc[keep_tr].reset_index(drop=True)
    x_test_numeric = x_test_numeric.loc[keep_te].reset_index(drop=True)
    train_alloy = [a for a, k in zip(train_alloy, keep_tr) if k]
    test_alloy = [a for a, k in zip(test_alloy, keep_te) if k]
    y_train_scaled = y_train_scaled[keep_tr]
    y_test_scaled = y_test_scaled[keep_te]

train_dataset = SteelFeatureDataset(
    features=x_train_numeric, alloy_values=train_alloy, targets=y_train_scaled,
    table_cnn=table_cnn, openclip_encoder=openclip_encoder, device=device,
    images_per_row=IMAGES_PER_ROW, tag='train')

test_dataset = SteelFeatureDataset(
    features=x_test_numeric, alloy_values=test_alloy, targets=y_test_scaled,
    table_cnn=table_cnn, openclip_encoder=openclip_encoder, device=device,
    images_per_row=1, tag='test')

# ==================== 第8步：DataLoader ====================
print("\n" + "=" * 66)
print("第8步：创建 DataLoader")
print("=" * 66)

# 抽取阶段必须 shuffle=False，否则行序与合金名列表错位
train_loader = Data.DataLoader(train_dataset, batch_size=8, shuffle=False, num_workers=0)
test_loader = Data.DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

# ==================== 第9步：抽取并保存 ====================
print("\n" + "=" * 66)
print("第9步：提取并保存特征数据")
print("=" * 66)

print("  训练集 ...")
train_table, train_table_raw, train_image, train_targets, tr_idx, tr_has = gather(train_loader)
print(f"    表格: {tuple(train_table.shape)}  图片: {tuple(train_image.shape)}  "
      f"目标: {tuple(train_targets.shape)}  有图: {int(tr_has.sum())}/{len(tr_has)}")

print("  测试集 ...")
test_table, test_table_raw, test_image, test_targets, te_idx, te_has = gather(test_loader)
print(f"    表格: {tuple(test_table.shape)}  图片: {tuple(test_image.shape)}  "
      f"目标: {tuple(test_targets.shape)}  有图: {int(te_has.sum())}/{len(te_has)}")

# 一致性自检：扩展后的行数 = 原始行数 × 每行采样数
assert len(tr_idx) == len(train_alloy) * IMAGES_PER_ROW, \
    f"训练集行数不一致 {len(tr_idx)} vs {len(train_alloy)}×{IMAGES_PER_ROW}"
assert len(te_idx) == len(test_alloy), f"测试集行数不一致 {len(te_idx)} vs {len(test_alloy)}"
print(f"  对齐自检通过：训练 {len(tr_idx)} 个样本 = {len(train_alloy)} 行 × {IMAGES_PER_ROW}，"
      f"测试 {len(te_idx)} 个样本")

# 按样本展开合金名，使其与 train_image 的行一一对应
train_alloys_expanded = [train_alloy[i] for i in tr_idx.tolist()]
test_alloys_expanded = [test_alloy[i] for i in te_idx.tolist()]

nz_tr = int((train_image.abs().sum(1) > 0).sum())
print(f"  训练集图片特征非零行: {nz_tr}/{len(train_image)} ({nz_tr / len(train_image) * 100:.1f}%)")
if nz_tr == 0:
    raise RuntimeError("训练集图片特征全部为零，说明图片根本没有被编码，请检查映射。")

# ==================== 第10步：保存 ====================
out_path = _env('OUT_PATH', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         f'features_openclip_{IMAGES_PER_ROW}images_normalized_fixed.pt'))
torch.save({
    'train_table': train_table.cpu(),
    'train_table_raw': train_table_raw.cpu(),
    'train_image': train_image.cpu(),
    'train_targets': train_targets.cpu(),
    'test_table': test_table.cpu(),
    'test_table_raw': test_table_raw.cpu(),
    'test_image': test_image.cpu(),
    'test_targets': test_targets.cpu(),
    'train_alloys': train_alloys_expanded,   # 与 train_image 的行严格对齐（2338 个）
    'test_alloys': test_alloys_expanded,     # 与 test_image 的行对齐（66 个）
    'train_alloys_rows': list(train_alloy),  # 未展开的逐行合金名（334 个）
    'test_alloys_rows': list(test_alloy),    # 未展开的逐行合金名（66 个）
    'train_has_image': tr_has.cpu().bool(),
    'test_has_image': te_has.cpu().bool(),
    'table_feat_dim': int(train_table.shape[1]),
    'table_raw_dim': int(train_table_raw.shape[1]),
    'image_feat_dim': IMAGE_FEAT_DIM,
    'images_per_row': IMAGES_PER_ROW,
    'model_type': 'openclip',
    'normalized': True,
    'meta': {
        'img_root': IMG_ROOT,
        'clip_model': MODEL_NAME,
        'clip_weights': LOCAL_MODEL_PATH,
        'missing_train_alloys': train_dataset.missing_alloys,
        'missing_test_alloys': test_dataset.missing_alloys,
        'exclude_missing': EXCLUDE_MISSING,
        'script_version': 'fixed-2026-12-15',
    },
}, out_path)

print(f"\n完成：特征已保存到 {out_path}")
print("  说明：train_table 来自本文件里随机初始化且未训练的 TableCNN；")
print("       若下游要训练表格编码器，请改用 train_table_raw（归一化后的原始特征）。")
if nz_tr < len(train_image):
    print(f"  注意：{len(train_image) - nz_tr} 行没有图片特征（已记录在 train_has_image 中）。")
