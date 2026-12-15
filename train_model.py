# -*- coding: utf-8 -*-
"""
动态门控融合模型训练。

读取 extract_features.py 生成的 features_openclip_{N}images_normalized_fixed.pt，
按 8:2 划分训练/验证集训练融合模型，用验证集挑选最佳权重，最后在独立测试集上评估。

运行前请先执行 extract_features.py。
"""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib

matplotlib.use('Agg')  # 非交互式后端，用于保存图片
import matplotlib.pyplot as plt
import joblib
from scipy import stats

from src.fusion import AttentionFusionModel, train_epoch, validate, evaluate


# ===== 固定随机种子 =====
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"随机种子已固定为: {seed}")


set_seed(42)

# ==================== 加载特征数据 ====================
print("=" * 60)
print("加载特征数据")
print("=" * 60)

# 使用归一化版本的特征文件
data = torch.load('features_openclip_7images_normalized_fixed.pt')

train_table = data['train_table']
train_image = data['train_image']
train_targets = data['train_targets']  # 归一化后的值 [0,1]
test_table = data['test_table']
test_image = data['test_image']
test_targets = data['test_targets']  # 归一化后的值 [0,1]

# 加载合金名称
train_alloys = data.get('train_alloys', None)
test_alloys = data.get('test_alloys', None)

if test_alloys is None:
    print("\n⚠️ 警告: 特征文件中没有合金名称，将使用默认编号")
    test_alloys = [f"Sample_{i}" for i in range(len(test_targets))]

print(f"原始训练集（全量）: {len(train_table)} 个样本")
print(f"测试集: {len(test_table)} 个样本")

# ==================== 从训练集中划分验证集 ====================
print("\n" + "=" * 60)
print("从训练集中划分验证集")
print("=" * 60)

val_ratio = 0.2  # 验证集比例
full_size = len(train_table)
val_size = int(full_size * val_ratio)
train_size = full_size - val_size

# 创建完整训练集
full_dataset = TensorDataset(train_table, train_image, train_targets)

# 使用固定随机种子划分
generator = torch.Generator().manual_seed(42)
train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=generator
)

print(f"划分后训练集: {len(train_dataset)} 个样本")
print(f"验证集: {len(val_dataset)} 个样本")
print(f"测试集: {len(test_table)} 个样本 (保持不变)")

# ==================== 检查合金重叠（安全版本） ====================
print("\n" + "=" * 60)
print("检查合金重叠")
print("=" * 60)

if train_alloys is not None:
    try:
        # 获取训练集和验证集的合金名称
        train_indices = train_dataset.indices
        val_indices = val_dataset.indices

        # 转换为 list
        if isinstance(train_indices, torch.Tensor):
            train_indices = train_indices.tolist()
        if isinstance(val_indices, torch.Tensor):
            val_indices = val_indices.tolist()

        if not isinstance(train_indices, list):
            train_indices = list(train_indices)
        if not isinstance(val_indices, list):
            val_indices = list(val_indices)

        # 检查索引是否有效
        if train_indices and val_indices:
            max_train_idx = max(train_indices)
            max_val_idx = max(val_indices)

            if max_train_idx < len(train_alloys) and max_val_idx < len(train_alloys):
                # 安全地获取合金名称
                train_alloys_split = [train_alloys[i] for i in train_indices]
                val_alloys_split = [train_alloys[i] for i in val_indices]

                train_alloys_set = set(train_alloys_split)
                val_alloys_set = set(val_alloys_split)
                test_alloys_set = set(test_alloys)

                overlap_train_val = train_alloys_set & val_alloys_set
                overlap_train_test = train_alloys_set & test_alloys_set
                overlap_val_test = val_alloys_set & test_alloys_set

                print(f"\n训练集合金种类: {len(train_alloys_set)}")
                print(f"验证集合金种类: {len(val_alloys_set)}")
                print(f"测试集合金种类: {len(test_alloys_set)}")

                if overlap_train_val:
                    print(f"⚠️ 训练集和验证集重叠合金数: {len(overlap_train_val)}")
                    if len(overlap_train_val) <= 10:
                        print(f"  重叠合金: {overlap_train_val}")
                else:
                    print(f"✅ 训练集和验证集无重叠合金")

                if overlap_train_test:
                    print(f"⚠️ 训练集和测试集重叠合金数: {len(overlap_train_test)}")
                    print(f"  (这可能导致数据泄露，建议重新生成数据)")
                    if len(overlap_train_test) <= 10:
                        print(f"  重叠合金: {overlap_train_test}")
                else:
                    print(f"✅ 训练集和测试集无重叠合金")

                if overlap_val_test:
                    print(f"⚠️ 验证集和测试集重叠合金数: {len(overlap_val_test)}")
                    if len(overlap_val_test) <= 10:
                        print(f"  重叠合金: {overlap_val_test}")
                else:
                    print(f"✅ 验证集和测试集无重叠合金")
            else:
                print(f"\n⚠️ 索引超出范围，跳过合金重叠检查")
                print(f"   train_alloys 长度: {len(train_alloys)}")
                print(f"   max train_indices: {max_train_idx}")
                print(f"   max val_indices: {max_val_idx}")
        else:
            print("\n⚠️ 索引列表为空，跳过合金重叠检查")

    except Exception as e:
        print(f"\n⚠️ 合金重叠检查失败: {e}")
        print("   继续训练...")
else:
    print("\n⚠️ 没有合金名称信息，跳过重叠检查")

# ==================== 加载归一化器 ====================
print("\n" + "=" * 60)
print("加载归一化器")
print("=" * 60)

# 尝试多个路径
possible_paths = [
    r"C:\Users\崔明月\Desktop\lunwen\vit\models\scaler_y.pkl",
    os.path.join('..', 'models', 'scaler_y.pkl'),
    os.path.join('..', 'scaler_y.pkl'),
    'models/scaler_y.pkl',
    'scaler_y.pkl',
]

scaler_y = None
for path in possible_paths:
    if os.path.exists(path):
        scaler_y = joblib.load(path)
        print(f"✅ 归一化器加载成功: {path}")
        break

if scaler_y is None:
    print("⚠️ 归一化器未找到，使用手动设置")
    from sklearn.preprocessing import MinMaxScaler

    scaler_y = MinMaxScaler()
    y_min, y_max = 500.0, 1000.0
    scaler_y.data_min_ = np.array([y_min])
    scaler_y.data_max_ = np.array([y_max])
    scaler_y.min_ = np.array([y_min])
    scaler_y.scale_ = np.array([1.0 / (y_max - y_min)])
    print(f"使用手动设置: min={y_min}, max={y_max}")

# ========== 设置训练参数 ==========
print("\n" + "=" * 60)
print("设置训练参数")
print("=" * 60)

BATCH_SIZE = 8
EPOCHS = 200
LEARNING_RATE = 1e-3
NOISE_LEVEL = 0.01

print(f"Batch size: {BATCH_SIZE}")
print(f"训练轮数: {EPOCHS}")
print(f"学习率: {LEARNING_RATE}")
print(f"噪声强度: {NOISE_LEVEL}")

# ==================== 创建DataLoader ====================
# 训练集和验证集从划分后的数据创建
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TensorDataset(test_table, test_image, test_targets),
                         batch_size=BATCH_SIZE, shuffle=False)

print(f"\n训练集batches: {len(train_loader)}")
print(f"验证集batches: {len(val_loader)}")
print(f"测试集batches: {len(test_loader)}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ==================== 模型 ====================
model = AttentionFusionModel().to(device)
print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

# ==================== 训练循环 ====================
print("\n" + "=" * 60)
print("开始训练（使用验证集进行模型选择）")
print("=" * 60)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

num_epochs = EPOCHS
best_val_loss = float('inf')
best_val_r2 = -float('inf')
history = {
    'train_loss': [], 'val_loss': [],
    'train_r2': [], 'val_r2': [],
    'train_mae': [], 'val_mae': [],
    'train_rmse': [], 'val_rmse': [],
}

for epoch in range(num_epochs):
    # 训练
    train_loss, train_r2, train_mae, train_rmse = train_epoch(
        model, train_loader, criterion, optimizer, device, noise_level=NOISE_LEVEL
    )

    # 验证（使用验证集）
    val_loss, val_r2, val_mae, val_mse, val_rmse, _, _ = validate(
        model, val_loader, criterion, device, scaler_y
    )

    scheduler.step(val_loss)

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_r2'].append(train_r2)
    history['val_r2'].append(val_r2)
    history['train_mae'].append(train_mae)
    history['val_mae'].append(val_mae)
    history['train_rmse'].append(train_rmse)
    history['val_rmse'].append(val_rmse)

    # 基于验证集选择最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_r2 = val_r2
        torch.save(model.state_dict(), 'best_model_with_val.pth')
        print(f"  ✅ 新最佳模型保存 (Epoch {epoch + 1}, Val Loss: {val_loss:.4f})")

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, R²: {train_r2:.4f}, MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}")
        print(f"  Val   - Loss: {val_loss:.4f}, R²: {val_r2:.4f}, MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}")

print(f"\n最佳验证损失: {best_val_loss:.4f}")
print(f"最佳验证R²: {best_val_r2:.4f}")

# ==================== 最终测试（仅一次） ====================
print("\n" + "=" * 60)
print("最终测试集评估（独立测试集）")
print("=" * 60)

# 加载最佳模型
model.load_state_dict(torch.load('best_model_with_val.pth'))
test_loss, test_r2, test_mae, test_mse, test_rmse, test_preds, test_targets = evaluate(
    model, test_loader, criterion, device, scaler_y
)

print(f"\n测试集结果 (真实 MPa 值):")
print(f"  ================================")
print(f"  📊 MSE:  {test_mse:.2f} MPa²")
print(f"  📊 RMSE: {test_rmse:.2f} MPa")
print(f"  📈 R²:   {test_r2:.4f}")
print(f"  📉 MAE:  {test_mae:.2f} MPa")
print(f"  ================================")

# ==================== 保存预测结果 ====================
print("\n" + "=" * 60)
print("保存预测结果")
print("=" * 60)

results_df = pd.DataFrame({
    'Alloy': test_alloys,
    'True_Value_MPa': test_targets,
    'Predicted_Value_MPa': test_preds,
    'Residual_MPa': test_preds - test_targets,
    'Relative_Error_%': (test_preds - test_targets) / test_targets * 100
})

results_df = results_df.sort_values(['Alloy', 'True_Value_MPa'])
results_df.to_csv('test_predictions_with_val.csv', index=False)
print(f"预测结果已保存到: test_predictions_with_val.csv")

# ==================== 生成预测结果图 ====================
print("\n" + "=" * 60)
print("生成预测结果图")
print("=" * 60)

# 图1：预测 vs 真实值
fig1, ax1 = plt.subplots(figsize=(10, 8))
ax1.scatter(test_targets, test_preds, alpha=0.7, s=60, edgecolors='black', linewidth=0.5)
min_val = min(test_targets.min(), test_preds.min())
max_val = max(test_targets.max(), test_preds.max())
ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
ax1.set_xlabel('True Yield Stress (MPa)', fontsize=12)
ax1.set_ylabel('Predicted Yield Stress (MPa)', fontsize=12)
ax1.set_title(f'Predictions vs True Values (R²={test_r2:.4f}, RMSE={test_rmse:.2f} MPa)', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.legend()
plt.tight_layout()
plt.savefig('figure1_predictions_with_val.png', dpi=300, bbox_inches='tight')
plt.close(fig1)
print("图1已保存: figure1_predictions_with_val.png")

# 图2：残差图
fig2, ax2 = plt.subplots(figsize=(10, 8))
residuals = test_preds - test_targets
unique_alloys = list(set(test_alloys))
colors = plt.cm.tab20(np.linspace(0, 1, len(unique_alloys)))
alloy_to_color = {alloy: colors[i] for i, alloy in enumerate(unique_alloys)}

for alloy in unique_alloys:
    mask = [a == alloy for a in test_alloys]
    ax2.scatter(
        test_targets[mask], residuals[mask],
        s=80, c=[alloy_to_color[alloy]], label=alloy if len(unique_alloys) <= 10 else None,
        alpha=0.8, edgecolors='black', linewidth=0.8
    )

ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
std_res = np.std(residuals)
ax2.axhline(y=1.96 * std_res, color='gray', linestyle=':', alpha=0.7, label=f'±1.96σ ({1.96 * std_res:.1f} MPa)')
ax2.axhline(y=-1.96 * std_res, color='gray', linestyle=':', alpha=0.7)
ax2.set_xlabel('True Yield Stress (MPa)', fontsize=12)
ax2.set_ylabel('Residual (MPa)', fontsize=12)
ax2.set_title(f'Residual Plot (σ={std_res:.1f} MPa)', fontsize=12)
ax2.grid(True, alpha=0.3)

residual_mean = np.mean(residuals)
ax2.text(0.05, 0.95, f'Residual Mean = {residual_mean:.2f} MPa\nResidual Std = {std_res:.2f} MPa',
         transform=ax2.transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

if len(unique_alloys) <= 10:
    ax2.legend(loc='best', fontsize=8)

plt.tight_layout()
plt.savefig('figure2_residual_with_val.png', dpi=300, bbox_inches='tight')
plt.close(fig2)
print("图2已保存: figure2_residual_with_val.png")

# 图3：残差直方图
fig3, ax3 = plt.subplots(figsize=(10, 8))
n, bins, patches = ax3.hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
mu, std_norm = stats.norm.fit(residuals)
x_fit = np.linspace(residuals.min(), residuals.max(), 100)
y_fit = stats.norm.pdf(x_fit, mu, std_norm) * len(residuals) * (bins[1] - bins[0])
ax3.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'Normal (μ={mu:.1f}, σ={std_norm:.1f})')
ax3.axvline(x=0, color='k', linestyle='--')
ax3.set_xlabel('Residual (MPa)', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.set_title('Histogram of Residuals', fontsize=12)
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figure3_histogram_with_val.png', dpi=300, bbox_inches='tight')
plt.close(fig3)
print("图3已保存: figure3_histogram_with_val.png")

# 图4：训练曲线（包含验证集）
fig4, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(history['train_loss'], label='Train Loss')
axes[0].plot(history['val_loss'], label='Val Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (MSE)')
axes[0].set_title('Training and Validation Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history['train_r2'], label='Train R²')
axes[1].plot(history['val_r2'], label='Val R²')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('R² Score')
axes[1].set_title('R² Score History')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(history['train_rmse'], label='Train RMSE')
axes[2].plot(history['val_rmse'], label='Val RMSE')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('RMSE (MPa)')
axes[2].set_title('RMSE History')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves_with_val.png', dpi=300, bbox_inches='tight')
plt.close(fig4)
print("图4已保存: training_curves_with_val.png")

# ==================== 额外：顶刊风格训练曲线 ====================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 12,
    'figure.dpi': 150,
})

fig, ax = plt.subplots(figsize=(8, 5))
epochs = np.arange(1, len(history['train_loss']) + 1)

ax.plot(epochs, history['train_loss'], color='#3498db', linewidth=1.5, label='Training Loss')
ax.plot(epochs, history['val_loss'], color='#e74c3c', linewidth=1.5, linestyle='--', label='Validation Loss')

ax.set_xlabel('Epoch', fontweight='bold')
ax.set_ylabel('Loss', fontweight='bold')
ax.set_title('Training and Validation Loss Curves', fontweight='bold', pad=15)
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig('training_curves_toptier_with_val.png', dpi=300, facecolor='white')
plt.close()
print("图5已保存: training_curves_toptier_with_val.png")

print("\n" + "=" * 60)
print("所有任务完成！")
print("=" * 60)
print(f"最佳验证损失: {best_val_loss:.4f}")
print(f"最佳验证R²: {best_val_r2:.4f}")
print(f"\n最终测试集指标 (真实 MPa):")
print(f"  MSE:  {test_mse:.2f} MPa²")
print(f"  RMSE: {test_rmse:.2f} MPa")
print(f"  R²:   {test_r2:.4f}")
print(f"  MAE:  {test_mae:.2f} MPa")
print("\n✅ 使用验证集进行模型选择，测试集仅用于最终评估")
