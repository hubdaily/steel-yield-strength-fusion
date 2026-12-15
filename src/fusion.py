# -*- coding: utf-8 -*-
"""动态门控融合模型与训练/验证/测试函数。"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


class AttentionFusionModel(nn.Module):
    def __init__(self, table_dim=128, image_dim=512):
        super().__init__()
        self.table_proj = nn.Linear(table_dim, 256)
        self.image_proj = nn.Linear(image_dim, 256)
        self.attention = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )
        self.predictor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, table_features, image_features):
        table_h = self.table_proj(table_features)
        image_h = self.image_proj(image_features)
        combined = torch.cat([table_h, image_h], dim=1)
        weights = self.attention(combined)
        table_weighted = table_h * weights[:, 0:1]
        image_weighted = image_h * weights[:, 1:2]
        fused = torch.cat([table_weighted, image_weighted], dim=1)
        output = self.predictor(fused)
        return output.squeeze(-1)


def train_epoch(model, loader, criterion, optimizer, device, noise_level=0.0):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []

    for table_feat, image_feat, targets in loader:
        table_feat = table_feat.to(device)
        image_feat = image_feat.to(device)
        targets = targets.to(device)

        if targets.dim() == 2:
            targets = targets.squeeze(1)
        elif targets.dim() == 0:
            targets = targets.unsqueeze(0)

        if noise_level > 0:
            table_noise = torch.randn_like(table_feat) * table_feat.std(dim=0) * noise_level
            image_noise = torch.randn_like(image_feat) * image_feat.std(dim=0) * noise_level
            table_feat = table_feat + table_noise
            image_feat = image_feat + image_noise

        optimizer.zero_grad()
        predictions = model(table_feat, image_feat)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_preds.extend(predictions.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())

    avg_loss = total_loss / len(loader)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    r2 = r2_score(all_targets, all_preds) if len(all_targets) > 0 else 0
    mae = mean_absolute_error(all_targets, all_preds) if len(all_targets) > 0 else 0
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds)) if len(all_targets) > 0 else 0

    return avg_loss, r2, mae, rmse


def validate(model, loader, criterion, device, scaler_y):
    """验证集评估（不反归一化，用于模型选择）"""
    model.eval()
    total_loss = 0
    all_preds_norm = []
    all_targets_norm = []

    with torch.no_grad():
        for table_feat, image_feat, targets in loader:
            table_feat = table_feat.to(device)
            image_feat = image_feat.to(device)
            targets = targets.to(device)

            if targets.dim() == 2:
                targets = targets.squeeze(1)
            elif targets.dim() == 0:
                targets = targets.unsqueeze(0)

            predictions = model(table_feat, image_feat)
            loss = criterion(predictions, targets)
            total_loss += loss.item()

            all_preds_norm.extend(predictions.cpu().numpy())
            all_targets_norm.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(loader)
    all_preds_norm = np.array(all_preds_norm)
    all_targets_norm = np.array(all_targets_norm)

    # 反归一化到真实 MPa 值
    all_preds = scaler_y.inverse_transform(all_preds_norm.reshape(-1, 1)).flatten()
    all_targets = scaler_y.inverse_transform(all_targets_norm.reshape(-1, 1)).flatten()

    mse = mean_squared_error(all_targets, all_preds)
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    rmse = np.sqrt(mse)

    return avg_loss, r2, mae, mse, rmse, all_preds, all_targets


def evaluate(model, loader, criterion, device, scaler_y):
    """测试集评估"""
    model.eval()
    total_loss = 0
    all_preds_norm = []
    all_targets_norm = []

    with torch.no_grad():
        for table_feat, image_feat, targets in loader:
            table_feat = table_feat.to(device)
            image_feat = image_feat.to(device)
            targets = targets.to(device)

            if targets.dim() == 2:
                targets = targets.squeeze(1)
            elif targets.dim() == 0:
                targets = targets.unsqueeze(0)

            predictions = model(table_feat, image_feat)
            loss = criterion(predictions, targets)
            total_loss += loss.item()

            all_preds_norm.extend(predictions.cpu().numpy())
            all_targets_norm.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(loader)
    all_preds_norm = np.array(all_preds_norm)
    all_targets_norm = np.array(all_targets_norm)

    all_preds = scaler_y.inverse_transform(all_preds_norm.reshape(-1, 1)).flatten()
    all_targets = scaler_y.inverse_transform(all_targets_norm.reshape(-1, 1)).flatten()

    mse = mean_squared_error(all_targets, all_preds)
    mae = mean_absolute_error(all_targets, all_preds)
    r2 = r2_score(all_targets, all_preds)
    rmse = np.sqrt(mse)

    return avg_loss, r2, mae, mse, rmse, all_preds, all_targets
