# -*- coding: utf-8 -*-
"""特征提取用的两个编码器：表格 1D-CNN 与 OpenCLIP 图像编码器。"""

import os

import torch
import torch.nn as nn
from PIL import Image

import open_clip

from .config import MODEL_NAME


class TableCNN(nn.Module):
    """表格特征提取模型（注意：本文件不做训练，这里只是固定随机投影）。
    下游若需要可学习的表格编码器，请使用 train_table_raw 自行训练。"""

    def __init__(self, input_dim, output_dim=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.cnn(x.unsqueeze(1))


class OpenCLIPEncoder(nn.Module):
    """OpenCLIP 图片编码器。特征维度由实际输出决定，不再按模型名硬编码。"""

    def __init__(self, model_name=MODEL_NAME, local_model_path=None):
        super().__init__()
        print(f"  模型: {model_name}")
        print(f"  权重: {local_model_path}")
        if not (local_model_path and os.path.exists(local_model_path)):
            raise FileNotFoundError(f"CLIP 权重文件不存在: {local_model_path}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=local_model_path)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        # 实测输出维度：走一遍预处理 + forward，取返回向量的最后一维
        probe = self.preprocess(Image.new('RGB', (224, 224), (0, 0, 0))).unsqueeze(0)
        with torch.no_grad():
            out = self.model.encode_image(probe)
        self.feature_dim = int(out.shape[-1])
        print(f"  实测特征维度: {self.feature_dim}（若与下游网络的 image_dim 不一致，下游会报形状错误）")

    def forward(self, pixel_values):
        with torch.no_grad():
            f = self.model.encode_image(pixel_values)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return f
