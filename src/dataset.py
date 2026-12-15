# -*- coding: utf-8 -*-
"""特征抽取用的 Dataset，以及把 DataLoader 输出拼回整表的工具函数。"""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
from PIL import Image

from .config import IMG_EXTS, IMAGES_PER_ROW, STRICT_IMAGE_ERRORS
from .images import find_folder


class SteelFeatureDataset(Data.Dataset):
    def __init__(self, features, alloy_values, targets, table_cnn, openclip_encoder,
                 device, images_per_row=IMAGES_PER_ROW, tag='train'):

        if isinstance(features, pd.DataFrame):
            numeric = features.select_dtypes(include=[np.number])
            self.features = torch.FloatTensor(numeric.values).to(device)
        else:
            self.features = torch.FloatTensor(features).to(device)

        self.alloy_values = [str(a).strip() for a in alloy_values]
        self.targets = torch.FloatTensor(targets).to(device)
        self.table_cnn = table_cnn
        self.openclip_encoder = openclip_encoder
        self.device = device
        self.images_per_row = images_per_row
        self.tag = tag

        # ---- 每个牌号 -> 图片文件列表 ----
        self.alloy_images = {}
        self.missing_alloys = []
        for alloy in sorted(set(self.alloy_values)):
            folder = find_folder(alloy)
            if folder is None:
                self.alloy_images[alloy] = []
                self.missing_alloys.append(alloy)
                continue
            files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))
            if not files:
                self.alloy_images[alloy] = []
                self.missing_alloys.append(alloy)
                continue
            self.alloy_images[alloy] = [os.path.join(folder, f) for f in files]
            print(f"  {alloy:<12} -> {os.path.basename(folder):<12} {len(files)} 张")

        n_rows_missing = sum(1 for a in self.alloy_values if not self.alloy_images.get(a))
        self.has_image = np.array([bool(self.alloy_images.get(a)) for a in self.alloy_values])

        print(f"\n  [{tag}] 有图牌号 {len(set(self.alloy_values)) - len(self.missing_alloys)} 个，"
              f"缺图牌号 {len(self.missing_alloys)} 个")
        print(f"  [{tag}] 有图行 {int(self.has_image.sum())}/{len(self.has_image)} "
              f"({self.has_image.mean() * 100:.1f}%)，缺图行 {n_rows_missing}")
        if self.missing_alloys:
            print(f"  [{tag}] 缺图牌号名单: {', '.join(self.missing_alloys)}")

        # ---- 表格特征 ----
        with torch.no_grad():
            self.table_features = self.table_cnn(self.features)

        # ---- 图片特征（按牌号编码一次，缓存） ----
        self.image_features_dict = {}
        n_ok, n_bad = 0, 0
        for alloy in sorted(set(self.alloy_values)):
            paths = self.alloy_images.get(alloy, [])
            if not paths:
                continue
            feats = []
            for p in paths:
                try:
                    img = Image.open(p).convert('RGB')
                    pv = self.openclip_encoder.preprocess(img).unsqueeze(0).to(self.device)
                    feats.append(self.openclip_encoder(pv))
                except Exception as e:
                    n_bad += 1
                    msg = f"读取/编码图片失败: {p} -> {e}"
                    if STRICT_IMAGE_ERRORS:
                        raise RuntimeError(msg + "\n（如需跳过请设 STRICT_IMAGE_ERRORS=0）")
                    print(f"    [WARN] {msg}")
            if not feats:
                # 不再用零向量冒充成功
                raise RuntimeError(
                    f"牌号 {alloy} 的 {len(paths)} 张图片全部失败，不能继续。"
                    f"（该牌号目录: {os.path.dirname(paths[0])}）")
            stacked = torch.cat(feats, dim=0)
            if not torch.isfinite(stacked).all() or stacked.abs().sum().item() == 0:
                raise RuntimeError(f"牌号 {alloy} 的图片特征异常（NaN/Inf 或全零）")
            self.image_features_dict[alloy] = stacked
            n_ok += 1

        print(f"  成功编码牌号 {n_ok} 个，失败图片 {n_bad} 张")
        print(f"  图片特征维度: {self.openclip_encoder.feature_dim}，缓存向量总数: "
              f"{sum(v.shape[0] for v in self.image_features_dict.values())}")

        self.total_samples = len(self.targets) * self.images_per_row

    def __len__(self):
        return self.total_samples

    def _pick(self, alloy, row_idx, img_choice):
        feats = self.image_features_dict.get(alloy)
        if feats is None:
            # 缺图行：返回零向量，但 has_image 已经标记出来，不再假装是真实特征
            return torch.zeros(self.openclip_encoder.feature_dim, device=self.device)
        rng = random.Random(row_idx * 10007 + img_choice)  # 独立随机实例，不污染全局状态
        return feats[rng.randrange(feats.shape[0])]

    def __getitem__(self, idx):
        row_idx = idx // self.images_per_row
        img_choice = idx % self.images_per_row
        alloy = self.alloy_values[row_idx]
        return {
            'table_features': self.table_features[row_idx],
            'table_raw': self.features[row_idx],
            'image_features': self._pick(alloy, row_idx, img_choice),
            'target': self.targets[row_idx],
            'original_idx': row_idx,
            'has_image': int(self.alloy_images.get(alloy) is not None and bool(self.alloy_images.get(alloy))),
        }


def gather(loader):
    """把 DataLoader 里的各个字段拼成整表，并按 original_idx 稳定排序。"""
    tabs, raws, imgs, tgts, oidx, has = [], [], [], [], [], []
    for b in loader:
        tabs.append(b['table_features'])
        raws.append(b['table_raw'])
        imgs.append(b['image_features'])
        tgts.append(b['target'])
        oidx.append(b['original_idx'])
        has.append(b['has_image'])
    tabs = torch.cat(tabs, 0)
    raws = torch.cat(raws, 0)
    imgs = torch.cat(imgs, 0)
    tgts = torch.cat(tgts, 0)
    oidx = torch.cat(oidx, 0)
    has = torch.cat(has, 0)
    # 按 original_idx 稳定排序，保证与合金列表严格对齐
    order = torch.argsort(oidx, stable=True)
    return tabs[order], raws[order], imgs[order], tgts[order], oidx[order], has[order]
