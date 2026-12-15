# -*- coding: utf-8 -*-
"""全局配置：路径定位、模型名称、特征抽取参数。

所有常量都可以用环境变量覆盖，未设置时使用下面的默认值。
"""

import os
import sys

# 仓库根目录（src/ 的上一层），所有默认相对路径都以它为基准
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default=None):
    v = os.environ.get(name, '')
    return v if v else default


# ---------------- 资源路径 ----------------
IMG_ROOT_CANDIDATES = [
    _env('IMG_ROOT'),
    os.path.join(ROOT, 'image'),
    r"C:\Users\崔明月\Desktop\lunwen\vit\image",
    r"C:\Users\崔明月\Desktop\lunwen\image",
    r"C:\Users\崔明月\Desktop\lunwen\vit\image_cropped",
    r"C:\Users\崔明月\Desktop\实验结果\image",
]

MODEL_PATH_CANDIDATES = [
    _env('CLIP_PATH'),
    r"C:\Users\崔明月\Desktop\lunwen\vit\open_clip_model.safetensors",
    os.path.join(ROOT, 'open_clip_model.safetensors'),
    os.path.join(ROOT, '..', 'open_clip_model.safetensors'),
]

# ---------------- 抽取参数 ----------------
MODEL_NAME = 'ViT-B-16'
DATA_DIR = _env('DATA_DIR', ROOT)
MODELS_DIR = _env('MODELS_DIR', os.path.join(ROOT, 'models'))
IMAGES_PER_ROW = int(_env('IMAGES_PER_ROW', 7))
EXCLUDE_MISSING = _env('EXCLUDE_MISSING', '0') == '1'
STRICT_IMAGE_ERRORS = _env('STRICT_IMAGE_ERRORS', '1') == '1'
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def pick_existing(cands, what):
    """返回候选路径中第一个存在的绝对路径，全部不存在则退出。"""
    for c in cands:
        if not c:
            continue
        c = os.path.abspath(c)
        if os.path.exists(c):
            print(f"  使用{what}: {c}")
            return c
    print(f"\n[ERROR] 找不到{what}，尝试过以下路径：")
    for c in cands:
        if c:
            print(f"    - {os.path.abspath(c)}")
    print(f"  请用环境变量指定，例如：set IMG_ROOT=D:\\your\\image")
    sys.exit(2)


def locate_resources():
    """定位图片根目录与 CLIP 权重文件。"""
    print("=" * 66)
    print("第0步：定位资源（图片根目录 / CLIP 权重）")
    print("=" * 66)
    img_root = pick_existing(IMG_ROOT_CANDIDATES, '图片根目录')
    local_model_path = pick_existing(MODEL_PATH_CANDIDATES, 'CLIP 权重文件')
    return img_root, local_model_path
