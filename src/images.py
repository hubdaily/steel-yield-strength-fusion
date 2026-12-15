# -*- coding: utf-8 -*-
"""合金牌号到金相图片文件夹的映射。"""

import os
import sys

from .config import IMG_EXTS

# 文件夹名 -> 绝对路径；全流程共用这一份映射
alloy_to_folder = {}
_name_owner = {}


def register(name, path):
    """登记一个文件夹名；出现同名但不同路径时明确报错，避免静默覆盖。"""
    name = name.strip()
    if not name:
        return
    if name in alloy_to_folder and os.path.normcase(alloy_to_folder[name]) != os.path.normcase(path):
        raise RuntimeError(
            f"文件夹名冲突: '{name}' 同时对应\n    {alloy_to_folder[name]}\n    {path}\n"
            f"请重命名其中一个，否则映射结果不可预测。")
    alloy_to_folder[name] = path
    _name_owner[name] = path


def build_index(img_root):
    """遍历图片根目录，登记所有含图片的文件夹。"""
    n_dirs = 0
    for root, dirs, files in os.walk(img_root):
        for dir_name in dirs:
            folder_path = os.path.join(root, dir_name)
            # 只登记真正含图片的目录
            has_img = False
            try:
                for f in os.listdir(folder_path):
                    if f.lower().endswith(IMG_EXTS):
                        has_img = True
                        break
            except OSError:
                continue
            if not has_img:
                continue
            n_dirs += 1
            register(dir_name, folder_path)
            # CPJ7H  <-> CPJ-7H
            if dir_name.upper().startswith('CPJ') and len(dir_name) > 3:
                register('CPJ-' + dir_name[3:], folder_path)
                register('CPJ' + dir_name[3:], folder_path)

    print(f"  含图片的文件夹: {n_dirs} 个，映射键: {len(alloy_to_folder)} 个")
    if n_dirs == 0:
        print(f"[ERROR] 在 {img_root} 下没有找到任何含图片的文件夹")
        sys.exit(2)
    return n_dirs


def find_folder(alloy):
    """全流程唯一的映射查询函数。"""
    a = str(alloy).strip()
    cands = [a, a.upper(), a.lower(),
             a.replace(' ', ''), a.replace('-', ''), a.replace('_', '-'),
             'CPJ' + a.replace('CPJ-', '').replace('CPJ', ''), 'CPJ-' + a.replace('CPJ-', '').replace('CPJ', '')]
    upper_map = {k.upper(): v for k, v in alloy_to_folder.items()}
    for c in cands:
        if c in alloy_to_folder:
            return alloy_to_folder[c]
        if c.upper() in upper_map:
            return upper_map[c.upper()]
    return None
