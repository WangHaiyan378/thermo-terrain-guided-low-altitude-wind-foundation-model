"""跨区域微调数据集构造。

复用仓库根目录 ``evaluate_realdata.py`` 的实测数据解析管线：
    xlsx → 逐小时重采样 → 连续滑窗(历史 tin 小时 + 未来 tout 小时) → 张量(含气象/地形)。

按「区域」组织：每个区域各自按时间顺序 8:2 切分为训练/测试集，
互不混合（跨区域微调：基座模型在**局地**小样本上快速适配局地风速变化，
并只在该区域自己的测试集上验证）。

时间分辨率：与预训练一致（1 小时）。这里只用 10min 间隔文件重采样成小时；
日期文件夹内的 1min 文件对小时级历史无额外价值，故默认忽略。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# 允许 import 仓库根目录模块
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import evaluate_realdata as ER  # noqa: E402  read_xlsx_rows / resample_hourly / build_windows / make_tensors

MODEL_HEIGHTS = ER.MODEL_HEIGHTS
WIND_SCALE = ER.WIND_SCALE

# 区域别名 → real_data 下的实际文件夹名
REGION_DIRS = {
    "beijing": "北京实测数据",
    "北京": "北京实测数据",
    "xiongan": "雄安实测数据",
    "雄安": "雄安实测数据",
}


def resolve_region_dir(data_root, region):
    """把区域别名解析为存在的目录路径。"""
    root = Path(data_root)
    name = REGION_DIRS.get(region, region)
    d = root / name
    if not d.is_dir():
        raise FileNotFoundError(
            f"找不到区域目录: {d}. 可用区域: {sorted(set(REGION_DIRS))} 或直接给文件夹名")
    return d


def gather_region_files(region_dir: Path):
    """收集该区域所有 10min 间隔 xlsx。

    - 区域根目录下的散装 *.xlsx 即 10min 数据；
    - 日期子文件夹里取 *10min* 文件（忽略 1min，避免与小时级重复且更快）。
    返回按文件名排序的路径列表。
    """
    region_dir = Path(region_dir)
    files = []
    for p in sorted(region_dir.glob("*.xlsx")):
        if p.name.startswith("~$"):
            continue
        files.append(p)
    for sub in sorted(region_dir.iterdir()):
        if sub.is_dir():
            for p in sorted(sub.glob("*10min*.xlsx")):
                if not p.name.startswith("~$"):
                    files.append(p)
    return files


def load_region_hourly(region_dir: Path, verbose=True):
    """读取该区域所有 10min 文件 → 合并排序 → 逐小时序列。"""
    files = gather_region_files(region_dir)
    if not files:
        raise FileNotFoundError(f"{region_dir} 下没有可用的 xlsx")
    rows = []
    for f in files:
        try:
            rows.extend(ER.read_xlsx_rows(str(f)))
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  [warn] 跳过 {f.name}: {exc}")
    rows.sort(key=lambda r: r["time"])
    hourly = ER.resample_hourly(rows)
    if verbose:
        print(f"  [{region_dir.name}] 文件 {len(files)} 个 → 有效小时记录 {len(hourly)} 条")
    return hourly


def split_samples(samples, ratio=0.8):
    """按时间顺序切分（前 ratio 训练，后 1-ratio 测试），避免时间泄漏。"""
    n = len(samples)
    k = int(round(n * ratio))
    k = max(1, min(n - 1, k)) if n >= 2 else n
    return samples[:k], samples[k:]


class TensorDictDataset(Dataset):
    """持有一个 batch 字典（各值形如 (N, ...) 的张量），按样本下标取子字典。"""

    def __init__(self, batch: dict):
        self.batch = batch
        self.n = batch["hist_uv"].shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.batch.items()}


def build_region_datasets(cfg, model_cfg, verbose=True):
    """构造某区域的 (train_ds, test_ds, meta)。

    cfg 需含: data_root, region, split_ratio；
    model_cfg 提供 tin/tout 及地形/气象开关；
    lcz/dem tif 路径从 cfg.lcz_tif_path / cfg.dem_tif_path 取。
    """
    region_dir = resolve_region_dir(cfg["data_root"], cfg["region"])
    hourly = load_region_hourly(region_dir, verbose=verbose)
    tin, tout = model_cfg.tin, model_cfg.tout
    samples = ER.build_windows(hourly, tin, tout)
    if len(samples) < 2:
        raise RuntimeError(
            f"{region_dir.name} 连续小时窗口过少({len(samples)})，无法微调。"
            f"检查数据是否连续、tin+tout={tin + tout} 是否过大。")
    tr, te = split_samples(samples, cfg.get("split_ratio", 0.8))
    if verbose:
        print(f"  [{region_dir.name}] 窗口总数 {len(samples)} → 训练 {len(tr)} / 测试 {len(te)}"
              f"  (tin={tin}, tout={tout})")

    tr_batch = ER.make_tensors(tr, tin, tout, model_cfg,
                               str(cfg["lcz_tif_path"]), str(cfg["dem_tif_path"]))
    te_batch = ER.make_tensors(te, tin, tout, model_cfg,
                               str(cfg["lcz_tif_path"]), str(cfg["dem_tif_path"]))
    meta = {"region_dir": region_dir, "n_train": len(tr), "n_test": len(te),
            "tin": tin, "tout": tout}
    return TensorDictDataset(tr_batch), TensorDictDataset(te_batch), meta
