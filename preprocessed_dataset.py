"""
Preprocessed wind-profile dataset.

Supports two on-disk corpora:

* The legacy Paris radar shards (file name pattern
  ``..._YYYYMMDDHHMM_YYYYMMDDHHMM_600s_preprocessed.h5``).
* The new Chengdu shards produced by :mod:`preprocess_chengdu`
  (``chengdu_<year>_<split>_..._3600s_preprocessed.h5``).

Both schemas share ``hist_uv``, ``target_uv``, ``hist_trh``, ``hist_t2m``
and an integer ``lcz`` column. Chengdu shards additionally store a 3×3
``lcz_patch`` field that is loaded when the model requests it.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import h5py
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from dem_loader import DEMLoader, DEM_FEAT_DIM


# Default chronological splits (legacy Paris)
PARIS_TRAIN_RANGE = (datetime(2022, 6, 1), datetime(2023, 6, 30, 23, 59))
PARIS_TEST_RANGE = (datetime(2023, 7, 1), datetime(2024, 3, 31, 23, 59))


def _parse_window_dates(name: str):
    """Extract first/last datetimes from a shard filename if present."""
    m = re.search(r"_(\d{12})_(\d{12})_", name)
    if not m:
        return None, None
    try:
        return (
            datetime.strptime(m.group(1), "%Y%m%d%H%M"),
            datetime.strptime(m.group(2), "%Y%m%d%H%M"),
        )
    except ValueError:
        return None, None


def _is_chengdu_shard(name: str) -> bool:
    return name.startswith("chengdu_")


def _chengdu_split_from_name(name: str) -> Optional[str]:
    # chengdu_<year>_<split>_<startdt>_<enddt>_3600s_preprocessed.h5
    parts = name.split("_")
    if len(parts) < 4 or parts[0] != "chengdu":
        return None
    return parts[2].lower()


class PreprocessedWindProfileDataset(Dataset):
    """Single on-disk shard set, optionally exposing the LCZ 3×3 patch."""

    def __init__(
        self,
        preprocessed_root: Union[str, Path] = Path("./preprocessed_chengdu"),
        split: str = "train",
        sample_step: int = 1,
        load_lcz_patch: bool = True,
        verbose: bool = False,
        dem_loader: Optional["DEMLoader"] = None,
        use_dem: bool = False,
        dem_mode: str = "point",
        attach_month: bool = False,
    ):
        self.preprocessed_root = Path(preprocessed_root)
        self.split = split.lower()
        self.sample_step = max(1, int(sample_step))
        self.load_lcz_patch = load_lcz_patch
        self.verbose = verbose
        self.dem_loader = dem_loader
        self.use_dem = use_dem and dem_loader is not None
        self.dem_mode = dem_mode
        self.attach_month = attach_month
        self.file_months: List[int] = []
        # 每个 worker 进程内缓存已打开的 HDF5 句柄，避免每个样本都重新 open
        self._h5_handles: dict = {}

        self.h5_files: List[Path] = self._collect_h5_files()
        self.has_patch_per_file: List[bool] = []
        self.index: List[tuple] = []
        self._build_index()

        if self.verbose:
            print(f"Preprocessed dataset [{self.split}] from {self.preprocessed_root}: "
                  f"{len(self.h5_files)} shards, {len(self.index)} samples")

    # ------------------------------------------------------------------

    def _in_paris_range(self, dt: datetime) -> bool:
        if self.split == "train":
            return PARIS_TRAIN_RANGE[0] <= dt <= PARIS_TRAIN_RANGE[1]
        if self.split in {"val", "test"}:
            return PARIS_TEST_RANGE[0] <= dt <= PARIS_TEST_RANGE[1]
        return True

    def _collect_h5_files(self) -> List[Path]:
        if not self.preprocessed_root.exists():
            return []
        files = sorted(self.preprocessed_root.glob("*_preprocessed.h5"))
        selected = []
        for path in files:
            name = path.name
            if _is_chengdu_shard(name):
                shard_split = _chengdu_split_from_name(name)
                if shard_split is None:
                    continue
                if self.split == "train" and shard_split == "train":
                    selected.append(path)
                elif self.split in {"val", "test"} and shard_split in {"val", "test"}:
                    selected.append(path)
            else:
                start_dt, _ = _parse_window_dates(name)
                if start_dt is None:
                    continue
                if self._in_paris_range(start_dt):
                    selected.append(path)
        return selected

    def _build_index(self):
        for file_idx, h5_file in enumerate(self.h5_files):
            start_dt, _ = _parse_window_dates(h5_file.name)
            self.file_months.append(start_dt.month if start_dt is not None else 0)
            try:
                with h5py.File(h5_file, "r") as f:
                    n_samples = f["hist_uv"].shape[0]
                    self.has_patch_per_file.append("lcz_patch" in f)
                for sample_idx in range(0, n_samples, self.sample_step):
                    self.index.append((file_idx, sample_idx))
            except Exception as exc:
                print(f"Failed to read {h5_file}: {exc}")
                self.has_patch_per_file.append(False)

    def __getstate__(self):
        # 不要把已打开的 HDF5 句柄 pickle 给 DataLoader worker；各 worker 懒加载
        state = self.__dict__.copy()
        state["_h5_handles"] = {}
        return state

    def __len__(self):
        return len(self.index)

    def _get_handle(self, file_idx):
        """返回缓存的只读 HDF5 句柄 (按 worker 进程缓存)。"""
        h = self._h5_handles.get(file_idx)
        if h is None:
            h = h5py.File(self.h5_files[file_idx], "r")
            self._h5_handles[file_idx] = h
        return h

    def __getitem__(self, idx):
        file_idx, sample_idx = self.index[idx]
        h5_file = self.h5_files[file_idx]
        try:
            f = self._get_handle(file_idx)
            if True:
                out = {
                    "hist_uv": torch.from_numpy(f["hist_uv"][sample_idx]).float(),
                    "target_uv": torch.from_numpy(f["target_uv"][sample_idx]).float(),
                    "hist_trh": torch.from_numpy(f["hist_trh"][sample_idx]).float(),
                    "hist_t2m": torch.from_numpy(f["hist_t2m"][sample_idx]).float(),
                    "lcz": torch.tensor(int(f["lcz"][sample_idx]), dtype=torch.long),
                }
                if self.load_lcz_patch:
                    if self.has_patch_per_file[file_idx]:
                        patch = np.asarray(f["lcz_patch"][sample_idx], dtype=np.int64)
                    else:
                        patch = np.full((3, 3), int(f["lcz"][sample_idx]), dtype=np.int64)
                    out["lcz_patch"] = torch.from_numpy(patch).long()

                # ---- DEM 高程地形特征 (按 station 经纬度在线查表) ----
                if self.use_dem:
                    if "station_lat" in f and "station_lon" in f:
                        lat = float(f["station_lat"][sample_idx])
                        lon = float(f["station_lon"][sample_idx])
                    else:
                        lat = lon = None
                    if lat is not None:
                        feat = self.dem_loader.get_point_features(lat, lon)
                    else:
                        feat = np.zeros(DEM_FEAT_DIM, dtype=np.float32)
                    out["dem_feat"] = torch.from_numpy(np.asarray(feat, np.float32)).float()
                    if self.dem_mode == "patch3x3":
                        if lat is not None:
                            dpatch = self.dem_loader.get_patch(lat, lon)
                        else:
                            dpatch = np.zeros((self.dem_loader.patch_size,
                                               self.dem_loader.patch_size), np.float32)
                        out["dem_patch"] = torch.from_numpy(
                            np.asarray(dpatch, np.float32)).float()
                if self.attach_month:
                    out["month"] = torch.tensor(
                        int(self.file_months[file_idx]), dtype=torch.long)
                return out
        except Exception as exc:
            print(f"Failed to read sample from {h5_file} idx={sample_idx}: {exc}")
            return None


def build_dataset(
    paris_root: Optional[Union[str, Path]],
    chengdu_root: Optional[Union[str, Path]],
    split: str,
    sample_step: int = 1,
    load_lcz_patch: bool = True,
    use_paris: bool = False,
    use_chengdu: bool = True,
    verbose: bool = False,
    dem_loader: Optional["DEMLoader"] = None,
    use_dem: bool = False,
    dem_mode: str = "point",
    attach_month: bool = False,
) -> Dataset:
    """
    Build a (possibly concatenated) dataset that prefers the Chengdu corpus
    and optionally mixes in the legacy Paris corpus.
    """
    common = dict(
        split=split, sample_step=sample_step, load_lcz_patch=load_lcz_patch,
        verbose=verbose, dem_loader=dem_loader, use_dem=use_dem, dem_mode=dem_mode,
        attach_month=attach_month,
    )
    parts: List[Dataset] = []

    if use_chengdu and chengdu_root is not None and Path(chengdu_root).exists():
        ds = PreprocessedWindProfileDataset(preprocessed_root=chengdu_root, **common)
        if len(ds) > 0:
            parts.append(ds)

    if use_paris and paris_root is not None and Path(paris_root).exists():
        ds = PreprocessedWindProfileDataset(preprocessed_root=paris_root, **common)
        if len(ds) > 0:
            parts.append(ds)

    if not parts:
        # fall back to chengdu (even if empty) so callers do not crash
        return PreprocessedWindProfileDataset(
            preprocessed_root=chengdu_root or paris_root or Path("./preprocessed_chengdu"),
            **common,
        )
    if len(parts) == 1:
        return parts[0]
    return ConcatDataset(parts)


def create_collate_fn(load_lcz_patch: bool = True, use_dem: bool = False,
                      dem_mode: str = "point"):
    """Variable-length-aware collate that drops failed samples."""
    def collate_fn(batch):
        batch = [item for item in batch if item is not None]
        if not batch:
            return None
        out = {
            "hist_uv": torch.stack([item["hist_uv"] for item in batch]),
            "target_uv": torch.stack([item["target_uv"] for item in batch]),
            "hist_trh": torch.stack([item["hist_trh"] for item in batch]),
            "hist_t2m": torch.stack([item["hist_t2m"] for item in batch]),
            "lcz": torch.stack([item["lcz"] for item in batch]),
        }
        if load_lcz_patch and "lcz_patch" in batch[0]:
            out["lcz_patch"] = torch.stack([item["lcz_patch"] for item in batch])
        if use_dem and "dem_feat" in batch[0]:
            out["dem_feat"] = torch.stack([item["dem_feat"] for item in batch])
            if dem_mode == "patch3x3" and "dem_patch" in batch[0]:
                out["dem_patch"] = torch.stack([item["dem_patch"] for item in batch])
        if "month" in batch[0]:
            out["month"] = torch.stack([item["month"] for item in batch])
        return out
    return collate_fn
