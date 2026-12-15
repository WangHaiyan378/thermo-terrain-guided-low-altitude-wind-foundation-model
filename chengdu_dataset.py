"""
Chengdu single-point wind-profile dataset.

Source layout:

    <root>/<YYYY>/L<NN>/<MM>/D03_<YYYYMMDDHHMM>_L<NN>_1HR_{wsp,wdr}.nc
    <root>/<YYYY>/lat-lon-demo.nc            — XLAT / XLONG arrays for the grid

The wind grid is (south_north=237, west_east=253) at ~1 km resolution over
Chengdu. Six pressure layers are mapped to physical heights (m):

    L01 = 10m, L03 = 80m, L04 = 100m, L07 = 160m, L10 = 220m, L14 = 300m

Each grid cell is treated as a single observation point. For training we
build sliding (T_in + T_out)-step windows of (u, v) pairs.

This module is the *on-the-fly* loader. For real training runs prefer
:mod:`preprocess_chengdu` which materializes HDF5 sample shards.
"""
from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import xarray as xr
from torch.utils.data import Dataset
from tqdm import tqdm

from utils import (
    parse_datetime_from_filename,
    read_lcz_patch,
    read_lcz_value,
    safe_open_dataset,
)
from temperature_loader import TemperatureLoader


# Mapping from level token (LXX) → physical height in metres.
LEVEL_HEIGHT_M = {
    "L01": 10.0,
    "L03": 80.0,
    "L04": 100.0,
    "L07": 160.0,
    "L10": 220.0,
    "L14": 300.0,
}
DEFAULT_LEVELS = ["L01", "L03", "L04", "L07", "L10", "L14"]


def chengdu_default_heights() -> List[float]:
    return [LEVEL_HEIGHT_M[k] for k in DEFAULT_LEVELS]


def load_chengdu_latlon(year_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read XLAT / XLONG (south_north, west_east) arrays for the wind grid."""
    p = year_root / "lat-lon-demo.nc"
    if not p.exists():
        raise FileNotFoundError(f"Cannot find lat-lon-demo.nc under {year_root}")
    with safe_open_dataset(p) as ds:
        xlat = np.asarray(ds["XLAT"].values, dtype=np.float64)
        xlon = np.asarray(ds["XLONG"].values, dtype=np.float64)
    return xlat, xlon


def list_hour_files(
    year_root: Path,
    level: str,
    var: str = "wsp",
    month: Optional[int] = None,
) -> List[Path]:
    """All hourly NC files for one (year, level, var) under the Chengdu tree.

    If ``month`` is given, only that ``MM`` sub-folder is scanned.
    """
    level_dir = year_root / level
    if not level_dir.exists():
        return []
    if month is not None:
        scan_dir = level_dir / f"{int(month):02d}"
        if not scan_dir.exists():
            return []
    else:
        scan_dir = level_dir
    suffix = f"_1HR_{var}.nc"
    files = sorted(scan_dir.rglob(f"*{suffix}"))
    return files


def _read_var1(path) -> np.ndarray:
    """Read the (lat, lon) data slab from a single hourly NC file.

    Top-level so it can be pickled for ``ProcessPoolExecutor``.
    """
    with safe_open_dataset(path) as ds:
        arr = np.asarray(ds["var1"].values, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    return arr


def _read_var1_str(path_str: str) -> np.ndarray:
    """``ProcessPoolExecutor``-friendly wrapper that takes a plain str path."""
    return _read_var1(Path(path_str))


def load_grid_array(
    year_root: Path,
    level: str,
    var: str = "wsp",
    month: Optional[int] = None,
    n_workers: int = 1,
    io_mode: str = "sequential",
    executor: Optional[Executor] = None,
    show_progress: bool = True,
    desc: Optional[str] = None,
) -> Tuple[np.ndarray, List[datetime]]:
    """
    Stack hourly grids of (year, level, var[, month]) into one
    (n_hours, 237, 253) float32 array.

    ``io_mode``:

    * ``"sequential"`` — single-threaded (safe, default)
    * ``"process"``    — multi-process pool (safe, fast; recommended for parallel)
    * ``"thread"``     — multi-thread pool (FAST but **may segfault** when the
      bundled HDF5 was not built with ``--enable-threadsafe``; only enable if
      you have verified your build is thread-safe)

    If ``executor`` is provided it is used directly and ``io_mode`` /
    ``n_workers`` only control progress reporting.
    """
    files = list_hour_files(year_root, level, var, month=month)
    if not files:
        raise FileNotFoundError(f"No {var} files for {year_root}/{level} month={month}")

    file_dts = []
    keep_files = []
    for f in files:
        dt = parse_datetime_from_filename(f)
        if dt is None:
            continue
        file_dts.append(dt)
        keep_files.append(f)
    if not keep_files:
        raise RuntimeError(f"No usable files for {year_root}/{level}/{var}")

    n = len(keep_files)
    arrays: List[Optional[np.ndarray]] = [None] * n
    label = desc or f"{year_root.name}/{level}/{var}{f' M{month:02d}' if month else ''}"

    use_executor = executor
    owned_executor = None
    if use_executor is None and n_workers > 1 and io_mode != "sequential":
        if io_mode == "process":
            owned_executor = ProcessPoolExecutor(max_workers=n_workers)
        elif io_mode == "thread":
            owned_executor = ThreadPoolExecutor(max_workers=n_workers)
        else:
            raise ValueError(f"Unknown io_mode: {io_mode}")
        use_executor = owned_executor

    try:
        if use_executor is None:
            iterable = enumerate(keep_files)
            if show_progress:
                iterable = tqdm(iterable, total=n, desc=label, unit="file", leave=False)
            for i, f in iterable:
                arrays[i] = _read_var1(f)
        else:
            is_process = isinstance(use_executor, ProcessPoolExecutor)
            submit_fn = _read_var1_str if is_process else _read_var1
            args_iter = (str(f) for f in keep_files) if is_process else iter(keep_files)
            futures = {use_executor.submit(submit_fn, a): i for i, a in enumerate(args_iter)}
            pbar = tqdm(total=n, desc=label, unit="file", leave=False) if show_progress else None
            try:
                for fut in as_completed(futures):
                    i = futures[fut]
                    arrays[i] = fut.result()
                    if pbar is not None:
                        pbar.update(1)
            finally:
                if pbar is not None:
                    pbar.close()
    finally:
        if owned_executor is not None:
            owned_executor.shutdown(wait=True)

    out = np.stack(arrays, axis=0)
    return out, file_dts


# ----------------------------------------------------------------------
# A lightweight on-the-fly dataset (slow — for debugging / small scale).
# ----------------------------------------------------------------------

class ChengduSinglePointDataset(Dataset):
    """
    On-the-fly Chengdu single-point dataset.

    Iterates over (grid_point, time_window) pairs. Wind, temperature and
    LCZ data are loaded on demand. For real training, prefer the HDF5
    preprocessor.

    Args:
        chengdu_root: e.g. ``D:/multi_model``
        years: list of years to scan (e.g. [2020, 2023])
        temperature_root: root containing the 3-variable temperature folders
        lcz_tif_path: path to lcz_probability_v3.tif
        levels: pressure-layer tokens (defaults to L01..L14)
        tin / tout: history / forecast steps
        sample_step: stride between consecutive time windows
        grid_stride: stride in grid cells (sub-samples the grid)
        lcz_mode: ``"point"`` or ``"patch3x3"``
    """

    def __init__(
        self,
        chengdu_root,
        years: Iterable[int] = (2020, 2023),
        temperature_root=None,
        lcz_tif_path=None,
        levels: Iterable[str] = DEFAULT_LEVELS,
        tin: int = 6,
        tout: int = 6,
        sample_step: int = 1,
        grid_stride: int = 20,
        split: str = "train",
        train_ratio: float = 0.8,
        lcz_mode: str = "point",
    ):
        self.chengdu_root = Path(chengdu_root)
        self.years = list(years)
        self.temperature_root = Path(temperature_root) if temperature_root else None
        self.lcz_tif_path = Path(lcz_tif_path) if lcz_tif_path else None
        self.levels = list(levels)
        self.tin = int(tin)
        self.tout = int(tout)
        self.seq_len = self.tin + self.tout
        self.sample_step = max(1, int(sample_step))
        self.grid_stride = max(1, int(grid_stride))
        self.split = split
        self.train_ratio = train_ratio
        self.lcz_mode = lcz_mode
        self.heights = np.array(
            [LEVEL_HEIGHT_M[k] for k in self.levels], dtype=np.float32,
        )

        if self.temperature_root is not None:
            self.temperature = TemperatureLoader(self.temperature_root, self.heights)
        else:
            self.temperature = None

        # Per-year cached payloads
        self._year_caches = {}
        self._build_year_caches()

        # Build sample index
        self.index = []  # (year, sn, we, start_t)
        self._build_index()

    # ---- per-year caches ----------------------------------------------------

    def _build_year_caches(self):
        for year in self.years:
            year_root = self.chengdu_root / str(year)
            if not year_root.exists():
                continue
            xlat, xlon = load_chengdu_latlon(year_root)
            stacks = {}     # (level, var) -> array (n_hours, 237, 253)
            times = None
            for lvl in self.levels:
                wsp, t1 = load_grid_array(year_root, lvl, "wsp")
                wdr, t2 = load_grid_array(year_root, lvl, "wdr")
                if t1 != t2:
                    n = min(len(t1), len(t2))
                    wsp, wdr = wsp[:n], wdr[:n]
                    t1 = t1[:n]
                if times is None:
                    times = t1
                else:
                    n = min(len(times), len(t1))
                    times = times[:n]
                    wsp = wsp[:n]
                    wdr = wdr[:n]
                stacks[(lvl, "wsp")] = wsp
                stacks[(lvl, "wdr")] = wdr
            self._year_caches[year] = {
                "xlat": xlat,
                "xlon": xlon,
                "stacks": stacks,
                "times": times,
            }

    def _build_index(self):
        for year, cache in self._year_caches.items():
            n_t = len(cache["times"])
            sn_max, we_max = cache["xlat"].shape
            for sn in range(0, sn_max, self.grid_stride):
                for we in range(0, we_max, self.grid_stride):
                    n_windows = max(0, n_t - self.seq_len + 1)
                    for start in range(0, n_windows, self.sample_step):
                        self.index.append((year, sn, we, start))

        # split
        n = len(self.index)
        cut = int(n * self.train_ratio)
        if self.split == "train":
            self.index = self.index[:cut]
        else:
            self.index = self.index[cut:]

    # ---- helpers ------------------------------------------------------------

    def _wind_uv_window(self, year, sn, we, start):
        cache = self._year_caches[year]
        sl = slice(start, start + self.seq_len)
        out = np.empty((self.seq_len, len(self.levels), 2), dtype=np.float32)
        for hi, lvl in enumerate(self.levels):
            wsp = cache["stacks"][(lvl, "wsp")][sl, sn, we]    # (T,)
            wdr = cache["stacks"][(lvl, "wdr")][sl, sn, we]
            theta = np.deg2rad(wdr)
            out[:, hi, 0] = wsp * np.cos(theta)
            out[:, hi, 1] = wsp * np.sin(theta)
        return out

    def _times_window(self, year, start):
        return self._year_caches[year]["times"][start : start + self.seq_len]

    def _latlon(self, year, sn, we) -> Tuple[float, float]:
        c = self._year_caches[year]
        return float(c["xlat"][sn, we]), float(c["xlon"][sn, we])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        import torch

        year, sn, we, start = self.index[idx]
        try:
            uv = self._wind_uv_window(year, sn, we, start)
            if not np.isfinite(uv).all():
                return None

            times = self._times_window(year, start)
            lat, lon = self._latlon(year, sn, we)

            # Guidance from temperature loader
            hist_times = times[: self.tin]
            if self.temperature is not None:
                hist_trh, hist_t2m = self.temperature.get_window(hist_times, lat, lon)
                if hist_trh is None:
                    return None
            else:
                hist_trh = np.zeros((self.tin, len(self.levels), 2), dtype=np.float32)
                hist_t2m = np.zeros((self.tin, 1), dtype=np.float32)

            # LCZ
            if self.lcz_tif_path is not None and self.lcz_mode == "patch3x3":
                lcz = read_lcz_patch(self.lcz_tif_path, lat, lon, patch_size=3)
            elif self.lcz_tif_path is not None:
                lcz = np.array(read_lcz_value(self.lcz_tif_path, lat, lon), dtype=np.int32)
            else:
                lcz = np.zeros((3, 3), dtype=np.int32) if self.lcz_mode == "patch3x3" else np.int32(0)

            hist_uv = uv[: self.tin] / 20.0
            target_uv = uv[self.tin :] / 20.0

            hist_trh = hist_trh.astype(np.float32)
            hist_trh[..., 0] = (hist_trh[..., 0] - 273.15) / 30.0
            hist_trh[..., 1] = hist_trh[..., 1] / 100.0

            hist_t2m = (hist_t2m.astype(np.float32) - 273.15) / 30.0

            sample = {
                "hist_uv": torch.from_numpy(hist_uv).float(),
                "target_uv": torch.from_numpy(target_uv).float(),
                "hist_trh": torch.from_numpy(hist_trh).float(),
                "hist_t2m": torch.from_numpy(hist_t2m).float(),
            }
            if self.lcz_mode == "patch3x3":
                sample["lcz_patch"] = torch.from_numpy(np.asarray(lcz, dtype=np.int64)).long()
                sample["lcz"] = torch.tensor(int(lcz[1, 1]), dtype=torch.long)
            else:
                sample["lcz"] = torch.tensor(int(lcz), dtype=torch.long)
            return sample
        except Exception:
            return None
