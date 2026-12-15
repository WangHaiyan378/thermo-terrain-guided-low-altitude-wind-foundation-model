import math
import os
import random
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

try:
    import rasterio
except ImportError:
    rasterio = None


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """优先 CUDA (服务器)，其次 Apple MPS (Mac 本机调试)，最后 CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_dirs(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_checkpoint(state: dict, checkpoint_dir: Path, filename: str = "best.pth") -> Path:
    make_dirs(checkpoint_dir)
    checkpoint_path = checkpoint_dir / filename
    torch.save(state, checkpoint_path)
    return checkpoint_path


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def compute_regression_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    with torch.no_grad():
        diff = pred - target
        mae = torch.mean(torch.abs(diff)).item()
        rmse = torch.sqrt(torch.mean(diff ** 2)).item()
        sign_equal = torch.eq(torch.sign(pred), torch.sign(target)).all(dim=-1).float()
        acc = sign_equal.mean().item()
    return {"mae": mae, "rmse": rmse, "acc": acc}


def compute_split_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    pred = pred.detach()
    target = target.detach()
    diff = pred - target
    mae_all = torch.mean(torch.abs(diff), dim=(0, 1, 3)).cpu().numpy()
    rmse_all = torch.sqrt(torch.mean(diff ** 2, dim=(0, 1, 3))).cpu().numpy()
    acc_each = torch.eq(torch.sign(pred), torch.sign(target)).all(dim=-1).float().mean(dim=(0, 1)).cpu().numpy()
    return {
        "mae_by_height": mae_all.tolist(),
        "rmse_by_height": rmse_all.tolist(),
        "acc_by_height": acc_each.tolist(),
    }


def parse_datetime_from_filename(path: Path):
    text = path.stem
    patterns = [r"(\d{12})", r"(\d{10})", r"(\d{8})"]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = match.group(1)
            try:
                if len(value) == 12:
                    return datetime.strptime(value, "%Y%m%d%H%M")
                if len(value) == 10:
                    return datetime.strptime(value, "%Y%m%d%H")
                if len(value) == 8:
                    return datetime.strptime(value, "%Y%m%d")
            except ValueError:
                continue
    return None


def pressure_to_height(pressure_hpa) -> np.ndarray:
    """ICAO standard atmosphere: pressure (hPa) → geopotential height (m)."""
    pressure = np.asarray(pressure_hpa, dtype=float)
    p0 = 1013.25
    t0 = 288.15
    g = 9.80665
    r = 287.05
    lapse = 0.0065
    return (t0 / lapse) * (1.0 - (pressure / p0) ** (r * lapse / g))


# ────────────────── LCZ raster helpers ──────────────────

def _open_lcz(lcz_tif_path: Path):
    if rasterio is None:
        raise RuntimeError("请安装 rasterio: pip install rasterio")
    return rasterio.open(str(lcz_tif_path))


def read_lcz_value(lcz_tif_path: Path, latitude: float, longitude: float) -> int:
    """Return the LCZ raster value at a single (lat, lon)."""
    try:
        with _open_lcz(lcz_tif_path) as src:
            if src.count < 1:
                return 0
            row, col = src.index(longitude, latitude)
            window = rasterio.windows.Window(col, row, 1, 1)
            value = src.read(1, window=window)[0, 0]
            if np.isnan(value):
                return 0
            return int(value)
    except Exception:
        return 0


def read_lcz_patch(
    lcz_tif_path: Path,
    latitude: float,
    longitude: float,
    patch_size: int = 3,
) -> np.ndarray:
    """
    Read a (patch_size × patch_size) LCZ window centered on (lat, lon).
    Out-of-bounds rows/cols are filled by edge replication.
    Returns: int array of shape (patch_size, patch_size).
    """
    if patch_size < 1:
        patch_size = 1
    half = patch_size // 2
    fill = np.zeros((patch_size, patch_size), dtype=np.int32)
    try:
        with _open_lcz(lcz_tif_path) as src:
            if src.count < 1:
                return fill
            row, col = src.index(longitude, latitude)
            r0 = row - half
            c0 = col - half
            r1 = r0 + patch_size
            c1 = c0 + patch_size

            r0_clip = max(0, r0)
            c0_clip = max(0, c0)
            r1_clip = min(src.height, r1)
            c1_clip = min(src.width, c1)

            if r1_clip <= r0_clip or c1_clip <= c0_clip:
                return fill

            window = rasterio.windows.Window(
                c0_clip, r0_clip, c1_clip - c0_clip, r1_clip - r0_clip,
            )
            block = src.read(1, window=window).astype(np.int32)

            out = np.zeros((patch_size, patch_size), dtype=np.int32)
            dr0 = r0_clip - r0
            dc0 = c0_clip - c0
            out[dr0:dr0 + block.shape[0], dc0:dc0 + block.shape[1]] = block

            # Edge-replicate outside-of-bounds cells
            if dr0 > 0:
                out[:dr0] = out[dr0:dr0 + 1]
            if dr0 + block.shape[0] < patch_size:
                out[dr0 + block.shape[0]:] = out[dr0 + block.shape[0] - 1:dr0 + block.shape[0]]
            if dc0 > 0:
                out[:, :dc0] = out[:, dc0:dc0 + 1]
            if dc0 + block.shape[1] < patch_size:
                out[:, dc0 + block.shape[1]:] = out[:, dc0 + block.shape[1] - 1:dc0 + block.shape[1]]
            return out
    except Exception:
        return fill


def clip_values(array: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    return np.clip(array, min_value, max_value)


# ────────────────── ASCII-safe NetCDF reader (Windows + 中文路径) ──────────────────

_ASCII_TMP_DIR = None
_ASCII_PATH_CACHE = {}


def _get_ascii_tmp_dir() -> Path:
    """Lazily create a process-local temp dir for ASCII-safe copies of NC files."""
    global _ASCII_TMP_DIR
    if _ASCII_TMP_DIR is None:
        _ASCII_TMP_DIR = Path(tempfile.mkdtemp(prefix="multi_model_nc_"))
    return _ASCII_TMP_DIR


def ascii_safe_path(path) -> str:
    """
    Return a path string that the netCDF4 backend can safely open on Windows.

    The Python netCDF4 backend cannot handle non-ASCII paths on Windows; this
    function detects such paths and copies the file into a deterministic ASCII
    temp location, returning the new path. The copy is reused across calls.
    """
    p = Path(path)
    s = str(p)
    try:
        s.encode("ascii")
        return s
    except UnicodeEncodeError:
        pass

    if s in _ASCII_PATH_CACHE and Path(_ASCII_PATH_CACHE[s]).exists():
        return _ASCII_PATH_CACHE[s]

    tmp_dir = _get_ascii_tmp_dir()
    digest = abs(hash(s)) % (10 ** 10)
    safe_name = f"f{digest:010d}_{p.name.encode('ascii', 'replace').decode('ascii')}"
    target = tmp_dir / safe_name
    if not target.exists():
        shutil.copy2(s, target)
    _ASCII_PATH_CACHE[s] = str(target)
    return str(target)


def safe_open_dataset(path, **kwargs):
    """xarray.open_dataset wrapper that tolerates non-ASCII Windows paths."""
    import xarray as xr
    try:
        return xr.open_dataset(str(path), **kwargs)
    except OSError:
        return xr.open_dataset(ascii_safe_path(path), **kwargs)
