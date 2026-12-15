"""
DEM (高程) 地形特征读取器。

数据：``DEM/DEM/DEM/SRTM_China_250m.tif`` —— SRTM 30m 重采样到 ~250m 的高程
栅格 (EPSG:4326, int16, 单位 m)。

设计目的 (创新点 1)：把相对稳定的地形环境量化为模型可用的静态条件特征。
对给定 (lat, lon) 计算 6 维地形特征：

    [0] elevation     归一化高程       (海拔 / 1000, 单位 km)
    [1] slope         坡度             (度 / 45)
    [2] roughness     地形粗糙度       (邻域高程标准差 / 200)
    [3] eastness      坡向东分量       sin(aspect)   ∈ [-1, 1]
    [4] northness     坡向北分量       cos(aspect)   ∈ [-1, 1]
    [5] tpi           地形位置指数     (中心 - 邻域均值) / 200

并可选地返回归一化高程 patch (用于 patch3x3 卷积编码)。

读取带 (lat, lon) 取整缓存，且 rasterio 句柄按进程懒加载，兼容 DataLoader 多进程。
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import rasterio
    import rasterio.windows
except ImportError:  # pragma: no cover
    rasterio = None


ELEV_SCALE = 1000.0
SLOPE_SCALE = 45.0
ROUGH_SCALE = 200.0
TPI_SCALE = 200.0
DEM_FEAT_DIM = 6


class DEMLoader:
    """SRTM 高程地形特征读取器 (带缓存, 进程安全懒加载)。"""

    def __init__(self, dem_tif_path, patch_size: int = 3, cache_round: int = 4,
                 verbose: bool = False):
        self.dem_tif_path = Path(dem_tif_path) if dem_tif_path else None
        self.patch_size = max(1, int(patch_size))
        self.cache_round = int(cache_round)
        self.verbose = verbose
        self._src = None
        self._lock = threading.Lock()
        self._feat_cache: dict = {}
        self._patch_cache: dict = {}
        self._pixel_m: Optional[Tuple[float, float]] = None
        self._available = (
            rasterio is not None
            and self.dem_tif_path is not None
            and self.dem_tif_path.exists()
        )
        if verbose:
            print(f"[DEM] path={self.dem_tif_path} available={self._available}")

    # ------------------------------------------------------------------

    def _ensure_open(self):
        if self._src is not None or not self._available:
            return
        with self._lock:
            if self._src is None:
                self._src = rasterio.open(str(self.dem_tif_path))
                # 估计像元物理尺寸 (m)：纬向 ~111km/deg，经向乘 cos(lat)
                t = self._src.transform
                lat0 = self._src.bounds.top
                dy = abs(t.e) * 111_320.0
                dx = abs(t.a) * 111_320.0 * max(0.1, math.cos(math.radians(lat0)))
                self._pixel_m = (dx, dy)

    def _read_window(self, lat: float, lon: float, half: int) -> Optional[np.ndarray]:
        self._ensure_open()
        if self._src is None:
            return None
        try:
            row, col = self._src.index(lon, lat)
            size = 2 * half + 1
            r0, c0 = row - half, col - half
            r0c = max(0, r0)
            c0c = max(0, c0)
            r1c = min(self._src.height, r0 + size)
            c1c = min(self._src.width, c0 + size)
            if r1c <= r0c or c1c <= c0c:
                return None
            win = rasterio.windows.Window(c0c, r0c, c1c - c0c, r1c - r0c)
            block = self._src.read(1, window=win).astype(np.float64)
            nodata = self._src.nodata
            if nodata is not None:
                block = np.where(block == nodata, np.nan, block)
            out = np.full((size, size), np.nan, dtype=np.float64)
            out[r0c - r0:r0c - r0 + block.shape[0],
                c0c - c0:c0c - c0 + block.shape[1]] = block
            # 用有效均值回填 nodata / 越界
            if np.isnan(out).any():
                fill = np.nanmean(out) if np.isfinite(np.nanmean(out)) else 0.0
                out = np.where(np.isnan(out), fill, out)
            return out
        except Exception:
            return None

    # ------------------------------------------------------------------

    def _compute_features(self, win3: np.ndarray) -> np.ndarray:
        """从 3x3 高程窗口计算 6 维地形特征 (未越界回填后)。"""
        dx, dy = self._pixel_m if self._pixel_m else (250.0, 250.0)
        center = win3[1, 1]
        # 坡度 / 坡向 (Horn 方法)
        z = win3
        dzdx = ((z[0, 2] + 2 * z[1, 2] + z[2, 2]) -
                (z[0, 0] + 2 * z[1, 0] + z[2, 0])) / (8.0 * dx)
        dzdy = ((z[2, 0] + 2 * z[2, 1] + z[2, 2]) -
                (z[0, 0] + 2 * z[0, 1] + z[0, 2])) / (8.0 * dy)
        slope_rad = math.atan(math.sqrt(dzdx * dzdx + dzdy * dzdy))
        slope_deg = math.degrees(slope_rad)
        aspect = math.atan2(dzdy, -dzdx)
        roughness = float(np.std(z))
        tpi = float(center - np.mean(z))

        feat = np.array([
            center / ELEV_SCALE,
            slope_deg / SLOPE_SCALE,
            roughness / ROUGH_SCALE,
            math.sin(aspect),
            math.cos(aspect),
            tpi / TPI_SCALE,
        ], dtype=np.float32)
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    def get_point_features(self, lat: float, lon: float) -> np.ndarray:
        """返回该点 6 维归一化地形特征向量。数据缺失时返回零向量。"""
        if not self._available:
            return np.zeros(DEM_FEAT_DIM, dtype=np.float32)
        key = (round(lat, self.cache_round), round(lon, self.cache_round))
        cached = self._feat_cache.get(key)
        if cached is not None:
            return cached
        win = self._read_window(lat, lon, half=1)
        if win is None:
            feat = np.zeros(DEM_FEAT_DIM, dtype=np.float32)
        else:
            feat = self._compute_features(win)
        self._feat_cache[key] = feat
        return feat

    def get_patch(self, lat: float, lon: float, size: Optional[int] = None) -> np.ndarray:
        """返回 (size, size) 归一化高程 patch (以局部均值为中心去偏)。"""
        size = size or self.patch_size
        half = size // 2
        if not self._available:
            return np.zeros((size, size), dtype=np.float32)
        key = (round(lat, self.cache_round), round(lon, self.cache_round), size)
        cached = self._patch_cache.get(key)
        if cached is not None:
            return cached
        win = self._read_window(lat, lon, half=half)
        if win is None:
            patch = np.zeros((size, size), dtype=np.float32)
        else:
            # 去局部均值 + 归一化，保留相对地形起伏
            patch = ((win - np.mean(win)) / ROUGH_SCALE).astype(np.float32)
            patch = np.nan_to_num(patch, nan=0.0)
        self._patch_cache[key] = patch
        return patch

    def close(self):
        if self._src is not None:
            try:
                self._src.close()
            except Exception:
                pass
            self._src = None
