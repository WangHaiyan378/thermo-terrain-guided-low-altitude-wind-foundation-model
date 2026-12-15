"""
Temperature / humidity / surface-temperature loader for the Chengdu region.

Folder layout (Chinese paths supported, see utils.safe_open_dataset):

    <root>/3个变量2020 2023/
        温度/      t<YYYY>_<MM>.nc        — variable `t` on (valid_time, pressure_level, lat, lon)
        湿度/      rh<YYYY>_<MM>.nc       — variable `r`
        地表温度/  t2m_<YYYY>.nc          — variable `t2m` on (valid_time, lat, lon)

The grid is much coarser (~25–30 km, 9×13) than the wind grid (1 km).
Profiles are interpolated to the wind heights via vertical linear
interpolation (with lowest-level extrapolation for heights below the
lowest pressure level), and bilinearly in (lat, lon).
"""
from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from utils import pressure_to_height, safe_open_dataset


# Chinese sub-folder names (provided by the user)
SUBDIR_TEMP = "温度"
SUBDIR_RH = "湿度"
SUBDIR_T2M = "地表温度"


def _resolve_chinese_root(root: Path) -> Path:
    """The user's data lives in a sub-folder whose name contains Chinese chars."""
    root = Path(root)
    if (root / SUBDIR_TEMP).exists():
        return root
    candidates = [p for p in root.iterdir() if p.is_dir()]
    for cand in candidates:
        if (cand / SUBDIR_TEMP).exists():
            return cand
    return root


def _list_files(folder: Path):
    if not folder.exists():
        return []
    return sorted(folder.glob("*.nc"))


class TemperatureLoader:
    """
    On-demand monthly cache for temperature / humidity / surface temperature.

    Loading is lazy: a (year, month) chunk is read only the first time it is
    requested. Cached arrays are kept in memory for fast subsequent access.
    """

    def __init__(
        self,
        root: Path,
        wind_heights_m: Iterable[float],
        max_cached_months: int = 24,
        verbose: bool = False,
    ):
        self.root = _resolve_chinese_root(Path(root))
        self.temp_dir = self.root / SUBDIR_TEMP
        self.rh_dir = self.root / SUBDIR_RH
        self.t2m_dir = self.root / SUBDIR_T2M
        self.wind_heights = np.asarray(list(wind_heights_m), dtype=np.float64)
        self.max_cached = max_cached_months
        self.verbose = verbose

        self._pressure_cache: dict = {}        # (year, month) -> dict
        self._t2m_cache: dict = {}              # year -> dict
        self._lock = threading.Lock()

        # Pre-discover available months for fast lookup
        self._available_pressure = self._discover_pressure_months()
        self._available_t2m_years = self._discover_t2m_years()

        if self.verbose:
            print(f"[temperature] root={self.root}")
            print(f"  pressure months: {sorted(self._available_pressure)[:6]}{' ...' if len(self._available_pressure) > 6 else ''}")
            print(f"  t2m years: {sorted(self._available_t2m_years)}")

    # ------------------------------------------------------------------
    # discovery
    # ------------------------------------------------------------------

    def _discover_pressure_months(self):
        years_months = set()
        for path in _list_files(self.temp_dir):
            stem = path.stem  # e.g. 't2020_01'
            digits = "".join(ch if ch.isdigit() else "_" for ch in stem)
            parts = [p for p in digits.split("_") if p]
            if len(parts) >= 2 and len(parts[0]) == 4 and len(parts[1]) == 2:
                years_months.add((int(parts[0]), int(parts[1])))
        return years_months

    def _discover_t2m_years(self):
        years = set()
        for path in _list_files(self.t2m_dir):
            stem = path.stem  # e.g. 't2m_2020'
            for token in stem.split("_"):
                if token.isdigit() and len(token) == 4:
                    years.add(int(token))
                    break
        return years

    # ------------------------------------------------------------------
    # cache helpers
    # ------------------------------------------------------------------

    def _trim_cache(self):
        if len(self._pressure_cache) > self.max_cached:
            for key in list(self._pressure_cache.keys())[: len(self._pressure_cache) - self.max_cached]:
                self._pressure_cache.pop(key, None)

    def _find_pressure_file(self, var_dir: Path, year: int, month: int) -> Optional[Path]:
        for path in _list_files(var_dir):
            stem = path.stem
            tag = f"{year}_{month:02d}"
            if tag in stem:
                return path
        return None

    def _find_t2m_file(self, year: int) -> Optional[Path]:
        for path in _list_files(self.t2m_dir):
            stem = path.stem
            if str(year) in stem:
                return path
        return None

    # ------------------------------------------------------------------
    # chunk loaders
    # ------------------------------------------------------------------

    def _load_pressure_month(self, year: int, month: int):
        key = (year, month)
        with self._lock:
            if key in self._pressure_cache:
                return self._pressure_cache[key]
            t_path = self._find_pressure_file(self.temp_dir, year, month)
            r_path = self._find_pressure_file(self.rh_dir, year, month)
            if t_path is None or r_path is None:
                self._pressure_cache[key] = None
                return None

            try:
                ds_t = safe_open_dataset(t_path)
                ds_r = safe_open_dataset(r_path)
            except Exception as exc:
                if self.verbose:
                    print(f"[temperature] failed to open {t_path} / {r_path}: {exc}")
                self._pressure_cache[key] = None
                return None

            try:
                temp = ds_t["t"].values.astype(np.float32)         # (T, P, lat, lon)
                rh = ds_r["r"].values.astype(np.float32)
                pres = ds_t["pressure_level"].values.astype(np.float64)
                lats = ds_t["latitude"].values.astype(np.float64)
                lons = ds_t["longitude"].values.astype(np.float64)
                times = ds_t["valid_time"].values
            finally:
                ds_t.close()
                ds_r.close()

            heights = np.asarray(pressure_to_height(pres), dtype=np.float64)
            order = np.argsort(heights)               # ensure ascending heights
            heights = heights[order]
            temp = temp[:, order, :, :]
            rh = rh[:, order, :, :]

            chunk = {
                "temp": temp,
                "rh": rh,
                "heights": heights.astype(np.float32),
                "pressures": pres.astype(np.float32),
                "lats": lats,
                "lons": lons,
                "times": pd.DatetimeIndex(times),
            }
            self._pressure_cache[key] = chunk
            self._trim_cache()
            if self.verbose:
                print(f"[temperature] loaded pressure {year}-{month:02d} "
                      f"shape={temp.shape}")
            return chunk

    def _load_t2m_year(self, year: int):
        with self._lock:
            if year in self._t2m_cache:
                return self._t2m_cache[year]
            path = self._find_t2m_file(year)
            if path is None:
                self._t2m_cache[year] = None
                return None
            try:
                ds = safe_open_dataset(path)
            except Exception as exc:
                if self.verbose:
                    print(f"[temperature] failed to open {path}: {exc}")
                self._t2m_cache[year] = None
                return None
            try:
                t2m = ds["t2m"].values.astype(np.float32)
                lats = ds["latitude"].values.astype(np.float64)
                lons = ds["longitude"].values.astype(np.float64)
                times = ds["valid_time"].values
            finally:
                ds.close()
            chunk = {
                "t2m": t2m,
                "lats": lats,
                "lons": lons,
                "times": pd.DatetimeIndex(times),
            }
            self._t2m_cache[year] = chunk
            if self.verbose:
                print(f"[temperature] loaded t2m {year} shape={t2m.shape}")
            return chunk

    # ------------------------------------------------------------------
    # interpolation primitives
    # ------------------------------------------------------------------

    @staticmethod
    def _bilinear_weights(coords: np.ndarray, target: float):
        """
        Return (i0, i1, w) so that v(target) ≈ v[i0] * (1 - w) + v[i1] * w
        for a strictly monotonic 1-D coordinate array.
        """
        if coords.size == 1:
            return 0, 0, 0.0
        ascending = coords[-1] >= coords[0]
        if ascending:
            idx = int(np.searchsorted(coords, target))
        else:
            idx = int(np.searchsorted(-coords, -target))
        idx = max(1, min(coords.size - 1, idx))
        i0, i1 = idx - 1, idx
        denom = float(coords[i1] - coords[i0])
        if denom == 0:
            w = 0.0
        else:
            w = (target - float(coords[i0])) / denom
        w = max(0.0, min(1.0, w))
        return i0, i1, w

    def _bilinear_2d(self, slab: np.ndarray, lats: np.ndarray, lons: np.ndarray,
                     lat: float, lon: float) -> float:
        i0, i1, wi = self._bilinear_weights(lats, lat)
        j0, j1, wj = self._bilinear_weights(lons, lon)
        v = (
            slab[i0, j0] * (1 - wi) * (1 - wj)
            + slab[i1, j0] * wi * (1 - wj)
            + slab[i0, j1] * (1 - wi) * wj
            + slab[i1, j1] * wi * wj
        )
        return float(v)

    @staticmethod
    def _interp_to_heights(profile: np.ndarray, src_heights: np.ndarray,
                           tgt_heights: np.ndarray) -> np.ndarray:
        """Vertical linear interpolation, with edge-extrapolation."""
        return np.interp(tgt_heights, src_heights, profile,
                         left=profile[0], right=profile[-1]).astype(np.float32)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def get_profile(self, dt: datetime, lat: float, lon: float):
        """
        Return (temp_profile, rh_profile) on the wind heights for one timestamp.
        Profile shape: (n_wind_heights,) each.
        Returns (None, None) if data is missing.
        """
        chunk = self._load_pressure_month(dt.year, dt.month)
        if chunk is None:
            return None, None
        ts = pd.Timestamp(dt)
        idx = chunk["times"].get_indexer([ts], method="nearest")[0]
        if idx < 0:
            return None, None
        # Spatial slice for each pressure level: (n_levels,)
        n_lev = chunk["temp"].shape[1]
        temp_col = np.empty(n_lev, dtype=np.float32)
        rh_col = np.empty(n_lev, dtype=np.float32)
        for k in range(n_lev):
            temp_col[k] = self._bilinear_2d(
                chunk["temp"][idx, k], chunk["lats"], chunk["lons"], lat, lon,
            )
            rh_col[k] = self._bilinear_2d(
                chunk["rh"][idx, k], chunk["lats"], chunk["lons"], lat, lon,
            )

        temp_h = self._interp_to_heights(temp_col, chunk["heights"], self.wind_heights)
        rh_h = self._interp_to_heights(rh_col, chunk["heights"], self.wind_heights)
        # ERA5 humidity is in % (0–100); clip to a sane range
        rh_h = np.clip(rh_h, 0.0, 100.0)
        return temp_h, rh_h

    def get_t2m(self, dt: datetime, lat: float, lon: float):
        chunk = self._load_t2m_year(dt.year)
        if chunk is None:
            return None
        ts = pd.Timestamp(dt)
        idx = chunk["times"].get_indexer([ts], method="nearest")[0]
        if idx < 0:
            return None
        return self._bilinear_2d(chunk["t2m"][idx], chunk["lats"], chunk["lons"], lat, lon)

    def get_window(self, times, lat: float, lon: float):
        """
        Bulk fetch for a list of timestamps.

        Returns:
            hist_trh:  (T, H, 2)   temperature(K) and humidity(%) on wind heights
            hist_t2m:  (T, 1)      surface temperature (K)
            or (None, None) when any timestamp cannot be resolved.
        """
        n_h = len(self.wind_heights)
        out_trh = np.empty((len(times), n_h, 2), dtype=np.float32)
        out_t2m = np.empty((len(times), 1), dtype=np.float32)
        for ti, dt in enumerate(times):
            temp, rh = self.get_profile(dt, lat, lon)
            t2m = self.get_t2m(dt, lat, lon)
            if temp is None or rh is None or t2m is None:
                return None, None
            if not np.isfinite(temp).all() or not np.isfinite(rh).all() or not np.isfinite(t2m):
                return None, None
            out_trh[ti, :, 0] = temp
            out_trh[ti, :, 1] = rh
            out_t2m[ti, 0] = t2m
        return out_trh, out_t2m
