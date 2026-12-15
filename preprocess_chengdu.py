"""
Preprocess Chengdu gridded wind data into per-grid-point HDF5 shards
that match the existing :class:`PreprocessedWindProfileDataset` schema.

Each output file is named ``chengdu_<YYYYMMDDHHMM>_<YYYYMMDDHHMM>_3600s_preprocessed.h5``
so the same date-range based train/test split logic in
``preprocessed_dataset.py`` keeps working.

Stored datasets per shard:

    hist_uv     (N, T_in,  H, 2)   wind components / 20.0
    target_uv   (N, T_out, H, 2)
    hist_trh    (N, T_in,  H, 2)   [(t-273.15)/30, rh/100]
    hist_t2m    (N, T_in,  1)
    lcz         (N,)                int — class index at exact (lat, lon)
    lcz_patch   (N, 3, 3)           int — surrounding patch (always written)
    station_lat / station_lon (N,)  float
    target_heights (H,)             float — physical heights (m)
    source      attr                "chengdu"
    grid_sn / grid_we (N,)          int — grid indices

Run with::

    python preprocess_chengdu.py \
        --chengdu-root D:/multi_model \
        --years 2020 2023 \
        --temperature-root D:/multi_model/temperature \
        --lcz-tif D:/multi_model/LCZ_data/lcz_probability_v3.tif \
        --output-dir D:/multi_model/preprocessed_chengdu \
        --grid-stride 18

`grid_stride` decides how many grid cells are skipped between points; with
a 237×253 grid, stride=18 produces ≈14×15 ≈ 210 points per year and is a
reasonable starting point for a single GPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import h5py
import numpy as np
from tqdm import tqdm

from chengdu_dataset import (
    DEFAULT_LEVELS,
    LEVEL_HEIGHT_M,
    list_hour_files,
    load_chengdu_latlon,
    load_grid_array,
)
from temperature_loader import TemperatureLoader
from utils import parse_datetime_from_filename, read_lcz_patch, read_lcz_value


CHUNK_DTYPE = np.float32
WIND_SCALE = 20.0


def _format_dt(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M")


def _load_month_wind(
    year_root: Path,
    year: int,
    month: int,
    levels: List[str],
    n_workers: int = 1,
    io_mode: str = "sequential",
    executor: Optional[Executor] = None,
) -> Tuple[np.ndarray, List[datetime]]:
    """
    Build (n_hours, H, 237, 253, 2) [u, v] array for ONE month.

    Memory peak is bounded by one month (~720 h) × H × 237 × 253 × 2 × 4 byte
    ≈ 2 GB for H=6. The intermediate ``wsp / wdr`` are released as soon as
    ``u, v`` are computed.

    Pass an external ``executor`` (e.g. a long-lived ``ProcessPoolExecutor``)
    to amortise process-startup cost across all 6 levels × 2 vars in this
    month.
    """
    times_ref: Optional[List[datetime]] = None
    u_list = []
    v_list = []
    for lvl in levels:
        wsp, t_w = load_grid_array(
            year_root, lvl, "wsp", month=month,
            n_workers=n_workers, io_mode=io_mode, executor=executor,
            desc=f"{year}-{month:02d} {lvl} wsp",
        )
        wdr, t_d = load_grid_array(
            year_root, lvl, "wdr", month=month,
            n_workers=n_workers, io_mode=io_mode, executor=executor,
            desc=f"{year}-{month:02d} {lvl} wdr",
        )
        n = min(len(t_w), len(t_d))
        wsp, wdr = wsp[:n], wdr[:n]
        t_w = t_w[:n]
        if times_ref is None:
            times_ref = t_w
        else:
            n2 = min(len(times_ref), n)
            times_ref = times_ref[:n2]
            wsp = wsp[:n2]
            wdr = wdr[:n2]
            for i in range(len(u_list)):
                u_list[i] = u_list[i][:n2]
                v_list[i] = v_list[i][:n2]
        theta = np.deg2rad(wdr)
        u_list.append((wsp * np.cos(theta)).astype(np.float32))
        v_list.append((wsp * np.sin(theta)).astype(np.float32))
        del wsp, wdr, theta

    if not u_list:
        return np.empty((0, len(levels), 1, 1, 2), dtype=np.float32), []

    n_h = min(arr.shape[0] for arr in u_list)
    u_arr = np.stack([a[:n_h] for a in u_list], axis=1)   # (n_h, H, 237, 253)
    v_arr = np.stack([a[:n_h] for a in v_list], axis=1)
    times_ref = times_ref[:n_h]
    out = np.stack([u_arr, v_arr], axis=-1)
    del u_arr, v_arr, u_list, v_list
    return out, times_ref


def _build_windows(times: List[datetime], tin: int, tout: int, sample_step: int):
    """Return list of (start_idx, end_idx) for valid sliding windows where the
    timestamps are exactly hourly-contiguous (no gaps within the window)."""
    seq = tin + tout
    out = []
    if len(times) < seq:
        return out
    for s in range(0, len(times) - seq + 1, sample_step):
        ok = True
        for k in range(1, seq):
            if (times[s + k] - times[s + k - 1]) != timedelta(hours=1):
                ok = False
                break
        if ok:
            out.append(s)
    return out


def _split_buckets(year: int, n_windows: int, train_ratio: float):
    """Train/test split by chronological cutoff inside one year."""
    cut = int(n_windows * train_ratio)
    return cut


def _write_shard(
    out_path: Path,
    samples: dict,
    target_heights: np.ndarray,
):
    n = samples["hist_uv"].shape[0]
    if n == 0:
        return
    with h5py.File(out_path, "w") as f:
        f.attrs["source"] = "chengdu"
        f.create_dataset("hist_uv", data=samples["hist_uv"], compression="lzf")
        f.create_dataset("target_uv", data=samples["target_uv"], compression="lzf")
        f.create_dataset("hist_trh", data=samples["hist_trh"], compression="lzf")
        f.create_dataset("hist_t2m", data=samples["hist_t2m"], compression="lzf")
        f.create_dataset("lcz", data=samples["lcz"].astype(np.int32))
        f.create_dataset("lcz_patch", data=samples["lcz_patch"].astype(np.int32))
        f.create_dataset("station_lat", data=samples["lat"].astype(np.float32))
        f.create_dataset("station_lon", data=samples["lon"].astype(np.float32))
        f.create_dataset("grid_sn", data=samples["sn"].astype(np.int32))
        f.create_dataset("grid_we", data=samples["we"].astype(np.int32))
        f.create_dataset("target_heights", data=target_heights.astype(np.float32))


def preprocess_year(
    chengdu_root: Path,
    year: int,
    output_dir: Path,
    levels: List[str],
    tin: int,
    tout: int,
    sample_step: int,
    grid_stride: int,
    temperature: Optional[TemperatureLoader],
    lcz_tif_path: Optional[Path],
    train_ratio: float,
    samples_per_shard: int = 4096,
    n_workers: int = 1,
    io_mode: str = "sequential",
    months: Optional[List[int]] = None,
):
    """Stream-preprocess ONE year: process month-by-month to keep RAM bounded.

    Cross-month windows (those spanning a month boundary) are dropped; with
    seq_len = 12 h and ~720 h per month this loses < 2 % of samples.
    """
    year_root = chengdu_root / str(year)
    if not year_root.exists():
        print(f"[skip] year root missing: {year_root}")
        return

    xlat, xlon = load_chengdu_latlon(year_root)
    sn_total, we_total = xlat.shape
    target_heights = np.array([LEVEL_HEIGHT_M[k] for k in levels], dtype=np.float32)

    print(f"\n=== Preprocess year {year} (monthly streaming) ===")
    print(f"grid: {sn_total}x{we_total}, stride={grid_stride}, "
          f"levels={levels}, T={tin}+{tout}")
    grid_points: List[Tuple[int, int]] = []
    for sn in range(0, sn_total, grid_stride):
        for we in range(0, we_total, grid_stride):
            grid_points.append((sn, we))
    print(f"selected {len(grid_points)} grid points")

    # Pre-compute LCZ for every grid point so we don't hit the raster repeatedly
    lcz_cache: dict = {}
    if lcz_tif_path is not None:
        for sn, we in tqdm(grid_points, desc="LCZ lookup", unit="pt"):
            lat = float(xlat[sn, we])
            lon = float(xlon[sn, we])
            lcz_int = int(read_lcz_value(lcz_tif_path, lat, lon))
            patch = read_lcz_patch(lcz_tif_path, lat, lon, patch_size=3).astype(np.int32)
            lcz_cache[(sn, we)] = (lcz_int, patch)
    else:
        for sn, we in grid_points:
            lcz_cache[(sn, we)] = (0, np.zeros((3, 3), dtype=np.int32))

    output_dir.mkdir(parents=True, exist_ok=True)

    def make_shard_buffer():
        return {
            "hist_uv": [],
            "target_uv": [],
            "hist_trh": [],
            "hist_t2m": [],
            "lcz": [],
            "lcz_patch": [],
            "lat": [],
            "lon": [],
            "sn": [],
            "we": [],
        }

    train_buf = make_shard_buffer()
    test_buf = make_shard_buffer()
    train_first_dt = train_last_dt = None
    test_first_dt = test_last_dt = None
    train_shard_id = 0
    test_shard_id = 0

    seq = tin + tout
    target_months = list(months) if months else list(range(1, 13))

    # Decide a per-year cutoff time so the train/test split is purely
    # chronological even when we walk month-by-month
    cutoff_month = max(1, int(round(12 * train_ratio)))
    print(f"chronological split: months ≤ {cutoff_month-1:02d} → train, ≥ {cutoff_month:02d} → test")

    # Create ONE long-lived executor for the whole year so we don't pay
    # process-spawn cost on every (level, var) call.
    executor: Optional[Executor] = None
    if n_workers > 1 and io_mode != "sequential":
        if io_mode == "process":
            executor = ProcessPoolExecutor(max_workers=n_workers)
            print(f"  IO: ProcessPoolExecutor(max_workers={n_workers})  [safe: each worker has its own HDF5 instance]")
        elif io_mode == "thread":
            executor = ThreadPoolExecutor(max_workers=n_workers)
            print(f"  IO: ThreadPoolExecutor(max_workers={n_workers})  [WARNING: HDF5 may not be thread-safe — could segfault]")
        else:
            raise ValueError(f"Unknown io_mode: {io_mode}")
    else:
        print(f"  IO: sequential  [safe, slower; use --io-mode process --n-workers N for speed]")

    try:
        for month in target_months:
            try:
                uv_month, t_month = _load_month_wind(
                    year_root, year, month, levels,
                    n_workers=n_workers, io_mode=io_mode, executor=executor,
                )
            except FileNotFoundError as exc:
                print(f"[skip] {year}-{month:02d}: {exc}")
                continue
            if len(t_month) == 0:
                print(f"[skip] {year}-{month:02d}: empty")
                continue

            windows = _build_windows(list(t_month), tin, tout, sample_step)
            if not windows:
                del uv_month
                continue
            print(f"  {year}-{month:02d}: {len(t_month)} hours, {len(windows)} valid windows, "
                  f"uv_month={uv_month.shape}")

            is_train_month = month <= cutoff_month - 1

            m_pbar = tqdm(grid_points, desc=f"{year}-{month:02d} pts", unit="pt", leave=False)
            for sn, we in m_pbar:
                lat = float(xlat[sn, we])
                lon = float(xlon[sn, we])
                lcz_int, patch = lcz_cache[(sn, we)]

                for start in windows:
                    t_window = list(t_month[start : start + seq])
                    uv = uv_month[start : start + seq, :, sn, we, :]
                    if not np.isfinite(uv).all():
                        continue

                    if temperature is not None:
                        hist_trh, hist_t2m = temperature.get_window(t_window[:tin], lat, lon)
                        if hist_trh is None:
                            continue
                    else:
                        hist_trh = np.zeros((tin, len(levels), 2), dtype=np.float32)
                        hist_t2m = np.zeros((tin, 1), dtype=np.float32)

                    hist_uv = (uv[:tin] / WIND_SCALE).astype(np.float32)
                    target_uv = (uv[tin:] / WIND_SCALE).astype(np.float32)

                    hist_trh = hist_trh.astype(np.float32)
                    hist_trh[..., 0] = (hist_trh[..., 0] - 273.15) / 30.0
                    hist_trh[..., 1] = hist_trh[..., 1] / 100.0
                    hist_t2m = (hist_t2m.astype(np.float32) - 273.15) / 30.0

                    buf = train_buf if is_train_month else test_buf
                    buf["hist_uv"].append(hist_uv)
                    buf["target_uv"].append(target_uv)
                    buf["hist_trh"].append(hist_trh)
                    buf["hist_t2m"].append(hist_t2m)
                    buf["lcz"].append(lcz_int)
                    buf["lcz_patch"].append(patch)
                    buf["lat"].append(lat)
                    buf["lon"].append(lon)
                    buf["sn"].append(sn)
                    buf["we"].append(we)

                    window_first = t_window[0]
                    window_last = t_window[-1]
                    if is_train_month:
                        if train_first_dt is None or window_first < train_first_dt:
                            train_first_dt = window_first
                        if train_last_dt is None or window_last > train_last_dt:
                            train_last_dt = window_last
                    else:
                        if test_first_dt is None or window_first < test_first_dt:
                            test_first_dt = window_first
                        if test_last_dt is None or window_last > test_last_dt:
                            test_last_dt = window_last

                    if len(train_buf["hist_uv"]) >= samples_per_shard and train_first_dt is not None:
                        _flush_shard(
                            output_dir, train_buf, year, train_shard_id,
                            train_first_dt, train_last_dt, "train", target_heights,
                        )
                        train_shard_id += 1
                        train_buf = make_shard_buffer()
                        train_first_dt = train_last_dt = None
                    if len(test_buf["hist_uv"]) >= samples_per_shard and test_first_dt is not None:
                        _flush_shard(
                            output_dir, test_buf, year, test_shard_id,
                            test_first_dt, test_last_dt, "test", target_heights,
                        )
                        test_shard_id += 1
                        test_buf = make_shard_buffer()
                        test_first_dt = test_last_dt = None

                m_pbar.set_postfix({
                    "train": train_shard_id * samples_per_shard + len(train_buf["hist_uv"]),
                    "test": test_shard_id * samples_per_shard + len(test_buf["hist_uv"]),
                })

            del uv_month, t_month
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    if train_buf["hist_uv"]:
        _flush_shard(output_dir, train_buf, year, train_shard_id,
                     train_first_dt, train_last_dt, "train", target_heights)
    if test_buf["hist_uv"]:
        _flush_shard(output_dir, test_buf, year, test_shard_id,
                     test_first_dt, test_last_dt, "test", target_heights)

    print(f"=== Year {year} done ===")


def _flush_shard(
    output_dir: Path,
    buf: dict,
    year: int,
    shard_id: int,
    first_dt: datetime,
    last_dt: datetime,
    split: str,
    target_heights: np.ndarray,
):
    samples = {
        "hist_uv": np.stack(buf["hist_uv"], axis=0),
        "target_uv": np.stack(buf["target_uv"], axis=0),
        "hist_trh": np.stack(buf["hist_trh"], axis=0),
        "hist_t2m": np.stack(buf["hist_t2m"], axis=0),
        "lcz": np.asarray(buf["lcz"], dtype=np.int32),
        "lcz_patch": np.stack(buf["lcz_patch"], axis=0),
        "lat": np.asarray(buf["lat"], dtype=np.float32),
        "lon": np.asarray(buf["lon"], dtype=np.float32),
        "sn": np.asarray(buf["sn"], dtype=np.int32),
        "we": np.asarray(buf["we"], dtype=np.int32),
    }
    file_name = (
        f"chengdu_{year}_{split}_s{shard_id:04d}_"
        f"{_format_dt(first_dt)}_{_format_dt(last_dt)}"
        f"_3600s_preprocessed.h5"
    )
    out_path = output_dir / file_name
    _write_shard(out_path, samples, target_heights)
    print(f"  wrote {out_path.name}  N={samples['hist_uv'].shape[0]}")


def parse_args():
    ap = argparse.ArgumentParser(description="Preprocess Chengdu gridded wind data")
    ap.add_argument("--chengdu-root", default="D:/multi_model")
    ap.add_argument("--years", nargs="+", type=int, default=[2020, 2023])
    ap.add_argument("--temperature-root", default="D:/multi_model/temperature")
    ap.add_argument("--lcz-tif", default="D:/multi_model/LCZ_data/lcz_probability_v3.tif")
    ap.add_argument("--output-dir", default="D:/multi_model/preprocessed_chengdu")
    ap.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS)
    ap.add_argument("--tin", type=int, default=6)
    ap.add_argument("--tout", type=int, default=6)
    ap.add_argument("--sample-step", type=int, default=1)
    ap.add_argument("--grid-stride", type=int, default=18)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--samples-per-shard", type=int, default=4096)
    ap.add_argument("--n-workers", type=int, default=1,
                    help="Workers for parallel file reads. Set 1 for sequential (safest).")
    ap.add_argument("--io-mode", choices=["sequential", "process", "thread"], default="sequential",
                    help="sequential = single-threaded (safe, default); "
                         "process = ProcessPoolExecutor (safe, fast — recommended for parallel); "
                         "thread = ThreadPoolExecutor (FAST but may segfault — only enable if "
                         "your HDF5 build is thread-safe).")
    ap.add_argument("--months", nargs="*", type=int, default=None,
                    help="Optional list of months to preprocess (1-12). Default = all 12")
    return ap.parse_args()


def main():
    args = parse_args()

    levels = list(args.levels)
    target_heights = np.array([LEVEL_HEIGHT_M[k] for k in levels], dtype=np.float32)

    temperature_root = Path(args.temperature_root) if args.temperature_root else None
    if temperature_root is not None and temperature_root.exists():
        temperature = TemperatureLoader(temperature_root, target_heights, verbose=True)
    else:
        print("[warn] temperature root missing — guidance fields will be zero!")
        temperature = None

    lcz_tif_path = Path(args.lcz_tif)
    if not lcz_tif_path.exists():
        print(f"[warn] LCZ raster missing: {lcz_tif_path}")
        lcz_tif_path = None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for year in args.years:
        preprocess_year(
            chengdu_root=Path(args.chengdu_root),
            year=year,
            output_dir=output_dir,
            levels=levels,
            tin=args.tin,
            tout=args.tout,
            sample_step=args.sample_step,
            grid_stride=args.grid_stride,
            temperature=temperature,
            lcz_tif_path=lcz_tif_path,
            train_ratio=args.train_ratio,
            samples_per_shard=args.samples_per_shard,
            n_workers=args.n_workers,
            io_mode=args.io_mode,
            months=args.months,
        )


if __name__ == "__main__":
    main()
