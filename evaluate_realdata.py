"""
真实雷达数据评估脚本 (real_data/*.xlsx)。

输入：``real_data/`` 下的 xlsx，每个文件为单站点一天的 10 分钟观测，含：
    time(Excel 序列号)、temperature(°C)、humidity(%)、latitude、longitude、
    WS_{10..300}_MEAN / WD_{10..300}_MEAN  (各 10m 一层)。

流程：
  1) 读取所有 xlsx 行，按时间排序、跨文件拼接；
  2) 10 分钟 → 逐小时重采样：每个整点小时内，先把各高度 (风速,风向) 转成 (u,v)
     再做小时平均（u=ws·cos(wd弧度), v=ws·sin(wd弧度)，与训练预处理一致）；
  3) 在连续小时时间轴上做滑动窗口：历史 tin 小时 + 未来 tout 小时；
  4) 选取模型的 6 个高度层 [10,80,100,160,220,300] m；
  5) 用指定 checkpoint（结构从 checkpoint 内读取）做预测；
  6) 反归一化后给出风速/风向/u/v 的 RMSE/MAE/ACC（按时效、按高度、整体），
     并与「持续性基线(persistence)」对比，输出曲线图。

注意：模型在成都域逐小时数据上训练；本数据站点经纬度≈北京，属域外(OOD)推断，
结果应结合此背景解读。
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import pathlib
from datetime import datetime, timedelta

import numpy as np
import torch

# 允许加载在 Windows 上保存的 checkpoint（内含 WindowsPath 对象）
pathlib.WindowsPath = pathlib.PosixPath  # type: ignore

from config import ModelConfig, load_config
from dem_loader import DEMLoader, DEM_FEAT_DIM
from model import ThermoTerrainWindModel
from utils import read_lcz_value, read_lcz_patch

# ── 与训练预处理保持一致的常量 ──
WIND_SCALE = 20.0
MODEL_HEIGHTS = [10.0, 80.0, 100.0, 160.0, 220.0, 300.0]   # config.level_heights_m
TEMP_OFFSET_C = 0.0       # real_data 温度已是摄氏度；训练里是 (K-273.15)/30
TEMP_SCALE = 30.0
HUMID_SCALE = 100.0
EXCEL_EPOCH = datetime(1899, 12, 30)


# ════════════════════════ 1. 读取 xlsx ════════════════════════

def _to_datetime(v):
    if isinstance(v, datetime):
        return v
    if isinstance(v, (int, float)):
        return EXCEL_EPOCH + timedelta(days=float(v))
    # 字符串数字
    try:
        return EXCEL_EPOCH + timedelta(days=float(v))
    except Exception:
        return None


def read_xlsx_rows(path):
    """返回 list[dict]，每行含 time/temp/humid/lat/lon 及各高度 ws,wd。"""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    it = ws.iter_rows(values_only=True)
    header = list(next(it))
    col = {name: i for i, name in enumerate(header)}

    def gi(name):
        return col.get(name, None)

    idx_time = gi("time")
    idx_t = gi("temperature")
    idx_h = gi("humidity")
    idx_lat = gi("latitude")
    idx_lon = gi("longitude")
    ws_idx = {h: gi(f"WS_{int(h)}_MEAN") for h in MODEL_HEIGHTS}
    wd_idx = {h: gi(f"WD_{int(h)}_MEAN") for h in MODEL_HEIGHTS}
    missing = [f"WS_{int(h)}_MEAN" for h in MODEL_HEIGHTS if ws_idx[h] is None] + \
              [f"WD_{int(h)}_MEAN" for h in MODEL_HEIGHTS if wd_idx[h] is None]
    if missing:
        raise ValueError(f"{path} 缺少所需列: {missing}")

    rows = []
    for r in it:
        if r is None or idx_time is None or r[idx_time] is None:
            continue
        dt = _to_datetime(r[idx_time])
        if dt is None:
            continue
        def fv(i):
            if i is None or r[i] is None:
                return np.nan
            try:
                return float(r[i])
            except Exception:
                return np.nan
        row = {
            "time": dt,
            "temp": fv(idx_t),
            "humid": fv(idx_h),
            "lat": fv(idx_lat),
            "lon": fv(idx_lon),
            "ws": np.array([fv(ws_idx[h]) for h in MODEL_HEIGHTS], dtype=np.float64),
            "wd": np.array([fv(wd_idx[h]) for h in MODEL_HEIGHTS], dtype=np.float64),
        }
        rows.append(row)
    wb.close()
    return rows


# ════════════════════════ 2. 10min → 逐小时 ════════════════════════

def resample_hourly(rows):
    """按整点小时聚合。返回按时间排序的小时记录列表。"""
    buckets = {}
    for row in rows:
        hour = row["time"].replace(minute=0, second=0, microsecond=0)
        buckets.setdefault(hour, []).append(row)

    hourly = []
    for hour in sorted(buckets):
        items = buckets[hour]
        H = len(MODEL_HEIGHTS)
        u_acc = np.zeros(H); v_acc = np.zeros(H); cnt = np.zeros(H)
        temps, humids, lats, lons = [], [], [], []
        for it in items:
            ws = it["ws"]; wd = it["wd"]
            theta = np.deg2rad(wd)
            u = ws * np.cos(theta)
            v = ws * np.sin(theta)
            valid = np.isfinite(u) & np.isfinite(v)
            u_acc[valid] += u[valid]; v_acc[valid] += v[valid]; cnt[valid] += 1
            if np.isfinite(it["temp"]): temps.append(it["temp"])
            if np.isfinite(it["humid"]): humids.append(it["humid"])
            if np.isfinite(it["lat"]): lats.append(it["lat"])
            if np.isfinite(it["lon"]): lons.append(it["lon"])
        if (cnt == 0).any():
            continue  # 该小时有高度层缺测，跳过
        u_mean = u_acc / cnt
        v_mean = v_acc / cnt
        hourly.append({
            "time": hour,
            "u": u_mean.astype(np.float32),    # (H,)
            "v": v_mean.astype(np.float32),
            "temp": float(np.mean(temps)) if temps else np.nan,
            "humid": float(np.mean(humids)) if humids else np.nan,
            "lat": float(np.mean(lats)) if lats else np.nan,
            "lon": float(np.mean(lons)) if lons else np.nan,
            "n_sub": int(cnt.min()),
        })
    return hourly


# ════════════════════════ 3. 滑动窗口构造样本 ════════════════════════

def build_windows(hourly, tin, tout):
    """在连续小时上滑窗。返回样本字典列表。"""
    win = tin + tout
    samples = []
    n = len(hourly)
    for i in range(n - win + 1):
        seg = hourly[i:i + win]
        # 必须严格连续 (每步相差 1 小时)
        ok = all((seg[j + 1]["time"] - seg[j]["time"]) == timedelta(hours=1)
                 for j in range(win - 1))
        if not ok:
            continue
        u = np.stack([s["u"] for s in seg], 0)   # (win,H)
        v = np.stack([s["v"] for s in seg], 0)
        uv = np.stack([u, v], -1)                # (win,H,2) 真实 m/s
        temp = np.array([s["temp"] for s in seg], dtype=np.float32)   # (win,)
        humid = np.array([s["humid"] for s in seg], dtype=np.float32)
        samples.append({
            "t0": seg[0]["time"],
            "uv": uv.astype(np.float32),
            "temp": temp, "humid": humid,
            "lat": seg[0]["lat"], "lon": seg[0]["lon"],
        })
    return samples


# ════════════════════════ 4. 张量化 (含气象/地形) ════════════════════════

def make_tensors(samples, tin, tout, model_cfg, lcz_tif, dem_tif):
    H = len(MODEL_HEIGHTS)
    B = len(samples)
    hist_uv = np.zeros((B, tin, H, 2), np.float32)
    target_uv = np.zeros((B, tout, H, 2), np.float32)
    hist_trh = np.zeros((B, tin, H, 2), np.float32)
    hist_t2m = np.zeros((B, tin, 1), np.float32)

    use_dem = getattr(model_cfg, "use_dem", False)
    dem_mode = getattr(model_cfg, "dem_mode", "point")
    dem_ps = getattr(model_cfg, "dem_patch_size", 3)
    lcz_patch_mode = getattr(model_cfg, "lcz_mode", "point") == "patch3x3"
    dem_loader = DEMLoader(dem_tif, patch_size=dem_ps, verbose=True) if use_dem else None

    lat0, lon0 = samples[0]["lat"], samples[0]["lon"]
    # 地形是静态的：按 (lat,lon) 计算一次再广播 (同一站点)
    terrain_cache = {}

    def terrain_for(lat, lon):
        key = (round(lat, 4), round(lon, 4))
        if key in terrain_cache:
            return terrain_cache[key]
        out = {}
        if lcz_patch_mode:
            patch = np.asarray(read_lcz_patch(lcz_tif, lat, lon, patch_size=3), np.int64)
            out["lcz_patch"] = patch
            out["lcz"] = int(patch[1, 1])
        else:
            out["lcz"] = int(read_lcz_value(lcz_tif, lat, lon))
        if use_dem:
            out["dem_feat"] = np.asarray(dem_loader.get_point_features(lat, lon), np.float32)
            if dem_mode == "patch3x3":
                out["dem_patch"] = np.asarray(dem_loader.get_patch(lat, lon), np.float32)
        terrain_cache[key] = out
        return out

    lcz_arr, lcz_patch_arr = [], []
    dem_feat_arr, dem_patch_arr = [], []
    for b, s in enumerate(samples):
        uv = s["uv"] / WIND_SCALE
        hist_uv[b] = uv[:tin]
        target_uv[b] = uv[tin:]               # 注意：target 这里也归一化；评估时×WIND_SCALE
        # 气象：单点地面温湿度广播到各高度层 (真实数据无逐层廓线)
        t_c = s["temp"][:tin] / TEMP_SCALE     # 已是摄氏度
        rh = s["humid"][:tin] / HUMID_SCALE
        t_c = np.nan_to_num(t_c); rh = np.nan_to_num(rh)
        hist_trh[b, :, :, 0] = t_c[:, None]
        hist_trh[b, :, :, 1] = rh[:, None]
        hist_t2m[b, :, 0] = t_c
        ter = terrain_for(s["lat"], s["lon"])
        lcz_arr.append(ter["lcz"])
        if lcz_patch_mode:
            lcz_patch_arr.append(ter["lcz_patch"])
        if use_dem:
            dem_feat_arr.append(ter["dem_feat"])
            if dem_mode == "patch3x3":
                dem_patch_arr.append(ter["dem_patch"])

    batch = {
        "hist_uv": torch.from_numpy(hist_uv),
        "target_uv": torch.from_numpy(target_uv),
        "hist_trh": torch.from_numpy(hist_trh),
        "hist_t2m": torch.from_numpy(hist_t2m),
        "lcz": torch.tensor(lcz_arr, dtype=torch.long),
    }
    if lcz_patch_mode:
        batch["lcz_patch"] = torch.from_numpy(np.stack(lcz_patch_arr)).long()
    if use_dem:
        batch["dem_feat"] = torch.from_numpy(np.stack(dem_feat_arr)).float()
        if dem_mode == "patch3x3":
            batch["dem_patch"] = torch.from_numpy(np.stack(dem_patch_arr)).float()
    if dem_loader is not None:
        dem_loader.close()
    return batch


# ════════════════════════ 5. 指标 (与 evaluate.py 同口径，单位 m/s / 度) ════════════════════════

def wind_speed(uv):  # (...,2)
    return np.sqrt(uv[..., 0] ** 2 + uv[..., 1] ** 2)


def wind_dir_deg(uv):
    return np.remainder(np.rad2deg(np.arctan2(uv[..., 1], uv[..., 0])), 360.0)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def acc(a, b):
    a = a.reshape(-1); b = b.reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    den = math.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


def dir_rmse(pred_uv, tgt_uv, thr):
    st = wind_speed(tgt_uv)
    mask = st > thr
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    diff = wind_dir_deg(pred_uv) - wind_dir_deg(tgt_uv)
    diff = (diff + 180.0) % 360.0 - 180.0
    return float(np.sqrt(np.mean(diff[mask] ** 2))), n


def speed_rmse(p, t):
    return rmse(wind_speed(p), wind_speed(t))


def compute_metrics(pred, tgt, dir_thr):
    """pred,tgt: (B,Tout,H,2) 真实单位 m/s。返回 dict。"""
    T, Hh = pred.shape[1], pred.shape[2]
    res = {"overall": {}, "by_time": [], "by_height": []}
    res["overall"] = {
        "speed_rmse": speed_rmse(pred, tgt),
        "u_rmse": rmse(pred[..., 0], tgt[..., 0]),
        "v_rmse": rmse(pred[..., 1], tgt[..., 1]),
        "u_acc": acc(pred[..., 0], tgt[..., 0]),
        "v_acc": acc(pred[..., 1], tgt[..., 1]),
        "dir_rmse": dir_rmse(pred, tgt, dir_thr)[0],
    }
    for ts in range(T):
        p, t = pred[:, ts], tgt[:, ts]
        dr, nv = dir_rmse(p, t, dir_thr)
        res["by_time"].append({
            "step": ts + 1,
            "speed_rmse": speed_rmse(p, t),
            "speed_mae": mae(wind_speed(p), wind_speed(t)),
            "u_rmse": rmse(p[..., 0], t[..., 0]),
            "v_rmse": rmse(p[..., 1], t[..., 1]),
            "dir_rmse": dr, "n_valid_dir": nv,
        })
    for h in range(Hh):
        p, t = pred[:, :, h], tgt[:, :, h]
        dr, nv = dir_rmse(p, t, dir_thr)
        res["by_height"].append({
            "height": int(MODEL_HEIGHTS[h]),
            "speed_rmse": speed_rmse(p, t),
            "u_rmse": rmse(p[..., 0], t[..., 0]),
            "v_rmse": rmse(p[..., 1], t[..., 1]),
            "u_acc": acc(p[..., 0], t[..., 0]),
            "dir_rmse": dr, "n_valid_dir": nv,
        })
    return res


# ════════════════════════ 6. 绘图 ════════════════════════

def plot_curves(hist_uv, pred_uv, tgt_uv, out_dir, n_samples=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    B, tin, H, _ = hist_uv.shape
    tout = pred_uv.shape[1]
    n = min(n_samples, B)
    sel = np.linspace(0, B - 1, n).astype(int)
    saved = []
    for si in sel:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
        axes = axes.ravel()
        for h in range(H):
            ax = axes[h]
            hs = wind_speed(hist_uv[si, :, h])
            ps = wind_speed(pred_uv[si, :, h])
            tsp = wind_speed(tgt_uv[si, :, h])
            x_hist = np.arange(-tin + 1, 1)
            x_fut = np.arange(1, tout + 1)
            ax.plot(x_hist, hs, "o-", color="#444", label="history")
            ax.plot(x_fut, tsp, "s-", color="#1f77b4", label="true")
            ax.plot(x_fut, ps, "^--", color="#d62728", label="pred")
            ax.axvline(0.5, color="gray", ls=":", lw=1)
            ax.set_title(f"{int(MODEL_HEIGHTS[h])} m")
            ax.set_ylabel("wind speed (m/s)")
            ax.grid(alpha=0.3)
            if h == 0:
                ax.legend(fontsize=8)
        fig.suptitle(f"sample #{si}  (history {tin}h + forecast {tout}h)")
        fig.tight_layout()
        p = os.path.join(out_dir, f"curve_sample_{si:03d}.png")
        fig.savefig(p, dpi=110); plt.close(fig)
        saved.append(p)
    return saved


# ════════════════════════ main ════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--real-dir", default="real_data")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="用于读取 LCZ/DEM 栅格路径 (当未显式指定 --lcz-tif/--dem-tif 时)")
    ap.add_argument("--lcz-tif", default=None, help="覆盖 config 中的 LCZ 栅格路径")
    ap.add_argument("--dem-tif", default=None, help="覆盖 config 中的 DEM 栅格路径")
    ap.add_argument("--output-dir", default="output_realdata")
    ap.add_argument("--dir-speed-threshold", type=float, default=2.0)
    ap.add_argument("--curve-samples", type=int, default=6)
    args = ap.parse_args()

    # LCZ/DEM 路径：优先用命令行，否则回退到 config 文件
    lcz_tif, dem_tif = args.lcz_tif, args.dem_tif
    if lcz_tif is None or dem_tif is None:
        try:
            cfg = load_config(args.config)
            if lcz_tif is None:
                lcz_tif = str(cfg.paths.lcz_tif_path)
            if dem_tif is None:
                dem_tif = str(cfg.paths.dem_tif_path)
        except Exception as e:
            print(f"[warn] 读取 config 失败 ({e})；请用 --lcz-tif/--dem-tif 显式指定栅格路径")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"设备: {device} | LCZ={lcz_tif} | DEM={dem_tif}")
    print(f"加载 checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", ModelConfig())
    tin = getattr(model_cfg, "tin", 6)
    tout = getattr(model_cfg, "tout", 6)
    model = ThermoTerrainWindModel(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  结构: enc={model_cfg.num_encoder_layers} fus={model_cfg.num_fusion_layers} "
          f"head={getattr(model_cfg,'output_head_mode','?')} d_model={model_cfg.d_model} "
          f"tin={tin} tout={tout} use_dem={getattr(model_cfg,'use_dem',False)} "
          f"lcz_mode={getattr(model_cfg,'lcz_mode','?')}")

    # 1) 读取所有 xlsx
    files = sorted(glob.glob(os.path.join(args.real_dir, "*.xlsx")))
    print(f"\n发现 {len(files)} 个文件: {[os.path.basename(f) for f in files]}")
    all_rows = []
    for f in files:
        rr = read_xlsx_rows(f)
        print(f"  {os.path.basename(f)}: {len(rr)} 行 (10min)")
        all_rows.extend(rr)
    all_rows.sort(key=lambda r: r["time"])

    # 2) 逐小时
    hourly = resample_hourly(all_rows)
    print(f"\n重采样为逐小时: {len(hourly)} 个小时记录")
    if hourly:
        print(f"  时间范围: {hourly[0]['time']} → {hourly[-1]['time']}")
        print(f"  站点经纬度: lat={hourly[0]['lat']:.4f}, lon={hourly[0]['lon']:.4f}")

    # 3) 滑窗
    samples = build_windows(hourly, tin, tout)
    print(f"滑动窗口样本数 (历史{tin}h+未来{tout}h): {len(samples)}")
    if not samples:
        print("！没有可用的连续窗口样本，退出。")
        return

    # 4) 张量化
    batch = make_tensors(samples, tin, tout, model_cfg, lcz_tif, dem_tif)
    batch = {k: v.to(device) for k, v in batch.items()}

    # 5) 推理
    with torch.no_grad():
        pred = model(
            hist_uv=batch["hist_uv"], hist_trh=batch["hist_trh"],
            hist_t2m=batch["hist_t2m"], lcz=batch.get("lcz"),
            lcz_patch=batch.get("lcz_patch"), dem_feat=batch.get("dem_feat"),
            dem_patch=batch.get("dem_patch"),
        )
    pred = pred.cpu().numpy() * WIND_SCALE          # (B,Tout,H,2) m/s
    tgt = batch["target_uv"].cpu().numpy() * WIND_SCALE
    hist = batch["hist_uv"].cpu().numpy() * WIND_SCALE

    # 持续性基线：未来各步 = 最后一个历史小时
    persist = np.repeat(hist[:, -1:, :, :], tout, axis=1)

    m_model = compute_metrics(pred, tgt, args.dir_speed_threshold)
    m_persist = compute_metrics(persist, tgt, args.dir_speed_threshold)

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 打印 ──
    def pline(name, mt):
        o = mt["overall"]
        print(f"  [{name}] 风速RMSE={o['speed_rmse']:.3f} m/s | u_RMSE={o['u_rmse']:.3f} "
              f"v_RMSE={o['v_rmse']:.3f} | u_ACC={o['u_acc']:.3f} v_ACC={o['v_acc']:.3f} "
              f"| 风向RMSE={o['dir_rmse']:.1f}°")

    print("\n" + "=" * 72)
    print(f"整体评估 ({len(samples)} 样本 × {tout} 步 × {len(MODEL_HEIGHTS)} 层)")
    pline("模型", m_model)
    pline("持续性基线", m_persist)

    print("\n按预测时效 (模型 风速RMSE / 风向RMSE / 持续性 风速RMSE):")
    print(f"  {'step':>5s} {'spd_RMSE':>9s} {'dir_RMSE':>9s} {'n_dir':>6s} {'persist_spd':>12s}")
    for r, rp in zip(m_model["by_time"], m_persist["by_time"]):
        print(f"  t+{r['step']:<3d} {r['speed_rmse']:9.3f} {r['dir_rmse']:9.1f} "
              f"{r['n_valid_dir']:6d} {rp['speed_rmse']:12.3f}")

    print("\n按高度层 (模型 风速RMSE / u_ACC / 风向RMSE):")
    print(f"  {'height':>7s} {'spd_RMSE':>9s} {'u_ACC':>7s} {'dir_RMSE':>9s}")
    for r in m_model["by_height"]:
        print(f"  {r['height']:>5d}m {r['speed_rmse']:9.3f} {r['u_acc']:7.3f} {r['dir_rmse']:9.1f}")

    # ── CSV ──
    with open(os.path.join(args.output_dir, "realdata_by_timestep.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["step", "model_speed_RMSE", "model_dir_RMSE_deg", "n_valid_dir",
                    "model_u_RMSE", "model_v_RMSE", "persist_speed_RMSE"])
        for r, rp in zip(m_model["by_time"], m_persist["by_time"]):
            w.writerow([f"t+{r['step']}", f"{r['speed_rmse']:.4f}", f"{r['dir_rmse']:.4f}",
                        r["n_valid_dir"], f"{r['u_rmse']:.4f}", f"{r['v_rmse']:.4f}",
                        f"{rp['speed_rmse']:.4f}"])
    with open(os.path.join(args.output_dir, "realdata_by_height.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["height_m", "speed_RMSE", "u_RMSE", "v_RMSE", "u_ACC",
                    "dir_RMSE_deg", "n_valid_dir"])
        for r in m_model["by_height"]:
            w.writerow([r["height"], f"{r['speed_rmse']:.4f}", f"{r['u_rmse']:.4f}",
                        f"{r['v_rmse']:.4f}", f"{r['u_acc']:.4f}", f"{r['dir_rmse']:.4f}",
                        r["n_valid_dir"]])

    # ── 曲线图 ──
    saved = plot_curves(hist, pred, tgt, args.output_dir, n_samples=args.curve_samples)
    print(f"\n输出目录: {args.output_dir}/")
    print("  realdata_by_timestep.csv / realdata_by_height.csv")
    for p in saved:
        print(f"  {os.path.basename(p)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
