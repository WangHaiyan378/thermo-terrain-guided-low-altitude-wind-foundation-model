import argparse
import csv
import gc
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import ModelConfig, apply_overrides, load_config
from dem_loader import DEMLoader
from model import ThermoTerrainWindModel
from preprocessed_dataset import build_dataset, create_collate_fn
from utils import get_device

WIND_SCALE = 20.0
VAR_NAMES = ["u", "v"]


# ──────────────────────── 分布式辅助 (多卡评估) ────────────────────────


def ddp_is_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if ddp_is_active() else 0


def get_world_size() -> int:
    return dist.get_world_size() if ddp_is_active() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed_eval(cfg):
    """torchrun 启动时初始化进程组；否则单进程。返回 (device, distributed)。"""
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return get_device(), False
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        backend = cfg.distributed.backend
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        backend = "gloo"
        device = torch.device("cpu")
    dist.init_process_group(backend=backend, init_method="env://")
    return device, True


def _gather_to_main(tensor):
    """把各 rank 的张量收集到 rank0 并拼接；非主进程返回 None。

    tensor 可为 None (例如缺少 month)。先在 CPU 上以 object 形式 gather，
    避免变长张量需要的尺寸对齐。
    """
    if not ddp_is_active():
        return tensor
    obj = None if tensor is None else tensor.cpu()
    gathered = [None] * get_world_size() if is_main_process() else None
    dist.gather_object(obj, gathered, dst=0)
    if not is_main_process():
        return None
    parts = [g for g in gathered if g is not None]
    if not parts:
        return None
    return torch.cat(parts, dim=0)


def _human_count(n: int) -> str:
    for unit, scale in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return str(n)


def load_model(checkpoint_path: Path, device: torch.device, fallback_model_cfg=None,
               verbose: bool = True):
    # 低内存加载：mmap=True 内存映射权重(不把整份 ckpt 读进 RAM)，map_location="cpu"
    # 避免反序列化阶段占显存。大模型(1.2B)多卡评估时这能把 CPU RAM 峰值从"整份"降到接近 0，
    # 是修复评估期 SIGKILL(-9，主机/容器内存 OOM)的关键。
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu",
                                weights_only=False, mmap=True)
    except TypeError:
        # 兼容老版本 torch (无 mmap 参数)
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu",
                                weights_only=False)
    model_config = checkpoint.get("model_config", fallback_model_cfg or ModelConfig())
    epoch = checkpoint.get("epoch", "?")   # 先取出元信息，再释放 checkpoint
    model = ThermoTerrainWindModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    # 立刻释放 CPU 上的 checkpoint 副本，避免与权重同时驻留
    del checkpoint
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"加载 checkpoint (epoch {epoch})  LCZ={getattr(model_config, 'lcz_mode', '?')} "
              f"DEM={getattr(model_config, 'use_dem', '?')}")
        print(f"  架构: fusion={getattr(model_config, 'num_fusion_layers', '?')}层, "
              f"encoder={getattr(model_config, 'num_encoder_layers', '?')}层, "
              f"output_head={getattr(model_config, 'num_output_head_layers', '?')}层, "
              f"d_model={getattr(model_config, 'd_model', '?')}, "
              f"nhead={getattr(model_config, 'nhead', '?')}")
        print(f"  参数量: {n_params:,}  ({_human_count(n_params)})")
    return model, model_config


def build_dataloader(cfg, split: str, model_config, distributed=False):
    load_patch = (getattr(model_config, "lcz_mode", "point") == "patch3x3")
    use_dem = getattr(model_config, "use_dem", False)
    dem_mode = getattr(model_config, "dem_mode", "point")
    dem_loader = (DEMLoader(cfg.paths.dem_tif_path,
                            patch_size=getattr(model_config, "dem_patch_size", 3))
                  if use_dem else None)
    dataset = build_dataset(
        paris_root=cfg.paths.paris_preprocessed_dir,
        chengdu_root=cfg.paths.chengdu_preprocessed_dir,
        split=split,
        sample_step=1,
        load_lcz_patch=load_patch,
        use_paris=cfg.eval.use_paris,
        use_chengdu=cfg.eval.use_chengdu,
        verbose=True,
        dem_loader=dem_loader,
        use_dem=use_dem,
        dem_mode=dem_mode,
        attach_month=True,
    )
    num_workers = getattr(cfg.eval, "num_workers", 0)
    extra = {}
    if num_workers > 0:
        # 评估只遍历一次：不要 persistent_workers (常驻 worker 持有 HDF5 句柄会导致退出时挂起)
        extra["prefetch_factor"] = getattr(cfg.eval, "prefetch_factor", 4)
    sampler = None
    if distributed:
        # 精确分片：rank r 取 r, r+W, r+2W, ... 每个样本恰好评估一次，无重复无丢弃
        sampler = list(range(get_rank(), len(dataset), get_world_size()))
    loader = DataLoader(
        dataset,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=cfg.eval.pin_memory,
        collate_fn=create_collate_fn(load_lcz_patch=load_patch, use_dem=use_dem,
                                     dem_mode=dem_mode),
        **extra,
    )
    return loader


def pearson_corr(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.reshape(-1).double()
    t = target.reshape(-1).double()
    p_anom = p - p.mean()
    t_anom = t - t.mean()
    num = (p_anom * t_anom).sum()
    den = torch.sqrt((p_anom ** 2).sum() * (t_anom ** 2).sum())
    if den < 1e-12:
        return 0.0
    return (num / den).item()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


def read_target_heights(preprocessed_root: Path):
    if not Path(preprocessed_root).exists():
        return None
    h5_files = sorted(Path(preprocessed_root).glob("*_preprocessed.h5"))
    if not h5_files:
        return None
    try:
        with h5py.File(h5_files[0], "r") as f:
            if "target_heights" in f:
                return f["target_heights"][:].tolist()
    except Exception:
        pass
    return None


# --------------- 风速 / 风向 工具 ---------------

SEASON_OF_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
SEASON_CN = {"Spring": "春", "Summer": "夏", "Autumn": "秋", "Winter": "冬"}


def wind_speed(uv):
    """uv: (..., 2) → 风速大小。"""
    return torch.sqrt(uv[..., 0] ** 2 + uv[..., 1] ** 2 + 1e-12)


def wind_dir_deg(uv):
    """uv: (..., 2) → 风向角 (度, [0,360))，与预处理 atan2(v,u) 约定一致。"""
    ang = torch.rad2deg(torch.atan2(uv[..., 1], uv[..., 0]))
    return torch.remainder(ang, 360.0)


def speed_rmse(pred_uv, target_uv):
    sp = wind_speed(pred_uv)
    st = wind_speed(target_uv)
    return torch.sqrt(torch.mean((sp - st) ** 2)).item()


def speed_mae(pred_uv, target_uv):
    return torch.mean(torch.abs(wind_speed(pred_uv) - wind_speed(target_uv))).item()


def direction_rmse(pred_uv, target_uv, speed_threshold):
    """风向 RMSE（度），过滤掉真值风速低于阈值的样本以避免低风速噪声。

    返回 (rmse_deg, n_valid)。圆周差值环绕到 [-180, 180]。
    """
    st = wind_speed(target_uv)
    mask = st > speed_threshold
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        return float("nan"), 0
    dp = wind_dir_deg(pred_uv)
    dt = wind_dir_deg(target_uv)
    diff = dp - dt
    diff = (diff + 180.0) % 360.0 - 180.0
    diff = diff[mask]
    return torch.sqrt(torch.mean(diff ** 2)).item(), n_valid


def _uv_block_metrics(pred, target):
    """对一块 (..,2) 计算 u/v/combined 的 rmse/mae/acc + 风速 rmse/mae。"""
    out = {
        "rmse": rmse(pred, target), "mae": mae(pred, target),
        "acc": pearson_corr(pred, target),
        "speed_rmse": speed_rmse(pred, target),
        "speed_mae": speed_mae(pred, target),
    }
    return out


def run_inference(model, loader, device, max_batches=-1, show_progress=True):
    """只做前向推理，返回 (pred, target, months) 三个 CPU 张量 (单位 m/s)。"""
    all_preds, all_targets, all_months = [], [], []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Evaluating", unit="batch") if show_progress else loader
        for batch_idx, batch in enumerate(pbar):
            if batch is None:
                continue
            month = batch.get("month")
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = model(
                hist_uv=batch["hist_uv"],
                hist_trh=batch["hist_trh"],
                hist_t2m=batch["hist_t2m"],
                lcz=batch.get("lcz"),
                lcz_patch=batch.get("lcz_patch"),
                dem_feat=batch.get("dem_feat"),
                dem_patch=batch.get("dem_patch"),
            )
            all_preds.append((pred * WIND_SCALE).cpu())
            all_targets.append((batch["target_uv"] * WIND_SCALE).cpu())
            if month is not None:
                all_months.append(month.cpu())

            if max_batches > 0 and (batch_idx + 1) >= max_batches:
                break

    pred = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
    target = torch.cat(all_targets, dim=0) if all_targets else torch.empty(0)
    months = torch.cat(all_months, dim=0) if all_months else None
    return pred, target, months


def compute_results(pred, target, months, dir_speed_threshold=2.0):
    """在(已拼接好的)完整 pred/target 上计算全部指标。"""
    N, T, H, C = pred.shape

    results = {"n_samples": N, "T": T, "H": H,
               "dir_speed_threshold": dir_speed_threshold}

    # ---- 原有：u/v 综合 / 分高度 / 分时效 / 全网格 (保持一致) ----
    results["overall"] = {"rmse": rmse(pred, target), "mae": mae(pred, target),
                          "acc": pearson_corr(pred, target)}
    for c, vn in enumerate(VAR_NAMES):
        results[f"overall_{vn}"] = {
            "rmse": rmse(pred[..., c], target[..., c]),
            "mae": mae(pred[..., c], target[..., c]),
            "acc": pearson_corr(pred[..., c], target[..., c])}

    results["by_height"] = {}
    for h in range(H):
        for c, vn in enumerate(VAR_NAMES):
            results["by_height"][(h, vn)] = {
                "rmse": rmse(pred[:, :, h, c], target[:, :, h, c]),
                "mae": mae(pred[:, :, h, c], target[:, :, h, c]),
                "acc": pearson_corr(pred[:, :, h, c], target[:, :, h, c])}

    results["by_time"] = {}
    for ts in range(T):
        for c, vn in enumerate(VAR_NAMES):
            results["by_time"][(ts, vn)] = {
                "rmse": rmse(pred[:, ts, :, c], target[:, ts, :, c]),
                "mae": mae(pred[:, ts, :, c], target[:, ts, :, c]),
                "acc": pearson_corr(pred[:, ts, :, c], target[:, ts, :, c])}

    results["full_grid"] = {}
    for h in range(H):
        for ts in range(T):
            for c, vn in enumerate(VAR_NAMES):
                results["full_grid"][(h, ts, vn)] = {
                    "rmse": rmse(pred[:, ts, h, c], target[:, ts, h, c]),
                    "mae": mae(pred[:, ts, h, c], target[:, ts, h, c]),
                    "acc": pearson_corr(pred[:, ts, h, c], target[:, ts, h, c])}

    # ---- 新增：风速 / 风向 分时效 ----
    results["spd_dir_by_time"] = {}
    for ts in range(T):
        p, t = pred[:, ts], target[:, ts]
        dir_rmse, n_valid = direction_rmse(p, t, dir_speed_threshold)
        results["spd_dir_by_time"][ts] = {
            "speed_rmse": speed_rmse(p, t), "speed_mae": speed_mae(p, t),
            "dir_rmse": dir_rmse, "n_valid_dir": n_valid}

    # ---- 新增：风速 / 风向 分高度 ----
    results["spd_dir_by_height"] = {}
    for h in range(H):
        p, t = pred[:, :, h], target[:, :, h]
        dir_rmse, n_valid = direction_rmse(p, t, dir_speed_threshold)
        results["spd_dir_by_height"][h] = {
            "speed_rmse": speed_rmse(p, t), "speed_mae": speed_mae(p, t),
            "dir_rmse": dir_rmse, "n_valid_dir": n_valid}

    # ---- 新增：风速 / 风向 综合 ----
    dir_rmse, n_valid = direction_rmse(pred, target, dir_speed_threshold)
    results["spd_dir_overall"] = {
        "speed_rmse": speed_rmse(pred, target), "speed_mae": speed_mae(pred, target),
        "dir_rmse": dir_rmse, "n_valid_dir": n_valid}

    # ---- 新增：分季节评估 ----
    results["by_season"] = {}
    if months is not None:
        seasons = np.array([SEASON_OF_MONTH.get(int(m), "Unknown") for m in months])
        for season in SEASON_ORDER:
            sel = np.where(seasons == season)[0]
            if len(sel) == 0:
                continue
            idx = torch.from_numpy(sel)
            p, t = pred[idx], target[idx]
            d_rmse, n_valid = direction_rmse(p, t, dir_speed_threshold)
            results["by_season"][season] = {
                "n_samples": int(len(sel)),
                "uv_rmse": rmse(p, t), "uv_mae": mae(p, t),
                "u_rmse": rmse(p[..., 0], t[..., 0]),
                "v_rmse": rmse(p[..., 1], t[..., 1]),
                "speed_rmse": speed_rmse(p, t), "speed_mae": speed_mae(p, t),
                "dir_rmse": d_rmse, "n_valid_dir": n_valid}

    return results


def evaluate_model(model, loader, device, max_batches=-1, dir_speed_threshold=2.0):
    """单进程评估：推理 + 计算指标 (保持向后兼容的接口)。"""
    pred, target, months = run_inference(model, loader, device, max_batches)
    results = compute_results(pred, target, months, dir_speed_threshold)
    return results, pred, target, months


# --------------- CSV output ---------------

def save_csv_by_height(results, height_labels, output_path: Path):
    H = results["H"]
    rows = []
    for h in range(H):
        label = height_labels[h] if height_labels else f"H{h}"
        u = results["by_height"][(h, "u")]
        v = results["by_height"][(h, "v")]
        rows.append({
            "height": label,
            "u_RMSE": f"{u['rmse']:.4f}",
            "u_MAE": f"{u['mae']:.4f}",
            "u_ACC": f"{u['acc']:.4f}",
            "v_RMSE": f"{v['rmse']:.4f}",
            "v_MAE": f"{v['mae']:.4f}",
            "v_ACC": f"{v['acc']:.4f}",
        })
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_csv_by_time(results, output_path: Path):
    T = results["T"]
    rows = []
    for ts in range(T):
        u = results["by_time"][(ts, "u")]
        v = results["by_time"][(ts, "v")]
        rows.append({
            "step": f"t+{ts + 1}",
            "u_RMSE": f"{u['rmse']:.4f}",
            "u_MAE": f"{u['mae']:.4f}",
            "u_ACC": f"{u['acc']:.4f}",
            "v_RMSE": f"{v['rmse']:.4f}",
            "v_MAE": f"{v['mae']:.4f}",
            "v_ACC": f"{v['acc']:.4f}",
        })
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_csv_full_grid(results, height_labels, output_path: Path):
    H, T = results["H"], results["T"]
    rows = []
    for h in range(H):
        label = height_labels[h] if height_labels else f"H{h}"
        for ts in range(T):
            for vn in VAR_NAMES:
                m = results["full_grid"][(h, ts, vn)]
                rows.append({
                    "height": label,
                    "step": f"t+{ts + 1}",
                    "variable": vn,
                    "RMSE": f"{m['rmse']:.4f}",
                    "MAE": f"{m['mae']:.4f}",
                    "ACC": f"{m['acc']:.4f}",
                })
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# --------------- 新增 CSV：风速/风向、季节 ---------------

def _write_rows(output_path: Path, rows):
    if not rows:
        return
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_csv_speed_dir_by_time(results, output_path: Path):
    rows = []
    for ts in range(results["T"]):
        m = results["spd_dir_by_time"][ts]
        rows.append({
            "step": f"t+{ts + 1}",
            "speed_RMSE": f"{m['speed_rmse']:.4f}",
            "speed_MAE": f"{m['speed_mae']:.4f}",
            "dir_RMSE_deg": f"{m['dir_rmse']:.4f}",
            "n_valid_dir": m["n_valid_dir"],
        })
    _write_rows(output_path, rows)


def save_csv_speed_dir_by_height(results, height_labels, output_path: Path):
    rows = []
    for h in range(results["H"]):
        label = f"{int(height_labels[h])}m" if height_labels else f"H{h}"
        m = results["spd_dir_by_height"][h]
        rows.append({
            "height": label,
            "speed_RMSE": f"{m['speed_rmse']:.4f}",
            "speed_MAE": f"{m['speed_mae']:.4f}",
            "dir_RMSE_deg": f"{m['dir_rmse']:.4f}",
            "n_valid_dir": m["n_valid_dir"],
        })
    _write_rows(output_path, rows)


def save_csv_by_season(results, output_path: Path):
    rows = []
    for season in SEASON_ORDER:
        if season not in results.get("by_season", {}):
            continue
        m = results["by_season"][season]
        rows.append({
            "season": f"{season}({SEASON_CN[season]})",
            "n_samples": m["n_samples"],
            "uv_RMSE": f"{m['uv_rmse']:.4f}",
            "u_RMSE": f"{m['u_rmse']:.4f}",
            "v_RMSE": f"{m['v_rmse']:.4f}",
            "speed_RMSE": f"{m['speed_rmse']:.4f}",
            "speed_MAE": f"{m['speed_mae']:.4f}",
            "dir_RMSE_deg": f"{m['dir_rmse']:.4f}",
            "n_valid_dir": m["n_valid_dir"],
        })
    _write_rows(output_path, rows)


# --------------- 风玫瑰图 ---------------

SPEED_BINS = [0, 2, 4, 6, 8, 10, float("inf")]
N_SECTORS = 16


def _plot_one_rose(ax, speed, direction_deg, title):
    import numpy as _np
    import matplotlib.pyplot as plt
    sector_w = 360.0 / N_SECTORS
    dir_idx = (((direction_deg + sector_w / 2) % 360) // sector_w).astype(int)
    dir_idx = _np.clip(dir_idx, 0, N_SECTORS - 1)
    theta = _np.deg2rad(_np.arange(0, 360, sector_w))
    bottoms = _np.zeros(N_SECTORS)
    n = max(1, len(speed))
    cmap = plt.cm.viridis(_np.linspace(0.15, 0.95, len(SPEED_BINS) - 1))
    for b in range(len(SPEED_BINS) - 1):
        lo, hi = SPEED_BINS[b], SPEED_BINS[b + 1]
        m = (speed >= lo) & (speed < hi)
        counts = _np.array([((dir_idx == s) & m).sum() for s in range(N_SECTORS)], float)
        freq = counts / n * 100.0
        label = f"{lo:.0f}-{'+' if hi == float('inf') else int(hi)} m/s"
        ax.bar(theta, freq, width=_np.deg2rad(sector_w) * 0.9, bottom=bottoms,
               color=cmap[b], edgecolor="white", linewidth=0.3, label=label)
        bottoms += freq
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title(title, fontsize=11, pad=12)
    ax.set_yticklabels([])


def save_wind_roses(pred, target, output_dir: Path, months=None, max_points=8000,
                    threshold=0.0):
    """绘制 预测 vs 实际 风玫瑰图 (整体 + 分季节)。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] matplotlib 不可用，跳过风玫瑰图: {exc}")
        return []

    def flat(uv):
        sp = wind_speed(uv).reshape(-1).numpy()
        dr = wind_dir_deg(uv).reshape(-1).numpy()
        return sp, dr

    def subsample(sp, dr):
        if len(sp) > max_points:
            idx = np.random.RandomState(0).choice(len(sp), max_points, replace=False)
            return sp[idx], dr[idx]
        return sp, dr

    saved = []
    # ---- 整体 ----
    sp_p, dr_p = subsample(*flat(pred))
    sp_t, dr_t = subsample(*flat(target))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={"projection": "polar"})
    _plot_one_rose(axes[0], sp_p, dr_p, "Predicted Wind Rose")
    _plot_one_rose(axes[1], sp_t, dr_t, "Observed Wind Rose")
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    fig.suptitle("Predicted vs Observed Wind Rose (all eval samples)", fontsize=13)
    fig.tight_layout()
    p = output_dir / "windrose_overall.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # ---- 分季节 ----
    if months is not None:
        seasons = np.array([SEASON_OF_MONTH.get(int(m), "Unknown") for m in months])
        present = [s for s in SEASON_ORDER if (seasons == s).any()]
        if present:
            fig, axes = plt.subplots(len(present), 2, figsize=(11, 5 * len(present)),
                                     subplot_kw={"projection": "polar"})
            if len(present) == 1:
                axes = axes.reshape(1, 2)
            for r, season in enumerate(present):
                sel = np.where(seasons == season)[0]
                idx = torch.from_numpy(sel)
                sp_p, dr_p = subsample(*flat(pred[idx]))
                sp_t, dr_t = subsample(*flat(target[idx]))
                _plot_one_rose(axes[r, 0], sp_p, dr_p, f"{season} - Predicted")
                _plot_one_rose(axes[r, 1], sp_t, dr_t, f"{season} - Observed")
            axes[0, 1].legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8)
            fig.suptitle("Seasonal Wind Rose: Predicted vs Observed", fontsize=13)
            fig.tight_layout()
            p = output_dir / "windrose_by_season.png"
            fig.savefig(p, dpi=130, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)
    return saved


def _plot_curves(hist_spd, pred_spd, true_spd, out_path, tin, tout, height_label):
    """hist/pred/true: (n_samples, *) numpy 风速。画历史+预测+真实三线对比图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = hist_spd.shape[0]
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows),
                             squeeze=False)
    x_hist = np.arange(-(tin - 1), 1)              # -(tin-1) .. 0
    x_fut = np.arange(0, tout + 1)                 # 0 .. tout (含锚点 t0 便于连线)
    for i in range(n):
        ax = axes[i // ncols][i % ncols]
        anchor = hist_spd[i, -1]
        ax.plot(x_hist, hist_spd[i], "-o", color="0.4", ms=3, lw=1.4, label="history")
        ax.plot(x_fut, np.concatenate([[anchor], true_spd[i]]),
                "-o", color="tab:blue", ms=3, lw=1.6, label="observed")
        ax.plot(x_fut, np.concatenate([[anchor], pred_spd[i]]),
                "--s", color="tab:red", ms=3, lw=1.6, label="predicted")
        ax.axvline(0, color="0.8", lw=0.8, ls=":")
        ax.set_title(f"sample #{i}", fontsize=9)
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8, loc="best")
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(f"Wind-speed: history + predicted vs observed  ({height_label})",
                 fontsize=13)
    fig.supxlabel("forecast hour (<=0: history, >0: future)")
    fig.supylabel("wind speed (m/s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def save_prediction_curves(model, loader, device, output_dir: Path, tin, tout,
                           n_samples=12, heights=None):
    """挑选若干样本，为 **每个高度层** 画 历史风速 + 预测 + 真实 三条曲线。

    每个高度层输出一张 PNG (prediction_curves_h{idx}_{label}.png)，
    便于逐层查看预测是否贴合真实趋势。
    """
    try:
        hist_l, pred_l, true_l = [], [], []      # 各元素: (B, T, H)
        for batch in loader:
            if batch is None:
                continue
            b = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            pred = model(hist_uv=b["hist_uv"], hist_trh=b["hist_trh"], hist_t2m=b["hist_t2m"],
                         lcz=b.get("lcz"), lcz_patch=b.get("lcz_patch"),
                         dem_feat=b.get("dem_feat"), dem_patch=b.get("dem_patch"))
            hist = batch["hist_uv"] * WIND_SCALE       # (B,Tin,H,2) cpu
            pr = pred.cpu() * WIND_SCALE               # (B,Tout,H,2)
            tg = batch["target_uv"] * WIND_SCALE
            hist_l.append(torch.sqrt(hist[..., 0] ** 2 + hist[..., 1] ** 2 + 1e-8))  # (B,Tin,H)
            pred_l.append(torch.sqrt(pr[..., 0] ** 2 + pr[..., 1] ** 2 + 1e-8))      # (B,Tout,H)
            true_l.append(torch.sqrt(tg[..., 0] ** 2 + tg[..., 1] ** 2 + 1e-8))
            if sum(x.shape[0] for x in hist_l) >= n_samples:
                break
        if not hist_l:
            return []
        hist_all = torch.cat(hist_l)[:n_samples].numpy()   # (N,Tin,H)
        pred_all = torch.cat(pred_l)[:n_samples].numpy()   # (N,Tout,H)
        true_all = torch.cat(true_l)[:n_samples].numpy()
        H = hist_all.shape[-1]
        saved = []
        for h in range(H):
            hlabel = (f"{int(heights[h])}m" if heights is not None and h < len(heights)
                      else f"h{h}")
            out_path = output_dir / f"prediction_curves_h{h}_{hlabel}.png"
            _plot_curves(hist_all[:, :, h], pred_all[:, :, h], true_all[:, :, h],
                         out_path, tin, tout, hlabel)
            saved.append(out_path)
        return saved
    except Exception as exc:
        print(f"[warn] 预测曲线图生成失败: {exc}")
        return []


# --------------- Terminal print ---------------

def format_metrics(results, height_labels=None):
    H, T = results["H"], results["T"]
    if height_labels is None or len(height_labels) != H:
        h_labels = [f"H{i}" for i in range(H)]
    else:
        h_labels = [f"{int(h)}m" for h in height_labels]

    ov = results["overall"]
    ou = results["overall_u"]
    ov_v = results["overall_v"]

    lines = [
        f"Evaluated on {results['n_samples']} samples  (unit: m/s)",
        "",
        "=" * 72,
        "Overall:",
        f"  Combined  RMSE={ov['rmse']:.4f}  MAE={ov['mae']:.4f}  ACC={ov['acc']:.4f}",
        f"  u-wind    RMSE={ou['rmse']:.4f}  MAE={ou['mae']:.4f}  ACC={ou['acc']:.4f}",
        f"  v-wind    RMSE={ov_v['rmse']:.4f}  MAE={ov_v['mae']:.4f}  ACC={ov_v['acc']:.4f}",
        "",
        "=" * 72,
        "By Height Layer (u / v):",
        f"  {'Height':>8s}  {'u_RMSE':>8s} {'u_ACC':>8s}  {'v_RMSE':>8s} {'v_ACC':>8s}",
        f"  {'-'*8}  {'-'*8} {'-'*8}  {'-'*8} {'-'*8}",
    ]
    for h in range(H):
        u = results["by_height"][(h, "u")]
        v = results["by_height"][(h, "v")]
        lines.append(
            f"  {h_labels[h]:>8s}  {u['rmse']:8.4f} {u['acc']:8.4f}  "
            f"{v['rmse']:8.4f} {v['acc']:8.4f}"
        )

    lines += [
        "",
        "=" * 72,
        "By Future Time Step (u / v):",
        f"  {'Step':>8s}  {'u_RMSE':>8s} {'u_ACC':>8s}  {'v_RMSE':>8s} {'v_ACC':>8s}",
        f"  {'-'*8}  {'-'*8} {'-'*8}  {'-'*8} {'-'*8}",
    ]
    for ts in range(T):
        u = results["by_time"][(ts, "u")]
        v = results["by_time"][(ts, "v")]
        lines.append(
            f"  {'t+' + str(ts + 1):>8s}  {u['rmse']:8.4f} {u['acc']:8.4f}  "
            f"{v['rmse']:8.4f} {v['acc']:8.4f}"
        )

    # ---- 新增：风速 / 风向 分时效 ----
    thr = results.get("dir_speed_threshold", 0.0)
    so = results.get("spd_dir_overall", {})
    lines += [
        "",
        "=" * 72,
        f"Wind Speed / Direction  (direction filtered: target speed > {thr:.1f} m/s)",
        f"  Overall   spd_RMSE={so.get('speed_rmse', float('nan')):.4f}  "
        f"spd_MAE={so.get('speed_mae', float('nan')):.4f}  "
        f"dir_RMSE={so.get('dir_rmse', float('nan')):.2f}°  "
        f"(n_valid={so.get('n_valid_dir', 0)})",
        "",
        "By Future Time Step (speed / direction):",
        f"  {'Step':>8s}  {'spd_RMSE':>9s} {'spd_MAE':>9s}  {'dir_RMSE°':>9s} {'n_dir':>9s}",
        f"  {'-'*8}  {'-'*9} {'-'*9}  {'-'*9} {'-'*9}",
    ]
    for ts in range(T):
        m = results["spd_dir_by_time"][ts]
        lines.append(
            f"  {'t+' + str(ts + 1):>8s}  {m['speed_rmse']:9.4f} {m['speed_mae']:9.4f}  "
            f"{m['dir_rmse']:9.2f} {m['n_valid_dir']:9d}"
        )

    lines += [
        "",
        "By Height Layer (speed / direction):",
        f"  {'Height':>8s}  {'spd_RMSE':>9s} {'spd_MAE':>9s}  {'dir_RMSE°':>9s} {'n_dir':>9s}",
        f"  {'-'*8}  {'-'*9} {'-'*9}  {'-'*9} {'-'*9}",
    ]
    for h in range(H):
        m = results["spd_dir_by_height"][h]
        lines.append(
            f"  {h_labels[h]:>8s}  {m['speed_rmse']:9.4f} {m['speed_mae']:9.4f}  "
            f"{m['dir_rmse']:9.2f} {m['n_valid_dir']:9d}"
        )

    # ---- 新增：分季节 ----
    if results.get("by_season"):
        lines += [
            "",
            "=" * 72,
            "By Season:",
            f"  {'Season':>10s}  {'N':>7s}  {'uv_RMSE':>8s}  {'spd_RMSE':>9s}  {'dir_RMSE°':>9s}",
            f"  {'-'*10}  {'-'*7}  {'-'*8}  {'-'*9}  {'-'*9}",
        ]
        for season in SEASON_ORDER:
            if season not in results["by_season"]:
                continue
            m = results["by_season"][season]
            tag = f"{season}({SEASON_CN[season]})"
            lines.append(
                f"  {tag:>10s}  {m['n_samples']:>7d}  {m['uv_rmse']:8.4f}  "
                f"{m['speed_rmse']:9.4f}  {m['dir_rmse']:9.2f}"
            )
    return "\n".join(lines)


# --------------- Main ---------------

def parse_args():
    parser = argparse.ArgumentParser(description="评估热力–地形条件化风速预测模型")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.override:
        cfg = apply_overrides(cfg, args.override)

    device, distributed = setup_distributed_eval(cfg)
    output_dir = cfg.paths.output_dir
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 72)
        print(f"设备: {device} | 分布式评估: {distributed} | world_size: {get_world_size()}")
    # 错峰加载：让各 rank 依次加载 checkpoint，避免 8 卡同时 torch.load 1.2B 权重
    # 造成 CPU RAM 峰值叠加而被 OOM 杀死(-9)。
    model = loaded_model_config = None
    if distributed:
        for r in range(get_world_size()):
            if get_rank() == r:
                model, loaded_model_config = load_model(
                    Path(args.checkpoint), device,
                    fallback_model_cfg=cfg.model, verbose=is_main_process())
            dist.barrier()
    else:
        model, loaded_model_config = load_model(Path(args.checkpoint), device,
                                                fallback_model_cfg=cfg.model,
                                                verbose=is_main_process())
    if is_main_process():
        print("=" * 72)

    height_labels = (
        read_target_heights(cfg.paths.chengdu_preprocessed_dir)
        or read_target_heights(cfg.paths.paris_preprocessed_dir)
    )

    loader = build_dataloader(cfg, split=args.split, model_config=loaded_model_config,
                              distributed=distributed)

    # 各 rank 只跑自己那份分片的前向推理
    pred, target, months = run_inference(
        model, loader, device, max_batches=cfg.eval.max_batches,
        show_progress=is_main_process())

    # 汇总到 rank0 (单卡时直接返回原张量)
    if distributed:
        pred = _gather_to_main(pred)
        target = _gather_to_main(target)
        months = _gather_to_main(months)

    if not is_main_process():
        dist.barrier()
        dist.destroy_process_group()
        return

    # ---- 以下只在 rank0 执行：计算指标 + 落盘 + 画图 ----
    results = compute_results(pred, target, months,
                              dir_speed_threshold=cfg.eval.dir_speed_threshold)

    print()
    print(format_metrics(results, height_labels))

    # ---- 原有 CSV (保持一致) ----
    save_csv_by_height(results, height_labels, output_dir / "metrics_by_height.csv")
    save_csv_by_time(results, output_dir / "metrics_by_timestep.csv")
    save_csv_full_grid(results, height_labels, output_dir / "metrics_full_grid.csv")
    # ---- 新增 CSV ----
    save_csv_speed_dir_by_time(results, output_dir / "metrics_speed_dir_by_timestep.csv")
    save_csv_speed_dir_by_height(results, height_labels,
                                 output_dir / "metrics_speed_dir_by_height.csv")
    save_csv_by_season(results, output_dir / "metrics_by_season.csv")

    print()
    print(f"CSV files saved to {output_dir}/")
    print(f"  metrics_by_height.csv            — u/v RMSE/MAE/ACC per height layer")
    print(f"  metrics_by_timestep.csv          — u/v RMSE/MAE/ACC per future step")
    print(f"  metrics_full_grid.csv            — u/v RMSE/MAE/ACC per (height × step × var)")
    print(f"  metrics_speed_dir_by_timestep.csv — 风速/风向 RMSE per future step")
    print(f"  metrics_speed_dir_by_height.csv   — 风速/风向 RMSE per height layer")
    print(f"  metrics_by_season.csv             — 分季节 u/v/风速/风向 RMSE")

    # ---- 风玫瑰图 ----
    if cfg.eval.make_plots:
        saved = save_wind_roses(pred, target, output_dir, months=months,
                                max_points=cfg.eval.windrose_max_points)
        for p in saved:
            print(f"  {p.name}  — 风玫瑰图 (预测 vs 实际)")

        # ---- 预测曲线图：历史 + 预测 + 真实 三线 (单独用非分布式小 loader 取样本) ----
        curve_loader = build_dataloader(cfg, split=args.split,
                                        model_config=loaded_model_config, distributed=False)
        curves = save_prediction_curves(
            model, curve_loader, device, output_dir,
            tin=getattr(loaded_model_config, "tin", 6),
            tout=getattr(loaded_model_config, "tout", 6),
            n_samples=cfg.eval.curve_samples, heights=height_labels)
        for cp in curves:
            print(f"  {cp.name}  — 预测曲线图 (history + predicted vs observed)")

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
