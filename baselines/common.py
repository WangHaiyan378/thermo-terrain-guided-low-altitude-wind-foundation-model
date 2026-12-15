"""
对比 baseline 通用工具：数据适配 + 评估口径复用。

设计原则（与主模型公平对比）：
  * 所有 baseline 只用 **历史风速** (hist_uv)，不喂气象/地形（那是主模型的专属条件输入）。
  * 输入张量统一展平为 (B, L, C)，其中 L=tin、C=H*in_channels(=6*2=12)。
  * 输出 (B, pred, C) 再 reshape 回 (B, tout, H, 2)。
  * 数据已在预处理阶段除以 WIND_SCALE；评估时乘回 WIND_SCALE 用真实 m/s 计算指标。
  * 评估口径完全复用主仓库 evaluate.py（u/v/风速/风向 RMSE/MAE/ACC、分高度/分时效/
    分季节、风玫瑰、预测曲线），真实雷达数据复用 evaluate_realdata.py 的数据管线。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# 让 baselines/ 下脚本能 import 上层主仓库模块。
# 必须把主仓库目录放到最前，否则 `import evaluate` 会错误命中 baselines/evaluate.py。
_PARENT = str(Path(__file__).resolve().parent.parent)
if _PARENT in sys.path:
    sys.path.remove(_PARENT)
sys.path.insert(0, _PARENT)

from config import load_config                                   # noqa: E402
from preprocessed_dataset import build_dataset, create_collate_fn  # noqa: E402

WIND_SCALE = 20.0


# ───────────────────────── 形状工具 ─────────────────────────

def flatten_uv(uv: torch.Tensor) -> torch.Tensor:
    """(B, L, H, 2) → (B, L, H*2)。"""
    B, L, H, C = uv.shape
    return uv.reshape(B, L, H * C)


def unflatten_uv(x: torch.Tensor, H: int, in_ch: int = 2) -> torch.Tensor:
    """(B, P, H*2) → (B, P, H, 2)。"""
    B, P, _ = x.shape
    return x.reshape(B, P, H, in_ch)


# ───────────────────────── 数据接口 ─────────────────────────

def get_main_config(main_config_path: str):
    """加载主仓库 config（取 paths / data / model.tin,tout,height）。"""
    return load_config(main_config_path)


def build_series_loader(main_cfg, split: str, batch_size: int, num_workers: int = 4,
                        attach_month: bool = True, shuffle: bool = False,
                        distributed: bool = False):
    """构造只含 hist_uv/target_uv(+month) 的 DataLoader（无 LCZ/DEM）。"""
    dataset = build_dataset(
        paris_root=main_cfg.paths.paris_preprocessed_dir,
        chengdu_root=main_cfg.paths.chengdu_preprocessed_dir,
        split=split,
        sample_step=main_cfg.data.sample_step,
        load_lcz_patch=False,
        use_paris=main_cfg.data.use_paris,
        use_chengdu=main_cfg.data.use_chengdu,
        verbose=False,
        use_dem=False,
        attach_month=attach_month,
    )
    sampler = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(dataset, shuffle=shuffle)
    loader = DataLoader(
        dataset, batch_size=batch_size,
        shuffle=(shuffle and sampler is None), sampler=sampler,
        num_workers=num_workers, pin_memory=True, drop_last=False,
        collate_fn=create_collate_fn(load_lcz_patch=False, use_dem=False),
    )
    return loader, sampler


# ───────────────────────── 评估集口径（复用 evaluate.py） ─────────────────────────

def run_and_collect(model, loader, device, H: int, in_ch: int = 2, max_batches: int = -1,
                    show_progress: bool = True, desc: str = "推理"):
    """对 baseline 模型推理，返回 (pred, target, months) 真实单位 m/s 的 CPU 张量。

    模型签名统一为 model(x) → (B, pred, C)。进度条仅在主进程显示。
    """
    model.eval()
    preds, targets, months = [], [], []
    # 仅主进程显示进度条
    is_main = True
    try:
        import evaluate as _EV
        is_main = _EV.is_main_process()
    except Exception:
        pass
    iterator = enumerate(loader)
    if show_progress and is_main:
        try:
            from tqdm import tqdm
            total = max_batches if max_batches > 0 else len(loader)
            iterator = tqdm(iterator, total=total, desc=desc, ncols=100, leave=False)
        except Exception:
            pass
    with torch.no_grad():
        for i, batch in iterator:
            if batch is None:
                continue
            hist = batch["hist_uv"].to(device)          # (B,L,H,2) 归一化
            tgt = batch["target_uv"]                     # (B,P,H,2) 归一化 (cpu)
            x = flatten_uv(hist)                         # (B,L,C)
            y = model(x)                                 # (B,P,C)
            y = unflatten_uv(y, H, in_ch)                # (B,P,H,2)
            preds.append((y.cpu() * WIND_SCALE))
            targets.append(tgt * WIND_SCALE)
            m = batch.get("month")
            if m is not None:
                months.append(m)
            if max_batches > 0 and (i + 1) >= max_batches:
                break
    pred = torch.cat(preds, 0) if preds else torch.empty(0)
    target = torch.cat(targets, 0) if targets else torch.empty(0)
    mon = torch.cat(months, 0) if months else None
    return pred, target, mon


def evaluate_on_testset(model, main_cfg, device, output_dir: Path, batch_size: int,
                        num_workers: int = 4, dir_speed_threshold: float = 2.0,
                        make_plots: bool = True, curve_samples: int = 12,
                        max_batches: int = -1, distributed: bool = False):
    """在主仓库评估集上评估，并用 evaluate.py 同款保存全部指标 / 图。

    distributed=True 时各 rank 推理自己分片，结果 gather 到主进程后统一计算/保存。
    """
    import evaluate as EV
    H = main_cfg.model.height
    in_ch = main_cfg.model.in_channels
    loader, _ = build_series_loader(main_cfg, split="test", batch_size=batch_size,
                                    num_workers=num_workers, attach_month=True,
                                    shuffle=False, distributed=distributed)
    # 各 rank 推理（真实单位 m/s）
    pred, target, months = run_and_collect(model, loader, device, H, in_ch, max_batches,
                                           desc="评估集推理")
    # 汇总到主进程
    if distributed:
        pred = EV._gather_to_main(pred)
        target = EV._gather_to_main(target)
        months = EV._gather_to_main(months)
        if not EV.is_main_process():
            return None

    results = EV.compute_results(pred, target, months,
                                 dir_speed_threshold=dir_speed_threshold)
    height_labels = (EV.read_target_heights(main_cfg.paths.chengdu_preprocessed_dir)
                     or EV.read_target_heights(main_cfg.paths.paris_preprocessed_dir))
    print(EV.format_metrics(results, height_labels))

    output_dir.mkdir(parents=True, exist_ok=True)
    EV.save_csv_by_height(results, height_labels, output_dir / "metrics_by_height.csv")
    EV.save_csv_by_time(results, output_dir / "metrics_by_timestep.csv")
    EV.save_csv_full_grid(results, height_labels, output_dir / "metrics_full_grid.csv")
    EV.save_csv_speed_dir_by_time(results, output_dir / "metrics_speed_dir_by_timestep.csv")
    EV.save_csv_speed_dir_by_height(results, height_labels,
                                    output_dir / "metrics_speed_dir_by_height.csv")
    EV.save_csv_by_season(results, output_dir / "metrics_by_season.csv")
    if make_plots:
        EV.save_wind_roses(pred, target, output_dir, months=months, max_points=8000)
        # 曲线图：主进程单独用非分布式 loader 取少量样本绘制
        curve_loader, _ = build_series_loader(
            main_cfg, split="test", batch_size=batch_size, num_workers=num_workers,
            attach_month=False, shuffle=False, distributed=False)
        _save_baseline_curves(model, curve_loader, device, output_dir, H, in_ch,
                              tin=main_cfg.model.tin, tout=main_cfg.model.tout,
                              n_samples=curve_samples, heights=height_labels)
    return results


def _save_baseline_curves(model, loader, device, output_dir, H, in_ch, tin, tout,
                          n_samples, heights):
    """复用 evaluate._plot_curves 为每个高度层画 历史+预测+真实 三线图。"""
    import evaluate as EV
    model.eval()
    hist_l, pred_l, true_l = [], [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            hist = batch["hist_uv"].to(device)
            x = flatten_uv(hist)
            y = unflatten_uv(model(x), H, in_ch).cpu()
            h = batch["hist_uv"] * WIND_SCALE
            pr = y * WIND_SCALE
            tg = batch["target_uv"] * WIND_SCALE
            hist_l.append(torch.sqrt(h[..., 0] ** 2 + h[..., 1] ** 2 + 1e-8))
            pred_l.append(torch.sqrt(pr[..., 0] ** 2 + pr[..., 1] ** 2 + 1e-8))
            true_l.append(torch.sqrt(tg[..., 0] ** 2 + tg[..., 1] ** 2 + 1e-8))
            if sum(t.shape[0] for t in hist_l) >= n_samples:
                break
    if not hist_l:
        return
    hist_all = torch.cat(hist_l)[:n_samples].numpy()
    pred_all = torch.cat(pred_l)[:n_samples].numpy()
    true_all = torch.cat(true_l)[:n_samples].numpy()
    for hh in range(hist_all.shape[-1]):
        label = (f"{int(heights[hh])}m" if heights is not None and hh < len(heights)
                 else f"h{hh}")
        EV._plot_curves(hist_all[:, :, hh], pred_all[:, :, hh], true_all[:, :, hh],
                        output_dir / f"prediction_curves_h{hh}_{label}.png",
                        tin, tout, label)


# ───────────────────────── 真实雷达数据口径（复用 evaluate_realdata.py） ─────────────────────────

def evaluate_on_realdata(model, device, real_dir: str, H: int, tin: int, tout: int,
                         in_ch: int, output_dir: Path, dir_speed_threshold: float = 2.0,
                         curve_samples: int = 6):
    """在真实雷达 xlsx 上评估（10min→逐小时→滑窗），输出与 evaluate_realdata 同口径。"""
    import glob
    import csv
    import evaluate_realdata as ER

    files = sorted(glob.glob(os.path.join(real_dir, "*.xlsx")))
    if not files:
        print(f"[realdata] 未找到 xlsx: {real_dir}")
        return None
    rows = []
    for f in files:
        rows += ER.read_xlsx_rows(f)
    rows.sort(key=lambda r: r["time"])
    hourly = ER.resample_hourly(rows)
    samples = ER.build_windows(hourly, tin, tout)
    if not samples:
        print("[realdata] 无可用连续窗口")
        return None

    B = len(samples)
    hist = np.zeros((B, tin, H, in_ch), np.float32)
    tgt = np.zeros((B, tout, H, in_ch), np.float32)
    for b, s in enumerate(samples):
        uv = s["uv"] / WIND_SCALE
        hist[b] = uv[:tin]
        tgt[b] = uv[tin:]
    hist_t = torch.from_numpy(hist).to(device)
    model.eval()
    with torch.no_grad():
        y = model(flatten_uv(hist_t))
        y = unflatten_uv(y, H, in_ch).cpu().numpy()
    pred = y * WIND_SCALE
    tgt_r = tgt * WIND_SCALE
    persist = np.repeat(hist[:, -1:] * WIND_SCALE, tout, axis=1)

    m_model = ER.compute_metrics(pred, tgt_r, dir_speed_threshold)
    m_persist = ER.compute_metrics(persist, tgt_r, dir_speed_threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    o = m_model["overall"]
    print(f"[realdata] 样本={B} | 整体风速RMSE={o['speed_rmse']:.3f} m/s "
          f"u_RMSE={o['u_rmse']:.3f} v_RMSE={o['v_rmse']:.3f} 风向RMSE={o['dir_rmse']:.1f}°")
    print(f"[realdata] 持续性基线 风速RMSE={m_persist['overall']['speed_rmse']:.3f} m/s")
    with open(output_dir / "realdata_by_timestep.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["step", "model_speed_RMSE", "model_dir_RMSE_deg", "n_valid_dir",
                    "model_u_RMSE", "model_v_RMSE", "persist_speed_RMSE"])
        for r, rp in zip(m_model["by_time"], m_persist["by_time"]):
            w.writerow([f"t+{r['step']}", f"{r['speed_rmse']:.4f}", f"{r['dir_rmse']:.4f}",
                        r["n_valid_dir"], f"{r['u_rmse']:.4f}", f"{r['v_rmse']:.4f}",
                        f"{rp['speed_rmse']:.4f}"])
    with open(output_dir / "realdata_by_height.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["height_m", "speed_RMSE", "u_RMSE", "v_RMSE", "u_ACC",
                    "dir_RMSE_deg", "n_valid_dir"])
        for r in m_model["by_height"]:
            w.writerow([r["height"], f"{r['speed_rmse']:.4f}", f"{r['u_rmse']:.4f}",
                        f"{r['v_rmse']:.4f}", f"{r['u_acc']:.4f}", f"{r['dir_rmse']:.4f}",
                        r["n_valid_dir"]])
    ER.plot_curves(hist * WIND_SCALE, pred, tgt_r, str(output_dir),
                   n_samples=curve_samples)
    return m_model
