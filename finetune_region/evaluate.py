"""跨区域微调评估：表格指标 + 逐高度曲线图 + 全高度合并图。

对指定区域的测试集（与训练同一 8:2 切分的后 20%）评估微调后 checkpoint：
  1) 表格：逐(高度, 时效, 变量 u/v) 的 RMSE/MAE/ACC，写 metrics_detailed.csv；
     并打印按高度/整体汇总；与 persistence 基线对比。
  2) 逐高度：history + predicted + observed 风速三线图（每层一张）。
  3) 全高度合并：单样本上把 6 个高度层画在一张图（子图网格）。

单进程即可（实测数据量小）。启动:
  python finetune_region/evaluate.py --config finetune_region/config.yaml \
      --region beijing --checkpoint finetune_region/runs/beijing/best.pth
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import yaml  # noqa: E402
from config import load_config  # noqa: E402
from model import ThermoTerrainWindModel  # noqa: E402

from dataset import build_region_datasets, MODEL_HEIGHTS, WIND_SCALE  # noqa: E402

# 注意：本脚本文件名也叫 evaluate.py，作为脚本运行时其所在目录在 sys.path 首位，
# `import evaluate` 会导入自身而非仓库根目录的 evaluate.py，故这里内置画图函数，不做该 import。


DIR_SPEED_THRESHOLD = 2.0   # m/s：低于此风速方向噪声大，不计入方向误差


def _speed(uv):
    return np.sqrt(uv[..., 0] ** 2 + uv[..., 1] ** 2)


def _wind_dir(uv):
    """u/v → 风向角(度, 0~360)。"""
    return np.remainder(np.rad2deg(np.arctan2(uv[..., 1], uv[..., 0])), 360.0)


def dir_metrics(pred_sel, tgt_sel, thr=DIR_SPEED_THRESHOLD):
    """按真值风速阈值过滤后的方向误差(±180° 环绕)。返回 (dir_RMSE, dir_MAE, n_valid)。"""
    mask = _speed(tgt_sel) > thr
    n = int(mask.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    diff = _wind_dir(pred_sel) - _wind_dir(tgt_sel)
    diff = (diff + 180.0) % 360.0 - 180.0
    d = diff[mask]
    return float(np.sqrt(np.mean(d ** 2))), float(np.mean(np.abs(d))), n


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def acc(a, b):
    a = a.reshape(-1) - a.reshape(-1).mean()
    b = b.reshape(-1) - b.reshape(-1).mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


@torch.no_grad()
def run_inference(model, ds, device, batch_size=64):
    """对整个 TensorDictDataset 前向，返回 pred/tgt/hist (m/s)。"""
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds, tgts, hists = [], [], []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        pred = model(hist_uv=b["hist_uv"], hist_trh=b["hist_trh"], hist_t2m=b["hist_t2m"],
                     lcz=b.get("lcz"), lcz_patch=b.get("lcz_patch"),
                     dem_feat=b.get("dem_feat"), dem_patch=b.get("dem_patch"))
        preds.append(pred.cpu().numpy() * WIND_SCALE)
        tgts.append(batch["target_uv"].numpy() * WIND_SCALE)
        hists.append(batch["hist_uv"].numpy() * WIND_SCALE)
    return (np.concatenate(preds), np.concatenate(tgts), np.concatenate(hists))


def write_detailed_csv(pred, tgt, out_csv):
    """pred,tgt: (N,T,H,2) m/s。写 (height,step,variable,RMSE,MAE,ACC)。"""
    T, H = pred.shape[1], pred.shape[2]
    rows = []
    for h in range(H):
        for s in range(T):
            for ci, cname in ((0, "u"), (1, "v")):
                p = pred[:, s, h, ci]
                t = tgt[:, s, h, ci]
                rows.append([MODEL_HEIGHTS[h], f"t+{s+1}", cname,
                             f"{rmse(p, t):.4f}", f"{mae(p, t):.4f}", f"{acc(p, t):.4f}"])
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["height", "step", "variable", "RMSE", "MAE", "ACC"])
        w.writerows(rows)


# ───────────────────── 完整指标（3 种口径） ─────────────────────

def _cell(pred_sel, tgt_sel):
    """pred_sel/tgt_sel: (...,2)。返回 u/v/speed 的 RMSE/MAE/ACC + 风向 RMSE/MAE 共 11 个数。"""
    u_p, u_t = pred_sel[..., 0], tgt_sel[..., 0]
    v_p, v_t = pred_sel[..., 1], tgt_sel[..., 1]
    sp, st = _speed(pred_sel), _speed(tgt_sel)
    d_rmse, d_mae, _ = dir_metrics(pred_sel, tgt_sel)
    return [rmse(u_p, u_t), mae(u_p, u_t), acc(u_p, u_t),
            rmse(v_p, v_t), mae(v_p, v_t), acc(v_p, v_t),
            rmse(sp, st), mae(sp, st), acc(sp, st),
            d_rmse, d_mae]


_FULL_HEADER = ["u_RMSE", "u_MAE", "u_ACC", "v_RMSE", "v_MAE", "v_ACC",
                "speed_RMSE", "speed_MAE", "speed_ACC", "dir_RMSE", "dir_MAE"]


def write_all_metrics(pred, tgt, out_dir, step_label=lambda s: f"t+{s+1}"):
    """写三张表并返回文件路径：
       1) metrics_by_height_step.csv —— 每个(高度,时间步) 的 u/v/speed 指标（全网格）；
       2) metrics_by_height.csv      —— 按高度汇总(池化所有时间步)；
       3) metrics_by_step.csv        —— 按时间步汇总(池化所有高度)；
       每张表末尾附 overall(池化全部) 行。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T, H = pred.shape[1], pred.shape[2]

    def _fmt(vals):
        return [f"{v:.4f}" for v in vals]

    # 1) 全网格 (height × step)
    p1 = out_dir / "metrics_by_height_step.csv"
    with open(p1, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["height", "step"] + _FULL_HEADER)
        for h in range(H):
            for s in range(T):
                w.writerow([int(MODEL_HEIGHTS[h]), step_label(s)] +
                           _fmt(_cell(pred[:, s, h], tgt[:, s, h])))
        w.writerow(["overall", "all"] + _fmt(_cell(pred, tgt)))

    # 2) 按高度汇总(池化所有时间步)
    p2 = out_dir / "metrics_by_height.csv"
    with open(p2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["height"] + _FULL_HEADER)
        for h in range(H):
            w.writerow([int(MODEL_HEIGHTS[h])] + _fmt(_cell(pred[:, :, h], tgt[:, :, h])))
        w.writerow(["overall"] + _fmt(_cell(pred, tgt)))

    # 3) 按时间步汇总(池化所有高度)
    p3 = out_dir / "metrics_by_step.csv"
    with open(p3, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["step"] + _FULL_HEADER)
        for s in range(T):
            w.writerow([step_label(s)] + _fmt(_cell(pred[:, s], tgt[:, s])))
        w.writerow(["overall"] + _fmt(_cell(pred, tgt)))
    return p1, p2, p3


def print_by_step(pred, tgt):
    """打印按时间步汇总(池化所有高度)的风速指标。"""
    T = pred.shape[1]
    ps, ts = _speed(pred), _speed(tgt)
    print(f"按时间步(池化所有高度): 风速 RMSE/MAE/ACC + 风向 RMSE/MAE(°, 风速>{DIR_SPEED_THRESHOLD}m/s):")
    print(f"  {'step':>6s} {'RMSE':>8s} {'MAE':>8s} {'ACC':>8s} {'dirRMSE':>8s} {'dirMAE':>8s}")
    for s in range(T):
        dr, dm, _ = dir_metrics(pred[:, s], tgt[:, s])
        print(f"  {'t+'+str(s+1):>6s} {rmse(ps[:,s], ts[:,s]):>8.4f} "
              f"{mae(ps[:,s], ts[:,s]):>8.4f} {acc(ps[:,s], ts[:,s]):>8.4f} "
              f"{dr:>8.2f} {dm:>8.2f}")
    print("-" * 72)


def print_summary(pred, tgt, persist):
    """打印按高度的风速 RMSE/MAE/ACC，并与 persistence 对比。"""
    H = pred.shape[2]
    ps, ts, pss = _speed(pred), _speed(tgt), _speed(persist)
    od_r, od_m, od_n = dir_metrics(pred, tgt)
    print("\n" + "=" * 72)
    print(f"整体(风速): RMSE={rmse(ps, ts):.4f} MAE={mae(ps, ts):.4f} ACC={acc(ps, ts):.4f} "
          f"| persistence RMSE={rmse(pss, ts):.4f}")
    print(f"整体(风向, 风速>{DIR_SPEED_THRESHOLD}m/s 的 {od_n} 样本): "
          f"RMSE={od_r:.2f}° MAE={od_m:.2f}°")
    print(f"按高度: 风速 RMSE/MAE/ACC + persist + 风向 RMSE/MAE(°):")
    print(f"  {'height':>8s} {'RMSE':>8s} {'MAE':>8s} {'ACC':>8s} {'persist':>8s} "
          f"{'dirRMSE':>8s} {'dirMAE':>8s}")
    for h in range(H):
        dr, dm, _ = dir_metrics(pred[:, :, h], tgt[:, :, h])
        print(f"  {int(MODEL_HEIGHTS[h]):>6d}m {rmse(ps[:,:,h], ts[:,:,h]):>8.4f} "
              f"{mae(ps[:,:,h], ts[:,:,h]):>8.4f} {acc(ps[:,:,h], ts[:,:,h]):>8.4f} "
              f"{rmse(pss[:,:,h], ts[:,:,h]):>8.4f} {dr:>8.2f} {dm:>8.2f}")
    print("=" * 72)


def _plot_curves(hist_spd, pred_spd, true_spd, out_path, tin, tout, height_label):
    """history + predicted + observed 三线图（每层一张）。与主评估 evaluate.py 同款。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = hist_spd.shape[0]
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows), squeeze=False)
    x_hist = np.arange(-(tin - 1), 1)
    x_fut = np.arange(0, tout + 1)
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
    fig.suptitle(f"Wind-speed: history + predicted vs observed  ({height_label})", fontsize=13)
    fig.supxlabel("forecast hour (<=0: history, >0: future)")
    fig.supylabel("wind speed (m/s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_all_heights(hist, pred, tgt, out_path, tin, tout, sample_idx=0):
    """把某个样本的所有高度层画到一张图（每层一个子图，history+pred+observed 风速）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H = hist.shape[2]
    hs = _speed(hist)[sample_idx]     # (Tin,H)
    ps = _speed(pred)[sample_idx]     # (Tout,H)
    ts = _speed(tgt)[sample_idx]
    ncols = 3
    nrows = int(np.ceil(H / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 2.8 * nrows), squeeze=False)
    x_hist = np.arange(-(tin - 1), 1)
    x_fut = np.arange(0, tout + 1)
    for h in range(H):
        ax = axes[h // ncols][h % ncols]
        anchor = hs[-1, h]
        ax.plot(x_hist, hs[:, h], "-o", color="0.4", ms=3, lw=1.3, label="history")
        ax.plot(x_fut, np.concatenate([[anchor], ts[:, h]]), "-o", color="tab:blue",
                ms=3, lw=1.6, label="observed")
        ax.plot(x_fut, np.concatenate([[anchor], ps[:, h]]), "--s", color="tab:red",
                ms=3, lw=1.6, label="predicted")
        ax.axvline(0, color="0.85", lw=0.8, ls=":")
        ax.set_title(f"{int(MODEL_HEIGHTS[h])} m", fontsize=10)
        ax.grid(alpha=0.25)
        if h == 0:
            ax.legend(fontsize=8)
    for j in range(H, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(f"All heights (sample #{sample_idx})", fontsize=13)
    fig.supxlabel("forecast hour (<=0 history, >0 future)")
    fig.supylabel("wind speed (m/s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="跨区域微调评估")
    ap.add_argument("--config", default="finetune_region/config.yaml")
    ap.add_argument("--region", default=None)
    ap.add_argument("--checkpoint", default=None,
                    help="默认 out_dir/<region>/best.pth")
    ap.add_argument("--n-curve", type=int, default=12, help="逐高度曲线样本数")
    ap.add_argument("--n-allheight", type=int, default=3, help="全高度合并图样本数")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if args.region:
        cfg["region"] = args.region
    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))

    base = load_config(cfg.get("my_config", "configs/default.yaml"))
    cfg.setdefault("lcz_tif_path", str(base.paths.lcz_tif_path))
    cfg.setdefault("dem_tif_path", str(base.paths.dem_tif_path))

    ckpt_path = Path(args.checkpoint or
                     (Path(cfg.get("out_dir", "finetune_region/runs")) /
                      str(cfg["region"]) / "best.pth"))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_config"]
    model = ThermoTerrainWindModel(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    print(f"评估区域={cfg['region']} | checkpoint={ckpt_path}")
    _, test_ds, meta = build_region_datasets(cfg, model_cfg, verbose=True)
    tin, tout = model_cfg.tin, model_cfg.tout

    pred, tgt, hist = run_inference(model, test_ds, device)
    # persistence 基线：预测=最后一个历史观测，广播到未来所有步
    persist = np.repeat(hist[:, -1:, :, :], tout, axis=1)

    out_dir = Path(cfg.get("out_dir", "finetune_region/runs")) / str(cfg["region"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 完整指标：全网格(高度×时间步) + 按高度汇总 + 按时间步汇总（u/v/speed 各 RMSE/MAE/ACC）
    write_detailed_csv(pred, tgt, out_dir / "metrics_detailed.csv")   # 兼容旧格式(u/v)
    p1, p2, p3 = write_all_metrics(pred, tgt, out_dir)
    print_summary(pred, tgt, persist)      # 按高度(风速) + persistence
    print_by_step(pred, tgt)               # 按时间步(风速)
    print("完整指标 CSV:")
    print(f"  全网格(高度×时间步): {p1}")
    print(f"  按高度汇总(池化时间步): {p2}")
    print(f"  按时间步汇总(池化高度): {p3}")

    # 逐高度曲线图（复用主评估的 _plot_curves）
    n = min(args.n_curve, pred.shape[0])
    hs, ps, ts = _speed(hist)[:n], _speed(pred)[:n], _speed(tgt)[:n]
    for h in range(pred.shape[2]):
        _plot_curves(hs[:, :, h], ps[:, :, h], ts[:, :, h],
                     out_dir / f"curves_h{h}_{int(MODEL_HEIGHTS[h])}m.png",
                     tin, tout, f"{int(MODEL_HEIGHTS[h])}m")
    # 全高度合并图
    for i in range(min(args.n_allheight, pred.shape[0])):
        plot_all_heights(hist, pred, tgt, out_dir / f"all_heights_sample{i}.png",
                         tin, tout, sample_idx=i)
    print(f"曲线图输出目录: {out_dir}")


if __name__ == "__main__":
    main()
