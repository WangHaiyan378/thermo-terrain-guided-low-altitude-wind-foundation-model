"""在同一区域测试集上对比「预训练(零样本)」与「微调后」模型。

- 用预训练 checkpoint 的 model_config 构造该区域测试集(与微调同一 8:2 切分，
  故两者测试集完全一致)。
- 分别推理，输出：
    * 预训练单独指标 CSV + 曲线图 → runs/<region>/eval_pretrained/
    * 若存在微调 best.pth：并排对比表(逐高度风速 RMSE/MAE/ACC + 改善量)
      写 comparison_by_height.csv，并画 history/observed/预训练/微调 叠加曲线。

用法:
  python finetune_region/eval_pretrained.py --config finetune_region/config.yaml --region beijing
  # 只看预训练(不比较微调): 加 --no-finetuned
  # 指定权重: --pretrained xxx/best.pth --finetuned finetune_region/runs/beijing/best.pth
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import yaml  # noqa: E402
from config import load_config  # noqa: E402
from model import ThermoTerrainWindModel  # noqa: E402

from dataset import build_region_datasets, MODEL_HEIGHTS, WIND_SCALE  # noqa: E402


# 按文件路径显式加载本地 evaluate.py（避免与仓库根 evaluate.py 同名冲突），复用其函数
def _load_region_eval():
    spec = importlib.util.spec_from_file_location("region_eval", _HERE / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RE = _load_region_eval()
_speed, rmse, mae, acc = RE._speed, RE.rmse, RE.mae, RE.acc
dir_metrics = RE.dir_metrics


def load_model(ckpt_path, device):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_cfg = ck["model_config"]
    model = ThermoTerrainWindModel(model_cfg)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), model_cfg


def by_height_speed(pred, tgt):
    """每高度返回 (speed_RMSE, speed_MAE, speed_ACC, dir_RMSE)；overall 同。"""
    ps, ts = _speed(pred), _speed(tgt)
    H = pred.shape[2]
    out = []
    for h in range(H):
        out.append((rmse(ps[:, :, h], ts[:, :, h]),
                    mae(ps[:, :, h], ts[:, :, h]),
                    acc(ps[:, :, h], ts[:, :, h]),
                    dir_metrics(pred[:, :, h], tgt[:, :, h])[0]))
    overall = (rmse(ps, ts), mae(ps, ts), acc(ps, ts), dir_metrics(pred, tgt)[0])
    return out, overall


def write_comparison_csv(pre_bh, ft_bh, pre_ov, ft_ov, out_csv):
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["height", "pre_RMSE", "ft_RMSE", "dRMSE", "impr_%",
                    "pre_MAE", "ft_MAE", "pre_ACC", "ft_ACC",
                    "pre_dirRMSE", "ft_dirRMSE"])
        for h in range(len(pre_bh)):
            pr, ftr = pre_bh[h][0], ft_bh[h][0]
            impr = 100.0 * (pr - ftr) / pr if pr > 1e-9 else 0.0
            w.writerow([int(MODEL_HEIGHTS[h]), f"{pr:.4f}", f"{ftr:.4f}",
                        f"{ftr-pr:+.4f}", f"{impr:+.2f}",
                        f"{pre_bh[h][1]:.4f}", f"{ft_bh[h][1]:.4f}",
                        f"{pre_bh[h][2]:.4f}", f"{ft_bh[h][2]:.4f}",
                        f"{pre_bh[h][3]:.2f}", f"{ft_bh[h][3]:.2f}"])
        impr_ov = 100.0 * (pre_ov[0] - ft_ov[0]) / pre_ov[0] if pre_ov[0] > 1e-9 else 0.0
        w.writerow(["overall", f"{pre_ov[0]:.4f}", f"{ft_ov[0]:.4f}",
                    f"{ft_ov[0]-pre_ov[0]:+.4f}", f"{impr_ov:+.2f}",
                    f"{pre_ov[1]:.4f}", f"{ft_ov[1]:.4f}",
                    f"{pre_ov[2]:.4f}", f"{ft_ov[2]:.4f}",
                    f"{pre_ov[3]:.2f}", f"{ft_ov[3]:.2f}"])


def print_comparison(pre_bh, ft_bh, pre_ov, ft_ov):
    print("\n" + "=" * 72)
    print("预训练(零样本) vs 微调后  ——  风速 RMSE/MAE/ACC + 风向 RMSE(°)")
    print(f"  {'height':>8s} | {'pre_RMSE':>9s} {'ft_RMSE':>9s} {'impr%':>7s} | "
          f"{'pre_MAE':>8s} {'ft_MAE':>8s} | {'pre_ACC':>8s} {'ft_ACC':>8s} | "
          f"{'pre_dir':>7s} {'ft_dir':>7s}")
    for h in range(len(pre_bh)):
        pr, ftr = pre_bh[h][0], ft_bh[h][0]
        impr = 100.0 * (pr - ftr) / pr if pr > 1e-9 else 0.0
        print(f"  {int(MODEL_HEIGHTS[h]):>6d}m | {pr:>9.4f} {ftr:>9.4f} {impr:>+6.1f}% | "
              f"{pre_bh[h][1]:>8.4f} {ft_bh[h][1]:>8.4f} | "
              f"{pre_bh[h][2]:>8.4f} {ft_bh[h][2]:>8.4f} | "
              f"{pre_bh[h][3]:>7.2f} {ft_bh[h][3]:>7.2f}")
    impr_ov = 100.0 * (pre_ov[0] - ft_ov[0]) / pre_ov[0] if pre_ov[0] > 1e-9 else 0.0
    print(f"  {'overall':>8s} | {pre_ov[0]:>9.4f} {ft_ov[0]:>9.4f} {impr_ov:>+6.1f}% | "
          f"{pre_ov[1]:>8.4f} {ft_ov[1]:>8.4f} | {pre_ov[2]:>8.4f} {ft_ov[2]:>8.4f} | "
          f"{pre_ov[3]:>7.2f} {ft_ov[3]:>7.2f}")
    print("=" * 72)


def plot_overlay(hist, pre, ft, tgt, out_path, tin, tout, h, height_label, n_show=12):
    """history + observed + 预训练预测 + 微调预测 叠加(取第 h 个高度层)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n_show, hist.shape[0])
    hs = _speed(hist)[:, :, h]
    prs = _speed(pre)[:, :, h]
    fts = _speed(ft)[:, :, h]
    ts = _speed(tgt)[:, :, h]
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 2.9 * nrows), squeeze=False)
    x_hist = np.arange(-(tin - 1), 1)
    x_fut = np.arange(0, tout + 1)
    for i in range(n):
        ax = axes[i // ncols][i % ncols]
        a = hs[i, -1]
        ax.plot(x_hist, hs[i], "-o", color="0.45", ms=3, lw=1.3, label="history")
        ax.plot(x_fut, np.concatenate([[a], ts[i]]), "-o", color="tab:blue",
                ms=3, lw=1.7, label="observed")
        ax.plot(x_fut, np.concatenate([[a], prs[i]]), "--^", color="tab:orange",
                ms=3, lw=1.5, label="pretrained")
        ax.plot(x_fut, np.concatenate([[a], fts[i]]), "--s", color="tab:red",
                ms=3, lw=1.5, label="finetuned")
        ax.axvline(0, color="0.85", lw=0.8, ls=":")
        ax.set_title(f"sample #{i}", fontsize=9)
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(f"Pretrained vs Finetuned  ({height_label})", fontsize=13)
    fig.supxlabel("forecast hour (<=0 history, >0 future)")
    fig.supylabel("wind speed (m/s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="预训练 vs 微调 对比评估")
    ap.add_argument("--config", default="finetune_region/config.yaml")
    ap.add_argument("--region", default=None)
    ap.add_argument("--pretrained", default=None, help="默认取 config.pretrained_checkpoint")
    ap.add_argument("--finetuned", default=None,
                    help="默认 out_dir/<region>/best.pth；--no-finetuned 则只评预训练")
    ap.add_argument("--no-finetuned", action="store_true")
    ap.add_argument("--n-curve", type=int, default=12)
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

    pre_path = Path(args.pretrained or cfg["pretrained_checkpoint"])
    print(f"区域={cfg['region']} | 预训练权重={pre_path}")
    pre_model, model_cfg = load_model(pre_path, device)
    tin, tout = model_cfg.tin, model_cfg.tout

    # 测试集（用预训练 model_config → 与微调完全一致的 8:2 切分）
    _, test_ds, meta = build_region_datasets(cfg, model_cfg, verbose=True)

    pre_pred, tgt, hist = RE.run_inference(pre_model, test_ds, device)
    persist = np.repeat(hist[:, -1:, :, :], tout, axis=1)

    out_dir = Path(cfg.get("out_dir", "finetune_region/runs")) / str(cfg["region"]) / "eval_pretrained"
    out_dir.mkdir(parents=True, exist_ok=True)
    RE.write_detailed_csv(pre_pred, tgt, out_dir / "metrics_detailed.csv")
    RE.write_all_metrics(pre_pred, tgt, out_dir)   # 全网格 + 按高度 + 按时间步
    print("\n>>> 预训练(零样本)在该区域测试集上的表现:")
    RE.print_summary(pre_pred, tgt, persist)
    RE.print_by_step(pre_pred, tgt)
    for h in range(pre_pred.shape[2]):
        RE._plot_curves(_speed(hist)[:args.n_curve, :, h], _speed(pre_pred)[:args.n_curve, :, h],
                        _speed(tgt)[:args.n_curve, :, h],
                        out_dir / f"curves_h{h}_{int(MODEL_HEIGHTS[h])}m.png",
                        tin, tout, f"{int(MODEL_HEIGHTS[h])}m")
    print(f"预训练指标/曲线 → {out_dir}")

    # 微调对比
    ft_path = None
    if not args.no_finetuned:
        ft_path = Path(args.finetuned or
                       (Path(cfg.get("out_dir", "finetune_region/runs")) /
                        str(cfg["region"]) / "best.pth"))
        if not ft_path.exists():
            print(f"\n[提示] 未找到微调 checkpoint {ft_path}，仅输出预训练结果。"
                  f"（先跑 finetune.py 生成 best.pth 再来对比）")
            ft_path = None

    if ft_path is not None:
        ft_model, _ = load_model(ft_path, device)
        ft_pred, _, _ = RE.run_inference(ft_model, test_ds, device)

        pre_bh, pre_ov = by_height_speed(pre_pred, tgt)
        ft_bh, ft_ov = by_height_speed(ft_pred, tgt)
        cmp_dir = Path(cfg.get("out_dir", "finetune_region/runs")) / str(cfg["region"]) / "compare"
        cmp_dir.mkdir(parents=True, exist_ok=True)
        write_comparison_csv(pre_bh, ft_bh, pre_ov, ft_ov, cmp_dir / "comparison_by_height.csv")
        print_comparison(pre_bh, ft_bh, pre_ov, ft_ov)
        for h in range(pre_pred.shape[2]):
            plot_overlay(hist, pre_pred, ft_pred, tgt,
                         cmp_dir / f"overlay_h{h}_{int(MODEL_HEIGHTS[h])}m.png",
                         tin, tout, h, f"{int(MODEL_HEIGHTS[h])}m", args.n_curve)
        print(f"对比表 + 叠加曲线 → {cmp_dir}")


if __name__ == "__main__":
    main()
