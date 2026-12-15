"""在实测数据(real_data)区域测试集上评估「对比 baseline 的 checkpoint」+ 我的模型。

口径与 finetune_region 完全一致：按区域收集 10min xlsx → 逐小时 → 连续滑窗
(历史 tin + 未来 tout, tin/tout 取自我的模型 model_config) → 按时间 8:2 切分，
只用后 20% 测试集。baseline(A 类: u/v 多变量) 若 tin 更短则截取历史末段。

对每个模型算风速 RMSE/MAE/ACC(整体 + 逐高度)，写 CSV 并打印按整体 RMSE 排名。
同时评估：我的预训练模型、(若存在)该区域微调模型，方便三方对比。

分解模型(B 类)口径不同(逐高度/speed-only/因果分解)，本脚本不含，可另行处理。

用法:
  python eval_realdata_baselines.py --regions all \
      --pretrained checkpoints_fusion_large_qres_tin12/best.pth
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import evaluate as EV                 # 仓库根：load_model
import evaluate_realdata as ER        # 解析/滑窗/make_tensors
import compare_curves as CC           # baseline 发现/构建/推理
from config import load_config

WIND_SCALE = ER.WIND_SCALE
MODEL_HEIGHTS = ER.MODEL_HEIGHTS
REGION_DIRS = {"beijing": "北京实测数据", "北京": "北京实测数据",
               "xiongan": "雄安实测数据", "雄安": "雄安实测数据"}


# ───────────── 区域测试集(与 finetune_region/dataset.py 同口径) ─────────────

def gather_region_files(region_dir: Path):
    files = []
    for p in sorted(region_dir.glob("*.xlsx")):
        if not p.name.startswith("~$"):
            files.append(p)
    for sub in sorted(region_dir.iterdir()):
        if sub.is_dir():
            for p in sorted(sub.glob("*10min*.xlsx")):
                if not p.name.startswith("~$"):
                    files.append(p)
    return files


def build_region_test_batch(region, data_root, tin, tout, model_cfg, lcz, dem, ratio=0.8):
    region_dir = Path(data_root) / REGION_DIRS.get(region, region)
    if not region_dir.is_dir():
        raise FileNotFoundError(f"找不到区域目录: {region_dir}")
    rows = []
    for f in gather_region_files(region_dir):
        try:
            rows.extend(ER.read_xlsx_rows(str(f)))
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 跳过 {f.name}: {exc}")
    rows.sort(key=lambda r: r["time"])
    hourly = ER.resample_hourly(rows)
    samples = ER.build_windows(hourly, tin, tout)
    n = len(samples)
    k = max(1, min(n - 1, int(round(n * ratio)))) if n >= 2 else n
    test = samples[k:]
    print(f"  [{region_dir.name}] 窗口 {n} → 测试 {len(test)} (tin={tin}, tout={tout})")
    if not test:
        return None
    return ER.make_tensors(test, tin, tout, model_cfg, str(lcz), str(dem))


# ───────────── 指标 ─────────────

DIR_SPEED_THRESHOLD = 2.0   # m/s：低于此风速方向噪声大，不计入方向误差


def _speed(uv):
    return np.sqrt(uv[..., 0] ** 2 + uv[..., 1] ** 2)


def _wind_dir(uv):
    return np.remainder(np.rad2deg(np.arctan2(uv[..., 1], uv[..., 0])), 360.0)


def dir_metrics(pred_sel, tgt_sel, thr=DIR_SPEED_THRESHOLD):
    """按真值风速阈值过滤后的方向误差(±180° 环绕)。返回 (dir_RMSE, dir_MAE)。"""
    mask = _speed(tgt_sel) > thr
    if int(mask.sum()) == 0:
        return float("nan"), float("nan")
    diff = _wind_dir(pred_sel) - _wind_dir(tgt_sel)
    diff = (diff + 180.0) % 360.0 - 180.0
    d = diff[mask]
    return float(np.sqrt(np.mean(d ** 2))), float(np.mean(np.abs(d)))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def acc(a, b):
    a = a.reshape(-1) - a.reshape(-1).mean()
    b = b.reshape(-1) - b.reshape(-1).mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


def _cell(pred_sel, tgt_sel):
    """(...,2) → u/v/speed 的 RMSE/MAE/ACC + 风向 RMSE/MAE 共 11 个数。"""
    up, ut = pred_sel[..., 0], tgt_sel[..., 0]
    vp, vt = pred_sel[..., 1], tgt_sel[..., 1]
    sp, st = _speed(pred_sel), _speed(tgt_sel)
    d_rmse, d_mae = dir_metrics(pred_sel, tgt_sel)
    return [rmse(up, ut), mae(up, ut), acc(up, ut),
            rmse(vp, vt), mae(vp, vt), acc(vp, vt),
            rmse(sp, st), mae(sp, st), acc(sp, st),
            d_rmse, d_mae]


_FULL_HEADER = ["u_RMSE", "u_MAE", "u_ACC", "v_RMSE", "v_MAE", "v_ACC",
                "speed_RMSE", "speed_MAE", "speed_ACC", "dir_RMSE", "dir_MAE"]


def _fmt(vals):
    return [f"{v:.4f}" for v in vals]


# ───────────── 主流程 ─────────────

def eval_region(region, args, cfg, device):
    print(f"\n{'='*72}\n区域: {region}\n{'='*72}")
    # 我的预训练模型(提供 tin/tout/model_config，并作为一个对比项)
    my_model, my_cfg = EV.load_model(Path(args.pretrained), device,
                                     fallback_model_cfg=cfg.model, verbose=False)
    tin, tout = my_cfg.tin, my_cfg.tout

    batch = build_region_test_batch(region, args.data_root, tin, tout, my_cfg,
                                    cfg.paths.lcz_tif_path, cfg.paths.dem_tif_path,
                                    ratio=args.split_ratio)
    if batch is None:
        print("  [warn] 无测试样本，跳过")
        return []
    H = batch["hist_uv"].shape[2]
    T = batch["target_uv"].shape[1]
    tgt = batch["target_uv"].numpy() * WIND_SCALE

    # 三种口径的合并行(带 model 列) + 排名用 overall
    rows_hs, rows_h, rows_s, overalls = [], [], [], []

    def add(name, pred):
        # 全网格(高度×时间步)
        for h in range(H):
            for s in range(T):
                rows_hs.append([name, int(MODEL_HEIGHTS[h]), f"t+{s+1}"] +
                               _fmt(_cell(pred[:, s, h], tgt[:, s, h])))
        # 按高度汇总(池化时间步)
        for h in range(H):
            rows_h.append([name, int(MODEL_HEIGHTS[h])] + _fmt(_cell(pred[:, :, h], tgt[:, :, h])))
        # 按时间步汇总(池化高度)
        for s in range(T):
            rows_s.append([name, f"t+{s+1}"] + _fmt(_cell(pred[:, s], tgt[:, s])))
        # overall(池化全部)
        ov_vals = _cell(pred, tgt)
        rows_hs.append([name, "overall", "all"] + _fmt(ov_vals))
        rows_h.append([name, "overall"] + _fmt(ov_vals))
        rows_s.append([name, "overall"] + _fmt(ov_vals))
        overalls.append((name, ov_vals[6], ov_vals[7], ov_vals[8]))   # speed RMSE/MAE/ACC
        print(f"  [{name}] overall speed RMSE={ov_vals[6]:.4f} MAE={ov_vals[7]:.4f} "
              f"ACC={ov_vals[8]:.4f}")

    # 我的预训练
    add(f"MyModel(pretrained)", CC.run_my_model(my_model, batch, device))
    # 该区域微调(若有)
    ft = Path(args.finetuned_dir) / region / "best.pth"
    if ft.exists():
        ft_model, _ = EV.load_model(ft, device, fallback_model_cfg=cfg.model, verbose=False)
        add(f"MyModel(finetuned)", CC.run_my_model(ft_model, batch, device))
    else:
        print(f"  [提示] 无微调 checkpoint {ft}")

    # baseline A 类(逐 root，注意 build 会改 sys.path，放最后)
    roots = [Path(r.strip()) for r in args.baselines_roots.split(",") if r.strip()]
    for root in roots:
        if not root.exists():
            continue
        for exp_name, ck in CC.discover_aclass(root):
            try:
                ckpt = torch.load(str(ck), map_location="cpu", weights_only=False)
                if ckpt["tout"] != tout:
                    print(f"  [跳过] {root.name}/{exp_name}: tout={ckpt['tout']}≠{tout}")
                    continue
                if ckpt["tin"] > tin:
                    print(f"  [跳过] {root.name}/{exp_name}: tin={ckpt['tin']}>{tin}")
                    continue
                model = CC.build_aclass_model(root, ckpt, device)
                base_tin = ckpt["tin"]
                hist_in = (batch["hist_uv"][:, -base_tin:] if base_tin < tin
                           else batch["hist_uv"])
                pred = CC.run_aclass_model(model, hist_in, H, ckpt.get("in_channels", 2), device)
                note = "" if base_tin == tin else f"(取末{base_tin}h)"
                add(f"{root.name}/{exp_name}{note}", pred)
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {root.name}/{exp_name} 失败: {exc}")

    # 排名(按整体风速 RMSE)
    overalls.sort(key=lambda r: r[1])
    print(f"\n  —— {region} 按整体风速 RMSE 排名 ——")
    print(f"  {'rank':>4s} {'model':<44s} {'RMSE':>8s} {'MAE':>8s} {'ACC':>8s}")
    for i, (name, r_, m_, a_) in enumerate(overalls, 1):
        print(f"  {i:>4d} {name:<44s} {r_:>8.4f} {m_:>8.4f} {a_:>8.4f}")

    # 写 CSV（四张：全网格 / 按高度 / 按时间步 / 排名，均含 model 列）
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _dump(path, header, rows):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return path

    p_hs = _dump(out_dir / f"by_height_step_{region}.csv",
                 ["model", "height", "step"] + _FULL_HEADER, rows_hs)
    p_h = _dump(out_dir / f"by_height_{region}.csv",
                ["model", "height"] + _FULL_HEADER, rows_h)
    p_s = _dump(out_dir / f"by_step_{region}.csv",
                ["model", "step"] + _FULL_HEADER, rows_s)
    p_rank = _dump(out_dir / f"ranking_{region}.csv",
                   ["rank", "model", "speed_RMSE", "speed_MAE", "speed_ACC"],
                   [[i, n, f"{r_:.4f}", f"{m_:.4f}", f"{a_:.4f}"]
                    for i, (n, r_, m_, a_) in enumerate(overalls, 1)])
    print("  CSV →")
    print(f"    全网格(高度×时间步): {p_hs}")
    print(f"    按高度汇总(池化时间步): {p_h}")
    print(f"    按时间步汇总(池化高度): {p_s}")
    print(f"    整体排名: {p_rank}")
    return overalls


def main():
    ap = argparse.ArgumentParser(description="实测数据上评估 baseline checkpoint + 我的模型")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--pretrained", required=True, help="我的预训练 checkpoint best.pth")
    ap.add_argument("--finetuned-dir", default="finetune_region/runs",
                    help="微调结果根目录(取 <dir>/<region>/best.pth)")
    ap.add_argument("--regions", default="all", help="all | beijing,xiongan")
    ap.add_argument("--data-root", default="real_data")
    ap.add_argument("--split-ratio", type=float, default=0.8)
    ap.add_argument("--baselines-roots",
                    default="baselines,baselines_advanced,baselines_wind")
    ap.add_argument("--out-dir", default="eval_realdata_baselines_out")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = load_config(args.config)
    regions = (["beijing", "xiongan"] if args.regions.strip().lower() == "all"
               else [r.strip() for r in args.regions.split(",") if r.strip()])
    print(f"设备={device} | 区域={regions} | 预训练={args.pretrained}")
    for region in regions:
        try:
            eval_region(region, args, cfg, device)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 区域 {region} 评估失败: {exc}")


if __name__ == "__main__":
    main()
