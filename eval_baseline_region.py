"""评估「区域训练后的对比模型」+ 我的预训练/微调模型，并给出微调相对各对比模型的提升。

配合 train_baselines_region.py：读取 <runs_dir>/<region>/<root>__<exp>/best.pth 的对比模型，
在同区域 test 划分(与训练同一 8:2)上评估，指标口径与 finetune_region 完全一致
(u/v/speed RMSE/MAE/ACC + 风向 RMSE/MAE，三种口径表)。同时评估我的预训练模型与该区域
微调模型，并输出「微调模型 vs 各对比模型」的整体风速提升百分比。

用法:
  python eval_baselines_region.py --region beijing \
      --pretrained checkpoints_fusion_large_qres_tin12/best.pth
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import evaluate as EV
import compare_curves as CC
import eval_realdata_baselines as EB
from config import load_config

REPO = Path(__file__).resolve().parent
WIND_SCALE = EB.WIND_SCALE
MODEL_HEIGHTS = EB.MODEL_HEIGHTS


def discover_region_ckpts(runs_dir: Path, region):
    """返回 [(display_name, root_path, ckpt_dict, ckpt_path)]。"""
    out = []
    base = Path(runs_dir) / region
    if not base.is_dir():
        return out
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        ck = d / "best.pth"
        if not ck.exists():
            continue
        try:
            meta = torch.load(str(ck), map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 读取 {ck} 失败: {exc}")
            continue
        root = REPO / meta.get("root", "")
        name = f"{meta.get('root','?')}/{meta.get('exp', d.name)}"
        out.append((name, root, meta, ck))
    return out


def main():
    ap = argparse.ArgumentParser(description="区域训练对比模型 + 我的模型 评估与提升对比")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--pretrained", required=True, help="我的预训练 checkpoint best.pth")
    ap.add_argument("--finetuned-dir", default="finetune_region/runs")
    ap.add_argument("--region", default="beijing")
    ap.add_argument("--data-root", default="real_data")
    ap.add_argument("--split-ratio", type=float, default=0.8)
    ap.add_argument("--runs-dir", default="baselines_region_runs")
    ap.add_argument("--out-dir", default="eval_baselines_region_out")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = load_config(args.config)
    region = args.region

    # 我的预训练模型(提供 tin/tout 与 model_config)
    my_model, my_cfg = EV.load_model(Path(args.pretrained), device,
                                     fallback_model_cfg=cfg.model, verbose=False)
    tin, tout = my_cfg.tin, my_cfg.tout

    batch = EB.build_region_test_batch(region, args.data_root, tin, tout, my_cfg,
                                       cfg.paths.lcz_tif_path, cfg.paths.dem_tif_path,
                                       ratio=args.split_ratio)
    if batch is None:
        print("无测试样本，退出")
        return
    H = batch["hist_uv"].shape[2]
    T = batch["target_uv"].shape[1]
    tgt = batch["target_uv"].numpy() * WIND_SCALE

    rows_hs, rows_h, rows_s = [], [], []
    overall = {}   # name -> _cell(pred,tgt) 的 11 个数

    def add(name, pred):
        for h in range(H):
            for s in range(T):
                rows_hs.append([name, int(MODEL_HEIGHTS[h]), f"t+{s+1}"] +
                               EB._fmt(EB._cell(pred[:, s, h], tgt[:, s, h])))
        for h in range(H):
            rows_h.append([name, int(MODEL_HEIGHTS[h])] +
                          EB._fmt(EB._cell(pred[:, :, h], tgt[:, :, h])))
        for s in range(T):
            rows_s.append([name, f"t+{s+1}"] + EB._fmt(EB._cell(pred[:, s], tgt[:, s])))
        ov = EB._cell(pred, tgt)
        rows_hs.append([name, "overall", "all"] + EB._fmt(ov))
        rows_h.append([name, "overall"] + EB._fmt(ov))
        rows_s.append([name, "overall"] + EB._fmt(ov))
        overall[name] = ov
        print(f"  [{name}] speed RMSE={ov[6]:.4f} MAE={ov[7]:.4f} ACC={ov[8]:.4f} "
              f"dirRMSE={ov[9]:.2f}")

    print(f"\n区域={region} | 评估中...")
    # 我的预训练 + 微调
    add("MyModel(pretrained)", CC.run_my_model(my_model, batch, device))
    ft_path = Path(args.finetuned_dir) / region / "best.pth"
    ft_name = None
    if ft_path.exists():
        ft_model, _ = EV.load_model(ft_path, device, fallback_model_cfg=cfg.model, verbose=False)
        ft_name = "MyModel(finetuned)"
        add(ft_name, CC.run_my_model(ft_model, batch, device))
    else:
        print(f"  [提示] 无微调 checkpoint {ft_path}(提升对比将缺失)")

    # 区域训练后的对比模型
    ckpts = discover_region_ckpts(Path(args.runs_dir), region)
    if not ckpts:
        print(f"  [提示] {args.runs_dir}/{region} 下无对比模型 checkpoint(先跑 train_baselines_region.py)")
    for name, root, meta, ckpath in ckpts:
        try:
            base_tin = meta["tin"]
            model = CC.build_aclass_model(root, meta, device)
            hist_in = batch["hist_uv"][:, -base_tin:] if base_tin < tin else batch["hist_uv"]
            pred = CC.run_aclass_model(model, hist_in, H, meta.get("in_channels", 2), device)
            add(name, pred)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] {name} 评估失败: {exc}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def dump(path, header, rows):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return path

    dump(out_dir / f"by_height_step_{region}.csv",
         ["model", "height", "step"] + EB._FULL_HEADER, rows_hs)
    dump(out_dir / f"by_height_{region}.csv",
         ["model", "height"] + EB._FULL_HEADER, rows_h)
    dump(out_dir / f"by_step_{region}.csv",
         ["model", "step"] + EB._FULL_HEADER, rows_s)

    # 排名(整体风速 RMSE)
    rank = sorted(overall.items(), key=lambda kv: kv[1][6])
    print(f"\n—— {region} 按整体风速 RMSE 排名 ——")
    print(f"  {'rank':>4s} {'model':<40s} {'RMSE':>8s} {'MAE':>8s} {'ACC':>8s} {'dirRMSE':>8s}")
    for i, (name, ov) in enumerate(rank, 1):
        print(f"  {i:>4d} {name:<40s} {ov[6]:>8.4f} {ov[7]:>8.4f} {ov[8]:>8.4f} {ov[9]:>8.2f}")
    dump(out_dir / f"ranking_{region}.csv",
         ["rank", "model", "speed_RMSE", "speed_MAE", "speed_ACC", "dir_RMSE"],
         [[i, n, f"{ov[6]:.4f}", f"{ov[7]:.4f}", f"{ov[8]:.4f}", f"{ov[9]:.2f}"]
          for i, (n, ov) in enumerate(rank, 1)])

    # 微调模型相对各对比模型的提升
    if ft_name and ft_name in overall:
        ft = overall[ft_name]
        print(f"\n—— 微调模型({ft_name}) 相对各对比模型的整体风速提升 ——")
        print(f"  {'model':<40s} {'base_RMSE':>9s} {'ft_RMSE':>9s} {'impr%':>7s} "
              f"{'base_dir':>8s} {'ft_dir':>8s}")
        imp_rows = []
        for name, ov in rank:
            if name == ft_name:
                continue
            base_r = ov[6]
            impr = 100.0 * (base_r - ft[6]) / base_r if base_r > 1e-9 else 0.0
            print(f"  {name:<40s} {base_r:>9.4f} {ft[6]:>9.4f} {impr:>+6.1f}% "
                  f"{ov[9]:>8.2f} {ft[9]:>8.2f}")
            imp_rows.append([name, f"{base_r:.4f}", f"{ft[6]:.4f}", f"{impr:+.2f}",
                             f"{ov[7]:.4f}", f"{ft[7]:.4f}", f"{ov[8]:.4f}", f"{ft[8]:.4f}",
                             f"{ov[9]:.2f}", f"{ft[9]:.2f}"])
        dump(out_dir / f"improvement_vs_finetuned_{region}.csv",
             ["baseline", "base_speed_RMSE", "ft_speed_RMSE", "improve_%",
              "base_speed_MAE", "ft_speed_MAE", "base_speed_ACC", "ft_speed_ACC",
              "base_dir_RMSE", "ft_dir_RMSE"], imp_rows)
        print(f"\n提升对比 CSV → {out_dir/f'improvement_vs_finetuned_{region}.csv'}")

    print(f"\n完整指标 CSV → {out_dir}/ (by_height_step / by_height / by_step / ranking)")


if __name__ == "__main__":
    main()
