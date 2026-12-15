"""一键在某区域(如北京)实测数据 train 划分上训练所有 A 类对比模型并保存 checkpoint。

- 数据口径与 finetune_region 完全一致：real_data 区域 xlsx → 逐小时 → 连续滑窗
  (历史 tin + 未来 tout, 取自主配置 model) → 按时间 8:2, 用前 80% 训练、后 20% 验证/测试。
- 对比模型来自 baselines/、baselines_advanced/、baselines_wind/ 下每个含 config.yaml 的实验
  (A 类多变量 u/v 模型；跳过 Persistence 与 B 类分解模型)。
- 每个模型用扁平化 u/v 训练(MSE/L1)，保存到 <out_dir>/<region>/<root>__<exp>/best.pth，
  meta 与 compare_curves/eval 脚本兼容(model_name/tin/tout/channels/model_params/in_channels)，
  额外记录 root/region 供评估脚本按对应 registry 重建。

说明：区域数据量很小，单卡顺序训练 23 个小模型即可(很快)，未用 DDP。
用法:
  python train_baselines_region.py --region beijing
  python train_baselines_region.py --region beijing --exps dlinear,patchtst --epochs 50
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

import evaluate_realdata as ER
import compare_curves as CC
import eval_realdata_baselines as EB
from config import load_config

REPO = Path(__file__).resolve().parent
WIND_SCALE = ER.WIND_SCALE
DECOMP = set(CC.DECOMP_NAMES)


class _DictDS(Dataset):
    def __init__(self, batch):
        self.b = batch
        self.n = batch["hist_uv"].shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.b.items()}


def build_region_splits(region, data_root, tin, tout, model_cfg, lcz, dem, ratio):
    """返回 (train_batch, test_batch)，与 finetune_region/eval 同一 8:2 切分。"""
    region_dir = Path(data_root) / EB.REGION_DIRS.get(region, region)
    if not region_dir.is_dir():
        raise FileNotFoundError(f"找不到区域目录: {region_dir}")
    rows = []
    for f in EB.gather_region_files(region_dir):
        try:
            rows.extend(ER.read_xlsx_rows(str(f)))
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 跳过 {f.name}: {exc}")
    rows.sort(key=lambda r: r["time"])
    hourly = ER.resample_hourly(rows)
    samples = ER.build_windows(hourly, tin, tout)
    n = len(samples)
    if n < 2:
        raise RuntimeError(f"{region_dir.name} 窗口过少({n})")
    k = max(1, min(n - 1, int(round(n * ratio))))
    tr, te = samples[:k], samples[k:]
    print(f"[{region_dir.name}] 窗口 {n} → 训练 {len(tr)} / 测试 {len(te)} (tin={tin}, tout={tout})")
    tr_b = ER.make_tensors(tr, tin, tout, model_cfg, str(lcz), str(dem))
    te_b = ER.make_tensors(te, tin, tout, model_cfg, str(lcz), str(dem))
    return tr_b, te_b


def discover_experiments(roots, exps_filter=None):
    """返回 [(root_path, exp_name, exp_cfg)]，A 类且可训练。"""
    out = []
    for root in roots:
        if not root.exists():
            continue
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            cfg_path = d / "config.yaml"
            if not cfg_path.exists():
                continue
            try:
                ecfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) or {}
            except Exception:
                continue
            name = (ecfg.get("model") or {}).get("name")
            if not name or name in DECOMP or name == "Persistence":
                continue
            if exps_filter and d.name not in exps_filter:
                continue
            out.append((root, d.name, ecfg))
    return out


@torch.no_grad()
def val_loss(model, loader, criterion, device):
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        x = CC._flatten_uv(batch["hist_uv"]).to(device)
        y_true = CC._flatten_uv(batch["target_uv"]).to(device)
        loss = criterion(model(x), y_true)
        bs = x.size(0)
        tot += loss.item() * bs
        n += bs
    model.train()
    return tot / max(1, n)


def train_one(root, exp, ecfg, tr_ds, te_ds, tin, tout, H, in_ch, device,
              out_dir, region, epochs_override=None):
    name = ecfg["model"]["name"]
    params = ecfg["model"].get("params", {}) or {}
    tcfg = ecfg.get("train", {}) or {}
    channels = H * in_ch
    reg = CC._load_root_registry(root)
    model = reg.build_model(name, tin, tout, channels, params).to(device)

    epochs = int(epochs_override or tcfg.get("epochs", 30))
    bs = int(tcfg.get("batch_size", 64))
    lr = float(tcfg.get("lr", 1e-3))
    wd = float(tcfg.get("weight_decay", 1e-4))
    loss_name = str(tcfg.get("loss", "mse")).lower()
    criterion = nn.L1Loss() if loss_name == "l1" else nn.MSELoss()
    use_amp = bool(tcfg.get("use_amp", True)) and torch.cuda.is_available()
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    train_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0)
    test_loader = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n>>> 训练 {root.name}/{exp} ({name}) | params={n_par/1e3:.1f}K | "
          f"epochs={epochs} bs={bs} lr={lr} loss={loss_name}")
    best = float("inf")
    save_dir = out_dir / region / f"{root.name}__{exp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        run, cnt, t0 = 0.0, 0, time.time()
        for batch in train_loader:
            x = CC._flatten_uv(batch["hist_uv"]).to(device)
            y_true = CC._flatten_uv(batch["target_uv"]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y_true)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item() * x.size(0)
            cnt += x.size(0)
        sched.step()
        vl = val_loss(model, test_loader, criterion, device)
        if vl < best:
            best = vl
            ck = {
                "model_state_dict": model.state_dict(),
                "model_name": name, "model_params": params,
                "tin": tin, "tout": tout, "height": H, "channels": channels,
                "in_channels": in_ch, "root": root.name, "exp": exp,
                "region": region, "epoch": epoch, "val_loss": vl,
            }
            torch.save(ck, save_dir / "best.pth")
        if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            print(f"    epoch {epoch}/{epochs} | train={run/max(1,cnt):.5f} "
                  f"| val={vl:.5f} | best={best:.5f} | {time.time()-t0:.1f}s")
    print(f"    最佳 val={best:.5f} → {save_dir/'best.pth'}")
    return save_dir / "best.pth", best


def main():
    ap = argparse.ArgumentParser(description="在区域实测 train 上训练所有 A 类对比模型")
    ap.add_argument("--config", default="configs/default.yaml", help="主配置(取 tin/tout/height/地形路径)")
    ap.add_argument("--region", default="beijing", help="beijing | xiongan | 文件夹名")
    ap.add_argument("--data-root", default="real_data")
    ap.add_argument("--split-ratio", type=float, default=0.8)
    ap.add_argument("--baselines-roots", default="baselines,baselines_advanced,baselines_wind")
    ap.add_argument("--exps", default=None, help="只训练这些实验(逗号分隔文件夹名)")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖各 config 的 epochs")
    ap.add_argument("--out-dir", default="baselines_region_runs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = load_config(args.config)
    mcfg = cfg.model
    tin, tout, H, in_ch = mcfg.tin, mcfg.tout, mcfg.height, mcfg.in_channels
    print(f"设备={device} | 区域={args.region} | tin={tin} tout={tout} H={H} in_ch={in_ch}")

    tr_b, te_b = build_region_splits(args.region, args.data_root, tin, tout, mcfg,
                                     cfg.paths.lcz_tif_path, cfg.paths.dem_tif_path,
                                     args.split_ratio)
    tr_ds, te_ds = _DictDS(tr_b), _DictDS(te_b)

    roots = [REPO / r.strip() for r in args.baselines_roots.split(",") if r.strip()]
    exps_filter = set(x.strip() for x in args.exps.split(",")) if args.exps else None
    experiments = discover_experiments(roots, exps_filter)
    print(f"发现 {len(experiments)} 个 A 类实验: "
          f"{[f'{r.name}/{e}' for r, e, _ in experiments]}")

    out_dir = Path(args.out_dir)
    done, failed = [], []
    for root, exp, ecfg in experiments:
        try:
            p, best = train_one(root, exp, ecfg, tr_ds, te_ds, tin, tout, H, in_ch,
                                device, out_dir, args.region, args.epochs)
            done.append((f"{root.name}/{exp}", best))
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] {root.name}/{exp} 训练失败: {exc}")
            failed.append(f"{root.name}/{exp}")

    print("\n" + "=" * 72)
    print(f"完成 {len(done)} 个，失败 {len(failed)} 个。checkpoint 在 {out_dir/args.region}/")
    for name, best in sorted(done, key=lambda x: x[1]):
        print(f"  {name:<40s} best_val={best:.5f}")
    if failed:
        print(f"失败: {failed}")


if __name__ == "__main__":
    main()
