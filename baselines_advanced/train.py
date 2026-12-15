"""
可复用 baseline 训练脚本。**只需改 --exp 文件夹名即可训练不同模型。**

单卡（本地调试）:
    python baselines/train.py --exp dlinear

8 卡分布式（服务器，与主仓库一致）:
    torchrun --standalone --nproc_per_node=8 baselines/train.py --exp dlinear

读取 baselines/<exp>/config.yaml，按其中 model.name 从注册表构造模型，在主仓库
预处理风速数据 (train/val split) 上训练，保存 epoch_*.pth + best.pth 到
baselines/<exp>/checkpoints/。Persistence 等无参模型自动跳过训练，直接存权重。
所有命令都在主仓库根目录运行。
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

import common as C
from registry import build_model, is_trainable


def load_exp_config(exp_dir: Path) -> dict:
    with open(exp_dir / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_ddp():
    """识别 torchrun 环境。返回 (is_ddp, rank, world_size, local_rank)。"""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, dist.get_rank(), dist.get_world_size(), local_rank
    return False, 0, 1, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="baselines_advanced/ 下的实验文件夹名")
    ap.add_argument("--baselines-root", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()

    is_ddp, rank, world_size, local_rank = setup_ddp()
    is_main = (rank == 0)

    def log(*a, **k):
        if is_main:
            print(*a, **k, flush=True)

    exp_dir = Path(args.baselines_root) / args.exp
    cfg = load_exp_config(exp_dir)
    main_cfg = C.get_main_config(cfg["data"]["main_config"])

    if is_ddp:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else
                              ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(cfg.get("seed", 42) + rank)

    tin = main_cfg.model.tin
    tout = main_cfg.model.tout
    H = main_cfg.model.height
    channels = H * main_cfg.model.in_channels
    name = cfg["model"]["name"]
    model = build_model(name, tin, tout, channels, cfg["model"].get("params", {})).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ckpt_dir = exp_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    log("=" * 72)
    log(f"实验: {args.exp} | 模型: {name} | 设备: {device} | "
        f"{'DDP '+str(world_size)+'卡' if is_ddp else '单进程'}")
    log(f"输入(L={tin},C={channels}) → 输出(P={tout},C={channels}) | 参数量: {n_params:,}")
    log("=" * 72)

    meta = {"exp": args.exp, "model_name": name, "model_params": cfg["model"].get("params", {}),
            "tin": tin, "tout": tout, "height": H, "channels": channels,
            "in_channels": main_cfg.model.in_channels, "main_config": cfg["data"]["main_config"]}

    # 无参模型：直接保存即可（仅主进程）
    if not is_trainable(name):
        if is_main:
            torch.save({"model_state_dict": model.state_dict(), "epoch": 0, **meta},
                       ckpt_dir / "best.pth")
            log(f"[{name}] 无需训练，已保存 {ckpt_dir/'best.pth'}")
        if is_ddp:
            dist.destroy_process_group()
        return

    tr = cfg["train"]
    log("正在构建训练集 DataLoader（扫描 h5 分片建索引，可能需要数十秒）...")
    train_loader, train_sampler = C.build_series_loader(
        main_cfg, "train", tr["batch_size"], num_workers=tr.get("num_workers", 4),
        attach_month=False, shuffle=True, distributed=is_ddp)
    log("正在构建验证集 DataLoader ...")
    val_loader, _ = C.build_series_loader(
        main_cfg, "val", tr["batch_size"], num_workers=tr.get("num_workers", 4),
        attach_month=False, shuffle=False, distributed=is_ddp)
    log(f"训练样本≈{len(train_loader.dataset):,} | 验证样本≈{len(val_loader.dataset):,} "
        f"| 本进程每轮 batch 数≈{len(train_loader):,} (×{world_size}卡)")

    # DDP 包装。find_unused_parameters 默认开启：部分第三方架构存在条件分支导致
    # 某些参数未参与本次前向，DDP 否则会报 "unused parameters" 而崩溃。
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=tr.get("ddp_find_unused_parameters", True))

    loss_name = tr.get("loss", "mse").lower()
    criterion = nn.MSELoss() if loss_name == "mse" else nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"],
                           weight_decay=tr.get("weight_decay", 0.0))
    epochs = tr["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = (device.type == "cuda") and tr.get("use_amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    max_tb = tr.get("max_train_batches", -1)
    max_vb = tr.get("max_val_batches", -1)

    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None
    log_interval = tr.get("log_interval", 200)
    grad_clip = tr.get("grad_clip", 5.0)
    total_tb = max_tb if max_tb > 0 else len(train_loader)

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        if is_ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        run, cnt, skipped = 0.0, 0, 0
        iterator = enumerate(train_loader)
        if tqdm is not None and is_main:
            iterator = tqdm(iterator, total=total_tb, desc=f"Epoch {epoch}/{epochs}",
                            ncols=100, leave=False)
        for i, batch in iterator:
            if batch is None:
                continue
            hist = batch["hist_uv"].to(device, non_blocking=True)
            tgt = batch["target_uv"].to(device, non_blocking=True)
            x = C.flatten_uv(hist)
            y_true = C.flatten_uv(tgt)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                y = model(x)
                loss = criterion(y, y_true)
            # nan/inf 保护：跳过坏 batch，避免污染权重
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item() * x.shape[0]
            cnt += x.shape[0]
            if tqdm is not None and is_main:
                iterator.set_postfix(loss=f"{run/max(cnt,1):.4f}")
            elif is_main and (i + 1) % log_interval == 0:
                log(f"  Epoch {epoch} | batch {i+1}/{total_tb} | "
                    f"loss={run/max(cnt,1):.5f} | {time.time()-t0:.0f}s")
            if max_tb > 0 and (i + 1) >= max_tb:
                break
        sched.step()
        train_loss = run / max(cnt, 1)
        if skipped > 0:
            log(f"  [warn] 本轮跳过 {skipped} 个 nan/inf batch（如大量出现请关 AMP: use_amp=false）")

        # 验证（各卡分片 → all_reduce 汇总）
        model.eval()
        vr, vc = 0.0, 0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if batch is None:
                    continue
                hist = batch["hist_uv"].to(device, non_blocking=True)
                tgt = batch["target_uv"].to(device, non_blocking=True)
                y = model(C.flatten_uv(hist))
                vr += criterion(y, C.flatten_uv(tgt)).item() * hist.shape[0]
                vc += hist.shape[0]
                if max_vb > 0 and (i + 1) >= max_vb:
                    break
        if is_ddp:
            t = torch.tensor([vr, vc], dtype=torch.float64, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            vr, vc = t[0].item(), t[1].item()
        val_loss = vr / max(vc, 1)
        log(f"Epoch {epoch}/{epochs} | train={train_loss:.5f} | val={val_loss:.5f} "
            f"| lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s")

        if is_main:
            state = (model.module if is_ddp else model).state_dict()
            ck = {"model_state_dict": state, "epoch": epoch, "val_loss": val_loss, **meta}
            torch.save(ck, ckpt_dir / f"epoch_{epoch:03d}.pth")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ck, ckpt_dir / "best.pth")
                log(f"  >> 新最佳 val={val_loss:.5f}，已保存 best.pth")
        else:
            best_val = min(best_val, val_loss)

    log(f"训练完成，最佳 val={best_val:.5f}")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
