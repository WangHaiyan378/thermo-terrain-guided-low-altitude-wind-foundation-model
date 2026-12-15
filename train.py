"""
训练入口：热力–地形条件化多高度层风速预测模型。

特性
----
* 配置完全由 YAML 驱动 (configs/default.yaml)，命令行 ``--override`` 可临时覆盖
  任意字段 (层数 / 多头数 / 损失权重 等)。
* 设备自适应：CUDA (服务器) / Apple MPS (Mac 本机) / CPU。
* 分布式 (DDP)：在 8 卡 Linux 服务器上用 torchrun 启动即可数据并行训练；
  本机单卡 / CPU / MPS 直接 ``python train.py`` 运行。
* 每次启动在终端打印完整配置 + 模型参数量 (逐模块明细)。

本机 (Mac) 调试::

    python train.py --config configs/default.yaml \
        --override train.max_train_batches=5 train.epochs=1 train.batch_size=4

8 卡 Linux 服务器 (DDP)::

    torchrun --standalone --nproc_per_node=8 train.py --config configs/default.yaml \
        --override train.batch_size=64
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

# 默认抑制 NCCL 拓扑刷屏 (Ring/Tree/Channel 建链日志)。
# 排查多卡通信问题时设 NCCL_VERBOSE=1 即可恢复 INFO 级别详细日志。
if os.environ.get("NCCL_VERBOSE", "0") != "1":
    os.environ["NCCL_DEBUG"] = "WARN"

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from config import Config, apply_overrides, config_to_dict, load_config
from dem_loader import DEMLoader
from losses import PhysicsConsistencyLoss
from model import ThermoTerrainWindModel
from preprocessed_dataset import build_dataset, create_collate_fn
from utils import get_device, save_checkpoint, set_seed


# ──────────────────────── 分布式工具 ────────────────────────


def ddp_is_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if ddp_is_active() else 0


def get_world_size() -> int:
    return dist.get_world_size() if ddp_is_active() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed(cfg: Config):
    """若由 torchrun 启动 (存在 RANK/WORLD_SIZE 环境变量) 则初始化进程组。

    返回 (device, is_distributed, local_rank)。
    """
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return get_device(), False, 0

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        backend = cfg.distributed.backend
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        # CPU 多进程调试 (服务器无卡 / 本机) 用 gloo
        backend = "gloo"
        device = torch.device("cpu")
    dist.init_process_group(backend=backend, init_method="env://")
    return device, True, local_rank


# ──────────────────────── 调度器 ────────────────────────


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


# ──────────────────────── 参数打印 ────────────────────────


def _human(n: int) -> str:
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return str(n)


def _trainable(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def print_model_summary(model: torch.nn.Module):
    total = _trainable(model)
    print(f"模型参数量 (trainable): {total:,}  ({_human(total)})")
    print(f"  {'模块 (top-level module)':<28s}  {'参数':>14s}  {'占比':>7s}")
    print(f"  {'-' * 28}  {'-' * 14}  {'-' * 7}")
    for name, child in model.named_children():
        cnt = _trainable(child)
        if cnt == 0:
            continue
        print(f"  {name:<28s}  {cnt:>14,}  {cnt / max(total, 1) * 100:>6.2f}%")


def print_config(cfg: Config):
    import json
    print("=" * 78)
    print("有效配置 (effective config):")
    print(json.dumps(config_to_dict(cfg), ensure_ascii=False, indent=2))
    print("=" * 78)


# ──────────────────────── 数据 ────────────────────────


def make_dem_loader(cfg: Config):
    if not cfg.model.use_dem:
        return None
    loader = DEMLoader(cfg.paths.dem_tif_path, patch_size=cfg.model.dem_patch_size,
                       verbose=is_main_process())
    if is_main_process() and not loader._available:
        print("!" * 78)
        print("[严重告警] use_dem=True 但 DEM 栅格不可用，将退化为【全零高程特征】！")
        print(f"  期望路径: {cfg.paths.dem_tif_path}")
        print("  请确认: (1) 路径正确(建议绝对路径)  (2) 已安装 rasterio")
        print("  如确实不需要 DEM，请在配置中设置 model.use_dem=false")
        print("!" * 78)
    return loader


def build_loader(cfg: Config, dem_loader, split, distributed):
    load_patch = (cfg.model.lcz_mode == "patch3x3")
    dataset = build_dataset(
        paris_root=cfg.paths.paris_preprocessed_dir,
        chengdu_root=cfg.paths.chengdu_preprocessed_dir,
        split=split,
        sample_step=cfg.data.sample_step,
        load_lcz_patch=load_patch,
        use_paris=cfg.data.use_paris,
        use_chengdu=cfg.data.use_chengdu,
        verbose=is_main_process(),
        dem_loader=dem_loader,
        use_dem=cfg.model.use_dem,
        dem_mode=cfg.model.dem_mode,
    )
    sampler = None
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=(split == "train"))
    num_workers = 0 if sys.platform == "win32" else cfg.data.num_workers
    # 仅在多 worker 时启用持久化与预取：复用 HDF5 句柄缓存并提前装载下一批
    extra = {}
    if num_workers > 0:
        extra["persistent_workers"] = True
        extra["prefetch_factor"] = getattr(cfg.data, "prefetch_factor", 4)
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=(sampler is None and split == "train"),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=(split == "train" and distributed),
        collate_fn=create_collate_fn(load_lcz_patch=load_patch,
                                     use_dem=cfg.model.use_dem,
                                     dem_mode=cfg.model.dem_mode),
        **extra,
    )
    return loader, sampler


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def model_forward(model, batch):
    return model(
        hist_uv=batch["hist_uv"],
        hist_trh=batch["hist_trh"],
        hist_t2m=batch["hist_t2m"],
        lcz=batch.get("lcz"),
        lcz_patch=batch.get("lcz_patch"),
        dem_feat=batch.get("dem_feat"),
        dem_patch=batch.get("dem_patch"),
    )


@torch.no_grad()
def validate(model, loader, criterion, device, max_batches=-1):
    model.eval()
    total, count = 0.0, 0
    pbar = loader
    if is_main_process():
        pbar = tqdm(loader, desc="Validating", unit="batch")
    for i, batch in enumerate(pbar):
        if batch is None:
            continue
        batch = move_batch(batch, device)
        pred = model_forward(model, batch)
        loss, _ = criterion(pred, batch["target_uv"])
        bs = batch["hist_uv"].size(0)
        total += loss.item() * bs
        count += bs
        if max_batches > 0 and (i + 1) >= max_batches:
            break
    # 跨进程汇总
    if ddp_is_active():
        t = torch.tensor([total, count], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        total, count = t[0].item(), t[1].item()
    return total / max(count, 1)


# ──────────────────────── 训练主循环 ────────────────────────


def train(cfg: Config, resume_path=None):
    device, distributed, local_rank = setup_distributed(cfg)
    set_seed(cfg.train.seed + get_rank())

    if is_main_process():
        print("=" * 78)
        print(f"设备: {device} | 分布式: {distributed} | world_size: {get_world_size()}")
        if device.type == "cuda":
            print(f"  GPU[{local_rank}]: {torch.cuda.get_device_name(local_rank)}")
            torch.backends.cudnn.benchmark = True
        print_config(cfg)

    dem_loader = make_dem_loader(cfg)
    train_loader, train_sampler = build_loader(cfg, dem_loader, "train", distributed)
    val_loader, _ = build_loader(cfg, dem_loader, "val", distributed)

    model = ThermoTerrainWindModel(cfg.model).to(device)
    if is_main_process():
        print(f"架构: fusion={cfg.model.num_fusion_layers}层, "
              f"encoder={cfg.model.num_encoder_layers}层, "
              f"output_head={cfg.model.num_output_head_layers}层, "
              f"d_model={cfg.model.d_model}, nhead={cfg.model.nhead}, "
              f"vertical_attn={cfg.model.use_vertical_attention}, "
              f"use_dem={cfg.model.use_dem}")
        print_model_summary(model)
        print("=" * 78)

    if distributed:
        ddp_kwargs = dict(find_unused_parameters=cfg.distributed.find_unused_parameters)
        if device.type == "cuda":
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, **ddp_kwargs)
        else:
            model = DDP(model, **ddp_kwargs)

    criterion = PhysicsConsistencyLoss(cfg.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    total_steps = cfg.train.epochs * max(1, len(train_loader))
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.train.warmup_steps, total_steps)

    use_amp = cfg.train.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_loss = float("inf")
    start_epoch, global_step = 1, 0
    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        (model.module if distributed else model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        best_loss = ckpt.get("best_val_loss", float("inf"))
        if is_main_process():
            print(f"从 {resume_path} 恢复：epoch={start_epoch}, best_val={best_loss:.6f}")

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        running = {"total": 0.0, "main": 0.0, "tendency": 0.0,
                   "shear": 0.0, "highwind": 0.0, "fluct": 0.0}
        count = 0
        start = time.time()

        pbar = train_loader
        if is_main_process():
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.train.epochs}", unit="batch")
        for i, batch in enumerate(pbar):
            if batch is None:
                continue
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model_forward(model, batch)
                loss, terms = criterion(pred, batch["target_uv"])
            if torch.isnan(loss):
                raise RuntimeError(f"NaN loss at epoch={epoch}, batch={i}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            bs = batch["hist_uv"].size(0)
            for k in running:
                running[k] += terms[k].item() * bs
            count += bs
            if is_main_process():
                pbar.set_postfix({
                    "loss": f"{running['total'] / max(count, 1):.4f}",
                    "main": f"{running['main'] / max(count, 1):.4f}",
                    "hw": f"{running['highwind'] / max(count, 1):.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.1e}",
                })
            if cfg.train.max_train_batches > 0 and (i + 1) >= cfg.train.max_train_batches:
                break

        train_loss = running["total"] / max(count, 1)
        val_loss = validate(model, val_loader, criterion, device,
                            max_batches=cfg.train.max_val_batches)

        if is_main_process():
            elapsed = time.time() - start
            print(f"Epoch {epoch}/{cfg.train.epochs} | train={train_loss:.4f} "
                  f"(main={running['main'] / max(count, 1):.4f} "
                  f"tend={running['tendency'] / max(count, 1):.4f} "
                  f"shear={running['shear'] / max(count, 1):.4f} "
                  f"hw={running['highwind'] / max(count, 1):.4f} "
                  f"fluct={running['fluct'] / max(count, 1):.4f}) | "
                  f"val={val_loss:.4f} | lr={scheduler.get_last_lr()[0]:.1e} | {elapsed:.1f}s")

            raw_model = model.module if distributed else model
            checkpoint = {
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": min(best_loss, val_loss),
                "config": config_to_dict(cfg),
                "model_config": cfg.model,
            }
            ep = save_checkpoint(checkpoint, cfg.paths.checkpoint_dir,
                                 filename=f"epoch_{epoch:03d}.pth")
            print(f"  >> 已保存本轮 checkpoint: {ep}")
            if val_loss < best_loss:
                best_loss = val_loss
                p = save_checkpoint(checkpoint, cfg.paths.checkpoint_dir, filename="best.pth")
                print(f"  >> 新最佳 val={val_loss:.4f}，已保存: {p}")

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return cfg.paths.checkpoint_dir / "best.pth"


def parse_args():
    ap = argparse.ArgumentParser(description="热力–地形条件化风速预测训练")
    ap.add_argument("--config", type=str, default="configs/default.yaml",
                    help="YAML 配置文件路径")
    ap.add_argument("--override", nargs="*", default=None,
                    help="临时覆盖，如 model.num_encoder_layers=8 train.batch_size=64")
    ap.add_argument("--resume", type=str, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.override:
        cfg = apply_overrides(cfg, args.override)
    best = train(cfg, resume_path=args.resume)
    if is_main_process():
        print(f"训练完成。最佳模型: {best}")


if __name__ == "__main__":
    main()
