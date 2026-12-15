"""跨区域小样本微调：冻结主干，仅微调输出头 MLP。

- 加载预训练 checkpoint（结构从 checkpoint 内的 model_config 读取）。
- 冻结除输出头 MLP（output_head.trunk + output_head.heads）以外的所有参数；
  也可配置 trainable_scope=output_head 微调整个输出头。
- 每个区域各自 8:2 切分，只在该区域自己训练/验证（局地适配）。
- 适配 8 卡 torchrun（本地 Mac 无卡不保证跑通）。

启动（单区域，8 卡）:
  torchrun --nproc_per_node=8 finetune_region/finetune.py \
      --config finetune_region/config.yaml --region beijing

启动（依次跑两个区域）见 finetune_region/run.sh。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import yaml  # noqa: E402
from config import load_config, config_to_dict  # noqa: E402
from losses import PhysicsConsistencyLoss  # noqa: E402
from model import ThermoTerrainWindModel  # noqa: E402
from utils import get_device  # noqa: E402

from dataset import build_region_datasets  # noqa: E402


# ───────────────────────── 分布式小工具 ─────────────────────────

def ddp_active():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if ddp_active() else 0


def get_world_size():
    return dist.get_world_size() if ddp_active() else 1


def is_main():
    return get_rank() == 0


def setup_distributed(backend="nccl"):
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return get_device(), False, 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        backend = "gloo"
        device = torch.device("cpu")
    dist.init_process_group(backend=backend, init_method="env://")
    return device, True, local_rank


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()
            if isinstance(v, torch.Tensor)}


def model_forward(model, batch):
    return model(hist_uv=batch["hist_uv"], hist_trh=batch["hist_trh"],
                 hist_t2m=batch["hist_t2m"], lcz=batch.get("lcz"),
                 lcz_patch=batch.get("lcz_patch"), dem_feat=batch.get("dem_feat"),
                 dem_patch=batch.get("dem_patch"))


# ───────────────────────── 冻结策略 ─────────────────────────

def apply_freeze(model, scope: str):
    """冻结全部，再按 scope 解冻。返回 (可训练参数列表, 描述)。"""
    for p in model.parameters():
        p.requires_grad_(False)

    head = model.output_head
    if scope == "output_head":
        targets = [head]
        desc = "整个输出头 output_head.*"
    else:  # head_mlp（默认）：仅输出头的 MLP（共享 trunk + 各时效 heads）
        targets = []
        if getattr(head, "trunk", None) is not None:
            targets.append(head.trunk)
        targets.append(head.heads)
        desc = "输出头 MLP: output_head.trunk + output_head.heads"

    for m in targets:
        for p in m.parameters():
            p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    return trainable, desc


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


def set_dropout(module, p):
    """把 module 内所有 nn.Dropout 的丢弃率覆盖为 p（小数据微调时加强正则）。"""
    import torch.nn as nn
    n = 0
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = p
            n += 1
    return n


# ───────────────────────── 学习率调度 ─────────────────────────

def cosine_warmup(optimizer, warmup, total):
    from torch.optim.lr_scheduler import LambdaLR
    import math

    def f(step):
        if step < warmup:
            return float(step) / max(1, warmup)
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return LambdaLR(optimizer, f)


# ───────────────────────── 验证 ─────────────────────────

@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        if batch is None:
            continue
        batch = move_batch(batch, device)
        pred = model_forward(model, batch)
        loss, _ = criterion(pred, batch["target_uv"])
        bs = batch["hist_uv"].size(0)
        tot += loss.item() * bs
        n += bs
    if ddp_active():
        t = torch.tensor([tot, n], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        tot, n = t[0].item(), t[1].item()
    model.train()
    return tot / max(1.0, n)


# ───────────────────────── 主流程 ─────────────────────────

def finetune(cfg: dict):
    device, distributed, local_rank = setup_distributed()
    torch.manual_seed(cfg.get("seed", 42))
    np.random.seed(cfg.get("seed", 42))

    # 仓库主配置：提供损失权重 + 地形 tif 路径（若 cfg 未显式给出）
    base = load_config(cfg.get("my_config", "configs/default.yaml"))
    cfg.setdefault("lcz_tif_path", str(base.paths.lcz_tif_path))
    cfg.setdefault("dem_tif_path", str(base.paths.dem_tif_path))

    # 预训练 checkpoint → 模型结构
    ckpt_path = Path(cfg["pretrained_checkpoint"])
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("model_config", base.model)
    model = ThermoTerrainWindModel(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    del ckpt

    trainable, desc = apply_freeze(model, cfg.get("trainable_scope", "head_mlp"))
    # 小样本正则：可选覆盖输出头 dropout（不设则沿用预训练 model_config 的值）
    head_dropout = cfg.get("head_dropout", None)
    n_drop = set_dropout(model.output_head, float(head_dropout)) if head_dropout is not None else 0
    tot, tr = count_params(model)
    model = model.to(device)

    if is_main():
        print("=" * 72)
        print(f"跨区域微调 | 区域={cfg['region']} | 设备={device} | world_size={get_world_size()}")
        print(f"预训练权重: {ckpt_path}")
        print(f"可训练范围: {desc}")
        if head_dropout is not None:
            print(f"输出头 dropout 覆盖为 {head_dropout}（共 {n_drop} 个 Dropout 层）")
        print(f"参数量: 总 {tot/1e6:.2f}M | 可训练 {tr/1e6:.4f}M ({100*tr/max(1,tot):.3f}%)")
        print(f"结构: tin={model_cfg.tin} tout={model_cfg.tout} d_model={model_cfg.d_model}")
        print("=" * 72)

    # 数据（该区域自身 8:2）
    train_ds, test_ds, meta = build_region_datasets(cfg, model_cfg, verbose=is_main())

    if distributed:
        train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=False)
        test_sampler = DistributedSampler(test_ds, shuffle=False, drop_last=False)
    else:
        train_sampler = test_sampler = None
    bs = int(cfg.get("batch_size", 32))
    nw = int(cfg.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=train_sampler,
                              shuffle=(train_sampler is None), num_workers=nw,
                              pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=bs, sampler=test_sampler,
                             shuffle=False, num_workers=nw, pin_memory=True)

    if distributed:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None,
                    output_device=local_rank if torch.cuda.is_available() else None,
                    find_unused_parameters=True)
    raw = model.module if distributed else model

    criterion = PhysicsConsistencyLoss(base.loss)
    epochs = int(cfg.get("epochs", 50))
    opt = torch.optim.AdamW(trainable, lr=float(cfg.get("lr", 5e-4)),
                            weight_decay=float(cfg.get("weight_decay", 1e-4)))
    total_steps = epochs * max(1, len(train_loader))
    sched = cosine_warmup(opt, int(cfg.get("warmup_steps", 50)), total_steps)
    use_amp = torch.cuda.is_available() and cfg.get("use_amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = Path(cfg.get("out_dir", "finetune_region/runs")) / str(cfg["region"])
    out_dir.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        run, cnt, t0 = 0.0, 0, time.time()
        for batch in train_loader:
            if batch is None:
                continue
            batch = move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model_forward(model, batch)
                loss, _ = criterion(pred, batch["target_uv"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, cfg.get("max_grad_norm", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            bs_ = batch["hist_uv"].size(0)
            run += loss.item() * bs_
            cnt += bs_
        train_loss = run / max(1, cnt)
        val_loss = evaluate_loss(model, test_loader, criterion, device)

        if is_main():
            print(f"Epoch {epoch}/{epochs} | train={train_loss:.5f} | val={val_loss:.5f} "
                  f"| lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s")
            ckpt_out = {
                "model_state_dict": raw.state_dict(),
                "model_config": model_cfg,
                "epoch": epoch,
                "region": cfg["region"],
                "val_loss": val_loss,
                "finetune_cfg": cfg,
                "trainable_scope": cfg.get("trainable_scope", "head_mlp"),
            }
            torch.save(ckpt_out, out_dir / "last.pth")
            if val_loss < best:
                best = val_loss
                torch.save(ckpt_out, out_dir / "best.pth")
                print(f"  >> 新最佳 val={val_loss:.5f}，已保存 {out_dir/'best.pth'}")

    if is_main():
        print(f"微调完成，最佳 val={best:.5f}。checkpoint 在 {out_dir}")
    # 干净退出，避免 DDP teardown 卡死
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def load_yaml_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main():
    ap = argparse.ArgumentParser(description="跨区域小样本微调（仅输出头 MLP）")
    ap.add_argument("--config", default="finetune_region/config.yaml")
    ap.add_argument("--region", default=None, help="覆盖配置里的 region: beijing|xiongan")
    ap.add_argument("--override", nargs="*", default=[],
                    help="临时覆盖: key=value，如 epochs=80 lr=3e-4")
    args = ap.parse_args()
    cfg = load_yaml_cfg(args.config)
    if args.region:
        cfg["region"] = args.region
    for item in args.override:
        k, v = item.split("=", 1)
        try:
            v = yaml.safe_load(v)
        except Exception:
            pass
        cfg[k] = v
    finetune(cfg)


if __name__ == "__main__":
    main()
