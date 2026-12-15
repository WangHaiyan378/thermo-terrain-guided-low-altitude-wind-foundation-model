"""
可复用 baseline 评估脚本。**只需改 --exp 即可评估不同模型。**

单卡:
    python baselines/evaluate.py --exp dlinear
8 卡分布式（评估集分片推理 + 汇总，与主仓库一致）:
    torchrun --standalone --nproc_per_node=8 baselines/evaluate.py --exp dlinear

同时在两套数据上评估，口径与主仓库一致：
  1) 主仓库评估集 (test split)：复用 evaluate.py 的全部指标/CSV/风玫瑰/曲线
     (u/v/风速/风向 RMSE/MAE/ACC，分高度、分时效、分季节)。
  2) 真实雷达数据集 (real_data/*.xlsx)：复用 evaluate_realdata.py 的数据管线与口径
     (含持续性基线对比)。真实数据量小，仅在主进程单卡上跑。

所有命令都在主仓库根目录运行。
"""
from __future__ import annotations

import argparse
import os
import pathlib
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

pathlib.WindowsPath = pathlib.PosixPath  # type: ignore

import common as C
from registry import build_model


def setup_ddp():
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
    ap.add_argument("--exp", required=True)
    ap.add_argument("--baselines-root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--checkpoint", default=None, help="默认用 <exp>/checkpoints/best.pth")
    ap.add_argument("--real-dir", default=None, help="真实雷达 xlsx 目录；默认 ../real_data")
    ap.add_argument("--skip-realdata", action="store_true")
    ap.add_argument("--dir-speed-threshold", type=float, default=2.0)
    ap.add_argument("--max-batches", type=int, default=-1)
    args = ap.parse_args()

    is_ddp, rank, world_size, local_rank = setup_ddp()
    is_main = (rank == 0)

    def log(*a, **k):
        if is_main:
            print(*a, **k, flush=True)

    exp_dir = Path(args.baselines_root) / args.exp
    with open(exp_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else exp_dir / "checkpoints" / "best.pth"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    if is_ddp:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else
                              ("mps" if torch.backends.mps.is_available() else "cpu"))
    main_cfg = C.get_main_config(ckpt.get("main_config", cfg["data"]["main_config"]))

    tin, tout = ckpt["tin"], ckpt["tout"]
    H, channels = ckpt["height"], ckpt["channels"]
    in_ch = ckpt.get("in_channels", 2)
    name = ckpt["model_name"]
    model = build_model(name, tin, tout, channels, ckpt.get("model_params", {})).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    out_root = exp_dir / "eval"
    log("=" * 72)
    log(f"评估实验: {args.exp} | 模型: {name} | epoch={ckpt.get('epoch')} | 设备: {device} | "
        f"{'DDP '+str(world_size)+'卡' if is_ddp else '单进程'}")
    log("=" * 72)

    # 1) 主评估集（分布式分片 + 汇总）
    log("\n>>> [1/2] 主仓库评估集 (test split)")
    C.evaluate_on_testset(
        model, main_cfg, device, out_root / "testset",
        batch_size=cfg.get("eval", {}).get("batch_size", 256),
        num_workers=cfg.get("eval", {}).get("num_workers", 4),
        dir_speed_threshold=args.dir_speed_threshold,
        make_plots=cfg.get("eval", {}).get("make_plots", True),
        curve_samples=cfg.get("eval", {}).get("curve_samples", 12),
        max_batches=args.max_batches, distributed=is_ddp)

    # 2) 真实雷达数据（量小，仅主进程单卡）
    if not args.skip_realdata and is_main:
        real_dir = args.real_dir or str(Path(args.baselines_root).parent / "real_data")
        log(f"\n>>> [2/2] 真实雷达数据集 ({real_dir})")
        C.evaluate_on_realdata(
            model, device, real_dir, H, tin, tout, in_ch,
            out_root / "realdata", dir_speed_threshold=args.dir_speed_threshold,
            curve_samples=cfg.get("eval", {}).get("curve_samples", 6))

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    log(f"\n全部结果已保存到 {out_root}/  (testset/ 与 realdata/)")


if __name__ == "__main__":
    main()
