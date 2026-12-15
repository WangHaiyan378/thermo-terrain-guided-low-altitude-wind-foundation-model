"""把「我的主模型」与各 baseline 的 历史+真实+预测 曲线画到同一张图，便于直观对比。

分两类（口径不同，不强行混在一张）：
  A 类（同口径，可精确对齐同一批样本，tin=主配置、u/v 多变量）：
     - 我的主模型
     - baselines/*、baselines_advanced/*、baselines_wind/{fftransformer,mriformer}
     每个高度层输出：
       * 每个 baseline 文件夹一张（我的模型 vs 该文件夹内所有模型）
       * 一张全部汇总图（我的模型 vs 所有 A 类模型）
     数据源：主测试集 + 真实雷达数据（均可）。

  B 类（分解模型，tin=96、speed-only、因果分解，逐高度独立权重）：
     - baselines_wind/{eemd_transformer,dbo_vmd_tcn_transformer,iceemdan_mfe_lstm_informer}
     单独出图（不与 A 类混）：
       * 真实数据：同一连续序列上对齐，所有分解模型 + observed + persistence 一张图
       * 测试缓存：各模型用各自缓存，逐模型出图

用法示例：
  python compare_curves.py --my-checkpoint checkpoints_xxx/best.pth --heights all --data both
  python compare_curves.py --my-checkpoint xxx/best.pth --heights 160 --n-samples 12
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import evaluate as EV                 # noqa: E402  主仓库评估工具
import evaluate_realdata as ER        # noqa: E402
from config import load_config        # noqa: E402

WIND_SCALE = 20.0
MODEL_HEIGHTS = [10.0, 80.0, 100.0, 160.0, 220.0, 300.0]
LEVEL_HEIGHT_M = {"L01": 10.0, "L03": 80.0, "L04": 100.0,
                  "L07": 160.0, "L10": 220.0, "L14": 300.0}
M_TO_LEVEL = {v: k for k, v in LEVEL_HEIGHT_M.items()}
DECOMP_NAMES = {"EEMD_Transformer", "DBO_VMD_TCN_Transformer",
                "ICEEMDAN_MFE_LSTM_Informer"}
# 切换 baseline 文件夹时需要清掉的同名模块，避免跨目录串味
_CONFLICT_MODS = ["registry", "common", "models", "official_models",
                  "official_fft", "official_mri", "decomp_models"]


# ───────────────────────── 小工具 ─────────────────────────

def _speed(uv):
    return np.sqrt(uv[..., 0] ** 2 + uv[..., 1] ** 2 + 1e-8)


def _flatten_uv(uv):
    B, L, H, C = uv.shape
    return uv.reshape(B, L, H * C)


def _unflatten_uv(x, H, in_ch=2):
    B, P, _ = x.shape
    return x.reshape(B, P, H, in_ch)


def parse_heights(s):
    s = (s or "").strip().lower()
    if s in ("", "all"):
        return list(range(len(MODEL_HEIGHTS))), list(MODEL_HEIGHTS)
    idxs = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        hm = LEVEL_HEIGHT_M[tok.upper()] if tok.upper() in LEVEL_HEIGHT_M else float(tok)
        # 取最接近的模型高度层
        idx = int(np.argmin([abs(hm - h) for h in MODEL_HEIGHTS]))
        idxs.append(idx)
    return idxs, [MODEL_HEIGHTS[i] for i in idxs]


def _ensure_root_on_path(root: Path):
    """把某个 baseline 根目录设为最高优先级(并清理同名模块缓存)，不导入任何模块。

    分解模型只需 import decomp_models / decomp_utils / decomp_dataset，绝不能触发
    registry(它会连带 import official_mri → _mri_src，官方文件不自管路径而报错)。
    """
    for m in _CONFLICT_MODS:
        sys.modules.pop(m, None)
    for p in (str(root), str(REPO)):
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(REPO))   # 主仓库其次
    sys.path.insert(0, str(root))   # 该文件夹最先


def _load_root_registry(root: Path):
    """把某个 baseline 根目录设为最高优先级并加载它的 registry 模块(A 类建模用)。"""
    _ensure_root_on_path(root)
    # 预导入 vendored 子包(此刻 root 在 path 首位)，避免 official_* 内部临时改 sys.path
    # 后 official_mri 的 `from _mri_src ...` 找不到子包。子包不存在则忽略。
    for sub in ("_fft_src", "_mri_src.MRIformer_arch"):
        try:
            importlib.import_module(sub)
        except Exception:
            pass
    return importlib.import_module("registry")


# ───────────────────────── 模型发现 / 加载 ─────────────────────────

def discover_aclass(root: Path):
    """返回该文件夹下 A 类(非分解) 且有 checkpoint 的 (exp_name, ckpt_path)。"""
    out = []
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        ck = d / "checkpoints" / "best.pth"
        if not ck.exists():
            continue
        try:
            meta = torch.load(str(ck), map_location="cpu", weights_only=False)
        except Exception:
            continue
        if meta.get("model_name") in DECOMP_NAMES:
            continue
        out.append((d.name, ck))
    return out


def discover_decomp(root: Path):
    """返回分解模型 exp 名列表(有任意 checkpoint 的)。"""
    out = []
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        has = list(d.glob("checkpoints*/best.pth"))
        if not has:
            continue
        # 判定是否分解模型：任取一个 ckpt 读 model_name
        try:
            meta = torch.load(str(has[0]), map_location="cpu", weights_only=False)
        except Exception:
            continue
        if meta.get("model_name") in DECOMP_NAMES:
            out.append(d.name)
    return out


def find_decomp_ckpt(exp_dir: Path, level: str):
    """给定高度层名(L07 等)找该层的 checkpoint；找不到回退到共享 checkpoints/。"""
    cands = sorted(exp_dir.glob(f"checkpoints*{level}*/best.pth"))
    if cands:
        return cands[0]
    shared = exp_dir / "checkpoints" / "best.pth"
    return shared if shared.exists() else None


def build_aclass_model(root: Path, ckpt, device):
    reg = _load_root_registry(root)
    name = ckpt["model_name"]
    model = reg.build_model(name, ckpt["tin"], ckpt["tout"], ckpt["channels"],
                            ckpt.get("model_params", {}))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


# ───────────────────────── 推理 ─────────────────────────

def take_n_from_loader(loader, n):
    acc = {}
    got = 0
    for batch in loader:
        if batch is None:
            continue
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                acc.setdefault(k, []).append(v)
        got += batch["hist_uv"].shape[0]
        if got >= n:
            break
    if not acc:
        return {}
    return {k: torch.cat(vs)[:n] for k, vs in acc.items()}


@torch.no_grad()
def run_my_model(model, batch, device):
    b = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    pred = model(hist_uv=b["hist_uv"], hist_trh=b["hist_trh"], hist_t2m=b["hist_t2m"],
                 lcz=b.get("lcz"), lcz_patch=b.get("lcz_patch"),
                 dem_feat=b.get("dem_feat"), dem_patch=b.get("dem_patch"))
    return (pred.cpu() * WIND_SCALE).numpy()      # (n,tout,H,2)


@torch.no_grad()
def run_aclass_model(model, hist_uv_norm, H, in_ch, device):
    x = _flatten_uv(hist_uv_norm.to(device))
    y = model(x)
    y = _unflatten_uv(y, H, in_ch).cpu() * WIND_SCALE
    return y.numpy()                               # (n,tout,H,2)


# ───────────────────────── 画图（多模型叠加） ─────────────────────────

def plot_multi(hist_spd, true_spd, preds, out_path, title, n_show=12):
    """hist_spd (N,Lh)；true_spd (N,tout)；preds: dict name->(N,tout)。
    每个样本一个子图：灰=history，蓝粗=observed，我的模型=红粗实线，其余=虚线。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n_show, hist_spd.shape[0])
    if n == 0:
        return
    Lh = hist_spd.shape[1]
    tout = true_spd.shape[1]
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.0 * nrows),
                             squeeze=False)
    x_hist = np.arange(-(Lh - 1), 1)
    x_fut = np.arange(0, tout + 1)

    names = list(preds.keys())
    others = [nm for nm in names if nm != "__MY__"]
    cmap = plt.cm.tab20(np.linspace(0, 1, max(len(others), 1)))
    color_of = {nm: cmap[i] for i, nm in enumerate(others)}

    for i in range(n):
        ax = axes[i // ncols][i % ncols]
        anchor = hist_spd[i, -1]
        ax.plot(x_hist, hist_spd[i], "-", color="0.45", lw=1.3, label="history")
        ax.plot(x_fut, np.concatenate([[anchor], true_spd[i]]),
                "-o", color="tab:blue", ms=3, lw=2.2, label="observed", zorder=5)
        if "__MY__" in preds:
            ax.plot(x_fut, np.concatenate([[anchor], preds["__MY__"][i]]),
                    "-s", color="tab:red", ms=3, lw=2.2, label="MyModel", zorder=6)
        for nm in others:
            ax.plot(x_fut, np.concatenate([[anchor], preds[nm][i]]),
                    "--", color=color_of[nm], lw=1.2, alpha=0.9, label=nm)
        ax.axvline(0, color="0.85", lw=0.8, ls=":")
        ax.set_title(f"sample #{i}", fontsize=9)
        ax.grid(alpha=0.25)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    # 图例统一放在图外
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)),
               fontsize=8, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(title, fontsize=13, y=1.0)
    fig.supxlabel("forecast hour (<=0: history, >0: future)")
    fig.supylabel("wind speed (m/s)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存 {out_path}")


# ───────────────────────── A 类：收集一批样本的所有预测 ─────────────────────────

def collect_aclass(my_model, my_model_cfg, batch, aclass_models, device):
    """batch: 含 hist_uv/target_uv(+条件) 的合并批(归一化)。
    返回 hist_spd (N,Lh,H), true_spd (N,tout,H), preds_by_exp {full_name:(N,tout,H)},
    其中 full_name = 'root/exp'；我的模型键为 '__MY__'。
    """
    hist_uv = batch["hist_uv"]                       # (N,Lh,H,2) 归一化
    H = hist_uv.shape[2]
    hist_spd = _speed(hist_uv.numpy() * WIND_SCALE)  # (N,Lh,H)
    true_spd = _speed(batch["target_uv"].numpy() * WIND_SCALE)

    preds = {}
    my_pred = run_my_model(my_model, batch, device)  # (N,tout,H,2)
    preds["__MY__"] = _speed(my_pred)

    for (root, exp_name, model, in_ch, base_tin) in aclass_models:
        try:
            # 只喂该 baseline 训练时的最后 base_tin 步(如主模型 12h、baseline 6h → 取末 6h)
            hist_in = hist_uv[:, -base_tin:] if base_tin < hist_uv.shape[1] else hist_uv
            y = run_aclass_model(model, hist_in, H, in_ch, device)
            preds[f"{root.name}/{exp_name}"] = _speed(y)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] {root.name}/{exp_name} 推理失败: {exc}")
    return hist_spd, true_spd, preds


def make_aclass_figures(hist_spd, true_spd, preds, roots, h_idxs, h_ms,
                        out_dir, data_tag, n_show):
    """按高度层出：每个文件夹一张 + 汇总一张。"""
    exp_keys = [k for k in preds if k != "__MY__"]
    for hi, hm in zip(h_idxs, h_ms):
        label = f"{int(hm)}m"
        # 每个文件夹一张
        for root in roots:
            sub = {k: preds[k] for k in exp_keys if k.startswith(root.name + "/")}
            if not sub:
                continue
            fig_preds = {"__MY__": preds["__MY__"][:, :, hi]}
            fig_preds.update({k: sub[k][:, :, hi] for k in sub})
            plot_multi(hist_spd[:, :, hi], true_spd[:, :, hi], fig_preds,
                       out_dir / data_tag / f"{root.name}_{label}.png",
                       f"[{data_tag}] MyModel vs {root.name} @ {label}", n_show)
        # 汇总一张
        fig_preds = {"__MY__": preds["__MY__"][:, :, hi]}
        fig_preds.update({k: preds[k][:, :, hi] for k in exp_keys})
        plot_multi(hist_spd[:, :, hi], true_spd[:, :, hi], fig_preds,
                   out_dir / data_tag / f"ALL_{label}.png",
                   f"[{data_tag}] MyModel vs ALL baselines @ {label}", n_show)


# ───────────────────────── B 类：分解模型（单独） ─────────────────────────

def _load_decomp_model(ckpt_path, device):
    """按 evaluate_decomp 口径构造分解模型。返回 (model, meta)。"""
    import decomp_models as DM
    reg = {"EEMD_Transformer": DM.EEMD_Transformer,
           "DBO_VMD_TCN_Transformer": DM.DBO_VMD_TCN_Transformer,
           "ICEEMDAN_MFE_LSTM_Informer": DM.ICEEMDAN_MFE_LSTM_Informer}
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    meta = {k: ckpt[k] for k in ["model_name", "model_params", "tin", "tout", "K", "method"]}
    params = dict(meta["model_params"]); params["K"] = meta["K"]
    model = reg[meta["model_name"]](seq_len=meta["tin"], pred_len=meta["tout"], **params)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), meta


def decomp_real_compare(bw_root: Path, decomp_exps, h_idxs, h_ms, real_dir,
                        device, n_show, out_dir, hist_ctx=24):
    """真实连续序列上，所有分解模型对齐到同一批窗口，画一张对比图/高度。"""
    _ensure_root_on_path(bw_root)   # 只加路径，避免触发 registry→official_mri
    import decomp_utils as DU

    files = sorted(Path(real_dir).glob("*.xlsx"))
    if not files:
        print(f"[decomp-real] 无 xlsx 于 {real_dir}，跳过")
        return
    rows = []
    for f in files:
        rows.extend(ER.read_xlsx_rows(str(f)))
    rows.sort(key=lambda r: r["time"])
    hourly = ER.resample_hourly(rows)
    u = np.stack([h["u"] for h in hourly], 0)
    v = np.stack([h["v"] for h in hourly], 0)
    speed = np.sqrt(u ** 2 + v ** 2)               # (T,H)

    for hi, hm in zip(h_idxs, h_ms):
        level = M_TO_LEVEL.get(hm, "")
        s = speed[:, hi].astype(np.float64)
        # 先为每个 exp 载入该层模型 + 元信息
        loaded = []
        for exp in decomp_exps:
            ck = find_decomp_ckpt(bw_root / exp, level)
            if ck is None:
                continue
            try:
                model, meta = _load_decomp_model(ck, device)
                loaded.append((exp, model, meta))
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] 分解模型 {exp}@{level} 载入失败: {exc}")
        if not loaded:
            continue
        tin = loaded[0][2]["tin"]; tout = loaded[0][2]["tout"]
        T = len(s)
        origins = list(range(0, T - tin - tout + 1))[:n_show]
        if not origins:
            print(f"[decomp-real] {level} 连续序列太短，跳过")
            continue
        # observed / history（共享）
        hist_spd = np.stack([s[t + tin - hist_ctx:t + tin] for t in origins]).astype(np.float32)
        true_spd = np.stack([s[t + tin:t + tin + tout] for t in origins]).astype(np.float32)
        # 每个 exp 的分解+预测（按 method 缓存分解结果）
        modes_cache = {}
        preds = {}
        for exp, model, meta in loaded:
            method, K = meta["method"], meta["K"]
            key = (method, K)
            if key not in modes_cache:
                if method == "vmd":
                    md = DU.vmd(s, K=K)
                elif method == "eemd":
                    md = DU.eemd(s, max_imf=K)
                else:
                    md = DU.ceemdan(s, max_imf=K)
                if md.shape[0] != K:
                    md = DU._fix_modes(md, K, s)
                modes_cache[key] = md
            modes = modes_cache[key]
            ps = []
            for t in origins:
                xh = modes[:, t:t + tin].astype(np.float32)
                with torch.no_grad():
                    x = torch.from_numpy(xh / WIND_SCALE)[None].to(device)
                    p = model(x).cpu().numpy()[0] * WIND_SCALE
                ps.append(p)
            preds[exp] = np.stack(ps)
        # persistence
        preds["persistence"] = np.repeat(hist_spd[:, -1:], tout, axis=1)
        label = f"{int(hm)}m"
        plot_multi(hist_spd, true_spd, preds,
                   out_dir / "decomp" / "real" / f"decomp_compare_{label}.png",
                   f"[decomp/real] 分解模型对比 @ {label}", n_show)


def decomp_test_percurve(bw_root: Path, decomp_exps, h_idxs, h_ms, cache_override,
                         device, n_show, out_dir, batch_size=512):
    """测试缓存：各分解模型用各自缓存，逐模型出图(样本不跨模型对齐)。"""
    _ensure_root_on_path(bw_root)
    from decomp_dataset import build_decomp_loader  # noqa: E402
    import yaml

    for exp in decomp_exps:
        exp_dir = bw_root / exp
        cfg = yaml.safe_load(open(exp_dir / "config.yaml", encoding="utf-8"))
        cache = cache_override or cfg["data"]["cache_dir"]
        test_path = Path(cache) / "test.h5"
        if not test_path.exists():
            print(f"[decomp-test] {exp} 无 {test_path}，跳过")
            continue
        for hi, hm in zip(h_idxs, h_ms):
            level = M_TO_LEVEL.get(hm, "")
            ck = find_decomp_ckpt(exp_dir, level)
            if ck is None:
                continue
            try:
                model, meta = _load_decomp_model(ck, device)
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {exp}@{level} 载入失败: {exc}")
                continue
            loader, _ = build_decomp_loader(test_path, batch_size, num_workers=2,
                                            shuffle=False, distributed=False, height=hm)
            hist_l, pred_l, true_l = [], [], []
            with torch.no_grad():
                for batch in loader:
                    x = batch["x"].to(device)
                    p = model(x).cpu().numpy() * WIND_SCALE
                    pred_l.append(p)
                    true_l.append(batch["y"].numpy() * WIND_SCALE)
                    hist_l.append(batch["hist_raw"].numpy() * WIND_SCALE)
                    if sum(a.shape[0] for a in hist_l) >= n_show:
                        break
            if not hist_l:
                continue
            hist = np.concatenate(hist_l)[:n_show]
            pred = np.concatenate(pred_l)[:n_show]
            true = np.concatenate(true_l)[:n_show]
            label = f"{int(hm)}m"
            plot_multi(hist, true, {exp: pred},
                       out_dir / "decomp" / "test" / f"{exp}_{label}.png",
                       f"[decomp/test] {exp} @ {label}", n_show)


# ───────────────────────── 主流程 ─────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--my-config", default="configs/default.yaml")
    ap.add_argument("--my-checkpoint", required=True)
    ap.add_argument("--my-name", default="MyModel")
    ap.add_argument("--heights", default="all",
                    help="'all' | 逗号分隔米数/层名，如 '160,100' 或 'L07'")
    ap.add_argument("--n-samples", type=int, default=12)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", choices=["test", "real", "both"], default="both")
    ap.add_argument("--baselines-roots", default="baselines,baselines_advanced,baselines_wind")
    ap.add_argument("--real-dir", default="real_data")
    ap.add_argument("--decomp-cache", default=None,
                    help="覆盖分解模型测试缓存目录(默认各 exp config 的 cache_dir)")
    ap.add_argument("--out-dir", default="compare_curves_out")
    ap.add_argument("--skip-decomp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = load_config(args.my_config)
    out_dir = Path(args.out_dir)
    h_idxs, h_ms = parse_heights(args.heights)
    roots = [REPO / r.strip() for r in args.baselines_roots.split(",") if r.strip()]

    print("=" * 72)
    print(f"设备: {device} | 高度层: {[int(h) for h in h_ms]} | 样本数: {args.n_samples} "
          f"| 数据: {args.data}")
    print("=" * 72)

    # 我的主模型
    my_model, my_model_cfg = EV.load_model(Path(args.my_checkpoint), device,
                                           fallback_model_cfg=cfg.model, verbose=True)

    # 发现 A 类 baseline，并预先构造(注意逐 root 切换 sys.path)
    aclass_models = []      # (root_path, exp_name, model, in_ch)
    for root in roots:
        for exp_name, ck in discover_aclass(root):
            try:
                ckpt = torch.load(str(ck), map_location="cpu", weights_only=False)
                # 预测步 tout 必须一致(否则未来段无法对齐)；历史步 tin 允许更短：
                # 各 baseline 只吃它自己训练时的最后 tin 步，图里仍画主模型的完整历史。
                if ckpt["tout"] != my_model_cfg.tout:
                    print(f"  [跳过] {root.name}/{exp_name}: tout={ckpt['tout']} 与主模型"
                          f"({my_model_cfg.tout})不一致")
                    continue
                if ckpt["tin"] > my_model_cfg.tin:
                    print(f"  [跳过] {root.name}/{exp_name}: tin={ckpt['tin']} > 主模型"
                          f"({my_model_cfg.tin})，历史不足以截取")
                    continue
                model = build_aclass_model(root, ckpt, device)
                aclass_models.append((root, exp_name, model, ckpt.get("in_channels", 2),
                                      ckpt["tin"]))
                note = "" if ckpt["tin"] == my_model_cfg.tin else f" (输入取最后{ckpt['tin']}步)"
                print(f"  [A类] 载入 {root.name}/{exp_name} ({ckpt['model_name']}){note}")
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {root.name}/{exp_name} 载入失败: {exc}")
    # 切回主仓库环境
    _load_root_registry(REPO) if (REPO / "registry.py").exists() else None
    for p in (str(REPO),):
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(REPO))

    # ---------- A 类：测试集 ----------
    if args.data in ("test", "both"):
        print("\n>>> A 类：主测试集")
        loader = EV.build_dataloader(cfg, split=args.split,
                                     model_config=my_model_cfg, distributed=False)
        batch = take_n_from_loader(loader, args.n_samples)
        if batch:
            hist_spd, true_spd, preds = collect_aclass(my_model, my_model_cfg, batch,
                                                       aclass_models, device)
            make_aclass_figures(hist_spd, true_spd, preds, roots, h_idxs, h_ms,
                                out_dir, "test", args.n_samples)
        else:
            print("  [warn] 测试集无样本")

    # ---------- A 类：真实数据 ----------
    if args.data in ("real", "both"):
        print("\n>>> A 类：真实雷达数据")
        files = sorted(Path(args.real_dir).glob("*.xlsx"))
        if not files:
            print(f"  [warn] 无 xlsx 于 {args.real_dir}")
        else:
            rows = []
            for f in files:
                rows.extend(ER.read_xlsx_rows(str(f)))
            rows.sort(key=lambda r: r["time"])
            hourly = ER.resample_hourly(rows)
            samples = ER.build_windows(hourly, my_model_cfg.tin, my_model_cfg.tout)
            if not samples:
                print("  [warn] 真实数据无连续窗口")
            else:
                samples = samples[:args.n_samples]
                batch = ER.make_tensors(samples, my_model_cfg.tin, my_model_cfg.tout,
                                        my_model_cfg, cfg.paths.lcz_tif_path,
                                        cfg.paths.dem_tif_path)
                hist_spd, true_spd, preds = collect_aclass(my_model, my_model_cfg, batch,
                                                           aclass_models, device)
                make_aclass_figures(hist_spd, true_spd, preds, roots, h_idxs, h_ms,
                                    out_dir, "real", args.n_samples)

    # ---------- B 类：分解模型（单独） ----------
    if not args.skip_decomp:
        bw_root = REPO / "baselines_wind"
        decomp_exps = discover_decomp(bw_root)
        if decomp_exps:
            print(f"\n>>> B 类：分解模型 {decomp_exps}")
            if args.data in ("real", "both"):
                decomp_real_compare(bw_root, decomp_exps, h_idxs, h_ms,
                                    args.real_dir, device, args.n_samples, out_dir)
            if args.data in ("test", "both"):
                decomp_test_percurve(bw_root, decomp_exps, h_idxs, h_ms,
                                     args.decomp_cache, device, args.n_samples, out_dir)
        else:
            print("\n>>> 未发现带 checkpoint 的分解模型，跳过 B 类")

    print(f"\n全部图已输出到 {out_dir}/")


if __name__ == "__main__":
    main()
