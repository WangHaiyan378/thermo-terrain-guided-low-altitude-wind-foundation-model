"""
配置系统 (config system).

所有可调项 —— 输出头层数、Transformer 编码器层数、融合模块层数、多头数量、
损失权重、DEM/LCZ 设置、分布式设置 —— 都集中在 YAML 配置文件中，并由本模块
解析为带类型的 dataclass。

用法::

    from config import load_config
    cfg = load_config("configs/default.yaml")
    cfg.model.num_encoder_layers   # ...

命令行可临时覆盖任意字段 (点路径)::

    python train.py --config configs/default.yaml \
        --override model.num_encoder_layers=8 train.batch_size=64

为兼容旧脚本，仍保留 ``ModelConfig`` / ``TrainConfig`` 等名称。
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


# ──────────────────────────── dataclasses ────────────────────────────


@dataclass
class PathConfig:
    chengdu_preprocessed_dir: Path = Path("./preprocessed_chengdu")
    paris_preprocessed_dir: Path = Path("./preprocessed_data")
    lcz_tif_path: Path = Path("./LCZ_data/lcz_probability_v3.tif")
    dem_tif_path: Path = Path("../../DEM/DEM/DEM/SRTM_China_250m.tif")
    checkpoint_dir: Path = Path("./checkpoints_thermo_terrain")
    output_dir: Path = Path("./output_thermo_terrain")


@dataclass
class DataConfig:
    use_chengdu: bool = True
    use_paris: bool = False
    sample_step: int = 1
    num_workers: int = 2
    pin_memory: bool = True
    prefetch_factor: int = 4


@dataclass
class ModelConfig:
    # 序列 / 高度
    tin: int = 6
    tout: int = 6
    height: int = 6
    in_channels: int = 2
    level_heights_m: Tuple[float, ...] = (10.0, 80.0, 100.0, 160.0, 220.0, 300.0)

    # Transformer 通用
    d_model: int = 192
    nhead: int = 6
    ffn_dim: int = 384
    dropout: float = 0.15
    drop_path_rate: float = 0.1

    # 三模态门控融合 (创新点 2)
    num_fusion_layers: int = 4
    fusion_nhead: Optional[int] = None   # None → 跟随 nhead
    gate_hidden_dim: int = 128

    # 主编码器 (创新点 3/4)
    num_encoder_layers: int = 6
    use_vertical_attention: bool = True

    # 时间–高度 RoPE (创新点 3)
    rope_axis_dims: Optional[Tuple[int, int, int]] = None
    rope_base: float = 10000.0

    # 多时效输出 (创新点 5)
    num_output_head_layers: int = 2
    horizon_embed_dim: int = 64
    share_output_trunk: bool = True
    # 输出头类型: "pooled"=历史时间池化(轻量,旧版); "cross_attn"=各时效cross-attention历史序列(保留时间细节)
    output_head_mode: str = "pooled"
    # 输出头 MLP 是否用 带LayerNorm+残差(ReZero) 的可深堆结构 (深输出头时必开，否则纯MLP梯度消失)
    output_mlp_residual: bool = False
    # 输出头预测目标: "delta"=预测相对持续性锚点(最后观测)的增量 (默认,易训练);
    #                "absolute"=直接预测未来风速绝对值
    output_predict_mode: str = "delta"
    # 仅 cross_attn 输出头的两条可选残差。默认 False 以**向后兼容**早期 checkpoint：
    # 老模型未用这些残差训练，默认开启会改变其前向、使同一权重评估结果变差。
    output_query_residual: bool = False   # MHA 后加 query(horizon query) 旁路残差 (标准 decoder 写法)
    output_kv_residual: bool = False      # MHA 后加 encoded Z(历史) 池化上下文残差 (第二条 skip)

    # LCZ
    num_lcz_classes: int = 101
    lcz_mode: str = "point"
    lcz_num_tokens: int = 4

    # DEM (创新点 1)
    use_dem: bool = True
    dem_mode: str = "patch3x3"
    dem_num_tokens: int = 4
    dem_patch_size: int = 3
    # DEM 原始特征维度 (elevation, slope, roughness, eastness, northness, tpi)
    dem_feat_dim: int = 6

    # ── 消融开关 (ablation switches) ──
    use_meteo: bool = True        # 是否输入温湿度 (动态热力状态)
    use_lcz: bool = True          # 是否输入 LCZ 下垫面类型
    # use_dem 见上：是否输入 DEM 高程地形
    use_fusion: bool = True       # True=三模态门控融合; False=朴素拼接基线
    use_output_head: bool = True  # True=多时效自适应输出头; False=简单线性输出基线


@dataclass
class LossConfig:
    lambda_base: float = 1.0
    lambda_tendency: float = 0.15
    lambda_shear: float = 0.15
    lambda_highwind: float = 0.30
    highwind_threshold: float = 0.6
    lambda_fluct: float = 0.20
    lambda_spectral: float = 0.10
    horizon_alpha: float = 0.6


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 5e-4
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    seed: int = 42
    validate_every: int = 1
    use_amp: bool = True
    augment_noise: float = 0.03
    max_train_batches: int = -1
    max_val_batches: int = -1


@dataclass
class DistributedConfig:
    backend: str = "nccl"
    find_unused_parameters: bool = False


@dataclass
class EvalConfig:
    batch_size: int = 16
    num_workers: int = 2
    pin_memory: bool = True
    prefetch_factor: int = 4
    max_batches: int = -1
    use_chengdu: bool = True
    use_paris: bool = False
    # 风向 RMSE 时过滤掉风速过小的样本 (m/s)，避免低风速下风向噪声主导
    dir_speed_threshold: float = 2.0
    # 风玫瑰图：是否绘制 + 采样点上限 (防止散点过多)
    make_plots: bool = True
    windrose_max_points: int = 8000
    # 预测曲线图：画 历史风速 + 预测 + 真实 三条曲线的样本数 (每个高度层各出一张图)
    curve_samples: int = 12


@dataclass
class Config:
    """聚合配置 (top-level)."""
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


# ──────────────────────────── loader ────────────────────────────


_PATH_FIELDS = {
    "chengdu_preprocessed_dir", "paris_preprocessed_dir", "lcz_tif_path",
    "dem_tif_path", "checkpoint_dir", "output_dir",
}


def _coerce_value(name: str, value: Any, current: Any) -> Any:
    """把 YAML 标量强转成 dataclass 字段需要的类型。"""
    if name in _PATH_FIELDS and value is not None:
        return Path(value)
    if isinstance(current, tuple) and isinstance(value, list):
        return tuple(value)
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool) and value is not None:
        # 允许 None 透传 (例如 rope_axis_dims)
        if isinstance(value, (int, float, str)):
            try:
                return int(value)
            except (TypeError, ValueError):
                return value
    if isinstance(current, float) and value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    return value


def _apply_dict(dc, overrides: dict):
    """把字典里的字段写入 dataclass 实例 (就地)。"""
    valid = {f.name for f in fields(dc)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"未知配置字段 '{key}' (in {type(dc).__name__}); "
                           f"合法字段: {sorted(valid)}")
        cur = getattr(dc, key)
        setattr(dc, key, _coerce_value(key, value, cur))


def load_config(path: Optional[str | Path] = None) -> Config:
    """读取 YAML 配置文件，返回 :class:`Config`。path 为 None 时返回纯默认值。"""
    cfg = Config()
    if path is None:
        return cfg
    if yaml is None:
        raise RuntimeError("需要 PyYAML：pip install pyyaml")
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section_map = {
        "paths": cfg.paths,
        "data": cfg.data,
        "model": cfg.model,
        "loss": cfg.loss,
        "train": cfg.train,
        "distributed": cfg.distributed,
        "eval": cfg.eval,
    }
    for section, target in section_map.items():
        if section in raw and raw[section]:
            _apply_dict(target, raw[section])
    return cfg


def apply_overrides(cfg: Config, overrides: List[str]) -> Config:
    """应用形如 ``model.num_encoder_layers=8`` 的命令行覆盖。"""
    section_map = {
        "paths": cfg.paths, "data": cfg.data, "model": cfg.model,
        "loss": cfg.loss, "train": cfg.train, "distributed": cfg.distributed,
        "eval": cfg.eval,
    }
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项需为 key=value 形式: {item!r}")
        key, value = item.split("=", 1)
        parts = key.split(".")
        if len(parts) != 2 or parts[0] not in section_map:
            raise ValueError(f"覆盖键需为 <section>.<field>: {key!r}")
        section, field_name = parts
        # YAML 解析单值以支持 true/false/数字/列表
        parsed = yaml.safe_load(value) if yaml is not None else value
        _apply_dict(section_map[section], {field_name: parsed})
    return cfg


def config_to_dict(cfg: Any) -> dict:
    """递归把 dataclass 转为可打印 / 可序列化的 dict (Path → str)。"""
    if is_dataclass(cfg):
        return {f.name: config_to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    if isinstance(cfg, Path):
        return str(cfg)
    if isinstance(cfg, (list, tuple)):
        return [config_to_dict(v) for v in cfg]
    return cfg
