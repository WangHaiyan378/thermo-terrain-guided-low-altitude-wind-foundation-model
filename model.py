"""
热力–地形条件化多高度层风速预测模型
====================================================================

把低空风速预测从“单一动力序列建模”扩展为
``风速动力状态 — 热力条件 — 地形约束`` 的多模态条件预测 (创新点 1)。

模块结构 (对应论文图)::

    历史温湿度 ─► Meteorological Encoder ─┐
    LCZ + DEM  ─► Static Topographic Enc ─┼─► [三模态门控融合模块] ─► Transformer
    历史风速   ─► Wind Encoder ───────────┘        (创新点 2)            Encoder
                                                                      (创新点 3/4)
                                                                          │
                                                                          ▼
                                                            多时效自适应输出 (创新点 5)
                                                                          │
                                                                          ▼
                                                                    未来风速

六大创新点：
  1. 多模态热力–地形条件化框架 (温度/湿度 + LCZ/DEM)
  2. 三模态门控融合 (风速为 Query；气象+地形为 Key/Value；双 MLP 门控)
  3. 时间–高度旋转位置编码 (Time-Height RoPE)
  4. 垂直层间注意力 (沿高度维显式建模 10m–300m 层间耦合)
  5. 多时效自适应输出 (预报时效编码 + 各时效独立轻量输出头)
  6. 物理一致性抗平滑损失 (见 losses.py)

所有层数 / 多头数 / 维度均来自 config.model，可经 YAML / 命令行配置。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ────────────────────────────── helpers ──────────────────────────────


class DropPath(nn.Module):
    """Stochastic Depth：训练时随机丢弃整条残差分支。"""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep, device=x.device, dtype=x.dtype))
        return x * mask / keep


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _build_mlp(in_dim: int, hidden: int, out_dim: int, num_layers: int,
               dropout: float = 0.0, final_act: bool = False) -> nn.Sequential:
    """构造可配置层数的 MLP (num_layers 个线性层)。"""
    num_layers = max(1, int(num_layers))
    layers = []
    d = in_dim
    for i in range(num_layers - 1):
        layers += [nn.Linear(d, hidden), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    if final_act:
        layers.append(nn.GELU())
    return nn.Sequential(*layers)


class _ResidualMLPBlock(nn.Module):
    """pre-norm 残差 MLP 块 (ReZero)：x + alpha * Drop(W2(GELU(W1(LN(x)))))。

    带 LayerNorm + 残差 + ReZero (alpha 初始为 0)，初始即恒等映射，
    因此可安全堆叠数十层而不出现梯度消失 / 激活饱和。
    """

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h = self.fc2(F.gelu(self.fc1(self.norm(x))))
        return x + self.alpha * self.drop(h)


class ResidualMLP(nn.Module):
    """带 LayerNorm + 残差(ReZero) 的可深堆 MLP，接口对齐 _build_mlp。

    与纯堆叠版 _build_mlp 不同，本结构可堆叠数十层仍可训练；用于深层输出头。
    num_layers==1 时退化为单个线性层 (与 _build_mlp 行为一致)。
    暴露 .final_linear 供输出头做最后一层特殊初始化。
    """

    def __init__(self, in_dim: int, hidden: int, out_dim: int, num_layers: int,
                 dropout: float = 0.0, final_act: bool = False):
        super().__init__()
        num_layers = max(1, int(num_layers))
        self.final_act = final_act
        if num_layers == 1:
            self.in_proj = None
            self.in_drop = None
            self.blocks = nn.ModuleList()
            self.out_norm = None
            self.final_linear = nn.Linear(in_dim, out_dim)
            return
        self.in_proj = nn.Linear(in_dim, hidden)
        self.in_drop = nn.Dropout(dropout)
        # num_layers-1 个残差块 (每块含 2 个线性层，FFN 风格)
        self.blocks = nn.ModuleList([_ResidualMLPBlock(hidden, dropout)
                                     for _ in range(num_layers - 1)])
        self.out_norm = nn.LayerNorm(hidden)
        self.final_linear = nn.Linear(hidden, out_dim)

    def forward(self, x):
        if self.in_proj is None:
            y = self.final_linear(x)
            return F.gelu(y) if self.final_act else y
        x = self.in_drop(F.gelu(self.in_proj(x)))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)
        y = self.final_linear(x)
        return F.gelu(y) if self.final_act else y


def build_mlp(in_dim: int, hidden: int, out_dim: int, num_layers: int,
              dropout: float = 0.0, final_act: bool = False, residual: bool = False):
    """统一 MLP 构造入口：residual=True 时用可深堆的 ResidualMLP，否则用纯堆叠版。"""
    if residual:
        return ResidualMLP(in_dim, hidden, out_dim, num_layers, dropout, final_act)
    return _build_mlp(in_dim, hidden, out_dim, num_layers, dropout, final_act)


def _final_linear(module: nn.Module) -> nn.Linear:
    """取出 MLP 的最后一个线性层 (兼容 nn.Sequential 与 ResidualMLP)。"""
    if isinstance(module, ResidualMLP):
        return module.final_linear
    return module[-1]


# ──────────────────────── 时间–高度 RoPE (创新点 3) ────────────────────────


class TimeHeightRoPE(nn.Module):
    """
    时间–高度二维旋转位置编码。

    head_dim 被切分为 (D_t, D_h, D_w) 三个子空间：
      * D_t 子空间按 *历史时间索引* 旋转 → 表达相对时间距离 / 时滞效应；
      * D_h 子空间按 *物理高度位置* 旋转 → 表达垂直高度差 / 切变结构；
      * D_w 预留 (默认 0)。

    与普通一维位置编码不同，注意力点积可同时感知时间间隔与垂直距离。
    """

    def __init__(self, head_dim: int, axis_dims=None, base: float = 10000.0):
        super().__init__()
        if axis_dims is None:
            half = head_dim // 2
            d_t = half - (half % 2)
            d_h = head_dim - d_t
            if d_h % 2:
                d_h -= 1
            d_w = head_dim - d_t - d_h
            axis_dims = (d_t, d_h, d_w)
        axis_dims = tuple(int(d) for d in axis_dims)
        if sum(axis_dims) != head_dim:
            raise ValueError(f"axis_dims {axis_dims} 之和必须等于 head_dim ({head_dim})")
        for d in axis_dims:
            if d % 2 != 0:
                raise ValueError(f"每个 axis_dim 必须为偶数 (RoPE 成对旋转); got {axis_dims}")
        self.head_dim = head_dim
        self.axis_dims = axis_dims
        self.base = base
        for i, d in enumerate(axis_dims):
            if d == 0:
                self.register_buffer(f"inv_freq_{i}", torch.zeros(0), persistent=False)
            else:
                inv_freq = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))
                self.register_buffer(f"inv_freq_{i}", inv_freq, persistent=False)

    def _axis_cos_sin(self, axis_idx: int, positions: torch.Tensor):
        d = self.axis_dims[axis_idx]
        if d == 0:
            return None, None
        # 位置张量身份不变时复用 cos/sin (位置网格固定，省去每层重算)
        cache = getattr(self, "_cs_cache", None)
        if cache is None:
            cache = {}
            self._cs_cache = cache
        ckey = (axis_idx, id(positions))
        hit = cache.get(ckey)
        if hit is not None:
            return hit
        inv_freq: torch.Tensor = getattr(self, f"inv_freq_{axis_idx}")
        freqs = positions.float()[:, None] * inv_freq.to(positions.device)[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        cs = (emb.cos(), emb.sin())
        if len(cache) > 64:        # 防止意外增长
            cache.clear()
        cache[ckey] = cs
        return cs

    def apply_single(self, x: torch.Tensor, positions_per_axis):
        """x: (B, n_heads, N, head_dim); positions_per_axis: 3 个 (N,) 张量。"""
        device = x.device
        offset = 0
        parts = []
        for i, d in enumerate(self.axis_dims):
            if d == 0:
                continue
            cos, sin = self._axis_cos_sin(i, positions_per_axis[i].to(device))
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
            part = x[..., offset:offset + d]
            part = part * cos + _rotate_half(part) * sin
            parts.append(part)
            offset += d
        if offset < x.shape[-1]:
            parts.append(x[..., offset:])
        return torch.cat(parts, dim=-1)


# ──────────────────────── 注意力 ────────────────────────


class AttentionResidual(nn.Module):
    """注意力感知残差：用 [residual; layer_out] 算逐头 sigmoid 门 + ReZero 标量。"""

    def __init__(self, d_model: int, nhead: int, init_alpha: float = 0.0):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model 必须能被 nhead 整除")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.gate_norm = nn.LayerNorm(d_model * 2)
        self.gate_proj = nn.Linear(d_model * 2, nhead)
        self.alpha = nn.Parameter(torch.full((1,), float(init_alpha)))
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.normal_(self.gate_proj.weight, std=0.02)

    def forward(self, residual: torch.Tensor, layer_out: torch.Tensor) -> torch.Tensor:
        B, N, _ = residual.shape
        gate_in = torch.cat([residual, layer_out], dim=-1)
        gate = torch.sigmoid(self.gate_proj(self.gate_norm(gate_in)))
        layer_h = layer_out.view(B, N, self.nhead, self.head_dim)
        gated = (layer_h * gate.unsqueeze(-1)).reshape(B, N, self.d_model)
        return residual + self.alpha * gated


class RoPEMultiheadAttention(nn.Module):
    """多头自/交叉注意力，点积前对 q/k 施加时间–高度 RoPE。"""

    def __init__(self, d_model: int, nhead: int, dropout: float,
                 rope: Optional[TimeHeightRoPE] = None):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model 必须能被 nhead 整除")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.rope = rope

    def _shape(self, x):
        B, N, _ = x.shape
        return x.view(B, N, self.nhead, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, q_positions=None, kv_positions=None,
                attn_mask=None):
        q = self._shape(self.q_proj(query))
        k = self._shape(self.k_proj(key))
        v = self._shape(self.v_proj(value))
        if self.rope is not None:
            if q_positions is not None:
                q = self.rope.apply_single(q, q_positions)
            if kv_positions is not None:
                k = self.rope.apply_single(k, kv_positions)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0, is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(
            query.shape[0], query.shape[1], self.d_model)
        return self.out_proj(out)


# ──────────────────────── 各模态编码器 ────────────────────────


class WindEncoder(nn.Module):
    """历史风速编码器：(B,T,H,C) → 风速 token (B, T*H, d) (主预测对象)。"""

    def __init__(self, in_channels: int, tin: int, height: int, d_model: int):
        super().__init__()
        self.tin, self.height, self.d_model = tin, height, d_model
        self.proj = nn.Linear(in_channels, d_model)
        self.time_emb = nn.Parameter(torch.randn(tin, d_model) * 0.02)
        self.height_emb = nn.Parameter(torch.randn(height, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, hist_uv: torch.Tensor) -> torch.Tensor:
        B = hist_uv.shape[0]
        x = self.proj(hist_uv)                                  # (B,T,H,d)
        x = x + self.time_emb[None, :, None, :] + self.height_emb[None, None, :, :]
        x = x.reshape(B, self.tin * self.height, self.d_model)
        return self.norm(x)


class MeteorologicalEncoder(nn.Module):
    """温湿度气象编码器：温度/湿度随时间和高度变化的动态热力状态 (创新点 1)。"""

    def __init__(self, tin: int, height: int, d_model: int):
        super().__init__()
        self.tin, self.height, self.d_model = tin, height, d_model
        # 输入通道：温度、湿度、地表温度 (广播到各高度)
        self.proj = nn.Linear(3, d_model)
        self.temporal_conv = nn.Conv2d(d_model, d_model, kernel_size=(3, 1),
                                       padding=(1, 0), groups=d_model)
        self.vertical_conv = nn.Conv2d(d_model, d_model, kernel_size=(1, 3),
                                       padding=(0, 1), groups=d_model)
        self.time_emb = nn.Parameter(torch.randn(tin, d_model) * 0.02)
        self.height_emb = nn.Parameter(torch.randn(height, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, hist_trh: torch.Tensor, hist_t2m: torch.Tensor) -> torch.Tensor:
        B = hist_trh.shape[0]
        t2m = hist_t2m.unsqueeze(-1).expand(-1, -1, self.height, -1)   # (B,T,H,1)
        x = torch.cat([hist_trh, t2m], dim=-1)                         # (B,T,H,3)
        x = self.proj(x)                                               # (B,T,H,d)
        xc = x.permute(0, 3, 1, 2)                                     # (B,d,T,H)
        xc = F.gelu(self.temporal_conv(xc))
        xc = F.gelu(self.vertical_conv(xc))
        x = x + xc.permute(0, 2, 3, 1)
        x = x + self.time_emb[None, :, None, :] + self.height_emb[None, None, :, :]
        x = x.reshape(B, self.tin * self.height, self.d_model)
        return self.norm(x)


class LCZPointEncoder(nn.Module):
    def __init__(self, num_classes: int, d_model: int, num_tokens: int = 4):
        super().__init__()
        self.num_tokens = num_tokens
        self.embedding = nn.Embedding(num_classes, d_model)
        self.token_bias = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, lcz: torch.Tensor) -> torch.Tensor:
        x = self.embedding(lcz.long())
        x = x.unsqueeze(1) + self.token_bias.unsqueeze(0)
        return self.mlp(x)


class LCZPatchEncoder(nn.Module):
    def __init__(self, num_classes: int, d_model: int, embed_dim: int = 32,
                 num_tokens: int = 4):
        super().__init__()
        self.num_tokens = num_tokens
        self.embedding = nn.Embedding(num_classes, embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(embed_dim, d_model // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1))
        self.token_bias = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, lcz_patch: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(lcz_patch.long()).permute(0, 3, 1, 2)
        feat = self.conv(emb).flatten(1)
        x = feat.unsqueeze(1) + self.token_bias.unsqueeze(0)
        return self.mlp(x)


class DEMEncoder(nn.Module):
    """DEM 高程地形编码器：把高程/坡度/粗糙度等地形特征编码为 token 库。"""

    def __init__(self, feat_dim: int, d_model: int, num_tokens: int = 4,
                 mode: str = "point", patch_size: int = 3):
        super().__init__()
        self.mode = mode
        self.num_tokens = num_tokens
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        if mode == "patch3x3":
            self.patch_conv = nn.Sequential(
                nn.Conv2d(1, d_model // 2, 3, padding=1), nn.GELU(),
                nn.Conv2d(d_model // 2, d_model, 3, padding=1), nn.GELU(),
                nn.AdaptiveAvgPool2d(1))
        self.token_bias = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, dem_feat: torch.Tensor,
                dem_patch: Optional[torch.Tensor] = None) -> torch.Tensor:
        f = self.feat_mlp(dem_feat)                              # (B,d)
        if self.mode == "patch3x3" and dem_patch is not None:
            p = self.patch_conv(dem_patch.unsqueeze(1)).flatten(1)  # (B,d)
            f = f + p
        x = f.unsqueeze(1) + self.token_bias.unsqueeze(0)        # (B,K,d)
        return self.norm(x)


class StaticTopographicEncoder(nn.Module):
    """静态地形编码器：LCZ (下垫面类型) + DEM (地形环境) → 地形 token 库 (创新点 1)。"""

    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.lcz_mode = config.lcz_mode
        self.use_lcz = getattr(config, "use_lcz", True)
        self.use_dem = config.use_dem
        self.dem_mode = config.dem_mode

        if self.use_lcz:
            if self.lcz_mode == "patch3x3":
                self.lcz_encoder = LCZPatchEncoder(config.num_lcz_classes, d,
                                                   num_tokens=config.lcz_num_tokens)
            else:
                self.lcz_encoder = LCZPointEncoder(config.num_lcz_classes, d,
                                                   num_tokens=config.lcz_num_tokens)
        if self.use_dem:
            self.dem_encoder = DEMEncoder(
                feat_dim=config.dem_feat_dim, d_model=d,
                num_tokens=config.dem_num_tokens, mode=config.dem_mode,
                patch_size=config.dem_patch_size)

    def forward(self, lcz=None, lcz_patch=None, dem_feat=None, dem_patch=None):
        tokens = []
        if self.use_lcz:
            if self.lcz_mode == "patch3x3":
                if lcz_patch is None and lcz is not None:
                    lcz_patch = lcz.unsqueeze(-1).unsqueeze(-1).expand(-1, 3, 3)
                tokens.append(self.lcz_encoder(lcz_patch))
            else:
                tokens.append(self.lcz_encoder(lcz))
        if self.use_dem and dem_feat is not None:
            tokens.append(self.dem_encoder(dem_feat, dem_patch))
        if not tokens:
            return None
        return torch.cat(tokens, dim=1)         # (B, K_lcz + K_dem, d)


# ──────────────────── 三模态门控融合模块 (创新点 2) ────────────────────


class GatedFusionBlock(nn.Module):
    """
    单层门控融合块。风速 token 作为主表征，气象+地形作为条件记忆库。

    流程：
      1) 风速自注意力 (MHSA, 时间–高度 RoPE)
      2) 跨模态注意力 (MHA)：Q=风速, K/V=concat(气象, 地形 token)
      3) 特征增强 FFN
    其中 (2)(3) 的信息传递强度分别由门控系数 g_attn / g_ffn 调节，门控由风速/
    气象/地形三类特征池化拼接后经两个独立 MLP 分支生成。
    """

    def __init__(self, d_model, nhead, ffn_dim, dropout, gate_hidden,
                 rope: TimeHeightRoPE, drop_path: float = 0.0):
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = RoPEMultiheadAttention(d_model, nhead, dropout, rope=rope)
        self.res_sa = AttentionResidual(d_model, nhead)
        self.drop_sa = DropPath(drop_path)

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = RoPEMultiheadAttention(d_model, nhead, dropout, rope=None)
        self.res_ca = AttentionResidual(d_model, nhead)
        self.drop_ca = DropPath(drop_path)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout))
        self.res_ff = AttentionResidual(d_model, nhead)
        self.drop_ff = DropPath(drop_path)

        # 双门控分支：池化(风速,气象,地形)拼接 → g_attn / g_ffn
        self.gate_attn = nn.Sequential(
            nn.Linear(3 * d_model, gate_hidden), nn.GELU(),
            nn.Linear(gate_hidden, d_model))
        self.gate_ffn = nn.Sequential(
            nn.Linear(3 * d_model, gate_hidden), nn.GELU(),
            nn.Linear(gate_hidden, d_model))

    def forward(self, wind, memory, meteo, terrain, wind_positions):
        # 门控系数 (按当前风速状态自适应调制)
        gate_in = torch.cat([wind.mean(1), meteo.mean(1), terrain.mean(1)], dim=-1)
        g_attn = torch.sigmoid(self.gate_attn(gate_in)).unsqueeze(1)   # (B,1,d)
        g_ffn = torch.sigmoid(self.gate_ffn(gate_in)).unsqueeze(1)

        # 1) 风速自注意力
        wn = self.norm_sa(wind)
        sa = self.self_attn(wn, wn, wn, q_positions=wind_positions,
                            kv_positions=wind_positions)
        wind = self.res_sa(wind, self.drop_sa(sa))

        # 2) 跨模态注意力 (门控)
        q = self.norm_q(wind)
        kv = self.norm_kv(memory)
        ca = self.cross_attn(q, kv, kv) * g_attn
        wind = self.res_ca(wind, self.drop_ca(ca))

        # 3) 特征增强 FFN (门控)
        ff = self.ffn(self.norm_ff(wind)) * g_ffn
        wind = self.res_ff(wind, self.drop_ff(ff))
        return wind


class GatedFusionModule(nn.Module):
    """多层三模态门控融合。"""

    def __init__(self, config, rope: TimeHeightRoPE):
        super().__init__()
        nhead = config.fusion_nhead or config.nhead
        n = config.num_fusion_layers
        self.layers = nn.ModuleList([
            GatedFusionBlock(
                d_model=config.d_model, nhead=nhead, ffn_dim=config.ffn_dim,
                dropout=config.dropout, gate_hidden=config.gate_hidden_dim,
                rope=rope,
                drop_path=config.drop_path_rate * i / max(1, n - 1))
            for i in range(n)
        ])
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, wind, meteo, terrain, wind_positions):
        memory = torch.cat([meteo, terrain], dim=1)     # 条件记忆库 (K/V)
        for layer in self.layers:
            wind = layer(wind, memory, meteo, terrain, wind_positions)
        return self.norm(wind)


class SimpleConcatFusion(nn.Module):
    """消融基线：不做门控 / 跨模态注意力，直接把(池化后的)气象、地形向量拼接到
    每个风速 token 上再线性投影回 d_model。用于对比“朴素拼接 vs 门控融合”。
    """

    def __init__(self, d_model, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, wind, meteo, terrain, wind_positions=None):
        B, N, d = wind.shape
        m = meteo.mean(1, keepdim=True).expand(-1, N, -1)
        t = terrain.mean(1, keepdim=True).expand(-1, N, -1)
        x = torch.cat([wind, m, t], dim=-1)
        return self.norm(wind + self.proj(x))


# ──────────────────── 主 Transformer 编码器 (创新点 3/4) ────────────────────


class VerticalInterLayerAttention(nn.Module):
    """垂直层间注意力：沿高度维显式建模 10m–300m 各层风速依赖关系 (创新点 4)。"""

    def __init__(self, d_model, nhead, height, dropout):
        super().__init__()
        self.height = height
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.d_model = d_model
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.height_bias = nn.Parameter(torch.zeros(nhead, height, height))
        self.dropout = dropout

    def forward(self, x, tin):
        # x: (B, T*H, d) → 重排为 (B*T, H, d)，沿 H 做注意力
        B = x.shape[0]
        x = x.view(B, tin, self.height, self.d_model).reshape(B * tin, self.height, self.d_model)
        q = self.q_proj(x).view(-1, self.height, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(-1, self.height, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(-1, self.height, self.nhead, self.head_dim).transpose(1, 2)
        bias = self.height_bias.unsqueeze(0)            # (1,nhead,H,H)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B * tin, self.height, self.d_model)
        out = self.out_proj(out)
        return out.view(B, tin * self.height, self.d_model)


class EncoderBlock(nn.Module):
    """时间–高度自注意力 + 垂直层间注意力 + FFN。"""

    def __init__(self, config, rope: TimeHeightRoPE, drop_path: float = 0.0):
        super().__init__()
        d, nh = config.d_model, config.nhead
        self.tin, self.height = config.tin, config.height
        self.use_vertical = config.use_vertical_attention

        self.norm_sa = nn.LayerNorm(d)
        self.self_attn = RoPEMultiheadAttention(d, nh, config.dropout, rope=rope)
        self.res_sa = AttentionResidual(d, nh)
        self.drop_sa = DropPath(drop_path)

        if self.use_vertical:
            self.norm_v = nn.LayerNorm(d)
            self.vert_attn = VerticalInterLayerAttention(d, nh, config.height, config.dropout)
            self.res_v = AttentionResidual(d, nh)
            self.drop_v = DropPath(drop_path)

        self.norm_ff = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, config.ffn_dim), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, d), nn.Dropout(config.dropout))
        self.res_ff = AttentionResidual(d, nh)
        self.drop_ff = DropPath(drop_path)

    def forward(self, x, positions):
        xn = self.norm_sa(x)
        sa = self.self_attn(xn, xn, xn, q_positions=positions, kv_positions=positions)
        x = self.res_sa(x, self.drop_sa(sa))
        if self.use_vertical:
            xv = self.vert_attn(self.norm_v(x), self.tin)
            x = self.res_v(x, self.drop_v(xv))
        x = self.res_ff(x, self.drop_ff(self.ffn(self.norm_ff(x))))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, config, rope: TimeHeightRoPE):
        super().__init__()
        n = config.num_encoder_layers
        self.layers = nn.ModuleList([
            EncoderBlock(config, rope,
                         drop_path=config.drop_path_rate * i / max(1, n - 1))
            for i in range(n)
        ])
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x, positions):
        for layer in self.layers:
            x = layer(x, positions)
        return self.norm(x)


# ──────────────────── 多时效自适应输出 (创新点 5) ────────────────────


class MultiHorizonOutputHead(nn.Module):
    """
    多时效自适应输出机制。

    * 先按高度对历史时间维做注意力池化得到上下文 (B,H,d)；
    * 引入预报时效编码 (horizon embedding)；
    * 为未来每个时效 (1h..Tout) 设计独立的轻量输出头 (层数可配)，
      使不同未来小时学习差异化映射，缓解共享输出头导致的过平滑。
    最终预测 = 持续性锚点 (最后观测) + 各时效增量。
    """

    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.tin, self.tout = config.tin, config.tout
        self.height = config.height
        self.in_channels = config.in_channels
        self.share_trunk = config.share_output_trunk
        self.predict_mode = getattr(config, "output_predict_mode", "delta")
        residual = getattr(config, "output_mlp_residual", False)

        # 时间注意力池化 (每个高度一个 query)
        self.time_query = nn.Parameter(torch.randn(config.height, d) * 0.02)
        self.pool_attn = RoPEMultiheadAttention(d, config.nhead, config.dropout, rope=None)
        self.pool_norm = nn.LayerNorm(d)

        # 预报时效编码
        self.horizon_emb = nn.Parameter(torch.randn(config.tout, config.horizon_embed_dim) * 0.02)
        self.horizon_proj = nn.Linear(config.horizon_embed_dim, d)

        hidden = max(d, config.ffn_dim // 2)
        if self.share_trunk:
            self.trunk = build_mlp(d, hidden, hidden,
                                   num_layers=max(1, config.num_output_head_layers - 1),
                                   dropout=config.dropout, final_act=True, residual=residual)
            head_in = hidden
        else:
            self.trunk = None
            head_in = d
        # 各时效独立输出头 (轻量化)
        self.heads = nn.ModuleList([
            build_mlp(head_in, hidden, config.in_channels,
                      num_layers=(1 if self.share_trunk else config.num_output_head_layers),
                      dropout=config.dropout, residual=residual)
            for _ in range(config.tout)
        ])
        for head in self.heads:
            last = _final_linear(head)
            nn.init.zeros_(last.bias)
            nn.init.xavier_uniform_(last.weight, gain=0.1)

    def forward(self, encoded, anchor):
        # encoded: (B, T*H, d) → (B,H,T,d) 每个高度做时间注意力池化
        B = encoded.shape[0]
        x = encoded.view(B, self.tin, self.height, -1).permute(0, 2, 1, 3)  # (B,H,T,d)
        x = x.reshape(B * self.height, self.tin, -1)
        q = self.time_query.unsqueeze(0).expand(B, -1, -1).reshape(B * self.height, 1, -1)
        ctx = self.pool_attn(q, x, x)                       # (B*H,1,d)
        ctx = self.pool_norm(ctx.squeeze(1)).view(B, self.height, -1)   # (B,H,d)

        outs = []
        for j in range(self.tout):
            h = ctx + self.horizon_proj(self.horizon_emb[j])[None, None, :]
            if self.trunk is not None:
                h = self.trunk(h)
            outs.append(self.heads[j](h))                   # (B,H,C)
        out = torch.stack(outs, dim=1)                      # (B,Tout,H,C)
        return out if self.predict_mode == "absolute" else anchor.unsqueeze(1) + out


class CrossAttnHorizonOutputHead(nn.Module):
    """
    多时效 cross-attention 输出头 (保留历史时间细节)。

    与池化版的区别：不再把历史 T 步压成单一上下文向量；而是为每个预报时效
    (1h..Tout) 设一个带 horizon embedding 的 query，**各自** cross-attention
    完整历史序列 (按高度)，从而让 t+1 可聚焦最近 1~2 步的变化、t+6 可关注整体
    趋势，缓解共享池化向量带来的时间细节丢失。各时效仍有独立轻量输出头。
    最终预测 = 持续性锚点 (最后观测) + 各时效增量。
    """

    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.tin, self.tout = config.tin, config.tout
        self.height = config.height
        self.in_channels = config.in_channels
        self.share_trunk = config.share_output_trunk
        self.predict_mode = getattr(config, "output_predict_mode", "delta")
        # 两条可选残差默认 False，保持与早期(无残差) checkpoint 的前向一致
        self.use_query_residual = getattr(config, "output_query_residual", False)
        self.use_kv_residual = getattr(config, "output_kv_residual", False)
        residual = getattr(config, "output_mlp_residual", False)

        # 各时效 query + 预报时效编码
        self.horizon_query = nn.Parameter(torch.randn(config.tout, d) * 0.02)
        self.horizon_emb = nn.Parameter(torch.randn(config.tout, config.horizon_embed_dim) * 0.02)
        self.horizon_proj = nn.Linear(config.horizon_embed_dim, d)

        self.cross_attn = RoPEMultiheadAttention(d, config.nhead, config.dropout, rope=None)
        self.attn_norm = nn.LayerNorm(d)

        hidden = max(d, config.ffn_dim // 2)
        if self.share_trunk:
            self.trunk = build_mlp(d, hidden, hidden,
                                   num_layers=max(1, config.num_output_head_layers - 1),
                                   dropout=config.dropout, final_act=True, residual=residual)
            head_in = hidden
        else:
            self.trunk = None
            head_in = d
        self.heads = nn.ModuleList([
            build_mlp(head_in, hidden, config.in_channels,
                      num_layers=(1 if self.share_trunk else config.num_output_head_layers),
                      dropout=config.dropout, residual=residual)
            for _ in range(config.tout)
        ])
        for head in self.heads:
            last = _final_linear(head)
            nn.init.zeros_(last.bias)
            nn.init.xavier_uniform_(last.weight, gain=0.1)

    def forward(self, encoded, anchor):
        B = encoded.shape[0]
        # (B,T*H,d) → 每个高度的历史序列 (B*H, T, d)
        x = encoded.view(B, self.tin, self.height, -1).permute(0, 2, 1, 3)   # (B,H,T,d)
        x = x.reshape(B * self.height, self.tin, -1)
        # 各时效 query：(Tout,d) → (B*H,Tout,d)
        q = self.horizon_query + self.horizon_proj(self.horizon_emb)         # (Tout,d)
        q = q.unsqueeze(0).expand(B * self.height, -1, -1)                   # (B*H,Tout,d)
        attn_out = self.cross_attn(q, x, x)                                  # (B*H,Tout,d)
        # 两条可选残差，默认关闭即为早期"无残差"前向 (兼容旧 checkpoint)：
        #   ① query 旁路 (标准 decoder 写法)
        #   ② encoded Z 沿时间池化的上下文，广播到各时效 (历史的直接 skip 通路)
        if self.use_query_residual:
            attn_out = attn_out + q
        if self.use_kv_residual:
            attn_out = attn_out + x.mean(dim=1, keepdim=True)               # (B*H,1,d) 广播
        attn = self.attn_norm(attn_out)                                     # (B*H,Tout,d)
        attn = attn.view(B, self.height, self.tout, -1).permute(0, 2, 1, 3)  # (B,Tout,H,d)

        outs = []
        for j in range(self.tout):
            h = attn[:, j]                                                   # (B,H,d)
            if self.trunk is not None:
                h = self.trunk(h)
            outs.append(self.heads[j](h))                                    # (B,H,C)
        out = torch.stack(outs, dim=1)                                       # (B,Tout,H,C)
        # delta: 相对持续性锚点的增量; absolute: 直接预测绝对风速
        return out if self.predict_mode == "absolute" else anchor.unsqueeze(1) + out


class SimpleOutputHead(nn.Module):
    """消融基线：不使用多时效自适应输出头。对编码后的风速 token 沿时间池化，
    用单个线性层直接映射出未来各步增量 (无 horizon embedding / 各时效独立头)。
    """

    def __init__(self, config):
        super().__init__()
        self.tin, self.tout = config.tin, config.tout
        self.height, self.in_channels = config.height, config.in_channels
        self.predict_mode = getattr(config, "output_predict_mode", "delta")
        self.proj = nn.Linear(config.d_model, config.tout * config.in_channels)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.1)

    def forward(self, encoded, anchor):
        B = encoded.shape[0]
        x = encoded.view(B, self.tin, self.height, -1).mean(1)       # (B,H,d) 时间池化
        out = self.proj(x).view(B, self.height, self.tout, self.in_channels)
        out = out.permute(0, 2, 1, 3)                                # (B,Tout,H,C)
        return out if self.predict_mode == "absolute" else anchor.unsqueeze(1) + out


def build_output_head(config):
    """按 config 选择输出头：
      * use_output_head=False → SimpleOutputHead (消融基线)
      * output_head_mode=cross_attn → 各时效 cross-attention 历史序列 (保留时间细节)
      * 否则 → MultiHorizonOutputHead (历史时间池化版)
    """
    if not getattr(config, "use_output_head", True):
        return SimpleOutputHead(config)
    mode = getattr(config, "output_head_mode", "pooled")
    if mode == "cross_attn":
        return CrossAttnHorizonOutputHead(config)
    return MultiHorizonOutputHead(config)


# ──────────────────── 顶层模型 ────────────────────


class ThermoTerrainWindModel(nn.Module):
    """热力–地形条件化多高度层风速预测模型 (整合六大创新点)。"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.lcz_mode = config.lcz_mode
        self.use_dem = config.use_dem
        self.dem_mode = config.dem_mode
        # ── 消融开关 ──
        self.use_meteo = getattr(config, "use_meteo", True)
        self.use_lcz = getattr(config, "use_lcz", True)
        self.use_fusion = getattr(config, "use_fusion", True)
        self.has_terrain = self.use_lcz or self.use_dem

        head_dim = config.d_model // config.nhead
        self.rope = TimeHeightRoPE(head_dim, axis_dims=config.rope_axis_dims,
                                   base=config.rope_base)

        # 物理高度归一化位置 (供时间–高度 RoPE 的高度轴使用)
        heights = torch.tensor(list(config.level_heights_m), dtype=torch.float32)
        h_pos = (heights - heights.min()) / max(1e-6, (heights.max() - heights.min()))
        # 缩放到 [0, height-1] 量级，使旋转角度跨度合理且体现真实垂直距离
        self.register_buffer("height_positions", h_pos * (config.height - 1), persistent=False)

        self.wind_encoder = WindEncoder(config.in_channels, config.tin,
                                        config.height, config.d_model)
        self.meteo_encoder = (MeteorologicalEncoder(config.tin, config.height, config.d_model)
                              if self.use_meteo else None)
        self.terrain_encoder = (StaticTopographicEncoder(config)
                                if self.has_terrain else None)

        # 融合方式：有条件模态时按 use_fusion 选门控/朴素拼接；无任何条件模态时退化为直通
        self.has_cond = self.use_meteo or self.has_terrain
        if not self.has_cond:
            self.fusion_mode = "none"
            self.fusion = None
            self.fusion_norm = nn.LayerNorm(config.d_model)
        elif self.use_fusion:
            self.fusion_mode = "gated"
            self.fusion = GatedFusionModule(config, self.rope)
        else:
            self.fusion_mode = "concat"
            self.fusion = SimpleConcatFusion(config.d_model, dropout=config.dropout)

        self.encoder = TransformerEncoder(config, self.rope)
        self.output_head = build_output_head(config)

    # ------------------------------------------------------------------

    def _wind_positions(self, device):
        """风速 token 的 (时间, 高度, 预留) 位置：高度使用物理高度归一化值。

        位置网格在训练中固定不变，按 device 缓存同一组张量对象，使下游 RoPE
        能据张量身份缓存 cos/sin，避免每层每次前向重复计算。
        """
        cache = getattr(self, "_pos_cache", None)
        if cache is None:
            cache = {}
            self._pos_cache = cache
        key = str(device)
        if key not in cache:
            tin, H = self.config.tin, self.config.height
            t_idx = torch.arange(tin, device=device).repeat_interleave(H).float()
            h_idx = self.height_positions.to(device).repeat(tin)
            w_idx = torch.zeros(tin * H, device=device)
            cache[key] = (t_idx, h_idx, w_idx)
        return cache[key]

    def forward(self, hist_uv, hist_trh, hist_t2m, lcz=None, lcz_patch=None,
                dem_feat=None, dem_patch=None):
        if hist_uv.shape[1] != self.config.tin:
            raise ValueError(
                f"输入历史步数 {hist_uv.shape[1]} ≠ config.tin {self.config.tin}。"
                f"tin 由预处理数据决定：请用 `--tin {self.config.tin}` 重新预处理数据，"
                f"或把 config.model.tin 改回 {hist_uv.shape[1]}。")
        device = hist_uv.device
        positions = self._wind_positions(device)

        wind = self.wind_encoder(hist_uv)
        meteo = self.meteo_encoder(hist_trh, hist_t2m) if self.use_meteo else None
        terrain = (self.terrain_encoder(lcz=lcz, lcz_patch=lcz_patch,
                                        dem_feat=dem_feat, dem_patch=dem_patch)
                   if self.has_terrain else None)

        fused = self._fuse(wind, meteo, terrain, positions)
        encoded = self.encoder(fused, positions)

        anchor = hist_uv[:, -1, :, :]                       # (B,H,C) 持续性锚点
        return self.output_head(encoded, anchor)

    def _fuse(self, wind, meteo, terrain, positions):
        if self.fusion_mode == "none":
            return self.fusion_norm(wind)                   # 仅风速输入：直通
        B, _, d = wind.shape
        if meteo is None:
            meteo = wind.new_zeros(B, 1, d)                 # 关闭的模态以零 token 占位
        if terrain is None:
            terrain = wind.new_zeros(B, 1, d)
        if self.fusion_mode == "gated":
            return self.fusion(wind, meteo, terrain, positions)
        return self.fusion(wind, meteo, terrain)            # SimpleConcatFusion


# 向后兼容别名 (旧脚本仍可 import WindProfilerModel)
WindProfilerModel = ThermoTerrainWindModel
