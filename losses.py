"""
面向多高度层风速预测的物理一致性抗平滑损失 (创新点 6)。

联合损失 = 基础风速误差
         + λ_t · 时间趋势一致性
         + λ_z · 垂直切变一致性
         + λ_hw · 高风速样本加权
         + λ_fluct · 波动保持 (方差 + 频谱)

目的：在约束数值精度之外，进一步约束未来风速变化趋势、不同高度层之间的垂直
梯度结构、高风速过程与短时波动，从而缓解多步回归的输出过平滑与强风低估问题。

所有权重均来自 config.loss (可在 YAML / 命令行配置)。

张量约定：pred / target 形状 (B, T_out, H, C)，C=(u,v)。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _horizon_weights(tout: int, device, alpha: float):
    """多步时效加权 (权重归一化到均值=1)。

    w = exp(linspace(0, alpha, tout)) / mean
      - alpha > 0 : 权重随预报时效递增 → 远期更重 (缓解远期过平滑)
      - alpha < 0 : 权重随预报时效递减 → 近期 (t+1) 更重 (越负 t+1 越突出)
      - alpha == 0 / None : 等权 (返回 None)
    """
    if alpha is None or alpha == 0:
        return None
    w = torch.exp(torch.linspace(0.0, float(alpha), tout, device=device))
    w = w / w.mean()
    return w.reshape(1, tout, 1, 1)


def _wind_speed(uv: torch.Tensor) -> torch.Tensor:
    """由 (u, v) 计算风速大小，沿通道维。"""
    return torch.sqrt(uv[..., 0] ** 2 + uv[..., 1] ** 2 + 1e-8)


def base_loss(pred, target, horizon_alpha):
    hw = _horizon_weights(pred.shape[1], pred.device, horizon_alpha)
    if hw is not None:
        return (hw * F.l1_loss(pred, target, reduction="none")).mean()
    return F.l1_loss(pred, target)


def tendency_loss(pred, target):
    """时间趋势一致性：相邻预测步差分应与真值差分一致。"""
    return F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1],
                            target[:, 1:] - target[:, :-1])


def shear_loss(pred, target):
    """垂直切变一致性：相邻高度层差分 (垂直梯度) 应与真值一致。"""
    return F.smooth_l1_loss(pred[:, :, 1:] - pred[:, :, :-1],
                            target[:, :, 1:] - target[:, :, :-1])


def highwind_loss(pred, target, threshold):
    """高风速样本加权：对真值风速超过阈值的样本加大误差惩罚 (抗强风低估)。"""
    spd = _wind_speed(target)                               # (B,T,H)
    mask = (spd > threshold).float()
    denom = mask.sum().clamp_min(1.0)
    err = torch.abs(pred - target).mean(dim=-1)            # (B,T,H)
    return (err * mask).sum() / denom


def fluctuation_loss(pred, target, lambda_spectral):
    """波动保持：抑制方差塌缩 + 频谱幅度匹配 (保留短时波动)。"""
    pred_var = pred.var(dim=1)
    target_var = target.var(dim=1)
    var_term = F.relu(target_var - pred_var).mean()
    if lambda_spectral and lambda_spectral > 0:
        pf = torch.fft.rfft(pred, dim=1).abs()
        tf = torch.fft.rfft(target, dim=1).abs()
        spec_term = F.l1_loss(pf, tf)
        return var_term + lambda_spectral * spec_term
    return var_term


class PhysicsConsistencyLoss(torch.nn.Module):
    """带可配置权重的物理一致性抗平滑联合损失。"""

    def __init__(self, loss_config):
        super().__init__()
        self.cfg = loss_config

    def forward(self, pred, target):
        c = self.cfg
        main = base_loss(pred, target, c.horizon_alpha)
        tend = tendency_loss(pred, target)
        shear = shear_loss(pred, target)
        hw = highwind_loss(pred, target, c.highwind_threshold)
        fluct = fluctuation_loss(pred, target, c.lambda_spectral)

        total = (c.lambda_base * main
                 + c.lambda_tendency * tend
                 + c.lambda_shear * shear
                 + c.lambda_highwind * hw
                 + c.lambda_fluct * fluct)
        terms = {
            "total": total.detach(),
            "main": main.detach(),
            "tendency": tend.detach(),
            "shear": shear.detach(),
            "highwind": hw.detach(),
            "fluct": fluct.detach(),
        }
        return total, terms
