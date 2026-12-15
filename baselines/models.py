"""
第一批对比 baseline 模型。统一接口：

    forward(x) -> y    其中 x: (B, L, C), y: (B, pred_len, C)

L = 历史步数 (tin), C = 通道数 (= H*in_channels = 12), pred_len = tout。
均按各自原始论文方法实现，不做任何"升级"。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── last-value 锚定（NLinear/RevIN 式实例归一化）────────────────
# vanilla Transformer/MLP/RNN/TCN 在绝对值空间预测 u/v(均值≈0)易塌缩到均值，
# 表现为"预测恒为某个小常数"。减去最后观测步、在残差空间预测、再加回，可消除该问题。
def _sub_last(x, flag):
    if flag:
        last = x[:, -1:, :]
        return x - last, last
    return x, None


def _add_last(y, last):
    return y if last is None else y + last


# ─────────────────────────── Naive ───────────────────────────

class Persistence(nn.Module):
    """持续性：未来每一步都等于最后一个观测步。无可训练参数。"""

    def __init__(self, seq_len, pred_len, channels, **kw):
        super().__init__()
        self.pred_len = pred_len
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):                       # (B,L,C)
        last = x[:, -1:, :]                     # (B,1,C)
        return last.repeat(1, self.pred_len, 1)


# ─────────────────────────── MLP ───────────────────────────

class MLP(nn.Module):
    """展平历史 → 多层感知机 → 展平未来。"""

    def __init__(self, seq_len, pred_len, channels, hidden_dim=512, num_layers=2,
                 dropout=0.1, subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.subtract_last = subtract_last
        dims = [seq_len * channels] + [hidden_dim] * num_layers
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(dims[-1], pred_len * channels)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        B = x.shape[0]
        x, last = _sub_last(x, self.subtract_last)
        out = self.net(x.reshape(B, -1)).reshape(B, self.pred_len, self.channels)
        return _add_last(out, last)


# ─────────────────────────── DLinear / NLinear (Zeng 2023) ───────────────────────────

class _MovingAvg(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):                       # (B,L,C)
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size - 1 - pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class DLinear(nn.Module):
    """季节-趋势分解 + 各分量独立线性映射 (seq_len→pred_len)。"""

    def __init__(self, seq_len, pred_len, channels, kernel_size=3, individual=False, **kw):
        super().__init__()
        kernel_size = min(kernel_size, seq_len if seq_len % 2 == 1 else seq_len - 1)
        kernel_size = max(3, kernel_size)
        self.decomp = _MovingAvg(kernel_size)
        self.individual, self.channels = individual, channels
        if individual:
            self.lin_s = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(channels)])
            self.lin_t = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(channels)])
        else:
            self.lin_s = nn.Linear(seq_len, pred_len)
            self.lin_t = nn.Linear(seq_len, pred_len)

    def forward(self, x):                        # (B,L,C)
        trend = self.decomp(x)
        seasonal = x - trend
        s = seasonal.permute(0, 2, 1)            # (B,C,L)
        t = trend.permute(0, 2, 1)
        if self.individual:
            so = torch.stack([self.lin_s[i](s[:, i]) for i in range(self.channels)], 1)
            to = torch.stack([self.lin_t[i](t[:, i]) for i in range(self.channels)], 1)
        else:
            so, to = self.lin_s(s), self.lin_t(t)
        return (so + to).permute(0, 2, 1)        # (B,pred,C)


class NLinear(nn.Module):
    """减去最后值 → 线性 → 加回 (对分布漂移更鲁棒)。"""

    def __init__(self, seq_len, pred_len, channels, **kw):
        super().__init__()
        self.lin = nn.Linear(seq_len, pred_len)

    def forward(self, x):                        # (B,L,C)
        last = x[:, -1:, :]
        z = (x - last).permute(0, 2, 1)
        z = self.lin(z).permute(0, 2, 1)
        return z + last


# ─────────────────────────── RNN: LSTM / GRU ───────────────────────────

class _RNNForecaster(nn.Module):
    def __init__(self, cell, seq_len, pred_len, channels, hidden_dim=128,
                 num_layers=2, dropout=0.1, subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.subtract_last = subtract_last
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(channels, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden_dim, pred_len * channels)

    def forward(self, x):                        # (B,L,C)
        x, last = _sub_last(x, self.subtract_last)
        out, _ = self.rnn(x)
        h = out[:, -1, :]                        # 末步隐状态
        y = self.head(h).reshape(x.shape[0], self.pred_len, self.channels)
        return _add_last(y, last)


class LSTM(_RNNForecaster):
    def __init__(self, *a, **k):
        super().__init__("lstm", *a, **k)


class GRU(_RNNForecaster):
    def __init__(self, *a, **k):
        super().__init__("gru", *a, **k)


# ─────────────────────────── CNN: TCN ───────────────────────────

class _Chomp(nn.Module):
    def __init__(self, chomp):
        super().__init__()
        self.chomp = chomp

    def forward(self, x):
        return x[:, :, :-self.chomp].contiguous() if self.chomp > 0 else x


class _TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, dilation, dropout):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv1 = nn.utils.weight_norm(nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation))
        self.chomp1 = _Chomp(pad)
        self.conv2 = nn.utils.weight_norm(nn.Conv1d(cout, cout, k, padding=pad, dilation=dilation))
        self.chomp2 = _Chomp(pad)
        self.net = nn.Sequential(self.conv1, self.chomp1, nn.ReLU(), nn.Dropout(dropout),
                                 self.conv2, self.chomp2, nn.ReLU(), nn.Dropout(dropout))
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return self.relu(out + res)


class TCN(nn.Module):
    """膨胀因果卷积栈 (dilated causal conv + weight norm + ReLU + dropout)。"""

    def __init__(self, seq_len, pred_len, channels, hidden_dim=64, levels=4,
                 kernel_size=3, dropout=0.1, subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.subtract_last = subtract_last
        layers = []
        cin = channels
        for i in range(levels):
            layers.append(_TCNBlock(cin, hidden_dim, kernel_size, 2 ** i, dropout))
            cin = hidden_dim
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, pred_len * channels)

    def forward(self, x):                        # (B,L,C)
        x, last = _sub_last(x, self.subtract_last)
        z = self.tcn(x.permute(0, 2, 1))         # (B,hidden,L)
        h = z[:, :, -1]                          # 末步
        out = self.head(h).reshape(x.shape[0], self.pred_len, self.channels)
        return _add_last(out, last)


# ─────────────────────────── 原版 Transformer (encoder) ───────────────────────────

class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.shape[1]]


class Transformer(nn.Module):
    """标准 Transformer encoder baseline：通道投影+位置编码→多层自注意力→线性出未来。"""

    def __init__(self, seq_len, pred_len, channels, d_model=128, nhead=8, num_layers=2,
                 ffn_dim=256, dropout=0.1, subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.subtract_last = subtract_last
        self.proj = nn.Linear(channels, d_model)
        self.pos = _PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn_dim, dropout=dropout,
            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.head = nn.Linear(d_model * seq_len, pred_len * channels)

    def forward(self, x):                        # (B,L,C)
        x, last = _sub_last(x, self.subtract_last)
        z = self.pos(self.proj(x))
        z = self.encoder(z)                      # (B,L,d)
        h = z.reshape(x.shape[0], -1)
        out = self.head(h).reshape(x.shape[0], self.pred_len, self.channels)
        return _add_last(out, last)
