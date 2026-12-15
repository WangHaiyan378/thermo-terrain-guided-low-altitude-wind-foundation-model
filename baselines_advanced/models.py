"""
通用时序强 baseline（阶段 2）。统一接口：

    forward(x) -> y    其中 x: (B, L, C), y: (B, pred_len, C)

L=tin, C=H*in_channels(=12), pred_len=tout。多变量(多高度)联合预测。
均按各自原始论文方法实现，并按短序列(L=6)做规模适配，不做"升级"。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import layers as L


def _label_len(seq_len):
    return max(seq_len // 2, 1)


# last-value 锚定（NLinear/RevIN 式实例归一化）：在残差空间预测再加回，
# 避免在绝对值空间预测 u/v(均值≈0) 时塌缩到均值。
def _sub_last(x, flag):
    if flag:
        last = x[:, -1:, :]
        return x - last, last
    return x, None


def _add_last(y, last):
    return y if last is None else y + last


# ════════════════════════ 1. 标准 Transformer (enc-dec) ════════════════════════

class Transformer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_layers=1, d_ff=256, dropout=0.1, factor=5,
                 subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.label_len, self.c_out = pred_len, _label_len(seq_len), channels
        self.subtract_last = subtract_last
        self.enc_embedding = L.DataEmbedding(channels, d_model, dropout)
        self.dec_embedding = L.DataEmbedding(channels, d_model, dropout)
        self.encoder = L.Encoder([
            L.EncoderLayer(L.AttentionLayer(L.FullAttention(False, factor, attention_dropout=dropout),
                                            d_model, n_heads), d_model, d_ff, dropout)
            for _ in range(e_layers)], norm_layer=nn.LayerNorm(d_model))
        self.decoder = L.Decoder([
            L.DecoderLayer(
                L.AttentionLayer(L.FullAttention(True, factor, attention_dropout=dropout), d_model, n_heads),
                L.AttentionLayer(L.FullAttention(False, factor, attention_dropout=dropout), d_model, n_heads),
                d_model, d_ff, dropout) for _ in range(d_layers)],
            norm_layer=nn.LayerNorm(d_model), projection=nn.Linear(d_model, channels))

    def _dec_inp(self, x):
        dec = torch.zeros(x.size(0), self.pred_len, x.size(2), device=x.device)
        return torch.cat([x[:, -self.label_len:, :], dec], dim=1)

    def forward(self, x):
        x, last = _sub_last(x, self.subtract_last)
        enc_out = self.encoder(self.enc_embedding(x))
        dec_out = self.decoder(self.dec_embedding(self._dec_inp(x)), enc_out)
        return _add_last(dec_out[:, -self.pred_len:, :], last)


# ════════════════════════ 2. Informer ════════════════════════

class Informer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_layers=1, d_ff=256, dropout=0.1, factor=5,
                 subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.label_len = pred_len, _label_len(seq_len)
        self.subtract_last = subtract_last
        self.enc_embedding = L.DataEmbedding(channels, d_model, dropout)
        self.dec_embedding = L.DataEmbedding(channels, d_model, dropout)
        self.encoder = L.Encoder([
            L.EncoderLayer(L.AttentionLayer(L.ProbAttention(False, factor, attention_dropout=dropout),
                                            d_model, n_heads), d_model, d_ff, dropout)
            for _ in range(e_layers)], norm_layer=nn.LayerNorm(d_model))
        self.decoder = L.Decoder([
            L.DecoderLayer(
                L.AttentionLayer(L.ProbAttention(True, factor, attention_dropout=dropout), d_model, n_heads),
                L.AttentionLayer(L.ProbAttention(False, factor, attention_dropout=dropout), d_model, n_heads),
                d_model, d_ff, dropout) for _ in range(d_layers)],
            norm_layer=nn.LayerNorm(d_model), projection=nn.Linear(d_model, channels))

    def _dec_inp(self, x):
        dec = torch.zeros(x.size(0), self.pred_len, x.size(2), device=x.device)
        return torch.cat([x[:, -self.label_len:, :], dec], dim=1)

    def forward(self, x):
        x, last = _sub_last(x, self.subtract_last)
        enc_out = self.encoder(self.enc_embedding(x))
        dec_out = self.decoder(self.dec_embedding(self._dec_inp(x)), enc_out)
        return _add_last(dec_out[:, -self.pred_len:, :], last)


# ════════════════════════ 3. Autoformer ════════════════════════

class Autoformer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_layers=1, d_ff=256, dropout=0.1, factor=1,
                 moving_avg=3, **kw):
        super().__init__()
        self.pred_len, self.label_len = pred_len, _label_len(seq_len)
        self.decomp = L.series_decomp(moving_avg)
        self.enc_embedding = L.DataEmbedding_wo_pos(channels, d_model, dropout)
        self.dec_embedding = L.DataEmbedding_wo_pos(channels, d_model, dropout)
        self.encoder = L.EncoderDecomp([
            L.EncoderLayerDecomp(
                L.AutoCorrelationLayer(L.AutoCorrelation(False, factor, attention_dropout=dropout),
                                       d_model, n_heads), d_model, d_ff, moving_avg, dropout)
            for _ in range(e_layers)], norm_layer=L.my_Layernorm(d_model))
        self.decoder = L.DecoderDecomp([
            L.DecoderLayerDecomp(
                L.AutoCorrelationLayer(L.AutoCorrelation(True, factor, attention_dropout=dropout), d_model, n_heads),
                L.AutoCorrelationLayer(L.AutoCorrelation(False, factor, attention_dropout=dropout), d_model, n_heads),
                d_model, channels, d_ff, moving_avg, dropout) for _ in range(d_layers)],
            norm_layer=L.my_Layernorm(d_model), projection=nn.Linear(d_model, channels))

    def forward(self, x):
        mean = torch.mean(x, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(x.size(0), self.pred_len, x.size(2), device=x.device)
        seasonal_init, trend_init = self.decomp(x)
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)
        enc_out = self.encoder(self.enc_embedding(x))
        dec_out = self.dec_embedding(seasonal_init)
        seasonal_part, trend_part = self.decoder(dec_out, enc_out, trend=trend_init)
        out = trend_part + seasonal_part
        return out[:, -self.pred_len:, :]


# ════════════════════════ 4. FEDformer (Fourier 增强) ════════════════════════

class FEDformer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_layers=1, d_ff=256, dropout=0.1, moving_avg=3,
                 modes=0, **kw):
        super().__init__()
        self.pred_len, self.label_len = pred_len, _label_len(seq_len)
        self.decomp = L.series_decomp(moving_avg)
        self.enc_embedding = L.DataEmbedding_wo_pos(channels, d_model, dropout)
        self.dec_embedding = L.DataEmbedding_wo_pos(channels, d_model, dropout)
        dk = d_model // n_heads
        enc_len = seq_len
        dec_len = self.label_len + pred_len
        self.encoder = L.EncoderDecomp([
            L.EncoderLayerDecomp(
                L.AutoCorrelationLayer(L.FourierBlock(dk, dk, enc_len, modes), d_model, n_heads),
                d_model, d_ff, moving_avg, dropout) for _ in range(e_layers)],
            norm_layer=L.my_Layernorm(d_model))
        self.decoder = L.DecoderDecomp([
            L.DecoderLayerDecomp(
                L.AutoCorrelationLayer(L.FourierBlock(dk, dk, dec_len, modes), d_model, n_heads),
                L.AutoCorrelationLayer(L.FourierBlock(dk, dk, dec_len, modes), d_model, n_heads),
                d_model, channels, d_ff, moving_avg, dropout) for _ in range(d_layers)],
            norm_layer=L.my_Layernorm(d_model), projection=nn.Linear(d_model, channels))

    def forward(self, x):
        mean = torch.mean(x, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(x.size(0), self.pred_len, x.size(2), device=x.device)
        seasonal_init, trend_init = self.decomp(x)
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)
        enc_out = self.encoder(self.enc_embedding(x))
        dec_out = self.dec_embedding(seasonal_init)
        seasonal_part, trend_part = self.decoder(dec_out, enc_out, trend=trend_init)
        out = trend_part + seasonal_part
        return out[:, -self.pred_len:, :]


# ════════════════════════ 5. Pyraformer (紧凑金字塔注意力) ════════════════════════

class Pyraformer(nn.Module):
    """金字塔注意力：构造多分辨率节点(strided conv)，跨尺度全注意力后解码。"""

    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_ff=256, dropout=0.1, window_size=2,
                 subtract_last=True, **kw):
        super().__init__()
        self.pred_len = pred_len
        self.subtract_last = subtract_last
        self.embedding = L.DataEmbedding(channels, d_model, dropout)
        self.conv_layers = nn.ModuleList()
        cur = seq_len
        self.scale_lens = [cur]
        for _ in range(2):
            if cur <= 1:
                break
            self.conv_layers.append(nn.Conv1d(d_model, d_model, window_size,
                                              stride=window_size, padding=0))
            cur = (cur - window_size) // window_size + 1
            cur = max(cur, 1)
            self.scale_lens.append(cur)
        self.encoder = L.Encoder([
            L.EncoderLayer(L.AttentionLayer(L.FullAttention(False, attention_dropout=dropout),
                                            d_model, n_heads), d_model, d_ff, dropout)
            for _ in range(e_layers)], norm_layer=nn.LayerNorm(d_model))
        total = sum(self.scale_lens)
        self.head = nn.Linear(d_model * total, pred_len * channels)
        self.channels = channels

    def forward(self, x):
        B = x.size(0)
        x, last = _sub_last(x, self.subtract_last)
        z = self.embedding(x)                    # (B,L,d)
        nodes = [z]
        cur = z.transpose(1, 2)                  # (B,d,L)
        for conv in self.conv_layers:
            cur = conv(cur)
            nodes.append(cur.transpose(1, 2))
        seq = torch.cat(nodes, dim=1)            # (B, sum_scales, d)
        enc = self.encoder(seq)
        out = self.head(enc.reshape(B, -1)).reshape(B, self.pred_len, self.channels)
        return _add_last(out, last)


# ════════════════════════ 6. PatchTST (通道独立 + patch) ════════════════════════

class PatchTST(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_ff=256, dropout=0.1, patch_len=2, stride=1,
                 subtract_last=True, **kw):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.subtract_last = subtract_last
        patch_len = min(patch_len, seq_len)
        stride = max(min(stride, patch_len), 1)
        self.patch_len, self.stride = patch_len, stride
        self.patch_num = (seq_len - patch_len) // stride + 1
        self.W_P = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(self.patch_num, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.encoder = L.Encoder([
            L.EncoderLayer(L.AttentionLayer(L.FullAttention(False, attention_dropout=dropout),
                                            d_model, n_heads), d_model, d_ff, dropout)
            for _ in range(e_layers)], norm_layer=nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model * self.patch_num, pred_len)

    def forward(self, x):                        # (B,L,C) 通道独立
        B, Lc, C = x.shape
        x, last = _sub_last(x, self.subtract_last)
        xc = x.permute(0, 2, 1)                  # (B,C,L)
        patches = xc.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B,C,pn,pl)
        pn = patches.size(2)
        z = self.W_P(patches) + self.pos[:pn]    # (B,C,pn,d)
        z = self.dropout(z).reshape(B * C, pn, -1)
        enc = self.encoder(z)                    # (B*C, pn, d)
        out = self.head(enc.reshape(B * C, -1))  # (B*C, pred)
        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        return _add_last(out, last)


# ════════════════════════ 7. TimesNet ════════════════════════

def _fft_periods(x, k):
    # FFT 在 fp16 下仅支持 2 的幂长度，强制 float32
    xf = torch.fft.rfft(x.float(), dim=1)
    freq = abs(xf).mean(0).mean(-1)
    freq[0] = 0
    k = min(k, freq.numel() - 1) if freq.numel() > 1 else 1
    k = max(k, 1)
    _, top = torch.topk(freq, k)
    top = top.detach().cpu().numpy()
    period = [max(x.shape[1] // int(t), 1) if int(t) > 0 else 1 for t in top]
    return period, abs(xf).mean(-1)[:, top]


class _TimesBlock(nn.Module):
    def __init__(self, seq_len, pred_len, d_model, d_ff, k, num_kernels=6):
        super().__init__()
        self.seq_len, self.pred_len, self.k = seq_len, pred_len, k
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_ff, 3, padding=1), nn.GELU(),
            nn.Conv2d(d_ff, d_model, 3, padding=1))

    def forward(self, x):                        # (B, T, d)
        B, T, N = x.shape
        periods, weight = _fft_periods(x, self.k)
        res = []
        for i, p in enumerate(periods):
            p = max(p, 1)
            length = math.ceil(T / p) * p
            if length > T:
                pad = torch.zeros(B, length - T, N, device=x.device)
                out = torch.cat([x, pad], dim=1)
            else:
                out = x
            out = out.reshape(B, length // p, p, N).permute(0, 3, 1, 2)
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)[:, :T, :]
            res.append(out)
        res = torch.stack(res, dim=-1)           # (B,T,N,k)
        weight = F.softmax(weight, dim=1)        # (B,k)
        weight = weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        return torch.sum(res * weight, -1) + x


class TimesNet(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=64, d_ff=64,
                 e_layers=2, top_k=2, dropout=0.1, **kw):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.embedding = L.DataEmbedding(channels, d_model, dropout)
        self.predict_linear = nn.Linear(seq_len, seq_len + pred_len)
        self.blocks = nn.ModuleList([
            _TimesBlock(seq_len, pred_len, d_model, d_ff, top_k) for _ in range(e_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, channels)

    def forward(self, x):
        means = x.mean(1, keepdim=True).detach()
        xe = x - means
        stdev = torch.sqrt(torch.var(xe, dim=1, keepdim=True, unbiased=False) + 1e-5)
        xe = xe / stdev
        enc = self.embedding(xe)                 # (B,L,d)
        enc = self.predict_linear(enc.permute(0, 2, 1)).permute(0, 2, 1)  # (B,L+P,d)
        for blk in self.blocks:
            enc = self.norm(blk(enc))
        out = self.projection(enc)
        out = out * stdev[:, 0].unsqueeze(1) + means[:, 0].unsqueeze(1)
        return out[:, -self.pred_len:, :]


# ════════════════════════ 8. iTransformer ════════════════════════

class iTransformer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=8,
                 e_layers=2, d_ff=256, dropout=0.1, factor=5, **kw):
        super().__init__()
        self.pred_len = pred_len
        self.enc_embedding = L.DataEmbedding_inverted(seq_len, d_model, dropout)
        self.encoder = L.Encoder([
            L.EncoderLayer(L.AttentionLayer(L.FullAttention(False, factor, attention_dropout=dropout),
                                            d_model, n_heads), d_model, d_ff, dropout)
            for _ in range(e_layers)], norm_layer=nn.LayerNorm(d_model))
        self.projection = nn.Linear(d_model, pred_len)

    def forward(self, x):                        # (B,L,C)
        means = x.mean(1, keepdim=True).detach()
        xe = x - means
        stdev = torch.sqrt(torch.var(xe, dim=1, keepdim=True, unbiased=False) + 1e-5)
        xe = xe / stdev
        enc_out = self.enc_embedding(xe)         # (B,C,d) 变量作为 token
        enc_out = self.encoder(enc_out)
        dec_out = self.projection(enc_out).permute(0, 2, 1)   # (B,pred,C)
        dec_out = dec_out * stdev + means
        return dec_out[:, -self.pred_len:, :]


# ════════════════════════ 9. TimeMixer (紧凑可分解多尺度混合) ════════════════════════

class TimeMixer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, d_model=64, e_layers=2,
                 down_sampling_window=2, down_sampling_layers=1, moving_avg=3,
                 dropout=0.1, **kw):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.scales = down_sampling_layers + 1
        self.decomp = L.series_decomp(moving_avg)
        self.embed = nn.Linear(channels, d_model)
        self.season_mix = nn.ModuleList([nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            for _ in range(e_layers)])
        self.trend_mix = nn.ModuleList([nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            for _ in range(e_layers)])
        self.dropout = nn.Dropout(dropout)
        self.pred = nn.Linear(seq_len * d_model, pred_len * channels)

    def forward(self, x):                        # (B,L,C)
        B = x.size(0)
        z = self.embed(x)                        # (B,L,d)
        for sm, tm in zip(self.season_mix, self.trend_mix):
            s, t = self.decomp(z)
            z = z + self.dropout(sm(s)) + self.dropout(tm(t))
        out = self.pred(z.reshape(B, -1))
        return out.reshape(B, self.pred_len, self.channels)


# ════════════════════════ 10. N-BEATS ════════════════════════

class _NBeatsBlock(nn.Module):
    def __init__(self, in_dim, theta_dim, hidden, layers, backcast, forecast):
        super().__init__()
        net = []
        d = in_dim
        for _ in range(layers):
            net += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.fc = nn.Sequential(*net)
        self.theta_b = nn.Linear(hidden, backcast)
        self.theta_f = nn.Linear(hidden, forecast)

    def forward(self, x):
        h = self.fc(x)
        return self.theta_b(h), self.theta_f(h)


class NBEATS(nn.Module):
    """通用堆叠（generic basis），逐通道共享。"""

    def __init__(self, seq_len, pred_len, channels, hidden=256, blocks=3, layers=4, **kw):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.blocks = nn.ModuleList([
            _NBeatsBlock(seq_len, hidden, hidden, layers, seq_len, pred_len)
            for _ in range(blocks)])

    def forward(self, x):                        # (B,L,C)
        B, Lc, C = x.shape
        xc = x.permute(0, 2, 1).reshape(B * C, Lc)
        residual = xc
        forecast = torch.zeros(B * C, self.pred_len, device=x.device)
        for blk in self.blocks:
            b, f = blk(residual)
            residual = residual - b
            forecast = forecast + f
        return forecast.reshape(B, C, self.pred_len).permute(0, 2, 1)


# ════════════════════════ 11. N-HiTS (紧凑多率分层) ════════════════════════

class _NHitsBlock(nn.Module):
    def __init__(self, seq_len, pred_len, hidden, layers, pool):
        super().__init__()
        self.pool = nn.MaxPool1d(pool, stride=pool, ceil_mode=True)
        pooled = math.ceil(seq_len / pool)
        net = []
        d = pooled
        for _ in range(layers):
            net += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.fc = nn.Sequential(*net)
        self.theta_b = nn.Linear(hidden, seq_len)
        self.theta_f = nn.Linear(hidden, pred_len)

    def forward(self, x):                        # (BC, L)
        p = self.pool(x.unsqueeze(1)).squeeze(1)
        h = self.fc(p)
        return self.theta_b(h), self.theta_f(h)


class NHiTS(nn.Module):
    def __init__(self, seq_len, pred_len, channels, hidden=256, layers=2,
                 pools=(1, 2, 3), **kw):
        super().__init__()
        self.seq_len, self.pred_len, self.channels = seq_len, pred_len, channels
        self.blocks = nn.ModuleList([
            _NHitsBlock(seq_len, pred_len, hidden, layers, min(p, seq_len)) for p in pools])

    def forward(self, x):
        B, Lc, C = x.shape
        xc = x.permute(0, 2, 1).reshape(B * C, Lc)
        residual = xc
        forecast = torch.zeros(B * C, self.pred_len, device=x.device)
        for blk in self.blocks:
            b, f = blk(residual)
            residual = residual - b
            forecast = forecast + f
        return forecast.reshape(B, C, self.pred_len).permute(0, 2, 1)


# ════════════════════════ 12. TSMixer ════════════════════════

class _MixerBlock(nn.Module):
    def __init__(self, seq_len, channels, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.time_mix = nn.Sequential(nn.Linear(seq_len, seq_len), nn.ReLU(),
                                      nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(channels)
        self.feat_mix = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(),
                                      nn.Dropout(dropout))

    def forward(self, x):                        # (B,L,C)
        y = self.norm1(x)
        y = self.time_mix(y.transpose(1, 2)).transpose(1, 2)
        x = x + y
        y = self.norm2(x)
        y = self.feat_mix(y)
        return x + y


class TSMixer(nn.Module):
    def __init__(self, seq_len, pred_len, channels, e_layers=2, dropout=0.1, **kw):
        super().__init__()
        self.pred_len = pred_len
        self.blocks = nn.ModuleList([
            _MixerBlock(seq_len, channels, dropout) for _ in range(e_layers)])
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x):                        # (B,L,C)
        for blk in self.blocks:
            x = blk(x)
        out = self.head(x.transpose(1, 2)).transpose(1, 2)
        return out[:, -self.pred_len:, :]
