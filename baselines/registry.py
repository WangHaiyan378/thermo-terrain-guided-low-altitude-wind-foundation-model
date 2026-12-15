"""baseline 模型注册表：name → 构造器。新增模型只需在此登记。"""
from __future__ import annotations

import models as M

# 统一构造签名: builder(seq_len, pred_len, channels, **params)
MODEL_REGISTRY = {
    "Persistence": M.Persistence,
    "MLP": M.MLP,
    "DLinear": M.DLinear,
    "NLinear": M.NLinear,
    "LSTM": M.LSTM,
    "GRU": M.GRU,
    "TCN": M.TCN,
    "Transformer": M.Transformer,
}


def build_model(name: str, seq_len: int, pred_len: int, channels: int, params: dict):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"未注册的 baseline 模型: {name}. 可选: {list(MODEL_REGISTRY)}")
    params = params or {}
    return MODEL_REGISTRY[name](seq_len=seq_len, pred_len=pred_len,
                                channels=channels, **params)


def is_trainable(name: str) -> bool:
    """Persistence 等无参模型不需要训练。"""
    return name not in ("Persistence",)
