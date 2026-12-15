"""通用强 baseline 注册表：name → 构造器。新增模型只需在此登记。"""
from __future__ import annotations

import models as M

MODEL_REGISTRY = {
    "Transformer": M.Transformer,
    "Informer": M.Informer,
    "Autoformer": M.Autoformer,
    "FEDformer": M.FEDformer,
    "Pyraformer": M.Pyraformer,
    "PatchTST": M.PatchTST,
    "TimesNet": M.TimesNet,
    "iTransformer": M.iTransformer,
    "TimeMixer": M.TimeMixer,
    "NBEATS": M.NBEATS,
    "NHiTS": M.NHiTS,
    "TSMixer": M.TSMixer,
}


def build_model(name: str, seq_len: int, pred_len: int, channels: int, params: dict):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"未注册的模型: {name}. 可选: {list(MODEL_REGISTRY)}")
    params = params or {}
    return MODEL_REGISTRY[name](seq_len=seq_len, pred_len=pred_len,
                                channels=channels, **params)


def is_trainable(name: str) -> bool:
    return True
