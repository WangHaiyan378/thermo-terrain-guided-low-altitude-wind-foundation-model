"""Inspect a trusted project checkpoint on CPU without allocating its full weights."""
import argparse
import dataclasses
import json
import pathlib
import sys
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from model import ThermoTerrainWindModel


def plain(value):
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    return value


def build_meta_model(config):
    # The original model computes a scalar from its six physical heights at
    # construction. Keep those tiny constants on CPU; parameters stay on meta.
    original_tensor = torch.tensor
    def cpu_constants(*args, **kwargs):
        kwargs.setdefault('device', 'cpu')
        return original_tensor(*args, **kwargs)
    with torch.device('meta'), patch('torch.tensor', cpu_constants):
        return ThermoTerrainWindModel(config)


def audit(path):
    # Existing files contain ModelConfig and WindowsPath objects. Only inspect
    # checkpoints you trust: weights_only=False allows Python pickle objects.
    with patch('pathlib.WindowsPath', pathlib.PosixPath), FakeTensorMode():
        checkpoint = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    model = build_meta_model(checkpoint['model_config'])
    state = checkpoint['model_state_dict']
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatches = [k for k in set(expected) & set(state) if expected[k].shape != state[k].shape]
    result = {
        'checkpoint': str(path), 'checkpoint_bytes': pathlib.Path(path).stat().st_size,
        'inspection': 'metadata and architecture shapes; not a tensor payload integrity check or evaluation',
        'epoch': checkpoint.get('epoch'), 'global_step': checkpoint.get('global_step'),
        'best_val_loss': checkpoint.get('best_val_loss'),
        'parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'state_numel': sum(p.numel() for p in state.values()),
        'state_tensors': len(state),
        'modules': {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()},
        'missing_keys': missing, 'unexpected_keys': unexpected, 'shape_mismatches': mismatches,
        'model_config': plain(checkpoint['model_config']),
        'config': plain(checkpoint.get('config')),
    }
    if 'finetune_cfg' in checkpoint:
        result['finetune_cfg'] = plain(checkpoint['finetune_cfg'])
        result['finetune_scope'] = checkpoint.get('trainable_scope')
        result['val_loss'] = checkpoint.get('val_loss')
        scope = result['finetune_scope']
        prefixes = ('output_head.',) if scope == 'output_head' else ('output_head.trunk.', 'output_head.heads.')
        result['finetune_trainable_parameters'] = sum(p.numel() for n,p in model.named_parameters() if n.startswith(prefixes))
    result['architecture_matches'] = not (missing or unexpected or mismatches)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=pathlib.Path)
    parser.add_argument('--output', type=pathlib.Path)
    args = parser.parse_args()
    result = audit(args.checkpoint)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text)
    if not result['architecture_matches']:
        raise SystemExit(1)
