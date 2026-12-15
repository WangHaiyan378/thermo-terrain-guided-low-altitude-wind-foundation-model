"""CPU forward/backward checks of the architecture, requiring no private data."""
import json
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from config import ModelConfig, LossConfig
from model import ThermoTerrainWindModel
from losses import PhysicsConsistencyLoss

torch.set_num_threads(1)
torch.manual_seed(42)
cfg = ModelConfig(tin=4, tout=3, d_model=32, nhead=4, ffn_dim=64,
                  num_fusion_layers=2, num_encoder_layers=2,
                  gate_hidden_dim=32, horizon_embed_dim=16,
                  num_output_head_layers=3, lcz_mode='patch3x3',
                  output_head_mode='cross_attn', output_mlp_residual=True,
                  output_query_residual=True, dropout=0., drop_path_rate=0.)
model = ThermoTerrainWindModel(cfg)
x = dict(hist_uv=torch.randn(2,4,6,2), hist_trh=torch.randn(2,4,6,2),
         hist_t2m=torch.randn(2,4,1), lcz_patch=torch.randint(0,101,(2,3,3)),
         dem_feat=torch.randn(2,6), dem_patch=torch.randn(2,3,3))
y = model(**x)
assert y.shape == (2,3,6,2) and torch.isfinite(y).all()
loss, terms = PhysicsConsistencyLoss(LossConfig())(y, torch.randn_like(y))
assert torch.isfinite(loss)
loss.backward()
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
# ReZero paths initially gate upstream gradients. Verify nonzero gradients in
# each branch after giving the residual coefficients a small nonzero value.
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith('alpha'):
            p.fill_(0.1)
model.zero_grad(set_to_none=True)
loss2, _ = PhysicsConsistencyLoss(LossConfig())(model(**x), torch.randn_like(y))
loss2.backward()
branch_grad = {}
for name in ('wind_encoder','meteo_encoder','terrain_encoder','fusion','encoder','output_head'):
    branch_grad[name] = sum(float(p.grad.abs().sum()) for p in getattr(model,name).parameters() if p.grad is not None)
    assert branch_grad[name] > 0, name
model.eval()
with torch.no_grad():
    before = model(**x)
    changed = dict(x, hist_trh=x['hist_trh']+1)
    condition_effect = float((model(**changed)-before).abs().max())
    assert condition_effect > 0
print(json.dumps({'torch':torch.__version__, 'device':'cpu', 'output_shape':list(y.shape),
                  'finite_loss':float(loss.detach()), 'branch_gradient_l1':branch_grad,
                  'thermal_condition_effect':condition_effect, 'status':'passed'}, indent=2))
