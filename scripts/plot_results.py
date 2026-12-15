"""Plot archived t+1 metrics; run build_t1_results.py first."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/results'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

def read(name):
    with (ROOT / 'results/t1' / name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def save(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    svg = OUT / (name + '.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)

row = read('main_models.csv')[0]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
values = [float(row[k]) for k in ('u_RMSE', 'v_RMSE', 'speed_RMSE')]
ax.bar(['u component', 'v component', 'Wind speed'], values,
       color=['#2563eb', '#e45756', '#0f766e'], width=.55)
for i, value in enumerate(values):
    ax.text(i, value + .035, f'{value:.4f}', ha='center')
ax.set(ylabel='RMSE (m/s)', ylim=(0, 1.75), title='Chengdu: t+1 hour prediction')
ax.grid(axis='y', alpha=.2)
fig.tight_layout()
save(fig, 'horizon_rmse')

rows = read('local_by_height.csv')
heights = sorted({int(row['height']) for row in rows})
lookup = {(row['model'], int(row['height'])): row for row in rows}
local = read('local_baselines.csv')
by_model = {row['model']: row for row in local}
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={'width_ratios': [1.45, 1]})
for model, name, color in [('MyModel(pretrained)', 'Pretrained', '#94a3b8'),
                            ('MyModel(finetuned)', 'Fine-tuned', '#0f766e')]:
    a.plot(heights, [float(lookup[model, z]['speed_RMSE']) for z in heights],
           '-o', label=name, color=color)
a.set(xlabel='Height (m)', ylabel='Wind-speed RMSE (m/s)',
      title='Beijing: t+1 hour by height', xticks=heights)
a.legend()
a.grid(alpha=.2)
values = [float(by_model[model]['speed_RMSE'])
          for model in ('MyModel(pretrained)', 'MyModel(finetuned)')]
b.bar(['Pretrained', 'Fine-tuned'], values, color=['#94a3b8', '#0f766e'], width=.6)
for i, value in enumerate(values):
    b.text(i, value + .025, f'{value:.4f}', ha='center')
b.set(ylabel='Wind-speed RMSE (m/s)', ylim=(0, 1.85),
      title=f't+1 reduction: {(1 - values[1] / values[0]) * 100:.2f}%')
fig.tight_layout()
save(fig, 'local_finetuning')

labels = {'MyModel(finetuned)': 'Ours (fine-tuned)',
          'MyModel(pretrained)': 'Ours (pretrained)',
          'baselines/transformer': 'Transformer (basic)',
          'baselines_advanced/transformer': 'Transformer (advanced)'}
fig, ax = plt.subplots(figsize=(9, 7.2))
values = [float(row['speed_RMSE']) for row in local]
colors = ['#0f766e' if 'finetuned' in row['model'] else '#e3a64b'
          if 'pretrained' in row['model'] else '#9aabc2' for row in local]
ax.barh(range(len(local)), values, color=colors)
ax.set(yticks=range(len(local)),
       yticklabels=[labels.get(row['model'], row['model'].split('/')[-1]) for row in local],
       xlabel='Wind-speed RMSE (m/s)', title='Beijing: t+1 hour model comparison',
       xlim=(0, max(values) * 1.18))
ax.invert_yaxis()
for i, value in enumerate(values):
    ax.text(value + .025, i, f'{value:.4f}', va='center', fontsize=9)
fig.tight_layout()
save(fig, 'local_baselines')
print('Saved three t+1 figures as PNG and SVG.')
