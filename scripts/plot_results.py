"""Plot preserved historical CSVs; no model inference or metric estimation."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/results'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)

r=read(ROOT/'results/ppt/multihorizon.csv')
fig,ax=plt.subplots(figsize=(7.5,4.2))
x=list(range(1,len(r)+1))
ax.plot(x,[float(v['u_RMSE']) for v in r],'-o',label='u component',color='#2563eb')
ax.plot(x,[float(v['v_RMSE']) for v in r],'-s',label='v component',color='#e45756')
ax.set(xticks=x,xlabel='Forecast horizon (hours)',ylabel='RMSE (m/s)',title='Chengdu: historical multi-horizon evaluation')
ax.legend();ax.grid(alpha=.2)
fig.text(.02,-.025,'Source: PPT slide 19; exactly matches large_qres_tin12 CSV. Not a new evaluation.',fontsize=9,color='#555555')
save(fig,'horizon_rmse')

r=read(ROOT/'results/finetune_region/runs/beijing/compare/comparison_by_height.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={'width_ratios':[1.45,1]})
heights=[float(v['height']) for v in r if v['height']!='overall'];v=[v for v in r if v['height']!='overall']
a.plot(heights,[float(x['pre_RMSE']) for x in v],'-o',label='Pretrained',color='#94a3b8')
a.plot(heights,[float(x['ft_RMSE']) for x in v],'-o',label='Fine-tuned',color='#0f766e')
a.set(xlabel='Height (m)',ylabel='Wind-speed RMSE (m/s)',title='Beijing: six-horizon aggregate',xticks=heights)
a.legend();a.grid(alpha=.2)
o=next(x for x in r if x['height']=='overall');vals=[float(o['pre_RMSE']),float(o['ft_RMSE'])]
b.bar(['Pretrained','Fine-tuned'],vals,color=['#94a3b8','#0f766e'],width=.6)
for i,val in enumerate(vals):b.text(i,val+.035,f'{val:.4f}',ha='center')
b.set(ylabel='Wind-speed RMSE (m/s)',ylim=(0,2.85),title=f'Overall reduction: {(1-vals[1]/vals[0])*100:.2f}%')
fig.text(.02,-.025,'Source: runs/beijing/compare/comparison_by_height.csv. Historical validation/selection results.',fontsize=9,color='#555555')
fig.tight_layout();save(fig,'local_finetuning')

r=read(ROOT/'results/eval_baselines_region_out/ranking_beijing.csv')
fig,ax=plt.subplots(figsize=(9,7.2))
labels=[v['model'].replace('baselines_advanced/','').replace('baselines/','') for v in r]
# Two Transformer implementations remain distinct.
labels[2]='Transformer (advanced)';labels[3]='Transformer (basic)'
vals=[float(v['speed_RMSE']) for v in r]
colors=['#0f766e' if 'finetuned' in v['model'] else '#e3a64b' if 'pretrained' in v['model'] else '#9aabc2' for v in r]
ax.barh(range(len(r)),vals,color=colors)
ax.set(yticks=range(len(r)),yticklabels=labels,xlabel='Wind-speed RMSE (m/s)',title='Beijing local-training comparison (historical)')
ax.invert_yaxis();ax.set_xlim(0,5)
for i,v in enumerate(vals):ax.text(v+.035,i,f'{v:.4f}',va='center',fontsize=9)
fig.text(.02,-.02,'Source: eval_baselines_region_out/ranking_beijing.csv. Not an independent untouched test set.',fontsize=9,color='#555555')
fig.tight_layout();save(fig,'local_baselines')
print('Saved PNG + SVG figures in',OUT)
