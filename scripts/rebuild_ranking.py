"""Rebuild historical RMSE summaries; this does not run model evaluation."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = []
for entry in json.loads((ROOT/'evidence/historical_season_metrics.json').read_text()):
    seasons = list(csv.DictReader(io.StringIO(entry['csv'])))
    n = sum(int(x['n_samples']) for x in seasons)
    row = {'report':entry['source'].split('/')[0], 'n_samples':n,
           'source':entry['source'], 'source_sha256':entry['sha256'],
           'method':'sqrt(sum(n_season * rounded_season_rmse**2) / sum(n_season))',
           'approximate':True}
    for key in ('uv_RMSE','speed_RMSE'):
        row[key] = math.sqrt(sum(int(x['n_samples'])*float(x[key])**2 for x in seasons)/n)
    rows.append(row)
rows.sort(key=lambda r:(r['n_samples'],r['speed_RMSE']))
(ROOT/'evidence/ranking.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
with (ROOT/'evidence/ranking.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['report','n_samples','speed_RMSE','uv_RMSE'])
    writer.writeheader()
    writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
for n in sorted(set(r['n_samples'] for r in rows)):
    group=[r for r in rows if r['n_samples']==n]
    for metric in ['speed_RMSE','uv_RMSE']:
        best=min(group,key=lambda r:r[metric])
        print(n,metric,f"{best[metric]:.6f}",best['report'])
