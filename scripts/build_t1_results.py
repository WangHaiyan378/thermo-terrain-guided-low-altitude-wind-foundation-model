"""Extract t+1 rows from archived CSVs without inference or metric interpolation."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/t1'
OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def first_step(path):
    rows = [row for row in read(path) if row['step'] == 't+1']
    if len(rows) != 1:
        raise ValueError(f'Expected exactly one t+1 row: {path}')
    return rows[0]

def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

rows = []
for record in json.loads((ROOT / 'evidence/ranking.json').read_text()):
    if record['n_samples'] != 905940 or 'tin12' not in record['report']:
        continue
    directory = ROOT / 'evidence/metrics' / record['report']
    speed = first_step(directory / 'metrics_speed_dir_by_timestep.csv')
    uv = first_step(directory / 'metrics_by_timestep.csv')
    rows.append({'report': record['report'], 'n_samples': record['n_samples'],
                 **speed, **{key: value for key, value in uv.items() if key != 'step'}})
rows.sort(key=lambda row: float(row['speed_RMSE']))
write('main_models.csv', rows)
local = [row for row in read(ROOT / 'results/eval_baselines_region_out/by_step_beijing.csv')
         if row['step'] == 't+1']
local.sort(key=lambda row: float(row['speed_RMSE']))
write('local_baselines.csv', local)
heights = [row for row in read(ROOT / 'results/eval_baselines_region_out/by_height_step_beijing.csv')
           if row['step'] == 't+1' and row['model'] in ('MyModel(pretrained)', 'MyModel(finetuned)')]
write('local_by_height.csv', heights)
print(f'Extracted {len(rows)} main records, {len(local)} local records and {len(heights)} height rows.')
