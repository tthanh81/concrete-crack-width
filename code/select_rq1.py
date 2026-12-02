"""Deterministic computational sample; selected without seeing solver results."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
g=pd.read_csv(ROOT/'results/geometry/geometry.csv')
rows=[]
for (series,stage),h in g[(g.status=='valid')&(g.Image==1)].groupby(['Series','Stage']):
    h=h.sort_values(['B','record_id']).reset_index(drop=True)
    for quantile in [.2,.5,.8]:
        k=round(quantile*(len(h)-1));r=h.iloc[k]
        rows.append(dict(Series=series,Image=1,Stage=int(stage),quantile=quantile,
                         record_id=int(r.record_id),B=float(r.B),eligible=len(h)))
d=pd.DataFrame(rows)
assert len(d)==72 and d.record_id.nunique()==72 and d.groupby('Series').size().eq(18).all()
out=ROOT/'results/rq1_selection';out.mkdir(exist_ok=True)
d.to_csv(out/'selection.csv',index=False)
(out/'ids.json').write_text(json.dumps(d.record_id.tolist()),encoding='utf-8')
(out/'sensitivity_ids.json').write_text(json.dumps(d[d['quantile']==.5].record_id.tolist()),encoding='utf-8')
base=json.loads((ROOT/'code/application_numba_config.json').read_text())
for name,budget in [('budget',129),('tolerance',4097)]:
    cfg={**base,'max_calls':budget,'purpose':'RQ1 '+name+'; 72 geometry-selected records, CSV Image 1 in each Series; same inputs/tolerances/backend for L and LC'}
    (ROOT/'code'/('rq1_'+name+'_config.json')).write_text(json.dumps(cfg,indent=2),encoding='utf-8')
print(d.to_string(index=False))
