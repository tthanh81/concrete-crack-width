import run_local_lc as base
import csv,json
root=base.ROOT/'outputs'
out=root/'audit_cut_gain_v2'
out.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
pairs=read(root/'rq1_pairs_v1/pairs.csv')
geo={r['Profile']:r for r in read(root/'geometry_centre_v2/geometry.csv')}
assert len(pairs)==72 and all(geo[r['Profile']]['geometry_sha256']==r['geometry_sha256'] for r in pairs)
equal=max((r for r in pairs if r['calls_L']==r['calls_LC']),key=lambda r:int(r['calls_L']))
fast=sorted((r for r in pairs if int(r['calls_L'])>int(r['calls_LC']) and int(r['calls_L'])<=1500),key=lambda r:float(r['call_ratio_LC_L']))
chosen=[equal,fast[len(fast)//2]]
rows=[]
for row in chosen:
    g=geo[row['Profile']]
    S,a,b,c,_,_=base.load_geometry(g)
    for label in ['L','LC']:
        r=base.algorithm2(S,a,b,epsilon=.25,eta=.1,Lf=c['Lf'],B=c['B'],concavity=label=='LC',t0=.5,
            max_calls=float('inf'),point_max_splits=4000000,partition='angle',point_backend='numba',trace=True)
        base.validate_solution(r)
        assert r['n_calls']==int(row['calls_'+label]) and r['chord_calls']==int(row['chords_'+label])
        print(row['pair_id'],label,r['n_calls'],len(r['history']))
        hist=[{k:h[k] for k in ['n','L','U','gap']} for h in r['history']]
        if not hist or hist[-1]['n']!=r['n_calls']:hist.append(dict(n=r['n_calls'],L=r['L'],U=r['U'],gap=r['gap']))
        for h in hist:rows.append(dict(pair=row['pair_id'],Profile=row['Profile'],method=label,**h))
with (out/'traces.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('PASS 72 unchanged pairs and 4 trace replays')
