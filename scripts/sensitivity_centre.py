import run_local_lc as w
import json,csv,numpy as np
from pathlib import Path
base=w.ROOT/'outputs'
p=base/'rq1_selection_v1/selection.json'
out=base/'sensitivity_centre_v2'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=[r for r in json.loads(p.read_text(encoding='utf-8-sig'))['records'] if float(r['quantile'])==.5]
ref={r['Profile']:r for r in read(base/'width_lc_centre_v2/results.csv')}
assert len(rows)==len({(r['Series'],r['Stage']) for r in rows})==24
settings=[('base',.1,.25,.1),('wide',.05,.25,.1),('short',.2,.25,.1),('fine',.1,.125,.05),('coarse',.1,.5,.1)]
cfg=dict(selection_sha=w.sha(p),profiles=[r['Profile'] for r in rows],settings=settings,script=w.sha(__file__),solver=w.sha(w.__file__),source=w.sha(base/'width_lc_centre_v2/results.csv'),fixed_S=True,uses_MANwidth=False)
out.mkdir(exist_ok=True)
if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==json.loads(json.dumps(cfg))
else:w.atomic_json(out/'config.json',cfg)
results=[]
for r in rows:
    key=r['Profile']
    S,a,b,_,digest,h=w.load_geometry(r)
    assert h==r['geometry_file_sha256'] and digest==ref[key]['geometry_sha256']
    sol={}
    for name,alpha,e,t in settings:
        w.EPSILON=e
        w.ETA=t
        delta=(alpha-.1)*(b-a)/.8
        u,v=a+delta,b-delta
        c=S.segment_data(u,v)
        assert c['r_G']>1e-7
        z=w.algorithm2(S,u,v,epsilon=e,eta=t,Lf=c['Lf'],B=c['B'],concavity=True,t0=.5,partition='angle',point_backend='numba',trace=False,max_calls=1025,point_max_splits=4000000)
        w.validate_solution(z)
        assert z['status']=='converged' and np.allclose(z['p_best'],u+z['t_best']*(v-u))
        sol[name]=z
        results.append(dict(Profile=key,setting=name,trim=alpha,epsilon=e,eta=t,L=z['L'],U=z['U'],gap=z['gap'],width_um=z['width_mid']*w.SCALE,delta_um=(z['width_mid']-sol['base']['width_mid'])*w.SCALE,calls=z['n_calls'],chords=z['chord_calls']))
    assert abs(sol['base']['width_mid']*w.SCALE-float(ref[key]['width_um']))<1e-7
    same=[sol[n] for n in ('fine','base','coarse')]
    assert max(x['L'] for x in same)<=min(x['U'] for x in same)+1e-7
    assert sol['short']['L']<=min(sol['base']['U'],sol['wide']['U'])+1e-7 and sol['base']['L']<=sol['wide']['U']+1e-7
with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
summary=dict(status='PASS',cases=len(rows),solves=len(results),absolute_delta_um={})
for name,*_ in settings:
    d=[abs(r['delta_um']) for r in results if r['setting']==name]
    summary['absolute_delta_um'][name]=dict(median=float(np.median(d)),maximum=max(d))
w.atomic_json(out/'summary.json',summary)
print(summary)
