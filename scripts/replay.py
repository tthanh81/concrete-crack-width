"""Replay the final S,G inputs without TIFF, YOLO or the intermediate caches."""
import csv,gzip,json,argparse
from collections import Counter,defaultdict
from statistics import mean
from math import isclose
import run_local_lc as w
def read(name):
    with (w.ROOT/'results'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def index(name,n):
    rows=read(name)
    d={r['Profile']:r for r in rows}
    assert len(d)==len(rows)==n
    return d
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solve',choices=['sample','lc','pairs'])
    args=parser.parse_args()
    geo=index('geometry.csv',19098)
    widths=index('widths.csv',16010)
    pairs=index('analysis/rq1_pairs.csv',72)
    audit=index('audit/records.csv',16010)
    traj=index('analysis/trajectories.csv',12570)
    assert set(widths)=={k for k,r in geo.items() if r['status']=='valid'}==set(audit)
    assert set(pairs)<=set(widths)
    assert sum(int(r['calls_LC'])<int(r['calls_L']) for r in pairs.values())==47
    assert sum(int(r['calls_LC'])==int(r['calls_L']) for r in pairs.values())==25
    groups=defaultdict(dict)
    for k,r in widths.items():
        assert r['status']=='converged' and -1e-8<=float(r['gap_pixels'])<=.25000001
        assert isclose((float(r['L_pixels'])+float(r['U_pixels']))*3.96875/2,float(r['width_um']))
        key=(r['Series'],r['Image_CSV'],r['Gridline'])
        groups[key][int(r['Stage'])]=k
    full=[d for d in groups.values() if set(d)==set(range(1,7))]
    assert len(full)==2095 and {k for d in full for k in d.values()}==set(traj)
    means=defaultdict(list)
    for d in full:
        x=float(widths[d[1]]['width_um'])
        for i,k in d.items():
            y=float(widths[k]['width_um'])
            assert isclose(float(traj[k]['CCR_percent']),100*(1-y/x),abs_tol=1e-8)
            if i==6:means[widths[k]['Series']].append(100*(1-y/x))
    for r in read('audit/comparisons.csv'):
        if r['weight']=='Gridline' and r['subset']=='C':
            assert isclose(mean(means[r['Series']]),float(r['CCR']),abs_tol=1e-8)
    assert len(read('sensitivity.csv'))==120
    seen=set();solves=0
    with gzip.open(w.ROOT/'inputs/segments.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            k,v,a,b=json.loads(line)
            assert k not in seen
            seen.add(k)
            digest=w.geometry_hash(v,a,b)
            assert digest==geo[k]['geometry_sha256']==widths[k]['geometry_sha256']==audit[k]['geometry_sha256']
            if k in pairs:assert digest==pairs[k]['geometry_sha256']
            if not args.solve:continue
            if args.solve=='sample' and (k not in pairs or pairs[k]['pair_id']!='69'):continue
            if args.solve=='pairs' and k not in pairs:continue
            S=w.ConvexPolygon(v);c=S.segment_data(w.np.array(a),w.np.array(b))
            for method in (['LC'] if args.solve=='lc' else ['L','LC']):
                r=w.algorithm2(S,a,b,epsilon=.25,eta=.1,Lf=c['Lf'],B=c['B'],concavity=method=='LC',t0=.5,
                    max_calls=float('inf'),point_max_splits=4000000,partition='angle',point_backend='numba',trace=False)
                assert r['status']=='converged'
                w.validate_solution(r)
                if method=='LC':assert isclose(r['width_mid']*3.96875,float(widths[k]['width_um']),abs_tol=1e-6),k
                if args.solve!='lc':
                    assert r['n_calls']==int(pairs[k]['calls_'+method]) and r['chord_calls']==int(pairs[k]['chords_'+method]),k
                solves+=1
                if solves%100==0:print(solves,flush=True)
    assert seen==set(widths) and solves=={None:0,'sample':2,'lc':16010,'pairs':144}[args.solve]
    print('PASS 19098 records, 16010 S/G hashes, 2095 trajectories, 72 pairs, 120 sensitivity rows, solves =',solves)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    main()
