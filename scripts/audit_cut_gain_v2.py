from inspect_low_baselines import read,save,sha,chord,dump,ROOT,SCALE
import numpy as np,json,math
from pathlib import Path
from shapely.geometry import Polygon,Point,LineString,box
from collections import defaultdict
base=ROOT/'outputs'
out=base/'audit_cut_gain_v2'
analysis=base/'analysis_lc_centre_v2/tables'
def hit(q,p,d):
    # First contact, including a tangency or the beginning of an overlap.
    x,y,X,Y=q.bounds
    ray=LineString([p,p+d*(1+math.hypot(X-x,Y-y))])
    contact=q.boundary.intersection(ray)
    assert not contact.is_empty
    return Point(p).distance(contact)
def check():
    q=Polygon(box(0,0,10,10).exterior, [box(4,4,6,6).exterior])
    for y,expected in [(5,2),(4,2),(3,8)]:
        assert abs(hit(q,np.array([2,y]),np.array([1,0]))-expected)<1e-9
    assert abs(hit(q,np.array([2,6]),np.array([1,-1])/np.sqrt(2))-np.sqrt(8))<1e-8
    assert hit(box(0,0,5,5),np.array([2,2]),np.array([-1,0]))==2
    print('PASS first contact, holes, tangent vertex, overlap, rectangle')
def audit(g,w,t):
    k=w['Profile']
    assert g['geometry_sha256']==w['geometry_sha256'] and w['status']=='converged'
    obj=json.loads(Path(w['result_json']).read_text(encoding='utf-8'))
    assert obj['Profile']==k and obj['geometry_file_sha256']==sha(g['geometry_npz'])
    r=obj['attempt_results'][-1]['result']
    assert r['configuration']=='LC' and r['status']=='converged' and abs(float(w['width_um'])-r['width_mid']*SCALE)<1e-7
    m=r['points']['0.5']
    with np.load(g['geometry_npz'],allow_pickle=False) as z:
        f=z['Q_holes_xy'];o=z['Q_holes_offsets']
        q=Polygon(z['Q_outer'],[f[i:j] for i,j in zip(o,o[1:])])
        v=z['S'];s=Polygon(v);a=z['a'];b=z['b']
        origin=np.array(json.loads(z['info_json'].item())['crop_origin_xy'])
    p=np.array(r['p_best']);th=r['theta_best'];d=np.array([math.cos(th),math.sin(th)])
    assert q.is_valid and s.is_valid and q.contains(Point(p)) and np.linalg.norm(m['p']-(a+b)/2)<1e-7
    outside=s.difference(q).area
    e,h=chord(v,p,th); cs=np.linalg.norm(h-e)
    assert abs(cs-r['u_best'])<1e-6
    dist=[q.boundary.distance(Point(j)) for j in (e,h)]
    u1=hit(q,p,-d);u2=hit(q,p,d)
    slack=min(u1-np.linalg.norm(e-p),u2-np.linalg.norm(h-p))
    ok=outside<=1e-6 and slack>=-1e-6
    lo=max(0,r['L']-m['u']);hi=r['U']-m['ell']
    assert hi>=lo-1e-7 and m['status']=='converged'
    if t:assert abs(float(t['width_um'])-float(w['width_um']))<1e-7
    return dict(**{i:w[i] for i in ('Profile','Series','Image_CSV','Gridline','day','width_um','geometry_sha256')},
        complete=int(bool(t)),strict=int(g['selection_audit_status']=='unique_centre_segment'),holes=g['Q_holes'],
        x_px=p[0]+origin[0],y_px=p[1]+origin[1],t_best=r['t_best'],cut_ends=sum(i>1e-4 for i in dist),
        d1_px=dist[0],d2_px=dist[1],dmax_px=max(dist),outside_px2=outside,min_ray_slack_px=slack,
        comparable=int(ok),cs_px=cs,cq_px=u1+u2,delta_um=max(0,u1+u2-cs)*SCALE if ok else '',
        fixed_p_upper_um=max(0,u1+u2-r['ell_best'])*SCALE if ok else '',
        midpoint_um=(m['u']+m['ell'])*SCALE/2,gain_lo_um=lo*SCALE,gain_hi_um=hi*SCALE,
        CCR=t['CCR_percent'] if t else '')
def main():
    check()
    geo={i['Profile']:i for i in read(base/'geometry_centre_v2/geometry.csv') if i['status']=='valid'}
    widths=read(base/'width_lc_centre_v2/results.csv')
    traj={i['Profile']:i for i in read(analysis/'trajectories.csv')}
    assert len(geo)==len(widths)==len(set(i['Profile'] for i in widths))==16010 and len(traj)==12570 and traj.keys()<=geo.keys()
    out.mkdir(exist_ok=True);rows=[]
    for j,w in enumerate(widths,1):
        k=w['Profile']
        try:rows.append(audit(geo[k],w,traj.get(k)))
        except Exception:print(k);raise
        if j%2000==0:print(j)
    save(out/'records.csv',rows)
    print('PASS',len(rows),'exceptions',sum(1-r['comparable'] for r in rows))
if __name__=='__main__':main()
