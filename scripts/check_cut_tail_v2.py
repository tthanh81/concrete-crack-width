from audit_cut_gain_v2 import *
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def independent(q,p,d):
    hits=[]
    for ring in [q.exterior,*q.interiors]:
        v=np.asarray(ring.coords);e=np.diff(v,axis=0);u=v[:-1]-p
        det=cross(d,e);ok=abs(det)>1e-12
        t=cross(u[ok],e[ok])/det[ok];r=cross(u[ok],d)/det[ok]
        hits.extend(t[(t>0)&(r>=-1e-10)&(r<=1+1e-10)])
        sel=(~ok)&(abs(cross(u,d))<1e-10)
        hits.extend(x for x in u[sel]@d if x>0)
    return min(hits)
v=sorted(read(out/'records.csv'),key=lambda r:-float(r['delta_um']))
w={r['Profile']:r for r in read(base/'width_lc_centre_v2/results.csv')}
data=[]
for i in list(range(100))+list(range(100,len(v),100)):
    row=v[i];r=w[row['Profile']]
    ans=json.loads(Path(r['result_json']).read_text())['attempt_results'][-1]['result']
    with np.load(r['geometry_npz']) as z:
        f=z['Q_holes_xy'];o=z['Q_holes_offsets']
        q=Polygon(z['Q_outer'],[f[x:y] for x,y in zip(o,o[1:])])
    p=np.array(ans['p_best']);th=ans['theta_best'];d=np.array([math.cos(th),math.sin(th)])
    a=independent(q,p,-d);b=independent(q,p,d)
    err=abs(a+b-float(row['cq_px']))
    assert err<1e-6
    ends=np.array([p-a*d,p+b*d])
    data.append(dict(rank=i+1,Profile=row['Profile'],delta_um=row['delta_um'],error_px=err,min_frame_margin_px=np.min(np.minimum(ends,639-ends)),angle_deg=math.degrees(th),cs_px=row['cs_px'],cq_px=row['cq_px']))
save(out/'tail_check.csv',data)
print(data[0],len(data),max(i['error_px'] for i in data),sum(i['min_frame_margin_px']<1 for i in data[:100]))
print('over100um',sum(float(i['delta_um'])>100 for i in v),'F',sum(float(i['delta_um'])>100 and i['complete']=='1' for i in v))
