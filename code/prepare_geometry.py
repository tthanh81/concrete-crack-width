"""Personal pipeline: masks -> Q -> Gridline intersection -> p0 -> fixed S -> G.

Reuses the notebook's reflex-vertex shrinker for polygons without holes.
Hole cases use the same cuts through nearest domain-reflex vertices with GEOS.
No skeleton, convex hull replacement, or outcome-based component selection.
"""
from pathlib import Path
import argparse,json,time,hashlib,re,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from shapely.geometry import Polygon,Point,LineString
from shapely.ops import unary_union
from shapely.geometry.polygon import orient
from width_algorithms import ConvexPolygon
from geometry_notebook import shrink_polygon_around_point,identify_reflex_vertices,select_closest_reflex_vertex

ROOT=Path(__file__).resolve().parents[1]
AREA_EPS=1e-9;DIST_EPS=1e-7

def parts(g,kind):
    if g.is_empty:return []
    if g.geom_type==kind:return [g]
    if hasattr(g,'geoms'):return [p for x in g.geoms for p in parts(x,kind)]
    return []

def cut_domain(Q,p0):
    """Keep the component containing p0 at every half-plane cut."""
    if len(Q.interiors)==0:
        r=shrink_polygon_around_point(np.asarray(Q.exterior.coords)[:-1],p0)
        return Polygon(r['convex_polygon_xy']),r['cut_count']
    current=orient(Q,sign=1.);count=0
    for _ in range(5000):
        candidates=[]
        for ring in [current.exterior,*current.interiors]:
            v=np.asarray(ring.coords)[:-1]
            ids=identify_reflex_vertices(v)
            candidates.extend(v[ids])
        if not candidates:return current,count
        v=min(candidates,key=lambda v:(np.linalg.norm(v-p0),v[0],v[1]))
        n=p0-v;n=n/np.linalg.norm(n);t=np.array([n[1],-n[0]])
        # Rectangle spans the complete bounding box in both retained directions.
        coords=np.asarray(current.exterior.coords)
        M=4*max(1.,float(np.max(np.linalg.norm(coords-v,axis=1))))
        hp=Polygon([v-M*t,v+M*t,v+M*t+M*n,v-M*t+M*n])
        sub=current.intersection(hp)
        containing=[q for q in parts(sub,'Polygon') if q.contains(Point(p0))]
        if len(containing)!=1:raise ValueError('cut lost p0')
        nxt=orient(containing[0],sign=1.)
        if current.symmetric_difference(nxt).area<=AREA_EPS:
            raise ValueError('cut made no progress')
        current=nxt;count+=1
    raise ValueError('cut budget')

def prepare(record,trim=.1):
    start=time.perf_counter()
    A=np.asarray(record['A_loc'],float);B=np.asarray(record['B_loc'],float)
    centre=np.asarray(record['p_grid_loc'],float);line=LineString([A,B])
    meta=dict(component_count=0,segment_count=0,invalid_masks=0,raw_holes=0)
    if line.length<=DIST_EPS:return dict(status='gridline_degenerate',**meta),None
    polys=[]
    for outer,holes in zip(record['masks_xy'],record.get('masks_holes',[[] for _ in record['masks_xy']])):
        meta['raw_holes']+=len(holes)
        q=Polygon(outer,holes)
        if not q.is_valid or q.area<=AREA_EPS:
            meta['invalid_masks']+=1;continue
        polys.append(q)
    if not polys:return dict(status='no_valid_mask',**meta),None
    merged=unary_union(polys);comps=parts(merged,'Polygon');meta['component_count']=len(comps)
    choices=[];point_hits=0
    for j,Q in enumerate(comps):
        cut=Q.intersection(line);point_hits+=len(parts(cut,'Point'))
        for seg in parts(cut,'LineString'):
            if seg.length>DIST_EPS:
                p=seg.interpolate(.5,normalized=True)
                if Q.contains(p):choices.append((p.distance(Point(centre)),-seg.length,j,seg,Q,p))
    meta['segment_count']=len(choices)
    if not choices:return dict(status='point_intersection' if point_hits else 'no_intersection',**meta),None
    _,_,j,segment,Q,mid=min(choices,key=lambda z:z[:3]);p0=np.array(mid.coords[0])
    try:
        S,cuts=cut_domain(Q,p0)
        if not S.is_valid or S.area<=AREA_EPS:raise ValueError('invalid S')
        if len(S.interiors):raise ValueError('S has holes')
        vertices=np.asarray(orient(S,1.).exterior.coords)[:-1]
        keep=np.linalg.norm(np.roll(vertices,-1,axis=0)-vertices,axis=1)>1e-9
        vertices=vertices[keep]
        S=Polygon(vertices)
        model=ConvexPolygon(vertices)
        outside=float(S.difference(Q).area)
        if outside>max(AREA_EPS,1e-10*S.area):raise ValueError('S not subset Q')
        if not S.contains(mid):raise ValueError('p0 not inside S')
        selected=[s for s in parts(S.intersection(line),'LineString') if s.distance(mid)<DIST_EPS and s.length>DIST_EPS]
        if len(selected)!=1:raise ValueError('ambiguous S intersection')
        full=selected[0];c,d=np.array(full.coords[0]),np.array(full.coords[-1])
        # Orient endpoints with the original directed Gridline.
        if np.dot(d-c,B-A)<0:c,d=d,c
        a=(1-trim)*c+trim*d;b=trim*c+(1-trim)*d
        constants=model.segment_data(a,b)
        if constants['r_G']<=DIST_EPS:raise ValueError('G too near boundary')
        if model.D<=DIST_EPS:raise ValueError('degenerate diameter')
        info=dict(status='valid',p0=p0.tolist(),a=a.tolist(),b=b.tolist(),cuts=cuts,
            Q_area=Q.area,S_area=S.area,Q_holes=len(Q.interiors),outside_area=outside,
            segment_length=segment.length,S_segment_length=full.length,
            retained_ratio=full.length/segment.length,trim=trim,geometry_seconds=time.perf_counter()-start,
            **constants,**meta)
        geom=dict(Q_outer=np.asarray(Q.exterior.coords),Q_holes=[np.asarray(h.coords) for h in Q.interiors],
            S=vertices,a=a,b=b,p0=p0,A=A,B_line=B,source_segment=np.asarray(segment.coords))
        return info,geom
    except Exception as exc:
        return dict(status='geometry_error',reason=f'{type(exc).__name__}: {exc}',geometry_seconds=time.perf_counter()-start,**meta),None

def prepare_task(task):
    record,trim=task
    return prepare(record,trim)

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--masks',required=True,type=Path);pa.add_argument('--csv',required=True,type=Path)
    pa.add_argument('--out',type=Path,default=ROOT/'results/geometry');pa.add_argument('--trim',type=float,default=.1)
    pa.add_argument('--workers',type=int,default=1)
    args=pa.parse_args()
    if not 0<args.trim<.5:raise ValueError('trim must lie in (0,.5)')
    args.out.mkdir(parents=True,exist_ok=True)
    csv=pd.read_csv(args.csv,usecols=['Series','Image','Gridline','Stage','MANwidth','No','Profile'],dtype={'Gridline':str})
    if csv.duplicated(['Series','Gridline','Stage']).any():raise ValueError('ambiguous CSV key')
    lookup=csv.set_index(['Series','Gridline','Stage']);rows=[];geometries=[];manifest=[];start=time.perf_counter()
    if (args.out/'geometry.csv').exists():
        rows=pd.read_csv(args.out/'geometry.csv',dtype={'Gridline':str}).to_dict('records')
        geometries=list(np.load(args.out/'geometry.npz',allow_pickle=True)['data'])
    completed={r['source_mask'] for r in rows}
    pool=ProcessPoolExecutor(max_workers=args.workers) if args.workers>1 else None
    for file in sorted(args.masks.glob('mask_*.npz')):
        z=np.load(file,allow_pickle=True)
        tag=str(z['model_name'].item());conf=float(z['conf_threshold']);level=float(z['logodds_level'])
        if not tag.endswith('best.pt#logodds_0.0') or abs(conf-.25)>1e-6 or level!=0:raise ValueError('mask metadata mismatch')
        manifest.append(dict(name=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),model=tag,conf=conf,level=level))
        if file.name in completed:
            if sum(r['source_mask']==file.name for r in rows)!=len(z['data']):raise ValueError('incomplete source checkpoint')
            continue
        records=z['data'];tasks=((r,args.trim) for r in records)
        answers=pool.map(prepare_task,tasks,chunksize=8) if pool else map(prepare_task,tasks)
        for record,(info,geom) in zip(records,answers):
            key=(record['series'],str(record['roi_id']),int(record['stage']))
            if key not in lookup.index:raise ValueError('unmatched key '+str(key))
            ref=lookup.loc[key];Image_TIFF=int(re.search(r'_Image(\d+)$',record['tif_name']).group(1))
            ident=dict(Series=key[0],Gridline=key[1],Stage=key[2],Image_TIFF=Image_TIFF,Image=int(ref.Image),
                MANwidth=float(ref.MANwidth),No=int(ref.No),Profile=ref.Profile,tif_name=record['tif_name'],source_mask=file.name)
            row=dict(record_id=len(rows),**ident,**info);rows.append(row)
            if geom is not None:geometries.append(dict(record_id=row['record_id'],**geom))
        # Checkpoint after each source file. Write to temporary names then replace.
        pd.DataFrame(rows).to_csv(args.out/'geometry.csv.tmp',index=False,encoding='utf-8-sig')
        (args.out/'geometry.csv.tmp').replace(args.out/'geometry.csv')
        tmp=args.out/'geometry.tmp.npz';np.savez_compressed(tmp,data=np.array(geometries,dtype=object));tmp.replace(args.out/'geometry.npz')
        print(file.name,len(rows),len(geometries),round(time.perf_counter()-start,1),flush=True)
    if pool:pool.shutdown()
    # Retry numerical edge-cleaning failures from earlier checkpoints only.
    errors=[r for r in rows if r['status']=='geometry_error']
    for filename in sorted({r['source_mask'] for r in errors}):
        data=np.load(args.masks/filename,allow_pickle=True)['data']
        rec_lookup={(str(r['roi_id']),int(r['stage'])):r for r in data}
        for old in [r for r in errors if r['source_mask']==filename]:
            info,g=prepare(rec_lookup[(str(old['Gridline']),int(old['Stage']))],args.trim)
            idx=int(old['record_id']);old.update(info)
            if g is not None:geometries.append(dict(record_id=idx,**g))
    pd.DataFrame(rows).to_csv(args.out/'geometry.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(args.out/'geometry.npz',data=np.array(geometries,dtype=object))
    d=pd.DataFrame(rows)
    assert not d.duplicated(['Series','Gridline','Stage']).any() and len(d)==len(csv)
    mapping=d.groupby(['Series','Image_TIFF','Image']).size().rename('records').reset_index()
    assert mapping.groupby(['Series','Image_TIFF']).Image.nunique().max()==1
    assert mapping.groupby(['Series','Image']).Image_TIFF.nunique().max()==1
    mapping.to_csv(args.out/'image_mapping.csv',index=False)
    summary=dict(rows=len(d),valid=int((d.status=='valid').sum()),statuses=d.status.value_counts().to_dict(),
        seconds=time.perf_counter()-start,trim=args.trim,unit='pixel',mask_files=manifest,
        csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest())
    (args.out/'geometry_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='mask_files'},indent=2))

if __name__=='__main__':main()
