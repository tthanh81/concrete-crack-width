"""Original geometric preparation functions; source results are never loaded."""
import time
import numpy as np
from shapely.geometry import Polygon,Point,LineString
from shapely.ops import unary_union
from shapely.geometry.polygon import orient
from width_algorithms import ConvexPolygon
from geometry_notebook import shrink_polygon_around_point,identify_reflex_vertices,select_closest_reflex_vertex
AREA_EPS=1e-9
DIST_EPS=1e-7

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
    anchored=[z for z in choices if z[4].contains(Point(centre)) and z[3].distance(Point(centre))<=DIST_EPS]
    if len(anchored)>1:raise ValueError('ambiguous centre-containing intersection')
    selected=anchored if anchored else choices
    _,_,j,segment,Q,mid=min(selected,key=lambda z:z[:3]);p0=np.array(mid.coords[0])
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
