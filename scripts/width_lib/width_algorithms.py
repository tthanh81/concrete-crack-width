"""Alg1 and one Alg2 with optional concavity bounds. Angles: radians.

Ordinary binary64 arithmetic, not an interval-arithmetic certificate.
Geometry is immutable during each solve; the oracle never uses a known optimum.
"""
from __future__ import annotations
from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import combinations
from math import sin,cos,asin,ceil,pi,hypot,sqrt,isfinite
from time import perf_counter
import numpy as np


class Disk:
    def __init__(self,radius=1.):
        if not radius>0: raise ValueError('radius must be positive')
        self.radius=radius

    def point_data(self,p):
        norm=hypot(*p);r=self.radius-norm
        if r<=0: raise ValueError('p outside int(S)')
        R=self.radius+norm
        def chord(theta):
            dot=p[0]*cos(theta)+p[1]*sin(theta)
            return 2*sqrt(self.radius**2-(p[0]**2+p[1]**2)+dot**2)
        return r,R,chord


class ConvexPolygon:
    """S={x: n_i dot x >= b_i}, inward unit normals, CCW vertices."""
    def __init__(self,vertices):
        v=np.asarray(vertices,dtype=float)
        if v.ndim!=2 or v.shape[1]!=2 or len(v)<3 or not np.isfinite(v).all():
            raise ValueError('invalid vertices')
        if np.linalg.norm(v[0]-v[-1])<1e-12:v=v[:-1]
        e=np.roll(v,-1,axis=0)-v
        if np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1))<0:
            v=v[::-1];e=np.roll(v,-1,axis=0)-v
        lengths=np.linalg.norm(e,axis=1)
        if np.min(lengths)<=1e-12:raise ValueError('zero edge')
        n=np.column_stack((-e[:,1],e[:,0]))/lengths[:,None]
        b=np.sum(n*v,axis=1)
        if np.min(v@n.T-b)<-1e-7:raise ValueError('nonconvex halfspaces')
        self.vertices=v;self.normals=n;self.offsets=b
        self.D=float(np.max(np.linalg.norm(v[:,None,:]-v[None,:,:],axis=2)))

    def point_data(self,p):
        p=np.asarray(p,dtype=float);slack=self.normals@p-self.offsets
        r=float(np.min(slack));R=float(np.max(np.linalg.norm(self.vertices-p,axis=1)))
        if r<=0:raise ValueError('p outside int(S)')
        rows=tuple((float(n[0]),float(n[1]),float(h)) for n,h in zip(self.normals,slack))
        def chord(theta):
            ux,uy=cos(theta),sin(theta);pos=neg=float('inf')
            for nx,ny,h in rows:
                d=nx*ux+ny*uy
                if d<0:pos=min(pos,h/-d)
                elif d>0:neg=min(neg,h/d)
            return pos+neg
        return r,R,chord

    def segment_data(self,a,b):
        a=np.asarray(a,float);b=np.asarray(b,float)
        r=float(np.min(np.minimum(self.normals@a-self.offsets,self.normals@b-self.offsets)))
        V=float(np.linalg.norm(b-a))
        if r<=0:raise ValueError('G not inside int(S)')
        # Valid globally: width in any fixed direction <= full projection range.
        # Edge-normal strip widths give a tighter B than the diameter.
        proj=self.vertices@self.normals.T
        B=float(np.min(np.max(proj,axis=0)-np.min(proj,axis=0)))
        return dict(D=self.D,V=V,r_G=r,Lf=self.D*V/r,B=B)


@dataclass(frozen=True)
class Arc:
    left:float
    right:float
    theta:float
    radius:float
    u:float
    depth:int


def point_width(S,p,eta,*,partition='radius',max_splits=200000,trace=False,backend='python'):
    """PointWidth(S,p,eta): returns ell <= W(S;p) <= u, gap and status.

    radius: full circle, halve Euclidean chord radius (original disk example).
    angle: exploit W(u)=W(-u), cover [0,pi], bisect arc angles; use actual radius.
    """
    if not isfinite(eta) or eta<=0:raise ValueError('eta must be finite and positive')
    if partition not in ('radius','angle'):raise ValueError('unknown partition')
    start=perf_counter();r,R,chord=S.point_data(p);lip=2*R**2/r
    if backend=='numba':
        if partition!='angle' or not isinstance(S,ConvexPolygon) or trace:
            raise ValueError('numba requires polygon/angle without inner trace')
        from point_width_numba import solve_point
        ell,u,theta,calls,splits,status=solve_point(S.normals,S.normals@np.asarray(p)-S.offsets,lip,eta,max_splits)
        return dict(ell=ell,u=u,gap=u-ell,theta=theta,p=list(map(float,p)),r=r,R=R,L_dir=lip,
            calls=calls,splits=splits,status=['converged','budget','resolution'][status],
            seconds=perf_counter()-start,history=[],first=[])
    if backend!='python':raise ValueError('unknown backend')
    lower=[];upper=[];active=set();uid=0;history=[];first=[];splits=0
    def add(a,b,t,rad,depth):
        nonlocal uid
        u=chord(t)
        if not isfinite(u) or u<=0:raise ArithmeticError('invalid chord')
        arc=Arc(a,b,t,rad,u,depth)
        order=uid if partition=='radius' else a
        heappush(lower,(u-lip*rad,order,uid,arc));heappush(upper,(u,order,uid,arc))
        active.add(uid);uid+=1
        if trace and splits<2:first.append(vars(arc))
    if partition=='radius':add(0.,2*pi,0.,2.,0)
    else:
        for a in (0.,pi/2):add(a,a+pi/2,a+pi/4,2*sin(pi/8),0)
    status='budget'
    while True:
        while lower[0][2] not in active:heappop(lower)
        while upper[0][2] not in active:heappop(upper)
        ell=lower[0][0];u=upper[0][0];best=upper[0][3];parent=lower[0][3]
        # W >= 0. Preserve the original raw disk trace in radius mode.
        if partition=='angle':ell=max(0.,ell)
        if trace:history.append(dict(k=splits,ell=ell,u=u,gap=u-ell,theta=best.theta,
            selected_left=parent.left,selected_right=parent.right,radius=parent.radius,calls=uid))
        if u-ell<=eta:status='converged';break
        if splits>=max_splits:break
        if parent.right-parent.left<1e-14:status='resolution';break
        _,_,serial,parent=heappop(lower);active.remove(serial)
        if partition=='radius':
            delta=2*asin(parent.radius/4)
            count=max(2,ceil((parent.right-parent.left)/(2*delta)-1e-12))
            step=(parent.right-parent.left)/count
            children=[]
            for j in range(count):
                a=parent.left+j*step;b=parent.right if j==count-1 else parent.left+(j+1)*step
                t=(a+b)/2 if parent.depth==0 else a+delta
                children.append((a,b,t))
        else:
            mid=(parent.left+parent.right)/2
            children=[(parent.left,mid,(parent.left+mid)/2),(mid,parent.right,(mid+parent.right)/2)]
        for a,b,t in children:
            rad=max(2*abs(sin((t-a)/2)),2*abs(sin((b-t)/2)))
            add(a,b,t,rad,parent.depth+1)
        splits+=1
    return dict(ell=ell,u=u,gap=u-ell,theta=best.theta,p=list(map(float,p)),r=r,R=R,L_dir=lip,
        calls=uid,splits=splits,status=status,seconds=perf_counter()-start,history=history,first=first)


def upper_envelope(points,x,y,Lf,B,concavity,neighbors=None):
    """Maximum of minimum of affine upper bounds, in local coordinate s=t-x."""
    h=y-x;ux=points[x]['u'];uy=points[y]['u']
    lines=[(0.,B,'B'),(Lf,ux,'C1'),(-Lf,uy+Lf*h,'C2')]
    if neighbors is None:
        ts=sorted(points);i=ts.index(x)
        neighbors=(ts[i-1] if i>0 else None,ts[i+2] if i+2<len(ts) else None)
    z,w=neighbors
    if concavity and z is not None:
        m=(ux-points[z]['ell'])/(x-z);lines.append((m,ux,'C3'))
    if concavity and w is not None:
        q=(uy-points[w]['ell'])/(w-y);lines.append((-q,uy+q*h,'C4'))
    candidates=[0.,h]
    for (a,b,_),(c,d,_) in combinations(lines,2):
        # Do not discard unequal slopes merely because they are close.
        den=a-c
        if den!=0:
            s=(d-b)/den
            if isfinite(s) and 0<=s<=h:candidates.append(s)
    U,s=max((min(a*s+b for a,b,_ in lines),s) for s in candidates)
    return U,dict(x=x,y=y,U=U,argmax=x+s,lines=lines)


def algorithm2(S,a,b,*,epsilon,eta,Lf,B,concavity=False,t0=.5,max_calls=1000,
               point_max_splits=200000,partition='angle',trace=True,point_backend='python'):
    """One algorithm, two settings L/LC. LC requires an affine G in convex S.

    width_mid=(L+U)/2 estimates the optimum; u_best is a directional width at p_best.
    A failed point solve stops the outer solve with status point_budget/resolution.
    """
    if not (isfinite(epsilon) and 0<eta<epsilon):raise ValueError('require 0<eta<epsilon')
    if not (0<=t0<=1 and isfinite(Lf) and Lf>=0 and isfinite(B) and B>0):raise ValueError('bad constants')
    if max_calls<1:raise ValueError('empty budget')
    a=np.asarray(a,float);b=np.asarray(b,float);points={};history=[];splits=0;start=perf_counter()
    def evaluate(t):
        r=point_width(S,a+t*(b-a),eta,partition=partition,max_splits=point_max_splits,backend=point_backend)
        points[t]=r;return r['status']=='converged'
    ok=evaluate(float(t0));U=B;intervals=[];status='budget';bound_cache={}
    while True:
        best=max(points,key=lambda t:(points[t]['ell'],-t));L=points[best]['ell']
        if L>U+1e-7:status='invalid_bounds';break
        if not ok:status='point_'+points[next(reversed(points))]['status'];break
        if U-L<=epsilon:status='converged';break
        if np.linalg.norm(a-b)==0 or Lf==0:
            U=min(B,points[best]['u']);status='converged' if U-L<=epsilon else 'constant_inconsistent';break
        absent=[t for t in (0.,1.) if t not in points]
        if absent:
            if len(points)>=max_calls:break
            ok=evaluate(absent[0]);continue
        ts=sorted(points);intervals=[]
        for i,(x,y) in enumerate(zip(ts,ts[1:])):
            neighbors=(ts[i-1] if i>0 else None,ts[i+2] if i+2<len(ts) else None) if concavity else (None,None)
            key=(x,y,*neighbors)
            if key not in bound_cache:
                _,info=upper_envelope(points,x,y,Lf,B,concavity,neighbors=neighbors)
                bound_cache[key]=info
            intervals.append(bound_cache[key])
        chosen=max(intervals,key=lambda q:(q['U'],q['y']-q['x'],-q['x']));U=chosen['U']
        if trace:history.append(dict(n=len(points),splits=splits,L=L,U=U,gap=U-L,t_best=best,
            selected_x=chosen['x'],selected_y=chosen['y'],intervals=intervals))
        if U-L<=epsilon:status='converged';break
        if len(points)>=max_calls:break
        mid=(chosen['x']+chosen['y'])/2
        if mid in points:status='resolution';break
        ok=evaluate(mid);splits+=1
    best=max(points,key=lambda t:(points[t]['ell'],-t));L=points[best]['ell'];r=points[best]
    return dict(L=L,U=U,gap=U-L,width_mid=(L+U)/2,t_best=best,p_best=r['p'],ell_best=r['ell'],
        u_best=r['u'],theta_best=r['theta'],n_calls=len(points),splits=splits,
        chord_calls=sum(q['calls'] for q in points.values()),point_splits=sum(q['splits'] for q in points.values()),
        seconds=perf_counter()-start,status=status,configuration='LC' if concavity else 'L',
        epsilon=epsilon,eta=eta,Lf=Lf,B=B,history=history,points=points)
