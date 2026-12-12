"""Compiled equivalent of the Python angle-partition PointWidth; fastmath=False."""
import math,heapq
import numpy as np
from numba import njit

@njit(cache=True,fastmath=False)
def chord(normals,slack,theta):
    ct=math.cos(theta);st=math.sin(theta);pos=math.inf;neg=math.inf
    for j in range(len(slack)):
        dot=normals[j,0]*ct+normals[j,1]*st
        if dot<0:pos=min(pos,slack[j]/(-dot))
        elif dot>0:neg=min(neg,slack[j]/dot)
    return pos+neg

@njit(cache=True,fastmath=False)
def solve_point(normals,slack,lip,eta,max_splits):
    active=np.zeros(2+2*max_splits,dtype=np.bool_)
    lower=[(0.,0.,0,0.,0.,0.)];upper=[(0.,0.,0,0.)]
    lower.pop();upper.pop();uid=0
    for a in (0.,math.pi/2):
        b=a+math.pi/2;t=a+math.pi/4
        rad=2*math.sin(math.pi/8);u=chord(normals,slack,t)
        heapq.heappush(lower,(u-lip*rad,a,uid,b,t,0.))
        heapq.heappush(upper,(u,a,uid,t));active[uid]=True;uid+=1
    splits=0;status=1
    while True:
        while not active[lower[0][2]]:heapq.heappop(lower)
        while not active[upper[0][2]]:heapq.heappop(upper)
        ell=max(0.,lower[0][0]);u=upper[0][0];theta=upper[0][3]
        if u-ell<=eta:status=0;break
        if splits>=max_splits:break
        old,a,serial,b,t,unused=heapq.heappop(lower)
        if b-a<1e-14:status=2;break
        active[serial]=False;mid=(a+b)/2
        for x,y in ((a,mid),(mid,b)):
            ct=(x+y)/2
            rad=max(2*abs(math.sin((ct-x)/2)),2*abs(math.sin((y-ct)/2)))
            uchild=chord(normals,slack,ct)
            heapq.heappush(lower,(uchild-lip*rad,x,uid,y,ct,0.))
            heapq.heappush(upper,(uchild,x,uid,ct));active[uid]=True;uid+=1
        splits+=1
    return ell,u,theta,uid,splits,status
