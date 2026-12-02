"""Figures from fixed, reproducibly selected real patches and their stored masks."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from shapely.geometry import Polygon,Point
from width_algorithms import ConvexPolygon,algorithm2
from geometry_notebook import (ensure_ccw_orientation,sanitize_polygon_boundary,identify_reflex_vertices,
 select_closest_reflex_vertex,clip_polygon_with_halfplane,compute_point_to_segments_distance)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'Images/revision'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})

def endpoints(S,p,theta):
 p=np.asarray(p,float);u=np.array([math.cos(theta),math.sin(theta)])
 h=S.normals@p-S.offsets;dot=S.normals@u
 pos=min(h[dot<0]/(-dot[dot<0]));neg=min(h[dot>0]/dot[dot>0])
 return p-neg*u,p+pos*u

def drawQ(ax,g):
 q=g['Q_outer'];ax.plot(q[:,0],q[:,1],color='#0072B2',lw=1)
 for h in g['Q_holes']:ax.fill(h[:,0],h[:,1],facecolor='white',edgecolor='#0072B2',lw=.8)

def main():
 OUT.mkdir(exist_ok=True);samples=np.load(ROOT/'results/illustration_inputs/samples.npz',allow_pickle=True)['data']
 first=[s for s in samples if s['mask_record']['stage']==1 and s['geometry'] is not None]
 heights=[]
 for s in first:
  xmin,ymin,xmax,ymax=Polygon(s['geometry']['Q_outer']).bounds
  pad=max(12,.08*max(xmax-xmin,ymax-ymin))
  heights.append((min(640,ymax+pad)-max(0,ymin-pad))/(min(640,xmax+pad)-max(0,xmin-pad)))
 fig,axs=plt.subplots(len(first),3,figsize=(9,3*sum(heights)+.9),layout='constrained',gridspec_kw={'height_ratios':heights});answers=[]
 for i,s in enumerate(first):
  g=s['geometry'];info=s['info'];rec=s['mask_record'];S=ConvexPolygon(g['S'])
  ans=algorithm2(S,g['a'],g['b'],epsilon=.25,eta=.1,Lf=info['Lf'],B=info['B'],concavity=True,point_backend='numba')
  answers.append(dict(tif_name=rec['tif_name'],roi_id=rec['roi_id'],stage=1,**ans))
  q=Polygon(g['Q_outer'],g['Q_holes']);xmin,ymin,xmax,ymax=q.bounds
  pad=max(12,.08*max(xmax-xmin,ymax-ymin));bounds=[max(0,xmin-pad),min(640,xmax+pad),min(640,ymax+pad),max(0,ymin-pad)]
  for j,ax in enumerate(axs[i]):
   ax.imshow(s['patch']);ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:]);ax.set_xticks([]);ax.set_yticks([])
   if j==0:
    A=g['A'];B=g['B_line'];ax.plot([A[0],B[0]],[A[1],B[1]],'--',color='#F0E442',lw=1.4);drawQ(ax,g)
   elif j==1:
    drawQ(ax,g);v=g['S'];ax.fill(v[:,0],v[:,1],color='#009E73',alpha=.3);ax.plot(*g['p0'],'ko',ms=4)
   else:
    v=g['S'];ax.fill(v[:,0],v[:,1],color='#009E73',alpha=.25);a,b=g['a'],g['b'];ax.plot([a[0],b[0]],[a[1],b[1]],c='#D55E00',lw=2)
    p=ans['p_best'];x,y=endpoints(S,p,ans['theta_best']);ax.plot([x[0],y[0]],[x[1],y[1]],c='#56B4E9',lw=2)
    ax.plot(*p,'o',c='#0072B2',ms=4)
   if i==0:ax.set_title(['Ảnh, vạch đo và Q','Q, miền lồi S và p₀','S, G và dây tại điểm tốt nhất'][j])
  axs[i,0].set_ylabel(rec['series'].replace('CMd_','')+'\nGridline '+rec['roi_id'],fontsize=9)
 fig.savefig(OUT/'real_geometry_four_series.png',dpi=300,bbox_inches='tight');plt.close(fig)
 (ROOT/'results/illustration_inputs/algorithm_results.json').write_text(json.dumps(answers,indent=2),encoding='utf-8')
 # Two Series per panel preserve legibility at report width.
 for part in range(2):
  selected=first[part*2:part*2+2];fig,axs=plt.subplots(len(selected),6,figsize=(12,3.8),layout='constrained',squeeze=False)
  for i,source in enumerate(selected):
   rec=source['mask_record'];group=[s for s in samples if s['mask_record']['tif_name']==rec['tif_name'] and s['mask_record']['roi_id']==rec['roi_id']]
   for ax,s in zip(axs[i],group):
    g=s['geometry'];info=s['info'];r=s['mask_record'];ax.imshow(s['patch'])
    for q in r['masks_xy']:ax.plot(np.r_[q[:,0],q[0,0]],np.r_[q[:,1],q[0,1]],c='#009E73',lw=.7)
    if g is not None:
     v=g['S'];ax.fill(v[:,0],v[:,1],color='#0072B2',alpha=.25);a,b=g['a'],g['b'];ax.plot([a[0],b[0]],[a[1],b[1]],c='#D55E00',lw=1.3)
    else:ax.text(.04,.95,info['status'],transform=ax.transAxes,va='top',color='white',fontsize=7,bbox=dict(fc='black',alpha=.6))
    ax.set(xlim=(160,480),ylim=(480,160),xticks=[],yticks=[]);ax.set_title(f"Ngày {[0,2,4,7,14,28][r['stage']-1]}")
   axs[i,0].set_ylabel(rec['series'].replace('CMd_','')+'\n'+rec['roi_id'])
  fig.savefig(OUT/f'real_six_stages_{part+1}.png',dpi=300,bbox_inches='tight');plt.close(fig)
 # Reproduce intermediate cuts for the first selected hole-free real Q.
 s=next(s for s in first if len(s['geometry']['Q_holes'])==0 and s['info']['cuts']>=3)
 g=s['geometry'];p=g['p0'];v,flags=ensure_ccw_orientation(g['Q_outer']);v,flags=sanitize_polygon_boundary(v,flags)
 states=[v.copy()];cuts=[];r0=compute_point_to_segments_distance(p,v,np.roll(v,-1,axis=0))
 while True:
  ids=identify_reflex_vertices(v)
  if not len(ids):break
  k=select_closest_reflex_vertex(v,ids,p);vertex=v[k].copy();cuts.append(vertex)
  v,flags=clip_polygon_with_halfplane(v,flags,vertex,p);v,flags=sanitize_polygon_boundary(v,flags);states.append(v.copy())
 assert Polygon(v).symmetric_difference(Polygon(g['S'])).area<1e-6
 idx=sorted(set([0,1,2,len(states)//2,len(states)-2,len(states)-1]))
 q=g['Q_outer'];xmin,ymin,xmax,ymax=Polygon(q).bounds
 ratio=(ymax-ymin+10)/(xmax-xmin+10)
 fig,axs=plt.subplots(2,3,figsize=(9,6*ratio+1.1),layout='constrained')
 for ax,k in zip(axs.flat,idx):
  ax.fill(q[:,0],q[:,1],color='0.9');z=states[k];ax.fill(z[:,0],z[:,1],color='#56B4E9',alpha=.6)
  ax.plot(*p,'ko',ms=3);ax.add_patch(Circle(p,r0,fill=False,ls='--',color='#009E73',lw=.8))
  if k<len(cuts):
   vertex=cuts[k];n=(p-vertex)/np.linalg.norm(p-vertex);t=np.array([n[1],-n[0]])*1000
   ax.plot([vertex[0]-t[0],vertex[0]+t[0]],[vertex[1]-t[1],vertex[1]+t[1]],'--',c='#D55E00',lw=1)
  ax.set(xlim=(xmin-5,xmax+5),ylim=(ymax+5,ymin-5),aspect='equal',title=f'Đã cắt {k} lần',xlabel='$x$ (px)',ylabel='$y$ (px)')
 for ax in list(axs.flat)[len(idx):]:ax.axis('off')
 fig.savefig(OUT/'real_cut_sequence.png',dpi=300,bbox_inches='tight');plt.close(fig)
 print('Created real geometry figures')

if __name__=='__main__':main()
