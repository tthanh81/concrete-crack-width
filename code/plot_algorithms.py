"""Recreate mathematical illustrations from verified traces, all angles in radians."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'Images/revision';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
C={'L':'#0072B2','LC':'#D55E00','exact':'#009E73'}

def finish(fig,name):
 fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)

def main():
 r=json.loads((ROOT/'results/verification/algorithm_results.json').read_text());p=np.array([.2,.3]);angles=np.linspace(0,2*math.pi,1000)
 tau=np.array([math.cos(r['alg1']['theta']),math.sin(r['alg1']['theta'])]);dot=p@tau;disc=math.sqrt(dot*dot+.87)
 ends=np.array([p+(-dot-disc)*tau,p+(-dot+disc)*tau])
 fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
 ax=axs[0];ax.plot(np.cos(angles),np.sin(angles),'k',lw=1);ax.plot(*ends.T,color=C['L'],lw=2,label='Dây do Alg1 trả về')
 ax.scatter(*p,color=C['LC'],zorder=5);ax.annotate('p=(0,2; 0,3)',p,xytext=(7,8),textcoords='offset points')
 ax.scatter(0,0,c='black',s=12);ax.annotate('O',(0,0),xytext=(-13,-15),textcoords='offset points')
 ax.set(aspect='equal',xlabel='$x_1$',ylabel='$x_2$',title='Miền đĩa tròn và hai điểm chạm biên');ax.legend(fontsize=8,loc='lower left')
 ax=axs[1];th=np.linspace(0,math.pi,1000);w=2*np.sqrt(.87+(.2*np.cos(th)+.3*np.sin(th))**2)
 ax.plot(th,w,c=C['L'],label='$W(p;\\tau(\\theta))$');ax.axhline(2*math.sqrt(.87),c=C['exact'],ls='--',label='$W(S;p)=2\\sqrt{0,87}$')
 ax.scatter([r['alg1']['theta']%math.pi],[r['alg1']['u']],c=C['LC'],zorder=5)
 ax.set(xlabel='$\\theta$ (radian)',ylabel='Độ dài',xticks=[0,math.pi/2,math.pi],xticklabels=['0','$\\pi/2$','$\\pi$'],title='Độ rộng theo hướng');ax.legend(fontsize=9)
 finish(fig,'alg1_disk')
 h=r['alg1']['history'];fig,axs=plt.subplots(2,2,figsize=(9,6),layout='constrained')
 for col,subset in enumerate([h,h[-60:]]):
  ks=[z['k'] for z in subset]
  axs[0,col].plot(ks,[z['ell'] for z in subset],label='Cận dưới',c=C['LC']);axs[0,col].plot(ks,[z['u'] for z in subset],label='Cận trên',c=C['L'])
  axs[0,col].axhline(2*math.sqrt(.87),c=C['exact'],ls='--',label='Nghiệm giải tích')
  axs[1,col].plot(ks,[z['gap'] for z in subset],c=C['L']);axs[1,col].axhline(.1,c=C['LC'],ls='--',label='$\\eta=0,1$')
  for row in [0,1]:axs[row,col].set(xlabel='Số lần chia $k$',ylabel='Độ rộng' if row==0 else 'Gap');axs[row,col].grid(alpha=.2);axs[row,col].legend(fontsize=8)
 axs[0,0].set_title('Toàn bộ 220 trạng thái');axs[0,1].set_title('60 trạng thái cuối')
 finish(fig,'alg1_convergence')
 # Reconstruct the first four complete arc partitions using the recorded selected arcs.
 active=[(0.,2*math.pi,0.,2.)];fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained')
 for k in range(5):
  sel=h[k];chosen=(sel['selected_left'],sel['selected_right'])
  for a,b,t,q in active:
   selected=abs(a-chosen[0])<1e-12 and abs(b-chosen[1])<1e-12
   ax.add_patch(Rectangle((a,4-k),b-a,.55,facecolor='#C8DBE5',edgecolor=C['LC'] if selected else '#657786',lw=2 if selected else .7))
   ax.plot(t,4-k+.275,'o',c=C['L'],ms=3)
  if k<4:
   parent=next(z for z in active if abs(z[0]-chosen[0])<1e-12 and abs(z[1]-chosen[1])<1e-12);active.remove(parent)
   a,b,t,q=parent;delta=2*math.asin(q/4);n=max(2,math.ceil((b-a)/(2*delta)-1e-12));step=(b-a)/n
   for j in range(n):
    x=a+j*step;y=b if j==n-1 else a+(j+1)*step;t=(x+y)/2 if k==0 else x+delta
    rad=max(2*abs(math.sin((t-x)/2)),2*abs(math.sin((y-t)/2)));active.append((x,y,t,rad))
 ax.set(xlim=(0,2*math.pi),ylim=(-.2,4.8),yticks=[4-i+.275 for i in range(5)],yticklabels=[f'$k={i}$' for i in range(5)],
  xticks=[0,math.pi/3,2*math.pi/3,math.pi,4*math.pi/3,5*math.pi/3,2*math.pi],
  xticklabels=['0','$\\pi/3$','$2\\pi/3$','$\\pi$','$4\\pi/3$','$5\\pi/3$','$2\\pi$'],xlabel='Góc hướng (radian)',
  title='Chấm: hướng đại diện; viền cam: vùng được chọn chia tiếp')
 finish(fig,'alg1_partition')
 f=lambda t:2*np.sqrt(.91-(-.4+.6*np.asarray(t))**2)
 fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained');ax=axs[0]
 ax.plot(np.cos(angles),np.sin(angles),'k',lw=1);ax.plot([-.4,.2],[.3,.3],c=C['LC'],lw=3,label='$G$')
 for name,t,offset in [('a',0,(-18,-18)),('b',1,(7,-18)),('$p_0$',.5,(-20,12)),('$p^*$',2/3,(4,12))]:
  p=np.array([-.4+.6*t,.3]);ax.scatter(*p,s=22,c=C['L']);ax.annotate(name,p,xytext=offset,textcoords='offset points')
 ax.set(aspect='equal',xlabel='$x_1$',ylabel='$x_2$',title='Cùng miền đĩa tròn, tập khảo sát là đoạn thẳng');ax.legend()
 ax=axs[1];tt=np.linspace(0,1,500);ax.plot(tt,f(tt),c=C['exact'],label='$f(t)$')
 points=r['LC']['points'];ts=np.array(sorted(map(float,points)));ax.scatter(ts,f(ts),c=C['LC'],label='Điểm LC đã tính',zorder=5)
 ax.axvline(2/3,c='0.4',ls='--');ax.set(xlabel='$t$',ylabel='$f(t)$',title='$t^*=2/3$, $M=2\\sqrt{0,91}$');ax.legend(fontsize=8)
 finish(fig,'alg2_disk')
 # Affine bounds for the first LC partition, without inserting exact values into them.
 first=r['LC']['history'][0];I=first['intervals'][-1];x,y=I['x'],I['y'];t=np.linspace(x,y,500)
 fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
 ax=axs[0];ax.plot(tt,f(tt),c=C['exact'],lw=2,label='$f$ (đối chứng)')
 # The C3 extrapolation starts at x and uses the external point z=0.
 for m,c,name in I['lines']:
  if name=='C3':ax.plot(t,m*(t-x)+c,'--',c=C['LC'],label='$C_3$: ngoại suy từ $z<x$')
 pts=r['LC']['points'];lo=np.array([pts[str(0.)]['ell'],pts[str(x)]['ell']]);hi=np.array([pts[str(0.)]['u'],pts[str(x)]['u']])
 ax.errorbar([0,x],(lo+hi)/2,yerr=(hi-lo)/2,fmt='o',c=C['L'],capsize=3,label='Cặp cận tại điểm')
 ax.axvspan(x,y,color='0.9',zorder=-1)
 ax.set_xticks([0,x,y],['$z=0$','$x=1/2$','$y=1$'])
 ax.set(xlabel='$t$',ylabel='Giá trị',title='Cận ngoài khoảng dùng $u_x-\\ell_z$');ax.legend(fontsize=8)
 ax=axs[1];values=[]
 for m,c,name in I['lines']:
  val=m*(t-x)+c;values.append(val);ax.plot(t,val,lw=1,label=name)
 envelope=np.min(values,axis=0);ax.plot(t,envelope,c='black',lw=2.5,label='$H_I=\\min C$');ax.plot(t,f(t),'--',c=C['exact'],label='$f$')
 ax.scatter([I['argmax']],[I['U']],c=C['LC'],zorder=8)
 ax.set(xlabel='$t$',ylabel='Giá trị',ylim=(1.7,2.5),title='$U_I=\\max H_I$');ax.legend(ncol=2,fontsize=8)
 finish(fig,'alg2_bounds')
 fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
 for mode in ['L','LC']:
  h=r[mode]['history'];n=[v['n'] for v in h]
  axs[0].plot(n,[v['L'] for v in h],c=C[mode],label=mode+' — cận dưới')
  axs[0].plot(n,[v['U'] for v in h],c=C[mode],ls='--',label=mode+' — cận trên')
  axs[1].plot(n,[v['gap'] for v in h],marker='o',ms=3,c=C[mode],label=mode)
 axs[0].axhline(2*math.sqrt(.91),c=C['exact'],ls=':',label='Nghiệm giải tích');axs[1].axhline(.02,c='0.3',ls='--',label='$\\varepsilon=0,02$')
 for ax in axs:ax.set(xlabel='Số lần gọi Alg1');ax.grid(alpha=.2);ax.legend(fontsize=8)
 axs[0].set(ylabel='Độ rộng',title='Cận toàn cục, $B=2$');axs[1].set(ylabel='Gap',yscale='log',title='Điều kiện dừng')
 finish(fig,'alg2_convergence')
 fig,axs=plt.subplots(1,3,figsize=(10,3),sharey=True,layout='constrained')
 for ax,h in zip(axs,r['LC']['history'][:3]):
  ax.plot(tt,f(tt),c=C['exact'],label='$f$')
  for interval in h['intervals']:
   t=np.linspace(interval['x'],interval['y'],100);env=np.min([m*(t-interval['x'])+c for m,c,n in interval['lines']],axis=0)
   ax.plot(t,env,c=C['L']);ax.axvline(interval['x'],c='0.8',lw=.7)
  ax.axvspan(h['selected_x'],h['selected_y'],color=C['LC'],alpha=.15)
  ax.set(xlabel='$t$',title=f"{h['n']} điểm; khoảng tô được chia tiếp",ylim=(1.65,2.05))
 axs[0].set_ylabel('Giá trị');finish(fig,'alg2_partitions')
 print('Created',7,'mathematical figures in',OUT)

if __name__=='__main__':main()
