"""Historical radial example: convex-domain Lipschitz formula is invalid here."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
rho=lambda t:1+.2*np.cos(10*np.asarray(t))
w=lambda t:2+.4*np.cos(10*np.asarray(t))
theta=math.pi/20;step=1e-6
actual=float(abs(w(theta+step)-w(theta)));claimed=3.6*2*math.sin(step/2)
mid_radius=.99*math.cos(math.pi/20)
assert actual>claimed and mid_radius>.8
result=dict(r=.8,R=1.2,convex_formula=3.6,theta=theta,step=step,width_difference=actual,
 claimed_bound=claimed,ratio=actual/(2*math.sin(step/2)),nonconvex_midpoint_radius=mid_radius,
 boundary_radius_at_midpoint=.8,result='formula not valid without convexity')
(ROOT/'results/verification/nonconvex_limit.json').write_text(json.dumps(result,indent=2))
t=np.linspace(0,2*math.pi,2500);fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
axs[0].fill(rho(t)*np.cos(t),rho(t)*np.sin(t),facecolor='#DCEAF1',edgecolor='#0072B2');axs[0].plot(0,0,'ko',ms=3)
angles=np.array([math.pi/10-math.pi/20,math.pi/10+math.pi/20]);pts=.99*np.column_stack([np.cos(angles),np.sin(angles)])
axs[0].plot(*pts.T,'o-',c='#D55E00');axs[0].scatter(*(pts.mean(axis=0)),c='#D55E00',s=15)
axs[0].set(aspect='equal',xlabel='$x_1$',ylabel='$x_2$',title='Miền hình sao không lồi')
t=np.linspace(0,math.pi,2000);axs[1].plot(t,w(t),c='#0072B2');axs[1].axvline(theta,c='#D55E00',ls='--')
axs[1].set(xlabel='$\theta$ (radian)',ylabel='$W(0;\tau(\theta))$',title='Đạo hàm theo góc có trị tuyệt đối lớn nhất 4')
fig.savefig(ROOT/'Images/revision/nonconvex_limit.png',dpi=280,bbox_inches='tight');plt.close(fig)
print(json.dumps(result,indent=2))
