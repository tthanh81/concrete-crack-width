from audit_cut_gain_v2 import *
from inspect_low_baselines import stage_data
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
o=out
v=[r for r in read(o/'records.csv') if r['complete']=='1']
v.sort(key=lambda r:float(r['delta_um']))
def by(p):return {r['Profile']:r for r in read(p)}
g=by(base/'geometry_centre_v2/geometry.csv');w=by(base/'width_lc_centre_v2/results.csv');t=by(analysis/'trajectories.csv')
fig,axes=plt.subplots(2,2,figsize=(10,9),layout='constrained')
for j,(lab,r) in enumerate([('Gần trung vị',v[len(v)//2]),('Lớn nhất',v[-1])]):
    k=r['Profile'];z=stage_data(t[k],g,w,True)[1]
    q=Polygon(z['Q_outer'],z['Q_holes']);p=z['p'];d=(z['e2']-z['e1'])/z['length']
    ends=np.array([p-hit(q,p,-d)*d,p+hit(q,p,d)*d])
    assert abs(np.linalg.norm(ends[1]-ends[0])-float(r['cq_px']))<1e-6
    print(lab.encode('ascii','ignore'),k)
    for i in [0,1]:
        ax=axes[i,j];ax.imshow(z['patch'])
        for ring in [q.exterior,*q.interiors]:ax.plot(*ring.xy,c='#59aaff',lw=1.2)
        ax.fill(*z['vertices'].T,facecolor='#29e9c433',edgecolor='#2cfad4',lw=1.2)
        ax.plot(*ends.T,color='#ffdc44',lw=3)
        ax.plot(*np.array([z['e1'],z['e2']]).T,color='#ad1457',lw=1.6)
        ax.scatter(*ends.T,c='#ffdc44',edgecolor='#383838',s=38,zorder=4)
        ax.scatter(*p,c='white',edgecolor='black',s=26,zorder=5)
        ax.set_xticks([]);ax.set_yticks([])
        if i:
            rad=max(12,1.25*max(np.linalg.norm(x-p) for x in [z['e1'],z['e2']]))
            ax.set_xlim(p[0]-rad,p[0]+rad);ax.set_ylim(p[1]+rad,p[1]-rad)
            ax.set_xlabel(f"Khung {rad*2:.1f} px   ·   Dây S {z['length']:.2f} px   ·   Dây Q {float(r['cq_px']):.2f} px")
        else:
            ax.set_xlim(-1,640);ax.set_ylim(640,-1)
            ax.set_title(f"{lab}   ·   Phần kéo dài {float(r['delta_um']):.2f} µm\n{k}",fontsize=9)
fig.suptitle('Cùng điểm và hướng trên S và Q   /   Dây trong S màu đỏ, phần kéo dài màu vàng',fontsize=13)
for ext in ['png','pdf']:fig.savefig(o/'figures'/('08_cut_examples.'+ext),dpi=175,bbox_inches='tight')
plt.close(fig)
m=Image.new('RGB',(1200,1620),'white')
for j,p in enumerate(sorted((o/'figures').glob('*.png'))):
 im=Image.open(p);im.thumbnail((590,265));m.paste(im,(600*(j%2),270*(j//2)))
m.save(o/'preview.jpg',quality=90)
print(len(list((o/'figures').glob('*'))))
assert len(list((o/'figures').glob('*.png')))==len(list((o/'figures').glob('*.pdf')))==11
assert all(p.read_bytes().rstrip().endswith(b'%%EOF') for p in (o/'figures').glob('*.pdf'))
dump(o/'verification.json',dict(status='PASS',core_figures=10,additional_figures=1,profiles_checked=len(read(o/'tail_check.csv')),max_ray_difference_px=max(float(r['error_px']) for r in read(o/'tail_check.csv')),files={str(p.relative_to(o)):sha(p) for p in o.rglob('*') if p.is_file() and p.name!='verification.json'}))
print('PASS all figures')