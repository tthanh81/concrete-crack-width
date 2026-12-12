from audit_cut_gain_v2 import *
from inspect_low_baselines import stage_data,key
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
figs=out/'figures';figs.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','pdf.fonttype':42})
colors=['#126994','#a34f14','#057968','#79469c']
series=['CMd_'+i+'_'+j+'mths' for i in ['0.23','0.28'] for j in ['2','20']]
names=['0,23 · 2 tháng','0,23 · 20 tháng','0,28 · 2 tháng','0,28 · 20 tháng']
def export(fig,name):
    for ext in ['png','pdf']:fig.savefig(figs/(name+'.'+ext),dpi=175,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def arr(rows,k):return np.array([float(r[k]) for r in rows])
def stats(rows):
    d=arr(rows,'dmax_px');c=arr(rows,'cut_ends');lo=arr(rows,'gain_lo_um')
    res=dict(n=len(rows),both=int(sum(c==2)),one=int(sum(c==1)),none=int(sum(c==0)),over1px=int(sum(d>1)),positive_gain=int(sum(lo>1e-7)),gain_gt1=int(sum(lo>1)))
    for k in ['dmax_px','delta_um','fixed_p_upper_um','gain_lo_um','gain_hi_um']:
        v=arr([r for r in rows if r[k]!=''],k)
        res[k+'_n']=len(v)
        for p in [25,50,75,95,100]:res[k+'_p'+str(p)]=float(np.percentile(v,p))
    return res
rows=read(out/'records.csv');full=[r for r in rows if r['complete']=='1']
assert len(rows)==16010 and len(full)==12570
tab=[]
for group,sub in [('valid',rows),('F',full)]:
    for ser in ['All']+series:
        for day in ['All','0','2','4','7','14','28']:
            v=[r for r in sub if ser in ('All',r['Series']) and day in ('All',r['day'])]
            tab.append(dict(group=group,Series=ser,day=day,**stats(v)))
save(out/'by_series_day.csv',tab)
for t in (tab[0],tab[35]):print(t)
groups=defaultdict(list)
for r in full:groups[key(r)].append(r)
positions=[]
for k,v in groups.items():
    v.sort(key=lambda r:int(r['day']))
    assert [int(r['day']) for r in v]==[0,2,4,7,14,28]
    xy=np.c_[arr(v,'x_px'),arr(v,'y_px')]
    shifts=np.linalg.norm(xy-xy[0],axis=1)
    widths=arr(v,'width_um');mid=arr(v,'midpoint_um')
    assert min(mid)>0 and abs(float(v[-1]['CCR'])-100*(1-widths[-1]/widths[0]))<1e-6
    positions.append(dict(Series=k[0],Image_CSV=k[1],Gridline=k[2],strict6=int(all(i['strict']=='1' for i in v)),
        baseline=widths[0],decrease=widths[0]-widths[-1],CCR=float(v[-1]['CCR']),mid_CCR=100*(1-mid[-1]/mid[0]),
        shift28_px=shifts[-1],**{'shift_day'+r['day']:x for r,x in zip(v,shifts)}))
assert len(positions)==2095
save(out/'positions.csv',positions)
print('shift',np.percentile(arr(positions,'shift28_px'),[25,50,75,95]))
def avg(v,k,wt):
    if wt=='Gridline':return np.mean(arr(v,k))
    return np.mean([np.mean(arr([r for r in v if r['Image_CSV']==i],k)) for i in sorted(set(r['Image_CSV'] for r in v))])
compare=[]
for ser in series:
    v=[i for i in positions if i['Series']==ser]
    for wt in ['Gridline','Image']:
        ref=avg(v,'CCR',wt)
        for label,sub in [('C',v),('C20',[i for i in v if i['baseline']>20]),('C50',[i for i in v if i['baseline']>50]),('strict6',[i for i in v if i['strict6']])]:
            c=avg(sub,'CCR',wt)
            compare.append(dict(Series=ser,weight=wt,subset=label,n=len(sub),images=len(set(r['Image_CSV'] for r in sub)),removed=len(v)-len(sub),CCR=c,delta_pp=c-ref,mid_CCR=avg(sub,'mid_CCR',wt),decrease_um=avg(sub,'decrease',wt),median_shift_px=np.median(arr(sub,'shift28_px'))))
save(out/'comparisons.csv',compare)
for r in compare:
    if r['weight']=='Gridline' and r['subset'] in ['C','strict6']:print(r)
tr=read(out/'traces.csv')
fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for ax,pair in zip(axes,dict.fromkeys(i['pair'] for i in tr)):
    for label,color,style in [('L',colors[0],'-'),('LC',colors[1],'--')]:
        v=[i for i in tr if i['pair']==pair and i['method']==label]
        ax.plot(arr(v,'n'),arr(v,'gap'),style,color=color,marker='o' if len(v)<10 else None,ms=5 if label=='L' else 3,label=label+' · '+v[-1]['n']+' lần')
    ax.axhline(.25,ls=':',color='#455662',label='Dung sai 0,25 px')
    if max(arr([i for i in tr if i['pair']==pair],'n'))>20:ax.set_xscale('log')
    else:ax.set_xticks(sorted(set(arr([i for i in tr if i['pair']==pair],'n'))))
    ax.set_yscale('log');ax.set(title='Cặp '+pair,xlabel='Số lần gọi Alg1',ylabel='U − L (px)')
    ax.legend(frameon=False);ax.grid(alpha=.15)
export(fig,'01_bounds')
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,k,title in zip(axes,['delta_um','gain_lo_um'],['Dây kéo dài thêm đến biên Q','Cận dưới của mức tăng so với trung điểm G']):
    for ser,name,color in zip(series,names,colors):
        v=np.sort(arr([i for i in full if i['Series']==ser and i[k]!=''],k))
        ax.step(v,np.arange(1,len(v)+1)*100/len(v),where='post',color=color,label=name)
    ax.set_xscale('symlog',linthresh=1);ax.set(title=title,xlabel='µm  ·  thang log sau 1 µm',ylabel='Tỷ lệ tích lũy (%)',ylim=(-2,103));ax.grid(alpha=.15)
axes[0].legend(frameon=False,loc='lower right')
export(fig,'02_cut_gain')
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for j,(s,n,col) in enumerate(zip(series,names,colors)):
    v=[i for i in compare if i['Series']==s and i['weight']=='Gridline']
    for z,r in enumerate(v[1:]):
        ax=axes[int(z==2)];y=j+([-.15,.15,0][z])
        ax.hlines(y,0,r['delta_pp'],color=col,alpha=.65)
        ax.scatter(r['delta_pp'],y,color=col,marker=['o','s','D'][z])
        ax.annotate(f"{r['delta_pp']:+.2f}  (−{r['removed']})",(r['delta_pp'],y),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
for ax,title in zip(axes,['●  w₀ > 20 µm     ■  w₀ > 50 µm','◆  Tâm thuộc đoạn duy nhất ở cả sáu mốc']):
    ax.set_yticks(range(4),names);ax.set_ylim(3.5,-.5);ax.axvline(0,c='gray',lw=.7);ax.set(title=title,xlabel='Chênh lệch CCR ngày 28 so với C (điểm %)')
    ax.margins(x=.31)
export(fig,'03_subsets')
ints=read(analysis/'interval_summary.csv')
fig,axes=plt.subplots(2,1,figsize=(10,6),layout='constrained')
it=[]
for j,(s,n,col) in enumerate(zip(series,names,colors)):
    v=sorted([r for r in ints if r['Series']==s and r['weight']=='Gridline' and r['metric']=='decrease_um'],key=lambda r:int(r['start']))
    assert len(v)==5
    val=arr(v,'mean');rate=val/(arr(v,'end')-arr(v,'start'))
    assert abs(sum(val)-np.mean([i['decrease'] for i in positions if i['Series']==s]))<1e-6
    it.extend([dict(**r,um_per_day=x) for r,x in zip(v,rate)])
    for ax,yy in zip(axes,[val,rate]):ax.bar(np.arange(5)+(j-1.5)*.2,yy,.18,color=col,label=n)
for ax,l in zip(axes,['Mức giảm trung bình (µm)','Mức giảm trung bình mỗi ngày (µm/ngày)']):
    ax.set_xticks(range(5),[i['start']+'–'+i['end'] for i in v]);ax.set_title(l);ax.axhline(0,c='black',lw=.6);ax.grid(axis='y',alpha=.15)
axes[0].legend(frameon=False,ncol=2);axes[1].set_xlabel('Khoảng ngày · giá trị âm biểu thị độ rộng tăng')
save(out/'interval_rates.csv',it)
export(fig,'04_intervals')
fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for j,(s,n,col) in enumerate(zip(series,names,colors)):
    cc=arr([i for i in positions if i['Series']==s],'CCR')
    for ax in axes:
        ax.boxplot(cc,positions=[j],orientation="horizontal",widths=.45,patch_artist=True,boxprops=dict(facecolor=col,alpha=.55),medianprops=dict(color='black'),flierprops=dict(marker='.',markersize=3,markeredgecolor=col))
    axes[0].text(-96,j-.28,f'{sum(cc< -100)} dưới −100%',fontsize=8,color=col)
for ax,title in zip(axes,['Chi tiết từ −100% đến 100%','Toàn bộ quan sát · cùng thang tuyến tính theo %']):
    ax.set_yticks(range(4),names);ax.set_ylim(3.55,-.55);ax.set(title=title,xlabel='CCR ngày 28 (%)');ax.axvline(0,color='gray',ls=':',lw=.8)
axes[0].set_xlim(-100,100)
export(fig,'05_distribution')
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
days=[0,2,4,7,14,28]
for s,n,col in zip(series,names,colors):
    v=[r for r in positions if r['Series']==s]
    ax.plot(days,[np.median(arr(v,'shift_day'+str(d))) for d in days],'o-',color=col,label=n)
ax.set_xticks(days);ax.set(title='Khoảng cách từ điểm tốt nhất đến vị trí ngày 0',xlabel='Ngày',ylabel='Trung vị khoảng cách trên ảnh (px)');ax.legend(frameon=False,ncol=2);ax.grid(alpha=.15)
export(fig,'06_shift')
geo={r['Profile']:r for r in read(base/'geometry_centre_v2/geometry.csv')}
width={r['Profile']:r for r in read(base/'width_lc_centre_v2/results.csv')}
trajs={r['Profile']:r for r in read(analysis/'trajectories.csv')}
cases=[]
for j,s in enumerate(series):
    sub=[r for r in positions if r['Series']==s];med=np.median(arr(sub,'CCR'))
    case=min(sub,key=lambda r:(abs(r['CCR']-med),key(r)))
    cases.append(dict(**case,series_median_CCR=med))
    seq=[stage_data(trajs[r['Profile']],geo,width,True)[1] for r in groups[key(case)]]
    fig,axs=plt.subplots(3,6,figsize=(15,7.6),layout='constrained')
    fig.suptitle(f"{names[j]}   /   CSV {case['Image_CSV']}   /   Gridline {case['Gridline']}     ·     Q xanh lam, S xanh ngọc, G vàng, dây hồng, điểm tốt nhất trắng",fontsize=13)
    for i,z in enumerate(seq):
        p=z['p'];a=z['a'];b=z['b']
        for h in range(3):
            ax=axs[h,i];ax.imshow(z['patch']);ax.set_xticks([]);ax.set_yticks([])
            center=np.array([320,320]) if h<2 else p
            rad=320 if h<2 else max(12,1.24*max(np.linalg.norm(v-p) for v in [a,b,z['e1'],z['e2']]))
            ax.set_xlim(center[0]-rad,center[0]+rad);ax.set_ylim(center[1]+rad,center[1]-rad)
            if h==0:ax.set_title(f"Ngày {days[i]}  ·  {float(z['row']['width_um']):.1f} µm",fontsize=10)
            if h:
                for ring in [z['Q_outer'],*z['Q_holes']]:ax.plot(*np.vstack([ring,ring[0]]).T,c='#439dff',lw=1.3)
                ax.fill(*z['vertices'].T,color='#1ce6bd',alpha=.24)
                ax.plot(*np.vstack([z['vertices'],z['vertices'][0]]).T,c='#38ffdd',lw=1)
                ax.plot(*np.array([a,b]).T,c='#ffdb21',lw=2.4)
                ax.plot(*np.array([z['e1'],z['e2']]).T,c='#ff5092',lw=1.3,ls='--')
                ax.scatter(*p,s=14,facecolor='white',edgecolor='black',lw=.5,zorder=6)
            if h==2:ax.set_xlabel(f'Khung {rad*2:.1f} px')
    export(fig,'07_case_'+str(j+1))
save(out/'cases.csv',cases)
dump(out/'summary.json',dict(status='PASS',valid=tab[0],complete=tab[35],positions=len(positions),strict6=sum(r['strict6'] for r in positions),figures=10,case_rule='closest to series median day 28 CCR; ties by CSV image and Gridline',source_sha256={str(p):sha(p) for p in [out/'records.csv',out/'traces.csv',analysis/'trajectories.csv',Path(__file__),Path(__file__).with_name('audit_cut_gain_v2.py'),Path(__file__).with_name('trace_pairs_v2.py')]}))
print('PASS figures and summary')
