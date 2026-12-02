"""Generate report tables directly from audited result files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];A=ROOT/'results/analysis';OUT=ROOT/'Sections/generated'
CAPTIONS={'thresholds': 'Độ nhạy CCR ngày 28 (\\%) khi yêu cầu độ rộng ban đầu của cả hai cách đo vượt ngưỡng.', 'geometry_properties': 'Đặc điểm miền lồi hợp lệ.', 'day28': 'Độ rộng và giảm tuyệt đối trên F ($\\mu$m); CCR ngày 28 trên C (\\%). Trung bình theo Gridline.', 'rq1': 'So sánh trên 72 đầu vào cố định.', 'late_change': 'Thay đổi CCR từ ngày 14 đến 28, đơn vị điểm phần trăm. ', 'geometry_counts': 'Quy mô đầu vào và các tập theo dõi.', 'solver_sensitivity': 'Độ nhạy trên 24 trường hợp chênh lệch tuyệt đối so với cấu hình chính.', 'rq2': 'Chênh lệch Alg2-LC trừ MANwidth trên P, đơn vị $\\mu$m.', 'intervals': 'Giảm độ rộng trung bình trên F trong từng khoảng thời gian ($\\mu$m).'}
ORDER=['CMd_0.23_2mths','CMd_0.23_20mths','CMd_0.28_2mths','CMd_0.28_20mths']
LABEL=dict(zip(ORDER,['0,23; 2','0,23; 20','0,28; 2','0,28; 20']))
def n(x):return f'{int(x):,}'.replace(',',r'\,')
def v(x,d=2):return f'{float(x):.{d}f}'.replace('.',',')
def table(name,caption,label,headers,rows,align=None):
 caption=CAPTIONS[name]
 OUT.mkdir(exist_ok=True)
 s='\\begin{table}[H]\\centering\\small\n\\caption{'+caption+'}\\label{'+label+'}\n'
 s+='\\FitReportTable{\\begin{tabular}{'+(align or ('l'+'r'*(len(headers)-1)))+'}\\toprule\n'
 s+=' & '.join(headers)+r'\\\midrule'+'\n'
 s+='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)
 s+='\n\\bottomrule\\end{tabular}}\n\\end{table}\n'
 (OUT/(name+'.tex')).write_text(s,encoding='utf-8')
def runs(name):return pd.DataFrame(json.loads(x) for x in (ROOT/'results'/name/'results.jsonl').read_text(encoding='utf-8').splitlines())

def main():
 g=pd.read_csv(ROOT/'results/geometry/geometry.csv');c=pd.read_csv(A/'cohort_counts.csv').set_index('Series')
 rows=[]
 for s in ORDER:
  h=g[g.Series==s];rows.append([LABEL[s],n(len(h)),n(h[h.Stage==1].status.eq('valid').sum()),
   n(h[h.Stage==6].status.eq('valid').sum()),n(c.loc[s,'F']),n(c.loc[s,'C'])])
 table('geometry_counts','Quy mô đầu vào và các tập theo dõi. Cột hợp lệ là số bản ghi ở ngày tương ứng; F và C là số vị trí.','tab:geometry-counts',
   ['W/B; tuổi (tháng)','Bản ghi','Ngày 0','Ngày 28','$F$','$C$'],rows)
 rows=[]
 for s in ORDER:
  h=g[(g.Series==s)&g.status.eq('valid')];rows.append([LABEL[s],n(len(h)),n((h.Q_holes>0).sum()),v(h.cuts.median(),0),
      v(100*h.retained_ratio.median()),v(100*h.retained_ratio.quantile(.05)),v(h.r_G.min(),5)])
 table('geometry_properties','Đặc điểm miền lồi hợp lệ. Tỷ lệ giữ đoạn là độ dài S giao vạch đo chia cho độ dài đoạn giao Q đã chọn.','tab:geometry-properties',
   ['W/B; tuổi','Số miền','Q có lỗ','Cắt (TV)','Giữ đoạn TV (\\%)','P5 (\\%)','$r_G$ nhỏ nhất (px)'],rows)
 d=pd.read_csv(A/'rq2_summary.csv');rows=[]
 for s in ORDER:
  r=d[(d.group=='Series')&(d.Series==s)].iloc[0];rows.append([LABEL[s],n(r['n']),v(r.mean_d),v(r.median_d),v(r.mean_abs),v(r.rms_difference),v(r.q95_abs)])
 table('rq2','Chênh lệch Alg2-LC trừ MANwidth trên P, đơn vị $\\mu$m.','tab:rq2',
   ['W/B; tuổi','$n$','TB có dấu','Trung vị','TB tuyệt đối','RMS','P95 tuyệt đối'],rows)
 t=pd.read_csv(A/'trajectory_summary.csv');rows=[]
 def mean(s,q,cohort,metric,day,weight='Gridline'):
  h=t[(t.Series==s)&(t.source==q)&(t.cohort==cohort)&(t.metric==metric)&(t.day==day)&(t.weight==weight)]
  return h.iloc[0]['mean']
 for s in ORDER:
  for q,label in [('MANwidth','MAN'),('Alg2LC','LC')]:
   rows.append([LABEL[s],label,n(c.loc[s,'F']),v(mean(s,q,'F','width',0)),v(mean(s,q,'F','width',28)),
     v(mean(s,q,'F','delta',28)),n(c.loc[s,'C']),v(mean(s,q,'C','ccr',28))])
 table('day28','Độ rộng và giảm tuyệt đối trên F ($\\mu$m); CCR ngày 28 trên C (\\%). Trung bình theo Gridline.','tab:day28',
   ['W/B; tuổi','Cách đo','$n_F$','$w_0$','$w_{28}$','$\\Delta w_{28}$','$n_C$','CCR$_{28}$'],rows,align='llrrrrrr')
 rows=[]
 for s in ORDER:
  for q,label in [('MANwidth','MAN'),('Alg2LC','LC')]:
   vals=[]
   for cohort in ['C','C20','C50']:
    z=t[(t.Series==s)&(t.source==q)&(t.cohort==cohort)&(t.metric=='ccr')&(t.day==28)&(t.weight=='Gridline')].iloc[0]
    vals.extend([n(z.positions),v(z['mean'])])
   rows.append([LABEL[s],label,*vals])
 table('thresholds','Độ nhạy CCR ngày 28 (\\%) khi yêu cầu độ rộng ban đầu của cả hai cách đo vượt ngưỡng.','tab:thresholds',
  ['W/B; tuổi','Cách đo','$n_C$','CCR','$n_{20}$','CCR$_{20}$','$n_{50}$','CCR$_{50}$'],rows,align='llrrrrrr')
 loo=pd.read_csv(A/'leave_image_out_summary.csv');rows=[]
 for s in ORDER:
  for q,label in [('MANwidth','MAN'),('Alg2LC','LC')]:
   r=loo[(loo.Series==s)&(loo.source==q)].iloc[0]
   rows.append([LABEL[s],label,v(mean(s,q,'C','ccr',28)-mean(s,q,'C','ccr',14)),
     v(mean(s,q,'C','ccr',28,'Image')-mean(s,q,'C','ccr',14,'Image')),
     v(r.change14_28_min)+'; '+v(r.change14_28_max)])
 table('late_change','Thay đổi CCR từ ngày 14 đến 28, đơn vị điểm phần trăm. Khoảng bỏ ảnh là cực tiểu--cực đại khi bỏ từng Image và dùng trọng số Gridline.','tab:late-change',
   ['W/B; tuổi','Cách đo','Gridline','Image','Bỏ từng ảnh'],rows,align='llrrr')
 intervals=pd.read_csv(A/'interval_summary.csv');rows=[]
 for s in ORDER:
  for q,label in [('MANwidth','MAN'),('Alg2LC','LC')]:
   h=intervals[(intervals.Series==s)&(intervals.source==q)].sort_values('start')
   rows.append([LABEL[s],label,*[v(x) for x in h.mean_decrease]])
 table('intervals','Giảm độ rộng trung bình trên F trong từng khoảng thời gian ($\\mu$m). Giá trị âm biểu thị tăng độ rộng.','tab:intervals',
  ['W/B; tuổi','Cách đo','0--2','2--4','4--7','7--14','14--28'],rows,align='llrrrrr')
 sen=pd.read_csv(A/'algorithm_sensitivity_summary.csv');rows=[]
 for name,label in [('trim05','$\\alpha=0,05$'),('trim20','$\\alpha=0,20$'),('eps0125','$(\\varepsilon,\\eta)=(0{,}125;0{,}05)$ px'),('eps05','$(\\varepsilon,\\eta)=(0{,}5;0{,}1)$ px')]:
  r=sen[sen.variant==name].iloc[0];rows.append([label,n(r['n']),v(r.median_abs_shift,3),v(r.max_abs_shift,3),v(r.n_calls_median,1)])
 table('solver_sensitivity','Độ nhạy trên 24 trường hợp. Chênh lệch tuyệt đối so với cấu hình chính, đơn vị $\\mu$m; cùng miền S.','tab:solver-sensitivity',
   ['Thay đổi','$n$','TV tuyệt đối','Lớn nhất','TV số lần gọi'],rows)
 # Complete RQ1 datasets required to publish a table.
 rows=[];summary=[]
 for case,label in [('budget','Ngân sách 129'),('tolerance','Trần 4.097')]:
  d=runs('rq1_'+case+'_cached');assert len(d)==144
  pair=d[d.configuration=='L'].merge(d[d.configuration=='LC'],on='record_id',suffixes=('_L','_LC'),validate='one_to_one')
  assert (pair.geometry_sha256_L==pair.geometry_sha256_LC).all()
  assert (np.maximum(pair.L_L,pair.L_LC)<=np.minimum(pair.U_L,pair.U_LC)+1e-6).all()
  both=pair[pair.status_L.eq('converged')&pair.status_LC.eq('converged')]
  for mode in ['L','LC']:
   h=d[d.configuration==mode];conv=h[h.status=='converged'];rows.append([label,mode,n(len(conv))+'/72',
      v(h.n_calls.median(),1),n(h.chord_calls.median()),v(h.gap.median(),4),v(both['seconds_'+mode].median(),4)])
  summary.append(dict(case=case,both_converged=len(both),LC_fewer=int((both.n_calls_LC<both.n_calls_L).sum()),
     equal=int((both.n_calls_LC==both.n_calls_L).sum()),LC_more=int((both.n_calls_LC>both.n_calls_L).sum()),
     median_call_ratio=float((both.n_calls_LC/both.n_calls_L).median()),
     interval_overlap=True))
  pair.to_csv(A/('rq1_'+case+'_pairs.csv'),index=False)
 table('rq1','So sánh trên 72 đầu vào cố định. Số lần gọi, số dây và gap lấy trung vị toàn tập; thời gian lấy trung vị trên các cặp cùng đạt (24 cặp ở ngân sách 129 và 64 cặp ở trần 4.097), đơn vị giây.','tab:rq1',
  ['Thực nghiệm','Cấu hình','Đạt','Lần gọi','Tính dây','Gap (px)','Thời gian'],rows,align='llrrrrr')
 (A/'rq1_pair_summary.json').write_text(json.dumps(summary,indent=2))
 print('Generated all tables')

if __name__=='__main__':main()
