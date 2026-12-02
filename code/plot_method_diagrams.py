"""Method diagrams describe verified code paths, without invented layer dimensions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]

def diagram(labels,connections,name,colors=None):
 fig,ax=plt.subplots(figsize=(10,5));ax.set(xlim=(-.2,9.6),ylim=(-.2,5.7));ax.axis('off')
 centers=[]
 for i,label in enumerate(labels):
  row,col=divmod(i,3);x=col*3.2;y=4.3-row*1.9;centers.append((x+1.4,y+.55))
  ax.add_patch(FancyBboxPatch((x,y),2.8,1.1,boxstyle='round,pad=.08',lw=1,
       edgecolor='#34536B',facecolor=(colors or {}).get(i,'#EAF1F5')))
  ax.text(x+1.4,y+.55,label,ha='center',va='center',fontsize=10)
 for i,j in connections:
  x,y=centers[i];u,v=centers[j]
  dx,dy=u-x,v-y
  if abs(dy)<.1:start=(x+1.48*(1 if dx>0 else -1),y);end=(u-1.48*(1 if dx>0 else -1),v)
  elif abs(dx)<.1:start=(x,y-.65);end=(u,v+.65)
  else:start=(x,y-.65);end=(u,v+.65)
  ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=13,lw=1,color='#34536B'))
 fig.savefig(ROOT/'Images/revision'/name,dpi=250,bbox_inches='tight');plt.close(fig)

diagram(['Ảnh 640×640\nquy ước màu xác định','Đặc trưng ảnh\nbackbone và kết hợp nhiều mức',
 'Đầu dự đoán\nhộp, lớp, hệ số mặt nạ','Đưa logit về ảnh\ncắt theo hộp dự đoán','Trường logit mặt nạ\nnguyên mẫu × hệ số',
 'Lọc dự đoán và NMS\nend2end=False','Biên mức logit 0\ntrong tọa độ ảnh','Vòng ngoài và vòng lỗ\nquan hệ bao chứa',
 'Hợp đa giác, giữ lỗ\nmiền đầu vào Q'],[(0,1),(1,2),(2,5),(5,4),(4,3),(3,6),(6,7),(7,8)],'segmentation_flow.png')
diagram(['Q và vạch Gridline\ngiao các thành phần','Chọn đoạn trung tâm\np₀ = trung điểm đoạn giao',
 'Cắt quanh p₀\nkiểm tra S lồi, S ⊆ Q','Tính D, V, rG, Lf, B\nkiểm tra rG > 0',
 'G affine trong int S\nbỏ 10% mỗi đầu','Cố định S\ngiao lại với Gridline',
 'Một Alg2: L hoặc LC\ngọi PointWidth — Alg1','Cập nhật cận toàn cục\nchia khoảng đến khi dừng',
 'Quy đổi µm và lưu\ncận, chi phí, khóa dữ liệu'],[(0,1),(1,2),(2,5),(5,4),(4,3),(3,6),(6,7),(7,8)],'personal_pipeline.png')
print('Created two method diagrams')
