# Độ rộng và sự thu hẹp vết nứt bê tông

Thuật toán 1 tính độ rộng tại một điểm của miền lồi S. Thuật toán 2 tìm cực đại W(S;G) trên đoạn G. Cấu hình L dùng cận Lipschitz. LC bổ sung cận từ tính lõm với các giá trị điểm dạng khoảng. Phân tích theo thời gian dùng LC.

## Kiểm tra số liệu

[Mã đối chiếu](scripts/verify_report.py)

Từ thư mục gốc, chạy `python scripts/verify_report.py` với Python 3.10 trở lên. Chương trình chỉ dùng thư viện chuẩn, đọc hai bảng `rq1_pairs.csv` và `trajectories.csv` trong `results/analysis/` và dừng nếu kết quả khác các giá trị kỳ vọng.

- **RQ1** kiểm tra 72 cặp theo thứ tự chạy, số lần gọi, số dây và thời gian đã ghi.
- **RQ2** phân loại 2.095 vạch theo cận ngày 0 và 28, đồng thời kiểm tra các lần tăng giữa hai mốc liên tiếp.
- **RQ3** lần lượt bỏ từng ảnh trong 34 ảnh có vạch đủ mốc, rồi so sánh các khoảng CCR khi lấy trung bình theo vạch và theo ảnh.

## Kết quả chính

| Câu hỏi | Thiết kế và kết quả | Dữ liệu |
|---|---|---|
| Cận lõm giúp giảm chi phí đến đâu? | 72 cặp cùng đầu vào và dung sai. LC gọi Alg1 ít hơn ở 47 cặp và bằng ở 25 cặp. | [Các cặp](results/analysis/rq1_pairs.csv) · [Diễn biến cận](figures/01_bounds.pdf) |
| Độ rộng thay đổi thế nào? | 2.095 trong 3.183 vị trí có đủ ngày 0, 2, 4, 7, 14 và 28. | [Chuỗi đo](results/analysis/trajectories.csv) · [Theo giai đoạn](figures/04_intervals.pdf) |
| Kết luận nhạy với lựa chọn phân tích đến đâu? | Kiểm tra theo ảnh, ngưỡng ban đầu, điều kiện tâm, dung sai và độ dài G. | [So sánh](results/audit/comparisons.csv) · [120 phép tính](results/sensitivity.csv) |

| W/B · tuổi | Vị trí đủ 6 mốc | Giảm trung bình ngày 28 (µm) | CCR trung bình (%) | CCR khi tâm nằm trong đoạn giao duy nhất cả 6 mốc (%) |
|---|---:|---:|---:|---:|
| 0,23 · 2 tháng | 533 | 85,29 | 19,46 | 13,87 |
| 0,23 · 20 tháng | 600 | 40,42 | 15,74 | 9,09 |
| 0,28 · 2 tháng | 614 | 73,31 | 23,68 | 19,99 |
| 0,28 · 20 tháng | 348 | 44,86 | 16,04 | 13,15 |

Mỗi Gridline có cùng trọng số. CCR được tính riêng tại mỗi vị trí bằng 100 × (1 − wₜ/w₀), sau đó lấy trung bình. Tập đủ mốc F trùng tập có độ rộng ban đầu dương C trong lần chạy này. Tập điều kiện tâm chặt hơn còn 1.031 vị trí. Thứ tự CCR giữ nguyên nhưng giá trị thay đổi. Các so sánh mô tả dữ liệu quan sát, chưa xác lập tác động nhân quả của W/B hoặc tuổi bê tông.

## Kiểm tra nhanh trên Windows

Dùng Python 3.13 tại thư mục gốc. Lệnh cuối đọc dữ liệu S,G đã đóng gói, đối chiếu 16.010 mã hình học và các chuỗi CCR, rồi chạy thử hai cấu hình trên cặp 69. Không cần ảnh TIFF cho bước này.

```powershell
py -3.13 -m venv .venv-width
$w = ".\.venv-width\Scripts\python.exe"
& $w -m pip install -r requirements-width.txt
& $w scripts/replay.py --solve sample
```

Dùng `--solve lc` để đối chiếu 16.010 kết quả LC hoặc `--solve pairs` để chạy lại 72 cặp và đối chiếu số lần gọi, số dây. Chế độ này dùng ngân sách đủ lớn ngay từ đầu. Thời gian trong bảng gốc lấy từ một lượt tuần tự sau làm nóng trên mẫu cố định, mỗi Series chọn một nhóm ảnh. Kết quả thời gian phụ thuộc máy.

## Phạm vi đo

- [Trạng thái hình học](results/geometry.csv) bao gồm 19.098 bản ghi từ 36 TIFF. Có 16.010 hình học hợp lệ, 1.259 trường hợp không phát hiện, 1.819 không có giao và 10 lỗi hình học. Các quan sát thiếu được giữ riêng, không gán độ rộng bằng 0.
- [Độ rộng LC](results/widths.csv) dùng trung điểm hai cận ngoài với ε = 0,25 px, η = 0,1 px, 3,96875 µm/px. Khoảng cận mô tả bài toán trên S và G. Sai số phân đoạn, đăng ký ảnh và làm tròn số chưa được chứng nhận.
- [Ảnh hưởng của phép cắt](figures/08_cut_examples.pdf) được đo bằng phần chiều dài tăng thêm khi kéo dây đến lần chạm biên Q đầu tiên theo cùng điểm và hướng, kể cả biên lỗ. Trung vị trên 12.570 bản ghi đủ chuỗi là 2,95 µm. Đây là chỉ tiêu hình học, chưa đo sai số vật lý hay chênh lệch giữa hai cực đại.
- [Mức tăng so với trung điểm](figures/02_cut_gain.pdf) có cận dưới max(0, L_G − u_m) với m = (a+b)/2. Cận này dương ở 7.508/12.570 bản ghi theo ngưỡng 10⁻⁷ µm. Điểm tốt nhất có thể thay đổi theo thời gian. Sự thu hẹp trên ảnh chưa chứng minh phục hồi cơ tính.

[Xem quy trình từ ảnh gốc](PROTOCOL.md) · [Nguồn và đóng góp](ATTRIBUTION.md) · [Hình PDF](figures) · [Bảng kiểm tra](results/audit)
