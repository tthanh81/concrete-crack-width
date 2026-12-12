# Tái lập từ ảnh gốc

Dùng bản sao mới của repo, chạy tại thư mục gốc trong PowerShell với Python 3.13 trên Windows. Mỗi lệnh cần hoàn thành trước lệnh kế tiếp. Các script ghi vào `outputs/`, tách khỏi bảng và hình đã công bố. Không chạy Python với tùy chọn -O vì một số kiểm tra dùng assert.

1. Tải [krkCMd v1.1](https://doi.org/10.5281/zenodo.14568863). Đặt bảng tại `downloads/krkCMd_table.csv`. Trong `data/raw/krkCMd_images/<Series>/`, giữ các TIFF sáu trang và ZIP ROI tương ứng. Ví dụ `CMd_0.23_2mths_Image1.tif` đi kèm `ROI_0.23_2mths_Image1.zip`. Ánh xạ dùng tập mã Gridline vì số ảnh CSV và TIFF có thể khác nhau.
2. Tạo môi trường width như README và môi trường xử lý ảnh bên dưới. Trọng số trong models trùng với trọng số đã công bố của nhóm. Đầu vào RGB được chuyển sang BGR, kích thước 640, confidence 0,25, IoU 0,7, ngưỡng logit 0. Tệp inputs/checks chỉ chứa mã định danh, gốc khung và SHA-256 để so khớp 18 mẫu. Sai khác phiên bản hoặc CPU có thể làm phép so khớp từng byte thất bại.
3. Chạy lần lượt các lệnh sau. Quy trình tái lập đúng bộ dữ liệu nghiên cứu và kiểm tra các số lượng kỳ vọng. Khi chạy với dữ liệu khác cần thiết kế lại các điều kiện này.

```powershell
py -3.13 -m venv .venv-infer
$i = ".\.venv-infer\Scripts\python.exe"
$w = ".\.venv-width\Scripts\python.exe"
& $i -m pip install -r requirements-infer.txt
& $i scripts/build_full_manifest.py
& $i scripts/run_full_inference.py --manifest outputs/full_manifest/jobs.csv --output outputs/full_inference_cpu_v1 --run
& $i scripts/repair_border_inference.py --run
& $i scripts/prepare_local_geometry.py --run
& $i scripts/audit_full_selection.py --run
& $i scripts/rebuild_centre_geometry.py --run
& $w scripts/verify_local_width.py
& $w scripts/run_local_lc.py --run
& $w scripts/finish_local_lc.py --run
& $w scripts/run_local_rq1.py --run
& $w scripts/run_centre_lc.py --run
& $i scripts/analyze_centre_results.py --run
& $w scripts/sensitivity_centre.py
& $i scripts/audit_cut_gain_v2.py
& $w scripts/trace_pairs_v2.py
& $i scripts/summarize_cut_gain_v2.py
& $i scripts/check_cut_tail_v2.py
& $i scripts/illustrate_cut_v2.py
```

## Vì sao cần các bước trung gian

- 624 khung vượt biên được dịch vào trong TIFF, giữ tọa độ ROI gốc. Sáu ROI vẫn có đầu mút ngoài ảnh được gắn cờ. Kiểm tra SHA của cấu hình được đối chiếu với chính lần chạy mới vì đường dẫn và thời gian sửa tệp phụ thuộc máy.
- Bản đầu chọn đoạn có trung điểm gần tâm Gridline. Kiểm tra toàn tập phát hiện sáu trường hợp cần ưu tiên đoạn chứa tâm nghiêm ngặt. Bản cuối sửa sáu miền, giữ p₀ tại trung điểm đoạn được chọn và cắt 10% mỗi đầu đoạn giao với S để tạo G. Khi tâm ngoài mask, quy tắc dự phòng vẫn dùng khoảng cách trung điểm.
- Lần tính LC ban đầu có một trường hợp hết ngân sách. finish_local_lc tăng ngân sách cho đúng trường hợp này, giữ dung sai. run_centre_lc thay sáu kết quả có hình học thay đổi. Không trường hợp nào trong sáu trường hợp này thuộc RQ1.
- RQ1 chọn ảnh CSV 1 ở từng Series, ba vị trí theo thứ hạng B gần 20%, 50%, 80% ở từng mốc. Cặp 69 có số lần gọi bằng nhau, cặp 20 minh họa mức giảm lớn. Kiểm tra độ nhạy dùng 24 đầu vào hạng giữa, cố định S, xét năm cấu hình.
- Các bảng trong results được chọn từ geometry_centre_v2, width_lc_centre_v2, analysis_lc_centre_v2, sensitivity_centre_v2 và audit_cut_gain_v2, lược bỏ đường dẫn máy và tệp truy vết. Các hình 07 chọn vị trí có CCR ngày 28 gần trung vị từng Series. Hình 08 so sánh trường hợp gần trung vị và cực đại của phần kéo dài dây trong tập đủ mốc.
- Trong results/audit/records.csv, complete đánh dấu thành viên F, strict đánh dấu đoạn chứa tâm duy nhất, cut_ends đếm đầu dây cách biên Q trên 10⁻⁴ px. delta_um đo phần kéo dài theo cùng hướng. fixed_p_upper_um dùng cận dưới tại điểm trả về để chặn chênh lệch độ rộng tại điểm cố định. gain_lo_um và gain_hi_um áp dụng cho mức tăng khi tối ưu trên G so với trung điểm. Các cột shift trong positions.csv biểu diễn khoảng cách trên ảnh, chưa tách ảnh hưởng đăng ký ảnh.
