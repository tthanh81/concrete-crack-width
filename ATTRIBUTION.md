# Ghi nhận nguồn và đóng góp

- Phần cá nhân: bài toán cực đại độ rộng trên G; một Alg2 với cấu hình L/LC; cận/họ chặn trên và kiểm tra điều kiện; quy tắc tạo miền S/G; thực nghiệm kiểm soát, trạng thái/ngân sách, phân tích và kiểm chứng. Những tính chất lồi/lõm tiêu chuẩn không được nhận là định lý mới.
- Alg1 dựa trên P. T. An, P. Dau The, V. X. Duong, N. H. Hai, *On the Boundary Behavior of the Width Function in R^d*, bản thảo JOTA-D-25-01258R1 được cung cấp cho đồ án. Không khẳng định trạng thái xuất bản. Mã triển khai trong `width_algorithms.py` và `point_width_numba.py`. Kiểm chứng đĩa tròn nằm trong `scripts/verify_local_width.py`.
- Khái niệm độ rộng compact: P. T. An, N. N. Hai, *Widths of compact sets in normed spaces and an application in measuring crack widths*, [DOI](https://doi.org/10.1016/j.cam.2026.117498).
- `geometry_notebook.py` sử dụng các hàm từ ô 20 của notebook `widthCr_Al1.ipynb`. Phần phân đoạn trong `inference_core.py` kế thừa công việc chung của nhóm, bao gồm chuẩn bị dữ liệu, tinh chỉnh YOLO và trích xuất mặt nạ.
- Dữ liệu, ảnh trích mẫu: J. Jakubowski, K. Tomczak, [krkCMd v1.1](https://doi.org/10.5281/zenodo.14568863), [Scientific Data 12, 165 (2025)](https://doi.org/10.1038/s41597-025-04485-z). Xem điều kiện sử dụng ở nguồn gốc; repo này không cấp lại giấy phép.
- Trọng số YOLO tinh chỉnh do nhóm sử dụng. Quyền đối với dữ liệu, mô hình, thư viện và mã kế thừa thuộc các chủ thể tương ứng. Vui lòng kiểm tra điều kiện sử dụng tại nguồn.
