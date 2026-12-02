# Chọn lọc bộ nộp

Quyết định theo mã/phụ thuộc, giao thức và đồ thị 18 TeX đang gọi trong ZIP hiện tại (25 includegraphics: 24 hình nội dung + logo). Tất cả 24 hình nội dung đã so hash byte với ZIP remote. Mã bộ bàn giao cũng khớp hash từng tệp với thư mục làm việc trên máy. Không sửa ZIP nguồn.

## Đưa vào

- Solver Alg1, Alg2 và cận; geometry_notebook/prepare_geometry; runner, ngân sách, resume, chọn ID, hợp retry; phân tích RQ1–RQ3 và độ nhạy; verify; các chương trình tạo hình/bảng tương ứng.
- Hình học toàn tập và metadata, CSV nguồn đầy đủ (cả profile), kết quả LC chính thức gồm trạng thái/cận tại điểm. Nén lossless và chia NPZ thành phần để không vượt giới hạn tệp Git.
- Hai RQ1 cached là kết quả chính thức. RQ1 budget uncached và application Python ban đầu chỉ là **đối chứng triển khai/cache** được verify sử dụng, không cộng thêm vào thống kê chính thức.
- Initial Numba và retry được giữ để finalize_application kiểm tra/hợp đúng, dù trùng phần lớn với final; giữ đúng byte để so hash merge_audit. Bỏ các CSV trùng JSONL và bảng ghép lớn có thể tạo lại.
- 120 lượt độ nhạy và 24 ID; kết quả phân tích, hồ sơ kiểm chứng cần thiết; 24 patch minh họa có mask và một trọng số tinh chỉnh cho tái suy luận tám patch. Không tải mọi trọng số.
- Chín bảng LaTeX tham chiếu từ ZIP hiện hành, cùng caption ngắn và nhãn cặp dung sai đã duyệt. Chương trình sinh bảng chỉ sửa trình bày để khớp; không sửa công thức/tham số solver.

## Để ngoài

- TIFF toàn bộ: nguồn krkCMd qua DOI trong README; không cần để phân tích kết quả hoặc tính lại từ S/G. Không gọi bộ 24 patch là toàn bộ ảnh.
- 36 cache mask toàn tập và bốn cache patch lớn riêng của nhóm: không có link tải cache đã xác minh. Danh sách/hash mask trong geometry_audit. Cần cung cấp riêng trước khi tuyên bố tạo lại toàn bộ Q/S/G từ mask. Nguồn Zenodo không được nhận là nguồn cache.
- Trọng số nền, tập train/val/test và nhãn đầy đủ: không cần cho solver; chưa có đủ đầu vào đánh giá lại 46 ảnh/huấn luyện. Giữ log nền để tạo lại training_curves.

## Loại khỏi bộ nộp

Không có skeleton/CDT, so Alg1 tại p0 với MANwidth, hình cũ, logo, notebook nguyên khối, ZIP/PDF cũ, bản thảo, log dài, cache môi trường, bản sao backup hoặc thông tin đăng nhập. Giữ p0 trong hình học để tái lập quy tắc tạo S. Pilot và rq1_tolerance dở dang không thay kết quả rq1_tolerance_cached đủ 144 lượt. Kiểm kê từng entry của Full ZIP và lý do ở selection_inventory.json; các hash tệp đã chọn ở source_manifest.json.
