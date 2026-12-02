# Đầu vào ngoài bộ mã

Ảnh gốc và dữ liệu công bố: [krkCMd v1.1](https://doi.org/10.5281/zenodo.14568863). Tệp CSV đầy đủ đã được giữ nén trong repo; không cần tải TIFF để đọc kết quả hoặc tính lại từ S/G.

Cache mask riêng của nhóm không đồng nhất với dữ liệu Zenodo. Theo bàn giao, vị trí trên máy là `D:\workspace\source_audit\masks_readonly`. Danh sách 36 tên tệp, SHA-256, model, confidence và mức logodds nằm trong `results/geometry/geometry_audit.json`. Chưa có link tải cache riêng đã được xác minh trong phiên này; muốn tái tạo toàn tập từ mask phải cung cấp các tệp khớp hash qua nguồn riêng. Không thay bằng cache biên đã bỏ lỗ.

Mã `extract_illustration_samples.py --patches <thu_muc_patch> --masks <thu_muc_mask>` cần cache patch/mask ngoài repo để chọn lại mẫu. Repo đã giữ 24 patch được chọn, selection và mask tương ứng nên các hình minh họa hiện có không phụ thuộc bước trích lại này.

Không có đầy đủ nhãn/tập 46 ảnh để đánh giá lại mô hình; không có cấu trúc ảnh–mẫu vật lý đầy đủ để kiểm định độc lập ở cấp mẫu. Chỉ một trọng số tinh chỉnh đã chọn được giữ; không có trọng số nền để tái suy luận so sánh hai mô hình trên tập kiểm tra. Hình so sánh tám patch là hình nhóm lưu sẵn.
