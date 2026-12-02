# Kiểm tra ngày 02/12/2026

Phân biệt hồ sơ gốc 30/11 trong `results/verification/` với lần kiểm tra đóng gói mới trong `docs/validation_20261202/` và `docs/validation_runs.json`. Các lệnh bên dưới chạy trên Windows bằng Python 3.13.7 với môi trường thư viện đã có của đồ án; không cài mới để xác minh hướng dẫn pip trên một máy sạch.

Đã thực hiện từ bản đóng gói được khôi phục vào workspace riêng:

- Kiểm tra cú pháp tất cả chương trình Python; import solver, hình học, phân tích và backend qua các lệnh thực thi; không thay công thức, cấu hình hoặc ngân sách.
- Khởi tạo workspace: kiểm tra hash mọi tệp được chọn; giải nén gzip và ghép NPZ đúng hash nguồn. Nguồn và kết quả chính thức vẫn giữ nguyên.
- `verify_algorithms.py`: 21 nhóm kiểm tra, gồm nghiệm giải tích, 220 trạng thái đĩa tròn, cận trên 200 fixture hàm lõm, trạng thái ngân sách và trường hợp biên.
- `verify_geometry.py`: 7 fixture hình học; `verify_nonconvex_limit.py`: phản ví dụ cho việc bỏ giả thiết lồi.
- `verify_compiled_backend.py`: so Python/Numba trên 100 bản ghi tham chiếu (444 phép đánh giá tại điểm), đối chiếu cận, góc, trạng thái và số phép tính. Không xem sự khớp binary64 là chứng nhận số học khoảng.
- `analyze_results.py`, `extend_analysis.py`: chạy lại phân tích từ 15.895 kết quả LC; kiểm tra độc lập 48 trung bình Series–Stage, tập F=2.070, C=1.984, đổi đơn vị và trung điểm.
- `make_report_tables.py`, `check_repository.py`: cả 9 bảng sinh lại khớp văn bản hiện tại sau chuẩn hóa khoảng trắng, gồm toàn bộ số liệu, caption ngắn và nhãn cặp dung sai. Câu RQ2 được đối chiếu với mean có dấu khoảng 58,82 µm và mean half-gap khoảng 0,393 µm. Không sửa ZIP báo cáo.
- Tạo lại hình bằng `plot_results.py`, `plot_distributions.py`, `plot_algorithms.py`, `plot_method_diagrams.py`, `plot_training.py`, `plot_real_geometry.py` ở workspace riêng. Mọi chương trình chạy thành công; không tuyên bố ảnh mới có hash giống ảnh bàn giao vì môi trường render/metadata có thể khác.
- `run_experiments.py --limit 1 --lc-only`: tính lại một đầu vào từ hình học chuẩn bị bằng cấu hình chính; không chạy lại toàn tập.
- `finalize_application.py`: hợp lại nguồn initial và bảy retry, đối chiếu JSONL chính thức đúng byte và merge_audit đúng nội dung.
- `audit_profile_alignment.py --csv data/krkCMd_table.csv`: chạy lại kiểm tra 24 profile từ patch/CSV đã giữ.
- Quét chữ ký khóa/token và đường dẫn máy riêng trong Python; không phát hiện chữ ký được quét. Không xem quét mẫu chuỗi là chứng minh tuyệt đối không có bí mật.

Hai lỗi đóng gói được phát hiện và sửa trước push: workspace chưa sao chép chín bảng tham chiếu; bộ lọc CSV loại nhầm hai log huấn luyện mà plot_training cần. Sau lỗi thứ nhất đã khởi tạo lại và chạy chuỗi kiểm tra từ đầu; sau lỗi thứ hai đã kiểm tra một lần init mới khôi phục đủ hai log, rồi chạy lại bước tạo hình bị ảnh hưởng và các bước còn lại. Lần thử lỗi thứ hai được ghi riêng trong validation_attempts.json; validation_runs.json ghi chuỗi đã vượt qua. Không sửa hành vi tính toán để vượt kiểm tra.

`verify_outer_cache.py` không được chạy lại trong lượt đóng gói; giữ kết quả lịch sử 144 lượt và nguồn uncached đầy đủ để người đọc tự đối chiếu. Không chạy lại độ nhạy 120 lượt, hai RQ1 toàn bộ, toàn tập LC, huấn luyện YOLO hoặc suy luận YOLO trong nhiệm vụ tổ chức repo. Chỉ kiểm tra import các thư viện suy luận, không gọi đó là tái suy luận. Hình so sánh tám patch và số đánh giá 46 ảnh là kết quả nhóm lưu sẵn, chưa được đánh giá lại ở đây.

Chưa kiểm tra cài đặt từ đầu trên máy sạch; thư mục masks toàn tập/nhãn test còn ngoài repo như README nêu. Các kiểm chứng này không xác nhận độ chính xác vật lý, độc lập cấp mẫu hoặc phục hồi cơ tính.

Git attributes giữ nguyên byte khi clone trên Windows/Unix. Trước commit, mọi blob nguồn được chọn đều được so SHA-256 trực tiếp trong Git index với manifest. Chỉ bỏ dòng trắng thừa cuối chín bảng tham chiếu; nội dung so bảng chuẩn hóa khoảng trắng không đổi.


# Kiểm tra cập nhật RQ1 ngày 03/12/2026

Lượt mới có đủ 144 kết quả hoàn thành; không dùng giới hạn ngoài 4.097. Chi tiết tại [RQ1_UPDATE_20261203.md](RQ1_UPDATE_20261203.md), hồ sơ tại validation_20261203/. Đã khởi tạo workspace mới, kiểm tra hash, sinh lại đủ 9 bảng và chạy check_repository.py; chỉ bảng RQ1 đổi nội dung. Đã chạy lại check_rq1_complete.py từ bản nguồn khôi phục. PDF mới biên dịch 66 trang, không thiếu khóa trích dẫn hoặc nhãn; 13 mục tài liệu tham khảo giữ nguyên. Các giới hạn của kiểm chứng số và dữ liệu trong phần lịch sử vẫn áp dụng.
