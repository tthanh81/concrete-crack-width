# Giao thức thực nghiệm — 30/11/2026

Hướng MANwidth–Alg2-L–Alg2-LC đã được chốt. Các quyết định dưới đây là lựa chọn kỹ thuật có thể kiểm tra, không yêu cầu chọn lại hướng nghiên cứu.

- Đầu vào: 36 cache mask notebook chung, conf=.25, logodds=0. Hợp mặt nạ và giữ lỗ; không dùng cache biên đã bỏ lỗ.
- Ghép duy nhất Series–Gridline–Stage; lưu đồng thời source_mask, TIFF nội bộ và Image CSV. Chọn đoạn giao có trung điểm gần tâm vạch nhất, rồi đoạn dài hơn; không dùng MANwidth để chọn hình học.
- Cố định S cho từng bản ghi; G bỏ 10% ở mỗi đầu S∩Gridline, t0=.5, Lf=D*V/rG; B là độ rộng dải nhỏ nhất theo các pháp tuyến cạnh S.
- Dung sai chính epsilon=.25px, eta=.1px, 1px=3.96875µm; lưu hai cận và trung điểm riêng. Thất bại không được đổi thành 0.
- RQ1: 72 bản ghi, CSV Image=1 ở mỗi Series, mỗi Stage chọn thứ hạng 20/50/80% theo B, rồi record_id. Không chọn theo kết quả solver. Cập nhật 03/12: thực nghiệm chính chạy đến cùng dung sai, không áp trần số lần gọi bên ngoài; giữ 200.000 lần chia hướng tại điểm, không bị chạm trong lượt mới. Cả L/LC đều 72/72. Hai thí nghiệm có trần 129/4097 được giữ riêng như hồ sơ lịch sử. Cùng hình học, hằng số, backend; đổi thứ tự L/LC theo parity record_id. JIT warmup ngoài timing. Thời gian trên CPU có tải nền là số đo thực thi, không phải benchmark phần cứng độc lập.
- RQ2/RQ3: LC trên mọi miền hợp lệ; chỉ retry budget failures cùng hình học/dung sai với trần 1025/inner1,000,000. Kết quả retry tách và hợp có provenance.
- P: các bản ghi đạt dung sai có MANwidth. F: vị trí đủ sáu Stage cả hai cách đo. C: F và cả hai độ rộng ban đầu dương. Giữ CCR âm; không suy diễn cơ tính.
- RQ2: chênh lệch có dấu/tuyệt đối/RMS/phân vị theo Series/Stage, không gọi là sai số so với ground truth.
- RQ3: độ rộng, giảm tuyệt đối, CCR, cả năm khoảng; Gridline/Image; ngưỡng >20/>50µm ở cả hai cách đo; bỏ từng Image. Không CI/ANOVA/kiểm định khi cấp mẫu và độc lập chưa xác minh.

## Quy ước màu

Notebook chung đưa mảng PIL RGB trực tiếp vào loader NumPy theo quy ước BGR. Tái chạy 8 mảnh gần như trùng cache (IoU tối thiểu xấp xỉ .9999996), còn chuyển BGR đúng quy ước làm thay đổi mặt nạ. Thí nghiệm chính giữ cache Q cố định để đánh giá tối ưu và đối chiếu quy trình đã xác định; không âm thầm thay Q. Mã hỗ trợ kiểm tra cả hai quy ước và lưu nhạy màu. Giới hạn này phải nêu trong báo cáo; chưa xác nhận độ chính xác vật lý/tổng quát hóa của toàn bộ hệ thống ảnh.
