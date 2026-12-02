# Đo độ rộng và sự thu hẹp vết nứt bê tông

**Hoàng Thị Thạnh — 2413219**, Khoa học dữ liệu, Trường Đại học Bách khoa — ĐHQG TP.HCM.
Đề tài: *Ứng dụng thuật toán đo độ rộng vết nứt và đánh giá sự phục hồi của vết nứt*.

Một **Thuật toán 2** có hai cấu hình **Alg2-L** (cận Lipschitz) và **Alg2-LC** (bổ sung cận lõm khi hợp lệ). Thuật toán 1 tính độ rộng tại điểm và được Thuật toán 2 gọi. Không có thí nghiệm đối chiếu Alg1 tại p0 với MANwidth trong bộ nộp này. p0 vẫn thuộc dữ liệu hình học để xác định miền S.

- **RQ1:** hiệu quả L/LC trên 72 đầu vào cố định, ở ngân sách 129 và trần 4.097 lần gọi.
- **RQ2:** đối chiếu Alg2-LC và MANwidth trên 15.895 bản ghi đạt dung sai.
- **RQ3:** thu hẹp theo thời gian trên F = 2.070 vị trí đủ sáu thời điểm; CCR trên C = 1.984 vị trí có hai độ rộng ban đầu dương.

MANwidth là số đo đối chiếu; gap tối ưu hóa không bao gồm toàn bộ sai khác phân đoạn và quy tắc đo. Thu hẹp vết nứt bề mặt không chứng minh phục hồi cơ tính. Triển khai binary64 không chứng nhận sai số làm tròn bằng số học khoảng.

Phần cá nhân gồm triển khai Alg2 thống nhất, quy trình miền con lồi S và đoạn G, thiết kế/triển khai thực nghiệm và phân tích RQ1–RQ3. Alg1 dựa trên bản thảo của các tác giả; mã hình học và phân đoạn có phần kế thừa notebook nhóm; dữ liệu và MANwidth từ krkCMd. Không nhận toàn bộ pipeline YOLO hoặc mã nhóm là đóng góp cá nhân. Xem [ghi nhận nguồn](docs/ATTRIBUTION.md).

## Thư mục

```text
code/          solver, hình học, chạy thực nghiệm, phân tích, verify và cấu hình
results/       kết quả chính thức, hai RQ1, retry, độ nhạy, hình học toàn tập
figures/       24 hình nội dung được báo cáo hiện tại gọi
data/         CSV nguồn nén và một trọng số tinh chỉnh cần cho tái suy luận mẫu
verification/  nguồn đối chứng đĩa tròn và lịch sử 220 trạng thái
docs/          giao thức, kiểm kê, bảng tham chiếu, hash và kiểm tra phiên đóng gói
report/        nơi đặt PDF hoàn thiện sau này
```

Không cần Git LFS. NPZ hình học 163.487.239 byte được chia thành 10 phần tối đa 16 MiB, ghép lại **đúng byte/hash gốc** trước khi chạy. Các JSONL/CSV lớn được gzip không mất bản ghi. Không dùng ZIP bàn giao nguyên khối. [Manifest](docs/source_manifest.json) mô tả từng tệp, hash nguồn và cách khôi phục.

## Cài đặt và bắt đầu

Môi trường thực nghiệm gốc: Python 3.13.7; NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, Matplotlib 3.10.7, Shapely 2.1.2, Numba 0.68.1, llvmlite 0.50.0. Đây là phiên bản ghi trong hồ sơ gốc, không phải tuyên bố đã cài mới trên mọi máy. Chi tiết kiểm tra phiên đóng gói ở [VALIDATION.md](docs/VALIDATION.md).

Từ gốc repo, trong môi trường Python của bạn:

```bash
python -m pip install -r requirements.txt
python code/workspace.py init outputs/review
python code/workspace.py exec outputs/review verify_algorithms.py
python code/workspace.py exec outputs/review verify_geometry.py
python code/workspace.py exec outputs/review verify_nonconvex_limit.py
```

`init` kiểm tra hash và khôi phục đầu vào vào một thư mục mới. `exec` chạy mã được sao chép tại đó; kết quả mới ở `outputs/review/results/`, hình ở `outputs/review/Images/revision/`, bảng ở `outputs/review/Sections/generated/`. Lệnh từ chối khởi tạo đè thư mục đã có. Dùng workspace mới để lặp lại, hoặc tiếp tục workspace đang dùng khi chủ động muốn cập nhật đầu ra thử. Thư mục outputs được bỏ qua trong Git.

Phân tích lại từ kết quả đã lưu, không giải lại toàn bộ:

```bash
python code/workspace.py exec outputs/review analyze_results.py --application results/application_final --rq1 results/rq1_budget_cached
python code/workspace.py exec outputs/review extend_analysis.py
python code/workspace.py exec outputs/review make_report_tables.py
python code/workspace.py exec outputs/review check_repository.py
python code/workspace.py exec outputs/review plot_results.py
python code/workspace.py exec outputs/review plot_distributions.py
```

Tạo lại các hình toán học, sơ đồ, lịch sử huấn luyện và minh họa hình học:

```bash
python code/workspace.py exec outputs/review plot_algorithms.py
python code/workspace.py exec outputs/review plot_method_diagrams.py
python code/workspace.py exec outputs/review plot_training.py
python code/workspace.py exec outputs/review plot_real_geometry.py
```

`compare_8_test_patches_4x4.png` là hình nhóm lưu sẵn; không có đủ tập kiểm tra/nhãn và mã dựng hình này trong bộ bàn giao để tuyên bố tạo lại nó. Hình khác có chương trình tương ứng; khả năng chạy và bước thực sự đã chạy được phân biệt trong VALIDATION.

Tính lại từ hình học đã chuẩn bị (ví dụ giới hạn **một** đầu vào, không phải kết quả chính thức mới):

```bash
python code/workspace.py exec outputs/review run_experiments.py --geometry results/geometry --config code/application_numba_config.json --out results/smoke_lc --lc-only --limit 1
```

Bỏ `--limit 1` và đổi `--out` để tính toàn tập khi thực sự cần. Các cấu hình application/retry/rq1 và danh sách ID được giữ tại `code/` và `results/rq1_selection/`. `finalize_application.py` hợp bản chạy initial và 7 retry; đã giữ cả hai nguồn nén để kiểm tra chính xác cách hợp. `run_sensitivity.py` tái tính 120 lượt trên 24 ID và ghi vào workspace; không cần chạy để đọc kết quả độ nhạy hiện có.

## Kết quả theo câu hỏi

| Nội dung | Tệp/thư mục trong repo |
|---|---|
| Kết quả LC chính thức, mọi trạng thái/cận tại điểm | `results/application_final/results.jsonl.gz`, `merge_audit.json` |
| Nguồn hợp và cấu hình retry | `results/application_numba/`, `results/application_retry/`, `results/retry_ids.json` |
| Hai thực nghiệm L/LC đã tối ưu cache | `results/rq1_budget_cached/`, `results/rq1_tolerance_cached/` |
| ID và cách chọn 72/24 trường hợp | `results/rq1_selection/`, `code/select_rq1.py` |
| RQ2 | `results/analysis/rq2_summary.csv`, `largest_differences.csv`; hình `paired_width_differences.png` |
| RQ3 và độ nhạy thống kê | `results/analysis/trajectory_summary.csv`, `interval_summary.csv`, `thresholds.tex` trong `docs/table_reference/`, bảng bỏ ảnh; hình CCR/width/weighting |
| Độ nhạy solver | `results/sensitivity/`, `results/analysis/algorithm_sensitivity_summary.csv` |
| Kiểm chứng đã lưu trước đóng gói | `results/verification/`; các tệp này là bằng chứng lịch sử, không tự xem là lần chạy mới |
| Bảng đang dùng trong ZIP hiện tại | `docs/table_reference/` (9 bảng, không chứa toàn bộ nguồn LaTeX) |

## Dung sai và trạng thái

Chính thức: epsilon = 0,25 px, eta = 0,1 px, 1 px = 3,96875 µm; bỏ 10% mỗi đầu đoạn; ngân sách ngoài 257, trong 200.000 lần chia. Retry đã định trước giữ cùng S/G/dung sai, tăng ngân sách ngoài lên 1.025 và trong lên 1.000.000. RQ1 dùng 129 hoặc 4.097. Các cặp độ nhạy là (epsilon, eta) = (0,125; 0,05) và (0,5; 0,1) px.

`converged`: đạt dung sai; `budget`: hết ngân sách ngoài; `point_budget`: phép gọi tại điểm hết ngân sách; `resolution`/`point_resolution`: giới hạn phân giải số; `invalid_bounds`/`constant_inconsistent`: phát hiện cận không nhất quán. Hình học có trạng thái riêng trong geometry.csv, không được thay thất bại bằng độ rộng 0. L đạt 24/72 và 64/72; LC đạt 72/72 ở cả hai RQ1. Thời gian là thời gian thực thi trên máy có tải nền, không phải benchmark phần cứng độc lập.

## Dữ liệu và giới hạn chạy lại

Dữ liệu gốc: [krkCMd v1.1](https://doi.org/10.5281/zenodo.14568863), [bài mô tả](https://doi.org/10.1038/s41597-025-04485-z). Repo giữ đủ CSV, hình học chuẩn bị, 24 patch minh họa và một trọng số tinh chỉnh để kiểm tra các mức dưới đây. Không khẳng định Zenodo chứa cache riêng của nhóm hoặc trọng số tinh chỉnh.

| Mức chạy lại | Đầu vào và giới hạn |
|---|---|
| Kiểm chứng hình học nhanh | Có đủ mã và fixture |
| Phân tích RQ1–RQ3 từ kết quả | Có đủ bản ghi, lựa chọn và cấu hình |
| Tính lại từ S/G | Có hình học **toàn bộ** 15.895 miền hợp lệ, cả Q/lỗ/p0 và metadata của 19.098 bản ghi |
| Tạo hình học từ mask | Có mã; toàn tập còn cần 36 cache mask riêng của nhóm, không có link tải đã xác minh trong repo. Danh sách/hash ở `results/geometry/geometry_audit.json`. Chỉ 24 mẫu minh họa có mask kèm theo |
| Tái suy luận YOLO | Có 24 patch và trọng số; mã kiểm tra 8 patch ở Stage 1/6, hai quy ước màu. Không đủ TIFF/nhãn để tái tạo toàn bộ dataset, đánh giá lại 46 ảnh hoặc huấn luyện lại |

Khi có cache mask ngoài repo, dùng `prepare_geometry.py --masks <thu_muc_mask> --csv data/krkCMd_table.csv --out results/rebuilt_geometry` qua `workspace.py exec`. Không thay cache bằng roi_crack_boundaries đã bỏ lỗ.

Suy luận mẫu cần cài thêm `requirements-inference.txt`; các phiên bản được lưu từ thực nghiệm gốc. Chạy `run_inference_check.py`, rồi `analyze_color_sensitivity.py` qua wrapper. Mã phân biệt `legacy_rgb_array`/`correct_bgr_array`; không tự đổi quy ước cache chính thức. Lần đóng gói không huấn luyện lại hoặc chạy lại toàn bộ suy luận. `audit_training.py` chỉ có thể đọc lại trọng số tinh chỉnh được giữ; log nền đã lưu đủ để vẽ hình huấn luyện, nhưng trọng số nền không được kèm.

Chưa có ánh xạ đầy đủ ảnh–mẫu vật lý để suy luận độc lập; phân tích hiện tại là mô tả, không dùng CI/ANOVA làm kết luận ở cấp mẫu bê tông.

PDF cuối chưa được tải. Xem [report/README.md](report/README.md). Không có giấy phép mới áp lên mã/dữ liệu kế thừa; giữ repo private để kiểm tra trước khi quyết định chia sẻ.
