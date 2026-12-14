# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn):
  - **Claude Code** (model Claude Opus 5.5) là trợ lý chính. Nó đọc toàn bộ repo, soạn 5 dự đoán ở mục 1 **trước khi chạy** pipeline (commit `CP0: predictions` có trước mọi commit mã), viết đặc tả cho từng hàm, review diff, chạy thí nghiệm, thiết kế `build_v2_recipe` và soạn bản nháp `REPORT.md` / `STRETCH.md` từ số liệu trong `results/` và `stretch/out/`.
  - **Codex CLI** (model `gpt-6.1-sol`) viết mã theo đặc tả của Claude: các hàm trong `starter/`, sửa B1–B4, `build_v2_recipe`, và các script `stretch/`. Mỗi lượt đều được review và yêu cầu sửa lại khi chưa đạt.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...):
  - Cài đặt các hàm CP1–CP5 đúng hợp đồng trong docstring và sửa 4 lỗi cài sẵn.
  - Dựng bộ kịch bản kiểm thử khó hơn để chọn công thức cho thử thách mở.
  - Viết script phân tích để mọi con số trong báo cáo đều **tái lập được bằng lệnh**, không chép tay.
  - Tôi chịu trách nhiệm giải thích mọi dòng trong `starter/` và mọi số liệu trong báo cáo. Các số liệu đều lấy từ `results/*.json` (sinh bởi `python run.py all`) hoặc `stretch/out/*.json`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. **Mã do AI viết có lỗi, phát hiện khi review, các test công khai không bắt được.**
     - Bản đầu của `sanitize_sim_pool` ép nhãn sim sang `float` (`np.asarray(sim_labels, dtype=float)`).
     - `audit_filter_quality` so sánh `audit_is_clean == 1` trực tiếp. Khi đầu vào là list Python, phép so sánh này trả về một giá trị `False` duy nhất, nên Precision bị tính sai.
     - Nhiều hàm không `np.asarray` đầu vào.
     Cả 18 test công khai vẫn **đạt** với bản lỗi, vì test chỉ truyền mảng NumPy. Tôi yêu cầu sửa, rồi chạy lại từng hàm với input là list để xác nhận.
  2. **Điểm xem trước của `evaluate.py` không đáng tin cho thử thách mở.** Bản xem trước chấm `build_v2_recipe` ngay trên `real_val`, mà công thức sau cross-fit lại học cả val, nên con số 14,9/15 lạc quan. Vì vậy tôi không dùng nó. Tôi dựng 72 bộ dữ liệu khó hơn, mỗi bộ có **tập test ẩn sinh từ seed khác** (`stretch/stress_recipe.py`), và chấm bằng đúng công thức của `evaluate.py`. Kết quả: 95,2 %, so với 77,1 % của quy trình CP5 chuẩn.
  3. **Một ý tưởng của AI bị số đo bác bỏ.** Claude cho rằng nút thắt là tương quan giả trên kênh ban ngày của dữ liệu sinh và đề xuất "trung hoà" các kênh đó. Phép thử oracle (xoá hẳn kênh 0–9 của dữ liệu tổng hợp) cho điểm tối đa 99,0 %, so với 98,8 % khi không xoá. Như vậy ý tưởng không có tác dụng và đã bị bỏ khỏi công thức. Cũng trong quá trình này, tôi đo được cùng một cấu hình cho 94,5 % hoặc 96,6 % tuỳ cách chia fold ngẫu nhiên. Vì thế mọi chênh lệch dưới khoảng 2 điểm đều được xem là nhiễu, không phải cải thiện.
  4. **Hậu quả của B1–B4 được đo lại có đối chứng.** `stretch/report_extras.py` thay tạm bản lỗi gốc vào module rồi đo trên dữ liệu MSHV. Trước khi báo số, script `assert` rằng bản đã sửa tái lập đúng `results/cp4_sim_adapt.json` (Recall đêm mưa 0,933) và `results/cp5_mixing.json` (ECE 0,042) trong sai số 1e-6. Các script `stretch/` cũng tự kiểm tra rằng đường cong trộn tái lập khớp `results/cp5_mixing.json`.
  5. **Đối chiếu tay với ví dụ trong docstring.** ESS = 1180²/2980 = 467,25. IoU của [0,0,10,10] và [5,0,15,10] = 50/150 = 1/3. Với ví dụ của `check_scene_leakage` (train [10,10,11], val [10,12,12,13]) thì `shared = 1`, `ratio = 0,25`. Với ví dụ `slice_metrics` (100 mẫu Recall 0,9 và 10 mẫu Recall 0,4) thì `overall ≈ 0,855`, `macro = 0,65`. Tất cả đều khớp khi chạy thử.
