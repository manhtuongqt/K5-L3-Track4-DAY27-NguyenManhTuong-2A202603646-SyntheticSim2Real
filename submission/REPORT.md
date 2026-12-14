# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603646
- **Họ và tên:** Nguyễn Mạnh Tường
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng ảo** (dự đoán chia theo khung cao hơn chia theo cảnh khoảng +15 đến +35 điểm %). Lý do: nhãn gắn theo cảnh và các khung của cùng một cảnh có chung đặc trưng bối cảnh tĩnh. Khi khung kề nhau nằm ở cả train lẫn val, model học thuộc bối cảnh thay vì học tín hiệu người/xe. Đêm mưa chỉ có rất ít cảnh train nên mức thổi phồng ở lát cắt này lớn nhất. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa sẽ tăng **ít hơn hẳn** so với khi trộn dữ liệu đã lọc, có thể gần như không tăng. Lý do: khoảng 30 % mẫu bị lỗi nhãn đi theo hướng ngược tín hiệu (thiếu vật nhưng nhãn 1, vật ma nhưng nhãn 0), nên chúng kéo trọng số của kênh mưa về phía sai. Recall ban ngày ít bị ảnh hưởng (dự đoán giảm dưới 2 điểm %) vì kênh ban ngày vẫn do dữ liệu thật quyết định, nhưng F1 ban ngày có thể giảm nhẹ. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** Lặp lại các khung cũ không thêm cảnh mới: tập train đêm mưa chỉ có 2 cảnh, nên bản sao mang cùng bối cảnh và cùng nhiễu. ESS Kish sẽ thấp hơn nhiều so với số lượt danh nghĩa (dự đoán dưới 1/3). Recall đêm mưa có thể tăng một chút nhờ trọng số lớn, nhưng kém xa việc có nhiều mẫu mới thật sự độc lập. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | **Nhiễu khớp thống kê log thật (Targeted DR)** sẽ tốt hơn rõ rệt. Dự đoán Recall đêm mưa tăng ít nhất +25 điểm % so với sim gốc. Lý do: sim gốc lệch thang đo, lệch tâm và thiếu dropout. Căn mean/std theo từng kênh về phần không bị rớt của log thật, rồi thêm dropout đúng tỷ lệ, sẽ đưa phân phối về gần dữ liệu thật. DR quá rộng (78 % dropout, ±340 %) xoá gần hết tín hiệu, nên model học nhiễu. Kết quả có thể tệ ngang hoặc tệ hơn sim gốc, và còn làm giảm Recall ban ngày. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Chỉ số cảnh báo là **F1 ban ngày (`day_clear_f1`)**, cụ thể là Precision ban ngày, cùng với `day_clear_recall` so với α = 0. Dự đoán: ở α = 0,85, Recall đêm mưa vẫn cao nhưng F1 ban ngày giảm vượt ngưỡng bảo vệ 4 điểm % vì báo động giả tăng. Đường `corrupted_synth_test_recall` sẽ tiếp tục đi lên và che mất hiện tượng này. ECE trên val thật cũng có thể tăng. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0,989**, đêm mưa `night_rain` = **0,567**, `macro_recall` = **0,881**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0,909**, độ thổi phồng `optimism_gap` = **+0,342** (+34,2 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  - **Điểm tổng che lỗi.** Recall tổng đạt 0,905, F1 tổng đạt 0,908. Lý do là đêm mưa chỉ có 120/612 khung val (19,6 %), còn ban ngày chiếm 360 khung với Recall 0,989. Một lát cắt nhỏ hỏng nặng nên gần như không kéo điểm tổng xuống. Chỉ `per_slice` mới cho thấy Recall đêm mưa 0,567 và F1 0,618.
  - **Chia theo khung thổi phồng ca hiếm.** Nhãn được gán theo cảnh, và các khung cùng một cảnh rất giống nhau: cosine trung bình giữa khung cùng cảnh là 0,724, còn giữa hai cảnh khác nhau chỉ khoảng 0,000 (`stretch/out/report_extras.json`). Bản chia đúng chỉ có 2 cảnh, tức 12 khung đêm mưa, trong train. Bản chia sai có 88 khung của cả 22 cảnh, vì mỗi cảnh để 4 khung ở train và 2 khung ở val. Với bản chia sai, 93,2 % khung đêm mưa trong val có láng giềng gần nhất trong train thuộc **cùng cảnh** (cosine 0,759). Với bản chia đúng, tỷ lệ này là 0 %. Model đã thấy "anh em ruột" của chính khung đang được chấm, nên Recall tăng lên 0,909 dù khả năng tổng quát hoá sang cảnh mới vẫn chỉ ở mức 0,567.
  - **Kiểm tra rò rỉ.** Bản chia sai dùng chung 216/216 cảnh, nên `leaked_val_ratio` = 1,0. Bản chia đúng và `group_scene_split(seed=42)` đều có 0 cảnh dùng chung.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Có 60 mẫu được kiểm tay (`audit_mask`). Theo thứ tự ưu tiên loại trừ, mỗi mẫu chỉ bị tính vào một nguyên nhân. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 196 (65 thiếu vật, 65 lệch hộp, 66 vật ma), còn 444 (69,4 %) | Precision mẫu sạch trên tập kiểm tay = **1,000** (44/44 mẫu giữ lại đều sạch, cận dưới Wilson 95 % là 0,92). Tỷ lệ loại đúng mẫu bẩn = 1,000. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 106 (19 rò rỉ sang val với cosine ≥ 0,95; 87 gần trùng), còn **338** | Khử rò rỉ chạy trước khử trùng. Nếu giữ 19 mẫu gần như chép lại khung val, điểm val sẽ bị thổi phồng giống CP1. Bước chọn theo ngân sách bất định giữ 140/338 mẫu. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215,3** | So với số lượt danh nghĩa = 852 (chỉ 25,3 %). Nhóm 12 khung đêm mưa nhân ×15 có ESS riêng đúng bằng 12. |

- **Vì sao oversample bị trần ESS.** Nhân trọng số không tạo thông tin mới. 12 khung đêm mưa đến từ 2 cảnh, nên dù nhân ×15 thì model vẫn chỉ thấy 2 bối cảnh và 2 nhãn cảnh. Công thức Kish phạt đúng điều này: ESS bằng 215, so với 852 lượt danh nghĩa. Đo cùng ngân sách trên val thật: oversample ×15 nâng Recall đêm mưa từ 0,567 lên 0,717, còn dữ liệu tổng hợp đã lọc ở α\* đạt 0,967 (`baselines_same_budget` trong `cp5_mixing.json`).

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0,206**, khoảng cách chuẩn L2 `mean_l2_gap` = **7,79**. Bước làm sạch loại 13/420 khung lỗi render: 9 khung NaN/Inf và 4 khung có gai nhiễu |x| > 20.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

| Cấu hình (0,70 thật + 0,30 sim) | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---|---|---|
| `real_only` | 0,567 | 0,989 | 0,970 |
| `raw_sim` | 0,517 | 0,556 | 0,604 |
| `wide_dr` | 0,700 | 0,994 | 0,973 |
| `targeted_dr` | **0,933** | 0,978 | 0,946 |

  - **Vì sao `raw_sim` thất bại.** Thứ nhất là lệch thang đo. So với log thật, sim gốc có độ lệch chuẩn ở kênh mưa gấp 3,54 lần, tâm kênh mưa lệch 2,66, còn kênh ban ngày bị nén (0,35 lần) và dịch tâm 1,31. Thứ hai là thiếu dropout: sim có 0 % phần tử bằng 0, trong khi log thật có 20,6 %. Head học trên sim gốc vì thế bị lệch hẳn. Chuẩn trọng số kênh ban ngày rơi từ 3,48 (`real_only`) xuống 0,42, nên Recall ban ngày chỉ còn 0,556. Kênh mưa chỉ được 0,38, nên Recall đêm mưa (0,517) còn thấp hơn cả khi không dùng sim. Một head chỉ học trên sim gốc đạt 0 % Recall đêm mưa trên dữ liệu thật.
  - **Vì sao `wide_dr` quá rộng làm hại đặc trưng.** `wide_dr` xoá 77,9 % phần tử. Hệ số co giãn U(−2,4; 4,4) làm đảo dấu 34,9 % phần tử, cộng thêm độ dịch có σ = 3,4 lần độ lệch chuẩn. Tín hiệu vẫn còn ở mức kỳ vọng nên không kéo model sai hướng như sim gốc, và Recall ban ngày vẫn ổn. Nhưng mỗi mẫu gần như chỉ còn nhiễu, nên head trộn chỉ học được chuẩn trọng số kênh mưa 0,59, ngang `real_only` (0,60). Kết quả là chỉ cứu thêm 13 điểm % (0,700). Targeted DR căn mean/std theo từng kênh về phần chưa bị rớt của log thật, rồi áp dropout đúng 20,6 % (đo được 19,9 % phần tử bằng 0). Nhờ vậy trọng số kênh mưa lên 2,32 mà kênh ban ngày vẫn giữ 2,80, và Recall đêm mưa tăng **+41,7 điểm %** so với sim gốc (0,517 → 0,933). Mức này vượt ngưỡng +25 điểm % mà vẫn giữ Recall ban ngày 0,978.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,45**. Các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): **0,65 và 0,85**. Ở hai mức này F1 ban ngày lần lượt là 0,920 và 0,842, đều dưới mức tối thiểu 0,930 (gốc 0,970 − 0,04). Riêng α = 0,65 vẫn qua ràng buộc Recall ban ngày (0,956 ≥ 0,949) nhưng trượt F1, nên chỉ có ràng buộc F1 mới bắt được việc Precision ban ngày đang giảm.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,65** (FPR ban ngày = **0,050**), sai số hiệu chuẩn `ECE` = **0,042**. Ở ngưỡng 0,65, `det-v2` đạt F1 đêm mưa 0,957 (Precision 0,982, Recall 0,933) và F1 ban ngày 0,947 (`candidate_v2.json`).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`, ngưỡng 0,5):
  - `v1` (`α = 0`): đêm mưa = **0,567**, F1 ban ngày = **0,970**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0,483**, F1 ban ngày = **0,775**.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0,967**, F1 ban ngày = **0,938**.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành?
  - Tập bẫy gồm 240 mẫu lấy từ chính kho tổng hợp dùng để huấn luyện (`cur_X[:240]`) và chỉ 60 khung val thật. Nó đo mức model khớp với phân phối và thậm chí với từng mẫu nó đã học, chứ không đo khả năng nhận người thật trong mưa.
  - Vì vậy đường này tăng gần như đơn điệu theo α và đạt đỉnh ở **α = 0,65** (Recall 0,966). Đúng ở α này F1 ban ngày trên dữ liệu thật đã còn 0,920, thấp hơn ngưỡng bảo vệ 0,930, và α = 0,65 nằm trong `rejected_alphas`. Nếu phát hành theo thước đo bẫy, ta sẽ chọn một model báo động giả nhiều ban ngày mà không hề biết.
  - Thước đo phát hành phải là tập thật, chia theo cảnh, không trùng nguồn với dữ liệu huấn luyện, và báo theo từng lát cắt.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? Mọi hậu quả dưới đây được đo lại trên dữ liệu MSHV bằng `stretch/report_extras.py`, với bản lỗi gốc được thay tạm vào module:

| Lỗi | Vị trí | Bản sai | Hậu quả đo được |
|---|---|---|---|
| **B1** | `audit.optimism_gap` | Tính `honest − leaky` (ngược dấu) | Độ thổi phồng ra −0,342 thay vì +0,342. Báo cáo sẽ nói chia theo khung là "bi quan" và che mất rò rỉ cảnh. |
| **B2** | `label_trust.box_area` | Nhân chiều rộng × chiều cao không chặn ở 0 | Hai số âm nhân thành diện tích dương. Có 23 cặp hộp rời nhau được IoU > 0, trong đó 1 cặp đạt IoU ≥ 0,60. Vì vậy một mẫu lệch hộp lọt qua cổng (giữ 445 thay vì 444). |
| **B3** | `sim_adapt.channel_mean_std` | Một mean/std chung cho cả 32 kênh | Targeted DR không sửa được lệch thang đo riêng từng kênh. Recall đêm mưa rơi từ 0,933 xuống 0,417, Recall ban ngày từ 0,978 xuống 0,783. |
| **B4** | `mixing.expected_calibration_error` | Trung bình đều qua các bin | Tại α\*, ECE ra 0,074 thay vì 0,042, vì các bin giữa rất thưa (11–14 mẫu) lại được tính ngang bin 238 mẫu. Model bị đánh giá là kém hiệu chuẩn, vượt mốc 0,06, dù thực tế đạt. |

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng chiều và đúng biên độ.** Đã dự đoán +15 đến +35 điểm %, thực đo +34,2 (0,567 → 0,909). Cơ chế được xác nhận bằng số đo: 93,2 % khung đêm mưa trong val của bản chia sai có láng giềng gần nhất cùng cảnh. Điều tôi chưa nêu trong dự đoán là bản chia sai còn đưa thêm 20 cảnh đêm mưa vào train (22 cảnh so với 2).
  2. **Đúng một nửa.** Đã đoán Recall đêm mưa tăng ít, thực tế còn tệ hơn: trộn bừa ở α = 0,30 cho 0,483, **thấp hơn cả `v1`** (0,567), trong khi bản đã lọc đạt 0,933. Phần ban ngày tôi đoán sai: F1 ban ngày rơi 19,5 điểm (0,970 → 0,775), không phải "giảm nhẹ". Nguyên nhân là lô trộn bừa còn chứa sim gốc chưa DR, có tâm kênh ban ngày lệch 1,31 (cùng cơ chế làm `raw_sim` ở CP4 có Recall ban ngày 0,556), cộng với 66 mẫu vật ma có đặc trưng dương mạnh nhưng nhãn 0.
  3. **Đúng.** ESS bằng 215 trên 852 lượt danh nghĩa (25,3 %, dưới ngưỡng 1/3 đã đoán). Oversample chỉ nâng Recall đêm mưa lên 0,717, so với 0,967 khi dùng dữ liệu tổng hợp đã lọc ở cùng ngân sách. Dữ liệu của tôi có 12 khung đêm mưa (2 cảnh) chứ không phải 24 như đề bài.
  4. **Đúng về Targeted DR, sai về `wide_dr`.** Targeted DR đạt 0,933, tức +41,7 điểm so với sim gốc. Tôi đã đoán `wide_dr` "tệ ngang hoặc tệ hơn sim gốc và làm giảm Recall ban ngày", nhưng thực tế `wide_dr` đạt 0,700, hơn sim gốc 0,517, và Recall ban ngày vẫn 0,994. Lý do: nhiễu rộng có kỳ vọng hệ số co giãn bằng 1 nên không kéo model sai hướng như lệch thang đo của sim gốc. Nó chỉ "vô ích" (trọng số kênh mưa 0,59 ≈ `real_only`), còn sim gốc thì "có hại".
  5. **Đúng.** Ở α = 0,85, Recall đêm mưa đạt 1,000 nhưng F1 ban ngày rơi 12,8 điểm (0,842) và Recall ban ngày rơi 8,3 điểm (0,906). Ngay từ α = 0,65, F1 ban ngày đã giảm 5,0 điểm trong khi Recall ban ngày chỉ giảm 3,3 điểm, nên F1 (tức Precision) là chỉ số cảnh báo sớm nhất. ECE tăng từ 0,042 (α\*) lên 0,062 / 0,061. Đường bẫy vẫn báo 0,96 và che mất cả hai tín hiệu này.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. **Tập test mới, chưa dùng để chọn.** Val đã được dùng để chọn α\* và ngưỡng, nên con số 0,957 trên val có thể lạc quan. Cần phát lại (replay) log đêm mưa thật của các **cảnh chưa từng thấy**, chia theo `scene_id` và báo cáo theo từng lát cắt kèm khoảng tin cậy bootstrap theo cảnh.
  2. **Cổng phát hành theo lát cắt**, đặt trước khi chạy: F1 đêm mưa ≥ 0,90; F1 ban ngày không giảm quá 2,5 điểm so với `v1`; FPR ban ngày ≤ 5 %; ECE ≤ 0,06. Nếu bất kỳ lát cắt nào trượt thì chặn phát hành. Không dùng tập có ảnh sinh làm thước đo.
  3. **Kiểm thử vòng kín** trong simulator đã hiệu chỉnh bằng Targeted DR: kịch bản người đi bộ băng qua đường trong mưa, đo khoảng cách phanh và tỷ lệ phanh gấp do báo động giả ban ngày.
  4. **Chạy shadow mode** song song `v1` trên robot thật trước khi chuyển hẳn. Giám sát drift của `dropout_p` và `mean_l2_gap` trên log mới, vì nếu tỷ lệ rớt tín hiệu thay đổi thì phải ước lượng lại Targeted DR.

## 7. Bổ sung · Thử thách mở `build_v2_recipe`

- **Công thức** (cuối `starter/mixing.py`):
  1. Lọc Label Trust, chỉ cho phép siết ngưỡng chặt hơn nếu tập kiểm tay báo Precision < 0,98; sau đó khử rò rỉ và khử trùng.
  2. Làm sạch sim rồi áp Targeted DR.
  3. Cross-fit 2 fold phân tầng (theo lát cắt × nhãn) trên val. Với mỗi α ∈ {0; 0,05; …; 0,40}, lấy logit out-of-fold rồi hiệu chuẩn Platt. Chọn (α, ngưỡng) bằng chính công thức điểm của bài chấm, kèm biên an toàn: F1 ban ngày chặt hơn 0,01, ECE ≤ 0,05.
  4. Huấn luyện lại trên train + toàn bộ val ở α\*, rồi gộp hệ số Platt vào (w, b).
  Trên dữ liệu MSHV, công thức chọn α\* = 0,10, ngưỡng 0,47, Platt (A = 1,55; C = −0,28).
- **Kiểm chứng trung thực.** Bản xem trước của `evaluate.py` (14,9/15) chấm ngay trên val, mà công thức đã học cả val, nên con số này **lạc quan, không dùng làm bằng chứng**. Thay vào đó, `stretch/stress_recipe.py` sinh 72 bộ dữ liệu khó hơn (9 kiểu kịch bản × 8 seed). Mỗi bộ có **tập test ẩn sinh riêng**, và điểm được tính bằng đúng công thức chấm. Kết quả: điểm trung bình **95,2 %** (thấp nhất 64,3 %), so với 77,1 % (thấp nhất 0 %) của quy trình CP5 chuẩn (`stretch/out/stress_recipe.json`). Chi tiết ở `submission/STRETCH.md`.
