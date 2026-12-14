# Phần mở rộng (Stretch) · Lab Day 27 · MSHV 2A202603646

Toàn bộ mã nằm trong `stretch/` và chỉ đọc dữ liệu, không ghi vào `results/`. Kết quả JSON và PNG nằm trong `stretch/out/`. Mỗi script đều tự kiểm tra lại: với ngưỡng mặc định, đường cong trộn tái lập phải khớp `results/cp5_mixing.json` trong sai số 1e-6. Lệnh chạy, tính từ gốc repo:

```bash
.venv/bin/python stretch/tune_trust.py                              # ST1 trên data/my_data
.venv/bin/python stretch/tune_trust.py --data tests/fixtures/P1     # (và P2) để kiểm tra tính tổng quát
.venv/bin/python stretch/hard_mining.py [--data tests/fixtures/P1]  # ST2
.venv/bin/python stretch/stress_recipe.py                           # kiểm chứng build_v2_recipe (thêm)
.venv/bin/python stretch/report_extras.py                           # số đo cơ chế trích dẫn trong REPORT.md
```

## ST1 · Hiệu chỉnh ngưỡng Label Trust từ 60 mẫu kiểm tay (`stretch/tune_trust.py`)

**Cách làm.** Quét lưới `min_iou` ∈ {0,30; 0,35; …; 0,90} × `min_score` ∈ {0,30; …; 0,90} × `max_ghosts` ∈ {0; 1; 2}, tổng cộng 507 điểm. Một điểm được xem là đạt khi `clean_precision_kept ≥ 0,98` trên tập kiểm tay. Trong các điểm đạt, chọn điểm **giữ được nhiều mẫu nhất**. Nếu hoà, chọn điểm gần ngưỡng mặc định nhất (0,60; 0,55; 0), rồi đến `max_ghosts` nhỏ hơn. Script cũng báo cận dưới Wilson 95 % của Precision, vì 60 mẫu kiểm tay là ít.

| Dữ liệu | Điểm đạt | Ngưỡng được chọn | Giữ lại | Precision kiểm tay (Wilson 95 %) | Vùng phẳng (số mẫu giữ tối đa, `max_ghosts=0`) |
|---|---|---|---|---|---|
| MSHV | 169/507 | (0,60; 0,55; 0), trùng mặc định | 444 | 44/44 = 1,000 (≥ 0,920) | 63 điểm: IoU 0,30–**0,60**, score 0,30–0,70 |
| P1 | 169/507 | (0,60; 0,55; 0) | 417 | 41/41 = 1,000 (≥ 0,914) | 90 điểm: IoU 0,30–0,75, score 0,30–0,70 |
| P2 | 169/507 | (0,60; 0,55; 0) | 444 | 44/44 = 1,000 (≥ 0,920) | 72 điểm: IoU 0,30–0,65, score 0,30–0,70 |

**Recall đêm mưa ở CP5 thay đổi bao nhiêu?** Không đổi (Δ = 0 ở mọi α), vì ngưỡng tối ưu trùng ngưỡng mặc định và giữ đúng 444 mẫu như cũ.

Phát hiện quan trọng hơn nằm ở hai chỗ khác:

1. **Ràng buộc chỉ thực sự "cắn" trên trục `max_ghosts`.** Mọi điểm có `max_ghosts ≥ 1` đều trượt, Precision chỉ còn 0,875–0,97. Lý do: mẫu sạch có IoU cao và score từ 0,72 trở lên, còn mẫu lỗi thì có IoU gần 0 hoặc hộp rỗng. Vì vậy `min_iou` và `min_score` có cả một vùng phẳng rộng.
2. **Bỏ ràng buộc thì CP5 sụp.** Điểm giữ nhiều mẫu nhất khi không xét Precision là (0,60; 0,55; `max_ghosts=2`). Điểm này giữ 488 mẫu, nhưng 3/47 mẫu kiểm tay là bẩn (Precision 0,936). Đưa thêm 44 mẫu vật ma vào lô trộn khiến Recall đêm mưa giảm ở mọi α:

| α | 0,10 | 0,20 | 0,30 | 0,45 | 0,65 |
|---|---|---|---|---|---|
| Ngưỡng mặc định / tối ưu | 0,783 | 0,917 | 0,933 | 0,967 | 1,000 |
| Bỏ ràng buộc (`max_ghosts=2`) | 0,667 | 0,667 | 0,700 | 0,750 | 0,800 |

Tại α\* (chọn với `max_day_drop = 0,04`), Recall đêm mưa rơi từ 0,967 xuống **0,800** trên dữ liệu MSHV. Trên P1 là 0,950 → 0,833, trên P2 là 0,967 → 0,850. Mỗi mẫu vật ma có đặc trưng "có người" rõ nhưng nhãn 0, nên chỉ ~9 % nhiễu nhãn cũng đủ kéo ngưỡng của head về phía bỏ sót.

**Khuyến nghị.** Giữ `max_ghosts = 0`. Ngưỡng `min_iou = 0,60` mặc định nằm **sát mép trên** của vùng phẳng trên dữ liệu MSHV: lên 0,65 là bắt đầu mất mẫu sạch (444 → 443 → 441 …). Nếu verifier ngoài thực tế nhiễu hơn (jitter hộp lớn hơn), nên dùng điểm giữa vùng phẳng, khoảng (0,45; 0,50), để có biên an toàn. Ý tưởng này được đưa vào `build_v2_recipe` dưới dạng an toàn một chiều: chỉ **siết** ngưỡng khi Precision kiểm tay < 0,98, không bao giờ nới lỏng dựa trên 60 mẫu.

Hình `stretch/out/fig_st1_trust_grid.png` là bản đồ số mẫu giữ lại theo (min_iou, min_score), có đánh dấu điểm mặc định và điểm được chọn.

## ST2 · Tuyển chọn mẫu khó tiết kiệm ngân sách (`stretch/hard_mining.py`)

**Cách làm.**

- Kho tổng hợp đã làm sạch giống hệt CP5: 338 mẫu gen đã lọc và 407 mẫu sim Targeted DR, tổng 745 mẫu.
- `det-v1` (chỉ học trên train thật) chấm `p` cho từng mẫu.
- **Hard-mining** giữ 372 mẫu (50 %) có `|p − 0,5|` nhỏ nhất. **Ngẫu nhiên** giữ 372 mẫu, lặp 20 lần với seed 0–19, rồi báo trung bình ± độ lệch chuẩn.
- Mọi đường cong dùng `make_same_budget_mix`, nên tổng trọng số luôn bằng `len(y_train)` (**cùng ngân sách**).
- Ngoài lưới α của CP5, tôi quét thêm lưới mịn 0,00–0,85 bước 0,05.
- Đối chứng thêm `hard_mix`: chọn mẫu khó bằng một head đã thấy dữ liệu đêm mưa (head trộn ở α = 0,30) thay vì `v1`.

| Tập 50 % (MSHV) | Tỷ lệ nhãn 1 | Tỷ lệ gen / sim | `|p−0,5|` TB | α\* (lưới CP5) → NR / F1 ngày | NR tốt nhất khi F1 & Recall ngày giảm ≤ 2 / ≤ 4 điểm (lưới mịn) |
|---|---|---|---|---|---|
| Hard-mining (`v1`) | 0,497 | 0,46 / 0,54 | 0,170 | 0,45 → 0,933 / 0,951 | 0,933 / 0,967 |
| Hard-mining (`hard_mix`) | 0,505 | 0,42 / 0,58 | 0,317 | 0,30 → 0,967 / 0,938 | 0,933 / 0,967 |
| Ngẫu nhiên (TB 20 lần) | 0,498 | 0,45 / 0,55 | 0,296 | 0,45 (19/20 lần) → 0,964 / 0,938 | 0,932 / 0,968 |
| Kho đầy đủ 100 % | 0,501 | 0,45 / 0,55 | 0,295 | 0,45 → 0,967 / 0,938 | 0,967 / 0,967 |

Đường cong theo α trên dữ liệu MSHV (Recall đêm mưa / F1 ban ngày):

| α | 0,10 | 0,20 | 0,30 | 0,45 | 0,65 | 0,85 |
|---|---|---|---|---|---|---|
| Hard-mining `v1` | 0,750 / 0,967 | 0,867 / 0,959 | 0,917 / 0,954 | 0,933 / 0,951 | 0,967 / 0,930 | 1,000 / 0,876 |
| Ngẫu nhiên (TB ± std) | 0,783±0,009 / 0,967 | 0,913±0,007 / 0,960 | 0,927±0,008 / 0,953 | 0,967±0,000 / 0,937 | 0,988±0,012 / 0,917 | 1,000 / 0,852 |

**Kết luận.**

1. **Ở cùng α, hard-mining theo `v1` kém ngẫu nhiên về Recall đêm mưa** (−4,6 điểm ở α = 0,20) nhưng giữ F1 ban ngày tốt hơn (+1,4 điểm ở α = 0,45; +2,4 điểm ở α = 0,85) và ECE thấp hơn (0,032 so với 0,046 ở α = 0,45). `v1` chỉ học từ 12 khung đêm mưa, nên "mẫu gần biên" của nó là những mẫu mà đặc trưng đêm mưa còn yếu. Chúng ít dạy hướng kênh mưa hơn, nên tác dụng giống như một α nhỏ hơn.
2. **Hard-mining không đẩy được biên Pareto.** Ở panel phải của `stretch/out/fig_st2_hard_vs_random.png` (Recall đêm mưa theo F1 ban ngày, lưới mịn), cả bốn tập nằm trên cùng một đường. Ở mức cho phép giảm 2 điểm, hard-mining đạt 0,933, ngẫu nhiên 0,932, còn kho đầy đủ 0,967. Nghĩa là **cắt 50 % theo độ bất định của `v1` không tiết kiệm được ngân sách mà không mất gì**. Kho đầy đủ vẫn tốt nhất khi ràng buộc ngày chặt.
3. **Kết quả phụ thuộc dữ liệu.** Trên dữ liệu MSHV, hard-mining ở α\* kém ngẫu nhiên (0,933 so với 0,964). Trên P1 và P2 thì nhỉnh hơn (0,967 so với 0,947; 0,983 so với 0,968). Khi ràng buộc ngày chặt (≤ 2 điểm), chênh lệch chỉ trong khoảng ±1,2 điểm và đổi dấu tuỳ bộ: MSHV 0,933 / 0,932, P1 0,900 / 0,908, P2 0,950 / 0,938 (hard / ngẫu nhiên). Tôi không khuyến nghị dùng hard-mining theo `v1` cho `det-v2`. Nếu cần tiết kiệm ngân sách, nên chấm độ bất định bằng một model đã thấy miền đích, ví dụ head trộn. Nhưng `hard_mix` cũng chỉ dịch điểm hoạt động (Recall cao hơn ở α nhỏ, F1 ngày thấp hơn) chứ không vượt biên.

## Thêm · Kiểm chứng `build_v2_recipe` trên 72 kịch bản khó có test ẩn riêng (`stretch/stress_recipe.py`)

**Vì sao cần.** Bản xem trước của `evaluate.py` chấm `build_v2_recipe` ngay trên `real_val`, mà công thức (sau cross-fit) lại học cả val. Vì vậy con số 14,9/15 trên P1/P2 là **lạc quan và không dùng làm bằng chứng**.

**Cách dựng.**

- Gọi trực tiếp `data/generate.py`, không sửa file này, để sinh 9 kiểu kịch bản × 8 seed:
  - `N0_normal`: bình thường.
  - `E_noise`: 50 % ảo giác, 30 % trùng, 40 mẫu rò rỉ.
  - `E_sim`: sim lệch nặng hơn, thêm 12 % khung có NaN/Inf và gai nhiễu ±14/±19, tức là **lọt qua** `max_abs = 20`.
  - `E_drop`: dropout 0,40.
  - `E_rain`: dịch miền mưa 1,4 và dropout 0,32.
  - `E_imb` / `E_imb2`: gen chỉ còn 30 % / 12 % mẫu dương; `E_imb2` còn bỏ 60 % mẫu dương của train thật.
  - `E_day`: tín hiệu ban ngày yếu đi 40 %, nên nhóm ngày rất nhạy với báo động giả.
  - `E_flip`: lật âm thầm 12 % nhãn gen, verifier không thấy.
- Mỗi kịch bản có một **tập test ẩn sinh từ seed khác**.
- Điểm được tính bằng đúng công thức `_score_one` của `evaluate.py`: F1 đêm mưa, phạt F1 ngày so với `v1`, phạt ECE.

| Kịch bản (TB 8 seed) | `build_v2_recipe` | Quy trình CP5 chuẩn (`select_mix_ratio` 0,04 + `calibrate_decision_threshold`) |
|---|---|---|
| N0_normal | 98,8 % | 90,1 % |
| E_noise | 90,5 % | 79,9 % |
| E_sim | 95,2 % | 84,8 % |
| E_drop | 95,9 % | 79,8 % |
| E_imb | 97,0 % | 93,7 % |
| E_day | 87,4 % | 18,8 % |
| E_rain | 98,1 % | 77,6 % |
| E_flip | 97,1 % | 84,0 % |
| E_imb2 | 96,7 % | 85,1 % |
| **Toàn bộ 72 bộ** | **95,2 % (thấp nhất 64,3 %)** | **77,1 % (thấp nhất 0 %)** |

**Quá trình đi đến công thức.** Các thử nghiệm dưới đây đều chạy trên bộ kịch bản này, không dùng dữ liệu MSHV để chọn:

- Chọn α và ngưỡng bằng công thức điểm của bài chấm, thay cho FPR ≤ 5 % và mức cho phép 4 điểm: 76 % → khoảng 94 %.
- Cross-fit 2 fold rồi refit trên train+val: thêm khoảng 2–3 điểm. Chỉ chọn trên val mà không refit đạt 92,2 % trên 56 bộ, có refit đạt 94,7–95,6 %.
- Giới hạn α ≤ 0,40 và đặt biên an toàn F1 ngày 0,01.
- Đã thử nhưng **bỏ** vì không hơn mức nhiễu (±2 điểm giữa các cách chia fold): bootstrap kỳ vọng điểm, trung hoà kênh có tương quan giả, lọc MAD cho sim, lọc nhất quán nhãn, nhiều bản DR, lưới L2.

Phân tích ngưỡng oracle cho thấy với α ≈ 0,2 và ngưỡng tốt nhất trên test, điểm đạt khoảng 99 %. Như vậy phần còn mất chủ yếu do nhiễu khi chọn trên val (120 khung đêm mưa, 360 khung ban ngày), không phải do họ model.

**Giới hạn.** Các kịch bản E\* do tôi tự dựng từ cùng bộ sinh, nên gói Release thật có thể khác. Công thức không gắn cứng tham số theo MSHV, mọi lựa chọn đều làm trên val của từng gói. Dù vậy, kịch bản nhóm ngày nhạy báo động giả (`E_day`) vẫn là điểm yếu nhất.
