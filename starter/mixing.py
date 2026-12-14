"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head

from .audit import _binary_prf
from .curation import dedup_and_decontaminate
from .label_trust import audit_filter_quality, filter_label_trust
from .sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool


_ALPHA_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
_TH_GRID = np.round(np.arange(0.10, 0.905, 0.01), 2)
_DC_MARGIN = 0.01
_ECE_CAP = 0.05
_N_FOLDS = 2
_GEN_IOU_GRID = (0.60, 0.65, 0.70, 0.75, 0.80)
_GEN_SCORE_GRID = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_bin = int(m.sum())
        if n_bin:
            # B4 fix: weight each bin by its share of the samples.
            ece += (n_bin / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return ece


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha must be in [0.0, 0.95]")
    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y)
    B = len(real_y)
    n_synth = len(synth_y)
    if alpha <= 0.0 or n_synth == 0:
        return real_X.copy(), real_y.copy(), np.ones(B)

    X = np.vstack([real_X, synth_X])
    y = np.concatenate([real_y, synth_y])
    weights = np.concatenate([np.full(B, 1.0 - alpha), np.full(n_synth, alpha * B / n_synth)])
    return X, y, weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows = sorted(sweep_rows, key=lambda row: row["alpha"])
    baseline = rows[0]
    base_recall = baseline["day_clear_recall"]
    base_guard = baseline.get("day_clear_f1", base_recall)
    min_guard = base_guard - max_day_drop
    min_recall = base_recall - max_day_drop

    eligible, rejected = [], []
    for row in rows:
        recall = row["day_clear_recall"]
        guard = row.get("day_clear_f1", recall)
        if guard + 1e-12 >= min_guard and recall + 1e-12 >= min_recall:
            eligible.append(row)
        else:
            rejected.append(float(row["alpha"]))

    best_recall = max(row["night_rain_recall"] for row in eligible)
    selected = next(row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9)
    selected_recall = selected["day_clear_recall"]
    return {
        "selected_alpha": float(selected["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_guard),
        "selected_night_rain_recall": float(selected["night_rain_recall"]),
        "selected_day_clear_f1": float(selected.get("day_clear_f1", selected_recall)),
        "selected_day_clear_recall": float(selected_recall),
        "eligible_alphas": [float(row["alpha"]) for row in eligible],
        "rejected_alphas": rejected,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    slice_ids = np.asarray(slice_ids)
    night = slice_ids == 3
    day_neg = (slice_ids == 0) & (y_true == 0)
    night_true = y_true[night]
    rows = []
    for th in np.round(0.15 + 0.05 * np.arange(15), 2):
        pred = y_prob >= th
        night_metrics = _binary_prf(night_true, pred[night])
        fpr = float(pred[day_neg].mean()) if day_neg.any() else 0.0
        rows.append({
            "threshold": float(th),
            "night_rain_f1": night_metrics["f1"],
            "night_rain_recall": night_metrics["recall"],
            "day_clear_fpr": fpr,
        })

    feasible = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not feasible:
        min_fpr = min(row["day_clear_fpr"] for row in rows)
        feasible = [row for row in rows if row["day_clear_fpr"] == min_fpr]

    best_f1 = max(row["night_rain_f1"] for row in feasible)
    tied = [row for row in feasible if best_f1 - row["night_rain_f1"] <= 1e-9]
    return min(tied, key=lambda row: round(abs(row["threshold"] - 0.5), 2))


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    return _binary_prf(y, pred)["f1"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # Newton updates with a weak prior centered at the identity calibration.
    design = np.column_stack([z, np.ones_like(z)])
    prior = np.array([1.0, 0.0])
    ridge = np.diag([1e-3, 1e-6])
    params = prior.copy()
    for _ in range(50):
        p = _sigmoid(design @ params)
        grad = design.T @ (p - y) + ridge @ (params - prior)
        hessian = (design.T * (p * (1.0 - p))) @ design + ridge
        step = np.linalg.solve(hessian, grad)
        params -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(np.clip(params[0], 0.05, 20.0)), float(params[1])


def _stratified_folds(y_va: np.ndarray, sl_va: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(y_va), dtype=int)
    for slice_id in np.unique(sl_va):
        for label in (0, 1):
            idx = np.flatnonzero((sl_va == slice_id) & (y_va == label))
            rng.shuffle(idx)
            fold[idx] = np.arange(len(idx)) % k
    return fold


def _stricter_trust_keep(gen_pack: dict, audit: tuple) -> np.ndarray:
    # Siết dần ngưỡng (lỏng -> chặt): trả về mặt nạ đầu tiên đạt precision >= 0.98 trên tập kiểm tay,
    # nếu không ngưỡng nào đạt thì giữ mặt nạ của cặp chặt nhất (vòng lặp kết thúc ở cặp cuối).
    for min_iou in _GEN_IOU_GRID:
        for min_score in _GEN_SCORE_GRID:
            keep, _ = filter_label_trust(gen_pack, min_iou=min_iou, min_score=min_score, max_ghosts=0)
            quality = audit_filter_quality(keep, *audit)
            if quality["clean_precision_kept"] >= 0.98 and quality["kept_in_audit"] >= 5:
                return keep
    return keep


def _curate_gen(gen_pack: dict, real_val_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep, _ = filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)
    if "audit_mask" in gen_pack and "audit_is_clean" in gen_pack:
        audit = (gen_pack["audit_mask"], gen_pack["audit_is_clean"])
        quality = audit_filter_quality(keep, *audit)
        if quality["kept_in_audit"] > 0 and quality["clean_precision_kept"] < 0.98:
            keep = _stricter_trust_keep(gen_pack, audit)

    embs = np.asarray(gen_pack["emb"], dtype=float)
    labels = np.asarray(gen_pack["label"], dtype=int)
    mask, _ = dedup_and_decontaminate(embs, keep, real_val_X)
    return embs[mask], labels[mask]


def _adapt_sim(
    sim_embs: np.ndarray, sim_labels: np.ndarray, real_unlabeled_nr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    clean, labels, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(clean) < 10 or len(real_unlabeled_nr) < 10:
        return clean[:0], labels[:0]
    gap = estimate_real_gap(clean, real_unlabeled_nr)
    return apply_targeted_dr(clean, gap, seed=12), labels


def _select_threshold(
    y: np.ndarray, p: np.ndarray, day: np.ndarray, night: np.ndarray, base_dc: float,
) -> tuple[float, float]:
    y_dc, p_dc = y[day], p[day]
    y_nr, p_nr = y[night], p[night]
    ece_penalty = 5.0 * max(0.0, expected_calibration_error(y, p) - _ECE_CAP)
    scores = []
    for th in _TH_GRID:
        nr_f1 = _f1(y_nr, p_nr >= th)
        dc_f1 = _f1(y_dc, p_dc >= th)
        nr_score = np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0)
        dc_penalty = 12.0 * max(0.0, base_dc - 0.025 + _DC_MARGIN - dc_f1)
        scores.append(nr_score - dc_penalty - ece_penalty)
    best = np.argmax(np.asarray(scores) - 1e-4 * np.abs(_TH_GRID - 0.5))
    return float(_TH_GRID[best]), float(scores[best])


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).

    Chiến lược
        Lọc nhãn và khử trùng lặp dữ liệu sinh, rồi làm sạch và thích nghi dữ liệu mô phỏng.
        Dùng hai fold phân tầng theo lát cắt và lớp để hiệu chuẩn Platt và chọn tỷ lệ trộn
        cùng ngưỡng theo F1 đêm mưa, F1 ban ngày và ECE. Huấn luyện lại với toàn bộ dữ liệu
        thật đã gán nhãn rồi gộp hệ số Platt vào đầu phân loại.
    """
    X_tr, X_va = np.asarray(real_train_X, dtype=float), np.asarray(real_val_X, dtype=float)
    y_tr, y_va = np.asarray(real_train_y, dtype=int), np.asarray(real_val_y, dtype=int)
    _sl_tr, sl_va = np.asarray(real_train_slices, dtype=int), np.asarray(real_val_slices, dtype=int)
    real_unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)
    sim_embs, sim_labels = np.asarray(sim_embs, dtype=float), np.asarray(sim_labels, dtype=int)
    gen_pack = {key: np.asarray(values) for key, values in gen_pack.items()}

    gen_X, gen_y = _curate_gen(gen_pack, X_va)
    sim_X, sim_y = _adapt_sim(sim_embs, sim_labels, real_unlabeled_nr)
    synth_X, synth_y = np.vstack([gen_X, sim_X]), np.concatenate([gen_y, sim_y])
    fold = _stratified_folds(y_va, sl_va, _N_FOLDS)
    day, night = sl_va == 0, sl_va == 3
    if len(y_va) < 20 or not np.any(night & (y_va == 1)) or not day.any():
        head = train_detector_head(*make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, 0.2))
        return {"w": head.w, "b": head.b, "threshold": 0.5}

    # Compare day-clear F1 with the head trained on real training data alone.
    base = train_detector_head(X_tr, y_tr)
    base_dc = _f1(y_va[day], base.predict_proba(X_va[day]) >= 0.5)
    best_key = (-np.inf, 0.0)
    for alpha in _ALPHA_GRID:
        # Predict each validation row with a head that did not train on it.
        z = np.empty(len(y_va), dtype=float)
        for k in range(_N_FOLDS):
            held_out = fold == k
            real_X = np.vstack([X_tr, X_va[~held_out]])
            real_y = np.concatenate([y_tr, y_va[~held_out]])
            head = train_detector_head(*make_same_budget_mix(real_X, real_y, synth_X, synth_y, alpha))
            z[held_out] = X_va[held_out] @ head.w + head.b
        A, C = _fit_platt(z, y_va)
        th, score = _select_threshold(y_va, _sigmoid(A * z + C), day, night, base_dc)
        key = (round(score, 6), -alpha)
        if key > best_key:
            best_key = key
            best_alpha, best_th, best_A, best_C = alpha, th, A, C

    # Refit on all labeled real rows and fold calibration into the head.
    real_X, real_y = np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va])
    head = train_detector_head(*make_same_budget_mix(real_X, real_y, synth_X, synth_y, best_alpha))
    return {
        "w": best_A * head.w,
        "b": float(best_A * head.b + best_C),
        "threshold": float(best_th),
        "alpha": float(best_alpha),
        "platt": (float(best_A), float(best_C)),
    }
