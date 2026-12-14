"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    # B2 fix: clip each side length before multiplying.
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    widths = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return widths * heights


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    intersection = np.hstack([np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])])
    inter = box_area(intersection)
    area_a, area_b = box_area(a), box_area(b)
    union = area_a + area_b - inter
    valid = (area_a > 0) & (area_b > 0) & (union > 0)
    return np.divide(inter, union, out=np.zeros_like(inter), where=valid)


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    verifier = np.asarray(gen_pack["verifier_boxes"])
    scores = np.asarray(gen_pack["verifier_scores"])
    prompt = np.asarray(gen_pack["prompt_boxes"])
    ghost_count = np.asarray(gen_pack["ghost_count"])
    missing = (scores < min_score) | (box_area(verifier) <= 0)
    iou = box_iou(prompt, verifier)
    low_iou = ~missing & (iou < min_iou)
    ghost = ~missing & ~low_iou & (ghost_count > max_ghosts)
    keep = ~(missing | low_iou | ghost)
    total, kept = len(keep), int(keep.sum())
    return keep, {
        "total": total,
        "kept": kept,
        "retention_rate": kept / total if total else 0.0,
        "dropped_missing": int(missing.sum()),
        "dropped_low_iou": int(low_iou.sum()),
        "dropped_ghost": int(ghost.sum()),
    }


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    kept_a = np.asarray(keep_mask, dtype=bool)[np.asarray(audit_mask, dtype=bool)]
    clean = np.asarray(audit_is_clean).astype(int) == 1
    kept = int(kept_a.sum())
    precision = float(clean[kept_a].mean()) if kept else 0.0
    rejected_dirty = ~kept_a[~clean]
    return {
        "kept_in_audit": kept,
        "clean_precision_kept": precision,
        "dirty_rejection_recall": float(rejected_dirty.mean()) if rejected_dirty.size else 1.0,
        "residual_noise_rate": 1.0 - precision if kept else 0.0,
    }
