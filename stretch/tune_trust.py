"""ST1 · Hiệu chỉnh ngưỡng tin cậy nhãn từ tập kiểm tay rồi đo tác động ở CP5.

Chạy từ gốc repo: .venv/bin/python stretch/tune_trust.py [--data DIR]
"""
from __future__ import annotations

from pathlib import Path
from statistics import NormalDist
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np

from lib.io import load_pack, write_json
from starter.label_trust import audit_filter_quality, filter_label_trust
from starter.mixing import select_mix_ratio
from stretch.common import (
    MAX_DAY_DROP, check_cp5_reference, cp5_pool, data_arg, output_path, pyplot, sweep,
)

GRID = np.round(np.arange(0.30, 0.901, 0.05), 2)
DEFAULT = (0.60, 0.55, 0)
MIN_PRECISION = 0.98
THRESHOLD_KEYS = ("min_iou", "min_score", "max_ghosts")


def scan_trust(gen_pack: dict) -> list[dict]:
    audit_mask = gen_pack["audit_mask"].astype(bool)
    clean = gen_pack["audit_is_clean"] == 1
    rows = []
    for ghosts in (0, 1, 2):
        for iou in GRID:
            for score in GRID:
                keep, report = filter_label_trust(gen_pack, iou, score, ghosts)
                quality = audit_filter_quality(keep, audit_mask, clean)
                precision = quality["clean_precision_kept"]
                count = quality["kept_in_audit"]
                rows.append({
                    "min_iou": float(iou), "min_score": float(score), "max_ghosts": ghosts,
                    "kept_total": report["kept"],
                    "kept_in_audit": count,
                    "clean_precision_kept": precision,
                    "dirty_rejection_recall": quality["dirty_rejection_recall"],
                    "dirty_kept_in_audit": int((keep[audit_mask] & ~clean).sum()),
                    "feasible": count > 0 and precision >= MIN_PRECISION,
                })
    return rows


def ranking(point: dict) -> tuple:
    distance = abs(point["min_iou"] - DEFAULT[0]) + abs(point["min_score"] - DEFAULT[1])
    return -point["kept_total"], round(distance, 2), point["max_ghosts"]


def with_wilson_bound(point: dict) -> dict:
    n = point["kept_in_audit"]
    lower = None
    if n > 0:
        p = (n - point["dirty_kept_in_audit"]) / n
        z = NormalDist().inv_cdf(0.975)
        center = p + z**2 / (2 * n)
        radius = z * (p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5
        lower = max(0.0, (center - radius) / (1 + z**2 / n))
    return {**point, "wilson_95_lower": lower}


def trust_plateau(rows: list[dict], chosen: dict) -> dict:
    points = [row for row in rows if row["max_ghosts"] == 0 and row["kept_total"] == chosen["kept_total"]]
    ious = [point["min_iou"] for point in points]
    scores = [point["min_score"] for point in points]
    iou_edges = min(ious, default=None), max(ious, default=None)
    score_edges = min(scores, default=None), max(scores, default=None)
    return {
        "count": len(points),
        "min_iou_min": iou_edges[0], "min_iou_max": iou_edges[1],
        "min_score_min": score_edges[0], "min_score_max": score_edges[1],
        "default_on_iou_edge": DEFAULT[0] in iou_edges,
        "default_on_score_edge": DEFAULT[1] in score_edges,
    }


def plot_trust_grid(rows: list[dict], chosen: dict | None, path: Path) -> None:
    plt = pyplot()
    from matplotlib.patches import Patch, Rectangle

    zero_ghosts = [row for row in rows if row["max_ghosts"] == 0]
    counts = np.array([row["kept_total"] for row in zero_ghosts]).reshape(len(GRID), len(GRID))
    step = GRID[1] - GRID[0]
    extent = (GRID[0] - step / 2, GRID[-1] + step / 2) * 2
    fig, ax = plt.subplots(figsize=(7.6, 6.1), layout="constrained")
    image = ax.imshow(counts, origin="lower", extent=extent, cmap="viridis")
    for row in zero_ghosts:
        if not row["feasible"]:
            corner = (row["min_score"] - step / 2, row["min_iou"] - step / 2)
            ax.add_patch(Rectangle(corner, step, step, facecolor="none", edgecolor="0.2",
                                   hatch="///", linewidth=0))
    ax.scatter(DEFAULT[1], DEFAULT[0], s=180, facecolors="none", edgecolors="#14213d",
               linewidths=2, label="Mặc định")
    if chosen is not None:
        ax.scatter(chosen["min_score"], chosen["min_iou"], s=85, marker="x", color="#ff6b57",
                   linewidths=2.5, label=f"Được chọn (max_ghosts={chosen['max_ghosts']})")
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="0.85", edgecolor="0.2", hatch="///", label="Không đạt điều kiện"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set(title="Số mẫu giữ lại theo ngưỡng (max_ghosts=0)", xlabel="min_score", ylabel="min_iou",
           xticks=GRID[::2], yticks=GRID[::2])
    fig.colorbar(image, ax=ax, label="Số mẫu giữ lại")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def cp5_effect(pack, data: Path, chosen: dict | None, unconstrained: dict) -> dict:
    *mix_data, _ = cp5_pool(pack)
    default_rows = sweep(*mix_data)
    check_cp5_reference(data, default_rows)
    effect = {
        "max_day_drop": MAX_DAY_DROP,
        "default": {"sweep": default_rows, "selection": select_mix_ratio(default_rows, MAX_DAY_DROP)},
        "tuned": None,
    }
    delta_key = "per_alpha_delta_night_rain_recall"
    for name, point in (("tuned", chosen), ("unconstrained", unconstrained)):
        if point is None:
            continue
        *mix_data, _ = cp5_pool(pack, {key: point[key] for key in THRESHOLD_KEYS})
        rows = sweep(*mix_data)
        effect[name] = {
            "sweep": rows,
            "selection": select_mix_ratio(rows, MAX_DAY_DROP),
            delta_key: [
                {"alpha": before["alpha"], "delta": after["night_rain_recall"] - before["night_rain_recall"]}
                for before, after in zip(default_rows, rows, strict=True)
            ],
        }
    effect[delta_key] = effect["tuned"][delta_key] if effect["tuned"] is not None else []
    return effect


def print_summary(default: dict, chosen: dict | None, unconstrained: dict, effect: dict) -> None:
    print(f"{'Ngưỡng':<16} {'IoU':>5} {'Score':>5} {'Ma':>3} {'Giữ':>5} {'Audit':>5} "
          f"{'Bẩn':>4} {'Precision':>9} {'Wilson':>7} {'α*':>5} {'NR recall':>9} {'DC F1':>7}")
    for label, point, key in (
        ("Mặc định", default, "default"),
        ("Được chọn", chosen, "tuned"),
        ("Không ràng buộc", unconstrained, "unconstrained"),
    ):
        if point is None:
            print("Không có ngưỡng đạt điều kiện.")
            continue
        selection = effect[key]["selection"]
        bound = point["wilson_95_lower"]
        wilson = f"{bound:.3f}" if bound is not None else "—"
        print(f"{label:<16} {point['min_iou']:5.2f} {point['min_score']:5.2f} {point['max_ghosts']:3d} "
              f"{point['kept_total']:5d} {point['kept_in_audit']:5d} {point['dirty_kept_in_audit']:4d} "
              f"{point['clean_precision_kept']:9.3f} "
              f"{wilson:>7} {selection['selected_alpha']:5.2f} {selection['selected_night_rain_recall']:9.4f} "
              f"{selection['selected_day_clear_f1']:7.4f}")


def main() -> None:
    data = data_arg("ST1 · Quét ngưỡng tin cậy nhãn trên tập kiểm tay.")
    pack = load_pack(data)
    rows = scan_trust(pack.gen)
    feasible = [row for row in rows if row["feasible"]]
    default = next(row for row in rows if tuple(row[key] for key in THRESHOLD_KEYS) == DEFAULT)
    default = with_wilson_bound(default)
    chosen = with_wilson_bound(min(feasible, key=ranking)) if feasible else None
    unconstrained = with_wilson_bound(min(rows, key=ranking))
    plateau = trust_plateau(rows, chosen) if chosen is not None else None
    effect = cp5_effect(pack, data, chosen, unconstrained)
    write_json(output_path("st1_tune_trust.json", data), {
        "grid": rows, "min_precision": MIN_PRECISION, "feasible_count": len(feasible),
        "default": default, "chosen": chosen, "plateau": plateau,
        "unconstrained": unconstrained, "cp5": effect,
    })
    plot_trust_grid(rows, chosen, output_path("fig_st1_trust_grid.png", data))
    print(f"Đạt điều kiện: {len(feasible)}/{len(rows)} điểm")
    if plateau is None or plateau["count"] == 0:
        print("Plateau (max_ghosts=0) · 0 điểm")
    else:
        print(f"Plateau (max_ghosts=0) · {plateau['count']} điểm, "
              f"IoU [{plateau['min_iou_min']:.2f}, {plateau['min_iou_max']:.2f}], "
              f"Score [{plateau['min_score_min']:.2f}, {plateau['min_score_max']:.2f}], "
              f"mặc định ở biên IoU/Score {plateau['default_on_iou_edge']}/{plateau['default_on_score_edge']}")
    print_summary(default, chosen, unconstrained, effect)


if __name__ == "__main__":
    main()
