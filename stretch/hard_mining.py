"""ST2 · So sánh 50% mẫu khó với 20 lần lấy mẫu ngẫu nhiên cùng ngân sách.

Chạy từ gốc repo: .venv/bin/python stretch/hard_mining.py [--data DIR]
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np

from lib.io import load_pack, write_json
from lib.model import train_detector_head
from starter.mixing import make_same_budget_mix, select_mix_ratio
from stretch.common import (
    ALPHAS, MAX_DAY_DROP, check_cp5_reference, cp5_pool, data_arg, output_path, pyplot, sweep,
)

N_DRAWS = 20
ALPHAS_FINE = np.round(np.arange(0.0, 0.851, 0.05), 2)
DAY_DROPS = (0.02, 0.04)


def describe(indices: np.ndarray, labels: np.ndarray, margins: np.ndarray, n_gen: int) -> dict:
    return {
        "size": len(indices),
        "positive_fraction": float(np.mean(labels[indices] == 1)),
        "gen_fraction": float(np.mean(indices < n_gen)),
        "sim_fraction": float(np.mean(indices >= n_gen)),
        "mean_margin": float(np.mean(margins[indices])),
    }


def best_nr_at_dc_drop(rows: list[dict]) -> dict:
    baseline = rows[0]
    return {
        drop: max(
            row["night_rain_recall"] for row in rows
            if row["day_clear_f1"] >= baseline["day_clear_f1"] - drop
            and row["day_clear_recall"] >= baseline["day_clear_recall"] - drop
        )
        for drop in DAY_DROPS
    }


def summarize_random_grid(results: list[dict]) -> dict:
    selections = [result["selection"] for result in results]
    histogram = Counter(selection["selected_alpha"] for selection in selections)
    curves = []
    for rows in zip(*(result["sweep"] for result in results), strict=True):
        summary = {"alpha": rows[0]["alpha"]}
        for metric in sorted(rows[0].keys() - {"alpha"}):
            values = [row[metric] for row in rows]
            summary[metric] = {"mean": np.mean(values), "std": np.std(values)}
        curves.append(summary)

    return {
        "curve": curves,
        "selected_alpha_histogram": dict(sorted(histogram.items())),
        "mean_selected_night_rain_recall": np.mean([s["selected_night_rain_recall"] for s in selections]),
        "mean_selected_day_clear_f1": np.mean([s["selected_day_clear_f1"] for s in selections]),
    }


def summarize_random(draws: list[dict]) -> dict:
    descriptions = [draw["subset"] for draw in draws]
    fine_draws = [draw["fine"] for draw in draws]
    fine = summarize_random_grid(fine_draws)
    fine["best_nr_at_dc_drop"] = {
        drop: np.mean([draw["best_nr_at_dc_drop"][drop] for draw in fine_draws])
        for drop in DAY_DROPS
    }
    return {
        "draws": draws,
        "subset_mean": {key: np.mean([row[key] for row in descriptions]) for key in descriptions[0]},
        **summarize_random_grid(draws),
        "fine": fine,
    }


def plot_curves(results: dict, path: Path) -> None:
    plt = pyplot()
    fig, (nr_ax, day_ax, pareto_ax) = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    random = results["random"]
    styles = (
        ("hard", "Mẫu khó 50% (v1)", "tab:orange", "s"),
        ("hard_mix", "Mẫu khó 50% (head trộn)", "tab:purple", "D"),
        ("full", "Kho đầy đủ", "tab:green", "^"),
    )
    metrics = (("night_rain_recall", "Recall night_rain"), ("day_clear_f1", "F1 day_clear"))
    for ax, (metric, ylabel) in zip((nr_ax, day_ax), metrics, strict=True):
        mean = np.array([row[metric]["mean"] for row in random["curve"]])
        std = np.array([row[metric]["std"] for row in random["curve"]])
        ax.fill_between(ALPHAS, mean - std, mean + std, color="tab:blue", alpha=0.16)
        ax.plot(ALPHAS, mean, "o-", color="tab:blue", label="Ngẫu nhiên 50% (TB ± 1 độ lệch chuẩn)")
        for key, label, color, marker in styles:
            ax.plot(ALPHAS, [row[metric] for row in results[key]["sweep"]],
                    marker=marker, color=color, label=label)
        ax.set(xlabel="Tỷ lệ trộn α", ylabel=ylabel, xticks=ALPHAS)
        ax.grid(alpha=0.2)

    mean_rows = random["fine"]["curve"]
    pareto_ax.plot([row["day_clear_f1"]["mean"] for row in mean_rows],
                   [row["night_rain_recall"]["mean"] for row in mean_rows],
                   "o-", color="tab:blue", markersize=4)
    for key, _, color, marker in styles:
        rows = results[key]["fine"]["sweep"]
        pareto_ax.plot([row["day_clear_f1"] for row in rows], [row["night_rain_recall"] for row in rows],
                       marker=marker, color=color, markersize=4)
    guard = results["full"]["fine"]["selection"]["min_allowed_day_clear_f1"]
    day_ax.axhline(guard, color="0.35", linestyle="--", label=f"F1 gốc − {MAX_DAY_DROP:.2f}")
    pareto_ax.axvline(guard, color="0.35", linestyle="--")
    pareto_ax.set(xlabel="F1 day_clear", ylabel="Recall night_rain", title="Đường đánh đổi (lưới mịn)")
    pareto_ax.grid(alpha=0.2)
    handles, labels = day_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(handles), fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def format_grid_selection(grid: dict) -> str:
    if "selection" in grid:
        selection = grid["selection"]
        alpha = f"{selection['selected_alpha']:.2f}"
        recall = selection["selected_night_rain_recall"]
        f1 = selection["selected_day_clear_f1"]
    else:
        alpha = "—"
        recall = grid["mean_selected_night_rain_recall"]
        f1 = grid["mean_selected_day_clear_f1"]
    return f"{alpha:>6} {recall:9.4f} {f1:7.4f}"


def print_summary(results: dict) -> None:
    print(f"{'Tập mẫu':<13} {'Số mẫu':>6} {'Nhãn 1':>7} {'Gen':>7} {'Sim':>7} {'Margin':>7} "
          f"{'α*':>6} {'NR recall':>9} {'DC F1':>7} "
          f"{'α* mịn':>6} {'NR mịn':>9} {'F1 mịn':>7} {'NR -0.02':>8} {'NR -0.04':>8}")
    for key, label in (("hard", "Mẫu khó"), ("hard_mix", "hard_mix"),
                       ("full", "Kho đầy đủ"), ("random", "Ngẫu nhiên")):
        result = results[key]
        subset = result["subset_mean"] if key == "random" else result["subset"]
        fine = result["fine"]
        best = " ".join(f"{fine['best_nr_at_dc_drop'][drop]:8.4f}" for drop in DAY_DROPS)
        print(f"{label:<13} {subset['size']:6.0f} {subset['positive_fraction']:7.3f} "
              f"{subset['gen_fraction']:7.3f} {subset['sim_fraction']:7.3f} {subset['mean_margin']:7.3f} "
              f"{format_grid_selection(result)} {format_grid_selection(fine)} {best}")
    random = results["random"]
    for label, grid in (("thô", random), ("mịn", random["fine"])):
        histogram = grid["selected_alpha_histogram"]
        counts = ", ".join(f"{alpha:.2f} → {n}" for alpha, n in histogram.items())
        print(f"Số lần chọn α* (ngẫu nhiên, lưới {label}) {counts}")


def main() -> None:
    data = data_arg("ST2 · So sánh mẫu khó và lấy mẫu ngẫu nhiên.")
    *real_split, cur_X, cur_y, gen_keep = cp5_pool(load_pack(data))
    X_tr, y_tr, _, _, _ = real_split
    v1 = train_detector_head(X_tr, y_tr)
    margins = np.abs(v1.predict_proba(cur_X) - 0.5)
    mix_head = train_detector_head(*make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, 0.30))
    mix_margins = np.abs(mix_head.predict_proba(cur_X) - 0.5)
    n = len(cur_y)
    n_keep = n // 2
    n_gen = int(gen_keep.sum())

    def measure(indices: np.ndarray, scorer_margins: np.ndarray) -> dict:
        fine_rows = sweep(*real_split, cur_X[indices], cur_y[indices], alphas=ALPHAS_FINE)
        rows = [row for row in fine_rows if row["alpha"] in ALPHAS]
        return {
            "subset": describe(indices, cur_y, scorer_margins, n_gen),
            "sweep": rows,
            "selection": select_mix_ratio(rows, MAX_DAY_DROP),
            "fine": {
                "sweep": fine_rows,
                "selection": select_mix_ratio(fine_rows, MAX_DAY_DROP),
                "best_nr_at_dc_drop": best_nr_at_dc_drop(fine_rows),
            },
        }

    full = measure(np.arange(n), margins)
    check_cp5_reference(data, full["sweep"])
    hard = measure(np.argsort(margins, kind="stable")[:n_keep], margins)
    hard_mix = measure(np.argsort(mix_margins, kind="stable")[:n_keep], mix_margins)
    draws = []
    for seed in range(N_DRAWS):
        indices = np.random.default_rng(seed).choice(n, n_keep, replace=False)
        draws.append({"seed": seed, **measure(indices, margins)})
    results = {"hard": hard, "hard_mix": hard_mix, "full": full, "random": summarize_random(draws)}
    write_json(output_path("st2_hard_mining.json", data), {"max_day_drop": MAX_DAY_DROP, **results})
    plot_curves(results, output_path("fig_st2_hard_vs_random.png", data))
    print_summary(results)


if __name__ == "__main__":
    main()
