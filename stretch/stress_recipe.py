"""So sánh công thức det-v2 với CP5 trên các kịch bản khó và tập test sinh riêng.

Chạy từ gốc repo: .venv/bin/python stretch/stress_recipe.py [--data DIR]
Gói --data dùng để đối chiếu CP5; các kịch bản luôn sinh từ các seed cố định.
"""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "data")]
if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np

import generate
from lib.io import DataPack, load_pack, write_json
from lib.model import DetectorHead, train_detector_head
from starter.audit import slice_metrics
from starter import mixing
from stretch.common import (
    CACHE, DEFAULT_DATA, MAX_DAY_DROP, check_cp5_reference, cp5_pool, data_arg,
    output_path, pyplot, sweep,
)

SEEDS = (7, 11, 23, 42, 5, 13, 77, 101)
SCENARIOS = {
    "N0_normal": {},
    "E_noise": {"halluc_rate": 0.50, "dup_rate": 0.30, "leak_count": 40},
    "E_sim": {"sim_exaggerate": 6.0, "sim_offset": 2.3},
    "E_drop": {"dropout_p": 0.40},
    "E_imb": {},
    "E_day": {},
    "E_rain": {"rain_shift": 1.4, "dropout_p": 0.32},
    "E_flip": {"halluc_rate": 0.40},
    "E_imb2": {},
}
RECIPES = {"build_v2_recipe": "build_v2_recipe", "baseline_cp5": "CP5 chuẩn"}


def cached_pack(variant: dict, seed: int, tag: str) -> DataPack:
    cache = CACHE / "packs"
    path = cache / tag
    if not (path / "meta.json").is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temp:
            staged = Path(temp) / tag
            generate.generate(staged, variant, seed, tag)
            try:
                staged.rename(path)
            except OSError:
                if not (path / "meta.json").is_file():
                    raise
    return load_pack(path)


def thin_gen(gen: dict, rng: np.random.Generator, keep_pos: float) -> dict:
    drop = (gen["label"] == 1) & (rng.random(len(gen["label"])) > keep_pos) & ~gen["audit_mask"].astype(bool)
    return {key: values if key == "audit_is_clean" else values[~drop] for key, values in gen.items()}


def weaken_day(real: dict) -> None:
    emb = real["emb"].copy()
    day = real["slice_id"] == 0
    sign = np.where(real["label"][day] == 1, 1.0, -1.0)
    emb[day, :10] -= (1 - 0.6) * sign[:, None] * 0.44 * generate.W_DAY
    real["emb"] = emb.astype(np.float32)


def scenario_packs(name: str, base_seed: int) -> tuple[DataPack, dict]:
    variant = {**generate.variant_from_seed(base_seed), **SCENARIOS[name]}
    seed = base_seed * 1000 + zlib.crc32(name.encode()) % 997
    tag = f"{name}_s{base_seed}"
    train = cached_pack(variant, seed, f"{tag}_tr")
    test = cached_pack(variant, seed + 500, f"{tag}_te").real
    rng = np.random.default_rng(base_seed)
    if name == "E_sim":
        emb = train.sim["emb"].copy()
        indices = rng.choice(len(emb), size=int(0.12 * len(emb)), replace=False)
        for k, i in enumerate(indices):
            channel = rng.integers(0, emb.shape[1])
            # Cả hai dấu được lấy ở mỗi lượt để giữ nguyên chuỗi RNG của harness.
            glitches = (np.nan, np.inf, 14.0 * rng.choice([-1, 1]), 19.0 * rng.choice([-1, 1]))
            emb[i, channel] = glitches[k % len(glitches)]
        train.sim["emb"] = emb
    elif name == "E_flip":
        labels = train.gen["label"].copy()
        flip = rng.random(len(labels)) < 0.12
        labels[flip] = 1 - labels[flip]
        train.gen["label"] = labels
    elif name in ("E_imb", "E_imb2"):
        train.gen = thin_gen(train.gen, rng, 0.12 if name == "E_imb2" else 0.30)
        if name == "E_imb2":
            val = train.real["honest_val_mask"].astype(bool)
            keep = ~(~val & (train.real["label"] == 1) & (rng.random(len(val)) > 0.4))
            train.real = {key: values[keep] if values.shape[:1] == keep.shape else values
                          for key, values in train.real.items()}
    elif name == "E_day":
        weaken_day(train.real)
        weaken_day(test)

    hidden_val = test["honest_val_mask"].astype(bool)
    return train, {key: test[key][hidden_val] for key in ("emb", "label", "slice_id")}


def recipe_cp5(pack: DataPack) -> dict:
    X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y, _ = cp5_pool(pack)
    rows = sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y)
    alpha = mixing.select_mix_ratio(rows, MAX_DAY_DROP)["selected_alpha"]
    head = train_detector_head(*mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, alpha))
    threshold = mixing.calibrate_decision_threshold(y_va, head.predict_proba(X_va), sl_va, 0.05)
    return {"w": head.w, "b": head.b, "threshold": threshold["threshold"], "alpha": alpha}


def score_recipe(recipe: dict, X: np.ndarray, y: np.ndarray, slices: np.ndarray, base_dc_f1: float) -> dict:
    head = DetectorHead(w=np.asarray(recipe["w"], dtype=float).ravel(), b=float(recipe["b"]))
    probs = head.predict_proba(X)
    threshold = float(recipe["threshold"])
    metrics = slice_metrics(y, probs, slices, threshold)["per_slice"]
    nr_f1, dc_f1 = metrics["night_rain"]["f1"], metrics["day_clear"]["f1"]
    ece = mixing.expected_calibration_error(y, probs)
    nr_score = np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0)
    dc_penalty = max(0.0, base_dc_f1 - 0.025 - dc_f1) * 12.0
    ece_penalty = max(0.0, ece - 0.06) * 5.0
    return {"score": np.clip(nr_score - dc_penalty - ece_penalty, 0.0, 1.0),
            "nr_f1": nr_f1, "dc_f1": dc_f1, "base_dc_f1": base_dc_f1,
            "ece": ece, "threshold": threshold, "alpha": recipe.get("alpha")}


def evaluate_scenario(pack: DataPack, hidden: dict) -> dict:
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    X, y, sl = R["emb"], R["label"], R["slice_id"]
    v2 = mixing.build_v2_recipe(X[~hv], y[~hv], sl[~hv], X[hv], y[hv], sl[hv],
                               R["unlabeled_night_rain_emb"], pack.gen, pack.sim["emb"], pack.sim["label"])
    baseline = recipe_cp5(pack)
    X_te, y_te, sl_te = hidden["emb"], hidden["label"], hidden["slice_id"]
    p_base = train_detector_head(X[~hv], y[~hv]).predict_proba(X_te)
    base_f1 = slice_metrics(y_te, p_base, sl_te)["per_slice"]["day_clear"]["f1"]
    return {key: score_recipe(recipe, X_te, y_te, sl_te, base_f1)
            for key, recipe in (("build_v2_recipe", v2), ("baseline_cp5", baseline))}


def aggregate(rows: list[dict]) -> dict:
    stats = {}
    for key in RECIPES:
        scores = [row[key]["score"] for row in rows]
        stats[key] = {"mean": np.mean(scores), "min": min(scores)}
    return stats


def plot_scores(by_scenario: dict, path: Path) -> None:
    plt = pyplot()
    y = np.arange(len(by_scenario))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for offset, (key, label) in zip((-0.18, 0.18), RECIPES.items(), strict=True):
        ax.barh(y + offset, [100 * row[key]["mean"] for row in by_scenario.values()], height=0.33, label=label)
    ax.set(xlim=(0, 100), xlabel="Điểm trung bình trên test riêng (%)", yticks=y, yticklabels=list(by_scenario))
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    data = data_arg("So sánh công thức det-v2 và CP5. --data dùng để đối chiếu CP5.")
    if data == DEFAULT_DATA.resolve() and (ROOT / "results" / "cp5_mixing.json").is_file():
        *mix_data, _ = cp5_pool(load_pack(data))
        check_cp5_reference(data, sweep(*mix_data))
    rows = []
    for seed in SEEDS:
        for scenario in SCENARIOS:
            metrics = evaluate_scenario(*scenario_packs(scenario, seed))
            rows.append({"seed": seed, "scenario": scenario, **metrics})
    overall = aggregate(rows)
    by_scenario = {name: aggregate([row for row in rows if row["scenario"] == name]) for name in SCENARIOS}
    write_json(output_path("stress_recipe.json", data), {
        "seeds": SEEDS, "runs": rows, "overall": overall, "by_scenario": by_scenario,
    })
    plot_scores(by_scenario, output_path("fig_stress_recipe.png", data))
    print(f"{'Kịch bản':<11} {'build_v2_recipe':>16} {'CP5 chuẩn':>11}")
    for name, stats in {**by_scenario, "Tổng": overall}.items():
        print(f"{name:<11} {stats['build_v2_recipe']['mean']:16.2%} {stats['baseline_cp5']['mean']:11.2%}")


if __name__ == "__main__":
    main()
