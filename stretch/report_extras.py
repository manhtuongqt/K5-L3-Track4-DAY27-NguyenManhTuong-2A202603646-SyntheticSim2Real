"""Tính các số liệu bổ sung cho báo cáo từ gói dữ liệu cá nhân.

Chạy từ gốc kho mã: .venv/bin/python stretch/report_extras.py
"""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True

import numpy as np

from lib.io import load_pack, write_json
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt
from stretch.common import DEFAULT_DATA, OUT, ROOT, cp5_pool, sweep


# B1–B4: thân hàm từ git show HEAD~5:starter/<tệp>.py.
def buggy_optimism_gap(honest_recall: float, leaky_recall: float) -> float:
    return float(honest_recall) - float(leaky_recall)


def buggy_box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float)
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def buggy_channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    mean = np.full(X.shape[1], X.mean(), dtype=float)
    std = np.full(X.shape[1], max(float(X.std()), 1e-6), dtype=float)
    return mean, std


def buggy_expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            errs.append(abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    return float(np.mean(errs)) if errs else 0.0


@contextmanager
def patched(module, name, replacement):
    original = getattr(module, name)
    try:
        setattr(module, name, replacement)
        yield
    finally:
        setattr(module, name, original)


def leakage_mechanism(R):
    X, scenes, night = R["emb"], R["scene_id"], R["slice_id"] == 3
    result = {}
    for split in ("honest", "leaky"):
        val = R[f"{split}_val_mask"].astype(bool)
        train, val_night = ~val, val & night
        sims = curation.cosine_sim_matrix(X[val_night], X[train])
        nearest = sims.argmax(axis=1)
        result[split] = {
            "night_rain_train_scenes": len(np.unique(scenes[train & night])),
            "night_rain_train_frames": np.count_nonzero(train & night),
            "same_scene_nearest_train_fraction": np.mean(scenes[val_night] == scenes[train][nearest]),
            "mean_max_cosine": sims[np.arange(len(nearest)), nearest].mean(),
        }
    i, j = np.triu_indices(len(X), k=1)
    sims = curation.cosine_sim_matrix(X, X)[i, j]
    same_scene = scenes[i] == scenes[j]
    return dict(result, mean_cosine_same_scene=sims[same_scene].mean(),
                mean_cosine_different_scenes=sims[~same_scene].mean())


def ess(R, hv):
    night = R["slice_id"][~hv] == 3
    weights = np.where(night, 15.0, 1.0)
    nominal = weights.sum()
    effective = curation.effective_sample_size(weights)
    return {"n_nr_train_frames": night.sum(), "nominal": nominal, "ess": effective,
            "ess_over_nominal": effective / nominal,
            "ess_nr_alone": curation.effective_sample_size(weights[night])}


def sim_gap(R, S, hv):
    clean, labels, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], 20.0)
    real_log = R["unlabeled_night_rain_emb"]
    gap = sim_adapt.estimate_real_gap(clean, real_log)
    jitter = 3.4
    variants = {
        "raw": clean,
        "targeted": sim_adapt.apply_targeted_dr(clean, gap, seed=12),
        "wide": sim_adapt.apply_targeted_dr(clean, {**gap, "dropout_p": 0.78}, seed=12, jitter_range=jitter),
    }
    groups = {"day": slice(0, 10), "occ": slice(10, 16), "rain": slice(16, 22), "context": slice(22, 32)}
    mean_diff = np.abs(gap["sim_mean"] - gap["real_active_mean"])
    std_ratio = gap["sim_std"] / gap["real_active_std"]
    transfer = {}
    for name, emb in variants.items():
        probs = train_detector_head(emb, labels).predict_proba(R["emb"][hv])
        scores = audit.slice_metrics(R["label"][hv], probs, R["slice_id"][hv], threshold=0.5)["per_slice"]
        transfer[name] = {s: {m: scores[s][m] for m in ("recall", "f1")} for s in ("night_rain", "day_clear")}
    # Head trộn như run.py cp4 (0.70 ngân sách thật + 0.30 sim): đo chuẩn trọng số theo nhóm kênh và bias
    # để thấy biến thể sim nào "dạy" được hướng kênh mưa cho head dùng chung.
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    n_r = float(len(y_tr))
    real_head = train_detector_head(X_tr, y_tr)
    mixed_head_weights = {"real_only": {**{g: float(np.linalg.norm(real_head.w[s])) for g, s in groups.items()},
                                        "bias": real_head.b}}
    for name, emb in variants.items():
        w = np.concatenate([np.full(len(y_tr), 0.70), np.full(len(labels), 0.30 * n_r / len(labels))])
        head = train_detector_head(np.vstack([X_tr, emb]), np.concatenate([y_tr, labels]), w)
        mixed_head_weights[name] = {**{g: float(np.linalg.norm(head.w[s])) for g, s in groups.items()},
                                    "bias": head.b}
    scale = np.random.default_rng(12).uniform(1 - jitter, 1 + jitter, size=clean.shape)
    return {
        "mixed_head_weight_norms": mixed_head_weights,
        "channel_groups": {name: {"mean_abs_mean_gap": mean_diff[g].mean(),
                                  "median_std_ratio": np.median(std_ratio[g])} for name, g in groups.items()},
        "zero_fraction": {name: np.mean(np.abs(emb) <= 1e-6)
                          for name, emb in {**variants, "real_unlabeled_night_rain": real_log}.items()},
        "wide_negative_scale_fraction": np.mean(scale < 0),
        "sim_only_transfer": transfer,
    }


def bug_consequences(pack, cp1, cp4, cp5):
    honest, leaky = (cp1[f"{s}_split_metrics"]["per_slice"]["night_rain"]["recall"] for s in ("honest", "leaky"))
    b1 = {"honest_recall": honest, "leaky_recall": leaky, "fixed": audit.optimism_gap(honest, leaky)}
    with patched(audit, "optimism_gap", buggy_optimism_gap):
        b1["buggy"] = audit.optimism_gap(honest, leaky)

    G = pack.gen
    boxes = G["prompt_boxes"], G["verifier_boxes"]

    def trust():
        keep, report = label_trust.filter_label_trust(G)
        quality = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
        return {"filter_report": report, "human_audit_quality": quality}

    b2 = {"fixed": trust()}
    disjoint = label_trust.box_iou(*boxes) == 0
    with patched(label_trust, "box_area", buggy_box_area):
        b2["buggy"] = trust()
        buggy_iou = label_trust.box_iou(*boxes)[disjoint]
    b2.update(disjoint_buggy_iou_positive=np.count_nonzero(buggy_iou > 0),
              disjoint_buggy_iou_ge_0_60=np.count_nonzero(buggy_iou >= 0.60))

    R, S = pack.real, pack.sim
    X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y, _ = cp5_pool(pack)
    clean, labels, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], 20.0)

    def targeted_metrics():
        gap = sim_adapt.estimate_real_gap(clean, R["unlabeled_night_rain_emb"])
        adapted = sim_adapt.apply_targeted_dr(clean, gap, seed=12)
        return sweep(X_tr, y_tr, X_va, y_va, sl_va, adapted, labels, alphas=(0.30,))[0]

    fixed = targeted_metrics()
    for metric, expected in cp4["ablation"]["targeted_dr"].items():
        assert abs(fixed[metric] - expected) <= 1e-6, (metric, fixed[metric], expected)
    with patched(sim_adapt, "channel_mean_std", buggy_channel_mean_std):
        buggy = targeted_metrics()
    b3 = {name: {m: row[m] for m in ("night_rain_recall", "day_clear_recall")}
          for name, row in (("fixed", fixed), ("buggy", buggy))}

    alpha = cp5["selection"]["selected_alpha"]
    mixed = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, alpha)
    probs = train_detector_head(*mixed).predict_proba(X_va)
    fixed_ece = mixing.expected_calibration_error(y_va, probs)
    assert abs(fixed_ece - cp5["selected_ece"]) <= 1e-6, (fixed_ece, cp5["selected_ece"])
    with patched(mixing, "expected_calibration_error", buggy_expected_calibration_error):
        buggy_ece = mixing.expected_calibration_error(y_va, probs)
    counts, _ = np.histogram(np.clip(probs, 0, 1), bins=np.linspace(0, 1, 11))
    b4 = {"selected_alpha": alpha, "fixed": fixed_ece, "buggy": buggy_ece, "bin_counts": counts}
    return {"B1": b1, "B2": b2, "B3": b3, "B4": b4}


def synth_trap(cp5):
    best = max(cp5["sweep"], key=lambda row: (row["corrupted_synth_test_recall"], -row["alpha"]))
    choice = cp5["selection"]
    return {**{k: best[k] for k in ("alpha", "corrupted_synth_test_recall", "day_clear_f1", "night_rain_recall")},
            "min_allowed_day_clear_f1": choice["min_allowed_day_clear_f1"],
            "rejected": best["alpha"] in choice["rejected_alphas"]}


def recipe_on_my_data(R, G, S, hv):
    keys = ("emb", "label", "slice_id")
    train, val = [R[k][~hv] for k in keys], [R[k][hv] for k in keys]
    start = perf_counter()
    recipe = mixing.build_v2_recipe(*train, *val, R["unlabeled_night_rain_emb"], G, S["emb"], S["label"])
    return {**{k: recipe[k] for k in ("alpha", "threshold", "platt")}, "runtime_seconds": perf_counter() - start}


def main():
    pack = load_pack(DEFAULT_DATA)
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    cp1, cp4, cp5 = (json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
                    for name in ("cp1_audit", "cp4_sim_adapt", "cp5_mixing"))
    leak, size, sim = leakage_mechanism(R), ess(R, hv), sim_gap(R, pack.sim, hv)
    bugs, trap = bug_consequences(pack, cp1, cp4, cp5), synth_trap(cp5)
    recipe = recipe_on_my_data(R, pack.gen, pack.sim, hv)
    write_json(OUT / "report_extras.json", {
        "leakage_mechanism": leak, "ess": size, "sim_gap": sim,
        "bug_consequences": bugs, "synth_trap": trap, "recipe_on_my_data": recipe,
    })
    neigh = "same_scene_nearest_train_fraction"
    print(f"Leakage same-scene NN honest/leaky {leak['honest'][neigh]:.1%}/{leak['leaky'][neigh]:.1%}")
    print(f"ESS {size['ess']:.2f}/{size['nominal']:.0f} ({size['ess_over_nominal']:.1%}), NR alone {size['ess_nr_alone']:.0f}")
    print(f"Sim wide negative scales {sim['wide_negative_scale_fraction']:.1%}, NR sim-only recall raw/targeted/wide "
          + "/".join(f"{row['night_rain']['recall']:.3f}" for row in sim['sim_only_transfer'].values()))
    b1, b2, b3, b4 = (bugs[f"B{i}"] for i in range(1, 5))
    print(f"B1 gap {b1['buggy']:+.6f} -> {b1['fixed']:+.6f}, B2 disjoint IoU >0/≥0.60 "
          f"{b2['disjoint_buggy_iou_positive']}/{b2['disjoint_buggy_iou_ge_0_60']}")
    print(f"B3 NR recall {b3['buggy']['night_rain_recall']:.6f} -> {b3['fixed']['night_rain_recall']:.6f}, "
          f"B4 ECE {b4['buggy']:.6f} -> {b4['fixed']:.6f}")
    print(f"Synth trap alpha {trap['alpha']:g}, recall {trap['corrupted_synth_test_recall']:.6f}, rejected {trap['rejected']}")
    print("Recipe alpha {alpha:g}, threshold {threshold:g}, Platt ({platt[0]:.6f}, {platt[1]:.6f}), "
          "runtime {runtime_seconds:.6f}s".format(**recipe))


if __name__ == "__main__":
    main()
