"""Hàm dùng chung để dựng kho dữ liệu CP5 và đo đường cong trộn."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from lib.io import DataPack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04
DEFAULT_DATA = ROOT / "data" / "my_data"
OUT = ROOT / "stretch" / "out"
CACHE = ROOT / "stretch" / ".cache"


def data_arg(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, metavar="DIR")
    return parser.parse_args().data.resolve()


def output_path(filename: str, data: Path) -> Path:
    if data.resolve() == DEFAULT_DATA.resolve():
        return OUT / filename
    name = Path(filename)
    return OUT / f"{name.stem}_{data.resolve().name}{name.suffix}"


def pyplot():
    matplotlib_config = CACHE / "matplotlib"
    matplotlib_config.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_config)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def cp5_pool(pack: DataPack, trust_kwargs: dict | None = None):
    """Trả về dữ liệu train, val, kho CP5 và mặt nạ gen theo đúng run.py."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    trust_keep, _ = label_trust.filter_label_trust(G, **(trust_kwargs or {}))
    gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], trust_keep, X_va)
    sim_clean, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], 20.0)
    gap = sim_adapt.estimate_real_gap(sim_clean, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sim_clean, gap, seed=12)
    cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([G["label"][gen_keep], sim_y])
    return X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y, gen_keep


def sweep(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y, alphas=ALPHAS) -> list[dict]:
    """Đo hiệu năng trên tập kiểm định thật ở từng tỷ lệ trộn cùng ngân sách."""
    rows = []
    for alpha in alphas:
        mixed = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, alpha)
        probs = train_detector_head(*mixed).predict_proba(X_va)
        metrics = audit.slice_metrics(y_va, probs, sl_va)
        night = metrics["per_slice"]["night_rain"]
        day = metrics["per_slice"]["day_clear"]
        rows.append({
            "alpha": float(alpha),
            "night_rain_recall": night["recall"],
            "night_rain_f1": night["f1"],
            "day_clear_recall": day["recall"],
            "day_clear_f1": day["f1"],
            "macro_recall": metrics["macro_recall"],
            "ece": mixing.expected_calibration_error(y_va, probs),
        })
    return rows


def check_cp5_reference(data: Path, rows: list[dict]) -> None:
    reference = ROOT / "results" / "cp5_mixing.json"
    if data.resolve() != DEFAULT_DATA.resolve() or not reference.is_file():
        return
    expected = {row["alpha"]: row for row in json.loads(reference.read_text())["sweep"]}
    if len(rows) != len(expected) or {row["alpha"] for row in rows} != expected.keys():
        raise ValueError("Lưới alpha khác results/cp5_mixing.json")
    for row in rows:
        alpha = row["alpha"]
        for metric in ("night_rain_recall", "day_clear_f1"):
            if not np.isclose(row[metric], expected[alpha][metric], atol=1e-6, rtol=0):
                raise ValueError(f"CP5 alpha={alpha:g} {metric}: {row[metric]} != {expected[alpha][metric]}")
    print("khớp results/cp5_mixing.json")
