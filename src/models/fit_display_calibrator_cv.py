"""Fit the display calibrator with grouped cross-validation on the calibration split.

Selection uses grouped 5-fold cross-validation on the 5,034 RAGTruth QA
calibration rows (groups = source_group_id). The disjoint 900-row test split is
used only to report the metrics of each mapping, never to choose one.

Outputs:
  artifacts/models/b4/calibrator_display_cv.joblib
  artifacts/models/b4/display_calibration_cv.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
CAL_FILE = ROOT / "artifacts" / "results" / "b4" / "_stages" / "qa_cal_clean.parquet"
TEST_FILE = ROOT / "artifacts" / "results" / "b4" / "b4_predictions.parquet"
OUT_MODEL = ROOT / "artifacts" / "models" / "b4" / "calibrator_display_cv.joblib"
OUT_META = ROOT / "artifacts" / "models" / "b4" / "display_calibration_cv.json"
BINS = 10


def ece(y, p, bins=BINS):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, n = 0.0, len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() == 0:
            continue
        total += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(total)


def nll(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit(name, p, y):
    if name == "platt":
        m = LogisticRegression(C=1e6)
        m.fit(logit(p).reshape(-1, 1), y)
        return m
    if name == "isotonic":
        m = IsotonicRegression(out_of_bounds="clip", increasing=True)
        m.fit(p, y)
        return m
    if name == "temperature":
        z = logit(p)
        res = minimize_scalar(lambda t: nll(y, sigmoid(z / t)), bounds=(0.05, 5.0), method="bounded")
        return float(res.x)
    raise ValueError(name)


def predict(name, model, q):
    if name == "platt":
        return model.predict_proba(logit(q).reshape(-1, 1))[:, 1]
    if name == "isotonic":
        return model.predict(q)
    if name == "temperature":
        return sigmoid(logit(q) / model)
    raise ValueError(name)


METHODS = ("platt", "isotonic", "temperature")


def main():
    cal = pd.read_parquet(CAL_FILE)
    test = pd.read_parquet(TEST_FILE)
    test = test[(test.subset == "ragtruth_qa_test") & (test.method == "raw")]

    y = cal["label"].to_numpy()
    p = cal["score_42"].to_numpy()
    groups = cal["source_group_id"].to_numpy()
    y_te, p_te = test["label"].to_numpy(), test["score"].to_numpy()

    oof = {name: np.zeros(len(cal)) for name in METHODS}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in cv.split(p.reshape(-1, 1), y, groups):
        for name in METHODS:
            model = fit(name, p[tr], y[tr])
            oof[name][va] = predict(name, model, p[va])

    report = {"selection": "grouped 5-fold CV on calibration rows", "calibration_rows": int(len(y)),
              "fold_seed": 42, "cv": {}, "test_report_only": {}}

    for name in METHODS:
        report["cv"][name] = {"ece": round(ece(y, oof[name]), 4), "nll": round(nll(y, oof[name]), 4)}

    chosen = min(report["cv"], key=lambda m: (report["cv"][m]["ece"], report["cv"][m]["nll"]))
    report["chosen"] = chosen

    fitted = {name: fit(name, p, y) for name in METHODS}
    for name, model in fitted.items():
        q = predict(name, model, p_te)
        report["test_report_only"][name] = {
            "ece": round(ece(y_te, q), 4),
            "brier": round(float(brier_score_loss(y_te, q)), 4),
            "nll": round(nll(y_te, q), 4),
            "flag_rate": round(float((q >= 0.5).mean()), 4),
        }

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"method": chosen, "calibrator": fitted[chosen]}, OUT_MODEL)
    OUT_META.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
