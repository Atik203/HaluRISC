"""Label-budget curve: how many target labels until the full model beats length-only?"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(r"G:/PROJECT/HaluRISC")
OUT = ROOT / "artifacts/results/negative_result"
cal = pd.read_parquet(ROOT / "data/processed/calibration_features.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
base = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
META = {"sample_id", "item_idx", "label", "split"}
for d in (cal, ext):
    d["log_n_words"] = np.log1p(d.n_words)
    d["log_n_chars"] = np.log1p(d.n_chars)
BASE = [c for c in base.columns if c not in META and c not in {"n_words", "n_chars"}] + ["log_n_words", "log_n_chars"]
SIMPLE = ["overlap_answer_context", "log_n_words", "log_n_chars"]
LEN = ["log_n_words", "log_n_chars"]

qa = ext[ext.task == "qa"]
y = qa.label.values


def fit_predict(kind, cols, tr):
    if kind == "logit":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    else:
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                          colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)
    m.fit(tr[cols], tr.label)
    return m.predict_proba(qa[cols])[:, 1]


rows = []
for k in [50, 100, 250, 500, 1000, 2500, 5034]:
    vals = {"length_only": [], "logit_3": [], "logit_26": [], "xgb_26": []}
    for seed in [42, 7, 123]:
        if k >= len(cal):
            sub = cal
        else:
            rng = np.random.default_rng(seed)
            idx = np.concatenate([
                rng.choice(cal.index[cal.label == c], size=max(2, int(round(k * (cal.label == c).mean()))), replace=False)
                for c in [0, 1]
            ])
            sub = cal.loc[idx]
        vals["length_only"].append(roc_auc_score(y, fit_predict("logit", LEN, sub)))
        vals["logit_3"].append(roc_auc_score(y, fit_predict("logit", SIMPLE, sub)))
        vals["logit_26"].append(roc_auc_score(y, fit_predict("logit", BASE, sub)))
        vals["xgb_26"].append(roc_auc_score(y, fit_predict("xgb", BASE, sub)))
    for name, v in vals.items():
        rows.append({"k": k, "model": name, "auroc_mean": round(float(np.mean(v)), 4),
                     "auroc_sd": round(float(np.std(v)), 4)})
    print(f"k={k:5d} " + " ".join(f"{n}={np.mean(v):.3f}" for n, v in vals.items()))

(OUT / "label_budget.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
