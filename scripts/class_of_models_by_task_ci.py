"""Bootstrap CIs for the by-task transfer cells."""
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
rng = np.random.default_rng(42)
feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
for d in (feat, ext):
    d["log_n_words"] = np.log1p(d.n_words)
    d["log_n_chars"] = np.log1p(d.n_chars)
BASE = [c for c in feat.columns if c not in {"sample_id", "item_idx", "label", "split", "n_words", "n_chars"}]
SIMPLE = ["overlap_answer_context", "log_n_words", "log_n_chars"]
tr = feat[feat.split == "train"]


def fit(kind, cols):
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)) if kind == "logit"
         else XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                            colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42))
    m.fit(tr[cols], tr.label)
    return m


def ci(y, s, n=2000):
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        bs.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


out = []
for kind, cols, tag in [("logit", SIMPLE, "logit_3"), ("xgb", BASE, "xgb_26")]:
    m = fit(kind, cols)
    for task in ["qa", "summarization", "data_to_text"]:
        te = ext[(ext.task == task) & (ext.split == "test")]
        s = m.predict_proba(te[cols])[:, 1]
        out.append({"model": tag, "task": task, "n": len(te), "pos": int(te.label.sum()),
                    "auroc": round(roc_auc_score(te.label, s), 4), "ci95": ci(te.label.values, s)})

for r in out:
    print(f"{r['model']:9s} {r['task']:14s} n={r['n']:5d} AUROC {r['auroc']:.3f} {r['ci95']}")
(ROOT / "artifacts/results/negative_result/by_task_ci.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
