"""Head-to-head: identical features, log-scaled lengths, linear vs tree."""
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
rng = np.random.default_rng(42)
feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
for d in (feat, ext):
    d["log_n_words"] = np.log1p(d.n_words)
    d["log_n_chars"] = np.log1p(d.n_chars)

BASE = [c for c in feat.columns if c not in {"sample_id", "item_idx", "label", "split",
                                             "n_words", "n_chars"}]
SIMPLE = ["overlap_answer_context", "log_n_words", "log_n_chars"]

tr, te = feat[feat.split == "train"], feat[feat.split == "test"]
qa = ext[ext.task == "qa"]
y = qa.label.values


def ci(s, n=2000):
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        bs.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def run(kind, cols, trn=None):
    trn = tr if trn is None else trn
    if kind == "logit":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    else:
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                          colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)
    m.fit(trn[cols], trn.label)
    return m.predict_proba(qa[cols])[:, 1]


out = {}
for name, kind, cols in [("logit_simple", "logit", SIMPLE), ("logit_full", "logit", BASE),
                         ("xgb_simple", "xgb", SIMPLE), ("xgb_full", "xgb", BASE)]:
    s = run(kind, cols)
    out[name] = {"n_features": len(cols), "auroc": round(roc_auc_score(y, s), 4),
                 "ci95": ci(s), "score_sd": round(float(np.std(s)), 4),
                 "score_p05": round(float(np.percentile(s, 5)), 3),
                 "score_p95": round(float(np.percentile(s, 95)), 3)}

# 5-fold CV stability of the linear head on source data
from sklearn.model_selection import KFold
folds = KFold(5, shuffle=True, random_state=42)
vals = []
for a, b in folds.split(tr):
    s = run("logit", BASE, tr.iloc[a])
    vals.append(roc_auc_score(y, s))
out["logit_full_cv"] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4),
                        "runs": [round(float(v), 4) for v in vals]}

(OUT / "head_to_head.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for k, v in out.items():
    print(k, v)
