"""Clip OOD features to the source training range: does the linear advantage survive?"""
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
feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
for d in (feat, ext):
    d["log_n_words"] = np.log1p(d.n_words)
    d["log_n_chars"] = np.log1p(d.n_chars)

META = {"sample_id", "item_idx", "label", "split", "n_words", "n_chars"}
BASE = [c for c in feat.columns if c not in META]
SIMPLE = ["overlap_answer_context", "log_n_words", "log_n_chars"]
tr, te = feat[feat.split == "train"], feat[feat.split == "test"]
qa = ext[ext.task == "qa"]
y = qa.label.values


def fit(kind, cols):
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)) if kind == "logit"
         else XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                            colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42))
    m.fit(tr[cols], tr.label)
    return m


def clipped(df, cols, lo, hi):
    out = df[cols].copy()
    for c in cols:
        out[c] = out[c].clip(lo[c], hi[c])
    return out


lo = tr[BASE].min()
hi = tr[BASE].max()
lo_s, hi_s = tr[SIMPLE].min(), tr[SIMPLE].max()

rows = []
for kind, cols, tag in [("logit", SIMPLE, "logit_3"), ("logit", BASE, "logit_26"),
                        ("xgb", BASE, "xgb_26")]:
    m = fit(kind, cols)
    s_raw = m.predict_proba(qa[cols])[:, 1]
    lo_c = lo_s if tag == "logit_3" else lo
    hi_c = hi_s if tag == "logit_3" else hi
    s_clip = m.predict_proba(clipped(qa, cols, lo_c, hi_c))[:, 1]
    rows.append({"model": tag, "auroc_raw": round(roc_auc_score(y, s_raw), 4),
                 "auroc_clipped": round(roc_auc_score(y, s_clip), 4),
                 "delta": round(roc_auc_score(y, s_raw) - roc_auc_score(y, s_clip), 4)})

df = pd.DataFrame(rows)
(OUT / "clipping_test.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
print(df.to_string(index=False))

# how many QA rows are above the training max on each length feature
print("\nQA rows above training max:")
for c in ["n_words", "n_chars", "n_sentences"]:
    print(f"  {c:12s} {(qa[c] > tr[c].max()).mean():.3f}")
