"""Support-matched evaluation: does the model-class gap vanish inside the source support?"""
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

lo, hi = tr[BASE].min(), tr[BASE].max()
inside = np.ones(len(qa), dtype=bool)
for c in BASE:
    inside &= (qa[c].values >= lo[c]) & (qa[c].values <= hi[c])

# looser support: within the 1st-99th percentile of each source feature
lo1, hi1 = tr[BASE].quantile(0.01), tr[BASE].quantile(0.99)
inside_loose = np.ones(len(qa), dtype=bool)
for c in BASE:
    inside_loose &= (qa[c].values >= lo1[c]) & (qa[c].values <= hi1[c])

print("QA rows inside strict support:", int(inside.sum()), "/", len(qa),
      "pos", int(qa.label.values[inside].sum()))
print("QA rows inside p1-p99 support:", int(inside_loose.sum()), "/", len(qa),
      "pos", int(qa.label.values[inside_loose].sum()))


def fit(kind, cols):
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)) if kind == "logit"
         else XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                            colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42))
    m.fit(tr[cols], tr.label)
    return m


rows = []
for kind, cols, tag in [("logit", SIMPLE, "logit_3"), ("logit", BASE, "logit_26"), ("xgb", BASE, "xgb_26")]:
    m = fit(kind, cols)
    s = m.predict_proba(qa[cols])[:, 1]
    for name, mask in [("all", np.ones(len(qa), bool)), ("strict", inside), ("p1_p99", inside_loose)]:
        yy = qa.label.values[mask]
        if yy.min() == yy.max() or mask.sum() < 30:
            rows.append({"model": tag, "subset": name, "n": int(mask.sum()), "auroc": None})
            continue
        rows.append({"model": tag, "subset": name, "n": int(mask.sum()),
                     "pos": int(yy.sum()), "auroc": round(roc_auc_score(yy, s[mask]), 4)})

df = pd.DataFrame(rows)
(OUT / "support_matched.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
print(df.to_string(index=False))
