"""Can monotone constraints restore transfer when support shifts?"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(r"G:/PROJECT/HaluRISC")
feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
for d in (feat, ext):
    d["log_n_words"] = np.log1p(d.n_words)
    d["log_n_chars"] = np.log1p(d.n_chars)
tr, te = feat[feat.split == "train"], feat[feat.split == "test"]
qa = ext[ext.task == "qa"]
y = qa.label.values

ONE = ["overlap_answer_context"]
THREE = ["overlap_answer_context", "log_n_words", "log_n_chars"]
MONO1 = {"overlap_answer_context": -1}
MONO3 = {"overlap_answer_context": -1, "log_n_words": 1, "log_n_chars": 1}

print(f"{'arm':30s} {'in':>7s} {'ood':>7s}")
for name, cols, mono, depth in [
    ("xgb1 free d1", ONE, None, 1),
    ("xgb1 mono d1", ONE, MONO1, 1),
    ("xgb1 mono d3", ONE, MONO1, 3),
    ("xgb3 free d1", THREE, None, 1),
    ("xgb3 mono d1", THREE, MONO3, 1),
    ("xgb3 mono d3", THREE, MONO3, 3),
]:
    m = XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.05, subsample=0.7,
                      colsample_bytree=1.0, eval_metric="logloss", n_jobs=-1, random_state=42,
                      monotone_constraints=mono)
    m.fit(tr[cols], tr.label)
    si = m.predict_proba(te[cols])[:, 1]
    so = m.predict_proba(qa[cols])[:, 1]
    print(f"{name:30s} {roc_auc_score(te.label, si):7.3f} {roc_auc_score(y, so):7.3f}")
