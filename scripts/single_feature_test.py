"""Single-feature XGBoost: why does a predictive in-domain feature fail OOD?"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(r"G:/PROJECT/HaluRISC")
feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
tr, te = feat[feat.split == "train"], feat[feat.split == "test"]
qa = ext[ext.task == "qa"]
y = qa.label.values

print(f"{'depth':>5s} {'trees':>6s} {'in':>7s} {'ood':>7s} {'spearman':>9s} {'p05':>6s} {'p95':>6s}")
for depth in [1, 2, 3, 5]:
    for trees in [10, 25, 100, 300]:
        m = XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=0.05,
                          subsample=0.7, colsample_bytree=1.0, eval_metric="logloss",
                          n_jobs=-1, random_state=42)
        m.fit(tr[["overlap_answer_context"]], tr.label)
        si = m.predict_proba(te[["overlap_answer_context"]])[:, 1]
        so = m.predict_proba(qa[["overlap_answer_context"]])[:, 1]
        rho = qa[["overlap_answer_context"]].assign(s=so).corr(method="spearman").iloc[0, 1]
        print(f"{depth:5d} {trees:6d} {roc_auc_score(te.label, si):7.3f} {roc_auc_score(y, so):7.3f} "
              f"{rho:9.3f} {np.percentile(so, 5):6.3f} {np.percentile(so, 95):6.3f}")

print("\nlogistic on the same single feature:")
from sklearn.linear_model import LogisticRegression
m = LogisticRegression(max_iter=2000).fit(tr[["overlap_answer_context"]], tr.label)
so = m.predict_proba(qa[["overlap_answer_context"]])[:, 1]
print(f"in {roc_auc_score(te.label, m.predict_proba(te[['overlap_answer_context']])[:, 1]):.3f} "
      f"ood {roc_auc_score(y, so):.3f}")

print("\noverlap distribution:")
print("train quantiles", np.round(tr.overlap_answer_context.quantile([0, .25, .5, .75, 1]).values, 3))
print("qa    quantiles", np.round(qa.overlap_answer_context.quantile([0, .25, .5, .75, 1]).values, 3))
