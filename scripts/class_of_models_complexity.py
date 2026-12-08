"""Model-complexity sweep: in-domain vs OOD AUROC for tree ensembles and linear heads."""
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
META = {"sample_id", "item_idx", "label", "split"}
FEATS = [c for c in feat.columns if c not in META]
for d in (feat, ext):
    d["log_n_words"] = np.log1p(d["n_words"])
    d["log_n_chars"] = np.log1p(d["n_chars"])

tr = feat[feat.split == "train"]
te = feat[feat.split == "test"]
qa = ext[ext.task == "qa"]
y = qa.label.values

rows = []
for depth in [1, 2, 3, 5]:
    for trees in [25, 50, 100, 300]:
        m = XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=0.05, subsample=0.7,
                          colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)
        m.fit(tr[FEATS], tr.label)
        s_in = m.predict_proba(te[FEATS])[:, 1]
        s_out = m.predict_proba(qa[FEATS])[:, 1]
        rows.append({"model": "xgb", "depth": depth, "trees": trees,
                     "auroc_in": round(roc_auc_score(te.label, s_in), 4),
                     "auroc_ood": round(roc_auc_score(y, s_out), 4),
                     "ood_score_sd": round(float(np.std(s_out)), 4),
                     "ood_flag": round(float((s_out >= 0.5).mean()), 3)})
        print(f"xgb d{depth} t{trees:3d} | in {rows[-1]['auroc_in']:.3f} | ood {rows[-1]['auroc_ood']:.3f} "
              f"| sd {rows[-1]['ood_score_sd']:.3f} | flag {rows[-1]['ood_flag']:.3f}")

for C in [0.01, 0.1, 1.0, 10.0]:
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=C))
    m.fit(tr[FEATS], tr.label)
    s_in = m.predict_proba(te[FEATS])[:, 1]
    s_out = m.predict_proba(qa[FEATS])[:, 1]
    rows.append({"model": "logit", "C": C,
                 "auroc_in": round(roc_auc_score(te.label, s_in), 4),
                 "auroc_ood": round(roc_auc_score(y, s_out), 4),
                 "ood_score_sd": round(float(np.std(s_out)), 4),
                 "ood_flag": round(float((s_out >= 0.5).mean()), 3)})
    print(f"logit C{C:5.2f} | in {rows[-1]['auroc_in']:.3f} | ood {rows[-1]['auroc_ood']:.3f} "
          f"| sd {rows[-1]['ood_score_sd']:.3f} | flag {rows[-1]['ood_flag']:.3f}")

(OUT / "complexity_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
