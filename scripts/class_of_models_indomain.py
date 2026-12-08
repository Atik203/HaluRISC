"""In-domain vs out-of-domain AUROC for the cheap-detector class."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(r"G:/PROJECT/HaluRISC")
OUT = ROOT / "artifacts/results/negative_result"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")

META = {"sample_id", "item_idx", "label", "split"}
FEATS = [c for c in feat.columns if c not in META]
LEN = ["n_words", "n_chars"]
NLI = ["nli_ctx_entails_ans", "nli_ctx_contradicts_ans", "nli_ctx_neutral_ans",
       "nli_ans_entails_ctx", "nli_ans_contradicts_ctx", "nli_ans_neutral_ctx"]

tr = feat[feat.split == "train"]
te = feat[feat.split == "test"]
qa = ext[ext.task == "qa"]

y = qa.label.values
preds = {}

# training-free
preds["heuristic"] = (1 - qa.overlap_answer_context.values, 1 - te.overlap_answer_context.values)

tr_len = np.column_stack([np.log1p(tr.n_words.values), np.log1p(tr.n_chars.values)])
te_len = np.column_stack([np.log1p(te.n_words.values), np.log1p(te.n_chars.values)])
qa_len = np.column_stack([np.log1p(qa.n_words.values), np.log1p(qa.n_chars.values)])
m = LogisticRegression(max_iter=2000).fit(tr_len, tr.label)
preds["length_only"] = (m.predict_proba(qa_len)[:, 1], m.predict_proba(te_len)[:, 1])

m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(tr[NLI], tr.label)
preds["nli_only"] = (m.predict_proba(qa[NLI])[:, 1], m.predict_proba(te[NLI])[:, 1])

for name, model in [
    ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    ("random_forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42)),
    ("xgboost", XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                              colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)),
]:
    model.fit(tr[FEATS], tr.label)
    preds[name] = (model.predict_proba(qa[FEATS])[:, 1], model.predict_proba(te[FEATS])[:, 1])

rows = []
for name, (s_ood, s_ind) in preds.items():
    rows.append({"model": name,
                 "auroc_in": round(roc_auc_score(te.label, s_ind), 4),
                 "auroc_ood": round(roc_auc_score(y, s_ood), 4)})

# paired bootstrap: heuristic minus each model on OOD
diff = {}
h = preds["heuristic"][0]
n = len(y)
for name, (s, _) in preds.items():
    if name == "heuristic":
        continue
    d = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], h[idx]) - roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    diff[name] = {"delta": round(float(roc_auc_score(y, h) - roc_auc_score(y, s)), 4),
                  "ci95": [round(float(lo), 4), round(float(hi), 4)]}

res = {"table": rows, "heuristic_minus": diff}
(OUT / "indomain_vs_ood.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

print(f"{'model':14s} {'in-domain':>10s} {'OOD':>8s} {'drop':>8s}")
for r in rows:
    print(f"{r['model']:14s} {r['auroc_in']:10.3f} {r['auroc_ood']:8.3f} {r['auroc_in']-r['auroc_ood']:8.3f}")
print("\nheuristic minus model (OOD AUROC), 95% bootstrap CI:")
for k, v in diff.items():
    print(f"  {k:14s} {v['delta']:+.3f}  {v['ci95']}")
