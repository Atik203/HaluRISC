"""Deep validation v2: log-scaled lengths, overlap-only, monotone arm."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier

ROOT = Path(r"G:/PROJECT/HaluRISC")
OUT = ROOT / "artifacts/results/negative_result"
rng = np.random.default_rng(42)

feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
META = {"sample_id", "item_idx", "label", "split"}
FEATS = [c for c in feat.columns if c not in META]
NLI = ["nli_ctx_entails_ans", "nli_ctx_contradicts_ans", "nli_ctx_neutral_ans",
       "nli_ans_entails_ctx", "nli_ans_contradicts_ctx", "nli_ans_neutral_ctx"]
NO_NLI = [c for c in FEATS if c not in NLI]
LEN = ["n_words", "n_chars"]

tr, te = feat[feat.split == "train"].copy(), feat[feat.split == "test"].copy()
qa = ext[ext.task == "qa"].copy()
for d in (tr, te, qa):
    for c in LEN:
        d["log_" + c] = np.log1p(d[c])
LOGLEN = ["log_n_words", "log_n_chars"]
y = qa.label.values


def ece(y_true, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return float(e)


def auc_ci(y_true, s, n=1000):
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        bs.append(roc_auc_score(y_true[idx], s[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


MONO = {c: 0 for c in FEATS}
MONO.update({"overlap_answer_context": -1, "jaccard_ans_ctx": -1, "nli_ctx_entails_ans": -1,
             "cosine_ctx_ans": -1, "nli_ctx_contradicts_ans": 1, "novel_entity_ratio": 1,
             "novel_numbers": 1})


def fit_predict(kind, cols, seed=42, monotone=None):
    if kind == "logit":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        m.fit(tr[cols], tr.label)
    elif kind == "rf":
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        m.fit(tr[cols], tr.label)
    else:
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                          colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=seed,
                          monotone_constraints=monotone)
        m.fit(tr[cols], tr.label)
    return m.predict_proba(qa[cols])[:, 1]


scores = {"heuristic": 1 - qa.overlap_answer_context.values}
scores["overlap_only"] = fit_predict("logit", ["overlap_answer_context"])
scores["length_only"] = fit_predict("logit", LOGLEN)
scores["overlap+length"] = fit_predict("logit", ["overlap_answer_context"] + LOGLEN)
scores["overlap+length+cosine"] = fit_predict("logit", ["overlap_answer_context", "cosine_ctx_ans"] + LOGLEN)
scores["nli_only"] = fit_predict("logit", NLI)
scores["base_no_nli"] = fit_predict("xgb", NO_NLI)
scores["base_all"] = fit_predict("xgb", FEATS)
scores["base_all_monotone"] = fit_predict("xgb", FEATS, monotone=MONO)

out = {"meta": {"rows": len(qa), "positives": int(y.sum())}, "models": {}, "stability": {}}
for name, s in scores.items():
    out["models"][name] = {"auroc": round(roc_auc_score(y, s), 4), "auroc_ci95": auc_ci(y, s),
                           "brier": round(brier_score_loss(y, np.clip(s, 0, 1)), 4),
                           "ece": round(ece(y, np.clip(s, 0, 1)), 4),
                           "flag_rate": round(float((s >= 0.5).mean()), 3)}

for name, kind, cols in [("base_all", "xgb", FEATS), ("base_noli", "xgb", NO_NLI),
                         ("rf_all", "rf", FEATS), ("monotone", "xgb", FEATS)]:
    vals = [roc_auc_score(y, fit_predict(kind, cols, seed=sd, monotone=MONO if name == "monotone" else None))
            for sd in [42, 7, 123, 2024, 9]]
    out["stability"][name] = {"mean": round(float(np.mean(vals)), 4),
                              "sd": round(float(np.std(vals)), 4),
                              "runs": [round(float(v), 4) for v in vals]}

(OUT / "deep_validation_v2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

print(f"{'model':24s} {'AUROC':>6s} {'CI':>18s} {'ECE':>6s} {'flag':>6s}")
for k, v in out["models"].items():
    print(f"{k:24s} {v['auroc']:6.3f} {str(v['auroc_ci95']):>18s} {v['ece']:6.3f} {v['flag_rate']:6.3f}")
print("\nstability:")
for k, v in out["stability"].items():
    print(f"  {k:12s} {v['mean']:.3f} +/- {v['sd']:.3f}  {v['runs']}")
