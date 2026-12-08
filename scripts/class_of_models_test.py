"""Class-of-models transfer test.

Train cheap hallucination detectors on HaluEval QA, evaluate on the natural
RAGTruth QA test split (900 rows). Optional adaptation arm adds RAGTruth
summarization and data-to-text training rows, mirroring m3.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from xgboost import XGBClassifier

ROOT = Path(r"G:/PROJECT/HaluRISC")
OUT = ROOT / "artifacts/results/negative_result"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")

META = {"sample_id", "item_idx", "label", "split"}
FEATS = [c for c in feat.columns if c not in META]
assert FEATS == [c for c in ext.columns if c not in META and c in feat.columns][: len(FEATS)]

train_src = feat[feat.split == "train"].copy()
qa = ext[(ext.task == "qa")].copy()
adapt = ext[(ext.task != "qa") & (ext.split == "train")].copy()

print("source train", len(train_src), "| qa test", len(qa), "pos", int(qa.label.sum()), "| adapt", len(adapt))

LEN = ["n_words", "n_chars"]
NLI = ["nli_ctx_entails_ans", "nli_ctx_contradicts_ans", "nli_ctx_neutral_ans",
       "nli_ans_entails_ctx", "nli_ans_contradicts_ctx", "nli_ans_neutral_ctx"]


def build(name):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42)
    if name == "xgboost":
        return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                             subsample=0.7, colsample_bytree=0.7, eval_metric="logloss",
                             n_jobs=-1, random_state=42)
    raise ValueError(name)


def loglen(df):
    return np.column_stack([np.log1p(df.n_words.values), np.log1p(df.n_chars.values)])


def report(y, s):
    pred = (s >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    auc = roc_auc_score(y, s)
    bs = []
    n = len(y)
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        bs.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"auroc": round(auc, 4), "auroc_ci95": [round(lo, 4), round(hi, 4)],
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "flag_rate": round(float(pred.mean()), 4)}


y = qa.label.values
results = {"meta": {"train_rows": len(train_src), "test_rows": len(qa),
                    "prevalence": round(float(y.mean()), 4),
                    "all_positive_f1": round(float(2 * y.mean() / (1 + y.mean())), 4)},
           "arms": {}}

# no-training baselines
results["arms"].setdefault("source_only", {})
results["arms"]["source_only"]["heuristic"] = report(y, 1 - qa.overlap_answer_context.values)

for arm, extra in [("source_only", None), ("adapted", adapt)]:
    results["arms"].setdefault(arm, {})
    tr = train_src if extra is None else pd.concat([train_src, extra], ignore_index=True)
    ytr = tr.label.values

    # length-only
    m = LogisticRegression(max_iter=2000)
    m.fit(loglen(tr), ytr)
    results["arms"][arm]["length_only"] = report(y, m.predict_proba(loglen(qa))[:, 1])

    # NLI-only
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(tr[NLI], ytr)
    results["arms"][arm]["nli_only"] = report(y, m.predict_proba(qa[NLI])[:, 1])

    # full cheap models
    for name in ["logistic", "random_forest", "xgboost"]:
        m = build(name)
        m.fit(tr[FEATS], ytr)
        results["arms"][arm][name] = report(y, m.predict_proba(qa[FEATS])[:, 1])

(OUT / "class_of_models_qa.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

print(json.dumps(results["meta"], indent=1))
for arm, models in results["arms"].items():
    print("\n==", arm)
    for k, v in models.items():
        print(f"  {k:14s} AUROC {v['auroc']:.3f} {v['auroc_ci95']}  F1 {v['f1']:.3f}  flag {v['flag_rate']:.3f}")
