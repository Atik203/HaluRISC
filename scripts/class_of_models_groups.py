"""Feature-group ablation on the natural RAGTruth QA test split."""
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

GROUPS = {
    "overlap": ["overlap_answer_context"],
    "length": ["log_n_words", "log_n_chars"],
    "overlap_q": ["overlap_answer_question", "jaccard_ans_ctx", "jaccard_ans_q"],
    "numeric": ["n_numbers_answer", "n_numbers_context", "number_overlap_ratio", "novel_numbers"],
    "entity": ["n_entities_answer", "n_entities_context", "entity_overlap_ratio", "novel_entity_ratio"],
    "hedge": ["hedge_count", "hedge_density"],
    "nli": ["nli_ctx_entails_ans", "nli_ctx_contradicts_ans", "nli_ctx_neutral_ans",
            "nli_ans_entails_ctx", "nli_ans_contradicts_ctx", "nli_ans_neutral_ctx"],
    "cosine": ["cosine_ctx_ans", "cosine_q_ans"],
}

for d in (feat, ext):
    d["log_n_words"] = np.log1p(d["n_words"])
    d["log_n_chars"] = np.log1p(d["n_chars"])

tr = feat[feat.split == "train"]
qa = ext[ext.task == "qa"]
y = qa.label.values


def run(cols, kind="logit"):
    if kind == "logit":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    else:
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                          colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)
    m.fit(tr[cols], tr.label)
    return m.predict_proba(qa[cols])[:, 1]


def ci(s, n=1000):
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        bs.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


order = ["overlap", "length", "overlap_q", "numeric", "entity", "hedge", "cosine", "nli"]
rows = []
cum = []
for g in order:
    cum += GROUPS[g]
    for kind in ["logit", "xgb"]:
        s = run(cum, kind)
        rows.append({"arm": "+".join(order[: order.index(g) + 1]), "model": kind,
                     "n_features": len(cum), "auroc": round(roc_auc_score(y, s), 4),
                     "ci95": ci(s)})
    print(rows[-2]["arm"], "| logit %.3f | xgb %.3f" % (rows[-2]["auroc"], rows[-1]["auroc"]))

# leave-one-group-out from the full set
full = [c for c in feat.columns if c not in {"sample_id", "item_idx", "label", "split", "n_words", "n_chars"}]
full = full + ["log_n_words", "log_n_chars"]
loo = []
for g in order:
    cols = [c for c in full if c not in GROUPS[g]]
    s = run(cols, "logit")
    loo.append({"dropped": g, "n_features": len(cols), "auroc": round(roc_auc_score(y, s), 4)})
    print("drop", g, "->", loo[-1]["auroc"])

(OUT / "group_ablation.json").write_text(json.dumps({"cumulative": rows, "leave_one_out": loo}, indent=2),
                                         encoding="utf-8")
