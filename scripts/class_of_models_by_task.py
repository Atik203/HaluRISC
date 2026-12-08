"""Linear vs tree across RAGTruth tasks: QA, summarisation, data-to-text."""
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

BASE = [c for c in feat.columns if c not in {"sample_id", "item_idx", "label", "split", "n_words", "n_chars"}]
SIMPLE = ["overlap_answer_context", "log_n_words", "log_n_chars"]
tr = feat[feat.split == "train"]
adapt = ext[(ext.task != "qa") & (ext.split == "train")]


def model(kind):
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                         colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)


rows = []
for train_name, train_df in [("halu_only", tr), ("halu+adapt", pd.concat([tr, adapt], ignore_index=True))]:
    for kind, cols, tag in [("logit", SIMPLE, "logit_3"), ("logit", BASE, "logit_26"), ("xgb", BASE, "xgb_26")]:
        m = model(kind)
        m.fit(train_df[cols], train_df.label)
        for task in ["qa", "summarization", "data_to_text"]:
            te = ext[(ext.task == task) & (ext.split == "test")]
            if te.label.nunique() < 2:
                continue
            s = m.predict_proba(te[cols])[:, 1]
            rows.append({"train": train_name, "model": tag, "task": task, "n": len(te),
                         "pos": int(te.label.sum()), "auroc": round(roc_auc_score(te.label, s), 4)})

df = pd.DataFrame(rows)
(OUT / "transfer_by_task.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
print(df.pivot_table(index=["model", "train"], columns="task", values="auroc").round(3).to_string())
print()
print(df.pivot_table(index=["model", "train"], columns="task", values="n").to_string())
