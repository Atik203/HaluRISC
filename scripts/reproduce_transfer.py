"""Reproduce the transfer experiments end to end.

Trains the controlled learners on HaluEval, evaluates them on the natural
RAGTruth QA rows, repeats the label-budget curve, and writes per-row scores,
a summary, and input hashes.

Run from the repo root:

  .venv/Scripts/python.exe scripts/reproduce_transfer.py

Outputs (default artifacts/results/negative_result/reproduce/):
  scores_qa.csv     per-row scores for every learner on the 900 QA rows
  summary.json      AUROC per learner per task, plus the label-budget table
  hashes.json       SHA-256 of the three input parquet files
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
META = {"sample_id", "item_idx", "label", "split", "n_words", "n_chars"}
NLI = ["nli_ctx_entails_ans", "nli_ctx_contradicts_ans", "nli_ctx_neutral_ans",
       "nli_ans_entails_ctx", "nli_ans_contradicts_ctx", "nli_ans_neutral_ctx"]
SIMPLE = ["overlap_answer_context", "log_n_words", "log_n_chars"]
MONO = {"overlap_answer_context": -1, "log_n_words": 1, "log_n_chars": 1}
TASKS = ("qa", "summarization", "data_to_text")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load():
    feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
    ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
    for d in (feat, ext):
        d["log_n_words"] = np.log1p(d["n_words"])
        d["log_n_chars"] = np.log1p(d["n_chars"])
    return feat, ext


def learner(name: str):
    if name.startswith("logit"):
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    if name == "xgb_monotone":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.7,
                             colsample_bytree=1.0, eval_metric="logloss", n_jobs=-1,
                             random_state=42, monotone_constraints=MONO)
    return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.7,
                         colsample_bytree=0.7, eval_metric="logloss", n_jobs=-1, random_state=42)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/results/negative_result/reproduce")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    feat, ext = load()
    base = [c for c in feat.columns if c not in META]
    tr = feat[feat.split == "train"]

    specs = {
        "logit_3": ("logit", SIMPLE),
        "logit_26": ("logit", base),
        "nli_only": ("logit", NLI),
        "xgb_3": ("xgb", SIMPLE),
        "xgb_26": ("xgb", base),
        "xgb_monotone_3": ("xgb_monotone", SIMPLE),
    }

    rows, summary = [], {"auroc": {}, "expected": {
        "logit_3": 0.793, "logit_26": 0.786, "nli_only": 0.342,
        "xgb_3": 0.649, "xgb_26": 0.537, "xgb_monotone_3": 0.697}}
    for name, (kind, cols) in specs.items():
        model = learner(kind)
        model.fit(tr[cols], tr.label)
        summary["auroc"][name] = {}
        for task in TASKS:
            te = ext[(ext.task == task) & (ext.split == "test")]
            s = model.predict_proba(te[cols])[:, 1]
            summary["auroc"][name][task] = round(float(roc_auc_score(te.label, s)), 4)
            if task == "qa":
                for sid, y, p in zip(te.sample_id, te.label, s):
                    rows.append({"model": name, "sample_id": sid, "label": int(y), "score": float(p)})

    pd.DataFrame(rows).to_csv(args.out / "scores_qa.csv", index=False)

    # Label budget, three sampling seeds per k.
    cal = pd.read_parquet(ROOT / "data/processed/calibration_features.parquet")
    cal["log_n_words"] = np.log1p(cal["n_words"])
    cal["log_n_chars"] = np.log1p(cal["n_chars"])
    qa = ext[ext.task == "qa"]
    budget = []
    for k in [50, 100, 250, 500, 1000, 5034]:
        vals = {n: [] for n in ["length_only", "logit_3", "logit_26", "xgb_26"]}
        for seed in [42, 7, 123]:
            if k >= len(cal):
                sub = cal
            else:
                rng = np.random.default_rng(seed)
                idx = np.concatenate([rng.choice(cal.index[cal.label == c],
                                                 size=max(2, int(round(k * (cal.label == c).mean()))),
                                                 replace=False) for c in (0, 1)])
                sub = cal.loc[idx]
            for n, (kind, cols) in {"length_only": ("logit", ["log_n_words", "log_n_chars"]),
                                    "logit_3": ("logit", SIMPLE),
                                    "logit_26": ("logit", base),
                                    "xgb_26": ("xgb", base)}.items():
                m = learner(kind)
                m.fit(sub[cols], sub.label)
                vals[n].append(float(roc_auc_score(qa.label, m.predict_proba(qa[cols])[:, 1])))
        budget.append({"k": k, **{n: round(float(np.mean(v)), 4) for n, v in vals.items()}})
    summary["label_budget"] = budget

    hashes = {p.name: sha256(p) for p in [
        ROOT / "data/processed/features_full.parquet",
        ROOT / "data/processed/external_features.parquet",
        ROOT / "data/processed/calibration_features.parquet",
    ]}
    (args.out / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{'learner':16s} {'QA':>6s} {'expected':>9s} {'match':>6s}")
    for name, v in summary["auroc"].items():
        exp = summary["expected"][name]
        print(f"{name:16s} {v['qa']:6.3f} {exp:9.3f} {abs(v['qa'] - exp) <= 0.002!s:>6s}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
