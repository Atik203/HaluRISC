"""Audit the new Research-Article claims against the frozen artifacts.

Every value below is read from a JSON produced by the transfer experiments.
Run from the repo root:

  .venv/Scripts/python.exe scripts/audit_new_claims.py
"""
import json
from pathlib import Path

ROOT = Path(r"G:/PROJECT/HaluRISC")
RES = ROOT / "artifacts/results/negative_result"
rows = []


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def check(label, paper, actual, tol=0.0006):
    ok = abs(float(paper) - float(actual)) <= tol
    rows.append((label, paper, actual, ok))


h2h = load("head_to_head.json")
deep = load("deep_validation_v2.json")
support = load("feature_support.json")
budget = load("label_budget.json")
cal = load("calibration_recomputed.json")
matched = load("support_matched.json")
mono3 = load("monotone3.json")

# Table XIII: controlled learner comparison
check("Table XIII logit-26", 0.786, h2h["logit_full"]["auroc"])
check("Table XIII logit-26 low", 0.749, h2h["logit_full"]["ci95"][0])
check("Table XIII logit-26 high", 0.822, h2h["logit_full"]["ci95"][1])
check("Table XIII logit-3", 0.793, h2h["logit_simple"]["auroc"])
check("Table XIII logit-3 low", 0.755, h2h["logit_simple"]["ci95"][0])
check("Table XIII logit-3 high", 0.829, h2h["logit_simple"]["ci95"][1])
check("Table XIII xgb-26", 0.537, h2h["xgb_full"]["auroc"])
check("Table XIII xgb-26 low", 0.491, h2h["xgb_full"]["ci95"][0])
check("Table XIII xgb-26 high", 0.580, h2h["xgb_full"]["ci95"][1])
check("Table XIII xgb-3", 0.649, h2h["xgb_simple"]["auroc"])
check("Table XIII xgb-3 low", 0.607, h2h["xgb_simple"]["ci95"][0])
check("Table XIII xgb-3 high", 0.688, h2h["xgb_simple"]["ci95"][1])
check("Table XIII monotone", 0.697, mono3["auroc_ood"])
check("Table XIII monotone in-domain", 0.997, mono3["auroc_in"])
check("Table XIII nli-only", 0.342, deep["models"]["nli_only"]["auroc"])
check("Table XIII nli low", 0.298, deep["models"]["nli_only"]["auroc_ci95"][0])
check("Table XIII nli high", 0.386, deep["models"]["nli_only"]["auroc_ci95"][1])
check("Table XIII rf mean", 0.514, deep["stability"]["rf_all"]["mean"])
check("Table XIII rf sd", 0.009, deep["stability"]["rf_all"]["sd"])

# Table XIV: support shift
import pandas as pd

by = {r["feature"]: r for r in support}
src = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
src = src[src.split == "train"]
tgt = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
tgt = tgt[tgt.task == "qa"]
for feat, key, paper_src, paper_tgt in [
    ("n_words", "n_words", 4, 101),
    ("n_chars", "n_chars", 27, 606),
    ("n_sentences", "n_sentences", 1, 5),
    ("overlap_answer_context", "overlap", 0.96, 0.69),
]:
    check(f"Table XIV {key} outside", {"n_words": 82.6, "n_chars": 80.8, "n_sentences": 38.6,
                                       "overlap": 0.0}[key],
          100 * by[feat]["outside_full_range"], tol=0.06)
    check(f"Table XIV {key} source median", paper_src, src[feat].median(), tol=0.01)
    check(f"Table XIV {key} target median", paper_tgt, tgt[feat].median(), tol=0.01)
strict = next(r for r in matched if r["subset"] == "strict")
check("Table XIV row-level outside", 84.1, 100 * (1 - strict["n"] / 900), tol=0.06)

# Table XV: label budget
keymap = {"length_only": 1, "logit_3": 2, "logit_26": 3, "xgb_26": 4}
paper_rows = {
    50: [0.723, 0.803, 0.739, 0.762],
    100: [0.723, 0.801, 0.782, 0.768],
    250: [0.728, 0.807, 0.797, 0.770],
    500: [0.732, 0.808, 0.815, 0.778],
    1000: [0.734, 0.808, 0.824, 0.810],
    5034: [0.739, 0.807, 0.832, 0.827],
}
for r in budget:
    k = int(r["k"])
    if k not in paper_rows:
        continue
    col = keymap[r["model"]] - 1
    check(f"Table XV k={k} {r['model']}", paper_rows[k][col], r["auroc_mean"])

# Calibration: Table IX target rows and the BSS claim
for arm, ece, brier, bss in [("m3 target Platt", 0.125, 0.161, -0.103),
                             ("m3 target isotonic", 0.126, 0.162, -0.106)]:
    row = next(r for r in cal if r["arm"] == arm)
    check(f"Table IX {arm} ECE", ece, row["ece"])
    check(f"Table IX {arm} Brier", brier, row["brier"])
    check(f"Table IX {arm} BSS", bss, row["bss"])

# Summary
bad = [r for r in rows if not r[3]]
print(f"checks {len(rows)} | pass {len(rows) - len(bad)} | fail {len(bad)}")
for label, paper, actual, ok in bad:
    print(f"  FAIL {label}: paper {paper} vs artifact {actual}")
