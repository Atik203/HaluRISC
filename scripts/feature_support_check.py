"""Do OOD feature values fall inside the source training range?"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"G:/PROJECT/HaluRISC")
feat = pd.read_parquet(ROOT / "data/processed/features_full.parquet")
ext = pd.read_parquet(ROOT / "data/processed/external_features.parquet")

META = {"sample_id", "item_idx", "label", "split"}
tr = feat[feat.split == "train"]
qa = ext[ext.task == "qa"]
FEATS = [c for c in feat.columns if c not in META]

rows = []
for c in FEATS:
    lo, hi = tr[c].min(), tr[c].max()
    p1, p99 = tr[c].quantile(0.01), tr[c].quantile(0.99)
    v = qa[c]
    rows.append({
        "feature": c,
        "train_min": round(float(lo), 4), "train_max": round(float(hi), 4),
        "qa_min": round(float(v.min()), 4), "qa_max": round(float(v.max()), 4),
        "outside_full_range": round(float(((v < lo) | (v > hi)).mean()), 3),
        "outside_p1_p99": round(float(((v < p1) | (v > p99)).mean()), 3),
        "median_shift_sd": round(float((v.median() - tr[c].median()) / (tr[c].std() + 1e-9)), 2),
    })

out = pd.DataFrame(rows).sort_values("outside_p1_p99", ascending=False)
(ROOT / "artifacts/results/negative_result/feature_support.json").write_text(
    out.to_json(orient="records", indent=2), encoding="utf-8")
print(out.to_string(index=False))
