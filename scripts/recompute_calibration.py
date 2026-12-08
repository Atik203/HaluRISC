"""P1.1/P1.2: recompute target calibration with the saved m3 checkpoint."""
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"G:/PROJECT/HaluRISC")
OUT = ROOT / "artifacts/results/negative_result"
rng = np.random.default_rng(42)

names = json.loads((ROOT / "artifacts/results/rebuild/fixed_hp/b6_feature_names.json").read_text(encoding="utf-8"))
M3 = names["m3"]
model = joblib.load(ROOT / "artifacts/models/b6_regen/xgboost_m3_seed_42.joblib")

cal = pd.read_parquet(ROOT / "data/processed/calibration_features.parquet")
qa = pd.read_parquet(ROOT / "data/processed/external_features.parquet")
qa = qa[qa.task == "qa"].copy()
for d in (cal, qa):
    d["source_ragtruth"] = 1
    d["n_words"] = np.log1p(d["n_words"])
    d["n_chars"] = np.log1p(d["n_chars"])

Xc, Xt = cal[M3], qa[M3]
yc, yt = cal.label.values, qa.label.values
sc = model.predict_proba(Xc)[:, 1]
st = model.predict_proba(Xt)[:, 1]

print("overlap cal/test ids:", len(set(cal.sample_id) & set(qa.sample_id)))
print("cal", len(cal), "pos", int(yc.sum()), "prevalence %.3f" % yc.mean())
print("test", len(qa), "pos", int(yt.sum()), "prevalence %.3f" % yt.mean())
print("AUROC test %.4f" % roc_auc_score(yt, st))


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def slope(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(m.coef_[0][0])


def row(name, p):
    bs = brier(yt, p)
    prior = yt.mean()
    return {"arm": name, "ece": round(ece(yt, p), 4), "brier": round(bs, 4),
            "bss": round(1 - bs / brier(yt, np.full(len(yt), prior)), 4),
            "slope": round(slope(yt, p), 3), "flag": round(float((p >= 0.5).mean()), 3)}


rows = [row("m3 raw", st)]
rows.append(row("prior (test prevalence)", np.full(len(yt), yt.mean())))

platt = LogisticRegression(C=1e6, max_iter=1000).fit(sc.reshape(-1, 1), yc)
p_platt = platt.predict_proba(st.reshape(-1, 1))[:, 1]
rows.append(row("m3 target Platt", p_platt))

iso = IsotonicRegression(out_of_bounds="clip").fit(sc, yc)
p_iso = iso.predict(st)
rows.append(row("m3 target isotonic", p_iso))

# Platt fitted on HaluEval validation would need HaluEval scores; report target only here.
df = pd.DataFrame(rows)
(OUT / "calibration_recomputed.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
print(df.to_string(index=False))
print("\nmax achievable BSS with a monotone calibration:",
      round(1 - min(brier(yt, p_platt), brier(yt, p_iso)) / brier(yt, np.full(len(yt), yt.mean())), 4))
