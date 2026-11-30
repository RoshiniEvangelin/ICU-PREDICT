"""Break down test-set performance by age band, sex, and admission type.

Usage: python scripts/subgroup_analysis.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from icu_predict.config import load_config
from icu_predict.models.common import classification_metrics

cfg = load_config()
out = Path(cfg["paths"]["outputs_dir"])
proc = Path(cfg["paths"]["processed_dir"])

preds = pd.read_parquet(out / "reports/test_predictions.parquet")
ds = pd.read_parquet(proc / "dataset.parquet")
static = ds[["stay_id", "age", "male", "emergency_admission"]].drop_duplicates("stay_id")
preds = preds.merge(static, on="stay_id", how="left")

bundle = joblib.load(out / "models/deterioration_model.joblib")
threshold = bundle["threshold"]
model_name = bundle["model_name"]
print(f"Using {model_name}'s calibrated probabilities (column 'prob') at threshold {threshold:.4f}\n")


def age_band(a):
    if a < 50:
        return "<50"
    if a < 65:
        return "50-64"
    if a < 80:
        return "65-79"
    return "80+"


preds["age_band"] = preds["age"].apply(age_band)
preds["sex"] = preds["male"].map({1: "Male", 0: "Female"})
preds["admission"] = preds["emergency_admission"].map({1: "Emergency", 0: "Non-emergency"})


def summarize(df, group_col):
    rows = []
    for g, d in df.groupby(group_col):
        n_stays = d["stay_id"].nunique()
        n_pos = int(d["label"].sum())
        n_neg = len(d) - n_pos
        if n_pos == 0 or n_neg == 0:
            rows.append({"group": g, "n_rows": len(d), "n_stays": n_stays, "n_positive": n_pos,
                         "auroc": float("nan"), "auprc": float("nan"), "ppv": float("nan"),
                         "sensitivity": float("nan"), "note": "too few positives/negatives to score"})
            continue
        m = classification_metrics(d["label"].to_numpy(), d["prob"].to_numpy(), threshold)
        rows.append({"group": g, "n_rows": len(d), "n_stays": n_stays, "n_positive": n_pos,
                     "auroc": round(m["auroc"], 3), "auprc": round(m["auprc"], 3),
                     "ppv": round(m["ppv"], 3), "sensitivity": round(m["sensitivity"], 3), "note": ""})
    return pd.DataFrame(rows)


results = []
for col in ["age_band", "sex", "admission"]:
    r = summarize(preds, col)
    r.insert(0, "dimension", col)
    results.append(r)

table = pd.concat(results, ignore_index=True)
table.to_csv(out / "reports/subgroup_analysis.csv", index=False)
print(table.to_string(index=False))
