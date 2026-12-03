"""Synthetic stand-in with the SAME schema as the expanded neonatal file (for smoke-testing only)."""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--reports", type=int, default=4000)
ap.add_argument("--out", default="data/synthetic_expanded.csv")
a = ap.parse_args()
rng = np.random.default_rng(7)
DRUGS = [f"DRUG_{i:04d}" for i in range(500)]
ADRS = [f"Adr term {i:04d}" for i in range(700)] + ["Foetal Exposure During Pregnancy", "Maternal Drugs Affecting Foetus"]
REASONS = [f"Indication {i}" for i in range(120)]
dw = 1 / np.arange(1, len(DRUGS) + 1) ** 1.1; dw /= dw.sum()
aw = 1 / np.arange(1, len(ADRS) + 1) ** 0.9; aw /= aw.sum()
d_eff = rng.normal(0, 0.8, len(DRUGS))
a_eff = rng.normal(0, 1.0, len(ADRS))
names = {"DE": "Died", "LT": "Life Threatening", "HO": "Hospitalized", "DS": "Disabled",
         "CA": "Congenital Anomaly", "RI": "Required Intervention", "OT": "Other Outcomes"}
rows = []
for r in range(a.reports):
    ds = rng.choice(len(DRUGS), rng.integers(1, 4), replace=False, p=dw)
    ad = rng.choice(len(ADRS), rng.integers(1, 9), replace=False, p=aw)
    age = rng.choice([np.nan, *range(0, 200)], p=[0.3] + [0.7 / 200] * 200)
    wt = np.nan if rng.random() < 0.42 else round(rng.uniform(0.6, 5), 2)
    sex = rng.choice(["Male", "Female", "Not Specified"], p=[.48, .48, .04])
    risk = d_eff[ds].mean() + a_eff[ad].mean() + (0.6 if (age == age and age < 5) else 0) + (0.5 if wt == wt and wt < 1.2 else 0)
    codes = set()
    if rng.random() < 1 / (1 + np.exp(-(risk - 1.8))): codes.add("DE")
    if rng.random() < 1 / (1 + np.exp(-(risk - 2.5))): codes.add("LT")
    if rng.random() < 1 / (1 + np.exp(-(risk + 0.3))): codes.add("HO")
    if rng.random() < 0.04: codes.add("DS")
    if rng.random() < 0.10: codes.add("CA")
    if rng.random() < 0.01: codes.add("RI")
    if rng.random() < 0.55 or not codes: codes.add("OT")
    tier = max({"DE": 4, "LT": 3, "HO": 2, "DS": 2, "CA": 2, "RI": 1, "OT": 0}[c] for c in codes)
    lab = ["Non-Serious", "Moderate", "Serious", "Critical", "Fatal"][tier]
    reason = rng.choice(REASONS)
    for d in ds:
        for j in ad:
            rows.append({
                "drug": DRUGS[d], "adr": ADRS[j], "reason_for_use": reason,
                "outcomes": "; ".join(names[c] for c in sorted(codes)), "sex": sex,
                "age_raw": "Not Specified" if age != age else f"{int(age)} DAY", "age_days": age,
                "weight_raw": "Not Specified" if wt != wt else f"{wt} KG", "weight_kg": wt,
                "outcome_died": int("DE" in codes), "outcome_life_threatening": int("LT" in codes),
                "outcome_hospitalized": int("HO" in codes), "outcome_disabled": int("DS" in codes),
                "outcome_congenital_anomaly": int("CA" in codes), "outcome_required_intervention": int("RI" in codes),
                "outcome_other": int("OT" in codes), "outcome_unknown": 0,
                "severity_label": lab, "severity_score": tier, "serious_binary": int(tier >= 2)})
df = pd.DataFrame(rows)
import os; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
df.to_csv(a.out, index=False)
print(f"wrote {len(df):,} rows from {a.reports:,} reports -> {a.out}")
