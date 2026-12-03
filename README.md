# Leakage-free re-analysis pipeline

```bash
pip install -r requirements.txt     # PyYAML not needed; settings are in config.json
# 1. put the expanded file at data/Neonatal_ADR_Expanded_Dataset.csv (or edit config.json → data.path)
# 2. smoke test on ~3,000 pseudo-reports (10–20 min)
python run_all.py --config config.json --sample-reports 3000
# 3. full run
python run_all.py --config config.json
```

Self-test without the real data:
```bash
python tools/make_synthetic.py --reports 3000 --out data/synthetic_expanded.csv
python run_all.py --config config_synthetic.yaml --skip temporal
```

## Supplementary fuzzy analysis

`adrsev/fuzzy.py` builds an interval type-2 fuzzy consensus of the four DPA methods:
- **Inputs:** lower bound, point estimate and upper bound of PRR, ROR, IC and EBGM.
- **Memberships:** each value is mapped onto a common log2 relative-reporting scale.
- **Aggregation:** a Choquet integral over a fuzzy measure that treats PRR and ROR as redundant.
- **Categories:** pairs are classed as robust, uncertain or no signal.
- **Comparison:** stability against the crisp all-4 rule over 100 report-level bootstraps.

It needs no model training (about 4 min on the full data). Run only this stage:
`python run_all.py --skip models secondary lenient temporal`. Outputs go to `results/supplementary/fuzzy/`, including `fuzzy_text.md` with Methods/Results/Discussion text auto-filled from the numbers.

## Labels

| Tier | Strict (DE > LT > HO = DS = CA > RI > OT) | Lenient (DS, CA promoted) |
|---|---|---|
| 4 | Death | Death |
| 3 | Life-threatening | Life-threatening, Disability, Congenital anomaly |
| 2 | Hospitalisation, Disability, Congenital anomaly | Hospitalisation |
| 1 | Required intervention | Required intervention |
| 0 | Other medically important (OT) | Other medically important |

The explicit `outcome_non_serious` flag (1,992 rows) maps to tier 0. With this, the strict and lenient counts on the full file reproduce your Table 12 exactly. Note that the `severity_label` column stored in the file uses a different mapping (OT-only = Moderate, RI = Serious); the original Table 6 used that mapping.

Tasks: `binary_hosp` (tier ≥ 2, i.e. the original Task A), `binary_acute` (tier ≥ 3), and `ordinal4` (tiers 0+1 merged because RI is 0.2%). Set `labels.include_legacy_5class: true` to also rerun the original 5-class task.

## Runtime guide (588k analysis rows)

Featurisation per outer fold ≈ 6 DPA/MGPS fits. Six models × 3 feature sets × 3 tasks × 5 folds, plus HistGBM on 3 extra sets and the lenient rerun. Measured: a 3,000-report sample (66k rows) took 49 min on 2 CPU cores, about 10 min of it the bootstrap. Expect roughly **4–8 h on an 8–16-core workstation** for the full run. To speed it up: drop `AdaBoost`/`MLP` from `primary_models`, lower `n_estimators`, or run `--skip secondary lenient` first.

## Outputs
```
results/
  run.log, primary_results.pkl
  manuscript/   Table1–6 (.csv/.tex/.md), Fig1–5 (.png/.pdf), abstract_numbers.txt
  supplementary/ fold metrics, all-model tables, per-class, subgroups, signal pairs, extra figures
```
