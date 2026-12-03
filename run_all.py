#!/usr/bin/env python
"""End-to-end re-analysis for JRK-26-0077 (major revision).

    python run_all.py --config config.yaml                  # full analysis
    python run_all.py --config config.yaml --sample-reports 3000   # quick smoke run
    python run_all.py --config config.yaml --skip lenient temporal

Stages
  1  load, outcome-code parsing, strict + lenient tiers, pseudo-report groups, audit tables
  2  descriptive signal characterisation + signal-vs-outcome analysis (whole data, not a model input)
  3  PRIMARY: report-grouped 5-fold CV, fold-local features, all models x primary feature sets (strict)
  4  SECONDARY feature sets (FS0 / no-TE variants) with the sensitivity model
  5  SENSITIVITY: lenient label scheme
  6  TEMPORAL validation (if a year column is configured)
  7  statistics (corrected t, DeLong, cluster bootstrap, Holm), subgroups, per-class, importance
  8  manuscript tables / figures / abstract numbers
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import yaml
except ImportError:  # PyYAML is optional; config.json needs only the standard library
    yaml = None

from adrsev import data as D
from adrsev import cv as CV
from adrsev import analysis as A
from adrsev import reporting as R
from adrsev import fuzzy as F

log = logging.getLogger("adrsev")


def setup_logging(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(outdir / "run.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--sample-reports", type=int, default=0, help="random subset of pseudo-reports (smoke test)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["secondary", "lenient", "temporal", "signal", "fuzzy", "models"])
    args = ap.parse_args()
    if args.config.lower().endswith(".json"):
        cfg = json.load(open(args.config, encoding="utf-8"))
    else:
        if yaml is None:
            sys.exit("PyYAML is not installed: run with --config config.json instead")
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg["labels"]["tier_names"] = {int(k): v for k, v in cfg["labels"]["tier_names"].items()}  # JSON keys are strings
    out = Path(cfg["output"]["dir"])
    setup_logging(out)
    T0 = time.time()
    dpi = cfg["output"]["figure_dpi"]
    dc = cfg["data"]

    # ------------------------------------------------------------------ 1. data
    if dc.get("raw_reports_path"):
        df = D.expand_raw_reports(cfg)
        gid_all = df.pop("report_id").values
        df.to_csv(out / "_reexpanded.csv", index=False)
        dc["path"] = str(out / "_reexpanded.csv")
    df = D.load(cfg)
    gid = (D.reconstruct_groups(df, cfg) if not dc.get("raw_reports_path")
           else pd.factorize(gid_all[: len(df)])[0])
    n_raw_rows, n_exact_dup = len(df), int(df.duplicated().sum())
    n_dedup = 0
    if cfg["groups"].get("dedupe_within_report", True) and not dc.get("raw_reports_path"):
        df, gid, n_dedup = D.dedupe_within_report(df, gid, cfg)
        log.info("Removed %s rows repeating a (report, drug, ADR) pair; %s rows remain",
                 f"{n_dedup:,}", f"{len(df):,}")
    codes = D.outcome_code_matrix(df, cfg)
    tiers = {s: D.derive_tiers(codes, sch) for s, sch in cfg["labels"]["schemes"].items()}
    keep = tiers[cfg["labels"]["primary_scheme"]].notna().values
    if (~keep).any():
        log.warning("Dropping %s rows without a recognised outcome code", f"{(~keep).sum():,}")
    df, codes, gid = df[keep].reset_index(drop=True), codes[keep].reset_index(drop=True), pd.factorize(gid[keep])[0]
    tiers = {s: t[keep].reset_index(drop=True) for s, t in tiers.items()}
    if args.sample_reports:
        rng = np.random.default_rng(cfg["cv"]["seed"])
        pick = rng.choice(gid.max() + 1, min(args.sample_reports, gid.max() + 1), replace=False)
        m = np.isin(gid, pick)
        df, codes, gid = df[m].reset_index(drop=True), codes[m].reset_index(drop=True), pd.factorize(gid[m])[0]
        tiers = {s: t[m].reset_index(drop=True) for s, t in tiers.items()}
        log.info("SMOKE RUN on %s pseudo-reports / %s rows", f"{gid.max() + 1:,}", f"{len(df):,}")
    attrs = D.row_attributes(df, gid, cfg)
    sub = D.subgroup_labels(attrs)
    base = {"drug": df[dc["drug_col"]].to_numpy(str), "adr": df[dc["adr_col"]].to_numpy(str),
            "reason": df[dc["reason_col"]].fillna("<missing>").to_numpy(str)}
    au = D.audit(df, codes, tiers, gid, attrs, cfg)
    au["cohort"] = pd.concat([pd.DataFrame({
        "Quantity": ["Rows in supplied expanded file", "  of which exact duplicate rows",
                     "Rows removed as within-report duplicate (report, drug, ADR)"],
        "Value": [n_raw_rows, n_exact_dup, n_dedup]}), au["cohort"]], ignore_index=True)
    sup, man = out / "supplementary", out / "manuscript"
    R.save_table(au["cohort"], man / "Table1_cohort", "Study cohort after expansion and pseudo-report grouping")
    R.save_table(au["class_distribution"], man / "Table2_class_distribution",
                 "Outcome-based seriousness tiers under the strict and lenient hierarchies")
    R.save_table(au["outcome_codes"], sup / "S_outcome_codes", "Rows carrying each FAERS outcome code")
    R.save_table(au["group_sizes"].reset_index(), sup / "S_group_sizes", "Pairs per reconstructed report", index=False)

    primary = cfg["labels"]["primary_scheme"]
    targets = D.task_targets(tiers[primary], cfg)
    titles = {"binary_hosp": "Hosp.-or-worse vs other", "binary_acute": "Death/LT vs other",
              "ordinal4": "4-tier seriousness", "legacy5": "Legacy 5-tier"}
    strat = targets["ordinal4"][0] if "ordinal4" in targets else list(targets.values())[0][0]
    splits = CV.outer_splits(strat, gid, cfg)

    # ------------------------------------------------------------------ 2. signal characterisation
    if "signal" not in args.skip:
        so = A.signal_outcome(base, gid, tiers[primary], cfg)
        R.save_table(so["table4"], man / "Table3_signal_detection", "Disproportionality signals (whole dataset, descriptive)")
        R.save_table(so["correlations"].round(4), sup / "S_signal_outcome_correlations",
                     "Spearman correlation and mutual information between DPA scores and pair-level outcome rates")
        R.save_table(so["by_consensus"].round(4), sup / "S_outcome_by_consensus", "Outcome proportion by DPA consensus")
        so["pairs"].to_csv(sup / "S_signal_pairs.csv", index=False)
        json.dump({"kruskal_wallis_death_rate": so["kruskal_death_rate"], "mgps_prior": so["mgps_prior"]},
                  open(sup / "S_signal_tests.json", "w", encoding="utf-8"), indent=2, default=float)
        R.fig_signal_consensus(so["by_consensus"], man / "Fig4_signal_consensus_vs_outcome", dpi)

    # ------------------------------------------------------------------ 2b. fuzzy IT2 consensus (supplementary)
    if "fuzzy" not in args.skip and cfg.get("fuzzy"):
        fz = F.analyse(base, gid, cfg)
        fdir = sup / "fuzzy"
        R.save_table(fz["crosstab"], fdir / "S_F1_crisp_vs_fuzzy", "Crisp method count vs IT2 fuzzy category")
        R.save_table(fz["by_category"].round(4), fdir / "S_F2_by_category", "Fuzzy categories: size, support, stability")
        R.save_table(fz["stability"].round(4), fdir / "S_F3_bootstrap_stability",
                     f"Report-level bootstrap stability ({fz['B']} resamples): crisp vs fuzzy consensus")
        R.save_table(fz["rank_stability"].round(4), fdir / "S_F4_rank_stability", "Rank stability of consensus scores")
        json.dump(fz["diagnostic"], open(fdir / "S_F5_fou_diagnostic.json", "w", encoding="utf-8"), indent=2, default=float)
        fz["pairs"].to_csv(fdir / "S_F_pairs.csv", index=False)
        F.write_text(fz, fdir / "fuzzy_text.md")
        R.fig_fuzzy(fz, fdir / "S_Fig_F_fuzzy_consensus", dpi)
        log.info("Fuzzy diagnostic: %s", fz["diagnostic"])
    if "models" in args.skip:
        log.info("Model stages skipped (--skip models). Done in %.1f min", (time.time() - T0) / 60)
        return

    # ------------------------------------------------------------------ 3/4. primary CV
    pm, sm = cfg["models"]["primary_models"], cfg["models"]["sensitivity_models"]
    plan = {fs: pm for fs in cfg["features"]["primary_sets"]}
    if "secondary" not in args.skip:
        for fs in cfg["features"]["secondary_sets"]:
            plan[fs] = sm
        for fs in cfg["features"]["primary_sets"]:
            plan[fs] = list(dict.fromkeys(plan[fs] + sm))
    res = CV.run(base, attrs, gid, targets, splits, cfg, plan, tag="primary")
    pickle.dump({"res": {k: v for k, v in res.items() if k != "splits"}, "gid": gid},
                open(out / "primary_results.pkl", "wb"))
    res["fold_metrics"].to_csv(sup / "S_fold_metrics_primary.csv", index=False)
    res["sizes"].to_csv(sup / "S_fold_sizes.csv", index=False)

    # ------------------------------------------------------------------ 7. statistics & tables
    summ = A.summarise(res["fold_metrics"], "tuned")
    summ_def = A.summarise(res["fold_metrics"], "default")
    summ.to_csv(sup / "S_summary_tuned_full.csv", index=False)
    summ_def.to_csv(sup / "S_summary_default_threshold_full.csv", index=False)
    R.save_table(A.pretty(summ), sup / "S_all_models_all_feature_sets",
                 "Cross-validated performance (mean ± SD over 5 report-grouped folds, tuned decision rule)")
    best = A.best_models(summ)
    log.info("Best model per task (FS3, by PR-AUC): %s", best)
    main_rows = []
    for t, mname in best.items():
        s = summ[(summ.task == t) & (summ.model == mname) & summ.feature_set.isin(cfg["features"]["primary_sets"])]
        main_rows.append(A.pretty(s))
    R.save_table(pd.concat(main_rows), man / "Table4_main_results",
                 "Best model per task under each primary feature set (mean ± SD, report-grouped 5-fold CV)")

    cfg["models"]["bootstrap_models"] = list(dict.fromkeys(cfg["models"]["bootstrap_models"] + list(best.values())))
    abl = A.ablation_tests(res, targets, gid, cfg)
    R.save_table(abl.round(4), sup / "S_ablation_statistics", "Feature-set comparisons: corrected t, DeLong, cluster bootstrap")
    key = abl[(abl.metric.isin(["PR_AUC", "Macro_F1", "ROC_AUC"])) & abl.model.isin(list(best.values()))]
    key = key[[key.model.iloc[i] == best.get(key.task.iloc[i]) for i in range(len(key))]] if len(key) else key
    R.save_table(key.round(4), man / "Table5_ablation", "Added value of signal scores and target encoding (best model per task)")

    pc = []
    for t, mname in best.items():
        for fs in ("FS1_base", "FS3_combined"):
            p = A.per_class(res, targets, t, fs, mname)
            p.insert(0, "feature_set", fs)
            p.insert(0, "model", mname)
            p.insert(0, "task", t)
            pc.append(p)
    R.save_table(pd.concat(pc).round(4), sup / "S_per_class_pooled_oof", "Per-class pooled out-of-fold performance")

    sg = A.subgroup_metrics(res, targets, sub, best)
    R.save_table(sg.round(4), sup / "S_subgroups", "Performance by age group and maternal-exposure term")
    if not res["importance"].empty:
        R.save_table(res["importance"].round(5), sup / "S_permutation_importance", "Permutation importance (fold 1 test)")

    # figures (main <= 5)
    fss = cfg["features"]["primary_sets"]
    R.fig_binary_curves(res, targets, best, fss, man / "Fig1_binary_roc_pr", dpi, titles)
    if "ordinal4" in best:
        R.fig_confusion(res, targets, "ordinal4", best["ordinal4"], ["FS1_base", "FS3_combined"],
                        man / "Fig2_ordinal_confusion", dpi)
    R.fig_ablation_forest(abl, "FS3_combined − FS1_base", "PR_AUC", man / "Fig3_ablation_forest_PR_AUC", dpi, titles)
    R.fig_ablation_forest(abl, "FS3_combined − FS1_base", "Macro_F1", sup / "S_Fig_ablation_forest_MacroF1", dpi, titles)
    R.fig_calibration(res, targets, best, fss, sup / "S_Fig_calibration", dpi)
    if not res["importance"].empty:
        t_imp = "binary_hosp" if "binary_hosp" in best else list(best)[0]
        R.fig_importance(res["importance"], t_imp, man / "Fig5_permutation_importance", dpi)
        for t in best:
            R.fig_importance(res["importance"], t, sup / f"S_Fig_importance_{t}", dpi)
    for t, mname in best.items():
        for m in pm:
            if m != mname and len(targets[t][1]) == 2:
                R.fig_binary_curves(res, targets, {t: m}, fss, sup / f"S_Fig_roc_pr_{t}_{m}", dpi, titles)

    # ------------------------------------------------------------------ 5. lenient labels
    if "lenient" not in args.skip and "lenient" in tiers:
        tl = D.task_targets(tiers["lenient"], cfg)
        rl = CV.run(base, attrs, gid, tl, splits, cfg, {fs: sm for fs in fss}, tag="lenient")
        sl = A.summarise(rl["fold_metrics"])
        sl.insert(0, "label_scheme", "lenient")
        ss = summ[summ.model.isin(sm) & summ.feature_set.isin(fss)].copy()
        ss.insert(0, "label_scheme", "strict")
        both = pd.concat([ss, sl])
        R.save_table(A.pretty(both).assign(label_scheme=both.label_scheme.values), sup / "S_label_scheme_sensitivity",
                     "Strict vs lenient seriousness hierarchy (sensitivity model)")

    # ------------------------------------------------------------------ 6. temporal validation
    if "temporal" not in args.skip and dc.get("year_col") and cfg["cv"].get("temporal_cutoff_year"):
        yrs = pd.to_numeric(df[dc["year_col"]].astype(str).str[:4], errors="coerce").values
        ts = CV.temporal_split(yrs, cfg["cv"]["temporal_cutoff_year"])
        rt = CV.run(base, attrs, gid, targets, ts, cfg, {fs: sm for fs in fss}, tag="temporal")
        R.save_table(A.pretty(A.summarise(rt["fold_metrics"])).drop(columns=[], errors="ignore"),
                     man / "Table6_temporal_validation",
                     f"Temporal validation: train <= {cfg['cv']['temporal_cutoff_year']}, test later")
    else:
        log.info("Temporal validation skipped (no data.year_col / cv.temporal_cutoff_year configured)")

    # ------------------------------------------------------------------ 8. abstract numbers
    lines = []
    for t, mname in best.items():
        r = summ[(summ.task == t) & (summ.model == mname) & (summ.feature_set == "FS3_combined")].iloc[0]
        r1 = summ[(summ.task == t) & (summ.model == mname) & (summ.feature_set == "FS1_base")].iloc[0]
        a = abl[(abl.task == t) & (abl.model == mname) & (abl.metric == "PR_AUC") &
                (abl.comparison == "FS3_combined − FS1_base")]
        dd = a.iloc[0] if len(a) else None
        lines.append(
            f"[{titles.get(t, t)}] best = {mname}: PR-AUC {r.PR_AUC_mean:.3f} (SD {r.PR_AUC_sd:.3f}), Macro-F1 "
            f"{r.Macro_F1_mean:.3f}, balanced accuracy {r.Balanced_Acc_mean:.3f}, sensitivity {r.Sensitivity_mean:.3f}, "
            f"specificity {r.Specificity_mean:.3f}, ROC-AUC {r.ROC_AUC_mean:.3f}. FS1 base PR-AUC {r1.PR_AUC_mean:.3f}"
            + (f"; ΔPR-AUC(FS3−FS1) = {dd.delta_mean:+.4f} (95% CI {dd.ci_lo_corrected_t:+.4f} to "
               f"{dd.ci_hi_corrected_t:+.4f}; p = {dd.p_corrected_t:.3g})" if dd is not None else ""))
    (man / "abstract_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n" + "\n".join(lines))
    log.info("Done in %.1f min. Outputs in %s", (time.time() - T0) / 60, out.resolve())


if __name__ == "__main__":
    main()
