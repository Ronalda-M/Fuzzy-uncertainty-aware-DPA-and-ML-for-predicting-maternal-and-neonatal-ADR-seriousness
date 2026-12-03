"""Post-hoc analyses: summaries, ablation statistics, subgroups, signal-outcome relationship."""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .metrics import corrected_ttest, delong_test, cluster_bootstrap_diff, evaluate, per_class_table
from .dpa import full_signal_table

log = logging.getLogger("adrsev")
KEY = ["ROC_AUC", "PR_AUC", "Macro_F1", "Sensitivity", "Specificity", "Balanced_Acc", "MCC"]


def summarise(fm: pd.DataFrame, decision="tuned") -> pd.DataFrame:
    f = fm[fm.decision == decision]
    num = [c for c in f.columns if c not in ("split", "fold", "task", "feature_set", "model", "decision")]
    g = f.groupby(["task", "feature_set", "model"])[num]
    out = g.mean().round(4).add_suffix("_mean").join(g.std(ddof=1).round(4).add_suffix("_sd"))
    return out.reset_index()


def pretty(summary: pd.DataFrame, metrics=KEY) -> pd.DataFrame:
    t = summary[["task", "feature_set", "model"]].copy()
    for m in metrics:
        if f"{m}_mean" in summary:
            t[m] = summary[f"{m}_mean"].map("{:.3f}".format) + " ± " + summary[f"{m}_sd"].map("{:.3f}".format)
    return t


def best_models(summary: pd.DataFrame, fs="FS3_combined", by="PR_AUC_mean") -> dict:
    s = summary[summary.feature_set == fs]
    return {t: g.sort_values(by, ascending=False).iloc[0]["model"] for t, g in s.groupby("task")}


# --------------------------------------------------------------------------- ablation statistics
def ablation_tests(res, targets, gid, cfg) -> pd.DataFrame:
    fm = res["fold_metrics"]
    f = fm[fm.decision == "tuned"]
    sizes = res["sizes"]
    n_tr, n_te = sizes["n_train_total"].mean(), sizes["n_test"].mean()
    rows = []
    for A, B in cfg["features"]["primary_comparisons"]:
        for (task, model), g in f.groupby(["task", "model"]):
            ga, gb = g[g.feature_set == A].set_index("fold"), g[g.feature_set == B].set_index("fold")
            if ga.empty or gb.empty:
                continue
            y, names = targets[task]
            binary = len(names) == 2
            for m in ["ROC_AUC", "PR_AUC", "Macro_F1", "Balanced_Acc", "Sensitivity", "Specificity"]:
                d = (ga[m] - gb[m]).dropna()
                mean, t, p = corrected_ttest(d.values, n_tr, n_te)
                se = np.sqrt((1 / len(d) + n_te / n_tr) * d.var(ddof=1)) if len(d) > 1 else np.nan
                tcrit = stats.t.ppf(0.975, max(len(d) - 1, 1))
                r = {"comparison": f"{A} − {B}", "task": task, "model": model, "metric": m, "delta_mean": mean,
                     "ci_lo_corrected_t": mean - tcrit * se, "ci_hi_corrected_t": mean + tcrit * se,
                     "p_corrected_t": p}
                oa, ob = res["oof"].get((task, A, model)), res["oof"].get((task, B, model))
                if model in cfg["models"]["bootstrap_models"] and m in ("PR_AUC", "Macro_F1", "ROC_AUC") and oa:
                    lo, hi = _boot(y, oa, ob, m, binary, gid, cfg)
                    r.update({"ci_lo_cluster_boot": lo, "ci_hi_cluster_boot": hi})
                if binary and m == "ROC_AUC" and oa:
                    _, _, z, pd_ = delong_test(y, oa["P"][:, 1].astype(float), ob["P"][:, 1].astype(float))
                    r["p_delong_pooled"] = pd_
                rows.append(r)
    out = pd.DataFrame(rows)
    if not out.empty:  # Holm correction within each comparison family
        for (c, m), g in out.groupby(["comparison", "metric"]):
            p = g["p_corrected_t"].values
            ok = ~np.isnan(p)
            adj = np.full(len(p), np.nan)
            if ok.any():
                order = np.argsort(p[ok])
                pv = p[ok][order]
                h = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv).clip(max=1)
                tmp = np.empty_like(h)
                tmp[order] = h
                adj[ok] = tmp
            out.loc[g.index, "p_holm"] = adj
    return out


def _boot(y, oa, ob, metric, binary, gid, cfg):
    Pa, Pb = oa["P"].astype(float), ob["P"].astype(float)
    ha, hb = oa["yhat"], ob["yhat"]

    def score(idx, P, h):
        yy = y[idx]
        if metric == "Macro_F1":
            return f1_score(yy, h[idx], average="macro")
        if binary:
            return (average_precision_score if metric == "PR_AUC" else roc_auc_score)(yy, P[idx, 1])
        if metric == "PR_AUC":
            return np.mean([average_precision_score(yy == k, P[idx, k]) for k in range(P.shape[1])])
        return roc_auc_score(yy, P[idx], multi_class="ovr", labels=range(P.shape[1]))

    return cluster_bootstrap_diff(gid, lambda i: score(i, Pa, ha) - score(i, Pb, hb), cfg["stats"]["n_bootstrap"],
                                  cfg["cv"]["seed"])


# --------------------------------------------------------------------------- per-class / subgroup
def per_class(res, targets, task, fs, model):
    o = res["oof"][(task, fs, model)]
    y, names = targets[task]
    return per_class_table(y, o["P"].astype(float), o["yhat"], names)


def subgroup_metrics(res, targets, sub: pd.DataFrame, models: dict, fss=("FS1_base", "FS3_combined")):
    rows = []
    for task, model in models.items():
        y, names = targets[task]
        binary = len(names) == 2
        for fs in fss:
            o = res["oof"].get((task, fs, model))
            if not o:
                continue
            for col in sub.columns:
                for lvl, idx in sub.groupby(col).indices.items():
                    yy = y[idx]
                    if len(np.unique(yy)) < len(names):
                        continue
                    r = {"task": task, "model": model, "feature_set": fs, "subgroup_by": col, "level": lvl,
                         "n_rows": len(idx), "prevalence_pos": yy.mean() if binary else np.nan}
                    r.update(evaluate(yy, o["P"][idx].astype(float), o["yhat"][idx], binary))
                    rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- signal vs outcome
def signal_outcome(base, gid, tier: pd.Series, cfg):
    """Descriptive (whole dataset) test of whether disproportionality relates to outcome seriousness."""
    sig, prior = full_signal_table(base["drug"], base["adr"], gid, cfg)
    rep = pd.DataFrame({"drug": base["drug"], "adr": base["adr"], "g": gid, "tier": tier.values}).drop_duplicates(
        ["drug", "adr", "g"])
    rep["death"] = (rep.tier == 4).astype(int)
    rep["acute"] = (rep.tier >= 3).astype(int)
    agg = rep.groupby(["drug", "adr"]).agg(n_reports=("g", "size"), deaths=("death", "sum"), acute=("acute", "sum"),
                                            mean_tier=("tier", "mean")).reset_index()
    s = sig.merge(agg, on=["drug", "adr"])
    s = s[s.n11 >= cfg["dpa"]["min_count_signal"]].copy()
    s["death_rate"] = s.deaths / s.n_reports
    s["acute_rate"] = s.acute / s.n_reports
    # Table: method counts (replaces manuscript Table 4)
    any_sig = s.n_methods >= 1
    tab4 = pd.DataFrame({
        "Criterion": ["PRR >= 2, chi2 >= 4, n >= 3", "ROR025 > 1", "IC025 > 0", "EB05 >= 2",
                      ">= 3 methods", "All 4 methods"],
        "Pairs flagged": [int(s.sig_PRR.sum()), int(s.sig_ROR.sum()), int(s.sig_IC.sum()), int(s.sig_EBGM.sum()),
                          int((s.n_methods >= 3).sum()), int((s.n_methods == 4).sum())],
    })
    tab4["% of pairs with >=1 signal"] = (100 * tab4["Pairs flagged"] / max(any_sig.sum(), 1)).round(1)
    # Correlations
    corr = []
    for f in ["log_PRR", "log_ROR", "IC", "log_EBGM", "n_methods"]:
        for out in ["death_rate", "acute_rate", "mean_tier"]:
            ok = s[[f, out]].dropna()
            rho, p = stats.spearmanr(ok[f], ok[out])
            mi = mutual_info_regression(ok[[f]].values, ok[out].values, random_state=0)[0]
            corr.append({"score": f, "outcome": out, "spearman_rho": rho, "p": p, "mutual_info": mi, "n_pairs": len(ok)})
    # Outcome by consensus level, pooled report proportions with Wilson CI
    lv = []
    for k, g in s.groupby("n_methods"):
        for out, col in (("Death", "deaths"), ("Death or life-threatening", "acute")):
            x, nn = g[col].sum(), g.n_reports.sum()
            lo, hi = _wilson(x, nn)
            lv.append({"n_methods": int(k), "outcome": out, "pairs": len(g), "reports": int(nn),
                       "proportion": x / nn, "ci_lo": lo, "ci_hi": hi})
    kw = stats.kruskal(*[g.death_rate.values for _, g in s.groupby("n_methods") if len(g) > 1])
    return {"pairs": s, "table4": tab4, "correlations": pd.DataFrame(corr), "by_consensus": pd.DataFrame(lv),
            "kruskal_death_rate": {"H": kw.statistic, "p": kw.pvalue}, "mgps_prior": prior}


def _wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h
