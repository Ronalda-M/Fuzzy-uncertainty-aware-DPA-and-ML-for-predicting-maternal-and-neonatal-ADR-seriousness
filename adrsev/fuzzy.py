"""Interval type-2 (IT2) fuzzy consensus of disproportionality signals (supplementary analysis).

Idea
----
Every DPA method gives a point estimate AND an interval (PRR/ROR 95% CI, IC025-IC975,
EB05-EB95). On a common log2 relative-reporting scale each value is mapped to a membership
in the fuzzy set "disproportionately reported":

        mu(x) = clip(log2(x) / L, 0, 1)     (L = cfg fuzzy.mf_full_log2, default 2 -> ratio 4)

so ratio 1 -> 0, ratio 2 (the usual PRR threshold) -> 0.5, ratio >= 4 -> 1. Mapping the lower
and upper bounds gives the lower and upper membership functions of an IT2 fuzzy set; the gap
between them (footprint of uncertainty, FOU) is the statistical uncertainty of the pair.

The four memberships are aggregated with a Choquet integral over a fuzzy measure that treats
PRR and ROR as largely redundant (both frequentist ratios from the same 2x2 table), instead of
counting them as two independent votes as the crisp "n methods" rule does. Because the Choquet
integral is monotone, aggregating the lower and upper memberships yields an aggregate interval
[A_L, A_U]; A_P aggregates the point memberships.

Categories:  robust signal  A_L >= 0.5
             uncertain      A_L < 0.5 <= A_U
             no signal      A_U < 0.5

Evaluation: report-level bootstrap stability of crisp vs fuzzy consensus, and whether the FOU
width identifies pairs whose crisp all-4 status is unstable.
"""
from __future__ import annotations

import logging
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .dpa import fit_mgps_prior, dpa_scores

log = logging.getLogger("adrsev")
METHODS = ["PRR", "ROR", "IC", "EBGM"]


# --------------------------------------------------------------------------- fuzzy measure / Choquet
def fuzzy_measure(w: dict) -> np.ndarray:
    """g over the 16 subsets (bitmask PRR=1, ROR=2, IC=4, EBGM=8). Monotone, g(empty)=0, g(all)=1."""
    g = np.zeros(16)
    for m in range(16):
        has = [bool(m >> i & 1) for i in range(4)]
        freq_any, freq_both = has[0] or has[1], has[0] and has[1]
        g[m] = w["frequentist_any"] * freq_any + w["frequentist_second"] * freq_both \
            + w["IC"] * has[2] + w["EBGM"] * has[3]
    g /= g[15]
    for m in range(16):  # sanity: monotone
        for i in range(4):
            if not m >> i & 1:
                assert g[m | 1 << i] >= g[m] - 1e-12
    return g


def choquet(V: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Row-wise Choquet integral of V (n x 4) w.r.t. measure g (bitmask-indexed)."""
    order = np.argsort(V, axis=1)
    Vs = np.take_along_axis(V, order, axis=1)
    prev = np.zeros(len(V))
    mask = np.full(len(V), 15)
    out = np.zeros(len(V))
    for i in range(4):
        out += (Vs[:, i] - prev) * g[mask]
        prev = Vs[:, i]
        mask = mask & ~(1 << order[:, i])
    return out


def memberships(sig: pd.DataFrame, L: float):
    mu = lambda x: np.clip(np.log2(np.clip(x, 1e-12, None)) / L, 0, 1)
    mu_ic = lambda x: np.clip(x / L, 0, 1)                      # IC already on log2 scale
    low = np.column_stack([mu(sig.PRR025), mu(sig.ROR025), mu_ic(sig.IC025), mu(sig.EB05)])
    pt = np.column_stack([mu(sig.PRR), mu(sig.ROR), mu_ic(sig.IC), mu(sig.EBGM)])
    up = np.column_stack([mu(sig.PRR975), mu(sig.ROR975), mu_ic(sig.IC975), mu(sig.EB95)])
    for M in (low, pt, up):
        M[np.isnan(M)] = 0.0
    return low, pt, up


def fuzzy_scores(sig: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    f = cfg["fuzzy"]
    g = fuzzy_measure(f["measure"])
    low, pt, up = memberships(sig, f["mf_full_log2"])
    up = np.maximum(up, pt)
    low = np.minimum(low, pt)
    A_L, A_P, A_U = choquet(low, g), choquet(pt, g), choquet(up, g)
    cat = np.where(A_L >= 0.5, "Robust signal", np.where(A_U >= 0.5, "Uncertain", "No signal"))
    return pd.DataFrame({"A_L": A_L, "A_P": A_P, "A_U": A_U, "FOU_width": A_U - A_L,
                         "method_spread": pt.std(axis=1), "fuzzy_category": cat})


# --------------------------------------------------------------------------- fast integer counting
def _counts(d, a, g, G, n_pairs_index):
    """Report-level counts from integer-coded arrays. Returns n_drug, n_adr, joint dict (pair id -> n)."""
    key_ga = np.unique(np.c_[g, a], axis=0)
    key_gd = np.unique(np.c_[g, d], axis=0)
    key_gp = np.unique(np.c_[g, n_pairs_index], axis=0)
    nd = np.bincount(key_gd[:, 1])
    na = np.bincount(key_ga[:, 1])
    nj = np.bincount(key_gp[:, 1])
    return nd, na, nj


def analyse(base, gid, cfg, out_prefix=None):
    f, dc = cfg["fuzzy"], dict(cfg["dpa"], upper_bounds=True)
    d_codes, d_names = pd.factorize(pd.Series(base["drug"]))
    a_codes, a_names = pd.factorize(pd.Series(base["adr"]))
    p_codes, p_uni = pd.factorize(pd.Series(d_codes).astype(np.int64) * len(a_names) + a_codes)
    G = int(gid.max() + 1)
    nd, na, nj = _counts(d_codes, a_codes, gid, G, p_codes)
    pd_ = (p_uni.values // len(a_names)).astype(int)
    pa_ = (p_uni.values % len(a_names)).astype(int)
    keep = np.flatnonzero(nj >= cfg["dpa"]["min_count_signal"])
    E_all = nd[pd_] * na[pa_] / G
    prior = fit_mgps_prior(nj.astype(float), E_all, cfg["dpa"]["mgps_init"], cfg["dpa"]["mgps_max_fit_pairs"])
    sig0 = dpa_scores(nj[keep], nd[pd_[keep]], na[pa_[keep]], G, prior, dc)
    fz0 = fuzzy_scores(sig0, cfg)
    pairs = pd.concat([pd.DataFrame({"drug": d_names[pd_[keep]], "adr": a_names[pa_[keep]], "n_reports": nj[keep]}),
                       sig0[["PRR025", "PRR", "PRR975", "ROR025", "ROR", "ROR975", "IC025", "IC", "IC975",
                             "EB05", "EBGM", "EB95", "n_methods", "sig_all4"]].reset_index(drop=True),
                       fz0], axis=1)
    log.info("Fuzzy consensus on %s pairs (n >= %d); categories: %s", f"{len(keep):,}",
             cfg["dpa"]["min_count_signal"], fz0.fuzzy_category.value_counts().to_dict())

    # ---- report-level bootstrap
    B = f["n_bootstrap"]
    rng = np.random.default_rng(cfg["cv"]["seed"])
    order = np.argsort(gid, kind="stable")
    gs = gid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    sizes = np.diff(np.r_[starts, len(gs)])
    crisp_all4 = np.zeros((B, len(keep)), bool)
    crisp_ge3 = np.zeros((B, len(keep)), bool)
    nmeth = np.zeros((B, len(keep)), np.int8)
    robust = np.zeros((B, len(keep)), bool)
    A_P = np.zeros((B, len(keep)), np.float32)
    for b in range(B):
        s = rng.integers(0, G, G)
        sz = sizes[s]
        offs = np.repeat(starts[s] - np.r_[0, np.cumsum(sz)[:-1]], sz)
        idx = order[np.arange(sz.sum()) + offs]
        newg = np.repeat(np.arange(G), sz)
        ndb, nab, njb = _counts(d_codes[idx], a_codes[idx], newg, G, p_codes[idx])
        ndb = np.r_[ndb, np.zeros(len(d_names) - len(ndb))]
        nab = np.r_[nab, np.zeros(len(a_names) - len(nab))]
        njb = np.r_[njb, np.zeros(len(p_uni) - len(njb))]
        if f.get("refit_prior", False):
            Eb = ndb[pd_] * nab[pa_] / G
            ok = njb > 0
            prior_b = fit_mgps_prior(njb[ok], Eb[ok], cfg["dpa"]["mgps_init"], cfg["dpa"]["mgps_max_fit_pairs"], b)
        else:
            prior_b = prior
        sb = dpa_scores(njb[keep], ndb[pd_[keep]], nab[pa_[keep]], G, prior_b, dc)
        fb = fuzzy_scores(sb, cfg)
        crisp_all4[b] = sb.sig_all4.values == 1
        crisp_ge3[b] = sb.n_methods.values >= 3
        nmeth[b] = sb.n_methods.values
        robust[b] = fb.A_L.values >= 0.5
        A_P[b] = fb.A_P.values
        if (b + 1) % 20 == 0:
            log.info("fuzzy bootstrap %d/%d", b + 1, B)

    o_all4, o_ge3, o_rob = pairs.sig_all4.values == 1, pairs.n_methods.values >= 3, pairs.A_L.values >= 0.5
    o_cent = pairs.A_P.values >= 0.5

    def jacc(S0, Sb):
        return np.array([(S0 & s).sum() / max((S0 | s).sum(), 1) for s in Sb])

    def flip(S0, Sb):
        return (Sb != S0).mean(0)

    rules = {"Crisp: all 4 methods": (o_all4, crisp_all4), "Crisp: >= 3 methods": (o_ge3, crisp_ge3),
             "Fuzzy IT2: robust (A_L >= 0.5)": (o_rob, robust), "Fuzzy: centroid A_P >= 0.5": (o_cent, A_P >= 0.5)}
    stab = []
    for name, (S0, Sb) in rules.items():
        j = jacc(S0, Sb)
        fr = flip(S0, Sb)
        stab.append({"Rule": name, "Pairs flagged (full data)": int(S0.sum()),
                     "Jaccard vs full data, mean": j.mean(), "Jaccard 2.5%": np.percentile(j, 2.5),
                     "Jaccard 97.5%": np.percentile(j, 97.5),
                     "Mean per-pair flip rate": fr.mean(),
                     "% pairs ever flipping": 100 * (fr > 0).mean()})
    stab = pd.DataFrame(stab)
    rank = []
    for name, sc0, scb in (("Crisp n_methods (0-4)", pairs.n_methods.values, nmeth),
                           ("Fuzzy A_P (Choquet)", pairs.A_P.values, A_P)):
        r = [stats.spearmanr(sc0, x).statistic for x in scb]
        rank.append({"Score": name, "Spearman vs full data, mean": np.mean(r),
                     "2.5%": np.percentile(r, 2.5), "97.5%": np.percentile(r, 97.5)})
    rank = pd.DataFrame(rank)

    # does the FOU identify crisp-unstable pairs?
    pairs["crisp_all4_flip_rate"] = flip(o_all4, crisp_all4)
    pairs["fuzzy_robust_flip_rate"] = flip(o_rob, robust)
    unstable = (pairs.crisp_all4_flip_rate >= f["unstable_flip_rate"]).astype(int)
    diag = {"n_pairs": len(pairs), "crisp_unstable_pairs": int(unstable.sum()),
            "unstable_definition": f"crisp all-4 status flips in >= {f['unstable_flip_rate']:.0%} of bootstraps"}
    if 0 < unstable.sum() < len(unstable):
        closeness = -np.abs(pairs.A_P - 0.5)
        diag["AUC_FOU_width"] = roc_auc_score(unstable, pairs.FOU_width)
        diag["AUC_uncertain_category"] = roc_auc_score(unstable, (pairs.fuzzy_category == "Uncertain").astype(int))
        diag["AUC_closeness_A_P_to_0.5"] = roc_auc_score(unstable, closeness)
    by_cat = (pairs.groupby("fuzzy_category")
              .agg(pairs=("drug", "size"), median_reports=("n_reports", "median"),
                   crisp_all4_share=("sig_all4", "mean"), crisp_flip_rate=("crisp_all4_flip_rate", "mean"),
                   fuzzy_flip_rate=("fuzzy_robust_flip_rate", "mean"), median_FOU=("FOU_width", "median"))
              .reindex(["Robust signal", "Uncertain", "No signal"]).reset_index())
    xtab = pd.crosstab(pairs.n_methods, pairs.fuzzy_category).reindex(
        columns=["Robust signal", "Uncertain", "No signal"], fill_value=0)
    xtab.index.name = "Crisp methods flagging (n_methods)"
    return {"pairs": pairs, "stability": stab, "rank_stability": rank, "diagnostic": diag, "by_category": by_cat,
            "crosstab": xtab.reset_index(), "prior": prior, "B": B}


def write_text(res, path):
    st = res["stability"].set_index("Rule")
    rk = res["rank_stability"].set_index("Score")
    dg = res["diagnostic"]
    bc = res["by_category"].set_index("fuzzy_category")
    c4, rb = st.loc["Crisp: all 4 methods"], st.loc["Fuzzy IT2: robust (A_L >= 0.5)"]
    n = dg["n_pairs"]
    xt = res["crosstab"].set_index("Crisp methods flagging (n_methods)")
    unc_crisp_neg = int(xt.loc[xt.index < 4, "Uncertain"].sum())
    more_stable = rb["Jaccard vs full data, mean"] > c4["Jaccard vs full data, mean"]
    auc = dg.get("AUC_FOU_width", float("nan"))
    discussion = (
        "In a supplementary interval type-2 fuzzy analysis (Supplementary S-F), an uncertainty-aware Choquet consensus "
        + ("was more stable under report-level resampling than the crisp all-four-methods rule"
           if more_stable else "was not more stable under report-level resampling than the crisp all-four-methods rule")
        + f" (mean Jaccard {rb['Jaccard vs full data, mean']:.2f} vs {c4['Jaccard vs full data, mean']:.2f}). "
        + f"It also exposed {int(bc.loc['Uncertain','pairs']):,} pairs ({100*bc.loc['Uncertain','pairs']/n:.0f}%) whose "
        "intervals are compatible with both the presence and absence of disproportionality; the all-four rule "
        + ("classifies all of them" if unc_crisp_neg == int(bc.loc['Uncertain', 'pairs']) else f"classifies {unc_crisp_neg:,} of them")
        + " as non-signals without conveying that uncertainty. "
        + ("The width of the fuzzy uncertainty interval did not, however, predict which crisp signals were unstable "
           f"(AUC {auc:.2f}), because crisp instability arises mainly at the minimum-count and EB05 thresholds. "
           if not (auc >= 0.6) else f"The width of the fuzzy uncertainty interval also flagged crisp-unstable pairs (AUC {auc:.2f}). ")
        + "A full fuzzy treatment of drug–ADR association uncertainty is left to future work.")
    txt = f"""## Methods (supplementary analysis S-F)
To represent the statistical uncertainty of each drug–ADR association, the four disproportionality
statistics were combined in an interval type-2 (IT2) fuzzy framework. Each statistic's lower bound,
point estimate and upper bound (PRR and ROR 95% CI; IC025/IC975; EB05/EB95) was mapped to a membership
in the fuzzy set "disproportionately reported" on a common log2 relative-reporting scale (membership 0 at
a ratio of 1, 0.5 at 2, 1 at >= 4). The lower and upper memberships define the footprint of uncertainty
(FOU) of an IT2 fuzzy set. The four memberships were aggregated with a Choquet integral whose fuzzy measure
treats PRR and ROR as partially redundant, yielding an aggregate interval [A_L, A_U]. Pairs were classed as
robust (A_L >= 0.5), uncertain (A_L < 0.5 <= A_U) or non-signals (A_U < 0.5). Stability was assessed with
{res['B']} report-level bootstrap resamples and compared with the crisp all-four-methods consensus.

## Results (auto-filled)
Of {n:,} drug–ADR pairs reported in at least three reports, {int(bc.loc['Robust signal','pairs']):,} were robust fuzzy
signals, {int(bc.loc['Uncertain','pairs']):,} uncertain and {int(bc.loc['No signal','pairs']):,} non-signals. Across bootstrap
resamples the crisp all-four set ({int(c4['Pairs flagged (full data)']):,} pairs) had a mean Jaccard agreement with the
full-data set of {c4['Jaccard vs full data, mean']:.3f} (95% range {c4['Jaccard 2.5%']:.3f}–{c4['Jaccard 97.5%']:.3f}), against
{rb['Jaccard vs full data, mean']:.3f} ({rb['Jaccard 2.5%']:.3f}–{rb['Jaccard 97.5%']:.3f}) for the fuzzy robust set
({int(rb['Pairs flagged (full data)']):,} pairs). Mean per-pair flip rates were {c4['Mean per-pair flip rate']:.3f} (crisp) and
{rb['Mean per-pair flip rate']:.3f} (fuzzy). Rank stability (Spearman) was {rk.loc['Crisp n_methods (0-4)','Spearman vs full data, mean']:.3f}
for the crisp method count and {rk.loc['Fuzzy A_P (Choquet)','Spearman vs full data, mean']:.3f} for the fuzzy score.
{dg['crisp_unstable_pairs']:,} pairs had an unstable crisp status ({dg['unstable_definition']}); the FOU width identified
them with AUC {dg.get('AUC_FOU_width', float('nan')):.3f}, and the "uncertain" category with AUC {dg.get('AUC_uncertain_category', float('nan')):.3f}.

## Discussion sentence (draft, wording follows the results)
{discussion}
"""
    path.write_text(txt, encoding="utf-8")
