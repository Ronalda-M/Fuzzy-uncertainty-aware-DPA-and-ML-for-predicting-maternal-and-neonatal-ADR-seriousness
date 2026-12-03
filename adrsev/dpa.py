"""Disproportionality analysis: PRR, ROR, BCPNN IC and MGPS EBGM/EB05.

All counts are REPORT-level: a = number of reports listing both drug D and ADR A,
n_drug = reports listing D, n_adr = reports listing A, N = reports in the reference set.
Callers pass only the reference (training) reports, which makes the scores leakage-free.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

log = logging.getLogger("adrsev")


# --------------------------------------------------------------------------- counting
def reference_counts(drug: np.ndarray, adr: np.ndarray, gid: np.ndarray):
    """Unique (report, drug, adr) triplets -> report-level marginal and joint counts."""
    t = pd.DataFrame({"g": gid, "d": drug, "a": adr}).drop_duplicates()
    N = t["g"].nunique()
    n_drug = t[["g", "d"]].drop_duplicates()["d"].value_counts()
    n_adr = t[["g", "a"]].drop_duplicates()["a"].value_counts()
    joint = t.groupby(["d", "a"]).size().rename("n11")
    return N, n_drug, n_adr, joint


# --------------------------------------------------------------------------- MGPS prior
def _nb_logpmf(n, E, a, b):
    # negative binomial with size a, prob b/(b+E)  (marginal of Poisson(E*lambda), lambda~Gamma(a, rate b))
    return (special.gammaln(a + n) - special.gammaln(a) - special.gammaln(n + 1)
            + a * np.log(b / (b + E)) + n * np.log(E / (b + E)))


def _unpack(th):
    a1, b1, a2, b2 = np.exp(th[:4])
    p = special.expit(th[4])
    return a1, b1, a2, b2, p


def fit_mgps_prior(n: np.ndarray, E: np.ndarray, init: dict, max_pairs: int, seed: int = 0) -> dict:
    """DuMouchel (1999) two-component gamma mixture, zero-truncated likelihood over observed pairs."""
    keep = (n >= 1) & (E > 0)
    n, E = n[keep].astype(float), E[keep].astype(float)
    if len(n) > max_pairs:
        idx = np.random.default_rng(seed).choice(len(n), max_pairs, replace=False)
        n, E = n[idx], E[idx]

    def nll(th):
        a1, b1, a2, b2, p = _unpack(th)
        l1 = np.log(p) + _nb_logpmf(n, E, a1, b1)
        l2 = np.log1p(-p) + _nb_logpmf(n, E, a2, b2)
        z1 = np.log(p) + a1 * np.log(b1 / (b1 + E))
        z2 = np.log1p(-p) + a2 * np.log(b2 / (b2 + E))
        p0 = np.exp(np.logaddexp(z1, z2))
        ll = np.logaddexp(l1, l2) - np.log1p(-np.clip(p0, 0, 1 - 1e-12))
        return -np.sum(ll)

    th0 = np.r_[np.log([init["alpha1"], init["beta1"], init["alpha2"], init["beta2"]]), special.logit(init["p"])]
    res = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=[(-9, 7)] * 4 + [(-8, 8)])
    a1, b1, a2, b2, p = _unpack(res.x)
    return {"alpha1": a1, "beta1": b1, "alpha2": a2, "beta2": b2, "p": p, "converged": bool(res.success)}


def mgps_posterior(n: np.ndarray, E: np.ndarray, pr: dict, q: float = 0.05):
    """Return EBGM and the q-quantile (EB05) of the posterior mixture; NaN where E == 0."""
    n = n.astype(float)
    E = E.astype(float)
    ok = E > 0
    Eo, no = E[ok], n[ok]
    a1, b1, a2, b2, p = pr["alpha1"], pr["beta1"], pr["alpha2"], pr["beta2"], pr["p"]
    l1 = np.log(p) + _nb_logpmf(no, Eo, a1, b1)
    l2 = np.log1p(-p) + _nb_logpmf(no, Eo, a2, b2)
    Q = np.exp(l1 - np.logaddexp(l1, l2))
    A1, R1, A2, R2 = a1 + no, b1 + Eo, a2 + no, b2 + Eo
    elog = Q * (special.digamma(A1) - np.log(R1)) + (1 - Q) * (special.digamma(A2) - np.log(R2))
    ebgm = np.full(len(n), np.nan)
    ebgm[ok] = np.exp(elog)
    # quantile by vectorised bisection in log-space
    lo = np.log(np.minimum(stats.gamma.ppf(q / 10, A1, scale=1 / R1), stats.gamma.ppf(q / 10, A2, scale=1 / R2)) + 1e-300)
    hi = np.log(np.maximum(stats.gamma.ppf(1 - 1e-6, A1, scale=1 / R1), stats.gamma.ppf(1 - 1e-6, A2, scale=1 / R2)))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        x = np.exp(mid)
        cdf = Q * special.gdtr(R1, A1, x) + (1 - Q) * special.gdtr(R2, A2, x)
        below = cdf < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    ebq = np.full(len(n), np.nan)
    ebq[ok] = np.exp(0.5 * (lo + hi))
    return ebgm, ebq


# --------------------------------------------------------------------------- full DPA table
def dpa_scores(a, n_drug, n_adr, N, prior: dict, cfg_dpa: dict) -> pd.DataFrame:
    """Vectorised DPA for arrays of (a, n_drug, n_adr) given reference size N."""
    a = np.asarray(a, float)
    nd = np.asarray(n_drug, float)
    na = np.asarray(n_adr, float)
    b = nd - a
    c = na - a
    d = N - nd - na + a
    E = nd * na / N
    seen = (nd > 0) & (na > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Haldane-corrected log ratios (defined for a = 0) used as continuous features
        log_prr = np.log(((a + .5) / (nd + 1)) / ((c + .5) / (N - nd + 1)))
        log_ror = np.log(((a + .5) * (d + .5)) / ((b + .5) * (c + .5)))
        # classical (uncorrected) statistics used for signal flags
        prr = (a / nd) / (c / (N - nd))
        chi2 = N * (np.abs(a * d - b * c) - N / 2) ** 2 / (nd * (N - nd) * na * (N - na))
        se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        ror025 = np.exp(np.log((a * d) / (b * c)) - 1.96 * se)
        ic = np.log2((a + .5) / (E + .5))
        ic025 = ic - 3.3 * (a + .5) ** -0.5 - 2 * (a + .5) ** -1.5     # Norén et al. (2013) approximation
        ic975 = ic + 2.4 * (a + .5) ** -0.5 - 0.5 * (a + .5) ** -1.5
        se_prr = np.sqrt(1 / a - 1 / nd + 1 / c - 1 / (N - nd))
        prr025, prr975 = np.exp(np.log(prr) - 1.96 * se_prr), np.exp(np.log(prr) + 1.96 * se_prr)
        ror975 = np.exp(np.log((a * d) / (b * c)) + 1.96 * se)
    ebgm, eb05 = mgps_posterior(a, E, prior)
    _, eb95 = mgps_posterior(a, E, prior, q=0.95) if cfg_dpa.get("upper_bounds", False) else (None, np.full(len(a), np.nan))
    m = cfg_dpa["min_count_signal"]
    enough = a >= m
    s_prr = enough & (prr >= cfg_dpa["prr_threshold"]) & (chi2 >= cfg_dpa["chi2_threshold"])
    s_ror = enough & (ror025 > 1)
    s_ic = enough & (ic025 > 0)
    s_eb = enough & (eb05 >= cfg_dpa["eb05_threshold"])
    n_methods = s_prr.astype(int) + s_ror + s_ic + s_eb
    out = pd.DataFrame({
        "log_PRR": log_prr, "log_ROR": log_ror, "IC": ic, "IC025": ic025,
        "log_EBGM": np.log(ebgm), "log_EB05": np.log(eb05),
        "sig_PRR": s_prr, "sig_ROR": s_ror, "sig_IC": s_ic, "sig_EBGM": s_eb,
        "n_methods": n_methods, "sig_all4": (n_methods == 4).astype(int),
        "PRR": prr, "chi2": chi2, "ROR025": ror025, "EBGM": ebgm, "EB05": eb05, "E": E,
        "PRR025": prr025, "PRR975": prr975, "ROR": np.exp(np.log((a * d) / (b * c))) if True else None,
        "ROR975": ror975, "IC975": ic975, "EB95": eb95,
    })
    cont = ["log_PRR", "log_ROR", "IC", "IC025", "log_EBGM", "log_EB05"]
    out.loc[~seen, cont] = np.nan
    out[cont] = out[cont].replace([np.inf, -np.inf], np.nan)   # numerical guard (degenerate prior / empty cells)
    return out


def full_signal_table(drug, adr, gid, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Descriptive DPA on the whole dataset (for the signal-characterisation section ONLY,
    never used as model input)."""
    N, n_drug, n_adr, joint = reference_counts(drug, adr, gid)
    j = joint.reset_index()
    j["n_drug"] = j["d"].map(n_drug).values
    j["n_adr"] = j["a"].map(n_adr).values
    E = j["n_drug"].values * j["n_adr"].values / N
    prior = fit_mgps_prior(j["n11"].values, E, cfg["dpa"]["mgps_init"], cfg["dpa"]["mgps_max_fit_pairs"])
    s = dpa_scores(j["n11"].values, j["n_drug"].values, j["n_adr"].values, N, prior, cfg["dpa"])
    return pd.concat([j.rename(columns={"d": "drug", "a": "adr"}), s], axis=1), prior
