"""Fold-local feature construction.

Every statistic that is learned from data (frequencies, co-occurrence, DPA scores,
MGPS prior, target encodings) is computed from a REFERENCE set of reports and then
looked up for TARGET rows. For training rows the reference is the other inner folds
(cross-fitting); for validation/test rows the reference is the full fitting set.
No test-fold report ever contributes to any feature.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .dpa import reference_counts, fit_mgps_prior, dpa_scores

log = logging.getLogger("adrsev")

DEMO = ["sex_male", "sex_female", "sex_missing", "age_days", "age_missing", "weight_kg", "weight_missing",
        "age_le_28d", "maternal_exposure"]
FREQ = ["report_n_drugs", "report_n_adrs", "log_drug_rate", "log_adr_rate", "log_reason_rate", "log_pair_rate",
        "drug_seen", "adr_seen", "pair_seen"]
SIGNAL = ["log_PRR", "log_ROR", "IC", "log_EBGM", "n_methods", "sig_all4"]


def feature_sets(te_cols: list[str]) -> dict:
    return {
        "FS0_demo": DEMO,
        "FS1_noTE": DEMO + FREQ,
        "FS1_base": DEMO + FREQ + te_cols,
        "FS2_signal": SIGNAL + ["pair_seen"],
        "FS3_noTE": DEMO + FREQ + SIGNAL,
        "FS3_combined": DEMO + FREQ + te_cols + SIGNAL,
    }


# --------------------------------------------------------------------------- unlabeled block
def _unlabeled_block(ref_idx, tgt_idx, drug, adr, reason, gid, cfg, seed):
    N, n_drug, n_adr, joint = reference_counts(drug[ref_idx], adr[ref_idx], gid[ref_idx])
    r = pd.DataFrame({"g": gid[ref_idx], "r": reason[ref_idx]}).drop_duplicates()["r"].value_counts()
    td = pd.Series(drug[tgt_idx])
    ta = pd.Series(adr[tgt_idx])
    nd = td.map(n_drug).fillna(0).values
    na = ta.map(n_adr).fillna(0).values
    a = (pd.DataFrame({"d": td.values, "a": ta.values})
         .merge(joint.reset_index(), on=["d", "a"], how="left")["n11"].fillna(0).to_numpy(float))
    nr = pd.Series(reason[tgt_idx]).map(r).fillna(0).values
    # MGPS prior fitted on the reference set only
    jr = joint.reset_index()
    Er = jr["d"].map(n_drug).values * jr["a"].map(n_adr).values / N
    prior = fit_mgps_prior(jr["n11"].values, Er, cfg["dpa"]["mgps_init"], cfg["dpa"]["mgps_max_fit_pairs"], seed)
    sig = dpa_scores(a, nd, na, N, prior, cfg["dpa"])
    out = pd.DataFrame({
        "log_drug_rate": np.log((nd + 0.5) / N), "log_adr_rate": np.log((na + 0.5) / N),
        "log_reason_rate": np.log((nr + 0.5) / N), "log_pair_rate": np.log((a + 0.5) / N),
        "drug_seen": (nd > 0).astype(np.int8), "adr_seen": (na > 0).astype(np.int8),
        "pair_seen": (a > 0).astype(np.int8), "pair_count_ref": a,
    })
    for c in SIGNAL:
        out[c] = sig[c].values
    return out, prior


# --------------------------------------------------------------------------- target encoding
def _te_block(ref_idx, tgt_idx, keys: dict, gid, Y: dict, m: float):
    """Report-level smoothed target encoding. Y: {task: y array}; multiclass -> one column per class."""
    cols = {}
    for task, y in Y.items():
        classes = np.unique(y)
        binary = len(classes) == 2
        targets = [1] if binary else list(classes)
        for kname, kval in keys.items():
            ref = pd.DataFrame({"k": kval[ref_idx], "g": gid[ref_idx], "y": y[ref_idx]}).drop_duplicates(["k", "g"])
            tk = pd.Series(kval[tgt_idx])
            for cl in targets:
                yy = (ref["y"].values == cl).astype(float)
                prior = yy.mean()
                st = pd.DataFrame({"k": ref["k"].values, "y": yy}).groupby("k")["y"].agg(["sum", "count"])
                enc = (st["sum"] + m * prior) / (st["count"] + m)
                cname = f"te_{kname}_{task}" + ("" if binary else f"_c{cl}")
                cols[cname] = tk.map(enc).fillna(prior).values
    return pd.DataFrame(cols)


# --------------------------------------------------------------------------- public API
def build_fold_features(fit_idx, apply_idx_list, base, attrs, gid, Y, cfg, seed=0):
    """Return (X_fit, [X_apply ...]) with all learned features computed leakage-free.

    fit_idx        rows the model is trained on (features cross-fitted within these rows)
    apply_idx_list list of row-index arrays (validation, test) featurised from ALL fit rows
    """
    drug, adr, reason = base["drug"], base["adr"], base["reason"]
    keys = {"drug": drug, "adr": adr}
    m = cfg["features"]["te_smoothing"]

    # ---- cross-fitted features for the fitting rows
    parts = []
    gkf = GroupKFold(n_splits=cfg["features"]["inner_folds"])
    for k, (r, t) in enumerate(gkf.split(fit_idx, groups=gid[fit_idx])):
        ref, tgt = fit_idx[r], fit_idx[t]
        u, _ = _unlabeled_block(ref, tgt, drug, adr, reason, gid, cfg, seed + k)
        te = _te_block(ref, tgt, keys, gid, Y, m)
        parts.append(pd.concat([u, te], axis=1).set_index(pd.Index(tgt)))
    X_fit = pd.concat(parts).loc[fit_idx]

    # ---- features for the held-out rows, reference = all fitting rows
    X_apply = []
    for idx in apply_idx_list:
        u, _ = _unlabeled_block(fit_idx, idx, drug, adr, reason, gid, cfg, seed + 99)
        te = _te_block(fit_idx, idx, keys, gid, Y, m)
        X_apply.append(pd.concat([u, te], axis=1).set_index(pd.Index(idx)))

    def add_attrs(X):
        A = attrs.iloc[X.index.values].reset_index(drop=True)
        return pd.concat([A, X.reset_index(drop=True)], axis=1)

    return add_attrs(X_fit), [add_attrs(X) for X in X_apply]


def te_columns(X: pd.DataFrame, task: str) -> list[str]:
    return [c for c in X.columns if c.startswith("te_") and (c.endswith(f"_{task}") or f"_{task}_c" in c)]
