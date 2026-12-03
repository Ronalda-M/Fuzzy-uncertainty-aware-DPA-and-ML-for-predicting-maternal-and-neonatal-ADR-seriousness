"""Report-grouped, leakage-free evaluation loop."""
from __future__ import annotations

import logging
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.inspection import permutation_importance

from .features import build_fold_features, feature_sets, te_columns
from .models import make_model, fit_model, tune_binary_threshold, tune_class_offsets, apply_decision
from .metrics import evaluate

log = logging.getLogger("adrsev")


def outer_splits(strat_y, gid, cfg):
    sgkf = StratifiedGroupKFold(n_splits=cfg["cv"]["outer_folds"], shuffle=True, random_state=cfg["cv"]["seed"])
    return [(tr, te) for tr, te in sgkf.split(np.zeros(len(gid)), strat_y, groups=gid)]


def temporal_split(years, cutoff):
    years = np.asarray(years)
    return [(np.flatnonzero(years <= cutoff), np.flatnonzero(years > cutoff))]


def run(base, attrs, gid, targets: dict, splits, cfg, plan: dict, tag: str):
    """
    base     dict of ndarrays: drug, adr, reason
    targets  {task: (y, class_names)}
    plan     {feature_set: [model names]}
    Returns dict with fold-level metrics, pooled out-of-fold predictions, importances, fold sizes.
    """
    n = len(gid)
    seed = cfg["cv"]["seed"]
    Y = {t: v[0] for t, v in targets.items()}
    rows, sizes, importances = [], [], []
    oof = {}
    for t, (y, names) in targets.items():
        K = len(names)
        for fs, models in plan.items():
            for mname in models:
                oof[(t, fs, mname)] = {"P": np.full((n, K), np.nan, np.float32),
                                       "yhat": np.full(n, -1, np.int16), "yhat_default": np.full(n, -1, np.int16)}

    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        gss = GroupShuffleSplit(n_splits=1, test_size=cfg["cv"]["val_fraction"], random_state=seed + k)
        fi, vi = next(gss.split(tr, groups=gid[tr]))
        fit_idx, val_idx = tr[fi], tr[vi]
        X_fit, (X_val, X_te) = build_fold_features(fit_idx, [val_idx, te], base, attrs, gid, Y, cfg, seed=seed + 10 * k)
        sizes.append({"fold": k, "n_fit": len(fit_idx), "n_val": len(val_idx), "n_test": len(te),
                      "n_train_total": len(tr),
                      "test_pairs_unseen_in_training_%": round(100 * (1 - X_te["pair_seen"].mean()), 2)})
        log.info("[%s] fold %d: features built in %.0fs (fit=%s, val=%s, test=%s)", tag, k, time.time() - t0,
                 f"{len(fit_idx):,}", f"{len(val_idx):,}", f"{len(te):,}")
        for t, (y, names) in targets.items():
            binary = len(names) == 2
            fsets = feature_sets(te_columns(X_fit, t))
            for fs, models in plan.items():
                cols = fsets[fs]
                for mname in models:
                    t1 = time.time()
                    mdl = make_model(mname, cfg["models"]["params"].get(mname), seed)
                    fit_model(mdl, X_fit[cols], y[fit_idx])
                    Pv = mdl.predict_proba(X_val[cols])
                    Pt = mdl.predict_proba(X_te[cols])
                    if binary:
                        rule = tune_binary_threshold(y[val_idx], Pv[:, 1], cfg["cv"]["threshold_objective"])
                        default = 0.5
                    else:
                        rule = tune_class_offsets(y[val_idx], Pv)
                        default = np.zeros(Pt.shape[1])
                    yh = apply_decision(Pt, rule, binary)
                    yd = apply_decision(Pt, default, binary)
                    for dec, yy in (("tuned", yh), ("default", yd)):
                        r = {"split": tag, "fold": k, "task": t, "feature_set": fs, "model": mname, "decision": dec}
                        r.update(evaluate(y[te], Pt, yy, binary))
                        rows.append(r)
                    o = oof[(t, fs, mname)]
                    o["P"][te] = Pt
                    o["yhat"][te] = yh
                    o["yhat_default"][te] = yd
                    if k == 0 and mname == cfg["models"]["importance_model"] and fs == "FS3_combined":
                        importances.append(_importance(mdl, X_te[cols], y[te], binary, t, cfg, seed))
                    log.info("[%s] fold %d %-12s %-13s %-8s  %.0fs", tag, k, t, fs, mname, time.time() - t1)
    return {"fold_metrics": pd.DataFrame(rows), "oof": oof, "sizes": pd.DataFrame(sizes),
            "importance": pd.concat(importances) if importances else pd.DataFrame(), "splits": splits}


def _importance(model, X, y, binary, task, cfg, seed):
    m = min(cfg["output"]["importance_subsample"], len(X))
    idx = np.random.default_rng(seed).choice(len(X), m, replace=False)
    scoring = "average_precision" if binary else "neg_log_loss"
    r = permutation_importance(model, X.iloc[idx], y[idx], scoring=scoring, n_repeats=5, random_state=seed, n_jobs=1)
    return pd.DataFrame({"task": task, "feature": X.columns, "importance_mean": r.importances_mean,
                         "importance_sd": r.importances_std, "scoring": scoring}).sort_values("importance_mean",
                                                                                             ascending=False)
