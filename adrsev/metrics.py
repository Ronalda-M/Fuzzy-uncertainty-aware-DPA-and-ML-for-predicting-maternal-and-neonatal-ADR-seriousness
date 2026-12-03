"""Imbalance-aware metrics, DeLong test, corrected resampled t-test, report-level cluster bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, confusion_matrix, precision_recall_fscore_support,
                             cohen_kappa_score, brier_score_loss, accuracy_score)


def _ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def binary_metrics(y, p, yhat) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
        "PR_AUC_neg": average_precision_score(1 - y, 1 - p),
        "Macro_F1": f1_score(y, yhat, average="macro"), "F1_pos": f1_score(y, yhat),
        "Sensitivity": tp / max(tp + fn, 1), "Specificity": tn / max(tn + fp, 1),
        "PPV": tp / max(tp + fp, 1), "NPV": tn / max(tn + fn, 1),
        "Balanced_Acc": balanced_accuracy_score(y, yhat), "MCC": matthews_corrcoef(y, yhat),
        "Accuracy": accuracy_score(y, yhat), "Brier": brier_score_loss(y, p), "ECE": _ece(y, p),
    }


def multiclass_metrics(y, P, yhat) -> dict:
    K = P.shape[1]
    Y = np.eye(K)[y]
    spec = []
    cm = confusion_matrix(y, yhat, labels=range(K))
    for k in range(K):
        tn = cm.sum() - cm[k].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        spec.append(tn / max(tn + fp, 1))
    return {
        "ROC_AUC": roc_auc_score(y, P, multi_class="ovr", average="macro", labels=range(K)),
        "PR_AUC": np.mean([average_precision_score(Y[:, k], P[:, k]) for k in range(K)]),
        "Macro_F1": f1_score(y, yhat, average="macro"), "Weighted_F1": f1_score(y, yhat, average="weighted"),
        "Sensitivity": balanced_accuracy_score(y, yhat),            # macro recall
        "Specificity": float(np.mean(spec)),                        # macro specificity
        "Balanced_Acc": balanced_accuracy_score(y, yhat), "MCC": matthews_corrcoef(y, yhat),
        "QWK": cohen_kappa_score(y, yhat, weights="quadratic"),      # ordinal agreement
        "MAE_tier": float(np.mean(np.abs(y - yhat))),
        "Accuracy": accuracy_score(y, yhat), "Brier": float(np.mean(np.sum((P - Y) ** 2, 1))),
    }


def per_class_table(y, P, yhat, names) -> pd.DataFrame:
    K = P.shape[1]
    pr, rc, f1, sup = precision_recall_fscore_support(y, yhat, labels=range(K), zero_division=0)
    cm = confusion_matrix(y, yhat, labels=range(K))
    rows = []
    for k in range(K):
        tn = cm.sum() - cm[k].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        yk = (y == k).astype(int)
        rows.append({"Class": names[k], "Support": int(sup[k]), "Precision": pr[k], "Recall (sensitivity)": rc[k],
                     "Specificity": tn / max(tn + fp, 1), "F1": f1[k],
                     "PR_AUC": average_precision_score(yk, P[:, k]) if yk.any() else np.nan,
                     "Prevalence": yk.mean()})
    return pd.DataFrame(rows)


def evaluate(y, P, yhat, binary) -> dict:
    return binary_metrics(y, P[:, 1], yhat) if binary else multiclass_metrics(y, P, yhat)


# --------------------------------------------------------------------------- DeLong
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong_test(y, p1, p2):
    """Paired DeLong test (Sun & Xu 2014 fast algorithm). Returns (auc1, auc2, z, p)."""
    y = np.asarray(y)
    pos, neg = p1[y == 1], p1[y == 0]
    m, n = len(pos), len(neg)
    preds = np.vstack([np.r_[p1[y == 1], p1[y == 0]], np.r_[p2[y == 1], p2[y == 0]]])
    tx = np.array([_midrank(r[:m]) for r in preds])
    ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


# --------------------------------------------------------------------------- corrected resampled t-test
def corrected_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test over CV folds."""
    d = np.asarray(diffs, float)
    k = len(d)
    if k < 2 or np.allclose(d.std(ddof=1), 0):
        return float(d.mean()), np.nan, np.nan
    var = (1 / k + n_test / n_train) * d.var(ddof=1)
    t = d.mean() / np.sqrt(var)
    return float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), k - 1))


# --------------------------------------------------------------------------- cluster bootstrap
def cluster_bootstrap_diff(gid, fn, n_boot=300, seed=0):
    """Bootstrap over reports (clusters). fn(idx) -> scalar difference. Returns (lo, hi)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(gid, kind="stable")
    gs = gid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    sizes = np.diff(np.r_[starts, len(gs)])
    G = len(starts)
    vals = []
    for _ in range(n_boot):
        s = rng.integers(0, G, G)
        sz = sizes[s]
        offs = np.repeat(starts[s] - np.r_[0, np.cumsum(sz)[:-1]], sz)
        idx = order[np.arange(sz.sum()) + offs]
        try:
            vals.append(fn(idx))
        except ValueError:
            continue
    v = np.asarray(vals)
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
