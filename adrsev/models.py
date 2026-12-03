"""Model zoo with imbalance handling and decision-threshold tuning."""
from __future__ import annotations

import inspect
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import balanced_accuracy_score, f1_score


def make_model(name: str, params: dict, seed: int):
    p = dict(params or {})
    if name == "LR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(class_weight="balanced", random_state=seed, **p))
    if name == "RF":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, **p))
    if name == "ET":
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesClassifier(class_weight="balanced_subsample", random_state=seed, **p))
    if name == "HistGBM":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, **p)
    if name == "AdaBoost":
        return make_pipeline(SimpleImputer(strategy="median"),
                             AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2),
                                                random_state=seed, **p))
    if name == "MLP":
        p["hidden_layer_sizes"] = tuple(p.get("hidden_layer_sizes", (64, 32)))
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(random_state=seed, **p))
    raise ValueError(name)


def fit_model(model, X, y):
    """MLP/AdaBoost have no class_weight: pass balanced sample weights where the estimator accepts them."""
    last = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(last, (MLPClassifier, AdaBoostClassifier)) and "sample_weight" in inspect.signature(last.fit).parameters:
        sw = compute_sample_weight("balanced", y)
        key = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
        return model.fit(X, y, **{key: sw})
    return model.fit(X, y)


# --------------------------------------------------------------------------- decision rules
def tune_binary_threshold(y, p, objective="balanced_accuracy"):
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 199)))
    best_t, best_s = 0.5, -np.inf
    for t in grid:
        yh = (p >= t).astype(int)
        s = balanced_accuracy_score(y, yh) if objective == "balanced_accuracy" else f1_score(y, yh, average="macro")
        if s > best_s:
            best_t, best_s = float(t), s
    return best_t


def tune_class_offsets(y, P, sweeps=3):
    """Coordinate ascent on additive log-probability offsets maximising macro-F1 (validation set only)."""
    L = np.log(np.clip(P, 1e-9, 1))
    off = np.zeros(P.shape[1])
    grid = np.linspace(-2.5, 2.5, 41)
    best = f1_score(y, np.argmax(L, 1), average="macro")
    for _ in range(sweeps):
        for k in range(1, P.shape[1]):
            for g in grid:
                o = off.copy()
                o[k] = g
                s = f1_score(y, np.argmax(L + o, 1), average="macro")
                if s > best + 1e-6:
                    best, off = s, o
    return off


def apply_decision(P, rule, binary):
    if binary:
        return (P[:, 1] >= rule).astype(int)
    return np.argmax(np.log(np.clip(P, 1e-9, 1)) + rule, 1)
