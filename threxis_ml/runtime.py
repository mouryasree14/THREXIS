"""Helpers copied VERBATIM from notebook section 0 / section 6 (ransomware_mendeley_v3).

The saved bundle (ransomware_pipeline.joblib) contains an instance of `SoftVote`, which the notebook
defined in `__main__`. To unpickle it outside the notebook, those names must exist in `__main__`.
`notebook_namespace()` provides that temporarily. Do not "improve" these functions: the calibrated
threshold is only valid for exactly this behaviour.
"""
from __future__ import annotations
import contextlib
import sys
import numpy as np


def proba_aligned(mdl, X, classes):
    p = mdl.predict_proba(X)
    full = np.zeros((len(X), len(classes)))
    full[:, np.searchsorted(classes, mdl.classes_)] = p
    return full


def predict_all(models, X, classes):
    res = {n: proba_aligned(m, X, classes) for n, m in models.items()}
    res["SoftVote"] = np.mean(list(res.values()), axis=0)  # fixed composition: all models in the dict
    return res


class SoftVote:
    """wrapper for the saved bundle: averages the probabilities of fitted models."""
    def __init__(self, models, classes):
        self.models, self.classes_ = models, np.asarray(classes)

    def predict_proba(self, X):
        return np.mean([proba_aligned(m, X, self.classes_) for m in self.models.values()], axis=0)


def knn_dist(nn, X):
    return nn.kneighbors(np.asarray(X))[0].mean(1)


def apply_rule(rule, P, dist, thr):
    if rule == "kNN dist":
        return dist > thr[rule]
    if rule == "SoftVote conf OR kNN dist":
        return ((1 - P["SoftVote"].max(1)) > thr[rule][0]) | (dist > thr[rule][1])
    m = rule.replace(" conf", "")
    return (1 - P[m].max(1)) > thr[rule]


@contextlib.contextmanager
def notebook_namespace():
    """Temporarily expose the notebook-defined class under __main__ so joblib/pickle can resolve it."""
    main = sys.modules["__main__"]
    saved = {k: getattr(main, k, None) for k in ("SoftVote",)}
    had = {k: hasattr(main, k) for k in saved}
    main.SoftVote = SoftVote
    try:
        yield
    finally:
        for k, v in saved.items():
            if had[k]:
                setattr(main, k, v)
            else:
                delattr(main, k)
