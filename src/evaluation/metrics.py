"""Phase M - metrics, confidence intervals and statistical tests.

Thresholds are fixed (0.5 on calibrated probabilities) or chosen on validation data only: never on test data.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def ece_score(y, p, bins: int = 15) -> float:
    y = np.asarray(y); p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    conf = np.where(p >= 0.5, p, 1 - p); pred = (p >= 0.5).astype(int)
    acc = (pred == y).astype(float)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def all_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int); p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    two = len(np.unique(y)) == 2
    return {
        "n": len(y), "prevalence": float(y.mean()),
        "accuracy": (tp + tn) / len(y),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / max(1, tn + fp), "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, pred) if two else float("nan"),
        "roc_auc": roc_auc_score(y, p) if two else float("nan"),
        "pr_auc": average_precision_score(y, p) if two else float("nan"),
        "fpr": fp / max(1, fp + tn), "fnr": fn / max(1, fn + tp),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if two else float("nan"),
        "brier": brier_score_loss(y, p), "ece": ece_score(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def _fast(y, p, metric, t=0.5):
    """Vectorised F1 / accuracy / FPR / recall for bootstrap loops (avoids recomputing every metric)."""
    pred = p >= t
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    if metric == "f1":
        return 2 * tp / max(1, 2 * tp + fp + fn)
    if metric == "accuracy":
        return (tp + tn) / len(y)
    if metric == "fpr":
        return fp / max(1, fp + tn)
    if metric == "recall":
        return tp / max(1, tp + fn)
    return all_metrics(y, p)[metric]


def bootstrap_ci(y, p, metric: str = "f1", B: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple:
    rng = np.random.RandomState(seed)
    y = np.asarray(y); p = np.asarray(p)
    vals = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(_fast(y[i], p[i], metric))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap(y, p_a, p_b, metric: str = "f1", B: int = 1000, seed: int = 0) -> dict:
    """Two-sided paired bootstrap for metric(A) - metric(B) on the same test items."""
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(_fast(y[i], p_a[i], metric) - _fast(y[i], p_b[i], metric))
    d = np.asarray(d)
    pval = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta_mean": float(d.mean()), "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)), "p_value": float(min(1.0, pval))}


def mcnemar(y, p_a, p_b, t: float = 0.5) -> dict:
    a = (p_a >= t).astype(int) == y; b = (p_b >= t).astype(int) == y
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    n = n01 + n10
    pval = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0  # exact
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": pval}


def wilcoxon_over_runs(scores_a, scores_b) -> dict:
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    if len(a) < 2 or np.allclose(a, b):
        return {"statistic": float("nan"), "p_value": 1.0, "n": len(a)}
    r = stats.wilcoxon(a, b, zero_method="zsplit")
    return {"statistic": float(r.statistic), "p_value": float(r.pvalue), "n": len(a)}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni step-down adjustment; returns adjusted p-values with the same keys."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; running = 0.0
    for k, (key, p) in enumerate(items):
        adj = min(1.0, (m - k) * p)
        running = max(running, adj)
        out[key] = running
    return out


def summarise_runs(rows: list[dict], keys=("f1", "mcc", "roc_auc", "pr_auc", "fpr", "ece", "brier")) -> dict:
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r and r[k] == r[k]], float)
        if len(v):
            out[f"{k}_mean"] = float(v.mean()); out[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return out
