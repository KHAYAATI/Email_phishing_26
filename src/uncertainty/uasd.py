"""Module 6 - Uncertainty-Aware Selective Detection (UASD).

* temperature scaling fitted on the calibration split (val_B), never on test
* uncertainty score U(x) = mean of rank-normalised [predictive entropy, gate-weighted expert disagreement, OOD]
  (ranks are taken w.r.t. the val_B distribution so the score is comparable across test sets)
* abstention threshold tau = the largest-coverage threshold on val_B whose selective risk <= target risk
* final action per e-mail: "phishing" | "legitimate" | "abstain"

No distribution-free guarantee is claimed: the threshold is an empirical validation estimate and its test-time
selective risk is reported (with bootstrap CIs) rather than assumed.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def fit_temperature(logit, y):
    y = np.asarray(y, float)

    def nll(T):
        p = 1 / (1 + np.exp(-np.clip(logit / T, -30, 30)))
        return -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def _rank_against(ref, x):
    ref = np.sort(ref)
    return np.searchsorted(ref, x, side="right") / max(1, len(ref))


class UASD:
    def __init__(self, target_risk: float = 0.01, threshold: float = 0.5):
        self.target_risk, self.threshold = target_risk, threshold

    def components(self, logit, disagreement, ood):
        p = 1 / (1 + np.exp(-np.clip(logit / self.T, -30, 30)))
        pc = np.clip(p, 1e-9, 1 - 1e-9)
        ent = -(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))
        return p, np.column_stack([ent, disagreement, ood])

    def fit(self, logit_val, y_val, disagreement_val, ood_val):
        self.T = fit_temperature(logit_val, y_val)
        p, C = self.components(logit_val, disagreement_val, ood_val)
        self.ref = [C[:, j].copy() for j in range(C.shape[1])]
        U = self.uncertainty_from(C)
        pred = (p >= self.threshold).astype(int)
        err = (pred != y_val).astype(float)
        order = np.argsort(U)  # most certain first
        cum_risk = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        ok = np.where(cum_risk <= self.target_risk)[0]
        k = ok.max() + 1 if len(ok) else max(1, int(0.05 * len(order)))
        self.tau = float(U[order][k - 1])
        self.val_coverage = k / len(order)
        return self

    def uncertainty_from(self, C):
        return np.mean([_rank_against(self.ref[j], C[:, j]) for j in range(C.shape[1])], axis=0)

    def decide(self, logit, disagreement, ood):
        p, C = self.components(logit, disagreement, ood)
        U = self.uncertainty_from(C)
        action = np.where(U > self.tau, "abstain", np.where(p >= self.threshold, "phishing", "legitimate"))
        return {"p_phishing": p, "p_legitimate": 1 - p, "uncertainty": U, "action": action}


def risk_coverage(y, p, U, threshold=0.5, n_points=50):
    pred = (p >= threshold).astype(int)
    err = (pred != y).astype(float)
    order = np.argsort(U)
    cum = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    cov = np.arange(1, len(y) + 1) / len(y)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    aurc = float(np.mean(cum))
    return {"coverage": cov[idx], "selective_risk": cum[idx], "AURC": aurc}
