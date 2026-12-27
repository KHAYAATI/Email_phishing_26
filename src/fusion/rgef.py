r"""Module 5 - Reliability-Gated Evidence Fusion (RGEF).

Each expert v (text, structure, URL, metadata, graph, CAD) outputs a logit l_v(x). For every sample a reliability
vector r_v(x) is formed from
    a_v   modality availability (0/1)
    H_v   predictive entropy of the expert
    D_v   disagreement  |l_v - mean_{u != v, available} l_u|
    O_v   out-of-distribution score: log(1 + standardised squared distance to the TRAIN centroid of view v)
Gate and fused prediction:
    s_v = u_v^T r_v + c_v           (masked to -inf when a_v = 0, except in the 'fixed' variant)
    g_v = softmax_v(s_v)
    p(x) = sigma( alpha * sum_v g_v l_v + beta )
Variants compared in the ablation: early (concatenated features, one model), late (uniform average of available
logits), fixed (global learned weights, no masking), availability (global weights + availability mask),
reliability (full r_v).  Parameters are fitted by L-BFGS with analytic gradients on a validation split that is
disjoint from the test data (val_A); calibration and abstention thresholds use a second split (val_B).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2)


def reliability_features(L: np.ndarray, A: np.ndarray, O: np.ndarray) -> np.ndarray:
    """L, A, O: (n, V). Returns R: (n, V, 4) = [availability, entropy, disagreement, ood]."""
    n, V = L.shape
    P = 1 / (1 + np.exp(-np.clip(L, -30, 30)))
    D = np.zeros_like(L)
    for v in range(V):
        others = np.delete(np.arange(V), v)
        w = A[:, others]
        mean_o = (L[:, others] * w).sum(1) / np.maximum(w.sum(1), 1)
        D[:, v] = np.abs(L[:, v] - mean_o) * (w.sum(1) > 0)
    return np.stack([A, entropy(P), np.tanh(D / 4), np.tanh(O / 4)], axis=2)


class RGEF:
    def __init__(self, gate: str = "reliability", l2: float = 1e-3):
        assert gate in ("late", "fixed", "availability", "reliability")
        self.gate, self.l2 = gate, l2

    def _unpack(self, th, V, R):
        u = th[: V * R].reshape(V, R); c = th[V * R: V * R + V]; alpha, beta = th[-2], th[-1]
        return u, c, alpha, beta

    def _scores(self, u, c, Rf, A):
        if self.gate == "late":
            s = np.zeros(A.shape)
        elif self.gate in ("fixed", "availability"):
            s = np.broadcast_to(c, A.shape).copy()
        else:
            s = np.einsum("nvr,vr->nv", Rf, u) + c
        if self.gate != "fixed":
            s = np.where(A > 0, s, -1e9)
        s = s - s.max(1, keepdims=True)
        g = np.exp(s); g /= g.sum(1, keepdims=True)
        return g

    def _loss(self, th, L, A, Rf, y, w):
        n, V = L.shape; R = Rf.shape[2]
        u, c, alpha, beta = self._unpack(th, V, R)
        g = self._scores(u, c, Rf, A)
        F = (g * L).sum(1)
        z = alpha * F + beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        loss = -np.sum(w * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))) / n
        loss += self.l2 * (np.sum(u ** 2) + np.sum(c ** 2))
        dz = w * (p - y) / n
        dF = dz * alpha
        ds = dF[:, None] * g * (L - F[:, None])
        if self.gate != "fixed":
            ds = ds * (A > 0)
        du = np.einsum("nv,nvr->vr", ds, Rf) + 2 * self.l2 * u if self.gate == "reliability" else np.zeros_like(u)
        dc = ds.sum(0) + 2 * self.l2 * c if self.gate in ("fixed", "availability", "reliability") else np.zeros_like(c)
        grad = np.concatenate([du.ravel(), dc, [np.sum(dz * F), np.sum(dz)]])
        return loss, grad

    def fit(self, L, A, O, y):
        y = np.asarray(y, float)
        Rf = reliability_features(L, A, O)
        n, V = L.shape; R = Rf.shape[2]
        pos_w = (n - y.sum()) / max(1, y.sum()); w = np.where(y == 1, pos_w, 1.0); w /= w.mean()
        th0 = np.concatenate([np.zeros(V * R + V), [1.0, 0.0]])
        res = minimize(self._loss, th0, args=(L, A, Rf, y, w), jac=True, method="L-BFGS-B",
                       options={"maxiter": 500})
        self.th, self.V, self.R, self.opt = res.x, V, R, {"success": bool(res.success), "fun": float(res.fun)}
        return self

    def weights(self, L, A, O):
        u, c, *_ = self._unpack(self.th, self.V, self.R)
        return self._scores(u, c, reliability_features(L, A, O), A)

    def fused_logit(self, L, A, O):
        u, c, alpha, beta = self._unpack(self.th, self.V, self.R)
        g = self._scores(u, c, reliability_features(L, A, O), A)
        return alpha * (g * L).sum(1) + beta

    def predict_proba(self, L, A, O):
        return 1 / (1 + np.exp(-np.clip(self.fused_logit(L, A, O), -30, 30)))


class OODScorer:
    """Per-view diagonal-Gaussian distance to the training distribution (cheap, CPU-friendly)."""

    def fit(self, X, avail=None):
        Xa = X if avail is None else X[avail > 0]
        if len(Xa) == 0:
            Xa = X
        self.mu = Xa.mean(0); self.sd = Xa.std(0) + 1e-6
        d = self._raw(Xa)
        self.ref = np.quantile(d, 0.5) + 1e-9
        return self

    def _raw(self, X):
        return np.mean(((X - self.mu) / self.sd) ** 2, axis=1)

    def score(self, X):
        return np.log1p(self._raw(X) / self.ref)
