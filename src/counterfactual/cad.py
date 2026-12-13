r"""Module 2 - Counterfactual Artifact Disentanglement (CAD) with label-shift-aware (class-conditional) adversary.

Problem. In public phishing-email benchmarks the corpus identity S is strongly associated with the label Y
(several corpora are single-class). A *marginal* source adversary (DANN-style) that removes all information about
S from the evidence representation also removes label information whenever P(Y|S) differs across corpora
(Zhao et al., ICML 2019). PACE-X therefore removes *class-conditional* source information, I(Z_e; S | Y), following
the conditional-invariance idea of Li et al. (ECCV 2018), while a separate nuisance space Z_n is allowed to absorb
corpus artefacts and is discarded at prediction time.

Model (numpy, CPU, exact gradients):
    Z_e = tanh(X W_e + b_e)          evidence space     (used for prediction)
    Z_n = tanh(X W_n + b_n)          nuisance space     (absorbs corpus identity; not used for prediction)
    f(x) = Z_e w + b                 phishing logit
    q_c(s | Z_e) = softmax(Z_e A_c + a_c) restricted to sources present in class c      (adversary per class)
    r(s | Z_n)   = softmax(Z_n B + c)                                                    (nuisance head)

Objective (min over encoders/heads, max over adversaries via gradient reversal):
    L = L_task(f, y)                                     class-balanced BCE
      + lambda_n   * CE(r(.|Z_n), s)                     nuisance absorbs S
      - lambda_adv * sum_c CE(q_c(.|Z_e), s | y=c)       GRL: Z_e uninformative about S within each class
      + lambda_o   * || Z_e^T Z_n / B ||_F^2             decorrelation of the two spaces
      + lambda_cec * mean (f(x) - f(T(x)))^2             counterfactual consistency, T ~ meaning-preserving MP

This is an *invariance-seeking* representation learner on observational data. It does NOT identify causal
mechanisms and no causal-identification claim is made.
"""
from __future__ import annotations

import numpy as np


def _softmax(z, mask=None):
    if mask is not None:
        z = np.where(mask, z, -1e9)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Adam:
    def __init__(self, params: dict, lr: float):
        self.p, self.lr, self.t = params, lr, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + eps)


class CAD:
    def __init__(self, hidden=128, epochs=30, lr=3e-3, batch=256, lambda_adv=0.5, adversary="conditional",
                 lambda_cec=0.5, lambda_n=0.5, lambda_o=0.1, weight_decay=1e-4, seed=0, patience=5, verbose=False):
        self.__dict__.update(locals()); del self.__dict__["self"]

    # ------------------------------------------------------------------------------------------ setup
    def _init(self, d, n_src):
        rng = np.random.RandomState(self.seed)
        h = self.hidden
        s = lambda a, b: rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b))  # noqa: E731
        n_heads = 2 if self.adversary == "conditional" else 1
        self.P = {"We": s(d, h), "be": np.zeros(h), "Wn": s(d, h), "bn": np.zeros(h),
                  "w": s(h, 1)[:, 0], "b": np.zeros(1), "B": s(h, n_src), "c": np.zeros(n_src)}
        self.A = {"A": np.stack([s(h, n_src) for _ in range(n_heads)]), "a": np.zeros((n_heads, n_src))}

    def _forward_e(self, X):
        Ze = np.tanh(X @ self.P["We"] + self.P["be"])
        return Ze, Ze @ self.P["w"] + self.P["b"][0]

    # ------------------------------------------------------------------------------------------ training
    def fit(self, X, y, s, X_cf=None, X_val=None, y_val=None):
        """X: (n,d) dense evidence; y: labels; s: integer source ids; X_cf: features of MP-transformed copies."""
        X = np.asarray(X, float); y = np.asarray(y, float); s = np.asarray(s, int)
        n, d = X.shape
        n_src = int(s.max()) + 1
        self._init(d, n_src)
        # sources present within each class (adversary predicts only among them)
        self.src_mask = np.zeros((2, n_src), bool)
        for c in (0, 1):
            self.src_mask[c, np.unique(s[y == c])] = True
        pos_w = (n - y.sum()) / max(1.0, y.sum())
        w_i = np.where(y == 1, pos_w, 1.0); w_i = w_i / w_i.mean()
        opt, opt_a = Adam(self.P, self.lr), Adam(self.A, self.lr)
        rng = np.random.RandomState(self.seed)
        best, best_P, bad = np.inf, None, 0
        self.history = []
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            for i0 in range(0, n, self.batch):
                bi = perm[i0:i0 + self.batch]
                g, ga = self._grads(X[bi], y[bi], s[bi], w_i[bi], None if X_cf is None else X_cf[bi])
                opt.step(g); opt_a.step(ga)
            if X_val is not None:
                pv = self.predict_proba(X_val)
                vl = float(-np.mean(y_val * np.log(pv + 1e-9) + (1 - y_val) * np.log(1 - pv + 1e-9)))
                sub = rng.choice(n, min(n, 5000), replace=False)
                pt = self.predict_proba(X[sub])
                tl = float(-np.mean(y[sub] * np.log(pt + 1e-9) + (1 - y[sub]) * np.log(1 - pt + 1e-9)))
                self.history.append({"epoch": ep, "val_logloss": vl, "train_logloss": tl})
                if vl < best - 1e-5:
                    best, bad = vl, 0
                    best_P = {k: v.copy() for k, v in self.P.items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_P is not None:
            self.P = best_P
        return self

    def _grads(self, X, y, s, w, Xcf):
        P, A = self.P, self.A
        B = len(y)
        Ze = np.tanh(X @ P["We"] + P["be"]); Zn = np.tanh(X @ P["Wn"] + P["bn"])
        logit = Ze @ P["w"] + P["b"][0]
        p = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        dlogit = w * (p - y) / B
        g = {k: np.zeros_like(v) for k, v in P.items()}
        ga = {k: np.zeros_like(v) for k, v in A.items()}
        dZe = np.outer(dlogit, P["w"]); dZn = np.zeros_like(Zn)
        # CEC consistency on MP-transformed copies
        if Xcf is not None and self.lambda_cec > 0:
            Zc = np.tanh(Xcf @ P["We"] + P["be"])
            lc = Zc @ P["w"] + P["b"][0]
            diff = 2 * self.lambda_cec * (logit - lc) / B
            dlogit = dlogit + diff
            dZe = np.outer(dlogit, P["w"])
            dZc = np.outer(-diff, P["w"])
            g["w"] += Zc.T @ (-diff); g["b"] += -diff.sum()
            dac = dZc * (1 - Zc ** 2)
            g["We"] += Xcf.T @ dac; g["be"] += dac.sum(0)
        g["w"] += Ze.T @ dlogit; g["b"] += dlogit.sum()
        # nuisance head on Z_n
        oh = np.eye(P["B"].shape[1])[s]
        R = _softmax(Zn @ P["B"] + P["c"])
        dR = self.lambda_n * (R - oh) / B
        g["B"] += Zn.T @ dR; g["c"] += dR.sum(0); dZn += dR @ P["B"].T
        # adversary on Z_e (class-conditional or marginal) with gradient reversal
        if self.adversary != "none" and self.lambda_adv > 0:
            heads = [(0, y == 0), (1, y == 1)] if self.adversary == "conditional" else [(0, np.ones(B, bool))]
            for h, m in heads:
                if m.sum() == 0:
                    continue
                mask = self.src_mask[h] if self.adversary == "conditional" else self.src_mask.any(0)
                if mask.sum() < 2:   # single available source in this class: nothing to remove
                    continue
                Q = _softmax(Ze[m] @ A["A"][h] + A["a"][h], mask[None, :])
                dQ = (Q - oh[m]) / B
                ga["A"][h] += Ze[m].T @ dQ; ga["a"][h] += dQ.sum(0)
                dZe[m] += -self.lambda_adv * (dQ @ A["A"][h].T)          # gradient reversal
        # decorrelation
        if self.lambda_o > 0:
            C = Ze.T @ Zn / B
            dZe += self.lambda_o * 2 * Zn @ C.T / B
            dZn += self.lambda_o * 2 * Ze @ C / B
        dae = dZe * (1 - Ze ** 2); dan = dZn * (1 - Zn ** 2)
        g["We"] += X.T @ dae + self.weight_decay * P["We"]; g["be"] += dae.sum(0)
        g["Wn"] += X.T @ dan + self.weight_decay * P["Wn"]; g["bn"] += dan.sum(0)
        return g, ga

    # ------------------------------------------------------------------------------------------ inference
    def predict_logit(self, X):
        return self._forward_e(np.asarray(X, float))[1]

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-np.clip(self.predict_logit(X), -30, 30)))

    def evidence(self, X):
        return self._forward_e(np.asarray(X, float))[0]

    def nuisance(self, X):
        return np.tanh(np.asarray(X, float) @ self.P["Wn"] + self.P["bn"])

    def n_params(self) -> int:
        return int(sum(v.size for k, v in self.P.items() if k not in ("B", "c", "Wn", "bn")))  # inference path only


def source_probe(Z_tr, s_tr, y_tr, Z_te, s_te, y_te) -> dict:
    """How much source information remains in a representation? Linear probes, marginal and within-class."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    out = {}
    if len(np.unique(s_tr)) > 1:
        m = LogisticRegression(max_iter=2000).fit(Z_tr, s_tr)
        out["marginal_bacc"] = balanced_accuracy_score(s_te, m.predict(Z_te))
    for c in (0, 1):
        a, b = y_tr == c, y_te == c
        if len(np.unique(s_tr[a])) > 1 and b.sum() > 0:
            m = LogisticRegression(max_iter=2000).fit(Z_tr[a], s_tr[a])
            out[f"within_class{c}_bacc"] = balanced_accuracy_score(s_te[b], m.predict(Z_te[b]))
            out[f"within_class{c}_chance"] = 1 / len(np.unique(s_tr[a]))
    return out
