"""Module 7 - Drift-Aware Controlled Adaptation (DACA) with an explicit safety gate.

Motivation: in our prior URL-level study (ADAPT-PHISH, IEEE Access 2026) evidence-gated adaptation produced a
negative result. DACA is therefore designed so that *rejecting* an adaptation is a first-class, logged outcome.

Drift monitors (source validation vs. target window):
  feature drift      mean PSI over leading SVD components of the text view
  prediction drift   PSI of the fused score + change in alert rate
  prior shift        EM estimate of target prevalence (Saerens et al., 2002) from unlabeled target scores
  calibration drift  ECE on the small labelled target batch vs. ECE on source validation
Strategies:
  none | naive_retrain (callable supplied by the runner) | threshold_only | controlled (Platt a*z+b + threshold) |
  rejected (= controlled proposal refused by the gate -> falls back to none)
Safety gate for 'controlled' (all must hold, otherwise REJECT and log the reason):
  G1  n_labeled_target >= min_labeled
  G2  bootstrap 1-alpha lower bound of the log-loss improvement on held-out target labels > 0
  G3  FPR increase on the locked SOURCE reference set <= max_fpr_increase
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation.metrics import ece_score


def psi(a, b, bins=10):
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    pa = np.histogram(np.clip(a, q[0], q[-1]), q)[0] / len(a) + 1e-6
    pb = np.histogram(np.clip(b, q[0], q[-1]), q)[0] / len(b) + 1e-6
    return float(np.sum((pa - pb) * np.log(pa / pb)))


def em_prior(p_src, prior_src, iters=100):
    """Saerens-Latinne-Decaestecker EM re-estimation of the target positive prior."""
    pi = prior_src
    for _ in range(iters):
        w1 = pi / prior_src; w0 = (1 - pi) / (1 - prior_src)
        post = w1 * p_src / (w1 * p_src + w0 * (1 - p_src))
        new = post.mean()
        if abs(new - pi) < 1e-6:
            break
        pi = new
    return float(pi)


def _sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _ll(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _fpr(y, p, t):
    neg = y == 0
    return float(((p >= t) & neg).sum() / max(1, neg.sum()))


def drift_report(z_val, z_tgt, F_val=None, F_tgt=None, y_val=None, y_adapt=None, z_adapt=None) -> dict:
    r = {"score_psi": psi(z_val, z_tgt),
         "alert_rate_val": float((_sig(z_val) >= 0.5).mean()), "alert_rate_target": float((_sig(z_tgt) >= 0.5).mean())}
    if F_val is not None:
        k = min(10, F_val.shape[1])
        r["feature_psi_mean"] = float(np.mean([psi(F_val[:, j], F_tgt[:, j]) for j in range(k)]))
    if y_val is not None:
        r["prior_val"] = float(np.mean(y_val))
        r["prior_target_em"] = em_prior(_sig(z_tgt), max(1e-3, min(1 - 1e-3, float(np.mean(y_val)))))
        r["ece_val"] = ece_score(y_val, _sig(z_val))
    if y_adapt is not None and len(y_adapt):
        r["ece_target_batch"] = ece_score(y_adapt, _sig(z_adapt))
    return r


def controlled_adaptation(z_adapt, y_adapt, z_src_ref, y_src_ref, cfg_daca: dict, seed: int, log_path=None,
                          tag: str = "") -> dict:
    rng = np.random.RandomState(seed)
    n = len(y_adapt)
    rec = {"tag": tag, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_labeled": int(n)}
    decision, reasons = "ACCEPT", []
    if n < cfg_daca["min_labeled"] or len(np.unique(y_adapt)) < 2:
        decision = "REJECT"; reasons.append(f"G1: n_labeled={n} < {cfg_daca['min_labeled']} or single class")
    params = None
    if decision == "ACCEPT":
        # proposal fitted on half, gate evaluated on the other half (no double dipping)
        idx = rng.permutation(n); a, b = idx[: n // 2], idx[n // 2:]
        lr = LogisticRegression(C=1.0).fit(z_adapt[a, None], y_adapt[a])
        params = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        p_new = _sig(params[0] * z_adapt[b] + params[1]); p_old = _sig(z_adapt[b])
        gain = _ll(y_adapt[b], p_old) - _ll(y_adapt[b], p_new)
        boots = [gain[rng.randint(0, len(gain), len(gain))].mean() for _ in range(cfg_daca["bootstrap"])]
        lb = float(np.quantile(boots, cfg_daca["alpha"]))
        rec["logloss_gain_mean"] = float(gain.mean()); rec["logloss_gain_lower"] = lb
        if lb <= 0:
            decision = "REJECT"; reasons.append(f"G2: lower bound of log-loss gain {lb:.4f} <= 0")
        fpr_old = _fpr(y_src_ref, _sig(z_src_ref), 0.5)
        fpr_new = _fpr(y_src_ref, _sig(params[0] * z_src_ref + params[1]), 0.5)
        rec["source_fpr_old"], rec["source_fpr_new"] = fpr_old, fpr_new
        if fpr_new - fpr_old > cfg_daca["max_fpr_increase"]:
            decision = "REJECT"; reasons.append(f"G3: source FPR +{fpr_new - fpr_old:.4f} > {cfg_daca['max_fpr_increase']}")
    rec.update({"decision": decision, "reasons": reasons, "params": params})
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


def threshold_only(z_adapt, y_adapt):
    """Pick the threshold maximising F1 on the labelled target batch (no safety gate: comparison arm)."""
    best_t, best_f = 0.5, -1
    for t in np.linspace(0.05, 0.95, 37):
        pred = _sig(z_adapt) >= t
        tp = (pred & (y_adapt == 1)).sum(); fp = (pred & (y_adapt == 0)).sum(); fn = (~pred & (y_adapt == 1)).sum()
        f = 2 * tp / max(1, 2 * tp + fp + fn)
        if f > best_f:
            best_f, best_t = f, t
    return float(best_t)
