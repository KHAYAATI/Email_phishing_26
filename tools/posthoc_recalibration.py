"""Post-hoc analyses on stored predictions (no retraining) for limitations L12 and L11.

L12 -- abstention after drift. An operator labels a source-stratified random fraction of the new period, re-estimates
the abstention threshold on it (accept |p-0.5| >= t) and applies it to the other messages. Rules at target risk 1 %:
  * plug-in: loosest threshold whose empirical risk on the labelled fraction is <= 1 %;
  * risk-controlled: loosest of K=20 candidate thresholds whose one-sided Clopper-Pearson upper bound on the selective
    risk is <= 1 % at confidence 1-delta (delta=0.1), Bonferroni-corrected over the K candidates
    (selective guaranteed risk, Geifman & El-Yaniv 2017);
  * per-source risk-controlled: the same rule within each source.
L11 -- error detection: AUROC of uncertainty (0.5-|p-0.5|), novelty, and their combination (logistic model,
2-fold cross-fitted on the new period's labels) for separating misclassified from correct messages.

    python tools/posthoc_recalibration.py --pred predictions_v21 --out results/tables/posthoc
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ALPHA, DELTA, K = 0.01, 0.10, 20
SEEDS = [3407, 777, 1234]
MODELS = ["PACEX2", "PACEX2_ID", "transformer"]


def load(pred, proto, fold, model, seed):
    base = os.path.join(pred, proto, f"{fold}__{model}__s{seed}")
    if os.path.exists(base + ".pkl"):
        return pd.read_pickle(base + ".pkl")
    if os.path.exists(base + ".csv.gz"):
        return pd.read_csv(base + ".csv.gz")
    return None


def pick_threshold(conf, err, method):
    if len(conf) == 0:
        return np.inf
    if method == "plugin":
        order = np.argsort(-conf); cs = conf[order]; k = np.cumsum(err[order]); n = np.arange(1, len(cs) + 1)
        ok = (k / n) <= ALPHA
        return cs[np.where(ok)[0].max()] if ok.any() else np.inf
    best = np.inf
    for q in np.quantile(conf, np.linspace(0, 0.95, K)):
        a = conf >= q; n = a.sum(); k = err[a].sum()
        if n == 0:
            continue
        u = 1.0 if k == n else beta.ppf(1 - DELTA / K, k + 1, n - k)
        if u <= ALPHA:
            best = min(best, q)
    return best


def evaluate(conf, err, src, frac, method, by_source, rng):
    cal = np.zeros(len(conf), bool)
    for s in np.unique(src):
        idx = np.where(src == s)[0]
        cal[rng.choice(idx, max(1, int(round(frac * len(idx)))), replace=False)] = True
    acc = np.zeros(len(conf), bool)
    for g in (np.unique(src) if by_source else [None]):
        gm = (src == g) if g is not None else np.ones(len(conf), bool)
        t = pick_threshold(conf[cal & gm], err[cal & gm], method)
        acc[gm & ~cal] = conf[gm & ~cal] >= t
    a, e = acc[~cal], err[~cal]
    return (e[a].mean() if a.any() else 0.0), a.mean()


def recalibration(pred, reps):
    rows = []
    for setting, proto, fold in [("FUSED", "fused", "modern_all"), ("Legacy training", "within", "ext_modern_all")]:
        for m in MODELS:
            for s in SEEDS:
                df = load(pred, proto, fold, m, s)
                if df is None:
                    continue
                conf = np.abs(df.p.values - 0.5)
                err = ((df.p.values >= .5).astype(int) != df.y.values).astype(int)
                src = df.source.values
                if "abstain" in df:
                    a = ~df.abstain.values.astype(bool)
                    rows.append(dict(setting=setting, model=m, seed=s, method="validation threshold", frac=0.0,
                                     risk=err[a].mean(), coverage=a.mean(), viol=float(err[a].mean() > ALPHA)))
                rows.append(dict(setting=setting, model=m, seed=s, method="no abstention", frac=0.0, risk=err.mean(),
                                 coverage=1.0, viol=float(err.mean() > ALPHA)))
                for frac in (0.05, 0.10, 0.25):
                    for method, bys, name in [("plugin", False, "target, plug-in"), ("sgr", False, "target, risk-controlled"),
                                              ("sgr", True, "target, per-source risk-controlled")]:
                        rng = np.random.RandomState(s)
                        res = np.array([evaluate(conf, err, src, frac, method, bys, rng) for _ in range(reps)])
                        rows.append(dict(setting=setting, model=m, seed=s, method=name, frac=frac,
                                         n_labels=int(round(frac * len(df))), risk=res[:, 0].mean(),
                                         coverage=res[:, 1].mean(), viol=(res[:, 0] > ALPHA).mean()))
    R = pd.DataFrame(rows)
    return R.groupby(["setting", "model", "method", "frac"], sort=False)[["n_labels", "risk", "coverage", "viol"]].mean().reset_index()


def error_detection(pred):
    rows = []
    for proto, folds in [("within", ["within_pooled", "ext_hf_drorrabin", "ext_hf_jmmrcp_ibm", "ext_mendeley_spaphish",
                                     "ext_modern_all"]), ("fused", ["zenodo_locked_test", "modern_all"])]:
        for fold in folds:
            for s in SEEDS:
                df = load(pred, proto, fold, "PACEX2", s)
                if df is None:
                    continue
                err = ((df.p.values >= .5).astype(int) != df.y.values).astype(int)
                if err.sum() < 5:
                    continue
                unc = 0.5 - np.abs(df.p.values - 0.5); nov = df.novelty.values
                X = np.c_[unc, nov]; comb = np.zeros(len(df))
                try:
                    for tr, te in StratifiedKFold(2, shuffle=True, random_state=s).split(X, err):
                        comb[te] = LogisticRegression(class_weight="balanced").fit(X[tr], err[tr]).decision_function(X[te])
                except ValueError:                # too few errors to cross-fit the combination
                    comb[:] = np.nan
                if (err.sum() == 0) or (err.sum() == len(err)):
                    continue
                rows.append(dict(protocol=proto, test=fold, seed=s, n=len(df), errors=int(err.sum()),
                                 auroc_uncertainty=roc_auc_score(err, unc), auroc_novelty=roc_auc_score(err, nov),
                                 auroc_combined=roc_auc_score(err, comb) if np.isfinite(comb).all() else np.nan))
    return pd.DataFrame(rows).groupby(["protocol", "test"], sort=False)[
        ["n", "errors", "auroc_uncertainty", "auroc_novelty", "auroc_combined"]].mean().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_v21")
    ap.add_argument("--out", default="results/tables/posthoc")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recalibration(a.pred, a.reps).to_csv(os.path.join(a.out, "selective_recalibration.csv"), index=False)
    error_detection(a.pred).to_csv(os.path.join(a.out, "error_detection_auroc.csv"))
    print("written:", a.out)


if __name__ == "__main__":
    main()
