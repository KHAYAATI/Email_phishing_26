"""Post-hoc tables added for the major revision (R1). Stored predictions only, no retraining.

They complement the statistical analysis of the corrected run:

  test_composition_by_class.csv    class make-up of every test set (how much of the positive class is spam, phishing,
                                   advance-fee fraud) - shows what a pooled F1 actually measures
  per_threat_class_metrics.csv     one-threat-versus-legitimate view of every test set that holds the class: ROC-AUC,
                                   PR-AUC, recall / FPR / F1 at the pooled 0.5 threshold, recall at FPR = 1 % and 0.1 %
                                   (operating points fixed a priori, not tuned), and macro recall over threat classes
  fused_fpr_by_source.csv          false positives on legitimate mail per modern source, with exact 95 % intervals
  selective_coverage_by_source.csv who is actually decided automatically by each abstention rule: coverage and
                                   selective risk per source and per class, share of the accepted messages that
                                   come from each source, coverage on malicious messages
  determinism_check.csv            the same message must get the same score in every test set that contains it
  greco_by_authorship.csv          Kaggle human/LLM corpus by authorship (human / LLM) and class

    python tools/posthoc_revision_r1.py --pred predictions_r1 --out results/tables/posthoc
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SEEDS = [3407, 777, 1234]
MAIN = ["PACEX2", "PACEX2_ID", "PACEX_full", "transformer", "emb_lr", "linsvm", "logreg", "mlp", "gbm", "tfidf_word", "rf", "mnb"]
THREATS = ["phishing", "advance_fee_fraud", "spam"]
ALPHA, DELTA, K = 0.01, 0.10, 20          # same constants as tools/posthoc_recalibration.py


# ------------------------------------------------------------------------------------------------ helpers
def load(pred, proto, fold, model, seed):
    base = Path(pred) / proto / f"{fold}__{model}__s{seed}"
    for ext, rd in ((".pkl", pd.read_pickle), (".csv.gz", pd.read_csv)):
        f = base.with_name(base.name + ext)
        if f.exists():
            return rd(f)
    return None


def index(pred) -> pd.DataFrame:
    """One row per stored prediction file: protocol, fold, model, seed."""
    rows = []
    for proto in sorted(p.name for p in Path(pred).iterdir() if p.is_dir()):
        for f in sorted((Path(pred) / proto).iterdir()):
            n = f.name
            if not (n.endswith(".pkl") or n.endswith(".csv.gz")):
                continue
            stem = n[:-4] if n.endswith(".pkl") else n[:-7]
            try:
                rest, seed = stem.rsplit("__s", 1)
                fold, model = rest.rsplit("__", 1)
                rows.append({"protocol": proto, "fold": fold, "model": model, "seed": int(seed)})
            except ValueError:
                continue
    return pd.DataFrame(rows, columns=["protocol", "fold", "model", "seed"]).drop_duplicates()


def cp(k, n, a=0.05):
    if n == 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def tpr_at_fpr(y, p, target):
    """Recall at the threshold that lets through at most `target` of the legitimate messages of this test set.
    The operating point (the FPR level) is fixed a priori; it is a property of the ranking, not a tuned threshold."""
    neg, pos = np.sort(p[y == 0]), p[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    k = int(np.floor(target * len(neg)))                 # number of legitimate messages allowed above the threshold
    thr = neg[len(neg) - k - 1] if k < len(neg) else -np.inf
    return float((pos > thr).mean())


# ------------------------------------------------------------------------------------------------ A. composition
def composition(pred, idx):
    rows = []
    one = idx.sort_values("model").drop_duplicates(["protocol", "fold", "seed"])
    for r in one.itertuples():
        d = load(pred, r.protocol, r.fold, r.model, r.seed)
        if d is None or "semantic_class" not in d:
            continue
        n_pos = int((d.y == 1).sum())
        row = {"protocol": r.protocol, "test_set": r.fold, "seed": r.seed, "n": len(d), "n_legitimate": int((d.y == 0).sum()),
               "n_malicious": n_pos}
        for c in THREATS:
            k = int(((d.semantic_class == c) & (d.y == 1)).sum())
            row[f"n_{c}"] = k
            row[f"share_of_malicious_{c}"] = k / n_pos if n_pos else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.groupby(["protocol", "test_set"], sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    return out


# ------------------------------------------------------------------------------------------------ B. per threat class
def per_threat(pred, idx):
    rows = []
    for r in idx[idx.model.isin(MAIN)].itertuples():
        d = load(pred, r.protocol, r.fold, r.model, r.seed)
        if d is None or "semantic_class" not in d:
            continue
        y, p, sc = d.y.values, d.p.values, d.semantic_class.values
        leg = y == 0
        if leg.sum() < 20:
            continue
        rec = {}
        for c in THREATS:
            m = (sc == c) & (y == 1)
            if m.sum() < 20:
                continue
            k = m | leg
            yy, pp = y[k], p[k]
            rec[c] = float((pp[yy == 1] >= 0.5).mean())
            rows.append({"protocol": r.protocol, "test_set": r.fold, "model": r.model, "seed": r.seed, "threat_class": c,
                         "n_threat": int(m.sum()), "n_legitimate": int(leg.sum()), "base_rate": float(m.sum() / k.sum()),
                         "roc_auc": roc_auc_score(yy, pp), "pr_auc": average_precision_score(yy, pp),
                         "recall_at_0.5": rec[c], "fpr_at_0.5": float((pp[yy == 0] >= 0.5).mean()),
                         "f1_at_0.5": f1_score(yy, pp >= 0.5, zero_division=0),
                         "recall_at_fpr_1pct": tpr_at_fpr(yy, pp, 0.01), "recall_at_fpr_0.1pct": tpr_at_fpr(yy, pp, 0.001)})
        if len(rec) >= 2:
            rows.append({"protocol": r.protocol, "test_set": r.fold, "model": r.model, "seed": r.seed,
                         "threat_class": "MACRO over " + "+".join(sorted(rec)), "n_legitimate": int(leg.sum()),
                         "recall_at_0.5": float(np.mean(list(rec.values()))), "fpr_at_0.5": float((p[leg] >= 0.5).mean())})
    out = pd.DataFrame(rows)
    if not len(out):
        return out, out
    # LOCO-style protocols: one row per held-out corpus is kept (fold = test_set); other protocols average over seeds
    mean = out.groupby(["protocol", "test_set", "threat_class", "model"], sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    return out, mean


# ------------------------------------------------------------------------------------------------ C. FPR by source
def fpr_by_source(pred, idx):
    rows = []
    sel = idx[(idx.protocol == "fused") & (idx.fold == "modern_all") & idx.model.isin(MAIN)]
    for r in sel.itertuples():
        d = load(pred, r.protocol, r.fold, r.model, r.seed)
        if d is None:
            continue
        for src, g in list(d.groupby("source")) + [("ALL modern sources", d)]:
            leg = g[g.y == 0]; pos = g[g.y == 1]
            fp = int((leg.p >= 0.5).sum()); lo, hi = cp(fp, len(leg))
            rows.append({"model": r.model, "seed": r.seed, "source": src, "n_legitimate": len(leg), "false_positives": fp,
                         "fpr": fp / len(leg) if len(leg) else np.nan, "fpr_lo95": lo, "fpr_hi95": hi,
                         "n_malicious": len(pos), "recall": float((pos.p >= 0.5).mean()) if len(pos) else np.nan})
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    pooled = out.groupby(["model", "source"], sort=False)[["n_legitimate", "false_positives", "n_malicious"]].sum().reset_index()
    ci = [cp(int(k), int(n)) for k, n in zip(pooled.false_positives, pooled.n_legitimate)]
    pooled["seed"] = "pooled"; pooled["fpr"] = pooled.false_positives / pooled.n_legitimate.replace(0, np.nan)
    pooled["fpr_lo95"] = [c[0] for c in ci]; pooled["fpr_hi95"] = [c[1] for c in ci]
    return pd.concat([out, pooled], ignore_index=True)


# ------------------------------------------------------------------------------------------------ D. selective, by source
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


def accept_mask(conf, err, src, frac, method, by_source, rng):
    """Same procedure as tools/posthoc_recalibration.evaluate, but returns WHICH held-out messages are accepted."""
    cal = np.zeros(len(conf), bool)
    for s in np.unique(src):
        ix = np.where(src == s)[0]
        cal[rng.choice(ix, max(1, int(round(frac * len(ix)))), replace=False)] = True
    acc = np.zeros(len(conf), bool)
    for g in (np.unique(src) if by_source else [None]):
        gm = (src == g) if g is not None else np.ones(len(conf), bool)
        t = pick_threshold(conf[cal & gm], err[cal & gm], method)
        acc[gm & ~cal] = conf[gm & ~cal] >= t
    return acc, ~cal


def selective_by_source(pred, reps):
    rules = [("validation threshold", None, None, False), ("target, plug-in", 0.10, "plugin", False),
             ("target, risk-controlled", 0.25, "sgr", False), ("target, per-source risk-controlled", 0.05, "sgr", True),
             ("target, per-source risk-controlled", 0.25, "sgr", True)]
    rows = []
    for setting, proto, fold in [("FUSED", "fused", "modern_all"), ("Legacy training", "within", "ext_modern_all")]:
        for m in ["PACEX2", "PACEX2_ID", "transformer"]:
            for s in SEEDS:
                d = load(pred, proto, fold, m, s)
                if d is None:
                    continue
                y = d.y.values; conf = np.abs(d.p.values - 0.5)
                err = ((d.p.values >= 0.5).astype(int) != y).astype(int); src = d.source.values.astype(str)
                single = {u for u in np.unique(src) if len(np.unique(y[src == u])) == 1}
                for name, frac, method, bys in rules:
                    if method is None:
                        if "abstain" not in d:
                            continue
                        draws = [(~d.abstain.values.astype(bool), np.ones(len(d), bool))]
                    else:
                        rng = np.random.RandomState(s)
                        draws = [accept_mask(conf, err, src, frac, method, bys, rng) for _ in range(reps)]
                    groups = [(u, src == u) for u in np.unique(src)] + [
                        ("ALL sources", np.ones(len(d), bool)), ("CLASS malicious", y == 1), ("CLASS legitimate", y == 0),
                        ("ALL without single-class sources", ~np.isin(src, list(single)))]
                    for gname, gm in groups:
                        cov, risk, share = [], [], []
                        for acc, ev in draws:
                            k = gm & ev
                            if not k.any():
                                continue
                            a = acc & k
                            cov.append(a.sum() / k.sum())
                            risk.append(err[a].mean() if a.any() else np.nan)
                            share.append(a.sum() / max(1, (acc & ev).sum()))
                        rows.append({"setting": setting, "model": m, "seed": s, "rule": name, "label_fraction": frac or 0.0,
                                     "group": gname, "n": int(gm.sum()), "single_class_source": gname in single,
                                     "coverage": float(np.mean(cov)) if cov else np.nan,
                                     "selective_risk": float(np.nanmean(risk)) if np.isfinite(risk).any() else np.nan,
                                     "share_of_accepted": float(np.mean(share)) if share else np.nan})
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    return out.groupby(["setting", "model", "rule", "label_fraction", "group"], sort=False).agg(
        n=("n", "mean"), single_class_source=("single_class_source", "max"), coverage=("coverage", "mean"),
        selective_risk=("selective_risk", "mean"), share_of_accepted=("share_of_accepted", "mean")).reset_index()


# ------------------------------------------------------------------------------------------------ E. determinism
def determinism(pred, idx):
    rows = []
    fu = idx[idx.protocol.isin(["fused", "within"])]
    for (proto, model, seed), g in fu.groupby(["protocol", "model", "seed"]):
        ref_name = "modern_all" if proto == "fused" else "ext_modern_all"
        if ref_name not in set(g.fold):
            continue
        ref = load(pred, proto, ref_name, model, seed)
        if ref is None or "uid" not in ref:
            rows.append({"protocol": proto, "model": model, "seed": seed, "compared_with": "(no uid column: run predates R1)"})
            continue
        ref = ref.drop_duplicates("uid").set_index("uid")
        for fold in sorted(set(g.fold) - {ref_name}):
            if not (fold.startswith("modern_") or fold.startswith("ext_")):
                continue
            o = load(pred, proto, fold, model, seed)
            if o is None or "uid" not in o:
                continue
            o = o.drop_duplicates("uid").set_index("uid")
            common = ref.index.intersection(o.index)
            if not len(common):
                continue
            dp = np.abs(ref.loc[common, "p"].values - o.loc[common, "p"].values)
            rows.append({"protocol": proto, "model": model, "seed": seed, "compared_with": fold, "n_common": len(common),
                         "max_abs_dp": float(dp.max()), "n_dp_above_1e-6": int((dp > 1e-6).sum()),
                         "n_decision_flips": int(((ref.loc[common, "p"].values >= 0.5) != (o.loc[common, "p"].values >= 0.5)).sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ F. authorship
def authorship(pred, idx):
    rows = []
    sel = idx[idx.fold.isin(["modern_all", "ext_modern_all"]) & idx.model.isin(MAIN)]
    for r in sel.itertuples():
        d = load(pred, r.protocol, r.fold, r.model, r.seed)
        if d is None or "origin" not in d:
            continue
        k = d[d.source.astype(str).str.contains("greco")]
        for (o, y), g in k.assign(origin=k.origin.fillna("n/a")).groupby(["origin", "y"]):
            flagged = int((g.p >= 0.5).sum()); lo, hi = cp(flagged, len(g))
            rows.append({"protocol": r.protocol, "test_set": r.fold, "model": r.model, "seed": r.seed, "authorship": o,
                         "class": "phishing" if y == 1 else "legitimate", "n": len(g), "flagged_malicious": flagged,
                         "rate_flagged": flagged / len(g), "lo95": lo, "hi95": hi,
                         "meaning": "recall" if y == 1 else "false-positive rate"})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.groupby(["protocol", "test_set", "model", "authorship", "class", "meaning"], sort=False)[
            ["n", "flagged_malicious", "rate_flagged"]].mean().reset_index()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_r1")
    ap.add_argument("--out", default="results/tables/posthoc")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = index(a.pred)
    print(f"{len(idx)} prediction files in {a.pred}")
    composition(a.pred, idx).round(4).to_csv(os.path.join(a.out, "test_composition_by_class.csv"), index=False)
    per_seed, mean = per_threat(a.pred, idx)
    per_seed.round(4).to_csv(os.path.join(a.out, "per_threat_class_metrics_per_seed.csv"), index=False)
    mean.round(4).to_csv(os.path.join(a.out, "per_threat_class_metrics.csv"), index=False)
    fpr_by_source(a.pred, idx).round(5).to_csv(os.path.join(a.out, "fused_fpr_by_source.csv"), index=False)
    selective_by_source(a.pred, a.reps).round(4).to_csv(os.path.join(a.out, "selective_coverage_by_source.csv"), index=False)
    det = determinism(a.pred, idx); det.to_csv(os.path.join(a.out, "determinism_check.csv"), index=False)
    authorship(a.pred, idx).round(4).to_csv(os.path.join(a.out, "greco_by_authorship.csv"), index=False)
    if len(det) and "n_decision_flips" in det and det.n_decision_flips.fillna(0).sum() > 0:
        print("WARNING: the same message received different decisions in different test sets "
              f"({int(det.n_decision_flips.fillna(0).sum())} flips) - see determinism_check.csv")
    else:
        print("determinism check: no decision flip between test sets" if len(det) else "determinism check: nothing to compare")
    print("written:", a.out)


if __name__ == "__main__":
    main()
