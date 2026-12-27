"""Post-hoc diagnostics from stored predictions (no retraining).

* Security-cue view ablation per LOCO corpus; Nigerian_Fraud rows in the locked test.
* LOCO per-corpus diagnostics: F1 of PACE-X v2.1, DistilBERT and their fixed equal-weight average,
  ROC-AUC of each expert score, FPR/FNR of both models.
* Fixed equal-weight average p = (p_PACEX2 + p_transformer) / 2 on every shift protocol (weights set a priori).
* Exact Clopper-Pearson intervals for small test sets, McNemar (exact binomial) on locked-test phishing,
  consensus errors (all twelve models wrong) and a phishing-vs-legitimate view of the locked test.

    python tools/posthoc_diagnostics.py --pred predictions_v21 --out results/tables/posthoc
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.metrics import f1_score, roc_auc_score

SEEDS = [3407, 777, 1234]
MODELS = ["PACEX2", "PACEX2_ID", "PACEX_full", "emb_lr", "gbm", "linsvm", "logreg", "mlp", "mnb", "rf",
          "tfidf_word", "transformer"]
EXPERTS = ["s_nbsvm", "s_lr_char", "s_mnb", "s_svm", "s_cue_gbm", "s_emb"]


def ld(pred, proto, fold, model, seed):
    return pd.read_pickle(os.path.join(pred, proto, f"{fold}__{model}__s{seed}.pkl"))


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def fpr(y, p):
    return float(((p >= .5) & (y == 0)).sum() / max(1, (y == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_v21")
    ap.add_argument("--out", default="results/tables/posthoc")
    a = ap.parse_args()
    P = a.pred
    os.makedirs(a.out, exist_ok=True)

    # LOCO diagnostics (single training seed)
    rows = []
    corpora = sorted({f.split("__")[1] for f in os.listdir(f"{P}/loco") if f.endswith(".pkl")})
    lseeds = sorted({int(f.split("__s")[1].split(".")[0]) for f in os.listdir(f"{P}/loco") if "__PACEX2__" in f})
    LS = 3407 if 3407 in lseeds else lseeds[0]          # pre-registered seed when available (R1), else the seed that was run
    print("LOCO diagnostics: seed", LS)
    for c in corpora:
        x = pd.read_pickle(f"{P}/loco/loco__{c}__PACEX2__s{LS}.pkl")
        t = pd.read_pickle(f"{P}/loco/loco__{c}__transformer__s{LS}.pkl")
        y = x.y.values
        r = {"corpus": c, "n": len(y), "pos": int(y.sum()),
             "PACEX2": f1_score(y, x.p.values >= .5), "DistilBERT": f1_score(y, t.p.values >= .5),
             "mean": f1_score(y, (x.p.values + t.p.values) / 2 >= .5)}
        for e in EXPERTS:
            if e in x:                                # an expert absent from the run is skipped
                r["auc_" + e] = roc_auc_score(y, x[e].values)
        r["auc_PACEX2"] = roc_auc_score(y, x.p.values)
        r["auc_DB"] = roc_auc_score(y, t.p.values)
        r["fpr_P"], r["fpr_D"] = fpr(y, x.p.values), fpr(y, t.p.values)
        r["fnr_P"] = float(((x.p.values < .5) & (y == 1)).sum() / max(1, y.sum()))
        r["fnr_D"] = float(((t.p.values < .5) & (y == 1)).sum() / max(1, y.sum()))
        rows.append(r)
    L = pd.DataFrame(rows).round(4)
    L.to_csv(os.path.join(a.out, "loco_expert_diagnostics.csv"), index=False)

    # Fixed fusion on the other protocols
    rows = []
    for proto in ["temporal", "campaign_holdout", "fused"]:
        if not os.path.isdir(f"{P}/{proto}"):
            print("fixed fusion:", proto, "has no predictions, skipped"); continue
        files = [f for f in os.listdir(f"{P}/{proto}") if f.endswith(".pkl") and "__PACEX2__" in f]
        for fold in sorted({f.split("__")[0] for f in files}):
            for s in sorted({int(f.split("__s")[1].split(".")[0]) for f in files}):
                try:
                    x, t = ld(P, proto, fold, "PACEX2", s), ld(P, proto, fold, "transformer", s)
                except FileNotFoundError:
                    continue
                y = x.y.values; m = (x.p.values + t.p.values) / 2
                rows.append(dict(protocol=proto, test=fold, seed=s,
                                 PACEX2_F1=f1_score(y, x.p.values >= .5), transformer_F1=f1_score(y, t.p.values >= .5),
                                 mean_F1=f1_score(y, m >= .5), PACEX2_FPR=fpr(y, x.p.values),
                                 transformer_FPR=fpr(y, t.p.values), mean_FPR=fpr(y, m)))
    G = pd.DataFrame(rows).groupby(["protocol", "test"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    G = pd.concat([G, pd.DataFrame([
        dict(protocol="loco", test="mean over corpora", PACEX2_F1=L.PACEX2.mean(), transformer_F1=L.DistilBERT.mean(),
             mean_F1=L["mean"].mean()),
        dict(protocol="loco", test="worst corpus", PACEX2_F1=L.PACEX2.min(), transformer_F1=L.DistilBERT.min(),
             mean_F1=L["mean"].min())])])
    G.round(4).to_csv(os.path.join(a.out, "fixed_fusion_pacex_distilbert.csv"), index=False)

    # Small test sets, consensus errors, phishing vs legitimate
    out = []
    for s in SEEDS:
        try:
            x, t = ld(P, "within", "ext_hf_jmmrcp_ibm", "PACEX2", s), ld(P, "within", "ext_hf_jmmrcp_ibm", "transformer", s)
            l = x.y.values == 0; fx, ft = (x.p.values >= .5)[l], (t.p.values >= .5)[l]
            lo, hi = cp(int(fx.sum()), int(l.sum()))
            out.append(dict(analysis="ibm_fpr", seed=s, n=int(l.sum()), k=int(fx.sum()), lo=lo, hi=hi,
                            other_k=int(ft.sum()), disc_pacex_only=int((fx & ~ft).sum()), disc_db_only=int((~fx & ft).sum())))
        except FileNotFoundError:
            print("phishing-IBM test set absent for seed", s, "(skipped)")
        x, t = ld(P, "within", "within_pooled", "PACEX2", s), ld(P, "within", "within_pooled", "transformer", s)
        ph = (x.semantic_class == "phishing").values
        cx = ((x.p.values >= .5).astype(int) == x.y.values)[ph]; ct = ((t.p.values >= .5).astype(int) == t.y.values)[ph]
        b01, b10 = int((cx & ~ct).sum()), int((~cx & ct).sum()); lo, hi = cp(int(cx.sum()), int(ph.sum()))
        out.append(dict(analysis="locked_phishing_recall", seed=s, n=int(ph.sum()), k=int(cx.sum()), lo=lo, hi=hi,
                        other_k=int(ct.sum()), disc_pacex_only=b01, disc_db_only=b10,
                        p_mcnemar=binomtest(b01, b01 + b10, .5).pvalue if b01 + b10 else np.nan))
        ds = [ld(P, "within", "within_pooled", m, s) for m in MODELS]
        w = np.all([(d.p.values >= .5).astype(int) != d.y.values for d in ds], axis=0)
        out.append(dict(analysis="consensus_errors_all12", seed=s, n=len(w), k=int(w.sum()),
                        phishing=int((ds[0].semantic_class.values[w] == "phishing").sum())))
        for m in ["PACEX2", "PACEX2_ID", "transformer", "linsvm", "logreg", "mnb"]:
            d = ld(P, "within", "within_pooled", m, s); k = d.semantic_class.isin(["phishing", "legitimate"]).values
            yy, pp = d.y.values[k], d.p.values[k]
            out.append(dict(analysis="phishing_vs_legitimate", model=m, seed=s, n=int(k.sum()), k=int(yy.sum()),
                            f1=f1_score(yy, pp >= .5), fpr=fpr(yy, pp), roc_auc=roc_auc_score(yy, pp)))

    # Security-cue view: full model vs. ablation without SCV, per LOCO corpus (seed 42)
    rows = []
    for c in corpora:
        x = pd.read_pickle(f"{P}/loco/loco__{c}__PACEX2__s{LS}.pkl")
        w = pd.read_pickle(f"{P}/loco/loco__{c}__PACEX2_wo_SCV__s{LS}.pkl")
        y = x.y.values; L = y == 0
        rows.append(dict(corpus=c, F1_full=f1_score(y, x.p.values >= .5), F1_woSCV=f1_score(y, w.p.values >= .5),
                         FPR_full=fpr(y, x.p.values), FPR_woSCV=fpr(y, w.p.values),
                         FNR_full=float(((x.p.values < .5) & ~L).sum() / max(1, (~L).sum())),
                         FNR_woSCV=float(((w.p.values < .5) & ~L).sum() / max(1, (~L).sum())),
                         AUC_cue=roc_auc_score(y, x.s_cue_gbm.values),
                         cue_legit_pos=float((x.s_cue_gbm.values[L] > 0).mean()) if L.any() else np.nan))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(a.out, "scv_loco_diagnostics.csv"), index=False)

    # Nigerian_Fraud rows in the locked test (checksum anomaly, R7)
    for m in ["PACEX2", "PACEX2_ID", "transformer", "linsvm"]:
        for s in SEEDS:
            d = ld(P, "within", "within_pooled", m, s); k = (d.source != "Nigerian_Fraud").values
            out.append(dict(analysis="locked_f1_without_nigerian_fraud", model=m, seed=s, n=int((~k).sum()),
                            f1=f1_score(d.y.values, d.p.values >= .5), f1_wo=f1_score(d.y.values[k], d.p.values[k] >= .5)))
    pd.DataFrame(out).round(4).to_csv(os.path.join(a.out, "small_sets_label_noise_strict.csv"), index=False)
    print("written:", a.out)


if __name__ == "__main__":
    main()
