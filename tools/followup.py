"""Follow-up checks F1-F5 (rules in configs/extension_r2_plan.yaml, written before the run), seeds, precision check and
unseen phishing with other corpora of legitimate mail. Exploratory: the verdicts of H1-H4 (tag r1) are not changed.

    python tools/followup.py --pred predictions_r2,predictions_r1 --work data/processed/fast --out results_r2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import analyze_ext as X  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

AVG = "average"


class Store(X.Store):
    """Adds the equal-weight average of PACE-X v2.1 and DistilBERT as a model."""

    def get(self, p, f, m, s):
        if m != AVG: return super().get(p, f, m, s)
        a, b = super().get(p, f, "PACEX2", s), super().get(p, f, "transformer", s)
        if a is None or b is None: return None
        assert (a.uid.values == b.uid.values).all(); a = a.copy(); a["p"] = (a.p.values + b.p.values) / 2; return a


def verdict(ok): return "not computed" if ok is None else "met" if ok else "not met"


def drift(work: Path, ref_uid: set, draws=20, n=200):
    """AUROC of a classifier that separates 200 messages of a source from 200 reference messages, folds by campaign or thread."""
    row = pd.read_pickle(work / "all_meta.pkl"); E = np.load(work / "emb.npy", mmap_mode="r"); xm = pd.read_pickle(work / "ext_meta.pkl"); XE = np.load(work / "emb_ext.npy", mmap_mode="r")
    r = np.where(row.uid.astype(str).isin(ref_uid).values)[0]; rg = row.campaign_id.astype(str).values
    if len(r) < 2 * n: return pd.DataFrame()
    def auc(A, ga, B, gb, seed):
        Z = np.vstack([A, B]); y = np.r_[np.zeros(len(A)), np.ones(len(B))]; g = np.r_[ga, gb]; p = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Z, y, g): p[b] = LogisticRegression(C=10.0, max_iter=1000).fit(Z[a], y[a]).decision_function(Z[b])
        return roc_auc_score(y, p)
    fam = pd.factorize(rg[r])[0]; out = []
    for name, idx in [("reference, two halves", None)] + [(s, np.where(xm.source.values == s)[0]) for s in sorted(xm.source.unique())]:
        v = []
        for d in range(draws):
            q = np.random.RandomState(d)
            if idx is None:
                side = q.rand(fam.max() + 1)[fam] < .5; a, b = q.choice(r[side], n, False), q.choice(r[~side], n, False); v.append(auc(E[np.sort(a)], rg[np.sort(a)], E[np.sort(b)], rg[np.sort(b)], d))
            else:
                k = min(n, len(idx)); a, b = np.sort(q.choice(r, k, False)), np.sort(q.choice(idx, k, False)); gb = ("x" + xm.group.astype(str)).values[b] if "group" in xm else b.astype(str); gb = np.where(gb == "xNone", b.astype(str), gb); gb = np.where(gb == "xnan", b.astype(str), gb)
                v.append(auc(E[a], rg[a], XE[b], gb, d))
        out.append({"set": name, "messages_per_side": n if idx is None else min(n, len(idx)), "auroc_mean": np.mean(v), "auroc_p05": np.percentile(v, 5), "auroc_p95": np.percentile(v, 95)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", default="predictions_r2,predictions_r1"); ap.add_argument("--map", default="results_r2/tables/message_clusters.csv.gz")
    ap.add_argument("--work", default="data/processed/fast"); ap.add_argument("--out", default="results_r2"); ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
    st = Store(a.pred.split(",")); T = Path(a.out, "tables"); T.mkdir(parents=True, exist_ok=True); cm = pd.read_csv(a.map, dtype=str); cmap = pd.Series(cm.cluster.values, index=cm.uid.values)
    L = ["# Follow-up checks (exploratory, tag r2)", "", "Rules: `configs/extension_r2_plan.yaml`, written before the run. The verdicts of H1-H4 come from r1 and do not change.", ""]; V = []
    # ---- F1
    seeds = [s for s in (101, 2027) if st.frames("within", AVG, s)]; t = X.comparisons(st, cmap, [({"check": "F1", "A": AVG, "B": b}, "within", AVG, b, s, "F1") for b in ("transformer", "PACEX2") for s in seeds], a.B); ok = None
    if len(seeds) == 2: q = t[t.B == "transformer"]; ok = bool(((q.delta > 0) & (q.cluster_lo > 0)).all())
    if len(t): t.to_csv(T / "followup_F1.csv", index=False); L += ["## F1. Average of PACE-X v2.1 and DistilBERT, grouped split, new seeds", "", X.md(t[["A", "B", "seed", "delta", "cluster_lo", "cluster_hi"]]), ""]
    V.append(("F1", "average of the two models above DistilBERT, grouped split", ok))
    # ---- F2
    rows = []
    for s in (3407, 777, 1234):
        for m in ("PACEX2", "transformer", AVG):
            d = st.frames("loco", m, s)
            if d: v = [X.f1p(x) for x in d]; rows.append({"seed": s, "model": m, "loco_mean": np.mean(v), "loco_worst": np.min(v), "worst_corpus": st.loco[int(np.argmin(v))].split("__")[-1]})
    t = pd.DataFrame(rows); ok = None
    if len(t):
        t.to_csv(T / "followup_F2.csv", index=False); L += ["## F2. Worst held-out corpus (seed 3407 is that of r1 and does not enter the rule)", "", X.md(t), ""]; w = t.pivot(index="seed", columns="model", values="loco_worst")
        if {777, 1234} <= set(w.dropna().index): z = w.loc[[777, 1234]]; ok = bool(((z[AVG] > z["transformer"]) & (z[AVG] > z["PACEX2"])).all())
    V.append(("F2", "average of the two models best on the worst LOCO corpus", ok))
    # ---- F3
    rows = []
    for m in ["PACEX2"] + [f"{b}{c}" for b in ("linsvm", "logreg", "tfidf_word", "mnb") for c in ("", "_cbr")]:
        for s in (3407, 777, 1234):
            d = st.get("fused", "modern_all", m, s)
            if d is not None: rows.append({"model": m, "seed": s, "fpr_all": X.fprp(d), "fpr_without_spaphish": X.fprp(d[d.source != "mendeley_spaphish"]), "f1_all": X.f1p(d)})
    t = pd.DataFrame(rows); ok = None
    if len(t):
        g = t.groupby("model")[["fpr_all", "fpr_without_spaphish", "f1_all"]].mean().assign(seeds=t.groupby("model").seed.nunique()).reset_index(); g.to_csv(T / "followup_F3.csv", index=False)
        L += ["## F3. False positives on modern legitimate mail, linear models with the same weights (mean over seeds)", "", X.md(g), ""]; z = g.set_index("model"); lin = ["linsvm_cbr", "logreg_cbr", "tfidf_word_cbr"]
        if set(lin + ["PACEX2"]) <= set(z.index) and (z.loc[lin + ["PACEX2"], "seeds"] == 3).all(): ok = bool((z.loc["PACEX2", ["fpr_all", "fpr_without_spaphish"]] < z.loc[lin, ["fpr_all", "fpr_without_spaphish"]].min()).all())
    V.append(("F3", "PACE-X v2.1 below every reweighted linear model on modern FPR", ok))
    # ---- F4
    ref = st.get("within", "within_pooled", "PACEX2", 3407); t = drift(Path(a.work), set(ref.uid.astype(str))) if ref is not None and (Path(a.work) / "all_meta.pkl").exists() else pd.DataFrame(); ok = None
    if len(t): t.to_csv(T / "followup_F4.csv", index=False); z = t.iloc[1:]; ok = bool((z.auroc_mean > .70).all() and t.auroc_p95.iloc[0] < .70); L += ["## F4. Detection of a shift from a batch of messages", "", X.md(t), "", "The test detects that a source is new, not that the classifier is wrong on it.", ""]
    V.append(("F4", "batch test detects every external set, not two halves of the reference", ok))
    # ---- F5
    t = X.comparisons(st, cmap, [({"A": "PACEX2", "B": "G_both_static"}, p, "PACEX2", "G_both_static", s, "F1") for p in ("loco", "temporal", "campaign_holdout", "within", "fused") for s in (3407, 777, 1234)], a.B); ok = None
    if len(t):
        t.to_csv(T / "followup_F5.csv", index=False); L += ["## F5. Novelty-conditioned gate minus static gate (same experts, weights and regimes)", "", X.md(t[["protocol", "seed", "delta", "cluster_lo", "cluster_hi"]]), ""]; q = t[t.protocol == "loco"]
        if q.seed.nunique() == 3: ok = bool((q.delta > 0).all() and (q.cluster_lo > 0).sum() >= 2)
    V.append(("F5", "novelty term improves LOCO mean F1", ok))
    # ---- three seeds for the shift protocols
    t = X.comparisons(st, cmap, [({"comparator": m}, p, "PACEX2", m, s, "F1") for p in ("loco", "temporal", "campaign_holdout") for m in ("transformer", "linsvm", "logreg", "mnb", "PACEX2_ID", AVG) for s in st.seeds(p, "PACEX2") if st.frames(p, m, s)], a.B)
    if len(t):
        t.to_csv(T / "shift_by_seed.csv", index=False); g = t.groupby(["protocol", "comparator"]).agg(seeds=("seed", "size"), mean=("delta", "mean"), sd=("delta", "std"), lowest=("delta", "min"), highest=("delta", "max"), intervals_above_0=("cluster_lo", lambda v: int((v > 0).sum())), intervals_below_0=("cluster_hi", lambda v: int((v < 0).sum()))).reset_index()
        g.to_csv(T / "shift_over_seeds.csv", index=False); L += ["## Shift protocols over training seeds: F1 of PACE-X v2.1 minus comparator", "", X.md(g), ""]
    # ---- mixed precision
    a_, b_ = st.get("temporal", "temporal", "transformer_amp", 3407), st.get("temporal", "temporal", "transformer", 3407)
    if a_ is not None and b_ is not None:
        t = pd.DataFrame([{"f1_mixed_precision": X.f1p(a_), "f1_full_precision_r1": X.f1p(b_), "decisions_changed": int(((a_.p >= .5).values != (b_.p >= .5).values).sum()), "messages": len(a_)}]); t.to_csv(T / "mixed_precision_check.csv", index=False)
        L += ["## DistilBERT in mixed precision against r1 (temporal split, seed 3407)", "", X.md(t), ""]
    # ---- unseen phishing corpus, every corpus of legitimate mail
    rows = []
    for (p, f, m, s) in st.idx:
        if s == 3407 and ((p == "loto_pairs") or (p == "loto" and f.endswith("Nazario"))) and m in ("PACEX2", "linsvm", "linsvm_cbr", "logreg", "logreg_cbr", "mnb", "transformer"):
            d = st.get(p, f, m, s); y, q = d.y.values, d.p.values; rows.append({"legitimate_mail_from": f.split("__")[-1] if p == "loto_pairs" else "SpamAssasin (r1 pairing)", "model": m, "roc_auc": roc_auc_score(y, q), "pr_auc": average_precision_score(y, q), "recall_fpr1": X.recall_at(y, q, .01), "recall_at_0.5": float((q[y == 1] >= .5).mean()), "fpr_at_0.5": X.fprp(d)})
    if rows: t = pd.DataFrame(rows).sort_values(["legitimate_mail_from", "model"]); t.to_csv(T / "unseen_phishing_by_pairing.csv", index=False); L += ["## Unseen phishing corpus (Nazario) with each corpus of legitimate mail", "", X.md(t), ""]
    v = pd.DataFrame([{"check": c, "statement": s, "outcome": verdict(o)} for c, s, o in V]); v.to_csv(T / "followup_outcomes.csv", index=False); L[4:4] = ["## Outcomes", "", X.md(v), ""]
    Path(a.out, "FOLLOWUP.md").write_text("\n".join(L), encoding="utf-8"); print(v.to_string(index=False)); print("written", Path(a.out, "FOLLOWUP.md"))


if __name__ == "__main__":
    main()
