"""Summarises the v2.1 confirmatory run: tables (CSV + LaTeX), pre-registered hypothesis verdicts, novelty AUROC.

    python tools/analyze_v21.py [--tag v21] [--B 2000]
Outputs
  results/tables/v21_main.csv, v21_external.csv, v21_fused.csv, v21_loco.csv, v21_shift.csv, v21_ablation.csv,
  v21_novelty_auroc.csv, v21_hypotheses.csv  and  manuscript/sections/generated/v21_table_*.tex
The verdicts in v21_hypotheses.csv are computed, never written by hand: the paper text must quote them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
G = ROOT / "manuscript" / "sections" / "generated"
NAME = {"PACEX2": "PACE-X v2.1", "PACEX2_ID": "PACE-X v2.1-ID", "PACEX_full": "PACE-X v1", "transformer": "DistilBERT (fine-tuned)",
        "emb_lr": "MiniLM emb. + LR", "linsvm": "Linear SVM", "logreg": "Logistic regression", "mlp": "MLP", "gbm": "LightGBM",
        "tfidf_word": "TF-IDF word LR", "rf": "Random forest", "mnb": "Multinomial NB"}
ABL = {"PACEX2": "full", "PACEX2_plus_CAP": "+ corpus-artefact pruning", "PACEX2_wo_CBR": "w/o corpus-balanced weights",
       "PACEX2_wo_SCV": "w/o security-cue expert", "PACEX2_wo_EMB": "w/o embedding expert", "PACEX2_loco_stack": "LOCO-only gate",
       "PACEX2_random_stack": "random-OOF gate", "PACEX2_novelty_maha": "Mahalanobis novelty", "PACEX2_mean_fusion": "mean fusion"}
LINEAR = ["linsvm", "logreg", "tfidf_word"]          # the "linear baselines" of H3 (stated in the paper)
MODERN_SOURCES = ["PhishingPot", "ApacheLists", "mendeley_spaphish", "PhishFuzzer_human", "PhishFuzzer_LLM",
                  "kaggle_greco_human_llm"]     # the modern sources of the pre-registration (FUSED split rules)
COLS = ["f1", "roc_auc", "pr_auc", "recall", "fpr", "ece"]


def tex(df, caption, label, fmt="{:.4f}"):
    cols = list(df.columns)
    head = " & ".join(["Model"] + [c.replace("_", " ") for c in cols]) + r" \\"
    body = []
    for i, r in df.iterrows():
        body.append(" & ".join([str(i).replace("_", r"\_")] + [("--" if pd.isna(v) else (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)).replace("_", r"\_")) for v in r.values]) + r" \\")
    return ("\\begin{table*}[!t]\\centering\\caption{" + caption + "}\\label{" + label + "}\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule\n" + head + "\n\\midrule\n" + "\n".join(body) +
            "\n\\bottomrule\\end{tabular}}\n\\end{table*}\n")


TAG = "v21"


def out(name, df, caption):
    df.to_csv(T / f"{TAG}_{name}.csv")
    G.mkdir(parents=True, exist_ok=True)
    (G / f"{TAG}_table_{name}.tex").write_text(tex(df, caption, f"tab:{TAG}{name}"))


def ms(g, c):
    return f"{g[c].mean():.4f} $\\pm$ {g[c].std(ddof=0):.4f}" if g[c].notna().any() else "--"


def preds(pred, protocol, fold, model, seed):
    f = pred / protocol / f"{fold}__{model}__s{seed}.pkl"
    return pd.read_pickle(f) if f.exists() else None


def boot_diff(y, pa, pb, metric, B, rng):
    """Paired bootstrap of metric(a) - metric(b); returns (delta, one-sided p for delta <= 0)."""
    def m(yy, pp):
        return f1_score(yy, pp >= 0.5, zero_division=0) if metric == "f1" else np.mean(pp[yy == 0] >= 0.5)
    d0 = m(y, pa) - m(y, pb)
    n = len(y); ds = np.empty(B)
    for b in range(B):
        i = rng.randint(0, n, n)
        ds[b] = m(y[i], pa[i]) - m(y[i], pb[i])
    return d0, ds


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v21")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    global TAG, G
    TAG = a.tag
    if TAG != "v21":                       # quick / test runs never write into the manuscript
        G = T / f"{TAG}_latex"
    pred = ROOT / f"predictions_{a.tag}"
    R = pd.read_csv(T / f"{a.tag}_results.csv").drop_duplicates(["protocol", "fold", "model", "seed"], keep="last")
    # Single-seed shift protocols: the pre-registered seed (3407) is primary when present; other seeds are replicates.
    SHIFT = ["loco", "temporal", "campaign_holdout"]
    Rall = R.copy()
    sh_seeds = sorted(R[R.protocol.isin(SHIFT) & R.model.isin(NAME)].seed.unique())
    prim = 3407 if 3407 in sh_seeds else (sh_seeds[0] if sh_seeds else None)
    R = R[~R.protocol.isin(SHIFT) | (R.seed == prim) | ~R.model.isin(NAME)]
    rng = np.random.RandomState(0)
    models = [m for m in NAME if m in set(R.model)]
    seeds = sorted(R[R.protocol == "within"].seed.unique())

    # ---- main (grouped split, confirmatory seeds)
    w = R[(R.protocol == "within") & (R.fold == "within_pooled")]
    main_t = pd.DataFrame({NAME[m]: {c: ms(w[w.model == m], c) for c in COLS} for m in models}).T
    out("main", main_t, "Grouped split, confirmatory seeds " + ", ".join(map(str, seeds)) + " (mean $\\pm$ s.d.).")

    # ---- external (legacy training) and fused
    for proto, name, cap in [("within", "external", "Out-of-era external tests (legacy training only), mean over seeds."),
                             ("fused", "fused", "FUSED protocol: legacy + modern training, modern held-out tests, mean over seeds.")]:
        e = R[(R.protocol == proto) & (R.fold != "within_pooled")]
        if len(e):
            t = e[e.model.isin(models)].groupby(["fold", "model"])[["roc_auc", "f1", "fpr", "recall"]].mean().unstack("fold")
            t.index = [NAME[m] for m in t.index]
            t.columns = [f"{f.replace('ext_', '').replace('modern_', '')} {c}" for c, f in t.columns]
            out(name, t.round(4), cap)

    # ---- shift protocols
    rows = {}
    for p in ["loco", "temporal", "campaign_holdout"]:
        e = R[(R.protocol == p) & R.model.isin(models)]
        if len(e):
            g = e.groupby("model").f1
            rows[f"{p} mean F1"], rows[f"{p} worst F1"] = g.mean(), g.min()
    if rows:
        sh = pd.DataFrame(rows); sh.index = [NAME[m] for m in sh.index]
        out("shift", sh.round(4), "Shift protocols (seed " + str(int(R[R.protocol == 'loco'].seed.min()) if (R.protocol == 'loco').any() else '') + "): mean and worst-fold F1.")
        loco = R[(R.protocol == "loco") & R.model.isin(models)].pivot_table(index="model", columns="fold", values="f1")
        loco["Worst"] = loco.min(1); loco.index = [NAME[m] for m in loco.index]
        out("loco", loco.round(4), "LOCO F1 per held-out corpus.")

    # ---- shift protocols: one row per seed, and the mean over seeds (replicates of the single-seed protocols)
    if len(sh_seeds) > 1:
        rep = Rall[Rall.protocol.isin(SHIFT) & Rall.model.isin(models)]
        rows_ = []
        for (p_, m_, sd), g in rep.groupby(["protocol", "model", "seed"]):
            rows_.append({"protocol": p_, "model": NAME[m_], "seed": sd, "mean_F1": g.f1.mean(), "worst_F1": g.f1.min()})
        rp = pd.DataFrame(rows_)
        rp.to_csv(T / f"{TAG}_shift_seed_replicates.csv", index=False)
        agg = rp.groupby(["protocol", "model"])[["mean_F1", "worst_F1"]].agg(["mean", "std"]).round(4)
        agg.columns = [f"{a_} {b_}" for a_, b_ in agg.columns]
        agg.to_csv(T / f"{TAG}_shift_over_seeds.csv")
        print("shift protocols over seeds", sh_seeds, "-> primary seed", prim)

    # ---- ablation
    ab = Rall[Rall.model.isin(ABL)]
    el = ab[(ab.protocol == "loco") & (ab.model != "PACEX2")]
    if len(el):                                    # LOCO ablations: use the seed on which they were run
        ab = ab[(ab.protocol != "loco") | (ab.seed == el.seed.mode().iloc[0])]
    if ab.model.nunique() > 1:
        ea = ab[(ab.protocol == "within") & (ab.model != "PACEX2")]
        s1 = ea.seed.mode().iloc[0] if len(ea) else None          # seed on which the ablations were run
        ef = ab[(ab.protocol == "fused") & (ab.model != "PACEX2")]
        s2 = ef.seed.mode().iloc[0] if len(ef) else None
        t = pd.DataFrame({
            "grouped F1": ab[(ab.protocol == "within") & (ab.fold == "within_pooled") & (ab.seed == s1)].groupby("model").f1.mean(),
            "LOCO mean F1": ab[ab.protocol == "loco"].groupby("model").f1.mean(),
            "LOCO worst F1": ab[ab.protocol == "loco"].groupby("model").f1.min(),
            "FUSED modern FPR": ab[(ab.protocol == "fused") & (ab.fold == "modern_all") & (ab.seed == s2)].groupby("model").fpr.mean()})
        t.index = [ABL[m] for m in t.index]
        out("ablation", t.round(4), "Pre-registered ablation of PACE-X v2.1.")

    # ---- novelty diagnostic (H4): does novelty separate modern external sets from the in-distribution test?
    nov = []
    for nm in ["PACEX2", "PACEX2_novelty_maha"]:
        for s in seeds[:1]:
            ind = preds(pred, "within", "within_pooled", nm, s)
            if ind is None or "novelty" not in ind:
                continue
            for f in sorted((pred / "within").glob(f"ext_*__{nm}__s{s}.pkl")):
                ext = pd.read_pickle(f)
                yy = np.r_[np.zeros(len(ind)), np.ones(len(ext))]
                kind = json.loads(json.loads((pred / "within" / f"within_pooled__{nm}__s{s}.meta.json").read_text()).get("gate", "{}")).get("_novelty_kind", "?")
                nov.append({"model": nm, "novelty_kind": kind, "external_set": f.name.split("__")[0], "auroc_in_vs_ext": roc_auc_score(yy, np.r_[ind.novelty, ext.novelty])})
    nv = pd.DataFrame(nov)
    nv.to_csv(T / f"{TAG}_novelty_auroc.csv", index=False)

    # ---- hypotheses
    H = []
    s_all = seeds
    base = [m for m in models if not m.startswith("PACEX")]
    # H1
    tests, labels = [], []
    for s in s_all:
        a_ = preds(pred, "within", "within_pooled", "PACEX2_ID", s)
        if a_ is None:
            continue
        best = w[(w.seed == s) & w.model.isin(base)].sort_values("f1").model.iloc[-1]
        b_ = preds(pred, "within", "within_pooled", best, s)
        d0, ds = boot_diff(a_.y.values, a_.p.values, b_.p.values, "f1", a.B, rng)
        tests.append(float(np.mean(ds <= 0))); labels.append((s, best, d0))
    adj = holm(tests) if tests else []
    ok = len(tests) == len(s_all) and all(d > 0 and p < 0.05 for (_, _, d), p in zip(labels, adj))
    H.append({"hypothesis": "H1 PACEX2_ID F1 > best baseline, grouped split, all seeds",
              "detail": "; ".join(f"s{s}: vs {NAME[b]} dF1={d:+.4f} p_holm={p:.4f}" for (s, b, d), p in zip(labels, adj)),
              "supported": ok})
    # H2
    lo = R[(R.protocol == "loco") & R.model.isin(models)]
    if len(lo):
        worst = lo.groupby("model").f1.min()
        others = worst.drop([m for m in worst.index if m.startswith("PACEX2")])
        H.append({"hypothesis": "H2 PACEX2 worst-corpus LOCO F1 > every baseline",
                  "detail": f"PACEX2 {worst.get('PACEX2', np.nan):.4f}; best other {others.idxmax()} {others.max():.4f}",
                  "supported": bool(worst.get("PACEX2", -1) > others.max())})
    # H3
    # Pre-registered wording: FPR on modern legitimate mail (FUSED). As in the implementation of the first run, the rule
    # is applied to every FUSED set of modern legitimate mail - all modern test halves (modern_all) and the subset
    # without SpaPhish (modern_excl_spaphish, which replaces the mis-specified subset of the first run) - and H3 is
    # supported only if it holds on each of them (R1 amendment, fixed before any result of the corrected run).
    # The pre-registered rule compares mean FPR; the exact paired test on the SAME legitimate messages (McNemar, per
    # seed) is added so that a small margin is not read as a demonstrated difference.
    fu = R[(R.protocol == "fused") & R.fold.isin(["modern_all", "modern_excl_spaphish"])]
    if len(fu):
        from scipy.stats import binomtest
        f = fu.groupby(["fold", "model"]).fpr.mean().unstack()
        det = []; sup = True; paired = []
        for fold, r in f.iterrows():
            if "PACEX2" in r and r[[c for c in LINEAR if c in r]].notna().any():
                lin = r[[c for c in LINEAR if c in r]].min(); best = r[[c for c in LINEAR if c in r]].idxmin()
                det.append(f"{fold}: PACEX2 {r['PACEX2']:.4f} vs best linear ({NAME[best]}) {lin:.4f}")
                sup &= bool(r["PACEX2"] < lin)
                for s in s_all:
                    a_ = preds(pred, "fused", fold, "PACEX2", s)
                    for b in [c for c in LINEAR if c in r]:
                        b_ = preds(pred, "fused", fold, b, s)
                        if a_ is None or b_ is None:
                            continue
                        lg = a_.y.values == 0
                        fa, fb = (a_.p.values >= 0.5)[lg], (b_.p.values >= 0.5)[lg]
                        n10, n01 = int((fa & ~fb).sum()), int((~fa & fb).sum())
                        paired.append({"fold": fold, "seed": s, "comparator": b, "n_legit": int(lg.sum()),
                                       "fp_PACEX2": int(fa.sum()), "fp_comparator": int(fb.sum()),
                                       "only_PACEX2_wrong": n10, "only_comparator_wrong": n01,
                                       "p_mcnemar_exact": binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0})
        if paired:
            pq = pd.DataFrame(paired); pq.to_csv(T / f"{TAG}_h3_paired_fpr.csv", index=False)
            for fold in ("modern_all", "modern_excl_spaphish"):
                m = pq[pq.fold == fold]
                if len(m):
                    det.append(f"paired exact McNemar on {fold} legitimate mail: {int((m.p_mcnemar_exact < 0.05).sum())} of {len(m)} "
                               f"seed-by-comparator tests below 0.05 (see {TAG}_h3_paired_fpr.csv)")
        H.append({"hypothesis": "H3 PACEX2 FPR on modern legitimate mail < linear baselines (FUSED; modern_all and modern_excl_spaphish)",
                  "detail": "; ".join(det) or "PACEX2 or linear rows missing", "supported": bool(det) and sup})
    # H4 - the pre-registration says "modern sets"; the first run applied the criterion to EVERY external set, including
    # two that are not modern (drorrabin, phishing-IBM). The difference was noticed after the first-run results were
    # known, so both readings are reported and H4 counts as supported only if it holds under both (R1 amendment, fixed
    # before any result of the corrected run).
    if len(nv):
        k = nv[nv.model == "PACEX2"].copy()
        modern = {f"ext_{s}" for s in MODERN_SOURCES} | {"ext_modern_all", "ext_modern_excl_spaphish"}
        km = k[k.external_set.isin(modern)]
        H.append({"hypothesis": "H4 kNN-embedding novelty AUROC (in-distribution vs modern sets, pre-registered wording) > 0.70",
                  "detail": "; ".join(f"{r.external_set} ({r.novelty_kind}): {r.auroc_in_vs_ext:.3f}" for r in km.itertuples()),
                  "supported": bool(len(km) and (km.auroc_in_vs_ext > 0.70).all())})
        H.append({"hypothesis": "H4b same criterion on every external set (implementation of the first run)",
                  "detail": "; ".join(f"{r.external_set} ({r.novelty_kind}): {r.auroc_in_vs_ext:.3f}" for r in k.itertuples()),
                  "supported": bool(len(k) and (k.auroc_in_vs_ext > 0.70).all())})
        H.append({"hypothesis": "H4 verdict (supported only if both readings hold)",
                  "detail": "conservative rule of the R1 amendment",
                  "supported": bool(H[-2]["supported"] and H[-1]["supported"])})
    # H5
    if "transformer" in models:
        t = R[R.model.isin(["PACEX2", "PACEX2_ID", "transformer"])].groupby(["protocol", "model"]).f1.mean().unstack()
        H.append({"hypothesis": "H5 PACEX2 vs fine-tuned DistilBERT (two-sided, descriptive)",
                  "detail": "; ".join(f"{p}: " + ", ".join(f"{NAME[m]} {v:.4f}" for m, v in r.dropna().items()) for p, r in t.iterrows()),
                  "supported": "n/a"})
    hy = pd.DataFrame(H)
    hy.to_csv(T / f"{TAG}_hypotheses.csv", index=False)
    esc = lambda x: str(x).replace("_", r"\_").replace("%", r"\%")
    G.mkdir(parents=True, exist_ok=True)
    (G / f"{TAG}_hypotheses.tex").write_text(
        "\\begin{table*}[!t]\\centering\\caption{Pre-registered hypotheses: computed verdicts.}\\label{tab:v21hyp}\n"
        "\\small\\begin{tabularx}{\\textwidth}{p{0.27\\textwidth}Xc}\\toprule Hypothesis & Evidence & Supported\\\\ \\midrule\n"
        + "\n".join(f"{esc(r.hypothesis)} & {esc(r.detail)} & {esc(r.supported)}\\\\" for r in hy.itertuples())
        + "\n\\bottomrule\\end{tabularx}\n\\end{table*}\n")
    print(hy.to_string())
    print("\nnovelty AUROC:\n", nv.to_string() if len(nv) else "(no novelty column)")


if __name__ == "__main__":
    main()
