"""v2.0 benchmark: baselines, PACE-X v1 and PACE-X v2 (+ ablations) under the grouped, LOCO, temporal and campaign
protocols, and on the external GitHub test sets (Phishing Pot 2022-2026, PhishFuzzer human, PhishFuzzer LLM).

Every model sees the same folds and the same group-preserving training sample (runtime.max_train_rows).
Predictions are stored in predictions_v2/<protocol>/<fold>__<model>__s<seed>.pkl and every metric row in
results/tables/v2_results.csv; a run is resumable (existing predictions are not recomputed).

    python tools/run_v2.py CONFIG --protocols within,loco,temporal,campaign_holdout,external --cap 40000
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_all as R  # noqa: E402
from src.evaluation.experiments import _cap  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.features.multiview import MultiView  # noqa: E402
from src.models.baselines import Baseline  # noqa: E402
from src.models.pacex import PACEX  # noqa: E402
from src.models.pacex2 import PACEX2, V2Config  # noqa: E402
from src.models import transformer_baseline as TB  # noqa: E402
from src.preprocessing import splits as S  # noqa: E402
from src.utils import load_config, peak_memory_mb  # noqa: E402

PRED = ROOT / "predictions_v2"
OUT = ROOT / "results" / "tables" / "v2_results.csv"
BASE = ["mnb", "logreg", "linsvm", "tfidf_word", "gbm", "rf", "mlp"]
V2_ABL = {
    "PACEX2_full": V2Config(),
    "PACEX2_wo_CAP": V2Config(cap=False, tag="PACEX2_wo_CAP"),
    "PACEX2_wo_CBR": V2Config(cbr=False, tag="PACEX2_wo_CBR"),
    "PACEX2_wo_SCV": V2Config(experts=("nbsvm", "lr_char", "mnb", "svm"), tag="PACEX2_wo_SCV"),
    "PACEX2_loco_stack": V2Config(stacking="loco", tag="PACEX2_loco_stack"),
    "PACEX2_random_stack": V2Config(stacking="random", tag="PACEX2_random_stack"),
    "PACEX2_mean_fusion": V2Config(stacking="mean", tag="PACEX2_mean_fusion"),
    "PACEX2_base": V2Config(cap=False, cbr=False, stacking="random", tag="PACEX2_base"),
}


KEEP = ["source", "subject", "body", "body_text", "sender", "receiver", "date", "label", "semantic_class",
        "campaign_id", "near_dup_cluster", "h_norm", "year", "group", "usable", "role",
        "uid", "origin"]      # R1: message identifier and authorship (human / llm) are stored with every prediction
BODY_MAX = 20000      # characters kept per message (feature extractors read at most max_chars of text)


def slim(d: pd.DataFrame) -> pd.DataFrame:
    d = d[[c for c in KEEP if c in d.columns]].copy()
    for c in ("body", "body_text"):
        d[c] = d[c].fillna("").astype(str).str.slice(0, BODY_MAX)
    return d


def external_sets() -> dict:
    e = slim(pd.read_pickle(ROOT / "data" / "processed" / "external_github.pkl"))
    e = e[e.usable].reset_index(drop=True)
    modern_legit = e[(e.label == 0)]
    sets = {
        "ext_PhishFuzzer_human": e[e.source == "PhishFuzzer_human"],
        "ext_PhishFuzzer_LLM": e[e.source == "PhishFuzzer_LLM"],
        # Phishing Pot is phishing-only: paired with every modern legitimate e-mail available (PhishFuzzer human +
        # LLM, 2015-2026) so that recall, FPR and threshold-free ranking can all be reported.
        "ext_PhishingPot_vs_modern_legit": pd.concat([e[e.source == "PhishingPot"], modern_legit]),
    }
    return {k: v.reset_index(drop=True) for k, v in sets.items()}


def fused_data(df, cfg, seed):
    """FUSED protocol: development fold of the grouped split + modern sources split group-aware.
    PhishFuzzer: 50 % of seed groups (a seed and all its LLM variants stay together) for training, 50 % for test;
    Phishing Pot: messages dated <= 2025 for training, 2026 for test.  20 % of the modern training groups go to
    validation.  Returns train, validation, the Zenodo locked test and the modern test sets."""
    e = slim(pd.read_pickle(ROOT / "data" / "processed" / "external_github.pkl"))
    e = e[e.usable].reset_index(drop=True)
    rng = np.random.RandomState(seed)
    pf = e[e.source.str.startswith("PhishFuzzer")]
    g = pf.group.unique(); rng.shuffle(g)
    g_test = set(g[: len(g) // 2]); g_val = set(g[len(g) // 2: len(g) // 2 + len(g) // 10])
    pp = e[e.source == "PhishingPot"]
    is_test = (e.source.str.startswith("PhishFuzzer") & e.group.isin(g_test)) | ((e.source == "PhishingPot") & (e.year >= 2026))
    is_val = (e.source.str.startswith("PhishFuzzer") & e.group.isin(g_val)) | \
             ((e.source == "PhishingPot") & (e.year < 2026) & (pd.Series(rng.rand(len(e))) < 0.1).values)
    for c in ("near_dup_cluster", "campaign_id"):
        e[c] = 10_000_000 + np.arange(len(e))
    f = S.within_corpus(df, cfg, seed)
    tr_idx = _cap(f["train_idx"], df, cfg["runtime"]["max_train_rows"], seed)
    m_tr, m_va, m_te = e[~is_test & ~is_val], e[is_val & ~is_test], e[is_test]
    tr = pd.concat([df.iloc[tr_idx], m_tr], ignore_index=True)
    va = pd.concat([df.iloc[f["val_idx"]], m_va], ignore_index=True)
    legit_te = m_te[m_te.label == 0]
    tests = {"zenodo_locked_test": df.iloc[f["test_idx"]],
             "PhishFuzzer_human": m_te[m_te.source == "PhishFuzzer_human"],
             "PhishFuzzer_LLM": m_te[m_te.source == "PhishFuzzer_LLM"],
             "PhishingPot2026_vs_modern_legit": pd.concat([m_te[m_te.source == "PhishingPot"], legit_te])}
    return tr, va, {k: v.reset_index(drop=True) for k, v in tests.items()}


def folds_for(protocol, df, cfg, seeds):
    if protocol == "within":
        return [(s, S.within_corpus(df, cfg, s)) for s in seeds]
    s = int(seeds[0])            # single-seed protocols use the first seed given (v2.1: --single_seed, pre-registered 3407)
    if protocol == "loco":
        return [(s, f) for f in S.leave_one_corpus_out(df, cfg, s)]
    if protocol == "temporal":
        return [(s, f) for f in S.temporal(df, cfg, s)]
    if protocol == "campaign_holdout":
        return [(s, f) for f in S.campaign_holdout(df, cfg, s)]
    if protocol == "loto":       # R1, exploratory: leave one THREAT corpus out (phishing / advance-fee fraud)
        return [(s, f) for f in S.leave_one_threat_out(df, cfg, s)]
    raise ValueError(protocol)


def save(protocol, fold, model, seed, df_te, out, extra_meta):
    d = PRED / protocol
    d.mkdir(parents=True, exist_ok=True)
    rec = pd.DataFrame({"y": df_te["label"].values, "p": out["p"], "source": df_te["source"].values,
                        "semantic_class": df_te["semantic_class"].values})
    for k, v in out.items():
        if k != "p":
            rec[k] = v
    rec.to_pickle(d / f"{fold}__{model}__s{seed}.pkl")
    (d / f"{fold}__{model}__s{seed}.meta.json").write_text(json.dumps(extra_meta))


def done(protocol, fold, model, seed):
    return (PRED / protocol / f"{fold}__{model}__s{seed}.pkl").exists()


def row(protocol, fold, model, seed, y, p, meta):
    m = all_metrics(y, p) if len(np.unique(y)) > 1 else {"recall": float(np.mean(p[y == 1] >= 0.5)) if (y == 1).any() else np.nan,
                                                         "fpr": float(np.mean(p[y == 0] >= 0.5)) if (y == 0).any() else np.nan}
    return {"protocol": protocol, "fold": fold, "model": model, "seed": seed, "n": len(y), "prevalence": float(np.mean(y)), **m, **meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--protocols", default="within,loco,temporal,campaign_holdout")
    ap.add_argument("--cap", type=int, default=40000)
    ap.add_argument("--seeds", default="42,123,2024")
    ap.add_argument("--models", default="baselines,pacex1,pacex2")
    ap.add_argument("--ablation_on", default="within:42,loco")
    ap.add_argument("--ablation_models", default="all")
    ap.add_argument("--only", default="", help="comma-separated model names: restrict the FUSED run to these models")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg.setdefault("runtime", {})["max_train_rows"] = args.cap
    S.configure(cfg)
    df = slim(R._data(cfg))
    gc.collect()
    ext = external_sets()
    seeds = [int(s) for s in args.seeds.split(",")]
    want = set(args.models.split(","))
    abl_on = args.ablation_on.split(",")
    rows = []
    if OUT.exists():
        rows = pd.read_csv(OUT).to_dict("records")
    for protocol in args.protocols.split(","):
        if protocol == "fused":
            run_fused(df, cfg, seeds, want, rows, only=[m for m in args.only.split(",") if m])
            continue
        for seed, f in folds_for(protocol, df, cfg, seeds):
            if f.get("skipped"):
                continue
            fold = f["name"].replace("::", "__")
            tr_idx = _cap(f["train_idx"], df, cfg["runtime"]["max_train_rows"], seed)
            tr, va, te = df.iloc[tr_idx], df.iloc[f["val_idx"]], df.iloc[f["test_idx"]]
            todo = []
            if "baselines" in want:
                todo += BASE
            if "pacex1" in want:
                todo += ["PACEX_full"]
            if "transformer" in want:
                ok_tb, why = TB.available()
                if ok_tb:
                    todo += ["distilbert"]
                else:
                    print("   transformer baseline skipped:", why, flush=True)
            if "pacex2" in want:
                ab = (protocol == "loco" and "loco" in abl_on) or f"{protocol}:{seed}" in abl_on
                sub = list(V2_ABL) if args.ablation_models == "all" else ["PACEX2_full"] + args.ablation_models.split(",") + ["PACEX2_base"]
                todo += sub if ab else ["PACEX2_full"]
            todo = [m for m in todo if not done(protocol, fold, m, seed)]
            if not todo:
                continue
            print(f"[{time.strftime('%H:%M:%S')}] {protocol} {fold} s{seed}: train {len(tr)} val {len(va)} test {len(te)} -> {todo}", flush=True)
            t0 = time.time()
            mv = MultiView(cfg).fit(tr)
            feat_s = time.time() - t0
            V = {k: mv.transform(d_) for k, d_ in (("tr", tr), ("va", va), ("te", te))}
            need_ext = protocol == "within" and any(not (m.startswith("PACEX2_") and m != "PACEX2_full" and seed != 42) for m in todo)
            Vx = {k: mv.transform(d_) for k, d_ in ext.items()} if need_ext else {}
            n_word = len(mv.text.word.vocabulary_)
            for m in todo:
                try:
                    t1 = time.time()
                    if m in BASE:
                        mod = Baseline(m, seed, n_jobs=2).fit(tr, V["tr"], tr["label"].values)
                        fit_s = time.time() - t1
                        pred = lambda d_, v_: {"p": mod.predict_proba(d_, v_)}  # noqa: E731
                    elif m == "PACEX_full":
                        codes = pd.Series(tr.source.values).astype("category").cat.codes.values
                        mod = PACEX(cfg, R._comps()["full"], seed).fit(tr, va, codes, mv=mv)
                        fit_s = time.time() - t1
                        pred = lambda d_, v_: {"p": mod.predict(d_)["p_phishing"]}  # noqa: E731
                    elif m == "distilbert":
                        mod = TB.TransformerBaseline(seed=seed).fit(tr, tr["label"].values)
                        fit_s = time.time() - t1
                        pred = lambda d_, v_: {"p": mod.predict_proba(d_)}  # noqa: E731
                    else:
                        mod = PACEX2(V2_ABL[m], seed).fit(tr, V["tr"], va, V["va"], n_word)
                        fit_s = time.time() - t1
                        pred = lambda d_, v_: mod.predict(d_, v_)  # noqa: E731
                    t2 = time.time()
                    out = pred(te, V["te"])
                    inf_ms = 1000 * (time.time() - t2) / len(te)
                    meta = {"fit_s": round(fit_s, 2), "feature_fit_s": round(feat_s, 2), "infer_ms_per_email": round(inf_ms, 4),
                            "train_n": len(tr), "peak_mem_mb": round(peak_memory_mb(), 1)}
                    if m.startswith("PACEX2"):
                        meta["gate"] = json.dumps(mod.gate_weights()); meta["tau"] = mod.tau
                    save(protocol, fold, m, seed, te, out, meta)
                    rows.append(row(protocol, fold, m, seed, te["label"].values, out["p"], meta))
                    for name, d_ in ext.items():
                        if not need_ext or (m.startswith("PACEX2_") and m != "PACEX2_full" and seed != 42):
                            continue
                        o = pred(d_, Vx[name])
                        save("external", f"{name}__from_{fold}", m, seed, d_, o, meta)
                        rows.append(row("external", name, m, seed, d_["label"].values, o["p"], meta))
                    print(f"   {m:22s} F1 {rows[-1 - (len(ext) if protocol == 'within' and (not m.startswith('PACEX2_') or m == 'PACEX2_full' or seed == 42) else 0)].get('f1', float('nan')):.4f}  fit {fit_s:7.1f}s", flush=True)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                pd.DataFrame(rows).to_csv(OUT, index=False)
                del mod
                gc.collect()
            mv._cache.clear(); del mv, V, Vx
            gc.collect()


def run_fused(df, cfg, seeds, want, rows, only=()):
    for seed in seeds:
        tr, va, tests = fused_data(df, cfg, seed)
        todo = (BASE if "baselines" in want else []) + (["PACEX_full"] if "pacex1" in want else []) + \
               ((["PACEX2_full", "PACEX2_base", "PACEX2_wo_CAP", "PACEX2_wo_CBR", "PACEX2_loco_stack", "PACEX2_random_stack"] if seed == 42
                 else ["PACEX2_full", "PACEX2_base"]) if "pacex2" in want else [])
        todo = [m for m in todo if not done("fused", "zenodo_locked_test", m, seed) and (not only or m in only)]
        if not todo:
            continue
        print(f"[{time.strftime('%H:%M:%S')}] fused s{seed}: train {len(tr)} ({tr.source.value_counts().to_dict()}) -> {todo}", flush=True)
        t0 = time.time()
        mv = MultiView(cfg).fit(tr); feat_s = time.time() - t0
        Vt, Vv = mv.transform(tr), mv.transform(va)
        mv.cfg = {**mv.cfg, "features": {**mv.cfg["features"], "cache_views": False}}   # test views: computed on demand, freed
        n_word = len(mv.text.word.vocabulary_)
        for m in todo:
            try:
                t1 = time.time()
                if m in BASE:
                    mod = Baseline(m, seed, n_jobs=2).fit(tr, Vt, tr["label"].values)
                    pred = lambda d_, v_: {"p": mod.predict_proba(d_, v_)}  # noqa: E731
                elif m == "PACEX_full":
                    codes = pd.Series(tr.source.values).astype("category").cat.codes.values
                    mod = PACEX(cfg, R._comps()["full"], seed).fit(tr, va, codes, mv=mv)
                    pred = lambda d_, v_: {"p": mod.predict(d_)["p_phishing"]}  # noqa: E731
                else:
                    mod = PACEX2(V2_ABL[m], seed).fit(tr, Vt, va, Vv, n_word)
                    pred = lambda d_, v_: mod.predict(d_, v_)  # noqa: E731
                fit_s = time.time() - t1
                meta = {"fit_s": round(fit_s, 2), "feature_fit_s": round(feat_s, 2), "train_n": len(tr)}
                for name, d_ in tests.items():
                    v_ = mv.transform(d_)
                    o = pred(d_, v_)
                    del v_; gc.collect()
                    save("fused", name, m, seed, d_, o, meta)
                    rows.append(row("fused", name, m, seed, d_["label"].values, o["p"], meta))
                print(f"   {m:22s} " + "  ".join(f"{r_['fold'][:14]} F1 {r_.get('f1', float('nan')):.3f}" for r_ in rows[-len(tests):]), flush=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            pd.DataFrame(rows).to_csv(OUT, index=False)
            mod = pred = None
            gc.collect()
        mv._cache.clear(); del mv, Vt, Vv; gc.collect()


if __name__ == "__main__":
    main()
