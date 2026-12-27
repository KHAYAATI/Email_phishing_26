"""v2.1 confirmatory benchmark (GPU run): pre-registered PACE-X v2 configurations, embedding expert, fine-tuned
Transformer baseline, all modern sources (GitHub, HF/Kaggle/Mendeley, Apache lists) for out-of-era and FUSED tests.

Pre-registration: configs/preregistration_v21.yaml fixes the configurations, seeds, protocols and hypotheses before
this script is run; its SHA-256 is written into every metric row.

    python tools/run_v21.py CONFIG --protocols within,fused,loco,temporal,campaign_holdout --cap 100000 \
        --models baselines,pacex1,pacex2,emb,transformer
Resumable: an existing prediction file is never recomputed. With --only, only the listed models are run (used by
tools/run_v21_safe.py to isolate a model in its own process after an out-of-memory failure).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import run_all as R  # noqa: E402
from run_v2 import folds_for, row, slim  # noqa: E402
from src.evaluation.experiments import _cap  # noqa: E402
from src.features.multiview import MultiView  # noqa: E402
from src.models.baselines import Baseline  # noqa: E402
from src.models.pacex import PACEX  # noqa: E402
from src.models.pacex2 import PACEX2, V2Config  # noqa: E402
from src.preprocessing import splits as S  # noqa: E402
from src.utils import load_config, peak_memory_mb  # noqa: E402

BASE = ["mnb", "logreg", "linsvm", "tfidf_word", "gbm", "rf", "mlp"]
ALL_EXP = ("nbsvm", "lr_char", "mnb", "svm", "cue_gbm", "emb")
PRE = {   # pre-registered configurations (configs/preregistration_v21.yaml)
    "PACEX2": V2Config(tag="PACEX2"),                                           # shift configuration
    "PACEX2_ID": V2Config(cbr=False, stacking="random", tag="PACEX2_ID"),       # in-distribution configuration
}
ABL = {   # pre-registered ablations of PACEX2
    "PACEX2_plus_CAP": V2Config(cap=True, tag="PACEX2_plus_CAP"),
    "PACEX2_wo_CBR": V2Config(cbr=False, tag="PACEX2_wo_CBR"),
    "PACEX2_wo_SCV": V2Config(experts=tuple(e for e in ALL_EXP if e != "cue_gbm"), tag="PACEX2_wo_SCV"),
    "PACEX2_wo_EMB": V2Config(experts=tuple(e for e in ALL_EXP if e != "emb"), tag="PACEX2_wo_EMB"),
    "PACEX2_loco_stack": V2Config(stacking="loco", tag="PACEX2_loco_stack"),
    "PACEX2_random_stack": V2Config(stacking="random", tag="PACEX2_random_stack"),
    "PACEX2_novelty_maha": V2Config(novelty="maha", tag="PACEX2_novelty_maha"),
    "PACEX2_mean_fusion": V2Config(stacking="mean", tag="PACEX2_mean_fusion"),
}
V2 = {**PRE, **ABL}
SPLIT = {   # FUSED: group-aware split rule per modern source (pre-registered)
    "PhishingPot": ("chrono", 2026), "ApacheLists": ("chrono", 2025), "mendeley_spaphish": ("chrono", 2024),
    "PhishFuzzer_human": ("group", None), "PhishFuzzer_LLM": ("group", None), "kaggle_greco_human_llm": ("group", None),
}


EXCLUDE_FROM_SUBSET = {"mendeley_spaphish"}   # default; overridden by evaluation.modern_exclude_sources in the configuration


def modern_excluded_sources(cfg: dict) -> set:
    v = (cfg.get("evaluation", {}) or {}).get("modern_exclude_sources")
    return set(v) if v else set(EXCLUDE_FROM_SUBSET)


def without_excluded(d: pd.DataFrame, excluded=None) -> pd.DataFrame:
    """Modern test rows WITHOUT any message (legitimate or malicious) of the excluded sources (SpaPhish by default).

    v2.1 called this set "modern phishing vs. modern legitimate" and described it as excluding SpaPhish, but built it
    as [malicious rows of single-class sources] + [ALL modern legitimate rows], which kept the Spanish legitimate
    e-mails.  The set is now defined by the SOURCE only, so both classes of SpaPhish are excluded."""
    ex = EXCLUDE_FROM_SUBSET if excluded is None else excluded
    return d[~d["source"].isin(ex)]


# ------------------------------------------------------------------------------------------------ data
def load_external(proc: Path) -> pd.DataFrame:
    f = proc / "external_all.pkl"
    if not f.exists():
        raise SystemExit("data/processed/external_all.pkl missing: run tools/ingest_github.py and tools/ingest_external.py")
    e = pd.read_pickle(f)
    e = e[e.usable].reset_index(drop=True)
    e = slim(e.assign(body_text=e.get("body_text", e["body"])))
    for c in ("near_dup_cluster", "campaign_id"):
        e[c] = 10_000_000 + np.arange(len(e))
    return e


def external_sets(e: pd.DataFrame, excluded=None) -> dict:
    sets = {}
    for s, g in e.groupby("source"):
        if g.label.nunique() == 2 and len(g) >= 50:
            sets[f"ext_{s}"] = g
    mod = e[e.source.isin(SPLIT)]
    eng = without_excluded(mod, excluded)
    if eng.label.nunique() == 2 and len(eng) < len(mod):
        sets["ext_modern_excl_spaphish"] = eng     # R1: no SpaPhish message, either class
    if mod.label.nunique() == 2:
        sets["ext_modern_all"] = mod
    return {k: v.reset_index(drop=True) for k, v in sets.items()}


def fused_split(e: pd.DataFrame, seed: int):
    """Returns boolean masks (train, val, test) over the modern rows according to SPLIT."""
    rng = np.random.RandomState(seed)
    tr = np.zeros(len(e), bool); va = np.zeros(len(e), bool); te = np.zeros(len(e), bool)
    for s, (rule, cut) in SPLIT.items():
        m = (e.source == s).values
        if not m.any():
            continue
        g = e.loc[m, "group"].astype(str).values
        ug = np.unique(g); rng.shuffle(ug)
        is_test_g = set(ug[: len(ug) // 2]); is_val_g = set(ug[len(ug) // 2: len(ug) // 2 + max(1, len(ug) // 10)])
        purge = np.zeros(len(g), bool)
        if rule == "chrono":
            y = e.loc[m, "year"].values.astype(float)
            t = np.where(np.isnan(y), np.isin(g, list(is_test_g)), y >= cut)
            purge = ~t & np.isin(g, np.unique(g[t]))      # earlier mails of a thread/campaign that reaches the test era
        else:
            t = np.isin(g, list(is_test_g))
        v = ~t & ~purge & np.isin(g, list(is_val_g))
        idx = np.where(m)[0]
        te[idx[t]] = True; va[idx[v]] = True; tr[idx[~t & ~v & ~purge]] = True
    return tr, va, te


# ------------------------------------------------------------------------------------------------ runner
class Runner:
    def __init__(self, args):
        self.a = args
        self.cfg = load_config(args.config)
        self.cfg.setdefault("runtime", {})["max_train_rows"] = args.cap
        S.configure(self.cfg)
        self.pred = ROOT / f"predictions_{args.tag}"
        self.out = ROOT / "results" / "tables" / f"{args.tag}_results.csv"
        self.curves = ROOT / "experiments" / f"training_curves_{args.tag}"
        self.rows = pd.read_csv(self.out).to_dict("records") if self.out.exists() else []
        prereg = ROOT / "configs" / "preregistration_v21.yaml"
        self.prereg_sha = hashlib.sha256(prereg.read_bytes()).hexdigest()[:16] if prereg.exists() else "none"
        self.df = slim(R._data(self.cfg)); gc.collect()
        from src.utils import P
        self.ext = load_external(P(self.cfg, "processed"))
        self.excl = modern_excluded_sources(self.cfg)
        self.want = set(args.models.split(","))
        self.only = [m for m in args.only.split(",") if m]
        self.emb = None
        if "emb" in self.want or "pacex2" in self.want:
            from src.features import embeddings as EM
            ok, why = EM.available()
            if ok:
                try:
                    self.emb = EM.TextEmbedder(args.emb_model, max_len=256, batch=args.emb_batch,
                                               cache_dir=ROOT / "data" / "processed" / "embeddings")
                    print(f"embeddings: {args.emb_model} on {self.emb.device}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print("embeddings unavailable (PACE-X v2 runs without the emb expert):", exc, flush=True)
            else:
                print("embeddings unavailable:", why, flush=True)
        self.plan = []
        if "emb" in self.want and self.emb is None and not args.allow_missing:
            raise SystemExit("The embedding model could not be loaded (see message above). Fix the install / download, "
                             "or pass --allow_missing to run without the embedding expert (it will be reported as missing).")
        if "transformer" in self.want and not args.allow_missing:
            from src.models import transformer_baseline as TB
            ok, why = TB.available()
            if not ok:
                raise SystemExit(f"Transformer baseline unavailable: {why}. Install torch + transformers or pass --allow_missing.")

    # ------------------------------------------------------------ helpers
    def models_for(self, protocol, seed, first_seed):
        ms = []
        if "baselines" in self.want:
            ms += BASE
        if "emb" in self.want and self.emb is not None:
            ms += ["emb_lr"]
        if "transformer" in self.want:
            from src.models import transformer_baseline as TB
            ok, why = TB.available()
            ms += ["transformer"] if ok else []
        if "pacex1" in self.want:
            ms += ["PACEX_full"]
        if "pacex2" in self.want:
            ablate = (protocol in ("within", "fused") and seed == first_seed) or protocol == "loco"
            ms += list(PRE) + (list(ABL) if ablate else [])
        if self.emb is None:
            ms = [m for m in ms if m not in ("emb_lr", "PACEX2_wo_EMB")]
        return [m for m in ms if not self.only or m in self.only]

    def done(self, protocol, fold, model, seed):
        return (self.pred / protocol / f"{fold}__{model}__s{seed}.pkl").exists()

    def save(self, protocol, fold, model, seed, d, out, meta):
        p = self.pred / protocol
        p.mkdir(parents=True, exist_ok=True)
        rec = pd.DataFrame({"y": d["label"].values, "p": out["p"], "source": d["source"].values,
                            "semantic_class": d["semantic_class"].values,
                            "year": d["year"].values if "year" in d else np.nan,
                            # R1: message identifier and authorship, so that the same message can be compared across
                            # test sets (determinism check) and results broken down by human / LLM authorship
                            "uid": d["uid"].values if "uid" in d else np.arange(len(d)),
                            "origin": d["origin"].values if "origin" in d else None})
        for k, v in out.items():
            if k != "p":
                rec[k] = v
        rec.to_pickle(p / f"{fold}__{model}__s{seed}.pkl")
        (p / f"{fold}__{model}__s{seed}.meta.json").write_text(json.dumps(meta))
        self.rows.append(row(protocol, fold, model, seed, d["label"].values, out["p"], meta))

    def views(self, mv, d):
        v = mv.transform(d)
        if self.emb is not None:
            v = dict(v); v["emb"] = self.emb.encode(d)
        return v

    def fit(self, m, seed, tr, va, Vt, Vv, mv, n_word):
        if m in BASE:
            mod = Baseline(m, seed, n_jobs=self.a.n_jobs).fit(tr, Vt, tr["label"].values)
            return mod, (lambda d, v: {"p": mod.predict_proba(d, v)})
        if m == "emb_lr":
            from sklearn.linear_model import LogisticRegression
            mod = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=seed).fit(Vt["emb"], tr["label"].values)
            return mod, (lambda d, v: {"p": mod.predict_proba(v["emb"])[:, 1]})
        if m == "transformer":
            from src.models.transformer_baseline import TransformerBaseline
            mod = TransformerBaseline(self.a.tx_model, seed=seed, epochs=self.a.tx_epochs, max_len=self.a.tx_max_len,
                                      batch=self.a.tx_batch, lr=self.a.tx_lr).fit(tr, tr["label"].values, va)
            return mod, (lambda d, v: {"p": mod.predict_proba(d)})
        if m == "PACEX_full":
            codes = pd.Series(tr.source.values).astype("category").cat.codes.values
            mod = PACEX(self.cfg, R._comps()["full"], seed).fit(tr, va, codes, mv=mv)
            return mod, (lambda d, v: {"p": mod.predict(d)["p_phishing"]})
        mod = PACEX2(V2[m], seed).fit(tr, Vt, va, Vv, n_word)
        return mod, (lambda d, v: mod.predict(d, v))

    def run_job(self, protocol, seed, first_seed, fold, tr, va, tests: dict):
        todo = [m for m in self.models_for(protocol, seed, first_seed) if not self.done(protocol, next(iter(tests)), m, seed)]
        for m in self.models_for(protocol, seed, first_seed):
            for t in tests:
                self.plan.append({"protocol": protocol, "fold": t, "model": m, "seed": seed})
        if not todo or self.a.plan_only:
            return
        print(f"[{time.strftime('%H:%M:%S')}] {protocol} {fold} s{seed}: train {len(tr)} val {len(va)} "
              f"tests {[ (k, len(v)) for k, v in tests.items()]} -> {todo}", flush=True)
        t0 = time.time()
        mv = MultiView(self.cfg).fit(tr); feat_s = time.time() - t0
        Vt, Vv = self.views(mv, tr), self.views(mv, va)
        mv.cfg = {**mv.cfg, "features": {**mv.cfg["features"], "cache_views": False}}
        n_word = len(mv.text.word.vocabulary_)
        cache_ok = sum(len(d) for d in tests.values()) <= self.a.view_cache_rows
        store = {}

        def vcache(name, d):
            if name in store:
                return store[name]
            t = time.time(); v = self.views(mv, d); ms = 1000 * (time.time() - t) / max(len(d), 1)
            if cache_ok:
                store[name] = (v, ms)
            return v, ms
        for m in todo:
            try:
                t1 = time.time()
                mod, pred = self.fit(m, seed, tr, va, Vt, Vv, mv, n_word)
                fit_s = time.time() - t1
                meta = {"fit_s": round(fit_s, 2), "feature_fit_s": round(feat_s, 2), "train_n": len(tr), "prereg": self.prereg_sha,
                        "peak_mem_mb": round(peak_memory_mb(), 1)}
                if getattr(mod, "backend", None):           # R1: implementation actually used (e.g. gbm -> lightgbm)
                    meta["backend"] = str(mod.backend)
                if m.startswith("PACEX2"):
                    meta["gate"] = json.dumps(mod.gate_weights()); meta["tau"] = mod.tau
                if m == "transformer":
                    self.curves.mkdir(parents=True, exist_ok=True)
                    (self.curves / f"{protocol}__{fold}__transformer__s{seed}.json").write_text(json.dumps({"epochs": mod.history, "steps": mod.steps}))
                for name, d in tests.items():
                    v, feat_ms = vcache(name, d) if m not in ("transformer", "PACEX_full") else ({}, 0.0)
                    t2 = time.time()
                    o = pred(d, v)
                    # inference cost = feature extraction (computed once per test set and shared) + model prediction
                    meta_t = {**meta, "infer_ms_per_email": round(feat_ms + 1000 * (time.time() - t2) / max(len(d), 1), 4)}
                    self.save(protocol, name, m, seed, d, o, meta_t)
                    if not cache_ok:
                        del v
                print(f"   {m:22s} fit {fit_s:7.1f}s  " + "  ".join(f"{r_['fold'][:16]} F1 {r_.get('f1', float('nan')):.3f}"
                                                               for r_ in self.rows[-len(tests):]), flush=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            pd.DataFrame(self.rows).to_csv(self.out, index=False)
            if self.emb is not None:
                self.emb.save()
            mod = pred = None
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        del mv, Vt, Vv, store; gc.collect()

    # ------------------------------------------------------------ protocols
    def run(self):
        seeds = [int(s) for s in self.a.seeds.split(",")]
        one = [int(self.a.single_seed)]
        ext = external_sets(self.ext, self.excl)
        for protocol in self.a.protocols.split(","):
            if protocol == "fused":
                for seed in seeds:
                    f = S.within_corpus(self.df, self.cfg, seed)
                    tr_idx = _cap(f["train_idx"], self.df, self.cfg["runtime"]["max_train_rows"], seed)
                    mod = self.ext[self.ext.source.isin(SPLIT)].reset_index(drop=True)
                    mtr, mva, mte = fused_split(mod, seed)
                    tr = pd.concat([self.df.iloc[tr_idx], mod[mtr]], ignore_index=True)
                    va = pd.concat([self.df.iloc[f["val_idx"]], mod[mva]], ignore_index=True)
                    te_mod = mod[mte]
                    tests = {"zenodo_locked_test": self.df.iloc[f["test_idx"]].reset_index(drop=True)}
                    for s, g in te_mod.groupby("source"):
                        if g.label.nunique() == 2:
                            tests[f"modern_{s}"] = g.reset_index(drop=True)
                    eng = without_excluded(te_mod, self.excl)
                    if eng.label.nunique() == 2 and len(eng) < len(te_mod):
                        tests["modern_excl_spaphish"] = eng.reset_index(drop=True)      # R1: SpaPhish excluded, both classes
                    tests["modern_all"] = te_mod.reset_index(drop=True)
                    self.run_job("fused", seed, seeds[0], "fused", tr, va, tests)
                continue
            use = seeds if protocol == "within" else one
            for seed, f in folds_for(protocol, self.df, self.cfg, use):
                if f.get("skipped"):
                    continue
                fold = f["name"].replace("::", "__")
                tr_idx = _cap(f["train_idx"], self.df, self.cfg["runtime"]["max_train_rows"], seed)
                tests = {fold: self.df.iloc[f["test_idx"]]}
                if protocol == "within":
                    tests.update({f"{k}": v for k, v in ext.items()})
                self.run_job(protocol, seed, use[0], fold, self.df.iloc[tr_idx], self.df.iloc[f["val_idx"]], tests)
        planf = self.pred / "plan.json"
        planf.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(planf.read_text()) if planf.exists() else []
        keep = {json.dumps(p, sort_keys=True) for p in old + self.plan}
        planf.write_text(json.dumps([json.loads(p) for p in sorted(keep)], indent=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--protocols", default="within,fused,loco,temporal,campaign_holdout",
                    help="add 'loto' for the exploratory leave-one-threat-corpus-out protocol (R1)")
    ap.add_argument("--cap", type=int, default=100000)
    ap.add_argument("--seeds", default="3407,777,1234", help="grouped split and FUSED (confirmatory seeds)")
    ap.add_argument("--single_seed", default="3407", help="LOCO, temporal and campaign hold-out")
    ap.add_argument("--models", default="baselines,pacex1,pacex2,emb,transformer")
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="v21")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--emb_model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--emb_batch", type=int, default=128)
    ap.add_argument("--tx_model", default="distilbert-base-uncased")
    ap.add_argument("--tx_epochs", type=int, default=2)
    ap.add_argument("--tx_max_len", type=int, default=256)
    ap.add_argument("--tx_batch", type=int, default=32)
    ap.add_argument("--tx_lr", type=float, default=3e-5)
    ap.add_argument("--plan_only", action="store_true")
    ap.add_argument("--view_cache_rows", type=int, default=150000,
                    help="share the test-set features between models when the job's test sets hold at most this many e-mails")
    ap.add_argument("--allow_missing", action="store_true", help="run even if the embedding model or the Transformer is unavailable")
    Runner(ap.parse_args()).run()


if __name__ == "__main__":
    main()
