"""Extension experiments (exploratory, tag r2). The confirmatory results (tag r1) are read, never changed.

    python tools/run_ext.py configs/project.yaml --seeds 3407 --protocols within,fused,loco,temporal,campaign_holdout,loto \
                            --units gates,cbr
Units
  gates            one fit of the six experts, nine gates (src/models/pacex2_gates.py)
  cbr              mnb, logreg, linsvm, tfidf_word and gbm refitted with the CBR weights of PACE-X v2.1
  base             the same five baselines without CBR (needed only for seeds that r1 does not hold)
  id               PACE-X v2.1-ID
  distilbert       DistilBERT with the settings of r1
  tx:<hf name>     any other encoder, e.g. tx:roberta-base, tx:microsoft/deberta-v3-base, tx:answerdotai/ModernBERT-base
Every (protocol, fold, model, seed) is written once and skipped when it exists, so the script can be restarted.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import run_v21 as V  # noqa: E402
from run_v2 import folds_for  # noqa: E402
from src.evaluation.experiments import _cap  # noqa: E402
from src.features.multiview import MultiView, text_of  # noqa: E402
from src.models.baselines import Baseline, dense_stack  # noqa: E402
from src.models.pacex2 import cbr_weights  # noqa: E402
from src.models.pacex2_gates import GATES, GateStudy  # noqa: E402
from src.preprocessing import splits as S  # noqa: E402

LIN = ["mnb", "logreg", "linsvm", "tfidf_word", "gbm"]


class CBRBaseline(Baseline):
    """A baseline of r1 with one change: CBR sample weights (same power as PACE-X v2.1)."""

    def fit(self, df, views, y, power: float = 0.5):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.svm import LinearSVC
        from src.models.baselines import _gbm
        n, s, w = self.name, self.seed, cbr_weights(np.asarray(y, int), df["source"].values, power)
        if n == "mnb":
            self.m = MultinomialNB(alpha=0.1).fit(views["text_sparse"], y, sample_weight=w)
        elif n == "logreg":
            self.m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=s).fit(views["text_sparse"], y, sample_weight=w)
        elif n == "linsvm":
            self.m = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=s), cv=3,
                                            method="sigmoid").fit(views["text_sparse"], y, sample_weight=w)
        elif n == "tfidf_word":
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
            self.m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=s).fit(
                self.vec.fit_transform(text_of(df)), y, sample_weight=w)
        elif n == "gbm":
            self.m, self.backend = _gbm(s)
            self.m.fit(dense_stack(views), y, sample_weight=w)
        else:
            raise ValueError(n)
        return self


def tx_key(name: str) -> str:
    return "tx_" + name.split("/")[-1].replace("__", "_")


class ExtRunner(V.Runner):
    def __init__(self, args):
        self.units_ = [u for u in args.units.split(",") if u]
        args.models, args.only, args.plan_only, args.single_seed = "pacex2,emb", "", False, "3407"
        super().__init__(args)

    def save(self, *args):
        """Write to a side folder, then move: a file that exists is complete (a cut or a Drive copy never sees half a file)."""
        real, protocol = self.pred, args[0]
        self.pred = real.parent / (real.name + "_part")
        try:
            super().save(*args)
            (real / protocol).mkdir(parents=True, exist_ok=True)
            for f in sorted((self.pred / protocol).iterdir(), key=lambda f: f.suffix == ".pkl"):
                os.replace(f, real / protocol / f.name)
        finally:
            self.pred = real

    def units(self):
        out = []
        for u in self.units_:
            if u == "gates": out.append("GATES")
            elif u == "cbr": out += [f"{m}_cbr" for m in LIN]
            elif u == "base": out += LIN
            elif u == "id": out.append("PACEX2_ID")
            elif u == "distilbert": out.append("transformer")
            elif u.startswith("tx:"): out.append(u)
            else: raise SystemExit(f"unknown unit {u}")
        return out

    @staticmethod
    def outputs(u):
        return list(GATES) if u == "GATES" else [tx_key(u[3:])] if u.startswith("tx:") else [u]

    def fit_unit(self, u, seed, tr, va, Vt, Vv, mv, n_word):
        if u == "GATES":
            g = GateStudy(seed).fit(tr, Vt, va, Vv, n_word)
            return g, g.predict_all, {n: {"gate": json.dumps(w), "tau": g.tau[n]} for n, w in g.coefficients().items()}
        if u.endswith("_cbr"):
            m = CBRBaseline(u[:-4], seed, n_jobs=self.a.n_jobs).fit(tr, Vt, tr["label"].values)
            return m, (lambda d, v: {u: {"p": m.predict_proba(d, v)}}), {u: {"backend": str(m.backend)}}
        if u.startswith("tx:"):
            return self.fit_tx(u[3:], seed, tr, va)
        mod, pred = self.fit(u, seed, tr, va, Vt, Vv, mv, n_word)
        return mod, (lambda d, v: {u: pred(d, v)}), {u: {"backend": str(getattr(mod, "backend", u))}}

    def fit_tx(self, name, seed, tr, va):
        """Mixed precision (much faster on L4/A100); weights loaded in float32 whatever the checkpoint precision."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from src.models.transformer_baseline import TransformerBaseline
        torch.manual_seed(seed)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, dtype=torch.float32)
        except TypeError:
            model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, torch_dtype=torch.float32)
        old = os.environ.get("PACEX_FORCE_FP32", "0"); os.environ["PACEX_FORCE_FP32"] = "0"
        try:
            m = TransformerBaseline(name, seed=seed, epochs=self.a.tx_epochs, max_len=self.a.tx_max_len, batch=self.a.tx_batch,
                                    lr=self.a.tx_lr, model=model, tokenizer=AutoTokenizer.from_pretrained(name)).fit(tr, tr["label"].values, va)
        finally:
            os.environ["PACEX_FORCE_FP32"] = old
        k = tx_key(name)
        return m, (lambda d, v: {k: {"p": m.predict_proba(d)}}), {k: {"backend": name}}

    def run_job(self, protocol, seed, first_seed, fold, tr, va, tests):
        us = self.units(); t_first = next(iter(tests))
        for u in us:
            for n in self.outputs(u):
                self.plan += [{"protocol": protocol, "fold": t, "model": n, "seed": seed} for t in tests]
        todo = [u for u in us if not all(self.done(protocol, t, n, seed) for n in self.outputs(u) for t in tests)]
        if not todo or self.a.dry:
            return
        print(f"[{time.strftime('%d/%m %H:%M:%S')}] {protocol} {fold} s{seed}: train {len(tr)} tests {[(k, len(v)) for k, v in tests.items()]} -> {todo}", flush=True)
        only_tx = all(u.startswith("tx:") or u == "transformer" for u in todo)
        t0 = time.time(); mv = Vt = Vv = None; n_word = 0; Vte = {t: {} for t in tests}
        if not only_tx:
            mv = MultiView(self.cfg).fit(tr)
            Vt, Vv = self.views(mv, tr), self.views(mv, va)
            mv.cfg = {**mv.cfg, "features": {**mv.cfg["features"], "cache_views": False}}
            n_word = len(mv.text.word.vocabulary_)
            Vte = {t: self.views(mv, d) for t, d in tests.items()}
            print(f"   features {time.time() - t0:.0f}s", flush=True)
        for u in todo:
            mod = pred = None
            try:
                t1 = time.time()
                mod, pred, meta = self.fit_unit(u, seed, tr, va, Vt, Vv, mv, n_word)
                fit_s = time.time() - t1; f1 = {}
                for t, d in tests.items():
                    for n, o in pred(d, Vte[t]).items():
                        self.save(protocol, t, n, seed, d, o, {"fit_s": round(fit_s, 2), "train_n": len(tr), "prereg": self.prereg_sha, **meta[n]})
                        if t == t_first: f1[n] = self.rows[-1].get("f1", float("nan"))
                print(f"   {u:16s} fit {fit_s:6.0f}s  F1 " + " ".join(f"{n}={v:.4f}" for n, v in f1.items()), flush=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            pd.DataFrame(self.rows).to_csv(self.out, index=False)
            if self.emb is not None: self.emb.save()
            mod = pred = None; gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def run(self):
        for seed in [int(s) for s in self.a.seeds.split(",")]:
            for protocol in self.a.protocols.split(","):
                if protocol == "fused":
                    f = S.within_corpus(self.df, self.cfg, seed)
                    idx = _cap(f["train_idx"], self.df, self.a.cap, seed)
                    mod = self.ext[self.ext.source.isin(V.SPLIT)].reset_index(drop=True)
                    mtr, mva, mte = V.fused_split(mod, seed)
                    te = mod[mte].reset_index(drop=True)
                    self.run_job("fused", seed, seed, "fused", pd.concat([self.df.iloc[idx], mod[mtr]], ignore_index=True),
                                 pd.concat([self.df.iloc[f["val_idx"]], mod[mva]], ignore_index=True),
                                 {"modern_all": te, "zenodo_locked_test": self.df.iloc[f["test_idx"]].reset_index(drop=True)})
                    continue
                for s, f in folds_for(protocol, self.df, self.cfg, [seed]):
                    if f.get("skipped"): continue
                    fold = f["name"].replace("::", "__")
                    idx = _cap(f["train_idx"], self.df, self.a.cap, s)
                    self.run_job(protocol, s, s, fold, self.df.iloc[idx], self.df.iloc[f["val_idx"]], {fold: self.df.iloc[f["test_idx"]]})
        planf = self.pred / "plan.json"; planf.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(planf.read_text()) if planf.exists() else []
        planf.write_text(json.dumps([json.loads(x) for x in sorted({json.dumps(p, sort_keys=True) for p in old + self.plan})]))
        miss = [p for p in self.plan if not self.done(p["protocol"], p["fold"], p["model"], p["seed"])]
        print(f"planned {len(self.plan)} | missing {len(miss)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--protocols", default="within,fused,loco,temporal,campaign_holdout,loto")
    ap.add_argument("--seeds", default="3407"); ap.add_argument("--units", default="gates,cbr"); ap.add_argument("--cap", type=int, default=100000)
    ap.add_argument("--tag", default="r2"); ap.add_argument("--n_jobs", type=int, default=-1); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--emb_model", default="sentence-transformers/all-MiniLM-L6-v2"); ap.add_argument("--emb_batch", type=int, default=128)
    ap.add_argument("--tx_model", default="distilbert-base-uncased"); ap.add_argument("--tx_epochs", type=int, default=2)
    ap.add_argument("--tx_max_len", type=int, default=256); ap.add_argument("--tx_batch", type=int, default=32)
    ap.add_argument("--tx_lr", type=float, default=3e-5); ap.add_argument("--allow_missing", action="store_true")
    a = ap.parse_args()
    if a.tag in ("r1", "v21"): raise SystemExit("the extension never writes into the confirmatory results")
    ExtRunner(a).run()


if __name__ == "__main__":
    main()
