"""Shared inputs of the fast extension run: message table, folds, per-message features, queue.

ALL = development pool followed by the modern sources. Every fold is a set of row numbers of ALL, so features that do
not depend on the training rows are computed once per message.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
META = ["label", "source", "semantic_class", "year", "uid", "origin", "campaign_id", "group"]
_G: dict = {}


def cap_rows(idx, camp_all, cap, seed):
    """Same rows in the same order as src.evaluation.experiments._cap, without its loop over all messages."""
    if not cap or len(idx) <= cap:
        return idx
    camp = camp_all[idx]; u, inv, cnt = np.unique(camp, return_inverse=True, return_counts=True)
    g = np.random.RandomState(seed).permutation(u); pos = np.searchsorted(u, g); k = int(np.searchsorted(np.cumsum(cnt[pos]), cap)) + 1
    by = np.argsort(inv, kind="stable"); start = np.r_[0, np.cumsum(cnt)]
    return np.concatenate([idx[by[start[j]:start[j + 1]]] for j in pos[:k]])


class Pool:
    def __init__(self, config: str, cap: int = 100000, texts: bool = False):
        import sys
        sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
        import run_all as R
        import run_v21 as V
        import src.features.multiview as MV
        from run_v2 import slim
        from src.preprocessing import splits as S
        from src.utils import P, load_config
        self.V, self.S = V, S; self.cfg = load_config(config); self.cap = cap
        MV.MAX_CHARS = self.cfg["features"].get("max_chars", MV.MAX_CHARS); S.configure(self.cfg)
        self.dev = slim(R._data(self.cfg)).reset_index(drop=True); self.ext_all = V.load_external(P(self.cfg, "processed"))
        self.mod = self.ext_all[self.ext_all.source.isin(V.SPLIT)].reset_index(drop=True); self.n = len(self.dev)
        self.proc = P(self.cfg, "processed"); self.camp = self.dev["campaign_id"].values
        self.all = pd.concat([self.dev, self.mod], ignore_index=True); gc.collect()
        self.text = MV.text_of(self.all).tolist() if texts else None
        for c in META:
            if c not in self.all: self.all[c] = np.nan if c == "year" else None
        self.prereg = hashlib.sha256((ROOT / "configs/preregistration_v21.yaml").read_bytes()).hexdigest()[:16]

    def drop_texts(self):
        """Folds and labels need no text: free the memory before the experts are started."""
        keep = [c for c in ("source", "label", "campaign_id", "near_dup_cluster", "h_norm", "u_idx", "date", "semantic_class") if c in self.dev]
        self.dev = self.dev[keep]; self.all = self.all[META]; self.mod = self.mod[[c for c in self.mod if c not in ("body", "body_text", "subject")]]
        self.text = self.ext_all = None; gc.collect()

    def folds(self, protocol: str, seed: int, only: str = "") -> list[dict]:
        """[{protocol, seed, fold, tr, va, tests: {name: rows}}]; same rows as tools/run_ext.py."""
        S, df, cfg = self.S, self.dev, self.cfg; out = []
        if protocol == "fused":
            f = S.within_corpus(df, cfg, seed); mtr, mva, mte = self.V.fused_split(self.mod, seed)
            return [dict(protocol=protocol, seed=seed, fold="fused", tr=np.r_[cap_rows(f["train_idx"], self.camp, self.cap, seed), self.n + np.where(mtr)[0]],
                         va=np.r_[f["val_idx"], self.n + np.where(mva)[0]], tests={"modern_all": self.n + np.where(mte)[0], "zenodo_locked_test": f["test_idx"]})]
        if protocol == "within": fs = [S.within_corpus(df, cfg, seed)]
        elif protocol == "loco": fs = S.leave_one_corpus_out(df, cfg, seed)
        elif protocol == "temporal": fs = S.temporal(df, cfg, seed)
        elif protocol == "campaign_holdout": fs = S.campaign_holdout(df, cfg, seed)
        elif protocol == "loto": fs = S.leave_one_threat_out(df, cfg, seed)
        elif protocol == "loto_pairs":                        # unseen phishing corpus with every other corpus of legitimate mail (R17)
            fs = []; usual = S.THREAT_PAIRS["Nazario"]
            for neg in S.binary_sources(df):
                if neg == usual: continue
                c = {**cfg, "splits": {**cfg["splits"], "threat_holdout_pairs": {"Nazario": neg}}}
                fs += [{**f, "name": f"loto__Nazario__{neg}"} for f in S.leave_one_threat_out(df, c, seed)]
        else: raise ValueError(protocol)
        for f in fs:
            name = f["name"].replace("::", "__")
            out.append(dict(protocol=protocol, seed=seed, fold=name, tr=cap_rows(f["train_idx"], self.camp, self.cap, seed), va=f["val_idx"], tests={name: f["test_idx"]}))
        return out

    def path(self, tag, protocol, fold, model, seed) -> Path:
        return ROOT / f"predictions_{tag}" / protocol / f"{fold}__{model}__s{seed}.pkl"

    def save(self, tag, protocol, fold, model, seed, rows, out: dict, meta: dict):
        """Write beside, then rename: a file that exists is complete."""
        d = self.all.iloc[rows]; rec = pd.DataFrame({"y": d.label.values.astype(int), "p": out["p"], "source": d.source.values, "semantic_class": d.semantic_class.values,
                                                     "year": d.year.values, "uid": d.uid.values, "origin": d.origin.values, **{k: v for k, v in out.items() if k != "p"}})
        f = self.path(tag, protocol, fold, model, seed); f.parent.mkdir(parents=True, exist_ok=True); part = ROOT / f"predictions_{tag}_part"; part.mkdir(exist_ok=True)
        tmp = part / f"{protocol}__{f.name}"; rec.to_pickle(tmp); (f.parent / (f.stem + ".meta.json")).write_text(json.dumps({"prereg": self.prereg, "engine": "fast", **meta})); os.replace(tmp, f)


# ---------------------------------------------------------------------------------------- features of single messages
def _rowwise(a):
    from src.features.multiview import metadata_view, structural, url_view
    from src.models.pacex2 import security_cues
    d = _G["df"].iloc[a[0]:a[1]]; (s, _), (u, ua), (m, ma) = structural(d), url_view(d), metadata_view(d)
    return security_cues(d), s, u, ua, m, ma


def rowwise(df: pd.DataFrame, workers: int) -> dict:
    _G["df"] = df; cut = np.linspace(0, len(df), max(1, min(6 * workers, len(df) // 200 + 1)) + 1).astype(int)
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as ex:
        r = list(ex.map(_rowwise, list(zip(cut[:-1], cut[1:]))))
    _G.clear()
    return dict(zip(("cues", "struct", "url", "url_a", "meta", "meta_a"), (np.concatenate(x) for x in zip(*r))))


def embeddings(pool: Pool, texts: list, model_name: str, batch: int = 256) -> np.ndarray:
    """Sentence embeddings of r1 (same cache); a message that is not in the cache is encoded."""
    from src.features.embeddings import _key
    stem = pool.proc / "embeddings" / f"emb_{model_name.replace('/', '__')}_256"
    keys = [_key(t) for t in texts]; pos = {}; mat = None
    if Path(f"{stem}.npy").exists() and Path(f"{stem}.keys.json").exists():
        mat = np.load(f"{stem}.npy"); pos = {k: i for i, k in enumerate(json.loads(Path(f"{stem}.keys.json").read_text()))}
    miss = [i for i, k in enumerate(keys) if k not in pos]
    print(f"   embeddings: {len(keys) - len(miss)} from the r1 cache, {len(miss)} to encode", flush=True)
    new = None
    if miss:
        from src.features import embeddings as EM
        new = EM.TextEmbedder(model_name, max_len=256, batch=batch).encode_texts([texts[i] for i in miss])
    E = np.empty((len(keys), (mat if mat is not None else new).shape[1]), np.float32); hit = [i for i, k in enumerate(keys) if k in pos]
    if hit: E[hit] = mat[[pos[keys[i]] for i in hit]]
    if miss: E[miss] = new
    return E


def prepare(pool: Pool, out: Path, workers: int, emb_model: str) -> None:
    """Everything that is computed once per message. Kept on the local disk; skipped when it is already there."""
    from src.fast import ngrams
    f = pool.cfg["features"]; out.mkdir(parents=True, exist_ok=True)
    sig = json.dumps([len(pool.all), hashlib.sha1("".join(pool.all.uid.astype(str)).encode()).hexdigest(), f["word_ngram"], f["char_ngram"], f.get("char_max_chars"), f.get("max_chars"), emb_model])
    ok = out / "done.json"
    if ok.exists() and ok.read_text() == sig:
        print("   per-message features: already prepared", flush=True); return
    t0 = time.time(); np.savez(out / "row.npz", **rowwise(pool.all, workers)); print(f"   cues, structure, URL, metadata: {time.time() - t0:.0f} s", flush=True)
    t0 = time.time(); np.save(out / "emb.npy", embeddings(pool, pool.text, emb_model))
    from src.features.multiview import text_of
    x = pool.ext_all; np.save(out / "emb_ext.npy", embeddings(pool, text_of(x).tolist(), emb_model)); x[[c for c in ("uid", "source", "label", "group") if c in x]].to_pickle(out / "ext_meta.pkl"); pool.all[["uid", "source", "label", "campaign_id"]].to_pickle(out / "all_meta.pkl"); print(f"   embeddings: {time.time() - t0:.0f} s", flush=True)
    c = f.get("char_max_chars")
    for name, tx, kw in [("word", pool.text, dict(ngram_range=tuple(f["word_ngram"]), strip_accents="unicode")),
                         ("char", [t[:c] for t in pool.text] if c else pool.text, dict(analyzer="char_wb", ngram_range=tuple(f["char_ngram"]))),
                         ("base", pool.text, dict(ngram_range=(1, 2)))]:
        t0 = time.time(); ngrams.build(tx, name, out, workers, **kw); print(f"   n-grams ({name}): {time.time() - t0:.0f} s", flush=True)
    ok.write_text(sig)


def queue(which: str, pool: Pool | None = None) -> list[tuple]:
    """(priority group, protocol, seed, units). Most informative first, so that a run stopped early is still useful."""
    A, B, C = 3407, (777, 1234), (101, 2027); shift = ("temporal", "campaign_holdout", "loco")
    if which == "cpu":
        q = [("1 novelty, CBR baselines (seed 3407)", p, A, "gates,cbr") for p in ("fused", *shift, "within", "loto")]
        q += [("2 novelty, CBR baselines (other seeds)", p, s, "gates,cbr") for s in B for p in ("fused", "within")]
        q += [("3 three seeds for the shift protocols", p, s, "gates,cbr,base,id") for s in B for p in shift]
        q += [("4 unseen phishing, other legitimate corpora", "loto_pairs", A, "gates,cbr,base")]
        q += [("5 new seeds, grouped split", "within", s, "gates,id,base") for s in C]
        q += [("6 three seeds for LOTO", "loto", s, "gates,cbr,base,id") for s in B]
        q += [("7 five seeds for the shift protocols", p, s, "gates,cbr,base,id") for s in C for p in shift]
        return q
    q = [("0 mixed precision check", "temporal", A, "transformer_amp")]
    q += [("1 DistilBERT, three seeds", p, s, "transformer") for p in ("temporal", "campaign_holdout") for s in B] + [("1 DistilBERT, three seeds", "loco", s, "transformer") for s in B]
    q += [("2 DistilBERT, new seeds", "within", s, "transformer") for s in C]
    q += [("3 RoBERTa-base", p, A, "tx_roberta-base") for p in ("fused", "temporal", "campaign_holdout", "within", "loco")]
    q += [("4 DistilBERT, LOTO", "loto", s, "transformer") for s in B] + [("4 RoBERTa-base, LOTO", "loto", A, "tx_roberta-base")]
    return q
