"""n-gram counts computed once for the whole pool, then cut to the training rows of each fold.

scikit-learn reads every text again for every fold. Here each text is read once: the counts of all n-grams seen in at
least two messages are stored, and `Counts.fit(rows)` applies the rules of TfidfVectorizer (min_df, max_features,
alphabetical order, sublinear tf, idf of the training rows, l2 norm) to a set of rows. A term seen in one message of the
pool can never reach min_df = 2 in a fold, so nothing that a fold could use is lost. tests/test_fast.py compares the
result with TfidfVectorizer.
"""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

_G: dict = {}


def _shard(a):
    name, i, lo, hi, kw, tmp = a
    v = CountVectorizer(dtype=np.float32, **kw); X = v.fit_transform(_G["texts"][name][lo:hi]).tocsr()
    terms = np.empty(len(v.vocabulary_), dtype=object)
    for t, j in v.vocabulary_.items():
        terms[j] = t
    np.savez(f"{tmp}/{name}_{i}.npz", indices=X.indices.astype(np.int32), indptr=X.indptr.astype(np.int64), data=X.data.astype(np.uint16),
             h=pd.util.hash_array(terms, categorize=False), df=np.bincount(X.indices, minlength=len(terms)).astype(np.int32))
    with open(f"{tmp}/{name}_{i}.pkl", "wb") as f:
        pickle.dump(terms.tolist(), f, protocol=5)
    return i


def _remap(a):
    name, i, tmp = a
    z = np.load(f"{tmp}/{name}_{i}.npz"); g = _G["gid"][i]; ind = g[z["indices"]]; ok = ind >= 0
    ptr = np.r_[0, np.cumsum(ok)][z["indptr"]]
    X = sp.csr_matrix((z["data"][ok], ind[ok].astype(np.int32), ptr), shape=(len(ptr) - 1, _G["n"])); X.sort_indices()
    np.savez(f"{tmp}/{name}_{i}_m.npz", indices=X.indices, lens=np.diff(X.indptr), data=X.data)
    return i


def build(texts: list, name: str, out: Path, workers: int, **kw) -> None:
    """Counts of every n-gram present in at least two texts, columns in alphabetical order. Written to out/name_*.npy."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); tmp = out / f"tmp_{name}"; tmp.mkdir(exist_ok=True)
    _G["texts"] = {name: texts}; n = len(texts); k = max(1, min(4 * workers, n // 200 + 1)); cut = np.linspace(0, n, k + 1).astype(int); ctx = get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        list(ex.map(_shard, [(name, i, cut[i], cut[i + 1], kw, str(tmp)) for i in range(k)]))
    H = [np.load(tmp / f"{name}_{i}.npz") for i in range(k)]; hs = [z["h"] for z in H]; dfs = [z["df"] for z in H]
    u, inv = np.unique(np.concatenate(hs), return_inverse=True); df = np.bincount(inv, weights=np.concatenate(dfs)).astype(np.int64)
    parts = np.split(inv, np.cumsum([len(h) for h in hs])[:-1]); keep = df >= 2; rep = np.empty(len(u), dtype=object); seen = np.zeros(len(u), bool)
    for i, p in enumerate(parts):
        with open(tmp / f"{name}_{i}.pkl", "rb") as f:
            t = np.array(pickle.load(f), dtype=object)
        new = ~seen[p] & keep[p]; rep[p[new]] = t[new]; seen[p[new]] = True; old = keep[p] & ~new
        if not (rep[p[old]] == t[old]).all():
            raise RuntimeError("hash collision between two n-grams")
    kept = np.where(keep)[0]; strings = rep[kept].tolist(); order = np.array(sorted(range(len(kept)), key=strings.__getitem__), dtype=np.int64)
    col = np.full(len(u), -1, np.int64); col[kept[order]] = np.arange(len(kept)); _G["gid"] = [col[p] for p in parts]; _G["n"] = len(kept)
    del rep, strings, inv, H
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        list(ex.map(_remap, [(name, i, str(tmp)) for i in range(k)]))
    M = [np.load(tmp / f"{name}_{i}_m.npz") for i in range(k)]
    np.save(out / f"{name}_indices.npy", np.concatenate([z["indices"] for z in M])); np.save(out / f"{name}_data.npy", np.concatenate([z["data"] for z in M]))
    np.save(out / f"{name}_indptr.npy", np.r_[0, np.cumsum(np.concatenate([z["lens"] for z in M]).astype(np.int64))])
    (out / f"{name}_n.txt").write_text(str(len(kept)))
    for f in tmp.iterdir():
        os.remove(f)
    tmp.rmdir(); _G.clear()


def take_rows(X: sp.csr_matrix, rows) -> sp.csr_matrix:
    return X[np.asarray(rows)]


class Counts:
    """Stored counts of one view (word, char, ...)."""

    def __init__(self, out: Path, name: str):
        self.i = np.load(Path(out) / f"{name}_indices.npy"); self.d = np.load(Path(out) / f"{name}_data.npy")
        self.p = np.load(Path(out) / f"{name}_indptr.npy"); self.n = int((Path(out) / f"{name}_n.txt").read_text())

    def rows(self, r: np.ndarray, cmap: np.ndarray | None = None, ncol: int | None = None) -> sp.csr_matrix:
        """Rows r, with columns renamed by cmap (-1: dropped). cmap is increasing, so indices stay sorted."""
        r = np.asarray(r, np.int64); ln = self.p[r + 1] - self.p[r]; ptr = np.r_[0, np.cumsum(ln)]
        pos = np.repeat(self.p[r] - ptr[:-1], ln) + np.arange(ptr[-1]); ind = self.i[pos]; dat = self.d[pos]
        if cmap is not None:
            ind = cmap[ind]; ok = ind >= 0; ptr = np.r_[0, np.cumsum(ok)][ptr]; ind, dat = ind[ok], dat[ok]
        X = sp.csr_matrix((dat.astype(np.float32), ind.astype(np.int32), ptr), shape=(len(r), self.n if cmap is None else ncol)); X.has_sorted_indices = True
        return X

    def fit(self, rows: np.ndarray, min_df: int, max_features: int, dtype=np.float32) -> "Tfidf":
        X = self.rows(rows); df = np.bincount(X.indices, minlength=self.n); mask = df >= min_df
        if mask.sum() > max_features:                    # same rule and same tie order as scikit-learn
            tf = np.bincount(X.indices, weights=X.data, minlength=self.n).astype(dtype)
            top = (-tf[mask]).argsort()[:max_features]; m = np.zeros(self.n, bool); m[np.where(mask)[0][top]] = True; mask = m
        return Tfidf(self, mask, dtype).fit(X)


class Tfidf:
    def __init__(self, counts: Counts, mask: np.ndarray, dtype):
        self.c, self.dtype, self.ncol = counts, dtype, int(mask.sum())
        self.cmap = np.full(counts.n, -1, np.int32); self.cmap[mask] = np.arange(self.ncol, dtype=np.int32); self.cols = np.where(mask)[0]

    def fit(self, X):
        ind = self.cmap[X.indices]; ok = ind >= 0; ptr = np.r_[0, np.cumsum(ok)][X.indptr]
        Y = sp.csr_matrix((X.data[ok].astype(self.dtype), ind[ok], ptr), shape=(X.shape[0], self.ncol)); Y.has_sorted_indices = True
        self.t = TfidfTransformer(sublinear_tf=True).fit(Y); self.train = self.t.transform(Y, copy=False)
        return self

    def rows(self, r) -> sp.csr_matrix:
        return self.t.transform(self.c.rows(r, self.cmap, self.ncol).astype(self.dtype), copy=False)
