"""Module 3 - Multiview evidence extraction (text, structure, URL, metadata). Graph evidence lives in src/graphs.

Every extractor is fitted on TRAIN rows only and returns (matrix, availability_mask). Missing modalities give an
all-zero block and availability 0: metadata absent from a corpus is never imputed or fabricated. Forbidden
provenance columns (source, uid, hashes, file names, raw dates) never reach any extractor.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.utils import parse_dates

_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'()]+")
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_FREEMAIL = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "mail.com", "gmx.com", "yandex.ru"}
_URGENCY = re.compile(r"(?i)\b(urgent|immediately|verify|suspend|locked|confirm|password|account|click|login|"
                      r"update|security|unusual|limited|expire|winner|prize|bank|invoice|payment)\b")


MAX_CHARS = 5000


def text_of(df: pd.DataFrame) -> pd.Series:
    return (df["subject"].fillna("").astype(str) + " \n " + df["body_text"].fillna("").astype(str)).str.slice(0, MAX_CHARS)


class TextView:
    def __init__(self, cfg: dict):
        f = cfg["features"]
        self.word = TfidfVectorizer(ngram_range=tuple(f["word_ngram"]), min_df=f["min_df"], max_features=f["max_features_word"],
                                    sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(f["char_ngram"]), min_df=f["min_df"],
                                    max_features=f["max_features_char"], sublinear_tf=True, dtype=np.float32)
        self.char_chars = f.get("char_max_chars")      # character n-grams read only the first N characters (memory)
        self.svd = TruncatedSVD(n_components=f["svd_dim"], random_state=0)
        self.scaler = StandardScaler()

    def _ct(self, t):
        return t.str.slice(0, self.char_chars) if self.char_chars else t

    def fit(self, df: pd.DataFrame):
        t = text_of(df)
        X = sp.hstack([self.word.fit_transform(t), self.char.fit_transform(self._ct(t))]).tocsr()
        k = min(self.svd.n_components, X.shape[1] - 1, X.shape[0] - 1)
        self.svd.n_components = max(2, k)
        self.scaler.fit(self.svd.fit_transform(X))
        return self

    def sparse(self, df: pd.DataFrame) -> sp.csr_matrix:
        t = text_of(df)
        return sp.hstack([self.word.transform(t), self.char.transform(self._ct(t))]).tocsr()

    def dense(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self.svd.transform(self.sparse(df)))


def structural(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    b = df["body"].fillna(""); s = df["subject"].fillna(""); bt = df["body_text"].fillna("")
    X = np.column_stack([
        np.log1p(s.str.len()), np.log1p(bt.str.len()), np.log1p(bt.str.split().str.len().fillna(0)),
        b.str.contains(r"(?i)<html|<body|<table|<a\s", regex=True).astype(float),
        b.str.count(r"(?i)<a\s") , b.str.count(r"(?i)<form|<input|<iframe|<script"),
        s.str.count(r"[A-Z]") / (s.str.len() + 1), bt.str.count("!") / (bt.str.len() + 1),
        bt.str.count(r"\$|€|£") , bt.map(lambda t: len(_URGENCY.findall(t))) / (bt.str.split().str.len().fillna(0) + 1),
        s.str.match(r"(?i)^(re|fw|fwd):").astype(float),
        bt.str.count(r"[^\x00-\x7f]") / (bt.str.len() + 1),
    ])
    return np.nan_to_num(X.astype(float)), np.ones(len(df))


def _host(u: str) -> str:
    try:
        return (urlsplit(u if "://" in u else "http://" + u).hostname or "").lower()
    except ValueError:
        return ""


def url_view(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rows, avail = [], []
    for body in df["body"].fillna(""):
        urls = _URL.findall(body)
        if not urls:
            rows.append(np.zeros(12)); avail.append(0.0); continue
        hosts = [_host(u) for u in urls]
        L = np.array([len(u) for u in urls], float)
        rows.append(np.array([
            np.log1p(len(urls)), np.log1p(L.mean()), np.log1p(L.max()),
            np.mean([bool(_IP.match(h)) for h in hosts]),
            np.mean(["@" in u for u in urls]), np.mean(["%" in u for u in urls]),
            np.mean(["xn--" in h for h in hosts]),                                  # punycode
            np.mean([any(ord(c) > 127 for c in h) for h in hosts]),                # non-ASCII host (homograph)
            np.mean([bool(re.search(r"[a-z]\d|\d[a-z]", h.split(".")[0] if h else "")) for h in hosts]),  # digit/letter mix
            np.mean([h.count(".") for h in hosts]), len(set(hosts)) / len(hosts),
            np.mean([u.lower().startswith("https") for u in urls]),
        ])); avail.append(1.0)
    return np.vstack(rows), np.array(avail)


def metadata_view(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    sender = df["sender"] if "sender" in df else pd.Series([None] * n, index=df.index)
    receiver = df["receiver"] if "receiver" in df else pd.Series([None] * n, index=df.index)
    date = parse_dates(df["date"]) if "date" in df else pd.Series([pd.NaT] * n, index=df.index)   # row-wise: batch-independent
    rows, avail = [], []
    for snd, rcv, d, body in zip(sender, receiver, date, df["body"].fillna("")):
        has_s = isinstance(snd, str) and "@" in snd
        has_d = d is not pd.NaT and not pd.isna(d)
        if not (has_s or has_d or isinstance(rcv, str)):
            rows.append(np.zeros(9)); avail.append(0.0); continue
        dom = snd.split("@")[-1].strip(" >").lower() if has_s else ""
        url_doms = {_host(u).split(".")[-2] if _host(u).count(".") >= 1 else _host(u) for u in _URL.findall(body)}
        sdom_core = dom.split(".")[-2] if dom.count(".") >= 1 else dom
        rows.append(np.array([
            float(has_s), float(dom in _FREEMAIL), np.log1p(len(dom)), float(bool(re.search(r"\d", dom))),
            float(bool(url_doms) and has_s and sdom_core not in url_doms),          # sender/link domain mismatch
            np.log1p(str(rcv).count("@")) if isinstance(rcv, str) else 0.0,
            float(has_d), (d.hour / 23.0) if has_d else 0.0, (d.weekday() / 6.0) if has_d else 0.0,
        ])); avail.append(1.0)
    return np.vstack(rows), np.array(avail)


class MultiView:
    """Fits all views on train and transforms any split. Dense numeric views are standardised on train."""

    def __init__(self, cfg: dict):
        global MAX_CHARS
        MAX_CHARS = cfg["features"].get("max_chars", MAX_CHARS)
        self.cfg = cfg
        self._cache = {}
        self.text = TextView(cfg)
        self.scalers = {k: StandardScaler() for k in ("struct", "url", "meta")}

    def fit(self, df: pd.DataFrame):
        self.text.fit(df)
        for k, (X, _) in self._raw(df).items():
            self.scalers[k].fit(X)
        return self

    def _raw(self, df):
        return {"struct": structural(df), "url": url_view(df), "meta": metadata_view(df)}

    def transform(self, df: pd.DataFrame) -> dict:
        key = None
        if self.cfg["features"].get("cache_views", True):
            # content-based key: identical rows with modified text (e.g. CEC transforms) never collide
            key = (len(df), int(pd.util.hash_pandas_object(df[["subject", "body", "body_text"]].astype(str), index=False).sum()))
            if key in self._cache:
                return self._cache[key]
        out = self._transform(df)
        if key is not None:
            self._cache[key] = out
        return out

    def _transform(self, df: pd.DataFrame) -> dict:
        out = {"text_sparse": self.text.sparse(df), "text": (self.text.dense(df), np.ones(len(df)))}
        for k, (X, a) in self._raw(df).items():
            Z = self.scalers[k].transform(X) * a[:, None]  # unavailable -> exactly zero after scaling
            out[k] = (np.nan_to_num(Z), a)
        return out
