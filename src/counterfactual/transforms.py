"""Module 4 - controlled transformations for Cross-Corpus Evidence Consistency (CEC).

Three families with different *expected* model behaviour:

  MP   meaning-preserving formatting / benign lexical changes  -> prediction should NOT change
  EV   evasion-style obfuscations that keep the attack semantics -> prediction should NOT change (label unchanged)
  SEM  security-semantic edits that change the evidence         -> prediction SHOULD move in the stated direction

Training-time consistency (CEC regulariser) uses MP transforms only; EV transforms are held out for evaluation, so
robustness is never measured on a transformation family seen during training. Multilingual transformations need a
machine-translation model and are reported as PENDING when unavailable (never simulated).
Transformations operate on text only; nothing is rendered, fetched or executed.
"""
from __future__ import annotations

import random
import re

import pandas as pd

_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'()]+")
_SYN = {"hello": "hi", "hi": "hello", "thanks": "thank you", "regards": "best wishes", "team": "group",
        "meeting": "call", "tomorrow": "the next day", "please": "kindly", "document": "file", "today": "this day"}
_HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "i": "і"}  # Latin -> Cyrillic look-alikes
_ZW = "​"


def _apply(df: pd.DataFrame, fn_subject=None, fn_body=None) -> pd.DataFrame:
    out = df.copy()
    if fn_subject:
        out["subject"] = out["subject"].fillna("").map(fn_subject)
    if fn_body:
        out["body"] = out["body"].fillna("").map(fn_body)
        out["body_text"] = out["body_text"].fillna("").map(fn_body)
    return out


# ---------------------------------------------------------------- MP (meaning-preserving)
def mp_whitespace(df, rng):
    return _apply(df, fn_body=lambda t: re.sub(r" ", lambda m: "  " if rng.random() < 0.15 else " ", t) + "\n\n")


def mp_case(df, rng):
    return _apply(df, fn_subject=lambda s: s.upper() if rng.random() < 0.5 else s.lower())


def mp_html_wrap(df, rng):
    return _apply(df, fn_body=lambda t: f"<html><body><div>{t}</div></body></html>")


def mp_subject_prefix(df, rng):
    return _apply(df, fn_subject=lambda s: rng.choice(["Re: ", "Fwd: ", "FW: "]) + s)


def mp_footer(df, rng):
    return _apply(df, fn_body=lambda t: t + "\n\n" + rng.choice(["Sent from my phone", "-- \nBest", "Kind regards"]))


def mp_synonym(df, rng):
    def sub(t):
        return re.sub(r"\b(" + "|".join(_SYN) + r")\b", lambda m: _SYN.get(m.group(0).lower(), m.group(0))
                      if rng.random() < 0.7 else m.group(0), t, flags=re.I)
    return _apply(df, fn_body=sub)


# ---------------------------------------------------------------- EV (evasion, held out)
def ev_homoglyph(df, rng):
    def sub(t):
        return "".join(_HOMO.get(c, c) if c in _HOMO and rng.random() < 0.1 else c for c in t)

    def body(t):  # URLs are kept intact (changing a host would change security semantics)
        parts, last = [], 0
        for m in _URL.finditer(t):
            parts += [sub(t[last:m.start()]), m.group(0)]
            last = m.end()
        return "".join(parts + [sub(t[last:])])
    return _apply(df, fn_subject=sub, fn_body=body)


def ev_zero_width(df, rng):
    return _apply(df, fn_body=lambda t: re.sub(r"(\w{4,})", lambda m: m.group(0)[:2] + _ZW + m.group(0)[2:]
                                                if rng.random() < 0.2 else m.group(0), t))


def ev_url_obfuscation(df, rng):
    def obf(m):
        u = m.group(0)
        return rng.choice([re.sub(r"/([a-z]+)", lambda k: "/" + "".join(f"%{ord(ch):02X}" for ch in k.group(1)), u, count=1),
                           "https://bit.ly/" + "".join(rng.choice("abcdefghijk0123456789") for _ in range(7))])
    return _apply(df, fn_body=lambda t: _URL.sub(obf, t))


# ---------------------------------------------------------------- SEM (security-semantic)
def sem_inject_credential_lure(df, rng):
    """Legitimate -> add a credential lure and an IP-hosted link: phishing evidence SHOULD increase."""
    lure = " Your account will be suspended. Verify your password now at http://203.0.113.7/login ."
    return _apply(df, fn_body=lambda t: t + lure)


def sem_remove_links_and_urgency(df, rng):
    """Phishing -> strip URLs and urgency words: phishing evidence SHOULD decrease (or stay)."""
    urg = re.compile(r"(?i)\b(urgent|immediately|verify|suspend\w*|password|click|login|confirm)\b")
    return _apply(df, fn_body=lambda t: urg.sub("", _URL.sub("", t)))


FAMILIES = {
    "MP": {"whitespace": mp_whitespace, "case": mp_case, "html_wrap": mp_html_wrap,
           "subject_prefix": mp_subject_prefix, "footer": mp_footer, "synonym": mp_synonym},
    "EV": {"homoglyph": ev_homoglyph, "zero_width": ev_zero_width, "url_obfuscation": ev_url_obfuscation},
    "SEM": {"inject_lure_on_legit": sem_inject_credential_lure, "remove_evidence_on_phish": sem_remove_links_and_urgency},
}
MULTILINGUAL_STATUS = "PENDING: requires an offline MT model (e.g. MarianMT); not simulated."


def random_mp(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One random MP transform per e-mail (used by the CEC training regulariser)."""
    rng = random.Random(seed)
    fns = list(FAMILIES["MP"].values())
    parts = []
    assign = [rng.randrange(len(fns)) for _ in range(len(df))]
    for k, fn in enumerate(fns):
        idx = [i for i, a in enumerate(assign) if a == k]
        if idx:
            parts.append(fn(df.iloc[idx], rng))
    return pd.concat(parts).loc[df.index]
