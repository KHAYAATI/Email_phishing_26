"""Tests of the extension (tag r2): gates, campaign folds, CBR baselines, cluster bootstrap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def _toy(seed=1, n=80):
    from src.features.multiview import MultiView
    rng = np.random.RandomState(seed); rows = []
    for k, c in enumerate("ABCDE"):
        for i in range(n):
            y = i % 2
            body = ("verify your account password urgent click here " if y else "meeting notes attached see agenda ") + f"tok{c} " + \
                   " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "verify", "agenda"], 8))
            rows.append({"source": c, "subject": "hi", "body": body, "body_text": body, "sender": "a@b.com", "receiver": "c@d.com", "date": "",
                         "label": y, "semantic_class": "x", "campaign_id": 1000 * k + i // 4, "uid": f"{c}{i}", "group": f"g{i // 2}" if c == "E" else None})
    df = pd.DataFrame(rows)
    cfg = {"features": {"word_ngram": [1, 2], "char_ngram": [3, 4], "min_df": 1, "max_features_word": 2000, "max_features_char": 2000,
                        "svd_dim": 8, "max_chars": 500, "cache_views": False}}
    mv = MultiView(cfg).fit(df); V = mv.transform(df)
    E = rng.normal(size=(len(df), 16)) + 0.7 * df.label.values[:, None]
    V["emb"] = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)
    return df, V, len(mv.text.word.vocabulary_)


def test_reference_gate_reproduces_pacex2_and_the_two_static_ablations():
    from src.models.pacex2 import PACEX2, V2Config
    from src.models.pacex2_gates import GateStudy
    df, V, nw = _toy()
    g = GateStudy(3).fit(df, V, df, V, nw); out = g.predict_all(df, V)
    ref = PACEX2(V2Config(), 3).fit(df, V, df, V, nw)
    assert np.allclose(out["PACEX2"]["p"], ref.predict(df, V)["p"], atol=1e-8)
    assert abs(g.tau["PACEX2"] - ref.tau) < 1e-8
    # the `random` stack of r1 is a gate without any novelty term: identical to G_rand_static
    r = PACEX2(V2Config(stacking="random"), 3).fit(df, V, df, V, nw).predict(df, V)["p"]
    assert np.allclose(out["G_rand_static"]["p"], r, atol=1e-8)


def test_static_gate_ignores_novelty_and_full_gate_uses_it():
    from src.models.pacex2_gates import GateStudy
    df, V, nw = _toy()
    g = GateStudy(3).fit(df, V, df, V, nw); S, nov = g._scores(df, V)
    assert np.array_equal(g.g["G_both_static"].proba(S, nov), g.g["G_both_static"].proba(S, nov + 5))
    assert not np.allclose(g.g["PACEX2"].proba(S, nov), g.g["PACEX2"].proba(S, nov + 5))
    assert set(g.coefficients()["G_both_static"]) == set(g.active)


def test_campaign_folds_keep_families_together():
    from sklearn.model_selection import GroupKFold
    from src.models.pacex2_gates import campaign_groups
    df, _, _ = _toy(); c = campaign_groups(df)
    assert all(v.startswith("g:E") for v in c[df.source == "E"]) and all(v.startswith("c:") for v in c[df.source != "E"])
    for tr, te in GroupKFold(3).split(df, df.label, c):
        assert not set(c[tr]) & set(c[te])


def test_cbr_baselines_differ_only_by_weights():
    from run_ext import CBRBaseline
    from src.models.baselines import Baseline
    df, V, _ = _toy(); y = df.label.values
    for m in ("mnb", "logreg", "linsvm", "tfidf_word", "gbm"):
        a = Baseline(m, 0).fit(df, V, y).predict_proba(df, V); b = CBRBaseline(m, 0).fit(df, V, y, power=0.0).predict_proba(df, V)
        assert np.allclose(a, b, atol=1e-6), m                         # power 0 = equal weights = the baseline of r1


def test_cluster_bootstrap_equals_message_bootstrap_for_singletons_and_widens_with_clusters():
    import cluster_bootstrap as C
    rng = np.random.RandomState(0); n = 4000
    y = np.repeat(rng.randint(0, 2, n // 20), 20); flip = np.repeat(rng.rand(n // 20) < .1, 20)
    A = pd.DataFrame({"uid": [str(i) for i in range(n)], "y": y, "p": np.where(flip, 1 - y, y).astype(float)})
    B = A.assign(p=np.where(np.repeat(rng.rand(n // 20) < .2, 20), 1 - y, y).astype(float))
    one = pd.Series([f"s{i}" for i in range(n)], index=A.uid); fam = pd.Series([f"f{i // 20}" for i in range(n)], index=A.uid)
    r1 = C.compare([(A, B)], C.f1, C.prep_f1, one, 400); r2 = C.compare([(A, B)], C.f1, C.prep_f1, fam, 400)
    assert abs(r1["design_effect"] - 1) < 1e-9 and r2["design_effect"] > 8 and abs(r1["delta"] - r2["delta"]) < 1e-12
