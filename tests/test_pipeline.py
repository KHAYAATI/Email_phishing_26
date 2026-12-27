"""Unit tests (pytest -q). They use small synthetic inputs and test *mechanics*, not scientific results."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.utils import ROOT, load_config, sha256_text


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = load_config(ROOT / "configs" / "project.yaml")
    c["project"]["smoke"] = True
    base = tmp_path_factory.mktemp("out")              # tests never write into results/ or smoke_run/
    c["paths"] = {k: str(base / k) for k in c["paths"]}
    c["features"].update({"svd_dim": 16, "min_df": 1})
    return c


@pytest.fixture(scope="module")
def data(cfg, tmp_path_factory):
    from src.acquisition.synthetic import make_corpora
    from src.leakage.audit import run_audit
    from src.provenance.engine import build
    files = make_corpora(tmp_path_factory.mktemp("raw"), n=150)
    df = build(cfg, files)
    df, _ = run_audit(cfg, df)
    return df


# ------------------------------------------------------------------ provenance
def test_hash_is_deterministic():
    assert sha256_text("abc") == sha256_text("abc") != sha256_text("abd")


def test_label_mapping():
    from src.provenance.engine import map_label
    y, info = map_label(pd.Series(["phishing", "Safe Email", "1", "0", "spam", "ham", "???"]))
    assert y.tolist()[:6] == [1, 0, 1, 0, 1, 0] and np.isnan(y.iloc[6])
    assert info["mapping"]["???"] == "INVALID"


def test_schema_discovery():
    from src.provenance.engine import discover_schema
    m = discover_schema(pd.DataFrame(columns=["Subject", "Email Text", "Email Type"]))
    assert m.get("subject") == "Subject" and m.get("label") == "Email Type"


# ------------------------------------------------------------------ leakage
def test_minhash_detects_near_duplicates():
    from src.leakage.audit import MinHasher
    mh = MinHasher(128, 5)
    a = "your account has been suspended please verify your password at the link below today " * 3
    b = a.replace("today", "tonight")
    c = "minutes of the quarterly budget meeting are attached for review by the finance team " * 3
    assert (mh.signature(a) == mh.signature(b)).mean() > 0.7
    assert (mh.signature(a) == mh.signature(c)).mean() < 0.2


def test_normalisation_collapses_formatting():
    from src.leakage.audit import normalise
    assert normalise("Hi", "<p>Click   http://EVIL.com/a/123?x=9</p>") == normalise("hi", "Click http://evil.com/a/456")


def test_audit_columns(data):
    for c in ("h_norm", "near_dup_cluster", "campaign_id"):
        assert c in data


def test_slci_extremes():
    from src.leakage.audit import source_label_confound
    d = pd.DataFrame({"source": ["a"] * 10 + ["b"] * 10, "label": [1] * 10 + [0] * 10})
    assert source_label_confound(d)["SLCI"] == pytest.approx(1.0)
    d2 = pd.DataFrame({"source": ["a", "a", "b", "b"] * 5, "label": [0, 1] * 10})
    assert source_label_confound(d2)["SLCI"] == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ splits
def test_split_disjointness_and_groups(cfg, data):
    from src.preprocessing.splits import check_fold, leave_one_corpus_out, within_corpus
    f = within_corpus(data, cfg, 42)
    chk = check_fold(data, f)
    assert all(v == 0 for v in chk["row_overlap"].values())
    assert all(v == 0 for v in chk["groups_crossing_train_test"].values())
    for fold in leave_one_corpus_out(data, cfg, 42):
        c = check_fold(data, fold)
        assert c["row_overlap"]["train_test"] == 0
        assert c["groups_crossing_train_test"].get("campaign_id", 0) == 0
        held = fold["meta"]["held_out"]
        assert data.iloc[fold["test_idx"]]["label"].nunique() == 2          # binary test corpora only
        assert (data.iloc[fold["train_idx"]]["source"] != held).all()


def test_locked_test_independent_of_seed(cfg, data):
    from src.preprocessing.splits import within_corpus
    assert np.array_equal(np.sort(within_corpus(data, cfg, 1)["test_idx"]), np.sort(within_corpus(data, cfg, 2)["test_idx"]))


# ------------------------------------------------------------------ features
def test_train_only_fitting_and_forbidden_columns(cfg, data):
    from src.features.multiview import MultiView
    tr, te = data.iloc[:300], data.iloc[300:400]
    mv = MultiView(cfg).fit(tr)
    vocab = set(mv.text.word.vocabulary_)
    _ = mv.transform(te)
    assert set(mv.text.word.vocabulary_) == vocab                          # transform never refits
    te2 = te.copy(); te2["source"] = "X"; te2["uid"] = "Y"; te2["sha256_raw"] = "Z"
    a, b = mv.transform(te), mv.transform(te2)
    assert np.allclose(a["text"][0], b["text"][0]) and np.allclose(a["meta"][0], b["meta"][0])


def test_missing_modality_is_zero(cfg, data):
    from src.features.multiview import MultiView
    mv = MultiView(cfg).fit(data.iloc[:300])
    d = data.iloc[:50].copy()
    for c in ("sender", "receiver", "date"):
        d[c] = None
    V = mv.transform(d)
    assert (V["meta"][1] == 0).all() and np.allclose(V["meta"][0], 0)


# ------------------------------------------------------------------ models
def _num_grad(f, x, eps=1e-5):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index; old = x[i]
        x[i] = old + eps; a = f(); x[i] = old - eps; b = f(); x[i] = old
        g[i] = (a - b) / (2 * eps)
    return g


def test_cad_task_gradient_matches_numeric():
    from src.counterfactual.cad import CAD
    rng = np.random.RandomState(0)
    X = rng.randn(12, 5); y = (rng.rand(12) > 0.5).astype(float); s = rng.randint(0, 3, 12); w = np.ones(12)
    m = CAD(hidden=4, adversary="none", lambda_adv=0, lambda_cec=0, lambda_n=0, lambda_o=0, weight_decay=0)
    m._init(5, 3); m.src_mask = np.ones((2, 3), bool)

    def loss():
        p = m.predict_proba(X)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    g, _ = m._grads(X, y, s, w, None)
    assert np.allclose(g["We"], _num_grad(loss, m.P["We"]), atol=1e-6)
    assert np.allclose(g["w"], _num_grad(loss, m.P["w"]), atol=1e-6)


def test_cad_reproducible_and_trains():
    from src.counterfactual.cad import CAD
    rng = np.random.RandomState(1)
    X = rng.randn(300, 8); y = (X[:, 0] + 0.3 * rng.randn(300) > 0).astype(int); s = rng.randint(0, 3, 300)
    p1 = CAD(hidden=8, epochs=60, batch=64, seed=3).fit(X, y, s).predict_proba(X)
    p2 = CAD(hidden=8, epochs=60, batch=64, seed=3).fit(X, y, s).predict_proba(X)
    assert np.allclose(p1, p2)
    assert ((p1 >= 0.5) == y).mean() > 0.8


def test_rgef_gradient_and_masking():
    from src.fusion.rgef import RGEF, reliability_features
    rng = np.random.RandomState(0)
    L = rng.randn(40, 3); A = (rng.rand(40, 3) > 0.2).astype(float); A[:, 0] = 1; O = rng.rand(40, 3); y = (rng.rand(40) > 0.5).astype(float)
    g = RGEF("reliability"); Rf = reliability_features(L, A, O); w = np.ones(40)
    th = rng.randn(3 * 4 + 3 + 2) * 0.1
    loss, grad = g._loss(th, L, A, Rf, y, w)
    num = _num_grad(lambda: g._loss(th, L, A, Rf, y, w)[0], th)
    assert np.allclose(grad, num, atol=1e-6)
    g.fit(L, A, O, y)
    W = g.weights(L, A, O)
    assert np.allclose(W.sum(1), 1) and np.all(W[A == 0] < 1e-6)


def test_pgi_out_of_fold(cfg, data):
    from src.features.multiview import MultiView
    from src.graphs.pgi import PGI
    tr = data.iloc[:400]
    Z = MultiView(cfg).fit(tr).transform(tr)["text"][0]
    y = tr["label"].values
    G1 = PGI(k=5, seed=0).fit(tr, Z, y).G_train_oof
    y2 = y.copy(); y2[0] = 1 - y2[0]
    G2 = PGI(k=5, seed=0).fit(tr, Z, y2).G_train_oof
    assert np.allclose(G1[0], G2[0])            # a row's own label never enters its own evidence


# ------------------------------------------------------------------ uncertainty / metrics
def test_temperature_identity_on_calibrated_scores():
    from src.uncertainty.uasd import fit_temperature
    rng = np.random.RandomState(0)
    z = rng.randn(20000) * 2; y = (rng.rand(20000) < 1 / (1 + np.exp(-z))).astype(int)
    assert fit_temperature(z, y) == pytest.approx(1.0, abs=0.08)


def test_metrics_known_values():
    from src.evaluation.metrics import all_metrics, holm
    m = all_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.1, 0.8]))
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 1, 1) and m["f1"] == pytest.approx(0.5)
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.06)


def test_daca_rejects_small_batches():
    from src.adaptation.daca import controlled_adaptation
    r = controlled_adaptation(np.zeros(10), np.array([0, 1] * 5), np.zeros(10), np.zeros(10),
                              {"min_labeled": 200, "bootstrap": 10, "alpha": 0.05, "max_fpr_increase": 0.0}, 0)
    assert r["decision"] == "REJECT" and r["reasons"][0].startswith("G1")


# ------------------------------------------------------------------ serialisation / figures / tables
def test_prediction_serialisation(tmp_path, data):
    from src.evaluation.experiments import _save
    out = _save(tmp_path / "p.pkl", data.iloc[:5], np.linspace(0, 1, 5))
    back = pd.read_pickle(tmp_path / "p.pkl")
    assert back.equals(out) and list(back.columns[:4]) == ["uid", "source", "y", "p"]


def test_schematic_figure_and_latex(cfg, tmp_path):
    from src.visualization.figures import fig_architecture
    from src.visualization.report import _latex
    c = copy.deepcopy(cfg); c["paths"]["figures"] = str(tmp_path)
    fig_architecture(c)
    tex = _latex(pd.DataFrame({"a": [1.0], "b": ["x"]}), "cap", "lab", "%.2f")
    assert "\\caption{cap}" in tex and "1.00" in tex


@pytest.mark.parametrize("adv", ["conditional", "marginal"])
def test_cad_full_encoder_gradient(adv):
    """Encoder gradient equals d/dW [L_task + l_n L_nuis - l_adv L_adv + l_o ||C||^2 + l_cec cons] (adversary fixed)."""
    from src.counterfactual.cad import CAD, _softmax
    rng = np.random.RandomState(2)
    n, d, S = 16, 5, 3
    X = rng.randn(n, d); Xc = X + 0.1 * rng.randn(n, d); y = np.array([0, 1] * 8, float); s = np.array([0, 1, 2, 1] * 4)
    w = np.ones(n)
    m = CAD(hidden=4, adversary=adv, lambda_adv=0.7, lambda_cec=0.3, lambda_n=0.5, lambda_o=0.2, weight_decay=0.0)
    m._init(d, S)
    m.src_mask = np.zeros((2, S), bool)
    for c in (0, 1):
        m.src_mask[c, np.unique(s[y == c])] = True
    oh = np.eye(S)[s]

    def obj():
        P, A = m.P, m.A
        Ze = np.tanh(X @ P["We"] + P["be"]); Zn = np.tanh(X @ P["Wn"] + P["bn"])
        lg = Ze @ P["w"] + P["b"][0]; p = 1 / (1 + np.exp(-lg))
        L = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        Zc = np.tanh(Xc @ P["We"] + P["be"]); L += 0.3 * np.mean((lg - (Zc @ P["w"] + P["b"][0])) ** 2)
        L += 0.5 * -np.mean(np.sum(oh * np.log(_softmax(Zn @ P["B"] + P["c"])), 1))
        heads = [(0, y == 0), (1, y == 1)] if adv == "conditional" else [(0, np.ones(n, bool))]
        for h, msk in heads:
            mask = m.src_mask[h] if adv == "conditional" else m.src_mask.any(0)
            Q = _softmax(Ze[msk] @ A["A"][h] + A["a"][h], mask[None, :])
            L -= 0.7 * np.sum(-np.log(np.sum(oh[msk] * Q, 1))) / n
        C = Ze.T @ Zn / n; L += 0.2 * np.sum(C ** 2)
        return L
    g, _ = m._grads(X, y, s, w, Xc)
    for k in ("We", "Wn", "w"):
        assert np.allclose(g[k], _num_grad(obj, m.P[k]), atol=1e-6), k


# ------------------------------------------------------------------ multi-source policy
def test_policy_mirror_external_and_waterfall(cfg, data):
    from src.leakage.policy import apply_policy, task_view
    c = copy.deepcopy(cfg)
    usable, wf = apply_policy(c, data)
    assert "derived_mirror" not in set(usable["role"])                          # mirrors never usable
    dev = usable[usable.role == "development"]; ext = usable[usable.role.str.startswith("external_test")]
    assert dev["h_norm"].is_unique                                              # development deduplicated
    for key in ("h_norm", "near_dup_cluster"):                                  # external purged of any link
        assert not set(ext[key]) & set(dev[key])
    from src.utils import P
    full = pd.read_pickle(P(c, "processed") / "emails_audit_full.pkl")
    assert (full["excluded_reason"].str.startswith("external_overlap")).any()  # the 30 re-used e-mails were caught
    assert {"valid", "usable", "usable_phishing_strict", "usable_malicious_any"} <= set(wf.columns)
    strict = task_view(usable, c, "phishing_strict")
    assert set(strict["semantic_class"]) <= {"phishing", "legitimate"}


def test_training_gate_requires_audit(cfg, tmp_path):
    import run_all as R
    c = copy.deepcopy(cfg); c["paths"]["reports"] = str(tmp_path / "rep"); c["paths"]["processed"] = str(tmp_path / "proc")
    with pytest.raises(RuntimeError):
        R.require_audit(c)


def test_realistic_registry_end_to_end(cfg):
    """All six real source layouts/schemas are parsed, mirrors excluded, Greco human e-mails purged, and the class of
    every Greco file follows the FILE (legit.csv -> legitimate, phishing.csv -> phishing), whatever its label column."""
    from src.acquisition.fixture_realistic import make_realistic
    from src.leakage.audit import run_audit
    from src.leakage.policy import apply_policy
    from src.provenance.engine import build
    from src.utils import P
    c = copy.deepcopy(cfg)
    make_realistic(P(c, "raw"), n=120)
    df = build(c)
    assert set(df["source_group"]) == {"zenodo_champa", "hf_puyang_seven", "hf_jmmrcp_ibm", "hf_drorrabin",
                                       "kaggle_greco_human_llm", "mendeley_spaphish"}
    assert df["source"].str.startswith("hf_puyang_seven:").any()                 # original source ids kept
    assert not df.loc[df.source_group == "hf_drorrabin", "body"].str.contains("safe or phishing\\?\\?").any()
    assert df.loc[df.source == "TREC_05", "body"].str.len().max() > 10000          # huge field survived
    usable, wf = apply_policy(c, run_audit(c, df)[0])
    g = usable[usable.source_group == "kaggle_greco_human_llm"]
    assert (g["origin"] == "human").sum() == 0 and (g["origin"] == "llm").sum() > 0
    assert set(g["label"]) == {0, 1}                                              # both classes survive the audit
    assert set(g.loc[g.label == 0, "semantic_class"]) == {"legitimate"}
    assert "derived_mirror" not in set(usable.role)
    # ---- R1 regression: Greco ingestion (labels follow the files; no record of the unquoted file is lost)
    k = df[df.source_group == "kaggle_greco_human_llm"]
    tab = k.groupby(["origin", "label"]).size().to_dict()
    assert tab == {("human", 0): 40, ("human", 1): 20, ("llm", 0): 60, ("llm", 1): 60}, tab
    llm_p = k[(k.origin == "llm") & (k.label == 1)]
    assert llm_p.body.str.startswith("Dear valued member").all()                  # whole e-mails, not text fragments
    assert llm_p.body.str.contains("otherwise access is suspended").all()
    assert not k[(k.origin == "llm") & (k.label == 0)].body.str.contains("member-review").any()
    audit = pd.read_csv(P(c, "tables") / "ingestion_audit.csv")
    assert (audit.status == "OK").all() and audit.loc[audit.rel_path.str.contains("llm-generated"), "label_rule"].str.contains("file rule").all()


def test_text_label_reader_handles_unquoted_commas_and_multiline(tmp_path):
    """The tolerant reader keeps one record per e-mail when the text holds unquoted commas, quoted commas or line breaks."""
    from src.provenance.engine import READ_STATS, read_any, read_text_label_csv
    f = tmp_path / "phishing.csv"
    f.write_text('text,label\n'
                 'Dear user, your account, as noted, is locked. Click http://x.test/a,b now,1\n'
                 '"Quoted, with commas and a ""quote""",1\n'
                 '"Multi-line body\nsecond line, still the same e-mail",1\n'
                 'no comma at all,1\n', encoding="utf-8")
    d = read_text_label_csv(f)
    assert len(d) == 4 and d.label.tolist() == ["1"] * 4
    assert d.text.iloc[0].endswith("http://x.test/a,b now") and d.text.iloc[1] == 'Quoted, with commas and a "quote"'
    assert "second line, still the same e-mail" in d.text.iloc[2]
    assert READ_STATS[str(f)]["skipped_lines"] == 0
    # the standard reader does NOT keep the four e-mails intact on this file (the v2.1 defect): the first data line
    # fixes the field count, lines with another count are dropped and the kept "text" values are fragments
    std = read_any(f)
    intact = {t for t in std.get("text", pd.Series(dtype=object)).astype(str)} & set(d.text)
    assert len(intact) < 4


def test_ingestion_refuses_authorship_labels_and_silent_parse_loss(cfg, tmp_path):
    """(i) A label column that encodes human/LLM authorship is never mapped to 'malicious' implicitly;
    (ii) a file that loses a material share of its records while parsing stops the pipeline."""
    from src.provenance.engine import build
    c = copy.deepcopy(cfg)
    f1 = tmp_path / "authorship.csv"
    pd.DataFrame({"text": [f"hello team message {i} about the report" for i in range(30)],
                  "label": ["human", "llm"] * 15}).to_csv(f1, index=False)
    with pytest.raises(RuntimeError, match="authorship"):
        build(c, [{"name": "x", "group": "x", "role": "external_test", "semantics": "phishing", "path": f1}])
    f2 = tmp_path / "broken.csv"
    f2.write_text("body,label\n" + "".join(f"ok message number {i},1\n" if i % 2 else f"a, b, c, d message {i},1\n" for i in range(40)),
                  encoding="utf-8")
    with pytest.raises(RuntimeError, match="lost while parsing|integrity guards"):
        build(c, [{"name": "y", "group": "y", "role": "external_test", "semantics": "phishing", "path": f2}])


def test_metadata_features_do_not_depend_on_batch_composition_or_order(cfg):
    """R1 regression: the same message must get the same features whatever the other rows of the frame are.
    v2.1 parsed dates with pandas.to_datetime on the whole column, which infers one format from the first value and
    turns other formats into NaT: the date-derived metadata features changed with the batch."""
    from src.features.multiview import metadata_view
    from src.utils import parse_dates
    dates = ["2025-03-05 10:11:12", "Tue, 04 Mar 2025 09:00:00 +0000", "Wed, 05 Mar 2025 18:30:00 +0100 (CET)", None,
             "not a date", "2024-12-31T23:59:59Z"]
    df = pd.DataFrame({"sender": [f"a{i}@example.org" for i in range(6)], "receiver": ["b@example.org"] * 6, "date": dates,
                       "body": ["see http://example.org/x"] * 6})
    full, _ = metadata_view(df)
    for order in ([5, 4, 3, 2, 1, 0], [1, 2, 0], [2, 5], [0], [1]):
        sub_, _ = metadata_view(df.iloc[order].reset_index(drop=True))
        assert np.allclose(sub_, full[order]), order
    assert parse_dates(dates).notna().tolist() == [True, True, True, False, False, True]
    assert parse_dates(dates).dt.hour.tolist()[:3] == [10, 9, 17]
    # malformed headers outside the nanosecond range (seen in the real corpora) become missing values, not errors
    odd = parse_dates(["Thu, 22 Aug 102 04:07:35 +0000", "0102-08-22 04:07:35", "Mon, 1 Jan 3050 00:00:00 +0000", "1999-01-01"])
    assert odd.isna().tolist() == [True, True, True, False] and str(odd.dtype) == "datetime64[ns, UTC]"


def test_leave_one_threat_out_holds_out_threat_and_legit_corpus(cfg):
    """R1: the exploratory LOTO protocol tests an unseen threat corpus on legitimate mail of an unseen corpus."""
    from src.preprocessing import splits as S
    rng = np.random.RandomState(0)
    rows = []
    for src_, lab in [("Nazario", 1), ("Nigerian_Fraud", 1), ("SpamAssasin", None), ("Enron", None), ("TREC_05", None)]:
        for i in range(120):
            rows.append({"source": src_, "label": lab if lab is not None else int(rng.rand() < 0.4)})
    d = pd.DataFrame(rows)
    d["campaign_id"] = np.arange(len(d)); d["near_dup_cluster"] = np.arange(len(d)); d["h_norm"] = [f"h{i}" for i in range(len(d))]
    c = copy.deepcopy(cfg); S.configure(c)
    folds = S.leave_one_threat_out(d, c, 3407)
    assert [f["name"] for f in folds] == ["loto::Nazario", "loto::Nigerian_Fraud"]
    for f, (held, neg) in zip(folds, [("Nazario", "SpamAssasin"), ("Nigerian_Fraud", "Enron")]):
        te, tr, va = d.iloc[f["test_idx"]], d.iloc[f["train_idx"]], d.iloc[f["val_idx"]]
        assert set(te[te.label == 1].source) == {held} and set(te[te.label == 0].source) == {neg}
        assert not {held, neg} & (set(tr.source) | set(va.source))               # neither corpus is seen in training
        assert len(te[te.source == held]) == 120


@pytest.mark.parametrize("mode", ["campaign", "direct"])
def test_purge_modes_never_leak_duplicates(cfg, data, mode):
    from src.preprocessing import splits as S
    c = copy.deepcopy(cfg); c["splits"]["purge_mode"] = mode
    S.configure(c)
    for fold in S.source_to_source(data, c, 42) + S.leave_one_corpus_out(data, c, 42):
        tr, te = data.iloc[fold["train_idx"]], data.iloc[fold["test_idx"]]
        assert not set(tr["h_norm"]) & set(te["h_norm"])
        assert not set(tr["near_dup_cluster"]) & set(te["near_dup_cluster"])
        if mode == "campaign":
            assert not set(tr["campaign_id"]) & set(te["campaign_id"])
    S.PURGE_MODE = "campaign"


def test_minhash_estimates_true_jaccard():
    """Regression test for the v1.0 hashing bug: the MinHash estimate must track the true shingle Jaccard."""
    import random
    from src.leakage.audit import MinHasher
    mh = MinHasher(128, 5)
    rng = random.Random(0)
    vocab = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9))) for _ in range(5000)]
    errs = []
    for _ in range(60):
        base = [rng.choice(vocab) for _ in range(300)]
        other = [w if rng.random() < rng.random() else rng.choice(vocab) for w in base]
        ta, tb = " ".join(base), " ".join(other)
        A = {ta[i:i + 5] for i in range(len(ta) - 4)}; B = {tb[i:i + 5] for i in range(len(tb) - 4)}
        mh.max_chars = 10 ** 6
        est = (mh.signature(ta) == mh.signature(tb)).mean()
        errs.append(abs(est - len(A & B) / len(A | B)))
    assert np.mean(errs) < 0.05 and max(errs) < 0.2
    # unrelated texts sharing common English fragments must not look similar
    t1 = "the meeting of the board of the company is scheduled for the end of the month " * 5
    t2 = "the price of the stock will go up by the end of the week according to the analyst " * 5
    assert (mh.signature(t1) == mh.signature(t2)).mean() < 0.3


def test_pacex2_fit_predict_and_cap():
    """PACE-X v2 trains on a tiny two-corpus set, outputs probabilities in [0, 1], and CAP removes features that
    identify the corpus within a class while keeping class-discriminative ones."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from src.features.multiview import MultiView
    from src.models.pacex2 import PACEX2, V2Config, cap_mask
    rng = np.random.RandomState(0)
    rows = []
    for c in ("A", "B", "C", "D"):
        for i in range(60):
            y = i % 2
            body = ("verify your account password urgent click here " if y else "meeting notes attached see agenda ") + \
                   f"corpustoken{c} " + " ".join(rng.choice(["alpha", "beta", "gamma", "delta"], 8))
            rows.append({"source": c, "subject": "hello", "body": body, "body_text": body, "sender": "a@b.com",
                         "receiver": "c@d.com", "date": "", "label": y, "semantic_class": "phishing" if y else "legitimate"})
    df = pd.DataFrame(rows)
    cfg = {"features": {"word_ngram": [1, 2], "char_ngram": [3, 4], "min_df": 1, "max_features_word": 2000,
                        "max_features_char": 2000, "svd_dim": 8, "max_chars": 500, "cache_views": False}}
    mv = MultiView(cfg).fit(df)
    V = mv.transform(df)
    m = PACEX2(V2Config(inner_folds=2), seed=0).fit(df, V, df, V, len(mv.text.word.vocabulary_))
    out = m.predict(df, V)
    assert out["p"].min() >= 0 and out["p"].max() <= 1 and np.mean((out["p"] >= 0.5) == df.label.values) > 0.9
    X = sp.csr_matrix(np.column_stack([df.source.eq("A").values, df.label.values]).astype(float))
    keep = cap_mask(X, df.label.values, df.source.values, frac=0.5)
    assert keep.tolist() == [False, True]        # corpus-identifying feature pruned, class feature kept


def test_pacex2_with_embedding_expert_and_knn_novelty():
    """With an embedding view the committee gains the 'emb' expert and novelty is measured by kNN cosine distance;
    messages far from the training data receive higher novelty."""
    import numpy as np
    import pandas as pd
    from src.features.embeddings import knn_novelty
    from src.features.multiview import MultiView
    from src.models.pacex2 import PACEX2, V2Config
    rng = np.random.RandomState(1)
    rows = []
    for c in ("A", "B", "C", "D"):
        for i in range(60):
            y = i % 2
            body = ("verify your account password urgent click here " if y else "meeting notes attached see agenda ") + f"tok{c}"
            rows.append({"source": c, "subject": "hi", "body": body, "body_text": body, "sender": "a@b.com", "receiver": "c@d.com",
                         "date": "", "label": y, "semantic_class": "x"})
    df = pd.DataFrame(rows)
    cfg = {"features": {"word_ngram": [1, 2], "char_ngram": [3, 4], "min_df": 1, "max_features_word": 2000,
                        "max_features_char": 2000, "svd_dim": 8, "max_chars": 500, "cache_views": False}}
    mv = MultiView(cfg).fit(df)
    V = mv.transform(df)
    E = rng.normal(size=(len(df), 16)) + df.label.values[:, None]
    V["emb"] = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)
    m = PACEX2(V2Config(inner_folds=2), seed=0).fit(df, V, df, V, len(mv.text.word.vocabulary_))
    assert "emb" in m.active and m.nkind == "knn"
    out = m.predict(df, V)
    assert np.mean((out["p"] >= 0.5) == df.label.values) > 0.9 and "s_emb" in out
    far = -V["emb"][:5]
    assert knn_novelty(far, V["emb"]).mean() > knn_novelty(V["emb"][:5], V["emb"], exclude_self=True).mean()


def _tiny_bert(tmp_path):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + "verify your account password urgent click here meeting notes agenda hello".split()
    vf = tmp_path / "vocab.txt"
    vf.write_text("\n".join(words))
    tok = BertTokenizerFast(vocab_file=str(vf))
    model = BertModel(BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                 intermediate_size=32, max_position_embeddings=64))
    return tok, model


def test_text_embedder_cache_and_shape(tmp_path):
    import importlib.util
    import numpy as np
    import pytest
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        pytest.skip("torch/transformers not installed")
    from src.features.embeddings import TextEmbedder
    tok, model = _tiny_bert(tmp_path)
    emb = TextEmbedder("tiny-local", max_len=32, batch=4, cache_dir=tmp_path, device="cpu", model=model, tokenizer=tok)
    X = emb.encode_texts(["verify your account", "meeting notes", "verify your account"])
    assert X.shape == (3, 16) and np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-4) and np.allclose(X[0], X[2])
    emb.save()
    emb2 = TextEmbedder("tiny-local", max_len=32, batch=4, cache_dir=tmp_path, device="cpu", model=model, tokenizer=tok)
    assert len(emb2._mem) == 2                                   # unique texts cached on disk
    assert np.allclose(emb2.encode_texts(["meeting notes"]), X[1], atol=1e-2)


def test_transformer_baseline_trains_and_early_stops(tmp_path):
    """Fine-tuning loop, validation-based model selection and inference run end to end on a tiny local model."""
    import importlib.util
    import numpy as np
    import pandas as pd
    import pytest
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        pytest.skip("torch/transformers not installed")
    from transformers import BertConfig, BertForSequenceClassification
    from src.models.transformer_baseline import TransformerBaseline
    import torch
    torch.manual_seed(0)
    tok, _ = _tiny_bert(tmp_path)
    model = BertForSequenceClassification(BertConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1,
                                                     num_attention_heads=2, intermediate_size=32,
                                                     max_position_embeddings=64, num_labels=2))
    rows = [{"subject": "", "body_text": ("verify your account password urgent click here" if i % 2 else "meeting notes agenda hello"),
             "label": i % 2} for i in range(64)]
    df = pd.DataFrame(rows)
    m = TransformerBaseline("tiny", seed=0, epochs=10, max_len=16, batch=8, lr=2e-3, model=model, tokenizer=tok,
                            device="cpu", log=lambda *a: None).fit(df, df.label.values, df)
    p = m.predict_proba(df)
    assert len(m.history) >= 1 and "val_logloss" in m.history[0]
    assert p.shape == (64,) and np.mean((p >= 0.5) == df.label.values) > 0.9


def test_v21_fused_split_and_external_sets():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import run_v21 as V
    rng = np.random.RandomState(0)
    rows = []
    for s, lab in [("PhishingPot", 1), ("ApacheLists", 0), ("PhishFuzzer_human", None)]:
        for i in range(60):
            rows.append({"source": s, "label": lab if lab is not None else i % 2, "group": f"{s}{i // 3}",
                         "year": float(2024 + i % 3) if s != "PhishFuzzer_human" else np.nan})
    e = pd.DataFrame(rows)
    tr, va, te = V.fused_split(e, 3407)
    assert not (tr & te).any() and not (va & te).any() and not (tr & va).any()
    for s in e.source.unique():                                   # no group crosses train/test
        m = (e.source == s).values
        assert not set(e.group[m & tr]) & set(e.group[m & te])
    pp = (e.source == "PhishingPot").values
    assert (e.year[pp & te] >= 2026).all() and (e.year[pp & tr] < 2026).all()
    sets = V.external_sets(e)
    assert "ext_PhishFuzzer_human" in sets and "ext_modern_all" in sets
    assert "ext_modern_phish_vs_modern_legit" not in sets        # v2.1 set, mis-described: replaced by ext_modern_excl_spaphish
    # R1: the subset excludes BOTH classes of SpaPhish
    sp = pd.DataFrame([{"source": "mendeley_spaphish", "label": i % 2, "group": f"sp{i}", "year": 2024.0} for i in range(60)])
    e2 = pd.concat([e, sp], ignore_index=True)
    s2 = V.external_sets(e2, {"mendeley_spaphish"})
    assert "mendeley_spaphish" not in set(s2["ext_modern_excl_spaphish"].source)
    assert set(s2["ext_modern_excl_spaphish"].label) == {0, 1} and "mendeley_spaphish" in set(s2["ext_modern_all"].source)
    assert len(s2["ext_modern_all"]) - len(s2["ext_modern_excl_spaphish"]) == 60
    assert V.modern_excluded_sources({}) == {"mendeley_spaphish"}
    assert V.modern_excluded_sources({"evaluation": {"modern_exclude_sources": ["a", "b"]}}) == {"a", "b"}


def test_apache_parser_filters_bots_and_quotes(tmp_path):
    import mailbox
    from email.message import EmailMessage
    from src.acquisition.apache_lists import parse
    mb = mailbox.mbox(str(tmp_path / "user_at_spark.apache.org_2024-01.mbox"))
    for frm, subj, body in [("a@example.org", "Job fails with OOM", "Hi all, my job fails with an out of memory error. Any idea how to fix?"),
                            ("b@example.org", "Re: Job fails with OOM", "Increase executor memory please.\n> quoted text here that is long"),
                            ("jira@apache.org", "[jira] Created X", "created"), ("git@apache.org", "[GitHub] PR", "merged")]:
        m = EmailMessage(); m["From"] = frm; m["Subject"] = subj; m["Date"] = "Tue, 09 Jan 2024 10:00:00 +0000"
        m.set_content(body); mb.add(m)
    mb.flush()
    df = parse(tmp_path)
    assert len(df) == 1 and df.label.eq(0).all() and df.year.iloc[0] == 2024
    assert df.group.iloc[0].endswith("job fails with oom")


def test_single_seed_protocols_use_given_seed(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import run_v2
    seen = []
    for fn in ("leave_one_corpus_out", "temporal", "campaign_holdout"):
        monkeypatch.setattr(run_v2.S, fn, lambda df, cfg, seed, *a, **k: seen.append(seed) or [{"name": "x"}])
    for proto in ("loco", "temporal", "campaign_holdout"):
        out = run_v2.folds_for(proto, None, {}, [3407])
        assert out[0][0] == 3407
    assert seen == [3407, 3407, 3407]


def test_github_clone_skips_interrupted_clone(tmp_path):
    from email.message import EmailMessage
    from pathlib import Path
    from src.acquisition.github_sources import clone, parse_phishing_pot
    raw = tmp_path / "raw"
    bad = raw / "github" / "github_phishing_pot"; (bad / ".git").mkdir(parents=True); (bad / "README.md").write_text("x")
    good = raw / "github" / "phishing_pot" / "email"; good.mkdir(parents=True)
    for i in range(2):
        m = EmailMessage(); m["From"] = "a@b.c"; m["Subject"] = f"Verify {i}"; m.set_content(f"Click http://x{i}.com now")
        (good / f"sample-{i}.eml").write_bytes(m.as_bytes())
    meta = clone("phishing_pot", raw / "github")
    assert meta["path"].endswith("phishing_pot") and meta["n_files"] == 2
    assert len(parse_phishing_pot(Path(meta["path"]))) == 2
