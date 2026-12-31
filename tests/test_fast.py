"""The fast runner gives the results of the original code (tools/run_ext.py, src/models/transformer_baseline.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def _texts(n=700, seed=0):
    r = np.random.RandomState(seed); w = ["w%d" % i for i in range(300)] + ["café", "Naïve", "x-1", "über", "$100", "free!!", "日本"]; pr = 1 / np.arange(1, len(w) + 1); pr /= pr.sum()
    return [" ".join(r.choice(w, r.randint(0, 40), p=pr)) for _ in range(n)]


@pytest.mark.parametrize("kw,mf", [(dict(ngram_range=(1, 2), strip_accents="unicode"), 400), (dict(analyzer="char_wb", ngram_range=(3, 5)), 900), (dict(ngram_range=(1, 2)), 10 ** 6)])
def test_counts_once_equal_tfidf_vectorizer_on_every_fold(tmp_path, kw, mf):
    from src.fast.ngrams import Counts, build
    T = _texts(); build(T, "v", tmp_path, 2, **kw); c = Counts(tmp_path, "v")
    for s in range(3):
        r = np.random.RandomState(s).permutation(len(T)); a, b = r[:450], r[450:]
        v = TfidfVectorizer(min_df=2, max_features=mf, sublinear_tf=True, dtype=np.float32, **kw); v.fit([T[i] for i in a]); f = c.fit(a, 2, mf)
        for rows, X in ((a, f.train), (b, f.rows(b))):
            Y = v.transform([T[i] for i in rows]); assert X.shape == Y.shape and (X.indptr == Y.indptr).all() and (X.indices == Y.indices).all() and (X.data == Y.data).all()


def test_cap_keeps_the_same_rows_in_the_same_order():
    from src.evaluation.experiments import _cap
    from src.fast.pool import cap_rows
    r = np.random.RandomState(1); camp = r.randint(0, 400, 3000); df = pd.DataFrame({"campaign_id": camp}); idx = r.permutation(3000)[:2500]
    for cap in (50, 777, 2499, 2500, 5000):
        for s in (1, 2): assert (cap_rows(idx, camp, cap, s) == _cap(idx, df, cap, s)).all()


def _tiny(tmp_path):
    tokenizers = pytest.importorskip("tokenizers"); tr = pytest.importorskip("transformers"); torch = pytest.importorskip("torch")
    T = _texts(260, 3); tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(unk_token="[UNK]")); tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tk.train_from_iterator(T, tokenizers.trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    tk.post_processor = tokenizers.processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", model_input_names=["input_ids", "attention_mask"])
    def model():
        torch.manual_seed(5); return tr.DistilBertForSequenceClassification(tr.DistilBertConfig(vocab_size=tk.get_vocab_size(), dim=32, hidden_dim=64, n_layers=2, n_heads=2, num_labels=2, max_position_embeddings=64))
    return T, tok, model


def test_encoder_training_equals_the_original_code_in_full_precision(tmp_path):
    T, tok, model = _tiny(tmp_path); import torch
    from fast_gpu import Tokens, Trainer
    from src.models.transformer_baseline import TransformerBaseline
    torch.use_deterministic_algorithms(True, warn_only=True); torch.set_num_threads(1)
    y = np.array([("w1 " in t) or ("free" in t) for t in T]).astype(int); df = pd.DataFrame({"subject": "", "body_text": T, "label": y}); from src.features.multiview import text_of
    tx = text_of(df).tolist(); a, b, c = np.arange(160), np.arange(160, 200), np.arange(200, 260)
    old = TransformerBaseline("tiny", seed=5, epochs=2, max_len=24, batch=16, lr=2e-3, model=model(), tokenizer=tok, device="cpu", log=lambda *z: None).fit(df.iloc[a], y[a], df.iloc[b])
    new = Trainer(model(), Tokens(tok, tx, 24, tmp_path / "tok"), np.array([len(t) for t in tx]), 5, batch=16, lr=2e-3).fit(a, y[a], b, y[b])
    assert abs(old.history[-1]["train_loss"] - new.hist[-1]["train_loss"]) < 1e-5
    assert np.abs(old.predict_proba(df.iloc[c]) - new.proba(c)).max() < 1e-4


def test_experts_and_neighbours_equal_the_original_code(tmp_path):
    import scipy.sparse as sp
    import subprocess
    from src.features.embeddings import knn_novelty
    from src.models.pacex2 import V2Config, _Experts
    import fast_cpu as F
    r = np.random.RandomState(4); T = _texts(400, 9); y = np.array([("w1 " in t) ^ (r.rand() < .1) for t in T]).astype(int); corpus = r.choice(list("ABC"), 400)
    W = TfidfVectorizer(min_df=2, dtype=np.float32).fit_transform(T).tocsr(); C = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, dtype=np.float32).fit_transform(T).tocsr()
    X = sp.hstack([W, C]).tocsr(); D = r.normal(size=(400, 6)) + y[:, None] * .5; E = r.normal(size=(400, 16)).astype(np.float32) + y[:, None] * .4; E = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)
    a, b = np.arange(300), np.arange(300, 400); F.J.clear(); F.J.update(W=W, C=C, X=X, D=D, E=E, y=y, corpus=corpus)
    for cbr in (True, False):
        old = _Experts(V2Config(cbr=cbr), W.shape[1], 7).fit(X[a], D[a], y[a], corpus[a], E[a]).scores(X[b], D[b], E[b])
        for j, e in enumerate(F.EXPERTS):
            assert np.abs(F.expert(e, 7, a, cbr, {"o": {k: v[b] for k, v in dict(W=W, C=C, X=X, D=D, E=E).items()}})["o"] - old[:, j]).max() < 1e-4, e          # float32 rounding
    F.J.clear(); np.save(tmp_path / "emb.npy", E); np.savez(tmp_path / "knn_in.npz", q0=b, r0=a, q1=a[:50], r1=b)
    subprocess.run([sys.executable, str(Path(F.ROOT) / "tools/fast_knn.py"), str(tmp_path)], input="go\n", text=True, check=True, capture_output=True); z = np.load(tmp_path / "knn_out.npz")
    assert np.abs(z["0"] - knn_novelty(E[b], E[a])).max() < 1e-5 and np.abs(z["1"] - knn_novelty(E[:50], E[b])).max() < 1e-5
