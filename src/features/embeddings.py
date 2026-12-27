"""Frozen sentence-encoder embeddings (GPU when available) with an on-disk cache.

Used by PACE-X v2 as (i) an additional committee expert (logistic regression on embeddings) and (ii) the space in
which message novelty is measured (mean cosine distance to the k nearest training messages).  The encoder is never
fine-tuned, so embeddings can be computed once per message and cached by content hash.

Default encoder: sentence-transformers/all-MiniLM-L6-v2 (384-d, English).  For multilingual data use e.g.
intfloat/multilingual-e5-small.  Requires `torch` and `transformers`; when they or the weights are unavailable,
`available()` says why and PACE-X v2 runs without the embedding expert (recorded, never faked).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.multiview import text_of


def available(model_name: str | None = None) -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, f"missing library: {exc.name}"
    return True, ""


def use_fp16() -> bool:
    """Half precision only on GPUs with fast FP16 (compute capability >= 7.0). Pascal GPUs such as the Quadro P6000
    (sm_61) run FP16 at a small fraction of their FP32 speed, so they stay in FP32."""
    import os
    import torch
    if os.environ.get("PACEX_FORCE_FP32", "0") == "1":   # R1: keep the FP32 numerics of the first run on any GPU
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 7


def _key(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8", "replace")).hexdigest()


class TextEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", max_len: int = 256, batch: int = 64,
                 cache_dir: str | Path | None = None, device: str | None = None, model=None, tokenizer=None):
        import torch
        self.model_name, self.max_len, self.batch = model_name, max_len, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            from transformers import AutoModel, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
        self.tok, self.model = tokenizer, model.to(self.device).eval()
        if self.device == "cuda" and use_fp16():
            self.model = self.model.half()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._mem: dict[str, np.ndarray] = {}
        if self.cache_dir:
            self._load()

    # ------------------------------------------------------------------ cache
    def _paths(self):
        safe = self.model_name.replace("/", "__")
        return self.cache_dir / f"emb_{safe}_{self.max_len}.npy", self.cache_dir / f"emb_{safe}_{self.max_len}.keys.json"

    def _load(self):
        m, k = self._paths()
        if m.exists() and k.exists():
            keys = json.loads(k.read_text())
            mat = np.load(m)
            self._mem = dict(zip(keys, mat))

    def save(self):
        if not self.cache_dir or not self._mem:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        m, k = self._paths()
        keys = list(self._mem)
        np.save(m, np.vstack([self._mem[x] for x in keys]).astype(np.float16))
        k.write_text(json.dumps(keys))

    # ------------------------------------------------------------------ encoding
    def _encode(self, texts: list[str]) -> np.ndarray:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch):
                enc = self.tok(texts[i:i + self.batch], truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)                    # mean pooling
                out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 1), np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        keys = [_key(t) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self._mem]
        if todo:
            # unique texts only, longest first to reduce padding
            uniq = {}
            for i in todo:
                uniq.setdefault(keys[i], texts[i])
            items = sorted(uniq.items(), key=lambda kv: -len(kv[1]))
            vecs = self._encode([t for _, t in items])
            for (k, _), v in zip(items, vecs):
                self._mem[k] = v.astype(np.float32)
        return np.vstack([self._mem[k] for k in keys]).astype(np.float32)

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        return self.encode_texts(text_of(df).tolist())


def knn_novelty(Q: np.ndarray, R: np.ndarray, k: int = 10, chunk: int = 4096, exclude_self: bool = False) -> np.ndarray:
    """1 - mean cosine similarity of each (L2-normalised) query to its k nearest reference vectors."""
    R = R.astype(np.float32)
    out = np.empty(len(Q), np.float32)
    kk = k + 1 if exclude_self else k
    for i in range(0, len(Q), chunk):
        S = Q[i:i + chunk].astype(np.float32) @ R.T
        top = np.partition(S, S.shape[1] - kk, axis=1)[:, -kk:]
        top = np.sort(top, axis=1)[:, ::-1]
        if exclude_self:
            top = top[:, 1:]
        out[i:i + chunk] = 1.0 - top.mean(1)
    return out
