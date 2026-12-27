"""Fine-tuned Transformer baseline (DistilBERT by default; RoBERTa, multilingual models also work) for run_v2.py.

* GPU when available; mixed precision only on GPUs with fast FP16 (compute capability >= 7.0). Pascal GPUs such as the
  Quadro P6000 (sm_61) train in FP32, which is faster on them than FP16.
* Model selection on the validation set: after every epoch the validation log-loss is computed and the best state is
  kept (early stopping, patience 1). The test set is never used.
* Length-sorted batching at inference; dynamic padding everywhere.
When torch/transformers or the weights are missing, `available()` returns False with the reason and run_v2.py skips
the model and records it; no result is ever fabricated.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from src.features.multiview import text_of


def available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, f"missing library: {exc.name}"
    return True, ""


def _amp_ok() -> bool:
    import os
    import torch
    if os.environ.get("PACEX_FORCE_FP32", "0") == "1":   # R1: same FP32 numerics as the first run (Quadro P6000)
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7


class TransformerBaseline:
    def __init__(self, name: str = "distilbert-base-uncased", seed: int = 42, epochs: int = 2, max_len: int = 256,
                 batch: int = 32, lr: float = 3e-5, weight_decay: float = 0.01, warmup: float = 0.06,
                 eval_batch: int = 128, model=None, tokenizer=None, device: str | None = None, log=print):
        self.name, self.seed, self.epochs, self.max_len, self.batch = name, seed, epochs, max_len, batch
        self.lr, self.wd, self.warmup, self.eval_batch = lr, weight_decay, warmup, eval_batch
        self._model, self._tok, self._device, self.log = model, tokenizer, device, log
        self.history = []
        self.steps = []

    # ------------------------------------------------------------------ helpers
    def _setup(self):
        import torch
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=2)
        else:
            self.tok, self.model = self._tok, self._model
        self.model.to(self.dev)
        self.amp = _amp_ok() and self.dev == "cuda"

    def _batches(self, texts, order, bs):
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt")
            yield idx, {k: v.to(self.dev) for k, v in enc.items()}

    def _proba(self, texts) -> np.ndarray:
        import torch
        self.model.eval()
        order = np.argsort([len(t) for t in texts])                 # length-sorted: little padding
        out = np.zeros(len(texts), np.float32)
        with torch.no_grad():
            for idx, enc in self._batches(texts, order, self.eval_batch):
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    logits = self.model(**enc).logits.float()
                out[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        return out

    # ------------------------------------------------------------------ API
    def fit(self, df: pd.DataFrame, y: np.ndarray, df_val: pd.DataFrame | None = None):
        import torch
        from transformers import get_linear_schedule_with_warmup
        self._setup()
        texts, y = text_of(df).tolist(), np.asarray(y, int)
        vt = text_of(df_val).tolist() if df_val is not None else None
        vy = df_val["label"].values.astype(int) if df_val is not None else None
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * math.ceil(len(texts) / self.batch)
        sch = get_linear_schedule_with_warmup(opt, int(self.warmup * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        rng = np.random.RandomState(self.seed)
        best, best_state = np.inf, None
        for ep in range(self.epochs):
            self.model.train()
            # bucketed shuffling: shuffle, then sort inside chunks of 50 batches by length (less padding)
            perm = rng.permutation(len(texts)); chunk = self.batch * 50
            order = np.concatenate([sorted(perm[i:i + chunk], key=lambda j: len(texts[j])) for i in range(0, len(perm), chunk)])
            bidx = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
            rng.shuffle(bidx)
            tot, n = 0.0, 0
            every = max(1, len(bidx) // 25)
            for k_b, b in enumerate(bidx):
                enc = self.tok([texts[j] for j in b], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
                enc = {k: v.to(self.dev) for k, v in enc.items()}
                lab = torch.tensor(y[b], dtype=torch.long, device=self.dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    loss = self.model(**enc, labels=lab).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
                tot += float(loss.detach()) * len(b); n += len(b)
                if (k_b + 1) % every == 0:
                    self.steps.append({"epoch": ep + 1, "progress": ep + (k_b + 1) / len(bidx), "train_loss": tot / n})
            rec = {"epoch": ep + 1, "train_loss": tot / max(n, 1)}
            if vt is not None:
                p = np.clip(self._proba(vt), 1e-6, 1 - 1e-6)
                rec["val_logloss"] = float(-np.mean(vy * np.log(p) + (1 - vy) * np.log(1 - p)))
                rec["val_acc"] = float(np.mean((p >= 0.5) == vy))
                if rec["val_logloss"] < best:
                    best, best_state = rec["val_logloss"], copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
                elif ep >= 1:
                    self.history.append(rec); self.log(f"      {self.name} epoch {ep + 1}: {rec} (early stop)")
                    break
            self.history.append(rec); self.log(f"      {self.name} epoch {ep + 1}: {rec}")
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self._proba(text_of(df).tolist())

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))
