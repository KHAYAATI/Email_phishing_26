"""Phase F (deep) - CNN, BiLSTM, CNN-LSTM and Transformer (DistilBERT / BERT / RoBERTa) baselines.

Requires:  pip install torch            (CPU wheel is enough)
           pip install transformers     (Transformer baselines only; checkpoints are downloaded on first use)

These models are OPTIONAL. If PyTorch is not installed, the runner records the experiments as PENDING in the
integrity report instead of skipping them silently. NOTE: this module could not be executed in the authoring
environment (no PyTorch available there); it must be run and checked on the target machine.
"""
from __future__ import annotations

import re
import time
from collections import Counter

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH = True
except ImportError:  # pragma: no cover
    TORCH = False

_TOK = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tokenize(t: str) -> list[str]:
    return _TOK.findall(t.lower())[:400]


class Vocab:
    def __init__(self, texts, max_size: int = 50000, min_freq: int = 2):
        c = Counter(tok for t in texts for tok in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, f in c.most_common(max_size) if f >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, texts, max_len: int = 300) -> np.ndarray:
        out = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.stoi.get(w, 1) for w in tokenize(t)][:max_len]
            out[i, : len(ids)] = ids
        return out


if TORCH:

    class TextNet(nn.Module):
        def __init__(self, vocab: int, kind: str, emb: int = 128, hid: int = 128):
            super().__init__()
            self.kind = kind
            self.emb = nn.Embedding(vocab, emb, padding_idx=0)
            if kind in ("cnn", "cnn_lstm"):
                self.convs = nn.ModuleList([nn.Conv1d(emb, hid, k, padding=k // 2) for k in (3, 4, 5)])
            if kind in ("bilstm", "cnn_lstm"):
                inp = hid * 3 if kind == "cnn_lstm" else emb
                self.lstm = nn.LSTM(inp, hid, batch_first=True, bidirectional=True)
            out = hid * 3 if kind == "cnn" else hid * 2
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(out, 1)

        def forward(self, x):
            e = self.emb(x)  # B,T,E
            if self.kind == "cnn":
                h = torch.cat([torch.relu(c(e.transpose(1, 2))).max(dim=2).values for c in self.convs], dim=1)
            elif self.kind == "bilstm":
                o, _ = self.lstm(e)
                h = o.max(dim=1).values
            else:  # cnn_lstm
                T = e.shape[1]
                c = torch.cat([torch.relu(cv(e.transpose(1, 2)))[:, :, :T] for cv in self.convs], dim=1)
                o, _ = self.lstm(c.transpose(1, 2))
                h = o.max(dim=1).values
            return self.fc(self.drop(h)).squeeze(-1)


def train_textnet(kind, tr_text, y_tr, va_text, y_va, seed, device="cpu", epochs=5, batch=64, max_len=300):
    if not TORCH:
        raise ImportError("PyTorch not installed")
    torch.manual_seed(seed)
    voc = Vocab(tr_text)
    Xtr, Xva = voc.encode(tr_text, max_len), voc.encode(va_text, max_len)
    net = TextNet(len(voc.itos), kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1, y_tr.sum())], dtype=torch.float32, device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best, best_state = np.inf, None
    for ep in range(epochs):
        net.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = lossf(net(xb.to(device)), yb.to(device))
            loss.backward(); opt.step()
        pv = predict_textnet((net, voc, max_len), va_text, device)
        vl = -np.mean(y_va * np.log(pv + 1e-9) + (1 - y_va) * np.log(1 - pv + 1e-9))
        if vl < best:  # early stopping on VALIDATION loss only
            best, best_state = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, voc, max_len


def predict_textnet(model, texts, device="cpu", batch=256) -> np.ndarray:
    net, voc, max_len = model
    net.eval()
    X = voc.encode(texts, max_len)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + batch]).to(device))).cpu().numpy())
    return np.concatenate(out)


def finetune_transformer(name, tr_text, y_tr, va_text, y_va, seed, device="cpu", epochs=2, batch=16, max_len=256):
    """Fine-tune a HF checkpoint (e.g. distilbert-base-uncased, bert-base-uncased, roberta-base)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    enc = tok(list(tr_text), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(y_tr, dtype=torch.long))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best, best_state = np.inf, None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for ids, am, yb in dl:
            opt.zero_grad()
            out = model(input_ids=ids.to(device), attention_mask=am.to(device), labels=yb.to(device))
            out.loss.backward(); opt.step()
        pv = predict_transformer((model, tok, max_len), va_text, device)
        vl = -np.mean(y_va * np.log(pv + 1e-9) + (1 - y_va) * np.log(1 - pv + 1e-9))
        print(f"  {name} epoch {ep + 1}: val_logloss={vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best:
            best, best_state = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, max_len


def predict_transformer(m, texts, device="cpu", batch=32) -> np.ndarray:
    model, tok, max_len = m
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(list(texts[i:i + batch]), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
            out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def count_params(model) -> int:
    net = model[0]
    return int(sum(p.numel() for p in net.parameters()))
