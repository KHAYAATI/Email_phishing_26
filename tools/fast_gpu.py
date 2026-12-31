"""Fine-tuned encoders of the extension on the GPU. Settings of r1 (2 epochs, batch 32, lr 3e-5, 256 tokens, best epoch on
validation log-loss) with two technical changes: texts are tokenised once, and training runs in mixed precision.

    python tools/fast_gpu.py configs/project.yaml --hours 8 [--groups 0,1,2]
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from src.fast import pool as PL  # noqa: E402

NAMES = {"transformer": "distilbert-base-uncased", "transformer_amp": "distilbert-base-uncased", "tx_roberta-base": "roberta-base"}


class Tokens:
    """Token numbers of every message, computed once per encoder and kept on the local disk."""

    def __init__(self, tok, texts, max_len, path: Path):
        self.pad = tok.pad_token_id or 0; f = path.with_suffix(".npz")
        if f.exists():
            z = np.load(f); self.ids, self.p = z["ids"], z["p"]
            if len(self.p) == len(texts) + 1: return
        t0 = time.time(); L, I = [], []
        for i in range(0, len(texts), 10000):
            e = tok(texts[i:i + 10000], truncation=True, max_length=max_len, padding=False)["input_ids"]; L += [len(x) for x in e]; I.append(np.fromiter((v for x in e for v in x), np.int32))
        self.ids, self.p = np.concatenate(I), np.r_[0, np.cumsum(L)]; path.parent.mkdir(parents=True, exist_ok=True); np.savez(f, ids=self.ids, p=self.p)
        print(f"[GPU] {len(texts)} messages tokenised in {time.time() - t0:.0f} s", flush=True)

    def batch(self, rows, dev):
        import torch
        ln = (self.p[rows + 1] - self.p[rows]).astype(int); m = int(ln.max()); X = np.full((len(rows), m), self.pad, np.int64); k = np.arange(m)[None] < ln[:, None]
        X[k] = np.concatenate([self.ids[self.p[r]:self.p[r + 1]] for r in rows]); X, k = torch.from_numpy(X), torch.from_numpy(k.astype(np.int64))
        if dev == "cuda": X, k = X.pin_memory(), k.pin_memory()
        return {"input_ids": X.to(dev, non_blocking=True), "attention_mask": k.to(dev, non_blocking=True)}


class Trainer:
    def __init__(self, model, tokens: Tokens, chars: np.ndarray, seed: int, epochs=2, batch=32, lr=3e-5, wd=.01, warmup=.06, eval_batch=256, amp=True):
        import torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"; self.m = model.to(self.dev); self.tk, self.chars = tokens, chars; self.hist = []
        self.seed, self.epochs, self.bs, self.lr, self.wd, self.warmup, self.eb = seed, epochs, batch, lr, wd, warmup, eval_batch
        self.amp = amp and self.dev == "cuda"; self.bf16 = self.amp and torch.cuda.get_device_capability(0)[0] >= 8       # Ampere or newer
        self.dtype = torch.bfloat16 if self.bf16 else torch.float16

    def proba(self, rows):
        import torch
        self.m.eval(); out = np.zeros(len(rows), np.float32); order = np.argsort(self.tk.p[rows + 1] - self.tk.p[rows], kind="stable"); i = 0; bs = self.eb
        while i < len(order):
            b = order[i:i + bs]
            try:
                with torch.inference_mode(), torch.autocast(self.dev, dtype=self.dtype, enabled=self.amp):
                    z = self.m(**self.tk.batch(rows[b], self.dev)).logits
                out[b] = torch.softmax(z.float(), -1)[:, 1].cpu().numpy(); i += bs
            except torch.cuda.OutOfMemoryError:
                if bs <= 8: raise
                bs //= 2; torch.cuda.empty_cache()
        return out

    def fit(self, tr, y, va, yv):
        import torch
        from transformers import get_linear_schedule_with_warmup
        torch.manual_seed(self.seed); np.random.seed(self.seed); n = len(tr); steps = self.epochs * math.ceil(n / self.bs); ln = self.chars[tr]
        opt = torch.optim.AdamW(self.m.parameters(), lr=self.lr, weight_decay=self.wd, **({"fused": True} if self.dev == "cuda" else {}))
        sch = get_linear_schedule_with_warmup(opt, int(self.warmup * steps), steps); sc = torch.amp.GradScaler("cuda", enabled=self.amp and not self.bf16)
        rng = np.random.RandomState(self.seed); best, state = np.inf, None; Y = torch.as_tensor(y, dtype=torch.long, device=self.dev)
        for ep in range(self.epochs):
            t0 = time.time(); self.m.train(); perm = rng.permutation(n); c = self.bs * 50
            order = np.concatenate([(q := perm[i:i + c])[np.argsort(ln[q], kind="stable")] for i in range(0, n, c)])
            bi = [order[i:i + self.bs] for i in range(0, n, self.bs)]; rng.shuffle(bi); tot = torch.zeros((), device=self.dev)
            for b in bi:
                with torch.autocast(self.dev, dtype=self.dtype, enabled=self.amp):
                    loss = self.m(**self.tk.batch(tr[b], self.dev), labels=Y[torch.as_tensor(b, device=self.dev)]).loss
                sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0); sc.step(opt); sc.update(); sch.step(); opt.zero_grad(set_to_none=True)
                tot += loss.detach() * len(b)
            p = np.clip(self.proba(va), 1e-6, 1 - 1e-6); ll = float(-np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))); self.hist.append({"epoch": ep + 1, "train_loss": float(tot) / n, "val_logloss": ll, "seconds": round(time.time() - t0)})
            if not np.isfinite(ll): raise RuntimeError("the validation loss is not a number")
            if ll < best: best, state = ll, copy.deepcopy({k: v.detach().cpu() for k, v in self.m.state_dict().items()})
            elif ep >= 1: break
        self.m.load_state_dict(state); return self


def load(name, seed):
    import torch
    from transformers import AutoModelForSequenceClassification
    torch.manual_seed(seed); np.random.seed(seed)
    for i in range(5):                                       # the hub is sometimes unreachable for a moment
        try:
            m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2); return m.float()
        except OSError:
            if i == 4: raise
            time.sleep(20 * (i + 1)); torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--hours", type=float, default=8.0); ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--groups", default=""); ap.add_argument("--cap", type=int, default=100000); ap.add_argument("--tag", default="r2"); ap.add_argument("--work", default="data/processed/fast")
    ap.add_argument("--max_len", type=int, default=256); ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args(); start = a.start or time.time()
    if a.tag in ("r1", "v21"): raise SystemExit("the extension never writes into the confirmatory results")
    import torch
    from transformers import AutoTokenizer
    torch.set_float32_matmul_precision("high"); torch.set_num_threads(2); P = PL.Pool(a.config, a.cap, texts=True); texts = P.text; chars = np.array([len(t) for t in texts]); lab = P.all.label.values.astype(int)
    P.drop_texts(); tok, times, bad = {}, {}, 0
    if torch.cuda.is_available(): print(f"[GPU] {torch.cuda.get_device_name(0)}, mixed precision {'bf16' if torch.cuda.get_device_capability(0)[0] >= 8 else 'fp16'}", flush=True)
    for group, protocol, seed, key in PL.queue("gpu"):
        if a.groups and group.split()[0] not in a.groups.split(","): continue
        for job in P.folds(protocol, seed):
            if all(P.path(a.tag, protocol, t, key, seed).exists() for t in job["tests"]): continue
            name = NAMES[key]; need = float(np.median(times.get(name, [0])[-5:])) or 2 * float(np.median(times.get("distilbert-base-uncased", [0])[-5:]))
            if a.hours * 3600 - (time.time() - start) < need: print(f"[GPU] time limit reached before {key} {protocol} {job['fold']} s{seed}", flush=True); return
            t0 = time.time()
            for attempt in range(2):
                try:
                    if name not in tok: tok = {name: Tokens(AutoTokenizer.from_pretrained(name), texts, a.max_len, Path(a.work) / f"tokens_{name.replace('/', '_')}_{a.max_len}")}
                    T = Trainer(load(name, seed), tok[name], chars, seed, epochs=a.epochs).fit(job["tr"], lab[job["tr"]], job["va"], lab[job["va"]]); fit = time.time() - t0; msg = []
                    for t, rows in job["tests"].items():
                        p = T.proba(rows); P.save(a.tag, protocol, t, key, seed, rows, {"p": p}, {"fit_s": round(fit, 1), "train_n": len(job["tr"]), "backend": name, "precision": "bf16" if T.bf16 else "fp16" if T.amp else "fp32", "epochs": T.hist})
                        h, q = p >= .5, lab[rows] == 1; msg.append(f"{t} F1 {2 * (h & q).sum() / max(2 * (h & q).sum() + (h ^ q).sum(), 1):.4f}")
                    times.setdefault(name, []).append(time.time() - t0); print(f"[GPU] {key} {protocol} {job['fold']} s{seed}: {(time.time() - t0) / 60:.1f} min | {' '.join(msg)}", flush=True); break
                except Exception:  # noqa: BLE001
                    traceback.print_exc(); bad += attempt
                finally:
                    T = None; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
            if bad >= 3: raise SystemExit("three trainings failed twice: see the messages above")
    print(f"[GPU] queue finished in {(time.time() - start) / 3600:.1f} h, {bad} failed trainings", flush=True)


if __name__ == "__main__":
    main()
