"""Recall of the near-duplicate search and sensitivity of the grouping to its thresholds (no training).

    python tools/minhash_sensitivity.py --config configs/project.yaml --out results_r1/tables/posthoc [--queries 3000]
1. Recall: a random sample of unique texts is compared with EVERY other unique text (exhaustive comparison of the 128-value
   signatures); the pairs found are then looked up among the links kept by the banded search, and the share of pairs that
   lie in one family, directly or through other links, is reported beside it.
2. Residual similarity: the same exhaustive comparison between a sample of locked-test messages and all development ones.
3. Thresholds: number and size of the families when the campaign threshold goes from 0.5 to 0.9 (MinHash links only,
   without the rare-domain links).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T = (0.5, 0.6, 0.7, 0.8, 0.9)


def similarities(Q: np.ndarray, R: np.ndarray, chunk: int = 20000):
    """Yields (offset, |Q| x chunk matrix of estimated Jaccard similarities); on the GPU when there is one."""
    Q, R = Q.astype(np.int64), R.astype(np.int64)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else None
    except ImportError:
        dev = None
    for i in range(0, len(R), chunk):
        r = R[i:i + chunk]
        if dev:
            q, t = torch.as_tensor(Q, device=dev), torch.as_tensor(r, device=dev)
            yield i, torch.cat([(q[j:j + 64, None, :] == t[None]).float().mean(2) for j in range(0, len(q), 64)]).cpu().numpy()
        else:
            s = np.zeros((len(Q), len(r)), np.float32)
            for c in range(Q.shape[1]):
                s += Q[:, c][:, None] == r[:, c][None]
            yield i, s / Q.shape[1]


def components(n, a, b):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/project.yaml"); ap.add_argument("--out", default="results_r1/tables/posthoc")
    ap.add_argument("--queries", type=int, default=3000); ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    import run_all as R
    from src.preprocessing import splits as S
    from src.utils import P, load_config
    cfg = load_config(a.config); proc = P(cfg, "processed"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(proc / "minhash_cache.pkl", "rb") as fh:
        c = pickle.load(fh)
    sig = np.asarray(c["sigs"]); n = len(sig); z = np.load(proc / "campaign_links.npz")
    la, lb, sim = z["a"], z["b"], z["sim"]; rng = np.random.default_rng(a.seed)
    # 1. recall of the banded search
    q = np.sort(rng.choice(n, min(a.queries, n), replace=False)); code = np.sort(np.minimum(la, lb).astype(np.int64) * n + np.maximum(la, lb))
    found = {t: [0, 0] for t in T}; bins = {t: [0, 0] for t in T}; fam = {t: 0 for t in T}
    lab = components(n, la, lb)                          # campaign families by the MinHash links alone
    for off, M in similarities(sig[q], sig):
        i, j = np.nonzero(M >= T[0]); s = M[i, j]; g, h = q[i], j + off
        keep = (g != h) & ~(np.isin(h, q) & (h < g)); g, h, s = g[keep], h[keep], s[keep]
        k = np.minimum(g, h).astype(np.int64) * n + np.maximum(g, h)
        pos = np.searchsorted(code, k); hit = code[np.minimum(pos, len(code) - 1)] == k if len(code) else np.zeros(len(k), bool)
        for x, t in enumerate(T):
            m = s >= t - 1e-6; found[t][0] += int(hit[m].sum()); found[t][1] += int(m.sum()); fam[t] += int((lab[g[m]] == lab[h[m]]).sum())
            top = T[x + 1] if x + 1 < len(T) else 1.01
            m &= s < top - 1e-6; bins[t][0] += int(hit[m].sum()); bins[t][1] += int(m.sum())
    rec = pd.DataFrame([{"jaccard_at_least": t, "pairs": found[t][1], "recall": found[t][0] / max(found[t][1], 1),
                         "pairs_in_bin": bins[t][1], "recall_in_bin": bins[t][0] / max(bins[t][1], 1),
                         "same_family_or_linked": fam[t] / max(found[t][1], 1)} for t in T])
    rec.insert(0, "queries", len(q)); rec.to_csv(out / "minhash_recall.csv", index=False); print(rec.to_string())
    # 2. residual similarity between the locked test and the development part of the grouped split
    df = R._data(cfg); u = {h: i for i, h in enumerate(c["uniq"])}; ui = df["h_norm"].map(u).values.astype(int)
    lock = S.locked_split(df, cfg).values
    te = rng.choice(np.where(lock == "locked_test")[0], min(a.queries, int((lock == "locked_test").sum())), replace=False)
    dev = np.unique(ui[lock == "devel"]); best = np.zeros(len(te), np.float32)
    for _, M in similarities(sig[ui[te]], sig[dev]):
        best = np.maximum(best, M.max(1))
    res = pd.DataFrame([{"test_messages": len(te), "jaccard_at_least": t, "with_development_neighbour": int((best >= t - 1e-6).sum()),
                         "share": float((best >= t - 1e-6).mean())} for t in (0.3, 0.4) + T])
    res.to_csv(out / "residual_similarity_locked_test.csv", index=False); print(res.to_string())
    # 3. grouping under other thresholds
    rows = []
    for t in T:
        m = sim >= t - 1e-6; fam = components(n, la[m], lb[m])[ui]; vc = pd.Series(fam).value_counts()
        inter = np.intersect1d(np.unique(fam[lock == "locked_test"]), np.unique(fam[lock == "devel"]))
        rows.append({"campaign_threshold": t, "links": int(m.sum()), "families": int(len(vc)), "families_over_1": int((vc > 1).sum()),
                     "messages_in_families_over_1": int(vc[vc > 1].sum()), "largest_family": int(vc.max()), "families_on_both_sides_of_the_split": int(len(inter))})
    pd.DataFrame(rows).to_csv(out / "minhash_threshold_sensitivity.csv", index=False); print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
