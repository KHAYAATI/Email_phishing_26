"""Experts, gates and classical baselines of the extension, in parallel. Same models and settings as tools/run_ext.py.

    python tools/fast_cpu.py configs/project.yaml --hours 8 [--workers 0] [--groups 1,2,3]
What is faster: texts are read once for all folds (src/fast), every expert of every inner fold is a separate process, the
nearest neighbours of the novelty score are searched on the GPU. Nothing is approximated: tests/test_fast.py compares the
scores with the original code. A fold is written when it is complete and skipped when it exists.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")   # one core per process
import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from src.fast import pool as PL  # noqa: E402
from src.fast.ngrams import Counts  # noqa: E402
from src.models.pacex2 import V2Config, _logit, cbr_weights  # noqa: E402
from src.models.pacex2_gates import GATES, _Gate, campaign_groups  # noqa: E402

LIN = ["mnb", "logreg", "linsvm", "tfidf_word"]
EXPERTS = list(V2Config().experts)
NEED = {"nbsvm": "W", "mnb": "W", "lr_char": "C", "svm": "X", "cue_gbm": "D", "emb": "E"}       # matrix read by each expert
COST = {"svm": 9, "lr_char": 8, "tfidf_word": 6, "logreg": 7, "linsvm": 9, "cue_gbm": 5, "nbsvm": 4, "emb": 3, "mnb": 1}
J: dict = {}                      # inputs of the current fold, shared with the worker processes by fork


# ------------------------------------------------------------------------------------------------ tasks
def expert(name, seed, tr, cbr, evals):
    """One expert of PACE-X v2.1 (src.models.pacex2._Experts, one expert at a time) fitted on rows tr of the training matrix."""
    y, corpus = J["y"][tr], J["corpus"][tr]; w = cbr_weights(y, corpus, V2Config().cbr_power) if cbr else np.ones(len(y)); full = len(tr) == len(J["y"])
    cut = (lambda X: X) if full else (lambda X: X[tr])
    if name == "nbsvm":
        ones = lambda X: sp.csr_matrix((np.ones(X.nnz, np.float32), X.indices, X.indptr), shape=X.shape)  # noqa: E731
        X = ones(cut(J["W"])); p = np.asarray(X[y == 1].sum(0)).ravel() + 1.0; q = np.asarray(X[y == 0].sum(0)).ravel() + 1.0
        r = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32); nb = lambda X: ones(X).multiply(r).tocsr()  # noqa: E731
        m = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(X.multiply(r).tocsr(), y, sample_weight=w); f = lambda v: m.decision_function(nb(v["W"]))  # noqa: E731
    elif name == "lr_char":
        m = LogisticRegression(C=4.0, max_iter=2000, random_state=seed).fit(cut(J["C"]), y, sample_weight=w); f = lambda v: m.decision_function(v["C"])  # noqa: E731
    elif name == "mnb":
        m = MultinomialNB(alpha=0.1).fit(cut(J["W"]), y, sample_weight=w)
        def f(v):
            lp = m.predict_log_proba(v["W"]); return lp[:, 1] - lp[:, 0]
    elif name == "svm":
        m = LinearSVC(C=0.5, random_state=seed).fit(cut(J["X"]), y, sample_weight=w); f = lambda v: m.decision_function(v["X"])  # noqa: E731
    elif name == "cue_gbm":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed).fit(J["D"][tr], y, sample_weight=w); f = lambda v: _logit(m.predict_proba(v["D"])[:, 1])  # noqa: E731
    elif name == "emb":
        m = LogisticRegression(C=4.0, max_iter=3000, random_state=seed).fit(J["E"][tr], y, sample_weight=w); f = lambda v: m.decision_function(v["E"])  # noqa: E731
    return {k: np.clip(f(v), -30, 30) for k, v in evals.items()}


def baseline(name, seed, cbr):
    """Baselines of r1 (src.models.baselines), with or without the CBR weights of PACE-X v2.1."""
    y = J["y"]; w = cbr_weights(y, J["corpus"], 0.5) if cbr else None; k_ = "T" if name == "tfidf_word" else "X"; X, get = J[k_], (lambda v: v[k_])
    m = {"mnb": lambda: MultinomialNB(alpha=0.1), "logreg": lambda: LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=seed),
         "linsvm": lambda: CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=seed), cv=3, method="sigmoid"),
         "tfidf_word": lambda: LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=seed)}[name]()
    m.fit(X, y, sample_weight=w) if w is not None else m.fit(X, y)
    return {k: m.predict_proba(get(v))[:, 1] for k, v in J["evals"].items()}


def task(t):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):                        # one core per process, whatever the libraries were told before
        return _task(t)


def _task(t):
    t0 = time.time()
    if t[0] == "oof":
        _, reg, k, e, cbr = t; tr, te = J["split"][reg][k]
        r = expert(e, J["seed"], tr, cbr, {"oof": {NEED[e]: J[NEED[e]][te]}})
    elif t[0] == "final":
        r = expert(t[1], J["seed"], np.arange(len(J["y"])), t[2], J["evals"])
    else:
        r = baseline(t[1], J["seed"], t[2])
    return t, r, time.time() - t0


def _worker():
    """Dies with the runner, and is the first to go if the machine runs out of memory (the runner then starts it again)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, 9); Path("/proc/self/oom_score_adj").write_text("700")
    except OSError:
        pass


def _near(a):
    from src.features.embeddings import knn_novelty
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1): return knn_novelty(J["all_E"][a[0]], J["all_E"][a[1]], k=10)


class Neighbours:
    """Novelty score of many (messages, reference messages) pairs: on the GPU in a separate process, else on all cores."""

    def __init__(self, folder, E, workers):
        self.f, self.E, self.w, self.p = Path(folder), E, workers, None
        if shutil.which("nvidia-smi") or os.environ.get("FAST_KNN_FORCE"): self.start()

    def start(self):
        self.p = subprocess.Popen([sys.executable, str(ROOT / "tools/fast_knn.py"), str(self.f)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        if self.p.stdout.readline().strip() != "ready": self.p = None; print("   GPU search of neighbours unavailable: processor used", flush=True)

    def __call__(self, pairs):
        for _ in range(2):
            if self.p is None: break
            try:
                np.savez(self.f / "knn_in.npz", **{f"{c}{i}": v for i, pr in enumerate(pairs) for c, v in zip("qr", pr)}); self.p.stdin.write("go\n"); self.p.stdin.flush()
                if self.p.stdout.readline().strip() != "ok": raise OSError("no answer")
                with np.load(self.f / "knn_out.npz") as z: return [z[str(i)] for i in range(len(pairs))]
            except OSError as e:
                print("   GPU search of neighbours failed:", e, flush=True); self.p.kill(); self.start()
        J["all_E"] = self.E; cut = [(q[i:i + 1024], r) for q, r in pairs for i in range(0, len(q), 1024)]
        with ProcessPoolExecutor(self.w, mp_context=get_context("fork"), initializer=_worker) as ex: v = np.concatenate(list(ex.map(_near, cut)))
        J.pop("all_E"); return np.split(v, np.cumsum([len(q) for q, _ in pairs])[:-1])


# ------------------------------------------------------------------------------------------------ one fold
class Cpu:
    def __init__(self, a):
        self.a = a; t0 = time.time(); self.p = PL.Pool(a.config, a.cap, texts=True); cpu = os.cpu_count() or 2; self.out = Path(a.work)
        import psutil
        PL.prepare(self.p, self.out, max(1, cpu - 1), a.emb_model); self.camp = None; self.p.drop_texts()
        self.cw, self.cc, self.cb = (Counts(self.out, n) for n in ("word", "char", "base")); z = np.load(self.out / "row.npz"); self.r = {k: z[k] for k in z.files}
        self.E = np.load(self.out / "emb.npy"); ram = psutil.virtual_memory().available / 2 ** 30
        self.workers = a.workers or max(1, cpu - (1 if cpu > 4 else 0))
        self.near = Neighbours(self.out, self.E, self.workers); self.scale = 1.0; print(f"[CPU] ready in {(time.time() - t0) / 60:.1f} min | {cpu} cores, {ram:.0f} GB free, {self.workers} processes", flush=True)

    def views(self, job):
        f = self.p.cfg["features"]; tr = job["tr"]; r = self.r
        w = self.cw.fit(tr, f["min_df"], f["max_features_word"]); c = self.cc.fit(tr, f["min_df"], f["max_features_char"]); need_b = any(u in job["units"] for u in ("cbr", "base"))
        b = self.cb.fit(tr, 2, self.a.base_features, np.float64) if need_b else None
        sc = {k: StandardScaler().fit(r[k][tr]) for k in ("struct", "url", "meta")}
        def dense(i):
            z = [np.nan_to_num(sc[k].transform(r[k][i]) * av[:, None]) for k, av in (("struct", np.ones(len(i))), ("url", r["url_a"][i]), ("meta", r["meta_a"][i]))]
            return np.hstack([r["cues"][i], *z, np.column_stack([r["url_a"][i], r["meta_a"][i]])])
        both = lambda a, b: sp.hstack([a, b]).tocsr()  # noqa: E731
        ev = {k: {"W": w.rows(i), "C": c.rows(i), "D": dense(i), "E": self.E[i], **({"T": b.rows(i)} if b else {})} for k, i in {"__val": job["va"], **job["tests"]}.items()}
        for v in ev.values(): v["X"] = both(v["W"], v["C"])
        return {"W": w.train, "C": c.train, "X": both(w.train, c.train), "T": b.train if b else None, "D": dense(tr), "E": self.E[tr], "evals": ev}

    def need(self, t):
        """Memory of a task in bytes, from the number of values it copies (measured; LinearSVC works on its own float64 copy)."""
        oof = t[0] == "oof"; e = t[3] if oof else t[1]; n = len(J["split"][t[1]][t[2]][0]) / len(J["y"]) if oof else 1.0
        k, c = ("X", 9) if (t[0], e) == ("base", "mnb") else {"svm": ("X", 30), "linsvm": ("X", 29), "logreg": ("X", 3), "lr_char": ("C", 3), "nbsvm": ("W", 26), "mnb": ("W", 12), "tfidf_word": ("T", 3)}.get(e, ("E", 0))
        return 4e8 + (c + 8 * oof) * n * (J[k].nnz if k != "E" else J["E"].size)

    def pool_run(self, tasks):
        """Runs the tasks in parallel, as many as the free memory allows. If the system still kills a process, the tasks
        that are not finished start again with half the memory and half the processes."""
        import psutil
        res = {}; tasks = list(tasks)
        while len(res) < len(tasks):
            todo = [t for t in tasks if t not in res]; budget = max(1.0, (psutil.virtual_memory().available - 3e9) * .85 * self.scale); run, used = {}, 0.0
            try:
                with ProcessPoolExecutor(min(self.workers, len(todo)), mp_context=get_context("fork"), initializer=_worker) as ex:
                    while todo or run:
                        for t in list(todo):
                            if len(run) >= self.workers: break
                            m = self.need(t)
                            if used + m <= budget or not run: run[ex.submit(task, t)] = m; used += m; todo.remove(t)
                        done, _ = wait(run, timeout=1800, return_when=FIRST_COMPLETED)
                        if not done:                         # no task finished in 30 minutes: a process is blocked
                            for p in list(ex._processes.values()): p.kill()
                            raise BrokenProcessPool("blocked")
                        for f in done: used -= run.pop(f); t, r, _s = f.result(); res[t] = r
            except (BrokenProcessPool, MemoryError):
                if self.scale < .1: raise
                self.scale /= 2; self.workers = max(1, self.workers // 2); print(f"   memory: the remaining tasks start again with {self.workers} processes", flush=True)
        return res

    def run(self, job):
        t0 = time.time(); seed, units = job["seed"], job["units"]; d = self.p.all.iloc[job["tr"]]; y = d.label.values.astype(int); corpus = d.source.values
        J.clear(); J.update(self.views(job), y=y, corpus=corpus, seed=seed, split={}); t1 = time.time()
        regs = (["rand", "camp", "loco"] if "gates" in units else []) or (["rand"] if "id" in units else [])
        for g in regs:
            if g == "loco": gr = corpus; k = min(4, len(np.unique(gr)))
            elif g == "rand": gr = np.random.RandomState(seed).randint(0, 3, len(y)); k = 3
            else: gr = campaign_groups(d); k = min(3, len(np.unique(gr)))
            J["split"][g] = [(a, b) for a, b in GroupKFold(n_splits=k).split(np.zeros((len(y), 1)), y, gr) if len(np.unique(y[a])) > 1]
        tasks = []
        if "gates" in units: tasks += [("oof", g, k, e, True) for g in regs for k in range(len(J["split"][g])) for e in EXPERTS] + [("final", e, True) for e in EXPERTS]
        if "id" in units: tasks += [("oof", "rand", k, e, False) for k in range(len(J["split"]["rand"])) for e in EXPERTS] + [("final", e, False) for e in EXPERTS]
        tasks += [("base", b, c) for u, c in (("cbr", True), ("base", False)) if u in units for b in LIN]
        tasks.sort(key=lambda t: -COST[t[3] if t[0] == "oof" else t[1]] * (1.4 if t[0] != "oof" else 1)); nov = {}
        if "gates" in units:                                 # searched before the worker processes are started
            rows = {"__val": job["va"], **job["tests"]}; ask = [(g, b, job["tr"][b], job["tr"][a]) for g in regs for a, b in J["split"][g]] + [("eval", k, i, job["tr"]) for k, i in rows.items()]
            nov.update({g: np.zeros(len(y)) for g in regs}, eval={})
            for (g, k, _, _), v in zip(ask, self.near([(q, r) for _, _, q, r in ask])):
                if g == "eval": nov["eval"][k] = v
                else: nov[g][k] = v
        t2 = time.time(); R = self.pool_run(tasks); t3 = time.time(); c = V2Config(); f1 = {}

        def oof(g, cbr):
            S = np.full((len(y), len(EXPERTS)), np.nan)
            for k, (_, te) in enumerate(J["split"][g]):
                S[te] = np.column_stack([R[("oof", g, k, e, cbr)]["oof"] for e in EXPERTS])
            return S, ~np.isnan(S).any(1)

        def tau(p):                                          # abstention threshold on validation, as in PACE-X v2.1
            yv = self.p.all.label.values[job["va"]].astype(int); conf = np.abs(p - .5); err = (p >= .5).astype(int) != yv
            o = np.argsort(-conf); risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1); ok = np.where(risk <= c.target_risk)[0]
            return float(conf[o][ok.max()]) if len(ok) else .5

        def put(model, outs, **meta):
            for t, o in outs.items():
                self.p.save(self.a.tag, job["protocol"], t, model, seed, job["tests"][t], o, {"fit_s": round(t3 - t1, 1), "train_n": len(y), **meta})
            h = outs[next(iter(outs))]["p"] >= .5; q = self.p.all.label.values[job["tests"][next(iter(outs))]] == 1; f1[model] = 2 * (h & q).sum() / max(2 * (h & q).sum() + (h ^ q).sum(), 1)
        final = lambda cbr: {k: np.column_stack([R[("final", e, cbr)][k] for e in EXPERTS]) for k in J["evals"]}  # noqa: E731
        if "gates" in units:
            S = {g: oof(g, True) for g in regs}; F = final(True)
            for name, (rg, kind) in GATES.items():
                s, n, yy, cc = (np.concatenate(x) for x in zip(*[(S[g][0][S[g][1]], nov[g][S[g][1]], y[S[g][1]], corpus[S[g][1]]) for g in rg]))
                gate = _Gate(kind).fit(s, n, yy, cc, c); P = {k: gate.proba(F[k], nov["eval"][k]) for k in F}; th = tau(P["__val"]); outs = {}
                for t in job["tests"]:
                    outs[t] = {"p": P[t], "abstain": (np.abs(P[t] - .5) < th).astype(int)}
                    if name == "PACEX2": outs[t].update(novelty=nov["eval"][t], **{f"s_{e}": F[t][:, j] for j, e in enumerate(EXPERTS)})
                put(name, outs, tau=th, gate=json.dumps(gate.lr.coef_.ravel().tolist()))
        if "id" in units:                                    # PACE-X v2.1-ID: no CBR, random folds, no novelty
            s, ok = oof("rand", False); F = final(False); sc = StandardScaler().fit(s[ok]); lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(s[ok]), y[ok])
            P = {k: lr.predict_proba(sc.transform(v))[:, 1] for k, v in F.items()}; th = tau(P["__val"])
            put("PACEX2_ID", {t: {"p": P[t], "abstain": (np.abs(P[t] - .5) < th).astype(int)} for t in job["tests"]}, tau=th)
        for u, cb in (("cbr", True), ("base", False)):
            if u in units:
                for b in LIN: put(b + ("_cbr" if cb else ""), {t: {"p": R[("base", b, cb)][t]} for t in job["tests"]})
        J.clear(); gc.collect()
        print(f"[CPU] {job['protocol']} {job['fold']} s{seed}: {(time.time() - t0) / 60:.1f} min (features {t1 - t0:.0f} s, neighbours {t2 - t1:.0f} s, models {t3 - t2:.0f} s) | "
              + " ".join(f"{m} {v:.4f}" for m, v in f1.items() if m in ("PACEX2", "G_both_static", "PACEX2_ID", "linsvm_cbr", "linsvm")), flush=True)


def models_of(units):
    m = []
    for u in units: m += list(GATES) if u == "gates" else [f"{b}_cbr" for b in LIN] if u == "cbr" else LIN if u == "base" else ["PACEX2_ID"]
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--hours", type=float, default=8.0); ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=0); ap.add_argument("--groups", default=""); ap.add_argument("--cap", type=int, default=100000); ap.add_argument("--tag", default="r2")
    ap.add_argument("--work", default="data/processed/fast"); ap.add_argument("--emb_model", default="sentence-transformers/all-MiniLM-L6-v2"); ap.add_argument("--base_features", type=int, default=100000)
    a = ap.parse_args(); start = a.start or time.time()
    if a.tag in ("r1", "v21"): raise SystemExit("the extension never writes into the confirmatory results")
    run = Cpu(a); times, bad = [], 0
    for group, protocol, seed, units in PL.queue("cpu"):
        if a.groups and group.split()[0] not in a.groups.split(","): continue
        for job in run.p.folds(protocol, seed):
            job["units"] = [u for u in units.split(",") if not all(run.p.path(a.tag, protocol, t, m, seed).exists() for m in models_of([u]) for t in job["tests"])]
            if not job["units"]: continue
            left = a.hours * 3600 - (time.time() - start); need = float(np.median(times[-5:])) if times else 0
            if left < need: print(f"[CPU] time limit reached before {protocol} {job['fold']} s{seed}", flush=True); return
            t = time.time()
            try:
                run.run(job); times.append(time.time() - t)
            except Exception:  # noqa: BLE001
                bad += 1; traceback.print_exc(); J.clear(); gc.collect()
                if bad >= 5: raise SystemExit("five folds failed: see the messages above")
    print(f"[CPU] queue finished in {(time.time() - start) / 3600:.1f} h, {bad} failed folds", flush=True)


if __name__ == "__main__":
    main()
