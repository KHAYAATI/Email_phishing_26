"""Shared utilities: configuration, paths, logging, seeding, hashing, JSON I/O, run registry."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load the YAML configuration; relative paths are resolved against the project root."""
    path = Path(path) if path else ROOT / "configs" / "project.yaml"
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path)
    return cfg


def P(cfg: dict, key: str) -> Path:
    """Absolute path for a configured directory (created if missing). Smoke runs are redirected."""
    rel = cfg["paths"][key]
    if cfg.get("project", {}).get("smoke") and key not in ("raw", "external"):
        rel = str(Path("smoke_run") / rel)
    p = ROOT / rel
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_logger(name: str = "pacex", cfg: dict | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if cfg is not None:
        fh = logging.FileHandler(P(cfg, "logs") / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # optional
        import torch  # type: ignore

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def md5_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class NpEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def dump_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, cls=NpEncoder, ensure_ascii=False)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def environment_report() -> dict:
    """Hardware / software fingerprint stored with every run."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for mod in ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "seaborn", "networkx",
                "torch", "transformers", "lightgbm", "xgboost", "datasketch", "pyarrow"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except Exception:
            info[mod] = None
    try:
        import psutil  # type: ignore

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        info["ram_gb"] = None
    try:
        import torch  # type: ignore

        info["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        info["cuda"] = False
    return info


@dataclass
class Status:
    """Integrity tracker: every phase/experiment reports here; nothing is silently skipped."""

    path: Path

    def _load(self) -> dict:
        if self.path.exists():
            return load_json(self.path)
        return {"phases": {}, "experiments": {}, "failures": [], "pending": []}

    def update(self, section: str, key: str, status: str, detail: str = "") -> None:
        lock = self.path.with_suffix(".lock")
        for _ in range(600):                       # simple cross-process lock (phases may run in parallel)
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); break
            except FileExistsError:
                if time.time() - lock.stat().st_mtime > 60:
                    lock.unlink(missing_ok=True)
                time.sleep(0.1)
        try:
            self._update(section, key, status, detail)
        finally:
            lock.unlink(missing_ok=True)

    def _update(self, section: str, key: str, status: str, detail: str = "") -> None:
        data = self._load()
        data.setdefault(section, {})[key] = {
            "status": status,  # DONE | FAILED | PENDING | SKIPPED_NOT_APPLICABLE
            "detail": detail,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if status == "FAILED":
            data["failures"].append({"section": section, "key": key, "detail": detail})
        dump_json(data, self.path)

    def get(self) -> dict:
        return self._load()


def status_tracker(cfg: dict) -> Status:
    return Status(P(cfg, "reports") / "integrity_status.json")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0


def peak_memory_mb() -> float | None:
    """Peak resident memory of this process (MB) when measurable."""
    try:
        import resource  # Unix

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if sys.platform != "darwin" else r / (1024 * 1024)
    except Exception:
        try:
            import psutil  # type: ignore

            return psutil.Process().memory_info().peak_wset / 1e6  # Windows
        except Exception:
            return None


def parse_dates(values, index=None):
    """Deterministic, row-wise parsing of e-mail dates to UTC timestamps (NaT when a value cannot be parsed).

    Why this exists.  ``pandas.to_datetime(column, errors="coerce")`` infers ONE format from the first non-null value
    of the column and turns every value written in another format into NaT.  On a column that mixes formats (RFC 2822
    headers, ISO strings, several corpora concatenated) the result for a given message therefore depends on which
    message happens to come first in the frame, i.e. on the composition and order of the batch.  That made the
    date-derived metadata features, the temporal split and the year of a message batch-dependent.

    Here every value is parsed on its own: RFC 2822 first (``email.utils``), then ISO 8601 / common formats
    (``pandas.Timestamp``).  Naive timestamps are taken as UTC.  The result for a string never depends on other rows.
    """
    import pandas as pd
    from email.utils import parsedate_to_datetime

    s = values if isinstance(values, pd.Series) else pd.Series(list(values) if values is not None else [], dtype=object)
    cache: dict = {}

    def one(v):
        if v is None or v is pd.NaT:
            return pd.NaT
        if isinstance(v, float) and v != v:
            return pd.NaT
        key = v if isinstance(v, str) else str(v)
        key = key.strip()
        if key in cache:
            return cache[key]
        t = pd.NaT
        if len(key) >= 6 and any(ch.isdigit() for ch in key) and key.lower() not in ("nan", "none", "nat"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")              # format-inference warnings of pandas.Timestamp
                try:
                    t = pd.Timestamp(parsedate_to_datetime(key))
                except Exception:  # noqa: BLE001  (not an RFC 2822 date)
                    try:
                        t = pd.Timestamp(key)
                    except Exception:  # noqa: BLE001  (unparseable or outside the representable range)
                        t = pd.NaT
            if t is not pd.NaT:
                try:
                    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
                    # same rule as pandas.to_datetime(errors="coerce"): a date outside the nanosecond range
                    # (years 1678-2261, e.g. a malformed header such as year 102) is a missing value
                    t = t.as_unit("ns") if 1678 <= t.year <= 2261 else pd.NaT
                except Exception:  # noqa: BLE001
                    t = pd.NaT
        cache[key] = t
        return t

    out = [one(v) for v in s.tolist()]
    idx = s.index if index is None else index
    try:
        vals = pd.DatetimeIndex(out, tz="UTC") if out else pd.DatetimeIndex([], tz="UTC")
    except Exception:  # noqa: BLE001  last resort: anything not representable becomes NaT
        vals = pd.DatetimeIndex(pd.to_datetime(pd.Series(out, dtype=object), utc=True, errors="coerce"))
    return pd.Series(vals.as_unit("ns"), index=idx)
