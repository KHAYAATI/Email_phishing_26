"""SYNTHETIC smoke-test fixture.

!!! These records are artificial. They exist ONLY to test that every phase of the pipeline executes. Any number
!!! computed on them is meaningless for science and is written to smoke_run/ (never to results/).

The generator deliberately plants the pathologies that the PACE-X audit must detect:
  * source-specific formatting artefacts (footers, header styles),
  * single-class corpora (phishing-only / legitimate-only),
  * phishing campaigns whose templates are re-used across corpora (near duplicates),
  * exact duplicates across corpora,
  * label-dependent missing metadata.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

LEGIT_TOPICS = ["meeting agenda for tomorrow", "quarterly budget review", "project status update",
                "lunch on friday", "draft contract comments", "team offsite planning", "conference travel",
                "server maintenance window", "invoice for consulting", "newsletter subscription"]
PHISH_HOOKS = ["your account has been suspended", "verify your password immediately", "unusual sign-in activity",
               "you have won a prize", "urgent wire transfer request", "update your billing information",
               "your mailbox is full", "confirm your identity to avoid closure", "inheritance claim pending",
               "security alert action required"]
DOMAINS_BAD = ["secure-login-update.com", "paypa1-verify.net", "192.168.13.7", "account-check.info",
               "bank-alerts-support.xyz", "mail-quota-upgrade.org"]
DOMAINS_GOOD = ["company.com", "university.edu", "partner.org", "news.example.com"]
_R = random.Random(99)
WORDS = ("please find attached the document we discussed regarding the schedule and the next steps for the "
         "team kindly review and reply at your earliest convenience thanks best regards").split() + [
    "".join(_R.choice("abcdefghijklmnoprstuvw") for _ in range(_R.randint(3, 9))) for _ in range(3000)]


def _sentence(rng: random.Random, n: int = 30) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _email(rng, phishing: bool, campaign: int | None, style: str) -> dict:
    if phishing:
        hook = PHISH_HOOKS[campaign % len(PHISH_HOOKS)] if campaign is not None else rng.choice(PHISH_HOOKS)
        dom = DOMAINS_BAD[(campaign or rng.randrange(99)) % len(DOMAINS_BAD)]
        body = (f"Dear customer, {hook}. Click http://{dom}/login?id={rng.randrange(10**6)} within 24 hours. "
                f"{_sentence(rng, 8)}.")
        subject = hook.title()
    else:
        topic = rng.choice(LEGIT_TOPICS)
        body = f"Hi, {topic}. {_sentence(rng)}. See https://{rng.choice(DOMAINS_GOOD)}/doc/{rng.randrange(999)}."
        subject = topic.capitalize()
    if style == "html":
        body = f"<html><body><p>{body}</p></body></html>"
    elif style == "footer":
        body = body + "\n-- \nSent via ListServ archive v2"
    elif style == "upper":
        subject = subject.upper()
    return {"subject": subject, "body": body}


def make_corpora(out_dir: Path, seed: int = 7, n: int = 400) -> list[tuple[str, Path]]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {  # name: (phishing rate, style, has_meta)
        "SYN_A": (0.45, "plain", True),
        "SYN_B": (0.40, "html", True),
        "SYN_C": (0.50, "footer", False),
        "SYN_D": (0.35, "upper", True),
        "SYN_PHISH_ONLY": (1.00, "plain", True),
        "SYN_LEGIT_ONLY": (0.00, "plain", False),
    }
    shared = [_email(rng, True, c, "plain") for c in range(6)]  # cross-corpus campaign seeds
    files = []
    for k, (name, (rate, style, meta)) in enumerate(spec.items()):
        rows = []
        for i in range(n):
            ph = rng.random() < rate
            camp = rng.randrange(10) if ph else None
            e = _email(rng, ph, camp, style)
            if ph and rng.random() < 0.08:  # re-use a shared template -> cross-corpus near/exact duplicate
                e = dict(shared[rng.randrange(len(shared))])
            year = 2005 + rng.randrange(15)
            rows.append({
                "sender": (f"user{rng.randrange(50)}@{rng.choice(DOMAINS_GOOD)}" if not ph else
                           f"support@{rng.choice(DOMAINS_BAD)}") if meta and not (ph and rng.random() < 0.5) else None,
                "receiver": f"emp{rng.randrange(80)}@company.com" if meta else None,
                "date": f"{year}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 28):02d}" if meta else None,
                "subject": e["subject"], "body": e["body"], "label": int(ph),
                "urls": int("http" in e["body"]),
            })
        df = pd.DataFrame(rows)
        if not meta:
            df = df.drop(columns=["sender", "receiver", "date"])
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        files.append({"name": name, "group": "SYN_COLLECTION", "role": "development", "path": path,
                      "semantics": {"SYN_C": "spam", "SYN_D": "advance_fee_fraud"}.get(name, "phishing")})
        if name == "SYN_A":   # a mirrored / derived copy (whitespace-changed) -> must be excluded as non-independent
            m = df.sample(frac=0.5, random_state=1).copy(); m["body"] = m["body"] + "  "
            mp = out_dir / "SYN_MIRROR.csv"; m.to_csv(mp, index=False)
            mirror = {"name": "SYN_MIRROR", "group": "SYN_MIRROR", "role": "derived_mirror", "path": mp, "semantics": "malicious_mixed"}
        if name == "SYN_PHISH_ONLY":
            reused = df.sample(30, random_state=2)
    # external LLM-style set: new phishing style + legitimate + 30 e-mails re-used from the development pool
    ext = []
    for i in range(n // 2):
        ph = rng.random() < 0.5
        body = (f"Dear valued member, as part of our annual compliance review we kindly ask you to confirm your "
                f"profile through the secure portal https://member-review{rng.randrange(9)}.net/confirm before Friday. "
                f"{_sentence(rng, 20)}") if ph else f"Hello team, {_sentence(rng, 25)}"
        ext.append({"subject": "Annual review" if ph else "Update", "body": body, "label": int(ph),
                    "origin": "llm" if ph else "human"})
    edf = pd.concat([pd.DataFrame(ext), reused.assign(origin="human")[["subject", "body", "label", "origin"]]], ignore_index=True)
    ep = out_dir / "SYN_EXT_LLM.csv"; edf.to_csv(ep, index=False)
    files += [mirror, {"name": "SYN_EXT_LLM", "group": "SYN_EXT_LLM", "role": "external_test_llm", "path": ep,
                       "semantics": "phishing", "origin_cols": ["origin"]}]
    return files
