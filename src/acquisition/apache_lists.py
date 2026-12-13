"""Modern legitimate e-mails from public Apache Software Foundation mailing-list archives (Pony Mail API).

Monthly archives are downloaded as mbox files from
    https://lists.apache.org/api/mbox.lua?list=<list>@<domain>&date=YYYY-MM
(the archive API documented by Apache Pony Mail). The lists, months and per-month cap are fixed in advance (LISTS,
MONTHS, MAX_PER_MONTH) so that the sample is not chosen after looking at results.

Every message is a real, legitimate e-mail written between 2016 and 2026 (user questions, developer discussion and
project announcements, which contain links). Automated notifications (JIRA, GitHub, CI bots, commit mails) are
removed, quoted reply text (lines starting with '>') is stripped so that replies do not duplicate their parent, and
messages shorter than 40 characters after cleaning are dropped. Limitation, stated in the paper: mailing-list mail is
technical and public; it is not a sample of personal or transactional legitimate mail.
"""
from __future__ import annotations

import hashlib
import mailbox
import re
import time
import urllib.request
from email.header import decode_header, make_header
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from src.acquisition.github_sources import _payload_text

API = "https://lists.apache.org/api/mbox.lua?list={lst}&date={ym}"
LISTS = ["user@spark.apache.org", "users@kafka.apache.org", "user@flink.apache.org", "users@airflow.apache.org",
         "users@tomcat.apache.org", "users@httpd.apache.org", "user@cassandra.apache.org", "users@maven.apache.org",
         "dev@community.apache.org", "announce@apache.org"]
MONTHS = [f"{y}-{m:02d}" for y in range(2016, 2027) for m in (1, 7)]
MAX_PER_MONTH = 150
_BOT_FROM = re.compile(r"(?i)(jira@|git@|github|noreply|no-reply|notifications?@|buildbot|jenkins|bot@|issues@|commits@|"
                       r"ci@|builds@|hudson|gitbox|sonar|dependabot|asfgit|asf-ci)")
_BOT_SUBJ = re.compile(r"(?i)^\s*(\[github\]|\[jira\]|\[jenkins\]|build failed|build is back|\[ci\]|\[jira created\]|"
                       r"\[jira updated\]|\[jira resolved\]|\[jira commented\]|svn commit|git commit|\[.*pull request)")


def download(dest: Path, lists=LISTS, months=MONTHS, sleep: float = 1.0, timeout: int = 60) -> list[dict]:
    """Download every (list, month) mbox once (resumable); returns a manifest with SHA-256 per file."""
    dest.mkdir(parents=True, exist_ok=True)
    man = []
    for lst in lists:
        for ym in months:
            f = dest / f"{lst.replace('@', '_at_')}_{ym}.mbox"
            if not f.exists():
                try:
                    req = urllib.request.Request(API.format(lst=lst, ym=ym), headers={"User-Agent": "PHISHGUARD-X research"})
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        f.write_bytes(r.read())
                    time.sleep(sleep)                                   # be polite to the archive server
                except Exception as exc:  # noqa: BLE001
                    man.append({"list": lst, "month": ym, "status": f"FAILED {type(exc).__name__}"})
                    continue
            b = f.read_bytes()
            man.append({"list": lst, "month": ym, "status": "OK", "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                        "file": f.name})
    return man


def _dec(v) -> str:
    try:
        return str(make_header(decode_header(str(v or ""))))
    except Exception:  # noqa: BLE001
        return str(v or "")


def strip_quotes(text: str) -> str:
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]
    t = "\n".join(lines)
    t = re.split(r"(?im)^\s*on .{5,200} wrote:\s*$", t)[0]           # drop the quoted tail of replies
    return t.strip()


def parse(dest: Path, max_per_month: int = MAX_PER_MONTH) -> pd.DataFrame:
    rows = []
    for f in sorted(dest.glob("*.mbox")):
        lst, ym = f.stem.rsplit("_", 1)
        kept = 0
        try:
            box = mailbox.mbox(str(f), create=False)
        except Exception:  # noqa: BLE001
            continue
        for msg in box:
            if kept >= max_per_month:
                break
            frm, subj = _dec(msg.get("From")), _dec(msg.get("Subject"))
            if _BOT_FROM.search(frm) or _BOT_SUBJ.search(subj):
                continue
            body, n_att = _payload_text(msg)
            body = strip_quotes(body)
            if len(body) < 40:
                continue
            try:
                dt = parsedate_to_datetime(str(msg.get("Date", "")))
            except Exception:  # noqa: BLE001
                dt = None
            thread = re.sub(r"(?i)^\s*((re|fwd?|aw)\s*:\s*)+", "", subj).strip().lower()
            rows.append({"source": "ApacheLists", "source_group": "apache_ponymail", "role": "external_test",
                         "row_id": f"{f.stem}:{kept}", "subject": subj, "body": body, "body_text": body, "sender": frm,
                         "receiver": lst.replace("_at_", "@"), "date": dt.isoformat() if dt else "",
                         "year": dt.year if dt else int(ym[:4]), "urls": "", "label": 0, "label_raw": "legitimate",
                         "semantic_class": "legitimate", "origin": "human", "n_attachments": n_att, "has_html": 0,
                         "sha256_raw": hashlib.sha256(msg.as_bytes()).hexdigest(),
                         "group": f"apache::{lst}::{thread[:120]}"})
            kept += 1
    return pd.DataFrame(rows)
