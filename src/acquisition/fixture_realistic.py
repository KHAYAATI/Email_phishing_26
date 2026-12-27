"""REALISTIC SYNTHETIC FIXTURE - same file layout, column names and label encodings as the six real sources.

!!! Artificial content. Used only to test the full registry path (acquisition layout -> provenance -> audit ->
!!! training -> reports) end-to-end. Numbers computed on it are meaningless and are written to smoke_run/.

Schemas reproduced (verified on the source pages, 2 Dec 2026):
  zenodo_champa/<11 CSV>   CEAS_08, Nazario, Nigerian_Fraud, SpamAssasin, TREC_*: sender,receiver,date,subject,body,label,urls
                           Enron, Ling: subject,body,label ; Nazario_5 / Nigerian_5 : same 7-column schema
  hf_puyang_seven          text,subject,label,sender,receiver,date,urls,dataset_name   (mirror of the Zenodo corpora)
  hf_jmmrcp_ibm            features,target,No_of_Characters                             (train / test splits)
  hf_drorrabin             text,email_type with the prompt prefix and "Phishing Email"/"Safe Email" labels
  kaggle_greco_human_llm   {human-generated, llm-generated} x {legit.csv, phishing.csv}; human files in the 7-column
                           Zenodo schema (copies of development e-mails), LLM files as text,label with unquoted commas
  mendeley_spaphish        Spanish e-mails with Subject, Body, Label (+ other annotation variables)
Pathologies planted: a 300,000-character body, NUL bytes, embedded newlines and quotes, a Latin-1 encoded file,
unparseable dates, empty bodies, an invalid label value, exact and near duplicates across corpora.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from src.acquisition.synthetic import DOMAINS_BAD, DOMAINS_GOOD, LEGIT_TOPICS, PHISH_HOOKS, WORDS

SPAM = ["cheap meds online no prescription", "lose weight fast guaranteed", "refinance your mortgage today",
        "hot stock tip will triple", "replica watches discount", "casino bonus free spins"]
FRAUD = ["I am the son of the late minister and need your help to transfer 25 million dollars",
         "barrister seeks a foreign partner for an unclaimed inheritance fund",
         "compensation payment of 2.5 million approved in your name contact the courier"]


def _w(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _msg(rng, kind, camp=None):
    if kind == "phishing":
        hook = PHISH_HOOKS[(camp if camp is not None else rng.randrange(99)) % len(PHISH_HOOKS)]
        dom = DOMAINS_BAD[(camp or rng.randrange(99)) % len(DOMAINS_BAD)]
        return hook.title(), f"Dear customer, {hook}. Click http://{dom}/login?id={rng.randrange(10**6)} now. {_w(rng, 15)}"
    if kind == "spam":
        s = rng.choice(SPAM)
        return s.upper(), f"{s}!!! visit http://promo{rng.randrange(40)}.biz/offer {_w(rng, 20)}"
    if kind == "fraud":
        return "URGENT BUSINESS PROPOSAL", f"{rng.choice(FRAUD)}. Reply with your bank details. {_w(rng, 25)}"
    t = rng.choice(LEGIT_TOPICS)
    return t.capitalize(), f"Hi, {t}. {_w(rng, 30)}. See https://{rng.choice(DOMAINS_GOOD)}/doc/{rng.randrange(999)}"


def _date(rng):
    r = rng.random()
    if r < 0.05:
        return "not a date"
    return f"Tue, {rng.randrange(1, 28):02d} Aug {rng.randrange(1998, 2022)} {rng.randrange(24):02d}:10:00 -0700"


def _zenodo_rows(rng, n, pos_kind, pos_rate, full_schema=True):
    rows = []
    for _ in range(n):
        pos = rng.random() < pos_rate
        subj, body = _msg(rng, pos_kind if pos else "legit", camp=rng.randrange(12) if pos else None)
        r = {"subject": subj, "body": body, "label": int(pos)}
        if full_schema:
            r.update({"sender": f"x{rng.randrange(99)}@{rng.choice(DOMAINS_BAD if pos else DOMAINS_GOOD)}",
                      "receiver": f"u{rng.randrange(99)}@company.com", "date": _date(rng), "urls": int("http" in body)})
        rows.append(r)
    return rows


def make_realistic(raw: Path, n: int = 260, seed: int = 11) -> None:
    rng = random.Random(seed)
    z = raw / "zenodo" / "zenodo_champa"
    z.mkdir(parents=True, exist_ok=True)
    spec = {  # file: (positive kind, positive rate, full 7-column schema)
        "CEAS_08": ("spam", 0.55, True), "Enron": ("spam", 0.5, False), "Ling": ("spam", 0.17, False),
        "Nazario": ("phishing", 1.0, True), "Nazario_5": ("phishing", 0.5, True), "Nigerian_Fraud": ("fraud", 1.0, True),
        "Nigerian_5": ("fraud", 0.5, True), "SpamAssasin": ("spam", 0.3, True), "TREC_05": ("spam", 0.55, True),
        "TREC_06": ("spam", 0.6, True), "TREC_07": ("spam", 0.65, True),
    }
    frames = {}
    for name, (kind, rate, full) in spec.items():
        df = pd.DataFrame(_zenodo_rows(rng, n, kind, rate, full))
        if name == "Nazario_5":   # derived variant: re-uses 40 Nazario-style messages
            df.loc[:39, ["subject", "body"]] = frames["Nazario"].loc[:39, ["subject", "body"]].values
        if name == "TREC_05":     # pathologies
            df.loc[0, "body"] = "<html><body>" + "A" * 300000 + "\n\"quoted\" line\n</body></html>"
            df.loc[1, "body"] = "contains a NUL \x00 byte and\nseveral\nlines"
            df.loc[2, "body"] = ""
            df["label"] = df["label"].astype(object); df.loc[3, "label"] = "unknown"
        frames[name] = df
        enc = "latin-1" if name == "Ling" else "utf-8"
        if name == "Ling":
            df.loc[0, "body"] = "Résumé élève café — Latin-1 encoded corpus"
        # Python <= 3.10's csv writer cannot write a NUL byte: write a placeholder, then put the NUL back in the raw file
        txt = df.replace({"\x00": "@@NUL@@"}, regex=True).to_csv(index=False).replace("@@NUL@@", "\x00")
        (z / f"{name}.csv").write_bytes(txt.encode(enc, errors="replace"))

    # HF puyang mirror: same constituent corpora (copies of Zenodo rows with renamed columns + dataset_name)
    m = raw / "huggingface" / "hf_puyang_seven" / "default"
    m.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, tag in [("CEAS_08", "CEAS-08"), ("Enron", "Enron"), ("Ling", "Ling"), ("SpamAssasin", "Assassin"),
                      ("TREC_05", "TREC-05"), ("TREC_06", "TREC-06"), ("TREC_07", "TREC-07")]:
        d = frames[name].iloc[4:90].rename(columns={"body": "text"}).copy()
        d["dataset_name"] = tag
        parts.append(d)
    pd.concat(parts).to_csv(m / "train-00000.csv", index=False)

    # HF IBM: features / target / No_of_Characters, train + test splits
    ib = raw / "huggingface" / "hf_jmmrcp_ibm" / "default"
    ib.mkdir(parents=True, exist_ok=True)
    for split, k in (("train", 200), ("test", 60)):
        rows = []
        for _ in range(k):
            pos = rng.random() < 0.5
            _, body = _msg(rng, "spam" if pos else "legit")
            rows.append({"features": body, "target": int(pos), "No_of_Characters": len(body)})
        pd.DataFrame(rows).to_csv(ib / f"{split}-00000.csv", index=False)

    # HF drorrabin: prompt prefix + string labels
    dr = raw / "huggingface" / "hf_drorrabin" / "default"
    dr.mkdir(parents=True, exist_ok=True)
    for split, k in (("train", 200), ("test", 60)):
        rows = []
        for _ in range(k):
            pos = rng.random() < 0.4
            subj, body = _msg(rng, "phishing" if pos else "legit", camp=rng.randrange(50, 60) if pos else None)
            rows.append({"text": f"Is the following email safe or phishing?? Subject: {subj}\n{body}",
                         "email_type": "Phishing Email" if pos else "Safe Email"})
        pd.DataFrame(rows).to_csv(dr / f"{split}-00000.csv", index=False)

    # Kaggle Greco: the REAL layout is four files, {human-generated, llm-generated} x {legit.csv, phishing.csv}.
    #   human-generated/*.csv   7-column Zenodo schema, copied from the development corpora (must be purged by the audit)
    #   llm-generated/legit.csv "text,label", properly quoted; the in-file label is NOT the class (it is 1 here, as in
    #                           the real file, where a label-driven ingestion mapped every legitimate e-mail to "malicious")
    #   llm-generated/phishing.csv "text,label" with UNQUOTED commas in the text: a standard CSV parser sees a variable
    #                           number of fields, drops lines and keeps text fragments (the v2.1 ingestion defect)
    kg = raw / "kaggle" / "kaggle_greco_human_llm"
    (kg / "human-generated").mkdir(parents=True, exist_ok=True)
    (kg / "llm-generated").mkdir(parents=True, exist_ok=True)
    cols7 = ["sender", "receiver", "date", "subject", "body", "urls", "label"]
    hl = frames["SpamAssasin"][frames["SpamAssasin"].label == 0].iloc[:40].copy()
    hl[cols7].to_csv(kg / "human-generated" / "legit.csv", index=False)
    hp = frames["Nazario"].iloc[100:160].copy()
    hp[cols7].to_csv(kg / "human-generated" / "phishing.csv", index=False)
    llm_legit = [f"Hello team, please find attached the minutes of the {rng.choice(['budget', 'planning', 'design', 'hiring'])} "
                 f"meeting, as agreed. Comments are welcome before {rng.choice(['Monday', 'Tuesday', 'Friday'])}. "
                 f"Best regards, {rng.choice(['Anna', 'Marco', 'Lena'])} ref{i} {_w(rng, 18)}" for i in range(60)]
    pd.DataFrame({"text": llm_legit, "label": 1}).to_csv(kg / "llm-generated" / "legit.csv", index=False)
    llm_phish = [f"Dear valued member, as part of our annual compliance review, please confirm your profile at "
                 f"https://member-review{rng.randrange(9)}.net/confirm before Friday, otherwise access is suspended. "
                 f"case{i} {', '.join(_w(rng, 3) for _ in range(rng.randrange(1, 9)))}" for i in range(60)]
    (kg / "llm-generated" / "phishing.csv").write_text("text,label\n" + "".join(f"{t},1\n" for t in llm_phish), encoding="utf-8")

    # Mendeley SpaPhish: Spanish, extra annotation columns
    sp = raw / "mendeley" / "mendeley_spaphish"
    sp.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(150):
        pos = rng.random() < 0.52
        body = (f"Estimado cliente, su cuenta ha sido bloqueada. Verifique sus datos en http://banco-seguro{rng.randrange(5)}.com/acceso "
                f"{_w(rng, 15)}") if pos else f"Hola equipo, adjunto el informe trimestral. {_w(rng, 20)}"
        rows.append({"ID": i, "Subject": "Aviso importante" if pos else "Informe", "Body": body, "Label": int(pos),
                     "Urgency": rng.randrange(3), "Authority": rng.randrange(3)})
    pd.DataFrame(rows).to_csv(sp / "SpaPhish_dataset.csv", index=False)
