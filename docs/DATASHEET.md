# Datasheet — audited e-mail pool used by PHISHGUARD-X / PACE-X v2.1

Structured after "Datasheets for Datasets" questions. Numbers are from the corrected confirmatory run (tag `r1`, December 2026).

## Motivation
- **Purpose.** Evaluate detectors of malicious e-mail (phishing, advance-fee fraud, spam vs. legitimate) without duplicate, campaign or mirror leakage, and under corpus, temporal, campaign and era shift.
- **Creators.** Authors of this repository (Sultan Moulay Slimane University, Beni Mellal, Morocco). The underlying corpora were created by third parties (see `DATA_PROVENANCE.md`).
- **Funding.** None declared.

## Composition
- **Instances.** One e-mail (subject + body, optional metadata) per row.
- **Size.** 203,554 development e-mails (108,209 legitimate, 95,345 malicious); external tests: 8,623 (`drorrabin`), 308 (`phishing-IBM`), 1,989 (Kaggle human/LLM; LLM-generated phishing and legitimate), 1,361 (SpaPhish), 17,885 (ApacheLists), 11,559 (PhishingPot) and 10,156 (PhishFuzzer).
- **Per-row fields.** `source`, `source_group`, `role`, `semantic_class` (phishing / advance_fee_fraud / spam / legitimate), `label` (0/1), `h_norm` (normalised hash), `near_dup_cluster`, `campaign_id`, `date` (sender-controlled), `year` where available.
- **Forbidden model inputs.** `source`, `uid`, `sha256_raw`, `label_str`, `file`, `row_id`, `date_raw`.
- **Tasks.** `malicious_any` (used in the paper) and `phishing_strict` (109,755 development e-mails).
- **Missing information.** Enron and Ling releases contain no URLs; dates missing or unparseable for part of the pool (temporal protocol uses only parseable dates).
- **Single-class corpora.** Nazario (phishing only), Nigerian_Fraud (fraud only), Nazario_5, Nigerian_5 — training only.
- **Confidentiality.** All sources are public; ApacheLists messages are public mailing-list posts. Message texts are not redistributed.

## Collection process
- Scripted acquisition (`download_all_datasets.py`, `src/acquisition/*.py`) with manifests (URL, DOI, MD5, SHA-256, UTC time).
- ApacheLists: Pony Mail `mbox.lua` API, ten lists and months 2015–2026 fixed in advance, per-month cap.
- PhishingPot and PhishFuzzer: files of the two public GitHub repositories.
- Collection dates: 2026-12-20 (corrected run), per manifests and logs.

## Preprocessing / cleaning / labelling
1. HTML stripping; body truncated to 20,000 characters.
2. Normalisation (lower-case, whitespace, canonical URLs) for hashing.
3. Leakage audit: exact (raw, body, URL set), normalised, MinHash near-duplicates (k = 5 shingles, 128 permutations, 32 bands, Jaccard ≥ 0.8), campaigns (Jaccard ≥ 0.5 or shared rare domain, support ≤ 50), mirrors, artefact probes.
4. Exclusions: label-conflict groups; derived mirrors; development duplicates (parent-corpus copy kept); external rows linked to development; external internal duplicates.
5. Labels are inherited from the original corpora; no re-annotation.

## Known biases and limitations
- Legacy English corpora (2005–2008) dominate the development pool.
- Corpus is recoverable from text (balanced accuracy 0.614, chance 0.091) and period from text (0.906, chance 0.333); SLCI = 0.054.
- ApacheLists represents technical mailing lists, not personal or corporate inboxes.
- `phishing-IBM` has unknown provenance and no stated licence; only 50 legitimate rows survive.
- The human-written messages of the Kaggle corpus and many PhishFuzzer seeds are copies of development e-mails and are removed by the audit; PhishFuzzer variants are generated text; SpaPhish is the only non-English source.
- The pooled malicious class of the legacy corpora is mostly spam; phishing and advance-fee fraud are small minorities.
- Single-linkage campaign clustering can chain unrelated messages (largest campaign: 38,171 e-mails), making grouped splits conservative.

## Uses
- Intended: research on robust, leakage-aware e-mail threat detection; benchmarking under shift.
- Not intended: training generators of phishing or spam content; any use violating the source licences.

## Distribution
- Code, manifests, hashes, audit tables, result tables and predictions: https://github.com/KHAYAATI/Email_phishing_26
- Raw texts: obtain from the original sources (DOIs/URLs in `DATA_PROVENANCE.md`).

## Maintenance
- Maintainer: corresponding author (mohamed.khayati@usms.ac.ma).
- Changes after the frozen pre-registration must be logged in `CHANGELOG` with reasons.
