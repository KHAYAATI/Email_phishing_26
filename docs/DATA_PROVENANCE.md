# Data provenance — PHISHGUARD-X / PACE-X v2.1

This file records where every e-mail used in the study came from, what was done to it, and how much of it survived the leakage audit. All numbers come from the corrected confirmatory run, tag `r1`, 20–23 December 2026 (`results/reports/*.json`, `results/tables/usable_counts_waterfall.csv`, `results/tables/ingestion_audit.csv`, `data/manifests/*.json`, `logs/r1_*.log`). The first run (tag `v21`) is superseded; its audit files are kept in `results/first_run_v21/`.

## 1. Sources

| # | Source id | Access | Persistent id / URL | Licence | Role | Label semantics |
|---|-----------|--------|---------------------|---------|------|-----------------|
| 1 | `zenodo_champa` (11 CSV files) | Zenodo API | DOI 10.5281/zenodo.8339691 (Champa, 2023, v1) | CC BY 4.0 | development | spam: CEAS_08, Enron, Ling, SpamAssasin, TREC_05/06/07; phishing: Nazario, Nazario_5; advance-fee fraud: Nigerian_Fraud, Nigerian_5 |
| 2 | `hf_puyang_seven` | Hugging Face | huggingface.co/datasets/puyang2025/seven-phishing-email-datasets | other (per original source) | derived mirror (excluded from modelling) | mixed |
| 3 | `hf_drorrabin` | Hugging Face | huggingface.co/datasets/drorrabin/phishing_emails-data | not stated (card cites Kaggle `subhajournal/phishingemails`) | external test (complementary) | phishing vs. safe |
| 4 | `hf_jmmrcp_ibm` | Hugging Face | huggingface.co/datasets/jmmrcp/phishing-IBM | not stated | external test (unknown provenance) | spam vs. legitimate |
| 5 | `kaggle_greco_human_llm` | Kaggle | kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails (Greco et al., ITASEC 2024, CEUR-WS Vol-3731 paper 41) | CC BY-NC-SA 4.0 (Kaggle metadata, last updated 2024-04-10) | external test (LLM, modern) | phishing vs. legitimate, human- and LLM-written: `{human-generated, llm-generated}/{legit.csv, phishing.csv}`; class from the file name, authorship from the folder (R1) |
| 6 | `mendeley_spaphish` | Mendeley Data | DOI 10.17632/hz2d6gz7pc.5; data article DOI 10.1016/j.dib.2026.112890 | CC BY 4.0 | external test (Spanish, modern) | phishing vs. legitimate |
| 7 | `ApacheLists` | Apache Pony Mail `mbox.lua` API | https://lists.apache.org | public archives | external test (modern legitimate) | legitimate |
| 8 | `PhishingPot` (rf-peixoto/phishing_pot) | GitHub | github.com/rf-peixoto/phishing_pot | CC BY-NC 4.0 | external test (modern honeypot phishing) | phishing |
| 9 | `PhishFuzzer` (DataPhish/PhishFuzzer) | GitHub | github.com/DataPhish/PhishFuzzer | CC BY-NC 4.0 | external test (modern; human-written seeds and LLM-generated variants) | phishing, spam and legitimate |

ApacheLists lists (fixed in advance): user@spark, users@kafka, user@flink, users@airflow, users@tomcat, users@httpd, user@cassandra, users@maven (all `.apache.org`), dev@community.apache.org, announce@apache.org. Months 2015–2026 with a fixed per-month cap (`src/acquisition/apache_lists.py`).

## 2. Integrity

Every downloaded file is recorded in `data/manifests/download_report.json` with URL, DOI, size, MD5, SHA-256 and UTC time.

| File | Expected MD5 | Observed MD5 | Status |
|------|--------------|--------------|--------|
| 11 of 11 Zenodo CSV files (downloaded 2026-12-20) | as listed on the Zenodo record and in `configs/project.yaml` | identical | OK |
| `Nigerian_Fraud.csv` | `65fd47ae7cb4ae762e4be42b11905d63` | `65fd47ae7cb4ae762e4be42b11905d63` (9,192,393 bytes; SHA-256 `f5d6930763cae6feeae6484131c79655a7440abbb97d6f51eab757aea4e6ab4b`) | OK |

In the first run the copy of `Nigerian_Fraud.csv` (9,168,924 bytes, MD5 `373bd0ffd9afc50380e6a489603777c4`, SHA-256 `97e82124acb5c214e19d84896210a07a6b15f16cf4b14599d358f00125bc3cdd`) did not match the published checksum: it was an incomplete copy, short of ten rows (3,322 rows against 3,332). `results/reports/integrity_status.json` still carries that record of the first acquisition (8 December 2026); the record of the corrected download is `data/manifests/download_report.json` (20 December 2026).

The per-file ingestion audit (`results/tables/ingestion_audit.csv`) gives, for each of the 23 message files, the reader, the label rule, the rows read, the lines dropped by the parser (none in the corrected run), the valid rows and the class counts. Ingestion stops when a file loses more than 5% of its records or holds fewer valid rows than declared.

## 3. Exclusion waterfall (all audited collections)

Order of operations: label conflict → mirror exclusion → development de-duplication → external purge → external internal de-duplication.

| Reason | Rows removed |
|--------|-------------:|
| derived mirror | 203,010 |
| external overlap: direct campaign link | 17,671 |
| external overlap: normalised hash | 15,929 |
| development duplicate | 13,747 |
| external overlap: near-duplicate cluster | 6,261 |
| external internal duplicate | 573 |
| label conflict | 6 |
| **valid → usable** | **473,032 → 215,835** |

Three modern sources were ingested separately and audited against the development pool by normalised hash and MinHash near-duplicates, then de-duplicated internally (`data/manifests/external_all_manifest.json`, `external_github_manifest.json`): ApacheLists 18,026 parsed messages → 17,885 usable; PhishingPot 12,864 message files → 11,559 usable; PhishFuzzer 3,300 human-written seeds → 1,450 usable and 19,800 LLM-generated variants → 8,706 usable (the seeds that occur in the development pool are removed with every variant generated from them).

## 4. Usable counts by role (task `malicious_any`)

| Role | Usable |
|------|-------:|
| development | 203,554 |
| external_test_complementary (drorrabin) | 8,623 |
| external_test_llm (Kaggle human/LLM; all LLM-generated: 998 legitimate, 991 phishing) | 1,989 |
| external_test_multilingual (SpaPhish) | 1,361 |
| external_test_unknown_provenance (phishing-IBM) | 308 |
| modern legitimate (ApacheLists) | 17,885 |
| modern honeypot phishing (PhishingPot) | 11,559 |
| modern fuzzing corpus (PhishFuzzer: 1,450 human-written + 8,706 LLM-generated) | 10,156 |
| **nine sources** | **255,435** |

## 5. Cross-collection contamination (share of a collection's rows with a counterpart in another)

| From → To | Share |
|-----------|------:|
| hf_puyang_seven → zenodo_champa | 99.99 % |
| hf_jmmrcp_ibm → zenodo_champa | 97.72 % |
| kaggle_greco_human_llm → zenodo_champa | 49.97 % |
| hf_drorrabin → zenodo_champa | 12.73 % |
| mendeley_spaphish → any | 0 % |

Full matrices: `results/tables/leakage_cross_collection_*.csv`, `leakage_cross_corpus_contamination.csv`.

## 6. Provenance graph

203,554 e-mail nodes, 10 source nodes, 21,613 domain nodes, 171,147 template nodes, 106,280 campaign nodes, 87 period nodes, 121,705 e-mail–domain edges (`results/reports/provenance_graph_summary.json`).

## 7. Redistribution

Raw message texts are **not** redistributed. The repository releases scripts, manifests, checksums, hashes, audit tables and per-message predictions keyed by stable identifiers, so that the pool can be rebuilt from the original sources under their own licences.

## 8. Kaggle human/LLM corpus

The corpus has four files, `{human-generated, llm-generated}/{legit.csv, phishing.csv}`. The class is taken from the file name and the authorship from the folder; all four files are read in full (1,000 + 998 valid + 1,000 + 1,000 = 3,998 valid e-mails). The audit removes every human-written message (1,998 rows) as a copy of, or campaign-linked to, a development e-mail, together with 11 LLM-generated ones; the 1,989 usable e-mails are all LLM-generated (998 legitimate, 991 phishing). In the first run this corpus was mislabelled and partly lost at ingestion (see `CHANGELOG.md`); its first-run counts (1,161 usable) are wrong and are not used.
