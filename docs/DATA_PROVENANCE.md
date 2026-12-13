# Data provenance — PHISHGUARD-X / PACE-X v2.1

This file records where every e-mail used in the study came from, what was done to it, and how much of it survived the leakage audit. All numbers come from the confirmatory run (`results/reports/*.json`, `results/tables/usable_counts_waterfall.csv`, `logs/v21_*.log`).

## 1. Sources

| # | Source id | Access | Persistent id / URL | Licence | Role | Label semantics |
|---|-----------|--------|---------------------|---------|------|-----------------|
| 1 | `zenodo_champa` (11 CSV files) | Zenodo API | DOI 10.5281/zenodo.8339691 (Champa, 2023, v1) | CC BY 4.0 | development | spam: CEAS_08, Enron, Ling, SpamAssasin, TREC_05/06/07; phishing: Nazario, Nazario_5; advance-fee fraud: Nigerian_Fraud, Nigerian_5 |
| 2 | `hf_puyang_seven` | Hugging Face | huggingface.co/datasets/puyang2025/seven-phishing-email-datasets | other (per original source) | derived mirror (excluded from modelling) | mixed |
| 3 | `hf_drorrabin` | Hugging Face | huggingface.co/datasets/drorrabin/phishing_emails-data | not stated (card cites Kaggle `subhajournal/phishingemails`) | external test (complementary) | phishing vs. safe |
| 4 | `hf_jmmrcp_ibm` | Hugging Face | huggingface.co/datasets/jmmrcp/phishing-IBM | not stated | external test (unknown provenance) | spam vs. legitimate |
| 5 | `kaggle_greco_human_llm` | Kaggle | kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails (Greco et al., ITASEC 2024, CEUR-WS Vol-3731 paper 41) | CC BY-NC-SA 4.0 (Kaggle metadata, last updated 2024-04-10) | external test (LLM, modern) | phishing |
| 6 | `mendeley_spaphish` | Mendeley Data | DOI 10.17632/hz2d6gz7pc.5; data article DOI 10.1016/j.dib.2026.112890 | CC BY 4.0 | external test (Spanish, modern) | phishing vs. legitimate |
| 7 | `ApacheLists` | Apache Pony Mail `mbox.lua` API | https://lists.apache.org | public archives | external test (modern legitimate) | legitimate |
| — | `github_phishing_pot` (rf-peixoto/phishing_pot) | git clone | github.com/rf-peixoto/phishing_pot | CC BY-NC 4.0 | **downloaded, not ingested in the confirmatory run** (an interrupted clone without message files was selected; fixed in `src/acquisition/github_sources.py`) | phishing |
| — | `github_phishfuzzer` (DataPhish/PhishFuzzer) | git clone | github.com/DataPhish/PhishFuzzer | CC BY-NC 4.0 | **downloaded, not ingested in the confirmatory run** (an interrupted clone without message files was selected; fixed in `src/acquisition/github_sources.py`) | phishing (human / LLM) |

ApacheLists lists (fixed in advance): user@spark, users@kafka, user@flink, users@airflow, users@tomcat, users@httpd, user@cassandra, users@maven (all `.apache.org`), dev@community.apache.org, announce@apache.org. Months 2015–2026 with a fixed per-month cap (`src/acquisition/apache_lists.py`).

## 2. Integrity

Every downloaded file is recorded in `data/manifests/download_report.json` with URL, DOI, size, MD5, SHA-256 and UTC time.

| File | Expected MD5 | Observed MD5 | Status |
|------|--------------|--------------|--------|
| 10 of 11 Zenodo CSV files | as in `configs/project.yaml` | identical | OK |
| `Nigerian_Fraud.csv` | `65fd47ae7cb4ae762e4be42b11905d63` | `373bd0ffd9afc50380e6a489603777c4` (SHA-256 `97e82124acb5c214e19d84896210a07a6b15f16cf4b14599d358f00125bc3cdd`) | **mismatch** on two downloads (2026-12-08 13:13Z and 14:58Z) with identical hashes, so all runs used the same version; expected MD5 is the one listed on the Zenodo record page (checked 2026-12-13); size 9,168,924 bytes matches the listed 9.2 MB; cause unknown. 385 of the 3,271 usable messages are in the locked test; excluding them changes locked-test F1 by at most 0.0003 (rankings unchanged) |

## 3. Exclusion waterfall (all audited collections)

Order of operations: label conflict → mirror exclusion → development de-duplication → external purge → external internal de-duplication.

| Reason | Rows removed |
|--------|-------------:|
| derived mirror | 203,010 |
| external overlap: direct campaign link | 17,661 |
| external overlap: normalised hash | 15,929 |
| development duplicate | 13,737 |
| external overlap: near-duplicate cluster | 6,262 |
| external internal duplicate | 613 |
| label conflict | 6 |
| **valid → usable** | **472,225 → 215,007** |

ApacheLists was ingested separately: 17,876 rows → 17,736 usable.

## 4. Usable counts by role (task `malicious_any`)

| Role | Usable |
|------|-------:|
| development | 203,554 |
| external_test_complementary (drorrabin) | 8,623 |
| external_test_llm (Kaggle human/LLM) | 1,161 |
| external_test_multilingual (SpaPhish) | 1,361 |
| external_test_unknown_provenance (phishing-IBM) | 308 |
| modern legitimate (ApacheLists) | 17,736 |

## 5. Cross-collection contamination (share of a collection's rows with a counterpart in another)

| From → To | Share |
|-----------|------:|
| hf_puyang_seven → zenodo_champa | 99.99 % |
| hf_jmmrcp_ibm → zenodo_champa | 97.72 % |
| kaggle_greco_human_llm → zenodo_champa | 62.42 % |
| hf_drorrabin → zenodo_champa | 12.73 % |
| mendeley_spaphish → any | 0 % |

Full matrices: `results/tables/leakage_cross_collection_*.csv`, `leakage_cross_corpus_contamination.csv`.

## 6. Provenance graph

203,554 e-mail nodes, 11 source nodes, 21,617 domain nodes, 171,147 template nodes, 106,229 campaign nodes, 87 period nodes, 121,705 e-mail–domain edges (`results/reports/provenance_graph_summary.json`).

## 7. Redistribution

Raw message texts are **not** redistributed. The repository releases scripts, manifests, checksums, hashes, audit tables and per-message predictions keyed by stable identifiers, so that the pool can be rebuilt from the original sources under their own licences.
