# PHISHGUARD-X / PACE-X v2.1 — leakage-audited, cross-corpus detection of phishing and malicious e-mail

This repository holds the code, the executed notebook and the results of a pre-registered confirmatory study of
phishing / fraud / spam e-mail detection under corpus, temporal, campaign and era shift.

* **PHISHGUARD-X** — an audit-first data pipeline: scripted acquisition with checksums, a six-level leakage audit
  (exact, normalised and MinHash near-duplicates, campaign families, mirror exclusion, artefact probes), a role policy
  and leakage-aware splits.
* **PACE-X v2.1** — a committee of six heterogeneous experts (NB-SVM, character n-gram logistic regression,
  multinomial NB, linear SVM, gradient boosting on security cues, logistic regression on frozen MiniLM embeddings),
  trained with corpus-balanced reweighting and fused by a **novelty-conditioned stacking gate** learned from random
  *and* leave-corpus-out out-of-fold scores, with confidence-based abstention.

The notebook in `notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` is the one that produced every result in `results/`,
kept **as executed** (with its outputs).

## Contents

| Path | Content |
|---|---|
| `notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` | all-in-one notebook of the confirmatory run (installation, acquisition, audit, training, analysis, figures), with outputs |
| `src/` | library: acquisition, provenance, leakage audit, splits, features, models (PACE-X v1/v2.1, baselines, DistilBERT), evaluation |
| `tools/` | run and analysis scripts (`run_v21.py`, `run_v21_safe.py`, `analyze_v21.py`, `quick_figures.py`, `posthoc_analysis.py`, `posthoc_recalibration.py`, `posthoc_diagnostics.py`, ingestion) |
| `run_all.py`, `download_all_datasets.py` | acquisition and audit phases (A–O) |
| `configs/project.yaml` | configuration used for the run |
| `configs/preregistration_v21.yaml` | pre-registration frozen before the run (SHA-256 prefix `d3bc0d0170c90b55`, stored in every result row) |
| `results/tables/` | audit tables, `v21_results.csv` (every metric of every model, protocol, test set and seed), summary tables, hypotheses |
| `results/tables/posthoc/` | paired bootstrap intervals, recall by threat class, risk–coverage (AURC), gate weights, per-source FUSED results, selective prediction, threshold re-estimation after drift, error-detection AUROC |
| `results/figures/` | all figures (300–400 dpi PNG) |
| `results/reports/` | leakage report, audit summary, integrity status (MD5/SHA-256), environment |
| `predictions_v21/` | `plan.json`, `missing.json` (empty = complete run) and one `*.meta.json` per prediction file (fit time, gate weights, threshold) |
| `experiments/training_curves_v21/` | DistilBERT training curves |
| `logs/` | logs of every step of the run |
| `docs/DATA_PROVENANCE.md`, `docs/DATASHEET.md` | data sources, licences, roles, audit outcome; datasheet |
| `tests/` | unit tests (36) |

The per-message predictions (604 `*.pkl` files, about 600 MB) are not stored in git; they are attached to the GitHub
release as `predictions_v21.zip`.

## Data

No e-mail text is redistributed. `download_all_datasets.py` rebuilds the data and records URL, DOI, size, MD5 and
SHA-256 in `data/manifests/`.

| Source | Persistent id / location | Licence | Role |
|---|---|---|---|
| Zenodo curated corpora (TREC-05/06/07, CEAS-08, Enron, Ling, SpamAssassin, Nazario, Nigerian; 11 CSV) | doi:10.5281/zenodo.8339691 | CC BY 4.0 | development |
| `puyang2025/seven-phishing-email-datasets` | Hugging Face | per source | derived mirror (contamination analysis only) |
| `drorrabin/phishing_emails-data` | Hugging Face | not stated | external test |
| `jmmrcp/phishing-IBM` | Hugging Face | not stated | external test (unknown provenance) |
| Human/LLM-generated phishing (Greco) | Kaggle `francescogreco97/human-llm-generated-phishing-legitimate-emails` | CC BY-NC-SA 4.0 | external test / FUSED |
| SpaPhish v5 | doi:10.17632/hz2d6gz7pc.5 | CC BY 4.0 | external test / FUSED (Spanish) |
| Apache mailing lists (10 lists, 2015–2026) | lists.apache.org Pony Mail mbox API | public archives | modern legitimate mail (external test / FUSED) |

Audit outcome: the six collections of the main audit hold 472,225 valid messages, of which **215,007** are usable
(`results/tables/usable_counts_waterfall.csv`); ApacheLists was audited separately against the development pool
(17,876 parsed, **17,736** usable). Details: `docs/DATA_PROVENANCE.md`.

## Reproducing the run

Hardware used: Intel Xeon (16 threads), 32 GB RAM, NVIDIA Quadro P6000 (Pascal, sm_61), Windows 10, Python 3.10.

```bash
# PyTorch build with Pascal kernels (cu126, torch < 2.15); use the cu128 build for Volta or newer GPUs
pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python tools/gpu_check.py                          # checks CUDA / sm_61, caches MiniLM and DistilBERT
python download_all_datasets.py                    # acquisition + checksums
python run_all.py configs/project.yaml --phases C D E   # harmonisation, six-level audit, EDA
python tools/ingest_github.py; python tools/ingest_external.py configs/project.yaml --apache
python tools/run_v21_safe.py configs/project.yaml --tag v21 --cap 100000 --seeds 3407,777,1234 --single_seed 3407 \
       --protocols within,fused,loco,temporal,campaign_holdout --models baselines,pacex1,pacex2,emb,transformer \
       --tx_epochs 2 --tx_max_len 256 --n_jobs 8 --retries 2
python tools/analyze_v21.py --tag v21              # tables, hypotheses H1–H5, novelty AUROC
python tools/quick_figures.py --tag v21            # figures
python tools/posthoc_analysis.py --pred predictions_v21 --meta predictions_v21 --out results
python tools/posthoc_recalibration.py --pred predictions_v21 --out results/tables/posthoc
python tools/posthoc_diagnostics.py --pred predictions_v21 --out results/tables/posthoc
```

Alternatively, run `notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` end to end; note that its `%%writefile` cells rewrite the source files as they were at run time, i.e. without the corrections listed in `CHANGELOG.md`. The confirmatory run took about
3.3 days on the hardware above (`logs/v21_run.log`).

## Main results (from `results/tables/`)

| Protocol | PACE-X v2.1 | PACE-X v2.1-ID | DistilBERT (fine-tuned) | Best linear baseline |
|---|---|---|---|---|
| Campaign-grouped locked test, F1 (3 seeds) | 0.9882 | **0.9903** | 0.9874 | 0.9867 (log. reg.) |
| LOCO mean F1 (7 held-out corpora) | 0.9274 | 0.9113 | **0.9314** | 0.9028 (TF-IDF LR) |
| LOCO worst-corpus F1 | 0.8503 | 0.8290 | **0.8794** | 0.8284 (TF-IDF LR) |
| Temporal F1 | **0.9306** | 0.9260 | 0.9275 | 0.9186 (log. reg.) |
| Campaign hold-out F1 | 0.9483 | 0.9471 | **0.9539** | 0.9438 (TF-IDF LR) |
| FUSED, FPR on modern legitimate mail (3 seeds) | 0.0176 | **0.0147** | 0.0166 | 0.0204 (log. reg.) |

Pre-registered hypotheses (`results/tables/v21_hypotheses.csv`): H1 not supported (not significant on seed 777),
H2 not supported (DistilBERT better on the worst held-out corpus), H3 supported (small margin), H4 not supported
(novelty AUROC 0.540 on `drorrabin`), H5 descriptive (protocol-dependent). Every model trained on legacy corpora
only degrades sharply on out-of-era mail (`v21_external.csv`).

## Known deviations and limitations of this run

1. **Single-seed shift protocols run with seed 42.** LOCO, temporal and campaign hold-out were run with seed 42
   instead of the pre-registered 3407: `folds_for` in `tools/run_v2.py` contained a hard-coded seed that overrode
   `--single_seed`. Their results therefore rest on one training seed.
2. **PhishingPot and PhishFuzzer not ingested.** Both GitHub corpora were downloaded, but `tools/ingest_github.py`
   selected an interrupted clone without `.eml` files, so the parser received no e-mail and stopped
   (`logs/v21_ingest_github.log`). FUSED used ApacheLists, SpaPhish and the Kaggle human/LLM set only.
3. **One Zenodo file failed its MD5 check** (`Nigerian_Fraud.csv`, train-only); it was used as served and its
   SHA-256 is recorded (`results/reports/integrity_status.json`).
4. One transformer comparator (DistilBERT, 2 epochs, 256 tokens); abstention calibrated on validation data does not
   hold its 1 % target risk under shift (2.04 % on modern mail).

The two code defects (1, 2) were found after the run and are corrected in this repository (see `CHANGELOG.md`);
the results above were produced **before** the correction and were not re-run.
`notebooks/PACE-X_v21_rerun_corrective.ipynb` re-runs FUSED with both GitHub corpora and the three shift protocols
with seed 3407; it has not been executed for the results reported here.

## Citation

See `CITATION.cff`.
