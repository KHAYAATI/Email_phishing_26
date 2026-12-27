# PHISHGUARD-X / PACE-X v2.1 — leakage-audited, cross-corpus detection of phishing and malicious e-mail

Code, executed notebooks and results of a pre-registered confirmatory study of phishing / fraud / spam e-mail
detection under corpus, temporal, campaign and era shift.

* **PHISHGUARD-X** — an audit-first data pipeline: scripted acquisition with checksums, a per-file ingestion audit,
  a six-level leakage audit (exact, normalised and MinHash near-duplicates, campaign families, mirror exclusion,
  artefact probes), a role policy and leakage-aware splits.
* **PACE-X v2.1** — a committee of six heterogeneous experts (NB-SVM, character n-gram logistic regression,
  multinomial NB, linear SVM, gradient boosting on security cues and structure, logistic regression on frozen MiniLM
  embeddings), trained with corpus-balanced reweighting and fused by a **novelty-conditioned stacking gate** learned
  from random *and* leave-corpus-out out-of-fold scores, with confidence-based abstention.

## Status

The reported results are those of the **corrected run**, tag `r1`, executed on Google Colab (NVIDIA L4, FP32) on
20–23 December 2026 with `notebooks/PACE-X_R1_colab.ipynb`. All 892 planned model evaluations completed
(`predictions_r1/missing.json` is empty).

The first run, tag `v21` (workstation, 8–11 December 2026), is **superseded** and kept only for the record. Three
defects were found after it and are corrected in the code: the Kaggle human/LLM corpus was mislabelled and partly lost
at ingestion; one FUSED test set kept the Spanish legitimate mail it was said to exclude; and date parsing made three
metadata features depend on the batch being processed. `CHANGELOG.md` lists every correction, and
`configs/preregistration_v21_amendment_R1.yaml`, written before the corrected run, records what changed and why. The
content of the pre-registration file is unchanged.

## Contents

| Path | Content |
|---|---|
| `notebooks/PACE-X_R1_colab.ipynb` | notebook of the corrected run, as executed, with its outputs |
| `notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` | notebook of the first run (superseded), as executed, with its outputs; the cells that wrote a bibliography helper, which no result uses, are left out |
| `src/` | library: acquisition, provenance, ingestion, leakage audit, splits, features, models (PACE-X v1/v2.1, baselines, DistilBERT), evaluation |
| `tools/` | run and analysis scripts (`run_v21.py`, `run_v21_safe.py`, `analyze_v21.py`, `quick_figures.py`, `posthoc_*.py`, `figures_r1_extra.py`, ingestion) |
| `run_all.py`, `download_all_datasets.py` | acquisition, ingestion, audit and EDA phases |
| `configs/project.yaml` | configuration; `configs/project_r1_colab.yaml` is the configuration exactly as executed on Colab |
| `configs/preregistration_v21.yaml` | pre-registration, frozen before the first run (SHA-256 prefix `376e1b9f1221dcfb` with Unix line endings, `d3bc0d0170c90b55` with Windows line endings; same content) |
| `configs/preregistration_v21_amendment_R1.yaml` | amendment written before the corrected run |
| `results/tables/r1_*.csv` | corrected run: `r1_results.csv` (every metric of every model, protocol, test set and seed), summary tables, `r1_hypotheses.csv`, `r1_h3_paired_fpr.csv` |
| `results/tables/ingestion_audit.csv`, `leakage_*.csv`, `usable_counts_waterfall.csv`, `eda_per_source.csv` | ingestion and leakage audit of the corrected run |
| `results_r1/tables/posthoc/` | post hoc analyses of the corrected run: paired bootstrap intervals, recall and ranking metrics by threat class, test-set composition, risk–coverage, gate weights, FUSED results by source, selective prediction by source and class, determinism check |
| `results/figures/r1_*.png`, `results_r1/figures/` | figures of the corrected run |
| `results/reports/` | leakage report, audit summary, integrity status (MD5/SHA-256), environment |
| `predictions_r1/` | `plan.json`, `missing.json` and one `*.meta.json` per prediction file (fit time, gate weights, threshold) |
| `data/manifests/` | acquisition manifests: URL, DOI, size, MD5, SHA-256, download time (no e-mail text) |
| `experiments/training_curves_r1/`, `logs/r1_*.log` | DistilBERT training curves and logs of every step |
| `docs/DATA_PROVENANCE.md`, `docs/DATASHEET.md` | data sources, licences, roles, audit outcome; datasheet |
| `tests/` | 40 unit tests, including regression tests for the three defects |
| `results/tables/v21_*`, `results/tables/posthoc/`, `results/first_run_v21/`, `results/figures/v21_*`, `predictions_v21/`, `logs/v21_*` | first run (superseded) |

The per-message predictions of the corrected run (892 files, scores and labels only, no e-mail text) are not stored
in git; they are attached to the GitHub release as `predictions_r1.zip`.

## Data

No e-mail text is redistributed. `download_all_datasets.py` rebuilds the data and records URL, DOI, size, MD5 and
SHA-256 in `data/manifests/`.

| Source | Persistent id / location | Licence | Role |
|---|---|---|---|
| Zenodo curated corpora (TREC-05/06/07, CEAS-08, Enron, Ling, SpamAssassin, Nazario, Nigerian; 11 CSV) | doi:10.5281/zenodo.8339691 | CC BY 4.0 | development |
| `puyang2025/seven-phishing-email-datasets` | Hugging Face | per source | derived mirror (contamination analysis only) |
| `drorrabin/phishing_emails-data` | Hugging Face | not stated | external test |
| `jmmrcp/phishing-IBM` | Hugging Face | not stated | external test (unknown provenance) |
| Human- and LLM-written phishing and legitimate e-mails (Greco), four files; class from the file name | Kaggle `francescogreco97/human-llm-generated-phishing-legitimate-emails` | CC BY-NC-SA 4.0 | external test / FUSED |
| SpaPhish v5 | doi:10.17632/hz2d6gz7pc.5 | CC BY 4.0 | external test / FUSED (Spanish) |
| Apache mailing lists (10 lists, 2015–2026) | lists.apache.org, Pony Mail mbox API | public archives | modern legitimate mail (external test / FUSED) |
| PhishingPot | GitHub `rf-peixoto/phishing_pot` | CC BY-NC 4.0 | modern honeypot phishing (external test / FUSED) |
| PhishFuzzer | GitHub `DataPhish/PhishFuzzer` | CC BY-NC 4.0 | modern human-written seeds and LLM-generated variants (external test / FUSED) |

Audit outcome of the corrected run: the six collections of the main audit hold 473,032 valid messages, of which
**215,835** are usable (`results/tables/usable_counts_waterfall.csv`). Three modern sources were audited separately
against the development pool: ApacheLists (17,885 usable), PhishingPot (11,559) and PhishFuzzer (10,156). The nine
sources total **255,435** usable e-mails. Details: `docs/DATA_PROVENANCE.md`.

## Reproducing the corrected run

Run `notebooks/PACE-X_R1_colab.ipynb` on Google Colab with an L4 GPU (two to four days; the run resumes after an
interruption), or use the commands below. Kaggle credentials are needed for one corpus (`KAGGLE_USERNAME` and
`KAGGLE_KEY`, or `~/.kaggle/kaggle.json`); never commit them.

```bash
pip install -r requirements.txt
export PACEX_FORCE_FP32=1                          # FP32 on the GPU, as in both runs
python -m pytest -q tests                          # 40 tests
python tools/gpu_check.py
python download_all_datasets.py                    # acquisition + checksums
python run_all.py --config configs/project.yaml --phases C D E   # ingestion audit, six-level leakage audit, EDA
python tools/ingest_github.py
python tools/ingest_external.py configs/project.yaml --apache
python tools/run_v21_safe.py configs/project.yaml --tag r1 --cap 100000 --seeds 3407,777,1234 --single_seed 3407 \
       --protocols within,fused,loco,temporal,campaign_holdout,loto --models baselines,pacex1,pacex2,emb,transformer \
       --tx_epochs 2 --tx_max_len 256 --n_jobs 12 --retries 2
python tools/analyze_v21.py --tag r1 --B 2000      # tables, hypotheses H1–H5, paired H3 tests, novelty AUROC
python tools/quick_figures.py --tag r1 --config configs/project.yaml
python tools/posthoc_analysis.py --pred predictions_r1 --meta predictions_r1 --out results_r1
python tools/posthoc_recalibration.py --pred predictions_r1 --out results_r1/tables/posthoc
python tools/posthoc_diagnostics.py --pred predictions_r1 --out results_r1/tables/posthoc
python tools/posthoc_revision_r1.py --pred predictions_r1 --out results_r1/tables/posthoc
python tools/figures_r1_extra.py --pred predictions_r1 --out results_r1   # decisions by true class, phishing ROC and PR curves
```

The analysis scripts read the prediction files written by the run (`.pkl`) or the released copies (`.csv.gz` from
`predictions_r1.zip`, unpacked into `predictions_r1/`).

## Main results of the corrected run (from `results/tables/r1_results.csv`)

| Protocol | PACE-X v2.1 | PACE-X v2.1-ID | DistilBERT (fine-tuned) | Best linear baseline |
|---|---|---|---|---|
| Campaign-grouped locked test, F1 (3 seeds) | 0.9881 | **0.9888** | 0.9886 | 0.9862 (linear SVM) |
| LOCO mean F1 (7 held-out corpora, seed 3407) | 0.9316 | 0.9158 | **0.9363** | 0.9113 (log. reg.) |
| LOCO worst-corpus F1 | 0.8671 | 0.8383 | **0.8698** | 0.8393 (log. reg.) |
| Temporal F1 (seed 3407) | **0.9284** | 0.9240 | 0.9231 | 0.9195 (linear SVM) |
| Campaign hold-out F1 (seed 3407) | 0.9595 | 0.9579 | 0.9617 | **0.9633** (log. reg.) |
| FUSED, F1 on the modern test halves (3 seeds) | **0.9799** | 0.9795 | 0.9727 | 0.9770 (linear SVM) |
| FUSED, FPR on modern legitimate mail (3 seeds) | **0.0710** | 0.0992 | 0.0765 | 0.1113 (linear SVM) |

Best value per row in bold. On campaign hold-out the best models overall are multinomial NB (0.9716) and LightGBM
(0.9713).

Pre-registered hypotheses (`results/tables/r1_hypotheses.csv`): H1 not supported (PACE-X v2.1-ID is significantly
above DistilBERT on one seed of three); H2 not supported (DistilBERT is better on the worst held-out corpus, by
0.003); H3 supported (lower false-positive rate on modern legitimate mail than every linear baseline on both FUSED
sets; exact paired McNemar tests in `r1_h3_paired_fpr.csv`); H4, diagnostic, not supported (novelty AUROC 0.664 on
the LLM-written Kaggle e-mails and 0.530 on `drorrabin`); H5 descriptive (protocol-dependent). Every model trained on
legacy corpora only degrades sharply on out-of-era mail (`r1_external.csv`), and no model detects reliably a phishing
corpus that is absent from training (exploratory `loto` folds, `results_r1/tables/posthoc/per_threat_class_metrics.csv`).

## Limitations

* LOCO, temporal, campaign hold-out and the exploratory LOTO folds use one training seed (3407).
* The pooled malicious class of the legacy corpora is mostly spam (97.1% of the malicious messages of the locked
  test); phishing and fraud are reported per threat class.
* The modern sources are a convenience sample (mailing lists, one honeypot, one fuzzing corpus, one LLM-written
  corpus, one Spanish corpus).
* One fine-tuned transformer comparator (DistilBERT, two epochs, 256 tokens).
* Abstention calibrated on validation data does not hold its 1% target risk under shift.

## Citation

See `CITATION.cff`.
