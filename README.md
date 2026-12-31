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

**Follow-up runs**, tag `r2`, were made after the corrected run, on 30 December 2026 (Google Colab, NVIDIA L4;
transformers in mixed precision). They are exploratory and change no hypothesis outcome: further training seeds on the
shift protocols, linear baselines trained with corpus-balanced weights, RoBERTa-base, and nine gates fitted on the same
experts. Five checks and their decision rules were written to `configs/extension_r2_plan.yaml` before any of these
models was trained; all five are reported in `results_r2/FOLLOWUP.md` (four met, one not met).

## Contents

| Path | Content |
|---|---|
| `notebooks/PACE-X_R1_colab.ipynb` | notebook of the corrected run, as executed, with its outputs (cell titles shortened) |
| `notebooks/PACE-X_R2_colab.ipynb` | launcher of the follow-up runs (tag `r2`); it resumes an interrupted execution |
| `notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` | notebook of the first run (superseded), as executed, with its outputs (cell titles shortened); the cells that wrote a bibliography helper, which no result uses, are left out |
| `src/` | library: acquisition, provenance, ingestion, leakage audit, splits, features, models (PACE-X v1/v2.1, baselines, DistilBERT), evaluation |
| `tools/` | run and analysis scripts (`run_v21.py`, `run_v21_safe.py`, `analyze_v21.py`, `quick_figures.py`, `posthoc_*.py`, `figures_r1_extra.py`, `cost_first_run.py`, `cluster_bootstrap.py`, `minhash_sensitivity.py`, ingestion); follow-up runs: `run_fast.py` (launcher), `fast_cpu.py`, `fast_gpu.py`, `fast_knn.py`, `analyze_ext.py`, `followup.py`; `run_ext.py` is the slower reference runner |
| `src/fast/`, `src/models/pacex2_gates.py` | follow-up runs: n-gram counts computed once with per-fold TF-IDF weights, shared data pool and folds; the nine gate variants |
| `configs/extension_r2_plan.yaml` | the five follow-up checks and their decision rules, written before the follow-up models were trained |
| `results_r2/` | follow-up runs: `tables/*.csv`, `FOLLOWUP.md` (checks F1 to F5), `REPORT.md`, `figures/`; logs in `logs/r2_fast_*.log` |
| `run_all.py`, `download_all_datasets.py` | acquisition, ingestion, audit and EDA phases |
| `configs/project.yaml` | configuration; `configs/project_r1_colab.yaml` is the configuration exactly as executed on Colab |
| `configs/preregistration_v21.yaml` | pre-registration, frozen before the first run (SHA-256 prefix `376e1b9f1221dcfb` with Unix line endings, `d3bc0d0170c90b55` with Windows line endings; same content) |
| `configs/preregistration_v21_amendment_R1.yaml` | amendment written before the corrected run |
| `results/tables/r1_*.csv` | corrected run: `r1_results.csv` (every metric of every model, protocol, test set and seed), summary tables, `r1_hypotheses.csv`, `r1_h3_paired_fpr.csv` |
| `results/tables/ingestion_audit.csv`, `leakage_*.csv`, `usable_counts_waterfall.csv`, `eda_per_source.csv` | ingestion and leakage audit of the corrected run |
| `results_r1/tables/posthoc/` | post hoc analyses of the corrected run: paired bootstrap intervals by campaign family (`campaign_bootstrap.csv`) and by message (`bootstrap_ci_shift.csv`), recall of the near-duplicate search (`minhash_recall.csv`), residual similarity of the locked test, recall and ranking metrics by threat class, test-set composition, risk–coverage, gate weights, FUSED results by source, selective prediction by source and class, determinism check |
| `results/figures/r1_*.png`, `results_r1/figures/` | figures of the corrected run |
| `results/reports/` | leakage report, audit summary, integrity status (MD5/SHA-256), environment |
| `predictions_r1/` | `plan.json`, `missing.json` and one `*.meta.json` per prediction file (fit time, gate weights, threshold) |
| `predictions_r2/` | follow-up runs: one `*.meta.json` per prediction file (fit time, gate weights, threshold; encoder, precision and training curve for the transformers) |
| `data/manifests/` | acquisition manifests: URL, DOI, size, MD5, SHA-256, download time (no e-mail text) |
| `experiments/training_curves_r1/`, `logs/r1_*.log` | DistilBERT training curves and logs of every step |
| `docs/DATA_PROVENANCE.md`, `docs/DATASHEET.md` | data sources, licences, roles, audit outcome; datasheet |
| `tests/` | 51 unit tests: 40 for the pipeline, including regression tests for the three defects (`test_pipeline.py`), and 11 for the code of the follow-up runs (`test_fast.py`, which compares the fast code with the original code, and `test_extension.py`) |
| `results/tables/v21_*`, `results/tables/posthoc/`, `results/first_run_v21/`, `results/figures/v21_*`, `predictions_v21/`, `logs/v21_*` | first run (superseded) |

The per-message predictions of the corrected run (892 files, scores and labels only, no e-mail text) are not stored
in git; they are attached to the GitHub release as `predictions_r1.zip`, and those of the follow-up runs as
`predictions_r2.zip`.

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
python -m pytest -q tests                          # 51 tests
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
python tools/cost_first_run.py --tag r1             # cost of a first execution, nothing read from a cache (cost figure)
python tools/posthoc_analysis.py --pred predictions_r1 --meta predictions_r1 --out results_r1
python tools/posthoc_recalibration.py --pred predictions_r1 --out results_r1/tables/posthoc
python tools/posthoc_diagnostics.py --pred predictions_r1 --out results_r1/tables/posthoc
python tools/posthoc_revision_r1.py --pred predictions_r1 --out results_r1/tables/posthoc
python tools/figures_r1_extra.py --pred predictions_r1 --out results_r1   # decisions by true class, phishing ROC and PR curves
python tools/cluster_bootstrap.py --pred predictions_r1 --proc data/processed --out results_r1/tables/posthoc   # intervals by campaign family
python tools/cluster_bootstrap.py --figure results_r1/figures/fig_forest_campaign.png --out results_r1/tables/posthoc
python tools/minhash_sensitivity.py --config configs/project.yaml --out results_r1/tables/posthoc   # recall, residual similarity, thresholds
```

The analysis scripts read the prediction files written by the run (`.pkl`) or the released copies (`.csv.gz` from
`predictions_r1.zip`, unpacked into `predictions_r1/`).

## Reproducing the follow-up runs

Run `notebooks/PACE-X_R2_colab.ipynb` on Google Colab (L4 or A100 GPU, high RAM; about one night), or, in a project
folder that holds the audited data and `predictions_r1/`:

```bash
python -m pytest -q tests/test_fast.py             # the fast code returns the scores of the original code
python tools/run_fast.py configs/project.yaml --hours 8          # CPU and GPU queues, time limit, resumes when run again
python tools/analyze_ext.py --pred predictions_r2,predictions_r1 --map results_r2/tables/message_clusters.csv.gz --out results_r2
python tools/followup.py    --pred predictions_r2,predictions_r1 --map results_r2/tables/message_clusters.csv.gz --out results_r2
```

`message_clusters.csv.gz` (campaign family of each message) is written by `cluster_bootstrap.cluster_map`, as in the
last cells of the notebook. The follow-up transformers are trained in mixed precision; `mixed_precision_check.csv`
compares one of them with its FP32 counterpart of the corrected run.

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

Best value per row in bold; the highest value is not always an established difference. With 95% bootstrap intervals that
resample whole campaign families (`results_r1/tables/posthoc/campaign_bootstrap.csv`), PACE-X v2.1 is above the linear
baselines on LOCO, on the temporal split and on modern mail, and above DistilBERT on modern mail only. Its differences
from DistilBERT on LOCO (-0.005 [-0.015, +0.004]) and on the temporal split (+0.005 [-0.001, +0.012]) are not
established. On campaign hold-out multinomial NB (0.9716) and LightGBM (0.9713) score highest, but one chained family
holds 44% of the test messages and no ranking is established (`campaign_holdout_without_largest_family.csv`).

Pre-registered hypotheses (`results/tables/r1_hypotheses.csv`): H1 not supported (PACE-X v2.1-ID is significantly
above DistilBERT on one seed of three); H2 not supported (DistilBERT is better on the worst held-out corpus, by
0.003); H3 supported (lower false-positive rate on modern legitimate mail than every linear baseline on both FUSED
sets; exact paired McNemar tests in `r1_h3_paired_fpr.csv`); H4, diagnostic, not supported (novelty AUROC 0.664 on
the LLM-written Kaggle e-mails and 0.530 on `drorrabin`); H5 descriptive (protocol-dependent). Every model trained on
legacy corpora only degrades sharply on out-of-era mail (`r1_external.csv`), and no model detects reliably a phishing
corpus that is absent from training (exploratory `loto` folds, `results_r1/tables/posthoc/per_threat_class_metrics.csv`).

## Follow-up runs (exploratory, from `results_r2/`)

Means over the training seeds 3407, 777 and 1234 (`ext_all_runs.csv`, `ext_cbr_baselines.csv`); RoBERTa-base has one seed.

| | PACE-X v2.1 | DistilBERT | Linear SVM | Linear SVM + CBR | RoBERTa-base (seed 3407) |
|---|---|---|---|---|---|
| LOCO mean F1 | 0.9318 | 0.9284 | 0.9109 | 0.9122 | 0.9320 |
| LOCO worst-corpus F1 | 0.8733 | 0.8596 | 0.8370 | 0.8413 | 0.8872 |
| Temporal F1 | 0.9273 | 0.9256 | 0.9186 | 0.9215 | 0.9259 |
| FUSED, F1 on the modern test halves | 0.9799 | 0.9727 | 0.9770 | 0.9798 | 0.9763 |
| FUSED, FPR on modern legitimate mail | 0.0713 | 0.0765 | 0.1113 | 0.0862 | 0.0580 |

* **Training seeds.** Over five seeds the LOCO mean F1 of PACE-X v2.1 lies between 0.929 and 0.933. Its advantage over the
  linear SVM, logistic regression and multinomial NB has a campaign-level interval above zero on each of the five seeds, on
  LOCO and on the temporal split. Against DistilBERT the LOCO difference changes sign with the seed (-0.005, -0.002,
  +0.016; DistilBERT varies from 0.916 to 0.936), so no difference is established (`shift_by_seed.csv`).
* **Gate study** (`ext_gates.csv`, `ext_gate_contrasts.csv`). With the same experts, weights and regimes, the
  novelty-conditioned gate exceeds a static gate by 0.009 of LOCO mean F1 on average, with an interval above zero on each
  of five seeds (check F5 met). A gate with an additive novelty term only reaches 0.9295 (static gate 0.9225, full gate
  0.9311). The term needs the corpus-grouped regime; folds grouped by campaign in place of random folds change little.
* **Linear baselines with corpus-balanced weights** (check F3 met). Their false-positive rate on modern legitimate mail
  stays above that of PACE-X v2.1 (0.086 or more against 0.071), by a smaller margin; reweighting removes about 63% of the
  gap to the linear SVM, and the campaign-level interval excludes zero on two of three seeds against that model.
* **RoBERTa-base**, one seed, no paired intervals: level with PACE-X v2.1, with a lower false-positive rate on modern
  legitimate mail.
* **Fixed average of PACE-X v2.1 and DistilBERT.** Above DistilBERT on the grouped split on two new seeds (check F1 met);
  not reliably above both models on the worst held-out corpus (check F2 **not met**).
* **Batch-level shift detection** (check F4 met). A classifier two-sample test on batches of 200 messages recognises
  every external set as new (AUROC 0.90 to 1.00), including the two that the message-level novelty score misses.
* **Unseen phishing corpus.** With each of the seven corpora as the source of legitimate mail, the recall of PACE-X v2.1
  at a 1% false-positive rate ranges from 0.27 to 0.70 (`unseen_phishing_by_pairing.csv`).

These runs reuse the test sets of the corrected run and are not confirmatory. A refit of PACE-X v2.1 with the fast code
changes 29 of 575,400 decisions (`ext_reference_check.csv`).

## Limitations

* In the corrected run, LOCO, temporal, campaign hold-out and the exploratory LOTO folds use one training seed (3407);
  the follow-up runs add seeds but reuse the same test sets and are exploratory.
* The two ablations of the corrected run whose gate is trained on one regime also lack the novelty term; the gate study
  of the follow-up runs separates the two.
* The follow-up transformers were trained in mixed precision, which changes 1.5% of the decisions of DistilBERT on the
  temporal split; seed and precision effects are confounded for them.
* The pooled malicious class of the legacy corpora is mostly spam (97.1% of the malicious messages of the locked
  test); phishing and fraud are reported per threat class.
* The modern sources are a convenience sample (mailing lists, one honeypot, one fuzzing corpus, one LLM-written
  corpus, one Spanish corpus).
* Two fine-tuned transformer comparators: DistilBERT (two epochs, 256 tokens) and, with one seed, RoBERTa-base.
* Abstention calibrated on validation data does not hold its 1% target risk under shift.

## Citation

See `CITATION.cff`.
