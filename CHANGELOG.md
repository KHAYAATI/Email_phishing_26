# Changelog

## 2026-12-31 — cost of a first execution

* `tools/cost_first_run.py` derives the computational cost of a first execution, in which no sentence embedding is read
  from the cache, from `results/tables/r1_results.csv` and `logs/r1_run.log`. It writes
  `results/tables/r1_table_cost_first_run.csv` and `results/figures/r1_cost_first_run.png`. Training time is given for
  the model fit and from raw text (fit of the feature extractors as recorded, plus the transformation of the training and
  validation messages, which the runner does not time, at the rate recorded on the locked test set). Inference time is
  that of the first job; for PACE-X v2.1 and v2.1-ID, which were only evaluated with cached embeddings, it is the feature
  extraction of the first job plus the model's own prediction time.
* `results/tables/r1_table_computational_cost.csv` and `results/figures/r1_fig23_computational_cost.png` are unchanged.
  They average the recorded times over seeds and test sets: the training time is that of the model fit on extracted
  views, and part of the inference times were recorded with cached embeddings.

## 2026-12-31 — follow-up runs (tag `r2`, exploratory)

* New code, which writes only `r2` outputs: `src/fast/` (n-gram counts computed once, per-fold TF-IDF weights identical to
  those of `TfidfVectorizer`; shared pool and folds), `src/models/pacex2_gates.py` (nine gates on one set of out-of-fold
  expert scores), `tools/run_fast.py` (launcher with a time limit, resumes when run again), `tools/fast_cpu.py`,
  `tools/fast_gpu.py`, `tools/fast_knn.py`, `tools/analyze_ext.py`, `tools/followup.py`, and `tools/run_ext.py` (slower
  reference runner). Tests: `tests/test_fast.py`, `tests/test_extension.py` (11 tests; 51 with `tests/test_pipeline.py`).
* `configs/extension_r2_plan.yaml` — five follow-up checks (F1 to F5) and their decision rules, written on 29 December
  before any `r2` model was trained on the real data.
* Runs (30 December 2026): seeds 777 and 1234 on LOCO, temporal, campaign hold-out and LOTO; seeds 101 and 2027 on the
  grouped split, LOCO, temporal and campaign hold-out; linear baselines with corpus-balanced weights; DistilBERT with the new seeds;
  RoBERTa-base with seed 3407. Both queues finished without a failed job (`logs/r2_fast_CPU.log`, `logs/r2_fast_GPU.log`).
  The transformers were trained in mixed precision (bfloat16) on an NVIDIA L4.
* Outputs: `results_r2/tables/*.csv`, `results_r2/FOLLOWUP.md`, `results_r2/REPORT.md`, `results_r2/figures/`. Four checks
  are met (F1, F3, F4, F5) and one is not (F2). The outcomes of H1 to H4 are unchanged.
* `tools/cluster_bootstrap.py` — `compare` takes the resampling levels as an argument; its default output is unchanged.
* `notebooks/PACE-X_R2_colab.ipynb` — launcher of these runs.
* `predictions_r2/` — one `*.meta.json` per prediction file of these runs (1,149 files; no e-mail text).
* Notebooks — the titles of the cells are shortened; code and outputs are unchanged.

## 2026-12-29 — R1: intervals by campaign family, recall of the near-duplicate search (no retraining)

* `tools/cluster_bootstrap.py` — paired bootstrap of the stored predictions that resamples whole campaign families instead of
  single messages. Output: `results_r1/tables/posthoc/campaign_bootstrap.csv` (both intervals side by side),
  `campaign_holdout_without_largest_family.csv` and `results_r1/figures/fig_forest_campaign.png`. The point estimates are
  those of `bootstrap_ci_shift.csv`; the intervals are wider. The temporal advantage over DistilBERT, its LOCO advantage over
  PACE-X v2.1 and the campaign hold-out ranking are no longer stated as established. H1, H2 and H3 are unchanged.
* `tools/minhash_sensitivity.py` — recall of the banded MinHash search against an exhaustive comparison, residual similarity
  between the locked test and the development pool, and grouping under other thresholds. Output: `minhash_recall.csv`,
  `residual_similarity_locked_test.csv`.

## 2026-12-20 — R1 (major revision): ingestion, protocol and determinism corrections

**The results under the tag `v21` are superseded.** They were produced before the corrections below and must not be
quoted. The corrected run uses the tag `r1` (`notebooks/PACE-X_R1_colab.ipynb`); the pre-registration
file is unchanged and `configs/preregistration_v21_amendment_R1.yaml` records what changes and why.

Defects corrected

* **Kaggle human/LLM corpus (Greco et al.) mislabelled and partly lost** — `src/provenance/engine.py`,
  `configs/project.yaml`. The corpus has four files, `{human-generated, llm-generated}/{legit.csv, phishing.csv}`.
  The class was read from the in-file `label` column, so the 1,000 LLM-generated *legitimate* e-mails entered the
  malicious class; `llm-generated/phishing.csv` has unquoted commas in its text and the standard CSV reader dropped
  most lines and kept text fragments (595 rows read, 203 kept). Now: the class comes from the file name and the
  authorship from the folder (`sources[].files`), a tolerant `text,label` reader keeps one record per e-mail, a label
  column that encodes authorship is refused unless a file rule exists, and ingestion **stops** when a file loses more
  than 5 % of its records or holds fewer rows than declared. `results/tables/ingestion_audit.csv` lists, per file,
  the reader, the label rule, dropped lines, valid rows and class counts.
* **"Modern phishing vs. modern legitimate" kept Spanish legitimate mail** — `tools/run_v21.py`. The set was described
  as excluding SpaPhish but only its phishing messages were excluded. It is replaced by `modern_excl_spaphish`, defined by the
  source: no SpaPhish message of either class.
* **Batch-dependent date parsing** — `src/utils.py` (`parse_dates`), `src/features/multiview.py`,
  `src/preprocessing/splits.py`, `src/leakage/audit.py`, `src/graphs/pgi.py`, `tools/ingest_external.py`.
  `pandas.to_datetime` on a column infers one format from the first value and returns NaT for other formats, so the
  date-derived metadata features, the rows admitted to the temporal split and the year of external messages depended
  on the composition and order of the frame. This is why the same 1,767 legitimate messages received 32 and 37 false
  positives from PACE-X v2.1 in two FUSED test sets (seed 3407), and why every model reading the dense metadata view
  (PACE-X v1/v2, HGB, random forest, MLP) differed between those sets while every text-only model did not. Dates are
  now parsed row by row.
* Message identifiers (`uid`) are unique per file and are stored, with the authorship (`origin`), in every
  prediction file.

Additions

* `tools/posthoc_revision_r1.py`: class make-up of every test set, one-threat-versus-legitimate metrics, FPR per modern
  source with exact intervals, coverage of each abstention rule per source and per class, a determinism check (same
  message, same score in every test set) and the Kaggle corpus by authorship.
* `tools/analyze_v21.py`: H3 is evaluated on the pre-registered set (`modern_all`) and on `modern_excl_spaphish`, with an
  exact paired McNemar test per seed (`<tag>_h3_paired_fpr.csv`).
* `src/preprocessing/splits.py`, `tools/run_v2.py`: exploratory protocol `loto` (leave one threat corpus out).
* `tools/posthoc_diagnostics.py`: the LOCO seed is detected instead of being hard-coded to 42.
* `src/features/embeddings.py`, `src/models/transformer_baseline.py`: environment variable `PACEX_FORCE_FP32=1` keeps the
  FP32 numerics of the first run (Quadro P6000) on GPUs that support mixed precision (e.g. the Colab L4 used for R1).
* `tools/posthoc_analysis.py`, `tools/posthoc_diagnostics.py`, `tools/posthoc_recalibration.py`: a protocol, test set
  or expert without predictions is skipped and reported instead of stopping the analysis.
* `tools/r1_manuscript_values.py`: collects every value the revised manuscript needs in one Markdown file.
* `notebooks/PACE-X_R1_colab.ipynb`: the corrected run on Google Colab (GPU L4), resumable, with the project kept on
  Google Drive.
* Audit of every protocol description against the code (editor: "some discrepancies"): see
  `configs/preregistration_v21_amendment_R1.yaml` (`audit_of_descriptions_against_code`). Code changes that follow
  from it: `tools/analyze_v21.py` applies H3 to both FUSED sets of modern legitimate mail and reports H4 under the
  pre-registered wording (modern sets) and as implemented in the first run (every external set), H4 counting as
  supported only if both hold; the gbm baseline is named LightGBM, the implementation it used, and the Colab notebook
  installs LightGBM if it is missing; `tools/run_v21.py` records that implementation (`backend`) in the
  metadata of each prediction; the campaign hold-out docstring now says what the code does (random 20 % of families).
* Corrected run executed on Google Colab (20-23 December 2026): 892 prediction files, none missing; outputs carry
  the tag `r1`. `tools/quick_figures.py` now labels the gradient-boosting baseline LightGBM (the backend recorded in
  the prediction metadata) and gives the ablation variants readable names; the figures of the paper were redrawn with
  it from `results/tables/r1_results.csv` and the released predictions (numbers unchanged).
* Tests: 40 (4 new regression tests; all 40 passed on Colab before the corrected run; the realistic fixture now reproduces the real four-file Kaggle layout,
  on which the previous code mislabels 60 legitimate e-mails and loses 107 of 240 records).

Additional figures (24 December 2026, no retraining)

* `tools/figures_r1_extra.py` draws two figures from the stored predictions of the corrected run:
  `results_r1/figures/fig_confusion_threat_class.png` (decisions at the 0.5 threshold by true class, PACE-X v2.1 and
  DistilBERT, locked test and temporal split) and `results_r1/figures/fig_phishing_roc_pr.png` (phishing against
  legitimate mail: ROC and precision-recall curves on the locked test, ROC curve on the held-out Nazario corpus).
  It writes the counts and the curve summaries to `results_r1/tables/posthoc/confusion_by_threat_class.csv` and
  `phishing_curves_summary.csv`; these equal the values of `recall_by_threat_class.csv` and
  `per_threat_class_metrics_per_seed.csv`.

Repository contents after the corrected run (24 December 2026)

* Corrected-run outputs added: `results/tables/r1_*.csv`, `results/figures/r1_*.png`, `results/reports/`,
  `results_r1/` (post hoc tables and figures), `predictions_r1/` (plan and one metadata file per prediction),
  `experiments/training_curves_r1/`,
  `logs/r1_*.log` and the acquisition manifests with checksums in `data/manifests/` (now tracked; the rest of `data/`
  stays ignored). The per-message predictions (892 files) are attached to the release as `predictions_r1.zip`.
* `notebooks/PACE-X_R1_colab.ipynb` is the notebook of the corrected run as executed, with its outputs (text cells
  rewritten in English). The notebooks that were not executed were removed.
* `configs/project_r1_colab.yaml` is the configuration exactly as executed on Colab (paths of the Colab machine);
  `configs/project.yaml` is the same configuration with comments, a local data path and file patterns for the Kaggle
  corpus written as globs (same four files).
* The audit tables and reports written without a tag (`results/tables/leakage_*.csv`, `usable_counts_waterfall.csv`,
  `eda_per_source.csv`, `results/reports/*.json`) now hold the corrected run; the first-run versions are kept in
  `results/first_run_v21/`. Files with the prefix `v21_` and `results/tables/posthoc/` are first-run outputs.
* `tools/quick_figures.py`: reads the released `.csv.gz` predictions as well as `.pkl`; ablation variants have
  readable labels and are no longer drawn as extra bars in the shift charts; the legend of the per-corpus LOCO chart
  is placed below the axis. The figures in `results/figures/r1_*.png` were redrawn with this version from
  `r1_results.csv` and the released predictions (the Colab copies labelled the LightGBM baseline "HGB").

## 2026-12-13 — corrective update (after the confirmatory run)

The results in `results/` were produced by the code **before** this update and were not re-run.

* `tools/run_v2.py` — `folds_for` used a hard-coded seed (42) for LOCO, temporal and campaign hold-out, overriding
  `--single_seed`; it now uses the seed passed by the caller. Regression test `test_single_seed_protocols_use_given_seed`.
* `src/acquisition/github_sources.py`, `download_all_datasets.py` — the copy of each GitHub corpus holding the most
  data files is used; an interrupted clone without data is never selected (it caused the PhishingPot ingestion failure,
  `logs/v21_ingest_github.log`); a parse that finds no message stops with an explicit error.
  Regression test `test_github_clone_skips_interrupted_clone`.
* `tools/analyze_v21.py`, `tools/quick_figures.py` — when the shift protocols have several seeds, the pre-registered
  seed 3407 is primary and the others are reported as replicates (`v21_shift_over_seeds.csv`).
* `tools/posthoc_analysis.py` — added (it produced `results/tables/posthoc/`); reads `.csv.gz` or `.pkl` predictions
  and takes `--shift_seed`.

## 2026-12-08/11 — confirmatory run v2.1

Pre-registered run (`configs/preregistration_v21.yaml`, SHA-256 prefix `d3bc0d0170c90b55`) executed with
`notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` on a Quadro P6000; 34 unit tests passed before the run.

## Post-hoc analyses (no retraining)
- `tools/posthoc_recalibration.py`: re-estimation of the abstention threshold on a labelled fraction of the new period (plug-in and risk-controlled Clopper-Pearson/Bonferroni rules, per-source variant) and error-detection AUROC of uncertainty, novelty and their cross-fitted combination.
- Outputs: `results/tables/posthoc/selective_recalibration.csv`, `results/tables/posthoc/error_detection_auroc.csv`. Requires the `predictions_v21` release archive.
- `tools/posthoc_diagnostics.py`: LOCO per-expert diagnostics, fixed equal-weight average of PACE-X v2.1 and DistilBERT, exact intervals for small test sets, consensus errors and a phishing-vs-legitimate view (`loco_expert_diagnostics.csv`, `fixed_fusion_pacex_distilbert.csv`, `small_sets_label_noise_strict.csv`).
- `posthoc_diagnostics.py` also writes `scv_loco_diagnostics.csv` (security-cue view ablation per LOCO corpus) and the locked-test F1 without `Nigerian_Fraud` rows; `docs/DATA_PROVENANCE.md` documents the checksum anomaly in full.
