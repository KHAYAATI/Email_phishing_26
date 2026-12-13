# Changelog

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
* `notebooks/PACE-X_v21_rerun_corrective.ipynb` — added; re-runs FUSED with PhishingPot/PhishFuzzer and the shift
  protocols with seed 3407 (not executed for the reported results).

## 2026-12-08/11 — confirmatory run v2.1

Pre-registered run (`configs/preregistration_v21.yaml`, SHA-256 prefix `d3bc0d0170c90b55`) executed with
`notebooks/PHISHGUARD_X_FULL_GPU_v2.1.ipynb` on a Quadro P6000; 34 unit tests passed before the run.

## Post-hoc analyses (no retraining)
- `tools/posthoc_recalibration.py`: re-estimation of the abstention threshold on a labelled fraction of the new period (plug-in and risk-controlled Clopper-Pearson/Bonferroni rules, per-source variant) and error-detection AUROC of uncertainty, novelty and their cross-fitted combination.
- Outputs: `results/tables/posthoc/selective_recalibration.csv`, `results/tables/posthoc/error_detection_auroc.csv`. Requires the `predictions_v21` release archive.
- `tools/posthoc_diagnostics.py`: LOCO per-expert diagnostics, fixed equal-weight average of PACE-X v2.1 and DistilBERT, exact intervals for small test sets, consensus errors and a phishing-vs-legitimate view (`loco_expert_diagnostics.csv`, `fixed_fusion_pacex_distilbert.csv`, `small_sets_label_noise_strict.csv`).
- `posthoc_diagnostics.py` also writes `scv_loco_diagnostics.csv` (security-cue view ablation per LOCO corpus) and the locked-test F1 without `Nigerian_Fraud` rows; `docs/DATA_PROVENANCE.md` documents the checksum anomaly in full.
