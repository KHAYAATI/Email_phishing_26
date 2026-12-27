# Data

No e-mail text is stored in this repository.

* `manifests/` holds the acquisition manifests of the corrected run: for every source file, its URL, DOI, size, MD5,
  SHA-256 and download time, and the per-source counts of the external and GitHub corpora after the audit.
* `python download_all_datasets.py` rebuilds `data/raw/` from the public sources listed in the README (Kaggle
  credentials are needed for one corpus). The other sub-folders of `data/` are created by the pipeline and are
  ignored by git.
