# Archived results

`results_part1.zip` is the complete output of `notebooks/Transferability_Part1_v3.ipynb` run on `data/DataMM.csv` (119 samples; Python 3.13.18, XGBoost 3.4.1, Optuna 5.0.0; seed 42). It contains 67 files: 43 CSV tables (every number in the paper and Supplementary Information), figures 1-8 and Figure S1 (PNG at 600 dpi and PDF; 18 files), the configuration and environment records, the package list and the run log, a README and `MANIFEST.csv` with the SHA-256 checksum of every file.

To verify the archive, unzip it and compare the checksums in `results_part1/MANIFEST.csv`. Re-running the notebook reproduces the tables of the models that do not involve XGBoost byte for byte; tables involving XGBoost and Optuna depend on the library versions in `requirements.txt`.
