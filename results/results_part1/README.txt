PART 1 - TRANSFERABILITY ANALYSIS (bed-load ML)  |  run created (UTC): 2026-12-20T07:18:04

CONTENTS
  config/config.json        all parameters of this run (seed, hyper-parameters, experiment settings)
  config/environment.json   Python / package versions, platform, SHA-256 of the input data file
  figures/                  fig01..fig08 and figS01 (numbered as in the manuscript) as PNG (600 dpi) and PDF
  tables/                   every table as CSV (data_clean, audit, reconstruction, period_offset, experimentA_*, experimentB_*)
  logs/run_log.txt          everything printed during the run
  logs/pip_freeze.txt       full package list
  MANIFEST.csv              every file with size and SHA-256

HOW TO REPRODUCE
  1. Use the same data file, data/DataMM.csv (check SHA-256 in config/environment.json: beea644749a14022...).
  2. Run the notebook cells 1-11 in order with the same CONFIG (seed = 42).
  3. Compare MANIFEST.csv hashes of the CSV tables. Package versions are in config/environment.json;
     the model is XGBoost 3.4.1.
