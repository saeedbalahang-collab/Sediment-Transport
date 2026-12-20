# Time versus place in the transferability of machine-learning bed-load models

Code and data for the manuscript *Time versus place in the transferability of machine-learning bed-load models: evidence from the lower Snake and Clearwater Rivers* (S. Balahang, C. Abdi Chooplou, S. Abolfathi).

The study tests how bed-load transport models transfer across **time** and **place** using 119 Helley-Smith measurements from the Snake River near Anatone (WA) and the Clearwater River at Spalding (ID), sampled in 1972-1979 and 2008-2011. It compares a sediment rating curve, log-linear models, XGBoost (fixed and Optuna-tuned) and a Meyer-Peter & Mueller reference under zero-shot and few-shot transfer, and adds Shapley attribution, sensitivity analyses and a hydroclimatic analysis.

## Repository structure
```
data/                 compiled data set (see data/README_data.md)
  DataMM.csv                        data used in the paper (119 samples)
  SHA256SUMS.txt
notebooks/Transferability_Part1_v3.ipynb   analysis notebook (Google Colab / Jupyter)
scripts/run_analysis.py                    the same analysis as a script
requirements.txt                           package versions used for the paper
results/                                   archived outputs of the final run (results_part1.zip, see results/README.md)
```

## How to reproduce
**Google Colab (recommended).** Upload `notebooks/Transferability_Part1_v3.ipynb`, run all 11 cells in order and upload `data/DataMM.csv` when asked. The notebook installs Optuna (and `dataretrieval` for the hydroclimatic part) automatically and downloads `results_part1.zip` at the end.

**Local.**
```bash
pip install -r requirements.txt
python scripts/run_analysis.py     # run from the repository root
```
Internet access is needed for the hydroclimatic part (daily discharge of USGS gauges 13334300 and 13342500). Set `run_climate=False` in the `CONFIG` dictionary at the top to skip it. The nested Optuna tuning makes the full run take several minutes.

## Outputs
Everything is written to one folder, `results_part1/` (zipped as `results_part1.zip`): `tables/` (all CSV tables behind the numbers in the paper), `figures/` (numbered as in the manuscript; PNG at 600 dpi and PDF, drawn at Elsevier print widths), `config/` (all parameters and package versions, SHA-256 of the input file), `logs/`, `README.txt` and `MANIFEST.csv` (SHA-256 of every output file).

## Reproducibility notes
* All random seeds are fixed (seed 42; Optuna uses a seeded TPE sampler).
* Tables of the models that do not involve XGBoost (rating curve, log-linear models, period offsets, reconstruction checks) were reproduced byte for byte on two different machines. Tables involving XGBoost and Optuna depend on the library versions in `requirements.txt` (XGBoost 3.4.1, Optuna 5.0.0).
* The notebook checks the modern width, discharge and bed-load values against Table 8 of Clark et al. (2013) (see `data/README_data.md`).

## Data sources
* Williams, G.P., Rosgen, D.L. (1989). *Measured total sediment loads (suspended loads and bedloads) for 93 United States streams.* U.S. Geological Survey Open-File Report 89-67.
* Clark, G.M., Fosness, R.L., Wood, M.S. (2013). *Sediment transport in the lower Snake and Clearwater River Basins, Idaho and Washington, 2008-11.* U.S. Geological Survey Scientific Investigations Report 2013-5083. https://doi.org/10.3133/sir20135083
* Daily discharge: USGS National Water Information System.

## License and citation
Code: MIT License (see `LICENSE`). The data are derived from U.S. Geological Survey reports; please cite the two reports above when reusing them, and the paper when using the code (`CITATION.cff`).
