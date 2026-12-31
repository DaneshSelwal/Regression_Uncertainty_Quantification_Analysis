# Regression Uncertainty Quantification Analysis

[![Website](https://img.shields.io/badge/website-results-3f51b5)](https://daneshselwal.github.io/Regression_Uncertainty_Quantification_Analysis/)
[![Website build](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/actions/workflows/pages.yml/badge.svg)](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/actions/workflows/pages.yml)
[![Release](https://img.shields.io/badge/release-v2.0.0-1baf7a)](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Tabular regression **with a calibrated 90% prediction interval for every prediction**. Nine tuned regressors
(XGBoost, LightGBM, CatBoost, GPBoost, HistGradientBoosting, GradientBoosting, NGBoost, PGBM, TabNet) are combined
with more than thirty uncertainty-quantification methods and evaluated on nine engineering and environmental
datasets, with hyperparameters selected on the training set only:

| Family | Methods |
|---|---|
| Quantile regression | Pinball-loss models at 13 quantile levels |
| Predictive distributions | NGBoost, PGBM, IBUG, Treeffuser, CARD (diffusion) |
| Conformal prediction | Split CP, CV+, jackknife+-after-bootstrap, CQR (MAPIE, PUNCC) |
| Weighted and online conformal prediction | NexCP, ACI, FACI, SF-OGD, SAOCP, online split / CV+ / J+aB, MFCS, COP, Extreme CP |
| Learned and single-network uncertainty | Adaptive coverage policies (ACP), hyperspherical confidence mapping (HCM) |

**→ Results, figures and the full method description: [project website](https://daneshselwal.github.io/Regression_Uncertainty_Quantification_Analysis/)**

## Main study: Concrete

The main result is the **Concrete** compressive-strength dataset (7 mix-design variables, 189 training and 95 test
mixes). With a conformal wrapper the seven gradient-boosted regressors give valid intervals under all 20 conformal
methods; HistGradientBoosting has the lowest test RMSE (2.81 MPa) and the narrowest median interval (10.98 MPa),
whereas quantile regression and CARD mostly under-cover.
See [`notebooks/concrete_uncertainty_analysis/`](notebooks/concrete_uncertainty_analysis/).

## Repository layout

```text
notebooks/
├── 01_hyperparameter_tuning/ … 08_hyperspherical_confidence_mapping/
│                                    the 8 pipeline notebooks (no outputs) and a method guide for each
└── concrete_uncertainty_analysis/   main study
    ├── data/                        train.csv, test.csv
    └── <phase>/                     the notebook of each stage
        └── results/                 the notebook exactly as it ran on Kaggle (EXECUTED_*.ipynb),
                                     its Excel outputs and the run record
examples/<dataset>/                  the eight further datasets, organised like the Concrete folder
docs/                                website source (GitHub Pages), v2.0 corrections, Kaggle run registry
references/                          reference list and key papers
tools/                               Kaggle job builder, report and figure generators, website build
```

## Datasets

| Dataset | Domain | Target | Features | Train / test | Role |
|---|---|---|--:|--:|---|
| [Concrete](notebooks/concrete_uncertainty_analysis/) | Concrete mix design | Compressive strength | 7 | 189 / 95 | **main study** |
| [Noise](examples/noise_uncertainty_analysis/) | Environmental acoustics | Equivalent sound level | 5 | 168 / 60 | example |
| [Pile](examples/pile_uncertainty_analysis/) | Geotechnical engineering | Pile capacity (`Total`) | 7 | 81 / 24 | example |
| [Pile settlement](examples/pile_settlement_uncertainty_analysis/) | Geotechnical engineering | Measured settlement | 8 | 371 / 186 | example |
| [Scour](examples/scour_uncertainty_analysis/) | Hydraulic engineering | Scour depth | 7 | 154 / 78 | example |
| [Sediment load](examples/sediment_load_uncertainty_analysis/) | Hydrology | Sediment load | 3 | 1,095 / 365 | example |
| [Streamflow](examples/streamflow_uncertainty_analysis/) | Hydrology | Total dissolved solids | 4 | 192 / 96 | example |
| [Water quality (EWQI)](examples/water_quality_ewqi_uncertainty_analysis/) | Groundwater quality | Entropy water quality index | 14 | 47 / 47 | example |
| [Water quality (WQI)](examples/water_quality_wqi_uncertainty_analysis/) | Water quality | Water quality index | 151 | 190 / 82 | example |

## Quick start

```bash
git clone https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis.git
cd Regression_Uncertainty_Quantification_Analysis
```

1. On Kaggle, attach the dataset `daneshselwal/reguq-uq-data` (or upload a dataset's `data/` folder).
2. Run notebook 1 (hyperparameter tuning); it saves `best_params.pkl`.
3. Run notebooks 2–8 with the notebook 1 output attached. The first cell of every notebook installs the packages it needs.

The notebooks were run on Kaggle CPU sessions (Python 3.13, scikit-learn 1.6.1, PyTorch 2.9); how, and how to rerun
them, is described in [Reproducibility](https://daneshselwal.github.io/Regression_Uncertainty_Quantification_Analysis/reproducibility/).

## Version 2.0

This release contains the corrected **v2.0** pipeline. The v1.2 notebooks were audited against the publication and
reference code of every method and corrected (hyperparameters chosen on the test set, in-sample conformal residuals,
the NexCP weighted quantile, the online conformal updates, CARD, CQR, …); every change is marked `# FIX <id>` and
documented in [v2.0 corrections](docs/CHANGELOG_FIXES.md). The earlier versions remain on the branches `version1.2`,
`version-1.1` and `version-1.0`.

The notebooks repeat their helper code so that each one runs alone on Kaggle. To use the methods in your own code, install
the tested Python package [`reguq`](https://github.com/DaneshSelwal/reguq) (`pip install reguq`). Version 1.1.1
can also [run these eight notebooks](https://github.com/DaneshSelwal/reguq/blob/v1.1.1/docs/guide/benchmark.md) on any dataset
(`pip install "reguq[benchmark]==1.1.1"`); later versions no longer include that code.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Authors

* **Danesh Selwal**: principal author. Study design, the notebook pipeline and the experiments.
* **Dr. Mahesh Pal**: co-author and supervisor; provided the datasets.
* **Claude (Anthropic)**, AI assistant (Claude Opus models in Claude Code): contributed to the v2.0 release under the
  principal author's direction. Notebook review and corrections, Kaggle runs, report and website tooling, and the
  method explanations. Details: [Authors](https://daneshselwal.github.io/Regression_Uncertainty_Quantification_Analysis/authors/).

## References

The methods, models and software this work builds on:
[References](https://daneshselwal.github.io/Regression_Uncertainty_Quantification_Analysis/references/)
([source](references/REFERENCES.md)).

## License

[MIT](LICENSE). The datasets are provided for research reproducibility; please acknowledge their original sources.
