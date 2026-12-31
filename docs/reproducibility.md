---
title: "Reproducibility"
description: >-
  Fixed splits, cross-validated tuning, executed notebooks, Kaggle run identifiers, release history, limitations and roadmap of the regression uncertainty-quantification benchmark.
---

# Reproducibility

## Reproducibility

| Element | Practice |
|---|---|
| Data split | One fixed train/test split per dataset, stored in its `data/` folder |
| Model selection | 5-fold CV on the training set (`random_state=42`); the test set is not used |
| Tuned parameters | Saved once by notebook 1 (`best_params.pkl`, `best_params.json`) and loaded by notebooks 2–7 |
| Executed notebooks | Stored with all cell outputs as `EXECUTED_*.ipynb` next to the Excel outputs |
| Run identifiers | Every Kaggle run is named `REG<DD>_<MM>_<YYYY>_<HH>_<MM>` and listed in [`docs/run_registry.tsv`](run_registry.tsv); each `results/README.md` names its run |
| Code changes | Every change against v1.2 is marked `# FIX <id>` and documented in [`docs/CHANGELOG_FIXES.md`](CHANGELOG_FIXES.md) |
| Result summaries | [`tools/reports/build_summary.py`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/blob/version2.0/tools/reports/README.md) extracts the headline numbers of every notebook into `tools/reports/summary/<dataset>.json` without re-running any model |
| README figures | `tools/reports/readme_figures.py` draws the figures in [the case study](concrete.md) from that summary into `docs/figures/concrete/` |
| Known non-determinism | Optuna's search is not bit-reproducible; neural models (TabNet, CARD, ACP, HCM) depend on their seeds |

**Release history**

| Version | Date | Description |
|---|---|---|
| **v2.0.0** | November 2026 | Correctness release: every method verified against its publication and reference code; model selection without the test set; all notebooks re-executed on Kaggle |
| v1.2 | June 2026 | Colab notebooks for nine datasets (branch `version1.2`) |
| v1.1 | April 2026 | Branch `version-1.1` |
| v1.0 | March 2026 | Branch `version-1.0` |

Outputs saved in the v1.2 notebooks were not produced on their stated datasets, so v1.2 numbers should not be compared
with v2.0.

## Limitations

| # | Limitation | Consequence |
|:-:|---|---|
| 1 | One train/test split and one run per notebook | No confidence intervals across splits or seeds; with 95 Concrete test points, differences of a few percentage points in coverage are not significant |
| 2 | Online methods process the test rows in their stored order | Their widths partly reflect learning from earlier test labels |
| 3 | All guarantees are marginal | A method can cover 90% overall and less for extreme target values |
| 4 | Optuna search is not bit-reproducible; neural models depend on seeds | Re-running gives slightly different numbers; the stored tuning run is the one every notebook uses |
| 5 | Kaggle's 12-hour session limit | Not run: NB6 TabNet and PGBM on sediment load (and NexCP full there); NB6 NGBoost and PGBM on pile settlement |
| 6 | NexCP full uses a finite label grid | Intervals that reach the grid edge are lower bounds and are not ranked |
| 7 | The MFCS variants do not follow a published method: they share the name of the weighted method of Prinster et al. (2024) but use no weights | They are reported as implemented in the original notebooks ([details](theory/online.md#online-split-cv-jab-and-mfcs)) |

## Python package

The notebooks are a research pipeline whose methods cannot be imported into other code. The Python package
[`reguq`](https://daneshselwal.github.io/reguq/) (`pip install reguq`) provides the methods as a tested, documented library:

- prediction intervals and predictive distributions for any scikit-learn-compatible regressor;
- coverage (overall, by bin and by interval size), width, interval score, CRPS, PIT and the quantile crossing rate as
  functions;
- Monte-Carlo tests of each guarantee.

Version 1.1.1 also has [`python -m reguq.benchmark`](https://github.com/DaneshSelwal/reguq/blob/v1.1.1/docs/guide/benchmark.md), which
runs the eight notebooks on any dataset and writes the same workbooks, and parity tests against the notebooks
(`pip install "reguq[benchmark]==1.1.1"`). Version 1.2.0 and later no longer include that code.

Repeated random splits with confidence intervals are not included in version 1.2.0.
