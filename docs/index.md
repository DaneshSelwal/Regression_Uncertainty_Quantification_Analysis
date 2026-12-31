---
title: Overview
description: >-
  Reproducible benchmark of more than thirty uncertainty-quantification methods for tabular regression —
  conformal prediction, quantile regression, predictive distributions, CARD, online conformal and learned
  coverage — wrapped around nine tuned regressors on nine engineering and environmental datasets.
---

# Regression Uncertainty Quantification Analysis

**How far can a regression prediction be trusted?** This project tunes nine regressors (XGBoost, LightGBM, CatBoost,
GPBoost, HistGradientBoosting, GradientBoosting, NGBoost, PGBM, TabNet) on engineering and environmental datasets and
attaches a calibrated **90% prediction interval** to every prediction with more than thirty methods from five families:
quantile regression, predictive distributions (NGBoost, PGBM, IBUG, Treeffuser, CARD), split and resampling conformal
prediction (split CP, CV+, jackknife+-after-bootstrap, CQR), weighted and online conformal prediction (NexCP, ACI, FACI,
SF-OGD, SAOCP, COP, Extreme CP), and learned or single-network uncertainty (adaptive coverage policies, hyperspherical
confidence mapping).

<div class="grid cards" markdown>

- **Main study — [Concrete](concrete.md)**
  189 / 95 mixes, 7 mix-design variables; nine regressors compared under every UQ method.

- **[Pipeline & methods](pipeline.md)**
  8 notebooks, one tuned parameter set, the formulas behind every method.

- **[The mathematics](theory/index.md)**
  Every method derived step by step: assumptions, proofs, worked examples, failure cases.

- **[Reproducibility](reproducibility.md)**
  Kaggle runs, executed notebooks with all outputs, Excel results.

</div>

## What makes the results trustworthy

* **No test-set leakage.** Hyperparameters are selected by 5-fold cross-validation on the training set; the test set is
  used once, for evaluation.
* **One parameter set for everything.** Notebook 1 saves the tuned settings once (`best_params.pkl`), and notebooks 2–7
  load them, so every method wraps the same regressors.
* **Corrected methods.** The v1.2 notebooks were audited against the publication and reference code of every method; the
  corrections are marked `# FIX <id>` in the code and documented in [v2.0 corrections](CHANGELOG_FIXES.md), e.g.
  out-of-fold conformal residuals, the NexCP weighted quantile, the SF-OGD, FACI and SAOCP updates, and CQR with real
  quantile models.
* **Sample-size-aware validity.** Coverage is judged with a one-sided binomial tolerance, so that small test sets are not
  penalised for sampling variation ([evaluation protocol](pipeline.md#evaluation-protocol)).
* **Untouched outputs.** The notebooks are published exactly as they ran on Kaggle, with all cell outputs, next to their
  Excel results, and every run is listed in the [run registry](KAGGLE_RUNS.md).

## Where things are

| What | Where |
|---|---|
| Code (notebooks), executed notebooks, Excel results | [GitHub](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis) — `notebooks/` (main study) and `examples/<dataset>/` |
| All nine datasets at a glance | [Datasets](datasets.md) |
| Input data | Kaggle dataset `daneshselwal/reguq-uq-data`, and each dataset's `data/` folder |
