---
title: "Pipeline & methods"
description: >-
  Installation, quick start, the eight-notebook pipeline, the regressors and UQ methods with references, and the evaluation protocol (coverage, width, CRPS, PIT, binomial validity threshold).
---

# Pipeline & methods

The benchmark asks four questions of every dataset:

| # | Question |
|:-:|---|
| Q1 | How accurate is each regressor as a point predictor? |
| Q2 | Does each regressor give valid 90% intervals under each UQ method? |
| Q3 | Among valid intervals, which regressor gives the sharpest (narrowest) intervals? |
| Q4 | Do model-based intervals (quantile regression, predictive distributions) reach their nominal coverage for each regressor? |

**Scope.** Tabular, single-output regression. Each dataset has one fixed train/test split. Every interval method targets
90% coverage ($\alpha = 0.1$), except HCM, which reports Gaussian 1σ/2σ/3σ intervals.

## Installation

The notebooks were executed with Python 3 on Kaggle CPU sessions. The principal packages and the versions used:

| Purpose | Packages (version) |
|---|---|
| Core | numpy (1.26.4), scikit-learn (1.6.1), torch (2.9.0) |
| Base regressors | xgboost (3.1.2), lightgbm (4.6.0), catboost (1.2.8), gpboost (1.6.1), ngboost (0.5.8), pgbm (2.2.0), pytorch-tabnet2 (4.5.3) |
| Tuning | optuna (4.6.0), optunahub (0.4.0), cmaes (0.12.0) |
| Interpretability | shap (0.44.0), lime (0.2.0.1), interpret (0.7.4) |
| Conformal prediction | mapie (0.6.0), puncc (0.8.0) |
| Distributions and scoring | treeffuser (fork), ibug, properscoring (0.1) |
| Output | openpyxl (3.1.5), XlsxWriter (3.2.9), matplotlib, seaborn (0.13.2), plotly (5.24.1) |

No separate installation step is needed. The first cell of every notebook (`FIX K1`) detects the environment (Kaggle or
Google Colab) and installs any missing package at these versions.

## Quick start

**On Kaggle**

1. Attach the Kaggle dataset `daneshselwal/reguq-uq-data`, or upload the dataset's `data/` folder.
2. Run **notebook 1** (hyperparameter tuning). The `FIX K1` cell copies the CSV files into the expected layout.
3. Run **notebooks 2–8**, adding the notebook 1 output as an input. The `FIX K2` cell locates `best_params.pkl`.
4. For batch execution, [`tools/kaggle/`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/blob/version2.0/tools/kaggle/README.md) wraps a notebook in a papermill job, names the run
   `REG<DD>_<MM>_<YYYY>_<HH>_<MM>` and records it in [`docs/run_registry.tsv`](run_registry.tsv). Notebook 6 is run as
   one job per regressor to stay within Kaggle's 12-hour session limit.

**On Google Colab.** Place the dataset folder at `MyDrive/Regression/<dataset>_uncertainty_analysis/` and run the notebooks in
the same order. The Colab installation block in the first cell runs only on Colab.

**On a new dataset**

1. Provide `train.csv` and `test.csv` with the target in the last column.
2. Copy the notebooks from [`notebooks/`](methods/index.md).
3. In the first cells, set the dataset folder name, the data file names, `feature_names` and `TARGET_LABEL`.
4. Run notebook 1, then notebooks 2–8.

## Pipeline

The pipeline has eight notebooks. Notebook 1 produces the tuned hyperparameters (`best_params.pkl`), which notebooks 2–7
load; otherwise the notebooks are independent. Notebook 8 trains its own network.

```
 train.csv / test.csv
        │
        ▼
 NB1  Hyperparameter tuning ── best_params.pkl ──┬──► NB2  Quantile regression
      (5-fold CV, Optuna)                        ├──► NB3  Predictive distributions
                                                 ├──► NB4  CARD (diffusion)
                                                 ├──► NB5  Conformal: MAPIE / PUNCC
                                                 ├──► NB6  Conformal: NexCP / online / MFCS / COP
                                                 └──► NB7  Adaptive coverage policies
 NB8  Hyperspherical confidence mapping (own network, independent of NB1)
```

| # | Notebook | Methods | Principal outputs | Method guide |
|:-:|---|---|---|---|
| 1 | Hyperparameter tuning | Optuna AutoSampler, 5-fold CV, 8 pruners; SHAP, LIME, EBM | Tuned settings, CV and test RMSE, interpretability plots | [NB1](methods/01_hyperparameter_tuning.md) |
| 2 | Quantile regression | 13 quantile levels per model | Coverage, width, CRPS, crossing rate | [NB2](methods/02_quantile_regression.md) |
| 3 | Predictive distributions | NGBoost, PGBM, IBUG, Treeffuser | μ̂, σ̂, NLL, CRPS, PIT, calibration | [NB3](methods/03_probabilistic_distribution.md) |
| 4 | CARD | Guided diffusion, 1,000 samples per point | Predictive distribution, CRPS, calibration | [NB4](methods/04_probabilistic_distribution_card.md) |
| 5 | Conformal (MAPIE, PUNCC) | Split, CV+, J+aB, CQR | Intervals, coverage, width | [NB5](methods/05_conformal_mapie_puncc.md) |
| 6 | Conformal (NexCP, online, MFCS) | NexCP (4 variants), ACI, FACI, SF-OGD, SAOCP, online split/CV+/J+aB, MFCS, COP, AlphaNet, Extreme CP | Intervals per family | [NB6](methods/06_conformal_nexcp_online.md) |
| 7 | Adaptive coverage policies | ACP with e-values; λ ∈ {10, 20, 50} | Learned level, coverage, width | [NB7](methods/07_adaptive_coverage_policies.md) |
| 8 | Hyperspherical confidence mapping | HCM (single network) | Coverage at 1/2/3σ, error–uncertainty correlation | [NB8](methods/08_hyperspherical_confidence_mapping.md) |

## Methods

### Base regressors

Ten regressors are tuned in notebook 1. Nine of them are carried into the UQ notebooks; RandomForest is used for tuning
only.

| Model | Type | Reference | Used in |
|---|---|---|---|
| RandomForest | Bagged trees | Breiman (2001) | NB1 only |
| GradientBoosting | Gradient-boosted trees | Friedman (2001) | NB1–NB7 |
| XGBoost | Gradient-boosted trees | Chen & Guestrin (2016) | NB1–NB7 |
| LightGBM | Gradient-boosted trees | Ke et al. (2017) | NB1–NB7 |
| CatBoost | Gradient-boosted trees | Prokhorenkova et al. (2018) | NB1–NB7 |
| GPBoost | Gradient-boosted trees with Gaussian process | Sigrist (2022) | NB1–NB7 |
| HistGradientBoosting | Histogram gradient boosting | Pedregosa et al. (2011) | NB1–NB7 |
| NGBoost | Probabilistic boosting (natural gradient) | Duan et al. (2020) | NB1–NB7 |
| PGBM | Probabilistic gradient boosting | Sprangers et al. (2021) | NB1–NB7 |
| TabNet | Attentive neural network for tabular data | Arik & Pfister (2021) | NB1–NB7 |

### Uncertainty-quantification methods

| Family | Method | Reference | Implementation | Guarantee |
|---|---|---|---|---|
| Quantile regression | Pinball-loss quantile models | Koenker & Bassett (1978) | Native model objectives | None |
| Predictive distribution | NGBoost | Duan et al. (2020) | `ngboost` | None |
| | PGBM | Sprangers et al. (2021) | `pgbm` | None |
| | IBUG | Brophy & Lowd (2022) | `ibug` | None |
| | Treeffuser | Beltran-Velez et al. (2024) | `treeffuser` (fork) | None |
| | CARD | Han, Zheng & Zhou (2022) | Re-implemented from the official code | None |
| Conformal: split and resampling | Split conformal | Vovk et al. (2005); Lei et al. (2018) | MAPIE, PUNCC | Finite-sample, marginal |
| | CV+ | Barber et al. (2021) | MAPIE, PUNCC | Finite-sample (1 − 2α, minus a small term) |
| | Jackknife+-after-bootstrap (J+aB) | Kim, Xu & Barber (2020) | MAPIE | Finite-sample (1 − 2α) |
| | Conformalized quantile regression (CQR) | Romano, Patterson & Candès (2019) | PUNCC | Finite-sample, marginal |
| Conformal: weighted | NexCP (split, full, CV+, J+aB) | Barber et al. (2023) | Notebook implementation | Coverage gap bounded by weighted total variation |
| Conformal: online | ACI | Gibbs & Candès (2021) | Notebook implementation | Long-run coverage |
| | FACI | Gibbs & Candès (2024) | Ported from reference code | Long-run coverage |
| | SF-OGD, SAOCP | Bhatnagar et al. (2023) | Ported from reference code | Long-run coverage |
| | Online split / CV+ / J+aB, MFCS | See [the mathematics](theory/online.md#online-split-cv-jab-and-mfcs) | Notebook implementation | None proven for these variants; about 90% expected if the rows are exchangeable |
| | COP | Hu et al. (2026) | Following the official code | Long-run coverage |
| Conformal: tail | Extreme CP (one-sided) | Pasche, Lam & Engelke (2025) | Following the official code | Tail coverage |
| Learned coverage | AlphaNet / ACP with e-values | Gauthier, Bach & Jordan (2025, 2026) | Following the official code | At the learned level |
| Single network | HCM | Choi et al. (2026) | Following the official code | None (calibrated scale) |

Full bibliographic entries, with links to the reference implementations, are in
[`references/REFERENCES.md`](references.md). The derivation of each method, with proofs,
worked examples and the differences between paper and code, is in [The mathematics](theory/index.md); short summaries are in the
[method guides](methods/index.md).

**Split conformal prediction, the common building block.** The model is fitted on part of the training data, and the
absolute residuals $s_i=|y_i-\hat f(x_i)|$ are computed on the remaining $m$ calibration points. With

$$
\hat q = s_{(k)},\qquad k=\bigl\lceil (m+1)(1-\alpha)\bigr\rceil,\qquad \alpha=0.1,
$$

the interval for a new point is $\hat C(x)=[\hat f(x)-\hat q,\ \hat f(x)+\hat q]$, and under exchangeability
$\Pr\{Y\in\hat C(X)\}\ge 1-\alpha$ whatever the model. The other conformal methods change one element of this construction:
the reuse of training points for calibration (CV+, J+aB), the score (CQR), the weighting of residuals (NexCP), or a
sequential update of the radius (online methods).

## Evaluation protocol

**Data split.** One fixed train/test split per dataset, stored in the dataset's `data/` folder. Hyperparameters are selected
by 5-fold cross-validation on the training set (`KFold(shuffle=True, random_state=42)`); the test set is used only for
evaluation.

**Target coverage.** 90% (α = 0.1) for every interval method except HCM.

**Metrics**

| Metric | Definition | Desired value |
|---|---|---|
| **Coverage** | Share of test points inside their interval | ≥ 90% within sampling tolerance |
| **Width** | Mean upper minus lower bound, in target units | Small, given valid coverage |
| **Relative width** | Width divided by the standard deviation of the test target | Small; comparable across datasets |
| **CRPS** | Continuous ranked probability score | Low |
| **NLL** | Negative log-likelihood of the observation under the predictive distribution | Low |
| **PIT** | Predicted CDF evaluated at the observation | Uniform histogram |
| **Crossing rate** | Share of points whose separately fitted quantiles are not monotone | 0 |
| **RMSE** | Root mean squared error of the point prediction | Low |

**Validity.** The number of covered test points is binomial, so the coverage of a correctly calibrated 90% method has
standard error $\sqrt{0.09/n}$. An interval is **valid** when its coverage is not significantly below 90% in a one-sided
test at the 5% level:

$$
\hat c\ \ge\ 0.9-1.645\sqrt{\frac{0.09}{n_{\text{test}}}} .
$$

| Test points | 24 | 47 | 95 | 186 | 365 |
|---|--:|--:|--:|--:|--:|
| Validity threshold | 79.9% | 82.8% | 84.9% | 86.4% | 87.4% |

**Comparing regressors.** For each regressor the 20 two-sided conformal methods of notebooks 5 and 6 are evaluated. A
regressor's **sharpness** is the median width over the methods for which its intervals are valid. NexCP Full intervals that
reach the edge of the label grid are only lower bounds on the true width and are not ranked. Extreme CP (one-sided) and ACP
(learned coverage level) are reported separately.
