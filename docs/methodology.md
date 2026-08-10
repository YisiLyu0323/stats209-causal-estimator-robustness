# Methodology

Full technical detail behind the results summarized in the [README](../README.md). This mirrors
the methodology section of our written report but is organized around the actual code paths in
[`notebooks/project.ipynb`](../notebooks/project.ipynb).

## 1. Base data

We start from the semi-synthetic [IHDP benchmark](https://github.com/AMLab-Amsterdam/CEVAE)
(Louizos et al., 2017): 747 units total (672 train + 75 test in the original release, merged back
into a single pool), 25 real covariates spanning maternal characteristics, infant health measures,
and socioeconomic factors, drawn from the original Infant Health and Development Program
randomized trial. We use replication 0 of the benchmark's 100 available replications.

Critically, **we discard the benchmark's own treatment assignment and outcome surfaces**. IHDP's
original semi-synthetic outcomes were themselves built to be somewhat well-behaved; since our
entire project is about stress-testing estimators under controlled misspecification and weak
overlap, we needed to control the data-generating process ourselves. What we keep is the 25-column
covariate matrix `X`, standardized to zero mean/unit variance.

## 2. Data-generating process

### 2.1 Treatment assignment

```
logit(X) = 0.5·x1 − 0.4·x2 + 0.3·x3² + 0.4·x1·x2 − 0.3·sin(x4) + 0.2·1(x5 > 0)
π*(X) = σ(α · logit(X))
W ~ Bernoulli(π*(X))
```

`α` is the **overlap strength** parameter. We also expose a `"linear"` propensity mode
(`logit = 0.3·x1 − 0.2·x2 + 0.1·x3`) used only in the placebo experiment, where we want the fitted
model to be *correctly* specified so a mismatch can't explain any bias we see. Larger `α` pushes
`π*(X)` toward the boundaries of `[0, 1]`, mechanically shrinking the overlap region and producing
more extreme fitted propensities and heavier-tailed IPW weights downstream — this is our lever for
"limited overlap" independent of outcome-model complexity.

### 2.2 Potential outcomes

Three nonlinearity regimes, each defining `μ0(X)` and the treatment effect `τ(X)`, with
`μ1(X) = μ0(X) + τ(X)` and independent Gaussian noise `ε ~ N(0, noise_scale²)` added to each
potential outcome:

- **Linear:** `μ0 = 1 + 0.5x1 − 0.3x2 + 0.2x3`, `τ = 1 + 0.3x1`
- **Moderate:** `μ0 = 1 + 0.5x1 − 0.3x2 + 0.4x3² + 0.3x1x4`, `τ = 1 + 0.5·1(x1>0) + 0.3x6`
- **Strong:** `μ0 = 1 + 0.6sin(x1) − 0.4x2² + 0.3x3x4 + 0.2e^(−x5²)`,
  `τ = 1 + 0.8tanh(x1+x2) + 0.5·1(x3>0) − 0.3x4x6`

The observed outcome is `Y = W·μ1(X) + (1−W)·μ0(X) + ε`. Because we generate both potential
outcomes for every unit, the true ATE (`E[τ(X)]`) and true CATE (`τ(X)` per unit) are always known
exactly — this is what makes grading estimators possible at all.

## 3. AIPW estimator

Given cross-fitted nuisance estimates `ê(X)`, `μ̂0(X)`, `μ̂1(X)`:

```
τ̂_AIPW = (1/n) Σᵢ [ μ̂1(Xᵢ) − μ̂0(Xᵢ) + Wᵢ(Yᵢ − μ̂1(Xᵢ))/ê(Xᵢ) − (1−Wᵢ)(Yᵢ − μ̂0(Xᵢ))/(1−ê(Xᵢ)) ]
```

implemented in `aipw_ate()`, which also returns the per-unit influence function `ψᵢ` used to build
a 95% Wald confidence interval: `SE = sqrt(Var(ψ)/n)`, `CI = τ̂ ± 1.96·SE`.

**Cross-fitting** (`cross_fitted_nuisance()`): 5-fold splits; on each fold, the propensity model is
fit on the other 4 folds and predicts on the held-out fold, and the outcome model is fit
*separately* on treated and control units within the training folds (`om0`/`om1`) and predicts on
the held-out fold for both potential outcomes. This out-of-fold prediction is what prevents a
flexible outcome or propensity model from overfitting its own training residuals into an
artificially small apparent bias.

Fitted propensities are clipped to `[0.01, 0.99]` by default (configurable via the `clip` argument)
to bound the influence of any single unit's inverse-probability weight.

### 3.1 Propensity misspecification regimes (`make_propensity_model`)

| Regime | What it does | Mimics |
|---|---|---|
| `oracle` | Uses the true `π*(X)` directly, no model fit | Upper bound / sanity check |
| `full_lr` | Logistic regression on raw `X` | Correctly-specified-looking but still linear |
| `wrong_transform` | Logistic regression on `log(\|X\| + 1e-3)` | Analyst applies the wrong feature transform |
| `omit_vars` | Drops `x1–x4` (the covariates that actually drive `π*`) before fitting | Omitted-variable bias |

### 3.2 Extended estimator suite

Beyond the four misspecification regimes above (all paired with a random-forest outcome model), we
separately built out a wider comparison used in the placebo and grid experiments
(`run_all_ate_estimators_once`): AIPW with oracle propensity + RF outcome, AIPW with logistic
propensity + RF outcome, AIPW with a random-forest propensity model, AIPW with a fully linear
outcome+propensity pair, a plug-in linear regression with treatment interactions, a plug-in random
forest regression, and the causal forest ATE. This is the set compared in the placebo bias table.

## 4. Causal forest

`run_single_experiment_cf()` wraps EconML's `CausalForestDML`: a `RandomForestRegressor` first
stage for the outcome model, a `LogisticRegression` first stage for the (binary) treatment model,
and `discrete_treatment=True`. We call `cf.effect(X)` to get per-unit CATE estimates `τ̂(X)` and
average them for the ATE. Default hyperparameters across all experiments: 500 trees,
`min_samples_leaf=10`, no max depth cap.

## 5. Diagnostics

All computed in `compute_ipw_weights()`, `compute_balance_metrics()`, and
`propensity_fit_metrics()` / `outcome_fit_metrics()`:

- **IPW weights:** `w_treated = W/ê(X)`, `w_control = (1−W)/(1−ê(X))`.
- **Effective sample size:** `ESS = (Σw)² / Σw²`; we report `ESS/n` so it's comparable across
  sample sizes.
- **Extreme propensity fraction:** `mean(ê(X) < 0.05 OR ê(X) > 0.95)`.
- **Weighted SMD:** for each of the 25 covariates, the standardized mean difference between
  treated and control groups *after* IPW weighting (`compute_balance_metrics`), summarized by its
  max across covariates. This directly measures whether the fitted propensity model actually
  achieves covariate balance, independent of how well it predicts treatment in a log-loss/AUC
  sense.
- **Nuisance predictive fit:** 5-fold cross-validated log-loss/AUC for the propensity classifier,
  cross-validated MSE for the outcome regressor (`propensity_fit_metrics`, `outcome_fit_metrics`).

## 6. The diagnostic rule (`evaluate_diagnostic_rule`)

```python
rule_safe = (
    (ess_ratio >= 0.33)
    & (extreme_frac <= 0.20)
    & (smd_max_weighted <= 0.25)
)
```

A regime is "unsafe" if it fails any of the three thresholds. We evaluate this rule against
`abs_bias <= 0.2` (a fixed bias tolerance) and interval coverage, over 100 Monte Carlo replications
at strong outcome nonlinearity and overlap strength 1.5 — the most adversarial single setting we
test. The thresholds themselves are exposed as function arguments precisely because they're
benchmark-specific tuning choices, not universal constants; re-running this rule against a
different dataset should mean re-tuning them, not assuming they transfer.

## 7. Experimental grid

`monte_carlo_all_estimators_grid()` and `monte_carlo_cf_cate_grid()` sweep all 7 estimators (or CF
CATE metrics) across the full 3×3 cross of outcome nonlinearity (`linear`/`moderate`/`strong`) ×
overlap strength (`1.0`/`1.5`/`2.0`), each cell averaged over `R=50` replications, to produce the
supplementary RMSE-by-regime comparisons in the notebook's final section.

## 8. Reproducibility

Every stochastic function threads an explicit `seed` or `seed_base` (offset by replication index)
through `numpy`'s `default_rng`, `sklearn`'s `random_state`, and `KFold`'s `random_state`. Any
single number quoted in the [README](../README.md) results table can be regenerated by calling the
corresponding function with the same seed arguments shown in the notebook, without needing to
re-run the entire notebook end to end.
