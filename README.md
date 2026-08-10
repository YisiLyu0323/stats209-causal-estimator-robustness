# When Do AIPW and Causal Forests Actually Break? A Diagnostic-Guided Study

A STATS 209 (Introduction to Causal Inference, Stanford) final project where my teammates and I
built a semi-synthetic benchmark to systematically stress-test two of the most commonly used
causal effect estimators — **AIPW** (augmented inverse probability weighting) and **causal
forests** — and asked a pretty practical question: when do these estimators actually fall apart,
and can you tell *before* you trust the number they give you?

Short version: yes, mostly. AIPW is close to unbiased and has the lowest variance when overlap is
decent and the propensity model is roughly right. But if you fit a propensity model that omits
key confounders, AIPW's reported 95% confidence interval only actually covers the truth **22% of
the time** — not 95% — even though the point estimate itself doesn't look obviously broken. We
built a simple three-number diagnostic rule (effective sample size ratio, fraction of extreme
propensities, weighted covariate balance) that flags exactly these situations, and it's
substantially more useful than staring at the point estimate and hoping.

Co-authored with Olivia Fan ([olivfan@stanford.edu](mailto:olivfan@stanford.edu)) and Yi Jing
([jingi@stanford.edu](mailto:jingi@stanford.edu)) for STATS 209, Winter 2025-26.

## Why I'm putting this on GitHub

A lot of my other projects are "here's a model, here's a metric it hit." This one's different —
it's closer to a systems-reliability question than a modeling question: given a tool that's
supposed to work under certain assumptions, how do you build a controlled experiment that tells
you exactly where those assumptions stop holding, and how do you turn that into something an
analyst can actually check before they ship a number? That's the same instinct I bring to
debugging a flaky production service — don't just note that it broke, build the smallest
repeatable experiment that isolates why.

## The research question

Analysts constantly have to choose between AIPW (doubly robust — consistent if *either* the
outcome model or the propensity model is right) and causal forests (a flexible, nonparametric
tree-based estimator that sidesteps needing an explicit propensity model at all, at some variance
cost). In practice nobody hands you a proof that your propensity model is correctly specified.
So: which one do you reach for, and how do you know if you're in trouble?

To answer this without hand-waving, we needed a setting where we actually know the ground truth
ATE and CATE — which observational data never gives you. So we built a semi-synthetic benchmark.

## Data and experimental design

We start from the real [IHDP](https://github.com/AMLab-Amsterdam/CEVAE) covariates (747 units, 25
maternal/infant/socioeconomic variables from the original Infant Health and Development Program
study) but **throw out the original treatment and outcome variables** and write our own structural
equations for both, so we always know the true propensity score π*(X), the true conditional means
μ₀(X)/μ₁(X), and the true individual treatment effect τ(X) = μ₁(X) − μ₀(X). This keeps the
covariate structure realistic while giving us a fully known answer key to grade every estimator
against.

The data-generating process has two independent knobs:

- **Overlap severity** — a scaling parameter on the true propensity logit. Larger values push
  propensities toward 0/1, shrinking the region where both treated and control units actually
  exist.
- **Outcome nonlinearity** — three levels (linear / moderate / strong), ranging from a purely
  additive outcome surface to one with `sin`, `tanh`, quadratic terms, and effect heterogeneity
  that depends on interactions between covariates.

On top of that, we deliberately misspecify the propensity model AIPW uses in four ways that mirror
real analyst mistakes: using the **oracle** propensity (upper bound), a **linear-only logistic**
fit that misses all the true nonlinear structure, a **wrong-transform** fit (log-transforming
covariates that shouldn't be), and an **omit-variables** fit that drops the covariates that
actually drive treatment assignment. Every AIPW variant uses 5-fold cross-fitting for the nuisance
models so we're not overfitting bias into our own numbers.

## What we actually measured

Beyond bias/RMSE/coverage, we tracked five diagnostics that are supposed to be the *early-warning
signs* of AIPW instability, computed directly from the fitted nuisance models (no peeking at
ground truth required):

- **IPW weight distribution** and its **95th percentile / max**
- **Effective sample size (ESS) ratio** — `(Σw)² / Σw²`, normalized by n; low ESS means only a
  small fraction of units are actually informing the estimate
- **Fraction of extreme fitted propensities** — `P(ê(X) < 0.05 or ê(X) > 0.95)`
- **Weighted standardized mean differences (SMD)** across all 25 covariates after IPW weighting —
  residual covariate imbalance the propensity model failed to remove
- **Nuisance-model predictive fit** — cross-validated propensity AUC/log-loss and outcome-model MSE

## Results

**AIPW under propensity misspecification** (R = 50 Monte Carlo replications per setting, moderate
outcome nonlinearity, overlap strength 1.5):

| Propensity model | Bias | RMSE | 95% CI coverage | ESS ratio | Max weighted SMD |
|---|---|---|---|---|---|
| Oracle | 0.050 | 0.150 | 84% | 0.57 | 0.24 |
| Linear-only logistic | 0.095 | 0.158 | 82% | 0.62 | 0.10 |
| Wrong transform | 0.144 | 0.190 | 72% | 0.66 | 0.25 |
| **Omit key variables** | **0.289** | **0.308** | **22%** | 0.70 | 0.24 |

The headline number is that last row: omitting the covariates that drive treatment assignment
roughly **6x's the coverage failure rate** of the confidence interval (from a nominal 95% down to
an actual 22%), which is a much more dramatic failure than the point-estimate bias alone suggests.
An analyst just looking at "my ATE estimate looks reasonable" would have no idea their interval is
lying to them.

**Causal forest, same DGP:** bias = −0.104, RMSE = 0.135, variance = 0.0072 — lower RMSE than any
misspecified AIPW variant here, at the cost of a small persistent negative bias from the forest's
regularization/shrinkage.

**Placebo check (true ATE = 0, well-specified linear regime, R = 50):** every estimator we tested
(five AIPW variants, two regression-based estimators, and the causal forest) is unbiased to within
Monte Carlo noise — bias magnitudes all under 0.04, standard deviations all in the 0.10–0.11 range.
This matters because it rules out a boring failure mode: none of our "these estimators break"
findings later are because something in the implementation is broken in the easy case.

**CATE recovery:** causal forests preserve the *ranking* and broad shape of the true heterogeneous
treatment effect function even under strong nonlinearity and weak overlap, though individual
estimates shrink toward the mean in low-signal/low-overlap regions — the classic bias-variance
tradeoff of tree-based estimators, visible directly in the true-vs-estimated CATE scatter plot in
the notebook.

**The diagnostic rule.** We flag a regime "unsafe" if any of: ESS ratio < 0.33, extreme-propensity
fraction > 20%, or max weighted SMD > 0.25. Evaluated over R = 100 runs at strong nonlinearity and
weak overlap: 99% of runs were flagged "safe," and within that safe group, 82% had |bias| ≤ 0.2
and 90% had good coverage — meaning the rule is doing real work at separating trustworthy runs
from risky ones using only observable quantities computed *before* you ever see the ground truth.

## Repository structure

```
stats209-causal-estimator-robustness/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   ├── methodology.md          # full technical writeup: DGP equations, estimators, diagnostics
│   └── recruiter_overview.md   # 60-second version for a resume screen
├── notebooks/
│   └── project.ipynb           # the full analysis, with all outputs/plots rendered inline
└── tests/
    └── test_notebook_integrity.py  # structural checks that don't require re-running the pipeline
```

`project.ipynb` is the actual notebook we submitted, complete with saved outputs — GitHub renders
the plots inline, so you can read through the whole analysis without running anything locally.

## Quick start

The notebook downloads the IHDP `.npz` files itself on first run (from
[fredjo.com](https://www.fredjo.com/), the standard public mirror for this benchmark), so there's
no manual data step:

```bash
git clone https://github.com/YisiLyu0323/stats209-causal-estimator-robustness.git
cd stats209-causal-estimator-robustness
python -m pip install -r requirements.txt
jupyter lab notebooks/project.ipynb
```

To sanity-check the notebook's structure without re-running the full Monte Carlo pipeline
(which takes a few minutes end to end, mostly in the causal-forest fits):

```bash
python -m pytest tests
```

## Engineering notes

- **Cross-fitting isn't optional here, it's the whole point.** `cross_fitted_nuisance()` fits the
  propensity and outcome models on 4 folds and predicts on the held-out 5th, for every replication.
  Without this, AIPW's own nuisance-model overfitting would leak into the "bias" numbers we're
  trying to measure, and we'd be measuring overfitting, not misspecification.
- **Every Monte Carlo function takes an explicit `seed_base`, offset by the replication index.**
  This was a deliberate choice so that any single result in the paper — a specific bias number, a
  specific coverage rate — is exactly reproducible by re-running that one function call, instead of
  needing to rerun the entire notebook top to bottom to regenerate one number.
- **The diagnostic rule is intentionally observable-only.** Every input to `evaluate_diagnostic_rule()`
  (ESS ratio, extreme-propensity fraction, weighted SMD) is computable from the fitted nuisance
  models alone, with zero access to ground truth. That's the entire point of a diagnostic — if it
  needed the true ATE to compute, it wouldn't be useful to an actual analyst working with real data.
- **Being honest about the notebook's structure:** this was iterative research code, not a shipped
  library, and it shows — a few helper functions (`fit_aipw`, `run_all_ate_estimators_once`,
  `monte_carlo_all_estimators`) get redefined more than once across the notebook as the analysis
  evolved, and a couple of the later experiment cells rerun Monte Carlo simulations that an earlier
  cell already computed. I left this as-is rather than silently cleaning it up, because it's the
  actual artifact we submitted and I'd rather be upfront about what real, iterative analysis code
  looks like than present a version that never existed. If I were turning this into a production
  diagnostics library, the obvious next step is exactly what you'd expect: pull the DGP, estimators,
  and diagnostics into separate modules, dedupe the redefinitions, and cache the Monte Carlo runs
  instead of recomputing them across cells.

## Limitations, honestly

- This is a semi-synthetic benchmark, not real observational data — it can't capture every way
  real-world confounding gets messy, and that's a deliberate tradeoff for having ground truth to
  grade against at all.
- We only evaluate AIPW and causal forests, not TMLE, R-learner, or other doubly-robust variants —
  scoped intentionally so we could go deep on diagnostics for two representative estimators rather
  than shallow across many.
- Sample size is fixed at IHDP's 747 units throughout; we don't study asymptotic or
  high-dimensional-covariate regimes.
- The diagnostic rule's thresholds (ESS ratio 0.33, extreme fraction 0.2, SMD 0.25) were tuned by
  us on this benchmark family — they're a reasonable starting point, not a universal constant, and
  the notebook's `evaluate_diagnostic_rule()` takes them as arguments specifically so they can be
  re-tuned for a different dataset.

## Background

STATS 209 is Stanford's causal inference course, and the whole arc of the class — potential
outcomes, propensity scores, doubly robust estimation, double machine learning — builds directly
toward being able to design an experiment like this one instead of just calling `CausalForestDML()`
and trusting the output. It pairs naturally with the rest of my statistics coursework at Stanford
(STATS 200/203 for the theoretical foundations, STATS 202 for statistical learning) and with
[my CS 231N project](https://github.com/YisiLyu0323/cs231n-energy-guided-style-transfer) and
[my CS 295 project](https://github.com/YisiLyu0323/cs295-codeql-fastapi-taint-analysis) — three
different flavors of the same underlying question I keep coming back to: given a tool that makes
strong claims about how well it works, what's the smallest controlled experiment that tells you
exactly where those claims stop being true.

## Author

**Yisi (Amy) Lyu** — MS Data Science & Statistics, Stanford (2026); BS Statistics & Data Science,
UC Santa Barbara (2024). [LinkedIn](https://www.linkedin.com/in/yisilyu0323)

## License

MIT — see [LICENSE](LICENSE). The IHDP covariates originate from the semi-synthetic benchmark
release by Louizos et al. (2017); we simulate our own treatment/outcome variables on top of them
and do not redistribute the raw benchmark files here (the notebook downloads them directly from
the public mirror on first run).
