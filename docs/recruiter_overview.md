# Recruiter / Hiring Manager Overview

**60-second version:** I built a controlled experiment that answers a question most teams using
causal inference in production never actually test — when does a standard estimator's confidence
interval quietly stop meaning what it claims to mean, and can you detect that from data alone
before you ship a decision based on it?

## What I did

- Built a semi-synthetic benchmark on top of real covariates (IHDP, 747 units, 25 features) with
  known ground-truth treatment effects, so every estimator we tested could be graded against an
  actual answer key instead of assumed to be correct.
- Implemented AIPW (augmented inverse probability weighting) from the influence-function formula
  with 5-fold cross-fitting, and benchmarked it against causal forests (EconML's `CausalForestDML`)
  across a systematic grid of outcome nonlinearity and treatment-overlap conditions.
- Deliberately misspecified the propensity model in four realistic ways an analyst might
  accidentally do it (wrong functional form, wrong variable transform, omitted confounders) and
  measured exactly how each failure mode propagates into bias, RMSE, and — most importantly —
  actual confidence-interval coverage.
- Designed and validated a three-signal diagnostic rule (effective sample size, extreme-propensity
  fraction, weighted covariate balance) that separates trustworthy estimates from high-risk ones
  using only information available at estimation time, no ground truth required.
- Ran everything as a proper Monte Carlo study (50–100 replications per condition, fixed and
  reproducible seeds throughout) rather than eyeballing a single run.

## Why this matters for the roles I'm applying to

**Data Science:** this is the exact kind of "is our estimator lying to us" question that comes up
constantly in causal/experimentation work — A/B test estimators, uplift models, marketing
attribution — anywhere you're inferring a causal effect from observational or quasi-experimental
data and someone downstream is going to make a real decision off your confidence interval. I don't
just fit a model and report a number; I build the experiment that tells you when to trust that
number and when not to.

**Software / ML Engineering:** every Monte Carlo function here is written to be independently
reproducible (explicit seeding, no hidden global state), the cross-fitting logic is factored so the
same nuisance-fitting code path serves every propensity-misspecification regime without
duplication, and the diagnostic rule is exposed with its thresholds as arguments rather than hard
-coded, specifically so it can be re-tuned for a different dataset. I also didn't pretend the
research notebook was cleaner than it actually is — the [README](../README.md) is upfront about
where the analysis has real iterative cruft and what I'd refactor first if this became a shipped
tool.

## Where this connects to my other work

This project is the statistics/causal-inference leg of a stool that also includes applied deep
learning ([CS 231N project](https://github.com/YisiLyu0323/cs231n-energy-guided-style-transfer))
and software-security program analysis
([CS 295 project](https://github.com/YisiLyu0323/cs295-codeql-fastapi-taint-analysis)) — plus
production backend/data-platform experience at Penumbra and Data Application Lab. The throughline
across all of it is the same: given a system or a tool that makes a claim about how well it works,
build the smallest controlled experiment that tells you exactly where that claim stops holding.

See the [README](../README.md) for full results and the [methodology doc](methodology.md) for
implementation details.
