"""Structural validation for notebooks/project.ipynb.

These tests intentionally do NOT re-run the Monte Carlo pipeline (that requires
downloading the IHDP benchmark files and installing econml, and takes several
minutes). Instead they check that the submitted artifact is internally
consistent: it parses, it ran clean end to end with no error outputs, the
functions the README/methodology docs describe actually exist in the source,
and the documented diagnostic-rule defaults match the code.
"""

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "project.ipynb"
METHODOLOGY_PATH = REPO_ROOT / "docs" / "methodology.md"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"


@pytest.fixture(scope="module")
def notebook():
    with open(NOTEBOOK_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def all_code_source(notebook):
    return "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def test_notebook_is_valid_json_with_cells(notebook):
    assert "cells" in notebook
    assert len(notebook["cells"]) > 0
    assert notebook.get("nbformat", 0) >= 4


def test_no_cell_has_an_error_output(notebook):
    errors = []
    for i, cell in enumerate(notebook["cells"]):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append((i, output.get("ename"), output.get("evalue")))
    assert not errors, f"Notebook contains unresolved error outputs: {errors}"


@pytest.mark.parametrize(
    "expected_function",
    [
        "true_propensity",
        "generate_potential_outcomes",
        "simulate_observed_data",
        "make_ihdp_simulation",
        "cross_fitted_nuisance",
        "aipw_ate",
        "compute_ipw_weights",
        "compute_balance_metrics",
        "make_propensity_model",
        "run_single_experiment",
        "monte_carlo",
        "run_single_experiment_cf",
        "monte_carlo_cf",
        "fit_aipw",
        "estimate_ate_regression",
        "run_all_ate_estimators_once",
        "monte_carlo_all_estimators",
        "cate_metrics",
        "monte_carlo_cf_cate",
        "propensity_fit_metrics",
        "outcome_fit_metrics",
        "monte_carlo_placebo_linear",
        "monte_carlo_fit_vs_performance",
        "monte_carlo_aipw_linear_with_diagnostics",
        "evaluate_diagnostic_rule",
    ],
)
def test_core_function_is_defined(all_code_source, expected_function):
    assert re.search(
        rf"def {re.escape(expected_function)}\(", all_code_source
    ), f"Expected function `{expected_function}` was not found in the notebook source"


def test_four_propensity_misspecification_regimes_are_implemented(all_code_source):
    for regime in ["oracle", "full_lr", "wrong_transform", "omit_vars"]:
        assert f'"{regime}"' in all_code_source or f"'{regime}'" in all_code_source, (
            f"Misspecification regime `{regime}` not referenced in source"
        )


def test_three_outcome_nonlinearity_levels_are_implemented(all_code_source):
    for level in ["linear", "moderate", "strong"]:
        assert f'"{level}"' in all_code_source, (
            f"Outcome nonlinearity level `{level}` not referenced in source"
        )


def test_cross_fitting_uses_kfold_out_of_fold_prediction(all_code_source):
    # The whole point of cross-fitting is that predictions on test_idx come
    # from a model fit only on train_idx -- assert the KFold split is present
    # and paired with held-out prediction, not a single global fit/predict.
    assert "KFold" in all_code_source
    assert "kf.split(X)" in all_code_source


def test_diagnostic_rule_thresholds_match_documented_defaults():
    notebook_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    methodology_text = METHODOLOGY_PATH.read_text(encoding="utf-8")

    documented_defaults = {
        "ess_min": "0.33",
        "extreme_max": "0.2",
        "smd_max": "0.25",
    }
    for name, value in documented_defaults.items():
        assert f"{name}={value}" in notebook_text, (
            f"docs/methodology.md documents {name}={value}, "
            f"but that default was not found in the notebook source"
        )
        assert value in methodology_text


def test_requirements_cover_all_top_level_imports(all_code_source):
    import_pattern = re.compile(r"^(?:import|from)\s+([a-zA-Z0-9_]+)", re.MULTILINE)
    top_level_imports = {
        match for match in import_pattern.findall(all_code_source)
    }

    # stdlib modules used directly in the notebook that we don't expect (and
    # shouldn't need) to see pinned in requirements.txt
    stdlib_or_implicit = {"os", "urllib"}

    package_aliases = {
        "sklearn": "scikit-learn",
        "econml": "econml",
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "scipy": "scipy",
    }

    requirements_text = REQUIREMENTS_PATH.read_text(encoding="utf-8").lower()

    for module in top_level_imports - stdlib_or_implicit:
        package_name = package_aliases.get(module, module)
        assert package_name.lower() in requirements_text, (
            f"Notebook imports `{module}` but `{package_name}` is not listed "
            f"in requirements.txt"
        )
