"""
Unit tests for src/model.py — MMM Model Training and Evaluation.

Test categories:
    1. Metric utilities          — RMSE, MAE, MAPE, WAPE, R2 correctness
    2. Walk-forward CV           — temporal ordering, no data leakage
    3. Channel contributions     — linear model decomposition
    4. Feature importance        — extraction for linear and tree models
    5. Model selection           — best model picked by test RMSE
    6. Integration (smoke)       — train_and_evaluate() on real data
"""

from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge, ElasticNet

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.model import (
    compute_metrics,
    _mape,
    _wape,
    _wf_cv_score,
    extract_feature_importance,
    compute_channel_contributions,
    select_best_model,
    CHANNEL_FEATURES,
    CHANNEL_NAMES,
    RIDGE_ALPHA_GRID,
)
from src.processing import (
    RAW_DATA_PATH,
    PRIMARY_FEATURE_SET,
    run_pipeline,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline_result():
    """Run full preprocessing pipeline once for the module (expensive)."""
    return run_pipeline(
        raw_data_path=RAW_DATA_PATH,
        feature_set=PRIMARY_FEATURE_SET,
        save=False,
        verbose=False,
    )


@pytest.fixture(scope="module")
def fitted_ridge(pipeline_result):
    """Fit a Ridge model once for reuse across tests."""
    model = Ridge(alpha=10.0, fit_intercept=True)
    model.fit(pipeline_result["X_train_scaled"], pipeline_result["y_train"].values)
    return model


@pytest.fixture
def simple_y_true():
    return np.array([10.0, 12.0, 8.0, 11.0, 9.5])


@pytest.fixture
def simple_y_pred():
    return np.array([10.5, 11.5, 8.5, 10.0, 9.0])


# ===========================================================================
# 1. METRIC UTILITIES
# ===========================================================================

class TestMetricUtilities:
    """Tests for compute_metrics, _mape, _wape."""

    def test_rmse_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        metrics = compute_metrics(y, y)
        assert metrics["rmse"] == pytest.approx(0.0, abs=1e-10)

    def test_mae_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        metrics = compute_metrics(y, y)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-10)

    def test_r2_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        metrics = compute_metrics(y, y)
        assert metrics["r2"] == pytest.approx(1.0, abs=1e-10)

    def test_rmse_known_value(self, simple_y_true, simple_y_pred):
        """Manual RMSE check: sqrt(mean((diff)^2))."""
        diff = simple_y_true - simple_y_pred
        expected_rmse = float(np.sqrt(np.mean(diff ** 2)))
        metrics = compute_metrics(simple_y_true, simple_y_pred)
        assert metrics["rmse"] == pytest.approx(expected_rmse, rel=1e-5)

    def test_mae_known_value(self, simple_y_true, simple_y_pred):
        expected_mae = float(np.mean(np.abs(simple_y_true - simple_y_pred)))
        metrics = compute_metrics(simple_y_true, simple_y_pred)
        assert metrics["mae"] == pytest.approx(expected_mae, rel=1e-5)

    def test_mape_known_value(self, simple_y_true, simple_y_pred):
        expected = float(
            np.mean(np.abs((simple_y_true - simple_y_pred) / simple_y_true)) * 100.0
        )
        result = _mape(simple_y_true, simple_y_pred)
        assert result == pytest.approx(expected, rel=1e-4)

    def test_wape_known_value(self, simple_y_true, simple_y_pred):
        expected = float(
            np.sum(np.abs(simple_y_true - simple_y_pred)) / np.sum(np.abs(simple_y_true)) * 100.0
        )
        result = _wape(simple_y_true, simple_y_pred)
        assert result == pytest.approx(expected, rel=1e-4)

    def test_mape_zero_denominator_returns_nan(self):
        """When all y_true values are zero, MAPE should return NaN (not error)."""
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        result = _mape(y_true, y_pred)
        assert np.isnan(result), f"Expected NaN for zero denominator, got {result}"

    def test_wape_zero_denominator_returns_nan(self):
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        result = _wape(y_true, y_pred)
        assert np.isnan(result)

    def test_metrics_dict_has_required_keys(self, simple_y_true, simple_y_pred):
        metrics = compute_metrics(simple_y_true, simple_y_pred)
        for key in ["rmse", "mae", "mape", "wape", "r2"]:
            assert key in metrics, f"Missing metric key: {key}"

    def test_metrics_all_finite(self, simple_y_true, simple_y_pred):
        metrics = compute_metrics(simple_y_true, simple_y_pred)
        for k, v in metrics.items():
            assert np.isfinite(v), f"Metric {k} is not finite: {v}"


# ===========================================================================
# 2. WALK-FORWARD CV
# ===========================================================================

class TestWalkForwardCV:
    """Tests for _wf_cv_score — temporal ordering and no leakage."""

    def test_cv_returns_expected_keys(self, pipeline_result):
        """CV result dict must have standard keys."""
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1.0},
            X_train, y_train, cv_splits, train_index,
        )
        for key in ["mean_rmse", "std_rmse", "mean_mape", "std_mape", "n_folds", "fold_rmse"]:
            assert key in result, f"Missing key in CV result: {key}"

    def test_cv_n_folds_positive(self, pipeline_result):
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1.0},
            X_train, y_train, cv_splits, train_index,
        )
        assert result["n_folds"] > 0, "Expected at least one CV fold"

    def test_cv_fold_count_matches_splits(self, pipeline_result):
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1.0},
            X_train, y_train, cv_splits, train_index,
        )
        assert result["n_folds"] == len(cv_splits)

    def test_cv_mean_rmse_positive(self, pipeline_result):
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1.0},
            X_train, y_train, cv_splits, train_index,
        )
        assert result["mean_rmse"] > 0, "CV mean RMSE must be positive"

    def test_cv_std_rmse_non_negative(self, pipeline_result):
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1.0},
            X_train, y_train, cv_splits, train_index,
        )
        assert result["std_rmse"] >= 0

    def test_cv_temporal_order_preserved(self, pipeline_result):
        """
        CRITICAL: All CV folds must have training data strictly before validation data.
        This verifies no future data leaks into any fold.
        """
        cv_splits = pipeline_result["cv_splits"]
        for i, (train_idx, val_idx) in enumerate(cv_splits):
            assert train_idx.max() < val_idx.min(), (
                f"Fold {i}: temporal ordering violated. "
                f"Train max={train_idx.max().date()} >= val min={val_idx.min().date()}"
            )

    def test_cv_no_overlap_between_train_and_val_dates(self, pipeline_result):
        """Each fold's train and val sets must not share any dates."""
        cv_splits = pipeline_result["cv_splits"]
        for i, (train_idx, val_idx) in enumerate(cv_splits):
            overlap = train_idx.intersection(val_idx)
            assert len(overlap) == 0, (
                f"Fold {i}: {len(overlap)} overlapping dates between train and val."
            )

    def test_cv_fold_rmse_list_length(self, pipeline_result):
        """fold_rmse list length must match n_folds."""
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1.0},
            X_train, y_train, cv_splits, train_index,
        )
        assert len(result["fold_rmse"]) == result["n_folds"]

    def test_cv_higher_alpha_has_reasonable_rmse(self, pipeline_result):
        """Ridge with high alpha (strong regularisation) should still give finite RMSE."""
        X_train = pipeline_result["X_train_scaled"]
        y_train = pipeline_result["y_train"].values
        cv_splits = pipeline_result["cv_splits"]
        train_index = pipeline_result["train_index"]

        result = _wf_cv_score(
            Ridge, {"alpha": 1000.0},
            X_train, y_train, cv_splits, train_index,
        )
        assert np.isfinite(result["mean_rmse"]), "CV RMSE should be finite for high alpha"


# ===========================================================================
# 3. CHANNEL CONTRIBUTIONS
# ===========================================================================

class TestChannelContributions:
    """Tests for compute_channel_contributions on linear models."""

    def test_contributions_returned_for_ridge(self, pipeline_result, fitted_ridge):
        """Ridge model must produce channel contribution dict."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        assert isinstance(result, dict), "Expected dict from compute_channel_contributions"
        assert "contributions_train" in result

    def test_contributions_contains_known_channels(self, pipeline_result, fitted_ridge):
        """At least some standard channel names should appear in contributions."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        # Not all channels must be present if features are filtered, but at least one should be
        all_channel_names = set(CHANNEL_NAMES)
        found = set(result.get("contributions_train", {}).keys())
        assert len(found.intersection(all_channel_names)) > 0, (
            "No channel contributions found. CHANNEL_FEATURES may not match feature_names."
        )

    def test_contribution_lengths_match_data(self, pipeline_result, fitted_ridge):
        """Train contributions must have same length as training data."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]
        n_train = len(X_train_df)

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        for ch, vals in result.get("contributions_train", {}).items():
            assert len(vals) == n_train, (
                f"Channel '{ch}' train contribution has {len(vals)} values, "
                f"expected {n_train}."
            )

    def test_test_contribution_lengths_match(self, pipeline_result, fitted_ridge):
        """Test contributions must have same length as test data."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]
        n_test = len(X_test_df)

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        for ch, vals in result.get("contributions_test", {}).items():
            assert len(vals) == n_test, (
                f"Channel '{ch}' test contribution has {len(vals)} values, "
                f"expected {n_test}."
            )

    def test_no_contributions_for_tree_model(self, pipeline_result):
        """Tree models (no coef_) must return empty contribution dict."""
        # Use a simple mock: just remove coef_ from an object
        class MockTreeModel:
            feature_importances_ = np.array([1.0, 2.0])

        result = compute_channel_contributions(
            MockTreeModel(),
            pipeline_result["X_train"],
            pipeline_result["X_test"],
            pipeline_result["feature_names"],
            "mock_tree",
        )
        assert result == {}, "Tree model should return empty contributions"

    def test_channel_share_pct_sums_to_100(self, pipeline_result, fitted_ridge):
        """Channel share percentages should approximately sum to 100."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        shares = result.get("channel_share_of_total_media_pct", {})
        if shares:
            total = sum(shares.values())
            assert abs(total - 100.0) < 1.0, (
                f"Channel shares sum to {total:.1f}%, expected ~100%."
            )

    def test_contributions_finite_values(self, pipeline_result, fitted_ridge):
        """All contribution values must be finite (no NaN or Inf)."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        for ch, vals in result.get("contributions_train", {}).items():
            arr = np.array(vals)
            assert np.all(np.isfinite(arr)), (
                f"Non-finite values in train contributions for channel '{ch}'."
            )
        for ch, vals in result.get("contributions_test", {}).items():
            arr = np.array(vals)
            assert np.all(np.isfinite(arr)), (
                f"Non-finite values in test contributions for channel '{ch}'."
            )

    def test_limitations_key_present(self, pipeline_result, fitted_ridge):
        """contributions dict must include limitations list."""
        X_train_df = pipeline_result["X_train"]
        X_test_df = pipeline_result["X_test"]
        feature_names = pipeline_result["feature_names"]

        result = compute_channel_contributions(
            fitted_ridge, X_train_df, X_test_df, feature_names, "tuned_ridge"
        )
        assert "limitations" in result, "Expected 'limitations' key in contributions"
        assert isinstance(result["limitations"], list)
        assert len(result["limitations"]) > 0


# ===========================================================================
# 4. FEATURE IMPORTANCE
# ===========================================================================

class TestFeatureImportance:
    """Tests for extract_feature_importance."""

    def test_linear_model_uses_coefficients(self, fitted_ridge, pipeline_result):
        """For Ridge, importance_type should be 'coefficient'."""
        feature_names = pipeline_result["feature_names"]
        result = extract_feature_importance(fitted_ridge, feature_names, "ridge")
        assert len(result) > 0
        assert result[0]["importance_type"] == "coefficient"

    def test_importance_length_matches_features(self, fitted_ridge, pipeline_result):
        """Number of importance entries must equal number of features."""
        feature_names = pipeline_result["feature_names"]
        result = extract_feature_importance(fitted_ridge, feature_names, "ridge")
        assert len(result) == len(feature_names)

    def test_importance_sorted_by_abs_desc(self, fitted_ridge, pipeline_result):
        """Feature importances must be sorted by |importance| in descending order."""
        feature_names = pipeline_result["feature_names"]
        result = extract_feature_importance(fitted_ridge, feature_names, "ridge")
        abs_imps = [r["abs_importance"] for r in result]
        assert abs_imps == sorted(abs_imps, reverse=True), (
            "Feature importance is not sorted by abs_importance descending."
        )

    def test_importance_rank_starts_at_1(self, fitted_ridge, pipeline_result):
        """Ranks must start from 1."""
        feature_names = pipeline_result["feature_names"]
        result = extract_feature_importance(fitted_ridge, feature_names, "ridge")
        assert result[0]["rank"] == 1

    def test_importance_all_features_present(self, fitted_ridge, pipeline_result):
        """All feature names must appear in importance output."""
        feature_names = pipeline_result["feature_names"]
        result = extract_feature_importance(fitted_ridge, feature_names, "ridge")
        result_features = {r["feature"] for r in result}
        for feat in feature_names:
            assert feat in result_features, f"Feature '{feat}' missing from importance output"

    def test_empty_for_model_without_coef_or_importance(self, pipeline_result):
        """Model without coef_ or feature_importances_ should return []."""
        class NoImportanceModel:
            pass

        result = extract_feature_importance(
            NoImportanceModel(), ["feat_a", "feat_b"], "mock"
        )
        assert result == [], "Expected [] for model without importance attributes"

    def test_importance_model_field_correct(self, fitted_ridge, pipeline_result):
        """model field in importance entries must match the supplied model_name."""
        feature_names = pipeline_result["feature_names"]
        result = extract_feature_importance(fitted_ridge, feature_names, "test_model_name")
        assert all(r["model"] == "test_model_name" for r in result)


# ===========================================================================
# 5. MODEL SELECTION
# ===========================================================================

class TestModelSelection:
    """Tests for select_best_model."""

    def _make_result(self, name: str, test_rmse: float, test_mape: float = 5.0) -> dict:
        return {
            "name": name,
            "test_metrics": {"rmse": test_rmse, "mae": 0.5, "mape": test_mape, "wape": 5.0, "r2": 0.9},
            "train_metrics": {"rmse": 0.5, "mae": 0.3, "mape": 4.0, "wape": 4.0, "r2": 0.95},
            "cv_metrics": {"mean_rmse": 0.7, "std_rmse": 0.1, "mean_mape": 5.5, "n_folds": 5},
        }

    def test_selects_lowest_rmse_model(self):
        results = [
            self._make_result("model_a", test_rmse=1.5),
            self._make_result("model_b", test_rmse=0.8),
            self._make_result("model_c", test_rmse=1.2),
        ]
        best = select_best_model(results)
        assert best["name"] == "model_b", (
            f"Expected 'model_b' (RMSE=0.8), got '{best['name']}'"
        )

    def test_single_model_is_best(self):
        results = [self._make_result("only_model", test_rmse=2.0)]
        best = select_best_model(results)
        assert best["name"] == "only_model"

    def test_selection_by_rmse_not_mape(self):
        """Best model is chosen by RMSE, even if another has lower MAPE."""
        results = [
            self._make_result("low_rmse", test_rmse=0.5, test_mape=8.0),
            self._make_result("low_mape", test_rmse=1.0, test_mape=3.0),
        ]
        best = select_best_model(results)
        assert best["name"] == "low_rmse"

    def test_tied_rmse_returns_first(self):
        """If two models tie on RMSE, the first one in the list is returned."""
        results = [
            self._make_result("model_x", test_rmse=1.0),
            self._make_result("model_y", test_rmse=1.0),
        ]
        best = select_best_model(results)
        assert best["name"] == "model_x"


# ===========================================================================
# 6. INTEGRATION / SMOKE TESTS
# ===========================================================================

class TestTrainAndEvaluateIntegration:
    """
    Integration smoke tests for train_and_evaluate().
    These are slower (run the full pipeline + all models).
    """

    @pytest.fixture(scope="class")
    def training_result(self):
        """Run train_and_evaluate once for the class (most expensive fixture)."""
        from src.model import train_and_evaluate
        return train_and_evaluate(
            raw_data_path=RAW_DATA_PATH,
            feature_set=PRIMARY_FEATURE_SET,
            save=False,    # Don't write to disk during tests
            verbose=False,
        )

    def test_returns_dict(self, training_result):
        assert isinstance(training_result, dict)

    def test_has_required_keys(self, training_result):
        required = [
            "best_model_name", "best_model_object", "best_metrics",
            "all_results", "feature_names", "saved_paths",
        ]
        for k in required:
            assert k in training_result, f"Missing key in training result: {k}"

    def test_best_model_name_is_valid(self, training_result):
        valid_names = {"baseline_ridge", "tuned_ridge", "elasticnet", "gradient_boosting"}
        assert training_result["best_model_name"] in valid_names

    def test_all_results_is_list(self, training_result):
        assert isinstance(training_result["all_results"], list)
        assert len(training_result["all_results"]) >= 3, "Expected at least 3 models trained"

    def test_each_result_has_metrics(self, training_result):
        for r in training_result["all_results"]:
            assert "train_metrics" in r, f"Model {r.get('name')} missing train_metrics"
            assert "test_metrics" in r, f"Model {r.get('name')} missing test_metrics"
            assert "cv_metrics" in r, f"Model {r.get('name')} missing cv_metrics"

    def test_test_rmse_positive(self, training_result):
        for r in training_result["all_results"]:
            rmse = r["test_metrics"]["rmse"]
            assert rmse > 0, f"Model {r['name']} test RMSE is not positive: {rmse}"

    def test_test_r2_less_than_or_equal_one(self, training_result):
        """R2 must be <= 1.0; very negative values indicate poor models."""
        for r in training_result["all_results"]:
            r2 = r["test_metrics"]["r2"]
            assert r2 <= 1.0 + 1e-6, (
                f"Model {r['name']} test R2={r2} > 1.0 — something is wrong."
            )

    def test_best_model_object_is_fitted(self, training_result):
        """Best model object must have been fitted (has coef_ or feature_importances_)."""
        best = training_result["best_model_object"]
        assert hasattr(best, "coef_") or hasattr(best, "feature_importances_"), (
            "Best model object does not appear to be fitted (missing coef_ or feature_importances_)."
        )

    def test_feature_names_match_primary_set(self, training_result):
        """Feature names must be a subset of PRIMARY_FEATURE_SET."""
        returned = set(training_result["feature_names"])
        primary = set(PRIMARY_FEATURE_SET)
        unexpected = returned - primary
        assert not unexpected, (
            f"Unexpected feature names not in PRIMARY_FEATURE_SET: {unexpected}"
        )

    def test_best_model_has_lowest_test_rmse(self, training_result):
        """The named best model must actually have the lowest test RMSE."""
        best_name = training_result["best_model_name"]
        all_rmse = {r["name"]: r["test_metrics"]["rmse"] for r in training_result["all_results"]}
        best_rmse = all_rmse[best_name]
        for name, rmse in all_rmse.items():
            assert best_rmse <= rmse + 1e-8, (
                f"Model '{name}' has lower RMSE ({rmse:.4f}) than claimed best "
                f"'{best_name}' ({best_rmse:.4f})."
            )

    def test_cv_metrics_are_temporal(self, training_result):
        """CV metrics must have n_folds > 0 (confirming walk-forward CV ran)."""
        for r in training_result["all_results"]:
            n_folds = r["cv_metrics"].get("n_folds", 0)
            assert n_folds > 0, (
                f"Model {r['name']} has 0 CV folds — walk-forward CV may not have run."
            )

    def test_baseline_ridge_model_present(self, training_result):
        model_names = {r["name"] for r in training_result["all_results"]}
        assert "baseline_ridge" in model_names

    def test_tuned_ridge_model_present(self, training_result):
        model_names = {r["name"] for r in training_result["all_results"]}
        assert "tuned_ridge" in model_names

    def test_elasticnet_model_present(self, training_result):
        model_names = {r["name"] for r in training_result["all_results"]}
        assert "elasticnet" in model_names

    def test_tuned_ridge_has_alpha_in_hyperparams(self, training_result):
        tuned = next(
            (r for r in training_result["all_results"] if r["name"] == "tuned_ridge"),
            None,
        )
        assert tuned is not None
        assert "alpha" in tuned.get("hyperparameters", {}), (
            "tuned_ridge must report its alpha in hyperparameters."
        )

    def test_tuned_ridge_alpha_in_search_grid(self, training_result):
        """Tuned Ridge alpha must come from the predefined search grid."""
        tuned = next(
            (r for r in training_result["all_results"] if r["name"] == "tuned_ridge"),
            None,
        )
        if tuned is not None:
            alpha = tuned["hyperparameters"].get("alpha")
            assert alpha in RIDGE_ALPHA_GRID, (
                f"Tuned Ridge alpha={alpha} not in search grid {RIDGE_ALPHA_GRID}."
            )

    def test_channel_contributions_present_for_linear_models(self, training_result):
        """Linear models must have channel contributions (non-empty)."""
        linear_models = {"baseline_ridge", "tuned_ridge", "elasticnet"}
        for r in training_result["all_results"]:
            if r["name"] in linear_models:
                contribs = r.get("contributions", {})
                assert contribs, (
                    f"Linear model '{r['name']}' is missing channel contributions."
                )
                assert "contributions_train" in contribs, (
                    f"'{r['name']}' contributions_train missing."
                )
