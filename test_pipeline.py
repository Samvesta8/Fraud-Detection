"""
test_pipeline.py
----------------
Unit and integration tests for the fraud detection pipeline.
Run with:  pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from train_model import engineer_features


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal synthetic transaction dataframe (no actual card data)."""
    np.random.seed(0)
    n = 100
    data = {f"V{i}": np.random.randn(n) for i in range(1, 29)}
    data["Time"]   = np.random.uniform(0, 172800, n)   # 2 days of seconds
    data["Amount"] = np.abs(np.random.randn(n)) * 100
    data["Class"]  = np.random.choice([0, 1], size=n, p=[0.98, 0.02])
    return pd.DataFrame(data)


# ── Feature Engineering Tests ─────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_output_shape(self, sample_df):
        """Engineer features should add 4 columns and remove 2."""
        original_cols = sample_df.shape[1]
        result = engineer_features(sample_df)
        # +4 new features, -2 (Amount, Time) = net +2
        assert result.shape[1] == original_cols + 2

    def test_original_df_unchanged(self, sample_df):
        """Function must not mutate the input dataframe."""
        original = sample_df.copy()
        engineer_features(sample_df)
        pd.testing.assert_frame_equal(sample_df, original)

    def test_no_nulls_after_engineering(self, sample_df):
        result = engineer_features(sample_df)
        assert result.isnull().sum().sum() == 0

    def test_amount_log_non_negative(self, sample_df):
        result = engineer_features(sample_df)
        assert (result["Amount_log"] >= 0).all()

    def test_cyclical_features_bounded(self, sample_df):
        result = engineer_features(sample_df)
        assert result["hour_sin"].between(-1, 1).all()
        assert result["hour_cos"].between(-1, 1).all()

    def test_time_and_amount_removed(self, sample_df):
        result = engineer_features(sample_df)
        assert "Time"   not in result.columns
        assert "Amount" not in result.columns

    def test_new_features_present(self, sample_df):
        result = engineer_features(sample_df)
        for col in ["Amount_log", "hour_sin", "hour_cos", "amount_x_hour"]:
            assert col in result.columns, f"Missing feature: {col}"


# ── Data Integrity Tests ───────────────────────────────────────────────────────

class TestDataIntegrity:

    def test_class_is_binary(self, sample_df):
        assert set(sample_df["Class"].unique()).issubset({0, 1})

    def test_amount_non_negative(self, sample_df):
        assert (sample_df["Amount"] >= 0).all()

    def test_no_duplicate_rows(self, sample_df):
        assert sample_df.duplicated().sum() == 0


# ── Edge Cases ─────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_zero_amount(self):
        """Transactions with Amount=0 should not crash engineer_features."""
        row = {f"V{i}": 0.0 for i in range(1, 29)}
        row.update({"Time": 0.0, "Amount": 0.0, "Class": 0})
        df  = pd.DataFrame([row])
        result = engineer_features(df)
        assert result["Amount_log"].iloc[0] == pytest.approx(0.0)

    def test_large_amount(self):
        """Very large amounts should not produce inf values."""
        row = {f"V{i}": 0.0 for i in range(1, 29)}
        row.update({"Time": 3600.0, "Amount": 1_000_000.0, "Class": 0})
        df  = pd.DataFrame([row])
        result = engineer_features(df)
        assert np.isfinite(result["Amount_log"].iloc[0])

    def test_midnight_transaction(self):
        """Time=0 should produce valid cyclical values."""
        row = {f"V{i}": 0.0 for i in range(1, 29)}
        row.update({"Time": 0.0, "Amount": 50.0, "Class": 0})
        df  = pd.DataFrame([row])
        result = engineer_features(df)
        assert result["hour_sin"].iloc[0] == pytest.approx(0.0, abs=1e-9)
        assert result["hour_cos"].iloc[0] == pytest.approx(1.0, abs=1e-9)
