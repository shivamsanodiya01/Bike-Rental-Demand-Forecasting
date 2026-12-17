"""Unit and integration tests for Phase 1: data loading, chronological split, and feature preprocessing."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.config import DEFAULT_SPLIT_DATE, LEAKAGE_COLUMNS, TARGET_COLUMN
from src.data_loader import chronological_split, load_dataset
from src.features import BikeFeatureEngineer
from src.preprocessing import (
    build_preprocessing_pipeline,
    load_preprocessor,
    save_preprocessor,
)


class TestPhase1Pipeline(unittest.TestCase):
    def test_load_datasets_read_only_integrity(self) -> None:
        hour_df = load_dataset("hourly")
        day_df = load_dataset("daily")

        self.assertEqual(len(hour_df), 17379)
        self.assertEqual(len(day_df), 731)
        self.assertFalse(hour_df.isnull().any().any())
        self.assertFalse(day_df.isnull().any().any())

    def test_chronological_split_has_no_temporal_or_target_leakage(self) -> None:
        for granularity in ("hourly", "daily"):
            df = load_dataset(granularity)
            split = chronological_split(df, granularity=granularity, split_date=DEFAULT_SPLIT_DATE)

            self.assertLess(
                pd.to_datetime(split.train_dates).max(),
                pd.to_datetime(split.test_dates).min(),
            )
            self.assertEqual(len(split.X_train) + len(split.X_test), len(df))

            for forbidden in (*LEAKAGE_COLUMNS, TARGET_COLUMN, "instant"):
                self.assertNotIn(forbidden, split.X_train.columns)
                self.assertNotIn(forbidden, split.X_test.columns)

    def test_feature_engineer_imputes_from_train_only_and_bounds_cyclical(self) -> None:
        hour_df = load_dataset("hourly")
        split = chronological_split(hour_df, granularity="hourly")

        fe = BikeFeatureEngineer(granularity="hourly")
        X_train_eng = fe.fit_transform(split.X_train)
        X_test_eng = fe.transform(split.X_test)

        self.assertGreater(fe.hum_median_, 0.0)
        self.assertGreater(fe.windspeed_median_, 0.0)
        self.assertTrue((X_train_eng["hum"] > 0).all())
        self.assertTrue((X_test_eng["hum"] > 0).all())
        self.assertTrue((X_train_eng["windspeed"] > 0).all())
        self.assertTrue((X_test_eng["windspeed"] > 0).all())
        self.assertNotIn("atemp", X_train_eng.columns)
        self.assertNotIn("dteday", X_train_eng.columns)

        for col in ("hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "weekday_sin", "weekday_cos"):
            self.assertTrue((X_train_eng[col].between(-1.0 - 1e-9, 1.0 + 1e-9)).all())

    def test_feature_engineer_supports_single_row_inference_without_dteday(self) -> None:
        hour_df = load_dataset("hourly")
        split = chronological_split(hour_df, granularity="hourly")

        pipeline = build_preprocessing_pipeline("hourly")
        pipeline.fit(split.X_train)

        sample = split.X_test.iloc[[0]].drop(columns=["dteday"]).copy()
        transformed = pipeline.transform(sample)
        self.assertEqual(transformed.shape[0], 1)
        self.assertTrue(np.isfinite(transformed).all())

    def test_missing_required_column_raises_value_error(self) -> None:
        day_df = load_dataset("daily")
        split = chronological_split(day_df, granularity="daily")
        fe = BikeFeatureEngineer(granularity="daily").fit(split.X_train)

        bad_df = split.X_test.drop(columns=["temp"])
        with self.assertRaises(ValueError):
            fe.transform(bad_df)

    def test_preprocessing_pipeline_shape_finiteness_and_joblib_roundtrip(self) -> None:
        for granularity in ("hourly", "daily"):
            df = load_dataset(granularity)
            split = chronological_split(df, granularity=granularity)

            pipeline = build_preprocessing_pipeline(granularity=granularity)
            X_train_mat = pipeline.fit_transform(split.X_train)
            X_test_mat = pipeline.transform(split.X_test)

            self.assertEqual(X_train_mat.shape[0], len(split.X_train))
            self.assertEqual(X_test_mat.shape[0], len(split.X_test))
            self.assertEqual(X_train_mat.shape[1], X_test_mat.shape[1])
            self.assertTrue(np.isfinite(X_train_mat).all())
            self.assertTrue(np.isfinite(X_test_mat).all())

            with tempfile.TemporaryDirectory() as tmpdir:
                saved_path = save_preprocessor(pipeline, Path(tmpdir) / f"{granularity}.joblib")
                reloaded = load_preprocessor(saved_path)
                X_test_reloaded = reloaded.transform(split.X_test)
                np.testing.assert_allclose(X_test_mat, X_test_reloaded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
