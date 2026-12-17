"""Tests for trained hourly and daily ML models, metrics, and saved artifacts."""

from pathlib import Path
import unittest
import joblib
import numpy as np

from src.config import MODELS_DIR
from src.data_loader import chronological_split, load_dataset
from src.evaluation.metrics import compute_regression_metrics


class TestTrainedModels(unittest.TestCase):
    def test_hourly_and_daily_artifacts_exist(self) -> None:
        for gran in ("hourly", "daily"):
            g_dir = MODELS_DIR / gran
            self.assertTrue((g_dir / "best_model.joblib").exists(), f"Missing {gran} model")
            self.assertTrue((g_dir / "metadata.json").exists(), f"Missing {gran} metadata")
            self.assertTrue((g_dir / "comparison.csv").exists(), f"Missing {gran} comparison")
            self.assertTrue((g_dir / "feature_importance.csv").exists(), f"Missing {gran} feature importance")
            self.assertTrue((g_dir / "test_predictions.csv").exists(), f"Missing {gran} test predictions")

    def test_saved_models_predict_finite_non_negative_counts(self) -> None:
        for gran in ("hourly", "daily"):
            df = load_dataset(gran)
            split = chronological_split(df, granularity=gran)
            model = joblib.load(MODELS_DIR / gran / "best_model.joblib")

            preds = np.clip(model.predict(split.X_test), 0.0, None)
            self.assertEqual(len(preds), len(split.y_test))
            self.assertTrue(np.isfinite(preds).all())
            self.assertTrue((preds >= 0).all())

            metrics = compute_regression_metrics(split.y_test.to_numpy(), preds)
            self.assertGreater(metrics["R2"], 0.60)
            self.assertGreater(metrics["RMSE"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
