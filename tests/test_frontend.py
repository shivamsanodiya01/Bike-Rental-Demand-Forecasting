"""End-to-end tests for Streamlit dashboard pages, filters, exports, and live FastAPI integration."""

import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
import requests
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "frontend" / "app.py"


class TestStreamlitDashboardIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port = 8019
        cls.api_url = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(cls.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ready = False
        for _ in range(30):
            try:
                r = requests.get(f"{cls.api_url}/health", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except requests.RequestException:
                time.sleep(0.5)
        if not ready:
            cls.proc.terminate()
            raise RuntimeError("Failed to start temporary FastAPI server for frontend tests.")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.proc.terminate()
        cls.proc.wait(timeout=5)

    def test_all_pages_filters_predictions_and_exports(self) -> None:
        os.environ["BIKE_API_URL"] = self.api_url
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()
        self.assertFalse(at.exception)

        # Ensure sidebar API URL points to test FastAPI server
        at.sidebar.text_input[0].set_value(self.api_url).run()
        self.assertTrue(any("FastAPI Connected" in s.value for s in at.sidebar.success))

        # 1. Overview KPI metrics
        self.assertGreaterEqual(len(at.metric), 4)

        # 2. Data Explorer + filters + CSV export button
        at.sidebar.radio[0].set_value("Data Explorer").run()
        self.assertFalse(at.exception)
        at.radio[0].set_value("Daily (day.csv)").run()
        self.assertFalse(at.exception)
        at.multiselect[0].set_value([1, 2]).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "365")
        self.assertTrue(any("Export Filtered Data (CSV)" in b.label for b in at.download_button))

        # 3. Demand & Weather Trends
        at.sidebar.radio[0].set_value("Demand & Weather Trends").run()
        self.assertFalse(at.exception)

        # 4. Demand Prediction (submit both Hourly + 24h Curve and Daily forms + verify CSV exports)
        at.sidebar.radio[0].set_value("Demand Prediction").run()
        self.assertFalse(at.exception)

        hourly_btn = next(b for b in at.button if b.label == "Predict Hourly Demand")
        hourly_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 3)
        self.assertTrue(any("Export 24-Hour Forecast (CSV)" in b.label for b in at.download_button))

        daily_btn = next(b for b in at.button if b.label == "Predict Daily Demand")
        daily_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 6)
        self.assertTrue(any("Export Daily Prediction (CSV)" in b.label for b in at.download_button))

        # 5. Model Comparison & Diagnostics + export buttons
        at.sidebar.radio[0].set_value("Model Comparison & Diagnostics").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Export Hourly Comparison (CSV)" in b.label for b in at.download_button))
        self.assertTrue(any("Export Hourly Test Predictions (CSV)" in b.label for b in at.download_button))
        at.radio[0].set_value("Daily Model (Secondary)").run()
        self.assertFalse(at.exception)

        # 6. Feature Importance + export buttons
        at.sidebar.radio[0].set_value("Feature Importance").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Export Hourly Feature Importances (CSV)" in b.label for b in at.download_button))
        self.assertTrue(any("Export Daily Feature Importances (CSV)" in b.label for b in at.download_button))

        # 7. Project Information
        at.sidebar.radio[0].set_value("Project Information").run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main(verbosity=2)
