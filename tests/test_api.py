"""Integration tests for FastAPI backend endpoints using TestClient."""

import unittest
from fastapi.testclient import TestClient

from backend.main import app


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["hourly_model_loaded"])
        self.assertTrue(body["daily_model_loaded"])

    def test_model_info_endpoint(self) -> None:
        resp = self.client.get("/model-info")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("hourly", body)
        self.assertIn("daily", body)
        self.assertIn("metrics", body["hourly"]["metadata"])
        self.assertIn("metrics", body["daily"]["metadata"])

    def test_predict_hourly_endpoint(self) -> None:
        payload = {
            "dteday": "2012-10-15",
            "hr": 8,
            "weathersit": 1,
            "temp_celsius": 20.0,
            "humidity_pct": 55.0,
            "windspeed_kmh": 12.0,
        }
        resp = self.client.post("/predict/hourly", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["granularity"], "hourly")
        self.assertGreaterEqual(body["predicted_count"], 0)

    def test_predict_hourly_curve_endpoint(self) -> None:
        payload = {
            "dteday": "2012-10-15",
            "weathersit": 1,
            "temp_celsius": 22.0,
            "humidity_pct": 50.0,
            "windspeed_kmh": 10.0,
        }
        resp = self.client.post("/predict/hourly/curve", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["curve"]), 24)
        self.assertGreater(body["total_predicted_24h"], 0)

    def test_predict_daily_endpoint(self) -> None:
        payload = {
            "dteday": "2012-10-15",
            "weathersit": 1,
            "temp_celsius": 20.0,
            "humidity_pct": 55.0,
            "windspeed_kmh": 12.0,
        }
        resp = self.client.post("/predict/daily", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["granularity"], "daily")
        self.assertGreaterEqual(body["predicted_count"], 0)

    def test_invalid_hour_returns_422(self) -> None:
        payload = {
            "dteday": "2012-10-15",
            "hr": 25,
            "weathersit": 1,
            "temp_celsius": 20.0,
            "humidity_pct": 55.0,
            "windspeed_kmh": 12.0,
        }
        resp = self.client.post("/predict/hourly", json=payload)
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
