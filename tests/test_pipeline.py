from pathlib import Path
import sys

import joblib
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dynamic_pricing import api
from src.dynamic_pricing.data import generate_pricing_data
from src.dynamic_pricing.model import recommend_price, train_model


def test_data_generation():
    data = generate_pricing_data(n_rows=500, random_state=7)
    assert data.shape == (500, 13)
    assert {"optimal_price", "expected_units", "current_price"}.issubset(data.columns)
    assert (data["optimal_price"] > 0).all()
    assert (data["current_price"] > 0).all()


def test_training_and_recommendation(tmp_path):
    data = generate_pricing_data(n_rows=500, random_state=11)
    result = train_model(data, tmp_path / "pricing_model.joblib", tuning_trials=8)
    assert Path(result.artifact_path).exists()
    assert result.metrics["price_mae"] < 50
    assert result.metrics["simulated_revenue_uplift_percent"] > 0

    artifact = joblib.load(result.artifact_path)
    sample = data.drop(columns=["expected_units", "optimal_price"]).iloc[0].to_dict()
    rec = recommend_price(artifact, sample)
    assert rec["recommended_price"] >= sample["base_cost"] * 1.12
    assert rec["recommended_price"] <= sample["current_price"] * 1.25
    assert len(rec["reasons"]) == 4


def test_guardrails(tmp_path):
    data = generate_pricing_data(n_rows=500, random_state=18)
    result = train_model(data, tmp_path / "pricing_model.joblib", tuning_trials=8)
    artifact = joblib.load(result.artifact_path)
    product = data.drop(columns=["expected_units", "optimal_price"]).iloc[0].to_dict()
    rec = recommend_price(artifact, product)
    assert rec["recommended_price"] >= product["base_cost"] * 1.12
    assert rec["recommended_price"] <= product["current_price"] * 1.25


def test_api_recommend_with_injected_artifact(tmp_path):
    data = generate_pricing_data(n_rows=500, random_state=21)
    result = train_model(data, tmp_path / "pricing_model.joblib", tuning_trials=8)
    api._artifact = joblib.load(result.artifact_path)
    api._history.clear()
    client = TestClient(api.app)
    response = client.post(
        "/recommend-price",
        json={
            "category": "electronics",
            "customer_segment": "standard",
            "base_cost": 220,
            "current_price": 340,
            "competitor_price": 318,
            "inventory_level": 72,
            "demand_index": 1.45,
            "seasonality_index": 1.2,
            "page_views": 1450,
            "conversion_rate": 0.062,
            "flash_sale": 1,
        },
    )
    assert response.status_code == 200
    assert response.json()["recommended_price"] > 0
    history = client.get("/price-history/electronics")
    assert history.status_code == 200
    assert len(history.json()) == 1


def test_batch_recommend_with_injected_artifact(tmp_path):
    data = generate_pricing_data(n_rows=500, random_state=28)
    result = train_model(data, tmp_path / "pricing_model.joblib", tuning_trials=8)
    api._artifact = joblib.load(result.artifact_path)
    client = TestClient(api.app)
    rows = data.drop(columns=["expected_units", "optimal_price"]).head(3).to_dict(orient="records")
    response = client.post("/batch-recommend", json={"products": rows})
    assert response.status_code == 200
    assert len(response.json()) == 3
