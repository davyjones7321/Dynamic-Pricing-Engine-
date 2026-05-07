from __future__ import annotations

from collections import deque
from pathlib import Path
from time import time

from fastapi import FastAPI, HTTPException

from .model import load_artifact, recommend_price
from .schemas import BatchPricingRequest, ProductPricingRequest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "pricing_model.joblib"

app = FastAPI(title="Dynamic Pricing API", version="1.0.0")
_artifact: dict | None = None
_history: dict[str, deque] = {}


def get_artifact() -> dict:
    global _artifact
    if _artifact is None:
        if not ARTIFACT_PATH.exists():
            raise HTTPException(status_code=503, detail="Model artifact missing. Run python -m src.dynamic_pricing.train first.")
        _artifact = load_artifact(ARTIFACT_PATH)
    return _artifact


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_ready": str(ARTIFACT_PATH.exists()).lower()}


@app.post("/recommend-price")
def recommend(request: ProductPricingRequest) -> dict:
    result = recommend_price(get_artifact(), request.model_dump())
    category = request.category
    bucket = _history.setdefault(category, deque(maxlen=50))
    bucket.append({"timestamp": int(time()), **result})
    return result


@app.post("/batch-recommend")
def batch_recommend(batch: BatchPricingRequest) -> list[dict]:
    artifact = get_artifact()
    return [recommend_price(artifact, product.model_dump()) for product in batch.products]


@app.get("/price-history/{category}")
def price_history(category: str) -> list[dict]:
    return list(_history.get(category, []))
