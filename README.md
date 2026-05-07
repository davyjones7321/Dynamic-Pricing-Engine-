# Dynamic Pricing Engine for E-commerce

This project implements a local dynamic pricing engine for an e-commerce marketplace. It generates retail pricing data, trains demand and optimal-price models, applies price guardrails, exposes recommendations through FastAPI, and provides a Streamlit dashboard for business users.

## Business Problem

Static pricing cannot react to demand, inventory, competitor moves, seasonality, or flash-sale pressure. The goal is to recommend prices that protect margin, reduce stockout risk, and react quickly to market changes.

## What Is Implemented

- Synthetic e-commerce data generator with product category, demand, inventory, competitor prices, seasonality, customer segment, and flash-sale flags.
- Optuna-tuned XGBoost demand model.
- Random Forest optimal-price model.
- Revenue simulation and guardrail-based price recommendations.
- Competitor price blending.
- SHAP-based per-request pricing reasons.
- FastAPI `/recommend-price`, `/batch-recommend`, and `/price-history/{category}` endpoints.
- Streamlit pricing console with sidebar views, feature importance, and revenue comparison.
- Tests for data generation, training, pricing rules, and API behavior.

## Architecture

```text
Product Context -> FastAPI /recommend-price -> RF Price Model + XGB Demand Model -> Price Guardrails -> Blended Recommendation
                                                                                                         |
Streamlit Dashboard <------------------------------------------------------------------------------------+
```

## Project Structure

```text
Dynamic Pricing/
  README.md
  requirements.txt
  docs/model_card.md
  src/dynamic_pricing/
    api.py
    dashboard.py
    data.py
    model.py
    schemas.py
    train.py
  tests/test_pipeline.py
```

## Environment

Use the Conda environment named `env`:

```powershell
conda activate env
pip install -r "D:\intership-projects\Dynamic Pricing\requirements.txt"
```

## Train

```powershell
cd "D:\intership-projects\Dynamic Pricing"
python -m src.dynamic_pricing.train
```

Training creates:

- `artifacts/pricing_model.joblib`
- `artifacts/sample_pricing_data.csv`
- `artifacts/training_report.md`

## API

```powershell
cd "D:\intership-projects\Dynamic Pricing"
uvicorn src.dynamic_pricing.api:app --reload --port 8002
```

Open API docs at `http://127.0.0.1:8002/docs`.

Endpoints:

- `GET /health`
- `POST /recommend-price`
- `POST /batch-recommend`
- `GET /price-history/{category}`

## Sample Output

```json
{
  "recommended_price": 363.41,
  "raw_model_price": 352.86,
  "predicted_units": 112.73,
  "expected_revenue": 40968.1,
  "current_revenue_estimate": 38328.2,
  "revenue_delta_percent": 6.89,
  "reasons": [
    "demand_index pushed price UP (+12.40)",
    "competitor_price pushed price DOWN (-7.62)",
    "inventory_level pushed price DOWN (-5.33)",
    "flash_sale pushed price UP (+4.11)"
  ]
}
```

## Dashboard

```powershell
cd "D:\intership-projects\Dynamic Pricing"
streamlit run src/dynamic_pricing/dashboard.py
```

## Test

```powershell
cd "D:\intership-projects\Dynamic Pricing"
pytest
```

## Docker

```powershell
cd "D:\intership-projects\Dynamic Pricing"
docker-compose up --build
```

## Human Interpretation Needed

No third-party competitor API key is required for the local build. Human input is needed only if you want real competitor data, because API credentials, scraping legality, price policy, and business guardrails must be approved.

## Production Extensions

The PDF mentions Kafka, Redis, AWS, and CloudWatch. This implementation keeps those as documented next steps because they require external services. Locally, the API still provides sub-second recommendations from saved artifacts.
