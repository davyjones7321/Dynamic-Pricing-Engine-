# Implementation Log

## Source Brief

Project 2 from `DOC-20260417-WA0017^.pdf`: Dynamic Pricing Engine for E-commerce Website.

## Implemented Scope

- Generated synthetic e-commerce pricing data.
- Built an XGBoost demand model.
- Built a Random Forest optimal-price model.
- Added competitor blending, inventory adjustments, flash-sale adjustment, margin floor, and max-movement guardrails.
- Saved reusable model artifacts with metrics and feature importance.
- Built a FastAPI pricing recommendation service.
- Built a Streamlit business dashboard.
- Added pytest coverage for data, model training, pricing rules, and API behavior.

## Environment

- Conda environment: `env`
- Python path used for verification: `C:\Users\DavyJ\miniconda3\envs\env\python.exe`

## Training Command

```powershell
cd "D:\intership-projects\Dynamic Pricing"
C:\Users\DavyJ\miniconda3\envs\env\python.exe -m src.dynamic_pricing.train
```

## Latest Training Metrics

- price_mae: 8.9441
- price_rmse: 14.9265
- demand_mae: 3.3298
- simulated_revenue_uplift_percent: 3.8166
- latency_ms_per_recommendation: 0.9423

## Test Command

```powershell
cd "D:\intership-projects\Dynamic Pricing"
C:\Users\DavyJ\miniconda3\envs\env\python.exe -m pytest
```

## Test Result

`3 passed`

## Human or External Work Needed

- Real competitor prices require approved APIs or legally permitted data collection.
- Pricing policy, maximum daily movement, discount rules, and margin constraints should be approved by a business owner.
- Kafka, Redis, AWS, and CloudWatch require external service setup.
