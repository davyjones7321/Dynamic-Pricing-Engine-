# Model Card: Dynamic Pricing Engine

## Intended Use

This model recommends e-commerce product prices for local demos and business analysis. It should support pricing teams, not autonomously change production prices without policy approval and monitoring.

## Data

The data generator simulates SKU pricing conditions:

- product category
- base cost and current price
- inventory level
- competitor price
- demand index
- seasonality index
- customer segment
- page views
- conversion rate
- flash-sale signal

## Models

- Demand model: XGBoost regressor for expected units sold.
- Price model: Random Forest regressor for an optimized target price learned from simulated business logic.

## Pricing Policy

Recommendations are constrained by:

- minimum margin over cost
- maximum price movement per update
- competitor price blending
- inventory and flash-sale multipliers

## Metrics

Training records MAE, RMSE, simulated revenue uplift, average recommendation latency, and feature importance.

## Limitations

Synthetic demand does not capture real customer behavior. Production pricing needs approved business constraints, live experiments, fairness review, marketplace rules, and rollback controls.
