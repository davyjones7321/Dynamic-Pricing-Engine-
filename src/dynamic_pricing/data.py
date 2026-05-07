from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


CATEGORIES = ["electronics", "fashion", "grocery", "home", "beauty", "sports"]
SEGMENTS = ["budget", "standard", "premium"]


def generate_pricing_data(n_rows: int = 9000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    category = rng.choice(CATEGORIES, n_rows, p=[0.18, 0.20, 0.18, 0.16, 0.14, 0.14])
    customer_segment = rng.choice(SEGMENTS, n_rows, p=[0.38, 0.44, 0.18])
    base_cost = rng.uniform(20, 900, n_rows)
    category_markup = np.select(
        [category == "electronics", category == "fashion", category == "grocery", category == "home", category == "beauty"],
        [1.22, 1.55, 1.18, 1.38, 1.48],
        default=1.35,
    )
    current_price = base_cost * category_markup * rng.normal(1.0, 0.08, n_rows)
    competitor_price = current_price * rng.normal(0.99, 0.11, n_rows)
    inventory_level = rng.integers(5, 700, n_rows)
    demand_index = np.clip(rng.normal(1.0, 0.28, n_rows), 0.25, 2.2)
    seasonality_index = np.clip(rng.normal(1.0, 0.18, n_rows), 0.55, 1.65)
    page_views = rng.poisson(650 * demand_index * seasonality_index).clip(10, 6000)
    conversion_rate = np.clip(
        0.035
        + 0.025 * (competitor_price > current_price)
        + 0.014 * (customer_segment == "premium")
        - 0.011 * (customer_segment == "budget")
        + rng.normal(0, 0.009, n_rows),
        0.004,
        0.18,
    )
    flash_sale = ((page_views > np.quantile(page_views, 0.86)) & (inventory_level < 180)).astype(int)
    price_gap = (current_price - competitor_price) / np.maximum(competitor_price, 1)
    expected_units = np.maximum(
        1,
        page_views
        * conversion_rate
        * demand_index
        * seasonality_index
        * (1 - 0.8 * price_gap)
        * (1 + 0.22 * flash_sale)
        * rng.normal(1.0, 0.10, n_rows),
    )
    optimal_price = current_price.copy()
    optimal_price *= 1 + 0.10 * demand_index
    optimal_price *= 1 - 0.00045 * np.maximum(inventory_level - 300, 0)
    optimal_price *= 1 + 0.12 * flash_sale
    optimal_price = 0.68 * optimal_price + 0.32 * competitor_price
    optimal_price = np.maximum(optimal_price, base_cost * 1.12)
    optimal_price = np.clip(optimal_price, current_price * 0.75, current_price * 1.30)

    return pd.DataFrame(
        {
            "category": category,
            "customer_segment": customer_segment,
            "base_cost": base_cost.round(2),
            "current_price": current_price.round(2),
            "competitor_price": competitor_price.round(2),
            "inventory_level": inventory_level,
            "demand_index": demand_index.round(3),
            "seasonality_index": seasonality_index.round(3),
            "page_views": page_views,
            "conversion_rate": conversion_rate.round(4),
            "flash_sale": flash_sale,
            "expected_units": expected_units.round(2),
            "optimal_price": optimal_price.round(2),
        }
    )


def save_sample_dataset(path: Path, n_rows: int = 2500) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = generate_pricing_data(n_rows=n_rows)
    data.to_csv(path, index=False)
    return path
