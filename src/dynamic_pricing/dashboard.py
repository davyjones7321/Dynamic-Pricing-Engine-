from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.dynamic_pricing.model import load_artifact, recommend_price


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "pricing_model.joblib"

st.set_page_config(page_title="Dynamic Pricing Console", layout="wide")
st.title("Dynamic Pricing Engine")

if not ARTIFACT_PATH.exists():
    st.error("Model artifact missing. Run `python -m src.dynamic_pricing.train` first.")
    st.stop()

artifact = load_artifact(ARTIFACT_PATH)
metrics = artifact["metrics"]
view = st.sidebar.radio("View", ["Price Recommender", "Feature Importance", "Revenue Comparison"])

if view == "Price Recommender":
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Product Context")
        product = {
            "category": st.selectbox("Category", ["electronics", "fashion", "grocery", "home", "beauty", "sports"]),
            "customer_segment": st.selectbox("Customer segment", ["budget", "standard", "premium"], index=1),
            "base_cost": st.number_input("Base cost", min_value=1.0, value=220.0),
            "current_price": st.number_input("Current price", min_value=1.0, value=340.0),
            "competitor_price": st.number_input("Competitor price", min_value=1.0, value=318.0),
            "inventory_level": st.number_input("Inventory level", min_value=0, value=72),
            "demand_index": st.slider("Demand index", 0.1, 2.5, 1.45),
            "seasonality_index": st.slider("Seasonality index", 0.1, 2.0, 1.20),
            "page_views": st.number_input("Page views", min_value=0, value=1450),
            "conversion_rate": st.slider("Conversion rate", 0.0, 0.25, 0.062),
            "flash_sale": 1 if st.checkbox("Flash sale detected", value=True) else 0,
        }

    with right:
        st.subheader("Training Metrics")
        st.metric("Price MAE", f"{metrics['price_mae']:.2f}")
        st.metric("Revenue uplift", f"{metrics['simulated_revenue_uplift_percent']:.1f}%")
        st.metric("Latency", f"{metrics['latency_ms_per_recommendation']:.2f} ms")

    if st.button("Recommend price", type="primary"):
        result = recommend_price(artifact, product)
        st.subheader(f"Recommended price: {result['recommended_price']:.2f}")
        metric_cols = st.columns(3)
        metric_cols[0].metric("Predicted units", f"{result['predicted_units']:.2f}")
        metric_cols[1].metric("Expected revenue", f"{result['expected_revenue']:.2f}")
        metric_cols[2].metric("Revenue delta", f"{result['revenue_delta_percent']:.2f}%")
        st.write(f"Raw model price: `{result['raw_model_price']:.2f}`")
        st.write("Top pricing drivers")
        for reason in result["reasons"]:
            st.write(f"- {reason}")

elif view == "Feature Importance":
    st.subheader("Feature Importance")
    st.bar_chart(artifact.get("feature_importance", {}), horizontal=True)
    st.write(f"Best demand params: `{artifact.get('best_demand_params', {})}`")

else:
    st.subheader("Revenue Comparison")
    sample_product = {
        "category": "electronics",
        "customer_segment": "standard",
        "base_cost": 220.0,
        "current_price": 340.0,
        "competitor_price": 318.0,
        "inventory_level": 72,
        "demand_index": 1.45,
        "seasonality_index": 1.20,
        "page_views": 1450,
        "conversion_rate": 0.062,
        "flash_sale": 1,
    }
    result = recommend_price(artifact, sample_product)
    revenue_df = __import__("pandas").DataFrame(
        {
            "metric": ["current_revenue_estimate", "expected_revenue"],
            "value": [result["current_revenue_estimate"], result["expected_revenue"]],
        }
    ).set_index("metric")
    st.bar_chart(revenue_df)
    st.write(f"Sample uplift: `{result['revenue_delta_percent']:.2f}%`")
