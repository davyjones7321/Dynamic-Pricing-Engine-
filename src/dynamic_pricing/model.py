from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


NUMERIC_FEATURES = [
    "base_cost",
    "current_price",
    "competitor_price",
    "inventory_level",
    "demand_index",
    "seasonality_index",
    "page_views",
    "conversion_rate",
    "flash_sale",
]
CATEGORICAL_FEATURES = ["category", "customer_segment"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class TrainingResult:
    artifact_path: Path
    metrics: dict[str, float]


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_price_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=180,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=2,
                ),
            ),
        ]
    )


def build_demand_pipeline(best_params: dict[str, float] | None = None) -> Pipeline:
    params = {
        "n_estimators": 170,
        "max_depth": 4,
        "learning_rate": 0.06,
        "subsample": 0.9,
    }
    if best_params:
        params.update(best_params)
    return Pipeline(
        [
            ("preprocessor", _preprocessor()),
            (
                "model",
                XGBRegressor(
                    n_estimators=int(params["n_estimators"]),
                    max_depth=int(params["max_depth"]),
                    learning_rate=float(params["learning_rate"]),
                    subsample=float(params["subsample"]),
                    colsample_bytree=0.9,
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=2,
                ),
            ),
        ]
    )


def tune_demand_model(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 60) -> dict[str, float]:
    X_fit, X_valid, y_fit, y_valid = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        pipeline = build_demand_pipeline(best_params=params)
        pipeline.fit(X_fit, y_fit)
        predictions = pipeline.predict(X_valid)
        return float(mean_absolute_error(y_valid, predictions))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def _feature_importance(pipeline: Pipeline) -> dict[str, float]:
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    pairs = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
    return {name.replace("numeric__", "").replace("categorical__", ""): float(value) for name, value in pairs[:12]}


def recommend_price(artifact: dict, product: dict) -> dict:
    row = pd.DataFrame([product])[FEATURES]
    raw_price = float(artifact["price_model"].predict(row)[0])
    predicted_units = float(artifact["demand_model"].predict(row)[0])
    current_price = float(product["current_price"])
    base_cost = float(product["base_cost"])
    competitor_price = float(product["competitor_price"])
    inventory = float(product["inventory_level"])
    flash_sale = int(product["flash_sale"])

    blended_price = 0.70 * raw_price + 0.30 * competitor_price
    if inventory < 80:
        blended_price *= 1.08
    elif inventory > 450:
        blended_price *= 0.94
    if flash_sale:
        blended_price *= 1.10

    min_price = base_cost * 1.12
    max_move_down = current_price * 0.80
    max_move_up = current_price * 1.25
    recommended_price = float(np.clip(blended_price, max(min_price, max_move_down), max_move_up))
    expected_revenue = recommended_price * max(predicted_units, 0)
    current_revenue = current_price * max(predicted_units, 0)

    preprocessor = artifact["price_preprocessor"]
    transformed_row = preprocessor.transform(row)
    shap_values = artifact["price_explainer"].shap_values(transformed_row)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_row = np.asarray(shap_values)[0]
    feature_names = artifact["price_feature_names"]
    ranked = sorted(zip(feature_names, shap_row), key=lambda item: abs(float(item[1])), reverse=True)
    reasons = []
    for name, value in ranked[:4]:
        clean_name = name.replace("numeric__", "").replace("categorical__", "")
        direction = "UP" if float(value) >= 0 else "DOWN"
        reasons.append(f"{clean_name} pushed price {direction} ({float(value):+.2f})")

    return {
        "recommended_price": round(recommended_price, 2),
        "raw_model_price": round(raw_price, 2),
        "predicted_units": round(predicted_units, 2),
        "expected_revenue": round(expected_revenue, 2),
        "current_revenue_estimate": round(current_revenue, 2),
        "revenue_delta_percent": round(((expected_revenue - current_revenue) / max(current_revenue, 1)) * 100, 2),
        "reasons": reasons,
    }


def train_model(data: pd.DataFrame, artifact_path: Path, tuning_trials: int | None = None) -> TrainingResult:
    X = data[FEATURES]
    y_price = data["optimal_price"]
    y_demand = data["expected_units"]
    X_train, X_test, y_price_train, y_price_test = train_test_split(X, y_price, test_size=0.25, random_state=42)
    _, _, y_demand_train, y_demand_test = train_test_split(X, y_demand, test_size=0.25, random_state=42)

    price_model = build_price_pipeline()
    effective_trials = tuning_trials if tuning_trials is not None else min(60, max(12, len(X_train) // 150))
    best_demand_params = tune_demand_model(X_train, y_demand_train, n_trials=effective_trials)
    demand_model = build_demand_pipeline(best_params=best_demand_params)
    price_model.fit(X_train, y_price_train)
    demand_model.fit(X_train, y_demand_train)
    price_preprocessor = price_model.named_steps["preprocessor"]
    price_explainer = shap.TreeExplainer(price_model.named_steps["model"])
    price_feature_names = price_preprocessor.get_feature_names_out().tolist()

    price_predictions = price_model.predict(X_test)
    demand_predictions = demand_model.predict(X_test)
    start = perf_counter()
    price_model.predict(X_test.head(200))
    demand_model.predict(X_test.head(200))
    latency_ms = ((perf_counter() - start) / 200) * 1000

    blended = 0.70 * price_predictions + 0.30 * X_test["competitor_price"].to_numpy()
    blended = np.where(X_test["inventory_level"].to_numpy() < 80, blended * 1.08, blended)
    blended = np.where(X_test["inventory_level"].to_numpy() > 450, blended * 0.94, blended)
    blended = np.where(X_test["flash_sale"].to_numpy() == 1, blended * 1.10, blended)
    rec_prices = np.clip(
        blended,
        np.maximum(X_test["base_cost"].to_numpy() * 1.12, X_test["current_price"].to_numpy() * 0.80),
        X_test["current_price"].to_numpy() * 1.25,
    )
    current_revenue = (X_test["current_price"].to_numpy() * y_demand_test.to_numpy()).sum()
    recommended_revenue = (rec_prices * y_demand_test.to_numpy()).sum()

    metrics = {
        "price_mae": float(mean_absolute_error(y_price_test, price_predictions)),
        "price_rmse": float(mean_squared_error(y_price_test, price_predictions) ** 0.5),
        "demand_mae": float(mean_absolute_error(y_demand_test, demand_predictions)),
        "simulated_revenue_uplift_percent": float(((recommended_revenue - current_revenue) / max(current_revenue, 1)) * 100),
        "latency_ms_per_recommendation": float(latency_ms),
    }
    artifact = {
        "price_model": price_model,
        "demand_model": demand_model,
        "price_preprocessor": price_preprocessor,
        "price_explainer": price_explainer,
        "price_feature_names": price_feature_names,
        "best_demand_params": best_demand_params,
        "metrics": metrics,
        "feature_importance": _feature_importance(price_model),
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    return TrainingResult(artifact_path=artifact_path, metrics=metrics)


def load_artifact(path: Path) -> dict:
    return joblib.load(path)
