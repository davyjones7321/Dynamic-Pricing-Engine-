from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import save_sample_dataset
from .model import train_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "pricing_model.joblib"
SAMPLE_DATA_PATH = PROJECT_ROOT / "artifacts" / "sample_pricing_data.csv"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "training_report.md"


def main() -> None:
    data_path = save_sample_dataset(SAMPLE_DATA_PATH, n_rows=9000)
    data = pd.read_csv(data_path)
    result = train_model(data, ARTIFACT_PATH)
    lines = ["# Dynamic Pricing Training Report", ""]
    for key, value in result.metrics.items():
        lines.append(f"- {key}: {value:.4f}")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved model to {result.artifact_path}")
    for key, value in result.metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
