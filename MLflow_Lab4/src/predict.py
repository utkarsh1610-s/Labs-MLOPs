"""Step 4: batch inference with whatever model currently holds the `champion` alias.

    python -m src.predict                       # scores data/new_patients.csv
    python -m src.predict --input other.csv

Loads `models:/breast_cancer_classifier@champion` as a generic pyfunc model, so
this script doesn't need to know which algorithm won. Writes one CSV per run to
predictions/, including the model version that produced it.
"""
import argparse
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import BATCH_FILE, CHAMPION, MODEL_NAME, PREDICTIONS_DIR, tracking_uri


def score(input_path: Path = BATCH_FILE, output_dir: Path = PREDICTIONS_DIR) -> Path:
    mlflow.set_tracking_uri(tracking_uri())
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version
    except MlflowException:
        raise SystemExit(f"No @{CHAMPION} model yet. Run `python -m src.pipeline` (or src.register) first.")
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")

    batch = pd.read_csv(input_path)
    out = batch.copy()
    out["predicted_malignant"] = model.predict(batch).astype(int)
    out["model_version"] = version

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"predictions_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.to_csv(out_path, index=False)
    n_pos = int(out["predicted_malignant"].sum())
    print(f"scored {len(out)} rows with {MODEL_NAME} v{version} (@{CHAMPION}): "
          f"{n_pos} malignant, {len(out) - n_pos} benign -> {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=BATCH_FILE)
    a = p.parse_args()
    score(a.input)
