"""Settings shared by every step of the lab.

The tracking store and artifact folder default to files inside this lab folder,
so the lab works the same no matter which directory you run it from.
Set MLFLOW_TRACKING_URI / LAB4_ARTIFACT_ROOT to point somewhere else (the tests do).
"""
import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = LAB_DIR / "data"
PREDICTIONS_DIR = LAB_DIR / "predictions"
BATCH_FILE = DATA_DIR / "new_patients.csv"

EXPERIMENT_NAME = "mlflow_lab4_breast_cancer"
MODEL_NAME = "breast_cancer_classifier"
CHAMPION = "champion"
CHALLENGER = "challenger"

SEED = 42
TARGET = "malignant"           # 1 = malignant (the class we must not miss), 0 = benign
SELECTION_METRIC = "roc_auc"   # used to pick the best run and to compare models

# Promotion gate: the challenger replaces the champion only if
#   * its test recall on malignant tumours is at least MIN_RECALL, and
#   * its test ROC AUC beats the champion's by at least MIN_AUC_GAIN.
MIN_RECALL = 0.90
MIN_AUC_GAIN = 0.0

SERVE_PORT = 5001
UI_PORT = 5050


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{LAB_DIR / 'mlflow.db'}")


def artifact_root() -> str:
    return os.environ.get("LAB4_ARTIFACT_ROOT", (LAB_DIR / "mlartifacts").as_uri())
