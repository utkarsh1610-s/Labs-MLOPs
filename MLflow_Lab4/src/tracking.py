"""Helpers used by the training and tuning steps: MLflow setup, metrics, plots, model logging."""
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import EXPERIMENT_NAME, SEED, TARGET, artifact_root, tracking_uri

CV_FOLDS = 5

# MLflow 3.18 saves scikit-learn models with skops, which refuses to save or load
# tree objects unless they are explicitly trusted. These are the only two our
# models contain, and we trained them ourselves.
SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",  # RandomForestClassifier
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",  # HistGradientBoostingClassifier
]


def setup_mlflow() -> str:
    """Point MLflow at the lab's tracking store and return the experiment id."""
    mlflow.set_tracking_uri(tracking_uri())
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if exp is None:
        exp_id = mlflow.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=artifact_root(),
            tags={"lab": "MLflow_Lab4", "dataset": "breast_cancer_wisconsin"},
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def metrics_from_proba(y, proba) -> dict:
    pred = (np.asarray(proba) >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "log_loss": log_loss(y, proba),
    }


def classification_metrics(model, X: pd.DataFrame, y: pd.Series) -> dict:
    return metrics_from_proba(y, model.predict_proba(X)[:, 1])


def cross_validate(model, X: pd.DataFrame, y: pd.Series, folds: int = CV_FOLDS, seed: int = SEED):
    """Stratified k-fold CV. Returns (mean metrics, std of ROC AUC, out-of-fold probabilities)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_aucs = []
    for train_idx, val_idx in cv.split(X, y):
        m = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y.iloc[val_idx], oof[val_idx]))
    mean = metrics_from_proba(y, oof)
    mean["roc_auc"] = float(np.mean(fold_aucs))  # average of per-fold AUCs
    return mean, float(np.std(fold_aucs)), oof


def log_cv_results(metrics: dict, auc_std: float) -> None:
    mlflow.log_metrics({f"cv_{k}": v for k, v in metrics.items()})
    mlflow.log_metric("cv_roc_auc_std", auc_std)


def log_dataset(df: pd.DataFrame, y: pd.Series, context: str) -> None:
    data = df.copy()
    data[TARGET] = y.values
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")  # 0/1 label, see below
        ds = mlflow.data.from_pandas(data, name=f"breast_cancer_{context}", targets=TARGET)
    mlflow.log_input(ds, context=context)


def log_oof_plots(y: pd.Series, oof_proba) -> None:
    """ROC curve and confusion matrix from out-of-fold predictions (never the test set)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y, oof_proba, ax=ax, name="out-of-fold")
        ax.set_title("ROC curve (5-fold CV)")
        fig.tight_layout()
        fig.savefig(tmp / "cv_roc_curve.png", dpi=110)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y, (np.asarray(oof_proba) >= 0.5).astype(int),
            display_labels=["benign", "malignant"], cmap="Blues", ax=ax,
        )
        ax.set_title("Confusion matrix (5-fold CV)")
        fig.tight_layout()
        fig.savefig(tmp / "cv_confusion_matrix.png", dpi=110)
        plt.close(fig)

        mlflow.log_artifacts(str(tmp), artifact_path="plots")


def log_sklearn_model(model, X_example: pd.DataFrame) -> str:
    """Log the model with a signature and input example; return its models:/ URI."""
    with warnings.catch_warnings():
        # The output is a 0/1 integer label, never missing, so MLflow's
        # "integer columns can't hold missing values" hint does not apply.
        warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")
        signature = infer_signature(X_example, model.predict(X_example))
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_example.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    mlflow.set_tag("model_uri", info.model_uri)
    return info.model_uri


def log_candidate(model, s, params: dict, tags: dict, seed: int = SEED) -> dict:
    """Cross-validate, refit on the full training set, and log everything for one candidate run.

    Must be called inside an active run. Returns the CV metrics.
    """
    mlflow.set_tags({"candidate": "true", **tags})
    mlflow.log_params({k: v for k, v in params.items() if v is None or isinstance(v, (int, float, str, bool))})
    log_dataset(s.X_train, s.y_train, "training")

    cv_m, auc_std, oof = cross_validate(model, s.X_train, s.y_train, seed=seed)
    log_cv_results(cv_m, auc_std)
    log_oof_plots(s.y_train, oof)

    model.fit(s.X_train, s.y_train)
    mlflow.log_metrics({f"train_{k}": v for k, v in classification_metrics(model, s.X_train, s.y_train).items()})
    log_sklearn_model(model, s.X_train)
    return {**cv_m, "roc_auc_std": auc_std}
