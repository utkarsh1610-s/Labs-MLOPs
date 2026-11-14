"""Step 1: train three baseline models and log each one as a nested MLflow run.

    python -m src.train

One parent run ("baselines") holds three child runs. Each child logs its
parameters, 5-fold cross-validation metrics, the training dataset, two plots
and the model refit on the full training set. Every child is tagged
candidate=true so src/register.py can find it.
"""
import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.data import load_frame, split
from src.tracking import CV_FOLDS, log_candidate, setup_mlflow


def baseline_models(seed: int = SEED) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        ),
        "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def model_params(model) -> dict:
    """Parameters of the estimator itself (the last step if it is a Pipeline)."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    return est.get_params()


def main(seed: int = SEED) -> dict:
    setup_mlflow()
    s = split(load_frame())  # always the same split, so the test set never leaks into training
    results = {}
    with mlflow.start_run(run_name="baselines"):
        mlflow.set_tag("stage", "baselines")
        mlflow.log_params({"seed": seed, "n_train": len(s.y_train), "cv_folds": CV_FOLDS})
        for name, model in baseline_models(seed).items():
            with mlflow.start_run(run_name=name, nested=True):
                results[name] = log_candidate(
                    model, s, model_params(model), {"stage": "baselines", "model_family": name}, seed
                )
            r = results[name]
            print(f"{name:24s} cv_roc_auc={r['roc_auc']:.4f} ±{r['roc_auc_std']:.4f}  cv_recall={r['recall']:.3f}")
        best = max(results, key=lambda n: results[n]["roc_auc"])
        mlflow.set_tag("best_baseline", best)
        mlflow.log_metric("best_cv_roc_auc", results[best]["roc_auc"])
    return results


if __name__ == "__main__":
    main()
