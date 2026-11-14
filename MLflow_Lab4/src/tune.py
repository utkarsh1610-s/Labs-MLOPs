"""Step 2: tune two model families at once with Hyperopt (TPE).

    python -m src.tune --max-evals 30

The search space is conditional: each trial first picks a model family
(logistic regression or histogram gradient boosting) and then that family's own
hyperparameters. Every trial is scored with 5-fold CV ROC AUC on the training
set and logged as a nested child run of one "hyperopt_tuning" parent run, so the
MLflow UI can compare all trials side by side. The best trial is refit and
logged as one more candidate run.
"""
import argparse

import mlflow
import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, hp, space_eval, tpe
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.data import load_frame, split
from src.tracking import cross_validate, log_candidate, setup_mlflow

SEARCH_SPACE = hp.choice(
    "model",
    [
        {
            "family": "logistic_regression",
            "C": hp.loguniform("lr_C", np.log(1e-3), np.log(100.0)),
            "l1_ratio": hp.uniform("lr_l1_ratio", 0.0, 1.0),
        },
        {
            "family": "hist_gradient_boosting",
            "learning_rate": hp.loguniform("hgb_learning_rate", np.log(0.01), np.log(0.3)),
            "max_iter": hp.quniform("hgb_max_iter", 50, 500, 25),
            "max_leaf_nodes": hp.quniform("hgb_max_leaf_nodes", 8, 64, 4),
            "min_samples_leaf": hp.quniform("hgb_min_samples_leaf", 5, 50, 5),
            "l2_regularization": hp.loguniform("hgb_l2_regularization", np.log(1e-4), np.log(10.0)),
        },
    ],
)
INT_PARAMS = ("max_iter", "max_leaf_nodes", "min_samples_leaf")


def to_model_params(raw: dict) -> dict:
    """Hyperopt returns floats for quniform; the model needs ints."""
    return {k: (int(v) if k in INT_PARAMS else v) for k, v in raw.items()}


def make_model(params: dict, seed: int = SEED):
    p = {k: v for k, v in params.items() if k != "family"}
    if params["family"] == "logistic_regression":
        # elastic net: l1_ratio=0 is pure L2, 1 is pure L1
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(**p, solver="saga", max_iter=5000, random_state=seed),
        )
    return HistGradientBoostingClassifier(**p, random_state=seed)


def main(max_evals: int = 30, seed: int = SEED) -> dict:
    setup_mlflow()
    s = split(load_frame())  # always the same split, so the test set never leaks into training

    with mlflow.start_run(run_name="hyperopt_tuning"):
        mlflow.set_tags({"stage": "tuning", "search_algorithm": "tpe"})
        mlflow.log_params({"max_evals": max_evals, "seed": seed})

        def objective(raw):
            params = to_model_params(raw)
            with mlflow.start_run(run_name=f"trial_{params['family']}", nested=True):
                mlflow.set_tags({"stage": "tuning_trial", "model_family": params["family"]})
                mlflow.log_params(params)
                cv_m, auc_std, _ = cross_validate(make_model(params, seed), s.X_train, s.y_train, seed=seed)
                mlflow.log_metrics({f"cv_{k}": v for k, v in cv_m.items()})
                mlflow.log_metric("cv_roc_auc_std", auc_std)
            return {"loss": -cv_m["roc_auc"], "status": STATUS_OK}

        trials = Trials()
        best_raw = fmin(
            objective,
            SEARCH_SPACE,
            algo=tpe.suggest,
            max_evals=max_evals,
            trials=trials,
            rstate=np.random.default_rng(seed),
            show_progressbar=False,
        )
        best = to_model_params(space_eval(SEARCH_SPACE, best_raw))
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        families = [t["misc"]["vals"]["model"][0] for t in trials.trials]
        mlflow.log_metrics({"trials_logistic_regression": families.count(0),
                            "trials_hist_gradient_boosting": families.count(1)})

        with mlflow.start_run(run_name=f"tuned_{best['family']}", nested=True):
            cv_m = log_candidate(
                make_model(best, seed), s, best,
                {"stage": "tuning", "model_family": f"{best['family']}_tuned"}, seed,
            )
        mlflow.log_metric("best_cv_roc_auc", cv_m["roc_auc"])

    print(f"best params: {best}")
    print(f"tuned {best['family']} cv_roc_auc={cv_m['roc_auc']:.4f} ±{cv_m['roc_auc_std']:.4f}  cv_recall={cv_m['recall']:.3f}")
    return {"params": best, "cv_metrics": cv_m}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--max-evals", type=int, default=30)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    main(a.max_evals, a.seed)
