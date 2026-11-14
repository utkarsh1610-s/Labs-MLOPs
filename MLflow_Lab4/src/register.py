"""Step 3: register the best candidate and decide whether it becomes the champion.

    python -m src.register

1. Find the candidate run with the highest 5-fold CV ROC AUC.
2. Register its model in the Model Registry (or reuse the version if that run
   was already registered) and point the `challenger` alias at it.
3. Evaluate challenger and current champion on the held-out test set.
4. Promotion gate: move the `champion` alias to the challenger only if it
   catches enough cancers (recall >= MIN_RECALL) and beats the champion's AUC.
   Otherwise the champion stays where it is.

    python -m src.register --run-id <run id>   # nominate a specific run instead

The decision and test metrics are stored as tags on the model version, so the
registry page shows why each version was or wasn't promoted.
"""
import argparse
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import (
    CHALLENGER,
    CHAMPION,
    MIN_AUC_GAIN,
    MIN_RECALL,
    MODEL_NAME,
    SELECTION_METRIC,
)
from src.data import load_frame, split
from src.tracking import classification_metrics, setup_mlflow


@dataclass
class Decision:
    promote: bool
    reason: str


def decide_promotion(
    challenger: dict,
    champion: dict | None,
    min_recall: float = MIN_RECALL,
    min_gain: float = MIN_AUC_GAIN,
) -> Decision:
    """Pure function so it can be unit tested without MLflow."""
    if challenger["recall"] < min_recall:
        return Decision(False, f"recall {challenger['recall']:.3f} is below the minimum {min_recall:.2f}")
    if champion is None:
        return Decision(True, "no champion yet")
    gain = challenger["roc_auc"] - champion["roc_auc"]
    if gain > min_gain:
        return Decision(True, f"test ROC AUC improved by {gain:+.4f}")
    return Decision(False, f"test ROC AUC change {gain:+.4f} is not above {min_gain:+.4f}")


def best_candidate_run(client: MlflowClient, experiment_id: str, run_id: str | None = None):
    """The candidate with the best CV ROC AUC, or a specific run if run_id is given."""
    if run_id:
        run = client.get_run(run_id)
        if run.data.tags.get("candidate") != "true":
            raise SystemExit(f"Run {run_id} is not a candidate run (it has no logged model).")
        return run
    runs = client.search_runs(
        [experiment_id],
        filter_string="tags.candidate = 'true' and attributes.status = 'FINISHED'",
        order_by=[f"metrics.cv_{SELECTION_METRIC} DESC", "metrics.cv_log_loss ASC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit("No candidate runs found. Run `python -m src.train` first.")
    return runs[0]


def get_or_register_version(client: MlflowClient, run) -> str:
    """Register the run's model, unless that run was registered before."""
    existing = client.search_model_versions(
        f"name = '{MODEL_NAME}' and tags.source_run_id = '{run.info.run_id}'"
    )
    if existing:
        return existing[0].version
    mv = mlflow.register_model(
        run.data.tags["model_uri"],
        MODEL_NAME,
        tags={
            "source_run_id": run.info.run_id,
            "model_family": run.data.tags.get("model_family", "unknown"),
            f"cv_{SELECTION_METRIC}": f"{run.data.metrics[f'cv_{SELECTION_METRIC}']:.4f}",
        },
    )
    return mv.version


def current_champion_version(client: MlflowClient) -> str | None:
    try:
        return client.get_model_version_by_alias(MODEL_NAME, CHAMPION).version
    except MlflowException:
        return None


def test_metrics(version: str, s) -> dict:
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    return classification_metrics(model, s.X_test, s.y_test)


def main(run_id: str | None = None) -> dict:
    exp_id = setup_mlflow()
    client = MlflowClient()
    try:
        client.create_registered_model(
            MODEL_NAME,
            description="Predicts whether a breast tumour is malignant (1) or benign (0) "
            "from 30 cell-nucleus measurements. Aliases: champion = serving model, "
            "challenger = newest candidate.",
        )
    except MlflowException:
        pass  # already exists

    run = best_candidate_run(client, exp_id, run_id)
    challenger_v = get_or_register_version(client, run)
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, challenger_v)
    print(f"challenger: version {challenger_v} ({run.data.tags.get('model_family')}, run {run.info.run_id[:8]})")

    s = split(load_frame())
    chal_m = test_metrics(challenger_v, s)
    old_champ_v = current_champion_version(client)
    champ_m = test_metrics(old_champ_v, s) if old_champ_v else None

    if old_champ_v == challenger_v:
        # Nothing new to decide; keep the tags from when this version was judged.
        decision = Decision(False, "challenger is already the champion")
    else:
        decision = decide_promotion(chal_m, champ_m)
        for k, v in chal_m.items():
            client.set_model_version_tag(MODEL_NAME, challenger_v, f"test_{k}", f"{v:.4f}")
        client.set_model_version_tag(
            MODEL_NAME, challenger_v, "gate_decision", "promoted" if decision.promote else "rejected"
        )
        client.set_model_version_tag(MODEL_NAME, challenger_v, "gate_reason", decision.reason)
        if decision.promote:
            client.set_registered_model_alias(MODEL_NAME, CHAMPION, challenger_v)

    new_champ_v = challenger_v if decision.promote else old_champ_v
    print(f"challenger v{challenger_v} test: roc_auc={chal_m['roc_auc']:.4f}  recall={chal_m['recall']:.4f}")
    if champ_m:
        print(f"champion   v{old_champ_v} test: roc_auc={champ_m['roc_auc']:.4f}  recall={champ_m['recall']:.4f}")
    print(f"gate: {'PROMOTED' if decision.promote else 'NOT PROMOTED'} - {decision.reason}")
    print(f"@{CHAMPION} -> version {new_champ_v}")
    return {
        "challenger": challenger_v,
        "champion": new_champ_v,
        "promoted": decision.promote,
        "reason": decision.reason,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", help="register this candidate run instead of the best one")
    main(p.parse_args().run_id)
