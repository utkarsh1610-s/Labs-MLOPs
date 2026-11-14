"""End-to-end test against a temporary MLflow store (about 30 seconds)."""
import pandas as pd
from mlflow import MlflowClient

from src import predict, register, train, tune
from src.config import CHALLENGER, CHAMPION, EXPERIMENT_NAME, MODEL_NAME


def test_full_pipeline_and_gate(isolated_mlflow, tmp_path):
    train.main()
    tune.main(max_evals=3)

    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert exp.artifact_location.startswith((tmp_path / "artifacts").as_uri())

    candidates = client.search_runs([exp.experiment_id], "tags.candidate = 'true'")
    assert len(candidates) == 4  # 3 baselines + 1 tuned model
    for run in candidates:
        assert "cv_roc_auc" in run.data.metrics
        assert run.data.tags["model_uri"].startswith("models:/")
        assert "mlflow.parentRunId" in run.data.tags  # nested under baselines / hyperopt_tuning
    trials = client.search_runs([exp.experiment_id], "tags.stage = 'tuning_trial'")
    assert len(trials) == 3

    # first registration: no champion yet -> promoted
    first = register.main()
    assert first["promoted"]
    v1 = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    assert v1.version == first["challenger"]
    assert v1.tags["gate_decision"] == "promoted"

    # running again picks the same best run -> no new version, champion unchanged
    again = register.main()
    assert again["challenger"] == first["challenger"] and not again["promoted"]
    assert len(client.search_model_versions(f"name = '{MODEL_NAME}'")) == 1

    # nominate the weakest baseline -> new version, gate rejects it, champion stays
    worst = min(candidates, key=lambda r: r.data.metrics["cv_roc_auc"])
    rejected = register.main(run_id=worst.info.run_id)
    assert rejected["challenger"] != first["challenger"] and not rejected["promoted"]
    assert client.get_model_version_by_alias(MODEL_NAME, CHAMPION).version == first["challenger"]
    assert client.get_model_version_by_alias(MODEL_NAME, CHALLENGER).version == rejected["challenger"]
    assert client.get_model_version(MODEL_NAME, rejected["challenger"]).tags["gate_decision"] == "rejected"

    # batch inference uses the champion
    out = pd.read_csv(predict.score(output_dir=tmp_path / "preds"))
    assert len(out) == 114
    assert set(out["predicted_malignant"]) <= {0, 1}
    assert (out["model_version"].astype(str) == str(first["challenger"])).all()
