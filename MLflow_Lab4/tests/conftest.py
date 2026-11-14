import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))


@pytest.fixture
def isolated_mlflow(tmp_path, monkeypatch):
    """Send every MLflow call in a test to a throw-away store, never the lab's mlflow.db."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("LAB4_ARTIFACT_ROOT", (tmp_path / "artifacts").as_uri())
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    yield tmp_path
    mlflow.set_tracking_uri(None)
