"""Step 5: send rows to the REST server started by `mlflow models serve`.

Start the server first (in another terminal):
    mlflow models serve -m "models:/breast_cancer_classifier@champion" -p 5001 --env-manager local

Then:
    python -m src.query_server            # sends 5 rows
    python -m src.query_server --rows 20

The script also scores the same rows locally with the champion model and checks
that the server returns exactly the same predictions.
"""
import argparse

import mlflow
import pandas as pd
import requests

from src.config import BATCH_FILE, CHAMPION, MODEL_NAME, SERVE_PORT, tracking_uri


def main(rows: int = 5, port: int = SERVE_PORT) -> list:
    batch = pd.read_csv(BATCH_FILE).head(rows)
    url = f"http://127.0.0.1:{port}/invocations"
    payload = {"dataframe_split": batch.to_dict(orient="split")}
    try:
        resp = requests.post(url, json=payload, timeout=30)
    except requests.ConnectionError:
        raise SystemExit(f"Could not reach {url}. Is `mlflow models serve` running on port {port}?")
    resp.raise_for_status()
    served = [int(p) for p in resp.json()["predictions"]]

    mlflow.set_tracking_uri(tracking_uri())
    local = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CHAMPION}").predict(batch).astype(int).tolist()

    print(f"POST {url}  ({rows} rows)")
    print(f"server predictions: {served}")
    print(f"local  predictions: {local}")
    print("match" if served == local else "MISMATCH: the server is not serving the current champion")
    return served


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--port", type=int, default=SERVE_PORT)
    a = p.parse_args()
    main(a.rows, a.port)
