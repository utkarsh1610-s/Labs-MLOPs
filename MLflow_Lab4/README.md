# MLflow Lab 4 – Experiment Tracking, Tuning, Model Registry with a Promotion Gate, and Serving

## Overview

This lab uses **MLflow 3.18** to manage the whole life of a model that predicts whether a breast tumour is **malignant or benign** from 30 cell-nucleus measurements. Everything runs locally: no cloud account, no Docker, no Spark.

One command (`python -m src.pipeline`) does four things:
1. **tracks** three baseline models (logistic regression, random forest, gradient boosting) as **nested runs**, each scored with 5-fold cross-validation, with its parameters, metrics, training dataset, plots and model
2. **tunes** with **Hyperopt (TPE)** over a **conditional search space**: each trial picks a model family and then that family's own hyperparameters. Every trial is a nested run.
3. **registers** the best candidate in the **Model Registry** as the `@challenger`, then runs a **promotion gate** on the held-out test set. The `@champion` alias moves only if the challenger catches enough cancers *and* beats the current champion.
4. **scores a batch** of new patients with whatever model is currently `@champion`

Then `mlflow models serve` puts the champion behind a **REST API**, and `src/query_server.py` checks that the server's answers match the local model's.

It is based on `Experiment_Tracking_Labs/Mlflow_Labs/Lab2` (wine quality) from the MLOps (IE-7374) course repo, with parts of `Mlflow_Labs/Lab1` (serving). What I changed, mainly the registry workflow and how models are compared, is listed in [Changes I made](#8-changes-i-made).

---

## 1. Prerequisites

| Tool | Version | Why it matters |
|---|---|---|
| Python | **3.13** (tested with 3.13.16) | the pinned packages below were tested on 3.13 |
| pip | ships with Python | installs the dependencies |
| git | any recent version | to clone the repo |
| Free ports | **5050** (MLflow UI) and **5001** (model server) | 5000, MLflow's default, is taken by AirPlay Receiver on macOS, so this lab avoids it |

Python packages, installed in step 2 from `requirements.txt`:

| Package | Tested version | Note |
|---|---|---|
| mlflow | 3.18.0 | **must be 3.x**: the lab uses model aliases and `name=` in `log_model`, and MLflow 3's `skops` model format |
| scikit-learn | 1.9.1 | all four models |
| hyperopt | 0.3.0 | TPE search |
| pandas | 3.1.1 | |
| numpy | 2.5.4 | |
| matplotlib | 3.11.2 | ROC and confusion-matrix plots logged as artifacts |
| requests | 2.34.2 | calls the REST server |
| pytest | 9.2.0 | test suite |
| ipykernel | 7.4.0 | only for the walkthrough notebook |

**Installing Python 3.13 if you don't have it**
- **macOS:** download the 3.13 installer from [python.org/downloads](https://www.python.org/downloads/), or `brew install python@3.13`
- **Windows:** download the 3.13 installer from [python.org/downloads](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"**
- **Linux (Ubuntu/Debian):** `sudo apt install python3.13 python3.13-venv` (on older releases, add the `deadsnakes` PPA first)

Check it worked:
```bash
python3.13 --version     # Windows: py -3.13 --version
```

---

## 2. Set up

```bash
git clone https://github.com/utkarsh1610-s/Labs-MLOPs.git
cd Labs-MLOPs/MLflow_Lab4
```

**macOS / Linux**
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Success looks like** this:
```bash
pip show mlflow | grep Version
# Version: 3.18.0
```

All commands below are run **from the `MLflow_Lab4` folder with the venv active**.

---

## 3. Run the pipeline

### 3.1 Run everything
```bash
python -m src.pipeline
```
It takes about **75 seconds** (30 Hyperopt trials × 5 CV folds). Use `--max-evals 10` for a quicker run.

**Success looks like** this:
```
== 1/4 baselines
logistic_regression      cv_roc_auc=0.9958 ±0.0047  cv_recall=0.953
random_forest            cv_roc_auc=0.9880 ±0.0073  cv_recall=0.935
hist_gradient_boosting   cv_roc_auc=0.9931 ±0.0043  cv_recall=0.924

== 2/4 hyperopt tuning
best params: {'C': 0.805..., 'family': 'logistic_regression', 'l1_ratio': 0.0094...}
tuned logistic_regression cv_roc_auc=0.9960 ±0.0046  cv_recall=0.947

== 3/4 register + promotion gate
challenger: version 1 (logistic_regression_tuned, run 9fa07ee5)
challenger v1 test: roc_auc=0.9960  recall=0.9286
gate: PROMOTED - no champion yet
@champion -> version 1

== 4/4 batch inference
scored 114 rows with breast_cancer_classifier v1 (@champion): 39 malignant, 75 benign -> .../predictions/predictions_<timestamp>.csv
```
The run id will be different on your machine. The metrics should be the same, because every random step is seeded.

It creates three things, all ignored by git:
- `mlflow.db`: the tracking store and Model Registry (SQLite)
- `mlartifacts/`: models, plots and dataset metadata
- `predictions/`: one CSV per batch run, with the model version that made each prediction

You can also run the steps one at a time:
```bash
python -m src.train                 # 1. baselines
python -m src.tune --max-evals 30   # 2. Hyperopt
python -m src.register              # 3. register + gate
python -m src.predict               # 4. batch inference on data/new_patients.csv
```

### 3.2 Open the MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
```
Go to **<http://localhost:5050>**. MLflow 3 opens in *GenAI* mode, so switch to **Model training** with the toggle at the top left. Then look at:

| Where | What you should see |
|---|---|
| **Experiments → mlflow_lab4_breast_cancer** | Two parent runs, `baselines` and `hyperopt_tuning`. Expand them to see the nested child runs: 3 baselines, 30 trials and 1 tuned model. |
| Select the trial runs → **Compare** → *Parallel coordinates* | How each hyperparameter relates to `cv_roc_auc`. Colour by `model_family` to see TPE spend most trials on the family that works better. |
| A candidate run → **Artifacts** | `plots/cv_roc_curve.png`, `plots/cv_confusion_matrix.png`, and `model/` with `MLmodel`, the signature and an input example |
| A candidate run → **Overview → Datasets used** | The training dataset, logged with `mlflow.log_input` |
| **Models → breast_cancer_classifier** | The versions with their `@champion` / `@challenger` aliases, and tags `gate_decision`, `gate_reason`, `test_roc_auc`, `test_recall` |

### 3.3 See the promotion gate reject a model
Run registration again:
```bash
python -m src.register
```
```
gate: NOT PROMOTED - challenger is already the champion
@champion -> version 1
```
The best run is already registered, so no new version is created.

Now **nominate a weaker model by hand**. Copy the run id of the `random_forest` run from the UI (or from the notebook, section 6) and run:
```bash
python -m src.register --run-id <random_forest run id>
```
```
challenger: version 2 (random_forest, run 5f3499e9)
challenger v2 test: roc_auc=0.9944  recall=0.9286
champion   v1 test: roc_auc=0.9960  recall=0.9286
gate: NOT PROMOTED - test ROC AUC change -0.0017 is not above +0.0000
@champion -> version 1
```
Version 2 now exists and holds `@challenger`, but `@champion` stays on version 1. Batch inference and serving keep using version 1. The registry shows `gate_decision = rejected` on version 2.

**How the gate decides** (`src/register.py`, `decide_promotion`). Both settings are in `src/config.py`:
1. The challenger's **test recall must be ≥ `MIN_RECALL` (0.90)**. Missing a malignant tumour is the costly mistake, so a model that catches less than 90% of them is never promoted, not even as the first model.
2. Its **test ROC AUC must beat the champion's by more than `MIN_AUC_GAIN` (0.0)**.

---

## 4. Serve the model (real-time inference)

**Terminal 1:** start the server (venv active, in `MLflow_Lab4`).

macOS / Linux:
```bash
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"
mlflow models serve -m "models:/breast_cancer_classifier@champion" -p 5001 --env-manager local
```
Windows (PowerShell):
```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///$((Get-Location).Path -replace '\\','/')/mlflow.db"
mlflow models serve -m "models:/breast_cancer_classifier@champion" -p 5001 --env-manager local
```
`--env-manager local` uses the venv you already have, instead of building a new environment for the model. **Success looks like** `Uvicorn running on http://127.0.0.1:5001`.

**Terminal 2:** send requests.
```bash
python -m src.query_server --rows 8
```
```
POST http://127.0.0.1:5001/invocations  (8 rows)
server predictions: [0, 1, 0, 1, 0, 0, 1, 0]
local  predictions: [0, 1, 0, 1, 0, 0, 1, 0]
match
```
Or with `curl`, using the two-row example in `data/sample_request.json`:
```bash
curl -X POST http://127.0.0.1:5001/invocations -H "Content-Type: application/json" --data @data/sample_request.json
# {"predictions": [0, 1]}
```
`1` = malignant, `0` = benign. Stop the server with **Ctrl+C**.

The server loads the model that held `@champion` **when it started**. If the gate promotes a new version, restart the server to serve it. `query_server` will print `MISMATCH` until you do.

---

## 5. Run the tests
```bash
pytest
```
**Success looks like** `17 passed in ~45s`.

| File | What it checks |
|---|---|
| `tests/test_unit.py` (16 tests, no MLflow) | the label is flipped correctly (212 malignant / 357 benign), the split is 80/20, stratified, disjoint and always the same, `new_patients.csv` matches the test features, metrics and out-of-fold CV, Hyperopt parameter conversion, and every promotion-gate rule |
| `tests/test_pipeline.py` (1 end-to-end test) | runs baselines → 3 Hyperopt trials → register **in a temporary MLflow store**, then checks nesting, that re-registering doesn't create duplicates, that a nominated weak model is **rejected** while `@champion` stays put, and that batch inference uses the champion |

The tests never touch your `mlflow.db`. `tests/conftest.py` points `MLFLOW_TRACKING_URI` at a temporary folder.

---

## 6. Walkthrough notebook
`notebooks/walkthrough.ipynb` runs the same steps one at a time. It then reads the results back with the MLflow Python API (`mlflow.search_runs`, `search_model_versions`), shows the gate rejecting a weaker model, and runs batch inference. Open it in VS Code or Jupyter and choose the `.venv` interpreter as the kernel. It is saved with outputs, so you can read it without running it.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Address already in use` on 5050 or 5001 | Use another port: `mlflow ui ... --port 5051`, `mlflow models serve ... -p 5002`, then `python -m src.query_server --port 5002` |
| `No candidate runs found` | Run `python -m src.train` (or `src.pipeline`) before `src.register` |
| `No @champion model yet` from `src.predict`, or `Registered Model ... not found` from `mlflow models serve` | No model has passed the gate yet. Run `python -m src.pipeline` (or `src.register` after `src.train`). |
| `mlflow models serve` can't find the model | `MLFLOW_TRACKING_URI` isn't set in that terminal. Run the `export` line from section 4 first, in `MLflow_Lab4`. |
| The UI shows no experiments | Start it from `MLflow_Lab4` with `--backend-store-uri sqlite:///mlflow.db`. Without it, MLflow looks in `./mlruns`. |
| The UI only shows traces / prompts | Switch the toggle at the top left from *GenAI* to **Model training** |
| `MlflowException: ... untrusted types` | You're saving a model type that isn't in `SKOPS_TRUSTED_TYPES` (`src/tracking.py`). See [Changes I made](#83-mlflow-3-updates). |
| Start over | Delete `mlflow.db`, `mlartifacts/` and `predictions/`, then run the pipeline again |

---

## 8. Changes I made

### 8.1 Model registry and deployment workflow (core of this lab)

| Original Lab 2 | My lab | What it does |
|---|---|---|
| `client.transition_model_version_stage(..., "Production")`, a stages API that MLflow has **deprecated** | **Aliases**: `@challenger` for the newest candidate, `@champion` for the served model | Uses the current registry API. Consumers load `models:/breast_cancer_classifier@champion` and never hard-code a version number. |
| Every new model was pushed to Production by hand | **Promotion gate** (`decide_promotion`): minimum recall, plus it must beat the champion's test AUC | A worse model can't replace a better one. Section 3.3 shows a rejection. |
| No record of why a version was promoted | Each version gets **tags**: `gate_decision`, `gate_reason`, `test_*` metrics, `source_run_id`, `model_family`, `cv_roc_auc` | The registry page explains itself |
| Running the notebook again registered a new version every time | Reuses the version if that run is already registered (`get_or_register_version`) | No duplicate versions |
| Best model picked by eye from the UI | Best candidate chosen with `search_runs(order_by=cv_roc_auc DESC)`, or nominated with `--run-id` | Repeatable; and you can still nominate a run by hand |
| Batch inference with a Spark UDF on a **Delta table**, which needs Databricks | `mlflow.pyfunc` on a CSV, writing the model version into each output row | Runs on a laptop. Each prediction can be traced back to a model version. |
| Serving with an example request and no check | `query_server.py` compares the server's predictions with the local champion's, plus a `curl` example | Confirms the server really is serving the current champion |

### 8.2 Experiment tracking and model comparison

| Original | Mine |
|---|---|
| Wine quality, with "quality ≥ 7" turned into a label | **Breast Cancer Wisconsin (Diagnostic)**, shipped with scikit-learn, so nothing to download. The label is flipped so that **1 = malignant**, which makes *recall* mean "share of cancers caught". |
| Train / validation / test split, with models compared on one validation set | **5-fold stratified CV** on the training set for every comparison and every Hyperopt trial. I tried a 114-row validation set first: logistic regression scored a perfect **1.000** AUC on it, so it couldn't tell models apart. CV gives a mean ± std. |
| Test set unused | Test set (20%, fixed seed) is used **only** by the promotion gate |
| One random forest baseline | **Three baselines** as nested runs under one `baselines` parent |
| Hyperopt over XGBoost only | **Conditional search space** (`hp.choice`): logistic regression (C, elastic-net `l1_ratio`) *or* gradient boosting (5 parameters). Trials are nested runs, and Hyperopt's `rstate` is seeded. |
| `mlflow.autolog()`, or a few metrics logged by hand | Explicit logging: params, CV metrics plus ROC AUC std, train metrics, **ROC curve and confusion-matrix plots from out-of-fold predictions**, the **training dataset** (`mlflow.log_input`), a model **signature and input example**, and tags (`stage`, `model_family`, `candidate`) |
| Tracking store in `./mlruns`, depending on where you started Python | **SQLite store** (`mlflow.db`) and an artifact folder fixed to the lab folder, both overridable with environment variables |
| `sns.distplot` (removed from seaborn) and EDA plots | EDA removed. This lab is about tracking and the registry. |

### 8.3 MLflow 3 updates

| Issue | What I did |
|---|---|
| MLflow 3.18 saves scikit-learn models with **skops**, which refuses tree models unless their types are trusted | Listed the two exact types our models need in `SKOPS_TRUSTED_TYPES`, instead of switching back to pickle |
| `artifact_path=` is deprecated in `log_model` | `name="model"`, and registering from the returned `models:/m-…` URI |
| `xgboost==1.7.6` pinned. Current XGBoost on macOS also needs `brew install libomp`. | Replaced with scikit-learn's `HistGradientBoostingClassifier`: the same kind of model with no system library |
| `pyspark` required (and Java with it) | Removed |
| MLflow prints an unrelated AI-agent hint on every import, plus schema hints that don't apply to a 0/1 label | Silenced in `src/__init__.py`, with a comment explaining why |

### 8.4 Structure and testing

| Original | Mine |
|---|---|
| One long notebook | Python modules in `src/`, one per step, plus `src/pipeline.py` to run all of them. The notebook calls the same code. |
| No tests | **17 pytest tests**, including an end-to-end test in a temporary MLflow store |
| Unpinned requirements | Pinned, tested versions |

---

## 9. Project structure

```
MLflow_Lab4/
├── src/
│   ├── config.py          # names, paths, seed, gate thresholds, tracking URI
│   ├── data.py            # load + flip label + 80/20 split; `python -m src.data` rebuilds new_patients.csv
│   ├── tracking.py        # MLflow setup, CV, metrics, plots, dataset and model logging
│   ├── train.py           # step 1: three baseline models as nested runs
│   ├── tune.py            # step 2: Hyperopt over two model families, trials as nested runs
│   ├── register.py        # step 3: register best candidate, @challenger, promotion gate, @champion
│   ├── predict.py         # step 4: batch inference with models:/...@champion
│   ├── query_server.py    # calls the `mlflow models serve` REST API and checks its answers
│   └── pipeline.py        # runs steps 1–4
├── tests/
│   ├── conftest.py        # temporary MLflow store for tests
│   ├── test_unit.py       # data, metrics, search space, gate rules
│   └── test_pipeline.py   # end-to-end, including a rejected model
├── notebooks/
│   └── walkthrough.ipynb  # the same steps, one cell at a time, with outputs
├── data/
│   ├── new_patients.csv   # 114 unlabeled rows scored by src/predict.py
│   └── sample_request.json   # 2-row request body for curl
├── requirements.txt
├── pytest.ini
└── .gitignore             # mlflow.db, mlartifacts/, predictions/, .venv/
```
