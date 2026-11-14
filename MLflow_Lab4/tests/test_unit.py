"""Fast tests that don't touch MLflow."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import TARGET
from src.data import load_frame, split
from src.register import decide_promotion
from src.tracking import cross_validate, metrics_from_proba
from src.tune import make_model, to_model_params


# ---------- data ----------
def test_label_is_flipped_so_1_means_malignant():
    df = load_frame()
    # the dataset has 212 malignant and 357 benign tumours
    assert df[TARGET].sum() == 212
    assert (df[TARGET] == 0).sum() == 357


def test_column_names_have_no_spaces():
    assert not any(" " in c for c in load_frame().columns)


def test_split_is_80_20_stratified_and_disjoint():
    df = load_frame()
    s = split(df)
    assert len(s.X_train) + len(s.X_test) == len(df)
    assert len(s.X_test) == pytest.approx(0.2 * len(df), abs=1)
    assert set(s.X_train.index).isdisjoint(s.X_test.index)
    assert s.y_train.mean() == pytest.approx(s.y_test.mean(), abs=0.01)


def test_split_is_always_the_same():
    a, b = split(load_frame()), split(load_frame())
    assert a.X_test.index.equals(b.X_test.index)


def test_batch_file_matches_test_features():
    from src.config import BATCH_FILE

    batch = pd.read_csv(BATCH_FILE)
    s = split(load_frame())
    assert TARGET not in batch.columns
    assert list(batch.columns) == list(s.X_test.columns)
    np.testing.assert_allclose(batch.values, s.X_test.values)


# ---------- metrics ----------
def test_metrics_perfect_predictions():
    m = metrics_from_proba([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m["roc_auc"] == 1.0 and m["recall"] == 1.0 and m["accuracy"] == 1.0


def test_cross_validate_returns_out_of_fold_probabilities():
    s = split(load_frame())
    mean, std, oof = cross_validate(LogisticRegression(max_iter=5000), s.X_train, s.y_train)
    assert len(oof) == len(s.y_train)
    assert ((oof >= 0) & (oof <= 1)).all()
    assert 0.9 < mean["roc_auc"] <= 1.0 and std >= 0


# ---------- tuning space ----------
def test_quniform_floats_become_ints():
    p = to_model_params({"family": "hist_gradient_boosting", "max_iter": 100.0,
                         "max_leaf_nodes": 16.0, "min_samples_leaf": 10.0,
                         "learning_rate": 0.1, "l2_regularization": 0.01})
    assert isinstance(p["max_iter"], int) and isinstance(p["learning_rate"], float)


@pytest.mark.parametrize("family", ["logistic_regression", "hist_gradient_boosting"])
def test_make_model_builds_each_family(family):
    params = {"family": family, "C": 1.0, "l1_ratio": 0.5} if family == "logistic_regression" else {
        "family": family, "learning_rate": 0.1, "max_iter": 50, "max_leaf_nodes": 16,
        "min_samples_leaf": 10, "l2_regularization": 0.0}
    s = split(load_frame())
    model = make_model(params).fit(s.X_train, s.y_train)
    assert model.predict(s.X_test).shape == (len(s.X_test),)


# ---------- promotion gate ----------
GOOD = {"roc_auc": 0.995, "recall": 0.95}


def test_first_model_is_promoted_if_recall_ok():
    assert decide_promotion(GOOD, None).promote


def test_low_recall_is_rejected_even_without_champion():
    d = decide_promotion({"roc_auc": 0.999, "recall": 0.80}, None)
    assert not d.promote and "recall" in d.reason


def test_better_auc_is_promoted():
    assert decide_promotion(GOOD, {"roc_auc": 0.990, "recall": 0.95}).promote


@pytest.mark.parametrize("champ_auc", [0.995, 0.999])
def test_equal_or_worse_auc_is_rejected(champ_auc):
    assert not decide_promotion(GOOD, {"roc_auc": champ_auc, "recall": 0.95}).promote


def test_min_gain_is_respected():
    champ = {"roc_auc": 0.990, "recall": 0.95}
    assert not decide_promotion(GOOD, champ, min_gain=0.01).promote
    assert decide_promotion(GOOD, champ, min_gain=0.001).promote
