"""Load the Breast Cancer Wisconsin (Diagnostic) data and split it.

scikit-learn ships the dataset, so nothing is downloaded. In scikit-learn the
label is 0 = malignant, 1 = benign; we flip it so that 1 = malignant, which makes
"recall" mean "share of cancers we caught".

Run `python -m src.data` to rebuild data/new_patients.csv, the unlabeled batch
that src/predict.py scores.
"""
from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import BATCH_FILE, SEED, TARGET


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_frame() -> pd.DataFrame:
    raw = load_breast_cancer(as_frame=True)
    df = raw.data.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    df[TARGET] = (1 - raw.target).astype(int)
    return df


def split(df: pd.DataFrame) -> Splits:
    """Stratified 80 / 20 train / test split, always with the same seed.

    Model comparison and tuning use 5-fold cross-validation inside the training
    set; the test set is only touched by the promotion gate in src/register.py.
    The seed is fixed on purpose: the gate is only fair if every model was
    trained on the same rows and none of them saw the test set.
    """
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    return Splits(X_train, X_test, y_train, y_test)


def make_batch_file() -> None:
    """Write the test features, without labels, as the 'new patients' batch."""
    s = split(load_frame())
    BATCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    s.X_test.reset_index(drop=True).to_csv(BATCH_FILE, index=False)
    print(f"wrote {len(s.X_test)} rows to {BATCH_FILE}")


if __name__ == "__main__":
    make_batch_file()
