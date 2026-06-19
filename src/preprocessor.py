"""
preprocessor.py
===============
Feature engineering pipeline:
  - Creates binary label `is_attack`
  - Splits columns into numerical / categorical
  - Fits OneHotEncoder + StandardScaler
  - Persists fitted objects to artifacts/
  - Exposes transform_row() for single-row live inference
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="[PREP] %(message)s")
log = logging.getLogger(__name__)

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
LABEL_CANDIDATES = {"label", "class", "attack_type", "attack", "category", "target"}


def _detect_label_col(df: pd.DataFrame) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in LABEL_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    raise ValueError(f"No label column found among: {df.columns.tolist()}")


class IDSPreprocessor:
    """Stateful preprocessing pipeline (fit once, transform many)."""

    def __init__(self):
        self.encoder: OneHotEncoder | None = None
        self.scaler: StandardScaler | None = None
        self.num_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.feature_cols: list[str] = []
        self.label_col: str = ""
        self.feature_names_out: list[str] = []

    @staticmethod
    def make_binary_label(df: pd.DataFrame, label_col: str) -> pd.Series:
        """Map 'normal' → 0, everything else → 1."""
        return (df[label_col].astype(str).str.lower().str.strip() != "normal").astype(int)

    def fit(self, df: pd.DataFrame) -> "IDSPreprocessor":
        self.label_col = _detect_label_col(df)

        drop_cols = {self.label_col, "difficulty", "is_attack"}
        self.feature_cols = [c for c in df.columns if c not in drop_cols]

        self.cat_cols = []
        self.num_cols = []

        for col in self.feature_cols:
            if df[col].dtype == object or df[col].dtype == 'string':
                self.cat_cols.append(col)
            else:
                try:
                    pd.to_numeric(df[col], errors='raise')
                    if df[col].nunique() < 10:
                        self.cat_cols.append(col)
                    else:
                        self.num_cols.append(col)
                except (ValueError, TypeError):
                    self.cat_cols.append(col)

        log.info("Numerical features (%d): %s", len(self.num_cols), self.num_cols[:6])
        log.info("Categorical features (%d): %s", len(self.cat_cols), self.cat_cols)

        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder.fit(df[self.cat_cols].astype(str))

        self.scaler = StandardScaler()
        self.scaler.fit(df[self.num_cols].fillna(0))

        enc_names = list(self.encoder.get_feature_names_out(self.cat_cols))
        self.feature_names_out = self.num_cols + enc_names

        log.info("Total features after encoding: %d", len(self.feature_names_out))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num_part = self.scaler.transform(df[self.num_cols].fillna(0))
        cat_part = self.encoder.transform(df[self.cat_cols].astype(str))
        return np.hstack([num_part, cat_part])

    def transform_row(self, row: pd.Series) -> np.ndarray:
        df_row = row.to_frame().T
        return self.transform(df_row)

    def save(self):
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        joblib.dump(self, os.path.join(ARTIFACTS_DIR, "preprocessor.pkl"))
        log.info("Preprocessor saved to artifacts/preprocessor.pkl")

    @classmethod
    def load(cls) -> "IDSPreprocessor":
        path = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")
        obj = joblib.load(path)
        log.info("Preprocessor loaded from %s", path)
        return obj


def prepare_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, IDSPreprocessor, pd.DataFrame]:
    """Full preparation pipeline."""
    train_df = train_df.dropna(axis=1, how="all").copy()
    test_df  = test_df.dropna(axis=1, how="all").copy()

    common_cols = [c for c in train_df.columns if c in test_df.columns]
    train_df = train_df[common_cols]
    test_df  = test_df[common_cols]

    prep = IDSPreprocessor()
    label_col = _detect_label_col(train_df)

    y_train = IDSPreprocessor.make_binary_label(train_df, label_col).values
    y_test  = IDSPreprocessor.make_binary_label(test_df,  label_col).values

    log.info("Train label distribution: %s", dict(zip(*np.unique(y_train, return_counts=True))))
    log.info("Test  label distribution: %s", dict(zip(*np.unique(y_test,  return_counts=True))))

    prep.fit(train_df)

    X_train = prep.transform(train_df)
    X_test  = prep.transform(test_df)

    log.info("X_train shape: %s | X_test shape: %s", X_train.shape, X_test.shape)

    prep.save()

    test_df_raw = test_df.copy()
    return X_train, X_test, y_train, y_test, prep, test_df_raw
