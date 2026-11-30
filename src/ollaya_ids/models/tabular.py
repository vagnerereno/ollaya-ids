from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..metrics import RuntimeStats


@dataclass(frozen=True)
class FittedTabularModel:
    pipeline: Pipeline
    labels: list[str]
    training_seconds: float
    encoded_target: bool = False

    def predict(
        self, frame: pd.DataFrame, *, rowwise: bool = False
    ) -> tuple[np.ndarray, np.ndarray, RuntimeStats]:
        rows = []
        started = perf_counter()
        if rowwise:
            predictions_by_row = []
            for index in range(len(frame)):
                row = frame.iloc[index : index + 1]
                row_started = perf_counter()
                predictions_by_row.append(self.pipeline.predict_proba(row)[0])
                rows.append(perf_counter() - row_started)
            model_probabilities = np.asarray(predictions_by_row)
        else:
            model_probabilities = self.pipeline.predict_proba(frame)
        elapsed = perf_counter() - started

        model = self.pipeline.named_steps["model"]
        if self.encoded_target:
            model_labels = [self.labels[int(index)] for index in model.classes_]
        else:
            model_labels = [str(label) for label in model.classes_]
        predictions = np.asarray(model_labels)[model_probabilities.argmax(axis=1)]
        probability_by_label = {
            label: model_probabilities[:, index] for index, label in enumerate(model_labels)
        }
        probabilities = np.column_stack(
            [probability_by_label.get(label, np.zeros(len(frame))) for label in self.labels]
        )
        return predictions, probabilities, RuntimeStats(len(frame), elapsed, tuple(rows))


def _preprocessor(frame: pd.DataFrame, *, scale_numeric: bool = False) -> ColumnTransformer:
    categorical = frame.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    numeric = [column for column in frame.columns if column not in categorical]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(numeric_steps),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def fit_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    labels: list[str],
    options: dict[str, Any],
    seed: int,
) -> FittedTabularModel:
    model = RandomForestClassifier(
        n_estimators=int(options.get("estimators", 500)),
        min_samples_leaf=int(options.get("min_samples_leaf", 1)),
        max_features=options.get("max_features", "sqrt"),
        n_jobs=int(options.get("jobs", -1)),
        class_weight="balanced_subsample",
        random_state=seed,
    )
    pipeline = Pipeline([("preprocess", _preprocessor(x_train)), ("model", model)])
    started = perf_counter()
    pipeline.fit(x_train, y_train)
    return FittedTabularModel(pipeline, labels, perf_counter() - started)


def _encode_target(target: pd.Series, labels: list[str]) -> pd.Series:
    label_to_index = {label: index for index, label in enumerate(labels)}
    encoded = target.astype(str).map(label_to_index)
    if encoded.isna().any():
        unknown = sorted(set(target.astype(str)) - set(label_to_index))
        raise ValueError(f"Unknown training labels: {', '.join(unknown)}")
    return encoded.astype(int)


def fit_xgboost(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    labels: list[str],
    options: dict[str, Any],
    seed: int,
) -> FittedTabularModel:
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("Install the xgboost extra: pip install -e '.[xgboost]'") from error

    model = XGBClassifier(
        n_estimators=int(options.get("estimators", 700)),
        max_depth=int(options.get("max_depth", 8)),
        learning_rate=float(options.get("learning_rate", 0.08)),
        subsample=float(options.get("subsample", 0.85)),
        colsample_bytree=float(options.get("colsample_bytree", 0.85)),
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        device=options.get("device", "cuda"),
        random_state=seed,
        n_jobs=int(options.get("jobs", -1)),
    )
    pipeline = Pipeline([("preprocess", _preprocessor(x_train)), ("model", model)])
    target = _encode_target(y_train, labels)
    started = perf_counter()
    pipeline.fit(x_train, target)
    return FittedTabularModel(pipeline, labels, perf_counter() - started, encoded_target=True)


def fit_mlp(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    labels: list[str],
    options: dict[str, Any],
    seed: int,
) -> FittedTabularModel:
    model = MLPClassifier(
        hidden_layer_sizes=tuple(options.get("hidden_layers", [64, 32])),
        max_iter=int(options.get("max_iter", 100)),
        early_stopping=True,
        random_state=seed,
    )
    pipeline = Pipeline([
        ("preprocess", _preprocessor(x_train, scale_numeric=True)), ("model", model),
    ])
    target = _encode_target(y_train, labels)
    started = perf_counter()
    pipeline.fit(x_train, target)
    return FittedTabularModel(pipeline, labels, perf_counter() - started, encoded_target=True)
