from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import requests

from ..metrics import RuntimeStats
from ..state import decision_question, row_to_state


@dataclass(frozen=True)
class DecisionApiConfig:
    base_url: str
    endpoint: str
    api_key: str
    model: str
    timeout_seconds: float = 60.0
    state_precision: int = 6


class DecisionApiClassifier:
    def __init__(
        self, config: DecisionApiConfig, features: Iterable[str], labels: list[str],
        *, instruction: str = "original", descriptions: str = "full",
    ):
        self.config = config
        self.features = list(features)
        self.labels = labels
        self.question = decision_question(instruction, descriptions)
        self.session = requests.Session()
        if config.api_key:
            self.session.headers["Authorization"] = f"Bearer {config.api_key}"

    def _predict_one(self, row: pd.Series) -> tuple[str, list[float], dict[str, Any]]:
        payload = {
            "model": self.config.model,
            "state": row_to_state(row, self.features, self.config.state_precision),
            "questions": self.question,
        }
        response = self.session.post(
            f"{self.config.base_url.rstrip('/')}/{self.config.endpoint.lstrip('/')}",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        answer = body["answers"]["attack_type"]
        probabilities = answer["probabilities"]
        if answer["choice"] not in self.labels or set(probabilities) != set(self.labels):
            raise ValueError("Decision API returned classes different from the experiment labels.")
        values = [float(probabilities[label]) for label in self.labels]
        total = sum(values)
        if total <= 0 or not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Decision API returned an invalid probability distribution.")
        values = [value / total for value in values]
        return str(answer["choice"]), values, body

    def predict(
        self, frame: pd.DataFrame
    ) -> tuple[list[str], np.ndarray, RuntimeStats, list[dict[str, Any]]]:
        predictions: list[str] = []
        probabilities: list[list[float]] = []
        raw_responses: list[dict[str, Any]] = []
        row_seconds: list[float] = []
        started = perf_counter()
        for _, row in frame.iterrows():
            row_started = perf_counter()
            prediction, distribution, response = self._predict_one(row)
            row_seconds.append(perf_counter() - row_started)
            predictions.append(prediction)
            probabilities.append(distribution)
            raw_responses.append(response)
        elapsed = perf_counter() - started
        return (
            predictions,
            np.asarray(probabilities),
            RuntimeStats(len(frame), elapsed, tuple(row_seconds)),
            raw_responses,
        )
