from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Protocol

from math_research_agent.learning.features import HashedTextFeatures


class LeanErrorKind(StrEnum):
    NONE = "none"
    TYPE_MISMATCH = "type_mismatch"
    UNKNOWN_IDENTIFIER = "unknown_identifier"
    UNSOLVED_GOALS = "unsolved_goals"
    TACTIC_FAILED = "tactic_failed"
    PARSE_ERROR = "parse_error"
    TIMEOUT = "timeout"
    ENVIRONMENT = "environment"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class LeanAttemptExample:
    state: str
    tactic: str
    accepted: bool
    stderr: str = ""
    error_kind: LeanErrorKind = LeanErrorKind.NONE

    @property
    def target(self) -> float:
        return 0.0 if self.accepted else 1.0


@dataclass(frozen=True, slots=True)
class LeanCriticTrainingMetrics:
    examples: int
    epochs: int
    loss: float
    accuracy: float


class LeanRiskModel(Protocol):
    training_examples: int

    def predict_error(self, state: str, tactic: str) -> float: ...


class LeanErrorClassifier:
    @staticmethod
    def classify(stderr: str, *, accepted: bool) -> LeanErrorKind:
        if accepted:
            return LeanErrorKind.NONE
        text = stderr.casefold()
        patterns = (
            (LeanErrorKind.TYPE_MISMATCH, ("type mismatch", "application type mismatch")),
            (LeanErrorKind.UNKNOWN_IDENTIFIER, ("unknown identifier", "unknown constant")),
            (LeanErrorKind.UNSOLVED_GOALS, ("unsolved goals", "no goals to be solved")),
            (LeanErrorKind.TACTIC_FAILED, ("tactic", "failed", "did not make progress")),
            (LeanErrorKind.PARSE_ERROR, ("unexpected token", "parser", "expected")),
            (LeanErrorKind.TIMEOUT, ("timed out", "timeout")),
            (LeanErrorKind.ENVIRONMENT, ("environment unavailable", "not found on path")),
        )
        for kind, needles in patterns:
            if all(needle in text for needle in needles[:1]) or any(needle in text for needle in needles):
                return kind
        return LeanErrorKind.OTHER


class LeanCriticMLP:
    """Small CPU MLP predicting Lean rejection probability.

    The model is a search-cost heuristic only. A high score may lower a tactic prior or defer a
    candidate, but it never proves a branch invalid and never changes a mathematical verdict.
    """

    def __init__(
        self,
        *,
        dimensions: int = 512,
        hidden_units: int = 32,
        seed: int = 0,
    ) -> None:
        if dimensions < 32 or hidden_units < 4:
            raise ValueError("Lean critic dimensions/hidden_units are too small.")
        self.encoder = HashedTextFeatures(dimensions)
        self.hidden_units = hidden_units
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(dimensions)
        self.hidden_weights = [
            [rng.uniform(-scale, scale) for _ in range(dimensions)]
            for _ in range(hidden_units)
        ]
        self.hidden_bias = [0.0] * hidden_units
        self.output_weights = [rng.uniform(-0.05, 0.05) for _ in range(hidden_units)]
        self.output_bias = 0.0
        self.training_examples = 0

    def predict_error(self, state: str, tactic: str) -> float:
        features = self._features(state, tactic)
        hidden = [
            _tanh(_dot(weights, features) + bias)
            for weights, bias in zip(self.hidden_weights, self.hidden_bias, strict=True)
        ]
        return _sigmoid(_dot(self.output_weights, hidden) + self.output_bias)

    def train(
        self,
        examples: Iterable[LeanAttemptExample],
        *,
        epochs: int = 20,
        learning_rate: float = 0.02,
        l2: float = 1e-5,
        seed: int = 0,
    ) -> LeanCriticTrainingMetrics:
        data = list(examples)
        if not data:
            raise ValueError("At least one Lean attempt is required.")
        if epochs < 1 or learning_rate <= 0 or l2 < 0:
            raise ValueError("Invalid Lean critic training hyperparameters.")
        rng = random.Random(seed)
        loss = 0.0
        for _ in range(epochs):
            rng.shuffle(data)
            loss = 0.0
            for example in data:
                x = self._features(example.state, example.tactic)
                hidden_pre = [
                    _dot(weights, x) + bias
                    for weights, bias in zip(self.hidden_weights, self.hidden_bias, strict=True)
                ]
                hidden = [_tanh(value) for value in hidden_pre]
                prediction = _sigmoid(_dot(self.output_weights, hidden) + self.output_bias)
                target = example.target
                loss += -(
                    target * math.log(max(prediction, 1e-12))
                    + (1.0 - target) * math.log(max(1.0 - prediction, 1e-12))
                )
                output_error = prediction - target
                old_output = list(self.output_weights)
                for unit in range(self.hidden_units):
                    self.output_weights[unit] -= learning_rate * (
                        output_error * hidden[unit] + l2 * self.output_weights[unit]
                    )
                self.output_bias -= learning_rate * output_error
                for unit in range(self.hidden_units):
                    hidden_error = output_error * old_output[unit] * (1.0 - hidden[unit] ** 2)
                    weights = self.hidden_weights[unit]
                    for index, feature in enumerate(x):
                        if feature:
                            weights[index] -= learning_rate * (
                                hidden_error * feature + l2 * weights[index]
                            )
                    self.hidden_bias[unit] -= learning_rate * hidden_error
        self.training_examples += len(data)
        correct = sum(
            (self.predict_error(item.state, item.tactic) >= 0.5) == (not item.accepted)
            for item in data
        )
        return LeanCriticTrainingMetrics(
            examples=len(data),
            epochs=epochs,
            loss=loss / len(data),
            accuracy=correct / len(data),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "model_type": "lean_critic_mlp_v1",
                    "dimensions": self.encoder.dimensions,
                    "hidden_units": self.hidden_units,
                    "hidden_weights": self.hidden_weights,
                    "hidden_bias": self.hidden_bias,
                    "output_weights": self.output_weights,
                    "output_bias": self.output_bias,
                    "training_examples": self.training_examples,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "LeanCriticMLP":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_type") != "lean_critic_mlp_v1":
            raise ValueError("Unsupported Lean critic format.")
        model = cls(
            dimensions=int(payload["dimensions"]),
            hidden_units=int(payload["hidden_units"]),
        )
        model.hidden_weights = [
            [float(value) for value in row] for row in payload["hidden_weights"]
        ]
        model.hidden_bias = [float(value) for value in payload["hidden_bias"]]
        model.output_weights = [float(value) for value in payload["output_weights"]]
        model.output_bias = float(payload["output_bias"])
        model.training_examples = int(payload.get("training_examples", 0))
        if len(model.hidden_weights) != model.hidden_units:
            raise ValueError("Lean critic hidden-unit mismatch.")
        if any(len(row) != model.encoder.dimensions for row in model.hidden_weights):
            raise ValueError("Lean critic feature dimension mismatch.")
        return model

    def _features(self, state: str, tactic: str) -> list[float]:
        return self.encoder.encode(f"STATE\n{state}\nTACTIC\n{tactic}")


class LeanCriticGate:
    """Convert rejection probability into safe search guidance."""

    def __init__(
        self,
        model: LeanRiskModel,
        *,
        defer_threshold: float = 0.90,
        minimum_training_examples: int = 100,
        prior_floor: float = 0.02,
    ) -> None:
        if not 0.5 <= defer_threshold <= 1.0:
            raise ValueError("defer_threshold must be in [0.5, 1]")
        self.model = model
        self.defer_threshold = defer_threshold
        self.minimum_training_examples = max(1, minimum_training_examples)
        self.prior_floor = max(0.0, min(1.0, prior_floor))

    def risk(self, state: str, tactic: str) -> float:
        return max(0.0, min(1.0, float(self.model.predict_error(state, tactic))))

    def adjusted_prior(self, state: str, tactic: str, prior: float) -> float:
        risk = self.risk(state, tactic)
        return max(self.prior_floor, max(0.0, prior) * (1.0 - risk))

    def should_defer(self, state: str, tactic: str) -> bool:
        return (
            self.model.training_examples >= self.minimum_training_examples
            and self.risk(state, tactic) >= self.defer_threshold
        )


def load_lean_attempts(paths: Iterable[str | Path]) -> list[LeanAttemptExample]:
    examples: list[LeanAttemptExample] = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            candidate = _extract_attempt(payload)
            if candidate is not None:
                examples.append(candidate)
    return examples


def _extract_attempt(payload: dict[str, object]) -> LeanAttemptExample | None:
    if payload.get("event_type") == "lean_tactic_attempt" and isinstance(payload.get("payload"), dict):
        payload = payload["payload"]  # type: ignore[assignment]
    state = payload.get("state")
    tactic = payload.get("tactic")
    accepted = payload.get("accepted")
    if not isinstance(state, str) or not isinstance(tactic, str) or not isinstance(accepted, bool):
        return None
    stderr = str(payload.get("stderr", ""))
    return LeanAttemptExample(
        state=state,
        tactic=tactic,
        accepted=accepted,
        stderr=stderr,
        error_kind=LeanErrorClassifier.classify(stderr, accepted=accepted),
    )


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp_neg = math.exp(-value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(value)
    return exp_pos / (1.0 + exp_pos)


def _tanh(value: float) -> float:
    return math.tanh(max(-20.0, min(20.0, value)))
