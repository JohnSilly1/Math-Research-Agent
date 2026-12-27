from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from math_research_agent.learning.features import HashedTextFeatures
from math_research_agent.learning.traces import ProofTransition


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp_neg = math.exp(-value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(value)
    return exp_pos / (1.0 + exp_pos)


@dataclass(slots=True)
class TrainingMetrics:
    examples: int
    epochs: int
    loss: float
    accuracy: float


class LinearValueModel:
    """Hashed logistic value model trained on resolution return targets.

    It predicts probability of eventually resolving the search episode, not truth and not
    a verification level. Unknown/open states are not labelled as mathematical failures.
    """

    def __init__(self, dimensions: int = 512) -> None:
        self.encoder = HashedTextFeatures(dimensions)
        self.weights = [0.0] * dimensions
        self.bias = 0.0

    def predict(self, state: str) -> float:
        return _sigmoid(_dot(self.weights, self.encoder.encode(state)) + self.bias)

    def train(
        self,
        transitions: Iterable[ProofTransition],
        *,
        epochs: int = 25,
        learning_rate: float = 0.05,
        l2: float = 1e-4,
        seed: int = 0,
    ) -> TrainingMetrics:
        examples = list(transitions)
        if not examples:
            raise ValueError("At least one transition is required.")
        if epochs < 1 or learning_rate <= 0 or l2 < 0:
            raise ValueError("Invalid value-model training hyperparameters.")
        rng = random.Random(seed)
        loss = 0.0
        for _ in range(epochs):
            rng.shuffle(examples)
            loss = 0.0
            for example in examples:
                target = (example.return_target + 1.0) / 2.0
                features = self.encoder.encode(example.state)
                prediction = _sigmoid(_dot(self.weights, features) + self.bias)
                error = prediction - target
                loss += -(
                    target * math.log(max(prediction, 1e-12))
                    + (1.0 - target) * math.log(max(1.0 - prediction, 1e-12))
                )
                for index, feature in enumerate(features):
                    if feature:
                        self.weights[index] -= learning_rate * (
                            error * feature + l2 * self.weights[index]
                        )
                self.bias -= learning_rate * error
        correct = sum(
            (self.predict(example.state) >= 0.5)
            == (((example.return_target + 1.0) / 2.0) >= 0.5)
            for example in examples
        )
        return TrainingMetrics(
            examples=len(examples),
            epochs=epochs,
            loss=loss / len(examples),
            accuracy=correct / len(examples),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "model_type": "linear_value_v1",
                    "dimensions": self.encoder.dimensions,
                    "weights": self.weights,
                    "bias": self.bias,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearValueModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_type") != "linear_value_v1":
            raise ValueError("Unsupported value model format.")
        model = cls(int(payload["dimensions"]))
        model.weights = [float(value) for value in payload["weights"]]
        model.bias = float(payload["bias"])
        if len(model.weights) != model.encoder.dimensions:
            raise ValueError("Value model weight dimension mismatch.")
        return model


class LinearPolicyModel:
    """Hashed multiclass policy with mandatory legal-action masking."""

    def __init__(self, action_vocabulary: list[str], dimensions: int = 512) -> None:
        vocabulary = list(dict.fromkeys(action_vocabulary))
        if not vocabulary or any(not action for action in vocabulary):
            raise ValueError("action_vocabulary must contain non-empty unique labels")
        self.actions = vocabulary
        self.encoder = HashedTextFeatures(dimensions)
        self.weights = {action: [0.0] * dimensions for action in vocabulary}
        self.bias = {action: 0.0 for action in vocabulary}

    def probabilities(self, state: str, legal_actions: list[str]) -> dict[str, float]:
        legal = [action for action in dict.fromkeys(legal_actions) if action in self.weights]
        if not legal:
            return {}
        features = self.encoder.encode(state)
        logits = {
            action: _dot(self.weights[action], features) + self.bias[action]
            for action in legal
        }
        max_logit = max(logits.values())
        exps = {action: math.exp(value - max_logit) for action, value in logits.items()}
        total = sum(exps.values())
        return {action: value / total for action, value in exps.items()}

    def train(
        self,
        transitions: Iterable[ProofTransition],
        *,
        epochs: int = 25,
        learning_rate: float = 0.05,
        l2: float = 1e-4,
        seed: int = 0,
    ) -> TrainingMetrics:
        examples = [example for example in transitions if example.action in self.weights]
        if not examples:
            raise ValueError("No transitions use an action from the vocabulary.")
        if epochs < 1 or learning_rate <= 0 or l2 < 0:
            raise ValueError("Invalid policy-model training hyperparameters.")
        rng = random.Random(seed)
        loss = 0.0
        for _ in range(epochs):
            rng.shuffle(examples)
            loss = 0.0
            for example in examples:
                features = self.encoder.encode(example.state)
                legal_actions = example.legal_actions or self.actions
                probabilities = self.probabilities(example.state, legal_actions)
                if example.action not in probabilities:
                    continue
                loss -= math.log(max(probabilities[example.action], 1e-12))
                for action in probabilities:
                    error = probabilities[action] - (1.0 if action == example.action else 0.0)
                    weights = self.weights[action]
                    for index, feature in enumerate(features):
                        if feature:
                            weights[index] -= learning_rate * (
                                error * feature + l2 * weights[index]
                            )
                    self.bias[action] -= learning_rate * error
        correct = 0
        for example in examples:
            probabilities = self.probabilities(
                example.state,
                example.legal_actions or self.actions,
            )
            predicted = max(probabilities, key=probabilities.__getitem__)
            correct += predicted == example.action
        return TrainingMetrics(
            examples=len(examples),
            epochs=epochs,
            loss=loss / len(examples),
            accuracy=correct / len(examples),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "model_type": "linear_policy_v1",
                    "dimensions": self.encoder.dimensions,
                    "actions": self.actions,
                    "weights": self.weights,
                    "bias": self.bias,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearPolicyModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_type") != "linear_policy_v1":
            raise ValueError("Unsupported policy model format.")
        model = cls(list(payload["actions"]), int(payload["dimensions"]))
        model.weights = {
            action: [float(value) for value in payload["weights"][action]]
            for action in model.actions
        }
        model.bias = {action: float(payload["bias"][action]) for action in model.actions}
        if any(len(weights) != model.encoder.dimensions for weights in model.weights.values()):
            raise ValueError("Policy model weight dimension mismatch.")
        return model
