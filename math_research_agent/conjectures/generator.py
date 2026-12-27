from __future__ import annotations

import hashlib
import itertools
import random
import time
from dataclasses import dataclass
from typing import Iterable

import sympy as sp

from math_research_agent.conjectures.schemas import ConjectureCandidate, ConjectureKind


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    seed: int = 0
    max_depth: int = 4
    max_operations: int = 30
    max_abs_integer: int = 7
    max_abs_exponent: int = 5
    allow_division: bool = True
    allow_transcendentals: bool = False
    generation_timeout_seconds: float = 30.0
    max_candidates: int = 100
    numeric_precision: int = 80
    numeric_tolerance_digits: int = 40

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if self.max_operations < 1:
            raise ValueError("max_operations must be >= 1")
        if self.max_abs_integer < 1:
            raise ValueError("max_abs_integer must be >= 1")
        if self.max_abs_exponent < 2:
            raise ValueError("max_abs_exponent must be >= 2")
        if self.generation_timeout_seconds <= 0:
            raise ValueError("generation_timeout_seconds must be > 0")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if self.numeric_precision < 30:
            raise ValueError("numeric_precision must be >= 30")
        if not 5 <= self.numeric_tolerance_digits < self.numeric_precision:
            raise ValueError("numeric_tolerance_digits must be between 5 and precision - 1")


class ConjectureGenerator:
    """Generate bounded expressions and discover exact or numeric coincidences.

    The implementation intentionally avoids unbounded ``simplify`` over arbitrary trees.
    Every expression is capped by depth and operation count, generation is reproducible,
    and numeric coincidences are checked at several rational points without converting to
    binary ``float``.
    """

    def __init__(
        self,
        config: GeneratorConfig | None = None,
        *,
        variable: sp.Symbol | None = None,
    ) -> None:
        self.config = config or GeneratorConfig()
        self.variable = variable or sp.Symbol("x")
        self._rng = random.Random(self.config.seed)
        self._terminals: tuple[sp.Expr, ...] = (
            self.variable,
            sp.Integer(0),
            sp.Integer(1),
            sp.Integer(-1),
            sp.Integer(2),
            sp.Integer(3),
            sp.Rational(1, 2),
            sp.Rational(1, 3),
        )

    def random_expression(self, depth: int | None = None) -> sp.Expr:
        target_depth = self.config.max_depth if depth is None else depth
        if target_depth < 0:
            raise ValueError("depth must be >= 0")
        for _ in range(50):
            expression = self._build(target_depth)
            if int(sp.count_ops(expression, visual=False)) <= self.config.max_operations:
                return expression
        return self._rng.choice(self._terminals)

    def generate_expressions(self, count: int) -> list[sp.Expr]:
        if count < 1:
            raise ValueError("count must be >= 1")
        deadline = time.monotonic() + self.config.generation_timeout_seconds
        expressions: list[sp.Expr] = []
        seen: set[str] = set()
        while len(expressions) < count and time.monotonic() < deadline:
            expression = self.random_expression(self._rng.randint(1, self.config.max_depth))
            key = sp.srepr(expression)
            if key in seen:
                continue
            seen.add(key)
            expressions.append(expression)
        return expressions

    def discover(
        self,
        *,
        expression_count: int = 2_000,
        include_numeric_coincidences: bool = False,
    ) -> list[ConjectureCandidate]:
        return self.discover_from_expressions(
            self.generate_expressions(expression_count),
            include_numeric_coincidences=include_numeric_coincidences,
        )

    def discover_from_expressions(
        self,
        expressions: Iterable[sp.Expr],
        *,
        include_numeric_coincidences: bool = False,
    ) -> list[ConjectureCandidate]:
        materialized = list(expressions)
        candidates = self._rewrite_identity_candidates(materialized)
        if len(candidates) < self.config.max_candidates:
            candidates.extend(
                self._exact_identity_candidates(materialized)[: self.config.max_candidates - len(candidates)]
            )
        if include_numeric_coincidences and len(candidates) < self.config.max_candidates:
            candidates.extend(
                self._numeric_coincidence_candidates(
                    materialized,
                    remaining=self.config.max_candidates - len(candidates),
                )
            )
        return candidates[: self.config.max_candidates]

    def _build(self, depth: int) -> sp.Expr:
        if depth <= 0 or self._rng.random() < 0.25:
            if self._rng.random() < 0.35:
                return sp.Integer(
                    self._rng.randint(-self.config.max_abs_integer, self.config.max_abs_integer)
                )
            return self._rng.choice(self._terminals)

        operations = ["add", "sub", "mul", "pow"]
        if self.config.allow_division:
            operations.append("div")
        if self.config.allow_transcendentals:
            operations.extend(["sin", "cos"])
        operation = self._rng.choice(operations)

        if operation in {"sin", "cos"}:
            operand = self._build(depth - 1)
            return sp.sin(operand) if operation == "sin" else sp.cos(operand)

        left = self._build(depth - 1)
        if operation == "pow":
            exponent = self._rng.randint(2, self.config.max_abs_exponent)
            return sp.Pow(left, exponent, evaluate=True)

        right = self._build(depth - 1)
        if operation == "add":
            return sp.Add(left, right, evaluate=True)
        if operation == "sub":
            return sp.Add(left, -right, evaluate=True)
        if operation == "mul":
            return sp.Mul(left, right, evaluate=True)
        if operation == "div":
            if right == 0 or right.is_zero is True:
                right = sp.Integer(1)
            return sp.cancel(left / right)
        raise AssertionError(f"Unknown operation {operation!r}")

    def _rewrite_identity_candidates(
        self,
        expressions: Iterable[sp.Expr],
    ) -> list[ConjectureCandidate]:
        results: list[ConjectureCandidate] = []
        seen_pairs: set[tuple[str, str]] = set()
        for expression in expressions:
            if len(results) >= self.config.max_candidates:
                break
            transforms = [
                sp.expand(expression),
                sp.factor(expression),
                sp.cancel(sp.together(expression)),
            ]
            if self.config.allow_transcendentals:
                transforms.extend([sp.expand_trig(expression), sp.trigsimp(expression)])
            for transformed in transforms:
                if expression == transformed or sp.srepr(expression) == sp.srepr(transformed):
                    continue
                if int(sp.count_ops(transformed, visual=False)) > self.config.max_operations * 3:
                    continue
                pair_key = tuple(sorted((sp.srepr(expression), sp.srepr(transformed))))
                if pair_key in seen_pairs:
                    continue
                difference = self._canonical(expression - transformed)
                if difference != 0:
                    continue
                seen_pairs.add(pair_key)
                results.append(
                    self._candidate(
                        ConjectureKind.EXACT_IDENTITY,
                        expression,
                        transformed,
                        difference,
                        exact=True,
                    )
                )
                if len(results) >= self.config.max_candidates:
                    break
        return results

    def _exact_identity_candidates(
        self,
        expressions: Iterable[sp.Expr],
    ) -> list[ConjectureCandidate]:
        buckets: dict[str, list[sp.Expr]] = {}
        deadline = time.monotonic() + self.config.generation_timeout_seconds
        for expression in expressions:
            if time.monotonic() >= deadline:
                break
            normalized = self._canonical(expression)
            buckets.setdefault(sp.srepr(normalized), []).append(expression)

        results: list[ConjectureCandidate] = []
        seen_pairs: set[tuple[str, str]] = set()
        for group in buckets.values():
            if len(group) < 2:
                continue
            for left, right in itertools.combinations(group[:12], 2):
                if len(results) >= self.config.max_candidates:
                    return results
                if left == right or sp.srepr(left) == sp.srepr(right):
                    continue
                pair_key = tuple(sorted((sp.srepr(left), sp.srepr(right))))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                difference = self._canonical(left - right)
                if difference != 0:
                    continue
                results.append(
                    self._candidate(
                        ConjectureKind.EXACT_IDENTITY,
                        left,
                        right,
                        difference,
                        exact=True,
                    )
                )
        return results

    def _numeric_coincidence_candidates(
        self,
        expressions: list[sp.Expr],
        *,
        remaining: int,
    ) -> list[ConjectureCandidate]:
        sample_points = [
            sp.Rational(-3, 2),
            sp.Rational(-1, 2),
            sp.Rational(1, 3),
            sp.Rational(2, 3),
            sp.Rational(5, 4),
        ]
        buckets: dict[tuple[str, ...], list[sp.Expr]] = {}
        for expression in expressions:
            signature = self._numeric_signature(expression, sample_points)
            if signature is None:
                continue
            buckets.setdefault(signature, []).append(expression)

        results: list[ConjectureCandidate] = []
        for signature, group in buckets.items():
            if len(group) < 2:
                continue
            for left, right in itertools.combinations(group[:8], 2):
                if len(results) >= remaining:
                    return results
                difference = self._canonical(left - right)
                if difference == 0:
                    continue
                results.append(
                    self._candidate(
                        ConjectureKind.NUMERIC_COINCIDENCE,
                        left,
                        right,
                        difference,
                        exact=False,
                        signature=signature,
                        sample_points=sample_points,
                    )
                )
        return results

    def _numeric_signature(
        self,
        expression: sp.Expr,
        sample_points: list[sp.Rational],
    ) -> tuple[str, ...] | None:
        signature: list[str] = []
        digits = self.config.numeric_tolerance_digits
        for point in sample_points:
            try:
                value = sp.N(expression.subs(self.variable, point), self.config.numeric_precision)
            except Exception:
                return None
            if value.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or value.is_real is False:
                return None
            try:
                rounded = sp.N(value, digits)
            except Exception:
                return None
            signature.append(str(rounded))
        return tuple(signature)

    def _canonical(self, expression: sp.Expr) -> sp.Expr:
        # ``cancel`` and ``together`` are predictable for the default rational grammar.
        # Transcendental mode additionally uses trigsimp, still under the operation cap.
        if int(sp.count_ops(expression, visual=False)) > self.config.max_operations * 3:
            return expression
        normalized = sp.cancel(sp.together(expression))
        if self.config.allow_transcendentals:
            normalized = sp.trigsimp(normalized)
        return normalized

    def _candidate(
        self,
        kind: ConjectureKind,
        left: sp.Expr,
        right: sp.Expr,
        difference: sp.Expr,
        *,
        exact: bool,
        signature: tuple[str, ...] = (),
        sample_points: list[sp.Rational] | None = None,
    ) -> ConjectureCandidate:
        digest = hashlib.sha256(
            f"{kind.value}\0{sp.srepr(left)}\0{sp.srepr(right)}".encode("utf-8")
        ).hexdigest()[:16]
        return ConjectureCandidate(
            id=f"C-{digest}",
            kind=kind,
            expression_left=sp.sstr(left),
            expression_right=sp.sstr(right),
            normalized_difference=sp.sstr(difference),
            exact_symbolic_check=exact,
            numeric_signature=list(signature),
            sample_points=[str(point) for point in (sample_points or [])],
            complexity_left=int(sp.count_ops(left, visual=False)),
            complexity_right=int(sp.count_ops(right, visual=False)),
            metadata={
                "seed": self.config.seed,
                "variable": self.variable.name,
                "generator": "bounded-typed-grammar-v1",
            },
            caution=(
                "Exact symbolic identity candidate; this does not establish novelty."
                if exact
                else (
                    "Numeric coincidence at several points only; it is not an identity "
                    "and must not be used as proof evidence."
                )
            ),
        )
