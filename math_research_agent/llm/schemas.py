from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, StringConstraints, model_validator

from math_research_agent.core.schemas import (
    DevilAttackVector,
    MathDomain,
    ProblemTaskKind,
    StrictBaseModel,
    VerificationLevel,
)


AsciiIdentifier = Annotated[
    StrictStr,
    StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]*$", min_length=1, max_length=32),
]


class ProblemAnalysisProposal(StrictBaseModel):
    domain: MathDomain
    objects: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    target_claim: str = Field(min_length=1)
    requested_output: str = Field(min_length=1)
    recommended_tools: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)


class StrategyProposal(StrictBaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tools: list[str] = Field(default_factory=list)


class StrategyProposalBatch(StrictBaseModel):
    strategies: list[StrategyProposal] = Field(min_length=1, max_length=8)


class MemoryStrategyHint(StrictBaseModel):
    memory_id: str = Field(min_length=1)
    strategy_name: str = Field(min_length=1)
    strategy_description: str = Field(min_length=1)
    tools: list[str] = Field(default_factory=list)
    verification_level: VerificationLevel
    similarity: float = Field(ge=-1.0, le=1.0)


class FailurePatternHint(StrictBaseModel):
    pattern_id: str = Field(min_length=1)
    claim_kind: str = Field(min_length=1)
    attempted_strategy: str = Field(min_length=1)
    failure_mode: str = Field(min_length=1)
    critic_issue_type: str = Field(min_length=1)
    tools_tried: list[str] = Field(default_factory=list)
    why_it_failed: str = Field(min_length=1)
    avoidance_guidance: str = Field(min_length=1)
    similarity: float = Field(ge=-1.0, le=1.0)


class HypothesisGenerationContext(StrictBaseModel):
    agent_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    focus: str = Field(min_length=1)
    strategy_hints: list[str] = Field(default_factory=list)
    memory_hints: list[MemoryStrategyHint] = Field(default_factory=list)
    negative_hints: list[FailurePatternHint] = Field(default_factory=list)
    avoid_fingerprints: list[str] = Field(default_factory=list)


class StructuredCandidateKind(StrEnum):
    INTEGER_SET = "integer_set"
    FORMULA = "formula"
    FUNCTION_FAMILY_SET = "function_family_set"
    STRUCTURED_CLASSIFICATION = "structured_classification"


class ParameterConstraintProposal(StrictBaseModel):
    expression: str = Field(min_length=1, max_length=500)


class FunctionFamilyProposal(StrictBaseModel):
    function_name: AsciiIdentifier = "g"
    variable: AsciiIdentifier = "x"
    expression: str = Field(min_length=1, max_length=2_000)
    parameters: list[AsciiIdentifier] = Field(default_factory=list, max_length=6)
    constraints: list[ParameterConstraintProposal] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def validate_names(self) -> "FunctionFamilyProposal":
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError("function family parameters must be unique")
        if self.variable in self.parameters:
            raise ValueError("the independent variable cannot also be a family parameter")
        return self


class _StructuredCandidateBase(StrictBaseModel):
    witness: str | None = Field(default=None, max_length=4_000)


class IntegerSetCandidateProposal(_StructuredCandidateBase):
    kind: Literal[StructuredCandidateKind.INTEGER_SET] = StructuredCandidateKind.INTEGER_SET
    # An explicit empty list is the mathematical candidate "no solutions".
    integer_values: list[StrictInt] = Field(max_length=128)


class FormulaCandidateProposal(_StructuredCandidateBase):
    kind: Literal[StructuredCandidateKind.FORMULA] = StructuredCandidateKind.FORMULA
    formula: str = Field(min_length=1, max_length=2_000)


class FunctionFamilySetCandidateProposal(_StructuredCandidateBase):
    kind: Literal[StructuredCandidateKind.FUNCTION_FAMILY_SET] = (
        StructuredCandidateKind.FUNCTION_FAMILY_SET
    )
    # An explicit empty list is admissible and means "no function families".
    function_families: list[FunctionFamilyProposal] = Field(max_length=16)


class StructuredClassificationCandidateProposal(_StructuredCandidateBase):
    kind: Literal[StructuredCandidateKind.STRUCTURED_CLASSIFICATION] = (
        StructuredCandidateKind.STRUCTURED_CLASSIFICATION
    )
    classification_data: dict[str, object]


StructuredCandidateProposal = Annotated[
    IntegerSetCandidateProposal
    | FormulaCandidateProposal
    | FunctionFamilySetCandidateProposal
    | StructuredClassificationCandidateProposal,
    Field(discriminator="kind"),
]


class _StructuredHypothesisBase(StrictBaseModel):
    claim: str = Field(min_length=1)
    proof_obligations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    expected_consequences: list[str] = Field(default_factory=list)
    proposed_proof_route: str = Field(min_length=1)
    tests_to_run: list[str] = Field(default_factory=list)


class StructuredHypothesisProposal(_StructuredHypothesisBase):
    """Broad compatibility schema; production prompts use a task-specific subclass."""

    candidate: StructuredCandidateProposal


class IntegerSetHypothesisProposal(_StructuredHypothesisBase):
    candidate: IntegerSetCandidateProposal


class FormulaHypothesisProposal(_StructuredHypothesisBase):
    candidate: FormulaCandidateProposal


class FunctionFamilyHypothesisProposal(_StructuredHypothesisBase):
    candidate: FunctionFamilySetCandidateProposal


class FindAllHypothesisProposal(_StructuredHypothesisBase):
    # The current deterministic find-all executor verifies explicit finite integer sets only.
    candidate: IntegerSetCandidateProposal


ClassificationCandidateProposal = Annotated[
    IntegerSetCandidateProposal | StructuredClassificationCandidateProposal,
    Field(discriminator="kind"),
]


class ClassificationHypothesisProposal(_StructuredHypothesisBase):
    candidate: ClassificationCandidateProposal


class StructuredHypothesisProposalBatch(StrictBaseModel):
    hypotheses: list[StructuredHypothesisProposal] = Field(min_length=1, max_length=5)


class FindAllHypothesisProposalBatch(StrictBaseModel):
    hypotheses: list[FindAllHypothesisProposal] = Field(min_length=1, max_length=5)


class FormulaHypothesisProposalBatch(StrictBaseModel):
    hypotheses: list[FormulaHypothesisProposal] = Field(min_length=1, max_length=5)


class FunctionFamilyHypothesisProposalBatch(StrictBaseModel):
    hypotheses: list[FunctionFamilyHypothesisProposal] = Field(min_length=1, max_length=5)


class ClassificationHypothesisProposalBatch(StrictBaseModel):
    hypotheses: list[ClassificationHypothesisProposal] = Field(min_length=1, max_length=5)


StructuredHypothesisBatch = (
    StructuredHypothesisProposalBatch
    | FindAllHypothesisProposalBatch
    | FormulaHypothesisProposalBatch
    | FunctionFamilyHypothesisProposalBatch
    | ClassificationHypothesisProposalBatch
)


def structured_hypothesis_batch_model(
    task_kind: ProblemTaskKind,
) -> type[
    StructuredHypothesisProposalBatch
    | FindAllHypothesisProposalBatch
    | FormulaHypothesisProposalBatch
    | FunctionFamilyHypothesisProposalBatch
    | ClassificationHypothesisProposalBatch
]:
    """Return the narrowest JSON contract supported by the deterministic executor."""

    if task_kind is ProblemTaskKind.FUNCTIONAL_EQUATION:
        return FunctionFamilyHypothesisProposalBatch
    if task_kind in {ProblemTaskKind.OPTIMIZE_MIN, ProblemTaskKind.OPTIMIZE_MAX}:
        return FormulaHypothesisProposalBatch
    if task_kind is ProblemTaskKind.FIND_ALL:
        return FindAllHypothesisProposalBatch
    if task_kind is ProblemTaskKind.CLASSIFY:
        return ClassificationHypothesisProposalBatch
    return StructuredHypothesisProposalBatch


class HypothesisProposal(StrictBaseModel):
    claim: str = Field(min_length=1)
    candidate_answer: str | None = None
    candidate_kind: str | None = None
    proof_obligations: list[str] = Field(default_factory=list)
    witness: str | None = None
    structured_data: dict[str, object] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    expected_consequences: list[str] = Field(default_factory=list)
    proposed_proof_route: str = Field(min_length=1)
    tests_to_run: list[str] = Field(default_factory=list)


class HypothesisProposalBatch(StrictBaseModel):
    hypotheses: list[HypothesisProposal] = Field(min_length=1, max_length=5)


class DevilAdvocateAttackProposal(StrictBaseModel):
    attack_vector: DevilAttackVector
    attack_hypothesis: str = Field(min_length=1, max_length=2_000)
    refutation_obligation: str = Field(min_length=1, max_length=2_000)


class DevilAdvocateAttackBatch(StrictBaseModel):
    attacks: list[DevilAdvocateAttackProposal] = Field(min_length=1, max_length=5)


class ConciseDevilAdvocateAttackProposal(StrictBaseModel):
    """One bounded adversarial attack for the paid PBAE side channel.

    The deterministic arena already supplies the standard five attack vectors.  The LLM is asked
    for only one compact, non-voting challenge, so it cannot spend a long reasoning budget on a
    batch that is later truncated.
    """

    attack_vector: DevilAttackVector
    attack_hypothesis: str = Field(min_length=1, max_length=320)
    refutation_obligation: str = Field(min_length=1, max_length=320)
