from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from math_research_agent.core.config import AgentConfig


class ArchitectureProfile(StrEnum):
    """Coherent activation bundles for the agent's major subsystems.

    ``legacy`` preserves the conservative pre-profile behaviour. ``research`` activates the
    complete single-agent research loop. ``maximal`` additionally enables the hypothesis swarm.
    Formal verification remains opt-in because it requires a real Lean runtime.
    """

    LEGACY = "legacy"
    RESEARCH = "research"
    MAXIMAL = "maximal"


_PROFILE_COMPONENTS: dict[ArchitectureProfile, tuple[str, ...]] = {
    ArchitectureProfile.LEGACY: (),
    ArchitectureProfile.RESEARCH: (
        "iterative_refinement",
        "strategy_memory",
        "negative_knowledge",
        "hierarchical_dual_proof_search",
        "lemma_invention",
        "lemma_retrieval",
        "lemma_stress_testing",
        "schema_guidance",
        "personal_mathlib",
        "proof_by_absence",
        "verification_cascade",
        "audit_log",
    ),
    ArchitectureProfile.MAXIMAL: (
        "iterative_refinement",
        "hypothesis_swarm",
        "strategy_memory",
        "negative_knowledge",
        "hierarchical_dual_proof_search",
        "lemma_invention",
        "lemma_retrieval",
        "lemma_stress_testing",
        "schema_guidance",
        "personal_mathlib",
        "proof_by_absence",
        "adversarial_self_debate",
        "verification_cascade",
        "audit_log",
    ),
}


def apply_architecture_profile(
    config: AgentConfig,
    profile: ArchitectureProfile | str,
    *,
    state_dir: str | Path,
) -> AgentConfig:
    """Apply one coherent profile before individual CLI overrides.

    This fixes the previous fragmented feature-flag behaviour where benchmark users could enable
    proof search while strategy memory, negative knowledge, iterative refinement, verification
    cascade, and audit remained silently disabled. Paths are materialized under one state root so
    every persistent subsystem is usable without manual directory creation.
    """

    resolved = ArchitectureProfile(profile)
    root = Path(state_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)

    if resolved is ArchitectureProfile.LEGACY:
        return config.model_copy(update={"architecture_profile": resolved.value})

    updates: dict[str, object] = {
        "architecture_profile": resolved.value,
        "iterative_refinement_enabled": True,
        "strategy_memory_enabled": True,
        "strategy_memory_path": str(root / "strategy_memory.sqlite"),
        "negative_knowledge_enabled": True,
        "negative_knowledge_path": str(root / "negative_knowledge.sqlite"),
        "proof_search_enabled": True,
        "proof_search_mode": "hierarchical-dual",
        "proof_search_lemma_invention_enabled": True,
        "proof_search_lemma_retrieval_enabled": True,
        "proof_search_lemma_stress_testing_enabled": True,
        "proof_search_schema_guidance_enabled": True,
        "personal_mathlib_enabled": True,
        "personal_mathlib_path": str(root / "personal_mathlib.sqlite"),
        "proof_by_absence_enabled": True,
        "proof_by_absence_llm_attacks_enabled": (
            resolved is ArchitectureProfile.MAXIMAL
        ),
        "verification_cascade_enabled": True,
        "audit_enabled": True,
        "audit_log_path": str(root / "audit.jsonl"),
        "swarm_enabled": resolved is ArchitectureProfile.MAXIMAL,
        "swarm_timeout_seconds": 600.0 if resolved is ArchitectureProfile.MAXIMAL else config.swarm_timeout_seconds,
    }
    return config.model_copy(update=updates)


def active_architecture_components(config: AgentConfig) -> list[str]:
    active: list[str] = []
    if config.iterative_refinement_enabled:
        active.append("iterative_refinement")
    if config.swarm_enabled:
        active.append("hypothesis_swarm")
    if config.strategy_memory_enabled:
        active.append("strategy_memory")
    if config.negative_knowledge_enabled:
        active.append("negative_knowledge")
    if config.proof_search_enabled:
        active.append(f"proof_search:{config.proof_search_mode}")
    if config.proof_search_lemma_invention_enabled:
        active.append("lemma_invention")
    if config.proof_search_lemma_retrieval_enabled:
        active.append("lemma_retrieval")
    if config.proof_search_lemma_stress_testing_enabled:
        active.append("lemma_stress_testing")
    if config.proof_search_schema_guidance_enabled:
        active.append("schema_guidance")
    if config.personal_mathlib_enabled:
        active.append("personal_mathlib")
    if config.proof_by_absence_enabled:
        active.append("proof_by_absence")
    if config.proof_by_absence_llm_attacks_enabled:
        active.append("adversarial_self_debate")
    if config.verification_cascade_enabled:
        active.append("verification_cascade")
    if config.audit_enabled:
        active.append("audit_log")
    if config.formal_enabled:
        active.append("formal_backend")
    return active


def profile_integrity(config: AgentConfig) -> tuple[bool, list[str]]:
    profile = ArchitectureProfile(config.architecture_profile)
    expected = set(_PROFILE_COMPONENTS[profile])
    active = set(active_architecture_components(config))
    normalized_active = {
        "hierarchical_dual_proof_search"
        if value == "proof_search:hierarchical-dual"
        else value
        for value in active
    }
    missing = sorted(expected - normalized_active)
    return not missing, missing
