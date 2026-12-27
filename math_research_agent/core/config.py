from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict, Field, model_validator

from math_research_agent.core.schemas import VerificationLevel


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture_profile: str = Field(
        default="legacy", pattern="^(legacy|research|maximal)$"
    )

    brute_force_min: int = -100
    brute_force_max: int = 100
    base_margin: float = Field(default=0.20, gt=0.0)
    decay_factor: float = Field(default=0.95, gt=0.0, le=1.0)
    min_evidence_for_deprecation: int = Field(default=3, ge=1)
    symbolic_proof_sufficient: bool = False
    tool_timeout_seconds: float = Field(default=5.0, gt=0.0)
    max_symbolic_modulus: int = Field(default=500, ge=1)

    llm_enabled: bool = False
    llm_hypothesis_min: int = Field(default=3, ge=1, le=5)
    llm_hypothesis_max: int = Field(default=5, ge=1, le=5)

    formal_enabled: bool = False
    formal_tool_timeout_seconds: float = Field(default=120.0, gt=0.0)

    iterative_refinement_enabled: bool = False
    max_iterations: int = Field(default=3, ge=1)
    max_experiments: int = Field(default=100, ge=1)
    max_run_seconds: float = Field(default=300.0, gt=0.0)

    swarm_enabled: bool = False
    swarm_agent_count: int = Field(default=3, ge=2, le=8)
    swarm_max_concurrent: int = Field(default=3, ge=1, le=8)
    swarm_hypotheses_per_agent: int = Field(default=1, ge=1, le=3)
    swarm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    swarm_reasoning_effort: str = Field(
        default="medium", pattern="^(inherit|low|medium|high|max)$"
    )
    swarm_max_candidates: int = Field(default=12, ge=2, le=24)

    strategy_memory_enabled: bool = False
    strategy_memory_path: str = ":memory:"
    strategy_memory_top_k: int = Field(default=5, ge=1, le=25)
    strategy_memory_candidate_limit: int = Field(default=500, ge=1, le=100_000)
    strategy_memory_min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    strategy_memory_min_write_level: VerificationLevel = VerificationLevel.SYMBOLIC
    memory_embedding_backend: str = Field(default="hash", pattern="^(hash|sentence-transformer)$")
    memory_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    negative_knowledge_enabled: bool = False
    negative_knowledge_path: str = ":memory:"
    negative_knowledge_top_k: int = Field(default=5, ge=1, le=25)
    negative_knowledge_candidate_limit: int = Field(default=500, ge=1, le=100_000)
    negative_knowledge_min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)

    proof_search_enabled: bool = False
    proof_search_mode: str = Field(
        default="single",
        pattern="^(single|dual|hierarchical|hierarchical-dual)$",
    )
    proof_search_lemma_invention_enabled: bool = False
    proof_search_lemma_retrieval_enabled: bool = True
    proof_search_lemma_retrieval_top_k: int = Field(default=4, ge=1, le=64)
    proof_search_lemma_stress_testing_enabled: bool = True
    proof_search_schema_guidance_enabled: bool = True
    proof_search_schema_top_k: int = Field(default=4, ge=1, le=64)
    proof_search_max_sketch_revisions: int = Field(default=1, ge=0, le=20)
    personal_mathlib_enabled: bool = False
    personal_mathlib_path: str = ":memory:"
    proof_search_iterations: int = Field(default=128, ge=1, le=100_000)
    proof_search_max_nodes: int = Field(default=2_000, ge=1, le=1_000_000)
    proof_search_max_edges: int = Field(default=8_000, ge=1, le=4_000_000)
    proof_search_max_depth: int = Field(default=32, ge=1, le=1_000)
    proof_search_timeout_seconds: float = Field(default=10.0, gt=0.0)
    proof_search_max_actions_per_node: int = Field(default=16, ge=1, le=256)
    proof_search_c_puct: float = Field(default=1.25, ge=0.0)
    proof_search_discount: float = Field(default=0.99, gt=0.0, le=1.0)
    proof_search_random_seed: int = 0
    proof_search_max_modulus: int = Field(default=128, ge=1, le=10_000)

    proof_by_absence_enabled: bool = False
    proof_by_absence_attack_count: int = Field(default=5, ge=1, le=12)
    proof_by_absence_llm_attacks_enabled: bool = False
    proof_by_absence_llm_reasoning_effort: str = Field(
        default="low", pattern="^(low|medium|high|max)$"
    )
    proof_by_absence_llm_max_tokens: int = Field(default=768, ge=256)
    proof_by_absence_llm_timeout_seconds: float = Field(default=120.0, gt=0.0)
    proof_by_absence_timeout_seconds: float = Field(default=10.0, gt=0.0)
    proof_by_absence_cost_units: int = Field(default=10, ge=1)
    proof_by_absence_max_modulus: int = Field(default=64, ge=2, le=10_000)
    proof_by_absence_max_substitutions: int = Field(default=24, ge=1, le=512)
    proof_by_absence_closure_backends_enabled: bool = True
    proof_by_absence_groebner_enabled: bool = True
    proof_by_absence_smt_enabled: bool = True
    proof_by_absence_solver_timeout_seconds: float = Field(default=3.0, gt=0.0, le=120.0)

    verification_cascade_enabled: bool = False
    compute_budget_units: int = Field(default=500, ge=1)
    budget_evi_threshold: float = Field(default=0.0005, ge=0.0)
    budget_exploration_epsilon: float = Field(default=0.10, ge=0.0, le=1.0)
    budget_ucb_coefficient: float = Field(default=0.05, ge=0.0)
    budget_random_seed: int = 0
    counterexample_cost_units: int = Field(default=1, ge=1)
    critic_cost_units: int = Field(default=2, ge=1)
    bounded_cost_units: int = Field(default=5, ge=1)
    symbolic_cost_units: int = Field(default=20, ge=1)
    formal_cost_units: int = Field(default=100, ge=1)
    formal_min_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    cascade_require_symbolic_before_formal: bool = True

    audit_enabled: bool = False
    audit_log_path: str | None = None
    audit_fail_closed: bool = False
    audit_buffer_size: int = Field(default=1, ge=1, le=10_000)
    audit_fsync: bool = False

    @model_validator(mode="after")
    def validate_ranges(self) -> AgentConfig:
        if self.brute_force_min > self.brute_force_max:
            raise ValueError("brute_force_min must be <= brute_force_max")
        if self.llm_hypothesis_min > self.llm_hypothesis_max:
            raise ValueError("llm_hypothesis_min must be <= llm_hypothesis_max")
        if self.swarm_max_concurrent > self.swarm_agent_count:
            raise ValueError("swarm_max_concurrent must be <= swarm_agent_count")
        return self

    @classmethod
    def from_env(cls) -> AgentConfig:
        return cls(
            brute_force_min=int(os.getenv("MRA_BRUTE_FORCE_MIN", "-100")),
            brute_force_max=int(os.getenv("MRA_BRUTE_FORCE_MAX", "100")),
            base_margin=float(os.getenv("MRA_BASE_MARGIN", "0.20")),
            decay_factor=float(os.getenv("MRA_DECAY_FACTOR", "0.95")),
            min_evidence_for_deprecation=int(
                os.getenv("MRA_MIN_EVIDENCE_FOR_DEPRECATION", "3")
            ),
            symbolic_proof_sufficient=os.getenv("MRA_SYMBOLIC_PROOF_SUFFICIENT", "0")
            == "1",
            tool_timeout_seconds=float(os.getenv("MRA_TOOL_TIMEOUT_SECONDS", "5.0")),
            max_symbolic_modulus=int(os.getenv("MRA_MAX_SYMBOLIC_MODULUS", "500")),
            llm_enabled=os.getenv("MRA_LLM_ENABLED", "0") == "1",
            llm_hypothesis_min=int(os.getenv("MRA_LLM_HYPOTHESIS_MIN", "3")),
            llm_hypothesis_max=int(os.getenv("MRA_LLM_HYPOTHESIS_MAX", "5")),
            formal_enabled=os.getenv("MRA_FORMAL_ENABLED", "0") == "1",
            formal_tool_timeout_seconds=float(
                os.getenv("MRA_FORMAL_TOOL_TIMEOUT_SECONDS", "120.0")
            ),
            iterative_refinement_enabled=os.getenv("MRA_ITERATIVE_REFINEMENT", "0")
            == "1",
            max_iterations=int(os.getenv("MRA_MAX_ITERATIONS", "3")),
            max_experiments=int(os.getenv("MRA_MAX_EXPERIMENTS", "100")),
            max_run_seconds=float(os.getenv("MRA_MAX_RUN_SECONDS", "300.0")),
            swarm_enabled=os.getenv("MRA_SWARM_ENABLED", "0") == "1",
            swarm_agent_count=int(os.getenv("MRA_SWARM_AGENT_COUNT", "3")),
            swarm_max_concurrent=int(os.getenv("MRA_SWARM_MAX_CONCURRENT", "3")),
            swarm_hypotheses_per_agent=int(
                os.getenv("MRA_SWARM_HYPOTHESES_PER_AGENT", "1")
            ),
            swarm_timeout_seconds=float(os.getenv("MRA_SWARM_TIMEOUT_SECONDS", "60.0")),
            swarm_reasoning_effort=os.getenv("MRA_SWARM_REASONING_EFFORT", "medium"),
            swarm_max_candidates=int(os.getenv("MRA_SWARM_MAX_CANDIDATES", "12")),
            strategy_memory_enabled=os.getenv("MRA_STRATEGY_MEMORY_ENABLED", "0") == "1",
            strategy_memory_path=os.getenv("MRA_STRATEGY_MEMORY_PATH", ":memory:"),
            strategy_memory_top_k=int(os.getenv("MRA_STRATEGY_MEMORY_TOP_K", "5")),
            strategy_memory_candidate_limit=int(
                os.getenv("MRA_STRATEGY_MEMORY_CANDIDATE_LIMIT", "500")
            ),
            strategy_memory_min_similarity=float(
                os.getenv("MRA_STRATEGY_MEMORY_MIN_SIMILARITY", "0.0")
            ),
            strategy_memory_min_write_level=VerificationLevel(
                int(os.getenv("MRA_STRATEGY_MEMORY_MIN_WRITE_LEVEL", "4"))
            ),
            memory_embedding_backend=os.getenv("MRA_MEMORY_EMBEDDING_BACKEND", "hash"),
            memory_embedding_model=os.getenv(
                "MRA_MEMORY_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            negative_knowledge_enabled=os.getenv("MRA_NEGATIVE_KNOWLEDGE_ENABLED", "0") == "1",
            negative_knowledge_path=os.getenv("MRA_NEGATIVE_KNOWLEDGE_PATH", ":memory:"),
            negative_knowledge_top_k=int(os.getenv("MRA_NEGATIVE_KNOWLEDGE_TOP_K", "5")),
            negative_knowledge_candidate_limit=int(
                os.getenv("MRA_NEGATIVE_KNOWLEDGE_CANDIDATE_LIMIT", "500")
            ),
            negative_knowledge_min_similarity=float(
                os.getenv("MRA_NEGATIVE_KNOWLEDGE_MIN_SIMILARITY", "0.0")
            ),
            proof_search_enabled=os.getenv("MRA_PROOF_SEARCH_ENABLED", "0") == "1",
            proof_search_mode=os.getenv("MRA_PROOF_SEARCH_MODE", "single"),
            proof_search_lemma_invention_enabled=(
                os.getenv("MRA_PROOF_SEARCH_LEMMA_INVENTION", "0") == "1"
            ),
            proof_search_lemma_retrieval_enabled=(
                os.getenv("MRA_PROOF_SEARCH_LEMMA_RETRIEVAL", "1") == "1"
            ),
            proof_search_lemma_retrieval_top_k=int(
                os.getenv("MRA_PROOF_SEARCH_LEMMA_RETRIEVAL_TOP_K", "4")
            ),
            proof_search_lemma_stress_testing_enabled=(
                os.getenv("MRA_PROOF_SEARCH_LEMMA_STRESS_TESTING", "1") == "1"
            ),
            proof_search_schema_guidance_enabled=(
                os.getenv("MRA_PROOF_SEARCH_SCHEMA_GUIDANCE", "1") == "1"
            ),
            proof_search_schema_top_k=int(
                os.getenv("MRA_PROOF_SEARCH_SCHEMA_TOP_K", "4")
            ),
            proof_search_max_sketch_revisions=int(
                os.getenv("MRA_PROOF_SEARCH_MAX_SKETCH_REVISIONS", "1")
            ),
            personal_mathlib_enabled=os.getenv("MRA_PERSONAL_MATHLIB_ENABLED", "0") == "1",
            personal_mathlib_path=os.getenv("MRA_PERSONAL_MATHLIB_PATH", ":memory:"),
            proof_search_iterations=int(os.getenv("MRA_PROOF_SEARCH_ITERATIONS", "128")),
            proof_search_max_nodes=int(os.getenv("MRA_PROOF_SEARCH_MAX_NODES", "2000")),
            proof_search_max_edges=int(os.getenv("MRA_PROOF_SEARCH_MAX_EDGES", "8000")),
            proof_search_max_depth=int(os.getenv("MRA_PROOF_SEARCH_MAX_DEPTH", "32")),
            proof_search_timeout_seconds=float(
                os.getenv("MRA_PROOF_SEARCH_TIMEOUT_SECONDS", "10.0")
            ),
            proof_search_max_actions_per_node=int(
                os.getenv("MRA_PROOF_SEARCH_MAX_ACTIONS_PER_NODE", "16")
            ),
            proof_search_c_puct=float(os.getenv("MRA_PROOF_SEARCH_C_PUCT", "1.25")),
            proof_search_discount=float(os.getenv("MRA_PROOF_SEARCH_DISCOUNT", "0.99")),
            proof_search_random_seed=int(os.getenv("MRA_PROOF_SEARCH_RANDOM_SEED", "0")),
            proof_search_max_modulus=int(os.getenv("MRA_PROOF_SEARCH_MAX_MODULUS", "128")),
            proof_by_absence_enabled=os.getenv("MRA_PROOF_BY_ABSENCE_ENABLED", "0") == "1",
            proof_by_absence_attack_count=int(os.getenv("MRA_PROOF_BY_ABSENCE_ATTACK_COUNT", "5")),
            proof_by_absence_llm_attacks_enabled=(
                os.getenv("MRA_PROOF_BY_ABSENCE_LLM_ATTACKS", "0") == "1"
            ),
            proof_by_absence_llm_reasoning_effort=os.getenv(
                "MRA_PROOF_BY_ABSENCE_LLM_REASONING_EFFORT", "low"
            ),
            proof_by_absence_llm_max_tokens=int(
                os.getenv("MRA_PROOF_BY_ABSENCE_LLM_MAX_TOKENS", "768")
            ),
            proof_by_absence_llm_timeout_seconds=float(
                os.getenv("MRA_PROOF_BY_ABSENCE_LLM_TIMEOUT_SECONDS", "120.0")
            ),
            proof_by_absence_timeout_seconds=float(
                os.getenv("MRA_PROOF_BY_ABSENCE_TIMEOUT_SECONDS", "10.0")
            ),
            proof_by_absence_cost_units=int(
                os.getenv("MRA_PROOF_BY_ABSENCE_COST_UNITS", "10")
            ),
            proof_by_absence_max_modulus=int(
                os.getenv("MRA_PROOF_BY_ABSENCE_MAX_MODULUS", "64")
            ),
            proof_by_absence_max_substitutions=int(
                os.getenv("MRA_PROOF_BY_ABSENCE_MAX_SUBSTITUTIONS", "24")
            ),
            proof_by_absence_closure_backends_enabled=(
                os.getenv("MRA_PROOF_BY_ABSENCE_CLOSURE_BACKENDS", "1") == "1"
            ),
            proof_by_absence_groebner_enabled=(
                os.getenv("MRA_PROOF_BY_ABSENCE_GROEBNER", "1") == "1"
            ),
            proof_by_absence_smt_enabled=(
                os.getenv("MRA_PROOF_BY_ABSENCE_SMT", "1") == "1"
            ),
            proof_by_absence_solver_timeout_seconds=float(
                os.getenv("MRA_PROOF_BY_ABSENCE_SOLVER_TIMEOUT_SECONDS", "3.0")
            ),
            verification_cascade_enabled=os.getenv("MRA_VERIFICATION_CASCADE_ENABLED", "0") == "1",
            compute_budget_units=int(os.getenv("MRA_COMPUTE_BUDGET_UNITS", "500")),
            budget_evi_threshold=float(os.getenv("MRA_BUDGET_EVI_THRESHOLD", "0.0005")),
            budget_exploration_epsilon=float(
                os.getenv("MRA_BUDGET_EXPLORATION_EPSILON", "0.10")
            ),
            budget_ucb_coefficient=float(os.getenv("MRA_BUDGET_UCB_COEFFICIENT", "0.05")),
            budget_random_seed=int(os.getenv("MRA_BUDGET_RANDOM_SEED", "0")),
            counterexample_cost_units=int(os.getenv("MRA_COUNTEREXAMPLE_COST_UNITS", "1")),
            critic_cost_units=int(os.getenv("MRA_CRITIC_COST_UNITS", "2")),
            bounded_cost_units=int(os.getenv("MRA_BOUNDED_COST_UNITS", "5")),
            symbolic_cost_units=int(os.getenv("MRA_SYMBOLIC_COST_UNITS", "20")),
            formal_cost_units=int(os.getenv("MRA_FORMAL_COST_UNITS", "100")),
            formal_min_confidence=float(os.getenv("MRA_FORMAL_MIN_CONFIDENCE", "0.70")),
            cascade_require_symbolic_before_formal=os.getenv(
                "MRA_CASCADE_REQUIRE_SYMBOLIC_BEFORE_FORMAL", "1"
            ) == "1",
            audit_enabled=os.getenv("MRA_AUDIT_ENABLED", "0") == "1",
            audit_log_path=os.getenv("MRA_AUDIT_LOG_PATH") or None,
            audit_fail_closed=os.getenv("MRA_AUDIT_FAIL_CLOSED", "0") == "1",
            audit_buffer_size=int(os.getenv("MRA_AUDIT_BUFFER_SIZE", "1")),
            audit_fsync=os.getenv("MRA_AUDIT_FSYNC", "0") == "1",
        )
