from __future__ import annotations

from math_research_agent.audit.hash_chain import HashChainAuditLogger
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    MathDomain,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.tool_registry import CallableToolHandler, ToolRegistry
from math_research_agent.research.experiment_runner import ExperimentRunner


def test_typed_tool_registry_executes_custom_handler() -> None:
    handler = CallableToolHandler(
        request_name="custom_check",
        tool_name="custom_tool",
        callback=lambda context: ExperimentResult(
            id=f"E-{context.hypothesis.id}-custom",
            hypothesis_id=context.hypothesis.id,
            tool_name="custom_tool",
            status=ExperimentStatus.PASSED,
            verification_level=VerificationLevel.SAMPLED_TESTS,
        ),
    )
    registry = ToolRegistry([handler])
    hypothesis = Hypothesis(
        id="H1",
        claim="custom claim",
        domain=MathDomain.UNKNOWN,
        tests_to_run=["custom_check"],
    )
    state = TaskState(original_problem="custom")
    state.add_hypothesis(hypothesis)

    results = ExperimentRunner(AgentConfig(), registry=registry).run(state)

    assert results[0].tool_name == "custom_tool"
    assert results[0].status == ExperimentStatus.PASSED
    assert "custom_check" in registry.registered_requests()


def test_unknown_registry_request_is_structured_skip() -> None:
    hypothesis = Hypothesis(
        id="H1",
        claim="custom claim",
        domain=MathDomain.UNKNOWN,
        tests_to_run=["missing_tool"],
    )
    state = TaskState(original_problem="custom")
    state.add_hypothesis(hypothesis)

    result = ExperimentRunner(AgentConfig(), registry=ToolRegistry()).run(state)[0]

    assert result.status == ExperimentStatus.SKIPPED
    assert "No runner is registered" in result.notes


def test_hash_chain_detects_payload_tampering() -> None:
    logger = HashChainAuditLogger(hmac_key=b"secret", key_id="test-key")
    logger.append("tool_call", {"tool": "sympy", "status": "passed"})
    logger.append("verifier_result", {"level": 4})

    assert logger.verify().valid is True
    logger.records[0].payload["status"] = "forged"
    verification = logger.verify()
    assert verification.valid is False
    assert verification.first_invalid_sequence == 0


def test_agent_events_are_mirrored_to_audit_chain() -> None:
    logger = HashChainAuditLogger()
    agent = MathResearchAgent(AgentConfig(), audit_logger=logger)

    agent.run("Find counterexample to all odd numbers are prime.")

    assert logger.verify().valid is True
    assert len(logger.records) > 5
    assert any(record.event_type == "tool_call_logged" for record in logger.records)
    assert agent.last_state is not None
    assert all("audit_hash" in event for event in agent.last_state.event_log)
