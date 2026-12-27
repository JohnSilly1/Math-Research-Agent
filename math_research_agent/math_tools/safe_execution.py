from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    VerificationLevel,
)

logger = logging.getLogger(__name__)


def run_tool_safely(
    tool_name: str,
    hypothesis_id: str,
    claim: str,
    timeout_seconds: float,
    tool_call: Callable[[], ExperimentResult],
) -> tuple[ExperimentResult, float]:
    start = time.perf_counter()
    # Threads are used for Windows/pickling safety. They let the runner stop waiting
    # on a slow tool, but cannot forcibly terminate a stuck SymPy call.
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(tool_call)
    try:
        result = future.result(timeout=timeout_seconds)
    except TimeoutError:
        duration_ms = _duration_ms(start)
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        result = ExperimentResult(
            id=f"E-{hypothesis_id}-{tool_name}-timeout",
            hypothesis_id=hypothesis_id,
            tool_name=tool_name,
            status=ExperimentStatus.ERROR,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "tool_name": tool_name},
            error=f"Tool {tool_name!r} timed out after {timeout_seconds:.3f} seconds.",
            notes="Tool execution timed out before returning a result.",
        )
        _log_tool_result(result, duration_ms)
        return result, duration_ms
    except Exception as exc:
        duration_ms = _duration_ms(start)
        executor.shutdown(wait=False, cancel_futures=True)
        result = ExperimentResult(
            id=f"E-{hypothesis_id}-{tool_name}-error",
            hypothesis_id=hypothesis_id,
            tool_name=tool_name,
            status=ExperimentStatus.ERROR,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "tool_name": tool_name},
            error=str(exc),
            notes="Tool execution failed with a controlled runtime error.",
        )
        _log_tool_result(result, duration_ms)
        return result, duration_ms

    duration_ms = _duration_ms(start)
    executor.shutdown(wait=False, cancel_futures=True)
    _log_tool_result(result, duration_ms)
    return result, duration_ms


def _duration_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def _log_tool_result(result: ExperimentResult, duration_ms: float) -> None:
    logger.info(
        "tool_call",
        extra={
            "tool_name": result.tool_name,
            "hypothesis_id": result.hypothesis_id,
            "status": result.status.value,
            "duration_ms": duration_ms,
            "error": result.error,
        },
    )
