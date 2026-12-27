from __future__ import annotations

from pathlib import Path

import pytest

_UNIT_FILES = {
    "test_schemas.py",
    "test_claim_parser.py",
    "test_counterexample_tool.py",
    "test_safe_execution.py",
    "test_epistemic_arena.py",
    "test_tool_registry_and_audit.py",
    "test_deepseek_provider.py",
    "test_cost_estimator.py",
}
_E2E_FILES = {"test_smoke_e2e.py"}
_EXTERNAL_FILES = {"test_real_lean_external.py", "test_real_deepseek_external.py", "test_real_nvidia_nim_external.py"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Give every test one visible taxonomy marker without changing test semantics."""
    for item in items:
        name = Path(str(item.fspath)).name
        if name in _EXTERNAL_FILES:
            item.add_marker(pytest.mark.external)
        elif name in _E2E_FILES:
            item.add_marker(pytest.mark.e2e)
        elif name in _UNIT_FILES:
            item.add_marker(pytest.mark.unit)
        else:
            item.add_marker(pytest.mark.integration)
