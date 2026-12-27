from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class InventoryPlugin:
    def __init__(self) -> None:
        self.counts = {"unit": 0, "integration": 0, "e2e": 0, "external": 0}

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        for item in session.items:
            for category in self.counts:
                if item.get_closest_marker(category) is not None:
                    self.counts[category] += 1
                    break


def main() -> None:
    plugin = InventoryPlugin()
    exit_code = pytest.main(["--collect-only", "-p", "no:terminal"], plugins=[plugin])
    if exit_code not in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}:
        raise SystemExit(int(exit_code))
    print(json.dumps(plugin.counts, sort_keys=True))


if __name__ == "__main__":
    main()
