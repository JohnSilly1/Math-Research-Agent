from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from math_research_agent.benchmark.smoke import (
    SmokeSuiteRunner,
    full_local_config,
    render_smoke_markdown,
    write_smoke_outputs,
)
from math_research_agent.core.config import AgentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic end-to-end smoke tasks.")
    parser.add_argument("--profile", choices=("default", "full-local"), default="default")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sla-ms", type=float, default=1000.0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if args.profile == "full-local":
        temp_dir = tempfile.TemporaryDirectory(prefix="mra-smoke-")
        config = full_local_config(temp_dir.name)
        profile_name = "full-local-no-llm"
    else:
        config = AgentConfig()
        profile_name = "deterministic-default"

    try:
        result = SmokeSuiteRunner(config, profile_name=profile_name).run(
            repeat=args.repeat,
            sla_ms=args.sla_ms,
        )
        write_smoke_outputs(result, json_path=args.json, markdown_path=args.markdown)
        print(render_smoke_markdown(result))
        print(
            json.dumps(
                {
                    "expectations_ok": (
                        result["passed_expectations"] == result["case_count"]
                    ),
                    "sla_ok": result["passed_sla"] == result["case_count"],
                },
                sort_keys=True,
            )
        )
        if result["passed_expectations"] != result["case_count"]:
            raise SystemExit(2)
        if result["passed_sla"] != result["case_count"]:
            raise SystemExit(3)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
